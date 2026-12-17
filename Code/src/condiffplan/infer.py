"""Dedicated standalone inference module for generating vector floorplans from custom specs.

Works directly from a trained checkpoint (e.g., `checkpoints/best-1.pt`) and one or more
room-only JSON floorplan specifications — with zero dependency on `ResPlan.pkl` or `data_cache/`.

Automatically handles:
  - Raw coordinates in any unit (meters, feet, pixels) via aspect-preserving `CoordFrame`
  - CW -> CCW winding and bottom-left `(min y, min x)` corner canonicalization
  - User-friendly room area hints (`target_area`, `area_ratio`, or `area_sqm`)
  - Single-plan or batch-directory generation with Multi-Candidate Selection and grid export
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple, Union

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from condiffplan.data.preprocess import _canonicalize_ccw, _signed_area
from condiffplan.eval import compute_fixed_drift, compute_graph_compatibility
from condiffplan.export import (
    plot_vector_floorplan,
    to_geojson,
    to_json_file,
    to_svg,
)
from condiffplan.pipeline import ConDiffPlanPipeline
from condiffplan.postprocess import compute_layout_metrics
from condiffplan.schema import (
    BoundarySpec,
    ConnectionEdge,
    CoordFrame,
    FloorplanGraph,
    NeighborSpec,
    RoomNode,
    SiteSpec,
    VALID_UNITS,
    VectorFloorplan,
)

_UNIT_TO_METERS: Dict[str, float] = {
    "m": 1.0,
    "cm": 0.01,
    "mm": 0.001,
    "ft": 0.3048,
}


def _unit_scale_to_meters(units: Optional[str]) -> Tuple[str, float]:
    u = str(units or "m").strip().lower()
    if u not in _UNIT_TO_METERS:
        raise ValueError(f"Unsupported units {units!r}; expected one of {VALID_UNITS}.")
    return u, _UNIT_TO_METERS[u]


def _canonicalize_coords_opt(
    coords: Optional[Union[Sequence[Sequence[float]], np.ndarray]],
    scale: float = 1.0,
) -> Optional[np.ndarray]:
    if coords is None:
        return None
    arr = np.asarray(coords, dtype=np.float32) * float(scale)
    if arr.ndim != 2 or arr.shape[1] != 2 or arr.shape[0] < 3:
        raise ValueError(f"Polygon coords must have shape [N>=3, 2], got {arr.shape}")
    return _canonicalize_ccw(arr)


def _canonicalize_coords_list_opt(
    coords_list: Optional[Sequence[Union[Sequence[Sequence[float]], np.ndarray]]],
    scale: float = 1.0,
) -> Optional[List[np.ndarray]]:
    if coords_list is None:
        return None
    out: List[np.ndarray] = []
    for c in coords_list:
        arr = _canonicalize_coords_opt(c, scale=scale)
        if arr is not None:
            out.append(arr)
    return out if out else None


def _parse_site_and_neighbor(
    payload: Dict[str, Any],
    units: str,
    unit_scale: float,
    raw_bnd_coords_m: Optional[np.ndarray],
) -> Optional[SiteSpec]:
    """Parse nested `site` block or flat top-level aliases (`wall_depth`, `net_area`, `neighbor`)."""
    site_raw = dict(payload.get("site") or {}) if isinstance(payload.get("site"), dict) else {}

    # Accept flat top-level aliases for convenience
    for alias, dest in (
        ("wall_depth", "wall_depth"),
        ("ext_wall_m", "ext_wall_m"),
        ("int_wall_m", "int_wall_m"),
        ("net_area_sqm", "net_area_sqm"),
        ("net_area", "net_area"),
        ("gross_area_sqm", "gross_area_sqm"),
        ("gross_area", "gross_area"),
        ("neighbor", "neighbor"),
    ):
        if alias in payload and payload[alias] is not None and dest not in site_raw:
            site_raw[dest] = payload[alias]

    if not site_raw and units == "m":
        return None

    # Wall thickness: `wall_depth` is in document units; `ext_wall_m`/`int_wall_m` are always meters
    ext_wall_m: Optional[float] = (
        float(site_raw["ext_wall_m"]) if site_raw.get("ext_wall_m") is not None else None
    )
    int_wall_m: Optional[float] = (
        float(site_raw["int_wall_m"]) if site_raw.get("int_wall_m") is not None else None
    )
    wall_depth_m: Optional[float] = None
    wd_raw = site_raw.get("wall_depth")
    if isinstance(wd_raw, dict):
        if ext_wall_m is None and wd_raw.get("exterior") is not None:
            ext_wall_m = float(wd_raw["exterior"]) * unit_scale
        if int_wall_m is None and wd_raw.get("interior") is not None:
            int_wall_m = float(wd_raw["interior"]) * unit_scale
        wall_depth_m = ext_wall_m
    elif wd_raw is not None:
        wall_depth_m = float(wd_raw) * unit_scale

    # Area metadata: `*_sqm` is always m^2; bare `net_area`/`gross_area` scales by unit_scale^2
    area_scale = unit_scale * unit_scale
    net_area_sqm: Optional[float] = None
    if site_raw.get("net_area_sqm") is not None:
        net_area_sqm = float(site_raw["net_area_sqm"])
    elif site_raw.get("net_area") is not None:
        net_area_sqm = float(site_raw["net_area"]) * area_scale

    gross_area_sqm: Optional[float] = None
    if site_raw.get("gross_area_sqm") is not None:
        gross_area_sqm = float(site_raw["gross_area_sqm"])
    elif site_raw.get("gross_area") is not None:
        gross_area_sqm = float(site_raw["gross_area"]) * area_scale

    # Neighbor / party-wall constraints
    nbr_spec: Optional[NeighborSpec] = None
    nbr_raw = site_raw.get("neighbor")
    if nbr_raw is not None:
        base_nbr = NeighborSpec.from_dict(nbr_raw)
        scaled_segs = [s * float(unit_scale) for s in base_nbr.segments]
        scaled_polys = [p * float(unit_scale) for p in base_nbr.polygons]
        remaining_edge_idxs: List[int] = []

        # Resolve `boundary_edges` against the user's pre-canonicalized boundary coords so CW/roll
        # canonicalization never shifts an edge index to the wrong facade.
        if base_nbr.boundary_edges:
            if raw_bnd_coords_m is not None:
                n_v = int(raw_bnd_coords_m.shape[0])
                for e_idx in base_nbr.boundary_edges:
                    if e_idx >= n_v:
                        raise ValueError(
                            f"neighbor.boundary_edges index {e_idx} out of range for boundary with {n_v} vertices."
                        )
                    p0 = raw_bnd_coords_m[e_idx]
                    p1 = raw_bnd_coords_m[(e_idx + 1) % n_v]
                    scaled_segs.append(np.stack([p0, p1], axis=0).astype(np.float32))
            else:
                remaining_edge_idxs = list(base_nbr.boundary_edges)

        nbr_spec = NeighborSpec(
            sides=base_nbr.sides,
            boundary_edges=tuple(remaining_edge_idxs),
            segments=scaled_segs,
            polygons=scaled_polys,
            block_front_door=base_nbr.block_front_door,
            block_balconies=base_nbr.block_balconies,
        )

    site = SiteSpec(
        wall_depth=wall_depth_m,
        ext_wall_m=ext_wall_m,
        int_wall_m=int_wall_m,
        net_area_sqm=net_area_sqm,
        gross_area_sqm=gross_area_sqm,
        units=units,
        neighbor=nbr_spec,
    )
    return None if site.is_empty else site


def load_inference_graph(
    spec_or_path: Union[str, Path, Dict[str, Any]],
    norm_margin: float = 0.95,
) -> FloorplanGraph:
    """Load, validate, canonicalize, and normalize a custom floorplan JSON spec for inference.

    Accepts v1 flat specs or comprehensive v2 specs supporting:
      - `units`: `"m"` (default), `"cm"`, `"mm"`, or `"ft"` (auto-converted to meters)
      - `site`: optional block (`wall_depth` / `ext_wall_m` / `int_wall_m`, `net_area_sqm`,
        `gross_area_sqm`, `neighbor` party-wall facades) — flat top-level aliases also accepted
      - `boundary`: `null`, `{"num_corners": N}`, `{"is_fixed": true, "width": W, "height": H}`,
        or `{"coords": [[x,y], ...], "is_fixed": true}`
      - `nodes[].area_ratio`: fraction of total boundary area in `(0, 1]` -> `sqrt(area_ratio)`
      - `nodes[].area_sqm`: area in m² -> `sqrt(area_sqm / ref_area)` using `boundary.coords` area
        or `site.net_area_sqm` (enabling `area_sqm` even on unconstrained plans)
      - Raw coordinates in any unit: auto-computes `CoordFrame` when omitted and canonicalizes
        every fixed polygon to CCW starting at bottom-left `(min y, min x)`.
    """
    default_plan_id: Optional[str] = None
    if isinstance(spec_or_path, (str, Path)):
        p = Path(spec_or_path)
        payload = json.loads(p.read_text(encoding="utf-8"))
        default_plan_id = p.stem
    elif isinstance(spec_or_path, dict):
        payload = dict(spec_or_path)
    else:
        raise TypeError(f"Expected path or dict, got {type(spec_or_path).__name__}")

    site_units_raw = (
        payload.get("units")
        or (payload.get("site", {}).get("units") if isinstance(payload.get("site"), dict) else None)
        or "m"
    )
    units, unit_scale = _unit_scale_to_meters(site_units_raw)
    explicit_norm = payload.get("coords_are_normalized")
    coord_scale = 1.0 if explicit_norm is True else unit_scale

    all_point_arrays: List[np.ndarray] = []

    # 1. Boundary (supports explicit coords OR rectangular width/height shorthand)
    bnd_raw = payload.get("boundary")
    bnd_spec: Optional[BoundarySpec] = None
    boundary_area: Optional[float] = None
    raw_bnd_coords_m: Optional[np.ndarray] = None
    if bnd_raw is not None:
        raw_coords_in = bnd_raw.get("coords")
        if raw_coords_in is None and bnd_raw.get("width") is not None and bnd_raw.get("height") is not None:
            bw = float(bnd_raw["width"])
            bh = float(bnd_raw["height"])
            if bw <= 0.0 or bh <= 0.0:
                raise ValueError(f"Boundary width/height must be positive, got width={bw}, height={bh}")
            raw_coords_in = [[0.0, 0.0], [bw, 0.0], [bw, bh], [0.0, bh]]

        if raw_coords_in is not None:
            raw_arr = np.asarray(raw_coords_in, dtype=np.float32) * float(coord_scale)
            if raw_arr.ndim != 2 or raw_arr.shape[1] != 2 or raw_arr.shape[0] < 3:
                raise ValueError(f"Boundary coords must have shape [N>=3, 2], got {raw_arr.shape}")
            raw_bnd_coords_m = raw_arr
            bnd_coords = _canonicalize_ccw(raw_arr)
            all_point_arrays.append(bnd_coords)
            boundary_area = abs(_signed_area(bnd_coords))
        else:
            bnd_coords = None

        bnd_is_fixed = bool(bnd_raw.get("is_fixed", bnd_coords is not None))
        bnd_spec = BoundarySpec(
            coords=bnd_coords,
            num_corners=bnd_raw.get("num_corners"),
            is_fixed=bnd_is_fixed,
        )

    # 1b. Site & neighbor metadata
    site_spec = _parse_site_and_neighbor(
        payload=payload,
        units=units,
        unit_scale=coord_scale,
        raw_bnd_coords_m=raw_bnd_coords_m,
    )
    ref_area_sqm: Optional[float] = boundary_area
    if ref_area_sqm is None and site_spec is not None and site_spec.net_area_sqm is not None:
        ref_area_sqm = float(site_spec.net_area_sqm)

    # 2. Room nodes
    nodes: List[RoomNode] = []
    for n_raw in payload.get("nodes", []):
        n_coords = _canonicalize_coords_opt(n_raw.get("coords"), scale=coord_scale)
        n_is_fixed = bool(n_raw.get("is_fixed", False))
        if n_coords is not None:
            all_point_arrays.append(n_coords)

        fd_coords = _canonicalize_coords_list_opt(n_raw.get("front_door_coords"), scale=coord_scale)
        if fd_coords:
            all_point_arrays.extend(fd_coords)
        ew_coords = _canonicalize_coords_list_opt(n_raw.get("exterior_window_coords"), scale=coord_scale)
        if ew_coords:
            all_point_arrays.extend(ew_coords)

        # Resolve optional area hint -> normalized sqrt(room_area / plan_area)
        target_area: Optional[float] = None
        if n_raw.get("target_area") is not None:
            target_area = float(np.clip(float(n_raw["target_area"]), 0.01, 1.0))
        elif n_raw.get("area_ratio") is not None:
            ratio = float(n_raw["area_ratio"])
            if ratio <= 0.0:
                raise ValueError(f"Room {n_raw['id']!r} has non-positive area_ratio={ratio}")
            target_area = float(np.clip(math.sqrt(ratio), 0.01, 1.0))
        elif n_raw.get("area_sqm") is not None:
            if ref_area_sqm is None or ref_area_sqm <= 1e-6:
                raise ValueError(
                    f"Room {n_raw['id']!r} specified area_sqm, which requires boundary.coords "
                    f"(or site.net_area_sqm) to compute total area."
                )
            sqm = float(n_raw["area_sqm"])
            if sqm <= 0.0:
                raise ValueError(f"Room {n_raw['id']!r} has non-positive area_sqm={sqm}")
            target_area = float(np.clip(math.sqrt(sqm / ref_area_sqm), 0.01, 1.0))

        nodes.append(
            RoomNode(
                id=str(n_raw["id"]),
                type=str(n_raw["type"]),
                num_corners=n_raw.get("num_corners"),
                is_fixed=n_is_fixed,
                coords=n_coords if n_is_fixed else None,
                target_area=target_area,
                has_front_door=bool(n_raw.get("has_front_door", False)),
                num_exterior_windows=int(n_raw.get("num_exterior_windows", 0)),
                zone=n_raw.get("zone"),
                role=n_raw.get("role"),
                front_door_coords=fd_coords if n_is_fixed else None,
                exterior_window_coords=ew_coords if n_is_fixed else None,
            )
        )

    # 3. Room-to-room edges
    edges: List[ConnectionEdge] = []
    for e_raw in payload.get("edges", []):
        op_coords = _canonicalize_coords_list_opt(e_raw.get("opening_coords"), scale=coord_scale)
        e_is_fixed = bool(e_raw.get("is_fixed", False))
        if op_coords and e_is_fixed:
            all_point_arrays.extend(op_coords)
        edges.append(
            ConnectionEdge(
                source=str(e_raw["source"]),
                target=str(e_raw["target"]),
                type=str(e_raw.get("type", "via_door")),
                count=int(e_raw.get("count", 1)),
                opening_coords=op_coords if e_is_fixed else None,
                is_fixed=bool(e_is_fixed and op_coords is not None),
            )
        )

    # 4. Determine coordinate frame and normalization state
    cf_raw = payload.get("coord_frame")

    if all_point_arrays:
        all_pts = np.concatenate(all_point_arrays, axis=0)
        max_abs = float(np.max(np.abs(all_pts)))
    else:
        all_pts = None
        max_abs = 0.0

    if explicit_norm is not None:
        coords_are_norm = bool(explicit_norm)
    else:
        # Auto-detect: normalized coordinates lie within [-1, 1]
        coords_are_norm = (all_pts is None) or (max_abs <= 1.05)

    if cf_raw is not None:
        coord_frame = CoordFrame.from_dict(cf_raw)
    elif (not coords_are_norm) and (all_pts is not None):
        has_unfixed_balcony = any(n.type == "balcony" and not n.is_fixed for n in nodes)
        has_bnd_coords = bnd_spec is not None and bnd_spec.coords is not None
        # Reserve exterior headroom inside [-1, 1] when unfixed balconies must attach outside boundary
        eff_margin = min(float(norm_margin), 0.78) if (has_unfixed_balcony and has_bnd_coords) else float(norm_margin)
        coord_frame = CoordFrame.from_point_cloud(all_pts, margin=eff_margin)
    elif site_spec is not None and site_spec.net_area_sqm is not None:
        # Unconstrained generation with explicit target net area: calibrate display frame to match
        side_m = math.sqrt(float(site_spec.net_area_sqm))
        half_span = 0.65 * side_m
        coord_frame = CoordFrame(
            center_x=half_span,
            center_y=half_span,
            scale=half_span / max(float(norm_margin), 1e-3),
        )
    else:
        # Unconstrained or already normalized without explicit frame: default 10m-scale display frame
        coord_frame = CoordFrame(center_x=5.0, center_y=5.0, scale=5.0 / norm_margin)

    graph = FloorplanGraph(
        nodes=nodes,
        edges=edges,
        boundary=bnd_spec,
        coord_frame=coord_frame,
        coords_are_normalized=coords_are_norm,
        plan_id=payload.get("plan_id") or default_plan_id,
        quality_score=(
            float(payload["quality_score"])
            if payload.get("quality_score") is not None
            else 1.0
        ),
        site=site_spec,
    )
    return graph.normalized_copy()


def plot_before_after_comparison(
    raw_plan: VectorFloorplan,
    cleaned_plan: VectorFloorplan,
    save_path: Union[str, Path],
    title: Optional[str] = None,
    show_graph: bool = True,
    show_walls: bool = True,
) -> Path:
    """Save a side-by-side PNG comparing the winning floorplan before and after postprocessing."""
    raw_m = raw_plan.metrics if "occupancy_ratio" in raw_plan.metrics else compute_layout_metrics(raw_plan)
    clean_m = cleaned_plan.metrics

    fig, (ax_raw, ax_clean) = plt.subplots(1, 2, figsize=(12.2, 5.8))

    raw_title = (
        f"Before Postprocessing (Raw)\n"
        f"OR={raw_m.get('occupancy_ratio', 0.0):.3f}  "
        f"OV={raw_m.get('overlap_ratio', 0.0):.3f}  "
        f"Val={raw_m.get('valid_polygon_rate', 0.0):.2f}"
    )
    clean_title = (
        f"After Postprocessing (Cleaned)\n"
        f"OR={clean_m.get('occupancy_ratio', 0.0):.3f}  "
        f"OV={clean_m.get('overlap_ratio', 0.0):.3f}  "
        f"DoorG={clean_m.get('door_grounded_rate', 1.0):.2f}  "
        f"F1={clean_m.get('edge_match_f1', 0.0):.2f}"
    )

    plot_vector_floorplan(
        raw_plan,
        ax=ax_raw,
        show_graph=show_graph,
        show_walls=show_walls,
        show_legend=False,
        title=raw_title,
        save_path=None,
    )
    plot_vector_floorplan(
        cleaned_plan,
        ax=ax_clean,
        show_graph=show_graph,
        show_walls=show_walls,
        show_legend=True,
        title=clean_title,
        save_path=None,
    )

    # Synchronize axis limits across both panels for 1:1 visual comparison
    all_pts = [el.coords for el in (raw_plan.all_elements + cleaned_plan.all_elements) if len(el.coords) > 0]
    if all_pts:
        cat = np.concatenate(all_pts, axis=0)
        xmin, ymin = float(cat[:, 0].min()), float(cat[:, 1].min())
        xmax, ymax = float(cat[:, 0].max()), float(cat[:, 1].max())
        pad = 0.05 * max(xmax - xmin, ymax - ymin, 1.0)
        for ax in (ax_raw, ax_clean):
            ax.set_xlim(xmin - pad, xmax + pad)
            ax.set_ylim(ymin - pad, ymax + pad)

    if title:
        fig.suptitle(title, fontsize=12, fontweight="bold", y=1.02)
    plt.tight_layout()
    out_p = Path(save_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_p, bbox_inches="tight", dpi=160)
    plt.close(fig)
    return out_p


def resolve_default_checkpoint() -> str:
    """Find the most likely local checkpoint when `--checkpoint` is omitted."""
    for candidate in ("checkpoints/best-1.pt", "checkpoints/best.pt", "checkpoints/latest.pt"):
        if Path(candidate).exists():
            return candidate
    return "checkpoints/best-1.pt"


def _collect_input_paths(input_path: Union[str, Path]) -> List[Path]:
    p = Path(input_path)
    if not p.exists():
        raise FileNotFoundError(f"Inference input path not found: {p}")
    if p.is_file():
        return [p]
    files = sorted(
        f
        for f in p.iterdir()
        if f.is_file()
        and f.suffix.lower() == ".json"
        and f.name.lower() != "schema.json"
        and not f.name.lower().endswith(".schema.json")
    )
    if not files:
        raise ValueError(f"No .json floorplan specifications found in directory: {p}")
    return files


def run_inference(
    checkpoint_path: Union[str, Path],
    input_path: Union[str, Path],
    output_dir: Union[str, Path] = "outputs/inference",
    num_candidates: Optional[int] = None,
    sampler: Optional[Literal["ddim", "ddpm"]] = None,
    num_steps: Optional[int] = None,
    eta: Optional[float] = None,
    seed: Optional[int] = None,
    device: str = "auto",
    use_ema: bool = True,
    formats: Sequence[str] = ("json", "svg", "png"),
    save_comparison: bool = True,
    save_grid: bool = False,
    show_graph: bool = True,
    cleanup: bool = True,
    show_walls: bool = True,
    snap_shared_walls: bool = True,
    resolve_overlaps: bool = True,
    guidance_scale: Optional[float] = None,
) -> List[Dict[str, Any]]:
    """Run standalone inference on a single JSON spec or directory of JSON specs."""
    input_files = _collect_input_paths(input_path)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    base_seed = int(seed) if seed is not None else int(np.random.default_rng().integers(0, 2**31 - 1))
    t_load0 = time.perf_counter()
    pipeline = ConDiffPlanPipeline.from_checkpoint(
        checkpoint_path=checkpoint_path,
        device=device,
        use_ema=use_ema,
    )
    load_s = time.perf_counter() - t_load0
    print(
        f"Loaded {checkpoint_path} on {pipeline.device} ({load_s:.2f}s) | "
        f"sampler={sampler or 'auto(ddim)'} steps={num_steps or 'auto(50)'} "
        f"candidates={num_candidates or 'auto(10)'} seed={base_seed}",
        flush=True,
    )

    fmt_set = {f.strip().lower() for f in formats if f.strip()}
    results: List[Dict[str, Any]] = []

    header = (
        f"{'Plan':<40} │ {'Rooms':>5} │ {'Open':>4} │ {'OR':>6} │ "
        f"{'OV':>6} │ {'RawOV':>6} │ {'DoorG':>5} │ {'NbrV':>5} │ {'F1':>5} │ {'Drift':>7} │ {'Time':>6}"
    )
    print("\n" + header)
    print("─" * len(header))

    for idx, fpath in enumerate(input_files):
        raw_spec = json.loads(fpath.read_text(encoding="utf-8"))
        gen_hints = raw_spec.get("generation") if isinstance(raw_spec.get("generation"), dict) else {}
        graph = load_inference_graph(raw_spec)
        if graph.plan_id is None:
            graph.plan_id = fpath.stem
        plan_name = str(graph.plan_id or fpath.stem)

        eff_n_cand = int(num_candidates) if num_candidates is not None else int(gen_hints.get("num_candidates", 10))
        eff_sampler = sampler if sampler is not None else str(gen_hints.get("sampler", "ddim"))
        eff_steps = int(num_steps) if num_steps is not None else int(gen_hints.get("steps", 50))
        eff_eta = float(eta) if eta is not None else float(gen_hints.get("eta", 0.0))
        eff_guidance = (
            guidance_scale
            if guidance_scale is not None
            else (float(gen_hints["guidance_scale"]) if gen_hints.get("guidance_scale") is not None else None)
        )
        plan_seed = (
            (base_seed + idx)
            if seed is not None
            else (int(gen_hints["seed"]) if gen_hints.get("seed") is not None else (base_seed + idx))
        )

        t0 = time.perf_counter()
        best_plan, raw_best_plan = pipeline.generate(
            graph=graph,
            num_candidates=eff_n_cand,
            sampler=eff_sampler,  # type: ignore[arg-type]
            num_steps=eff_steps,
            eta=eff_eta,
            seed=plan_seed,
            return_all_candidates=False,
            return_raw_plans=True,
            cleanup=cleanup,
            snap_shared_walls=snap_shared_walls,
            resolve_overlaps=resolve_overlaps,
            guidance_scale=eff_guidance,
        )
        assert isinstance(best_plan, VectorFloorplan)
        assert isinstance(raw_best_plan, VectorFloorplan)
        dt = time.perf_counter() - t0

        gc = compute_graph_compatibility(graph, best_plan)
        drift = compute_fixed_drift(graph, best_plan)
        best_plan.metrics["edge_match_f1"] = gc["edge_match_f1"]
        best_plan.metrics["graph_edit_distance"] = gc["graph_edit_distance"]
        best_plan.metrics["fixed_corner_drift"] = drift

        saved_files: Dict[str, str] = {}
        stem = fpath.stem
        if "json" in fmt_set:
            saved_files["json"] = str(to_json_file(best_plan, out_dir / f"{stem}.json"))
        if "geojson" in fmt_set:
            gj_path = out_dir / f"{stem}.geojson"
            gj_path.write_text(json.dumps(to_geojson(best_plan), indent=2), encoding="utf-8")
            saved_files["geojson"] = str(gj_path)
        if "svg" in fmt_set:
            svg_path = out_dir / f"{stem}.svg"
            to_svg(best_plan, path=svg_path, show_walls=show_walls)
            saved_files["svg"] = str(svg_path)
        if "png" in fmt_set:
            png_path = out_dir / f"{stem}.png"
            m = best_plan.metrics
            plot_title = (
                f"{plan_name}  |  OR={m.get('occupancy_ratio', 0):.3f}  "
                f"RawOV={m.get('raw_overlap_ratio', 0):.3f}  "
                f"DoorG={m.get('door_grounded_rate', 1.0):.2f}  "
                f"F1={gc['edge_match_f1']:.2f}"
            )
            plot_vector_floorplan(
                best_plan,
                show_graph=show_graph,
                show_walls=show_walls,
                title=plot_title,
                save_path=png_path,
            )
            saved_files["png"] = str(png_path)
        if (save_comparison or save_grid) and cleanup and "png" in fmt_set:
            comp_path = out_dir / f"{stem}_comparison.png"
            plot_before_after_comparison(
                raw_best_plan,
                best_plan,
                save_path=comp_path,
                title=f"{plan_name}  ·  Before vs. After Postprocessing",
                show_graph=show_graph,
                show_walls=show_walls,
            )
            saved_files["comparison"] = str(comp_path)

        m = best_plan.metrics
        nbr_str = f"{m['neighbor_violation_rate']:>5.2f}" if "neighbor_violation_rate" in m else "    -"
        print(
            f"{plan_name:<40} │ {len(best_plan.rooms):>5} │ {len(best_plan.openings):>4} │ "
            f"{m.get('occupancy_ratio', 0.0):>6.3f} │ {m.get('overlap_ratio', 0.0):>6.3f} │ "
            f"{m.get('raw_overlap_ratio', 0.0):>6.3f} │ {m.get('door_grounded_rate', 1.0):>5.2f} │ "
            f"{nbr_str} │ {gc['edge_match_f1']:>5.2f} │ {drift:>7.4f} │ {dt:>5.1f}s",
            flush=True,
        )
        results.append(
            {
                "plan_id": plan_name,
                "seed": plan_seed,
                "input": str(fpath),
                "metrics": dict(best_plan.metrics),
                "outputs": saved_files,
                "elapsed_seconds": round(dt, 3),
            }
        )

    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved {len(results)} generated floorplan(s) and summary to: {out_dir}", flush=True)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate vector floorplans from custom unseen JSON bubble diagrams using a trained checkpoint."
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=resolve_default_checkpoint(),
        help="Path to trained checkpoint (.pt), default: checkpoints/best-1.pt",
    )
    parser.add_argument(
        "--input",
        type=str,
        default="inference_inputs",
        help="Path to a single input JSON file or a directory of input JSON files",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs/inference",
        help="Output directory for generated JSON, SVG, PNG, and summary files",
    )
    parser.add_argument(
        "--num-candidates",
        type=int,
        default=None,
        help="Candidates for Multi-Candidate Selection (default: JSON generation.num_candidates or 10)",
    )
    parser.add_argument(
        "--sampler",
        type=str,
        default=None,
        choices=["ddim", "ddpm"],
        help="Sampler (default: JSON generation.sampler or ddim)",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=None,
        help="Denoising steps for DDIM (default: JSON generation.steps or 50)",
    )
    parser.add_argument(
        "--eta",
        type=float,
        default=None,
        help="DDIM stochasticity in [0, 1] (default: JSON generation.eta or 0.0)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional random seed for reproducible generation (default: random each run)",
    )
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--use-raw-weights", action="store_true", help="Use raw model weights instead of EMA weights")
    parser.add_argument(
        "--formats",
        type=str,
        default="json,svg,png",
        help="Comma-separated export formats: json,svg,png,geojson",
    )
    parser.add_argument(
        "--no-comparison",
        action="store_true",
        help="Skip saving the side-by-side before/after postprocessing comparison PNG (<plan>_comparison.png)",
    )
    parser.add_argument(
        "--save-grid",
        action="store_true",
        help="Deprecated alias (before/after comparison PNG is now saved automatically)",
    )
    parser.add_argument("--no-graph-overlay", action="store_true", help="Hide connectivity graph lines in PNG plots")
    parser.add_argument("--no-cleanup", action="store_true", help="Disable geometric orthogonal/opening cleanup")
    parser.add_argument("--no-walls", action="store_true", help="Disable dark architectural wall fill inside boundary")
    parser.add_argument("--no-shared-wall-snap", action="store_true", help="Disable cross-room shared-wall snapping")
    parser.add_argument("--no-resolve-overlaps", action="store_true", help="Disable post-process overlap partitioning")
    parser.add_argument(
        "--guidance-scale",
        type=float,
        default=None,
        help="Optional Classifier-Free Guidance scale on architectural conditioning (default: 1.5 for v2 models, 1.0 for legacy)",
    )
    args = parser.parse_args()

    run_inference(
        checkpoint_path=args.checkpoint,
        input_path=args.input,
        output_dir=args.output_dir,
        num_candidates=args.num_candidates,
        sampler=args.sampler,  # type: ignore[arg-type]
        num_steps=args.steps,
        eta=args.eta,
        seed=args.seed,
        device=args.device,
        use_ema=not args.use_raw_weights,
        formats=args.formats.split(","),
        save_comparison=not args.no_comparison,
        save_grid=args.save_grid,
        show_graph=not args.no_graph_overlay,
        cleanup=not args.no_cleanup,
        show_walls=not args.no_walls,
        snap_shared_walls=not args.no_shared_wall_snap,
        resolve_overlaps=not args.no_resolve_overlaps,
        guidance_scale=args.guidance_scale,
    )


if __name__ == "__main__":
    main()
