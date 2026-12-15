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
from condiffplan.schema import (
    BoundarySpec,
    ConnectionEdge,
    CoordFrame,
    FloorplanGraph,
    RoomNode,
    VectorFloorplan,
)


def _canonicalize_coords_opt(
    coords: Optional[Union[Sequence[Sequence[float]], np.ndarray]],
) -> Optional[np.ndarray]:
    if coords is None:
        return None
    arr = np.asarray(coords, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] != 2 or arr.shape[0] < 3:
        raise ValueError(f"Polygon coords must have shape [N>=3, 2], got {arr.shape}")
    return _canonicalize_ccw(arr)


def _canonicalize_coords_list_opt(
    coords_list: Optional[Sequence[Union[Sequence[Sequence[float]], np.ndarray]]],
) -> Optional[List[np.ndarray]]:
    if coords_list is None:
        return None
    out: List[np.ndarray] = []
    for c in coords_list:
        arr = _canonicalize_coords_opt(c)
        if arr is not None:
            out.append(arr)
    return out if out else None


def load_inference_graph(
    spec_or_path: Union[str, Path, Dict[str, Any]],
    norm_margin: float = 0.95,
) -> FloorplanGraph:
    """Load, validate, canonicalize, and normalize a custom floorplan JSON spec for inference.

    Accepts either a full `FloorplanGraph` dictionary or a simplified user spec supporting:
      - `boundary`: `null`, `{"num_corners": N}`, or `{"coords": [[x,y], ...], "is_fixed": true}`
      - `nodes[].area_ratio`: fraction of total boundary area in `(0, 1]` -> `sqrt(area_ratio)`
      - `nodes[].area_sqm`: area in same squared units as `boundary.coords` -> `sqrt(area_sqm / bnd_area)`
      - Raw coordinates in any unit (meters, pixels, etc.): auto-computes `CoordFrame` when omitted
        and canonicalizes every fixed polygon to CCW starting at bottom-left `(min y, min x)`.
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

    all_point_arrays: List[np.ndarray] = []

    # 1. Boundary
    bnd_raw = payload.get("boundary")
    bnd_spec: Optional[BoundarySpec] = None
    boundary_area: Optional[float] = None
    if bnd_raw is not None:
        bnd_coords = _canonicalize_coords_opt(bnd_raw.get("coords"))
        bnd_is_fixed = bool(bnd_raw.get("is_fixed", bnd_coords is not None))
        if bnd_coords is not None:
            all_point_arrays.append(bnd_coords)
            boundary_area = abs(_signed_area(bnd_coords))
        bnd_spec = BoundarySpec(
            coords=bnd_coords,
            num_corners=bnd_raw.get("num_corners"),
            is_fixed=bnd_is_fixed,
        )

    # 2. Room nodes
    nodes: List[RoomNode] = []
    for n_raw in payload.get("nodes", []):
        n_coords = _canonicalize_coords_opt(n_raw.get("coords"))
        n_is_fixed = bool(n_raw.get("is_fixed", False))
        if n_coords is not None:
            all_point_arrays.append(n_coords)

        fd_coords = _canonicalize_coords_list_opt(n_raw.get("front_door_coords"))
        if fd_coords:
            all_point_arrays.extend(fd_coords)
        ew_coords = _canonicalize_coords_list_opt(n_raw.get("exterior_window_coords"))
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
            if boundary_area is None or boundary_area <= 1e-6:
                raise ValueError(
                    f"Room {n_raw['id']!r} specified area_sqm, which requires boundary.coords to compute total area."
                )
            sqm = float(n_raw["area_sqm"])
            if sqm <= 0.0:
                raise ValueError(f"Room {n_raw['id']!r} has non-positive area_sqm={sqm}")
            target_area = float(np.clip(math.sqrt(sqm / boundary_area), 0.01, 1.0))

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
        op_coords = _canonicalize_coords_list_opt(e_raw.get("opening_coords"))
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
    explicit_norm = payload.get("coords_are_normalized")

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
    )
    return graph.normalized_copy()


def plot_candidate_grid(
    candidates: Sequence[VectorFloorplan],
    save_path: Union[str, Path],
    title: Optional[str] = None,
    max_show: int = 4,
    show_walls: bool = True,
) -> Path:
    """Save a side-by-side PNG comparing the top generated candidates for a plan."""
    shown = list(candidates[: max(1, int(max_show))])
    ncols = len(shown)
    fig, axes = plt.subplots(1, ncols, figsize=(5.2 * ncols, 5.2))
    if ncols == 1:
        axes = [axes]

    for idx, (ax, cand) in enumerate(zip(axes, shown)):
        m = cand.metrics
        sub_title = (
            f"#{idx + 1}  OR={m.get('occupancy_ratio', 0.0):.3f}  "
            f"OV={m.get('overlap_ratio', 0.0):.3f}  "
            f"Val={m.get('valid_polygon_rate', 0.0):.2f}"
        )
        plot_vector_floorplan(
            cand, ax=ax, show_graph=True, show_walls=show_walls, title=sub_title, save_path=None
        )

    if title:
        fig.suptitle(title, fontsize=12, fontweight="bold", y=1.02)
    plt.tight_layout()
    out_p = Path(save_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_p, bbox_inches="tight", dpi=150)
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
    files = sorted(f for f in p.iterdir() if f.is_file() and f.suffix.lower() == ".json")
    if not files:
        raise ValueError(f"No .json floorplan specifications found in directory: {p}")
    return files


def run_inference(
    checkpoint_path: Union[str, Path],
    input_path: Union[str, Path],
    output_dir: Union[str, Path] = "outputs/inference",
    num_candidates: int = 10,
    sampler: Literal["ddim", "ddpm"] = "ddim",
    num_steps: int = 50,
    eta: float = 0.0,
    seed: Optional[int] = None,
    device: str = "auto",
    use_ema: bool = True,
    formats: Sequence[str] = ("json", "svg", "png"),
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
        f"sampler={sampler} steps={num_steps} candidates={num_candidates} seed={base_seed}",
        flush=True,
    )

    fmt_set = {f.strip().lower() for f in formats if f.strip()}
    results: List[Dict[str, Any]] = []

    header = (
        f"{'Plan':<40} │ {'Rooms':>5} │ {'Open':>4} │ {'OR':>6} │ "
        f"{'OV':>6} │ {'RawOV':>6} │ {'DoorG':>5} │ {'F1':>5} │ {'Drift':>7} │ {'Time':>6}"
    )
    print("\n" + header)
    print("─" * len(header))

    for idx, fpath in enumerate(input_files):
        graph = load_inference_graph(fpath)
        plan_name = str(graph.plan_id or fpath.stem)

        t0 = time.perf_counter()
        plan_seed = base_seed + idx
        all_candidates = pipeline.generate(
            graph=graph,
            num_candidates=num_candidates,
            sampler=sampler,
            num_steps=num_steps,
            eta=eta,
            seed=plan_seed,
            return_all_candidates=True,
            cleanup=cleanup,
            snap_shared_walls=snap_shared_walls,
            resolve_overlaps=resolve_overlaps,
            guidance_scale=guidance_scale,
        )
        assert isinstance(all_candidates, list)
        best_plan = all_candidates[0]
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
        if save_grid and len(all_candidates) > 1:
            grid_path = out_dir / f"{stem}_candidates.png"
            plot_candidate_grid(
                all_candidates,
                save_path=grid_path,
                title=f"{plan_name} (Top Candidates)",
                show_walls=show_walls,
            )
            saved_files["grid"] = str(grid_path)

        m = best_plan.metrics
        print(
            f"{plan_name:<40} │ {len(best_plan.rooms):>5} │ {len(best_plan.openings):>4} │ "
            f"{m.get('occupancy_ratio', 0.0):>6.3f} │ {m.get('overlap_ratio', 0.0):>6.3f} │ "
            f"{m.get('raw_overlap_ratio', 0.0):>6.3f} │ {m.get('door_grounded_rate', 1.0):>5.2f} │ "
            f"{gc['edge_match_f1']:>5.2f} │ {drift:>7.4f} │ {dt:>5.1f}s",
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
    parser.add_argument("--num-candidates", type=int, default=10, help="Candidates for Multi-Candidate Selection")
    parser.add_argument("--sampler", type=str, default="ddim", choices=["ddim", "ddpm"])
    parser.add_argument("--steps", type=int, default=50, help="Denoising steps for DDIM (ignored for DDPM)")
    parser.add_argument("--eta", type=float, default=0.0, help="DDIM stochasticity in [0, 1]")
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
    parser.add_argument("--save-grid", action="store_true", help="Also save top-4 candidate comparison PNG")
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
