"""Vector polygon reconstruction, Occupancy/Gap/Overlap metrics, and Multi-Candidate Selection."""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
from shapely.geometry import LineString, MultiLineString, Point, Polygon, box
from shapely.ops import linemerge, unary_union
from shapely.validation import make_valid

from condiffplan.data.dataset import ElementManifestItem
from condiffplan.data.preprocess import _canonicalize_ccw, _signed_area
from condiffplan.schema import FloorplanGraph, NeighborSpec, VectorElement, VectorFloorplan

_CARDINAL_OUTWARD_NORMALS: Dict[str, Tuple[float, float]] = {
    "north": (0.0, 1.0),
    "south": (0.0, -1.0),
    "east": (1.0, 0.0),
    "west": (-1.0, 0.0),
}


def _build_neighbor_blocked_geom_norm(
    neighbor: Optional[NeighborSpec],
    boundary: Optional[VectorElement],
    rooms: Sequence[VectorElement],
    cf,
    tol: float = 0.028,
    coords_are_normalized: bool = False,
) -> Polygon:
    """Resolve `NeighborSpec` (sides, boundary_edges, segments, polygons) into a normalized Shapely buffer."""
    if neighbor is None or neighbor.is_empty:
        return Polygon()

    geoms: List = []

    # 1. Cardinal sides and boundary_edges resolved against boundary (or interior room union fallback)
    ref_rings: List[np.ndarray] = []
    if boundary is not None and len(boundary.coords_norm) >= 3:
        ref_rings.append(np.asarray(boundary.coords_norm, dtype=np.float64))
    elif rooms:
        int_polys = []
        for r in rooms:
            if r.type != "balcony":
                p, _ = coords_to_valid_polygon(r.coords_norm)
                if not p.is_empty:
                    int_polys.append(p)
        if int_polys:
            u = unary_union(int_polys)
            if isinstance(u, Polygon) and not u.is_empty:
                ref_rings.append(np.asarray(u.exterior.coords[:-1], dtype=np.float64))
            elif hasattr(u, "geoms"):
                for g in u.geoms:
                    if isinstance(g, Polygon) and not g.is_empty:
                        ref_rings.append(np.asarray(g.exterior.coords[:-1], dtype=np.float64))

    if neighbor.sides and ref_rings:
        target_vecs = [_CARDINAL_OUTWARD_NORMALS[s] for s in neighbor.sides if s in _CARDINAL_OUTWARD_NORMALS]
        for ring in ref_rings:
            n_v = len(ring)
            if n_v < 3:
                continue
            ccw_sign = 1.0 if _signed_area(ring.astype(np.float32)) >= 0.0 else -1.0
            for i in range(n_v):
                p0 = ring[i]
                p1 = ring[(i + 1) % n_v]
                dx = float(p1[0] - p0[0])
                dy = float(p1[1] - p0[1])
                elen = math.hypot(dx, dy)
                if elen < 1e-6:
                    continue
                # Right-hand normal of CCW edge points outward
                nx = ccw_sign * dy / elen
                ny = -ccw_sign * dx / elen
                if any((nx * tx + ny * ty) > 0.707 for tx, ty in target_vecs):
                    geoms.append(LineString([tuple(p0), tuple(p1)]).buffer(tol, cap_style=2))

    if neighbor.boundary_edges and boundary is not None and len(boundary.coords_norm) >= 3:
        ring = np.asarray(boundary.coords_norm, dtype=np.float64)
        n_v = len(ring)
        for e_idx in neighbor.boundary_edges:
            if 0 <= e_idx < n_v:
                p0 = ring[e_idx]
                p1 = ring[(e_idx + 1) % n_v]
                geoms.append(LineString([tuple(p0), tuple(p1)]).buffer(tol, cap_style=2))

    # 2. Explicit line segments
    for seg in neighbor.segments:
        s_norm = np.asarray(seg, dtype=np.float64) if coords_are_normalized else np.asarray(cf.normalize(seg), dtype=np.float64)
        if s_norm.shape == (2, 2):
            geoms.append(LineString([tuple(s_norm[0]), tuple(s_norm[1])]).buffer(tol, cap_style=2))

    # 3. Explicit neighbor polygons
    for poly_arr in neighbor.polygons:
        p_norm = np.asarray(poly_arr, dtype=np.float64) if coords_are_normalized else np.asarray(cf.normalize(poly_arr), dtype=np.float64)
        p_geom, _ = coords_to_valid_polygon(p_norm)
        if not p_geom.is_empty:
            geoms.append(p_geom.buffer(tol))

    if not geoms:
        return Polygon()
    try:
        u = unary_union(geoms)
        return u if not u.is_empty else Polygon()
    except Exception:
        return Polygon()


def compute_neighbor_violation_rate(
    plan: VectorFloorplan,
    neighbor: Optional[NeighborSpec] = None,
    extra_blocked_count: int = 0,
) -> float:
    """Compute fraction of constrained exterior elements (windows, balconies, optional front_door)
    that touch/overlap blocked neighbor party walls (in [0, 1], 0.0 = fully compliant).
    """
    eff_nbr = neighbor if neighbor is not None else (plan.site.neighbor if plan.site is not None else None)
    if eff_nbr is None or eff_nbr.is_empty:
        return 0.0

    nbr_buf = _build_neighbor_blocked_geom_norm(
        neighbor=eff_nbr,
        boundary=plan.boundary,
        rooms=plan.rooms,
        cf=plan.coord_frame,
        tol=0.032,
        coords_are_normalized=False,
    )
    if nbr_buf.is_empty:
        return 0.0

    violations = max(0, int(extra_blocked_count))
    total = max(0, int(extra_blocked_count))

    for op in plan.openings:
        is_ext_win = op.type == "window" and len(op.connected_rooms) <= 1
        is_blocked_fd = eff_nbr.block_front_door and op.type == "front_door"
        if not (is_ext_win or is_blocked_fd):
            continue
        total += 1
        p, _ = coords_to_valid_polygon(op.coords_norm)
        if not p.is_empty and p.intersects(nbr_buf):
            violations += 1

    if eff_nbr.block_balconies:
        for r in plan.rooms:
            if r.type != "balcony":
                continue
            total += 1
            p, _ = coords_to_valid_polygon(r.coords_norm)
            if not p.is_empty and p.intersects(nbr_buf):
                violations += 1

    if total == 0:
        return 0.0
    return float(np.clip(violations / float(total), 0.0, 1.0))


def coords_to_valid_polygon(coords: np.ndarray) -> tuple[Polygon, bool]:
    """Convert [N, 2] vertex coordinates to a valid Shapely Polygon and report raw validity."""
    pts = np.asarray(coords, dtype=np.float64)
    if len(pts) < 3:
        return Polygon(), False
    try:
        raw_poly = Polygon(pts)
        is_valid = bool(raw_poly.is_valid and not raw_poly.is_empty and raw_poly.area > 1e-6)
        if is_valid:
            return raw_poly, True
        fixed = make_valid(raw_poly)
        if isinstance(fixed, Polygon) and not fixed.is_empty:
            return fixed, False
        if hasattr(fixed, "geoms"):
            polys = [g for g in fixed.geoms if isinstance(g, Polygon) and not g.is_empty]
            if polys:
                return max(polys, key=lambda g: g.area), False
        buf_poly = raw_poly.buffer(0)
        if isinstance(buf_poly, Polygon) and not buf_poly.is_empty:
            return buf_poly, False
    except Exception:
        pass
    return Polygon(), False


def _quick_edge_match_stats(plan: VectorFloorplan) -> Tuple[float, float]:
    """Return (edge_match_f1, edge_recall) for Multi-Candidate Selection."""
    if not plan.edges:
        return 1.0, 1.0
    target_edges: Set[Tuple[str, str]] = {
        (min(e.source, e.target), max(e.source, e.target)) for e in plan.edges
    }
    buffer_dist = max(float(plan.coord_frame.scale) * 2.0 * 0.015, 1e-3)
    room_bufs: Dict[str, Polygon] = {}
    for r in plan.rooms:
        poly, _ = coords_to_valid_polygon(r.coords)
        if not poly.is_empty:
            room_bufs[r.id] = poly.buffer(buffer_dist)

    rids = list(room_bufs.keys())
    pred_edges: Set[Tuple[str, str]] = set()
    for op in plan.openings:
        if op.type not in ("door", "window"):
            continue
        op_poly, _ = coords_to_valid_polygon(op.coords)
        if op_poly.is_empty:
            continue
        touching = [rid for rid in rids if op_poly.intersects(room_bufs[rid])]
        for i in range(len(touching)):
            for j in range(i + 1, len(touching)):
                u, v = min(touching[i], touching[j]), max(touching[i], touching[j])
                pred_edges.add((u, v))

    min_inter_area = buffer_dist * buffer_dist * 0.25
    for i in range(len(rids)):
        for j in range(i + 1, len(rids)):
            u, v = min(rids[i], rids[j]), max(rids[i], rids[j])
            if (u, v) in pred_edges:
                continue
            inter = room_bufs[u].intersection(room_bufs[v])
            if not inter.is_empty and inter.area >= min_inter_area:
                pred_edges.add((u, v))

    tp = len(target_edges & pred_edges)
    recall = tp / max(len(target_edges), 1)
    precision = tp / max(len(pred_edges), 1)
    f1 = float((2.0 * precision * recall) / max(precision + recall, 1e-6))
    return f1, float(recall)


def _quick_edge_match_f1(plan: VectorFloorplan) -> float:
    """Lightweight geometric edge-match F1 for Multi-Candidate Selection (mirrors eval.py)."""
    return _quick_edge_match_stats(plan)[0]


def compute_raw_geometry_penalties(plan: VectorFloorplan) -> Tuple[float, float]:
    """Compute pre-cleanup (raw_overlap_ratio, raw_outside_boundary_ratio) for raw-aware MCS."""
    all_room_polys: List[Polygon] = []
    int_room_polys: List[Polygon] = []
    for r in plan.rooms:
        poly, _ = coords_to_valid_polygon(r.coords)
        if not poly.is_empty and poly.area > 1e-4:
            all_room_polys.append(poly)
            if r.type != "balcony":
                int_room_polys.append(poly)

    if not all_room_polys:
        return 0.0, 0.0

    sum_a = float(sum(p.area for p in all_room_polys))
    try:
        union_a = float(unary_union(all_room_polys).area)
    except Exception:
        union_a = sum_a
    raw_ov = float(np.clip(max(0.0, sum_a - union_a) / max(sum_a, 1e-6), 0.0, 1.0))

    raw_out = 0.0
    if plan.boundary is not None and int_room_polys:
        bp, _ = coords_to_valid_polygon(plan.boundary.coords)
        if not bp.is_empty and bp.area > 1e-4:
            tot_int = float(sum(p.area for p in int_room_polys))
            out_a = 0.0
            for ip in int_room_polys:
                try:
                    in_a = float(ip.intersection(bp).area)
                except Exception:
                    in_a = float(ip.area)
                out_a += max(0.0, float(ip.area) - in_a)
            raw_out = float(np.clip(out_a / max(tot_int, 1e-6), 0.0, 1.0))
    return raw_ov, raw_out


def _compute_mean_room_solidity(plan: VectorFloorplan) -> float:
    """Compute average polygon solidity (area / convex_hull_area) across compact interior rooms.

    Excludes balconies and corridors so realistic L-shaped / T-shaped hallways are not penalized.
    """
    sols: List[float] = []
    for r in plan.rooms:
        if r.type in ("balcony", "corridor"):
            continue
        p, _ = coords_to_valid_polygon(r.coords)
        if not p.is_empty and p.area > 1e-5:
            ch = p.convex_hull.area
            sols.append(float(np.clip(p.area / max(ch, 1e-6), 0.0, 1.0)))
    return float(np.mean(sols)) if sols else 1.0


def _corridor_max_passage_width(poly: Polygon) -> float:
    """Estimate maximum clear passage width (2 * max inscribed radius) via negative buffer bisection.

    Returns ~W for both a straight W-wide tube and a W-wide L-shaped/T-shaped corridor,
    while returning ~min(W, H) for a blocky W x H rectangle.
    """
    if poly.is_empty or poly.area <= 1e-6:
        return 0.0
    x1, y1, x2, y2 = poly.bounds
    hi = 0.5 * min(x2 - x1, y2 - y1)
    if hi <= 1e-5:
        return 0.0
    lo = 0.0
    for _ in range(10):
        mid = 0.5 * (lo + hi)
        try:
            eroded = poly.buffer(-mid)
            non_empty = (not eroded.is_empty) and eroded.area > 1e-6
        except Exception:
            non_empty = False
        if non_empty:
            lo = mid
        else:
            hi = mid
    return 2.0 * lo


# Architectural minimum usable room dimensions (meters) and areas (m²)
MIN_USABLE_ROOM_DIMS_M: Dict[str, float] = {
    "living": 2.60,
    "bedroom": 2.20,
    "kitchen": 1.50,
    "bathroom": 1.20,
    "balcony": 1.20,
    "corridor": 1.00,
    "foyer": 1.00,
    "storage": 0.85,
    "stair": 0.90,
}

MIN_USABLE_ROOM_AREAS_M2: Dict[str, float] = {
    "living": 12.0,
    "bedroom": 8.0,
    "kitchen": 5.0,
    "bathroom": 2.8,
    "balcony": 3.0,
    "corridor": 2.2,
    "foyer": 2.2,
    "storage": 1.5,
    "stair": 3.5,
}

# Fallback normalized fraction of plan span for pixel-scale ResPlan coordinates (cf.scale >= 40)
_MIN_DIM_SPAN_FRAC: Dict[str, float] = {
    "living": 0.18,
    "bedroom": 0.15,
    "kitchen": 0.10,
    "bathroom": 0.08,
    "balcony": 0.085,
    "corridor": 0.065,
    "foyer": 0.07,
    "storage": 0.06,
    "stair": 0.07,
}


def _compute_usability_and_area_scores(
    plan: VectorFloorplan,
    bnd_poly: Optional[Polygon],
    target_areas: Optional[Dict[str, float]] = None,
) -> Tuple[float, float]:
    """Return (usability_score, area_fidelity_score) in [0, 1] for Multi-Candidate Selection."""
    if not plan.rooms:
        return 1.0, 1.0

    is_meter_scale = float(plan.coord_frame.scale) < 40.0
    if bnd_poly is not None and not bnd_poly.is_empty:
        bx1, by1, bx2, by2 = bnd_poly.bounds
        plan_span = max(bx2 - bx1, by2 - by1, 1.0)
        bnd_area = max(float(bnd_poly.area), 1e-6)
    else:
        plan_span = max(float(plan.coord_frame.scale) * 2.0, 1.0)
        bnd_area = None

    room_usabilities: List[float] = []
    severe_sliver_penalties = 0.0
    area_errs: List[float] = []

    for r in plan.rooms:
        poly, _ = coords_to_valid_polygon(r.coords)
        if poly.is_empty or poly.area <= 1e-6:
            room_usabilities.append(0.0)
            severe_sliver_penalties += 0.15
            continue
        x1, y1, x2, y2 = poly.bounds
        min_d = min(x2 - x1, y2 - y1)

        if is_meter_scale:
            req_d = MIN_USABLE_ROOM_DIMS_M.get(r.type, 1.0)
            req_a = MIN_USABLE_ROOM_AREAS_M2.get(r.type, 2.0)
            dim_s = float(np.clip(min_d / max(req_d, 1e-4), 0.0, 1.0))
            area_s = float(np.clip(float(poly.area) / max(req_a, 1e-4), 0.0, 1.0))
            u_s = 0.65 * dim_s + 0.35 * area_s
            # Penalize overly fat blocky corridors (tube or L-shape hallways should stay <= ~1.85m wide)
            if r.type == "corridor":
                max_pw = _corridor_max_passage_width(poly)
                if max_pw > 1.85:
                    excess_w = float(np.clip((max_pw - 1.85) / 1.50, 0.0, 1.0))
                    u_s = max(0.0, u_s - 0.50 * excess_w)
        else:
            req_d = _MIN_DIM_SPAN_FRAC.get(r.type, 0.07) * plan_span
            dim_s = float(np.clip(min_d / max(req_d, 1e-4), 0.0, 1.0))
            u_s = dim_s
            if r.type == "corridor":
                max_pw = _corridor_max_passage_width(poly)
                max_ok = 0.14 * plan_span
                if max_pw > max_ok:
                    excess_w = float(np.clip((max_pw - max_ok) / max(0.12 * plan_span, 1e-4), 0.0, 1.0))
                    u_s = max(0.0, u_s - 0.50 * excess_w)

        if dim_s < 0.65:
            severe_sliver_penalties += 0.15 * (0.65 - dim_s)
        room_usabilities.append(u_s)

        if target_areas and bnd_area is not None and r.id in target_areas:
            ta = float(target_areas[r.id])
            if ta > 1e-3:
                actual_ta = math.sqrt(max(float(poly.area), 1e-6) / bnd_area)
                area_errs.append(float(np.clip(abs(actual_ta - ta) / ta, 0.0, 1.0)))

    usability = float(np.clip(float(np.mean(room_usabilities)) - severe_sliver_penalties, 0.0, 1.0))
    area_fidelity = float(1.0 - float(np.mean(area_errs))) if area_errs else 1.0
    return usability, area_fidelity


def compute_layout_metrics(
    plan: VectorFloorplan,
    opening_grounded_rate: Optional[float] = None,
    door_grounded_rate: Optional[float] = None,
    raw_overlap_ratio: Optional[float] = None,
    raw_outside_boundary_ratio: Optional[float] = None,
    target_areas: Optional[Dict[str, float]] = None,
    neighbor: Optional[NeighborSpec] = None,
    neighbor_blocked_count: int = 0,
) -> Dict[str, float]:
    """Compute Occupancy Ratio (Eq. 11), Gap, Overlap, Validity, Graph, Usability, and Area Fidelity."""
    all_elems = plan.all_elements
    if not all_elems:
        return {
            "occupancy_ratio": 0.0,
            "gap_ratio": 1.0,
            "overlap_ratio": 0.0,
            "valid_polygon_rate": 0.0,
            "selection_score": 0.0,
        }

    valid_flags: List[bool] = []
    interior_room_polys: List[Polygon] = []
    all_room_polys: List[Polygon] = []

    for r in plan.rooms:
        poly, is_val = coords_to_valid_polygon(r.coords)
        valid_flags.append(is_val)
        if not poly.is_empty and poly.area > 1e-4:
            all_room_polys.append(poly)
            if r.type != "balcony":
                interior_room_polys.append(poly)

    for op in plan.openings:
        _, is_val = coords_to_valid_polygon(op.coords)
        valid_flags.append(is_val)

    bnd_poly: Optional[Polygon] = None
    if plan.boundary is not None:
        bp, is_val = coords_to_valid_polygon(plan.boundary.coords)
        valid_flags.append(is_val)
        if not bp.is_empty and bp.area > 1e-4:
            bnd_poly = bp

    valid_rate = float(np.mean(valid_flags)) if valid_flags else 0.0

    if not all_room_polys:
        return {
            "occupancy_ratio": 0.0,
            "gap_ratio": 1.0,
            "overlap_ratio": 0.0,
            "valid_polygon_rate": valid_rate,
            "selection_score": 0.0,
        }

    sum_room_area = float(sum(p.area for p in all_room_polys))
    try:
        union_all_rooms = unary_union(all_room_polys)
        union_all_area = float(union_all_rooms.area)
    except Exception:
        union_all_area = sum_room_area

    overlap_area = max(0.0, sum_room_area - union_all_area)
    overlap_ratio = float(np.clip(overlap_area / max(sum_room_area, 1e-6), 0.0, 1.0))

    outside_boundary_ratio = 0.0
    outside_room_frac = 0.0
    if bnd_poly is not None and bnd_poly.area > 1e-4:
        target_rooms = interior_room_polys if interior_room_polys else all_room_polys
        try:
            room_union = unary_union(target_rooms)
            covered_area = float(room_union.intersection(bnd_poly).area)
        except Exception:
            covered_area = min(float(sum(p.area for p in target_rooms)), float(bnd_poly.area))
        occupancy_ratio = float(np.clip(covered_area / float(bnd_poly.area), 0.0, 1.0))

        # Penalize interior (non-balcony) rooms that leak outside the building footprint
        if interior_room_polys:
            total_int_area = float(sum(p.area for p in interior_room_polys))
            outside_area = 0.0
            outside_count = 0
            for ip in interior_room_polys:
                try:
                    in_a = float(ip.intersection(bnd_poly).area)
                except Exception:
                    in_a = float(ip.area)
                out_a = max(0.0, float(ip.area) - in_a)
                outside_area += out_a
                if in_a < 0.70 * float(ip.area):
                    outside_count += 1
            outside_boundary_ratio = float(np.clip(outside_area / max(total_int_area, 1e-6), 0.0, 1.0))
            outside_room_frac = float(outside_count) / float(len(interior_room_polys))
    else:
        # Unconstrained boundary-free generation: measure compactness against convex hull
        try:
            hull_area = float(unary_union(all_room_polys).convex_hull.area)
            occupancy_ratio = float(np.clip(union_all_area / max(hull_area, 1e-6), 0.0, 1.0))
        except Exception:
            occupancy_ratio = 0.0

    gap_ratio = float(np.clip(1.0 - occupancy_ratio, 0.0, 1.0))
    edge_f1, edge_recall = _quick_edge_match_stats(plan)
    grounded_rate = (
        float(np.clip(opening_grounded_rate, 0.0, 1.0))
        if opening_grounded_rate is not None
        else float(plan.metrics.get("opening_grounded_rate", 1.0))
    )
    door_g_rate = (
        float(np.clip(door_grounded_rate, 0.0, 1.0))
        if door_grounded_rate is not None
        else float(plan.metrics.get("door_grounded_rate", grounded_rate))
    )
    raw_ov = (
        float(np.clip(raw_overlap_ratio, 0.0, 1.0))
        if raw_overlap_ratio is not None
        else float(plan.metrics.get("raw_overlap_ratio", overlap_ratio))
    )
    raw_out = (
        float(np.clip(raw_outside_boundary_ratio, 0.0, 1.0))
        if raw_outside_boundary_ratio is not None
        else float(plan.metrics.get("raw_outside_boundary_ratio", outside_boundary_ratio))
    )
    mean_solidity = _compute_mean_room_solidity(plan)
    usability_score, area_fidelity = _compute_usability_and_area_scores(
        plan, bnd_poly=bnd_poly, target_areas=target_areas
    )
    eff_nbr = neighbor if neighbor is not None else (plan.site.neighbor if plan.site is not None else None)
    has_nbr = eff_nbr is not None and not eff_nbr.is_empty
    nbr_viol = (
        compute_neighbor_violation_rate(plan, neighbor=eff_nbr, extra_blocked_count=neighbor_blocked_count)
        if has_nbr
        else 0.0
    )
    selection_score = float(
        occupancy_ratio
        - 2.5 * overlap_ratio
        - 2.0 * raw_ov
        - 3.0 * outside_boundary_ratio
        - 1.5 * raw_out
        - 1.5 * outside_room_frac
        - (2.0 * nbr_viol if has_nbr else 0.0)
        + 0.10 * valid_rate
        + 0.35 * edge_f1
        + 0.65 * edge_recall
        + 0.85 * door_g_rate
        + 0.15 * grounded_rate
        + 0.25 * usability_score
        + 0.20 * mean_solidity
        + 0.15 * area_fidelity
    )

    metrics_out = {
        "occupancy_ratio": occupancy_ratio,
        "gap_ratio": gap_ratio,
        "overlap_ratio": overlap_ratio,
        "raw_overlap_ratio": raw_ov,
        "outside_boundary_ratio": outside_boundary_ratio,
        "raw_outside_boundary_ratio": raw_out,
        "valid_polygon_rate": valid_rate,
        "edge_match_f1": edge_f1,
        "edge_recall": edge_recall,
        "opening_grounded_rate": grounded_rate,
        "door_grounded_rate": door_g_rate,
        "mean_room_solidity": mean_solidity,
        "usability_score": usability_score,
        "area_fidelity_score": area_fidelity,
        "selection_score": selection_score,
    }
    if has_nbr:
        metrics_out["neighbor_violation_rate"] = nbr_viol
    return metrics_out


def tokens_to_vector_floorplan(
    coords_norm: np.ndarray,
    manifest: Sequence[ElementManifestItem],
    graph: FloorplanGraph,
    compute_metrics: bool = True,
) -> VectorFloorplan:
    """Reconstruct a structured VectorFloorplan from denoised token coordinates [M, 2]."""
    pts_norm = np.asarray(coords_norm, dtype=np.float32)
    cf = graph.coord_frame
    pts_raw = cf.denormalize(pts_norm)

    rooms: List[VectorElement] = []
    openings: List[VectorElement] = []
    boundary: Optional[VectorElement] = None

    for item in manifest:
        s, e = item.start_token, item.end_token
        el = VectorElement(
            id=item.id,
            type=item.type,
            coords=pts_raw[s:e].copy(),
            coords_norm=pts_norm[s:e].copy(),
            is_fixed=item.is_fixed,
            connected_rooms=item.connected_rooms,
        )
        if item.category == "boundary":
            boundary = el
        elif item.category == "room":
            rooms.append(el)
        else:
            openings.append(el)

    out_site = None
    if graph.site is not None and not graph.site.is_empty:
        out_site = graph.site.denormalized_copy(cf) if graph.coords_are_normalized else graph.site

    vplan = VectorFloorplan(
        rooms=rooms,
        openings=openings,
        boundary=boundary,
        edges=list(graph.edges),
        coord_frame=cf,
        plan_id=graph.plan_id,
        site=out_site,
    )
    if compute_metrics:
        target_areas = {
            n.id: float(n.target_area)
            for n in graph.nodes
            if n.target_area is not None and float(n.target_area) > 0.0
        }
        vplan.metrics = compute_layout_metrics(vplan, target_areas=target_areas or None)
    return vplan


def select_best_candidate(candidates: Sequence[VectorFloorplan]) -> VectorFloorplan:
    """Multi-Candidate Selection (Section 3.5): return the layout with highest Occupancy Ratio."""
    if not candidates:
        raise ValueError("select_best_candidate received an empty candidate list.")
    for c in candidates:
        if "occupancy_ratio" not in c.metrics:
            c.metrics = compute_layout_metrics(c)
    return max(
        candidates,
        key=lambda c: (
            c.metrics.get("selection_score", c.metrics.get("occupancy_ratio", 0.0)),
            c.metrics.get("occupancy_ratio", 0.0),
        ),
    )


def _snap_scalar_to_anchors(val: float, anchors: np.ndarray, tol: float) -> tuple[float, bool]:
    if anchors.size == 0:
        return val, False
    diffs = np.abs(anchors - val)
    idx = int(np.argmin(diffs))
    if float(diffs[idx]) <= tol:
        return float(anchors[idx]), True
    return val, False


def _rectify_diagonal_edges_norm(
    coords_norm: np.ndarray,
    bnd_poly: Optional[Polygon] = None,
    diag_tol: float = 0.005,
) -> np.ndarray:
    """Replace any remaining non-orthogonal (slanted/chamfered) edge with an axis-aligned L-elbow."""
    pts = np.asarray(coords_norm, dtype=np.float32).copy()
    if len(pts) < 3:
        return pts
    orig_poly, orig_valid = coords_to_valid_polygon(pts)
    if not orig_valid or orig_poly.area <= 1e-6:
        return pts

    # Iteratively replace diagonal edges one at a time (bounded by len(pts) + 8)
    for _ in range(len(pts) + 8):
        n = len(pts)
        diag_idx: Optional[int] = None
        for i in range(n):
            j = (i + 1) % n
            dx = abs(float(pts[j, 0] - pts[i, 0]))
            dy = abs(float(pts[j, 1] - pts[i, 1]))
            if dx > diag_tol and dy > diag_tol:
                diag_idx = i
                break
        if diag_idx is None:
            break

        i = diag_idx
        j = (i + 1) % n
        p_i = pts[i]
        p_j = pts[j]
        elbows = [
            np.array([p_j[0], p_i[1]], dtype=np.float32),
            np.array([p_i[0], p_j[1]], dtype=np.float32),
        ]

        best_pts: Optional[np.ndarray] = None
        best_score = -1e9
        for elbow in elbows:
            cand = np.insert(pts, j, elbow, axis=0)
            cp, cval = coords_to_valid_polygon(cand)
            if not cval or cp.area <= 1e-6:
                continue
            area_ratio = cp.area / orig_poly.area
            if not (0.75 <= area_ratio <= 1.35):
                continue
            inside_frac = 1.0
            if bnd_poly is not None and not bnd_poly.is_empty:
                inside_frac = float(cp.intersection(bnd_poly).area / max(cp.area, 1e-6))
            # Prefer elbows staying inside boundary, then minimal area deviation (slight preference to fill chamfers)
            score = 5.0 * inside_frac - abs(area_ratio - 1.02)
            if score > best_score:
                best_score = score
                best_pts = cand

        if best_pts is None:
            break
        pts = best_pts

    final_poly, final_valid = coords_to_valid_polygon(pts)
    if final_valid and (0.75 <= final_poly.area / orig_poly.area <= 1.35):
        sp = final_poly.simplify(0.004, preserve_topology=True)
        if isinstance(sp, Polygon) and not sp.is_empty and sp.is_valid:
            out_pts = np.asarray(sp.exterior.coords[:-1], dtype=np.float32)
            if len(out_pts) >= 3:
                return _canonicalize_ccw(out_pts)
        return _canonicalize_ccw(pts)
    return coords_norm.copy()


def _ortho_align_polygon_norm(
    coords_norm: np.ndarray,
    anchor_xs: np.ndarray,
    anchor_ys: np.ndarray,
    ortho_tol: float = 0.025,
    anchor_tol: float = 0.024,
    simplify_tol: float = 0.012,
    bnd_poly: Optional[Polygon] = None,
    rectify_diagonals: bool = True,
) -> np.ndarray:
    """Straighten near-orthogonal edges, snap to fixed anchors, and prune tiny notches/collinear points."""
    pts = np.asarray(coords_norm, dtype=np.float32).copy()
    n = len(pts)
    if n < 3:
        return pts

    orig_poly, orig_valid = coords_to_valid_polygon(pts)

    # 1. Union-Find axis alignment within the polygon (vertical edges share X, horizontal edges share Y)
    parent_x = list(range(n))
    parent_y = list(range(n))

    def _find(p: List[int], i: int) -> int:
        while p[i] != i:
            p[i] = p[p[i]]
            i = p[i]
        return i

    def _union(p: List[int], a: int, b: int) -> None:
        ra, rb = _find(p, a), _find(p, b)
        if ra != rb:
            p[rb] = ra

    for i in range(n):
        j = (i + 1) % n
        dx = abs(float(pts[j, 0] - pts[i, 0]))
        dy = abs(float(pts[j, 1] - pts[i, 1]))
        if dx <= ortho_tol and dy > 1.5 * dx:
            _union(parent_x, i, j)
        elif dy <= ortho_tol and dx > 1.5 * dy:
            _union(parent_y, i, j)

    # Collapse each X/Y equivalence class to its mean, then snap to nearby fixed boundary/room anchors
    for dim, parent, anchors in ((0, parent_x, anchor_xs), (1, parent_y, anchor_ys)):
        groups: Dict[int, List[int]] = {}
        for i in range(n):
            groups.setdefault(_find(parent, i), []).append(i)
        for members in groups.values():
            mean_v = float(np.mean(pts[members, dim]))
            snapped_v, _ = _snap_scalar_to_anchors(mean_v, anchors, anchor_tol)
            pts[members, dim] = snapped_v

    # 2. Remove consecutive near-duplicates and simplify collinear / micro-notch vertices
    cleaned_poly, cleaned_valid = coords_to_valid_polygon(pts)
    if not cleaned_poly.is_empty:
        sp = cleaned_poly.simplify(simplify_tol, preserve_topology=True)
        if hasattr(sp, "geoms") and len(sp.geoms) > 0:
            polys = [g for g in sp.geoms if isinstance(g, Polygon) and not g.is_empty]
            sp = max(polys, key=lambda g: g.area) if polys else cleaned_poly
        if isinstance(sp, Polygon) and not sp.is_empty and sp.is_valid:
            cand_pts = np.asarray(sp.exterior.coords[:-1], dtype=np.float32)
            if len(cand_pts) >= 3:
                cand_pts = _canonicalize_ccw(cand_pts)
                if rectify_diagonals:
                    cand_pts = _rectify_diagonal_edges_norm(cand_pts, bnd_poly=bnd_poly)
                # Keep cleaned polygon only if it preserves validity and area closely
                cand_p, cand_v = coords_to_valid_polygon(cand_pts)
                if cand_v and (orig_poly.area <= 1e-6 or (0.80 <= cand_p.area / orig_poly.area <= 1.25)):
                    return cand_pts

    if cleaned_valid and (orig_poly.area <= 1e-6 or (0.85 <= cleaned_poly.area / orig_poly.area <= 1.15)):
        res = _canonicalize_ccw(pts)
        if rectify_diagonals:
            res = _rectify_diagonal_edges_norm(res, bnd_poly=bnd_poly)
        return res
    return coords_norm.copy()


def _rectify_opening_norm(
    coords_norm: np.ndarray,
    min_half_thickness: float = 0.011,
    max_half_thickness: float = 0.022,
) -> np.ndarray:
    """Rectify an unfixed door/window/front_door quad into a clean rectangle.

    Uses robust order-statistic side estimates (immune to a single-corner discrete bit flip)
    for axis-aligned openings, and falls back to minimum_rotated_rectangle for diagonal openings.
    """
    pts = np.asarray(coords_norm, dtype=np.float32)
    if len(pts) < 3:
        return pts.copy()

    # Detect whether the opening is diagonal (> 18 deg off axis) via minimum_rotated_rectangle
    poly, _ = coords_to_valid_polygon(pts)
    is_diagonal = False
    if not poly.is_empty:
        rect = poly.minimum_rotated_rectangle
        if isinstance(rect, Polygon) and not rect.is_empty:
            rc = np.asarray(rect.exterior.coords[:-1], dtype=np.float32)
            if len(rc) == 4:
                e0 = rc[1] - rc[0]
                e1 = rc[2] - rc[1]
                long_e = e0 if float(np.linalg.norm(e0)) >= float(np.linalg.norm(e1)) else e1
                angle_deg = abs(math.degrees(math.atan2(float(long_e[1]), float(long_e[0])))) % 90.0
                if 18.0 < angle_deg < 72.0:
                    is_diagonal = True
                    return _canonicalize_ccw(rc)

    if not is_diagonal and len(pts) == 4:
        xs = np.sort(pts[:, 0])
        ys = np.sort(pts[:, 1])
        x_lo = 0.5 * float(xs[0] + xs[1])
        x_hi = 0.5 * float(xs[2] + xs[3])
        y_lo = 0.5 * float(ys[0] + ys[1])
        y_hi = 0.5 * float(ys[2] + ys[3])
        span_x = max(x_hi - x_lo, 0.0)
        span_y = max(y_hi - y_lo, 0.0)

        if span_x >= span_y:
            # Horizontal opening: robust median Y resists single-corner outliers
            cy = float(np.median(ys))
            half_t = float(np.clip(0.5 * span_y, min_half_thickness, max_half_thickness))
            cx = 0.5 * (x_lo + x_hi)
            half_l = max(0.5 * span_x, half_t * 1.5)
            x0, x1 = cx - half_l, cx + half_l
            y0, y1 = cy - half_t, cy + half_t
        else:
            # Vertical opening: robust median X resists single-corner outliers
            cx = float(np.median(xs))
            half_t = float(np.clip(0.5 * span_x, min_half_thickness, max_half_thickness))
            cy = 0.5 * (y_lo + y_hi)
            half_l = max(0.5 * span_y, half_t * 1.5)
            x0, x1 = cx - half_t, cx + half_t
            y0, y1 = cy - half_l, cy + half_l

        rect_pts = np.array(
            [[x0, y0], [x1, y0], [x1, y1], [x0, y1]],
            dtype=np.float32,
        )
        return _canonicalize_ccw(np.clip(rect_pts, -1.0, 1.0))

    # Generic fallback for non-4-corner openings
    minx, miny = float(pts[:, 0].min()), float(pts[:, 1].min())
    maxx, maxy = float(pts[:, 0].max()), float(pts[:, 1].max())
    rect_pts = np.array([[minx, miny], [maxx, miny], [maxx, maxy], [minx, maxy]], dtype=np.float32)
    return _canonicalize_ccw(rect_pts)


def _cluster_axis_coordinates(
    free_vals: Sequence[float],
    fixed_vals: Sequence[float],
    tol: float,
) -> Dict[float, float]:
    """Group nearby wall coordinates (within max cluster diameter `tol`) onto a single shared line.

    If a cluster contains any fixed coordinate (from a fixed boundary or fixed room), the cluster
    snaps to the mean of its fixed members so fixed elements stay at 0.0 drift. Otherwise it snaps
    to the midpoint of the cluster's extremes (merging double walls cleanly onto their centerline).
    """
    all_tagged: List[tuple[float, bool]] = [(float(v), True) for v in fixed_vals] + [
        (float(v), False) for v in free_vals
    ]
    if not all_tagged:
        return {}
    all_tagged.sort(key=lambda x: x[0])

    clusters: List[List[tuple[float, bool]]] = [[all_tagged[0]]]
    for val, is_fix in all_tagged[1:]:
        if val - clusters[-1][0][0] <= tol:
            clusters[-1].append((val, is_fix))
        else:
            clusters.append([(val, is_fix)])

    mapping: Dict[float, float] = {}
    for cl in clusters:
        fixed_members = [v for v, f in cl if f]
        if fixed_members:
            target = float(np.mean(fixed_members))
        else:
            target = 0.5 * (cl[0][0] + cl[-1][0])
        for v, is_fix in cl:
            if not is_fix:
                mapping[v] = target
    return mapping


def _snap_shared_room_walls(
    rooms: List[VectorElement],
    boundary: Optional[VectorElement],
    cf,
    shared_wall_tol: float = 0.045,
) -> List[VectorElement]:
    """Snap parallel facing walls of adjacent interior rooms onto a single shared centerline."""
    fixed_xs: List[float] = []
    fixed_ys: List[float] = []
    free_xs: List[float] = []
    free_ys: List[float] = []

    if boundary is not None:
        # Treat the already-aligned boundary (fixed or unfixed) as the outer anchor so rooms snap ONTO it
        fixed_xs.extend(boundary.coords_norm[:, 0].tolist())
        fixed_ys.extend(boundary.coords_norm[:, 1].tolist())

    for r in rooms:
        if r.type == "balcony":
            continue
        if r.is_fixed:
            fixed_xs.extend(r.coords_norm[:, 0].tolist())
            fixed_ys.extend(r.coords_norm[:, 1].tolist())
        else:
            free_xs.extend(r.coords_norm[:, 0].tolist())
            free_ys.extend(r.coords_norm[:, 1].tolist())

    x_map = _cluster_axis_coordinates(free_xs, fixed_xs, tol=shared_wall_tol)
    y_map = _cluster_axis_coordinates(free_ys, fixed_ys, tol=shared_wall_tol)

    snapped_rooms: List[VectorElement] = []
    for r in rooms:
        if r.is_fixed or r.type == "balcony":
            snapped_rooms.append(r)
            continue

        orig_poly, _ = coords_to_valid_polygon(r.coords_norm)
        pts = r.coords_norm.copy()
        for i in range(len(pts)):
            xv = float(pts[i, 0])
            yv = float(pts[i, 1])
            if xv in x_map:
                pts[i, 0] = x_map[xv]
            if yv in y_map:
                pts[i, 1] = y_map[yv]

        # Clean any zero-length edges created by snapping
        cand_poly, cand_valid = coords_to_valid_polygon(pts)
        if cand_valid and (orig_poly.area <= 1e-6 or 0.75 <= cand_poly.area / orig_poly.area <= 1.35):
            sp = cand_poly.simplify(0.005, preserve_topology=True)
            if isinstance(sp, Polygon) and not sp.is_empty and sp.is_valid:
                pts = _canonicalize_ccw(np.asarray(sp.exterior.coords[:-1], dtype=np.float32))
            else:
                pts = _canonicalize_ccw(pts)
            snapped_rooms.append(
                VectorElement(
                    id=r.id,
                    type=r.type,
                    coords=cf.denormalize(pts),
                    coords_norm=pts,
                    is_fixed=False,
                    connected_rooms=r.connected_rooms,
                )
            )
        else:
            snapped_rooms.append(r)
    return snapped_rooms


def _largest_poly_part(geom) -> Optional[Polygon]:
    if geom is None or geom.is_empty:
        return None
    if isinstance(geom, Polygon):
        return geom if geom.area > 1e-6 else None
    if hasattr(geom, "geoms"):
        parts = [g for g in geom.geoms if isinstance(g, Polygon) and not g.is_empty and g.area > 1e-6]
        return max(parts, key=lambda g: g.area) if parts else None
    return None


def _resolve_interior_room_overlaps(
    rooms: List[VectorElement],
    boundary: Optional[VectorElement],
    cf,
    target_areas: Optional[Dict[str, float]] = None,
) -> List[VectorElement]:
    """Eliminate pairwise overlaps between interior rooms while preserving 0.0 fixed drift.

    Two-stage strategy:
      Stage A: Pairwise balanced orthogonal bisection between overlapping unfixed interior rooms,
               splitting along a clean horizontal/vertical line weighted by target areas so both
               rooms stay compact and rectangular instead of carving L-shaped notches.
      Stage B: Exact residual non-overlap subtraction pass (fixed rooms untouched, then compact
               rooms, then living/circulation hubs) guaranteeing ~0.0 residual overlap.
    """
    bnd_poly: Optional[Polygon] = None
    if boundary is not None:
        bp, _ = coords_to_valid_polygon(boundary.coords_norm)
        if not bp.is_empty and bp.area > 1e-5:
            bnd_poly = bp

    interior_indices = [i for i, r in enumerate(rooms) if r.type != "balcony"]
    if len(interior_indices) <= 1 and bnd_poly is None:
        return rooms

    polys: Dict[int, Polygon] = {}
    for i in interior_indices:
        p, _ = coords_to_valid_polygon(rooms[i].coords_norm)
        if (not rooms[i].is_fixed) and bnd_poly is not None and not p.is_empty:
            try:
                clipped = _largest_poly_part(p.intersection(bnd_poly))
                if clipped is not None and clipped.area >= 0.35 * p.area:
                    p = clipped
            except Exception:
                pass
        polys[i] = p

    # Stage A: Pairwise clean orthogonal bisection for unfixed interior rooms
    unfixed_int = [i for i in interior_indices if not rooms[i].is_fixed]
    for _pass in range(2):
        any_split = False
        for a_idx in range(len(unfixed_int)):
            i = unfixed_int[a_idx]
            pi = polys[i]
            if pi.is_empty or pi.area <= 1e-6:
                continue
            for b_idx in range(a_idx + 1, len(unfixed_int)):
                j = unfixed_int[b_idx]
                # Let Stage B carve non-corridor rooms cleanly out of corridors so corridors naturally
                # form tubes/L-shapes rather than forcing rectangular bisection against bedrooms/baths.
                if (rooms[i].type == "corridor") != (rooms[j].type == "corridor"):
                    continue
                pj = polys[j]
                if pj.is_empty or pj.area <= 1e-6:
                    continue
                try:
                    inter = pi.intersection(pj)
                    ov_a = float(inter.area) if not inter.is_empty else 0.0
                except Exception:
                    continue
                if ov_a <= 1e-4:
                    continue

                # Weight split ratio by target area (squared target_area norm) when available
                wi = float(target_areas[rooms[i].id]) ** 2 if (target_areas and rooms[i].id in target_areas) else pi.area
                wj = float(target_areas[rooms[j].id]) ** 2 if (target_areas and rooms[j].id in target_areas) else pj.area
                frac_i = float(np.clip(wi / max(wi + wj, 1e-6), 0.25, 0.75))

                ix0, iy0, ix1, iy1 = inter.bounds
                ci = (float(pi.centroid.x), float(pi.centroid.y))
                cj = (float(pj.centroid.x), float(pj.centroid.y))

                # Evaluate both vertical (X) and horizontal (Y) orthogonal split lines
                best_pair: Optional[Tuple[Polygon, Polygon]] = None
                best_score = -1e9
                for axis in (0, 1):
                    if axis == 0:
                        if ix1 - ix0 <= 1e-4:
                            continue
                        left_i = ci[0] <= cj[0]
                        split_v = ix0 + (frac_i if left_i else (1.0 - frac_i)) * (ix1 - ix0)
                        half_lo = box(-10.0, -10.0, split_v, 10.0)
                        half_hi = box(split_v, -10.0, 10.0, 10.0)
                        cand_i = _largest_poly_part(pi.intersection(half_lo if left_i else half_hi))
                        cand_j = _largest_poly_part(pj.intersection(half_hi if left_i else half_lo))
                    else:
                        if iy1 - iy0 <= 1e-4:
                            continue
                        bot_i = ci[1] <= cj[1]
                        split_v = iy0 + (frac_i if bot_i else (1.0 - frac_i)) * (iy1 - iy0)
                        half_lo = box(-10.0, -10.0, 10.0, split_v)
                        half_hi = box(-10.0, split_v, 10.0, 10.0)
                        cand_i = _largest_poly_part(pi.intersection(half_lo if bot_i else half_hi))
                        cand_j = _largest_poly_part(pj.intersection(half_hi if bot_i else half_lo))

                    if cand_i is None or cand_j is None:
                        continue
                    ri = cand_i.area / max(pi.area, 1e-6)
                    rj = cand_j.area / max(pj.area, 1e-6)
                    if ri < 0.45 or rj < 0.45:
                        continue
                    sol_i = cand_i.area / max(cand_i.convex_hull.area, 1e-6)
                    sol_j = cand_j.area / max(cand_j.convex_hull.area, 1e-6)
                    score = min(ri, rj) + 0.5 * (sol_i + sol_j)
                    if score > best_score:
                        best_score = score
                        best_pair = (cand_i, cand_j)

                if best_pair is not None:
                    polys[i], polys[j] = best_pair
                    pi = polys[i]
                    any_split = True
        if not any_split:
            break

    # Stage B: Exact residual non-overlap subtraction pass
    order = sorted(
        interior_indices,
        key=lambda i: (
            0 if rooms[i].is_fixed else (2 if rooms[i].type in ("living", "corridor") else 1),
            polys[i].area,
        ),
    )

    claimed = Polygon()
    updated = list(rooms)

    for i in order:
        r = rooms[i]
        p = polys[i]
        if p.is_empty or p.area <= 1e-6:
            continue

        if r.is_fixed:
            claimed = unary_union([claimed, p]) if not claimed.is_empty else p
            continue

        new_p = p
        if bnd_poly is not None:
            try:
                clipped = new_p.intersection(bnd_poly)
                if not clipped.is_empty:
                    new_p = clipped
            except Exception:
                pass
        if not claimed.is_empty:
            try:
                diff = new_p.difference(claimed)
                if not diff.is_empty:
                    new_p = diff
            except Exception:
                pass

        # Extract largest valid Polygon component
        if hasattr(new_p, "geoms"):
            sub_polys = [g for g in new_p.geoms if isinstance(g, Polygon) and not g.is_empty]
            new_p = max(sub_polys, key=lambda g: g.area) if sub_polys else p

        if isinstance(new_p, Polygon) and not new_p.is_empty and new_p.area >= 0.35 * p.area:
            if not new_p.is_valid:
                fixed = make_valid(new_p)
                if hasattr(fixed, "geoms"):
                    sub_polys = [g for g in fixed.geoms if isinstance(g, Polygon) and not g.is_empty]
                    fixed = max(sub_polys, key=lambda g: g.area) if sub_polys else new_p
                if isinstance(fixed, Polygon) and not fixed.is_empty:
                    new_p = fixed

            sp = new_p.simplify(0.006, preserve_topology=True)
            if isinstance(sp, Polygon) and not sp.is_empty and sp.is_valid:
                new_p = sp

            if new_p.is_valid and not new_p.is_empty:
                pts = _canonicalize_ccw(np.asarray(new_p.exterior.coords[:-1], dtype=np.float32))
                updated[i] = VectorElement(
                    id=r.id,
                    type=r.type,
                    coords=cf.denormalize(pts),
                    coords_norm=pts,
                    is_fixed=False,
                    connected_rooms=r.connected_rooms,
                )
                claimed = unary_union([claimed, new_p]) if not claimed.is_empty else new_p
                continue

        # Fallback: keep Stage-A bisected polygon synced with `updated` and `claimed`
        if p.is_valid and not p.is_empty:
            pts_fb = _canonicalize_ccw(np.asarray(p.exterior.coords[:-1], dtype=np.float32))
            updated[i] = VectorElement(
                id=r.id,
                type=r.type,
                coords=cf.denormalize(pts_fb),
                coords_norm=pts_fb,
                is_fixed=False,
                connected_rooms=r.connected_rooms,
            )
        claimed = unary_union([claimed, p]) if not claimed.is_empty else p

    return updated


def _fill_boundary_cavities(
    rooms: List[VectorElement],
    boundary: Optional[VectorElement],
    cf,
    max_cavity_frac: float = 0.12,
) -> List[VectorElement]:
    """Absorb small dead-space wall cavities inside `boundary` into adjacent unfixed interior rooms.

    Preserves strictly 0.0 drift on fixed rooms and boundary, and introduces 0.0 new overlap
    (cavities are strictly disjoint from all existing interior rooms).
    """
    if boundary is None or not rooms:
        return rooms
    bnd_poly, bnd_valid = coords_to_valid_polygon(boundary.coords_norm)
    if not bnd_valid or bnd_poly.area <= 1e-5:
        return rooms

    interior_indices = [i for i, r in enumerate(rooms) if r.type != "balcony"]
    if not interior_indices:
        return rooms

    updated = list(rooms)
    room_polys: Dict[int, Polygon] = {}
    for i in interior_indices:
        p, _ = coords_to_valid_polygon(updated[i].coords_norm)
        if not p.is_empty and p.area > 1e-6:
            room_polys[i] = p

    if not room_polys:
        return updated

    max_cav_area = max_cavity_frac * float(bnd_poly.area)

    for _pass in range(2):
        try:
            covered = unary_union(list(room_polys.values()))
            void_geom = bnd_poly.difference(covered)
        except Exception:
            break
        if void_geom.is_empty:
            break

        cavities: List[Polygon] = []
        if isinstance(void_geom, Polygon):
            cavities = [void_geom]
        elif hasattr(void_geom, "geoms"):
            cavities = [g for g in void_geom.geoms if isinstance(g, Polygon) and not g.is_empty]

        cavities = [c for c in cavities if 1e-5 < c.area <= max_cav_area]
        if not cavities:
            break

        cavities.sort(key=lambda c: c.area)
        changed = False

        for cav in cavities:
            # Find adjacent unfixed interior rooms ranked by shared boundary length + solidity gain
            candidates: List[Tuple[float, int]] = []
            for idx in interior_indices:
                if updated[idx].is_fixed or idx not in room_polys:
                    continue
                rp = room_polys[idx]
                try:
                    shared = rp.boundary.intersection(cav.boundary)
                    shared_len = float(shared.length) if not shared.is_empty else 0.0
                except Exception:
                    shared_len = 0.0
                if shared_len > 1e-3:
                    old_sol = rp.area / max(rp.convex_hull.area, 1e-6)
                    try:
                        trial = unary_union([rp, cav])
                        new_sol = (
                            trial.area / max(trial.convex_hull.area, 1e-6)
                            if isinstance(trial, Polygon) and not trial.is_empty
                            else old_sol
                        )
                    except Exception:
                        new_sol = old_sol
                    # Prefer neighbors whose polygon becomes MORE rectangular/solid after absorbing the cavity;
                    # discourage corridors from absorbing cavities and bloating into fat squares.
                    type_w = 0.35 if updated[idx].type == "corridor" else 1.0
                    score = type_w * shared_len * max(0.25, 1.0 + 1.5 * (new_sol - old_sol))
                    candidates.append((score, idx))

            if not candidates:
                continue
            candidates.sort(key=lambda x: x[0], reverse=True)

            for _, best_idx in candidates:
                rp = room_polys[best_idx]
                try:
                    merged = unary_union([rp, cav])
                except Exception:
                    continue
                if not isinstance(merged, Polygon) or merged.is_empty or not merged.is_valid:
                    continue
                if len(merged.interiors) > 0:
                    continue

                sp = merged.simplify(0.004, preserve_topology=True)
                if isinstance(sp, Polygon) and not sp.is_empty and sp.is_valid and len(sp.interiors) == 0:
                    merged = sp

                # Verify no overlap introduced with any other interior room
                overlaps_other = False
                for other_idx, other_p in room_polys.items():
                    if other_idx == best_idx:
                        continue
                    try:
                        if merged.intersection(other_p).area > 1e-4:
                            overlaps_other = True
                            break
                    except Exception:
                        pass
                if overlaps_other:
                    continue

                pts = _canonicalize_ccw(np.asarray(merged.exterior.coords[:-1], dtype=np.float32))
                room_polys[best_idx] = merged
                r = updated[best_idx]
                updated[best_idx] = VectorElement(
                    id=r.id,
                    type=r.type,
                    coords=cf.denormalize(pts),
                    coords_norm=pts,
                    is_fixed=False,
                    connected_rooms=r.connected_rooms,
                )
                changed = True
                break

        if not changed:
            break

    return updated


def _extract_poly_parts(geom, min_area: float = 1e-5) -> List[Polygon]:
    if geom is None or geom.is_empty:
        return []
    if isinstance(geom, Polygon):
        return [geom] if geom.area >= min_area else []
    if hasattr(geom, "geoms"):
        out: List[Polygon] = []
        for g in geom.geoms:
            out.extend(_extract_poly_parts(g, min_area=min_area))
        return out
    return []


def _max_shared_wall_segment_len(p1: Polygon, p2: Polygon, tol: float = 0.008) -> float:
    """Return length of the longest straight shared wall segment between two polygons."""
    try:
        shared = p1.boundary.intersection(p2.boundary)
        segs = _extract_line_segments(shared)
        if not segs:
            segs = _extract_line_segments(p1.boundary.intersection(p2.buffer(tol)))
        if not segs:
            return 0.0
        return max(float(np.linalg.norm(b - a)) for a, b in segs)
    except Exception:
        return 0.0


def _redistribute_corridor_excess(
    excess_geom,
    cand_corr: Polygon,
    corr_idx: int,
    room_polys: Dict[int, Polygon],
    rooms: Sequence[VectorElement],
    target_areas: Optional[Dict[str, float]],
    bnd_area: float,
    is_meter_scale: bool,
    scale: float,
) -> Optional[Tuple[Dict[int, Polygon], float]]:
    """Partition carved corridor excess cleanly across adjacent unfixed interior rooms.

    Uses directional orthogonal sweeps from each face of an excess component so neighboring
    rooms expand as crisp rectangles rather than jagged notches, preserving 100% watertightness
    and 0 overlap. Returns `(updated_neighbor_polys, quality_score)` or `None` if no clean
    redistribution exists.
    """
    parts = _extract_poly_parts(excess_geom, min_area=1e-5)
    if not parts:
        return {}, 0.0

    # Candidate unfixed interior rooms (never modify fixed rooms, balconies, or the corridor itself)
    unfixed_nbrs = [
        idx
        for idx, r in enumerate(rooms)
        if idx != corr_idx and (not r.is_fixed) and r.type != "balcony" and idx in room_polys
    ]
    if not unfixed_nbrs:
        return None

    # Preferred room types to absorb extra space (habitable rooms > service rooms > tiny closets)
    _GROWTH_PREF: Dict[str, float] = {
        "bedroom": 1.15,
        "living": 1.10,
        "kitchen": 1.05,
        "foyer": 0.90,
        "bathroom": 0.80,
        "storage": 0.72,
        "stair": 0.65,
        "corridor": 0.50,
    }

    working_polys: Dict[int, Polygon] = dict(room_polys)
    modified_indices: Set[int] = set()
    total_quality = 0.0
    tol = 0.012

    for comp in parts:
        ex0, ey0, ex1, ey1 = comp.bounds
        ew = ex1 - ex0
        eh = ey1 - ey0
        if ew < 1e-4 or eh < 1e-4:
            continue

        # Try directional orthogonal sweeps from each of the 4 sides of `comp`
        side_lines = [
            ("south", LineString([(ex0, ey0), (ex1, ey0)]), 0),
            ("north", LineString([(ex0, ey1), (ex1, ey1)]), 0),
            ("west", LineString([(ex0, ey0), (ex0, ey1)]), 1),
            ("east", LineString([(ex1, ey0), (ex1, ey1)]), 1),
        ]

        best_assign: Optional[Dict[int, Polygon]] = None
        best_score = -1e9

        for side_name, sline, par_dim in side_lines:
            sbuf = sline.buffer(tol, cap_style=2)
            strips: List[Tuple[int, Polygon]] = []
            claimed_strips: List[Polygon] = []

            for n_idx in unfixed_nbrs:
                rp = working_polys[n_idx]
                try:
                    sh = rp.boundary.intersection(sbuf)
                except Exception:
                    continue
                if sh.is_empty or sh.length < 0.02:
                    continue
                sb = sh.bounds
                if par_dim == 0:
                    strip = comp.intersection(box(sb[0], ey0, sb[2], ey1))
                else:
                    strip = comp.intersection(box(ex0, sb[1], ex1, sb[3]))
                strip_parts = _extract_poly_parts(strip, min_area=1e-5)
                if not strip_parts:
                    continue
                strip_u = unary_union(strip_parts)
                if not strip_u.is_empty and strip_u.area > 1e-5:
                    strips.append((n_idx, strip_u))
                    claimed_strips.append(strip_u)

            if not strips:
                continue

            # Assign each strip (subtracting any prior overlap between strips)
            local_adds: Dict[int, Polygon] = {}
            covered = Polygon()
            for n_idx, st in strips:
                rem_st = st.difference(covered) if not covered.is_empty else st
                if rem_st.is_empty or rem_st.area <= 1e-5:
                    continue
                local_adds[n_idx] = unary_union([local_adds[n_idx], rem_st]) if n_idx in local_adds else rem_st
                covered = unary_union([covered, rem_st]) if not covered.is_empty else rem_st

            # Absorb any small leftover corner of `comp` into the adjacent unfixed room with longest contact
            leftover = comp.difference(covered) if not covered.is_empty else comp
            leftover_parts = _extract_poly_parts(leftover, min_area=1e-5)
            for lpart in leftover_parts:
                best_l_idx: Optional[int] = None
                best_l_len = 0.0
                for n_idx in unfixed_nbrs:
                    base_p = (
                        unary_union([working_polys[n_idx], local_adds[n_idx]])
                        if n_idx in local_adds
                        else working_polys[n_idx]
                    )
                    try:
                        sh_l = base_p.boundary.intersection(lpart.buffer(tol))
                        slen = float(sh_l.length) if not sh_l.is_empty else 0.0
                    except Exception:
                        slen = 0.0
                    if slen > best_l_len + 1e-4:
                        best_l_len = slen
                        best_l_idx = n_idx
                if best_l_idx is None or best_l_len < 0.02:
                    break
                local_adds[best_l_idx] = (
                    unary_union([local_adds[best_l_idx], lpart])
                    if best_l_idx in local_adds
                    else lpart
                )
                covered = unary_union([covered, lpart]) if not covered.is_empty else lpart

            # Require near-100% coverage of this excess component (zero new cavities!)
            if covered.area < 0.985 * comp.area:
                continue

            # Validate every modified neighbor polygon & score shape cleanliness
            trial_polys: Dict[int, Polygon] = {}
            valid_sweep = True
            sweep_score = 0.0

            for n_idx, add_geom in local_adds.items():
                orig_p = working_polys[n_idx]
                try:
                    merged = unary_union([orig_p, add_geom])
                except Exception:
                    valid_sweep = False
                    break
                if not isinstance(merged, Polygon) or merged.is_empty or not merged.is_valid or len(merged.interiors) > 0:
                    valid_sweep = False
                    break
                sp = merged.simplify(0.004, preserve_topology=True)
                if isinstance(sp, Polygon) and not sp.is_empty and sp.is_valid and len(sp.interiors) == 0:
                    merged = sp
                # Verify zero overlap with candidate corridor and all other rooms
                if merged.intersection(cand_corr).area > 1e-4:
                    valid_sweep = False
                    break
                sol_old = float(orig_p.area / max(orig_p.convex_hull.area, 1e-6))
                sol_new = float(merged.area / max(merged.convex_hull.area, 1e-6))
                if sol_new < min(0.70, sol_old - 0.12):
                    valid_sweep = False
                    break

                r_obj = rooms[n_idx]
                pref = _GROWTH_PREF.get(r_obj.type, 0.9)
                # Mildly penalize over-bloating small service rooms (bathroom/storage > 9.5 m²)
                bloat_pen = 0.0
                if is_meter_scale and r_obj.type in ("bathroom", "storage"):
                    new_area_m2 = float(merged.area) * (scale * scale)
                    if new_area_m2 > 9.5:
                        bloat_pen = 0.25 * (new_area_m2 - 9.5) / 5.0
                # Reward moving closer to target_area if specified
                ta_bonus = 0.0
                if target_areas and r_obj.id in target_areas and bnd_area > 1e-5:
                    ta = float(target_areas[r_obj.id])
                    if ta > 1e-3:
                        old_err = abs(math.sqrt(max(orig_p.area, 1e-6) / bnd_area) - ta)
                        new_err = abs(math.sqrt(max(merged.area, 1e-6) / bnd_area) - ta)
                        ta_bonus = 1.2 * (old_err - new_err)

                sweep_score += (1.5 * sol_new + 0.8 * (sol_new - sol_old) + 0.5 * pref + ta_bonus - bloat_pen) * (
                    add_geom.area / max(comp.area, 1e-6)
                )
                trial_polys[n_idx] = merged

            if not valid_sweep:
                continue

            # Check pairwise non-overlap among modified neighbors and untouched interior rooms
            for n_idx, mp in trial_polys.items():
                for o_idx, op in working_polys.items():
                    if o_idx == n_idx or o_idx == corr_idx or rooms[o_idx].type == "balcony":
                        continue
                    cmp_p = trial_polys.get(o_idx, op)
                    if mp.intersection(cmp_p).area > 1e-4:
                        valid_sweep = False
                        break
                if not valid_sweep:
                    break

            if valid_sweep and sweep_score > best_score:
                best_score = sweep_score
                best_assign = trial_polys

        if best_assign is None:
            return None

        for n_idx, mp in best_assign.items():
            working_polys[n_idx] = mp
            modified_indices.add(n_idx)
        total_quality += best_score

    return {idx: working_polys[idx] for idx in modified_indices}, total_quality / max(len(parts), 1)


def _slim_blocky_corridors(
    rooms: List[VectorElement],
    boundary: Optional[VectorElement],
    edges: Sequence,
    cf,
    target_areas: Optional[Dict[str, float]] = None,
    target_width_m: float = 1.40,
    trigger_width_m: float = 1.85,
) -> List[VectorElement]:
    """Reshape overly wide rectangular corridors into realistic tube-shaped or L-shaped hallways.

    Whenever an unfixed corridor has clear passage width > `trigger_width_m` (e.g. a 3x4m square),
    evaluates straight tubes (North/South/East/West/Center) and L-shapes (SW/SE/NW/NE) of width
    `~target_width_m` carved inside the corridor polygon, redistributing the excess area cleanly
    into adjacent unfixed interior rooms via orthogonal wall sweeps while guaranteeing:
      - 100% preserved graph connectivity with walkable door/passage wall lengths,
      - 0.0 fixed element drift,
      - 0.0 new overlaps and 0.0 new cavities (exact area conservation).
    """
    if not rooms:
        return rooms

    corr_indices = [i for i, r in enumerate(rooms) if r.type == "corridor" and not r.is_fixed]
    if not corr_indices:
        return rooms

    is_meter_scale = float(cf.scale) < 40.0
    scale = max(float(cf.scale), 1e-4)

    bnd_area = 0.0
    if boundary is not None:
        bp, _ = coords_to_valid_polygon(boundary.coords_norm)
        if not bp.is_empty:
            bnd_area = float(bp.area)
            bx1, by1, bx2, by2 = bp.bounds
            bspan = max(bx2 - bx1, by2 - by1, 1.0)
        else:
            bspan = 2.0
    else:
        bspan = 2.0

    if is_meter_scale:
        w_target = float(target_width_m) / scale
        w_trigger = float(trigger_width_m) / scale
        min_door_wall = 1.15 / scale
        min_bath_wall = 1.02 / scale
        min_adj_wall = 0.90 / scale
        min_corr_area = 2.2 / (scale * scale)
        min_neck_w = 1.08 / scale
    else:
        w_target = 0.10 * bspan
        w_trigger = 0.14 * bspan
        min_door_wall = 0.088 * bspan
        min_bath_wall = 0.078 * bspan
        min_adj_wall = 0.070 * bspan
        min_corr_area = 0.015 * bspan * bspan
        min_neck_w = 0.080 * bspan

    updated = list(rooms)
    room_polys: Dict[int, Polygon] = {}
    id_to_idx: Dict[str, int] = {}
    for i, r in enumerate(updated):
        id_to_idx[r.id] = i
        p, _ = coords_to_valid_polygon(r.coords_norm)
        if not p.is_empty and p.area > 1e-6:
            room_polys[i] = p

    if bnd_area <= 1e-5:
        bnd_area = sum(p.area for i, p in room_polys.items() if updated[i].type != "balcony")

    for corr_idx in corr_indices:
        corr_r = updated[corr_idx]
        corr_p = room_polys.get(corr_idx)
        if corr_p is None or corr_p.is_empty:
            continue

        # Already sleek (tube or L-shape <= trigger_width_m)? Leave untouched!
        orig_pw = _corridor_max_passage_width(corr_p)
        if orig_pw <= w_trigger:
            continue

        # Collect all graph-connected neighbors of this corridor & their required shared wall lengths
        required_contacts: List[Tuple[int, float]] = []
        seen_conn: Set[int] = set()
        for e in edges:
            other_id: Optional[str] = None
            if e.source == corr_r.id:
                other_id = e.target
            elif e.target == corr_r.id:
                other_id = e.source
            if other_id is None or other_id not in id_to_idx:
                continue
            o_idx = id_to_idx[other_id]
            if o_idx in seen_conn or o_idx not in room_polys:
                continue
            seen_conn.add(o_idx)
            # Only require contact for rooms that ALREADY touch the corridor before slimming
            orig_contact = _max_shared_wall_segment_len(corr_p, room_polys[o_idx])
            if orig_contact < 0.02:
                continue
            etype = getattr(e, "type", "via_door")
            o_type = updated[o_idx].type
            if etype == "adjacency":
                req_len = min(min_adj_wall, 0.85 * orig_contact)
            elif o_type in ("bathroom", "storage"):
                req_len = min(min_bath_wall, 0.90 * orig_contact)
            else:
                req_len = min(min_door_wall, 0.90 * orig_contact)
            required_contacts.append((o_idx, req_len))

        cx0, cy0, cx1, cy1 = corr_p.bounds
        cw = cx1 - cx0
        ch = cy1 - cy0
        w_use = min(w_target, 0.72 * min(cw, ch))
        if w_use < 0.75 * w_target:
            continue

        # Build candidate Tube (6) and L-shape (4) footprints inside `corr_p`
        south_band = box(cx0, cy0, cx1, cy0 + w_use)
        north_band = box(cx0, cy1 - w_use, cx1, cy1)
        west_band = box(cx0, cy0, cx0 + w_use, cy1)
        east_band = box(cx1 - w_use, cy0, cx1, cy1)
        mid_y = 0.5 * (cy0 + cy1)
        mid_x = 0.5 * (cx0 + cx1)
        mid_h_band = box(cx0, mid_y - 0.5 * w_use, cx1, mid_y + 0.5 * w_use)
        mid_v_band = box(mid_x - 0.5 * w_use, cy0, mid_x + 0.5 * w_use, cy1)

        raw_candidates: List[Tuple[str, Polygon]] = [
            ("tube_s", south_band),
            ("tube_n", north_band),
            ("tube_w", west_band),
            ("tube_e", east_band),
            ("tube_ch", mid_h_band),
            ("tube_cv", mid_v_band),
            ("L_sw", unary_union([south_band, west_band])),
            ("L_se", unary_union([south_band, east_band])),
            ("L_nw", unary_union([north_band, west_band])),
            ("L_ne", unary_union([north_band, east_band])),
        ]

        best_choice: Optional[Tuple[Polygon, Dict[int, Polygon]]] = None
        best_total_score = -1e9

        for cname, mask in raw_candidates:
            try:
                cand_geom = corr_p.intersection(mask)
            except Exception:
                continue
            if not isinstance(cand_geom, Polygon) or cand_geom.is_empty or not cand_geom.is_valid:
                continue
            if len(cand_geom.interiors) > 0:
                continue
            sp = cand_geom.simplify(0.004, preserve_topology=True)
            if isinstance(sp, Polygon) and not sp.is_empty and sp.is_valid and len(sp.interiors) == 0:
                cand_geom = sp
            if cand_geom.area < min_corr_area or cand_geom.area > 0.88 * corr_p.area:
                continue

            # Must genuinely slim the corridor without pinching it into a sub-1.08m bottleneck
            new_pw = _corridor_max_passage_width(cand_geom)
            if new_pw > min(w_trigger, orig_pw - 0.12 * w_target):
                continue
            # Reject pinched bottlenecks (eroding by half of min_neck_w must keep a single connected path)
            try:
                neck_check = cand_geom.buffer(-0.48 * min_neck_w)
                if neck_check.is_empty or not isinstance(neck_check, Polygon):
                    continue
            except Exception:
                pass

            try:
                excess = corr_p.difference(cand_geom)
            except Exception:
                continue
            if excess.is_empty or excess.area < 0.08 * corr_p.area:
                continue

            redist = _redistribute_corridor_excess(
                excess_geom=excess,
                cand_corr=cand_geom,
                corr_idx=corr_idx,
                room_polys=room_polys,
                rooms=updated,
                target_areas=target_areas,
                bnd_area=bnd_area,
                is_meter_scale=is_meter_scale,
                scale=scale,
            )
            if redist is None:
                continue
            mod_nbrs, redist_score = redist

            # Hard gate: every connected neighbor MUST preserve its walkable door/passage wall!
            contacts_ok = True
            for o_idx, req_len in required_contacts:
                op = mod_nbrs.get(o_idx, room_polys[o_idx])
                if _max_shared_wall_segment_len(cand_geom, op) < req_len - 1e-4:
                    contacts_ok = False
                    break
            if not contacts_ok:
                continue

            # Score candidate: clean neighbors + true hallway elongation (tube along long span or L-shape)
            is_tube = cname.startswith("tube_")
            is_edge_tube = cname in ("tube_s", "tube_n", "tube_w", "tube_e")
            shape_bonus = 0.25 if is_edge_tube else (0.12 if is_tube else 0.15)
            # Reward preserving the corridor's natural long run (tube elongation) instead of chopping it into a stub
            bx0, by0, bx1, by1 = cand_geom.bounds
            cand_long = max(bx1 - bx0, by1 - by0)
            cand_short = max(min(bx1 - bx0, by1 - by0), 1e-5)
            orig_long = max(cw, ch, 1e-5)
            span_keep = float(np.clip(cand_long / orig_long, 0.0, 1.0))
            elong_bonus = 0.75 * span_keep
            if is_tube:
                aspect = cand_long / cand_short
                if aspect >= 1.85:
                    elong_bonus += 0.35
                elif aspect < 1.55:
                    elong_bonus -= 0.45

            area_bonus = 0.0
            if target_areas and corr_r.id in target_areas and bnd_area > 1e-5:
                ta = float(target_areas[corr_r.id])
                if ta > 1e-3:
                    old_err = abs(math.sqrt(max(corr_p.area, 1e-6) / bnd_area) - ta)
                    new_err = abs(math.sqrt(max(cand_geom.area, 1e-6) / bnd_area) - ta)
                    area_bonus = 1.5 * (old_err - new_err)

            slim_bonus = 0.35 * (1.0 - cand_geom.area / max(corr_p.area, 1e-6))
            score = redist_score + shape_bonus + elong_bonus + area_bonus + slim_bonus
            if score > best_total_score:
                best_total_score = score
                best_choice = (cand_geom, mod_nbrs)

        if best_choice is not None:
            new_corr_poly, mod_nbrs = best_choice
            room_polys[corr_idx] = new_corr_poly
            c_pts = _canonicalize_ccw(np.asarray(new_corr_poly.exterior.coords[:-1], dtype=np.float32))
            updated[corr_idx] = VectorElement(
                id=corr_r.id,
                type=corr_r.type,
                coords=cf.denormalize(c_pts),
                coords_norm=c_pts,
                is_fixed=False,
                connected_rooms=corr_r.connected_rooms,
            )
            for n_idx, n_poly in mod_nbrs.items():
                room_polys[n_idx] = n_poly
                nr = updated[n_idx]
                n_pts = _canonicalize_ccw(np.asarray(n_poly.exterior.coords[:-1], dtype=np.float32))
                updated[n_idx] = VectorElement(
                    id=nr.id,
                    type=nr.type,
                    coords=cf.denormalize(n_pts),
                    coords_norm=n_pts,
                    is_fixed=False,
                    connected_rooms=nr.connected_rooms,
                )

    return updated


def _rectify_balconies(
    rooms: List[VectorElement],
    boundary: Optional[VectorElement],
    edges: Sequence,
    cf,
    target_areas: Optional[Dict[str, float]] = None,
    min_balcony_depth_m: float = 1.25,
    max_balcony_depth_m: float = 2.80,
    neighbor_buf: Optional[Polygon] = None,
) -> List[VectorElement]:
    """Snap unfixed exterior balconies flush to their connected room's exterior wall and enforce usable depth/area.

    Prevents detached or sliver balconies (e.g., 0.30 m deep) by anchoring the balcony's inner face
    to the connected room's exterior boundary segment and extruding outward into open air to meet
    at least `min_balcony_depth_m` and requested `target_area` without invading the interior boundary.
    """
    if boundary is None or not rooms:
        return rooms
    bnd_poly, bnd_valid = coords_to_valid_polygon(boundary.coords_norm)
    if not bnd_valid or bnd_poly.area <= 1e-5:
        return rooms

    balc_indices = [i for i, r in enumerate(rooms) if r.type == "balcony" and not r.is_fixed]
    if not balc_indices:
        return rooms

    is_meter_scale = float(cf.scale) < 40.0
    if is_meter_scale:
        min_d_norm = float(min_balcony_depth_m) / max(float(cf.scale), 1e-4)
        max_d_norm = float(max_balcony_depth_m) / max(float(cf.scale), 1e-4)
        min_w_norm = 1.50 / max(float(cf.scale), 1e-4)
    else:
        bx1, by1, bx2, by2 = bnd_poly.bounds
        bspan = max(bx2 - bx1, by2 - by1, 1.0)
        min_d_norm = 0.095 * bspan
        max_d_norm = 0.24 * bspan
        min_w_norm = 0.14 * bspan

    room_polys: Dict[str, Polygon] = {}
    room_types: Dict[str, str] = {}
    for r in rooms:
        p, _ = coords_to_valid_polygon(r.coords_norm)
        if not p.is_empty:
            room_polys[r.id] = p
            room_types[r.id] = r.type

    # Map each balcony -> connected interior room ids
    balc_neighbors: Dict[str, List[str]] = {}
    for e in edges:
        if room_types.get(e.source) == "balcony" and room_types.get(e.target) != "balcony":
            balc_neighbors.setdefault(e.source, []).append(e.target)
        elif room_types.get(e.target) == "balcony" and room_types.get(e.source) != "balcony":
            balc_neighbors.setdefault(e.target, []).append(e.source)

    updated = list(rooms)
    interior_union_polys = [p for rid, p in room_polys.items() if room_types.get(rid) != "balcony"]
    interior_union = unary_union(interior_union_polys) if interior_union_polys else Polygon()
    has_nbr_buf = neighbor_buf is not None and not neighbor_buf.is_empty
    placed_balc_polys: List[Polygon] = [
        room_polys[r.id] for r in rooms if r.type == "balcony" and r.is_fixed and r.id in room_polys
    ]

    for idx in balc_indices:
        r = updated[idx]
        bp_orig = room_polys.get(r.id)
        if bp_orig is None or bp_orig.is_empty:
            continue

        # Skip true recessed loggias (inside boundary AND disjoint from interior rooms).
        # If an unfixed balcony is buried overlapping an interior room, snap it outward!
        try:
            inside_frac = float(bp_orig.intersection(bnd_poly).area / max(bp_orig.area, 1e-6))
            int_ov_frac = (
                float(bp_orig.intersection(interior_union).area / max(bp_orig.area, 1e-6))
                if not interior_union.is_empty
                else 0.0
            )
        except Exception:
            inside_frac = 0.0
            int_ov_frac = 0.0
        if inside_frac > 0.70 and int_ov_frac <= 0.15:
            placed_balc_polys.append(bp_orig)
            continue

        # Candidate exterior segments on connected interior room(s), fallback to full boundary.
        # Prefer segments outside `neighbor_buf` when neighbor party walls block balconies.
        conn_ids = balc_neighbors.get(r.id, [])
        ext_geom = None
        if conn_ids:
            ext_parts = []
            for cid in conn_ids:
                cp = room_polys.get(cid)
                if cp is not None:
                    ext_parts.append(cp.boundary.intersection(bnd_poly.boundary))
            if ext_parts:
                ext_geom = unary_union(ext_parts)

        ext_segs: List[Tuple[np.ndarray, np.ndarray]] = []
        if ext_geom is not None and not ext_geom.is_empty:
            if has_nbr_buf:
                ext_segs = _extract_line_segments(ext_geom.difference(neighbor_buf))
            if not ext_segs:
                ext_segs = _extract_line_segments(ext_geom)
        if not ext_segs:
            if has_nbr_buf:
                ext_segs = _extract_line_segments(bnd_poly.boundary.difference(neighbor_buf))
            if not ext_segs:
                ext_segs = _extract_line_segments(bnd_poly.boundary)

        # Keep segments long enough to host a balcony
        valid_segs = [s for s in ext_segs if float(np.linalg.norm(s[1] - s[0])) >= 0.08]
        if not valid_segs:
            placed_balc_polys.append(bp_orig)
            continue

        c_pred = np.array([bp_orig.centroid.x, bp_orig.centroid.y], dtype=np.float32)

        # Pick nearest exterior segment to predicted balcony centroid
        best_seg = None
        best_dist = 1e9
        for p0, p1 in valid_segs:
            ls = LineString([p0.tolist(), p1.tolist()])
            d = float(Point(c_pred.tolist()).distance(ls))
            if d < best_dist:
                best_dist = d
                best_seg = (p0, p1)
        if best_seg is None:
            placed_balc_polys.append(bp_orig)
            continue

        p0, p1 = best_seg
        vec = p1 - p0
        seg_len = float(np.linalg.norm(vec))
        u = (vec / max(seg_len, 1e-6)).astype(np.float32)
        n_cand = np.array([-u[1], u[0]], dtype=np.float32)

        # Determine true outward normal pointing outside bnd_poly
        mid = 0.5 * (p0 + p1)
        eps = 0.02
        p_plus = Point((mid + eps * n_cand).tolist())
        p_minus = Point((mid - eps * n_cand).tolist())
        if bnd_poly.contains(p_plus) and not bnd_poly.contains(p_minus):
            out_n = -n_cand
        elif bnd_poly.contains(p_minus) and not bnd_poly.contains(p_plus):
            out_n = n_cand
        else:
            out_n = n_cand if float(np.dot(c_pred - mid, n_cand)) >= 0.0 else -n_cand

        # Project predicted balcony corners onto segment tangent and outward normal
        pts = r.coords_norm
        ts = (pts - p0) @ u
        ns = (pts - p0) @ out_n

        t0 = float(np.clip(ts.min(), 0.0, seg_len))
        t1 = float(np.clip(ts.max(), 0.0, seg_len))
        if t1 - t0 < min(min_w_norm, seg_len):
            tc = 0.5 * (t0 + t1)
            half_w = 0.5 * min(max(min_w_norm, t1 - t0), seg_len)
            t0 = float(np.clip(tc - half_w, 0.0, max(seg_len - 2.0 * half_w, 0.0)))
            t1 = min(seg_len, t0 + 2.0 * half_w)
        w_balc = max(t1 - t0, 0.06)

        d_pred = float(max(ns.max() - max(float(ns.min()), 0.0), 0.0))

        # Compute target depth from requested target_area (if provided) and enforce >= min_d_norm
        d_target = min_d_norm
        if target_areas and r.id in target_areas:
            ta = float(target_areas[r.id])
            if ta > 1e-3:
                target_area_norm = (ta * ta) * float(bnd_poly.area)
                d_target = target_area_norm / max(w_balc, 0.06)

        if d_pred < min_d_norm or (d_target > min_d_norm and d_pred < 0.72 * d_target):
            d_balc = float(np.clip(max(d_pred, d_target), min_d_norm, max_d_norm))
        else:
            d_balc = float(np.clip(d_pred, min_d_norm, max_d_norm))

        # Construct flush 4-corner orthogonal balcony polygon protruding outward by d_balc
        a0 = p0 + t0 * u
        a1 = p0 + t1 * u
        b1 = a1 + d_balc * out_n
        b0 = a0 + d_balc * out_n
        cand_pts = _canonicalize_ccw(np.array([a0, a1, b1, b0], dtype=np.float32))
        cand_poly, cand_valid = coords_to_valid_polygon(cand_pts)
        if not cand_valid or cand_poly.is_empty:
            placed_balc_polys.append(bp_orig)
            continue

        # Subtract interior boundary and any already-placed balcony to guarantee 0 overlap
        blockers = [bnd_poly] + placed_balc_polys
        try:
            clean_poly = cand_poly.difference(unary_union(blockers))
            if hasattr(clean_poly, "geoms"):
                sub = [g for g in clean_poly.geoms if isinstance(g, Polygon) and not g.is_empty]
                clean_poly = max(sub, key=lambda g: g.area) if sub else cand_poly
        except Exception:
            clean_poly = cand_poly

        if isinstance(clean_poly, Polygon) and not clean_poly.is_empty and clean_poly.is_valid and clean_poly.area >= 0.4 * cand_poly.area:
            sp = clean_poly.simplify(0.004, preserve_topology=True)
            if isinstance(sp, Polygon) and not sp.is_empty and sp.is_valid:
                clean_poly = sp
            final_pts = _canonicalize_ccw(np.asarray(clean_poly.exterior.coords[:-1], dtype=np.float32))
            updated[idx] = VectorElement(
                id=r.id,
                type=r.type,
                coords=cf.denormalize(final_pts),
                coords_norm=final_pts,
                is_fixed=False,
                connected_rooms=r.connected_rooms,
            )
            placed_balc_polys.append(clean_poly)
        else:
            placed_balc_polys.append(bp_orig)

    return updated


def _extract_line_segments(geom) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Extract clean, collinearly-merged 2D straight segments from a Shapely linear geometry."""
    if geom is None or geom.is_empty:
        return []

    raw_lines: List[LineString] = []

    def _collect(g) -> None:
        if isinstance(g, LineString):
            if g.length > 1e-4:
                raw_lines.append(g)
        elif isinstance(g, MultiLineString) or hasattr(g, "geoms"):
            for sub in g.geoms:
                _collect(sub)

    _collect(geom)
    if not raw_lines:
        return []

    try:
        merged = linemerge(raw_lines)
        merged_lines: List[LineString] = []
        if isinstance(merged, LineString):
            merged_lines = [merged]
        elif hasattr(merged, "geoms"):
            merged_lines = [g for g in merged.geoms if isinstance(g, LineString)]
    except Exception:
        merged_lines = raw_lines

    segs: List[Tuple[np.ndarray, np.ndarray]] = []
    for ls in merged_lines:
        ls_s = ls.simplify(0.002, preserve_topology=False)
        coords = np.asarray(ls_s.coords, dtype=np.float32)
        for i in range(len(coords) - 1):
            p0, p1 = coords[i], coords[i + 1]
            if float(np.linalg.norm(p1 - p0)) > 1e-3:
                segs.append((p0, p1))
    return segs


def _opening_center_and_half_len(coords_norm: np.ndarray) -> Tuple[np.ndarray, float]:
    """Return the centroid and half-length of an opening polygon."""
    pts = np.asarray(coords_norm, dtype=np.float32)
    center = pts.mean(axis=0)
    span_x = float(pts[:, 0].max() - pts[:, 0].min())
    span_y = float(pts[:, 1].max() - pts[:, 1].min())
    half_l = 0.5 * max(span_x, span_y)
    return center, half_l


def _build_oriented_opening_rect(
    p0: np.ndarray,
    u: np.ndarray,
    t_center: float,
    half_l: float,
    half_t: float,
) -> np.ndarray:
    n = np.array([-u[1], u[0]], dtype=np.float32)
    c = p0 + t_center * u
    rect = np.array(
        [
            c - half_l * u - half_t * n,
            c + half_l * u - half_t * n,
            c + half_l * u + half_t * n,
            c - half_l * u + half_t * n,
        ],
        dtype=np.float32,
    )
    return _canonicalize_ccw(rect)


# Architectural window sizing defaults (min_m, default_m, max_m, max_wall_fraction) by host room type
_EXTERIOR_WINDOW_SPECS_M: Dict[str, Tuple[float, float, float, float]] = {
    "living": (1.40, 1.80, 2.40, 0.62),
    "bedroom": (1.10, 1.40, 1.80, 0.60),
    "kitchen": (0.90, 1.20, 1.50, 0.60),
    "bathroom": (0.60, 0.70, 0.90, 0.55),
    "storage": (0.60, 0.75, 1.00, 0.55),
    "corridor": (0.60, 0.75, 1.00, 0.55),
    "foyer": (0.60, 0.75, 1.00, 0.55),
    "stair": (0.60, 0.80, 1.10, 0.55),
}


def _resolve_opening_sizing_norm(
    op_type: str,
    pred_hl: float,
    norm_per_m: float,
    room_types: Sequence[str],
    is_interior_two_room: bool = False,
) -> Tuple[float, float, float, float, float]:
    """Return consistent real-world architectural sizing in normalized coordinates.

    Returns:
        `(desired_half_l, min_half_l, max_wall_fraction, corner_margin, min_gap)`
    """
    pred_w_m = 2.0 * float(pred_hl) / max(norm_per_m, 1e-6)
    rt_set = set(room_types)

    if op_type == "front_door":
        target_w_m = 1.00
        min_w_m = 0.85
        return (
            0.5 * target_w_m * norm_per_m,
            0.5 * min_w_m * norm_per_m,
            0.80,
            0.12 * norm_per_m,
            0.15 * norm_per_m,
        )

    if op_type == "door":
        if "balcony" in rt_set:
            blended = 0.45 * float(np.clip(pred_w_m, 1.20, 1.80)) + 0.55 * 1.40
            target_w_m = round(blended * 10.0) / 10.0
            min_w_m = 0.90
            return (
                0.5 * target_w_m * norm_per_m,
                0.5 * min_w_m * norm_per_m,
                0.72,
                0.15 * norm_per_m,
                0.20 * norm_per_m,
            )
        if "bathroom" in rt_set or "storage" in rt_set:
            target_w_m = 0.80
            min_w_m = 0.72
        else:
            target_w_m = 0.90
            min_w_m = 0.78
        return (
            0.5 * target_w_m * norm_per_m,
            0.5 * min_w_m * norm_per_m,
            0.85,
            0.10 * norm_per_m,
            0.12 * norm_per_m,
        )

    # Window sizing (room-type aware & wall-proportional)
    if is_interior_two_room:
        min_m, def_m, max_m, max_frac = (1.00, 1.30, 1.80, 0.62)
        min_fit_m = 0.60
        margin_m = 0.20
    else:
        host_type = room_types[0] if room_types else "bedroom"
        min_m, def_m, max_m, max_frac = _EXTERIOR_WINDOW_SPECS_M.get(
            host_type, (1.00, 1.30, 1.70, 0.60)
        )
        min_fit_m = 0.55
        margin_m = 0.25

    blended_w = 0.40 * float(np.clip(pred_w_m, min_m, max_m)) + 0.60 * def_m
    target_w_m = round(blended_w * 20.0) / 20.0  # Clean 5 cm architectural increments
    return (
        0.5 * target_w_m * norm_per_m,
        0.5 * min_fit_m * norm_per_m,
        max_frac,
        margin_m * norm_per_m,
        0.30 * norm_per_m,
    )


def _place_opening_on_segments(
    pred_center: np.ndarray,
    desired_half_l: float,
    half_t: float,
    segments: Sequence[Tuple[np.ndarray, np.ndarray]],
    placed_polys: List[Polygon],
    min_seg_len: float = 0.045,
    corner_margin: float = 0.015,
    min_gap: float = 0.012,
    forbidden_polys: Optional[Sequence[Polygon]] = None,
    min_half_l: Optional[float] = None,
    max_wall_fraction: float = 0.90,
) -> Tuple[Optional[np.ndarray], bool]:
    """Project and clamp an opening onto the nearest wall segment with consistent architectural bounds."""
    candidates: List[Tuple[float, np.ndarray, np.ndarray, float, float, float]] = []
    req_min_len = max(2.0 * float(min_half_l), 0.03) if min_half_l is not None else 0.03

    for p0, p1 in segments:
        vec = p1 - p0
        seg_len = float(np.linalg.norm(vec))
        if seg_len < max(min_seg_len, req_min_len):
            continue
        u = (vec / seg_len).astype(np.float32)
        eff_margin = min(corner_margin, 0.15 * seg_len)
        avail_len = seg_len - 2.0 * eff_margin
        if avail_len < req_min_len:
            # Relax corner margin slightly on tight walls before giving up
            eff_margin = min(eff_margin, 0.5 * max(seg_len - req_min_len, 0.0))
            avail_len = seg_len - 2.0 * eff_margin
        if avail_len < req_min_len:
            continue
        cap_len = max(req_min_len, min(avail_len, float(max_wall_fraction) * seg_len))
        eff_hl = min(desired_half_l, 0.5 * cap_len)

        # Projection of pred_center onto segment
        t_raw = float(np.dot(pred_center - p0, u))
        t_clamped = float(np.clip(t_raw, eff_margin + eff_hl, seg_len - eff_margin - eff_hl))
        proj_pt = p0 + t_clamped * u
        dist = float(np.linalg.norm(pred_center - proj_pt))

        # Collect occupied [a, b] intervals on this segment from already-placed openings
        occ: List[Tuple[float, float]] = []
        seg_line = LineString([p0.tolist(), p1.tolist()])
        for op_p in placed_polys:
            if op_p.is_empty:
                continue
            if op_p.distance(seg_line) > half_t * 2.5:
                continue
            op_pts = np.asarray(op_p.exterior.coords[:-1], dtype=np.float32)
            ts = (op_pts - p0) @ u
            a = max(eff_margin, float(ts.min()) - min_gap)
            b = min(seg_len - eff_margin, float(ts.max()) + min_gap)
            if b > a:
                occ.append((a, b))

        # Merge occupied intervals and compute free intervals
        occ.sort()
        merged_occ: List[Tuple[float, float]] = []
        for a, b in occ:
            if merged_occ and a <= merged_occ[-1][1]:
                merged_occ[-1] = (merged_occ[-1][0], max(merged_occ[-1][1], b))
            else:
                merged_occ.append((a, b))

        free_intervals: List[Tuple[float, float]] = []
        cursor = eff_margin
        for a, b in merged_occ:
            if a - cursor >= req_min_len:
                free_intervals.append((cursor, a))
            cursor = max(cursor, b)
        if (seg_len - eff_margin) - cursor >= req_min_len:
            free_intervals.append((cursor, seg_len - eff_margin))

        for fa, fb in free_intervals:
            flen = fb - fa
            if flen < req_min_len:
                continue
            hl = min(eff_hl, 0.5 * flen)
            if min_half_l is not None and hl < float(min_half_l) - 1e-5:
                continue
            t_best = float(np.clip(t_raw, fa + hl, fb - hl))
            pt_best = p0 + t_best * u
            if forbidden_polys:
                pt_geom = Point(pt_best.tolist())
                # Reject placements whose midpoint straddles a 3rd unrelated interior room
                hits_third = any(fp.distance(pt_geom) < max(half_t * 0.65, 0.006) for fp in forbidden_polys)
                if hits_third:
                    # Try midpoint of free interval as an alternative away from T-junction corner
                    t_mid = 0.5 * (fa + fb)
                    pt_mid = p0 + t_mid * u
                    pt_mid_g = Point(pt_mid.tolist())
                    if any(fp.distance(pt_mid_g) < max(half_t * 0.65, 0.006) for fp in forbidden_polys):
                        continue
                    t_best = t_mid
                    pt_best = pt_mid
            d_best = float(np.linalg.norm(pred_center - pt_best))
            candidates.append((d_best, p0, u, t_best, hl, seg_len))

    if not candidates:
        return None, False

    candidates.sort(key=lambda item: item[0])
    _, p0, u, t_best, hl, _ = candidates[0]
    rect = _build_oriented_opening_rect(p0, u, t_best, hl, half_t)
    return rect, True


def _ground_openings_to_walls(
    openings: List[VectorElement],
    rooms: List[VectorElement],
    boundary: Optional[VectorElement],
    cf,
    global_wxs: np.ndarray,
    global_wys: np.ndarray,
    neighbor_buf: Optional[Polygon] = None,
    block_front_door: bool = False,
    ext_wall_m: Optional[float] = None,
    int_wall_m: Optional[float] = None,
) -> Tuple[List[VectorElement], float, float, int]:
    """Ground every unfixed opening onto its geometrically valid wall segment with consistent architectural widths.

    - Fixed openings are preserved verbatim (0.0 drift).
    - `front_door`: consistent 1.00m entry door placed on the entry room's free exterior boundary wall.
    - 2-room `door`: consistent architectural width (0.90m standard, 0.80m bathroom/storage, 1.20-1.80m balcony)
      placed strictly on the real shared wall between the two connected rooms.
    - Exterior `window` (1-room) & interior `via_window`: room-type-aware, wall-proportional width snapped to
      5 cm increments, excluding balconies and blocked `neighbor_buf` party walls.
    - Returns `(final_openings, opening_grounded_rate, door_grounded_rate, neighbor_blocked_count)`.
    """
    if not openings:
        return [], 1.0, 1.0, 0

    is_meter_scale = float(cf.scale) < 40.0
    norm_per_m = (1.0 / max(float(cf.scale), 1e-4)) if is_meter_scale else (1.0 / 6.5)
    eff_ext_m = float(ext_wall_m) if (ext_wall_m is not None and ext_wall_m > 0) else 0.20
    eff_int_m = float(int_wall_m) if (int_wall_m is not None and int_wall_m > 0) else 0.10
    ext_half_t = float(np.clip(0.5 * eff_ext_m * norm_per_m, 0.008, 0.024)) if is_meter_scale else 0.015
    int_half_t = float(np.clip(0.5 * eff_int_m * norm_per_m, 0.006, 0.018)) if is_meter_scale else 0.014

    room_by_id: Dict[str, VectorElement] = {r.id: r for r in rooms}
    room_polys: Dict[str, Polygon] = {}
    balcony_polys: List[Polygon] = []
    for r in rooms:
        p, _ = coords_to_valid_polygon(r.coords_norm)
        if not p.is_empty:
            room_polys[r.id] = p
            if r.type == "balcony":
                balcony_polys.append(p)

    balcony_buf = unary_union(balcony_polys).buffer(0.02) if balcony_polys else Polygon()

    bnd_poly: Optional[Polygon] = None
    if boundary is not None:
        bp, _ = coords_to_valid_polygon(boundary.coords_norm)
        if not bp.is_empty:
            bnd_poly = bp

    def _priority(op: VectorElement) -> int:
        if op.is_fixed:
            return 0
        if not op.connected_rooms:
            return 4
        if op.type == "front_door":
            return 1
        if len(op.connected_rooms) >= 2:
            return 2
        return 3  # exterior windows last so doors & front_door claim wall space first

    indexed_ops = list(enumerate(openings))
    indexed_ops.sort(key=lambda pair: (_priority(pair[1]), pair[0]))

    placed_results: Dict[int, Optional[VectorElement]] = {}
    placed_polys: List[Polygon] = []
    grounded_count = 0
    total_tracked = 0
    door_grounded_count = 0
    door_tracked = 0
    neighbor_blocked_count = 0
    has_nbr_buf = neighbor_buf is not None and not neighbor_buf.is_empty

    for orig_idx, op in indexed_ops:
        is_door_like = op.type in ("front_door", "door")
        if op.is_fixed:
            el = VectorElement(
                id=op.id,
                type=op.type,
                coords=op.coords.copy(),
                coords_norm=op.coords_norm.copy(),
                is_fixed=True,
                connected_rooms=op.connected_rooms,
            )
            placed_results[orig_idx] = el
            p, _ = coords_to_valid_polygon(op.coords_norm)
            if not p.is_empty:
                placed_polys.append(p)
            grounded_count += 1
            total_tracked += 1
            if is_door_like:
                door_grounded_count += 1
                door_tracked += 1
            continue

        # Legacy fallback when connected_rooms is not populated
        if not op.connected_rooms:
            op_norm = _rectify_opening_norm(op.coords_norm)
            op_norm = _snap_opening_to_wall_lines(op_norm, global_wxs, global_wys)
            el = VectorElement(
                id=op.id,
                type=op.type,
                coords=cf.denormalize(op_norm),
                coords_norm=op_norm,
                is_fixed=False,
                connected_rooms=op.connected_rooms,
            )
            placed_results[orig_idx] = el
            p, _ = coords_to_valid_polygon(op_norm)
            if not p.is_empty:
                placed_polys.append(p)
            grounded_count += 1
            total_tracked += 1
            if is_door_like:
                door_grounded_count += 1
                door_tracked += 1
            continue

        total_tracked += 1
        if is_door_like:
            door_tracked += 1
        pred_center, pred_hl = _opening_center_and_half_len(op.coords_norm)

        # Case A: Front door on entry room -> non-balcony exterior wall
        if op.type == "front_door":
            rid = op.connected_rooms[0]
            rp = room_polys.get(rid)
            segs: List[Tuple[np.ndarray, np.ndarray]] = []
            if rp is not None and bnd_poly is not None:
                ext_raw = rp.boundary.intersection(bnd_poly.boundary)
                ext_free = ext_raw.difference(balcony_buf) if not balcony_buf.is_empty else ext_raw
                if block_front_door and has_nbr_buf:
                    ext_open = ext_free.difference(neighbor_buf)
                    segs = _extract_line_segments(ext_open)
                    if not segs:
                        segs = _extract_line_segments(ext_free)
                else:
                    segs = _extract_line_segments(ext_free)
                if not segs:
                    # Fallback to any exterior wall of the entry room if completely balcony-wrapped
                    segs = _extract_line_segments(ext_raw)
            elif rp is not None:
                # Unconstrained without boundary: exterior wall is entry room boundary minus all other rooms
                others = [p for k, p in room_polys.items() if k != rid]
                other_u = unary_union(others).buffer(0.015) if others else Polygon()
                ext_raw = rp.boundary.difference(other_u) if not other_u.is_empty else rp.boundary
                ext_free = ext_raw.difference(balcony_buf) if not balcony_buf.is_empty else ext_raw
                if block_front_door and has_nbr_buf:
                    segs = _extract_line_segments(ext_free.difference(neighbor_buf))
                if not segs:
                    segs = _extract_line_segments(ext_free)
                if not segs:
                    segs = _extract_line_segments(ext_raw)

            r_obj = room_by_id.get(rid)
            r_types = [r_obj.type] if r_obj is not None else []
            desired_hl, min_hl, max_frac, c_margin, m_gap = _resolve_opening_sizing_norm(
                op_type="front_door",
                pred_hl=pred_hl,
                norm_per_m=norm_per_m,
                room_types=r_types,
            )
            rect, ok = _place_opening_on_segments(
                pred_center,
                desired_hl,
                half_t=ext_half_t,
                segments=segs,
                placed_polys=placed_polys,
                min_seg_len=2.0 * min_hl,
                corner_margin=c_margin,
                min_gap=m_gap,
                min_half_l=min_hl,
                max_wall_fraction=max_frac,
            )
            if ok and rect is not None:
                el = VectorElement(
                    id=op.id,
                    type=op.type,
                    coords=cf.denormalize(rect),
                    coords_norm=rect,
                    is_fixed=False,
                    connected_rooms=op.connected_rooms,
                )
                placed_results[orig_idx] = el
                p, _ = coords_to_valid_polygon(rect)
                if not p.is_empty:
                    placed_polys.append(p)
                grounded_count += 1
                door_grounded_count += 1
            else:
                op_norm = _rectify_opening_norm(op.coords_norm)
                op_norm = _snap_opening_to_wall_lines(op_norm, global_wxs, global_wys)
                placed_results[orig_idx] = VectorElement(
                    id=op.id,
                    type=op.type,
                    coords=cf.denormalize(op_norm),
                    coords_norm=op_norm,
                    is_fixed=False,
                    connected_rooms=op.connected_rooms,
                )
            continue

        # Case B: Two-room door or interior window -> exact shared wall between r1 and r2
        if len(op.connected_rooms) >= 2:
            r1_id, r2_id = op.connected_rooms[0], op.connected_rooms[1]
            p1, p2 = room_polys.get(r1_id), room_polys.get(r2_id)
            r1_obj, r2_obj = room_by_id.get(r1_id), room_by_id.get(r2_id)
            involves_balcony = (
                (r1_obj is not None and r1_obj.type == "balcony")
                or (r2_obj is not None and r2_obj.type == "balcony")
            )
            segs = []
            if p1 is not None and p2 is not None:
                shared = p1.boundary.intersection(p2.boundary)
                segs = _extract_line_segments(shared)
                if not segs:
                    # Tiny numerical snap for interior walls; cross-boundary tolerance ONLY for balconies
                    tol = 0.020 if involves_balcony else 0.004
                    raw_cand = _extract_line_segments(p1.boundary.intersection(p2.buffer(tol)))
                    if not raw_cand:
                        raw_cand = _extract_line_segments(p2.boundary.intersection(p1.buffer(tol)))
                    # Verify each segment midpoint truly lies near BOTH rooms (blocks single-corner fake walls)
                    for s0, s1 in raw_cand:
                        mid_pt = Point((0.5 * (s0 + s1)).tolist())
                        if p1.distance(mid_pt) <= tol * 1.5 and p2.distance(mid_pt) <= tol * 1.5:
                            segs.append((s0, s1))

            conn_types = [
                obj.type for obj in (r1_obj, r2_obj) if obj is not None
            ]
            desired_hl, min_hl, max_frac, c_margin, m_gap = _resolve_opening_sizing_norm(
                op_type=op.type,
                pred_hl=pred_hl,
                norm_per_m=norm_per_m,
                room_types=conn_types,
                is_interior_two_room=True,
            )

            third_rooms = [
                rp
                for rid, rp in room_polys.items()
                if rid not in (r1_id, r2_id)
                and (rid in room_by_id and room_by_id[rid].type != "balcony")
            ]
            rect, ok = _place_opening_on_segments(
                pred_center,
                desired_hl,
                half_t=ext_half_t if involves_balcony else int_half_t,
                segments=segs,
                placed_polys=placed_polys,
                min_seg_len=2.0 * min_hl,
                corner_margin=c_margin,
                min_gap=m_gap,
                forbidden_polys=third_rooms if not involves_balcony else None,
                min_half_l=min_hl,
                max_wall_fraction=max_frac,
            )
            if ok and rect is not None:
                el = VectorElement(
                    id=op.id,
                    type=op.type,
                    coords=cf.denormalize(rect),
                    coords_norm=rect,
                    is_fixed=False,
                    connected_rooms=op.connected_rooms,
                )
                placed_results[orig_idx] = el
                p, _ = coords_to_valid_polygon(rect)
                if not p.is_empty:
                    placed_polys.append(p)
                grounded_count += 1
                if is_door_like:
                    door_grounded_count += 1
            else:
                # Rooms do not share a valid walkable wall; omit floating/corner-pinched opening
                placed_results[orig_idx] = None
            continue

        # Case C: Exterior window on a single room -> free exterior wall (excluding balconies & neighbor walls)
        rid = op.connected_rooms[0]
        rp = room_polys.get(rid)
        segs = []
        had_non_nbr_ext = False
        if rp is not None and bnd_poly is not None:
            ext_raw = rp.boundary.intersection(bnd_poly.boundary)
            ext_free = ext_raw.difference(balcony_buf) if not balcony_buf.is_empty else ext_raw
            pre_nbr_segs = _extract_line_segments(ext_free)
            if has_nbr_buf:
                ext_open = ext_free.difference(neighbor_buf)
                segs = _extract_line_segments(ext_open)
                had_non_nbr_ext = bool(pre_nbr_segs) and not bool(segs)
            else:
                segs = pre_nbr_segs
        elif rp is not None:
            # Unconstrained without boundary: exterior wall is room boundary minus other interior rooms
            others = [p for k, p in room_polys.items() if k != rid]
            other_u = unary_union(others).buffer(0.015) if others else Polygon()
            ext_free = rp.boundary.difference(other_u) if not other_u.is_empty else rp.boundary
            pre_nbr_segs = _extract_line_segments(ext_free)
            if has_nbr_buf:
                ext_open = ext_free.difference(neighbor_buf)
                segs = _extract_line_segments(ext_open)
                had_non_nbr_ext = bool(pre_nbr_segs) and not bool(segs)
            else:
                segs = pre_nbr_segs

        r_obj = room_by_id.get(rid)
        r_types = [r_obj.type] if r_obj is not None else []
        desired_hl, min_hl, max_frac, c_margin, m_gap = _resolve_opening_sizing_norm(
            op_type="window",
            pred_hl=pred_hl,
            norm_per_m=norm_per_m,
            room_types=r_types,
            is_interior_two_room=False,
        )
        rect, ok = _place_opening_on_segments(
            pred_center,
            desired_hl,
            half_t=ext_half_t,
            segments=segs,
            placed_polys=placed_polys,
            min_seg_len=2.0 * min_hl,
            corner_margin=c_margin,
            min_gap=m_gap,
            min_half_l=min_hl,
            max_wall_fraction=max_frac,
        )
        if ok and rect is not None:
            el = VectorElement(
                id=op.id,
                type=op.type,
                coords=cf.denormalize(rect),
                coords_norm=rect,
                is_fixed=False,
                connected_rooms=op.connected_rooms,
            )
            placed_results[orig_idx] = el
            p, _ = coords_to_valid_polygon(rect)
            if not p.is_empty:
                placed_polys.append(p)
            grounded_count += 1
        else:
            if had_non_nbr_ext:
                neighbor_blocked_count += 1
            # Prune redundant unplaceable window rather than dumping it across a balcony, neighbor wall, or void
            placed_results[orig_idx] = None

    final_openings = [
        placed_results[i] for i in range(len(openings)) if placed_results.get(i) is not None
    ]
    grounded_rate = float(grounded_count) / max(total_tracked, 1)
    door_grounded_rate = float(door_grounded_count) / max(door_tracked, 1) if door_tracked > 0 else 1.0
    return final_openings, grounded_rate, door_grounded_rate, neighbor_blocked_count


def _snap_opening_to_wall_lines(
    op_norm: np.ndarray,
    wall_xs: np.ndarray,
    wall_ys: np.ndarray,
    snap_tol: float = 0.045,
) -> np.ndarray:
    """Center a rectified axis-aligned opening onto the nearest wall line within `snap_tol`."""
    if len(op_norm) != 4:
        return op_norm
    xmin, ymin = float(op_norm[:, 0].min()), float(op_norm[:, 1].min())
    xmax, ymax = float(op_norm[:, 0].max()), float(op_norm[:, 1].max())
    span_x = xmax - xmin
    span_y = ymax - ymin

    pts = op_norm.copy()
    if span_x >= span_y and wall_ys.size > 0:
        cy = 0.5 * (ymin + ymax)
        snapped_y, ok = _snap_scalar_to_anchors(cy, wall_ys, snap_tol)
        if ok:
            pts[:, 1] += snapped_y - cy
    elif span_y > span_x and wall_xs.size > 0:
        cx = 0.5 * (xmin + xmax)
        snapped_x, ok = _snap_scalar_to_anchors(cx, wall_xs, snap_tol)
        if ok:
            pts[:, 0] += snapped_x - cx
    return _canonicalize_ccw(pts)


def cleanup_vector_floorplan(
    plan: VectorFloorplan,
    ortho_tol: float = 0.025,
    anchor_tol: float = 0.024,
    simplify_tol: float = 0.012,
    rectify_openings: bool = True,
    snap_shared_walls: bool = True,
    shared_wall_tol: float = 0.045,
    resolve_overlaps: bool = True,
    fill_cavities: bool = True,
    slim_corridors: bool = True,
    ground_openings: bool = True,
    rectify_balconies: bool = True,
    target_areas: Optional[Dict[str, float]] = None,
    raw_overlap_ratio: Optional[float] = None,
    raw_outside_boundary_ratio: Optional[float] = None,
) -> VectorFloorplan:
    """Apply non-destructive geometric cleanup to unfixed elements while preserving 0.0 fixed drift.

    - Fixed elements (`is_fixed=True`) are copied verbatim (guaranteed 0.0 coordinate drift) and
      provide exact X/Y anchor lines for unfixed room walls to snap against.
    - Unfixed rooms and unfixed boundaries are axis-aligned and simplified to eliminate jaggies
      and micro-notches.
    - When `snap_shared_walls=True`, parallel facing room walls within `shared_wall_tol` snap
      onto a single shared wall line, eliminating double-wall gaps.
    - When `resolve_overlaps=True`, pairwise overlaps between interior rooms are partitioned
      cleanly so residual overlap drops to ~0.0.
    - Unfixed doors, windows, and front doors are rectified into crisp rectangles centered on walls.
    """
    cf = plan.coord_frame

    # Measure raw pre-cleanup overlap/outside leakage before modifying polygons (for honest MCS)
    if raw_overlap_ratio is None or raw_outside_boundary_ratio is None:
        calc_raw_ov, calc_raw_out = compute_raw_geometry_penalties(plan)
        if raw_overlap_ratio is None:
            raw_overlap_ratio = calc_raw_ov
        if raw_outside_boundary_ratio is None:
            raw_outside_boundary_ratio = calc_raw_out

    # Collect fixed X/Y anchor coordinates (fixed boundary + fixed rooms)
    anchor_x_list: List[np.ndarray] = []
    anchor_y_list: List[np.ndarray] = []
    if plan.boundary is not None and plan.boundary.is_fixed:
        anchor_x_list.append(plan.boundary.coords_norm[:, 0])
        anchor_y_list.append(plan.boundary.coords_norm[:, 1])
    for r in plan.rooms:
        if r.is_fixed:
            anchor_x_list.append(r.coords_norm[:, 0])
            anchor_y_list.append(r.coords_norm[:, 1])

    anchor_xs = np.unique(np.concatenate(anchor_x_list)) if anchor_x_list else np.empty(0, dtype=np.float32)
    anchor_ys = np.unique(np.concatenate(anchor_y_list)) if anchor_y_list else np.empty(0, dtype=np.float32)

    # 1. Boundary
    new_boundary: Optional[VectorElement] = None
    if plan.boundary is not None:
        if plan.boundary.is_fixed:
            new_boundary = VectorElement(
                id=plan.boundary.id,
                type=plan.boundary.type,
                coords=plan.boundary.coords.copy(),
                coords_norm=plan.boundary.coords_norm.copy(),
                is_fixed=True,
                connected_rooms=plan.boundary.connected_rooms,
            )
        else:
            b_norm = _ortho_align_polygon_norm(
                plan.boundary.coords_norm,
                anchor_xs=anchor_xs,
                anchor_ys=anchor_ys,
                ortho_tol=ortho_tol,
                anchor_tol=anchor_tol,
                simplify_tol=simplify_tol,
            )
            new_boundary = VectorElement(
                id=plan.boundary.id,
                type=plan.boundary.type,
                coords=cf.denormalize(b_norm),
                coords_norm=b_norm,
                is_fixed=False,
                connected_rooms=plan.boundary.connected_rooms,
            )
            # Use cleaned unfixed boundary edges as anchors for rooms too
            anchor_xs = np.unique(np.concatenate([anchor_xs, b_norm[:, 0]]))
            anchor_ys = np.unique(np.concatenate([anchor_ys, b_norm[:, 1]]))

    # 2. Rooms: per-polygon orthogonal alignment (including slanted-edge elbow rectification)
    bnd_poly_norm: Optional[Polygon] = None
    if new_boundary is not None:
        bp_n, _ = coords_to_valid_polygon(new_boundary.coords_norm)
        if not bp_n.is_empty:
            bnd_poly_norm = bp_n

    new_rooms: List[VectorElement] = []
    for r in plan.rooms:
        if r.is_fixed:
            new_rooms.append(
                VectorElement(
                    id=r.id,
                    type=r.type,
                    coords=r.coords.copy(),
                    coords_norm=r.coords_norm.copy(),
                    is_fixed=True,
                    connected_rooms=r.connected_rooms,
                )
            )
        else:
            r_norm = _ortho_align_polygon_norm(
                r.coords_norm,
                anchor_xs=anchor_xs,
                anchor_ys=anchor_ys,
                ortho_tol=ortho_tol,
                anchor_tol=anchor_tol,
                simplify_tol=simplify_tol,
                bnd_poly=bnd_poly_norm if r.type != "balcony" else None,
                rectify_diagonals=True,
            )
            new_rooms.append(
                VectorElement(
                    id=r.id,
                    type=r.type,
                    coords=cf.denormalize(r_norm),
                    coords_norm=r_norm,
                    is_fixed=False,
                    connected_rooms=r.connected_rooms,
                )
            )

    # 2b. Cross-room shared-wall snapping (merges double walls onto one clean centerline)
    if snap_shared_walls and len(new_rooms) > 1:
        new_rooms = _snap_shared_room_walls(
            new_rooms, new_boundary, cf=cf, shared_wall_tol=shared_wall_tol
        )

    # 2c. Exact non-overlap partitioning across interior rooms (balanced bisection + residual cleanup)
    if resolve_overlaps and len(new_rooms) > 0:
        new_rooms = _resolve_interior_room_overlaps(
            new_rooms, new_boundary, cf=cf, target_areas=target_areas
        )

    # 2d. Absorb dead-space wall cavities inside boundary into adjacent unfixed interior rooms
    if fill_cavities and new_boundary is not None and len(new_rooms) > 0:
        new_rooms = _fill_boundary_cavities(new_rooms, new_boundary, cf=cf)

    # 2d-bis. Slim overly wide blocky corridors into realistic tube-shaped or L-shaped hallways
    if slim_corridors and len(new_rooms) > 1:
        new_rooms = _slim_blocky_corridors(
            new_rooms, new_boundary, edges=plan.edges, cf=cf, target_areas=target_areas
        )

    # Build neighbor party-wall buffer once (used by both balcony rectification and opening grounding)
    eff_nbr = plan.site.neighbor if plan.site is not None else None
    nbr_buf = (
        _build_neighbor_blocked_geom_norm(
            neighbor=eff_nbr,
            boundary=new_boundary,
            rooms=new_rooms,
            cf=cf,
            tol=0.028,
            coords_are_normalized=False,
        )
        if eff_nbr is not None and not eff_nbr.is_empty
        else Polygon()
    )

    # 2e. Snap exterior balconies flush to connected walls (avoiding blocked neighbor facades)
    if rectify_balconies and new_boundary is not None and len(new_rooms) > 0:
        balc_nbr = nbr_buf if (eff_nbr is not None and eff_nbr.block_balconies and not nbr_buf.is_empty) else None
        new_rooms = _rectify_balconies(
            new_rooms,
            new_boundary,
            edges=plan.edges,
            cf=cf,
            target_areas=target_areas,
            neighbor_buf=balc_nbr,
        )

    # Collect cleaned wall lines for opening alignment
    room_by_id = {r.id: r for r in new_rooms}
    all_wall_xs = [r.coords_norm[:, 0] for r in new_rooms]
    all_wall_ys = [r.coords_norm[:, 1] for r in new_rooms]
    if new_boundary is not None:
        all_wall_xs.append(new_boundary.coords_norm[:, 0])
        all_wall_ys.append(new_boundary.coords_norm[:, 1])
    global_wxs = np.unique(np.concatenate(all_wall_xs)) if all_wall_xs else np.empty(0, dtype=np.float32)
    global_wys = np.unique(np.concatenate(all_wall_ys)) if all_wall_ys else np.empty(0, dtype=np.float32)

    # 3. Openings: geometry-grounded placement on shared/exterior walls (respecting neighbor walls)
    opening_grounded_rate = 1.0
    door_grounded_rate = 1.0
    neighbor_blocked_count = 0
    if rectify_openings and ground_openings:
        new_openings, opening_grounded_rate, door_grounded_rate, neighbor_blocked_count = _ground_openings_to_walls(
            openings=plan.openings,
            rooms=new_rooms,
            boundary=new_boundary,
            cf=cf,
            global_wxs=global_wxs,
            global_wys=global_wys,
            neighbor_buf=nbr_buf if not nbr_buf.is_empty else None,
            block_front_door=bool(eff_nbr.block_front_door) if eff_nbr is not None else False,
            ext_wall_m=plan.site.ext_wall_m if plan.site is not None else None,
            int_wall_m=plan.site.int_wall_m if plan.site is not None else None,
        )
    else:
        new_openings = []
        for op in plan.openings:
            if op.is_fixed or not rectify_openings:
                new_openings.append(
                    VectorElement(
                        id=op.id,
                        type=op.type,
                        coords=op.coords.copy(),
                        coords_norm=op.coords_norm.copy(),
                        is_fixed=op.is_fixed,
                        connected_rooms=op.connected_rooms,
                    )
                )
            else:
                op_norm = _rectify_opening_norm(op.coords_norm)
                local_xs: List[np.ndarray] = []
                local_ys: List[np.ndarray] = []
                for rid in op.connected_rooms:
                    if rid in room_by_id:
                        local_xs.append(room_by_id[rid].coords_norm[:, 0])
                        local_ys.append(room_by_id[rid].coords_norm[:, 1])
                if (len(op.connected_rooms) <= 1 or op.type == "front_door") and new_boundary is not None:
                    local_xs.append(new_boundary.coords_norm[:, 0])
                    local_ys.append(new_boundary.coords_norm[:, 1])
                wxs = np.unique(np.concatenate(local_xs)) if local_xs else global_wxs
                wys = np.unique(np.concatenate(local_ys)) if local_ys else global_wys
                op_norm = _snap_opening_to_wall_lines(op_norm, wxs, wys)

                new_openings.append(
                    VectorElement(
                        id=op.id,
                        type=op.type,
                        coords=cf.denormalize(op_norm),
                        coords_norm=op_norm,
                        is_fixed=False,
                        connected_rooms=op.connected_rooms,
                    )
                )

    cleaned = VectorFloorplan(
        rooms=new_rooms,
        openings=new_openings,
        boundary=new_boundary,
        edges=list(plan.edges),
        coord_frame=cf,
        plan_id=plan.plan_id,
        site=plan.site,
    )
    cleaned.metrics = compute_layout_metrics(
        cleaned,
        opening_grounded_rate=opening_grounded_rate,
        door_grounded_rate=door_grounded_rate,
        raw_overlap_ratio=raw_overlap_ratio,
        raw_outside_boundary_ratio=raw_outside_boundary_ratio,
        target_areas=target_areas,
        neighbor=eff_nbr,
        neighbor_blocked_count=neighbor_blocked_count,
    )
    return cleaned
