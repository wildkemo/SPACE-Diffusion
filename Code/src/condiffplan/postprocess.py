"""Vector polygon reconstruction, Occupancy/Gap/Overlap metrics, and Multi-Candidate Selection."""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence

import numpy as np
from shapely.geometry import Polygon
from shapely.ops import unary_union
from shapely.validation import make_valid

from condiffplan.data.dataset import ElementManifestItem
from condiffplan.data.preprocess import _canonicalize_ccw
from condiffplan.schema import FloorplanGraph, VectorElement, VectorFloorplan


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


def compute_layout_metrics(plan: VectorFloorplan) -> Dict[str, float]:
    """Compute Occupancy Ratio (Eq. 11), Gap Ratio, Overlap Ratio, and Polygon Validity Rate."""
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

    if bnd_poly is not None and bnd_poly.area > 1e-4:
        target_rooms = interior_room_polys if interior_room_polys else all_room_polys
        try:
            room_union = unary_union(target_rooms)
            covered_area = float(room_union.intersection(bnd_poly).area)
        except Exception:
            covered_area = min(float(sum(p.area for p in target_rooms)), float(bnd_poly.area))
        occupancy_ratio = float(np.clip(covered_area / float(bnd_poly.area), 0.0, 1.0))
    else:
        # Unconstrained boundary-free generation: measure compactness against convex hull
        try:
            hull_area = float(unary_union(all_room_polys).convex_hull.area)
            occupancy_ratio = float(np.clip(union_all_area / max(hull_area, 1e-6), 0.0, 1.0))
        except Exception:
            occupancy_ratio = 0.0

    gap_ratio = float(np.clip(1.0 - occupancy_ratio, 0.0, 1.0))
    selection_score = float(occupancy_ratio - 2.5 * overlap_ratio + 0.1 * valid_rate)

    return {
        "occupancy_ratio": occupancy_ratio,
        "gap_ratio": gap_ratio,
        "overlap_ratio": overlap_ratio,
        "valid_polygon_rate": valid_rate,
        "selection_score": selection_score,
    }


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

    vplan = VectorFloorplan(
        rooms=rooms,
        openings=openings,
        boundary=boundary,
        edges=list(graph.edges),
        coord_frame=cf,
        plan_id=graph.plan_id,
    )
    if compute_metrics:
        vplan.metrics = compute_layout_metrics(vplan)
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


def _ortho_align_polygon_norm(
    coords_norm: np.ndarray,
    anchor_xs: np.ndarray,
    anchor_ys: np.ndarray,
    ortho_tol: float = 0.025,
    anchor_tol: float = 0.024,
    simplify_tol: float = 0.012,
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
                # Keep cleaned polygon only if it preserves validity and area closely
                if orig_poly.area <= 1e-6 or (0.85 <= sp.area / orig_poly.area <= 1.15):
                    return cand_pts

    if cleaned_valid and (orig_poly.area <= 1e-6 or (0.85 <= cleaned_poly.area / orig_poly.area <= 1.15)):
        return _canonicalize_ccw(pts)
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
        if boundary.is_fixed:
            fixed_xs.extend(boundary.coords_norm[:, 0].tolist())
            fixed_ys.extend(boundary.coords_norm[:, 1].tolist())
        else:
            free_xs.extend(boundary.coords_norm[:, 0].tolist())
            free_ys.extend(boundary.coords_norm[:, 1].tolist())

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


def _resolve_interior_room_overlaps(
    rooms: List[VectorElement],
    boundary: Optional[VectorElement],
    cf,
) -> List[VectorElement]:
    """Eliminate pairwise overlaps between interior rooms while preserving 0.0 fixed drift.

    Priority order:
      1. Fixed rooms (`is_fixed=True`) — untouched
      2. Compact non-living rooms sorted by area ascending (bathroom/storage/kitchen/stair/bedroom)
      3. Living rooms (corridor/hub) last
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
        polys[i] = p

    order = sorted(
        interior_indices,
        key=lambda i: (
            0 if rooms[i].is_fixed else (2 if rooms[i].type == "living" else 1),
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

        claimed = unary_union([claimed, p]) if not claimed.is_empty else p

    return updated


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
    return _canonicalize_ccw(np.clip(pts, -1.0, 1.0))


def cleanup_vector_floorplan(
    plan: VectorFloorplan,
    ortho_tol: float = 0.025,
    anchor_tol: float = 0.024,
    simplify_tol: float = 0.012,
    rectify_openings: bool = True,
    snap_shared_walls: bool = True,
    shared_wall_tol: float = 0.045,
    resolve_overlaps: bool = True,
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

    # 2. Rooms: per-polygon orthogonal alignment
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

    # 2c. Exact non-overlap partitioning across interior rooms
    if resolve_overlaps and len(new_rooms) > 0:
        new_rooms = _resolve_interior_room_overlaps(new_rooms, new_boundary, cf=cf)

    # Collect cleaned wall lines for opening alignment
    room_by_id = {r.id: r for r in new_rooms}
    all_wall_xs = [r.coords_norm[:, 0] for r in new_rooms]
    all_wall_ys = [r.coords_norm[:, 1] for r in new_rooms]
    if new_boundary is not None:
        all_wall_xs.append(new_boundary.coords_norm[:, 0])
        all_wall_ys.append(new_boundary.coords_norm[:, 1])
    global_wxs = np.unique(np.concatenate(all_wall_xs)) if all_wall_xs else np.empty(0, dtype=np.float32)
    global_wys = np.unique(np.concatenate(all_wall_ys)) if all_wall_ys else np.empty(0, dtype=np.float32)

    # 3. Openings: rectify into crisp rectangles and center on shared wall lines
    new_openings: List[VectorElement] = []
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
            # Prefer wall lines of the opening's connected rooms (+ boundary for exterior openings)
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
    )
    cleaned.metrics = compute_layout_metrics(cleaned)
    return cleaned
