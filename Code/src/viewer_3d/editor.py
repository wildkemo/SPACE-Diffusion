"""Authoritative VectorFloorplan JSON coordinate editor & geometric validator for `viewer_3d`.

Supports two strictly scoped edit operations:
  1. `move_wall`: perpendicular slide of any interior or exterior wall segment,
     mutating the underlying `rooms` and `boundary` polygon vertices (with clean
     90-degree partial-edge splitting and automatic collinear vertex simplification),
     sliding hosted openings along, and enforcing geometric watertightness.
  2. `move_opening`: sliding a door, front_door, or window along its host wall or
     transferring it onto another wall with automatic rotation and `connected_rooms` updates.
"""

from __future__ import annotations

import copy
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
from shapely.geometry import Point, Polygon

from viewer_3d.geometry import _to_valid_polygon, compute_opening_axis, synthesize_viewer_scene
from viewer_3d.model import (
    EditRejectedError,
    ViewerConfig,
    ViewerScene,
    WallSpec,
    update_element_coords,
)

EDGE_COORD_TOL = 0.035  # meters: max distance from wall centerline to match a polygon edge
MIN_OVERLAP_M = 0.05  # meters: min parallel overlap to treat an edge as belonging to a wall
MIN_ROOM_AREA_M2 = 0.35  # m^2: prevent collapsing any room to degenerate sliver
MIN_ROOM_DIM_M = 0.30  # meters: min room bounding box width/height
OPENING_GAP_M = 0.03  # meters: min clearance between sibling openings on same wall
OPENING_END_MARGIN_M = 0.03  # meters: min clearance from wall ends
MAX_WALL_SLIDE_M = 4.0  # meters: search cap per single drag gesture


def _clean_rectilinear_ring(points: List[Tuple[float, float]], eps: float = 1e-4) -> np.ndarray:
    """Remove consecutive duplicate points and redundant 180-degree collinear vertices."""
    pts = [tuple(map(float, p)) for p in points]
    if len(pts) < 3:
        return np.asarray(pts, dtype=np.float64)

    # 1. Remove consecutive duplicates (including wrap-around)
    dedup: List[Tuple[float, float]] = []
    for p in pts:
        if not dedup or np.hypot(p[0] - dedup[-1][0], p[1] - dedup[-1][1]) > eps:
            dedup.append(p)
    while len(dedup) > 2 and np.hypot(dedup[0][0] - dedup[-1][0], dedup[0][1] - dedup[-1][1]) <= eps:
        dedup.pop()

    # 2. Iteratively remove 180-degree collinear vertices
    changed = True
    while changed and len(dedup) > 3:
        changed = False
        n = len(dedup)
        out: List[Tuple[float, float]] = []
        for i in range(n):
            p_prev = dedup[(i - 1) % n]
            p_curr = dedup[i]
            p_next = dedup[(i + 1) % n]
            v1x, v1y = p_curr[0] - p_prev[0], p_curr[1] - p_prev[1]
            v2x, v2y = p_next[0] - p_curr[0], p_next[1] - p_curr[1]
            l1 = float(np.hypot(v1x, v1y))
            l2 = float(np.hypot(v2x, v2y))
            if l1 <= eps or l2 <= eps:
                changed = True
                continue
            cross = abs(v1x * v2y - v1y * v2x) / (l1 * l2)
            dot = (v1x * v2x + v1y * v2y) / (l1 * l2)
            if cross < 1e-3 and dot > 0.0:
                changed = True
                continue
            out.append(p_curr)
        dedup = out

    arr = np.asarray(dedup, dtype=np.float64)
    if len(arr) >= 3:
        x = arr[:, 0]
        y = arr[:, 1]
        signed_area = 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))
        if signed_area < 0.0:
            arr = arr[::-1].copy()
    return arr


def _shift_polygon_edges(
    coords_m: np.ndarray,
    axis: str,
    coord: float,
    raw_span: Tuple[float, float],
    delta_m: float,
) -> Tuple[np.ndarray, bool]:
    """Shift polygon edges overlapping `(axis, coord, raw_span)` perpendicularly by `delta_m`.

    Handles both full-edge containment (shifts coincident vertices cleanly) and
    partial-edge overlap (splits the edge into a 90-degree rectilinear jog).
    Returns `(new_coords_m, was_modified)`.
    """
    pts = np.asarray(coords_m, dtype=np.float64)
    if len(pts) < 3:
        return pts, False
    if len(pts) > 3 and np.allclose(pts[0], pts[-1], atol=1e-7):
        pts = pts[:-1]

    n = len(pts)
    par = 0 if axis == "H" else 1
    perp = 1 if axis == "H" else 0
    s0, s1 = raw_span
    c_new = coord + delta_m

    def _make_pt(t_val: float, c_val: float) -> Tuple[float, float]:
        return (t_val, c_val) if axis == "H" else (c_val, t_val)

    edge_matches: List[Optional[Tuple[float, float, float, float, bool]]] = [None] * n
    shifted_vertex = [False] * n
    any_match = False

    for i in range(n):
        a = pts[i]
        b = pts[(i + 1) % n]
        if abs(float(a[perp]) - coord) > EDGE_COORD_TOL or abs(float(b[perp]) - coord) > EDGE_COORD_TOL:
            continue
        ta, tb = float(a[par]), float(b[par])
        e_lo, e_hi = (ta, tb) if ta <= tb else (tb, ta)
        ov_lo = max(e_lo, s0)
        ov_hi = min(e_hi, s1)
        if ov_hi - ov_lo < MIN_OVERLAP_M:
            continue

        any_match = True
        forward = tb >= ta
        u0, u1 = (ov_lo, ov_hi) if forward else (ov_hi, ov_lo)
        start_full = abs(u0 - ta) <= EDGE_COORD_TOL
        end_full = abs(tb - u1) <= EDGE_COORD_TOL
        if start_full:
            shifted_vertex[i] = True
            u0 = ta
        if end_full:
            shifted_vertex[(i + 1) % n] = True
            u1 = tb
        edge_matches[i] = (ta, tb, u0, u1, start_full)

    if not any_match:
        return pts, False

    # Guard: prevent any adjacent perpendicular edge from inverting sign (crossing past its other endpoint)
    for i in range(n):
        if edge_matches[i] is not None:
            continue
        j = (i + 1) % n
        if shifted_vertex[i] == shifted_vertex[j]:
            continue
        pa = float(pts[i][perp])
        pb = float(pts[j][perp])
        orig_diff = pb - pa
        if abs(orig_diff) <= EDGE_COORD_TOL:
            continue
        new_pa = c_new if shifted_vertex[i] else pa
        new_pb = c_new if shifted_vertex[j] else pb
        new_diff = new_pb - new_pa
        # Reject if the perpendicular edge reversed direction (inverted) or created a tiny non-flush sliver.
        # Allow exact flush alignment (`abs(new_diff) <= EDGE_COORD_TOL`) so stepped jogs collapse cleanly!
        if orig_diff * new_diff < -1e-7:
            return np.empty((0, 2), dtype=np.float64), True
        if EDGE_COORD_TOL < abs(new_diff) < 0.12:
            return np.empty((0, 2), dtype=np.float64), True

    out_pts: List[Tuple[float, float]] = []
    for i in range(n):
        a = pts[i]
        match = edge_matches[i]
        if match is None:
            if shifted_vertex[i]:
                out_pts.append(_make_pt(float(a[par]), c_new))
            else:
                out_pts.append((float(a[0]), float(a[1])))
        else:
            ta, tb, u0, u1, start_full = match
            if not start_full:
                out_pts.append(_make_pt(ta, coord))
                out_pts.append(_make_pt(u0, coord))
            out_pts.append(_make_pt(u0, c_new))
            out_pts.append(_make_pt(u1, c_new))
            if abs(tb - u1) > EDGE_COORD_TOL:
                out_pts.append(_make_pt(u1, coord))

    cleaned = _clean_rectilinear_ring(out_pts)
    return cleaned, True


def _polygon_matches_wall(coords_m: np.ndarray, axis: str, coord: float, raw_span: Tuple[float, float]) -> bool:
    """Quickly test if a polygon has any edge overlapping `(axis, coord, raw_span)`."""
    pts = np.asarray(coords_m, dtype=np.float64)
    n = len(pts)
    if n < 3:
        return False
    par = 0 if axis == "H" else 1
    perp = 1 if axis == "H" else 0
    s0, s1 = raw_span
    for i in range(n):
        a = pts[i]
        b = pts[(i + 1) % n]
        if abs(float(a[perp]) - coord) > EDGE_COORD_TOL or abs(float(b[perp]) - coord) > EDGE_COORD_TOL:
            continue
        ta, tb = float(a[par]), float(b[par])
        e_lo, e_hi = (ta, tb) if ta <= tb else (tb, ta)
        if min(e_hi, s1) - max(e_lo, s0) >= MIN_OVERLAP_M:
            return True
    return False


def _bboxes_overlap(b1: Tuple[float, float, float, float], b2: Tuple[float, float, float, float], pad: float = 0.0) -> bool:
    return not (b1[2] + pad <= b2[0] or b2[2] + pad <= b1[0] or b1[3] + pad <= b2[1] or b2[3] + pad <= b1[1])


def _validate_plan_geometry(
    new_plan: Dict[str, Any],
    orig_scene: ViewerScene,
    config: ViewerConfig,
) -> ViewerScene:
    """Full authoritative validation of `new_plan` after a wall slide; returns its new scene."""
    s = float(config.scale_factor)

    bnd_raw = new_plan.get("boundary")
    bnd_poly: Optional[Polygon] = None
    if isinstance(bnd_raw, dict) and bnd_raw.get("coords"):
        bnd_arr = np.asarray(bnd_raw["coords"], dtype=np.float64) * s
        if len(bnd_arr) < 3:
            raise EditRejectedError("Boundary collapsed to fewer than 3 vertices.")
        p = Polygon(bnd_arr)
        if not p.is_valid or p.is_empty or not p.is_simple or p.area < MIN_ROOM_AREA_M2:
            raise EditRejectedError("Boundary polygon became invalid or self-intersecting.")
        bnd_poly = p

    interior_polys: List[Tuple[str, Polygon]] = []
    balcony_polys: List[Tuple[str, Polygon]] = []

    for r in new_plan.get("rooms", []):
        rid = str(r["id"])
        rtype = str(r["type"])
        arr = np.asarray(r["coords"], dtype=np.float64) * s
        if len(arr) < 3:
            raise EditRejectedError(f"Room {rid!r} collapsed.")
        p = Polygon(arr)
        if not p.is_valid or p.is_empty or not p.is_simple:
            raise EditRejectedError(f"Room {rid!r} became invalid or self-intersecting.")
        minx, miny, maxx, maxy = p.bounds
        if p.area < MIN_ROOM_AREA_M2 or (maxx - minx) < MIN_ROOM_DIM_M or (maxy - miny) < MIN_ROOM_DIM_M:
            raise EditRejectedError(f"Room {rid!r} became too small.")
        if rtype == "balcony":
            balcony_polys.append((rid, p))
        else:
            interior_polys.append((rid, p))

    for i in range(len(interior_polys)):
        id_i, poly_i = interior_polys[i]
        bi = poly_i.bounds
        for j in range(i + 1, len(interior_polys)):
            id_j, poly_j = interior_polys[j]
            if not _bboxes_overlap(bi, poly_j.bounds):
                continue
            if poly_i.intersects(poly_j):
                inter_area = poly_i.intersection(poly_j).area
                if inter_area > 1e-3:
                    raise EditRejectedError(f"Rooms {id_i!r} and {id_j!r} would overlap ({inter_area:.3f} m²).")

    if bnd_poly is not None:
        bnd_buf = bnd_poly.buffer(0.02)
        for rid, poly in interior_polys:
            outside = poly.difference(bnd_buf).area
            if outside > 1e-2:
                raise EditRejectedError(f"Room {rid!r} extends outside building boundary.")
        if interior_polys:
            total_int_area = sum(p.area for _, p in interior_polys)
            orig_bnd_area = (
                Polygon(orig_scene.boundary_coords).area
                if len(orig_scene.boundary_coords) >= 3
                else total_int_area
            )
            orig_gap = abs(orig_bnd_area - sum(r.area_sqm for r in orig_scene.rooms if not r.is_external))
            new_gap = abs(bnd_poly.area - total_int_area)
            if new_gap > max(orig_gap + 0.08, 0.12):
                raise EditRejectedError("Move would introduce a gap between rooms and boundary.")
        for bid, bpoly in balcony_polys:
            if _bboxes_overlap(bpoly.bounds, bnd_poly.bounds) and bpoly.intersection(bnd_poly).area > 1e-2:
                raise EditRejectedError(f"Balcony {bid!r} would overlap interior boundary.")

    new_scene = synthesize_viewer_scene(new_plan, config=config)
    if len(new_scene.unhosted_openings) > len(orig_scene.unhosted_openings):
        raise EditRejectedError("Move would detach a door or window from its host wall.")

    orig_opening_widths: Dict[str, float] = {}
    for w in orig_scene.walls:
        for op in w.openings:
            orig_opening_widths[op.id] = op.width

    raw_op_map = {str(o["id"]): o for o in new_plan.get("openings", [])}
    for w in new_scene.walls:
        wp0 = np.array(w.p0, dtype=np.float64)
        wu = w.tangent
        wlen = w.length
        for idx, op in enumerate(w.openings):
            orig_w = orig_opening_widths.get(op.id, op.width)
            if op.width < orig_w - 0.03:
                raise EditRejectedError(f"Opening {op.id!r} no longer fits in shortened wall {w.id!r}.")
            raw_o = raw_op_map.get(op.id)
            if raw_o is not None:
                c, _, _, raw_w, _ = compute_opening_axis(np.asarray(raw_o["coords"], dtype=np.float64) * s)
                t_c = float(np.dot(c - wp0, wu))
                if t_c - 0.5 * raw_w < -0.06 or t_c + 0.5 * raw_w > wlen + 0.06:
                    raise EditRejectedError(f"Wall move would clip opening {op.id!r} on wall {w.id!r}.")
            if idx + 1 < len(w.openings):
                nxt = w.openings[idx + 1]
                if op.local_offset + op.width + 0.01 > nxt.local_offset:
                    raise EditRejectedError(f"Openings {op.id!r} and {nxt.id!r} would overlap.")

    return new_scene


def move_wall(
    raw_plan: Dict[str, Any],
    wall_id: str,
    delta: float,
    config: Optional[ViewerConfig] = None,
    respect_fixed: bool = False,
) -> Dict[str, Any]:
    """Slide a wall perpendicularly by `delta` meters and return a new validated VectorFloorplan dict."""
    cfg = config or ViewerConfig()
    s = float(cfg.scale_factor)
    orig_scene = synthesize_viewer_scene(raw_plan, config=cfg)

    target_wall: Optional[WallSpec] = next((w for w in orig_scene.walls if w.id == wall_id), None)
    if target_wall is None:
        raise EditRejectedError(f"Wall {wall_id!r} not found.")
    if respect_fixed and target_wall.is_fixed:
        raise EditRejectedError(f"Wall {wall_id!r} is locked (is_fixed=true).")
    if abs(float(delta)) < 1e-6:
        return copy.deepcopy(raw_plan)

    new_plan = copy.deepcopy(raw_plan)
    coord_frame = new_plan.get("coord_frame")
    delta_m = float(delta)

    bnd_raw = new_plan.get("boundary")
    if target_wall.is_external and isinstance(bnd_raw, dict) and bnd_raw.get("coords"):
        bnd_m = np.asarray(bnd_raw["coords"], dtype=np.float64) * s
        new_bnd_m, mod = _shift_polygon_edges(bnd_m, target_wall.axis, target_wall.coord, target_wall.raw_span, delta_m)
        if mod:
            if len(new_bnd_m) < 3:
                raise EditRejectedError("Boundary collapsed during wall move.")
            update_element_coords(bnd_raw, new_bnd_m / s, coord_frame)

    any_room_mod = False
    for r in new_plan.get("rooms", []):
        r_m = np.asarray(r["coords"], dtype=np.float64) * s
        new_r_m, mod = _shift_polygon_edges(r_m, target_wall.axis, target_wall.coord, target_wall.raw_span, delta_m)
        if mod:
            if len(new_r_m) < 3:
                raise EditRejectedError(f"Room {r['id']!r} collapsed during wall move.")
            any_room_mod = True
            update_element_coords(r, new_r_m / s, coord_frame)

    if not any_room_mod and not target_wall.is_external:
        raise EditRejectedError(f"No room edges matched wall {wall_id!r}.")

    hosted_ids: Set[str] = {op.id for op in target_wall.openings}
    slide_vec = (
        np.array([0.0, delta_m], dtype=np.float64)
        if target_wall.axis == "H"
        else np.array([delta_m, 0.0], dtype=np.float64)
    )
    for o in new_plan.get("openings", []):
        if str(o["id"]) in hosted_ids:
            o_m = np.asarray(o["coords"], dtype=np.float64) * s + slide_vec
            update_element_coords(o, o_m / s, coord_frame)

    _validate_plan_geometry(new_plan, orig_scene, config=cfg)
    return new_plan


def _opening_stop_limits(wall: WallSpec, all_walls: List[WallSpec]) -> Tuple[float, float]:
    """Compute hard `(min_delta, max_delta)` from perpendicular openings and overlapping parallel walls."""
    min_d = -MAX_WALL_SLIDE_M
    max_d = +MAX_WALL_SLIDE_M
    s0, s1 = wall.raw_span
    c0 = wall.coord
    perp_idx = 1 if wall.axis == "H" else 0
    clearance = 0.08 + 0.5 * wall.thickness

    for pw in all_walls:
        if pw.id == wall.id:
            continue
        if pw.axis == wall.axis:
            # Prevent sliding into a parallel wall whose span overlaps ours
            p_lo, p_hi = pw.raw_span
            if min(s1, p_hi) - max(s0, p_lo) >= 0.04:
                sep = pw.coord - c0
                min_gap = 0.5 * (wall.thickness + pw.thickness) + 0.06
                if sep > 0.05:
                    max_d = min(max_d, max(0.0, sep - min_gap))
                elif sep < -0.05:
                    min_d = max(min_d, min(0.0, sep + min_gap))
            continue

        if not pw.openings:
            continue
        # Does `pw` intersect `wall`'s span along its parallel coordinate?
        if pw.coord < s0 - 0.06 or pw.coord > s1 + 0.06:
            continue
        p_lo, p_hi = pw.raw_span
        starts_at_wall = abs(p_lo - c0) <= 0.08
        ends_at_wall = abs(p_hi - c0) <= 0.08
        if not (starts_at_wall or ends_at_wall):
            continue
        for op in pw.openings:
            op_center_c = op.world_center[perp_idx]
            op_lo = op_center_c - 0.5 * op.width
            op_hi = op_center_c + 0.5 * op.width
            if starts_at_wall and op_lo >= c0 - 0.05:
                max_d = min(max_d, max(0.0, (op_lo - c0) - clearance))
            if ends_at_wall and op_hi <= c0 + 0.05:
                min_d = max(min_d, min(0.0, (op_hi - c0) + clearance))

    return (min_d, max_d)


def synthesize_scene_with_bounds(
    raw_plan: Dict[str, Any],
    config: Optional[ViewerConfig] = None,
    respect_fixed: bool = False,
) -> ViewerScene:
    """Synthesize the 3D scene and rapidly compute safe `drag_bounds` for every wall (<30ms total)."""
    cfg = config or ViewerConfig()
    s = float(cfg.scale_factor)
    scene = synthesize_viewer_scene(raw_plan, config=cfg)

    # Pre-parse NumPy arrays & Shapely polygons ONCE for all walls
    bnd_raw = raw_plan.get("boundary")
    bnd_arr: Optional[np.ndarray] = None
    bnd_poly_orig: Optional[Polygon] = None
    if isinstance(bnd_raw, dict) and bnd_raw.get("coords"):
        bnd_arr = np.asarray(bnd_raw["coords"], dtype=np.float64) * s
        bnd_poly_orig = _to_valid_polygon(bnd_arr)

    rooms_data: List[Tuple[str, bool, np.ndarray, Polygon, float]] = []
    total_int_area_orig = 0.0
    for r in raw_plan.get("rooms", []):
        rid = str(r["id"])
        is_balc = str(r["type"]) == "balcony"
        arr = np.asarray(r["coords"], dtype=np.float64) * s
        poly = _to_valid_polygon(arr)
        area = float(poly.area)
        rooms_data.append((rid, is_balc, arr, poly, area))
        if not is_balc:
            total_int_area_orig += area

    orig_bnd_area = float(bnd_poly_orig.area) if bnd_poly_orig is not None else total_int_area_orig
    orig_gap = abs(orig_bnd_area - total_int_area_orig)
    max_allowed_gap = max(orig_gap + 0.08, 0.12)

    for wall in scene.walls:
        if respect_fixed and wall.is_fixed:
            wall.drag_bounds = (0.0, 0.0)
            continue

        op_min, op_max = _opening_stop_limits(wall, scene.walls)

        # Pre-filter which polygons actually match this wall (usually 1-3 rooms + optional boundary)
        bnd_matches = (
            wall.is_external
            and bnd_arr is not None
            and _polygon_matches_wall(bnd_arr, wall.axis, wall.coord, wall.raw_span)
        )
        affected_indices: List[int] = [
            idx
            for idx, (_, _, arr, _, _) in enumerate(rooms_data)
            if _polygon_matches_wall(arr, wall.axis, wall.coord, wall.raw_span)
        ]
        if not affected_indices and not bnd_matches:
            wall.drag_bounds = (0.0, 0.0)
            continue

        affected_set = set(affected_indices)
        unaffected_int_area = sum(
            area for idx, (_, is_balc, _, _, area) in enumerate(rooms_data) if (not is_balc and idx not in affected_set)
        )

        def _fast_probe(delta_m: float) -> bool:
            # 1. Shift boundary if external
            bnd_p = bnd_poly_orig
            if bnd_matches and bnd_arr is not None:
                nb_arr, _ = _shift_polygon_edges(bnd_arr, wall.axis, wall.coord, wall.raw_span, delta_m)
                if len(nb_arr) < 3:
                    return False
                bp = Polygon(nb_arr)
                if not bp.is_valid or bp.is_empty or not bp.is_simple or bp.area < MIN_ROOM_AREA_M2:
                    return False
                bnd_p = bp

            # 2. Shift affected rooms
            new_affected: Dict[int, Polygon] = {}
            new_int_area = unaffected_int_area
            for idx in affected_indices:
                _, is_balc, arr, _, _ = rooms_data[idx]
                nr_arr, _ = _shift_polygon_edges(arr, wall.axis, wall.coord, wall.raw_span, delta_m)
                if len(nr_arr) < 3:
                    return False
                rp = Polygon(nr_arr)
                if not rp.is_valid or rp.is_empty or not rp.is_simple:
                    return False
                minx, miny, maxx, maxy = rp.bounds
                if rp.area < MIN_ROOM_AREA_M2 or (maxx - minx) < MIN_ROOM_DIM_M or (maxy - miny) < MIN_ROOM_DIM_M:
                    return False
                new_affected[idx] = rp
                if not is_balc:
                    new_int_area += rp.area

            # 3. Watertight boundary area check
            if bnd_p is not None and abs(bnd_p.area - new_int_area) > max_allowed_gap:
                return False

            # 4. Pairwise overlap check involving affected interior rooms
            for idx, rp in new_affected.items():
                is_balc = rooms_data[idx][1]
                r_bounds = rp.bounds
                if is_balc:
                    if bnd_p is not None and _bboxes_overlap(r_bounds, bnd_p.bounds):
                        if rp.intersection(bnd_p).area > 1e-2:
                            return False
                    continue

                if bnd_p is not None:
                    if rp.difference(bnd_p.buffer(0.02)).area > 1e-2:
                        return False

                for j, (_, other_balc, _, other_poly_orig, _) in enumerate(rooms_data):
                    if j == idx or other_balc:
                        continue
                    if j in new_affected and j < idx:
                        continue
                    op = new_affected[j] if j in new_affected else other_poly_orig
                    if not _bboxes_overlap(r_bounds, op.bounds):
                        continue
                    if rp.intersects(op) and rp.intersection(op).area > 1e-3:
                        return False

            # 5. If boundary moved, check unaffected interior rooms still stay inside & balconies outside
            if bnd_matches and bnd_p is not None:
                bnd_buf = bnd_p.buffer(0.02)
                for j, (_, other_balc, _, other_poly_orig, _) in enumerate(rooms_data):
                    if j in affected_set:
                        continue
                    if other_balc:
                        if _bboxes_overlap(other_poly_orig.bounds, bnd_p.bounds):
                            if other_poly_orig.intersection(bnd_p).area > 1e-2:
                                return False
                    else:
                        if other_poly_orig.difference(bnd_buf).area > 1e-2:
                            return False

            return True

        def _search(limit: float) -> float:
            if abs(limit) < 0.02:
                return 0.0
            sign = 1.0 if limit > 0.0 else -1.0
            cap = abs(limit)
            lo = 0.0
            hi = 0.0
            probe = min(0.25, cap)
            while probe <= cap + 1e-9:
                if _fast_probe(sign * probe):
                    lo = probe
                    if probe >= cap - 1e-6:
                        break
                    probe = min(probe * 2.0, cap)
                else:
                    hi = probe
                    break
            if hi > 0.0:
                for _ in range(7):
                    mid = 0.5 * (lo + hi)
                    if _fast_probe(sign * mid):
                        lo = mid
                    else:
                        hi = mid
            safe = max(0.0, lo - 0.015)
            return sign * round(safe, 3)

        wall.drag_bounds = (_search(op_min), _search(op_max))

    return scene


def _detect_connected_rooms(
    center: np.ndarray,
    normal: np.ndarray,
    room_polys: Dict[str, Polygon],
    room_types: Dict[str, str],
) -> List[str]:
    """Probe both sides of an opening along its host wall normal to determine `connected_rooms`."""
    found: List[str] = []
    for sign in (+1.0, -1.0):
        matched: Optional[str] = None
        for dist in (0.35, 0.18, 0.50):
            pt = Point(center + sign * dist * normal)
            for rid, poly in room_polys.items():
                if poly.contains(pt):
                    matched = rid
                    break
            if matched is not None:
                break
        if matched is not None and matched not in found:
            found.append(matched)

    found.sort(key=lambda rid: (1 if room_types.get(rid) == "balcony" else 0, rid))
    return found


def move_opening(
    raw_plan: Dict[str, Any],
    opening_id: str,
    target_wall_id: str,
    local_offset: float,
    config: Optional[ViewerConfig] = None,
    respect_fixed: bool = False,
) -> Dict[str, Any]:
    """Slide an opening along its host wall or transfer it onto `target_wall_id`."""
    cfg = config or ViewerConfig()
    s = float(cfg.scale_factor)
    orig_scene = synthesize_viewer_scene(raw_plan, config=cfg)

    target_wall: Optional[WallSpec] = next((w for w in orig_scene.walls if w.id == target_wall_id), None)
    if target_wall is None:
        raise EditRejectedError(f"Target wall {target_wall_id!r} not found.")

    raw_op_idx: Optional[int] = None
    for i, o in enumerate(raw_plan.get("openings", [])):
        if str(o["id"]) == opening_id:
            raw_op_idx = i
            break
    if raw_op_idx is None:
        raise EditRejectedError(f"Opening {opening_id!r} not found.")

    raw_op = raw_plan["openings"][raw_op_idx]
    if respect_fixed and bool(raw_op.get("is_fixed", False)):
        raise EditRejectedError(f"Opening {opening_id!r} is locked (is_fixed=true).")

    orig_coords_m = np.asarray(raw_op["coords"], dtype=np.float64) * s
    _, _, _, orig_w, orig_t = compute_opening_axis(orig_coords_m)

    wlen = target_wall.length
    margin = min(OPENING_END_MARGIN_M, max(0.01, 0.5 * (wlen - orig_w)))
    if orig_w > wlen - 0.02:
        raise EditRejectedError(
            f"Opening {opening_id!r} (width {orig_w:.2f}m) does not fit on wall {target_wall_id!r} ({wlen:.2f}m)."
        )

    clamped_offset = float(np.clip(float(local_offset), margin, wlen - orig_w - margin))
    a_start, a_end = clamped_offset, clamped_offset + orig_w

    for sibling in target_wall.openings:
        if sibling.id == opening_id:
            continue
        b_start, b_end = sibling.local_offset, sibling.local_offset + sibling.width
        if not (a_end + OPENING_GAP_M <= b_start or b_end + OPENING_GAP_M <= a_start):
            raise EditRejectedError(
                f"Opening {opening_id!r} would overlap {sibling.id!r} on wall {target_wall_id!r}."
            )

    wp0 = np.array(target_wall.p0, dtype=np.float64)
    wu = target_wall.tangent
    wn = target_wall.normal
    wc = wp0 + (clamped_offset + 0.5 * orig_w) * wu
    half_w = 0.5 * orig_w
    half_t = 0.5 * max(orig_t, target_wall.thickness)

    corners_m = np.array(
        [
            wc - half_w * wu - half_t * wn,
            wc + half_w * wu - half_t * wn,
            wc + half_w * wu + half_t * wn,
            wc - half_w * wu + half_t * wn,
        ],
        dtype=np.float64,
    )
    corners_m = _clean_rectilinear_ring([tuple(pt) for pt in corners_m])

    room_polys: Dict[str, Polygon] = {}
    room_types: Dict[str, str] = {}
    for r in raw_plan.get("rooms", []):
        rid = str(r["id"])
        poly = _to_valid_polygon(np.asarray(r["coords"], dtype=np.float64) * s)
        if not poly.is_empty:
            room_polys[rid] = poly
            room_types[rid] = str(r["type"])

    new_connected = _detect_connected_rooms(wc, wn, room_polys, room_types)

    new_plan = copy.deepcopy(raw_plan)
    op_dict = new_plan["openings"][raw_op_idx]
    update_element_coords(op_dict, corners_m / s, new_plan.get("coord_frame"))
    if new_connected:
        op_dict["connected_rooms"] = new_connected

    return new_plan
