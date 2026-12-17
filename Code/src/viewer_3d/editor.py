"""Authoritative VectorFloorplan JSON coordinate editor & geometric validator for `viewer_3d`.

Supports intent-aware, watertight floorplan tweaking operations:
  - `move_wall`: perpendicular slide of any interior or exterior wall segment,
    with automatic yielding of perpendicular wall openings when space allows,
    90-degree partial-edge splitting, and collinear vertex simplification.
  - `move_corner`: coordinated 2-axis corner reshaping moving two meeting walls atomically.
  - `resize_balcony`: expanding or shrinking a balcony outer railing edge.
  - `move_opening`: sliding or transferring doors/windows with auto-rotation.
  - `add_opening` / `resize_opening` / `delete_opening` / `flip_opening`: full
    architectural opening lifecycle with standard widths and persisted door swing.
  - `toggle_wall_open_plan`: converting an interior partition to/from open-plan `adjacency`.
  - `update_room_type`: relabeling interior rooms among architectural room classes.
"""

from __future__ import annotations

import copy
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
from shapely.geometry import Point, Polygon
from shapely.prepared import prep

from viewer_3d.geometry import _to_valid_polygon, compute_opening_axis, synthesize_viewer_scene
from viewer_3d.model import (
    OPENING_TYPES,
    ROOM_TYPES,
    EditRejectedError,
    OpeningSpec,
    RailingSpec,
    ViewerConfig,
    ViewerScene,
    WallSpec,
    update_element_coords,
)

EDGE_COORD_TOL = 0.035  # meters: max distance from wall centerline to match a polygon edge
MIN_OVERLAP_M = 0.05  # meters: min parallel overlap to treat an edge as belonging to a wall
MIN_ROOM_AREA_M2 = 0.35  # m^2: prevent collapsing any room to degenerate sliver
MIN_ROOM_DIM_M = 0.30  # meters: min room bounding box width/height
MIN_BALCONY_DIM_M = 0.75  # meters: min usable balcony depth/width
OPENING_GAP_M = 0.03  # meters: min clearance between sibling openings on same wall
OPENING_END_MARGIN_M = 0.03  # meters: min clearance from wall ends
MAX_WALL_SLIDE_M = 4.0  # meters: search cap per single drag gesture
INTERIOR_ROOM_TYPES = frozenset(ROOM_TYPES - {"balcony"})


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
    orig_plan: Optional[Dict[str, Any]] = None,
) -> ViewerScene:
    """Full authoritative validation of `new_plan` after a wall slide; returns its new scene."""
    s = float(config.scale_factor)

    # Pre-existing room overlaps (rare 0.001 m² float slivers in raw AI outputs) should not block unrelated edits
    orig_room_polys: Dict[str, Polygon] = {}
    for r in orig_scene.rooms:
        if not r.is_external and len(r.coords) >= 3:
            p0 = _to_valid_polygon(np.asarray(r.coords, dtype=np.float64))
            if not p0.is_empty:
                orig_room_polys[r.id] = p0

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
                    orig_ov = 0.0
                    pi0 = orig_room_polys.get(id_i)
                    pj0 = orig_room_polys.get(id_j)
                    if pi0 is not None and pj0 is not None and _bboxes_overlap(pi0.bounds, pj0.bounds):
                        orig_ov = pi0.intersection(pj0).area
                    if inter_area > orig_ov + 1e-3:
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
    orig_clip_amounts: Dict[str, float] = {}
    orig_raw_op_map = {str(o["id"]): o for o in (orig_plan or {}).get("openings", [])}
    for w in orig_scene.walls:
        wp0 = np.array(w.p0, dtype=np.float64)
        wu = w.tangent
        wlen = w.length
        for op in w.openings:
            orig_opening_widths[op.id] = op.width
            raw_o0 = orig_raw_op_map.get(op.id)
            if raw_o0 is not None:
                c0, _, _, raw_w0, _ = compute_opening_axis(np.asarray(raw_o0["coords"], dtype=np.float64) * s)
                t_c0 = float(np.dot(c0 - wp0, wu))
                clip0 = max(0.0, -(t_c0 - 0.5 * raw_w0), (t_c0 + 0.5 * raw_w0) - wlen)
                orig_clip_amounts[op.id] = clip0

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
                clip_now = max(0.0, -(t_c - 0.5 * raw_w), (t_c + 0.5 * raw_w) - wlen)
                prev_clip = orig_clip_amounts.get(op.id, 0.0)
                if clip_now > max(0.06, prev_clip + 0.02):
                    raise EditRejectedError(f"Wall move would clip opening {op.id!r} on wall {w.id!r}.")
            if idx + 1 < len(w.openings):
                nxt = w.openings[idx + 1]
                if op.local_offset + op.width + 0.01 > nxt.local_offset:
                    raise EditRejectedError(f"Openings {op.id!r} and {nxt.id!r} would overlap.")

    return new_scene


def _opening_room_span_on_wall(
    op: OpeningSpec,
    pw: WallSpec,
    moving_wall: WallSpec,
    all_walls: List[WallSpec],
    clearance: float,
) -> Tuple[float, float]:
    """Return the safe `[lo, hi]` span along `pw`'s axis that keeps `op` inside its original room."""
    perp_idx = 0 if pw.axis == "H" else 1
    p_lo, p_hi = pw.raw_span
    op_c = float(op.world_center[perp_idx])
    lo = p_lo + clearance
    hi = p_hi - clearance

    # Never push an opening past any other perpendicular wall intersecting `pw`
    for cw in all_walls:
        if cw.id == pw.id or cw.id == moving_wall.id or cw.axis == pw.axis:
            continue
        c_lo, c_hi = cw.raw_span
        if pw.coord < c_lo - 0.08 or pw.coord > c_hi + 0.08:
            continue
        cw_clear = 0.10 + 0.5 * cw.thickness
        if cw.coord < op_c - 0.05:
            lo = max(lo, cw.coord + cw_clear)
        elif cw.coord > op_c + 0.05:
            hi = min(hi, cw.coord - cw_clear)
    return (lo, hi)


def _compute_yielding_shifts_for_wall(
    wall: WallSpec,
    delta_m: float,
    all_walls: List[WallSpec],
    respect_fixed: bool = False,
) -> Dict[str, float]:
    """Compute minimal shifts along perpendicular walls for openings that must yield to `wall` moving by `delta_m`.

    Returns `{opening_id: signed_shift_along_pw_axis}` (in meters along X if pw is H, Y if pw is V).
    """
    shifts: Dict[str, float] = {}
    if abs(delta_m) < 1e-6:
        return shifts

    s0, s1 = wall.raw_span
    c0 = wall.coord
    perp_idx = 1 if wall.axis == "H" else 0
    clearance = 0.10 + 0.5 * wall.thickness
    far_clearance = 0.10 + 0.5 * wall.thickness

    for pw in all_walls:
        if pw.id == wall.id or pw.axis == wall.axis or not pw.openings:
            continue
        if pw.coord < s0 - 0.06 or pw.coord > s1 + 0.06:
            continue
        p_lo, p_hi = pw.raw_span
        starts_at_wall = abs(p_lo - c0) <= 0.08
        ends_at_wall = abs(p_hi - c0) <= 0.08
        if not (starts_at_wall or ends_at_wall):
            continue

        # Sort openings along pw's parallel axis (same index as wall's perpendicular axis)
        ops_sorted = sorted(pw.openings, key=lambda o: float(o.world_center[perp_idx]))

        if starts_at_wall and delta_m > 0.0:
            cursor = c0 + delta_m + clearance
            for op in ops_sorted:
                op_c = float(op.world_center[perp_idx])
                op_lo = op_c - 0.5 * op.width
                op_hi = op_c + 0.5 * op.width
                if op_hi < c0 - 0.05:
                    continue
                if op_lo < cursor:
                    if respect_fixed and op.is_fixed:
                        break
                    _, room_hi = _opening_room_span_on_wall(op, pw, wall, all_walls, far_clearance)
                    new_lo = cursor
                    new_hi = new_lo + op.width
                    if new_hi <= room_hi + 1e-5:
                        shifts[op.id] = new_lo - op_lo
                        cursor = new_hi + OPENING_GAP_M
                    else:
                        # Cannot yield further; let validator handle rejection
                        break
                else:
                    cursor = max(cursor, op_hi + OPENING_GAP_M)

        elif ends_at_wall and delta_m < 0.0:
            cursor = c0 + delta_m - clearance
            for op in reversed(ops_sorted):
                op_c = float(op.world_center[perp_idx])
                op_lo = op_c - 0.5 * op.width
                op_hi = op_c + 0.5 * op.width
                if op_lo > c0 + 0.05:
                    continue
                if op_hi > cursor:
                    if respect_fixed and op.is_fixed:
                        break
                    room_lo, _ = _opening_room_span_on_wall(op, pw, wall, all_walls, far_clearance)
                    new_hi = cursor
                    new_lo = new_hi - op.width
                    if new_lo >= room_lo - 1e-5:
                        shifts[op.id] = new_hi - op_hi
                        cursor = new_lo - OPENING_GAP_M
                    else:
                        break
                else:
                    cursor = min(cursor, op_lo - OPENING_GAP_M)

    return shifts


def move_wall(
    raw_plan: Dict[str, Any],
    wall_id: str,
    delta: float,
    config: Optional[ViewerConfig] = None,
    respect_fixed: bool = False,
    orig_scene: Optional[ViewerScene] = None,
    out_scene: Optional[List[ViewerScene]] = None,
) -> Dict[str, Any]:
    """Slide a wall perpendicularly by `delta` meters and return a new validated VectorFloorplan dict."""
    cfg = config or ViewerConfig()
    s = float(cfg.scale_factor)
    base_scene = orig_scene if orig_scene is not None else synthesize_viewer_scene(raw_plan, config=cfg)

    target_wall: Optional[WallSpec] = next((w for w in base_scene.walls if w.id == wall_id), None)
    if target_wall is None:
        raise EditRejectedError(f"Wall {wall_id!r} not found.")
    if respect_fixed and target_wall.is_fixed:
        raise EditRejectedError(f"Wall {wall_id!r} is locked (is_fixed=true).")
    if abs(float(delta)) < 1e-6:
        if out_scene is not None:
            out_scene.append(base_scene)
        return copy.deepcopy(raw_plan)

    new_plan = copy.deepcopy(raw_plan)
    coord_frame = new_plan.get("coord_frame")
    delta_m = float(delta)

    # Clean up tiny accidental collinear jogs (< 1.5 cm from a flush parallel wall)
    for st in target_wall.snap_targets:
        t_delta = float(st["delta"])
        if abs(t_delta - delta_m) <= 0.015 and (t_delta * delta_m > 0.0):
            delta_m = t_delta
            break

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
    yield_shifts = _compute_yielding_shifts_for_wall(
        target_wall,
        delta_m,
        base_scene.walls,
        respect_fixed=respect_fixed,
    )
    slide_vec = (
        np.array([0.0, delta_m], dtype=np.float64)
        if target_wall.axis == "H"
        else np.array([delta_m, 0.0], dtype=np.float64)
    )
    yield_unit = (
        np.array([0.0, 1.0], dtype=np.float64)
        if target_wall.axis == "H"
        else np.array([1.0, 0.0], dtype=np.float64)
    )
    for o in new_plan.get("openings", []):
        oid = str(o["id"])
        if oid in hosted_ids:
            o_m = np.asarray(o["coords"], dtype=np.float64) * s + slide_vec
            update_element_coords(o, o_m / s, coord_frame)
        elif oid in yield_shifts:
            o_m = np.asarray(o["coords"], dtype=np.float64) * s + yield_shifts[oid] * yield_unit
            update_element_coords(o, o_m / s, coord_frame)

    validated_scene = _validate_plan_geometry(new_plan, base_scene, config=cfg, orig_plan=raw_plan)
    if out_scene is not None:
        out_scene.append(validated_scene)
    return new_plan


def _opening_stop_limits(
    wall: WallSpec,
    all_walls: List[WallSpec],
    respect_fixed: bool = False,
) -> Tuple[float, float]:
    """Compute `(min_delta, max_delta)` accounting for overlapping parallel walls and auto-yielding openings."""
    min_d = -MAX_WALL_SLIDE_M
    max_d = +MAX_WALL_SLIDE_M
    s0, s1 = wall.raw_span
    c0 = wall.coord
    perp_idx = 1 if wall.axis == "H" else 0
    clearance = 0.12 + 0.5 * wall.thickness
    far_clearance = 0.12 + 0.5 * wall.thickness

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

        ops_sorted = sorted(pw.openings, key=lambda o: float(o.world_center[perp_idx]))

        if starts_at_wall:
            # Compute how far `c0` can advance positively while openings yield toward their room_hi
            relevant = [op for op in ops_sorted if float(op.world_center[perp_idx]) + 0.5 * op.width >= c0 - 0.05]
            if relevant:
                # Pack openings tightly against the tightest upper bound (respecting locked openings)
                limit_hi = p_hi - far_clearance
                needed_width = 0.0
                for op in reversed(relevant):
                    op_c = float(op.world_center[perp_idx])
                    op_lo = op_c - 0.5 * op.width
                    _, room_hi = _opening_room_span_on_wall(op, pw, wall, all_walls, far_clearance)
                    if respect_fixed and op.is_fixed:
                        # Fixed opening cannot yield; wall must stop before it
                        limit_hi = min(limit_hi, op_lo - OPENING_GAP_M)
                        needed_width = 0.0
                    else:
                        # This opening can sit no higher than `min(limit_hi, room_hi)`
                        top_edge = min(limit_hi, room_hi)
                        bot_edge = top_edge - op.width
                        limit_hi = bot_edge - OPENING_GAP_M
                        needed_width = op.width
                # After placing the lowest relevant opening, its bottom edge is `limit_hi + OPENING_GAP_M`
                first_op = relevant[0]
                if respect_fixed and first_op.is_fixed:
                    first_lo = float(first_op.world_center[perp_idx]) - 0.5 * first_op.width
                    max_d = min(max_d, max(0.0, (first_lo - c0) - clearance))
                else:
                    lowest_bot = limit_hi + OPENING_GAP_M
                    max_d = min(max_d, max(0.0, (lowest_bot - c0) - clearance))

        if ends_at_wall:
            relevant = [op for op in ops_sorted if float(op.world_center[perp_idx]) - 0.5 * op.width <= c0 + 0.05]
            if relevant:
                limit_lo = p_lo + far_clearance
                for op in relevant:
                    op_c = float(op.world_center[perp_idx])
                    op_hi = op_c + 0.5 * op.width
                    room_lo, _ = _opening_room_span_on_wall(op, pw, wall, all_walls, far_clearance)
                    if respect_fixed and op.is_fixed:
                        limit_lo = max(limit_lo, op_hi + OPENING_GAP_M)
                    else:
                        bot_edge = max(limit_lo, room_lo)
                        top_edge = bot_edge + op.width
                        limit_lo = top_edge + OPENING_GAP_M
                last_op = relevant[-1]
                if respect_fixed and last_op.is_fixed:
                    last_hi = float(last_op.world_center[perp_idx]) + 0.5 * last_op.width
                    min_d = max(min_d, min(0.0, (last_hi - c0) + clearance))
                else:
                    highest_top = limit_lo - OPENING_GAP_M
                    min_d = max(min_d, min(0.0, (highest_top - c0) + clearance))

    return (min_d, max_d)


def synthesize_scene_with_bounds(
    raw_plan: Dict[str, Any],
    config: Optional[ViewerConfig] = None,
    respect_fixed: bool = False,
    precomputed_scene: Optional[ViewerScene] = None,
) -> ViewerScene:
    """Synthesize the 3D scene and rapidly compute safe `drag_bounds` for every wall."""
    cfg = config or ViewerConfig()
    s = float(cfg.scale_factor)
    scene = precomputed_scene if precomputed_scene is not None else synthesize_viewer_scene(raw_plan, config=cfg)

    # Pre-parse NumPy arrays, Shapely polygons, and prepared boundary buffers ONCE for all walls/railings
    bnd_raw = raw_plan.get("boundary")
    bnd_arr: Optional[np.ndarray] = None
    bnd_poly_orig: Optional[Polygon] = None
    bnd_buf_02_orig: Optional[Polygon] = None
    bnd_buf_02_orig_prep = None
    bnd_buf_06_orig: Optional[Polygon] = None
    bnd_bounds_orig: Optional[Tuple[float, float, float, float]] = None
    if isinstance(bnd_raw, dict) and bnd_raw.get("coords"):
        bnd_arr = np.asarray(bnd_raw["coords"], dtype=np.float64) * s
        bnd_poly_orig = _to_valid_polygon(bnd_arr)
        bnd_buf_02_orig = bnd_poly_orig.buffer(0.02)
        bnd_buf_02_orig_prep = prep(bnd_buf_02_orig)
        bnd_buf_06_orig = bnd_poly_orig.buffer(0.06)
        bnd_bounds_orig = bnd_poly_orig.bounds

    rooms_data: List[Tuple[str, bool, np.ndarray, Polygon, float, Tuple[float, float, float, float]]] = []
    total_int_area_orig = 0.0
    for r in raw_plan.get("rooms", []):
        rid = str(r["id"])
        is_balc = str(r["type"]) == "balcony"
        arr = np.asarray(r["coords"], dtype=np.float64) * s
        poly = _to_valid_polygon(arr)
        area = float(poly.area)
        rooms_data.append((rid, is_balc, arr, poly, area, poly.bounds))
        if not is_balc:
            total_int_area_orig += area

    orig_bnd_area = float(bnd_poly_orig.area) if bnd_poly_orig is not None else total_int_area_orig
    orig_gap = abs(orig_bnd_area - total_int_area_orig)
    max_allowed_gap = max(orig_gap + 0.08, 0.12)

    for wall in scene.walls:
        if respect_fixed and wall.is_fixed:
            wall.drag_bounds = (0.0, 0.0)
            continue

        op_min, op_max = _opening_stop_limits(wall, scene.walls, respect_fixed=respect_fixed)

        # Pre-filter which polygons actually match this wall (usually 1-3 rooms + optional boundary)
        bnd_matches = (
            wall.is_external
            and bnd_arr is not None
            and _polygon_matches_wall(bnd_arr, wall.axis, wall.coord, wall.raw_span)
        )
        affected_indices: List[int] = [
            idx
            for idx, (_, _, arr, _, _, _) in enumerate(rooms_data)
            if _polygon_matches_wall(arr, wall.axis, wall.coord, wall.raw_span)
        ]
        if not affected_indices and not bnd_matches:
            wall.drag_bounds = (0.0, 0.0)
            continue

        affected_set = set(affected_indices)
        unaffected_int_area = sum(
            area
            for idx, (_, is_balc, _, _, area, _) in enumerate(rooms_data)
            if (not is_balc and idx not in affected_set)
        )

        def _fast_probe(delta_m: float) -> bool:
            # 1. Shift boundary if external
            bnd_p = bnd_poly_orig
            bnd_bounds = bnd_bounds_orig
            bnd_buf = bnd_buf_02_orig
            bnd_buf_prep = bnd_buf_02_orig_prep
            if bnd_matches and bnd_arr is not None:
                nb_arr, _ = _shift_polygon_edges(bnd_arr, wall.axis, wall.coord, wall.raw_span, delta_m)
                if len(nb_arr) < 3:
                    return False
                bp = Polygon(nb_arr)
                if bp.is_empty or not bp.is_valid or bp.area < MIN_ROOM_AREA_M2:
                    return False
                bnd_p = bp
                bnd_bounds = bp.bounds
                bnd_buf = None
                bnd_buf_prep = None

            # 2. Shift affected rooms
            new_affected: Dict[int, Tuple[Polygon, Tuple[float, float, float, float]]] = {}
            new_int_area = unaffected_int_area
            for idx in affected_indices:
                _, is_balc, arr, _, _, _ = rooms_data[idx]
                nr_arr, _ = _shift_polygon_edges(arr, wall.axis, wall.coord, wall.raw_span, delta_m)
                if len(nr_arr) < 3:
                    return False
                rp = Polygon(nr_arr)
                if rp.is_empty or not rp.is_valid:
                    return False
                rb = rp.bounds
                if rp.area < MIN_ROOM_AREA_M2 or (rb[2] - rb[0]) < MIN_ROOM_DIM_M or (rb[3] - rb[1]) < MIN_ROOM_DIM_M:
                    return False
                new_affected[idx] = (rp, rb)
                if not is_balc:
                    new_int_area += rp.area

            # 3. Watertight boundary area check
            if bnd_p is not None and abs(bnd_p.area - new_int_area) > max_allowed_gap:
                return False

            # Lazily compute modified boundary buffer ONCE per probe if needed
            if bnd_p is not None and bnd_buf is None:
                bnd_buf = bnd_p.buffer(0.02)
                bnd_buf_prep = prep(bnd_buf)

            # 4. Pairwise overlap check involving affected interior rooms
            for idx, (rp, r_bounds) in new_affected.items():
                is_balc = rooms_data[idx][1]
                if is_balc:
                    if bnd_p is not None and bnd_bounds is not None and _bboxes_overlap(r_bounds, bnd_bounds):
                        if rp.intersection(bnd_p).area > 1e-2:
                            return False
                    continue

                if bnd_buf is not None and bnd_buf_prep is not None:
                    if not bnd_buf_prep.covers(rp) and rp.difference(bnd_buf).area > 1e-2:
                        return False

                for j, (_, other_balc, _, other_poly_orig, _, other_bounds_orig) in enumerate(rooms_data):
                    if j == idx or other_balc:
                        continue
                    if j in new_affected and j < idx:
                        continue
                    if j in new_affected:
                        op, ob = new_affected[j]
                    else:
                        op, ob = other_poly_orig, other_bounds_orig
                    if not _bboxes_overlap(r_bounds, ob):
                        continue
                    if rp.intersects(op) and rp.intersection(op).area > 1e-3:
                        return False

            # 5. If boundary moved, check unaffected interior rooms still stay inside & balconies outside
            if bnd_matches and bnd_p is not None and bnd_buf is not None and bnd_buf_prep is not None and bnd_bounds is not None:
                for j, (_, other_balc, _, other_poly_orig, _, other_bounds_orig) in enumerate(rooms_data):
                    if j in affected_set:
                        continue
                    if other_balc:
                        if _bboxes_overlap(other_bounds_orig, bnd_bounds):
                            if other_poly_orig.intersection(bnd_p).area > 1e-2:
                                return False
                    else:
                        if not bnd_buf_prep.covers(other_poly_orig) and other_poly_orig.difference(bnd_buf).area > 1e-2:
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

    # Populate 2-axis corner drag bounds from their constituent H & V walls
    wall_by_id = {w.id: w for w in scene.walls}
    for corner in scene.corners:
        if respect_fixed and corner.is_fixed:
            corner.drag_bounds_x = (0.0, 0.0)
            corner.drag_bounds_y = (0.0, 0.0)
        else:
            wv = wall_by_id.get(corner.wall_v_id)
            wh = wall_by_id.get(corner.wall_h_id)
            corner.drag_bounds_x = wv.drag_bounds if wv is not None else (0.0, 0.0)
            corner.drag_bounds_y = wh.drag_bounds if wh is not None else (0.0, 0.0)

    # Populate balcony outer railing drag bounds
    balc_map = {rid: (arr, poly, bnds) for rid, is_balc, arr, poly, _, bnds in rooms_data if is_balc}
    for rail in scene.railings:
        if respect_fixed and rail.is_fixed:
            rail.drag_bounds = (0.0, 0.0)
            continue
        entry = balc_map.get(rail.balcony_id)
        if entry is None:
            rail.drag_bounds = (0.0, 0.0)
            continue
        b_arr, _, _ = entry

        def _probe_rail(delta_m: float) -> bool:
            nb_arr, mod = _shift_polygon_edges(b_arr, rail.axis, rail.coord, rail.raw_span, delta_m)
            if not mod or len(nb_arr) < 3:
                return False
            bp = Polygon(nb_arr)
            if bp.is_empty or not bp.is_valid:
                return False
            bb = bp.bounds
            if bp.area < MIN_BALCONY_DIM_M or (bb[2] - bb[0]) < MIN_BALCONY_DIM_M or (bb[3] - bb[1]) < MIN_BALCONY_DIM_M:
                return False
            if bnd_poly_orig is not None and bnd_bounds_orig is not None and bnd_buf_06_orig is not None:
                if _bboxes_overlap(bb, bnd_bounds_orig) and bp.intersection(bnd_poly_orig).area > 1e-2:
                    return False
                if bp.boundary.intersection(bnd_buf_06_orig).length < 0.25:
                    return False
            for other_id, (_, other_poly, other_bnds) in balc_map.items():
                if other_id == rail.balcony_id:
                    continue
                if _bboxes_overlap(bb, other_bnds) and bp.intersection(other_poly).area > 1e-2:
                    return False
            return True

        def _search_rail(sign: float) -> float:
            cap = 3.5
            lo = 0.0
            hi = 0.0
            probe = 0.25
            while probe <= cap + 1e-9:
                if _probe_rail(sign * probe):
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
                    if _probe_rail(sign * mid):
                        lo = mid
                    else:
                        hi = mid
            safe = max(0.0, lo - 0.015)
            return sign * round(safe, 3)

        rail.drag_bounds = (_search_rail(-1.0), _search_rail(+1.0))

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
    orig_scene: Optional[ViewerScene] = None,
) -> Dict[str, Any]:
    """Slide an opening along its host wall or transfer it onto `target_wall_id`."""
    cfg = config or ViewerConfig()
    s = float(cfg.scale_factor)
    orig_scene = orig_scene if orig_scene is not None else synthesize_viewer_scene(raw_plan, config=cfg)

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


def move_corner(
    raw_plan: Dict[str, Any],
    corner_id: str,
    dx: float,
    dy: float,
    config: Optional[ViewerConfig] = None,
    respect_fixed: bool = False,
    orig_scene: Optional[ViewerScene] = None,
    out_scene: Optional[List[ViewerScene]] = None,
) -> Dict[str, Any]:
    """Move a 2-axis wall corner by `(dx, dy)` meters by shifting its V and H walls atomically."""
    cfg = config or ViewerConfig()
    orig_scene = orig_scene if orig_scene is not None else synthesize_viewer_scene(raw_plan, config=cfg)

    corner = next((c for c in orig_scene.corners if c.id == corner_id), None)
    if corner is None:
        raise EditRejectedError(f"Corner {corner_id!r} not found.")
    if respect_fixed and corner.is_fixed:
        raise EditRejectedError(f"Corner {corner_id!r} is locked (is_fixed=true).")

    dx_f = float(dx)
    dy_f = float(dy)
    if abs(dx_f) < 1e-6 and abs(dy_f) < 1e-6:
        return copy.deepcopy(raw_plan)

    wall_v = next((w for w in orig_scene.walls if w.id == corner.wall_v_id), None)
    wall_h = next((w for w in orig_scene.walls if w.id == corner.wall_h_id), None)
    if wall_v is None or wall_h is None:
        raise EditRejectedError(f"Corner {corner_id!r} is missing one of its walls.")

    def _find_matching_wall(scene: ViewerScene, ref: WallSpec) -> Optional[WallSpec]:
        candidates = [
            w
            for w in scene.walls
            if w.axis == ref.axis and w.is_external == ref.is_external and abs(w.coord - ref.coord) <= 0.05
        ]
        if not candidates:
            candidates = [w for w in scene.walls if w.axis == ref.axis and abs(w.coord - ref.coord) <= 0.05]
        if not candidates:
            return None
        r0, r1 = ref.raw_span
        return max(candidates, key=lambda w: min(w.raw_span[1], r1) - max(w.raw_span[0], r0))

    def _apply_order(first_v: bool) -> Tuple[Dict[str, Any], Optional[ViewerScene]]:
        plan = copy.deepcopy(raw_plan)
        cur_scene: Optional[ViewerScene] = orig_scene
        if first_v:
            if abs(dx_f) >= 1e-6:
                sc_box: List[ViewerScene] = []
                plan = move_wall(plan, wall_v.id, dx_f, config=cfg, respect_fixed=respect_fixed, orig_scene=cur_scene, out_scene=sc_box)
                cur_scene = sc_box[-1] if sc_box else None
            if abs(dy_f) >= 1e-6:
                mid_scene = cur_scene if cur_scene is not None else synthesize_viewer_scene(plan, config=cfg)
                h_now = _find_matching_wall(mid_scene, wall_h)
                if h_now is None:
                    raise EditRejectedError("Horizontal corner wall disappeared during move.")
                sc_box = []
                plan = move_wall(plan, h_now.id, dy_f, config=cfg, respect_fixed=respect_fixed, orig_scene=mid_scene, out_scene=sc_box)
                cur_scene = sc_box[-1] if sc_box else None
        else:
            if abs(dy_f) >= 1e-6:
                sc_box = []
                plan = move_wall(plan, wall_h.id, dy_f, config=cfg, respect_fixed=respect_fixed, orig_scene=cur_scene, out_scene=sc_box)
                cur_scene = sc_box[-1] if sc_box else None
            if abs(dx_f) >= 1e-6:
                mid_scene = cur_scene if cur_scene is not None else synthesize_viewer_scene(plan, config=cfg)
                v_now = _find_matching_wall(mid_scene, wall_v)
                if v_now is None:
                    raise EditRejectedError("Vertical corner wall disappeared during move.")
                sc_box = []
                plan = move_wall(plan, v_now.id, dx_f, config=cfg, respect_fixed=respect_fixed, orig_scene=mid_scene, out_scene=sc_box)
                cur_scene = sc_box[-1] if sc_box else None
        return plan, cur_scene

    try:
        plan_out, scene_out = _apply_order(first_v=True)
        if out_scene is not None and scene_out is not None:
            out_scene.append(scene_out)
        return plan_out
    except EditRejectedError as err_vh:
        if abs(dx_f) >= 1e-6 and abs(dy_f) >= 1e-6:
            try:
                plan_out, scene_out = _apply_order(first_v=False)
                if out_scene is not None and scene_out is not None:
                    out_scene.append(scene_out)
                return plan_out
            except EditRejectedError:
                raise err_vh
        raise


def resize_balcony(
    raw_plan: Dict[str, Any],
    railing_id: str,
    delta: float,
    config: Optional[ViewerConfig] = None,
    respect_fixed: bool = False,
    orig_scene: Optional[ViewerScene] = None,
    out_scene: Optional[List[ViewerScene]] = None,
) -> Dict[str, Any]:
    """Expand or shrink a balcony by sliding one of its free outer guardrail edges."""
    cfg = config or ViewerConfig()
    s = float(cfg.scale_factor)
    orig_scene = orig_scene if orig_scene is not None else synthesize_viewer_scene(raw_plan, config=cfg)

    railing: Optional[RailingSpec] = next((r for r in orig_scene.railings if r.id == railing_id), None)
    if railing is None:
        raise EditRejectedError(f"Balcony edge {railing_id!r} not found.")

    delta_m = float(delta)
    if abs(delta_m) < 1e-6:
        return copy.deepcopy(raw_plan)

    new_plan = copy.deepcopy(raw_plan)
    raw_balc = next((r for r in new_plan.get("rooms", []) if str(r["id"]) == railing.balcony_id), None)
    if raw_balc is None:
        raise EditRejectedError(f"Balcony {railing.balcony_id!r} not found.")
    if respect_fixed and bool(raw_balc.get("is_fixed", False)):
        raise EditRejectedError(f"Balcony {railing.balcony_id!r} is locked (is_fixed=true).")

    b_arr = np.asarray(raw_balc["coords"], dtype=np.float64) * s
    new_b_m, mod = _shift_polygon_edges(b_arr, railing.axis, railing.coord, railing.raw_span, delta_m)
    if not mod or len(new_b_m) < 3:
        raise EditRejectedError("Balcony edge could not be shifted.")

    bp = Polygon(new_b_m)
    if not bp.is_valid or bp.is_empty or not bp.is_simple:
        raise EditRejectedError("Balcony polygon became invalid.")
    minx, miny, maxx, maxy = bp.bounds
    if bp.area < MIN_BALCONY_DIM_M or (maxx - minx) < MIN_BALCONY_DIM_M or (maxy - miny) < MIN_BALCONY_DIM_M:
        raise EditRejectedError(f"Balcony cannot be smaller than {MIN_BALCONY_DIM_M:.2f} m.")

    bnd_raw = new_plan.get("boundary")
    if isinstance(bnd_raw, dict) and bnd_raw.get("coords"):
        bnd_poly = _to_valid_polygon(np.asarray(bnd_raw["coords"], dtype=np.float64) * s)
        if not bnd_poly.is_empty:
            if bp.intersection(bnd_poly).area > 1e-2:
                raise EditRejectedError("Balcony cannot overlap the building interior.")
            if bp.boundary.intersection(bnd_poly.buffer(0.06)).length < 0.25:
                raise EditRejectedError("Balcony must remain attached to the building wall.")

    for other in new_plan.get("rooms", []):
        if str(other["id"]) == railing.balcony_id or str(other["type"]) != "balcony":
            continue
        other_poly = _to_valid_polygon(np.asarray(other["coords"], dtype=np.float64) * s)
        if not other_poly.is_empty and bp.intersection(other_poly).area > 1e-2:
            raise EditRejectedError(f"Balcony would overlap {other['id']!r}.")

    update_element_coords(raw_balc, new_b_m / s, new_plan.get("coord_frame"))
    new_scene = synthesize_viewer_scene(new_plan, config=cfg)
    if len(new_scene.unhosted_openings) > len(orig_scene.unhosted_openings):
        raise EditRejectedError("Balcony resize would detach an opening.")
    if out_scene is not None:
        out_scene.append(new_scene)
    return new_plan


def _free_intervals_on_wall(
    wall: WallSpec,
    opening_width: float,
    exclude_opening_id: Optional[str] = None,
) -> List[Tuple[float, float]]:
    """Return sorted list of valid `[min_offset, max_offset]` intervals for an opening of `opening_width`."""
    wlen = wall.length
    margin = min(OPENING_END_MARGIN_M, max(0.01, 0.5 * (wlen - opening_width)))
    if opening_width > wlen - 0.02:
        return []
    min_off = margin
    max_off = wlen - opening_width - margin
    siblings = sorted(
        (o for o in wall.openings if o.id != exclude_opening_id),
        key=lambda o: o.local_offset,
    )
    intervals: List[Tuple[float, float]] = []
    cur = min_off
    for sib in siblings:
        hi = sib.local_offset - OPENING_GAP_M - opening_width
        if hi >= cur - 1e-6:
            intervals.append((cur, max(cur, hi)))
        cur = max(cur, sib.local_offset + sib.width + OPENING_GAP_M)
    if max_off >= cur - 1e-6:
        intervals.append((cur, max(cur, max_off)))
    return intervals


def _default_opening_width(
    opening_type: str,
    wall: WallSpec,
    room_types: Dict[str, str],
) -> float:
    """Return an architectural default opening width (meters) matching the host wall & adjacent rooms."""
    adj_types = [room_types.get(r, "living") for r in wall.adjacent_rooms]
    if opening_type == "front_door":
        return 1.00
    if opening_type == "door":
        if "balcony" in adj_types:
            return 1.40
        if any(t in ("bathroom", "storage") for t in adj_types):
            return 0.80
        return 0.90
    # Window: choose standard width by interior room class
    int_types = [t for t in adj_types if t != "balcony"]
    primary = int_types[0] if int_types else "living"
    if primary in ("bathroom", "storage", "corridor", "foyer"):
        return 0.80
    if primary == "kitchen":
        return 1.20
    if primary == "living":
        return 1.60
    return 1.40


def _opening_width_limits(opening_type: str) -> Tuple[float, float]:
    if opening_type == "window":
        return (0.50, 3.60)
    return (0.65, 2.40)


def _sync_room_pair_edge(
    edges: List[Dict[str, Any]],
    room_a: str,
    room_b: str,
    edge_type: str,
    delta_count: int,
) -> None:
    """Increment or decrement a `via_door` / `via_window` edge count between `(room_a, room_b)`."""
    pair = {room_a, room_b}
    for idx, e in enumerate(edges):
        if {str(e.get("source", "")), str(e.get("target", ""))} == pair and str(e.get("type", "")) == edge_type:
            new_cnt = int(e.get("count", 1)) + delta_count
            if new_cnt <= 0:
                edges.pop(idx)
            else:
                e["count"] = new_cnt
            return
    if delta_count > 0:
        edges.append(
            {
                "source": room_a,
                "target": room_b,
                "type": edge_type,
                "count": int(delta_count),
                "is_fixed": False,
            }
        )


def add_opening(
    raw_plan: Dict[str, Any],
    wall_id: str,
    opening_type: str,
    local_offset: Optional[float] = None,
    width: Optional[float] = None,
    config: Optional[ViewerConfig] = None,
    respect_fixed: bool = False,
    orig_scene: Optional[ViewerScene] = None,
) -> Dict[str, Any]:
    """Add a new door, front_door, or window onto `wall_id` using architectural defaults."""
    cfg = config or ViewerConfig()
    s = float(cfg.scale_factor)
    otype = str(opening_type)
    if otype not in OPENING_TYPES:
        raise EditRejectedError(f"Unsupported opening type: {otype!r}. Expected one of {sorted(OPENING_TYPES)}.")

    orig_scene = orig_scene if orig_scene is not None else synthesize_viewer_scene(raw_plan, config=cfg)
    target_wall = next((w for w in orig_scene.walls if w.id == wall_id), None)
    if target_wall is None:
        raise EditRejectedError(f"Wall {wall_id!r} not found.")
    if respect_fixed and target_wall.is_fixed:
        raise EditRejectedError(f"Wall {wall_id!r} is locked (is_fixed=true).")

    room_polys: Dict[str, Polygon] = {}
    room_types: Dict[str, str] = {}
    for r in raw_plan.get("rooms", []):
        rid = str(r["id"])
        poly = _to_valid_polygon(np.asarray(r["coords"], dtype=np.float64) * s)
        if not poly.is_empty:
            room_polys[rid] = poly
            room_types[rid] = str(r["type"])

    min_w, max_w = _opening_width_limits(otype)
    if width is not None:
        eff_w = float(width)
        if eff_w < min_w - 1e-4 or eff_w > max_w + 1e-4:
            raise EditRejectedError(f"{otype} width must be between {min_w:.2f}m and {max_w:.2f}m.")
        intervals = _free_intervals_on_wall(target_wall, eff_w)
    else:
        eff_w = _default_opening_width(otype, target_wall, room_types)
        intervals = _free_intervals_on_wall(target_wall, eff_w)
        # Gracefully shrink default width in 0.05m steps if the wall only has room for a narrower opening
        while not intervals and eff_w - 0.05 >= min_w - 1e-6:
            eff_w = round(eff_w - 0.05, 3)
            intervals = _free_intervals_on_wall(target_wall, eff_w)

    if not intervals:
        raise EditRejectedError(f"No free space on wall {wall_id!r} to place a {otype} ({eff_w:.2f}m).")

    if local_offset is not None:
        desired = float(local_offset)
        chosen_off: Optional[float] = None
        for lo, hi in intervals:
            if lo - 1e-3 <= desired <= hi + 1e-3:
                chosen_off = float(np.clip(desired, lo, hi))
                break
        if chosen_off is None:
            raise EditRejectedError(f"Requested offset {desired:.2f}m overlaps an existing opening or wall end.")
    else:
        # Prefer exact wall midpoint if it fits inside a free interval; otherwise center of the widest interval
        wall_mid_off = 0.5 * (target_wall.length - eff_w)
        chosen_off = None
        for lo, hi in intervals:
            if lo <= wall_mid_off <= hi:
                chosen_off = wall_mid_off
                break
        if chosen_off is None:
            best_lo, best_hi = max(intervals, key=lambda iv: iv[1] - iv[0])
            chosen_off = 0.5 * (best_lo + best_hi)

    wp0 = np.array(target_wall.p0, dtype=np.float64)
    wu = target_wall.tangent
    wn = target_wall.normal
    wc = wp0 + (chosen_off + 0.5 * eff_w) * wu
    half_w = 0.5 * eff_w
    half_t = 0.5 * target_wall.thickness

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

    new_plan = copy.deepcopy(raw_plan)
    existing_ids = {str(o["id"]) for o in new_plan.get("openings", [])}
    idx = 0
    while f"{otype}_{idx}" in existing_ids:
        idx += 1
    new_id = f"{otype}_{idx}"

    connected = _detect_connected_rooms(wc, wn, room_polys, room_types)
    op_entry: Dict[str, Any] = {
        "id": new_id,
        "type": otype,
        "num_corners": 4,
        "is_fixed": False,
        "connected_rooms": connected,
        "coords": [],
    }
    update_element_coords(op_entry, corners_m / s, new_plan.get("coord_frame"))
    new_plan.setdefault("openings", []).append(op_entry)

    if len(connected) == 2 and otype in ("door", "window"):
        etype = "via_door" if otype == "door" else "via_window"
        _sync_room_pair_edge(new_plan.setdefault("edges", []), connected[0], connected[1], etype, +1)

    return new_plan


def resize_opening(
    raw_plan: Dict[str, Any],
    opening_id: str,
    new_width: float,
    anchor: str = "center",
    config: Optional[ViewerConfig] = None,
    respect_fixed: bool = False,
    orig_scene: Optional[ViewerScene] = None,
) -> Dict[str, Any]:
    """Resize an existing opening on its host wall (`anchor` in {'center', 'left', 'right'})."""
    cfg = config or ViewerConfig()
    s = float(cfg.scale_factor)
    if anchor not in ("center", "left", "right"):
        raise EditRejectedError(f"Invalid resize anchor {anchor!r}; expected 'center', 'left', or 'right'.")

    orig_scene = orig_scene if orig_scene is not None else synthesize_viewer_scene(raw_plan, config=cfg)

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

    otype = str(raw_op["type"])
    min_w, max_w = _opening_width_limits(otype)
    w_req = float(new_width)
    if w_req < min_w - 1e-4 or w_req > max_w + 1e-4:
        raise EditRejectedError(f"{otype} width must be between {min_w:.2f}m and {max_w:.2f}m.")

    host_wall: Optional[WallSpec] = None
    op_spec: Optional[OpeningSpec] = None
    for w in orig_scene.walls:
        for op in w.openings:
            if op.id == opening_id:
                host_wall = w
                op_spec = op
                break
        if host_wall is not None:
            break
    if host_wall is None or op_spec is None:
        raise EditRejectedError(f"Opening {opening_id!r} is not hosted on any wall.")

    # Compute local free bounds [free_lo, free_hi] directly around this opening
    wlen = host_wall.length
    free_lo = OPENING_END_MARGIN_M
    free_hi = wlen - OPENING_END_MARGIN_M
    orig_start = op_spec.local_offset
    orig_end = op_spec.local_offset + op_spec.width
    for sib in host_wall.openings:
        if sib.id == opening_id:
            continue
        if sib.local_offset + sib.width <= orig_start + 0.02:
            free_lo = max(free_lo, sib.local_offset + sib.width + OPENING_GAP_M)
        elif sib.local_offset >= orig_end - 0.02:
            free_hi = min(free_hi, sib.local_offset - OPENING_GAP_M)

    max_avail = free_hi - free_lo
    if w_req > max_avail + 1e-4:
        raise EditRejectedError(
            f"Not enough wall space for {w_req:.2f}m width (max available here: {max(0.0, max_avail):.2f}m)."
        )

    if anchor == "left":
        new_start = orig_start
        new_end = new_start + w_req
        if new_end > free_hi + 1e-4:
            new_end = free_hi
            new_start = new_end - w_req
    elif anchor == "right":
        new_end = orig_end
        new_start = new_end - w_req
        if new_start < free_lo - 1e-4:
            new_start = free_lo
            new_end = new_start + w_req
    else:
        center_t = 0.5 * (orig_start + orig_end)
        new_start = center_t - 0.5 * w_req
        new_end = center_t + 0.5 * w_req
        if new_start < free_lo:
            new_start = free_lo
            new_end = new_start + w_req
        if new_end > free_hi:
            new_end = free_hi
            new_start = new_end - w_req

    wp0 = np.array(host_wall.p0, dtype=np.float64)
    wu = host_wall.tangent
    wn = host_wall.normal
    wc = wp0 + 0.5 * (new_start + new_end) * wu
    half_w = 0.5 * w_req
    half_t = 0.5 * max(op_spec.orig_thickness, host_wall.thickness)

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

    new_plan = copy.deepcopy(raw_plan)
    op_dict = new_plan["openings"][raw_op_idx]
    update_element_coords(op_dict, corners_m / s, new_plan.get("coord_frame"))
    return new_plan


def delete_opening(
    raw_plan: Dict[str, Any],
    opening_id: str,
    config: Optional[ViewerConfig] = None,
    respect_fixed: bool = False,
) -> Dict[str, Any]:
    """Delete an opening and decrement/remove its matching room-pair edge if no sibling remains."""
    del config  # Unused; kept for uniform signature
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

    new_plan = copy.deepcopy(raw_plan)
    removed = new_plan["openings"].pop(raw_op_idx)
    otype = str(removed.get("type", ""))
    conn = [str(r) for r in removed.get("connected_rooms", ())]
    if len(conn) == 2 and otype in ("door", "window"):
        etype = "via_door" if otype == "door" else "via_window"
        _sync_room_pair_edge(new_plan.setdefault("edges", []), conn[0], conn[1], etype, -1)
    return new_plan


def flip_opening(
    raw_plan: Dict[str, Any],
    opening_id: str,
    config: Optional[ViewerConfig] = None,
    respect_fixed: bool = False,
    orig_scene: Optional[ViewerScene] = None,
) -> Dict[str, Any]:
    """Toggle a door or front_door's swing direction (`+1` <-> `-1`) and persist it in JSON."""
    cfg = config or ViewerConfig()
    orig_scene = orig_scene if orig_scene is not None else synthesize_viewer_scene(raw_plan, config=cfg)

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
    if str(raw_op.get("type", "")) == "window":
        raise EditRejectedError("Windows do not have a swing direction to flip.")

    cur_swing = 1.0
    for w in orig_scene.walls:
        for op in w.openings:
            if op.id == opening_id:
                cur_swing = float(op.swing_sign)
                break
    new_plan = copy.deepcopy(raw_plan)
    new_plan["openings"][raw_op_idx]["swing_sign"] = -1 if cur_swing >= 0.0 else 1
    return new_plan


def toggle_wall_open_plan(
    raw_plan: Dict[str, Any],
    wall_id: Optional[str] = None,
    seam_id: Optional[str] = None,
    add_door: bool = False,
    config: Optional[ViewerConfig] = None,
    respect_fixed: bool = False,
    orig_scene: Optional[ViewerScene] = None,
) -> Dict[str, Any]:
    """Convert an interior partition wall to open-plan (`wall_id`) or close an open-plan seam (`seam_id`)."""
    cfg = config or ViewerConfig()
    orig_scene = orig_scene if orig_scene is not None else synthesize_viewer_scene(raw_plan, config=cfg)
    new_plan = copy.deepcopy(raw_plan)
    edges = new_plan.setdefault("edges", [])

    if wall_id:
        wall = next((w for w in orig_scene.walls if w.id == wall_id), None)
        if wall is None:
            raise EditRejectedError(f"Wall {wall_id!r} not found.")
        if wall.is_external or not wall.can_open_plan:
            raise EditRejectedError(f"Wall {wall_id!r} cannot be converted to open-plan.")
        if respect_fixed and wall.is_fixed:
            raise EditRejectedError(f"Wall {wall_id!r} is locked (is_fixed=true).")

        hosted_ids = {op.id for op in wall.openings}
        if respect_fixed and any(op.is_fixed for op in wall.openings):
            raise EditRejectedError(f"Wall {wall_id!r} hosts a locked opening.")

        room_types = {str(r["id"]): str(r["type"]) for r in new_plan.get("rooms", [])}
        int_adj = [r for r in wall.adjacent_rooms if room_types.get(r) != "balcony"]
        if len(int_adj) != 2:
            raise EditRejectedError(f"Wall {wall_id!r} must separate exactly two interior rooms.")
        ra, rb = int_adj[0], int_adj[1]
        pair = {ra, rb}

        # Remove hosted openings on this wall
        new_plan["openings"] = [o for o in new_plan.get("openings", []) if str(o["id"]) not in hosted_ids]
        # Replace via_door / via_window edges between (ra, rb) with a clean `adjacency` edge
        edges[:] = [
            e
            for e in edges
            if not (
                {str(e.get("source", "")), str(e.get("target", ""))} == pair
                and str(e.get("type", "")) in ("via_door", "via_window", "adjacency")
            )
        ]
        edges.append({"source": ra, "target": rb, "type": "adjacency", "count": 1, "is_fixed": False})
        return new_plan

    if seam_id:
        seam = next((sm for sm in orig_scene.open_seams if sm.id == seam_id), None)
        if seam is None:
            raise EditRejectedError(f"Open-plan seam {seam_id!r} not found.")
        ra, rb = seam.room_a, seam.room_b
        pair = {ra, rb}
        # Remove `adjacency` edge between (ra, rb) so geometry synthesis creates a solid partition wall
        edges[:] = [
            e
            for e in edges
            if not (
                {str(e.get("source", "")), str(e.get("target", ""))} == pair
                and str(e.get("type", "")) == "adjacency"
            )
        ]
        if add_door:
            closed_scene = synthesize_viewer_scene(new_plan, config=cfg)
            # Find the newly synthesized wall matching this seam
            cand_walls = [
                w
                for w in closed_scene.walls
                if (not w.is_external)
                and w.axis == seam.axis
                and abs(w.coord - seam.coord) <= 0.08
                and {ra, rb}.issubset(set(w.adjacent_rooms))
            ]
            if cand_walls:
                best_w = max(cand_walls, key=lambda w: w.length)
                try:
                    new_plan = add_opening(
                        new_plan,
                        wall_id=best_w.id,
                        opening_type="door",
                        config=cfg,
                        respect_fixed=respect_fixed,
                    )
                except EditRejectedError:
                    # Wall was too narrow for a door; keep it cleanly closed as a solid wall
                    pass
        return new_plan

    raise EditRejectedError("Must specify either `wall_id` or `seam_id`.")


def update_room_type(
    raw_plan: Dict[str, Any],
    room_id: str,
    new_type: str,
    config: Optional[ViewerConfig] = None,
    respect_fixed: bool = False,
) -> Dict[str, Any]:
    """Update an interior room's architectural type among valid interior room classes."""
    del config  # Unused; kept for uniform signature
    ntype = str(new_type).strip().lower()
    if ntype not in ROOM_TYPES:
        raise EditRejectedError(f"Unknown room type {new_type!r}. Expected one of {sorted(ROOM_TYPES)}.")

    new_plan = copy.deepcopy(raw_plan)
    room = next((r for r in new_plan.get("rooms", []) if str(r["id"]) == room_id), None)
    if room is None:
        raise EditRejectedError(f"Room {room_id!r} not found.")
    if respect_fixed and bool(room.get("is_fixed", False)):
        raise EditRejectedError(f"Room {room_id!r} is locked (is_fixed=true).")

    cur_type = str(room.get("type", ""))
    if cur_type == "balcony" and ntype != "balcony":
        raise EditRejectedError("Balcony is an exterior space and cannot be converted into an interior room.")
    if cur_type != "balcony" and ntype == "balcony":
        raise EditRejectedError("Interior rooms cannot be converted into exterior balconies.")

    room["type"] = ntype
    return new_plan
