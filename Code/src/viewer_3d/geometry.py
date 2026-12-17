"""Standalone rectilinear 3D scene topology synthesis for `viewer_3d`.

Matches the architectural conventions of `ifc_export` (zero-overlap butt-joint walls,
open-plan `adjacency` partition suppression, natural inward door swings, and free
balcony guardrails) while remaining completely decoupled from `ifc_export`, `cad_export`,
`condiffplan`, and PyTorch.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
from shapely.geometry import LineString, MultiLineString, MultiPolygon, Point, Polygon
from shapely.ops import linemerge, unary_union
from shapely.validation import make_valid

from viewer_3d.model import (
    ROOM_FLOOR_COLORS,
    CornerSpec,
    OpenSeamSpec,
    OpeningSpec,
    RailingSpec,
    RoomFloorSpec,
    ViewerConfig,
    ViewerScene,
    WallSpec,
)

_SWING_PRIORITY: Dict[str, int] = {
    "storage": 5,
    "bathroom": 4,
    "bedroom": 3,
    "kitchen": 2,
    "stair": 2,
    "living": 1,
    "balcony": 0,
}


def _to_valid_polygon(coords: np.ndarray) -> Polygon:
    arr = np.asarray(coords, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 2 or len(arr) < 3:
        return Polygon()
    p = Polygon(arr)
    if p.is_valid and not p.is_empty and p.area > 1e-8:
        return p
    fixed = make_valid(p)
    if isinstance(fixed, Polygon) and not fixed.is_empty:
        return fixed
    if hasattr(fixed, "geoms"):
        polys = [g for g in fixed.geoms if isinstance(g, Polygon) and not g.is_empty]
        if polys:
            return max(polys, key=lambda g: g.area)
    return Polygon()


def _extract_polygons(geom) -> List[Polygon]:
    if geom is None or geom.is_empty:
        return []
    if isinstance(geom, Polygon):
        return [geom] if geom.area > 1e-7 else []
    if isinstance(geom, MultiPolygon) or hasattr(geom, "geoms"):
        out: List[Polygon] = []
        for g in geom.geoms:
            out.extend(_extract_polygons(g))
        return out
    return []


def _extract_segments(geom, min_len: float = 0.05) -> List[Tuple[np.ndarray, np.ndarray]]:
    if geom is None or geom.is_empty:
        return []
    lines: List[LineString] = []

    def _collect(g) -> None:
        if isinstance(g, LineString):
            if g.length > 1e-4:
                lines.append(g)
        elif isinstance(g, MultiLineString) or hasattr(g, "geoms"):
            for sub in g.geoms:
                _collect(sub)

    _collect(geom)
    if not lines:
        return []

    try:
        merged = linemerge(lines)
        merged_lines = (
            [merged]
            if isinstance(merged, LineString)
            else [g for g in getattr(merged, "geoms", lines) if isinstance(g, LineString)]
        )
    except Exception:
        merged_lines = lines

    segs: List[Tuple[np.ndarray, np.ndarray]] = []
    for ls in merged_lines:
        ls_s = ls.simplify(0.005, preserve_topology=False)
        coords = np.asarray(ls_s.coords, dtype=np.float64)
        for i in range(len(coords) - 1):
            p0, p1 = coords[i], coords[i + 1]
            if float(np.linalg.norm(p1 - p0)) >= min_len:
                segs.append((p0, p1))
    return segs


def _is_horizontal(p0: np.ndarray, p1: np.ndarray) -> bool:
    d = np.abs(p1 - p0)
    return float(d[0]) >= float(d[1])


def _format_room_name(room_id: str, room_type: Optional[str] = None, type_index: Optional[int] = None, type_total: int = 1) -> str:
    if room_type:
        base_type = room_type.replace("_", " ").title()
        parts = room_id.rsplit("_", 1)
        if len(parts) == 2 and parts[1].isdigit() and parts[0] == room_type:
            return f"{base_type} {int(parts[1]) + 1}"
        if type_total > 1 and type_index is not None:
            return f"{base_type} {type_index}"
        return base_type
    parts = room_id.rsplit("_", 1)
    if len(parts) == 2 and parts[1].isdigit():
        base = parts[0].replace("_", " ").title()
        return f"{base} {int(parts[1]) + 1}"
    return room_id.replace("_", " ").title()


def _wall_footprint(p0: np.ndarray, p1: np.ndarray, thickness: float) -> Polygon:
    vec = p1 - p0
    l = float(np.linalg.norm(vec))
    u = vec / max(l, 1e-9)
    n = np.array([-u[1], u[0]], dtype=np.float64)
    ht = 0.5 * thickness
    return Polygon(
        [
            (p0 - ht * n).tolist(),
            (p1 - ht * n).tolist(),
            (p1 + ht * n).tolist(),
            (p0 + ht * n).tolist(),
        ]
    )


def compute_opening_axis(coords: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    """Return `(center, unit_tangent, unit_normal, width, thickness)` for an opening polygon."""
    poly = _to_valid_polygon(coords)
    if not poly.is_empty:
        rect = poly.minimum_rotated_rectangle
        if isinstance(rect, Polygon) and len(rect.exterior.coords) >= 5:
            pts = np.asarray(rect.exterior.coords[:-1], dtype=np.float64)
            e0 = pts[1] - pts[0]
            e1 = pts[2] - pts[1]
            l0 = float(np.linalg.norm(e0))
            l1 = float(np.linalg.norm(e1))
            if l0 >= l1:
                u = e0 / max(l0, 1e-9)
                width, thick = l0, l1
            else:
                u = e1 / max(l1, 1e-9)
                width, thick = l1, l0
            if u[0] < -1e-6 or (abs(u[0]) <= 1e-6 and u[1] < 0.0):
                u = -u
            n = np.array([-u[1], u[0]], dtype=np.float64)
            center = np.array([rect.centroid.x, rect.centroid.y], dtype=np.float64)
            return center, u, n, width, thick

    pts = np.asarray(coords, dtype=np.float64)
    center = pts.mean(axis=0)
    sx = float(pts[:, 0].max() - pts[:, 0].min())
    sy = float(pts[:, 1].max() - pts[:, 1].min())
    if sx >= sy:
        return center, np.array([1.0, 0.0]), np.array([0.0, 1.0]), sx, sy
    return center, np.array([0.0, 1.0]), np.array([-1.0, 0.0]), sy, sx


def _solve_swing_direction(
    op_type: str,
    connected_rooms: Tuple[str, ...],
    center: np.ndarray,
    normal: np.ndarray,
    room_polys: Dict[str, Polygon],
    room_types: Dict[str, str],
    bnd_poly: Optional[Polygon],
    probe_dist: float = 0.35,
) -> np.ndarray:
    p_plus = Point(center + probe_dist * normal)
    p_minus = Point(center - probe_dist * normal)

    def _find_room(pt: Point) -> Optional[str]:
        for rid in connected_rooms:
            rp = room_polys.get(rid)
            if rp is not None and rp.contains(pt):
                return rid
        for rid, rp in room_polys.items():
            if rp.contains(pt):
                return rid
        return None

    r_plus = _find_room(p_plus)
    r_minus = _find_room(p_minus)

    if op_type == "front_door":
        in_plus = (r_plus is not None and room_types.get(r_plus) != "balcony") or (
            bnd_poly is not None and bnd_poly.contains(p_plus)
        )
        in_minus = (r_minus is not None and room_types.get(r_minus) != "balcony") or (
            bnd_poly is not None and bnd_poly.contains(p_minus)
        )
        if in_plus and not in_minus:
            return normal
        if in_minus and not in_plus:
            return -normal
        return normal

    if r_plus is not None and r_minus is None:
        return normal
    if r_minus is not None and r_plus is None:
        return -normal
    if r_plus is not None and r_minus is not None and r_plus != r_minus:
        p1 = _SWING_PRIORITY.get(room_types.get(r_plus, "living"), 1)
        p2 = _SWING_PRIORITY.get(room_types.get(r_minus, "living"), 1)
        if p1 != p2:
            return normal if p1 > p2 else -normal
        return normal if room_polys[r_plus].area <= room_polys[r_minus].area else -normal

    return normal


def _recover_raw_span(
    p0: np.ndarray,
    p1: np.ndarray,
    axis: str,
    perp_coords: List[float],
    max_snap: float,
) -> Tuple[float, float]:
    """Recover exact untrimmed polygon centerline span `[s0, s1]` along the wall axis."""
    idx = 0 if axis == "H" else 1
    t_vals = sorted([float(p0[idx]), float(p1[idx])])
    s0, s1 = t_vals[0], t_vals[1]
    if perp_coords:
        best0 = min(perp_coords, key=lambda c: abs(c - s0))
        if abs(best0 - s0) <= max_snap:
            s0 = best0
        best1 = min(perp_coords, key=lambda c: abs(c - s1))
        if abs(best1 - s1) <= max_snap:
            s1 = best1
    if s0 > s1:
        s0, s1 = s1, s0
    return (float(s0), float(s1))


def _find_adjacent_rooms(
    axis: str,
    coord: float,
    raw_span: Tuple[float, float],
    room_polys: Dict[str, Polygon],
    thickness: float,
) -> Tuple[str, ...]:
    """Identify rooms whose boundary runs parallel alongside this wall segment (ignoring tip touches)."""
    s0, s1 = raw_span
    trim = 0.04 if (s1 - s0) > 0.24 else 0.0
    if axis == "H":
        wline = LineString([(s0 + trim, coord), (s1 - trim, coord)])
    else:
        wline = LineString([(coord, s0 + trim), (coord, s1 - trim)])
    buf = wline.buffer(0.5 * thickness + 0.04, cap_style="flat")
    adj: List[str] = []
    for rid, poly in room_polys.items():
        inter = poly.boundary.intersection(buf)
        if not inter.is_empty and inter.length >= 0.08:
            adj.append(rid)
    return tuple(adj)


def _build_zero_overlap_walls(
    bnd_poly: Optional[Polygon],
    bnd_is_fixed: bool,
    raw_int_lines: List[LineString],
    room_polys: Dict[str, Polygon],
    room_fixed: Dict[str, bool],
    ext_t: float,
    int_t: float,
    wall_h: float,
) -> List[WallSpec]:
    """Build exterior & interior rectilinear walls with zero corner overlap and exact raw spans."""
    walls: List[WallSpec] = []
    placed_boxes: List[Polygon] = []

    # Collect known polygon vertex coordinates along X and Y so trimmed interior endpoints
    # cleanly recover their exact untrimmed polygon centerline coordinates.
    all_x: List[float] = []
    all_y: List[float] = []
    if bnd_poly is not None:
        for x, y in bnd_poly.exterior.coords[:-1]:
            all_x.append(float(x))
            all_y.append(float(y))
    for rp in room_polys.values():
        for x, y in rp.exterior.coords[:-1]:
            all_x.append(float(x))
            all_y.append(float(y))

    # 1. Exterior boundary walls
    if bnd_poly is not None:
        simp_bnd = bnd_poly.simplify(0.01, preserve_topology=True)
        if not isinstance(simp_bnd, Polygon) or simp_bnd.is_empty:
            simp_bnd = bnd_poly
        ring = np.asarray(simp_bnd.exterior.coords[:-1], dtype=np.float64)
        n_v = len(ring)

        raw_ext_edges: List[Tuple[np.ndarray, np.ndarray]] = []
        for i in range(n_v):
            p0, p1 = ring[i], ring[(i + 1) % n_v]
            if float(np.linalg.norm(p1 - p0)) >= 0.05:
                raw_ext_edges.append((p0, p1))

        n_e = len(raw_ext_edges)
        ext_idx = 0
        for i in range(n_e):
            p0, p1 = raw_ext_edges[i]
            u = (p1 - p0) / float(np.linalg.norm(p1 - p0))
            horiz = _is_horizontal(p0, p1)
            axis = "H" if horiz else "V"
            coord = float(0.5 * (p0[1] + p1[1])) if horiz else float(0.5 * (p0[0] + p1[0]))
            raw_span = (
                (float(min(p0[0], p1[0])), float(max(p0[0], p1[0])))
                if horiz
                else (float(min(p0[1], p1[1])), float(max(p0[1], p1[1])))
            )

            prev_p0, prev_p1 = raw_ext_edges[(i - 1) % n_e]
            next_p0, next_p1 = raw_ext_edges[(i + 1) % n_e]
            u_prev = (prev_p1 - prev_p0) / float(np.linalg.norm(prev_p1 - prev_p0))
            u_next = (next_p1 - next_p0) / float(np.linalg.norm(next_p1 - next_p0))

            ortho_start = abs(float(np.dot(u, u_prev))) < 0.25
            ortho_end = abs(float(np.dot(u, u_next))) < 0.25

            adj_start = (-0.5 * ext_t if horiz else +0.5 * ext_t) if ortho_start else 0.0
            adj_end = (+0.5 * ext_t if horiz else -0.5 * ext_t) if ortho_end else 0.0

            p0_adj = p0 + adj_start * u
            p1_adj = p1 + adj_end * u
            if float(np.linalg.norm(p1_adj - p0_adj)) < 0.05:
                continue

            ext_idx += 1
            adj_rooms = _find_adjacent_rooms(axis, coord, raw_span, room_polys, ext_t)
            is_fix = bnd_is_fixed or any(room_fixed.get(r, False) for r in adj_rooms)
            ws = WallSpec(
                id=f"wall_ext_{ext_idx}",
                axis=axis,
                coord=coord,
                p0=(float(p0_adj[0]), float(p0_adj[1])),
                p1=(float(p1_adj[0]), float(p1_adj[1])),
                raw_span=raw_span,
                thickness=ext_t,
                height=wall_h,
                is_external=True,
                is_fixed=is_fix,
                adjacent_rooms=adj_rooms,
            )
            walls.append(ws)
            placed_boxes.append(_wall_footprint(p0_adj, p1_adj, ext_t))

    # 2. Interior partition walls
    if raw_int_lines:
        int_union = unary_union(raw_int_lines)
        if bnd_poly is not None:
            int_union = int_union.difference(bnd_poly.boundary.buffer(0.02))
        raw_segs = _extract_segments(int_union, min_len=0.06)

        horiz_segs = [s for s in raw_segs if _is_horizontal(s[0], s[1])]
        vert_segs = [s for s in raw_segs if not _is_horizontal(s[0], s[1])]
        horiz_segs.sort(key=lambda s: float(np.linalg.norm(s[1] - s[0])), reverse=True)
        vert_segs.sort(key=lambda s: float(np.linalg.norm(s[1] - s[0])), reverse=True)

        vert_lines = [LineString([a.tolist(), b.tolist()]) for a, b in vert_segs]
        max_snap = 0.5 * max(ext_t, int_t) + 0.03

        int_idx = 0
        for is_h, seg_group in ((True, horiz_segs), (False, vert_segs)):
            axis = "H" if is_h else "V"
            perp_coords = all_x if is_h else all_y
            for p0, p1 in seg_group:
                seg_len = float(np.linalg.norm(p1 - p0))
                if seg_len < 0.06:
                    continue
                u = (p1 - p0) / seg_len
                q0, q1 = p0.copy(), p1.copy()

                if is_h and vert_lines:
                    placed_u_now = unary_union(placed_boxes) if placed_boxes else Polygon()
                    for end_idx, pt, sign in ((0, q0, -1.0), (1, q1, +1.0)):
                        if not placed_u_now.is_empty and placed_u_now.buffer(0.02).contains(Point(pt)):
                            continue
                        if any(Point(pt).distance(vl) <= 0.03 for vl in vert_lines):
                            if end_idx == 0:
                                q0 = q0 + sign * 0.5 * int_t * u
                            else:
                                q1 = q1 + sign * 0.5 * int_t * u

                line = LineString([q0.tolist(), q1.tolist()])
                if placed_boxes:
                    placed_u = unary_union(placed_boxes)
                    trimmed = line.difference(placed_u)
                    pieces = _extract_segments(trimmed, min_len=0.06)
                else:
                    pieces = [(q0, q1)]

                for a, b in pieces:
                    cand_box = _wall_footprint(a, b, int_t)
                    if placed_boxes:
                        inter_a = cand_box.intersection(unary_union(placed_boxes)).area
                        if inter_a > 0.30 * cand_box.area:
                            continue
                    int_idx += 1
                    coord = float(0.5 * (a[1] + b[1])) if is_h else float(0.5 * (a[0] + b[0]))
                    raw_span = _recover_raw_span(a, b, axis, perp_coords, max_snap=max_snap)
                    adj_rooms = _find_adjacent_rooms(axis, coord, raw_span, room_polys, int_t)
                    is_fix = any(room_fixed.get(r, False) for r in adj_rooms)
                    walls.append(
                        WallSpec(
                            id=f"wall_int_{int_idx}",
                            axis=axis,
                            coord=coord,
                            p0=(float(a[0]), float(a[1])),
                            p1=(float(b[0]), float(b[1])),
                            raw_span=raw_span,
                            thickness=int_t,
                            height=wall_h,
                            is_external=False,
                            is_fixed=is_fix,
                            adjacent_rooms=adj_rooms,
                        )
                    )
                    placed_boxes.append(cand_box)

    return walls


def _compute_roof_polygons(
    interior_rooms: List[Tuple[str, str, Polygon]],
    balcony_polys: List[Tuple[str, Polygon]],
    ext_wall_m: float,
) -> List[List[List[float]]]:
    """Compute watertight exterior roof polygons capping all interior rooms while leaving balconies open to sky."""
    if not interior_rooms:
        return []
    int_union = unary_union([poly for _, _, poly in interior_rooms])
    if int_union.is_empty:
        return []
    # Pad outward by half exterior wall thickness (plus small overhang epsilon) to seal top of exterior walls
    pad = max(0.52 * float(ext_wall_m), 0.06)
    roof_geom = int_union.buffer(pad, join_style="mitre", mitre_limit=2.0)
    if balcony_polys:
        balc_union = unary_union([bpoly for _, bpoly in balcony_polys])
        if not balc_union.is_empty:
            # Keep balconies open to the sky while retaining exterior wall cap along shared edge
            balc_cut = balc_union.buffer(-0.02, join_style="mitre")
            if not balc_cut.is_empty:
                roof_geom = roof_geom.difference(balc_cut)
    polys = _extract_polygons(roof_geom)
    out: List[List[List[float]]] = []
    for p in polys:
        if p.area < 0.25:
            continue
        ps = p.simplify(0.01, preserve_topology=True)
        for sp in _extract_polygons(ps):
            coords = [[float(pt[0]), float(pt[1])] for pt in sp.exterior.coords[:-1]]
            if len(coords) >= 3:
                out.append(coords)
    return out


def _compute_ceiling_lights(
    interior_rooms: List[Tuple[str, str, Polygon]],
    walls: List[WallSpec],
    wall_height_m: float,
) -> List[Dict[str, Any]]:
    """Compute interior-verified recessed LED ceiling downlight placements for every interior room."""
    daylit_rooms: Set[str] = set()
    for w in walls:
        if not w.is_external:
            continue
        for op in w.openings:
            if op.type in ("window", "door"):
                for rid in op.connected_rooms:
                    daylit_rooms.add(rid)
                for rid in w.adjacent_rooms:
                    daylit_rooms.add(rid)

    lights: List[Dict[str, Any]] = []
    light_idx = 0
    for rid, rtype, poly in interior_rooms:
        if poly.is_empty or poly.area < 0.35:
            continue
        has_daylight = rid in daylit_rooms
        minx, miny, maxx, maxy = poly.bounds
        w_m = max(maxx - minx, 0.1)
        h_m = max(maxy - miny, 0.1)
        long_span = max(w_m, h_m)
        short_span = min(w_m, h_m)

        # Pick 1 light for compact rooms, 2-3 along long axis for large/elongated rooms
        desired = 1
        if poly.area >= 22.0 or long_span >= 5.6:
            desired = 3 if (poly.area >= 34.0 or long_span >= 7.5) else 2
        elif poly.area >= 13.5 or (rtype == "corridor" and long_span >= 3.8):
            desired = 2

        safe_poly = poly.buffer(-min(0.32, 0.28 * short_span))
        target_poly = safe_poly if (not safe_poly.is_empty and safe_poly.area > 0.08) else poly

        pts: List[Tuple[float, float]] = []
        if desired == 1:
            rp = target_poly.representative_point()
            pts.append((float(rp.x), float(rp.y)))
        else:
            # Sample candidate slices along the room's long axis so L-shapes still stay strictly inside
            horiz = w_m >= h_m
            for k in range(desired):
                frac = (k + 0.5) / desired
                if horiz:
                    sx = minx + frac * w_m
                    slice_line = LineString([(sx, miny - 0.1), (sx, maxy + 0.1)])
                else:
                    sy = miny + frac * h_m
                    slice_line = LineString([(minx - 0.1, sy), (maxx + 0.1, sy)])
                inter = target_poly.intersection(slice_line)
                cand: Optional[Point] = None
                if not inter.is_empty:
                    if isinstance(inter, LineString):
                        cand = inter.interpolate(0.5, normalized=True)
                    elif hasattr(inter, "geoms"):
                        ls_list = [g for g in inter.geoms if isinstance(g, LineString) and g.length > 0.05]
                        if ls_list:
                            best_ls = max(ls_list, key=lambda g: g.length)
                            cand = best_ls.interpolate(0.5, normalized=True)
                if cand is not None and poly.contains(cand):
                    # Avoid placing two lights too close together
                    if all(np.hypot(cand.x - px, cand.y - py) >= 1.15 for px, py in pts):
                        pts.append((float(cand.x), float(cand.y)))
            if not pts:
                rp = target_poly.representative_point()
                pts.append((float(rp.x), float(rp.y)))

        color_temp_k = 3500 if rtype in ("bathroom", "kitchen", "corridor", "storage") else 3000
        # Windowless rooms receive a brighter baseline so bathrooms & corridors never look pitch black
        base_lumens = 920.0 if not has_daylight else 720.0
        per_light_lumens = round(base_lumens / max(len(pts) ** 0.45, 1.0), 1)
        for px, py in pts:
            light_idx += 1
            lights.append(
                {
                    "id": f"clight_{light_idx}",
                    "room_id": rid,
                    "room_type": rtype,
                    "pos": [round(px, 4), round(py, 4)],
                    "z": round(float(wall_height_m) - 0.015, 4),
                    "radius_m": 0.085,
                    "lumens": per_light_lumens,
                    "color_temp_k": color_temp_k,
                    "is_windowless": not has_daylight,
                }
            )
    return lights


def _compute_walk_spawn(
    interior_rooms: List[Tuple[str, str, Polygon]],
    bounds: Dict[str, float],
) -> Optional[Dict[str, Any]]:
    """Compute a safe human-scale first-person spawn point strictly inside an interior room."""
    if not interior_rooms:
        return None
    priority = {"foyer": 0, "living": 1, "corridor": 2, "kitchen": 3, "bedroom": 4}
    ranked = sorted(
        interior_rooms,
        key=lambda item: (priority.get(item[1], 9), -float(item[2].area)),
    )
    rid, rtype, poly = ranked[0]
    safe = poly.buffer(-0.45)
    if safe.is_empty or safe.area < 0.05:
        safe = poly.buffer(-0.25)
    target = safe if (not safe.is_empty and safe.area > 0.01) else poly
    pt = target.representative_point()
    sx, sy = float(pt.x), float(pt.y)

    # Orient initial camera yaw toward the interior centroid of the apartment
    int_union = unary_union([p for _, _, p in interior_rooms])
    c = int_union.centroid if not int_union.is_empty else Point(bounds["center_x"], bounds["center_y"])
    dx = float(c.x) - sx
    dy = float(c.y) - sy
    if np.hypot(dx, dy) < 0.35:
        dx, dy = 0.0, 1.0
    # In Three.js coords: forward (dx, -dy) -> yaw_rad where forward = (-sin(yaw), 0, -cos(yaw))
    yaw_rad = float(np.arctan2(-dx, dy))
    return {
        "pos": [round(sx, 4), round(sy, 4)],
        "yaw_rad": round(yaw_rad, 4),
        "room_id": rid,
        "room_type": rtype,
    }


def synthesize_viewer_scene(
    raw_plan: Dict[str, Any],
    config: Optional[ViewerConfig] = None,
) -> ViewerScene:
    """Synthesize a clean zero-overlap 3D scene specification directly from a VectorFloorplan JSON dict."""
    cfg = config or ViewerConfig()
    s = float(cfg.scale_factor)
    ext_t = max(float(cfg.ext_wall_m), 0.05)
    int_t = max(float(cfg.int_wall_m), 0.05)
    wall_h = max(float(cfg.wall_height_m), 1.5)
    door_h = min(max(float(cfg.door_height_m), 1.5), wall_h - 0.10)
    win_sill = max(float(cfg.window_sill_m), 0.10)
    win_h = min(max(float(cfg.window_height_m), 0.30), max(wall_h - win_sill - 0.10, 0.30))

    plan_id = str(raw_plan.get("plan_id") or "floorplan")

    # 1. Boundary polygon
    bnd_raw = raw_plan.get("boundary")
    bnd_poly: Optional[Polygon] = None
    bnd_is_fixed = False
    if isinstance(bnd_raw, dict) and bnd_raw.get("coords"):
        bp = _to_valid_polygon(np.asarray(bnd_raw["coords"], dtype=np.float64) * s)
        if not bp.is_empty:
            bnd_poly = bp
            bnd_is_fixed = bool(bnd_raw.get("is_fixed", False))

    # 2. Rooms & balconies
    room_polys: Dict[str, Polygon] = {}
    room_types: Dict[str, str] = {}
    room_fixed: Dict[str, bool] = {}
    interior_rooms: List[Tuple[str, str, Polygon]] = []
    balcony_polys: List[Tuple[str, Polygon]] = []
    room_specs: List[RoomFloorSpec] = []

    raw_rooms = raw_plan.get("rooms", [])
    type_counts: Dict[str, int] = {}
    for r in raw_rooms:
        rt = str(r["type"])
        type_counts[rt] = type_counts.get(rt, 0) + 1
    type_seen: Dict[str, int] = {}

    for r in raw_rooms:
        rid = str(r["id"])
        rtype = str(r["type"])
        rfix = bool(r.get("is_fixed", False))
        coords_m = np.asarray(r["coords"], dtype=np.float64) * s
        poly = _to_valid_polygon(coords_m)
        if poly.is_empty:
            continue
        type_seen[rtype] = type_seen.get(rtype, 0) + 1
        room_polys[rid] = poly
        room_types[rid] = rtype
        room_fixed[rid] = rfix
        is_balc = rtype == "balcony"
        rep_pt = poly.representative_point()
        minx, miny, maxx, maxy = poly.bounds
        ext_coords = [list(pt) for pt in poly.exterior.coords[:-1]]
        room_specs.append(
            RoomFloorSpec(
                id=rid,
                display_name=_format_room_name(
                    rid,
                    room_type=rtype,
                    type_index=type_seen[rtype],
                    type_total=type_counts.get(rtype, 1),
                ),
                type=rtype,
                color=ROOM_FLOOR_COLORS.get(rtype, "#dcdcdc"),
                coords=ext_coords,
                label_pos=(float(rep_pt.x), float(rep_pt.y)),
                area_sqm=float(poly.area),
                width_m=float(maxx - minx),
                height_m=float(maxy - miny),
                is_external=is_balc,
                is_fixed=rfix,
            )
        )
        if is_balc:
            balcony_polys.append((rid, poly))
        else:
            interior_rooms.append((rid, rtype, poly))

    if bnd_poly is None and interior_rooms:
        u = unary_union([p for _, _, p in interior_rooms])
        polys = _extract_polygons(u)
        if polys:
            bnd_poly = max(polys, key=lambda p: p.area)

    # 3. Interior wall candidate lines (suppressing open-plan `adjacency`-only partitions)
    pair_edge_types: Dict[Tuple[str, str], Set[str]] = {}
    for e in raw_plan.get("edges", []):
        src = str(e.get("source", ""))
        tgt = str(e.get("target", ""))
        etype = str(e.get("type", "via_door"))
        if src and tgt:
            key = (min(src, tgt), max(src, tgt))
            pair_edge_types.setdefault(key, set()).add(etype)

    raw_int_lines: List[LineString] = []
    open_seams: List[OpenSeamSpec] = []
    seam_idx = 0
    for i in range(len(interior_rooms)):
        id_i, _, poly_i = interior_rooms[i]
        for j in range(i + 1, len(interior_rooms)):
            id_j, _, poly_j = interior_rooms[j]
            shared = poly_i.boundary.intersection(poly_j.buffer(0.02))
            segs = _extract_segments(shared, min_len=0.05)
            if not segs:
                continue

            key = (min(id_i, id_j), max(id_i, id_j))
            etypes = pair_edge_types.get(key, set())
            is_open_plan = ("adjacency" in etypes) and not ({"via_door", "via_window"} & etypes)
            if is_open_plan:
                for p0, p1 in segs:
                    if float(np.linalg.norm(p1 - p0)) < 0.20:
                        continue
                    seam_idx += 1
                    horiz = _is_horizontal(p0, p1)
                    axis = "H" if horiz else "V"
                    coord = float(0.5 * (p0[1] + p1[1])) if horiz else float(0.5 * (p0[0] + p1[0]))
                    open_seams.append(
                        OpenSeamSpec(
                            id=f"seam_{seam_idx}",
                            room_a=id_i,
                            room_b=id_j,
                            p0=(float(p0[0]), float(p0[1])),
                            p1=(float(p1[0]), float(p1[1])),
                            axis=axis,
                            coord=coord,
                        )
                    )
                continue

            for p0, p1 in segs:
                raw_int_lines.append(LineString([p0.tolist(), p1.tolist()]))

    # 4. Zero-overlap wall synthesis
    walls = _build_zero_overlap_walls(
        bnd_poly=bnd_poly,
        bnd_is_fixed=bnd_is_fixed,
        raw_int_lines=raw_int_lines,
        room_polys=room_polys,
        room_fixed=room_fixed,
        ext_t=ext_t,
        int_t=int_t,
        wall_h=wall_h,
    )

    # 4b. Annotate open-plan eligibility & smart collinear/flush snap targets on every wall
    for w in walls:
        int_adj = [r for r in w.adjacent_rooms if room_types.get(r) != "balcony"]
        w.can_open_plan = (not w.is_external) and len(int_adj) == 2

        seen_coords: Set[int] = set()
        targets: List[Dict[str, Any]] = []
        w_lo, w_hi = w.raw_span
        for ow in walls:
            if ow.id == w.id or ow.axis != w.axis:
                continue
            delta = float(ow.coord - w.coord)
            if abs(delta) < 0.02 or abs(delta) > 4.0:
                continue
            key_c = int(round(ow.coord * 1000))
            if key_c in seen_coords:
                continue
            # Prefer non-overlapping parallel walls (collinear / flush alignment)
            o_lo, o_hi = ow.raw_span
            if min(w_hi, o_hi) - max(w_lo, o_lo) >= 0.04:
                continue
            seen_coords.add(key_c)
            targets.append(
                {
                    "coord": round(float(ow.coord), 4),
                    "delta": round(delta, 4),
                    "kind": "flush",
                    "label": "Flush",
                    "ref_wall_id": ow.id,
                    "ref_p0": [round(float(ow.p0[0]), 4), round(float(ow.p0[1]), 4)],
                    "ref_p1": [round(float(ow.p1[0]), 4), round(float(ow.p1[1]), 4)],
                }
            )
        targets.sort(key=lambda t: abs(t["delta"]))
        w.snap_targets = targets

    # 5. Match every opening to its host wall
    unhosted_openings: List[OpeningSpec] = []
    for op in raw_plan.get("openings", []):
        oid = str(op["id"])
        otype = str(op["type"])
        ofix = bool(op.get("is_fixed", False))
        conn = tuple(str(r) for r in op.get("connected_rooms", ()))
        coords_m = np.asarray(op["coords"], dtype=np.float64) * s
        center, u, n, width, orig_thick = compute_opening_axis(coords_m)
        if width < 0.20:
            continue

        swing_n = _solve_swing_direction(
            op_type=otype,
            connected_rooms=conn,
            center=center,
            normal=n,
            room_polys=room_polys,
            room_types=room_types,
            bnd_poly=bnd_poly,
        )

        best_wall: Optional[WallSpec] = None
        best_dist = 1e9
        best_t_center = 0.0

        for w in walls:
            wu = w.tangent
            if abs(float(np.dot(u, wu))) < 0.85:
                continue
            wlen = w.length
            wp0 = np.array(w.p0, dtype=np.float64)
            t = float(np.dot(center - wp0, wu))
            if t < -0.15 or t > wlen + 0.15:
                continue
            proj = wp0 + np.clip(t, 0.0, wlen) * wu
            perp_d = float(np.linalg.norm(center - proj))
            if perp_d <= max(w.thickness, ext_t) * 1.5 and perp_d < best_dist:
                best_dist = perp_d
                best_wall = w
                best_t_center = float(np.clip(t, 0.0, wlen))

        op_height = win_h if otype == "window" else door_h
        op_sill = win_sill if otype == "window" else 0.0

        if best_wall is not None:
            wlen = best_wall.length
            eff_w = min(width, max(wlen - 0.04, 0.20))
            t_start = float(np.clip(best_t_center - 0.5 * eff_w, 0.01, max(wlen - eff_w - 0.01, 0.01)))
            wn = best_wall.normal
            wu = best_wall.tangent
            wp0 = np.array(best_wall.p0, dtype=np.float64)
            saved_swing = op.get("swing_sign")
            if isinstance(saved_swing, (int, float)) and abs(float(saved_swing)) > 0.5:
                swing_sign = 1.0 if float(saved_swing) >= 0.0 else -1.0
            else:
                swing_sign = 1.0 if float(np.dot(swing_n, wn)) >= 0.0 else -1.0
            wc = wp0 + (t_start + 0.5 * eff_w) * wu
            spec = OpeningSpec(
                id=oid,
                type=otype,
                host_wall_id=best_wall.id,
                local_offset=t_start,
                width=eff_w,
                height=op_height,
                sill_z=op_sill,
                thickness=best_wall.thickness,
                orig_thickness=max(orig_thick, 0.05),
                swing_sign=swing_sign,
                world_center=(float(wc[0]), float(wc[1])),
                world_tangent=(float(wu[0]), float(wu[1])),
                world_normal=(float(swing_sign * wn[0]), float(swing_sign * wn[1])),
                is_external=best_wall.is_external,
                is_fixed=ofix,
                connected_rooms=conn,
            )
            best_wall.openings.append(spec)
        else:
            is_ext = otype == "front_door" or len(conn) <= 1
            unhosted_openings.append(
                OpeningSpec(
                    id=oid,
                    type=otype,
                    host_wall_id=None,
                    local_offset=0.0,
                    width=width,
                    height=op_height,
                    sill_z=op_sill,
                    thickness=ext_t if is_ext else int_t,
                    orig_thickness=max(orig_thick, 0.05),
                    swing_sign=1.0,
                    world_center=(float(center[0]), float(center[1])),
                    world_tangent=(float(u[0]), float(u[1])),
                    world_normal=(float(swing_n[0]), float(swing_n[1])),
                    is_external=is_ext,
                    is_fixed=ofix,
                    connected_rooms=conn,
                )
            )

    for w in walls:
        w.openings.sort(key=lambda o: o.local_offset)

    # 6. Balcony guardrails along free outer edges (with slide metadata)
    railings: List[RailingSpec] = []
    bnd_buf = bnd_poly.buffer(0.06) if bnd_poly is not None else Polygon()
    rail_idx = 0
    for balc_id, bpoly in balcony_polys:
        bfix = room_fixed.get(balc_id, False)
        free_edges = bpoly.boundary.difference(bnd_buf) if not bnd_buf.is_empty else bpoly.boundary
        for p0, p1 in _extract_segments(free_edges, min_len=0.20):
            rail_idx += 1
            horiz = _is_horizontal(p0, p1)
            axis = "H" if horiz else "V"
            coord = float(0.5 * (p0[1] + p1[1])) if horiz else float(0.5 * (p0[0] + p1[0]))
            raw_span = (
                (float(min(p0[0], p1[0])), float(max(p0[0], p1[0])))
                if horiz
                else (float(min(p0[1], p1[1])), float(max(p0[1], p1[1])))
            )
            slide_axis = (0.0, 1.0) if horiz else (1.0, 0.0)
            mid = 0.5 * (p0 + p1)
            probe_plus = Point(mid[0] + 0.12 * slide_axis[0], mid[1] + 0.12 * slide_axis[1])
            outward_sign = -1.0 if bpoly.contains(probe_plus) else 1.0
            railings.append(
                RailingSpec(
                    id=f"railing_{rail_idx}",
                    balcony_id=balc_id,
                    p0=(float(p0[0]), float(p0[1])),
                    p1=(float(p1[0]), float(p1[1])),
                    height=max(float(cfg.railing_height_m), 0.80),
                    axis=axis,
                    coord=coord,
                    raw_span=raw_span,
                    slide_axis=slide_axis,
                    outward_sign=outward_sign,
                    is_fixed=bfix,
                )
            )

    # 6b. Clean 2-axis wall corners (junctions where exactly 1 H wall and 1 V wall meet)
    corners: List[CornerSpec] = []
    h_walls = [w for w in walls if w.axis == "H"]
    v_walls = [w for w in walls if w.axis == "V"]
    seen_corner_pts: List[Tuple[float, float]] = []
    corner_idx = 0
    for wh in h_walls:
        hx0, hx1 = wh.raw_span
        hy = wh.coord
        for wv in v_walls:
            vy0, vy1 = wv.raw_span
            vx = wv.coord
            if not (hx0 - 0.08 <= vx <= hx1 + 0.08 and vy0 - 0.08 <= hy <= vy1 + 0.08):
                continue
            # Require at least one wall to terminate at this junction (L-corner or T-corner)
            h_end = min(abs(vx - hx0), abs(vx - hx1)) <= 0.08
            v_end = min(abs(hy - vy0), abs(hy - vy1)) <= 0.08
            if not (h_end or v_end):
                continue
            # Ensure no duplicate corner nearby
            if any(abs(vx - px) <= 0.10 and abs(hy - py) <= 0.10 for px, py in seen_corner_pts):
                continue
            # Ensure unambiguous 1-H + 1-V junction (so dragging won't split collinear siblings)
            touching_h = [
                w
                for w in h_walls
                if abs(w.coord - hy) <= 0.08 and (w.raw_span[0] - 0.08 <= vx <= w.raw_span[1] + 0.08)
            ]
            touching_v = [
                w
                for w in v_walls
                if abs(w.coord - vx) <= 0.08 and (w.raw_span[0] - 0.08 <= hy <= w.raw_span[1] + 0.08)
            ]
            if len(touching_h) != 1 or len(touching_v) != 1:
                continue
            seen_corner_pts.append((vx, hy))
            corner_idx += 1
            corners.append(
                CornerSpec(
                    id=f"corner_{corner_idx}",
                    pos=(float(vx), float(hy)),
                    wall_h_id=wh.id,
                    wall_v_id=wv.id,
                    wall_ids=(wh.id, wv.id),
                    is_external=bool(wh.is_external or wv.is_external),
                    is_fixed=bool(wh.is_fixed or wv.is_fixed),
                )
            )

    # 7. Overall scene bounds
    all_pts: List[Tuple[float, float]] = []
    for w in walls:
        all_pts.append(w.p0)
        all_pts.append(w.p1)
    for r in room_specs:
        for pt in r.coords:
            all_pts.append((pt[0], pt[1]))
    if all_pts:
        arr = np.asarray(all_pts, dtype=np.float64)
        min_x, min_y = float(arr[:, 0].min()), float(arr[:, 1].min())
        max_x, max_y = float(arr[:, 0].max()), float(arr[:, 1].max())
    else:
        min_x, min_y, max_x, max_y = 0.0, 0.0, 10.0, 10.0

    bounds = {
        "min_x": min_x,
        "max_x": max_x,
        "min_y": min_y,
        "max_y": max_y,
        "center_x": 0.5 * (min_x + max_x),
        "center_y": 0.5 * (min_y + max_y),
        "span": max(max_x - min_x, max_y - min_y, 1.0),
    }

    roof_polygons = _compute_roof_polygons(interior_rooms, balcony_polys, ext_t)
    ceiling_lights = _compute_ceiling_lights(interior_rooms, walls, wall_h)
    walk_spawn = _compute_walk_spawn(interior_rooms, bounds)

    boundary_coords = [list(pt) for pt in bnd_poly.exterior.coords[:-1]] if bnd_poly is not None else []
    return ViewerScene(
        plan_id=plan_id,
        config=cfg,
        boundary_coords=boundary_coords,
        walls=walls,
        unhosted_openings=unhosted_openings,
        rooms=room_specs,
        railings=railings,
        corners=corners,
        open_seams=open_seams,
        roof_polygons=roof_polygons,
        ceiling_lights=ceiling_lights,
        walk_spawn=walk_spawn,
        bounds=bounds,
    )
