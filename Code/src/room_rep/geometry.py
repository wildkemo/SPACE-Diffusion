"""Architectural geometry synthesis and rich per-room spatial extraction in SI meters.

Synthesizes:
  - Global double-line exterior/interior walls (both uncut for room clear-floor inset
    and cleanly cut at doors/windows for crisp architectural SVG rendering)
  - Open-plan `adjacency` dividers (0 m wall inset), wet-wall detection, party walls
    from `site.neighbor`, free balcony guardrails, and stair tread geometry
  - Clear interior floor polygons per room shifted to local `(0.0, 0.0)` metric frames
  - Split & classified perimeter walls (`W0..Wn`), door connections & swing clearances,
    window view targets (`looks_at`), unobstructed wall runs, door-to-door circulation
    corridors, L-shape rectangular subzones, and whole-apartment context.
"""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
from shapely.geometry import LineString, MultiLineString, MultiPolygon, Point, Polygon, box
from shapely.ops import linemerge, unary_union
from shapely.validation import make_valid

from room_rep.loader import FloorplanInput, NeighborInput, RawPolygon

# Door swing-inward priority: doors swing into the higher-priority room (matches cad_export/ifc_export)
_SWING_PRIORITY: Dict[str, int] = {
    "storage": 5,
    "bathroom": 4,
    "bedroom": 3,
    "kitchen": 2,
    "stair": 2,
    "corridor": 1,
    "foyer": 1,
    "living": 1,
    "balcony": 0,
}

WET_ROOM_TYPES = frozenset({"bathroom", "kitchen"})

ROOM_TYPE_TO_ZONE: Dict[str, str] = {
    "living": "public",
    "kitchen": "service",
    "bedroom": "private",
    "bathroom": "service",
    "storage": "private",
    "balcony": "outdoor",
    "stair": "circulation",
    "corridor": "circulation",
    "foyer": "circulation",
}

_CARDINAL_OUTWARD_NORMALS: Dict[str, Tuple[float, float]] = {
    "north": (0.0, 1.0),
    "south": (0.0, -1.0),
    "east": (1.0, 0.0),
    "west": (-1.0, 0.0),
}


@dataclass
class GeometryConfig:
    """Architectural defaults for geometry synthesis (all lengths in SI meters)."""

    ext_wall_m: float = 0.20
    int_wall_m: float = 0.10
    railing_thickness_m: float = 0.08
    ceiling_height_m: float = 2.80
    door_height_m: float = 2.10
    window_sill_m: float = 0.90
    window_height_m: float = 1.20
    round_decimals: int = 2


@dataclass
class OpeningFrame:
    """Global wall-aligned geometric frame for a door, front_door, or window (meters)."""

    id: str
    type: str  # "door" | "front_door" | "window"
    center: np.ndarray  # [2] meters
    tangent: np.ndarray  # [2] unit vector along width
    normal: np.ndarray  # [2] unit vector pointing in door swing direction
    width: float
    wall_depth: float
    is_external: bool
    connected_rooms: Tuple[str, ...] = ()

    def to_manifest_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "type": self.type,
            "center": [round(float(self.center[0]), 4), round(float(self.center[1]), 4)],
            "tangent": [round(float(self.tangent[0]), 6), round(float(self.tangent[1]), 6)],
            "normal": [round(float(self.normal[0]), 6), round(float(self.normal[1]), 6)],
            "width_m": round(float(self.width), 4),
            "wall_depth_m": round(float(self.wall_depth), 4),
            "is_external": bool(self.is_external),
            "connected_rooms": list(self.connected_rooms),
        }


@dataclass
class StairGeometry:
    """Stair treads and directional UP arrow inside a stair room (meters)."""

    room_id: str
    treads: List[Tuple[np.ndarray, np.ndarray]]
    arrow_start: np.ndarray
    arrow_end: np.ndarray
    arrow_head_left: np.ndarray
    arrow_head_right: np.ndarray

    def to_manifest_dict(self) -> Dict[str, Any]:
        return {
            "room_id": self.room_id,
            "treads": [
                [[round(float(a[0]), 4), round(float(a[1]), 4)], [round(float(b[0]), 4), round(float(b[1]), 4)]]
                for a, b in self.treads
            ],
            "arrow_start": [round(float(self.arrow_start[0]), 4), round(float(self.arrow_start[1]), 4)],
            "arrow_end": [round(float(self.arrow_end[0]), 4), round(float(self.arrow_end[1]), 4)],
            "arrow_head_left": [round(float(self.arrow_head_left[0]), 4), round(float(self.arrow_head_left[1]), 4)],
            "arrow_head_right": [round(float(self.arrow_head_right[0]), 4), round(float(self.arrow_head_right[1]), 4)],
        }


@dataclass
class ExtractedPlanGeometry:
    """Complete synthesized floorplan geometry + per-room JSON payloads."""

    plan_id: str
    config: GeometryConfig
    boundary_poly: Optional[Polygon]
    ext_wall_polys: List[Polygon]  # cut wall solids for rendering
    int_wall_polys: List[Polygon]  # cut wall solids for rendering
    open_plan_dividers: List[Tuple[np.ndarray, np.ndarray]]
    railing_segments: List[Tuple[np.ndarray, np.ndarray]]
    stairs: List[StairGeometry]
    openings: List[OpeningFrame]
    room_payloads: Dict[str, Dict[str, Any]]  # room_id -> <room_id>.json dict
    manifest_payload: Dict[str, Any]  # plan_manifest.json dict


# ---------------------------------------------------------------------------
# Low-level Shapely / vector helpers
# ---------------------------------------------------------------------------


def _r(val: float, ndigits: int = 2) -> float:
    v = round(float(val), ndigits)
    return 0.0 if v == 0.0 else v


def _rpt(pt: Sequence[float], ndigits: int = 2) -> List[float]:
    return [_r(float(pt[0]), ndigits), _r(float(pt[1]), ndigits)]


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


def _extract_polygons(geom: Any) -> List[Polygon]:
    if geom is None or geom.is_empty:
        return []
    if isinstance(geom, Polygon):
        return [geom] if geom.area > 1e-6 else []
    if isinstance(geom, MultiPolygon) or hasattr(geom, "geoms"):
        out: List[Polygon] = []
        for g in geom.geoms:
            out.extend(_extract_polygons(g))
        return out
    return []


def _extract_segments(geom: Any, min_len: float = 0.04) -> List[Tuple[np.ndarray, np.ndarray]]:
    if geom is None or geom.is_empty:
        return []
    lines: List[LineString] = []

    def _collect(g: Any) -> None:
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
        ls_s = ls.simplify(0.004, preserve_topology=False)
        coords = np.asarray(ls_s.coords, dtype=np.float64)
        for i in range(len(coords) - 1):
            p0, p1 = coords[i], coords[i + 1]
            if float(np.linalg.norm(p1 - p0)) >= min_len:
                segs.append((p0, p1))
    return segs


def _signed_area(ring: np.ndarray) -> float:
    x = ring[:, 0]
    y = ring[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def _canonicalize_ccw_ring(poly: Polygon) -> np.ndarray:
    """Return simplified CCW exterior ring vertices [N, 2] without duplicate closing vertex."""
    simp = poly.simplify(0.004, preserve_topology=True)
    if not isinstance(simp, Polygon) or simp.is_empty:
        simp = poly
    ring = np.asarray(simp.exterior.coords[:-1], dtype=np.float64)
    if len(ring) < 3:
        return np.asarray(poly.exterior.coords[:-1], dtype=np.float64)
    if _signed_area(ring) < 0.0:
        ring = ring[::-1].copy()

    # Remove near-duplicate consecutive points
    dedup: List[np.ndarray] = []
    for pt in ring:
        if not dedup or float(np.linalg.norm(pt - dedup[-1])) > 0.005:
            dedup.append(pt)
    if len(dedup) > 1 and float(np.linalg.norm(dedup[0] - dedup[-1])) <= 0.005:
        dedup.pop()
    if len(dedup) < 3:
        return ring

    # Remove near-collinear interior vertices
    cleaned: List[np.ndarray] = []
    n = len(dedup)
    for i in range(n):
        p_prev = dedup[(i - 1) % n]
        p_curr = dedup[i]
        p_next = dedup[(i + 1) % n]
        v1 = p_curr - p_prev
        v2 = p_next - p_curr
        l1 = float(np.linalg.norm(v1))
        l2 = float(np.linalg.norm(v2))
        if l1 < 1e-6 or l2 < 1e-6:
            continue
        u1 = v1 / l1
        u2 = v2 / l2
        cross = abs(float(u1[0] * u2[1] - u1[1] * u2[0]))
        dot = float(u1[0] * u2[0] + u1[1] * u2[1])
        if cross < 0.008 and dot > 0.99:
            continue
        cleaned.append(p_curr)
    if len(cleaned) < 3:
        out_ring = np.asarray(dedup, dtype=np.float64)
    else:
        out_ring = np.asarray(cleaned, dtype=np.float64)
    # Canonical start vertex: bottom-most, then left-most (South-West corner) so W0 starts predictably
    start_idx = min(range(len(out_ring)), key=lambda idx: (round(float(out_ring[idx, 1]), 4), round(float(out_ring[idx, 0]), 4)))
    if start_idx > 0:
        out_ring = np.roll(out_ring, -start_idx, axis=0)
    return out_ring


def _format_room_name(room_id: str) -> str:
    parts = room_id.rsplit("_", 1)
    if len(parts) == 2 and parts[1].isdigit():
        base = parts[0].replace("_", " ").title()
        return f"{base} {int(parts[1]) + 1}"
    return room_id.replace("_", " ").title()


def _cardinal_from_normal(nx: float, ny: float) -> str:
    """Return compass label from an outward unit normal (+X = east, +Y = north)."""
    angle = math.degrees(math.atan2(nx, ny)) % 360.0
    dirs = [
        (0.0, "north"),
        (45.0, "northeast"),
        (90.0, "east"),
        (135.0, "southeast"),
        (180.0, "south"),
        (225.0, "southwest"),
        (270.0, "west"),
        (315.0, "northwest"),
        (360.0, "north"),
    ]
    best = min(dirs, key=lambda d: abs(angle - d[0]))
    return best[1]


def _compute_opening_axis(coords: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    """Return `(center, unit_tangent, unit_normal, width, thickness)` from an opening polygon."""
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
    op: RawPolygon,
    center: np.ndarray,
    normal: np.ndarray,
    room_polys: Dict[str, Polygon],
    room_types: Dict[str, str],
    bnd_poly: Optional[Polygon],
    probe_dist: float,
) -> np.ndarray:
    """Choose +normal or -normal so doors swing inward into the appropriate room."""
    p_plus = Point(center + probe_dist * normal)
    p_minus = Point(center - probe_dist * normal)

    def _find_room(pt: Point) -> Optional[str]:
        for rid in op.connected_rooms:
            rp = room_polys.get(rid)
            if rp is not None and rp.contains(pt):
                return rid
        for rid, rp in room_polys.items():
            if rp.contains(pt):
                return rid
        return None

    r_plus = _find_room(p_plus)
    r_minus = _find_room(p_minus)

    if op.type == "front_door":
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
        t_plus = room_types.get(r_plus, "living")
        t_minus = room_types.get(r_minus, "living")
        prio_plus = _SWING_PRIORITY.get(t_plus, 1)
        prio_minus = _SWING_PRIORITY.get(t_minus, 1)
        if prio_plus != prio_minus:
            return normal if prio_plus > prio_minus else -normal
        a_plus = room_polys[r_plus].area
        a_minus = room_polys[r_minus].area
        return normal if a_plus <= a_minus else -normal

    return normal


def _build_neighbor_blocked_geom(
    neighbor: Optional[NeighborInput],
    bnd_poly: Optional[Polygon],
    raw_boundary_coords: Optional[np.ndarray],
    tol: float,
) -> Polygon:
    """Resolve `NeighborInput` into a world-meter Shapely buffer for party-wall & view tagging."""
    if neighbor is None or neighbor.is_empty:
        return Polygon()

    geoms: List[Any] = []
    if neighbor.sides and bnd_poly is not None and not bnd_poly.is_empty:
        ring = _canonicalize_ccw_ring(bnd_poly)
        target_vecs = [_CARDINAL_OUTWARD_NORMALS[s] for s in neighbor.sides if s in _CARDINAL_OUTWARD_NORMALS]
        n_v = len(ring)
        for i in range(n_v):
            p0 = ring[i]
            p1 = ring[(i + 1) % n_v]
            dx = float(p1[0] - p0[0])
            dy = float(p1[1] - p0[1])
            elen = math.hypot(dx, dy)
            if elen < 1e-4:
                continue
            # Outward normal for CCW ring is (dy, -dx) / len
            nx = dy / elen
            ny = -dx / elen
            if any((nx * tx + ny * ty) > 0.707 for tx, ty in target_vecs):
                geoms.append(LineString([tuple(p0), tuple(p1)]).buffer(tol, cap_style="flat"))

    if neighbor.boundary_edges and raw_boundary_coords is not None and len(raw_boundary_coords) >= 3:
        n_v = len(raw_boundary_coords)
        for e_idx in neighbor.boundary_edges:
            if 0 <= e_idx < n_v:
                p0 = raw_boundary_coords[e_idx]
                p1 = raw_boundary_coords[(e_idx + 1) % n_v]
                geoms.append(LineString([tuple(p0), tuple(p1)]).buffer(tol, cap_style="flat"))

    for seg in neighbor.segments:
        if seg.shape == (2, 2):
            geoms.append(LineString([tuple(seg[0]), tuple(seg[1])]).buffer(tol, cap_style="flat"))

    for poly_arr in neighbor.polygons:
        pg = _to_valid_polygon(poly_arr)
        if not pg.is_empty:
            geoms.append(pg.buffer(tol))

    if not geoms:
        return Polygon()
    u = unary_union(geoms)
    return u if not u.is_empty else Polygon()


def _build_stair_geometry(room_id: str, poly: Polygon) -> Optional[StairGeometry]:
    if poly.is_empty or poly.area <= 1e-4:
        return None
    minx, miny, maxx, maxy = poly.bounds
    span_x = maxx - minx
    span_y = maxy - miny
    tread_step = 0.28
    inset_poly = poly.buffer(-0.02)
    clip_target = inset_poly if (not inset_poly.is_empty and inset_poly.area > 0.2 * poly.area) else poly

    treads: List[Tuple[np.ndarray, np.ndarray]] = []
    if span_x >= span_y:
        n_steps = max(3, int(round(span_x / tread_step)))
        xs = np.linspace(minx + span_x / (n_steps + 1), maxx - span_x / (n_steps + 1), n_steps)
        for x in xs:
            line = LineString([(float(x), miny - 1.0), (float(x), maxy + 1.0)])
            treads.extend(_extract_segments(line.intersection(clip_target), min_len=0.05))
        cy = 0.5 * (miny + maxy)
        margin = 0.15 * span_x
        a_start = np.array([minx + margin, cy], dtype=np.float64)
        a_end = np.array([maxx - margin, cy], dtype=np.float64)
    else:
        n_steps = max(3, int(round(span_y / tread_step)))
        ys = np.linspace(miny + span_y / (n_steps + 1), maxy - span_y / (n_steps + 1), n_steps)
        for y in ys:
            line = LineString([(minx - 1.0, float(y)), (maxx + 1.0, float(y))])
            treads.extend(_extract_segments(line.intersection(clip_target), min_len=0.05))
        cx = 0.5 * (minx + maxx)
        margin = 0.15 * span_y
        a_start = np.array([cx, miny + margin], dtype=np.float64)
        a_end = np.array([cx, maxy - margin], dtype=np.float64)

    run_vec = a_end - a_start
    run_len = float(np.linalg.norm(run_vec))
    if run_len < 1e-6:
        return None
    u = run_vec / run_len
    perp = np.array([-u[1], u[0]], dtype=np.float64)
    head_len = min(0.22, 0.25 * run_len)
    head_w = 0.14
    return StairGeometry(
        room_id=room_id,
        treads=treads,
        arrow_start=a_start,
        arrow_end=a_end,
        arrow_head_left=a_end - head_len * u + head_w * perp,
        arrow_head_right=a_end - head_len * u - head_w * perp,
    )


# ---------------------------------------------------------------------------
# Spatial helpers: intervals, subzones, circulation, role inference
# ---------------------------------------------------------------------------


def _subtract_intervals(
    base_len: float,
    blocked: Sequence[Tuple[float, float]],
    min_run: float = 0.20,
) -> List[Tuple[float, float]]:
    """Subtract blocked `[a, b]` intervals from `[0, base_len]` and return runs >= `min_run`."""
    clipped: List[Tuple[float, float]] = []
    for a, b in blocked:
        lo = max(0.0, min(a, b))
        hi = min(base_len, max(a, b))
        if hi - lo > 1e-4:
            clipped.append((lo, hi))
    if not clipped:
        return [(0.0, base_len)] if base_len >= min_run else []

    clipped.sort()
    merged: List[Tuple[float, float]] = [clipped[0]]
    for lo, hi in clipped[1:]:
        prev_lo, prev_hi = merged[-1]
        if lo <= prev_hi + 1e-4:
            merged[-1] = (prev_lo, max(prev_hi, hi))
        else:
            merged.append((lo, hi))

    runs: List[Tuple[float, float]] = []
    cursor = 0.0
    for lo, hi in merged:
        if lo - cursor >= min_run:
            runs.append((cursor, lo))
        cursor = max(cursor, hi)
    if base_len - cursor >= min_run:
        runs.append((cursor, base_len))
    return runs


def _merge_sorted_coords(vals: Sequence[float], tol: float = 0.05) -> List[float]:
    if not vals:
        return []
    s = sorted(float(v) for v in vals)
    out = [s[0]]
    for v in s[1:]:
        if v - out[-1] > tol:
            out.append(v)
    return out


def _decompose_rectangular_subzones(local_poly: Polygon) -> Tuple[str, List[Dict[str, Any]]]:
    """Decompose a room polygon into clean axis-aligned rectangular subzones (`Z0`, `Z1`, ...)."""
    minx, miny, maxx, maxy = local_poly.bounds
    bbox_area = max((maxx - minx) * (maxy - miny), 1e-9)
    solidity = float(local_poly.area) / bbox_area

    if solidity >= 0.96:
        zone = {
            "id": "Z0",
            "bbox": [_r(minx), _r(miny), _r(maxx), _r(maxy)],
            "width_m": _r(maxx - minx),
            "height_m": _r(maxy - miny),
            "area_sqm": _r(local_poly.area),
        }
        return "rectangular", [zone]

    ring = _canonicalize_ccw_ring(local_poly)
    xs = _merge_sorted_coords(ring[:, 0].tolist() + [minx, maxx], tol=0.05)
    ys = _merge_sorted_coords(ring[:, 1].tolist() + [miny, maxy], tol=0.05)

    if len(xs) < 2 or len(ys) < 2:
        zone = {
            "id": "Z0",
            "bbox": [_r(minx), _r(miny), _r(maxx), _r(maxy)],
            "width_m": _r(maxx - minx),
            "height_m": _r(maxy - miny),
            "area_sqm": _r(local_poly.area),
        }
        return "irregular", [zone]

    nx_cells = len(xs) - 1
    ny_cells = len(ys) - 1
    occ = [[False] * nx_cells for _ in range(ny_cells)]
    for j in range(ny_cells):
        for i in range(nx_cells):
            cell = box(xs[i], ys[j], xs[i + 1], ys[j + 1])
            if cell.area <= 1e-6:
                continue
            if local_poly.intersection(cell).area / cell.area >= 0.80:
                occ[j][i] = True

    def _merge_h_first() -> List[Tuple[float, float, float, float]]:
        # Merge horizontal strips per row, then merge vertically identical x-spans
        row_strips: List[List[Tuple[int, int]]] = []
        for j in range(ny_cells):
            strips: List[Tuple[int, int]] = []
            i = 0
            while i < nx_cells:
                if occ[j][i]:
                    start = i
                    while i < nx_cells and occ[j][i]:
                        i += 1
                    strips.append((start, i))
                else:
                    i += 1
            row_strips.append(strips)

        active: Dict[Tuple[int, int], int] = {}  # (i0, i1) -> j_start
        rects: List[Tuple[float, float, float, float]] = []
        for j in range(ny_cells):
            curr = set(row_strips[j])
            for span in list(active.keys()):
                if span not in curr:
                    j0 = active.pop(span)
                    rects.append((xs[span[0]], ys[j0], xs[span[1]], ys[j]))
            for span in curr:
                if span not in active:
                    active[span] = j
        for span, j0 in active.items():
            rects.append((xs[span[0]], ys[j0], xs[span[1]], ys[ny_cells]))
        return rects

    def _merge_v_first() -> List[Tuple[float, float, float, float]]:
        col_strips: List[List[Tuple[int, int]]] = []
        for i in range(nx_cells):
            strips: List[Tuple[int, int]] = []
            j = 0
            while j < ny_cells:
                if occ[j][i]:
                    start = j
                    while j < ny_cells and occ[j][i]:
                        j += 1
                    strips.append((start, j))
                else:
                    j += 1
            col_strips.append(strips)

        active: Dict[Tuple[int, int], int] = {}  # (j0, j1) -> i_start
        rects: List[Tuple[float, float, float, float]] = []
        for i in range(nx_cells):
            curr = set(col_strips[i])
            for span in list(active.keys()):
                if span not in curr:
                    i0 = active.pop(span)
                    rects.append((xs[i0], ys[span[0]], xs[i], ys[span[1]]))
            for span in curr:
                if span not in active:
                    active[span] = i
        for span, i0 in active.items():
            rects.append((xs[i0], ys[span[0]], xs[nx_cells], ys[span[1]]))
        return rects

    rects_h = _merge_h_first()
    rects_v = _merge_v_first()

    def _score(rs: List[Tuple[float, float, float, float]]) -> Tuple[int, float]:
        if not rs:
            return (10**6, 0.0)
        max_a = max((x1 - x0) * (y1 - y0) for x0, y0, x1, y1 in rs)
        return (len(rs), -max_a)

    chosen = rects_h if _score(rects_h) <= _score(rects_v) else rects_v
    filtered = [
        r
        for r in chosen
        if (r[2] - r[0]) * (r[3] - r[1]) >= 0.20 and min(r[2] - r[0], r[3] - r[1]) >= 0.35
    ]
    if not filtered:
        filtered = chosen if chosen else [(minx, miny, maxx, maxy)]
    filtered.sort(key=lambda r: (r[2] - r[0]) * (r[3] - r[1]), reverse=True)

    zones: List[Dict[str, Any]] = []
    for idx, (x0, y0, x1, y1) in enumerate(filtered):
        zones.append(
            {
                "id": f"Z{idx}",
                "bbox": [_r(x0), _r(y0), _r(x1), _r(y1)],
                "width_m": _r(x1 - x0),
                "height_m": _r(y1 - y0),
                "area_sqm": _r((x1 - x0) * (y1 - y0)),
            }
        )

    if len(zones) == 1 and solidity >= 0.90:
        shape_type = "rectangular"
    elif len(zones) == 2:
        shape_type = "L_shaped"
    else:
        shape_type = "irregular"
    return shape_type, zones


def _compute_circulation_corridors(
    local_poly: Polygon,
    access_points: List[Tuple[str, np.ndarray]],
) -> List[Dict[str, Any]]:
    """Compute obstacle-free interior circulation polylines between pairs of room doors/passages."""
    if len(access_points) < 2:
        return []

    # Collect interior reflex waypoints (nudged slightly inward from concave corners)
    ring = _canonicalize_ccw_ring(local_poly)
    waypoints: List[np.ndarray] = []
    n_v = len(ring)
    for i in range(n_v):
        p_prev = ring[(i - 1) % n_v]
        p_curr = ring[i]
        p_next = ring[(i + 1) % n_v]
        e1 = p_curr - p_prev
        e2 = p_next - p_curr
        l1 = float(np.linalg.norm(e1))
        l2 = float(np.linalg.norm(e2))
        if l1 < 1e-4 or l2 < 1e-4:
            continue
        u1 = e1 / l1
        u2 = e2 / l2
        # Reflex (concave) vertex in CCW polygon has negative cross product
        if float(u1[0] * u2[1] - u1[1] * u2[0]) < -0.05:
            n1 = np.array([-u1[1], u1[0]], dtype=np.float64)
            n2 = np.array([-u2[1], u2[0]], dtype=np.float64)
            bis = n1 + n2
            bl = float(np.linalg.norm(bis))
            if bl > 1e-4:
                bis /= bl
                for step in (0.35, 0.20, 0.10):
                    cand = p_curr + step * bis
                    if local_poly.buffer(0.01).contains(Point(cand)):
                        waypoints.append(cand)
                        break

    # Representative point fallback ensures graph connectivity even in strange shapes
    rep = local_poly.representative_point()
    waypoints.append(np.array([rep.x, rep.y], dtype=np.float64))

    poly_tol = local_poly.buffer(0.03)

    def _shortest_path(p_a: np.ndarray, p_b: np.ndarray) -> List[np.ndarray]:
        if poly_tol.contains(LineString([tuple(p_a), tuple(p_b)])):
            return [p_a, p_b]

        nodes = [p_a, p_b] + waypoints
        m = len(nodes)
        adj: List[List[Tuple[int, float]]] = [[] for _ in range(m)]
        for i in range(m):
            for j in range(i + 1, m):
                seg = LineString([tuple(nodes[i]), tuple(nodes[j])])
                if poly_tol.contains(seg):
                    d = float(np.linalg.norm(nodes[j] - nodes[i]))
                    adj[i].append((j, d))
                    adj[j].append((i, d))

        dist = [float("inf")] * m
        prev = [-1] * m
        dist[0] = 0.0
        pq: List[Tuple[float, int]] = [(0.0, 0)]
        while pq:
            d_u, u_idx = heapq.heappop(pq)
            if d_u > dist[u_idx] + 1e-9:
                continue
            if u_idx == 1:
                break
            for v_idx, w in adj[u_idx]:
                nd = d_u + w
                if nd < dist[v_idx]:
                    dist[v_idx] = nd
                    prev[v_idx] = u_idx
                    heapq.heappush(pq, (nd, v_idx))

        if prev[1] == -1:
            # Fallback via representative point
            return [p_a, waypoints[-1], p_b]

        path_idx: List[int] = []
        cur = 1
        while cur != -1:
            path_idx.append(cur)
            cur = prev[cur]
        path_idx.reverse()
        return [nodes[idx] for idx in path_idx]

    # Select pairs: all pairs for <= 4 accesses, else star from access 0 + ring links
    n_acc = len(access_points)
    pairs: List[Tuple[int, int]] = []
    if n_acc <= 4:
        for i in range(n_acc):
            for j in range(i + 1, n_acc):
                pairs.append((i, j))
    else:
        for j in range(1, n_acc):
            pairs.append((0, j))
        for j in range(1, n_acc - 1):
            pairs.append((j, j + 1))

    corridors: List[Dict[str, Any]] = []
    for i, j in pairs:
        id_a, pt_a = access_points[i]
        id_b, pt_b = access_points[j]
        if float(np.linalg.norm(pt_b - pt_a)) < 0.35:
            continue
        pts = _shortest_path(pt_a, pt_b)
        length_m = sum(float(np.linalg.norm(pts[k + 1] - pts[k])) for k in range(len(pts) - 1))
        corridors.append(
            {
                "from_id": id_a,
                "to_id": id_b,
                "width_m": 0.90,
                "length_m": _r(length_m),
                "polyline": [_rpt(p) for p in pts],
            }
        )
    return corridors


def _infer_room_roles(
    room_types: Dict[str, str],
    room_areas: Dict[str, float],
    door_graph: Dict[str, Set[str]],
    all_graph: Dict[str, Set[str]],
) -> Dict[str, str]:
    """Infer architectural sub-roles (`master`, `ensuite`, `powder`, `shared`, etc.)."""
    roles: Dict[str, str] = {}

    # 1. Bathrooms first so bedrooms can detect attached ensuite baths
    ensuite_bedrooms: Set[str] = set()
    for rid, rtype in room_types.items():
        if rtype != "bathroom":
            continue
        neighbors = door_graph.get(rid) or all_graph.get(rid) or set()
        bed_nbrs = [n for n in neighbors if room_types.get(n) == "bedroom"]
        pub_nbrs = [n for n in neighbors if room_types.get(n) in ("foyer", "living")]
        if len(neighbors) == 1 and len(bed_nbrs) == 1:
            roles[rid] = "ensuite"
            ensuite_bedrooms.add(bed_nbrs[0])
        elif room_areas.get(rid, 99.0) < 3.5 and pub_nbrs and not bed_nbrs:
            roles[rid] = "powder"
        else:
            roles[rid] = "shared"

    # 2. Bedrooms: bedroom with ensuite (or largest bedroom) is master
    bedrooms = [rid for rid, rt in room_types.items() if rt == "bedroom"]
    master_id: Optional[str] = None
    if bedrooms:
        if ensuite_bedrooms:
            master_id = max(ensuite_bedrooms, key=lambda b: room_areas.get(b, 0.0))
        else:
            master_id = max(bedrooms, key=lambda b: room_areas.get(b, 0.0))
    for rid in bedrooms:
        roles[rid] = "master" if rid == master_id else "standard"

    # 3. Remaining room types
    for rid, rtype in room_types.items():
        if rid in roles:
            continue
        if rtype == "living":
            roles[rid] = "primary_living_dining"
        elif rtype == "kitchen":
            roles[rid] = "kitchen"
        elif rtype == "balcony":
            roles[rid] = "outdoor_balcony"
        elif rtype == "foyer":
            roles[rid] = "entry_foyer"
        elif rtype == "corridor":
            roles[rid] = "circulation_hallway"
        elif rtype == "storage":
            roles[rid] = "utility_storage"
        elif rtype == "stair":
            roles[rid] = "vertical_circulation"
        else:
            roles[rid] = rtype
    return roles


# ---------------------------------------------------------------------------
# Main synthesis entry point
# ---------------------------------------------------------------------------


def synthesize_floorplan_geometry(
    plan: FloorplanInput,
    config: Optional[GeometryConfig] = None,
) -> ExtractedPlanGeometry:
    """Synthesize global wall topology and rich per-room JSON representations in SI meters."""
    cfg = config if config is not None else GeometryConfig()
    ext_t = max(float(cfg.ext_wall_m), 0.04)
    int_t = max(float(cfg.int_wall_m), 0.04)
    rail_t = max(float(cfg.railing_thickness_m), 0.04)

    # 1. Build valid Shapely polygons in world meters
    bnd_poly: Optional[Polygon] = None
    if plan.boundary is not None:
        bp = _to_valid_polygon(plan.boundary.coords)
        if not bp.is_empty:
            bnd_poly = bp

    raw_room_polys: Dict[str, Polygon] = {}
    room_types: Dict[str, str] = {}
    room_order: List[str] = []
    interior_ids: List[str] = []
    balcony_ids: List[str] = []
    stairs: List[StairGeometry] = []

    for r in plan.rooms:
        poly = _to_valid_polygon(r.coords)
        if poly.is_empty:
            continue
        raw_room_polys[r.id] = poly
        room_types[r.id] = r.type
        room_order.append(r.id)
        if r.type == "balcony":
            balcony_ids.append(r.id)
        else:
            interior_ids.append(r.id)
            if r.type == "stair":
                sg = _build_stair_geometry(r.id, poly)
                if sg is not None:
                    stairs.append(sg)

    if bnd_poly is None and interior_ids:
        u = unary_union([raw_room_polys[rid] for rid in interior_ids])
        polys = _extract_polygons(u)
        if polys:
            bnd_poly = max(polys, key=lambda p: p.area)

    # 2. Pair edge lookup for open-plan adjacency & wet walls
    pair_edge_types: Dict[Tuple[str, str], Set[str]] = {}
    for e in plan.edges:
        key = (min(e.source, e.target), max(e.source, e.target))
        pair_edge_types.setdefault(key, set()).add(e.type)

    # 3. Synthesize UNCUT exterior walls, interior walls, open-plan dividers, and balcony railings
    ext_wall_uncut = Polygon()
    if bnd_poly is not None:
        outer = bnd_poly.buffer(0.5 * ext_t, join_style="mitre", mitre_limit=2.0)
        inner = bnd_poly.buffer(-0.5 * ext_t, join_style="mitre", mitre_limit=2.0)
        ext_wall_uncut = outer.difference(inner) if not inner.is_empty else outer

    int_wall_pieces: List[Polygon] = []
    open_plan_dividers: List[Tuple[np.ndarray, np.ndarray]] = []
    open_plan_pairs: List[Tuple[str, str, LineString, np.ndarray]] = []
    room_int_wall_lines: Dict[str, List[LineString]] = {rid: [] for rid in room_order}
    tol_touch = 0.025

    for idx_i in range(len(interior_ids)):
        for idx_j in range(idx_i + 1, len(interior_ids)):
            ri, rj = interior_ids[idx_i], interior_ids[idx_j]
            pi, pj = raw_room_polys[ri], raw_room_polys[rj]
            shared = pi.boundary.intersection(pj.boundary)
            segs = _extract_segments(shared, min_len=0.05)
            if not segs:
                shared_tol = pi.boundary.intersection(pj.buffer(tol_touch))
                segs = _extract_segments(shared_tol, min_len=0.05)
            if not segs:
                continue

            key = (min(ri, rj), max(ri, rj))
            etypes = pair_edge_types.get(key, set())
            is_open_passage = ("adjacency" in etypes) and not ({"via_door", "via_window"} & etypes)

            if is_open_passage:
                for p0, p1 in segs:
                    open_plan_dividers.append((p0, p1))
                    dv = p1 - p0
                    dl = max(float(np.linalg.norm(dv)), 1e-9)
                    open_plan_pairs.append((ri, rj, LineString([p0.tolist(), p1.tolist()]), dv / dl))
            else:
                for p0, p1 in segs:
                    ls = LineString([p0.tolist(), p1.tolist()])
                    room_int_wall_lines[ri].append(ls)
                    room_int_wall_lines[rj].append(ls)
                    w = ls.buffer(0.5 * int_t, cap_style="square", join_style="mitre", mitre_limit=2.0)
                    if not w.is_empty:
                        int_wall_pieces.append(w)

    int_wall_uncut = unary_union(int_wall_pieces) if int_wall_pieces else Polygon()
    if not int_wall_uncut.is_empty and not ext_wall_uncut.is_empty:
        int_wall_uncut = int_wall_uncut.difference(ext_wall_uncut)

    # Free balcony guardrails (outer balcony edges not touching the building boundary)
    railing_segments: List[Tuple[np.ndarray, np.ndarray]] = []
    railing_solids: List[Polygon] = []
    bnd_buf = bnd_poly.buffer(0.5 * ext_t + 0.05) if bnd_poly is not None else Polygon()
    for bid in balcony_ids:
        bpoly = raw_room_polys[bid]
        free_edge = bpoly.boundary.difference(bnd_buf) if not bnd_buf.is_empty else bpoly.boundary
        for p0, p1 in _extract_segments(free_edge, min_len=0.08):
            railing_segments.append((p0, p1))
            r_box = LineString([p0.tolist(), p1.tolist()]).buffer(0.5 * rail_t, cap_style="square")
            if not r_box.is_empty:
                railing_solids.append(r_box)
    railing_union = unary_union(railing_solids) if railing_solids else Polygon()

    # Neighbor blocked facade buffer in meters
    neighbor_blocked_geom = _build_neighbor_blocked_geom(
        neighbor=plan.site.neighbor,
        bnd_poly=bnd_poly,
        raw_boundary_coords=plan.boundary.coords if plan.boundary is not None else None,
        tol=max(ext_t * 1.5, 0.35),
    )

    # 4. Compute global OpeningFrames & wall cutouts (for rendered SVG walls)
    opening_frames: List[OpeningFrame] = []
    cutout_boxes: List[Polygon] = []
    probe_dist = max(ext_t * 1.4, 0.30)

    for op in plan.openings:
        center, u, n, width, raw_thick = _compute_opening_axis(op.coords)
        if width < 0.15:
            continue

        on_exterior = False
        if bnd_poly is not None:
            on_exterior = Point(center).distance(bnd_poly.boundary) <= ext_t * 1.15
        if op.type == "front_door" or len(op.connected_rooms) <= 1:
            on_exterior = True
        elif any(room_types.get(rid) == "balcony" for rid in op.connected_rooms):
            on_exterior = True

        wall_depth = ext_t if on_exterior else int_t
        swing_n = _solve_swing_direction(
            op=op,
            center=center,
            normal=n,
            room_polys=raw_room_polys,
            room_types=room_types,
            bnd_poly=bnd_poly,
            probe_dist=probe_dist,
        )

        cut_half_d = max(wall_depth, raw_thick, ext_t) * 0.85
        cut_half_w = 0.5 * width
        c_pts = np.array(
            [
                center - cut_half_w * u - cut_half_d * swing_n,
                center + cut_half_w * u - cut_half_d * swing_n,
                center + cut_half_w * u + cut_half_d * swing_n,
                center - cut_half_w * u + cut_half_d * swing_n,
            ],
            dtype=np.float64,
        )
        cut_poly = _to_valid_polygon(c_pts)
        if not cut_poly.is_empty:
            cutout_boxes.append(cut_poly)

        opening_frames.append(
            OpeningFrame(
                id=op.id,
                type=op.type,
                center=center,
                tangent=u,
                normal=swing_n,
                width=width,
                wall_depth=wall_depth,
                is_external=on_exterior,
                connected_rooms=op.connected_rooms,
            )
        )

    # Subtract cutouts for clean rendered wall solids
    ext_wall_cut = ext_wall_uncut
    int_wall_cut = int_wall_uncut
    if cutout_boxes:
        cut_union = unary_union(cutout_boxes)
        if not ext_wall_cut.is_empty:
            ext_wall_cut = ext_wall_cut.difference(cut_union)
        if not int_wall_cut.is_empty:
            int_wall_cut = int_wall_cut.difference(cut_union)

    ext_wall_polys = _extract_polygons(ext_wall_cut)
    int_wall_polys = _extract_polygons(int_wall_cut)

    # Trim open-plan dividers away from cut wall solids
    wall_union_cut = (
        unary_union(ext_wall_polys + int_wall_polys)
        if (ext_wall_polys or int_wall_polys)
        else Polygon()
    )
    trimmed_dividers: List[Tuple[np.ndarray, np.ndarray]] = []
    for p0, p1 in open_plan_dividers:
        ls = LineString([p0.tolist(), p1.tolist()])
        if not wall_union_cut.is_empty:
            ls = ls.difference(wall_union_cut)
        trimmed_dividers.extend(_extract_segments(ls, min_len=0.05))

    # 5. Compute exact CLEAR INTERIOR FLOOR polygons per room strictly from each room's OWN solid walls
    #    (using cap_style="flat" + join_style="mitre" avoids T-junction square-cap notches biting into
    #    neighboring rooms' open passages while preserving exact corner mitres and 0.0m open-plan insets).
    clear_polys: Dict[str, Polygon] = {}
    clear_rings: Dict[str, np.ndarray] = {}
    world_origins: Dict[str, Tuple[float, float]] = {}
    clear_areas: Dict[str, float] = {}

    def _buffer_merged_lines(lines: List[LineString], half_t: float) -> Polygon:
        if not lines:
            return Polygon()
        u = unary_union(lines)
        try:
            merged = linemerge(u)
        except Exception:
            merged = u
        buf = merged.buffer(half_t, cap_style="flat", join_style="mitre", mitre_limit=2.0)
        return buf if not buf.is_empty else Polygon()

    for rid in room_order:
        raw_p = raw_room_polys[rid]
        sub_geoms: List[Any] = []

        if bnd_poly is not None:
            ext_shared = raw_p.boundary.intersection(bnd_poly.boundary.buffer(0.025))
            ext_segs = [LineString([a.tolist(), b.tolist()]) for a, b in _extract_segments(ext_shared, min_len=0.04)]
            ext_strip = _buffer_merged_lines(ext_segs, 0.5 * ext_t)
            if not ext_strip.is_empty:
                sub_geoms.append(ext_strip)

        if room_types[rid] == "balcony":
            bnd_edge_tol = bnd_poly.boundary.buffer(0.025) if bnd_poly is not None else Polygon()
            free_edge = raw_p.boundary.difference(bnd_edge_tol) if not bnd_edge_tol.is_empty else raw_p.boundary
            rail_segs = [LineString([a.tolist(), b.tolist()]) for a, b in _extract_segments(free_edge, min_len=0.05)]
            if rail_segs:
                u_rail = unary_union(rail_segs)
                try:
                    m_rail = linemerge(u_rail)
                except Exception:
                    m_rail = u_rail
                rail_strip = m_rail.buffer(0.5 * rail_t, cap_style="square", join_style="mitre", mitre_limit=2.0)
                if not rail_strip.is_empty:
                    sub_geoms.append(rail_strip)
        else:
            int_strip = _buffer_merged_lines(room_int_wall_lines.get(rid, []), 0.5 * int_t)
            if not int_strip.is_empty:
                sub_geoms.append(int_strip)

        diff = raw_p.difference(unary_union(sub_geoms)) if sub_geoms else raw_p

        cand_polys = _extract_polygons(diff)
        if cand_polys:
            cp = max(cand_polys, key=lambda p: p.area)
        else:
            fallback = raw_p.buffer(-0.5 * int_t)
            cand_fb = _extract_polygons(fallback)
            cp = max(cand_fb, key=lambda p: p.area) if cand_fb else raw_p

        # Morphological opening vaporizes sub-centimeter floating-point hair spikes at T-junctions
        # while leaving orthogonal room corners mathematically exact.
        opened = cp.buffer(-0.015, join_style="mitre", mitre_limit=2.0).buffer(
            0.015, join_style="mitre", mitre_limit=2.0
        )
        opened_polys = _extract_polygons(opened)
        if opened_polys:
            best_open = max(opened_polys, key=lambda p: p.area)
            if best_open.area >= 0.85 * cp.area:
                cp = best_open

        ring = _canonicalize_ccw_ring(cp)
        cp_clean = _to_valid_polygon(ring)
        if cp_clean.is_empty:
            cp_clean = cp
            ring = _canonicalize_ccw_ring(cp_clean)

        minx, miny, _, _ = cp_clean.bounds
        wx0 = round(float(minx), 4)
        wy0 = round(float(miny), 4)

        # Verify the 0.01m-rounded local polygon is also strictly simple & valid
        local_rounded = np.round(ring - np.array([wx0, wy0], dtype=np.float64), 2)
        dedup_r: List[np.ndarray] = []
        for pt in local_rounded:
            if not dedup_r or float(np.linalg.norm(pt - dedup_r[-1])) > 1e-4:
                dedup_r.append(pt)
        if len(dedup_r) > 1 and float(np.linalg.norm(dedup_r[0] - dedup_r[-1])) <= 1e-4:
            dedup_r.pop()
        if len(dedup_r) >= 3:
            p_r = Polygon(dedup_r)
            if not p_r.is_valid:
                p_fixed = _to_valid_polygon(np.asarray(dedup_r, dtype=np.float64))
                if not p_fixed.is_empty:
                    fixed_local_ring = _canonicalize_ccw_ring(p_fixed)
                    ring = fixed_local_ring + np.array([wx0, wy0], dtype=np.float64)
                    cp_clean = _to_valid_polygon(ring)
                    minx, miny, _, _ = cp_clean.bounds
                    wx0 = round(float(minx), 4)
                    wy0 = round(float(miny), 4)

        clear_polys[rid] = cp_clean
        clear_rings[rid] = ring
        world_origins[rid] = (wx0, wy0)
        clear_areas[rid] = float(cp_clean.area)

    # 6. Build connectivity graphs and infer roles across the entire floorplan
    door_graph: Dict[str, Set[str]] = {rid: set() for rid in room_order}
    all_graph: Dict[str, Set[str]] = {rid: set() for rid in room_order}
    for op in opening_frames:
        if op.type == "door" and len(op.connected_rooms) >= 2:
            a, b = op.connected_rooms[0], op.connected_rooms[1]
            if a in door_graph and b in door_graph:
                door_graph[a].add(b)
                door_graph[b].add(a)
                all_graph[a].add(b)
                all_graph[b].add(a)
    for e in plan.edges:
        if e.source in all_graph and e.target in all_graph:
            all_graph[e.source].add(e.target)
            all_graph[e.target].add(e.source)
            if e.type == "via_door":
                door_graph[e.source].add(e.target)
                door_graph[e.target].add(e.source)

    room_roles = _infer_room_roles(room_types, clear_areas, door_graph, all_graph)

    # Collect all raw room vertices for exact wall-transition splitting
    all_split_pts: List[np.ndarray] = []
    for rid in room_order:
        all_split_pts.extend(np.asarray(raw_room_polys[rid].exterior.coords[:-1], dtype=np.float64))
    for p0, p1 in open_plan_dividers:
        all_split_pts.append(p0)
        all_split_pts.append(p1)
    if bnd_poly is not None:
        all_split_pts.extend(np.asarray(bnd_poly.exterior.coords[:-1], dtype=np.float64))
    split_pts_arr = np.asarray(all_split_pts, dtype=np.float64) if all_split_pts else np.zeros((0, 2))

    # Global apartment summary constants
    total_net_area = sum(clear_areas[rid] for rid in interior_ids)
    total_balcony_area = sum(clear_areas[rid] for rid in balcony_ids)
    bedroom_count = sum(1 for rid in room_order if room_types[rid] == "bedroom")
    bathroom_count = sum(1 for rid in room_order if room_types[rid] == "bathroom")

    # 7. Extract rich per-room descriptions
    room_payloads: Dict[str, Dict[str, Any]] = {}

    for rid in room_order:
        rtype = room_types[rid]
        role = room_roles[rid]
        zone = ROOM_TYPE_TO_ZONE.get(rtype, "public")
        wx0, wy0 = world_origins[rid]
        w_origin = np.array([wx0, wy0], dtype=np.float64)
        world_ring = clear_rings[rid]
        local_ring = world_ring - w_origin
        local_poly = _to_valid_polygon(local_ring)
        if local_poly.is_empty:
            local_poly = Polygon(local_ring)

        # ---- 7a. Split & classify perimeter walls W0..Wn ----
        raw_subwalls: List[Dict[str, Any]] = []
        n_v = len(world_ring)
        for edge_idx in range(n_v):
            p0_w = world_ring[edge_idx]
            p1_w = world_ring[(edge_idx + 1) % n_v]
            vec = p1_w - p0_w
            elen = float(np.linalg.norm(vec))
            if elen < 1e-4:
                continue
            u = vec / elen
            n_in = np.array([-u[1], u[0]], dtype=np.float64)
            n_out = -n_in

            # Collect split parameters along edge from nearby room/boundary/divider vertices
            ts = [0.0, elen]
            if len(split_pts_arr) > 0 and elen > 0.12:
                rel = split_pts_arr - p0_w
                proj = rel @ u
                perp = np.abs(rel @ n_out)
                mask = (proj > 0.04) & (proj < elen - 0.04) & (perp <= ext_t + 0.14)
                for val in proj[mask]:
                    ts.append(float(val))
            ts_merged = _merge_sorted_coords(ts, tol=0.04)
            ts_merged[0] = 0.0
            if len(ts_merged) == 1:
                ts_merged.append(elen)
            else:
                ts_merged[-1] = elen

            def _classify_subseg(ta: float, tb: float) -> Tuple[str, float, Dict[str, Any]]:
                mid_w = p0_w + (0.5 * (ta + tb)) * u
                mid_pt = Point(mid_w)

                # Check open-plan divider match first (for interior rooms; require parallel alignment)
                if rtype != "balcony":
                    for ra, rb, div_ls, div_u in open_plan_pairs:
                        if (
                            rid in (ra, rb)
                            and abs(float(np.dot(u, div_u))) >= 0.85
                            and mid_pt.distance(div_ls) <= 0.07
                        ):
                            other = rb if ra == rid else ra
                            return (
                                "open_passage",
                                0.0,
                                {
                                    "kind": "room",
                                    "room_id": other,
                                    "room_type": room_types[other],
                                    "role": room_roles[other],
                                },
                            )

                # Check exterior boundary for interior rooms
                if rtype != "balcony" and bnd_poly is not None:
                    on_bnd = mid_pt.distance(bnd_poly.boundary) <= 0.5 * ext_t + 0.04
                    out_probe_ext = Point(mid_w + (0.5 * ext_t + 0.14) * n_out)
                    if on_bnd and not bnd_poly.contains(out_probe_ext):
                        # Could border a balcony outside the building boundary
                        for bid in balcony_ids:
                            if raw_room_polys[bid].contains(out_probe_ext) or raw_room_polys[bid].buffer(0.05).contains(out_probe_ext):
                                return (
                                    "exterior_wall",
                                    ext_t,
                                    {
                                        "kind": "room",
                                        "room_id": bid,
                                        "room_type": "balcony",
                                        "role": room_roles[bid],
                                    },
                                )
                        is_party = (
                            not neighbor_blocked_geom.is_empty
                            and (
                                neighbor_blocked_geom.contains(mid_pt)
                                or neighbor_blocked_geom.contains(out_probe_ext)
                                or mid_pt.distance(neighbor_blocked_geom) <= 0.5 * ext_t + 0.08
                            )
                        )
                        if is_party:
                            return ("party_wall", ext_t, {"kind": "neighbor_building"})
                        return ("exterior_wall", ext_t, {"kind": "exterior"})

                # Interior partition probe (or balcony touching interior)
                probe_dists = (
                    (0.5 * ext_t + 0.14, 0.5 * ext_t + 0.25)
                    if rtype == "balcony"
                    else (0.5 * int_t + 0.08, 0.5 * ext_t + 0.14)
                )
                hit_room: Optional[str] = None
                for pd in probe_dists:
                    ppt = Point(mid_w + pd * n_out)
                    for other_id in room_order:
                        if other_id == rid:
                            continue
                        if raw_room_polys[other_id].contains(ppt):
                            hit_room = other_id
                            break
                    if hit_room is not None:
                        break

                if hit_room is not None:
                    other_type = room_types[hit_room]
                    adj_info = {
                        "kind": "room",
                        "room_id": hit_room,
                        "room_type": other_type,
                        "role": room_roles[hit_room],
                    }
                    if rtype == "balcony":
                        if other_type == "balcony":
                            return ("interior_wall", int_t, adj_info)
                        return ("exterior_wall", ext_t, adj_info)
                    if other_type == "balcony":
                        return ("exterior_wall", ext_t, adj_info)

                    key = (min(rid, hit_room), max(rid, hit_room))
                    etypes = pair_edge_types.get(key, set())
                    if ("adjacency" in etypes) and not ({"via_door", "via_window"} & etypes):
                        return ("open_passage", 0.0, adj_info)
                    if ("wet_wall" in etypes) or (rtype in WET_ROOM_TYPES and other_type in WET_ROOM_TYPES):
                        return ("wet_wall", int_t, adj_info)
                    return ("interior_wall", int_t, adj_info)

                # Balcony free outer edge
                if rtype == "balcony":
                    return ("balcony_railing", rail_t, {"kind": "exterior"})

                # Fallback for interior room touching exterior without explicit boundary polygon
                is_party = not neighbor_blocked_geom.is_empty and mid_pt.distance(neighbor_blocked_geom) <= ext_t + 0.10
                if is_party:
                    return ("party_wall", ext_t, {"kind": "neighbor_building"})
                return ("exterior_wall", ext_t, {"kind": "exterior"})

            edge_pieces: List[Dict[str, Any]] = []
            for k in range(len(ts_merged) - 1):
                ta, tb = ts_merged[k], ts_merged[k + 1]
                if tb - ta < 1e-4:
                    continue
                w_kind, w_thick, adj_info = _classify_subseg(ta, tb)
                adj_key = adj_info.get("room_id") or adj_info.get("kind")
                if (
                    edge_pieces
                    and edge_pieces[-1]["kind"] == w_kind
                    and edge_pieces[-1]["_adj_key"] == adj_key
                ):
                    edge_pieces[-1]["tb"] = tb
                else:
                    edge_pieces.append(
                        {
                            "ta": ta,
                            "tb": tb,
                            "kind": w_kind,
                            "thickness_m": w_thick,
                            "adjacent_to": adj_info,
                            "_adj_key": adj_key,
                        }
                    )

            # Absorb tiny corner slivers (< 0.08 m) when multiple pieces exist on one edge
            if len(edge_pieces) > 1:
                compacted: List[Dict[str, Any]] = []
                for piece in edge_pieces:
                    plen = piece["tb"] - piece["ta"]
                    if plen < 0.08 and compacted:
                        compacted[-1]["tb"] = piece["tb"]
                    else:
                        compacted.append(piece)
                # If the very first piece was a tiny sliver, merge it forward into piece[1]
                if len(compacted) > 1 and (compacted[0]["tb"] - compacted[0]["ta"]) < 0.08:
                    compacted[1]["ta"] = compacted[0]["ta"]
                    compacted.pop(0)
                edge_pieces = compacted

            for piece in edge_pieces:
                sa = p0_w + piece["ta"] * u
                sb = p0_w + piece["tb"] * u
                slen = float(np.linalg.norm(sb - sa))
                if slen < 1e-4:
                    continue
                raw_subwalls.append(
                    {
                        "p0_w": sa,
                        "p1_w": sb,
                        "p0_l": sa - w_origin,
                        "p1_l": sb - w_origin,
                        "length_m": slen,
                        "u": u,
                        "n_in": n_in,
                        "n_out": n_out,
                        "side": _cardinal_from_normal(float(n_out[0]), float(n_out[1])),
                        "kind": piece["kind"],
                        "thickness_m": piece["thickness_m"],
                        "adjacent_to": piece["adjacent_to"],
                        "opening_ids": [],
                        "blocked_intervals": [],
                        "window_intervals": [],
                    }
                )

        # Assign sequential wall IDs W0..Wn
        for w_idx, sw in enumerate(raw_subwalls):
            sw["id"] = f"W{w_idx}"

        # ---- 7b. Match doors, front_doors, and windows to room walls ----
        room_doors: List[Dict[str, Any]] = []
        room_windows: List[Dict[str, Any]] = []
        room_open_passages: List[Dict[str, Any]] = []
        keep_clear_zones: List[Dict[str, Any]] = []
        access_points: List[Tuple[str, np.ndarray]] = []
        door_clear_polys_local: List[Polygon] = []

        for op in opening_frames:
            is_listed = rid in op.connected_rooms
            dist_to_room = Point(op.center).distance(clear_polys[rid].boundary)
            if not is_listed and dist_to_room > max(ext_t, 0.20) + 0.14:
                continue

            # Find best parallel wall segment in this room
            best_wall: Optional[Dict[str, Any]] = None
            best_score = float("inf")
            best_span = (0.0, 0.0)

            for sw in raw_subwalls:
                if abs(float(np.dot(sw["u"], op.tangent))) < 0.70:
                    continue
                rel_c = op.center - sw["p0_w"]
                perp_d = abs(float(np.dot(rel_c, sw["n_out"])))
                if perp_d > max(ext_t, 0.20) + 0.18:
                    continue
                t_c = float(np.dot(rel_c, sw["u"]))
                half_w = 0.5 * op.width
                t0 = max(0.0, t_c - half_w)
                t1 = min(sw["length_m"], t_c + half_w)
                ov = t1 - t0
                if ov < min(0.18, 0.35 * op.width):
                    continue
                # Score favors smallest perpendicular distance and fullest span coverage
                score = perp_d - 0.10 * (ov / max(op.width, 1e-4))
                if score < best_score:
                    best_score = score
                    best_wall = sw
                    best_span = (t0, t1)

            if best_wall is None:
                continue

            t0, t1 = best_span
            p_start_l = best_wall["p0_l"] + t0 * best_wall["u"]
            p_end_l = best_wall["p0_l"] + t1 * best_wall["u"]
            p_mid_l = 0.5 * (p_start_l + p_end_l)
            proj_w = max(t1 - t0, 0.05)

            best_wall["opening_ids"].append(op.id)
            best_wall["blocked_intervals"].append((t0, t1))

            if op.type in ("door", "front_door"):
                if op.type == "front_door":
                    connects_to: Dict[str, Any] = {"kind": "outside", "label": "exterior_entry"}
                else:
                    others = [x for x in op.connected_rooms if x != rid and x in room_types]
                    if others:
                        oid = others[0]
                        connects_to = {
                            "kind": "room",
                            "room_id": oid,
                            "room_type": room_types[oid],
                            "role": room_roles[oid],
                        }
                    elif best_wall["adjacent_to"].get("kind") == "room":
                        connects_to = dict(best_wall["adjacent_to"])
                    else:
                        connects_to = {"kind": "outside", "label": "exterior"}

                swings_in = (
                    True
                    if op.type == "front_door"
                    else bool(float(np.dot(op.normal, best_wall["n_in"])) > 0.0)
                )
                swing_vec = best_wall["n_in"] if swings_in else -best_wall["n_in"]
                clear_depth = max(proj_w, 0.80) if swings_in else 0.50

                c_rect = Polygon(
                    [
                        p_start_l.tolist(),
                        p_end_l.tolist(),
                        (p_end_l + clear_depth * best_wall["n_in"]).tolist(),
                        (p_start_l + clear_depth * best_wall["n_in"]).tolist(),
                    ]
                )
                c_clipped = c_rect.intersection(local_poly)
                if c_clipped.is_empty or c_clipped.area < 1e-4:
                    c_clipped = c_rect
                cb = c_clipped.bounds  # (minx, miny, maxx, maxy)
                c_bbox = [_r(cb[0]), _r(cb[1]), _r(cb[2]), _r(cb[3])]
                if swings_in:
                    door_clear_polys_local.append(c_clipped)

                room_doors.append(
                    {
                        "id": op.id,
                        "type": op.type,
                        "wall_id": best_wall["id"],
                        "wall_side": best_wall["side"],
                        "offset_start_m": _r(t0),
                        "offset_end_m": _r(t1),
                        "start": _rpt(p_start_l),
                        "end": _rpt(p_end_l),
                        "center": _rpt(p_mid_l),
                        "width_m": _r(proj_w),
                        "height_m": _r(cfg.door_height_m),
                        "connects_to": connects_to,
                        "swings_into_this_room": swings_in,
                        "swing_direction": [_r(swing_vec[0], 3), _r(swing_vec[1], 3)],
                        "clearance_bbox": c_bbox,
                    }
                )
                keep_clear_zones.append(
                    {
                        "source_id": op.id,
                        "reason": "door_swing" if swings_in else "door_approach",
                        "bbox": c_bbox,
                    }
                )
                acc_pt = p_mid_l + 0.35 * best_wall["n_in"]
                if not local_poly.buffer(0.01).contains(Point(acc_pt)):
                    acc_pt = p_mid_l + 0.15 * best_wall["n_in"]
                access_points.append((op.id, acc_pt))

            elif op.type == "window":
                others = [x for x in op.connected_rooms if x != rid and x in room_types]
                if others:
                    oid = others[0]
                    looks_at: Dict[str, Any] = {
                        "kind": "room",
                        "room_id": oid,
                        "room_type": room_types[oid],
                        "cardinal_direction": best_wall["side"],
                    }
                elif best_wall["adjacent_to"].get("kind") == "room":
                    adj_r = best_wall["adjacent_to"]
                    looks_at = {
                        "kind": "room",
                        "room_id": adj_r["room_id"],
                        "room_type": adj_r["room_type"],
                        "cardinal_direction": best_wall["side"],
                    }
                else:
                    blocked_nbr = bool(
                        not neighbor_blocked_geom.is_empty
                        and Point(op.center).distance(neighbor_blocked_geom) <= ext_t + 0.18
                    )
                    looks_at = {
                        "kind": "exterior",
                        "cardinal_direction": best_wall["side"],
                        "blocked_by_neighbor": blocked_nbr,
                    }

                best_wall["window_intervals"].append((op.id, t0, t1, cfg.window_sill_m))
                room_windows.append(
                    {
                        "id": op.id,
                        "wall_id": best_wall["id"],
                        "wall_side": best_wall["side"],
                        "offset_start_m": _r(t0),
                        "offset_end_m": _r(t1),
                        "start": _rpt(p_start_l),
                        "end": _rpt(p_end_l),
                        "center": _rpt(p_mid_l),
                        "width_m": _r(proj_w),
                        "sill_height_m": _r(cfg.window_sill_m),
                        "window_height_m": _r(cfg.window_height_m),
                        "looks_at": looks_at,
                    }
                )

        # ---- 7c. Emit open_passages from `open_passage` walls (>= 0.40 m walkable width) ----
        for sw in raw_subwalls:
            if sw["kind"] != "open_passage" or sw["length_m"] < 0.40:
                continue
            adj = sw["adjacent_to"]
            target_id = adj.get("room_id", "adjacent")
            pid = f"passage_{rid}_to_{target_id}_{sw['id']}"
            p_start_l = sw["p0_l"]
            p_end_l = sw["p1_l"]
            p_mid_l = 0.5 * (p_start_l + p_end_l)

            t_depth = 0.60
            t_rect = Polygon(
                [
                    p_start_l.tolist(),
                    p_end_l.tolist(),
                    (p_end_l + t_depth * sw["n_in"]).tolist(),
                    (p_start_l + t_depth * sw["n_in"]).tolist(),
                ]
            )
            t_clipped = t_rect.intersection(local_poly)
            if t_clipped.is_empty or t_clipped.area < 1e-4:
                t_clipped = t_rect
            tb = t_clipped.bounds
            t_bbox = [_r(tb[0]), _r(tb[1]), _r(tb[2]), _r(tb[3])]

            room_open_passages.append(
                {
                    "id": pid,
                    "wall_id": sw["id"],
                    "wall_side": sw["side"],
                    "start": _rpt(p_start_l),
                    "end": _rpt(p_end_l),
                    "center": _rpt(p_mid_l),
                    "width_m": _r(sw["length_m"]),
                    "connects_to": dict(adj),
                    "threshold_clearance_bbox": t_bbox,
                }
            )
            keep_clear_zones.append(
                {
                    "source_id": pid,
                    "reason": "open_passage_threshold",
                    "bbox": t_bbox,
                }
            )
            acc_pt = p_mid_l + 0.35 * sw["n_in"]
            if not local_poly.buffer(0.01).contains(Point(acc_pt)):
                acc_pt = p_mid_l + 0.15 * sw["n_in"]
            access_points.append((pid, acc_pt))

        # ---- 7d. Compute unobstructed `usable_wall_runs` & `under_window_runs` per wall ----
        walls_out: List[Dict[str, Any]] = []
        solid_kinds = {"exterior_wall", "interior_wall", "wet_wall", "party_wall"}
        for sw in raw_subwalls:
            usable_runs: List[Dict[str, Any]] = []
            under_win_runs: List[Dict[str, Any]] = []
            if sw["kind"] in solid_kinds:
                blocked = list(sw["blocked_intervals"])
                # Also subtract any door-swing clearance boxes that touch this wall
                w_line = LineString([sw["p0_l"].tolist(), sw["p1_l"].tolist()])
                for dpoly in door_clear_polys_local:
                    inter = w_line.intersection(dpoly.buffer(0.04))
                    for seg_a, seg_b in _extract_segments(inter, min_len=0.04):
                        ta = float(np.dot(seg_a - sw["p0_l"], sw["u"]))
                        tb = float(np.dot(seg_b - sw["p0_l"], sw["u"]))
                        blocked.append((min(ta, tb), max(ta, tb)))

                for r0, r1 in _subtract_intervals(sw["length_m"], blocked, min_run=0.20):
                    usable_runs.append(
                        {
                            "start_m": _r(r0),
                            "end_m": _r(r1),
                            "length_m": _r(r1 - r0),
                            "start_xy": _rpt(sw["p0_l"] + r0 * sw["u"]),
                            "end_xy": _rpt(sw["p0_l"] + r1 * sw["u"]),
                        }
                    )

                for wid, wt0, wt1, sill_h in sw["window_intervals"]:
                    if wt1 - wt0 >= 0.25:
                        under_win_runs.append(
                            {
                                "window_id": wid,
                                "start_m": _r(wt0),
                                "end_m": _r(wt1),
                                "length_m": _r(wt1 - wt0),
                                "max_height_m": _r(sill_h),
                                "start_xy": _rpt(sw["p0_l"] + wt0 * sw["u"]),
                                "end_xy": _rpt(sw["p0_l"] + wt1 * sw["u"]),
                            }
                        )

            wall_entry: Dict[str, Any] = {
                "id": sw["id"],
                "start": _rpt(sw["p0_l"]),
                "end": _rpt(sw["p1_l"]),
                "length_m": _r(sw["length_m"]),
                "side": sw["side"],
                "inward_normal": [_r(sw["n_in"][0], 3), _r(sw["n_in"][1], 3)],
                "kind": sw["kind"],
                "thickness_m": _r(sw["thickness_m"]),
                "adjacent_to": sw["adjacent_to"],
                "openings": sw["opening_ids"],
                "usable_wall_runs": usable_runs,
            }
            if under_win_runs:
                wall_entry["under_window_runs"] = under_win_runs
            walls_out.append(wall_entry)

        # ---- 7e. Subzones, circulation, furnishable flag, & apartment context ----
        shape_type, subzones = _decompose_rectangular_subzones(local_poly)
        circulation = _compute_circulation_corridors(local_poly, access_points)

        lminx, lminy, lmaxx, lmaxy = local_poly.bounds
        area_sqm = float(local_poly.area)
        furnishable = (rtype != "stair") and (area_sqm >= 0.80)
        if rtype == "stair":
            furnishing_hint = "non_furnishable_stair"
        elif area_sqm < 0.80:
            furnishing_hint = "too_small"
        elif rtype in ("corridor", "storage", "balcony", "foyer"):
            furnishing_hint = "optional_light"
        else:
            furnishing_hint = "primary"

        # Connected rooms summary (deduplicated)
        conn_summary: List[Dict[str, Any]] = []
        seen_conn: Set[Tuple[str, str]] = set()
        for d in room_doors:
            ct = d["connects_to"]
            if ct.get("kind") == "room":
                key = (ct["room_id"], d["type"])
                if key not in seen_conn:
                    seen_conn.add(key)
                    conn_summary.append(
                        {
                            "room_id": ct["room_id"],
                            "room_type": ct["room_type"],
                            "role": ct.get("role", ct["room_type"]),
                            "area_sqm": _r(clear_areas.get(ct["room_id"], 0.0)),
                            "via": d["type"],
                        }
                    )
        for p in room_open_passages:
            ct = p["connects_to"]
            if ct.get("kind") == "room":
                key = (ct["room_id"], "open_passage")
                if key not in seen_conn:
                    seen_conn.add(key)
                    conn_summary.append(
                        {
                            "room_id": ct["room_id"],
                            "room_type": ct["room_type"],
                            "role": ct.get("role", ct["room_type"]),
                            "area_sqm": _r(clear_areas.get(ct["room_id"], 0.0)),
                            "via": "open_passage",
                        }
                    )

        room_payloads[rid] = {
            "schema_version": "1.0",
            "plan_id": plan.plan_id,
            "room_id": rid,
            "display_name": _format_room_name(rid),
            "room_type": rtype,
            "zone": zone,
            "role": role,
            "furnishable": furnishable,
            "furnishing_hint": furnishing_hint,
            "units": "m",
            "coordinate_frame": {
                "origin": "local_clear_interior_min_corner",
                "axes": "+X = East, +Y = North",
                "rotation_convention": "0=North(+Y), 90=East(+X), 180=South(-Y), 270=West(-X)",
                "world_origin": [wx0, wy0],
            },
            "world_origin": [wx0, wy0],
            "ceiling_height_m": _r(cfg.ceiling_height_m),
            "bounding_box_m": {
                "width": _r(lmaxx - lminx),
                "height": _r(lmaxy - lminy),
            },
            "area_sqm": _r(area_sqm),
            "perimeter_m": _r(float(local_poly.length)),
            "shape_type": shape_type,
            "boundary_polygon": [_rpt(pt) for pt in local_ring],
            "walls": walls_out,
            "doors": room_doors,
            "open_passages": room_open_passages,
            "windows": room_windows,
            "spatial_helpers": {
                "keep_clear_zones": keep_clear_zones,
                "circulation_corridors": circulation,
                "rectangular_subzones": subzones,
            },
            "apartment_context": {
                "total_net_area_sqm": _r(total_net_area),
                "total_balcony_area_sqm": _r(total_balcony_area),
                "bedroom_count": bedroom_count,
                "bathroom_count": bathroom_count,
                "has_separate_dining": False,
                "connected_rooms_summary": conn_summary,
            },
        }

    # 8. Build lossless global `plan_manifest.json` payload
    def _poly_to_coords_list(poly: Polygon) -> List[List[float]]:
        return [[round(float(x), 4), round(float(y), 4)] for x, y in poly.exterior.coords[:-1]]

    def _poly_to_solid_dict(poly: Polygon) -> Dict[str, Any]:
        return {
            "exterior": _poly_to_coords_list(poly),
            "holes": [
                [[round(float(x), 4), round(float(y), 4)] for x, y in interior.coords[:-1]]
                for interior in poly.interiors
            ],
        }

    manifest_rooms: List[Dict[str, Any]] = []
    for rid in room_order:
        wx0, wy0 = world_origins[rid]
        rp = clear_polys[rid]
        rep = rp.representative_point()
        manifest_rooms.append(
            {
                "room_id": rid,
                "display_name": _format_room_name(rid),
                "room_type": room_types[rid],
                "role": room_roles[rid],
                "zone": ROOM_TYPE_TO_ZONE.get(room_types[rid], "public"),
                "furnishable": room_payloads[rid]["furnishable"],
                "description_file": f"{rid}.json",
                "furniture_file": f"{rid}.furniture.json",
                "world_origin": [wx0, wy0],
                "area_sqm": _r(clear_areas[rid]),
                "label_point": [round(float(rep.x), 4), round(float(rep.y), 4)],
                "centerline_polygon": _poly_to_coords_list(raw_room_polys[rid]),
                "clear_polygon": [[round(float(p[0]), 4), round(float(p[1]), 4)] for p in clear_rings[rid]],
            }
        )

    manifest_payload: Dict[str, Any] = {
        "schema_version": "1.0",
        "plan_id": plan.plan_id,
        "units": "m",
        "axes": "+X = East, +Y = North",
        "rotation_convention": "0=North(+Y), 90=East(+X), 180=South(-Y), 270=West(-X)",
        "geometry_config": {
            "ext_wall_m": round(ext_t, 4),
            "int_wall_m": round(int_t, 4),
            "railing_thickness_m": round(rail_t, 4),
            "ceiling_height_m": round(float(cfg.ceiling_height_m), 4),
            "door_height_m": round(float(cfg.door_height_m), 4),
            "window_sill_m": round(float(cfg.window_sill_m), 4),
            "window_height_m": round(float(cfg.window_height_m), 4),
        },
        "site": plan.site.to_dict(),
        "total_net_area_sqm": _r(total_net_area),
        "total_balcony_area_sqm": _r(total_balcony_area),
        "boundary_polygon": _poly_to_coords_list(bnd_poly) if bnd_poly is not None else [],
        "ext_wall_polygons": [_poly_to_solid_dict(p) for p in ext_wall_polys],
        "int_wall_polygons": [_poly_to_solid_dict(p) for p in int_wall_polys],
        "open_plan_dividers": [
            [[round(float(a[0]), 4), round(float(a[1]), 4)], [round(float(b[0]), 4), round(float(b[1]), 4)]]
            for a, b in trimmed_dividers
        ],
        "railing_segments": [
            [[round(float(a[0]), 4), round(float(a[1]), 4)], [round(float(b[0]), 4), round(float(b[1]), 4)]]
            for a, b in railing_segments
        ],
        "stairs": [s.to_manifest_dict() for s in stairs],
        "openings": [o.to_manifest_dict() for o in opening_frames],
        "edges": [{"source": e.source, "target": e.target, "type": e.type} for e in plan.edges],
        "rooms": manifest_rooms,
    }

    return ExtractedPlanGeometry(
        plan_id=plan.plan_id,
        config=cfg,
        boundary_poly=bnd_poly,
        ext_wall_polys=ext_wall_polys,
        int_wall_polys=int_wall_polys,
        open_plan_dividers=trimmed_dividers,
        railing_segments=railing_segments,
        stairs=stairs,
        openings=opening_frames,
        room_payloads=room_payloads,
        manifest_payload=manifest_payload,
    )
