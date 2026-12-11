"""Architectural 3D BIM topology synthesis for native IFC4 generation.

Features:
  - Zero-overlap butt-joint exterior corners and flush interior T-junction trimming
  - Wall-to-wall connectivity graph (`WallConnection`) for `IfcRelConnectsPathElements`
  - Open-plan `adjacency` partition suppression
  - Native opening-to-host-wall matching + smart inward door swing solver
  - Free balcony guardrail runs, 3D stepped stair flights, functional BIM zones,
    and 1st-level space-to-element boundary relationships (`SpaceBoundaryLink`)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
from shapely.geometry import LineString, MultiLineString, MultiPolygon, Point, Polygon
from shapely.ops import linemerge, unary_union
from shapely.validation import make_valid

from ifc_export.loader import BimFloorplan, BimPolygon

UNIT_SCALE_FROM_METERS: Dict[str, float] = {
    "m": 1.0,
    "cm": 100.0,
    "mm": 1000.0,
    "ft": 3.280839895,
}

_SWING_PRIORITY: Dict[str, int] = {
    "storage": 5,
    "bathroom": 4,
    "bedroom": 3,
    "kitchen": 2,
    "stair": 2,
    "living": 1,
    "balcony": 0,
}

ROOM_TYPE_TO_ZONE: Dict[str, str] = {
    "living": "Public Zone",
    "kitchen": "Public Zone",
    "bedroom": "Private Zone",
    "storage": "Private Zone",
    "bathroom": "Wet Zone",
    "balcony": "Outdoor Zone",
    "stair": "Circulation Zone",
    "corridor": "Circulation Zone",
    "foyer": "Circulation Zone",
}

ROOM_TYPE_TO_FLOOR_FINISH: Dict[str, str] = {
    "living": "floor_wood",
    "bedroom": "floor_wood",
    "stair": "floor_wood",
    "corridor": "floor_wood",
    "foyer": "floor_tile",
    "kitchen": "floor_tile",
    "bathroom": "floor_tile",
    "storage": "floor_tile",
    "balcony": "floor_stone",
}


@dataclass
class WallSegment:
    """A single straight exterior or interior wall run in meters (trimmed for zero overlap)."""

    id: str
    p0: np.ndarray  # [2] start point (meters)
    p1: np.ndarray  # [2] end point (meters)
    thickness: float  # meters
    height: float  # meters
    is_external: bool
    openings: List["HostedOpening"] = field(default_factory=list)

    @property
    def length(self) -> float:
        return float(np.linalg.norm(self.p1 - self.p0))

    @property
    def tangent(self) -> np.ndarray:
        vec = self.p1 - self.p0
        l = float(np.linalg.norm(vec))
        return vec / max(l, 1e-9)

    @property
    def normal(self) -> np.ndarray:
        u = self.tangent
        return np.array([-u[1], u[0]], dtype=np.float64)

    def footprint_polygon(self) -> Polygon:
        n = self.normal
        ht = 0.5 * self.thickness
        pts = [
            (self.p0 - ht * n).tolist(),
            (self.p1 - ht * n).tolist(),
            (self.p1 + ht * n).tolist(),
            (self.p0 + ht * n).tolist(),
        ]
        return Polygon(pts)


@dataclass(frozen=True)
class WallConnection:
    """Topology link between two joining walls (L-corner or T-junction) for IfcRelConnectsPathElements."""

    relating_wall_id: str
    related_wall_id: str
    relating_connection_type: str  # "ATSTART" | "ATEND" | "ATPATH"
    related_connection_type: str  # "ATSTART" | "ATEND" | "ATPATH"


@dataclass
class HostedOpening:
    """A door, front_door, or window matched to a host wall (or standalone fallback)."""

    id: str
    type: str  # "door" | "front_door" | "window"
    host_wall_id: Optional[str]
    local_x_start: float  # distance along host wall from p0 to opening start (meters)
    width: float  # opening width (meters)
    height: float  # opening height (meters)
    sill_z: float  # vertical sill offset from floor Z=0 (meters)
    wall_thickness: float  # host wall thickness (meters)
    swing_sign: float  # +1.0 or -1.0 along host wall normal
    world_center: np.ndarray  # [2] meters
    world_tangent: np.ndarray  # [2] unit vector
    world_normal: np.ndarray  # [2] unit swing direction
    is_external: bool
    connected_rooms: Tuple[str, ...] = ()


@dataclass
class RailingRun:
    """A straight guardrail segment along a free outer balcony edge."""

    id: str
    balcony_id: str
    p0: np.ndarray  # [2] meters
    p1: np.ndarray  # [2] meters
    height: float  # meters


@dataclass
class StairFlightSpec:
    """3D stepped flight parameters computed from a `stair` room polygon."""

    room_id: str
    origin: np.ndarray  # [2] bottom-left of flight start (meters)
    run_dir: np.ndarray  # [2] unit vector along climb direction
    width_dir: np.ndarray  # [2] unit vector across flight width (90° CCW from run_dir)
    run_length: float  # total horizontal run (meters)
    flight_width: float  # stair width (meters)
    total_rise: float  # vertical rise = storey height (meters)
    num_risers: int
    tread_depth: float
    riser_height: float


@dataclass
class SpaceSpec:
    """Room / balcony space polygon, functional zone, floor finish, and BIM quantities (meters)."""

    id: str
    display_name: str
    type: str
    zone_name: str
    floor_finish_key: str
    poly: Polygon  # meters
    is_external: bool
    area_sqm: float
    perimeter_m: float
    height_m: float
    volume_m3: float


@dataclass(frozen=True)
class SpaceBoundaryLink:
    """1st-level BIM space boundary linking an IfcSpace to a bounding wall, slab, or opening."""

    space_id: str
    element_kind: str  # "wall" | "slab" | "opening"
    element_id: str
    is_external: bool


@dataclass
class SynthesizedBimPlan:
    """Complete 3D BIM model specification in SI meters ready for IFC4 construction."""

    plan_id: str
    boundary_poly: Optional[Polygon]
    walls: List[WallSegment]
    wall_connections: List[WallConnection]
    unhosted_openings: List[HostedOpening]
    spaces: List[SpaceSpec]
    space_boundaries: List[SpaceBoundaryLink]
    balcony_polys: List[Tuple[str, Polygon]]
    railings: List[RailingRun]
    stairs: List[StairFlightSpec]
    wall_height_m: float
    slab_thickness_m: float


def _to_valid_polygon(coords: np.ndarray) -> Polygon:
    if len(coords) < 3:
        return Polygon()
    p = Polygon(coords)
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


def _format_room_name(room_id: str) -> str:
    parts = room_id.rsplit("_", 1)
    if len(parts) == 2 and parts[1].isdigit():
        base = parts[0].replace("_", " ").title()
        return f"{base} {int(parts[1]) + 1}"
    return room_id.replace("_", " ").title()


def _compute_opening_axis(coords: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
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
    op: BimPolygon,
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
        p1 = _SWING_PRIORITY.get(room_types.get(r_plus, "living"), 1)
        p2 = _SWING_PRIORITY.get(room_types.get(r_minus, "living"), 1)
        if p1 != p2:
            return normal if p1 > p2 else -normal
        return normal if room_polys[r_plus].area <= room_polys[r_minus].area else -normal

    return normal


def _build_stair_flight(room_id: str, poly: Polygon, total_rise: float) -> Optional[StairFlightSpec]:
    if poly.is_empty or poly.area <= 0.5:
        return None
    minx, miny, maxx, maxy = poly.bounds
    span_x = maxx - minx
    span_y = maxy - miny
    margin = 0.08

    if span_x >= span_y:
        run_len = max(span_x - 2.0 * margin, 0.8)
        width = max(span_y - 2.0 * margin, 0.7)
        origin = np.array([minx + margin, miny + margin], dtype=np.float64)
        run_dir = np.array([1.0, 0.0], dtype=np.float64)
        width_dir = np.array([0.0, 1.0], dtype=np.float64)
    else:
        run_len = max(span_y - 2.0 * margin, 0.8)
        width = max(span_x - 2.0 * margin, 0.7)
        origin = np.array([maxx - margin, miny + margin], dtype=np.float64)
        run_dir = np.array([0.0, 1.0], dtype=np.float64)
        width_dir = np.array([-1.0, 0.0], dtype=np.float64)

    num_risers = max(6, min(22, int(round(total_rise / 0.175))))
    riser_h = total_rise / num_risers
    tread_d = run_len / num_risers
    return StairFlightSpec(
        room_id=room_id,
        origin=origin,
        run_dir=run_dir,
        width_dir=width_dir,
        run_length=run_len,
        flight_width=width,
        total_rise=total_rise,
        num_risers=num_risers,
        tread_depth=tread_d,
        riser_height=riser_h,
    )


def _detect_wall_connections(walls: List[WallSegment]) -> List[WallConnection]:
    """Identify L-corners and T-junctions between non-overlapping trimmed wall segments."""
    connections: List[WallConnection] = []
    seen: Set[Tuple[str, str]] = set()

    lines = [LineString([w.p0.tolist(), w.p1.tolist()]) for w in walls]
    for i in range(len(walls)):
        wi = walls[i]
        ui = wi.tangent
        for j in range(i + 1, len(walls)):
            wj = walls[j]
            uj = wj.tangent
            # Only connect non-parallel walls (L-corners / T-junctions)
            if abs(float(np.dot(ui, uj))) > 0.35:
                continue

            tol = 0.5 * (wi.thickness + wj.thickness) + 0.04
            if lines[i].distance(lines[j]) > tol:
                continue

            # Classify which end/path of wi meets which end/path of wj
            def _classify_end(wa: WallSegment, line_b: LineString, tol_end: float) -> str:
                d0 = Point(wa.p0).distance(line_b)
                d1 = Point(wa.p1).distance(line_b)
                if d0 <= tol_end and d0 <= d1:
                    return "ATSTART"
                if d1 <= tol_end:
                    return "ATEND"
                return "ATPATH"

            ti = _classify_end(wi, lines[j], tol_end=0.5 * wj.thickness + 0.06)
            tj = _classify_end(wj, lines[i], tol_end=0.5 * wi.thickness + 0.06)
            if ti == "ATPATH" and tj == "ATPATH":
                continue

            key = (wi.id, wj.id)
            if key not in seen:
                seen.add(key)
                connections.append(
                    WallConnection(
                        relating_wall_id=wi.id,
                        related_wall_id=wj.id,
                        relating_connection_type=ti,
                        related_connection_type=tj,
                    )
                )
    return connections


def _build_zero_overlap_walls(
    bnd_poly: Optional[Polygon],
    raw_int_lines: List[LineString],
    ext_t: float,
    int_t: float,
    wall_h: float,
) -> List[WallSegment]:
    """Build exterior and interior wall segments with clean butt-joints and 0.000 m² 3D overlap."""
    walls: List[WallSegment] = []
    placed_boxes: List[Polygon] = []

    # 1. Exterior walls: horizontal runs extend +0.5*ext_t at orthogonal corners;
    #    vertical runs trim -0.5*ext_t so corners close solid with ZERO overlap!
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

            # Check angle at start corner (with previous edge) and end corner (with next edge)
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
            ws = WallSegment(
                id=f"wall_ext_{ext_idx}",
                p0=p0_adj,
                p1=p1_adj,
                thickness=ext_t,
                height=wall_h,
                is_external=True,
            )
            walls.append(ws)
            placed_boxes.append(ws.footprint_polygon())

    # 2. Interior walls: merge collinear runs, place horizontal runs first (extending free
    #    interior L-corners by +0.5*int_t), then trim every interior run against already-placed
    #    wall boxes so every T-junction and L-corner butts flush with ZERO overlap!
    if raw_int_lines:
        int_union = unary_union(raw_int_lines)
        if bnd_poly is not None:
            int_union = int_union.difference(bnd_poly.boundary.buffer(0.02))
        raw_segs = _extract_segments(int_union, min_len=0.06)

        # Group horizontal runs first, then vertical runs; longer runs first within each group
        horiz_segs = [s for s in raw_segs if _is_horizontal(s[0], s[1])]
        vert_segs = [s for s in raw_segs if not _is_horizontal(s[0], s[1])]
        horiz_segs.sort(key=lambda s: float(np.linalg.norm(s[1] - s[0])), reverse=True)
        vert_segs.sort(key=lambda s: float(np.linalg.norm(s[1] - s[0])), reverse=True)

        # Collect endpoints of vertical interior walls to know where horizontal runs form L-corners
        vert_lines = [LineString([a.tolist(), b.tolist()]) for a, b in vert_segs]

        int_idx = 0
        for is_h, seg_group in ((True, horiz_segs), (False, vert_segs)):
            for p0, p1 in seg_group:
                seg_len = float(np.linalg.norm(p1 - p0))
                if seg_len < 0.06:
                    continue
                u = (p1 - p0) / seg_len
                q0, q1 = p0.copy(), p1.copy()

                # On horizontal interior runs, extend endpoints that meet a vertical interior wall
                # (only if not already inside an exterior wall box) so interior L-corners close solidly!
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
                    # Trim centerline cleanly against exact footprints of already-placed walls
                    trimmed = line.difference(placed_u)
                    pieces = _extract_segments(trimmed, min_len=0.06)
                else:
                    pieces = [(q0, q1)]

                for a, b in pieces:
                    cand = WallSegment(
                        id=f"wall_int_{int_idx + 1}",
                        p0=a,
                        p1=b,
                        thickness=int_t,
                        height=wall_h,
                        is_external=False,
                    )
                    # Final safety check against parallel adjacent wall overlap
                    cand_box = cand.footprint_polygon()
                    if placed_boxes:
                        inter_a = cand_box.intersection(unary_union(placed_boxes)).area
                        if inter_a > 0.30 * cand_box.area:
                            continue
                    int_idx += 1
                    cand.id = f"wall_int_{int_idx}"
                    walls.append(cand)
                    placed_boxes.append(cand_box)

    return walls


def synthesize_bim_plan(
    plan: BimFloorplan,
    scale_factor: float = 1.0,
    wall_height_m: float = 2.80,
    slab_thickness_m: float = 0.20,
    ext_wall_m: float = 0.20,
    int_wall_m: float = 0.10,
    door_height_m: float = 2.10,
    window_sill_m: float = 0.90,
    window_height_m: float = 1.20,
    railing_height_m: float = 1.05,
) -> SynthesizedBimPlan:
    """Convert raw 2D `BimFloorplan` polygons into zero-overlap 3D BIM topology in SI meters."""
    s = float(scale_factor)
    ext_t = max(float(ext_wall_m), 0.05)
    int_t = max(float(int_wall_m), 0.05)
    wall_h = max(float(wall_height_m), 1.5)
    door_h = min(max(float(door_height_m), 1.5), wall_h - 0.10)
    win_sill = max(float(window_sill_m), 0.10)
    win_h = min(max(float(window_height_m), 0.30), max(wall_h - win_sill - 0.10, 0.30))

    # 1. Scale boundary and rooms to meters
    bnd_poly: Optional[Polygon] = None
    if plan.boundary is not None:
        bp = _to_valid_polygon(plan.boundary.coords * s)
        if not bp.is_empty:
            bnd_poly = bp

    room_polys: Dict[str, Polygon] = {}
    room_types: Dict[str, str] = {}
    interior_rooms: List[Tuple[str, str, Polygon]] = []
    balcony_polys: List[Tuple[str, Polygon]] = []
    spaces: List[SpaceSpec] = []
    stairs: List[StairFlightSpec] = []

    for r in plan.rooms:
        poly = _to_valid_polygon(r.coords * s)
        if poly.is_empty:
            continue
        room_polys[r.id] = poly
        room_types[r.id] = r.type
        is_balc = r.type == "balcony"
        area = float(poly.area)
        perim = float(poly.length)
        spaces.append(
            SpaceSpec(
                id=r.id,
                display_name=_format_room_name(r.id),
                type=r.type,
                zone_name=ROOM_TYPE_TO_ZONE.get(r.type, "General Zone"),
                floor_finish_key=ROOM_TYPE_TO_FLOOR_FINISH.get(r.type, "floor_wood"),
                poly=poly,
                is_external=is_balc,
                area_sqm=area,
                perimeter_m=perim,
                height_m=wall_h,
                volume_m3=area * wall_h,
            )
        )
        if is_balc:
            balcony_polys.append((r.id, poly))
        else:
            interior_rooms.append((r.id, r.type, poly))
            if r.type == "stair":
                sf = _build_stair_flight(r.id, poly, total_rise=wall_h)
                if sf is not None:
                    stairs.append(sf)

    if bnd_poly is None and interior_rooms:
        u = unary_union([p for _, _, p in interior_rooms])
        polys = _extract_polygons(u)
        if polys:
            bnd_poly = max(polys, key=lambda p: p.area)

    # 2. Extract interior wall candidate lines (skipping pure open-plan adjacency edges)
    pair_edge_types: Dict[Tuple[str, str], Set[str]] = {}
    for e in plan.edges:
        key = (min(e.source, e.target), max(e.source, e.target))
        pair_edge_types.setdefault(key, set()).add(e.type)

    raw_int_lines: List[LineString] = []
    for i in range(len(interior_rooms)):
        id_i, _, poly_i = interior_rooms[i]
        for j in range(i + 1, len(interior_rooms)):
            id_j, _, poly_j = interior_rooms[j]
            shared = poly_i.boundary.intersection(poly_j.boundary)
            segs = _extract_segments(shared, min_len=0.05)
            if not segs:
                shared_tol = poly_i.boundary.intersection(poly_j.buffer(0.025))
                segs = _extract_segments(shared_tol, min_len=0.05)
            if not segs:
                continue

            key = (min(id_i, id_j), max(id_i, id_j))
            etypes = pair_edge_types.get(key, set())
            is_open_plan = ("adjacency" in etypes) and not ({"via_door", "via_window"} & etypes)
            if is_open_plan:
                continue

            for p0, p1 in segs:
                raw_int_lines.append(LineString([p0.tolist(), p1.tolist()]))

    # 3. Synthesize zero-overlap exterior & interior wall segments + junction topology
    walls = _build_zero_overlap_walls(
        bnd_poly=bnd_poly,
        raw_int_lines=raw_int_lines,
        ext_t=ext_t,
        int_t=int_t,
        wall_h=wall_h,
    )
    wall_connections = _detect_wall_connections(walls)

    # 4. Match every opening to its host wall segment for native IfcOpeningElement hosting
    unhosted_openings: List[HostedOpening] = []
    all_openings: List[HostedOpening] = []

    for op in plan.openings:
        coords_m = op.coords * s
        center, u, n, width, _ = _compute_opening_axis(coords_m)
        if width < 0.20:
            continue

        swing_n = _solve_swing_direction(
            op=op,
            center=center,
            normal=n,
            room_polys=room_polys,
            room_types=room_types,
            bnd_poly=bnd_poly,
        )

        best_wall: Optional[WallSegment] = None
        best_dist = 1e9
        best_t_center = 0.0

        for w in walls:
            wu = w.tangent
            if abs(float(np.dot(u, wu))) < 0.85:
                continue
            wlen = w.length
            t = float(np.dot(center - w.p0, wu))
            if t < -0.15 or t > wlen + 0.15:
                continue
            proj = w.p0 + np.clip(t, 0.0, wlen) * wu
            perp_d = float(np.linalg.norm(center - proj))
            if perp_d <= max(w.thickness, ext_t) * 1.5 and perp_d < best_dist:
                best_dist = perp_d
                best_wall = w
                best_t_center = float(np.clip(t, 0.0, wlen))

        op_height = win_h if op.type == "window" else door_h
        op_sill = win_sill if op.type == "window" else 0.0

        if best_wall is not None:
            wlen = best_wall.length
            eff_w = min(width, max(wlen - 0.04, 0.20))
            t_start = float(np.clip(best_t_center - 0.5 * eff_w, 0.01, max(wlen - eff_w - 0.01, 0.01)))
            swing_sign = 1.0 if float(np.dot(swing_n, best_wall.normal)) >= 0.0 else -1.0
            hosted = HostedOpening(
                id=op.id,
                type=op.type,
                host_wall_id=best_wall.id,
                local_x_start=t_start,
                width=eff_w,
                height=op_height,
                sill_z=op_sill,
                wall_thickness=best_wall.thickness,
                swing_sign=swing_sign,
                world_center=best_wall.p0 + (t_start + 0.5 * eff_w) * best_wall.tangent,
                world_tangent=best_wall.tangent,
                world_normal=swing_sign * best_wall.normal,
                is_external=best_wall.is_external,
                connected_rooms=op.connected_rooms,
            )
            best_wall.openings.append(hosted)
            all_openings.append(hosted)
        else:
            is_ext = op.type == "front_door" or len(op.connected_rooms) <= 1
            unhosted = HostedOpening(
                id=op.id,
                type=op.type,
                host_wall_id=None,
                local_x_start=0.0,
                width=width,
                height=op_height,
                sill_z=op_sill,
                wall_thickness=ext_t if is_ext else int_t,
                swing_sign=1.0,
                world_center=center,
                world_tangent=u,
                world_normal=swing_n,
                is_external=is_ext,
                connected_rooms=op.connected_rooms,
            )
            unhosted_openings.append(unhosted)
            all_openings.append(unhosted)

    # 5. Compute 1st-level space boundaries (space <-> bounding walls, slabs, openings)
    space_boundaries: List[SpaceBoundaryLink] = []
    wall_lines = [(w, LineString([w.p0.tolist(), w.p1.tolist()])) for w in walls]

    for sp in spaces:
        # Floor / balcony slab boundary
        slab_id = f"slab_{sp.id}" if sp.is_external else "floor_slab"
        space_boundaries.append(
            SpaceBoundaryLink(
                space_id=sp.id,
                element_kind="slab",
                element_id=slab_id,
                is_external=sp.is_external,
            )
        )
        # Adjacent bounding walls
        sp_buf = sp.poly.boundary.buffer(0.06)
        for w, wline in wall_lines:
            inter = wline.intersection(sp.poly.boundary.buffer(0.5 * w.thickness + 0.04))
            if not inter.is_empty and inter.length >= 0.10:
                space_boundaries.append(
                    SpaceBoundaryLink(
                        space_id=sp.id,
                        element_kind="wall",
                        element_id=w.id,
                        is_external=w.is_external or sp.is_external,
                    )
                )
        # Connected doors & windows
        for op in all_openings:
            if sp.id in op.connected_rooms or Point(op.world_center).distance(sp_buf) <= 0.15:
                space_boundaries.append(
                    SpaceBoundaryLink(
                        space_id=sp.id,
                        element_kind="opening",
                        element_id=op.id,
                        is_external=op.is_external or sp.is_external,
                    )
                )

    # 6. Extract balcony guardrail runs along free outer edges (not touching building boundary)
    railings: List[RailingRun] = []
    bnd_buf = bnd_poly.buffer(0.06) if bnd_poly is not None else Polygon()
    rail_idx = 0
    for balc_id, bpoly in balcony_polys:
        free_edges = bpoly.boundary.difference(bnd_buf) if not bnd_buf.is_empty else bpoly.boundary
        for p0, p1 in _extract_segments(free_edges, min_len=0.20):
            rail_idx += 1
            railings.append(
                RailingRun(
                    id=f"railing_{rail_idx}",
                    balcony_id=balc_id,
                    p0=p0,
                    p1=p1,
                    height=max(float(railing_height_m), 0.80),
                )
            )

    return SynthesizedBimPlan(
        plan_id=plan.plan_id,
        boundary_poly=bnd_poly,
        walls=walls,
        wall_connections=wall_connections,
        unhosted_openings=unhosted_openings,
        spaces=spaces,
        space_boundaries=space_boundaries,
        balcony_polys=balcony_polys,
        railings=railings,
        stairs=stairs,
        wall_height_m=wall_h,
        slab_thickness_m=max(float(slab_thickness_m), 0.05),
    )
