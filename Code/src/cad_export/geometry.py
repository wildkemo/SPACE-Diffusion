"""Architectural CAD geometry synthesis: double-line walls, cutouts, door swings, and stairs.

Transforms raw room/boundary/opening polygons into clean architectural solids
and symbol frames suitable for CAD drafting in AutoCAD, LibreCAD, QCAD, and Rhino.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
from shapely.geometry import LineString, MultiLineString, MultiPolygon, Point, Polygon
from shapely.ops import linemerge, unary_union
from shapely.validation import make_valid

from cad_export.loader import CadFloorplan, CadPolygon

# Unit conversion multipliers relative to meters (1.0 m)
UNIT_SCALE_FROM_METERS: Dict[str, float] = {
    "m": 1.0,
    "cm": 100.0,
    "mm": 1000.0,
    "ft": 3.280839895,
}

# DXF $INSUNITS header codes (AutoCAD specification)
DXF_INSUNITS: Dict[str, int] = {
    "m": 6,
    "cm": 5,
    "mm": 4,
    "ft": 2,
}

# Privacy / swing-inward priority: doors swing into the higher-priority room
_SWING_PRIORITY: Dict[str, int] = {
    "storage": 5,
    "bathroom": 4,
    "bedroom": 3,
    "kitchen": 2,
    "stair": 2,
    "living": 1,
    "balcony": 0,
}


@dataclass
class OpeningFrame:
    """Wall-aligned geometric frame for drawing a CAD door or window symbol."""

    id: str
    type: str  # "door" | "front_door" | "window"
    center: np.ndarray  # [2]
    tangent: np.ndarray  # unit vector u along opening width
    normal: np.ndarray  # unit vector n pointing in door swing direction
    width: float  # clear opening width along tangent
    wall_depth: float  # matching wall thickness along normal
    connected_rooms: Tuple[str, ...] = ()


@dataclass
class StairGeometry:
    """Generated CAD stair treads and directional UP arrow inside a stair room."""

    room_id: str
    treads: List[Tuple[np.ndarray, np.ndarray]]
    arrow_start: np.ndarray
    arrow_end: np.ndarray
    arrow_head_left: np.ndarray
    arrow_head_right: np.ndarray


@dataclass
class RoomGeometry:
    """Scaled room polygon with computed net area and safe interior label anchor."""

    id: str
    type: str
    poly: Polygon
    area_sqm: float  # always in m² for reference; converted for ft² display when needed
    label_point: Tuple[float, float]
    min_dim: float  # shorter bounding dimension in drawing units


@dataclass
class SynthesizedCadPlan:
    """Complete architectural geometry ready to be written to DXF entities."""

    plan_id: str
    units: str
    scale: float
    boundary_poly: Optional[Polygon]
    ext_wall_polys: List[Polygon]
    int_wall_polys: List[Polygon]
    open_plan_dividers: List[Tuple[np.ndarray, np.ndarray]]
    rooms: List[RoomGeometry]
    balconies: List[RoomGeometry]
    openings: List[OpeningFrame]
    stairs: List[StairGeometry]
    interior_area_sqm: float
    balcony_area_sqm: float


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


def _extract_segments(geom, min_len: float = 1e-4) -> List[Tuple[np.ndarray, np.ndarray]]:
    if geom is None or geom.is_empty:
        return []
    lines: List[LineString] = []

    def _collect(g) -> None:
        if isinstance(g, LineString):
            if g.length > min_len:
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
        coords = np.asarray(ls.coords, dtype=np.float64)
        for i in range(len(coords) - 1):
            p0, p1 = coords[i], coords[i + 1]
            if float(np.linalg.norm(p1 - p0)) > min_len:
                segs.append((p0, p1))
    return segs


def _compute_opening_axis(coords: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    """Return (center, tangent_u, normal_n, width, thickness) from an opening polygon."""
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
            # Canonicalize tangent sign (pointing +X, or +Y if vertical)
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
    op: CadPolygon,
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
        # Prefer connected rooms first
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

    # Front door: always swing inward into the entry room / building interior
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

    # Interior / balcony doors: swing into private/smaller room (never into balcony or outside)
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
        # Tie-break: swing into the smaller room
        a_plus = room_polys[r_plus].area
        a_minus = room_polys[r_minus].area
        return normal if a_plus <= a_minus else -normal

    return normal


def _build_stair_geometry(room_id: str, poly: Polygon, unit_scale: float) -> Optional[StairGeometry]:
    """Generate architectural stair tread lines and a directional UP arrow inside a stair polygon."""
    if poly.is_empty or poly.area <= 1e-6:
        return None
    minx, miny, maxx, maxy = poly.bounds
    span_x = maxx - minx
    span_y = maxy - miny
    tread_step = 0.28 * unit_scale
    inset_poly = poly.buffer(-0.02 * unit_scale)
    clip_target = inset_poly if (not inset_poly.is_empty and inset_poly.area > 0.2 * poly.area) else poly

    treads: List[Tuple[np.ndarray, np.ndarray]] = []
    if span_x >= span_y:
        # Run along X, treads are vertical lines
        n_steps = max(3, int(round(span_x / max(tread_step, 1e-4))))
        xs = np.linspace(minx + span_x / (n_steps + 1), maxx - span_x / (n_steps + 1), n_steps)
        for x in xs:
            line = LineString([(float(x), miny - unit_scale), (float(x), maxy + unit_scale)])
            clipped = line.intersection(clip_target)
            treads.extend(_extract_segments(clipped, min_len=0.05 * unit_scale))
        cy = 0.5 * (miny + maxy)
        margin = 0.15 * span_x
        a_start = np.array([minx + margin, cy], dtype=np.float64)
        a_end = np.array([maxx - margin, cy], dtype=np.float64)
    else:
        # Run along Y, treads are horizontal lines
        n_steps = max(3, int(round(span_y / max(tread_step, 1e-4))))
        ys = np.linspace(miny + span_y / (n_steps + 1), maxy - span_y / (n_steps + 1), n_steps)
        for y in ys:
            line = LineString([(minx - unit_scale, float(y)), (maxx + unit_scale, float(y))])
            clipped = line.intersection(clip_target)
            treads.extend(_extract_segments(clipped, min_len=0.05 * unit_scale))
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
    head_len = min(0.22 * unit_scale, 0.25 * run_len)
    head_w = 0.14 * unit_scale
    hl = a_end - head_len * u + head_w * perp
    hr = a_end - head_len * u - head_w * perp

    return StairGeometry(
        room_id=room_id,
        treads=treads,
        arrow_start=a_start,
        arrow_end=a_end,
        arrow_head_left=hl,
        arrow_head_right=hr,
    )


def synthesize_cad_geometry(
    plan: CadFloorplan,
    units: str = "m",
    ext_wall_m: float = 0.20,
    int_wall_m: float = 0.10,
    scale_factor: float = 1.0,
) -> SynthesizedCadPlan:
    """Convert raw `CadFloorplan` polygons into architectural CAD geometry.

    Args:
        plan: Loaded `CadFloorplan` (typically in meters from `infer.py`).
        units: Target CAD units (`"m"`, `"cm"`, `"mm"`, or `"ft"`).
        ext_wall_m: Exterior wall thickness in meters (default 0.20 m = 200 mm).
        int_wall_m: Interior partition wall thickness in meters (default 0.10 m = 100 mm).
        scale_factor: Optional pre-scale multiplier to convert input coords to meters
            (1.0 for meter-scale specs; e.g. 0.05 for pixel-scale ResPlan plans).
    """
    if units not in UNIT_SCALE_FROM_METERS:
        raise ValueError(f"Unsupported CAD units {units!r}; expected one of {list(UNIT_SCALE_FROM_METERS)}")

    unit_scale = UNIT_SCALE_FROM_METERS[units]
    coord_scale = float(scale_factor) * unit_scale
    ext_t = max(float(ext_wall_m), 0.02) * unit_scale
    int_t = max(float(int_wall_m), 0.02) * unit_scale

    # 1. Scale boundary and room polygons
    bnd_poly: Optional[Polygon] = None
    if plan.boundary is not None:
        bp = _to_valid_polygon(plan.boundary.coords * coord_scale)
        if not bp.is_empty:
            bnd_poly = bp

    room_polys: Dict[str, Polygon] = {}
    room_types: Dict[str, str] = {}
    interior_geoms: List[RoomGeometry] = []
    balcony_geoms: List[RoomGeometry] = []
    stairs: List[StairGeometry] = []

    area_to_sqm = 1.0 / (unit_scale * unit_scale)

    for r in plan.rooms:
        poly = _to_valid_polygon(r.coords * coord_scale)
        if poly.is_empty:
            continue
        room_polys[r.id] = poly
        room_types[r.id] = r.type

        rep = poly.representative_point()
        minx, miny, maxx, maxy = poly.bounds
        min_dim = min(maxx - minx, maxy - miny)
        area_sqm = float(poly.area) * area_to_sqm

        rg = RoomGeometry(
            id=r.id,
            type=r.type,
            poly=poly,
            area_sqm=area_sqm,
            label_point=(float(rep.x), float(rep.y)),
            min_dim=float(min_dim),
        )
        if r.type == "balcony":
            balcony_geoms.append(rg)
        else:
            interior_geoms.append(rg)
            if r.type == "stair":
                sg = _build_stair_geometry(r.id, poly, unit_scale=unit_scale)
                if sg is not None:
                    stairs.append(sg)

    # Fallback boundary from interior room union if unconstrained plan had no boundary
    if bnd_poly is None and interior_geoms:
        u = unary_union([rg.poly for rg in interior_geoms])
        polys = _extract_polygons(u)
        if polys:
            bnd_poly = max(polys, key=lambda p: p.area)

    # 2. Build edge lookup to detect pure open-plan `adjacency` connections
    pair_edge_types: Dict[Tuple[str, str], Set[str]] = {}
    for e in plan.edges:
        key = (min(e.source, e.target), max(e.source, e.target))
        pair_edge_types.setdefault(key, set()).add(e.type)

    # 3. Synthesize uncut exterior and interior wall solids
    ext_wall_solid = Polygon()
    if bnd_poly is not None:
        # Symmetric ±0.5*ext_t around boundary centerline so grounded openings sit flush with both faces
        outer = bnd_poly.buffer(0.5 * ext_t, join_style="mitre", mitre_limit=2.0)
        inner = bnd_poly.buffer(-0.5 * ext_t, join_style="mitre", mitre_limit=2.0)
        ext_wall_solid = outer.difference(inner) if not inner.is_empty else outer

    int_wall_pieces: List[Polygon] = []
    open_plan_dividers: List[Tuple[np.ndarray, np.ndarray]] = []
    tol_touch = 0.025 * unit_scale

    for i in range(len(interior_geoms)):
        for j in range(i + 1, len(interior_geoms)):
            ri, rj = interior_geoms[i], interior_geoms[j]
            shared = ri.poly.boundary.intersection(rj.poly.boundary)
            segs = _extract_segments(shared, min_len=0.05 * unit_scale)
            if not segs:
                shared_tol = ri.poly.boundary.intersection(rj.poly.buffer(tol_touch))
                segs = _extract_segments(shared_tol, min_len=0.05 * unit_scale)
            if not segs:
                continue

            key = (min(ri.id, rj.id), max(ri.id, rj.id))
            etypes = pair_edge_types.get(key, set())
            is_open_passage = ("adjacency" in etypes) and not ({"via_door", "via_window"} & etypes)

            if is_open_passage:
                open_plan_dividers.extend(segs)
            else:
                for p0, p1 in segs:
                    ls = LineString([p0.tolist(), p1.tolist()])
                    w = ls.buffer(0.5 * int_t, cap_style="square", join_style="mitre", mitre_limit=2.0)
                    if not w.is_empty:
                        int_wall_pieces.append(w)

    int_wall_solid = unary_union(int_wall_pieces) if int_wall_pieces else Polygon()
    if not int_wall_solid.is_empty and not ext_wall_solid.is_empty:
        int_wall_solid = int_wall_solid.difference(ext_wall_solid)

    # 4. Build opening frames + wall cutout boxes
    opening_frames: List[OpeningFrame] = []
    cutout_boxes: List[Polygon] = []
    probe_dist = max(ext_t * 1.4, 0.30 * unit_scale)

    for op in plan.openings:
        scaled_coords = op.coords * coord_scale
        center, u, n, width, raw_thick = _compute_opening_axis(scaled_coords)
        if width < 0.15 * unit_scale:
            continue

        # Determine whether opening sits on exterior boundary wall or interior partition wall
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
            room_polys=room_polys,
            room_types=room_types,
            bnd_poly=bnd_poly,
            probe_dist=probe_dist,
        )

        # Cutout box extends cleanly through the entire wall solid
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
                connected_rooms=op.connected_rooms,
            )
        )

    # 5. Subtract all opening cutouts from wall solids
    if cutout_boxes:
        cut_union = unary_union(cutout_boxes)
        if not ext_wall_solid.is_empty:
            ext_wall_solid = ext_wall_solid.difference(cut_union)
        if not int_wall_solid.is_empty:
            int_wall_solid = int_wall_solid.difference(cut_union)

    ext_wall_polys = _extract_polygons(ext_wall_solid)
    int_wall_polys = _extract_polygons(int_wall_solid)

    # Trim open-plan dividers away from solid walls
    wall_union = (
        unary_union(ext_wall_polys + int_wall_polys)
        if (ext_wall_polys or int_wall_polys)
        else Polygon()
    )
    trimmed_dividers: List[Tuple[np.ndarray, np.ndarray]] = []
    for p0, p1 in open_plan_dividers:
        ls = LineString([p0.tolist(), p1.tolist()])
        if not wall_union.is_empty:
            ls = ls.difference(wall_union)
        trimmed_dividers.extend(_extract_segments(ls, min_len=0.05 * unit_scale))

    interior_area_sqm = sum(rg.area_sqm for rg in interior_geoms)
    balcony_area_sqm = sum(rg.area_sqm for rg in balcony_geoms)

    return SynthesizedCadPlan(
        plan_id=plan.plan_id,
        units=units,
        scale=unit_scale,
        boundary_poly=bnd_poly,
        ext_wall_polys=ext_wall_polys,
        int_wall_polys=int_wall_polys,
        open_plan_dividers=trimmed_dividers,
        rooms=interior_geoms,
        balconies=balcony_geoms,
        openings=opening_frames,
        stairs=stairs,
        interior_area_sqm=interior_area_sqm,
        balcony_area_sqm=balcony_area_sqm,
    )
