"""Architectural CAD symbol drawing primitives for DXF modelspace."""

from __future__ import annotations

import math
from typing import List, Optional, Tuple

import ezdxf
import numpy as np
from ezdxf.layouts import Modelspace
from shapely.geometry import Polygon

from cad_export.geometry import OpeningFrame, RoomGeometry, StairGeometry

_SQM_TO_SQFT = 10.7639104167


def _pt2(v: np.ndarray) -> Tuple[float, float]:
    return (float(v[0]), float(v[1]))


def draw_closed_polygon(
    msp: Modelspace,
    poly: Polygon,
    layer: str,
    include_holes: bool = True,
) -> None:
    """Draw a Shapely Polygon (exterior ring + optional interior holes) as closed LWPOLYLINEs."""
    if poly.is_empty:
        return
    ext = [(float(x), float(y)) for x, y in poly.exterior.coords[:-1]]
    if len(ext) >= 3:
        msp.add_lwpolyline(ext, close=True, dxfattribs={"layer": layer})
    if include_holes:
        for interior in poly.interiors:
            ring = [(float(x), float(y)) for x, y in interior.coords[:-1]]
            if len(ring) >= 3:
                msp.add_lwpolyline(ring, close=True, dxfattribs={"layer": layer})


def draw_wall_hatch(
    msp: Modelspace,
    poly: Polygon,
    unit_scale: float,
    layer: str = "A-WALL-PATT",
    pattern: str = "ANSI31",
) -> None:
    """Fill a wall solid polygon with an architectural section hatch (handling holes cleanly)."""
    if poly.is_empty or poly.area <= 1e-6:
        return
    ext = [(float(x), float(y)) for x, y in poly.exterior.coords[:-1]]
    if len(ext) < 3:
        return
    hatch = msp.add_hatch(dxfattribs={"layer": layer})
    if pattern.upper() == "SOLID":
        hatch.set_solid_fill()
    else:
        hatch.set_pattern_fill(pattern, scale=max(0.08 * unit_scale, 1e-3))
    hatch.paths.add_polyline_path(
        ext, is_closed=True, flags=ezdxf.const.BOUNDARY_PATH_EXTERNAL
    )
    for interior in poly.interiors:
        ring = [(float(x), float(y)) for x, y in interior.coords[:-1]]
        if len(ring) >= 3:
            hatch.paths.add_polyline_path(
                ring, is_closed=True, flags=ezdxf.const.BOUNDARY_PATH_OUTERMOST
            )


def draw_door(msp: Modelspace, frame: OpeningFrame) -> None:
    """Draw an architectural door: wall jambs, door leaf panel, and 90-degree swing arc."""
    c = frame.center
    u = frame.tangent
    n = frame.normal
    w = frame.width
    d = frame.wall_depth
    half_w = 0.5 * w
    half_d = 0.5 * d
    jamb_t = min(0.04 * w, 0.04 * (w / max(w, 1e-6)) * d)  # subtle jamb thickness
    jamb_t = max(min(0.05 * w, 0.25 * d), 1e-4)

    # 1. Wall jamb end-caps on both sides of the opening
    p_left = c - half_w * u
    p_right = c + half_w * u
    for p_end in (p_left, p_right):
        msp.add_line(
            _pt2(p_end - half_d * n),
            _pt2(p_end + half_d * n),
            dxfattribs={"layer": "A-DOOR"},
        )

    # Extra frame accent for front_door (double-line threshold)
    if frame.type == "front_door":
        msp.add_line(
            _pt2(p_left - half_d * n),
            _pt2(p_right - half_d * n),
            dxfattribs={"layer": "A-DOOR"},
        )

    # 2. Door leaf panel hinged at interior edge of p_left, swinging toward +n
    hinge = p_left + half_d * n
    latch_closed = p_right + half_d * n
    leaf_len = max(w - 2.0 * jamb_t, 0.5 * w)
    leaf_tip = hinge + leaf_len * n

    # Draw thin rectangular door leaf (thickness = 0.045 * leaf_len)
    leaf_thick = max(0.045 * leaf_len, 0.15 * d)
    leaf_pts = [
        _pt2(hinge),
        _pt2(hinge + leaf_thick * u),
        _pt2(leaf_tip + leaf_thick * u),
        _pt2(leaf_tip),
    ]
    msp.add_lwpolyline(leaf_pts, close=True, dxfattribs={"layer": "A-DOOR"})

    # 3. 90-degree swing ARC from closed latch edge to open leaf tip (always CCW in DXF)
    ang_u = math.degrees(math.atan2(float(u[1]), float(u[0]))) % 360.0
    ang_n = math.degrees(math.atan2(float(n[1]), float(n[0]))) % 360.0
    cross = float(u[0] * n[1] - u[1] * n[0])
    if cross >= 0.0:
        start_angle, end_angle = ang_u, ang_n
    else:
        start_angle, end_angle = ang_n, ang_u

    msp.add_arc(
        center=_pt2(hinge),
        radius=float(leaf_len),
        start_angle=start_angle,
        end_angle=end_angle,
        dxfattribs={"layer": "A-DOOR-SWING"},
    )
    # Silence unused variable warning if latch_closed isn't drawn separately
    _ = latch_closed


def draw_window(msp: Modelspace, frame: OpeningFrame) -> None:
    """Draw an architectural window: outer sill lines, jamb caps, and twin glazing lines."""
    c = frame.center
    u = frame.tangent
    n = frame.normal
    half_w = 0.5 * frame.width
    half_d = 0.5 * frame.wall_depth
    glass_off = 0.18 * frame.wall_depth

    p_l = c - half_w * u
    p_r = c + half_w * u

    # Outer sill / wall-face frame box
    sill_pts = [
        _pt2(p_l - half_d * n),
        _pt2(p_r - half_d * n),
        _pt2(p_r + half_d * n),
        _pt2(p_l + half_d * n),
    ]
    msp.add_lwpolyline(sill_pts, close=True, dxfattribs={"layer": "A-GLAZ"})

    # Twin glazing pane lines centered inside the wall cavity
    for sign in (-1.0, 1.0):
        msp.add_line(
            _pt2(p_l + sign * glass_off * n),
            _pt2(p_r + sign * glass_off * n),
            dxfattribs={"layer": "A-GLAZ"},
        )


def draw_balcony(msp: Modelspace, rg: RoomGeometry, unit_scale: float) -> None:
    """Draw balcony slab outline and recessed parapet/railing line on A-BALC."""
    draw_closed_polygon(msp, rg.poly, layer="A-BALC")
    rail_offset = 0.08 * unit_scale
    inner = rg.poly.buffer(-rail_offset, join_style="mitre", mitre_limit=2.0)
    if isinstance(inner, Polygon) and not inner.is_empty and inner.area > 0.25 * rg.poly.area:
        draw_closed_polygon(msp, inner, layer="A-BALC", include_holes=False)


def draw_stair(msp: Modelspace, stair: StairGeometry, unit_scale: float) -> None:
    """Draw architectural stair treads, run centerline, directional arrow, and UP tag."""
    for p0, p1 in stair.treads:
        msp.add_line(_pt2(p0), _pt2(p1), dxfattribs={"layer": "A-STAIR"})

    msp.add_line(_pt2(stair.arrow_start), _pt2(stair.arrow_end), dxfattribs={"layer": "A-STAIR"})
    msp.add_line(_pt2(stair.arrow_head_left), _pt2(stair.arrow_end), dxfattribs={"layer": "A-STAIR"})
    msp.add_line(_pt2(stair.arrow_head_right), _pt2(stair.arrow_end), dxfattribs={"layer": "A-STAIR"})

    up_pos = stair.arrow_start + 0.15 * (stair.arrow_end - stair.arrow_start)
    txt = msp.add_mtext("UP", dxfattribs={"layer": "A-STAIR", "char_height": 0.16 * unit_scale})
    txt.set_location(_pt2(up_pos), attachment_point=ezdxf.const.MTEXT_MIDDLE_CENTER)


def _format_room_name(room_id: str) -> str:
    """Convert 'bedroom_0' -> 'BEDROOM 1', 'living_0' -> 'LIVING', etc."""
    parts = room_id.rsplit("_", 1)
    if len(parts) == 2 and parts[1].isdigit():
        base = parts[0].replace("_", " ").upper()
        idx = int(parts[1]) + 1
        return f"{base} {idx}"
    return room_id.replace("_", " ").upper()


def draw_room_label(
    msp: Modelspace,
    rg: RoomGeometry,
    units: str,
    unit_scale: float,
) -> None:
    """Draw a centered room name + area MTEXT inside the room's representative point."""
    label_name = _format_room_name(rg.id)
    if units == "ft":
        area_str = f"{rg.area_sqm * _SQM_TO_SQFT:.1f} ft²"
    else:
        area_str = f"{rg.area_sqm:.1f} m²"

    # Scale text cleanly to room width so tiny closets/baths/balconies never overflow
    char_h = float(np.clip(rg.min_dim * 0.11, 0.07 * unit_scale, 0.24 * unit_scale))
    mtext = msp.add_mtext(
        f"{label_name}\\P{area_str}",
        dxfattribs={
            "layer": "A-AREA-IDEN",
            "char_height": char_h,
        },
    )
    mtext.set_location(rg.label_point, attachment_point=ezdxf.const.MTEXT_MIDDLE_CENTER)


def draw_exterior_dimensions(
    msp: Modelspace,
    bnd_poly: Optional[Polygon],
    all_polys: List[Polygon],
    unit_scale: float,
    dimstyle: str = "ARCH_DIM",
) -> None:
    """Add clean overall exterior width/height and stepped-facade CAD dimensions."""
    if not all_polys and bnd_poly is None:
        return
    ref_polys = [bnd_poly] if bnd_poly is not None else all_polys
    minx = min(p.bounds[0] for p in ref_polys)
    miny = min(p.bounds[1] for p in ref_polys)
    maxx = max(p.bounds[2] for p in ref_polys)
    maxy = max(p.bounds[3] for p in ref_polys)

    # Expand offset past any protruding balconies
    if all_polys:
        all_minx = min(p.bounds[0] for p in all_polys)
        all_miny = min(p.bounds[1] for p in all_polys)
        all_maxx = max(p.bounds[2] for p in all_polys)
        all_maxy = max(p.bounds[3] for p in all_polys)
    else:
        all_minx, all_miny, all_maxx, all_maxy = minx, miny, maxx, maxy

    off = 0.85 * unit_scale

    # Bottom overall width
    d_bot = msp.add_linear_dim(
        base=(0.5 * (minx + maxx), all_miny - off),
        p1=(minx, miny),
        p2=(maxx, miny),
        angle=0.0,
        dimstyle=dimstyle,
        dxfattribs={"layer": "A-DIMS"},
    )
    d_bot.render()

    # Right overall depth
    d_right = msp.add_linear_dim(
        base=(all_maxx + off, 0.5 * (miny + maxy)),
        p1=(maxx, miny),
        p2=(maxx, maxy),
        angle=90.0,
        dimstyle=dimstyle,
        dxfattribs={"layer": "A-DIMS"},
    )
    d_right.render()

    # Add top/left segmented boundary dimensions when boundary is stepped (> 4 corners)
    if bnd_poly is not None:
        coords = np.asarray(bnd_poly.exterior.coords[:-1], dtype=np.float64)
        if len(coords) > 4:
            top_segs: List[Tuple[float, float]] = []
            left_segs: List[Tuple[float, float]] = []
            n = len(coords)
            for i in range(n):
                p0 = coords[i]
                p1 = coords[(i + 1) % n]
                dx = abs(p1[0] - p0[0])
                dy = abs(p1[1] - p0[1])
                if dy < 1e-4 * unit_scale and dx > 0.5 * unit_scale:
                    if abs(p0[1] - maxy) < 1e-3 * unit_scale:
                        top_segs.append((min(p0[0], p1[0]), max(p0[0], p1[0])))
                elif dx < 1e-4 * unit_scale and dy > 0.5 * unit_scale:
                    if abs(p0[0] - minx) < 1e-3 * unit_scale:
                        left_segs.append((min(p0[1], p1[1]), max(p0[1], p1[1])))

            for x0, x1 in top_segs:
                if abs((x1 - x0) - (maxx - minx)) > 0.2 * unit_scale:
                    dt = msp.add_linear_dim(
                        base=(0.5 * (x0 + x1), all_maxy + off),
                        p1=(x0, maxy),
                        p2=(x1, maxy),
                        angle=0.0,
                        dimstyle=dimstyle,
                        dxfattribs={"layer": "A-DIMS"},
                    )
                    dt.render()
            for y0, y1 in left_segs:
                if abs((y1 - y0) - (maxy - miny)) > 0.2 * unit_scale:
                    dl = msp.add_linear_dim(
                        base=(all_minx - off, 0.5 * (y0 + y1)),
                        p1=(minx, y0),
                        p2=(minx, y1),
                        angle=90.0,
                        dimstyle=dimstyle,
                        dxfattribs={"layer": "A-DIMS"},
                    )
                    dl.render()


def draw_title_block(
    msp: Modelspace,
    plan_id: str,
    interior_area_sqm: float,
    balcony_area_sqm: float,
    units: str,
    unit_scale: float,
    all_polys: List[Polygon],
) -> None:
    """Place a concise CAD title & area summary beneath the plan on A-ANNO-TITL."""
    if not all_polys:
        return
    minx = min(p.bounds[0] for p in all_polys)
    miny = min(p.bounds[1] for p in all_polys)

    if units == "ft":
        area_line = (
            f"Interior Area: {interior_area_sqm * _SQM_TO_SQFT:.1f} ft²  |  "
            f"Balcony Area: {balcony_area_sqm * _SQM_TO_SQFT:.1f} ft²  |  Units: ft"
        )
    else:
        area_line = (
            f"Interior Area: {interior_area_sqm:.1f} m²  |  "
            f"Balcony Area: {balcony_area_sqm:.1f} m²  |  Units: {units}"
        )

    title_y = miny - 1.65 * unit_scale
    mtext = msp.add_mtext(
        f"PLAN: {plan_id}\\P{area_line}",
        dxfattribs={
            "layer": "A-ANNO-TITL",
            "char_height": 0.24 * unit_scale,
        },
    )
    mtext.set_location((minx, title_y), attachment_point=ezdxf.const.MTEXT_TOP_LEFT)
