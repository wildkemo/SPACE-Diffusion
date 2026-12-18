"""Pure-Python architectural SVG renderer for assembled furnished floorplans and single-room diagrams.

Zero external rendering dependencies (standard library XML formatting only).
"""

from __future__ import annotations

import math
from html import escape
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from room_rep.resolver import ResolvedPlacement
from room_rep.svg_symbols import render_furniture_symbol_svg
from room_rep.validator import RoomValidationResult

ROOM_FLOOR_FILLS: Dict[str, str] = {
    "living": "#f5f1ea",
    "bedroom": "#eef4f0",
    "bathroom": "#edf3f7",
    "kitchen": "#f2f1ec",
    "balcony": "#eceef0",
    "storage": "#f3eee8",
    "stair": "#efedf4",
    "corridor": "#f4f2ee",
    "foyer": "#f6f0e6",
}

WALL_KIND_COLORS: Dict[str, str] = {
    "exterior_wall": "#22262b",
    "interior_wall": "#474f57",
    "wet_wall": "#1d6fa5",
    "open_passage": "#2e8b57",
    "party_wall": "#8b3a3a",
    "balcony_railing": "#778899",
}


def _solid_dict_to_svg_path(
    solid: Dict[str, Any],
    map_pt,
) -> str:
    """Convert `{"exterior": [...], "holes": [[...], ...]}` into an SVG path string."""
    ext = solid.get("exterior") or []
    if len(ext) < 3:
        return ""

    def _ring_cmd(ring: Sequence[Sequence[float]]) -> str:
        pts = [map_pt(float(p[0]), float(p[1])) for p in ring]
        segs = [f"M {pts[0][0]:.2f} {pts[0][1]:.2f}"]
        segs.extend(f"L {x:.2f} {y:.2f}" for x, y in pts[1:])
        segs.append("Z")
        return " ".join(segs)

    cmds = [_ring_cmd(ext)]
    for hole in solid.get("holes") or ():
        if len(hole) >= 3:
            cmds.append(_ring_cmd(hole))
    return " ".join(cmds)


def _render_door_arc_svg(
    op: Dict[str, Any],
    map_pt,
    px_per_m: float,
) -> str:
    """Draw architectural door leaf + 90-degree quarter-circle swing arc."""
    c = np.asarray(op["center"], dtype=np.float64)
    u = np.asarray(op["tangent"], dtype=np.float64)
    n = np.asarray(op["normal"], dtype=np.float64)
    w = float(op["width_m"])
    is_front = op.get("type") == "front_door"

    hinge_w = c - 0.5 * w * u
    latch_closed_w = c + 0.5 * w * u
    leaf_open_w = hinge_w + w * n

    hx, hy = map_pt(hinge_w[0], hinge_w[1])
    lx, ly = map_pt(latch_closed_w[0], latch_closed_w[1])
    ox, oy = map_pt(leaf_open_w[0], leaf_open_w[1])
    r_px = w * px_per_m

    # Determine SVG arc sweep flag from 2D cross product of (hinge->latch) x (hinge->open) in screen coords
    v1x, v1y = lx - hx, ly - hy
    v2x, v2y = ox - hx, oy - hy
    cross = v1x * v2y - v1y * v2x
    sweep_flag = 1 if cross >= 0.0 else 0

    stroke = "#7a3b18" if is_front else "#4c5661"
    leaf_w = "2.2" if is_front else "1.6"
    parts = [
        f'    <line x1="{hx:.2f}" y1="{hy:.2f}" x2="{ox:.2f}" y2="{oy:.2f}" '
        f'stroke="{stroke}" stroke-width="{leaf_w}" stroke-linecap="round"/>',
        f'    <path d="M {lx:.2f} {ly:.2f} A {r_px:.2f} {r_px:.2f} 0 0 {sweep_flag} {ox:.2f} {oy:.2f}" '
        f'fill="none" stroke="{stroke}" stroke-width="0.9" stroke-dasharray="3,2.5" opacity="0.8"/>',
    ]
    return "\n".join(parts)


def _render_window_svg(op: Dict[str, Any], map_pt) -> str:
    """Draw architectural double-line window frame + center glazing mullion."""
    c = np.asarray(op["center"], dtype=np.float64)
    u = np.asarray(op["tangent"], dtype=np.float64)
    n = np.asarray(op["normal"], dtype=np.float64)
    w = float(op["width_m"])
    wd = float(op.get("wall_depth_m", 0.20))

    hw = 0.5 * w
    hd = 0.5 * wd
    p_a = c - hw * u
    p_b = c + hw * u

    corners = [
        map_pt(*(p_a - hd * n)),
        map_pt(*(p_b - hd * n)),
        map_pt(*(p_b + hd * n)),
        map_pt(*(p_a + hd * n)),
    ]
    pts_str = " ".join(f"{x:.2f},{y:.2f}" for x, y in corners)
    g0 = map_pt(*(p_a))
    g1 = map_pt(*(p_b))
    g0a = map_pt(*(p_a + 0.18 * hd * n))
    g1a = map_pt(*(p_b + 0.18 * hd * n))
    g0b = map_pt(*(p_a - 0.18 * hd * n))
    g1b = map_pt(*(p_b - 0.18 * hd * n))

    return "\n".join(
        [
            f'    <polygon points="{pts_str}" fill="#e6f4fb" stroke="#2f5d7c" stroke-width="1.1"/>',
            f'    <line x1="{g0a[0]:.2f}" y1="{g0a[1]:.2f}" x2="{g1a[0]:.2f}" y2="{g1a[1]:.2f}" stroke="#2f5d7c" stroke-width="0.9"/>',
            f'    <line x1="{g0b[0]:.2f}" y1="{g0b[1]:.2f}" x2="{g1b[0]:.2f}" y2="{g1b[1]:.2f}" stroke="#2f5d7c" stroke-width="0.9"/>',
            f'    <line x1="{g0[0]:.2f}" y1="{g0[1]:.2f}" x2="{g1[0]:.2f}" y2="{g1[1]:.2f}" stroke="#7cb6d9" stroke-width="0.7"/>',
        ]
    )


def render_furnished_floorplan_svg(
    manifest: Dict[str, Any],
    placements_by_room: Dict[str, List[ResolvedPlacement]],
    validation_by_room: Optional[Dict[str, RoomValidationResult]] = None,
    style: str = "architectural",
    px_per_m: float = 60.0,
    show_labels: bool = True,
    debug_overlays: bool = False,
) -> str:
    """Render the complete assembled furnished floorplan into a crisp standalone vector SVG."""
    all_pts: List[Tuple[float, float]] = []
    for p in manifest.get("boundary_polygon") or ():
        all_pts.append((float(p[0]), float(p[1])))
    for rm in manifest.get("rooms") or ():
        for p in rm.get("centerline_polygon") or ():
            all_pts.append((float(p[0]), float(p[1])))
    for solid in (manifest.get("ext_wall_polygons") or []) + (manifest.get("int_wall_polygons") or []):
        for p in solid.get("exterior") or ():
            all_pts.append((float(p[0]), float(p[1])))

    if not all_pts:
        return '<svg xmlns="http://www.w3.org/2000/svg" width="400" height="400"/>'

    xs = [p[0] for p in all_pts]
    ys = [p[1] for p in all_pts]
    xmin, xmax = min(xs), max(xs)
    ymin, ymax = min(ys), max(ys)

    margin_x = 48.0
    header_h = 48.0
    footer_h = 52.0
    plan_w_px = max((xmax - xmin) * px_per_m, 120.0)
    plan_h_px = max((ymax - ymin) * px_per_m, 120.0)

    canvas_w = plan_w_px + 2.0 * margin_x
    canvas_h = plan_h_px + header_h + footer_h

    def _map_pt(x: float, y: float) -> Tuple[float, float]:
        sx = margin_x + (x - xmin) * px_per_m
        sy = header_h + (ymax - y) * px_per_m
        return sx, sy

    plan_id = str(manifest.get("plan_id") or "floorplan")
    net_area = float(manifest.get("total_net_area_sqm") or 0.0)
    balc_area = float(manifest.get("total_balcony_area_sqm") or 0.0)
    total_placed = sum(len(v) for v in placements_by_room.values())

    lines: List[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {canvas_w:.1f} {canvas_h:.1f}" '
        f'width="{canvas_w:.1f}" height="{canvas_h:.1f}">',
        f"  <title>{escape(plan_id)} — Furnished Floorplan ({style})</title>",
        '  <g id="layer-backdrop">',
        f'    <rect x="0" y="0" width="{canvas_w:.1f}" height="{canvas_h:.1f}" fill="#ffffff"/>',
        "  </g>",
    ]

    # 1. Room floor fills
    lines.append('  <g id="layer-room-floors">')
    for rm in manifest.get("rooms") or ():
        poly_coords = rm.get("centerline_polygon") or rm.get("clear_polygon") or []
        if len(poly_coords) < 3:
            continue
        pts_str = " ".join(f"{_map_pt(float(p[0]), float(p[1]))[0]:.2f},{_map_pt(float(p[0]), float(p[1]))[1]:.2f}" for p in poly_coords)
        fill = ROOM_FLOOR_FILLS.get(str(rm.get("room_type")), "#f3f3f3")
        lines.append(
            f'    <polygon id="floor-{escape(str(rm["room_id"]))}" '
            f'data-room-type="{escape(str(rm.get("room_type", "")))}" '
            f'points="{pts_str}" fill="{fill}" stroke="#d5d1c8" stroke-width="0.6"/>'
        )
    lines.append("  </g>")

    # Flatten placements and sort by vertical layer
    all_placements: List[ResolvedPlacement] = []
    for rid_list in placements_by_room.values():
        all_placements.extend(rid_list)

    def _emit_placement_group(layer_id: str, subset: List[ResolvedPlacement]) -> None:
        lines.append(f'  <g id="{layer_id}">')
        for p in subset:
            sx, sy = _map_pt(p.world_center[0], p.world_center[1])
            w_px = p.item.width_m * px_per_m
            d_px = p.item.depth_m * px_per_m
            lbl = p.label or p.instance_id
            inner = render_furniture_symbol_svg(
                symbol=p.item.svg_symbol,
                w=w_px,
                d=d_px,
                label=lbl,
                style=style,
                layer=p.placement_layer,
                color_override=p.item.color,
            )
            lines.append(
                f'    <g id="item-{escape(p.room_id)}-{escape(p.instance_id)}" '
                f'data-catalogue-id="{escape(p.catalogue_id)}" '
                f'data-category="{escape(p.item.category)}" '
                f'transform="translate({sx:.2f},{sy:.2f}) rotate({p.rotation_deg:.2f})">'
            )
            for sym_line in inner.splitlines():
                lines.append(f"      {sym_line}")
            lines.append("    </g>")
        lines.append("  </g>")

    # 2. Rugs (below floor furniture)
    _emit_placement_group("layer-rugs", [p for p in all_placements if p.placement_layer == "rug"])

    # 3. Stairs & open-plan dividers & balcony railings
    lines.append('  <g id="layer-stairs-dividers">')
    for seg in manifest.get("open_plan_dividers") or ():
        a = _map_pt(float(seg[0][0]), float(seg[0][1]))
        b = _map_pt(float(seg[1][0]), float(seg[1][1]))
        lines.append(
            f'    <line x1="{a[0]:.2f}" y1="{a[1]:.2f}" x2="{b[0]:.2f}" y2="{b[1]:.2f}" '
            f'stroke="#8c969e" stroke-width="1.1" stroke-dasharray="5,4"/>'
        )
    for seg in manifest.get("railing_segments") or ():
        a = _map_pt(float(seg[0][0]), float(seg[0][1]))
        b = _map_pt(float(seg[1][0]), float(seg[1][1]))
        lines.append(
            f'    <line x1="{a[0]:.2f}" y1="{a[1]:.2f}" x2="{b[0]:.2f}" y2="{b[1]:.2f}" '
            f'stroke="#607080" stroke-width="2.4" stroke-linecap="square"/>'
        )
    for st in manifest.get("stairs") or ():
        for tr in st.get("treads") or ():
            a = _map_pt(float(tr[0][0]), float(tr[0][1]))
            b = _map_pt(float(tr[1][0]), float(tr[1][1]))
            lines.append(
                f'    <line x1="{a[0]:.2f}" y1="{a[1]:.2f}" x2="{b[0]:.2f}" y2="{b[1]:.2f}" '
                f'stroke="#7a748f" stroke-width="1.0"/>'
            )
        as_pt = _map_pt(*st["arrow_start"])
        ae_pt = _map_pt(*st["arrow_end"])
        hl_pt = _map_pt(*st["arrow_head_left"])
        hr_pt = _map_pt(*st["arrow_head_right"])
        lines.append(
            f'    <line x1="{as_pt[0]:.2f}" y1="{as_pt[1]:.2f}" x2="{ae_pt[0]:.2f}" y2="{ae_pt[1]:.2f}" '
            f'stroke="#4e4866" stroke-width="1.3"/>'
        )
        lines.append(
            f'    <polyline points="{hl_pt[0]:.2f},{hl_pt[1]:.2f} {ae_pt[0]:.2f},{ae_pt[1]:.2f} '
            f'{hr_pt[0]:.2f},{hr_pt[1]:.2f}" fill="none" stroke="#4e4866" stroke-width="1.3"/>'
        )
    lines.append("  </g>")

    # 4. Floor furniture, surface items, wall-mounted & ceiling fixtures
    _emit_placement_group("layer-furniture-floor", [p for p in all_placements if p.placement_layer == "floor"])
    _emit_placement_group("layer-furniture-surface", [p for p in all_placements if p.placement_layer == "on_surface"])
    _emit_placement_group(
        "layer-furniture-mounted",
        [p for p in all_placements if p.placement_layer in ("wall_mounted", "ceiling")],
    )

    # 5. Cut solid double-line walls (drawn crisp on top of floor edges)
    lines.append('  <g id="layer-walls">')
    for solid in manifest.get("int_wall_polygons") or ():
        d_path = _solid_dict_to_svg_path(solid, _map_pt)
        if d_path:
            lines.append(
                f'    <path d="{d_path}" fill="#3d434a" fill-rule="evenodd" stroke="#1d2126" stroke-width="0.9"/>'
            )
    for solid in manifest.get("ext_wall_polygons") or ():
        d_path = _solid_dict_to_svg_path(solid, _map_pt)
        if d_path:
            lines.append(
                f'    <path d="{d_path}" fill="#23272c" fill-rule="evenodd" stroke="#111317" stroke-width="1.1"/>'
            )
    lines.append("  </g>")

    # 6. Doors & windows
    lines.append('  <g id="layer-openings">')
    for op in manifest.get("openings") or ():
        otype = op.get("type")
        if otype in ("door", "front_door"):
            lines.append(_render_door_arc_svg(op, _map_pt, px_per_m))
        elif otype == "window":
            lines.append(_render_window_svg(op, _map_pt))
    lines.append("  </g>")

    # 7. Room labels
    if show_labels:
        lines.append('  <g id="layer-labels" font-family="sans-serif" text-anchor="middle">')
        for rm in manifest.get("rooms") or ():
            lp = rm.get("label_point")
            if not lp or len(lp) != 2:
                continue
            lx, ly = _map_pt(float(lp[0]), float(lp[1]))
            dname = str(rm.get("display_name") or rm["room_id"])
            area = float(rm.get("area_sqm") or 0.0)
            lines.append(
                f'    <text x="{lx:.2f}" y="{ly - 2.5:.2f}" font-size="10.5" font-weight="600" '
                f'fill="#22252a" stroke="#ffffff" stroke-width="2.6" paint-order="stroke">{escape(dname)}</text>'
            )
            lines.append(
                f'    <text x="{lx:.2f}" y="{ly + 9.5:.2f}" font-size="8.5" '
                f'fill="#555b63" stroke="#ffffff" stroke-width="2.2" paint-order="stroke">{area:.1f} m²</text>'
            )
        lines.append("  </g>")

    # 8. Optional debug overlays (validation errors in red, warnings in amber)
    if debug_overlays and validation_by_room:
        lines.append('  <g id="layer-debug">')
        for rid, vres in validation_by_room.items():
            by_inst = {p.instance_id: p for p in vres.resolved_placements}
            for iss in vres.issues:
                if iss.instance_id and iss.instance_id in by_inst:
                    p = by_inst[iss.instance_id]
                    corners = [
                        _map_pt(float(x), float(y))
                        for x, y in p.world_footprint.exterior.coords[:-1]
                    ]
                    pts_str = " ".join(f"{x:.2f},{y:.2f}" for x, y in corners)
                    col = "#d92b2b" if iss.severity == "error" else "#d98a00"
                    lines.append(
                        f'    <polygon points="{pts_str}" fill="{col}" fill-opacity="0.22" '
                        f'stroke="{col}" stroke-width="2.0" stroke-dasharray="4,2"/>'
                    )
                    cx, cy = _map_pt(p.world_center[0], p.world_center[1])
                    lines.append(
                        f'    <text x="{cx:.2f}" y="{cy - 4:.2f}" text-anchor="middle" font-family="monospace" '
                        f'font-size="8.5" font-weight="700" fill="{col}" stroke="#ffffff" stroke-width="2.2" '
                        f'paint-order="stroke">{escape(iss.code)}</text>'
                    )
        lines.append("  </g>")

    # 9. Header title, metric scale bar, & North arrow
    lines.append('  <g id="layer-annotations" font-family="sans-serif">')
    subtitle = f"Net {net_area:.1f} m²"
    if balc_area > 0.1:
        subtitle += f"  •  Balcony {balc_area:.1f} m²"
    subtitle += f"  •  {total_placed} furniture item(s)  •  Metric (m)"
    lines.append(
        f'    <text x="{margin_x:.1f}" y="22.0" font-size="14" font-weight="700" fill="#1c2026">{escape(plan_id)}</text>'
    )
    lines.append(
        f'    <text x="{margin_x:.1f}" y="37.0" font-size="10" fill="#5b636e">{escape(subtitle)}</text>'
    )

    # Metric scale bar at bottom-left
    bar_m = 5.0 if (xmax - xmin) >= 7.0 else (2.0 if (xmax - xmin) >= 3.0 else 1.0)
    bar_px = bar_m * px_per_m
    by = canvas_h - 22.0
    bx0 = margin_x
    n_seg = int(bar_m)
    seg_px = bar_px / max(n_seg, 1)
    for idx in range(n_seg):
        sfill = "#23272c" if idx % 2 == 0 else "#ffffff"
        lines.append(
            f'    <rect x="{bx0 + idx * seg_px:.2f}" y="{by:.2f}" width="{seg_px:.2f}" height="6.0" '
            f'fill="{sfill}" stroke="#23272c" stroke-width="0.9"/>'
        )
    lines.append(f'    <text x="{bx0:.2f}" y="{by - 4:.2f}" font-size="9" fill="#333333">0</text>')
    lines.append(
        f'    <text x="{bx0 + bar_px:.2f}" y="{by - 4:.2f}" font-size="9" text-anchor="end" fill="#333333">{bar_m:.0f} m</text>'
    )

    # North arrow at top-right
    nx = canvas_w - margin_x - 14.0
    ny = 26.0
    lines.append(f'    <circle cx="{nx:.1f}" cy="{ny:.1f}" r="13.0" fill="none" stroke="#3d434a" stroke-width="1.0"/>')
    lines.append(
        f'    <polygon points="{nx:.1f},{ny - 10:.1f} {nx - 4.5:.1f},{ny + 5:.1f} {nx:.1f},{ny + 2:.1f} '
        f'{nx + 4.5:.1f},{ny + 5:.1f}" fill="#23272c"/>'
    )
    lines.append(
        f'    <text x="{nx:.1f}" y="{ny - 15.5:.1f}" font-size="9" font-weight="700" text-anchor="middle" fill="#23272c">N</text>'
    )
    lines.append("  </g>")

    lines.append("</svg>")
    return "\n".join(lines) + "\n"


def render_room_reference_svg(
    room_payload: Dict[str, Any],
    px_per_m: float = 90.0,
) -> str:
    """Render a single room in local `(0, 0)` meter space with wall IDs `W0..Wn`, grid, doors, windows, and subzones."""
    bbox = room_payload.get("bounding_box_m") or {"width": 4.0, "height": 4.0}
    w_m = max(float(bbox.get("width", 1.0)), 0.5)
    h_m = max(float(bbox.get("height", 1.0)), 0.5)

    margin = 62.0
    header_h = 44.0
    canvas_w = w_m * px_per_m + 2.0 * margin
    canvas_h = h_m * px_per_m + header_h + margin

    def _map_pt(x: float, y: float) -> Tuple[float, float]:
        return margin + x * px_per_m, header_h + (h_m - y) * px_per_m

    rid = str(room_payload["room_id"])
    rtype = str(room_payload.get("room_type", ""))
    area = float(room_payload.get("area_sqm", 0.0))

    lines: List[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {canvas_w:.1f} {canvas_h:.1f}" '
        f'width="{canvas_w:.1f}" height="{canvas_h:.1f}">',
        f"  <title>{escape(rid)} — Local Metric Room Reference</title>",
        f'  <rect x="0" y="0" width="{canvas_w:.1f}" height="{canvas_h:.1f}" fill="#ffffff"/>',
    ]

    # 1. Local 0.5m / 1.0m coordinate grid
    lines.append('  <g id="layer-grid">')
    max_x_tick = int(math.ceil(w_m))
    max_y_tick = int(math.ceil(h_m))
    gx0, gy_bot = _map_pt(0.0, 0.0)
    gx1, gy_top = _map_pt(w_m, h_m)

    for ix in range(0, max_x_tick * 2 + 1):
        xv = ix * 0.5
        if xv > w_m + 0.01:
            break
        sx, _ = _map_pt(xv, 0.0)
        major = (ix % 2 == 0)
        lines.append(
            f'    <line x1="{sx:.2f}" y1="{gy_top:.2f}" x2="{sx:.2f}" y2="{gy_bot:.2f}" '
            f'stroke="{"#d5dde5" if major else "#edf1f5"}" stroke-width="{"0.9" if major else "0.6"}"/>'
        )
        if major:
            lines.append(
                f'    <text x="{sx:.2f}" y="{gy_bot + 16:.2f}" font-family="monospace" font-size="9" '
                f'text-anchor="middle" fill="#555">{xv:.0f}m</text>'
            )

    for iy in range(0, max_y_tick * 2 + 1):
        yv = iy * 0.5
        if yv > h_m + 0.01:
            break
        _, sy = _map_pt(0.0, yv)
        major = (iy % 2 == 0)
        lines.append(
            f'    <line x1="{gx0:.2f}" y1="{sy:.2f}" x2="{gx1:.2f}" y2="{sy:.2f}" '
            f'stroke="{"#d5dde5" if major else "#edf1f5"}" stroke-width="{"0.9" if major else "0.6"}"/>'
        )
        if major:
            lines.append(
                f'    <text x="{gx0 - 8:.2f}" y="{sy + 3:.2f}" font-family="monospace" font-size="9" '
                f'text-anchor="end" fill="#555">{yv:.0f}m</text>'
            )
    lines.append("  </g>")

    # 2. Clear interior floor polygon
    poly_pts = room_payload.get("boundary_polygon") or []
    if len(poly_pts) >= 3:
        pts_str = " ".join(f"{_map_pt(float(p[0]), float(p[1]))[0]:.2f},{_map_pt(float(p[0]), float(p[1]))[1]:.2f}" for p in poly_pts)
        fill = ROOM_FLOOR_FILLS.get(rtype, "#f5f5f5")
        lines.append(f'  <polygon points="{pts_str}" fill="{fill}" fill-opacity="0.7" stroke="none"/>')

    # 3. Rectangular subzones & keep-clear zones
    spatial = room_payload.get("spatial_helpers") or {}
    lines.append('  <g id="layer-helpers">')
    for z in spatial.get("rectangular_subzones") or ():
        bb = z["bbox"]
        x0, y1 = _map_pt(float(bb[0]), float(bb[3]))
        x1, y0 = _map_pt(float(bb[2]), float(bb[1]))
        lines.append(
            f'    <rect x="{x0:.2f}" y="{y1:.2f}" width="{x1 - x0:.2f}" height="{y0 - y1:.2f}" '
            f'fill="none" stroke="#8098b0" stroke-width="0.9" stroke-dasharray="4,3"/>'
        )
        lines.append(
            f'    <text x="{0.5 * (x0 + x1):.2f}" y="{0.5 * (y0 + y1):.2f}" font-family="monospace" '
            f'font-size="10" text-anchor="middle" fill="#637b94">{escape(str(z["id"]))}</text>'
        )
    for kz in spatial.get("keep_clear_zones") or ():
        bb = kz["bbox"]
        x0, y1 = _map_pt(float(bb[0]), float(bb[3]))
        x1, y0 = _map_pt(float(bb[2]), float(bb[1]))
        lines.append(
            f'    <rect x="{x0:.2f}" y="{y1:.2f}" width="{x1 - x0:.2f}" height="{y0 - y1:.2f}" '
            f'fill="#e67e22" fill-opacity="0.14" stroke="#d35400" stroke-width="0.8" stroke-dasharray="3,2"/>'
        )
    lines.append("  </g>")

    # 4. Perimeter walls W0..Wn with colors and labels
    lines.append('  <g id="layer-walls">')
    for w in room_payload.get("walls") or ():
        a = _map_pt(float(w["start"][0]), float(w["start"][1]))
        b = _map_pt(float(w["end"][0]), float(w["end"][1]))
        kind = str(w.get("kind", "interior_wall"))
        col = WALL_KIND_COLORS.get(kind, "#333333")
        dash = ' stroke-dasharray="6,4"' if kind == "open_passage" else ""
        sw = "3.4" if kind in ("exterior_wall", "party_wall") else ("2.4" if kind == "wet_wall" else "2.2")
        lines.append(
            f'    <line x1="{a[0]:.2f}" y1="{a[1]:.2f}" x2="{b[0]:.2f}" y2="{b[1]:.2f}" '
            f'stroke="{col}" stroke-width="{sw}" stroke-linecap="round"{dash}/>'
        )
        # Wall ID + length offset slightly outward
        mx, my = 0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1])
        nin = w.get("inward_normal") or [0.0, 1.0]
        # Outward in SVG: (-nin_x, +nin_y) because Y is flipped
        ox, oy = -float(nin[0]), float(nin[1])
        lx = mx + ox * 14.0
        ly = my + oy * 14.0
        tag = f"{w['id']} ({w['length_m']:.2f}m)"
        if kind == "wet_wall":
            tag += " [wet]"
        elif kind == "open_passage":
            tag += " [open]"
        elif kind == "party_wall":
            tag += " [party]"
        lines.append(
            f'    <text x="{lx:.2f}" y="{ly + 3:.2f}" font-family="monospace" font-size="8.5" '
            f'font-weight="700" text-anchor="middle" fill="{col}" stroke="#ffffff" stroke-width="2.2" '
            f'paint-order="stroke">{escape(tag)}</text>'
        )
    lines.append("  </g>")

    # 5. Doors & windows overlays with target annotations
    lines.append('  <g id="layer-openings">')
    for d in room_payload.get("doors") or ():
        a = _map_pt(float(d["start"][0]), float(d["start"][1]))
        b = _map_pt(float(d["end"][0]), float(d["end"][1]))
        lines.append(
            f'    <line x1="{a[0]:.2f}" y1="{a[1]:.2f}" x2="{b[0]:.2f}" y2="{b[1]:.2f}" '
            f'stroke="#c0392b" stroke-width="4.5" stroke-linecap="butt"/>'
        )
        ct = d.get("connects_to") or {}
        tgt = ct.get("room_id") or ct.get("label") or ct.get("kind") or "out"
        cx, cy = _map_pt(float(d["center"][0]), float(d["center"][1]))
        lines.append(
            f'    <text x="{cx:.2f}" y="{cy - 5:.2f}" font-family="sans-serif" font-size="8.5" '
            f'font-weight="600" text-anchor="middle" fill="#a93226" stroke="#ffffff" stroke-width="2.2" '
            f'paint-order="stroke">→ {escape(str(tgt))}</text>'
        )
    for win in room_payload.get("windows") or ():
        a = _map_pt(float(win["start"][0]), float(win["start"][1]))
        b = _map_pt(float(win["end"][0]), float(win["end"][1]))
        lines.append(
            f'    <line x1="{a[0]:.2f}" y1="{a[1]:.2f}" x2="{b[0]:.2f}" y2="{b[1]:.2f}" '
            f'stroke="#2e86c1" stroke-width="5.0" stroke-linecap="butt"/>'
        )
        la = win.get("looks_at") or {}
        view_lbl = la.get("room_id") or f"ext ({la.get('cardinal_direction', '')})"
        cx, cy = _map_pt(float(win["center"][0]), float(win["center"][1]))
        lines.append(
            f'    <text x="{cx:.2f}" y="{cy + 11:.2f}" font-family="sans-serif" font-size="8" '
            f'text-anchor="middle" fill="#1f618d" stroke="#ffffff" stroke-width="2.0" '
            f'paint-order="stroke">win: {escape(str(view_lbl))}</text>'
        )
    lines.append("  </g>")

    # 6. Title
    title = f"{rid} ({rtype}, {area:.2f} m², local [0,0]..[{w_m:.2f},{h_m:.2f}] m)"
    lines.append(
        f'  <text x="{margin:.1f}" y="24.0" font-family="sans-serif" font-size="12.5" font-weight="700" '
        f'fill="#1c2026">{escape(title)}</text>'
    )
    lines.append("</svg>")
    return "\n".join(lines) + "\n"
