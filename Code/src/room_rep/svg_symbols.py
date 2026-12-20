"""Category-aware top-down architectural SVG furniture symbols.

Coordinate convention for every symbol helper:
  - Centered at `(0, 0)` in SVG pixel units (`w = width_m * px_per_m`, `d = depth_m * px_per_m`)
  - Local `-Y` (`y = -d/2`) is the canonical FRONT face (North at `rotation_deg = 0`)
  - Local `+Y` (`y = +d/2`) is the BACK face (touches wall when `wall_anchor` is used)
  - Placed into the SVG canvas via `<g transform="translate(sx, sy) rotate(rotation_deg)">`
    (SVG positive clockwise rotation aligns 1:1 with compass heading: 0=N, 90=E, 180=S, 270=W).
"""

from __future__ import annotations

from html import escape
from typing import Dict, List, Optional

DEFAULT_SYMBOL_FILLS: Dict[str, str] = {
    "bed": "#f3eee6",
    "sofa": "#dcd6cc",
    "armchair": "#e0d8ce",
    "chair": "#e8dfd2",
    "stool": "#e8dfd2",
    "ottoman": "#ddd4c8",
    "dining_table": "#d8be9e",
    "coffee_table": "#dec7aa",
    "side_table": "#dec7aa",
    "console_table": "#d8be9e",
    "desk": "#d9c2a3",
    "tv_stand": "#c8b39a",
    "tv": "#2f353b",
    "wardrobe": "#cfc3b4",
    "dresser": "#d5c7b6",
    "bookshelf": "#cfbda6",
    "kitchen_counter": "#e7e4de",
    "kitchen_upper_cabinet": "#ebe7df",
    "kitchen_cart": "#dfd6c8",
    "stove": "#dfe2e6",
    "range_hood": "#d7dce0",
    "fridge": "#e8ecef",
    "dishwasher": "#e2e6ea",
    "microwave": "#d8dde2",
    "washing_machine": "#e4e9ed",
    "kitchen_sink": "#e3e8ec",
    "bathroom_sink": "#f4f7f9",
    "toilet": "#f7f9fa",
    "bidet": "#f4f7f9",
    "bathtub": "#eef4f8",
    "shower": "#e9f2f7",
    "towel_rack": "#d8e0e5",
    "radiator": "#e5e7eb",
    "fireplace": "#d8cfc7",
    "rug": "#ede6d8",
    "plant": "#9ec69a",
    "lamp": "#f5e6b3",
    "wall_sconce": "#f8ecc2",
    "ceiling_light": "#fbf3cf",
    "ceiling_fan": "#e6e8eb",
    "mirror": "#cfe2ec",
    "wall_art": "#d9c9b8",
    "generic": "#e4dfd7",
}

SCHEMATIC_LAYER_FILLS: Dict[str, str] = {
    "rug": "#efe5cc",
    "floor": "#b8d4e8",
    "on_surface": "#f7d6a1",
    "wall_mounted": "#d3c2e8",
    "ceiling": "#f5efb5",
}


def render_furniture_symbol_svg(
    symbol: str,
    w: float,
    d: float,
    label: str = "",
    style: str = "architectural",
    layer: str = "floor",
    color_override: Optional[str] = None,
) -> str:
    """Return SVG child markup for one furniture piece centered at `(0, 0)`."""
    if style == "schematic":
        return _schematic_symbol(w, d, label=label, layer=layer, color_override=color_override)

    fill = color_override or DEFAULT_SYMBOL_FILLS.get(symbol, DEFAULT_SYMBOL_FILLS["generic"])
    stroke = "#3a3a3a"
    thin = "#666666"
    hw, hd = 0.5 * w, 0.5 * d
    sw = max(0.8, min(1.5, min(w, d) * 0.035))
    sw_thin = max(0.55, sw * 0.65)

    parts: List[str] = []

    if symbol == "rug":
        pad = min(w, d) * 0.07
        parts.append(
            f'<rect x="{-hw:.2f}" y="{-hd:.2f}" width="{w:.2f}" height="{d:.2f}" rx="2" '
            f'fill="{fill}" fill-opacity="0.72" stroke="#a69a84" stroke-width="{sw:.2f}" stroke-dasharray="4,2"/>'
        )
        if w > 12 and d > 12:
            parts.append(
                f'<rect x="{-hw + pad:.2f}" y="{-hd + pad:.2f}" width="{w - 2 * pad:.2f}" '
                f'height="{d - 2 * pad:.2f}" fill="none" stroke="#c2b69e" stroke-width="{sw_thin:.2f}"/>'
            )
        return "\n".join(parts)

    if symbol == "bed":
        hb = max(4.0, d * 0.07)  # headboard along BACK (+hd)
        parts.append(
            f'<rect x="{-hw:.2f}" y="{-hd:.2f}" width="{w:.2f}" height="{d:.2f}" rx="2.5" '
            f'fill="{fill}" stroke="{stroke}" stroke-width="{sw:.2f}"/>'
        )
        # Headboard bar at +hd (back)
        parts.append(
            f'<rect x="{-hw:.2f}" y="{hd - hb:.2f}" width="{w:.2f}" height="{hb:.2f}" rx="1" '
            f'fill="#b9a993" stroke="{stroke}" stroke-width="{sw_thin:.2f}"/>'
        )
        # Duvet / blanket fold covering front 68% of bed (-hd toward +hd)
        fold_y = hd - hb - d * 0.28
        parts.append(
            f'<rect x="{-hw + 1.5:.2f}" y="{-hd + 1.5:.2f}" width="{w - 3.0:.2f}" '
            f'height="{max(4.0, fold_y - (-hd + 1.5)):.2f}" rx="1.5" '
            f'fill="#e6dfd3" stroke="{thin}" stroke-width="{sw_thin:.2f}"/>'
        )
        parts.append(
            f'<line x1="{-hw + 1.5:.2f}" y1="{fold_y - d * 0.08:.2f}" '
            f'x2="{hw - 1.5:.2f}" y2="{fold_y - d * 0.08:.2f}" stroke="{thin}" stroke-width="{sw_thin:.2f}"/>'
        )
        # Pillows (2 for double/queen/king, 1 for single)
        n_pillows = 2 if w >= d * 0.62 else 1
        p_h = max(4.0, d * 0.16)
        p_y = hd - hb - p_h - d * 0.04
        p_gap = w * 0.07
        p_w = (w - p_gap * (n_pillows + 1)) / n_pillows
        for idx in range(n_pillows):
            px = -hw + p_gap + idx * (p_w + p_gap)
            parts.append(
                f'<rect x="{px:.2f}" y="{p_y:.2f}" width="{p_w:.2f}" height="{p_h:.2f}" rx="3" '
                f'fill="#ffffff" stroke="{thin}" stroke-width="{sw_thin:.2f}"/>'
            )
        return "\n".join(parts)

    if symbol == "sofa":
        arm = max(4.0, min(w * 0.10, d * 0.22))
        back = max(5.0, d * 0.24)
        parts.append(
            f'<rect x="{-hw:.2f}" y="{-hd:.2f}" width="{w:.2f}" height="{d:.2f}" rx="3" '
            f'fill="{fill}" stroke="{stroke}" stroke-width="{sw:.2f}"/>'
        )
        # Backrest (+hd) and armrests
        parts.append(
            f'<rect x="{-hw:.2f}" y="{hd - back:.2f}" width="{w:.2f}" height="{back:.2f}" rx="2" '
            f'fill="#c4bcb0" stroke="{stroke}" stroke-width="{sw_thin:.2f}"/>'
        )
        parts.append(
            f'<rect x="{-hw:.2f}" y="{-hd:.2f}" width="{arm:.2f}" height="{d:.2f}" rx="2" '
            f'fill="#cbc3b8" stroke="{stroke}" stroke-width="{sw_thin:.2f}"/>'
        )
        parts.append(
            f'<rect x="{hw - arm:.2f}" y="{-hd:.2f}" width="{arm:.2f}" height="{d:.2f}" rx="2" '
            f'fill="#cbc3b8" stroke="{stroke}" stroke-width="{sw_thin:.2f}"/>'
        )
        # Seat cushion dividers
        inner_w = max(4.0, w - 2 * arm)
        n_seats = max(2, min(4, int(round(w / max(d * 0.72, 1.0)))))
        for i in range(1, n_seats):
            sx = -hw + arm + i * (inner_w / n_seats)
            parts.append(
                f'<line x1="{sx:.2f}" y1="{-hd:.2f}" x2="{sx:.2f}" y2="{hd - back:.2f}" '
                f'stroke="{thin}" stroke-width="{sw_thin:.2f}"/>'
            )
        return "\n".join(parts)

    if symbol == "armchair":
        arm = max(3.5, w * 0.16)
        back = max(4.5, d * 0.24)
        parts.append(
            f'<rect x="{-hw:.2f}" y="{-hd:.2f}" width="{w:.2f}" height="{d:.2f}" rx="4" '
            f'fill="{fill}" stroke="{stroke}" stroke-width="{sw:.2f}"/>'
        )
        parts.append(
            f'<rect x="{-hw:.2f}" y="{hd - back:.2f}" width="{w:.2f}" height="{back:.2f}" rx="2" '
            f'fill="#c8bfb4" stroke="{stroke}" stroke-width="{sw_thin:.2f}"/>'
        )
        parts.append(
            f'<rect x="{-hw:.2f}" y="{-hd:.2f}" width="{arm:.2f}" height="{d:.2f}" rx="2" '
            f'fill="#cfc7bc" stroke="{stroke}" stroke-width="{sw_thin:.2f}"/>'
        )
        parts.append(
            f'<rect x="{hw - arm:.2f}" y="{-hd:.2f}" width="{arm:.2f}" height="{d:.2f}" rx="2" '
            f'fill="#cfc7bc" stroke="{stroke}" stroke-width="{sw_thin:.2f}"/>'
        )
        return "\n".join(parts)

    if symbol == "chair":
        back = max(3.0, d * 0.22)
        parts.append(
            f'<rect x="{-hw:.2f}" y="{-hd:.2f}" width="{w:.2f}" height="{d:.2f}" rx="2.5" '
            f'fill="{fill}" stroke="{stroke}" stroke-width="{sw:.2f}"/>'
        )
        parts.append(
            f'<rect x="{-hw:.2f}" y="{hd - back:.2f}" width="{w:.2f}" height="{back:.2f}" rx="1.5" '
            f'fill="#c4b8a6" stroke="{stroke}" stroke-width="{sw_thin:.2f}"/>'
        )
        return "\n".join(parts)

    if symbol == "stool":
        r = 0.5 * min(w, d)
        parts.append(
            f'<circle cx="0" cy="0" r="{r:.2f}" fill="{fill}" stroke="{stroke}" stroke-width="{sw:.2f}"/>'
        )
        parts.append(
            f'<circle cx="0" cy="0" r="{r * 0.65:.2f}" fill="none" stroke="{thin}" stroke-width="{sw_thin:.2f}"/>'
        )
        return "\n".join(parts)

    if symbol == "ottoman":
        inset = min(w, d) * 0.14
        parts.append(
            f'<rect x="{-hw:.2f}" y="{-hd:.2f}" width="{w:.2f}" height="{d:.2f}" rx="4" '
            f'fill="{fill}" stroke="{stroke}" stroke-width="{sw:.2f}"/>'
        )
        parts.append(
            f'<rect x="{-hw + inset:.2f}" y="{-hd + inset:.2f}" width="{max(2.0, w - 2 * inset):.2f}" '
            f'height="{max(2.0, d - 2 * inset):.2f}" rx="2.5" fill="none" stroke="{thin}" stroke-width="{sw_thin:.2f}"/>'
        )
        return "\n".join(parts)

    if symbol in ("dining_table", "coffee_table", "side_table", "console_table", "desk"):
        rx = 3.5 if symbol in ("dining_table", "coffee_table") else 2.0
        parts.append(
            f'<rect x="{-hw:.2f}" y="{-hd:.2f}" width="{w:.2f}" height="{d:.2f}" rx="{rx}" '
            f'fill="{fill}" stroke="{stroke}" stroke-width="{sw:.2f}"/>'
        )
        inset = min(w, d) * 0.10
        if w > 14 and d > 14:
            parts.append(
                f'<rect x="{-hw + inset:.2f}" y="{-hd + inset:.2f}" '
                f'width="{w - 2 * inset:.2f}" height="{d - 2 * inset:.2f}" rx="{max(1.0, rx - 1.5)}" '
                f'fill="none" stroke="#a68f72" stroke-width="{sw_thin:.2f}"/>'
            )
        if symbol == "desk":
            # Subtle front-edge mat / laptop cue on front side (-hd)
            mw = w * 0.34
            md = d * 0.30
            parts.append(
                f'<rect x="{-0.5 * mw:.2f}" y="{-hd + d * 0.14:.2f}" width="{mw:.2f}" height="{md:.2f}" rx="1" '
                f'fill="#eceae4" stroke="{thin}" stroke-width="{sw_thin:.2f}"/>'
            )
        return "\n".join(parts)

    if symbol == "tv_stand":
        parts.append(
            f'<rect x="{-hw:.2f}" y="{-hd:.2f}" width="{w:.2f}" height="{d:.2f}" rx="1.5" '
            f'fill="{fill}" stroke="{stroke}" stroke-width="{sw:.2f}"/>'
        )
        # Front cabinet doors line & slim TV silhouette bar
        parts.append(
            f'<line x1="{-hw:.2f}" y1="{-hd + d * 0.14:.2f}" x2="{hw:.2f}" y2="{-hd + d * 0.14:.2f}" '
            f'stroke="{thin}" stroke-width="{sw_thin:.2f}"/>'
        )
        bar_w = w * 0.66
        parts.append(
            f'<rect x="{-0.5 * bar_w:.2f}" y="{-1.5:.2f}" width="{bar_w:.2f}" height="3.0" rx="1" fill="#3a3f45"/>'
        )
        return "\n".join(parts)

    if symbol == "tv":
        parts.append(
            f'<rect x="{-hw:.2f}" y="{-hd:.2f}" width="{w:.2f}" height="{d:.2f}" rx="1" '
            f'fill="{fill}" stroke="#111111" stroke-width="{sw:.2f}"/>'
        )
        parts.append(
            f'<line x1="{-hw * 0.85:.2f}" y1="{-hd + 1.0:.2f}" x2="{hw * 0.85:.2f}" y2="{-hd + 1.0:.2f}" '
            f'stroke="#7aa8d6" stroke-width="{max(0.9, sw):.2f}"/>'
        )
        return "\n".join(parts)

    if symbol == "wardrobe":
        parts.append(
            f'<rect x="{-hw:.2f}" y="{-hd:.2f}" width="{w:.2f}" height="{d:.2f}" rx="1" '
            f'fill="{fill}" stroke="{stroke}" stroke-width="{sw:.2f}"/>'
        )
        # Architectural wardrobe diagonal cross + hanging rod line
        parts.append(
            f'<line x1="{-hw + 2:.2f}" y1="0" x2="{hw - 2:.2f}" y2="0" '
            f'stroke="{thin}" stroke-width="{sw_thin:.2f}" stroke-dasharray="3,2"/>'
        )
        parts.append(
            f'<line x1="{-hw:.2f}" y1="{-hd + 2.5:.2f}" x2="{hw:.2f}" y2="{-hd + 2.5:.2f}" '
            f'stroke="{stroke}" stroke-width="{sw_thin:.2f}"/>'
        )
        # Door panel division ticks
        n_doors = max(2, min(4, int(round(w / max(d * 0.9, 1.0)))))
        for i in range(1, n_doors):
            dx = -hw + i * (w / n_doors)
            parts.append(
                f'<line x1="{dx:.2f}" y1="{-hd:.2f}" x2="{dx:.2f}" y2="{hd:.2f}" '
                f'stroke="{thin}" stroke-width="{sw_thin:.2f}"/>'
            )
        return "\n".join(parts)

    if symbol in ("dresser", "bookshelf"):
        parts.append(
            f'<rect x="{-hw:.2f}" y="{-hd:.2f}" width="{w:.2f}" height="{d:.2f}" rx="1" '
            f'fill="{fill}" stroke="{stroke}" stroke-width="{sw:.2f}"/>'
        )
        parts.append(
            f'<line x1="{-hw:.2f}" y1="{-hd + max(2.2, d * 0.14):.2f}" '
            f'x2="{hw:.2f}" y2="{-hd + max(2.2, d * 0.14):.2f}" stroke="{stroke}" stroke-width="{sw_thin:.2f}"/>'
        )
        if symbol == "bookshelf":
            for frac in (-0.25, 0.25):
                parts.append(
                    f'<line x1="{w * frac:.2f}" y1="{-hd + d * 0.16:.2f}" '
                    f'x2="{w * frac:.2f}" y2="{hd - 1.5:.2f}" stroke="{thin}" stroke-width="{sw_thin:.2f}"/>'
                )
        return "\n".join(parts)

    if symbol == "toilet":
        tank_d = d * 0.30
        parts.append(
            f'<rect x="{-hw * 0.88:.2f}" y="{hd - tank_d:.2f}" width="{w * 0.88:.2f}" '
            f'height="{tank_d:.2f}" rx="2" fill="{fill}" stroke="{stroke}" stroke-width="{sw:.2f}"/>'
        )
        bowl_ry = (d - tank_d) * 0.50
        bowl_cy = -hd + bowl_ry
        parts.append(
            f'<ellipse cx="0" cy="{bowl_cy:.2f}" rx="{hw * 0.78:.2f}" ry="{bowl_ry:.2f}" '
            f'fill="{fill}" stroke="{stroke}" stroke-width="{sw:.2f}"/>'
        )
        parts.append(
            f'<ellipse cx="0" cy="{bowl_cy:.2f}" rx="{hw * 0.50:.2f}" ry="{bowl_ry * 0.65:.2f}" '
            f'fill="none" stroke="{thin}" stroke-width="{sw_thin:.2f}"/>'
        )
        return "\n".join(parts)

    if symbol == "bidet":
        parts.append(
            f'<ellipse cx="0" cy="{-d * 0.04:.2f}" rx="{hw * 0.82:.2f}" ry="{hd * 0.88:.2f}" '
            f'fill="{fill}" stroke="{stroke}" stroke-width="{sw:.2f}"/>'
        )
        parts.append(
            f'<ellipse cx="0" cy="{-d * 0.08:.2f}" rx="{hw * 0.52:.2f}" ry="{hd * 0.56:.2f}" '
            f'fill="#ffffff" stroke="{thin}" stroke-width="{sw_thin:.2f}"/>'
        )
        parts.append(f'<circle cx="0" cy="{hd * 0.52:.2f}" r="1.8" fill="{stroke}"/>')
        return "\n".join(parts)

    if symbol in ("bathroom_sink", "kitchen_sink"):
        parts.append(
            f'<rect x="{-hw:.2f}" y="{-hd:.2f}" width="{w:.2f}" height="{d:.2f}" rx="2" '
            f'fill="{fill}" stroke="{stroke}" stroke-width="{sw:.2f}"/>'
        )
        if symbol == "kitchen_sink" and w >= d * 1.25:
            # Double basin
            bw = w * 0.38
            bh = d * 0.66
            for side in (-1, 1):
                cx = side * w * 0.23
                parts.append(
                    f'<rect x="{cx - 0.5 * bw:.2f}" y="{-0.5 * bh - d * 0.04:.2f}" '
                    f'width="{bw:.2f}" height="{bh:.2f}" rx="2" fill="#ffffff" stroke="{thin}" stroke-width="{sw_thin:.2f}"/>'
                )
                parts.append(f'<circle cx="{cx:.2f}" cy="{-d * 0.04:.2f}" r="1.8" fill="{thin}"/>')
        else:
            parts.append(
                f'<ellipse cx="0" cy="{-d * 0.05:.2f}" rx="{hw * 0.66:.2f}" ry="{hd * 0.60:.2f}" '
                f'fill="#ffffff" stroke="{thin}" stroke-width="{sw_thin:.2f}"/>'
            )
            parts.append(f'<circle cx="0" cy="{hd * 0.42:.2f}" r="2.0" fill="{stroke}"/>')
        return "\n".join(parts)

    if symbol == "bathtub":
        pad = max(3.0, min(w, d) * 0.10)
        parts.append(
            f'<rect x="{-hw:.2f}" y="{-hd:.2f}" width="{w:.2f}" height="{d:.2f}" rx="3" '
            f'fill="{fill}" stroke="{stroke}" stroke-width="{sw:.2f}"/>'
        )
        parts.append(
            f'<rect x="{-hw + pad:.2f}" y="{-hd + pad:.2f}" width="{w - 2 * pad:.2f}" '
            f'height="{d - 2 * pad:.2f}" rx="{min(w, d) * 0.28:.2f}" '
            f'fill="#ffffff" stroke="{thin}" stroke-width="{sw_thin:.2f}"/>'
        )
        parts.append(f'<circle cx="{-hw + pad * 2.2:.2f}" cy="0" r="2.2" fill="{thin}"/>')
        return "\n".join(parts)

    if symbol == "shower":
        pad = max(2.5, min(w, d) * 0.07)
        parts.append(
            f'<rect x="{-hw:.2f}" y="{-hd:.2f}" width="{w:.2f}" height="{d:.2f}" rx="1.5" '
            f'fill="{fill}" stroke="{stroke}" stroke-width="{sw:.2f}"/>'
        )
        parts.append(
            f'<line x1="{-hw + pad:.2f}" y1="{-hd + pad:.2f}" x2="{hw - pad:.2f}" y2="{hd - pad:.2f}" '
            f'stroke="#a8bcc9" stroke-width="{sw_thin:.2f}"/>'
        )
        parts.append(
            f'<line x1="{hw - pad:.2f}" y1="{-hd + pad:.2f}" x2="{-hw + pad:.2f}" y2="{hd - pad:.2f}" '
            f'stroke="#a8bcc9" stroke-width="{sw_thin:.2f}"/>'
        )
        parts.append(f'<circle cx="0" cy="0" r="2.8" fill="#ffffff" stroke="{stroke}" stroke-width="{sw_thin:.2f}"/>')
        return "\n".join(parts)

    if symbol == "stove":
        parts.append(
            f'<rect x="{-hw:.2f}" y="{-hd:.2f}" width="{w:.2f}" height="{d:.2f}" rx="1.5" '
            f'fill="{fill}" stroke="{stroke}" stroke-width="{sw:.2f}"/>'
        )
        # 4 burner rings
        r_big = min(w, d) * 0.16
        r_sm = min(w, d) * 0.12
        coords = [
            (-hw * 0.45, -hd * 0.35, r_big),
            (hw * 0.45, -hd * 0.35, r_sm),
            (-hw * 0.45, hd * 0.35, r_sm),
            (hw * 0.45, hd * 0.35, r_big),
        ]
        for bx, by, br in coords:
            parts.append(
                f'<circle cx="{bx:.2f}" cy="{by:.2f}" r="{br:.2f}" fill="#333333" fill-opacity="0.12" '
                f'stroke="{stroke}" stroke-width="{sw_thin:.2f}"/>'
            )
            parts.append(f'<circle cx="{bx:.2f}" cy="{by:.2f}" r="{br * 0.35:.2f}" fill="{stroke}"/>')
        return "\n".join(parts)

    if symbol == "fridge":
        parts.append(
            f'<rect x="{-hw:.2f}" y="{-hd:.2f}" width="{w:.2f}" height="{d:.2f}" rx="2" '
            f'fill="{fill}" stroke="{stroke}" stroke-width="{sw:.2f}"/>'
        )
        # Door seam near front (-hd) + handle bar
        parts.append(
            f'<line x1="{-hw:.2f}" y1="{-hd + d * 0.12:.2f}" x2="{hw:.2f}" y2="{-hd + d * 0.12:.2f}" '
            f'stroke="{stroke}" stroke-width="{sw_thin:.2f}"/>'
        )
        parts.append(
            f'<line x1="{hw * 0.35:.2f}" y1="{-hd - 1.2:.2f}" x2="{hw * 0.78:.2f}" y2="{-hd - 1.2:.2f}" '
            f'stroke="{stroke}" stroke-width="{max(1.2, sw):.2f}"/>'
        )
        return "\n".join(parts)

    if symbol == "kitchen_counter":
        parts.append(
            f'<rect x="{-hw:.2f}" y="{-hd:.2f}" width="{w:.2f}" height="{d:.2f}" rx="1" '
            f'fill="{fill}" stroke="{stroke}" stroke-width="{sw:.2f}"/>'
        )
        parts.append(
            f'<line x1="{-hw:.2f}" y1="{hd - d * 0.12:.2f}" x2="{hw:.2f}" y2="{hd - d * 0.12:.2f}" '
            f'stroke="{thin}" stroke-width="{sw_thin:.2f}"/>'
        )
        return "\n".join(parts)

    if symbol == "kitchen_upper_cabinet":
        parts.append(
            f'<rect x="{-hw:.2f}" y="{-hd:.2f}" width="{w:.2f}" height="{d:.2f}" rx="1" '
            f'fill="{fill}" fill-opacity="0.38" stroke="{thin}" stroke-width="{sw:.2f}" stroke-dasharray="4,2"/>'
        )
        parts.append(
            f'<line x1="{-hw:.2f}" y1="{-hd + d * 0.14:.2f}" x2="{hw:.2f}" y2="{-hd + d * 0.14:.2f}" '
            f'stroke="{thin}" stroke-width="{sw_thin:.2f}" stroke-dasharray="3,2"/>'
        )
        return "\n".join(parts)

    if symbol == "range_hood":
        parts.append(
            f'<rect x="{-hw:.2f}" y="{-hd:.2f}" width="{w:.2f}" height="{d:.2f}" rx="1.5" '
            f'fill="{fill}" fill-opacity="0.35" stroke="{stroke}" stroke-width="{sw:.2f}" stroke-dasharray="4,2"/>'
        )
        parts.append(
            f'<rect x="{-hw * 0.45:.2f}" y="{-hd * 0.45:.2f}" width="{w * 0.45:.2f}" height="{d * 0.45:.2f}" '
            f'fill="none" stroke="{thin}" stroke-width="{sw_thin:.2f}"/>'
        )
        return "\n".join(parts)

    if symbol == "dishwasher":
        parts.append(
            f'<rect x="{-hw:.2f}" y="{-hd:.2f}" width="{w:.2f}" height="{d:.2f}" rx="1.5" '
            f'fill="{fill}" stroke="{stroke}" stroke-width="{sw:.2f}"/>'
        )
        parts.append(
            f'<line x1="{-hw:.2f}" y1="{-hd + d * 0.14:.2f}" x2="{hw:.2f}" y2="{-hd + d * 0.14:.2f}" '
            f'stroke="{stroke}" stroke-width="{sw_thin:.2f}"/>'
        )
        fs = max(5.5, min(9.5, min(w, d) * 0.34))
        parts.append(
            f'<text x="0" y="{fs * 0.36:.2f}" text-anchor="middle" font-family="sans-serif" '
            f'font-size="{fs:.1f}" font-weight="600" fill="#444c54">DW</text>'
        )
        return "\n".join(parts)

    if symbol == "microwave":
        parts.append(
            f'<rect x="{-hw:.2f}" y="{-hd:.2f}" width="{w:.2f}" height="{d:.2f}" rx="1.5" '
            f'fill="{fill}" stroke="{stroke}" stroke-width="{sw:.2f}"/>'
        )
        parts.append(
            f'<rect x="{-hw * 0.78:.2f}" y="{-hd + 1.5:.2f}" width="{w * 0.56:.2f}" height="{max(2.0, d * 0.16):.2f}" '
            f'fill="#3b424a"/>'
        )
        return "\n".join(parts)

    if symbol == "washing_machine":
        parts.append(
            f'<rect x="{-hw:.2f}" y="{-hd:.2f}" width="{w:.2f}" height="{d:.2f}" rx="2" '
            f'fill="{fill}" stroke="{stroke}" stroke-width="{sw:.2f}"/>'
        )
        r = min(w, d) * 0.28
        parts.append(
            f'<circle cx="0" cy="{-d * 0.04:.2f}" r="{r:.2f}" fill="#ffffff" stroke="{stroke}" stroke-width="{sw_thin:.2f}"/>'
        )
        parts.append(
            f'<circle cx="0" cy="{-d * 0.04:.2f}" r="{r * 0.58:.2f}" fill="none" stroke="{thin}" stroke-width="{sw_thin:.2f}" stroke-dasharray="2.5,2"/>'
        )
        return "\n".join(parts)

    if symbol == "radiator":
        parts.append(
            f'<rect x="{-hw:.2f}" y="{-hd:.2f}" width="{w:.2f}" height="{d:.2f}" rx="1" '
            f'fill="{fill}" stroke="{stroke}" stroke-width="{sw:.2f}"/>'
        )
        n_fins = max(3, min(12, int(round(w / max(6.0, d * 0.9)))))
        for i in range(1, n_fins):
            fx = -hw + i * (w / n_fins)
            parts.append(
                f'<line x1="{fx:.2f}" y1="{-hd:.2f}" x2="{fx:.2f}" y2="{hd:.2f}" '
                f'stroke="{thin}" stroke-width="{sw_thin:.2f}"/>'
            )
        return "\n".join(parts)

    if symbol == "fireplace":
        parts.append(
            f'<rect x="{-hw:.2f}" y="{-hd:.2f}" width="{w:.2f}" height="{d:.2f}" rx="1.5" '
            f'fill="{fill}" stroke="{stroke}" stroke-width="{sw:.2f}"/>'
        )
        parts.append(
            f'<rect x="{-hw * 0.62:.2f}" y="{-hd + 1.5:.2f}" width="{w * 0.62:.2f}" height="{d * 0.58:.2f}" '
            f'fill="#4a3f38" stroke="{stroke}" stroke-width="{sw_thin:.2f}"/>'
        )
        return "\n".join(parts)

    if symbol == "towel_rack":
        parts.append(
            f'<rect x="{-hw:.2f}" y="{-hd:.2f}" width="{w:.2f}" height="{d:.2f}" rx="1" '
            f'fill="{fill}" fill-opacity="0.7" stroke="{stroke}" stroke-width="{sw_thin:.2f}"/>'
        )
        parts.append(
            f'<line x1="{-hw * 0.85:.2f}" y1="0" x2="{hw * 0.85:.2f}" y2="0" '
            f'stroke="{stroke}" stroke-width="{max(1.2, sw):.2f}"/>'
        )
        return "\n".join(parts)

    if symbol == "kitchen_cart":
        parts.append(
            f'<rect x="{-hw:.2f}" y="{-hd:.2f}" width="{w:.2f}" height="{d:.2f}" rx="2" '
            f'fill="{fill}" stroke="{stroke}" stroke-width="{sw:.2f}"/>'
        )
        parts.append(
            f'<line x1="{-hw + 2.5:.2f}" y1="0" x2="{hw - 2.5:.2f}" y2="0" '
            f'stroke="{thin}" stroke-width="{sw_thin:.2f}" stroke-dasharray="3,2"/>'
        )
        # Side handle bar
        parts.append(
            f'<line x1="{hw + 1.5:.2f}" y1="{-hd * 0.55:.2f}" x2="{hw + 1.5:.2f}" y2="{hd * 0.55:.2f}" '
            f'stroke="{stroke}" stroke-width="{max(1.1, sw):.2f}"/>'
        )
        return "\n".join(parts)

    if symbol == "plant":
        r = 0.46 * min(w, d)
        parts.append(f'<circle cx="0" cy="0" r="{r:.2f}" fill="{fill}" fill-opacity="0.82" stroke="#456b42" stroke-width="{sw:.2f}"/>')
        for deg in (0, 60, 120):
            parts.append(
                f'<line x1="{-r * 0.78:.2f}" y1="0" x2="{r * 0.78:.2f}" y2="0" '
                f'transform="rotate({deg})" stroke="#456b42" stroke-width="{sw_thin:.2f}"/>'
            )
        parts.append(f'<circle cx="0" cy="0" r="{r * 0.25:.2f}" fill="#5c8a58"/>')
        return "\n".join(parts)

    if symbol in ("lamp", "ceiling_light"):
        r = 0.46 * min(w, d)
        dash = ' stroke-dasharray="3,2"' if symbol == "ceiling_light" else ""
        parts.append(
            f'<circle cx="0" cy="0" r="{r:.2f}" fill="{fill}" fill-opacity="0.85" '
            f'stroke="#8a7230" stroke-width="{sw:.2f}"{dash}/>'
        )
        parts.append(f'<circle cx="0" cy="0" r="{r * 0.25:.2f}" fill="#8a7230"/>')
        return "\n".join(parts)

    if symbol == "wall_sconce":
        r = max(3.0, min(w, d) * 0.45)
        parts.append(
            f'<rect x="{-hw:.2f}" y="{hd - max(2.0, d * 0.28):.2f}" width="{w:.2f}" '
            f'height="{max(2.0, d * 0.28):.2f}" fill="#8a7230" stroke="{stroke}" stroke-width="{sw_thin:.2f}"/>'
        )
        parts.append(
            f'<circle cx="0" cy="{-d * 0.08:.2f}" r="{r:.2f}" fill="{fill}" fill-opacity="0.88" '
            f'stroke="#8a7230" stroke-width="{sw:.2f}"/>'
        )
        return "\n".join(parts)

    if symbol == "ceiling_fan":
        r = 0.48 * min(w, d)
        blade_w = max(2.5, r * 0.20)
        for deg in (0, 90, 180, 270):
            parts.append(
                f'<rect x="{-0.5 * blade_w:.2f}" y="{-r:.2f}" width="{blade_w:.2f}" height="{r * 0.85:.2f}" '
                f'rx="1.5" transform="rotate({deg})" fill="{fill}" fill-opacity="0.72" '
                f'stroke="{thin}" stroke-width="{sw_thin:.2f}" stroke-dasharray="3,2"/>'
            )
        parts.append(
            f'<circle cx="0" cy="0" r="{max(2.5, r * 0.22):.2f}" fill="#fbf3cf" stroke="#8a7230" stroke-width="{sw:.2f}"/>'
        )
        return "\n".join(parts)

    if symbol == "mirror":
        parts.append(
            f'<rect x="{-hw:.2f}" y="{-hd:.2f}" width="{w:.2f}" height="{d:.2f}" '
            f'fill="{fill}" stroke="#4e7a94" stroke-width="{sw:.2f}"/>'
        )
        return "\n".join(parts)

    if symbol == "wall_art":
        parts.append(
            f'<rect x="{-hw:.2f}" y="{-hd:.2f}" width="{w:.2f}" height="{d:.2f}" rx="0.8" '
            f'fill="{fill}" stroke="#6c584c" stroke-width="{sw:.2f}"/>'
        )
        parts.append(
            f'<line x1="{-hw * 0.75:.2f}" y1="0" x2="{hw * 0.75:.2f}" y2="0" '
            f'stroke="#8a7262" stroke-width="{sw_thin:.2f}"/>'
        )
        return "\n".join(parts)

    # Generic fallback symbol: clean rounded rectangle + front-edge directional indicator + short label
    parts.append(
        f'<rect x="{-hw:.2f}" y="{-hd:.2f}" width="{w:.2f}" height="{d:.2f}" rx="2" '
        f'fill="{fill}" stroke="{stroke}" stroke-width="{sw:.2f}"/>'
    )
    parts.append(
        f'<line x1="{-hw * 0.65:.2f}" y1="{-hd + 2.5:.2f}" x2="{hw * 0.65:.2f}" y2="{-hd + 2.5:.2f}" '
        f'stroke="{stroke}" stroke-width="{max(1.2, sw):.2f}"/>'
    )
    if label and min(w, d) >= 16:
        fs = max(5.5, min(9.0, min(w / max(len(label), 3) * 1.4, d * 0.35)))
        parts.append(
            f'<text x="0" y="{fs * 0.35:.2f}" text-anchor="middle" font-family="sans-serif" '
            f'font-size="{fs:.1f}" fill="#333333">{escape(label[:14])}</text>'
        )
    return "\n".join(parts)


def _schematic_symbol(
    w: float,
    d: float,
    label: str = "",
    layer: str = "floor",
    color_override: Optional[str] = None,
) -> str:
    hw, hd = 0.5 * w, 0.5 * d
    fill = color_override or SCHEMATIC_LAYER_FILLS.get(layer, "#b8d4e8")
    dash = ' stroke-dasharray="4,2"' if layer in ("rug", "ceiling") else ""
    opacity = "0.55" if layer == "rug" else "0.85"

    # Front-edge chevron pointing toward -hd (front)
    chev = min(w, d) * 0.16
    chev = max(3.0, min(8.0, chev))
    parts = [
        f'<rect x="{-hw:.2f}" y="{-hd:.2f}" width="{w:.2f}" height="{d:.2f}" '
        f'fill="{fill}" fill-opacity="{opacity}" stroke="#1f3b57" stroke-width="1.2"{dash}/>',
        f'<polyline points="{-chev:.2f},{-hd + chev + 1.5:.2f} 0,{-hd + 1.5:.2f} {chev:.2f},{-hd + chev + 1.5:.2f}" '
        f'fill="none" stroke="#1f3b57" stroke-width="1.3"/>',
    ]
    if label:
        short = label[:16]
        fs = max(5.5, min(9.5, min(w / max(len(short), 3) * 1.55, d * 0.38)))
        parts.append(
            f'<text x="0" y="{fs * 0.35:.2f}" text-anchor="middle" font-family="monospace" '
            f'font-size="{fs:.1f}" fill="#111111">{escape(short)}</text>'
        )
    return "\n".join(parts)
