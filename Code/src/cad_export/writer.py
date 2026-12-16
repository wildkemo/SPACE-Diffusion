"""DXF document assembly, configuration, and high-level conversion functions."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Union

import ezdxf
from ezdxf import zoom
from ezdxf.document import Drawing

from cad_export.blocks import (
    draw_balcony,
    draw_closed_polygon,
    draw_door,
    draw_exterior_dimensions,
    draw_room_label,
    draw_stair,
    draw_title_block,
    draw_wall_hatch,
    draw_window,
)
from cad_export.geometry import DXF_INSUNITS, SynthesizedCadPlan, synthesize_cad_geometry
from cad_export.layers import setup_layers
from cad_export.loader import CadFloorplan, is_floorplan_json_payload, load_floorplan_json


@dataclass
class DxfExportConfig:
    """Configuration for architectural CAD DXF export."""

    units: str = "m"  # "m" | "cm" | "mm" | "ft"
    ext_wall_m: Optional[float] = None
    int_wall_m: Optional[float] = None
    scale_factor: float = 1.0
    dxf_version: str = "R2010"
    wall_hatch: bool = True
    wall_hatch_pattern: str = "ANSI31"
    include_dimensions: bool = True
    include_room_boundaries: bool = True
    include_labels: bool = True
    include_title_block: bool = True


def _configure_dimstyle(doc: Drawing, unit_scale: float, units: str) -> str:
    """Register a clean architectural dimension style scaled to the drawing units."""
    style_name = "ARCH_DIM"
    dec_places = 0 if units in ("mm", "cm") else 2
    dim_txt = 0.20 * unit_scale
    dim_asz = 0.14 * unit_scale
    overrides = {
        "dimtxt": dim_txt,
        "dimasz": dim_asz,
        "dimexe": 0.12 * unit_scale,
        "dimexo": 0.10 * unit_scale,
        "dimgap": 0.08 * unit_scale,
        "dimdec": dec_places,
        "dimdsep": ord("."),
        "dimtad": 1,  # text above dimension line
        "dimclrd": 1,
        "dimclre": 1,
        "dimclrt": 7,
    }
    if style_name in doc.dimstyles:
        ds = doc.dimstyles.get(style_name)
        for k, v in overrides.items():
            ds.dxf.set(k, v)
    else:
        doc.dimstyles.new(style_name, dxfattribs=overrides)
    return style_name


def build_dxf_document(
    plan: CadFloorplan,
    config: Optional[DxfExportConfig] = None,
) -> Drawing:
    """Build a complete, standards-compliant `ezdxf.Drawing` from a `CadFloorplan`."""
    cfg = config or DxfExportConfig()
    eff_ext_wall_m = float(
        cfg.ext_wall_m if cfg.ext_wall_m is not None else (plan.ext_wall_m if plan.ext_wall_m is not None else 0.20)
    )
    eff_int_wall_m = float(
        cfg.int_wall_m if cfg.int_wall_m is not None else (plan.int_wall_m if plan.int_wall_m is not None else 0.10)
    )
    cad: SynthesizedCadPlan = synthesize_cad_geometry(
        plan=plan,
        units=cfg.units,
        ext_wall_m=eff_ext_wall_m,
        int_wall_m=eff_int_wall_m,
        scale_factor=cfg.scale_factor,
    )

    doc = ezdxf.new(cfg.dxf_version, setup=True)
    doc.header["$INSUNITS"] = DXF_INSUNITS[cfg.units]
    doc.header["$MEASUREMENT"] = 0 if cfg.units == "ft" else 1
    doc.header["$LTSCALE"] = max(0.25 * cad.scale, 1e-3)

    setup_layers(doc)
    dimstyle = _configure_dimstyle(doc, unit_scale=cad.scale, units=cfg.units)
    msp = doc.modelspace()

    # 1. Room space boundaries (for BIM / area takeoff)
    if cfg.include_room_boundaries:
        for rg in cad.rooms:
            draw_closed_polygon(msp, rg.poly, layer="A-AREA-BDRY")

    # 2. Balconies (slab outline + inner railing)
    for bg in cad.balconies:
        draw_balcony(msp, bg, unit_scale=cad.scale)

    # 3. Cut exterior & interior double-line walls (+ optional poche hatch)
    for wp in cad.ext_wall_polys:
        draw_closed_polygon(msp, wp, layer="A-WALL-EXT")
        if cfg.wall_hatch:
            draw_wall_hatch(
                msp, wp, unit_scale=cad.scale, layer="A-WALL-PATT", pattern=cfg.wall_hatch_pattern
            )

    for wp in cad.int_wall_polys:
        draw_closed_polygon(msp, wp, layer="A-WALL-INT")
        if cfg.wall_hatch:
            draw_wall_hatch(
                msp, wp, unit_scale=cad.scale, layer="A-WALL-PATT", pattern=cfg.wall_hatch_pattern
            )

    # 4. Open-plan zone dividers (adjacency edges without partition wall)
    for p0, p1 in cad.open_plan_dividers:
        msp.add_line(
            (float(p0[0]), float(p0[1])),
            (float(p1[0]), float(p1[1])),
            dxfattribs={"layer": "A-AREA-OPEN"},
        )

    # 5. Stair treads and UP direction arrows
    for stair in cad.stairs:
        draw_stair(msp, stair, unit_scale=cad.scale)

    # 6. Doors (jambs + leaf + 90-degree swing arcs) and windows (sill + twin glazing)
    for frame in cad.openings:
        if frame.type in ("door", "front_door"):
            draw_door(msp, frame)
        elif frame.type == "window":
            draw_window(msp, frame)

    # 7. Room labels & area annotations
    if cfg.include_labels:
        for rg in cad.rooms:
            draw_room_label(msp, rg, units=cfg.units, unit_scale=cad.scale)
        for bg in cad.balconies:
            draw_room_label(msp, bg, units=cfg.units, unit_scale=cad.scale)

    all_polys = [rg.poly for rg in cad.rooms] + [bg.poly for bg in cad.balconies]
    if cad.ext_wall_polys:
        all_polys.extend(cad.ext_wall_polys)

    # 8. Exterior architectural dimensions
    if cfg.include_dimensions:
        draw_exterior_dimensions(
            msp,
            bnd_poly=cad.boundary_poly,
            all_polys=all_polys,
            unit_scale=cad.scale,
            dimstyle=dimstyle,
        )

    # 9. Title & area summary block
    if cfg.include_title_block:
        draw_title_block(
            msp=msp,
            plan_id=cad.plan_id,
            interior_area_sqm=cad.interior_area_sqm,
            balcony_area_sqm=cad.balcony_area_sqm,
            units=cfg.units,
            unit_scale=cad.scale,
            all_polys=all_polys,
        )

    zoom.extents(msp)
    return doc


def render_dxf_preview_png(
    doc: Drawing,
    preview_path: Union[str, Path],
    dpi: int = 180,
) -> Path:
    """Render an `ezdxf.Drawing` to a quick raster PNG preview via `ezdxf.addons.drawing`."""
    from ezdxf.addons.drawing import matplotlib as dxf_mpl

    out_p = Path(preview_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    dxf_mpl.qsave(doc.modelspace(), str(out_p), dpi=dpi, bg="#FFFFFF")
    return out_p


def convert_json_to_dxf(
    input_path: Union[str, Path],
    output_path: Optional[Union[str, Path]] = None,
    config: Optional[DxfExportConfig] = None,
    preview_png: bool = False,
) -> Path:
    """Convert a single generated floorplan JSON/GeoJSON file to a CAD-ready `.dxf` file."""
    in_p = Path(input_path)
    plan = load_floorplan_json(in_p)
    doc = build_dxf_document(plan, config=config)

    out_p = Path(output_path) if output_path is not None else in_p.with_suffix(".dxf")
    out_p.parent.mkdir(parents=True, exist_ok=True)
    doc.saveas(str(out_p))

    if preview_png:
        render_dxf_preview_png(doc, out_p.with_suffix(".preview.png"))

    return out_p


def convert_directory_to_dxf(
    input_dir: Union[str, Path],
    output_dir: Union[str, Path],
    config: Optional[DxfExportConfig] = None,
    preview_png: bool = False,
) -> List[Path]:
    """Batch-convert all floorplan JSON/GeoJSON files in `input_dir` into `output_dir`.

    Automatically skips non-floorplan JSON files such as `summary.json`.
    """
    import json

    in_d = Path(input_dir)
    out_d = Path(output_dir)
    out_d.mkdir(parents=True, exist_ok=True)

    written: List[Path] = []
    candidates = sorted(
        p for p in in_d.iterdir() if p.is_file() and p.suffix.lower() in (".json", ".geojson")
    )
    for fp in candidates:
        try:
            payload = json.loads(fp.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not is_floorplan_json_payload(payload):
            continue
        out_p = out_d / f"{fp.stem}.dxf"
        convert_json_to_dxf(fp, out_p, config=config, preview_png=preview_png)
        written.append(out_p)
    return written
