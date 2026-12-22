"""Command-line interface for exporting furnished 3D floorplans to 3ds Max–ready glTF 2.0 (`.glb` / `.gltf`)."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional, Sequence

from glb_export.builder import GlbExportConfig, export_furnished_glb
from viewer_3d.furniture import DEFAULT_AMBIENTCG_DIR, DEFAULT_GLB_CACHE_DIR


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="export_glb.py",
        description="Export a furnished ResPlan floorplan to a 3ds Max-ready glTF 2.0 (.glb or unpacked .gltf + textures/).",
    )
    p.add_argument(
        "input",
        type=str,
        help="Path to furnished_plan.json, a plan directory containing furnished_plan.json, or a raw floorplan JSON.",
    )
    p.add_argument(
        "-o",
        "--output",
        type=str,
        default=None,
        help="Output .glb (or .gltf with --unpacked) path. Defaults to <plan_dir>/<plan_id>.glb.",
    )
    p.add_argument(
        "--furnished",
        type=str,
        default=None,
        help="Optional explicit path to furnished_plan.json when input is a raw floorplan JSON.",
    )
    p.add_argument(
        "--unpacked",
        action="store_true",
        help="Write unpacked .gltf + .bin + textures/ folder instead of a single binary .glb.",
    )
    p.add_argument("--no-roof", action="store_true", help="Exclude roof slab and interior ceilings.")
    p.add_argument("--no-furniture", action="store_true", help="Exclude 3D furniture meshes.")
    p.add_argument("--no-baseboards", action="store_true", help="Exclude wall skirting/baseboards.")
    p.add_argument(
        "--door-angle",
        type=float,
        default=35.0,
        help="Door leaf opening angle in degrees (0 = closed, 35 = ArchViz ajar; default: 35).",
    )
    p.add_argument(
        "--furniture-tex-size",
        type=int,
        default=512,
        help="Max texture resolution for embedded furniture GLBs (0 = original full resolution; default: 512).",
    )
    p.add_argument(
        "--ambientcg-dir",
        type=str,
        default=str(DEFAULT_AMBIENTCG_DIR),
        help="Path to downloaded ambientCG PBR textures folder (default: assets/ambientcg).",
    )
    p.add_argument(
        "--no-glb-cache",
        action="store_true",
        help="Disable disk cache for optimized furniture GLBs.",
    )
    return p


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = build_parser().parse_args(argv)
    cfg = GlbExportConfig(
        include_roof=not args.no_roof,
        include_furniture=not args.no_furniture,
        include_baseboards=not args.no_baseboards,
        door_angle_deg=float(args.door_angle),
        unpacked=bool(args.unpacked),
        furniture_tex_size=int(args.furniture_tex_size),
        ambientcg_dir=Path(args.ambientcg_dir).resolve(),
        glb_cache_dir=None if args.no_glb_cache else DEFAULT_GLB_CACHE_DIR,
    )
    res = export_furnished_glb(
        args.input,
        output_path=args.output,
        furnished_path=args.furnished,
        config=cfg,
    )
    mb = res.bytes_written / (1024.0 * 1024.0)
    mode = "Unpacked glTF + textures/" if res.unpacked else "Binary GLB"
    print(f"Exported {mode}: {res.output_path} ({mb:.2f} MB)")
    print(
        f"  Rooms: {res.num_rooms} | Walls: {res.num_walls} | Openings: {res.num_openings} | "
        f"Wall Finishes: {res.num_wall_cladding_panels}"
    )
    print(
        f"  Furniture: {res.num_furniture_instances} instances ({res.num_unique_furniture_assets} unique shared meshes) | "
        f"Materials: {res.num_materials} | Textures: {res.num_textures}"
    )
    if res.unpacked and res.extra_files:
        print(f"  External files written: {len(res.extra_files)} (.bin + textures/)")


if __name__ == "__main__":
    main()
