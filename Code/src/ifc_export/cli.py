"""Standalone CLI for converting generated floorplan JSON files into 3D IFC4 BIM files."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional, Sequence

from ifc_export.builder import IfcExportConfig, convert_directory_to_ifc, convert_json_to_ifc


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Standalone 3D BIM IFC4 converter for generated floorplan JSON/GeoJSON files "
            "(powered by IfcOpenShell, zero PyTorch/condiffplan/ezdxf dependencies)."
        )
    )
    parser.add_argument(
        "--input",
        "-i",
        type=str,
        required=True,
        help="Path to a generated floorplan .json/.geojson file, or a directory of them.",
    )
    parser.add_argument(
        "--output",
        "-o",
        type=str,
        default=None,
        help="Destination .ifc file path (when --input is a single file).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Destination directory for .ifc file(s) (default: outputs/ifc when --input is a directory).",
    )
    parser.add_argument(
        "--units",
        type=str,
        default="m",
        choices=["m", "cm", "mm", "ft"],
        help="Target IFC project length units (default: m).",
    )
    parser.add_argument(
        "--wall-height",
        type=float,
        default=2.80,
        help="Floor-to-ceiling wall height in meters (default: 2.80).",
    )
    parser.add_argument(
        "--slab-thickness",
        type=float,
        default=0.20,
        help="Floor/balcony/ceiling slab thickness in meters (default: 0.20).",
    )
    parser.add_argument(
        "--ext-wall",
        type=float,
        default=None,
        help="Exterior wall thickness in meters (default: JSON site.ext_wall_m or 0.20).",
    )
    parser.add_argument(
        "--int-wall",
        type=float,
        default=None,
        help="Interior partition wall thickness in meters (default: JSON site.int_wall_m or 0.10).",
    )
    parser.add_argument(
        "--door-height",
        type=float,
        default=2.10,
        help="Door opening height in meters (default: 2.10).",
    )
    parser.add_argument(
        "--window-sill",
        type=float,
        default=0.90,
        help="Window sill height above floor in meters (default: 0.90).",
    )
    parser.add_argument(
        "--window-height",
        type=float,
        default=1.20,
        help="Window opening height in meters (default: 1.20).",
    )
    parser.add_argument(
        "--railing-height",
        type=float,
        default=1.05,
        help="Balcony guardrail height in meters (default: 1.05).",
    )
    parser.add_argument(
        "--scale-factor",
        type=float,
        default=1.0,
        help="Pre-scale factor to convert input coordinates to meters (default: 1.0).",
    )
    parser.add_argument(
        "--storey-name",
        type=str,
        default="Ground Floor",
        help="Name of the IfcBuildingStorey (default: 'Ground Floor').",
    )
    parser.add_argument(
        "--elevation",
        type=float,
        default=0.0,
        help="Storey elevation in meters (default: 0.0).",
    )
    parser.add_argument(
        "--include-ceiling",
        action="store_true",
        help="Add an upper ceiling/roof IfcSlab on top of the walls.",
    )
    parser.add_argument("--no-spaces", action="store_true", help="Omit IfcSpace room volumes.")
    parser.add_argument("--no-railings", action="store_true", help="Omit balcony/stair IfcRailing guardrails.")
    parser.add_argument("--no-stairs", action="store_true", help="Omit 3D IfcStair/IfcStairFlight elements.")
    parser.add_argument("--no-floor-finishes", action="store_true", help="Omit per-room IfcCovering floor finishes.")
    parser.add_argument("--no-space-boundaries", action="store_true", help="Omit 1st-level IfcRelSpaceBoundary links.")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)

    in_path = Path(args.input)
    if not in_path.exists():
        raise FileNotFoundError(f"Input path not found: {in_path}")

    cfg = IfcExportConfig(
        units=args.units,
        wall_height_m=args.wall_height,
        slab_thickness_m=args.slab_thickness,
        ext_wall_m=args.ext_wall,
        int_wall_m=args.int_wall,
        door_height_m=args.door_height,
        window_sill_m=args.window_sill,
        window_height_m=args.window_height,
        railing_height_m=args.railing_height,
        scale_factor=args.scale_factor,
        storey_name=args.storey_name,
        elevation_m=args.elevation,
        include_ceiling=args.include_ceiling,
        include_spaces=not args.no_spaces,
        include_railings=not args.no_railings,
        include_stairs=not args.no_stairs,
        include_floor_finishes=not args.no_floor_finishes,
        include_space_boundaries=not args.no_space_boundaries,
    )

    if in_path.is_file():
        if args.output is not None:
            out_file = Path(args.output)
        elif args.output_dir is not None:
            out_file = Path(args.output_dir) / f"{in_path.stem}.ifc"
        else:
            out_file = in_path.with_suffix(".ifc")
        written = convert_json_to_ifc(in_path, out_file, config=cfg)
        print(f"Exported BIM IFC4 -> {written} (units={cfg.units}, height={cfg.wall_height_m}m)")
    else:
        out_dir = Path(args.output_dir) if args.output_dir else Path("outputs/ifc")
        written_list = convert_directory_to_ifc(in_path, out_dir, config=cfg)
        print(
            f"Exported {len(written_list)} BIM IFC4 file(s) to {out_dir} "
            f"(units={cfg.units}, height={cfg.wall_height_m}m)"
        )
        for p in written_list:
            print(f"  - {p}")


if __name__ == "__main__":
    main()
