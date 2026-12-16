"""Standalone CLI for converting generated floorplan JSON files into CAD-ready DXF."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional, Sequence

from cad_export.writer import DxfExportConfig, convert_directory_to_dxf, convert_json_to_dxf


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Standalone architectural CAD DXF converter for generated floorplan JSON/GeoJSON files "
            "(zero PyTorch or training/inference dependencies)."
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
        help="Destination .dxf file path (when --input is a single file).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Destination directory for .dxf file(s) (default: outputs/dxf when --input is a directory).",
    )
    parser.add_argument(
        "--units",
        type=str,
        default="m",
        choices=["m", "cm", "mm", "ft"],
        help="Target CAD units and DXF $INSUNITS header (default: m).",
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
        "--scale-factor",
        type=float,
        default=1.0,
        help="Pre-scale factor to convert input coordinates to meters (default: 1.0).",
    )
    parser.add_argument(
        "--dxf-version",
        type=str,
        default="R2010",
        help="AutoCAD DXF format version (default: R2010).",
    )
    parser.add_argument(
        "--hatch-pattern",
        type=str,
        default="ANSI31",
        help="Wall poche hatch pattern name or 'SOLID' (default: ANSI31).",
    )
    parser.add_argument("--no-wall-hatch", action="store_true", help="Disable wall section hatch fill.")
    parser.add_argument("--no-dimensions", action="store_true", help="Disable exterior CAD dimensions.")
    parser.add_argument(
        "--no-room-boundaries",
        action="store_true",
        help="Omit closed room space polylines on A-AREA-BDRY.",
    )
    parser.add_argument("--no-labels", action="store_true", help="Omit room name & area MTEXT labels.")
    parser.add_argument("--no-title-block", action="store_true", help="Omit bottom title & area summary.")
    parser.add_argument(
        "--preview-png",
        action="store_true",
        help="Also render a raster .preview.png alongside each exported .dxf for quick inspection.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)

    in_path = Path(args.input)
    if not in_path.exists():
        raise FileNotFoundError(f"Input path not found: {in_path}")

    cfg = DxfExportConfig(
        units=args.units,
        ext_wall_m=args.ext_wall,
        int_wall_m=args.int_wall,
        scale_factor=args.scale_factor,
        dxf_version=args.dxf_version,
        wall_hatch=not args.no_wall_hatch,
        wall_hatch_pattern=args.hatch_pattern,
        include_dimensions=not args.no_dimensions,
        include_room_boundaries=not args.no_room_boundaries,
        include_labels=not args.no_labels,
        include_title_block=not args.no_title_block,
    )

    if in_path.is_file():
        if args.output is not None:
            out_file = Path(args.output)
        elif args.output_dir is not None:
            out_file = Path(args.output_dir) / f"{in_path.stem}.dxf"
        else:
            out_file = in_path.with_suffix(".dxf")
        written = convert_json_to_dxf(in_path, out_file, config=cfg, preview_png=args.preview_png)
        print(f"Exported CAD DXF -> {written} (units={cfg.units}, version={cfg.dxf_version})")
    else:
        out_dir = Path(args.output_dir) if args.output_dir else Path("outputs/dxf")
        written_list = convert_directory_to_dxf(
            in_path, out_dir, config=cfg, preview_png=args.preview_png
        )
        print(
            f"Exported {len(written_list)} CAD DXF file(s) to {out_dir} "
            f"(units={cfg.units}, version={cfg.dxf_version})"
        )
        for p in written_list:
            print(f"  - {p}")


if __name__ == "__main__":
    main()
