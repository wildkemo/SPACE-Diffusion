"""Standalone CLIs for per-room floorplan extraction and furnished SVG reassembly."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Optional, Sequence

from room_rep.assembler import AssemblyConfig, assemble_furnished_plan
from room_rep.extractor import (
    DEFAULT_OUTPUT_ROOT,
    ExtractionConfig,
    extract_directory_rooms,
    extract_floorplan_rooms,
)


def build_extract_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Extract a generated VectorFloorplan JSON/GeoJSON into normalized metric per-room "
            "description files in <repo_root>/room_plans/<plan_id>/ (zero PyTorch dependencies)."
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
        "--output-root",
        type=str,
        default=str(DEFAULT_OUTPUT_ROOT),
        help=f"Root folder for extracted plans (default: {DEFAULT_OUTPUT_ROOT}).",
    )
    parser.add_argument(
        "--plan-dir",
        type=str,
        default=None,
        help="Exact destination folder override when --input is a single file.",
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
        "--ceiling-height",
        type=float,
        default=2.80,
        help="Floor-to-ceiling height in meters (default: 2.80).",
    )
    parser.add_argument(
        "--window-sill",
        type=float,
        default=0.90,
        help="Default window sill height in meters (default: 0.90).",
    )
    parser.add_argument(
        "--window-height",
        type=float,
        default=1.20,
        help="Default window height in meters (default: 1.20).",
    )
    parser.add_argument(
        "--scale-factor",
        type=float,
        default=1.0,
        help="Additional coordinate multiplier applied on top of site.units normalization (default: 1.0).",
    )
    parser.add_argument(
        "--render-room-svgs",
        action="store_true",
        help="Also emit per-room local-grid reference SVGs (<room_id>.svg) for multimodal/vision LLMs.",
    )
    parser.add_argument(
        "--room-svg-px-per-m",
        type=float,
        default=90.0,
        help="Pixels per meter for per-room reference SVGs (default: 90.0).",
    )
    parser.add_argument(
        "--no-readme",
        action="store_true",
        help="Skip writing the per-plan LLM instructions README.md.",
    )
    return parser


def extract_main(argv: Optional[Sequence[str]] = None) -> None:
    parser = build_extract_parser()
    args = parser.parse_args(argv)

    in_path = Path(args.input)
    if not in_path.exists():
        raise FileNotFoundError(f"Input path not found: {in_path}")

    cfg = ExtractionConfig(
        output_root=Path(args.output_root),
        ext_wall_m=args.ext_wall,
        int_wall_m=args.int_wall,
        ceiling_height_m=args.ceiling_height,
        window_sill_m=args.window_sill,
        window_height_m=args.window_height,
        scale_factor=args.scale_factor,
        render_room_svgs=args.render_room_svgs,
        room_svg_px_per_m=args.room_svg_px_per_m,
        write_readme=not args.no_readme,
    )

    if in_path.is_file():
        res = extract_floorplan_rooms(in_path, config=cfg, plan_dir=args.plan_dir)
        print(
            f"Extracted {len(res.room_files)} room(s) for {res.plan_id!r} -> {res.plan_dir}"
        )
        if res.readme_path:
            print(f"Wrote LLM instructions -> {res.readme_path}")
        if res.room_svg_files:
            print(f"Rendered {len(res.room_svg_files)} per-room reference SVG(s).")
    else:
        results = extract_directory_rooms(in_path, config=cfg)
        print(f"Extracted {len(results)} floorplan(s) into {cfg.output_root}")
        for r in results:
            print(f"  - {r.plan_id}: {len(r.room_files)} rooms -> {r.plan_dir}")


def build_assemble_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Validate per-room <room_id>.furniture.json files against a normalized furniture "
            "catalogue and assemble the complete furnished floorplan vector SVG and 3D-ready JSON."
        )
    )
    parser.add_argument(
        "--plan-dir",
        "-p",
        type=str,
        required=True,
        help="Extracted plan folder containing plan_manifest.json, <room_id>.json, and <room_id>.furniture.json.",
    )
    cat_group = parser.add_mutually_exclusive_group(required=True)
    cat_group.add_argument(
        "--catalogue",
        "-c",
        type=str,
        default=None,
        help="Path to normalized furniture catalogue JSON conforming to catalogue.schema.json.",
    )
    cat_group.add_argument(
        "--catalogue-db",
        type=str,
        nargs="?",
        const="",
        default=None,
        help=(
            "PostgreSQL DSN for the furniture catalogue database (e.g., postgresql://user:pass@localhost:5432/resplan_furniture). "
            "Pass --catalogue-db with no value to use the DATABASE_URL environment variable."
        ),
    )
    parser.add_argument(
        "--output-svg",
        "-o",
        type=str,
        default=None,
        help="Destination SVG file path (default: <plan_dir>/furnished.svg).",
    )
    parser.add_argument(
        "--style",
        type=str,
        default="architectural",
        choices=["architectural", "schematic"],
        help="SVG visual style: 'architectural' symbols (default) or 'schematic' labeled boxes.",
    )
    parser.add_argument(
        "--px-per-m",
        type=float,
        default=60.0,
        help="Pixels per meter in the assembled SVG viewBox (default: 60.0).",
    )
    parser.add_argument(
        "--no-labels",
        action="store_true",
        help="Omit room name & area text labels from the assembled SVG.",
    )
    parser.add_argument(
        "--debug-overlays",
        action="store_true",
        help="Highlight validation errors (red) and warnings (amber) directly on the assembled SVG.",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Abort SVG/JSON output with exit code 1 if any validation error is detected.",
    )
    return parser


def assemble_main(argv: Optional[Sequence[str]] = None) -> None:
    parser = build_assemble_parser()
    args = parser.parse_args(argv)

    cfg = AssemblyConfig(
        style=args.style,
        px_per_m=args.px_per_m,
        show_labels=not args.no_labels,
        debug_overlays=args.debug_overlays,
        strict=args.strict,
        output_svg=Path(args.output_svg) if args.output_svg else None,
    )
    db_dsn: Optional[str] = None
    if args.catalogue_db is not None:
        db_dsn = args.catalogue_db.strip() or os.environ.get("DATABASE_URL", "").strip()
        if not db_dsn:
            parser.error("--catalogue-db requires a PostgreSQL DSN argument or DATABASE_URL environment variable.")

    res = assemble_furnished_plan(
        args.plan_dir,
        catalogue_or_path=args.catalogue,
        config=cfg,
        catalogue_db=db_dsn,
    )

    status = "PASSED" if res.passed else "FAILED"
    print(
        f"Validation {status} for {res.plan_id!r}: {res.total_placements} placement(s), "
        f"{res.error_count} error(s), {res.warning_count} warning(s)"
    )
    print(f"  Report -> {res.validation_report_path}")
    if res.furnished_plan_path:
        print(f"  Global JSON -> {res.furnished_plan_path}")
    if res.svg_path:
        print(f"  Vector SVG  -> {res.svg_path}")

    if cfg.strict and not res.passed:
        sys.exit(1)
