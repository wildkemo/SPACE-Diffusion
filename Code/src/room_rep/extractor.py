"""Floorplan-to-per-room extraction orchestrator.

Writes `plan_manifest.json`, `README.md` (LLM furnishing instructions), read-only
`<room_id>.json` files for every room, and optional per-room `<room_id>.svg` reference
diagrams into `<output_root>/<plan_id>/`.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from room_rep.geometry import ExtractedPlanGeometry, GeometryConfig, synthesize_floorplan_geometry
from room_rep.loader import is_floorplan_json_payload, load_floorplan
from room_rep.readme import render_plan_readme

DEFAULT_OUTPUT_ROOT = Path(__file__).resolve().parents[3] / "room_plans"


@dataclass
class ExtractionConfig:
    """User-configurable parameters for per-room extraction."""

    output_root: Path = DEFAULT_OUTPUT_ROOT
    ext_wall_m: Optional[float] = None
    int_wall_m: Optional[float] = None
    railing_thickness_m: float = 0.08
    ceiling_height_m: float = 2.80
    door_height_m: float = 2.10
    window_sill_m: float = 0.90
    window_height_m: float = 1.20
    scale_factor: float = 1.0
    render_room_svgs: bool = False
    room_svg_px_per_m: float = 90.0
    write_readme: bool = True


@dataclass
class ExtractionResult:
    """Paths and synthesized data produced by extracting a single floorplan."""

    plan_id: str
    plan_dir: Path
    manifest_path: Path
    readme_path: Optional[Path] = None
    room_files: Dict[str, Path] = field(default_factory=dict)
    room_svg_files: Dict[str, Path] = field(default_factory=dict)
    geometry: Optional[ExtractedPlanGeometry] = None


def extract_floorplan_rooms(
    input_spec: Union[str, Path, Dict[str, Any]],
    config: Optional[ExtractionConfig] = None,
    plan_dir: Optional[Union[str, Path]] = None,
) -> ExtractionResult:
    """Extract a floorplan JSON/GeoJSON into per-room metric description files."""
    cfg = config if config is not None else ExtractionConfig()
    plan = load_floorplan(input_spec, scale_factor=cfg.scale_factor)

    eff_ext = cfg.ext_wall_m if cfg.ext_wall_m is not None else (plan.site.ext_wall_m or 0.20)
    eff_int = cfg.int_wall_m if cfg.int_wall_m is not None else (plan.site.int_wall_m or round(0.5 * eff_ext, 4))

    geom_cfg = GeometryConfig(
        ext_wall_m=eff_ext,
        int_wall_m=eff_int,
        railing_thickness_m=cfg.railing_thickness_m,
        ceiling_height_m=cfg.ceiling_height_m,
        door_height_m=cfg.door_height_m,
        window_sill_m=cfg.window_sill_m,
        window_height_m=cfg.window_height_m,
    )
    extracted = synthesize_floorplan_geometry(plan, config=geom_cfg)

    out_dir = Path(plan_dir) if plan_dir is not None else (Path(cfg.output_root) / extracted.plan_id)
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = out_dir / "plan_manifest.json"
    manifest_path.write_text(
        json.dumps(extracted.manifest_payload, indent=2) + "\n",
        encoding="utf-8",
    )

    room_files: Dict[str, Path] = {}
    room_svg_files: Dict[str, Path] = {}

    render_fn = None
    if cfg.render_room_svgs:
        from room_rep.svg_renderer import render_room_reference_svg

        render_fn = render_room_reference_svg

    for rid, r_payload in extracted.room_payloads.items():
        r_path = out_dir / f"{rid}.json"
        r_path.write_text(json.dumps(r_payload, indent=2) + "\n", encoding="utf-8")
        room_files[rid] = r_path

        if render_fn is not None:
            svg_path = out_dir / f"{rid}.svg"
            svg_str = render_fn(r_payload, px_per_m=cfg.room_svg_px_per_m)
            svg_path.write_text(svg_str, encoding="utf-8")
            room_svg_files[rid] = svg_path

    readme_path: Optional[Path] = None
    if cfg.write_readme:
        readme_path = out_dir / "README.md"
        readme_path.write_text(
            render_plan_readme(
                extracted,
                render_room_svgs=cfg.render_room_svgs,
                plan_dir=out_dir,
            ),
            encoding="utf-8",
        )

    return ExtractionResult(
        plan_id=extracted.plan_id,
        plan_dir=out_dir,
        manifest_path=manifest_path,
        readme_path=readme_path,
        room_files=room_files,
        room_svg_files=room_svg_files,
        geometry=extracted,
    )


def extract_directory_rooms(
    input_dir: Union[str, Path],
    config: Optional[ExtractionConfig] = None,
) -> List[ExtractionResult]:
    """Extract every valid generated floorplan JSON/GeoJSON file in a directory."""
    in_path = Path(input_dir)
    if not in_path.is_dir():
        raise NotADirectoryError(f"Input directory not found: {in_path}")

    results: List[ExtractionResult] = []
    candidates = sorted(
        p for p in in_path.iterdir()
        if p.is_file() and p.suffix.lower() in (".json", ".geojson")
    )
    for fp in candidates:
        try:
            payload = json.loads(fp.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not is_floorplan_json_payload(payload):
            continue
        results.append(extract_floorplan_rooms(fp, config=config))
    return results
