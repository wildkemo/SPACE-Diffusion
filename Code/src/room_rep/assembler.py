"""Reassembly orchestrator: combine per-room descriptions + LLM furniture files -> SVG & 3D-ready JSON."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from room_rep.catalogue import FurnitureCatalogue, load_catalogue, load_catalogue_from_db
from room_rep.finishes import (
    DEFAULT_AMBIENTCG_INDEX,
    build_hydrated_room_finishes,
    collect_referenced_material_ids,
    load_surface_materials_lookup,
    validate_finishes_schema,
)
from room_rep.resolver import ResolutionIssue, ResolvedPlacement
from room_rep.svg_renderer import render_furnished_floorplan_svg
from room_rep.validator import RoomValidationResult, validate_room_placements


@dataclass
class AssemblyConfig:
    """Configuration options for reassembling a furnished floorplan."""

    style: str = "architectural"  # "architectural" | "schematic"
    px_per_m: float = 60.0
    show_labels: bool = True
    debug_overlays: bool = False
    strict: bool = False
    output_svg: Optional[Path] = None


@dataclass
class AssemblyResult:
    """Outputs and validation summary produced by `assemble_furnished_plan`."""

    plan_id: str
    plan_dir: Path
    validation_report_path: Path
    furnished_plan_path: Optional[Path]
    svg_path: Optional[Path]
    passed: bool
    error_count: int
    warning_count: int
    total_placements: int
    validation_report: Dict[str, Any]


def _is_postgres_dsn(val: Any) -> bool:
    return isinstance(val, str) and (val.startswith("postgresql://") or val.startswith("postgres://"))


def _collect_referenced_catalogue_ids(pdir: Path, manifest: Dict[str, Any]) -> List[str]:
    """Scan all `<room_id>.furniture.json` files to collect unique referenced `catalogue_id`s."""
    ids: List[str] = []
    seen: set[str] = set()
    for rm_entry in manifest.get("rooms") or ():
        rid = str(rm_entry["room_id"])
        furn_path = pdir / str(rm_entry.get("furniture_file") or f"{rid}.furniture.json")
        if not furn_path.exists():
            continue
        try:
            payload = json.loads(furn_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        for pl in (payload.get("placements") or ()) if isinstance(payload, dict) else ():
            if isinstance(pl, dict):
                cid = str(pl.get("catalogue_id") or "").strip()
                if cid and cid not in seen:
                    seen.add(cid)
                    ids.append(cid)
    return ids


def assemble_furnished_plan(
    plan_dir: Union[str, Path],
    catalogue_or_path: Optional[Union[str, Path, Dict[str, Any], FurnitureCatalogue]] = None,
    config: Optional[AssemblyConfig] = None,
    catalogue_db: Optional[str] = None,
) -> AssemblyResult:
    """Validate per-room `<room_id>.furniture.json` files and assemble `furnished.svg` + `furnished_plan.json`."""
    cfg = config if config is not None else AssemblyConfig()
    if cfg.style not in ("architectural", "schematic"):
        raise ValueError(f"Unsupported SVG style {cfg.style!r}; expected 'architectural' or 'schematic'.")

    pdir = Path(plan_dir)
    manifest_path = pdir / "plan_manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"plan_manifest.json not found in {pdir}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    plan_id = str(manifest.get("plan_id") or pdir.name)

    db_dsn = catalogue_db
    if db_dsn is None and _is_postgres_dsn(catalogue_or_path):
        db_dsn = str(catalogue_or_path)

    if db_dsn is not None:
        ref_ids = _collect_referenced_catalogue_ids(pdir, manifest)
        catalogue = load_catalogue_from_db(db_dsn, catalogue_ids=ref_ids)
    elif catalogue_or_path is None:
        raise ValueError("Provide either 'catalogue_or_path' (JSON/dict/FurnitureCatalogue) or 'catalogue_db' (PostgreSQL DSN).")
    elif isinstance(catalogue_or_path, FurnitureCatalogue):
        catalogue = catalogue_or_path
    else:
        catalogue = load_catalogue(catalogue_or_path)

    placements_by_room: Dict[str, List[ResolvedPlacement]] = {}
    validation_by_room: Dict[str, RoomValidationResult] = {}
    raw_finishes_by_room: Dict[str, Dict[str, Any]] = {}
    room_payloads_by_id: Dict[str, Dict[str, Any]] = {}

    # Pre-load optional `<room_id>.finishes.json` files to collect referenced ambientCG material_ids
    for rm_entry in manifest.get("rooms") or ():
        rid = str(rm_entry["room_id"])
        fin_path = pdir / str(rm_entry.get("finishes_file") or f"{rid}.finishes.json")
        if fin_path.is_file():
            try:
                fin_payload = json.loads(fin_path.read_text(encoding="utf-8"))
                if isinstance(fin_payload, dict):
                    raw_finishes_by_room[rid] = fin_payload
                else:
                    raw_finishes_by_room[rid] = {
                        "__json_error__": f"Root finishes payload must be a JSON object, got {type(fin_payload).__name__}."
                    }
            except json.JSONDecodeError as exc:
                raw_finishes_by_room[rid] = {"__json_error__": str(exc)}

    ref_mat_ids = collect_referenced_material_ids(
        p for p in raw_finishes_by_room.values() if "__json_error__" not in p
    )
    has_material_catalog = bool(db_dsn or DEFAULT_AMBIENTCG_INDEX.is_file())
    material_lookup = (
        load_surface_materials_lookup(ref_mat_ids, db_dsn=db_dsn)
        if ref_mat_ids
        else {}
    )
    hydrated_finishes_by_room: Dict[str, Dict[str, Any]] = {}

    for rm_entry in manifest.get("rooms") or ():
        rid = str(rm_entry["room_id"])
        desc_path = pdir / str(rm_entry.get("description_file") or f"{rid}.json")
        furn_path = pdir / str(rm_entry.get("furniture_file") or f"{rid}.furniture.json")

        if not desc_path.exists():
            raise FileNotFoundError(f"Room description file missing: {desc_path}")
        room_payload = json.loads(desc_path.read_text(encoding="utf-8"))
        room_payloads_by_id[rid] = room_payload

        if not furn_path.exists():
            vres = RoomValidationResult(room_id=rid, has_furniture_file=False)
        else:
            try:
                furn_payload = json.loads(furn_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError as exc:
                vres = RoomValidationResult(
                    room_id=rid,
                    has_furniture_file=True,
                    issues=[
                        ResolutionIssue(
                            severity="error",
                            code="schema_error",
                            instance_id=None,
                            message=f"Invalid JSON in {furn_path.name}: {exc}",
                        )
                    ],
                )
            else:
                vres = validate_room_placements(room_payload, furn_payload, catalogue)

        # Validate & hydrate optional `<room_id>.finishes.json`
        if rid in raw_finishes_by_room:
            fin_payload = raw_finishes_by_room[rid]
            if "__json_error__" in fin_payload:
                vres.issues.append(
                    ResolutionIssue(
                        severity="error",
                        code="finishes_schema_error",
                        instance_id=None,
                        message=f"Invalid JSON in {rid}.finishes.json: {fin_payload['__json_error__']}",
                    )
                )
            else:
                wall_ids = [str(w["id"]) for w in (room_payload.get("walls") or ()) if isinstance(w, dict) and w.get("id")]
                fin_issues = validate_finishes_schema(
                    fin_payload,
                    expected_room_id=rid,
                    valid_wall_ids=wall_ids,
                    known_materials=material_lookup if has_material_catalog else None,
                )
                vres.issues.extend(fin_issues)
                hydrated_finishes_by_room[rid] = build_hydrated_room_finishes(
                    room_payload, fin_payload, material_lookup
                )

        validation_by_room[rid] = vres
        placements_by_room[rid] = vres.resolved_placements

    total_errors = sum(v.error_count for v in validation_by_room.values())
    total_warnings = sum(v.warning_count for v in validation_by_room.values())
    total_placements = sum(len(v.resolved_placements) for v in validation_by_room.values())
    passed = total_errors == 0

    validation_report: Dict[str, Any] = {
        "schema_version": "1.0",
        "plan_id": plan_id,
        "catalogue_source": catalogue.source_dataset,
        "passed": passed,
        "error_count": total_errors,
        "warning_count": total_warnings,
        "total_placements": total_placements,
        "rooms_furnished": sum(1 for v in validation_by_room.values() if v.has_furniture_file),
        "rooms_total": len(validation_by_room),
        "rooms": {rid: vres.to_dict() for rid, vres in validation_by_room.items()},
    }

    report_path = pdir / "validation_report.json"
    report_path.write_text(json.dumps(validation_report, indent=2) + "\n", encoding="utf-8")

    if cfg.strict and not passed:
        return AssemblyResult(
            plan_id=plan_id,
            plan_dir=pdir,
            validation_report_path=report_path,
            furnished_plan_path=None,
            svg_path=None,
            passed=False,
            error_count=total_errors,
            warning_count=total_warnings,
            total_placements=total_placements,
            validation_report=validation_report,
        )

    # Write unified 3D-ready global `furnished_plan.json`
    all_world_furniture: List[Dict[str, Any]] = []
    for rid, plist in placements_by_room.items():
        for p in plist:
            all_world_furniture.append(p.to_world_dict())

    furnished_plan_payload: Dict[str, Any] = {
        "schema_version": "1.0",
        "plan_id": plan_id,
        "units": "m",
        "axes": manifest.get("axes", "+X = East, +Y = North"),
        "rotation_convention": manifest.get(
            "rotation_convention",
            "0=North(+Y), 90=East(+X), 180=South(-Y), 270=West(-X)",
        ),
        "catalogue_source": catalogue.source_dataset,
        "geometry_config": manifest.get("geometry_config", {}),
        "site": manifest.get("site", {}),
        "total_net_area_sqm": manifest.get("total_net_area_sqm", 0.0),
        "total_balcony_area_sqm": manifest.get("total_balcony_area_sqm", 0.0),
        "boundary_polygon": manifest.get("boundary_polygon", []),
        "rooms": manifest.get("rooms", []),
        "openings": manifest.get("openings", []),
        "edges": manifest.get("edges", []),
        "furniture": all_world_furniture,
        "surface_finishes": hydrated_finishes_by_room,
        "validation_summary": {
            "passed": passed,
            "error_count": total_errors,
            "warning_count": total_warnings,
        },
    }
    furnished_plan_path = pdir / "furnished_plan.json"
    furnished_plan_path.write_text(
        json.dumps(furnished_plan_payload, indent=2) + "\n",
        encoding="utf-8",
    )

    # Render standalone vector SVG
    svg_str = render_furnished_floorplan_svg(
        manifest=manifest,
        placements_by_room=placements_by_room,
        validation_by_room=validation_by_room,
        style=cfg.style,
        px_per_m=cfg.px_per_m,
        show_labels=cfg.show_labels,
        debug_overlays=cfg.debug_overlays,
    )
    svg_path = Path(cfg.output_svg) if cfg.output_svg is not None else (pdir / "furnished.svg")
    svg_path.parent.mkdir(parents=True, exist_ok=True)
    svg_path.write_text(svg_str, encoding="utf-8")

    return AssemblyResult(
        plan_id=plan_id,
        plan_dir=pdir,
        validation_report_path=report_path,
        furnished_plan_path=furnished_plan_path,
        svg_path=svg_path,
        passed=passed,
        error_count=total_errors,
        warning_count=total_warnings,
        total_placements=total_placements,
        validation_report=validation_report,
    )
