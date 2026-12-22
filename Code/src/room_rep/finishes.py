"""Schema validation, material hydration, and world-wall mapping for `<room_id>.finishes.json`."""

from __future__ import annotations

import copy
import json
import math
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

from room_rep.resolver import ResolutionIssue

_REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_AMBIENTCG_INDEX = _REPO_ROOT / "assets" / "ambientcg" / "index.json"

VALID_PROCEDURAL_FINISH_TYPES = frozenset(
    {
        "paint",
        "limewash",
        "venetian_plaster",
        "wood_slats",
        "wainscoting",
        "wallpaper_stripes",
        "wallpaper_herringbone",
        "wallpaper_geometric",
        "wallpaper_botanical",
        "wallpaper_grasscloth",
        "wallpaper_damask",
        "wallpaper_terrazzo",
    }
)
VALID_SHEENS = frozenset({"matte", "eggshell", "satin", "semi_gloss"})
_HEX_COLOR_RE = re.compile(r"^#[0-9A-Fa-f]{6}$")

_ALLOWED_TOP_KEYS = frozenset({"room_id", "notes", "walls", "floor", "ceiling"})
_ALLOWED_WALLS_KEYS = frozenset({"default", "overrides"})
_ALLOWED_PROCEDURAL_KEYS = frozenset(
    {"source", "finish_type", "color", "accent_color", "sheen", "roughness", "tile_scale_m"}
)
_ALLOWED_AMBIENTCG_KEYS = frozenset(
    {"source", "material_id", "tint", "roughness_scale", "tile_scale_m", "rotation_deg"}
)


def _is_finite_num(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def validate_finish_spec(
    spec: Any,
    context_label: str,
    *,
    known_materials: Optional[Dict[str, Dict[str, Any]]] = None,
) -> List[ResolutionIssue]:
    """Validate a single procedural or ambientCG finishSpec dictionary."""
    issues: List[ResolutionIssue] = []

    def _err(code: str, msg: str, **details: Any) -> None:
        issues.append(
            ResolutionIssue(
                severity="error",
                code=code,
                instance_id=context_label,
                message=msg,
                details=details,
            )
        )

    if not isinstance(spec, dict):
        _err("finishes_schema_error", f"{context_label} must be a JSON object.")
        return issues

    src = spec.get("source")
    if src == "procedural":
        extra = set(spec.keys()) - _ALLOWED_PROCEDURAL_KEYS
        if extra:
            _err("finishes_schema_error", f"{context_label} has unexpected keys: {sorted(extra)}")
        ftype = spec.get("finish_type")
        if not isinstance(ftype, str) or ftype not in VALID_PROCEDURAL_FINISH_TYPES:
            _err(
                "finishes_schema_error",
                f"{context_label}.finish_type {ftype!r} is invalid; expected one of {sorted(VALID_PROCEDURAL_FINISH_TYPES)}.",
            )
        color = spec.get("color")
        if not isinstance(color, str) or not _HEX_COLOR_RE.match(color):
            _err("finishes_schema_error", f"{context_label}.color must be a #RRGGBB hex string, got {color!r}.")
        if "accent_color" in spec and spec["accent_color"] is not None:
            ac = spec["accent_color"]
            if not isinstance(ac, str) or not _HEX_COLOR_RE.match(ac):
                _err("finishes_schema_error", f"{context_label}.accent_color must be a #RRGGBB hex string.")
        if "sheen" in spec and spec["sheen"] is not None:
            if spec["sheen"] not in VALID_SHEENS:
                _err("finishes_schema_error", f"{context_label}.sheen must be one of {sorted(VALID_SHEENS)}.")
        if "roughness" in spec and spec["roughness"] is not None:
            if not _is_finite_num(spec["roughness"]) or not (0.05 <= float(spec["roughness"]) <= 1.0):
                _err("finishes_schema_error", f"{context_label}.roughness must be in [0.05, 1.0].")
        if "tile_scale_m" in spec and spec["tile_scale_m"] is not None:
            if not _is_finite_num(spec["tile_scale_m"]) or not (0.0 < float(spec["tile_scale_m"]) <= 10.0):
                _err("finishes_schema_error", f"{context_label}.tile_scale_m must be in (0, 10].")
        return issues

    if src == "ambientcg":
        extra = set(spec.keys()) - _ALLOWED_AMBIENTCG_KEYS
        if extra:
            _err("finishes_schema_error", f"{context_label} has unexpected keys: {sorted(extra)}")
        mid = spec.get("material_id")
        if not isinstance(mid, str) or not mid.strip():
            _err("finishes_schema_error", f"{context_label}.material_id must be a non-empty string.")
        elif known_materials is not None and mid not in known_materials:
            _err(
                "unknown_surface_material_id",
                f"{context_label} references unknown material_id {mid!r}.",
                material_id=mid,
            )
        if "tint" in spec and spec["tint"] is not None:
            if not isinstance(spec["tint"], str) or not _HEX_COLOR_RE.match(spec["tint"]):
                _err("finishes_schema_error", f"{context_label}.tint must be a #RRGGBB hex string.")
        if "roughness_scale" in spec and spec["roughness_scale"] is not None:
            if not _is_finite_num(spec["roughness_scale"]) or not (0.1 <= float(spec["roughness_scale"]) <= 2.0):
                _err("finishes_schema_error", f"{context_label}.roughness_scale must be in [0.1, 2.0].")
        if "tile_scale_m" in spec and spec["tile_scale_m"] is not None:
            if not _is_finite_num(spec["tile_scale_m"]) or not (0.0 < float(spec["tile_scale_m"]) <= 10.0):
                _err("finishes_schema_error", f"{context_label}.tile_scale_m must be in (0, 10].")
        if "rotation_deg" in spec and spec["rotation_deg"] is not None:
            if not _is_finite_num(spec["rotation_deg"]):
                _err("finishes_schema_error", f"{context_label}.rotation_deg must be a finite number.")
        return issues

    _err("finishes_schema_error", f"{context_label}.source must be 'procedural' or 'ambientcg', got {src!r}.")
    return issues


def validate_finishes_schema(
    finishes_payload: Any,
    expected_room_id: Optional[str] = None,
    *,
    valid_wall_ids: Optional[Iterable[str]] = None,
    known_materials: Optional[Dict[str, Dict[str, Any]]] = None,
) -> List[ResolutionIssue]:
    """Validate a `<room_id>.finishes.json` payload strictly against `surface_finishes.schema.json`."""
    issues: List[ResolutionIssue] = []

    def _err(code: str, msg: str, inst: Optional[str] = None) -> None:
        issues.append(ResolutionIssue(severity="error", code=code, instance_id=inst, message=msg))

    if not isinstance(finishes_payload, dict):
        _err("finishes_schema_error", "Root finishes payload must be a JSON object.")
        return issues

    extra_top = set(finishes_payload.keys()) - _ALLOWED_TOP_KEYS
    if extra_top:
        _err("finishes_schema_error", f"Unexpected top-level properties in finishes file: {sorted(extra_top)}")

    rid = finishes_payload.get("room_id")
    if not isinstance(rid, str) or not rid.strip():
        _err("finishes_schema_error", "Missing or invalid non-empty string 'room_id' in finishes file.")
    elif expected_room_id is not None and rid != expected_room_id:
        _err(
            "finishes_schema_error",
            f"Finishes room_id {rid!r} does not match expected room {expected_room_id!r}.",
        )

    if "notes" in finishes_payload and finishes_payload["notes"] is not None:
        if not isinstance(finishes_payload["notes"], str):
            _err("finishes_schema_error", "Optional 'notes' in finishes file must be a string.")

    wall_id_set = set(valid_wall_ids) if valid_wall_ids is not None else None

    if "walls" in finishes_payload and finishes_payload["walls"] is not None:
        walls_obj = finishes_payload["walls"]
        if not isinstance(walls_obj, dict):
            _err("finishes_schema_error", "'walls' must be a JSON object.")
        else:
            extra_w = set(walls_obj.keys()) - _ALLOWED_WALLS_KEYS
            if extra_w:
                _err("finishes_schema_error", f"'walls' has unexpected keys: {sorted(extra_w)}")
            if "default" in walls_obj and walls_obj["default"] is not None:
                issues.extend(
                    validate_finish_spec(walls_obj["default"], "walls.default", known_materials=known_materials)
                )
            if "overrides" in walls_obj and walls_obj["overrides"] is not None:
                ov = walls_obj["overrides"]
                if not isinstance(ov, dict):
                    _err("finishes_schema_error", "'walls.overrides' must be an object mapping wall_id -> finishSpec.")
                else:
                    for wid, fspec in ov.items():
                        if wall_id_set is not None and wid not in wall_id_set:
                            _err(
                                "invalid_wall_id",
                                f"walls.overrides references unknown wall_id {wid!r} (available: {sorted(wall_id_set)}).",
                                inst=f"walls.overrides.{wid}",
                            )
                        issues.extend(
                            validate_finish_spec(fspec, f"walls.overrides.{wid}", known_materials=known_materials)
                        )

    if "floor" in finishes_payload and finishes_payload["floor"] is not None:
        issues.extend(validate_finish_spec(finishes_payload["floor"], "floor", known_materials=known_materials))

    if "ceiling" in finishes_payload and finishes_payload["ceiling"] is not None:
        issues.extend(validate_finish_spec(finishes_payload["ceiling"], "ceiling", known_materials=known_materials))

    return issues


def collect_referenced_material_ids(finishes_payloads: Iterable[Dict[str, Any]]) -> List[str]:
    """Collect unique `ambientcg` `material_id` values referenced across all room finishes files."""
    seen: set[str] = set()
    out: List[str] = []

    def _visit(spec: Any) -> None:
        if isinstance(spec, dict) and spec.get("source") == "ambientcg":
            mid = str(spec.get("material_id") or "").strip()
            if mid and mid not in seen:
                seen.add(mid)
                out.append(mid)

    for fp in finishes_payloads:
        if not isinstance(fp, dict):
            continue
        walls = fp.get("walls")
        if isinstance(walls, dict):
            _visit(walls.get("default"))
            ov = walls.get("overrides")
            if isinstance(ov, dict):
                for s in ov.values():
                    _visit(s)
        _visit(fp.get("floor"))
        _visit(fp.get("ceiling"))
    return out


def load_surface_materials_lookup(
    material_ids: Optional[Iterable[str]] = None,
    *,
    db_dsn: Optional[str] = None,
    index_path: Optional[Path] = None,
) -> Dict[str, Dict[str, Any]]:
    """Resolve `material_id -> material record` from PostgreSQL (if DSN given) and/or offline `assets/ambientcg/index.json`."""
    lookup: Dict[str, Dict[str, Any]] = {}
    ids_list = [str(m).strip() for m in (material_ids or ()) if str(m).strip()] if material_ids is not None else None

    # 1. Try offline index.json first (fast, zero DB dependency)
    idx_file = Path(index_path) if index_path is not None else DEFAULT_AMBIENTCG_INDEX
    if idx_file.is_file():
        try:
            idx_data = json.loads(idx_file.read_text(encoding="utf-8"))
            for m in idx_data.get("materials") or ():
                if not isinstance(m, dict) or not m.get("material_id"):
                    continue
                mid = str(m["material_id"])
                if ids_list is None or mid in ids_list:
                    lookup[mid] = m
        except Exception:
            pass

    # 2. Fill any missing entries from PostgreSQL `surface_materials` when db_dsn is supplied
    if db_dsn:
        missing = [mid for mid in (ids_list or []) if mid not in lookup] if ids_list is not None else None
        if missing is None or len(missing) > 0:
            try:
                from furniture_db.query import FurnitureCatalogDB

                db = FurnitureCatalogDB(dsn=db_dsn)
                if missing is not None:
                    rows = db.get_materials(missing)
                else:
                    rows = db.search_materials(limit=2000, use_semantic=False)
                for m in rows:
                    lookup[str(m["material_id"])] = m
            except Exception:
                pass

    return lookup


def _hydrate_finish_spec(spec: Optional[Dict[str, Any]], lookup: Dict[str, Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if not isinstance(spec, dict):
        return None
    out = copy.deepcopy(spec)
    if out.get("source") == "ambientcg":
        mid = str(out.get("material_id") or "")
        mat = lookup.get(mid)
        if mat is not None:
            out["resolved_material"] = {
                "material_id": mat["material_id"],
                "source_asset_id": mat.get("source_asset_id") or mid.split(":", 1)[-1],
                "name": mat.get("name") or mid,
                "category": mat.get("category") or "plaster",
                "color_hex": mat.get("color_hex"),
                "tile_width_m": float(mat.get("tile_width_m") or 1.2),
                "tile_height_m": float(mat.get("tile_height_m") or 1.2),
                "maps": dict(mat.get("maps") or {}),
            }
    return out


def build_hydrated_room_finishes(
    room_payload: Dict[str, Any],
    finishes_payload: Dict[str, Any],
    material_lookup: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    """Produce a 3D-ready room finishes block with resolved PBR maps and world-space interior wall geometry."""
    world_origin = room_payload.get("world_origin") or [0.0, 0.0]
    wx0, wy0 = float(world_origin[0]), float(world_origin[1])
    ceiling_h = float(room_payload.get("ceiling_height_m", 2.80))

    # Build world-space opening intervals per wall_id so viewer_3d can cut exact doors/windows in finish panels
    openings_by_wall: Dict[str, List[Dict[str, Any]]] = {}
    for d in room_payload.get("doors") or ():
        wid = str(d.get("wall_id") or "")
        if wid:
            openings_by_wall.setdefault(wid, []).append(
                {
                    "id": str(d.get("id") or ""),
                    "type": str(d.get("type") or "door"),
                    "offset_start_m": round(float(d.get("offset_start_m", 0.0)), 4),
                    "offset_end_m": round(float(d.get("offset_end_m", 0.0)), 4),
                    "sill_z_m": 0.0,
                    "height_m": round(float(d.get("height_m", 2.10)), 4),
                }
            )
    for w in room_payload.get("windows") or ():
        wid = str(w.get("wall_id") or "")
        if wid:
            openings_by_wall.setdefault(wid, []).append(
                {
                    "id": str(w.get("id") or ""),
                    "type": "window",
                    "offset_start_m": round(float(w.get("offset_start_m", 0.0)), 4),
                    "offset_end_m": round(float(w.get("offset_end_m", 0.0)), 4),
                    "sill_z_m": round(float(w.get("sill_height_m", 0.90)), 4),
                    "height_m": round(float(w.get("window_height_m", 1.20)), 4),
                }
            )

    wall_geoms: List[Dict[str, Any]] = []
    for w in room_payload.get("walls") or ():
        wid = str(w.get("id") or "")
        kind = str(w.get("kind") or "interior_wall")
        if kind in ("open_passage", "balcony_railing"):
            continue
        p0 = w.get("start") or [0.0, 0.0]
        p1 = w.get("end") or [0.0, 0.0]
        n_in = w.get("inward_normal") or [0.0, 1.0]
        wall_geoms.append(
            {
                "wall_id": wid,
                "kind": kind,
                "side": str(w.get("side") or ""),
                "length_m": round(float(w.get("length_m", 0.0)), 4),
                "start_world": [round(float(p0[0]) + wx0, 4), round(float(p0[1]) + wy0, 4)],
                "end_world": [round(float(p1[0]) + wx0, 4), round(float(p1[1]) + wy0, 4)],
                "inward_normal": [round(float(n_in[0]), 5), round(float(n_in[1]), 5)],
                "height_m": round(ceiling_h, 4),
                "openings": openings_by_wall.get(wid, []),
            }
        )

    walls_in = finishes_payload.get("walls") if isinstance(finishes_payload.get("walls"), dict) else {}
    hydrated_overrides: Dict[str, Any] = {}
    if isinstance(walls_in.get("overrides"), dict):
        for wid, fspec in walls_in["overrides"].items():
            hf = _hydrate_finish_spec(fspec, material_lookup)
            if hf is not None:
                hydrated_overrides[str(wid)] = hf

    out: Dict[str, Any] = {
        "room_id": str(room_payload["room_id"]),
        "room_type": str(room_payload.get("room_type") or ""),
        "wall_geometries": wall_geoms,
    }
    if finishes_payload.get("notes"):
        out["notes"] = str(finishes_payload["notes"])
    walls_out: Dict[str, Any] = {}
    if walls_in.get("default") is not None:
        walls_out["default"] = _hydrate_finish_spec(walls_in["default"], material_lookup)
    if hydrated_overrides:
        walls_out["overrides"] = hydrated_overrides
    if walls_out:
        out["walls"] = walls_out
    if finishes_payload.get("floor") is not None:
        out["floor"] = _hydrate_finish_spec(finishes_payload["floor"], material_lookup)
    if finishes_payload.get("ceiling") is not None:
        out["ceiling"] = _hydrate_finish_spec(finishes_payload["ceiling"], material_lookup)
    return out
