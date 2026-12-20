"""Schema and geometric/architectural validation for per-room furniture placements.

Implements a zero-dependency validator mirroring `schemas/furniture_placement.schema.json`
plus Shapely geometric checks (boundary containment, layer-aware overlaps, door-swing &
open-passage clearances, surface-parent bounds, window occlusion, and circulation paths).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from shapely.geometry import LineString, Point, Polygon, box
from shapely.validation import make_valid

from room_rep.catalogue import VALID_PLACEMENT_LAYERS, FurnitureCatalogue
from room_rep.resolver import (
    ResolutionIssue,
    ResolvedPlacement,
    compute_oriented_footprint,
    resolve_room_placements,
)

_ALLOWED_TOP_KEYS = frozenset({"room_id", "placements", "notes"})
_ALLOWED_PLACEMENT_KEYS = frozenset(
    {
        "instance_id",
        "catalogue_id",
        "placement_layer",
        "on_instance_id",
        "z_m",
        "label",
        "wall_anchor",
        "center",
        "rotation_deg",
    }
)
_ALLOWED_WALL_ANCHOR_KEYS = frozenset(
    {"wall_id", "offset_m", "anchor_point", "gap_m", "facing_flip"}
)
_ALLOWED_ANCHOR_POINTS = frozenset({"center", "start", "end"})


@dataclass
class RoomValidationResult:
    """Validation result for a single room."""

    room_id: str
    has_furniture_file: bool
    resolved_placements: List[ResolvedPlacement] = field(default_factory=list)
    issues: List[ResolutionIssue] = field(default_factory=list)

    @property
    def error_count(self) -> int:
        return sum(1 for i in self.issues if i.severity == "error")

    @property
    def warning_count(self) -> int:
        return sum(1 for i in self.issues if i.severity == "warning")

    @property
    def passed(self) -> bool:
        return self.error_count == 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "room_id": self.room_id,
            "has_furniture_file": self.has_furniture_file,
            "placement_count": len(self.resolved_placements),
            "passed": self.passed,
            "error_count": self.error_count,
            "warning_count": self.warning_count,
            "issues": [i.to_dict() for i in self.issues],
        }


def _is_finite_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def validate_furniture_schema(
    furniture_payload: Any,
    expected_room_id: Optional[str] = None,
) -> List[ResolutionIssue]:
    """Strictly validate a `<room_id>.furniture.json` dict against `furniture_placement.schema.json`."""
    issues: List[ResolutionIssue] = []

    def _err(msg: str, inst_id: Optional[str] = None, **details: Any) -> None:
        issues.append(
            ResolutionIssue(
                severity="error",
                code="schema_error",
                instance_id=inst_id,
                message=msg,
                details=details,
            )
        )

    if not isinstance(furniture_payload, dict):
        _err("Root payload must be a JSON object.")
        return issues

    extra_top = set(furniture_payload.keys()) - _ALLOWED_TOP_KEYS
    if extra_top:
        _err(f"Unexpected top-level properties: {sorted(extra_top)}", unexpected_keys=sorted(extra_top))

    room_id = furniture_payload.get("room_id")
    if not isinstance(room_id, str) or not room_id.strip():
        _err("Missing or invalid non-empty string 'room_id'.")
    elif expected_room_id is not None and room_id != expected_room_id:
        _err(
            f"Furniture file room_id {room_id!r} does not match expected room {expected_room_id!r}.",
            actual_room_id=room_id,
            expected_room_id=expected_room_id,
        )

    if "notes" in furniture_payload and furniture_payload["notes"] is not None:
        if not isinstance(furniture_payload["notes"], str):
            _err("Optional property 'notes' must be a string.")

    placements = furniture_payload.get("placements")
    if not isinstance(placements, list):
        _err("Required property 'placements' must be a JSON array.")
        return issues

    seen_ids: set[str] = set()
    for idx, entry in enumerate(placements):
        if not isinstance(entry, dict):
            _err(f"placements[{idx}] must be a JSON object.", index=idx)
            continue

        inst_id_raw = entry.get("instance_id")
        inst_id = inst_id_raw.strip() if isinstance(inst_id_raw, str) and inst_id_raw.strip() else None

        extra_keys = set(entry.keys()) - _ALLOWED_PLACEMENT_KEYS
        if extra_keys:
            _err(
                f"placements[{idx}] has unexpected properties: {sorted(extra_keys)}",
                inst_id=inst_id,
                index=idx,
                unexpected_keys=sorted(extra_keys),
            )

        if inst_id is None:
            _err(f"placements[{idx}] requires a non-empty string 'instance_id'.", index=idx)
        elif inst_id in seen_ids:
            _err(f"Duplicate instance_id {inst_id!r} in placements.", inst_id=inst_id, index=idx)
        else:
            seen_ids.add(inst_id)

        cat_id = entry.get("catalogue_id")
        if not isinstance(cat_id, str) or not cat_id.strip():
            _err(f"placements[{idx}] requires a non-empty string 'catalogue_id'.", inst_id=inst_id, index=idx)

        if "placement_layer" in entry and entry["placement_layer"] is not None:
            layer = entry["placement_layer"]
            if not isinstance(layer, str) or layer not in VALID_PLACEMENT_LAYERS:
                _err(
                    f"Invalid placement_layer {layer!r}; expected one of {sorted(VALID_PLACEMENT_LAYERS)}.",
                    inst_id=inst_id,
                    index=idx,
                )

        if "on_instance_id" in entry and entry["on_instance_id"] is not None:
            if not isinstance(entry["on_instance_id"], str) or not entry["on_instance_id"].strip():
                _err("Optional 'on_instance_id' must be a non-empty string.", inst_id=inst_id, index=idx)

        if "z_m" in entry and entry["z_m"] is not None:
            if not _is_finite_number(entry["z_m"]) or float(entry["z_m"]) < 0.0:
                _err("Optional 'z_m' must be a finite number >= 0.0.", inst_id=inst_id, index=idx)

        if "label" in entry and entry["label"] is not None:
            if not isinstance(entry["label"], str):
                _err("Optional 'label' must be a string.", inst_id=inst_id, index=idx)

        has_anchor = "wall_anchor" in entry and entry["wall_anchor"] is not None
        has_center = "center" in entry and entry["center"] is not None
        has_rot = "rotation_deg" in entry and entry["rotation_deg"] is not None

        if has_anchor and (has_center or has_rot):
            _err(
                "Placement cannot specify both 'wall_anchor' and 'center'/'rotation_deg'.",
                inst_id=inst_id,
                index=idx,
            )
        elif not has_anchor and not (has_center and has_rot):
            _err(
                "Placement must specify either 'wall_anchor' OR both 'center' and 'rotation_deg'.",
                inst_id=inst_id,
                index=idx,
            )

        if has_anchor:
            wa = entry["wall_anchor"]
            if not isinstance(wa, dict):
                _err("'wall_anchor' must be a JSON object.", inst_id=inst_id, index=idx)
            else:
                extra_wa = set(wa.keys()) - _ALLOWED_WALL_ANCHOR_KEYS
                if extra_wa:
                    _err(
                        f"wall_anchor has unexpected properties: {sorted(extra_wa)}",
                        inst_id=inst_id,
                        index=idx,
                    )
                if not isinstance(wa.get("wall_id"), str) or not wa["wall_id"].strip():
                    _err("wall_anchor requires a non-empty string 'wall_id'.", inst_id=inst_id, index=idx)
                if not _is_finite_number(wa.get("offset_m")):
                    _err("wall_anchor requires a finite numeric 'offset_m'.", inst_id=inst_id, index=idx)
                if "anchor_point" in wa and wa["anchor_point"] is not None:
                    if wa["anchor_point"] not in _ALLOWED_ANCHOR_POINTS:
                        _err(
                            f"Invalid wall_anchor.anchor_point {wa['anchor_point']!r}; expected one of {sorted(_ALLOWED_ANCHOR_POINTS)}.",
                            inst_id=inst_id,
                            index=idx,
                        )
                if "gap_m" in wa and wa["gap_m"] is not None:
                    if not _is_finite_number(wa["gap_m"]) or float(wa["gap_m"]) < 0.0:
                        _err("wall_anchor.gap_m must be a finite number >= 0.0.", inst_id=inst_id, index=idx)
                if "facing_flip" in wa and wa["facing_flip"] is not None:
                    if not isinstance(wa["facing_flip"], bool):
                        _err("wall_anchor.facing_flip must be a boolean.", inst_id=inst_id, index=idx)

        if has_center:
            c = entry["center"]
            if not (isinstance(c, list) and len(c) == 2 and all(_is_finite_number(v) for v in c)):
                _err("'center' must be an array of 2 finite numbers [x, y].", inst_id=inst_id, index=idx)

        if has_rot:
            if not _is_finite_number(entry["rotation_deg"]):
                _err("'rotation_deg' must be a finite number.", inst_id=inst_id, index=idx)

    return issues


def _nearest_wall_id(geom: Any, walls: List[Dict[str, Any]]) -> Optional[str]:
    if not walls or geom.is_empty:
        return None
    best_id: Optional[str] = None
    best_d = float("inf")
    for w in walls:
        ls = LineString([w["start"], w["end"]])
        d = float(geom.distance(ls))
        if d < best_d:
            best_d = d
            best_id = str(w["id"])
    return best_id


def _max_protrusion_m(fp: Polygon, room_poly: Polygon) -> float:
    max_d = 0.0
    for x, y in fp.exterior.coords[:-1]:
        pt = Point(x, y)
        if not room_poly.contains(pt):
            d = float(pt.distance(room_poly))
            if d > max_d:
                max_d = d
    return max_d


def validate_room_placements(
    room_payload: Dict[str, Any],
    furniture_payload: Dict[str, Any],
    catalogue: FurnitureCatalogue,
) -> RoomValidationResult:
    """Validate schema, resolve coordinates, and check geometric/architectural constraints."""
    room_id = str(room_payload["room_id"])
    schema_issues = validate_furniture_schema(furniture_payload, expected_room_id=room_id)
    resolved, res_issues = resolve_room_placements(room_payload, furniture_payload, catalogue)
    issues: List[ResolutionIssue] = list(schema_issues) + list(res_issues)

    # Warning if placing furniture into a non-furnishable room (e.g. stair)
    if not room_payload.get("furnishable", True) and resolved:
        issues.append(
            ResolutionIssue(
                severity="warning",
                code="non_furnishable_room_furnished",
                instance_id=None,
                message=(
                    f"Room {room_id!r} is marked furnishable=false "
                    f"(hint={room_payload.get('furnishing_hint')!r}) but contains {len(resolved)} placement(s)."
                ),
                details={"placement_count": len(resolved)},
            )
        )

    boundary_coords = room_payload.get("boundary_polygon") or []
    room_poly = Polygon(boundary_coords) if len(boundary_coords) >= 3 else Polygon()
    if not room_poly.is_empty and not room_poly.is_valid:
        fixed_rp = make_valid(room_poly)
        if isinstance(fixed_rp, Polygon):
            room_poly = fixed_rp
        elif hasattr(fixed_rp, "geoms"):
            polys = [g for g in fixed_rp.geoms if isinstance(g, Polygon) and not g.is_empty]
            room_poly = max(polys, key=lambda g: g.area) if polys else Polygon()
    walls = list(room_payload.get("walls") or [])
    walls_by_id = {str(w["id"]): w for w in walls}
    windows = list(room_payload.get("windows") or [])
    spatial = room_payload.get("spatial_helpers") or {}
    keep_clear = list(spatial.get("keep_clear_zones") or [])
    corridors = list(spatial.get("circulation_corridors") or [])

    resolved_by_id = {p.instance_id: p for p in resolved}
    room_type = str(room_payload.get("room_type") or "").strip().lower()

    # 1. Per-item checks: allowed rooms/layers, boundary containment, open-passage anchor warning, surface parent bounds
    for p in resolved:
        if room_type and p.item.allowed_rooms and room_type not in p.item.allowed_rooms:
            issues.append(
                ResolutionIssue(
                    severity="warning",
                    code="unexpected_room_type",
                    instance_id=p.instance_id,
                    message=(
                        f"Instance {p.instance_id!r} ({p.catalogue_id}) is placed in room_type="
                        f"{room_type!r}, expected one of {list(p.item.allowed_rooms)}."
                    ),
                    details={
                        "room_type": room_type,
                        "allowed_rooms": list(p.item.allowed_rooms),
                    },
                )
            )
        if p.item.allowed_layers and p.placement_layer not in p.item.allowed_layers:
            issues.append(
                ResolutionIssue(
                    severity="warning",
                    code="unexpected_placement_layer",
                    instance_id=p.instance_id,
                    message=(
                        f"Instance {p.instance_id!r} ({p.catalogue_id}) uses placement_layer="
                        f"{p.placement_layer!r}, expected one of {list(p.item.allowed_layers)}."
                    ),
                    details={
                        "placement_layer": p.placement_layer,
                        "allowed_layers": list(p.item.allowed_layers),
                    },
                )
            )
        if p.wall_id and p.wall_id in walls_by_id:
            wkind = walls_by_id[p.wall_id].get("kind")
            if wkind == "open_passage":
                issues.append(
                    ResolutionIssue(
                        severity="warning",
                        code="wall_anchor_on_open_passage",
                        instance_id=p.instance_id,
                        message=(
                            f"Instance {p.instance_id!r} is anchored to {p.wall_id!r}, "
                            "which is an open_passage (no solid wall)."
                        ),
                        details={"wall_id": p.wall_id},
                    )
                )

        if not room_poly.is_empty:
            outside = p.local_footprint.difference(room_poly.buffer(0.015))
            if not outside.is_empty and outside.area > 0.005:
                protrusion = _max_protrusion_m(p.local_footprint, room_poly)
                near_wall = _nearest_wall_id(outside, walls)
                issues.append(
                    ResolutionIssue(
                        severity="error",
                        code="out_of_bounds",
                        instance_id=p.instance_id,
                        message=(
                            f"Instance {p.instance_id!r} extends outside room {room_id!r} "
                            f"by {protrusion:.2f} m (area={outside.area:.3f} m²) near {near_wall}."
                        ),
                        details={
                            "protrusion_m": round(protrusion, 3),
                            "outside_area_sqm": round(float(outside.area), 4),
                            "nearest_wall_id": near_wall,
                        },
                    )
                )

        if p.placement_layer == "on_surface" and p.on_instance_id and p.on_instance_id in resolved_by_id:
            parent = resolved_by_id[p.on_instance_id]
            overflow = p.local_footprint.difference(parent.local_footprint.buffer(0.025))
            if not overflow.is_empty and overflow.area > 0.005:
                issues.append(
                    ResolutionIssue(
                        severity="error",
                        code="surface_parent_overflow",
                        instance_id=p.instance_id,
                        message=(
                            f"Surface item {p.instance_id!r} overhangs parent "
                            f"{parent.instance_id!r} by {overflow.area:.3f} m²."
                        ),
                        details={
                            "on_instance_id": parent.instance_id,
                            "overflow_area_sqm": round(float(overflow.area), 4),
                        },
                    )
                )

    # 2. Pairwise floor-to-floor collision checks (rugs, surface, wall_mounted, ceiling do not collide with floor)
    floor_items = [p for p in resolved if p.placement_layer == "floor"]
    for i in range(len(floor_items)):
        for j in range(i + 1, len(floor_items)):
            pa, pb = floor_items[i], floor_items[j]
            inter = pa.local_footprint.intersection(pb.local_footprint)
            if not inter.is_empty and inter.area > 0.005:
                issues.append(
                    ResolutionIssue(
                        severity="error",
                        code="floor_overlap",
                        instance_id=pa.instance_id,
                        message=(
                            f"Floor items {pa.instance_id!r} and {pb.instance_id!r} overlap "
                            f"by {inter.area:.3f} m²."
                        ),
                        details={
                            "other_instance_id": pb.instance_id,
                            "overlap_area_sqm": round(float(inter.area), 4),
                        },
                    )
                )

    # 2a. Pairwise Z-aware overlap check between wall_mounted items (e.g., upper kitchen cabinets & range hoods)
    #     and between floor vs wall_mounted items (catches floor items colliding with wall-hung toilets/sinks/radiators
    #     while allowing non-overlapping stacked fixtures like base counters under upper kitchen cabinets).
    wall_items = [p for p in resolved if p.placement_layer == "wall_mounted"]
    for i in range(len(wall_items)):
        for j in range(i + 1, len(wall_items)):
            pa, pb = wall_items[i], wall_items[j]
            z_overlap = min(pa.z_m + pa.item.height_m, pb.z_m + pb.item.height_m) - max(pa.z_m, pb.z_m)
            if z_overlap <= 0.02:
                continue
            inter = pa.local_footprint.intersection(pb.local_footprint)
            if not inter.is_empty and inter.area > 0.005:
                issues.append(
                    ResolutionIssue(
                        severity="error",
                        code="wall_mounted_overlap",
                        instance_id=pa.instance_id,
                        message=(
                            f"Wall-mounted items {pa.instance_id!r} and {pb.instance_id!r} overlap "
                            f"in XY ({inter.area:.3f} m²) and Z ({z_overlap:.2f} m)."
                        ),
                        details={
                            "other_instance_id": pb.instance_id,
                            "overlap_area_sqm": round(float(inter.area), 4),
                            "z_overlap_m": round(float(z_overlap), 3),
                        },
                    )
                )

    for pf in floor_items:
        for pw in wall_items:
            # Skip ultra-thin wall art/mirrors/sconces flush against a wall
            if pw.item.depth_m <= 0.08:
                continue
            z_overlap = min(pf.z_m + pf.item.height_m, pw.z_m + pw.item.height_m) - max(pf.z_m, pw.z_m)
            if z_overlap <= 0.02:
                continue
            inter = pf.local_footprint.intersection(pw.local_footprint)
            if not inter.is_empty and inter.area > 0.005:
                issues.append(
                    ResolutionIssue(
                        severity="error",
                        code="floor_wall_overlap",
                        instance_id=pf.instance_id,
                        message=(
                            f"Floor item {pf.instance_id!r} and wall-mounted item {pw.instance_id!r} "
                            f"overlap in XY ({inter.area:.3f} m²) and Z ({z_overlap:.2f} m)."
                        ),
                        details={
                            "other_instance_id": pw.instance_id,
                            "overlap_area_sqm": round(float(inter.area), 4),
                            "z_overlap_m": round(float(z_overlap), 3),
                        },
                    )
                )

    # 2b. Front-clearance zone warning (e.g., wardrobe doors, sofa/bed access)
    for pa in floor_items:
        fc = float(pa.item.front_clearance_m)
        if fc <= 0.01:
            continue
        rad = math.radians(float(pa.rotation_deg))
        fx, fy = math.sin(rad), math.cos(rad)
        fc_dist = 0.5 * pa.item.depth_m + 0.5 * fc
        fc_center = (pa.local_center[0] + fc_dist * fx, pa.local_center[1] + fc_dist * fy)
        fc_poly = compute_oriented_footprint(fc_center, pa.item.width_m, fc, pa.rotation_deg)
        for pb in floor_items:
            if pb.instance_id == pa.instance_id:
                continue
            # Coffee tables and ottomans are expected in front of seating
            if pa.item.svg_symbol in ("sofa", "armchair") and pb.item.svg_symbol in ("coffee_table", "ottoman"):
                continue
            inter = fc_poly.intersection(pb.local_footprint)
            if not inter.is_empty and inter.area > 0.05:
                issues.append(
                    ResolutionIssue(
                        severity="warning",
                        code="front_clearance_blocked",
                        instance_id=pa.instance_id,
                        message=(
                            f"Front clearance ({fc:.2f} m) of {pa.instance_id!r} is obstructed by "
                            f"{pb.instance_id!r} ({inter.area:.3f} m²)."
                        ),
                        details={
                            "other_instance_id": pb.instance_id,
                            "front_clearance_m": round(fc, 3),
                            "overlap_area_sqm": round(float(inter.area), 4),
                        },
                    )
                )

    # 3. Keep-clear zones (door swings, door approaches, open passages)
    #    Checks floor items AND protruding wall_mounted fixtures overlapping door height (< 2.10m).
    keep_clear_items = list(floor_items) + [
        p for p in wall_items if p.item.depth_m > 0.08 and p.z_m < 2.10
    ]
    for p in keep_clear_items:
        for kz in keep_clear:
            bb = kz.get("bbox")
            if not bb or len(bb) != 4:
                continue
            kz_poly = box(float(bb[0]), float(bb[1]), float(bb[2]), float(bb[3]))
            inter = p.local_footprint.intersection(kz_poly)
            reason = str(kz.get("reason") or "door_swing")
            thresh = 0.01 if reason == "door_swing" else 0.02
            if not inter.is_empty and inter.area > thresh:
                code = "open_passage_blocked" if reason == "open_passage_threshold" else "door_swing_blocked"
                issues.append(
                    ResolutionIssue(
                        severity="error",
                        code=code,
                        instance_id=p.instance_id,
                        message=(
                            f"Instance {p.instance_id!r} intrudes into {reason} of "
                            f"{kz.get('source_id')!r} by {inter.area:.3f} m²."
                        ),
                        details={
                            "source_id": kz.get("source_id"),
                            "reason": reason,
                            "overlap_area_sqm": round(float(inter.area), 4),
                        },
                    )
                )

    # 4. Window occlusion check (tall items placed directly across a window)
    for p in resolved:
        if p.placement_layer not in ("floor", "wall_mounted"):
            continue
        item_top = p.z_m + p.item.height_m
        for win in windows:
            sill = float(win.get("sill_height_m", 0.90))
            if item_top <= sill + 0.02:
                continue
            wid = str(win.get("wall_id") or "")
            w_dict = walls_by_id.get(wid)
            if w_dict is None:
                continue
            n_in = np.asarray(w_dict.get("inward_normal", [0.0, 1.0]), dtype=np.float64)
            s_pt = np.asarray(win["start"], dtype=np.float64)
            e_pt = np.asarray(win["end"], dtype=np.float64)
            win_band = Polygon(
                [
                    s_pt.tolist(),
                    e_pt.tolist(),
                    (e_pt + 0.30 * n_in).tolist(),
                    (s_pt + 0.30 * n_in).tolist(),
                ]
            )
            inter = p.local_footprint.intersection(win_band)
            if not inter.is_empty and inter.area > 0.02:
                issues.append(
                    ResolutionIssue(
                        severity="warning",
                        code="window_blocked_by_tall_item",
                        instance_id=p.instance_id,
                        message=(
                            f"Tall item {p.instance_id!r} (top={item_top:.2f} m > sill={sill:.2f} m) "
                            f"blocks window {win.get('id')!r} on wall {wid!r}."
                        ),
                        details={
                            "window_id": win.get("id"),
                            "wall_id": wid,
                            "item_top_m": round(item_top, 2),
                            "window_sill_m": round(sill, 2),
                        },
                    )
                )

    # 5. Door-to-door circulation corridor check
    for p in floor_items:
        for corr in corridors:
            pts = corr.get("polyline") or []
            if len(pts) < 2:
                continue
            ls = LineString(pts)
            cw = float(corr.get("width_m", 0.90))
            corr_poly = ls.buffer(0.5 * cw, cap_style="flat")
            inter = p.local_footprint.intersection(corr_poly)
            if not inter.is_empty and inter.area > 0.15 and float(p.local_footprint.distance(ls)) < 0.22:
                issues.append(
                    ResolutionIssue(
                        severity="warning",
                        code="circulation_obstructed",
                        instance_id=p.instance_id,
                        message=(
                            f"Instance {p.instance_id!r} obstructs circulation path "
                            f"{corr.get('from_id')} -> {corr.get('to_id')}."
                        ),
                        details={
                            "from_id": corr.get("from_id"),
                            "to_id": corr.get("to_id"),
                            "overlap_area_sqm": round(float(inter.area), 4),
                        },
                    )
                )

    return RoomValidationResult(
        room_id=room_id,
        has_furniture_file=True,
        resolved_placements=resolved,
        issues=issues,
    )
