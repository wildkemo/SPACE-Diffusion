"""Deterministic placement resolver: `wall_anchor` + local coords -> world metric transforms.

Orientation convention (consistent across room JSON, SVG rendering, and 3D exports):
  - +X = East, +Y = North
  - rotation_deg = 0   -> canonical front faces North (+Y), width along East-West, depth along South-North
  - rotation_deg = 90  -> canonical front faces East  (+X)
  - rotation_deg = 180 -> canonical front faces South (-Y)
  - rotation_deg = 270 -> canonical front faces West  (-X)
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from shapely.geometry import Polygon

from room_rep.catalogue import CatalogueItem, FurnitureCatalogue


@dataclass
class ResolutionIssue:
    """Error or warning emitted while resolving a placement entry."""

    severity: str  # "error" | "warning"
    code: str
    instance_id: Optional[str]
    message: str
    details: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "severity": self.severity,
            "code": self.code,
            "instance_id": self.instance_id,
            "message": self.message,
            "details": self.details,
        }


@dataclass
class ResolvedPlacement:
    """Fully resolved furniture item in both local room meters and global world meters."""

    room_id: str
    instance_id: str
    catalogue_id: str
    item: CatalogueItem
    placement_layer: str  # "rug" | "floor" | "on_surface" | "wall_mounted" | "ceiling"
    placement_mode: str  # "wall_anchor" | "free"
    local_center: Tuple[float, float]
    world_center: Tuple[float, float]
    rotation_deg: float  # [0, 360)
    z_m: float
    local_footprint: Polygon  # 4-corner oriented rectangle in local room meters
    world_footprint: Polygon  # 4-corner oriented rectangle in global world meters
    on_instance_id: Optional[str] = None
    wall_id: Optional[str] = None
    label: Optional[str] = None

    def to_world_dict(self) -> Dict[str, Any]:
        """Serialize resolved global transform for `furnished_plan.json` (3D-ready)."""
        corners_w = [
            [round(float(x), 4), round(float(y), 4)]
            for x, y in self.world_footprint.exterior.coords[:-1]
        ]
        out: Dict[str, Any] = {
            "room_id": self.room_id,
            "instance_id": self.instance_id,
            "catalogue_id": self.catalogue_id,
            "name": self.item.name,
            "category": self.item.category,
            "svg_symbol": self.item.svg_symbol,
            "placement_layer": self.placement_layer,
            "placement_mode": self.placement_mode,
            "dimensions_m": {
                "width": round(float(self.item.width_m), 4),
                "depth": round(float(self.item.depth_m), 4),
                "height": round(float(self.item.height_m), 4),
            },
            "local_center_m": [round(self.local_center[0], 4), round(self.local_center[1], 4)],
            "world_position_m": [
                round(self.world_center[0], 4),
                round(self.world_center[1], 4),
                round(self.z_m, 4),
            ],
            "rotation_deg": round(self.rotation_deg, 2),
            "world_footprint": corners_w,
        }
        if self.on_instance_id:
            out["on_instance_id"] = self.on_instance_id
        if self.wall_id:
            out["wall_id"] = self.wall_id
        if self.label:
            out["label"] = self.label
        if self.item.asset_ref:
            out["asset_ref"] = dict(self.item.asset_ref)
        return out


def compute_oriented_footprint(
    center: Tuple[float, float],
    width_m: float,
    depth_m: float,
    rotation_deg: float,
) -> Polygon:
    """Build 4-corner CCW footprint rectangle from center, `(width_m, depth_m)`, and compass `rotation_deg`."""
    rad = math.radians(float(rotation_deg))
    # Front unit vector f (North at 0 deg, East at 90 deg)
    fx, fy = math.sin(rad), math.cos(rad)
    # Right unit vector r (East at 0 deg, South at 90 deg)
    rx, ry = math.cos(rad), -math.sin(rad)

    cx, cy = float(center[0]), float(center[1])
    hw = 0.5 * float(width_m)
    hd = 0.5 * float(depth_m)

    # Order: back-left -> back-right -> front-right -> front-left (CCW in +X East, +Y North)
    bl = (cx - hw * rx - hd * fx, cy - hw * ry - hd * fy)
    br = (cx + hw * rx - hd * fx, cy + hw * ry - hd * fy)
    fr = (cx + hw * rx + hd * fx, cy + hw * ry + hd * fy)
    fl = (cx - hw * rx + hd * fx, cy - hw * ry + hd * fy)
    return Polygon([bl, br, fr, fl])


def resolve_wall_anchor(
    wall_dict: Dict[str, Any],
    anchor: Dict[str, Any],
    width_m: float,
    depth_m: float,
) -> Tuple[Tuple[float, float], float]:
    """Resolve `wall_anchor` to `(local_center_xy, rotation_deg)`."""
    p0 = np.asarray(wall_dict["start"], dtype=np.float64)
    p1 = np.asarray(wall_dict["end"], dtype=np.float64)
    vec = p1 - p0
    wlen = float(np.linalg.norm(vec))
    if wlen < 1e-6:
        raise ValueError(f"Wall {wall_dict.get('id')!r} has zero length.")
    u = vec / wlen

    if "inward_normal" in wall_dict and len(wall_dict["inward_normal"]) == 2:
        n_in = np.asarray(wall_dict["inward_normal"], dtype=np.float64)
        n_len = float(np.linalg.norm(n_in))
        n_in = n_in / n_len if n_len > 1e-6 else np.array([-u[1], u[0]], dtype=np.float64)
    else:
        n_in = np.array([-u[1], u[0]], dtype=np.float64)

    offset_m = float(anchor["offset_m"])
    anchor_pt = str(anchor.get("anchor_point") or "center").strip().lower()
    gap_m = max(0.0, float(anchor.get("gap_m", 0.0)))
    facing_flip = bool(anchor.get("facing_flip", False))

    if anchor_pt == "start":
        s_center = offset_m + 0.5 * float(width_m)
    elif anchor_pt == "end":
        s_center = offset_m - 0.5 * float(width_m)
    else:
        s_center = offset_m

    center = p0 + s_center * u + (gap_m + 0.5 * float(depth_m)) * n_in
    front_vec = -n_in if facing_flip else n_in
    rot_deg = math.degrees(math.atan2(float(front_vec[0]), float(front_vec[1]))) % 360.0
    if abs(rot_deg - 360.0) < 1e-6 or abs(rot_deg) < 1e-6:
        rot_deg = 0.0
    return (float(center[0]), float(center[1])), float(rot_deg)


_BED_SYMBOLS = frozenset({"bed"})
_SEATING_SYMBOLS = frozenset({"sofa", "armchair", "chair"})
_SINK_CATEGORIES = frozenset({"bathroom_sink", "kitchen_sink", "sink", "washbasin"})


def _resting_surface_height_m(parent_item: CatalogueItem) -> float:
    """Return realistic top resting surface elevation for `on_surface` items placed on `parent_item`.

    Avoids placing pillows at the top of a tall bed headboard (~1.3 m) or sofa backrest (~0.98 m),
    or placing vanity decor at the top of a faucet spout (~1.01 m).
    """
    h = float(parent_item.height_m)
    sym = str(parent_item.svg_symbol or "").lower()
    cat = str(parent_item.category or "").lower()
    if sym in _BED_SYMBOLS and h > 0.65:
        return 0.50
    if sym in _SEATING_SYMBOLS and h > 0.60:
        return 0.44
    if (sym == "bathroom_sink" or cat == "vanity") and 0.86 < h < 1.25:
        return 0.83
    return h


def _default_floor_z_m(item: CatalogueItem) -> float:
    """Return default floor/mounting elevation, lifting basin-only sinks (h < 0.65 m) to standard 0.85 m rim."""
    if item.default_z_m is not None:
        return float(item.default_z_m)
    cat = str(item.category or "").lower()
    if cat in _SINK_CATEGORIES and 0.05 < float(item.height_m) < 0.65:
        return round(max(0.0, 0.85 - float(item.height_m)), 4)
    return 0.0


def resolve_room_placements(
    room_payload: Dict[str, Any],
    furniture_payload: Dict[str, Any],
    catalogue: FurnitureCatalogue,
) -> Tuple[List[ResolvedPlacement], List[ResolutionIssue]]:
    """Resolve all placements in `<room_id>.furniture.json` against `<room_id>.json` and catalogue."""
    room_id = str(room_payload["room_id"])
    world_origin = room_payload.get("world_origin") or [0.0, 0.0]
    wx0, wy0 = float(world_origin[0]), float(world_origin[1])
    ceiling_h = float(room_payload.get("ceiling_height_m", 2.80))

    walls_by_id: Dict[str, Dict[str, Any]] = {
        str(w["id"]): w for w in (room_payload.get("walls") or [])
    }

    issues: List[ResolutionIssue] = []
    raw_placements = furniture_payload.get("placements")
    if not isinstance(raw_placements, list):
        return [], issues

    # Pass 1: resolve XY footprints & explicit z_m
    prelim: List[Dict[str, Any]] = []
    by_instance: Dict[str, Dict[str, Any]] = {}

    for entry in raw_placements:
        if not isinstance(entry, dict):
            continue
        inst_id = str(entry.get("instance_id") or "").strip()
        cat_id = str(entry.get("catalogue_id") or "").strip()
        if not inst_id or not cat_id:
            continue

        item = catalogue.get(cat_id)
        if item is None:
            issues.append(
                ResolutionIssue(
                    severity="error",
                    code="unknown_catalogue_id",
                    instance_id=inst_id,
                    message=f"Unknown catalogue_id {cat_id!r} for instance {inst_id!r}.",
                    details={"catalogue_id": cat_id},
                )
            )
            continue

        layer = str(entry.get("placement_layer") or "floor").strip().lower()
        on_inst = str(entry["on_instance_id"]).strip() if entry.get("on_instance_id") else None
        explicit_z = float(entry["z_m"]) if entry.get("z_m") is not None else None
        label = str(entry["label"]).strip() if entry.get("label") else None

        wall_id: Optional[str] = None
        if "wall_anchor" in entry and entry["wall_anchor"] is not None:
            anchor = entry["wall_anchor"]
            wall_id = str(anchor.get("wall_id") or "").strip()
            wall_dict = walls_by_id.get(wall_id)
            if wall_dict is None:
                issues.append(
                    ResolutionIssue(
                        severity="error",
                        code="invalid_wall_id",
                        instance_id=inst_id,
                        message=f"Wall {wall_id!r} does not exist in room {room_id!r}.",
                        details={"wall_id": wall_id, "available_walls": sorted(walls_by_id.keys())},
                    )
                )
                continue
            local_center, rot_deg = resolve_wall_anchor(wall_dict, anchor, item.width_m, item.depth_m)
            mode = "wall_anchor"
        elif "center" in entry and "rotation_deg" in entry:
            c_raw = entry["center"]
            local_center = (float(c_raw[0]), float(c_raw[1]))
            rot_deg = float(entry["rotation_deg"]) % 360.0
            mode = "free"
        else:
            # Already flagged by schema validator
            continue

        world_center = (local_center[0] + wx0, local_center[1] + wy0)
        local_fp = compute_oriented_footprint(local_center, item.width_m, item.depth_m, rot_deg)
        world_fp = compute_oriented_footprint(world_center, item.width_m, item.depth_m, rot_deg)

        rec = {
            "instance_id": inst_id,
            "catalogue_id": cat_id,
            "item": item,
            "layer": layer,
            "mode": mode,
            "local_center": local_center,
            "world_center": world_center,
            "rot_deg": rot_deg,
            "explicit_z": explicit_z,
            "on_instance_id": on_inst,
            "wall_id": wall_id,
            "label": label,
            "local_fp": local_fp,
            "world_fp": world_fp,
        }
        prelim.append(rec)
        if inst_id not in by_instance:
            by_instance[inst_id] = rec

    # Pass 2: resolve z_m elevations (handles on_surface chains regardless of JSON order)
    computed_z: Dict[str, float] = {}
    cycle_reported: set[str] = set()

    def _resolve_z(rec: Dict[str, Any], stack: set[str]) -> float:
        iid = rec["instance_id"]
        if iid in computed_z:
            return computed_z[iid]
        if rec["explicit_z"] is not None:
            computed_z[iid] = float(rec["explicit_z"])
            return computed_z[iid]

        layer = rec["layer"]
        item: CatalogueItem = rec["item"]
        if layer == "rug":
            z_val = float(item.default_z_m) if item.default_z_m is not None else 0.0
        elif layer == "floor":
            z_val = _default_floor_z_m(item)
        elif layer == "wall_mounted":
            z_val = float(item.default_z_m) if item.default_z_m is not None else 1.20
        elif layer == "ceiling":
            z_val = max(0.0, ceiling_h - item.height_m)
        elif layer == "on_surface":
            parent_id = rec["on_instance_id"]
            if parent_id and parent_id in stack:
                if iid not in cycle_reported:
                    cycle_reported.add(iid)
                    issues.append(
                        ResolutionIssue(
                            severity="error",
                            code="circular_parent_reference",
                            instance_id=iid,
                            message=f"Circular on_instance_id chain involving {iid!r} and {parent_id!r}.",
                            details={"on_instance_id": parent_id},
                        )
                    )
                z_val = 0.75
            elif parent_id and parent_id in by_instance:
                parent_rec = by_instance[parent_id]
                pz = _resolve_z(parent_rec, stack | {iid})
                z_val = pz + _resting_surface_height_m(parent_rec["item"])
            else:
                z_val = 0.75
        else:
            z_val = 0.0

        computed_z[iid] = z_val
        return z_val

    resolved: List[ResolvedPlacement] = []
    for rec in prelim:
        iid = rec["instance_id"]
        if rec["layer"] == "on_surface":
            pid = rec["on_instance_id"]
            if pid:
                if pid not in by_instance:
                    issues.append(
                        ResolutionIssue(
                            severity="error",
                            code="invalid_parent_instance",
                            instance_id=iid,
                            message=f"Parent on_instance_id {pid!r} not found in room {room_id!r}.",
                            details={"on_instance_id": pid},
                        )
                    )
                elif pid == iid:
                    issues.append(
                        ResolutionIssue(
                            severity="error",
                            code="invalid_parent_instance",
                            instance_id=iid,
                            message=f"Instance {iid!r} cannot reference itself as on_instance_id.",
                            details={"on_instance_id": pid},
                        )
                    )
            elif rec["explicit_z"] is None:
                issues.append(
                    ResolutionIssue(
                        severity="warning",
                        code="missing_parent_instance",
                        instance_id=iid,
                        message=(
                            f"Surface item {iid!r} has placement_layer='on_surface' without "
                            "'on_instance_id' or explicit 'z_m'; defaulting z_m to 0.75 m."
                        ),
                    )
                )

        z_m = _resolve_z(rec, set())
        resolved.append(
            ResolvedPlacement(
                room_id=room_id,
                instance_id=iid,
                catalogue_id=rec["catalogue_id"],
                item=rec["item"],
                placement_layer=rec["layer"],
                placement_mode=rec["mode"],
                local_center=rec["local_center"],
                world_center=rec["world_center"],
                rotation_deg=rec["rot_deg"],
                z_m=z_m,
                local_footprint=rec["local_fp"],
                world_footprint=rec["world_fp"],
                on_instance_id=rec["on_instance_id"],
                wall_id=rec["wall_id"],
                label=rec["label"],
            )
        )

    return resolved, issues
