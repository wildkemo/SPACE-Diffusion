"""Lossless VectorFloorplan JSON I/O and 3D scene data models for `viewer_3d`.

Strictly decoupled from `condiffplan`, PyTorch, `cad_export`, and `ifc_export`.
Depends only on the Python standard library and NumPy.
"""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

ROOM_TYPES = frozenset(
    {"living", "bedroom", "bathroom", "kitchen", "balcony", "storage", "stair", "corridor", "foyer"}
)
OPENING_TYPES = frozenset({"door", "window", "front_door"})

ROOM_FLOOR_COLORS: Dict[str, str] = {
    "living": "#e6e0d4",
    "bedroom": "#c4dfd3",
    "bathroom": "#f2cbb8",
    "kitchen": "#c7d3e8",
    "balcony": "#d3d7dc",
    "storage": "#e7d2bf",
    "stair": "#d4d0e6",
    "corridor": "#e2dde8",
    "foyer": "#f2e4ce",
}


class EditRejectedError(ValueError):
    """Raised when a requested wall or opening edit would violate geometric or lock constraints."""


@dataclass
class ViewerConfig:
    """Architectural rendering & geometry parameters (all dimensions in SI meters)."""

    wall_height_m: float = 2.80
    slab_thickness_m: float = 0.20
    ext_wall_m: float = 0.20
    int_wall_m: float = 0.10
    door_height_m: float = 2.10
    window_sill_m: float = 0.90
    window_height_m: float = 1.20
    railing_height_m: float = 1.05
    scale_factor: float = 1.0

    def to_dict(self) -> Dict[str, float]:
        return {
            "wall_height_m": float(self.wall_height_m),
            "slab_thickness_m": float(self.slab_thickness_m),
            "ext_wall_m": float(self.ext_wall_m),
            "int_wall_m": float(self.int_wall_m),
            "door_height_m": float(self.door_height_m),
            "window_sill_m": float(self.window_sill_m),
            "window_height_m": float(self.window_height_m),
            "railing_height_m": float(self.railing_height_m),
            "scale_factor": float(self.scale_factor),
        }


@dataclass
class OpeningSpec:
    """A door, front_door, or window positioned on a host wall (in meters)."""

    id: str
    type: str  # "door" | "front_door" | "window"
    host_wall_id: Optional[str]
    local_offset: float  # distance along host wall from p0 to opening start (meters)
    width: float
    height: float
    sill_z: float
    thickness: float  # opening polygon thickness / host wall thickness
    orig_thickness: float  # original opening polygon thickness in source coords
    swing_sign: float  # +1.0 or -1.0 along host wall normal
    world_center: Tuple[float, float]
    world_tangent: Tuple[float, float]
    world_normal: Tuple[float, float]
    is_external: bool
    is_fixed: bool = False
    connected_rooms: Tuple[str, ...] = ()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "type": self.type,
            "host_wall_id": self.host_wall_id,
            "local_offset": round(float(self.local_offset), 5),
            "width": round(float(self.width), 5),
            "height": round(float(self.height), 5),
            "sill_z": round(float(self.sill_z), 5),
            "thickness": round(float(self.thickness), 5),
            "orig_thickness": round(float(self.orig_thickness), 5),
            "swing_sign": float(self.swing_sign),
            "world_center": [round(float(self.world_center[0]), 5), round(float(self.world_center[1]), 5)],
            "world_tangent": [round(float(self.world_tangent[0]), 6), round(float(self.world_tangent[1]), 6)],
            "world_normal": [round(float(self.world_normal[0]), 6), round(float(self.world_normal[1]), 6)],
            "is_external": bool(self.is_external),
            "is_fixed": bool(self.is_fixed),
            "connected_rooms": list(self.connected_rooms),
        }


@dataclass
class WallSpec:
    """A straight rectilinear wall segment with zero-overlap render endpoints and exact polygon span."""

    id: str
    axis: str  # "H" (constant y, slides along Y) | "V" (constant x, slides along X)
    coord: float  # centerline Y (if H) or X (if V) in meters
    p0: Tuple[float, float]  # trimmed 3D render start (meters)
    p1: Tuple[float, float]  # trimmed 3D render end (meters)
    raw_span: Tuple[float, float]  # untrimmed [min_t, max_t] along axis for vertex matching (meters)
    thickness: float
    height: float
    is_external: bool
    is_fixed: bool = False
    adjacent_rooms: Tuple[str, ...] = ()
    openings: List[OpeningSpec] = field(default_factory=list)
    drag_bounds: Tuple[float, float] = (0.0, 0.0)  # (min_delta, max_delta) along perpendicular axis
    snap_targets: List[Dict[str, Any]] = field(default_factory=list)
    can_open_plan: bool = False

    @property
    def length(self) -> float:
        dx = self.p1[0] - self.p0[0]
        dy = self.p1[1] - self.p0[1]
        return float(np.hypot(dx, dy))

    @property
    def tangent(self) -> np.ndarray:
        vec = np.array([self.p1[0] - self.p0[0], self.p1[1] - self.p0[1]], dtype=np.float64)
        l = float(np.linalg.norm(vec))
        return vec / max(l, 1e-9)

    @property
    def normal(self) -> np.ndarray:
        u = self.tangent
        return np.array([-u[1], u[0]], dtype=np.float64)

    @property
    def slide_axis_vec(self) -> Tuple[float, float]:
        """Unit vector along positive `delta`: (0, 1) for H walls, (1, 0) for V walls."""
        return (0.0, 1.0) if self.axis == "H" else (1.0, 0.0)

    def to_dict(self) -> Dict[str, Any]:
        u = self.tangent
        n = self.normal
        return {
            "id": self.id,
            "axis": self.axis,
            "coord": round(float(self.coord), 5),
            "p0": [round(float(self.p0[0]), 5), round(float(self.p0[1]), 5)],
            "p1": [round(float(self.p1[0]), 5), round(float(self.p1[1]), 5)],
            "raw_span": [round(float(self.raw_span[0]), 5), round(float(self.raw_span[1]), 5)],
            "length": round(float(self.length), 5),
            "tangent": [round(float(u[0]), 6), round(float(u[1]), 6)],
            "normal": [round(float(n[0]), 6), round(float(n[1]), 6)],
            "slide_axis": list(self.slide_axis_vec),
            "thickness": round(float(self.thickness), 5),
            "height": round(float(self.height), 5),
            "is_external": bool(self.is_external),
            "is_fixed": bool(self.is_fixed),
            "adjacent_rooms": list(self.adjacent_rooms),
            "drag_bounds": [round(float(self.drag_bounds[0]), 4), round(float(self.drag_bounds[1]), 4)],
            "snap_targets": self.snap_targets,
            "can_open_plan": bool(self.can_open_plan),
            "openings": [op.to_dict() for op in self.openings],
        }


@dataclass
class RoomFloorSpec:
    """Room floor polygon for visual context and labeling in the 3D scene."""

    id: str
    display_name: str
    type: str
    color: str
    coords: List[List[float]]
    label_pos: Tuple[float, float]
    area_sqm: float
    is_external: bool
    is_fixed: bool = False
    width_m: float = 0.0
    height_m: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "display_name": self.display_name,
            "type": self.type,
            "color": self.color,
            "coords": [[round(float(p[0]), 5), round(float(p[1]), 5)] for p in self.coords],
            "label_pos": [round(float(self.label_pos[0]), 5), round(float(self.label_pos[1]), 5)],
            "area_sqm": round(float(self.area_sqm), 2),
            "width_m": round(float(self.width_m), 2),
            "height_m": round(float(self.height_m), 2),
            "is_external": bool(self.is_external),
            "is_fixed": bool(self.is_fixed),
        }


@dataclass
class RailingSpec:
    """A straight guardrail segment along a free outer balcony edge."""

    id: str
    balcony_id: str
    p0: Tuple[float, float]
    p1: Tuple[float, float]
    height: float
    axis: str = "H"  # "H" (slides along Y) | "V" (slides along X)
    coord: float = 0.0
    raw_span: Tuple[float, float] = (0.0, 0.0)
    slide_axis: Tuple[float, float] = (0.0, 1.0)
    outward_sign: float = 1.0
    drag_bounds: Tuple[float, float] = (0.0, 0.0)
    is_fixed: bool = False

    @property
    def length(self) -> float:
        return float(np.hypot(self.p1[0] - self.p0[0], self.p1[1] - self.p0[1]))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "balcony_id": self.balcony_id,
            "p0": [round(float(self.p0[0]), 5), round(float(self.p0[1]), 5)],
            "p1": [round(float(self.p1[0]), 5), round(float(self.p1[1]), 5)],
            "length": round(float(self.length), 5),
            "height": round(float(self.height), 4),
            "axis": self.axis,
            "coord": round(float(self.coord), 5),
            "raw_span": [round(float(self.raw_span[0]), 5), round(float(self.raw_span[1]), 5)],
            "slide_axis": [float(self.slide_axis[0]), float(self.slide_axis[1])],
            "outward_sign": float(self.outward_sign),
            "drag_bounds": [round(float(self.drag_bounds[0]), 4), round(float(self.drag_bounds[1]), 4)],
            "is_fixed": bool(self.is_fixed),
        }


@dataclass
class CornerSpec:
    """An orthogonal junction of one horizontal and one vertical wall that can be dragged in 2D."""

    id: str
    pos: Tuple[float, float]
    wall_h_id: str
    wall_v_id: str
    wall_ids: Tuple[str, ...]
    is_external: bool
    is_fixed: bool = False
    drag_bounds_x: Tuple[float, float] = (0.0, 0.0)
    drag_bounds_y: Tuple[float, float] = (0.0, 0.0)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "pos": [round(float(self.pos[0]), 5), round(float(self.pos[1]), 5)],
            "wall_h_id": self.wall_h_id,
            "wall_v_id": self.wall_v_id,
            "wall_ids": list(self.wall_ids),
            "is_external": bool(self.is_external),
            "is_fixed": bool(self.is_fixed),
            "drag_bounds_x": [round(float(self.drag_bounds_x[0]), 4), round(float(self.drag_bounds_x[1]), 4)],
            "drag_bounds_y": [round(float(self.drag_bounds_y[0]), 4), round(float(self.drag_bounds_y[1]), 4)],
        }


@dataclass
class OpenSeamSpec:
    """An open-plan (`adjacency`) seam between two interior rooms that can be closed into a wall."""

    id: str
    room_a: str
    room_b: str
    p0: Tuple[float, float]
    p1: Tuple[float, float]
    axis: str  # "H" | "V"
    coord: float

    @property
    def length(self) -> float:
        return float(np.hypot(self.p1[0] - self.p0[0], self.p1[1] - self.p0[1]))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "room_a": self.room_a,
            "room_b": self.room_b,
            "p0": [round(float(self.p0[0]), 5), round(float(self.p0[1]), 5)],
            "p1": [round(float(self.p1[0]), 5), round(float(self.p1[1]), 5)],
            "axis": self.axis,
            "coord": round(float(self.coord), 5),
            "length": round(float(self.length), 5),
        }


@dataclass
class ViewerScene:
    """Complete 3D scene representation serialized to the Three.js browser client."""

    plan_id: str
    config: ViewerConfig
    boundary_coords: List[List[float]]
    walls: List[WallSpec]
    unhosted_openings: List[OpeningSpec]
    rooms: List[RoomFloorSpec]
    railings: List[RailingSpec]
    bounds: Dict[str, float]
    corners: List[CornerSpec] = field(default_factory=list)
    open_seams: List[OpenSeamSpec] = field(default_factory=list)
    roof_polygons: List[List[List[float]]] = field(default_factory=list)
    ceiling_lights: List[Dict[str, Any]] = field(default_factory=list)
    walk_spawn: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "plan_id": self.plan_id,
            "config": self.config.to_dict(),
            "boundary_coords": [[round(float(p[0]), 5), round(float(p[1]), 5)] for p in self.boundary_coords],
            "walls": [w.to_dict() for w in self.walls],
            "unhosted_openings": [o.to_dict() for o in self.unhosted_openings],
            "rooms": [r.to_dict() for r in self.rooms],
            "railings": [r.to_dict() for r in self.railings],
            "corners": [c.to_dict() for c in self.corners],
            "open_seams": [s.to_dict() for s in self.open_seams],
            "roof_polygons": [
                [[round(float(pt[0]), 5), round(float(pt[1]), 5)] for pt in poly]
                for poly in self.roof_polygons
            ],
            "ceiling_lights": self.ceiling_lights,
            "walk_spawn": self.walk_spawn,
            "room_palette": dict(ROOM_FLOOR_COLORS),
            "bounds": {k: round(float(v), 5) for k, v in self.bounds.items()},
        }


def is_floorplan_json_payload(payload: Any) -> bool:
    """Return True if a decoded JSON object is a ConDiffPlan VectorFloorplan JSON (not summary.json)."""
    if not isinstance(payload, dict):
        return False
    rooms = payload.get("rooms")
    if not isinstance(rooms, list) or len(rooms) == 0:
        return False
    first = rooms[0]
    return isinstance(first, dict) and isinstance(first.get("coords"), list)


def extract_site_wall_thickness(payload: Dict[str, Any]) -> Tuple[Optional[float], Optional[float]]:
    """Extract optional (ext_wall_m, int_wall_m) from a VectorFloorplan JSON `site` block."""
    site_raw = payload.get("site")
    if not isinstance(site_raw, dict):
        return None, None
    ext_w = site_raw.get("ext_wall_m")
    int_w = site_raw.get("int_wall_m")
    wd = site_raw.get("wall_depth")
    if isinstance(wd, dict):
        if ext_w is None and wd.get("exterior") is not None:
            ext_w = wd["exterior"]
        if int_w is None and wd.get("interior") is not None:
            int_w = wd["interior"]
    elif wd is not None and ext_w is None:
        ext_w = wd
    ext_f = float(ext_w) if ext_w is not None and float(ext_w) > 0 else None
    int_f = float(int_w) if int_w is not None and float(int_w) > 0 else (round(0.5 * ext_f, 4) if ext_f is not None else None)
    return ext_f, int_f


def load_raw_plan(path: Union[str, Path]) -> Dict[str, Any]:
    """Load a raw VectorFloorplan JSON file preserving all keys."""
    p = Path(path)
    payload = json.loads(p.read_text(encoding="utf-8"))
    if not is_floorplan_json_payload(payload):
        raise ValueError(f"File {p.name!r} is not a recognized VectorFloorplan JSON payload.")
    return payload


def save_raw_plan(payload: Dict[str, Any], path: Union[str, Path], indent: int = 2) -> Path:
    """Atomically write the VectorFloorplan JSON back to disk."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(payload, indent=indent) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=f".{out_path.name}.", suffix=".tmp", dir=str(out_path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(serialized)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, out_path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise
    return out_path


def list_floorplan_files(directory: Union[str, Path]) -> List[Dict[str, Any]]:
    """List recognized VectorFloorplan JSON files in `directory` sorted by filename."""
    root = Path(directory)
    if not root.is_dir():
        return []
    items: List[Dict[str, Any]] = []
    for p in sorted(root.glob("*.json")):
        if p.name.startswith("."):
            continue
        try:
            payload = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not is_floorplan_json_payload(payload):
            continue
        items.append(
            {
                "name": p.name,
                "plan_id": str(payload.get("plan_id") or p.stem),
                "num_rooms": len(payload.get("rooms", [])),
                "num_openings": len(payload.get("openings", [])),
            }
        )
    return items


def update_element_coords(
    elem: Dict[str, Any],
    coords_2d: np.ndarray,
    coord_frame: Optional[Dict[str, Any]] = None,
) -> None:
    """Update `coords`, `num_corners`, and `coords_norm` in place on a raw JSON element dict."""
    arr = np.asarray(coords_2d, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 2 or arr.shape[0] < 3:
        raise ValueError(f"Element {elem.get('id')!r} requires [N>=3, 2] coords, got {arr.shape}")
    if len(arr) > 3 and np.allclose(arr[0], arr[-1], atol=1e-7):
        arr = arr[:-1]

    rounded = np.round(arr, 4)
    elem["coords"] = rounded.tolist()
    if "num_corners" in elem:
        elem["num_corners"] = int(len(rounded))

    if isinstance(coord_frame, dict) and "scale" in coord_frame:
        cx = float(coord_frame.get("center_x", 0.0))
        cy = float(coord_frame.get("center_y", 0.0))
        scale = max(float(coord_frame.get("scale", 1.0)), 1e-6)
        norm = (rounded - np.array([cx, cy], dtype=np.float64)) / scale
        elem["coords_norm"] = np.round(norm, 5).tolist()
