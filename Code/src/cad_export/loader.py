"""Pure-JSON/GeoJSON floorplan loader for standalone CAD export.

Completely decoupled from `condiffplan` and PyTorch: depends only on the
Python standard library and NumPy.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

ROOM_TYPES = frozenset(
    {"living", "bedroom", "bathroom", "kitchen", "balcony", "storage", "stair", "corridor", "foyer"}
)
OPENING_TYPES = frozenset({"door", "window", "front_door"})


@dataclass
class CadPolygon:
    """A single 2D vector polygon (boundary, room, or opening) in raw world units."""

    id: str
    type: str
    coords: np.ndarray  # shape [N, 2], float64
    is_fixed: bool = False
    connected_rooms: Tuple[str, ...] = ()

    def __post_init__(self) -> None:
        arr = np.asarray(self.coords, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] != 2 or arr.shape[0] < 3:
            raise ValueError(
                f"CadPolygon {self.id!r} requires coords shape [N>=3, 2], got {arr.shape}"
            )
        # Drop closing duplicate vertex if present (e.g., GeoJSON rings)
        if len(arr) > 3 and np.allclose(arr[0], arr[-1], atol=1e-7):
            arr = arr[:-1]
        self.coords = arr
        self.connected_rooms = tuple(str(r) for r in self.connected_rooms)


@dataclass
class CadEdge:
    """Room-to-room topological connection from the generated plan metadata."""

    source: str
    target: str
    type: str = "via_door"


@dataclass
class CadFloorplan:
    """Self-contained floorplan representation consumed by the DXF writer."""

    plan_id: str
    boundary: Optional[CadPolygon]
    rooms: List[CadPolygon]
    openings: List[CadPolygon]
    edges: List[CadEdge] = field(default_factory=list)
    metrics: Dict[str, float] = field(default_factory=dict)
    ext_wall_m: Optional[float] = None
    int_wall_m: Optional[float] = None


def _extract_site_walls(site_raw: Any) -> Tuple[Optional[float], Optional[float]]:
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


def _parse_element(raw: Dict[str, Any]) -> CadPolygon:
    return CadPolygon(
        id=str(raw["id"]),
        type=str(raw["type"]),
        coords=np.asarray(raw["coords"], dtype=np.float64),
        is_fixed=bool(raw.get("is_fixed", False)),
        connected_rooms=tuple(raw.get("connected_rooms", ())),
    )


def _from_geojson(payload: Dict[str, Any], default_plan_id: str) -> CadFloorplan:
    props = payload.get("properties") or {}
    plan_id = str(props.get("plan_id") or default_plan_id)

    boundary: Optional[CadPolygon] = None
    rooms: List[CadPolygon] = []
    openings: List[CadPolygon] = []

    for feat in payload.get("features", []):
        fprops = feat.get("properties") or {}
        geom = feat.get("geometry") or {}
        if geom.get("type") != "Polygon":
            continue
        rings = geom.get("coordinates") or []
        if not rings or len(rings[0]) < 3:
            continue
        el_type = str(fprops.get("type", ""))
        el = CadPolygon(
            id=str(fprops.get("id", el_type)),
            type=el_type,
            coords=np.asarray(rings[0], dtype=np.float64),
            is_fixed=bool(fprops.get("is_fixed", False)),
            connected_rooms=tuple(fprops.get("connected_rooms", ())),
        )
        if el_type == "boundary":
            boundary = el
        elif el_type in OPENING_TYPES:
            openings.append(el)
        elif el_type in ROOM_TYPES:
            rooms.append(el)

    edges = [
        CadEdge(
            source=str(e["source"]),
            target=str(e["target"]),
            type=str(e.get("type", "via_door")),
        )
        for e in props.get("edges", [])
    ]
    metrics = {k: float(v) for k, v in (props.get("metrics") or {}).items()}
    ext_w, int_w = _extract_site_walls(props.get("site"))
    return CadFloorplan(
        plan_id=plan_id,
        boundary=boundary,
        rooms=rooms,
        openings=openings,
        edges=edges,
        metrics=metrics,
        ext_wall_m=ext_w,
        int_wall_m=int_w,
    )


def is_floorplan_json_payload(payload: Any) -> bool:
    """Return True if a decoded JSON object looks like a generated floorplan (not summary.json)."""
    if not isinstance(payload, dict):
        return False
    if payload.get("type") == "FeatureCollection" and isinstance(payload.get("features"), list):
        return True
    return isinstance(payload.get("rooms"), list) and len(payload["rooms"]) > 0


def load_floorplan_json(spec_or_path: Union[str, Path, Dict[str, Any]]) -> CadFloorplan:
    """Load a generated floorplan JSON or GeoJSON file into a `CadFloorplan`."""
    default_id = "floorplan"
    if isinstance(spec_or_path, (str, Path)):
        p = Path(spec_or_path)
        default_id = p.stem
        payload = json.loads(p.read_text(encoding="utf-8"))
    elif isinstance(spec_or_path, dict):
        payload = spec_or_path
    else:
        raise TypeError(f"Expected file path or dict, got {type(spec_or_path).__name__}")

    if not is_floorplan_json_payload(payload):
        raise ValueError(
            f"Input {default_id!r} is not a recognized generated floorplan JSON/GeoJSON payload."
        )

    if payload.get("type") == "FeatureCollection":
        return _from_geojson(payload, default_plan_id=default_id)

    bnd_raw = payload.get("boundary")
    boundary = _parse_element(bnd_raw) if isinstance(bnd_raw, dict) and bnd_raw.get("coords") else None
    rooms = [_parse_element(r) for r in payload.get("rooms", [])]
    openings = [_parse_element(o) for o in payload.get("openings", [])]
    edges = [
        CadEdge(
            source=str(e["source"]),
            target=str(e["target"]),
            type=str(e.get("type", "via_door")),
        )
        for e in payload.get("edges", [])
    ]
    metrics = {k: float(v) for k, v in (payload.get("metrics") or {}).items()}
    ext_w, int_w = _extract_site_walls(payload.get("site"))
    return CadFloorplan(
        plan_id=str(payload.get("plan_id") or default_id),
        boundary=boundary,
        rooms=rooms,
        openings=openings,
        edges=edges,
        metrics=metrics,
        ext_wall_m=ext_w,
        int_wall_m=int_w,
    )
