"""Standalone JSON/GeoJSON floorplan loader with automatic SI-meter normalization.

Strictly decoupled from `condiffplan`, PyTorch, `cad_export`, `ifc_export`, and `viewer_3d`.
Depends only on the Python standard library and NumPy.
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
CARDINAL_SIDES = frozenset({"north", "south", "east", "west"})

UNIT_TO_METERS: Dict[str, float] = {
    "m": 1.0,
    "cm": 0.01,
    "mm": 0.001,
    "ft": 0.3048,
}


@dataclass
class RawPolygon:
    """A single 2D vector polygon (boundary, room, or opening) normalized to SI meters."""

    id: str
    type: str
    coords: np.ndarray  # shape [N, 2], float64, meters
    is_fixed: bool = False
    connected_rooms: Tuple[str, ...] = ()

    def __post_init__(self) -> None:
        arr = np.asarray(self.coords, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] != 2 or arr.shape[0] < 3:
            raise ValueError(
                f"RawPolygon {self.id!r} requires coords shape [N>=3, 2], got {arr.shape}"
            )
        if len(arr) > 3 and np.allclose(arr[0], arr[-1], atol=1e-7):
            arr = arr[:-1]
        self.coords = arr
        self.connected_rooms = tuple(str(r) for r in self.connected_rooms)


@dataclass
class RawEdge:
    """Typed room-to-room topological edge from the floorplan JSON."""

    source: str
    target: str
    type: str = "via_door"


@dataclass
class NeighborInput:
    """Blocked neighbor / party-wall facade metadata normalized to SI meters."""

    sides: Tuple[str, ...] = ()
    boundary_edges: Tuple[int, ...] = ()
    segments: List[np.ndarray] = field(default_factory=list)  # list of [2, 2] meters
    polygons: List[np.ndarray] = field(default_factory=list)  # list of [N, 2] meters
    block_front_door: bool = False
    block_balconies: bool = True

    @property
    def is_empty(self) -> bool:
        return not (self.sides or self.boundary_edges or self.segments or self.polygons)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "sides": list(self.sides),
            "boundary_edges": list(self.boundary_edges),
            "segments": [np.round(s, 4).tolist() for s in self.segments],
            "polygons": [np.round(p, 4).tolist() for p in self.polygons],
            "block_front_door": bool(self.block_front_door),
            "block_balconies": bool(self.block_balconies),
        }


@dataclass
class SiteMetadata:
    """Site wall thickness, unit, area, and neighbor metadata (all lengths in SI meters)."""

    source_units: str = "m"
    ext_wall_m: Optional[float] = None
    int_wall_m: Optional[float] = None
    net_area_sqm: Optional[float] = None
    gross_area_sqm: Optional[float] = None
    neighbor: Optional[NeighborInput] = None

    def to_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "units": "m",
            "source_units": self.source_units,
        }
        if self.ext_wall_m is not None:
            out["ext_wall_m"] = round(float(self.ext_wall_m), 4)
        if self.int_wall_m is not None:
            out["int_wall_m"] = round(float(self.int_wall_m), 4)
        if self.net_area_sqm is not None:
            out["net_area_sqm"] = round(float(self.net_area_sqm), 4)
        if self.gross_area_sqm is not None:
            out["gross_area_sqm"] = round(float(self.gross_area_sqm), 4)
        if self.neighbor is not None and not self.neighbor.is_empty:
            out["neighbor"] = self.neighbor.to_dict()
        return out


@dataclass
class FloorplanInput:
    """Loaded floorplan normalized to SI meters ready for per-room geometry extraction."""

    plan_id: str
    boundary: Optional[RawPolygon]
    rooms: List[RawPolygon]
    openings: List[RawPolygon]
    edges: List[RawEdge] = field(default_factory=list)
    site: SiteMetadata = field(default_factory=SiteMetadata)
    metrics: Dict[str, float] = field(default_factory=dict)


def is_floorplan_json_payload(payload: Any) -> bool:
    """Return True if a decoded JSON object looks like a generated VectorFloorplan JSON/GeoJSON."""
    if not isinstance(payload, dict):
        return False
    if payload.get("type") == "FeatureCollection" and isinstance(payload.get("features"), list):
        return True
    return isinstance(payload.get("rooms"), list) and len(payload["rooms"]) > 0


def _parse_neighbor(raw_nbr: Any, coord_scale: float) -> Optional[NeighborInput]:
    if raw_nbr is None:
        return None
    if isinstance(raw_nbr, (list, tuple)):
        sides = tuple(str(s).strip().lower() for s in raw_nbr if str(s).strip().lower() in CARDINAL_SIDES)
        return NeighborInput(sides=sides) if sides else None
    if not isinstance(raw_nbr, dict):
        return None

    sides = tuple(
        str(s).strip().lower()
        for s in (raw_nbr.get("sides") or ())
        if str(s).strip().lower() in CARDINAL_SIDES
    )
    boundary_edges = tuple(int(i) for i in (raw_nbr.get("boundary_edges") or ()) if int(i) >= 0)

    segments: List[np.ndarray] = []
    for seg in raw_nbr.get("segments") or ():
        arr = np.asarray(seg, dtype=np.float64) * coord_scale
        if arr.shape == (2, 2):
            segments.append(arr)

    polygons: List[np.ndarray] = []
    for poly in raw_nbr.get("polygons") or ():
        arr = np.asarray(poly, dtype=np.float64) * coord_scale
        if arr.ndim == 2 and arr.shape[1] == 2 and arr.shape[0] >= 3:
            polygons.append(arr)

    nbr = NeighborInput(
        sides=sides,
        boundary_edges=boundary_edges,
        segments=segments,
        polygons=polygons,
        block_front_door=bool(raw_nbr.get("block_front_door", False)),
        block_balconies=bool(raw_nbr.get("block_balconies", True)),
    )
    return None if nbr.is_empty else nbr


def _parse_site(site_raw: Any, top_units: Optional[str], scale_factor: float) -> Tuple[SiteMetadata, float]:
    site_dict = site_raw if isinstance(site_raw, dict) else {}
    units_raw = str(site_dict.get("units") or top_units or "m").strip().lower()
    if units_raw not in UNIT_TO_METERS:
        raise ValueError(
            f"Unsupported floorplan units {units_raw!r}; expected one of {list(UNIT_TO_METERS)}"
        )

    unit_mult = UNIT_TO_METERS[units_raw]
    coord_scale = unit_mult * float(scale_factor)

    # Extract wall thicknesses in meters. Explicit `ext_wall_m`/`int_wall_m` are already SI meters;
    # untyped `wall_depth` values > 2.0 are assumed to be in `source_units` and scaled accordingly.
    ext_w = site_dict.get("ext_wall_m")
    int_w = site_dict.get("int_wall_m")
    wd = site_dict.get("wall_depth")

    def _to_meters_wall(val: Any, already_meters: bool) -> Optional[float]:
        if val is None:
            return None
        fval = float(val)
        if fval <= 0.0:
            return None
        if already_meters:
            return fval
        return fval * unit_mult if (units_raw != "m" and fval > 2.0) else fval

    ext_m = _to_meters_wall(ext_w, already_meters=True)
    int_m = _to_meters_wall(int_w, already_meters=True)

    if isinstance(wd, dict):
        if ext_m is None:
            ext_m = _to_meters_wall(wd.get("exterior"), already_meters=False)
        if int_m is None:
            int_m = _to_meters_wall(wd.get("interior"), already_meters=False)
    elif wd is not None and ext_m is None:
        ext_m = _to_meters_wall(wd, already_meters=False)

    if int_m is None and ext_m is not None:
        int_m = round(0.5 * ext_m, 4)

    net_area = site_dict.get("net_area_sqm")
    gross_area = site_dict.get("gross_area_sqm")

    meta = SiteMetadata(
        source_units=units_raw,
        ext_wall_m=ext_m,
        int_wall_m=int_m,
        net_area_sqm=float(net_area) if net_area is not None and float(net_area) > 0 else None,
        gross_area_sqm=float(gross_area) if gross_area is not None and float(gross_area) > 0 else None,
        neighbor=_parse_neighbor(site_dict.get("neighbor"), coord_scale=coord_scale),
    )
    return meta, coord_scale


def _parse_element(raw: Dict[str, Any], coord_scale: float) -> RawPolygon:
    return RawPolygon(
        id=str(raw["id"]),
        type=str(raw["type"]),
        coords=np.asarray(raw["coords"], dtype=np.float64) * coord_scale,
        is_fixed=bool(raw.get("is_fixed", False)),
        connected_rooms=tuple(raw.get("connected_rooms", ())),
    )


def _from_geojson(payload: Dict[str, Any], default_plan_id: str, scale_factor: float) -> FloorplanInput:
    props = payload.get("properties") or {}
    plan_id = str(props.get("plan_id") or default_plan_id)
    site_meta, coord_scale = _parse_site(
        props.get("site"),
        top_units=props.get("units"),
        scale_factor=scale_factor,
    )

    boundary: Optional[RawPolygon] = None
    rooms: List[RawPolygon] = []
    openings: List[RawPolygon] = []

    for feat in payload.get("features", []):
        fprops = feat.get("properties") or {}
        geom = feat.get("geometry") or {}
        if geom.get("type") != "Polygon":
            continue
        rings = geom.get("coordinates") or []
        if not rings or len(rings[0]) < 3:
            continue
        el_type = str(fprops.get("type", ""))
        el = RawPolygon(
            id=str(fprops.get("id", el_type)),
            type=el_type,
            coords=np.asarray(rings[0], dtype=np.float64) * coord_scale,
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
        RawEdge(
            source=str(e["source"]),
            target=str(e["target"]),
            type=str(e.get("type", "via_door")),
        )
        for e in props.get("edges", [])
    ]
    metrics = {k: float(v) for k, v in (props.get("metrics") or {}).items()}
    return FloorplanInput(
        plan_id=plan_id,
        boundary=boundary,
        rooms=rooms,
        openings=openings,
        edges=edges,
        site=site_meta,
        metrics=metrics,
    )


def load_floorplan(
    spec_or_path: Union[str, Path, Dict[str, Any]],
    scale_factor: float = 1.0,
) -> FloorplanInput:
    """Load a generated VectorFloorplan JSON or GeoJSON and normalize all coordinates to SI meters."""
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
        return _from_geojson(payload, default_plan_id=default_id, scale_factor=scale_factor)

    site_meta, coord_scale = _parse_site(
        payload.get("site"),
        top_units=payload.get("units"),
        scale_factor=scale_factor,
    )

    bnd_raw = payload.get("boundary")
    boundary = (
        _parse_element(bnd_raw, coord_scale)
        if isinstance(bnd_raw, dict) and bnd_raw.get("coords")
        else None
    )
    rooms = [_parse_element(r, coord_scale) for r in payload.get("rooms", [])]
    openings = [_parse_element(o, coord_scale) for o in payload.get("openings", [])]
    edges = [
        RawEdge(
            source=str(e["source"]),
            target=str(e["target"]),
            type=str(e.get("type", "via_door")),
        )
        for e in payload.get("edges", [])
    ]
    metrics = {k: float(v) for k, v in (payload.get("metrics") or {}).items()}
    return FloorplanInput(
        plan_id=str(payload.get("plan_id") or default_id),
        boundary=boundary,
        rooms=rooms,
        openings=openings,
        edges=edges,
        site=site_meta,
        metrics=metrics,
    )
