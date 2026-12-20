"""Normalized furniture catalogue loader and category/symbol metadata.

Conforms to `schemas/catalogue.schema.json`, providing a dataset-agnostic interface
for future 3D-FUTURE, Amazon Berkeley Objects (ABO), or custom catalogues.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple, Union

from room_rep.loader import UNIT_TO_METERS

VALID_PLACEMENT_LAYERS = frozenset({"rug", "floor", "on_surface", "wall_mounted", "ceiling"})

# Normalize varied dataset category strings (3D-FUTURE, ABO, custom) to canonical SVG symbol keys
CATEGORY_SYMBOL_ALIASES: Dict[str, str] = {
    "bed": "bed",
    "king_bed": "bed",
    "queen_bed": "bed",
    "single_bed": "bed",
    "double_bed": "bed",
    "bunk_bed": "bed",
    "bed_frame": "bed",
    "headboard": "bed",
    "mattress": "bed",
    "sofa": "sofa",
    "couch": "sofa",
    "loveseat": "sofa",
    "sectional": "sofa",
    "three_seat_sofa": "sofa",
    "l_shaped_sofa": "sofa",
    "armchair": "armchair",
    "lounge_chair": "armchair",
    "accent_chair": "armchair",
    "recliner": "armchair",
    "bean_bag_chair": "armchair",
    "chaise_lounge": "armchair",
    "chair": "chair",
    "dining_chair": "chair",
    "office_chair": "chair",
    "stool": "stool",
    "bar_stool": "stool",
    "stool_seating": "stool",
    "ottoman": "ottoman",
    "footstool": "ottoman",
    "pouf": "ottoman",
    "dining_table": "dining_table",
    "table": "dining_table",
    "coffee_table": "coffee_table",
    "side_table": "side_table",
    "nightstand": "side_table",
    "bedside_table": "side_table",
    "end_table": "side_table",
    "console_table": "console_table",
    "entry_bench": "console_table",
    "bench": "console_table",
    "storage_bench": "console_table",
    "desk": "desk",
    "study_desk": "desk",
    "tv_stand": "tv_stand",
    "media_console": "tv_stand",
    "tv_cabinet": "tv_stand",
    "entertainment_center": "tv_stand",
    "tv": "tv",
    "television": "tv",
    "monitor": "tv",
    "wardrobe": "wardrobe",
    "closet": "wardrobe",
    "armoire": "wardrobe",
    "dresser": "dresser",
    "chest_of_drawers": "dresser",
    "sideboard": "dresser",
    "buffet": "dresser",
    "cabinet": "dresser",
    "bookshelf": "bookshelf",
    "bookcase": "bookshelf",
    "shelving_unit": "bookshelf",
    "shelf": "bookshelf",
    "storage_rack": "bookshelf",
    "kitchen_counter": "kitchen_counter",
    "counter": "kitchen_counter",
    "kitchen_island": "kitchen_counter",
    "kitchen_pantry": "wardrobe",
    "kitchen_upper_cabinet": "kitchen_upper_cabinet",
    "upper_cabinet": "kitchen_upper_cabinet",
    "kitchen_cart": "kitchen_cart",
    "bar_cart": "kitchen_cart",
    "serving_cart": "kitchen_cart",
    "stove": "stove",
    "range": "stove",
    "cooktop": "stove",
    "oven": "stove",
    "range_hood": "range_hood",
    "hood": "range_hood",
    "fridge": "fridge",
    "refrigerator": "fridge",
    "freezer": "fridge",
    "dishwasher": "dishwasher",
    "microwave": "microwave",
    "coffee_maker": "microwave",
    "toaster": "microwave",
    "blender": "generic",
    "washing_machine": "washing_machine",
    "washer": "washing_machine",
    "washer_dryer": "washing_machine",
    "dryer": "washing_machine",
    "kitchen_sink": "kitchen_sink",
    "sink": "bathroom_sink",
    "bathroom_sink": "bathroom_sink",
    "vanity": "bathroom_sink",
    "washbasin": "bathroom_sink",
    "toilet": "toilet",
    "wc": "toilet",
    "bidet": "bidet",
    "urinal": "toilet",
    "bathtub": "bathtub",
    "tub": "bathtub",
    "shower": "shower",
    "shower_enclosure": "shower",
    "towel_rack": "towel_rack",
    "toilet_paper_holder": "towel_rack",
    "radiator": "radiator",
    "fireplace": "fireplace",
    "water_heater": "fridge",
    "rug": "rug",
    "carpet": "rug",
    "area_rug": "rug",
    "mat": "rug",
    "plant": "plant",
    "potted_plant": "plant",
    "planter": "plant",
    "vase": "plant",
    "lamp": "lamp",
    "table_lamp": "lamp",
    "floor_lamp": "lamp",
    "desk_lamp": "lamp",
    "wall_sconce": "wall_sconce",
    "sconce": "wall_sconce",
    "wall_lamp": "wall_sconce",
    "vanity_light": "wall_sconce",
    "ceiling_light": "ceiling_light",
    "pendant_light": "ceiling_light",
    "chandelier": "ceiling_light",
    "flush_mount": "ceiling_light",
    "light_fixture": "ceiling_light",
    "ceiling_fan": "ceiling_fan",
    "mirror": "mirror",
    "home_mirror": "mirror",
    "wall_art": "wall_art",
    "painting": "wall_art",
    "picture_frame": "wall_art",
    "artwork": "wall_art",
    "wall_decor": "wall_art",
    "clock": "wall_art",
    "curtain": "wall_art",
    "pillow": "generic",
    "throw_pillow": "generic",
    "candle_holder": "generic",
}


_SYMBOL_MATCH_TOKENS: Tuple[str, ...] = (
    "bathtub",
    "shower",
    "bidet",
    "urinal",
    "toilet",
    "kitchen_sink",
    "bathroom_sink",
    "washbasin",
    "vanity_light",
    "vanity",
    "sink",
    "dishwasher",
    "microwave",
    "range_hood",
    "washing_machine",
    "washer_dryer",
    "dryer",
    "fridge",
    "refrigerator",
    "freezer",
    "stove",
    "cooktop",
    "kitchen_upper_cabinet",
    "upper_cabinet",
    "kitchen_cart",
    "bar_cart",
    "serving_cart",
    "kitchen_counter",
    "kitchen_island",
    "counter",
    "radiator",
    "fireplace",
    "towel_rack",
    "wardrobe",
    "armoire",
    "bookshelf",
    "bookcase",
    "shelf",
    "dresser",
    "sideboard",
    "cabinet",
    "nightstand",
    "bedside_table",
    "tv_stand",
    "media_console",
    "entertainment_center",
    "coffee_table",
    "dining_table",
    "console_table",
    "side_table",
    "end_table",
    "console",
    "desk",
    "wall_sconce",
    "sconce",
    "wall_art",
    "picture_frame",
    "ceiling_fan",
    "ceiling_light",
    "pendant_light",
    "chandelier",
    "pendant",
    "flush_mount",
    "table_lamp",
    "floor_lamp",
    "lamp",
    "armchair",
    "recliner",
    "chair",
    "ottoman",
    "footstool",
    "bar_stool",
    "stool",
    "sofa",
    "couch",
    "loveseat",
    "sectional",
    "headboard",
    "bed_frame",
    "mattress",
    "bed",
    "rug",
    "carpet",
    "planter",
    "plant",
    "vase",
    "tv",
    "table",
    "mirror",
    "bench",
)


def _normalize_token_string(value: str) -> str:
    cleaned = re.sub(r"[^a-z0-9]+", "_", value.strip().lower()).strip("_")
    return cleaned


def infer_svg_symbol(category: str, explicit_symbol: Optional[str] = None) -> str:
    """Resolve an item's category (or explicit override) to a canonical SVG symbol key."""
    if explicit_symbol:
        key = _normalize_token_string(explicit_symbol)
        return CATEGORY_SYMBOL_ALIASES.get(key, key)
    norm = _normalize_token_string(category)
    if norm in CATEGORY_SYMBOL_ALIASES:
        return CATEGORY_SYMBOL_ALIASES[norm]
    # Word-boundary token match prevents substring collisions (e.g. "oven" in "woven")
    padded = f"_{norm}_"
    for token in _SYMBOL_MATCH_TOKENS:
        if f"_{token}_" in padded:
            return CATEGORY_SYMBOL_ALIASES.get(token, token)
    return "generic"


def infer_default_allowed_layers(category: str, explicit_symbol: Optional[str] = None) -> Tuple[str, ...]:
    """Infer sensible default placement layers when a catalogue item omits `allowed_layers`."""
    norm = _normalize_token_string(category)
    sym = infer_svg_symbol(category, explicit_symbol)
    if sym == "rug":
        return ("rug",)
    if sym in ("ceiling_light", "ceiling_fan"):
        return ("ceiling",)
    if sym in ("mirror", "wall_art", "wall_sconce", "kitchen_upper_cabinet", "range_hood", "towel_rack", "radiator") or norm in ("clock", "curtain"):
        return ("wall_mounted",)
    if norm in ("table_lamp", "desk_lamp", "vase", "pillow", "throw_pillow", "candle_holder", "microwave", "coffee_maker", "toaster", "blender"):
        return ("on_surface",)
    return ("floor",)


@dataclass(frozen=True)
class CatalogueItem:
    """Single furniture model specification in SI meters (front faces +Y at rotation_deg = 0)."""

    catalogue_id: str
    name: str
    category: str
    width_m: float
    depth_m: float
    height_m: float
    allowed_rooms: Tuple[str, ...] = ()
    allowed_layers: Tuple[str, ...] = ("floor",)
    front_clearance_m: float = 0.0
    default_z_m: Optional[float] = None
    svg_symbol: str = "generic"
    color: Optional[str] = None
    styles: Tuple[str, ...] = ()
    materials: Tuple[str, ...] = ()
    brand: Optional[str] = None
    asset_ref: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "catalogue_id": self.catalogue_id,
            "name": self.name,
            "category": self.category,
            "width_m": round(float(self.width_m), 4),
            "depth_m": round(float(self.depth_m), 4),
            "height_m": round(float(self.height_m), 4),
            "svg_symbol": self.svg_symbol,
        }
        if self.allowed_rooms:
            out["allowed_rooms"] = list(self.allowed_rooms)
        if self.allowed_layers:
            out["allowed_layers"] = list(self.allowed_layers)
        if self.front_clearance_m > 0:
            out["front_clearance_m"] = round(float(self.front_clearance_m), 4)
        if self.default_z_m is not None:
            out["default_z_m"] = round(float(self.default_z_m), 4)
        if self.color:
            out["color"] = self.color
        if self.styles:
            out["styles"] = list(self.styles)
        if self.materials:
            out["materials"] = list(self.materials)
        if self.brand:
            out["brand"] = self.brand
        if self.asset_ref:
            out["asset_ref"] = dict(self.asset_ref)
        return out


@dataclass
class FurnitureCatalogue:
    """Indexed collection of normalized `CatalogueItem` entries in SI meters."""

    schema_version: str
    source_dataset: str
    items_by_id: Dict[str, CatalogueItem]

    def get(self, catalogue_id: str) -> Optional[CatalogueItem]:
        return self.items_by_id.get(catalogue_id)

    def __contains__(self, catalogue_id: str) -> bool:
        return catalogue_id in self.items_by_id

    def __len__(self) -> int:
        return len(self.items_by_id)

    def items(self) -> Iterable[CatalogueItem]:
        return self.items_by_id.values()


def load_catalogue(spec_or_path: Union[str, Path, Dict[str, Any]]) -> FurnitureCatalogue:
    """Load and validate a normalized furniture catalogue JSON into SI meters."""
    if isinstance(spec_or_path, (str, Path)):
        p = Path(spec_or_path)
        if not p.exists():
            raise FileNotFoundError(f"Furniture catalogue not found: {p}")
        payload = json.loads(p.read_text(encoding="utf-8"))
    elif isinstance(spec_or_path, dict):
        payload = spec_or_path
    else:
        raise TypeError(f"Expected file path or dict, got {type(spec_or_path).__name__}")

    if not isinstance(payload, dict) or not isinstance(payload.get("items"), list):
        raise ValueError("Furniture catalogue must be a JSON object with an 'items' list.")

    units = str(payload.get("units", "m")).strip().lower()
    if units not in UNIT_TO_METERS:
        raise ValueError(f"Unsupported catalogue units {units!r}; expected one of {list(UNIT_TO_METERS)}")
    scale = UNIT_TO_METERS[units]

    items_by_id: Dict[str, CatalogueItem] = {}
    for idx, raw in enumerate(payload["items"]):
        if not isinstance(raw, dict):
            raise ValueError(f"Catalogue item at index {idx} must be an object.")
        cid = str(raw.get("catalogue_id") or "").strip()
        if not cid:
            raise ValueError(f"Catalogue item at index {idx} is missing non-empty 'catalogue_id'.")
        if cid in items_by_id:
            raise ValueError(f"Duplicate catalogue_id {cid!r} in furniture catalogue.")

        name = str(raw.get("name") or cid).strip()
        category = str(raw.get("category") or "generic").strip()

        try:
            w = float(raw["width_m"]) * scale
            d = float(raw["depth_m"]) * scale
            h = float(raw["height_m"]) * scale
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(
                f"Catalogue item {cid!r} requires positive numeric 'width_m', 'depth_m', 'height_m'."
            ) from exc

        if w <= 0.0 or d <= 0.0 or h <= 0.0:
            raise ValueError(
                f"Catalogue item {cid!r} dimensions must be > 0, got ({w}, {d}, {h})."
            )

        raw_layers = raw.get("allowed_layers")
        if isinstance(raw_layers, list) and raw_layers:
            layers = tuple(str(x).strip().lower() for x in raw_layers if str(x).strip().lower() in VALID_PLACEMENT_LAYERS)
            if not layers:
                layers = ("floor",)
        else:
            layers = infer_default_allowed_layers(category, raw.get("svg_symbol"))

        allowed_rooms = tuple(str(r).strip().lower() for r in (raw.get("allowed_rooms") or ()))
        front_clear = max(0.0, float(raw.get("front_clearance_m", 0.0)) * scale)
        default_z = (
            max(0.0, float(raw["default_z_m"]) * scale)
            if raw.get("default_z_m") is not None
            else None
        )
        svg_symbol = infer_svg_symbol(category, raw.get("svg_symbol"))
        color = str(raw["color"]).strip() if raw.get("color") else None
        styles = tuple(str(s).strip().lower() for s in (raw.get("styles") or ()) if str(s).strip())
        materials = tuple(str(m).strip().lower() for m in (raw.get("materials") or ()) if str(m).strip())
        brand = str(raw["brand"]).strip() if raw.get("brand") else None
        asset_ref = dict(raw["asset_ref"]) if isinstance(raw.get("asset_ref"), dict) else {}

        items_by_id[cid] = CatalogueItem(
            catalogue_id=cid,
            name=name,
            category=category,
            width_m=w,
            depth_m=d,
            height_m=h,
            allowed_rooms=allowed_rooms,
            allowed_layers=layers,
            front_clearance_m=front_clear,
            default_z_m=default_z,
            svg_symbol=svg_symbol,
            color=color,
            styles=styles,
            materials=materials,
            brand=brand,
            asset_ref=asset_ref,
        )

    if not items_by_id:
        raise ValueError("Furniture catalogue contains no items.")

    return FurnitureCatalogue(
        schema_version=str(payload.get("schema_version") or "1.0"),
        source_dataset=str(payload.get("source_dataset") or "custom"),
        items_by_id=items_by_id,
    )


def load_catalogue_from_db(
    dsn: str,
    catalogue_ids: Optional[Iterable[str]] = None,
) -> FurnitureCatalogue:
    """Load normalized `CatalogueItem` entries directly from PostgreSQL (lazy DB import)."""
    from furniture_db.db import fetch_catalogue_items_payload

    payload = fetch_catalogue_items_payload(dsn=dsn, catalogue_ids=catalogue_ids)
    if not payload.get("items"):
        return FurnitureCatalogue(
            schema_version=str(payload.get("schema_version") or "1.0"),
            source_dataset=str(payload.get("source_dataset") or "postgres"),
            items_by_id={},
        )
    return load_catalogue(payload)
