"""Selective Sweet Home 3D (`.zip` / `.sh3f`) ingester + OBJ-to-GLB normalizer.

Selects ONLY interior fixtures, appliances, bathroom sanitaryware, kitchen cabinetry,
TVs, laundry machines, radiators, and fireplaces that are missing from ABO (avoiding
duplication of sofas, beds, chairs, tables, rugs, lamps, etc.).

Converts each selected multi-file `.obj` + `.mtl` + texture bundle once into a single
normalized binary glTF 2.0 `.glb` file in SI meters (+Y up, +Z front, matching ABO's
exact pivot conventions) stored under `assets/sh3d_glb/` with `storage_kind='file_path'`.
"""

from __future__ import annotations

import io
import json
import re
import tempfile
import zipfile
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from furniture_db.db import connect, init_schema
from furniture_db.embeddings import EmbeddingProvider, SentenceTransformerEmbedder
from room_rep.catalogue import infer_default_allowed_layers, infer_svg_symbol

# Categories & defaults for Sweet Home 3D items missing from ABO
# category -> (allowed_rooms, allowed_layers, front_clearance_m, semantic_descriptors)
SH3D_CATEGORY_DEFAULTS: Dict[str, Tuple[Tuple[str, ...], Tuple[str, ...], float, str]] = {
    "toilet": (("bathroom",), ("floor", "wall_mounted"), 0.60, "bathroom ceramic sanitaryware wc toilet fixture"),
    "bidet": (("bathroom",), ("floor",), 0.55, "bathroom ceramic sanitaryware bidet fixture"),
    "urinal": (("bathroom",), ("wall_mounted", "floor"), 0.55, "bathroom ceramic urinal sanitary fixture"),
    "bathtub": (("bathroom",), ("floor",), 0.60, "bathroom soaking bathtub tub sanitary fixture"),
    "shower": (("bathroom",), ("floor",), 0.60, "bathroom shower enclosure cabin stall fixture"),
    "bathroom_sink": (("bathroom",), ("floor", "wall_mounted"), 0.55, "bathroom ceramic washbasin sink lavatory fixture"),
    "vanity": (("bathroom",), ("floor", "wall_mounted"), 0.55, "bathroom vanity cabinet sink washbasin mirror storage"),
    "towel_rack": (("bathroom",), ("wall_mounted",), 0.0, "bathroom wall mounted towel rack bar rail accessory"),
    "toilet_paper_holder": (("bathroom",), ("wall_mounted",), 0.0, "bathroom wall mounted toilet paper holder dispenser accessory"),
    "kitchen_sink": (("kitchen",), ("floor",), 0.65, "kitchen sink cabinet basin counter plumbing fixture"),
    "kitchen_counter": (("kitchen",), ("floor",), 0.65, "kitchen base cabinet lower counter drawers island worktop unit"),
    "kitchen_upper_cabinet": (("kitchen",), ("wall_mounted",), 0.0, "kitchen wall mounted upper cupboard overhead storage cabinet"),
    "kitchen_pantry": (("kitchen", "storage"), ("floor",), 0.65, "kitchen tall pantry high storage cupboard cabinet"),
    "stove": (("kitchen",), ("floor", "on_surface"), 0.65, "kitchen stove cooker oven cooktop hob burner cooking appliance"),
    "range_hood": (("kitchen",), ("wall_mounted", "ceiling"), 0.0, "kitchen range hood extractor exhaust vent appliance"),
    "fridge": (("kitchen",), ("floor",), 0.70, "kitchen refrigerator fridge freezer cooling appliance"),
    "dishwasher": (("kitchen",), ("floor",), 0.70, "kitchen dishwasher dishwashing appliance"),
    "microwave": (("kitchen",), ("on_surface", "floor"), 0.45, "kitchen microwave oven heating appliance"),
    "coffee_maker": (("kitchen",), ("on_surface",), 0.0, "kitchen countertop coffee espresso maker brewer appliance"),
    "toaster": (("kitchen",), ("on_surface",), 0.0, "kitchen countertop bread toaster small appliance"),
    "blender": (("kitchen",), ("on_surface",), 0.0, "kitchen countertop blender mixer small appliance"),
    "washing_machine": (("bathroom", "kitchen", "storage"), ("floor",), 0.65, "laundry washing machine washer appliance"),
    "dryer": (("bathroom", "kitchen", "storage"), ("floor",), 0.65, "laundry clothes dryer appliance"),
    "tv": (("living", "bedroom"), ("on_surface", "wall_mounted"), 0.0, "living room bedroom flat screen television smart tv display electronics"),
    "monitor": (("bedroom", "living"), ("on_surface",), 0.0, "desk computer lcd monitor screen display electronics"),
    "radiator": (("living", "bedroom", "bathroom", "kitchen", "corridor", "foyer"), ("wall_mounted", "floor"), 0.20, "wall heating radiator towel warmer hvac fixture"),
    "fireplace": (("living", "bedroom"), ("floor",), 0.80, "living room architectural fireplace hearth"),
    "water_heater": (("bathroom", "kitchen", "storage"), ("floor", "wall_mounted"), 0.40, "electric boiler hot water heater utility appliance"),
}

_EXCLUDED_SH3D_CATEGORIES = frozenset(
    {"Doors and windows", "Vehicles", "Characters", "Exterior", "Staircases"}
)

_SKIP_NAME_PATTERNS: Tuple[re.Pattern[str], ...] = tuple(
    re.compile(p, re.I)
    for p in (
        r"\b(soap|shampoo|comb|brush|razor|lip\s*stick|perfume|tissue|flacon|cosmetics|sponge|tooth|potty)\b",
        r"\b(medicine\s+bottle|medicine\s+box|^bottle$|^tube$|hair\s+dryer|^scale$)\b",
        r"\b(grab\s+bar|folding\s+wall\s+seat|shower\s+armchair|shower\s+chair)\b",
        r"\b(clothes\s+line|clothes\s+basket|clothes\s+horse|clothes\s+heap|folded\s+clothes)\b",
        r"\b(mixer\s+tap|^faucet$|shower\s+head\s+and\s+faucet|shower\s+curtain|corner\s+shower\s+curtain)\b",
        r"\b(bread|steak|chicken|sushi|wine|carafe|bowl|plate|cup|tray|chopping\s+board|knife|utensils|kitchen\s+tools|pan|spice|oil|fruits)\b",
        r"\b(broom|bucket|vacuum|iron|ironing\s+board|gaz\s+bottle|trash\s+can|shopping\s+basket|shoe\s+cabinet)\b",
        r"\b(tv\s+stand|tv\s+center|tv\s+shelf|television\s+cabinet|contemporary\s+living\s+room|tv\s+plug|tv\s+remote|dvd\s+player|projector)\b",
        r"\b(antenna|satellite|socket|plug|outlet|intercom|laptop|ibook|imac|keyboard|mouse|pc\s+tower|printer|tablet)\b",
        r"\b(oven\s+front|stone\s+grill|bathmat|high\s+chair|bar\s+chair|bar\s+stool|bar\s+table|^stool$|^chair$|^table$|^cart$|bottles\s+rack|waitress\s+table)\b",
        r"^towel$|^mirror$|^cabinet$|^boiler$",
    )
)

_COLOR_HINTS: Dict[str, str] = {
    "red": "red",
    "gray": "grey",
    "grey": "grey",
    "white": "white",
    "black": "black",
    "wood": "brown",
    "cherry": "brown",
    "oak": "brown",
    "silver": "silver",
    "chrome": "silver",
    "stainless": "silver",
    "blue": "blue",
    "green": "green",
    "beige": "beige",
}

_MATERIAL_HINTS: Dict[str, str] = {
    "wood": "wood",
    "glass": "glass",
    "ceramic": "ceramic",
    "stone": "stone",
    "metal": "metal",
    "steel": "metal",
    "chrome": "metal",
    "marble": "marble",
}

_CATEGORY_DEFAULT_MATERIALS: Dict[str, Tuple[str, ...]] = {
    "toilet": ("ceramic",),
    "bidet": ("ceramic",),
    "urinal": ("ceramic",),
    "bathtub": ("ceramic", "acrylic"),
    "shower": ("glass", "metal"),
    "bathroom_sink": ("ceramic",),
    "kitchen_sink": ("metal",),
    "fridge": ("metal",),
    "dishwasher": ("metal",),
    "microwave": ("metal", "glass"),
    "range_hood": ("metal",),
    "stove": ("metal",),
    "washing_machine": ("metal",),
    "dryer": ("metal",),
    "radiator": ("metal",),
    "tv": ("glass", "metal"),
    "monitor": ("glass", "metal"),
}


@dataclass
class SH3DRecord:
    """Normalized Sweet Home 3D missing-fixture record ready for GLB conversion and PostgreSQL upsert."""

    catalogue_id: str
    source_dataset: str
    source_item_id: str
    slug: str
    name: str
    category: str
    svg_symbol: str
    width_m: float
    depth_m: float
    height_m: float
    front_clearance_m: float
    default_z_m: Optional[float]
    allowed_rooms: Tuple[str, ...]
    allowed_layers: Tuple[str, ...]
    styles: Tuple[str, ...]
    materials: Tuple[str, ...]
    colors: Tuple[str, ...]
    brand: Optional[str]
    zip_path: Path
    sh3f_entry: str
    obj_entry: str
    model_rotation: Optional[Tuple[float, ...]]
    pivot_mode: str
    mesh_path: Optional[str] = None
    mesh_bbox_offset_m: Optional[Tuple[float, float, float]] = None
    search_text: str = ""
    raw_metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class SH3DIngestStats:
    """Summary counters returned by Sweet Home 3D collection / ingestion."""

    total_scanned: int = 0
    selected_records: int = 0
    glbs_converted: int = 0
    glb_failures: int = 0
    category_counts: Dict[str, int] = field(default_factory=dict)


def parse_java_properties(raw_bytes: bytes) -> Dict[str, str]:
    """Parse a Sweet Home 3D `PluginFurnitureCatalog.properties` file."""
    text = raw_bytes.decode("iso-8859-1")
    props: Dict[str, str] = {}
    buf = ""
    for line in text.splitlines():
        s = line.lstrip()
        if not buf and (not s or s.startswith("#") or s.startswith("!")):
            continue
        if line.endswith("\\"):
            buf += line[:-1]
            continue
        buf += line
        parts = re.split(r"\s*[:=]\s*", buf, maxsplit=1)
        if len(parts) == 2:
            k = parts[0].strip()
            v = parts[1].strip()
            v = re.sub(r"\\u([0-9a-fA-F]{4})", lambda mo: chr(int(mo.group(1), 16)), v)
            props[k] = v
        buf = ""
    return props


def _slugify(value: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9]+", "_", value.strip()).strip("_").lower()
    return s or "item"


def classify_sh3d_missing_item(
    name: str,
    sh3d_category: str,
    tags: str,
    width_m: float,
    depth_m: float,
    height_m: float,
    elevation_m: float,
    door_or_window: bool = False,
) -> Optional[str]:
    """Classify a Sweet Home 3D item ONLY if it belongs to a category missing in ABO; else return `None`."""
    if door_or_window or sh3d_category in _EXCLUDED_SH3D_CATEGORIES:
        return None

    nm = name.strip()
    nm_low = nm.lower()
    if not nm_low:
        return None

    for rx in _SKIP_NAME_PATTERNS:
        if rx.search(nm_low):
            return None

    cat_low = sh3d_category.strip().lower()
    blob = f"{nm_low} {tags.lower()}"

    # 1. Bathroom sanitaryware & accessories
    if cat_low == "bathroom":
        if "toilet paper" in nm_low:
            return "toilet_paper_holder"
        if re.search(r"\b(toilet|wc)\b", nm_low):
            return "toilet"
        if "bidet" in nm_low:
            return "bidet"
        if "urinal" in nm_low:
            return "urinal"
        if re.search(r"\b(bathtub|bath\b)", nm_low):
            return "bathtub"
        if re.search(r"\bshower\b", nm_low) and max(width_m, depth_m) >= 0.55:
            return "shower"
        if re.search(r"\b(vanity|washbasin with cabinet|mirror cabinet|cupboard mirror|towel and medicine cabinet)\b", nm_low):
            return "vanity"
        if re.search(r"\b(washbasin|lavatory|^basin$)\b", nm_low):
            return "bathroom_sink"
        if "towel rack" in nm_low:
            return "towel_rack"
        if "radiator" in nm_low:
            return "radiator"
        return None

    # 2. Kitchen cabinetry, sinks, & appliances (plus laundry machines stored under Kitchen in SH3D)
    if cat_low == "kitchen":
        if re.search(r"\b(washing\s+machine|washer\s+dryer|washer)\b", nm_low):
            return "washing_machine"
        if re.search(r"\bdryer\b", nm_low):
            return "dryer"
        if re.search(r"\b(fridge|refrigerator|freezer)\b", nm_low):
            return "fridge"
        if "dishwasher" in nm_low:
            return "dishwasher"
        if "microwave" in nm_low:
            return "microwave"
        if re.search(r"\b(range\s+hood|^hood$)\b", nm_low):
            return "range_hood"
        if re.search(r"\b(stove|cooker|cooktop|hob|oven|cooking\s+plate)\b", nm_low):
            return "stove"
        if re.search(r"\b(sink|with\s+basin)\b", nm_low):
            return "kitchen_sink"
        if re.search(r"\b(coffee|espresso)\b", nm_low):
            return "coffee_maker"
        if "toaster" in nm_low:
            return "toaster"
        if re.search(r"\b(blender|^mixer$)\b", nm_low):
            return "blender"
        if re.search(r"\b(pantry|high\s+cabinet|china)\b", nm_low):
            return "kitchen_pantry"
        if re.search(r"\b(upper|glass\s+door\s+cabinet)\b", nm_low) or elevation_m >= 1.0:
            if re.search(r"\b(cabinet|shelves|cupboard)\b", blob):
                return "kitchen_upper_cabinet"
        if re.search(r"\b(lower|corner\s+cabinet|corner\s+shelves|drawer|island|gray\s+cabinet|red\s+cabinet)\b", nm_low):
            return "kitchen_counter"
        return None

    # 3. TVs & monitors
    if cat_low in ("living room", "office"):
        if re.search(r"\b(wall\s+flat\s+tv|curved\s+wall\s+tv|curved\s+tv|tv\s+16:9|^tv$)\b", nm_low):
            return "tv"
        if re.search(r"\bmonitor\s+lcd\b", nm_low):
            return "monitor"
        if "fireplace" in nm_low:
            return "fireplace"
        return None

    # 4. HVAC / radiators / water heaters in Miscellaneous
    if cat_low == "miscellaneous":
        if "radiator" in nm_low:
            return "radiator"
        if "water heater" in nm_low:
            return "water_heater"
        if "fireplace" in nm_low:
            return "fireplace"
        return None

    return None


def _parse_model_rotation(raw: Optional[str]) -> Optional[Tuple[float, ...]]:
    if not raw or not raw.strip():
        return None
    vals = [float(x) for x in raw.strip().split()]
    if len(vals) == 9:
        return tuple(vals)
    return None


def _infer_sh3d_pivot_and_layers(
    category: str,
    elevation_m: float,
    name: str,
    height_m: float = 0.0,
) -> Tuple[str, Tuple[str, ...], Optional[float]]:
    """Determine ABO-aligned `pivot_mode`, `allowed_layers`, and optional `default_z_m`."""
    nm_low = name.lower()
    default_layers = SH3D_CATEGORY_DEFAULTS[category][1]

    if category in ("kitchen_upper_cabinet", "range_hood", "towel_rack", "toilet_paper_holder"):
        dz = elevation_m if elevation_m > 0.01 else (1.45 if category == "kitchen_upper_cabinet" else (1.85 if category == "range_hood" else 0.70))
        return "wall", ("wall_mounted",), round(dz, 3)

    if category == "tv":
        if elevation_m >= 0.30 or "wall" in nm_low:
            return "wall", ("wall_mounted",), round(elevation_m if elevation_m > 0.01 else 1.00, 3)
        return "floor", ("on_surface", "wall_mounted"), None

    if category == "bathroom_sink" and 0.0 < height_m < 0.65 and elevation_m < 0.05:
        # Short washbasin bowls without a pedestal/cabinet are wall-hung or countertop-mounted (0.85 m rim)
        return "wall", ("wall_mounted", "on_surface"), round(max(0.35, 0.85 - height_m), 3)

    if category in ("toilet", "bathroom_sink", "vanity", "urinal", "radiator", "water_heater"):
        if elevation_m >= 0.05 or "hanged" in nm_low or "wall" in nm_low:
            return "wall", ("wall_mounted",), round(elevation_m if elevation_m > 0.01 else 0.45, 3)
        return "floor", ("floor",), None

    if category == "stove":
        if any(k in nm_low for k in ("cooktop", "hob", "cooking plate")) or (height_m_hint := False):
            return "floor", ("on_surface",), None
        if "small oven" in nm_low:
            return "floor", ("on_surface",), None
        return "floor", ("floor",), None

    if category == "microwave":
        if "cabinet" in nm_low:
            return "floor", ("floor",), None
        return "floor", ("on_surface",), None

    if category in ("coffee_maker", "toaster", "blender", "monitor"):
        return "floor", ("on_surface",), None

    return "floor", default_layers, (round(elevation_m, 3) if elevation_m > 0.01 else None)


def _infer_colors_materials_styles(name: str, category: str) -> Tuple[Tuple[str, ...], Tuple[str, ...], Tuple[str, ...]]:
    low = name.lower()
    colors = sorted({v for k, v in _COLOR_HINTS.items() if re.search(rf"\b{k}\b", low)})
    materials = list({v for k, v in _MATERIAL_HINTS.items() if re.search(rf"\b{k}\b", low)})
    for dm in _CATEGORY_DEFAULT_MATERIALS.get(category, ()):
        if dm not in materials:
            materials.append(dm)
    styles: List[str] = []
    if "modern" in low or "japanese" in low:
        styles.append("modern")
    if "contemporary" in low:
        styles.append("contemporary")
    if "traditional" in low or "classic" in low:
        styles.append("classic")
    return tuple(colors), tuple(sorted(materials)), tuple(styles)


def collect_sh3d_records(
    assets_dir: Path | str,
    *,
    id_prefix: str = "sh3d:",
    limit: Optional[int] = None,
) -> Tuple[List[SH3DRecord], SH3DIngestStats]:
    """Scan Sweet Home 3D `.zip` archives in memory and select ONLY missing-from-ABO items."""
    root = Path(assets_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Sweet Home 3D assets directory not found: {root}")

    stats = SH3DIngestStats()
    records: List[SH3DRecord] = []
    cat_counts: Dict[str, int] = defaultdict(int)
    seen_ids: set[str] = set()

    for zp in sorted(root.glob("*.zip")):
        with zipfile.ZipFile(zp, "r") as zf:
            sh_entries = [n for n in zf.namelist() if n.endswith(".sh3f")]
            if not sh_entries:
                continue
            sh_name = sh_entries[0]
            with zipfile.ZipFile(io.BytesIO(zf.read(sh_name)), "r") as inner:
                if "PluginFurnitureCatalog.properties" not in inner.namelist():
                    continue
                props = parse_java_properties(inner.read("PluginFurnitureCatalog.properties"))
                items_map: Dict[int, Dict[str, str]] = defaultdict(dict)
                for k, v in props.items():
                    if "#" in k:
                        fld, idx_s = k.rsplit("#", 1)
                        if idx_s.isdigit():
                            items_map[int(idx_s)][fld] = v

                for idx in sorted(items_map):
                    it = items_map[idx]
                    stats.total_scanned += 1
                    try:
                        width_m = float(it["width"]) / 100.0
                        depth_m = float(it["depth"]) / 100.0
                        height_m = float(it["height"]) / 100.0
                    except (KeyError, ValueError):
                        continue
                    if width_m <= 0 or depth_m <= 0 or height_m <= 0 or max(width_m, depth_m, height_m) > 5.0:
                        continue

                    elev_m = float(it.get("elevation") or 0.0) / 100.0
                    name = str(it.get("name") or "").strip()
                    sh_cat = str(it.get("category") or "").strip()
                    tags = str(it.get("tags") or "").strip()
                    is_dw = str(it.get("doorOrWindow") or "").lower() == "true"

                    category = classify_sh3d_missing_item(
                        name=name,
                        sh3d_category=sh_cat,
                        tags=tags,
                        width_m=width_m,
                        depth_m=depth_m,
                        height_m=height_m,
                        elevation_m=elev_m,
                        door_or_window=is_dw,
                    )
                    if category is None:
                        continue

                    raw_id = str(it.get("id") or f"{zp.stem}_{idx}").strip()
                    slug = _slugify(raw_id)
                    cid = f"{id_prefix}{slug}"
                    if cid in seen_ids:
                        cid = f"{cid}_{idx}"
                        slug = f"{slug}_{idx}"
                    seen_ids.add(cid)

                    obj_entry = str(it.get("model") or "").lstrip("/")
                    if not obj_entry:
                        continue

                    pivot_mode, allowed_layers, default_z_m = _infer_sh3d_pivot_and_layers(
                        category=category,
                        elevation_m=elev_m,
                        name=name,
                        height_m=height_m,
                    )
                    # Special check: flat cooktops (< 0.12 m tall) rest on_surface
                    if category == "stove" and height_m <= 0.12:
                        allowed_layers = ("on_surface",)

                    allowed_rooms, _def_layers, front_clear, desc_text = SH3D_CATEGORY_DEFAULTS[category]
                    # Bathroom radiators belong primarily in bathroom; general radiators anywhere
                    if category == "radiator" and sh_cat.lower() == "bathroom":
                        allowed_rooms = ("bathroom",)

                    colors, materials, styles = _infer_colors_materials_styles(name, category)
                    svg_symbol = infer_svg_symbol(category)

                    # Enrich search_text so semantic & FTS retrieval works smoothly for style/room queries
                    clean_tags = [
                        t.strip()
                        for t in tags.split(",")
                        if t.strip() and t.strip().lower() not in ("blend swap", "okh", "scpts", "snps")
                    ]
                    search_parts = [
                        name,
                        category.replace("_", " "),
                        desc_text,
                        " ".join(clean_tags),
                        " ".join(materials),
                        " ".join(colors),
                        " ".join(styles),
                    ]
                    search_text = " | ".join(p for p in search_parts if p)

                    records.append(
                        SH3DRecord(
                            catalogue_id=cid,
                            source_dataset="sweethome3d",
                            source_item_id=raw_id,
                            slug=slug,
                            name=name,
                            category=category,
                            svg_symbol=svg_symbol,
                            width_m=round(width_m, 4),
                            depth_m=round(depth_m, 4),
                            height_m=round(height_m, 4),
                            front_clearance_m=front_clear,
                            default_z_m=default_z_m,
                            allowed_rooms=allowed_rooms,
                            allowed_layers=allowed_layers,
                            styles=styles,
                            materials=materials,
                            colors=colors,
                            brand=str(it.get("creator") or "").strip() or None,
                            zip_path=zp,
                            sh3f_entry=sh_name,
                            obj_entry=obj_entry,
                            model_rotation=_parse_model_rotation(it.get("modelRotation")),
                            pivot_mode=pivot_mode,
                            search_text=search_text,
                            raw_metadata={
                                "sh3d_archive": zp.name,
                                "sh3d_category": sh_cat,
                                "tags": clean_tags,
                                "license": it.get("license"),
                                "creator": it.get("creator"),
                                "elevation_cm": it.get("elevation"),
                                "drop_on_top_elevation_cm": it.get("dropOnTopElevation"),
                                "orig_obj_entry": obj_entry,
                            },
                        )
                    )
                    cat_counts[category] += 1
                    if limit is not None and len(records) >= limit:
                        break
        if limit is not None and len(records) >= limit:
            break

    stats.selected_records = len(records)
    stats.category_counts = dict(sorted(cat_counts.items(), key=lambda kv: (-kv[1], kv[0])))
    return records, stats


def convert_sh3d_obj_to_glb(
    inner_zip: zipfile.ZipFile,
    rec: SH3DRecord,
    out_glb_path: Path,
) -> Tuple[float, float, float]:
    """Extract one item's `.obj`/`.mtl`/textures to a temp dir, normalize to ABO glTF conventions, and export `.glb`.

    Returns the normalized mesh AABB center offset `(cx, cy, cz)` in meters.
    """
    try:
        import trimesh  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "Converting Sweet Home 3D OBJ models to GLB requires 'trimesh'. "
            "Install with: pip install 'trimesh>=4.0.0'"
        ) from exc

    obj_entry = rec.obj_entry
    parent_prefix = obj_entry.rsplit("/", 1)[0] + "/" if "/" in obj_entry else ""

    with tempfile.TemporaryDirectory(prefix="sh3d_conv_") as tmp_dir:
        tmp_root = Path(tmp_dir)
        # Extract the OBJ + all sibling MTL/texture assets in its folder (or matching basename for flat entries)
        obj_stem = Path(obj_entry).stem
        extracted_obj: Optional[Path] = None
        for member in inner_zip.namelist():
            if member.endswith("/"):
                continue
            in_same_folder = bool(parent_prefix) and member.startswith(parent_prefix)
            # Some Contributions models sit directly in `contributions/<name>.obj` alongside `<name>.mtl`
            is_flat_sibling = (
                parent_prefix == "contributions/"
                and member.startswith("contributions/")
                and (member == obj_entry or Path(member).stem == obj_stem)
            )
            if (in_same_folder and parent_prefix != "contributions/") or is_flat_sibling:
                rel = member[len(parent_prefix) :] if parent_prefix else member
                dest = tmp_root / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                raw_bytes = inner_zip.read(member)
                # Transcode non-UTF-8 Latin-1 OBJ/MTL text files to clean UTF-8 so trimesh never needs charset_normalizer
                if dest.suffix.lower() in (".obj", ".mtl"):
                    try:
                        raw_bytes.decode("utf-8")
                    except UnicodeDecodeError:
                        raw_bytes = raw_bytes.decode("latin-1", errors="replace").encode("utf-8")
                dest.write_bytes(raw_bytes)
                if member == obj_entry:
                    extracted_obj = dest

        if extracted_obj is None or not extracted_obj.is_file():
            raise FileNotFoundError(f"OBJ entry {obj_entry!r} not found in {rec.sh3f_entry}")

        # Also extract any referenced texture images from MTL if stored in parent contributions/ folder
        mtl_candidates = list(extracted_obj.parent.glob("*.mtl"))
        if parent_prefix == "contributions/" and mtl_candidates:
            all_names = set(inner_zip.namelist())
            for mtl_p in mtl_candidates:
                for line in mtl_p.read_text(encoding="latin-1", errors="replace").splitlines():
                    low = line.strip().lower()
                    if low.startswith(("map_kd ", "map_bump ", "map_ks ", "map_d ", "bump ")):
                        tex_name = line.strip().split()[-1].replace("\\", "/").lstrip("/")
                        cand = f"contributions/{tex_name}"
                        if cand in all_names:
                            dest_tex = tmp_root / tex_name
                            dest_tex.parent.mkdir(parents=True, exist_ok=True)
                            dest_tex.write_bytes(inner_zip.read(cand))

        loaded = trimesh.load(str(extracted_obj), force="scene", process=False)
        if not isinstance(loaded, trimesh.Scene):
            scene = trimesh.Scene([loaded])
        else:
            scene = loaded

        if len(scene.geometry) == 0:
            raise ValueError(f"Empty geometry loaded from {obj_entry}")

        # 1. Apply Sweet Home 3D 3x3 modelRotation if specified
        if rec.model_rotation is not None:
            rot4 = np.eye(4, dtype=np.float64)
            rot4[:3, :3] = np.asarray(rec.model_rotation, dtype=np.float64).reshape(3, 3)
            scene.apply_transform(rot4)

        bounds = scene.bounds
        if bounds is None:
            raise ValueError(f"Could not compute bounding box for {obj_entry}")
        bmin, bmax = np.asarray(bounds[0], dtype=np.float64), np.asarray(bounds[1], dtype=np.float64)
        ext = bmax - bmin

        # 2. Scale to exact Sweet Home 3D metric dimensions (X=width_m, Y=height_m, Z=depth_m)
        target = np.array([rec.width_m, rec.height_m, rec.depth_m], dtype=np.float64)
        scale_vec = np.where(ext > 1e-6, target / ext, 1.0)
        scale4 = np.eye(4, dtype=np.float64)
        scale4[0, 0], scale4[1, 1], scale4[2, 2] = scale_vec
        scene.apply_transform(scale4)

        # 3. Translate to ABO-compatible glTF pivot convention
        bmin2, bmax2 = np.asarray(scene.bounds[0], dtype=np.float64), np.asarray(scene.bounds[1], dtype=np.float64)
        cx = 0.5 * (bmin2[0] + bmax2[0])
        cy = 0.5 * (bmin2[1] + bmax2[1])
        cz = 0.5 * (bmin2[2] + bmax2[2])

        if rec.pivot_mode == "wall":
            # Backside aligns with Z=0, centered in X and Y
            tx, ty, tz = -cx, -cy, -bmin2[2]
        elif rec.pivot_mode == "ceiling":
            # Hangs down from Y=0, centered in X and Z
            tx, ty, tz = -cx, -bmax2[1], -cz
        else:
            # Floor/surface standing on Y=0, centered in X and Z
            tx, ty, tz = -cx, -bmin2[1], -cz

        trans4 = np.eye(4, dtype=np.float64)
        trans4[:3, 3] = [tx, ty, tz]
        scene.apply_transform(trans4)

        # Bake all node transforms directly into mesh vertices so GLB has identity nodes
        # and exact metric POSITION accessor bounds (matching ABO's glTF 2.0 layout).
        baked_meshes = scene.dump()
        baked_scene = trimesh.Scene()
        for idx_m, m in enumerate(baked_meshes):
            baked_scene.add_geometry(m, node_name=f"part_{idx_m}", geom_name=f"geom_{idx_m}")

        final_min, final_max = np.asarray(baked_scene.bounds[0], dtype=np.float64), np.asarray(baked_scene.bounds[1], dtype=np.float64)
        bbox_center = (
            round(float(0.5 * (final_min[0] + final_max[0])), 4),
            round(float(0.5 * (final_min[1] + final_max[1])), 4),
            round(float(0.5 * (final_min[2] + final_max[2])), 4),
        )

        out_glb_path.parent.mkdir(parents=True, exist_ok=True)
        glb_bytes = baked_scene.export(file_type="glb")
        out_glb_path.write_bytes(glb_bytes)
        return bbox_center


_SH3D_UPSERT_SQL = """
INSERT INTO furniture_items (
    catalogue_id, source_dataset, source_item_id, name, category, svg_symbol,
    width_m, depth_m, height_m, front_clearance_m, default_z_m,
    allowed_rooms, allowed_layers, styles, materials, colors, color_hex, brand,
    storage_kind, archive_path, mesh_path, tar_offset, tar_size,
    up_axis, front_axis, pivot_mode, mesh_bbox_offset_m,
    search_text, embedding, raw_metadata, updated_at
) VALUES (
    %(catalogue_id)s, %(source_dataset)s, %(source_item_id)s, %(name)s, %(category)s, %(svg_symbol)s,
    %(width_m)s, %(depth_m)s, %(height_m)s, %(front_clearance_m)s, %(default_z_m)s,
    %(allowed_rooms)s, %(allowed_layers)s, %(styles)s, %(materials)s, %(colors)s, %(color_hex)s, %(brand)s,
    %(storage_kind)s, %(archive_path)s, %(mesh_path)s, %(tar_offset)s, %(tar_size)s,
    %(up_axis)s, %(front_axis)s, %(pivot_mode)s, %(mesh_bbox_offset_m)s,
    %(search_text)s, %(embedding)s, %(raw_metadata)s::jsonb, NOW()
)
ON CONFLICT (catalogue_id) DO UPDATE SET
    source_dataset = EXCLUDED.source_dataset,
    source_item_id = EXCLUDED.source_item_id,
    name = EXCLUDED.name,
    category = EXCLUDED.category,
    svg_symbol = EXCLUDED.svg_symbol,
    width_m = EXCLUDED.width_m,
    depth_m = EXCLUDED.depth_m,
    height_m = EXCLUDED.height_m,
    front_clearance_m = EXCLUDED.front_clearance_m,
    default_z_m = EXCLUDED.default_z_m,
    allowed_rooms = EXCLUDED.allowed_rooms,
    allowed_layers = EXCLUDED.allowed_layers,
    styles = EXCLUDED.styles,
    materials = EXCLUDED.materials,
    colors = EXCLUDED.colors,
    color_hex = EXCLUDED.color_hex,
    brand = EXCLUDED.brand,
    storage_kind = EXCLUDED.storage_kind,
    archive_path = EXCLUDED.archive_path,
    mesh_path = EXCLUDED.mesh_path,
    tar_offset = EXCLUDED.tar_offset,
    tar_size = EXCLUDED.tar_size,
    up_axis = EXCLUDED.up_axis,
    front_axis = EXCLUDED.front_axis,
    pivot_mode = EXCLUDED.pivot_mode,
    mesh_bbox_offset_m = EXCLUDED.mesh_bbox_offset_m,
    search_text = EXCLUDED.search_text,
    embedding = COALESCE(EXCLUDED.embedding, furniture_items.embedding),
    raw_metadata = EXCLUDED.raw_metadata,
    updated_at = NOW();
"""


def ingest_sh3d_to_postgres(
    assets_dir: Path | str,
    glb_out_dir: Path | str = "assets/sh3d_glb",
    dsn: Optional[str] = None,
    *,
    convert_glb: bool = True,
    compute_embeddings: bool = True,
    embedder: Optional[EmbeddingProvider] = None,
    batch_size: int = 64,
    id_prefix: str = "sh3d:",
    limit: Optional[int] = None,
) -> SH3DIngestStats:
    """Convert selected Sweet Home 3D missing-from-ABO models to normalized `.glb` and upsert into PostgreSQL."""
    init_schema(dsn)
    records, stats = collect_sh3d_records(assets_dir, id_prefix=id_prefix, limit=limit)
    if not records:
        return stats

    out_root = Path(glb_out_dir)
    if convert_glb:
        out_root.mkdir(parents=True, exist_ok=True)
        # Group by zip to open each archive once
        by_zip: Dict[Path, List[SH3DRecord]] = defaultdict(list)
        for rec in records:
            by_zip[rec.zip_path].append(rec)

        for zp, group in by_zip.items():
            with zipfile.ZipFile(zp, "r") as zf:
                sh_name = group[0].sh3f_entry
                with zipfile.ZipFile(io.BytesIO(zf.read(sh_name)), "r") as inner:
                    for rec in group:
                        dest_glb = out_root / f"{rec.slug}.glb"
                        try:
                            bbox_off = convert_sh3d_obj_to_glb(inner, rec, dest_glb)
                            rec.mesh_path = str(dest_glb)
                            rec.mesh_bbox_offset_m = bbox_off
                            stats.glbs_converted += 1
                        except Exception as exc:
                            stats.glb_failures += 1
                            rec.raw_metadata["glb_conversion_error"] = str(exc)

    vectors: List[Optional[List[float]]] = [None] * len(records)
    if compute_embeddings:
        emb = embedder if embedder is not None else SentenceTransformerEmbedder()
        vectors = emb.encode([r.search_text for r in records], batch_size=batch_size)

    with connect(dsn) as conn:
        with conn.cursor() as cur:
            for start in range(0, len(records), batch_size):
                chunk_recs = records[start : start + batch_size]
                chunk_vecs = vectors[start : start + batch_size]
                params_batch = []
                for rec, vec in zip(chunk_recs, chunk_vecs):
                    has_file = bool(rec.mesh_path)
                    params_batch.append(
                        {
                            "catalogue_id": rec.catalogue_id,
                            "source_dataset": rec.source_dataset,
                            "source_item_id": rec.source_item_id,
                            "name": rec.name,
                            "category": rec.category,
                            "svg_symbol": rec.svg_symbol,
                            "width_m": rec.width_m,
                            "depth_m": rec.depth_m,
                            "height_m": rec.height_m,
                            "front_clearance_m": rec.front_clearance_m,
                            "default_z_m": rec.default_z_m,
                            "allowed_rooms": list(rec.allowed_rooms),
                            "allowed_layers": list(rec.allowed_layers),
                            "styles": list(rec.styles),
                            "materials": list(rec.materials),
                            "colors": list(rec.colors),
                            "color_hex": None,
                            "brand": rec.brand,
                            "storage_kind": "file_path" if has_file else None,
                            "archive_path": None,
                            "mesh_path": rec.mesh_path,
                            "tar_offset": None,
                            "tar_size": None,
                            "up_axis": "+Y",
                            "front_axis": "+Z",
                            "pivot_mode": rec.pivot_mode,
                            "mesh_bbox_offset_m": list(rec.mesh_bbox_offset_m) if rec.mesh_bbox_offset_m else None,
                            "search_text": rec.search_text,
                            "embedding": vec,
                            "raw_metadata": json.dumps(rec.raw_metadata, ensure_ascii=False),
                        }
                    )
                cur.executemany(_SH3D_UPSERT_SQL, params_batch)
        conn.commit()

    return stats
