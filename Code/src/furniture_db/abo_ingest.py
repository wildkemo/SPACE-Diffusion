"""Zero-extraction streaming ingester for Amazon Berkeley Objects (ABO) into PostgreSQL.

Reads directly from `abo-listings.tar` and `abo-3dmodels.tar` in memory without extracting
or modifying either archive, records exact `(tar_offset, tar_size)` byte pointers for O(1)
`.glb` access, optionally scans each `.glb`'s JSON header chunk for exact `pivot_mode` and
mesh AABB center offset, normalizes multilingual metadata & interior design styles, and
upserts into the multi-dataset `furniture_items` PostgreSQL table.
"""

from __future__ import annotations

import csv
import gzip
import io
import json
import re
import struct
import tarfile
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

from furniture_db.db import connect, init_schema
from furniture_db.embeddings import EmbeddingProvider, SentenceTransformerEmbedder
from room_rep.catalogue import infer_default_allowed_layers, infer_svg_symbol

# Non-interior / non-furnishing ABO product_types to always exclude
EXCLUDED_PRODUCT_TYPES = frozenset(
    {
        "ANIMAL_COLLAR",
        "AUTO_ACCESSORY",
        "BATTERY",
        "BISS",
        "BUILDING_MATERIAL",
        "CE_ACCESSORY",
        "CELLULAR_PHONE_CASE",
        "COMPUTER_ADD_ON",
        "CONSUMER_ELECTRONICS",
        "DISHWARE_BOWL",
        "DRINK_COASTER",
        "DRINKING_CUP",
        "ELECTRONIC_ADAPTER",
        "ELECTRONIC_CABLE",
        "EXERCISE_MAT",
        "FLAT_SCREEN_DISPLAY_MOUNT",
        "FREESTANDING_SHELTER",
        "FURNITURE_COVER",
        "HANDBAG",
        "INSTRUMENT_PARTS_AND_ACCESSORIES",
        "JANITORIAL_SUPPLY",
        "JAR",
        "LADDER",
        "MOUSE_PAD",
        "MULTIPORT_HUB",
        "OFFICE_PRODUCTS",
        "PAPER_PRODUCT",
        "PLACEMAT",
        "PORTABLE_ELECTRONIC_DEVICE_COVER",
        "PORTABLE_ELECTRONIC_DEVICE_MOUNT",
        "PORTABLE_ELECTRONIC_DEVICE_STAND",
        "PROFESSIONAL_HEALTHCARE",
        "SAUTE_FRY_PAN",
        "SOUND_AND_RECORDING_EQUIPMENT",
        "SPORTING_GOODS",
        "STORAGE_HOOK",
        "TOOLS",
        "WIRELESS_ACCESSORY",
        "WRITING_BOARD",
    }
)

# Controlled interior design style vocabulary (canonical_key -> regex patterns across EN + EU languages)
CANONICAL_STYLE_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("mid_century_modern", re.compile(r"\bmid[\s\-]?century\b", re.I)),
    ("modern", re.compile(r"\b(modern|moderno|moderne|moderna)\b", re.I)),
    ("contemporary", re.compile(r"\b(contemporary|contemporáneo|contemporain|zeitgenössisch)\b", re.I)),
    ("transitional", re.compile(r"\btransitional\b", re.I)),
    ("traditional", re.compile(r"\b(traditional|tradicional|traditionnel|traditionell)\b", re.I)),
    ("classic", re.compile(r"\b(classic|clásico|classique|klassisch|classico)\b", re.I)),
    ("industrial", re.compile(r"\b(industrial|industriel|industriell|industriale)\b", re.I)),
    ("rustic", re.compile(r"\b(rustic|rústico|rustique|rustikal|rustico)\b", re.I)),
    ("farmhouse", re.compile(r"\b(farmhouse|country[\s\-]?house|landhaus)\b", re.I)),
    ("bohemian", re.compile(r"\b(bohemian|boho|bohème)\b", re.I)),
    ("minimalist", re.compile(r"\b(minimalist|minimalista|minimaliste|minimalistisch)\b", re.I)),
    ("scandinavian", re.compile(r"\b(scandinavian|scandi|nordic|skandinavisch|scandinave|nórdico)\b", re.I)),
    ("coastal", re.compile(r"\b(coastal|nautical|beach)\b", re.I)),
    ("glam", re.compile(r"\b(glam|glamour|luxury|luxe)\b", re.I)),
    ("art_deco", re.compile(r"\bart[\s\-]?deco\b", re.I)),
    ("vintage", re.compile(r"\b(vintage|retro)\b", re.I)),
    ("antique", re.compile(r"\b(antique|antiguo|antik)\b", re.I)),
    ("abstract", re.compile(r"\b(abstract|abstracto|abstrait|abstrakt)\b", re.I)),
    ("geometric", re.compile(r"\b(geometric|geométrico|géométrique|geometrisch)\b", re.I)),
    ("casual", re.compile(r"\bcasual\b", re.I)),
    ("country", re.compile(r"\bcountry\b", re.I)),
    ("craftsman", re.compile(r"\b(craftsman|mission)\b", re.I)),
    ("tropical", re.compile(r"\btropical\b", re.I)),
    ("oriental", re.compile(r"\b(oriental|persian|moroccan|chinoiserie|asian|japandi)\b", re.I)),
)

# Normalize multilingual material tokens into clean English tags
MATERIAL_NORMALIZATION: Dict[str, str] = {
    "wood": "wood",
    "solid wood": "wood",
    "engineered wood": "engineered_wood",
    "oak": "wood",
    "walnut": "wood",
    "pine": "wood",
    "mango wood": "wood",
    "acacia": "wood",
    "beech": "wood",
    "rubberwood": "wood",
    "chipboard": "engineered_wood",
    "mdf": "engineered_wood",
    "particle board": "engineered_wood",
    "plywood": "wood",
    "bamboo": "bamboo",
    "rattan": "rattan",
    "wicker": "wicker",
    "madera": "wood",
    "holz": "wood",
    "bois": "wood",
    "legno": "wood",
    "木头": "wood",
    "木": "wood",
    "metal": "metal",
    "steel": "metal",
    "iron": "metal",
    "brass": "brass",
    "aluminum": "metal",
    "aluminium": "metal",
    "chrome": "metal",
    "nickel": "metal",
    "metall": "metal",
    "métal": "metal",
    "metallo": "metal",
    "金属": "metal",
    "fabric": "fabric",
    "polyester": "fabric",
    "linen": "linen",
    "cotton": "cotton",
    "velvet": "velvet",
    "microfiber": "fabric",
    "chenille": "fabric",
    "boucle": "fabric",
    "wool": "wool",
    "jute": "jute",
    "polypropylene": "polypropylene",
    "nylon": "nylon",
    "canvas": "canvas",
    "tela": "fabric",
    "stoff": "fabric",
    "tissu": "fabric",
    "tessuto": "fabric",
    "涤纶": "fabric",
    "leather": "leather",
    "faux leather": "faux_leather",
    "leatherette": "faux_leather",
    "bonded leather": "leather",
    "pu leather": "faux_leather",
    "cuero": "leather",
    "leder": "leather",
    "cuir": "leather",
    "pelle": "leather",
    "皮革": "leather",
    "glass": "glass",
    "tempered glass": "glass",
    "glas": "glass",
    "verre": "glass",
    "vetro": "glass",
    "vidrio": "glass",
    "marble": "marble",
    "stone": "stone",
    "ceramic": "ceramic",
    "porcelain": "ceramic",
    "terracotta": "ceramic",
    "concrete": "concrete",
    "陶瓷": "ceramic",
    "灰石色": "stone",
    "plastic": "plastic",
    "acrylic": "acrylic",
    "resin": "resin",
    "foam": "foam",
}

# Normalize multilingual color words into canonical lowercase English color names
COLOR_NORMALIZATION: Dict[str, str] = {
    "black": "black",
    "negro": "black",
    "schwarz": "black",
    "noir": "black",
    "nero": "black",
    "블랙": "black",
    "黑色": "black",
    "white": "white",
    "blanco": "white",
    "weiß": "white",
    "weiss": "white",
    "blanc": "white",
    "bianco": "white",
    "화이트": "white",
    "白色": "white",
    "ivory": "ivory",
    "cream": "cream",
    "off-white": "ivory",
    "grey": "grey",
    "gray": "grey",
    "gris": "grey",
    "grau": "grey",
    "grigio": "grey",
    "charcoal": "grey",
    "slate": "grey",
    "그레이": "grey",
    "灰色": "grey",
    "beige": "beige",
    "taupe": "taupe",
    "tan": "tan",
    "sand": "beige",
    "khaki": "beige",
    "oatmeal": "beige",
    "natural": "natural",
    "베이지": "beige",
    "brown": "brown",
    "espresso": "brown",
    "walnut": "brown",
    "oak": "brown",
    "cognac": "brown",
    "chestnut": "brown",
    "marrón": "brown",
    "braun": "brown",
    "marron": "brown",
    "marrone": "brown",
    "브라운": "brown",
    "棕色": "brown",
    "blue": "blue",
    "navy": "navy",
    "teal": "teal",
    "turquoise": "teal",
    "azul": "blue",
    "blau": "blue",
    "bleu": "blue",
    "blu": "blue",
    "블루": "blue",
    "蓝色": "blue",
    "green": "green",
    "emerald": "green",
    "olive": "green",
    "sage": "green",
    "verde": "green",
    "grün": "green",
    "vert": "green",
    "그린": "green",
    "绿色": "green",
    "red": "red",
    "burgundy": "red",
    "maroon": "red",
    "crimson": "red",
    "rojo": "red",
    "rot": "red",
    "rouge": "red",
    "rosso": "red",
    "pink": "pink",
    "blush": "pink",
    "rose": "pink",
    "rosa": "pink",
    "yellow": "yellow",
    "mustard": "yellow",
    "gold": "gold",
    "brass": "gold",
    "amarillo": "yellow",
    "gelb": "yellow",
    "jaune": "yellow",
    "giallo": "yellow",
    "orange": "orange",
    "rust": "orange",
    "terracotta": "orange",
    "coral": "orange",
    "purple": "purple",
    "plum": "purple",
    "violet": "purple",
    "silver": "silver",
    "chrome": "silver",
    "nickel": "silver",
    "bronze": "bronze",
    "copper": "copper",
    "clear": "clear",
    "multi": "multicolor",
    "multicolor": "multicolor",
}

# Default room suitability, placement layer, and front clearance per canonical category
CATEGORY_DEFAULTS: Dict[str, Tuple[Tuple[str, ...], Tuple[str, ...], float]] = {
    # category -> (allowed_rooms, allowed_layers, front_clearance_m)
    "sofa": (("living",), ("floor",), 0.60),
    "loveseat": (("living", "bedroom"), ("floor",), 0.60),
    "sectional": (("living",), ("floor",), 0.60),
    "armchair": (("living", "bedroom", "foyer"), ("floor",), 0.50),
    "recliner": (("living", "bedroom"), ("floor",), 0.60),
    "chair": (("living", "kitchen", "bedroom", "balcony"), ("floor",), 0.45),
    "dining_chair": (("living", "kitchen"), ("floor",), 0.45),
    "office_chair": (("bedroom", "living"), ("floor",), 0.50),
    "bar_stool": (("kitchen", "living"), ("floor",), 0.40),
    "stool": (("living", "kitchen", "bedroom", "bathroom", "balcony"), ("floor",), 0.35),
    "ottoman": (("living", "bedroom", "foyer"), ("floor",), 0.30),
    "bench": (("foyer", "bedroom", "living", "corridor", "balcony"), ("floor",), 0.40),
    "bean_bag_chair": (("living", "bedroom"), ("floor",), 0.30),
    "coffee_table": (("living",), ("floor",), 0.0),
    "dining_table": (("living", "kitchen"), ("floor",), 0.70),
    "side_table": (("living", "bedroom", "balcony"), ("floor",), 0.0),
    "nightstand": (("bedroom",), ("floor",), 0.35),
    "console_table": (("foyer", "corridor", "living", "bedroom"), ("floor",), 0.40),
    "desk": (("bedroom", "living"), ("floor",), 0.65),
    "bed": (("bedroom",), ("floor",), 0.60),
    "bed_frame": (("bedroom",), ("floor",), 0.60),
    "headboard": (("bedroom",), ("floor", "wall_mounted"), 0.0),
    "mattress": (("bedroom",), ("on_surface", "floor"), 0.0),
    "wardrobe": (("bedroom", "foyer", "storage"), ("floor",), 0.65),
    "dresser": (("bedroom", "living", "foyer"), ("floor",), 0.55),
    "sideboard": (("living", "kitchen", "foyer"), ("floor",), 0.55),
    "cabinet": (("living", "bedroom", "kitchen", "bathroom", "storage", "foyer"), ("floor",), 0.50),
    "tv_stand": (("living", "bedroom"), ("floor",), 0.50),
    "bookshelf": (("living", "bedroom", "corridor", "storage"), ("floor",), 0.45),
    "shelf": (("living", "bedroom", "bathroom", "kitchen", "storage", "foyer"), ("floor", "wall_mounted"), 0.35),
    "kitchen_cart": (("kitchen", "living"), ("floor",), 0.45),
    "vanity": (("bathroom", "bedroom"), ("floor",), 0.55),
    "rug": (("living", "bedroom", "foyer", "corridor", "kitchen", "bathroom"), ("rug",), 0.0),
    "floor_lamp": (("living", "bedroom", "foyer"), ("floor",), 0.0),
    "table_lamp": (("living", "bedroom", "foyer"), ("on_surface",), 0.0),
    "wall_sconce": (("living", "bedroom", "bathroom", "corridor", "foyer"), ("wall_mounted",), 0.0),
    "ceiling_light": (("living", "bedroom", "kitchen", "bathroom", "corridor", "foyer"), ("ceiling",), 0.0),
    "ceiling_fan": (("living", "bedroom"), ("ceiling",), 0.0),
    "mirror": (("bathroom", "bedroom", "foyer", "living", "corridor"), ("wall_mounted", "floor"), 0.0),
    "wall_art": (("living", "bedroom", "foyer", "corridor", "kitchen", "bathroom"), ("wall_mounted",), 0.0),
    "clock": (("living", "kitchen", "bedroom", "foyer"), ("wall_mounted", "on_surface"), 0.0),
    "curtain": (("living", "bedroom"), ("wall_mounted",), 0.0),
    "planter": (("living", "balcony", "foyer", "bedroom", "bathroom"), ("floor", "on_surface"), 0.0),
    "vase": (("living", "bedroom", "kitchen", "foyer", "bathroom"), ("on_surface",), 0.0),
    "pillow": (("living", "bedroom"), ("on_surface",), 0.0),
    "candle_holder": (("living", "bedroom", "bathroom"), ("on_surface",), 0.0),
    "storage_box": (("bedroom", "storage", "living", "foyer"), ("floor", "on_surface"), 0.0),
}

_EN_LOCALE_PREFERENCE = ("en_US", "en_GB", "en_CA", "en_AU", "en_IN", "en_SG", "en_AE")


@dataclass
class ABORecord:
    """Normalized interior furniture record extracted from ABO archives ready for PostgreSQL upsert."""

    catalogue_id: str
    source_dataset: str
    source_item_id: str
    name: str
    category: str
    svg_symbol: str
    width_m: float
    depth_m: float
    height_m: float
    front_clearance_m: float
    allowed_rooms: Tuple[str, ...]
    allowed_layers: Tuple[str, ...]
    styles: Tuple[str, ...]
    materials: Tuple[str, ...]
    colors: Tuple[str, ...]
    color_hex: Optional[str]
    brand: Optional[str]
    storage_kind: str
    archive_path: str
    mesh_path: str
    tar_offset: Optional[int]
    tar_size: Optional[int]
    up_axis: str
    front_axis: str
    pivot_mode: str
    mesh_bbox_offset_m: Optional[Tuple[float, float, float]]
    search_text: str
    raw_metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class IngestStats:
    """Summary counters returned by `ingest_abo_to_postgres` or `collect_abo_records`."""

    total_3d_models: int = 0
    kept_records: int = 0
    skipped_excluded_type: int = 0
    skipped_unclassified: int = 0
    skipped_bad_scale: int = 0
    skipped_missing_listing: int = 0
    glb_headers_scanned: int = 0
    category_counts: Dict[str, int] = field(default_factory=dict)


def _pick_localized_strings(entries: Any, max_values: int = 3) -> List[str]:
    """Select English entries first from an ABO multilingual list, falling back to any locale."""
    if not isinstance(entries, list) or not entries:
        return []
    by_lang: Dict[str, List[str]] = defaultdict(list)
    fallback: List[str] = []
    for item in entries:
        if isinstance(item, dict):
            val = str(item.get("value") or "").strip()
            if not val:
                continue
            lang = str(item.get("language_tag") or "").strip()
            if lang:
                by_lang[lang].append(val)
            fallback.append(val)
        elif isinstance(item, str) and item.strip():
            fallback.append(item.strip())

    for pref in _EN_LOCALE_PREFERENCE:
        if by_lang.get(pref):
            return by_lang[pref][:max_values]
    for lang, vals in by_lang.items():
        if lang.lower().startswith("en") and vals:
            return vals[:max_values]
    return fallback[:max_values]


def _all_localized_values(entries: Any) -> List[str]:
    if not isinstance(entries, list):
        return []
    out: List[str] = []
    for item in entries:
        if isinstance(item, dict):
            val = str(item.get("value") or "").strip()
            if val:
                out.append(val)
            for sv in item.get("standardized_values") or ():
                s = str(sv).strip()
                if s:
                    out.append(s)
        elif isinstance(item, str) and item.strip():
            out.append(item.strip())
    return out


def _extract_product_type(listing: Dict[str, Any]) -> str:
    pts = listing.get("product_type")
    if isinstance(pts, list) and pts:
        first = pts[0]
        if isinstance(first, dict):
            return str(first.get("value") or "").strip().upper()
        return str(first).strip().upper()
    if isinstance(pts, str):
        return pts.strip().upper()
    return ""


def _extract_node_names(listing: Dict[str, Any]) -> List[str]:
    out: List[str] = []
    for nd in listing.get("node") or ():
        if isinstance(nd, dict):
            # Actual ABO JSON uses "node_name" (README mistakenly wrote "path")
            nn = str(nd.get("node_name") or nd.get("path") or "").strip()
            if nn:
                out.append(nn)
    return out


def _choose_best_listing(listings: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Pick the best regional listing when a 3D model appears across multiple marketplaces."""
    if len(listings) == 1:
        return listings[0]

    def _score(obj: Dict[str, Any]) -> Tuple[int, int, int]:
        country = str(obj.get("country") or "").upper()
        c_rank = {"US": 5, "GB": 4, "CA": 3, "AU": 2, "IN": 1}.get(country, 0)
        has_en = 1 if any(
            isinstance(n, dict) and str(n.get("language_tag") or "").lower().startswith("en")
            for n in (obj.get("item_name") or ())
        ) else 0
        has_bullets = len(obj.get("bullet_point") or ())
        return (c_rank, has_en, has_bullets)

    return max(listings, key=_score)


def parse_glb_header_from_stream(stream: io.BufferedIOBase | Any) -> Tuple[str, Optional[Tuple[float, float, float]]]:
    """Read ONLY the GLB 2.0 JSON chunk from a stream to infer `pivot_mode` and AABB center offset.

    ABO GLB conventions (`3dmodels/README.md`):
      - +Y is up, +Z is natural front.
      - Floor/surface items stand on Y=0 (`ymin ~= 0`).
      - Ceiling items hang from Y=0 (`ymax ~= 0`, `ymin < 0`).
      - Wall-mounted items have backside on Z=0 (`zmin ~= 0`, vertically centered around Y=0).
    """
    hdr = stream.read(20)
    if len(hdr) < 20:
        return "floor", None
    magic, _version, _length, chunk_len, chunk_type = struct.unpack("<4sIIII", hdr)
    # 0x4E4F534A == b"JSON"
    if magic != b"glTF" or chunk_type != 0x4E4F534A or chunk_len <= 0 or chunk_len > 20_000_000:
        return "floor", None
    raw_json = stream.read(chunk_len)
    if len(raw_json) < chunk_len:
        return "floor", None

    gltf = json.loads(raw_json.decode("utf-8", errors="replace"))
    pos_indices: set[int] = set()
    for mesh in gltf.get("meshes") or ():
        for prim in mesh.get("primitives") or ():
            attrs = prim.get("attributes") or {}
            if "POSITION" in attrs:
                pos_indices.add(int(attrs["POSITION"]))

    accessors = gltf.get("accessors") or []
    mins = [float("inf"), float("inf"), float("inf")]
    maxs = [float("-inf"), float("-inf"), float("-inf")]
    found = False
    for idx in pos_indices:
        if 0 <= idx < len(accessors):
            acc = accessors[idx]
            amin = acc.get("min")
            amax = acc.get("max")
            if isinstance(amin, list) and isinstance(amax, list) and len(amin) >= 3 and len(amax) >= 3:
                found = True
                for ax in range(3):
                    mins[ax] = min(mins[ax], float(amin[ax]))
                    maxs[ax] = max(maxs[ax], float(amax[ax]))

    if not found:
        return "floor", None

    offset = (
        round(0.5 * (mins[0] + maxs[0]), 4),
        round(0.5 * (mins[1] + maxs[1]), 4),
        round(0.5 * (mins[2] + maxs[2]), 4),
    )

    ymin, ymax = mins[1], maxs[1]
    zmin, zmax = mins[2], maxs[2]
    if ymax <= 0.03 and ymin < -0.02:
        return "ceiling", offset
    if abs(zmin) <= 0.02 and zmax > 0.01 and ymin < -0.02 and ymax > 0.02:
        return "wall", offset
    return "floor", offset


def extract_canonical_styles(listing: Dict[str, Any]) -> Tuple[str, ...]:
    """Extract clean normalized interior design styles from `style`, `item_name`, and `bullet_point`."""
    chunks: List[str] = []
    chunks.extend(_all_localized_values(listing.get("style")))
    chunks.extend(_pick_localized_strings(listing.get("item_name"), max_values=2))
    chunks.extend(_pick_localized_strings(listing.get("bullet_point"), max_values=3))
    haystack = " ".join(chunks)

    found: List[str] = []
    for key, pat in CANONICAL_STYLE_PATTERNS:
        if pat.search(haystack):
            found.append(key)
    return tuple(found)


def extract_canonical_materials(listing: Dict[str, Any]) -> Tuple[str, ...]:
    """Normalize multilingual material strings into canonical lowercase tags."""
    candidates = _pick_localized_strings(listing.get("material"), max_values=4)
    if not candidates:
        candidates = _all_localized_values(listing.get("material"))[:4]
    candidates.extend(_pick_localized_strings(listing.get("fabric_type"), max_values=2))

    seen: set[str] = set()
    out: List[str] = []
    for raw in candidates:
        low = raw.strip().lower()
        if not low:
            continue
        if low in MATERIAL_NORMALIZATION:
            norm = MATERIAL_NORMALIZATION[low]
            if norm not in seen:
                seen.add(norm)
                out.append(norm)
            continue
        matched_any = False
        for token, norm in MATERIAL_NORMALIZATION.items():
            if len(token) >= 3 and re.search(rf"(?<!\w){re.escape(token)}(?!\w)", low):
                if norm not in seen:
                    seen.add(norm)
                    out.append(norm)
                matched_any = True
        if not matched_any and low.isascii() and len(low) <= 24:
            slug = re.sub(r"[^a-z0-9]+", "_", low).strip("_")
            if slug and slug not in seen:
                seen.add(slug)
                out.append(slug)
    return tuple(out[:6])


def extract_canonical_colors(listing: Dict[str, Any]) -> Tuple[Tuple[str, ...], Optional[str]]:
    """Normalize color names and extract optional hex `#RRGGBB` code."""
    raw_colors = _pick_localized_strings(listing.get("color"), max_values=3)
    raw_colors.extend(_all_localized_values(listing.get("color"))[:6])

    seen: set[str] = set()
    out: List[str] = []
    for raw in raw_colors:
        low = raw.strip().lower()
        if not low:
            continue
        if low in COLOR_NORMALIZATION:
            norm = COLOR_NORMALIZATION[low]
            if norm not in seen:
                seen.add(norm)
                out.append(norm)
            continue
        for token, norm in COLOR_NORMALIZATION.items():
            if len(token) >= 3 and re.search(rf"(?<!\w){re.escape(token)}(?!\w)", low):
                if norm not in seen:
                    seen.add(norm)
                    out.append(norm)

    color_hex: Optional[str] = None
    codes = listing.get("color_code")
    if isinstance(codes, list):
        for c in codes:
            cs = str(c).strip()
            if re.fullmatch(r"#[0-9A-Fa-f]{6}", cs):
                color_hex = cs.upper()
                break
    return tuple(out[:5]), color_hex


def classify_abo_category(
    product_type: str,
    name: str,
    node_names: Sequence[str],
    width_m: float,
    depth_m: float,
    height_m: float,
    pivot_mode: str = "floor",
) -> Optional[str]:
    """Map ABO `product_type` + taxonomy `node_name` + title + GLB `pivot_mode` to a canonical category.

    Returns `None` if the item is non-interior / unclassifiable junk.
    """
    pt = product_type.strip().upper()
    if pt in EXCLUDED_PRODUCT_TYPES:
        return None

    node_leaves = [nn.split("/")[-1].strip() for nn in node_names if nn.strip()]
    text = f"{name} {' '.join(node_leaves)}".lower()

    def _has(*terms: str) -> bool:
        return any(t in text for t in terms)

    # Direct high-confidence product types
    if pt == "RUG":
        return "rug"
    if pt == "SOFA":
        if _has("sectional", "l-shaped", "l shaped", "chaise"):
            return "sectional"
        if _has("loveseat", "love seat", "2-seater", "2 seater", "two-seat"):
            return "loveseat"
        return "sofa"
    if pt == "BED":
        # Catch rare mislabeled Amazon items (e.g., wall mirrors under product_type=BED)
        if pivot_mode == "wall" and depth_m <= 0.12 and _has("mirror"):
            return "mirror"
        return "bed"
    if pt == "BED_FRAME":
        return "bed_frame"
    if pt == "HEADBOARD":
        return "headboard"
    if pt == "MATTRESS":
        return "mattress"
    if pt == "DESK":
        return "desk"
    if pt == "DRESSER":
        return "dresser"
    if pt == "OTTOMAN":
        return "ottoman"
    if pt == "BENCH":
        return "bench"
    if pt == "BEAN_BAG_CHAIR":
        return "bean_bag_chair"
    if pt == "HOME_MIRROR":
        return "mirror"
    if pt in ("WALL_ART", "PICTURE_FRAME"):
        return "wall_art"
    if pt == "PLANTER":
        return "planter"
    if pt == "PILLOW":
        return "pillow"
    if pt == "VASE":
        return "vase"
    if pt == "CLOCK":
        return "clock"
    if pt == "CURTAIN":
        return "curtain"
    if pt == "CANDLE_HOLDER":
        return "candle_holder"
    if pt == "SHELF":
        if _has("bookcase", "bookshelf", "bücherregal", "bibliothèque", "librería", "libreria"):
            return "bookshelf"
        return "shelf"
    if pt == "STOOL_SEATING":
        if _has("bar stool", "barstool", "counter stool", "bar "):
            return "bar_stool"
        return "stool"
    if pt == "CHAIR":
        if _has("office", "desk chair", "executive", "task chair", "bürostuhl", "sedia da scrivania", "chaise de bureau"):
            return "office_chair"
        if _has("recliner", "reclining", "relaxsessel"):
            return "recliner"
        if _has("dining", "esszimmerstuhl", "silla de comedor", "chaise de salle"):
            return "dining_chair"
        if _has("armchair", "accent chair", "lounge chair", "club chair", "wingback", "chaise lounge", "poltron", "fauteuil", "sessel"):
            return "armchair"
        return "armchair" if width_m >= 0.68 else "chair"
    if pt == "TABLE":
        if _has("tv stand", "media console", "entertainment center", "media cabinet"):
            return "tv_stand"
        if _has("coffee table", "table basse", "kaffeetisch", "couchtisch", "mesa de café", "mesa de centro", "tavolino"):
            return "coffee_table"
        if _has("nightstand", "night stand", "bedside", "nachttisch", "table de chevet", "mesita de noche", "comodino"):
            return "nightstand"
        if _has("dining table", "kitchen dining", "esstisch", "table à manger", "mesa de comedor", "tavolo da pranzo"):
            return "dining_table"
        if _has("console", "sofa table", "entryway table", "hallway table", "konsolentisch"):
            return "console_table"
        if _has("side table", "end table", "accent table", "beistelltisch", "mesa auxiliar"):
            return "side_table"
        if width_m >= 1.10 and height_m >= 0.65:
            return "dining_table"
        if height_m <= 0.52:
            return "coffee_table"
        return "side_table"
    if pt == "CABINET":
        if _has("wardrobe", "armoire", "kleiderschrank", "kleiderschränke", "armario", "armadi", "garderobe"):
            return "wardrobe"
        if _has("tv stand", "media", "entertainment"):
            return "tv_stand"
        if _has("lavabo", "vanity", "bathroom"):
            return "vanity"
        if _has("bed frame", "headboard"):
            return "bed_frame"
        if _has("sideboard", "buffet", "credenz", "aparador"):
            return "sideboard"
        if _has("dresser", "chest of drawers", "kommode", "commode"):
            return "dresser"
        return "cabinet"
    if pt in ("LIGHT_FIXTURE", "HOME_LIGHTING_AND_LAMPS"):
        if pivot_mode == "wall" or _has("sconce", "wall light", "wall lamp", "vanity light", "wandleuchte"):
            return "wall_sconce"
        if pivot_mode == "ceiling" or _has("pendant", "chandelier", "flush mount", "flush-mount", "ceiling", "sospensione", "deckenleuchte"):
            return "ceiling_light"
        if _has("floor lamp", "stehlampe"):
            return "floor_lamp"
        if _has("table lamp", "desk lamp", "tischlampe"):
            return "table_lamp"
        return "ceiling_light"
    if pt == "LAMP":
        if pivot_mode == "wall" or _has("sconce", "wall mount", "wall lamp"):
            return "wall_sconce"
        if pivot_mode == "ceiling" or _has("pendant", "chandelier", "ceiling light", "flush mount"):
            return "ceiling_light"
        if _has("floor lamp", "lámpara de pie", "stehlampe", "standleuchte", "lampadaire", "piantana") or height_m >= 1.05:
            return "floor_lamp"
        return "table_lamp"
    if pt == "ELECTRIC_FAN":
        if pivot_mode == "ceiling" or _has("ceiling fan"):
            return "ceiling_fan"
        return None
    if pt in ("STORAGE_BOX", "STORAGE_DRAWER"):
        return "storage_box"
    if pt == "STORAGE_RACK":
        return "shelf"
    if pt == "BOTTLE_RACK":
        return "cabinet"
    if pt == "CLOTHES_RACK":
        if _has("tv stand", "media"):
            return "tv_stand"
        return "wardrobe"

    # Umbrella product_types: disambiguate via taxonomy node_name & title
    if pt in ("HOME_FURNITURE_AND_DECOR", "HOME", "FURNITURE", "OUTDOOR_LIVING", "HOME_BED_AND_BATH", "KITCHEN"):
        # Check thin wall-mounted mirrors & framed wall art FIRST so titles like
        # "Vintage Chairs in Black Wood Frame" or "Mirror Wood Frame" don't match chair/bed/desk!
        if _has("mirror", "espejo", "miroir", "spiegel", "specchio"):
            return "mirror"
        if (
            (pivot_mode == "wall" and depth_m <= 0.08)
            or _has("wall art", "painting", "canvas print", "cadre photo", "picture frame", "wood frame", "wall decor", "silhouette")
        ) and not _has("tv stand", "shelf", "shelving", "cabinet", "sconce", "clock", "mirror"):
            if pivot_mode == "wall" and depth_m <= 0.08 and _has("frame", "photo", "print", "art", "painting", "cadre", "poster", "canvas"):
                return "wall_art"
            if _has("wall art", "painting", "canvas print", "cadre photo", "picture frame", "wall decor", "silhouette"):
                return "wall_art"
        if _has("tv stand", "television stand", "media console", "media cabinet", "media storage", "entertainment center"):
            return "tv_stand"
        if _has("kitchen cart", "kitchen island", "bar cart", "serving cart", "rolling cart"):
            return "kitchen_cart"
        if _has("area rug", "rug", "runner", "carpet", "teppich", "tapis", "alfombra", "tappeto"):
            return "rug"
        if _has("sectional", "l-shaped sofa"):
            return "sectional"
        if _has("loveseat"):
            return "loveseat"
        if _has("sofa", "couch", "divan", "canapé"):
            return "sofa"
        if _has("recliner"):
            return "recliner"
        if _has("armchair", "accent chair", "lounge chair", "poltron", "fauteuil"):
            return "armchair"
        if _has("dining chair"):
            return "dining_chair"
        if _has("office chair", "desk chair"):
            return "office_chair"
        if _has("chair", "silla", "chaise", "stuhl", "sedia"):
            return "chair"
        if _has("ottoman", "footstool", "pouf", "poggiapiedi", "hocker"):
            return "ottoman"
        if _has("bar stool", "barstool", "counter stool"):
            return "bar_stool"
        if _has("stool"):
            return "stool"
        if _has("bench", "banc", "bank"):
            return "bench"
        if _has("coffee table", "table basse", "kaffeetisch"):
            return "coffee_table"
        if _has("dining table"):
            return "dining_table"
        if _has("nightstand", "bedside"):
            return "nightstand"
        if _has("console table", "console"):
            return "console_table"
        if _has("side table", "end table", "accent table"):
            return "side_table"
        if _has("desk", "escritorio", "bureau", "schreibtisch"):
            return "desk"
        if _has("wardrobe", "armoire"):
            return "wardrobe"
        if _has("bookcase", "bookshelf"):
            return "bookshelf"
        if _has("shelf", "shelving"):
            return "shelf"
        if _has("dresser", "chest of drawers"):
            return "dresser"
        if _has("sideboard", "buffet", "credenza"):
            return "sideboard"
        if _has("cabinet"):
            return "cabinet"
        if _has("headboard"):
            return "headboard"
        if _has("bed frame", "bed"):
            return "bed"
        if _has("mirror", "espejo", "miroir", "spiegel", "specchio"):
            return "mirror"
        if _has("clock", "reloj", "horloge", "uhr"):
            return "clock"
        if _has("wall art", "painting", "canvas print", "photo", "frame", "artwork", "wall decor", "silhouette"):
            return "wall_art"
        if _has("planter", "plant"):
            return "planter"
        if _has("vase"):
            return "vase"
        if _has("pillow", "cushion"):
            return "pillow"
        if _has("floor lamp"):
            return "floor_lamp"
        if _has("table lamp"):
            return "table_lamp"
        if _has("sconce"):
            return "wall_sconce"
        if _has("pendant", "chandelier"):
            return "ceiling_light"
        if _has("table"):
            return "side_table"
        return None

    return None


def _build_search_text(
    name: str,
    category: str,
    styles: Sequence[str],
    materials: Sequence[str],
    colors: Sequence[str],
    brand: Optional[str],
    node_names: Sequence[str],
    bullets: Sequence[str],
) -> str:
    parts: List[str] = [name, category.replace("_", " ")]
    if styles:
        parts.append("styles: " + " ".join(s.replace("_", " ") for s in styles))
    if materials:
        parts.append("materials: " + " ".join(m.replace("_", " ") for m in materials))
    if colors:
        parts.append("colors: " + " ".join(colors))
    if brand:
        parts.append(brand)
    for nn in node_names[:2]:
        leaf = nn.split("/")[-1].strip()
        if leaf and leaf.lower() != "categories":
            parts.append(leaf)
    for b in bullets[:3]:
        parts.append(b[:180])
    return " | ".join(p for p in parts if p)


def collect_abo_records(
    listings_tar: Path | str,
    models_tar: Path | str,
    *,
    scan_glb_headers: bool = True,
    max_dim_m: float = 5.0,
    id_prefix: str = "abo:",
    archive_path_ref: Optional[str] = None,
    limit: Optional[int] = None,
) -> Tuple[List[ABORecord], IngestStats]:
    """Stream-parse `abo-listings.tar` and `abo-3dmodels.tar` in memory into normalized `ABORecord`s."""
    listings_path = Path(listings_tar)
    models_path = Path(models_tar)
    if not listings_path.is_file():
        raise FileNotFoundError(f"ABO listings archive not found: {listings_path}")
    if not models_path.is_file():
        raise FileNotFoundError(f"ABO 3D models archive not found: {models_path}")

    stats = IngestStats()

    # 1. Load all listings that reference a 3dmodel_id (zero extraction)
    listings_by_model: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    with tarfile.open(listings_path, "r") as ltf:
        for member in ltf:
            if not member.isfile() or not member.name.endswith(".json.gz"):
                continue
            fh = ltf.extractfile(member)
            if fh is None:
                continue
            raw_text = gzip.decompress(fh.read()).decode("utf-8", errors="replace")
            for line in raw_text.splitlines():
                if not line.strip():
                    continue
                obj = json.loads(line)
                mid = obj.get("3dmodel_id")
                if mid:
                    listings_by_model[str(mid).strip()].append(obj)

    # 2. Scan abo-3dmodels.tar in a single pass:
    #    - extract 3dmodels/metadata/3dmodels.csv.gz in memory
    #    - record exact (offset_data, size) for every .glb
    #    - optionally parse each .glb's JSON header chunk for exact pivot_mode & bbox offset
    csv_rows: Dict[str, Dict[str, str]] = {}
    tar_index: Dict[str, Tuple[int, int]] = {}
    glb_meta: Dict[str, Tuple[str, Optional[Tuple[float, float, float]]]] = {}

    with tarfile.open(models_path, "r") as mtf:
        for member in mtf:
            if not member.isfile():
                continue
            if member.name.endswith("3dmodels.csv.gz"):
                fh = mtf.extractfile(member)
                if fh is not None:
                    raw_csv = gzip.decompress(fh.read()).decode("utf-8", errors="replace")
                    for row in csv.DictReader(io.StringIO(raw_csv)):
                        mid = str(row["3dmodel_id"]).strip()
                        csv_rows[mid] = row
            elif member.name.endswith(".glb"):
                tar_index[member.name] = (int(member.offset_data), int(member.size))
                if scan_glb_headers:
                    fh = mtf.extractfile(member)
                    if fh is not None:
                        glb_meta[member.name] = parse_glb_header_from_stream(fh)
                        stats.glb_headers_scanned += 1

    stats.total_3d_models = len(csv_rows)
    stored_archive_ref = archive_path_ref if archive_path_ref is not None else models_path.name

    # 3. Join, classify, filter, and normalize every model
    records: List[ABORecord] = []
    cat_counts: Dict[str, int] = defaultdict(int)

    for mid in sorted(csv_rows.keys()):
        row = csv_rows[mid]
        candidates = listings_by_model.get(mid)
        if not candidates:
            stats.skipped_missing_listing += 1
            continue
        listing = _choose_best_listing(candidates)

        # ABO glTF axes -> room_rep metric axes:
        # extent_x -> width_m, extent_z (+Z front) -> depth_m, extent_y (+Y up) -> height_m
        try:
            width_m = float(row["extent_x"])
            height_m = float(row["extent_y"])
            depth_m = float(row["extent_z"])
        except (KeyError, TypeError, ValueError):
            stats.skipped_bad_scale += 1
            continue

        if (
            width_m <= 0.0
            or depth_m <= 0.0
            or height_m <= 0.0
            or max(width_m, depth_m, height_m) > max_dim_m
        ):
            stats.skipped_bad_scale += 1
            continue

        # Secondary scale guard: reject oversized non-rug meshes (>3.5m) that contradict realistic item_dimensions (>2.5x)
        if max(width_m, depth_m, height_m) > 3.5:
            idims = listing.get("item_dimensions")
            if isinstance(idims, dict):
                listed_m = []
                for dk in ("width", "height", "length"):
                    dobj = idims.get(dk)
                    if isinstance(dobj, dict) and isinstance(dobj.get("normalized_value"), dict):
                        try:
                            listed_m.append(float(dobj["normalized_value"]["value"]) * 0.0254)
                        except (KeyError, TypeError, ValueError):
                            pass
                if len(listed_m) == 3 and 0.2 <= max(listed_m) <= 3.5:
                    if max(width_m, depth_m, height_m) / max(listed_m) > 2.5:
                        stats.skipped_bad_scale += 1
                        continue

        pt = _extract_product_type(listing)
        if pt in EXCLUDED_PRODUCT_TYPES:
            stats.skipped_excluded_type += 1
            continue

        names = _pick_localized_strings(listing.get("item_name"), max_values=1)
        name = names[0] if names else mid
        node_names = _extract_node_names(listing)

        rel_mesh = f"3dmodels/original/{row['path'].lstrip('/')}"
        tar_offset, tar_size = tar_index.get(rel_mesh, (None, None))
        pivot_mode, bbox_offset = glb_meta.get(rel_mesh, ("floor", None))

        category = classify_abo_category(
            product_type=pt,
            name=name,
            node_names=node_names,
            width_m=width_m,
            depth_m=depth_m,
            height_m=height_m,
            pivot_mode=pivot_mode,
        )
        if category is None:
            stats.skipped_unclassified += 1
            continue

        svg_symbol = infer_svg_symbol(category)
        default_rooms, default_layers, default_clear = CATEGORY_DEFAULTS.get(
            category,
            ((), infer_default_allowed_layers(category), 0.0),
        )

        # Refine allowed_layers with exact GLB pivot_mode when ceiling/wall is detected
        # (Exclude pillows since ABO models throw pillows upright with back against Z=0)
        allowed_layers = default_layers
        if pivot_mode == "ceiling" and "ceiling" not in allowed_layers:
            allowed_layers = ("ceiling",)
        elif pivot_mode == "wall" and "wall_mounted" not in allowed_layers and category != "pillow":
            allowed_layers = ("wall_mounted",)

        styles = extract_canonical_styles(listing)
        materials = extract_canonical_materials(listing)
        colors, color_hex = extract_canonical_colors(listing)
        brands = _pick_localized_strings(listing.get("brand"), max_values=1)
        brand = brands[0] if brands else None
        bullets = _pick_localized_strings(listing.get("bullet_point"), max_values=4)

        search_text = _build_search_text(
            name=name,
            category=category,
            styles=styles,
            materials=materials,
            colors=colors,
            brand=brand,
            node_names=node_names,
            bullets=bullets,
        )

        raw_meta: Dict[str, Any] = {
            "product_type": pt,
            "country": listing.get("country"),
            "domain_name": listing.get("domain_name"),
            "main_image_id": listing.get("main_image_id"),
            "node_names": node_names,
            "bullet_points": bullets,
            "vertices": int(row["vertices"]) if row.get("vertices") else None,
            "faces": int(row["faces"]) if row.get("faces") else None,
        }

        records.append(
            ABORecord(
                catalogue_id=f"{id_prefix}{mid}",
                source_dataset="abo",
                source_item_id=mid,
                name=name,
                category=category,
                svg_symbol=svg_symbol,
                width_m=round(width_m, 4),
                depth_m=round(depth_m, 4),
                height_m=round(height_m, 4),
                front_clearance_m=default_clear,
                allowed_rooms=default_rooms,
                allowed_layers=allowed_layers,
                styles=styles,
                materials=materials,
                colors=colors,
                color_hex=color_hex,
                brand=brand,
                storage_kind="tar_slice",
                archive_path=stored_archive_ref,
                mesh_path=rel_mesh,
                tar_offset=tar_offset,
                tar_size=tar_size,
                up_axis="+Y",
                front_axis="+Z",
                pivot_mode=pivot_mode,
                mesh_bbox_offset_m=bbox_offset,
                search_text=search_text,
                raw_metadata=raw_meta,
            )
        )
        cat_counts[category] += 1
        if limit is not None and len(records) >= limit:
            break

    stats.kept_records = len(records)
    stats.category_counts = dict(sorted(cat_counts.items(), key=lambda kv: (-kv[1], kv[0])))
    return records, stats


_UPSERT_SQL = """
INSERT INTO furniture_items (
    catalogue_id, source_dataset, source_item_id, name, category, svg_symbol,
    width_m, depth_m, height_m, front_clearance_m,
    allowed_rooms, allowed_layers, styles, materials, colors, color_hex, brand,
    storage_kind, archive_path, mesh_path, tar_offset, tar_size,
    up_axis, front_axis, pivot_mode, mesh_bbox_offset_m,
    search_text, embedding, raw_metadata, updated_at
) VALUES (
    %(catalogue_id)s, %(source_dataset)s, %(source_item_id)s, %(name)s, %(category)s, %(svg_symbol)s,
    %(width_m)s, %(depth_m)s, %(height_m)s, %(front_clearance_m)s,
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


def ingest_abo_to_postgres(
    listings_tar: Path | str,
    models_tar: Path | str,
    dsn: Optional[str] = None,
    *,
    scan_glb_headers: bool = True,
    max_dim_m: float = 5.0,
    compute_embeddings: bool = True,
    embedder: Optional[EmbeddingProvider] = None,
    batch_size: int = 128,
    id_prefix: str = "abo:",
    archive_path_ref: Optional[str] = None,
    limit: Optional[int] = None,
) -> IngestStats:
    """Stream ABO archives directly into PostgreSQL (`furniture_items`), optionally computing 384-dim embeddings."""
    init_schema(dsn)
    records, stats = collect_abo_records(
        listings_tar=listings_tar,
        models_tar=models_tar,
        scan_glb_headers=scan_glb_headers,
        max_dim_m=max_dim_m,
        id_prefix=id_prefix,
        archive_path_ref=archive_path_ref,
        limit=limit,
    )
    if not records:
        return stats

    vectors: List[Optional[List[float]]] = [None] * len(records)
    if compute_embeddings:
        emb = embedder if embedder is not None else SentenceTransformerEmbedder()
        texts = [r.search_text for r in records]
        vectors = emb.encode(texts, batch_size=batch_size)

    with connect(dsn) as conn:
        with conn.cursor() as cur:
            for start in range(0, len(records), batch_size):
                chunk_recs = records[start : start + batch_size]
                chunk_vecs = vectors[start : start + batch_size]
                params_batch = []
                for rec, vec in zip(chunk_recs, chunk_vecs):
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
                            "allowed_rooms": list(rec.allowed_rooms),
                            "allowed_layers": list(rec.allowed_layers),
                            "styles": list(rec.styles),
                            "materials": list(rec.materials),
                            "colors": list(rec.colors),
                            "color_hex": rec.color_hex,
                            "brand": rec.brand,
                            "storage_kind": rec.storage_kind,
                            "archive_path": rec.archive_path,
                            "mesh_path": rec.mesh_path,
                            "tar_offset": rec.tar_offset,
                            "tar_size": rec.tar_size,
                            "up_axis": rec.up_axis,
                            "front_axis": rec.front_axis,
                            "pivot_mode": rec.pivot_mode,
                            "mesh_bbox_offset_m": list(rec.mesh_bbox_offset_m) if rec.mesh_bbox_offset_m else None,
                            "search_text": rec.search_text,
                            "embedding": vec,
                            "raw_metadata": json.dumps(rec.raw_metadata, ensure_ascii=False),
                        }
                    )
                cur.executemany(_UPSERT_SQL, params_batch)
        conn.commit()

    return stats
