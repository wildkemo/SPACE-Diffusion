"""ambientCG v2 API downloader and PostgreSQL + pgvector `surface_materials` ingester.

Downloads interior-relevant CC0 PBR materials at 1K-JPG (or configurable resolution),
extracts ONLY the maps needed by Three.js PBR (`color`, `normal`, `roughness`, optional
`metalness`), computes dominant hex color & tags, writes an offline `index.json` for
`viewer_3d`, and upserts all records into PostgreSQL `surface_materials`.
"""

from __future__ import annotations

import colorsys
import io
import json
import re
import time
import urllib.error
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

from furniture_db.db import connect, init_schema
from furniture_db.embeddings import EmbeddingProvider, SentenceTransformerEmbedder

AMBIENTCG_API_URL = "https://ambientcg.com/api/v2/full_json"
USER_AGENT = "ResPlanInteriorViewer/1.0 (+https://ambientcg.com)"

_ALL_ROOMS = ("living", "bedroom", "bathroom", "kitchen", "foyer", "corridor", "storage", "balcony")
_DRY_ROOMS = ("living", "bedroom", "foyer", "corridor", "storage")
_WET_ROOMS = ("bathroom", "kitchen", "foyer", "balcony")

# ambientCG `displayCategory` -> (canonical_category, surface_types, allowed_rooms, default_tile_m, default_styles)
INTERIOR_AMBIENTCG_CATEGORIES: Dict[
    str, Tuple[str, Tuple[str, ...], Tuple[str, ...], float, Tuple[str, ...]]
] = {
    "Wallpaper": ("wallpaper", ("wall",), _DRY_ROOMS, 1.0, ("classic", "modern", "eclectic")),
    "Painted Plaster": ("painted_plaster", ("wall", "ceiling"), _ALL_ROOMS, 1.6, ("modern", "minimalist", "mediterranean")),
    "Plaster": ("plaster", ("wall", "ceiling"), _ALL_ROOMS, 1.6, ("minimalist", "rustic", "mediterranean")),
    "Paint": ("paint", ("wall", "ceiling"), _ALL_ROOMS, 1.4, ("modern", "minimalist", "contemporary")),
    "Painted Bricks": ("painted_brick", ("wall",), _ALL_ROOMS, 1.4, ("industrial", "scandinavian", "modern")),
    "Painted Wood": ("painted_wood", ("wall", "ceiling"), _DRY_ROOMS, 1.2, ("scandinavian", "farmhouse", "coastal")),
    "Painted Metal": ("painted_metal", ("wall",), ("kitchen", "living", "corridor", "storage"), 1.0, ("industrial", "modern")),
    "Acoustic Foam": ("acoustic_panel", ("wall", "ceiling"), ("living", "bedroom"), 0.8, ("modern", "contemporary")),
    "Office Ceiling": ("ceiling_tile", ("ceiling",), ("corridor", "storage", "kitchen"), 1.2, ("modern", "minimalist")),
    "Tiles": ("tile", ("wall", "floor"), _WET_ROOMS + ("living", "corridor"), 1.0, ("modern", "contemporary", "classic")),
    "Bricks": ("brick", ("wall",), ("living", "bedroom", "kitchen", "foyer", "corridor", "balcony"), 1.4, ("industrial", "rustic", "loft")),
    "Concrete": ("concrete", ("wall", "floor", "ceiling"), _ALL_ROOMS, 1.8, ("industrial", "minimalist", "modern")),
    "Marble": ("marble", ("wall", "floor"), ("bathroom", "kitchen", "living", "foyer"), 1.4, ("luxury", "classic", "modern")),
    "Terrazzo": ("terrazzo", ("wall", "floor"), ("bathroom", "kitchen", "foyer", "living", "corridor"), 1.0, ("modern", "mid_century_modern", "contemporary")),
    "Onyx": ("onyx", ("wall", "floor"), ("bathroom", "living", "foyer"), 1.4, ("luxury", "contemporary")),
    "Travertine": ("travertine", ("wall", "floor"), ("bathroom", "living", "foyer", "kitchen", "balcony"), 1.2, ("mediterranean", "luxury", "minimalist")),
    "Granite": ("granite", ("wall", "floor"), ("kitchen", "bathroom", "foyer", "balcony"), 1.2, ("classic", "modern")),
    "Clay": ("clay", ("wall",), ("living", "bedroom", "bathroom", "foyer"), 1.4, ("organic", "mediterranean", "rustic")),
    "Glazed Terracotta": ("terracotta", ("wall", "floor"), ("kitchen", "bathroom", "balcony", "foyer"), 0.9, ("mediterranean", "rustic", "boho")),
    "Porcelain": ("porcelain", ("wall", "floor"), ("bathroom", "kitchen", "foyer"), 1.0, ("modern", "minimalist", "classic")),
    "Wood": ("wood", ("wall", "floor", "ceiling"), _DRY_ROOMS + ("kitchen",), 1.4, ("warm", "scandinavian", "mid_century_modern")),
    "Wood Floor": ("wood_floor", ("floor", "wall"), _DRY_ROOMS + ("kitchen",), 1.6, ("modern", "scandinavian", "classic")),
    "Planks": ("wood_planks", ("floor", "wall", "ceiling"), _DRY_ROOMS + ("balcony",), 1.6, ("rustic", "scandinavian", "farmhouse")),
    "Wood Siding": ("wood_paneling", ("wall", "ceiling"), ("living", "bedroom", "foyer", "balcony"), 1.4, ("scandinavian", "modern", "rustic")),
    "Chipboard": ("engineered_wood", ("wall", "floor"), ("storage", "living", "bedroom"), 1.2, ("industrial", "minimalist")),
    "Bamboo": ("bamboo", ("wall", "floor"), ("bedroom", "living", "bathroom"), 1.0, ("japandi", "organic", "boho")),
    "Tatami": ("tatami", ("floor", "wall"), ("bedroom", "living"), 1.2, ("japandi", "minimalist")),
    "Cork": ("cork", ("wall", "floor"), ("bedroom", "living", "corridor"), 1.0, ("organic", "mid_century_modern")),
    "Carpet": ("carpet", ("floor",), ("bedroom", "living", "corridor"), 1.2, ("cozy", "classic", "modern")),
    "Wicker": ("woven", ("wall",), ("bedroom", "living", "foyer"), 0.8, ("boho", "coastal", "organic")),
    "Fabric": ("fabric_wall", ("wall",), ("bedroom", "living"), 0.8, ("cozy", "luxury", "contemporary")),
    "Leather": ("leather_wall", ("wall",), ("living", "bedroom", "foyer"), 0.9, ("luxury", "industrial", "mid_century_modern")),
    "Metal": ("metal", ("wall",), ("kitchen", "living", "bathroom"), 1.2, ("industrial", "modern", "contemporary")),
    "Metal Plates": ("metal_panel", ("wall", "floor"), ("kitchen", "storage", "living"), 1.2, ("industrial", "modern")),
    "Sheet Metal": ("metal_panel", ("wall",), ("kitchen", "storage"), 1.2, ("industrial",)),
    "Corrugated Steel": ("corrugated_metal", ("wall",), ("storage", "living", "balcony"), 1.2, ("industrial",)),
}

_TAG_COLOR_WORDS = {
    "white": "white",
    "ivory": "ivory",
    "cream": "cream",
    "beige": "beige",
    "tan": "beige",
    "sand": "beige",
    "grey": "grey",
    "gray": "grey",
    "charcoal": "grey",
    "dark": "black",
    "black": "black",
    "brown": "brown",
    "oak": "brown",
    "walnut": "brown",
    "wood": "brown",
    "blue": "blue",
    "navy": "blue",
    "teal": "blue",
    "green": "green",
    "sage": "green",
    "olive": "green",
    "red": "red",
    "terracotta": "terracotta",
    "orange": "orange",
    "yellow": "yellow",
    "gold": "gold",
    "brass": "gold",
    "copper": "copper",
    "pink": "pink",
    "purple": "purple",
    "silver": "silver",
}


@dataclass
class AmbientCGStats:
    total_api_assets: int = 0
    selected_interior: int = 0
    downloaded: int = 0
    skipped_cached: int = 0
    failed: int = 0
    upserted: int = 0
    total_bytes_on_disk: int = 0


def _http_get_bytes(url: str, timeout: int = 30, retries: int = 3) -> bytes:
    last_exc: Optional[Exception] = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except Exception as exc:
            last_exc = exc
            time.sleep(0.8 * (attempt + 1))
    raise RuntimeError(f"Failed to fetch {url}: {last_exc}")


def fetch_ambientcg_interior_catalog(
    categories: Optional[Sequence[str]] = None,
    limit: Optional[int] = None,
    page_size: int = 100,
) -> Tuple[List[Dict[str, Any]], int]:
    """Fetch ambientCG Material metadata via v2 API and filter to interior-relevant categories."""
    allowed_cats = set(categories) if categories else set(INTERIOR_AMBIENTCG_CATEGORIES.keys())
    selected: List[Dict[str, Any]] = []
    total_api = 0
    offset = 0

    while True:
        url = (
            f"{AMBIENTCG_API_URL}?type=Material&limit={page_size}&offset={offset}"
            "&include=downloadData,labelData,technicalData"
        )
        raw = _http_get_bytes(url, timeout=30, retries=4)
        payload = json.loads(raw.decode("utf-8"))
        total_api = int(payload.get("numberOfResults") or total_api)
        batch = payload.get("foundAssets") or []
        if not batch:
            break

        for asset in batch:
            disp_cat = str(asset.get("displayCategory") or "").strip()
            if disp_cat not in allowed_cats:
                continue
            selected.append(asset)
            if limit is not None and len(selected) >= limit:
                return selected, total_api

        offset += len(batch)
        if offset >= total_api:
            break

    return selected, total_api


def _pick_download_entry(asset: Dict[str, Any], preferred_attr: str = "1K-JPG") -> Optional[Dict[str, Any]]:
    dls = (
        asset.get("downloadFolders", {})
        .get("default", {})
        .get("downloadFiletypeCategories", {})
        .get("zip", {})
        .get("downloads", [])
    )
    if not isinstance(dls, list) or not dls:
        return None
    by_attr = {str(d.get("attribute") or ""): d for d in dls if isinstance(d, dict)}
    for attr in (preferred_attr, "1K-JPG", "1K-PNG", "2K-JPG"):
        if attr in by_attr and by_attr[attr].get("downloadLink"):
            return by_attr[attr]
    return None


def _rgb_to_color_names(r: int, g: int, b: int) -> List[str]:
    h, l, s = colorsys.rgb_to_hls(r / 255.0, g / 255.0, b / 255.0)
    if l >= 0.86 and s < 0.18:
        return ["white"]
    if l <= 0.16:
        return ["black"]
    if s < 0.14:
        return ["grey"]
    deg = h * 360.0
    if deg < 18 or deg >= 342:
        return ["red"] if s > 0.35 else ["terracotta", "brown"]
    if deg < 42:
        if l > 0.65 and s < 0.45:
            return ["beige"]
        return ["brown"] if l < 0.52 else ["terracotta", "orange"]
    if deg < 68:
        return ["beige"] if s < 0.40 else ["yellow", "gold"]
    if deg < 165:
        return ["green"]
    if deg < 255:
        return ["blue"]
    if deg < 305:
        return ["purple"]
    return ["pink"]


def _extract_dominant_color_from_image(img_path: Path) -> Tuple[Optional[str], List[str]]:
    try:
        from PIL import Image  # type: ignore[import-not-found]
    except ImportError:
        return None, []
    try:
        with Image.open(img_path) as im:
            rgb = im.convert("RGB").resize((24, 24))
            pixels = list(rgb.getdata())
            if not pixels:
                return None, []
            r = int(round(sum(p[0] for p in pixels) / len(pixels)))
            g = int(round(sum(p[1] for p in pixels) / len(pixels)))
            b = int(round(sum(p[2] for p in pixels) / len(pixels)))
            return f"#{r:02x}{g:02x}{b:02x}", _rgb_to_color_names(r, g, b)
    except Exception:
        return None, []


def _format_human_name(asset_id: str, display_cat: str) -> str:
    spaced = re.sub(r"([a-z])([A-Z0-9])", r"\1 \2", asset_id)
    spaced = re.sub(r"([0-9])([A-Za-z])", r"\1 \2", spaced)
    return spaced.strip() or f"{display_cat} {asset_id}"


def _build_material_record(
    asset: Dict[str, Any],
    maps_rel: Dict[str, str],
    color_hex: Optional[str],
    img_colors: List[str],
    id_prefix: str = "acg:",
) -> Dict[str, Any]:
    asset_id = str(asset["assetId"]).strip()
    disp_cat = str(asset.get("displayCategory") or "Plaster").strip()
    canon_cat, surf_types, rooms, def_tile, def_styles = INTERIOR_AMBIENTCG_CATEGORIES.get(
        disp_cat,
        (disp_cat.lower().replace(" ", "_"), ("wall",), _ALL_ROOMS, 1.2, ("modern",)),
    )

    dim_x = float(asset.get("dimensionX") or 0.0)
    dim_y = float(asset.get("dimensionY") or 0.0)
    # ambientCG dimensionX/Y are in centimeters or meters when non-zero; normalize cleanly
    if dim_x > 20.0:
        dim_x /= 100.0
    if dim_y > 20.0:
        dim_y /= 100.0
    tile_w = round(dim_x, 3) if 0.1 <= dim_x <= 6.0 else def_tile
    tile_h = round(dim_y, 3) if 0.1 <= dim_y <= 6.0 else tile_w

    raw_tags = [str(t).strip().lower() for t in (asset.get("tags") or ()) if str(t).strip()]
    colors_set: List[str] = list(img_colors)
    for t in raw_tags:
        mapped = _TAG_COLOR_WORDS.get(t)
        if mapped and mapped not in colors_set:
            colors_set.append(mapped)

    name = _format_human_name(asset_id, disp_cat)
    search_parts = [
        name,
        disp_cat,
        canon_cat.replace("_", " "),
        " ".join(surf_types),
        " ".join(def_styles),
        " ".join(colors_set),
        " ".join(raw_tags[:16]),
    ]
    search_text = " | ".join(p for p in search_parts if p)

    return {
        "material_id": f"{id_prefix}{asset_id}",
        "source_dataset": "ambientcg",
        "source_asset_id": asset_id,
        "name": name,
        "category": canon_cat,
        "display_category": disp_cat,
        "surface_types": list(surf_types),
        "allowed_rooms": list(rooms),
        "styles": list(def_styles),
        "colors": colors_set,
        "color_hex": color_hex,
        "tags": raw_tags[:24],
        "tile_width_m": tile_w,
        "tile_height_m": tile_h,
        "maps": maps_rel,
        "search_text": search_text,
        "raw_metadata": {
            "display_category": disp_cat,
            "creation_method": asset.get("creationMethod"),
            "release_date": asset.get("releaseDate"),
        },
    }


def _match_map_slot(filename: str) -> Optional[str]:
    low = Path(filename).name.lower()
    if not low.endswith((".jpg", ".jpeg", ".png")):
        return None
    if "_color." in low:
        return "color"
    if "_normalgl." in low:
        return "normal"
    if "_roughness." in low:
        return "roughness"
    if "_metalness." in low:
        return "metalness"
    return None


def download_and_extract_material(
    asset: Dict[str, Any],
    out_dir: Path,
    *,
    repo_root: Path,
    resolution: str = "1K-JPG",
    id_prefix: str = "acg:",
) -> Tuple[Optional[Dict[str, Any]], bool, int]:
    """Download one ambientCG material ZIP, extract PBR maps only, and return `(record, was_cached, bytes_used)`."""
    asset_id = str(asset["assetId"]).strip()
    asset_dir = out_dir / asset_id
    meta_file = asset_dir / "record.json"

    if meta_file.is_file():
        try:
            rec = json.loads(meta_file.read_text(encoding="utf-8"))
            maps = rec.get("maps") or {}
            if maps.get("color"):
                cpath = repo_root / maps["color"]
                if cpath.is_file():
                    used = sum(f.stat().st_size for f in asset_dir.iterdir() if f.is_file())
                    return rec, True, used
        except Exception:
            pass

    dl = _pick_download_entry(asset, preferred_attr=resolution)
    if dl is None:
        return None, False, 0

    zip_bytes = _http_get_bytes(str(dl["downloadLink"]), timeout=60, retries=3)
    asset_dir.mkdir(parents=True, exist_ok=True)
    maps_rel: Dict[str, str] = {}
    used_bytes = 0

    with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as zf:
        for member in zf.namelist():
            slot = _match_map_slot(member)
            if slot is None or slot in maps_rel:
                continue
            ext = Path(member).suffix.lower() or ".jpg"
            dest = asset_dir / f"{slot}{ext}"
            data = zf.read(member)
            dest.write_bytes(data)
            used_bytes += len(data)
            try:
                rel = dest.resolve().relative_to(repo_root.resolve()).as_posix()
            except ValueError:
                rel = dest.as_posix()
            maps_rel[slot] = rel

    if "color" not in maps_rel:
        return None, False, 0

    color_path = repo_root / maps_rel["color"] if not Path(maps_rel["color"]).is_absolute() else Path(maps_rel["color"])
    color_hex, img_colors = _extract_dominant_color_from_image(color_path)
    rec = _build_material_record(asset, maps_rel, color_hex, img_colors, id_prefix=id_prefix)
    meta_file.write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
    return rec, False, used_bytes


def write_offline_materials_index(records: Sequence[Dict[str, Any]], out_dir: Path) -> Path:
    """Write a compact `index.json` inside `assets/ambientcg/` so `viewer_3d` can browse PBR materials offline."""
    compact = [
        {
            "material_id": r["material_id"],
            "source_asset_id": r["source_asset_id"],
            "name": r["name"],
            "category": r["category"],
            "surface_types": r["surface_types"],
            "allowed_rooms": r["allowed_rooms"],
            "styles": r["styles"],
            "colors": r["colors"],
            "color_hex": r["color_hex"],
            "tile_width_m": r["tile_width_m"],
            "tile_height_m": r["tile_height_m"],
            "maps": r["maps"],
        }
        for r in sorted(records, key=lambda x: (x["category"], x["material_id"]))
    ]
    index_path = out_dir / "index.json"
    out_dir.mkdir(parents=True, exist_ok=True)
    index_path.write_text(json.dumps({"schema_version": "1.0", "count": len(compact), "materials": compact}, indent=2) + "\n", encoding="utf-8")
    return index_path


_UPSERT_SQL = """
INSERT INTO surface_materials (
    material_id, source_dataset, source_asset_id, name, category,
    surface_types, allowed_rooms, styles, colors, color_hex, tags,
    tile_width_m, tile_height_m, maps, search_text, embedding, raw_metadata
) VALUES (
    %(material_id)s, %(source_dataset)s, %(source_asset_id)s, %(name)s, %(category)s,
    %(surface_types)s, %(allowed_rooms)s, %(styles)s, %(colors)s, %(color_hex)s, %(tags)s,
    %(tile_width_m)s, %(tile_height_m)s, %(maps)s::jsonb, %(search_text)s, %(embedding)s, %(raw_metadata)s::jsonb
)
ON CONFLICT (material_id) DO UPDATE SET
    source_dataset  = EXCLUDED.source_dataset,
    source_asset_id = EXCLUDED.source_asset_id,
    name            = EXCLUDED.name,
    category        = EXCLUDED.category,
    surface_types   = EXCLUDED.surface_types,
    allowed_rooms   = EXCLUDED.allowed_rooms,
    styles          = EXCLUDED.styles,
    colors          = EXCLUDED.colors,
    color_hex       = EXCLUDED.color_hex,
    tags            = EXCLUDED.tags,
    tile_width_m    = EXCLUDED.tile_width_m,
    tile_height_m   = EXCLUDED.tile_height_m,
    maps            = EXCLUDED.maps,
    search_text     = EXCLUDED.search_text,
    embedding       = COALESCE(EXCLUDED.embedding, surface_materials.embedding),
    raw_metadata    = EXCLUDED.raw_metadata,
    updated_at      = NOW();
"""


def ingest_ambientcg_to_postgres(
    *,
    out_dir: Union[str, Path] = "assets/ambientcg",
    dsn: Optional[str] = None,
    resolution: str = "1K-JPG",
    categories: Optional[Sequence[str]] = None,
    limit: Optional[int] = None,
    workers: int = 8,
    compute_embeddings: bool = True,
    embedder: Optional[EmbeddingProvider] = None,
    batch_size: int = 128,
    id_prefix: str = "acg:",
    dry_run: bool = False,
    from_local: bool = False,
    progress_every: int = 50,
) -> AmbientCGStats:
    """Fetch interior ambientCG materials (or read cached local `record.json` files), write `index.json`, and upsert to PostgreSQL."""
    repo_root = Path(__file__).resolve().parents[3]
    out_path = Path(out_dir)
    if not out_path.is_absolute():
        out_path = (repo_root / out_path).resolve()

    records: List[Dict[str, Any]] = []
    if from_local:
        cat_filter = {c.lower() for c in categories} if categories else None
        meta_files = sorted(out_path.glob("*/record.json"))
        for mf in meta_files:
            try:
                rec = json.loads(mf.read_text(encoding="utf-8"))
            except Exception:
                continue
            if cat_filter:
                disp = str(rec.get("display_category") or "").lower()
                canon = str(rec.get("category") or "").lower()
                if disp not in cat_filter and canon not in cat_filter:
                    continue
            records.append(rec)
            if limit is not None and len(records) >= int(limit):
                break
        total_bytes = sum(
            f.stat().st_size
            for rec in records
            for f in (out_path / str(rec.get("source_asset_id") or "")).iterdir()
            if f.is_file()
        )
        stats = AmbientCGStats(
            total_api_assets=len(records),
            selected_interior=len(records),
            skipped_cached=len(records),
            total_bytes_on_disk=total_bytes,
        )
        if dry_run:
            return stats
    else:
        assets, total_api = fetch_ambientcg_interior_catalog(categories=categories, limit=limit)
        stats = AmbientCGStats(total_api_assets=total_api, selected_interior=len(assets))
        if dry_run:
            return stats

        out_path.mkdir(parents=True, exist_ok=True)

        with ThreadPoolExecutor(max_workers=max(1, int(workers))) as pool:
            futs = {
                pool.submit(
                    download_and_extract_material,
                    asset,
                    out_path,
                    repo_root=repo_root,
                    resolution=resolution,
                    id_prefix=id_prefix,
                ): asset["assetId"]
                for asset in assets
            }
            done = 0
            for fut in as_completed(futs):
                done += 1
                try:
                    rec, was_cached, used = fut.result()
                    if rec is not None:
                        records.append(rec)
                        stats.total_bytes_on_disk += used
                        if was_cached:
                            stats.skipped_cached += 1
                        else:
                            stats.downloaded += 1
                    else:
                        stats.failed += 1
                except Exception:
                    stats.failed += 1

                if progress_every and (done % progress_every == 0 or done == len(assets)):
                    print(
                        f"  [ambientCG] {done}/{len(assets)} processed | "
                        f"downloaded={stats.downloaded} cached={stats.skipped_cached} "
                        f"failed={stats.failed} disk={stats.total_bytes_on_disk / 1e6:.1f} MB",
                        flush=True,
                    )

    write_offline_materials_index(records, out_path)

    # Upsert into PostgreSQL `surface_materials`
    init_schema(dsn)
    active_embedder: Optional[EmbeddingProvider] = embedder
    if compute_embeddings and active_embedder is None:
        active_embedder = SentenceTransformerEmbedder()

    with connect(dsn) as conn:
        for i in range(0, len(records), batch_size):
            batch = records[i : i + batch_size]
            vecs: Optional[List[List[float]]] = None
            if active_embedder is not None:
                vecs = active_embedder.encode([r["search_text"] for r in batch])

            with conn.cursor() as cur:
                for idx, rec in enumerate(batch):
                    params = {
                        "material_id": rec["material_id"],
                        "source_dataset": rec["source_dataset"],
                        "source_asset_id": rec["source_asset_id"],
                        "name": rec["name"],
                        "category": rec["category"],
                        "surface_types": rec["surface_types"],
                        "allowed_rooms": rec["allowed_rooms"],
                        "styles": rec["styles"],
                        "colors": rec["colors"],
                        "color_hex": rec["color_hex"],
                        "tags": rec["tags"],
                        "tile_width_m": rec["tile_width_m"],
                        "tile_height_m": rec["tile_height_m"],
                        "maps": json.dumps(rec["maps"]),
                        "search_text": rec["search_text"],
                        "embedding": vecs[idx] if vecs is not None else None,
                        "raw_metadata": json.dumps(rec["raw_metadata"]),
                    }
                    cur.execute(_UPSERT_SQL, params)
                    stats.upserted += 1
            conn.commit()

    return stats
