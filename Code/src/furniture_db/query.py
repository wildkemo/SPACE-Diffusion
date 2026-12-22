"""Hybrid PostgreSQL furniture retrieval (B-tree/GIN filters + pgvector + tsvector RRF)."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from furniture_db.db import connect, fetch_catalogue_items_payload, resolve_dsn
from furniture_db.embeddings import EmbeddingProvider, SentenceTransformerEmbedder


@dataclass
class SearchFilter:
    """Structured + natural-language search specification for LLM furniture retrieval."""

    query: Optional[str] = None
    room_type: Optional[str] = None
    categories: Tuple[str, ...] = ()
    layers: Tuple[str, ...] = ()
    styles: Tuple[str, ...] = ()
    materials: Tuple[str, ...] = ()
    colors: Tuple[str, ...] = ()
    source_dataset: Optional[str] = None
    min_width_m: Optional[float] = None
    max_width_m: Optional[float] = None
    min_depth_m: Optional[float] = None
    max_depth_m: Optional[float] = None
    min_height_m: Optional[float] = None
    max_height_m: Optional[float] = None
    limit: int = 12
    max_limit: int = 100
    use_semantic: bool = True
    auto_relax_styles: bool = True
    rrf_k: int = 60

    def clamped_limit(self) -> int:
        return max(1, min(max(1, int(self.max_limit)), int(self.limit)))


# Common US/UK & LLM prompt synonym normalizations so structured filters never miss
_ROOM_TYPE_SYNONYMS: Dict[str, Tuple[str, ...]] = {
    "living_room": ("living",),
    "lounge": ("living",),
    "family_room": ("living",),
    "dining": ("living", "kitchen"),
    "dining_room": ("living", "kitchen"),
    "office": ("bedroom", "living"),
    "home_office": ("bedroom", "living"),
    "study": ("bedroom", "living"),
    "entry": ("foyer",),
    "entryway": ("foyer",),
    "hall": ("corridor", "foyer"),
    "hallway": ("corridor",),
    "bath": ("bathroom",),
    "wc": ("bathroom",),
    "restroom": ("bathroom",),
    "laundry": ("bathroom", "kitchen", "storage"),
    "patio": ("balcony",),
    "terrace": ("balcony",),
    "closet": ("storage", "bedroom"),
}

_COLOR_SYNONYMS: Dict[str, str] = {
    "gray": "grey",
    "charcoal": "grey",
    "slate": "grey",
    "off_white": "ivory",
    "off-white": "ivory",
    "emerald": "green",
    "sage": "green",
    "olive": "green",
    "espresso": "brown",
    "walnut": "brown",
    "oak": "brown",
    "cognac": "brown",
    "brass": "gold",
    "chrome": "silver",
    "stainless": "silver",
    "nickel": "silver",
    "multi": "multicolor",
}

_MATERIAL_SYNONYMS: Dict[str, str] = {
    "solid_wood": "wood",
    "oak": "wood",
    "walnut": "wood",
    "pine": "wood",
    "mdf": "engineered_wood",
    "chipboard": "engineered_wood",
    "stainless_steel": "metal",
    "steel": "metal",
    "iron": "metal",
    "aluminum": "metal",
    "aluminium": "metal",
    "chrome": "metal",
    "leatherette": "faux_leather",
    "pu_leather": "faux_leather",
    "polyester": "fabric",
    "porcelain": "ceramic",
}

_CATEGORY_SYNONYMS: Dict[str, str] = {
    "couch": "sofa",
    "refrigerator": "fridge",
    "freezer": "fridge",
    "cooker": "stove",
    "cooktop": "stove",
    "oven": "stove",
    "range": "stove",
    "hood": "range_hood",
    "washbasin": "bathroom_sink",
    "sink": "bathroom_sink",
    "wc": "toilet",
    "tub": "bathtub",
    "television": "tv",
    "media_console": "tv_stand",
    "bookcase": "bookshelf",
    "armoire": "wardrobe",
    "closet": "wardrobe",
    "end_table": "side_table",
    "bedside_table": "nightstand",
    "area_rug": "rug",
    "carpet": "rug",
    "plant": "planter",
    "pendant": "ceiling_light",
    "chandelier": "ceiling_light",
    "sconce": "wall_sconce",
    "washer": "washing_machine",
    "upper_cabinet": "kitchen_upper_cabinet",
}


_RESULT_COLS = """
    f.catalogue_id,
    f.source_dataset,
    f.name,
    f.category,
    f.svg_symbol,
    f.width_m,
    f.depth_m,
    f.height_m,
    f.front_clearance_m,
    f.default_z_m,
    f.allowed_rooms,
    f.allowed_layers,
    f.styles,
    f.materials,
    f.colors,
    f.color_hex,
    f.brand,
    f.pivot_mode
"""


def build_filter_where(
    filters: SearchFilter,
    alias: str = "f",
) -> Tuple[str, Dict[str, Any]]:
    """Build parameterized SQL WHERE clauses and named bind params for all structured filters."""
    clauses: List[str] = []
    params: Dict[str, Any] = {}
    p = f"{alias}." if alias else ""

    if filters.source_dataset:
        clauses.append(f"{p}source_dataset = %(source_dataset)s")
        params["source_dataset"] = filters.source_dataset.strip().lower()

    if filters.room_type:
        rt = filters.room_type.strip().lower().replace("-", "_").replace(" ", "_")
        mapped_rooms = list(_ROOM_TYPE_SYNONYMS.get(rt, (rt,)))
        if len(mapped_rooms) == 1:
            clauses.append(f"(cardinality({p}allowed_rooms) = 0 OR {p}allowed_rooms @> ARRAY[%(room_type)s]::text[])")
            params["room_type"] = mapped_rooms[0]
        else:
            clauses.append(f"(cardinality({p}allowed_rooms) = 0 OR {p}allowed_rooms && %(room_types)s::text[])")
            params["room_types"] = mapped_rooms

    if filters.categories:
        cats = []
        for c in filters.categories:
            if c and c.strip():
                norm = c.strip().lower().replace("-", "_").replace(" ", "_")
                cats.append(_CATEGORY_SYNONYMS.get(norm, norm))
        if cats:
            clauses.append(f"{p}category = ANY(%(categories)s::text[])")
            params["categories"] = cats

    if filters.layers:
        lyrs = [x.strip().lower() for x in filters.layers if x and x.strip()]
        if lyrs:
            clauses.append(f"{p}allowed_layers && %(layers)s::text[]")
            params["layers"] = lyrs

    if filters.styles:
        sts = [s.strip().lower().replace("-", "_").replace(" ", "_") for s in filters.styles if s and s.strip()]
        if sts:
            clauses.append(f"{p}styles && %(styles)s::text[]")
            params["styles"] = sts

    if filters.materials:
        mats = []
        for m in filters.materials:
            if m and m.strip():
                norm = m.strip().lower().replace("-", "_").replace(" ", "_")
                mats.append(_MATERIAL_SYNONYMS.get(norm, norm))
        if mats:
            clauses.append(f"{p}materials && %(materials)s::text[]")
            params["materials"] = mats

    if filters.colors:
        cols = []
        for c in filters.colors:
            if c and c.strip():
                norm = c.strip().lower().replace("-", "_").replace(" ", "_")
                cols.append(_COLOR_SYNONYMS.get(norm, norm))
        if cols:
            clauses.append(f"{p}colors && %(colors)s::text[]")
            params["colors"] = cols

    for col_name, attr_name, op in (
        ("width_m", "min_width_m", ">="),
        ("width_m", "max_width_m", "<="),
        ("depth_m", "min_depth_m", ">="),
        ("depth_m", "max_depth_m", "<="),
        ("height_m", "min_height_m", ">="),
        ("height_m", "max_height_m", "<="),
    ):
        val = getattr(filters, attr_name)
        if val is not None:
            clauses.append(f"{p}{col_name} {op} %({attr_name})s")
            params[attr_name] = float(val)

    where_sql = " AND ".join(clauses) if clauses else "TRUE"
    return where_sql, params


def build_hybrid_search_sql(
    filters: SearchFilter,
    query_embedding: Optional[Sequence[float]] = None,
) -> Tuple[str, Dict[str, Any]]:
    """Construct parameterized PostgreSQL query for hybrid semantic + FTS + structured retrieval."""
    where_sql, params = build_filter_where(filters, alias="f")
    limit = filters.clamped_limit()
    params["limit"] = limit

    qtext = (filters.query or "").strip()
    if not qtext:
        sql = f"""
        SELECT {_RESULT_COLS}, 1.0::double precision AS score
        FROM furniture_items f
        WHERE {where_sql}
        ORDER BY f.category ASC, f.width_m ASC, f.catalogue_id ASC
        LIMIT %(limit)s
        """
        return sql.strip(), params

    params["qtext"] = qtext
    params["rrf_k"] = max(1, int(filters.rrf_k))
    params["cand_limit"] = max(limit * 8, 80)

    if query_embedding is not None:
        params["qvec"] = list(query_embedding)
        sql = f"""
        WITH filtered AS (
            SELECT {_RESULT_COLS}, f.search_tsv, f.embedding
            FROM furniture_items f
            WHERE {where_sql}
        ),
        sem AS (
            SELECT
                catalogue_id,
                ROW_NUMBER() OVER (ORDER BY embedding <=> %(qvec)s::vector ASC) AS sem_rank
            FROM filtered
            WHERE embedding IS NOT NULL
            ORDER BY embedding <=> %(qvec)s::vector ASC
            LIMIT %(cand_limit)s
        ),
        fts AS (
            SELECT
                catalogue_id,
                ROW_NUMBER() OVER (
                    ORDER BY ts_rank_cd(search_tsv, websearch_to_tsquery('simple', %(qtext)s)) DESC
                ) AS fts_rank
            FROM filtered
            WHERE search_tsv @@ websearch_to_tsquery('simple', %(qtext)s)
            ORDER BY ts_rank_cd(search_tsv, websearch_to_tsquery('simple', %(qtext)s)) DESC
            LIMIT %(cand_limit)s
        ),
        fused AS (
            SELECT
                COALESCE(sem.catalogue_id, fts.catalogue_id) AS catalogue_id,
                COALESCE(1.0 / (%(rrf_k)s + sem.sem_rank), 0.0)
                    + COALESCE(1.0 / (%(rrf_k)s + fts.fts_rank), 0.0) AS score
            FROM sem
            FULL OUTER JOIN fts ON sem.catalogue_id = fts.catalogue_id
        )
        SELECT {_RESULT_COLS}, fused.score
        FROM fused
        JOIN filtered f ON f.catalogue_id = fused.catalogue_id
        ORDER BY fused.score DESC, f.catalogue_id ASC
        LIMIT %(limit)s
        """
        return sql.strip(), params

    # Text-only fallback (PostgreSQL FTS + pg_trgm similarity when embeddings aren't used)
    sql = f"""
    SELECT
        {_RESULT_COLS},
        (
            ts_rank_cd(f.search_tsv, websearch_to_tsquery('simple', %(qtext)s)) * 2.0
            + word_similarity(%(qtext)s, f.name || ' ' || f.search_text)
        )::double precision AS score
    FROM furniture_items f
    WHERE {where_sql}
      AND (
          f.search_tsv @@ websearch_to_tsquery('simple', %(qtext)s)
          OR word_similarity(%(qtext)s, f.name || ' ' || f.search_text) > 0.15
      )
    ORDER BY score DESC, f.catalogue_id ASC
    LIMIT %(limit)s
    """
    return sql.strip(), params


def format_search_hit(row: Dict[str, Any]) -> Dict[str, Any]:
    """Format a PostgreSQL search row into a compact, LLM-friendly item summary."""
    out: Dict[str, Any] = {
        "catalogue_id": str(row["catalogue_id"]),
        "name": str(row["name"]),
        "category": str(row["category"]),
        "width_m": round(float(row["width_m"]), 3),
        "depth_m": round(float(row["depth_m"]), 3),
        "height_m": round(float(row["height_m"]), 3),
        "allowed_rooms": list(row.get("allowed_rooms") or ()),
        "allowed_layers": list(row.get("allowed_layers") or ("floor",)),
    }
    fc = float(row.get("front_clearance_m") or 0.0)
    if fc > 0.0:
        out["front_clearance_m"] = round(fc, 2)
    if row.get("default_z_m") is not None:
        out["default_z_m"] = round(float(row["default_z_m"]), 2)
    if row.get("styles"):
        out["styles"] = list(row["styles"])
    if row.get("materials"):
        out["materials"] = list(row["materials"])
    if row.get("colors"):
        out["colors"] = list(row["colors"])
    if row.get("color_hex"):
        out["color_hex"] = str(row["color_hex"])
    if row.get("brand"):
        out["brand"] = str(row["brand"])
    if row.get("score") is not None:
        out["score"] = round(float(row["score"]), 5)
    return out


class FurnitureCatalogDB:
    """High-level query client over the PostgreSQL `furniture_items` table."""

    def __init__(
        self,
        dsn: Optional[str] = None,
        embedder: Optional[EmbeddingProvider] = None,
    ) -> None:
        self.dsn = resolve_dsn(dsn)
        self._embedder = embedder

    def _get_embedder(self) -> EmbeddingProvider:
        if self._embedder is None:
            self._embedder = SentenceTransformerEmbedder()
        return self._embedder

    def _execute_search(self, filters: SearchFilter, qvec: Optional[List[float]]) -> List[Dict[str, Any]]:
        sql, params = build_hybrid_search_sql(filters, query_embedding=qvec)
        with connect(self.dsn) as conn:
            with conn.cursor() as cur:
                cur.execute(sql, params)
                rows = cur.fetchall()
        return [format_search_hit(r) for r in rows]

    def search_with_meta(self, filters: SearchFilter) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        """Execute hybrid search, auto-relaxing hard `styles` filter if it yields 0 hits."""
        qvec: Optional[List[float]] = None
        if filters.query and filters.query.strip() and filters.use_semantic:
            qvec = self._get_embedder().encode([filters.query.strip()])[0]

        hits = self._execute_search(filters, qvec=qvec)
        meta: Dict[str, Any] = {"style_filter_relaxed": False}

        if not hits and filters.styles and filters.auto_relax_styles:
            relaxed = SearchFilter(
                query=filters.query or " ".join(s.replace("_", " ") for s in filters.styles),
                room_type=filters.room_type,
                categories=filters.categories,
                layers=filters.layers,
                styles=(),
                materials=filters.materials,
                colors=filters.colors,
                source_dataset=filters.source_dataset,
                min_width_m=filters.min_width_m,
                max_width_m=filters.max_width_m,
                min_depth_m=filters.min_depth_m,
                max_depth_m=filters.max_depth_m,
                min_height_m=filters.min_height_m,
                max_height_m=filters.max_height_m,
                limit=filters.limit,
                max_limit=filters.max_limit,
                use_semantic=filters.use_semantic,
                auto_relax_styles=False,
                rrf_k=filters.rrf_k,
            )
            rel_qvec = qvec
            if rel_qvec is None and relaxed.query and relaxed.use_semantic:
                rel_qvec = self._get_embedder().encode([relaxed.query.strip()])[0]
            hits = self._execute_search(relaxed, qvec=rel_qvec)
            meta["style_filter_relaxed"] = True

        return hits, meta

    def search(self, filters: SearchFilter) -> List[Dict[str, Any]]:
        """Execute hybrid structured + semantic/FTS furniture search."""
        hits, _ = self.search_with_meta(filters)
        return hits

    def get_items(self, catalogue_ids: Sequence[str]) -> List[Dict[str, Any]]:
        """Fetch full normalized `catalogue.schema.json` item specs (with `asset_ref`) by IDs."""
        payload = fetch_catalogue_items_payload(dsn=self.dsn, catalogue_ids=catalogue_ids)
        return list(payload.get("items") or [])

    def list_facets(
        self,
        room_type: Optional[str] = None,
        source_dataset: Optional[str] = None,
        top_n: int = 30,
    ) -> Dict[str, Any]:
        """Return counts of available categories, styles, materials, and colors."""
        flt = SearchFilter(room_type=room_type, source_dataset=source_dataset)
        where_sql, params = build_filter_where(flt, alias="f")
        params["top_n"] = max(1, int(top_n))

        with connect(self.dsn) as conn:
            with conn.cursor() as cur:
                cur.execute(f"SELECT COUNT(*) AS cnt FROM furniture_items f WHERE {where_sql}", params)
                total = int(cur.fetchone()["cnt"])

                cur.execute(
                    f"""
                    SELECT category AS val, COUNT(*) AS cnt
                    FROM furniture_items f
                    WHERE {where_sql}
                    GROUP BY category
                    ORDER BY cnt DESC, val ASC
                    LIMIT %(top_n)s
                    """,
                    params,
                )
                categories = {r["val"]: int(r["cnt"]) for r in cur.fetchall()}

                def _array_facet(col: str) -> Dict[str, int]:
                    cur.execute(
                        f"""
                        SELECT tok AS val, COUNT(*) AS cnt
                        FROM furniture_items f, unnest(f.{col}) AS tok
                        WHERE {where_sql}
                        GROUP BY tok
                        ORDER BY cnt DESC, val ASC
                        LIMIT %(top_n)s
                        """,
                        params,
                    )
                    return {r["val"]: int(r["cnt"]) for r in cur.fetchall()}

                styles = _array_facet("styles")
                materials = _array_facet("materials")
                colors = _array_facet("colors")

        return {
            "total_items": total,
            "room_type": room_type,
            "source_dataset": source_dataset,
            "categories": categories,
            "styles": styles,
            "materials": materials,
            "colors": colors,
        }

    def export_catalogue_json(
        self,
        output_path: Path | str,
        filters: Optional[SearchFilter] = None,
    ) -> Dict[str, Any]:
        """Export full DB or filtered subset to a `catalogue.schema.json`-compliant JSON file."""
        if filters is None:
            payload = fetch_catalogue_items_payload(dsn=self.dsn)
        else:
            hits = self.search(filters)
            ids = [h["catalogue_id"] for h in hits]
            payload = fetch_catalogue_items_payload(dsn=self.dsn, catalogue_ids=ids)

        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return payload

    # =========================================================================
    # Surface Materials (ambientCG PBR walls / floors / ceilings)
    # =========================================================================

    def search_materials(
        self,
        *,
        query: Optional[str] = None,
        surface_type: Optional[str] = None,
        room_type: Optional[str] = None,
        categories: Sequence[str] = (),
        styles: Sequence[str] = (),
        colors: Sequence[str] = (),
        limit: int = 12,
        use_semantic: bool = True,
    ) -> List[Dict[str, Any]]:
        """Hybrid structured + semantic/FTS search over PostgreSQL `surface_materials`."""
        lim = max(1, min(100, int(limit)))
        clauses: List[str] = ["TRUE"]
        params: Dict[str, Any] = {"limit": lim}

        if surface_type and str(surface_type).strip():
            clauses.append("m.surface_types @> ARRAY[%(surface_type)s]::TEXT[]")
            params["surface_type"] = str(surface_type).strip().lower()

        if room_type and str(room_type).strip():
            rt = str(room_type).strip().lower()
            mapped = _ROOM_TYPE_SYNONYMS.get(rt, (rt,))
            clauses.append("m.allowed_rooms && %(rooms)s::TEXT[]")
            params["rooms"] = list(mapped)

        if categories:
            cats = [str(c).strip().lower().replace(" ", "_") for c in categories if str(c).strip()]
            if cats:
                clauses.append("m.category = ANY(%(categories)s::TEXT[])")
                params["categories"] = cats

        if styles:
            st = [str(s).strip().lower().replace(" ", "_") for s in styles if str(s).strip()]
            if st:
                clauses.append("m.styles && %(styles)s::TEXT[]")
                params["styles"] = st

        if colors:
            cols = [_COLOR_SYNONYMS.get(str(c).strip().lower(), str(c).strip().lower()) for c in colors if str(c).strip()]
            if cols:
                clauses.append("m.colors && %(colors)s::TEXT[]")
                params["colors"] = cols

        where_sql = " AND ".join(clauses)
        qtext = (query or "").strip()

        qvec: Optional[List[float]] = None
        if qtext and use_semantic:
            emb = self._get_embedder()
            if emb is not None:
                qvec = emb.encode([qtext])[0]

        cols_sql = """
            m.material_id, m.source_dataset, m.source_asset_id, m.name, m.category,
            m.surface_types, m.allowed_rooms, m.styles, m.colors, m.color_hex,
            m.tile_width_m, m.tile_height_m, m.maps
        """

        if qtext and qvec is not None:
            params["qtext"] = qtext
            params["qvec"] = qvec
            params["rrf_k"] = 60
            sql = f"""
            WITH vec_rank AS (
                SELECT m.material_id,
                       ROW_NUMBER() OVER (ORDER BY m.embedding <=> %(qvec)s::vector) AS r_vec
                FROM surface_materials m
                WHERE {where_sql} AND m.embedding IS NOT NULL
                ORDER BY m.embedding <=> %(qvec)s::vector
                LIMIT 120
            ),
            fts_rank AS (
                SELECT m.material_id,
                       ROW_NUMBER() OVER (
                           ORDER BY ts_rank_cd(m.search_tsv, plainto_tsquery('simple', %(qtext)s)) DESC,
                                    similarity(m.name, %(qtext)s) DESC
                       ) AS r_fts
                FROM surface_materials m
                WHERE {where_sql}
                  AND (m.search_tsv @@ plainto_tsquery('simple', %(qtext)s) OR similarity(m.name, %(qtext)s) > 0.12)
                LIMIT 120
            ),
            combined AS (
                SELECT COALESCE(v.material_id, f.material_id) AS material_id,
                       COALESCE(1.0 / (%(rrf_k)s + v.r_vec), 0.0) +
                       COALESCE(1.0 / (%(rrf_k)s + f.r_fts), 0.0) AS score
                FROM vec_rank v
                FULL OUTER JOIN fts_rank f ON v.material_id = f.material_id
            )
            SELECT {cols_sql}, c.score
            FROM combined c
            JOIN surface_materials m ON m.material_id = c.material_id
            ORDER BY c.score DESC, m.material_id ASC
            LIMIT %(limit)s
            """
        elif qtext:
            params["qtext"] = qtext
            sql = f"""
            SELECT {cols_sql},
                   (ts_rank_cd(m.search_tsv, plainto_tsquery('simple', %(qtext)s))
                    + 0.4 * similarity(m.name, %(qtext)s)) AS score
            FROM surface_materials m
            WHERE {where_sql}
              AND (m.search_tsv @@ plainto_tsquery('simple', %(qtext)s)
                   OR similarity(m.name, %(qtext)s) > 0.08
                   OR m.search_text ILIKE '%%' || %(qtext)s || '%%')
            ORDER BY score DESC, m.material_id ASC
            LIMIT %(limit)s
            """
        else:
            sql = f"""
            SELECT {cols_sql}, 1.0 AS score
            FROM surface_materials m
            WHERE {where_sql}
            ORDER BY m.category ASC, m.material_id ASC
            LIMIT %(limit)s
            """

        with connect(self.dsn) as conn:
            with conn.cursor() as cur:
                cur.execute(sql, params)
                rows = cur.fetchall()

        return [
            {
                "material_id": str(r["material_id"]),
                "source_dataset": str(r["source_dataset"]),
                "source_asset_id": str(r["source_asset_id"]),
                "name": str(r["name"]),
                "category": str(r["category"]),
                "surface_types": list(r["surface_types"] or ()),
                "allowed_rooms": list(r["allowed_rooms"] or ()),
                "styles": list(r["styles"] or ()),
                "colors": list(r["colors"] or ()),
                "color_hex": r.get("color_hex"),
                "tile_width_m": round(float(r["tile_width_m"]), 3),
                "tile_height_m": round(float(r["tile_height_m"]), 3),
                "maps": dict(r["maps"] or {}),
            }
            for r in rows
        ]

    def get_materials(self, material_ids: Sequence[str]) -> List[Dict[str, Any]]:
        """Fetch full `surface_materials` records by exact `material_id` values."""
        ids = [str(m).strip() for m in material_ids if str(m).strip()]
        if not ids:
            return []
        with connect(self.dsn) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT material_id, source_dataset, source_asset_id, name, category,
                           surface_types, allowed_rooms, styles, colors, color_hex,
                           tile_width_m, tile_height_m, maps
                    FROM surface_materials
                    WHERE material_id = ANY(%s)
                    ORDER BY material_id ASC
                    """,
                    (ids,),
                )
                rows = cur.fetchall()
        return [
            {
                "material_id": str(r["material_id"]),
                "source_dataset": str(r["source_dataset"]),
                "source_asset_id": str(r["source_asset_id"]),
                "name": str(r["name"]),
                "category": str(r["category"]),
                "surface_types": list(r["surface_types"] or ()),
                "allowed_rooms": list(r["allowed_rooms"] or ()),
                "styles": list(r["styles"] or ()),
                "colors": list(r["colors"] or ()),
                "color_hex": r.get("color_hex"),
                "tile_width_m": round(float(r["tile_width_m"]), 3),
                "tile_height_m": round(float(r["tile_height_m"]), 3),
                "maps": dict(r["maps"] or {}),
            }
            for r in rows
        ]

    def list_material_facets(
        self,
        *,
        surface_type: Optional[str] = None,
        room_type: Optional[str] = None,
        top_n: int = 35,
    ) -> Dict[str, Any]:
        """Return counts of available surface material categories, surfaces, styles, and colors."""
        clauses: List[str] = ["TRUE"]
        params: Dict[str, Any] = {"top_n": max(1, int(top_n))}
        if surface_type and str(surface_type).strip():
            clauses.append("m.surface_types @> ARRAY[%(surface_type)s]::TEXT[]")
            params["surface_type"] = str(surface_type).strip().lower()
        if room_type and str(room_type).strip():
            rt = str(room_type).strip().lower()
            clauses.append("m.allowed_rooms && %(rooms)s::TEXT[]")
            params["rooms"] = list(_ROOM_TYPE_SYNONYMS.get(rt, (rt,)))
        where_sql = " AND ".join(clauses)

        with connect(self.dsn) as conn:
            with conn.cursor() as cur:
                cur.execute(f"SELECT COUNT(*) AS cnt FROM surface_materials m WHERE {where_sql}", params)
                total = int(cur.fetchone()["cnt"])
                cur.execute(
                    f"""
                    SELECT category AS val, COUNT(*) AS cnt
                    FROM surface_materials m
                    WHERE {where_sql}
                    GROUP BY category
                    ORDER BY cnt DESC, val ASC
                    LIMIT %(top_n)s
                    """,
                    params,
                )
                categories = {r["val"]: int(r["cnt"]) for r in cur.fetchall()}

                def _arr_facet(col: str) -> Dict[str, int]:
                    cur.execute(
                        f"""
                        SELECT tok AS val, COUNT(*) AS cnt
                        FROM surface_materials m, unnest(m.{col}) AS tok
                        WHERE {where_sql}
                        GROUP BY tok
                        ORDER BY cnt DESC, val ASC
                        LIMIT %(top_n)s
                        """,
                        params,
                    )
                    return {r["val"]: int(r["cnt"]) for r in cur.fetchall()}

                surface_types = _arr_facet("surface_types")
                styles = _arr_facet("styles")
                colors = _arr_facet("colors")

        return {
            "total_materials": total,
            "surface_type": surface_type,
            "room_type": room_type,
            "categories": categories,
            "surface_types": surface_types,
            "styles": styles,
            "colors": colors,
        }
