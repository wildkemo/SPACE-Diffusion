"""PostgreSQL + pgvector furniture catalogue database, ABO streaming ingester, and LLM retrieval tools."""

from furniture_db.abo_ingest import ABORecord, IngestStats, collect_abo_records, ingest_abo_to_postgres
from furniture_db.ambientcg_ingest import (
    INTERIOR_AMBIENTCG_CATEGORIES,
    AmbientCGStats,
    ingest_ambientcg_to_postgres,
)
from furniture_db.db import (
    DEFAULT_DATABASE_URL,
    fetch_catalogue_items_payload,
    init_schema,
    read_glb_from_asset_ref,
    resolve_dsn,
    row_to_catalogue_item_dict,
)
from furniture_db.embeddings import (
    DEFAULT_EMBEDDING_MODEL,
    EMBEDDING_DIM,
    DeterministicHashEmbedder,
    SentenceTransformerEmbedder,
)
from furniture_db.llm_tools import ANTHROPIC_TOOLS, OPENAI_TOOLS, TOOL_SPECS, FurnitureToolDispatcher
from furniture_db.query import (
    FurnitureCatalogDB,
    SearchFilter,
    build_filter_where,
    build_hybrid_search_sql,
)
from furniture_db.sh3d_ingest import (
    SH3DIngestStats,
    SH3DRecord,
    collect_sh3d_records,
    ingest_sh3d_to_postgres,
)

__all__ = [
    "ABORecord",
    "ANTHROPIC_TOOLS",
    "AmbientCGStats",
    "DEFAULT_DATABASE_URL",
    "DEFAULT_EMBEDDING_MODEL",
    "DeterministicHashEmbedder",
    "EMBEDDING_DIM",
    "FurnitureCatalogDB",
    "FurnitureToolDispatcher",
    "INTERIOR_AMBIENTCG_CATEGORIES",
    "IngestStats",
    "OPENAI_TOOLS",
    "SH3DIngestStats",
    "SH3DRecord",
    "SearchFilter",
    "SentenceTransformerEmbedder",
    "TOOL_SPECS",
    "build_filter_where",
    "build_hybrid_search_sql",
    "collect_abo_records",
    "collect_sh3d_records",
    "fetch_catalogue_items_payload",
    "ingest_abo_to_postgres",
    "ingest_ambientcg_to_postgres",
    "ingest_sh3d_to_postgres",
    "init_schema",
    "read_glb_from_asset_ref",
    "resolve_dsn",
    "row_to_catalogue_item_dict",
]
