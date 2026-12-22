-- Multi-dataset normalized furniture catalogue schema for PostgreSQL 16 + pgvector.
-- Designed for hybrid LLM retrieval (structured dimension/room/category/style filters
-- + full-text tsvector + 384-dim pgvector semantic search) and O(1) GLB tar-slice streaming.

CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pg_trgm;

CREATE TABLE IF NOT EXISTS furniture_items (
    catalogue_id       TEXT PRIMARY KEY,
    source_dataset     TEXT NOT NULL,
    source_item_id     TEXT NOT NULL,
    name               TEXT NOT NULL,
    category           TEXT NOT NULL,
    svg_symbol         TEXT NOT NULL,

    -- Normalized physical bounding dimensions in SI meters (canonical front = +Y, up = +Z)
    width_m            DOUBLE PRECISION NOT NULL CHECK (width_m > 0),
    depth_m            DOUBLE PRECISION NOT NULL CHECK (depth_m > 0),
    height_m           DOUBLE PRECISION NOT NULL CHECK (height_m > 0),
    front_clearance_m  DOUBLE PRECISION NOT NULL DEFAULT 0.0 CHECK (front_clearance_m >= 0),
    default_z_m        DOUBLE PRECISION CHECK (default_z_m IS NULL OR default_z_m >= 0),

    -- Placement constraints & architectural facets
    allowed_rooms      TEXT[] NOT NULL DEFAULT '{}',
    allowed_layers     TEXT[] NOT NULL DEFAULT ARRAY['floor']::TEXT[],
    styles             TEXT[] NOT NULL DEFAULT '{}',
    materials          TEXT[] NOT NULL DEFAULT '{}',
    colors             TEXT[] NOT NULL DEFAULT '{}',
    color_hex          TEXT,
    brand              TEXT,

    -- Multi-dataset 3D asset reference (zero-extraction tar byte-offset or file path / URL)
    storage_kind       TEXT CHECK (storage_kind IS NULL OR storage_kind IN ('tar_slice', 'file_path', 'url')),
    archive_path       TEXT,
    mesh_path          TEXT,
    tar_offset         BIGINT CHECK (tar_offset IS NULL OR tar_offset >= 0),
    tar_size           BIGINT CHECK (tar_size IS NULL OR tar_size >= 0),
    up_axis            TEXT,
    front_axis         TEXT,
    pivot_mode         TEXT CHECK (pivot_mode IS NULL OR pivot_mode IN ('floor', 'ceiling', 'wall')),
    mesh_bbox_offset_m DOUBLE PRECISION[],

    -- Hybrid search fields (multilingual-safe 'simple' tsvector + 384-dim pgvector)
    search_text        TEXT NOT NULL DEFAULT '',
    search_tsv         TSVECTOR GENERATED ALWAYS AS (
        to_tsvector(
            'simple',
            coalesce(name, '') || ' ' ||
            coalesce(category, '') || ' ' ||
            coalesce(brand, '') || ' ' ||
            coalesce(search_text, '')
        )
    ) STORED,
    embedding          VECTOR(384),

    -- Original / extra dataset-specific metadata (bullet points, node paths, image IDs, etc.)
    raw_metadata       JSONB NOT NULL DEFAULT '{}'::JSONB,
    created_at         TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at         TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- Idempotent column migrations for existing databases
ALTER TABLE furniture_items
    ADD COLUMN IF NOT EXISTS default_z_m DOUBLE PRECISION CHECK (default_z_m IS NULL OR default_z_m >= 0);

-- B-tree indexes for fast numeric dimension & category filtering
CREATE INDEX IF NOT EXISTS idx_furniture_source_dataset
    ON furniture_items (source_dataset);

CREATE INDEX IF NOT EXISTS idx_furniture_category_dims
    ON furniture_items (category, width_m, depth_m, height_m);

CREATE INDEX IF NOT EXISTS idx_furniture_dims
    ON furniture_items (width_m, depth_m, height_m);

-- GIN indexes for array facets, full-text search, and JSONB metadata
CREATE INDEX IF NOT EXISTS idx_furniture_allowed_rooms
    ON furniture_items USING GIN (allowed_rooms);

CREATE INDEX IF NOT EXISTS idx_furniture_allowed_layers
    ON furniture_items USING GIN (allowed_layers);

CREATE INDEX IF NOT EXISTS idx_furniture_styles
    ON furniture_items USING GIN (styles);

CREATE INDEX IF NOT EXISTS idx_furniture_materials
    ON furniture_items USING GIN (materials);

CREATE INDEX IF NOT EXISTS idx_furniture_colors
    ON furniture_items USING GIN (colors);

CREATE INDEX IF NOT EXISTS idx_furniture_search_tsv
    ON furniture_items USING GIN (search_tsv);

CREATE INDEX IF NOT EXISTS idx_furniture_raw_metadata
    ON furniture_items USING GIN (raw_metadata);

-- HNSW index for fast approximate cosine similarity over 384-dim semantic embeddings
CREATE INDEX IF NOT EXISTS idx_furniture_embedding_hnsw
    ON furniture_items USING hnsw (embedding vector_cosine_ops);


-- =============================================================================
-- Surface Finishes & PBR Materials (ambientCG + procedural/custom wall/floor/ceiling)
-- =============================================================================
CREATE TABLE IF NOT EXISTS surface_materials (
    material_id        TEXT PRIMARY KEY,
    source_dataset     TEXT NOT NULL,
    source_asset_id    TEXT NOT NULL,
    name               TEXT NOT NULL,
    category           TEXT NOT NULL,
    surface_types      TEXT[] NOT NULL DEFAULT ARRAY['wall']::TEXT[],
    allowed_rooms      TEXT[] NOT NULL DEFAULT '{}',
    styles             TEXT[] NOT NULL DEFAULT '{}',
    colors             TEXT[] NOT NULL DEFAULT '{}',
    color_hex          TEXT,
    tags               TEXT[] NOT NULL DEFAULT '{}',
    tile_width_m       DOUBLE PRECISION NOT NULL DEFAULT 1.0 CHECK (tile_width_m > 0),
    tile_height_m      DOUBLE PRECISION NOT NULL DEFAULT 1.0 CHECK (tile_height_m > 0),
    maps               JSONB NOT NULL DEFAULT '{}'::JSONB,
    search_text        TEXT NOT NULL DEFAULT '',
    search_tsv         TSVECTOR GENERATED ALWAYS AS (
        to_tsvector(
            'simple',
            coalesce(name, '') || ' ' ||
            coalesce(category, '') || ' ' ||
            coalesce(search_text, '')
        )
    ) STORED,
    embedding          VECTOR(384),
    raw_metadata       JSONB NOT NULL DEFAULT '{}'::JSONB,
    created_at         TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at         TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_surface_materials_source
    ON surface_materials (source_dataset);

CREATE INDEX IF NOT EXISTS idx_surface_materials_category
    ON surface_materials (category);

CREATE INDEX IF NOT EXISTS idx_surface_materials_surface_types
    ON surface_materials USING GIN (surface_types);

CREATE INDEX IF NOT EXISTS idx_surface_materials_allowed_rooms
    ON surface_materials USING GIN (allowed_rooms);

CREATE INDEX IF NOT EXISTS idx_surface_materials_styles
    ON surface_materials USING GIN (styles);

CREATE INDEX IF NOT EXISTS idx_surface_materials_colors
    ON surface_materials USING GIN (colors);

CREATE INDEX IF NOT EXISTS idx_surface_materials_search_tsv
    ON surface_materials USING GIN (search_tsv);

CREATE INDEX IF NOT EXISTS idx_surface_materials_embedding_hnsw
    ON surface_materials USING hnsw (embedding vector_cosine_ops);
