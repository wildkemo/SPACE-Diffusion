"""PostgreSQL connection management, schema initialization, catalogue hydration, and O(1) GLB tar reader."""

from __future__ import annotations

import os
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence

DEFAULT_DATABASE_URL = "postgresql://resplan:resplan@localhost:5432/resplan_furniture"
SCHEMA_SQL_PATH = Path(__file__).resolve().parent / "schema.sql"


def resolve_dsn(dsn: Optional[str] = None) -> str:
    """Resolve PostgreSQL DSN from explicit argument, `DATABASE_URL` env var, or project default."""
    if dsn and dsn.strip():
        return dsn.strip()
    env_url = os.environ.get("DATABASE_URL", "").strip()
    if env_url:
        return env_url
    return DEFAULT_DATABASE_URL


def _import_psycopg():
    try:
        import psycopg  # type: ignore[import-not-found]
        from psycopg.rows import dict_row  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "PostgreSQL support requires 'psycopg[binary]' and 'pgvector'. "
            "Install them with: pip install 'psycopg[binary]>=3.1.0' 'pgvector>=0.3.0'"
        ) from exc
    return psycopg, dict_row


@contextmanager
def connect(dsn: Optional[str] = None, register_pgvector: bool = True) -> Iterator[Any]:
    """Open a PostgreSQL connection with `dict_row` factory and optional `pgvector` adapter registration."""
    psycopg, dict_row = _import_psycopg()
    conn = psycopg.connect(resolve_dsn(dsn), row_factory=dict_row)
    try:
        if register_pgvector:
            try:
                from pgvector.psycopg import register_vector  # type: ignore[import-not-found]

                register_vector(conn)
            except Exception:
                # Extension may not exist yet (e.g., before `init_schema()` runs).
                pass
        yield conn
    finally:
        conn.close()


def init_schema(dsn: Optional[str] = None) -> None:
    """Create `vector`/`pg_trgm` extensions, `furniture_items` table, and all indexes idempotently."""
    sql = SCHEMA_SQL_PATH.read_text(encoding="utf-8")
    with connect(dsn, register_pgvector=False) as conn:
        with conn.cursor() as cur:
            cur.execute(sql)
        conn.commit()


def row_to_catalogue_item_dict(row: Dict[str, Any]) -> Dict[str, Any]:
    """Convert a `furniture_items` DB row into a `catalogue.schema.json`-compliant dictionary."""
    item: Dict[str, Any] = {
        "catalogue_id": str(row["catalogue_id"]),
        "name": str(row["name"]),
        "category": str(row["category"]),
        "width_m": round(float(row["width_m"]), 4),
        "depth_m": round(float(row["depth_m"]), 4),
        "height_m": round(float(row["height_m"]), 4),
        "svg_symbol": str(row.get("svg_symbol") or "generic"),
    }
    if row.get("allowed_rooms"):
        item["allowed_rooms"] = list(row["allowed_rooms"])
    if row.get("allowed_layers"):
        item["allowed_layers"] = list(row["allowed_layers"])
    fc = float(row.get("front_clearance_m") or 0.0)
    if fc > 0.0:
        item["front_clearance_m"] = round(fc, 4)
    if row.get("default_z_m") is not None:
        item["default_z_m"] = round(float(row["default_z_m"]), 4)
    if row.get("color_hex"):
        item["color"] = str(row["color_hex"])
    if row.get("styles"):
        item["styles"] = list(row["styles"])
    if row.get("materials"):
        item["materials"] = list(row["materials"])
    if row.get("brand"):
        item["brand"] = str(row["brand"])

    asset_ref: Dict[str, Any] = {}
    if row.get("source_dataset"):
        asset_ref["source_dataset"] = str(row["source_dataset"])
    if row.get("source_item_id"):
        asset_ref["source_id"] = str(row["source_item_id"])
    if row.get("storage_kind"):
        asset_ref["storage_kind"] = str(row["storage_kind"])
    if row.get("archive_path"):
        asset_ref["archive_path"] = str(row["archive_path"])
    if row.get("mesh_path"):
        asset_ref["mesh_path"] = str(row["mesh_path"])
    if row.get("tar_offset") is not None:
        asset_ref["tar_offset"] = int(row["tar_offset"])
    if row.get("tar_size") is not None:
        asset_ref["tar_size"] = int(row["tar_size"])
    if row.get("up_axis"):
        asset_ref["up_axis"] = str(row["up_axis"])
    if row.get("front_axis"):
        asset_ref["front_axis"] = str(row["front_axis"])
    if row.get("pivot_mode"):
        asset_ref["pivot_mode"] = str(row["pivot_mode"])
    if row.get("mesh_bbox_offset_m"):
        asset_ref["mesh_bbox_offset_m"] = [round(float(v), 4) for v in row["mesh_bbox_offset_m"]]

    if asset_ref:
        item["asset_ref"] = asset_ref
    return item


_CATALOGUE_SELECT_COLS = """
    catalogue_id, source_dataset, source_item_id, name, category, svg_symbol,
    width_m, depth_m, height_m, front_clearance_m, default_z_m,
    allowed_rooms, allowed_layers, styles, materials, colors, color_hex, brand,
    storage_kind, archive_path, mesh_path, tar_offset, tar_size,
    up_axis, front_axis, pivot_mode, mesh_bbox_offset_m
"""


def fetch_catalogue_items_payload(
    dsn: Optional[str] = None,
    catalogue_ids: Optional[Iterable[str]] = None,
    source_dataset: Optional[str] = None,
    limit: Optional[int] = None,
) -> Dict[str, Any]:
    """Fetch normalized furniture items from PostgreSQL as a `catalogue.schema.json` payload dict."""
    where_clauses: List[str] = []
    params: List[Any] = []

    if catalogue_ids is not None:
        id_list = [str(cid).strip() for cid in catalogue_ids if str(cid).strip()]
        if not id_list:
            return {
                "schema_version": "1.0",
                "source_dataset": source_dataset or "postgres",
                "units": "m",
                "items": [],
            }
        where_clauses.append("catalogue_id = ANY(%s)")
        params.append(id_list)

    if source_dataset:
        where_clauses.append("source_dataset = %s")
        params.append(source_dataset)

    sql = f"SELECT {_CATALOGUE_SELECT_COLS} FROM furniture_items"
    if where_clauses:
        sql += " WHERE " + " AND ".join(where_clauses)
    sql += " ORDER BY catalogue_id ASC"
    if limit is not None and limit > 0:
        sql += " LIMIT %s"
        params.append(int(limit))

    with connect(dsn) as conn:
        with conn.cursor() as cur:
            cur.execute(sql, params)
            rows: Sequence[Dict[str, Any]] = cur.fetchall()

    datasets = sorted({str(r["source_dataset"]) for r in rows if r.get("source_dataset")})
    src_label = source_dataset or (datasets[0] if len(datasets) == 1 else ("+".join(datasets) if datasets else "postgres"))
    return {
        "schema_version": "1.0",
        "source_dataset": src_label,
        "units": "m",
        "items": [row_to_catalogue_item_dict(r) for r in rows],
    }


_REPO_ROOT = Path(__file__).resolve().parents[3]


def _resolve_local_asset_path(raw_path: str, base_dir: Optional[Path] = None) -> Path:
    """Resolve an asset file/archive path relative to `base_dir`, CWD, or the project root."""
    p = Path(str(raw_path))
    if p.is_absolute():
        return p
    if base_dir is not None:
        cand = (base_dir / p).resolve()
        if cand.exists():
            return cand
    cwd_cand = p.resolve()
    if cwd_cand.exists():
        return cwd_cand
    repo_cand = (_REPO_ROOT / p).resolve()
    if repo_cand.exists():
        return repo_cand
    return (base_dir / p).resolve() if base_dir is not None else cwd_cand


def read_glb_from_asset_ref(
    asset_ref: Dict[str, Any],
    base_dir: Optional[Path] = None,
) -> bytes:
    """O(1) zero-extraction reader returning raw `.glb` bytes from a `tar_slice` or `file_path` `asset_ref`."""
    kind = str(asset_ref.get("storage_kind") or "").strip().lower()
    if kind == "tar_slice":
        archive_raw = asset_ref.get("archive_path")
        offset = asset_ref.get("tar_offset")
        size = asset_ref.get("tar_size")
        if not archive_raw or offset is None or size is None:
            raise ValueError("tar_slice asset_ref requires 'archive_path', 'tar_offset', and 'tar_size'.")
        archive = _resolve_local_asset_path(str(archive_raw), base_dir=base_dir)
        if not archive.is_file():
            raise FileNotFoundError(f"Archive file not found: {archive}")
        with archive.open("rb") as fh:
            fh.seek(int(offset))
            data = fh.read(int(size))
        if len(data) != int(size):
            raise IOError(f"Short read from {archive}: expected {size} bytes at offset {offset}, got {len(data)}.")
        return data

    if kind == "file_path":
        mesh_raw = asset_ref.get("mesh_path")
        if not mesh_raw:
            raise ValueError("file_path asset_ref requires 'mesh_path'.")
        p = _resolve_local_asset_path(str(mesh_raw), base_dir=base_dir)
        return p.read_bytes()

    raise ValueError(f"Unsupported asset_ref storage_kind for local GLB read: {kind!r}")
