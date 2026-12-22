"""CLI for managing and querying the PostgreSQL furniture catalogue database."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Optional, Sequence

from furniture_db.abo_ingest import collect_abo_records, ingest_abo_to_postgres
from furniture_db.ambientcg_ingest import ingest_ambientcg_to_postgres
from furniture_db.db import init_schema, resolve_dsn
from furniture_db.query import FurnitureCatalogDB, SearchFilter
from furniture_db.sh3d_ingest import collect_sh3d_records, ingest_sh3d_to_postgres


def _add_dsn_arg(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--dsn",
        type=str,
        default=None,
        help="PostgreSQL DSN (defaults to DATABASE_URL env var or postgresql://resplan:resplan@localhost:5432/resplan_furniture).",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Manage and query the ResPlan PostgreSQL + pgvector furniture database."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # 1. init
    p_init = sub.add_parser("init", help="Initialize PostgreSQL extensions, furniture_items table, and indexes.")
    _add_dsn_arg(p_init)

    # 2. ingest-abo
    p_ing = sub.add_parser(
        "ingest-abo",
        help="Stream-ingest abo-listings.tar and abo-3dmodels.tar into PostgreSQL (zero extraction).",
    )
    _add_dsn_arg(p_ing)
    p_ing.add_argument("--listings-tar", type=str, default="abo-listings.tar", help="Path to abo-listings.tar.")
    p_ing.add_argument("--models-tar", type=str, default="abo-3dmodels.tar", help="Path to abo-3dmodels.tar.")
    p_ing.add_argument("--max-dim", type=float, default=5.0, help="Reject models with any dimension > max-dim meters (default: 5.0).")
    p_ing.add_argument("--batch-size", type=int, default=128, help="Embedding & DB upsert batch size (default: 128).")
    p_ing.add_argument("--id-prefix", type=str, default="abo:", help="Prefix for catalogue_id (default: 'abo:').")
    p_ing.add_argument("--limit", type=int, default=None, help="Optional cap on number of records to ingest.")
    p_ing.add_argument(
        "--no-scan-glb-headers",
        action="store_true",
        help="Skip scanning GLB JSON headers for pivot_mode & AABB offset (faster, less precise for lighting).",
    )
    p_ing.add_argument(
        "--no-embeddings",
        action="store_true",
        help="Ingest metadata and FTS without computing pgvector semantic embeddings.",
    )
    p_ing.add_argument(
        "--dry-run",
        action="store_true",
        help="Parse archives in memory and print stats without touching PostgreSQL or downloading models.",
    )

    # 2b. ingest-sh3d
    p_sh = sub.add_parser(
        "ingest-sh3d",
        help="Selectively convert & ingest missing-from-ABO Sweet Home 3D fixtures/appliances/TVs into PostgreSQL.",
    )
    _add_dsn_arg(p_sh)
    p_sh.add_argument("--assets-dir", type=str, default="missing-3d-assets", help="Directory containing Sweet Home 3D .zip libraries.")
    p_sh.add_argument("--glb-out-dir", type=str, default="assets/sh3d_glb", help="Output folder for normalized metric .glb files.")
    p_sh.add_argument("--batch-size", type=int, default=64)
    p_sh.add_argument("--id-prefix", type=str, default="sh3d:")
    p_sh.add_argument("--limit", type=int, default=None)
    p_sh.add_argument("--no-convert-glb", action="store_true", help="Skip OBJ-to-GLB mesh conversion (metadata only).")
    p_sh.add_argument("--no-embeddings", action="store_true", help="Skip computing pgvector semantic embeddings.")
    p_sh.add_argument("--dry-run", action="store_true", help="List selected missing items and counts without converting or writing to DB.")

    # 3. search
    p_search = sub.add_parser("search", help="Run hybrid semantic + structured search against PostgreSQL.")
    _add_dsn_arg(p_search)
    p_search.add_argument("--query", "-q", type=str, default=None, help="Style / item natural language query.")
    p_search.add_argument("--room-type", type=str, default=None, help="Filter by allowed room type (e.g., living, bedroom).")
    p_search.add_argument("--category", action="append", default=[], help="Filter by category (repeatable).")
    p_search.add_argument("--layer", action="append", default=[], help="Filter by placement layer (repeatable).")
    p_search.add_argument("--style", action="append", default=[], help="Filter by canonical style (repeatable).")
    p_search.add_argument("--material", action="append", default=[], help="Filter by material (repeatable).")
    p_search.add_argument("--color", action="append", default=[], help="Filter by color (repeatable).")
    p_search.add_argument("--min-width", type=float, default=None)
    p_search.add_argument("--max-width", type=float, default=None)
    p_search.add_argument("--min-depth", type=float, default=None)
    p_search.add_argument("--max-depth", type=float, default=None)
    p_search.add_argument("--min-height", type=float, default=None)
    p_search.add_argument("--max-height", type=float, default=None)
    p_search.add_argument("--limit", type=int, default=10)
    p_search.add_argument("--no-semantic", action="store_true", help="Use PostgreSQL FTS + trigram only (no embedding model).")
    p_search.add_argument("--json", action="store_true", help="Print results as JSON.")

    # 4. facets
    p_fac = sub.add_parser("facets", help="Inspect available categories, styles, materials, and colors.")
    _add_dsn_arg(p_fac)
    p_fac.add_argument("--room-type", type=str, default=None)
    p_fac.add_argument("--source-dataset", type=str, default=None)
    p_fac.add_argument("--top-n", type=int, default=25)

    # 5. export-catalogue
    p_exp = sub.add_parser(
        "export-catalogue",
        help="Export all or filtered items to a catalogue.schema.json file.",
    )
    _add_dsn_arg(p_exp)
    p_exp.add_argument("--output", "-o", type=str, required=True, help="Output catalogue JSON path.")
    p_exp.add_argument("--query", "-q", type=str, default=None)
    p_exp.add_argument("--room-type", type=str, default=None)
    p_exp.add_argument("--category", action="append", default=[])
    p_exp.add_argument("--style", action="append", default=[])
    p_exp.add_argument("--limit", type=int, default=None)
    p_exp.add_argument("--no-semantic", action="store_true")

    # 6. ingest-ambientcg
    p_acg = sub.add_parser(
        "ingest-ambientcg",
        help="Download interior PBR materials from ambientCG v2 API (Color+NormalGL+Roughness) and ingest into PostgreSQL.",
    )
    _add_dsn_arg(p_acg)
    p_acg.add_argument("--out-dir", type=str, default="assets/ambientcg", help="Output folder for extracted PBR textures (default: assets/ambientcg).")
    p_acg.add_argument("--resolution", type=str, default="1K-JPG", help="ambientCG ZIP attribute (default: 1K-JPG).")
    p_acg.add_argument("--category", action="append", default=[], help="Optional ambientCG displayCategory filter (repeatable).")
    p_acg.add_argument("--limit", type=int, default=None, help="Optional cap on number of materials to download.")
    p_acg.add_argument("--workers", type=int, default=8, help="Concurrent download workers (default: 8).")
    p_acg.add_argument("--batch-size", type=int, default=128)
    p_acg.add_argument("--no-embeddings", action="store_true")
    p_acg.add_argument("--from-local", action="store_true", help="Skip ambientCG API and ingest already-downloaded record.json files in --out-dir.")
    p_acg.add_argument("--dry-run", action="store_true")

    # 7. search-materials
    p_sm = sub.add_parser("search-materials", help="Search ambientCG PBR wall/floor/ceiling surface materials.")
    _add_dsn_arg(p_sm)
    p_sm.add_argument("--query", "-q", type=str, default=None)
    p_sm.add_argument("--surface", type=str, choices=["wall", "floor", "ceiling"], default=None)
    p_sm.add_argument("--room-type", type=str, default=None)
    p_sm.add_argument("--category", action="append", default=[])
    p_sm.add_argument("--style", action="append", default=[])
    p_sm.add_argument("--color", action="append", default=[])
    p_sm.add_argument("--limit", type=int, default=12)
    p_sm.add_argument("--no-semantic", action="store_true")
    p_sm.add_argument("--json", action="store_true")

    # 8. material-facets
    p_mf = sub.add_parser("material-facets", help="Inspect available PBR surface material categories, styles, and colors.")
    _add_dsn_arg(p_mf)
    p_mf.add_argument("--surface", type=str, choices=["wall", "floor", "ceiling"], default=None)
    p_mf.add_argument("--room-type", type=str, default=None)
    p_mf.add_argument("--top-n", type=int, default=35)

    return parser


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "init":
        dsn = resolve_dsn(args.dsn)
        init_schema(dsn)
        print(f"Initialized furniture_items schema on {dsn}")
        return

    if args.command == "ingest-abo":
        if args.dry_run:
            _recs, stats = collect_abo_records(
                listings_tar=args.listings_tar,
                models_tar=args.models_tar,
                scan_glb_headers=not args.no_scan_glb_headers,
                max_dim_m=args.max_dim,
                id_prefix=args.id_prefix,
                limit=args.limit,
            )
            print("ABO Dry-Run Summary (zero extraction, no DB write):")
        else:
            stats = ingest_abo_to_postgres(
                listings_tar=args.listings_tar,
                models_tar=args.models_tar,
                dsn=args.dsn,
                scan_glb_headers=not args.no_scan_glb_headers,
                max_dim_m=args.max_dim,
                compute_embeddings=not args.no_embeddings,
                batch_size=args.batch_size,
                id_prefix=args.id_prefix,
                limit=args.limit,
            )
            print("ABO PostgreSQL Ingestion Complete:")
        print(
            f"  Total 3D models: {stats.total_3d_models} | Kept: {stats.kept_records} | "
            f"Excluded type: {stats.skipped_excluded_type} | Unclassified: {stats.skipped_unclassified} | "
            f"Bad scale: {stats.skipped_bad_scale} | GLB headers scanned: {stats.glb_headers_scanned}"
        )
        print("  Top categories:")
        for cat, cnt in list(stats.category_counts.items())[:25]:
            print(f"    {cat:22s}: {cnt}")
        return

    if args.command == "ingest-sh3d":
        if args.dry_run:
            _recs, stats = collect_sh3d_records(
                assets_dir=args.assets_dir,
                id_prefix=args.id_prefix,
                limit=args.limit,
            )
            print("Sweet Home 3D Dry-Run Summary (missing-from-ABO only):")
        else:
            stats = ingest_sh3d_to_postgres(
                assets_dir=args.assets_dir,
                glb_out_dir=args.glb_out_dir,
                dsn=args.dsn,
                convert_glb=not args.no_convert_glb,
                compute_embeddings=not args.no_embeddings,
                batch_size=args.batch_size,
                id_prefix=args.id_prefix,
                limit=args.limit,
            )
            print("Sweet Home 3D PostgreSQL Ingestion Complete:")
        print(
            f"  Total scanned: {stats.total_scanned} | Selected (missing in ABO): {stats.selected_records} | "
            f"GLBs converted: {stats.glbs_converted} | GLB failures: {stats.glb_failures}"
        )
        print("  Categories:")
        for cat, cnt in stats.category_counts.items():
            print(f"    {cat:22s}: {cnt}")
        return

    if args.command == "ingest-ambientcg":
        stats = ingest_ambientcg_to_postgres(
            out_dir=args.out_dir,
            dsn=args.dsn,
            resolution=args.resolution,
            categories=args.category or None,
            limit=args.limit,
            workers=args.workers,
            compute_embeddings=not args.no_embeddings,
            batch_size=args.batch_size,
            dry_run=args.dry_run,
            from_local=args.from_local,
        )
        mode = "Dry-Run" if args.dry_run else "Ingestion Complete"
        print(f"ambientCG {mode}:")
        print(
            f"  API total: {stats.total_api_assets} | Interior selected: {stats.selected_interior} | "
            f"Downloaded: {stats.downloaded} | Cached: {stats.skipped_cached} | Failed: {stats.failed} | "
            f"Upserted: {stats.upserted} | Disk: {stats.total_bytes_on_disk / 1e6:.1f} MB"
        )
        return

    db = FurnitureCatalogDB(dsn=args.dsn)

    if args.command == "search":
        flt = SearchFilter(
            query=args.query,
            room_type=args.room_type,
            categories=tuple(args.category),
            layers=tuple(args.layer),
            styles=tuple(args.style),
            materials=tuple(args.material),
            colors=tuple(args.color),
            min_width_m=args.min_width,
            max_width_m=args.max_width,
            min_depth_m=args.min_depth,
            max_depth_m=args.max_depth,
            min_height_m=args.min_height,
            max_height_m=args.max_height,
            limit=args.limit,
            use_semantic=not args.no_semantic,
        )
        hits = db.search(flt)
        if args.json:
            print(json.dumps(hits, indent=2, ensure_ascii=False))
            return
        print(f"Found {len(hits)} item(s):")
        for h in hits:
            st = ",".join(h.get("styles") or [])
            print(
                f"  {h['catalogue_id']:16s} | {h['category']:15s} | "
                f"{h['width_m']:.2f}x{h['depth_m']:.2f}x{h['height_m']:.2f}m | "
                f"styles=[{st}] | {h['name'][:60]}"
            )
        return

    if args.command == "facets":
        res = db.list_facets(
            room_type=args.room_type,
            source_dataset=args.source_dataset,
            top_n=args.top_n,
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return

    if args.command == "export-catalogue":
        has_filter = any([args.query, args.room_type, args.category, args.style, args.limit])
        flt = (
            SearchFilter(
                query=args.query,
                room_type=args.room_type,
                categories=tuple(args.category),
                styles=tuple(args.style),
                limit=args.limit or 1000,
                max_limit=max(1000, int(args.limit or 1000)),
                use_semantic=not args.no_semantic,
            )
            if has_filter
            else None
        )
        payload = db.export_catalogue_json(Path(args.output), filters=flt)
        print(f"Exported {len(payload.get('items', []))} item(s) -> {args.output}")
        return

    if args.command == "search-materials":
        hits = db.search_materials(
            query=args.query,
            surface_type=args.surface,
            room_type=args.room_type,
            categories=tuple(args.category),
            styles=tuple(args.style),
            colors=tuple(args.color),
            limit=args.limit,
            use_semantic=not args.no_semantic,
        )
        if args.json:
            print(json.dumps(hits, indent=2, ensure_ascii=False))
            return
        print(f"Found {len(hits)} surface material(s):")
        for m in hits:
            surfs = ",".join(m.get("surface_types") or ())
            cols = ",".join(m.get("colors") or ())
            print(
                f"  {m['material_id']:24s} | {m['category']:16s} | [{surfs:18s}] | "
                f"{m.get('color_hex') or '-------'} ({cols}) | {m['name']}"
            )
        return

    if args.command == "material-facets":
        res = db.list_material_facets(
            surface_type=args.surface,
            room_type=args.room_type,
            top_n=args.top_n,
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return


if __name__ == "__main__":
    main()
