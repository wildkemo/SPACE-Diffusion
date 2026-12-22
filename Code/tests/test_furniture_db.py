"""Offline unit tests for `furniture_db` and new `room_rep` ABO/DB integration features.

Runs completely offline with zero Docker containers, zero pretrained model downloads,
and zero extraction of real archives.
"""

from __future__ import annotations

import csv
import gzip
import io
import json
import struct
import subprocess
import sys
import tarfile
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Dict, List

import pytest

from furniture_db import (
    ANTHROPIC_TOOLS,
    OPENAI_TOOLS,
    DeterministicHashEmbedder,
    FurnitureToolDispatcher,
    SearchFilter,
    build_hybrid_search_sql,
    collect_abo_records,
    read_glb_from_asset_ref,
    row_to_catalogue_item_dict,
)
from furniture_db.abo_ingest import (
    classify_abo_category,
    extract_canonical_colors,
    extract_canonical_materials,
    extract_canonical_styles,
    parse_glb_header_from_stream,
)
from room_rep import (
    AssemblyConfig,
    ExtractionConfig,
    assemble_furnished_plan,
    extract_floorplan_rooms,
    load_catalogue,
    validate_room_placements,
)
from room_rep.catalogue import infer_default_allowed_layers, infer_svg_symbol
from room_rep.svg_symbols import render_furniture_symbol_svg

CODE_DIR = Path(__file__).resolve().parents[1]


def _make_minimal_glb(pos_min: List[float], pos_max: List[float]) -> bytes:
    """Build a valid minimal GLB 2.0 binary with a single POSITION accessor min/max."""
    gltf = {
        "asset": {"version": "2.0"},
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0}}]}],
        "accessors": [
            {
                "componentType": 5126,
                "count": 8,
                "type": "VEC3",
                "min": pos_min,
                "max": pos_max,
            }
        ],
    }
    json_bytes = json.dumps(gltf).encode("utf-8")
    pad = (4 - (len(json_bytes) % 4)) % 4
    json_chunk = json_bytes + (b" " * pad)
    total_len = 12 + 8 + len(json_chunk)
    header = struct.pack("<4sII", b"glTF", 2, total_len)
    chunk_hdr = struct.pack("<II", len(json_chunk), 0x4E4F534A)
    return header + chunk_hdr + json_chunk


def _add_bytes_to_tar(tf: tarfile.TarFile, arcname: str, data: bytes) -> None:
    info = tarfile.TarInfo(name=arcname)
    info.size = len(data)
    tf.addfile(info, io.BytesIO(data))


def test_imports_stay_decoupled_from_torch_and_psycopg() -> None:
    """Importing `room_rep` and `furniture_db` must never eagerly import torch, psycopg, or sentence_transformers."""
    code = (
        "import sys; import room_rep; import furniture_db; "
        "assert 'torch' not in sys.modules, 'torch eagerly imported!'; "
        "assert 'psycopg' not in sys.modules, 'psycopg eagerly imported!'; "
        "assert 'sentence_transformers' not in sys.modules, 'sentence_transformers eagerly imported!'"
    )
    res = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(CODE_DIR),
        env={"PYTHONPATH": str(CODE_DIR / "src")},
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"Decoupling check failed: {res.stderr}"


def test_glb_header_pivot_mode_detection() -> None:
    floor_glb = _make_minimal_glb([-1.0, 0.0, -0.5], [1.0, 0.85, 0.4])
    pm, off = parse_glb_header_from_stream(io.BytesIO(floor_glb))
    assert pm == "floor"
    assert off == pytest.approx((0.0, 0.425, -0.05), abs=1e-4)

    ceil_glb = _make_minimal_glb([-0.2, -0.65, -0.2], [0.2, 0.0, 0.2])
    pm_c, off_c = parse_glb_header_from_stream(io.BytesIO(ceil_glb))
    assert pm_c == "ceiling"
    assert off_c == pytest.approx((0.0, -0.325, 0.0), abs=1e-4)

    wall_glb = _make_minimal_glb([-0.3, -0.4, 0.0], [0.3, 0.4, 0.06])
    pm_w, off_w = parse_glb_header_from_stream(io.BytesIO(wall_glb))
    assert pm_w == "wall"
    assert off_w == pytest.approx((0.0, 0.0, 0.03), abs=1e-4)


def test_symbol_inference_word_boundaries_and_new_symbols() -> None:
    # Ensure "woven" does NOT match "oven" -> "stove"
    assert infer_svg_symbol("woven_rug") == "rug"
    assert infer_svg_symbol("woven_basket") == "generic"
    # Ensure parent path "/Lighting & Ceiling Fans/.../Table Lamps" does NOT misclassify as ceiling_light
    assert (
        classify_abo_category(
            "LAMP",
            "Stone & Beam Ceramic Table Lamp",
            ["/Categories/Lighting & Ceiling Fans/Lamps & Shades/Table Lamps"],
            0.35,
            0.35,
            0.55,
            pivot_mode="floor",
        )
        == "table_lamp"
    )
    assert (
        classify_abo_category(
            "LAMP",
            "Rivet Standing Floor Lamp",
            ["/Categories/Lighting & Ceiling Fans/Lamps & Shades/Floor Lamps"],
            0.40,
            0.40,
            1.55,
            pivot_mode="floor",
        )
        == "floor_lamp"
    )
    assert infer_svg_symbol("ottoman") == "ottoman"
    assert infer_svg_symbol("wall_art") == "wall_art"
    assert infer_svg_symbol("wall_sconce") == "wall_sconce"
    assert infer_svg_symbol("ceiling_fan") == "ceiling_fan"
    assert infer_svg_symbol("kitchen_cart") == "kitchen_cart"

    assert infer_default_allowed_layers("wall_art") == ("wall_mounted",)
    assert infer_default_allowed_layers("wall_sconce") == ("wall_mounted",)
    assert infer_default_allowed_layers("table_lamp") == ("on_surface",)
    assert infer_default_allowed_layers("ceiling_fan") == ("ceiling",)

    # Every new architectural symbol must render well-formed SVG XML
    for sym in (
        "ottoman",
        "wall_art",
        "wall_sconce",
        "ceiling_fan",
        "kitchen_cart",
        "dishwasher",
        "microwave",
        "range_hood",
        "kitchen_upper_cabinet",
        "washing_machine",
        "bidet",
        "radiator",
        "fireplace",
        "towel_rack",
    ):
        frag = render_furniture_symbol_svg(sym, w=60.0, d=36.0, label=sym)
        ET.fromstring(f'<g xmlns="http://www.w3.org/2000/svg">{frag}</g>')


def test_synthetic_abo_tar_ingest_dedup_filtering_and_o1_glb_read(tmp_path: Path) -> None:
    listings_tar = tmp_path / "abo-listings.tar"
    models_tar = tmp_path / "abo-3dmodels.tar"

    # Build synthetic listings covering dedup, ceiling/wall lighting, multilingual, bad scale, and junk
    listings = [
        # Duplicate model across GB and US -> US should win
        {
            "item_id": "B0SOFA0001",
            "3dmodel_id": "B0SOFA0001",
            "country": "GB",
            "domain_name": "amazon.co.uk",
            "product_type": [{"value": "SOFA"}],
            "item_name": [{"language_tag": "en_GB", "value": "UK Sofa"}],
        },
        {
            "item_id": "B0SOFA0001",
            "3dmodel_id": "B0SOFA0001",
            "country": "US",
            "domain_name": "amazon.com",
            "brand": [{"language_tag": "en_US", "value": "Rivet"}],
            "product_type": [{"value": "SOFA"}],
            "item_name": [{"language_tag": "en_US", "value": "Rivet Mid-Century Modern Velvet Sofa"}],
            "style": [{"language_tag": "en_US", "value": "Mid-Century Modern"}, {"language_tag": "en_US", "value": "0"}],
            "material": [{"language_tag": "zh_CN", "value": "木头"}, {"language_tag": "en_US", "value": "Velvet"}],
            "color": [{"language_tag": "en_US", "standardized_values": ["Green"], "value": "Emerald Green"}],
            "color_code": ["#1B5E3A"],
            "node": [{"node_id": 1, "node_name": "/Categories/Furniture/Living Room Furniture/Sofas & Couches"}],
            "bullet_point": [{"language_tag": "en_US", "value": "Solid wood frame with plush velvet cushions."}],
        },
        # Ceiling pendant in LIGHT_FIXTURE
        {
            "item_id": "B0CEIL0002",
            "3dmodel_id": "B0CEIL0002",
            "country": "US",
            "product_type": [{"value": "LIGHT_FIXTURE"}],
            "item_name": [{"language_tag": "en_US", "value": "Industrial Glass Pendant Light"}],
            "node": [{"node_id": 2, "node_name": "/Lighting/Ceiling Lights/Pendant Lights"}],
        },
        # Wall sconce in LIGHT_FIXTURE (detected via GLB wall pivot)
        {
            "item_id": "B0WALL0003",
            "3dmodel_id": "B0WALL0003",
            "country": "US",
            "product_type": [{"value": "LIGHT_FIXTURE"}],
            "item_name": [{"language_tag": "en_US", "value": "Modern Brass Fixture"}],
            "node": [{"node_id": 3, "node_name": "/Lighting/Wall Lamps & Sconces"}],
        },
        # Non-English Italian wardrobe in CABINET
        {
            "item_id": "B0WARD0004",
            "3dmodel_id": "B0WARD0004",
            "country": "IT",
            "product_type": [{"value": "CABINET"}],
            "item_name": [{"language_tag": "it_IT", "value": "Movian Armadio Moderno Legno"}],
            "material": [{"language_tag": "it_IT", "value": "Legno"}],
            "color": [{"language_tag": "it_IT", "value": "Bianco"}],
            "node": [{"node_id": 4, "node_name": "/Casa/Mobili/Armadi"}],
        },
        # Corrupt 221m cm-scaled sofa -> must be skipped
        {
            "item_id": "B0HUGE0005",
            "3dmodel_id": "B0HUGE0005",
            "country": "US",
            "product_type": [{"value": "SOFA"}],
            "item_name": [{"language_tag": "en_US", "value": "Broken CM Scale Sofa"}],
        },
        # Non-interior sporting goods -> must be excluded
        {
            "item_id": "B0DUMB0006",
            "3dmodel_id": "B0DUMB0006",
            "country": "US",
            "product_type": [{"value": "SPORTING_GOODS"}],
            "item_name": [{"language_tag": "en_US", "value": "Hex Dumbbell 20 lb"}],
        },
    ]
    ndjson_gz = gzip.compress(("\n".join(json.dumps(x) for x in listings) + "\n").encode("utf-8"))
    with tarfile.open(listings_tar, "w") as ltf:
        _add_bytes_to_tar(ltf, "listings/metadata/listings_0.json.gz", ndjson_gz)

    # Build synthetic 3dmodels.tar with 3dmodels.csv.gz + minimal GLB binaries
    csv_buf = io.StringIO()
    writer = csv.writer(csv_buf)
    writer.writerow([
        "3dmodel_id", "path", "meshes", "materials", "textures", "images",
        "image_height_max", "image_height_min", "image_width_max", "image_width_min",
        "vertices", "faces", "extent_x", "extent_y", "extent_z",
    ])
    # Note: ABO extent_x=width, extent_y=height, extent_z=depth
    writer.writerow(["B0SOFA0001", "1/B0SOFA0001.glb", 1, 1, 3, 3, 2048, 2048, 2048, 2048, 5000, 8000, 2.15, 0.86, 0.92])
    writer.writerow(["B0CEIL0002", "2/B0CEIL0002.glb", 1, 1, 3, 3, 2048, 2048, 2048, 2048, 1200, 2000, 0.35, 0.65, 0.35])
    writer.writerow(["B0WALL0003", "3/B0WALL0003.glb", 1, 1, 3, 3, "", "", "", "", 900, 1400, 0.22, 0.34, 0.14])
    writer.writerow(["B0WARD0004", "4/B0WARD0004.glb", 1, 1, 3, 3, 2048, 2048, 2048, 2048, 3000, 5000, 1.80, 2.10, 0.60])
    writer.writerow(["B0HUGE0005", "5/B0HUGE0005.glb", 1, 1, 3, 3, 2048, 2048, 2048, 2048, 5000, 8000, 221.18, 99.71, 85.24])
    writer.writerow(["B0DUMB0006", "6/B0DUMB0006.glb", 1, 1, 3, 3, 2048, 2048, 2048, 2048, 500, 800, 0.30, 0.12, 0.14])
    csv_gz = gzip.compress(csv_buf.getvalue().encode("utf-8"))

    glb_map = {
        "3dmodels/original/1/B0SOFA0001.glb": _make_minimal_glb([-1.075, 0.0, -0.46], [1.075, 0.86, 0.46]),
        "3dmodels/original/2/B0CEIL0002.glb": _make_minimal_glb([-0.175, -0.65, -0.175], [0.175, 0.0, 0.175]),
        "3dmodels/original/3/B0WALL0003.glb": _make_minimal_glb([-0.11, -0.17, 0.0], [0.11, 0.17, 0.14]),
        "3dmodels/original/4/B0WARD0004.glb": _make_minimal_glb([-0.90, 0.0, -0.30], [0.90, 2.10, 0.30]),
        "3dmodels/original/5/B0HUGE0005.glb": _make_minimal_glb([-110.0, 0.0, -42.0], [110.0, 99.7, 42.0]),
        "3dmodels/original/6/B0DUMB0006.glb": _make_minimal_glb([-0.15, 0.0, -0.07], [0.15, 0.12, 0.07]),
    }
    with tarfile.open(models_tar, "w") as mtf:
        _add_bytes_to_tar(mtf, "3dmodels/metadata/3dmodels.csv.gz", csv_gz)
        for arcname, payload in glb_map.items():
            _add_bytes_to_tar(mtf, arcname, payload)

    recs, stats = collect_abo_records(
        listings_tar=listings_tar,
        models_tar=models_tar,
        scan_glb_headers=True,
        archive_path_ref=str(models_tar),
    )
    assert stats.total_3d_models == 6
    assert stats.kept_records == 4
    assert stats.skipped_bad_scale == 1
    assert stats.skipped_excluded_type == 1
    assert stats.glb_headers_scanned == 6

    by_id = {r.catalogue_id: r for r in recs}
    sofa = by_id["abo:B0SOFA0001"]
    assert sofa.name == "Rivet Mid-Century Modern Velvet Sofa"  # US listing won over GB
    assert sofa.category == "sofa"
    assert sofa.width_m == 2.15 and sofa.depth_m == 0.92 and sofa.height_m == 0.86  # X, Z, Y mapped!
    assert "mid_century_modern" in sofa.styles and "modern" in sofa.styles
    assert "velvet" in sofa.materials
    assert "green" in sofa.colors and sofa.color_hex == "#1B5E3A"
    assert sofa.pivot_mode == "floor"
    assert sofa.tar_offset is not None and sofa.tar_size == len(glb_map["3dmodels/original/1/B0SOFA0001.glb"])

    # Verify ceiling & wall lighting pivots
    assert by_id["abo:B0CEIL0002"].category == "ceiling_light"
    assert by_id["abo:B0CEIL0002"].allowed_layers == ("ceiling",)
    assert by_id["abo:B0WALL0003"].category == "wall_sconce"
    assert by_id["abo:B0WALL0003"].allowed_layers == ("wall_mounted",)

    # Verify multilingual Italian wardrobe normalization
    ward = by_id["abo:B0WARD0004"]
    assert ward.category == "wardrobe"
    assert "modern" in ward.styles
    assert "wood" in ward.materials
    assert "white" in ward.colors

    # Verify O(1) zero-extraction GLB read returns exact original bytes!
    cat_payload = {
        "schema_version": "1.0",
        "source_dataset": "abo",
        "units": "m",
        "items": [
            row_to_catalogue_item_dict(
                {
                    "catalogue_id": r.catalogue_id,
                    "source_dataset": r.source_dataset,
                    "source_item_id": r.source_item_id,
                    "name": r.name,
                    "category": r.category,
                    "svg_symbol": r.svg_symbol,
                    "width_m": r.width_m,
                    "depth_m": r.depth_m,
                    "height_m": r.height_m,
                    "front_clearance_m": r.front_clearance_m,
                    "allowed_rooms": r.allowed_rooms,
                    "allowed_layers": r.allowed_layers,
                    "styles": r.styles,
                    "materials": r.materials,
                    "colors": r.colors,
                    "color_hex": r.color_hex,
                    "brand": r.brand,
                    "storage_kind": r.storage_kind,
                    "archive_path": r.archive_path,
                    "mesh_path": r.mesh_path,
                    "tar_offset": r.tar_offset,
                    "tar_size": r.tar_size,
                    "up_axis": r.up_axis,
                    "front_axis": r.front_axis,
                    "pivot_mode": r.pivot_mode,
                    "mesh_bbox_offset_m": r.mesh_bbox_offset_m,
                }
            )
            for r in recs
        ],
    }
    cat = load_catalogue(cat_payload)
    assert len(cat) == 4
    sofa_item = cat.get("abo:B0SOFA0001")
    assert sofa_item is not None
    raw_glb = read_glb_from_asset_ref(sofa_item.asset_ref)
    assert raw_glb == glb_map["3dmodels/original/1/B0SOFA0001.glb"]


def test_hybrid_sql_builder_and_llm_tool_dispatcher() -> None:
    flt = SearchFilter(
        query="mid-century modern velvet sofa",
        room_type="living",
        categories=("sofa", "sectional"),
        layers=("floor",),
        styles=("mid_century_modern",),
        max_width_m=2.5,
        max_depth_m=1.1,
        max_height_m=1.0,
        limit=8,
    )
    emb = DeterministicHashEmbedder().encode([flt.query or ""])[0]
    sql_hybrid, params_h = build_hybrid_search_sql(flt, query_embedding=emb)
    assert "embedding <=> %(qvec)s::vector" in sql_hybrid
    assert "websearch_to_tsquery('simple', %(qtext)s)" in sql_hybrid
    assert "f.width_m <= %(max_width_m)s" in sql_hybrid
    assert params_h["max_width_m"] == 2.5
    assert params_h["room_type"] == "living"
    assert len(params_h["qvec"]) == 384

    # Text-only fallback
    sql_fts, params_f = build_hybrid_search_sql(flt, query_embedding=None)
    assert "word_similarity" in sql_fts
    assert "qvec" not in params_f

    # Structured-only (no query text)
    sql_struct, _ = build_hybrid_search_sql(SearchFilter(room_type="bedroom", categories=("bed",)))
    assert "ORDER BY f.category ASC" in sql_struct

    # Tool schemas & dispatcher (3 furniture tools + 3 surface material tools)
    assert len(OPENAI_TOOLS) == 6 and len(ANTHROPIC_TOOLS) == 6

    class _MockDB:
        def __init__(self) -> None:
            self.last_filter: SearchFilter | None = None

        def search(self, f: SearchFilter) -> List[Dict[str, Any]]:
            self.last_filter = f
            return [{"catalogue_id": "abo:B0SOFA0001", "name": "Test Sofa", "category": "sofa"}]

        def get_items(self, ids: List[str]) -> List[Dict[str, Any]]:
            return [{"catalogue_id": cid} for cid in ids]

        def list_facets(self, room_type: str | None = None, top_n: int = 25) -> Dict[str, Any]:
            return {"total_items": 42, "room_type": room_type, "categories": {"sofa": 10}}

        def search_materials(self, **kwargs: Any) -> List[Dict[str, Any]]:
            return [{"material_id": "acg:Tiles074", "name": "Tiles 074", "category": "tile"}]

        def get_materials(self, ids: List[str]) -> List[Dict[str, Any]]:
            return [{"material_id": mid} for mid in ids]

        def list_material_facets(self, **kwargs: Any) -> Dict[str, Any]:
            return {"total_materials": 100, "categories": {"tile": 30}}

    mock_db = _MockDB()
    dispatcher = FurnitureToolDispatcher(mock_db)  # type: ignore[arg-type]
    r1 = dispatcher.dispatch(
        "search_furniture",
        json.dumps({"query": "modern sofa", "room_type": "living", "max_width_m": 2.4, "limit": 5}),
    )
    assert r1["count"] == 1
    assert mock_db.last_filter is not None and mock_db.last_filter.max_width_m == 2.4

    r2 = dispatcher.dispatch("get_furniture_items", {"catalogue_ids": ["abo:B0SOFA0001"]})
    assert r2["count"] == 1

    r3 = dispatcher.dispatch("list_catalogue_facets", {"room_type": "living"})
    assert r3["total_items"] == 42

    r4 = dispatcher.dispatch("search_surface_materials", {"surface_type": "wall", "query": "white tile"})
    assert r4["count"] == 1
    r5 = dispatcher.dispatch("get_surface_materials", {"material_ids": ["acg:Tiles074"]})
    assert r5["count"] == 1
    r6 = dispatcher.dispatch("list_material_facets", {"surface_type": "wall"})
    assert r6["total_materials"] == 100


def test_validator_room_type_front_clearance_and_assembler_db_dispatch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify new `unexpected_room_type` & `front_clearance_blocked` warnings plus `--catalogue-db` wiring."""
    plan = {
        "plan_id": "db_dispatch_test",
        "site": {"units": "m", "ext_wall_m": 0.20, "int_wall_m": 0.10},
        "boundary": {"id": "b", "type": "boundary", "coords": [[0, 0], [5, 0], [5, 4], [0, 4]]},
        "rooms": [{"id": "bathroom_0", "type": "bathroom", "coords": [[0, 0], [5, 0], [5, 4], [0, 4]]}],
        "openings": [],
        "edges": [],
    }
    ext = extract_floorplan_rooms(plan, config=ExtractionConfig(output_root=tmp_path))
    room_payload = json.loads(ext.room_files["bathroom_0"].read_text(encoding="utf-8"))

    cat = load_catalogue(
        {
            "schema_version": "1.0",
            "source_dataset": "abo",
            "units": "m",
            "items": [
                {
                    "catalogue_id": "abo:BED1",
                    "name": "Queen Bed",
                    "category": "bed",
                    "width_m": 1.6,
                    "depth_m": 2.0,
                    "height_m": 0.55,
                    "allowed_rooms": ["bedroom"],
                    "allowed_layers": ["floor"],
                    "front_clearance_m": 0.60,
                },
                {
                    "catalogue_id": "abo:WARD1",
                    "name": "Wardrobe",
                    "category": "wardrobe",
                    "width_m": 1.2,
                    "depth_m": 0.6,
                    "height_m": 2.1,
                    "allowed_rooms": ["bedroom", "bathroom"],
                    "allowed_layers": ["floor"],
                    "front_clearance_m": 0.65,
                },
                {
                    "catalogue_id": "abo:CHAIR1",
                    "name": "Chair",
                    "category": "chair",
                    "width_m": 0.5,
                    "depth_m": 0.5,
                    "height_m": 0.85,
                    "allowed_rooms": ["living", "bathroom"],
                    "allowed_layers": ["floor"],
                },
            ],
        }
    )

    furn = {
        "room_id": "bathroom_0",
        "placements": [
            # Bed in bathroom -> unexpected_room_type warning
            {"instance_id": "bad_bed", "catalogue_id": "abo:BED1", "center": [1.0, 2.0], "rotation_deg": 0},
            # Wardrobe facing North (+Y) at (3.2, 0.5) with chair placed directly in front of its doors at (3.2, 1.15)
            {"instance_id": "ward_1", "catalogue_id": "abo:WARD1", "center": [3.2, 0.5], "rotation_deg": 0},
            {"instance_id": "chair_block", "catalogue_id": "abo:CHAIR1", "center": [3.2, 1.15], "rotation_deg": 180},
        ],
    }
    vres = validate_room_placements(room_payload, furn, cat)
    codes = {i.code for i in vres.issues}
    assert "unexpected_room_type" in codes
    assert "front_clearance_blocked" in codes
    assert vres.passed  # warnings only

    # Verify assemble_furnished_plan with catalogue_db only requests referenced catalogue_ids!
    (ext.plan_dir / "bathroom_0.furniture.json").write_text(json.dumps(furn), encoding="utf-8")
    captured: Dict[str, Any] = {}

    def _fake_load_db(dsn: str, catalogue_ids=None):
        captured["dsn"] = dsn
        captured["ids"] = list(catalogue_ids or [])
        return cat

    monkeypatch.setattr("room_rep.assembler.load_catalogue_from_db", _fake_load_db)
    ares = assemble_furnished_plan(
        ext.plan_dir,
        catalogue_db="postgresql://resplan:resplan@localhost:5432/resplan_furniture",
        config=AssemblyConfig(strict=True),
    )
    assert ares.passed
    assert captured["dsn"].startswith("postgresql://")
    assert set(captured["ids"]) == {"abo:BED1", "abo:WARD1", "abo:CHAIR1"}


def test_sh3d_selective_filtering_obj_to_glb_and_wall_z_overlap(tmp_path: Path) -> None:
    """Verify Sweet Home 3D filtering (missing-only), OBJ->GLB metric/pivot baking, default_z_m, and Z-overlap."""
    import zipfile

    from furniture_db.sh3d_ingest import collect_sh3d_records, convert_sh3d_obj_to_glb

    # Build a synthetic .zip -> .sh3f archive with 3 items: upper kitchen cabinet, toilet, and sofa (skipped!)
    unit_cube_obj = (
        "v 0 0 0\nv 10 0 0\nv 10 20 0\nv 0 20 0\n"
        "v 0 0 5\nv 10 0 5\nv 10 20 5\nv 0 20 5\n"
        "f 1 2 3 4\nf 5 6 7 8\nf 1 2 6 5\nf 3 4 8 7\nf 1 4 8 5\nf 2 3 7 6\n"
    ).encode("ascii")

    props = "\n".join(
        [
            "id#1=Test#upperCab",
            "name#1=Upper cabinet",
            "tags#1=Cupboard",
            "category#1=Kitchen",
            "model#1=/test/upper/upper.obj",
            "width#1=80",
            "depth#1=35",
            "height#1=70",
            "elevation#1=145",
            "doorOrWindow#1=false",
            "id#2=Test#toilet1",
            "name#2=Toilet unit",
            "tags#2=WC",
            "category#2=Bathroom",
            "model#2=/test/toilet/toilet.obj",
            "width#2=40",
            "depth#2=65",
            "height#2=78",
            "elevation#2=0",
            "doorOrWindow#2=false",
            "id#3=Test#sofaDup",
            "name#3=Sofa",
            "tags#3=Seat",
            "category#3=Living room",
            "model#3=/test/sofa/sofa.obj",
            "width#3=200",
            "depth#3=90",
            "height#3=85",
            "doorOrWindow#3=false",
        ]
    ).encode("iso-8859-1")

    sh3f_buf = io.BytesIO()
    with zipfile.ZipFile(sh3f_buf, "w") as inner:
        inner.writestr("PluginFurnitureCatalog.properties", props)
        inner.writestr("test/upper/upper.obj", unit_cube_obj)
        inner.writestr("test/toilet/toilet.obj", unit_cube_obj)
        inner.writestr("test/sofa/sofa.obj", unit_cube_obj)

    assets_dir = tmp_path / "sh3d"
    assets_dir.mkdir()
    with zipfile.ZipFile(assets_dir / "TestLib.zip", "w") as outer:
        outer.writestr("TestLib.sh3f", sh3f_buf.getvalue())

    recs, stats = collect_sh3d_records(assets_dir)
    assert stats.total_scanned == 3
    assert stats.selected_records == 2  # Sofa excluded as ABO-redundant!
    by_cat = {r.category: r for r in recs}
    assert set(by_cat.keys()) == {"kitchen_upper_cabinet", "toilet"}
    assert by_cat["kitchen_upper_cabinet"].default_z_m == 1.45
    assert by_cat["kitchen_upper_cabinet"].pivot_mode == "wall"
    assert by_cat["toilet"].pivot_mode == "floor"

    # Convert both to GLB and verify binary GLB header + ABO-aligned pivots!
    with zipfile.ZipFile(io.BytesIO(sh3f_buf.getvalue()), "r") as inner:
        upper_glb = tmp_path / "upper.glb"
        convert_sh3d_obj_to_glb(inner, by_cat["kitchen_upper_cabinet"], upper_glb)
        pm_u, off_u = parse_glb_header_from_stream(io.BytesIO(upper_glb.read_bytes()))
        assert pm_u == "wall"
        assert off_u is not None and off_u[2] == pytest.approx(0.175, abs=0.01)

        toilet_glb = tmp_path / "toilet.glb"
        convert_sh3d_obj_to_glb(inner, by_cat["toilet"], toilet_glb)
        pm_t, off_t = parse_glb_header_from_stream(io.BytesIO(toilet_glb.read_bytes()))
        assert pm_t == "floor"
        assert off_t is not None and off_t[1] == pytest.approx(0.39, abs=0.01)

    # Verify default_z_m resolution + Z-aware wall_mounted_overlap in room_rep
    plan = {
        "plan_id": "kitchen_z_test",
        "site": {"units": "m", "ext_wall_m": 0.20, "int_wall_m": 0.10},
        "boundary": {"id": "b", "type": "boundary", "coords": [[0, 0], [4, 0], [4, 3], [0, 3]]},
        "rooms": [{"id": "kitchen_0", "type": "kitchen", "coords": [[0, 0], [4, 0], [4, 3], [0, 3]]}],
        "openings": [],
        "edges": [],
    }
    ext = extract_floorplan_rooms(plan, config=ExtractionConfig(output_root=tmp_path))
    room_payload = json.loads(ext.room_files["kitchen_0"].read_text(encoding="utf-8"))
    cat = load_catalogue(
        {
            "schema_version": "1.0",
            "source_dataset": "sweethome3d",
            "units": "m",
            "items": [
                {
                    "catalogue_id": "sh3d:upper_a",
                    "name": "Upper Cabinet",
                    "category": "kitchen_upper_cabinet",
                    "width_m": 0.80,
                    "depth_m": 0.35,
                    "height_m": 0.70,
                    "default_z_m": 1.45,
                    "allowed_rooms": ["kitchen"],
                    "allowed_layers": ["wall_mounted"],
                },
                {
                    "catalogue_id": "sh3d:rad_low",
                    "name": "Low Radiator",
                    "category": "radiator",
                    "width_m": 0.80,
                    "depth_m": 0.15,
                    "height_m": 0.60,
                    "default_z_m": 0.15,
                    "allowed_rooms": ["kitchen"],
                    "allowed_layers": ["wall_mounted"],
                },
            ],
        }
    )

    # Non-overlapping in Z (rad 0.15..0.75 vs upper 1.45..2.15) -> NO wall_mounted_overlap error!
    furn_ok = {
        "room_id": "kitchen_0",
        "placements": [
            {"instance_id": "u1", "catalogue_id": "sh3d:upper_a", "placement_layer": "wall_mounted", "wall_anchor": {"wall_id": "W0", "offset_m": 1.5}},
            {"instance_id": "r1", "catalogue_id": "sh3d:rad_low", "placement_layer": "wall_mounted", "wall_anchor": {"wall_id": "W0", "offset_m": 1.5}},
        ],
    }
    vres_ok = validate_room_placements(room_payload, furn_ok, cat)
    assert vres_ok.passed
    u1_res = next(p for p in vres_ok.resolved_placements if p.instance_id == "u1")
    r1_res = next(p for p in vres_ok.resolved_placements if p.instance_id == "r1")
    assert u1_res.z_m == pytest.approx(1.45)
    assert r1_res.z_m == pytest.approx(0.15)

    # Overlapping in BOTH XY and Z (two upper cabinets colliding at 1.45..2.15) -> wall_mounted_overlap error!
    furn_bad = {
        "room_id": "kitchen_0",
        "placements": [
            {"instance_id": "u1", "catalogue_id": "sh3d:upper_a", "placement_layer": "wall_mounted", "wall_anchor": {"wall_id": "W0", "offset_m": 1.5}},
            {"instance_id": "u2", "catalogue_id": "sh3d:upper_a", "placement_layer": "wall_mounted", "wall_anchor": {"wall_id": "W0", "offset_m": 1.7}},
        ],
    }
    vres_bad = validate_room_placements(room_payload, furn_bad, cat)
    assert not vres_bad.passed
    assert any(i.code == "wall_mounted_overlap" for i in vres_bad.issues)


def test_bugfix_regressions_classification_synonyms_floor_wall_overlap_and_cwd() -> None:
    """Regression tests for framed-art misclassification, query synonyms, floor-vs-wall Z-overlap, and CWD asset paths."""
    from furniture_db.query import build_filter_where

    # 1. Framed paintings of chairs and wall mirrors under BED must NOT classify as chair/bed
    assert (
        classify_abo_category(
            "HOME",
            "Amazon Brand – Rivet Vintage Blue Yellow and Green Chairs in Black Wood Frame",
            [],
            0.50,
            0.037,
            0.50,
            pivot_mode="wall",
        )
        == "wall_art"
    )
    assert (
        classify_abo_category(
            "BED",
            "Amazon Brand – Stone & Beam Bateman Casual Mirror Wood Frame, 41\"H, Brown",
            [],
            1.05,
            0.046,
            0.94,
            pivot_mode="wall",
        )
        == "mirror"
    )
    assert (
        classify_abo_category(
            "HOME",
            "UMI.by Amazon - Cadre Photo Imitation Bambou de 4 po x 6 po",
            [],
            0.165,
            0.025,
            0.216,
            pivot_mode="wall",
        )
        == "wall_art"
    )

    # 2. Query synonym normalization (US "gray" -> "grey", "dining" -> living/kitchen, "couch" -> "sofa")
    where_sql, params = build_filter_where(
        SearchFilter(
            room_type="dining",
            categories=("couch", "refrigerator"),
            colors=("gray", "stainless"),
            materials=("solid wood", "stainless steel"),
            limit=500,
            max_limit=1000,
        )
    )
    assert params["room_types"] == ["living", "kitchen"]
    assert params["categories"] == ["sofa", "fridge"]
    assert params["colors"] == ["grey", "silver"]
    assert params["materials"] == ["wood", "metal"]
    assert "room_types" in where_sql

    # 3. Floor vs wall_mounted 3D Z-overlap: base counter under upper cabinet passes; floor item overlapping low radiator fails
    room_payload = {
        "room_id": "kitchen_0",
        "room_type": "kitchen",
        "furnishable": True,
        "world_origin": [0.0, 0.0],
        "ceiling_height_m": 2.8,
        "boundary_polygon": [[0.0, 0.0], [4.0, 0.0], [4.0, 3.0], [0.0, 3.0]],
        "walls": [
            {"id": "W0", "start": [0.0, 0.0], "end": [4.0, 0.0], "length_m": 4.0, "inward_normal": [0.0, 1.0], "kind": "exterior_wall"}
        ],
        "doors": [],
        "windows": [],
        "spatial_helpers": {"keep_clear_zones": [], "circulation_corridors": []},
    }
    cat = load_catalogue(
        {
            "schema_version": "1.0",
            "source_dataset": "test",
            "units": "m",
            "items": [
                {"catalogue_id": "base_c", "name": "Base Counter", "category": "kitchen_counter", "width_m": 0.8, "depth_m": 0.6, "height_m": 0.88, "allowed_rooms": ["kitchen"], "allowed_layers": ["floor"]},
                {"catalogue_id": "upper_c", "name": "Upper Cab", "category": "kitchen_upper_cabinet", "width_m": 0.8, "depth_m": 0.35, "height_m": 0.70, "default_z_m": 1.45, "allowed_rooms": ["kitchen"], "allowed_layers": ["wall_mounted"]},
                {"catalogue_id": "low_rad", "name": "Radiator", "category": "radiator", "width_m": 0.8, "depth_m": 0.15, "height_m": 0.60, "default_z_m": 0.15, "allowed_rooms": ["kitchen"], "allowed_layers": ["wall_mounted"]},
            ],
        }
    )
    vres_stack = validate_room_placements(
        room_payload,
        {
            "room_id": "kitchen_0",
            "placements": [
                {"instance_id": "b1", "catalogue_id": "base_c", "wall_anchor": {"wall_id": "W0", "offset_m": 1.5}},
                {"instance_id": "u1", "catalogue_id": "upper_c", "placement_layer": "wall_mounted", "wall_anchor": {"wall_id": "W0", "offset_m": 1.5}},
            ],
        },
        cat,
    )
    assert vres_stack.passed

    vres_collide = validate_room_placements(
        room_payload,
        {
            "room_id": "kitchen_0",
            "placements": [
                {"instance_id": "b1", "catalogue_id": "base_c", "wall_anchor": {"wall_id": "W0", "offset_m": 1.5}},
                {"instance_id": "r1", "catalogue_id": "low_rad", "placement_layer": "wall_mounted", "wall_anchor": {"wall_id": "W0", "offset_m": 1.5}},
            ],
        },
        cat,
    )
    assert not vres_collide.passed
    assert any(i.code == "floor_wall_overlap" for i in vres_collide.issues)


