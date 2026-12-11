"""Unit and integration tests for the standalone `cad_export` DXF converter."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import ezdxf
import numpy as np
import pytest
from shapely.geometry import Point, Polygon

from cad_export import (
    DxfExportConfig,
    build_dxf_document,
    convert_directory_to_dxf,
    convert_json_to_dxf,
    load_floorplan_json,
)
from cad_export.geometry import synthesize_cad_geometry

CODE_DIR = Path(__file__).resolve().parents[1]
SAMPLE_V3_JSON = CODE_DIR / "outputs" / "inference_v3" / "03_modern_3br_stepped.json"


def _make_synthetic_plan_dict() -> dict:
    """Create a realistic 10m x 8m synthetic floorplan with open kitchen, bedroom, stair, and balcony."""
    return {
        "plan_id": "synthetic_cad_test",
        "boundary": {
            "id": "boundary",
            "type": "boundary",
            "is_fixed": True,
            "coords": [[0.0, 0.0], [10.0, 0.0], [10.0, 8.0], [0.0, 8.0]],
        },
        "rooms": [
            {
                "id": "living_0",
                "type": "living",
                "coords": [[0.0, 0.0], [6.0, 0.0], [6.0, 5.0], [0.0, 5.0]],
            },
            {
                "id": "kitchen_0",
                "type": "kitchen",
                "coords": [[6.0, 0.0], [10.0, 0.0], [10.0, 5.0], [6.0, 5.0]],
            },
            {
                "id": "bedroom_0",
                "type": "bedroom",
                "coords": [[0.0, 5.0], [6.0, 5.0], [6.0, 8.0], [0.0, 8.0]],
            },
            {
                "id": "stair_0",
                "type": "stair",
                "coords": [[6.0, 5.0], [10.0, 5.0], [10.0, 8.0], [6.0, 8.0]],
            },
            {
                "id": "balcony_0",
                "type": "balcony",
                "coords": [[0.0, -1.5], [5.0, -1.5], [5.0, 0.0], [0.0, 0.0]],
            },
        ],
        "openings": [
            {
                "id": "front_door_0",
                "type": "front_door",
                "connected_rooms": ["living_0"],
                "coords": [[-0.1, 1.5], [0.1, 1.5], [0.1, 2.5], [-0.1, 2.5]],
            },
            {
                "id": "door_0",
                "type": "door",
                "connected_rooms": ["living_0", "bedroom_0"],
                "coords": [[2.0, 4.9], [2.9, 4.9], [2.9, 5.1], [2.0, 5.1]],
            },
            {
                "id": "window_0",
                "type": "window",
                "connected_rooms": ["bedroom_0"],
                "coords": [[2.0, 7.9], [3.6, 7.9], [3.6, 8.1], [2.0, 8.1]],
            },
        ],
        "edges": [
            {"source": "living_0", "target": "kitchen_0", "type": "adjacency"},
            {"source": "living_0", "target": "bedroom_0", "type": "via_door"},
            {"source": "kitchen_0", "target": "stair_0", "type": "via_door"},
        ],
    }


def test_cad_export_is_strictly_decoupled_from_torch_and_condiffplan() -> None:
    """Importing cad_export in a fresh interpreter must not import torch or condiffplan."""
    code = (
        "import sys; import cad_export; "
        "assert 'torch' not in sys.modules, 'torch was imported!'; "
        "assert 'condiffplan' not in sys.modules, 'condiffplan was imported!'"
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


def test_open_plan_adjacency_and_opening_wall_cuts() -> None:
    """Open-plan adjacency emits dashed divider without partition wall; doors cut walls cleanly."""
    plan = load_floorplan_json(_make_synthetic_plan_dict())
    cad = synthesize_cad_geometry(plan, units="m", ext_wall_m=0.20, int_wall_m=0.10)

    # Living <-> kitchen is open-plan (x=6.0, y in [0..5]): divider present, no solid int wall at (6.0, 2.5)
    assert len(cad.open_plan_dividers) >= 1
    open_pt = Point(6.0, 2.5)
    for wp in cad.int_wall_polys:
        assert not wp.contains(open_pt), "Open-plan adjacency edge should not have a solid partition wall"

    # Living <-> bedroom has a via_door at (2.45, 5.0): wall solid must be cut open at door center
    door_pt = Point(2.45, 5.0)
    for wp in cad.int_wall_polys:
        assert not wp.contains(door_pt), "Interior door must cut a clean gap through partition wall"

    # Partition wall still exists away from the door on y=5.0 (e.g. at x=1.0, y=5.0)
    wall_pt = Point(1.0, 5.0)
    assert any(wp.contains(wall_pt) for wp in cad.int_wall_polys)

    # Front door at (0.0, 2.0) must cut through exterior wall AND swing inward (+X into living_0)
    fd_pt = Point(0.0, 2.0)
    for wp in cad.ext_wall_polys:
        assert not wp.contains(fd_pt), "Front door must cut a clean gap through exterior wall"
    fd_frame = next(o for o in cad.openings if o.type == "front_door")
    assert fd_frame.normal[0] > 0.5, f"Front door should swing inward (+X), got {fd_frame.normal}"

    # Interior bedroom door should swing into bedroom_0 (+Y) rather than living_0 (-Y)
    bed_door = next(o for o in cad.openings if o.id == "door_0")
    assert bed_door.normal[1] > 0.5, f"Bedroom door should swing into bedroom (+Y), got {bed_door.normal}"

    # Stair room generates treads
    assert len(cad.stairs) == 1
    assert len(cad.stairs[0].treads) >= 5


def test_dxf_layers_entities_audit_and_units(tmp_path: Path) -> None:
    """Verify valid DXF structure, zero audit errors, AIA layers, and unit scaling (m vs mm vs ft)."""
    in_json = tmp_path / "synthetic.json"
    in_json.write_text(json.dumps(_make_synthetic_plan_dict(), indent=2), encoding="utf-8")

    # 1. Meters export
    dxf_m = tmp_path / "plan_m.dxf"
    convert_json_to_dxf(in_json, dxf_m, config=DxfExportConfig(units="m"))
    assert dxf_m.exists()

    doc_m = ezdxf.readfile(str(dxf_m))
    auditor = doc_m.audit()
    assert len(auditor.errors) == 0, f"DXF audit errors: {auditor.errors}"
    assert doc_m.header["$INSUNITS"] == 6
    assert doc_m.header["$MEASUREMENT"] == 1

    msp = doc_m.modelspace()
    layers_present = {e.dxf.layer for e in msp}
    for req_layer in (
        "A-WALL-EXT",
        "A-WALL-INT",
        "A-WALL-PATT",
        "A-DOOR",
        "A-DOOR-SWING",
        "A-GLAZ",
        "A-BALC",
        "A-STAIR",
        "A-AREA-BDRY",
        "A-AREA-OPEN",
        "A-AREA-IDEN",
        "A-DIMS",
        "A-ANNO-TITL",
    ):
        assert req_layer in layers_present, f"Missing expected CAD layer {req_layer}"

    swing_arcs = [e for e in msp.query("ARC") if e.dxf.layer == "A-DOOR-SWING"]
    assert len(swing_arcs) == 2  # front_door + bedroom door
    dims = list(msp.query("DIMENSION"))
    assert len(dims) >= 2

    # 2. Millimeters export (1000x coordinate scaling, $INSUNITS = 4)
    dxf_mm = tmp_path / "plan_mm.dxf"
    convert_json_to_dxf(in_json, dxf_mm, config=DxfExportConfig(units="mm"))
    doc_mm = ezdxf.readfile(str(dxf_mm))
    assert doc_mm.header["$INSUNITS"] == 4
    assert len(doc_mm.audit().errors) == 0

    m_ext_xs = [
        pt[0]
        for pl in doc_m.modelspace().query('LWPOLYLINE[layer=="A-AREA-BDRY"]')
        for pt in pl.get_points("xy")
    ]
    mm_ext_xs = [
        pt[0]
        for pl in doc_mm.modelspace().query('LWPOLYLINE[layer=="A-AREA-BDRY"]')
        for pt in pl.get_points("xy")
    ]
    assert max(mm_ext_xs) == pytest.approx(max(m_ext_xs) * 1000.0, rel=1e-4)

    # 3. Imperial feet export ($INSUNITS = 2, $MEASUREMENT = 0)
    dxf_ft = tmp_path / "plan_ft.dxf"
    convert_json_to_dxf(in_json, dxf_ft, config=DxfExportConfig(units="ft"))
    doc_ft = ezdxf.readfile(str(dxf_ft))
    assert doc_ft.header["$INSUNITS"] == 2
    assert doc_ft.header["$MEASUREMENT"] == 0


def test_batch_directory_skips_summary_and_supports_geojson(tmp_path: Path) -> None:
    """Batch mode skips summary.json and converts both JSON and GeoJSON floorplans."""
    in_dir = tmp_path / "in"
    out_dir = tmp_path / "out"
    in_dir.mkdir()

    # Non-plan summary file (list payload like infer.py writes)
    (in_dir / "summary.json").write_text(json.dumps([{"plan_id": "a"}]), encoding="utf-8")
    # Standard JSON plan
    (in_dir / "plan_a.json").write_text(json.dumps(_make_synthetic_plan_dict()), encoding="utf-8")
    # GeoJSON FeatureCollection plan
    gj = {
        "type": "FeatureCollection",
        "properties": {"plan_id": "geo_plan", "edges": []},
        "features": [
            {
                "type": "Feature",
                "properties": {"id": "boundary", "type": "boundary"},
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [[[0, 0], [8, 0], [8, 6], [0, 6], [0, 0]]],
                },
            },
            {
                "type": "Feature",
                "properties": {"id": "living_0", "type": "living"},
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [[[0, 0], [8, 0], [8, 6], [0, 6], [0, 0]]],
                },
            },
        ],
    }
    (in_dir / "plan_b.geojson").write_text(json.dumps(gj), encoding="utf-8")

    written = convert_directory_to_dxf(in_dir, out_dir)
    stems = sorted(p.stem for p in written)
    assert stems == ["plan_a", "plan_b"]
    for p in written:
        assert len(ezdxf.readfile(str(p)).audit().errors) == 0


@pytest.mark.skipif(not SAMPLE_V3_JSON.exists(), reason="Sample inference_v3 JSON not present")
def test_real_generated_plan_converts_cleanly_to_dxf(tmp_path: Path) -> None:
    """End-to-end check on real generated 03_modern_3br_stepped.json."""
    out_dxf = tmp_path / "03_modern_3br_stepped.dxf"
    convert_json_to_dxf(SAMPLE_V3_JSON, out_dxf, config=DxfExportConfig(units="m"))
    doc = ezdxf.readfile(str(out_dxf))
    assert len(doc.audit().errors) == 0
    assert len(list(doc.modelspace().query("LWPOLYLINE"))) >= 15
    assert len(list(doc.modelspace().query("ARC"))) >= 5
