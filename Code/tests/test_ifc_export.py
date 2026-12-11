"""Unit, strict EXPRESS schema validation, and 3D BIM geometry tests for `ifc_export`."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import ifcopenshell
import ifcopenshell.geom
import ifcopenshell.util.element as ifc_elem
import ifcopenshell.validate
import pytest

from ifc_export import (
    IfcExportConfig,
    build_ifc_model,
    convert_directory_to_ifc,
    convert_json_to_ifc,
    load_floorplan_json,
)
from ifc_export.geometry import synthesize_bim_plan

CODE_DIR = Path(__file__).resolve().parents[1]
SAMPLE_V3_JSON = CODE_DIR / "outputs" / "inference_v3" / "03_modern_3br_stepped.json"


def _validate_ifc4_strict_zero_errors(model: ifcopenshell.file) -> None:
    logger = ifcopenshell.validate.json_logger()
    ifcopenshell.validate.validate(model, logger, express_rules=True)
    assert len(logger.statements) == 0, f"IFC4 strict EXPRESS validation errors: {logger.statements}"


def _make_synthetic_plan_dict() -> dict:
    return {
        "plan_id": "synthetic_bim_test",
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


def test_ifc_export_is_strictly_decoupled_from_torch_condiffplan_and_ezdxf() -> None:
    """Importing ifc_export in a clean interpreter must not load torch, condiffplan, or ezdxf."""
    code = (
        "import sys; import ifc_export; "
        "assert 'torch' not in sys.modules, 'torch imported!'; "
        "assert 'condiffplan' not in sys.modules, 'condiffplan imported!'; "
        "assert 'ezdxf' not in sys.modules, 'ezdxf imported!'"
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


def test_zero_wall_wall_3d_overlap_at_corners_and_tjunctions() -> None:
    """Synthesized exterior and interior walls must butt cleanly with ~0.000 m² overlap."""
    plan = load_floorplan_json(_make_synthetic_plan_dict())
    bim = synthesize_bim_plan(plan)

    boxes = [w.footprint_polygon() for w in bim.walls]
    total_overlap = 0.0
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            total_overlap += boxes[i].intersection(boxes[j]).area

    assert total_overlap < 1e-4, f"Expected ~0 wall overlap, got {total_overlap:.5f} m²"
    assert len(bim.wall_connections) >= 4


def test_ifc4_full_lod300_bim_fidelity_and_strict_express_validation(tmp_path: Path) -> None:
    """Verify full native BIM semantics, material sets, types, LOD 300 geometry, and 0 EXPRESS errors."""
    plan = load_floorplan_json(_make_synthetic_plan_dict())
    cfg = IfcExportConfig(units="m", include_ceiling=True, storey_name="Level 1", elevation_m=3.0)
    model = build_ifc_model(plan, config=cfg)

    out_ifc = tmp_path / "synthetic.ifc"
    model.write(str(out_ifc))
    reloaded = ifcopenshell.open(str(out_ifc))
    _validate_ifc4_strict_zero_errors(reloaded)

    # OwnerHistory & header
    assert len(reloaded.by_type("IfcOwnerHistory")) >= 1
    assert "IFC4ReferenceView" in reloaded.header.file_description.description[0]

    # Spatial hierarchy
    storeys = reloaded.by_type("IfcBuildingStorey")
    assert len(storeys) == 1
    assert storeys[0].Name == "Level 1"
    assert storeys[0].Elevation == pytest.approx(3.0)

    # All 7 BIM Element Types present and linked via IfcRelDefinesByType
    for type_cls in (
        "IfcWallType",
        "IfcSlabType",
        "IfcCoveringType",
        "IfcDoorType",
        "IfcWindowType",
        "IfcRailingType",
        "IfcStairType",
    ):
        assert len(reloaded.by_type(type_cls)) >= 1, f"Missing {type_cls}"
    assert len(reloaded.by_type("IfcRelDefinesByType")) >= 7

    # Multi-layer material assemblies + Usage on walls & slabs
    layer_sets = reloaded.by_type("IfcMaterialLayerSet")
    layer_usages = reloaded.by_type("IfcMaterialLayerSetUsage")
    assert len(layer_sets) == 5
    assert len(layer_usages) >= len(reloaded.by_type("IfcWall")) + len(reloaded.by_type("IfcSlab"))

    # Verify exterior wall layer thicknesses sum to 0.20 m
    ext_wall = next(
        w for w in reloaded.by_type("IfcWall")
        if ifc_elem.get_psets(w).get("Pset_WallCommon", {}).get("IsExternal")
    )
    ext_mat = ifc_elem.get_material(ext_wall)
    assert ext_mat.is_a("IfcMaterialLayerSetUsage")
    assert sum(l.LayerThickness for l in ext_mat.ForLayerSet.MaterialLayers) == pytest.approx(0.20, rel=1e-4)

    # Multi-constituent material sets on doors (Frame/Panel/Hardware) & windows (Frame/Glazing/Sill)
    csets = reloaded.by_type("IfcMaterialConstituentSet")
    assert len(csets) == 3

    win = reloaded.by_type("IfcWindow")[0]
    assert win.PartitioningType == "DOUBLE_PANEL_VERTICAL"  # width 1.6m >= 1.4m
    win_mat = ifc_elem.get_material(win)
    assert win_mat.is_a("IfcMaterialConstituentSet")
    win_const_names = {c.Name for c in win_mat.MaterialConstituents}
    assert {"Frame", "Glazing", "Sill"}.issubset(win_const_names)

    # Doors: OperationType, constituent set, 3D LOD 300 Body + 2D Plan swing arc
    doors = reloaded.by_type("IfcDoor")
    assert len(doors) == 2
    for d in doors:
        assert d.OperationType in ("SINGLE_SWING_LEFT", "SINGLE_SWING_RIGHT")
        d_mat = ifc_elem.get_material(d)
        assert d_mat.is_a("IfcMaterialConstituentSet")
        assert {"Frame", "Panel", "Hardware"}.issubset({c.Name for c in d_mat.MaterialConstituents})
        rep_ids = {r.RepresentationIdentifier for r in d.Representation.Representations}
        assert {"Body", "Annotation"}.issubset(rep_ids)

    # Rendering styles (including translucent glazing)
    render_styles = reloaded.by_type("IfcSurfaceStyleRendering")
    assert len(render_styles) >= 15
    assert any((s.Transparency or 0.0) > 0.5 for s in render_styles)

    # Slabs + Qto_SlabBaseQuantities
    slabs = reloaded.by_type("IfcSlab")
    assert len(slabs) == 3
    for sl in slabs:
        sqto = ifc_elem.get_psets(sl, qtos_only=True).get("Qto_SlabBaseQuantities", {})
        assert sqto.get("GrossArea", 0.0) > 0.0

    # Per-room floor finish coverings
    coverings = reloaded.by_type("IfcCovering")
    assert len(coverings) == 5

    # Wall connections, space boundaries, functional zones, railings (3 balcony + 1 stair handrail), stairs
    assert len(reloaded.by_type("IfcRelConnectsPathElements")) >= 4
    assert len(reloaded.by_type("IfcRelSpaceBoundary")) >= 10
    assert len(reloaded.by_type("IfcZone")) >= 3
    assert len(reloaded.by_type("IfcRailing")) == 4
    assert len(reloaded.by_type("IfcStair")) == 1
    assert len(reloaded.by_type("IfcStairFlight")) == 1

    # 100% OpenCASCADE 3D triangulation across all physical & spatial elements
    geom_settings = ifcopenshell.geom.settings()
    for cls in ("IfcWall", "IfcDoor", "IfcWindow", "IfcSlab", "IfcCovering", "IfcRailing", "IfcStairFlight", "IfcSpace"):
        for el in reloaded.by_type(cls):
            shape = ifcopenshell.geom.create_shape(geom_settings, el)
            assert len(shape.geometry.verts) > 0 and len(shape.geometry.faces) > 0


def test_ifc4_unit_conversions_and_batch_directory_mode(tmp_path: Path) -> None:
    """Verify mm/ft unit scaling, strict EXPRESS validation, and batch directory skipping summary.json."""
    in_dir = tmp_path / "in"
    out_dir = tmp_path / "out"
    in_dir.mkdir()

    (in_dir / "summary.json").write_text(json.dumps([{"plan_id": "x"}]), encoding="utf-8")
    (in_dir / "plan_a.json").write_text(json.dumps(_make_synthetic_plan_dict()), encoding="utf-8")
    gj = {
        "type": "FeatureCollection",
        "properties": {"plan_id": "geo_bim", "edges": []},
        "features": [
            {
                "type": "Feature",
                "properties": {"id": "boundary", "type": "boundary"},
                "geometry": {"type": "Polygon", "coordinates": [[[0, 0], [8, 0], [8, 6], [0, 6], [0, 0]]]},
            },
            {
                "type": "Feature",
                "properties": {"id": "living_0", "type": "living"},
                "geometry": {"type": "Polygon", "coordinates": [[[0, 0], [8, 0], [8, 6], [0, 6], [0, 0]]]},
            },
        ],
    }
    (in_dir / "plan_b.geojson").write_text(json.dumps(gj), encoding="utf-8")

    written = convert_directory_to_ifc(in_dir, out_dir, config=IfcExportConfig(units="mm"))
    assert sorted(p.stem for p in written) == ["plan_a", "plan_b"]

    model_mm = ifcopenshell.open(str(out_dir / "plan_a.ifc"))
    _validate_ifc4_strict_zero_errors(model_mm)
    assert model_mm.by_type("IfcDoor")[0].OverallHeight == pytest.approx(2100.0, rel=1e-3)

    out_ft = tmp_path / "plan_ft.ifc"
    convert_json_to_ifc(in_dir / "plan_a.json", out_ft, config=IfcExportConfig(units="ft"))
    model_ft = ifcopenshell.open(str(out_ft))
    _validate_ifc4_strict_zero_errors(model_ft)
    assert model_ft.by_type("IfcDoor")[0].OverallHeight == pytest.approx(2.10 * 3.280839895, rel=1e-3)


@pytest.mark.skipif(not SAMPLE_V3_JSON.exists(), reason="Sample inference_v3 JSON not present")
def test_real_generated_plan_zero_overlap_and_strict_ifc4(tmp_path: Path) -> None:
    """End-to-end verification on real generated 03_modern_3br_stepped.json."""
    plan = load_floorplan_json(SAMPLE_V3_JSON)
    bim = synthesize_bim_plan(plan)
    boxes = [w.footprint_polygon() for w in bim.walls]
    overlap = sum(
        boxes[i].intersection(boxes[j]).area
        for i in range(len(boxes))
        for j in range(i + 1, len(boxes))
    )
    assert overlap < 1e-3, f"Real plan wall overlap too high: {overlap:.5f} m²"

    out_ifc = tmp_path / "03_modern_3br_stepped.ifc"
    convert_json_to_ifc(SAMPLE_V3_JSON, out_ifc, config=IfcExportConfig(units="m"))
    model = ifcopenshell.open(str(out_ifc))
    _validate_ifc4_strict_zero_errors(model)

    assert len(model.by_type("IfcWall")) >= 10
    assert len(model.by_type("IfcRelVoidsElement")) >= 14
    assert len(model.by_type("IfcRelFillsElement")) >= 14
    assert len(model.by_type("IfcCovering")) == 12
    assert len(model.by_type("IfcZone")) >= 4
    assert len(model.by_type("IfcRelSpaceBoundary")) >= 30
    assert len(model.by_type("IfcRelConnectsPathElements")) >= 15
