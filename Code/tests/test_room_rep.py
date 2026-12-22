"""Comprehensive unit and integration tests for `room_rep`."""

from __future__ import annotations

import copy
import json
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest
from shapely.geometry import LineString, Polygon

from room_rep import (
    AssemblyConfig,
    ExtractionConfig,
    assemble_furnished_plan,
    extract_floorplan_rooms,
    load_catalogue,
    load_floorplan,
    synthesize_floorplan_geometry,
    validate_furniture_schema,
    validate_room_placements,
)
from room_rep.cli import assemble_main, extract_main

CODE_DIR = Path(__file__).resolve().parents[1]
FIXTURE_CATALOGUE = Path(__file__).resolve().parent / "fixtures" / "sample_catalogue.json"
REAL_PLAN_STEPPED = CODE_DIR / "outputs" / "inferenc4" / "03_modern_3br_stepped.json"
REAL_PLAN_TAHER = CODE_DIR / "outputs" / "inferenc4" / "taher.json"


def _make_synthetic_plan(units: str = "m", scale: float = 1.0) -> dict:
    """Create a synthetic apartment with L-shaped living, open kitchen, wet wall, bedroom, ensuite bath, stair, balcony, and neighbor."""

    def _s(coords):
        return [[float(x) * scale, float(y) * scale] for x, y in coords]

    return {
        "plan_id": "synthetic_room_rep_test",
        "site": {
            "units": units,
            "ext_wall_m": 0.20,
            "int_wall_m": 0.10,
            "neighbor": {
                "sides": ["west"],
                "block_front_door": False,
                "block_balconies": True,
            },
        },
        "boundary": {
            "id": "boundary",
            "type": "boundary",
            "is_fixed": True,
            "coords": _s([[0, 0], [10, 0], [10, 8], [0, 8]]),
        },
        "rooms": [
            # L-shaped living room
            {
                "id": "living_0",
                "type": "living",
                "coords": _s([[0, 0], [6, 0], [6, 5], [4, 5], [4, 3], [0, 3]]),
            },
            # Open-plan kitchen east of living_0, sharing wet wall with bathroom_0
            {
                "id": "kitchen_0",
                "type": "kitchen",
                "coords": _s([[6, 0], [10, 0], [10, 5], [6, 5]]),
            },
            # Master bedroom north-west
            {
                "id": "bedroom_0",
                "type": "bedroom",
                "coords": _s([[0, 3], [4, 3], [4, 5], [6, 5], [6, 8], [0, 8]]),
            },
            # Ensuite bathroom north-east (only connects to bedroom_0) + wet_wall with kitchen_0
            {
                "id": "bathroom_0",
                "type": "bathroom",
                "coords": _s([[6, 5], [8, 5], [8, 8], [6, 8]]),
            },
            # Stair room (furnishable=False)
            {
                "id": "stair_0",
                "type": "stair",
                "coords": _s([[8, 5], [10, 5], [10, 8], [8, 8]]),
            },
            # Balcony south of kitchen_0 (connected by window_1!)
            {
                "id": "balcony_0",
                "type": "balcony",
                "coords": _s([[6, -2], [10, -2], [10, 0], [6, 0]]),
            },
        ],
        "openings": [
            {
                "id": "front_door_0",
                "type": "front_door",
                "connected_rooms": ["living_0"],
                "coords": _s([[1.0, -0.1], [2.0, -0.1], [2.0, 0.1], [1.0, 0.1]]),
            },
            {
                "id": "door_0",
                "type": "door",
                "connected_rooms": ["living_0", "bedroom_0"],
                "coords": _s([[4.2, 4.95], [5.1, 4.95], [5.1, 5.05], [4.2, 5.05]]),
            },
            {
                "id": "door_1",
                "type": "door",
                "connected_rooms": ["bedroom_0", "bathroom_0"],
                "coords": _s([[5.95, 6.0], [6.05, 6.0], [6.05, 6.8], [5.95, 6.8]]),
            },
            {
                "id": "door_2",
                "type": "door",
                "connected_rooms": ["kitchen_0", "balcony_0"],
                "coords": _s([[6.4, -0.1], [7.3, -0.1], [7.3, 0.1], [6.4, 0.1]]),
            },
            {
                "id": "window_0",
                "type": "window",
                "connected_rooms": ["bedroom_0"],
                "coords": _s([[1.5, 7.9], [3.1, 7.9], [3.1, 8.1], [1.5, 8.1]]),
            },
            {
                "id": "window_1",
                "type": "window",
                "connected_rooms": ["kitchen_0", "balcony_0"],
                "coords": _s([[8.0, -0.1], [9.4, -0.1], [9.4, 0.1], [8.0, 0.1]]),
            },
            # Window on west party wall (neighbor blocked!)
            {
                "id": "window_2",
                "type": "window",
                "connected_rooms": ["living_0"],
                "coords": _s([[-0.1, 1.0], [0.1, 1.0], [0.1, 2.0], [-0.1, 2.0]]),
            },
        ],
        "edges": [
            {"source": "living_0", "target": "kitchen_0", "type": "adjacency"},
            {"source": "living_0", "target": "bedroom_0", "type": "via_door"},
            {"source": "bedroom_0", "target": "bathroom_0", "type": "via_door"},
            {"source": "kitchen_0", "target": "bathroom_0", "type": "wet_wall"},
            {"source": "kitchen_0", "target": "balcony_0", "type": "via_door"},
            {"source": "kitchen_0", "target": "balcony_0", "type": "via_window"},
        ],
    }


def test_room_rep_strictly_decoupled_from_torch_and_condiffplan() -> None:
    """Importing `room_rep` in a fresh interpreter must never pull in PyTorch or `condiffplan`."""
    code = (
        "import sys; import room_rep; "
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


@pytest.mark.parametrize(
    ("units", "scale"),
    [("m", 1.0), ("cm", 100.0), ("mm", 1000.0), ("ft", 1.0 / 0.3048)],
)
def test_unit_normalization_matches_meters(units: str, scale: float) -> None:
    """cm/mm/ft floorplans normalize to the exact same SI meter room geometry as meter inputs."""
    ref = synthesize_floorplan_geometry(load_floorplan(_make_synthetic_plan("m", 1.0)))
    test = synthesize_floorplan_geometry(load_floorplan(_make_synthetic_plan(units, scale)))

    assert set(ref.room_payloads.keys()) == set(test.room_payloads.keys())
    for rid in ref.room_payloads:
        r_ref = ref.room_payloads[rid]
        r_tst = test.room_payloads[rid]
        assert abs(r_ref["area_sqm"] - r_tst["area_sqm"]) < 0.03
        assert abs(r_ref["bounding_box_m"]["width"] - r_tst["bounding_box_m"]["width"]) < 0.03
        assert abs(r_ref["bounding_box_m"]["height"] - r_tst["bounding_box_m"]["height"]) < 0.03


def test_clear_interior_inset_wall_kinds_doors_windows_and_roles() -> None:
    """Verify clear-interior inset, wall splitting/kinds, door connections, window views, and role inference."""
    extracted = synthesize_floorplan_geometry(load_floorplan(_make_synthetic_plan()))
    rooms = extracted.room_payloads

    # Every room present; stair is marked furnishable=False
    assert set(rooms.keys()) == {"living_0", "kitchen_0", "bedroom_0", "bathroom_0", "stair_0", "balcony_0"}
    assert rooms["stair_0"]["furnishable"] is False
    assert rooms["living_0"]["furnishable"] is True
    assert rooms["bathroom_0"]["role"] == "ensuite"
    assert rooms["bedroom_0"]["role"] == "master"

    # Kitchen_0 raw is [6..10] x [0..5] (4.0m x 5.0m):
    # - West wall (x=6.0) is open_passage to living_0 -> 0.0m inset!
    # - East wall (x=10.0) is exterior -> 0.10m inset (x=9.90)
    # - South wall (y=0.0) is exterior bordering balcony_0 -> 0.10m inset (y=0.10)
    # - North wall (y=5.0) is interior/wet -> 0.05m inset (y=4.95)
    # Clear width = 9.90 - 6.00 = 3.90m, clear height = 4.95 - 0.10 = 4.85m
    k = rooms["kitchen_0"]
    assert abs(k["bounding_box_m"]["width"] - 3.90) < 0.02
    assert abs(k["bounding_box_m"]["height"] - 4.85) < 0.02
    assert abs(k["world_origin"][0] - 6.00) < 0.02
    assert abs(k["world_origin"][1] - 0.10) < 0.02

    # Kitchen wall kinds must include open_passage (to living_0) and wet_wall (to bathroom_0)
    k_wall_kinds = {w["kind"] for w in k["walls"]}
    assert "open_passage" in k_wall_kinds
    assert "wet_wall" in k_wall_kinds
    assert "exterior_wall" in k_wall_kinds
    assert len(k["open_passages"]) == 1
    assert k["open_passages"][0]["connects_to"]["room_id"] == "living_0"

    # Kitchen window_1 looks at balcony_0 (via_window!)
    k_win = next(w for w in k["windows"] if w["id"] == "window_1")
    assert k_win["looks_at"]["kind"] == "room"
    assert k_win["looks_at"]["room_id"] == "balcony_0"
    assert k_win["looks_at"]["room_type"] == "balcony"

    # Living_0 west wall is tagged party_wall (site.neighbor.sides=['west']) and window_2 is blocked_by_neighbor
    liv = rooms["living_0"]
    west_walls = [w for w in liv["walls"] if w["side"] == "west"]
    assert any(w["kind"] == "party_wall" for w in west_walls)
    w2 = next(w for w in liv["windows"] if w["id"] == "window_2")
    assert w2["looks_at"]["kind"] == "exterior"
    assert w2["looks_at"]["blocked_by_neighbor"] is True

    # Front door connects to outside & swings inward into living_0
    fd = next(d for d in liv["doors"] if d["id"] == "front_door_0")
    assert fd["connects_to"]["kind"] == "outside"
    assert fd["swings_into_this_room"] is True

    # Bedroom exterior window_0 looks north to open exterior (not neighbor-blocked)
    bed = rooms["bedroom_0"]
    w0 = next(w for w in bed["windows"] if w["id"] == "window_0")
    assert w0["looks_at"]["kind"] == "exterior"
    assert w0["looks_at"]["cardinal_direction"] == "north"
    assert w0["looks_at"]["blocked_by_neighbor"] is False

    # Balcony has railing walls on free exterior edges
    balc_kinds = {w["kind"] for w in rooms["balcony_0"]["walls"]}
    assert "balcony_railing" in balc_kinds


def test_spatial_helpers_subzones_usable_runs_and_circulation() -> None:
    """Verify L-shaped subzone decomposition, usable wall runs, and interior circulation routing."""
    extracted = synthesize_floorplan_geometry(load_floorplan(_make_synthetic_plan()))
    liv = extracted.room_payloads["living_0"]

    assert liv["shape_type"] == "L_shaped"
    zones = liv["spatial_helpers"]["rectangular_subzones"]
    assert len(zones) == 2
    assert abs(sum(z["area_sqm"] for z in zones) - liv["area_sqm"]) < 0.25

    # Circulation corridors between front_door_0, door_0, and open passage stay strictly inside L-shape
    corridors = liv["spatial_helpers"]["circulation_corridors"]
    assert len(corridors) >= 2
    liv_poly = Polygon(liv["boundary_polygon"]).buffer(0.05)
    for corr in corridors:
        ls = LineString(corr["polyline"])
        assert liv_poly.contains(ls), f"Circulation corridor escaped L-shaped room: {corr}"

    # South wall of living_0 hosts front_door_0 -> usable_wall_runs must exclude the door span
    south_wall = next(w for w in liv["walls"] if "front_door_0" in w["openings"])
    assert len(south_wall["usable_wall_runs"]) >= 2
    fd = next(d for d in liv["doors"] if d["id"] == "front_door_0")
    for run in south_wall["usable_wall_runs"]:
        assert run["end_m"] <= fd["offset_start_m"] + 0.02 or run["start_m"] >= fd["offset_end_m"] - 0.02

    # Bedroom north wall has window_0 -> emits under_window_runs with max_height_m == sill_height_m
    bed = extracted.room_payloads["bedroom_0"]
    north_w = next(w for w in bed["walls"] if "window_0" in w["openings"])
    assert "under_window_runs" in north_w
    assert north_w["under_window_runs"][0]["max_height_m"] == pytest.approx(0.90, abs=0.01)


def test_wall_anchor_resolution_and_vertical_layering() -> None:
    """Verify exact flush wall_anchor placement on all sides, anchor_point modes, and on_surface auto z_m."""
    cat = load_catalogue(FIXTURE_CATALOGUE)
    # Clean 4m x 3m local room
    room = {
        "room_id": "test_room",
        "room_type": "living",
        "furnishable": True,
        "world_origin": [10.0, 5.0],
        "ceiling_height_m": 2.80,
        "boundary_polygon": [[0.0, 0.0], [4.0, 0.0], [4.0, 3.0], [0.0, 3.0]],
        "walls": [
            {"id": "W0", "start": [0.0, 0.0], "end": [4.0, 0.0], "length_m": 4.0, "side": "south", "inward_normal": [0.0, 1.0], "kind": "exterior_wall"},
            {"id": "W1", "start": [4.0, 0.0], "end": [4.0, 3.0], "length_m": 3.0, "side": "east", "inward_normal": [-1.0, 0.0], "kind": "interior_wall"},
            {"id": "W2", "start": [4.0, 3.0], "end": [0.0, 3.0], "length_m": 4.0, "side": "north", "inward_normal": [0.0, -1.0], "kind": "interior_wall"},
            {"id": "W3", "start": [0.0, 3.0], "end": [0.0, 0.0], "length_m": 3.0, "side": "west", "inward_normal": [1.0, 0.0], "kind": "exterior_wall"},
        ],
        "doors": [],
        "open_passages": [],
        "windows": [],
        "spatial_helpers": {"keep_clear_zones": [], "circulation_corridors": [], "rectangular_subzones": []},
    }

    furn = {
        "room_id": "test_room",
        "placements": [
            # TV placed BEFORE its parent tv_stand to verify topological z_m resolution
            {
                "instance_id": "tv_1",
                "catalogue_id": "tv_55in",
                "placement_layer": "on_surface",
                "on_instance_id": "stand_1",
                "center": [2.0, 2.78],
                "rotation_deg": 180,
            },
            # Sofa flush on South wall W0 (depth=0.90 -> center y=0.45, faces North=0 deg)
            {
                "instance_id": "sofa_1",
                "catalogue_id": "sofa_3seat",
                "placement_layer": "floor",
                "wall_anchor": {"wall_id": "W0", "offset_m": 0.50, "anchor_point": "start", "gap_m": 0.0},
            },
            # TV stand flush on North wall W2 (depth=0.45 -> center y=2.775, faces South=180 deg)
            {
                "instance_id": "stand_1",
                "catalogue_id": "tv_stand",
                "placement_layer": "floor",
                "wall_anchor": {"wall_id": "W2", "offset_m": 2.0, "anchor_point": "center", "gap_m": 0.0},
            },
            # Rug underneath sofa & center of room -> must NOT trigger floor overlap!
            {
                "instance_id": "rug_1",
                "catalogue_id": "rug_living",
                "placement_layer": "rug",
                "center": [1.8, 1.4],
                "rotation_deg": 0,
            },
            # Ceiling light
            {
                "instance_id": "light_1",
                "catalogue_id": "pendant_light",
                "placement_layer": "ceiling",
                "center": [2.0, 1.5],
                "rotation_deg": 0,
            },
        ],
    }

    vres = validate_room_placements(room, furn, cat)
    assert vres.passed, f"Expected clean validation, got issues: {[i.to_dict() for i in vres.issues]}"
    by_id = {p.instance_id: p for p in vres.resolved_placements}

    sofa = by_id["sofa_1"]
    assert sofa.rotation_deg == pytest.approx(0.0)
    assert sofa.local_center == pytest.approx((1.55, 0.45), abs=1e-4)
    assert sofa.world_center == pytest.approx((11.55, 5.45), abs=1e-4)

    stand = by_id["stand_1"]
    assert stand.rotation_deg == pytest.approx(180.0)
    assert stand.local_center == pytest.approx((2.0, 2.775), abs=1e-4)

    tv = by_id["tv_1"]
    assert tv.z_m == pytest.approx(cat.get("tv_stand").height_m, abs=1e-4)

    light = by_id["light_1"]
    assert light.z_m == pytest.approx(2.80 - cat.get("pendant_light").height_m, abs=1e-4)


def test_validator_catches_schema_and_geometric_defects(tmp_path: Path) -> None:
    """Verify validator reports schema, out-of-bounds, floor overlap, door blockage, surface overflow, and window occlusion."""
    cat = load_catalogue(FIXTURE_CATALOGUE)
    ext = extract_floorplan_rooms(
        _make_synthetic_plan(),
        config=ExtractionConfig(output_root=tmp_path),
    )
    bed_room = json.loads(ext.room_files["bedroom_0"].read_text(encoding="utf-8"))

    # Schema error test: mutually exclusive wall_anchor + center
    bad_schema = {
        "room_id": "bedroom_0",
        "placements": [
            {
                "instance_id": "x1",
                "catalogue_id": "bed_queen",
                "wall_anchor": {"wall_id": "W0", "offset_m": 1.0},
                "center": [1.0, 1.0],
                "rotation_deg": 0,
            }
        ],
    }
    s_issues = validate_furniture_schema(bad_schema, expected_room_id="bedroom_0")
    assert any(i.code == "schema_error" for i in s_issues)

    # Geometric violations inside bedroom_0
    door_entry = bed_room["doors"][0]
    door_c = door_entry["center"]
    win_entry = bed_room["windows"][0]
    win_wall_id = win_entry["wall_id"]
    win_mid_offset = 0.5 * (win_entry["offset_start_m"] + win_entry["offset_end_m"])

    defect_furn = {
        "room_id": "bedroom_0",
        "placements": [
            # Unknown catalogue_id
            {"instance_id": "ghost", "catalogue_id": "does_not_exist", "center": [1.0, 1.0], "rotation_deg": 0},
            # Out of bounds (way outside room)
            {"instance_id": "oob_bed", "catalogue_id": "bed_queen", "center": [-0.4, 1.0], "rotation_deg": 0},
            # Two overlapping floor items
            {"instance_id": "desk_a", "catalogue_id": "study_desk", "center": [2.0, 2.5], "rotation_deg": 0},
            {"instance_id": "desk_b", "catalogue_id": "study_desk", "center": [2.2, 2.5], "rotation_deg": 0},
            # Blocking door clearance
            {"instance_id": "door_blocker", "catalogue_id": "armchair", "center": [door_c[0], door_c[1]], "rotation_deg": 0},
            # Tall wardrobe (2.20m > 0.90m sill) directly in front of window_0
            {
                "instance_id": "win_blocker",
                "catalogue_id": "wardrobe_large",
                "wall_anchor": {"wall_id": win_wall_id, "offset_m": win_mid_offset, "gap_m": 0.0},
            },
            # Surface item overhanging its parent
            {
                "instance_id": "lamp_off",
                "catalogue_id": "table_lamp",
                "placement_layer": "on_surface",
                "on_instance_id": "desk_a",
                "center": [3.5, 2.5],
                "rotation_deg": 0,
            },
        ],
    }

    vres = validate_room_placements(bed_room, defect_furn, cat)
    codes = {i.code for i in vres.issues}
    assert not vres.passed
    assert "unknown_catalogue_id" in codes
    assert "out_of_bounds" in codes
    assert "floor_overlap" in codes
    assert "door_swing_blocked" in codes
    assert "surface_parent_overflow" in codes
    assert "window_blocked_by_tall_item" in codes

    # Also test --strict aborts SVG creation while still writing validation_report.json
    (ext.plan_dir / "bedroom_0.furniture.json").write_text(json.dumps(defect_furn, indent=2), encoding="utf-8")
    strict_res = assemble_furnished_plan(ext.plan_dir, FIXTURE_CATALOGUE, config=AssemblyConfig(strict=True))
    assert not strict_res.passed
    assert strict_res.validation_report_path.exists()
    assert strict_res.svg_path is None
    assert not (ext.plan_dir / "furnished.svg").exists()

    # Non-strict mode renders SVG with --debug-overlays cleanly
    dbg_res = assemble_furnished_plan(
        ext.plan_dir,
        FIXTURE_CATALOGUE,
        config=AssemblyConfig(strict=False, debug_overlays=True),
    )
    assert dbg_res.svg_path is not None and dbg_res.svg_path.exists()
    svg_text = dbg_res.svg_path.read_text(encoding="utf-8")
    assert 'id="layer-debug"' in svg_text
    ET.fromstring(svg_text)


@pytest.mark.skipif(not REAL_PLAN_STEPPED.exists(), reason="Sample inference output not present")
def test_end_to_end_real_floorplans_and_clis(tmp_path: Path) -> None:
    """Extract real inference floorplans (including neighbor specs), furnish, and assemble via CLIs."""
    out_root = tmp_path / "room_plans"

    # 1. Run extract CLI with --render-room-svgs on 03_modern_3br_stepped.json
    extract_main(["--input", str(REAL_PLAN_STEPPED), "--output-root", str(out_root), "--render-room-svgs"])
    plan_dir = out_root / "03_modern_3br_stepped"
    assert (plan_dir / "plan_manifest.json").exists()
    assert (plan_dir / "README.md").exists()
    assert (plan_dir / "living_0.json").exists()
    assert (plan_dir / "living_0.svg").exists()
    ET.fromstring((plan_dir / "living_0.svg").read_text(encoding="utf-8"))

    # Verify kitchen_0 window_0 looks at balcony_0 on real plan
    kitchen_json = json.loads((plan_dir / "kitchen_0.json").read_text(encoding="utf-8"))
    win0 = next(w for w in kitchen_json["windows"] if w["id"] == "window_0")
    assert win0["looks_at"]["kind"] == "room"
    assert win0["looks_at"]["room_id"] == "balcony_0"

    # 2. Place furniture cleanly inside bedroom_1 and living_0 using usable_wall_runs
    bed1 = json.loads((plan_dir / "bedroom_1.json").read_text(encoding="utf-8"))
    # Pick longest solid usable wall run >= 1.65 m for a queen bed
    best_wall_run = None
    for w in bed1["walls"]:
        for run in w.get("usable_wall_runs") or ():
            if run["length_m"] >= 1.65:
                if best_wall_run is None or run["length_m"] > best_wall_run[1]["length_m"]:
                    best_wall_run = (w, run)
    assert best_wall_run is not None
    bw, brun = best_wall_run
    bed_furn = {
        "room_id": "bedroom_1",
        "placements": [
            {
                "instance_id": "bed_1",
                "catalogue_id": "bed_queen",
                "wall_anchor": {
                    "wall_id": bw["id"],
                    "offset_m": round(0.5 * (brun["start_m"] + brun["end_m"]), 2),
                    "gap_m": 0.0,
                },
            }
        ],
    }
    (plan_dir / "bedroom_1.furniture.json").write_text(json.dumps(bed_furn, indent=2), encoding="utf-8")

    # Also test unknown-category fallback symbol (`custom_pedestal`) in foyer_0
    foyer = json.loads((plan_dir / "foyer_0.json").read_text(encoding="utf-8"))
    fz = foyer["spatial_helpers"]["rectangular_subzones"][0]["bbox"]
    foyer_furn = {
        "room_id": "foyer_0",
        "placements": [
            {
                "instance_id": "pedestal_1",
                "catalogue_id": "custom_pedestal",
                "center": [round(0.5 * (fz[0] + fz[2]), 2), round(0.5 * (fz[1] + fz[3]), 2)],
                "rotation_deg": 45,
            }
        ],
    }
    (plan_dir / "foyer_0.furniture.json").write_text(json.dumps(foyer_furn, indent=2), encoding="utf-8")

    # 3. Assemble in both architectural and schematic styles via CLI
    assemble_main([
        "--plan-dir", str(plan_dir),
        "--catalogue", str(FIXTURE_CATALOGUE),
        "--style", "architectural",
    ])
    svg_arch = plan_dir / "furnished.svg"
    assert svg_arch.exists()
    ET.fromstring(svg_arch.read_text(encoding="utf-8"))

    fp_json = json.loads((plan_dir / "furnished_plan.json").read_text(encoding="utf-8"))
    assert len(fp_json["furniture"]) == 2
    assert (plan_dir / "validation_report.json").exists()

    svg_schem = plan_dir / "furnished_schematic.svg"
    assemble_main([
        "--plan-dir", str(plan_dir),
        "--catalogue", str(FIXTURE_CATALOGUE),
        "--style", "schematic",
        "--output-svg", str(svg_schem),
    ])
    assert svg_schem.exists()
    ET.fromstring(svg_schem.read_text(encoding="utf-8"))

    # 4. Also verify taher.json (which has site.neighbor sides=['north', 'west']) extracts cleanly
    if REAL_PLAN_TAHER.exists():
        t_res = extract_floorplan_rooms(REAL_PLAN_TAHER, config=ExtractionConfig(output_root=out_root))
        all_kinds = {
            w["kind"]
            for rp in t_res.geometry.room_payloads.values()
            for w in rp["walls"]
        }
        assert "party_wall" in all_kinds

    # 5. Regression check: every room across real plans has a valid simple polygon & airtight wall loop
    for check_dir in [plan_dir] + ([out_root / "taher"] if REAL_PLAN_TAHER.exists() else []):
        manifest = json.loads((check_dir / "plan_manifest.json").read_text(encoding="utf-8"))
        for rm in manifest["rooms"]:
            rp = json.loads((check_dir / f"{rm['room_id']}.json").read_text(encoding="utf-8"))
            poly = Polygon(rp["boundary_polygon"])
            assert poly.is_valid and not poly.is_empty, f"Invalid polygon for {rm['room_id']}"
            walls = rp["walls"]
            for idx, w in enumerate(walls):
                nxt = walls[(idx + 1) % len(walls)]
                gap = float(np.hypot(w["end"][0] - nxt["start"][0], w["end"][1] - nxt["start"][1]))
                assert gap <= 0.02, f"Wall loop gap {gap:.3f}m in {rm['room_id']} after {w['id']}"


def test_adversarial_edge_cases_geojson_holes_diagonal_and_cycles(tmp_path: Path) -> None:
    """Test GeoJSON loader, zero-opening wall holes, no-boundary fallback, diagonal wall_anchor, circular parents, bad JSON, and layer warnings."""
    cat = load_catalogue(FIXTURE_CATALOGUE)

    # 1. GeoJSON FeatureCollection with closing duplicate vertex, NO boundary feature, and NO openings (closed wall with hole!)
    geojson_plan = {
        "type": "FeatureCollection",
        "properties": {
            "plan_id": "geojson_chamfer_test",
            "site": {"units": "m", "ext_wall_m": 0.20, "int_wall_m": 0.10},
            "edges": [],
        },
        "features": [
            {
                "type": "Feature",
                "properties": {"id": "living_0", "type": "living"},
                "geometry": {
                    "type": "Polygon",
                    # 5-corner room with a 45-degree chamfered NE corner (closing vertex repeated)
                    "coordinates": [[[0.0, 0.0], [5.0, 0.0], [5.0, 3.0], [3.0, 5.0], [0.0, 5.0], [0.0, 0.0]]],
                },
            }
        ],
    }

    res = extract_floorplan_rooms(
        geojson_plan,
        config=ExtractionConfig(output_root=tmp_path, render_room_svgs=True),
    )
    liv = json.loads(res.room_files["living_0"].read_text(encoding="utf-8"))
    assert Polygon(liv["boundary_polygon"]).is_valid

    # Find the diagonal northeast chamfer wall and anchor a console table flush against it!
    diag_wall = next(w for w in liv["walls"] if w["side"] == "northeast")
    furn_diag = {
        "room_id": "living_0",
        "placements": [
            {
                "instance_id": "console_diag",
                "catalogue_id": "entry_console",
                "wall_anchor": {"wall_id": diag_wall["id"], "offset_m": round(0.5 * diag_wall["length_m"], 2), "gap_m": 0.0},
            },
            # Rug mistakenly placed on 'floor' triggers unexpected_placement_layer warning
            {
                "instance_id": "rug_wrong_layer",
                "catalogue_id": "rug_living",
                "placement_layer": "floor",
                "center": [2.0, 2.0],
                "rotation_deg": 0,
            },
            # Circular on_instance_id chain (A -> B -> A) must emit circular_parent_reference error without hanging
            {
                "instance_id": "cyc_a",
                "catalogue_id": "table_lamp",
                "placement_layer": "on_surface",
                "on_instance_id": "cyc_b",
                "center": [1.0, 1.0],
                "rotation_deg": 0,
            },
            {
                "instance_id": "cyc_b",
                "catalogue_id": "table_lamp",
                "placement_layer": "on_surface",
                "on_instance_id": "cyc_a",
                "center": [1.0, 1.0],
                "rotation_deg": 0,
            },
        ],
    }
    vres = validate_room_placements(liv, furn_diag, cat)
    codes = {i.code for i in vres.issues}
    assert "unexpected_placement_layer" in codes
    assert "circular_parent_reference" in codes
    # Diagonal wall_anchor item must face SW (225 deg) and stay strictly inside room!
    console = next(p for p in vres.resolved_placements if p.instance_id == "console_diag")
    assert console.rotation_deg == pytest.approx(225.0, abs=1.5)
    assert not any(i.instance_id == "console_diag" and i.code == "out_of_bounds" for i in vres.issues)

    # Assemble zero-opening plan (closed exterior wall ring WITH interior hole) and verify valid SVG
    (res.plan_dir / "living_0.furniture.json").write_text(
        json.dumps({"room_id": "living_0", "placements": [furn_diag["placements"][0]]}),
        encoding="utf-8",
    )
    ares = assemble_furnished_plan(res.plan_dir, FIXTURE_CATALOGUE, config=AssemblyConfig(strict=True))
    assert ares.passed and ares.svg_path is not None
    ET.fromstring(ares.svg_path.read_text(encoding="utf-8"))

    # Malformed JSON syntax in furniture file must produce clean schema_error report without raising
    (res.plan_dir / "living_0.furniture.json").write_text("{not valid json", encoding="utf-8")
    bad_res = assemble_furnished_plan(res.plan_dir, FIXTURE_CATALOGUE, config=AssemblyConfig(strict=True))
    assert not bad_res.passed
    assert any(
        i["code"] == "schema_error"
        for i in bad_res.validation_report["rooms"]["living_0"]["issues"]
    )

    # Schema validator rejects boolean-as-number and non-finite floats
    s_bad = validate_furniture_schema(
        {
            "room_id": "living_0",
            "placements": [
                {
                    "instance_id": "b1",
                    "catalogue_id": "sofa_3seat",
                    "wall_anchor": {"wall_id": "W0", "offset_m": True},
                },
                {
                    "instance_id": "b2",
                    "catalogue_id": "sofa_3seat",
                    "center": [float("nan"), 1.0],
                    "rotation_deg": 0,
                },
            ],
        },
        expected_room_id="living_0",
    )
    assert len([i for i in s_bad if i.code == "schema_error"]) >= 2


def test_extract_generates_llm_readme_with_dos_donts_and_valid_example(tmp_path: Path) -> None:
    """Extraction writes a per-plan README.md with room inventory, rules, prohibitions, and valid JSON example."""
    import re

    plan = _make_synthetic_plan()
    res = extract_floorplan_rooms(
        plan,
        config=ExtractionConfig(output_root=tmp_path, render_room_svgs=True),
    )
    assert res.readme_path is not None
    assert res.readme_path == res.plan_dir / "README.md"
    assert res.readme_path.exists()

    readme_text = res.readme_path.read_text(encoding="utf-8")
    assert "synthetic_room_rep_test" in readme_text
    assert "## What You MUST Do" in readme_text
    assert "## What You Are NOT Allowed To Do" in readme_text
    assert "`living_0.json`, `living_0.svg`" in readme_text
    assert "`living_0.furniture.json`" in readme_text
    # Non-furnishable stair room is explicitly flagged
    assert "`stair_0`" in readme_text
    assert "*(leave unfurnished)*" in readme_text
    # Assembler command references the extracted plan_dir
    assert f'Code/assemble_furnished.py --plan-dir "{res.plan_dir.as_posix()}"' in readme_text

    # Example JSON block in README.md must itself pass validate_furniture_schema
    json_blocks = re.findall(r"```json\s*(\{.*?\})\s*```", readme_text, flags=re.DOTALL)
    assert json_blocks, "Expected at least one JSON example block in README.md"
    example_payload = json.loads(json_blocks[0])
    schema_issues = validate_furniture_schema(example_payload, expected_room_id=example_payload["room_id"])
    assert schema_issues == [], f"README example JSON failed schema validation: {schema_issues}"

    # Opt-out flag suppresses README.md
    no_readme_dir = tmp_path / "no_readme_plan"
    res_no = extract_floorplan_rooms(
        plan,
        config=ExtractionConfig(output_root=tmp_path, write_readme=False),
        plan_dir=no_readme_dir,
    )
    assert res_no.readme_path is None
    assert not (no_readme_dir / "README.md").exists()

    # CLI --no-readme flag also skips README.md
    plan_file = tmp_path / "synthetic_cli.json"
    plan_file.write_text(json.dumps(plan), encoding="utf-8")
    cli_no_readme_dir = tmp_path / "cli_no_readme"
    extract_main(["--input", str(plan_file), "--plan-dir", str(cli_no_readme_dir), "--no-readme"])
    assert (cli_no_readme_dir / "plan_manifest.json").exists()
    assert not (cli_no_readme_dir / "README.md").exists()


def test_resolver_surface_elevation_for_pillows_and_wall_hung_basins() -> None:
    """Pillows on tall-headboard beds/sofas rest at mattress/seat height; short wall-hung basins elevate to 0.85 m rim."""
    extracted = synthesize_floorplan_geometry(load_floorplan(_make_synthetic_plan()))
    bed_room = extracted.room_payloads["bedroom_0"]
    bath_room = extracted.room_payloads["bathroom_0"]

    cat = load_catalogue(
        {
            "source_dataset": "test",
            "units": "m",
            "items": [
                {
                    "catalogue_id": "tall_bed",
                    "name": "Tall Headboard Bed",
                    "category": "bed",
                    "width_m": 1.8,
                    "depth_m": 2.1,
                    "height_m": 1.35,
                    "svg_symbol": "bed",
                },
                {
                    "catalogue_id": "tall_sofa",
                    "name": "High Back Sofa",
                    "category": "sofa",
                    "width_m": 2.0,
                    "depth_m": 0.9,
                    "height_m": 0.98,
                    "svg_symbol": "sofa",
                },
                {
                    "catalogue_id": "throw_pillow",
                    "name": "Throw Pillow",
                    "category": "pillow",
                    "width_m": 0.45,
                    "depth_m": 0.15,
                    "height_m": 0.45,
                    "svg_symbol": "generic",
                },
                {
                    "catalogue_id": "stone_basin",
                    "name": "Stone washbasin",
                    "category": "bathroom_sink",
                    "width_m": 0.54,
                    "depth_m": 0.45,
                    "height_m": 0.368,
                    "svg_symbol": "bathroom_sink",
                },
                {
                    "catalogue_id": "pedestal_sink",
                    "name": "Pedestal Washbasin",
                    "category": "bathroom_sink",
                    "width_m": 0.55,
                    "depth_m": 0.45,
                    "height_m": 0.86,
                    "svg_symbol": "bathroom_sink",
                },
            ],
        }
    )

    bed_furn = {
        "room_id": "bedroom_0",
        "placements": [
            {"instance_id": "bed_1", "catalogue_id": "tall_bed", "center": [2.0, 2.0], "rotation_deg": 0},
            {
                "instance_id": "pillow_1",
                "catalogue_id": "throw_pillow",
                "placement_layer": "on_surface",
                "on_instance_id": "bed_1",
                "center": [2.0, 1.5],
                "rotation_deg": 0,
            },
            {"instance_id": "sofa_1", "catalogue_id": "tall_sofa", "center": [2.0, 3.8], "rotation_deg": 180},
            {
                "instance_id": "pillow_2",
                "catalogue_id": "throw_pillow",
                "placement_layer": "on_surface",
                "on_instance_id": "sofa_1",
                "center": [2.0, 3.8],
                "rotation_deg": 180,
            },
        ],
    }
    res_bed = validate_room_placements(bed_room, bed_furn, cat)
    by_id = {p.instance_id: p for p in res_bed.resolved_placements}
    assert by_id["pillow_1"].z_m == pytest.approx(0.50, abs=1e-3)
    assert by_id["pillow_2"].z_m == pytest.approx(0.44, abs=1e-3)

    bath_furn = {
        "room_id": "bathroom_0",
        "placements": [
            {"instance_id": "basin_wall", "catalogue_id": "stone_basin", "center": [0.8, 0.8], "rotation_deg": 0},
            {"instance_id": "basin_ped", "catalogue_id": "pedestal_sink", "center": [1.4, 0.8], "rotation_deg": 0},
        ],
    }
    res_bath = validate_room_placements(bath_room, bath_furn, cat)
    by_bid = {p.instance_id: p for p in res_bath.resolved_placements}
    # Short basin bowl (0.368 m) lifted so rim sits at 0.85 m; full pedestal sink stays at 0.0 m
    assert by_bid["basin_wall"].z_m == pytest.approx(0.85 - 0.368, abs=1e-3)
    assert by_bid["basin_ped"].z_m == pytest.approx(0.0, abs=1e-3)


def test_surface_finishes_schema_assembler_and_readme_example(tmp_path: Path) -> None:
    """Validate <room_id>.finishes.json schema, README example, and assembler surface_finishes hydration."""
    import re
    from room_rep.finishes import validate_finishes_schema

    plan = _make_synthetic_plan()
    ext = extract_floorplan_rooms(plan, config=ExtractionConfig(output_root=tmp_path))

    # 1. Second JSON code block in README.md is the <room_id>.finishes.json example -> must pass schema!
    readme_text = ext.readme_path.read_text(encoding="utf-8")
    json_blocks = re.findall(r"```json\s*(\{.*?\})\s*```", readme_text, flags=re.DOTALL)
    assert len(json_blocks) >= 2
    fin_example = json.loads(json_blocks[1])
    assert validate_finishes_schema(fin_example, expected_room_id=fin_example["room_id"]) == []

    # 2. Invalid hex color, unknown wall_id, and unexpected keys are caught
    bad_issues = validate_finishes_schema(
        {
            "room_id": "bedroom_0",
            "extra_bad": 1,
            "walls": {
                "default": {"source": "procedural", "finish_type": "paint", "color": "not-a-hex"},
                "overrides": {"W999": {"source": "procedural", "finish_type": "limewash", "color": "#AABBCC"}},
            },
        },
        expected_room_id="bedroom_0",
        valid_wall_ids=["W0", "W1"],
    )
    codes = {i.code for i in bad_issues}
    assert "finishes_schema_error" in codes
    assert "invalid_wall_id" in codes

    # 3. Valid bedroom_0.finishes.json is hydrated into furnished_plan.json by assemble_furnished_plan
    (ext.plan_dir / "bedroom_0.finishes.json").write_text(
        json.dumps(
            {
                "room_id": "bedroom_0",
                "walls": {
                    "default": {"source": "procedural", "finish_type": "limewash", "color": "#EAE4DA"},
                    "overrides": {
                        "W0": {
                            "source": "procedural",
                            "finish_type": "wallpaper_botanical",
                            "color": "#DCE5DC",
                            "accent_color": "#5E7B68",
                        }
                    },
                },
                "ceiling": {"source": "procedural", "finish_type": "paint", "color": "#F8F6F1", "sheen": "matte"},
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    ares = assemble_furnished_plan(ext.plan_dir, FIXTURE_CATALOGUE, config=AssemblyConfig(strict=True))
    assert ares.passed
    fp_data = json.loads(ares.furnished_plan_path.read_text(encoding="utf-8"))
    assert "bedroom_0" in fp_data["surface_finishes"]
    bf = fp_data["surface_finishes"]["bedroom_0"]
    assert bf["walls"]["overrides"]["W0"]["finish_type"] == "wallpaper_botanical"
    assert len(bf["wall_geometries"]) >= 4

    # 4. Non-dict finishes JSON and unknown ambientCG material_id are strictly flagged as errors
    (ext.plan_dir / "living_0.finishes.json").write_text("[]", encoding="utf-8")
    (ext.plan_dir / "bedroom_0.finishes.json").write_text(
        json.dumps(
            {
                "room_id": "bedroom_0",
                "floor": {"source": "ambientcg", "material_id": "acg:DoesNotExist999"},
            }
        ),
        encoding="utf-8",
    )
    ares_bad = assemble_furnished_plan(ext.plan_dir, FIXTURE_CATALOGUE, config=AssemblyConfig(strict=True))
    assert not ares_bad.passed
    living_codes = {i["code"] for i in ares_bad.validation_report["rooms"]["living_0"]["issues"]}
    assert "finishes_schema_error" in living_codes
    from room_rep.finishes import DEFAULT_AMBIENTCG_INDEX

    if DEFAULT_AMBIENTCG_INDEX.is_file():
        bed_codes = {i["code"] for i in ares_bad.validation_report["rooms"]["bedroom_0"]["issues"]}
        assert "unknown_surface_material_id" in bed_codes
