"""Unit and integration tests for standalone inference (condiffplan.infer) and unseen inputs."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch

from condiffplan.config import DiffusionConfig, ModelConfig
from condiffplan.data.preprocess import _signed_area
from condiffplan.infer import load_inference_graph, run_inference
from condiffplan.model.transformer import ConDiffPlanTransformer

INFERENCE_INPUTS_DIR = Path(__file__).resolve().parents[1] / "inference_inputs"


def test_load_inference_graph_canonicalizes_cw_and_normalizes_meters() -> None:
    # Clockwise boundary starting at top-right (12, 8) in meters
    spec = {
        "plan_id": "cw_meter_test",
        "boundary": {
            "is_fixed": True,
            "coords": [[12.0, 8.0], [12.0, 0.0], [0.0, 0.0], [0.0, 8.0]],
        },
        "nodes": [
            {"id": "living_0", "type": "living", "area_sqm": 36.0, "has_front_door": True},
            {"id": "bedroom_0", "type": "bedroom", "area_ratio": 0.25, "num_exterior_windows": 1},
            {"id": "bathroom_0", "type": "bathroom"},
        ],
        "edges": [
            {"source": "living_0", "target": "bedroom_0", "type": "via_door"},
            {"source": "living_0", "target": "bathroom_0", "type": "via_door"},
        ],
    }

    g = load_inference_graph(spec)
    assert g.coords_are_normalized is True
    assert g.boundary is not None and g.boundary.coords is not None

    # Coordinates must be centered in [-0.95, 0.95], CCW-wound, starting at bottom-left
    b = g.boundary.coords
    assert np.max(np.abs(b)) == pytest.approx(0.95, abs=1e-4)
    assert _signed_area(b) > 0.0
    lex0 = int(np.lexsort((b[:, 0], b[:, 1]))[0])
    assert lex0 == 0

    # Round-trip back to original meters
    raw_back = g.coord_frame.denormalize(b)
    assert raw_back[:, 0].min() == pytest.approx(0.0, abs=1e-4)
    assert raw_back[:, 0].max() == pytest.approx(12.0, abs=1e-4)
    assert raw_back[:, 1].min() == pytest.approx(0.0, abs=1e-4)
    assert raw_back[:, 1].max() == pytest.approx(8.0, abs=1e-4)

    # Verify area_sqm (36 / 96 = 0.375) and area_ratio (0.25) -> sqrt
    assert g.nodes[0].target_area == pytest.approx(math.sqrt(36.0 / 96.0), abs=1e-5)
    assert g.nodes[1].target_area == pytest.approx(0.5, abs=1e-5)
    assert g.nodes[2].target_area is None


def test_load_inference_graph_rejects_area_sqm_without_boundary() -> None:
    spec = {
        "boundary": {"is_fixed": False, "num_corners": 8},
        "nodes": [{"id": "living_0", "type": "living", "area_sqm": 30.0}],
        "edges": [],
    }
    with pytest.raises(ValueError, match="area_sqm"):
        load_inference_graph(spec)


def test_all_unseen_inference_input_specs_validate_cleanly() -> None:
    from shapely.geometry import Polygon

    json_files = sorted(
        p
        for p in INFERENCE_INPUTS_DIR.glob("*.json")
        if p.name.lower() != "schema.json" and not p.name.lower().endswith(".schema.json")
    )
    assert len(json_files) >= 14

    for fp in json_files:
        raw = json.loads(fp.read_text(encoding="utf-8"))
        g = load_inference_graph(fp)
        g.validate()
        assert g.coords_are_normalized is True
        if g.boundary is not None and g.boundary.coords is not None:
            assert np.all(np.isfinite(g.boundary.coords))
            assert np.max(np.abs(g.boundary.coords)) <= 1.0 + 1e-4
            assert _signed_area(g.boundary.coords) > 0.0
            # Verify realistic interior room area sum (~92%-97% of fixed boundary area)
            bnd_obj = raw.get("boundary") or {}
            bnd_raw = bnd_obj.get("coords")
            if bnd_raw is None and bnd_obj.get("width") and bnd_obj.get("height"):
                w, h = float(bnd_obj["width"]), float(bnd_obj["height"])
                bnd_raw = [[0.0, 0.0], [w, 0.0], [w, h], [0.0, h]]
            if bnd_raw:
                bnd_area = float(Polygon(bnd_raw).area)
                int_sqm = sum(
                    float(n["area_sqm"])
                    for n in raw.get("nodes", [])
                    if n.get("type") != "balcony" and n.get("area_sqm") is not None
                )
                assert 0.92 <= (int_sqm / bnd_area) <= 0.97, (
                    f"{fp.name}: interior area sum {int_sqm:.1f} vs boundary {bnd_area:.1f} ({100*int_sqm/bnd_area:.1f}%)"
                )
        for n in g.nodes:
            if n.coords is not None:
                assert np.all(np.isfinite(n.coords))
                assert np.max(np.abs(n.coords)) <= 1.0 + 1e-4
                assert _signed_area(n.coords) > 0.0


def test_honest_door_grounding_blocks_corner_only_doors_and_balcony_windows() -> None:
    from condiffplan.postprocess import cleanup_vector_floorplan, select_best_candidate
    from condiffplan.schema import ConnectionEdge, CoordFrame, VectorElement, VectorFloorplan

    # 10m x 10m plan (scale=5.26m): 4 quadrants meeting at (0, 0).
    # living_0 (bottom-left) and bedroom_0 (top-right) ONLY touch at a single corner point (0, 0)!
    # A door between them MUST NOT be stamped onto a 3rd room's wall via fake buffering.
    cf = CoordFrame(center_x=5.0, center_y=5.0, scale=5.26)
    bnd = np.array([[-0.95, -0.95], [0.95, -0.95], [0.95, 0.95], [-0.95, 0.95]], dtype=np.float32)
    liv = np.array([[-0.95, -0.95], [0.0, -0.95], [0.0, 0.0], [-0.95, 0.0]], dtype=np.float32)
    kit = np.array([[0.0, -0.95], [0.95, -0.95], [0.95, 0.0], [0.0, 0.0]], dtype=np.float32)
    bed = np.array([[0.0, 0.0], [0.95, 0.0], [0.95, 0.95], [0.0, 0.95]], dtype=np.float32)
    bath = np.array([[-0.95, 0.0], [0.0, 0.0], [0.0, 0.95], [-0.95, 0.95]], dtype=np.float32)
    # Balcony completely covers living_0's exterior walls (bottom + left)
    balc_l = np.array([[-1.25, -0.95], [-0.95, -0.95], [-0.95, 0.0], [-1.25, 0.0]], dtype=np.float32)
    balc_b = np.array([[-0.95, -1.25], [0.0, -1.25], [0.0, -0.95], [-0.95, -0.95]], dtype=np.float32)

    corner_door = np.array([[-0.08, -0.02], [0.08, -0.02], [0.08, 0.02], [-0.08, 0.02]], dtype=np.float32)
    valid_door = np.array([[0.35, -0.02], [0.55, -0.02], [0.55, 0.02], [0.35, 0.02]], dtype=np.float32)
    blocked_win = np.array([[-0.97, -0.60], [-0.93, -0.60], [-0.93, -0.35], [-0.97, -0.35]], dtype=np.float32)

    plan = VectorFloorplan(
        rooms=[
            VectorElement("living_0", "living", cf.denormalize(liv), liv, is_fixed=False),
            VectorElement("kitchen_0", "kitchen", cf.denormalize(kit), kit, is_fixed=False),
            VectorElement("bedroom_0", "bedroom", cf.denormalize(bed), bed, is_fixed=False),
            VectorElement("bathroom_0", "bathroom", cf.denormalize(bath), bath, is_fixed=False),
            VectorElement("balcony_0", "balcony", cf.denormalize(balc_l), balc_l, is_fixed=True),
            VectorElement("balcony_1", "balcony", cf.denormalize(balc_b), balc_b, is_fixed=True),
        ],
        openings=[
            VectorElement("door_corner", "door", cf.denormalize(corner_door), corner_door, connected_rooms=("living_0", "bedroom_0")),
            VectorElement("door_valid", "door", cf.denormalize(valid_door), valid_door, connected_rooms=("kitchen_0", "bedroom_0")),
            VectorElement("win_blocked", "window", cf.denormalize(blocked_win), blocked_win, connected_rooms=("living_0",)),
        ],
        boundary=VectorElement("boundary", "boundary", cf.denormalize(bnd), bnd, is_fixed=True),
        edges=[
            ConnectionEdge("living_0", "bedroom_0", "via_door"),
            ConnectionEdge("kitchen_0", "bedroom_0", "via_door"),
        ],
        coord_frame=cf,
    )

    cleaned = cleanup_vector_floorplan(plan, rectify_balconies=False)
    op_ids = {op.id for op in cleaned.openings}
    assert "door_valid" in op_ids
    assert "door_corner" not in op_ids, "Corner-only door must not be fabricated onto a 3rd room's wall"
    assert "win_blocked" not in op_ids, "Exterior window must not be stamped across a balcony-covered wall"
    assert cleaned.metrics["door_grounded_rate"] == pytest.approx(0.5, abs=1e-4)

    # Raw-aware Multi-Candidate Selection: candidate with 0 raw overlap beats candidate with heavy raw overlap
    clean_cand = cleanup_vector_floorplan(plan, rectify_balconies=False, raw_overlap_ratio=0.0)
    heavy_ov_cand = cleanup_vector_floorplan(plan, rectify_balconies=False, raw_overlap_ratio=0.35)
    best = select_best_candidate([heavy_ov_cand, clean_cand])
    assert best is clean_cand


def test_run_inference_end_to_end_exports_and_zero_fixed_drift(tmp_path: Path) -> None:
    cfg = ModelConfig.preset("tiny")
    diff_cfg = DiffusionConfig(num_timesteps=12, discrete_train_t=4, discrete_sample_t=4)
    model = ConDiffPlanTransformer(cfg)
    ckpt_path = tmp_path / "tiny.pt"
    torch.save(
        {
            "step": 1,
            "model_state_dict": model.state_dict(),
            "ema_state_dict": model.state_dict(),
            "model_config": cfg.to_dict(),
            "diffusion_config": diff_cfg.to_dict(),
        },
        ckpt_path,
    )

    partial_spec = INFERENCE_INPUTS_DIR / "06_partial_edit_fixed_living_kitchen.json"
    out_dir = tmp_path / "out"
    results = run_inference(
        checkpoint_path=ckpt_path,
        input_path=partial_spec,
        output_dir=out_dir,
        num_candidates=2,
        sampler="ddim",
        num_steps=4,
        seed=7,
        device="cpu",
        formats=("json", "svg", "png", "geojson"),
    )

    assert len(results) == 1
    res = results[0]
    assert res["metrics"]["fixed_corner_drift"] == 0.0
    for key in ("json", "svg", "png", "geojson", "comparison"):
        assert Path(res["outputs"][key]).exists(), f"Missing output {key}"
    assert not (out_dir / f"{partial_spec.stem}_candidates.png").exists()
    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert len(summary) == 1


def test_cleanup_vector_floorplan_rectifies_openings_and_preserves_fixed() -> None:
    from condiffplan.postprocess import cleanup_vector_floorplan
    from condiffplan.schema import CoordFrame, VectorElement, VectorFloorplan

    cf = CoordFrame(center_x=5.0, center_y=5.0, scale=5.0)
    # Fixed boundary
    bnd_norm = np.array([[-0.95, -0.95], [0.95, -0.95], [0.95, 0.95], [-0.95, 0.95]], dtype=np.float32)
    # Slightly slanted room with a tiny collinear mid-wall vertex
    room_norm = np.array(
        [[-0.94, -0.94], [0.0, -0.935], [0.01, 0.0], [0.0, 0.50], [-0.95, 0.51]],
        dtype=np.float32,
    )
    # Badly skewed trapezoidal door (1 corner jumped out)
    trapezoid_door = np.array(
        [[-0.02, -0.20], [0.02, -0.20], [0.18, 0.10], [-0.02, 0.10]],
        dtype=np.float32,
    )

    plan = VectorFloorplan(
        rooms=[VectorElement("living_0", "living", cf.denormalize(room_norm), room_norm, is_fixed=False)],
        openings=[VectorElement("door_0", "door", cf.denormalize(trapezoid_door), trapezoid_door, is_fixed=False)],
        boundary=VectorElement("boundary", "boundary", cf.denormalize(bnd_norm), bnd_norm, is_fixed=True),
        edges=[],
        coord_frame=cf,
    )

    cleaned = cleanup_vector_floorplan(plan)
    assert cleaned.boundary is not None
    # Fixed boundary must have strictly 0.0 drift
    assert np.array_equal(cleaned.boundary.coords_norm, bnd_norm)

    # Slanted room must become a clean 4-corner orthogonal rectangle snapped to boundary [-0.95, -0.95]
    rc = cleaned.rooms[0].coords_norm
    assert len(rc) == 4
    assert len(np.unique(np.round(rc[:, 0], 4))) == 2
    assert len(np.unique(np.round(rc[:, 1], 4))) == 2
    assert rc[:, 0].min() == pytest.approx(-0.95, abs=1e-5)

    # Skewed trapezoid door must become a strict axis-aligned 4-corner rectangle
    dc = cleaned.openings[0].coords_norm
    assert len(dc) == 4
    assert len(np.unique(np.round(dc[:, 0], 4))) == 2
    assert len(np.unique(np.round(dc[:, 1], 4))) == 2
    # Thickness clamped cleanly (not bloated by the 0.18 outlier corner)
    assert (dc[:, 0].max() - dc[:, 0].min()) <= 0.05


def test_cleanup_merges_double_walls_and_resolves_room_overlaps() -> None:
    from condiffplan.postprocess import cleanup_vector_floorplan
    from condiffplan.schema import CoordFrame, VectorElement, VectorFloorplan

    cf = CoordFrame(center_x=5.0, center_y=5.0, scale=5.0)
    bnd = np.array([[-0.95, -0.95], [0.95, -0.95], [0.95, 0.95], [-0.95, 0.95]], dtype=np.float32)

    # Room A & Room B separated by a 0.03 double-wall gap (x=-0.015 vs x=+0.015)
    r_a = np.array([[-0.95, -0.95], [-0.015, -0.95], [-0.015, 0.0], [-0.95, 0.0]], dtype=np.float32)
    r_b = np.array([[0.015, -0.95], [0.95, -0.95], [0.95, 0.0], [0.015, 0.0]], dtype=np.float32)
    # Room C (storage) overlapping top of Room A (kitchen)
    r_c = np.array([[-0.95, -0.20], [-0.30, -0.20], [-0.30, 0.40], [-0.95, 0.40]], dtype=np.float32)

    plan = VectorFloorplan(
        rooms=[
            VectorElement("kitchen_0", "kitchen", cf.denormalize(r_a), r_a, is_fixed=False),
            VectorElement("bedroom_0", "bedroom", cf.denormalize(r_b), r_b, is_fixed=False),
            VectorElement("storage_0", "storage", cf.denormalize(r_c), r_c, is_fixed=False),
        ],
        openings=[],
        boundary=VectorElement("boundary", "boundary", cf.denormalize(bnd), bnd, is_fixed=True),
        edges=[],
        coord_frame=cf,
    )

    cleaned = cleanup_vector_floorplan(plan, snap_shared_walls=True, resolve_overlaps=True)
    # Fixed boundary untouched
    assert cleaned.boundary is not None
    assert np.array_equal(cleaned.boundary.coords_norm, bnd)
    # Overlap completely eliminated
    assert cleaned.metrics["overlap_ratio"] == pytest.approx(0.0, abs=1e-4)
    # Kitchen & Bedroom double wall merged onto one shared X line (~0.0)
    kit_xmax = float(cleaned.rooms[0].coords_norm[:, 0].max())
    bed_xmin = float(cleaned.rooms[1].coords_norm[:, 0].min())
    assert abs(kit_xmax - bed_xmin) < 1e-4


def test_cleanup_rectifies_slanted_edge_and_absorbs_boundary_cavity() -> None:
    from condiffplan.postprocess import cleanup_vector_floorplan
    from condiffplan.schema import CoordFrame, VectorElement, VectorFloorplan

    cf = CoordFrame(center_x=5.0, center_y=5.0, scale=5.0)
    bnd = np.array([[-0.95, -0.95], [0.95, -0.95], [0.95, 0.95], [-0.95, 0.95]], dtype=np.float32)

    # Living occupies bottom half; bedroom occupies right-top; storage occupies left-top with a slanted corner
    # plus a dead-space cavity at [-0.95..-0.75, 0.0..0.95]
    living = np.array([[-0.95, -0.95], [0.95, -0.95], [0.95, 0.0], [-0.95, 0.0]], dtype=np.float32)
    bedroom = np.array([[0.0, 0.0], [0.95, 0.0], [0.95, 0.95], [0.0, 0.95]], dtype=np.float32)
    # Chamfered top-left corner + gap along x in [-0.95, -0.75]
    storage = np.array(
        [[-0.75, 0.0], [0.0, 0.0], [0.0, 0.95], [-0.55, 0.95], [-0.75, 0.75]],
        dtype=np.float32,
    )

    plan = VectorFloorplan(
        rooms=[
            VectorElement("living_0", "living", cf.denormalize(living), living, is_fixed=True),
            VectorElement("bedroom_0", "bedroom", cf.denormalize(bedroom), bedroom, is_fixed=False),
            VectorElement("storage_0", "storage", cf.denormalize(storage), storage, is_fixed=False),
        ],
        openings=[],
        boundary=VectorElement("boundary", "boundary", cf.denormalize(bnd), bnd, is_fixed=True),
        edges=[],
        coord_frame=cf,
    )

    cleaned = cleanup_vector_floorplan(plan)
    assert cleaned.boundary is not None
    # Fixed boundary and fixed living_0 remain untouched (0.0 drift)
    assert np.array_equal(cleaned.boundary.coords_norm, bnd)
    assert np.array_equal(cleaned.rooms[0].coords_norm, living)

    # Storage has no remaining diagonal edges
    st_pts = cleaned.rooms[2].coords_norm
    for i in range(len(st_pts)):
        j = (i + 1) % len(st_pts)
        dx = abs(float(st_pts[j, 0] - st_pts[i, 0]))
        dy = abs(float(st_pts[j, 1] - st_pts[i, 1]))
        assert min(dx, dy) < 1e-3, f"Found diagonal edge ({dx}, {dy})"

    # Cavity absorbed cleanly with zero overlap
    assert cleaned.metrics["occupancy_ratio"] > 0.995
    assert cleaned.metrics["overlap_ratio"] == pytest.approx(0.0, abs=1e-4)


def test_cleanup_grounds_doors_avoids_balcony_front_door_and_prunes_impossible_windows() -> None:
    from condiffplan.postprocess import cleanup_vector_floorplan
    from condiffplan.schema import ConnectionEdge, CoordFrame, VectorElement, VectorFloorplan

    cf = CoordFrame(center_x=5.0, center_y=5.0, scale=5.0)
    bnd = np.array([[-0.95, -0.95], [0.95, -0.95], [0.95, 0.95], [-0.95, 0.95]], dtype=np.float32)

    # Living on left [-0.95..0.0, -0.95..0.95], bedroom on top-right, storage on bottom-right,
    # interior bathroom completely surrounded (no exterior wall), balcony outside bottom of living
    living = np.array([[-0.95, -0.95], [0.0, -0.95], [0.0, 0.95], [-0.95, 0.95]], dtype=np.float32)
    bedroom = np.array([[0.0, 0.0], [0.95, 0.0], [0.95, 0.95], [0.0, 0.95]], dtype=np.float32)
    storage = np.array([[0.0, -0.95], [0.95, -0.95], [0.95, 0.0], [0.0, 0.0]], dtype=np.float32)
    balcony = np.array([[-0.95, -1.30], [0.0, -1.30], [0.0, -0.95], [-0.95, -0.95]], dtype=np.float32)

    # 1. Front door mistakenly placed on the bottom edge touching balcony (y = -0.95)
    bad_front_door = np.array(
        [[-0.60, -0.97], [-0.40, -0.97], [-0.40, -0.93], [-0.60, -0.93]], dtype=np.float32
    )
    # 2. Bedroom <-> storage door drifted far from their shared y=0.0 wall
    drifted_door = np.array(
        [[0.30, 0.40], [0.50, 0.40], [0.50, 0.44], [0.30, 0.44]], dtype=np.float32
    )
    # 3. Exterior window on bedroom drifted into the middle of the room
    drifted_window = np.array(
        [[0.40, 0.50], [0.60, 0.50], [0.60, 0.54], [0.40, 0.54]], dtype=np.float32
    )

    plan = VectorFloorplan(
        rooms=[
            VectorElement("living_0", "living", cf.denormalize(living), living, is_fixed=False),
            VectorElement("bedroom_0", "bedroom", cf.denormalize(bedroom), bedroom, is_fixed=False),
            VectorElement("storage_0", "storage", cf.denormalize(storage), storage, is_fixed=False),
            VectorElement("balcony_0", "balcony", cf.denormalize(balcony), balcony, is_fixed=False),
        ],
        openings=[
            VectorElement(
                "front_door_0",
                "front_door",
                cf.denormalize(bad_front_door),
                bad_front_door,
                is_fixed=False,
                connected_rooms=("living_0",),
            ),
            VectorElement(
                "door_0",
                "door",
                cf.denormalize(drifted_door),
                drifted_door,
                is_fixed=False,
                connected_rooms=("bedroom_0", "storage_0"),
            ),
            VectorElement(
                "window_0",
                "window",
                cf.denormalize(drifted_window),
                drifted_window,
                is_fixed=False,
                connected_rooms=("bedroom_0",),
            ),
        ],
        boundary=VectorElement("boundary", "boundary", cf.denormalize(bnd), bnd, is_fixed=True),
        edges=[
            ConnectionEdge("bedroom_0", "storage_0", "via_door"),
        ],
        coord_frame=cf,
    )

    cleaned = cleanup_vector_floorplan(plan)
    ops_by_id = {op.id: op for op in cleaned.openings}

    # Front door must be relocated away from the balcony wall (y = -0.95) onto a free exterior wall of living_0
    fd_c = ops_by_id["front_door_0"].coords_norm.mean(axis=0)
    assert abs(float(fd_c[1]) - (-0.95)) > 0.05

    # Door between bedroom_0 and storage_0 must be grounded onto their shared wall y = 0.0
    d_c = ops_by_id["door_0"].coords_norm.mean(axis=0)
    assert abs(float(d_c[1]) - 0.0) < 1e-3
    assert 0.0 < float(d_c[0]) < 0.95

    # Exterior window on bedroom_0 must lie on bedroom_0's exterior boundary (x=0.95 or y=0.95)
    w_c = ops_by_id["window_0"].coords_norm.mean(axis=0)
    assert min(abs(float(w_c[0]) - 0.95), abs(float(w_c[1]) - 0.95)) < 1e-3


def test_load_inference_graph_reserves_headroom_for_unfixed_balconies() -> None:
    spec = {
        "plan_id": "balcony_headroom_test",
        "boundary": {
            "is_fixed": True,
            "coords": [[0.0, 0.0], [12.0, 0.0], [12.0, 10.0], [0.0, 10.0]],
        },
        "nodes": [
            {"id": "living_0", "type": "living", "area_sqm": 60.0, "has_front_door": True},
            {"id": "bedroom_0", "type": "bedroom", "area_sqm": 50.0},
            {"id": "balcony_0", "type": "balcony", "area_sqm": 8.0},
        ],
        "edges": [
            {"source": "living_0", "target": "bedroom_0", "type": "via_door"},
            {"source": "living_0", "target": "balcony_0", "type": "via_door"},
        ],
    }
    g = load_inference_graph(spec)
    assert g.boundary is not None and g.boundary.coords is not None
    # Boundary sits inside [-0.78, 0.78] leaving >= 0.22 normalized exterior headroom for balconies
    assert float(np.max(np.abs(g.boundary.coords))) == pytest.approx(0.78, abs=1e-4)


def test_cleanup_rectifies_sliver_balcony_to_usable_depth_and_target_area() -> None:
    from shapely.geometry import Polygon
    from condiffplan.postprocess import cleanup_vector_floorplan
    from condiffplan.schema import ConnectionEdge, CoordFrame, VectorElement, VectorFloorplan

    # 10m x 8m boundary centered at (5, 4) with scale=6.5 (headroom outside boundary)
    cf = CoordFrame(center_x=5.0, center_y=4.0, scale=6.5)
    bnd_raw = np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 8.0], [0.0, 8.0]], dtype=np.float32)
    liv_raw = np.array([[0.0, 0.0], [5.0, 0.0], [5.0, 8.0], [0.0, 8.0]], dtype=np.float32)
    bed_raw = np.array([[5.0, 0.0], [10.0, 0.0], [10.0, 8.0], [5.0, 8.0]], dtype=np.float32)
    # Floating 0.30m-deep sliver balcony detached 0.15m below bedroom_0 (y in [-0.45, -0.15])
    sliver_balc_raw = np.array([[5.5, -0.45], [9.5, -0.45], [9.5, -0.15], [5.5, -0.15]], dtype=np.float32)

    plan = VectorFloorplan(
        rooms=[
            VectorElement("living_0", "living", liv_raw, cf.normalize(liv_raw), is_fixed=False),
            VectorElement("bedroom_0", "bedroom", bed_raw, cf.normalize(bed_raw), is_fixed=False),
            VectorElement("balcony_0", "balcony", sliver_balc_raw, cf.normalize(sliver_balc_raw), is_fixed=False),
        ],
        openings=[],
        boundary=VectorElement("boundary", "boundary", bnd_raw, cf.normalize(bnd_raw), is_fixed=True),
        edges=[ConnectionEdge("bedroom_0", "balcony_0", "via_door")],
        coord_frame=cf,
    )

    # Target area: 6.0 sqm out of 80.0 sqm boundary -> sqrt(6/80)
    cleaned = cleanup_vector_floorplan(
        plan, target_areas={"balcony_0": math.sqrt(6.0 / 80.0)}
    )
    balc = next(r for r in cleaned.rooms if r.id == "balcony_0")
    bpts = balc.coords
    depth = float(bpts[:, 1].max() - bpts[:, 1].min())
    area = float(Polygon(bpts).area)

    # Inner edge must snap flush to boundary y=0.0, depth must reach >= 1.25m, area close to 6.0 m²
    assert float(bpts[:, 1].max()) == pytest.approx(0.0, abs=1e-2)
    assert depth >= 1.25
    assert area == pytest.approx(6.0, rel=0.12)
    assert cleaned.metrics["overlap_ratio"] == pytest.approx(0.0, abs=1e-4)
    assert cleaned.metrics["usability_score"] > 0.90


def test_v2_schema_units_rect_boundary_unconstrained_net_area_and_site_roundtrip() -> None:
    from condiffplan.schema import FloorplanGraph

    # 1. Units in cm + wall_depth + neighbor boundary_edges (on CW polygon)
    spec_cm = {
        "schema_version": "2.0",
        "plan_id": "cm_rect_test",
        "units": "cm",
        "site": {
            "net_area_sqm": 92.0,
            "gross_area_sqm": 100.0,
            "wall_depth": {"exterior": 24.0, "interior": 12.0},
            "neighbor": {"sides": ["west"], "boundary_edges": [0]},
        },
        "boundary": {
            "is_fixed": True,
            "coords": [[1000.0, 800.0], [1000.0, 0.0], [0.0, 0.0], [0.0, 800.0]],  # CW, edge 0 is east wall x=10m
        },
        "nodes": [
            {"id": "living_0", "type": "living", "area_sqm": 50.0, "has_front_door": True},
            {"id": "bedroom_0", "type": "bedroom", "area_sqm": 26.0, "num_exterior_windows": 1},
        ],
        "edges": [{"source": "living_0", "target": "bedroom_0", "type": "via_door"}],
    }
    g = load_inference_graph(spec_cm)
    assert g.site is not None
    assert g.site.ext_wall_m == pytest.approx(0.24, abs=1e-4)
    assert g.site.int_wall_m == pytest.approx(0.12, abs=1e-4)
    assert g.site.net_area_sqm == pytest.approx(92.0, abs=1e-4)
    assert g.site.neighbor is not None
    assert g.site.neighbor.sides == ("west",)
    # Edge 0 from user's CW coords was resolved to an exact normalized segment along east wall x=10m
    assert len(g.site.neighbor.segments) == 1
    seg_raw = g.coord_frame.denormalize(g.site.neighbor.segments[0])
    assert float(seg_raw[0, 0]) == pytest.approx(10.0, abs=1e-3)
    assert float(seg_raw[1, 0]) == pytest.approx(10.0, abs=1e-3)

    # Round-trip FloorplanGraph to_dict / from_dict preserves site
    g2 = FloorplanGraph.from_dict(g.to_dict())
    assert g2.site is not None
    assert g2.site.ext_wall_m == pytest.approx(0.24, abs=1e-4)
    assert g2.site.neighbor is not None and g2.site.neighbor.sides == ("west",)

    # 2. Unconstrained plan using area_sqm via site.net_area_sqm (no boundary.coords!)
    spec_unconstrained = {
        "plan_id": "unconstrained_net_area_test",
        "site": {"net_area_sqm": 100.0, "wall_depth": 0.20},
        "boundary": {"is_fixed": False, "num_corners": 8},
        "nodes": [
            {"id": "living_0", "type": "living", "area_sqm": 49.0, "has_front_door": True},
            {"id": "bedroom_0", "type": "bedroom", "area_sqm": 25.0, "num_exterior_windows": 1},
        ],
        "edges": [{"source": "living_0", "target": "bedroom_0", "type": "via_door"}],
    }
    gu = load_inference_graph(spec_unconstrained)
    by_id = {n.id: n for n in gu.nodes}
    assert by_id["living_0"].target_area == pytest.approx(0.7, abs=1e-4)
    assert by_id["bedroom_0"].target_area == pytest.approx(0.5, abs=1e-4)
    assert gu.coord_frame.scale > 6.0  # Calibrated to ~10m x 10m plan rather than default


def test_neighbor_wall_grounding_and_mcs_candidate_selection() -> None:
    from condiffplan.postprocess import cleanup_vector_floorplan, select_best_candidate
    from condiffplan.schema import (
        ConnectionEdge,
        CoordFrame,
        NeighborSpec,
        SiteSpec,
        VectorElement,
        VectorFloorplan,
    )

    cf = CoordFrame(center_x=5.0, center_y=5.0, scale=5.263)
    bnd = np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]], dtype=np.float32)
    # Corner room touching BOTH west (x=0, BLOCKED) and south (y=0, OPEN)
    liv = np.array([[0.0, 0.0], [5.0, 0.0], [5.0, 10.0], [0.0, 10.0]], dtype=np.float32)
    bed = np.array([[5.0, 0.0], [10.0, 0.0], [10.0, 10.0], [5.0, 10.0]], dtype=np.float32)
    # Window initially predicted right on the blocked west wall (x=0.0, y=5.0)
    win_west = np.array([[-0.1, 4.2], [0.1, 4.2], [0.1, 5.8], [-0.1, 5.8]], dtype=np.float32)
    # Front door on west wall (allowed by default when block_front_door=False)
    fd_west = np.array([[-0.1, 2.0], [0.1, 2.0], [0.1, 3.0], [-0.1, 3.0]], dtype=np.float32)

    site_west_blocked = SiteSpec(
        ext_wall_m=0.22,
        int_wall_m=0.11,
        neighbor=NeighborSpec(sides=("west",), block_front_door=False, block_balconies=True),
    )

    plan = VectorFloorplan(
        rooms=[
            VectorElement("living_0", "living", liv, cf.normalize(liv), is_fixed=False),
            VectorElement("bedroom_0", "bedroom", bed, cf.normalize(bed), is_fixed=False),
        ],
        openings=[
            VectorElement("window_0", "window", win_west, cf.normalize(win_west), is_fixed=False, connected_rooms=("living_0",)),
            VectorElement("front_door_0", "front_door", fd_west, cf.normalize(fd_west), is_fixed=False, connected_rooms=("living_0",)),
        ],
        boundary=VectorElement("boundary", "boundary", bnd, cf.normalize(bnd), is_fixed=True),
        edges=[ConnectionEdge("living_0", "bedroom_0", "via_door")],
        coord_frame=cf,
        site=site_west_blocked,
    )

    cleaned = cleanup_vector_floorplan(plan)
    ops_by_id = {op.id: op for op in cleaned.openings}
    # Window MUST be relocated away from blocked west wall (x=0) onto open north (y=10) or south (y=0) wall
    wc = ops_by_id["window_0"].coords.mean(axis=0)
    assert float(wc[0]) > 0.5
    assert min(abs(float(wc[1]) - 0.0), abs(float(wc[1]) - 10.0)) < 0.2
    # Front door stays allowed on west wall because block_front_door=False
    assert "front_door_0" in ops_by_id
    assert cleaned.metrics["neighbor_violation_rate"] == pytest.approx(0.0, abs=1e-6)

    # MCS test: candidate with balcony on open SOUTH wall beats identical candidate with balcony on blocked WEST wall
    balc_south = np.array([[1.0, -2.0], [4.0, -2.0], [4.0, 0.0], [1.0, 0.0]], dtype=np.float32)
    balc_west = np.array([[-2.0, 3.0], [0.0, 3.0], [0.0, 6.0], [-2.0, 6.0]], dtype=np.float32)

    cand_good = VectorFloorplan(
        rooms=[
            VectorElement("living_0", "living", liv, cf.normalize(liv), is_fixed=True),
            VectorElement("bedroom_0", "bedroom", bed, cf.normalize(bed), is_fixed=True),
            VectorElement("balcony_0", "balcony", balc_south, cf.normalize(balc_south), is_fixed=True),
        ],
        openings=[],
        boundary=VectorElement("boundary", "boundary", bnd, cf.normalize(bnd), is_fixed=True),
        edges=[ConnectionEdge("living_0", "balcony_0", "via_door")],
        coord_frame=cf,
        plan_id="good",
        site=site_west_blocked,
    )
    cand_bad = VectorFloorplan(
        rooms=[
            VectorElement("living_0", "living", liv, cf.normalize(liv), is_fixed=True),
            VectorElement("bedroom_0", "bedroom", bed, cf.normalize(bed), is_fixed=True),
            VectorElement("balcony_0", "balcony", balc_west, cf.normalize(balc_west), is_fixed=True),
        ],
        openings=[],
        boundary=VectorElement("boundary", "boundary", bnd, cf.normalize(bnd), is_fixed=True),
        edges=[ConnectionEdge("living_0", "balcony_0", "via_door")],
        coord_frame=cf,
        plan_id="bad",
        site=site_west_blocked,
    )
    c_good = cleanup_vector_floorplan(cand_good)
    c_bad = cleanup_vector_floorplan(cand_bad)
    assert c_good.metrics["neighbor_violation_rate"] == 0.0
    assert c_bad.metrics["neighbor_violation_rate"] == 1.0
    assert select_best_candidate([c_bad, c_good]).plan_id == "good"


def test_site_wall_depth_propagates_to_dxf_ifc_and_viewer_3d(tmp_path: Path) -> None:
    from cad_export.loader import load_floorplan_json as load_cad_json
    from cad_export.writer import DxfExportConfig, convert_json_to_dxf
    from condiffplan.export import to_geojson, to_json_file, to_shapely_dict
    from condiffplan.schema import (
        ConnectionEdge,
        CoordFrame,
        SiteSpec,
        VectorElement,
        VectorFloorplan,
    )
    from ifc_export.builder import IfcExportConfig, build_ifc_model
    from ifc_export.loader import load_floorplan_json as load_ifc_json
    from viewer_3d.model import extract_site_wall_thickness

    cf = CoordFrame(center_x=5.0, center_y=4.0, scale=5.263)
    bnd = np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 8.0], [0.0, 8.0]], dtype=np.float32)
    liv = np.array([[0.0, 0.0], [6.0, 0.0], [6.0, 8.0], [0.0, 8.0]], dtype=np.float32)
    bed = np.array([[6.0, 0.0], [10.0, 0.0], [10.0, 8.0], [6.0, 8.0]], dtype=np.float32)
    plan = VectorFloorplan(
        rooms=[
            VectorElement("living_0", "living", liv, cf.normalize(liv), is_fixed=True),
            VectorElement("bedroom_0", "bedroom", bed, cf.normalize(bed), is_fixed=True),
        ],
        openings=[],
        boundary=VectorElement("boundary", "boundary", bnd, cf.normalize(bnd), is_fixed=True),
        edges=[ConnectionEdge("living_0", "bedroom_0", "via_door")],
        coord_frame=cf,
        plan_id="wall_depth_prop",
        site=SiteSpec(ext_wall_m=0.24, int_wall_m=0.12, net_area_sqm=80.0),
    )

    json_path = to_json_file(plan, tmp_path / "plan.json")
    raw = json.loads(json_path.read_text(encoding="utf-8"))
    assert raw["site"]["ext_wall_m"] == pytest.approx(0.24)
    assert raw["site"]["int_wall_m"] == pytest.approx(0.12)

    # GeoJSON and Shapely dict propagate site / wall_depth
    gj = to_geojson(plan)
    assert gj["properties"]["site"]["ext_wall_m"] == pytest.approx(0.24)
    assert to_shapely_dict(plan)["wall_depth"] == pytest.approx(0.24)

    # CAD DXF loader & writer pick up 0.24 / 0.12 automatically
    cad_plan = load_cad_json(json_path)
    assert cad_plan.ext_wall_m == pytest.approx(0.24)
    assert cad_plan.int_wall_m == pytest.approx(0.12)
    dxf_out = convert_json_to_dxf(json_path, tmp_path / "plan.dxf", config=DxfExportConfig())
    assert dxf_out.exists()

    # IFC4 loader & builder pick up 0.24 / 0.12 automatically (reflected in IfcWallType names!)
    bim_plan = load_ifc_json(json_path)
    assert bim_plan.ext_wall_m == pytest.approx(0.24)
    assert bim_plan.int_wall_m == pytest.approx(0.12)
    ifc_model = build_ifc_model(bim_plan, config=IfcExportConfig())
    wall_type_names = {wt.Name for wt in ifc_model.by_type("IfcWallType")}
    assert "EXT-WALL-240" in wall_type_names
    assert "INT-WALL-120" in wall_type_names

    # Viewer 3D helper extracts wall thickness directly from raw JSON
    assert extract_site_wall_thickness(raw) == (pytest.approx(0.24), pytest.approx(0.12))


def test_consistent_architectural_door_and_window_widths_across_plan_scales() -> None:
    from condiffplan.postprocess import cleanup_vector_floorplan
    from condiffplan.schema import (
        ConnectionEdge,
        CoordFrame,
        SiteSpec,
        VectorElement,
        VectorFloorplan,
    )

    # Large luxury-scale plan (20m x 12m, scale=11.0m) where old normalized clipping produced
    # ~2.0m interior doors and ~3.2m bathroom windows.
    cf = CoordFrame(center_x=10.0, center_y=6.0, scale=11.0)
    bnd = np.array([[0.0, 0.0], [20.0, 0.0], [20.0, 12.0], [0.0, 12.0]], dtype=np.float32)
    liv = np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 12.0], [0.0, 12.0]], dtype=np.float32)
    bed1 = np.array([[10.0, 0.0], [16.0, 0.0], [16.0, 6.0], [10.0, 6.0]], dtype=np.float32)
    bed2 = np.array([[10.0, 6.0], [16.0, 6.0], [16.0, 12.0], [10.0, 12.0]], dtype=np.float32)
    bath = np.array([[16.0, 0.0], [20.0, 0.0], [20.0, 6.0], [16.0, 6.0]], dtype=np.float32)
    stor = np.array([[16.0, 6.0], [20.0, 6.0], [20.0, 12.0], [16.0, 12.0]], dtype=np.float32)

    def _rect(cx: float, cy: float, w: float, h: float) -> np.ndarray:
        return np.array(
            [[cx - w / 2, cy - h / 2], [cx + w / 2, cy - h / 2], [cx + w / 2, cy + h / 2], [cx - w / 2, cy + h / 2]],
            dtype=np.float32,
        )

    def _op_span_m(el: VectorElement) -> float:
        pts = el.coords
        return float(max(pts[:, 0].max() - pts[:, 0].min(), pts[:, 1].max() - pts[:, 1].min()))

    # Deliberately noisy predicted widths: tiny 0.25m door, giant 2.8m door, giant 3.8m bath window, tiny 0.2m living window
    openings = [
        VectorElement("fd_0", "front_door", _rect(5.0, 0.0, 2.5, 0.2), cf.normalize(_rect(5.0, 0.0, 2.5, 0.2)), False, ("living_0",)),
        VectorElement("d_bed1", "door", _rect(10.0, 3.0, 0.2, 0.25), cf.normalize(_rect(10.0, 3.0, 0.2, 0.25)), False, ("living_0", "bedroom_0")),
        VectorElement("d_bed2", "door", _rect(10.0, 9.0, 0.2, 2.80), cf.normalize(_rect(10.0, 9.0, 0.2, 2.80)), False, ("living_0", "bedroom_1")),
        VectorElement("d_bath", "door", _rect(16.0, 3.0, 0.2, 2.40), cf.normalize(_rect(16.0, 3.0, 0.2, 2.40)), False, ("bedroom_0", "bathroom_0")),
        VectorElement("d_stor", "door", _rect(16.0, 9.0, 0.2, 0.30), cf.normalize(_rect(16.0, 9.0, 0.2, 0.30)), False, ("bedroom_1", "storage_0")),
        VectorElement("w_liv", "window", _rect(5.0, 12.0, 0.20, 0.2), cf.normalize(_rect(5.0, 12.0, 0.20, 0.2)), False, ("living_0",)),
        VectorElement("w_bed", "window", _rect(13.0, 0.0, 4.50, 0.2), cf.normalize(_rect(13.0, 0.0, 4.50, 0.2)), False, ("bedroom_0",)),
        VectorElement("w_bath", "window", _rect(18.0, 0.0, 3.80, 0.2), cf.normalize(_rect(18.0, 0.0, 3.80, 0.2)), False, ("bathroom_0",)),
    ]

    plan = VectorFloorplan(
        rooms=[
            VectorElement("living_0", "living", liv, cf.normalize(liv), is_fixed=True),
            VectorElement("bedroom_0", "bedroom", bed1, cf.normalize(bed1), is_fixed=True),
            VectorElement("bedroom_1", "bedroom", bed2, cf.normalize(bed2), is_fixed=True),
            VectorElement("bathroom_0", "bathroom", bath, cf.normalize(bath), is_fixed=True),
            VectorElement("storage_0", "storage", stor, cf.normalize(stor), is_fixed=True),
        ],
        openings=openings,
        boundary=VectorElement("boundary", "boundary", bnd, cf.normalize(bnd), is_fixed=True),
        edges=[
            ConnectionEdge("living_0", "bedroom_0", "via_door"),
            ConnectionEdge("living_0", "bedroom_1", "via_door"),
            ConnectionEdge("bedroom_0", "bathroom_0", "via_door"),
            ConnectionEdge("bedroom_1", "storage_0", "via_door"),
        ],
        coord_frame=cf,
        site=SiteSpec(ext_wall_m=0.22, int_wall_m=0.10),
    )

    cleaned = cleanup_vector_floorplan(plan)
    ops = {o.id: o for o in cleaned.openings}

    # Exact consistent door standards
    assert _op_span_m(ops["fd_0"]) == pytest.approx(1.00, abs=0.02)
    assert _op_span_m(ops["d_bed1"]) == pytest.approx(0.90, abs=0.02)
    assert _op_span_m(ops["d_bed2"]) == pytest.approx(0.90, abs=0.02)
    assert _op_span_m(ops["d_bath"]) == pytest.approx(0.80, abs=0.02)
    assert _op_span_m(ops["d_stor"]) == pytest.approx(0.80, abs=0.02)

    # Sensible room-type-aware window widths (no 0.2m living slits or 3.8m bathroom windows)
    assert 1.40 <= _op_span_m(ops["w_liv"]) <= 2.40
    assert 1.10 <= _op_span_m(ops["w_bed"]) <= 1.80
    assert 0.60 <= _op_span_m(ops["w_bath"]) <= 0.90


def test_slim_blocky_corridors_to_tube_or_lshape_preserving_doors_and_fixed() -> None:
    from shapely.geometry import Polygon

    from condiffplan.postprocess import (
        _corridor_max_passage_width,
        cleanup_vector_floorplan,
        compute_layout_metrics,
    )
    from condiffplan.schema import (
        ConnectionEdge,
        CoordFrame,
        VectorElement,
        VectorFloorplan,
    )

    cf = CoordFrame(center_x=6.0, center_y=5.0, scale=7.0)
    bnd = np.array([[0.0, 0.0], [12.0, 0.0], [12.0, 10.0], [0.0, 10.0]], dtype=np.float32)

    def _box(x0: float, y0: float, x1: float, y1: float) -> np.ndarray:
        return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.float32)

    def _mk(eid: str, etype: str, pts: np.ndarray, is_fixed: bool = False, conn=()):
        return VectorElement(eid, etype, pts, cf.normalize(pts), is_fixed=is_fixed, connected_rooms=tuple(conn))

    # Case 1: Giant blocky 4.0m x 4.0m corridor (16 m2) surrounded by living (W), bedroom_0/1 (N),
    # bedroom_2 (E), and bathroom_0/bedroom_3 (S). Should slim to a realistic ~1.4m tube or L-shape!
    rooms_tube = [
        _mk("living_0", "living", _box(0.0, 0.0, 4.0, 10.0)),
        _mk("corridor_0", "corridor", _box(4.0, 3.0, 8.0, 7.0)),
        _mk("bedroom_0", "bedroom", _box(4.0, 7.0, 8.0, 10.0)),
        _mk("bedroom_1", "bedroom", _box(8.0, 3.0, 12.0, 10.0)),
        _mk("bedroom_2", "bedroom", _box(4.0, 0.0, 8.0, 3.0)),
        _mk("bathroom_0", "bathroom", _box(8.0, 0.0, 12.0, 3.0)),
    ]
    openings_tube = [
        _mk("d0", "door", _box(5.5, 6.9, 6.4, 7.1), conn=("corridor_0", "bedroom_0")),
        _mk("d1", "door", _box(7.9, 4.5, 8.1, 5.4), conn=("corridor_0", "bedroom_1")),
        _mk("d2", "door", _box(5.5, 2.9, 6.4, 3.1), conn=("corridor_0", "bedroom_2")),
    ]
    edges_tube = [
        ConnectionEdge("living_0", "corridor_0", "adjacency"),
        ConnectionEdge("corridor_0", "bedroom_0", "via_door"),
        ConnectionEdge("corridor_0", "bedroom_1", "via_door"),
        ConnectionEdge("corridor_0", "bedroom_2", "via_door"),
    ]
    plan_fat = VectorFloorplan(
        rooms=rooms_tube,
        openings=openings_tube,
        boundary=_mk("boundary", "boundary", bnd, is_fixed=True),
        edges=edges_tube,
        coord_frame=cf,
        plan_id="fat_corr",
    )

    cleaned_slim = cleanup_vector_floorplan(plan_fat, slim_corridors=True)
    cleaned_noslim = cleanup_vector_floorplan(plan_fat, slim_corridors=False)

    corr_after = next(r for r in cleaned_slim.rooms if r.id == "corridor_0")
    corr_poly = Polygon(corr_after.coords)
    pw_after = _corridor_max_passage_width(corr_poly)
    assert pw_after <= 1.70, f"Expected slim corridor (<= 1.70m passage width), got {pw_after:.2f}m"
    assert corr_poly.area < 10.0  # significantly down from 16.0 m2
    assert cleaned_slim.metrics["occupancy_ratio"] == pytest.approx(1.0, abs=1e-3)
    assert cleaned_slim.metrics["overlap_ratio"] < 1e-4
    assert cleaned_slim.metrics["door_grounded_rate"] == pytest.approx(1.0)
    assert cleaned_slim.metrics["edge_recall"] == pytest.approx(1.0)
    # Slim corridor should score higher than blocky square corridor in MCS
    m_slim = compute_layout_metrics(cleaned_slim)
    m_fat = compute_layout_metrics(cleaned_noslim)
    assert m_slim["selection_score"] > m_fat["selection_score"]

    # Case 2: Fixed corridor must stay at strictly 0.0 drift
    rooms_fixed_corr = [
        _mk("corridor_0", "corridor", _box(4.0, 3.0, 8.0, 7.0), is_fixed=True) if r.id == "corridor_0" else r
        for r in rooms_tube
    ]
    plan_fixed = VectorFloorplan(
        rooms=rooms_fixed_corr,
        openings=openings_tube,
        boundary=_mk("boundary", "boundary", bnd, is_fixed=True),
        edges=edges_tube,
        coord_frame=cf,
        plan_id="fixed_corr",
    )
    cleaned_fixed = cleanup_vector_floorplan(plan_fixed, slim_corridors=True)
    c_fix_after = next(r for r in cleaned_fixed.rooms if r.id == "corridor_0")
    assert np.allclose(c_fix_after.coords, _box(4.0, 3.0, 8.0, 7.0), atol=1e-5)


def test_postprocess_edge_cases_buried_balcony_neighbor_and_unconstrained_front_door() -> None:
    from shapely.geometry import Polygon

    from condiffplan.postprocess import cleanup_vector_floorplan
    from condiffplan.schema import (
        ConnectionEdge,
        CoordFrame,
        NeighborSpec,
        SiteSpec,
        VectorElement,
        VectorFloorplan,
    )

    def _box(x0: float, y0: float, x1: float, y1: float) -> np.ndarray:
        return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.float32)

    # 1. Buried unfixed balcony overlapping living_0 + west/east neighbor party walls blocking balconies
    cf = CoordFrame(center_x=5.0, center_y=4.0, scale=5.5)
    bnd = _box(0.0, 0.0, 10.0, 8.0)
    liv = _box(0.0, 0.0, 6.0, 8.0)
    bed = _box(6.0, 0.0, 10.0, 8.0)
    # Balcony mistakenly buried inside living_0 near the blocked west wall!
    buried_balc = _box(0.2, 2.0, 2.0, 5.5)
    b_door = _box(0.0, 3.0, 0.2, 4.4)

    plan_balc = VectorFloorplan(
        rooms=[
            VectorElement("living_0", "living", liv, cf.normalize(liv), is_fixed=True),
            VectorElement("bedroom_0", "bedroom", bed, cf.normalize(bed), is_fixed=True),
            VectorElement("balcony_0", "balcony", buried_balc, cf.normalize(buried_balc), is_fixed=False),
        ],
        openings=[
            VectorElement("d_balc", "door", b_door, cf.normalize(b_door), is_fixed=False, connected_rooms=("living_0", "balcony_0")),
        ],
        boundary=VectorElement("boundary", "boundary", bnd, cf.normalize(bnd), is_fixed=True),
        edges=[
            ConnectionEdge("living_0", "bedroom_0", "via_door"),
            ConnectionEdge("living_0", "balcony_0", "via_door"),
        ],
        coord_frame=cf,
        site=SiteSpec(neighbor=NeighborSpec(sides=("west", "east"), block_balconies=True)),
    )
    cleaned_balc = cleanup_vector_floorplan(plan_balc)
    balc_el = next(r for r in cleaned_balc.rooms if r.id == "balcony_0")
    # Must no longer overlap living_0 AND must avoid blocked west/east party walls!
    assert Polygon(balc_el.coords).intersection(Polygon(liv)).area < 1e-3
    assert cleaned_balc.metrics["overlap_ratio"] < 1e-4
    assert cleaned_balc.metrics["neighbor_violation_rate"] == 0.0

    # 2. Unconstrained plan (boundary=None) where rooms extend beyond normalized +/-1.0:
    #    front_door must land on an exterior wall (not interior shared wall) and never clip to [-1, 1].
    cf_u = CoordFrame(center_x=0.0, center_y=0.0, scale=5.0)
    foyer = _box(0.0, 0.0, 3.0, 4.0)
    living = _box(3.0, 0.0, 9.0, 4.0)  # x=9.0 -> x_norm=+1.8 (> 1.0!)
    # Place predicted front_door right on the INTERIOR shared wall (x=3.0) between foyer and living
    bad_fd = _box(2.9, 1.5, 3.1, 2.5)
    far_win = _box(8.9, 1.0, 9.1, 2.8)
    plan_u = VectorFloorplan(
        rooms=[
            VectorElement("foyer_0", "foyer", foyer, cf_u.normalize(foyer), is_fixed=False),
            VectorElement("living_0", "living", living, cf_u.normalize(living), is_fixed=False),
        ],
        openings=[
            VectorElement("fd_0", "front_door", bad_fd, cf_u.normalize(bad_fd), is_fixed=False, connected_rooms=("foyer_0",)),
            VectorElement("w_0", "window", far_win, cf_u.normalize(far_win), is_fixed=False, connected_rooms=("living_0",)),
        ],
        boundary=None,
        edges=[ConnectionEdge("foyer_0", "living_0", "adjacency")],
        coord_frame=cf_u,
    )
    cleaned_u = cleanup_vector_floorplan(plan_u)
    ops_u = {o.id: o for o in cleaned_u.openings}
    fd_cx = float(ops_u["fd_0"].coords[:, 0].mean())
    # Front door must NOT sit on interior wall x=3.0 (should move to exterior y=0, y=4, or x=0)
    assert abs(fd_cx - 3.0) > 0.25
    # Window at x=9.0 (x_norm=1.8) must NOT be clipped back to x=5.0 (x_norm=1.0)!
    assert float(ops_u["w_0"].coords[:, 0].mean()) == pytest.approx(9.0, abs=0.05)




