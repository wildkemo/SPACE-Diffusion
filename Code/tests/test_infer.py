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
    json_files = sorted(INFERENCE_INPUTS_DIR.glob("*.json"))
    assert len(json_files) >= 6

    for fp in json_files:
        g = load_inference_graph(fp)
        g.validate()
        assert g.coords_are_normalized is True
        if g.boundary is not None and g.boundary.coords is not None:
            assert np.all(np.isfinite(g.boundary.coords))
            assert np.max(np.abs(g.boundary.coords)) <= 1.0 + 1e-4
            assert _signed_area(g.boundary.coords) > 0.0
        for n in g.nodes:
            if n.coords is not None:
                assert np.all(np.isfinite(n.coords))
                assert np.max(np.abs(n.coords)) <= 1.0 + 1e-4
                assert _signed_area(n.coords) > 0.0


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
        save_grid=True,
    )

    assert len(results) == 1
    res = results[0]
    assert res["metrics"]["fixed_corner_drift"] == 0.0
    for key in ("json", "svg", "png", "geojson", "grid"):
        assert Path(res["outputs"][key]).exists(), f"Missing output {key}"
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
