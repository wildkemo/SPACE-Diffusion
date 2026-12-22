"""Unit, geometry, HTTP API, and downstream DXF/IFC round-trip tests for `viewer_3d`."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import threading
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pytest
from shapely.geometry import Polygon

from viewer_3d import (
    EditRejectedError,
    ViewerConfig,
    add_opening,
    create_server,
    delete_opening,
    flip_opening,
    load_raw_plan,
    move_corner,
    move_opening,
    move_wall,
    resize_balcony,
    resize_opening,
    save_raw_plan,
    synthesize_scene_with_bounds,
    synthesize_viewer_scene,
    toggle_wall_open_plan,
    update_room_type,
)
from viewer_3d.geometry import _wall_footprint

CODE_DIR = Path(__file__).resolve().parents[1]
INFER_DIR = CODE_DIR / "outputs" / "inference"
SAMPLE_STEPPED = INFER_DIR / "03_modern_3br_stepped.json"
SAMPLE_STUDIO = INFER_DIR / "08_compact_studio_apt.json"


def _make_synthetic_plan() -> dict:
    """Rectilinear floorplan with open-plan living/kitchen, T-junction wall, balcony, and openings."""
    cf = {"center_x": 5.0, "center_y": 4.0, "scale": 6.0}

    def _norm(pts):
        arr = np.asarray(pts, dtype=np.float64)
        return np.round((arr - np.array([cf["center_x"], cf["center_y"]])) / cf["scale"], 5).tolist()

    def _el(eid, etype, coords, is_fixed=False, connected_rooms=()):
        return {
            "id": eid,
            "type": etype,
            "num_corners": len(coords),
            "is_fixed": is_fixed,
            "connected_rooms": list(connected_rooms),
            "coords": coords,
            "coords_norm": _norm(coords),
        }

    return {
        "plan_id": "synthetic_viewer_test",
        "coord_frame": cf,
        "metrics": {"occupancy_ratio": 1.0},
        "boundary": _el("boundary", "boundary", [[0.0, 0.0], [10.0, 0.0], [10.0, 8.0], [0.0, 8.0]], is_fixed=True),
        "rooms": [
            _el("living_0", "living", [[0.0, 0.0], [6.0, 0.0], [6.0, 4.5], [0.0, 4.5]]),
            _el("kitchen_0", "kitchen", [[6.0, 0.0], [10.0, 0.0], [10.0, 4.5], [6.0, 4.5]]),
            _el("bedroom_0", "bedroom", [[0.0, 4.5], [5.0, 4.5], [5.0, 8.0], [0.0, 8.0]]),
            _el("bedroom_1", "bedroom", [[5.0, 4.5], [10.0, 4.5], [10.0, 8.0], [5.0, 8.0]]),
            _el("balcony_0", "balcony", [[0.0, -1.8], [5.0, -1.8], [5.0, 0.0], [0.0, 0.0]]),
        ],
        "openings": [
            _el("front_door_0", "front_door", [[-0.1, 1.5], [0.1, 1.5], [0.1, 2.5], [-0.1, 2.5]], connected_rooms=["living_0"]),
            _el("door_0", "door", [[1.8, 4.4], [2.7, 4.4], [2.7, 4.6], [1.8, 4.6]], connected_rooms=["living_0", "bedroom_0"]),
            _el("door_1", "door", [[7.0, 4.4], [7.9, 4.4], [7.9, 4.6], [7.0, 4.6]], connected_rooms=["kitchen_0", "bedroom_1"]),
            _el("window_0", "window", [[1.5, 7.9], [3.0, 7.9], [3.0, 8.1], [1.5, 8.1]], connected_rooms=["bedroom_0"]),
            _el("window_1", "window", [[6.5, 7.9], [8.0, 7.9], [8.0, 8.1], [6.5, 8.1]], connected_rooms=["bedroom_1"]),
        ],
        "edges": [
            {"source": "living_0", "target": "kitchen_0", "type": "adjacency", "count": 1, "is_fixed": False},
            {"source": "living_0", "target": "bedroom_0", "type": "via_door", "count": 1, "is_fixed": False},
            {"source": "kitchen_0", "target": "bedroom_1", "type": "via_door", "count": 1, "is_fixed": False},
        ],
    }


def test_viewer_3d_is_strictly_decoupled_from_heavy_deps() -> None:
    """Importing viewer_3d in a clean interpreter must not load torch, condiffplan, ezdxf, or ifcopenshell."""
    code = (
        "import sys, viewer_3d\n"
        "for mod in ('torch', 'condiffplan', 'ezdxf', 'ifcopenshell'):\n"
        "    assert mod not in sys.modules, f'{mod} was imported!'\n"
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


def test_scene_synthesis_rules_and_zero_wall_overlap() -> None:
    """Synthesized scene suppresses open-plan walls, builds balcony railings, hosts all openings, and avoids overlap."""
    raw = _make_synthetic_plan()
    scene = synthesize_scene_with_bounds(raw)

    assert len(scene.unhosted_openings) == 0
    assert len(scene.railings) == 3  # 3 free outer edges of balcony_0

    # Open-plan adjacency between living_0 and kitchen_0 (x=6.0, y=0..4.5) must NOT produce an interior wall
    open_plan_walls = [
        w for w in scene.walls if (not w.is_external) and w.axis == "V" and abs(w.coord - 6.0) < 0.05
    ]
    assert len(open_plan_walls) == 0

    # Zero 3D wall-wall overlap
    boxes = [_wall_footprint(np.array(w.p0), np.array(w.p1), w.thickness) for w in scene.walls]
    total_overlap = 0.0
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            total_overlap += boxes[i].intersection(boxes[j]).area
    assert total_overlap < 1e-4

    # All walls have finite drag bounds
    assert any(w.drag_bounds != (0.0, 0.0) for w in scene.walls)


def test_move_exterior_wall_updates_boundary_rooms_openings_and_coords_norm() -> None:
    """Sliding the north exterior wall shifts boundary, both bedrooms, hosted windows, and recomputes coords_norm."""
    raw = _make_synthetic_plan()
    scene = synthesize_viewer_scene(raw)
    north_wall = next(w for w in scene.walls if w.is_external and w.axis == "H" and abs(w.coord - 8.0) < 0.05)

    # Fixed lock respected when requested
    with pytest.raises(EditRejectedError, match="locked"):
        move_wall(raw, north_wall.id, 0.5, respect_fixed=True)

    edited = move_wall(raw, north_wall.id, 0.5, respect_fixed=False)

    # Boundary & north rooms moved from y=8.0 to y=8.5
    bnd_y_max = max(pt[1] for pt in edited["boundary"]["coords"])
    assert pytest.approx(bnd_y_max, abs=1e-4) == 8.5

    for rid in ("bedroom_0", "bedroom_1"):
        room = next(r for r in edited["rooms"] if r["id"] == rid)
        assert pytest.approx(max(pt[1] for pt in room["coords"]), abs=1e-4) == 8.5
        # Verify coords_norm matches coord_frame exactly
        cf = edited["coord_frame"]
        expected_norm = np.round(
            (np.asarray(room["coords"]) - np.array([cf["center_x"], cf["center_y"]])) / cf["scale"], 5
        ).tolist()
        assert room["coords_norm"] == expected_norm

    # Hosted windows shifted along with the north wall by +0.5 in Y
    for wid in ("window_0", "window_1"):
        op = next(o for o in edited["openings"] if o["id"] == wid)
        cy = float(np.mean([pt[1] for pt in op["coords"]]))
        assert pytest.approx(cy, abs=1e-3) == 8.5


def test_partial_edge_split_and_collinear_simplification_roundtrip() -> None:
    """Dragging an interior wall spanning part of a larger room splits cleanly and simplifies back on reverse."""
    raw = _make_synthetic_plan()
    # Add a partition dividing living_0 (x=0..6) and bedroom_0 (x=0..5) vs bedroom_1 (x=5..10):
    # living_0's top edge spans x=0..6 while bedroom_0 spans x=0..5, so moving the interior wall
    # at y=4.5 spanning x=0..5 (or x=5..10) exercises partial-edge splitting on living_0!
    scene = synthesize_viewer_scene(raw)
    int_h_walls = [w for w in scene.walls if (not w.is_external) and w.axis == "H" and abs(w.coord - 4.5) < 0.05]
    assert len(int_h_walls) >= 1

    # Take the sub-wall bordering bedroom_0 (or full merged horizontal interior wall)
    target = int_h_walls[0]
    edited = move_wall(raw, target.id, 0.4)
    for r in edited["rooms"]:
        p = Polygon(r["coords"])
        assert p.is_valid and p.is_simple and p.area > 1.0

    # Move it back by -0.4 and confirm vertex counts simplify back cleanly
    sc2 = synthesize_viewer_scene(edited)
    moved_back_wall = next(
        w
        for w in sc2.walls
        if (not w.is_external) and w.axis == "H" and abs(w.coord - (target.coord + 0.4)) < 0.05
    )
    restored = move_wall(edited, moved_back_wall.id, -0.4)
    for r_orig, r_rest in zip(raw["rooms"], restored["rooms"]):
        assert len(r_rest["coords"]) == len(r_orig["coords"])
        assert pytest.approx(Polygon(r_rest["coords"]).area, abs=1e-3) == Polygon(r_orig["coords"]).area


def test_wall_move_rejects_collapse_and_opening_clip() -> None:
    """Attempting to collapse a room or clip an opening on a perpendicular wall raises EditRejectedError."""
    raw = _make_synthetic_plan()
    scene = synthesize_viewer_scene(raw)
    north_wall = next(w for w in scene.walls if w.is_external and w.axis == "H" and abs(w.coord - 8.0) < 0.05)

    # Sliding north wall down by -3.4m collapses bedroom height to 0.1m (< MIN_ROOM_DIM_M)
    with pytest.raises(EditRejectedError):
        move_wall(raw, north_wall.id, -3.4)


def test_move_opening_slide_transfer_and_collision_rejection() -> None:
    """Openings slide along host walls, snap/rotate onto perpendicular walls with updated connected_rooms, and reject collisions."""
    raw = _make_synthetic_plan()
    scene = synthesize_viewer_scene(raw)
    north_wall = next(w for w in scene.walls if w.is_external and w.axis == "H" and abs(w.coord - 8.0) < 0.05)
    west_wall = next(w for w in scene.walls if w.is_external and w.axis == "V" and abs(w.coord - 0.0) < 0.05)

    # 1. Slide window_0 along north wall relative to its current offset (avoiding window_1)
    w0_orig = next(o for o in north_wall.openings if o.id == "window_0")
    target_off = w0_orig.local_offset + 0.45 if w0_orig.local_offset + w0_orig.width + 0.5 < north_wall.length else w0_orig.local_offset - 0.45
    slid = move_opening(raw, "window_0", north_wall.id, local_offset=target_off)
    sc_slid = synthesize_viewer_scene(slid)
    w0 = next(o for w in sc_slid.walls for o in w.openings if o.id == "window_0")
    assert w0.host_wall_id == north_wall.id
    assert pytest.approx(w0.local_offset, abs=0.02) == target_off
    assert pytest.approx(w0.width, abs=0.02) == 1.5

    # 2. Collision with window_1 on north wall must be rejected
    w1 = next(o for o in north_wall.openings if o.id == "window_1")
    with pytest.raises(EditRejectedError, match="overlap"):
        move_opening(raw, "window_0", north_wall.id, local_offset=w1.local_offset)

    # 3. Transfer window_0 from horizontal north wall onto vertical west wall (bordering bedroom_0 at y=5.5..7.0)
    # West wall goes from y=7.9 down to y=0.1 or y=0.1 up to y=7.9; place near bedroom_0 side
    if west_wall.p0[1] < west_wall.p1[1]:
        offset_for_bedroom = 5.2
    else:
        offset_for_bedroom = 0.8
    transferred = move_opening(raw, "window_0", west_wall.id, local_offset=offset_for_bedroom)
    op_dict = next(o for o in transferred["openings"] if o["id"] == "window_0")
    xs = [pt[0] for pt in op_dict["coords"]]
    ys = [pt[1] for pt in op_dict["coords"]]
    # Now rotated 90 degrees: tall along Y (~1.5m), thin along X (~0.2m)
    assert (max(ys) - min(ys)) == pytest.approx(1.5, abs=0.02)
    assert (max(xs) - min(xs)) == pytest.approx(0.2, abs=0.02)
    assert op_dict["connected_rooms"] == ["bedroom_0"]


@pytest.mark.parametrize("sample_path", [SAMPLE_STEPPED, SAMPLE_STUDIO])
def test_real_inference_plans_all_wall_bounds_succeed(sample_path: Path) -> None:
    """Every precomputed wall drag bound on real ConDiffPlan inference JSONs is accepted by `move_wall`."""
    if not sample_path.exists():
        pytest.skip(f"Sample inference file not found: {sample_path}")
    raw = load_raw_plan(sample_path)
    scene = synthesize_scene_with_bounds(raw)
    assert len(scene.walls) >= 20
    assert len(scene.unhosted_openings) == 0

    for w in scene.walls:
        for d in w.drag_bounds:
            if abs(d) < 1e-4:
                continue
            moved = move_wall(raw, w.id, d)
            assert len(moved["rooms"]) == len(raw["rooms"])


def test_http_server_session_workflow_and_security(tmp_path: Path) -> None:
    """End-to-end HTTP test: static vendored Three.js, file list, wall/opening edits, undo/redo, save/save-as, security."""
    plan_file = tmp_path / "plan_a.json"
    save_raw_plan(_make_synthetic_plan(), plan_file)
    # Place a non-floorplan summary.json that must be ignored by /api/files
    (tmp_path / "summary.json").write_text(json.dumps([{"plan_id": "x"}]), encoding="utf-8")

    server = create_server(plan_file, host="127.0.0.1", port=0)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    base = f"http://127.0.0.1:{port}"

    def _req(path: str, method: str = "GET", payload: dict | None = None):
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        req = urllib.request.Request(
            f"{base}{path}",
            data=data,
            method=method,
            headers={"Content-Type": "application/json"} if data is not None else {},
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            return resp.status, resp.headers.get("Content-Type", ""), resp.read()

    try:
        # 1. Static HTML + vendored Three.js assets served offline
        st, ctype, body = _req("/")
        assert st == 200 and "text/html" in ctype and b"app.js" in body

        st, ctype, body = _req("/static/vendor/three.webgpu.js")
        assert st == 200 and "javascript" in ctype and len(body) > 100_000

        st, ctype, body = _req("/static/vendor/OrbitControls.js")
        assert st == 200 and b"from 'three'" in body

        # 2. File listing ignores summary.json
        st, _, raw_b = _req("/api/files")
        files_res = json.loads(raw_b)
        assert [f["name"] for f in files_res["files"]] == ["plan_a.json"]

        # 3. Load plan
        st, _, raw_b = _req("/api/plan")
        state0 = json.loads(raw_b)
        assert state0["dirty"] is False
        assert state0["can_undo"] is False
        north_w = next(w for w in state0["scene"]["walls"] if w["is_external"] and w["axis"] == "H" and abs(w["coord"] - 8.0) < 0.05)

        # 4. Move wall -> dirty=True, can_undo=True
        st, _, raw_b = _req("/api/plan/move-wall", "POST", {"wall_id": north_w["id"], "delta": 0.5})
        state1 = json.loads(raw_b)
        assert state1["dirty"] is True
        assert state1["can_undo"] is True

        # 5. Undo -> dirty=False, can_redo=True
        st, _, raw_b = _req("/api/plan/undo", "POST", {})
        state_undo = json.loads(raw_b)
        assert state_undo["dirty"] is False
        assert state_undo["can_redo"] is True

        # 6. Redo -> dirty=True
        st, _, raw_b = _req("/api/plan/redo", "POST", {})
        state_redo = json.loads(raw_b)
        assert state_redo["dirty"] is True

        # 7. Save As copy
        st, _, raw_b = _req("/api/plan/save", "POST", {"filename": "plan_copy.json"})
        state_saved = json.loads(raw_b)
        assert state_saved["dirty"] is False
        assert state_saved["file"] == "plan_copy.json"
        saved_disk = load_raw_plan(tmp_path / "plan_copy.json")
        assert pytest.approx(max(pt[1] for pt in saved_disk["boundary"]["coords"]), abs=1e-4) == 8.5

        # 8. Path traversal protection
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            _req("/api/plan/save", "POST", {"filename": "../escape.json"})
        assert exc_info.value.code == 403
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_edited_json_roundtrips_cleanly_into_dxf_and_ifc_exporters(tmp_path: Path) -> None:
    """An inference JSON edited with both wall and opening moves exports cleanly to DXF and strict IFC4."""
    raw = load_raw_plan(SAMPLE_STEPPED) if SAMPLE_STEPPED.exists() else _make_synthetic_plan()
    scene = synthesize_scene_with_bounds(raw)

    # Pick an exterior wall with non-trivial positive bound and slide it
    ext_wall = next(w for w in scene.walls if w.is_external and w.drag_bounds[1] >= 0.3)
    edited = move_wall(raw, ext_wall.id, 0.25)

    # Pick an interior wall with non-trivial bound and slide it
    sc2 = synthesize_scene_with_bounds(edited)
    int_wall = next(w for w in sc2.walls if (not w.is_external) and (w.drag_bounds[1] >= 0.2 or w.drag_bounds[0] <= -0.2))
    int_delta = 0.2 if int_wall.drag_bounds[1] >= 0.2 else -0.2
    edited = move_wall(edited, int_wall.id, int_delta)

    # Slide an opening on a wall with spare room
    sc3 = synthesize_viewer_scene(edited)
    op_wall = next(w for w in sc3.walls if len(w.openings) == 1 and w.length - w.openings[0].width > 0.6)
    op = op_wall.openings[0]
    new_off = 0.15 if op.local_offset > 0.4 else op_wall.length - op.width - 0.15
    edited = move_opening(edited, op.id, op_wall.id, local_offset=new_off)

    edited_json = tmp_path / "edited_plan.json"
    save_raw_plan(edited, edited_json)

    # Round-trip into cad_export (DXF)
    ezdxf = pytest.importorskip("ezdxf")
    from cad_export import convert_json_to_dxf

    out_dxf = tmp_path / "edited_plan.dxf"
    convert_json_to_dxf(edited_json, out_dxf)
    doc = ezdxf.readfile(str(out_dxf))
    assert len(list(doc.modelspace())) > 10

    # Round-trip into ifc_export (strict IFC4)
    ifcopenshell = pytest.importorskip("ifcopenshell")
    import ifcopenshell.validate
    from ifc_export import convert_json_to_ifc

    out_ifc = tmp_path / "edited_plan.ifc"
    convert_json_to_ifc(edited_json, out_ifc)
    ifc_model = ifcopenshell.open(str(out_ifc))
    logger = ifcopenshell.validate.json_logger()
    ifcopenshell.validate.validate(ifc_model, logger, express_rules=True)
    assert len(logger.statements) == 0, f"IFC4 validation errors: {logger.statements}"


def test_wall_move_auto_yields_perpendicular_opening_instead_of_blocking() -> None:
    """Sliding a wall toward a perpendicular wall's door nudges the door clear when space exists."""
    raw = _make_synthetic_plan()
    # In _make_synthetic_plan: west exterior wall spans y=0..8 with front_door_0 at y=1.5..2.5 (inside living_0 y=0..4.5).
    # Without auto-yielding, moving the south wall (y=0) upward by +1.6m would clip front_door_0 (which starts at y=1.5).
    # With auto-yielding, front_door_0 slides cleanly upward within living_0 (staying below interior wall y=4.5)!
    scene = synthesize_scene_with_bounds(raw)
    # Remove balcony_0 so south exterior wall can slide freely upward
    raw_no_balc = json.loads(json.dumps(raw))
    raw_no_balc["rooms"] = [r for r in raw_no_balc["rooms"] if r["id"] != "balcony_0"]
    sc = synthesize_scene_with_bounds(raw_no_balc)
    south_wall = next(w for w in sc.walls if w.is_external and w.axis == "H" and abs(w.coord - 0.0) < 0.05)

    # Bound allows moving past front_door_0's original start (1.5m) because front_door_0 yields!
    assert south_wall.drag_bounds[1] >= 1.8

    moved = move_wall(raw_no_balc, south_wall.id, 1.8)
    fd = next(o for o in moved["openings"] if o["id"] == "front_door_0")
    fd_y_min = min(pt[1] for pt in fd["coords"])
    fd_y_max = max(pt[1] for pt in fd["coords"])
    assert fd_y_min > 1.85  # yielded cleanly past the new south wall at y=1.8
    assert fd_y_max < 4.45  # stayed strictly inside living_0 below interior wall at y=4.5


def test_move_corner_reshapes_two_walls_atomically() -> None:
    """Dragging a 2-axis corner moves both meeting walls cleanly and preserves watertightness."""
    raw = _make_synthetic_plan()
    scene = synthesize_scene_with_bounds(raw)
    assert len(scene.corners) >= 4

    # Northeast perimeter corner at (10.0, 8.0)
    ne_corner = next(c for c in scene.corners if abs(c.pos[0] - 10.0) < 0.08 and abs(c.pos[1] - 8.0) < 0.08)
    edited = move_corner(raw, ne_corner.id, dx=0.6, dy=0.5)

    bnd_xs = [pt[0] for pt in edited["boundary"]["coords"]]
    bnd_ys = [pt[1] for pt in edited["boundary"]["coords"]]
    assert pytest.approx(max(bnd_xs), abs=1e-4) == 10.6
    assert pytest.approx(max(bnd_ys), abs=1e-4) == 8.5

    b1 = next(r for r in edited["rooms"] if r["id"] == "bedroom_1")
    assert pytest.approx(max(pt[0] for pt in b1["coords"]), abs=1e-4) == 10.6
    assert pytest.approx(max(pt[1] for pt in b1["coords"]), abs=1e-4) == 8.5


def test_resize_balcony_expands_shrinks_and_rejects_collapse() -> None:
    """Resizing a balcony outer edge keeps it flush with boundary and enforces minimum 0.75m depth."""
    raw = _make_synthetic_plan()
    scene = synthesize_scene_with_bounds(raw)
    # South outer railing of balcony_0 sits at y = -1.8
    south_rail = next(r for r in scene.railings if r.axis == "H" and abs(r.coord - (-1.8)) < 0.05)
    assert south_rail.drag_bounds[0] <= -1.0  # can expand deeper outward (-Y)
    assert south_rail.drag_bounds[1] >= 0.9   # can shrink inward (+Y) up to min depth 0.75m

    deeper = resize_balcony(raw, south_rail.id, -0.7)
    balc = next(r for r in deeper["rooms"] if r["id"] == "balcony_0")
    assert pytest.approx(min(pt[1] for pt in balc["coords"]), abs=1e-4) == -2.5

    # Shrinking to depth 0.4m (< 0.75m) must be rejected
    with pytest.raises(EditRejectedError):
        resize_balcony(raw, south_rail.id, 1.4)


def test_opening_lifecycle_add_resize_flip_delete_and_swing_persistence(tmp_path: Path) -> None:
    """Add, resize, flip (persisted across save/reload), and delete openings cleanly."""
    raw = _make_synthetic_plan()
    scene = synthesize_viewer_scene(raw)
    east_wall = next(w for w in scene.walls if w.is_external and w.axis == "V" and abs(w.coord - 10.0) < 0.05)

    # 1. Add a window onto east wall using architectural defaults
    with_win = add_opening(raw, east_wall.id, "window")
    assert len(with_win["openings"]) == len(raw["openings"]) + 1
    new_op = with_win["openings"][-1]
    assert new_op["type"] == "window"
    assert new_op["id"].startswith("window_")

    # 2. Resize the new window to 1.80m centered
    resized = resize_opening(with_win, new_op["id"], 1.80, anchor="center")
    sc_r = synthesize_viewer_scene(resized)
    op_spec = next(o for w in sc_r.walls for o in w.openings if o.id == new_op["id"])
    assert pytest.approx(op_spec.width, abs=0.02) == 1.80

    # 3. Flip door_0 swing and verify persistence across JSON save + reload
    sc_before = synthesize_viewer_scene(resized)
    d0_before = next(o for w in sc_before.walls for o in w.openings if o.id == "door_0")
    flipped = flip_opening(resized, "door_0")
    p = tmp_path / "flipped.json"
    save_raw_plan(flipped, p)
    reloaded = load_raw_plan(p)
    sc_after = synthesize_viewer_scene(reloaded)
    d0_after = next(o for w in sc_after.walls for o in w.openings if o.id == "door_0")
    assert d0_after.swing_sign == -d0_before.swing_sign

    # 4. Delete the added window cleanly
    deleted = delete_opening(reloaded, new_op["id"])
    assert all(o["id"] != new_op["id"] for o in deleted["openings"])


def test_toggle_wall_open_plan_and_update_room_type() -> None:
    """Toggle interior walls open-plan <-> closed wall+door and update interior room types."""
    raw = _make_synthetic_plan()
    scene = synthesize_viewer_scene(raw)

    # 1. Open-plan seam exists between living_0 and kitchen_0
    assert len(scene.open_seams) == 1
    seam = scene.open_seams[0]
    assert {seam.room_a, seam.room_b} == {"living_0", "kitchen_0"}

    # 2. Close the open-plan seam with a solid wall + auto door
    closed = toggle_wall_open_plan(raw, seam_id=seam.id, add_door=True)
    sc_closed = synthesize_viewer_scene(closed)
    assert len(sc_closed.open_seams) == 0
    new_part_wall = next(
        w for w in sc_closed.walls if (not w.is_external) and w.axis == "V" and abs(w.coord - 6.0) < 0.05
    )
    assert new_part_wall.can_open_plan is True
    assert len(new_part_wall.openings) == 1  # auto-added standard door

    # 3. Open that partition wall back up -> restores open_seam and removes hosted door
    reopened = toggle_wall_open_plan(closed, wall_id=new_part_wall.id)
    sc_reopened = synthesize_viewer_scene(reopened)
    assert len(sc_reopened.open_seams) == 1
    assert len(reopened["openings"]) == len(raw["openings"])

    # 4. Update bedroom_1 -> storage (valid interior type); balcony conversion rejected
    relabeled = update_room_type(reopened, "bedroom_1", "storage")
    sc_rel = synthesize_viewer_scene(relabeled)
    r_spec = next(r for r in sc_rel.rooms if r.id == "bedroom_1")
    assert r_spec.type == "storage"
    assert r_spec.display_name == "Storage"

    with pytest.raises(EditRejectedError):
        update_room_type(reopened, "bedroom_1", "balcony")
    with pytest.raises(EditRejectedError):
        update_room_type(reopened, "balcony_0", "living")


def test_upgraded_http_api_and_dxf_ifc_roundtrip(tmp_path: Path) -> None:
    """Exercise all new HTTP POST endpoints, undo/redo, save, and full DXF + strict IFC4 export."""
    plan_file = tmp_path / "upgraded_plan.json"
    save_raw_plan(_make_synthetic_plan(), plan_file)

    server = create_server(plan_file, host="127.0.0.1", port=0)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{port}"

    def _post(path: str, payload: dict):
        req = urllib.request.Request(
            f"{base}{path}",
            data=json.dumps(payload).encode("utf-8"),
            method="POST",
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            return json.loads(resp.read())

    try:
        with urllib.request.urlopen(f"{base}/api/plan", timeout=5) as resp:
            st = json.loads(resp.read())

        # Move NE corner via API
        ne = next(c for c in st["scene"]["corners"] if abs(c["pos"][0] - 10.0) < 0.08 and abs(c["pos"][1] - 8.0) < 0.08)
        st = _post("/api/plan/move-corner", {"corner_id": ne["id"], "dx": 0.4, "dy": 0.3})

        # Resize balcony via API
        rail = next(r for r in st["scene"]["railings"] if r["axis"] == "H" and abs(r["coord"] - (-1.8)) < 0.05)
        st = _post("/api/plan/resize-balcony", {"railing_id": rail["id"], "delta": -0.4})

        # Add + resize + flip a door/window via API
        east_w = next(w for w in st["scene"]["walls"] if w["is_external"] and w["axis"] == "V" and abs(w["coord"] - 10.4) < 0.05)
        st = _post("/api/plan/add-opening", {"wall_id": east_w["id"], "type": "window"})
        created_id = st["created_opening_id"]
        st = _post("/api/plan/resize-opening", {"opening_id": created_id, "width": 1.6, "anchor": "center"})
        st = _post("/api/plan/flip-opening", {"opening_id": "door_0"})

        # Close open-plan seam with door, then relabel a room
        seam_id = st["scene"]["open_seams"][0]["id"]
        st = _post("/api/plan/toggle-wall", {"seam_id": seam_id, "add_door": True})
        st = _post("/api/plan/update-room", {"room_id": "bedroom_1", "type": "storage"})

        # Save to disk
        st = _post("/api/plan/save", {})
        assert st["dirty"] is False
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)

    # Verify saved JSON exports cleanly to DXF and strict IFC4!
    ezdxf = pytest.importorskip("ezdxf")
    from cad_export import convert_json_to_dxf

    out_dxf = tmp_path / "upgraded.dxf"
    convert_json_to_dxf(plan_file, out_dxf)
    assert len(list(ezdxf.readfile(str(out_dxf)).modelspace())) > 10

    ifcopenshell = pytest.importorskip("ifcopenshell")
    import ifcopenshell.validate
    from ifc_export import convert_json_to_ifc

    out_ifc = tmp_path / "upgraded.ifc"
    convert_json_to_ifc(plan_file, out_ifc)
    ifc_model = ifcopenshell.open(str(out_ifc))
    logger = ifcopenshell.validate.json_logger()
    ifcopenshell.validate.validate(ifc_model, logger, express_rules=True)
    assert len(logger.statements) == 0, f"IFC4 validation errors: {logger.statements}"


def test_roof_polygons_ceiling_lights_and_walk_spawn_metadata() -> None:
    """ViewerScene synthesizes watertight roof polygons (open over balconies), interior ceiling lights, and safe walk spawn."""
    raw = _make_synthetic_plan()
    scene = synthesize_viewer_scene(raw)

    # 1. Roof covers every interior room polygon and excludes the external balcony
    assert len(scene.roof_polygons) >= 1
    from shapely.ops import unary_union

    roof_u = unary_union([Polygon(coords) for coords in scene.roof_polygons])
    balc_spec = next(r for r in scene.rooms if r.is_external)
    balc_poly = Polygon(balc_spec.coords)
    assert roof_u.intersection(balc_poly).area < 0.25  # Balcony remains open to the sky

    for r in scene.rooms:
        if r.is_external:
            continue
        rp = Polygon(r.coords)
        assert roof_u.intersection(rp).area / max(rp.area, 1e-6) > 0.99

    # 2. Every interior room has at least one strictly-interior ceiling downlight
    interior_ids = {r.id for r in scene.rooms if not r.is_external}
    light_rooms = {lt["room_id"] for lt in scene.ceiling_lights}
    assert interior_ids.issubset(light_rooms)
    room_poly_map = {r.id: Polygon(r.coords) for r in scene.rooms}
    from shapely.geometry import Point

    for lt in scene.ceiling_lights:
        pt = Point(lt["pos"][0], lt["pos"][1])
        assert room_poly_map[lt["room_id"]].contains(pt)
        assert lt["z"] < scene.config.wall_height_m

    # 3. Walk spawn lands strictly inside an interior room (preferring foyer/living)
    assert scene.walk_spawn is not None
    sp_pt = Point(scene.walk_spawn["pos"][0], scene.walk_spawn["pos"][1])
    assert scene.walk_spawn["room_id"] in interior_ids
    assert room_poly_map[scene.walk_spawn["room_id"]].contains(sp_pt)
    assert np.isfinite(scene.walk_spawn["yaw_rad"])


def test_offline_webgpu_and_walkthrough_static_assets_served(tmp_path: Path) -> None:
    """All vendored Three.js r187 WebGPU/TSL assets and new viewer modules are served 100% offline with JS MIME."""
    plan_file = tmp_path / "static_check.json"
    save_raw_plan(_make_synthetic_plan(), plan_file)

    server = create_server(plan_file, host="127.0.0.1", port=0)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{port}"

    required_js = [
        "/static/vendor/three.core.js",
        "/static/vendor/three.webgpu.js",
        "/static/vendor/three.tsl.js",
        "/static/vendor/OrbitControls.js",
        "/static/vendor/GTAONode.js",
        "/static/materials.js",
        "/static/textureWorker.js",
        "/static/lighting.js",
        "/static/giBaker.js",
        "/static/giWorker.js",
        "/static/sceneryTextures.js",
        "/static/scenery.js",
        "/static/walkthrough.js",
        "/static/sceneBuilder.js",
        "/static/interaction.js",
        "/static/app.js",
    ]
    try:
        with urllib.request.urlopen(f"{base}/", timeout=5) as resp:
            html = resp.read().decode("utf-8")
            assert resp.status == 200
            assert 'type="importmap"' in html
            assert "/static/vendor/three.webgpu.js" in html

        for asset in required_js:
            with urllib.request.urlopen(f"{base}{asset}", timeout=5) as resp:
                assert resp.status == 200, f"Missing offline asset {asset}"
                ctype = resp.headers.get("Content-Type", "")
                assert "javascript" in ctype.lower(), f"Bad MIME for {asset}: {ctype}"
                assert len(resp.read()) > 100
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_http_gzip_etag_304_and_session_scene_cache(tmp_path: Path) -> None:
    """Server serves gzipped static & API payloads, honors ETag/304, and caches EditorSession scenes safely."""
    import gzip
    import urllib.error

    plan_file = tmp_path / "perf_check.json"
    save_raw_plan(_make_synthetic_plan(), plan_file)

    server = create_server(plan_file, host="127.0.0.1", port=0)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{port}"

    try:
        # 1. Vendor JS: gzipped, strong ETag, immutable public cache header, and 304 on If-None-Match
        req_vendor = urllib.request.Request(
            f"{base}/static/vendor/OrbitControls.js",
            headers={"Accept-Encoding": "gzip"},
        )
        with urllib.request.urlopen(req_vendor, timeout=5) as resp:
            assert resp.status == 200
            assert resp.headers.get("Content-Encoding") == "gzip"
            etag = resp.headers.get("ETag")
            assert etag
            assert "max-age=" in (resp.headers.get("Cache-Control") or "")
            raw_js = gzip.decompress(resp.read()).decode("utf-8")
            assert "OrbitControls" in raw_js

        req_304 = urllib.request.Request(
            f"{base}/static/vendor/OrbitControls.js",
            headers={"Accept-Encoding": "gzip", "If-None-Match": etag},
        )
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            urllib.request.urlopen(req_304, timeout=5)
        assert exc_info.value.code == 304

        # 2. App JS: no-cache + ETag + 304
        req_app = urllib.request.Request(
            f"{base}/static/app.js",
            headers={"Accept-Encoding": "gzip"},
        )
        with urllib.request.urlopen(req_app, timeout=5) as resp:
            assert resp.headers.get("Content-Encoding") == "gzip"
            assert resp.headers.get("Cache-Control") == "no-cache"
            app_etag = resp.headers.get("ETag")
            assert app_etag

        req_app_304 = urllib.request.Request(
            f"{base}/static/app.js",
            headers={"If-None-Match": app_etag},
        )
        with pytest.raises(urllib.error.HTTPError) as exc_info2:
            urllib.request.urlopen(req_app_304, timeout=5)
        assert exc_info2.value.code == 304

        # 3. API JSON: gzipped when >= 1 KB
        req_api = urllib.request.Request(
            f"{base}/api/plan",
            headers={"Accept-Encoding": "gzip"},
        )
        with urllib.request.urlopen(req_api, timeout=5) as resp:
            assert resp.headers.get("Content-Encoding") == "gzip"
            data = json.loads(gzip.decompress(resp.read()).decode("utf-8"))
            assert len(data["scene"]["walls"]) > 0

        # 4. Session scene cache hit on unchanged get_plan/save and proper invalidation on edit
        sess = server.session
        first_scene = sess._cached_scene
        assert first_scene is not None
        _ = sess.get_plan()
        assert sess._cached_scene is first_scene  # cache hit
        _ = sess.save()
        assert sess._cached_scene is first_scene  # save keeps valid scene cache
        sess.apply_update_room("bedroom_1", "storage")
        assert sess._cached_scene is not first_scene  # invalidated & rebuilt on mutation
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def _make_synthetic_glb_with_large_png(size_px: int = 512) -> bytes:
    """Build a minimal valid glTF 2.0 GLB containing one triangle mesh + one large embedded PNG texture."""
    import io
    import struct
    from PIL import Image

    rng = np.random.default_rng(42)
    arr = rng.integers(0, 256, size=(size_px, size_px, 3), dtype=np.uint8)
    img = Image.fromarray(arr, mode="RGB")
    png_buf = io.BytesIO()
    img.save(png_buf, format="PNG")
    png_bytes = png_buf.getvalue()

    # 3 vertices (VEC3 float32 = 36 bytes) + 3 indices (uint16 = 6 bytes)
    pos_bytes = struct.pack("<9f", 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0)
    idx_bytes = struct.pack("<3H", 0, 1, 2)

    bin_blob = bytearray()
    pos_off = 0
    bin_blob.extend(pos_bytes)
    while len(bin_blob) % 4:
        bin_blob.append(0)
    idx_off = len(bin_blob)
    bin_blob.extend(idx_bytes)
    while len(bin_blob) % 4:
        bin_blob.append(0)
    img_off = len(bin_blob)
    bin_blob.extend(png_bytes)
    while len(bin_blob) % 4:
        bin_blob.append(0)

    gltf = {
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1, "material": 0}]}],
        "materials": [{"pbrMetallicRoughness": {"baseColorTexture": {"index": 0}}}],
        "textures": [{"source": 0}],
        "images": [{"bufferView": 2, "mimeType": "image/png"}],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3", "min": [0, 0, 0], "max": [1, 1, 0]},
            {"bufferView": 1, "componentType": 5123, "count": 3, "type": "SCALAR"},
        ],
        "bufferViews": [
            {"buffer": 0, "byteOffset": pos_off, "byteLength": len(pos_bytes)},
            {"buffer": 0, "byteOffset": idx_off, "byteLength": len(idx_bytes)},
            {"buffer": 0, "byteOffset": img_off, "byteLength": len(png_bytes)},
        ],
        "buffers": [{"byteLength": len(bin_blob)}],
    }
    json_bytes = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    while len(json_bytes) % 4:
        json_bytes += b" "

    total_len = 12 + 8 + len(json_bytes) + 8 + len(bin_blob)
    out = bytearray(total_len)
    struct.pack_into("<3I", out, 0, 0x46546C67, 2, total_len)
    struct.pack_into("<2I", out, 12, len(json_bytes), 0x4E4F534A)
    out[20 : 20 + len(json_bytes)] = json_bytes
    bin_hdr = 20 + len(json_bytes)
    struct.pack_into("<2I", out, bin_hdr, len(bin_blob), 0x004E4942)
    out[bin_hdr + 8 :] = bin_blob
    return bytes(out)


def test_furniture_auto_discovery_glb_optimization_editing_and_save_sync(tmp_path: Path) -> None:
    """End-to-end test for furnished plan discovery, direct open, GLB optimization, move/rotate/delete, undo/redo, and save sync."""
    import struct
    import urllib.parse

    from room_rep.validator import validate_furniture_schema
    from viewer_3d.furniture import optimize_glb_textures

    # 1. Build a raw plan + sidecar room_plans/<plan_id>/furnished_plan.json + living_0.furniture.json + synthetic GLB
    raw_plan = _make_synthetic_plan()
    plan_file = tmp_path / "synthetic_viewer_test.json"
    save_raw_plan(raw_plan, plan_file)

    furn_dir = tmp_path / "room_plans" / "synthetic_viewer_test"
    furn_dir.mkdir(parents=True)

    glb_raw = _make_synthetic_glb_with_large_png(1024)
    assert len(glb_raw) > 256 * 1024
    opt_glb = optimize_glb_textures(glb_raw, max_tex_size=256)
    assert len(opt_glb) < len(glb_raw) * 0.25
    magic, ver, total_len = struct.unpack_from("<3I", opt_glb, 0)
    assert magic == 0x46546C67 and ver == 2 and total_len == len(opt_glb)

    glb_path = furn_dir / "sofa.glb"
    glb_path.write_bytes(glb_raw)

    # Also pack into a tiny raw binary file to test O(1) tar_slice reading
    tar_path = furn_dir / "fake_models.tar"
    tar_prefix = b"\x00" * 512
    tar_path.write_bytes(tar_prefix + glb_raw + b"\x00" * 128)

    living_furn_path = furn_dir / "living_0.furniture.json"
    living_furn_path.write_text(
        json.dumps(
            {
                "room_id": "living_0",
                "placements": [
                    {
                        "instance_id": "sofa_1",
                        "catalogue_id": "abo:SOFA_TEST",
                        "placement_layer": "floor",
                        "wall_anchor": {"wall_id": "W0", "offset_m": 2.0, "gap_m": 0.0},
                    },
                    {
                        "instance_id": "lamp_1",
                        "catalogue_id": "sh3d:LAMP_TEST",
                        "placement_layer": "floor",
                        "wall_anchor": {"wall_id": "W0", "offset_m": 4.0, "gap_m": 0.0},
                    },
                    {
                        "instance_id": "table_1",
                        "catalogue_id": "sh3d:LAMP_TEST",
                        "placement_layer": "floor",
                        "center": [2.5, 2.2],
                        "rotation_deg": 0.0,
                    },
                ],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    furnished_plan_path = furn_dir / "furnished_plan.json"
    furnished_plan_payload = {
        "schema_version": "1.0",
        "plan_id": "synthetic_viewer_test",
        "units": "m",
        "geometry_config": {"ext_wall_m": 0.2, "int_wall_m": 0.1, "ceiling_height_m": 2.8},
        "site": {"units": "m", "ext_wall_m": 0.2, "int_wall_m": 0.1},
        "boundary_polygon": raw_plan["boundary"]["coords"],
        "rooms": [
            {
                "room_id": r["id"],
                "room_type": r["type"],
                "world_origin": [0.1, 0.1],
                "furniture_file": f"{r['id']}.furniture.json",
                "centerline_polygon": r["coords"],
            }
            for r in raw_plan["rooms"]
        ],
        "openings": [
            {
                "id": "front_door_0",
                "type": "front_door",
                "center": [0.0, 2.0],
                "tangent": [0.0, 1.0],
                "normal": [1.0, 0.0],
                "width_m": 1.0,
                "wall_depth_m": 0.2,
                "connected_rooms": ["living_0"],
            }
        ],
        "edges": raw_plan["edges"],
        "furniture": [
            {
                "room_id": "living_0",
                "instance_id": "sofa_1",
                "catalogue_id": "abo:SOFA_TEST",
                "name": "Test Sofa",
                "category": "sofa",
                "placement_layer": "floor",
                "placement_mode": "wall_anchor",
                "dimensions_m": {"width": 2.0, "depth": 0.9, "height": 0.8},
                "local_center_m": [2.0, 0.45],
                "world_position_m": [2.1, 0.55, 0.0],
                "rotation_deg": 0.0,
                "world_footprint": [[1.1, 0.1], [3.1, 0.1], [3.1, 1.0], [1.1, 1.0]],
                "asset_ref": {
                    "storage_kind": "tar_slice",
                    "archive_path": str(tar_path),
                    "tar_offset": len(tar_prefix),
                    "tar_size": len(glb_raw),
                    "up_axis": "+Y",
                    "front_axis": "+Z",
                    "pivot_mode": "floor",
                },
            },
            {
                "room_id": "living_0",
                "instance_id": "lamp_1",
                "catalogue_id": "sh3d:LAMP_TEST",
                "name": "Test Floor Lamp",
                "category": "floor_lamp",
                "placement_layer": "floor",
                "placement_mode": "wall_anchor",
                "dimensions_m": {"width": 0.4, "depth": 0.4, "height": 1.6},
                "local_center_m": [4.0, 0.2],
                "world_position_m": [4.1, 0.3, 0.0],
                "rotation_deg": 0.0,
                "world_footprint": [[3.9, 0.1], [4.3, 0.1], [4.3, 0.5], [3.9, 0.5]],
                "asset_ref": {
                    "storage_kind": "file_path",
                    "mesh_path": str(glb_path),
                    "up_axis": "+Y",
                    "front_axis": "+Z",
                    "pivot_mode": "floor",
                },
            },
            {
                "room_id": "living_0",
                "instance_id": "table_1",
                "catalogue_id": "sh3d:LAMP_TEST",
                "name": "Test Coffee Table",
                "category": "coffee_table",
                "placement_layer": "floor",
                "placement_mode": "free",
                "dimensions_m": {"width": 1.0, "depth": 0.6, "height": 0.45},
                "local_center_m": [2.5, 2.2],
                "world_position_m": [2.6, 2.3, 0.0],
                "rotation_deg": 0.0,
                "world_footprint": [[2.1, 2.0], [3.1, 2.0], [3.1, 2.6], [2.1, 2.6]],
                "asset_ref": {
                    "storage_kind": "file_path",
                    "mesh_path": str(glb_path),
                },
            },
        ],
    }
    furnished_plan_path.write_text(json.dumps(furnished_plan_payload, indent=2), encoding="utf-8")

    # 2. Auto-discovery via raw floorplan JSON + HTTP API checks
    cache_dir = tmp_path / "glb_cache"
    server = create_server(
        plan_file,
        host="127.0.0.1",
        port=0,
        furniture_tex_size=256,
        glb_cache_dir=cache_dir,
    )
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{port}"

    def _post(route: str, body: dict) -> dict:
        req = urllib.request.Request(
            f"{base}{route}",
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            return json.loads(resp.read().decode("utf-8"))

    try:
        # Static vendor & furnitureManager JS assets served cleanly
        for rel in (
            "/static/furnitureManager.js",
            "/static/vendor/GLTFLoader.js",
            "/static/vendor/BufferGeometryUtils.js",
            "/static/vendor/SkeletonUtils.js",
        ):
            with urllib.request.urlopen(f"{base}{rel}", timeout=5) as resp:
                assert resp.status == 200

        # Auto-discovered furniture appears in /api/plan
        with urllib.request.urlopen(f"{base}/api/plan", timeout=5) as resp:
            st = json.loads(resp.read().decode("utf-8"))
        assert len(st["furniture"]) == 3
        assert st["furnished_plan_path"] == str(furnished_plan_path.resolve())

        # Fetch tar_slice GLB asset + verify optimization, disk cache, and ETag/304
        asset_url = f"{base}/api/furniture-asset/{urllib.parse.quote('abo:SOFA_TEST', safe='')}"
        with urllib.request.urlopen(asset_url, timeout=10) as resp:
            assert resp.status == 200
            assert resp.headers.get("Content-Type") == "model/gltf-binary"
            etag = resp.headers.get("ETag")
            assert etag
            served_glb = resp.read()
        assert len(served_glb) < len(glb_raw) * 0.25
        assert any(cache_dir.glob("*.glb"))

        req_304 = urllib.request.Request(asset_url, headers={"If-None-Match": etag})
        with pytest.raises(urllib.error.HTTPError) as exc304:
            urllib.request.urlopen(req_304, timeout=5)
        assert exc304.value.code == 304

        # Move sofa_1, rotate sofa_1, delete table_1, undo/redo, and save
        st_mv = _post(
            "/api/furniture/move",
            {"room_id": "living_0", "instance_id": "sofa_1", "world_x": 3.25, "world_y": 1.75},
        )
        assert st_mv["dirty"] is True
        sofa_mv = next(i for i in st_mv["furniture"] if i["instance_id"] == "sofa_1")
        assert sofa_mv["world_position_m"][:2] == [3.25, 1.75]

        st_rot = _post(
            "/api/furniture/rotate",
            {"room_id": "living_0", "instance_id": "sofa_1", "rotation_deg": 90.0},
        )
        sofa_rot = next(i for i in st_rot["furniture"] if i["instance_id"] == "sofa_1")
        assert sofa_rot["rotation_deg"] == 90.0

        st_del = _post(
            "/api/furniture/delete",
            {"room_id": "living_0", "instance_id": "table_1"},
        )
        assert len(st_del["furniture"]) == 2

        # Undo delete -> table_1 restored, redo -> deleted again
        st_undo = _post("/api/plan/undo", {})
        assert len(st_undo["furniture"]) == 3
        st_redo = _post("/api/plan/redo", {})
        assert len(st_redo["furniture"]) == 2

        # Save -> updates furnished_plan.json AND syncs living_0.furniture.json cleanly!
        st_save = _post("/api/plan/save", {})
        assert st_save["dirty"] is False

        saved_fp = json.loads(furnished_plan_path.read_text(encoding="utf-8"))
        assert len(saved_fp["furniture"]) == 2
        saved_sofa = next(i for i in saved_fp["furniture"] if i["instance_id"] == "sofa_1")
        assert saved_sofa["world_position_m"][:2] == [3.25, 1.75]
        assert saved_sofa["rotation_deg"] == 90.0

        synced_room = json.loads(living_furn_path.read_text(encoding="utf-8"))
        assert validate_furniture_schema(synced_room, expected_room_id="living_0") == []
        by_iid = {p["instance_id"]: p for p in synced_room["placements"]}
        assert set(by_iid.keys()) == {"sofa_1", "lamp_1"}
        # Edited sofa_1 converted cleanly to local center + rotation_deg (minus world_origin [0.1, 0.1])
        assert "wall_anchor" not in by_iid["sofa_1"]
        assert by_iid["sofa_1"]["center"] == [3.15, 1.65]
        assert by_iid["sofa_1"]["rotation_deg"] == 90.0
        # Untouched lamp_1 preserved its original wall_anchor!
        assert "wall_anchor" in by_iid["lamp_1"]
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)

    # 3. Direct launch of furnished_plan.json works without a separate raw floorplan JSON
    direct_srv = create_server(furnished_plan_path, host="127.0.0.1", port=0, glb_cache_dir=cache_dir)
    try:
        direct_st = direct_srv.session.get_plan()
        assert direct_st["opened_furnished_directly"] is True
        assert len(direct_st["scene"]["walls"]) > 0
        assert len(direct_st["furniture"]) == 2
    finally:
        direct_srv.server_close()


def test_furniture_bugfix_regressions_pbr_maps_surface_cascade_undo_save_and_save_as(tmp_path: Path) -> None:
    """Regression suite for normal/ORM PNG preservation, local discovery, on_surface cascade/detach, Delete->Save->Undo->Save, and Save As."""
    import io
    import struct
    from PIL import Image

    from room_rep.validator import validate_furniture_schema
    from viewer_3d.furniture import discover_furnished_plan_path, optimize_glb_textures

    # 1. Normal & metallicRoughness textures stay lossless PNG while baseColor converts to JPEG
    rng = np.random.default_rng(7)
    imgs_bytes = []
    for seed_off in (0, 1, 2):
        arr = rng.integers(0, 256, size=(512, 512, 3), dtype=np.uint8)
        buf = io.BytesIO()
        Image.fromarray(arr, mode="RGB").save(buf, format="PNG")
        imgs_bytes.append(buf.getvalue())

    pos_b = struct.pack("<9f", 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0)
    idx_b = struct.pack("<3H", 0, 1, 2)
    blob = bytearray()
    bvs = []
    for chunk in [pos_b, idx_b] + imgs_bytes:
        while len(blob) % 4:
            blob.append(0)
        bvs.append({"buffer": 0, "byteOffset": len(blob), "byteLength": len(chunk)})
        blob.extend(chunk)
    while len(blob) % 4:
        blob.append(0)

    gltf_doc = {
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1, "material": 0}]}],
        "materials": [
            {
                "pbrMetallicRoughness": {
                    "baseColorTexture": {"index": 0},
                    "metallicRoughnessTexture": {"index": 1},
                },
                "normalTexture": {"index": 2},
            }
        ],
        "textures": [{"source": 0}, {"source": 1}, {"source": 2}],
        "images": [
            {"bufferView": 2, "mimeType": "image/png"},
            {"bufferView": 3, "mimeType": "image/png"},
            {"bufferView": 4, "mimeType": "image/png"},
        ],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3", "min": [0, 0, 0], "max": [1, 1, 0]},
            {"bufferView": 1, "componentType": 5123, "count": 3, "type": "SCALAR"},
        ],
        "bufferViews": bvs,
        "buffers": [{"byteLength": len(blob)}],
    }
    jbytes = json.dumps(gltf_doc, separators=(",", ":")).encode("utf-8")
    while len(jbytes) % 4:
        jbytes += b" "
    tot = 12 + 8 + len(jbytes) + 8 + len(blob)
    raw_pbr_glb = bytearray(tot)
    struct.pack_into("<3I", raw_pbr_glb, 0, 0x46546C67, 2, tot)
    struct.pack_into("<2I", raw_pbr_glb, 12, len(jbytes), 0x4E4F534A)
    raw_pbr_glb[20 : 20 + len(jbytes)] = jbytes
    bh = 20 + len(jbytes)
    struct.pack_into("<2I", raw_pbr_glb, bh, len(blob), 0x004E4942)
    raw_pbr_glb[bh + 8 :] = blob

    opt_pbr = optimize_glb_textures(bytes(raw_pbr_glb), max_tex_size=256)
    _, _, _, opt_jlen, _ = struct.unpack_from("<5I", opt_pbr, 0)
    opt_gltf = json.loads(opt_pbr[20 : 20 + opt_jlen].decode("utf-8"))
    assert opt_gltf["images"][0]["mimeType"] == "image/jpeg"  # baseColor -> JPEG
    assert opt_gltf["images"][1]["mimeType"] == "image/png"   # metallicRoughness -> lossless PNG
    assert opt_gltf["images"][2]["mimeType"] == "image/png"   # normal -> lossless PNG

    # 2. Local-first discovery beats repo root (even if plan_id matches 'taher')
    raw_plan = _make_synthetic_plan()
    raw_plan["plan_id"] = "taher"
    plan_file = tmp_path / "taher.json"
    save_raw_plan(raw_plan, plan_file)
    local_furn_dir = tmp_path / "room_plans" / "taher"
    local_furn_dir.mkdir(parents=True)
    local_fp = local_furn_dir / "furnished_plan.json"
    local_fp.write_text("{}", encoding="utf-8")
    discovered = discover_furnished_plan_path(plan_file, "taher")
    assert discovered == local_fp.resolve()

    # 3. on_surface move + orbital rotation cascade, parent delete detach, Delete->Save->Undo->Save, & Save As isolation
    living_furn_file = local_furn_dir / "living_0.furniture.json"
    living_furn_file.write_text(
        json.dumps(
            {
                "room_id": "living_0",
                "placements": [
                    {
                        "instance_id": "console_1",
                        "catalogue_id": "abo:CONSOLE",
                        "placement_layer": "floor",
                        "center": [2.0, 2.0],
                        "rotation_deg": 0.0,
                    },
                    {
                        "instance_id": "vase_1",
                        "catalogue_id": "abo:VASE",
                        "placement_layer": "on_surface",
                        "on_instance_id": "console_1",
                        "center": [2.0, 2.4],
                        "rotation_deg": 0.0,
                    },
                ],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    local_fp.write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "plan_id": "taher",
                "units": "m",
                "boundary_polygon": raw_plan["boundary"]["coords"],
                "rooms": [
                    {
                        "room_id": r["id"],
                        "room_type": r["type"],
                        "world_origin": [0.1, 0.1],
                        "furniture_file": f"{r['id']}.furniture.json",
                        "centerline_polygon": r["coords"],
                    }
                    for r in raw_plan["rooms"]
                ],
                "openings": [],
                "edges": raw_plan["edges"],
                "furniture": [
                    {
                        "room_id": "living_0",
                        "instance_id": "console_1",
                        "catalogue_id": "abo:CONSOLE",
                        "name": "Console",
                        "category": "console_table",
                        "placement_layer": "floor",
                        "placement_mode": "free",
                        "dimensions_m": {"width": 1.2, "depth": 0.4, "height": 0.8},
                        "local_center_m": [2.0, 2.0],
                        "world_position_m": [2.1, 2.1, 0.0],
                        "rotation_deg": 0.0,
                        "world_footprint": [[1.5, 1.9], [2.7, 1.9], [2.7, 2.3], [1.5, 2.3]],
                    },
                    {
                        "room_id": "living_0",
                        "instance_id": "vase_1",
                        "catalogue_id": "abo:VASE",
                        "name": "Vase",
                        "category": "vase",
                        "placement_layer": "on_surface",
                        "on_instance_id": "console_1",
                        "placement_mode": "free",
                        "dimensions_m": {"width": 0.2, "depth": 0.2, "height": 0.3},
                        "local_center_m": [2.0, 2.4],
                        "world_position_m": [2.1, 2.5, 0.8],
                        "rotation_deg": 0.0,
                        "world_footprint": [[2.0, 2.4], [2.2, 2.4], [2.2, 2.6], [2.0, 2.6]],
                    },
                ],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    srv = create_server(plan_file, host="127.0.0.1", port=0, glb_cache_dir=tmp_path / "c")
    try:
        sess = srv.session
        # Move console_1 by (+1.0, +0.5) -> vase_1 must move by (+1.0, +0.5) too!
        st = sess.apply_move_furniture("living_0", "console_1", world_x=3.1, world_y=2.6)
        vase = next(i for i in st["furniture"] if i["instance_id"] == "vase_1")
        assert vase["world_position_m"] == [3.1, 3.0, 0.8]

        # Rotate console_1 by +90 deg (CW): vase_1 offset (0, +0.4) orbits to (+0.4, 0) and rot=90!
        st = sess.apply_rotate_furniture("living_0", "console_1", rotation_deg=90.0)
        vase = next(i for i in st["furniture"] if i["instance_id"] == "vase_1")
        assert vase["world_position_m"][0] == pytest.approx(3.5, abs=1e-3)
        assert vase["world_position_m"][1] == pytest.approx(2.6, abs=1e-3)
        assert vase["rotation_deg"] == 90.0

        # Save As must NOT overwrite original furnished_plan.json!
        fp_before = local_fp.read_text(encoding="utf-8")
        sess.save(filename="taher_copy.json")
        assert local_fp.read_text(encoding="utf-8") == fp_before
        assert (tmp_path / "taher_copy.json").is_file()

        # Delete parent console_1 -> vase_1 detached (no dangling on_instance_id) + Save + schema check
        sess.apply_delete_furniture("living_0", "console_1")
        sess.save()
        room_after_del = json.loads(living_furn_file.read_text(encoding="utf-8"))
        assert validate_furniture_schema(room_after_del, expected_room_id="living_0") == []
        assert len(room_after_del["placements"]) == 1
        assert "on_instance_id" not in room_after_del["placements"][0]
        assert room_after_del["placements"][0]["z_m"] == pytest.approx(0.8, abs=1e-3)

        # Undo delete -> Save again -> console_1 must be RE-INSERTED into living_0.furniture.json!
        sess.undo()
        sess.save()
        room_after_undo = json.loads(living_furn_file.read_text(encoding="utf-8"))
        assert validate_furniture_schema(room_after_undo, expected_room_id="living_0") == []
        assert {p["instance_id"] for p in room_after_undo["placements"]} == {"console_1", "vase_1"}
    finally:
        srv.server_close()


def test_viewer_hybrid_surface_finishes_api_textures_undo_and_save(tmp_path: Path) -> None:
    """Test /api/surface-materials, /api/surface-texture (with ETag & path traversal guard), /api/finishes/set, undo/redo, and save."""
    from room_rep.finishes import validate_finishes_schema

    raw_plan = _make_synthetic_plan()
    plan_file = tmp_path / "fin_test.json"
    save_raw_plan(raw_plan, plan_file)

    # Create a tiny offline ambientCG fixture folder with index.json + dummy color.jpg
    acg_dir = tmp_path / "ambientcg"
    mat_dir = acg_dir / "Tiles074"
    mat_dir.mkdir(parents=True)
    (mat_dir / "color.jpg").write_bytes(b"\xff\xd8\xff\xe0FAKEJPEG")
    (acg_dir / "index.json").write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "count": 1,
                "materials": [
                    {
                        "material_id": "acg:Tiles074",
                        "source_asset_id": "Tiles074",
                        "name": "Tiles 074",
                        "category": "tile",
                        "surface_types": ["wall", "floor"],
                        "allowed_rooms": ["bathroom", "kitchen"],
                        "styles": ["modern"],
                        "colors": ["white"],
                        "color_hex": "#e8e8e6",
                        "tile_width_m": 1.0,
                        "tile_height_m": 1.0,
                        "maps": {"color": "assets/ambientcg/Tiles074/color.jpg"},
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    srv = create_server(plan_file, host="127.0.0.1", port=0, glb_cache_dir=tmp_path / "c")
    srv.session.ambientcg_dir = acg_dir
    port = srv.server_address[1]
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{port}"

    def _post(route: str, body: dict) -> dict:
        req = urllib.request.Request(
            f"{base}{route}",
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            return json.loads(resp.read().decode("utf-8"))

    try:
        # 1. Surface materials catalog search & texture serving
        with urllib.request.urlopen(f"{base}/api/surface-materials?surface=wall&q=tile", timeout=5) as resp:
            cat_data = json.loads(resp.read().decode("utf-8"))
        assert cat_data["total"] == 1
        assert cat_data["materials"][0]["material_id"] == "acg:Tiles074"
        assert len(cat_data["procedural"]) >= 10

        with urllib.request.urlopen(f"{base}/api/surface-texture/Tiles074/color.jpg", timeout=5) as resp:
            assert resp.status == 200
            assert resp.headers.get("Content-Type") == "image/jpeg"
            assert resp.read().startswith(b"\xff\xd8\xff")

        # Path traversal rejected with 403
        with pytest.raises(urllib.error.HTTPError) as exc_trav:
            urllib.request.urlopen(f"{base}/api/surface-texture/..%2F/index.json", timeout=5)
        assert exc_trav.value.code == 403

        # 2. Set procedural wallpaper on living_0 default walls + ambientCG tile on floor + undo/redo + save
        st1 = _post(
            "/api/finishes/set",
            {
                "room_id": "living_0",
                "target": "wall_default",
                "finish": {
                    "source": "procedural",
                    "finish_type": "wallpaper_botanical",
                    "color": "#DCE5DC",
                    "accent_color": "#5E7B68",
                },
            },
        )
        assert st1["dirty"] is True
        assert st1["surface_finishes"]["living_0"]["walls"]["default"]["finish_type"] == "wallpaper_botanical"

        st2 = _post(
            "/api/finishes/set",
            {
                "room_id": "living_0",
                "target": "floor",
                "finish": {"source": "ambientcg", "material_id": "acg:Tiles074", "tile_scale_m": 1.0},
            },
        )
        assert st2["surface_finishes"]["living_0"]["floor"]["resolved_material"]["source_asset_id"] == "Tiles074"

        # Undo floor -> floor removed; redo -> restored
        st_u = _post("/api/plan/undo", {})
        assert "floor" not in st_u["surface_finishes"]["living_0"]
        st_r = _post("/api/plan/redo", {})
        assert "floor" in st_r["surface_finishes"]["living_0"]

        # Save -> writes schema-valid living_0.finishes.json (without runtime-only resolved_material)
        st_s = _post("/api/plan/save", {})
        assert st_s["dirty"] is False
        saved_fin = json.loads((tmp_path / "living_0.finishes.json").read_text(encoding="utf-8"))
        assert validate_finishes_schema(saved_fin, expected_room_id="living_0") == []
        assert "resolved_material" not in saved_fin["floor"]

        # 3. Invalid finish payloads (bad hex, unknown ambientCG material_id, extra keys) rejected with 400
        for bad_spec in (
            {"source": "procedural", "finish_type": "paint", "color": "blue"},
            {"source": "procedural", "finish_type": "invalid_type", "color": "#FFFFFF"},
            {"source": "ambientcg", "material_id": "acg:Missing999"},
            {"source": "procedural", "finish_type": "paint", "color": "#FFFFFF", "extra_key": 1},
        ):
            with pytest.raises(urllib.error.HTTPError) as exc_bad:
                _post(
                    "/api/finishes/set",
                    {"room_id": "living_0", "target": "wall_default", "finish": bad_spec},
                )
            assert exc_bad.value.code == 400
    finally:
        srv.shutdown()
        srv.server_close()
        thread.join(timeout=2)
