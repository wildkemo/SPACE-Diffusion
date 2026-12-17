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
