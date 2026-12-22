"""Unit & integration tests for the 3-tier offline photorealistic renderer (`offline_render`)."""

from __future__ import annotations

import base64
import io
import json
import sys
import threading
import urllib.error
import urllib.request
from pathlib import Path

import pytest
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "Code" / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from viewer_3d.offline_render import (
    OfflineRenderManager,
    extract_practical_lights,
    find_blender_executable,
    parse_cycles_progress_line,
)
from viewer_3d.server import create_server


def _tiny_png_data_url() -> str:
    buf = io.BytesIO()
    Image.new("RGB", (16, 16), (120, 160, 200)).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def test_cycles_progress_parser_and_practical_light_extraction() -> None:
    p1, s1 = parse_cycles_progress_line("RENDER_STAGE:Importing 3D scene...", 32)
    assert p1 == pytest.approx(0.12) and "Importing" in s1

    p2, s2 = parse_cycles_progress_line("Fra:1 Mem:240M | Sample 16/32", 32)
    assert p2 is not None and 0.55 < p2 < 0.65 and "16/32" in s2

    p3, s3 = parse_cycles_progress_line("Fra:1 | Denoising", 32)
    assert p3 == pytest.approx(0.94) and "OpenImageDenoise" in s3

    lights = extract_practical_lights(
        [
            {"category": "sofa", "world_position_m": [1, 1, 0], "dimensions_m": {"height": 0.8}},
            {"category": "floor_lamp", "world_position_m": [2.0, 3.0, 0.0], "dimensions_m": {"height": 1.6}},
            {"category": "table_lamp", "world_position_m": [4.0, 1.5, 0.6], "dimensions_m": {"height": 0.4}},
        ]
    )
    assert len(lights) == 2
    assert lights[0]["pos"][0] == pytest.approx(2.0)
    assert lights[0]["pos"][2] == pytest.approx(1.6 * 0.72, abs=1e-3)


def test_offline_render_capabilities_and_light_snapshot_http(tmp_path: Path) -> None:
    """Verify `/api/render/capabilities`, Light tier PNG save/download, and invalid payload rejection."""
    plan = {
        "plan_id": "render_test",
        "site": {"ext_wall_m": 0.2, "int_wall_m": 0.1},
        "boundary": {"id": "boundary", "type": "boundary", "coords": [[0, 0], [5, 0], [5, 4], [0, 4]]},
        "rooms": [{"id": "living_0", "type": "living", "coords": [[0, 0], [5, 0], [5, 4], [0, 4]]}],
        "openings": [],
        "edges": [],
    }
    plan_file = tmp_path / "render_test.json"
    plan_file.write_text(json.dumps(plan), encoding="utf-8")

    srv = create_server(plan_file, host="127.0.0.1", port=0, glb_cache_dir=None)
    srv.session.render_manager = OfflineRenderManager(cache_dir=tmp_path / "rcache")
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    base = f"http://127.0.0.1:{port}"

    def _post(route: str, body: dict) -> dict:
        req = urllib.request.Request(
            f"{base}{route}",
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=10) as resp:
            return json.loads(resp.read().decode("utf-8"))

    try:
        # 1. Capabilities endpoint reports all 3 tiers & detects local Blender if installed
        with urllib.request.urlopen(f"{base}/api/render/capabilities", timeout=5) as resp:
            caps = json.loads(resp.read().decode("utf-8"))
        assert len(caps["tiers"]) == 3
        assert caps["tiers"][0]["id"] == "light" and caps["tiers"][0]["available"] is True
        if find_blender_executable() is not None:
            assert caps["blender_available"] is True
            assert caps["tiers"][1]["available"] is True
            assert caps["tiers"][2]["available"] is True

        # 2. Light tier snapshot saves PNG into <plan_dir>/renders/ and serves it back
        job = _post(
            "/api/render/start",
            {"tier": "light", "width": 1920, "height": 1080, "png_base64": _tiny_png_data_url()},
        )
        assert job["status"] == "completed"
        assert job["saved_path"] and Path(job["saved_path"]).is_file()
        assert job["image_url"].startswith("/api/render/image/")

        with urllib.request.urlopen(f"{base}{job['image_url']}?download=1", timeout=5) as resp:
            assert resp.status == 200
            assert resp.headers.get("Content-Type") == "image/png"
            assert resp.read().startswith(b"\x89PNG\r\n\x1a\n")

        # 3. Invalid non-PNG, invalid base64, and malformed/NaN camera rejected cleanly with HTTP 400
        for bad_body in (
            {"tier": "light", "png_base64": base64.b64encode(b"not-a-png").decode()},
            {"tier": "light", "png_base64": "!!!not-valid-base64!!!"},
            {"tier": "medium", "camera": {"eye": [1.0, 1.6], "target": [2.0, 1.6, 0.0], "fov_deg": 68}},
            {"tier": "medium", "camera": {"eye": [1.0, float("nan"), 0.0], "target": [2.0, 1.6, 0.0], "fov_deg": 68}},
            {"tier": "medium", "camera": {"eye": [1.0, 1.6, 0.0], "target": [2.0, 1.6, 0.0], "fov_deg": 5.0}},
        ):
            with pytest.raises(urllib.error.HTTPError) as exc_bad:
                _post("/api/render/start", bad_body)
            assert exc_bad.value.code == 400
    finally:
        srv.shutdown()
        srv.server_close()
        t.join(timeout=2)


def test_scene_cache_lru_pruning_keeps_latest_three(tmp_path: Path) -> None:
    """Verify `.render_scene_cache/` LRU pruning keeps only the 3 most recently written scene GLBs."""
    import os
    import time

    mgr = OfflineRenderManager(cache_dir=tmp_path / "rcache")
    mgr.cache_dir.mkdir(parents=True, exist_ok=True)
    created = []
    base_t = time.time() - 100
    for i in range(5):
        p = mgr.cache_dir / f"scene_hash{i}.glb"
        p.write_bytes(b"glTF" + bytes([i]) * 16)
        os.utime(p, (base_t + i * 10, base_t + i * 10))
        created.append(p)

    mgr._prune_scene_cache(max_files=3)
    remaining = sorted(p.name for p in mgr.cache_dir.glob("scene_*.glb"))
    assert remaining == ["scene_hash2.glb", "scene_hash3.glb", "scene_hash4.glb"]
