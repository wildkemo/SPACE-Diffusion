"""Automated test suite for `glb_export` (3ds Max-ready glTF 2.0 binary & unpacked exporter)."""

from __future__ import annotations

import json
import struct
import subprocess
import sys
import threading
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "Code" / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from glb_export import GlbExportConfig, export_furnished_glb
from glb_export.cli import main as cli_main
from viewer_3d.server import create_server


def _parse_glb_header_and_json(data: bytes) -> dict:
    assert len(data) >= 28
    magic, version, total_len = struct.unpack_from("<3I", data, 0)
    assert magic == 0x46546C67
    assert version == 2
    assert total_len == len(data)
    json_len, json_type = struct.unpack_from("<2I", data, 12)
    assert json_type == 0x4E4F534A
    return json.loads(data[20 : 20 + json_len].decode("utf-8"))


def _make_mini_furniture_glb() -> bytes:
    """Create a minimal valid glTF 2.0 GLB (a 0.8x0.7x0.8m cube with a red texture)."""
    from glb_export.gltf_writer import GltfBuilder
    from glb_export.mesh_ops import make_box_mesh

    b = GltfBuilder()
    img = Image.new("RGB", (32, 32), (180, 90, 60))
    import io

    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=90)
    img_idx = b.add_image(buf.getvalue(), "image/jpeg", name="chair_col")
    tex_idx = b.add_texture(img_idx)
    mat_idx = b.add_material(
        {
            "name": "ChairFabric",
            "pbrMetallicRoughness": {
                "baseColorTexture": {"index": tex_idx},
                "roughnessFactor": 0.75,
                "metallicFactor": 0.0,
            },
        }
    )
    box = make_box_mesh(0.8, 0.7, 0.8, center=(0.0, 0.35, 0.0))
    prim = b.add_trimesh_primitive(box.positions, box.normals, box.uvs, box.indices, material_idx=mat_idx)
    m_idx = b.add_mesh("ChairMesh", [prim])
    r_idx = b.add_node("ChairRoot", mesh=m_idx)
    b.scene_roots.append(r_idx)
    return b.to_glb_bytes()


def _make_synthetic_furnished_plan(tmp_path: Path) -> tuple[Path, Path]:
    """Create a synthetic 2-room `furnished_plan.json`, ambientCG texture folder, and shared furniture GLB."""
    plan_dir = tmp_path / "demo_plan"
    plan_dir.mkdir(parents=True)

    # Synthetic ambientCG material
    acg_dir = tmp_path / "ambientcg"
    tile_dir = acg_dir / "Tiles001"
    tile_dir.mkdir(parents=True)
    Image.new("RGB", (64, 64), (215, 210, 200)).save(tile_dir / "color.jpg", format="JPEG")
    Image.new("RGB", (64, 64), (128, 128, 255)).save(tile_dir / "normal.jpg", format="JPEG")
    Image.new("L", (64, 64), 140).save(tile_dir / "roughness.jpg", format="JPEG")
    (acg_dir / "index.json").write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "count": 1,
                "materials": [
                    {
                        "material_id": "acg:Tiles001",
                        "source_asset_id": "Tiles001",
                        "name": "Tiles 001",
                        "category": "tile",
                        "surface_types": ["wall", "floor"],
                        "allowed_rooms": ["living", "bedroom"],
                        "styles": ["modern"],
                        "colors": ["beige"],
                        "color_hex": "#d7d2c8",
                        "tile_width_m": 1.0,
                        "tile_height_m": 1.0,
                        "maps": {
                            "color": "assets/ambientcg/Tiles001/color.jpg",
                            "normal": "assets/ambientcg/Tiles001/normal.jpg",
                            "roughness": "assets/ambientcg/Tiles001/roughness.jpg",
                        },
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    # Shared furniture GLB used by 3 repeated chairs (tests true instancing!)
    chair_glb = plan_dir / "chair.glb"
    chair_glb.write_bytes(_make_mini_furniture_glb())

    fp_payload = {
        "schema_version": "1.0",
        "plan_id": "demo_plan",
        "units": "m",
        "geometry_config": {"ext_wall_m": 0.2, "int_wall_m": 0.1, "ceiling_height_m": 2.8},
        "site": {"ext_wall_m": 0.2, "int_wall_m": 0.1},
        "boundary_polygon": [[0.0, 0.0], [8.0, 0.0], [8.0, 5.0], [0.0, 5.0]],
        "rooms": [
            {
                "room_id": "living_0",
                "room_type": "living",
                "world_origin": [0.0, 0.0],
                "centerline_polygon": [[0.0, 0.0], [5.0, 0.0], [5.0, 5.0], [0.0, 5.0]],
            },
            {
                "room_id": "bedroom_0",
                "room_type": "bedroom",
                "world_origin": [5.0, 0.0],
                "centerline_polygon": [[5.0, 0.0], [8.0, 0.0], [8.0, 5.0], [5.0, 5.0]],
            },
        ],
        "openings": [
            {
                "id": "door_0",
                "type": "door",
                "connected_rooms": ["living_0", "bedroom_0"],
                "coords": [[4.95, 2.0], [5.05, 2.0], [5.05, 2.9], [4.95, 2.9]],
            },
            {
                "id": "win_0",
                "type": "window",
                "connected_rooms": ["living_0"],
                "coords": [[1.5, -0.1], [3.0, -0.1], [3.0, 0.1], [1.5, 0.1]],
            },
        ],
        "edges": [],
        "furniture": [
            {
                "room_id": "living_0",
                "instance_id": f"chair_{k}",
                "catalogue_id": "test:CHAIR_01",
                "category": "chair",
                "placement_layer": "floor",
                "world_position_m": [1.2 + k * 1.1, 2.5, 0.0],
                "rotation_deg": k * 90.0,
                "dimensions_m": {"width": 0.8, "depth": 0.8, "height": 0.7},
                "asset_ref": {"storage_kind": "file_path", "mesh_path": str(chair_glb)},
            }
            for k in range(3)
        ],
        "surface_finishes": {
            "living_0": {
                "room_id": "living_0",
                "walls": {
                    "default": {"source": "procedural", "finish_type": "limewash", "color": "#EAE4DA", "sheen": "matte"},
                    "overrides": {
                        "W0": {
                            "source": "procedural",
                            "finish_type": "wood_slats",
                            "color": "#6B4E38",
                            "accent_color": "#3C291C",
                        }
                    },
                },
                "floor": {"source": "ambientcg", "material_id": "acg:Tiles001", "tile_scale_m": 1.0},
                "ceiling": {"source": "procedural", "finish_type": "paint", "color": "#FAF8F4", "sheen": "matte"},
            }
        },
    }
    fp_path = plan_dir / "furnished_plan.json"
    fp_path.write_text(json.dumps(fp_payload, indent=2), encoding="utf-8")
    return fp_path, acg_dir


def test_glb_export_strictly_decoupled() -> None:
    """Importing `glb_export` must never pull in torch, condiffplan, psycopg, ezdxf, or ifcopenshell."""
    code = (
        f"import sys; sys.path.insert(0, {str(SRC_DIR)!r}); "
        "import glb_export; "
        "forbidden = ['torch', 'condiffplan', 'psycopg', 'ezdxf', 'ifcopenshell']; "
        "found = [m for m in forbidden if m in sys.modules]; "
        "assert not found, f'Forbidden imports: {found}'"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr


def test_export_binary_glb_unpacked_gltf_instancing_and_flags(tmp_path: Path) -> None:
    """Verify binary .glb, --unpacked .gltf + textures/, Hybrid ArchViz hierarchy, instancing, and CLI flags."""
    fp_path, acg_dir = _make_synthetic_furnished_plan(tmp_path)

    # 1. Binary GLB export
    out_glb = tmp_path / "out_scene.glb"
    res = export_furnished_glb(
        fp_path,
        out_glb,
        config=GlbExportConfig(ambientcg_dir=acg_dir, glb_cache_dir=None),
    )
    assert out_glb.is_file()
    assert res.num_rooms == 2
    assert res.num_furniture_instances == 3
    assert res.num_unique_furniture_assets == 1  # 3 chairs share 1 merged mesh!
    assert res.num_wall_cladding_panels >= 3

    doc = _parse_glb_header_and_json(out_glb.read_bytes())
    node_names = {n["name"] for n in doc["nodes"]}
    for expected in ("demo_plan", "Structure", "Slab", "Walls", "Baseboards", "Openings", "Roof", "Finishes", "Furniture"):
        assert expected in node_names
    assert "living_0__Floor" in node_names
    assert "living_0__Ceiling" in node_names
    assert "living_0__chair_0" in node_names
    assert "living_0__chair_2" in node_names

    # Verify true mesh sharing: only ONE ChairMesh exists in doc["meshes"] despite 3 instances!
    chair_meshes = [m for m in doc["meshes"] if "test_CHAIR_01" in m["name"]]
    assert len(chair_meshes) == 1

    # Verify ORM + normal maps were packed for ambientCG Tiles001 and procedural finishes
    mat_names = {m["name"] for m in doc["materials"]}
    assert "PBR_Tiles001" in mat_names
    pbr_tile = next(m for m in doc["materials"] if m["name"] == "PBR_Tiles001")
    assert "baseColorTexture" in pbr_tile["pbrMetallicRoughness"]
    assert "metallicRoughnessTexture" in pbr_tile["pbrMetallicRoughness"]
    assert "normalTexture" in pbr_tile

    # 2. Unpacked .gltf + .bin + textures/ via CLI
    unpacked_dir = tmp_path / "unpacked_out"
    cli_main(
        [
            str(fp_path),
            "-o",
            str(unpacked_dir / "demo_plan.gltf"),
            "--unpacked",
            "--no-roof",
            "--door-angle",
            "0",
            "--ambientcg-dir",
            str(acg_dir),
            "--no-glb-cache",
        ]
    )
    assert (unpacked_dir / "demo_plan.gltf").is_file()
    assert (unpacked_dir / "demo_plan.bin").is_file()
    tex_files = list((unpacked_dir / "textures").glob("*"))
    assert len(tex_files) >= 4
    unpacked_doc = json.loads((unpacked_dir / "demo_plan.gltf").read_text(encoding="utf-8"))
    unpacked_names = {n["name"] for n in unpacked_doc["nodes"]}
    assert "Roof" not in unpacked_names
    assert "living_0__Ceiling" not in unpacked_names


def test_viewer_3d_http_export_glb_endpoint(tmp_path: Path) -> None:
    """Verify `GET /api/export/glb` exports live viewer session state as a valid `.glb` download."""
    fp_path, acg_dir = _make_synthetic_furnished_plan(tmp_path)
    srv = create_server(fp_path, host="127.0.0.1", port=0, glb_cache_dir=None)
    srv.session.ambientcg_dir = acg_dir
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/export/glb", timeout=15) as resp:
            assert resp.status == 200
            assert resp.headers.get("Content-Type") == "model/gltf-binary"
            assert "demo_plan.glb" in (resp.headers.get("Content-Disposition") or "")
            glb_bytes = resp.read()
        doc = _parse_glb_header_and_json(glb_bytes)
        assert doc["asset"]["version"] == "2.0"
        assert any(n["name"] == "living_0__chair_0" for n in doc["nodes"])

        # Non-finite door_angle rejected cleanly with HTTP 400
        with pytest.raises(urllib.error.HTTPError) as exc_nan:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/api/export/glb?door_angle=nan", timeout=5)
        assert exc_nan.value.code == 400
    finally:
        srv.shutdown()
        srv.server_close()
        t.join(timeout=2)


def test_mesh_winding_gltf_uv_orientation_and_uvless_material_safety(tmp_path: Path) -> None:
    """Regression test for right-handed cylinder winding, glTF V=0 top UVs, UV-less materials, and unique node names."""
    from glb_export.furniture_merge import FurnitureGlbMerger
    from glb_export.gltf_writer import GltfBuilder
    from glb_export.mesh_ops import (
        build_extruded_slab,
        build_planar_room_surface,
        build_wall_cladding_panel_local,
        build_wall_extrusion_local,
        make_box_mesh,
        make_cylinder_mesh,
    )

    def _count_flipped(md) -> int:
        p = md.positions
        n = md.normals
        idx = md.indices.reshape(-1, 3)
        fn = np.cross(p[idx[:, 1]] - p[idx[:, 0]], p[idx[:, 2]] - p[idx[:, 0]])
        avg_n = (n[idx[:, 0]] + n[idx[:, 1]] + n[idx[:, 2]]) / 3.0
        return int(np.sum(np.sum(fn * avg_n, axis=1) < -1e-9))

    # 1. Zero flipped triangles across all architectural primitives including x/y/z cylinders
    assert _count_flipped(make_box_mesh(1.0, 2.0, 0.5)) == 0
    for ax in ("x", "y", "z"):
        assert _count_flipped(make_cylinder_mesh(0.05, 0.2, axis=ax)) == 0
    assert _count_flipped(build_planar_room_surface([(0, 0), (4, 0), (4, 3), (0, 3)], 0.0, face_down=False)) == 0
    assert _count_flipped(build_planar_room_surface([(0, 0), (4, 0), (4, 3), (0, 3)], 2.8, face_down=True)) == 0
    assert _count_flipped(build_extruded_slab([(0, 0), (4, 0), (4, 3), (0, 3)], -0.2, 0.2)) == 0
    wall_md = build_wall_extrusion_local(4.0, 2.8, 0.2, [{"local_offset": 1.0, "width": 1.0, "sill_z": 0.9, "height": 1.2}])
    assert _count_flipped(wall_md) == 0

    # 2. glTF 2.0 top-down V coordinate: top of wall (y=H) maps to v=0, bottom (y=0) maps to v>0
    cladding = build_wall_cladding_panel_local(
        {
            "start_world": [0.0, 0.0],
            "end_world": [4.0, 0.0],
            "height_m": 2.8,
            "openings": [],
        },
        tile_w=1.0,
        tile_h=1.0,
    )
    top_mask = cladding.positions[:, 1] > 2.79
    bot_mask = cladding.positions[:, 1] < 0.01
    assert np.allclose(cladding.uvs[top_mask, 1], 0.0, atol=1e-4)
    assert np.allclose(cladding.uvs[bot_mask, 1], 2.8, atol=1e-4)

    # 3. UV-less primitive referencing textured material gets clean solid fallback + prefixed sub-node names
    b_src = GltfBuilder()
    import io

    buf = io.BytesIO()
    Image.new("RGB", (16, 16), (120, 140, 160)).save(buf, format="JPEG")
    ti = b_src.add_texture(b_src.add_image(buf.getvalue(), "image/jpeg", name="uvless_tex"))
    mi = b_src.add_material({"name": "TexMat", "pbrMetallicRoughness": {"baseColorTexture": {"index": ti}}})
    box = make_box_mesh(0.5, 0.5, 0.5)
    prim_no_uv = b_src.add_trimesh_primitive(box.positions, box.normals, None, box.indices, material_idx=mi)
    mesh_i = b_src.add_mesh("NoUvMesh", [prim_no_uv])
    r_i = b_src.add_node('"RootNode"', mesh=mesh_i)
    b_src.scene_roots.append(r_i)
    uvless_path = tmp_path / "uvless.glb"
    uvless_path.write_bytes(b_src.to_glb_bytes())

    master = GltfBuilder()
    root = master.add_node("SceneRoot")
    master.scene_roots.append(root)
    merger = FurnitureGlbMerger(master, glb_cache_dir=None)
    fallback_m = master.add_material({"name": "fb", "pbrMetallicRoughness": {"baseColorFactor": [0.5, 0.5, 0.5, 1.0]}})
    for k in range(2):
        merger.add_furniture_instance(
            {
                "room_id": "kitchen_0",
                "instance_id": f"hood_{k}",
                "catalogue_id": "test:HOOD",
                "world_position_m": [1.0 + k, 1.0, 1.5],
                "rotation_deg": 0.0,
                "dimensions_m": {"width": 0.5, "depth": 0.5, "height": 0.5},
                "asset_ref": {"storage_kind": "file_path", "mesh_path": str(uvless_path)},
            },
            parent_node_idx=root,
            fallback_mat_idx=fallback_m,
        )
    out_doc = _parse_glb_header_and_json(master.to_glb_bytes())
    # Primitive has no TEXCOORD_0 -> material must NOT have baseColorTexture
    for m in out_doc["meshes"]:
        for pr in m["primitives"]:
            mat = out_doc["materials"][pr["material"]]
            assert "baseColorTexture" not in (mat.get("pbrMetallicRoughness") or {})
    # Sub-nodes are uniquely prefixed & quotes stripped
    nd_names = [n["name"] for n in out_doc["nodes"]]
    assert "hood_0_RootNode" in nd_names
    assert "hood_1_RootNode" in nd_names
    assert '"RootNode"' not in nd_names
