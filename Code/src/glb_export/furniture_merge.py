"""Lossless, instanced glTF 2.0 sub-asset merger for furniture `.glb` models.

Merges each unique `catalogue_id`'s geometry, accessors, PBR materials, and textures into the
master `GltfBuilder` **once**, then instances lightweight node references for every placement
at exact world coordinates `(wx, z_m, -wy)` and heading `pi - radians(rotation_deg)` — matching
`viewer_3d`'s `furnitureManager.js` normalization and placement math identically.
"""

from __future__ import annotations

import copy
import json
import math
import re
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from glb_export.gltf_writer import GltfBuilder, quat_from_axis_y
from glb_export.mesh_ops import make_box_mesh
from viewer_3d.furniture import DEFAULT_GLB_CACHE_DIR, load_optimized_glb

_GLB_MAGIC = 0x46546C67
_GLB_CHUNK_JSON = 0x4E4F534A
_GLB_CHUNK_BIN = 0x004E4942


def _parse_glb(raw: bytes) -> Tuple[Dict[str, Any], bytes]:
    if len(raw) < 28:
        raise ValueError("GLB buffer too short.")
    magic, version, _total_len = struct.unpack_from("<3I", raw, 0)
    if magic != _GLB_MAGIC or version != 2:
        raise ValueError("Invalid glTF 2.0 GLB header.")
    json_len, json_type = struct.unpack_from("<2I", raw, 12)
    if json_type != _GLB_CHUNK_JSON:
        raise ValueError("Missing GLB JSON chunk.")
    gltf = json.loads(raw[20 : 20 + json_len].decode("utf-8"))
    bin_hdr_off = 20 + json_len
    bin_bytes = b""
    if bin_hdr_off + 8 <= len(raw):
        bin_len, bin_type = struct.unpack_from("<2I", raw, bin_hdr_off)
        if bin_type == _GLB_CHUNK_BIN:
            bin_bytes = raw[bin_hdr_off + 8 : bin_hdr_off + 8 + bin_len]
    return gltf, bin_bytes


def _node_local_matrix(node: Dict[str, Any]) -> np.ndarray:
    """Compute column-major glTF node local 4x4 transform matrix (returned in standard row-major form)."""
    if "matrix" in node and len(node["matrix"]) == 16:
        # glTF stores 4x4 matrices column-major
        return np.asarray(node["matrix"], dtype=np.float64).reshape((4, 4), order="F")

    t = node.get("translation") or [0.0, 0.0, 0.0]
    r = node.get("rotation") or [0.0, 0.0, 0.0, 1.0]
    s = node.get("scale") or [1.0, 1.0, 1.0]

    qx, qy, qz, qw = float(r[0]), float(r[1]), float(r[2]), float(r[3])
    rot = np.array(
        [
            [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw), 0.0],
            [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw), 0.0],
            [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy), 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    scl = np.diag([float(s[0]), float(s[1]), float(s[2]), 1.0])
    mat = rot @ scl
    mat[0, 3] = float(t[0])
    mat[1, 3] = float(t[1])
    mat[2, 3] = float(t[2])
    return mat


def _rot_y_matrix(angle_rad: float) -> np.ndarray:
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    return np.array(
        [
            [c, 0.0, s, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [-s, 0.0, c, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def _compute_subscene_aabb(
    gltf: Dict[str, Any],
    root_node_indices: Sequence[int],
    pre_matrix: np.ndarray,
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Compute exact 3D AABB `(min_xyz, max_xyz)` from accessor `min`/`max` bounds across the node tree."""
    nodes = gltf.get("nodes") or []
    meshes = gltf.get("meshes") or []
    accessors = gltf.get("accessors") or []

    min_v = np.array([math.inf, math.inf, math.inf], dtype=np.float64)
    max_v = np.array([-math.inf, -math.inf, -math.inf], dtype=np.float64)
    found = False

    def _visit(n_idx: int, parent_mat: np.ndarray) -> None:
        nonlocal found, min_v, max_v
        if n_idx < 0 or n_idx >= len(nodes):
            return
        node = nodes[n_idx]
        world_mat = parent_mat @ _node_local_matrix(node)
        m_idx = node.get("mesh")
        if isinstance(m_idx, int) and 0 <= m_idx < len(meshes):
            for prim in meshes[m_idx].get("primitives") or ():
                pos_acc_idx = (prim.get("attributes") or {}).get("POSITION")
                if not isinstance(pos_acc_idx, int) or pos_acc_idx >= len(accessors):
                    continue
                acc = accessors[pos_acc_idx]
                amin = acc.get("min")
                amax = acc.get("max")
                if isinstance(amin, list) and isinstance(amax, list) and len(amin) >= 3 and len(amax) >= 3:
                    xs = (float(amin[0]), float(amax[0]))
                    ys = (float(amin[1]), float(amax[1]))
                    zs = (float(amin[2]), float(amax[2]))
                    corners = np.array(
                        [[x, y, z, 1.0] for x in xs for y in ys for z in zs],
                        dtype=np.float64,
                    )
                    transformed = (world_mat @ corners.T).T[:, :3]
                    min_v = np.minimum(min_v, transformed.min(axis=0))
                    max_v = np.maximum(max_v, transformed.max(axis=0))
                    found = True
        for child_idx in node.get("children") or ():
            _visit(int(child_idx), world_mat)

    for r_idx in root_node_indices:
        _visit(int(r_idx), pre_matrix)
    return (min_v, max_v) if found else None


@dataclass
class _MergedAssetTemplate:
    """Reusable node subtree description referencing already-merged meshes in `GltfBuilder`."""

    catalogue_id: str
    root_indices: List[int]
    sub_nodes: List[Dict[str, Any]]  # Each dict has remapped `mesh` index and local TRS/matrix/children
    norm_matrix_col_major: List[float]  # 16 floats (glTF column-major) aligning asset to centered Y=0 canonical box


class FurnitureGlbMerger:
    """Merges unique furniture GLB assets once into `GltfBuilder` and instances them per placement."""

    def __init__(
        self,
        builder: GltfBuilder,
        *,
        base_dir: Optional[Path] = None,
        furniture_tex_size: int = 512,
        glb_cache_dir: Optional[Path] = DEFAULT_GLB_CACHE_DIR,
    ) -> None:
        self.builder = builder
        self.base_dir = base_dir
        self.furniture_tex_size = int(furniture_tex_size)
        self.glb_cache_dir = glb_cache_dir
        self._templates: Dict[str, _MergedAssetTemplate] = {}
        self.unique_assets_loaded: int = 0
        self.instances_placed: int = 0
        self.fallback_placeholders: int = 0

    def _merge_glb_once(self, catalogue_id: str, item_spec: Dict[str, Any]) -> Optional[_MergedAssetTemplate]:
        cached = self._templates.get(catalogue_id)
        if cached is not None:
            return cached

        asset_ref = item_spec.get("asset_ref")
        if not isinstance(asset_ref, dict):
            return None

        try:
            glb_bytes, _etag = load_optimized_glb(
                catalogue_id,
                asset_ref,
                base_dir=self.base_dir,
                max_tex_size=self.furniture_tex_size,
                cache_dir=self.glb_cache_dir,
            )
            gltf, bin_bytes = _parse_glb(glb_bytes)
        except Exception:
            return None

        src_bvs = gltf.get("bufferViews") or []
        src_accs = gltf.get("accessors") or []
        src_imgs = gltf.get("images") or []
        src_samplers = gltf.get("samplers") or []
        src_texs = gltf.get("textures") or []
        src_mats = gltf.get("materials") or []
        src_meshes = gltf.get("meshes") or []
        src_nodes = gltf.get("nodes") or []
        src_scenes = gltf.get("scenes") or []

        if not src_meshes or not src_nodes:
            return None

        # Identify which bufferViews belong solely to embedded images (handled via builder.add_image)
        img_bv_indices = {
            int(img["bufferView"])
            for img in src_imgs
            if isinstance(img, dict) and isinstance(img.get("bufferView"), int)
        }

        # 1. Copy non-image bufferViews into master BIN
        bv_remap: Dict[int, int] = {}
        for i, bv in enumerate(src_bvs):
            if i in img_bv_indices:
                continue
            off = int(bv.get("byteOffset", 0))
            ln = int(bv.get("byteLength", 0))
            if off < 0 or ln <= 0 or off + ln > len(bin_bytes):
                continue
            chunk = bin_bytes[off : off + ln]
            bv_remap[i] = self.builder.append_bin(
                chunk,
                target=bv.get("target"),
                byte_stride=bv.get("byteStride"),
            )

        # 2. Remap accessors
        acc_remap: Dict[int, int] = {}
        for i, acc in enumerate(src_accs):
            if not isinstance(acc, dict):
                continue
            new_acc = copy.deepcopy(acc)
            if "bufferView" in new_acc:
                old_bv = int(new_acc["bufferView"])
                if old_bv not in bv_remap:
                    continue
                new_acc["bufferView"] = bv_remap[old_bv]
            if isinstance(new_acc.get("sparse"), dict):
                sp = new_acc["sparse"]
                if isinstance(sp.get("indices"), dict) and "bufferView" in sp["indices"]:
                    sp["indices"]["bufferView"] = bv_remap.get(int(sp["indices"]["bufferView"]), 0)
                if isinstance(sp.get("values"), dict) and "bufferView" in sp["values"]:
                    sp["values"]["bufferView"] = bv_remap.get(int(sp["values"]["bufferView"]), 0)
            acc_remap[i] = len(self.builder.accessors)
            self.builder.accessors.append(new_acc)

        # 3. Remap samplers, images, textures
        sampler_remap: Dict[int, int] = {}
        for i, sm in enumerate(src_samplers):
            if isinstance(sm, dict):
                sampler_remap[i] = self.builder.add_sampler(sm)

        img_remap: Dict[int, int] = {}
        safe_cid = catalogue_id.replace(":", "_")
        for i, img in enumerate(src_imgs):
            if not isinstance(img, dict) or not isinstance(img.get("bufferView"), int):
                continue
            old_bv = int(img["bufferView"])
            if old_bv < 0 or old_bv >= len(src_bvs):
                continue
            bv = src_bvs[old_bv]
            off = int(bv.get("byteOffset", 0))
            ln = int(bv.get("byteLength", 0))
            if off < 0 or ln <= 0 or off + ln > len(bin_bytes):
                continue
            mime = str(img.get("mimeType") or "image/jpeg")
            img_remap[i] = self.builder.add_image(bin_bytes[off : off + ln], mime, name=f"furn_{safe_cid}_{i}")

        tex_remap: Dict[int, int] = {}
        for i, tex in enumerate(src_texs):
            if not isinstance(tex, dict):
                continue
            src_idx = tex.get("source")
            if not isinstance(src_idx, int) or src_idx not in img_remap:
                continue
            samp_idx = sampler_remap.get(int(tex["sampler"]), 0) if isinstance(tex.get("sampler"), int) else 0
            tex_remap[i] = self.builder.add_texture(img_remap[src_idx], samp_idx)

        def _remap_tex_info(obj: Any) -> Optional[Dict[str, Any]]:
            if not isinstance(obj, dict) or not isinstance(obj.get("index"), int):
                return None
            new_ti = copy.deepcopy(obj)
            old_t = int(new_ti["index"])
            if old_t not in tex_remap:
                return None
            new_ti["index"] = tex_remap[old_t]
            new_ti.pop("extensions", None)
            return new_ti

        # 4. Remap materials (clean glTF 2.0 core PBR)
        mat_remap: Dict[int, int] = {}
        for i, mat in enumerate(src_mats):
            if not isinstance(mat, dict):
                continue
            nm: Dict[str, Any] = {"name": f"{safe_cid}_mat_{i}"}
            pbr_in = mat.get("pbrMetallicRoughness")
            if isinstance(pbr_in, dict):
                pbr_out: Dict[str, Any] = {}
                if "baseColorFactor" in pbr_in:
                    pbr_out["baseColorFactor"] = list(pbr_in["baseColorFactor"])
                if "roughnessFactor" in pbr_in:
                    pbr_out["roughnessFactor"] = float(pbr_in["roughnessFactor"])
                if "metallicFactor" in pbr_in:
                    pbr_out["metallicFactor"] = float(pbr_in["metallicFactor"])
                bct = _remap_tex_info(pbr_in.get("baseColorTexture"))
                if bct:
                    pbr_out["baseColorTexture"] = bct
                mrt = _remap_tex_info(pbr_in.get("metallicRoughnessTexture"))
                if mrt:
                    pbr_out["metallicRoughnessTexture"] = mrt
                nm["pbrMetallicRoughness"] = pbr_out
            for slot in ("normalTexture", "occlusionTexture", "emissiveTexture"):
                ti = _remap_tex_info(mat.get(slot))
                if ti:
                    nm[slot] = ti
            if "emissiveFactor" in mat:
                nm["emissiveFactor"] = list(mat["emissiveFactor"])
            if "alphaMode" in mat:
                nm["alphaMode"] = mat["alphaMode"]
            if "alphaCutoff" in mat:
                nm["alphaCutoff"] = float(mat["alphaCutoff"])
            if mat.get("doubleSided"):
                nm["doubleSided"] = True
            mat_remap[i] = self.builder.add_material(nm)

        # 5. Remap meshes (ensuring POSITION min/max bounds & UV-less material safety)
        uvless_mat_cache: Dict[int, int] = {}

        def _get_uvless_material(orig_mat_idx: int) -> int:
            cached_m = uvless_mat_cache.get(orig_mat_idx)
            if cached_m is not None:
                return cached_m
            orig = self.builder.materials[orig_mat_idx]
            pbr_orig = orig.get("pbrMetallicRoughness") or {}
            clean_pbr: Dict[str, Any] = {}
            if "baseColorFactor" in pbr_orig:
                clean_pbr["baseColorFactor"] = list(pbr_orig["baseColorFactor"])
            if "roughnessFactor" in pbr_orig:
                clean_pbr["roughnessFactor"] = float(pbr_orig["roughnessFactor"])
            if "metallicFactor" in pbr_orig:
                clean_pbr["metallicFactor"] = float(pbr_orig["metallicFactor"])
            clean_mat: Dict[str, Any] = {
                "name": f"{orig.get('name', 'mat')}_solid",
                "pbrMetallicRoughness": clean_pbr,
            }
            for k in ("emissiveFactor", "alphaMode", "alphaCutoff", "doubleSided"):
                if k in orig:
                    clean_mat[k] = copy.deepcopy(orig[k])
            new_idx = self.builder.add_material(clean_mat)
            uvless_mat_cache[orig_mat_idx] = new_idx
            return new_idx

        mesh_remap: Dict[int, int] = {}
        for i, mesh in enumerate(src_meshes):
            if not isinstance(mesh, dict):
                continue
            new_prims: List[Dict[str, Any]] = []
            for prim in mesh.get("primitives") or ():
                if not isinstance(prim, dict):
                    continue
                attrs_in = prim.get("attributes") or {}
                attrs_out: Dict[str, int] = {}
                for k, old_a in attrs_in.items():
                    if isinstance(old_a, int) and old_a in acc_remap:
                        attrs_out[str(k)] = acc_remap[old_a]
                if "POSITION" not in attrs_out:
                    continue
                # Guarantee glTF 2.0 required min/max on POSITION accessor
                pos_acc = self.builder.accessors[attrs_out["POSITION"]]
                if ("min" not in pos_acc or "max" not in pos_acc) and pos_acc.get("componentType") == 5126:
                    bv_p = self.builder.buffer_views[pos_acc["bufferView"]]
                    p_off = int(bv_p.get("byteOffset", 0)) + int(pos_acc.get("byteOffset", 0))
                    p_cnt = int(pos_acc.get("count", 0))
                    p_stride = int(bv_p.get("byteStride") or 12)
                    if p_cnt > 0 and p_off + (p_cnt - 1) * p_stride + 12 <= len(self.builder._bin):
                        raw_p = memoryview(self.builder._bin)[p_off : p_off + (p_cnt - 1) * p_stride + 12]
                        if p_stride == 12:
                            arr_p = np.frombuffer(raw_p, dtype=np.float32).reshape((p_cnt, 3))
                        else:
                            arr_p = np.array(
                                [struct.unpack_from("<3f", raw_p, k * p_stride) for k in range(p_cnt)],
                                dtype=np.float32,
                            )
                        pos_acc["min"] = [float(x) for x in arr_p.min(axis=0)]
                        pos_acc["max"] = [float(x) for x in arr_p.max(axis=0)]

                np_dict: Dict[str, Any] = {"attributes": attrs_out, "mode": int(prim.get("mode", 4))}
                if isinstance(prim.get("indices"), int) and prim["indices"] in acc_remap:
                    np_dict["indices"] = acc_remap[prim["indices"]]
                if isinstance(prim.get("material"), int) and prim["material"] in mat_remap:
                    mapped_mat = mat_remap[prim["material"]]
                    if "TEXCOORD_0" not in attrs_out:
                        mobj = self.builder.materials[mapped_mat]
                        mpbr = mobj.get("pbrMetallicRoughness") or {}
                        has_tex = any(k in mpbr for k in ("baseColorTexture", "metallicRoughnessTexture")) or any(
                            k in mobj for k in ("normalTexture", "occlusionTexture", "emissiveTexture")
                        )
                        if has_tex:
                            mapped_mat = _get_uvless_material(mapped_mat)
                    np_dict["material"] = mapped_mat
                new_prims.append(np_dict)
            if new_prims:
                mesh_remap[i] = self.builder.add_mesh(f"{safe_cid}_mesh_{i}", new_prims)

        if not mesh_remap:
            return None

        # 6. Build reusable node template list + normalization matrix matching `furnitureManager.js`
        scene_idx = int(gltf.get("scene", 0))
        if 0 <= scene_idx < len(src_scenes):
            root_indices = [int(x) for x in (src_scenes[scene_idx].get("nodes") or ())]
        else:
            root_indices = list(range(len(src_nodes)))

        front_axis = str(asset_ref.get("front_axis") or "+Z").upper()
        pre_rot_angle = 0.0
        if front_axis == "-Z":
            pre_rot_angle = math.pi
        elif front_axis == "+X":
            pre_rot_angle = -0.5 * math.pi
        elif front_axis == "-X":
            pre_rot_angle = 0.5 * math.pi
        pre_mat = _rot_y_matrix(pre_rot_angle)

        aabb = _compute_subscene_aabb(gltf, root_indices, pre_mat)
        norm_mat = pre_mat.copy()
        if aabb is not None:
            min_v, max_v = aabb
            center = 0.5 * (min_v + max_v)
            size = max_v - min_v
            t_mat = np.eye(4, dtype=np.float64)
            t_mat[0, 3] = -center[0]
            t_mat[1, 3] = -min_v[1]
            t_mat[2, 3] = -center[2]
            norm_mat = t_mat @ norm_mat

            dims = item_spec.get("dimensions_m") or {}
            if size[0] > 1e-4 and size[1] > 1e-4 and size[2] > 1e-4:
                tw = float(dims.get("width") or size[0])
                th = float(dims.get("height") or size[1])
                td = float(dims.get("depth") or size[2])
                rx, ry, rz = tw / size[0], th / size[1], td / size[2]
                if abs(rx - 1.0) > 0.2 or abs(ry - 1.0) > 0.2 or abs(rz - 1.0) > 0.2:
                    s_mat = np.diag([rx, ry, rz, 1.0])
                    norm_mat = s_mat @ norm_mat

        sub_nodes: List[Dict[str, Any]] = []
        for nd in src_nodes:
            copy_nd: Dict[str, Any] = {}
            if nd.get("name"):
                copy_nd["name"] = str(nd["name"])
            if isinstance(nd.get("mesh"), int) and nd["mesh"] in mesh_remap:
                copy_nd["mesh"] = mesh_remap[nd["mesh"]]
            for key in ("matrix", "translation", "rotation", "scale"):
                if key in nd:
                    copy_nd[key] = list(nd[key])
            if nd.get("children"):
                copy_nd["children"] = [int(c) for c in nd["children"]]
            sub_nodes.append(copy_nd)

        tmpl = _MergedAssetTemplate(
            catalogue_id=catalogue_id,
            root_indices=root_indices,
            sub_nodes=sub_nodes,
            norm_matrix_col_major=[round(float(x), 7) for x in norm_mat.reshape(-1, order="F")],
        )
        self._templates[catalogue_id] = tmpl
        self.unique_assets_loaded += 1
        return tmpl

    def add_furniture_instance(
        self,
        item: Dict[str, Any],
        *,
        parent_node_idx: int,
        fallback_mat_idx: int,
    ) -> int:
        """Instantiate one furniture placement under `parent_node_idx` and return its node index."""
        rid = str(item.get("room_id") or "room")
        iid = str(item.get("instance_id") or f"item_{self.instances_placed}")
        cid = str(item.get("catalogue_id") or "").strip()
        pos = item.get("world_position_m") or [0.0, 0.0, 0.0]
        wx, wy, wz = float(pos[0]), float(pos[1]), float(pos[2])
        rot_deg = float(item.get("rotation_deg") or 0.0)
        rot_y = math.pi - math.radians(rot_deg)

        inst_node = self.builder.add_node(
            f"{rid}__{iid}",
            translation=[round(wx, 5), round(wz, 5), round(-wy, 5)],
            rotation=quat_from_axis_y(rot_y),
            parent=parent_node_idx,
        )

        tmpl = self._merge_glb_once(cid, item) if cid else None
        if tmpl is not None:
            norm_node = self.builder.add_node(
                f"{iid}_norm",
                matrix=tmpl.norm_matrix_col_major,
                parent=inst_node,
            )

            def _clone_subtree(src_idx: int, target_parent: int) -> None:
                if src_idx < 0 or src_idx >= len(tmpl.sub_nodes):
                    return
                nd = tmpl.sub_nodes[src_idx]
                raw_sub_name = re.sub(r"[^A-Za-z0-9._-]+", "_", str(nd.get("name") or f"part_{src_idx}")).strip("._-") or f"part_{src_idx}"
                unique_sub_name = f"{iid}_{raw_sub_name}"
                new_idx = self.builder.add_node(
                    unique_sub_name,
                    mesh=nd.get("mesh"),
                    matrix=nd.get("matrix"),
                    translation=nd.get("translation"),
                    rotation=nd.get("rotation"),
                    scale=nd.get("scale"),
                    parent=target_parent,
                )
                for ch in nd.get("children") or ():
                    _clone_subtree(int(ch), new_idx)

            for r_idx in tmpl.root_indices:
                _clone_subtree(r_idx, norm_node)
        else:
            # Clean bounding-box fallback when asset_ref is missing/unreadable
            dims = item.get("dimensions_m") or {}
            w = max(0.05, float(dims.get("width") or 0.5))
            h = max(0.05, float(dims.get("height") or 0.5))
            d = max(0.05, float(dims.get("depth") or 0.5))
            box = make_box_mesh(w, h, d, center=(0.0, 0.5 * h, 0.0))
            prim = self.builder.add_trimesh_primitive(
                box.positions, box.normals, box.uvs, box.indices, material_idx=fallback_mat_idx
            )
            m_idx = self.builder.add_mesh(f"{rid}__{iid}_placeholder", [prim])
            self.builder.add_node(f"{iid}_placeholder", mesh=m_idx, parent=inst_node)
            self.fallback_placeholders += 1

        self.instances_placed += 1
        return inst_node
