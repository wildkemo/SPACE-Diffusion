"""Zero-dependency, spec-compliant glTF 2.0 binary (`.glb`) and unpacked (`.gltf` + `textures/`) writer.

Follows the official glTF 2.0 specification:
- 4-byte aligned `bufferViews` with exact `byteOffset` and `byteLength`
- Required `min` / `max` bounds on all `POSITION` accessors
- Automatic `UNSIGNED_SHORT` (5123) vs `UNSIGNED_INT` (5125) index accessors
- Content-hash deduplication for textures & images
- Clean support for both self-contained `.glb` and `--unpacked` `.gltf` + `.bin` + `textures/`
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import struct
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

_GLB_MAGIC = 0x46546C67  # b"glTF"
_GLB_CHUNK_JSON = 0x4E4F534A  # b"JSON"
_GLB_CHUNK_BIN = 0x004E4942  # b"BIN\0"

# glTF 2.0 component types & buffer targets
COMP_BYTE = 5120
COMP_UBYTE = 5121
COMP_SHORT = 5122
COMP_USHORT = 5123
COMP_UINT = 5125
COMP_FLOAT = 5126

TARGET_ARRAY_BUFFER = 34962
TARGET_ELEMENT_ARRAY_BUFFER = 34963


def _pad4(data: bytes, pad_byte: bytes = b"\x00") -> bytes:
    rem = len(data) % 4
    if rem == 0:
        return data
    return data + pad_byte * (4 - rem)


def _sanitize_filename(name: str) -> str:
    clean = re.sub(r"[^A-Za-z0-9._-]+", "_", str(name or "tex")).strip("._-")
    return clean[:80] or "tex"


def quat_from_axis_y(angle_rad: float) -> List[float]:
    """Return unit glTF quaternion `[x, y, z, w]` for a right-handed rotation around +Y."""
    half = 0.5 * float(angle_rad)
    return [0.0, round(math.sin(half), 7), 0.0, round(math.cos(half), 7)]


def quat_from_axis_x(angle_rad: float) -> List[float]:
    """Return unit glTF quaternion `[x, y, z, w]` for a right-handed rotation around +X."""
    half = 0.5 * float(angle_rad)
    return [round(math.sin(half), 7), 0.0, 0.0, round(math.cos(half), 7)]


class GltfBuilder:
    """Incremental glTF 2.0 scene builder with automatic binary packing and deduplication."""

    def __init__(self, generator: str = "ResPlan glb_export 1.0") -> None:
        self.generator = generator
        self._bin = bytearray()
        self.buffer_views: List[Dict[str, Any]] = []
        self.accessors: List[Dict[str, Any]] = []
        self.samplers: List[Dict[str, Any]] = [
            {
                # Default sampler 0: linear mipmap + repeat wrapping
                "magFilter": 9729,
                "minFilter": 9987,
                "wrapS": 10497,
                "wrapT": 10497,
            }
        ]
        # Each image record stores: {name, mimeType, bytes, hash}
        self._image_records: List[Dict[str, Any]] = []
        self._image_hash_to_idx: Dict[str, int] = {}
        self.textures: List[Dict[str, Any]] = []
        self._tex_key_to_idx: Dict[Tuple[int, int], int] = {}
        self.materials: List[Dict[str, Any]] = []
        self.meshes: List[Dict[str, Any]] = []
        self.nodes: List[Dict[str, Any]] = []
        self.scene_roots: List[int] = []

    def append_bin(self, raw: bytes, target: Optional[int] = None, byte_stride: Optional[int] = None) -> int:
        """Append 4-byte aligned raw bytes into the BIN buffer and return the new `bufferView` index."""
        pad = (-len(self._bin)) % 4
        if pad:
            self._bin.extend(b"\x00" * pad)
        offset = len(self._bin)
        self._bin.extend(raw)
        bv: Dict[str, Any] = {
            "buffer": 0,
            "byteOffset": offset,
            "byteLength": len(raw),
        }
        if target is not None:
            bv["target"] = int(target)
        if byte_stride is not None:
            bv["byteStride"] = int(byte_stride)
        idx = len(self.buffer_views)
        self.buffer_views.append(bv)
        return idx

    def add_accessor(
        self,
        array: np.ndarray,
        accessor_type: str,
        *,
        component_type: int,
        target: Optional[int] = None,
        include_bounds: bool = False,
        normalized: bool = False,
    ) -> int:
        """Pack a contiguous NumPy array into BIN + bufferView + accessor and return accessor index."""
        arr = np.ascontiguousarray(array)
        bv_idx = self.append_bin(arr.tobytes(), target=target)
        acc: Dict[str, Any] = {
            "bufferView": bv_idx,
            "byteOffset": 0,
            "componentType": int(component_type),
            "count": int(arr.shape[0]),
            "type": accessor_type,
        }
        if normalized:
            acc["normalized"] = True
        if include_bounds and arr.shape[0] > 0:
            if arr.ndim == 1:
                acc["min"] = [float(arr.min())]
                acc["max"] = [float(arr.max())]
            else:
                acc["min"] = [float(x) for x in arr.min(axis=0)]
                acc["max"] = [float(x) for x in arr.max(axis=0)]
        idx = len(self.accessors)
        self.accessors.append(acc)
        return idx

    def add_sampler(self, sampler_dict: Dict[str, Any]) -> int:
        for i, existing in enumerate(self.samplers):
            if existing == sampler_dict:
                return i
        idx = len(self.samplers)
        self.samplers.append(dict(sampler_dict))
        return idx

    def add_image(self, img_bytes: bytes, mime_type: str, name: str = "image") -> int:
        """Register an image (deduplicated by SHA-256 content hash) and return its image index."""
        digest = hashlib.sha256(img_bytes).hexdigest()[:16]
        existing = self._image_hash_to_idx.get(digest)
        if existing is not None:
            return existing
        idx = len(self._image_records)
        self._image_records.append(
            {
                "name": _sanitize_filename(name),
                "mimeType": str(mime_type),
                "bytes": bytes(img_bytes),
                "hash": digest,
            }
        )
        self._image_hash_to_idx[digest] = idx
        return idx

    def add_texture(self, image_idx: int, sampler_idx: int = 0) -> int:
        key = (int(image_idx), int(sampler_idx))
        existing = self._tex_key_to_idx.get(key)
        if existing is not None:
            return existing
        idx = len(self.textures)
        self.textures.append({"source": int(image_idx), "sampler": int(sampler_idx)})
        self._tex_key_to_idx[key] = idx
        return idx

    def add_material(self, mat_dict: Dict[str, Any]) -> int:
        idx = len(self.materials)
        self.materials.append(mat_dict)
        return idx

    def add_trimesh_primitive(
        self,
        positions: np.ndarray,
        normals: np.ndarray,
        uvs: Optional[np.ndarray],
        indices: np.ndarray,
        material_idx: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Pack one indexed triangle primitive into accessors and return a glTF primitive dict."""
        pos_f32 = np.ascontiguousarray(positions, dtype=np.float32)
        norm_f32 = np.ascontiguousarray(normals, dtype=np.float32)
        pos_acc = self.add_accessor(
            pos_f32,
            "VEC3",
            component_type=COMP_FLOAT,
            target=TARGET_ARRAY_BUFFER,
            include_bounds=True,
        )
        norm_acc = self.add_accessor(
            norm_f32,
            "VEC3",
            component_type=COMP_FLOAT,
            target=TARGET_ARRAY_BUFFER,
        )
        attrs: Dict[str, int] = {"POSITION": pos_acc, "NORMAL": norm_acc}
        if uvs is not None:
            uv_f32 = np.ascontiguousarray(uvs, dtype=np.float32)
            attrs["TEXCOORD_0"] = self.add_accessor(
                uv_f32,
                "VEC2",
                component_type=COMP_FLOAT,
                target=TARGET_ARRAY_BUFFER,
            )

        idx_flat = np.ascontiguousarray(indices).reshape(-1)
        if pos_f32.shape[0] <= 65535:
            idx_arr = idx_flat.astype(np.uint16, copy=False)
            idx_comp = COMP_USHORT
        else:
            idx_arr = idx_flat.astype(np.uint32, copy=False)
            idx_comp = COMP_UINT

        idx_acc = self.add_accessor(
            idx_arr,
            "SCALAR",
            component_type=idx_comp,
            target=TARGET_ELEMENT_ARRAY_BUFFER,
        )
        prim: Dict[str, Any] = {"attributes": attrs, "indices": idx_acc, "mode": 4}
        if material_idx is not None:
            prim["material"] = int(material_idx)
        return prim

    def add_mesh(self, name: str, primitives: List[Dict[str, Any]]) -> int:
        idx = len(self.meshes)
        self.meshes.append({"name": str(name), "primitives": primitives})
        return idx

    def add_node(
        self,
        name: str,
        *,
        mesh: Optional[int] = None,
        translation: Optional[Sequence[float]] = None,
        rotation: Optional[Sequence[float]] = None,
        scale: Optional[Sequence[float]] = None,
        matrix: Optional[Sequence[float]] = None,
        children: Optional[Sequence[int]] = None,
        parent: Optional[int] = None,
    ) -> int:
        node: Dict[str, Any] = {"name": str(name)}
        if mesh is not None:
            node["mesh"] = int(mesh)
        if matrix is not None:
            node["matrix"] = [float(x) for x in matrix]
        else:
            if translation is not None:
                node["translation"] = [float(x) for x in translation]
            if rotation is not None:
                node["rotation"] = [float(x) for x in rotation]
            if scale is not None:
                node["scale"] = [float(x) for x in scale]
        if children:
            node["children"] = [int(c) for c in children]

        idx = len(self.nodes)
        self.nodes.append(node)
        if parent is not None:
            pnode = self.nodes[int(parent)]
            pnode.setdefault("children", []).append(idx)
        return idx

    def _assemble_document(
        self,
        *,
        unpacked_dir: Optional[Path] = None,
        bin_filename: Optional[str] = None,
    ) -> Tuple[Dict[str, Any], bytes, List[Path]]:
        """Finalize glTF JSON + BIN bytes; writes external textures if `unpacked_dir` is provided."""
        bin_copy = bytearray(self._bin)
        bvs_copy = [dict(bv) for bv in self.buffer_views]
        images_json: List[Dict[str, Any]] = []
        written_textures: List[Path] = []

        if unpacked_dir is not None:
            tex_dir = unpacked_dir / "textures"
            if self._image_records:
                tex_dir.mkdir(parents=True, exist_ok=True)
            used_names: set[str] = set()
            for rec in self._image_records:
                ext = ".png" if "png" in rec["mimeType"].lower() else ".jpg"
                stem = rec["name"]
                cand = f"{stem}{ext}"
                if cand in used_names:
                    cand = f"{stem}_{rec['hash'][:8]}{ext}"
                used_names.add(cand)
                out_tex = tex_dir / cand
                out_tex.write_bytes(rec["bytes"])
                written_textures.append(out_tex)
                images_json.append({"name": rec["name"], "uri": f"textures/{cand}", "mimeType": rec["mimeType"]})
        else:
            for rec in self._image_records:
                pad = (-len(bin_copy)) % 4
                if pad:
                    bin_copy.extend(b"\x00" * pad)
                off = len(bin_copy)
                bin_copy.extend(rec["bytes"])
                bv_idx = len(bvs_copy)
                bvs_copy.append({"buffer": 0, "byteOffset": off, "byteLength": len(rec["bytes"])})
                images_json.append({"name": rec["name"], "bufferView": bv_idx, "mimeType": rec["mimeType"]})

        # Pad final BIN chunk to 4 bytes
        pad_end = (-len(bin_copy)) % 4
        if pad_end:
            bin_copy.extend(b"\x00" * pad_end)

        buf_entry: Dict[str, Any] = {"byteLength": len(bin_copy)}
        if bin_filename is not None:
            buf_entry["uri"] = bin_filename

        doc: Dict[str, Any] = {
            "asset": {"version": "2.0", "generator": self.generator},
            "scene": 0,
            "scenes": [{"name": "FloorplanScene", "nodes": list(self.scene_roots)}],
        }
        if self.nodes:
            doc["nodes"] = self.nodes
        if self.meshes:
            doc["meshes"] = self.meshes
        if self.materials:
            doc["materials"] = self.materials
        if self.accessors:
            doc["accessors"] = self.accessors
        if bvs_copy:
            doc["bufferViews"] = bvs_copy
        if len(bin_copy) > 0:
            doc["buffers"] = [buf_entry]
        if images_json:
            doc["images"] = images_json
        if self.textures:
            doc["textures"] = self.textures
        if self.samplers and self.textures:
            doc["samplers"] = self.samplers
        return doc, bytes(bin_copy), written_textures

    def to_glb_bytes(self) -> bytes:
        """Serialize the complete scene into a self-contained glTF 2.0 `.glb` byte buffer."""
        doc, bin_bytes, _ = self._assemble_document(unpacked_dir=None, bin_filename=None)
        json_bytes = _pad4(json.dumps(doc, separators=(",", ":")).encode("utf-8"), b" ")
        total_len = 12 + 8 + len(json_bytes) + 8 + len(bin_bytes)

        out = bytearray(total_len)
        struct.pack_into("<3I", out, 0, _GLB_MAGIC, 2, total_len)
        struct.pack_into("<2I", out, 12, len(json_bytes), _GLB_CHUNK_JSON)
        out[20 : 20 + len(json_bytes)] = json_bytes
        bin_hdr_off = 20 + len(json_bytes)
        struct.pack_into("<2I", out, bin_hdr_off, len(bin_bytes), _GLB_CHUNK_BIN)
        out[bin_hdr_off + 8 :] = bin_bytes
        return bytes(out)

    def write_glb(self, out_path: Union[str, Path]) -> Path:
        """Atomically write a self-contained `.glb` file."""
        target = Path(out_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        glb_bytes = self.to_glb_bytes()
        fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent))
        try:
            with os.fdopen(fd, "wb") as fh:
                fh.write(glb_bytes)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_name, target)
        except Exception:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise
        return target

    def write_unpacked_gltf(self, out_path: Union[str, Path]) -> Tuple[Path, Path, List[Path]]:
        """Write an unpacked `.gltf` + `.bin` + `textures/` folder for easy texture editing in 3ds Max."""
        target = Path(out_path)
        if target.suffix.lower() != ".gltf":
            target = target.with_suffix(".gltf")
        target.parent.mkdir(parents=True, exist_ok=True)
        bin_name = f"{target.stem}.bin"
        bin_path = target.parent / bin_name

        doc, bin_bytes, tex_paths = self._assemble_document(
            unpacked_dir=target.parent,
            bin_filename=bin_name,
        )
        if bin_bytes:
            bin_path.write_bytes(bin_bytes)
        serialized = json.dumps(doc, indent=2) + "\n"
        fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(serialized)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_name, target)
        except Exception:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise
        return target, bin_path, tex_paths
