"""Furniture plan discovery, coordinate transforms, O(1) GLB loading, and texture optimization for `viewer_3d`.

Strictly decoupled from PyTorch, `condiffplan`, `psycopg`, `ezdxf`, and `ifcopenshell`.
Uses Python stdlib + NumPy, with optional Pillow for fast server-side GLB texture downscaling.
"""

from __future__ import annotations

import copy
import hashlib
import io
import json
import math
import os
import re
import struct
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_GLB_CACHE_DIR = Path(__file__).resolve().parents[2] / ".furniture_glb_cache"
DEFAULT_AMBIENTCG_DIR = _REPO_ROOT / "assets" / "ambientcg"

PROCEDURAL_FINISH_CATALOG: List[Dict[str, Any]] = [
    {"finish_type": "paint", "label": "Paint", "surfaces": ["wall", "ceiling"], "has_accent": False},
    {"finish_type": "limewash", "label": "Limewash", "surfaces": ["wall", "ceiling"], "has_accent": False},
    {"finish_type": "venetian_plaster", "label": "Venetian Plaster", "surfaces": ["wall", "ceiling"], "has_accent": False},
    {"finish_type": "wood_slats", "label": "Fluted Wood Slats", "surfaces": ["wall", "ceiling"], "has_accent": True},
    {"finish_type": "wainscoting", "label": "Wainscoting Paneling", "surfaces": ["wall"], "has_accent": True},
    {"finish_type": "wallpaper_stripes", "label": "Wallpaper · Stripes", "surfaces": ["wall"], "has_accent": True},
    {"finish_type": "wallpaper_herringbone", "label": "Wallpaper · Herringbone", "surfaces": ["wall"], "has_accent": True},
    {"finish_type": "wallpaper_geometric", "label": "Wallpaper · Geometric", "surfaces": ["wall"], "has_accent": True},
    {"finish_type": "wallpaper_botanical", "label": "Wallpaper · Botanical", "surfaces": ["wall"], "has_accent": True},
    {"finish_type": "wallpaper_grasscloth", "label": "Wallpaper · Grasscloth", "surfaces": ["wall"], "has_accent": True},
    {"finish_type": "wallpaper_damask", "label": "Wallpaper · Damask", "surfaces": ["wall"], "has_accent": True},
    {"finish_type": "wallpaper_terrazzo", "label": "Wallpaper · Terrazzo", "surfaces": ["wall", "floor"], "has_accent": True},
]

_AMBIENTCG_INDEX_CACHE: Dict[Path, Tuple[int, List[Dict[str, Any]], Dict[str, Dict[str, Any]]]] = {}

_GLB_MAGIC = 0x46546C67  # b"glTF"
_GLB_CHUNK_JSON = 0x4E4F534A  # b"JSON"
_GLB_CHUNK_BIN = 0x004E4942  # b"BIN\0"


def is_furnished_plan_payload(payload: Any) -> bool:
    """Return True if a decoded JSON dict is an assembled `furnished_plan.json` payload."""
    if not isinstance(payload, dict):
        return False
    return (
        isinstance(payload.get("furniture"), list)
        and isinstance(payload.get("rooms"), list)
        and (
            isinstance(payload.get("boundary_polygon"), list)
            or (
                len(payload["rooms"]) > 0
                and isinstance(payload["rooms"][0], dict)
                and "centerline_polygon" in payload["rooms"][0]
            )
        )
    )


def furnished_plan_to_raw_floorplan(fp_payload: Dict[str, Any]) -> Dict[str, Any]:
    """Convert an assembled `furnished_plan.json` into a `VectorFloorplan`-compatible dict for `viewer_3d`."""
    plan_id = str(fp_payload.get("plan_id") or "furnished_plan")
    geom_cfg = fp_payload.get("geometry_config") or {}
    site = copy.deepcopy(fp_payload.get("site") or {})
    if "ext_wall_m" not in site and geom_cfg.get("ext_wall_m") is not None:
        site["ext_wall_m"] = float(geom_cfg["ext_wall_m"])
    if "int_wall_m" not in site and geom_cfg.get("int_wall_m") is not None:
        site["int_wall_m"] = float(geom_cfg["int_wall_m"])

    boundary_poly = fp_payload.get("boundary_polygon") or []
    boundary_elem = {
        "id": "boundary",
        "type": "boundary",
        "is_fixed": True,
        "coords": [[float(p[0]), float(p[1])] for p in boundary_poly],
    }

    rooms_out: List[Dict[str, Any]] = []
    for rm in fp_payload.get("rooms") or ():
        if not isinstance(rm, dict):
            continue
        poly = rm.get("centerline_polygon") or rm.get("coords") or rm.get("clear_polygon") or []
        if len(poly) < 3:
            continue
        rooms_out.append(
            {
                "id": str(rm.get("room_id") or rm.get("id") or f"room_{len(rooms_out)}"),
                "type": str(rm.get("room_type") or rm.get("type") or "living"),
                "is_fixed": False,
                "coords": [[float(p[0]), float(p[1])] for p in poly],
            }
        )

    openings_out: List[Dict[str, Any]] = []
    for op in fp_payload.get("openings") or ():
        if not isinstance(op, dict):
            continue
        if isinstance(op.get("coords"), list) and len(op["coords"]) >= 3:
            coords = [[float(p[0]), float(p[1])] for p in op["coords"]]
        else:
            center = op.get("center") or [0.0, 0.0]
            tangent = op.get("tangent") or [1.0, 0.0]
            normal = op.get("normal") or [0.0, 1.0]
            t_vec = np.asarray(tangent, dtype=np.float64)
            t_len = float(np.linalg.norm(t_vec))
            t_u = t_vec / t_len if t_len > 1e-6 else np.array([1.0, 0.0])
            n_vec = np.asarray(normal, dtype=np.float64)
            n_len = float(np.linalg.norm(n_vec))
            n_u = n_vec / n_len if n_len > 1e-6 else np.array([-t_u[1], t_u[0]])

            hw = 0.5 * float(op.get("width_m") or 0.9)
            ht = 0.5 * float(op.get("wall_depth_m") or 0.14)
            c = np.asarray(center, dtype=np.float64)
            corners = [
                c - hw * t_u - ht * n_u,
                c + hw * t_u - ht * n_u,
                c + hw * t_u + ht * n_u,
                c - hw * t_u + ht * n_u,
            ]
            coords = [[round(float(p[0]), 5), round(float(p[1]), 5)] for p in corners]

        openings_out.append(
            {
                "id": str(op.get("id") or f"opening_{len(openings_out)}"),
                "type": str(op.get("type") or "door"),
                "is_fixed": False,
                "connected_rooms": list(op.get("connected_rooms") or ()),
                "coords": coords,
            }
        )

    edges_out = [
        {
            "source": str(e.get("source") or ""),
            "target": str(e.get("target") or ""),
            "type": str(e.get("type") or "adjacency"),
        }
        for e in (fp_payload.get("edges") or ())
        if isinstance(e, dict)
    ]

    return {
        "plan_id": plan_id,
        "site": site,
        "boundary": boundary_elem,
        "rooms": rooms_out,
        "openings": openings_out,
        "edges": edges_out,
    }


def discover_furnished_plan_path(
    active_plan_path: Path,
    plan_id: str,
    explicit_path: Optional[Union[str, Path]] = None,
) -> Optional[Path]:
    """Locate `furnished_plan.json` via explicit override or standard `room_plans/<plan_id>/` discovery."""
    if explicit_path is not None:
        ep = Path(explicit_path).resolve()
        if ep.is_dir():
            cand = ep / "furnished_plan.json"
            if cand.is_file():
                return cand
            raise FileNotFoundError(f"furnished_plan.json not found in {ep}")
        if ep.is_file():
            return ep
        raise FileNotFoundError(f"Furnished plan file not found: {ep}")

    if active_plan_path.name == "furnished_plan.json" and active_plan_path.is_file():
        return active_plan_path.resolve()

    stem = active_plan_path.stem
    pid = str(plan_id or stem).strip() or stem
    names = list(dict.fromkeys([pid, stem]))

    search_roots = [
        active_plan_path.parent / "room_plans",
        active_plan_path.parent,
        Path.cwd() / "room_plans",
        _REPO_ROOT / "room_plans",
    ]
    for root in search_roots:
        for name in names:
            cand = (root / name / "furnished_plan.json").resolve()
            if cand.is_file():
                return cand
    return None


def compute_world_footprint_corners(
    wx: float,
    wy: float,
    width_m: float,
    depth_m: float,
    rotation_deg: float,
) -> List[List[float]]:
    """Compute 4-corner CCW world footprint polygon matching `room_rep.resolver.compute_oriented_footprint`."""
    rad = math.radians(float(rotation_deg))
    fx, fy = math.sin(rad), math.cos(rad)
    rx, ry = math.cos(rad), -math.sin(rad)
    hw = 0.5 * float(width_m)
    hd = 0.5 * float(depth_m)
    return [
        [round(wx - hw * rx - hd * fx, 4), round(wy - hw * ry - hd * fy, 4)],
        [round(wx + hw * rx - hd * fx, 4), round(wy + hw * ry - hd * fy, 4)],
        [round(wx + hw * rx + hd * fx, 4), round(wy + hw * ry + hd * fy, 4)],
        [round(wx - hw * rx + hd * fx, 4), round(wy - hw * ry + hd * fy, 4)],
    ]


def _atomic_write_json(path: Path, payload: Dict[str, Any], indent: int = 2) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(payload, indent=indent) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(serialized)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def save_furnished_updates(
    furnished_plan_path: Path,
    base_furnished_payload: Dict[str, Any],
    original_furniture: List[Dict[str, Any]],
    updated_furniture: List[Dict[str, Any]],
) -> List[Path]:
    """Persist edited furniture placements to `furnished_plan.json` and sync modified `<room_id>.furniture.json` files."""
    written: List[Path] = []

    out_payload = copy.deepcopy(base_furnished_payload)
    out_payload["furniture"] = copy.deepcopy(updated_furniture)
    _atomic_write_json(furnished_plan_path, out_payload)
    written.append(furnished_plan_path)

    # Index room metadata (`world_origin`, `furniture_file`) from furnished_plan.json
    rooms_meta: Dict[str, Dict[str, Any]] = {}
    for rm in out_payload.get("rooms") or ():
        if isinstance(rm, dict) and rm.get("room_id"):
            rooms_meta[str(rm["room_id"])] = rm

    # Group original vs updated placements by room_id to identify which rooms changed
    orig_by_room: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for item in original_furniture:
        rid = str(item.get("room_id") or "")
        iid = str(item.get("instance_id") or "")
        if rid and iid:
            orig_by_room.setdefault(rid, {})[iid] = item

    upd_by_room: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for item in updated_furniture:
        rid = str(item.get("room_id") or "")
        iid = str(item.get("instance_id") or "")
        if rid and iid:
            upd_by_room.setdefault(rid, {})[iid] = item

    all_rooms = set(orig_by_room.keys()) | set(upd_by_room.keys())
    plan_dir = furnished_plan_path.parent

    for rid in sorted(all_rooms):
        orig_map = orig_by_room.get(rid, {})
        upd_map = upd_by_room.get(rid, {})
        if orig_map == upd_map:
            continue

        rm_meta = rooms_meta.get(rid, {})
        furn_fname = str(rm_meta.get("furniture_file") or f"{rid}.furniture.json")
        furn_file = plan_dir / furn_fname
        if not furn_file.is_file():
            continue

        try:
            room_furn_payload = json.loads(furn_file.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(room_furn_payload, dict) or not isinstance(room_furn_payload.get("placements"), list):
            continue

        world_origin = rm_meta.get("world_origin") or [0.0, 0.0]
        wx0, wy0 = float(world_origin[0]), float(world_origin[1])

        new_placements: List[Dict[str, Any]] = []
        seen_iids: set[str] = set()
        for pl in room_furn_payload["placements"]:
            if not isinstance(pl, dict):
                continue
            iid = str(pl.get("instance_id") or "")
            if iid not in upd_map:
                # Item was deleted
                continue
            seen_iids.add(iid)

            orig_item = orig_map.get(iid)
            upd_item = upd_map[iid]
            if orig_item == upd_item:
                # Untouched item: keep exact original schema (preserves wall_anchor, etc.)
                new_placements.append(pl)
                continue

            # Modified item: switch cleanly to schema-valid local `center` + `rotation_deg`
            edited_pl = copy.deepcopy(pl)
            edited_pl.pop("wall_anchor", None)
            wpos = upd_item.get("world_position_m") or [wx0, wy0, 0.0]
            lx = round(float(wpos[0]) - wx0, 4)
            ly = round(float(wpos[1]) - wy0, 4)
            edited_pl["center"] = [lx, ly]
            edited_pl["rotation_deg"] = round(float(upd_item.get("rotation_deg", 0.0)) % 360.0, 2)
            # Handle detached on_surface items (parent deleted -> drop stale on_instance_id, persist explicit z_m)
            if "on_instance_id" in edited_pl and not upd_item.get("on_instance_id"):
                edited_pl.pop("on_instance_id", None)
                edited_pl["z_m"] = round(max(0.0, float(wpos[2])), 4)
            else:
                orig_z = float((orig_item or {}).get("world_position_m", [0, 0, 0])[2])
                new_z = float(wpos[2])
                if abs(new_z - orig_z) > 1e-4:
                    edited_pl["z_m"] = round(max(0.0, new_z), 4)
            new_placements.append(edited_pl)

        # Re-insert any placement restored via Undo (or newly present in updated_furniture) missing from disk file
        for upd_item in updated_furniture:
            if str(upd_item.get("room_id") or "") != rid:
                continue
            iid = str(upd_item.get("instance_id") or "")
            if not iid or iid in seen_iids:
                continue
            seen_iids.add(iid)
            wpos = upd_item.get("world_position_m") or [wx0, wy0, 0.0]
            restored: Dict[str, Any] = {
                "instance_id": iid,
                "catalogue_id": str(upd_item.get("catalogue_id") or ""),
                "placement_layer": str(upd_item.get("placement_layer") or "floor"),
                "center": [round(float(wpos[0]) - wx0, 4), round(float(wpos[1]) - wy0, 4)],
                "rotation_deg": round(float(upd_item.get("rotation_deg", 0.0)) % 360.0, 2),
            }
            if upd_item.get("on_instance_id"):
                restored["on_instance_id"] = str(upd_item["on_instance_id"])
            elif float(wpos[2]) > 1e-4:
                restored["z_m"] = round(max(0.0, float(wpos[2])), 4)
            if upd_item.get("label"):
                restored["label"] = str(upd_item["label"])
            new_placements.append(restored)

        room_furn_payload["placements"] = new_placements
        _atomic_write_json(furn_file, room_furn_payload)
        written.append(furn_file)

    return written


def _resolve_asset_path(raw_path: str, base_dir: Optional[Path] = None) -> Path:
    p = Path(str(raw_path))
    if p.is_absolute():
        return p
    for root in (base_dir, Path.cwd(), _REPO_ROOT):
        if root is not None:
            cand = (root / p).resolve()
            if cand.exists():
                return cand
    return (_REPO_ROOT / p).resolve()


def read_raw_glb_bytes(asset_ref: Dict[str, Any], base_dir: Optional[Path] = None) -> bytes:
    """Zero-extraction O(1) reader returning raw `.glb` bytes from `tar_slice` or `file_path`."""
    kind = str(asset_ref.get("storage_kind") or "").strip().lower()
    if kind == "tar_slice":
        archive_raw = asset_ref.get("archive_path")
        offset = asset_ref.get("tar_offset")
        size = asset_ref.get("tar_size")
        if not archive_raw or offset is None or size is None:
            raise ValueError("tar_slice asset_ref requires archive_path, tar_offset, and tar_size.")
        archive = _resolve_asset_path(str(archive_raw), base_dir=base_dir)
        if not archive.is_file():
            raise FileNotFoundError(f"GLB archive not found: {archive}")
        with archive.open("rb") as fh:
            fh.seek(int(offset))
            data = fh.read(int(size))
        if len(data) != int(size):
            raise IOError(f"Short read from {archive}: expected {size} bytes, got {len(data)}")
        return data

    if kind == "file_path":
        mesh_raw = asset_ref.get("mesh_path")
        if not mesh_raw:
            raise ValueError("file_path asset_ref requires mesh_path.")
        mesh_path = _resolve_asset_path(str(mesh_raw), base_dir=base_dir)
        if not mesh_path.is_file():
            raise FileNotFoundError(f"GLB mesh file not found: {mesh_path}")
        return mesh_path.read_bytes()

    raise ValueError(f"Unsupported asset_ref storage_kind: {kind!r}")


def _pad4(data: bytes, pad_byte: bytes = b"\x00") -> bytes:
    rem = len(data) % 4
    if rem == 0:
        return data
    return data + pad_byte * (4 - rem)


def optimize_glb_textures(
    raw_glb: bytes,
    max_tex_size: int = 512,
    jpeg_quality: int = 82,
) -> bytes:
    """Downscale and re-encode oversized embedded textures in a GLB while preserving all geometry & PBR structure.

    Falls back to returning `raw_glb` unchanged if Pillow is unavailable, `max_tex_size <= 0`,
    the file has no embedded images, or optimization does not save space.
    """
    if max_tex_size <= 0 or len(raw_glb) < 28:
        return raw_glb

    # Fast path: tiny GLBs (e.g. Sweet Home 3D meshes <= 250 KB) need no repacking
    if len(raw_glb) <= 256 * 1024:
        return raw_glb

    try:
        from PIL import Image  # type: ignore[import-not-found]
    except ImportError:
        return raw_glb

    magic, version, total_len = struct.unpack_from("<3I", raw_glb, 0)
    if magic != _GLB_MAGIC or version != 2 or total_len > len(raw_glb):
        return raw_glb

    json_len, json_type = struct.unpack_from("<2I", raw_glb, 12)
    if json_type != _GLB_CHUNK_JSON:
        return raw_glb
    json_start = 20
    json_end = json_start + json_len
    if json_end + 8 > len(raw_glb):
        return raw_glb

    bin_len, bin_type = struct.unpack_from("<2I", raw_glb, json_end)
    if bin_type != _GLB_CHUNK_BIN:
        return raw_glb
    bin_start = json_end + 8
    bin_bytes = raw_glb[bin_start : bin_start + bin_len]

    gltf = json.loads(raw_glb[json_start:json_end].decode("utf-8"))
    images = gltf.get("images")
    buffer_views = gltf.get("bufferViews")
    if not isinstance(images, list) or not images or not isinstance(buffer_views, list):
        return raw_glb

    # Identify non-color image indices (normal, occlusion, metallicRoughness) that MUST stay lossless PNG
    # so JPEG YCbCr 4:2:0 subsampling never corrupts tangent normals or bleeds ORM channels.
    textures = gltf.get("textures") or []
    non_color_img_indices: set[int] = set()
    for mat in gltf.get("materials") or ():
        if not isinstance(mat, dict):
            continue
        tex_refs = [mat.get("normalTexture"), mat.get("occlusionTexture")]
        pbr = mat.get("pbrMetallicRoughness")
        if isinstance(pbr, dict):
            tex_refs.append(pbr.get("metallicRoughnessTexture"))
        for tref in tex_refs:
            if isinstance(tref, dict) and isinstance(tref.get("index"), int):
                t_idx = int(tref["index"])
                if 0 <= t_idx < len(textures) and isinstance(textures[t_idx], dict):
                    src = textures[t_idx].get("source")
                    if isinstance(src, int):
                        non_color_img_indices.add(src)

    # Map bufferView index -> list of (image_index, image_dict) using it
    bv_to_images: Dict[int, List[Tuple[int, Dict[str, Any]]]] = {}
    for img_idx, img in enumerate(images):
        if isinstance(img, dict) and isinstance(img.get("bufferView"), int):
            bv_to_images.setdefault(int(img["bufferView"]), []).append((img_idx, img))
    if not bv_to_images:
        return raw_glb

    # Ensure none of the image bufferViews are also used by an accessor
    accessor_bvs = {
        int(acc["bufferView"])
        for acc in (gltf.get("accessors") or ())
        if isinstance(acc, dict) and isinstance(acc.get("bufferView"), int)
    }

    replaced_bvs: Dict[int, Tuple[bytes, str]] = {}
    resampling = getattr(getattr(Image, "Resampling", Image), "LANCZOS")

    for bv_idx, img_entries in bv_to_images.items():
        if bv_idx in accessor_bvs or bv_idx < 0 or bv_idx >= len(buffer_views):
            continue
        bv = buffer_views[bv_idx]
        if int(bv.get("buffer", 0)) != 0:
            continue
        off = int(bv.get("byteOffset", 0))
        length = int(bv.get("byteLength", 0))
        if off < 0 or length <= 0 or off + length > len(bin_bytes):
            continue

        is_non_color = any(img_idx in non_color_img_indices for img_idx, _ in img_entries)
        img_bytes = bin_bytes[off : off + length]
        try:
            with Image.open(io.BytesIO(img_bytes)) as im:
                w, h = im.size
                needs_resize = max(w, h) > max_tex_size
                has_alpha = False
                if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
                    rgba = im.convert("RGBA")
                    alpha_extrema = rgba.getchannel("A").getextrema()
                    has_alpha = alpha_extrema[0] < 254
                    work = rgba if has_alpha else rgba.convert("RGB")
                else:
                    work = im.convert("RGB") if im.mode != "RGB" else im.copy()

                keep_png = has_alpha or is_non_color
                orig_mime = str(img_entries[0][1].get("mimeType") or "").lower()
                needs_reencode = needs_resize or (not keep_png and orig_mime != "image/jpeg" and length > 64 * 1024)
                if not needs_reencode:
                    continue

                if needs_resize:
                    scale = max_tex_size / float(max(w, h))
                    nw = max(1, int(round(w * scale)))
                    nh = max(1, int(round(h * scale)))
                    work = work.resize((nw, nh), resampling)

                buf = io.BytesIO()
                if keep_png:
                    work.save(buf, format="PNG", optimize=True)
                    new_mime = "image/png"
                else:
                    work.save(buf, format="JPEG", quality=max(jpeg_quality, 85), optimize=True)
                    new_mime = "image/jpeg"
                new_bytes = buf.getvalue()
                if len(new_bytes) < length or needs_resize:
                    replaced_bvs[bv_idx] = (new_bytes, new_mime)
        except Exception:
            continue

    if not replaced_bvs:
        return raw_glb

    # Rebuild BIN chunk with 4-byte aligned bufferViews
    new_bin = bytearray()
    for idx, bv in enumerate(buffer_views):
        if int(bv.get("buffer", 0)) != 0:
            continue
        # Align to 4 bytes
        pad = (-len(new_bin)) % 4
        if pad:
            new_bin.extend(b"\x00" * pad)

        new_off = len(new_bin)
        if idx in replaced_bvs:
            chunk, new_mime = replaced_bvs[idx]
            new_bin.extend(chunk)
            bv["byteOffset"] = new_off
            bv["byteLength"] = len(chunk)
            for _, img in bv_to_images[idx]:
                img["mimeType"] = new_mime
        else:
            old_off = int(bv.get("byteOffset", 0))
            old_len = int(bv.get("byteLength", 0))
            new_bin.extend(bin_bytes[old_off : old_off + old_len])
            bv["byteOffset"] = new_off

    # Pad final BIN chunk to 4 bytes
    bin_pad = (-len(new_bin)) % 4
    if bin_pad:
        new_bin.extend(b"\x00" * bin_pad)

    buffers = gltf.get("buffers")
    if isinstance(buffers, list) and buffers and isinstance(buffers[0], dict):
        buffers[0]["byteLength"] = len(new_bin)

    new_json_bytes = _pad4(json.dumps(gltf, separators=(",", ":")).encode("utf-8"), b" ")
    new_total_len = 12 + 8 + len(new_json_bytes) + 8 + len(new_bin)

    out = bytearray(new_total_len)
    struct.pack_into("<3I", out, 0, _GLB_MAGIC, 2, new_total_len)
    struct.pack_into("<2I", out, 12, len(new_json_bytes), _GLB_CHUNK_JSON)
    out[20 : 20 + len(new_json_bytes)] = new_json_bytes
    bin_hdr_off = 20 + len(new_json_bytes)
    struct.pack_into("<2I", out, bin_hdr_off, len(new_bin), _GLB_CHUNK_BIN)
    out[bin_hdr_off + 8 :] = new_bin
    return bytes(out)


def load_optimized_glb(
    catalogue_id: str,
    asset_ref: Dict[str, Any],
    *,
    base_dir: Optional[Path] = None,
    max_tex_size: int = 512,
    cache_dir: Optional[Path] = DEFAULT_GLB_CACHE_DIR,
) -> Tuple[bytes, str]:
    """Load, optimize (if oversized), disk-cache, and return `(glb_bytes, etag)` for a furniture item."""
    cache_key_src = json.dumps(
        {
            "v": 2,
            "cid": catalogue_id,
            "kind": asset_ref.get("storage_kind"),
            "archive": asset_ref.get("archive_path"),
            "mesh": asset_ref.get("mesh_path"),
            "off": asset_ref.get("tar_offset"),
            "size": asset_ref.get("tar_size"),
            "tex": int(max_tex_size),
        },
        sort_keys=True,
    )
    digest = hashlib.sha256(cache_key_src.encode("utf-8")).hexdigest()[:20]
    etag = f'"{digest}"'

    cache_file: Optional[Path] = None
    if cache_dir is not None and max_tex_size > 0:
        cache_file = Path(cache_dir) / f"{digest}.glb"
        if cache_file.is_file():
            return cache_file.read_bytes(), etag

    raw = read_raw_glb_bytes(asset_ref, base_dir=base_dir)
    optimized = optimize_glb_textures(raw, max_tex_size=max_tex_size)

    if cache_file is not None and len(optimized) < len(raw):
        try:
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp_name = tempfile.mkstemp(prefix=f".{digest}.", suffix=".tmp", dir=str(cache_file.parent))
            try:
                with os.fdopen(fd, "wb") as fh:
                    fh.write(optimized)
                os.replace(tmp_name, cache_file)
            except Exception:
                try:
                    os.unlink(tmp_name)
                except OSError:
                    pass
        except OSError:
            pass

    return optimized, etag


def load_ambientcg_offline_index(
    ambientcg_dir: Path = DEFAULT_AMBIENTCG_DIR,
) -> Tuple[List[Dict[str, Any]], Dict[str, Dict[str, Any]]]:
    """Load and mtime-cache `assets/ambientcg/index.json` (100% offline, zero PostgreSQL dependency)."""
    idx_path = Path(ambientcg_dir) / "index.json"
    if not idx_path.is_file():
        return [], {}
    st = idx_path.stat()
    cached = _AMBIENTCG_INDEX_CACHE.get(idx_path)
    if cached is not None and cached[0] == st.st_mtime_ns:
        return cached[1], cached[2]
    try:
        payload = json.loads(idx_path.read_text(encoding="utf-8"))
        mats = [m for m in (payload.get("materials") or ()) if isinstance(m, dict) and m.get("material_id")]
    except Exception:
        return [], {}
    by_id = {str(m["material_id"]): m for m in mats}
    _AMBIENTCG_INDEX_CACHE[idx_path] = (st.st_mtime_ns, mats, by_id)
    return mats, by_id


def search_offline_surface_materials(
    *,
    query: str = "",
    surface: str = "",
    category: str = "",
    limit: int = 40,
    ambientcg_dir: Path = DEFAULT_AMBIENTCG_DIR,
) -> Dict[str, Any]:
    """Filter offline ambientCG PBR materials for the 3D viewer interactive material picker."""
    mats, _ = load_ambientcg_offline_index(ambientcg_dir)
    q = str(query or "").strip().lower()
    surf = str(surface or "").strip().lower()
    cat = str(category or "").strip().lower()
    lim = max(1, min(200, int(limit)))

    categories_count: Dict[str, int] = {}
    filtered: List[Dict[str, Any]] = []
    for m in mats:
        if surf and surf not in (m.get("surface_types") or ()):
            continue
        mcat = str(m.get("category") or "")
        categories_count[mcat] = categories_count.get(mcat, 0) + 1
        if cat and mcat != cat:
            continue
        if q:
            hay = " ".join(
                [
                    str(m.get("material_id") or ""),
                    str(m.get("name") or ""),
                    mcat,
                    " ".join(m.get("colors") or ()),
                    " ".join(m.get("styles") or ()),
                ]
            ).lower()
            if not all(tok in hay for tok in q.split()):
                continue
        filtered.append(m)

    return {
        "total": len(filtered),
        "categories": dict(sorted(categories_count.items(), key=lambda kv: (-kv[1], kv[0]))),
        "procedural": PROCEDURAL_FINISH_CATALOG,
        "materials": filtered[:lim],
    }


def read_surface_texture_file(
    asset_id: str,
    filename: str,
    ambientcg_dir: Path = DEFAULT_AMBIENTCG_DIR,
) -> Tuple[bytes, str, str]:
    """Safely read an extracted ambientCG PBR texture map and return `(bytes, etag, content_type)`."""
    aid = str(asset_id or "").strip()
    fname = str(filename or "").strip()
    if (
        not aid
        or not fname
        or "/" in aid
        or "\\" in aid
        or ".." in aid
        or "/" in fname
        or "\\" in fname
        or ".." in fname
    ):
        raise PermissionError("Invalid surface texture path.")

    root = Path(ambientcg_dir).resolve()
    target = (root / aid / fname).resolve()
    if root not in target.parents or not target.is_file():
        raise FileNotFoundError(f"Surface texture not found: {aid}/{fname}")

    suffix = target.suffix.lower()
    if suffix not in (".jpg", ".jpeg", ".png"):
        raise PermissionError("Unsupported texture file extension.")
    ctype = "image/png" if suffix == ".png" else "image/jpeg"
    raw = target.read_bytes()
    etag = f'"{hashlib.sha256(raw).hexdigest()[:16]}"'
    return raw, etag, ctype


def hydrate_finish_spec_offline(
    spec: Optional[Dict[str, Any]],
    ambientcg_dir: Path = DEFAULT_AMBIENTCG_DIR,
) -> Optional[Dict[str, Any]]:
    """Attach `resolved_material` metadata from `assets/ambientcg/index.json` onto an ambientcg finishSpec."""
    if not isinstance(spec, dict):
        return None
    out = copy.deepcopy(spec)
    if out.get("source") == "ambientcg":
        mid = str(out.get("material_id") or "").strip()
        _, by_id = load_ambientcg_offline_index(ambientcg_dir)
        mat = by_id.get(mid)
        if mat is not None:
            out["resolved_material"] = {
                "material_id": mat["material_id"],
                "source_asset_id": mat.get("source_asset_id") or mid.split(":", 1)[-1],
                "name": mat.get("name") or mid,
                "category": mat.get("category") or "plaster",
                "color_hex": mat.get("color_hex"),
                "tile_width_m": float(mat.get("tile_width_m") or 1.2),
                "tile_height_m": float(mat.get("tile_height_m") or 1.2),
                "maps": dict(mat.get("maps") or {}),
            }
    return out


def strip_finish_spec_for_disk(spec: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """Strip runtime-only `resolved_material` before writing `<room_id>.finishes.json`."""
    if not isinstance(spec, dict):
        return None
    out = copy.deepcopy(spec)
    out.pop("resolved_material", None)
    return out


_VALID_PROCEDURAL_TYPES = frozenset(item["finish_type"] for item in PROCEDURAL_FINISH_CATALOG)
_VALID_SHEENS = frozenset({"matte", "eggshell", "satin", "semi_gloss"})
_HEX_RE = re.compile(r"^#[0-9A-Fa-f]{6}$")
_ALLOWED_PROC_KEYS = frozenset(
    {"source", "finish_type", "color", "accent_color", "sheen", "roughness", "tile_scale_m"}
)
_ALLOWED_ACG_KEYS = frozenset(
    {"source", "material_id", "tint", "roughness_scale", "tile_scale_m", "rotation_deg"}
)


def _is_finite_num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))


def validate_viewer_finish_spec(
    spec: Any,
    ambientcg_dir: Path = DEFAULT_AMBIENTCG_DIR,
) -> None:
    """Validate a procedural or ambientCG finishSpec submitted to `viewer_3d` before storing/saving."""
    if not isinstance(spec, dict):
        raise ValueError("finish must be a JSON object.")
    src = spec.get("source")
    if src == "procedural":
        extra = set(spec.keys()) - _ALLOWED_PROC_KEYS
        if extra:
            raise ValueError(f"Unexpected procedural finish keys: {sorted(extra)}")
        ftype = spec.get("finish_type")
        if ftype not in _VALID_PROCEDURAL_TYPES:
            raise ValueError(f"Invalid procedural finish_type: {ftype!r}")
        color = spec.get("color")
        if not isinstance(color, str) or not _HEX_RE.match(color):
            raise ValueError(f"Procedural finish color must be #RRGGBB hex, got {color!r}")
        if spec.get("accent_color") is not None:
            ac = spec["accent_color"]
            if not isinstance(ac, str) or not _HEX_RE.match(ac):
                raise ValueError(f"accent_color must be #RRGGBB hex, got {ac!r}")
        if spec.get("sheen") is not None and spec["sheen"] not in _VALID_SHEENS:
            raise ValueError(f"Invalid sheen: {spec['sheen']!r}")
        if spec.get("roughness") is not None:
            if not _is_finite_num(spec["roughness"]) or not (0.05 <= float(spec["roughness"]) <= 1.0):
                raise ValueError("roughness must be in [0.05, 1.0].")
        if spec.get("tile_scale_m") is not None:
            if not _is_finite_num(spec["tile_scale_m"]) or not (0.0 < float(spec["tile_scale_m"]) <= 10.0):
                raise ValueError("tile_scale_m must be in (0, 10].")
        return

    if src == "ambientcg":
        extra = set(spec.keys()) - _ALLOWED_ACG_KEYS
        if extra:
            raise ValueError(f"Unexpected ambientcg finish keys: {sorted(extra)}")
        mid = spec.get("material_id")
        if not isinstance(mid, str) or not mid.strip():
            raise ValueError("ambientcg finish requires non-empty string 'material_id'.")
        mats, by_id = load_ambientcg_offline_index(ambientcg_dir)
        if mats and mid.strip() not in by_id:
            raise ValueError(f"Unknown ambientCG material_id: {mid!r}")
        if spec.get("tint") is not None:
            if not isinstance(spec["tint"], str) or not _HEX_RE.match(spec["tint"]):
                raise ValueError("tint must be #RRGGBB hex.")
        if spec.get("roughness_scale") is not None:
            if not _is_finite_num(spec["roughness_scale"]) or not (0.1 <= float(spec["roughness_scale"]) <= 2.0):
                raise ValueError("roughness_scale must be in [0.1, 2.0].")
        if spec.get("tile_scale_m") is not None:
            if not _is_finite_num(spec["tile_scale_m"]) or not (0.0 < float(spec["tile_scale_m"]) <= 10.0):
                raise ValueError("tile_scale_m must be in (0, 10].")
        if spec.get("rotation_deg") is not None and not _is_finite_num(spec["rotation_deg"]):
            raise ValueError("rotation_deg must be a finite number.")
        return

    raise ValueError("finish.source must be 'procedural' or 'ambientcg'.")


def save_finishes_updates(
    plan_dir: Path,
    furnished_plan_path: Optional[Path],
    base_furnished_payload: Optional[Dict[str, Any]],
    original_finishes: Dict[str, Dict[str, Any]],
    updated_finishes: Dict[str, Dict[str, Any]],
    *,
    room_wall_geometries: Optional[Dict[str, List[Dict[str, Any]]]] = None,
) -> List[Path]:
    """Persist modified room finishes to `<room_id>.finishes.json` and sync `furnished_plan.json`."""
    written: List[Path] = []
    all_rooms = set(original_finishes.keys()) | set(updated_finishes.keys())

    for rid in sorted(all_rooms):
        if original_finishes.get(rid) == updated_finishes.get(rid):
            continue
        fin_file = plan_dir / f"{rid}.finishes.json"
        upd = updated_finishes.get(rid)
        if not upd:
            if fin_file.is_file():
                fin_file.unlink()
            continue

        disk_obj: Dict[str, Any] = {"room_id": rid}
        if upd.get("notes"):
            disk_obj["notes"] = str(upd["notes"])
        walls_in = upd.get("walls") if isinstance(upd.get("walls"), dict) else {}
        walls_out: Dict[str, Any] = {}
        if walls_in.get("default") is not None:
            walls_out["default"] = strip_finish_spec_for_disk(walls_in["default"])
        if isinstance(walls_in.get("overrides"), dict):
            ov_out = {
                str(wid): strip_finish_spec_for_disk(fs)
                for wid, fs in walls_in["overrides"].items()
                if isinstance(fs, dict)
            }
            if ov_out:
                walls_out["overrides"] = ov_out
        if walls_out:
            disk_obj["walls"] = walls_out
        if upd.get("floor") is not None:
            disk_obj["floor"] = strip_finish_spec_for_disk(upd["floor"])
        if upd.get("ceiling") is not None:
            disk_obj["ceiling"] = strip_finish_spec_for_disk(upd["ceiling"])

        if len(disk_obj) <= 1:
            if fin_file.is_file():
                fin_file.unlink()
        else:
            _atomic_write_json(fin_file, disk_obj)
            written.append(fin_file)

    if furnished_plan_path is not None and base_furnished_payload is not None:
        out_fp = copy.deepcopy(base_furnished_payload)
        room_type_by_id = {
            str(rm["room_id"]): str(rm.get("room_type") or "")
            for rm in (out_fp.get("rooms") or ())
            if isinstance(rm, dict) and rm.get("room_id")
        }
        prev_sf = out_fp.get("surface_finishes") if isinstance(out_fp.get("surface_finishes"), dict) else {}
        merged_sf: Dict[str, Dict[str, Any]] = {}
        for rid, block in updated_finishes.items():
            entry = copy.deepcopy(block)
            if room_type_by_id.get(rid):
                entry["room_type"] = room_type_by_id[rid]
            wgeoms = (room_wall_geometries or {}).get(rid)
            if not wgeoms and isinstance(prev_sf.get(rid), dict):
                wgeoms = prev_sf[rid].get("wall_geometries")
            if wgeoms:
                entry["wall_geometries"] = copy.deepcopy(wgeoms)
            merged_sf[rid] = entry
        out_fp["surface_finishes"] = merged_sf
        _atomic_write_json(furnished_plan_path, out_fp)
        written.append(furnished_plan_path)

    return written

