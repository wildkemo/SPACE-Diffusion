"""Lightweight local stdlib HTTP server and session state manager for `viewer_3d`."""

from __future__ import annotations

import copy
import gzip
import hashlib
import json
import math
import mimetypes
import threading
import urllib.parse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

from viewer_3d.editor import (
    add_opening,
    delete_opening,
    flip_opening,
    move_corner,
    move_opening,
    move_wall,
    resize_balcony,
    resize_opening,
    synthesize_scene_with_bounds,
    toggle_wall_open_plan,
    update_room_type,
)
from viewer_3d.furniture import (
    DEFAULT_AMBIENTCG_DIR,
    DEFAULT_GLB_CACHE_DIR,
    compute_world_footprint_corners,
    discover_furnished_plan_path,
    furnished_plan_to_raw_floorplan,
    hydrate_finish_spec_offline,
    is_furnished_plan_payload,
    load_optimized_glb,
    read_surface_texture_file,
    save_finishes_updates,
    save_furnished_updates,
    search_offline_surface_materials,
    validate_viewer_finish_spec,
)
from viewer_3d.model import (
    EditRejectedError,
    ViewerConfig,
    ViewerScene,
    is_floorplan_json_payload,
    list_floorplan_files,
    load_raw_plan,
    save_raw_plan,
)
from viewer_3d.offline_render import OfflineRenderManager, RenderConflictError

STATIC_DIR = Path(__file__).resolve().parent / "static"
MAX_UNDO_DEPTH = 100

_EXTRA_MIME_TYPES = {
    ".js": "application/javascript; charset=utf-8",
    ".mjs": "application/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".html": "text/html; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".txt": "text/plain; charset=utf-8",
    ".svg": "image/svg+xml",
}

_COMPRESSIBLE_SUFFIXES = frozenset(_EXTRA_MIME_TYPES.keys())
_STATIC_CACHE_LOCK = threading.Lock()
# Cache maps resolved_path -> (mtime_ns, size, raw_bytes, gz_bytes_or_None, etag, content_type)
_STATIC_CACHE: Dict[Path, Tuple[int, int, bytes, Optional[bytes], str, str]] = {}


def _get_cached_static_asset(resolved: Path) -> Tuple[bytes, Optional[bytes], str, str]:
    """Load and cache static file bytes, precompressed gzip bytes, strong ETag, and Content-Type."""
    st = resolved.stat()
    mtime_ns = st.st_mtime_ns
    size = st.st_size
    with _STATIC_CACHE_LOCK:
        cached = _STATIC_CACHE.get(resolved)
        if cached is not None and cached[0] == mtime_ns and cached[1] == size:
            return cached[2], cached[3], cached[4], cached[5]

    raw = resolved.read_bytes()
    suffix = resolved.suffix.lower()
    ctype = _EXTRA_MIME_TYPES.get(suffix)
    if not ctype:
        guessed, _ = mimetypes.guess_type(str(resolved))
        ctype = guessed or "application/octet-stream"
    gz_bytes: Optional[bytes] = None
    if suffix in _COMPRESSIBLE_SUFFIXES and len(raw) >= 512:
        compressed = gzip.compress(raw, compresslevel=6)
        if len(compressed) < len(raw):
            gz_bytes = compressed
    etag = f'"{hashlib.sha256(raw).hexdigest()[:16]}"'

    with _STATIC_CACHE_LOCK:
        _STATIC_CACHE[resolved] = (mtime_ns, size, raw, gz_bytes, etag, ctype)
    return raw, gz_bytes, etag, ctype


class PathSecurityError(PermissionError):
    """Raised when a requested filename attempts to escape the workspace directory."""


class EditorSession:
    """Thread-safe in-memory editing session backed by VectorFloorplan JSON files on disk."""

    def __init__(
        self,
        input_path: Union[str, Path],
        config: Optional[ViewerConfig] = None,
        respect_fixed: bool = False,
        furnished_path: Optional[Union[str, Path]] = None,
        furniture_tex_size: int = 512,
        glb_cache_dir: Optional[Path] = DEFAULT_GLB_CACHE_DIR,
    ) -> None:
        self.config = config or ViewerConfig()
        self.respect_fixed = bool(respect_fixed)
        self._explicit_furnished_path: Optional[Path] = Path(furnished_path).resolve() if furnished_path else None
        self.furniture_tex_size: int = int(furniture_tex_size)
        self.glb_cache_dir: Optional[Path] = glb_cache_dir
        self._lock = threading.Lock()
        self._asset_locks_guard = threading.Lock()
        self._asset_locks: Dict[str, threading.Lock] = {}

        p = Path(input_path).resolve()
        self._opened_furnished_directly: bool = False
        if p.is_file():
            self.workspace_dir = p.parent
            self.active_path = p
        elif p.is_dir():
            self.workspace_dir = p
            files = list_floorplan_files(p)
            if files:
                self.active_path = (p / files[0]["name"]).resolve()
            elif (p / "furnished_plan.json").is_file():
                self.active_path = (p / "furnished_plan.json").resolve()
            else:
                raise FileNotFoundError(f"No recognized floorplan JSON files found in {p}")
        else:
            raise FileNotFoundError(f"Input path does not exist: {input_path}")

        self._furniture_path: Optional[Path] = None
        self._furniture_plan_meta: Optional[Dict[str, Any]] = None
        self._furniture_disk: List[Dict[str, Any]] = []
        self._furniture_current: List[Dict[str, Any]] = []
        self._furniture_assets: Dict[str, Dict[str, Any]] = {}
        self._finishes_disk: Dict[str, Dict[str, Any]] = {}
        self._finishes_current: Dict[str, Dict[str, Any]] = {}
        self._room_wall_geoms: Dict[str, List[Dict[str, Any]]] = {}
        self.ambientcg_dir: Path = DEFAULT_AMBIENTCG_DIR
        self.render_manager = OfflineRenderManager()

        self._disk_plan = self._load_active_plan_and_furniture(self.active_path, use_explicit_furnished=True)
        self._current_plan: Dict[str, Any] = copy.deepcopy(self._disk_plan)
        self._undo_stack: List[Tuple[Dict[str, Any], List[Dict[str, Any]], Dict[str, Dict[str, Any]]]] = []
        self._redo_stack: List[Tuple[Dict[str, Any], List[Dict[str, Any]], Dict[str, Dict[str, Any]]]] = []
        self._dirty: bool = False
        self._plan_revision: int = 0
        self._cached_scene_key: Optional[Tuple[int, bool]] = None
        self._cached_scene: Optional[ViewerScene] = None
        self._cached_scene_dict: Optional[Dict[str, Any]] = None

    def _load_active_plan_and_furniture(
        self,
        target_path: Path,
        *,
        use_explicit_furnished: bool,
    ) -> Dict[str, Any]:
        """Load either a raw VectorFloorplan JSON (with auto-discovered furniture) or a `furnished_plan.json` directly."""
        payload = json.loads(target_path.read_text(encoding="utf-8"))
        self._opened_furnished_directly = False
        self._furniture_path = None
        self._furniture_plan_meta = None
        self._furniture_disk = []
        self._furniture_current = []
        self._furniture_assets = {}
        self._finishes_disk = {}
        self._finishes_current = {}
        self._room_wall_geoms = {}

        if is_furnished_plan_payload(payload) and not is_floorplan_json_payload(payload):
            self._opened_furnished_directly = True
            raw_plan = furnished_plan_to_raw_floorplan(payload)
            self._set_loaded_furniture(target_path, payload)
            return raw_plan

        if not is_floorplan_json_payload(payload):
            raise ValueError(f"File {target_path.name!r} is not a recognized VectorFloorplan or furnished_plan JSON.")

        plan_id = str(payload.get("plan_id") or target_path.stem)
        fp_path = discover_furnished_plan_path(
            target_path,
            plan_id,
            explicit_path=self._explicit_furnished_path if use_explicit_furnished else None,
        )
        if fp_path is not None and fp_path.is_file():
            try:
                fp_payload = json.loads(fp_path.read_text(encoding="utf-8"))
                if is_furnished_plan_payload(fp_payload):
                    self._set_loaded_furniture(fp_path, fp_payload)
            except Exception:
                pass
        return payload

    def _set_loaded_furniture(self, fp_path: Path, fp_payload: Dict[str, Any]) -> None:
        self._furniture_path = fp_path
        self._furniture_plan_meta = fp_payload
        items = [copy.deepcopy(it) for it in (fp_payload.get("furniture") or ()) if isinstance(it, dict)]
        self._furniture_disk = copy.deepcopy(items)
        self._furniture_current = items
        assets: Dict[str, Dict[str, Any]] = {}
        for it in items:
            cid = str(it.get("catalogue_id") or "").strip()
            ar = it.get("asset_ref")
            if cid and isinstance(ar, dict) and cid not in assets:
                assets[cid] = copy.deepcopy(ar)
        self._furniture_assets = assets
        self._load_room_wall_geometries_and_finishes(fp_path.parent, fp_payload)

    def _load_room_wall_geometries_and_finishes(
        self,
        plan_dir: Path,
        fp_payload: Dict[str, Any],
    ) -> None:
        """Load per-room interior wall geometries (`W0`, `W1`, ...) and surface finishes."""
        wall_geoms_map: Dict[str, List[Dict[str, Any]]] = {}
        finishes_map: Dict[str, Dict[str, Any]] = {}

        # 1. Start from hydrated `surface_finishes` already embedded in `furnished_plan.json`
        raw_sf = fp_payload.get("surface_finishes")
        if isinstance(raw_sf, dict):
            for rid, fblock in raw_sf.items():
                if not isinstance(fblock, dict):
                    continue
                if isinstance(fblock.get("wall_geometries"), list):
                    wall_geoms_map[str(rid)] = copy.deepcopy(fblock["wall_geometries"])
                clean_block = self._hydrate_room_finishes_dict(str(rid), fblock)
                if clean_block:
                    finishes_map[str(rid)] = clean_block

        # 2. Load wall geometries from `<plan_dir>/<room_id>.json` and fallback `<room_id>.finishes.json`
        for rm in fp_payload.get("rooms") or ():
            if not isinstance(rm, dict) or not rm.get("room_id"):
                continue
            rid = str(rm["room_id"])
            desc_file = plan_dir / str(rm.get("description_file") or f"{rid}.json")
            if rid not in wall_geoms_map and desc_file.is_file():
                try:
                    rp = json.loads(desc_file.read_text(encoding="utf-8"))
                    wall_geoms_map[rid] = self._extract_wall_geoms_from_room_json(rp)
                except Exception:
                    pass
            fin_file = plan_dir / f"{rid}.finishes.json"
            if rid not in finishes_map and fin_file.is_file():
                try:
                    fp_room = json.loads(fin_file.read_text(encoding="utf-8"))
                    if isinstance(fp_room, dict):
                        clean_block = self._hydrate_room_finishes_dict(rid, fp_room)
                        if clean_block:
                            finishes_map[rid] = clean_block
                except Exception:
                    pass

        self._room_wall_geoms = wall_geoms_map
        self._finishes_disk = copy.deepcopy(finishes_map)
        self._finishes_current = finishes_map

    def _extract_wall_geoms_from_room_json(self, room_payload: Dict[str, Any]) -> List[Dict[str, Any]]:
        wo = room_payload.get("world_origin") or [0.0, 0.0]
        wx0, wy0 = float(wo[0]), float(wo[1])
        ceil_h = float(room_payload.get("ceiling_height_m", self.config.wall_height_m))
        openings_by_wall: Dict[str, List[Dict[str, Any]]] = {}
        for d in room_payload.get("doors") or ():
            wid = str(d.get("wall_id") or "")
            if wid:
                openings_by_wall.setdefault(wid, []).append(
                    {
                        "id": str(d.get("id") or ""),
                        "type": str(d.get("type") or "door"),
                        "offset_start_m": round(float(d.get("offset_start_m", 0.0)), 4),
                        "offset_end_m": round(float(d.get("offset_end_m", 0.0)), 4),
                        "sill_z_m": 0.0,
                        "height_m": round(float(d.get("height_m", self.config.door_height_m)), 4),
                    }
                )
        for w in room_payload.get("windows") or ():
            wid = str(w.get("wall_id") or "")
            if wid:
                openings_by_wall.setdefault(wid, []).append(
                    {
                        "id": str(w.get("id") or ""),
                        "type": "window",
                        "offset_start_m": round(float(w.get("offset_start_m", 0.0)), 4),
                        "offset_end_m": round(float(w.get("offset_end_m", 0.0)), 4),
                        "sill_z_m": round(float(w.get("sill_height_m", self.config.window_sill_m)), 4),
                        "height_m": round(float(w.get("window_height_m", self.config.window_height_m)), 4),
                    }
                )
        out: List[Dict[str, Any]] = []
        for w in room_payload.get("walls") or ():
            wid = str(w.get("id") or "")
            kind = str(w.get("kind") or "interior_wall")
            if kind in ("open_passage", "balcony_railing"):
                continue
            p0 = w.get("start") or [0.0, 0.0]
            p1 = w.get("end") or [0.0, 0.0]
            n_in = w.get("inward_normal") or [0.0, 1.0]
            out.append(
                {
                    "wall_id": wid,
                    "kind": kind,
                    "side": str(w.get("side") or ""),
                    "length_m": round(float(w.get("length_m", 0.0)), 4),
                    "start_world": [round(float(p0[0]) + wx0, 4), round(float(p0[1]) + wy0, 4)],
                    "end_world": [round(float(p1[0]) + wx0, 4), round(float(p1[1]) + wy0, 4)],
                    "inward_normal": [round(float(n_in[0]), 5), round(float(n_in[1]), 5)],
                    "height_m": round(ceil_h, 4),
                    "openings": openings_by_wall.get(wid, []),
                }
            )
        return out

    def _hydrate_room_finishes_dict(self, room_id: str, raw: Dict[str, Any]) -> Dict[str, Any]:
        out: Dict[str, Any] = {"room_id": room_id}
        if raw.get("notes"):
            out["notes"] = str(raw["notes"])
        walls_in = raw.get("walls") if isinstance(raw.get("walls"), dict) else {}
        walls_out: Dict[str, Any] = {}
        if walls_in.get("default") is not None:
            hf = hydrate_finish_spec_offline(walls_in["default"], self.ambientcg_dir)
            if hf:
                walls_out["default"] = hf
        if isinstance(walls_in.get("overrides"), dict):
            ov_out: Dict[str, Any] = {}
            for wid, fs in walls_in["overrides"].items():
                hf = hydrate_finish_spec_offline(fs, self.ambientcg_dir)
                if hf:
                    ov_out[str(wid)] = hf
            if ov_out:
                walls_out["overrides"] = ov_out
        if walls_out:
            out["walls"] = walls_out
        if raw.get("floor") is not None:
            hf = hydrate_finish_spec_offline(raw["floor"], self.ambientcg_dir)
            if hf:
                out["floor"] = hf
        if raw.get("ceiling") is not None:
            hf = hydrate_finish_spec_offline(raw["ceiling"], self.ambientcg_dir)
            if hf:
                out["ceiling"] = hf
        return out if len(out) > 1 else {}

    def _sync_dirty_flag(self) -> None:
        self._dirty = (
            (self._current_plan != self._disk_plan)
            or (self._furniture_current != self._furniture_disk)
            or (self._finishes_current != self._finishes_disk)
        )

    def _resolve_safe_filename(self, filename: str, allow_new: bool = False) -> Path:
        name = str(filename or "").strip()
        if not name or "/" in name or "\\" in name or ".." in name or name.startswith("."):
            raise PathSecurityError(f"Invalid filename: {filename!r}")
        if not name.lower().endswith(".json"):
            if allow_new:
                name = f"{name}.json"
            else:
                raise PathSecurityError(f"Filename must end with .json: {filename!r}")
        resolved = (self.workspace_dir / name).resolve()
        if resolved.parent != self.workspace_dir.resolve():
            raise PathSecurityError(f"Filename escapes workspace directory: {filename!r}")
        if not allow_new and not resolved.is_file():
            raise FileNotFoundError(f"Floorplan file not found: {name}")
        return resolved

    def _invalidate_scene_cache(self) -> None:
        self._plan_revision += 1
        self._cached_scene_key = None
        self._cached_scene = None
        self._cached_scene_dict = None

    def _get_current_scene(self) -> Optional[ViewerScene]:
        if self._cached_scene_key == (self._plan_revision, self.respect_fixed):
            return self._cached_scene
        return None

    def _build_state_payload(self, precomputed_scene: Optional[ViewerScene] = None) -> Dict[str, Any]:
        cache_key = (self._plan_revision, bool(self.respect_fixed))
        if precomputed_scene is None and self._cached_scene_key == cache_key and self._cached_scene_dict is not None:
            scene_dict = self._cached_scene_dict
        else:
            scene = synthesize_scene_with_bounds(
                self._current_plan,
                config=self.config,
                respect_fixed=self.respect_fixed,
                precomputed_scene=precomputed_scene,
            )
            scene_dict = scene.to_dict()
            self._cached_scene = scene
            self._cached_scene_dict = scene_dict
            self._cached_scene_key = cache_key
        return {
            "file": self.active_path.name,
            "file_path": str(self.active_path),
            "dirty": bool(self._dirty),
            "furniture_dirty": bool(self._furniture_current != self._furniture_disk),
            "finishes_dirty": bool(self._finishes_current != self._finishes_disk),
            "opened_furnished_directly": bool(self._opened_furnished_directly),
            "furnished_plan_path": str(self._furniture_path) if self._furniture_path else None,
            "can_undo": len(self._undo_stack) > 0,
            "can_redo": len(self._redo_stack) > 0,
            "respect_fixed": bool(self.respect_fixed),
            "scene": scene_dict,
            "furniture": self._furniture_current,
            "surface_finishes": self._finishes_current,
            # Fall back to live scene-synthesized wall cladding if structural walls were edited in-session
            "room_wall_geometries": self._room_wall_geoms if self._current_plan == self._disk_plan else {},
        }

    def list_files(self) -> Dict[str, Any]:
        with self._lock:
            files = list_floorplan_files(self.workspace_dir)
            if self._opened_furnished_directly and not any(f["name"] == self.active_path.name for f in files):
                files = [
                    {
                        "name": self.active_path.name,
                        "plan_id": str(self._current_plan.get("plan_id") or self.active_path.stem),
                        "num_rooms": len(self._current_plan.get("rooms", [])),
                        "num_openings": len(self._current_plan.get("openings", [])),
                    }
                ] + files
            return {
                "workspace_dir": str(self.workspace_dir),
                "active_file": self.active_path.name,
                "files": files,
            }

    def get_plan(
        self,
        filename: Optional[str] = None,
        respect_fixed: Optional[bool] = None,
    ) -> Dict[str, Any]:
        with self._lock:
            if respect_fixed is not None:
                self.respect_fixed = bool(respect_fixed)
            if filename:
                target = self._resolve_safe_filename(filename, allow_new=False)
                if target != self.active_path:
                    self._disk_plan = self._load_active_plan_and_furniture(target, use_explicit_furnished=False)
                    self._current_plan = copy.deepcopy(self._disk_plan)
                    self.active_path = target
                    self._undo_stack.clear()
                    self._redo_stack.clear()
                    self._dirty = False
                    self._invalidate_scene_cache()
            return self._build_state_payload()

    def _push_undo(self) -> None:
        self._undo_stack.append(
            (
                copy.deepcopy(self._current_plan),
                copy.deepcopy(self._furniture_current),
                copy.deepcopy(self._finishes_current),
            )
        )
        if len(self._undo_stack) > MAX_UNDO_DEPTH:
            self._undo_stack.pop(0)
        self._redo_stack.clear()

    def _commit_update(
        self,
        updated: Dict[str, Any],
        extra: Optional[Dict[str, Any]] = None,
        precomputed_scene: Optional[ViewerScene] = None,
    ) -> Dict[str, Any]:
        if updated != self._current_plan:
            self._push_undo()
            self._current_plan = updated
            self._sync_dirty_flag()
            self._invalidate_scene_cache()
        payload = self._build_state_payload(precomputed_scene=precomputed_scene)
        if extra:
            payload.update(extra)
        return payload

    def _find_furniture_index(self, room_id: str, instance_id: str) -> int:
        rid = str(room_id or "").strip()
        iid = str(instance_id or "").strip()
        for idx, item in enumerate(self._furniture_current):
            if str(item.get("room_id") or "") == rid and str(item.get("instance_id") or "") == iid:
                return idx
        raise EditRejectedError(f"Furniture item {rid}:{iid} not found.")

    def _room_world_origin(self, room_id: str) -> Tuple[float, float]:
        if self._furniture_plan_meta:
            for rm in self._furniture_plan_meta.get("rooms") or ():
                if isinstance(rm, dict) and str(rm.get("room_id") or "") == room_id:
                    wo = rm.get("world_origin")
                    if isinstance(wo, list) and len(wo) >= 2:
                        return float(wo[0]), float(wo[1])
        return 0.0, 0.0

    def _collect_surface_descendant_indices(
        self,
        items: List[Dict[str, Any]],
        room_id: str,
        parent_instance_id: str,
    ) -> List[int]:
        """Return indices of all transitive `on_surface` descendants of `(room_id, parent_instance_id)`."""
        descendants: List[int] = []
        visited_ids: set[str] = {parent_instance_id}
        frontier: List[str] = [parent_instance_id]
        while frontier:
            cur_parent = frontier.pop(0)
            for idx, candidate in enumerate(items):
                if str(candidate.get("room_id") or "") != room_id:
                    continue
                if str(candidate.get("on_instance_id") or "") != cur_parent:
                    continue
                cid = str(candidate.get("instance_id") or "")
                if not cid or cid in visited_ids:
                    continue
                visited_ids.add(cid)
                descendants.append(idx)
                frontier.append(cid)
        return descendants

    def apply_move_furniture(
        self,
        room_id: str,
        instance_id: str,
        world_x: float,
        world_y: float,
        z_m: Optional[float] = None,
        rotation_deg: Optional[float] = None,
    ) -> Dict[str, Any]:
        with self._lock:
            idx = self._find_furniture_index(room_id, instance_id)
            updated_list = copy.deepcopy(self._furniture_current)
            item = updated_list[idx]
            prev_pos = item.get("world_position_m") or [0.0, 0.0, 0.0]
            orig_x = float(prev_pos[0])
            orig_y = float(prev_pos[1])
            orig_z = float(prev_pos[2])
            orig_rot = float(item.get("rotation_deg", 0.0))

            new_x = round(float(world_x), 4)
            new_y = round(float(world_y), 4)
            new_z = round(max(0.0, float(z_m)), 4) if z_m is not None else orig_z
            new_rot = round(float(rotation_deg) % 360.0, 2) if rotation_deg is not None else orig_rot

            rid_str = str(item.get("room_id") or "")
            wx0, wy0 = self._room_world_origin(rid_str)
            item["world_position_m"] = [new_x, new_y, new_z]
            item["local_center_m"] = [round(new_x - wx0, 4), round(new_y - wy0, 4)]
            item["rotation_deg"] = new_rot
            item["placement_mode"] = "free"
            item.pop("wall_id", None)

            dims = item.get("dimensions_m") or {}
            w_m = float(dims.get("width", 0.5))
            d_m = float(dims.get("depth", 0.5))
            item["world_footprint"] = compute_world_footprint_corners(new_x, new_y, w_m, d_m, new_rot)

            # Cascade translation & orbital rotation around parent XY to all transitive `on_surface` children
            dx = new_x - orig_x
            dy = new_y - orig_y
            dz = new_z - orig_z
            drot = new_rot - orig_rot
            rad = math.radians(drot)
            cos_r = math.cos(rad)
            sin_r = math.sin(rad)

            desc_indices = self._collect_surface_descendant_indices(updated_list, rid_str, str(instance_id))
            for d_idx in desc_indices:
                child = updated_list[d_idx]
                cpos = child.get("world_position_m") or [orig_x, orig_y, orig_z]
                ox = float(cpos[0]) - orig_x
                oy = float(cpos[1]) - orig_y
                # Compass +drot is clockwise in floorplan (x, y)
                rx = ox * cos_r + oy * sin_r
                ry = -ox * sin_r + oy * cos_r
                cx = round(new_x + rx, 4)
                cy = round(new_y + ry, 4)
                cz = round(max(0.0, float(cpos[2]) + dz), 4)
                crot = round((float(child.get("rotation_deg", 0.0)) + drot) % 360.0, 2)

                child["world_position_m"] = [cx, cy, cz]
                child["local_center_m"] = [round(cx - wx0, 4), round(cy - wy0, 4)]
                child["rotation_deg"] = crot
                child["placement_mode"] = "free"
                child.pop("wall_id", None)
                cdims = child.get("dimensions_m") or {}
                child["world_footprint"] = compute_world_footprint_corners(
                    cx, cy, float(cdims.get("width", 0.3)), float(cdims.get("depth", 0.3)), crot
                )

            if updated_list != self._furniture_current:
                self._push_undo()
                self._furniture_current = updated_list
                self._sync_dirty_flag()
            return self._build_state_payload()

    def apply_rotate_furniture(
        self,
        room_id: str,
        instance_id: str,
        rotation_deg: float,
    ) -> Dict[str, Any]:
        with self._lock:
            idx = self._find_furniture_index(room_id, instance_id)
            item = self._furniture_current[idx]
            wpos = item.get("world_position_m") or [0.0, 0.0, 0.0]
        return self.apply_move_furniture(
            room_id=room_id,
            instance_id=instance_id,
            world_x=float(wpos[0]),
            world_y=float(wpos[1]),
            z_m=float(wpos[2]),
            rotation_deg=float(rotation_deg),
        )

    def apply_delete_furniture(
        self,
        room_id: str,
        instance_id: str,
    ) -> Dict[str, Any]:
        with self._lock:
            idx = self._find_furniture_index(room_id, instance_id)
            updated_list = copy.deepcopy(self._furniture_current)
            deleted = updated_list.pop(idx)
            del_room = str(deleted.get("room_id") or "")
            del_iid = str(deleted.get("instance_id") or "")
            # Detach direct `on_surface` children so saved room JSON never has dangling `on_instance_id`
            for child in updated_list:
                if str(child.get("room_id") or "") == del_room and str(child.get("on_instance_id") or "") == del_iid:
                    child.pop("on_instance_id", None)
            self._push_undo()
            self._furniture_current = updated_list
            self._sync_dirty_flag()
            return self._build_state_payload()

    def apply_set_finish(
        self,
        room_id: str,
        target: str,
        finish: Optional[Dict[str, Any]],
        wall_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Set or clear (`finish=None`) a room's default wall, specific wall override, floor, or ceiling finish."""
        rid = str(room_id or "").strip()
        tgt = str(target or "").strip().lower()
        if not rid:
            raise ValueError("Missing required field: room_id")
        if tgt not in ("wall_default", "wall_override", "floor", "ceiling"):
            raise ValueError(f"Invalid finish target {tgt!r}; expected wall_default, wall_override, floor, or ceiling.")
        if tgt == "wall_override" and (not wall_id or not str(wall_id).strip()):
            raise ValueError("wall_override requires non-empty 'wall_id'.")

        hydrated: Optional[Dict[str, Any]] = None
        if finish is not None:
            validate_viewer_finish_spec(finish, self.ambientcg_dir)
            hydrated = hydrate_finish_spec_offline(finish, self.ambientcg_dir)

        with self._lock:
            updated = copy.deepcopy(self._finishes_current)
            block = copy.deepcopy(updated.get(rid) or {"room_id": rid})
            if tgt == "wall_default":
                walls_obj = dict(block.get("walls") or {})
                if hydrated is None:
                    walls_obj.pop("default", None)
                else:
                    walls_obj["default"] = hydrated
                if walls_obj:
                    block["walls"] = walls_obj
                else:
                    block.pop("walls", None)
            elif tgt == "wall_override":
                wid = str(wall_id).strip()
                walls_obj = dict(block.get("walls") or {})
                ov = dict(walls_obj.get("overrides") or {})
                if hydrated is None:
                    ov.pop(wid, None)
                else:
                    ov[wid] = hydrated
                if ov:
                    walls_obj["overrides"] = ov
                else:
                    walls_obj.pop("overrides", None)
                if walls_obj:
                    block["walls"] = walls_obj
                else:
                    block.pop("walls", None)
            elif tgt == "floor":
                if hydrated is None:
                    block.pop("floor", None)
                else:
                    block["floor"] = hydrated
            elif tgt == "ceiling":
                if hydrated is None:
                    block.pop("ceiling", None)
                else:
                    block["ceiling"] = hydrated

            if len(block) <= 1:
                updated.pop(rid, None)
            else:
                updated[rid] = block

            if updated != self._finishes_current:
                self._push_undo()
                self._finishes_current = updated
                self._sync_dirty_flag()
            return self._build_state_payload()

    def get_furniture_asset_glb(self, catalogue_id: str) -> Tuple[bytes, str]:
        """Return `(optimized_glb_bytes, etag)` for a referenced `catalogue_id` (thread-safe, O(1) tar read)."""
        cid = str(catalogue_id or "").strip()
        with self._lock:
            asset_ref = copy.deepcopy(self._furniture_assets.get(cid))
            base_dir = self._furniture_path.parent if self._furniture_path else self.workspace_dir
            max_tex = self.furniture_tex_size
            cache_dir = self.glb_cache_dir
        if asset_ref is None:
            raise FileNotFoundError(f"Unknown furniture asset catalogue_id: {cid!r}")

        with self._asset_locks_guard:
            alock = self._asset_locks.get(cid)
            if alock is None:
                alock = threading.Lock()
                self._asset_locks[cid] = alock

        with alock:
            return load_optimized_glb(
                cid,
                asset_ref,
                base_dir=base_dir,
                max_tex_size=max_tex,
                cache_dir=cache_dir,
            )

    def apply_move_wall(
        self,
        wall_id: str,
        delta: float,
        respect_fixed: Optional[bool] = None,
    ) -> Dict[str, Any]:
        with self._lock:
            rf = self.respect_fixed if respect_fixed is None else bool(respect_fixed)
            self.respect_fixed = rf
            sc_box: List[ViewerScene] = []
            updated = move_wall(
                self._current_plan,
                wall_id=str(wall_id),
                delta=float(delta),
                config=self.config,
                respect_fixed=rf,
                orig_scene=self._get_current_scene(),
                out_scene=sc_box,
            )
            return self._commit_update(updated, precomputed_scene=sc_box[-1] if sc_box else None)

    def apply_move_corner(
        self,
        corner_id: str,
        dx: float,
        dy: float,
        respect_fixed: Optional[bool] = None,
    ) -> Dict[str, Any]:
        with self._lock:
            rf = self.respect_fixed if respect_fixed is None else bool(respect_fixed)
            self.respect_fixed = rf
            sc_box: List[ViewerScene] = []
            updated = move_corner(
                self._current_plan,
                corner_id=str(corner_id),
                dx=float(dx),
                dy=float(dy),
                config=self.config,
                respect_fixed=rf,
                orig_scene=self._get_current_scene(),
                out_scene=sc_box,
            )
            return self._commit_update(updated, precomputed_scene=sc_box[-1] if sc_box else None)

    def apply_resize_balcony(
        self,
        railing_id: str,
        delta: float,
        respect_fixed: Optional[bool] = None,
    ) -> Dict[str, Any]:
        with self._lock:
            rf = self.respect_fixed if respect_fixed is None else bool(respect_fixed)
            self.respect_fixed = rf
            sc_box: List[ViewerScene] = []
            updated = resize_balcony(
                self._current_plan,
                railing_id=str(railing_id),
                delta=float(delta),
                config=self.config,
                respect_fixed=rf,
                orig_scene=self._get_current_scene(),
                out_scene=sc_box,
            )
            return self._commit_update(updated, precomputed_scene=sc_box[-1] if sc_box else None)

    def apply_move_opening(
        self,
        opening_id: str,
        target_wall_id: str,
        local_offset: float,
        respect_fixed: Optional[bool] = None,
    ) -> Dict[str, Any]:
        with self._lock:
            rf = self.respect_fixed if respect_fixed is None else bool(respect_fixed)
            self.respect_fixed = rf
            updated = move_opening(
                self._current_plan,
                opening_id=str(opening_id),
                target_wall_id=str(target_wall_id),
                local_offset=float(local_offset),
                config=self.config,
                respect_fixed=rf,
                orig_scene=self._get_current_scene(),
            )
            return self._commit_update(updated)

    def apply_add_opening(
        self,
        wall_id: str,
        opening_type: str,
        local_offset: Optional[float] = None,
        width: Optional[float] = None,
        respect_fixed: Optional[bool] = None,
    ) -> Dict[str, Any]:
        with self._lock:
            rf = self.respect_fixed if respect_fixed is None else bool(respect_fixed)
            self.respect_fixed = rf
            prev_ids = {str(o["id"]) for o in self._current_plan.get("openings", [])}
            updated = add_opening(
                self._current_plan,
                wall_id=str(wall_id),
                opening_type=str(opening_type),
                local_offset=None if local_offset is None else float(local_offset),
                width=None if width is None else float(width),
                config=self.config,
                respect_fixed=rf,
                orig_scene=self._get_current_scene(),
            )
            created_id = next(
                (str(o["id"]) for o in updated.get("openings", []) if str(o["id"]) not in prev_ids),
                None,
            )
            return self._commit_update(updated, extra={"created_opening_id": created_id} if created_id else None)

    def apply_resize_opening(
        self,
        opening_id: str,
        width: float,
        anchor: str = "center",
        respect_fixed: Optional[bool] = None,
    ) -> Dict[str, Any]:
        with self._lock:
            rf = self.respect_fixed if respect_fixed is None else bool(respect_fixed)
            self.respect_fixed = rf
            updated = resize_opening(
                self._current_plan,
                opening_id=str(opening_id),
                new_width=float(width),
                anchor=str(anchor),
                config=self.config,
                respect_fixed=rf,
                orig_scene=self._get_current_scene(),
            )
            return self._commit_update(updated)

    def apply_delete_opening(
        self,
        opening_id: str,
        respect_fixed: Optional[bool] = None,
    ) -> Dict[str, Any]:
        with self._lock:
            rf = self.respect_fixed if respect_fixed is None else bool(respect_fixed)
            self.respect_fixed = rf
            updated = delete_opening(
                self._current_plan,
                opening_id=str(opening_id),
                config=self.config,
                respect_fixed=rf,
            )
            return self._commit_update(updated)

    def apply_flip_opening(
        self,
        opening_id: str,
        respect_fixed: Optional[bool] = None,
    ) -> Dict[str, Any]:
        with self._lock:
            rf = self.respect_fixed if respect_fixed is None else bool(respect_fixed)
            self.respect_fixed = rf
            updated = flip_opening(
                self._current_plan,
                opening_id=str(opening_id),
                config=self.config,
                respect_fixed=rf,
                orig_scene=self._get_current_scene(),
            )
            return self._commit_update(updated)

    def apply_toggle_wall(
        self,
        wall_id: Optional[str] = None,
        seam_id: Optional[str] = None,
        add_door: bool = False,
        respect_fixed: Optional[bool] = None,
    ) -> Dict[str, Any]:
        with self._lock:
            rf = self.respect_fixed if respect_fixed is None else bool(respect_fixed)
            self.respect_fixed = rf
            updated = toggle_wall_open_plan(
                self._current_plan,
                wall_id=None if not wall_id else str(wall_id),
                seam_id=None if not seam_id else str(seam_id),
                add_door=bool(add_door),
                config=self.config,
                respect_fixed=rf,
                orig_scene=self._get_current_scene(),
            )
            return self._commit_update(updated)

    def apply_update_room(
        self,
        room_id: str,
        room_type: str,
        respect_fixed: Optional[bool] = None,
    ) -> Dict[str, Any]:
        with self._lock:
            rf = self.respect_fixed if respect_fixed is None else bool(respect_fixed)
            self.respect_fixed = rf
            updated = update_room_type(
                self._current_plan,
                room_id=str(room_id),
                new_type=str(room_type),
                config=self.config,
                respect_fixed=rf,
            )
            return self._commit_update(updated)

    def undo(self) -> Dict[str, Any]:
        with self._lock:
            if not self._undo_stack:
                raise EditRejectedError("Nothing to undo.")
            self._redo_stack.append(
                (
                    copy.deepcopy(self._current_plan),
                    copy.deepcopy(self._furniture_current),
                    copy.deepcopy(self._finishes_current),
                )
            )
            prev_plan, prev_furn, prev_fin = self._undo_stack.pop()
            plan_changed = prev_plan != self._current_plan
            self._current_plan = prev_plan
            self._furniture_current = prev_furn
            self._finishes_current = prev_fin
            self._sync_dirty_flag()
            if plan_changed:
                self._invalidate_scene_cache()
            return self._build_state_payload()

    def redo(self) -> Dict[str, Any]:
        with self._lock:
            if not self._redo_stack:
                raise EditRejectedError("Nothing to redo.")
            self._undo_stack.append(
                (
                    copy.deepcopy(self._current_plan),
                    copy.deepcopy(self._furniture_current),
                    copy.deepcopy(self._finishes_current),
                )
            )
            next_plan, next_furn, next_fin = self._redo_stack.pop()
            plan_changed = next_plan != self._current_plan
            self._current_plan = next_plan
            self._furniture_current = next_furn
            self._finishes_current = next_fin
            self._sync_dirty_flag()
            if plan_changed:
                self._invalidate_scene_cache()
            return self._build_state_payload()

    def save(self, filename: Optional[str] = None) -> Dict[str, Any]:
        with self._lock:
            plan_changed = self._current_plan != self._disk_plan
            furn_changed = self._furniture_current != self._furniture_disk
            fin_changed = self._finishes_current != self._finishes_disk
            saved_paths: List[str] = []

            if filename:
                target = self._resolve_safe_filename(filename, allow_new=True)
                self.active_path = target
                self._opened_furnished_directly = False
                save_raw_plan(self._current_plan, target)
                self._disk_plan = copy.deepcopy(self._current_plan)
                saved_paths.append(str(target))
            elif self._opened_furnished_directly:
                if plan_changed:
                    raise EditRejectedError(
                        "Cannot overwrite furnished_plan.json with edited floorplan geometry; use 'Save As' to save the floorplan."
                    )
            else:
                if plan_changed or (not furn_changed and not fin_changed):
                    save_raw_plan(self._current_plan, self.active_path)
                    self._disk_plan = copy.deepcopy(self._current_plan)
                    saved_paths.append(str(self.active_path))

            if (
                not filename
                and furn_changed
                and self._furniture_path is not None
                and self._furniture_plan_meta is not None
            ):
                written_furn = save_furnished_updates(
                    self._furniture_path,
                    self._furniture_plan_meta,
                    self._furniture_disk,
                    self._furniture_current,
                )
                self._furniture_plan_meta = copy.deepcopy(self._furniture_plan_meta)
                self._furniture_plan_meta["furniture"] = copy.deepcopy(self._furniture_current)
                self._furniture_disk = copy.deepcopy(self._furniture_current)
                saved_paths.extend(str(p) for p in written_furn)

            if not filename and fin_changed:
                plan_dir = self._furniture_path.parent if self._furniture_path is not None else self.workspace_dir
                written_fin = save_finishes_updates(
                    plan_dir=plan_dir,
                    furnished_plan_path=self._furniture_path,
                    base_furnished_payload=self._furniture_plan_meta,
                    original_finishes=self._finishes_disk,
                    updated_finishes=self._finishes_current,
                    room_wall_geometries=self._room_wall_geoms,
                )
                if self._furniture_plan_meta is not None:
                    self._furniture_plan_meta = copy.deepcopy(self._furniture_plan_meta)
                    room_type_by_id = {
                        str(rm["room_id"]): str(rm.get("room_type") or "")
                        for rm in (self._furniture_plan_meta.get("rooms") or ())
                        if isinstance(rm, dict) and rm.get("room_id")
                    }
                    merged_sf: Dict[str, Dict[str, Any]] = {}
                    for rid, block in self._finishes_current.items():
                        entry = copy.deepcopy(block)
                        if room_type_by_id.get(rid):
                            entry["room_type"] = room_type_by_id[rid]
                        if self._room_wall_geoms.get(rid):
                            entry["wall_geometries"] = copy.deepcopy(self._room_wall_geoms[rid])
                        merged_sf[rid] = entry
                    self._furniture_plan_meta["surface_finishes"] = merged_sf
                self._finishes_disk = copy.deepcopy(self._finishes_current)
                for p in written_fin:
                    sp = str(p)
                    if sp not in saved_paths:
                        saved_paths.append(sp)

            self._sync_dirty_flag()
            payload = self._build_state_payload()
            payload["saved_to"] = saved_paths[0] if saved_paths else str(self.active_path)
            payload["saved_files"] = saved_paths
            return payload

    def reload(self) -> Dict[str, Any]:
        with self._lock:
            self._disk_plan = self._load_active_plan_and_furniture(
                self.active_path,
                use_explicit_furnished=self._explicit_furnished_path is not None,
            )
            self._current_plan = copy.deepcopy(self._disk_plan)
            self._undo_stack.clear()
            self._redo_stack.clear()
            self._dirty = False
            self._invalidate_scene_cache()
            return self._build_state_payload()

    def export_glb(
        self,
        *,
        include_roof: bool = True,
        include_furniture: bool = True,
        door_angle_deg: float = 35.0,
    ) -> Tuple[bytes, str]:
        """Export the live in-memory session (including unsaved edits) to 3ds Max-ready `.glb` bytes."""
        with self._lock:
            state_payload = self._build_state_payload()
            scene_dict = copy.deepcopy(state_payload["scene"])
            furniture = copy.deepcopy(state_payload["furniture"])
            surface_finishes = copy.deepcopy(state_payload["surface_finishes"])
            room_wall_geoms = copy.deepcopy(state_payload["room_wall_geometries"])
            base_dir = self._furniture_path.parent if self._furniture_path else self.workspace_dir
            tex_size = self.furniture_tex_size
            cache_dir = self.glb_cache_dir
            acg_dir = self.ambientcg_dir
            plan_id = str(scene_dict.get("plan_id") or self.active_path.stem)

        # Lazy import keeps `viewer_3d` decoupled from `shapely`/`PIL` unless export is invoked
        from glb_export.builder import GlbExportConfig, build_glb_bytes_from_session_state

        cfg = GlbExportConfig(
            include_roof=bool(include_roof),
            include_furniture=bool(include_furniture),
            door_angle_deg=float(door_angle_deg),
            furniture_tex_size=int(tex_size),
            ambientcg_dir=acg_dir,
            glb_cache_dir=cache_dir,
        )
        glb_bytes = build_glb_bytes_from_session_state(
            scene_dict=scene_dict,
            furniture=furniture,
            surface_finishes=surface_finishes,
            room_wall_geometries=room_wall_geoms,
            config=cfg,
            base_dir=base_dir,
        )
        safe_name = "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in plan_id).strip("_") or "floorplan"
        return glb_bytes, f"{safe_name}.glb"

    def get_render_capabilities(self) -> Dict[str, Any]:
        return self.render_manager.get_capabilities()

    def start_offline_render(self, params: Dict[str, Any]) -> Dict[str, Any]:
        tier = str(params.get("tier") or "medium").strip().lower()
        with self._lock:
            state_payload = self._build_state_payload()
            scene_dict = copy.deepcopy(state_payload["scene"])
            furniture = copy.deepcopy(state_payload["furniture"])
            surface_finishes = copy.deepcopy(state_payload["surface_finishes"])
            room_wall_geoms = copy.deepcopy(state_payload["room_wall_geometries"])
            base_dir = self._furniture_path.parent if self._furniture_path else self.workspace_dir
            renders_dir = base_dir / "renders"
            tex_size = self.furniture_tex_size
            cache_dir = self.glb_cache_dir
            acg_dir = self.ambientcg_dir
            plan_id = str(scene_dict.get("plan_id") or self.active_path.stem)

        if tier == "light":
            png_b64 = params.get("png_base64")
            if not isinstance(png_b64, str) or not png_b64.strip():
                raise ValueError("Light tier render requires 'png_base64'.")
            return self.render_manager.save_light_snapshot(
                plan_id=plan_id,
                renders_dir=renders_dir,
                png_base64=png_b64,
                width=int(params.get("width") or 1920),
                height=int(params.get("height") or 1080),
            )

        cam = params.get("camera")
        if not isinstance(cam, dict) or not isinstance(cam.get("eye"), list) or not isinstance(cam.get("target"), list):
            raise ValueError("Cycles render requires camera={eye:[x,y,z], target:[x,y,z], fov_deg}.")
        exposure_ev = float(params.get("exposure_ev") or 0.0)
        if not math.isfinite(exposure_ev):
            raise ValueError("exposure_ev must be finite.")
        exposure_ev = max(-3.0, min(3.0, exposure_ev))

        return self.render_manager.start_cycles_render(
            plan_id=plan_id,
            renders_dir=renders_dir,
            tier=tier,
            camera=cam,
            lighting_preset=str(params.get("lighting_preset") or "golden"),
            sun_elevation_deg=float(params["sun_elevation_deg"]) if params.get("sun_elevation_deg") is not None else None,
            sun_azimuth_deg=float(params["sun_azimuth_deg"]) if params.get("sun_azimuth_deg") is not None else None,
            ceiling_lights_mode=str(params.get("ceiling_lights_mode") or "auto"),
            lamps_mode=str(params.get("lamps_mode") or "auto"),
            width=int(params["width"]) if params.get("width") else None,
            height=int(params["height"]) if params.get("height") else None,
            exposure_ev=exposure_ev,
            scene_dict=scene_dict,
            furniture=furniture,
            surface_finishes=surface_finishes,
            room_wall_geometries=room_wall_geoms,
            base_dir=base_dir,
            ambientcg_dir=acg_dir,
            glb_cache_dir=cache_dir,
            furniture_tex_size=tex_size,
        )


class ViewerHTTPServer(ThreadingHTTPServer):
    """ThreadingHTTPServer holding an `EditorSession` reference."""

    allow_reuse_address = True
    daemon_threads = True

    def __init__(
        self,
        server_address: Tuple[str, int],
        session: EditorSession,
        verbose: bool = False,
    ) -> None:
        self.session = session
        self.verbose = verbose
        super().__init__(server_address, _ViewerRequestHandler)

    def server_close(self) -> None:
        try:
            self.session.render_manager.shutdown()
        finally:
            super().server_close()


class _ViewerRequestHandler(BaseHTTPRequestHandler):
    server: ViewerHTTPServer

    def log_message(self, format: str, *args: Any) -> None:
        if self.server.verbose:
            super().log_message(format, *args)

    def _accepts_gzip(self) -> bool:
        ae = str(self.headers.get("Accept-Encoding", "") or "")
        return "gzip" in ae.lower()

    def _send_json(self, status: int, data: Dict[str, Any]) -> None:
        raw = json.dumps(data, separators=(",", ":")).encode("utf-8")
        use_gzip = len(raw) >= 1024 and self._accepts_gzip()
        body = gzip.compress(raw, compresslevel=5) if use_gzip else raw
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        if use_gzip:
            self.send_header("Content-Encoding", "gzip")
            self.send_header("Vary", "Accept-Encoding")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_static_file(self, file_path: Path) -> None:
        resolved = file_path.resolve()
        static_root = STATIC_DIR.resolve()
        if static_root not in resolved.parents and resolved != static_root:
            self._send_json(HTTPStatus.FORBIDDEN, {"error": "Forbidden static path."})
            return
        if not resolved.is_file():
            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Static file not found: {file_path.name}"})
            return

        raw, gz_bytes, etag, ctype = _get_cached_static_asset(resolved)
        is_vendor = (static_root / "vendor") in resolved.parents
        cache_ctrl = "public, max-age=86400" if is_vendor else "no-cache"

        inm = str(self.headers.get("If-None-Match", "") or "").strip()
        if inm and (inm == etag or etag in [tok.strip() for tok in inm.split(",")]):
            self.send_response(HTTPStatus.NOT_MODIFIED)
            self.send_header("ETag", etag)
            self.send_header("Cache-Control", cache_ctrl)
            self.end_headers()
            return

        use_gzip = gz_bytes is not None and self._accepts_gzip()
        body = gz_bytes if use_gzip and gz_bytes is not None else raw
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", ctype)
        self.send_header("ETag", etag)
        self.send_header("Cache-Control", cache_ctrl)
        if use_gzip:
            self.send_header("Content-Encoding", "gzip")
            self.send_header("Vary", "Accept-Encoding")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_json_body(self) -> Dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0") or "0")
        if length <= 0:
            return {}
        raw = self.rfile.read(length)
        parsed = json.loads(raw.decode("utf-8"))
        if not isinstance(parsed, dict):
            raise ValueError("Request body must be a JSON object.")
        return parsed

    def do_GET(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        qs = urllib.parse.parse_qs(parsed.query)

        try:
            if path in ("/", "/index.html"):
                self._send_static_file(STATIC_DIR / "index.html")
                return
            if path.startswith("/static/"):
                rel = urllib.parse.unquote(path[len("/static/") :])
                self._send_static_file(STATIC_DIR / rel)
                return
            if path == "/api/files":
                self._send_json(HTTPStatus.OK, self.server.session.list_files())
                return
            if path == "/api/plan":
                file_param = qs.get("file", [None])[0]
                rf_raw = qs.get("respect_fixed", [None])[0]
                rf = None if rf_raw is None else (rf_raw.lower() in ("1", "true", "yes"))
                self._send_json(HTTPStatus.OK, self.server.session.get_plan(filename=file_param, respect_fixed=rf))
                return
            if path.startswith("/api/furniture-asset/"):
                cid = urllib.parse.unquote(path[len("/api/furniture-asset/") :])
                glb_bytes, etag = self.server.session.get_furniture_asset_glb(cid)
                inm = str(self.headers.get("If-None-Match", "") or "").strip()
                if inm and (inm == etag or etag in [tok.strip() for tok in inm.split(",")]):
                    self.send_response(HTTPStatus.NOT_MODIFIED)
                    self.send_header("ETag", etag)
                    self.send_header("Cache-Control", "public, max-age=86400")
                    self.end_headers()
                    return
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "model/gltf-binary")
                self.send_header("ETag", etag)
                self.send_header("Cache-Control", "public, max-age=86400")
                self.send_header("Content-Length", str(len(glb_bytes)))
                self.end_headers()
                try:
                    self.wfile.write(glb_bytes)
                except (BrokenPipeError, ConnectionResetError):
                    pass
                return
            if path == "/api/surface-materials":
                res = search_offline_surface_materials(
                    query=qs.get("q", [""])[0],
                    surface=qs.get("surface", [""])[0],
                    category=qs.get("category", [""])[0],
                    limit=int(qs.get("limit", ["40"])[0] or 40),
                    ambientcg_dir=self.server.session.ambientcg_dir,
                )
                self._send_json(HTTPStatus.OK, res)
                return
            if path.startswith("/api/surface-texture/"):
                rel_parts = urllib.parse.unquote(path[len("/api/surface-texture/") :]).split("/")
                if len(rel_parts) != 2:
                    raise PathSecurityError("Expected /api/surface-texture/<asset_id>/<filename>")
                raw_tex, etag, ctype = read_surface_texture_file(
                    rel_parts[0],
                    rel_parts[1],
                    ambientcg_dir=self.server.session.ambientcg_dir,
                )
                inm = str(self.headers.get("If-None-Match", "") or "").strip()
                if inm and (inm == etag or etag in [tok.strip() for tok in inm.split(",")]):
                    self.send_response(HTTPStatus.NOT_MODIFIED)
                    self.send_header("ETag", etag)
                    self.send_header("Cache-Control", "public, max-age=86400")
                    self.end_headers()
                    return
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", ctype)
                self.send_header("ETag", etag)
                self.send_header("Cache-Control", "public, max-age=86400")
                self.send_header("Content-Length", str(len(raw_tex)))
                self.end_headers()
                try:
                    self.wfile.write(raw_tex)
                except (BrokenPipeError, ConnectionResetError):
                    pass
                return
            if path == "/api/render/capabilities":
                self._send_json(HTTPStatus.OK, self.server.session.get_render_capabilities())
                return
            if path.startswith("/api/render/status/"):
                job_id = urllib.parse.unquote(path[len("/api/render/status/") :]).strip()
                self._send_json(HTTPStatus.OK, self.server.session.render_manager.get_job_status(job_id))
                return
            if path.startswith("/api/render/image/"):
                job_id = urllib.parse.unquote(path[len("/api/render/image/") :]).strip()
                raw_png, fname = self.server.session.render_manager.get_job_image(job_id)
                download = qs.get("download", ["0"])[0] in ("1", "true", "yes")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "image/png")
                if download:
                    self.send_header("Content-Disposition", f'attachment; filename="{fname}"')
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(raw_png)))
                self.end_headers()
                try:
                    self.wfile.write(raw_png)
                except (BrokenPipeError, ConnectionResetError):
                    pass
                return
            if path == "/api/export/glb":
                inc_roof = qs.get("roof", ["1"])[0].lower() not in ("0", "false", "no")
                inc_furn = qs.get("furniture", ["1"])[0].lower() not in ("0", "false", "no")
                door_ang = float(qs.get("door_angle", ["35"])[0] or 35.0)
                if not math.isfinite(door_ang):
                    raise ValueError("door_angle must be a finite number.")
                glb_bytes, dl_name = self.server.session.export_glb(
                    include_roof=inc_roof,
                    include_furniture=inc_furn,
                    door_angle_deg=door_ang,
                )
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "model/gltf-binary")
                self.send_header("Content-Disposition", f'attachment; filename="{dl_name}"')
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(glb_bytes)))
                self.end_headers()
                try:
                    self.wfile.write(glb_bytes)
                except (BrokenPipeError, ConnectionResetError):
                    pass
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown route: {path}"})
        except (PathSecurityError, PermissionError) as exc:
            self._send_json(HTTPStatus.FORBIDDEN, {"error": str(exc)})
        except FileNotFoundError as exc:
            self._send_json(HTTPStatus.NOT_FOUND, {"error": str(exc)})
        except (ValueError, EditRejectedError) as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})

    def do_POST(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path

        try:
            body = self._read_json_body()
            sess = self.server.session

            if path == "/api/plan/move-wall":
                if "wall_id" not in body or "delta" not in body:
                    raise ValueError("Missing required fields: wall_id, delta")
                rf = body.get("respect_fixed")
                res = sess.apply_move_wall(
                    wall_id=str(body["wall_id"]),
                    delta=float(body["delta"]),
                    respect_fixed=None if rf is None else bool(rf),
                )
                self._send_json(HTTPStatus.OK, res)
                return

            if path == "/api/plan/move-corner":
                for k in ("corner_id", "dx", "dy"):
                    if k not in body:
                        raise ValueError(f"Missing required field: {k}")
                rf = body.get("respect_fixed")
                res = sess.apply_move_corner(
                    corner_id=str(body["corner_id"]),
                    dx=float(body["dx"]),
                    dy=float(body["dy"]),
                    respect_fixed=None if rf is None else bool(rf),
                )
                self._send_json(HTTPStatus.OK, res)
                return

            if path == "/api/plan/resize-balcony":
                for k in ("railing_id", "delta"):
                    if k not in body:
                        raise ValueError(f"Missing required field: {k}")
                rf = body.get("respect_fixed")
                res = sess.apply_resize_balcony(
                    railing_id=str(body["railing_id"]),
                    delta=float(body["delta"]),
                    respect_fixed=None if rf is None else bool(rf),
                )
                self._send_json(HTTPStatus.OK, res)
                return

            if path == "/api/plan/move-opening":
                for k in ("opening_id", "target_wall_id", "local_offset"):
                    if k not in body:
                        raise ValueError(f"Missing required field: {k}")
                rf = body.get("respect_fixed")
                res = sess.apply_move_opening(
                    opening_id=str(body["opening_id"]),
                    target_wall_id=str(body["target_wall_id"]),
                    local_offset=float(body["local_offset"]),
                    respect_fixed=None if rf is None else bool(rf),
                )
                self._send_json(HTTPStatus.OK, res)
                return

            if path == "/api/plan/add-opening":
                for k in ("wall_id", "type"):
                    if k not in body:
                        raise ValueError(f"Missing required field: {k}")
                rf = body.get("respect_fixed")
                res = sess.apply_add_opening(
                    wall_id=str(body["wall_id"]),
                    opening_type=str(body["type"]),
                    local_offset=body.get("local_offset"),
                    width=body.get("width"),
                    respect_fixed=None if rf is None else bool(rf),
                )
                self._send_json(HTTPStatus.OK, res)
                return

            if path == "/api/plan/resize-opening":
                for k in ("opening_id", "width"):
                    if k not in body:
                        raise ValueError(f"Missing required field: {k}")
                rf = body.get("respect_fixed")
                res = sess.apply_resize_opening(
                    opening_id=str(body["opening_id"]),
                    width=float(body["width"]),
                    anchor=str(body.get("anchor", "center")),
                    respect_fixed=None if rf is None else bool(rf),
                )
                self._send_json(HTTPStatus.OK, res)
                return

            if path == "/api/plan/delete-opening":
                if "opening_id" not in body:
                    raise ValueError("Missing required field: opening_id")
                rf = body.get("respect_fixed")
                res = sess.apply_delete_opening(
                    opening_id=str(body["opening_id"]),
                    respect_fixed=None if rf is None else bool(rf),
                )
                self._send_json(HTTPStatus.OK, res)
                return

            if path == "/api/plan/flip-opening":
                if "opening_id" not in body:
                    raise ValueError("Missing required field: opening_id")
                rf = body.get("respect_fixed")
                res = sess.apply_flip_opening(
                    opening_id=str(body["opening_id"]),
                    respect_fixed=None if rf is None else bool(rf),
                )
                self._send_json(HTTPStatus.OK, res)
                return

            if path == "/api/plan/toggle-wall":
                rf = body.get("respect_fixed")
                res = sess.apply_toggle_wall(
                    wall_id=body.get("wall_id"),
                    seam_id=body.get("seam_id"),
                    add_door=bool(body.get("add_door", False)),
                    respect_fixed=None if rf is None else bool(rf),
                )
                self._send_json(HTTPStatus.OK, res)
                return

            if path == "/api/plan/update-room":
                for k in ("room_id", "type"):
                    if k not in body:
                        raise ValueError(f"Missing required field: {k}")
                rf = body.get("respect_fixed")
                res = sess.apply_update_room(
                    room_id=str(body["room_id"]),
                    room_type=str(body["type"]),
                    respect_fixed=None if rf is None else bool(rf),
                )
                self._send_json(HTTPStatus.OK, res)
                return

            if path == "/api/furniture/move":
                for k in ("room_id", "instance_id", "world_x", "world_y"):
                    if k not in body:
                        raise ValueError(f"Missing required field: {k}")
                res = sess.apply_move_furniture(
                    room_id=str(body["room_id"]),
                    instance_id=str(body["instance_id"]),
                    world_x=float(body["world_x"]),
                    world_y=float(body["world_y"]),
                    z_m=None if body.get("z_m") is None else float(body["z_m"]),
                    rotation_deg=None if body.get("rotation_deg") is None else float(body["rotation_deg"]),
                )
                self._send_json(HTTPStatus.OK, res)
                return

            if path == "/api/furniture/rotate":
                for k in ("room_id", "instance_id", "rotation_deg"):
                    if k not in body:
                        raise ValueError(f"Missing required field: {k}")
                res = sess.apply_rotate_furniture(
                    room_id=str(body["room_id"]),
                    instance_id=str(body["instance_id"]),
                    rotation_deg=float(body["rotation_deg"]),
                )
                self._send_json(HTTPStatus.OK, res)
                return

            if path == "/api/furniture/delete":
                for k in ("room_id", "instance_id"):
                    if k not in body:
                        raise ValueError(f"Missing required field: {k}")
                res = sess.apply_delete_furniture(
                    room_id=str(body["room_id"]),
                    instance_id=str(body["instance_id"]),
                )
                self._send_json(HTTPStatus.OK, res)
                return

            if path == "/api/finishes/set":
                for k in ("room_id", "target"):
                    if k not in body:
                        raise ValueError(f"Missing required field: {k}")
                res = sess.apply_set_finish(
                    room_id=str(body["room_id"]),
                    target=str(body["target"]),
                    finish=body.get("finish"),
                    wall_id=body.get("wall_id"),
                )
                self._send_json(HTTPStatus.OK, res)
                return

            if path == "/api/plan/undo":
                self._send_json(HTTPStatus.OK, sess.undo())
                return

            if path == "/api/plan/redo":
                self._send_json(HTTPStatus.OK, sess.redo())
                return

            if path == "/api/plan/save":
                filename = body.get("filename")
                self._send_json(HTTPStatus.OK, sess.save(filename=filename))
                return

            if path == "/api/render/start":
                res = sess.start_offline_render(body)
                self._send_json(HTTPStatus.OK, res)
                return

            if path.startswith("/api/render/cancel/"):
                job_id = urllib.parse.unquote(path[len("/api/render/cancel/") :]).strip()
                res = sess.render_manager.cancel_job(job_id)
                self._send_json(HTTPStatus.OK, res)
                return

            if path == "/api/plan/reload":
                self._send_json(HTTPStatus.OK, sess.reload())
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown route: {path}"})
        except PathSecurityError as exc:
            self._send_json(HTTPStatus.FORBIDDEN, {"error": str(exc)})
        except FileNotFoundError as exc:
            self._send_json(HTTPStatus.NOT_FOUND, {"error": str(exc)})
        except RenderConflictError as exc:
            self._send_json(HTTPStatus.CONFLICT, {"error": str(exc)})
        except (ValueError, EditRejectedError, json.JSONDecodeError) as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})


def create_server(
    input_path: Union[str, Path],
    host: str = "127.0.0.1",
    port: int = 8765,
    config: Optional[ViewerConfig] = None,
    respect_fixed: bool = False,
    verbose: bool = False,
    furnished_path: Optional[Union[str, Path]] = None,
    furniture_tex_size: int = 512,
    glb_cache_dir: Optional[Path] = DEFAULT_GLB_CACHE_DIR,
) -> ViewerHTTPServer:
    """Create and bind a `ViewerHTTPServer` ready to call `.serve_forever()`."""
    session = EditorSession(
        input_path=input_path,
        config=config,
        respect_fixed=respect_fixed,
        furnished_path=furnished_path,
        furniture_tex_size=furniture_tex_size,
        glb_cache_dir=glb_cache_dir,
    )
    return ViewerHTTPServer((host, int(port)), session=session, verbose=verbose)
