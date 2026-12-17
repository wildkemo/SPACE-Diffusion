"""Lightweight local stdlib HTTP server and session state manager for `viewer_3d`."""

from __future__ import annotations

import copy
import gzip
import hashlib
import json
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
from viewer_3d.model import (
    EditRejectedError,
    ViewerConfig,
    ViewerScene,
    list_floorplan_files,
    load_raw_plan,
    save_raw_plan,
)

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
    ) -> None:
        self.config = config or ViewerConfig()
        self.respect_fixed = bool(respect_fixed)
        self._lock = threading.Lock()

        p = Path(input_path).resolve()
        if p.is_file():
            self.workspace_dir = p.parent
            self.active_path = p
        elif p.is_dir():
            self.workspace_dir = p
            files = list_floorplan_files(p)
            if not files:
                raise FileNotFoundError(f"No recognized floorplan JSON files found in {p}")
            self.active_path = (p / files[0]["name"]).resolve()
        else:
            raise FileNotFoundError(f"Input path does not exist: {input_path}")

        self._disk_plan: Dict[str, Any] = load_raw_plan(self.active_path)
        self._current_plan: Dict[str, Any] = copy.deepcopy(self._disk_plan)
        self._undo_stack: List[Dict[str, Any]] = []
        self._redo_stack: List[Dict[str, Any]] = []
        self._dirty: bool = False
        self._plan_revision: int = 0
        self._cached_scene_key: Optional[Tuple[int, bool]] = None
        self._cached_scene: Optional[ViewerScene] = None
        self._cached_scene_dict: Optional[Dict[str, Any]] = None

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
            "can_undo": len(self._undo_stack) > 0,
            "can_redo": len(self._redo_stack) > 0,
            "respect_fixed": bool(self.respect_fixed),
            "scene": scene_dict,
        }

    def list_files(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "workspace_dir": str(self.workspace_dir),
                "active_file": self.active_path.name,
                "files": list_floorplan_files(self.workspace_dir),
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
                    self._disk_plan = load_raw_plan(target)
                    self._current_plan = copy.deepcopy(self._disk_plan)
                    self.active_path = target
                    self._undo_stack.clear()
                    self._redo_stack.clear()
                    self._dirty = False
                    self._invalidate_scene_cache()
            return self._build_state_payload()

    def _push_undo(self) -> None:
        self._undo_stack.append(copy.deepcopy(self._current_plan))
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
            self._dirty = self._current_plan != self._disk_plan
            self._invalidate_scene_cache()
        payload = self._build_state_payload(precomputed_scene=precomputed_scene)
        if extra:
            payload.update(extra)
        return payload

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
            self._redo_stack.append(copy.deepcopy(self._current_plan))
            self._current_plan = self._undo_stack.pop()
            self._dirty = self._current_plan != self._disk_plan
            self._invalidate_scene_cache()
            return self._build_state_payload()

    def redo(self) -> Dict[str, Any]:
        with self._lock:
            if not self._redo_stack:
                raise EditRejectedError("Nothing to redo.")
            self._undo_stack.append(copy.deepcopy(self._current_plan))
            self._current_plan = self._redo_stack.pop()
            self._dirty = self._current_plan != self._disk_plan
            self._invalidate_scene_cache()
            return self._build_state_payload()

    def save(self, filename: Optional[str] = None) -> Dict[str, Any]:
        with self._lock:
            if filename:
                target = self._resolve_safe_filename(filename, allow_new=True)
                self.active_path = target
            else:
                target = self.active_path
            save_raw_plan(self._current_plan, target)
            self._disk_plan = copy.deepcopy(self._current_plan)
            self._dirty = False
            payload = self._build_state_payload()
            payload["saved_to"] = str(target)
            return payload

    def reload(self) -> Dict[str, Any]:
        with self._lock:
            self._disk_plan = load_raw_plan(self.active_path)
            self._current_plan = copy.deepcopy(self._disk_plan)
            self._undo_stack.clear()
            self._redo_stack.clear()
            self._dirty = False
            self._invalidate_scene_cache()
            return self._build_state_payload()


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
            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown route: {path}"})
        except PathSecurityError as exc:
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

            if path == "/api/plan/reload":
                self._send_json(HTTPStatus.OK, sess.reload())
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown route: {path}"})
        except PathSecurityError as exc:
            self._send_json(HTTPStatus.FORBIDDEN, {"error": str(exc)})
        except FileNotFoundError as exc:
            self._send_json(HTTPStatus.NOT_FOUND, {"error": str(exc)})
        except (ValueError, EditRejectedError, json.JSONDecodeError) as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})


def create_server(
    input_path: Union[str, Path],
    host: str = "127.0.0.1",
    port: int = 8765,
    config: Optional[ViewerConfig] = None,
    respect_fixed: bool = False,
    verbose: bool = False,
) -> ViewerHTTPServer:
    """Create and bind a `ViewerHTTPServer` ready to call `.serve_forever()`."""
    session = EditorSession(input_path=input_path, config=config, respect_fixed=respect_fixed)
    return ViewerHTTPServer((host, int(port)), session=session, verbose=verbose)
