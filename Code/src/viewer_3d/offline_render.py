"""3-Tier Offline Photorealistic Renderer Manager for `viewer_3d` (Light / Medium / Heavy).

Tiers:
- `light`:  In-browser Viewer HQ Supersampled Snapshot (~1-2s, saved via `save_light_snapshot`)
- `medium`: Blender 4.2 LTS Cycles Fast + Intel OpenImageDenoise (OIDN) (~15-30s)
- `heavy`:  Blender 4.2 LTS Cycles Photorealistic + OIDN (~1-3 min)

Caches exported `.glb` scenes per `(plan_hash, furniture_hash, finishes_hash)` so taking
multiple photos while walking through rooms skips re-exporting geometry.
"""

from __future__ import annotations

import atexit
import base64
import binascii
import hashlib
import json
import math
import os
import re
import shutil
import signal
import subprocess
import tempfile
import threading
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

_REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_BLENDER_DIR = _REPO_ROOT / "tools" / "blender"
DEFAULT_RENDER_CACHE_DIR = Path(__file__).resolve().parents[2] / ".render_scene_cache"
BLENDER_SCRIPT_PATH = Path(__file__).resolve().parent / "blender_render_script.py"

TIER_PRESETS: Dict[str, Dict[str, Any]] = {
    "light": {
        "id": "light",
        "label": "Light · Instant HQ",
        "engine": "viewer_hq",
        "default_width": 1920,
        "default_height": 1080,
        "samples": 1,
        "max_bounces": 2,
        "description": "In-browser supersampled HQ snapshot (~1–2s)",
    },
    "medium": {
        "id": "medium",
        "label": "Medium · Cycles Fast",
        "engine": "blender_cycles",
        "default_width": 1280,
        "default_height": 720,
        "samples": 32,
        "max_bounces": 4,
        "description": "Blender Cycles CPU + Intel OIDN denoiser (~15–35s)",
    },
    "heavy": {
        "id": "heavy",
        "label": "Heavy · Cycles Photoreal",
        "engine": "blender_cycles",
        "default_width": 1920,
        "default_height": 1080,
        "samples": 96,
        "max_bounces": 8,
        "description": "Full 8-bounce GI Cycles path tracing + OIDN (~1–3m)",
    },
}

_LAMP_CATEGORIES = frozenset({"floor_lamp", "table_lamp", "desk_lamp", "wall_sconce", "lamp", "chandelier", "pendant_light"})
_SAMPLE_RE = re.compile(r"Sample\s+(\d+)\s*/\s*(\d+)")
MAX_CACHED_SCENES = 3


class RenderConflictError(RuntimeError):
    """Raised when a Cycles render is requested while another Cycles render is already running."""


def _validate_camera_payload(camera: Any) -> Dict[str, Any]:
    if not isinstance(camera, dict):
        raise ValueError("camera must be a JSON object with eye, target, and fov_deg.")
    for key in ("eye", "target"):
        vec = camera.get(key)
        if not isinstance(vec, list) or len(vec) != 3:
            raise ValueError(f"camera.{key} must be a 3-element [x, y, z] list.")
        for v in vec:
            if not isinstance(v, (int, float)) or isinstance(v, bool) or not math.isfinite(float(v)):
                raise ValueError(f"camera.{key} contains non-finite coordinate: {v!r}")
    fov = camera.get("fov_deg", 68.0)
    if not isinstance(fov, (int, float)) or isinstance(fov, bool) or not math.isfinite(float(fov)) or not (15.0 <= float(fov) <= 120.0):
        raise ValueError(f"camera.fov_deg must be a finite number in [15, 120], got {fov!r}")
    return {
        "eye": [float(x) for x in camera["eye"]],
        "target": [float(x) for x in camera["target"]],
        "fov_deg": float(fov),
    }


def find_blender_executable(custom_dir: Optional[Path] = None) -> Optional[Path]:
    """Auto-detect Blender via `BLENDER_BIN` env var, `tools/blender/blender`, or system `PATH`."""
    env_bin = os.environ.get("BLENDER_BIN", "").strip()
    if env_bin:
        p = Path(env_bin)
        if p.is_file() and os.access(p, os.X_OK):
            return p.resolve()

    local_dir = Path(custom_dir) if custom_dir is not None else DEFAULT_BLENDER_DIR
    cand = local_dir / "blender"
    if cand.is_file() and os.access(cand, os.X_OK):
        return cand.resolve()

    found = shutil.which("blender")
    if found:
        return Path(found).resolve()
    return None


def get_blender_version(blender_bin: Optional[Path]) -> Optional[str]:
    if blender_bin is None or not blender_bin.is_file():
        return None
    try:
        proc = subprocess.run([str(blender_bin), "--version"], capture_output=True, text=True, timeout=5)
        if proc.returncode == 0 and proc.stdout:
            return proc.stdout.splitlines()[0].strip()
    except Exception:
        pass
    return None


def parse_cycles_progress_line(line: str, total_samples: int) -> Tuple[Optional[float], Optional[str]]:
    """Parse Blender Cycles stdout line into `(progress_0_to_1, stage_label)`."""
    s = line.strip()
    if not s:
        return None, None
    if s.startswith("RENDER_STAGE:"):
        stage = s[len("RENDER_STAGE:") :].strip()
        if "Importing" in stage:
            return 0.12, stage
        if "Setting up" in stage:
            return 0.22, stage
        if "Path tracing" in stage:
            return 0.26, stage
        if "Complete" in stage:
            return 1.0, "Complete"
        return None, stage
    m = _SAMPLE_RE.search(s)
    if m:
        cur = int(m.group(1))
        tot = max(1, int(m.group(2) or total_samples))
        frac = 0.28 + 0.64 * min(1.0, cur / float(tot))
        return frac, f"Path tracing · Sample {cur}/{tot}"
    if "Denoising" in s:
        return 0.94, "Intel OpenImageDenoise…"
    if "Saved:" in s:
        return 0.99, "Saving PNG…"
    return None, None


def extract_practical_lights(furniture: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Extract warm practical lamp light positions `(x, y, z)` from placed furniture."""
    lights: List[Dict[str, Any]] = []
    for item in furniture:
        if not isinstance(item, dict):
            continue
        cat = str(item.get("category") or "").lower()
        sym = str(item.get("svg_symbol") or "").lower()
        if not (cat in _LAMP_CATEGORIES or sym in _LAMP_CATEGORIES or "lamp" in cat):
            continue
        pos = item.get("world_position_m") or [0.0, 0.0, 0.0]
        dims = item.get("dimensions_m") or {}
        h = float(dims.get("height") or 0.5)
        lights.append(
            {
                "pos": [round(float(pos[0]), 4), round(float(pos[1]), 4), round(float(pos[2]) + 0.72 * h, 4)],
                "lumens": 480.0 if "floor" in cat else 340.0,
            }
        )
        if len(lights) >= 8:
            break
    return lights


@dataclass
class RenderJob:
    job_id: str
    plan_id: str
    tier: str
    width: int
    height: int
    samples: int
    output_path: Path
    status: str = "queued"  # queued | exporting | rendering | completed | cancelled | error
    progress: float = 0.0
    stage: str = "Queued"
    error: Optional[str] = None
    started_at: float = field(default_factory=time.time)
    finished_at: Optional[float] = None
    _proc: Optional[subprocess.Popen] = field(default=None, repr=False)

    def to_dict(self) -> Dict[str, Any]:
        elapsed = (self.finished_at or time.time()) - self.started_at
        return {
            "job_id": self.job_id,
            "plan_id": self.plan_id,
            "tier": self.tier,
            "width": self.width,
            "height": self.height,
            "samples": self.samples,
            "status": self.status,
            "progress": round(float(self.progress), 3),
            "stage": self.stage,
            "error": self.error,
            "elapsed_s": round(max(0.0, elapsed), 1),
            "saved_path": str(self.output_path) if self.status == "completed" else None,
            "filename": self.output_path.name,
            "image_url": f"/api/render/image/{self.job_id}" if self.status == "completed" else None,
        }


class OfflineRenderManager:
    """Manages cached `.glb` scene exports, Blender Cycles jobs, cancellation, and saved PNGs."""

    def __init__(
        self,
        *,
        cache_dir: Path = DEFAULT_RENDER_CACHE_DIR,
        blender_dir: Path = DEFAULT_BLENDER_DIR,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        self.blender_dir = Path(blender_dir)
        self._lock = threading.Lock()
        self._jobs: Dict[str, RenderJob] = {}
        self._cached_version: Optional[Tuple[Optional[Path], Optional[str]]] = None
        atexit.register(self.shutdown)

    def shutdown(self) -> None:
        """Terminate any active Blender subprocesses so no orphaned renders survive server exit."""
        with self._lock:
            jobs = list(self._jobs.values())
        for job in jobs:
            proc = job._proc
            if proc is not None and proc.poll() is None:
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
                except Exception:
                    try:
                        proc.terminate()
                    except Exception:
                        pass

    def _prune_scene_cache(self, max_files: int = MAX_CACHED_SCENES) -> None:
        """Keep only the `max_files` most recently modified `scene_*.glb` files in `cache_dir`."""
        if not self.cache_dir.is_dir():
            return
        files = sorted(
            (p for p in self.cache_dir.glob("scene_*.glb") if p.is_file()),
            key=lambda p: p.stat().st_mtime_ns,
            reverse=True,
        )
        for stale in files[max(1, int(max_files)) :]:
            try:
                stale.unlink(missing_ok=True)
            except OSError:
                pass

    def get_capabilities(self) -> Dict[str, Any]:
        bbin = find_blender_executable(self.blender_dir)
        if self._cached_version is None or self._cached_version[0] != bbin:
            self._cached_version = (bbin, get_blender_version(bbin))
        bver = self._cached_version[1]
        has_blender = bbin is not None
        return {
            "blender_available": has_blender,
            "blender_path": str(bbin) if bbin else None,
            "blender_version": bver,
            "tiers": [
                {
                    **TIER_PRESETS["light"],
                    "available": True,
                },
                {
                    **TIER_PRESETS["medium"],
                    "available": has_blender,
                },
                {
                    **TIER_PRESETS["heavy"],
                    "available": has_blender,
                },
            ],
        }

    def _compute_scene_cache_key(
        self,
        scene_dict: Dict[str, Any],
        furniture: Sequence[Dict[str, Any]],
        surface_finishes: Dict[str, Any],
        furniture_tex_size: int,
    ) -> str:
        payload = json.dumps(
            {
                "v": 1,
                "scene": scene_dict,
                "furniture": list(furniture),
                "finishes": surface_finishes,
                "tex": int(furniture_tex_size),
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()[:20]

    def _get_or_build_cached_glb(
        self,
        *,
        scene_dict: Dict[str, Any],
        furniture: Sequence[Dict[str, Any]],
        surface_finishes: Dict[str, Any],
        room_wall_geometries: Dict[str, Any],
        base_dir: Path,
        ambientcg_dir: Path,
        glb_cache_dir: Optional[Path],
        furniture_tex_size: int,
    ) -> Path:
        key = self._compute_scene_cache_key(scene_dict, furniture, surface_finishes, furniture_tex_size)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        cached_glb = self.cache_dir / f"scene_{key}.glb"
        if cached_glb.is_file() and cached_glb.stat().st_size > 256:
            return cached_glb

        from glb_export.builder import GlbExportConfig, build_glb_bytes_from_session_state

        cfg = GlbExportConfig(
            include_roof=True,
            include_furniture=True,
            door_angle_deg=35.0,
            furniture_tex_size=int(furniture_tex_size),
            ambientcg_dir=ambientcg_dir,
            glb_cache_dir=glb_cache_dir,
        )
        glb_bytes = build_glb_bytes_from_session_state(
            scene_dict=scene_dict,
            furniture=furniture,
            surface_finishes=surface_finishes,
            room_wall_geometries=room_wall_geometries,
            config=cfg,
            base_dir=base_dir,
        )
        fd, tmp_name = tempfile.mkstemp(prefix=f".scene_{key}.", suffix=".tmp", dir=str(self.cache_dir))
        try:
            with os.fdopen(fd, "wb") as fh:
                fh.write(glb_bytes)
            os.replace(tmp_name, cached_glb)
        except Exception:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise
        self._prune_scene_cache()
        return cached_glb

    def save_light_snapshot(
        self,
        *,
        plan_id: str,
        renders_dir: Path,
        png_base64: str,
        width: int,
        height: int,
    ) -> Dict[str, Any]:
        """Save an in-browser Light-tier supersampled PNG into `<plan_dir>/renders/` and register a completed job."""
        b64 = str(png_base64 or "")
        if "," in b64:
            b64 = b64.split(",", 1)[1]
        try:
            raw_png = base64.b64decode(b64, validate=True)
        except (binascii.Error, ValueError) as exc:
            raise ValueError(f"Invalid base64 PNG payload: {exc}") from exc
        if not raw_png.startswith(b"\x89PNG\r\n\x1a\n"):
            raise ValueError("Invalid PNG image payload.")

        w = max(320, min(3840, int(width)))
        h = max(240, min(2160, int(height)))

        renders_dir.mkdir(parents=True, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        safe_pid = re.sub(r"[^A-Za-z0-9_-]+", "_", plan_id).strip("_") or "floorplan"
        out_path = renders_dir / f"{safe_pid}_{ts}_light.png"
        out_path.write_bytes(raw_png)

        job_id = uuid.uuid4().hex[:12]
        now = time.time()
        job = RenderJob(
            job_id=job_id,
            plan_id=plan_id,
            tier="light",
            width=w,
            height=h,
            samples=1,
            output_path=out_path,
            status="completed",
            progress=1.0,
            stage="Complete",
            started_at=now,
            finished_at=now,
        )
        with self._lock:
            self._jobs[job_id] = job
        return job.to_dict()

    def start_cycles_render(
        self,
        *,
        plan_id: str,
        renders_dir: Path,
        tier: str,
        camera: Dict[str, Any],
        lighting_preset: str,
        sun_elevation_deg: Optional[float] = None,
        sun_azimuth_deg: Optional[float] = None,
        ceiling_lights_mode: str = "auto",
        lamps_mode: str = "auto",
        width: Optional[int] = None,
        height: Optional[int] = None,
        exposure_ev: float = 0.0,
        scene_dict: Dict[str, Any],
        furniture: Sequence[Dict[str, Any]],
        surface_finishes: Dict[str, Any],
        room_wall_geometries: Dict[str, Any],
        base_dir: Path,
        ambientcg_dir: Path,
        glb_cache_dir: Optional[Path],
        furniture_tex_size: int = 512,
    ) -> Dict[str, Any]:
        tier_key = str(tier or "medium").strip().lower()
        if tier_key not in ("medium", "heavy"):
            raise ValueError(f"Unsupported Cycles render tier: {tier_key!r}; expected 'medium' or 'heavy'.")
        valid_camera = _validate_camera_payload(camera)
        blender_bin = find_blender_executable(self.blender_dir)
        if blender_bin is None:
            raise RuntimeError(
                "Blender 4.2 LTS is not installed. Expected executable at tools/blender/blender or on PATH."
            )

        with self._lock:
            for existing in self._jobs.values():
                if existing.tier in ("medium", "heavy") and existing.status in ("queued", "exporting", "rendering"):
                    raise RenderConflictError(
                        f"Another Cycles render ({existing.job_id}) is already in progress; cancel or wait for it to finish."
                    )

        preset = TIER_PRESETS[tier_key]
        w = max(320, min(3840, int(width or preset["default_width"])))
        h = max(240, min(2160, int(height or preset["default_height"])))
        samples = int(preset["samples"])
        max_bounces = int(preset["max_bounces"])

        renders_dir.mkdir(parents=True, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        safe_pid = re.sub(r"[^A-Za-z0-9_-]+", "_", plan_id).strip("_") or "floorplan"
        out_path = renders_dir / f"{safe_pid}_{ts}_{tier_key}.png"

        job_id = uuid.uuid4().hex[:12]
        job = RenderJob(
            job_id=job_id,
            plan_id=plan_id,
            tier=tier_key,
            width=w,
            height=h,
            samples=samples,
            output_path=out_path,
            status="exporting",
            progress=0.04,
            stage="Preparing cached 3D scene…",
        )
        with self._lock:
            self._jobs[job_id] = job

        def _worker() -> None:
            cfg_tmp: Optional[Path] = None
            try:
                glb_path = self._get_or_build_cached_glb(
                    scene_dict=scene_dict,
                    furniture=furniture,
                    surface_finishes=surface_finishes,
                    room_wall_geometries=room_wall_geometries,
                    base_dir=base_dir,
                    ambientcg_dir=ambientcg_dir,
                    glb_cache_dir=glb_cache_dir,
                    furniture_tex_size=furniture_tex_size,
                )
                with self._lock:
                    if job.status == "cancelled":
                        return
                    job.status = "rendering"
                    job.progress = 0.10
                    job.stage = "Launching Blender Cycles…"

                job_cfg = {
                    "glb_path": str(glb_path),
                    "output_path": str(out_path),
                    "tier": tier_key,
                    "width": w,
                    "height": h,
                    "samples": samples,
                    "max_bounces": max_bounces,
                    "exposure_ev": float(exposure_ev),
                    "camera": valid_camera,
                    "lighting_preset": str(lighting_preset or "golden"),
                    "sun_elevation_deg": sun_elevation_deg,
                    "sun_azimuth_deg": sun_azimuth_deg,
                    "ceiling_lights_mode": str(ceiling_lights_mode or "auto"),
                    "lamps_mode": str(lamps_mode or "auto"),
                    "ceiling_lights": list(scene_dict.get("ceiling_lights") or ()),
                    "practical_lights": extract_practical_lights(furniture),
                }
                fd, tmp_cfg_name = tempfile.mkstemp(prefix=f"render_{job_id}_", suffix=".json")
                cfg_tmp = Path(tmp_cfg_name)
                with os.fdopen(fd, "w", encoding="utf-8") as fh:
                    json.dump(job_cfg, fh)

                cmd = [
                    str(blender_bin),
                    "--background",
                    "--factory-startup",
                    "--python-exit-code",
                    "1",
                    "--python",
                    str(BLENDER_SCRIPT_PATH),
                    "--",
                    str(cfg_tmp),
                ]
                proc_env = os.environ.copy()
                proc_env["PYTHONUNBUFFERED"] = "1"
                proc = subprocess.Popen(
                    cmd,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    bufsize=1,
                    env=proc_env,
                    start_new_session=True,
                )
                with self._lock:
                    if job.status == "cancelled":
                        try:
                            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                        except Exception:
                            pass
                        return
                    job._proc = proc

                tail_lines: List[str] = []
                assert proc.stdout is not None
                for raw_line in proc.stdout:
                    line = raw_line.rstrip()
                    if line:
                        tail_lines.append(line)
                        if len(tail_lines) > 20:
                            tail_lines.pop(0)
                    prog, stage = parse_cycles_progress_line(line, samples)
                    if prog is not None or stage is not None:
                        with self._lock:
                            if job.status == "cancelled":
                                break
                            if prog is not None and prog > job.progress:
                                job.progress = prog
                            if stage is not None:
                                job.stage = stage

                rc = proc.wait()
                with self._lock:
                    job._proc = None
                    if job.status == "cancelled":
                        job.finished_at = time.time()
                        return
                    if rc == 0 and out_path.is_file():
                        job.status = "completed"
                        job.progress = 1.0
                        job.stage = "Complete"
                        job.finished_at = time.time()
                    else:
                        job.status = "error"
                        err_tail = " | ".join(tail_lines[-4:]) if tail_lines else f"exit code {rc}"
                        job.error = f"Blender render failed: {err_tail}"
                        job.stage = "Failed"
                        job.finished_at = time.time()
            except Exception as exc:
                with self._lock:
                    if job.status != "cancelled":
                        job.status = "error"
                        job.error = str(exc)
                        job.stage = "Failed"
                    job.finished_at = time.time()
            finally:
                if cfg_tmp is not None:
                    try:
                        cfg_tmp.unlink(missing_ok=True)
                    except OSError:
                        pass

        threading.Thread(target=_worker, daemon=True, name=f"cycles-render-{job_id}").start()
        return job.to_dict()

    def get_job_status(self, job_id: str) -> Dict[str, Any]:
        with self._lock:
            job = self._jobs.get(str(job_id))
            if job is None:
                raise FileNotFoundError(f"Unknown render job: {job_id!r}")
            return job.to_dict()

    def cancel_job(self, job_id: str) -> Dict[str, Any]:
        with self._lock:
            job = self._jobs.get(str(job_id))
            if job is None:
                raise FileNotFoundError(f"Unknown render job: {job_id!r}")
            if job.status in ("queued", "exporting", "rendering"):
                job.status = "cancelled"
                job.stage = "Cancelled"
                job.finished_at = time.time()
                proc = job._proc
                if proc is not None:
                    try:
                        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
                    except Exception:
                        try:
                            proc.terminate()
                        except Exception:
                            pass
            return job.to_dict()

    def get_job_image(self, job_id: str) -> Tuple[bytes, str]:
        with self._lock:
            job = self._jobs.get(str(job_id))
            if job is None:
                raise FileNotFoundError(f"Unknown render job: {job_id!r}")
            if job.status != "completed" or not job.output_path.is_file():
                raise FileNotFoundError(f"Rendered image not ready for job {job_id!r}")
            path = job.output_path
        return path.read_bytes(), path.name
