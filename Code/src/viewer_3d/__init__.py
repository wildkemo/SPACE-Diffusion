"""Standalone 3D floorplan viewer and wall/door/window position editor (`viewer_3d`).

Completely decoupled from `condiffplan`, PyTorch, `cad_export`, and `ifc_export`.
Operates directly on ConDiffPlan `VectorFloorplan` JSON files as the single source of truth.
"""

from viewer_3d.cli import run_viewer
from viewer_3d.editor import move_opening, move_wall, synthesize_scene_with_bounds
from viewer_3d.geometry import synthesize_viewer_scene
from viewer_3d.model import (
    EditRejectedError,
    OpeningSpec,
    RailingSpec,
    RoomFloorSpec,
    ViewerConfig,
    ViewerScene,
    WallSpec,
    is_floorplan_json_payload,
    list_floorplan_files,
    load_raw_plan,
    save_raw_plan,
)
from viewer_3d.server import EditorSession, PathSecurityError, ViewerHTTPServer, create_server

__all__ = [
    "EditRejectedError",
    "EditorSession",
    "OpeningSpec",
    "PathSecurityError",
    "RailingSpec",
    "RoomFloorSpec",
    "ViewerConfig",
    "ViewerHTTPServer",
    "ViewerScene",
    "WallSpec",
    "create_server",
    "is_floorplan_json_payload",
    "list_floorplan_files",
    "load_raw_plan",
    "move_opening",
    "move_wall",
    "run_viewer",
    "save_raw_plan",
    "synthesize_scene_with_bounds",
    "synthesize_viewer_scene",
]
