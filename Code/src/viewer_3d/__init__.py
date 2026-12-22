"""Standalone 3D floorplan viewer and wall/door/window position editor (`viewer_3d`).

Completely decoupled from `condiffplan`, PyTorch, `cad_export`, and `ifc_export`.
Operates directly on ConDiffPlan `VectorFloorplan` JSON files as the single source of truth.
"""

from viewer_3d.cli import run_viewer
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
    discover_furnished_plan_path,
    furnished_plan_to_raw_floorplan,
    is_furnished_plan_payload,
    optimize_glb_textures,
)
from viewer_3d.geometry import synthesize_viewer_scene
from viewer_3d.model import (
    CornerSpec,
    EditRejectedError,
    OpenSeamSpec,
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
    "CornerSpec",
    "EditRejectedError",
    "EditorSession",
    "OpenSeamSpec",
    "OpeningSpec",
    "PathSecurityError",
    "RailingSpec",
    "RoomFloorSpec",
    "ViewerConfig",
    "ViewerHTTPServer",
    "ViewerScene",
    "WallSpec",
    "add_opening",
    "create_server",
    "delete_opening",
    "discover_furnished_plan_path",
    "flip_opening",
    "furnished_plan_to_raw_floorplan",
    "is_floorplan_json_payload",
    "is_furnished_plan_payload",
    "list_floorplan_files",
    "load_raw_plan",
    "move_corner",
    "move_opening",
    "move_wall",
    "optimize_glb_textures",
    "resize_balcony",
    "resize_opening",
    "run_viewer",
    "save_raw_plan",
    "synthesize_scene_with_bounds",
    "synthesize_viewer_scene",
    "toggle_wall_open_plan",
    "update_room_type",
]
