"""Standalone CAD DXF conversion module for generated vector floorplans.

Completely decoupled from `condiffplan` training and inference (zero PyTorch dependency).
"""

from cad_export.loader import CadEdge, CadFloorplan, CadPolygon, load_floorplan_json
from cad_export.writer import (
    DxfExportConfig,
    build_dxf_document,
    convert_directory_to_dxf,
    convert_json_to_dxf,
    render_dxf_preview_png,
)

__all__ = [
    "CadEdge",
    "CadFloorplan",
    "CadPolygon",
    "DxfExportConfig",
    "build_dxf_document",
    "convert_directory_to_dxf",
    "convert_json_to_dxf",
    "load_floorplan_json",
    "render_dxf_preview_png",
]
