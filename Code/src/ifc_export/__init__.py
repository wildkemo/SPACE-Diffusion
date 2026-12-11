"""Standalone 3D BIM IFC4 conversion module for generated vector floorplans.

Powered by IfcOpenShell and completely decoupled from `condiffplan` (PyTorch) and `cad_export` (ezdxf).
"""

from ifc_export.builder import (
    IfcExportConfig,
    build_ifc_model,
    convert_directory_to_ifc,
    convert_json_to_ifc,
)
from ifc_export.loader import BimEdge, BimFloorplan, BimPolygon, load_floorplan_json

__all__ = [
    "BimEdge",
    "BimFloorplan",
    "BimPolygon",
    "IfcExportConfig",
    "build_ifc_model",
    "convert_directory_to_ifc",
    "convert_json_to_ifc",
    "load_floorplan_json",
]
