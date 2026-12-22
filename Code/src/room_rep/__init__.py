"""Standalone per-room metric floorplan representation, validation, and furnished SVG reassembly."""

from room_rep.assembler import AssemblyConfig, AssemblyResult, assemble_furnished_plan
from room_rep.catalogue import (
    CatalogueItem,
    FurnitureCatalogue,
    load_catalogue,
    load_catalogue_from_db,
)
from room_rep.extractor import (
    DEFAULT_OUTPUT_ROOT,
    ExtractionConfig,
    ExtractionResult,
    extract_directory_rooms,
    extract_floorplan_rooms,
)
from room_rep.finishes import (
    VALID_PROCEDURAL_FINISH_TYPES,
    VALID_SHEENS,
    build_hydrated_room_finishes,
    load_surface_materials_lookup,
    validate_finish_spec,
    validate_finishes_schema,
)
from room_rep.geometry import ExtractedPlanGeometry, GeometryConfig, synthesize_floorplan_geometry
from room_rep.loader import FloorplanInput, is_floorplan_json_payload, load_floorplan
from room_rep.readme import render_plan_readme
from room_rep.resolver import ResolutionIssue, ResolvedPlacement, resolve_room_placements
from room_rep.svg_renderer import render_furnished_floorplan_svg, render_room_reference_svg
from room_rep.validator import (
    RoomValidationResult,
    validate_furniture_schema,
    validate_room_placements,
)

__all__ = [
    "AssemblyConfig",
    "AssemblyResult",
    "CatalogueItem",
    "DEFAULT_OUTPUT_ROOT",
    "ExtractedPlanGeometry",
    "ExtractionConfig",
    "ExtractionResult",
    "FloorplanInput",
    "FurnitureCatalogue",
    "GeometryConfig",
    "ResolutionIssue",
    "ResolvedPlacement",
    "RoomValidationResult",
    "VALID_PROCEDURAL_FINISH_TYPES",
    "VALID_SHEENS",
    "assemble_furnished_plan",
    "build_hydrated_room_finishes",
    "extract_directory_rooms",
    "extract_floorplan_rooms",
    "is_floorplan_json_payload",
    "load_catalogue",
    "load_catalogue_from_db",
    "load_floorplan",
    "load_surface_materials_lookup",
    "render_furnished_floorplan_svg",
    "render_plan_readme",
    "render_room_reference_svg",
    "resolve_room_placements",
    "synthesize_floorplan_geometry",
    "validate_finish_spec",
    "validate_finishes_schema",
    "validate_furniture_schema",
    "validate_room_placements",
]
