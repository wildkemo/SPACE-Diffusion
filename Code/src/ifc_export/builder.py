"""Native IFC4 BIM model builder (LOD 300 + full BIM semantics) using IfcOpenShell.

Builds a standards-compliant IFC4 Reference View / Design Transfer model:
  - IfcOwnerHistory + clean IFC4 header metadata
  - IfcProject -> IfcSite -> IfcBuilding -> IfcBuildingStorey
  - Element Type Library (IfcWallType, IfcSlabType, IfcCoveringType, IfcDoorType,
    IfcWindowType, IfcRailingType, IfcStairType) linked via IfcRelDefinesByType
  - Multi-layer IfcMaterialLayerSet + IfcMaterialLayerSetUsage on walls & slabs
  - Multi-constituent IfcMaterialConstituentSet on doors (Frame/Panel/Hardware) & windows (Frame/Glazing/Sill)
  - Zero-overlap per-segment IfcWall + IfcRelConnectsPathElements corner/T-junction topology
  - Native IfcOpeningElement voids (IfcRelVoidsElement) & hosted LOD 300 IfcDoor / IfcWindow (IfcRelFillsElement)
    with casings, thresholds, lever handles, protruding window sills, double-panel mullions, and 2D Plan arcs
  - Per-room floor finish coverings (IfcCovering: oak parquet, ceramic tile, stone pavers)
  - Balcony guardrails & stair handrails (IfcRailing) + 3D stepped IfcStair/IfcStairFlight
  - IfcSpace room volumes, IfcZone functional zones, 1st-level IfcRelSpaceBoundary, and full Pset/Qto sets
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import ifcopenshell
import ifcopenshell.api.aggregate as api_aggregate
import ifcopenshell.api.context as api_context
import ifcopenshell.api.feature as api_feature
import ifcopenshell.api.owner as api_owner
import ifcopenshell.api.pset as api_pset
import ifcopenshell.api.root as api_root
import ifcopenshell.api.spatial as api_spatial
import ifcopenshell.api.type as api_type
import ifcopenshell.api.unit as api_unit
from ifcopenshell.api.geometry.assign_representation import assign_representation
from ifcopenshell.api.geometry.edit_object_placement import edit_object_placement
import numpy as np
from ifcopenshell.util.shape_builder import ShapeBuilder
from shapely.geometry import Polygon

from ifc_export.geometry import (
    UNIT_SCALE_FROM_METERS,
    HostedOpening,
    RailingRun,
    SpaceSpec,
    StairFlightSpec,
    SynthesizedBimPlan,
    synthesize_bim_plan,
)
from ifc_export.loader import BimFloorplan, is_floorplan_json_payload, load_floorplan_json
from ifc_export.materials import MaterialLibrary


@dataclass
class IfcExportConfig:
    """Configuration for 3D BIM IFC4 export."""

    units: str = "m"  # "m" | "cm" | "mm" | "ft"
    wall_height_m: float = 2.80
    slab_thickness_m: float = 0.20
    ext_wall_m: Optional[float] = None
    int_wall_m: Optional[float] = None
    door_height_m: float = 2.10
    window_sill_m: float = 0.90
    window_height_m: float = 1.20
    railing_height_m: float = 1.05
    scale_factor: float = 1.0
    storey_name: str = "Ground Floor"
    elevation_m: float = 0.0
    include_ceiling: bool = False
    include_spaces: bool = True
    include_railings: bool = True
    include_stairs: bool = True
    include_floor_finishes: bool = True
    include_space_boundaries: bool = True


def _frame_matrix(
    origin_xyz: Tuple[float, float, float],
    x_dir: np.ndarray,
    y_dir: Optional[np.ndarray] = None,
    z_dir: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Create a right-handed 4x4 homogeneous placement matrix in SI meters."""
    ux = np.asarray(x_dir, dtype=np.float64)
    if ux.shape == (2,):
        ux = np.array([ux[0], ux[1], 0.0], dtype=np.float64)
    ux = ux / max(float(np.linalg.norm(ux)), 1e-9)

    if z_dir is None:
        uz = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    else:
        uz = np.asarray(z_dir, dtype=np.float64)
        uz = uz / max(float(np.linalg.norm(uz)), 1e-9)

    if y_dir is None:
        uy = np.cross(uz, ux)
    else:
        uy = np.asarray(y_dir, dtype=np.float64)
        if uy.shape == (2,):
            uy = np.array([uy[0], uy[1], 0.0], dtype=np.float64)
    uy = uy / max(float(np.linalg.norm(uy)), 1e-9)
    uz = np.cross(ux, uy)
    uz = uz / max(float(np.linalg.norm(uz)), 1e-9)

    mat = np.eye(4, dtype=np.float64)
    mat[:3, 0] = ux
    mat[:3, 1] = uy
    mat[:3, 2] = uz
    mat[:3, 3] = np.asarray(origin_xyz, dtype=np.float64)
    return mat


def _assign_project_units(model: ifcopenshell.file, units: str) -> float:
    if units == "m":
        api_unit.assign_unit(model, length={"is_metric": True, "raw": "METERS"})
    elif units == "mm":
        api_unit.assign_unit(model, length={"is_metric": True, "raw": "MILLIMETERS"})
    elif units == "cm":
        api_unit.assign_unit(model, length={"is_metric": True, "raw": "CENTIMETERS"})
    elif units == "ft":
        api_unit.assign_unit(model, length={"is_metric": False, "raw": "FEET"})
    else:
        raise ValueError(f"Unsupported IFC units {units!r}; expected m, cm, mm, or ft.")
    return UNIT_SCALE_FROM_METERS[units]


def _setup_owner_history_and_header(
    model: ifcopenshell.file,
    plan_id: str,
) -> ifcopenshell.entity_instance:
    """Create standard IFC4 OwnerHistory (Person/Org/Application) and populate file header."""
    model.header.file_description.description = ("ViewDefinition [IFC4ReferenceView_V1.2]",)
    model.header.file_name.name = f"{plan_id}.ifc"
    model.header.file_name.author = ("ConDiffPlan Architectural Generator",)
    model.header.file_name.organization = ("ConDiffPlan BIM Pipeline",)
    model.header.file_name.originating_system = f"ConDiffPlan ifc_export (IfcOpenShell {ifcopenshell.version})"

    org = api_owner.add_organisation(model, identification="CONDIFF", name="ConDiffPlan BIM Pipeline")
    person = api_owner.add_person(model, identification="ARCH", family_name="Generator", given_name="ConDiffPlan")
    pao = api_owner.add_person_and_organisation(model, person=person, organisation=org)
    app = api_owner.add_application(
        model,
        application_developer=org,
        version="1.0",
        application_full_name="ConDiffPlan IFC4 Exporter",
        application_identifier="CONDIFF-IFC",
    )
    return model.create_entity(
        "IfcOwnerHistory",
        OwningUser=pao,
        OwningApplication=app,
        ChangeAction="NOCHANGE",
        CreationDate=int(time.time()),
    )


def _assign_type_and_layer_usage(
    model: ifcopenshell.file,
    mats: MaterialLibrary,
    occurrence: ifcopenshell.entity_instance,
    type_obj: ifcopenshell.entity_instance,
    layer_set_key: str,
    direction: str,
    offset_from_ref_line: float,
) -> None:
    """Bind an occurrence to its ElementType and ensure exact `IfcMaterialLayerSetUsage` parameters."""
    api_type.assign_type(
        model,
        related_objects=[occurrence],
        relating_type=type_obj,
        should_map_representations=False,
    )
    # Check if assign_type auto-created a RelAssociatesMaterial with IfcMaterialLayerSetUsage
    usage_entity = None
    for rel in getattr(occurrence, "HasAssociations", ()) or ():
        if rel.is_a("IfcRelAssociatesMaterial") and rel.RelatingMaterial.is_a("IfcMaterialLayerSetUsage"):
            usage_entity = rel.RelatingMaterial
            break
    if usage_entity is not None:
        import ifcopenshell.api.material as api_material

        api_material.edit_layer_usage(
            model,
            usage=usage_entity,
            attributes={
                "LayerSetDirection": direction,
                "DirectionSense": "POSITIVE",
                "OffsetFromReferenceLine": float(offset_from_ref_line),
            },
        )
    else:
        mats.assign_layer_set_usage(
            occurrence=occurrence,
            layer_set_key=layer_set_key,
            direction=direction,
            offset_from_ref_line=offset_from_ref_line,
        )


def _box_solid(
    sb: ShapeBuilder,
    x0: float,
    x1: float,
    y0: float,
    y1: float,
    z0: float,
    z1: float,
) -> ifcopenshell.entity_instance:
    w = max(x1 - x0, 1e-4)
    d = max(y1 - y0, 1e-4)
    h = max(z1 - z0, 1e-4)
    rect = sb.rectangle(size=(w, d), position=(x0, y0))
    return sb.extrude(sb.profile(rect), magnitude=h, position=(0.0, 0.0, z0))


def _poly_solid(
    sb: ShapeBuilder,
    poly_m: Polygon,
    z0_m: float,
    height_m: float,
    u: float,
) -> Optional[ifcopenshell.entity_instance]:
    if poly_m.is_empty or poly_m.area <= 1e-6 or height_m <= 1e-4:
        return None
    ext_pts = [(float(x) * u, float(y) * u) for x, y in poly_m.exterior.coords[:-1]]
    if len(ext_pts) < 3:
        return None
    outer_curve = sb.polyline(ext_pts, closed=True)
    inner_curves = []
    for hole in poly_m.interiors:
        h_pts = [(float(x) * u, float(y) * u) for x, y in hole.coords[:-1]]
        if len(h_pts) >= 3:
            inner_curves.append(sb.polyline(h_pts, closed=True))
    prof = sb.profile(outer_curve, inner_curves=inner_curves if inner_curves else None)
    return sb.extrude(prof, magnitude=height_m * u, position=(0.0, 0.0, z0_m * u))


def _build_door_plan_representation(
    model: ifcopenshell.file,
    plan_ctx: ifcopenshell.entity_instance,
    width_u: float,
    swing_sign: float,
) -> ifcopenshell.entity_instance:
    w = width_u
    s = 1.0 if swing_sign >= 0.0 else -1.0
    pt_hinge = model.create_entity("IfcCartesianPoint", Coordinates=(0.0, 0.0))
    pt_tip = model.create_entity("IfcCartesianPoint", Coordinates=(0.0, s * w))
    leaf_line = model.create_entity("IfcPolyline", Points=[pt_hinge, pt_tip])

    c45 = math.sqrt(0.5) * w
    pt_list = model.create_entity(
        "IfcCartesianPointList2D",
        CoordList=[(w, 0.0), (c45, s * c45), (0.0, s * w)],
    )
    arc_curve = model.create_entity(
        "IfcIndexedPolyCurve",
        Points=pt_list,
        Segments=[model.create_entity("IfcArcIndex", (1, 2, 3))],
    )
    return model.create_entity(
        "IfcShapeRepresentation",
        ContextOfItems=plan_ctx,
        RepresentationIdentifier="Annotation",
        RepresentationType="Curve2D",
        Items=[leaf_line, arc_curve],
    )


def _build_window_plan_representation(
    model: ifcopenshell.file,
    plan_ctx: ifcopenshell.entity_instance,
    width_u: float,
    depth_u: float,
) -> ifcopenshell.entity_instance:
    hd = 0.5 * depth_u
    pts = [
        model.create_entity("IfcCartesianPoint", Coordinates=(0.0, -hd)),
        model.create_entity("IfcCartesianPoint", Coordinates=(width_u, -hd)),
        model.create_entity("IfcCartesianPoint", Coordinates=(width_u, hd)),
        model.create_entity("IfcCartesianPoint", Coordinates=(0.0, hd)),
        model.create_entity("IfcCartesianPoint", Coordinates=(0.0, -hd)),
    ]
    sill = model.create_entity("IfcPolyline", Points=pts)
    g0 = model.create_entity("IfcCartesianPoint", Coordinates=(0.0, 0.0))
    g1 = model.create_entity("IfcCartesianPoint", Coordinates=(width_u, 0.0))
    glaze = model.create_entity("IfcPolyline", Points=[g0, g1])
    return model.create_entity(
        "IfcShapeRepresentation",
        ContextOfItems=plan_ctx,
        RepresentationIdentifier="Annotation",
        RepresentationType="Curve2D",
        Items=[sill, glaze],
    )


def _create_door_entity(
    model: ifcopenshell.file,
    sb: ShapeBuilder,
    mats: MaterialLibrary,
    door_types: Dict[str, ifcopenshell.entity_instance],
    body_ctx: ifcopenshell.entity_instance,
    plan_ctx: ifcopenshell.entity_instance,
    storey: ifcopenshell.entity_instance,
    op: HostedOpening,
    host_opening: Optional[ifcopenshell.entity_instance],
    world_matrix: np.ndarray,
    u: float,
) -> ifcopenshell.entity_instance:
    """Build a LOD 300 `IfcDoor` with frame, architrave casings, recessed leaf, lever handles, threshold & 2D swing."""
    door = api_root.create_entity(
        model, ifc_class="IfcDoor", predefined_type="DOOR", name=op.id
    )
    door.OverallHeight = float(op.height * u)
    door.OverallWidth = float(op.width * u)
    door.OperationType = "SINGLE_SWING_LEFT" if op.swing_sign >= 0.0 else "SINGLE_SWING_RIGHT"

    api_spatial.assign_container(model, products=[door], relating_structure=storey)
    dtype = door_types["door_front" if op.type == "front_door" else "door_int"]
    api_type.assign_type(model, related_objects=[door], relating_type=dtype, should_map_representations=False)

    if host_opening is not None:
        api_feature.add_filling(model, opening=host_opening, element=door)
    edit_object_placement(model, product=door, matrix=world_matrix, is_si=True)

    w = op.width * u
    h = op.height * u
    d = op.wall_thickness * u
    fw = min(0.05 * u, 0.12 * w)
    leaf_t = min(0.045 * u, 0.45 * d)
    casing_w = 0.055 * u
    casing_proj = 0.018 * u

    # 1. Jambs & header frame
    left_jamb = _box_solid(sb, 0.0, fw, -0.5 * d, 0.5 * d, 0.0, h)
    right_jamb = _box_solid(sb, w - fw, w, -0.5 * d, 0.5 * d, 0.0, h)
    top_head = _box_solid(sb, fw, w - fw, -0.5 * d, 0.5 * d, h - fw, h)
    frame_items = [left_jamb, right_jamb, top_head]

    # 2. Casing / architrave trim proud of both wall faces
    for y_lo, y_hi in ((-0.5 * d - casing_proj, -0.5 * d), (0.5 * d, 0.5 * d + casing_proj)):
        frame_items.append(_box_solid(sb, -casing_w, fw, y_lo, y_hi, 0.0, h + casing_w))
        frame_items.append(_box_solid(sb, w - fw, w + casing_w, y_lo, y_hi, 0.0, h + casing_w))
        frame_items.append(_box_solid(sb, fw, w - fw, y_lo, y_hi, h - fw, h + casing_w))

    for it in frame_items:
        mats.style_item(it, "door_casing")

    # 3. Recessed door leaf panel
    panel_key = "door_front" if op.type == "front_door" else "door_int"
    panel = _box_solid(sb, fw, w - fw, -0.5 * leaf_t, 0.5 * leaf_t, 0.01 * u, h - fw)
    mats.style_item(panel, panel_key)

    # 4. Brushed stainless steel lever handles on both sides at Z = 1.00 m near latch edge
    hz = min(1.00 * u, 0.55 * h)
    hx = max(w - fw - 0.07 * u, 0.60 * w)
    rose_r = 0.025 * u
    stem_len = 0.045 * u
    lever_len = 0.115 * u
    lever_r = 0.012 * u
    hardware_items = []
    for sign in (-1.0, 1.0):
        y_face = sign * 0.5 * leaf_t
        y_out = y_face + sign * stem_len
        # Rose + stem
        hardware_items.append(
            _box_solid(
                sb,
                hx - rose_r,
                hx + rose_r,
                min(y_face, y_face + sign * 0.01 * u),
                max(y_face, y_face + sign * 0.01 * u),
                hz - rose_r,
                hz + rose_r,
            )
        )
        hardware_items.append(
            _box_solid(
                sb,
                hx - lever_r,
                hx + lever_r,
                min(y_face, y_out),
                max(y_face, y_out),
                hz - lever_r,
                hz + lever_r,
            )
        )
        # Horizontal lever grip pointing toward hinge
        hardware_items.append(
            _box_solid(
                sb,
                max(hx - lever_len, fw + 0.02 * u),
                hx + lever_r,
                min(y_out, y_out + sign * 0.018 * u),
                max(y_out, y_out + sign * 0.018 * u),
                hz - lever_r,
                hz + lever_r,
            )
        )

    # Threshold plate on front door
    if op.type == "front_door":
        thresh = _box_solid(sb, 0.0, w, -0.5 * d - 0.02 * u, 0.5 * d + 0.02 * u, 0.0, 0.02 * u)
        mats.style_item(thresh, "window_sill")
        hardware_items.append(thresh)

    for it in hardware_items:
        if it is not hardware_items[-1] or op.type != "front_door":
            mats.style_item(it, "hardware_steel")

    all_items = frame_items + [panel] + hardware_items
    rep_body = sb.get_representation(context=body_ctx, items=all_items)
    assign_representation(model, product=door, representation=rep_body)

    rep_plan = _build_door_plan_representation(model, plan_ctx, width_u=w, swing_sign=op.swing_sign)
    assign_representation(model, product=door, representation=rep_plan)

    pset = api_pset.add_pset(model, product=door, name="Pset_DoorCommon")
    api_pset.edit_pset(
        model,
        pset=pset,
        properties={
            "IsExternal": bool(op.is_external or op.type == "front_door"),
            "Reference": "FrontDoor" if op.type == "front_door" else "InteriorDoor",
        },
    )
    return door


def _create_window_entity(
    model: ifcopenshell.file,
    sb: ShapeBuilder,
    mats: MaterialLibrary,
    window_types: Dict[str, ifcopenshell.entity_instance],
    body_ctx: ifcopenshell.entity_instance,
    plan_ctx: ifcopenshell.entity_instance,
    storey: ifcopenshell.entity_instance,
    op: HostedOpening,
    host_opening: Optional[ifcopenshell.entity_instance],
    world_matrix: np.ndarray,
    u: float,
) -> ifcopenshell.entity_instance:
    """Build a LOD 300 `IfcWindow` with frame, protruding sill ledge, double-panel mullion (if wide), & glass."""
    is_double = op.width >= 1.40
    win = api_root.create_entity(
        model, ifc_class="IfcWindow", predefined_type="WINDOW", name=op.id
    )
    win.OverallHeight = float(op.height * u)
    win.OverallWidth = float(op.width * u)
    win.PartitioningType = "DOUBLE_PANEL_VERTICAL" if is_double else "SINGLE_PANEL"

    api_spatial.assign_container(model, products=[win], relating_structure=storey)
    wtype = window_types["double" if is_double else "single"]
    api_type.assign_type(model, related_objects=[win], relating_type=wtype, should_map_representations=False)

    if host_opening is not None:
        api_feature.add_filling(model, opening=host_opening, element=win)
    edit_object_placement(model, product=win, matrix=world_matrix, is_si=True)

    w = op.width * u
    h = op.height * u
    d = op.wall_thickness * u
    fw = min(0.05 * u, 0.12 * min(w, h))
    glass_t = min(0.02 * u, 0.30 * d)
    sill_proj = 0.045 * u
    sill_h = 0.04 * u

    # 1. Outer perimeter aluminum frame
    frame_items = [
        _box_solid(sb, 0.0, fw, -0.5 * d, 0.5 * d, 0.0, h),
        _box_solid(sb, w - fw, w, -0.5 * d, 0.5 * d, 0.0, h),
        _box_solid(sb, fw, w - fw, -0.5 * d, 0.5 * d, 0.0, fw),
        _box_solid(sb, fw, w - fw, -0.5 * d, 0.5 * d, h - fw, h),
    ]

    # 2. Protruding window sill ledge on both faces
    sill = _box_solid(
        sb,
        -0.03 * u,
        w + 0.03 * u,
        -0.5 * d - sill_proj,
        0.5 * d + sill_proj,
        -sill_h,
        0.005 * u,
    )
    mats.style_item(sill, "window_sill")

    # 3. Glazing pane(s) + central vertical mullion for wide windows
    glass_items = []
    if is_double:
        mw = 0.045 * u
        mid_x = 0.5 * w
        mullion = _box_solid(sb, mid_x - 0.5 * mw, mid_x + 0.5 * mw, -0.42 * d, 0.42 * d, fw, h - fw)
        frame_items.append(mullion)
        glass_items.append(_box_solid(sb, fw, mid_x - 0.5 * mw, -0.5 * glass_t, 0.5 * glass_t, fw, h - fw))
        glass_items.append(_box_solid(sb, mid_x + 0.5 * mw, w - fw, -0.5 * glass_t, 0.5 * glass_t, fw, h - fw))
    else:
        glass_items.append(_box_solid(sb, fw, w - fw, -0.5 * glass_t, 0.5 * glass_t, fw, h - fw))

    for fi in frame_items:
        mats.style_item(fi, "window_frame")
    for gi in glass_items:
        mats.style_item(gi, "window_glass")

    rep_body = sb.get_representation(context=body_ctx, items=frame_items + [sill] + glass_items)
    assign_representation(model, product=win, representation=rep_body)

    rep_plan = _build_window_plan_representation(model, plan_ctx, width_u=w, depth_u=d)
    assign_representation(model, product=win, representation=rep_plan)

    pset = api_pset.add_pset(model, product=win, name="Pset_WindowCommon")
    api_pset.edit_pset(
        model,
        pset=pset,
        properties={
            "IsExternal": bool(op.is_external),
            "Reference": "DoublePanelWindow" if is_double else "SinglePanelWindow",
        },
    )
    return win


def _create_railing_entity(
    model: ifcopenshell.file,
    sb: ShapeBuilder,
    mats: MaterialLibrary,
    railing_type: ifcopenshell.entity_instance,
    body_ctx: ifcopenshell.entity_instance,
    storey: ifcopenshell.entity_instance,
    rail: RailingRun,
    elevation_m: float,
    u: float,
) -> ifcopenshell.entity_instance:
    railing = api_root.create_entity(
        model, ifc_class="IfcRailing", predefined_type="GUARDRAIL", name=rail.id
    )
    api_spatial.assign_container(model, products=[railing], relating_structure=storey)
    api_type.assign_type(model, related_objects=[railing], relating_type=railing_type, should_map_representations=False)

    vec = rail.p1 - rail.p0
    seg_len_m = float(np.linalg.norm(vec))
    ux = vec / max(seg_len_m, 1e-9)
    mat = _frame_matrix((float(rail.p0[0]), float(rail.p0[1]), elevation_m), x_dir=ux)
    edit_object_placement(model, product=railing, matrix=mat, is_si=True)

    L = seg_len_m * u
    H = rail.height * u
    bar_t = 0.04 * u
    post_t = 0.03 * u

    items = [
        _box_solid(sb, 0.0, L, -0.5 * bar_t, 0.5 * bar_t, H - bar_t, H),
        _box_solid(sb, 0.0, L, -0.5 * post_t, 0.5 * post_t, 0.5 * H - 0.5 * post_t, 0.5 * H + 0.5 * post_t),
        _box_solid(sb, 0.0, L, -0.5 * post_t, 0.5 * post_t, 0.05 * u, 0.05 * u + post_t),
    ]
    n_posts = max(2, int(math.ceil(seg_len_m / 0.18)) + 1)
    xs = np.linspace(0.5 * post_t, max(L - 0.5 * post_t, 0.5 * post_t), n_posts)
    for x in xs:
        items.append(
            _box_solid(sb, float(x) - 0.5 * post_t, float(x) + 0.5 * post_t, -0.5 * post_t, 0.5 * post_t, 0.0, H - bar_t)
        )

    rep = sb.get_representation(context=body_ctx, items=items)
    mats.style_representation(rep, "railing")
    assign_representation(model, product=railing, representation=rep)

    pset = api_pset.add_pset(model, product=railing, name="Pset_RailingCommon")
    api_pset.edit_pset(model, pset=pset, properties={"IsExternal": True, "Height": float(H)})
    return railing


def _create_stair_entity(
    model: ifcopenshell.file,
    sb: ShapeBuilder,
    mats: MaterialLibrary,
    stair_type: ifcopenshell.entity_instance,
    railing_type: ifcopenshell.entity_instance,
    body_ctx: ifcopenshell.entity_instance,
    storey: ifcopenshell.entity_instance,
    spec: StairFlightSpec,
    elevation_m: float,
    u: float,
    include_handrail: bool = True,
) -> ifcopenshell.entity_instance:
    stair = api_root.create_entity(
        model, ifc_class="IfcStair", predefined_type="STRAIGHT_RUN_STAIR", name=f"stair_{spec.room_id}"
    )
    api_spatial.assign_container(model, products=[stair], relating_structure=storey)
    api_type.assign_type(model, related_objects=[stair], relating_type=stair_type, should_map_representations=False)

    flight = api_root.create_entity(
        model, ifc_class="IfcStairFlight", predefined_type="STRAIGHT", name=f"flight_{spec.room_id}"
    )
    flight.NumberOfRisers = int(spec.num_risers)
    flight.NumberOfTreads = int(spec.num_risers)
    flight.RiserHeight = float(spec.riser_height * u)
    flight.TreadLength = float(spec.tread_depth * u)
    api_aggregate.assign_object(model, products=[flight], relating_object=stair)

    start_xy = spec.origin + spec.flight_width * spec.width_dir
    ux = np.array([spec.run_dir[0], spec.run_dir[1], 0.0], dtype=np.float64)
    uy = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    mat_stair = _frame_matrix((float(start_xy[0]), float(start_xy[1]), elevation_m), x_dir=ux, y_dir=uy)
    edit_object_placement(model, product=stair, matrix=mat_stair, is_si=True)
    edit_object_placement(model, product=flight, matrix=mat_stair, is_si=True)

    n = spec.num_risers
    td = spec.tread_depth * u
    rh = spec.riser_height * u
    waist = 0.16 * u

    pts: List[Tuple[float, float]] = [(0.0, 0.0)]
    for k in range(n):
        pts.append((k * td, (k + 1) * rh))
        pts.append(((k + 1) * td, (k + 1) * rh))
    pts.append((n * td, max(n * rh - waist, 0.0)))
    pts.append((min(td, n * td), 0.0))

    prof = sb.profile(sb.polyline(pts, closed=True))
    solid = sb.extrude(prof, magnitude=spec.flight_width * u)
    rep = sb.get_representation(context=body_ctx, items=[solid])
    mats.assign_product_material(flight, "stair")
    mats.style_representation(rep, "stair")
    assign_representation(model, product=flight, representation=rep)

    pset = api_pset.add_pset(model, product=stair, name="Pset_StairCommon")
    api_pset.edit_pset(
        model,
        pset=pset,
        properties={
            "IsExternal": False,
            "NumberOfRiser": int(spec.num_risers),
            "NumberOfTreads": int(spec.num_risers),
            "RiserHeight": float(rh),
            "TreadLength": float(td),
        },
    )

    # Inclined steel handrail running cleanly along the open edge of the stair flight
    if include_handrail:
        handrail = api_root.create_entity(
            model, ifc_class="IfcRailing", predefined_type="HANDRAIL", name=f"handrail_{spec.room_id}"
        )
        api_spatial.assign_container(model, products=[handrail], relating_structure=storey)
        api_type.assign_type(model, related_objects=[handrail], relating_type=railing_type, should_map_representations=False)
        rail_mat = _frame_matrix((float(spec.origin[0]), float(spec.origin[1]), elevation_m), x_dir=spec.run_dir)
        edit_object_placement(model, product=handrail, matrix=rail_mat, is_si=True)

        rail_h = 0.95 * u
        post_t = 0.035 * u
        hr_items = []
        # Vertical posts at bottom, middle, and top + stepped handrail stringer segments
        step_posts = sorted(set([0, n // 2, max(n - 1, 0)]))
        for k in step_posts:
            px = (k + 0.5) * td
            z_base = (k + 1) * rh
            hr_items.append(_box_solid(sb, px - 0.5 * post_t, px + 0.5 * post_t, 0.0, post_t, z_base, z_base + rail_h))
        # Continuous inclined handrail profile extruded along thickness (local Y)
        hr_mat_side = _frame_matrix(
            (float(spec.origin[0]), float(spec.origin[1]), elevation_m),
            x_dir=ux,
            y_dir=uy,
        )
        # Draw sloped rail bars step-by-step in local rail_mat frame for guaranteed manifold boxes
        bar_h = 0.045 * u
        for k in range(n):
            x0 = k * td
            x1 = (k + 1) * td
            z_mid = (k + 1) * rh + rail_h
            hr_items.append(_box_solid(sb, x0, x1 + 0.01 * u, 0.0, post_t, z_mid - bar_h, z_mid))
        _ = hr_mat_side

        hr_rep = sb.get_representation(context=body_ctx, items=hr_items)
        mats.style_representation(hr_rep, "railing")
        assign_representation(model, product=handrail, representation=hr_rep)

    return stair


def build_ifc_model(
    plan: BimFloorplan,
    config: Optional[IfcExportConfig] = None,
) -> ifcopenshell.file:
    """Build a complete, native IFC4 BIM file (LOD 300) from a `BimFloorplan`."""
    cfg = config or IfcExportConfig()
    eff_ext_wall_m = float(
        cfg.ext_wall_m if cfg.ext_wall_m is not None else (plan.ext_wall_m if plan.ext_wall_m is not None else 0.20)
    )
    eff_int_wall_m = float(
        cfg.int_wall_m if cfg.int_wall_m is not None else (plan.int_wall_m if plan.int_wall_m is not None else 0.10)
    )
    bim: SynthesizedBimPlan = synthesize_bim_plan(
        plan=plan,
        scale_factor=cfg.scale_factor,
        wall_height_m=cfg.wall_height_m,
        slab_thickness_m=cfg.slab_thickness_m,
        ext_wall_m=eff_ext_wall_m,
        int_wall_m=eff_int_wall_m,
        door_height_m=cfg.door_height_m,
        window_sill_m=cfg.window_sill_m,
        window_height_m=cfg.window_height_m,
        railing_height_m=cfg.railing_height_m,
    )

    model = ifcopenshell.file(schema="IFC4")
    owner_history = _setup_owner_history_and_header(model, bim.plan_id)

    project = api_root.create_entity(model, ifc_class="IfcProject", name=bim.plan_id)
    project.OwnerHistory = owner_history
    u = _assign_project_units(model, cfg.units)

    # Geometric representation contexts (3D Model Body + Axis, 2D Plan Annotation)
    model_ctx = api_context.add_context(model, context_type="Model")
    body_ctx = api_context.add_context(
        model, context_type="Model", context_identifier="Body", target_view="MODEL_VIEW", parent=model_ctx
    )
    axis_ctx = api_context.add_context(
        model, context_type="Model", context_identifier="Axis", target_view="GRAPH_VIEW", parent=model_ctx
    )
    plan_ctx = api_context.add_context(model, context_type="Plan")
    plan_annot_ctx = api_context.add_context(
        model, context_type="Plan", context_identifier="Annotation", target_view="PLAN_VIEW", parent=plan_ctx
    )

    # Spatial hierarchy: Project -> Site -> Building -> Storey
    site = api_root.create_entity(model, ifc_class="IfcSite", name="Site")
    building = api_root.create_entity(model, ifc_class="IfcBuilding", name=f"Building_{bim.plan_id}")
    storey = api_root.create_entity(model, ifc_class="IfcBuildingStorey", name=cfg.storey_name)
    storey.Elevation = float(cfg.elevation_m * u)
    for sp_el in (site, building, storey):
        sp_el.OwnerHistory = owner_history

    api_aggregate.assign_object(model, products=[site], relating_object=project)
    api_aggregate.assign_object(model, products=[building], relating_object=site)
    api_aggregate.assign_object(model, products=[storey], relating_object=building)

    elev = float(cfg.elevation_m)
    storey_mat = _frame_matrix((0.0, 0.0, elev), x_dir=np.array([1.0, 0.0]))
    edit_object_placement(model, product=site, matrix=np.eye(4), is_si=True)
    edit_object_placement(model, product=building, matrix=np.eye(4), is_si=True)
    edit_object_placement(model, product=storey, matrix=storey_mat, is_si=True)

    sb = ShapeBuilder(model)
    balc_thick_m = max(bim.slab_thickness_m - 0.02, 0.05)
    mats = MaterialLibrary(
        model,
        body_context=body_ctx,
        ext_wall_u=eff_ext_wall_m * u,
        int_wall_u=eff_int_wall_m * u,
        slab_thick_u=bim.slab_thickness_m * u,
        balc_thick_u=balc_thick_m * u,
    )

    # --- BIM Element Type Library (IfcRelDefinesByType) ---
    wall_type_ext = api_root.create_entity(
        model, ifc_class="IfcWallType", predefined_type="SOLIDWALL", name=f"EXT-WALL-{int(round(eff_ext_wall_m * 1000))}"
    )
    wall_type_int = api_root.create_entity(
        model, ifc_class="IfcWallType", predefined_type="PARTITIONING", name=f"INT-WALL-{int(round(eff_int_wall_m * 1000))}"
    )
    mats.assign_material_to_type(wall_type_ext, mats.layer_sets["wall_ext"])
    mats.assign_material_to_type(wall_type_int, mats.layer_sets["wall_int"])

    slab_type_floor = api_root.create_entity(
        model, ifc_class="IfcSlabType", predefined_type="FLOOR", name=f"SLAB-FLOOR-{int(round(bim.slab_thickness_m * 1000))}"
    )
    slab_type_balc = api_root.create_entity(
        model, ifc_class="IfcSlabType", predefined_type="FLOOR", name=f"SLAB-BALCONY-{int(round(balc_thick_m * 1000))}"
    )
    slab_type_roof = api_root.create_entity(
        model, ifc_class="IfcSlabType", predefined_type="ROOF", name=f"SLAB-ROOF-{int(round(bim.slab_thickness_m * 1000))}"
    )
    mats.assign_material_to_type(slab_type_floor, mats.layer_sets["slab_floor"])
    mats.assign_material_to_type(slab_type_balc, mats.layer_sets["slab_balcony"])
    mats.assign_material_to_type(slab_type_roof, mats.layer_sets["slab_roof"])

    covering_types = {
        "floor_wood": api_root.create_entity(
            model, ifc_class="IfcCoveringType", predefined_type="FLOORING", name="FLOOR-OAK-PARQUET"
        ),
        "floor_tile": api_root.create_entity(
            model, ifc_class="IfcCoveringType", predefined_type="FLOORING", name="FLOOR-CERAMIC-TILE"
        ),
        "floor_stone": api_root.create_entity(
            model, ifc_class="IfcCoveringType", predefined_type="FLOORING", name="FLOOR-STONE-PAVERS"
        ),
    }
    for fk, ct in covering_types.items():
        mats.assign_material_to_type(ct, mats.materials[fk])

    door_types = {
        "door_front": api_root.create_entity(
            model, ifc_class="IfcDoorType", predefined_type="DOOR", name="DOOR-ENTRY"
        ),
        "door_int": api_root.create_entity(
            model, ifc_class="IfcDoorType", predefined_type="DOOR", name="DOOR-INTERIOR"
        ),
    }
    door_types["door_front"].OperationType = "SINGLE_SWING_LEFT"
    door_types["door_int"].OperationType = "SINGLE_SWING_LEFT"
    mats.assign_material_to_type(door_types["door_front"], mats.constituent_sets["door_front"])
    mats.assign_material_to_type(door_types["door_int"], mats.constituent_sets["door_int"])

    window_types = {
        "single": api_root.create_entity(
            model, ifc_class="IfcWindowType", predefined_type="WINDOW", name="WIN-SINGLE-PANEL"
        ),
        "double": api_root.create_entity(
            model, ifc_class="IfcWindowType", predefined_type="WINDOW", name="WIN-DOUBLE-PANEL"
        ),
    }
    window_types["single"].PartitioningType = "SINGLE_PANEL"
    window_types["double"].PartitioningType = "DOUBLE_PANEL_VERTICAL"
    mats.assign_material_to_type(window_types["single"], mats.constituent_sets["window"])
    mats.assign_material_to_type(window_types["double"], mats.constituent_sets["window"])

    railing_type = api_root.create_entity(
        model, ifc_class="IfcRailingType", predefined_type="GUARDRAIL", name="RAIL-GUARDRAIL"
    )
    mats.assign_material_to_type(railing_type, mats.materials["railing"])

    stair_type = api_root.create_entity(
        model, ifc_class="IfcStairType", predefined_type="STRAIGHT_RUN_STAIR", name="STAIR-STRAIGHT"
    )
    mats.assign_material_to_type(stair_type, mats.materials["stair"])

    # Element registries for space boundaries & wall connections
    wall_entities: Dict[str, ifcopenshell.entity_instance] = {}
    slab_entities: Dict[str, ifcopenshell.entity_instance] = {}
    opening_product_entities: Dict[str, ifcopenshell.entity_instance] = {}

    # 1. Floor slab & optional ceiling/roof slab
    if bim.boundary_poly is not None:
        floor_poly = bim.boundary_poly.buffer(0.5 * eff_ext_wall_m, join_style="mitre", mitre_limit=2.0)
        if not isinstance(floor_poly, Polygon) or floor_poly.is_empty:
            floor_poly = bim.boundary_poly

        floor_solid = _poly_solid(sb, floor_poly, z0_m=-bim.slab_thickness_m, height_m=bim.slab_thickness_m, u=u)
        if floor_solid is not None:
            floor_slab = api_root.create_entity(
                model, ifc_class="IfcSlab", predefined_type="FLOOR", name="floor_slab"
            )
            api_spatial.assign_container(model, products=[floor_slab], relating_structure=storey)
            _assign_type_and_layer_usage(
                model, mats, floor_slab, slab_type_floor, "slab_floor", "AXIS3", -bim.slab_thickness_m * u
            )
            edit_object_placement(model, product=floor_slab, matrix=storey_mat, is_si=True)
            rep = sb.get_representation(context=body_ctx, items=[floor_solid])
            mats.style_representation(rep, "concrete")
            assign_representation(model, product=floor_slab, representation=rep)

            pset = api_pset.add_pset(model, product=floor_slab, name="Pset_SlabCommon")
            api_pset.edit_pset(model, pset=pset, properties={"IsExternal": False, "LoadBearing": True})
            qto = api_pset.add_qto(model, product=floor_slab, name="Qto_SlabBaseQuantities")
            api_pset.edit_qto(
                model,
                qto=qto,
                properties={
                    "Width": float(bim.slab_thickness_m * u),
                    "GrossArea": float(floor_poly.area * u * u),
                    "NetArea": float(floor_poly.area * u * u),
                    "GrossVolume": float(floor_poly.area * bim.slab_thickness_m * (u**3)),
                },
            )
            slab_entities["floor_slab"] = floor_slab

        if cfg.include_ceiling:
            ceil_solid = _poly_solid(sb, floor_poly, z0_m=bim.wall_height_m, height_m=bim.slab_thickness_m, u=u)
            if ceil_solid is not None:
                ceil_slab = api_root.create_entity(
                    model, ifc_class="IfcSlab", predefined_type="ROOF", name="ceiling_slab"
                )
                api_spatial.assign_container(model, products=[ceil_slab], relating_structure=storey)
                _assign_type_and_layer_usage(
                    model, mats, ceil_slab, slab_type_roof, "slab_roof", "AXIS3", bim.wall_height_m * u
                )
                edit_object_placement(model, product=ceil_slab, matrix=storey_mat, is_si=True)
                rep = sb.get_representation(context=body_ctx, items=[ceil_solid])
                mats.style_representation(rep, "ceiling_plaster")
                assign_representation(model, product=ceil_slab, representation=rep)
                pset = api_pset.add_pset(model, product=ceil_slab, name="Pset_SlabCommon")
                api_pset.edit_pset(model, pset=pset, properties={"IsExternal": True, "LoadBearing": True})
                qto = api_pset.add_qto(model, product=ceil_slab, name="Qto_SlabBaseQuantities")
                api_pset.edit_qto(
                    model,
                    qto=qto,
                    properties={
                        "Width": float(bim.slab_thickness_m * u),
                        "GrossArea": float(floor_poly.area * u * u),
                        "NetArea": float(floor_poly.area * u * u),
                        "GrossVolume": float(floor_poly.area * bim.slab_thickness_m * (u**3)),
                    },
                )

    # 2. Balcony slabs
    for balc_id, bpoly in bim.balcony_polys:
        balc_solid = _poly_solid(sb, bpoly, z0_m=-bim.slab_thickness_m, height_m=balc_thick_m, u=u)
        if balc_solid is None:
            continue
        bslab = api_root.create_entity(
            model, ifc_class="IfcSlab", predefined_type="FLOOR", name=f"slab_{balc_id}"
        )
        api_spatial.assign_container(model, products=[bslab], relating_structure=storey)
        _assign_type_and_layer_usage(
            model, mats, bslab, slab_type_balc, "slab_balcony", "AXIS3", -bim.slab_thickness_m * u
        )
        edit_object_placement(model, product=bslab, matrix=storey_mat, is_si=True)
        rep = sb.get_representation(context=body_ctx, items=[balc_solid])
        mats.style_representation(rep, "balcony_stone")
        assign_representation(model, product=bslab, representation=rep)

        pset = api_pset.add_pset(model, product=bslab, name="Pset_SlabCommon")
        api_pset.edit_pset(model, pset=pset, properties={"IsExternal": True, "LoadBearing": True})
        qto = api_pset.add_qto(model, product=bslab, name="Qto_SlabBaseQuantities")
        api_pset.edit_qto(
            model,
            qto=qto,
            properties={
                "Width": float(balc_thick_m * u),
                "GrossArea": float(bpoly.area * u * u),
                "NetArea": float(bpoly.area * u * u),
                "GrossVolume": float(bpoly.area * balc_thick_m * (u**3)),
            },
        )
        slab_entities[f"slab_{balc_id}"] = bslab

    # 3. Per-room architectural floor finish coverings (IfcCovering: oak parquet, ceramic tile, stone)
    if cfg.include_floor_finishes:
        fin_h_m = 0.015
        for sp in bim.spaces:
            inset_poly = sp.poly.buffer(-0.005)
            fin_poly = inset_poly if (isinstance(inset_poly, Polygon) and not inset_poly.is_empty) else sp.poly
            z0 = -0.020 if sp.is_external else 0.0
            fin_solid = _poly_solid(sb, fin_poly, z0_m=z0, height_m=fin_h_m, u=u)
            if fin_solid is None:
                continue
            cov = api_root.create_entity(
                model, ifc_class="IfcCovering", predefined_type="FLOORING", name=f"finish_{sp.id}"
            )
            api_spatial.assign_container(model, products=[cov], relating_structure=storey)
            api_type.assign_type(
                model,
                related_objects=[cov],
                relating_type=covering_types[sp.floor_finish_key],
                should_map_representations=False,
            )
            edit_object_placement(model, product=cov, matrix=storey_mat, is_si=True)
            rep = sb.get_representation(context=body_ctx, items=[fin_solid])
            mats.style_representation(rep, sp.floor_finish_key)
            assign_representation(model, product=cov, representation=rep)

            pset = api_pset.add_pset(model, product=cov, name="Pset_CoveringCommon")
            api_pset.edit_pset(model, pset=pset, properties={"Reference": sp.floor_finish_key})
            qto = api_pset.add_qto(model, product=cov, name="Qto_CoveringBaseQuantities")
            api_pset.edit_qto(
                model,
                qto=qto,
                properties={
                    "GrossArea": float(fin_poly.area * u * u),
                    "NetArea": float(fin_poly.area * u * u),
                },
            )

    # 4. Zero-overlap per-segment walls + native voids + hosted LOD 300 doors & windows
    for wall_seg in bim.walls:
        wlen = wall_seg.length
        if wlen < 0.04:
            continue
        wall = api_root.create_entity(
            model,
            ifc_class="IfcWall",
            predefined_type="SOLIDWALL" if wall_seg.is_external else "PARTITIONING",
            name=wall_seg.id,
        )
        api_spatial.assign_container(model, products=[wall], relating_structure=storey)

        wtype = wall_type_ext if wall_seg.is_external else wall_type_int
        lkey = "wall_ext" if wall_seg.is_external else "wall_int"
        _assign_type_and_layer_usage(
            model, mats, wall, wtype, lkey, "AXIS2", -0.5 * wall_seg.thickness * u
        )

        wall_mat = _frame_matrix(
            (float(wall_seg.p0[0]), float(wall_seg.p0[1]), elev),
            x_dir=wall_seg.tangent,
        )
        edit_object_placement(model, product=wall, matrix=wall_mat, is_si=True)

        w_solid = _box_solid(
            sb,
            0.0,
            wlen * u,
            -0.5 * wall_seg.thickness * u,
            0.5 * wall_seg.thickness * u,
            0.0,
            wall_seg.height * u,
        )
        rep_body = sb.get_representation(context=body_ctx, items=[w_solid])
        mats.style_representation(rep_body, "ext_plaster" if wall_seg.is_external else "gypsum_board")
        assign_representation(model, product=wall, representation=rep_body)

        ax_p0 = model.create_entity("IfcCartesianPoint", Coordinates=(0.0, 0.0))
        ax_p1 = model.create_entity("IfcCartesianPoint", Coordinates=(wlen * u, 0.0))
        ax_line = model.create_entity("IfcPolyline", Points=[ax_p0, ax_p1])
        rep_axis = model.create_entity(
            "IfcShapeRepresentation",
            ContextOfItems=axis_ctx,
            RepresentationIdentifier="Axis",
            RepresentationType="Curve2D",
            Items=[ax_line],
        )
        assign_representation(model, product=wall, representation=rep_axis)

        pset = api_pset.add_pset(model, product=wall, name="Pset_WallCommon")
        api_pset.edit_pset(
            model,
            pset=pset,
            properties={
                "IsExternal": bool(wall_seg.is_external),
                "LoadBearing": bool(wall_seg.is_external),
                "Reference": "ExteriorWall" if wall_seg.is_external else "InteriorPartition",
            },
        )
        qto = api_pset.add_qto(model, product=wall, name="Qto_WallBaseQuantities")
        net_open_area = sum(o.width * o.height for o in wall_seg.openings)
        gross_side_area = wlen * wall_seg.height
        api_pset.edit_qto(
            model,
            qto=qto,
            properties={
                "Length": float(wlen * u),
                "Width": float(wall_seg.thickness * u),
                "Height": float(wall_seg.height * u),
                "GrossSideArea": float(gross_side_area * u * u),
                "NetSideArea": float(max(gross_side_area - net_open_area, 0.0) * u * u),
                "GrossVolume": float(wlen * wall_seg.thickness * wall_seg.height * (u**3)),
            },
        )
        wall_entities[wall_seg.id] = wall

        for op in wall_seg.openings:
            op_origin_xy = wall_seg.p0 + op.local_x_start * wall_seg.tangent
            op_world_mat = _frame_matrix(
                (float(op_origin_xy[0]), float(op_origin_xy[1]), elev + op.sill_z),
                x_dir=wall_seg.tangent,
            )
            opening_el = api_root.create_entity(
                model, ifc_class="IfcOpeningElement", predefined_type="OPENING", name=f"opening_{op.id}"
            )
            api_feature.add_feature(model, feature=opening_el, element=wall)
            edit_object_placement(model, product=opening_el, matrix=op_world_mat, is_si=True)

            void_depth_u = (wall_seg.thickness + 0.04) * u
            void_solid = _box_solid(
                sb, 0.0, op.width * u, -0.5 * void_depth_u, 0.5 * void_depth_u, 0.0, op.height * u
            )
            void_rep = sb.get_representation(context=body_ctx, items=[void_solid])
            assign_representation(model, product=opening_el, representation=void_rep)

            if op.type in ("door", "front_door"):
                ent = _create_door_entity(
                    model, sb, mats, door_types, body_ctx, plan_annot_ctx, storey, op, opening_el, op_world_mat, u
                )
                opening_product_entities[op.id] = ent
            elif op.type == "window":
                ent = _create_window_entity(
                    model, sb, mats, window_types, body_ctx, plan_annot_ctx, storey, op, opening_el, op_world_mat, u
                )
                opening_product_entities[op.id] = ent

    # 4b. Wall-to-wall path connectivity (IfcRelConnectsPathElements)
    for conn in bim.wall_connections:
        w_a = wall_entities.get(conn.relating_wall_id)
        w_b = wall_entities.get(conn.related_wall_id)
        if w_a is not None and w_b is not None:
            model.create_entity(
                "IfcRelConnectsPathElements",
                GlobalId=ifcopenshell.guid.new(),
                OwnerHistory=owner_history,
                Name=f"{conn.relating_wall_id}__{conn.related_wall_id}",
                RelatingElement=w_a,
                RelatedElement=w_b,
                RelatingPriorities=[],
                RelatedPriorities=[],
                RelatedConnectionType=conn.related_connection_type,
                RelatingConnectionType=conn.relating_connection_type,
            )

    # 4c. Unhosted fallback openings (rare edge cases)
    for op in bim.unhosted_openings:
        op_origin_xy = op.world_center - 0.5 * op.width * op.world_tangent
        op_world_mat = _frame_matrix(
            (float(op_origin_xy[0]), float(op_origin_xy[1]), elev + op.sill_z),
            x_dir=op.world_tangent,
        )
        if op.type in ("door", "front_door"):
            ent = _create_door_entity(
                model, sb, mats, door_types, body_ctx, plan_annot_ctx, storey, op, None, op_world_mat, u
            )
            opening_product_entities[op.id] = ent
        elif op.type == "window":
            ent = _create_window_entity(
                model, sb, mats, window_types, body_ctx, plan_annot_ctx, storey, op, None, op_world_mat, u
            )
            opening_product_entities[op.id] = ent

    # 5. Balcony guardrails
    if cfg.include_railings:
        for rail in bim.railings:
            _create_railing_entity(model, sb, mats, railing_type, body_ctx, storey, rail, elev, u)

    # 6. 3D stepped stairs + stair handrail
    if cfg.include_stairs:
        for stair_spec in bim.stairs:
            _create_stair_entity(
                model,
                sb,
                mats,
                stair_type,
                railing_type,
                body_ctx,
                storey,
                stair_spec,
                elev,
                u,
                include_handrail=cfg.include_railings,
            )

    # 7. IfcSpace room volumes, IfcZone functional zones, and 1st-level IfcRelSpaceBoundary
    space_entities: Dict[str, ifcopenshell.entity_instance] = {}
    zones_map: Dict[str, List[ifcopenshell.entity_instance]] = {}

    if cfg.include_spaces:
        for sp in bim.spaces:
            sp_solid = _poly_solid(sb, sp.poly, z0_m=0.0, height_m=sp.height_m, u=u)
            if sp_solid is None:
                continue
            space = api_root.create_entity(
                model,
                ifc_class="IfcSpace",
                predefined_type="EXTERNAL" if sp.is_external else "INTERNAL",
                name=sp.display_name,
            )
            space.LongName = sp.id
            space.CompositionType = "ELEMENT"
            api_aggregate.assign_object(model, products=[space], relating_object=storey)
            edit_object_placement(model, product=space, matrix=storey_mat, is_si=True)

            rep = sb.get_representation(context=body_ctx, items=[sp_solid])
            mat_key = f"space_{sp.type}" if f"space_{sp.type}" in mats.styles else "space_living"
            mats.style_representation(rep, mat_key)
            assign_representation(model, product=space, representation=rep)

            pset = api_pset.add_pset(model, product=space, name="Pset_SpaceCommon")
            api_pset.edit_pset(
                model,
                pset=pset,
                properties={"IsExternal": bool(sp.is_external), "Reference": sp.type},
            )
            qto = api_pset.add_qto(model, product=space, name="Qto_SpaceBaseQuantities")
            api_pset.edit_qto(
                model,
                qto=qto,
                properties={
                    "Height": float(sp.height_m * u),
                    "GrossPerimeter": float(sp.perimeter_m * u),
                    "NetFloorArea": float(sp.area_sqm * u * u),
                    "GrossFloorArea": float(sp.area_sqm * u * u),
                    "NetVolume": float(sp.volume_m3 * (u**3)),
                },
            )
            space_entities[sp.id] = space
            zones_map.setdefault(sp.zone_name, []).append(space)

        # Functional BIM Zones (IfcZone + IfcRelAssignsToGroup)
        for z_name, z_spaces in sorted(zones_map.items()):
            zone = model.create_entity(
                "IfcZone",
                GlobalId=ifcopenshell.guid.new(),
                OwnerHistory=owner_history,
                Name=z_name,
                ObjectType="FunctionalZone",
            )
            model.create_entity(
                "IfcRelAssignsToGroup",
                GlobalId=ifcopenshell.guid.new(),
                OwnerHistory=owner_history,
                Name=f"Zone_{z_name}",
                RelatedObjects=z_spaces,
                RelatingGroup=zone,
            )

        # 1st-level space boundaries (IfcRelSpaceBoundary)
        if cfg.include_space_boundaries:
            seen_sb = set()
            for link in bim.space_boundaries:
                sp_ent = space_entities.get(link.space_id)
                if sp_ent is None:
                    continue
                if link.element_kind == "wall":
                    el_ent = wall_entities.get(link.element_id)
                elif link.element_kind == "slab":
                    el_ent = slab_entities.get(link.element_id)
                else:
                    el_ent = opening_product_entities.get(link.element_id)
                if el_ent is None:
                    continue
                key = (link.space_id, link.element_kind, link.element_id)
                if key in seen_sb:
                    continue
                seen_sb.add(key)
                model.create_entity(
                    "IfcRelSpaceBoundary",
                    GlobalId=ifcopenshell.guid.new(),
                    OwnerHistory=owner_history,
                    Name=f"SB_{link.space_id}_{link.element_id}",
                    RelatingSpace=sp_ent,
                    RelatedBuildingElement=el_ent,
                    PhysicalOrVirtualBoundary="PHYSICAL",
                    InternalOrExternalBoundary="EXTERNAL" if link.is_external else "INTERNAL",
                )

    return model


def convert_json_to_ifc(
    input_path: Union[str, Path],
    output_path: Optional[Union[str, Path]] = None,
    config: Optional[IfcExportConfig] = None,
) -> Path:
    """Convert a single generated floorplan JSON/GeoJSON file to an IFC4 `.ifc` BIM file."""
    in_p = Path(input_path)
    plan = load_floorplan_json(in_p)
    model = build_ifc_model(plan, config=config)

    out_p = Path(output_path) if output_path is not None else in_p.with_suffix(".ifc")
    out_p.parent.mkdir(parents=True, exist_ok=True)
    model.write(str(out_p))
    return out_p


def convert_directory_to_ifc(
    input_dir: Union[str, Path],
    output_dir: Union[str, Path],
    config: Optional[IfcExportConfig] = None,
) -> List[Path]:
    """Batch-convert all floorplan JSON/GeoJSON files in `input_dir` to IFC4 `.ifc` files."""
    import json

    in_d = Path(input_dir)
    out_d = Path(output_dir)
    out_d.mkdir(parents=True, exist_ok=True)

    written: List[Path] = []
    candidates = sorted(
        p for p in in_d.iterdir() if p.is_file() and p.suffix.lower() in (".json", ".geojson")
    )
    for fp in candidates:
        try:
            payload = json.loads(fp.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not is_floorplan_json_payload(payload):
            continue
        out_p = out_d / f"{fp.stem}.ifc"
        convert_json_to_ifc(fp, out_p, config=config)
        written.append(out_p)
    return written
