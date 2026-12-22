"""Architectural + Finishes + Instanced Furniture glTF 2.0 scene orchestrator for 3ds Max."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from glb_export.furniture_merge import FurnitureGlbMerger
from glb_export.gltf_writer import GltfBuilder, quat_from_axis_y
from glb_export.materials import MaterialFactory
from glb_export.mesh_ops import (
    MeshData,
    build_extruded_slab,
    build_planar_room_surface,
    build_wall_cladding_panel_local,
    build_wall_extrusion_local,
    make_box_mesh,
    make_cylinder_mesh,
    merge_meshes,
)
from viewer_3d.furniture import (
    DEFAULT_AMBIENTCG_DIR,
    DEFAULT_GLB_CACHE_DIR,
    discover_furnished_plan_path,
    furnished_plan_to_raw_floorplan,
    hydrate_finish_spec_offline,
    is_furnished_plan_payload,
)
from viewer_3d.geometry import synthesize_viewer_scene
from viewer_3d.model import ViewerConfig, is_floorplan_json_payload


@dataclass
class GlbExportConfig:
    """Standardized configuration for 3ds Max-ready glTF 2.0 export."""

    include_roof: bool = True
    include_furniture: bool = True
    include_baseboards: bool = True
    include_openings: bool = True
    include_railings: bool = True
    door_angle_deg: float = 35.0  # 0 = closed, 35 = ArchViz slightly ajar
    unpacked: bool = False  # False -> single .glb; True -> .gltf + .bin + textures/
    furniture_tex_size: int = 512  # 0 = keep original furniture texture sizes
    ambientcg_dir: Path = DEFAULT_AMBIENTCG_DIR
    glb_cache_dir: Optional[Path] = DEFAULT_GLB_CACHE_DIR
    viewer_config: ViewerConfig = field(default_factory=ViewerConfig)


@dataclass
class GlbExportResult:
    """Summary of an exported glTF 2.0 scene."""

    plan_id: str
    output_path: Path
    unpacked: bool
    bytes_written: int
    num_rooms: int
    num_walls: int
    num_openings: int
    num_wall_cladding_panels: int
    num_furniture_instances: int
    num_unique_furniture_assets: int
    num_materials: int
    num_textures: int
    extra_files: List[Path] = field(default_factory=list)


def _add_mesh_node(
    builder: GltfBuilder,
    name: str,
    mesh_data: Optional[MeshData],
    mat_idx: int,
    *,
    parent: int,
    translation: Optional[Sequence[float]] = None,
    rotation: Optional[Sequence[float]] = None,
) -> Optional[int]:
    if mesh_data is None or mesh_data.positions.shape[0] == 0 or mesh_data.indices.size == 0:
        return None
    prim = builder.add_trimesh_primitive(
        mesh_data.positions,
        mesh_data.normals,
        mesh_data.uvs,
        mesh_data.indices,
        material_idx=mat_idx,
    )
    m_idx = builder.add_mesh(name, [prim])
    return builder.add_node(
        name,
        mesh=m_idx,
        translation=translation,
        rotation=rotation,
        parent=parent,
    )


def _build_baseboard_mesh_local(wall: Dict[str, Any]) -> Optional[MeshData]:
    L = float(wall["length"])
    T = float(wall["thickness"])
    base_h = 0.095
    base_proj = 0.014
    floor_ops = sorted(
        (o for o in (wall.get("openings") or ()) if float(o.get("sill_z", 0.0)) <= 0.015),
        key=lambda o: float(o["local_offset"]),
    )
    spans: List[Tuple[float, float]] = []
    cursor = 0.02
    for op in floor_ops:
        s0 = max(cursor, 0.02)
        s1 = min(float(op["local_offset"]) - 0.01, L - 0.02)
        if s1 - s0 >= 0.08:
            spans.append((s0, s1))
        cursor = max(cursor, float(op["local_offset"]) + float(op["width"]) + 0.01)
    if L - 0.02 - cursor >= 0.08:
        spans.append((cursor, L - 0.02))
    if not spans:
        return None
    boxes = [
        make_box_mesh(s1 - s0, base_h, T + base_proj * 2.0, center=(0.5 * (s0 + s1), 0.5 * base_h + 0.002, 0.0))
        for s0, s1 in spans
    ]
    return merge_meshes(boxes)


def _add_opening_hierarchy(
    builder: GltfBuilder,
    op: Dict[str, Any],
    *,
    parent: int,
    mat_factory: MaterialFactory,
    door_angle_deg: float,
) -> None:
    op_id = str(op.get("id") or "opening")
    op_type = str(op.get("type") or "door")
    cx, cy = float(op["world_center"][0]), float(op["world_center"][1])
    tx, ty = float(op["world_tangent"][0]), float(op["world_tangent"][1])
    rot_y = math.atan2(ty, tx)

    op_node = builder.add_node(
        op_id,
        translation=[round(cx, 5), 0.0, round(-cy, 5)],
        rotation=quat_from_axis_y(rot_y),
        parent=parent,
    )

    W = float(op["width"])
    H = float(op["height"])
    sill = float(op.get("sill_z", 0.0))
    T = max(float(op.get("thickness", 0.12)), 0.10)
    frame_depth = T + 0.036
    frame_thick = 0.048
    is_window = op_type == "window"
    is_front = op_type == "front_door"

    frame_hex = "#3E4652" if is_window else ("#5C4028" if is_front else "#E8E4DC")
    frame_mat = mat_factory.get_solid_material(
        f"opening_frame:{op_type}",
        f"OpeningFrame_{op_type}",
        frame_hex,
        roughness=0.45 if is_window else 0.58,
        metallic=0.35 if is_window else 0.02,
    )

    frame_parts: List[MeshData] = [
        make_box_mesh(frame_thick, H, frame_depth, center=(-0.5 * W + 0.5 * frame_thick, sill + 0.5 * H, 0.0)),
        make_box_mesh(frame_thick, H, frame_depth, center=(+0.5 * W - 0.5 * frame_thick, sill + 0.5 * H, 0.0)),
        make_box_mesh(W, frame_thick, frame_depth, center=(0.0, sill + H - 0.5 * frame_thick, 0.0)),
    ]

    if is_window:
        frame_parts.append(
            make_box_mesh(max(W - frame_thick, 0.1), 0.036, frame_depth * 0.65, center=(0.0, sill + 0.052, 0.0))
        )
        if W >= 1.05:
            frame_parts.append(
                make_box_mesh(0.036, max(H - frame_thick * 1.5, 0.1), frame_depth * 0.52, center=(0.0, sill + 0.5 * H, 0.0))
            )
        _add_mesh_node(builder, f"{op_id}_Frame", merge_meshes(frame_parts), frame_mat, parent=op_node)

        sill_mat = mat_factory.get_solid_material("window_sill", "WindowSill_White", "#F2F0EC", roughness=0.42)
        sill_mesh = make_box_mesh(W + 0.07, 0.038, frame_depth + 0.075, center=(0.0, sill + 0.019, 0.0))
        _add_mesh_node(builder, f"{op_id}_Sill", sill_mesh, sill_mat, parent=op_node)

        glass_mat = mat_factory.get_solid_material(
            "arch_glass",
            "Architectural_Glass",
            "#CFE6F5",
            roughness=0.08,
            metallic=0.1,
            alpha=0.28,
            double_sided=True,
        )
        glass_mesh = make_box_mesh(
            max(W - 2.0 * frame_thick, 0.05),
            max(H - 2.0 * frame_thick, 0.05),
            0.016,
            center=(0.0, sill + 0.5 * H, 0.0),
        )
        _add_mesh_node(builder, f"{op_id}_Glass", glass_mesh, glass_mat, parent=op_node)
    else:
        _add_mesh_node(builder, f"{op_id}_Frame", merge_meshes(frame_parts), frame_mat, parent=op_node)

        leaf_w = max(W - 2.0 * frame_thick, 0.2)
        leaf_h = max(H - frame_thick - 0.01, 0.5)
        leaf_t = 0.044
        swing_z = -1.0 if float(op.get("swing_sign", 1.0)) >= 0 else 1.0
        angle_rad = math.radians(max(0.0, min(110.0, float(door_angle_deg))))
        leaf_rot = angle_rad if swing_z < 0 else -angle_rad

        pivot_node = builder.add_node(
            f"{op_id}_DoorPivot",
            translation=[round(-0.5 * W + frame_thick, 5), 0.0, 0.0],
            rotation=quat_from_axis_y(leaf_rot),
            parent=op_node,
        )

        leaf_mat = mat_factory.get_solid_material(
            f"door_leaf:{'front' if is_front else 'int'}",
            "DoorLeaf_Front" if is_front else "DoorLeaf_Interior",
            "#6B492D" if is_front else "#EAE6DF",
            roughness=0.48 if is_front else 0.52,
        )
        stile_w = min(0.085, leaf_w * 0.16)
        trim_d = leaf_t + 0.012
        leaf_parts = [
            make_box_mesh(leaf_w, leaf_h, leaf_t, center=(0.5 * leaf_w, 0.5 * leaf_h + 0.006, 0.0)),
            make_box_mesh(stile_w, leaf_h - 0.04, trim_d, center=(0.5 * stile_w + 0.008, 0.5 * leaf_h + 0.006, 0.0)),
            make_box_mesh(stile_w, leaf_h - 0.04, trim_d, center=(leaf_w - 0.5 * stile_w - 0.008, 0.5 * leaf_h + 0.006, 0.0)),
            make_box_mesh(leaf_w - 0.02, 0.11, trim_d, center=(0.5 * leaf_w, leaf_h * 0.45, 0.0)),
        ]
        _add_mesh_node(builder, f"{op_id}_Leaf", merge_meshes(leaf_parts), leaf_mat, parent=pivot_node)

        metal_mat = mat_factory.get_solid_material("brushed_steel", "Hardware_BrushedSteel", "#D4DBE3", roughness=0.28, metallic=0.88)
        hx = max(0.12, leaf_w - 0.085)
        hy = min(1.02, leaf_h * 0.52)
        handle_parts: List[MeshData] = []
        for side in (-1.0, 1.0):
            handle_parts.append(make_cylinder_mesh(0.024, 0.014, segments=10, axis="z", center=(hx, hy, side * (0.5 * leaf_t + 0.006))))
            handle_parts.append(make_cylinder_mesh(0.008, 0.042, segments=8, axis="z", center=(hx, hy, side * (0.5 * leaf_t + 0.028))))
            handle_parts.append(make_box_mesh(0.115, 0.016, 0.014, center=(hx - 0.048, hy, side * (0.5 * leaf_t + 0.048))))
        _add_mesh_node(builder, f"{op_id}_Handle", merge_meshes(handle_parts), metal_mat, parent=pivot_node)


def _add_railing_hierarchy(
    builder: GltfBuilder,
    railing: Dict[str, Any],
    *,
    parent: int,
    mat_factory: MaterialFactory,
) -> None:
    rid = str(railing.get("id") or "railing")
    x0, y0 = float(railing["p0"][0]), float(railing["p0"][1])
    x1, y1 = float(railing["p1"][0]), float(railing["p1"][1])
    dx, dy = x1 - x0, y1 - y0
    L = math.hypot(dx, dy)
    if L < 0.05:
        return
    H = float(railing.get("height", 1.05))
    r_node = builder.add_node(
        rid,
        translation=[round(x0, 5), 0.0, round(-y0, 5)],
        rotation=quat_from_axis_y(math.atan2(dy, dx)),
        parent=parent,
    )
    metal_mat = mat_factory.get_solid_material("railing_metal", "Railing_DarkMetal", "#4B5563", roughness=0.35, metallic=0.82)
    glass_mat = mat_factory.get_solid_material("arch_glass", "Architectural_Glass", "#CFE6F5", roughness=0.08, metallic=0.1, alpha=0.28, double_sided=True)

    metal_parts: List[MeshData] = [
        make_box_mesh(L, 0.05, 0.06, center=(0.5 * L, H - 0.025, 0.0)),
        make_box_mesh(L, 0.07, 0.075, center=(0.5 * L, 0.035, 0.0)),
    ]
    post_count = max(2, int(round(L / 1.1)) + 1)
    for i in range(post_count):
        t = (i / (post_count - 1)) * L
        metal_parts.append(make_box_mesh(0.035, H, 0.035, center=(t, 0.5 * H, 0.0)))
    _add_mesh_node(builder, f"{rid}_Frame", merge_meshes(metal_parts), metal_mat, parent=r_node)

    panel_h = max(H - 0.14, 0.1)
    panel = make_box_mesh(max(L - 0.04, 0.02), panel_h, 0.016, center=(0.5 * L, 0.07 + 0.5 * panel_h, 0.0))
    _add_mesh_node(builder, f"{rid}_Glass", panel, glass_mat, parent=r_node)


def _synthesize_fallback_wall_geoms(scene_dict: Dict[str, Any], room_id: str) -> List[Dict[str, Any]]:
    room = next((r for r in (scene_dict.get("rooms") or ()) if r.get("id") == room_id), None)
    if not room or len(room.get("coords") or ()) < 3:
        return []
    coords = room["coords"]
    cfg = scene_dict.get("config") or {}
    wall_h = float(cfg.get("wall_height_m", 2.8))
    ext_t = float(cfg.get("ext_wall_m", 0.2))
    int_t = float(cfg.get("int_wall_m", 0.1))

    area2 = sum(
        float(coords[i][0]) * float(coords[(i + 1) % len(coords)][1])
        - float(coords[(i + 1) % len(coords)][0]) * float(coords[i][1])
        for i in range(len(coords))
    )
    ccw = 1.0 if area2 >= 0 else -1.0
    out: List[Dict[str, Any]] = []
    for i in range(len(coords)):
        ax, ay = float(coords[i][0]), float(coords[i][1])
        bx, by = float(coords[(i + 1) % len(coords)][0]), float(coords[(i + 1) % len(coords)][1])
        dx, dy = bx - ax, by - ay
        L = math.hypot(dx, dy)
        if L < 0.08:
            continue
        ux, uy = dx / L, dy / L
        nx, ny = -uy * ccw, ux * ccw
        mx, my = 0.5 * (ax + bx), 0.5 * (ay + by)

        matched = None
        best_dist = math.inf
        for w in scene_dict.get("walls") or ():
            if room_id not in (w.get("adjacent_rooms") or ()):
                continue
            wt = w["tangent"]
            wn = w["normal"]
            if abs(ux * float(wt[0]) + uy * float(wt[1])) < 0.9:
                continue
            dist = abs((mx - float(w["p0"][0])) * float(wn[0]) + (my - float(w["p0"][1])) * float(wn[1]))
            if dist > 0.14:
                continue
            proj = (mx - float(w["p0"][0])) * float(wt[0]) + (my - float(w["p0"][1])) * float(wt[1])
            if proj < -0.15 or proj > float(w["length"]) + 0.15:
                continue
            if dist < best_dist:
                best_dist = dist
                matched = w
        if matched is None:
            continue

        inset = 0.5 * float(matched.get("thickness") or (ext_t if matched.get("is_external") else int_t))
        sx, sy = ax + nx * inset, ay + ny * inset
        ex, ey = bx + nx * inset, by + ny * inset
        ops = []
        for op in matched.get("openings") or ():
            ocx, ocy = float(op["world_center"][0]), float(op["world_center"][1])
            t_mid = (ocx - ax) * ux + (ocy - ay) * uy
            os0 = t_mid - 0.5 * float(op["width"])
            os1 = t_mid + 0.5 * float(op["width"])
            if os1 <= 0.02 or os0 >= L - 0.02:
                continue
            ops.append(
                {
                    "id": str(op.get("id") or ""),
                    "type": str(op.get("type") or "door"),
                    "offset_start_m": max(0.0, os0),
                    "offset_end_m": min(L, os1),
                    "sill_z_m": float(op.get("sill_z", 0.0)),
                    "height_m": float(op.get("height", 2.1)),
                }
            )
        out.append(
            {
                "wall_id": f"W{len(out)}",
                "kind": "exterior_wall" if matched.get("is_external") else "interior_wall",
                "length_m": L,
                "start_world": [sx, sy],
                "end_world": [ex, ey],
                "inward_normal": [nx, ny],
                "height_m": wall_h,
                "openings": ops,
            }
        )
    return out


def build_gltf_scene(
    *,
    scene_dict: Dict[str, Any],
    furniture: Sequence[Dict[str, Any]] = (),
    surface_finishes: Optional[Dict[str, Dict[str, Any]]] = None,
    room_wall_geometries: Optional[Dict[str, List[Dict[str, Any]]]] = None,
    config: Optional[GlbExportConfig] = None,
    base_dir: Optional[Path] = None,
) -> Tuple[GltfBuilder, Dict[str, int]]:
    """Build the complete Hybrid ArchViz glTF 2.0 scene graph in memory."""
    cfg = config if config is not None else GlbExportConfig()
    plan_id = str(scene_dict.get("plan_id") or "floorplan")
    wall_h = float((scene_dict.get("config") or {}).get("wall_height_m", 2.8))
    slab_t = float((scene_dict.get("config") or {}).get("slab_thickness_m", 0.2))

    builder = GltfBuilder(generator="ResPlan glb_export 1.0 (3ds Max Ready)")
    mat_factory = MaterialFactory(builder, ambientcg_dir=cfg.ambientcg_dir)

    root_node = builder.add_node(plan_id)
    builder.scene_roots.append(root_node)

    # Top-level Hybrid ArchViz hierarchy
    structure_node = builder.add_node("Structure", parent=root_node)
    slab_group = builder.add_node("Slab", parent=structure_node)
    walls_group = builder.add_node("Walls", parent=structure_node)
    baseboards_group = builder.add_node("Baseboards", parent=structure_node) if cfg.include_baseboards else None
    openings_group = builder.add_node("Openings", parent=structure_node) if cfg.include_openings else None
    railings_group = builder.add_node("Railings", parent=structure_node) if cfg.include_railings else None
    roof_group = builder.add_node("Roof", parent=structure_node) if cfg.include_roof else None

    finishes_node = builder.add_node("Finishes", parent=root_node)
    furniture_node = builder.add_node("Furniture", parent=root_node) if (cfg.include_furniture and furniture) else None

    # 1. Structural base slab
    slab_mat = mat_factory.get_solid_material("struct_slab", "Structure_Slab", "#444B57", roughness=0.90)
    base_poly = scene_dict.get("boundary_coords") or (scene_dict.get("roof_polygons") or [None])[0]
    if base_poly and len(base_poly) >= 3:
        slab_mesh = build_extruded_slab(base_poly, -slab_t - 0.002, slab_t)
        _add_mesh_node(builder, "BaseSlab", slab_mesh, slab_mat, parent=slab_group)

    # 2. Structural walls, baseboards, and hosted openings
    ext_wall_mat = mat_factory.get_solid_material("wall_ext", "Wall_Exterior_Plaster", "#DFDDD8", roughness=0.86)
    int_wall_mat = mat_factory.get_solid_material("wall_int", "Wall_Interior_Plaster", "#F4F2ED", roughness=0.88)
    baseboard_mat = mat_factory.get_solid_material("baseboard", "Baseboard_White", "#F2F0EC", roughness=0.45)

    walls_list = scene_dict.get("walls") or []
    num_openings = 0
    for wall in walls_list:
        wid = str(wall.get("id") or "wall")
        x0, y0 = float(wall["p0"][0]), float(wall["p0"][1])
        ux, uy = float(wall["tangent"][0]), float(wall["tangent"][1])
        rot_y = math.atan2(uy, ux)
        trans = [round(x0, 5), 0.0, round(-y0, 5)]
        rot = quat_from_axis_y(rot_y)

        w_mesh = build_wall_extrusion_local(
            float(wall["length"]),
            float(wall["height"]),
            float(wall["thickness"]),
            wall.get("openings") or (),
        )
        w_mat = ext_wall_mat if wall.get("is_external") else int_wall_mat
        _add_mesh_node(builder, wid, w_mesh, w_mat, parent=walls_group, translation=trans, rotation=rot)

        if baseboards_group is not None:
            bb_mesh = _build_baseboard_mesh_local(wall)
            _add_mesh_node(builder, f"{wid}_Baseboard", bb_mesh, baseboard_mat, parent=baseboards_group, translation=trans, rotation=rot)

        if openings_group is not None:
            for op in wall.get("openings") or ():
                _add_opening_hierarchy(
                    builder,
                    op,
                    parent=openings_group,
                    mat_factory=mat_factory,
                    door_angle_deg=cfg.door_angle_deg,
                )
                num_openings += 1

    if openings_group is not None:
        for op in scene_dict.get("unhosted_openings") or ():
            _add_opening_hierarchy(
                builder,
                op,
                parent=openings_group,
                mat_factory=mat_factory,
                door_angle_deg=cfg.door_angle_deg,
            )
            num_openings += 1

    # 3. Balcony railings
    if railings_group is not None:
        for r in scene_dict.get("railings") or ():
            _add_railing_hierarchy(builder, r, parent=railings_group, mat_factory=mat_factory)

    # 4. Watertight structural roof slab
    if roof_group is not None:
        roof_mat = mat_factory.get_solid_material("roof_slab", "Roof_Concrete", "#6B7280", roughness=0.88)
        roof_polys = scene_dict.get("roof_polygons") or ([base_poly] if base_poly else [])
        for r_idx, poly in enumerate(roof_polys):
            if poly and len(poly) >= 3:
                rmesh = build_extruded_slab(poly, wall_h + 0.002, 0.22)
                _add_mesh_node(builder, f"RoofSlab_{r_idx}", rmesh, roof_mat, parent=roof_group)

    # 5. Per-Room Finishes (Floors, Ceilings, and Interior Wall Cladding Panels)
    sf_map = surface_finishes or {}
    rwg_map = room_wall_geometries or {}
    balc_slab_mat = mat_factory.get_solid_material("balcony_slab", "Balcony_Slab", "#626B7A", roughness=0.88)
    cladding_count = 0

    for room in scene_dict.get("rooms") or ():
        rid = str(room["id"])
        coords = room.get("coords") or []
        if len(coords) < 3:
            continue
        is_ext = bool(room.get("is_external"))
        room_fin_node = builder.add_node(rid, parent=finishes_node)
        fin_block = sf_map.get(rid) if isinstance(sf_map.get(rid), dict) else {}

        # 5a. Room Floor (custom finish or default)
        if fin_block.get("floor"):
            f_spec = hydrate_finish_spec_offline(fin_block["floor"], cfg.ambientcg_dir) or fin_block["floor"]
            f_mat, tw, th, urot = mat_factory.get_finish_material(f_spec, label_hint=f"{rid}_Floor")
        else:
            f_mat, tw, th, urot = mat_factory.get_default_room_floor(str(room.get("type") or "living"))
        y_floor = -0.001 if is_ext else 0.003
        floor_mesh = build_planar_room_surface(coords, y_floor, face_down=False, tile_w=tw, tile_h=th, uv_rot_deg=urot)
        _add_mesh_node(builder, f"{rid}__Floor", floor_mesh, f_mat, parent=room_fin_node)

        if is_ext:
            b_slab = build_extruded_slab(coords, -0.143, 0.14)
            _add_mesh_node(builder, f"{rid}_BalconySlab", b_slab, balc_slab_mat, parent=slab_group)

        # 5b. Interior Room Ceiling (facing downward, placed under Finishes/<room_id> so easy to hide)
        if not is_ext and cfg.include_roof:
            if fin_block.get("ceiling"):
                c_spec = hydrate_finish_spec_offline(fin_block["ceiling"], cfg.ambientcg_dir) or fin_block["ceiling"]
                c_mat, ctw, cth, crot = mat_factory.get_finish_material(c_spec, label_hint=f"{rid}_Ceiling")
            else:
                c_mat, ctw, cth, crot = mat_factory.get_default_ceiling()
            ceil_mesh = build_planar_room_surface(
                coords, wall_h - 0.002, face_down=True, tile_w=ctw, tile_h=cth, uv_rot_deg=crot
            )
            _add_mesh_node(builder, f"{rid}__Ceiling", ceil_mesh, c_mat, parent=room_fin_node)

        # 5c. Per-Room Interior Wall Cladding (default + per-wall_id accent overrides)
        walls_fin = fin_block.get("walls") if isinstance(fin_block.get("walls"), dict) else {}
        if walls_fin.get("default") or walls_fin.get("overrides"):
            wgeoms = rwg_map.get(rid)
            if not wgeoms:
                wgeoms = _synthesize_fallback_wall_geoms(scene_dict, rid)
            overrides = walls_fin.get("overrides") if isinstance(walls_fin.get("overrides"), dict) else {}
            default_w = walls_fin.get("default")
            for wg in wgeoms:
                wid_local = str(wg.get("wall_id") or "")
                raw_spec = overrides.get(wid_local) or default_w
                if not isinstance(raw_spec, dict):
                    continue
                h_spec = hydrate_finish_spec_offline(raw_spec, cfg.ambientcg_dir) or raw_spec
                w_mat, wtw, wth, wrot = mat_factory.get_finish_material(h_spec, label_hint=f"{rid}_{wid_local}")

                x0, y0 = float(wg["start_world"][0]), float(wg["start_world"][1])
                x1, y1 = float(wg["end_world"][0]), float(wg["end_world"][1])
                nx, ny = float(wg["inward_normal"][0]), float(wg["inward_normal"][1])
                angle = math.atan2(y1 - y0, x1 - x0)
                needs_mirror = (math.sin(angle) * nx + math.cos(angle) * (-ny)) < 0.0

                panel_mesh = build_wall_cladding_panel_local(
                    wg,
                    mirror_along_wall=needs_mirror,
                    tile_w=wtw,
                    tile_h=wth,
                    uv_rot_deg=wrot,
                )
                eps = 0.004
                if needs_mirror:
                    p_trans = [round(x1 + nx * eps, 5), 0.0, round(-(y1 + ny * eps), 5)]
                    p_rot = quat_from_axis_y(angle + math.pi)
                else:
                    p_trans = [round(x0 + nx * eps, 5), 0.0, round(-(y0 + ny * eps), 5)]
                    p_rot = quat_from_axis_y(angle)

                _add_mesh_node(
                    builder,
                    f"{rid}__Wall_{wid_local}",
                    panel_mesh,
                    w_mat,
                    parent=room_fin_node,
                    translation=p_trans,
                    rotation=p_rot,
                )
                cladding_count += 1

    # 6. Instanced 3D Furniture grouped under Furniture/<room_id>/<room_id>__<instance_id>
    merger = FurnitureGlbMerger(
        builder,
        base_dir=base_dir,
        furniture_tex_size=cfg.furniture_tex_size,
        glb_cache_dir=cfg.glb_cache_dir,
    )
    if furniture_node is not None:
        fallback_furn_mat = mat_factory.get_solid_material("furn_placeholder", "Furniture_Placeholder", "#94A3B8", roughness=0.75)
        room_furn_nodes: Dict[str, int] = {}
        for item in furniture:
            if not isinstance(item, dict):
                continue
            rid = str(item.get("room_id") or "unassigned")
            r_node = room_furn_nodes.get(rid)
            if r_node is None:
                r_node = builder.add_node(rid, parent=furniture_node)
                room_furn_nodes[rid] = r_node
            merger.add_furniture_instance(item, parent_node_idx=r_node, fallback_mat_idx=fallback_furn_mat)

    stats = {
        "num_rooms": len(scene_dict.get("rooms") or ()),
        "num_walls": len(walls_list),
        "num_openings": num_openings,
        "num_wall_cladding_panels": cladding_count,
        "num_furniture_instances": merger.instances_placed,
        "num_unique_furniture_assets": merger.unique_assets_loaded,
        "num_materials": len(builder.materials),
        "num_textures": len(builder.textures),
    }
    return builder, stats


def build_glb_bytes_from_session_state(
    *,
    scene_dict: Dict[str, Any],
    furniture: Sequence[Dict[str, Any]] = (),
    surface_finishes: Optional[Dict[str, Dict[str, Any]]] = None,
    room_wall_geometries: Optional[Dict[str, List[Dict[str, Any]]]] = None,
    config: Optional[GlbExportConfig] = None,
    base_dir: Optional[Path] = None,
) -> bytes:
    """Export an active `viewer_3d` in-memory session state directly into `.glb` bytes."""
    builder, _stats = build_gltf_scene(
        scene_dict=scene_dict,
        furniture=furniture,
        surface_finishes=surface_finishes,
        room_wall_geometries=room_wall_geometries,
        config=config,
        base_dir=base_dir,
    )
    return builder.to_glb_bytes()


def export_furnished_glb(
    input_path: Union[str, Path],
    output_path: Optional[Union[str, Path]] = None,
    *,
    furnished_path: Optional[Union[str, Path]] = None,
    config: Optional[GlbExportConfig] = None,
) -> GlbExportResult:
    """Load a `furnished_plan.json` (or raw floorplan JSON) and export `.glb` or `--unpacked` `.gltf`."""
    cfg = config if config is not None else GlbExportConfig()
    in_path = Path(input_path).resolve()
    if in_path.is_dir():
        cand = in_path / "furnished_plan.json"
        if not cand.is_file():
            raise FileNotFoundError(f"furnished_plan.json not found in {in_path}")
        in_path = cand
    if not in_path.is_file():
        raise FileNotFoundError(f"Input floorplan JSON not found: {in_path}")

    payload = json.loads(in_path.read_text(encoding="utf-8"))
    fp_payload: Optional[Dict[str, Any]] = None
    fp_dir = in_path.parent

    if is_furnished_plan_payload(payload) and not is_floorplan_json_payload(payload):
        raw_plan = furnished_plan_to_raw_floorplan(payload)
        fp_payload = payload
    elif is_floorplan_json_payload(payload):
        raw_plan = payload
        plan_id = str(payload.get("plan_id") or in_path.stem)
        disc = discover_furnished_plan_path(in_path, plan_id, explicit_path=furnished_path)
        if disc is not None and disc.is_file():
            loaded_fp = json.loads(disc.read_text(encoding="utf-8"))
            if is_furnished_plan_payload(loaded_fp):
                fp_payload = loaded_fp
                fp_dir = disc.parent
    else:
        raise ValueError(f"Unrecognized floorplan JSON format: {in_path.name}")

    plan_id = str(raw_plan.get("plan_id") or in_path.stem)
    scene_dict = synthesize_viewer_scene(raw_plan, config=cfg.viewer_config).to_dict()

    furniture: List[Dict[str, Any]] = []
    surface_finishes: Dict[str, Dict[str, Any]] = {}
    room_wall_geoms: Dict[str, List[Dict[str, Any]]] = {}

    if fp_payload is not None:
        furniture = [it for it in (fp_payload.get("furniture") or ()) if isinstance(it, dict)]
        raw_sf = fp_payload.get("surface_finishes")
        if isinstance(raw_sf, dict):
            for rid, fblock in raw_sf.items():
                if not isinstance(fblock, dict):
                    continue
                surface_finishes[str(rid)] = fblock
                if isinstance(fblock.get("wall_geometries"), list):
                    room_wall_geoms[str(rid)] = fblock["wall_geometries"]

        # Also pick up sidecar `<room_id>.finishes.json` & `<room_id>.json` wall geometries if present on disk
        for rm in fp_payload.get("rooms") or ():
            if not isinstance(rm, dict) or not rm.get("room_id"):
                continue
            rid = str(rm["room_id"])
            fin_file = fp_dir / f"{rid}.finishes.json"
            if fin_file.is_file():
                try:
                    sidecar_fin = json.loads(fin_file.read_text(encoding="utf-8"))
                    if isinstance(sidecar_fin, dict):
                        surface_finishes[rid] = sidecar_fin
                except Exception:
                    pass
            if rid not in room_wall_geoms:
                desc_file = fp_dir / str(rm.get("description_file") or f"{rid}.json")
                if desc_file.is_file():
                    try:
                        rp = json.loads(desc_file.read_text(encoding="utf-8"))
                        wo = rp.get("world_origin") or [0.0, 0.0]
                        wx0, wy0 = float(wo[0]), float(wo[1])
                        ceil_h = float(rp.get("ceiling_height_m", cfg.viewer_config.wall_height_m))
                        ops_by_w: Dict[str, List[Dict[str, Any]]] = {}
                        for d in rp.get("doors") or ():
                            wid = str(d.get("wall_id") or "")
                            if wid:
                                ops_by_w.setdefault(wid, []).append(
                                    {
                                        "id": str(d.get("id") or ""),
                                        "type": str(d.get("type") or "door"),
                                        "offset_start_m": float(d.get("offset_start_m", 0.0)),
                                        "offset_end_m": float(d.get("offset_end_m", 0.0)),
                                        "sill_z_m": 0.0,
                                        "height_m": float(d.get("height_m", cfg.viewer_config.door_height_m)),
                                    }
                                )
                        for w_op in rp.get("windows") or ():
                            wid = str(w_op.get("wall_id") or "")
                            if wid:
                                ops_by_w.setdefault(wid, []).append(
                                    {
                                        "id": str(w_op.get("id") or ""),
                                        "type": "window",
                                        "offset_start_m": float(w_op.get("offset_start_m", 0.0)),
                                        "offset_end_m": float(w_op.get("offset_end_m", 0.0)),
                                        "sill_z_m": float(w_op.get("sill_height_m", cfg.viewer_config.window_sill_m)),
                                        "height_m": float(w_op.get("window_height_m", cfg.viewer_config.window_height_m)),
                                    }
                                )
                        wlist: List[Dict[str, Any]] = []
                        for w in rp.get("walls") or ():
                            kind = str(w.get("kind") or "interior_wall")
                            if kind in ("open_passage", "balcony_railing"):
                                continue
                            wid = str(w.get("id") or "")
                            p0 = w.get("start") or [0.0, 0.0]
                            p1 = w.get("end") or [0.0, 0.0]
                            n_in = w.get("inward_normal") or [0.0, 1.0]
                            wlist.append(
                                {
                                    "wall_id": wid,
                                    "kind": kind,
                                    "length_m": float(w.get("length_m", 0.0)),
                                    "start_world": [float(p0[0]) + wx0, float(p0[1]) + wy0],
                                    "end_world": [float(p1[0]) + wx0, float(p1[1]) + wy0],
                                    "inward_normal": [float(n_in[0]), float(n_in[1])],
                                    "height_m": ceil_h,
                                    "openings": ops_by_w.get(wid, []),
                                }
                            )
                        if wlist:
                            room_wall_geoms[rid] = wlist
                    except Exception:
                        pass

    builder, stats = build_gltf_scene(
        scene_dict=scene_dict,
        furniture=furniture,
        surface_finishes=surface_finishes,
        room_wall_geometries=room_wall_geoms,
        config=cfg,
        base_dir=fp_dir,
    )

    if output_path is None:
        ext = ".gltf" if cfg.unpacked else ".glb"
        out_p = (fp_dir / f"{plan_id}{ext}").resolve()
    else:
        out_p = Path(output_path).resolve()

    extra_files: List[Path] = []
    if cfg.unpacked:
        gltf_path, bin_path, tex_paths = builder.write_unpacked_gltf(out_p)
        out_p = gltf_path
        extra_files = [bin_path] + tex_paths
        bytes_written = gltf_path.stat().st_size + sum(p.stat().st_size for p in extra_files if p.is_file())
    else:
        if out_p.suffix.lower() != ".glb":
            out_p = out_p.with_suffix(".glb")
        out_p = builder.write_glb(out_p)
        bytes_written = out_p.stat().st_size

    return GlbExportResult(
        plan_id=plan_id,
        output_path=out_p,
        unpacked=cfg.unpacked,
        bytes_written=bytes_written,
        extra_files=extra_files,
        **stats,
    )
