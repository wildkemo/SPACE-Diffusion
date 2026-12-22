"""Pure NumPy + Shapely 3D architectural mesh primitives for `glb_export`.

Coordinate convention (matching `viewer_3d` and glTF 2.0 right-handed Y-up meters):
- Floorplan 2D `(x, y)` at elevation `h` -> 3D `(x, h, -y)`
- Metric UVs are baked directly into `TEXCOORD_0` (`u / tile_w`, `v / tile_h` + optional rotation)
  so tiling works identically in every 3ds Max version without needing `KHR_texture_transform`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import shapely
from shapely.geometry import Polygon


@dataclass
class MeshData:
    """Indexed triangle mesh in float32 ready for `GltfBuilder.add_trimesh_primitive`."""

    positions: np.ndarray  # (N, 3) float32
    normals: np.ndarray  # (N, 3) float32
    uvs: np.ndarray  # (N, 2) float32
    indices: np.ndarray  # (M, 3) uint32


def apply_uv_transform(
    uvs: np.ndarray,
    tile_w: float = 1.0,
    tile_h: float = 1.0,
    rotation_deg: float = 0.0,
) -> np.ndarray:
    """Scale metric UVs by `1/tile_w, 1/tile_h` and apply optional 2D UV rotation (degrees)."""
    out = np.asarray(uvs, dtype=np.float32).copy()
    if out.size == 0:
        return out
    tw = max(0.05, float(tile_w))
    th = max(0.05, float(tile_h))
    if abs(float(rotation_deg)) > 1e-4:
        rad = math.radians(float(rotation_deg))
        c, s = math.cos(rad), math.sin(rad)
        u = out[:, 0].copy()
        v = out[:, 1].copy()
        out[:, 0] = (u * c - v * s) / tw
        out[:, 1] = (u * s + v * c) / th
    else:
        out[:, 0] /= tw
        out[:, 1] /= th
    return out


def merge_meshes(parts: Sequence[Optional[MeshData]]) -> Optional[MeshData]:
    """Concatenate multiple `MeshData` objects sharing one material into a single draw call."""
    valid = [p for p in parts if p is not None and p.positions.shape[0] > 0 and p.indices.size > 0]
    if not valid:
        return None
    if len(valid) == 1:
        return valid[0]

    pos_list: List[np.ndarray] = []
    norm_list: List[np.ndarray] = []
    uv_list: List[np.ndarray] = []
    idx_list: List[np.ndarray] = []
    v_offset = 0
    for p in valid:
        pos_list.append(p.positions.astype(np.float32, copy=False))
        norm_list.append(p.normals.astype(np.float32, copy=False))
        uv_list.append(p.uvs.astype(np.float32, copy=False))
        idx_list.append(p.indices.astype(np.uint32, copy=False).reshape(-1, 3) + np.uint32(v_offset))
        v_offset += int(p.positions.shape[0])

    return MeshData(
        positions=np.vstack(pos_list),
        normals=np.vstack(norm_list),
        uvs=np.vstack(uv_list),
        indices=np.vstack(idx_list),
    )


def triangulate_polygon_2d(
    exterior: Sequence[Sequence[float]],
    holes: Sequence[Sequence[Sequence[float]]] = (),
) -> Tuple[np.ndarray, np.ndarray]:
    """Triangulate an arbitrary 2D polygon (possibly concave, with holes) using Shapely 2.x CDT.

    Returns `(xy_verts: (N, 2) float32, tri_indices: (T, 3) uint32)` with guaranteed CCW winding.
    """
    poly = Polygon(exterior, holes=holes)
    if not poly.is_valid:
        poly = poly.buffer(0)
    if poly.is_empty or poly.area < 1e-8:
        return np.zeros((0, 2), dtype=np.float32), np.zeros((0, 3), dtype=np.uint32)

    tri_coll = shapely.constrained_delaunay_triangles(poly)
    geoms = list(getattr(tri_coll, "geoms", [tri_coll]))

    vert_map: Dict[Tuple[float, float], int] = {}
    verts: List[Tuple[float, float]] = []
    tris: List[Tuple[int, int, int]] = []

    def _vid(x: float, y: float) -> int:
        key = (round(float(x), 6), round(float(y), 6))
        idx = vert_map.get(key)
        if idx is None:
            idx = len(verts)
            vert_map[key] = idx
            verts.append((float(x), float(y)))
        return idx

    for g in geoms:
        if g.is_empty or g.geom_type != "Polygon":
            continue
        ring = list(g.exterior.coords)
        if len(ring) < 4:
            continue
        (x0, y0), (x1, y1), (x2, y2) = ring[0][:2], ring[1][:2], ring[2][:2]
        area2 = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0)
        if abs(area2) < 1e-10:
            continue
        i0, i1, i2 = _vid(x0, y0), _vid(x1, y1), _vid(x2, y2)
        if area2 > 0:
            tris.append((i0, i1, i2))
        else:
            tris.append((i0, i2, i1))

    if not tris:
        return np.zeros((0, 2), dtype=np.float32), np.zeros((0, 3), dtype=np.uint32)
    return np.asarray(verts, dtype=np.float32), np.asarray(tris, dtype=np.uint32)


def build_planar_room_surface(
    coords: Sequence[Sequence[float]],
    y_elev: float,
    *,
    face_down: bool = False,
    tile_w: float = 1.0,
    tile_h: float = 1.0,
    uv_rot_deg: float = 0.0,
) -> Optional[MeshData]:
    """Build a horizontal floor (`face_down=False`, normal `+Y`) or ceiling (`face_down=True`, normal `-Y`)."""
    xy, tris = triangulate_polygon_2d(coords)
    if xy.shape[0] == 0 or tris.shape[0] == 0:
        return None

    # Floorplan (x, y) -> 3D (x, y_elev, -y)
    # Note: mapping (x, y) -> (x, y_elev, -y) preserves right-handed +Y normal for CCW 2D triangles!
    n = xy.shape[0]
    pos = np.empty((n, 3), dtype=np.float32)
    pos[:, 0] = xy[:, 0]
    pos[:, 1] = float(y_elev)
    pos[:, 2] = -xy[:, 1]

    norm = np.zeros((n, 3), dtype=np.float32)
    norm[:, 1] = -1.0 if face_down else 1.0

    # Flip triangle winding when facing downward so FrontSide renders cleanly from below
    idx = tris[:, [0, 2, 1]].copy() if face_down else tris.copy()
    uvs = apply_uv_transform(xy, tile_w=tile_w, tile_h=tile_h, rotation_deg=uv_rot_deg)
    return MeshData(positions=pos, normals=norm, uvs=uvs, indices=idx)


def build_extruded_slab(
    exterior: Sequence[Sequence[float]],
    y_bottom: float,
    height: float,
    *,
    holes: Sequence[Sequence[Sequence[float]]] = (),
    tile_m: float = 1.5,
) -> Optional[MeshData]:
    """Build a watertight vertical extrusion of a 2D floorplan polygon from `y_bottom` to `y_bottom + height`."""
    poly = Polygon(exterior, holes=holes)
    if not poly.is_valid:
        poly = poly.buffer(0)
    if poly.is_empty or poly.area < 1e-6 or height <= 1e-4:
        return None
    if poly.geom_type == "MultiPolygon":
        sub = [build_extruded_slab(list(p.exterior.coords), y_bottom, height, holes=[list(r.coords) for r in p.interiors], tile_m=tile_m) for p in poly.geoms]
        return merge_meshes(sub)

    ext_coords = list(poly.exterior.coords)[:-1]
    hole_rings = [list(r.coords)[:-1] for r in poly.interiors]
    xy, tris = triangulate_polygon_2d(ext_coords, holes=hole_rings)
    if xy.shape[0] == 0:
        return None

    y_top = float(y_bottom) + float(height)
    n = xy.shape[0]

    # Top cap (+Y)
    pos_top = np.column_stack([xy[:, 0], np.full(n, y_top, dtype=np.float32), -xy[:, 1]])
    norm_top = np.tile(np.array([0.0, 1.0, 0.0], dtype=np.float32), (n, 1))
    uv_top = apply_uv_transform(xy, tile_w=tile_m, tile_h=tile_m)
    top_mesh = MeshData(pos_top, norm_top, uv_top, tris.copy())

    # Bottom cap (-Y)
    pos_bot = np.column_stack([xy[:, 0], np.full(n, float(y_bottom), dtype=np.float32), -xy[:, 1]])
    norm_bot = np.tile(np.array([0.0, -1.0, 0.0], dtype=np.float32), (n, 1))
    bot_mesh = MeshData(pos_bot, norm_bot, uv_top.copy(), tris[:, [0, 2, 1]].copy())

    # Side walls around exterior (CCW) and holes (CW)
    side_parts: List[MeshData] = [top_mesh, bot_mesh]

    def _add_ring_sides(ring_pts: Sequence[Sequence[float]], want_ccw: bool) -> None:
        pts = [(float(p[0]), float(p[1])) for p in ring_pts]
        if len(pts) < 3:
            return
        area2 = sum(pts[i][0] * pts[(i + 1) % len(pts)][1] - pts[(i + 1) % len(pts)][0] * pts[i][1] for i in range(len(pts)))
        if (area2 < 0) == want_ccw:
            pts.reverse()
        s_pos: List[List[float]] = []
        s_norm: List[List[float]] = []
        s_uv: List[List[float]] = []
        s_idx: List[List[int]] = []
        for i in range(len(pts)):
            x0, y0 = pts[i]
            x1, y1 = pts[(i + 1) % len(pts)]
            dx, dy = x1 - x0, y1 - y0
            seg_len = math.hypot(dx, dy)
            if seg_len < 1e-6:
                continue
            # Outward 2D normal for CCW ring is (dy, -dx)/L -> 3D (dy/L, 0, dx/L)
            nx3, nz3 = dy / seg_len, dx / seg_len
            base = len(s_pos)
            s_pos.extend(
                [
                    [x0, float(y_bottom), -y0],
                    [x1, float(y_bottom), -y1],
                    [x1, y_top, -y1],
                    [x0, y_top, -y0],
                ]
            )
            s_norm.extend([[nx3, 0.0, nz3]] * 4)
            # glTF 2.0 V=0 is top of image, V=1 is bottom
            s_uv.extend([[0.0, float(height) / tile_m], [seg_len / tile_m, float(height) / tile_m], [seg_len / tile_m, 0.0], [0.0, 0.0]])
            s_idx.extend([[base, base + 1, base + 2], [base, base + 2, base + 3]])
        if s_idx:
            side_parts.append(
                MeshData(
                    np.asarray(s_pos, dtype=np.float32),
                    np.asarray(s_norm, dtype=np.float32),
                    np.asarray(s_uv, dtype=np.float32),
                    np.asarray(s_idx, dtype=np.uint32),
                )
            )

    _add_ring_sides(ext_coords, want_ccw=True)
    for hr in hole_rings:
        _add_ring_sides(hr, want_ccw=False)
    return merge_meshes(side_parts)


def build_2d_shape_with_openings(
    length: float,
    height: float,
    openings: Sequence[Dict[str, Any]],
) -> Tuple[List[Tuple[float, float]], List[List[Tuple[float, float]]]]:
    """Build a 2D wall face polygon `(exterior, holes)` in `(u_m, v_m)` with floor doors notched & windows as holes."""
    L = float(length)
    H = float(height)
    ops = sorted(openings, key=lambda o: float(o["a"]))
    floor_ops = [o for o in ops if float(o.get("sill_z", 0.0)) <= 0.015]
    hole_ops = [o for o in ops if float(o.get("sill_z", 0.0)) > 0.015]

    ext: List[Tuple[float, float]] = [(0.0, 0.0)]
    cursor = 0.0
    for op in floor_ops:
        oa, ob = float(op["a"]), float(op["b"])
        if ob <= cursor + 0.01 or oa >= L - 0.01:
            continue
        a = max(cursor + 0.004, min(oa, L - 0.02))
        b = min(ob, L - 0.004)
        if b - a < 0.02:
            continue
        top_y = min(float(op.get("height", 2.1)), H - 0.03)
        if top_y <= 0.05:
            continue
        ext.extend([(a, 0.0), (a, top_y), (b, top_y), (b, 0.0)])
        cursor = b
    ext.extend([(L, 0.0), (L, H), (0.0, H)])

    holes: List[List[Tuple[float, float]]] = []
    for op in hole_ops:
        a = max(0.01, min(float(op["a"]), L - 0.02))
        b = max(a + 0.02, min(float(op["b"]), L - 0.01))
        y0 = max(0.05, float(op.get("sill_z", 0.9)))
        y1 = min(H - 0.05, y0 + float(op.get("height", 1.2)))
        if b - a < 0.02 or y1 - y0 < 0.05:
            continue
        holes.append([(a, y0), (b, y0), (b, y1), (a, y1)])
    return ext, holes


def build_wall_extrusion_local(
    length: float,
    height: float,
    thickness: float,
    openings: Sequence[Dict[str, Any]],
    *,
    tile_m: float = 1.6,
) -> Optional[MeshData]:
    """Build a watertight 3D wall extrusion in wall-local coords: X=[0,L], Y=[0,H], Z=[-T/2,+T/2]."""
    L, H, T = float(length), float(height), float(thickness)
    if L < 0.03 or H < 0.05 or T < 0.01:
        return None

    norm_ops = [
        {
            "a": float(op["local_offset"]),
            "b": float(op["local_offset"]) + float(op["width"]),
            "sill_z": float(op.get("sill_z", 0.0)),
            "height": float(op.get("height", 2.1)),
        }
        for op in openings
    ]
    ext, holes = build_2d_shape_with_openings(L, H, norm_ops)
    xy, tris = triangulate_polygon_2d(ext, holes=holes)
    if xy.shape[0] == 0:
        return None

    half_t = 0.5 * T
    n = xy.shape[0]
    # glTF 2.0 V=0 is top of image (y=H -> v=0, y=0 -> v=H/tile_m)
    uv_in = np.column_stack([xy[:, 0], float(H) - xy[:, 1]]).astype(np.float32)
    uv_face = apply_uv_transform(uv_in, tile_w=tile_m, tile_h=tile_m)

    # +Z front face (CCW in XY -> normal +Z)
    pos_f = np.column_stack([xy[:, 0], xy[:, 1], np.full(n, +half_t, dtype=np.float32)])
    norm_f = np.tile(np.array([0.0, 0.0, 1.0], dtype=np.float32), (n, 1))
    front_mesh = MeshData(pos_f, norm_f, uv_face, tris.copy())

    # -Z back face (flipped winding -> normal -Z)
    pos_b = np.column_stack([xy[:, 0], xy[:, 1], np.full(n, -half_t, dtype=np.float32)])
    norm_b = np.tile(np.array([0.0, 0.0, -1.0], dtype=np.float32), (n, 1))
    back_mesh = MeshData(pos_b, norm_b, uv_face.copy(), tris[:, [0, 2, 1]].copy())

    parts: List[MeshData] = [front_mesh, back_mesh]

    def _add_extrusion_rim(ring_pts: Sequence[Tuple[float, float]], is_hole: bool) -> None:
        pts = list(ring_pts)
        area2 = sum(pts[i][0] * pts[(i + 1) % len(pts)][1] - pts[(i + 1) % len(pts)][0] * pts[i][1] for i in range(len(pts)))
        # Exterior must be CCW (area2 > 0), holes CW (area2 < 0) so outward rim normal is (dy, -dx, 0)
        if (area2 < 0 and not is_hole) or (area2 > 0 and is_hole):
            pts.reverse()
        s_pos: List[List[float]] = []
        s_norm: List[List[float]] = []
        s_uv: List[List[float]] = []
        s_idx: List[List[int]] = []
        for i in range(len(pts)):
            u0, v0 = pts[i]
            u1, v1 = pts[(i + 1) % len(pts)]
            du, dv = u1 - u0, v1 - v0
            seg = math.hypot(du, dv)
            if seg < 1e-6:
                continue
            nx, ny = dv / seg, -du / seg
            base = len(s_pos)
            # Quad from -half_t to +half_t with CCW winding along outward normal (nx, ny, 0)
            s_pos.extend(
                [
                    [u0, v0, +half_t],
                    [u0, v0, -half_t],
                    [u1, v1, -half_t],
                    [u1, v1, +half_t],
                ]
            )
            s_norm.extend([[nx, ny, 0.0]] * 4)
            s_uv.extend([[0.0, 0.0], [T / tile_m, 0.0], [T / tile_m, seg / tile_m], [0.0, seg / tile_m]])
            s_idx.extend([[base, base + 1, base + 2], [base, base + 2, base + 3]])
        if s_idx:
            parts.append(
                MeshData(
                    np.asarray(s_pos, dtype=np.float32),
                    np.asarray(s_norm, dtype=np.float32),
                    np.asarray(s_uv, dtype=np.float32),
                    np.asarray(s_idx, dtype=np.uint32),
                )
            )

    _add_extrusion_rim(ext, is_hole=False)
    for hr in holes:
        _add_extrusion_rim(hr, is_hole=True)
    return merge_meshes(parts)


def build_wall_cladding_panel_local(
    wall_geom: Dict[str, Any],
    *,
    mirror_along_wall: bool = False,
    tile_w: float = 1.0,
    tile_h: float = 1.0,
    uv_rot_deg: float = 0.0,
) -> Optional[MeshData]:
    """Build a single-sided interior wall cladding mesh in local XY (normal +Z) with exact opening cutouts."""
    x0, y0 = wall_geom["start_world"]
    x1, y1 = wall_geom["end_world"]
    L = math.hypot(float(x1) - float(x0), float(y1) - float(y0))
    H = float(wall_geom.get("height_m") or 2.8)
    if L < 0.04 or H < 0.1:
        return None

    norm_ops = []
    for op in wall_geom.get("openings") or ():
        s = float(op.get("offset_start_m", 0.0))
        e = float(op.get("offset_end_m", 0.0))
        a, b = (max(0.0, L - e), min(L, L - s)) if mirror_along_wall else (max(0.0, s), min(L, e))
        norm_ops.append(
            {
                "a": a,
                "b": b,
                "sill_z": float(op.get("sill_z_m", 0.0)),
                "height": float(op.get("height_m", 2.1)),
            }
        )
    ext, holes = build_2d_shape_with_openings(L, H, norm_ops)
    xy, tris = triangulate_polygon_2d(ext, holes=holes)
    if xy.shape[0] == 0:
        return None

    n = xy.shape[0]
    pos = np.column_stack([xy[:, 0], xy[:, 1], np.zeros(n, dtype=np.float32)])
    norm = np.tile(np.array([0.0, 0.0, 1.0], dtype=np.float32), (n, 1))
    # glTF 2.0 V=0 is top of image (y=H -> v=0, y=0 -> v=H/tile_h) so wallpapers/bricks render right-side-up
    uv_in = np.column_stack([xy[:, 0], float(H) - xy[:, 1]]).astype(np.float32)
    uvs = apply_uv_transform(uv_in, tile_w=tile_w, tile_h=tile_h, rotation_deg=uv_rot_deg)
    return MeshData(positions=pos, normals=norm, uvs=uvs, indices=tris)


def make_box_mesh(
    w: float,
    h: float,
    d: float,
    center: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    uv_tile_m: float = 1.0,
) -> MeshData:
    """Create an indexed 24-vertex box mesh with crisp per-face normals and metric UVs."""
    hw, hh, hd = 0.5 * float(w), 0.5 * float(h), 0.5 * float(d)
    cx, cy, cz = float(center[0]), float(center[1]), float(center[2])
    s = max(0.05, float(uv_tile_m))

    faces = [
        # +Z
        ([(-hw, -hh, +hd), (+hw, -hh, +hd), (+hw, +hh, +hd), (-hw, +hh, +hd)], (0, 0, 1), (w / s, h / s)),
        # -Z
        ([(+hw, -hh, -hd), (-hw, -hh, -hd), (-hw, +hh, -hd), (+hw, +hh, -hd)], (0, 0, -1), (w / s, h / s)),
        # +X
        ([(+hw, -hh, +hd), (+hw, -hh, -hd), (+hw, +hh, -hd), (+hw, +hh, +hd)], (1, 0, 0), (d / s, h / s)),
        # -X
        ([(-hw, -hh, -hd), (-hw, -hh, +hd), (-hw, +hh, +hd), (-hw, +hh, -hd)], (-1, 0, 0), (d / s, h / s)),
        # +Y
        ([(-hw, +hh, +hd), (+hw, +hh, +hd), (+hw, +hh, -hd), (-hw, +hh, -hd)], (0, 1, 0), (w / s, d / s)),
        # -Y
        ([(-hw, -hh, -hd), (+hw, -hh, -hd), (+hw, -hh, +hd), (-hw, -hh, +hd)], (0, -1, 0), (w / s, d / s)),
    ]
    pos: List[List[float]] = []
    norm: List[List[float]] = []
    uv: List[List[float]] = []
    idx: List[List[int]] = []
    for verts, nrm, (uw, vh) in faces:
        base = len(pos)
        for vx, vy, vz in verts:
            pos.append([vx + cx, vy + cy, vz + cz])
            norm.append([float(nrm[0]), float(nrm[1]), float(nrm[2])])
        # glTF 2.0 V=0 at top edge of each face, V=vh at bottom edge
        uv.extend([[0.0, vh], [uw, vh], [uw, 0.0], [0.0, 0.0]])
        idx.extend([[base, base + 1, base + 2], [base, base + 2, base + 3]])

    return MeshData(
        np.asarray(pos, dtype=np.float32),
        np.asarray(norm, dtype=np.float32),
        np.asarray(uv, dtype=np.float32),
        np.asarray(idx, dtype=np.uint32),
    )


def make_cylinder_mesh(
    radius: float,
    height: float,
    *,
    segments: int = 12,
    axis: str = "z",
    center: Tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> MeshData:
    """Create a closed cylinder along `'x'`, `'y'`, or `'z'` (used for door lever roses & necks)."""
    r = float(radius)
    hh = 0.5 * float(height)
    cx, cy, cz = float(center[0]), float(center[1]), float(center[2])
    segs = max(6, int(segments))

    def _orient(px: float, py: float, pz: float) -> Tuple[float, float, float]:
        # Proper right-handed 90-deg rotations (det = +1) so triangle winding never flips
        if axis == "z":
            return px, -pz, py
        if axis == "x":
            return py, -px, pz
        return px, py, pz

    pos: List[List[float]] = []
    norm: List[List[float]] = []
    uv: List[List[float]] = []
    idx: List[List[int]] = []

    # Side strip
    for i in range(segs):
        a0 = (i / segs) * 2.0 * math.pi
        a1 = ((i + 1) / segs) * 2.0 * math.pi
        c0, s0 = math.cos(a0), math.sin(a0)
        c1, s1 = math.cos(a1), math.sin(a1)
        base = len(pos)
        for px, py, pz, nx, ny, nz, u, v in (
            (r * c0, -hh, r * s0, c0, 0.0, s0, i / segs, 0.0),
            (r * c1, -hh, r * s1, c1, 0.0, s1, (i + 1) / segs, 0.0),
            (r * c1, +hh, r * s1, c1, 0.0, s1, (i + 1) / segs, 1.0),
            (r * c0, +hh, r * s0, c0, 0.0, s0, i / segs, 1.0),
        ):
            ox, oy, oz = _orient(px, py, pz)
            onx, ony, onz = _orient(nx, ny, nz)
            pos.append([ox + cx, oy + cy, oz + cz])
            norm.append([onx, ony, onz])
            uv.append([u, v])
        idx.extend([[base, base + 2, base + 1], [base, base + 3, base + 2]])

    # End caps
    for sign in (-1.0, 1.0):
        c_idx = len(pos)
        ox, oy, oz = _orient(0.0, sign * hh, 0.0)
        onx, ony, onz = _orient(0.0, sign, 0.0)
        pos.append([ox + cx, oy + cy, oz + cz])
        norm.append([onx, ony, onz])
        uv.append([0.5, 0.5])
        ring_start = len(pos)
        for i in range(segs):
            a = (i / segs) * 2.0 * math.pi
            ca, sa = math.cos(a), math.sin(a)
            px, py, pz = _orient(r * ca, sign * hh, r * sa)
            pos.append([px + cx, py + cy, pz + cz])
            norm.append([onx, ony, onz])
            uv.append([0.5 + 0.5 * ca, 0.5 + 0.5 * sa])
        for i in range(segs):
            n_i = (i + 1) % segs
            if sign > 0:
                idx.append([c_idx, ring_start + n_i, ring_start + i])
            else:
                idx.append([c_idx, ring_start + i, ring_start + n_i])

    return MeshData(
        np.asarray(pos, dtype=np.float32),
        np.asarray(norm, dtype=np.float32),
        np.asarray(uv, dtype=np.float32),
        np.asarray(idx, dtype=np.uint32),
    )
