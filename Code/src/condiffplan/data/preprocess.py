"""Convert raw ResPlan.pkl records into room-only FloorplanGraphs and cached tensor splits."""

from __future__ import annotations

import argparse
import collections
import gc
import json
import os
import pickle
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from shapely.geometry import LineString, MultiLineString, MultiPolygon, Polygon, box
from shapely.ops import unary_union
from shapely.validation import make_valid
from tqdm import tqdm

from condiffplan.config import DEFAULT_CORNER_COUNTS, ELEM_TYPES, ROOM_TYPES, DataConfig
from condiffplan.schema import (
    BoundarySpec,
    ConnectionEdge,
    CoordFrame,
    FloorplanGraph,
    RoomNode,
)


def _extract_polygons(geom: Any) -> List[Polygon]:
    """Extract non-empty Shapely Polygons from a Polygon/MultiPolygon/GeometryCollection."""
    if geom is None or getattr(geom, "is_empty", True):
        return []
    if isinstance(geom, Polygon):
        return [geom] if geom.area > 1e-3 else []
    if hasattr(geom, "geoms"):
        out: List[Polygon] = []
        for g in geom.geoms:
            out.extend(_extract_polygons(g))
        return out
    return []


def _signed_area(coords: np.ndarray) -> float:
    x = coords[:, 0]
    y = coords[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def _canonicalize_ccw(coords: np.ndarray) -> np.ndarray:
    """Remove near-duplicate consecutive vertices, enforce CCW winding, and start at min (y, x)."""
    pts = np.asarray(coords, dtype=np.float32)
    if len(pts) > 1 and np.linalg.norm(pts[0] - pts[-1]) < 1e-4:
        pts = pts[:-1]

    # Filter consecutive duplicates
    keep = [0]
    for i in range(1, len(pts)):
        if np.linalg.norm(pts[i] - pts[keep[-1]]) >= 1e-3:
            keep.append(i)
    if len(keep) > 1 and np.linalg.norm(pts[keep[-1]] - pts[keep[0]]) < 1e-3:
        keep.pop()
    pts = pts[keep]

    if len(pts) < 3:
        # Fallback tiny triangle/box around centroid
        c = pts.mean(axis=0) if len(pts) > 0 else np.zeros(2, dtype=np.float32)
        pts = np.array(
            [[c[0] - 1, c[1] - 1], [c[0] + 1, c[1] - 1], [c[0] + 1, c[1] + 1], [c[0] - 1, c[1] + 1]],
            dtype=np.float32,
        )

    # Enforce CCW (positive signed area)
    if _signed_area(pts) < 0.0:
        pts = pts[::-1].copy()

    # Circular shift so corner 0 is bottom-left: smallest (y, x)
    lex_idx = int(np.lexsort((pts[:, 0], pts[:, 1]))[0])
    pts = np.roll(pts, -lex_idx, axis=0)
    return pts.astype(np.float32)


def simplify_polygon_ccw(
    poly: Polygon,
    base_tol: float = 1.0,
    max_corners: int = 64,
    force_four_corners: bool = False,
) -> np.ndarray:
    """Simplify a Shapely Polygon with adaptive tolerance so vertex count <= max_corners."""
    if force_four_corners:
        rect = poly.minimum_rotated_rectangle
        if isinstance(rect, Polygon) and not rect.is_empty:
            rcoords = np.asarray(rect.exterior.coords[:-1], dtype=np.float32)
            if len(rcoords) == 4:
                return _canonicalize_ccw(rcoords)
        minx, miny, maxx, maxy = poly.bounds
        bpoly = box(minx, miny, max(maxx, minx + 0.5), max(maxy, miny + 0.5))
        return _canonicalize_ccw(np.asarray(bpoly.exterior.coords[:-1], dtype=np.float32))

    tol = float(base_tol)
    curr = poly if poly.is_valid else make_valid(poly)
    if isinstance(curr, MultiPolygon) and len(curr.geoms) > 0:
        curr = max(curr.geoms, key=lambda g: g.area)
    elif hasattr(curr, "geoms"):
        polys = [g for g in curr.geoms if isinstance(g, Polygon) and not g.is_empty]
        curr = max(polys, key=lambda g: g.area) if polys else poly

    for _ in range(10):
        sp = curr.simplify(tol, preserve_topology=True)
        if isinstance(sp, MultiPolygon) and len(sp.geoms) > 0:
            sp = max(sp.geoms, key=lambda g: g.area)
        if isinstance(sp, Polygon) and not sp.is_empty:
            raw_pts = np.asarray(sp.exterior.coords[:-1], dtype=np.float32)
            pts = _canonicalize_ccw(raw_pts)
            if len(pts) <= max_corners and Polygon(pts).is_valid:
                return pts
        tol *= 1.5

    # Final fallback: uniform vertex subsampling if still > max_corners
    raw_pts = np.asarray(curr.exterior.coords[:-1], dtype=np.float32)
    pts = _canonicalize_ccw(raw_pts)
    if len(pts) > max_corners:
        idx = np.linspace(0, len(pts) - 1, max_corners, dtype=int)
        pts = _canonicalize_ccw(pts[idx])
    return pts


def _contact_score(opening_poly: Polygon, room_poly: Polygon, buf: float) -> float:
    try:
        return float(opening_poly.boundary.intersection(room_poly.buffer(buf * 0.6)).length)
    except Exception:
        return 0.0


def _largest_valid_polygon(geom: Any, fallback: Polygon) -> Polygon:
    if geom is None or getattr(geom, "is_empty", True):
        return fallback
    g = geom if getattr(geom, "is_valid", False) else make_valid(geom)
    if isinstance(g, Polygon) and not g.is_empty:
        return g
    if hasattr(g, "geoms"):
        polys = [p for p in g.geoms if isinstance(p, Polygon) and not p.is_empty]
        if polys:
            return max(polys, key=lambda p: p.area)
    return fallback


def merge_interior_room_gaps(
    room_polys: Dict[str, Polygon],
    room_types: Dict[str, str],
    main_inner: Optional[Polygon],
    wall_depth: float = 4.0,
) -> Dict[str, Polygon]:
    """ConDiffPlan Stage-2 Gap Removal: expand interior rooms symmetrically to shared wall centerlines.

    In raw ResPlan, ~90% of adjacent interior room pairs are separated by a physical wall band
    (`wall_depth` ~ 2.4-6.8 px). Growing each interior room in two symmetric mitered half-steps
    clipped to `main_inner` (while blocking invasions into other rooms) merges interior wall gaps
    into clean shared walls (`x_A == x_B`) without introducing room overlaps. Balconies remain
    untouched outside `main_inner`.
    """
    if main_inner is None or main_inner.is_empty:
        return room_polys

    interior_ids = [rid for rid in room_polys if room_types.get(rid) != "balcony"]
    if len(interior_ids) <= 1:
        return room_polys

    inner_clean = _largest_valid_polygon(main_inner, main_inner)
    half_wd = max(float(wall_depth) * 0.55, 1.5)

    # Compact non-living rooms get priority first; living room (corridor/hub) absorbs irregular junctions
    order = sorted(
        interior_ids,
        key=lambda r: (1 if room_types.get(r) == "living" else 0, room_polys[r].area),
    )

    curr: Dict[str, Polygon] = {}
    for rid in interior_ids:
        p = _largest_valid_polygon(room_polys[rid], room_polys[rid])
        # Pre-simplify tiny near-zero segments to avoid miter-buffer numerical warnings
        p_s = _largest_valid_polygon(p.simplify(0.05, preserve_topology=True), p)
        curr[rid] = p_s

    for step_frac in (0.55, 0.55):
        step_d = half_wd * step_frac
        for rid in order:
            others = [curr[o] for o in interior_ids if o != rid]
            blockers = unary_union(others) if others else Polygon()
            try:
                grown = curr[rid].buffer(step_d, join_style=2, mitre_limit=2.0)
                if not grown.is_valid:
                    grown = make_valid(grown)
                grown = grown.intersection(inner_clean).difference(blockers)
            except Exception:
                continue
            cand = _largest_valid_polygon(grown, curr[rid])
            if cand.is_valid and not cand.is_empty and cand.area >= curr[rid].area * 0.95:
                curr[rid] = cand

    out = dict(room_polys)
    for rid in interior_ids:
        out[rid] = curr[rid]
    return out


def _polygon_solidity(poly: Polygon) -> float:
    if poly.is_empty or poly.area <= 1e-6:
        return 1.0
    hull_area = float(poly.convex_hull.area)
    return float(np.clip(poly.area / max(hull_area, 1e-6), 0.0, 1.0))


def decompose_living_circulation(
    room_polys: Dict[str, Polygon],
    room_types: Dict[str, str],
    split_parent_map: Dict[str, List[str]],
    extra_adj_pairs: List[Tuple[str, str]],
    fd_polys: Sequence[Polygon],
    plan_area: float,
    wall_depth: float,
    buf: float,
) -> None:
    """Decompose irregular ResPlan `living` polygons into `living` + `corridor` (+ `foyer`).

    ResPlan lacks dedicated corridor/foyer classes and merges private bedroom hallways and
    entry vestibules into a single sprawling `living` polygon (median 16 corners, solidity 0.69).
    Using morphological opening (`buffer(-r).buffer(+r)`), we cleanly separate the wide main
    social lounge (`living`) from narrow circulation arms (`corridor` serving bedrooms/baths
    and `foyer` at the front-door vestibule) without losing area or modifying compact rooms.
    """
    living_ids = [rid for rid, rtype in list(room_types.items()) if rtype == "living"]
    if not living_ids:
        return

    private_ids = [rid for rid, rt in room_types.items() if rt in ("bedroom", "bathroom")]
    bedroom_ids = [rid for rid, rt in room_types.items() if rt == "bedroom"]
    if len(private_ids) < 2 and not fd_polys:
        return

    fd_union = unary_union(list(fd_polys)).buffer(buf * 1.4) if fd_polys else Polygon()
    bed_bufs = {rid: room_polys[rid].buffer(buf * 1.4) for rid in bedroom_ids}
    priv_bufs = {rid: room_polys[rid].buffer(buf * 1.4) for rid in private_ids}

    corridor_idx = sum(1 for rt in room_types.values() if rt == "corridor")
    foyer_idx = sum(1 for rt in room_types.values() if rt == "foyer")

    for lid in living_ids:
        liv_poly = _largest_valid_polygon(room_polys[lid], room_polys[lid])
        orig_solidity = _polygon_solidity(liv_poly)
        # Compact, regular living rooms stay unsplit
        if orig_solidity >= 0.84 or liv_poly.area < 0.14 * plan_area:
            continue

        # Adaptive opening radius targeting narrow hallway/vestibule arms (~1.0-1.6m width)
        r_min = max(wall_depth * 1.6, 0.055 * np.sqrt(plan_area))
        r_max = 0.21 * np.sqrt(liv_poly.area)
        r = float(np.clip(0.095 * np.sqrt(plan_area), r_min, max(r_min, r_max)))

        try:
            liv_s = _largest_valid_polygon(liv_poly.simplify(0.05, preserve_topology=True), liv_poly)
            opened = liv_s.buffer(-r, join_style=2, mitre_limit=2.0).buffer(
                r, join_style=2, mitre_limit=2.0
            )
            opened = opened.intersection(liv_poly)
        except Exception:
            continue

        core_parts = _extract_polygons(opened)
        if not core_parts:
            continue
        core_parts.sort(key=lambda g: g.area, reverse=True)
        main_core = _largest_valid_polygon(core_parts[0], core_parts[0])

        area_frac = main_core.area / max(liv_poly.area, 1e-6)
        core_solidity = _polygon_solidity(main_core)
        if not (0.35 <= area_frac <= 0.88) or core_solidity < orig_solidity + 0.04:
            continue

        try:
            rem_geom = liv_poly.difference(main_core)
        except Exception:
            continue
        rem_parts = _extract_polygons(rem_geom)
        if not rem_parts:
            continue

        # Classify significant arms as `foyer` or `corridor`; absorb tiny stubs back cleanly
        kept_arms: List[Tuple[str, Polygon]] = []  # (arm_type, poly)
        absorb_back: List[Polygon] = []

        for arm in rem_parts:
            arm_clean = _largest_valid_polygon(arm, arm)
            if arm_clean.area < max(0.035 * liv_poly.area, 0.012 * plan_area):
                absorb_back.append(arm_clean)
                continue

            touches_fd = (not fd_union.is_empty) and arm_clean.intersects(fd_union)
            n_beds = sum(1 for bp in bed_bufs.values() if arm_clean.intersects(bp))
            n_priv = sum(1 for pp in priv_bufs.values() if arm_clean.intersects(pp))

            if touches_fd and n_beds == 0 and arm_clean.area <= 0.30 * liv_poly.area:
                kept_arms.append(("foyer", arm_clean))
            elif n_priv >= 2 or (n_beds >= 1 and arm_clean.area >= 0.04 * liv_poly.area):
                kept_arms.append(("corridor", arm_clean))
            else:
                absorb_back.append(arm_clean)

        if not kept_arms:
            continue

        # Re-absorb tiny leftover slivers into the adjacent main_core or arm with longest shared wall
        piece_polys: List[Polygon] = [main_core] + [p for _, p in kept_arms]
        piece_types: List[str] = ["living"] + [t for t, _ in kept_arms]

        for stub in absorb_back:
            best_i = 0
            best_len = -1.0
            for idx_p, pp in enumerate(piece_polys):
                try:
                    sh = pp.boundary.intersection(stub.boundary)
                    sl = float(sh.length) if not sh.is_empty else 0.0
                except Exception:
                    sl = 0.0
                if sl > best_len:
                    best_len = sl
                    best_i = idx_p
            try:
                merged = unary_union([piece_polys[best_i], stub])
                merged_clean = _largest_valid_polygon(merged, piece_polys[best_i])
                if merged_clean.is_valid and not merged_clean.is_empty:
                    piece_polys[best_i] = merged_clean
            except Exception:
                pass

        # Commit decomposed polygons & register parent mapping so raw graph edges rewire cleanly
        room_polys[lid] = piece_polys[0]
        new_sub_ids: List[str] = [lid]
        for arm_type, arm_poly in zip(piece_types[1:], piece_polys[1:]):
            if arm_type == "foyer":
                arm_id = f"foyer_{foyer_idx}"
                foyer_idx += 1
            else:
                arm_id = f"corridor_{corridor_idx}"
                corridor_idx += 1
            room_polys[arm_id] = arm_poly
            room_types[arm_id] = arm_type
            new_sub_ids.append(arm_id)
            extra_adj_pairs.append((lid, arm_id))

        # Connect any two arms that physically touch each other (e.g. foyer <-> corridor)
        for i in range(1, len(new_sub_ids)):
            for j in range(i + 1, len(new_sub_ids)):
                if room_polys[new_sub_ids[i]].distance(room_polys[new_sub_ids[j]]) <= buf * 0.6:
                    extra_adj_pairs.append((new_sub_ids[i], new_sub_ids[j]))

        # Update split_parent_map so raw ResPlan edges rewire to the closest piece (living / corridor / foyer)
        for orig_nid, sub_list in list(split_parent_map.items()):
            if lid in sub_list:
                split_parent_map[orig_nid] = list(dict.fromkeys(sub_list + new_sub_ids))


def infer_zones_and_roles(
    nodes: Sequence[RoomNode],
    edges: Sequence[ConnectionEdge],
) -> Tuple[Dict[str, str], Dict[str, str]]:
    """Deterministically infer architectural functional zone and sub-role for every room node."""
    node_by_id = {n.id: n for n in nodes}
    adj: Dict[str, List[Tuple[str, str]]] = collections.defaultdict(list)
    for e in edges:
        adj[e.source].append((e.target, e.type))
        adj[e.target].append((e.source, e.type))

    # Identify master bedroom (largest bedroom when >= 2 bedrooms, or connected to an ensuite bath)
    bedrooms = [n for n in nodes if n.type == "bedroom"]
    master_bed_id: Optional[str] = None
    if len(bedrooms) >= 2:
        master_bed_id = max(
            bedrooms,
            key=lambda n: float(n.target_area) if n.target_area is not None else 0.0,
        ).id
    elif len(bedrooms) == 1:
        master_bed_id = bedrooms[0].id

    zones: Dict[str, str] = {}
    roles: Dict[str, str] = {}

    for n in nodes:
        nbrs = adj.get(n.id, [])
        nbr_types = [node_by_id[nid].type for nid, _ in nbrs if nid in node_by_id]
        door_nbr_types = [
            node_by_id[nid].type
            for nid, et in nbrs
            if nid in node_by_id and et in ("via_door", "adjacency")
        ]

        # Zone inference (respect explicit user override if present)
        if n.zone is not None and n.zone != "none":
            z = n.zone
        elif n.type == "living":
            z = "public"
        elif n.type == "bedroom":
            z = "private"
        elif n.type in ("kitchen", "bathroom"):
            z = "service"
        elif n.type in ("corridor", "foyer", "stair"):
            z = "circulation"
        elif n.type == "balcony":
            z = "outdoor"
        elif n.type == "storage":
            z = "service" if (nbr_types and all(t == "kitchen" for t in nbr_types)) else "private"
        else:
            z = "none"
        zones[n.id] = z

        # Role inference (respect explicit user override if present)
        if n.role is not None and n.role != "none":
            r = n.role
        elif n.type == "bedroom":
            r = "master" if n.id == master_bed_id else "standard"
        elif n.type == "bathroom":
            n_bed_doors = sum(1 for t in door_nbr_types if t == "bedroom")
            has_pub_door = any(t in ("living", "foyer") for t in door_nbr_types)
            has_corr_door = any(t == "corridor" for t in door_nbr_types)
            if n_bed_doors == 1 and not has_pub_door and not has_corr_door:
                r = "ensuite"
            elif has_pub_door and n_bed_doors == 0 and not has_corr_door and (
                n.target_area is None or n.target_area <= 0.22
            ):
                r = "powder"
            else:
                r = "shared"
        else:
            r = "none"
        roles[n.id] = r

    return zones, roles


def compute_architectural_quality_score(
    room_polys: Dict[str, Polygon],
    room_types: Dict[str, str],
    edges: Sequence[ConnectionEdge],
    ext_win_by_room: Dict[str, List[np.ndarray]],
    fd_by_room: Dict[str, List[np.ndarray]],
    plan_span: float,
) -> float:
    """Score a floorplan in [0, 1] on 5 architectural criteria from professional critique.

    1. Regularity (0.25): solidity of living & kitchen polygons (furniture usability).
    2. Circulation hierarchy (0.25): presence of corridor/foyer & separation of bedrooms from living.
    3. Private-zone cohesion (0.20): spatial clustering of bedrooms & distance from front door.
    4. Plumbing efficiency (0.15): fraction of wet rooms sharing a wet wall.
    5. Daylight coverage (0.15): fraction of habitable rooms (living, bedroom) with exterior windows.
    """
    # 1. Living & kitchen regularity (solidity)
    reg_scores = [
        _polygon_solidity(room_polys[rid])
        for rid, rt in room_types.items()
        if rt in ("living", "kitchen") and rid in room_polys
    ]
    s_reg = float(np.mean(reg_scores)) if reg_scores else 0.75

    # 2. Circulation hierarchy
    bedrooms = [rid for rid, rt in room_types.items() if rt == "bedroom"]
    has_corridor = any(rt == "corridor" for rt in room_types.values())
    has_foyer = any(rt == "foyer" for rt in room_types.values())
    if len(bedrooms) >= 2:
        direct_liv_beds = 0
        for e in edges:
            ts = {room_types.get(e.source, ""), room_types.get(e.target, "")}
            if ts == {"living", "bedroom"}:
                direct_liv_beds += 1
        frac_isolated = 1.0 - min(direct_liv_beds / max(len(bedrooms), 1), 1.0)
        s_circ = float(np.clip(0.45 * frac_isolated + (0.35 if has_corridor else 0.0) + (0.20 if has_foyer else 0.0), 0.0, 1.0))
    else:
        s_circ = 0.85 if has_foyer else 0.70

    # 3. Private-zone contiguity & entrance privacy
    if len(bedrooms) >= 2:
        centroids = [np.array([room_polys[b].centroid.x, room_polys[b].centroid.y]) for b in bedrooms]
        dists = [
            float(np.linalg.norm(centroids[i] - centroids[j])) / max(plan_span, 1.0)
            for i in range(len(centroids))
            for j in range(i + 1, len(centroids))
        ]
        # Expected inter-bedroom distance grows naturally with bedroom count so 4BR+ plans
        # are not systematically penalized relative to compact 2BR plans.
        ideal_dist = min(0.25 + 0.05 * max(len(bedrooms) - 2, 0), 0.40)
        s_cluster = float(np.clip(1.0 - (float(np.mean(dists)) - ideal_dist) / 0.50, 0.0, 1.0))
    else:
        s_cluster = 0.80

    fd_pts = [arr.mean(axis=0) for arrs in fd_by_room.values() for arr in arrs]
    if fd_pts and bedrooms:
        fd_c = np.mean(fd_pts, axis=0)
        min_bed_d = min(
            float(np.linalg.norm(np.array([room_polys[b].centroid.x, room_polys[b].centroid.y]) - fd_c))
            / max(plan_span, 1.0)
            for b in bedrooms
        )
        s_entry = float(np.clip((min_bed_d - 0.15) / 0.35, 0.0, 1.0))
    else:
        s_entry = 0.75
    s_zoning = 0.65 * s_cluster + 0.35 * s_entry

    # 4. Plumbing efficiency (wet rooms sharing wet_wall / adjacent walls)
    wet_ids = {rid for rid, rt in room_types.items() if rt in ("bathroom", "kitchen")}
    if len(wet_ids) >= 2:
        wet_connected: set[str] = set()
        for e in edges:
            if e.source in wet_ids and e.target in wet_ids:
                wet_connected.add(e.source)
                wet_connected.add(e.target)
        s_plumb = float(len(wet_connected) / max(len(wet_ids), 1))
    else:
        s_plumb = 1.0

    # 5. Habitable room daylight coverage
    habitable = [rid for rid, rt in room_types.items() if rt in ("living", "bedroom")]
    if habitable:
        lit = sum(1 for rid in habitable if len(ext_win_by_room.get(rid, ())) > 0)
        s_day = float(lit / len(habitable))
    else:
        s_day = 1.0

    # 6. Minimum-dimension room & balcony usability (penalizes sliver balconies & pinched rooms)
    min_dim_fracs = {
        "living": 0.18,
        "bedroom": 0.15,
        "kitchen": 0.10,
        "bathroom": 0.08,
        "balcony": 0.085,
        "corridor": 0.065,
        "foyer": 0.07,
        "storage": 0.06,
        "stair": 0.07,
    }
    usability_scores: List[float] = []
    for rid, rt in room_types.items():
        poly = room_polys.get(rid)
        if poly is None or poly.is_empty:
            continue
        x1, y1, x2, y2 = poly.bounds
        min_d = min(x2 - x1, y2 - y1) / max(plan_span, 1.0)
        req_d = min_dim_fracs.get(rt, 0.07)
        usability_scores.append(float(np.clip(min_d / max(req_d, 1e-4), 0.0, 1.0)))
    s_usable = float(np.mean(usability_scores)) if usability_scores else 1.0

    score = (
        0.22 * s_reg
        + 0.22 * s_circ
        + 0.18 * s_zoning
        + 0.13 * s_plumb
        + 0.10 * s_day
        + 0.15 * s_usable
    )
    return float(np.clip(score, 0.05, 1.0))


def resplan_to_floorplan_graph(plan: Dict[str, Any], cfg: Optional[DataConfig] = None) -> FloorplanGraph:
    """Convert a raw ResPlan dictionary into a normalized, room-only FloorplanGraph."""
    if cfg is None:
        cfg = DataConfig()

    # Handle typo in ResPlan keys
    if "balacony" in plan and "balcony" not in plan:
        plan = dict(plan)
        plan["balcony"] = plan.pop("balacony")

    raw_graph = plan.get("graph")
    inner_polys = _extract_polygons(plan.get("inner"))
    main_inner = max(inner_polys, key=lambda g: g.area) if inner_polys else None

    if main_inner is not None:
        x1, y1, x2, y2 = main_inner.bounds
        plan_span = max(x2 - x1, y2 - y1, 1.0)
        plan_area = max(float(main_inner.area), 1.0)
    else:
        plan_span = 256.0
        plan_area = 256.0 * 256.0

    buf = max(plan_span * 0.01, float(plan.get("wall_depth") or 4.0) * 0.65, 1.0)

    # 1. Extract room polygons and build room table
    room_polys: Dict[str, Polygon] = {}
    room_types: Dict[str, str] = {}
    extra_adj_pairs: List[Tuple[str, str]] = []
    split_parent_map: Dict[str, List[str]] = {}

    if raw_graph is not None:
        for nid, ndata in raw_graph.nodes(data=True):
            ntype = str(ndata.get("type", ""))
            if ntype not in ROOM_TYPES:
                continue
            parts = _extract_polygons(ndata.get("geometry"))
            if not parts:
                continue
            parts.sort(key=lambda g: g.area, reverse=True)
            largest_area = parts[0].area
            kept = [parts[0]] + [p for p in parts[1:] if p.area >= 0.05 * largest_area]
            if len(kept) == 1:
                sid = str(nid)
                room_polys[sid] = kept[0]
                room_types[sid] = ntype
                split_parent_map[sid] = [sid]
            else:
                sub_ids: List[str] = []
                for k, part in enumerate(kept):
                    sid = f"{nid}_part{k}" if k > 0 else str(nid)
                    room_polys[sid] = part
                    room_types[sid] = ntype
                    sub_ids.append(sid)
                split_parent_map[str(nid)] = sub_ids
                for k in range(len(sub_ids) - 1):
                    extra_adj_pairs.append((sub_ids[k], sub_ids[k + 1]))

    # Fallback if graph had no valid rooms
    if not room_polys:
        for rtype in ROOM_TYPES:
            for idx, poly in enumerate(_extract_polygons(plan.get(rtype))):
                sid = f"{rtype}_{idx}"
                room_polys[sid] = poly
                room_types[sid] = rtype
                split_parent_map[sid] = [sid]

    # Extract front_door polygons early so circulation decomposition can identify entry foyers
    fd_geom_raw = plan.get("front_door")
    fd_polys = _extract_polygons(fd_geom_raw)
    if not fd_polys and fd_geom_raw is not None and not getattr(fd_geom_raw, "is_empty", True):
        # Rare ResPlan case where front_door is stored as a LineString / MultiLineString
        lines: List[LineString] = []
        if isinstance(fd_geom_raw, LineString):
            lines = [fd_geom_raw]
        elif isinstance(fd_geom_raw, MultiLineString):
            lines = [g for g in fd_geom_raw.geoms if isinstance(g, LineString) and not g.is_empty]
        elif hasattr(fd_geom_raw, "geoms"):
            lines = [g for g in fd_geom_raw.geoms if isinstance(g, LineString) and not g.is_empty]
        for ln in lines:
            fd_polys.extend(_extract_polygons(ln.buffer(max(buf * 0.3, 0.5), cap_style=2)))

    # 1b. Optional morphological circulation decomposition: split sprawling `living` -> `living` + `corridor` + `foyer`
    if cfg.decompose_circulation and room_polys:
        decompose_living_circulation(
            room_polys=room_polys,
            room_types=room_types,
            split_parent_map=split_parent_map,
            extra_adj_pairs=extra_adj_pairs,
            fd_polys=fd_polys,
            plan_area=plan_area,
            wall_depth=float(plan.get("wall_depth") or 4.0),
            buf=buf,
        )

    room_ids = list(room_polys.keys())
    room_bufs = {rid: room_polys[rid].buffer(buf) for rid in room_ids}

    # 2. Collect base room-to-room edges from plan["graph"]
    edge_table: Dict[Tuple[str, str], Dict[str, Any]] = {}

    def _add_or_merge_edge(u: str, v: str, etype: str) -> Tuple[str, str]:
        if u == v:
            return (u, v)
        key = (min(u, v), max(u, v))
        if etype not in ("via_door", "adjacency", "via_window", "wet_wall"):
            etype = "adjacency"
        if key not in edge_table:
            edge_table[key] = {"type": etype, "opening_polys": []}
        else:
            # Priority: via_door > via_window > adjacency > wet_wall
            priority = {"via_door": 4, "via_window": 3, "adjacency": 2, "wet_wall": 1}
            if priority.get(etype, 1) > priority.get(edge_table[key]["type"], 1):
                edge_table[key]["type"] = etype
        return key

    if raw_graph is not None:
        for u, v, edata in raw_graph.edges(data=True):
            su, sv = str(u), str(v)
            if su not in split_parent_map or sv not in split_parent_map:
                continue
            u_list = split_parent_map[su]
            v_list = split_parent_map[sv]
            # Pick closest sub-polygon pair if a MultiPolygon or decomposed living room was split
            best_pair = (u_list[0], v_list[0])
            if len(u_list) > 1 or len(v_list) > 1:
                best_d = float("inf")
                for uu in u_list:
                    for vv in v_list:
                        d = room_polys[uu].distance(room_polys[vv])
                        if d < best_d:
                            best_d = d
                            best_pair = (uu, vv)
            etype = str(edata.get("type", "adjacency"))
            if etype in ("via_opening", "fallback", "direct"):
                etype = "adjacency"
            _add_or_merge_edge(best_pair[0], best_pair[1], etype)

    for u, v in extra_adj_pairs:
        _add_or_merge_edge(u, v, "adjacency")

    # 3. Match front_door polygons to entry room(s)
    fd_by_room: Dict[str, List[np.ndarray]] = collections.defaultdict(list)
    for fd_poly in fd_polys:
        fd_coords = simplify_polygon_ccw(fd_poly, force_four_corners=True)
        touching = [rid for rid in room_ids if fd_poly.intersects(room_bufs[rid])]
        if not touching:
            # Nearest room fallback
            nearest = min(room_ids, key=lambda r: fd_poly.distance(room_polys[r]))
            touching = [nearest]
        else:
            touching.sort(
                key=lambda r: _contact_score(fd_poly, room_polys[r], buf),
                reverse=True,
            )
        fd_by_room[touching[0]].append(fd_coords)

    # 4. Match door polygons -> via_door edges
    for d_poly in _extract_polygons(plan.get("door")):
        d_coords = simplify_polygon_ccw(d_poly, force_four_corners=True)
        touching = [rid for rid in room_ids if d_poly.intersects(room_bufs[rid])]
        if len(touching) >= 2:
            scored = sorted(
                ((rid, _contact_score(d_poly, room_polys[rid], buf)) for rid in touching),
                key=lambda x: x[1],
                reverse=True,
            )
            r1, r2 = scored[0][0], scored[1][0]
            key = _add_or_merge_edge(r1, r2, "via_door")
            edge_table[key]["type"] = "via_door"
            edge_table[key]["opening_polys"].append(d_coords)

    # 5. Match window polygons -> via_window edges (2 rooms) or exterior windows (1 room)
    ext_win_by_room: Dict[str, List[np.ndarray]] = collections.defaultdict(list)
    for w_poly in _extract_polygons(plan.get("window")):
        w_coords = simplify_polygon_ccw(w_poly, force_four_corners=True)
        touching = [rid for rid in room_ids if w_poly.intersects(room_bufs[rid])]
        if not touching:
            nearest = min(room_ids, key=lambda r: w_poly.distance(room_polys[r]))
            ext_win_by_room[nearest].append(w_coords)
        elif len(touching) == 1:
            ext_win_by_room[touching[0]].append(w_coords)
        else:
            scored = sorted(
                ((rid, _contact_score(w_poly, room_polys[rid], buf)) for rid in touching),
                key=lambda x: x[1],
                reverse=True,
            )
            r1, r2 = scored[0][0], scored[1][0]
            # Only treat as via_window edge if second room has meaningful contact (e.g. room <-> balcony)
            if scored[1][1] >= 0.25 * max(scored[0][1], 1e-3):
                key = _add_or_merge_edge(r1, r2, "via_window")
                if edge_table[key]["type"] != "via_door":
                    edge_table[key]["type"] = "via_window"
                    edge_table[key]["opening_polys"].append(w_coords)
                elif not edge_table[key]["opening_polys"]:
                    # Raw ResPlan graph promoted an interior window to via_door with no door polygon:
                    # keep the real window geometry instead of leaving a phantom zero-coord door.
                    edge_table[key]["type"] = "via_window"
                    edge_table[key]["opening_polys"].append(w_coords)
                else:
                    ext_win_by_room[r1].append(w_coords)
            else:
                ext_win_by_room[r1].append(w_coords)

    # 5b. Extract shared plumbing `wet_wall` edges between adjacent wet rooms (bathroom/kitchen)
    # Note: Two wet rooms sharing a wall with no door/window (e.g. ResPlan 'adjacency') are a wet plumbing wall.
    if cfg.extract_wet_walls:
        wet_ids = [rid for rid in room_ids if room_types.get(rid) in ("bathroom", "kitchen")]
        wet_tol = max(float(plan.get("wall_depth") or 4.0) * 2.2, buf * 1.6)
        min_contact_len = 0.05 * plan_span
        for i in range(len(wet_ids)):
            for j in range(i + 1, len(wet_ids)):
                u, v = wet_ids[i], wet_ids[j]
                key = (min(u, v), max(u, v))
                existing = edge_table.get(key)
                if existing is not None:
                    if existing["type"] == "adjacency" and not existing["opening_polys"]:
                        existing["type"] = "wet_wall"
                    continue
                if room_polys[u].distance(room_polys[v]) <= wet_tol:
                    try:
                        contact = room_polys[u].boundary.intersection(room_polys[v].buffer(wet_tol))
                        clen = float(contact.length) if not contact.is_empty else 0.0
                    except Exception:
                        clen = 0.0
                    if clen >= min_contact_len:
                        _add_or_merge_edge(u, v, "wet_wall")

    # 6. Optional ConDiffPlan Stage-2 Gap Removal: merge interior wall gaps into shared walls
    geom_room_polys = room_polys
    if cfg.merge_wall_gaps and main_inner is not None:
        geom_room_polys = merge_interior_room_gaps(
            room_polys=room_polys,
            room_types=room_types,
            main_inner=main_inner,
            wall_depth=float(plan.get("wall_depth") or 4.0),
        )

    # 7. Simplify polygons and collect normalized coordinates
    bnd_coords = (
        simplify_polygon_ccw(
            main_inner,
            base_tol=cfg.simplify_tolerance,
            max_corners=cfg.max_corners_per_elem,
        )
        if main_inner is not None
        else None
    )

    all_point_arrays: List[np.ndarray] = []
    if bnd_coords is not None:
        all_point_arrays.append(bnd_coords)

    raw_nodes: List[RoomNode] = []
    for rid in room_ids:
        rcoords = simplify_polygon_ccw(
            geom_room_polys[rid],
            base_tol=cfg.simplify_tolerance,
            max_corners=cfg.max_corners_per_elem,
        )
        all_point_arrays.append(rcoords)
        fd_list = fd_by_room.get(rid)
        if fd_list:
            all_point_arrays.extend(fd_list)
        ew_list = ext_win_by_room.get(rid)
        if ew_list:
            all_point_arrays.extend(ew_list)

        norm_area = float(np.clip(np.sqrt(geom_room_polys[rid].area / plan_area), 0.01, 1.0))
        raw_nodes.append(
            RoomNode(
                id=rid,
                type=room_types[rid],
                num_corners=int(rcoords.shape[0]),
                is_fixed=False,
                coords=rcoords,
                target_area=norm_area,
                has_front_door=bool(fd_list),
                num_exterior_windows=len(ew_list) if ew_list else 0,
                front_door_coords=fd_list if fd_list else None,
                exterior_window_coords=ew_list if ew_list else None,
            )
        )

    raw_edges: List[ConnectionEdge] = []
    for (u, v), ed in sorted(edge_table.items()):
        op_list: List[np.ndarray] = ed["opening_polys"]
        etype = ed["type"]
        if etype in ("via_door", "via_window") and not op_list:
            # Never emit a via_door/via_window edge with no matched opening polygon:
            # otherwise training synthesizes an all-zero [0, 0] dummy opening.
            # Downgrade to adjacency to preserve the room-to-room graph connection cleanly.
            etype = "adjacency"
        if op_list:
            all_point_arrays.extend(op_list)
        raw_edges.append(
            ConnectionEdge(
                source=u,
                target=v,
                type=etype,
                count=max(1, len(op_list)),
                opening_coords=op_list if op_list else None,
                is_fixed=False,
            )
        )

    # 7b. Infer architectural functional zones, bathroom/bedroom roles, and plan quality score
    inferred_zones, inferred_roles = infer_zones_and_roles(raw_nodes, raw_edges)
    for n in raw_nodes:
        n.zone = inferred_zones.get(n.id, "none")
        n.role = inferred_roles.get(n.id, "none")

    arch_score = compute_architectural_quality_score(
        room_polys=geom_room_polys,
        room_types=room_types,
        edges=raw_edges,
        ext_win_by_room=ext_win_by_room,
        fd_by_room=fd_by_room,
        plan_span=plan_span,
    )

    # 8. Compute per-plan aspect-preserving CoordFrame and return normalized FloorplanGraph
    all_pts = np.concatenate(all_point_arrays, axis=0)
    coord_frame = CoordFrame.from_point_cloud(all_pts, margin=cfg.norm_margin)

    raw_graph_obj = FloorplanGraph(
        nodes=raw_nodes,
        edges=raw_edges,
        boundary=BoundarySpec(
            coords=bnd_coords,
            num_corners=int(bnd_coords.shape[0]) if bnd_coords is not None else None,
            is_fixed=False,
        )
        if bnd_coords is not None
        else None,
        coord_frame=coord_frame,
        coords_are_normalized=False,
        plan_id=plan.get("id"),
        quality_score=arch_score,
    )
    return raw_graph_obj.normalized_copy()


def _accumulate_corner_stats(
    counts: Dict[str, collections.Counter],
    g: FloorplanGraph,
) -> None:
    if g.boundary is not None and g.boundary.num_corners is not None:
        counts["boundary"][int(g.boundary.num_corners)] += 1
    for n in g.nodes:
        if n.num_corners is not None:
            counts[n.type][int(n.num_corners)] += 1
        if n.has_front_door:
            counts["front_door"][4] += 1
        if n.num_exterior_windows > 0:
            counts["window"][4] += n.num_exterior_windows
    for e in g.edges:
        if e.type == "via_door":
            counts["door"][4] += e.count
        elif e.type == "via_window":
            counts["window"][4] += e.count


def _finalize_corner_stats(counts: Dict[str, collections.Counter]) -> Dict[str, Dict[int, int]]:
    result: Dict[str, Dict[int, int]] = {}
    for t in ELEM_TYPES:
        if counts[t]:
            result[t] = {int(k): int(v) for k, v in sorted(counts[t].items())}
        else:
            result[t] = {DEFAULT_CORNER_COUNTS[t]: 1}
    return result


def compute_corner_stats(graphs: Sequence[FloorplanGraph]) -> Dict[str, Dict[int, int]]:
    """Compute empirical corner-count frequency distribution per element type."""
    counts: Dict[str, collections.Counter] = {t: collections.Counter() for t in ELEM_TYPES}
    for g in graphs:
        _accumulate_corner_stats(counts, g)
    return _finalize_corner_stats(counts)


def _atomic_torch_save(obj: Any, path: Path) -> None:
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp_path)
    os.replace(tmp_path, path)


def preprocess_resplan_splits(
    cfg: Optional[DataConfig] = None,
    limit_per_split: Optional[int] = None,
    show_progress: bool = True,
) -> Dict[str, Path]:
    """Preprocess ResPlan.pkl according to split.json and save cached .pt split files."""
    if cfg is None:
        cfg = DataConfig()

    cache_dir = Path(cfg.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    with open(cfg.split_path, "r") as f:
        splits: Dict[str, List[int]] = json.load(f)

    data_path = Path(cfg.data_path)
    if show_progress and data_path.exists():
        size_mb = data_path.stat().st_size / (1024 ** 2)
        print(f"Loading {data_path.name} ({size_mb:.1f} MB) from disk...", flush=True)

    with open(data_path, "rb") as f:
        raw_plans: List[Dict[str, Any]] = pickle.load(f)

    plan_by_id: Dict[int, Dict[str, Any]] = {int(p["id"]): p for p in raw_plans}
    del raw_plans
    gc.collect()

    saved_paths: Dict[str, Path] = {}
    train_corner_counts: Dict[str, collections.Counter] = {t: collections.Counter() for t in ELEM_TYPES}

    split_names = ["train", "val", "test"]
    if cfg.include_augmented_split and "augmented" in splits:
        split_names.append("augmented")

    for sname in split_names:
        ids = splits.get(sname, [])
        if limit_per_split is not None:
            ids = ids[:limit_per_split]

        serialized_graphs: List[Dict[str, Any]] = []
        iterator = tqdm(ids, desc=f"Preprocessing {sname}") if show_progress else ids
        for pid in iterator:
            plan = plan_by_id.get(int(pid))
            if plan is None:
                continue
            fg = resplan_to_floorplan_graph(plan, cfg=cfg)
            serialized_graphs.append(fg.to_dict())
            if sname == "train":
                _accumulate_corner_stats(train_corner_counts, fg)

        out_path = cache_dir / f"{sname}.pt"
        if show_progress:
            print(f"Saving {out_path} ({len(serialized_graphs):,} plans)...", flush=True)
        _atomic_torch_save(serialized_graphs, out_path)
        saved_paths[sname] = out_path
        del serialized_graphs
        gc.collect()

    del plan_by_id
    gc.collect()

    # Save empirical corner count distribution
    corner_stats = _finalize_corner_stats(train_corner_counts)
    stats_path = cache_dir / "corner_stats.json"
    with open(stats_path, "w") as f:
        json.dump(corner_stats, f, indent=2)
    saved_paths["corner_stats"] = stats_path

    return saved_paths


def main() -> None:
    parser = argparse.ArgumentParser(description="Preprocess ResPlan.pkl for ConDiffPlan training.")
    parser.add_argument("--data", type=str, default="../Dataset/ResPlan.pkl", help="Path to ResPlan.pkl")
    parser.add_argument("--split", type=str, default="../Dataset/split.json", help="Path to split.json")
    parser.add_argument("--cache-dir", type=str, default="data_cache", help="Output cache directory")
    parser.add_argument("--tol", type=float, default=1.0, help="Base Shapely simplify tolerance")
    parser.add_argument("--limit", type=int, default=None, help="Optional limit per split for quick runs")
    parser.add_argument("--include-augmented", action="store_true", help="Also preprocess augmented split")
    parser.add_argument(
        "--no-merge-wall-gaps",
        action="store_true",
        help="Disable Stage-2 wall-gap removal (keep raw ResPlan interior wall gaps)",
    )
    args = parser.parse_args()

    cfg = DataConfig(
        data_path=args.data,
        split_path=args.split,
        cache_dir=args.cache_dir,
        simplify_tolerance=args.tol,
        include_augmented_split=args.include_augmented,
        merge_wall_gaps=not args.no_merge_wall_gaps,
    )
    paths = preprocess_resplan_splits(cfg=cfg, limit_per_split=args.limit, show_progress=True)
    for k, p in paths.items():
        print(f"Saved {k}: {p}")


if __name__ == "__main__":
    main()
