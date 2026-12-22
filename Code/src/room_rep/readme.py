"""Generate per-plan `README.md` instructions for LLM interior furnishing agents."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

from room_rep.geometry import ExtractedPlanGeometry


def _format_plan_dir_arg(plan_dir: Optional[Path], plan_id: str) -> str:
    if plan_dir is None:
        return f"room_plans/{plan_id}"
    repo_root = Path(__file__).resolve().parents[3]
    try:
        return plan_dir.resolve().relative_to(repo_root).as_posix()
    except ValueError:
        return plan_dir.as_posix()


def _format_room_row(room_payload: Dict[str, Any], *, has_svg: bool) -> str:
    rid = str(room_payload["room_id"])
    rtype = str(room_payload.get("room_type") or "")
    role = str(room_payload.get("role") or "")
    area = float(room_payload.get("area_sqm") or 0.0)
    furnishable = bool(room_payload.get("furnishable", True))
    hint = str(room_payload.get("furnishing_hint") or "")
    bbox = room_payload.get("bounding_box_m") or {}
    dims = f"{float(bbox.get('width', 0.0)):.2f} x {float(bbox.get('height', 0.0)):.2f} m"

    read_files = f"`{rid}.json`, `{rid}.svg`" if has_svg else f"`{rid}.json`"
    out_file = f"`{rid}.furniture.json`" if furnishable else "*(leave unfurnished)*"
    furn_str = f"yes ({hint})" if furnishable else f"**NO** ({hint})"
    return f"| `{rid}` | {rtype} ({role}) | {area:.2f} m² ({dims}) | {furn_str} | {read_files} | {out_file} |"


def render_plan_readme(
    extracted: ExtractedPlanGeometry,
    *,
    render_room_svgs: bool = False,
    plan_dir: Optional[Path] = None,
) -> str:
    """Render a self-contained `README.md` guiding an LLM on furnishing an extracted floorplan."""
    manifest = extracted.manifest_payload
    plan_id = str(extracted.plan_id)
    plan_dir_arg = _format_plan_dir_arg(plan_dir, plan_id)
    geom_cfg = manifest.get("geometry_config") or {}
    net_area = float(manifest.get("total_net_area_sqm") or 0.0)
    balc_area = float(manifest.get("total_balcony_area_sqm") or 0.0)
    ceiling_h = float(geom_cfg.get("ceiling_height_m", 2.80))
    ext_wall = float(geom_cfg.get("ext_wall_m", 0.20))
    int_wall = float(geom_cfg.get("int_wall_m", 0.10))
    win_sill = float(geom_cfg.get("window_sill_m", 0.90))

    room_rows: List[str] = []
    for rm_entry in manifest.get("rooms") or ():
        rid = str(rm_entry["room_id"])
        rp = extracted.room_payloads.get(rid)
        if rp is not None:
            room_rows.append(_format_room_row(rp, has_svg=render_room_svgs))

    if not room_rows:
        for rp in extracted.room_payloads.values():
            room_rows.append(_format_room_row(rp, has_svg=render_room_svgs))

    rooms_table = "\n".join(room_rows)
    svg_note = (
        "- `<room_id>.svg` (read-only): Per-room local-grid visual reference diagrams.\n"
        if render_room_svgs
        else ""
    )

    return f"""# Floorplan Furnishing Instructions (`{plan_id}`)

This folder contains the extracted, normalized SI-meter geometry for floorplan **`{plan_id}`**
(net interior area: **{net_area:.2f} m²**, balcony area: **{balc_area:.2f} m²**, ceiling height:
**{ceiling_h:.2f} m**, exterior/interior walls: **{ext_wall:.2f} m / {int_wall:.2f} m**, default window sill: **{win_sill:.2f} m**).

Read this document completely before creating any files.

---

## Folder Inventory

Read-only geometry inputs:
- `plan_manifest.json` (read-only): Plan-wide metadata, global wall polygons, openings, and room list.
- `<room_id>.json` (read-only): Exact per-room metric geometry, walls, usable wall runs, doors, windows, and spatial helpers.
{svg_note}- `README.md` (read-only): These instructions.

Editable LLM outputs (create one per furnished room):
- `<room_id>.furniture.json`: Strict JSON placement file conforming to `Code/src/room_rep/schemas/furniture_placement.schema.json`.
- `<room_id>.finishes.json` *(optional)*: Hybrid wall (room default + per-`wall_id` accent walls), floor, and ceiling finishes conforming to `Code/src/room_rep/schemas/surface_finishes.schema.json`.

| Room ID | Type (Role) | Clear Area (BBox) | Furnishable | Read-Only Input | Expected Output |
| :--- | :--- | :--- | :--- | :--- | :--- |
{rooms_table}

---

## What You MUST Do

### 1. Inspect Every Room's Read-Only Geometry First
Read `plan_manifest.json` and each furnishable `<room_id>.json`{" (and `<room_id>.svg`)" if render_room_svgs else ""} before selecting furniture. Pay close attention to:
- **`boundary_polygon`** & **`bounding_box_m`**: Exact clear interior floor area in local meters.
- **`walls[]`**:
  - `id` (`W0`, `W1`, ...), `start`, `end`, `length_m`, `side`, `inward_normal`, and `kind` (`exterior_wall`, `interior_wall`, `party_wall`, `wet_wall`, `open_passage`, `balcony_railing`).
  - **`usable_wall_runs`**: Solid wall segments clear of doors and windows — fit wall-backed furniture within `[start_m, end_m]`.
  - **`under_window_runs`**: Segments under windows with `max_height_m` (sill height) suitable only for low furniture.
  - Prefer **`wet_wall`** walls for plumbed kitchen/bathroom fixtures when available.
- **`doors[]`**, **`open_passages[]`**, **`windows[]`**: Opening positions, swing directions, and window `sill_height_m`.
- **`spatial_helpers`**:
  - **`keep_clear_zones`**: Door swings, door approaches, and open-passage thresholds that MUST stay unobstructed.
  - **`circulation_corridors`**: Primary door-to-door walking paths (preserve clear walkability).
  - **`rectangular_subzones`**: Helpful sub-rectangles for decomposing L-shaped or irregular rooms.
- **`apartment_context`**: Overall bedroom/bathroom counts, whether a separate dining room exists, and connected rooms.

### 2. Query Real Furniture From the Catalogue (Never Invent IDs)
Every `catalogue_id` MUST come verbatim from the furniture catalogue database or a provided `catalogue.json`. Always pass dimension bounds (`max_width_m`, `max_depth_m`, `max_height_m`) derived from the room's `usable_wall_runs`, `under_window_runs`, and `bounding_box_m`.

- **Via CLI (PostgreSQL catalogue):**
  ```bash
  python Code/manage_furniture_db.py facets --room-type living
  python Code/manage_furniture_db.py search --room-type living --category sofa --query "modern fabric" --max-width 2.4 --max-depth 1.0 --json
  ```
- **Via LLM tool calls** (if tool-calling is enabled): `list_catalogue_facets`, `search_furniture`, and `get_furniture_items`.
- **Via static catalogue file** (if provided): inspect the JSON conforming to `catalogue.schema.json` and copy exact `catalogue_id` strings.

### 3. Follow the Exact Coordinate & Orientation Conventions
- **Units**: SI meters (`m`) everywhere.
- **Local Room Frame**: `[0.0, 0.0]` is the room's clear interior bounding-box min corner (`+X = East`, `+Y = North`).
- **Compass Heading (`rotation_deg`)** — direction of the item's canonical front face:
  - `0` = North (`+Y`), width along East-West, depth along South-North
  - `90` = East (`+X`)
  - `180` = South (`-Y`)
  - `270` = West (`-X`)
- **Prefer `wall_anchor`** for wall-backed furniture (sofas, beds, desks, wardrobes, counters, vanities, TV stands, wall cabinets): it deterministically snaps the back of the item flush to the wall (`gap_m: 0.0`) and automatically computes the inward-facing heading (`facing_flip: false`).
  - `offset_m` is measured along the wall from `wall.start` toward `wall.end`.
  - `anchor_point`: `"center"` (default), `"start"` (near edge at `offset_m`), or `"end"` (far edge at `offset_m`).
- **Use `center` + `rotation_deg`** only for freestanding items (rugs, coffee tables, dining tables/chairs, islands, floating seating, ceiling lights, `on_surface` items aligned to a freestanding parent).
- **Set the correct `placement_layer`**:
  - `"rug"` — rugs/carpets underneath floor furniture (do not collide with `"floor"` items).
  - `"floor"` — standard floor-standing furniture (default if omitted).
  - `"on_surface"` — items resting on top of another item (e.g., TV on a TV stand, lamp on a nightstand); set `"on_instance_id"` to the parent's `instance_id` so `z_m` is auto-derived from the parent's height.
  - `"wall_mounted"` — wall cabinets, mirrors, wall TVs, wall-hung fixtures, range hoods, radiators (set `z_m` explicitly if non-default, e.g., upper cabinets above base counters).
  - `"ceiling"` — overhead lighting/fixtures.

### 4. Write Strictly Valid `<room_id>.furniture.json` Files
Allowed keys are strictly enforced (`additionalProperties: false`):
- **Top level**: `room_id` (required), `placements` (required), `notes` (optional string).
- **Each placement**: `instance_id` (required, unique per room), `catalogue_id` (required), optional `placement_layer`, `on_instance_id`, `z_m` (`>= 0.0`), `label`, and **EXACTLY ONE** of:
  - `wall_anchor`: `{{ "wall_id", "offset_m", "anchor_point"?, "gap_m"?, "facing_flip"? }}`
  - `center`: `[x, y]` **AND** `rotation_deg`: `<degrees>`

Example `<room_id>.furniture.json`:
```json
{{
  "room_id": "living_0",
  "notes": "Seating group anchored on W0 with coffee table and rug in center.",
  "placements": [
    {{
      "instance_id": "rug_main",
      "catalogue_id": "EXACT_CATALOGUE_ID",
      "placement_layer": "rug",
      "center": [2.2, 2.0],
      "rotation_deg": 0
    }},
    {{
      "instance_id": "sofa_1",
      "catalogue_id": "EXACT_CATALOGUE_ID",
      "placement_layer": "floor",
      "wall_anchor": {{
        "wall_id": "W0",
        "offset_m": 2.2,
        "anchor_point": "center",
        "gap_m": 0.0,
        "facing_flip": false
      }}
    }},
    {{
      "instance_id": "tv_stand_1",
      "catalogue_id": "EXACT_CATALOGUE_ID",
      "placement_layer": "floor",
      "wall_anchor": {{
        "wall_id": "W2",
        "offset_m": 2.2
      }}
    }},
    {{
      "instance_id": "tv_1",
      "catalogue_id": "EXACT_CATALOGUE_ID",
      "placement_layer": "on_surface",
      "on_instance_id": "tv_stand_1",
      "wall_anchor": {{
        "wall_id": "W2",
        "offset_m": 2.2,
        "gap_m": 0.1
      }}
    }}
  ]
}}
```

### 5. Customize Wall, Floor & Ceiling Finishes with PBR Materials (`<room_id>.finishes.json`)
Create a separate `<room_id>.finishes.json` alongside `<room_id>.furniture.json` to design realistic room-wide walls, per-wall accent walls (`W0`, `W1`, ...), floors, and ceilings using the **Hybrid PBR** finish system:

1. **Real ambientCG PBR Materials (Preferred for textured surfaces)** — `"source": "ambientcg"`:
   - Over 1,100 real scanned PBR textures (albedo, normal, roughness, metalness) are indexed in PostgreSQL `surface_materials` across wood floors, tiles, marble, travertine, terrazzo, brick, concrete, painted plaster, wallpaper, fabric/acoustic walls, wood paneling, carpet, and more.
   - **Prefer ambientCG PBR materials** for floors (hardwood, tiles, marble, carpet, terrazzo), bathroom/kitchen walls (tiles, marble, plaster), and feature/accent walls (brick, stone, wood planks, wallpaper, fabric panels).
   - **Always query real `material_id`s** from the database first (never invent an ID):
     ```bash
     python Code/manage_furniture_db.py material-facets --surface wall
     python Code/manage_furniture_db.py search-materials --surface wall --room-type bedroom --query "warm beige painted plaster" --json
     python Code/manage_furniture_db.py search-materials --surface floor --room-type living --category wood_floor --query "warm oak" --json
     python Code/manage_furniture_db.py search-materials --surface wall --room-type bathroom --category tile --query "white marble" --json
     ```
     *(Or via LLM tools: `list_material_facets`, `search_surface_materials`, `get_surface_materials`.)*
   - Allowed keys for `"source": "ambientcg"`: `source`, `material_id` (required, e.g. `"acg:WoodFloor043"`), and optional `tint` (`#RRGGBB` color multiplier), `tile_scale_m` (meters per tile repeat, `(0, 10]`), `roughness_scale` (`[0.1, 2.0]`), `rotation_deg`.

2. **Built-in Procedural PBR Finishes (Best for exact custom colors & 2-color wallpapers)** — `"source": "procedural"`:
   - Allowed keys: `source`, `finish_type`, `color` (`#RRGGBB` hex), and optional `accent_color` (`#RRGGBB`), `sheen` (`"matte"|"eggshell"|"satin"|"semi_gloss"`), `roughness` (`[0.05, 1.0]`), `tile_scale_m`.
   - **Paints & Plasters**: `paint`, `limewash`, `venetian_plaster`
   - **Architectural Paneling**: `wood_slats`, `wainscoting`
   - **2-Color Patterned Wallpapers**: `wallpaper_stripes`, `wallpaper_herringbone`, `wallpaper_geometric`, `wallpaper_botanical`, `wallpaper_grasscloth`, `wallpaper_damask`, `wallpaper_terrazzo`

Example `<room_id>.finishes.json`:
```json
{{
  "room_id": "bedroom_0",
  "notes": "Warm linen plaster walls with a sage botanical wallpaper accent wall behind the headboard and real ambientCG oak flooring.",
  "walls": {{
    "default": {{
      "source": "ambientcg",
      "material_id": "acg:PaintedPlaster017",
      "tint": "#F4EFE6",
      "tile_scale_m": 1.6
    }},
    "overrides": {{
      "W2": {{
        "source": "procedural",
        "finish_type": "wallpaper_botanical",
        "color": "#DCE5DC",
        "accent_color": "#5E7B68",
        "tile_scale_m": 0.9
      }}
    }}
  }},
  "floor": {{
    "source": "ambientcg",
    "material_id": "acg:WoodFloor043",
    "tile_scale_m": 1.6
  }},
  "ceiling": {{
    "source": "procedural",
    "finish_type": "paint",
    "color": "#F8F6F1",
    "sheen": "matte"
  }}
}}
```

### 6. Satisfy All Validation Checks & Iterate Until Clean
After writing `<room_id>.furniture.json` files, run the assembler from the project root to validate and generate `validation_report.json`, `furnished_plan.json`, and `furnished.svg`:

```bash
# Using PostgreSQL catalogue database:
python Code/assemble_furnished.py --plan-dir "{plan_dir_arg}" --catalogue-db postgresql://resplan:resplan@localhost:5432/resplan_furniture --debug-overlays

# Or using a static catalogue JSON file:
python Code/assemble_furnished.py --plan-dir "{plan_dir_arg}" --catalogue path/to/catalogue.json --debug-overlays
```

Inspect `validation_report.json` (and `furnished.svg`) and fix every error (and warnings where practical) until `"passed": true` (`error_count == 0`):

| Severity | Code | Meaning |
| :--- | :--- | :--- |
| **ERROR** | `schema_error` / `finishes_schema_error` | Missing required fields, wrong types, unexpected keys, duplicate `instance_id`, mismatched `room_id`, or invalid `wall_anchor`/`center` or finish spec. |
| **ERROR** | `unknown_catalogue_id` / `unknown_surface_material_id` | `catalogue_id` or ambientCG `material_id` does not exist in the catalogue/DB. |
| **ERROR** | `invalid_wall_id` | `wall_anchor.wall_id` does not exist in this room's `walls[]`. |
| **ERROR** | `invalid_parent_instance` / `circular_parent_reference` | `on_instance_id` missing, self-referencing, or cyclic. |
| **ERROR** | `out_of_bounds` | Item footprint extends outside `boundary_polygon`. |
| **ERROR** | `surface_parent_overflow` | `on_surface` item overhangs its parent's footprint. |
| **ERROR** | `floor_overlap` | Two `"floor"` items intersect in XY. |
| **ERROR** | `wall_mounted_overlap` / `floor_wall_overlap` | Overlapping `"wall_mounted"` items, or `"floor"` item colliding with a protruding (`depth > 0.08 m`) `"wall_mounted"` item in both XY and Z. |
| **ERROR** | `door_swing_blocked` / `open_passage_blocked` | Floor item (or protruding wall-mounted item with `z_m < 2.10 m`) intrudes into `spatial_helpers.keep_clear_zones`. |
| Warning | `window_blocked_by_tall_item` | Item top (`z_m + height_m`) exceeds window `sill_height_m` directly in front of a window. |
| Warning | `circulation_obstructed` | Floor item blocks a door-to-door `circulation_corridors` path. |
| Warning | `front_clearance_blocked` | Another floor item intrudes into an item's `front_clearance_m` zone (coffee tables/ottomans in front of sofas/armchairs are exempt). |
| Warning | `wall_anchor_on_open_passage` | Item anchored to an `"open_passage"` edge (no solid wall). |
| Warning | `unexpected_room_type` / `unexpected_placement_layer` | Item's room type or placement layer disagrees with its catalogue metadata. |
| Warning | `non_furnishable_room_furnished` | Furniture placed in a room with `"furnishable": false`. |
| Warning | `missing_parent_instance` | `"on_surface"` item omitted both `on_instance_id` and `z_m`. |

---

## What You Are NOT Allowed To Do

1. **DO NOT modify, rename, or delete read-only plan files**: Never edit `plan_manifest.json`, `<room_id>.json`, `<room_id>.svg`, or this `README.md`. Your ONLY writable files in this directory are `<room_id>.furniture.json` and optional `<room_id>.finishes.json`.
2. **DO NOT hand-edit or fabricate assembler outputs**: Never manually create or tamper with `validation_report.json`, `furnished_plan.json`, or `furnished.svg`. Always generate them by running `Code/assemble_furnished.py`.
3. **DO NOT edit codebase source files, validators, schemas, tests, or database scripts**: Never weaken validation rules, change geometry extraction, or alter schema files to make a layout pass.
4. **DO NOT invent, guess, or modify `catalogue_id` / `material_id` values or item dimensions**: Every `catalogue_id` and `ambientcg` `material_id` must be copied verbatim from the PostgreSQL database or provided catalogue JSON.
5. **DO NOT use global/world coordinates in `<room_id>.furniture.json`**: All `center` coordinates and `wall_anchor` offsets MUST be in the room's local metric coordinate frame (`[0.0, 0.0]` at clear interior min corner), NEVER shifted by `world_origin`.
6. **DO NOT add extra JSON keys or violate strict schema rules**:
   - No extra keys anywhere (`additionalProperties: false`).
   - Never specify both `wall_anchor` and `center`/`rotation_deg` on the same placement.
   - Never specify `center` without `rotation_deg` (or `rotation_deg` without `center`).
   - Never duplicate `instance_id` within a room, pass booleans/NaN/Infinity for numbers, pass negative `z_m` or `gap_m`, or mismatch `room_id`.
7. **DO NOT place furniture outside `boundary_polygon` or overlapping other furniture**: Keep every footprint inside the clear room polygon, keep `"floor"` items strictly non-overlapping, and avoid XY+Z collisions involving `"wall_mounted"` items.
8. **DO NOT block doors, door swings, door approaches, or open passages**: Keep all `spatial_helpers.keep_clear_zones` completely clear of `"floor"` items and protruding `"wall_mounted"` fixtures below `2.10 m`.
9. **DO NOT furnish rooms marked `"furnishable": false`**: Leave non-furnishable rooms (such as stairs or tiny non-furnishable spaces) without a `<room_id>.furniture.json` file (or with `"placements": []`).
10. **DO NOT create invalid `on_surface` relationships**: Never overhang the parent item's footprint, reference a non-existent `on_instance_id`, reference self, or create circular parent chains.
11. **DO NOT anchor furniture to `"open_passage"` walls or block windows with tall items**: Use solid `usable_wall_runs` for tall pieces and reserve `under_window_runs` only for items with `z_m + height_m <= max_height_m`.
"""
