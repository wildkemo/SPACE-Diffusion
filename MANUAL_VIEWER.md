# 3D Floorplan Viewer & Smart Tweaker Manual (`viewer_3d`)

`viewer_3d` is a standalone, fast, 100% offline 3D floorplan viewer and intent-aware editor for ConDiffPlan inference outputs. It is completely decoupled from PyTorch, `condiffplan`, `ezdxf`, and `ifcopenshell`, and reads/writes the diffusion model's native `VectorFloorplan` JSON directly as its single source of truth.

It is designed for **effortless tweaking of AI-generated floorplans** — reshaping walls/corners/balconies, adding/resizing/flipping/deleting doors and windows, toggling open-plan partitions, and relabeling rooms — without feeling like CAD software.

## 1. Launching the Viewer

From inside `Code/`:

```bash
# Open a specific inference JSON (and allow switching to sibling JSONs in the same folder)
python view_3d.py outputs/inference/14_comprehensive_v2_townhouse.json

# Open the default inference output folder (Code/outputs/inference/)
python view_3d.py

# Launch on a custom port without auto-opening a browser tab
python view_3d.py outputs/inference/14_comprehensive_v2_townhouse.json --port 8765 --no-browser
```

Or via the installed entry point:

```bash
condiff-view Code/outputs/inference/14_comprehensive_v2_townhouse.json
```

### CLI Options

| Flag | Default | Description |
| :--- | :--- | :--- |
| `path` / `-i, --input` | `outputs/inference` | Floorplan `.json` file or folder of `.json` files |
| `--host` | `127.0.0.1` | Local HTTP bind address |
| `--port` | `8765` | Local HTTP port (auto-falls back if busy) |
| `--no-browser` | `false` | Do not auto-open the URL in your browser |
| `--respect-fixed` | `false` | Start with `is_fixed=true` elements locked |
| `--wall-height` | `2.80` | Wall height in meters |
| `--ext-wall` / `--int-wall` | `site` / `0.20` / `0.10` | Exterior / interior wall thickness in meters (auto-reads `site.wall_depth` from v2.0 JSONs) |
| `--door-height` | `2.10` | Door height in meters |
| `--window-sill` / `--window-height` | `0.90` / `1.20` | Window sill elevation and height in meters |
| `--railing-height` | `1.05` | Balcony guardrail height in meters |
| `--scale-factor` | `1.0` | Pre-scale factor from JSON coordinates to meters |

## 2. Intent-Aware Editing & Smart Magnetic Snapping

### Smart Magnetic Snapping (`Smart Snap`, hold `Alt` for free drag)
- **Flush / Collinear Walls:** Dragging a wall or corner within `0.18 m` of another parallel wall snaps cleanly flush with a green alignment laser (`Flush ✓`) and automatically removes stepped jogs.
- **Wall Centering & Cross-Room Opening Alignment:** Dragging a door or window magnetically snaps to the exact wall midpoint (`Centered ✓`) or aligns with opposite doors/windows across the room (`Aligned ✓`).
- **Architectural Width Detents:** Dragging an opening's side jamb handles snaps smoothly to standard architectural widths (`0.80 / 0.90 / 1.00 / 1.40 m` for doors; `0.80 / 1.20 / 1.60 / 2.00 m` for windows).
- **Live Elastic Previews:** Connected perpendicular walls stretch smoothly and room `m²` labels update live while dragging; committing on release runs the authoritative Python watertight validator.

### Reshaping & Tweaking Capabilities
- **Walls (interior & exterior):**
  - Drag perpendicularly to resize rooms while preserving watertight 90° geometry and `coords_norm`.
  - **Auto-yielding perpendicular openings:** Sliding a wall toward a door/window on a perpendicular wall gently nudges that opening along its wall when space allows instead of prematurely blocking the drag.
  - Contextual actions on click: **`+ Door`**, **`+ Window`**, and **`Open Up`** (for interior walls separating two rooms, converting to an open-plan `adjacency` passage).
- **Corners (2-Axis Reshape):** Hover near a wall intersection to reveal its glowing corner handle and drag in 2D to reshape both meeting walls atomically in one `Ctrl+Z` step.
- **Balcony Edges:** Drag any outer balcony guardrail outward or inward to resize balcony depth or width (snaps flush with exterior walls; enforces `>= 0.75 m` minimum usable depth).
- **Open-Plan Passages:** Click the dashed floor threshold between open-plan rooms to **`Close Wall`** or **`Close + Door`** in one click.
- **Doors, Front Doors & Windows:**
  - Drag along a wall to reposition, or drag within `0.55 m` of another wall to snap and auto-rotate onto it (`connected_rooms` updates automatically).
  - Drag the glowing blue **left/right jamb handles** in 3D to resize, or click quick width presets (`0.8m · 0.9m · 1.0m · 1.4m` / `0.8m · 1.2m · 1.6m · 2.0m`).
  - Use **`Center`** (`C`), **`Flip`** (`F`, persists `swing_sign` in JSON), or **`Delete`** (`Del`/`Backspace`).
- **Rooms:** Click any interior room floor (without dragging) to inspect its area/dimensions and switch its room type (`Living`, `Bedroom`, `Bathroom`, `Kitchen`, `Storage`, `Corridor`, `Foyer`, `Stair`).

## 3. Controls & Keyboard Shortcuts

| Action | Control |
| :--- | :--- |
| Move / reshape wall, corner, railing, or opening | Left-click & drag on element |
| Resize door / window width | Select opening, drag left/right blue jamb handles |
| Select room floor or open-plan seam | Single left-click (left-drag still orbits!) |
| Temporarily bypass smart snapping | Hold `Alt` while dragging |
| Orbit camera (3D mode) | Left-click & drag on background or floor |
| Pan camera | Right-click & drag (or Middle-click) |
| Zoom | Mouse wheel |
| Switch 2D Top-Down / 3D Orbit | `2` / `3` (or toolbar button) |
| Fit camera to floorplan | `R` (or `Fit` button) |
| Toggle Smart Snap | `G` |
| Toggle room labels | `L` |
| Center selected opening on host wall | `C` |
| Flip selected door swing | `F` |
| Delete selected opening | `Delete` / `Backspace` |
| Undo / Redo (up to 100 steps) | `Ctrl+Z` / `Ctrl+Y` (or `Ctrl+Shift+Z`) |
| Save directly to source JSON | `Ctrl+S` (or `Save` button) |
| Save edited copy | `Save As` button |
| Deselect / cancel active drag | `Esc` |

## 4. Round-Trip Workflow with DXF & IFC

Because `viewer_3d` mutates the native `VectorFloorplan` JSON (`coords`, `num_corners`, `coords_norm`, `connected_rooms`, `edges`, and optional `swing_sign`) directly, any saved file exports cleanly via downstream CAD/BIM exporters:

```bash
python export_dxf.py --input outputs/inference/14_comprehensive_v2_townhouse.json --output outputs/dxf/edited.dxf
python export_ifc.py --input outputs/inference/14_comprehensive_v2_townhouse.json --output outputs/ifc/edited.ifc
```
