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

## 3. Physically-Based Rendering, Baked GI & First-Person Walkthrough

### Rendering Stack (100% Offline)
- **WebGL 2.0 Baseline + Progressive WebGPU:** Powered by Three.js r187's unified `WebGPURenderer` (vendored locally), automatically enabling **WebGPU** where supported and falling back seamlessly to **WebGL 2.0** everywhere else. Check the active backend badge inside **`Render ▾`**.
- **Automatic Progressive Baked Global Illumination:** A background Web Worker automatically bakes 2-bounce indirect lighting, sky light entering windows, recessed ceiling downlights, and soft corner/crevice AO into a packed `uv1` lightmap atlas on load and right after edits finish. Click **`HQ Bake`** inside **`Render ▾`** for a 3× higher-sample walkthrough bake.
- **Procedural HDR Cloudscape IBL & 6 Cinematic Moods:** Starts in **Golden Hour** by default (`AgX` tone mapping for rich warm highlights without chalky white blowout). Choose **`Sunrise`**, **`Daylight`**, **`Golden`**, **`Sunset`**, **`Blue Hour`**, or **`Night`** inside **`Render ▾`** to switch the `1024×512` procedural backlit cloud sky, sun angle/color, Baked GI warmth, glowing indoor downlights, and evening city windows.
- **Procedural PBR Materials (`M`):** Switch instantly between **`Realistic PBR`** (warm honey/walnut oak planks, stone & travertine tiles with recessed grout, sandstone balcony pavers, warm alabaster walls + satin baseboards, walnut/oak paneled doors with brass-nickel handles, dark charcoal window frames & reflective glass) and **`Plan Colors`** for color-coded room editing.
- **Ambient Occlusion & Quality Tiers:** **`Low`** (direct render, 1024px sun shadows, SSAO off), **`Medium`** (half-res TSL GTAO + 1536px soft shadows), and **`High`** (full-res TSL GTAO + 2048px soft shadows) — auto-selected based on your GPU.

### 5th-Floor Urban Parkside Scenery & Human-Scale Walkthrough (`Walk` / Key `1`)
- **5th-Floor Urban Parkside View (`13.6 m` elevation):** The apartment sits permanently on the **5th floor** atop a matching 4-story limestone building podium overlooking a tree-lined boulevard, lush central park with a reflective pond and 160+ trees, staggered 3–8 story neighboring buildings (whose windows and boulevard street lamps automatically glow warm at Sunset, Blue Hour, and Night), distant skyline towers, and rolling horizon hills.
- **Mode-Aware Roof & Scenery:** In **Walk** mode, the roof/ceiling, recessed downlights, HDR cloud sky, and 5th-floor outdoor scenery turn ON automatically (balconies remain open to the sky). In **3D Orbit** mode, use **`Roof`** (`T`) and **`Scenery`** (`V`) to toggle them anytime while keeping default dollhouse editing clean.
- **Human Scale:** Eye height is normalized to **`1.65 m`** (standard adult height) with a smooth **`0.23 m`** wall/railing sliding collision radius so you walk cleanly through `0.80 m` bathroom doors and out onto balconies without clipping.
- **Game-Style Controls:** Press **`1`** (or click **`Walk`**), click the viewport for Pointer-Lock mouse look (or click-drag), move with **`WASD` / Arrow keys**, hold **`Shift`** to walk faster, and watch doors **auto-swing open** as you approach (or press **`E`** to manually open/close the nearest door). Press **`R`** to respawn at the entrance, or **`Esc` / `3`** to return to 3D Orbit editing.

## 4. Controls & Keyboard Shortcuts

| Action | Control |
| :--- | :--- |
| Switch First-Person Walk / 2D Top / 3D Orbit | `1` / `2` / `3` (or segmented toolbar buttons) |
| Toggle Ceiling & Roof in 3D Orbit | `T` (or `Roof` button) |
| Toggle 5th-Floor Outdoor Scenery in 3D Orbit | `V` (or `Scenery` button) |
| Toggle Realistic PBR / Plan Colors | `M` (or `Render ▾` popover) |
| Walk mode movement & sprint | `WASD` / Arrow keys + hold `Shift` |
| Walk mode mouse look & door toggle | Click viewport (Pointer Lock) + `E` for doors |
| Move / reshape wall, corner, railing, or opening | Left-click & drag on element (Orbit/2D) |
| Resize door / window width | Select opening, drag left/right blue jamb handles |
| Select room floor or open-plan seam | Single left-click (left-drag still orbits!) |
| Temporarily bypass smart snapping | Hold `Alt` while dragging |
| Orbit camera (3D mode) | Left-click & drag on background or floor |
| Pan camera | Right-click & drag (or Middle-click) |
| Zoom | Mouse wheel |
| Fit camera / Respawn in Walk mode | `R` (or `Fit` button) |
| Toggle Smart Snap | `G` |
| Toggle room labels | `L` |
| Center selected opening on host wall | `C` |
| Flip selected door swing | `F` |
| Delete selected opening | `Delete` / `Backspace` |
| Undo / Redo (up to 100 steps) | `Ctrl+Z` / `Ctrl+Y` (or `Ctrl+Shift+Z`) |
| Save directly to source JSON | `Ctrl+S` (or `Save` button) |
| Save edited copy | `Save As` button |
| Deselect / cancel active drag / release mouse | `Esc` |

## 5. Round-Trip Workflow with DXF & IFC

Because `viewer_3d` mutates the native `VectorFloorplan` JSON (`coords`, `num_corners`, `coords_norm`, `connected_rooms`, `edges`, and optional `swing_sign`) directly, any saved file exports cleanly via downstream CAD/BIM exporters:

```bash
python export_dxf.py --input outputs/inference/14_comprehensive_v2_townhouse.json --output outputs/dxf/edited.dxf
python export_ifc.py --input outputs/inference/14_comprehensive_v2_townhouse.json --output outputs/ifc/edited.ifc
```
