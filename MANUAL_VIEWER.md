# 3D Floorplan Viewer & Position Editor Manual (`viewer_3d`)

`viewer_3d` is a standalone, fast, 100% offline 3D floorplan viewer and position editor for ConDiffPlan inference outputs. It is completely decoupled from PyTorch, `condiffplan`, `ezdxf`, and `ifcopenshell`, and reads/writes the diffusion model's native `VectorFloorplan` JSON directly as its single source of truth.

## 1. Launching the Viewer

From inside `Code/`:

```bash
# Open a specific inference JSON (and allow switching to sibling JSONs in the same folder)
python view_3d.py outputs/inference/03_modern_3br_stepped.json

# Open the default inference output folder (Code/outputs/inference/)
python view_3d.py

# Launch on a custom port without auto-opening a browser tab
python view_3d.py outputs/inference/03_modern_3br_stepped.json --port 8765 --no-browser
```

Or via the installed entry point:

```bash
condiff-view Code/outputs/inference/03_modern_3br_stepped.json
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
| `--ext-wall` / `--int-wall` | `0.20` / `0.10` | Exterior / interior wall thickness in meters |
| `--door-height` | `2.10` | Door height in meters |
| `--window-sill` / `--window-height` | `0.90` / `1.20` | Window sill elevation and height in meters |
| `--railing-height` | `1.05` | Balcony guardrail height in meters |
| `--scale-factor` | `1.0` | Pre-scale factor from JSON coordinates to meters |

## 2. Editing Behavior

Only **wall, door, front door, and window positions** can be modified:

- **Walls (interior & exterior):** Click and drag perpendicularly along the wall's slide axis (`Y` for horizontal walls, `X` for vertical walls).
  - Underlying `rooms` and `boundary` polygon vertices update together to keep rooms watertight and preserve 90° corners.
  - Partial shared edges split cleanly into a 90° jog and simplify back automatically if aligned again.
  - Hosted doors/windows slide automatically with the wall, and movement clamps before any room collapses, overlaps, or clips an opening on a perpendicular wall.
  - Open-plan `adjacency`-only room pairs render without a partition wall, and free balcony outer edges render as low guardrails.
- **Doors, Front Doors & Windows:**
  - Drag along the host wall to reposition (clamped to wall ends and avoiding overlaps with sibling openings).
  - Drag close to another wall (within `0.55 m`) to snap and auto-rotate the opening onto that wall; `coords`, `coords_norm`, and `connected_rooms` update automatically in the JSON.

## 3. Controls & Keyboard Shortcuts

| Action | Control |
| :--- | :--- |
| Select & move wall / opening | Left-click & drag on element |
| Orbit camera (3D mode) | Left-click & drag on background |
| Pan camera | Right-click & drag (or Middle-click) |
| Zoom | Mouse wheel |
| Switch 2D Top-Down / 3D Orbit | `2` / `3` (or toolbar button) |
| Fit camera to floorplan | `R` (or `Fit` button) |
| Toggle `0.05 m` grid snap | `G` |
| Toggle room labels | `L` |
| Undo / Redo | `Ctrl+Z` / `Ctrl+Y` (or `Ctrl+Shift+Z`) |
| Save directly to source JSON | `Ctrl+S` (or `Save` button) |
| Save edited copy | `Save As` button |
| Deselect / cancel active drag | `Esc` |

## 4. Round-Trip Workflow with DXF & IFC

Because `viewer_3d` mutates the native `VectorFloorplan` JSON (`coords`, `num_corners`, `coords_norm`, and `connected_rooms`) directly, any saved file can be immediately passed to downstream exporters:

```bash
python export_dxf.py --input outputs/inference/03_modern_3br_stepped.json --output outputs/dxf/edited.dxf
python export_ifc.py --input outputs/inference/03_modern_3br_stepped.json --output outputs/ifc/edited.ifc
```
