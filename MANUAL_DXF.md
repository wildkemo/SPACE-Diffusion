# CAD DXF Converter Manual

Standalone, PyTorch-free module (`Code/src/cad_export/`) that converts generated floorplan `.json` or `.geojson` files into AutoCAD R2010 `.dxf` drawings for **AutoCAD, LibreCAD, QCAD, Rhino, FreeCAD, SketchUp, and Revit**.

## 1. Install Dependencies
Full project install (from project root):
```bash
pip install -r requirements.txt
```

Or CAD-only install without PyTorch:
```bash
pip install ezdxf shapely numpy
```

## 2. Enter `Code/`
```bash
cd Code
```

## 3. Convert Floorplans to DXF
Convert a single floorplan JSON to DXF (meters, default `0.20 m` exterior / `0.10 m` interior walls):
```bash
python export_dxf.py --input outputs/inference/03_modern_3br_stepped.json --output outputs/dxf/03_modern_3br_stepped.dxf
```

Convert a single floorplan and also render a `.preview.png` image:
```bash
python export_dxf.py --input outputs/inference/03_modern_3br_stepped.json --output outputs/dxf/03_modern_3br_stepped.dxf --preview-png
```

Batch-convert an entire directory in millimeters (automatically skips `summary.json`):
```bash
python export_dxf.py --input outputs/inference --output-dir outputs/dxf --units mm --preview-png
```

Convert to imperial feet with custom wall thicknesses and solid wall hatch:
```bash
python export_dxf.py --input outputs/inference/05_duplex_with_stair.json --output outputs/dxf/05_duplex_with_stair_ft.dxf --units ft --ext-wall 0.25 --int-wall 0.12 --hatch-pattern SOLID
```

Run CAD exporter tests only:
```bash
pytest tests/test_cad_export.py -v
```

## 4. Common Flags
- `--units m|cm|mm|ft` — CAD units and DXF `$INSUNITS` header (default `m`).
- `--ext-wall` / `--int-wall` — exterior / interior wall thickness in meters (defaults `0.20` / `0.10`).
- `--scale-factor` — pre-scale multiplier to convert non-meter coordinates to meters (default `1.0`).
- `--dxf-version` — DXF version (default `R2010`).
- `--hatch-pattern ANSI31|SOLID` — wall section hatch pattern (default `ANSI31`).
- `--no-wall-hatch`, `--no-dimensions`, `--no-room-boundaries`, `--no-labels`, `--no-title-block` — toggle optional CAD layers.
- `--preview-png` — save a `.preview.png` raster preview alongside each `.dxf`.

## 5. Generated CAD Layers
| Layer | Contents |
| --- | --- |
| `A-WALL-EXT` / `A-WALL-INT` | Double-line mitered exterior & interior walls cut cleanly at openings |
| `A-WALL-PATT` | Wall section hatch (`ANSI31` or `SOLID`) |
| `A-DOOR` / `A-DOOR-SWING` | Door jambs, door leaf panels, and inward 90° swing arcs |
| `A-GLAZ` | Window frames, sills, and twin glazing lines |
| `A-BALC` | Balcony slab outline and inner parapet/railing |
| `A-STAIR` | Stair treads, risers, centerline, and `UP` arrow |
| `A-AREA-OPEN` | Dashed divider for open-plan `adjacency` edges (no solid wall) |
| `A-AREA-BDRY` / `A-AREA-IDEN` | Closed room space polylines and room name + area labels |
| `A-DIMS` / `A-ANNO-TITL` | Exterior architectural dimensions and title / area summary |
