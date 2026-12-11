# BIM IFC4 Converter Manual

Standalone, PyTorch-free module (`Code/src/ifc_export/`) powered by **IfcOpenShell** that converts generated floorplan `.json` or `.geojson` files into LOD 300 **IFC4** BIM models for **Revit, ArchiCAD, Blender (Bonsai), FreeCAD, Solibri, BIMvision, and web IFC viewers**.

## 1. Install Dependencies
Full project install (from project root):
```bash
pip install -r requirements.txt
```

Or BIM-only install without PyTorch or `ezdxf`:
```bash
pip install ifcopenshell shapely numpy
```

## 2. Enter `Code/`
```bash
cd Code
```

## 3. Convert Floorplans to IFC4
Convert a single floorplan JSON to a 3D IFC4 model (default `2.80 m` walls, `0.20 m` slab, SI meters):
```bash
python export_ifc.py --input outputs/inference_v3/03_modern_3br_stepped.json --output outputs/ifc/03_modern_3br_stepped.ifc
```

Include a top ceiling/roof slab (enclosed 3D model):
```bash
python export_ifc.py --input outputs/inference_v3/03_modern_3br_stepped.json --output outputs/ifc/03_modern_3br_stepped_enclosed.ifc --include-ceiling
```

Batch-convert an entire inference directory in millimeters (automatically skips `summary.json`):
```bash
python export_ifc.py --input outputs/inference_v3 --output-dir outputs/ifc --units mm
```

Export an upper floor level at `3.00 m` elevation with taller ceilings (`3.00 m` walls, `2.20 m` doors):
```bash
python export_ifc.py --input outputs/inference_v3/03_modern_3br_stepped.json --output outputs/ifc/upper_floor.ifc --storey-name "First Floor" --elevation 3.0 --wall-height 3.0 --door-height 2.2
```

Run standalone IFC exporter & strict EXPRESS schema validation tests:
```bash
pytest tests/test_ifc_export.py -v
```

## 4. Common Flags
- `--units m|cm|mm|ft` — IFC project length units (default `m`).
- `--wall-height` — floor-to-ceiling height in meters (default `2.80`).
- `--slab-thickness` — floor, balcony, and ceiling slab thickness in meters (default `0.20`).
- `--ext-wall` / `--int-wall` — exterior and interior wall thickness in meters (defaults `0.20` / `0.10`).
- `--door-height` — door opening height in meters (default `2.10`).
- `--window-sill` / `--window-height` — window sill and height in meters (defaults `0.90` / `1.20`).
- `--railing-height` — balcony guardrail height in meters (default `1.05`).
- `--storey-name` / `--elevation` — `IfcBuildingStorey` name and elevation in meters (defaults `"Ground Floor"` / `0.0`).
- `--include-ceiling` — add an upper ceiling/roof `IfcSlab`.
- `--no-floor-finishes`, `--no-spaces`, `--no-space-boundaries`, `--no-railings`, `--no-stairs` — omit optional BIM elements.
- `--scale-factor` — pre-scale multiplier to convert non-meter input coordinates to meters (default `1.0`).

## 5. Generated IFC4 BIM Structure
| IFC4 Entity | Contents |
| --- | --- |
| `IfcProject` / `IfcSite` / `IfcBuilding` / `IfcBuildingStorey` / `IfcOwnerHistory` | Spatial containment hierarchy, units, and BIM authoring provenance |
| `IfcWallType` / `IfcSlabType` / `IfcCoveringType` / `IfcDoorType` / `IfcWindowType` / `IfcRailingType` / `IfcStairType` | Reusable BIM family types linked via `IfcRelDefinesByType` |
| `IfcMaterialLayerSet` + `IfcMaterialLayerSetUsage` | Multi-layer exterior wall (plaster/masonry/insulation/gypsum), interior partition, and slab assemblies |
| `IfcMaterialConstituentSet` + `IfcSurfaceStyleRendering` | Multi-material windows (Frame/Glazing/Sill) & doors (Frame/Panel/Hardware) with translucent glass shading |
| `IfcWall` + `IfcRelConnectsPathElements` | Zero-overlap per-segment walls (open-plan `adjacency` omitted), `Body` + `Axis`, corner/T-junction links, `Pset_WallCommon`, `Qto_WallBaseQuantities` |
| `IfcOpeningElement` / `IfcDoor` / `IfcWindow` | Hosted via `IfcRelVoidsElement` & `IfcRelFillsElement`; LOD 300 casings, handles, thresholds, protruding sills, double-panel mullions, `OperationType`/`PartitioningType`, and 2D `Plan/Annotation` swing arcs |
| `IfcSlab` / `IfcCovering` | Structural floor/balcony/ceiling slabs (`Qto_SlabBaseQuantities`) + per-room oak parquet, ceramic tile, and stone floor finishes |
| `IfcRailing` / `IfcStair` / `IfcStairFlight` | Balcony guardrails, 3D stepped stairs, and stair handrails (`Pset_RailingCommon`, `Pset_StairCommon`) |
| `IfcSpace` / `IfcZone` / `IfcRelSpaceBoundary` | Room 3D volumes (`Qto_SpaceBaseQuantities`), functional zones (`Public`, `Private`, `Wet`, `Outdoor`, `Circulation`), and 1st-level space boundaries |
