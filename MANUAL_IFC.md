# BIM IFC4 Converter Manual

## 1. Install Dependencies

Full install (from project root):
```bash
pip install -r requirements.txt
```

BIM-only install:
```bash
pip install ifcopenshell shapely numpy
```

Enter `Code/`:
```bash
cd Code
```

## 2. Convert Floorplans to IFC4

Convert a single floorplan JSON to IFC4 (meters):
```bash
python export_ifc.py --input outputs/inference/03_modern_3br_stepped.json --output outputs/ifc/03_modern_3br_stepped.ifc
```

Include a top ceiling/roof slab:
```bash
python export_ifc.py --input outputs/inference/03_modern_3br_stepped.json --output outputs/ifc/03_modern_3br_stepped_enclosed.ifc --include-ceiling
```

Batch-convert a directory in millimeters:
```bash
python export_ifc.py --input outputs/inference --output-dir outputs/ifc --units mm
```

Export an upper floor level with custom storey elevation and heights:
```bash
python export_ifc.py --input outputs/inference/03_modern_3br_stepped.json --output outputs/ifc/upper_floor.ifc --storey-name "First Floor" --elevation 3.0 --wall-height 3.0 --door-height 2.2
```

## 3. Run Tests

```bash
pytest tests/test_ifc_export.py -v
```
