# CAD DXF Converter Manual

## 1. Install Dependencies

Full install (from project root):
```bash
pip install -r requirements.txt
```

CAD-only install:
```bash
pip install ezdxf shapely numpy
```

Enter `Code/`:
```bash
cd Code
```

## 2. Convert Floorplans to DXF

Convert a single floorplan JSON to DXF (meters):
```bash
python export_dxf.py --input outputs/inference/03_modern_3br_stepped.json --output outputs/dxf/03_modern_3br_stepped.dxf
```

Convert a single floorplan and render a `.preview.png`:
```bash
python export_dxf.py --input outputs/inference/03_modern_3br_stepped.json --output outputs/dxf/03_modern_3br_stepped.dxf --preview-png
```

Batch-convert a directory in millimeters:
```bash
python export_dxf.py --input outputs/inference --output-dir outputs/dxf --units mm --preview-png
```

Convert to feet with custom wall thicknesses and solid wall hatch:
```bash
python export_dxf.py --input outputs/inference/05_duplex_with_stair.json --output outputs/dxf/05_duplex_with_stair_ft.dxf --units ft --ext-wall 0.25 --int-wall 0.12 --hatch-pattern SOLID
```

## 3. Run Tests

```bash
pytest tests/test_cad_export.py -v
```
