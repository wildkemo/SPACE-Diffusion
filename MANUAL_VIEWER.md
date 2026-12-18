# 3D Floorplan Viewer Manual

## 1. Enter `Code/`

```bash
cd Code
```

## 2. Launch the Viewer

Open a specific floorplan JSON:
```bash
python view_3d.py outputs/inference/14_comprehensive_v2_townhouse.json
```

Open the default inference output folder (`Code/outputs/inference/`):
```bash
python view_3d.py
```

Launch on a custom port without opening a browser tab:
```bash
python view_3d.py outputs/inference/14_comprehensive_v2_townhouse.json --port 8765 --no-browser
```

Launch with custom architectural heights and wall thicknesses (meters):
```bash
python view_3d.py outputs/inference/14_comprehensive_v2_townhouse.json --wall-height 3.0 --ext-wall 0.22 --int-wall 0.12 --door-height 2.2
```

Launch via installed entry point (from project root):
```bash
condiff-view Code/outputs/inference/14_comprehensive_v2_townhouse.json
```

## 3. Export Edited Floorplans

```bash
python export_dxf.py --input outputs/inference/14_comprehensive_v2_townhouse.json --output outputs/dxf/edited.dxf
```

```bash
python export_ifc.py --input outputs/inference/14_comprehensive_v2_townhouse.json --output outputs/ifc/edited.ifc
```

## 4. Run Tests

```bash
pytest tests/test_viewer_3d.py -v
```
