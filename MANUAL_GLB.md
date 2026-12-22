# 3D glTF / GLB Exporter Manual (3ds Max Ready)

Exports a furnished floorplan (structure, openings, ambientCG + procedural PBR finishes, and instanced 3D furniture) to **glTF 2.0** (`.glb` or unpacked `.gltf` + `textures/`).

## 1. Export Commands (from project root)

Export a single self-contained `.glb` (writes `<plan_dir>/<plan_id>.glb`):
```bash
.venv/bin/python Code/export_glb.py room_plans/taher/furnished_plan.json
```

Export `.glb` to a custom path:
```bash
.venv/bin/python Code/export_glb.py room_plans/taher/furnished_plan.json -o exports/taher.glb
```

Export unpacked `.gltf` + `.bin` + `textures/` folder (easy texture editing in Photoshop / 3ds Max):
```bash
.venv/bin/python Code/export_glb.py room_plans/taher/furnished_plan.json -o exports/taher/taher.gltf --unpacked
```

Export without roof/ceilings (dollhouse view) and with doors closed (`0°`):
```bash
.venv/bin/python Code/export_glb.py room_plans/taher/furnished_plan.json -o exports/taher_open.glb --no-roof --door-angle 0
```

Export architecture & finishes only (no furniture):
```bash
.venv/bin/python Code/export_glb.py room_plans/taher/furnished_plan.json -o exports/taher_shell.glb --no-furniture
```

Export with full original furniture texture resolution (`0` = no downscaling; default is `512`):
```bash
.venv/bin/python Code/export_glb.py room_plans/taher/furnished_plan.json -o exports/taher_hq.glb --furniture-tex-size 0
```

## 2. Export from the 3D Viewer

Launch the viewer and click **Export GLB** in the top toolbar (exports your live edits directly):
```bash
.venv/bin/python Code/view_3d.py room_plans/taher/furnished_plan.json
```

## 3. Importing into 3ds Max

- **3ds Max 2024+:** `File → Import → Import...` → select `.glb` or `.gltf` (real meters, upright Z-up auto-converted, PBR Physical Materials).
- **Scene Explorer hierarchy:** `Structure/{Slab,Walls,Baseboards,Openings,Railings,Roof}`, `Finishes/<room_id>/{Floor,Ceiling,Wall_W*}`, `Furniture/<room_id>/<room_id>__<instance_id>`.
- **V-Ray / Corona:** Run the renderer's built-in Scene Converter once after import to convert Physical Materials while keeping all PBR maps linked.

## 4. Run Tests

```bash
.venv/bin/pytest Code/tests/test_glb_export.py -v
```
