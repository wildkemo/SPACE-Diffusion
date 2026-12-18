# Room Representation & Furnished SVG Manual

Run all commands from the project root.

## 1. Extract Per-Room Descriptions

Extract a single floorplan into `room_plans/<plan_id>/`:
```bash
python Code/extract_rooms.py --input Code/outputs/inferenc4/03_modern_3br_stepped.json
```

Extract a single floorplan and also render per-room reference SVGs (`<room_id>.svg`):
```bash
python Code/extract_rooms.py --input Code/outputs/inferenc4/03_modern_3br_stepped.json --render-room-svgs
```

Extract all floorplans in a directory:
```bash
python Code/extract_rooms.py --input Code/outputs/inferenc4 --render-room-svgs
```

Extract with custom wall thicknesses and ceiling/window heights (meters):
```bash
python Code/extract_rooms.py --input Code/outputs/inferenc4/03_modern_3br_stepped.json --ext-wall 0.25 --int-wall 0.12 --ceiling-height 3.0 --window-sill 0.85
```

## 2. Assemble Furnished Floorplan SVG

After placing `<room_id>.furniture.json` files inside `room_plans/<plan_id>/`, assemble `furnished.svg`, `furnished_plan.json`, and `validation_report.json`:
```bash
python Code/assemble_furnished.py --plan-dir room_plans/03_modern_3br_stepped --catalogue path/to/catalogue.json
```

Assemble with debug overlays (highlights validation errors/warnings on the SVG):
```bash
python Code/assemble_furnished.py --plan-dir room_plans/03_modern_3br_stepped --catalogue path/to/catalogue.json --debug-overlays
```

Assemble in strict mode (exits with code 1 without writing SVG if any validation error exists):
```bash
python Code/assemble_furnished.py --plan-dir room_plans/03_modern_3br_stepped --catalogue path/to/catalogue.json --strict
```

Assemble in schematic mode (labeled oriented boxes instead of architectural furniture symbols):
```bash
python Code/assemble_furnished.py --plan-dir room_plans/03_modern_3br_stepped --catalogue path/to/catalogue.json --style schematic --output-svg room_plans/03_modern_3br_stepped/furnished_schematic.svg
```

Assemble using the built-in test catalogue fixture:
```bash
python Code/assemble_furnished.py --plan-dir room_plans/03_modern_3br_stepped --catalogue Code/tests/fixtures/sample_catalogue.json
```

## 3. Run Tests

```bash
pytest Code/tests/test_room_rep.py -v
```
