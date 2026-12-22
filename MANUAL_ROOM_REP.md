# Room Representation & Furnished SVG Manual

Run all commands from the project root.

## 1. Extract Per-Room Descriptions

Extract a single floorplan into `room_plans/<plan_id>/` (writes `plan_manifest.json`, read-only `<room_id>.json` files, and an LLM furnishing guide `README.md`; pass `--no-readme` to omit `README.md`):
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

Assemble directly against PostgreSQL (fetches only the `catalogue_id`s referenced in the plan and embeds O(1) `.glb` tar byte-offsets into `furnished_plan.json`):
```bash
python Code/assemble_furnished.py --plan-dir room_plans/03_modern_3br_stepped --catalogue-db postgresql://resplan:resplan@localhost:5432/resplan_furniture
```

## 3. PostgreSQL + pgvector Furniture Database (ABO)

Install optional database/embedding dependencies (when ready):
```bash
pip install -e "Code/[furniture-db]"
```

Start PostgreSQL 16 + `pgvector` via Docker Compose:
```bash
docker compose up -d
```

Dry-run ABO archive inspection (zero extraction, no DB write, no model download):
```bash
python Code/manage_furniture_db.py ingest-abo --dry-run
```

Ingest `abo-listings.tar` + `abo-3dmodels.tar` into PostgreSQL (zero extraction; streams metadata + GLB headers and records O(1) tar byte offsets):
```bash
python Code/manage_furniture_db.py ingest-abo --listings-tar abo-listings.tar --models-tar abo-3dmodels.tar
```

Selectively convert and ingest missing bathroom/kitchen/appliance/TV fixtures from `missing-3d-assets/` (Sweet Home 3D libraries) into normalized metric `.glb` files (`assets/sh3d_glb/`) and PostgreSQL:
```bash
python Code/manage_furniture_db.py ingest-sh3d --assets-dir missing-3d-assets --glb-out-dir assets/sh3d_glb
```

Ingest without downloading the local embedding model yet (FTS + structured SQL search works immediately):
```bash
python Code/manage_furniture_db.py ingest-abo --no-embeddings
```

Search furniture from the CLI (same hybrid engine used by `furniture_db.llm_tools.FurnitureToolDispatcher`):
```bash
python Code/manage_furniture_db.py search --room-type living --category sofa --query "mid-century modern velvet" --max-width 2.4
```

Inspect available categories, styles, materials, and colors for a room:
```bash
python Code/manage_furniture_db.py facets --room-type bedroom
```

Export a room/style subset to a `catalogue.schema.json` file:
```bash
python Code/manage_furniture_db.py export-catalogue --room-type living --query "modern oak" --limit 40 --output catalogues/living_modern.json
```

Download & ingest interior PBR wall/floor/ceiling materials from ambientCG (`1K-JPG`, Color+NormalGL+Roughness+Metalness -> `assets/ambientcg/` + PostgreSQL `surface_materials`):
```bash
python Code/manage_furniture_db.py ingest-ambientcg --out-dir assets/ambientcg --resolution 1K-JPG --workers 8
python Code/manage_furniture_db.py material-facets --surface wall
python Code/manage_furniture_db.py search-materials --surface wall --room-type bedroom --query "warm beige plaster"
```

## 4. Run Tests

```bash
pytest Code/tests/test_room_rep.py Code/tests/test_furniture_db.py -v
```
