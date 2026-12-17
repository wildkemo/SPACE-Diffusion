# Inference Manual

Generate vector floorplans from custom unseen JSON specs in `Code/inference_inputs/` with no dependency on `ResPlan.pkl` or `data_cache/`.

## 1. Install Dependencies
Run from the project root:
```bash
pip install -r requirements.txt
```

## 2. Enter `Code/`
```bash
cd Code
```

## 3. Run Inference
Generate a single floorplan (outputs `<plan>.json`, `<plan>.svg`, `<plan>.png`, and side-by-side `<plan>_comparison.png` showing before vs. after postprocessing; console table reports `OR`, post-cleanup `OV`, pre-cleanup `RawOV`, `DoorG` door grounding rate, `F1`, and `Drift`):
```bash
python infer.py --checkpoint checkpoints/best-4.pt --input inference_inputs/03_modern_3br_stepped.json --output-dir outputs/inference --num-candidates 30 --steps 100
```

Batch-generate all specs in `Code/inference_inputs/`:
```bash
python infer.py --checkpoint checkpoints/best-4.pt --input inference_inputs --output-dir outputs/inference --num-candidates 30 --steps 100
```

Reproducible generation (fixed seed) with GeoJSON output included:
```bash
python infer.py --checkpoint checkpoints/best-4.pt --input inference_inputs/06_partial_edit_fixed_living_kitchen.json --output-dir outputs/inference --formats json,svg,png,geojson --seed 42
```

Run on CPU explicitly:
```bash
python infer.py --checkpoint checkpoints/best-4.pt --input inference_inputs/01_compact_1br_rect.json --output-dir outputs/inference --device cpu --num-candidates 30 --steps 100
```

## 4. Common Flags
- `--sampler ddim|ddpm` — sampler type (default `ddim`).
- `--steps N` — DDIM denoising steps (default `50`).
- `--num-candidates N` — number of candidates for Multi-Candidate Selection (default `10`).
- `--seed N` — fixed random seed for reproducible outputs.
- `--formats json,svg,png,geojson` — export formats (default `json,svg,png`).
- `--no-comparison` — skip saving the side-by-side `<plan>_comparison.png` (before vs. after postprocessing, saved automatically by default).
- `--no-graph-overlay` — hide connectivity graph lines in PNG plots.
- `--no-walls` — hide dark wall fill in PNG/SVG plots.
- `--no-cleanup` — disable orthogonal cleanup, cavity fill, and opening grounding.

## 5. Custom Input JSON Format (v2.0 — Fully Backward-Compatible with v1)
A formal JSON Schema (for IDE autocomplete/validation) is provided at `Code/inference_inputs/schema.json`, and a full v2 example is at `Code/inference_inputs/14_comprehensive_v2_townhouse.json`. All existing v1 specs in `Code/inference_inputs/` remain valid unchanged.

- **`units`**: `"m"` (default), `"cm"`, `"mm"`, or `"ft"` — raw coordinates and `wall_depth` are automatically converted to meters.
- **`site`** *(optional; flat top-level aliases `wall_depth`, `net_area_sqm`, `neighbor` are also accepted)*:
  - **`wall_depth`**: exterior/interior wall thickness — either a single number (e.g. `0.20`, setting `interior = 0.5x`) or `{"exterior": 0.22, "interior": 0.12}` (or explicit `ext_wall_m` / `int_wall_m`). Automatically propagated into exported JSON/GeoJSON and picked up by `export_dxf.py`, `export_ifc.py`, and `view_3d.py` unless overridden via CLI flags.
  - **`net_area_sqm`** / **`gross_area_sqm`**: target interior/gross area in m². Providing `net_area_sqm` also lets you use `nodes[].area_sqm` on **unconstrained (boundary-free)** plans and auto-calibrates the output scale.
  - **`neighbor`**: shared party walls / blocked facades (zero retraining — enforced via postprocess window grounding + Multi-Candidate Selection `NbrV` penalty). Supports:
    - Cardinal sides: `{"sides": ["west", "east"]}` (or shorthand `["west", "east"]`)
    - Boundary edge indices (0-based on your `boundary.coords`): `{"boundary_edges": [0, 3]}`
    - Explicit geometry: `{"segments": [[[x1, y1], [x2, y2]]], "polygons": [[[x, y], ...]]}`
    - Defaults: blocks **exterior windows** and **balconies** (`block_balconies: true`), while keeping **`front_door` allowed** (`block_front_door: false`, suitable for apartment corridors; set `true` for solid party walls).
- **`boundary`**: fixed polygon `{"is_fixed": true, "coords": [[x, y], ...]}`, rectangular shorthand `{"is_fixed": true, "width": 10.0, "height": 12.0}`, or unconstrained `{"is_fixed": false, "num_corners": 10}` / `null`.
- **`nodes`**: rooms with `type` (`living`, `bedroom`, `bathroom`, `kitchen`, `balcony`, `storage`, `stair`, `corridor`, `foyer`), optional `zone` (`public`, `private`, `service`, `circulation`, `outdoor`), optional `role` (`master`, `standard`, `ensuite`, `shared`, `powder`), area hint (`area_sqm`, `area_ratio`, or `target_area`), `has_front_door`, `num_exterior_windows`, and optional `is_fixed: true` + `coords` for partial edits.
- **`edges`**: room connections with `type` (`via_door`, `adjacency`, `via_window`, `wet_wall`) and `count`.
- **`generation`** *(optional)*: default sampling hints (`num_candidates`, `steps`, `sampler`, `eta`, `guidance_scale`, `seed`); explicit CLI flags always override.
- **Area tip**: `boundary` is the interior envelope (balconies attach outside it), so interior room `area_sqm` values should sum to ~93–97% of the boundary area.
