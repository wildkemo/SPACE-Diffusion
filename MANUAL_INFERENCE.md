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
Generate a single floorplan (outputs JSON, SVG, and PNG; console table reports `OR`, post-cleanup `OV`, pre-cleanup `RawOV`, `DoorG` door grounding rate, `F1`, and `Drift`):
```bash
python infer.py --checkpoint checkpoints/best-3.pt --input inference_inputs/03_modern_3br_stepped.json --output-dir outputs/inference --num-candidates 10 --steps 50
```

Batch-generate all specs in `Code/inference_inputs/` with top-4 candidate grids:
```bash
python infer.py --checkpoint checkpoints/best-3.pt --input inference_inputs --output-dir outputs/inference --num-candidates 10 --steps 50 --save-grid
```

Reproducible generation (fixed seed) with GeoJSON output included:
```bash
python infer.py --checkpoint checkpoints/best-2.pt --input inference_inputs/06_partial_edit_fixed_living_kitchen.json --output-dir outputs/inference --formats json,svg,png,geojson --seed 42
```

Run on CPU explicitly:
```bash
python infer.py --checkpoint checkpoints/best-2.pt --input inference_inputs/01_compact_1br_rect.json --output-dir outputs/inference --device cpu --num-candidates 10 --steps 50
```

## 4. Common Flags
- `--sampler ddim|ddpm` — sampler type (default `ddim`).
- `--steps N` — DDIM denoising steps (default `50`).
- `--num-candidates N` — number of candidates for Multi-Candidate Selection (default `10`).
- `--seed N` — fixed random seed for reproducible outputs.
- `--formats json,svg,png,geojson` — export formats (default `json,svg,png`).
- `--save-grid` — save a `<plan>_candidates.png` comparing top-4 candidates.
- `--no-graph-overlay` — hide connectivity graph lines in PNG plots.
- `--no-walls` — hide dark wall fill in PNG/SVG plots.
- `--no-cleanup` — disable orthogonal cleanup, cavity fill, and opening grounding.

## 5. Custom Input JSON Format
See the realistic examples in `Code/inference_inputs/`:
- **`boundary`**: fixed polygon `{"is_fixed": true, "coords": [[x, y], ...]}` (meters), or unconstrained `{"is_fixed": false, "num_corners": 10}`.
- **`nodes`**: rooms with `type` (`living`, `bedroom`, `bathroom`, `kitchen`, `balcony`, `storage`, `stair`, `corridor`, `foyer`), optional `zone` (`public`, `private`, `service`, `circulation`, `outdoor`), optional `role` (`master`, `standard`, `ensuite`, `shared`, `powder`), area hint (`area_sqm` for fixed boundary, `area_ratio` for unconstrained), `has_front_door`, `num_exterior_windows`, and optional `is_fixed: true` + `coords` for partial edits.
- **`edges`**: room connections with `type` (`via_door`, `adjacency`, `via_window`, `wet_wall`).
- **Area tip**: `boundary` is the interior envelope (balconies attach outside it), so interior room `area_sqm` values should sum to ~93–97% of the boundary area.
