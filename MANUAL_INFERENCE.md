# Inference Manual

## 1. Install Dependencies

Run from the project root:
```bash
pip install -r requirements.txt
```

Enter `Code/`:
```bash
cd Code
```

## 2. Run Inference

Generate a single floorplan:
```bash
python infer.py --checkpoint checkpoints/best-4.pt --input inference_inputs/03_modern_3br_stepped.json --output-dir outputs/inference --num-candidates 30 --steps 100
```

Batch-generate all specs in `Code/inference_inputs/`:
```bash
python infer.py --checkpoint checkpoints/best-4.pt --input inference_inputs --output-dir outputs/inference --num-candidates 30 --steps 100
```

Generate with a fixed seed and GeoJSON output:
```bash
python infer.py --checkpoint checkpoints/best-4.pt --input inference_inputs/06_partial_edit_fixed_living_kitchen.json --output-dir outputs/inference --formats json,svg,png,geojson --seed 42
```

Run on CPU:
```bash
python infer.py --checkpoint checkpoints/best-4.pt --input inference_inputs/01_compact_1br_rect.json --output-dir outputs/inference --device cpu --num-candidates 30 --steps 100
```

## 3. Run Tests

```bash
pytest tests/test_infer.py -v
```
