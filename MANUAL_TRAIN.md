# Training Manual

## 1. Install Dependencies
Run from the project root:
```bash
pip install -r requirements.txt
```

## 2. Enter `Code/`
```bash
cd Code
```

## 3. Preprocess Dataset
Creates `Code/data_cache/` from `Dataset/ResPlan.pkl`:
```bash
python preprocess.py --data ../Dataset/ResPlan.pkl --split ../Dataset/split.json --cache-dir data_cache
```

## 4. Train Model
Saves checkpoints to `Code/checkpoints/best.pt`, `latest.pt`, and `step_<N>.pt`.

Default auto-optimized training (NVIDIA GPU):
```bash
python train.py --preset default --batch-size 64 --steps 500000
```

Maximum speed on Linux CUDA (`torch.compile`):
```bash
python train.py --preset default --batch-size 64 --steps 500000 --compile
```

High-VRAM GPU (24GB+, e.g. RTX 3090/4090/A100):
```bash
python train.py --preset default --batch-size 128 --steps 500000 --compile
```

Mid/Low-VRAM GPU (6–8GB, effective batch size 64):
```bash
python train.py --preset default --batch-size 64 --micro-batch-size 32 --steps 500000
```

Very Low-VRAM GPU (4–6GB, with gradient checkpointing):
```bash
python train.py --preset default --batch-size 64 --micro-batch-size 16 --grad-checkpointing --steps 500000
```

Resume from checkpoint:
```bash
python train.py --preset default --batch-size 64 --steps 500000 --resume checkpoints/latest.pt
```

Train with early stopping:
```bash
python train.py --preset default --batch-size 64 --steps 500000 --compile --early-stop-patience 25 --early-stop-min-steps 100000
```

Quick CPU smoke test:
```bash
python train.py --smoke-test
```

## 5. Evaluate & Test
Sample from the test split:
```bash
python sample.py --checkpoint checkpoints/best.pt --mode boundary --num-candidates 10 --output-json outputs/plan.json --export-svg outputs/plan.svg --export-png outputs/plan.png
```

Evaluate a checkpoint:
```bash
python eval.py --checkpoint checkpoints/best.pt --limit 100
```

Run all tests:
```bash
pytest -v
```
