# Training Manual

## 1. Install Dependencies

Run from the project root:
```bash
pip install -r requirements.txt
```

Enter `Code/`:
```bash
cd Code
```

## 2. Preprocess Dataset

```bash
python preprocess.py --data ../Dataset/ResPlan.pkl --split ../Dataset/split.json --cache-dir data_cache --include-augmented
```

## 3. Train Model

Optional Linux environment variables before `--compile`:
```bash
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True && export TRITON_DEFAULT_FP_FUSION=1
```

80 GB VRAM (A100 80GB / H100):
```bash
python train.py --preset default --batch-size 64 --steps 500000 --compile --include-augmented
```

40–48 GB VRAM (A100 40GB / L40S / A6000 / A40):
```bash
python train.py --preset default --batch-size 64 --micro-batch-size 32 --steps 500000 --compile --include-augmented
```

32 GB VRAM (RTX 5090 — with gradient checkpointing):
```bash
python train.py --preset default --batch-size 64 --micro-batch-size 32 --grad-checkpointing --steps 500000 --compile --include-augmented
```

32 GB VRAM (RTX 5090 — without gradient checkpointing):
```bash
python train.py --preset default --batch-size 64 --micro-batch-size 16 --steps 500000 --compile --include-augmented
```

24 GB VRAM (RTX 4090 / RTX 3090 / L4):
```bash
python train.py --preset default --batch-size 64 --micro-batch-size 16 --grad-checkpointing --steps 500000 --compile --include-augmented
```

12–16 GB VRAM (RTX 4070 Ti / 4080 / T4 — default preset):
```bash
python train.py --preset default --batch-size 64 --micro-batch-size 8 --grad-checkpointing --steps 500000 --compile --include-augmented
```

12–16 GB VRAM (RTX 4070 Ti / 4080 / T4 — large preset):
```bash
python train.py --preset large --batch-size 64 --micro-batch-size 16 --grad-checkpointing --steps 500000 --compile --include-augmented
```

8–10 GB VRAM (RTX 3070 / 3080 / 4060):
```bash
python train.py --preset medium --batch-size 64 --micro-batch-size 16 --grad-checkpointing --steps 500000 --include-augmented
```

Resume from latest checkpoint:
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

## 4. Sample, Evaluate & Test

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
