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
Creates `Code/data_cache/` from `Dataset/ResPlan.pkl` (use `--include-augmented` to include the 683 extra plans from `split.json`'s `augmented` split):
```bash
python preprocess.py --data ../Dataset/ResPlan.pkl --split ../Dataset/split.json --cache-dir data_cache --include-augmented
```

## 4. Train Model
Saves checkpoints to `Code/checkpoints/best.pt`, `latest.pt`, and `step_<N>.pt`.

Model presets:
- `default` — **12L × 768d × 12H** (`d_ff=3072`, `4L` discrete branch, **~232M params**, 2D spatial proximity bias, graph hop-distance bias, QK-Norm, learnable branch gates, `48×48` exact-polygon SDF & door-wall losses, Min-SNR-5, complexity-balanced sampling).
- `large` — 10L × 640d × 10H (~132M params, `3L` discrete branch).
- `medium` — 6L × 512d × 8H (~53M params, `2L` discrete branch).
- `small` / `tiny` — lightweight debugging presets (~10M / ~1.2M params).

Before running on Linux with `--compile`, set these once per terminal session to avoid CUDA allocator fragmentation across variable-length buckets and silence the Triton FP-fusion notice:
```bash
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TRITON_DEFAULT_FP_FUSION=1
```

### VRAM-Specific Training Commands (Effective `batch_size=64`)

**80 GB VRAM (A100 80GB / H100 — full single-shot batch, no checkpointing):**
```bash
python train.py --preset default --batch-size 64 --steps 500000 --compile --include-augmented
```
*(For faster throughput on 80 GB, you can also use `--batch-size 128`.)*

**40–48 GB VRAM (A100 40GB / L40S / A6000 / A40):**
```bash
python train.py --preset default --batch-size 64 --micro-batch-size 32 --steps 500000 --compile --include-augmented
```

**32 GB VRAM (RTX 5090):**
```bash
# Recommended (OOM-proof across all buckets, 2× grad accumulation):
python train.py --preset default --batch-size 64 --micro-batch-size 32 --grad-checkpointing --steps 500000 --compile --include-augmented

# Alternative without gradient checkpointing (4× grad accumulation, no recompute overhead):
python train.py --preset default --batch-size 64 --micro-batch-size 16 --steps 500000 --compile --include-augmented
```

**24 GB VRAM (RTX 4090 / RTX 3090 / L4):**
```bash
python train.py --preset default --batch-size 64 --micro-batch-size 16 --grad-checkpointing --steps 500000 --compile --include-augmented
```

**12–16 GB VRAM (RTX 4070 Ti / 4080 / T4):**
```bash
# Default 232M model:
python train.py --preset default --batch-size 64 --micro-batch-size 8 --grad-checkpointing --steps 500000 --compile --include-augmented

# Faster alternative with the 132M large preset:
python train.py --preset large --batch-size 64 --micro-batch-size 16 --grad-checkpointing --steps 500000 --compile --include-augmented
```

**8–10 GB VRAM (RTX 3070 / 3080 / 4060):**
```bash
python train.py --preset medium --batch-size 64 --micro-batch-size 16 --grad-checkpointing --steps 500000 --include-augmented
```

*(Tip: add `--profile-steps 10` to any command above to benchmark step speed and verify VRAM fit before starting a full run.)*

Useful training flags:
- `--complexity-sampling-power 1.0` — upsampling exponent for larger multi-room floorplans in `BucketBatchSampler`.
- `--min-snr-gamma 5.0` — Min-SNR-$\gamma$ loss weighting for stronger mid-timestep macro layout planning.
- `--sdf-grid-res 48` — resolution of the differentiable exact-polygon SDF grid (overlap, concave boundary containment, cavity packing).
- `--warmup-steps 2000 --lr-schedule cosine --weight-decay 1e-4` — AdamW with linear warmup and cosine decay.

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
