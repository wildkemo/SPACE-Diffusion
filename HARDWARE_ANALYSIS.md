# Hardware & GPU Analysis for Training ConDiffPlan on ResPlan

This document analyzes the compute, memory, storage, and GPU requirements for training **ConDiffPlan** (`ConDiffPlanTransformer` + `ConditionalGaussianDiffusion`) on the **ResPlan** dataset, derived directly from the model architecture, training loop, and dataset statistics in this repository.

---

## 1. Executive Summary

* **Key Takeaway:** **Compute speed (BF16/TF32 Tensor Cores and kernel-launch efficiency) matters far more than raw VRAM.**
  * The `default` model has **52.70M parameters** and operates on short vector sequences (median **120** corner tokens per floorplan).
  * Peak VRAM at `batch_size=64` is modest (**~2.5–4.5 GB**), meaning even 8–12 GB GPUs can fit the full batch.
  * However, the default training schedule runs **500,000 steps** (`32,000,000` samples seen), so GPU architecture, Tensor Core throughput, and `torch.compile` support dominate wall-clock training time.
* **Single-GPU Design:** `Code/src/condiffplan/train.py` is a single-device pipeline (no DDP/multi-GPU distribution). Invest in **one fast NVIDIA GPU** rather than multiple slower GPUs.
* **Best Overall Recommendations:**
  * **Sweet Spot (Local / Workstation):** **NVIDIA RTX 4090 (24 GB)** or **RTX 3090 (24 GB)** / **RTX 4070 Ti Super / 4080 (16 GB)** on **Linux** with `--compile`.
  * **Budget / Minimum Practical (Full Training):** **NVIDIA RTX 3060 (12 GB)** or **RTX 4060 / 3070 (8 GB)** (auto-microbatches at `< 9.5 GB`).
  * **Cloud / Datacenter:** **NVIDIA L4 (24 GB)** or **A10G (24 GB)** for cost-efficiency; **A100 (40/80 GB)**, **L40S (48 GB)**, or **H100 (80 GB)** for maximum speed (`--batch-size 128 --compile`).

---

## 2. Model & Dataset Workload Profile

### 2.1 Model Architecture (`Code/src/condiffplan/config.py`, `model/transformer.py`, `model/attention.py`)

| Preset | Total Params | Continuous Branch (6L) | Discrete Branch (2L) | `d_model` | `n_heads` | `d_ff` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`default`** | **52,701,202** | 39,472,514 | 13,228,688 | 512 | 8 | 2048 |
| `small` | 10,087,058 | 6,749,442 | 3,337,616 | 256 | 8 | 1024 |
| `tiny` | 1,167,986 | 780,098 | 387,888 | 128 | 4 | 256 |

Architectural characteristics that affect hardware performance:
* **Tri-Branch Attention (`TriBranchAttention`):** Each Transformer block computes three parallel attention heads (Global, Room-wise, and Relational with typed-edge bias) via a fused `Linear(d_model, 9 * d_model)` projection.
* **AdaLN-Zero Conditioning:** Every block projects timestep embeddings to `6 * d_model` modulation parameters.
* **Dual Continuous + Discrete Loss:** The continuous 6-layer branch runs on every sample; the 2-layer HouseDiffusion discrete branch (`discrete_train_t=20` out of `T=1000`) only executes on ~2% of samples per batch (`t < 20`).

### 2.2 Dataset & Sequence Lengths (`Dataset/ResPlan.pkl`, `Dataset/split.json`)

* **Dataset Size:** 17,000 floorplans (`287 MB` raw pickle): **13,053 train** / **1,632 val** / **1,632 test** / **683 augmented**.
* **Corner Token Sequence Length (`M`):** Measured across 500 sampled plans from `ResPlan.pkl` (`max_elements=64`, `max_corners=64`, `simplify_tolerance=1.0`):
  * **Min:** 72 tokens
  * **Median:** 120 tokens
  * **Mean:** 129.0 tokens
  * **95th Percentile:** 193.1 tokens
  * **Max:** 277 tokens
  * **Elements per plan (`K`):** 13–52 (median 23)
* **Length-Bucketed Batching (`BucketBatchSampler`):** Groups floorplans of similar corner counts together, minimizing padding waste so most batches have `M ≈ 120–140`.

### 2.3 Training Loop (`TrainConfig` in `config.py`, `train.py`)

* **Steps & Batch Size:** `500,000` steps at `batch_size=64` (cosine `T=1000` diffusion).
* **Optimizer & EMA:** Fused `Adam` (on CUDA) + `EMA` shadow model (`decay=0.9999`) updated every step.
* **Validation & Checkpointing:** Validation every `2,000` steps (25 batches, deterministic RNG); async checkpoint saves every `10,000` steps.

---

## 3. VRAM & Memory Breakdown (`default` Preset)

### 3.1 Static GPU Memory (Fixed Regardless of Batch Size)

For the **52.70M-parameter** `default` model trained with `Adam` + `EMA`:
* Model parameters (FP32): `52.70M × 4 B` ≈ **211 MB**
* EMA shadow parameters (FP32): `52.70M × 4 B` ≈ **211 MB**
* Gradients (FP32): `52.70M × 4 B` ≈ **211 MB**
* Adam optimizer states (`m` and `v`, FP32): `52.70M × 8 B` ≈ **422 MB**
* **Total Static Model/Optimizer State:** **~1.05 GB** (+ ~0.5–0.8 GB CUDA context & PyTorch allocator overhead).

### 3.2 Dynamic Activation Memory

Because sequence length `M` is short (~129 avg, ~277 max), attention matrices (`[B, 8, M, M]`) and FFN activations are relatively small:
* At `batch_size=64` with AMP (`BF16`/`FP16`), total peak VRAM is typically **~2.5–4.5 GB**.
* At `batch_size=128` with AMP + `torch.compile`, total peak VRAM is typically **~4.5–7.0 GB**.

### 3.3 Built-in VRAM-Aware Scaling (`Code/src/condiffplan/hardware.py`)

The codebase automatically adapts `micro_batch_size` while preserving the logical `batch_size=64`:

| Available GPU VRAM | Auto `micro_batch_size` | `grad_accum_steps` | Notes |
| :--- | :---: | :---: | :--- |
| **≥ 9.5 GB** (e.g., 3060 12G, 3080, 3090, 4090, A100) | **64** | 1 | Full batch in one pass; fastest. |
| **6.0 – 9.4 GB** (e.g., 2060, 3060 Ti, 3070, 4060 8G) | **32** | 2 | Halves activation memory; ~10–15% slower due to 2× kernel launches. |
| **< 6.0 GB** (e.g., GTX 1650/1660, 4–6 GB laptops) | **16** | 4 | Use `--grad-checkpointing` if needed; significantly slower for 500k steps. |

---

## 4. GPU Architecture & Precision Requirements

`Code/src/condiffplan/hardware.py` (`resolve_precision`) selects precision automatically based on NVIDIA Compute Capability (SM):

1. **NVIDIA Ampere / Ada Lovelace / Hopper (SM ≥ 8.0) — Strongly Recommended**
   * *Examples:* RTX 30xx, RTX 40xx, RTX 50xx, A10G, L4, A100, L40S, H100.
   * *Precision:* **BF16 (AMP) + TF32** (no `GradScaler` needed, numerically stable, full Tensor Core acceleration).
   * *Linux Speedup:* Supports `torch.compile --dynamic=True` (Triton kernel fusion), which `MANUAL.md` notes provides a **~1.3×–1.6× speedup**. Because `M ≈ 129` is short, fusing elementwise/AdaLN/norm kernels removes a major launch-overhead bottleneck.
2. **NVIDIA Volta / Turing (SM 7.x) — Viable Fallback**
   * *Examples:* T4, V100, RTX 2060–2080 Ti, GTX 1660 (no Tensor Cores on 16xx).
   * *Precision:* **FP16 (AMP) + GradScaler** (no TF32).
   * Works reliably, though noticeably slower than Ampere/Ada for 500k steps.
3. **Pascal & Older (SM < 7.0) or CPU — Not Recommended for Full Training**
   * Falls back to **FP32** without Tensor Cores.
   * **CPU training** is only suitable for `python train.py --smoke-test` (32 plans, 5 steps) and unit tests; 500k steps on CPU would take weeks.

---

## 5. Recommended GPU Tiers

| Tier | Recommended GPUs | VRAM | Precision | Recommended Flags | Best Use Case |
| :--- | :--- | :---: | :--- | :--- | :--- |
| **Minimum Viable** | RTX 3060 (12 GB), RTX 4060 / 3070 (8 GB), Cloud T4 (16 GB) | 8–16 GB | BF16+TF32 (or FP16 on T4) | `--batch-size 64 --compile` (Linux) | Budget local training or prototyping; 12 GB avoids micro-batching. |
| **Sweet Spot (Best Value)** | **RTX 3090**, **RTX 4070 Ti Super**, **RTX 4080**, **RTX 4090**, Cloud **L4 / A10G** | 16–24 GB | BF16 + TF32 | `--batch-size 64 --compile` (or `--batch-size 128 --compile` on 24 GB) | Full 500k-step training runs, hyperparameter sweeps, fast iteration. |
| **Maximum Speed** | **A100 (40/80 GB)**, **L40S (48 GB)**, **H100 (80 GB)** | 40–80 GB | BF16 + TF32 | `--batch-size 128 --compile` | Fastest possible wall-clock completion for 500k steps. |
| **Debug / Smoke Test Only** | GTX 1650/1660 (4–6 GB), Apple Silicon / CPU | 4–6 GB / N/A | FP16 / FP32 | `--smoke-test` or `--micro-batch-size 16 --grad-checkpointing` | Code verification, small-preset (`small`/`tiny`) experiments. |

> **Tip for 500k-step runs:** Enable early stopping if you want to avoid over-training once validation loss plateaus:
> ```bash
> python train.py --preset default --batch-size 64 --steps 500000 --compile --early-stop-patience 25 --early-stop-min-steps 100000
> ```

---

## 6. Non-GPU Hardware & OS Recommendations

* **Operating System: Linux (Ubuntu 22.04+ / WSL2)**
  * `torch.compile` (Triton) runs natively on Linux CUDA for ~1.3×–1.6× speedup.
  * `hardware.py` (`resolve_num_workers`) automatically sets `num_workers=0` on Windows (`os.name == "nt"`) to avoid spawn overhead, whereas Linux uses `min(4, max(2, cpu_count // 2))` persistent prefetching workers.
* **CPU:** **6–12+ modern cores** (supports DataLoader workers, Shapely/NetworkX preprocessing of `ResPlan.pkl`, and background `_AsyncCheckpointSaver` serialization).
* **System RAM:** **16 GB minimum, 32 GB recommended**
  * Holds preprocessed `Code/data_cache/` tensors, DataLoader worker buffers, and ~630 MB CPU-cloned checkpoint payloads during async saves.
* **Storage:** **NVMe SSD with ≥ 40 GB free space**
  * `ResPlan.pkl` is 287 MB, plus `Code/data_cache/`.
  * Each full checkpoint (`model_state_dict` + `ema_state_dict` + `optimizer_state_dict`) is roughly **~630 MB**. With `save_every=10,000` over `500,000` steps (50 periodic `step_<N>.pt` files + `best.pt` + `latest.pt`), checkpoints alone can consume **~32 GB** if older `step_<N>.pt` files are not pruned.
* **Software Stack:** Python `>=3.10`, PyTorch `>=2.0.0` (with CUDA 11.8+ / 12.x for `F.scaled_dot_product_attention`, fused `Adam`, and `torch.compile`).
