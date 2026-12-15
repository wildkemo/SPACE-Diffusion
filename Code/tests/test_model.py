"""Unit tests for ConDiffPlan embeddings, TriBranchAttention, Transformer, and Diffusion."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from condiffplan.config import DiffusionConfig, ModelConfig
from condiffplan.data.dataset import (
    BucketBatchSampler,
    ResPlanDiffusionDataset,
    apply_dihedral_transform,
    collate_floorplans,
    expand_graph_to_tokens,
    materialize_attention_masks_gpu,
)
from condiffplan.data.preprocess import _signed_area
from condiffplan.hardware import is_oom_error, resolve_micro_batch_size, resolve_precision
from condiffplan.model.attention import TriBranchAttention
from condiffplan.model.diffusion import ConditionalGaussianDiffusion
from condiffplan.model.embeddings import bits_to_coords, coords_to_bits
from condiffplan.model.transformer import ConDiffPlanTransformer
from condiffplan.pipeline import ConDiffPlanPipeline
from condiffplan.schema import BoundarySpec, ConnectionEdge, FloorplanGraph, RoomNode
from condiffplan.train import EMA


def _make_synthetic_graphs() -> list[FloorplanGraph]:
    bnd = np.array([[-0.8, -0.8], [0.8, -0.8], [0.8, 0.8], [-0.8, 0.8]], dtype=np.float32)
    r1 = np.array([[-0.6, -0.6], [0.0, -0.6], [0.0, 0.6], [-0.6, 0.6]], dtype=np.float32)
    r2 = np.array([[0.0, -0.6], [0.6, -0.6], [0.6, 0.6], [0.0, 0.6]], dtype=np.float32)
    r3 = np.array([[-0.3, -0.3], [0.3, -0.3], [0.3, 0.3], [-0.3, 0.3]], dtype=np.float32)

    g1 = FloorplanGraph(
        nodes=[
            RoomNode("living_0", "living", coords=r1, target_area=0.4, has_front_door=True, num_exterior_windows=1),
            RoomNode("bedroom_0", "bedroom", coords=r2, target_area=0.3, num_exterior_windows=1),
        ],
        edges=[ConnectionEdge("living_0", "bedroom_0", type="via_door", count=1)],
        boundary=BoundarySpec(coords=bnd, is_fixed=True),
        plan_id=1,
    )
    # Graph 2 includes an isolated room node (no edges) to verify relational attention never NaNs
    g2 = FloorplanGraph(
        nodes=[
            RoomNode("living_0", "living", coords=r1),
            RoomNode("bathroom_0", "bathroom", coords=r2),
            RoomNode("storage_0", "storage", coords=r3),
        ],
        edges=[ConnectionEdge("living_0", "bathroom_0", type="via_door", count=1)],
        boundary=None,
        plan_id=2,
    )
    return [g1, g2]


def test_dihedral_reflection_preserves_ccw_and_cycles() -> None:
    g = _make_synthetic_graphs()[0]
    tok = expand_graph_to_tokens(g)
    coords = tok["coords"]
    manifest = tok["manifest"]

    for k_rot in range(4):
        for flip_x in (False, True):
            pts, c_idx, nxt_idx = apply_dihedral_transform(coords, manifest, k_rot90=k_rot, flip_x=flip_x)
            for item in manifest:
                s, e = item.start_token, item.end_token
                poly_pts = pts[s:e]
                if np.ptp(poly_pts) > 0.0:
                    assert _signed_area(poly_pts) > 0.0, f"CCW violated for rot={k_rot}, flip={flip_x}"
                assert np.array_equal(nxt_idx[s:e], np.roll(np.arange(s, e), -1))
                assert np.array_equal(c_idx[s:e], np.arange(e - s))


def test_forward_shapes_padding_and_no_nans() -> None:
    graphs = _make_synthetic_graphs()
    ds = ResPlanDiffusionDataset(graphs, is_train=True)
    batch = collate_floorplans([ds[0], ds[1]])

    cfg = ModelConfig.preset("tiny")
    model = ConDiffPlanTransformer(cfg)
    t = torch.tensor([3, 7], dtype=torch.long)

    out = model(batch["coords"], t, batch)
    assert out.shape == batch["coords"].shape
    assert torch.isfinite(out).all()

    # Padded tokens must be strictly zero
    pad_mask = batch["padding_mask"]
    if (~pad_mask).any():
        assert (out[~pad_mask] == 0.0).all()


def test_fixed_corner_invariance_in_forward_and_reverse_diffusion() -> None:
    graphs = _make_synthetic_graphs()
    ds = ResPlanDiffusionDataset(graphs, is_train=False)
    item = ds[0]
    # Force boundary + living_0 to be fixed
    item["fixed_mask"][:8] = True
    batch = collate_floorplans([item])

    cfg = ModelConfig.preset("tiny")
    model = ConDiffPlanTransformer(cfg)
    model.eval()
    diff = ConditionalGaussianDiffusion(DiffusionConfig(num_timesteps=12))

    x_0 = batch["coords"]
    f_mask = batch["fixed_mask"]

    # 1. Forward q_sample must keep fixed tokens identical to x_0
    t = torch.tensor([10], dtype=torch.long)
    x_t = diff.q_sample(x_0, t=t, fixed_mask=f_mask)
    assert torch.max(torch.abs(x_t[f_mask] - x_0[f_mask])).item() == 0.0

    # 2. Reverse DDPM sampling must keep fixed tokens identical to x_0
    x_ddpm = diff.sample_ddpm(model, batch)
    assert torch.max(torch.abs(x_ddpm[f_mask] - x_0[f_mask])).item() == 0.0

    # 3. Reverse DDIM sampling must keep fixed tokens identical to x_0
    x_ddim = diff.sample_ddim(model, batch, num_steps=4, eta=0.0)
    assert torch.max(torch.abs(x_ddim[f_mask] - x_0[f_mask])).item() == 0.0


def test_gradient_flow_and_single_batch_overfit() -> None:
    torch.manual_seed(0)
    g = _make_synthetic_graphs()[0]
    ds = ResPlanDiffusionDataset([g], is_train=False)
    batch = collate_floorplans([ds[0]])

    cfg = ModelConfig.preset("tiny")
    model = ConDiffPlanTransformer(cfg)
    diff = ConditionalGaussianDiffusion(DiffusionConfig(num_timesteps=10))
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)

    t_fixed = torch.tensor([5], dtype=torch.long)
    losses = []
    for _ in range(10):
        opt.zero_grad()
        loss = diff.training_loss(model, batch, t=t_fixed)
        loss.backward()
        opt.step()
        losses.append(float(loss.item()))

    # Verify gradients are finite and non-zero
    grad_norms = [p.grad.norm().item() for p in model.parameters() if p.grad is not None]
    assert len(grad_norms) > 0
    assert all(np.isfinite(gn) for gn in grad_norms)
    assert any(gn > 0.0 for gn in grad_norms)
    # Loss should decrease when overfitting a fixed batch/timestep
    assert losses[-1] < losses[0]


def test_binary_coordinate_roundtrip() -> None:
    coords = torch.tensor(
        [[[-1.0, 1.0], [0.0, -0.5], [0.95, -0.95], [1.5, -1.5]]],
        dtype=torch.float32,
    )
    bits = coords_to_bits(coords, num_bits=8)
    assert bits.shape == (1, 4, 16)
    assert set(bits.unique().tolist()).issubset({0.0, 1.0})

    recovered = bits_to_coords(bits, num_bits=8)
    assert recovered.shape == coords.shape
    clamped = coords.clamp(-1.0, 1.0)
    # 8-bit quantization max error on [-1, 1] is 1 / 255
    assert torch.max(torch.abs(recovered - clamped)).item() <= (1.0 / 255.0 + 1e-6)


def test_discrete_branch_forward_loss_and_sampling() -> None:
    torch.manual_seed(1)
    graphs = _make_synthetic_graphs()
    ds = ResPlanDiffusionDataset(graphs, is_train=False)
    item0 = ds[0]
    item0["fixed_mask"][:4] = True
    batch = collate_floorplans([item0, ds[1]])

    cfg = ModelConfig.preset("tiny")
    assert cfg.enable_discrete is True
    model = ConDiffPlanTransformer(cfg)
    diff = ConditionalGaussianDiffusion(
        DiffusionConfig(num_timesteps=50, discrete_train_t=20, discrete_sample_t=32)
    )

    # 1. Direct forward_discrete shape & padding zeroing
    t_low = torch.tensor([5, 10], dtype=torch.long)
    pred_bits = model.forward_discrete(batch["coords"], t_low, batch)
    assert pred_bits.shape == (2, batch["coords"].shape[1], 16)
    assert torch.isfinite(pred_bits).all()
    pad_mask = batch["padding_mask"]
    if (~pad_mask).any():
        assert (pred_bits[~pad_mask] == 0.0).all()

    # 2. When all t >= discrete_train_t, discrete branch receives no gradient
    model.zero_grad()
    t_high = torch.tensor([25, 40], dtype=torch.long)
    loss_high = diff.training_loss(model, batch, t=t_high)
    loss_high.backward()
    assert model.discrete_head is not None
    assert model.discrete_head.weight.grad is None

    # 3. When any t < discrete_train_t, BOTH continuous and discrete heads receive gradients
    model.zero_grad()
    t_mix = torch.tensor([5, 40], dtype=torch.long)
    loss_mix = diff.training_loss(model, batch, t=t_mix)
    loss_mix.backward()
    assert model.noise_head.weight.grad is not None
    assert model.discrete_head.weight.grad is not None
    assert model.discrete_head.weight.grad.norm().item() > 0.0

    # 4. Reverse DDPM & DDIM sampling preserve 0.0 drift on fixed corners and quantize unfixed corners
    model.eval()
    x_0 = batch["coords"]
    f_mask = batch["fixed_mask"]
    unfixed_valid = (~f_mask) & pad_mask

    for x_gen in (
        diff.sample_ddpm(model, batch),
        diff.sample_ddim(model, batch, num_steps=10, eta=0.0),
    ):
        assert torch.max(torch.abs(x_gen[f_mask] - x_0[f_mask])).item() == 0.0
        # Unfixed valid coordinates at t=0 must lie on the exact 8-bit grid
        scaled = (x_gen[unfixed_valid] + 1.0) * 0.5 * 255.0
        assert torch.max(torch.abs(scaled - scaled.round())).item() < 1e-4


def test_hardware_precision_and_vram_profiles() -> None:
    # Ampere+ (RTX 3080/4090/A100): BF16 + TF32, no GradScaler
    dtype, amp, scaler, tf32, label = resolve_precision("auto", "cuda", (8, 6), bf16_supported=True)
    assert dtype == torch.bfloat16 and amp is True and scaler is False and tf32 is True
    assert "BF16" in label

    # Turing/Volta (RTX 2060/T4/V100): FP16 + GradScaler
    dtype, amp, scaler, tf32, _ = resolve_precision("auto", "cuda", (7, 5), bf16_supported=False)
    assert dtype == torch.float16 and amp is True and scaler is True and tf32 is False

    # Pascal (GTX 1080 Ti / P100): FP32
    dtype, amp, scaler, tf32, _ = resolve_precision("auto", "cuda", (6, 1), bf16_supported=False)
    assert dtype is None and amp is False and scaler is False and tf32 is False

    # CPU: FP32
    dtype, amp, scaler, tf32, _ = resolve_precision("auto", "cpu", None, bf16_supported=False)
    assert dtype is None and amp is False and scaler is False and tf32 is False

    # VRAM micro-batching tiers
    assert resolve_micro_batch_size(64, total_vram_gb=10.0, device_type="cuda") == (64, 1)
    assert resolve_micro_batch_size(64, total_vram_gb=8.0, device_type="cuda") == (32, 2)
    assert resolve_micro_batch_size(64, total_vram_gb=4.0, device_type="cuda") == (16, 4)
    assert resolve_micro_batch_size(64, total_vram_gb=24.0, requested_micro_batch_size=16, device_type="cuda") == (16, 4)

    # OOM error detection
    assert is_oom_error(RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB"))
    assert not is_oom_error(RuntimeError("some unrelated error"))


def test_backward_compatible_continuous_checkpoint_loading(tmp_path: Path) -> None:
    cfg = ModelConfig.preset("tiny")
    cfg.enable_discrete = False
    model = ConDiffPlanTransformer(cfg)
    diff_cfg = DiffusionConfig(num_timesteps=10)

    # Simulate a legacy checkpoint dict lacking `enable_discrete`
    legacy_model_dict = cfg.to_dict()
    legacy_model_dict.pop("enable_discrete", None)
    legacy_model_dict.pop("discrete_num_bits", None)
    legacy_model_dict.pop("discrete_n_layers", None)
    legacy_model_dict.pop("grad_checkpointing", None)

    ckpt_path = tmp_path / "legacy.pt"
    torch.save(
        {
            "step": 10,
            "model_state_dict": model.state_dict(),
            "ema_state_dict": model.state_dict(),
            "model_config": legacy_model_dict,
            "diffusion_config": {"num_timesteps": 10, "schedule": "cosine", "cosine_s": 0.008},
        },
        ckpt_path,
    )

    pipe = ConDiffPlanPipeline.from_checkpoint(ckpt_path, device="cpu")
    assert pipe.model.enable_discrete is False
    assert pipe.model.discrete_head is None


def test_compact_gpu_masks_match_cpu_masks_bit_for_bit() -> None:
    graphs = _make_synthetic_graphs()
    ds_full = ResPlanDiffusionDataset(graphs, is_train=False, include_metadata=True, compact_masks=False)
    ds_compact = ResPlanDiffusionDataset(graphs, is_train=False, include_metadata=False, compact_masks=True)

    b_full = collate_floorplans([ds_full[0], ds_full[1]])
    b_compact = collate_floorplans([ds_compact[0], ds_compact[1]])
    assert "elem_adj" in b_compact and "room_mask" not in b_compact

    rm, relm, relet = materialize_attention_masks_gpu(b_compact)
    assert torch.equal(rm, b_full["room_mask"])
    assert torch.equal(relm, b_full["rel_mask"])
    assert torch.equal(relet.long(), b_full["rel_edge_type"])


def test_legacy_separate_qkv_checkpoint_loads_into_fused_attention() -> None:
    torch.manual_seed(7)
    cfg = ModelConfig.preset("tiny")
    attn = TriBranchAttention(cfg)
    attn.eval()

    # Split fused qkv_all back into legacy qkv_global/qkv_room/qkv_rel keys
    orig_sd = {k: v.clone() for k, v in attn.state_dict().items()}
    w_g, w_r, w_rel = orig_sd.pop("qkv_all.weight").chunk(3, dim=0)
    b_g, b_r, b_rel = orig_sd.pop("qkv_all.bias").chunk(3, dim=0)
    legacy_sd = {
        **orig_sd,
        "qkv_global.weight": w_g,
        "qkv_global.bias": b_g,
        "qkv_room.weight": w_r,
        "qkv_room.bias": b_r,
        "qkv_rel.weight": w_rel,
        "qkv_rel.bias": b_rel,
    }

    attn2 = TriBranchAttention(cfg)
    attn2.load_state_dict(legacy_sd, strict=True)
    assert torch.equal(attn.qkv_all.weight, attn2.qkv_all.weight)
    assert torch.equal(attn.qkv_all.bias, attn2.qkv_all.bias)


def test_bucket_batch_sampler_and_foreach_ema() -> None:
    lengths = [60 + (i * 17) % 140 for i in range(256)]
    sampler = BucketBatchSampler(lengths, batch_size=32, drop_last=True, seed=0)
    epoch1 = list(sampler)
    epoch2 = list(sampler)
    assert len(epoch1) == 8
    assert sorted(idx for b in epoch1 for idx in b) == list(range(256))
    assert epoch1 != epoch2

    # Verify foreach EMA matches exact manual lerp
    torch.manual_seed(0)
    cfg = ModelConfig.preset("tiny")
    model = ConDiffPlanTransformer(cfg)
    ema = EMA(model, decay=0.9)
    before = [p.detach().clone() for p in ema.shadow.parameters()]
    with torch.no_grad():
        for p in model.parameters():
            p.add_(1.0)
    ema.update(model)
    for b_p, s_p, m_p in zip(before, ema.shadow.parameters(), model.parameters()):
        expected = b_p * 0.9 + m_p * 0.1
        assert torch.allclose(s_p, expected, atol=1e-6)

    # Verify step-aware EMA warmup uses (1 + step) / (10 + step)
    ema_warm = EMA(model, decay=0.9999)
    before_w = [p.detach().clone() for p in ema_warm.shadow.parameters()]
    with torch.no_grad():
        for p in model.parameters():
            p.add_(1.0)
    ema_warm.update(model, step=1)
    eff_d = (1.0 + 1.0) / (10.0 + 1.0)
    for b_p, s_p, m_p in zip(before_w, ema_warm.shadow.parameters(), model.parameters()):
        expected = b_p * eff_d + m_p * (1.0 - eff_d)
        assert torch.allclose(s_p, expected, atol=1e-6)


def test_train_elem_idx_permutation_preserves_masks_and_discrete_detaches_time_embed() -> None:
    graphs = _make_synthetic_graphs()
    ds_eval = ResPlanDiffusionDataset(graphs, is_train=False, compact_masks=True)
    ds_train = ResPlanDiffusionDataset(graphs, is_train=True, compact_masks=True)

    b_eval = collate_floorplans([ds_eval[0]])
    rm_ref, relm_ref, relet_ref = materialize_attention_masks_gpu(b_eval)

    # Over multiple draws, elem_idx should permute while exact token-level masks stay identical
    seen_different_eidx = False
    for _ in range(10):
        b_tr = collate_floorplans([ds_train[0]])
        rm_tr, relm_tr, relet_tr = materialize_attention_masks_gpu(b_tr)
        assert torch.equal(rm_tr, rm_ref)
        assert torch.equal(relm_tr, relm_ref)
        assert torch.equal(relet_tr, relet_ref)
        if not torch.equal(b_tr["elem_idx"], b_eval["elem_idx"]):
            seen_different_eidx = True
    assert seen_different_eidx

    # Discrete branch must not push gradients into shared continuous time_embed
    cfg = ModelConfig.preset("tiny")
    model = ConDiffPlanTransformer(cfg)
    model.zero_grad()
    t = torch.tensor([5], dtype=torch.long)
    out_bits = model.forward_discrete(b_eval["coords"], t, b_eval)
    out_bits.sum().backward()
    for p in model.time_embed.parameters():
        assert p.grad is None or p.grad.norm().item() == 0.0
    assert model.discrete_head is not None and model.discrete_head.weight.grad is not None


def test_prepare_graph_for_mode_clears_stale_edge_fixed_flags() -> None:
    from condiffplan.sample import prepare_graph_for_mode

    g = _make_synthetic_graphs()[0]
    door_c = np.array([[-0.05, -0.1], [0.05, -0.1], [0.05, 0.1], [-0.05, 0.1]], dtype=np.float32)
    g.edges[0].opening_coords = [door_c]
    g.edges[0].is_fixed = True

    g_bnd = prepare_graph_for_mode(g, mode="boundary")
    assert g_bnd.edges[0].is_fixed is False
    assert g_bnd.edges[0].opening_coords is None

    g_edit = prepare_graph_for_mode(g, mode="partial_edit", fixed_rooms={"living_0", "bedroom_0"})
    assert g_edit.edges[0].is_fixed is True
    assert g_edit.edges[0].opening_coords is not None


def test_save_training_metrics_incrementing_ids(tmp_path: Path) -> None:
    import json
    from condiffplan.train import save_training_metrics

    m_dir = tmp_path / "metrics"
    id1, p1 = save_training_metrics(m_dir, {"status": "completed", "training": {"final_step": 100}})
    assert id1 == 1 and p1.name == "metrics_1.json"
    assert json.loads(p1.read_text(encoding="utf-8"))["id"] == 1

    id2, p2 = save_training_metrics(m_dir, {"status": "completed", "training": {"final_step": 200}})
    assert id2 == 2 and p2.name == "metrics_2.json"
    assert json.loads(p2.read_text(encoding="utf-8"))["id"] == 2

    # Handles non-contiguous existing IDs cleanly
    (m_dir / "metrics_5.json").write_text('{"id": 5}', encoding="utf-8")
    id3, p3 = save_training_metrics(m_dir, {"status": "early_stopped"})
    assert id3 == 6 and p3.name == "metrics_6.json"
    assert json.loads(p3.read_text(encoding="utf-8"))["id"] == 6


def test_weight_sliced_embeddings_and_packed_sdpa_exact_equivalence() -> None:
    import torch.nn.functional as F
    from condiffplan.model.embeddings import (
        CornerFeatureEmbedding,
        DiscreteCornerFeatureEmbedding,
        wall_augment,
    )

    torch.manual_seed(11)
    cfg = ModelConfig.preset("tiny")
    cfg.dropout = 0.0

    # 1. Verify no persistent buffer keys leaked into state_dict (strict checkpoint compatibility)
    model = ConDiffPlanTransformer(cfg)
    sd_keys = set(model.state_dict().keys())
    for forbidden in ("_wall_alphas", "_bit_shifts", "_freqs"):
        assert not any(k.endswith(forbidden) for k in sd_keys), f"Unexpected persistent buffer: {forbidden}"

    # 2. Verify CornerFeatureEmbedding matches dense F.one_hot + Linear forward & backward
    B, M = 3, 24
    coords = torch.randn(B, M, 2, requires_grad=True)
    elem_type = torch.randint(0, cfg.num_elem_types, (B, M))
    elem_idx = torch.randint(0, cfg.max_elements, (B, M))
    corner_idx = torch.randint(0, cfg.max_corners, (B, M))
    next_c = torch.roll(torch.arange(M), -1).unsqueeze(0).expand(B, M).clone()
    fixed_mask = torch.randint(0, 2, (B, M), dtype=torch.bool)
    norm_area = torch.rand(B, M)
    has_area = torch.randint(0, 2, (B, M), dtype=torch.bool)
    zone_id = torch.randint(0, cfg.num_zone_types, (B, M))
    role_id = torch.randint(0, cfg.num_role_types, (B, M))
    quality_score = torch.rand(B, M)
    has_quality = torch.randint(0, 2, (B, M), dtype=torch.bool)

    ce = CornerFeatureEmbedding(cfg)
    out_fast = ce(
        coords, elem_type, elem_idx, corner_idx, next_c, fixed_mask, norm_area, has_area,
        zone_id=zone_id, role_id=role_id, quality_score=quality_score, has_quality=has_quality,
    )
    out_fast.sum().backward()
    grad_w_fast = ce.proj.weight.grad.clone()
    grad_c_fast = coords.grad.clone()

    ce.zero_grad()
    coords2 = coords.detach().clone().requires_grad_(True)
    au = wall_augment(coords2, next_c, num_points=cfg.wall_aug_points)
    raw = torch.cat(
        [
            au,
            F.one_hot(elem_type, cfg.num_elem_types).float(),
            F.one_hot(elem_idx, cfg.max_elements).float(),
            F.one_hot(corner_idx, cfg.max_corners).float(),
            F.one_hot(zone_id, cfg.num_zone_types).float(),
            F.one_hot(role_id, cfg.num_role_types).float(),
            fixed_mask.float().unsqueeze(-1),
            norm_area.float().unsqueeze(-1),
            has_area.float().unsqueeze(-1),
            quality_score.float().unsqueeze(-1),
            has_quality.float().unsqueeze(-1),
        ],
        dim=-1,
    )
    out_ref = ce.norm(ce.proj(raw))
    out_ref.sum().backward()
    assert torch.allclose(out_fast, out_ref, atol=1e-5)
    assert torch.allclose(grad_w_fast, ce.proj.weight.grad, atol=1e-5)
    assert torch.allclose(grad_c_fast, coords2.grad, atol=1e-5)

    # 3. Verify DiscreteCornerFeatureEmbedding matches dense F.one_hot + Linear
    de = DiscreteCornerFeatureEmbedding(cfg)
    c_clamped = coords.detach().clamp(-1.0, 1.0)
    out_dfast = de(
        c_clamped, elem_type, elem_idx, corner_idx, next_c, fixed_mask, norm_area, has_area,
        zone_id=zone_id, role_id=role_id, quality_score=quality_score, has_quality=has_quality,
    )
    bits = coords_to_bits(c_clamped, num_bits=cfg.discrete_num_bits)
    raw_d = torch.cat(
        [
            wall_augment(c_clamped, next_c, num_points=cfg.wall_aug_points),
            bits,
            F.one_hot(elem_type, cfg.num_elem_types).float(),
            F.one_hot(elem_idx, cfg.max_elements).float(),
            F.one_hot(corner_idx, cfg.max_corners).float(),
            F.one_hot(zone_id, cfg.num_zone_types).float(),
            F.one_hot(role_id, cfg.num_role_types).float(),
            fixed_mask.float().unsqueeze(-1),
            norm_area.float().unsqueeze(-1),
            has_area.float().unsqueeze(-1),
            quality_score.float().unsqueeze(-1),
            has_quality.float().unsqueeze(-1),
        ],
        dim=-1,
    )
    out_dref = de.norm(de.proj(raw_d))
    assert torch.allclose(out_dfast, out_dref, atol=1e-5)

    # 4. Verify TriBranchAttention packed Global+Room SDPA matches separate boolean SDPA
    cfg_packed = ModelConfig.preset("tiny")
    cfg_packed.dropout = 0.0
    cfg_packed.enable_qk_norm = False
    cfg_packed.enable_branch_gates = False
    attn = TriBranchAttention(cfg_packed)
    attn.eval()
    x = torch.randn(B, M, cfg.d_model, requires_grad=True)
    pad = torch.ones(B, M, dtype=torch.bool)
    pad[0, 16:] = False
    room = torch.eye(M, dtype=torch.bool).unsqueeze(0).expand(B, M, M).clone()
    room[:, :8, :8] = True
    rel = torch.eye(M, dtype=torch.bool).unsqueeze(0).expand(B, M, M).clone()
    rel[:, :8, 8:16] = True
    rel[:, 8:16, :8] = True
    etype = torch.zeros(B, M, M, dtype=torch.long)
    etype[:, :8, 8:16] = 2
    etype[:, 8:16, :8] = 2

    out_packed = attn(x, pad, room, rel, etype)
    out_packed.sum().backward()
    gx_packed = x.grad.clone()

    x_ref = x.detach().clone().requires_grad_(True)
    diag = torch.eye(M, dtype=torch.bool).unsqueeze(0)
    vk = pad.unsqueeze(1)
    g_allow = (vk.expand(B, M, M) | diag).unsqueeze(1)
    r_allow = ((room & vk) | diag).unsqueeze(1)
    rel_allow = ((rel & vk) | diag).unsqueeze(1)
    rel_bias = attn.edge_bias(etype).permute(0, 3, 1, 2).masked_fill(~rel_allow, float("-inf"))
    qkv = attn.qkv_all(x_ref).view(B, M, 9, attn.n_heads, attn.head_dim).permute(2, 0, 3, 1, 4)
    qg, kg, vg, qr, kr, vr, qrel, krel, vrel = qkv.unbind(0)
    og = F.scaled_dot_product_attention(qg, kg, vg, attn_mask=g_allow)
    or_ = F.scaled_dot_product_attention(qr, kr, vr, attn_mask=r_allow)
    orel = F.scaled_dot_product_attention(qrel, krel, vrel, attn_mask=rel_bias)
    out_sep = attn.out_proj((og + or_ + orel).transpose(1, 2).contiguous().view(B, M, cfg.d_model))
    out_sep = out_sep * pad.unsqueeze(-1).float()
    out_sep.sum().backward()

    assert torch.allclose(out_packed, out_sep, atol=1e-5)
    assert torch.allclose(gx_packed, x_ref.grad, atol=1e-5)


def test_precompute_dihedral_variants_exact_match() -> None:
    from condiffplan.data.dataset import precompute_dihedral_variants

    g = _make_synthetic_graphs()[0]
    tok = expand_graph_to_tokens(g)
    pre = precompute_dihedral_variants(tok["coords"], tok["manifest"])
    assert pre.shape == (8, len(tok["coords"]), 2)
    for v in range(8):
        ref, _, _ = apply_dihedral_transform(tok["coords"], tok["manifest"], v & 3, bool(v >> 2))
        assert np.array_equal(pre[v], ref), f"Mismatch on dihedral variant {v}"


def test_geometric_auxiliary_losses_zero_at_gt_and_repel_overlaps_and_double_walls() -> None:
    g = _make_synthetic_graphs()[0]
    ds = ResPlanDiffusionDataset([g], is_train=False)
    batch = collate_floorplans([ds[0]])
    diff = ConditionalGaussianDiffusion(DiffusionConfig(num_timesteps=1000, geom_loss_t=200))

    x_0 = batch["coords"].clone()
    t_sub = torch.tensor([10], dtype=torch.long)

    # 1. Exact GT prediction must produce 0.0 geometric loss
    x_exact = x_0.clone().requires_grad_(True)
    loss_zero = diff._geometric_auxiliary_loss(x_exact, x_0, t_sub, batch, total_bsz=1)
    assert loss_zero.item() == 0.0

    # 2. Perturbing bedroom_0 left into living_0 (creating overlap + separating shared wall + slanting)
    # must produce strictly positive loss with finite non-zero gradients
    x_bad = x_0.clone()
    # Tokens 4..7 = living_0, tokens 8..11 = bedroom_0 (originally sharing x=0.0 wall)
    x_bad[0, 8:12, 0] -= 0.15  # overlap living_0 AND separate shared wall x=0.0
    x_bad[0, 9, 1] += 0.05     # slant horizontal edge
    x_bad.requires_grad_(True)

    loss_bad = diff._geometric_auxiliary_loss(x_bad, x_0, t_sub, batch, total_bsz=1)
    assert torch.isfinite(loss_bad)
    assert loss_bad.item() > 0.0
    loss_bad.backward()
    assert x_bad.grad is not None and torch.isfinite(x_bad.grad).all()
    assert x_bad.grad[0, 8:12].norm().item() > 0.0

    # 3. Verify Shoelace area loss & all-room compactness supervise balconies too
    bnd = np.array([[-0.7, -0.7], [0.7, -0.7], [0.7, 0.7], [-0.7, 0.7]], dtype=np.float32)
    liv = np.array([[-0.7, -0.7], [0.7, -0.7], [0.7, 0.7], [-0.7, 0.7]], dtype=np.float32)
    bal = np.array([[-0.4, -0.95], [0.4, -0.95], [0.4, -0.7], [-0.4, -0.7]], dtype=np.float32)
    g_bal = FloorplanGraph(
        nodes=[
            RoomNode("living_0", "living", coords=liv, target_area=1.0),
            RoomNode("balcony_0", "balcony", coords=bal, target_area=0.35),
        ],
        edges=[ConnectionEdge("living_0", "balcony_0", "via_door", count=1)],
        boundary=BoundarySpec(coords=bnd, is_fixed=True),
    )
    ds_b = ResPlanDiffusionDataset([g_bal], is_train=False)
    b_bal = collate_floorplans([ds_b[0]])
    xb0 = b_bal["coords"].clone()
    assert diff._geometric_auxiliary_loss(xb0.clone().requires_grad_(True), xb0, t_sub, b_bal, total_bsz=1).item() == 0.0

    # Squash balcony_0 (elem_type == 5) into a thin sliver -> must incur strictly positive area + compactness loss
    xb_sliver = xb0.clone()
    is_bal_tok = b_bal["elem_type"][0] == 5
    xb_sliver[0, is_bal_tok, 1] = torch.clamp(xb_sliver[0, is_bal_tok, 1], min=-0.74)
    xb_sliver.requires_grad_(True)
    loss_sliver = diff._geometric_auxiliary_loss(xb_sliver, xb0, t_sub, b_bal, total_bsz=1)
    assert loss_sliver.item() > 0.0
    loss_sliver.backward()
    assert xb_sliver.grad[0, is_bal_tok].norm().item() > 0.0


def test_architectural_decomposition_wet_walls_cfg_and_legacy_checkpoint_compat(tmp_path: Path) -> None:
    """Verify circulation decomposition, wet_wall/zone/role/quality scoring, CFG sampling, and legacy ckpt loading."""
    from shapely.geometry import Polygon
    from condiffplan.config import DataConfig
    from condiffplan.data.preprocess import (
        decompose_living_circulation,
        infer_zones_and_roles,
    )

    # 1. Synthetic sprawling L+corridor living polygon with a narrow bedroom hallway arm + foyer neck
    # Main lounge [2..8, 2..8] (6x6=36) + bedroom hallway [8..12, 4..5.4] (4x1.4=5.6) + foyer [0..2, 4..5.5] (2x1.5=3.0)
    from shapely.ops import unary_union
    lounge = Polygon([(2, 2), (8, 2), (8, 8), (2, 8)])
    hall = Polygon([(8, 4), (12, 4), (12, 5.4), (8, 5.4)])
    vest = Polygon([(0, 4), (2, 4), (2, 5.5), (0, 5.5)])
    sprawling_living = unary_union([lounge, hall, vest])

    bed0 = Polygon([(8, 5.4), (12, 5.4), (12, 8.5), (8, 8.5)])
    bed1 = Polygon([(8, 1.0), (12, 1.0), (12, 4.0), (8, 4.0)])
    fd_poly = Polygon([(-0.1, 4.3), (0.2, 4.3), (0.2, 5.2), (-0.1, 5.2)])

    room_polys = {"living_0": sprawling_living, "bedroom_0": bed0, "bedroom_1": bed1}
    room_types = {"living_0": "living", "bedroom_0": "bedroom", "bedroom_1": "bedroom"}
    split_parent_map = {k: [k] for k in room_polys}
    extra_adj: list[tuple[str, str]] = []

    decompose_living_circulation(
        room_polys=room_polys,
        room_types=room_types,
        split_parent_map=split_parent_map,
        extra_adj_pairs=extra_adj,
        fd_polys=[fd_poly],
        plan_area=100.0,
        wall_depth=0.2,
        buf=0.25,
    )
    assert "corridor" in room_types.values(), f"Expected corridor decomposition, got {room_types}"
    assert "foyer" in room_types.values(), f"Expected foyer decomposition, got {room_types}"

    # 2. Zone & role inference + wet_wall edge + CFG sampling
    g_arch = FloorplanGraph(
        nodes=[
            RoomNode("foyer_0", "foyer", target_area=0.25, has_front_door=True),
            RoomNode("living_0", "living", target_area=0.55, num_exterior_windows=2),
            RoomNode("corridor_0", "corridor", target_area=0.30),
            RoomNode("bedroom_0", "bedroom", target_area=0.45, num_exterior_windows=1),
            RoomNode("bedroom_1", "bedroom", target_area=0.38, num_exterior_windows=1),
            RoomNode("bathroom_0", "bathroom", target_area=0.24, num_exterior_windows=1),
            RoomNode("bathroom_1", "bathroom", target_area=0.22, num_exterior_windows=1),
            RoomNode("bathroom_2", "bathroom", target_area=0.18),
        ],
        edges=[
            ConnectionEdge("foyer_0", "living_0", "adjacency"),
            ConnectionEdge("foyer_0", "bathroom_2", "via_door"),
            ConnectionEdge("living_0", "corridor_0", "adjacency"),
            ConnectionEdge("corridor_0", "bedroom_0", "via_door"),
            ConnectionEdge("corridor_0", "bedroom_1", "via_door"),
            ConnectionEdge("corridor_0", "bathroom_1", "via_door"),
            ConnectionEdge("bedroom_0", "bathroom_0", "via_door"),
            ConnectionEdge("bathroom_0", "bathroom_1", "wet_wall"),
        ],
        boundary=BoundarySpec(num_corners=8, is_fixed=False),
        quality_score=1.0,
    )
    zones, roles = infer_zones_and_roles(g_arch.nodes, g_arch.edges)
    assert zones["foyer_0"] == "circulation" and zones["corridor_0"] == "circulation"
    assert roles["bedroom_0"] == "master" and roles["bedroom_1"] == "standard"
    assert roles["bathroom_0"] == "ensuite" and roles["bathroom_1"] == "shared" and roles["bathroom_2"] == "powder"

    # Batched CFG sampling with guidance_scale=1.8
    cfg_v2 = ModelConfig.preset("tiny")
    model_v2 = ConDiffPlanTransformer(cfg_v2)
    diff_v2 = ConditionalGaussianDiffusion(DiffusionConfig(num_timesteps=12, discrete_sample_t=4))
    pipe_v2 = ConDiffPlanPipeline(model_v2, diff_v2, device="cpu")
    plan_cfg = pipe_v2.generate(g_arch, num_candidates=2, sampler="ddim", num_steps=4, seed=9, guidance_scale=1.8)
    assert len(plan_cfg.rooms) == len(g_arch.nodes)

    # 3. Quality-weighted BucketBatchSampler
    sampler = BucketBatchSampler(lengths=[40, 42, 44, 46, 80, 82], batch_size=2, weights=[0.1, 0.1, 0.1, 1.0, 1.0, 1.0], seed=5)
    batches = list(sampler)
    assert len(batches) == 3

    # 4. Legacy 11-class / 8-edge / enable_arch_cond=False checkpoint still loads & generates cleanly!
    legacy_cfg = ModelConfig.preset("tiny")
    legacy_cfg.num_elem_types = 11
    legacy_cfg.num_rel_edge_types = 8
    legacy_cfg.max_elements = 64
    legacy_cfg.enable_arch_cond = False
    legacy_cfg.enable_spatial_bias = False
    legacy_cfg.enable_hop_bias = False
    legacy_cfg.enable_qk_norm = False
    legacy_cfg.enable_branch_gates = False
    legacy_model = ConDiffPlanTransformer(legacy_cfg)
    legacy_dict = legacy_cfg.to_dict()
    for drop_k in (
        "enable_arch_cond",
        "enable_spatial_bias",
        "enable_hop_bias",
        "enable_qk_norm",
        "enable_branch_gates",
    ):
        legacy_dict.pop(drop_k, None)  # simulate pre-v2/v4 checkpoint missing keys
    ckpt_path = tmp_path / "legacy_11class.pt"
    torch.save(
        {
            "model_state_dict": legacy_model.state_dict(),
            "model_config": legacy_dict,
            "diffusion_config": DiffusionConfig(num_timesteps=12, discrete_sample_t=4).to_dict(),
        },
        ckpt_path,
    )
    legacy_pipe = ConDiffPlanPipeline.from_checkpoint(ckpt_path, device="cpu")
    assert legacy_pipe.model.cfg.enable_arch_cond is False
    assert legacy_pipe.model.cfg.enable_spatial_bias is False
    assert legacy_pipe.model.cfg.enable_hop_bias is False
    g_legacy = _make_synthetic_graphs()[0]
    out_legacy = legacy_pipe.generate(g_legacy, num_candidates=1, sampler="ddim", num_steps=4, seed=3)
    assert len(out_legacy.rooms) == len(g_legacy.nodes)


def test_v4_default_large_presets_spatial_hop_bias_and_exact_sdf_door_losses() -> None:
    """Verify v4 12L×768d default preset, 2D spatial + graph hop bias, exact SDF concave/overlap losses, and door-wall coupling."""
    # 1. Preset specs & VRAM scaling for ~231M default model
    cfg_def = ModelConfig.preset("default")
    assert cfg_def.n_layers == 12 and cfg_def.d_model == 768 and cfg_def.n_heads == 12
    assert cfg_def.discrete_n_layers == 4 and cfg_def.max_elements == 80
    assert cfg_def.enable_spatial_bias and cfg_def.enable_hop_bias and cfg_def.enable_qk_norm
    cfg_lg = ModelConfig.preset("large")
    assert cfg_lg.n_layers == 10 and cfg_lg.d_model == 640 and cfg_lg.n_heads == 10
    assert resolve_micro_batch_size(64, total_vram_gb=24.0, device_type="cuda", model_params=230_000_000) == (64, 1)
    assert resolve_micro_batch_size(64, total_vram_gb=16.0, device_type="cuda", model_params=230_000_000) == (32, 2)
    assert resolve_micro_batch_size(64, total_vram_gb=8.0, device_type="cuda", model_params=230_000_000) == (16, 4)

    # 2. L-shaped boundary + L-shaped living room wrapping a bedroom (tests concave SDF blind spots)
    bnd_l = np.array(
        [[-0.8, -0.8], [0.8, -0.8], [0.8, 0.0], [0.0, 0.0], [0.0, 0.8], [-0.8, 0.8]],
        dtype=np.float32,
    )
    living_l = np.array(
        [[-0.8, -0.8], [0.8, -0.8], [0.8, 0.0], [-0.3, 0.0], [-0.3, 0.8], [-0.8, 0.8]],
        dtype=np.float32,
    )
    bed_in = np.array([[-0.3, 0.0], [0.0, 0.0], [0.0, 0.8], [-0.3, 0.8]], dtype=np.float32)
    door_c = np.array([[-0.32, 0.25], [-0.28, 0.25], [-0.28, 0.55], [-0.32, 0.55]], dtype=np.float32)

    g_l = FloorplanGraph(
        nodes=[
            RoomNode("living_0", "living", coords=living_l, target_area=0.7),
            RoomNode("bedroom_0", "bedroom", coords=bed_in, target_area=0.3),
        ],
        edges=[ConnectionEdge("living_0", "bedroom_0", type="via_door", count=1, opening_coords=[door_c])],
        boundary=BoundarySpec(coords=bnd_l, is_fixed=True),
    )
    ds_l = ResPlanDiffusionDataset([g_l], is_train=False, compact_masks=True)
    batch_l = collate_floorplans([ds_l[0]])
    assert "elem_hop_dist" in batch_l

    diff_sdf = ConditionalGaussianDiffusion(
        DiffusionConfig(num_timesteps=1000, geom_loss_t=400, sdf_grid_res=24)
    )
    x_0 = batch_l["coords"].clone()
    t_sub = torch.tensor([10], dtype=torch.long)

    # Exact GT -> strictly 0.0 loss (including exact polygon SDF + door-wall + doorway span!)
    loss_gt = diff_sdf._geometric_auxiliary_loss(x_0.clone().requires_grad_(True), x_0, t_sub, batch_l, total_bsz=1)
    assert loss_gt.item() == 0.0

    # Push bedroom_0 into the concave cutout [0.2..0.5, 0.0..0.8] (still inside boundary's outer BBox [-0.8..0.8]!)
    # Old bbox-only boundary loss gave 0.0; exact SDF concave boundary loss MUST catch it!
    x_leak = x_0.clone()
    bed_mask = batch_l["elem_type"][0] == 2
    x_leak[0, bed_mask, 0] += 0.50
    x_leak.requires_grad_(True)
    loss_leak = diff_sdf._geometric_auxiliary_loss(x_leak, x_0, t_sub, batch_l, total_bsz=1)
    assert torch.isfinite(loss_leak) and loss_leak.item() > 0.0
    loss_leak.backward()
    assert x_leak.grad is not None and x_leak.grad[0, bed_mask].norm().item() > 0.0

    # Move door away from shared wall -> door-wall coupling must push finite gradients into door & rooms
    x_bad_door = x_0.clone()
    door_mask = batch_l["elem_type"][0] == 9
    x_bad_door[0, door_mask, 0] += 0.45
    x_bad_door.requires_grad_(True)
    loss_dw = diff_sdf._geometric_auxiliary_loss(x_bad_door, x_0, t_sub, batch_l, total_bsz=1)
    assert torch.isfinite(loss_dw) and loss_dw.item() > 0.0
    loss_dw.backward()
    assert x_bad_door.grad is not None and x_bad_door.grad[0, door_mask].norm().item() > 0.0

    # 3. Forward & backward pass with spatial + hop bias + QK-Norm + branch gates + Min-SNR-5
    cfg_t = ModelConfig.preset("tiny")
    model_t = ConDiffPlanTransformer(cfg_t)
    loss_tr = diff_sdf.training_loss(model_t, batch_l, t=torch.tensor([15], dtype=torch.long))
    assert torch.isfinite(loss_tr) and loss_tr.item() > 0.0
    loss_tr.backward()
    assert model_t.spatial_bias is not None and model_t.hop_bias is not None
    assert model_t.hop_bias.weight.grad is not None and torch.isfinite(model_t.hop_bias.weight.grad).all()


def test_sdpa_biases_have_contiguous_last_dim_with_grad_checkpointing() -> None:
    """Every SDPA additive attention bias must keep stride(-1) == 1 (including under grad checkpointing)."""
    import torch.nn.functional as F

    graphs = _make_synthetic_graphs()
    ds = ResPlanDiffusionDataset(graphs, is_train=False, compact_masks=True)
    # Single-sample batch (B=1) with non-multiple-of-8 token count exercises the exact
    # Inductor + grad_checkpointing SDPA efficient-attention bias contiguity requirement.
    batch = collate_floorplans([ds[0]])
    cfg = ModelConfig.preset("tiny")
    cfg.dropout = 0.1
    cfg.grad_checkpointing = True
    model = ConDiffPlanTransformer(cfg)
    model.train()

    orig_sdpa = F.scaled_dot_product_attention
    checked = 0

    def _spy_sdpa(q, k, v, attn_mask=None, **kw):
        nonlocal checked
        if attn_mask is not None:
            assert attn_mask.stride(-1) == 1, f"SDPA bias last dim must be contiguous, got stride={attn_mask.stride()}"
            checked += 1
        return orig_sdpa(q, k, v, attn_mask=attn_mask, **kw)

    t = torch.tensor([5], dtype=torch.long)
    F.scaled_dot_product_attention = _spy_sdpa
    try:
        out_cont = model(batch["coords"], t, batch)
        out_disc = model.forward_discrete(batch["coords"], t, batch)
        (out_cont.sum() + out_disc.sum()).backward()
    finally:
        F.scaled_dot_product_attention = orig_sdpa

    assert checked >= 6
    assert model.spatial_bias is not None and model.hop_bias is not None
    assert model.hop_bias.weight.grad is not None and torch.isfinite(model.hop_bias.weight.grad).all()
    assert model.discrete_hop_bias is not None
    assert model.discrete_hop_bias.weight.grad is not None and torch.isfinite(model.discrete_hop_bias.weight.grad).all()
