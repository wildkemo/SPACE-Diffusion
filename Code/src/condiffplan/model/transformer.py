"""ConDiffPlan Transformer denoiser backbone with AdaLN-Zero and HouseDiffusion discrete branch."""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint

from condiffplan.config import ModelConfig
from condiffplan.data.dataset import materialize_attention_masks_gpu, materialize_hop_dist_gpu
from condiffplan.model.attention import (
    TriBranchAttention,
    _active_compute_dtype,
    prepare_tri_branch_masks,
)
from condiffplan.model.embeddings import (
    CornerFeatureEmbedding,
    DiscreteCornerFeatureEmbedding,
    SinusoidalTimestepEmbedding,
)


def _modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return x * (1.0 + scale.unsqueeze(1)) + shift.unsqueeze(1)


class SpatialProximityBias(nn.Module):
    """Timestep-gated 2D pairwise geometric attention bias for Global self-attention.

    Gives every corner direct spatial visibility of nearby/colliding corners from other rooms,
    scaling smoothly to large 14-20 room floorplans (200-350 tokens).
    """

    def __init__(self, d_model: int, n_heads: int, hidden_dim: int = 32) -> None:
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(6, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, n_heads),
        )
        # Zero-init final layer so global attention starts unbiased at step 0
        nn.init.zeros_(self.mlp[2].weight)
        nn.init.zeros_(self.mlp[2].bias)
        self.t_gate = nn.Sequential(
            nn.SiLU(),
            nn.Linear(d_model, n_heads),
        )

    def forward(
        self,
        coords: torch.Tensor,
        t_emb: torch.Tensor,
        padding_mask: torch.Tensor,
        out_dtype: torch.dtype,
    ) -> torch.Tensor:
        """Compute contiguous [B, H, M, M] additive spatial attention bias (stride[-1] == 1).

        Computes the 2-layer MLP in channels-first [B, C, M*M] layout via batched GEMMs
        instead of NHWC .permute(0, 3, 1, 2) so Inductor+grad_checkpointing SDPA
        recomputation always receives a bias with contiguous last dimension.
        """
        bsz, seqlen, _ = coords.shape
        c = coords.float()
        delta = c.unsqueeze(1) - c.unsqueeze(2)  # [B, M, M, 2] (p_j - p_i)
        dx = delta[..., 0]
        dy = delta[..., 1]
        d2 = dx * dx + dy * dy
        d = torch.sqrt(d2 + 1e-6)
        feats = (
            torch.stack(
                [
                    dx,
                    dy,
                    d,
                    torch.log1p(d),
                    torch.exp(-d2 / 0.05),
                    torch.exp(-d2 / 0.25),
                ],
                dim=1,
            )
            .to(out_dtype)
            .reshape(bsz, 6, seqlen * seqlen)
        )  # [B, 6, M*M]

        lin1: nn.Linear = self.mlp[0]  # type: ignore[assignment]
        lin2: nn.Linear = self.mlp[2]  # type: ignore[assignment]
        w1 = lin1.weight.to(out_dtype).unsqueeze(0).expand(bsz, -1, -1)
        b1 = lin1.bias.to(out_dtype).view(1, -1, 1)
        w2 = lin2.weight.to(out_dtype).unsqueeze(0).expand(bsz, -1, -1)
        b2 = lin2.bias.to(out_dtype).view(1, -1, 1)
        # Use explicit torch.bmm (not 2D@3D torch.matmul, which PyTorch decomposes into
        # transposed aten.mm -> stride[-1]=H) so output is natively contiguous [B, H, M, M].
        h = F.silu(torch.bmm(w1, feats) + b1)  # [B, hidden, M*M]
        bias = (torch.bmm(w2, h) + b2).view(bsz, -1, seqlen, seqlen)  # [B, H, M, M]
        gate = torch.sigmoid(self.t_gate(t_emb)).to(out_dtype).unsqueeze(-1).unsqueeze(-1)  # [B, H, 1, 1]
        valid = (padding_mask.unsqueeze(2) & padding_mask.unsqueeze(1)).unsqueeze(1)
        return (bias * gate).masked_fill(~valid, 0.0)


class ConDiffPlanBlock(nn.Module):
    """Transformer block combining TriBranchAttention, FFN, and AdaLN-Zero timestep conditioning."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(cfg.d_model, elementwise_affine=False)
        self.attn = TriBranchAttention(cfg)
        self.norm2 = nn.LayerNorm(cfg.d_model, elementwise_affine=False)
        self.ffn = nn.Sequential(
            nn.Linear(cfg.d_model, cfg.d_ff),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.d_ff, cfg.d_model),
            nn.Dropout(cfg.dropout),
        )
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(cfg.d_model, 6 * cfg.d_model),
        )
        # Initialize modulation projection to zero so block acts as identity at start of training
        nn.init.zeros_(self.adaLN_modulation[1].weight)
        nn.init.zeros_(self.adaLN_modulation[1].bias)

    def forward(
        self,
        x: torch.Tensor,
        t_emb: torch.Tensor,
        padding_mask: torch.Tensor,
        room_mask: torch.Tensor,
        rel_mask: torch.Tensor,
        rel_edge_type: torch.Tensor,
        precomputed_masks: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        pad_mask_f: Optional[torch.Tensor] = None,
        rel_edge_oh: Optional[torch.Tensor] = None,
        global_extra_bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
            self.adaLN_modulation(t_emb).chunk(6, dim=-1)
        )
        pf = pad_mask_f if pad_mask_f is not None else padding_mask.unsqueeze(-1).to(x.dtype)
        h_attn = self.attn(
            _modulate(self.norm1(x), shift_msa, scale_msa),
            padding_mask=padding_mask,
            room_mask=room_mask,
            rel_mask=rel_mask,
            rel_edge_type=rel_edge_type,
            precomputed_masks=precomputed_masks,
            pad_mask_f=pf,
            rel_edge_oh=rel_edge_oh,
            global_extra_bias=global_extra_bias,
        )
        x = x + gate_msa.unsqueeze(1) * h_attn
        h_ffn = self.ffn(_modulate(self.norm2(x), shift_mlp, scale_mlp))
        x = x + gate_mlp.unsqueeze(1) * h_ffn
        return x * pf


class ConDiffPlanTransformer(nn.Module):
    """Full ConDiffPlan vector conditional diffusion Transformer with optional discrete branch."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.enable_discrete = bool(cfg.enable_discrete)
        self.enable_spatial_bias = bool(getattr(cfg, "enable_spatial_bias", False))
        self.enable_hop_bias = bool(getattr(cfg, "enable_hop_bias", False))
        self.max_hop_dist = int(getattr(cfg, "max_hop_dist", 5))
        self.corner_embed = CornerFeatureEmbedding(cfg)
        self.time_embed = SinusoidalTimestepEmbedding(cfg.d_model)
        self.blocks = nn.ModuleList([ConDiffPlanBlock(cfg) for _ in range(cfg.n_layers)])

        if self.enable_spatial_bias:
            self.spatial_bias = SpatialProximityBias(cfg.d_model, cfg.n_heads)
        else:
            self.spatial_bias = None
        if self.enable_hop_bias:
            self.hop_bias = nn.Embedding(self.max_hop_dist + 1, cfg.n_heads)
            nn.init.zeros_(self.hop_bias.weight)
        else:
            self.hop_bias = None

        self.final_norm = nn.LayerNorm(cfg.d_model, elementwise_affine=False)
        self.final_adaLN = nn.Sequential(
            nn.SiLU(),
            nn.Linear(cfg.d_model, 2 * cfg.d_model),
        )
        nn.init.zeros_(self.final_adaLN[1].weight)
        nn.init.zeros_(self.final_adaLN[1].bias)

        self.noise_head = nn.Linear(cfg.d_model, 2)

        # HouseDiffusion Discrete Denoising Branch (Section 4.2, Eq. 4)
        if self.enable_discrete:
            self.discrete_embed = DiscreteCornerFeatureEmbedding(cfg)
            self.discrete_blocks = nn.ModuleList(
                [ConDiffPlanBlock(cfg) for _ in range(cfg.discrete_n_layers)]
            )
            if self.enable_spatial_bias:
                self.discrete_spatial_bias = SpatialProximityBias(cfg.d_model, cfg.n_heads)
            else:
                self.discrete_spatial_bias = None
            if self.enable_hop_bias:
                self.discrete_hop_bias = nn.Embedding(self.max_hop_dist + 1, cfg.n_heads)
                nn.init.zeros_(self.discrete_hop_bias.weight)
            else:
                self.discrete_hop_bias = None
            self.discrete_final_norm = nn.LayerNorm(cfg.d_model, elementwise_affine=False)
            self.discrete_final_adaLN = nn.Sequential(
                nn.SiLU(),
                nn.Linear(cfg.d_model, 2 * cfg.d_model),
            )
            nn.init.zeros_(self.discrete_final_adaLN[1].weight)
            nn.init.zeros_(self.discrete_final_adaLN[1].bias)
            self.discrete_head = nn.Linear(cfg.d_model, cfg.discrete_out_dim)
        else:
            self.discrete_embed = None
            self.discrete_blocks = None
            self.discrete_spatial_bias = None
            self.discrete_hop_bias = None
            self.discrete_final_norm = None
            self.discrete_final_adaLN = None
            self.discrete_head = None

    def _build_global_extra_bias(
        self,
        coords: torch.Tensor,
        t_emb: torch.Tensor,
        padding_mask: torch.Tensor,
        batch: Dict[str, torch.Tensor],
        attn_dtype: torch.dtype,
        spatial_mod: Optional[SpatialProximityBias],
        hop_emb: Optional[nn.Embedding],
    ) -> Optional[torch.Tensor]:
        extra: Optional[torch.Tensor] = None
        if spatial_mod is not None:
            extra = spatial_mod(coords, t_emb, padding_mask, out_dtype=attn_dtype)
        if hop_emb is not None:
            hop_dist = materialize_hop_dist_gpu(batch, max_hop_dist=self.max_hop_dist)
            if hop_dist is not None:
                bsz, seqlen, _ = hop_dist.shape
                num_hops = self.max_hop_dist + 1
                h_ids = torch.arange(num_hops, device=hop_dist.device, dtype=hop_dist.dtype).view(1, num_hops, 1)
                hop_oh = (hop_dist.reshape(bsz, 1, seqlen * seqlen) == h_ids).to(attn_dtype)  # [B, C, M*M]
                w_hop = hop_emb.weight.t().to(attn_dtype).unsqueeze(0).expand(bsz, -1, -1)
                hb = torch.bmm(w_hop, hop_oh).view(bsz, hop_emb.embedding_dim, seqlen, seqlen)
                extra = hb if extra is None else (extra + hb)
        return extra

    def _run_block(
        self,
        blk: ConDiffPlanBlock,
        x: torch.Tensor,
        t_emb: torch.Tensor,
        padding_mask: torch.Tensor,
        room_mask: torch.Tensor,
        rel_mask: torch.Tensor,
        rel_edge_type: torch.Tensor,
        precomputed_masks: Tuple[torch.Tensor, torch.Tensor],
        pad_mask_f: torch.Tensor,
        rel_edge_oh: torch.Tensor,
        global_extra_bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if self.training and self.cfg.grad_checkpointing:
            return grad_checkpoint(
                blk,
                x,
                t_emb,
                padding_mask,
                room_mask,
                rel_mask,
                rel_edge_type,
                precomputed_masks,
                pad_mask_f,
                rel_edge_oh,
                global_extra_bias,
                use_reentrant=False,
            )
        return blk(
            x=x,
            t_emb=t_emb,
            padding_mask=padding_mask,
            room_mask=room_mask,
            rel_mask=rel_mask,
            rel_edge_type=rel_edge_type,
            precomputed_masks=precomputed_masks,
            pad_mask_f=pad_mask_f,
            rel_edge_oh=rel_edge_oh,
            global_extra_bias=global_extra_bias,
        )

    def forward(
        self,
        coords_t: torch.Tensor,
        timesteps: torch.Tensor,
        batch: Dict[str, torch.Tensor],
    ) -> torch.Tensor:
        """Continuous denoising branch: predict noise epsilon_theta(P^t_{i,j}, t) of shape [B, M, 2]."""
        padding_mask = batch["padding_mask"]
        room_mask, rel_mask, rel_edge_type = materialize_attention_masks_gpu(batch)

        x = self.corner_embed(
            coords_t=coords_t,
            elem_type=batch["elem_type"],
            elem_idx=batch["elem_idx"],
            corner_idx=batch["corner_idx"],
            next_corner_idx=batch["next_corner_idx"],
            fixed_mask=batch["fixed_mask"],
            norm_area=batch["norm_area"],
            has_area=batch["has_area"],
            zone_id=batch.get("zone_id"),
            role_id=batch.get("role_id"),
            quality_score=batch.get("quality_score"),
            has_quality=batch.get("has_quality"),
        )
        t_emb = self.time_embed(timesteps)
        attn_dtype = _active_compute_dtype(x)
        edge_ids = rel_edge_type if rel_edge_type.dtype == torch.long else rel_edge_type.long()
        bsz, seqlen = padding_mask.shape
        e_classes = torch.arange(
            self.cfg.num_rel_edge_types, device=edge_ids.device, dtype=edge_ids.dtype
        ).view(1, self.cfg.num_rel_edge_types, 1)
        rel_edge_oh = (edge_ids.reshape(bsz, 1, seqlen * seqlen) == e_classes).to(attn_dtype)
        precomputed_masks = prepare_tri_branch_masks(padding_mask, room_mask, rel_mask, dtype=attn_dtype)
        pad_mask_f = padding_mask.unsqueeze(-1).to(x.dtype)
        global_extra_bias = self._build_global_extra_bias(
            coords=coords_t,
            t_emb=t_emb,
            padding_mask=padding_mask,
            batch=batch,
            attn_dtype=attn_dtype,
            spatial_mod=self.spatial_bias,
            hop_emb=self.hop_bias,
        )

        for blk in self.blocks:
            x = self._run_block(
                blk=blk,
                x=x,
                t_emb=t_emb,
                padding_mask=padding_mask,
                room_mask=room_mask,
                rel_mask=rel_mask,
                rel_edge_type=edge_ids,
                precomputed_masks=precomputed_masks,
                pad_mask_f=pad_mask_f,
                rel_edge_oh=rel_edge_oh,
                global_extra_bias=global_extra_bias,
            )

        shift_f, scale_f = self.final_adaLN(t_emb).chunk(2, dim=-1)
        x = _modulate(self.final_norm(x), shift_f, scale_f)
        pred_noise = self.noise_head(x)
        return pred_noise * padding_mask.unsqueeze(-1).to(pred_noise.dtype)

    def forward_discrete(
        self,
        coords_0: torch.Tensor,
        timesteps: torch.Tensor,
        batch: Dict[str, torch.Tensor],
    ) -> torch.Tensor:
        """Discrete denoising branch: predict binary-encoded x_0 of shape [B, M, 2 * num_bits]."""
        if not self.enable_discrete or self.discrete_embed is None or self.discrete_blocks is None:
            raise RuntimeError("Discrete branch is disabled on this model (enable_discrete=False).")

        padding_mask = batch["padding_mask"]
        room_mask, rel_mask, rel_edge_type = materialize_attention_masks_gpu(batch)

        x = self.discrete_embed(
            coords_0=coords_0,
            elem_type=batch["elem_type"],
            elem_idx=batch["elem_idx"],
            corner_idx=batch["corner_idx"],
            next_corner_idx=batch["next_corner_idx"],
            fixed_mask=batch["fixed_mask"],
            norm_area=batch["norm_area"],
            has_area=batch["has_area"],
            zone_id=batch.get("zone_id"),
            role_id=batch.get("role_id"),
            quality_score=batch.get("quality_score"),
            has_quality=batch.get("has_quality"),
        )
        # Detach shared timestep embedding so sparse low-t discrete gradients never destabilize
        # the continuous branch's time_embed MLP (discrete blocks have their own AdaLN MLPs).
        t_emb = self.time_embed(timesteps).detach()
        attn_dtype = _active_compute_dtype(x)
        edge_ids = rel_edge_type if rel_edge_type.dtype == torch.long else rel_edge_type.long()
        bsz, seqlen = padding_mask.shape
        e_classes = torch.arange(
            self.cfg.num_rel_edge_types, device=edge_ids.device, dtype=edge_ids.dtype
        ).view(1, self.cfg.num_rel_edge_types, 1)
        rel_edge_oh = (edge_ids.reshape(bsz, 1, seqlen * seqlen) == e_classes).to(attn_dtype)
        precomputed_masks = prepare_tri_branch_masks(padding_mask, room_mask, rel_mask, dtype=attn_dtype)
        pad_mask_f = padding_mask.unsqueeze(-1).to(x.dtype)
        global_extra_bias = self._build_global_extra_bias(
            coords=coords_0,
            t_emb=t_emb,
            padding_mask=padding_mask,
            batch=batch,
            attn_dtype=attn_dtype,
            spatial_mod=self.discrete_spatial_bias,
            hop_emb=self.discrete_hop_bias,
        )

        for blk in self.discrete_blocks:
            x = self._run_block(
                blk=blk,
                x=x,
                t_emb=t_emb,
                padding_mask=padding_mask,
                room_mask=room_mask,
                rel_mask=rel_mask,
                rel_edge_type=edge_ids,
                precomputed_masks=precomputed_masks,
                pad_mask_f=pad_mask_f,
                rel_edge_oh=rel_edge_oh,
                global_extra_bias=global_extra_bias,
            )

        assert self.discrete_final_adaLN is not None
        assert self.discrete_final_norm is not None
        assert self.discrete_head is not None
        shift_f, scale_f = self.discrete_final_adaLN(t_emb).chunk(2, dim=-1)
        x = _modulate(self.discrete_final_norm(x), shift_f, scale_f)
        pred_bits = self.discrete_head(x)
        return pred_bits * padding_mask.unsqueeze(-1).to(pred_bits.dtype)
