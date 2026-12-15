"""Tri-branch masked multi-head self-attention for ConDiffPlan (Section 3.4.3).

Combines three parallel attention branches in every layer:
  1. Global self-attention (all valid corners attend to all valid corners)
  2. Room-wise self-attention (corners attend only to corners within the same polygon)
  3. Relational self-attention (corners attend to connected rooms/openings/boundary
     with a learnable per-head bias indexed by typed relational edges)
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from condiffplan.config import ModelConfig


def _active_compute_dtype(x: torch.Tensor) -> torch.dtype:
    """Return active CUDA autocast dtype (bf16/fp16) when enabled, else x.dtype.

    Under AMP, nn.LayerNorm outputs float32 even though Linear/SDPA run in bf16/fp16.
    Using the active autocast dtype ensures attention masks and edge_bias match q/k/v
    so PyTorch SDPA dispatches fused bf16/fp16 kernels instead of falling back to FP32 Math.
    """
    if x.is_cuda and torch.is_autocast_enabled("cuda"):
        return torch.get_autocast_dtype("cuda")
    return x.dtype


def prepare_tri_branch_masks(
    padding_mask: torch.Tensor,
    room_mask: torch.Tensor,
    rel_mask: torch.Tensor,
    dtype: Optional[torch.dtype] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Precompute contiguous additive float SDPA attention masks once per forward pass.

    Packing Global + Room into a single `[2*B, 1, M, M]` float mask (0.0 allowed, -inf masked)
    lets PyTorch CUDA SDPA dispatch fused Memory-Efficient / cuDNN kernels instead of falling
    back to the unfused Math backend on boolean masks, while halving Global+Room kernel launches.

    Returns:
        gr_bias:       [2*B, 1, M, M] additive float mask (first B = Global, next B = Room)
        rel_mask_bias: [B, 1, M, M] additive float mask for Relational attention
    """
    bsz, seqlen = padding_mask.shape
    mask_dtype = dtype if dtype is not None else torch.float32
    diag = torch.eye(seqlen, device=padding_mask.device, dtype=torch.bool).unsqueeze(0)  # [1, M, M]

    valid_keys = padding_mask.unsqueeze(1)  # [B, 1, M]
    global_allow = valid_keys.expand(bsz, seqlen, seqlen) | diag
    room_allow = (room_mask & valid_keys) | diag
    rel_allow = (rel_mask & valid_keys) | diag

    gr_allow = torch.cat([global_allow, room_allow], dim=0).unsqueeze(1)  # [2*B, 1, M, M]
    gr_bias = torch.zeros(gr_allow.shape, device=padding_mask.device, dtype=mask_dtype)
    gr_bias = gr_bias.masked_fill(~gr_allow, float("-inf"))

    rel_mask_bias = torch.zeros((bsz, 1, seqlen, seqlen), device=padding_mask.device, dtype=mask_dtype)
    rel_mask_bias = rel_mask_bias.masked_fill(~rel_allow.unsqueeze(1), float("-inf"))
    return gr_bias, rel_mask_bias


class _HeadRMSNorm(nn.Module):
    """Per-head RMSNorm for QK-Norm stability in deep Transformers on long corner sequences."""

    def __init__(self, head_dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(head_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_f = x.float()
        rms = torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x_f * rms).to(x.dtype) * self.weight.to(x.dtype)


class TriBranchAttention(nn.Module):
    """Three-way multi-head self-attention with optional QK-Norm, branch gates, and 2D/hop global bias."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        if cfg.d_model % cfg.n_heads != 0:
            raise ValueError(f"d_model ({cfg.d_model}) must be divisible by n_heads ({cfg.n_heads})")

        self.d_model = cfg.d_model
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.d_model // cfg.n_heads
        self.dropout_p = cfg.dropout
        self.enable_qk_norm = bool(getattr(cfg, "enable_qk_norm", False))
        self.enable_branch_gates = bool(getattr(cfg, "enable_branch_gates", False))

        # Fused Q, K, V projection for all 3 branches (Global + Room + Relational) in 1 GEMM
        self.qkv_all = nn.Linear(cfg.d_model, 9 * cfg.d_model)

        if self.enable_qk_norm:
            self.q_norm_g = _HeadRMSNorm(self.head_dim)
            self.k_norm_g = _HeadRMSNorm(self.head_dim)
            self.q_norm_r = _HeadRMSNorm(self.head_dim)
            self.k_norm_r = _HeadRMSNorm(self.head_dim)
            self.q_norm_rel = _HeadRMSNorm(self.head_dim)
            self.k_norm_rel = _HeadRMSNorm(self.head_dim)
        else:
            self.q_norm_g = None
            self.k_norm_g = None
            self.q_norm_r = None
            self.k_norm_r = None
            self.q_norm_rel = None
            self.k_norm_rel = None

        if self.enable_branch_gates:
            # Per-head learnable scales for (Global, Room, Relational), initialized to 1.0
            self.branch_gates = nn.Parameter(torch.ones(3, cfg.n_heads, 1, 1))
        else:
            self.branch_gates = None

        # Learnable typed-edge relative attention bias for the relational branch
        self.edge_bias = nn.Embedding(cfg.num_rel_edge_types, cfg.n_heads)
        nn.init.zeros_(self.edge_bias.weight)

        self.out_proj = nn.Linear(cfg.d_model, cfg.d_model)
        self.resid_dropout = nn.Dropout(cfg.dropout)

    def _load_from_state_dict(
        self,
        state_dict,
        prefix,
        local_metadata,
        strict,
        missing_keys,
        unexpected_keys,
        error_msgs,
    ) -> None:
        """Backward-compatible loader: pack legacy qkv_global/qkv_room/qkv_rel into qkv_all."""
        g_w = prefix + "qkv_global.weight"
        r_w = prefix + "qkv_room.weight"
        rel_w = prefix + "qkv_rel.weight"
        all_w = prefix + "qkv_all.weight"
        if all_w not in state_dict and g_w in state_dict and r_w in state_dict and rel_w in state_dict:
            state_dict[all_w] = torch.cat(
                [state_dict.pop(g_w), state_dict.pop(r_w), state_dict.pop(rel_w)], dim=0
            )
            g_b = prefix + "qkv_global.bias"
            r_b = prefix + "qkv_room.bias"
            rel_b = prefix + "qkv_rel.bias"
            if g_b in state_dict and r_b in state_dict and rel_b in state_dict:
                state_dict[prefix + "qkv_all.bias"] = torch.cat(
                    [state_dict.pop(g_b), state_dict.pop(r_b), state_dict.pop(rel_b)], dim=0
                )
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )

    def forward(
        self,
        x: torch.Tensor,
        padding_mask: torch.Tensor,
        room_mask: torch.Tensor,
        rel_mask: torch.Tensor,
        rel_edge_type: torch.Tensor,
        precomputed_masks: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        pad_mask_f: Optional[torch.Tensor] = None,
        rel_edge_oh: Optional[torch.Tensor] = None,
        global_extra_bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Compute Global + Room-wise + Relational self-attention.

        Args:
            x: [B, M, d_model]
            padding_mask: [B, M] bool (True = valid token)
            room_mask: [B, M, M] bool (True = same element)
            rel_mask: [B, M, M] bool (True = connected in graph)
            rel_edge_type: [B, M, M] uint8 or long (relational edge type ID)
            precomputed_masks: optional (gr_bias, rel_mask_bias) additive float masks
            pad_mask_f: optional pre-cast [B, M, 1] padding mask
            rel_edge_oh: optional precomputed [B, num_rel_edge_types, M*M] (or [B, M, M, C]) one-hot tensor
            global_extra_bias: optional [B, H, M, M] 2D spatial + graph hop-distance bias
        """
        bsz, seqlen, _ = x.shape
        attn_dtype = _active_compute_dtype(x)

        if precomputed_masks is not None:
            gr_bias, rel_mask_bias = precomputed_masks
        else:
            gr_bias, rel_mask_bias = prepare_tri_branch_masks(
                padding_mask=padding_mask,
                room_mask=room_mask,
                rel_mask=rel_mask,
                dtype=attn_dtype,
            )

        # Compute typed-edge bias in channels-first [B, H, M, M] layout via matmul on one-hot IDs:
        # 1) Zero atomicAdd contention in backward (unlike nn.Embedding backward under Triton).
        # 2) Guarantees contiguous last dimension (stride[-1] == 1) without NHWC .permute(0,3,1,2),
        #    preventing Inductor + grad_checkpointing SDPA recomputation from crashing with
        #    `RuntimeError: (*bias): last dimension must be contiguous`.
        num_e = self.edge_bias.num_embeddings
        if rel_edge_oh is None:
            edge_ids = rel_edge_type if rel_edge_type.dtype == torch.long else rel_edge_type.long()
            e_classes = torch.arange(num_e, device=edge_ids.device, dtype=edge_ids.dtype).view(1, num_e, 1)
            rel_edge_oh_c = (edge_ids.reshape(bsz, 1, seqlen * seqlen) == e_classes).to(attn_dtype)
        elif rel_edge_oh.ndim == 4:
            rel_edge_oh_c = rel_edge_oh.permute(0, 3, 1, 2).reshape(bsz, num_e, seqlen * seqlen)
        else:
            rel_edge_oh_c = rel_edge_oh
        w_edge = self.edge_bias.weight.t().to(attn_dtype).unsqueeze(0).expand(bsz, -1, -1)
        eb = torch.bmm(w_edge, rel_edge_oh_c).view(bsz, self.n_heads, seqlen, seqlen)
        rel_bias = eb + rel_mask_bias

        drop_p = self.dropout_p if self.training else 0.0

        # Single fused projection -> [B, M, 3 branches (G, R, Rel), 3 (Q, K, V), H, D_h]
        qkv = self.qkv_all(x).view(bsz, seqlen, 3, 3, self.n_heads, self.head_dim)
        if qkv.dtype != gr_bias.dtype:
            gr_bias = gr_bias.to(qkv.dtype)
            rel_bias = rel_bias.to(qkv.dtype)

        if global_extra_bias is None and not self.enable_qk_norm and not self.enable_branch_gates:
            # Exact packed Global + Room fast path (bit-exact with legacy checkpoints)
            qkv_gr = qkv[:, :, :2].permute(3, 2, 0, 4, 1, 5).reshape(
                3, 2 * bsz, self.n_heads, seqlen, self.head_dim
            )
            q_gr, k_gr, v_gr = qkv_gr.unbind(dim=0)
            out_gr = F.scaled_dot_product_attention(q_gr, k_gr, v_gr, attn_mask=gr_bias, dropout_p=drop_p)
            out_g_plus_r = out_gr.view(2, bsz, self.n_heads, seqlen, self.head_dim).sum(dim=0)

            qrel, krel, vrel = qkv[:, :, 2].permute(2, 0, 3, 1, 4).unbind(dim=0)
            out_rel = F.scaled_dot_product_attention(qrel, krel, vrel, attn_mask=rel_bias, dropout_p=drop_p)
            summed = out_g_plus_r + out_rel
        else:
            qg, kg, vg = qkv[:, :, 0].permute(2, 0, 3, 1, 4).unbind(dim=0)
            qr, kr, vr = qkv[:, :, 1].permute(2, 0, 3, 1, 4).unbind(dim=0)
            qrel, krel, vrel = qkv[:, :, 2].permute(2, 0, 3, 1, 4).unbind(dim=0)

            if self.enable_qk_norm:
                assert self.q_norm_g is not None and self.k_norm_g is not None
                assert self.q_norm_r is not None and self.k_norm_r is not None
                assert self.q_norm_rel is not None and self.k_norm_rel is not None
                qg, kg = self.q_norm_g(qg), self.k_norm_g(kg)
                qr, kr = self.q_norm_r(qr), self.k_norm_r(kr)
                qrel, krel = self.q_norm_rel(qrel), self.k_norm_rel(krel)

            g_mask = gr_bias[:bsz]
            r_mask = gr_bias[bsz:]
            if global_extra_bias is not None:
                geb = global_extra_bias.to(qg.dtype)
                g_bias = g_mask + geb
            else:
                g_bias = g_mask

            out_g = F.scaled_dot_product_attention(qg, kg, vg, attn_mask=g_bias, dropout_p=drop_p)
            out_r = F.scaled_dot_product_attention(qr, kr, vr, attn_mask=r_mask, dropout_p=drop_p)
            out_rel = F.scaled_dot_product_attention(qrel, krel, vrel, attn_mask=rel_bias, dropout_p=drop_p)

            if self.enable_branch_gates and self.branch_gates is not None:
                gates = self.branch_gates.to(out_g.dtype)
                summed = gates[0] * out_g + gates[1] * out_r + gates[2] * out_rel
            else:
                summed = out_g + out_r + out_rel

        merged = summed.transpose(1, 2).contiguous().view(bsz, seqlen, self.d_model)
        out = self.resid_dropout(self.out_proj(merged))
        # Mask out padded positions
        pf = pad_mask_f if pad_mask_f is not None else padding_mask.unsqueeze(-1).to(out.dtype)
        return out * pf.to(out.dtype)
