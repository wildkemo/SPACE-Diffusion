"""Per-corner token feature embedding (with vectorized wall augmentation) and timestep embedding."""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from condiffplan.config import ModelConfig


def coords_to_bits(
    coords: torch.Tensor,
    num_bits: int = 8,
    shifts: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Quantize normalized 2D coordinates in [-1, 1] to integer [0, 2^B - 1] and convert via int2bit.

    Implements HouseDiffusion Section 4.1-4.2 (Analog Bits binary representation).
    Args:
        coords: [..., 2] continuous coordinates in [-1, 1]
        num_bits: B (default 8 -> [0, 255], 16 bits per 2D corner)
        shifts: optional pre-allocated shift tensor [num_bits] on coords.device
    Returns:
        bits: [..., 2 * num_bits] float tensor with values in {0.0, 1.0}
    """
    max_val = (1 << num_bits) - 1
    scaled = (coords.float().clamp(-1.0, 1.0) + 1.0) * (0.5 * float(max_val))
    x_int = scaled.round().to(torch.long).clamp(0, max_val)
    if shifts is None:
        shifts = torch.arange(num_bits - 1, -1, -1, device=coords.device, dtype=torch.long)
    bits = ((x_int.unsqueeze(-1) >> shifts) & 1).to(dtype=coords.dtype)
    return bits.flatten(start_dim=-2)


def bits_to_coords(bits: torch.Tensor, num_bits: int = 8) -> torch.Tensor:
    """Binary-threshold predicted bit vectors (>= 0.5) and convert via bit2int back to [-1, 1].

    Args:
        bits: [..., 2 * num_bits] continuous or binary bit predictions
        num_bits: B (default 8)
    Returns:
        coords: [..., 2] quantized coordinates in [-1, 1]
    """
    max_val = (1 << num_bits) - 1
    bits_2d = bits.unflatten(-1, (2, num_bits))
    hard_bits = (bits_2d >= 0.5).to(torch.long)
    weights = torch.tensor(
        [1 << (num_bits - 1 - i) for i in range(num_bits)],
        device=bits.device,
        dtype=torch.long,
    )
    x_int = (hard_bits * weights).sum(dim=-1)
    return (x_int.to(dtype=bits.dtype) / float(max_val)) * 2.0 - 1.0


def wall_augment(
    coords: torch.Tensor,
    next_corner_idx: torch.Tensor,
    num_points: int = 8,
    alphas: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Uniformly sample L points along the wall segment from corner (i, j) to corner (i, j+1).

     Implements AU(C^t_{i,j}) in Eq. (8) of ConDiffPlan:
      For l = 0 .. L-1:  p_l = (1 - l/L) * C_{i,j} + (l/L) * C_{i, j+1}
    Args:
        coords: [B, M, 2] corner coordinates at timestep t
        next_corner_idx: [B, M] index of the next corner in the same polygon
        num_points: L (default 8 -> 16D feature vector per corner)
        alphas: optional pre-allocated [1, 1, L, 1] interpolation tensor
    Returns:
        aug_coords: [B, M, 2 * num_points]
    """
    idx_expanded = next_corner_idx.unsqueeze(-1).expand(-1, -1, 2)
    next_coords = torch.gather(coords, dim=1, index=idx_expanded)  # [B, M, 2]

    if alphas is None:
        alphas = torch.linspace(
            0.0,
            1.0 - 1.0 / max(num_points, 1),
            steps=num_points,
            device=coords.device,
            dtype=coords.dtype,
        ).view(1, 1, num_points, 1)
    elif alphas.dtype != coords.dtype:
        alphas = alphas.to(coords.dtype)

    c_curr = coords.unsqueeze(2)       # [B, M, 1, 2]
    c_next = next_coords.unsqueeze(2)  # [B, M, 1, 2]
    interp = (1.0 - alphas) * c_curr + alphas * c_next  # [B, M, L, 2]
    return interp.flatten(start_dim=2)  # [B, M, 2*L]


class CornerFeatureEmbedding(nn.Module):
    """Constructs per-corner feature vector P^t_{i,j} (Eq. 8) and projects to d_model.

    Uses exact weight-sliced F.embedding lookups on `self.proj.weight` instead of materializing
    139-channel F.one_hot tensors, preserving 100% checkpoint compatibility and math equivalence.
    """

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.proj = nn.Linear(cfg.token_input_dim, cfg.d_model)
        self.norm = nn.LayerNorm(cfg.d_model)
        self.register_buffer(
            "_wall_alphas",
            torch.linspace(
                0.0,
                1.0 - 1.0 / max(cfg.wall_aug_points, 1),
                steps=cfg.wall_aug_points,
                dtype=torch.float32,
            ).view(1, 1, cfg.wall_aug_points, 1),
            persistent=False,
        )

    def forward(
        self,
        coords_t: torch.Tensor,
        elem_type: torch.Tensor,
        elem_idx: torch.Tensor,
        corner_idx: torch.Tensor,
        next_corner_idx: torch.Tensor,
        fixed_mask: torch.Tensor,
        norm_area: torch.Tensor,
        has_area: torch.Tensor,
        zone_id: Optional[torch.Tensor] = None,
        role_id: Optional[torch.Tensor] = None,
        quality_score: Optional[torch.Tensor] = None,
        has_quality: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        dtype = coords_t.dtype
        au = wall_augment(
            coords_t,
            next_corner_idx,
            num_points=self.cfg.wall_aug_points,
            alphas=self._wall_alphas,
        )
        cont_parts = [
            au,
            fixed_mask.to(dtype).unsqueeze(-1),
            norm_area.to(dtype).unsqueeze(-1),
            has_area.to(dtype).unsqueeze(-1),
        ]
        if self.cfg.enable_arch_cond:
            q_s = (
                quality_score.to(dtype)
                if quality_score is not None
                else torch.zeros_like(norm_area, dtype=dtype)
            )
            h_q = (
                has_quality.to(dtype)
                if has_quality is not None
                else torch.zeros_like(norm_area, dtype=dtype)
            )
            cont_parts.extend([q_s.unsqueeze(-1), h_q.unsqueeze(-1)])
        cont_feat = torch.cat(cont_parts, dim=-1)

        # Weight column layout:
        # Base: [au(2*L), elem_type(nt), elem_idx(ne), corner_idx(nc), f(1), a(1), has_a(1)]
        # Arch: [au(2*L), elem_type(nt), elem_idx(ne), corner_idx(nc), zone(nz), role(nr), f(1), a(1), has_a(1), q(1), has_q(1)]
        l2 = 2 * self.cfg.wall_aug_points
        nt = self.cfg.num_elem_types
        ne = self.cfg.max_elements
        nc = self.cfg.max_corners
        o_t = l2
        o_e = o_t + nt
        o_c = o_e + ne
        o_z = o_c + nc
        if self.cfg.enable_arch_cond:
            nz = self.cfg.num_zone_types
            nr = self.cfg.num_role_types
            o_r = o_z + nz
            o_tail = o_r + nr
        else:
            o_tail = o_z

        w = self.proj.weight
        w_cont = torch.cat([w[:, :o_t], w[:, o_tail:]], dim=1)
        out = F.linear(cont_feat, w_cont, self.proj.bias)
        w_emb_dtype = out.dtype
        out = out + F.embedding(elem_type.clamp(0, nt - 1), w[:, o_t:o_e].t().to(w_emb_dtype))
        out = out + F.embedding(elem_idx.clamp(0, ne - 1), w[:, o_e:o_c].t().to(w_emb_dtype))
        out = out + F.embedding(corner_idx.clamp(0, nc - 1), w[:, o_c:o_z].t().to(w_emb_dtype))
        if self.cfg.enable_arch_cond:
            z_ids = (
                zone_id.clamp(0, nz - 1)
                if zone_id is not None
                else torch.zeros_like(elem_type)
            )
            r_ids = (
                role_id.clamp(0, nr - 1)
                if role_id is not None
                else torch.zeros_like(elem_type)
            )
            out = out + F.embedding(z_ids, w[:, o_z:o_r].t().to(w_emb_dtype))
            out = out + F.embedding(r_ids, w[:, o_r:o_tail].t().to(w_emb_dtype))
        return self.norm(out)


class DiscreteCornerFeatureEmbedding(nn.Module):
    """Constructs HouseDiffusion Eq. (4) discrete corner embedding: [AU(C^0), int2bit(C^0), conds].

    Uses exact weight-sliced F.embedding lookups on `self.proj.weight` (100% checkpoint-compatible).
    """

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.proj = nn.Linear(cfg.discrete_token_input_dim, cfg.d_model)
        self.norm = nn.LayerNorm(cfg.d_model)
        self.register_buffer(
            "_wall_alphas",
            torch.linspace(
                0.0,
                1.0 - 1.0 / max(cfg.wall_aug_points, 1),
                steps=cfg.wall_aug_points,
                dtype=torch.float32,
            ).view(1, 1, cfg.wall_aug_points, 1),
            persistent=False,
        )
        self.register_buffer(
            "_bit_shifts",
            torch.arange(cfg.discrete_num_bits - 1, -1, -1, dtype=torch.long),
            persistent=False,
        )

    def forward(
        self,
        coords_0: torch.Tensor,
        elem_type: torch.Tensor,
        elem_idx: torch.Tensor,
        corner_idx: torch.Tensor,
        next_corner_idx: torch.Tensor,
        fixed_mask: torch.Tensor,
        norm_area: torch.Tensor,
        has_area: torch.Tensor,
        zone_id: Optional[torch.Tensor] = None,
        role_id: Optional[torch.Tensor] = None,
        quality_score: Optional[torch.Tensor] = None,
        has_quality: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        dtype = coords_0.dtype
        au = wall_augment(
            coords_0,
            next_corner_idx,
            num_points=self.cfg.wall_aug_points,
            alphas=self._wall_alphas,
        )
        bits = coords_to_bits(
            coords_0,
            num_bits=self.cfg.discrete_num_bits,
            shifts=self._bit_shifts,
        ).to(dtype)
        cont_parts = [
            au,
            bits,
            fixed_mask.to(dtype).unsqueeze(-1),
            norm_area.to(dtype).unsqueeze(-1),
            has_area.to(dtype).unsqueeze(-1),
        ]
        if self.cfg.enable_arch_cond:
            q_s = (
                quality_score.to(dtype)
                if quality_score is not None
                else torch.zeros_like(norm_area, dtype=dtype)
            )
            h_q = (
                has_quality.to(dtype)
                if has_quality is not None
                else torch.zeros_like(norm_area, dtype=dtype)
            )
            cont_parts.extend([q_s.unsqueeze(-1), h_q.unsqueeze(-1)])
        cont_feat = torch.cat(cont_parts, dim=-1)

        # Weight column layout:
        # Base: [au(2*L), bits(2*B), elem_type(nt), elem_idx(ne), corner_idx(nc), f, a, has_a]
        # Arch: [au(2*L), bits(2*B), elem_type(nt), elem_idx(ne), corner_idx(nc), zone(nz), role(nr), f, a, has_a, q, has_q]
        o_t = 2 * self.cfg.wall_aug_points + self.cfg.discrete_out_dim
        nt = self.cfg.num_elem_types
        ne = self.cfg.max_elements
        nc = self.cfg.max_corners
        o_e = o_t + nt
        o_c = o_e + ne
        o_z = o_c + nc
        if self.cfg.enable_arch_cond:
            nz = self.cfg.num_zone_types
            nr = self.cfg.num_role_types
            o_r = o_z + nz
            o_tail = o_r + nr
        else:
            o_tail = o_z

        w = self.proj.weight
        w_cont = torch.cat([w[:, :o_t], w[:, o_tail:]], dim=1)
        out = F.linear(cont_feat, w_cont, self.proj.bias)
        w_emb_dtype = out.dtype
        out = out + F.embedding(elem_type.clamp(0, nt - 1), w[:, o_t:o_e].t().to(w_emb_dtype))
        out = out + F.embedding(elem_idx.clamp(0, ne - 1), w[:, o_e:o_c].t().to(w_emb_dtype))
        out = out + F.embedding(corner_idx.clamp(0, nc - 1), w[:, o_c:o_z].t().to(w_emb_dtype))
        if self.cfg.enable_arch_cond:
            z_ids = (
                zone_id.clamp(0, nz - 1)
                if zone_id is not None
                else torch.zeros_like(elem_type)
            )
            r_ids = (
                role_id.clamp(0, nr - 1)
                if role_id is not None
                else torch.zeros_like(elem_type)
            )
            out = out + F.embedding(z_ids, w[:, o_z:o_r].t().to(w_emb_dtype))
            out = out + F.embedding(r_ids, w[:, o_r:o_tail].t().to(w_emb_dtype))
        return self.norm(out)


class SinusoidalTimestepEmbedding(nn.Module):
    """Standard DDPM sinusoidal timestep embedding followed by a 2-layer SiLU MLP."""

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.d_model = d_model
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.SiLU(),
            nn.Linear(d_model * 2, d_model),
        )
        half_dim = d_model // 2
        emb_scale = math.log(10000.0) / max(half_dim - 1, 1)
        freqs = torch.exp(torch.arange(half_dim, dtype=torch.float32) * (-emb_scale))
        self.register_buffer("_freqs", freqs.unsqueeze(0), persistent=False)

    def forward(self, timesteps: torch.Tensor) -> torch.Tensor:
        args = timesteps.float().unsqueeze(-1) * self._freqs
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        if self.d_model % 2 == 1:
            emb = F.pad(emb, (0, 1))
        return self.mlp(emb)
