"""Gaussian diffusion process with cosine noise schedule and strict fixed-corner clamping."""

from __future__ import annotations

import math
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from condiffplan.config import DiffusionConfig, REL_EDGE_TYPE_TO_ID
from condiffplan.model.embeddings import bits_to_coords, coords_to_bits


def _slice_batch(batch: Dict[str, torch.Tensor], idx: torch.Tensor) -> Dict[str, torch.Tensor]:
    """Slice tensor entries in a collated batch along dim 0 using integer indices or a boolean mask."""
    return {k: v[idx] for k, v in batch.items() if torch.is_tensor(v)}


def _arch_cond_enabled(model: nn.Module) -> bool:
    base = getattr(model, "_orig_mod", model)
    cfg = getattr(base, "cfg", None)
    return bool(getattr(cfg, "enable_arch_cond", False)) if cfg is not None else False


def _make_uncond_arch_batch(batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """Create the unconditional counterpart of `batch` for Classifier-Free Guidance (CFG)."""
    uncond = dict(batch)
    if "zone_id" in batch:
        uncond["zone_id"] = torch.zeros_like(batch["zone_id"])
    if "role_id" in batch:
        uncond["role_id"] = torch.zeros_like(batch["role_id"])
    if "quality_score" in batch:
        uncond["quality_score"] = torch.zeros_like(batch["quality_score"])
    if "has_quality" in batch:
        uncond["has_quality"] = torch.zeros_like(batch["has_quality"])

    wet_id = REL_EDGE_TYPE_TO_ID["wet_wall"]
    if "elem_etype" in batch and "elem_adj" in batch:
        wet_m = batch["elem_etype"] == wet_id
        uncond["elem_etype"] = batch["elem_etype"].masked_fill(wet_m, 0)
        uncond["elem_adj"] = batch["elem_adj"] & (~wet_m)
    if "rel_edge_type" in batch and "rel_mask" in batch:
        wet_m = batch["rel_edge_type"] == wet_id
        uncond["rel_edge_type"] = batch["rel_edge_type"].masked_fill(wet_m, 0)
        diag = torch.eye(
            batch["rel_mask"].shape[1], device=batch["rel_mask"].device, dtype=torch.bool
        ).unsqueeze(0)
        uncond["rel_mask"] = (batch["rel_mask"] & (~wet_m)) | diag
    return uncond


def _cat_batches(b1: Dict[str, torch.Tensor], b2: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    return {
        k: torch.cat([v, b2[k]], dim=0)
        for k, v in b1.items()
        if torch.is_tensor(v) and k in b2 and torch.is_tensor(b2[k])
    }


def _discrete_settings(model: nn.Module) -> tuple[bool, int]:
    """Read (enable_discrete, discrete_num_bits) safely even if model is torch.compile wrapped."""
    base = getattr(model, "_orig_mod", model)
    enabled = bool(getattr(base, "enable_discrete", False))
    cfg = getattr(base, "cfg", None)
    num_bits = int(getattr(cfg, "discrete_num_bits", 8)) if cfg is not None else 8
    return enabled, num_bits


def make_cosine_beta_schedule(num_timesteps: int = 1000, s: float = 0.008) -> torch.Tensor:
    """Cosine schedule from Nichol & Dhariwal (2021), cited in ConDiffPlan Section 3.4.3 [32]."""
    steps = num_timesteps + 1
    t = torch.linspace(0, num_timesteps, steps, dtype=torch.float64) / num_timesteps
    alphas_cumprod = torch.cos(((t + s) / (1.0 + s)) * math.pi * 0.5) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1.0 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    return torch.clamp(betas, min=1e-5, max=0.999).float()


class ConditionalGaussianDiffusion(nn.Module):
    """Forward and reverse vector coordinate diffusion with fixed boundary/room clamping."""

    def __init__(self, cfg: Optional[DiffusionConfig] = None) -> None:
        super().__init__()
        self.cfg = cfg or DiffusionConfig()
        self.num_timesteps = self.cfg.num_timesteps

        if self.cfg.schedule == "cosine":
            betas = make_cosine_beta_schedule(self.num_timesteps, s=self.cfg.cosine_s)
        elif self.cfg.schedule == "linear":
            betas = torch.linspace(1e-4, 0.02, self.num_timesteps, dtype=torch.float32)
        else:
            raise ValueError(f"Unknown schedule: {self.cfg.schedule!r}")

        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        alphas_cumprod_prev = torch.cat([torch.ones(1, dtype=torch.float32), alphas_cumprod[:-1]], dim=0)

        self.register_buffer("betas", betas)
        self.register_buffer("alphas", alphas)
        self.register_buffer("alphas_cumprod", alphas_cumprod)
        self.register_buffer("alphas_cumprod_prev", alphas_cumprod_prev)
        self.register_buffer("sqrt_alphas_cumprod", torch.sqrt(alphas_cumprod))
        self.register_buffer("sqrt_one_minus_alphas_cumprod", torch.sqrt(1.0 - alphas_cumprod))
        self.register_buffer("sqrt_recip_alphas_cumprod", torch.sqrt(1.0 / alphas_cumprod))
        self.register_buffer("sqrt_recipm1_alphas_cumprod", torch.sqrt(1.0 / alphas_cumprod - 1.0))

        # Posterior q(x_{t-1} | x_t, x_0) variance & mean coefficients
        posterior_variance = betas * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod)
        self.register_buffer("posterior_variance", posterior_variance)
        self.register_buffer(
            "posterior_log_variance_clipped",
            torch.log(torch.clamp(posterior_variance, min=1e-20)),
        )
        self.register_buffer(
            "posterior_mean_coef1",
            betas * torch.sqrt(alphas_cumprod_prev) / (1.0 - alphas_cumprod),
        )
        self.register_buffer(
            "posterior_mean_coef2",
            (1.0 - alphas_cumprod_prev) * torch.sqrt(alphas) / (1.0 - alphas_cumprod),
        )

    @staticmethod
    def _extract(a: torch.Tensor, t: torch.Tensor, x_shape: torch.Size) -> torch.Tensor:
        out = a.gather(0, t)
        return out.view(t.shape[0], *((1,) * (len(x_shape) - 1)))

    def q_sample(
        self,
        x_0: torch.Tensor,
        t: torch.Tensor,
        noise: Optional[torch.Tensor] = None,
        fixed_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Forward diffusion Eq. (4) with fixed-corner preservation (Section 3.4.2)."""
        if noise is None:
            noise = torch.randn_like(x_0)
        sqrt_ab = self._extract(self.sqrt_alphas_cumprod, t, x_0.shape)
        sqrt_one_minus_ab = self._extract(self.sqrt_one_minus_alphas_cumprod, t, x_0.shape)
        x_t = sqrt_ab * x_0 + sqrt_one_minus_ab * noise
        if fixed_mask is not None:
            x_t = torch.where(fixed_mask.unsqueeze(-1), x_0, x_t)
        return x_t

    def predict_x0_from_eps(self, x_t: torch.Tensor, t: torch.Tensor, eps: torch.Tensor) -> torch.Tensor:
        c1 = self._extract(self.sqrt_recip_alphas_cumprod, t, x_t.shape)
        c2 = self._extract(self.sqrt_recipm1_alphas_cumprod, t, x_t.shape)
        return c1 * x_t - c2 * eps

    def _geometric_auxiliary_loss(
        self,
        x_0_pred: torch.Tensor,
        x_0_gt: torch.Tensor,
        t_sub: torch.Tensor,
        batch_sub: Dict[str, torch.Tensor],
        total_bsz: int,
    ) -> torch.Tensor:
        """Differentiable geometric & architectural auxiliary losses on low-noise x_0 (t < geom_loss_t).

        Combines eight vectorized, zero-sync terms (every term is strictly 0.0 at exact GT):
          1. Excess pairwise interior-room bbox overlap: relu(pred_inter - gt_inter)
          2. Interior room boundary containment violation
          3. Orthogonal wall straightness on GT-vertical / GT-horizontal edges
          4. Shared-wall alignment between distinct interior rooms sharing a wall in GT
          5. Opening-to-wall grounding & minimum opening span (front_door, door, window)
          6. Room usability / compactness (min-width preservation & excess perimeter bloat)
          7. Graph-edge & wet-wall contact enforcement (zero excess bbox gap on linked rooms)
          8. Private-zone bedroom cohesion & front-door entrance-privacy separation
        """
        dev = x_0_pred.device
        p = x_0_pred.float()
        g = x_0_gt.float().detach()
        fixed_sub = batch_sub["fixed_mask"]
        pad_sub = batch_sub["padding_mask"]
        elem_type = batch_sub["elem_type"]
        elem_idx = batch_sub["elem_idx"]

        # Clamp fixed corners to exact GT so gradients flow only into unfixed tokens
        p = torch.where(fixed_sub.unsqueeze(-1), g, p)

        # Smooth timestep weight (higher near t=0) + unbiased micro-batch importance scaling
        w_t = self.alphas_cumprod[t_sub].float()  # [Bg]
        p_geom = float(min(self.cfg.geom_loss_t, self.num_timesteps)) / float(max(self.num_timesteps, 1))
        scale_geom = 1.0 / max(float(total_bsz) * p_geom, 1.0)

        # Interior rooms: elem_type in {1..4, 6, 7, 11 (corridor), 12 (foyer)} excluding balcony (5)
        is_interior = (
            (((elem_type >= 1) & (elem_type <= 7) & (elem_type != 5)) | (elem_type == 11) | (elem_type == 12))
            & pad_sub
        )
        is_any_room = (
            (((elem_type >= 1) & (elem_type <= 7)) | (elem_type == 11) | (elem_type == 12))
            & pad_sub
        )
        is_opening = ((elem_type >= 8) & (elem_type <= 10)) & pad_sub
        total_loss = torch.zeros((), device=dev, dtype=torch.float32)

        # Shared element-level bbox statistics [Bg, K] computed once if needed by terms 1, 5, 6, 7, 8
        need_elem_boxes = (
            self.cfg.overlap_loss_weight > 0.0
            or self.cfg.opening_ground_loss_weight > 0.0
            or self.cfg.compactness_loss_weight > 0.0
            or self.cfg.adjacency_contact_loss_weight > 0.0
            or self.cfg.zoning_cohesion_loss_weight > 0.0
            or self.cfg.area_loss_weight > 0.0
        )
        if need_elem_boxes:
            if "elem_adj" in batch_sub:
                max_k = int(batch_sub["elem_adj"].shape[1])
            else:
                max_k = min(int(elem_idx.max().item()) + 1, 64) if elem_idx.numel() > 0 else 1
            k_ids = torch.arange(max_k, device=dev, dtype=elem_idx.dtype).view(1, max_k, 1)
            mem_all = (elem_idx.unsqueeze(1) == k_ids) & pad_sub.unsqueeze(1)  # [Bg, K, M]
            mem_int = mem_all & is_interior.unsqueeze(1)
            mem_room = mem_all & is_any_room.unsqueeze(1)
            mem_open = mem_all & is_opening.unsqueeze(1)

            room_exists = mem_int.any(dim=2)  # [Bg, K] interior rooms
            any_room_exists = mem_room.any(dim=2)  # [Bg, K] interior + balcony
            open_exists = mem_open.any(dim=2)  # [Bg, K] openings
            open_unfixed = (mem_open & (~fixed_sub).unsqueeze(1)).any(dim=2)

            big = 1e4
            px, py = p[:, :, 0].unsqueeze(1), p[:, :, 1].unsqueeze(1)
            gx, gy = g[:, :, 0].unsqueeze(1), g[:, :, 1].unsqueeze(1)
            px_min = torch.where(mem_all, px, big).amin(dim=2)
            px_max = torch.where(mem_all, px, -big).amax(dim=2)
            py_min = torch.where(mem_all, py, big).amin(dim=2)
            py_max = torch.where(mem_all, py, -big).amax(dim=2)
            gx_min = torch.where(mem_all, gx, big).amin(dim=2)
            gx_max = torch.where(mem_all, gx, -big).amax(dim=2)
            gy_min = torch.where(mem_all, gy, big).amin(dim=2)
            gy_max = torch.where(mem_all, gy, -big).amax(dim=2)

            # Per-element type id [Bg, K] (max over member tokens; all tokens of an element share type)
            elem_type_k = torch.where(mem_all, elem_type.unsqueeze(1), 0).amax(dim=2)

        # 1. Excess pairwise interior-room bounding-box overlap loss
        if self.cfg.overlap_loss_weight > 0.0:
            p_iw = F.relu(torch.minimum(px_max.unsqueeze(2), px_max.unsqueeze(1)) - torch.maximum(px_min.unsqueeze(2), px_min.unsqueeze(1)))
            p_ih = F.relu(torch.minimum(py_max.unsqueeze(2), py_max.unsqueeze(1)) - torch.maximum(py_min.unsqueeze(2), py_min.unsqueeze(1)))
            g_iw = F.relu(torch.minimum(gx_max.unsqueeze(2), gx_max.unsqueeze(1)) - torch.maximum(gx_min.unsqueeze(2), gx_min.unsqueeze(1)))
            g_ih = F.relu(torch.minimum(gy_max.unsqueeze(2), gy_max.unsqueeze(1)) - torch.maximum(gy_min.unsqueeze(2), gy_min.unsqueeze(1)))

            eye_k = torch.eye(max_k, device=dev, dtype=torch.bool).unsqueeze(0)
            pair_valid = room_exists.unsqueeze(2) & room_exists.unsqueeze(1) & (~eye_k)
            excess = F.relu(p_iw * p_ih - g_iw * g_ih) * pair_valid.float()
            n_rooms = room_exists.float().sum(dim=1).clamp(min=1.0)
            loss_ov = ((0.5 * excess.sum(dim=(1, 2)) / n_rooms) * w_t).sum() * scale_geom
            total_loss = total_loss + float(self.cfg.overlap_loss_weight) * loss_ov

        # 2. Boundary containment loss for interior rooms
        if self.cfg.boundary_loss_weight > 0.0:
            is_bnd = (elem_type == 0) & pad_sub
            has_bnd = is_bnd.any(dim=1)
            bx_min = torch.where(is_bnd, g[:, :, 0], 1e4).amin(dim=1, keepdim=True)
            bx_max = torch.where(is_bnd, g[:, :, 0], -1e4).amax(dim=1, keepdim=True)
            by_min = torch.where(is_bnd, g[:, :, 1], 1e4).amin(dim=1, keepdim=True)
            by_max = torch.where(is_bnd, g[:, :, 1], -1e4).amax(dim=1, keepdim=True)
            int_unfixed = is_interior & (~fixed_sub) & has_bnd.unsqueeze(1)
            viol = (
                F.relu(bx_min - p[:, :, 0]) ** 2
                + F.relu(p[:, :, 0] - bx_max) ** 2
                + F.relu(by_min - p[:, :, 1]) ** 2
                + F.relu(p[:, :, 1] - by_max) ** 2
            ) * int_unfixed.float()
            denom_b = int_unfixed.float().sum(dim=1).clamp(min=1.0)
            loss_bnd = ((viol.sum(dim=1) / denom_b) * w_t * has_bnd.float()).sum() * scale_geom
            total_loss = total_loss + float(self.cfg.boundary_loss_weight) * loss_bnd

        # 3. Orthogonal wall straightness loss on GT axis-aligned edges
        nxt_idx = batch_sub["next_corner_idx"].unsqueeze(-1).expand(-1, -1, 2)
        d_gt = torch.gather(g, dim=1, index=nxt_idx) - g
        d_pred = torch.gather(p, dim=1, index=nxt_idx) - p
        if self.cfg.ortho_loss_weight > 0.0:
            edge_active = (~fixed_sub) & pad_sub
            is_vert = (d_gt[:, :, 0].abs() < 1e-3) & (d_gt[:, :, 1].abs() > 1e-3) & edge_active
            is_horiz = (d_gt[:, :, 1].abs() < 1e-3) & (d_gt[:, :, 0].abs() > 1e-3) & edge_active
            ortho_sq = (d_pred[:, :, 0] ** 2) * is_vert.float() + (d_pred[:, :, 1] ** 2) * is_horiz.float()
            denom_o = (is_vert | is_horiz).float().sum(dim=1).clamp(min=1.0)
            loss_ortho = ((ortho_sq.sum(dim=1) / denom_o) * w_t).sum() * scale_geom
            total_loss = total_loss + float(self.cfg.ortho_loss_weight) * loss_ortho

        # 4. Shared-wall alignment loss across distinct interior rooms sharing a wall in GT
        if self.cfg.shared_wall_loss_weight > 0.0:
            diff_room = (
                (elem_idx.unsqueeze(2) != elem_idx.unsqueeze(1))
                & is_interior.unsqueeze(2)
                & is_interior.unsqueeze(1)
            )
            any_unfixed = (~fixed_sub).unsqueeze(2) | (~fixed_sub).unsqueeze(1)
            gx_diff = (g[:, :, 0].unsqueeze(2) - g[:, :, 0].unsqueeze(1)).abs()
            gy_diff = (g[:, :, 1].unsqueeze(2) - g[:, :, 1].unsqueeze(1)).abs()
            share_x = diff_room & any_unfixed & (gx_diff < 2e-3) & (gy_diff < 0.25)
            share_y = diff_room & any_unfixed & (gy_diff < 2e-3) & (gx_diff < 0.25)
            px_sq = (p[:, :, 0].unsqueeze(2) - p[:, :, 0].unsqueeze(1)) ** 2
            py_sq = (p[:, :, 1].unsqueeze(2) - p[:, :, 1].unsqueeze(1)) ** 2
            sw_sq = px_sq * share_x.float() + py_sq * share_y.float()
            denom_sw = (share_x.float() + share_y.float()).sum(dim=(1, 2)).clamp(min=1.0)
            loss_sw = ((sw_sq.sum(dim=(1, 2)) / denom_sw) * w_t).sum() * scale_geom
            total_loss = total_loss + float(self.cfg.shared_wall_loss_weight) * loss_sw

        # 5. Opening-to-wall grounding & minimum span preservation (front_door, door, window)
        if self.cfg.opening_ground_loss_weight > 0.0:
            pcx = 0.5 * (px_min + px_max)
            pcy = 0.5 * (py_min + py_max)
            gcx = 0.5 * (gx_min + gx_max)
            gcy = 0.5 * (gy_min + gy_max)
            pw = (px_max - px_min).clamp(min=0.0)
            ph = (py_max - py_min).clamp(min=0.0)
            gw = (gx_max - gx_min).clamp(min=0.0)
            gh = (gy_max - gy_min).clamp(min=0.0)

            active_open = open_exists & open_unfixed
            center_err = (pcx - gcx) ** 2 + (pcy - gcy) ** 2
            span_shrink = F.relu(gw - pw) ** 2 + F.relu(gh - ph) ** 2
            open_err = (center_err + 0.5 * span_shrink) * active_open.float()
            n_open = active_open.float().sum(dim=1).clamp(min=1.0)
            has_open = active_open.any(dim=1).float()
            loss_open = ((open_err.sum(dim=1) / n_open) * w_t * has_open).sum() * scale_geom
            total_loss = total_loss + float(self.cfg.opening_ground_loss_weight) * loss_open

        # 6. All-room usability / compactness loss (min-width preservation & perimeter bloat across ALL rooms incl. balconies)
        if self.cfg.compactness_loss_weight > 0.0:
            pw = (px_max - px_min).clamp(min=0.0)
            ph = (py_max - py_min).clamp(min=0.0)
            gw = (gx_max - gx_min).clamp(min=0.0)
            gh = (gy_max - gy_min).clamp(min=0.0)
            min_dim_shrink = F.relu(torch.minimum(gw, gh) - torch.minimum(pw, ph)) ** 2

            # Excess perimeter relative to GT (discourages notched/jagged living & kitchen walls)
            p_elen = torch.sqrt((d_pred ** 2).sum(dim=-1) + 1e-8) * pad_sub.float()
            g_elen = torch.sqrt((d_gt ** 2).sum(dim=-1) + 1e-8) * pad_sub.float()
            p_perim = (p_elen.unsqueeze(1) * mem_room.float()).sum(dim=2)
            g_perim = (g_elen.unsqueeze(1) * mem_room.float()).sum(dim=2)
            perim_bloat = F.relu(p_perim - g_perim) ** 2

            comp_err = (min_dim_shrink + 0.1 * perim_bloat) * any_room_exists.float()
            n_ur = any_room_exists.float().sum(dim=1).clamp(min=1.0)
            loss_comp = ((comp_err.sum(dim=1) / n_ur) * w_t).sum() * scale_geom
            total_loss = total_loss + float(self.cfg.compactness_loss_weight) * loss_comp

        # 7. Graph-edge & wet-wall contact enforcement (penalize excess bbox separation on linked rooms)
        if self.cfg.adjacency_contact_loss_weight > 0.0:
            if "elem_etype" in batch_sub:
                et_k = batch_sub["elem_etype"]  # [Bg, K, K]
            else:
                # Reconstruct [Bg, K, K] from token-level rel_edge_type if compact masks aren't present
                rel_et = batch_sub["rel_edge_type"]
                et_k = torch.zeros((p.shape[0], max_k, max_k), device=dev, dtype=rel_et.dtype)
                b_grid = torch.arange(p.shape[0], device=dev).view(-1, 1, 1)
                ei = elem_idx.clamp(0, max_k - 1)
                valid_pair_tok = pad_sub.unsqueeze(2) & pad_sub.unsqueeze(1)
                et_k[b_grid, ei.unsqueeze(2), ei.unsqueeze(1)] = torch.where(
                    valid_pair_tok, rel_et, torch.zeros_like(rel_et)
                )

            eye_k = torch.eye(max_k, device=dev, dtype=torch.bool).unsqueeze(0)
            # Room-to-room topological links: via_door(1), adjacency(2), via_window(3), wet_wall(8)
            is_link = ((et_k == 1) | (et_k == 2) | (et_k == 3) | (et_k == 8)) & (~eye_k)
            is_link = is_link & any_room_exists.unsqueeze(2) & any_room_exists.unsqueeze(1)

            p_dx = F.relu(torch.maximum(px_min.unsqueeze(2), px_min.unsqueeze(1)) - torch.minimum(px_max.unsqueeze(2), px_max.unsqueeze(1)))
            p_dy = F.relu(torch.maximum(py_min.unsqueeze(2), py_min.unsqueeze(1)) - torch.minimum(py_max.unsqueeze(2), py_max.unsqueeze(1)))
            g_dx = F.relu(torch.maximum(gx_min.unsqueeze(2), gx_min.unsqueeze(1)) - torch.minimum(gx_max.unsqueeze(2), gx_max.unsqueeze(1)))
            g_dy = F.relu(torch.maximum(gy_min.unsqueeze(2), gy_min.unsqueeze(1)) - torch.minimum(gy_max.unsqueeze(2), gy_max.unsqueeze(1)))

            gap_excess = (F.relu(p_dx - g_dx) ** 2 + F.relu(p_dy - g_dy) ** 2) * is_link.float()
            n_links = is_link.float().sum(dim=(1, 2)).clamp(min=1.0)
            has_links = is_link.any(dim=(1, 2)).float()
            loss_adj = ((gap_excess.sum(dim=(1, 2)) / n_links) * w_t * has_links).sum() * scale_geom
            total_loss = total_loss + float(self.cfg.adjacency_contact_loss_weight) * loss_adj

        # 8. Private-zone bedroom cohesion & front-door entrance privacy
        if self.cfg.zoning_cohesion_loss_weight > 0.0:
            pcx = 0.5 * (px_min + px_max)
            pcy = 0.5 * (py_min + py_max)
            gcx = 0.5 * (gx_min + gx_max)
            gcy = 0.5 * (gy_min + gy_max)

            p_dist = torch.sqrt((pcx.unsqueeze(2) - pcx.unsqueeze(1)) ** 2 + (pcy.unsqueeze(2) - pcy.unsqueeze(1)) ** 2 + 1e-8)
            g_dist = torch.sqrt((gcx.unsqueeze(2) - gcx.unsqueeze(1)) ** 2 + (gcy.unsqueeze(2) - gcy.unsqueeze(1)) ** 2 + 1e-8)

            eye_k = torch.eye(max_k, device=dev, dtype=torch.bool).unsqueeze(0)
            is_bed = (elem_type_k == 2) & room_exists
            is_fd = (elem_type_k == 8) & open_exists

            # 8a. Penalize bedroom-to-bedroom dispersion exceeding GT
            bed_pair = is_bed.unsqueeze(2) & is_bed.unsqueeze(1) & (~eye_k)
            bed_disp = (F.relu(p_dist - g_dist) ** 2) * bed_pair.float()
            n_bp = bed_pair.float().sum(dim=(1, 2)).clamp(min=1.0)
            has_bp = bed_pair.any(dim=(1, 2)).float()
            loss_bed_coh = ((bed_disp.sum(dim=(1, 2)) / n_bp) * w_t * has_bp).sum() * scale_geom

            # 8b. Penalize bedrooms encroaching closer to front_door than GT
            fd_bed = is_fd.unsqueeze(2) & is_bed.unsqueeze(1)
            entry_encroach = (F.relu(g_dist - p_dist) ** 2) * fd_bed.float()
            n_fb = fd_bed.float().sum(dim=(1, 2)).clamp(min=1.0)
            has_fb = fd_bed.any(dim=(1, 2)).float()
            loss_entry = ((entry_encroach.sum(dim=(1, 2)) / n_fb) * w_t * has_fb).sum() * scale_geom

            total_loss = total_loss + float(self.cfg.zoning_cohesion_loss_weight) * (loss_bed_coh + loss_entry)

        # 9. Exact differentiable Shoelace polygon area fidelity across ALL rooms (interior + balconies)
        if self.cfg.area_loss_weight > 0.0:
            p_next = torch.gather(p, dim=1, index=nxt_idx)
            g_next = torch.gather(g, dim=1, index=nxt_idx)
            p_cross = (p[:, :, 0] * p_next[:, :, 1] - p[:, :, 1] * p_next[:, :, 0]) * pad_sub.float()
            g_cross = (g[:, :, 0] * g_next[:, :, 1] - g[:, :, 1] * g_next[:, :, 0]) * pad_sub.float()
            p_area = 0.5 * (p_cross.unsqueeze(1) * mem_room.float()).sum(dim=2).abs()
            g_area = 0.5 * (g_cross.unsqueeze(1) * mem_room.float()).sum(dim=2).abs()
            area_sq = ((torch.sqrt(p_area + 1e-6) - torch.sqrt(g_area + 1e-6)) ** 2) * any_room_exists.float()
            n_ar = any_room_exists.float().sum(dim=1).clamp(min=1.0)
            loss_area = ((area_sq.sum(dim=1) / n_ar) * w_t).sum() * scale_geom
            total_loss = total_loss + float(self.cfg.area_loss_weight) * loss_area

        return total_loss

    def training_loss(
        self,
        model: nn.Module,
        batch: Dict[str, torch.Tensor],
        t: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Continuous + discrete + geometric auxiliary diffusion loss.

        - Continuous branch: L2 loss between true noise and predicted noise on all timesteps.
        - Geometric auxiliary loss: excess overlap, boundary containment, orthogonal straightness,
          and shared-wall alignment on samples with t < geom_loss_t (default 200).
        - Discrete branch: L2 loss between binary-encoded ground-truth x_0 and predicted bits
          on samples with t < discrete_train_t (default 32), with unbiased micro-batch weighting.
        """
        x_0 = batch["coords"]
        fixed_mask = batch["fixed_mask"]
        padding_mask = batch["padding_mask"]
        bsz = x_0.shape[0]

        t_cpu: Optional[torch.Tensor] = None
        if t is None:
            # Sample timesteps on CPU so checking t < threshold never stalls the GPU
            t_cpu = torch.randint(0, self.num_timesteps, (bsz,), dtype=torch.long)
            t = t_cpu.to(x_0.device, non_blocking=True)

        noise = torch.randn_like(x_0)
        x_t = self.q_sample(x_0=x_0, t=t, noise=noise, fixed_mask=fixed_mask)
        pred_noise = model(x_t, t, batch)

        # Active mask: unfixed AND valid (non-padded)
        active = (~fixed_mask) & padding_mask
        active_f = active.unsqueeze(-1).to(x_0.dtype)
        sq_err = ((noise - pred_noise) ** 2) * active_f
        denom = (active_f.sum() * 2.0).clamp(min=1.0)
        total_loss = sq_err.sum() / denom

        # Differentiable geometric & architectural auxiliary losses (for t < geom_loss_t)
        has_geom_weights = (
            self.cfg.geom_loss_t > 0
            and (
                self.cfg.overlap_loss_weight > 0.0
                or self.cfg.boundary_loss_weight > 0.0
                or self.cfg.ortho_loss_weight > 0.0
                or self.cfg.shared_wall_loss_weight > 0.0
                or self.cfg.opening_ground_loss_weight > 0.0
                or self.cfg.compactness_loss_weight > 0.0
                or self.cfg.adjacency_contact_loss_weight > 0.0
                or self.cfg.zoning_cohesion_loss_weight > 0.0
                or self.cfg.area_loss_weight > 0.0
            )
        )
        if has_geom_weights:
            if t_cpu is not None:
                geom_idx_cpu = torch.nonzero(t_cpu < self.cfg.geom_loss_t, as_tuple=False).squeeze(-1)
                has_geom = geom_idx_cpu.numel() > 0
                geom_sel: Optional[torch.Tensor] = (
                    geom_idx_cpu.to(x_0.device, non_blocking=True) if has_geom else None
                )
            else:
                geom_idx = torch.nonzero(t < self.cfg.geom_loss_t, as_tuple=False).squeeze(-1)
                has_geom = geom_idx.numel() > 0
                geom_sel = geom_idx if has_geom else None

            if has_geom and geom_sel is not None:
                batch_g = _slice_batch(batch, geom_sel)
                x_0_pred_g = self.predict_x0_from_eps(x_t[geom_sel], t[geom_sel], pred_noise[geom_sel])
                loss_geom = self._geometric_auxiliary_loss(
                    x_0_pred=x_0_pred_g,
                    x_0_gt=batch_g["coords"],
                    t_sub=t[geom_sel],
                    batch_sub=batch_g,
                    total_bsz=bsz,
                )
                total_loss = total_loss + loss_geom.to(total_loss.dtype)

        # HouseDiffusion discrete denoising loss (only for t < discrete_train_t)
        enable_discrete, num_bits = _discrete_settings(model)
        if enable_discrete and self.cfg.discrete_loss_weight > 0.0:
            if t_cpu is not None:
                disc_idx_cpu = torch.nonzero(t_cpu < self.cfg.discrete_train_t, as_tuple=False).squeeze(-1)
                has_disc = disc_idx_cpu.numel() > 0
                disc_sel: Optional[torch.Tensor] = (
                    disc_idx_cpu.to(x_0.device, non_blocking=True) if has_disc else None
                )
            else:
                disc_idx = torch.nonzero(t < self.cfg.discrete_train_t, as_tuple=False).squeeze(-1)
                has_disc = disc_idx.numel() > 0
                disc_sel = disc_idx if has_disc else None

            if has_disc and disc_sel is not None:
                batch_sub = _slice_batch(batch, disc_sel)
                x_0_sub = batch_sub["coords"]
                x_t_sub = x_t[disc_sel]
                t_sub = t[disc_sel]
                pred_noise_sub = pred_noise[disc_sel]
                fixed_sub = batch_sub["fixed_mask"]
                pad_sub = batch_sub["padding_mask"]

                # Compute continuous x_0 estimate and detach before discrete branch
                x_0_cont = self.predict_x0_from_eps(x_t_sub, t_sub, pred_noise_sub)
                if self.cfg.clip_denoised:
                    x_0_cont = torch.clamp(x_0_cont, -self.cfg.clip_range, self.cfg.clip_range)
                x_0_cont = (
                    torch.where(fixed_sub.unsqueeze(-1), x_0_sub, x_0_cont)
                    * pad_sub.unsqueeze(-1).to(x_0_cont.dtype)
                ).detach()

                disc_fn = getattr(model, "_compiled_forward_discrete", None) or model.forward_discrete
                pred_bits = disc_fn(x_0_cont, t_sub, batch_sub)  # type: ignore[operator]
                gt_bits = coords_to_bits(x_0_sub, num_bits=num_bits).to(pred_bits.dtype)

                active_sub = ((~fixed_sub) & pad_sub).unsqueeze(-1).to(pred_bits.dtype)
                disc_sq_err = ((gt_bits - pred_bits) ** 2) * active_sub
                # Unbiased importance normalization by expected low-t active tokens:
                # ensures gradient accumulation across micro-batches produces the exact same
                # expected loss_disc weight regardless of micro_batch_size.
                p_disc = float(min(self.cfg.discrete_train_t, self.num_timesteps)) / float(
                    max(self.num_timesteps, 1)
                )
                expected_disc_denom = (
                    active_f.sum().to(pred_bits.dtype) * p_disc * float(2 * num_bits)
                ).clamp(min=1.0)
                loss_disc = disc_sq_err.sum() / expected_disc_denom
                total_loss = total_loss + float(self.cfg.discrete_loss_weight) * loss_disc

        return total_loss

    @torch.no_grad()
    def _refine_x0_discrete(
        self,
        model: nn.Module,
        x_0_pred: torch.Tensor,
        t: torch.Tensor,
        t_index: int,
        batch: Dict[str, torch.Tensor],
    ) -> torch.Tensor:
        """Apply HouseDiffusion discrete branch refinement when t < discrete_sample_t."""
        fixed_mask = batch["fixed_mask"].unsqueeze(-1)
        x_fixed = batch["coords"]
        padding_mask = batch["padding_mask"].unsqueeze(-1).to(x_0_pred.dtype)

        # Ensure fixed corners are exact before entering the discrete branch
        x_0_pred = torch.where(fixed_mask, x_fixed, x_0_pred) * padding_mask

        enable_discrete, num_bits = _discrete_settings(model)
        if enable_discrete and t_index < self.cfg.discrete_sample_t:
            disc_fn = getattr(model, "_compiled_forward_discrete", None) or model.forward_discrete
            pred_bits = disc_fn(x_0_pred, t, batch)  # type: ignore[operator]
            x_0_disc = bits_to_coords(pred_bits, num_bits=num_bits).to(x_0_pred.dtype)
            x_0_pred = torch.where(fixed_mask, x_fixed, x_0_disc) * padding_mask

        return x_0_pred

    @torch.no_grad()
    def _predict_eps_cfg(
        self,
        model: nn.Module,
        x_t: torch.Tensor,
        t: torch.Tensor,
        batch: Dict[str, torch.Tensor],
        guidance_scale: float = 1.0,
        uncond_batch: Optional[Dict[str, torch.Tensor]] = None,
    ) -> torch.Tensor:
        """Predict noise with optional batched Classifier-Free Guidance (CFG) on architectural conditioning."""
        if guidance_scale <= 1.0 or not _arch_cond_enabled(model):
            return model(x_t, t, batch)
        ub = uncond_batch if uncond_batch is not None else _make_uncond_arch_batch(batch)
        both_batch = _cat_batches(batch, ub)
        x_both = torch.cat([x_t, x_t], dim=0)
        t_both = torch.cat([t, t], dim=0)
        eps_both = model(x_both, t_both, both_batch)
        eps_cond, eps_uncond = eps_both.chunk(2, dim=0)
        return eps_uncond + float(guidance_scale) * (eps_cond - eps_uncond)

    @torch.no_grad()
    def p_sample_step(
        self,
        model: nn.Module,
        x_t: torch.Tensor,
        t_index: int,
        batch: Dict[str, torch.Tensor],
        generator: Optional[torch.Generator] = None,
        guidance_scale: float = 1.0,
        uncond_batch: Optional[Dict[str, torch.Tensor]] = None,
    ) -> torch.Tensor:
        """Single reverse DDPM transition p_theta(x_{t-1} | x_t) with CFG, discrete refinement, and fixed clamping."""
        bsz = x_t.shape[0]
        t = torch.full((bsz,), t_index, device=x_t.device, dtype=torch.long)
        eps = self._predict_eps_cfg(
            model, x_t, t, batch, guidance_scale=guidance_scale, uncond_batch=uncond_batch
        )
        x_0_pred = self.predict_x0_from_eps(x_t, t, eps)
        if self.cfg.clip_denoised:
            x_0_pred = torch.clamp(x_0_pred, -self.cfg.clip_range, self.cfg.clip_range)
        x_0_pred = self._refine_x0_discrete(model, x_0_pred, t, t_index, batch)

        coef1 = self._extract(self.posterior_mean_coef1, t, x_t.shape)
        coef2 = self._extract(self.posterior_mean_coef2, t, x_t.shape)
        mean = coef1 * x_0_pred + coef2 * x_t

        if t_index > 0:
            log_var = self._extract(self.posterior_log_variance_clipped, t, x_t.shape)
            z = torch.randn(x_t.shape, dtype=x_t.dtype, device=x_t.device, generator=generator)
            x_prev = mean + torch.exp(0.5 * log_var) * z
        else:
            x_prev = x_0_pred

        fixed_mask = batch["fixed_mask"].unsqueeze(-1)
        x_fixed = batch["coords"]
        x_prev = torch.where(fixed_mask, x_fixed, x_prev)
        return x_prev * batch["padding_mask"].unsqueeze(-1).to(x_prev.dtype)

    @torch.no_grad()
    def sample_ddpm(
        self,
        model: nn.Module,
        batch: Dict[str, torch.Tensor],
        generator: Optional[torch.Generator] = None,
        guidance_scale: float = 1.0,
    ) -> torch.Tensor:
        """Full T-step DDPM reverse sampling loop Eq. (6) with fixed-element clamping and optional CFG."""
        x_ref = batch["coords"]
        fixed_mask = batch["fixed_mask"].unsqueeze(-1)
        padding_mask = batch["padding_mask"].unsqueeze(-1).to(x_ref.dtype)
        uncond_batch = (
            _make_uncond_arch_batch(batch)
            if (guidance_scale > 1.0 and _arch_cond_enabled(model))
            else None
        )

        x_t = torch.randn(x_ref.shape, dtype=x_ref.dtype, device=x_ref.device, generator=generator)
        x_t = torch.where(fixed_mask, x_ref, x_t) * padding_mask

        for t_idx in reversed(range(self.num_timesteps)):
            x_t = self.p_sample_step(
                model,
                x_t,
                t_idx,
                batch,
                generator=generator,
                guidance_scale=guidance_scale,
                uncond_batch=uncond_batch,
            )
        return x_t

    @torch.no_grad()
    def sample_ddim(
        self,
        model: nn.Module,
        batch: Dict[str, torch.Tensor],
        num_steps: int = 100,
        eta: float = 0.0,
        generator: Optional[torch.Generator] = None,
        dense_discrete_tail: bool = True,
        guidance_scale: float = 1.0,
    ) -> torch.Tensor:
        """Strided DDIM reverse sampling loop with exact fixed-corner clamping and optional CFG."""
        x_ref = batch["coords"]
        fixed_mask = batch["fixed_mask"].unsqueeze(-1)
        padding_mask = batch["padding_mask"].unsqueeze(-1).to(x_ref.dtype)
        bsz = x_ref.shape[0]
        uncond_batch = (
            _make_uncond_arch_batch(batch)
            if (guidance_scale > 1.0 and _arch_cond_enabled(model))
            else None
        )

        steps = min(max(int(num_steps), 1), self.num_timesteps)
        enable_discrete, _ = _discrete_settings(model)
        tail_t = int(self.cfg.discrete_sample_t)

        if (
            dense_discrete_tail
            and enable_discrete
            and tail_t > 1
            and steps >= 16
            and self.num_timesteps > tail_t
        ):
            # Strided DDIM from T-1 down to tail_t, then dense 1-step discrete refinement (tail_t-1 .. 0)
            coarse = torch.linspace(
                self.num_timesteps - 1, tail_t, steps, dtype=torch.long, device=x_ref.device
            )
            tail = torch.arange(tail_t - 1, -1, -1, dtype=torch.long, device=x_ref.device)
            time_seq = torch.cat([coarse, tail], dim=0)
            # Remove any duplicate adjacent timesteps while preserving strictly decreasing order
            time_seq = torch.unique_consecutive(time_seq)
        else:
            time_seq = torch.linspace(self.num_timesteps - 1, 0, steps, dtype=torch.long, device=x_ref.device)

        x_t = torch.randn(x_ref.shape, dtype=x_ref.dtype, device=x_ref.device, generator=generator)
        x_t = torch.where(fixed_mask, x_ref, x_t) * padding_mask

        for i in range(len(time_seq)):
            t_cur = int(time_seq[i].item())
            t_prev = int(time_seq[i + 1].item()) if i + 1 < len(time_seq) else -1

            t_tensor = torch.full((bsz,), t_cur, device=x_ref.device, dtype=torch.long)
            eps = self._predict_eps_cfg(
                model,
                x_t,
                t_tensor,
                batch,
                guidance_scale=guidance_scale,
                uncond_batch=uncond_batch,
            )
            x_0_pred = self.predict_x0_from_eps(x_t, t_tensor, eps)
            if self.cfg.clip_denoised:
                x_0_pred = torch.clamp(x_0_pred, -self.cfg.clip_range, self.cfg.clip_range)
            x_0_pred = self._refine_x0_discrete(model, x_0_pred, t_tensor, t_cur, batch)

            if t_prev < 0:
                x_t = x_0_pred
            else:
                ab_cur = self.alphas_cumprod[t_cur]
                ab_prev = self.alphas_cumprod[t_prev]
                # Re-derive effective eps consistent with clipped / discretely refined x_0_pred
                eps_eff = (x_t - torch.sqrt(ab_cur) * x_0_pred) / torch.sqrt(
                    torch.clamp(1.0 - ab_cur, min=1e-12)
                )
                sigma = eta * torch.sqrt((1.0 - ab_prev) / (1.0 - ab_cur) * (1.0 - ab_cur / ab_prev))
                dir_xt = torch.sqrt(torch.clamp(1.0 - ab_prev - sigma ** 2, min=0.0)) * eps_eff
                if eta > 0.0:
                    z = torch.randn(x_ref.shape, dtype=x_ref.dtype, device=x_ref.device, generator=generator)
                else:
                    z = torch.zeros_like(x_ref)
                x_t = torch.sqrt(ab_prev) * x_0_pred + dir_xt + sigma * z

            x_t = torch.where(fixed_mask, x_ref, x_t) * padding_mask

        return x_t
