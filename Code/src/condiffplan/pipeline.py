"""High-level inference pipeline mapping a room-only FloorplanGraph -> VectorFloorplan."""

from __future__ import annotations

from dataclasses import fields as dataclass_fields
import json
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Tuple, Union

import numpy as np
import torch

from condiffplan.config import DiffusionConfig, ModelConfig
from condiffplan.data.dataset import (
    build_attention_masks,
    collate_floorplans,
    compute_element_hop_distances,
    expand_graph_to_tokens,
)
from condiffplan.model.diffusion import ConditionalGaussianDiffusion
from condiffplan.model.transformer import ConDiffPlanTransformer
from condiffplan.postprocess import (
    cleanup_vector_floorplan,
    select_best_candidate,
    tokens_to_vector_floorplan,
)
from condiffplan.schema import FloorplanGraph, VectorFloorplan


def resolve_device(device: str = "auto") -> torch.device:
    if device == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(device)


class ConDiffPlanPipeline:
    """End-to-end conditional vector floorplan generator with Multi-Candidate Selection."""

    def __init__(
        self,
        model: ConDiffPlanTransformer,
        diffusion: ConditionalGaussianDiffusion,
        corner_stats: Optional[Dict[str, Dict[int, int]]] = None,
        device: Union[str, torch.device] = "auto",
    ) -> None:
        self.device = resolve_device(str(device)) if isinstance(device, str) else device
        self.model = model.to(self.device)
        self.model.eval()
        self.diffusion = diffusion.to(self.device)
        self.corner_stats = corner_stats

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: Union[str, Path],
        corner_stats_path: Optional[Union[str, Path]] = None,
        device: str = "auto",
        use_ema: bool = True,
    ) -> "ConDiffPlanPipeline":
        dev = resolve_device(device)
        ckpt = torch.load(checkpoint_path, map_location=dev, weights_only=False)

        raw_model_cfg = dict(ckpt["model_config"])
        # Backward compatibility: checkpoints saved before discrete denoising, arch conditioning,
        # or v4 spatial/hop/QK-Norm/branch-gate attention upgrades
        for legacy_false_key in (
            "enable_discrete",
            "enable_arch_cond",
            "enable_spatial_bias",
            "enable_hop_bias",
            "enable_qk_norm",
            "enable_branch_gates",
        ):
            if legacy_false_key not in raw_model_cfg:
                raw_model_cfg[legacy_false_key] = False
        valid_model_keys = {f.name for f in dataclass_fields(ModelConfig)}
        model_cfg = ModelConfig(**{k: v for k, v in raw_model_cfg.items() if k in valid_model_keys})

        raw_diff_cfg = dict(ckpt["diffusion_config"])
        valid_diff_keys = {f.name for f in dataclass_fields(DiffusionConfig)}
        diff_cfg = DiffusionConfig(**{k: v for k, v in raw_diff_cfg.items() if k in valid_diff_keys})

        model = ConDiffPlanTransformer(model_cfg)
        state_key = "ema_state_dict" if (use_ema and "ema_state_dict" in ckpt) else "model_state_dict"
        model.load_state_dict(ckpt[state_key])

        diffusion = ConditionalGaussianDiffusion(diff_cfg)

        corner_stats = ckpt.get("corner_stats")
        if corner_stats_path is not None and Path(corner_stats_path).exists():
            with open(corner_stats_path, "r") as f:
                raw_stats = json.load(f)
            corner_stats = {
                t: {int(k): int(v) for k, v in d.items()} for t, d in raw_stats.items()
            }

        return cls(
            model=model,
            diffusion=diffusion,
            corner_stats=corner_stats,
            device=dev,
        )

    def _prepare_candidate_item(
        self,
        graph: FloorplanGraph,
        rng: np.random.Generator,
    ) -> Dict[str, Any]:
        expanded = expand_graph_to_tokens(
            graph=graph,
            corner_stats=self.corner_stats,
            rng=rng,
            max_elements=self.model.cfg.max_elements,
            max_corners=self.model.cfg.max_corners,
        )
        room_mask, rel_mask, rel_edge_type = build_attention_masks(
            elem_idx=expanded["elem_idx"],
            edge_index=expanded["edge_index"],
            edge_type=expanded["edge_type"],
            num_elements=len(expanded["manifest"]),
        )
        elem_hop = compute_element_hop_distances(
            edge_index=expanded["edge_index"],
            edge_type=expanded["edge_type"],
            num_elements=len(expanded["manifest"]),
            max_hop=int(getattr(self.model.cfg, "max_hop_dist", 5)),
        )
        e_idx_arr = expanded["elem_idx"]
        hop_dist = elem_hop[e_idx_arr[:, None], e_idx_arr[None, :]].astype(np.int64)
        np.fill_diagonal(hop_dist, 0)
        return {
            "coords": torch.from_numpy(expanded["coords"]),
            "elem_type": torch.from_numpy(expanded["elem_type"]),
            "elem_idx": torch.from_numpy(expanded["elem_idx"]),
            "corner_idx": torch.from_numpy(expanded["corner_idx"]),
            "next_corner_idx": torch.from_numpy(expanded["next_corner_idx"]),
            "fixed_mask": torch.from_numpy(expanded["fixed_mask"]),
            "norm_area": torch.from_numpy(expanded["norm_area"]),
            "has_area": torch.from_numpy(expanded["has_area"]),
            "zone_id": torch.from_numpy(expanded["zone_id"]),
            "role_id": torch.from_numpy(expanded["role_id"]),
            "quality_score": torch.from_numpy(expanded["quality_score"]),
            "has_quality": torch.from_numpy(expanded["has_quality"]),
            "room_mask": torch.from_numpy(room_mask),
            "rel_mask": torch.from_numpy(rel_mask),
            "rel_edge_type": torch.from_numpy(rel_edge_type),
            "hop_dist": torch.from_numpy(hop_dist),
            "manifest": expanded["manifest"],
            "graph": expanded["graph"],
        }

    @torch.no_grad()
    def generate(
        self,
        graph: FloorplanGraph,
        num_candidates: int = 10,
        sampler: Literal["ddpm", "ddim"] = "ddim",
        num_steps: int = 100,
        eta: float = 0.0,
        seed: Optional[int] = None,
        return_all_candidates: bool = False,
        return_raw_plans: bool = False,
        cleanup: bool = True,
        snap_shared_walls: bool = True,
        resolve_overlaps: bool = True,
        guidance_scale: Optional[float] = None,
    ) -> Union[
        VectorFloorplan,
        List[VectorFloorplan],
        Tuple[VectorFloorplan, VectorFloorplan],
        Tuple[List[VectorFloorplan], List[VectorFloorplan]],
    ]:
        """Generate vector floorplan coordinates from a room-only connection graph.

        Args:
            graph: Input room-only FloorplanGraph with room attributes and typed edges.
            num_candidates: Number of parallel candidates N for Multi-Candidate Selection (default 10).
            sampler: 'ddim' (fast strided sampling + dense discrete tail) or 'ddpm' (full 1000-step sampling).
            num_steps: Number of coarse denoising steps when sampler == 'ddim'.
            eta: DDIM stochasticity parameter in [0, 1].
            seed: Optional random seed for deterministic generation.
            return_all_candidates: If True, return all N candidates sorted best-first.
            cleanup: If True, apply non-destructive orthogonal snapping, micro-notch pruning,
                and opening rectification (always preserving 0.0 drift on fixed elements).
            guidance_scale: Classifier-Free Guidance scale on architectural conditioning
                (default 1.5 when model has enable_arch_cond=True, else 1.0).
        """
        n_cand = max(1, int(num_candidates))
        rng = np.random.default_rng(seed)

        # Target top-tier architectural quality by default when arch conditioning is active
        eff_graph = graph
        if self.model.cfg.enable_arch_cond and graph.quality_score is None:
            eff_graph = FloorplanGraph(
                nodes=graph.nodes,
                edges=graph.edges,
                boundary=graph.boundary,
                coord_frame=graph.coord_frame,
                coords_are_normalized=graph.coords_are_normalized,
                plan_id=graph.plan_id,
                quality_score=1.0,
                site=graph.site,
            )

        eff_guidance = (
            float(guidance_scale)
            if guidance_scale is not None
            else (1.5 if self.model.cfg.enable_arch_cond else 1.0)
        )

        items = [self._prepare_candidate_item(eff_graph, rng) for _ in range(n_cand)]
        batch = collate_floorplans(items)

        tensor_keys = [
            "coords",
            "elem_type",
            "elem_idx",
            "corner_idx",
            "next_corner_idx",
            "fixed_mask",
            "norm_area",
            "has_area",
            "zone_id",
            "role_id",
            "quality_score",
            "has_quality",
            "padding_mask",
            "room_mask",
            "rel_mask",
            "rel_edge_type",
            "hop_dist",
        ]
        device_batch = {k: batch[k].to(self.device) for k in tensor_keys if k in batch}

        gen: Optional[torch.Generator] = None
        if seed is not None:
            gen = torch.Generator(device=self.device)
            gen.manual_seed(int(seed))

        if sampler == "ddpm":
            sampled_coords = self.diffusion.sample_ddpm(
                self.model, device_batch, generator=gen, guidance_scale=eff_guidance
            )
        elif sampler == "ddim":
            sampled_coords = self.diffusion.sample_ddim(
                self.model,
                device_batch,
                num_steps=num_steps,
                eta=eta,
                generator=gen,
                guidance_scale=eff_guidance,
            )
        else:
            raise ValueError(f"Unknown sampler: {sampler!r}")

        sampled_np = sampled_coords.cpu().numpy()
        paired_candidates: List[Tuple[VectorFloorplan, VectorFloorplan]] = []
        for i in range(n_cand):
            manifest_i = batch["manifests"][i]
            graph_i = batch["graphs"][i]
            m_i = sum(it.num_corners for it in manifest_i)
            raw_vplan = tokens_to_vector_floorplan(
                coords_norm=sampled_np[i, :m_i],
                manifest=manifest_i,
                graph=graph_i,
                compute_metrics=not cleanup,
            )
            final_vplan = raw_vplan
            if cleanup:
                target_areas_i = {
                    n.id: float(n.target_area)
                    for n in graph_i.nodes
                    if n.target_area is not None and float(n.target_area) > 0.0
                }
                final_vplan = cleanup_vector_floorplan(
                    raw_vplan,
                    snap_shared_walls=snap_shared_walls,
                    resolve_overlaps=resolve_overlaps,
                    target_areas=target_areas_i or None,
                )
            paired_candidates.append((final_vplan, raw_vplan))

        paired_candidates.sort(
            key=lambda pair: (
                pair[0].metrics.get("selection_score", pair[0].metrics.get("occupancy_ratio", 0.0)),
                pair[0].metrics.get("occupancy_ratio", 0.0),
            ),
            reverse=True,
        )

        if return_all_candidates:
            finals = [p[0] for p in paired_candidates]
            if return_raw_plans:
                return finals, [p[1] for p in paired_candidates]
            return finals

        best_final, best_raw = paired_candidates[0]
        if return_raw_plans:
            return best_final, best_raw
        return best_final
