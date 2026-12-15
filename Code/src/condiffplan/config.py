"""Vocabularies and configuration dataclasses for ConDiffPlan on ResPlan."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, Optional

# 9-class room vocabulary allowed in FloorplanGraph.nodes
# Note: corridor & foyer are appended after the original 7 classes so legacy indices remain unchanged.
ROOM_TYPES: tuple[str, ...] = (
    "living",
    "bedroom",
    "bathroom",
    "kitchen",
    "balcony",
    "storage",
    "stair",
    "corridor",
    "foyer",
)
ROOM_TYPE_TO_ID: dict[str, int] = {t: i for i, t in enumerate(ROOM_TYPES)}

# Internal 13-class geometric element vocabulary used by the diffusion Transformer
# Indices 0..10 match legacy 11-class checkpoints verbatim for backward compatibility.
ELEM_TYPES: tuple[str, ...] = (
    "boundary",    # 0 (ResPlan 'inner')
    "living",      # 1
    "bedroom",     # 2
    "bathroom",    # 3
    "kitchen",     # 4
    "balcony",     # 5
    "storage",     # 6
    "stair",       # 7
    "front_door",  # 8 (instantiated from room.has_front_door)
    "door",        # 9 (instantiated from via_door edge)
    "window",      # 10 (instantiated from via_window edge / room.num_exterior_windows)
    "corridor",    # 11 (decomposed private bedroom/bathroom hallway)
    "foyer",       # 12 (decomposed entrance vestibule)
)
ELEM_TYPE_TO_ID: dict[str, int] = {t: i for i, t in enumerate(ELEM_TYPES)}

# Allowed room-to-room connection edge types in the input bubble diagram
GRAPH_EDGE_TYPES: tuple[str, ...] = (
    "via_door",
    "adjacency",
    "via_window",
    "wet_wall",
)

# Internal 9-class relational attention edge vocabulary (0..7 preserved for legacy checkpoints)
REL_EDGE_TYPES: tuple[str, ...] = (
    "none",            # 0 (no direct link / self)
    "via_door",        # 1 (room <-> room connected via door)
    "adjacency",       # 2 (room <-> room open passage / adjacency)
    "via_window",      # 3 (room <-> room connected via window)
    "direct",          # 4 (front_door <-> entry room)
    "door_to_room",    # 5 (door polygon <-> connected rooms)
    "window_to_room",  # 6 (window polygon <-> connected room(s))
    "in_boundary",     # 7 (room / opening <-> house boundary)
    "wet_wall",        # 8 (shared plumbing/service wall between wet rooms)
)
REL_EDGE_TYPE_TO_ID: dict[str, int] = {t: i for i, t in enumerate(REL_EDGE_TYPES)}

# Architectural functional zones (0 = 'none' / dropped for CFG)
ZONE_TYPES: tuple[str, ...] = (
    "none",        # 0
    "public",      # 1 (living)
    "private",     # 2 (bedroom, private storage)
    "service",     # 3 (kitchen, bathroom, pantry/utility)
    "circulation", # 4 (corridor, foyer, stair)
    "outdoor",     # 5 (balcony)
)
ZONE_TYPE_TO_ID: dict[str, int] = {t: i for i, t in enumerate(ZONE_TYPES)}

# Architectural room sub-roles (0 = 'none' / dropped for CFG)
ROOM_ROLE_TYPES: tuple[str, ...] = (
    "none",      # 0
    "master",    # 1 (primary bedroom)
    "standard",  # 2 (secondary bedroom)
    "ensuite",   # 3 (private bathroom attached to one bedroom)
    "shared",    # 4 (shared family bathroom off corridor/multiple bedrooms)
    "powder",    # 5 (guest half-bath near living/foyer)
)
ROOM_ROLE_TO_ID: dict[str, int] = {t: i for i, t in enumerate(ROOM_ROLE_TYPES)}

# Default corner count fallbacks per element type if corner_stats.json is unavailable
DEFAULT_CORNER_COUNTS: dict[str, int] = {
    "boundary": 12,
    "living": 8,
    "bedroom": 4,
    "bathroom": 4,
    "kitchen": 4,
    "balcony": 4,
    "storage": 4,
    "stair": 6,
    "corridor": 6,
    "foyer": 4,
    "front_door": 4,
    "door": 4,
    "window": 4,
}


@dataclass
class DataConfig:
    """Dataset preprocessing and heuristic conditioning parameters."""

    data_path: str = "../Dataset/ResPlan.pkl"
    split_path: str = "../Dataset/split.json"
    cache_dir: str = "data_cache"
    simplify_tolerance: float = 1.0
    max_elements: int = 80
    max_corners_per_elem: int = 64
    wall_aug_points: int = 8
    norm_margin: float = 0.95
    include_augmented_split: bool = False
    p_fix_boundary: float = 0.5
    p_fix_rooms: float = 0.5
    p_condition_area: float = 0.5
    random_dihedral: bool = True
    merge_wall_gaps: bool = True
    decompose_circulation: bool = True
    extract_wet_walls: bool = True
    p_drop_arch_cond: float = 0.15
    quality_sampling_power: float = 1.5
    complexity_sampling_power: float = 1.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ModelConfig:
    """ConDiffPlan Transformer backbone hyperparameters (with HouseDiffusion discrete branch)."""

    d_model: int = 768
    n_heads: int = 12
    n_layers: int = 12
    d_ff: int = 3072
    dropout: float = 0.1
    num_elem_types: int = len(ELEM_TYPES)
    max_elements: int = 80
    max_corners: int = 64
    num_rel_edge_types: int = len(REL_EDGE_TYPES)
    wall_aug_points: int = 8
    enable_discrete: bool = True
    discrete_num_bits: int = 8
    discrete_n_layers: int = 4
    enable_arch_cond: bool = True
    num_zone_types: int = len(ZONE_TYPES)
    num_role_types: int = len(ROOM_ROLE_TYPES)
    enable_spatial_bias: bool = True
    enable_hop_bias: bool = True
    enable_qk_norm: bool = True
    enable_branch_gates: bool = True
    max_hop_dist: int = 5
    grad_checkpointing: bool = False

    @property
    def token_input_dim(self) -> int:
        # Base: 2*L wall points + num_elem_types + max_elements + max_corners + fixed_flag(1) + norm_area(1) + has_area(1)
        # Arch cond (optional): + num_zone_types + num_role_types + quality_score(1) + has_quality(1)
        base = (
            2 * self.wall_aug_points
            + self.num_elem_types
            + self.max_elements
            + self.max_corners
            + 3
        )
        if self.enable_arch_cond:
            return base + self.num_zone_types + self.num_role_types + 2
        return base

    @property
    def discrete_out_dim(self) -> int:
        return 2 * self.discrete_num_bits

    @property
    def discrete_token_input_dim(self) -> int:
        return self.token_input_dim + self.discrete_out_dim

    @classmethod
    def preset(cls, name: str = "default") -> "ModelConfig":
        if name == "default":
            return cls(
                d_model=768,
                n_heads=12,
                n_layers=12,
                d_ff=3072,
                dropout=0.1,
                max_elements=80,
                discrete_n_layers=4,
            )
        if name == "large":
            return cls(
                d_model=640,
                n_heads=10,
                n_layers=10,
                d_ff=2560,
                dropout=0.1,
                max_elements=80,
                discrete_n_layers=3,
            )
        if name == "medium":
            return cls(
                d_model=512,
                n_heads=8,
                n_layers=6,
                d_ff=2048,
                dropout=0.1,
                max_elements=80,
                discrete_n_layers=2,
            )
        if name == "small":
            return cls(
                d_model=256,
                n_heads=8,
                n_layers=4,
                d_ff=1024,
                dropout=0.1,
                max_elements=80,
                discrete_n_layers=2,
            )
        if name == "tiny":
            return cls(
                d_model=128,
                n_heads=4,
                n_layers=2,
                d_ff=256,
                dropout=0.0,
                max_elements=80,
                discrete_n_layers=1,
            )
        raise ValueError(f"Unknown ModelConfig preset: {name!r}")

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class DiffusionConfig:
    """Forward and reverse diffusion schedule configuration."""

    num_timesteps: int = 1000
    schedule: str = "cosine"
    cosine_s: float = 0.008
    clip_denoised: bool = True
    clip_range: float = 1.0
    discrete_train_t: int = 32
    discrete_sample_t: int = 32
    discrete_loss_weight: float = 1.0
    min_snr_gamma: float = 5.0
    geom_loss_t: int = 400
    sdf_grid_res: int = 48
    sdf_tau: float = 0.015
    sdf_overlap_loss_weight: float = 1.5
    sdf_boundary_loss_weight: float = 1.0
    sdf_cavity_loss_weight: float = 0.25
    door_wall_loss_weight: float = 1.5
    door_span_contact_loss_weight: float = 1.0
    overlap_loss_weight: float = 0.10
    ortho_loss_weight: float = 0.1
    shared_wall_loss_weight: float = 0.25
    boundary_loss_weight: float = 0.25
    opening_ground_loss_weight: float = 0.25
    compactness_loss_weight: float = 0.15
    adjacency_contact_loss_weight: float = 0.25
    zoning_cohesion_loss_weight: float = 0.10
    area_loss_weight: float = 0.30

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class TrainConfig:
    """Training loop hyperparameters (matching ConDiffPlan section 4.2)."""

    batch_size: int = 64
    lr: float = 1e-4
    lr_min: float = 1e-6
    warmup_steps: int = 2_000
    lr_schedule: str = "cosine"
    weight_decay: float = 1e-4
    total_steps: int = 500_000
    ema_decay: float = 0.9999
    grad_clip: float = 1.0
    amp: bool = True
    precision: str = "auto"
    micro_batch_size: Optional[int] = None
    grad_checkpointing: bool = False
    compile_model: bool = False
    bucket_batching: bool = True
    num_workers: int = -1
    log_every: int = 100
    val_every: int = 2_000
    save_every: int = 0  # Disabled by default; only best.pt and latest.pt are written
    early_stop_patience: int = 0       # 0 = disabled; N = stop after N val checks without improvement
    early_stop_min_delta: float = 1e-4
    early_stop_min_steps: int = 50_000
    checkpoint_dir: str = "checkpoints"
    metrics_dir: Optional[str] = "metrics"  # Git-tracked directory for end-of-training metrics_<id>.json (None = disabled)
    final_eval_samples: int = 50            # Number of test/val plans for end-of-training generative eval (0 = skip)
    final_eval_candidates: int = 10
    final_eval_steps: int = 50
    seed: int = 42

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
