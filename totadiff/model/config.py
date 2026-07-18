from dataclasses import dataclass
from typing import Tuple, Optional


@dataclass
class TotaDiffConfig:
    vocab_size: int = 8192
    d_model: int = 512
    attn_dim: int = 512
    num_heads: int = 8
    num_kv_heads: int = 4
    num_layers: int = 12
    max_seq_len: int = 1024
    max_completion_len: int = 64
    pad_token_id: int = 0
    mask_token_id: int = 1
    bos_token_id: int = 2
    eos_token_id: int = 3
    cursor_token_id: int = 4

    rope_theta: float = 100000.0

    mlp_type: str = "swiglu"
    intermediate_dim: Optional[int] = None
    use_hadamard_mlp: bool = False
    hadamard_dim: Optional[int] = None

    engram_layers: Tuple[int, ...] = (2, 8)
    engram_orders: Tuple[int, ...] = (2, 3)
    engram_heads: int = 2
    engram_slots: int = 8192
    engram_sub_dim: int = 64

    mhc_lanes: int = 1

    time_embed_dim: int = 128
    num_diffusion_steps: int = 4
    noise_schedule: str = "cosine"

    min_mask_len: int = 1
    max_mask_len: int = 64
    confidence_threshold: float = 0.65
    confidence_loss_weight: float = 0.25
    early_stop_threshold: float = 0.95

    fim_prefix_id: int = 5
    fim_suffix_id: int = 6
    fim_middle_id: int = 7

    def __post_init__(self):
        if self.use_hadamard_mlp:
            self.mlp_type = "hadamard"
        if self.hadamard_dim is None:
            self.hadamard_dim = 1 << (self.d_model - 1).bit_length()
        if self.intermediate_dim is None:
            raw_dim = int(2 * (4 * self.d_model) / 3)
            self.intermediate_dim = ((raw_dim + 63) // 64) * 64
        if self.attn_dim is None:
            self.attn_dim = self.d_model
        self.engram_layers = tuple(self.engram_layers)
        self.engram_orders = tuple(self.engram_orders)


PRESETS = {
    "tiny": TotaDiffConfig(
        vocab_size=8192,
        d_model=256,
        attn_dim=256,
        num_heads=4,
        num_kv_heads=2,
        num_layers=8,
        mlp_type="swiglu",
        mhc_lanes=1,
        engram_layers=(1, 4),
        engram_slots=4096,
        max_seq_len=512,
    ),
    "base": TotaDiffConfig(
        vocab_size=8192,
        d_model=512,
        attn_dim=512,
        num_heads=8,
        num_kv_heads=4,
        num_layers=12,
        mlp_type="swiglu",
        mhc_lanes=1,
        engram_layers=(2, 8),
        engram_slots=8192,
        max_seq_len=1024,
    ),
    "large": TotaDiffConfig(
        vocab_size=16384,
        d_model=768,
        attn_dim=768,
        num_heads=12,
        num_kv_heads=6,
        num_layers=18,
        mlp_type="swiglu",
        mhc_lanes=1,
        engram_layers=(2, 9, 15),
        engram_slots=16384,
        max_seq_len=2048,
    ),
}
