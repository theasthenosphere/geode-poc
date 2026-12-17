"""geode_poc — Minimal clean-room PyTorch proof-of-concept for GEODE."""
from .checkpoint import load_checkpoint, save_checkpoint
from .growth import (
    expand_bank,
    max_incumbent_drift,
    snapshot_incumbents,
    train_isolated_step,
    verify_cond2_ablate_zero,
)
from .model import BankedSwiGLU, GeodeConfig, GeodeModel, TernarySwiGLUBank
from .packed_ternary import BitLinear

__all__ = [
    "BankedSwiGLU",
    "BitLinear",
    "GeodeConfig",
    "GeodeModel",
    "TernarySwiGLUBank",
    "expand_bank",
    "load_checkpoint",
    "max_incumbent_drift",
    "save_checkpoint",
    "snapshot_incumbents",
    "train_isolated_step",
    "verify_cond2_ablate_zero",
]
