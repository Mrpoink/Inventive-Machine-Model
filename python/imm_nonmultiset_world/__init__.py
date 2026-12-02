"""Stage 2 non-multiset world and failure-mode harness. No model training."""

from imm_nonmultiset_world.world import (
    DISTRACTOR_REGIMES,
    LAWS,
    N_SLOTS,
    apply_law,
    held_eval,
    make_episode,
    oracle_role,
    train_epoch,
)

__all__ = [
    "DISTRACTOR_REGIMES",
    "LAWS",
    "N_SLOTS",
    "apply_law",
    "held_eval",
    "make_episode",
    "oracle_role",
    "train_epoch",
]
