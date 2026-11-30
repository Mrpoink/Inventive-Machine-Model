"""Unrolled rebuild heads on a clean unlabeled step.

The learned forwards refine a soft code and score the five frozen laws.
They do not call hard decode, and they do not wrap the rebuild-fit scorer.
μ and σ stay frozen. Mode bits and train-time input noise are not eligible.
"""

from imm.ce_sidecar import explained_step_scores, fit_sidecar
from imm.energy_head import energy_logits, fit_energy
from imm.geometry_world import apply_law, build_world, decode, rebuild
from imm.residual_energy_gates import ARM_SPEC, GATES, LAW_NAMES, gate_hash
from imm.unrolled_residual import fit_unrolled, frozen_residual_scores, unrolled_logits

__all__ = [
    "ARM_SPEC",
    "GATES",
    "LAW_NAMES",
    "apply_law",
    "build_world",
    "decode",
    "energy_logits",
    "explained_step_scores",
    "fit_energy",
    "fit_sidecar",
    "fit_unrolled",
    "frozen_residual_scores",
    "gate_hash",
    "rebuild",
    "unrolled_logits",
]
