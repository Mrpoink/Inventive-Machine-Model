"""Sidecars on an unlabeled step, scored against rebuild-fit s.

The package holds the frozen lattice, the CE sidecar, the harder step losses,
and their pre-registered gates. It does not update μ or σ. Mode bits, a
law-name label, and an oracle law index are not eligible observations at test.
"""

from imm.ce_gates import ARM_SPEC, GATES, LAW_NAMES, gate_hash
from imm.ce_sidecar import explained_step_scores, law_orbit_frames, memory_class_scores
from imm.geometry_world import apply_law, build_world, decode, rebuild
from imm.step_loss_gates import GATES as STEP_LOSS_GATES
from imm.step_loss_gates import gate_hash as step_loss_gate_hash
from imm.step_losses import residual_scores

__all__ = [
    "ARM_SPEC",
    "GATES",
    "LAW_NAMES",
    "STEP_LOSS_GATES",
    "apply_law",
    "build_world",
    "decode",
    "explained_step_scores",
    "gate_hash",
    "law_orbit_frames",
    "memory_class_scores",
    "rebuild",
    "residual_scores",
    "step_loss_gate_hash",
]
