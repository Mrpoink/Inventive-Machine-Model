"""Sidecars on a clean unlabeled step, scored against rebuild-fit s.

The package holds the frozen lattice, the CE sidecar, and the clean-step
hardness losses. It does not update μ or σ. Mode bits, train-time input
noise, a law-name label, and an oracle law index are not eligible at test.
"""

from imm.ce_sidecar import explained_step_scores, fit_sidecar, law_orbit_frames
from imm.geometry_world import apply_law, build_world, decode, rebuild
from imm.hard_clean import fit_clean, teacher_tie_mask
from imm.hard_clean_gates import ARM_SPEC, GATES, LAW_NAMES, gate_hash

__all__ = [
    "ARM_SPEC",
    "GATES",
    "LAW_NAMES",
    "apply_law",
    "build_world",
    "decode",
    "explained_step_scores",
    "fit_clean",
    "fit_sidecar",
    "gate_hash",
    "law_orbit_frames",
    "rebuild",
    "teacher_tie_mask",
]
