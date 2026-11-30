"""Sidecars on an unlabeled step, scored against rebuild-fit s.

The package holds the frozen lattice, the CE sidecar, the step losses, and
the focal-plus-distill gates. It does not update μ or σ. Mode bits, a
law-name label, and an oracle law index are not eligible observations at test.
"""

from imm.ce_sidecar import explained_step_scores, law_orbit_frames
from imm.focal_distill import fit_hardened, focal_distill_grad, slot_chord
from imm.focal_distill_gates import ARM_SPEC, GATES, LAW_NAMES, gate_hash
from imm.geometry_world import apply_law, build_world, decode, rebuild

__all__ = [
    "ARM_SPEC",
    "GATES",
    "LAW_NAMES",
    "apply_law",
    "build_world",
    "decode",
    "explained_step_scores",
    "fit_hardened",
    "focal_distill_grad",
    "gate_hash",
    "law_orbit_frames",
    "rebuild",
    "slot_chord",
]
