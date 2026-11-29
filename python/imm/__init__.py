"""Attention over unlabeled motion, scored against rebuild-fit s.

The package holds the frozen lattice, the attention logits, and the
pre-registered gates. It does not add an update rule. Mode bits, a law-name
label, and an oracle law index are not eligible observations.
"""

from imm.attention_gates import ARM_SPEC, GATES, LAW_NAMES, gate_hash
from imm.attention_motion import attended_step_scores, explained_step_scores, law_orbit_frames
from imm.geometry_world import apply_law, build_world, decode, rebuild

__all__ = [
    "ARM_SPEC",
    "GATES",
    "LAW_NAMES",
    "apply_law",
    "attended_step_scores",
    "build_world",
    "decode",
    "explained_step_scores",
    "gate_hash",
    "law_orbit_frames",
    "rebuild",
]
