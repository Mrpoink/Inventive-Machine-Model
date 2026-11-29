"""Continuous motion-degree measurements on the frozen concat lattice.

Eligible arms read an unlabeled step. They do not read a mode bit, a law-name
label, or an oracle law index. The package does not add an update rule.
"""

from imm.motion_gates import ARM_SPEC, GATES, LAW_NAMES, gate_hash
from imm.motion_world import apply_law, build_world, decode, rebuild

__all__ = [
    "ARM_SPEC",
    "GATES",
    "LAW_NAMES",
    "apply_law",
    "build_world",
    "decode",
    "gate_hash",
    "rebuild",
]
