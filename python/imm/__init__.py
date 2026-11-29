"""CE sidecar on an unlabeled step, scored against rebuild-fit s.

The package holds the frozen lattice, the sidecar and the memory attention,
and the pre-registered gates. It does not update μ or σ. Mode bits, a law-name
label, and an oracle law index are not eligible observations at test.
"""

from imm.ce_gates import ARM_SPEC, GATES, LAW_NAMES, gate_hash
from imm.ce_sidecar import explained_step_scores, law_orbit_frames, memory_class_scores
from imm.geometry_world import apply_law, build_world, decode, rebuild

__all__ = [
    "ARM_SPEC",
    "GATES",
    "LAW_NAMES",
    "apply_law",
    "build_world",
    "decode",
    "explained_step_scores",
    "gate_hash",
    "law_orbit_frames",
    "memory_class_scores",
    "rebuild",
]
