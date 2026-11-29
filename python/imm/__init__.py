"""Geometry-cue measurements on the frozen concat lattice.

The package holds the world, the query-side scores, and the pre-registered
gates for the geometry-cue campaign. It does not add an update rule.

Query-only recovery of the law index from one lattice point is a prior FAIL.
Nothing here puts a mode bit, a law name, or an oracle law index on the query.
"""

from imm.geometry_cue import (
    explained_step_scores,
    law_orbit_frames,
    prototype_scores,
    public_frames,
    sequence_features,
)
from imm.geometry_gates import ARM_SPEC, GATES, LAW_NAMES, gate_hash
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
    "prototype_scores",
    "public_frames",
    "rebuild",
    "sequence_features",
]
