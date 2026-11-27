"""Hard law rebuild emit.

Technique
    Read the address of the current idea, step ``(c, s)`` with a named law,
    and emit the next idea by composing that address again:
    ``y = μ_{c'} + σ_{s'}``. The emitted vector is on the lattice because
    it is rebuilt, not decoded from a free direction.

    Same step as ``gold_step`` / ``OrthoNormLattice.rebuild`` callers that
    use ``apply_law`` then recompose, here on the additive factor lattice.

Status
    Load-bearing for constrained emit. Soft snap and continuous rebuild
    failed their emit gates; selling this as free or open emit is a stick.
    Replacing it with contractive energy-score emit is FALSIFIED
    (CES-REPLACES-HARD-LAW, held cabinets t4 = 0).
"""

from __future__ import annotations

import numpy as np

from imm.lattice import FactorLattice
from imm.law_bank import apply_law_batch


def rebuild_emit(
    lattice: FactorLattice,
    c: np.ndarray,
    s: np.ndarray,
    law_name: str,
    parent: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(y, address, c_next, s_next)`` for one hard rebuild step."""
    c_next, s_next = apply_law_batch(c, s, law_name, parent, lattice.n_slots)
    y = lattice.compose_cs(c_next, s_next)
    addr = lattice.address(c_next, s_next)
    return y, addr, c_next, s_next
