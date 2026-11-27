"""Optional energy-score readout. Off unless a caller turns the flag on.

Technique
    Energy Score with ``β = 1`` (not squared error):

        ES = E||X − y|| − 0.5 E||X − X'||

    ``samples`` has shape ``(B, M, D)`` and ``y`` has shape ``(B, D)``.
    The training recipe that used this loss also fed a law-id embedding and
    did not snap between free rollout steps. That head is not copied: a
    randomly initialized net is not the published candidate, and this
    package does not train one.

    Formula refactored from ``energy_score_beta1`` in
    ``python/experiment_contractive_es_emit.py``.

Status
    CES-RECIPE-ATTRIBUTION and CES-REPLACES-HARD-LAW are FALSIFIED. A law-id
    point MLP beat the candidate by about 0.20, and every arm scored 0 on
    held cabinets. Known-law CES still conditions on a discrete law id, so
    "optional" is not free emit. Default emit in this package stays on hard
    rebuild. ``emit_mode(True)`` only names the score path; it does not
    invent a next address.
"""

from __future__ import annotations

import numpy as np

DEFAULT_USE_CES = False


def emit_mode(use_ces: bool | None = None) -> str:
    """``hard_rebuild`` unless the caller opts into the energy-score path."""
    enabled = DEFAULT_USE_CES if use_ces is None else bool(use_ces)
    if enabled:
        return "ces"
    return "hard_rebuild"


def energy_score_beta1(samples: np.ndarray, y: np.ndarray) -> float:
    """Mean energy score. ``samples`` is ``(B, M, D)`` with ``M >= 2``."""
    samples = np.asarray(samples, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if samples.ndim != 3:
        raise ValueError("samples must have shape (B, M, D)")
    if y.ndim == 1:
        y = y[None, :]
    if samples.shape[0] != y.shape[0] or samples.shape[-1] != y.shape[-1]:
        raise ValueError("samples and y batch/dimension mismatch")
    m = int(samples.shape[1])
    if m < 2:
        raise ValueError("energy score needs at least two samples")
    term1 = np.linalg.norm(samples - y[:, None, :], axis=-1).mean(axis=1)
    diff = samples[:, :, None, :] - samples[:, None, :, :]
    pairwise = np.linalg.norm(diff, axis=-1)
    mask = ~np.eye(m, dtype=bool)
    term2 = pairwise[:, mask].reshape(samples.shape[0], m, m - 1).mean(axis=(1, 2))
    return float((term1 - 0.5 * term2).mean())
