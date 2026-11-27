"""Normalized RLS fast-weight layer. One rule updates both ``S`` and ``P``.

Technique
    Unit-normalize the key, then

        g = P k / (kᵀ P k)          # gᵀ k = 1
        S ← S + β (v − S k) gᵀ
        P ← P − (P k)(P k)ᵀ / (1 + kᵀ P k)

    ``β = 1`` overwrites along ``k`` when ``g = k`` (P a multiple of ``I``).
    Freezing ``P`` is the ablation: the value write still runs, and ``P`` is
    returned unchanged. There is no branch on ``β``.

    ``P`` is initialized at ``I / λ`` with ``λ = 1e-2``, the ridge used by
    the walk-bridge RLS scripts.

    Refactored from ``nrls_step`` / ``init_state`` / ``nrls_predict`` in
    ``python/mechanism_claim_fixes/fused_nrls.py``
    (branch ``cursor/mechanism-claim-fixes-7dd3``).

Status
    FUSED-PEERS-RIDGE, FUSED-CODING, and FUSED-P-SERVES-CODING SURVIVE.
    The credit is normalized RLS, not a separate IMM mechanism. Writes are
    not contractive: published op-norms go above 1. Poisoning ``P`` changes
    the coding read, which the earlier branched fused step did not.
"""

from __future__ import annotations

import numpy as np

RIDGE_LAMBDA = 1e-2


def init_state(d_val: int, d_key: int) -> tuple[np.ndarray, np.ndarray]:
    """``S`` is ``(d_val, d_key)``, ``P`` is ``(d_key, d_key)``."""
    s = np.zeros((d_val, d_key), dtype=np.float64)
    p = np.eye(d_key, dtype=np.float64) / RIDGE_LAMBDA
    return s, p


def nrls_step(
    s: np.ndarray,
    p: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    beta: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Branch-free normalized RLS write. Returns the updated ``(S, P)``."""
    k = np.asarray(k, dtype=np.float64)
    k = k / (np.linalg.norm(k) + 1e-12)
    pk = p @ k
    kpk = float(k @ pk)
    s = np.asarray(s, dtype=np.float64) + beta * np.outer(np.asarray(v, dtype=np.float64) - s @ k, pk / kpk)
    p = np.asarray(p, dtype=np.float64) - np.outer(pk, pk) / (1.0 + kpk)
    return s, p


def p_frozen_step(
    s: np.ndarray,
    p: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    beta: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Same value write as ``nrls_step``, with ``P`` left where it was."""
    s_new, _p_new = nrls_step(s, p, k, v, beta)
    return s_new, p


def nrls_predict(
    sx: np.ndarray,
    sy: np.ndarray,
    qx: np.ndarray,
    beta: float = 1.0,
) -> np.ndarray:
    """One forward pass of demo writes, then ``S @ q``, then row-normalize.

    Shapes: support ``(B, K, d)``, query ``(B, d)``. This is the half_icl
    use of the same rule. It does not snap the prediction onto a lattice.
    """
    sx = np.asarray(sx, dtype=np.float64)
    sy = np.asarray(sy, dtype=np.float64)
    qx = np.asarray(qx, dtype=np.float64)
    b, k, d = sx.shape
    out = np.zeros((b, d), dtype=np.float64)
    for i in range(b):
        s, p = init_state(d, d)
        for j in range(k):
            s, p = nrls_step(s, p, sx[i, j], sy[i, j], beta)
        out[i] = s @ qx[i]
    out = out / (np.linalg.norm(out, axis=-1, keepdims=True) + 1e-8)
    return out.astype(np.float32)
