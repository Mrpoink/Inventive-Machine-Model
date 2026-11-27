"""Closed-form in-context map fit.

Technique
    Walks in the controlled suites are linear, ``y ∝ W x``, then L2-normalized.
    From ``K`` support pairs, estimate ``W`` and apply it to the query.

    * ``ridge`` — least squares with ``λ I`` on ``XᵀX``.
    * ``procrustes`` — orthogonal map from the SVD of ``YᵀX``.

    A discrete law vote over address demos lives in ``law_bank.vote_discrete_law``.
    This file is the continuous map chooser.

    Refactored from ``fit_linear_map`` / ``predict_closedform`` in
    ``python/experiment_controlled_emb_loop14_icl_closedform.py`` and
    ``apply_map`` in ``python/experiment_controlled_emb_loop13_icl_tokenizer.py``.

Status
    Ridge and normalized RLS are the half_icl methods that match each other
    (FUSED-PEERS-RIDGE SURVIVES). They are textbook regressions. Labelling
    the winner as IMM is VOID (HALF-ICL-IMM-BEAT). A fair linear-attention
    peer does not score zero (TF-SCORES-ZERO is FALSIFIED). Noise demos and
    wrong-walk demos send these arms to chance. The learned context chooser
    ``e2e_middle_Lk`` is a window classifier, not query-only open-``k``;
    mode bits are banned. It is not re-fit here.
"""

from __future__ import annotations

import numpy as np

RIDGE = 1e-2


def apply_map(x: np.ndarray, w: np.ndarray, k_tail: int = 0) -> np.ndarray:
    """Apply ``W`` on all but an optional untouched tail, then L2-normalize rows."""
    x = np.asarray(x, dtype=np.float32)
    if k_tail > 0:
        core, tail = x[..., :-k_tail], x[..., -k_tail:]
        moved = core @ w.T
        moved = moved / (np.linalg.norm(moved, axis=-1, keepdims=True) + 1e-8)
        return np.concatenate([moved, tail], axis=-1).astype(np.float32)
    y = x @ np.asarray(w, dtype=np.float32).T
    y = y / (np.linalg.norm(y, axis=-1, keepdims=True) + 1e-8)
    return y.astype(np.float32)


def fit_linear_map(
    x_sup: np.ndarray,
    y_sup: np.ndarray,
    ridge: float = RIDGE,
    method: str = "ridge",
) -> np.ndarray:
    """Estimate ``W`` with ``y ≈ normalize(W x)``. Returns ``(d_out, d_in)``."""
    x = np.asarray(x_sup, dtype=np.float64)
    y = np.asarray(y_sup, dtype=np.float64)
    if x.ndim == 1:
        x = x[None, :]
        y = y[None, :]
    if method == "procrustes":
        u, _, vt = np.linalg.svd(y.T @ x, full_matrices=False)
        return (u @ vt).astype(np.float32)
    if method == "ridge":
        d = x.shape[1]
        xtx = x.T @ x + ridge * np.eye(d)
        xty = x.T @ y
        try:
            coeff = np.linalg.solve(xtx, xty)
        except np.linalg.LinAlgError:
            coeff = np.linalg.pinv(xtx) @ xty
        return coeff.T.astype(np.float32)
    raise ValueError(method)


def predict_closedform(
    x_q: np.ndarray,
    x_sup: np.ndarray,
    y_sup: np.ndarray,
    ridge: float = RIDGE,
    method: str = "ridge",
) -> np.ndarray:
    """Query ``(B, d)`` or ``(d,)``. Support is shared ``(K, d)`` or per row ``(B, K, d)``."""
    x_q = np.asarray(x_q, dtype=np.float32)
    single = x_q.ndim == 1
    if single:
        x_q = x_q[None, :]
    if np.asarray(x_sup).ndim == 2:
        w = fit_linear_map(x_sup, y_sup, ridge=ridge, method=method)
        out = apply_map(x_q, w)
    else:
        rows = []
        for b in range(x_q.shape[0]):
            w = fit_linear_map(x_sup[b], y_sup[b], ridge=ridge, method=method)
            rows.append(apply_map(x_q[b : b + 1], w)[0])
        out = np.stack(rows, axis=0)
    return out[0] if single else out
