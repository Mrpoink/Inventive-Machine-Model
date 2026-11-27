"""Hebbian outer product and Delta / LMS overwrite.

Technique
    Hebbian bind accumulates ``W += η k vᵀ`` (batch) or ``S += v kᵀ`` (online).
    It does not remove the previous value on that key.

    The Delta rule / NLMS writes the residual. One online step with a unit
    key is the DeltaNet form

        S ← S (I − β k kᵀ) + β v kᵀ

    ``β = 1`` replaces the value along ``k``. ``β = 2`` with ``v = 0`` is a
    Householder reflection along ``k`` (sign flip). Multi-pass
    ``delta_rule_bind`` is the batch NLMS used for observe-bind naming.

    Refactored from ``hebbian_bind``, ``delta_rule_bind``, ``seq_delta_step``,
    and ``hebbian_step`` in ``python/experiment_sequence_delta_dynamics.py``
    (branch ``cursor/mechanism-claim-fixes-7dd3``).

Status
    Observe-bind still scores when the write is shown the target, and scores
    near zero without that write (held without bind = 0). That is an honest
    crutch, not open naming. Unit-key Householder at ``β = 1`` is a stable
    one-write identity (SPECTRAL-HOUSEHOLDER-STABLE SURVIVES). Staying inside
    a ``β ≤ 2`` operator-norm bound is not sufficient for multi-step address
    rollout (SPECTRAL-BOUND-SUFFICIENT is FALSIFIED).
"""

from __future__ import annotations

import numpy as np

ETA_DELTA = 1.0
DELTA_BIND_PASSES = 16


def unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v)) + 1e-12
    return (np.asarray(v, dtype=np.float64) / n).astype(np.float64)


def hebbian_bind(keys: np.ndarray, values: np.ndarray, eta: float = 1.0) -> np.ndarray:
    """Batch outer product. ``keys (N, d)``, ``values (N, v)`` → ``W (d, v)``."""
    return (eta * (np.asarray(keys, dtype=np.float64).T @ np.asarray(values, dtype=np.float64))).astype(np.float32)


def hebbian_query(w: np.ndarray, key: np.ndarray) -> np.ndarray:
    return (np.asarray(w, dtype=np.float64).T @ np.asarray(key, dtype=np.float64)).astype(np.float32)


def hebbian_step(s: np.ndarray, k: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Online accumulate ``S ← S + v kᵀ`` with a unit key. ``S`` is ``(d_val, d_key)``."""
    k = unit(k)
    return np.asarray(s, dtype=np.float64) + np.outer(np.asarray(v, dtype=np.float64), k)


def seq_delta_step(s: np.ndarray, k: np.ndarray, v: np.ndarray, beta: float) -> np.ndarray:
    """DeltaNet step. Retrieve with ``S @ q``."""
    k = unit(k)
    eye = np.eye(k.shape[0], dtype=np.float64)
    base = np.asarray(s, dtype=np.float64)
    return base @ (eye - beta * np.outer(k, k)) + beta * np.outer(np.asarray(v, dtype=np.float64), k)


def delta_rule_bind(
    keys: np.ndarray,
    values: np.ndarray,
    eta: float = ETA_DELTA,
    n_passes: int = DELTA_BIND_PASSES,
    w0: np.ndarray | None = None,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Multi-pass NLMS. ``W`` is ``(d_key, d_val)``; read with ``W.T @ k``."""
    keys = np.asarray(keys, dtype=np.float64)
    values = np.asarray(values, dtype=np.float64)
    d = int(keys.shape[1])
    vdim = int(values.shape[1])
    w = np.zeros((d, vdim), dtype=np.float64) if w0 is None else np.asarray(w0, dtype=np.float64).copy()
    order = np.arange(keys.shape[0])
    for _ in range(n_passes):
        if rng is not None:
            rng.shuffle(order)
        for i in order:
            k = keys[i]
            target = values[i]
            k_hat = k / (float(k @ k) + 1e-12)
            err = target - (w.T @ k)
            w += eta * np.outer(k_hat, err)
    return w.astype(np.float32)


def householder_matrix(k: np.ndarray, beta: float) -> np.ndarray:
    """``I − β k kᵀ`` after unit-normalizing ``k``. Op-norm is ``max(1, |1 − β|)``."""
    k = unit(k)
    return np.eye(k.shape[0], dtype=np.float64) - beta * np.outer(k, k)
