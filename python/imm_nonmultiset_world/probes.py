"""Anisotropy and geometry probe helpers for Stage 2-World.

These functions are model-agnostic. Stage 2 training runs call them with
encoder outputs. This package only checks the PR #68 oracle and the APIs.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Iterable

import numpy as np

from imm_nonmultiset_world.world import LAWS, N_SLOTS, apply_law, role_codes

SCORE_COEF = 5.3
ORACLE_MIN = 0.99


def continuous_slot(plane: np.ndarray) -> float:
    coords = np.asarray(plane, dtype=np.float64).reshape(-1)
    angle = float(np.arctan2(coords[1], coords[0]))
    return (angle * N_SLOTS / (2.0 * np.pi)) % float(N_SLOTS)


def law_softmax(emission: np.ndarray, current: int, true_next: int, coef: float) -> float:
    """PR #68 calibrated law softmax mass on the true next role."""
    slot = continuous_slot(emission)
    scores = np.empty(len(LAWS), dtype=np.float64)
    nexts = []
    for index, law in enumerate(LAWS):
        nxt = apply_law(law, int(current))
        delta = (slot - float(nxt) + (N_SLOTS / 2)) % N_SLOTS - (N_SLOTS / 2)
        scores[index] = -float(coef) * delta * delta
        nexts.append(nxt)
    scores = scores - np.max(scores)
    weights = np.exp(scores)
    weights = weights / np.sum(weights)
    return float(sum(weights[i] for i in range(len(LAWS)) if nexts[i] == int(true_next)))


def oracle_masses(coef: float = SCORE_COEF) -> dict[str, float]:
    codes = role_codes()[:, :2]
    masses = []
    for slot in range(N_SLOTS):
        for law in LAWS:
            nxt = apply_law(law, slot)
            masses.append(law_softmax(codes[nxt], slot, nxt, coef))
    values = np.asarray(masses, dtype=np.float64)
    return {
        "min": float(values.min()),
        "mean": float(values.mean()),
        "max": float(values.max()),
        "coef": float(coef),
        "pass": bool(float(values.min()) >= ORACLE_MIN),
    }


def singular_energy_ratios(mu: np.ndarray) -> dict[str, float]:
    """Top-1 and top-3 singular-value energy ratios (cone detector)."""
    matrix = np.asarray(mu, dtype=np.float64)
    if matrix.ndim == 1:
        matrix = matrix.reshape(1, -1)
    if matrix.shape[0] == 0:
        return {"top1": 0.0, "top3": 0.0, "n": 0}
    # Center then SVD on rows-as-observations.
    centered = matrix - matrix.mean(axis=0, keepdims=True)
    if centered.shape[0] == 1:
        return {"top1": 1.0, "top3": 1.0, "n": 1}
    _, singular, _ = np.linalg.svd(centered, full_matrices=False)
    energy = singular * singular
    total = float(np.sum(energy)) + 1e-12
    top1 = float(energy[0] / total)
    top3 = float(np.sum(energy[: min(3, energy.shape[0])]) / total)
    return {"top1": top1, "top3": top3, "n": int(matrix.shape[0])}


def regime_cone_report(
    mu_by_regime: dict[str, np.ndarray],
) -> dict[str, dict[str, float]]:
    return {name: singular_energy_ratios(mu) for name, mu in mu_by_regime.items()}


def bucket_by_subject_index(
    subject_indices: Iterable[int],
    values: Iterable[float],
) -> dict[str, dict[str, float]]:
    """Mean of a scalar (accuracy or μ-intra) bucketed by subject token index."""
    buckets: dict[int, list[float]] = defaultdict(list)
    for index, value in zip(subject_indices, values):
        buckets[int(index)].append(float(value))
    out: dict[str, dict[str, float]] = {}
    for index, items in sorted(buckets.items()):
        arr = np.asarray(items, dtype=np.float64)
        out[str(index)] = {
            "mean": float(arr.mean()) if arr.size else 0.0,
            "count": float(arr.size),
        }
    return out


def birth_autopsy_counters(
    rows: list[dict],
) -> dict[str, int]:
    """Decomposed Gate C birth autopsy counters.

    Each row is a dict with boolean flags produced by a Stage 2 birth detector:
    span_collapse, null_sink_capture, coherence_scatter, null_sink_escape.
    """
    keys = (
        "span_collapse",
        "null_sink_capture",
        "coherence_scatter",
        "null_sink_escape",
        "birth",
    )
    counts = {key: 0 for key in keys}
    counts["n"] = len(rows)
    for row in rows:
        for key in keys:
            if bool(row.get(key, False)):
                counts[key] += 1
    return counts


def synthetic_mu_grid(n_nouns: int, d_mu: int, seed: int) -> np.ndarray:
    """Unit vectors for plumbing the cone probe without a trained encoder."""
    rng = np.random.default_rng(seed)
    raw = rng.normal(size=(n_nouns, d_mu))
    norms = np.linalg.norm(raw, axis=1, keepdims=True) + 1e-12
    return raw / norms
