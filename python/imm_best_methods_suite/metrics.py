"""Shared counters. No fitting lives here."""

from __future__ import annotations

import math

import numpy as np

from imm_best_methods_suite.chooser import softmax


def wilson_low(correct: int, n: int, z: float = 1.959963984540054) -> float:
    if n <= 0:
        raise RuntimeError("wilson count is empty")
    p = correct / n
    denom = 1.0 + z * z / n
    centre = p + z * z / (2.0 * n)
    margin = z * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n))
    return (centre - margin) / denom


def mean_margin(logits: np.ndarray, pred: np.ndarray) -> float:
    probs = softmax(logits)
    chosen = probs[np.arange(len(pred)), pred]
    masked = probs.copy()
    masked[np.arange(len(pred)), pred] = -1.0
    other = masked.max(axis=1)
    return float((chosen - other).mean())


def frame_hit(pred: np.ndarray, target: np.ndarray, tol: float = 1e-8) -> np.ndarray:
    return np.linalg.norm(pred - target, axis=1) < tol


def accuracy(pred: np.ndarray, truth: np.ndarray) -> float:
    return float((pred == truth).mean())


def split_accuracy(pred: np.ndarray, truth: np.ndarray, tie: np.ndarray) -> dict[str, float | int | None]:
    ok = pred == truth
    nontie = ~tie
    tie_n = int(tie.sum())
    nontie_n = int(nontie.sum())
    return {
        "k_correct": int(ok.sum()),
        "k_n": int(len(ok)),
        "k_acc": float(ok.mean()) if len(ok) else None,
        "nontie_correct": int(ok[nontie].sum()) if nontie_n else 0,
        "nontie_n": nontie_n,
        "nontie_acc": float(ok[nontie].mean()) if nontie_n else None,
        "tie_correct": int(ok[tie].sum()) if tie_n else 0,
        "tie_n": tie_n,
        "tie_acc": float(ok[tie].mean()) if tie_n else None,
    }
