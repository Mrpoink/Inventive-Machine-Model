"""Small counting helpers. No scipy."""

from __future__ import annotations

import math

import numpy as np


def wilson_low(correct: int, n: int, z: float) -> float:
    if n <= 0:
        return float("nan")
    p = correct / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    margin = z * math.sqrt(p * (1.0 - p) / n + z2 / (4.0 * n * n)) / denom
    return float(center - margin)


def confusion(y: np.ndarray, pred: np.ndarray, n_classes: int) -> np.ndarray:
    table = np.zeros((n_classes, n_classes), dtype=np.int64)
    np.add.at(table, (y.astype(np.int64), pred.astype(np.int64)), 1)
    return table


def entropy_bits_rows(probs: np.ndarray) -> np.ndarray:
    clipped = np.clip(probs, 1e-12, 1.0)
    return -(clipped * np.log(clipped)).sum(axis=1)


def mutual_info_bits(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x).reshape(-1, 1)
    y = np.asarray(y).reshape(-1, 1)

    def entropy(cols: np.ndarray) -> float:
        _, counts = np.unique(cols, axis=0, return_counts=True)
        p = counts / counts.sum()
        return float(-(p * np.log2(p)).sum())

    return entropy(x) + entropy(y) - entropy(np.concatenate([x, y], axis=1))


def prob_margin(probs: np.ndarray) -> np.ndarray:
    ordered = np.sort(probs, axis=1)
    return ordered[:, -1] - ordered[:, -2]
