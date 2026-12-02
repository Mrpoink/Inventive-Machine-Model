"""Ridge / geometry helpers for Stage 2b Unfactored probes."""

from __future__ import annotations

import numpy as np

from imm_nonmultiset_world.world import HELD_START

__all__ = ["mention_geometry", "noun_labels_held", "ridge_accuracy", "unit_rows"]


def unit_rows(matrix: np.ndarray) -> np.ndarray:
    matrix = np.asarray(matrix, dtype=np.float64)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.maximum(norms, 1e-8)


def noun_labels_held(nouns: np.ndarray) -> np.ndarray:
    nouns = np.asarray(nouns, dtype=np.int64)
    return nouns - int(HELD_START)


def ridge_accuracy(
    features: np.ndarray,
    labels: np.ndarray,
    fit_mask: np.ndarray,
    eval_mask: np.ndarray,
    n_class: int,
    lam: float,
) -> float:
    labels = np.asarray(labels, dtype=np.int64)
    x_fit = np.asarray(features[fit_mask], dtype=np.float64)
    y_fit = labels[fit_mask]
    x_eval = np.asarray(features[eval_mask], dtype=np.float64)
    y_eval = labels[eval_mask]
    if x_fit.shape[0] == 0 or x_eval.shape[0] == 0:
        return float("nan")

    def design(x: np.ndarray) -> np.ndarray:
        return np.concatenate([x, np.ones((x.shape[0], 1), dtype=np.float64)], axis=1)

    eye = np.eye(n_class, dtype=np.float64)
    target = eye[y_fit]
    matrix = design(x_fit)
    gram = matrix.T @ matrix
    penalty = np.eye(gram.shape[0], dtype=np.float64)
    penalty[-1, -1] = 0.0
    beta = np.linalg.solve(gram + float(lam) * penalty, matrix.T @ target)
    pred = np.argmax(design(x_eval) @ beta, axis=1)
    return float(np.mean(pred == y_eval))


def mention_geometry(mu: np.ndarray, nouns: np.ndarray) -> dict[str, float]:
    mu_u = unit_rows(mu)
    gram = mu_u @ mu_u.T
    same = nouns[:, None] == nouns[None, :]
    eye = np.eye(len(nouns), dtype=bool)
    intra = gram[same & ~eye]
    inter = gram[~same]
    return {
        "intra": float(intra.mean()) if intra.size else float("nan"),
        "inter": float(inter.mean()) if inter.size else float("nan"),
    }
