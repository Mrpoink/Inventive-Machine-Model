"""
Unsupervised Idea discovery — Step 1 of METHOD.md.

Given embeddings X [n, d], recover discrete Idea ids without labels.
Shared positions (slots) are out of scope here.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

Method = Literal["kmeans", "spherical_kmeans", "kmeans_seq_mean", "random", "oracle_mu"]


def _kmeans(
    x: np.ndarray,
    k: int,
    seed: int = 0,
    n_iter: int = 60,
    n_init: int = 4,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    x = x.astype(np.float64)
    n, d = x.shape
    k = min(k, n)
    best_inertia = np.inf
    best_cent = np.zeros((k, d), dtype=np.float64)
    best_lab = np.zeros(n, dtype=np.int64)
    for _init in range(n_init):
        cent = np.empty((k, d), dtype=np.float64)
        cent[0] = x[rng.integers(0, n)]
        closest = np.full(n, np.inf)
        for j in range(1, k):
            d2 = ((x - cent[j - 1]) ** 2).sum(axis=1)
            closest = np.minimum(closest, d2)
            probs = closest / (closest.sum() + 1e-12)
            cent[j] = x[rng.choice(n, p=probs)]
        labels = np.zeros(n, dtype=np.int64)
        for _ in range(n_iter):
            d2 = ((x[:, None, :] - cent[None, :, :]) ** 2).sum(axis=2)
            labels = d2.argmin(axis=1)
            new = cent.copy()
            for j in range(k):
                mask = labels == j
                if mask.any():
                    new[j] = x[mask].mean(axis=0)
                else:
                    new[j] = x[rng.integers(0, n)]
            if np.allclose(new, cent):
                cent = new
                break
            cent = new
        inertia = float(((x - cent[labels]) ** 2).sum())
        if inertia < best_inertia:
            best_inertia = inertia
            best_cent = cent
            best_lab = labels
    return best_cent.astype(np.float32), best_lab.astype(np.int64)


def _l2_normalize(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    n = np.linalg.norm(x, axis=1, keepdims=True) + eps
    return (x / n).astype(np.float32)


def hungarian_accuracy(pred: np.ndarray, true: np.ndarray, n_classes: int) -> float:
    """Best permutation accuracy (Idea id recovery)."""
    pred = pred.astype(np.int64)
    true = true.astype(np.int64)
    k = n_classes
    conf = np.zeros((k, k), dtype=np.int64)
    for p, t in zip(pred.tolist(), true.tolist()):
        if 0 <= p < k and 0 <= t < k:
            conf[t, p] += 1
    # Greedy assignment (fine for small k; exact Hungarian optional)
    # Use scipy-free exact via recursion only for tiny k — prefer cost matching:
    try:
        from scipy.optimize import linear_sum_assignment  # type: ignore

        ri, ci = linear_sum_assignment(-conf)
        return float(conf[ri, ci].sum()) / max(len(true), 1)
    except Exception:
        used_c = set()
        used_r = set()
        total = 0
        flat = [((i, j), conf[i, j]) for i in range(k) for j in range(k)]
        for (i, j), v in sorted(flat, key=lambda z: -z[1]):
            if i in used_r or j in used_c:
                continue
            used_r.add(i)
            used_c.add(j)
            total += int(v)
        return float(total) / max(len(true), 1)


def adjusted_rand_index(pred: np.ndarray, true: np.ndarray) -> float:
    """ARI in [~-1, 1]; 1 = perfect Idea recovery up to permutation."""
    pred = pred.astype(np.int64)
    true = true.astype(np.int64)
    n = len(true)
    if n < 2:
        return 0.0
    # Contingency
    pc = np.unique(pred)
    tc = np.unique(true)
    cont = np.zeros((len(tc), len(pc)), dtype=np.int64)
    t_index = {c: i for i, c in enumerate(tc.tolist())}
    p_index = {c: i for i, c in enumerate(pc.tolist())}
    for p, t in zip(pred.tolist(), true.tolist()):
        cont[t_index[t], p_index[p]] += 1
    sum_comb = lambda x: int((x * (x - 1) // 2).sum())
    nij = sum_comb(cont)
    ai = cont.sum(axis=1)
    bj = cont.sum(axis=0)
    a = sum_comb(ai)
    b = sum_comb(bj)
    n_c2 = n * (n - 1) // 2
    if n_c2 == 0:
        return 0.0
    expected = (a * b) / n_c2
    max_index = 0.5 * (a + b)
    denom = max_index - expected
    if abs(denom) < 1e-12:
        return 0.0
    return float((nij - expected) / denom)


@dataclass
class IdeaDiscoveryResult:
    method: str
    labels: np.ndarray
    centroids: np.ndarray | None
    hungarian_acc: float
    ari: float
    n_ideas: int


def discover_ideas(
    features: np.ndarray,
    n_ideas: int,
    true_ideas: np.ndarray,
    method: Method,
    seed: int = 0,
    *,
    seq_token_ids: np.ndarray | None = None,
    seq_features: np.ndarray | None = None,
    oracle_centroids: np.ndarray | None = None,
) -> IdeaDiscoveryResult:
    """
    Fit Idea ids for each row of `features` (typically one prototype or sample per token).

    For `kmeans_seq_mean`, pass `seq_token_ids` [n_seq, t] and `seq_features` [n_seq, t, d]
    aligned with vocabulary rows 0..V-1 in `features` (used only for vocab size / eval).
    """
    x = features.astype(np.float32)
    n = x.shape[0]
    true = true_ideas.astype(np.int64)
    assert true.shape[0] == n

    centroids: np.ndarray | None
    if method == "random":
        rng = np.random.default_rng(seed)
        labels = rng.integers(0, n_ideas, size=n)
        centroids = None
    elif method == "oracle_mu":
        assert oracle_centroids is not None
        d2 = ((x[:, None, :] - oracle_centroids[None, :, :]) ** 2).sum(axis=2)
        labels = d2.argmin(axis=1).astype(np.int64)
        centroids = oracle_centroids.astype(np.float32)
    elif method == "spherical_kmeans":
        xn = _l2_normalize(x)
        centroids, labels = _kmeans(xn, n_ideas, seed=seed)
        # map centroids back to original space means
        means = np.zeros_like(centroids)
        for j in range(n_ideas):
            m = labels == j
            if m.any():
                means[j] = x[m].mean(axis=0)
            else:
                means[j] = x[j % n]
        centroids = means.astype(np.float32)
    elif method == "kmeans":
        centroids, labels = _kmeans(x, n_ideas, seed=seed)
    elif method == "kmeans_seq_mean":
        assert seq_token_ids is not None and seq_features is not None
        v = n
        sums = np.zeros((v, x.shape[1]), dtype=np.float64)
        counts = np.zeros(v, dtype=np.float64)
        flat_ids = seq_token_ids.reshape(-1)
        flat_f = seq_features.reshape(-1, x.shape[1])
        for tid, feat in zip(flat_ids.tolist(), flat_f):
            if 0 <= tid < v:
                sums[tid] += feat
                counts[tid] += 1.0
        pooled = x.copy()
        for tid in range(v):
            if counts[tid] > 0:
                pooled[tid] = (sums[tid] / counts[tid]).astype(np.float32)
        centroids, labels = _kmeans(pooled, n_ideas, seed=seed)
    else:
        raise ValueError(f"unknown method {method}")

    acc = hungarian_accuracy(labels, true, n_ideas)
    ari = adjusted_rand_index(labels, true)
    return IdeaDiscoveryResult(
        method=method,
        labels=labels.astype(np.int64),
        centroids=centroids,
        hungarian_acc=float(acc),
        ari=float(ari),
        n_ideas=n_ideas,
    )
