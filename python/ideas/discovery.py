"""
Unsupervised Idea discovery — Step 1 of METHOD.md.

Given embeddings X [n, d], recover discrete Idea ids without labels.
Shared positions are not the evaluation target here, but `alt_minimize`
may estimate them as a nuisance to un-blur Ideas.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

Method = Literal[
    "kmeans",
    "spherical_kmeans",
    "kmeans_seq_mean",
    "alt_minimize",
    "alt_slot_first",
    "kmeans_k_double",
    "random",
    "oracle_mu",
]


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
    k = min(max(k, 1), n)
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
            total = float(closest.sum())
            if total <= 1e-12 or not np.isfinite(total):
                cent[j] = x[rng.integers(0, n)]
            else:
                probs = closest / total
                # numerical cleanup for near-duplicate rows
                probs = np.clip(probs, 0.0, None)
                probs = probs / probs.sum()
                cent[j] = x[rng.choice(n, p=probs)]
        labels = np.zeros(n, dtype=np.int64)
        # Chunked assignment to avoid n×k×d memory blowup on real vocabs.
        chunk = max(1, min(n, 4096))
        for _ in range(n_iter):
            for i0 in range(0, n, chunk):
                i1 = min(n, i0 + chunk)
                d2 = ((x[i0:i1, None, :] - cent[None, :, :]) ** 2).sum(axis=2)
                labels[i0:i1] = d2.argmin(axis=1)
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
    try:
        from scipy.optimize import linear_sum_assignment  # type: ignore

        ri, ci = linear_sum_assignment(-conf)
        return float(conf[ri, ci].sum()) / max(len(true), 1)
    except Exception:
        used_c: set[int] = set()
        used_r: set[int] = set()
        total = 0
        flat = [((i, j), int(conf[i, j])) for i in range(k) for j in range(k)]
        for (i, j), v in sorted(flat, key=lambda z: -z[1]):
            if i in used_r or j in used_c:
                continue
            used_r.add(i)
            used_c.add(j)
            total += v
        return float(total) / max(len(true), 1)


def adjusted_rand_index(pred: np.ndarray, true: np.ndarray) -> float:
    pred = pred.astype(np.int64)
    true = true.astype(np.int64)
    n = len(true)
    if n < 2:
        return 0.0
    pc = np.unique(pred)
    tc = np.unique(true)
    cont = np.zeros((len(tc), len(pc)), dtype=np.int64)
    t_index = {c: i for i, c in enumerate(tc.tolist())}
    p_index = {c: i for i, c in enumerate(pc.tolist())}
    for p, t in zip(pred.tolist(), true.tolist()):
        cont[t_index[t], p_index[p]] += 1

    def sum_comb(x: np.ndarray) -> int:
        return int((x * (x - 1) // 2).sum())

    nij = sum_comb(cont)
    a = sum_comb(cont.sum(axis=1))
    b = sum_comb(cont.sum(axis=0))
    n_c2 = n * (n - 1) // 2
    if n_c2 == 0:
        return 0.0
    expected = (a * b) / n_c2
    max_index = 0.5 * (a + b)
    denom = max_index - expected
    if abs(denom) < 1e-12:
        return 0.0
    return float((nij - expected) / denom)


def _alt_minimize(
    x: np.ndarray,
    n_ideas: int,
    n_slots: int,
    seed: int,
    n_rounds: int = 8,
    slot_first: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Alternate Idea / shared-slot fits.

    idea-first (default): cluster cabinets, then drawers on residuals.
    slot_first: cluster drawers on raw x first (when ||σ|| dominates),
    subtract, then cabinets — needed for slot_dominates worlds.
    """
    if slot_first:
        sigma, slot_lab = _kmeans(x, n_slots, seed=seed)
        debiased = x - sigma[slot_lab]
        mu, labels = _kmeans(debiased, n_ideas, seed=seed + 5)
    else:
        mu, labels = _kmeans(x, n_ideas, seed=seed)
        sigma = np.zeros((n_slots, x.shape[1]), dtype=np.float32)
        slot_lab = np.zeros(x.shape[0], dtype=np.int64)

    for r in range(n_rounds):
        resid = x - mu[labels]
        if float((resid ** 2).sum()) < 1e-8 * x.shape[0]:
            break
        sigma, slot_lab = _kmeans(resid, n_slots, seed=seed + 17 + r)
        debiased = x - sigma[slot_lab]
        mu, labels = _kmeans(debiased, n_ideas, seed=seed + 31 + r)
        for j in range(n_ideas):
            m = labels == j
            if m.any():
                mu[j] = x[m].mean(axis=0)
    return mu.astype(np.float32), labels.astype(np.int64)


@dataclass
class IdeaDiscoveryResult:
    method: str
    labels: np.ndarray
    centroids: np.ndarray | None
    hungarian_acc: float
    ari: float
    n_ideas: int
    n_ideas_fit: int


def discover_ideas(
    features: np.ndarray,
    n_ideas: int,
    true_ideas: np.ndarray,
    method: Method,
    seed: int = 0,
    *,
    n_slots: int = 5,
    seq_token_ids: np.ndarray | None = None,
    seq_features: np.ndarray | None = None,
    oracle_centroids: np.ndarray | None = None,
) -> IdeaDiscoveryResult:
    """
    Fit Idea ids for each row of `features` (typically one prototype per token).

    Hungarian / ARI always scored against the true `n_ideas` labels.
    `kmeans_k_double` deliberately fits 2× Ideas (wrong-k stress).
    """
    x = features.astype(np.float32)
    n = x.shape[0]
    true = true_ideas.astype(np.int64)
    assert true.shape[0] == n

    n_fit = n_ideas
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
        means = np.zeros((n_ideas, x.shape[1]), dtype=np.float32)
        for j in range(n_ideas):
            m = labels == j
            means[j] = x[m].mean(axis=0) if m.any() else x[j % n]
        centroids = means
    elif method == "kmeans":
        centroids, labels = _kmeans(x, n_ideas, seed=seed)
    elif method == "kmeans_k_double":
        n_fit = min(2 * n_ideas, n)
        raw_cent, raw_lab = _kmeans(x, n_fit, seed=seed)
        # map over-segmentation down by merging to n_ideas via meta-kmeans on centroids
        meta, meta_lab = _kmeans(raw_cent, n_ideas, seed=seed + 3)
        labels = meta_lab[raw_lab]
        centroids = meta
        n_fit = n_ideas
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
    elif method == "alt_minimize":
        centroids, labels = _alt_minimize(
            x, n_ideas, n_slots, seed=seed, slot_first=False
        )
    elif method == "alt_slot_first":
        centroids, labels = _alt_minimize(
            x, n_ideas, n_slots, seed=seed, slot_first=True
        )
    else:
        raise ValueError(f"unknown method {method}")

    # If fit used more labels than n_ideas, collapse via hungarian-friendly remap length
    n_pred = int(labels.max()) + 1 if len(labels) else 0
    score_k = max(n_ideas, n_pred)
    # Pad true into same id space for hungarian when over-clustered before merge
    acc = hungarian_accuracy(labels, true, n_ideas)
    ari = adjusted_rand_index(labels, true)
    return IdeaDiscoveryResult(
        method=method,
        labels=labels.astype(np.int64),
        centroids=centroids,
        hungarian_acc=float(acc),
        ari=float(ari),
        n_ideas=n_ideas,
        n_ideas_fit=n_fit,
    )
