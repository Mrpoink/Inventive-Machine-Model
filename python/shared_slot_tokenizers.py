"""
Shared-slot tokenizers that bake cluster×slot geometry into the codebook.

Two variants:

1) ResidualVQTokenizer
   c = nearest cluster centroid μ_c
   s = nearest shared residual code σ_s to (x - μ_c)
   e = μ_c + σ_s

2) RadialSlotTokenizer  (user's preferred formalization)
   c = nearest μ_c
   s = quantile-bin of ||x - μ_c|| using GLOBAL distance thresholds
       (slot 0 = closest to centroid / most prototypical)
   σ_s = mean residual of all points assigned to slot s (shared across clusters)
   e = μ_c + σ_s

Both support:
- encoding held-out points into (c,s) without retraining class tables
- composing embeddings for arbitrary (c,s), including never-seen pairs
- spawning a new cluster centroid while reusing the same slot codebook
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def _kmeans(
    x: np.ndarray,
    k: int,
    seed: int = 0,
    n_iter: int = 50,
    n_init: int = 3,
) -> tuple[np.ndarray, np.ndarray]:
    """Simple spherical-ish k-means (L2). Returns (centroids [k,d], labels [n])."""
    rng = np.random.default_rng(seed)
    x = x.astype(np.float64)
    best_inertia = np.inf
    best_cent = None
    best_lab = None
    n = x.shape[0]
    k = min(k, n)
    for init in range(n_init):
        # k-means++ style init
        cent = np.empty((k, x.shape[1]), dtype=np.float64)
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
        inertia = ((x - cent[labels]) ** 2).sum()
        if inertia < best_inertia:
            best_inertia = inertia
            best_cent = cent
            best_lab = labels
    assert best_cent is not None and best_lab is not None
    return best_cent.astype(np.float32), best_lab.astype(np.int64)


def _l2_normalize(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / (n + eps)


@dataclass
class EncodeResult:
    cluster: np.ndarray  # [n]
    slot: np.ndarray  # [n]
    embedding: np.ndarray  # [n, d]
    residual: np.ndarray  # [n, d]
    distance: np.ndarray  # [n]


class ResidualVQTokenizer:
    """Cluster centroids + shared residual slot codebook."""

    def __init__(self, n_clusters: int, n_slots: int):
        self.n_clusters = n_clusters
        self.n_slots = n_slots
        self.mu: np.ndarray | None = None  # [C, d]
        self.sigma: np.ndarray | None = None  # [S, d]

    def fit(self, x: np.ndarray, seed: int = 0) -> "ResidualVQTokenizer":
        x = x.astype(np.float32)
        self.mu, labels = _kmeans(x, self.n_clusters, seed=seed)
        resid = x - self.mu[labels]
        self.sigma, _ = _kmeans(resid, self.n_slots, seed=seed + 1)
        return self

    def encode(self, x: np.ndarray) -> EncodeResult:
        assert self.mu is not None and self.sigma is not None
        x = x.astype(np.float32)
        d2 = ((x[:, None, :] - self.mu[None, :, :]) ** 2).sum(axis=2)
        c = d2.argmin(axis=1)
        resid = x - self.mu[c]
        dist = np.linalg.norm(resid, axis=1)
        r2 = ((resid[:, None, :] - self.sigma[None, :, :]) ** 2).sum(axis=2)
        s = r2.argmin(axis=1)
        emb = self.mu[c] + self.sigma[s]
        return EncodeResult(c, s, emb, resid, dist)

    def compose(self, clusters: np.ndarray, slots: np.ndarray) -> np.ndarray:
        assert self.mu is not None and self.sigma is not None
        return self.mu[clusters] + self.sigma[slots]

    def spawn_cluster(self, center: np.ndarray) -> int:
        """Add a new cluster centroid; reuse shared slots. Returns new cluster id."""
        assert self.mu is not None
        center = center.astype(np.float32).reshape(1, -1)
        self.mu = np.concatenate([self.mu, center], axis=0)
        self.n_clusters = int(self.mu.shape[0])
        return self.n_clusters - 1


class RadialSlotTokenizer:
    """
    Slots = global distance-from-centroid quantiles.
    Slot 0 = most prototypical (closest to μ_c); higher = farther / less typical.
    Shared σ_s = mean residual of points in that radial bin across all clusters.
    """

    def __init__(self, n_clusters: int, n_slots: int):
        self.n_clusters = n_clusters
        self.n_slots = n_slots
        self.mu: np.ndarray | None = None
        self.sigma: np.ndarray | None = None
        self.thresholds: np.ndarray | None = None  # [n_slots] upper edges

    def fit(self, x: np.ndarray, seed: int = 0) -> "RadialSlotTokenizer":
        x = x.astype(np.float32)
        self.mu, labels = _kmeans(x, self.n_clusters, seed=seed)
        resid = x - self.mu[labels]
        dist = np.linalg.norm(resid, axis=1)
        # Global quantile thresholds so slot meaning is shared across clusters
        qs = np.linspace(0, 1, self.n_slots + 1)[1:]  # exclude 0
        self.thresholds = np.quantile(dist, qs).astype(np.float32)
        # Ensure strictly increasing
        for i in range(1, len(self.thresholds)):
            if self.thresholds[i] <= self.thresholds[i - 1]:
                self.thresholds[i] = self.thresholds[i - 1] + 1e-6
        slots = np.digitize(dist, self.thresholds[:-1], right=False)
        slots = np.clip(slots, 0, self.n_slots - 1)
        self.sigma = np.zeros((self.n_slots, x.shape[1]), dtype=np.float32)
        for s in range(self.n_slots):
            mask = slots == s
            if mask.any():
                self.sigma[s] = resid[mask].mean(axis=0)
            else:
                # fallback: point along mean residual direction
                self.sigma[s] = resid.mean(axis=0) * ((s + 0.5) / self.n_slots)
        return self

    def _slot_from_dist(self, dist: np.ndarray) -> np.ndarray:
        assert self.thresholds is not None
        slots = np.digitize(dist, self.thresholds[:-1], right=False)
        return np.clip(slots, 0, self.n_slots - 1).astype(np.int64)

    def encode(self, x: np.ndarray) -> EncodeResult:
        assert self.mu is not None and self.sigma is not None
        x = x.astype(np.float32)
        d2 = ((x[:, None, :] - self.mu[None, :, :]) ** 2).sum(axis=2)
        c = d2.argmin(axis=1)
        resid = x - self.mu[c]
        dist = np.linalg.norm(resid, axis=1)
        s = self._slot_from_dist(dist)
        emb = self.mu[c] + self.sigma[s]
        return EncodeResult(c, s, emb, resid, dist)

    def compose(self, clusters: np.ndarray, slots: np.ndarray) -> np.ndarray:
        assert self.mu is not None and self.sigma is not None
        return self.mu[clusters] + self.sigma[slots]

    def spawn_cluster(self, center: np.ndarray) -> int:
        assert self.mu is not None
        center = center.astype(np.float32).reshape(1, -1)
        self.mu = np.concatenate([self.mu, center], axis=0)
        self.n_clusters = int(self.mu.shape[0])
        return self.n_clusters - 1


class FlatKMeansTokenizer:
    """Baseline: one flat codebook, no shared slot factorization."""

    def __init__(self, n_codes: int):
        self.n_codes = n_codes
        self.codebook: np.ndarray | None = None

    def fit(self, x: np.ndarray, seed: int = 0) -> "FlatKMeansTokenizer":
        self.codebook, _ = _kmeans(x.astype(np.float32), self.n_codes, seed=seed)
        return self

    def encode(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        assert self.codebook is not None
        x = x.astype(np.float32)
        d2 = ((x[:, None, :] - self.codebook[None, :, :]) ** 2).sum(axis=2)
        ids = d2.argmin(axis=1)
        return ids, self.codebook[ids]

    def compose_from_ids(self, ids: np.ndarray) -> np.ndarray:
        assert self.codebook is not None
        return self.codebook[ids]


@dataclass
class HybridEncodeResult:
    cluster: np.ndarray
    radial: np.ndarray
    direction: np.ndarray
    slot: np.ndarray  # flattened = radial * n_dir + direction
    embedding: np.ndarray
    residual: np.ndarray
    distance: np.ndarray


class HybridRadialResidualTokenizer:
    """
    Hybrid: radial typicality + shared residual direction.

    e = μ_c + σ_radial[r] + δ_dir[d]

    Slot index for discrete coding: flat = r * n_dir + d
    (keeps shared formal positions; radial ranks typicality, δ separates directions).
    """

    def __init__(self, n_clusters: int, n_radial: int = 5, n_dir: int = 5):
        self.n_clusters = n_clusters
        self.n_radial = n_radial
        self.n_dir = n_dir
        self.n_slots = n_radial * n_dir
        self.mu: np.ndarray | None = None
        self.sigma_radial: np.ndarray | None = None
        self.delta: np.ndarray | None = None
        self.thresholds: np.ndarray | None = None

    def fit(self, x: np.ndarray, seed: int = 0) -> "HybridRadialResidualTokenizer":
        x = x.astype(np.float32)
        self.mu, labels = _kmeans(x, self.n_clusters, seed=seed)
        resid = x - self.mu[labels]
        dist = np.linalg.norm(resid, axis=1)
        qs = np.linspace(0, 1, self.n_radial + 1)[1:]
        self.thresholds = np.quantile(dist, qs).astype(np.float32)
        for i in range(1, len(self.thresholds)):
            if self.thresholds[i] <= self.thresholds[i - 1]:
                self.thresholds[i] = self.thresholds[i - 1] + 1e-6
        radial = np.digitize(dist, self.thresholds[:-1], right=False)
        radial = np.clip(radial, 0, self.n_radial - 1)
        self.sigma_radial = np.zeros((self.n_radial, x.shape[1]), dtype=np.float32)
        for r in range(self.n_radial):
            mask = radial == r
            if mask.any():
                self.sigma_radial[r] = resid[mask].mean(axis=0)
            else:
                self.sigma_radial[r] = resid.mean(axis=0) * ((r + 0.5) / self.n_radial)
        # Residual after radial prototype
        after = resid - self.sigma_radial[radial]
        self.delta, _ = _kmeans(after, self.n_dir, seed=seed + 2)
        return self

    def _radial_from_dist(self, dist: np.ndarray) -> np.ndarray:
        assert self.thresholds is not None
        radial = np.digitize(dist, self.thresholds[:-1], right=False)
        return np.clip(radial, 0, self.n_radial - 1).astype(np.int64)

    def encode(self, x: np.ndarray) -> HybridEncodeResult:
        assert self.mu is not None and self.sigma_radial is not None and self.delta is not None
        x = x.astype(np.float32)
        d2 = ((x[:, None, :] - self.mu[None, :, :]) ** 2).sum(axis=2)
        c = d2.argmin(axis=1)
        resid = x - self.mu[c]
        dist = np.linalg.norm(resid, axis=1)
        radial = self._radial_from_dist(dist)
        after = resid - self.sigma_radial[radial]
        r2 = ((after[:, None, :] - self.delta[None, :, :]) ** 2).sum(axis=2)
        direction = r2.argmin(axis=1)
        emb = self.mu[c] + self.sigma_radial[radial] + self.delta[direction]
        flat = radial * self.n_dir + direction
        return HybridEncodeResult(c, radial, direction, flat, emb, resid, dist)

    def compose(
        self, clusters: np.ndarray, radial: np.ndarray, direction: np.ndarray
    ) -> np.ndarray:
        assert self.mu is not None and self.sigma_radial is not None and self.delta is not None
        return self.mu[clusters] + self.sigma_radial[radial] + self.delta[direction]

    def spawn_cluster(self, center: np.ndarray) -> int:
        assert self.mu is not None
        center = center.astype(np.float32).reshape(1, -1)
        self.mu = np.concatenate([self.mu, center], axis=0)
        self.n_clusters = int(self.mu.shape[0])
        return self.n_clusters - 1
