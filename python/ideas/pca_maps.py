"""
PCA-based emb → Idea maps (ablation vs peel k-means).

pca_grid  — bin PC1×PC2 into a C×S grid; reconstruct via inverse-PCA of bin centers.
pca_kmeans — PCA → d dims, then standard IdeaPositionCodebook peel on z; inverse-PCA compose.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ideas.codebook import EncodeResult, IdeaPositionCodebook


def _pca_fit(x: np.ndarray, n_comp: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (mean, components[n_comp,D], explained variance ratio-ish weights)."""
    x = x.astype(np.float64)
    mean = x.mean(axis=0)
    xc = x - mean
    # economy SVD
    _, s, vt = np.linalg.svd(xc, full_matrices=False)
    n_comp = min(n_comp, vt.shape[0], x.shape[1])
    components = vt[:n_comp].astype(np.float64)
    # variance along components
    var = (s[:n_comp] ** 2) / max(len(x) - 1, 1)
    return mean.astype(np.float64), components, var


def _pca_transform(x: np.ndarray, mean: np.ndarray, components: np.ndarray) -> np.ndarray:
    return ((x.astype(np.float64) - mean) @ components.T).astype(np.float32)


def _pca_inverse(z: np.ndarray, mean: np.ndarray, components: np.ndarray) -> np.ndarray:
    return (z.astype(np.float64) @ components + mean).astype(np.float32)


@dataclass
class _BinEdges:
    edges: np.ndarray  # length n_bins+1

    def assign(self, v: np.ndarray) -> np.ndarray:
        # digitize with edges[1:-1] interior cuts → bins 0..n-1
        idx = np.digitize(v, self.edges[1:-1], right=False)
        return np.clip(idx, 0, len(self.edges) - 2).astype(np.int64)

    def centers(self) -> np.ndarray:
        return 0.5 * (self.edges[:-1] + self.edges[1:])


def _quantile_edges(v: np.ndarray, n_bins: int) -> _BinEdges:
    n_bins = max(1, n_bins)
    qs = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.quantile(v, qs)
    # ensure strictly increasing edges for digitize
    for i in range(1, len(edges)):
        if edges[i] <= edges[i - 1]:
            edges[i] = edges[i - 1] + 1e-6
    return _BinEdges(edges.astype(np.float64))


class PCAGridCodebook:
    """
    Idea = quantile bin on PC1, slot = quantile bin on PC2.
    Composed point = inverse-PCA([center_c, center_s, 0, ...]) in emb space.
    Duck-types IdeaPositionCodebook for lattice_A experiments.
    """

    def __init__(self, n_ideas: int, n_slots: int, pca_dim: int = 2):
        self.n_ideas = n_ideas
        self.n_slots = n_slots
        self.pca_dim = max(2, pca_dim)
        self.mean: np.ndarray | None = None
        self.components: np.ndarray | None = None
        self.bin_c: _BinEdges | None = None
        self.bin_s: _BinEdges | None = None
        self.mu: np.ndarray | None = None  # emb-space cabinet centers (for diag)
        self.sigma: np.ndarray | None = None
        self.peel_choice: str = "pca_grid"
        self.recon_error: float | None = None

    def fit(self, features: np.ndarray, seed: int = 0, **_kwargs) -> "PCAGridCodebook":
        x = features.astype(np.float32)
        self.mean, self.components, _ = _pca_fit(x, self.pca_dim)
        z = _pca_transform(x, self.mean, self.components)
        self.bin_c = _quantile_edges(z[:, 0], self.n_ideas)
        self.bin_s = _quantile_edges(z[:, 1], self.n_slots)
        self.n_ideas = len(self.bin_c.centers())
        self.n_slots = len(self.bin_s.centers())
        # emb-space mu/sigma proxies: vary one axis at a time from origin in PCA
        cc = self.bin_c.centers()
        sc = self.bin_s.centers()
        z_mu = np.zeros((self.n_ideas, self.components.shape[0]), dtype=np.float64)
        z_mu[:, 0] = cc
        z_sig = np.zeros((self.n_slots, self.components.shape[0]), dtype=np.float64)
        z_sig[:, 1] = sc
        self.mu = _pca_inverse(z_mu, self.mean, self.components)
        self.sigma = _pca_inverse(z_sig, self.mean, self.components) - self.mean.astype(np.float32)
        enc = self.encode(x)
        self.recon_error = float(((x - enc.embedding) ** 2).mean())
        return self

    def compose(self, clusters: np.ndarray, slots: np.ndarray) -> np.ndarray:
        assert self.bin_c is not None and self.bin_s is not None
        assert self.mean is not None and self.components is not None
        z = np.zeros((len(clusters), self.components.shape[0]), dtype=np.float64)
        z[:, 0] = self.bin_c.centers()[clusters]
        z[:, 1] = self.bin_s.centers()[slots]
        return _pca_inverse(z, self.mean, self.components)

    def encode(self, x: np.ndarray) -> EncodeResult:
        assert self.bin_c is not None and self.bin_s is not None
        assert self.mean is not None and self.components is not None
        z = _pca_transform(x, self.mean, self.components)
        c = self.bin_c.assign(z[:, 0])
        s = self.bin_s.assign(z[:, 1])
        emb = self.compose(c, s)
        return EncodeResult(c, s, emb)

    def composed_catalog(self) -> np.ndarray:
        rows = []
        for c in range(self.n_ideas):
            for s in range(self.n_slots):
                rows.append(self.compose(np.array([c]), np.array([s]))[0])
        return np.stack(rows, axis=0).astype(np.float32)

    def catalog_coverage(self, prototypes: np.ndarray) -> dict[str, float]:
        enc = self.encode(prototypes.astype(np.float32))
        ids = enc.cluster * self.n_slots + enc.slot
        n_unique = float(len(np.unique(ids)))
        return {
            "n_proto": float(len(prototypes)),
            "n_unique_addresses": n_unique,
            "coverage": n_unique / float(len(prototypes)),
        }


class PCAKMeansCodebook:
    """
    PCA → pca_dim, then IdeaPositionCodebook peel+joint on z.
    Compose in z, inverse-PCA to emb space for .embedding / catalog.
    """

    def __init__(self, n_ideas: int, n_slots: int, pca_dim: int = 16):
        self.n_ideas = n_ideas
        self.n_slots = n_slots
        self.pca_dim = pca_dim
        self.mean: np.ndarray | None = None
        self.components: np.ndarray | None = None
        self.inner: IdeaPositionCodebook | None = None
        self.mu: np.ndarray | None = None
        self.sigma: np.ndarray | None = None
        self.peel_choice: str | None = None
        self.recon_error: float | None = None

    def fit(self, features: np.ndarray, seed: int = 0, **_kwargs) -> "PCAKMeansCodebook":
        x = features.astype(np.float32)
        self.mean, self.components, _ = _pca_fit(x, self.pca_dim)
        z = _pca_transform(x, self.mean, self.components)
        self.inner = IdeaPositionCodebook(self.n_ideas, self.n_slots).fit(
            z, seed=seed, peel="auto"
        )
        self.n_ideas = self.inner.n_ideas
        self.n_slots = self.inner.n_slots
        self.peel_choice = f"pca_kmeans:{self.inner.peel_choice}"
        # lift mu/sigma to emb space for diagnostics
        assert self.inner.mu is not None and self.inner.sigma is not None
        self.mu = _pca_inverse(self.inner.mu, self.mean, self.components)
        # sigma as deltas in emb space from zero-z inverse
        zero = _pca_inverse(
            np.zeros_like(self.inner.sigma), self.mean, self.components
        )
        self.sigma = _pca_inverse(self.inner.sigma, self.mean, self.components) - zero
        enc = self.encode(x)
        self.recon_error = float(((x - enc.embedding) ** 2).mean())
        return self

    def compose(self, clusters: np.ndarray, slots: np.ndarray) -> np.ndarray:
        assert self.inner is not None and self.mean is not None and self.components is not None
        z = self.inner.compose(clusters, slots)
        return _pca_inverse(z, self.mean, self.components)

    def encode(self, x: np.ndarray) -> EncodeResult:
        assert self.inner is not None and self.mean is not None and self.components is not None
        z = _pca_transform(x, self.mean, self.components)
        enc = self.inner.encode(z)
        emb = _pca_inverse(enc.embedding, self.mean, self.components)
        return EncodeResult(enc.cluster, enc.slot, emb)

    def composed_catalog(self) -> np.ndarray:
        assert self.inner is not None and self.mean is not None and self.components is not None
        Lz = self.inner.composed_catalog()
        return _pca_inverse(Lz, self.mean, self.components)

    def catalog_coverage(self, prototypes: np.ndarray) -> dict[str, float]:
        enc = self.encode(prototypes.astype(np.float32))
        ids = enc.cluster * self.n_slots + enc.slot
        n_unique = float(len(np.unique(ids)))
        return {
            "n_proto": float(len(prototypes)),
            "n_unique_addresses": n_unique,
            "coverage": n_unique / float(len(prototypes)),
        }


def build_mapper(
    name: str, n_ideas: int, n_slots: int, *, pca_dim: int = 16
) -> IdeaPositionCodebook | PCAGridCodebook | PCAKMeansCodebook:
    if name == "peel_kmeans":
        return IdeaPositionCodebook(n_ideas, n_slots)
    if name == "pca_grid":
        return PCAGridCodebook(n_ideas, n_slots, pca_dim=max(2, min(pca_dim, 8)))
    if name == "pca_kmeans":
        return PCAKMeansCodebook(n_ideas, n_slots, pca_dim=pca_dim)
    raise ValueError(name)
