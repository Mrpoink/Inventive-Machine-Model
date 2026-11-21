"""
Time-augmented emb → Idea maps.

aug(e, t) = concat(e, β * t_norm) with t_norm in [0, 1].
Fit inner mapper (peel / pca_grid / pca_kmeans) on (token, position) clouds
sampled from sequences so the codebook sees the time axis.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ideas.codebook import EncodeResult
from ideas.pca_maps import build_mapper


def time_scale_beta(emb: np.ndarray, frac: float = 0.2) -> float:
    """
    Scale time so t=1 moves ~frac * median ||e||.
    frac=1 made every token change address (time dominated); 0.2 keeps content primary.
    """
    norms = np.linalg.norm(emb, axis=1)
    return float(frac * (np.median(norms) + 1e-6))


def aug_rows(emb_rows: np.ndarray, t_norm: np.ndarray, beta: float) -> np.ndarray:
    """emb_rows (N,D), t_norm (N,) in [0,1] → (N, D+1)."""
    t = (beta * t_norm.astype(np.float32)).reshape(-1, 1)
    return np.concatenate([emb_rows.astype(np.float32), t], axis=1)


def sample_aug_cloud(
    emb: np.ndarray,
    seq: np.ndarray,
    beta: float,
    max_points: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Build (token_emb, pos) cloud from sequence windows."""
    n_seq, seq_len = seq.shape
    # all positions
    pos = np.arange(seq_len, dtype=np.float32) / max(seq_len - 1, 1)
    # flatten
    ids = seq.reshape(-1)
    t = np.tile(pos, n_seq)
    if len(ids) > max_points:
        idx = rng.choice(len(ids), size=max_points, replace=False)
        ids = ids[idx]
        t = t[idx]
    return aug_rows(emb[ids], t, beta)


class TimeAugMapper:
    """
    Wraps an inner D+1 codebook. encode_seq uses per-position time.
    encode(emb) without time uses t=0.5 (canonical) for quality / vocab probes.
    """

    def __init__(self, inner_name: str, n_ideas: int, n_slots: int, *, pca_dim: int = 16):
        self.inner_name = inner_name
        self.n_ideas = n_ideas
        self.n_slots = n_slots
        self.pca_dim = pca_dim
        self.beta = 1.0
        self.seq_len = 32
        self.inner: Any = None
        self.peel_choice: str | None = None
        self.mu = None
        self.sigma = None
        self.recon_error: float | None = None

    @property
    def aug_dim(self) -> int:
        return int(self.inner.mu.shape[1]) if self.inner is not None and self.inner.mu is not None else -1

    def fit(
        self,
        emb: np.ndarray,
        seq: np.ndarray,
        seed: int = 0,
        *,
        max_points: int = 20000,
    ) -> "TimeAugMapper":
        rng = np.random.default_rng(seed)
        self.seq_len = int(seq.shape[1])
        self.beta = time_scale_beta(emb)
        cloud = sample_aug_cloud(emb, seq, self.beta, max_points, rng)
        self.inner = build_mapper(
            self.inner_name, self.n_ideas, self.n_slots, pca_dim=self.pca_dim
        )
        self.inner.fit(cloud, seed=seed)
        self.n_ideas = self.inner.n_ideas
        self.n_slots = self.inner.n_slots
        self.mu = self.inner.mu
        self.sigma = getattr(self.inner, "sigma", None)
        self.peel_choice = f"time+{getattr(self.inner, 'peel_choice', self.inner_name)}"
        # recon on cloud
        enc = self.inner.encode(cloud)
        self.recon_error = float(((cloud - enc.embedding) ** 2).mean())
        return self

    def encode(self, x: np.ndarray, t_norm: float | np.ndarray = 0.5) -> EncodeResult:
        """Encode emb rows with scalar or per-row time in [0,1]."""
        assert self.inner is not None
        n = len(x)
        if np.isscalar(t_norm):
            t = np.full(n, float(t_norm), dtype=np.float32)
        else:
            t = np.asarray(t_norm, dtype=np.float32)
            if t.ndim == 0:
                t = np.full(n, float(t), dtype=np.float32)
        return self.inner.encode(aug_rows(x, t, self.beta))

    def encode_seq(self, seq: np.ndarray, emb: np.ndarray) -> EncodeResult:
        """Encode full (batch, seq_len) token ids with matching positions."""
        assert self.inner is not None
        b, tlen = seq.shape
        pos = np.arange(tlen, dtype=np.float32) / max(tlen - 1, 1)
        t = np.tile(pos, b)
        flat = emb[seq.reshape(-1)]
        return self.inner.encode(aug_rows(flat, t, self.beta))

    def compose(self, clusters: np.ndarray, slots: np.ndarray) -> np.ndarray:
        return self.inner.compose(clusters, slots)

    def composed_catalog(self) -> np.ndarray:
        return self.inner.composed_catalog()

    def catalog_coverage(self, prototypes: np.ndarray, t_norm: float = 0.5) -> dict[str, float]:
        enc = self.encode(prototypes.astype(np.float32), t_norm=t_norm)
        ids = enc.cluster * self.n_slots + enc.slot
        n_unique = float(len(np.unique(ids)))
        return {
            "n_proto": float(len(prototypes)),
            "n_unique_addresses": n_unique,
            "coverage": n_unique / float(len(prototypes)),
        }

    def token_addr_table(self, emb: np.ndarray, seq_len: int) -> np.ndarray:
        """(seq_len, V) address ids using time at each absolute position."""
        v = emb.shape[0]
        out = np.zeros((seq_len, v), dtype=np.int64)
        for p in range(seq_len):
            t = p / max(seq_len - 1, 1)
            enc = self.encode(emb, t_norm=t)
            out[p] = enc.cluster * self.n_slots + enc.slot
        return out


def build_mapper_any(
    name: str, n_ideas: int, n_slots: int, *, pca_dim: int = 16
) -> Any:
    if name.startswith("time_"):
        inner = name[len("time_") :]
        return TimeAugMapper(inner, n_ideas, n_slots, pca_dim=pca_dim)
    return build_mapper(name, n_ideas, n_slots, pca_dim=pca_dim)
