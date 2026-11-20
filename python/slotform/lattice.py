"""Extensible cluster × shared-slot embedding lattice: e = μ_c + σ_s."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from shared_slot_tokenizers import ResidualVQTokenizer


@dataclass
class LatticeState:
    mu: np.ndarray
    sigma: np.ndarray
    token_emb: np.ndarray
    token_c: np.ndarray
    token_s: np.ndarray
    n_clusters: int
    n_slots: int
    feature_dim: int
    kind: str


class SharedSlotLattice:
    """
    Factorized embedding store.

    kind='true'  — μ_c / σ_s from labeled (cluster, slot) means (oracle / supervised fit)
    kind='residual_vq' — discover via k-means + residual VQ (no labels)
    """

    def __init__(self, n_clusters: int, n_slots: int, kind: str = "residual_vq"):
        if kind not in ("true", "residual_vq"):
            raise ValueError(f"unsupported kind: {kind}")
        self.n_clusters = n_clusters
        self.n_slots = n_slots
        self.kind = kind
        self.mu: np.ndarray | None = None
        self.sigma: np.ndarray | None = None
        self.token_emb: np.ndarray | None = None
        self.token_c: np.ndarray | None = None
        self.token_s: np.ndarray | None = None
        self.feature_dim: int | None = None
        self._rq: ResidualVQTokenizer | None = None

    @property
    def n_tokens(self) -> int:
        return self.n_clusters * self.n_slots

    def fit_from_labeled_features(
        self,
        features: np.ndarray,
        clusters: np.ndarray,
        slots: np.ndarray,
    ) -> "SharedSlotLattice":
        """Fit μ,σ from labeled prototypes (one row per observed token sample)."""
        features = features.astype(np.float32)
        self.feature_dim = int(features.shape[1])
        self.mu = np.zeros((self.n_clusters, self.feature_dim), dtype=np.float32)
        for c in range(self.n_clusters):
            mask = clusters == c
            if not mask.any():
                raise ValueError(f"no samples for cluster {c}")
            self.mu[c] = features[mask].mean(axis=0)
        self.sigma = np.zeros((self.n_slots, self.feature_dim), dtype=np.float32)
        for s in range(self.n_slots):
            res = []
            for i, slot in enumerate(slots):
                if int(slot) == s:
                    res.append(features[i] - self.mu[int(clusters[i])])
            if not res:
                raise ValueError(f"no samples for slot {s}")
            self.sigma[s] = np.mean(res, axis=0)
        self._rebuild_token_table()
        self.kind = "true"
        return self

    def fit_unsupervised(self, features: np.ndarray, seed: int = 0) -> "SharedSlotLattice":
        """Discover clusters + shared residual slots (no labels)."""
        features = features.astype(np.float32)
        self.feature_dim = int(features.shape[1])
        self._rq = ResidualVQTokenizer(self.n_clusters, self.n_slots).fit(features, seed=seed)
        self.mu = self._rq.mu
        self.sigma = self._rq.sigma
        assert self.mu is not None and self.sigma is not None
        self.n_clusters = int(self.mu.shape[0])
        # Assign each prototype-like unique feature? Use all rows as vocabulary candidates
        # For unsupervised, build a dense C×S compose table (canonical lattice points).
        self._rebuild_token_table()
        self.kind = "residual_vq"
        return self

    def _rebuild_token_table(self) -> None:
        assert self.mu is not None and self.sigma is not None
        n = self.n_clusters * self.n_slots
        d = self.mu.shape[1]
        self.token_emb = np.zeros((n, d), dtype=np.float32)
        self.token_c = np.zeros(n, dtype=np.int64)
        self.token_s = np.zeros(n, dtype=np.int64)
        for c in range(self.n_clusters):
            for s in range(self.n_slots):
                tid = c * self.n_slots + s
                self.token_emb[tid] = self.mu[c] + self.sigma[s]
                self.token_c[tid] = c
                self.token_s[tid] = s

    def compose(self, clusters: np.ndarray, slots: np.ndarray) -> np.ndarray:
        assert self.mu is not None and self.sigma is not None
        return self.mu[clusters] + self.sigma[slots]

    def embed_tokens(self, token_ids: np.ndarray) -> np.ndarray:
        assert self.token_emb is not None
        return self.token_emb[token_ids]

    def spawn_cluster(self, center: np.ndarray) -> int:
        """Add a new cluster centroid; reuse shared σ. Returns new cluster id."""
        assert self.mu is not None and self.sigma is not None
        center = center.astype(np.float32).reshape(1, -1)
        nrm = np.linalg.norm(center) + 1e-8
        center = center / nrm
        self.mu = np.concatenate([self.mu, center], axis=0)
        self.n_clusters = int(self.mu.shape[0])
        self._rebuild_token_table()
        return self.n_clusters - 1

    def encode_features(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Map continuous features → (cluster, slot, composed emb)."""
        assert self.mu is not None and self.sigma is not None
        x = x.astype(np.float32)
        if self._rq is not None and self.kind == "residual_vq":
            enc = self._rq.encode(x)
            # Keep tokenizer in sync if we spawned clusters on self.mu
            if self._rq.mu.shape[0] != self.mu.shape[0]:
                self._rq.mu = self.mu
                self._rq.n_clusters = self.n_clusters
                enc = self._rq.encode(x)
            return enc.cluster, enc.slot, enc.embedding
        d2 = ((x[:, None, :] - self.mu[None, :, :]) ** 2).sum(axis=2)
        c = d2.argmin(axis=1)
        resid = x - self.mu[c]
        r2 = ((resid[:, None, :] - self.sigma[None, :, :]) ** 2).sum(axis=2)
        s = r2.argmin(axis=1)
        return c, s, self.compose(c, s)

    def state_dict(self) -> dict:
        assert self.mu is not None and self.sigma is not None and self.token_emb is not None
        return {
            "kind": self.kind,
            "n_clusters": self.n_clusters,
            "n_slots": self.n_slots,
            "feature_dim": self.feature_dim,
            "mu": self.mu,
            "sigma": self.sigma,
            "token_emb": self.token_emb,
            "token_c": self.token_c,
            "token_s": self.token_s,
        }

    def load_state_dict(self, state: dict) -> "SharedSlotLattice":
        self.kind = state["kind"]
        self.n_clusters = int(state["n_clusters"])
        self.n_slots = int(state["n_slots"])
        self.feature_dim = int(state["feature_dim"])
        self.mu = state["mu"].astype(np.float32)
        self.sigma = state["sigma"].astype(np.float32)
        self.token_emb = state["token_emb"].astype(np.float32)
        self.token_c = state["token_c"].astype(np.int64)
        self.token_s = state["token_s"].astype(np.int64)
        if self.kind == "residual_vq":
            self._rq = ResidualVQTokenizer(self.n_clusters, self.n_slots)
            self._rq.mu = self.mu
            self._rq.sigma = self.sigma
        return self
