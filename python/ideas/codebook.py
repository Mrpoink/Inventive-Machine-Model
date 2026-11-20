"""
Step 1+2 codebook: Idea cabinets + shared drawers with encode-order fix.

Fit: alt_slot_first on catalog features (prototypes or sample bank).
Encode: joint argmin_{c,s} ||x - μ_c - σ_s||  (drawer+cabinet together).
Compose: e = μ_c + σ_s
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ideas.discovery import _alt_minimize, _kmeans, hungarian_accuracy


@dataclass
class EncodeResult:
    cluster: np.ndarray
    slot: np.ndarray
    embedding: np.ndarray


class IdeaPositionCodebook:
    """Fitted (μ, σ) lattice with joint encode."""

    def __init__(self, n_ideas: int, n_slots: int):
        self.n_ideas = n_ideas
        self.n_slots = n_slots
        self.mu: np.ndarray | None = None
        self.sigma: np.ndarray | None = None

    def fit(
        self,
        features: np.ndarray,
        seed: int = 0,
        *,
        slot_first: bool = True,
    ) -> "IdeaPositionCodebook":
        x = features.astype(np.float32)
        mu, lab = _alt_minimize(
            x, self.n_ideas, self.n_slots, seed=seed, slot_first=slot_first
        )
        resid = x - mu[lab]
        if float((resid ** 2).sum()) < 1e-10 * len(x):
            sigma = np.zeros((self.n_slots, x.shape[1]), dtype=np.float32)
        else:
            sigma, _ = _kmeans(resid, self.n_slots, seed=seed + 11)
        for j in range(self.n_ideas):
            m = lab == j
            if m.any():
                mu[j] = x[m].mean(axis=0)
        self.mu = mu.astype(np.float32)
        self.sigma = sigma.astype(np.float32)
        return self

    def fit_from_idea_labels(
        self,
        features: np.ndarray,
        idea_labels: np.ndarray,
        seed: int = 0,
        true_slots: np.ndarray | None = None,
    ) -> "IdeaPositionCodebook":
        """Step 2 hand when Ideas are already known."""
        x = features.astype(np.float32)
        lab = idea_labels.astype(np.int64)
        mu = np.zeros((self.n_ideas, x.shape[1]), dtype=np.float32)
        for j in range(self.n_ideas):
            m = lab == j
            mu[j] = x[m].mean(axis=0) if m.any() else x[j % len(x)]
        resid = x - mu[lab]
        sigma, pred_s = _kmeans(resid, self.n_slots, seed=seed)
        if true_slots is not None:
            # align σ rows to true slot ids for evaluation / stable indexing
            k = self.n_slots
            conf = np.zeros((k, k), dtype=np.int64)
            for p, t in zip(pred_s.tolist(), true_slots.tolist()):
                if 0 <= p < k and 0 <= t < k:
                    conf[t, p] += 1
            mapping = np.zeros(k, dtype=np.int64)
            used_p: set[int] = set()
            used_t: set[int] = set()
            flat = [((t, p), int(conf[t, p])) for t in range(k) for p in range(k)]
            for (t, p), _ in sorted(flat, key=lambda z: -z[1]):
                if t in used_t or p in used_p:
                    continue
                mapping[t] = p
                used_t.add(t)
                used_p.add(p)
            for t in range(k):
                if t not in used_t:
                    for p in range(k):
                        if p not in used_p:
                            mapping[t] = p
                            used_p.add(p)
                            break
            sigma = sigma[mapping]
        self.mu = mu
        self.sigma = sigma.astype(np.float32)
        return self

    def compose(self, clusters: np.ndarray, slots: np.ndarray) -> np.ndarray:
        assert self.mu is not None and self.sigma is not None
        return self.mu[clusters] + self.sigma[slots]

    def encode(self, x: np.ndarray) -> EncodeResult:
        """Joint encode: argmin_{c,s} ||x - μ_c - σ_s||."""
        assert self.mu is not None and self.sigma is not None
        x = x.astype(np.float32)
        n = len(x)
        best_c = np.zeros(n, dtype=np.int64)
        best_s = np.zeros(n, dtype=np.int64)
        best_cost = np.full(n, np.inf)
        for c in range(self.n_ideas):
            for s in range(self.n_slots):
                recon = self.mu[c] + self.sigma[s]
                cost = ((x - recon) ** 2).sum(axis=1)
                better = cost < best_cost
                best_cost[better] = cost[better]
                best_c[better] = c
                best_s[better] = s
        emb = self.compose(best_c, best_s)
        return EncodeResult(best_c, best_s, emb)

    def encode_cabinet_raw(self, x: np.ndarray) -> np.ndarray:
        """Legacy weak assigner (for ablation)."""
        assert self.mu is not None
        d2 = ((x[:, None, :] - self.mu[None, :, :]) ** 2).sum(axis=2)
        return d2.argmin(axis=1).astype(np.int64)


def idea_accuracy(
    pred: np.ndarray, true: np.ndarray, n_ideas: int
) -> float:
    return hungarian_accuracy(pred, true, n_ideas)
