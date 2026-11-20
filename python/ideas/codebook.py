"""
Step 1+2 codebook: Idea cabinets + shared drawers with encode-order fix.

Fit: auto_peel by default (idea-first vs slot-first; keep lower additive recon).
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


def _additive_recon_error(
    x: np.ndarray, mu: np.ndarray, lab: np.ndarray, n_slots: int, seed: int
) -> float:
    resid = x - mu[lab]
    if float((resid ** 2).sum()) < 1e-10 * len(x):
        return 0.0
    sigma, slot_lab = _kmeans(resid, n_slots, seed=seed)
    recon = mu[lab] + sigma[slot_lab]
    return float(((x - recon) ** 2).mean())


def _fit_mu_sigma(
    x: np.ndarray, n_ideas: int, n_slots: int, seed: int, *, slot_first: bool
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mu, lab = _alt_minimize(x, n_ideas, n_slots, seed=seed, slot_first=slot_first)
    resid = x - mu[lab]
    if float((resid ** 2).sum()) < 1e-10 * len(x):
        sigma = np.zeros((n_slots, x.shape[1]), dtype=np.float32)
    else:
        sigma, _ = _kmeans(resid, n_slots, seed=seed + 11)
    for j in range(n_ideas):
        m = lab == j
        if m.any():
            mu[j] = x[m].mean(axis=0)
    return mu.astype(np.float32), sigma.astype(np.float32), lab.astype(np.int64)


class IdeaPositionCodebook:
    """Fitted (μ, σ) lattice with joint encode."""

    def __init__(self, n_ideas: int, n_slots: int):
        self.n_ideas = n_ideas
        self.n_slots = n_slots
        self.mu: np.ndarray | None = None
        self.sigma: np.ndarray | None = None
        self.peel_choice: str | None = None
        self.recon_error: float | None = None

    def fit(
        self,
        features: np.ndarray,
        seed: int = 0,
        *,
        peel: str = "auto",
        slot_first: bool | None = None,
    ) -> "IdeaPositionCodebook":
        """
        peel:
          - "auto": try idea-first and slot-first; keep lower additive recon (Step 1 fix)
          - "slot_first" / "idea_first": force one order
        slot_first: legacy bool override (True→slot_first, False→idea_first).
        """
        x = features.astype(np.float32)
        if slot_first is not None:
            peel = "slot_first" if slot_first else "idea_first"

        # k-means clamps K to n; keep n_ideas/n_slots honest so encode can't OOB.
        n = len(x)
        n_ideas = min(self.n_ideas, n)
        n_slots = min(self.n_slots, n)

        if peel == "auto":
            cands: list[tuple[float, np.ndarray, np.ndarray, str]] = []
            for name, sf in (("idea_first", False), ("slot_first", True)):
                mu, sigma, lab = _fit_mu_sigma(
                    x, n_ideas, n_slots, seed, slot_first=sf
                )
                err = _additive_recon_error(
                    x, mu, lab, n_slots, seed=seed + 7
                )
                cands.append((err, mu, sigma, name))
            err, mu, sigma, choice = min(cands, key=lambda t: t[0])
            self.mu, self.sigma = mu, sigma
            self.peel_choice = choice
            self.recon_error = err
        elif peel == "slot_first":
            mu, sigma, lab = _fit_mu_sigma(
                x, n_ideas, n_slots, seed, slot_first=True
            )
            self.mu, self.sigma = mu, sigma
            self.peel_choice = "slot_first"
            self.recon_error = _additive_recon_error(
                x, mu, lab, n_slots, seed=seed + 7
            )
        elif peel == "idea_first":
            mu, sigma, lab = _fit_mu_sigma(
                x, n_ideas, n_slots, seed, slot_first=False
            )
            self.mu, self.sigma = mu, sigma
            self.peel_choice = "idea_first"
            self.recon_error = _additive_recon_error(
                x, mu, lab, n_slots, seed=seed + 7
            )
        else:
            raise ValueError(f"unknown peel={peel!r}")
        assert self.mu is not None and self.sigma is not None
        self.n_ideas = int(self.mu.shape[0])
        self.n_slots = int(self.sigma.shape[0])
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
        self.peel_choice = "labeled"
        self.recon_error = None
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

    def encode_cabinet_then_slot(self, x: np.ndarray) -> EncodeResult:
        """
        Position-within-cluster encode:
          1) c* = argmin_c ||x - μ_c||
          2) s* = argmin_s ||(x - μ_c*) - σ_s||
        Tests whether joint (c,s) search vs true 'drawer inside cabinet' matters.
        """
        assert self.mu is not None and self.sigma is not None
        x = x.astype(np.float32)
        d_mu = ((x[:, None, :] - self.mu[None, :, :]) ** 2).sum(axis=2)
        best_c = d_mu.argmin(axis=1).astype(np.int64)
        resid = x - self.mu[best_c]
        d_sig = ((resid[:, None, :] - self.sigma[None, :, :]) ** 2).sum(axis=2)
        best_s = d_sig.argmin(axis=1).astype(np.int64)
        emb = self.compose(best_c, best_s)
        return EncodeResult(best_c, best_s, emb)

    def encode_cabinet_raw(self, x: np.ndarray) -> np.ndarray:
        """Legacy weak assigner (for ablation)."""
        assert self.mu is not None
        d2 = ((x[:, None, :] - self.mu[None, :, :]) ** 2).sum(axis=2)
        return d2.argmin(axis=1).astype(np.int64)

    def composed_catalog(self) -> np.ndarray:
        """All C×S lattice points, row a = c*S + s → μ_c + σ_s."""
        assert self.mu is not None and self.sigma is not None
        rows = []
        for c in range(self.n_ideas):
            for s in range(self.n_slots):
                rows.append(self.mu[c] + self.sigma[s])
        return np.stack(rows, axis=0).astype(np.float32)

    def catalog_coverage(self, prototypes: np.ndarray) -> dict[str, float]:
        """How many distinct lattice addresses the prototypes occupy."""
        enc = self.encode(prototypes.astype(np.float32))
        ids = enc.cluster * self.n_slots + enc.slot
        n_unique = float(len(np.unique(ids)))
        return {
            "n_proto": float(len(prototypes)),
            "n_unique_addresses": n_unique,
            "coverage": n_unique / float(len(prototypes)),
        }


def idea_accuracy(
    pred: np.ndarray, true: np.ndarray, n_ideas: int
) -> float:
    return hungarian_accuracy(pred, true, n_ideas)
