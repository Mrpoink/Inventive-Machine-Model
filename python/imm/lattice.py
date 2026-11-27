"""Factorized cabinet × slot lattice.

Technique
    The spine stores an idea vector as ``x = μ_c + σ_s + ε``, with address
    ``a = c * n_slots + s``. Encode is nearest cabinet, then nearest slot on
    the residual. That is ``O(C + S)``. Catalog nearest-neighbour over all
    ``C * S`` rows is the exact reference and is kept for checks.

    Refactored from ``GeometryTokenizer.encode_vec`` /
    ``GeometryTokenizer.compose`` in ``python/geometry_tokenizer/tokenizer.py``.

Status
    This compose/encode step is the kept spine (``docs/ARCHITECTURE.md``).
    It is not a GloVe or BPE geometry. English labels, when used, only name
    an address; they are not this file.
"""

from __future__ import annotations

import numpy as np


class FactorLattice:
    """Unit cabinet bank plus a small shared slot bank."""

    def __init__(self, mu: np.ndarray, sigma: np.ndarray) -> None:
        self.mu = np.asarray(mu, dtype=np.float32)
        self.sigma = np.asarray(sigma, dtype=np.float32)
        if self.mu.ndim != 2 or self.sigma.ndim != 2:
            raise ValueError("mu and sigma must be rank-2")
        if self.mu.shape[1] != self.sigma.shape[1]:
            raise ValueError("mu and sigma must share a feature dimension")
        self.n_cabinets = int(self.mu.shape[0])
        self.n_slots = int(self.sigma.shape[0])
        self.d = int(self.mu.shape[1])
        self.catalog = np.reshape(
            self.mu[:, None, :] + self.sigma[None, :, :],
            (self.n_cabinets * self.n_slots, self.d),
        ).astype(np.float32)

    @classmethod
    def build(
        cls,
        n_cabinets: int,
        n_slots: int,
        d: int,
        seed: int,
        sigma_std: float = 0.08,
    ) -> FactorLattice:
        """Orthonormal cabinets and isotropic slot offsets (std ≈ 0.08)."""
        if n_cabinets > d:
            raise ValueError("n_cabinets must be <= d for an orthonormal mu bank")
        rng = np.random.default_rng(seed)
        raw = rng.normal(size=(d, n_cabinets))
        q, _ = np.linalg.qr(raw, mode="reduced")
        mu = q.T.astype(np.float32)
        sigma = rng.normal(0.0, sigma_std, size=(n_slots, d)).astype(np.float32)
        return cls(mu, sigma)

    def address(self, c: np.ndarray, s: np.ndarray) -> np.ndarray:
        return np.asarray(c, dtype=np.int64) * self.n_slots + np.asarray(s, dtype=np.int64)

    def split(self, addr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        a = np.asarray(addr, dtype=np.int64)
        return a // self.n_slots, a % self.n_slots

    def compose_cs(self, c: np.ndarray, s: np.ndarray) -> np.ndarray:
        return (self.mu[np.asarray(c, dtype=np.int64)] + self.sigma[np.asarray(s, dtype=np.int64)]).astype(
            np.float32
        )

    def compose_addr(self, addr: np.ndarray) -> np.ndarray:
        return self.catalog[np.asarray(addr, dtype=np.int64)].astype(np.float32)

    def encode(self, x: np.ndarray, method: str = "factorized") -> np.ndarray:
        """Nearest address. ``factorized`` is nearest μ then nearest σ."""
        x = np.asarray(x, dtype=np.float32)
        single = x.ndim == 1
        if single:
            x = x[None, :]
        if method == "factorized":
            addr = self._encode_factorized(x)
        elif method == "catalog":
            addr = self._encode_catalog(x)
        else:
            raise ValueError(method)
        return addr[0] if single else addr

    def _encode_factorized(self, x: np.ndarray) -> np.ndarray:
        x2 = (x ** 2).sum(-1, keepdims=True)
        m2 = (self.mu ** 2).sum(-1)[None, :]
        c = (x2 + m2 - 2.0 * (x @ self.mu.T)).argmin(-1)
        resid = x - self.mu[c]
        r2 = (resid ** 2).sum(-1, keepdims=True)
        s2 = (self.sigma ** 2).sum(-1)[None, :]
        s = (r2 + s2 - 2.0 * (resid @ self.sigma.T)).argmin(-1)
        return (c * self.n_slots + s).astype(np.int64)

    def _encode_catalog(self, x: np.ndarray) -> np.ndarray:
        x2 = (x ** 2).sum(-1, keepdims=True)
        c2 = (self.catalog ** 2).sum(-1)[None, :]
        dist = x2 + c2 - 2.0 * (x @ self.catalog.T)
        return dist.argmin(-1).astype(np.int64)
