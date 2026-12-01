"""Frozen lattices for the sub-cabinet / basin bakeoff.

Arm A packs a cabinet as μ = [μ1_c1 ; μ2_c2], each factor an orthonormal
16-set in its own 32 coordinates. Shared σ sits in the complement of μ1,
so it is orthogonal to every cabinet vector.

Arm B is one block: 256 unit vectors in R^32, not an orthonormal family,
concatenated with a unit σ ring in the other half.
"""

from __future__ import annotations

import numpy as np

LAWS = ("plus1", "plus3", "mirror", "stay", "hypernym")
N_LAWS = 5
C = 256
S = 16
D = 64
HALF = 32
SUB = 16
TRAIN_BAND = 12


def _orthonormal_rows(rng: np.random.Generator, n: int, d: int) -> np.ndarray:
    raw = rng.normal(size=(d, n))
    q, _ = np.linalg.qr(raw)
    if q.shape[1] < n:
        raise RuntimeError("QR did not return a full basis")
    return np.ascontiguousarray(q[:, :n].T)


class Lattice:
    def __init__(self, kind: str, seed: int):
        if kind not in ("product", "single"):
            raise ValueError(kind)
        self.kind = kind
        self.seed = int(seed)
        rng = np.random.default_rng(seed)
        self.sigma_coord = np.stack(
            [
                np.cos(2 * np.pi * np.arange(S) / S),
                np.sin(2 * np.pi * np.arange(S) / S),
            ],
            axis=1,
        )
        self.sigma_coord = np.ascontiguousarray(self.sigma_coord)
        if kind == "product":
            self._build_product(rng)
        else:
            self._build_single(rng)
        self.parent = self._parents()
        self.train_ids = self._train_ids()
        self.gorilla_ids = np.array([i for i in range(C) if i not in set(self.train_ids) and i not in set(self.birth_ids)], dtype=np.int64)
        self.d_min = self._d_min()
        self.tau = 0.25 * self.d_min

    def _build_product(self, rng: np.random.Generator) -> None:
        self.mu1 = _orthonormal_rows(rng, SUB, HALF)
        self.mu2 = _orthonormal_rows(rng, SUB, HALF)
        # complement of μ1 inside the first block, then a 2-plane for σ
        basis = np.linalg.qr(self.mu1.T, mode="complete")[0]
        null = basis[:, SUB:]
        plane = null[:, :2]
        # re-orthonormalize the plane
        plane, _ = np.linalg.qr(plane)
        self.U = np.ascontiguousarray(plane.T[:2])
        self.mu = None
        births = []
        for i in range(TRAIN_BAND):
            births.append(i * SUB + ((i + 3) % TRAIN_BAND))
        for i in range(4):
            births.append(i * SUB + ((i + 7) % TRAIN_BAND))
        self.birth_ids = np.array(births, dtype=np.int64)

    def _build_single(self, rng: np.random.Generator) -> None:
        raw = rng.normal(size=(C, HALF))
        self.mu = raw / np.linalg.norm(raw, axis=1, keepdims=True)
        self.mu = np.ascontiguousarray(self.mu)
        self.mu1 = None
        self.mu2 = None
        self.U = np.zeros((2, HALF))
        self.U[0, 0] = 1.0
        self.U[1, 1] = 1.0
        self.birth_ids = np.zeros(0, dtype=np.int64)

    def _parents(self) -> np.ndarray:
        parent = np.arange(C, dtype=np.int64)
        if self.kind == "product":
            for c in range(C):
                c1, c2 = divmod(int(c), SUB)
                if c2 < TRAIN_BAND:
                    c2n = (c2 + 1) % TRAIN_BAND
                else:
                    c2n = TRAIN_BAND + ((c2 - TRAIN_BAND + 1) % (SUB - TRAIN_BAND))
                parent[c] = c1 * SUB + c2n
        else:
            parent = np.arange(C, dtype=np.int64) ^ 1
        return parent

    def _train_ids(self) -> np.ndarray:
        if self.kind == "product":
            ids = []
            birth = set(int(i) for i in self.birth_ids)
            for c1 in range(TRAIN_BAND):
                for c2 in range(TRAIN_BAND):
                    cid = c1 * SUB + c2
                    if cid not in birth:
                        ids.append(cid)
            return np.array(ids, dtype=np.int64)
        return np.arange(0, 192, dtype=np.int64)

    def _d_min(self) -> float:
        slot = float(np.linalg.norm(self.sigma_coord[0] - self.sigma_coord[1]))
        if self.kind == "product":
            cab = float(np.linalg.norm(self.mu1[0] - self.mu1[1]))
            return float(min(slot, cab))
        diff = self.mu[:, None, :] - self.mu[None, :, :]
        dist = np.linalg.norm(diff, axis=-1)
        np.fill_diagonal(dist, np.inf)
        return float(min(slot, dist.min()))

    def pack_cs(self, c: np.ndarray, s: np.ndarray) -> np.ndarray:
        c = np.asarray(c, dtype=np.int64)
        s = np.asarray(s, dtype=np.int64)
        out = np.zeros((c.shape[0], D), dtype=np.float64)
        if self.kind == "product":
            c1, c2 = np.divmod(c, SUB)
            sig = self.sigma_coord[s] @ self.U
            out[:, :HALF] = self.mu1[c1] + sig
            out[:, HALF:] = self.mu2[c2]
        else:
            out[:, :HALF] = self.mu[c]
            out[:, HALF : HALF + 2] = self.sigma_coord[s]
        return out

    def decode(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        x = np.asarray(x, dtype=np.float64)
        if self.kind == "product":
            c1 = (x[:, :HALF] @ self.mu1.T).argmax(axis=1)
            c2 = (x[:, HALF:] @ self.mu2.T).argmax(axis=1)
            c = c1 * SUB + c2
            resid = x[:, :HALF] - self.mu1[c1]
            coord = resid @ self.U.T
        else:
            c = (x[:, :HALF] @ self.mu.T).argmax(axis=1)
            coord = x[:, HALF:] @ self.U.T
        # equal-norm ring: nearest = max inner product
        s = (coord @ self.sigma_coord.T).argmax(axis=1)
        addr = c * S + s
        return addr.astype(np.int64), c.astype(np.int64), s.astype(np.int64)

    def rebuild(self, c: np.ndarray, s: np.ndarray) -> np.ndarray:
        return self.pack_cs(c, s)

    def apply_law(self, c: np.ndarray, s: np.ndarray, law: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        c = np.asarray(c, dtype=np.int64).copy()
        s = np.asarray(s, dtype=np.int64).copy()
        law = np.asarray(law, dtype=np.int64)
        out_c = c.copy()
        out_s = s.copy()
        m = law == 0
        out_s[m] = (s[m] + 1) % S
        m = law == 1
        out_s[m] = (s[m] + 3) % S
        m = law == 2
        out_s[m] = (-s[m]) % S
        m = law == 3
        out_s[m] = s[m]
        m = law == 4
        out_c[m] = self.parent[c[m]]
        out_s[m] = s[m]
        unknown = ~np.isin(law, np.arange(N_LAWS))
        if bool(unknown.any()):
            raise ValueError("unknown law id")
        return out_c, out_s

    def step_x(self, x: np.ndarray, law: np.ndarray) -> np.ndarray:
        _, c, s = self.decode(x)
        c2, s2 = self.apply_law(c, s, law)
        return self.pack_cs(c2, s2)

    def project(self, x: np.ndarray) -> np.ndarray:
        """Coefficient view. Product: (a, b, σ). Single: (μ-half, σ-coord, pad)."""
        x = np.asarray(x, dtype=np.float64)
        if self.kind == "product":
            a = x[:, :HALF] @ self.mu1.T
            b = x[:, HALF:] @ self.mu2.T
            sig = x[:, :HALF] @ self.U.T
            return np.concatenate([a, b, sig], axis=1)
        sig = x[:, HALF:] @ self.U.T
        return np.concatenate([x[:, :HALF], sig, np.zeros((x.shape[0], 0))], axis=1)

    def synthesize_product(self, coeff: np.ndarray) -> np.ndarray:
        a = coeff[:, :SUB]
        b = coeff[:, SUB : 2 * SUB]
        sig = coeff[:, 2 * SUB : 2 * SUB + 2]
        out = np.zeros((coeff.shape[0], D), dtype=np.float64)
        out[:, :HALF] = a @ self.mu1 + sig @ self.U
        out[:, HALF:] = b @ self.mu2
        return out

    def novel_factor_x(self, n: int, rng: np.random.Generator) -> np.ndarray:
        """A direction orthogonal to every trained μ1 and to the σ plane."""
        if self.kind != "product":
            raise RuntimeError("novel factors are an Arm A probe")
        basis = np.linalg.qr(np.concatenate([self.mu1.T, self.U.T], axis=1), mode="complete")[0]
        null = basis[:, SUB + 2 :]
        v = null[:, 0]
        c2 = rng.integers(0, TRAIN_BAND, size=n)
        s = rng.integers(0, S, size=n)
        out = np.zeros((n, D), dtype=np.float64)
        sig = self.sigma_coord[s] @ self.U
        out[:, :HALF] = v + sig
        out[:, HALF:] = self.mu2[c2]
        return out


def self_check(lat: Lattice) -> dict:
    """Geometry identities. A miss here voids the seed."""
    checks = {}
    if lat.kind == "product":
        g1 = lat.mu1 @ lat.mu1.T
        g2 = lat.mu2 @ lat.mu2.T
        checks["mu1_ortho"] = float(np.max(np.abs(g1 - np.eye(SUB)))) < 1e-8
        checks["mu2_ortho"] = float(np.max(np.abs(g2 - np.eye(SUB)))) < 1e-8
        checks["sigma_perp_mu1"] = float(np.max(np.abs(lat.U @ lat.mu1.T))) < 1e-8
        # every train factor still appears after the birth holdout
        c1s = lat.train_ids // SUB
        c2s = lat.train_ids % SUB
        checks["factor_coverage"] = int(len(set(c1s.tolist()))) == TRAIN_BAND and int(len(set(c2s.tolist()))) == TRAIN_BAND
        checks["birth_disjoint"] = len(set(lat.birth_ids.tolist()) & set(lat.train_ids.tolist())) == 0
    else:
        norms = np.linalg.norm(lat.mu, axis=1)
        checks["mu_unit"] = float(np.max(np.abs(norms - 1.0))) < 1e-8
    rng = np.random.default_rng(lat.seed + 17)
    c = rng.choice(lat.train_ids, size=128)
    s = rng.integers(0, S, size=128)
    x = lat.pack_cs(c, s)
    addr, cd, sd = lat.decode(x)
    checks["clean_decode"] = bool(np.array_equal(cd, c) and np.array_equal(sd, s))
    # brute catalog NN on a handful of noisy points
    catalog_c = np.repeat(np.arange(C), S)
    catalog_s = np.tile(np.arange(S), C)
    # 4096 is small
    catalog = lat.pack_cs(catalog_c, catalog_s)
    noise = rng.normal(size=(16, D))
    noise /= np.linalg.norm(noise, axis=1, keepdims=True)
    noisy = x[:16] + noise * lat.tau
    brute = ((noisy[:, None, :] - catalog[None, :, :]) ** 2).sum(-1).argmin(1)
    pred, _, _ = lat.decode(noisy)
    checks["nn_matches_brute"] = bool(np.array_equal(pred, brute))
    checks["tau_inside_cell"] = bool(lat.tau < 0.5 * lat.d_min + 1e-12)
    checks["ok"] = all(checks.values())
    checks["d_min"] = lat.d_min
    checks["tau"] = lat.tau
    checks["n_train"] = int(lat.train_ids.shape[0])
    checks["n_gorilla"] = int(lat.gorilla_ids.shape[0])
    checks["n_birth"] = int(lat.birth_ids.shape[0])
    return checks


def roll_clean(lat: Lattice, c0: np.ndarray, s0: np.ndarray, law: np.ndarray, steps: int) -> np.ndarray:
    frames = np.zeros((c0.shape[0], steps + 1, D), dtype=np.float64)
    c, s = c0, s0
    frames[:, 0] = lat.pack_cs(c, s)
    for t in range(steps):
        c, s = lat.apply_law(c, s, law)
        frames[:, t + 1] = lat.pack_cs(c, s)
    return frames


def sample_rows(lat: Lattice, ids: np.ndarray, n: int, rng: np.random.Generator, steps: int = 6) -> tuple[np.ndarray, np.ndarray]:
    """Stratified laws. Frames are the clean lattice path, length steps+1."""
    per = n // N_LAWS
    if per * N_LAWS != n:
        raise ValueError("n must divide evenly across 5 laws")
    cs, ss, laws = [], [], []
    for li in range(N_LAWS):
        c = rng.choice(ids, size=per)
        s = rng.integers(0, S, size=per)
        cs.append(c)
        ss.append(s)
        laws.append(np.full(per, li, dtype=np.int64))
    c0 = np.concatenate(cs)
    s0 = np.concatenate(ss)
    law = np.concatenate(laws)
    frames = roll_clean(lat, c0, s0, law, steps)
    return frames, law


def signed_slot(s_from: np.ndarray, s_to: np.ndarray) -> np.ndarray:
    return ((s_to - s_from + 8) % S) - 8


def pair_features(lat: Lattice, x_from: np.ndarray, x_to: np.ndarray) -> np.ndarray:
    """Eight causal numbers for one observed step. No future frame."""
    _, c0, s0 = lat.decode(x_from)
    _, c1, s1 = lat.decode(x_to)
    step = signed_slot(s0, s1).astype(np.float64) / 8.0
    same_c = (c1 == c0).astype(np.float64)
    is_parent = (c1 == lat.parent[c0]).astype(np.float64)
    plus1 = (s1 == ((s0 + 1) % S)).astype(np.float64)
    plus3 = (s1 == ((s0 + 3) % S)).astype(np.float64)
    mirror = (s1 == ((-s0) % S)).astype(np.float64)
    stay = (s1 == s0).astype(np.float64)
    chord = np.linalg.norm(lat.sigma_coord[s1] - lat.sigma_coord[s0], axis=1) / 2.0
    return np.stack([step, same_c, is_parent, plus1, plus3, mirror, stay, chord], axis=1)


def history_features(lat: Lattice, frames: np.ndarray) -> np.ndarray:
    """frames[:, 0], [:, 1], [:, 2] only. Two steps. No frame 3."""
    a = pair_features(lat, frames[:, 0], frames[:, 1])
    b = pair_features(lat, frames[:, 1], frames[:, 2])
    return np.concatenate([a, b], axis=1)


def unit_noise(rng: np.random.Generator, n: int, scale: float) -> np.ndarray:
    z = rng.normal(size=(n, D))
    z /= np.linalg.norm(z, axis=1, keepdims=True)
    return z * scale
