"""Lattice, laws, and row sampler. Written fresh for this package."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

LAW_NAMES = ("plus1", "plus3", "mirror", "stay", "cabinet")


@dataclass(frozen=True)
class Bank:
    mu: np.ndarray
    sigma: np.ndarray
    n_cab: int
    n_slots: int
    n_laws: int
    d_mu: int
    d_slot: int
    parent_shift: int

    @property
    def d(self) -> int:
        return self.d_mu + self.d_slot


def stream(seed: int, offset: int) -> np.random.Generator:
    return np.random.Generator(np.random.PCG64(int(seed) + int(offset)))


def make_bank(seed: int, gate: dict) -> Bank:
    rng = stream(seed, gate["rng_offset"]["bank"])
    n_cab = int(gate["n_train_cab"] + gate["n_held_cab"])
    d_mu = int(gate["d_mu"])
    n_slots = int(gate["n_slots"])
    d_slot = int(gate["d_slot"])
    if d_mu < n_cab:
        raise RuntimeError("d_mu must cover an orthonormal cabinet bank")
    if d_slot % 2 != 0:
        raise RuntimeError("d_slot must be even")
    gauss = rng.normal(size=(d_mu, n_cab)).astype(np.float64)
    q_factor, _ = np.linalg.qr(gauss)
    mu = np.ascontiguousarray(q_factor[:, :n_cab].T)
    freqs = np.arange(1, d_slot // 2 + 1, dtype=np.float64)
    theta = 2.0 * np.pi * np.arange(n_slots, dtype=np.float64) / n_slots
    ang = theta[:, None] * freqs[None, :]
    sigma = np.concatenate([np.cos(ang), np.sin(ang)], axis=1)
    sigma /= np.linalg.norm(sigma, axis=1, keepdims=True)
    return Bank(
        mu=mu,
        sigma=np.ascontiguousarray(sigma),
        n_cab=n_cab,
        n_slots=n_slots,
        n_laws=int(gate["n_laws"]),
        d_mu=d_mu,
        d_slot=d_slot,
        parent_shift=int(gate["parent_shift"]),
    )


def embed(bank: Bank, cabinets: np.ndarray, slots: np.ndarray) -> np.ndarray:
    return np.concatenate([bank.mu[cabinets], bank.sigma[slots]], axis=1)


def apply_law(
    bank: Bank, cabinets: np.ndarray, slots: np.ndarray, laws: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    if np.any((laws < 0) | (laws >= bank.n_laws)):
        raise RuntimeError("law id out of range")
    c2 = cabinets.copy()
    s2 = slots.copy()
    plus1 = laws == 0
    plus3 = laws == 1
    mirror = laws == 2
    stay = laws == 3
    cabinet = laws == 4
    s2[plus1] = (slots[plus1] + 1) % bank.n_slots
    s2[plus3] = (slots[plus3] + 3) % bank.n_slots
    s2[mirror] = (-slots[mirror]) % bank.n_slots
    s2[stay] = slots[stay]
    c2[cabinet] = (cabinets[cabinet] + bank.parent_shift) % bank.n_cab
    s2[cabinet] = slots[cabinet]
    return c2, s2


def sample_rows(
    bank: Bank,
    cabinets: list[int],
    reps: int,
    rng: np.random.Generator,
    coupled: bool,
) -> dict[str, np.ndarray]:
    cs: list[int] = []
    ss: list[int] = []
    ks: list[int] = []
    for cab in cabinets:
        for slot in range(bank.n_slots):
            for _ in range(reps):
                if coupled:
                    law = slot % bank.n_laws
                else:
                    law = int(rng.integers(0, bank.n_laws))
                cs.append(cab)
                ss.append(slot)
                ks.append(law)
    cabinets_a = np.asarray(cs, dtype=np.int64)
    slots_a = np.asarray(ss, dtype=np.int64)
    laws_a = np.asarray(ks, dtype=np.int64)
    x = embed(bank, cabinets_a, slots_a)
    c2, s2 = apply_law(bank, cabinets_a, slots_a, laws_a)
    y = embed(bank, c2, s2)
    return {
        "c": cabinets_a,
        "s": slots_a,
        "k": laws_a,
        "x": x,
        "y": y,
    }


def choose_demos(
    laws: np.ndarray, n_demos: int, rng: np.random.Generator, n_laws: int
) -> np.ndarray:
    n_rows = laws.shape[0]
    out = np.empty((n_rows, n_demos), dtype=np.int64)
    for cls in range(n_laws):
        idx = np.flatnonzero(laws == cls)
        n = int(idx.shape[0])
        if n < n_demos + 1:
            raise RuntimeError(f"class {cls} has {n} rows, need at least {n_demos + 1}")
        scores = rng.random((n, n))
        np.fill_diagonal(scores, -1.0)
        pick = np.argpartition(scores, -n_demos, axis=1)[:, -n_demos:]
        part = np.take_along_axis(scores, pick, axis=1)
        order = np.argsort(-part, axis=1)
        pick = np.take_along_axis(pick, order, axis=1)
        out[idx] = idx[pick]
    return out


def demo_inputs(rows: dict[str, np.ndarray], demos: np.ndarray) -> np.ndarray:
    delta = rows["y"] - rows["x"]
    parts = [delta[demos[:, j]] for j in range(demos.shape[1])]
    return np.concatenate(parts, axis=1)


def class_fraction(laws: np.ndarray, n_laws: int) -> list[float]:
    n = int(laws.shape[0])
    return [float(np.sum(laws == cls) / n) for cls in range(n_laws)]


def pair_rebuild_max_abs(bank: Bank, rows: dict[str, np.ndarray]) -> float:
    c2, s2 = apply_law(bank, rows["c"], rows["s"], rows["k"])
    rebuilt = embed(bank, c2, s2)
    return float(np.max(np.abs(rebuilt - rows["y"])))
