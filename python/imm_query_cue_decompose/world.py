"""Cabinet × slot lattice, the five-law bank, and the two query worlds.

x = [mu_c ; sigma_s]. mu is an orthonormal cabinet bank, sigma is a circle of slots.
The canonical world draws k uniformly and independently of the address.
The cued world only asks a law whose jump lands on another vocabulary point, and stay
only where nothing lands.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from imm_query_cue_decompose.gates import GATES, LAW_NAMES, N_LAWS

PLUS1, PLUS3, MIRROR, STAY, HYPERNYM = range(N_LAWS)


@dataclass(frozen=True)
class World:
    name: str
    seed: int
    mu: np.ndarray
    sigma: np.ndarray
    occupied: np.ndarray
    train_cabs: np.ndarray
    held_cabs: np.ndarray

    @property
    def n_cab(self) -> int:
        return int(self.mu.shape[0])

    @property
    def n_slots(self) -> int:
        return int(self.sigma.shape[0])

    @property
    def d_mu(self) -> int:
        return int(self.mu.shape[1])


def _occupancy(name: str, n_cab: int, n_slots: int, rng: np.random.Generator) -> np.ndarray:
    if name == "canonical":
        return np.ones((n_cab, n_slots), dtype=bool)
    if name == "cued":
        p = float(GATES["cued_occupancy"])
        floor = int(GATES["cued_min_slots_per_cab"])
        occ = rng.random((n_cab, n_slots)) < p
        for c in range(n_cab):
            short = floor - int(occ[c].sum())
            if short > 0:
                free = np.flatnonzero(~occ[c])
                occ[c, rng.choice(free, size=short, replace=False)] = True
        return occ
    raise ValueError(f"unknown world {name!r}")


def build_world(name: str, seed: int) -> World:
    rng = np.random.default_rng(seed)
    n_train = int(GATES["n_train_cab"])
    n_cab = n_train + int(GATES["n_held_cab"])
    d_mu = int(GATES["d_mu"])
    q, r = np.linalg.qr(rng.normal(size=(d_mu, n_cab)))
    q = q[:, :n_cab] * np.sign(np.diag(r)[:n_cab])
    mu = np.ascontiguousarray(q.T, dtype=np.float64)
    n_slots = int(GATES["n_slots"])
    sigma = np.zeros((n_slots, int(GATES["d_slot"])), dtype=np.float64)
    ang = 2.0 * np.pi * np.arange(n_slots) / n_slots
    sigma[:, 0] = float(GATES["slot_scale"]) * np.cos(ang)
    sigma[:, 1] = float(GATES["slot_scale"]) * np.sin(ang)
    occ_rng = np.random.default_rng(seed * 7919 + 17)
    occupied = _occupancy(name, n_cab, n_slots, occ_rng)
    return World(
        name=name,
        seed=seed,
        mu=mu,
        sigma=sigma,
        occupied=occupied,
        train_cabs=np.arange(0, n_train, dtype=np.int64),
        held_cabs=np.arange(n_train, n_cab, dtype=np.int64),
    )


def with_occupancy(world: World, occupied: np.ndarray) -> World:
    return World(
        name=world.name,
        seed=world.seed,
        mu=world.mu,
        sigma=world.sigma,
        occupied=occupied,
        train_cabs=world.train_cabs,
        held_cabs=world.held_cabs,
    )


def rebuild(world: World, c: np.ndarray, s: np.ndarray) -> np.ndarray:
    return np.concatenate((world.mu[c], world.sigma[s]), axis=-1)


def apply_law(world: World, c: np.ndarray, s: np.ndarray, k: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    k = np.asarray(k, dtype=np.int64)
    c2 = np.asarray(c, dtype=np.int64).copy()
    s2 = np.asarray(s, dtype=np.int64).copy()
    n_slots = world.n_slots
    handled = np.zeros(k.shape, dtype=bool)
    for law in range(N_LAWS):
        m = k == law
        handled |= m
        if law == PLUS1:
            s2[m] = (s2[m] + 1) % n_slots
        elif law == PLUS3:
            s2[m] = (s2[m] + 3) % n_slots
        elif law == MIRROR:
            s2[m] = (n_slots - s2[m]) % n_slots
        elif law == STAY:
            pass
        elif law == HYPERNYM:
            c2[m] = (c2[m] + 1) % world.n_cab
        else:
            raise ValueError(f"unhandled law {LAW_NAMES[law]}")
    if not np.all(handled):
        raise ValueError("law index outside the bank")
    return c2, s2


def rollout(world: World, c: np.ndarray, s: np.ndarray, k: np.ndarray, steps: int) -> tuple[np.ndarray, np.ndarray]:
    cc, ss = np.asarray(c, dtype=np.int64), np.asarray(s, dtype=np.int64)
    for _ in range(steps):
        cc, ss = apply_law(world, cc, ss, k)
    return cc, ss


def askable(world: World, c: np.ndarray, s: np.ndarray) -> np.ndarray:
    """(n, N_LAWS) mask of laws the cued world may ask: moving jumps that land on a vocabulary point.

    Stay is askable only where no moving jump lands.
    """
    avail = np.zeros((len(c), N_LAWS), dtype=bool)
    for law in range(N_LAWS):
        if law == STAY:
            continue
        c2, s2 = apply_law(world, c, s, np.full(len(c), law, dtype=np.int64))
        moves = (c2 != c) | (s2 != s)
        avail[:, law] = world.occupied[c2, s2] & moves
    avail[:, STAY] = ~avail.any(axis=1)
    return avail


@dataclass(frozen=True)
class Split:
    x: np.ndarray
    c: np.ndarray
    s: np.ndarray
    k: np.ndarray
    posterior: np.ndarray


def sample_split(world: World, cabs: np.ndarray, reps: int, rng: np.random.Generator) -> Split:
    cc, ss = np.nonzero(world.occupied[cabs])
    cc = cabs[cc]
    c = np.repeat(cc, reps).astype(np.int64)
    s = np.repeat(ss, reps).astype(np.int64)
    if world.name == "canonical":
        posterior = np.full((len(c), N_LAWS), 1.0 / N_LAWS)
    elif world.name == "cued":
        avail = askable(world, c, s).astype(np.float64)
        posterior = avail / avail.sum(axis=1, keepdims=True)
    else:
        raise ValueError(f"unknown world {world.name!r}")
    u = rng.random(len(c))[:, None]
    k = (u > np.cumsum(posterior, axis=1)).sum(axis=1).astype(np.int64)
    k = np.minimum(k, N_LAWS - 1)
    return Split(x=rebuild(world, c, s), c=c, s=s, k=k, posterior=posterior)


def decode(world: World, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Nearest vocabulary point; the vocabulary is the occupied lattice."""
    vc, vs = np.nonzero(world.occupied)
    bank = rebuild(world, vc, vs)
    d2 = (x * x).sum(1)[:, None] - 2.0 * x @ bank.T + (bank * bank).sum(1)[None, :]
    idx = d2.argmin(axis=1)
    return vc[idx].astype(np.int64), vs[idx].astype(np.int64)
