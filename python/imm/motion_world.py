"""Concat cabinet × slot lattice.

x = [μ_c ; σ_s]. Cabinets are orthonormal. Slots lie on a circle in the
first two slot coordinates. Laws step the address. Emit rebuilds that address.
μ and σ are inputs. This module does not update them and has no mode channel.

The construction matches the geometry-cue lattice so the discrete rebuild
baseline is the same measurement. That module is not on this branch.
"""

from __future__ import annotations

import hashlib

import numpy as np


def sha_array(arr: np.ndarray) -> str:
    raw = np.ascontiguousarray(arr)
    return hashlib.sha256(raw.tobytes()).hexdigest()


def build_world(seed: int, gates: dict[str, object]) -> dict[str, object]:
    """Frozen μ/σ bank. Seed 100 is not a scored seed; callers keep it out."""
    rng = np.random.default_rng(int(seed))
    n_train = int(gates["n_train_cab"])
    n_held = int(gates["n_held_cab"])
    n = n_train + n_held
    d_mu = int(gates["d_mu"])
    if n > d_mu:
        raise ValueError("cabinets must fit in an orthogonal μ bank")
    raw = rng.normal(size=(d_mu, n))
    q, r = np.linalg.qr(raw)
    signs = np.sign(np.diag(r)[:n])
    signs = np.where(signs == 0.0, 1.0, signs)
    mu = np.ascontiguousarray((q[:, :n] * signs).T, dtype=np.float32)
    n_slots = int(gates["n_slots"])
    d_slot = int(gates["d_slot"])
    sigma = np.zeros((n_slots, d_slot), dtype=np.float32)
    ang = 2.0 * np.pi * np.arange(n_slots) / n_slots
    scale = float(gates["slot_scale"])
    sigma[:, 0] = scale * np.cos(ang)
    sigma[:, 1] = scale * np.sin(ang)
    return {
        "mu": mu,
        "sigma": sigma,
        "train_c": np.arange(0, n_train, dtype=np.int64),
        "held_c": np.arange(n_train, n, dtype=np.int64),
        "n_cab": n,
        "seed": int(seed),
    }


def rebuild(world: dict[str, object], c: np.ndarray, s: np.ndarray) -> np.ndarray:
    mu = world["mu"]
    sigma = world["sigma"]
    if not isinstance(mu, np.ndarray) or not isinstance(sigma, np.ndarray):
        raise TypeError("world banks must be arrays")
    return np.concatenate((mu[c], sigma[s]), axis=-1).astype(np.float32)


def nearest(block: np.ndarray, bank: np.ndarray) -> np.ndarray:
    dist = ((block[:, None, :] - bank[None, :, :]) ** 2).sum(axis=-1)
    return dist.argmin(axis=-1).astype(np.int64)


def decode(world: dict[str, object], x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mu = world["mu"]
    sigma = world["sigma"]
    if not isinstance(mu, np.ndarray) or not isinstance(sigma, np.ndarray):
        raise TypeError("world banks must be arrays")
    d_mu = mu.shape[1]
    return nearest(x[:, :d_mu], mu), nearest(x[:, d_mu:], sigma)


def apply_law(
    c: np.ndarray,
    s: np.ndarray,
    k: np.ndarray,
    n_cab: int,
    n_slots: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Address step. Indices: 0 plus1, 1 plus3, 2 mirror, 3 stay, 4 hypernym."""
    kk = np.asarray(k, dtype=np.int64)
    if not np.isin(kk, (0, 1, 2, 3, 4)).all():
        raise ValueError("unhandled law index")
    c2 = np.array(c, dtype=np.int64, copy=True)
    s2 = np.array(s, dtype=np.int64, copy=True)
    plus1 = kk == 0
    plus3 = kk == 1
    mirror = kk == 2
    hyper = kk == 4
    s2[plus1] = (s2[plus1] + 1) % n_slots
    s2[plus3] = (s2[plus3] + 3) % n_slots
    s2[mirror] = (n_slots - s2[mirror]) % n_slots
    c2[hyper] = (c2[hyper] + 1) % n_cab
    return c2, s2


def rollout(
    c: np.ndarray,
    s: np.ndarray,
    k: np.ndarray,
    steps: int,
    n_cab: int,
    n_slots: int,
) -> tuple[np.ndarray, np.ndarray]:
    cc = np.array(c, dtype=np.int64, copy=True)
    ss = np.array(s, dtype=np.int64, copy=True)
    kk = np.asarray(k, dtype=np.int64)
    for _ in range(steps):
        cc, ss = apply_law(cc, ss, kk, n_cab, n_slots)
    return cc, ss


def sample_grid(
    world: dict[str, object],
    cabs: np.ndarray,
    reps: int,
    rng: np.random.Generator,
    gates: dict[str, object],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Every cabinet × slot, repeated. k is drawn after the address, uniform."""
    n_laws = int(gates["n_laws"])
    slots = np.arange(int(gates["n_slots"]), dtype=np.int64)
    c = np.repeat(cabs, len(slots) * reps)
    s = np.tile(np.repeat(slots, reps), len(cabs))
    k = rng.integers(0, n_laws, size=c.shape[0])
    x = rebuild(world, c, s)
    return x, c.astype(np.int64), s.astype(np.int64), k.astype(np.int64)


def path_hits(
    c: np.ndarray,
    s: np.ndarray,
    k_hat: np.ndarray,
    k_gold: np.ndarray,
    steps: int,
    n_cab: int,
    n_slots: int,
) -> np.ndarray:
    hc, hs = rollout(c, s, k_hat, steps, n_cab, n_slots)
    gc, gs = rollout(c, s, k_gold, steps, n_cab, n_slots)
    return (hc == gc) & (hs == gs)


def confusion(k_gold: np.ndarray, k_hat: np.ndarray, n_laws: int) -> list[list[int]]:
    table = np.zeros((n_laws, n_laws), dtype=np.int64)
    np.add.at(table, (k_gold.astype(np.int64), k_hat.astype(np.int64)), 1)
    return table.tolist()


def iso_mask(k: np.ndarray, iso_laws: list[int]) -> np.ndarray:
    mask = np.zeros(len(k), dtype=bool)
    kk = k.astype(np.int64)
    for law in iso_laws:
        mask |= kk == int(law)
    return mask


def residual_class(k: np.ndarray, gates: dict[str, object]) -> np.ndarray:
    """0 shared slot isometry, 1 identity, 2 cabinet move."""
    kk = k.astype(np.int64)
    iso = iso_mask(kk, list(gates["iso_laws"]))  # type: ignore[arg-type]
    ident = kk == int(gates["identity_law"])
    cab = kk == int(gates["cabinet_law"])
    if not np.all(iso | ident | cab):
        raise ValueError("law missing a residual class")
    if np.any((iso & ident) | (iso & cab) | (ident & cab)):
        raise ValueError("residual classes overlap")
    out = np.zeros(len(kk), dtype=np.int64)
    out[ident] = 1
    out[cab] = 2
    return out


def plugin_mi(addr: np.ndarray, k: np.ndarray, n_addr: int, n_k: int) -> float:
    joint = np.zeros((n_addr, n_k), dtype=np.float64)
    np.add.at(joint, (addr, k), 1.0)
    total = float(joint.sum())
    if total <= 0.0:
        return 0.0
    pa = joint.sum(axis=1) / total
    pk = joint.sum(axis=0) / total
    mi = 0.0
    for a in range(n_addr):
        for j in range(n_k):
            pij = joint[a, j] / total
            if pij <= 0.0 or pa[a] <= 0.0 or pk[j] <= 0.0:
                continue
            mi += pij * (np.log2(pij) - np.log2(pa[a]) - np.log2(pk[j]))
    return float(mi)


def signed_delta(after: np.ndarray, before: np.ndarray, modulus: int) -> np.ndarray:
    """Ring difference in (-modulus/2, modulus/2]. A half-turn lands on the negative side."""
    raw = np.mod(after.astype(np.int64) - before.astype(np.int64), modulus).astype(np.float64)
    half = modulus / 2.0
    return np.where(raw >= half, raw - modulus, raw)
