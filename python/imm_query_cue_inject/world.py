"""Cabinets, a shared slot circle, five laws, and a planted direction inside q."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

LAW_KINDS = ("plus1", "plus3", "mirror", "stay", "cabinet")


@dataclass(frozen=True)
class World:
    mu: np.ndarray
    sigma: np.ndarray
    directions: np.ndarray
    train_cabinets: np.ndarray
    held_cabinets: np.ndarray


def build_world(seed: int, gates: dict) -> World:
    if seed == gates["debug_seed_excluded"]:
        raise RuntimeError("debug seed is excluded")
    if gates["split"] != "cabinets_0_to_23_train_24_to_31_held":
        raise RuntimeError("split name does not match the locked cabinets")
    n_train = int(gates["n_train_cab"])
    n_held = int(gates["n_held_cab"])
    if n_train != 24 or n_held != 8:
        raise RuntimeError("cabinet counts do not match the locked split")
    d_mu = int(gates["d_mu"])
    d_slot = int(gates["d_slot"])
    d = int(gates["d"])
    n_slots = int(gates["n_slots"])
    n_laws = int(gates["n_laws"])
    if tuple(gates["law_names"]) != LAW_KINDS:
        raise RuntimeError("law names do not match the applicator")

    geometry = np.random.default_rng(seed + int(gates["rng_offset"]["mu_sigma"]))
    raw_mu = geometry.normal(size=(n_train + n_held, d_mu))
    norms = np.linalg.norm(raw_mu, axis=1, keepdims=True)
    mu = (raw_mu / norms) * float(gates["mu_norm"])
    sigma = np.zeros((n_slots, d_slot), dtype=np.float64)
    theta = 2.0 * np.pi * np.arange(n_slots, dtype=np.float64) / n_slots
    sigma[:, 0] = float(gates["slot_scale"]) * np.cos(theta)
    sigma[:, 1] = float(gates["slot_scale"]) * np.sin(theta)

    directions_rng = np.random.default_rng(seed + int(gates["rng_offset"]["directions"]))
    gaussian = directions_rng.normal(size=(d, n_laws))
    basis, _ = np.linalg.qr(gaussian, mode="reduced")
    directions = np.ascontiguousarray(basis.T)
    gram = directions @ directions.T
    if not np.allclose(gram, np.eye(n_laws), atol=1e-8):
        raise RuntimeError("planted directions are not orthonormal")

    mu.setflags(write=False)
    sigma.setflags(write=False)
    directions.setflags(write=False)
    train = np.arange(0, n_train, dtype=np.int64)
    held = np.arange(n_train, n_train + n_held, dtype=np.int64)
    train.setflags(write=False)
    held.setflags(write=False)
    return World(mu=mu, sigma=sigma, directions=directions, train_cabinets=train, held_cabinets=held)


def sample_rows(
    cabinet_ids: np.ndarray,
    n_slots: int,
    reps: int,
    n_laws: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    cabinets = np.repeat(np.asarray(cabinet_ids, dtype=np.int64), n_slots * reps)
    slots = np.tile(np.repeat(np.arange(n_slots, dtype=np.int64), reps), len(cabinet_ids))
    laws = rng.integers(0, n_laws, size=cabinets.shape[0])
    return cabinets, slots, laws


def embed(cabinets: np.ndarray, slots: np.ndarray, world: World) -> np.ndarray:
    d_mu = world.mu.shape[1]
    out = np.zeros((len(cabinets), d_mu + world.sigma.shape[1]), dtype=np.float64)
    out[:, :d_mu] = world.mu[cabinets]
    out[:, d_mu:] = world.sigma[slots]
    return out


def queries(
    cabinets: np.ndarray,
    slots: np.ndarray,
    laws: np.ndarray,
    world: World,
    alpha: float,
) -> np.ndarray:
    base = embed(cabinets, slots, world)
    scale = float(alpha)
    if scale == 0.0:
        return base
    return base + scale * world.directions[laws]


def apply_law(
    cabinets: np.ndarray,
    slots: np.ndarray,
    laws: np.ndarray,
    cabinet_ids: np.ndarray,
    n_slots: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Move (cabinet, slot) by the named law. The cabinet shift stays in this split."""
    cabinets = np.asarray(cabinets, dtype=np.int64)
    slots = np.asarray(slots, dtype=np.int64)
    laws = np.asarray(laws, dtype=np.int64)
    out_c = cabinets.copy()
    out_s = slots.copy()
    known = np.zeros(laws.shape, dtype=bool)
    ids = [int(c) for c in cabinet_ids]
    nxt = {cid: ids[(i + 1) % len(ids)] for i, cid in enumerate(ids)}
    for law_id, kind in enumerate(LAW_KINDS):
        mask = laws == law_id
        known |= mask
        if kind == "plus1":
            out_s[mask] = (slots[mask] + 1) % n_slots
        elif kind == "plus3":
            out_s[mask] = (slots[mask] + 3) % n_slots
        elif kind == "mirror":
            out_s[mask] = np.mod(-slots[mask], n_slots)
        elif kind == "stay":
            pass
        elif kind == "cabinet":
            if np.any(mask):
                moved = [nxt[int(c)] for c in cabinets[mask]]
                out_c[mask] = np.asarray(moved, dtype=np.int64)
        else:
            raise RuntimeError(f"unhandled law kind {kind}")
    if laws.size and not np.all(known):
        raise RuntimeError("unhandled law index")
    return out_c, out_s


def step_delta(
    cabinets: np.ndarray,
    slots: np.ndarray,
    laws: np.ndarray,
    world: World,
    cabinet_ids: np.ndarray,
) -> np.ndarray:
    """Address displacement of one law step. This feature is not the eligible query."""
    nxt_c, nxt_s = apply_law(cabinets, slots, laws, cabinet_ids, world.sigma.shape[0])
    return embed(nxt_c, nxt_s, world) - embed(cabinets, slots, world)
