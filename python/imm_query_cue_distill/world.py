"""Fresh lattice world: cabinets x slots, five laws, pair sampling."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

LAWS = ("plus1", "plus3", "mirror", "identity", "hypernym")
N_LAWS = len(LAWS)
N_SLOTS = 16
D_SLOT = 8
D_MU = 56
N_TRAIN_CAB = 24
N_HELD_CAB = 8
N_CAB = N_TRAIN_CAB + N_HELD_CAB
TRAIN_REPS = 6
TEST_REPS = 8
Y_NOISE_STD = 0.03

LAW_PLUS1, LAW_PLUS3, LAW_MIRROR, LAW_IDENTITY, LAW_HYPERNYM = range(N_LAWS)


@dataclass(frozen=True)
class World:
    mu: np.ndarray  # (N_CAB, D_MU), unit rows
    sigma: np.ndarray  # (N_SLOTS, D_SLOT), unit rows
    parent: np.ndarray  # (N_CAB,), derangement within each split
    train_cabs: np.ndarray
    held_cabs: np.ndarray


@dataclass(frozen=True)
class Pairs:
    x: np.ndarray
    y: np.ndarray
    k: np.ndarray
    cab: np.ndarray
    slot: np.ndarray


def _unit_rows(a: np.ndarray) -> np.ndarray:
    return a / np.linalg.norm(a, axis=1, keepdims=True)


def _cyclic_derangement(cabs: np.ndarray, rng: np.random.Generator) -> dict[int, int]:
    order = rng.permutation(cabs)
    return {int(order[i]): int(order[(i + 1) % len(order)]) for i in range(len(order))}


def build_world(seed: int) -> World:
    rng = np.random.default_rng(10_000 + seed)
    mu = _unit_rows(rng.standard_normal((N_CAB, D_MU)))
    angles = 2.0 * np.pi * np.arange(N_SLOTS) / N_SLOTS
    freqs = np.arange(1, D_SLOT // 2 + 1)
    sigma = np.concatenate(
        [np.cos(np.outer(angles, freqs)), np.sin(np.outer(angles, freqs))], axis=1
    )
    sigma = _unit_rows(sigma)
    cabs = rng.permutation(N_CAB)
    train_cabs = np.sort(cabs[:N_TRAIN_CAB])
    held_cabs = np.sort(cabs[N_TRAIN_CAB:])
    parent = np.zeros(N_CAB, dtype=np.int64)
    for split in (train_cabs, held_cabs):
        for c, p in _cyclic_derangement(split, rng).items():
            parent[c] = p
    return World(mu=mu, sigma=sigma, parent=parent, train_cabs=train_cabs, held_cabs=held_cabs)


def lattice_x(world: World, cab: np.ndarray, slot: np.ndarray) -> np.ndarray:
    return np.concatenate([world.mu[cab], world.sigma[slot]], axis=1)


def apply_law(world: World, law: np.ndarray, cab: np.ndarray, slot: np.ndarray):
    """Address after law `law` (vectorised over pairs)."""
    law = np.asarray(law)
    new_slot = slot.copy()
    new_cab = cab.copy()
    new_slot = np.where(law == LAW_PLUS1, (slot + 1) % N_SLOTS, new_slot)
    new_slot = np.where(law == LAW_PLUS3, (slot + 3) % N_SLOTS, new_slot)
    new_slot = np.where(law == LAW_MIRROR, (-slot) % N_SLOTS, new_slot)
    new_cab = np.where(law == LAW_HYPERNYM, world.parent[cab], new_cab)
    return new_cab, new_slot


def sample_k(
    mode: str, slot: np.ndarray, rng: np.random.Generator, slot_assign: np.ndarray
) -> np.ndarray:
    if mode == "independent":
        return rng.integers(0, N_LAWS, size=len(slot))
    if mode == "coupled":
        return slot_assign[slot]
    raise ValueError(f"unknown k mode: {mode}")


def make_pairs(
    world: World,
    cabs: np.ndarray,
    reps: int,
    rng: np.random.Generator,
    k_mode: str,
    slot_assign: np.ndarray,
) -> Pairs:
    cab = np.repeat(cabs, N_SLOTS * reps)
    slot = np.tile(np.repeat(np.arange(N_SLOTS), reps), len(cabs))
    k = sample_k(k_mode, slot, rng, slot_assign)
    new_cab, new_slot = apply_law(world, k, cab, slot)
    x = lattice_x(world, cab, slot)
    y = lattice_x(world, new_cab, new_slot) + Y_NOISE_STD * rng.standard_normal(x.shape)
    return Pairs(x=x.astype(np.float32), y=y.astype(np.float32), k=k, cab=cab, slot=slot)


def make_slot_assign(rng: np.random.Generator) -> np.ndarray:
    return rng.integers(0, N_LAWS, size=N_SLOTS)
