"""Superposed cabinet + slot frames and five laws that persist along a trajectory."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

LAW_NAMES = ("plus1", "plus3", "mirror", "stay", "hypernym_move")
PLUS1, PLUS3, MIRROR, STAY, HYPERNYM = range(5)
SLOT_LAWS = (PLUS1, PLUS3, MIRROR, STAY)


@dataclass(frozen=True)
class World:
    mu: np.ndarray
    sigma: np.ndarray
    train_cabinets: np.ndarray
    held_cabinets: np.ndarray
    successor: np.ndarray


@dataclass(frozen=True)
class Trajectories:
    """Past frames are what the chooser may read. `future` is only for scoring."""

    history: np.ndarray
    future: np.ndarray
    cabinets: np.ndarray
    slots: np.ndarray
    past_laws: np.ndarray
    next_law: np.ndarray


def build_world(seed: int, gates: dict) -> World:
    if gates["split"] != "cabinets_0_to_23_train_24_to_31_held":
        raise RuntimeError("split name does not match the locked cabinets")
    if tuple(gates["law_names"]) != LAW_NAMES:
        raise RuntimeError("law names do not match the applicator")
    n_train = int(gates["n_train_cab"])
    n_held = int(gates["n_held_cab"])
    n_cab = int(gates["n_cabinets"])
    if n_train + n_held != n_cab:
        raise RuntimeError("cabinet counts do not add up")
    d = int(gates["d"])
    n_slots = int(gates["n_slots"])

    mu_rng = np.random.default_rng(seed + int(gates["rng_offset"]["mu"]))
    raw = mu_rng.normal(size=(n_cab, d))
    mu = raw / np.linalg.norm(raw, axis=1, keepdims=True) * float(gates["mu_norm"])

    plane_rng = np.random.default_rng(seed + int(gates["rng_offset"]["sigma_plane"]))
    basis, _ = np.linalg.qr(plane_rng.normal(size=(d, 2)), mode="reduced")
    theta = 2.0 * np.pi * np.arange(n_slots, dtype=np.float64) / n_slots
    circle = np.stack([np.cos(theta), np.sin(theta)], axis=1) * float(gates["sigma_radius"])
    sigma = circle @ basis.T

    train = np.arange(0, n_train, dtype=np.int64)
    held = np.arange(n_train, n_cab, dtype=np.int64)
    successor = np.empty(n_cab, dtype=np.int64)
    for ids in (train, held):
        successor[ids] = np.roll(ids, -1)

    for arr in (mu, sigma, train, held, successor):
        arr.setflags(write=False)
    return World(mu=mu, sigma=sigma, train_cabinets=train, held_cabinets=held, successor=successor)


def embed(cabinets: np.ndarray, slots: np.ndarray, world: World) -> np.ndarray:
    return world.mu[cabinets] + world.sigma[slots]


def apply_law(
    cabinets: np.ndarray, slots: np.ndarray, laws: np.ndarray, world: World
) -> tuple[np.ndarray, np.ndarray]:
    cabinets = np.asarray(cabinets, dtype=np.int64)
    slots = np.asarray(slots, dtype=np.int64)
    laws = np.asarray(laws, dtype=np.int64)
    if laws.size and (laws.min() < 0 or laws.max() >= len(LAW_NAMES)):
        raise RuntimeError("unhandled law index")
    n_slots = world.sigma.shape[0]
    out_c = cabinets.copy()
    out_s = slots.copy()
    m = laws == PLUS1
    out_s[m] = (slots[m] + 1) % n_slots
    m = laws == PLUS3
    out_s[m] = (slots[m] + 3) % n_slots
    m = laws == MIRROR
    out_s[m] = np.mod(-slots[m], n_slots)
    m = laws == HYPERNYM
    out_c[m] = world.successor[cabinets[m]]
    return out_c, out_s


def enumerate_starts(cabinet_ids: np.ndarray, n_slots: int, n_laws: int) -> tuple[np.ndarray, ...]:
    """Every (start cabinet, start slot, law) once."""
    c, s, k = np.meshgrid(
        np.asarray(cabinet_ids, dtype=np.int64),
        np.arange(n_slots, dtype=np.int64),
        np.arange(n_laws, dtype=np.int64),
        indexing="ij",
    )
    return c.ravel(), s.ravel(), k.ravel()


def rollout(
    cabinets: np.ndarray,
    slots: np.ndarray,
    step_laws: np.ndarray,
    world: World,
) -> Trajectories:
    """Roll four frames. step_laws has three columns: the two past steps and the next step."""
    step_laws = np.asarray(step_laws, dtype=np.int64)
    if step_laws.ndim != 2 or step_laws.shape[1] != 3:
        raise RuntimeError("expected two past laws and one next law per row")
    c_path = [np.asarray(cabinets, dtype=np.int64)]
    s_path = [np.asarray(slots, dtype=np.int64)]
    for j in range(3):
        c_next, s_next = apply_law(c_path[-1], s_path[-1], step_laws[:, j], world)
        c_path.append(c_next)
        s_path.append(s_next)
    frames = np.stack([embed(c, s, world) for c, s in zip(c_path, s_path)], axis=1)
    history = np.ascontiguousarray(frames[:, :3])
    future = np.ascontiguousarray(frames[:, 3])
    history.setflags(write=False)
    future.setflags(write=False)
    return Trajectories(
        history=history,
        future=future,
        cabinets=np.stack(c_path, axis=1),
        slots=np.stack(s_path, axis=1),
        past_laws=step_laws[:, :2].copy(),
        next_law=step_laws[:, 2].copy(),
    )


def persistent_trajectories(cabinet_ids: np.ndarray, world: World, n_laws: int) -> Trajectories:
    c, s, k = enumerate_starts(cabinet_ids, world.sigma.shape[0], n_laws)
    return rollout(c, s, np.stack([k, k, k], axis=1), world)


def iid_trajectories(
    cabinet_ids: np.ndarray, world: World, n_laws: int, rng: np.random.Generator
) -> Trajectories:
    """Control world: each step draws its own law, so the past says nothing about the next k."""
    c, s, k = enumerate_starts(cabinet_ids, world.sigma.shape[0], n_laws)
    past = rng.integers(0, n_laws, size=(len(k), 2))
    return rollout(c, s, np.column_stack([past, k]), world)


def exact_tie_mask(traj: Trajectories, world: World, n_steps: int) -> np.ndarray:
    """True where more than one law reproduces every observed past step exactly."""
    n_laws = len(LAW_NAMES)
    consistent = np.ones((len(traj.next_law), n_laws), dtype=bool)
    first = 2 - n_steps
    for tau in range(first, 2):
        c0, s0 = traj.cabinets[:, tau], traj.slots[:, tau]
        c1, s1 = traj.cabinets[:, tau + 1], traj.slots[:, tau + 1]
        for k in range(n_laws):
            ck, sk = apply_law(c0, s0, np.full_like(c0, k), world)
            consistent[:, k] &= (ck == c1) & (sk == s1)
    return consistent.sum(axis=1) > 1
