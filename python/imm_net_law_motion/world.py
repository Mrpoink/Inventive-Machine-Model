"""Superposed cabinet and slot frames. Five laws, applied for a chosen horizon."""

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
class Trajectory:
    """frames[:, 0] is the start. frames[:, horizon] is the current frame.

    frames[:, horizon + 1] is the future step. The net reader is not given it,
    and it is not given the frames in between.
    """

    frames: np.ndarray
    cabinets: np.ndarray
    slots: np.ndarray
    step_laws: np.ndarray
    label: np.ndarray
    horizon: int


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
    if laws.size and (int(laws.min()) < 0 or int(laws.max()) >= len(LAW_NAMES)):
        raise RuntimeError("unhandled law index")
    n_slots = world.sigma.shape[0]
    out_c = cabinets.copy()
    out_s = slots.copy()
    moved = laws == PLUS1
    out_s[moved] = (slots[moved] + 1) % n_slots
    moved = laws == PLUS3
    out_s[moved] = (slots[moved] + 3) % n_slots
    moved = laws == MIRROR
    out_s[moved] = np.mod(-slots[moved], n_slots)
    moved = laws == HYPERNYM
    out_c[moved] = world.successor[cabinets[moved]]
    return out_c, out_s


def roll_law(
    cabinets: np.ndarray, slots: np.ndarray, laws: np.ndarray, world: World, steps: int
) -> tuple[np.ndarray, np.ndarray]:
    cabinets = np.asarray(cabinets, dtype=np.int64)
    slots = np.asarray(slots, dtype=np.int64)
    for _ in range(steps):
        cabinets, slots = apply_law(cabinets, slots, laws, world)
    return cabinets, slots


def enumerate_starts(cabinet_ids: np.ndarray, n_slots: int, n_laws: int) -> tuple[np.ndarray, ...]:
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
    horizon: int,
) -> Trajectory:
    """step_laws has horizon past steps and one future step."""
    step_laws = np.asarray(step_laws, dtype=np.int64)
    if step_laws.ndim != 2 or step_laws.shape[1] != horizon + 1:
        raise RuntimeError("expected horizon past steps and one future step")
    c_path = [np.asarray(cabinets, dtype=np.int64)]
    s_path = [np.asarray(slots, dtype=np.int64)]
    for j in range(step_laws.shape[1]):
        c_next, s_next = apply_law(c_path[-1], s_path[-1], step_laws[:, j], world)
        c_path.append(c_next)
        s_path.append(s_next)
    frames = np.stack([embed(c, s, world) for c, s in zip(c_path, s_path)], axis=1)
    return Trajectory(
        frames=np.ascontiguousarray(frames),
        cabinets=np.stack(c_path, axis=1),
        slots=np.stack(s_path, axis=1),
        step_laws=step_laws.copy(),
        label=step_laws[:, -1].copy(),
        horizon=horizon,
    )


def persistent_trajectories(
    cabinet_ids: np.ndarray, world: World, n_laws: int, horizon: int
) -> Trajectory:
    c, s, k = enumerate_starts(cabinet_ids, world.sigma.shape[0], n_laws)
    steps = np.stack([k] * (horizon + 1), axis=1)
    return rollout(c, s, steps, world, horizon)


def iid_trajectories(
    cabinet_ids: np.ndarray,
    world: World,
    n_laws: int,
    horizon: int,
    rng: np.random.Generator,
) -> Trajectory:
    """Each past step draws its own law. The label is a fresh next law."""
    c, s, k = enumerate_starts(cabinet_ids, world.sigma.shape[0], n_laws)
    past = rng.integers(0, n_laws, size=(len(k), horizon))
    return rollout(c, s, np.column_stack([past, k]), world, horizon)
