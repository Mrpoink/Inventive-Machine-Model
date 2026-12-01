"""Dumb lattice x = μ_c + σ_s, and the five persistent laws.

Nothing in this module reads a law id out of x. Decode is nearest cabinet,
then nearest slot in the residual. The plane and the cabinet bank are frozen
when the lattice is built.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

LAWS: tuple[str, ...] = ("plus1", "plus3", "mirror", "stay", "hypernym")


@dataclass(frozen=True)
class Lattice:
    mu: np.ndarray
    sigma: np.ndarray
    plane: np.ndarray
    slot_coords: np.ndarray
    radius: float
    held_start: int

    @property
    def n_cabinets(self) -> int:
        return int(self.mu.shape[0])

    @property
    def n_slots(self) -> int:
        return int(self.sigma.shape[0])

    @property
    def dim(self) -> int:
        return int(self.mu.shape[1])


def slot_circle(n_slots: int, radius: float) -> np.ndarray:
    theta = 2.0 * np.pi * np.arange(n_slots, dtype=np.float64) / n_slots
    return np.stack([radius * np.cos(theta), radius * np.sin(theta)], axis=1)


def build_lattice(seed: int, gates: dict) -> Lattice:
    """Plane draw, then cabinet draw. Both come from default_rng(seed), in that order."""
    world = gates["world"]
    dim = int(world["dim"])
    n_cab = int(world["n_cabinets"])
    n_slots = int(world["n_slots"])
    radius = float(world["radius"])
    held_start = int(world["held_start"])
    if n_cab != dim:
        raise ValueError("cabinet bank is square so the μ rows can be orthonormal")
    rng = np.random.default_rng(seed)
    raw_plane = rng.normal(size=(dim, 2))
    plane, _ = np.linalg.qr(raw_plane)
    slot_coords = slot_circle(n_slots, radius)
    sigma = slot_coords @ plane.T
    raw_mu = rng.normal(size=(dim, dim))
    q_mu, _ = np.linalg.qr(raw_mu)
    mu = np.ascontiguousarray(q_mu.T, dtype=np.float64)
    return Lattice(
        mu=mu,
        sigma=np.ascontiguousarray(sigma, dtype=np.float64),
        plane=np.ascontiguousarray(plane[:, :2], dtype=np.float64),
        slot_coords=np.ascontiguousarray(slot_coords, dtype=np.float64),
        radius=radius,
        held_start=held_start,
    )


def successor(cabinet: int, n_cabinets: int, held_start: int) -> int:
    """Cyclic successor inside the train split or inside the held split, never across."""
    if cabinet < held_start:
        return (cabinet + 1) % held_start
    span = n_cabinets - held_start
    return held_start + (cabinet - held_start + 1) % span


def slot_and_delta(law: str, slot: int, n_slots: int) -> tuple[int, int]:
    """Target slot and whether the cabinet takes one successor step."""
    if law == "plus1":
        return (slot + 1) % n_slots, 0
    if law == "plus3":
        return (slot + 3) % n_slots, 0
    if law == "mirror":
        return (-slot) % n_slots, 0
    if law == "stay":
        return slot, 0
    if law == "hypernym":
        return slot, 1
    raise ValueError(f"unknown law {law}")


def apply_law(
    law: str,
    cabinet: int,
    slot: int,
    n_slots: int,
    n_cabinets: int,
    held_start: int,
) -> tuple[int, int]:
    target_slot, moves = slot_and_delta(law, slot, n_slots)
    if moves:
        return successor(cabinet, n_cabinets, held_start), target_slot
    return cabinet, target_slot


def circ_delta(slot: int, target: int, n_slots: int) -> int:
    """Signed step on the ring, in (-n/2, n/2]."""
    raw = (target - slot) % n_slots
    half = n_slots // 2
    if raw > half:
        raw -= n_slots
    return int(raw)


def encode(lattice: Lattice, cabinet: int, slot: int) -> np.ndarray:
    return lattice.mu[cabinet] + lattice.sigma[slot]


def decode(lattice: Lattice, x: np.ndarray) -> tuple[int, int, np.ndarray]:
    """Nearest μ, then nearest slot of the residual in the frozen plane.

    Returns cabinet, slot, and the residual's 2-plane coordinates.
    """
    cabinet = int(np.argmax(lattice.mu @ x))
    residual = x - lattice.mu[cabinet]
    coords = residual @ lattice.plane
    distance = np.sum((lattice.slot_coords - coords) ** 2, axis=1)
    slot = int(np.argmin(distance))
    return cabinet, slot, coords
