"""Dumb lattice x = μ_c + σ_s.

Nothing here reads a law id out of x. The plane is drawn first, then the
cabinet bank, both from default_rng(seed). The nearest cabinet is a
coordinate for the residual. It is not a replacement of x.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

LAWS: tuple[str, ...] = ("plus1", "plus3", "mirror", "stay", "hypernym")
SLOT_LAWS: tuple[str, ...] = ("plus1", "plus3", "mirror", "stay")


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
    """Plane draw, then cabinet draw. Order is part of the instrument."""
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
    plane = np.ascontiguousarray(plane[:, :2], dtype=np.float64)
    slot_coords = slot_circle(n_slots, radius)
    sigma = slot_coords @ plane.T
    raw_mu = rng.normal(size=(dim, dim))
    q_mu, _ = np.linalg.qr(raw_mu)
    mu = np.ascontiguousarray(q_mu.T, dtype=np.float64)
    return Lattice(
        mu=mu,
        sigma=np.ascontiguousarray(sigma, dtype=np.float64),
        plane=plane,
        slot_coords=np.ascontiguousarray(slot_coords, dtype=np.float64),
        radius=radius,
        held_start=held_start,
    )


def successor(cabinet: int, n_cabinets: int, held_start: int) -> int:
    """Cyclic successor inside the train split or inside the held split."""
    if cabinet < held_start:
        return (cabinet + 1) % held_start
    span = n_cabinets - held_start
    return held_start + (cabinet - held_start + 1) % span


def slot_and_delta(law: str, slot: int, n_slots: int) -> tuple[int, int]:
    """Target slot, and 1 when the cabinet takes one successor step."""
    table = {
        "plus1": ((slot + 1) % n_slots, 0),
        "plus3": ((slot + 3) % n_slots, 0),
        "mirror": ((-slot) % n_slots, 0),
        "stay": (slot, 0),
        "hypernym": (slot, 1),
    }
    if law not in table:
        raise ValueError(f"unknown law {law}")
    return table[law]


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


def encode(lattice: Lattice, cabinet: int, slot: int) -> np.ndarray:
    return lattice.mu[cabinet] + lattice.sigma[slot]


def decode_batch(lattice: Lattice, z: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Nearest μ, then nearest slot. z is (batch, dim)."""
    cabinet = np.argmax(z @ lattice.mu.T, axis=1)
    residual = z - lattice.mu[cabinet]
    coords = residual @ lattice.plane
    distance = np.sum((lattice.slot_coords[None, :, :] - coords[:, None, :]) ** 2, axis=2)
    slot = np.argmin(distance, axis=1)
    return cabinet.astype(np.int64), slot.astype(np.int64), coords


def decode(lattice: Lattice, x: np.ndarray) -> tuple[int, int, np.ndarray]:
    cabinet, slot, coords = decode_batch(lattice, x[None, :])
    return int(cabinet[0]), int(slot[0]), coords[0]


def frozen_code(lattice: Lattice, z: np.ndarray) -> np.ndarray:
    """Nearest lattice point. A constant for the commitment. Not a state update."""
    cabinet, slot, _coords = decode_batch(lattice, z)
    return lattice.mu[cabinet] + lattice.sigma[slot]


def cabinet_residual(mu: np.ndarray, plane: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Plane coordinates of x − μ_ĉ.

    ĉ is the nearest cabinet row. The array x is not written. On a clean
    code this equals the slot coordinate, because x − μ_c = σ_s and the
    plane columns are orthonormal.
    """
    flat = np.reshape(x, (-1, x.shape[-1]))
    choice = np.argmax(flat @ mu.T, axis=1)
    stripped = flat - mu[choice]
    coords = stripped @ plane
    return np.reshape(coords, x.shape[:-1] + (plane.shape[1],))


def packing_scale(lattice: Lattice) -> tuple[float, float]:
    """Minimum of the adjacent-slot chord and the closest cabinet pair, then τ."""
    slot = float(np.linalg.norm(lattice.slot_coords[0] - lattice.slot_coords[1]))
    gram = lattice.mu @ lattice.mu.T
    dist2 = 2.0 - 2.0 * gram
    np.fill_diagonal(dist2, np.inf)
    cab = float(np.sqrt(np.min(dist2)))
    d_min = float(min(slot, cab))
    return d_min, slot
