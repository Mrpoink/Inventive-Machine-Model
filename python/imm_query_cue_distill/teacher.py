"""Rebuild residual teacher. Reads (x, y); used on train pairs only to make soft targets."""
from __future__ import annotations

import numpy as np

from .world import D_MU, N_LAWS, N_SLOTS, World, apply_law, lattice_x

TEMPERATURE = 0.5


def decode_address(world: World, x: np.ndarray, cabs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Nearest-lattice decode of clean x into (cab, slot), restricted to `cabs`."""
    mu_d = ((x[:, None, :D_MU] - world.mu[cabs][None]) ** 2).sum(-1)
    sg_d = ((x[:, None, D_MU:] - world.sigma[None]) ** 2).sum(-1)
    return cabs[mu_d.argmin(1)], sg_d.argmin(1)


def rebuild_residuals(world: World, x: np.ndarray, y: np.ndarray, cabs: np.ndarray) -> np.ndarray:
    """(N, N_LAWS) squared L2 between y and each law's rebuild of x."""
    cab, slot = decode_address(world, x, cabs)
    res = np.zeros((len(x), N_LAWS))
    for j in range(N_LAWS):
        law = np.full(len(x), j)
        new_cab, new_slot = apply_law(world, law, cab, slot)
        res[:, j] = ((y - lattice_x(world, new_cab, new_slot)) ** 2).sum(1)
    return res


def soft_targets(residuals: np.ndarray, temperature: float = TEMPERATURE) -> np.ndarray:
    z = -residuals / temperature
    z -= z.max(1, keepdims=True)
    p = np.exp(z)
    return (p / p.sum(1, keepdims=True)).astype(np.float32)


def mean_entropy(q: np.ndarray) -> float:
    return float(-(q * np.log(q + 1e-12)).sum(1).mean())


def teacher_argmax(world: World, x: np.ndarray, y: np.ndarray, cabs: np.ndarray) -> np.ndarray:
    """Oracle reader that sees the after. Not a query-only arm."""
    return rebuild_residuals(world, x, y, cabs).argmin(1)


__all__ = ["rebuild_residuals", "soft_targets", "teacher_argmax", "mean_entropy", "N_SLOTS"]
