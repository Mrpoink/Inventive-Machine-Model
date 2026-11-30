"""Rebuild-fit energies and a frozen factorized residual unroll.

These read the after frame. They are not query-only choosers.
"""

from __future__ import annotations

import numpy as np

from imm_best_methods_suite.encoder import decode_frames
from imm_best_methods_suite.world import LAW_NAMES, World, apply_law, embed


def law_energies(cabinets: np.ndarray, slots: np.ndarray, target: np.ndarray, world: World) -> np.ndarray:
    """Squared error of each law's rebuild against `target`. Shape (N, 5)."""
    n = len(cabinets)
    energies = np.empty((n, len(LAW_NAMES)), dtype=np.float64)
    for law in range(len(LAW_NAMES)):
        next_c, next_s = apply_law(cabinets, slots, np.full(n, law, dtype=np.int64), world)
        pred = embed(next_c, next_s, world)
        energies[:, law] = ((pred - target) ** 2).sum(axis=1)
    return energies


def lowest_energy(energies: np.ndarray) -> np.ndarray:
    """Argmin. Exact ties take the lowest law index, which is what argmin does."""
    return energies.argmin(axis=1).astype(np.int64)


def factorized_unroll_decode(frames: np.ndarray, world: World, iters: int, gain: float, radius: float) -> tuple[np.ndarray, np.ndarray]:
    """Hard factorized residual. No fit.

    Each pass picks the nearest cabinet, strips it, then picks the nearest slot in
    the residual. The next pass strips that slot and picks the cabinet again.
    `gain` multiplies the squared distances before the argmin. Any gain > 0 leaves
    the argmin unchanged. `radius` is the locked σ scale and is not a fitted knob.
    """
    if frames.ndim != 2:
        raise RuntimeError("unroll expects one frame per row")
    if float(gain) <= 0.0:
        raise RuntimeError("unroll gain must stay positive")
    if float(radius) <= 0.0:
        raise RuntimeError("sigma radius must stay positive")
    current = frames
    c_hat = np.zeros(frames.shape[0], dtype=np.int64)
    s_hat = np.zeros(frames.shape[0], dtype=np.int64)
    for _ in range(int(iters)):
        d_mu = float(gain) * ((current[:, None, :] - world.mu[None, :, :]) ** 2).sum(axis=-1)
        c_hat = d_mu.argmin(axis=1).astype(np.int64)
        residual = frames - world.mu[c_hat]
        d_sig = float(gain) * ((residual[:, None, :] - world.sigma[None, :, :]) ** 2).sum(axis=-1)
        s_hat = d_sig.argmin(axis=1).astype(np.int64)
        current = frames - world.sigma[s_hat]
    return c_hat, s_hat


def nearest_address(frames: np.ndarray, world: World) -> tuple[np.ndarray, np.ndarray]:
    c_hat, s_hat, _ = decode_frames(frames[:, None, :], world)
    return c_hat[:, 0], s_hat[:, 0]


def rollout_address(
    cabinets: np.ndarray, slots: np.ndarray, laws: np.ndarray, world: World, steps: int
) -> tuple[np.ndarray, np.ndarray]:
    c, s = cabinets, slots
    for _ in range(int(steps)):
        c, s = apply_law(c, s, laws, world)
    return c, s
