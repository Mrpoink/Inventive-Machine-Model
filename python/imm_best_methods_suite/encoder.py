"""Factorized history encoder: decode μ first, then compare laws in the stripped σ residual.

Every function here reads past frames only. None of them take x_{t+1}.
"""

from __future__ import annotations

import numpy as np

from imm_best_methods_suite.world import HYPERNYM, SLOT_LAWS, World, apply_law

FEATURES_PER_STEP = 7


def decode_frames(frames: np.ndarray, world: World) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """frames (N, F, d) -> cabinet, slot, sigma residual per frame."""
    n, f, d = frames.shape
    flat = frames.reshape(n * f, d)
    d_mu = ((flat[:, None, :] - world.mu[None, :, :]) ** 2).sum(axis=-1)
    c_hat = d_mu.argmin(axis=1)
    residual = flat - world.mu[c_hat]
    d_sig = ((residual[:, None, :] - world.sigma[None, :, :]) ** 2).sum(axis=-1)
    s_hat = d_sig.argmin(axis=1)
    return c_hat.reshape(n, f), s_hat.reshape(n, f), residual.reshape(n, f, d)


def step_features(
    c_hat: np.ndarray,
    s_hat: np.ndarray,
    residual: np.ndarray,
    tau: int,
    world: World,
    radius: float,
) -> np.ndarray:
    """Seven numbers for the step from frame tau to frame tau + 1.

    Columns 0-3: slot-law distance in sigma space, one per slot law.
    Column 4: hypernym distance (the slot should not move).
    Column 5: mu stayed. Column 6: mu moved to the frozen successor.
    """
    c0, s0, r0 = c_hat[:, tau], s_hat[:, tau], residual[:, tau]
    c1, r1 = c_hat[:, tau + 1], residual[:, tau + 1]
    out = np.zeros((len(c0), FEATURES_PER_STEP), dtype=np.float64)
    for col, law in enumerate(SLOT_LAWS):
        _, s_pred = apply_law(c0, s0, np.full_like(c0, law), world)
        out[:, col] = np.linalg.norm(r1 - world.sigma[s_pred], axis=1) / radius
    out[:, 4] = np.linalg.norm(r1 - r0, axis=1) / radius
    out[:, 5] = (c1 == c0).astype(np.float64)
    c_pred, _ = apply_law(c0, s0, np.full_like(c0, HYPERNYM), world)
    out[:, 6] = (c1 == c_pred).astype(np.float64)
    return out


def encode_history(history: np.ndarray, world: World, n_steps: int, radius: float) -> np.ndarray:
    """history (N, 3, d) = x_{t-2}, x_{t-1}, x_t. Uses the last n_steps steps."""
    if history.ndim != 3 or history.shape[1] != 3:
        raise RuntimeError("history must hold exactly x_{t-2}, x_{t-1}, x_t")
    if n_steps not in (1, 2):
        raise RuntimeError("n_steps must be 1 or 2")
    c_hat, s_hat, residual = decode_frames(history, world)
    blocks = [
        step_features(c_hat, s_hat, residual, tau, world, radius)
        for tau in range(2 - n_steps, 2)
    ]
    return np.concatenate(blocks, axis=1)


def closed_form_choice(features: np.ndarray, n_steps: int, tol: float = 1e-6) -> np.ndarray:
    """Lowest-index law that fits every past step exactly; else the smallest total distance."""
    blocks = features.reshape(len(features), n_steps, FEATURES_PER_STEP)
    dist = np.zeros((len(features), 5), dtype=np.float64)
    ok = np.ones((len(features), 5), dtype=bool)
    for step in range(n_steps):
        block = blocks[:, step]
        dist[:, :4] += block[:, :4]
        dist[:, 4] += block[:, 4]
        ok[:, :4] &= (block[:, :4] < tol) & (block[:, 5:6] > 0.5)
        ok[:, 4] &= (block[:, 4] < tol) & (block[:, 6] > 0.5)
    exact_any = ok.any(axis=1)
    first_ok = ok.argmax(axis=1)
    nearest = dist.argmin(axis=1)
    return np.where(exact_any, first_ok, nearest).astype(np.int64)


def decode_rebuild_next(history: np.ndarray, k_hat: np.ndarray, world: World) -> np.ndarray:
    """Apply L_{k_hat} to the decoded x_t and rebuild the predicted x_{t+1}."""
    c_hat, s_hat, _ = decode_frames(history[:, 2:3], world)
    c_next, s_next = apply_law(c_hat[:, 0], s_hat[:, 0], k_hat, world)
    return world.mu[c_next] + world.sigma[s_next]
