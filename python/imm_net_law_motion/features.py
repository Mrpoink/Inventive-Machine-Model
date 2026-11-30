"""Net displacement features, and the factorized path they are compared with.

Net features read two frames: the start and the frame horizon steps later.
They do not read the frames in between and they do not read the future.
"""

from __future__ import annotations

import numpy as np

from imm_net_law_motion.world import HYPERNYM, SLOT_LAWS, World, apply_law, roll_law

FEATURES_PER_STEP = 7
NET_FEATURE_NAMES = (
    "signed_slot_delta",
    "chord",
    "sigma_plane_u",
    "sigma_plane_v",
    "cabinet_changed",
)


def decode(frames: np.ndarray, world: World) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Nearest cabinet, then nearest sigma in the residual.

    frames is (N, d) or (N, F, d). Returns cabinets, slots, residuals.
    """
    single = frames.ndim == 2
    if single:
        frames = frames[:, None, :]
    n, n_frames, width = frames.shape
    flat = np.asarray(frames, dtype=np.float64).reshape(n * n_frames, width)
    d_mu = ((flat[:, None, :] - world.mu[None, :, :]) ** 2).sum(axis=-1)
    c_hat = d_mu.argmin(axis=1)
    residual = flat - world.mu[c_hat]
    d_sig = ((residual[:, None, :] - world.sigma[None, :, :]) ** 2).sum(axis=-1)
    s_hat = d_sig.argmin(axis=1)
    cabinets = c_hat.reshape(n, n_frames)
    slots = s_hat.reshape(n, n_frames)
    resid = residual.reshape(n, n_frames, width)
    if single:
        return cabinets[:, 0], slots[:, 0], resid[:, 0]
    return cabinets, slots, resid


def plane_basis(world: World) -> np.ndarray:
    """Orthonormal (d, 2) basis of the frozen sigma bank. Signs come from the SVD."""
    _, _, vt = np.linalg.svd(np.asarray(world.sigma, dtype=np.float64), full_matrices=False)
    return np.ascontiguousarray(vt[:2].T)


def signed_slot_delta(s0: np.ndarray, s1: np.ndarray, n_slots: int) -> np.ndarray:
    """Circular step centered on the ring, divided by half the ring. Range [-1, 1)."""
    half = n_slots // 2
    d = np.mod(np.asarray(s1, dtype=np.int64) - np.asarray(s0, dtype=np.int64), n_slots)
    return (np.mod(d + half, n_slots) - half) / half


def net_features(x0: np.ndarray, x_h: np.ndarray, world: World, radius: float) -> np.ndarray:
    """Five numbers from after − before. Column order is NET_FEATURE_NAMES."""
    c0, s0, r0 = decode(x0, world)
    c_h, s_h, r_h = decode(x_h, world)
    delta = r_h - r0
    chord = np.linalg.norm(delta, axis=1) / (2.0 * radius)
    plane = delta @ plane_basis(world) / radius
    out = np.column_stack(
        [
            signed_slot_delta(s0, s_h, world.sigma.shape[0]),
            chord,
            plane[:, 0],
            plane[:, 1],
            (c_h != c0).astype(np.float64),
        ]
    )
    return np.ascontiguousarray(out, dtype=np.float64)


def sigma_only_features(features: np.ndarray) -> np.ndarray:
    """Plane coordinates of the sigma displacement, plus the cabinet bit."""
    return np.ascontiguousarray(features[:, [2, 3, 4]])


def scalar_features(features: np.ndarray) -> np.ndarray:
    """Signed slot step, chord length, and the cabinet bit. No plane coordinates."""
    return np.ascontiguousarray(features[:, [0, 1, 4]])


def template_scores(
    x0: np.ndarray, x_h: np.ndarray, world: World, radius: float, horizon: int
) -> np.ndarray:
    """Negative error of each law's own horizon-step landing against the observed end.

    Slot error is the sigma residual in units of the radius. A cabinet miss adds 1.
    The true law scores 0 when the decoded end is that law's net address.
    """
    c0, s0, _ = decode(x0, world)
    c_h, s_h, r_h = decode(x_h, world)
    n_laws = len(SLOT_LAWS) + 1
    scores = np.zeros((len(c0), n_laws), dtype=np.float64)
    for law in range(n_laws):
        c_pred, s_pred = roll_law(c0, s0, np.full(len(c0), law, dtype=np.int64), world, horizon)
        slot_err = np.linalg.norm(r_h - world.sigma[s_pred], axis=1) / radius
        cab_err = (c_pred != c_h).astype(np.float64)
        scores[:, law] = -(slot_err + cab_err)
    return scores


def collision_mask(
    cabinets: np.ndarray, slots: np.ndarray, labels: np.ndarray, world: World, horizon: int
) -> np.ndarray:
    """True when some other law lands on the same address after `horizon` steps."""
    n_laws = len(SLOT_LAWS) + 1
    ends = []
    for law in range(n_laws):
        c_end, s_end = roll_law(
            cabinets, slots, np.full(len(cabinets), law, dtype=np.int64), world, horizon
        )
        ends.append((c_end, s_end))
    true_c, true_s = roll_law(cabinets, slots, labels, world, horizon)
    shared = np.zeros(len(cabinets), dtype=np.int64)
    for c_end, s_end in ends:
        shared += ((c_end == true_c) & (s_end == true_s)).astype(np.int64)
    return shared > 1


def step_features(
    c_hat: np.ndarray,
    s_hat: np.ndarray,
    residual: np.ndarray,
    tau: int,
    world: World,
    radius: float,
) -> np.ndarray:
    """Seven numbers for one observed step. Same comparison the history reader uses."""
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


def path_features(history: np.ndarray, world: World, radius: float) -> np.ndarray:
    """history (N, H+1, d) from the start through the current frame. Every step is kept."""
    if history.ndim != 3 or history.shape[1] < 2:
        raise RuntimeError("path history needs at least one step")
    c_hat, s_hat, residual = decode(history, world)
    n_steps = history.shape[1] - 1
    blocks = [step_features(c_hat, s_hat, residual, tau, world, radius) for tau in range(n_steps)]
    return np.concatenate(blocks, axis=1)


def exact_law_mask(features: np.ndarray, n_steps: int, tol: float = 1e-6) -> np.ndarray:
    """Boolean (N, 5): the law reproduces every observed step's address."""
    blocks = features.reshape(len(features), n_steps, FEATURES_PER_STEP)
    ok = np.ones((len(features), 5), dtype=bool)
    for j in range(n_steps):
        block = blocks[:, j]
        ok[:, :4] &= (block[:, :4] < tol) & (block[:, 5:6] > 0.5)
        ok[:, 4] &= (block[:, 4] < tol) & (block[:, 6] > 0.5)
    return ok


def closed_form_choice(features: np.ndarray, n_steps: int, tol: float = 1e-6) -> np.ndarray:
    """Lowest-index law that fits every step exactly; otherwise the smallest total distance."""
    blocks = features.reshape(len(features), n_steps, FEATURES_PER_STEP)
    dist = np.zeros((len(features), 5), dtype=np.float64)
    for j in range(n_steps):
        block = blocks[:, j]
        dist[:, :4] += block[:, :4]
        dist[:, 4] += block[:, 4]
    ok = exact_law_mask(features, n_steps, tol)
    exact_any = ok.any(axis=1)
    first_ok = ok.argmax(axis=1)
    nearest = dist.argmin(axis=1)
    return np.where(exact_any, first_ok, nearest).astype(np.int64)
