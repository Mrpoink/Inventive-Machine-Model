"""Attention logits over unlabeled motion, and the rebuild-fit baseline.

The query is the observed frame difference. It carries no mode bit and no
law name. Each key is the step one candidate law would take from the decoded
before-address. The logit is the mean negative squared Euclidean distance.
One frame has no step, so every law scores 0.

s(law | frames) is the fraction of decoded steps that law rebuilds. It is the
geometry-cue baseline. Argmax of either score breaks ties toward the lowest
law index.
"""

from __future__ import annotations

import numpy as np

from imm.geometry_world import apply_law, build_world, decode, rebuild

N_LAWS = 5


def law_orbit_frames(
    world: dict[str, object],
    c: np.ndarray,
    s: np.ndarray,
    k: np.ndarray,
    steps: int,
    n_slots: int,
) -> np.ndarray:
    """Frames of the hidden law's orbit. k chooses the step. It is not concatenated."""
    n_cab = int(world["n_cab"])
    frames = [rebuild(world, c, s)]
    cc, ss = c, s
    for _ in range(steps):
        cc, ss = apply_law(cc, ss, k, n_cab, n_slots)
        frames.append(rebuild(world, cc, ss))
    return np.stack(frames, axis=1)


def explained_step_scores(
    world: dict[str, object],
    frames: np.ndarray,
    n_slots: int,
) -> np.ndarray:
    """s(law | frames). One frame has no step, so every law scores 0."""
    if frames.ndim != 3:
        raise ValueError("frames must be (item, time, dim)")
    n, steps, _ = frames.shape
    if steps < 2:
        return np.zeros((n, N_LAWS), dtype=np.float64)
    n_cab = int(world["n_cab"])
    decoded_c = []
    decoded_s = []
    for t in range(steps):
        ct, st = decode(world, frames[:, t, :])
        decoded_c.append(ct)
        decoded_s.append(st)
    scores = np.zeros((n, N_LAWS), dtype=np.float64)
    n_edges = steps - 1
    for law in range(N_LAWS):
        hits = np.zeros(n, dtype=np.float64)
        kk = np.full(n, law, dtype=np.int64)
        for t in range(n_edges):
            ck, sk = apply_law(decoded_c[t], decoded_s[t], kk, n_cab, n_slots)
            hits += (ck == decoded_c[t + 1]) & (sk == decoded_s[t + 1])
        scores[:, law] = hits / n_edges
    return scores


def attended_step_scores(
    world: dict[str, object],
    frames: np.ndarray,
    n_slots: int,
) -> np.ndarray:
    """Mean negative squared distance from the observed step to each law's step.

    The observed step is frame[t+1] − frame[t]. The key for law ℓ is the
    displacement of ℓ from the decoded before-address, rebuilt on the lattice.
    No temperature, no 1/√d rescaling, and no mode channel. A single frame
    returns the zero row.
    """
    if frames.ndim != 3:
        raise ValueError("frames must be (item, time, dim)")
    n, steps, _ = frames.shape
    if steps < 2:
        return np.zeros((n, N_LAWS), dtype=np.float64)
    n_cab = int(world["n_cab"])
    totals = np.zeros((n, N_LAWS), dtype=np.float64)
    n_edges = steps - 1
    for t in range(n_edges):
        before = frames[:, t, :]
        observed = (frames[:, t + 1, :] - before).astype(np.float64)
        c_hat, s_hat = decode(world, before)
        base = rebuild(world, c_hat, s_hat).astype(np.float64)
        for law in range(N_LAWS):
            kk = np.full(n, law, dtype=np.int64)
            c2, s2 = apply_law(c_hat, s_hat, kk, n_cab, n_slots)
            key = rebuild(world, c2, s2).astype(np.float64) - base
            totals[:, law] += -((observed - key) ** 2).sum(axis=-1)
    return totals / n_edges


def score_margin_sum(scores: np.ndarray) -> float:
    """Sum of (best score − runner-up). Ties contribute 0."""
    if scores.ndim != 2 or scores.shape[1] < 2:
        raise ValueError("scores must be (item, law)")
    top1 = scores.max(axis=1)
    masked = np.array(scores, dtype=np.float64, copy=True)
    winner = scores.argmax(axis=1)
    masked[np.arange(len(scores)), winner] = -np.inf
    top2 = masked.max(axis=1)
    gap = top1 - top2
    gap[~np.isfinite(gap)] = 0.0
    return float(gap.sum())


def collision_count(scores: np.ndarray) -> int:
    """Items whose top score is shared by two or more laws."""
    top = scores.max(axis=1, keepdims=True)
    tied = np.abs(scores - top) <= 1e-8
    return int((tied.sum(axis=1) >= 2).sum())


def argmax_pick(scores: np.ndarray) -> np.ndarray:
    """Lowest law index wins a tie. np.argmax already does that."""
    return scores.argmax(axis=1).astype(np.int64)


def softmax_pick(scores: np.ndarray, rng: np.random.Generator, temperature: float = 1.0) -> np.ndarray:
    """One seeded draw from softmax(scores / temperature)."""
    if temperature <= 0.0:
        raise ValueError("temperature must be positive")
    z = scores / temperature
    z = z - z.max(axis=1, keepdims=True)
    prob = np.exp(z)
    prob /= prob.sum(axis=1, keepdims=True)
    cdf = np.cumsum(prob, axis=1)
    draw = rng.random(len(scores))
    return (draw[:, None] <= cdf).argmax(axis=1).astype(np.int64)


def algebra_checks(gates: dict[str, object]) -> None:
    """Identities that do not score a campaign seed. Fail closed if the world drifts."""
    n_slots = int(gates["n_slots"])
    world = build_world(0, gates)
    c = np.array([0, 0, 0], dtype=np.int64)
    s = np.array([1, 0, 4], dtype=np.int64)
    plus = np.zeros(3, dtype=np.int64)
    frames = law_orbit_frames(world, c, s, plus, 1, n_slots)
    explained = explained_step_scores(world, frames, n_slots)
    attended = attended_step_scores(world, frames, n_slots)
    if not np.allclose(explained[0], [1, 0, 0, 0, 0]):
        raise RuntimeError("plus1 step was not explained by plus1 alone")
    if argmax_pick(attended)[0] != 0 or attended[0, 0] != 0.0:
        raise RuntimeError("plus1 step was not the unique zero of the attention energy")
    if not np.all(attended[0, 1:] < 0.0):
        raise RuntimeError("a wrong law matched the plus1 step")
    stay = np.full(3, 3, dtype=np.int64)
    stay_frames = law_orbit_frames(world, c, s, stay, 1, n_slots)
    stay_explained = explained_step_scores(world, stay_frames, n_slots)
    stay_attended = attended_step_scores(world, stay_frames, n_slots)
    if stay_explained[0, 3] != 1.0 or stay_explained[0, 2] != 0.0:
        raise RuntimeError("stay on slot 1 collided with mirror")
    if stay_attended[0, 3] != 0.0 or not np.all(stay_attended[0, :3] < 0.0):
        raise RuntimeError("stay on slot 1 was not the unique attention zero")
    if stay_explained[1, 2] != 1.0 or stay_explained[1, 3] != 1.0:
        raise RuntimeError("mirror and stay failed to collide on slot 0")
    if stay_attended[1, 2] != 0.0 or stay_attended[1, 3] != 0.0:
        raise RuntimeError("attention broke the mirror/stay tie on slot 0")
    if argmax_pick(stay_attended)[1] != argmax_pick(stay_explained)[1]:
        raise RuntimeError("tie-break on slot 0 disagreed with the rebuild scorer")
    point = attended_step_scores(world, frames[:, :1, :], n_slots)
    point_s = explained_step_scores(world, frames[:, :1, :], n_slots)
    if point.shape != (3, N_LAWS) or not np.all(point == 0.0) or not np.all(point_s == 0.0):
        raise RuntimeError("a single frame must score every law at 0")
    orbit = law_orbit_frames(world, c, s, plus, 2, n_slots)
    if orbit.shape[1] != 3:
        raise RuntimeError("orbit frame count drifted")
    if not np.array_equal(argmax_pick(attended_step_scores(world, orbit, n_slots)), argmax_pick(explained_step_scores(world, orbit, n_slots))):
        raise RuntimeError("orbit attention and the rebuild scorer disagreed on the plus1 probe")
