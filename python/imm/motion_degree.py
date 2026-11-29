"""Continuous degree of an unlabeled step, and the discrete rebuild baseline.

The degree does not receive the law index. A law's canonical degree is the
mean of that degree on cabinet 0. The soft score is the negative squared
error against those five numbers. Softmax and argmax read the same array.
"""

from __future__ import annotations

import numpy as np

from imm.motion_world import apply_law, build_world, decode, rebuild, signed_delta

N_LAWS = 5
STAY = 3
MIRROR = 2
HYPERNYM = 4


def law_orbit_frames(
    world: dict[str, object],
    c: np.ndarray,
    s: np.ndarray,
    k: np.ndarray,
    steps: int,
    n_slots: int,
) -> np.ndarray:
    """Frames of the hidden law's orbit. k chooses the step. It is not a column."""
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
    """Fraction of decoded steps the candidate law rebuilds. One frame scores 0."""
    if frames.ndim != 3:
        raise ValueError("frames must be (item, time, dim)")
    n, steps, _ = frames.shape
    if steps < 2:
        return np.zeros((n, N_LAWS), dtype=np.float64)
    n_cab = int(world["n_cab"])
    decoded_c: list[np.ndarray] = []
    decoded_s: list[np.ndarray] = []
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


def degrees_from_frames(
    world: dict[str, object],
    frames: np.ndarray,
    n_slots: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Scalar chord and signed (slot / half-ring, cabinet) degree.

    Both are means over decoded edges. A single frame has no step: both are 0.
    The law index is not an argument.
    """
    if frames.ndim != 3:
        raise ValueError("frames must be (item, time, dim)")
    n, steps, _ = frames.shape
    if steps < 2:
        return np.zeros(n, dtype=np.float64), np.zeros((n, 2), dtype=np.float64)
    n_cab = int(world["n_cab"])
    half = n_slots / 2.0
    chords: list[np.ndarray] = []
    slot_steps: list[np.ndarray] = []
    cab_steps: list[np.ndarray] = []
    prev_c, prev_s = decode(world, frames[:, 0, :])
    for t in range(1, steps):
        nxt_c, nxt_s = decode(world, frames[:, t, :])
        x0 = rebuild(world, prev_c, prev_s).astype(np.float64)
        x1 = rebuild(world, nxt_c, nxt_s).astype(np.float64)
        chords.append(np.linalg.norm(x1 - x0, axis=1))
        slot_steps.append(signed_delta(nxt_s, prev_s, n_slots) / half)
        cab_steps.append(signed_delta(nxt_c, prev_c, n_cab))
        prev_c, prev_s = nxt_c, nxt_s
    scalar = np.mean(np.stack(chords, axis=1), axis=1)
    signed = np.stack(
        (
            np.mean(np.stack(slot_steps, axis=1), axis=1),
            np.mean(np.stack(cab_steps, axis=1), axis=1),
        ),
        axis=1,
    )
    return scalar.astype(np.float64), signed.astype(np.float64)


def canonical_degrees(
    world: dict[str, object],
    n_slots: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Mean degree of each law on cabinet 0, over every slot. Not fit on k."""
    slots = np.arange(n_slots, dtype=np.int64)
    c0 = np.zeros(n_slots, dtype=np.int64)
    scalar = np.zeros(N_LAWS, dtype=np.float64)
    signed = np.zeros((N_LAWS, 2), dtype=np.float64)
    for law in range(N_LAWS):
        kk = np.full(n_slots, law, dtype=np.int64)
        frames = law_orbit_frames(world, c0, slots, kk, 1, n_slots)
        observed_s, observed_v = degrees_from_frames(world, frames, n_slots)
        scalar[law] = float(observed_s.mean())
        signed[law] = observed_v.mean(axis=0)
    return scalar, signed


def neg_sq_scores(observed: np.ndarray, canonical: np.ndarray) -> np.ndarray:
    """Negative squared error. Scalar observed is (item,); signed is (item, 2)."""
    if observed.ndim == 1:
        if canonical.ndim != 1 or canonical.shape[0] != N_LAWS:
            raise ValueError("scalar canonical must be one degree per law")
        return -((observed[:, None] - canonical[None, :]) ** 2)
    if observed.ndim == 2 and canonical.ndim == 2:
        if observed.shape[1] != canonical.shape[1] or canonical.shape[0] != N_LAWS:
            raise ValueError("signed degree width drifted")
        delta = observed[:, None, :] - canonical[None, :, :]
        return -(delta**2).sum(axis=-1)
    raise ValueError("unhandled degree rank")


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


def softmax_pick(
    scores: np.ndarray,
    rng: np.random.Generator,
    temperature: float = 1.0,
) -> np.ndarray:
    """One seeded draw from softmax(scores / temperature). Not a second signal."""
    if temperature <= 0.0:
        raise ValueError("temperature must be positive")
    z = scores / temperature
    z = z - z.max(axis=1, keepdims=True)
    prob = np.exp(z)
    prob /= prob.sum(axis=1, keepdims=True)
    cdf = np.cumsum(prob, axis=1)
    draw = rng.random(len(scores))
    return (draw[:, None] <= cdf).argmax(axis=1).astype(np.int64)


def degree_mae(observed: np.ndarray, canonical: np.ndarray, k: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-item absolute error against the true law, and against the mean canonical."""
    kk = k.astype(np.int64)
    if observed.ndim == 1:
        err = np.abs(observed - canonical[kk])
        null = np.abs(observed - float(canonical.mean()))
        return err, null
    if observed.ndim == 2:
        err = np.linalg.norm(observed - canonical[kk], axis=1)
        null = np.linalg.norm(observed - canonical.mean(axis=0), axis=1)
        return err, null
    raise ValueError("unhandled degree rank")


def algebra_checks(gates: dict[str, object]) -> None:
    """Identities of the definition. They do not score seeds 0–3 or seed 7."""
    if int(gates["n_laws"]) != N_LAWS:
        raise RuntimeError("law count drifted")
    n_slots = int(gates["n_slots"])
    world = build_world(0, gates)
    mu = world["mu"]
    if not isinstance(mu, np.ndarray):
        raise TypeError("μ missing")
    if mu.shape[1] != int(gates["d_mu"]):
        raise RuntimeError("μ width drifted")
    scalar, signed = canonical_degrees(world, n_slots)
    scale = float(gates["slot_scale"])
    plus1 = 2.0 * scale * np.sin(np.pi / n_slots)
    plus3 = 2.0 * scale * np.sin(3.0 * np.pi / n_slots)
    if abs(scalar[0] - plus1) > 1e-4 or abs(scalar[1] - plus3) > 1e-4:
        raise RuntimeError("translation chords drifted")
    if abs(scalar[STAY]) > 1e-6:
        raise RuntimeError("stay degree is not 0")
    if abs(scalar[HYPERNYM] - np.sqrt(2.0)) > 1e-4:
        raise RuntimeError("hypernym chord is not one cabinet step")
    if min(abs(scalar[MIRROR] - scalar[0]), abs(scalar[MIRROR] - scalar[1]), abs(scalar[MIRROR] - scalar[STAY])) < 1e-3:
        raise RuntimeError("mirror canonical collapsed onto a translation")
    half = n_slots / 2.0
    if abs(signed[MIRROR, 0] * half - (-1.0)) > 1e-6:
        raise RuntimeError("mirror mean signed slot step drifted")
    if abs(signed[0, 0] * half - 1.0) > 1e-6 or abs(signed[1, 0] * half - 3.0) > 1e-6:
        raise RuntimeError("translation signed degree drifted")
    if abs(signed[STAY, 0]) > 1e-8 or abs(signed[STAY, 1]) > 1e-8:
        raise RuntimeError("stay signed degree is not the origin")
    if abs(signed[HYPERNYM, 1] - 1.0) > 1e-8 or abs(signed[HYPERNYM, 0]) > 1e-8:
        raise RuntimeError("hypernym signed degree drifted")
    if abs(signed[MIRROR, 0]) < 1e-3:
        raise RuntimeError("mirror signed canonical collapsed onto stay")

    c = np.array([0, 0, 5], dtype=np.int64)
    s = np.array([1, 0, 4], dtype=np.int64)
    plus = np.zeros(3, dtype=np.int64)
    frames = law_orbit_frames(world, c, s, plus, 1, n_slots)
    explained = explained_step_scores(world, frames, n_slots)
    if not np.allclose(explained[0], [1, 0, 0, 0, 0]):
        raise RuntimeError("plus1 step was not explained by plus1 alone")
    point_s, point_v = degrees_from_frames(world, frames[:, :1, :], n_slots)
    if point_s.shape != (3,) or not np.all(point_s == 0.0) or not np.all(point_v == 0.0):
        raise RuntimeError("a single frame must have degree 0")
    zero_scalar = neg_sq_scores(np.zeros(1), scalar)
    zero_signed = neg_sq_scores(np.zeros((1, 2)), signed)
    if int(zero_scalar.argmax()) != STAY or int(zero_signed.argmax()) != STAY:
        raise RuntimeError("zero degree did not snap to stay")

    plus_s, _plus_v = degrees_from_frames(world, frames[:1], n_slots)
    if int(neg_sq_scores(plus_s, scalar).argmax()) != 0:
        raise RuntimeError("plus1 degree did not snap to plus1")
    mirror_k = np.full(1, MIRROR, dtype=np.int64)
    mirror_frames = law_orbit_frames(world, np.zeros(1, dtype=np.int64), np.zeros(1, dtype=np.int64), mirror_k, 1, n_slots)
    mirror_s, mirror_v = degrees_from_frames(world, mirror_frames, n_slots)
    if int(neg_sq_scores(mirror_s, scalar).argmax()) != STAY:
        raise RuntimeError("mirror on slot 0 must share stay's chord")
    if int(neg_sq_scores(mirror_v, signed).argmax()) != STAY:
        raise RuntimeError("mirror on slot 0 must share stay's signed origin")
    stay_frames = law_orbit_frames(
        world,
        np.zeros(1, dtype=np.int64),
        np.zeros(1, dtype=np.int64),
        np.full(1, STAY, dtype=np.int64),
        1,
        n_slots,
    )
    stay_explained = explained_step_scores(world, stay_frames, n_slots)
    if stay_explained[0, STAY] != 1.0 or stay_explained[0, MIRROR] != 1.0:
        raise RuntimeError("discrete rebuild lost the mirror/stay tie on slot 0")
    width = int(gates["d_mu"]) + int(gates["d_slot"])
    if frames.shape[-1] != width:
        raise RuntimeError("frame width drifted")
