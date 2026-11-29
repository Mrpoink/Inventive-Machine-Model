"""Query-side geometry scores. The law index is not an input feature.

s(law | frames) is the fraction of decoded steps that the candidate law
rebuilds. Prototype scores are a different function: negative squared
distance from a query displacement to that law's exemplar bank.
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


def public_frames(
    world: dict[str, object],
    c: np.ndarray,
    s: np.ndarray,
    offsets: list[int],
    n_slots: int,
) -> np.ndarray:
    """Same address under fixed slot offsets. The hidden law is not used."""
    frames = [rebuild(world, c, (s + int(off)) % n_slots) for off in offsets]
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


def build_prototypes(world: dict[str, object], n_slots: int) -> np.ndarray:
    """One displacement exemplar per law per slot, from cabinet 0 only.

    Shape (law, slot, dim). The vector is y − x. It has no law-id channel.
    """
    n_cab = int(world["n_cab"])
    slots = np.arange(n_slots, dtype=np.int64)
    c0 = np.zeros(n_slots, dtype=np.int64)
    banks = []
    x = rebuild(world, c0, slots)
    for law in range(N_LAWS):
        kk = np.full(n_slots, law, dtype=np.int64)
        c2, s2 = apply_law(c0, slots, kk, n_cab, n_slots)
        banks.append(rebuild(world, c2, s2) - x)
    return np.stack(banks, axis=0).astype(np.float64)


def displacement(
    world: dict[str, object],
    c: np.ndarray,
    s: np.ndarray,
    k: np.ndarray,
    n_slots: int,
) -> np.ndarray:
    """Unlabeled one-step displacement. k generates y. It is not a column of the vector."""
    n_cab = int(world["n_cab"])
    x = rebuild(world, c, s)
    c2, s2 = apply_law(c, s, k, n_cab, n_slots)
    return (rebuild(world, c2, s2) - x).astype(np.float64)


def prototype_scores(disp: np.ndarray, prototypes: np.ndarray) -> np.ndarray:
    """Negative squared distance to the nearest exemplar of each law."""
    if prototypes.shape[0] != N_LAWS:
        raise ValueError("prototype bank must have one group per law")
    if disp.shape[1] != prototypes.shape[2]:
        raise ValueError("query and exemplar width differ")
    scores = np.empty((len(disp), N_LAWS), dtype=np.float64)
    for law in range(N_LAWS):
        delta = disp[:, None, :] - prototypes[law][None, :, :]
        scores[:, law] = -(delta ** 2).sum(axis=-1).min(axis=1)
    return scores


def _decode_steps(
    world: dict[str, object],
    frames: np.ndarray,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    decoded_c = []
    decoded_s = []
    for t in range(frames.shape[1]):
        ct, st = decode(world, frames[:, t, :])
        decoded_c.append(ct)
        decoded_s.append(st)
    return decoded_c, decoded_s


def sequence_features(
    world: dict[str, object],
    frames: np.ndarray,
    n_slots: int,
) -> np.ndarray:
    """Eight address-summary features of an observed frame list.

    Translations (plus1, plus3, stay, hypernym) land on a point in this
    space. Mirror does not: its slot step depends on the start slot.
    A single frame has no step and yields the zero vector.
    """
    n = frames.shape[0]
    width = 8
    if frames.shape[1] < 2:
        return np.zeros((n, width), dtype=np.float64)
    decoded_c, decoded_s = _decode_steps(world, frames)
    n_edges = frames.shape[1] - 1
    slot_norm = []
    cab_step = []
    cos_step = []
    sin_step = []
    cab_fixed = []
    slot_fixed = []
    mirror_rel = []
    for t in range(n_edges):
        raw = (decoded_s[t + 1] - decoded_s[t]) % n_slots
        signed = raw.astype(np.float64)
        signed = np.where(signed >= (n_slots / 2.0), signed - n_slots, signed)
        slot_norm.append(signed / (n_slots / 2.0))
        cab = ((decoded_c[t + 1] - decoded_c[t]) % int(world["n_cab"])).astype(np.float64)
        cab_step.append(cab)
        angle = 2.0 * np.pi * signed / n_slots
        cos_step.append(np.cos(angle))
        sin_step.append(np.sin(angle))
        cab_fixed.append((decoded_c[t + 1] == decoded_c[t]).astype(np.float64))
        slot_fixed.append((decoded_s[t + 1] == decoded_s[t]).astype(np.float64))
        mirror_rel.append((((decoded_s[t + 1] + decoded_s[t]) % n_slots) == 0).astype(np.float64))
    start = decoded_s[0]
    later = [decoded_s[t] == start for t in range(1, frames.shape[1])]
    return_frac = np.mean(np.stack(later, axis=1), axis=1)
    cols = [
        np.mean(np.stack(slot_norm, axis=1), axis=1),
        np.mean(np.stack(cab_step, axis=1), axis=1),
        np.mean(np.stack(cos_step, axis=1), axis=1),
        np.mean(np.stack(sin_step, axis=1), axis=1),
        np.mean(np.stack(cab_fixed, axis=1), axis=1),
        np.mean(np.stack(slot_fixed, axis=1), axis=1),
        np.mean(np.stack(mirror_rel, axis=1), axis=1),
        return_frac,
    ]
    feats = np.stack(cols, axis=1)
    if feats.shape[1] != width:
        raise RuntimeError("sequence feature width drifted")
    return feats.astype(np.float64)


def orbit_periods(
    c: np.ndarray,
    s: np.ndarray,
    law: int,
    n_cab: int,
    n_slots: int,
) -> np.ndarray:
    limit = n_cab * n_slots
    cc = np.array(c, dtype=np.int64, copy=True)
    ss = np.array(s, dtype=np.int64, copy=True)
    period = np.zeros(len(c), dtype=np.int64)
    alive = np.ones(len(c), dtype=bool)
    kk = np.full(len(c), law, dtype=np.int64)
    for step in range(1, limit + 1):
        if not np.any(alive):
            break
        cc, ss = apply_law(cc, ss, kk, n_cab, n_slots)
        back = alive & (cc == c) & (ss == s)
        period[back] = step
        alive[back] = False
    if np.any(alive):
        raise RuntimeError("law orbit did not close")
    return period


def point_invariant_features(
    world: dict[str, object],
    x: np.ndarray,
    n_slots: int,
) -> np.ndarray:
    """Repair-style features of one point. They do not read the hidden law.

    Width is 2 residuals + 5 laws × (fixed, period, displacement, μ moved, σ moved).
    """
    mu = world["mu"]
    sigma = world["sigma"]
    if not isinstance(mu, np.ndarray) or not isinstance(sigma, np.ndarray):
        raise TypeError("world banks must be arrays")
    n_cab = int(world["n_cab"])
    c, s = decode(world, x)
    d_mu = mu.shape[1]
    mu_resid = np.linalg.norm(x[:, :d_mu] - mu[c], axis=1, keepdims=True)
    sig_resid = np.linalg.norm(x[:, d_mu:] - sigma[s], axis=1, keepdims=True)
    cols: list[np.ndarray] = [mu_resid, sig_resid]
    for law in range(N_LAWS):
        kk = np.full(len(c), law, dtype=np.int64)
        ck, sk = apply_law(c, s, kk, n_cab, n_slots)
        fixed = ((ck == c) & (sk == s)).astype(np.float64)[:, None]
        period = orbit_periods(c, s, law, n_cab, n_slots).astype(np.float64)[:, None]
        disp = np.linalg.norm(rebuild(world, ck, sk) - x, axis=1, keepdims=True)
        mu_moved = (ck != c).astype(np.float64)[:, None]
        sig_moved = (sk != s).astype(np.float64)[:, None]
        cols.extend((fixed, period, disp, mu_moved, sig_moved))
    feats = np.concatenate(cols, axis=1)
    if feats.shape[1] != 27:
        raise RuntimeError(f"point-invariant width {feats.shape[1]} != 27")
    return np.ascontiguousarray(feats, dtype=np.float64)


def fit_ridge(x: np.ndarray, k: np.ndarray, lam: float) -> np.ndarray:
    """Linear map from features to a one-hot law, with a bias column. Shape (p+1, laws)."""
    n_laws = N_LAWS
    design = np.concatenate([x, np.ones((len(x), 1), dtype=np.float64)], axis=1)
    target = np.zeros((len(k), n_laws), dtype=np.float64)
    target[np.arange(len(k)), k.astype(np.int64)] = 1.0
    gram = design.T @ design + lam * np.eye(design.shape[1])
    return np.linalg.solve(gram, design.T @ target)


def apply_ridge(x: np.ndarray, weight: np.ndarray) -> np.ndarray:
    design = np.concatenate([x, np.ones((len(x), 1), dtype=np.float64)], axis=1)
    return design @ weight


def algebra_checks(gates: dict[str, object]) -> None:
    """Identities that do not depend on a scored seed. Fail closed if the world drifts."""
    n_slots = int(gates["n_slots"])
    world = build_world(0, gates)
    c = np.array([0, 0, 0], dtype=np.int64)
    s = np.array([1, 0, 4], dtype=np.int64)
    plus = np.zeros(3, dtype=np.int64)
    frames = law_orbit_frames(world, c, s, plus, 1, n_slots)
    scores = explained_step_scores(world, frames, n_slots)
    if not np.allclose(scores[0], [1, 0, 0, 0, 0]):
        raise RuntimeError("plus1 step was not explained by plus1 alone")
    stay = np.full(3, 3, dtype=np.int64)
    stay_scores = explained_step_scores(world, law_orbit_frames(world, c, s, stay, 1, n_slots), n_slots)
    if stay_scores[0, 3] != 1.0 or stay_scores[0, 2] != 0.0:
        raise RuntimeError("stay on slot 1 collided with mirror")
    if stay_scores[1, 2] != 1.0 or stay_scores[1, 3] != 1.0:
        raise RuntimeError("mirror and stay failed to collide on slot 0")
    point = explained_step_scores(world, frames[:, :1, :], n_slots)
    if point.shape != (3, N_LAWS) or not np.all(point == 0.0):
        raise RuntimeError("a single frame must score every law at 0")
    prototypes = build_prototypes(world, n_slots)
    x_dim = int(gates["d_mu"]) + int(gates["d_slot"])
    if prototypes.shape != (N_LAWS, n_slots, x_dim):
        raise RuntimeError("prototype bank shape drifted")
    feats = sequence_features(world, law_orbit_frames(world, c, s, plus, 2, n_slots), n_slots)
    if feats.shape != (3, int(gates["sequence_feature_dim"])):
        raise RuntimeError("sequence feature width drifted")
    point_feats = point_invariant_features(world, rebuild(world, c, s), n_slots)
    if point_feats.shape[1] != int(gates["point_feature_dim"]):
        raise RuntimeError("point feature width drifted")
    offsets = [int(v) for v in gates["public_slot_offsets"]]  # type: ignore[union-attr]
    left = public_frames(world, c, s, offsets, n_slots)
    right = public_frames(world, c, s, offsets, n_slots)
    if not np.array_equal(left, right):
        raise RuntimeError("public views are not a function of the address alone")
