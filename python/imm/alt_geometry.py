"""Address laws for rotate, scale, axis-swap, and a thickened plus bank.

x = [μ_c ; σ_s]. Cabinets are orthonormal. Slots lie on a circle in the
first two slot coordinates. A law is applied to the decoded lattice point.
μ and σ are inputs. This module does not update them and does not read k.
"""

from __future__ import annotations

import hashlib
from typing import Any, Callable

import numpy as np

LawFn = Callable[[dict[str, Any], np.ndarray, np.ndarray], np.ndarray]
MatchMode = str

MATCH_TOL = 1e-4

GEO_ISO = ("rot90", "rot180", "rot270", "axis_swap")
ARITH_ISO = (
    "plus1",
    "plus2",
    "plus3",
    "plus4",
    "plus5",
    "plus6",
    "plus7",
    "mirror",
)
BASE_ISO = ("plus1", "plus3", "mirror")
PLUS_FAMILY = ("plus1", "plus2", "plus3", "plus4", "plus5", "plus6", "plus7")
POINT_FEATURE_STEMS = (
    "mu_residual",
    "sigma_residual",
    "per_law_fixed",
    "per_law_displacement",
    "per_law_slot_moved",
    "per_law_cabinet_moved",
)

# Slot pairs where two laws emit the same vector, or the same next address.
# Pair order is increasing law index. These are definitions, not seed results.
KNOWN_TIES: dict[str, tuple[tuple[str, str, tuple[int, ...]], ...]] = {
    "geo_vector": (
        ("rot90", "axis_swap", (0, 8)),
        ("rot180", "axis_swap", (6, 14)),
        ("rot270", "axis_swap", (4, 12)),
    ),
    "geo_address": (
        ("rot90", "axis_swap", (0, 8)),
        ("rot180", "axis_swap", (6, 14)),
        ("rot270", "axis_swap", (4, 12)),
        ("radius2", "radius_half", tuple(range(16))),
        ("radius2", "axis_swap", (2, 10)),
        ("radius_half", "axis_swap", (2, 10)),
    ),
    "arith_address": (
        ("plus2", "mirror", (7, 15)),
        ("plus4", "mirror", (6, 14)),
        ("plus6", "mirror", (5, 13)),
        ("mirror", "stay", (0, 8)),
    ),
    "original_address": (("mirror", "stay", (0, 8)),),
}


def sha_array(arr: np.ndarray) -> str:
    raw = np.ascontiguousarray(arr)
    return hashlib.sha256(raw.tobytes()).hexdigest()


def build_world(seed: int, gates: dict[str, Any]) -> dict[str, Any]:
    """Frozen μ/σ bank. Callers keep seed 100 out of the scored set."""
    rng = np.random.default_rng(int(seed))
    n_train = int(gates["n_train_cab"])
    n_held = int(gates["n_held_cab"])
    n = n_train + n_held
    d_mu = int(gates["d_mu"])
    if n > d_mu:
        raise ValueError("cabinets must fit in an orthogonal μ bank")
    raw = rng.normal(size=(d_mu, n))
    q, r = np.linalg.qr(raw)
    signs = np.sign(np.diag(r)[:n])
    signs = np.where(signs == 0.0, 1.0, signs)
    mu = np.ascontiguousarray((q[:, :n] * signs).T, dtype=np.float32)
    n_slots = int(gates["n_slots"])
    d_slot = int(gates["d_slot"])
    sigma = np.zeros((n_slots, d_slot), dtype=np.float32)
    ang = 2.0 * np.pi * np.arange(n_slots) / n_slots
    scale = np.float32(gates["slot_scale"])
    sigma[:, 0] = scale * np.cos(ang).astype(np.float32)
    sigma[:, 1] = scale * np.sin(ang).astype(np.float32)
    return {
        "mu": mu,
        "sigma": sigma,
        "train_c": np.arange(0, n_train, dtype=np.int64),
        "held_c": np.arange(n_train, n, dtype=np.int64),
        "n_cab": n,
        "seed": int(seed),
    }


def rebuild(world: dict[str, Any], c: np.ndarray, s: np.ndarray) -> np.ndarray:
    mu = world["mu"]
    sigma = world["sigma"]
    return np.concatenate((mu[c], sigma[s]), axis=-1).astype(np.float32)


def nearest(block: np.ndarray, bank: np.ndarray) -> np.ndarray:
    dist = ((block[:, None, :] - bank[None, :, :]) ** 2).sum(axis=-1)
    return dist.argmin(axis=-1).astype(np.int64)


def decode(world: dict[str, Any], x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mu = world["mu"]
    d_mu = mu.shape[1]
    return nearest(x[:, :d_mu], mu), nearest(x[:, d_mu:], world["sigma"])


def _rot90(world: dict[str, Any], c: np.ndarray, s: np.ndarray) -> np.ndarray:
    """Quarter turn of the slot plane. On the 16-gon this is slot + 4."""
    sig = np.array(world["sigma"][s], copy=True)
    x = sig[:, 0].copy()
    y = sig[:, 1].copy()
    sig[:, 0] = -y
    sig[:, 1] = x
    return np.concatenate((world["mu"][c], sig), axis=-1).astype(np.float32)


def _rot180(world: dict[str, Any], c: np.ndarray, s: np.ndarray) -> np.ndarray:
    sig = np.array(world["sigma"][s], copy=True)
    sig[:, 0] *= np.float32(-1.0)
    sig[:, 1] *= np.float32(-1.0)
    return np.concatenate((world["mu"][c], sig), axis=-1).astype(np.float32)


def _rot270(world: dict[str, Any], c: np.ndarray, s: np.ndarray) -> np.ndarray:
    sig = np.array(world["sigma"][s], copy=True)
    x = sig[:, 0].copy()
    y = sig[:, 1].copy()
    sig[:, 0] = y
    sig[:, 1] = -x
    return np.concatenate((world["mu"][c], sig), axis=-1).astype(np.float32)


def _radius(factor: float) -> LawFn:
    """Uniform scale of σ. The slot angle is unchanged, so the address is not."""
    scale = np.float32(factor)

    def fn(world: dict[str, Any], c: np.ndarray, s: np.ndarray) -> np.ndarray:
        sig = world["sigma"][s] * scale
        return np.concatenate((world["mu"][c], sig), axis=-1).astype(np.float32)

    return fn


def _axis_swap(world: dict[str, Any], c: np.ndarray, s: np.ndarray) -> np.ndarray:
    """Swap the two circle axes. On the 16-gon this is slot → (4 − slot)."""
    sig = np.array(world["sigma"][s], copy=True)
    sig[:, [0, 1]] = sig[:, [1, 0]]
    return np.concatenate((world["mu"][c], sig), axis=-1).astype(np.float32)


def _translate(delta: int) -> LawFn:
    def fn(world: dict[str, Any], c: np.ndarray, s: np.ndarray) -> np.ndarray:
        n_slots = int(world["sigma"].shape[0])
        return rebuild(world, c, (s + int(delta)) % n_slots)

    return fn


def _mirror(world: dict[str, Any], c: np.ndarray, s: np.ndarray) -> np.ndarray:
    n_slots = int(world["sigma"].shape[0])
    return rebuild(world, c, (-s) % n_slots)


def _stay(world: dict[str, Any], c: np.ndarray, s: np.ndarray) -> np.ndarray:
    return rebuild(world, c, s)


def _hypernym(world: dict[str, Any], c: np.ndarray, s: np.ndarray) -> np.ndarray:
    n_cab = int(world["n_cab"])
    return rebuild(world, (c + 1) % n_cab, s)


def geometry_bank() -> list[tuple[str, LawFn]]:
    return [
        ("rot90", _rot90),
        ("rot180", _rot180),
        ("rot270", _rot270),
        ("radius2", _radius(2.0)),
        ("radius_half", _radius(0.5)),
        ("axis_swap", _axis_swap),
    ]


def arithmetic_bank() -> list[tuple[str, LawFn]]:
    laws = [(f"plus{delta}", _translate(delta)) for delta in range(1, 8)]
    laws.extend((("mirror", _mirror), ("stay", _stay), ("hypernym", _hypernym)))
    return laws


def original_bank() -> list[tuple[str, LawFn]]:
    return [
        ("plus1", _translate(1)),
        ("plus3", _translate(3)),
        ("mirror", _mirror),
        ("stay", _stay),
        ("hypernym", _hypernym),
    ]


BANKS: dict[str, Callable[[], list[tuple[str, LawFn]]]] = {
    "geometry": geometry_bank,
    "arithmetic": arithmetic_bank,
    "original": original_bank,
}

GEO_NAMES = tuple(name for name, _fn in geometry_bank())
ARITH_NAMES = tuple(name for name, _fn in arithmetic_bank())
BASE_NAMES = tuple(name for name, _fn in original_bank())


def bank_fns(name: str) -> list[tuple[str, LawFn]]:
    try:
        return BANKS[name]()
    except KeyError as exc:
        raise ValueError(f"unknown bank {name}") from exc


def name_index(names: tuple[str, ...], chosen: tuple[str, ...]) -> list[int]:
    return [names.index(item) for item in chosen]


def sample_addresses(
    world: dict[str, Any],
    cabs: np.ndarray,
    reps: int,
    n_slots: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Every cabinet × slot, repeated. The law index is drawn by the caller."""
    slots = np.arange(n_slots, dtype=np.int64)
    c = np.repeat(cabs, n_slots * reps)
    s = np.tile(np.repeat(slots, reps), len(cabs))
    return rebuild(world, c, s), c.astype(np.int64), s.astype(np.int64)


def apply_k(
    world: dict[str, Any],
    c: np.ndarray,
    s: np.ndarray,
    k: np.ndarray,
    fns: list[LawFn],
) -> np.ndarray:
    stacked = np.stack([fn(world, c, s) for fn in fns], axis=0)
    return stacked[k.astype(np.int64), np.arange(len(k))]


def law_frames(
    world: dict[str, Any],
    c: np.ndarray,
    s: np.ndarray,
    k: np.ndarray,
    n_frames: int,
    fns: list[LawFn],
) -> np.ndarray:
    """Frames of one hidden law. k selects the step. It is not a column of x."""
    current = rebuild(world, c, s)
    frames = [current]
    cc = np.array(c, dtype=np.int64, copy=True)
    ss = np.array(s, dtype=np.int64, copy=True)
    for _ in range(n_frames - 1):
        current = apply_k(world, cc, ss, k, fns)
        frames.append(current)
        cc, ss = decode(world, current)
    return np.stack(frames, axis=1)


def _close(a: np.ndarray, b: np.ndarray, tol: float) -> np.ndarray:
    delta = a.astype(np.float64) - b.astype(np.float64)
    return np.sqrt((delta * delta).sum(axis=-1)) <= tol


def _hits(
    pred: np.ndarray,
    nxt: np.ndarray,
    world: dict[str, Any],
    compare: str,
    tol: float,
) -> np.ndarray:
    if compare == "vector":
        return _close(pred, nxt, tol)
    if compare == "address":
        pred_c, pred_s = decode(world, pred)
        next_c, next_s = decode(world, nxt)
        return (pred_c == next_c) & (pred_s == next_s)
    raise ValueError(f"unknown compare {compare}")


def explained_scores(
    world: dict[str, Any],
    frames: np.ndarray,
    fns: list[LawFn],
    compare: str,
    tol: float,
) -> np.ndarray:
    """Fraction of decoded steps the candidate law rebuilds.

    One frame has no step, so every law scores 0. Address compare decodes
    the emission. Vector compare keeps the radius the address throws away.
    """
    n_items, steps, _dim = frames.shape
    n_laws = len(fns)
    if steps < 2:
        return np.zeros((n_items, n_laws), dtype=np.float64)
    total = np.zeros((n_items, n_laws), dtype=np.float64)
    for t in range(steps - 1):
        cc, ss = decode(world, frames[:, t, :])
        nxt = frames[:, t + 1, :]
        for index, fn in enumerate(fns):
            pred = fn(world, cc, ss)
            total[:, index] += _hits(pred, nxt, world, compare, tol).astype(np.float64)
    return total / float(steps - 1)


def argmax_pick(scores: np.ndarray) -> np.ndarray:
    """Lowest law index wins a tie. np.argmax already does that."""
    return scores.argmax(axis=1).astype(np.int64)


def score_margin_sum(scores: np.ndarray) -> float:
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
    top = scores.max(axis=1, keepdims=True)
    tied = np.abs(scores - top) <= 1e-8
    return int((tied.sum(axis=1) >= 2).sum())


def rollout_embed(
    world: dict[str, Any],
    c: np.ndarray,
    s: np.ndarray,
    k: np.ndarray,
    steps: int,
    fns: list[LawFn],
) -> np.ndarray:
    cc = np.array(c, dtype=np.int64, copy=True)
    ss = np.array(s, dtype=np.int64, copy=True)
    current = rebuild(world, cc, ss)
    for _ in range(steps):
        current = apply_k(world, cc, ss, k, fns)
        cc, ss = decode(world, current)
    return current


def path_match(
    world: dict[str, Any],
    c: np.ndarray,
    s: np.ndarray,
    k_hat: np.ndarray,
    k_gold: np.ndarray,
    steps: int,
    fns: list[LawFn],
    compare: str,
    tol: float,
) -> np.ndarray:
    left = rollout_embed(world, c, s, k_hat, steps, fns)
    right = rollout_embed(world, c, s, k_gold, steps, fns)
    return _hits(left, right, world, compare, tol)


def confusion(k_gold: np.ndarray, k_hat: np.ndarray, n_laws: int) -> np.ndarray:
    table = np.zeros((n_laws, n_laws), dtype=np.int64)
    np.add.at(table, (k_gold.astype(np.int64), k_hat.astype(np.int64)), 1)
    return table


def point_features(
    world: dict[str, Any],
    x: np.ndarray,
    fns: list[LawFn],
) -> np.ndarray:
    """Features of one point. Each column is a function of the decoded address.

    The hidden law is not an input. Per-law columns are the bank applied to
    that address, so they are the same for every k at a fixed (c, s).
    """
    mu = world["mu"]
    sigma = world["sigma"]
    c, s = decode(world, x)
    base = rebuild(world, c, s)
    d_mu = mu.shape[1]
    mu_r = np.linalg.norm(x[:, :d_mu].astype(np.float64) - mu[c], axis=1)
    sig_r = np.linalg.norm(x[:, d_mu:].astype(np.float64) - sigma[s], axis=1)
    cols: list[np.ndarray] = [mu_r, sig_r]
    for fn in fns:
        pred = fn(world, c, s)
        pred_c, pred_s = decode(world, pred)
        fixed = ((pred_c == c) & (pred_s == s)).astype(np.float64)
        disp = np.linalg.norm(pred.astype(np.float64) - base.astype(np.float64), axis=1)
        slot_moved = (pred_s != s).astype(np.float64)
        cab_moved = (pred_c != c).astype(np.float64)
        cols.extend((fixed, disp, slot_moved, cab_moved))
    feats = np.stack(cols, axis=1)
    expect = 2 + 4 * len(fns)
    if feats.shape[1] != expect:
        raise RuntimeError(f"point feature width {feats.shape[1]} != {expect}")
    return np.ascontiguousarray(feats, dtype=np.float64)


def fit_ridge(x: np.ndarray, k: np.ndarray, n_laws: int, lam: float) -> np.ndarray:
    """Linear map from features to a one-hot law, with a bias column."""
    design = np.concatenate([x, np.ones((len(x), 1), dtype=np.float64)], axis=1)
    target = np.zeros((len(k), n_laws), dtype=np.float64)
    target[np.arange(len(k)), k.astype(np.int64)] = 1.0
    gram = design.T @ design + lam * np.eye(design.shape[1])
    return np.linalg.solve(gram, design.T @ target)


def apply_ridge(x: np.ndarray, weight: np.ndarray) -> np.ndarray:
    design = np.concatenate([x, np.ones((len(x), 1), dtype=np.float64)], axis=1)
    return design @ weight


def plugin_mi(addr: np.ndarray, k: np.ndarray, n_addr: int, n_k: int) -> float:
    joint = np.zeros((n_addr, n_k), dtype=np.float64)
    np.add.at(joint, (addr.astype(np.int64), k.astype(np.int64)), 1.0)
    total = float(joint.sum())
    if total <= 0.0:
        return 0.0
    pa = joint.sum(axis=1) / total
    pk = joint.sum(axis=0) / total
    mi = 0.0
    for a in range(n_addr):
        for j in range(n_k):
            pij = joint[a, j] / total
            if pij <= 0.0 or pa[a] <= 0.0 or pk[j] <= 0.0:
                continue
            mi += pij * (np.log2(pij) - np.log2(pa[a]) - np.log2(pk[j]))
    return float(mi)


def _decoded_slot(world: dict[str, Any], fn: LawFn, slots: np.ndarray, cabinet: int) -> np.ndarray:
    c = np.full(len(slots), cabinet, dtype=np.int64)
    _c2, s2 = decode(world, fn(world, c, slots))
    return s2


def pair_ties(
    world: dict[str, Any],
    specs: list[tuple[str, LawFn]],
    compare: str,
    tol: float,
    cabinet: int,
) -> dict[tuple[str, str], tuple[int, ...]]:
    n_slots = int(world["sigma"].shape[0])
    slots = np.arange(n_slots, dtype=np.int64)
    c = np.full(n_slots, cabinet, dtype=np.int64)
    preds = [fn(world, c, slots) for _name, fn in specs]
    found: dict[tuple[str, str], tuple[int, ...]] = {}
    for i in range(len(specs)):
        for j in range(i + 1, len(specs)):
            same = _hits(preds[i], preds[j], world, compare, tol)
            hit = tuple(int(slot) for slot in slots[same])
            if hit:
                found[(specs[i][0], specs[j][0])] = hit
    return found


def _tie_set(
    triples: tuple[tuple[str, str, tuple[int, ...]], ...] | list[tuple[str, str, tuple[int, ...]]],
) -> set[tuple[str, str, tuple[int, ...]]]:
    return {(a, b, tuple(int(slot) for slot in slots)) for a, b, slots in triples}


def algebra_checks(gates: dict[str, Any]) -> None:
    """Identities that do not depend on a scored seed."""
    tol = float(gates["match_tol"])
    n_slots = int(gates["n_slots"])
    world = build_world(0, gates)
    slots = np.arange(n_slots, dtype=np.int64)
    geo = dict(geometry_bank())
    arith = dict(arithmetic_bank())
    if tuple(geo) != GEO_NAMES or tuple(arith) != ARITH_NAMES:
        raise RuntimeError("bank name order drifted")
    if _decoded_slot(world, geo["rot90"], slots, 0).tolist() != ((slots + 4) % n_slots).tolist():
        raise RuntimeError("rot90 is not slot + 4")
    if _decoded_slot(world, geo["rot180"], slots, 0).tolist() != ((slots + 8) % n_slots).tolist():
        raise RuntimeError("rot180 is not slot + 8")
    if _decoded_slot(world, geo["rot270"], slots, 0).tolist() != ((slots + 12) % n_slots).tolist():
        raise RuntimeError("rot270 is not slot + 12")
    if _decoded_slot(world, geo["axis_swap"], slots, 0).tolist() != ((4 - slots) % n_slots).tolist():
        raise RuntimeError("axis_swap is not slot → 4 − slot")
    if _decoded_slot(world, geo["radius2"], slots, 0).tolist() != slots.tolist():
        raise RuntimeError("radius2 changed the decoded slot")
    if _decoded_slot(world, geo["radius_half"], slots, 0).tolist() != slots.tolist():
        raise RuntimeError("radius_half changed the decoded slot")
    for delta in range(1, 8):
        got = _decoded_slot(world, arith[f"plus{delta}"], slots, 0)
        if got.tolist() != ((slots + delta) % n_slots).tolist():
            raise RuntimeError(f"plus{delta} map drifted")
    if _decoded_slot(world, arith["mirror"], slots, 0).tolist() != ((-slots) % n_slots).tolist():
        raise RuntimeError("mirror map drifted")
    if _decoded_slot(world, arith["stay"], slots, 0).tolist() != slots.tolist():
        raise RuntimeError("stay map drifted")
    c_last = np.array([int(world["n_cab"]) - 1], dtype=np.int64)
    s_one = np.array([1], dtype=np.int64)
    hyper_c, hyper_s = decode(world, arith["hypernym"](world, c_last, s_one))
    if int(hyper_c[0]) != 0 or int(hyper_s[0]) != 1:
        raise RuntimeError("hypernym did not wrap the cabinet")

    expected = {
        "geo_vector": (geometry_bank(), "vector"),
        "geo_address": (geometry_bank(), "address"),
        "arith_address": (arithmetic_bank(), "address"),
        "original_address": (original_bank(), "address"),
    }
    for key, (specs, compare) in expected.items():
        got = pair_ties(world, specs, compare, tol, 0)
        if _tie_set(tuple((a, b, slots) for (a, b), slots in got.items())) != _tie_set(KNOWN_TIES[key]):
            raise RuntimeError(f"{key} ties drifted: {got}")
        again = pair_ties(build_world(1, gates), specs, compare, tol, 3)
        if again != got:
            raise RuntimeError(f"{key} ties depend on the cabinet or the seed")
        for left, right in got:
            if "hypernym" in (left, right):
                raise RuntimeError("hypernym collided with another law")

    c = np.array([0, 1], dtype=np.int64)
    s = np.array([1, 3], dtype=np.int64)
    k = np.array([3, 4], dtype=np.int64)
    frames = law_frames(world, c, s, k, 1, [fn for _n, fn in geometry_bank()])
    for compare in ("vector", "address"):
        flat = explained_scores(world, frames, [fn for _n, fn in geometry_bank()], compare, tol)
        if flat.shape != (2, len(GEO_NAMES)) or not np.all(flat == 0.0):
            raise RuntimeError("a single frame must score every law at 0")
    step = law_frames(world, c, s, k, 2, [fn for _n, fn in geometry_bank()])
    vector_scores = explained_scores(
        world, step, [fn for _n, fn in geometry_bank()], "vector", tol
    )
    if vector_scores[0, 3] != 1.0 or vector_scores[1, 4] != 1.0:
        raise RuntimeError("vector score missed the generating radius")
    if vector_scores[0, 4] != 0.0 or vector_scores[1, 3] != 0.0:
        raise RuntimeError("vector score confused the two radii")
    address_scores = explained_scores(
        world, step, [fn for _n, fn in geometry_bank()], "address", tol
    )
    if address_scores[0, 3] != 1.0 or address_scores[0, 4] != 1.0:
        raise RuntimeError("address score did not tie the two radii")
    width = point_features(world, rebuild(world, c, s), [fn for _n, fn in geometry_bank()]).shape[1]
    if width != int(gates["point_feature_dim"]["geometry"]):
        raise RuntimeError("geometry point-feature width drifted")
    width_a = point_features(world, rebuild(world, c, s), [fn for _n, fn in arithmetic_bank()]).shape[1]
    if width_a != int(gates["point_feature_dim"]["arithmetic"]):
        raise RuntimeError("arithmetic point-feature width drifted")
