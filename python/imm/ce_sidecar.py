"""Cross-entropy sidecar and attention over steps the model already stored.

The query is an unlabeled step: the frame difference, the concatenated pair,
or one frame in the ablation. It has no mode bit and no law id. Training may
use k as the CE target, and the memory bank may store that training k as the
value of a step it has already seen. Test rows never enter the fit or the bank.

The rebuild-fit baseline s is the fraction of decoded steps a law rebuilds.
"""

from __future__ import annotations

from typing import Literal, Never

import numpy as np

from imm.geometry_world import apply_law, build_world, decode, rebuild

N_LAWS = 5
FeatureKind = Literal["delta", "concat", "point"]
ModelKind = Literal["linear", "mlp"]
PickKind = Literal["argmax", "softmax"]


def law_orbit_frames(
    world: dict[str, object],
    c: np.ndarray,
    s: np.ndarray,
    k: np.ndarray,
    steps: int,
    n_slots: int,
) -> np.ndarray:
    """Frames of the hidden law's orbit. k chooses the step. It is not a channel."""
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


def step_delta(frames: np.ndarray) -> np.ndarray:
    if frames.ndim != 3 or frames.shape[1] < 2:
        raise ValueError("a step needs two frames")
    return (frames[:, 1, :] - frames[:, 0, :]).astype(np.float64)


def concat_pair(frames: np.ndarray) -> np.ndarray:
    if frames.ndim != 3 or frames.shape[1] < 2:
        raise ValueError("a pair needs two frames")
    return np.concatenate((frames[:, 0, :], frames[:, 1, :]), axis=1).astype(np.float64)


def point_frame(frames: np.ndarray) -> np.ndarray:
    if frames.ndim != 3 or frames.shape[1] < 1:
        raise ValueError("a point needs one frame")
    return np.array(frames[:, 0, :], dtype=np.float64, copy=True)


def features_from_frames(kind: FeatureKind, frames: np.ndarray) -> np.ndarray:
    if kind == "delta":
        return step_delta(frames)
    if kind == "concat":
        return concat_pair(frames)
    if kind == "point":
        return point_frame(frames)
    never: Never = kind
    raise AssertionError(never)


def expected_width(kind: FeatureKind, gates: dict[str, object]) -> int:
    base = int(gates["d_mu"]) + int(gates["d_slot"])
    if kind == "delta" or kind == "point":
        return base
    if kind == "concat":
        return base * 2
    never: Never = kind
    raise AssertionError(never)


def require_unlabeled_width(features: np.ndarray, width: int) -> None:
    if features.ndim != 2 or int(features.shape[1]) != width:
        raise RuntimeError("sidecar input width does not match the unlabeled geometry")


def _ce_grad(logits: np.ndarray, y: np.ndarray) -> np.ndarray:
    z = logits - logits.max(axis=1, keepdims=True)
    prob = np.exp(z)
    prob /= prob.sum(axis=1, keepdims=True)
    grad = prob
    grad[np.arange(len(y)), y] -= 1.0
    grad /= float(len(y))
    return grad


def _adam_apply(
    params: dict[str, np.ndarray],
    grads: dict[str, np.ndarray],
    moment: dict[str, np.ndarray],
    second: dict[str, np.ndarray],
    step: int,
    gates: dict[str, object],
    lr: float,
) -> None:
    beta1 = float(gates["adam_beta1"])
    beta2 = float(gates["adam_beta2"])
    eps = float(gates["adam_eps"])
    for name, grad in grads.items():
        moment[name] = beta1 * moment[name] + (1.0 - beta1) * grad
        second[name] = beta2 * second[name] + (1.0 - beta2) * (grad * grad)
        mhat = moment[name] / (1.0 - beta1**step)
        vhat = second[name] / (1.0 - beta2**step)
        params[name] -= lr * mhat / (np.sqrt(vhat) + eps)


def _init_matrix(rng: np.random.Generator, shape: tuple[int, ...], scale: float) -> np.ndarray:
    return rng.normal(0.0, scale, size=shape).astype(np.float64)


def _fit_seed(gates: dict[str, object], seed: int, arm: str) -> np.random.Generator:
    salts = gates["fit_salt"]
    if not isinstance(salts, dict) or arm not in salts:
        raise KeyError(f"fit salt missing for {arm}")
    return np.random.default_rng(int(seed) + int(gates["init_salt"]) + int(salts[arm]))


def fit_sidecar(
    kind: ModelKind,
    features: np.ndarray,
    y: np.ndarray,
    gates: dict[str, object],
    seed: int,
    arm: str,
    width: int,
) -> dict[str, np.ndarray]:
    """Full-batch Adam on cross-entropy. The lattice is not an argument."""
    require_unlabeled_width(features, width)
    x = np.asarray(features, dtype=np.float64)
    target = np.asarray(y, dtype=np.int64)
    if not np.isin(target, (0, 1, 2, 3, 4)).all():
        raise ValueError("CE target is not a law index in 0..4")
    rng = _fit_seed(gates, seed, arm)
    scale = float(gates["init_scale"])
    l2 = float(gates["l2"])
    epochs = int(gates["train_epochs"])
    n_laws = int(gates["n_laws"])
    if kind == "linear":
        params = {
            "w": _init_matrix(rng, (width, n_laws), scale),
            "b": np.zeros(n_laws, dtype=np.float64),
        }
        lr = float(gates["linear_lr"])
    elif kind == "mlp":
        hidden = int(gates["mlp_hidden"])
        params = {
            "w1": _init_matrix(rng, (width, hidden), scale),
            "b1": np.zeros(hidden, dtype=np.float64),
            "w2": _init_matrix(rng, (hidden, n_laws), scale),
            "b2": np.zeros(n_laws, dtype=np.float64),
        }
        lr = float(gates["mlp_lr"])
    else:
        never: Never = kind
        raise AssertionError(never)
    moment = {name: np.zeros_like(value) for name, value in params.items()}
    second = {name: np.zeros_like(value) for name, value in params.items()}
    for epoch in range(1, epochs + 1):
        if kind == "linear":
            logits = x @ params["w"] + params["b"]
            grad = _ce_grad(logits, target)
            grads = {"w": x.T @ grad + l2 * params["w"], "b": grad.sum(axis=0)}
        else:
            pre = x @ params["w1"] + params["b1"]
            hidden_h = np.maximum(pre, 0.0)
            logits = hidden_h @ params["w2"] + params["b2"]
            grad = _ce_grad(logits, target)
            back = grad @ params["w2"].T
            back *= pre > 0.0
            grads = {
                "w2": hidden_h.T @ grad + l2 * params["w2"],
                "b2": grad.sum(axis=0),
                "w1": x.T @ back + l2 * params["w1"],
                "b1": back.sum(axis=0),
            }
        _adam_apply(params, grads, moment, second, epoch, gates, lr)
    return params


def sidecar_logits(kind: ModelKind, params: dict[str, np.ndarray], features: np.ndarray, width: int) -> np.ndarray:
    require_unlabeled_width(features, width)
    x = np.asarray(features, dtype=np.float64)
    if kind == "linear":
        return x @ params["w"] + params["b"]
    if kind == "mlp":
        hidden_h = np.maximum(x @ params["w1"] + params["b1"], 0.0)
        return hidden_h @ params["w2"] + params["b2"]
    never: Never = kind
    raise AssertionError(never)


def softmax_probs(logits: np.ndarray, temperature: float) -> np.ndarray:
    if temperature <= 0.0:
        raise ValueError("temperature must be positive")
    z = logits / temperature
    z = z - z.max(axis=1, keepdims=True)
    prob = np.exp(z)
    prob /= prob.sum(axis=1, keepdims=True)
    return prob


def memory_class_scores(
    query: np.ndarray,
    keys: np.ndarray,
    key_k: np.ndarray,
    n_laws: int,
) -> np.ndarray:
    """Softmax attention from the query step onto stored steps, pooled by training k.

    The key is the stored unlabeled step. The value is the k that step had when
    it was stored. Temperature is 1 and the logit is raw negative squared
    Euclidean distance, with no 1/√d factor.
    """
    q = np.asarray(query, dtype=np.float64)
    bank = np.asarray(keys, dtype=np.float64)
    labels = np.asarray(key_k, dtype=np.int64)
    if q.ndim != 2 or bank.ndim != 2 or q.shape[1] != bank.shape[1]:
        raise ValueError("query and memory must share a feature width")
    if len(bank) == 0:
        raise ValueError("memory bank is empty")
    q2 = np.sum(q * q, axis=1, keepdims=True)
    k2 = np.sum(bank * bank, axis=1)[None, :]
    logits = -(q2 + k2 - 2.0 * (q @ bank.T))
    logits -= logits.max(axis=1, keepdims=True)
    weights = np.exp(logits)
    weights /= weights.sum(axis=1, keepdims=True)
    scores = np.zeros((q.shape[0], n_laws), dtype=np.float64)
    for law in range(n_laws):
        mask = labels == law
        if np.any(mask):
            scores[:, law] = weights[:, mask].sum(axis=1)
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
    top = scores.max(axis=1, keepdims=True)
    tied = np.abs(scores - top) <= 1e-8
    return int((tied.sum(axis=1) >= 2).sum())


def argmax_pick(scores: np.ndarray) -> np.ndarray:
    """Lowest law index wins a tie. np.argmax already does that."""
    return scores.argmax(axis=1).astype(np.int64)


def softmax_pick(scores: np.ndarray, rng: np.random.Generator, temperature: float = 1.0) -> np.ndarray:
    """One seeded draw from softmax(scores / temperature)."""
    prob = softmax_probs(scores, temperature)
    cdf = np.cumsum(prob, axis=1)
    draw = rng.random(len(scores))
    return (draw[:, None] <= cdf).argmax(axis=1).astype(np.int64)


def choose_pick(kind: PickKind, scores: np.ndarray, rng: np.random.Generator, temperature: float) -> np.ndarray:
    if kind == "argmax":
        return argmax_pick(scores)
    if kind == "softmax":
        return softmax_pick(scores, rng, temperature)
    never: Never = kind
    raise AssertionError(never)


def algebra_checks(gates: dict[str, object]) -> None:
    """Optimizer and scorer identities. This does not score a campaign seed."""
    n_slots = int(gates["n_slots"])
    world = build_world(0, gates)
    c = np.array([0, 0, 0], dtype=np.int64)
    s = np.array([1, 0, 4], dtype=np.int64)
    plus = np.zeros(3, dtype=np.int64)
    frames = law_orbit_frames(world, c, s, plus, 1, n_slots)
    explained = explained_step_scores(world, frames, n_slots)
    if not np.allclose(explained[0], [1, 0, 0, 0, 0]):
        raise RuntimeError("plus1 step was not explained by plus1 alone")
    stay = np.full(3, 3, dtype=np.int64)
    stay_frames = law_orbit_frames(world, c, s, stay, 1, n_slots)
    stay_explained = explained_step_scores(world, stay_frames, n_slots)
    if stay_explained[0, 3] != 1.0 or stay_explained[0, 2] != 0.0:
        raise RuntimeError("stay on slot 1 collided with mirror")
    if stay_explained[1, 2] != 1.0 or stay_explained[1, 3] != 1.0:
        raise RuntimeError("mirror and stay failed to collide on slot 0")
    point = explained_step_scores(world, frames[:, :1, :], n_slots)
    if point.shape != (3, N_LAWS) or not np.all(point == 0.0):
        raise RuntimeError("a single frame must score every law at 0")
    if not np.allclose(step_delta(stay_frames)[1], 0.0):
        raise RuntimeError("stay on slot 0 was not a zero step")
    width = expected_width("delta", gates)
    if step_delta(frames).shape[1] != width or concat_pair(frames).shape[1] != expected_width("concat", gates):
        raise RuntimeError("unlabeled feature width drifted")

    slots = np.arange(n_slots, dtype=np.int64)
    cabs = np.array([0, 1], dtype=np.int64)
    probe_c = np.repeat(cabs, n_slots * N_LAWS)
    probe_s = np.tile(np.repeat(slots, N_LAWS), len(cabs))
    probe_k = np.tile(np.arange(N_LAWS, dtype=np.int64), len(cabs) * n_slots)
    probe_frames = law_orbit_frames(world, probe_c, probe_s, probe_k, 1, n_slots)
    probe_x = concat_pair(probe_frames)
    before = sidecar_logits(
        "mlp",
        {
            "w1": np.zeros((probe_x.shape[1], int(gates["mlp_hidden"]))),
            "b1": np.zeros(int(gates["mlp_hidden"])),
            "w2": np.zeros((int(gates["mlp_hidden"]), N_LAWS)),
            "b2": np.zeros(N_LAWS),
        },
        probe_x,
        probe_x.shape[1],
    )
    init_loss = float(-np.log(softmax_probs(before, 1.0)[np.arange(len(probe_k)), probe_k] + 1e-12).mean())
    fitted = fit_sidecar("mlp", probe_x, probe_k, gates, 0, "ce_mlp_concat", probe_x.shape[1])
    pred = argmax_pick(softmax_probs(sidecar_logits("mlp", fitted, probe_x, probe_x.shape[1]), 1.0))
    acc = float((pred == probe_k).mean())
    after = sidecar_logits("mlp", fitted, probe_x, probe_x.shape[1])
    final_loss = float(-np.log(softmax_probs(after, 1.0)[np.arange(len(probe_k)), probe_k] + 1e-12).mean())
    if acc < 0.95 or final_loss >= init_loss:
        raise RuntimeError(f"MLP sidecar did not fit the training-ring probe (acc={acc:.3f})")
    linear = fit_sidecar("linear", step_delta(probe_frames), probe_k, gates, 0, "ce_linear_delta", width)
    linear_logits = sidecar_logits("linear", linear, step_delta(probe_frames), width)
    if not np.isfinite(linear_logits).all():
        raise RuntimeError("linear sidecar produced a non-finite logit")

    keys = np.array([[0.0, 0.0], [8.0, 0.0]], dtype=np.float64)
    query = np.array([[0.0, 0.0], [8.0, 0.0]], dtype=np.float64)
    remembered = memory_class_scores(query, keys, np.array([3, 4], dtype=np.int64), N_LAWS)
    if argmax_pick(remembered).tolist() != [3, 4]:
        raise RuntimeError("memory attention missed an exact stored step")
    if abs(float(remembered.sum(axis=1).mean()) - 1.0) > 1e-8:
        raise RuntimeError("memory attention masses do not sum to 1")
