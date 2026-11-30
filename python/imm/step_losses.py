"""Harder losses on an unlabeled step, scored against plain CE and rebuild-fit s.

The query is concat(before, after), or the before frame in the ablation. It has
no mode bit and no law id. Hinge, focal CE, and InfoNCE may use k while
fitting. Distillation fits to the rebuild-fit soft label. The residual arm
does not train: it scores negative squared distance after a frozen rebuild.
Test rows never enter the fit.
"""

from __future__ import annotations

from typing import Literal, Never

import numpy as np

from imm.ce_sidecar import (
    argmax_pick,
    explained_step_scores,
    expected_width,
    law_orbit_frames,
    require_unlabeled_width,
    softmax_probs,
)
from imm.geometry_world import apply_law, build_world, decode, rebuild

N_LAWS = 5
LossName = Literal["hinge", "focal", "soft_ce"]


def residual_scores(
    world: dict[str, object],
    before: np.ndarray,
    after: np.ndarray,
    n_slots: int,
) -> np.ndarray:
    """Negative squared distance from each law's rebuild of `before` to `after`."""
    start_c, start_s = decode(world, before)
    n_cab = int(world["n_cab"])
    n = int(before.shape[0])
    observed = np.asarray(after, dtype=np.float64)
    scores = np.empty((n, N_LAWS), dtype=np.float64)
    for law in range(N_LAWS):
        kk = np.full(n, law, dtype=np.int64)
        next_c, next_s = apply_law(start_c, start_s, kk, n_cab, n_slots)
        predicted = rebuild(world, next_c, next_s).astype(np.float64)
        delta = predicted - observed
        scores[:, law] = -np.sum(delta * delta, axis=1)
    return scores


def teacher_targets(world: dict[str, object], frames: np.ndarray, n_slots: int) -> np.ndarray:
    """Rebuild-fit s on a training pair, renormalized so each row sums to 1."""
    scores = explained_step_scores(world, frames, n_slots)
    total = scores.sum(axis=1, keepdims=True)
    if np.any(total <= 0.0):
        raise RuntimeError("rebuild-fit teacher assigned no law")
    return scores / total


def _softmax(logits: np.ndarray) -> np.ndarray:
    return softmax_probs(logits, 1.0)


def hinge_loss(logits: np.ndarray, y: np.ndarray, margin: float) -> float:
    """Mean Weston-Watkins hinge. The true class is not a term."""
    target = np.asarray(y, dtype=np.int64)
    rows = np.arange(len(target))
    gaps = margin + logits - logits[rows, target][:, None]
    gaps[rows, target] = 0.0
    return float(np.maximum(gaps, 0.0).sum() / float(len(target)))


def hinge_grad(logits: np.ndarray, y: np.ndarray, margin: float) -> np.ndarray:
    """Mean gradient of the Weston-Watkins hinge. Inactive gaps contribute 0."""
    target = np.asarray(y, dtype=np.int64)
    n = len(target)
    rows = np.arange(n)
    gaps = margin + logits - logits[rows, target][:, None]
    active = gaps > 0.0
    active[rows, target] = False
    grad = active.astype(np.float64)
    grad[rows, target] = -active.sum(axis=1)
    grad /= float(n)
    return grad


def focal_loss(logits: np.ndarray, y: np.ndarray, gamma: float) -> float:
    target = np.asarray(y, dtype=np.int64)
    prob = _softmax(logits)
    p_y = prob[np.arange(len(target)), target]
    log_p = np.log(np.clip(p_y, 1e-12, 1.0))
    return float(-np.mean(np.power(1.0 - p_y, gamma) * log_p))


def focal_grad(logits: np.ndarray, y: np.ndarray, gamma: float) -> np.ndarray:
    """Mean gradient of -(1 - p_y)^gamma log p_y through the softmax."""
    if gamma <= 0.0:
        raise ValueError("focal gamma must be positive")
    target = np.asarray(y, dtype=np.int64)
    prob = _softmax(logits)
    n = len(target)
    rows = np.arange(n)
    p_y = prob[rows, target]
    one_hot = np.zeros_like(prob)
    one_hot[rows, target] = 1.0
    log_p = np.log(np.clip(p_y, 1e-12, 1.0))
    one_minus = 1.0 - p_y
    factor = np.power(np.maximum(one_minus, 0.0), gamma - 1.0) * (gamma * p_y * log_p - one_minus)
    grad = (one_hot - prob) * factor[:, None]
    grad /= float(n)
    return grad


def soft_ce_loss(logits: np.ndarray, target: np.ndarray) -> float:
    prob = _softmax(logits)
    clipped = np.clip(prob, 1e-12, 1.0)
    return float(-np.sum(target * np.log(clipped)) / float(len(target)))


def soft_ce_grad(logits: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Mean gradient of soft cross-entropy. A one-hot target is ordinary CE."""
    prob = _softmax(logits)
    return (prob - target) / float(len(target))


def infonce_loss_and_grad(
    z: np.ndarray,
    y: np.ndarray,
    temperature: float,
) -> tuple[float, np.ndarray]:
    """Supervised InfoNCE. Positives are the other rows with the same law.

    The returned gradient is the gradient of the mean anchor loss with respect
    to the raw embeddings `z`.
    """
    if temperature <= 0.0:
        raise ValueError("InfoNCE temperature must be positive")
    labels = np.asarray(y, dtype=np.int64)
    raw = np.asarray(z, dtype=np.float64)
    norms = np.maximum(np.linalg.norm(raw, axis=1, keepdims=True), 1e-12)
    unit = raw / norms
    sim = (unit @ unit.T) / temperature
    np.fill_diagonal(sim, -np.inf)
    row_max = np.max(sim, axis=1, keepdims=True)
    exp_sim = np.exp(sim - row_max)
    np.fill_diagonal(exp_sim, 0.0)
    denom = exp_sim.sum(axis=1, keepdims=True)
    if np.any(denom <= 0.0):
        raise RuntimeError("InfoNCE denominator vanished")
    prob = exp_sim / denom
    same = labels[:, None] == labels[None, :]
    np.fill_diagonal(same, False)
    pos_count = same.sum(axis=1)
    if np.any(pos_count < 1):
        raise RuntimeError("InfoNCE anchor has no same-law partner")
    pos_weight = same.astype(np.float64) / pos_count[:, None]
    log_prob = sim - (np.log(denom) + row_max)
    np.fill_diagonal(log_prob, 0.0)
    loss = float(-(log_prob * pos_weight).sum(axis=1).mean())
    grad_sim = (prob - pos_weight) / float(len(labels))
    np.fill_diagonal(grad_sim, 0.0)
    grad_unit = ((grad_sim + grad_sim.T) @ unit) / temperature
    projection = np.sum(grad_unit * unit, axis=1, keepdims=True)
    grad_z = (grad_unit - unit * projection) / norms
    return loss, grad_z


def class_prototypes(embeddings: np.ndarray, y: np.ndarray, n_laws: int) -> np.ndarray:
    """L2-normalized mean of the L2-normalized embeddings of each law."""
    raw = np.asarray(embeddings, dtype=np.float64)
    labels = np.asarray(y, dtype=np.int64)
    norms = np.maximum(np.linalg.norm(raw, axis=1, keepdims=True), 1e-12)
    unit = raw / norms
    protos = np.zeros((n_laws, raw.shape[1]), dtype=np.float64)
    for law in range(n_laws):
        mask = labels == law
        if not np.any(mask):
            raise RuntimeError(f"InfoNCE memory has no steps of law {law}")
        mean = unit[mask].mean(axis=0)
        protos[law] = mean / max(float(np.linalg.norm(mean)), 1e-12)
    return protos


def cosine_to_prototypes(embeddings: np.ndarray, protos: np.ndarray) -> np.ndarray:
    raw = np.asarray(embeddings, dtype=np.float64)
    norms = np.maximum(np.linalg.norm(raw, axis=1, keepdims=True), 1e-12)
    return (raw / norms) @ protos.T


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


def _init_mlp(
    rng: np.random.Generator,
    width: int,
    hidden: int,
    out_dim: int,
    scale: float,
) -> dict[str, np.ndarray]:
    return {
        "w1": _init_matrix(rng, (width, hidden), scale),
        "b1": np.zeros(hidden, dtype=np.float64),
        "w2": _init_matrix(rng, (hidden, out_dim), scale),
        "b2": np.zeros(out_dim, dtype=np.float64),
    }


def _logits(params: dict[str, np.ndarray], x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    pre = x @ params["w1"] + params["b1"]
    hidden_h = np.maximum(pre, 0.0)
    return pre, hidden_h, hidden_h @ params["w2"] + params["b2"]


def _apply_hidden_grad(
    params: dict[str, np.ndarray],
    x: np.ndarray,
    pre: np.ndarray,
    hidden_h: np.ndarray,
    grad_out: np.ndarray,
    l2: float,
) -> dict[str, np.ndarray]:
    back = grad_out @ params["w2"].T
    back *= pre > 0.0
    return {
        "w2": hidden_h.T @ grad_out + l2 * params["w2"],
        "b2": grad_out.sum(axis=0),
        "w1": x.T @ back + l2 * params["w1"],
        "b1": back.sum(axis=0),
    }


def _check_hard_target(y: np.ndarray) -> np.ndarray:
    target = np.asarray(y, dtype=np.int64)
    if not np.isin(target, (0, 1, 2, 3, 4)).all():
        raise ValueError("loss target is not a law index in 0..4")
    return target


def _check_soft_target(target: np.ndarray, n_laws: int) -> np.ndarray:
    soft = np.asarray(target, dtype=np.float64)
    if soft.ndim != 2 or soft.shape[1] != n_laws:
        raise ValueError("soft target must be (item, law)")
    if np.any(soft < 0.0):
        raise ValueError("soft target has a negative weight")
    row_sum = soft.sum(axis=1)
    if not np.allclose(row_sum, 1.0, atol=1e-6):
        raise ValueError("soft target rows must sum to 1")
    return soft


def _data_grad(loss: LossName, logits: np.ndarray, target: np.ndarray, gates: dict[str, object]) -> np.ndarray:
    if loss == "hinge":
        return hinge_grad(logits, _check_hard_target(target), float(gates["hinge_margin"]))
    if loss == "focal":
        return focal_grad(logits, _check_hard_target(target), float(gates["focal_gamma"]))
    if loss == "soft_ce":
        return soft_ce_grad(logits, _check_soft_target(target, int(gates["n_laws"])))
    never: Never = loss
    raise AssertionError(never)


def fit_mlp(
    loss: LossName,
    features: np.ndarray,
    target: np.ndarray,
    gates: dict[str, object],
    seed: int,
    arm: str,
    width: int,
) -> dict[str, np.ndarray]:
    """Full-batch Adam on one sidecar loss. The lattice is not a parameter."""
    require_unlabeled_width(features, width)
    x = np.asarray(features, dtype=np.float64)
    rng = _fit_seed(gates, seed, arm)
    hidden = int(gates["mlp_hidden"])
    n_laws = int(gates["n_laws"])
    params = _init_mlp(rng, width, hidden, n_laws, float(gates["init_scale"]))
    moment = {name: np.zeros_like(value) for name, value in params.items()}
    second = {name: np.zeros_like(value) for name, value in params.items()}
    l2 = float(gates["l2"])
    lr = float(gates["mlp_lr"])
    for epoch in range(1, int(gates["train_epochs"]) + 1):
        pre, hidden_h, logits = _logits(params, x)
        grad = _data_grad(loss, logits, target, gates)
        grads = _apply_hidden_grad(params, x, pre, hidden_h, grad, l2)
        _adam_apply(params, grads, moment, second, epoch, gates, lr)
    return params


def project_embeddings(params: dict[str, np.ndarray], features: np.ndarray, width: int) -> np.ndarray:
    require_unlabeled_width(features, width)
    x = np.asarray(features, dtype=np.float64)
    _pre, _hidden_h, embedded = _logits(params, x)
    return embedded


def fit_infonce(
    features: np.ndarray,
    y: np.ndarray,
    gates: dict[str, object],
    seed: int,
    arm: str,
    width: int,
) -> dict[str, np.ndarray]:
    """Full-batch Adam on supervised InfoNCE. The head is a projection, not logits."""
    require_unlabeled_width(features, width)
    x = np.asarray(features, dtype=np.float64)
    target = _check_hard_target(y)
    rng = _fit_seed(gates, seed, arm)
    hidden = int(gates["mlp_hidden"])
    params = _init_mlp(rng, width, hidden, int(gates["infonce_proj"]), float(gates["init_scale"]))
    moment = {name: np.zeros_like(value) for name, value in params.items()}
    second = {name: np.zeros_like(value) for name, value in params.items()}
    l2 = float(gates["l2"])
    lr = float(gates["mlp_lr"])
    temperature = float(gates["infonce_temperature"])
    for epoch in range(1, int(gates["train_epochs"]) + 1):
        pre, hidden_h, embedded = _logits(params, x)
        _loss, grad = infonce_loss_and_grad(embedded, target, temperature)
        grads = _apply_hidden_grad(params, x, pre, hidden_h, grad, l2)
        _adam_apply(params, grads, moment, second, epoch, gates, lr)
    return params


def _finite_difference(fn: object, value: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    if not callable(fn):
        raise TypeError("finite difference needs a callable")
    base = np.asarray(value, dtype=np.float64)
    grad = np.empty_like(base)
    flat = grad.ravel()
    point = base.ravel()
    for index in range(point.size):
        saved = float(point[index])
        point[index] = saved + eps
        high = float(fn(base))
        point[index] = saved - eps
        low = float(fn(base))
        point[index] = saved
        flat[index] = (high - low) / (2.0 * eps)
    return grad


def _close(name: str, analytic: np.ndarray, numeric: np.ndarray, atol: float) -> None:
    if not np.allclose(analytic, numeric, rtol=1e-4, atol=atol):
        gap = float(np.max(np.abs(analytic - numeric)))
        raise RuntimeError(f"{name} gradient disagrees with finite differences (max abs {gap:.3e})")


def _toy_accuracy(loss: LossName, x: np.ndarray, y: np.ndarray, gates: dict[str, object]) -> float:
    if loss == "soft_ce":
        target: np.ndarray = np.eye(N_LAWS, dtype=np.float64)[y]
    else:
        target = y
    params = fit_mlp(loss, x, target, gates, 0, f"algebra_{loss}", int(x.shape[1]))
    _pre, _hidden_h, logits = _logits(params, x)
    return float((argmax_pick(_softmax(logits)) == y).mean())


def algebra_checks(gates: dict[str, object]) -> None:
    """Loss identities and an easy cluster. This does not score a campaign seed."""
    width = expected_width("concat", gates)
    base = int(gates["d_mu"]) + int(gates["d_slot"])
    if width != base * 2 or expected_width("point", gates) != base:
        raise RuntimeError("unlabeled feature width drifted")
    try:
        require_unlabeled_width(np.zeros((2, width + N_LAWS), dtype=np.float64), width)
    except RuntimeError:
        rejected = True
    else:
        rejected = False
    if not rejected:
        raise RuntimeError("a mode-width feature was accepted")

    n_slots = int(gates["n_slots"])
    world = build_world(0, gates)
    c = np.array([0, 0, 0, 1], dtype=np.int64)
    s = np.array([1, 0, 4, 3], dtype=np.int64)
    k = np.array([0, 3, 3, 4], dtype=np.int64)
    frames = law_orbit_frames(world, c, s, k, 1, n_slots)
    residual = residual_scores(world, frames[:, 0, :], frames[:, 1, :], n_slots)
    explained = explained_step_scores(world, frames, n_slots)
    if argmax_pick(residual).tolist() != [0, 2, 3, 4]:
        raise RuntimeError("residual argmax missed plus1, the slot-0 tie, stay, or hypernym")
    if argmax_pick(residual).tolist() != argmax_pick(explained).tolist():
        raise RuntimeError("clean two-frame residual disagreed with explained-step")
    if abs(float(residual[0, 0])) > 1e-6 or abs(float(residual[1, 2])) > 1e-6:
        raise RuntimeError("a matching rebuild was not a zero residual")
    soft = teacher_targets(world, frames, n_slots)
    if not np.allclose(soft.sum(axis=1), 1.0):
        raise RuntimeError("teacher targets do not sum to 1")
    if abs(float(soft[1, 2]) - 0.5) > 1e-8 or abs(float(soft[1, 3]) - 0.5) > 1e-8:
        raise RuntimeError("slot-0 stay was not a mirror/stay soft tie")

    hinge_logits = np.array(
        [[0.0, 2.0, -1.3, 0.5, -2.0], [1.5, -0.4, 0.2, 3.0, -1.0]],
        dtype=np.float64,
    )
    hinge_y = np.array([0, 3], dtype=np.int64)
    margin = float(gates["hinge_margin"])
    _close(
        "hinge",
        hinge_grad(hinge_logits, hinge_y, margin),
        _finite_difference(lambda block: hinge_loss(block, hinge_y, margin), hinge_logits, 1e-6),
        1e-6,
    )
    focal_logits = np.array(
        [[0.2, -0.4, 0.1, 0.0, -0.2], [0.3, 0.5, -0.7, 0.1, 0.4]],
        dtype=np.float64,
    )
    focal_y = np.array([2, 1], dtype=np.int64)
    gamma = float(gates["focal_gamma"])
    _close(
        "focal",
        focal_grad(focal_logits, focal_y, gamma),
        _finite_difference(lambda block: focal_loss(block, focal_y, gamma), focal_logits),
        1e-5,
    )
    soft_target = np.array(
        [[0.7, 0.3, 0.0, 0.0, 0.0], [0.0, 0.0, 0.2, 0.2, 0.6]],
        dtype=np.float64,
    )
    _close(
        "soft CE",
        soft_ce_grad(focal_logits, soft_target),
        _finite_difference(lambda block: soft_ce_loss(block, soft_target), focal_logits),
        1e-5,
    )
    rng = np.random.default_rng(123)
    embed = rng.normal(size=(6, 3))
    embed_y = np.array([0, 0, 1, 1, 2, 2], dtype=np.int64)
    temperature = float(gates["infonce_temperature"])
    _loss, analytic = infonce_loss_and_grad(embed, embed_y, temperature)
    numeric = _finite_difference(
        lambda block: infonce_loss_and_grad(block, embed_y, temperature)[0],
        embed,
    )
    _close("InfoNCE", analytic, numeric, 1e-4)
    if not np.isfinite(_loss):
        raise RuntimeError("InfoNCE loss was not finite")

    local = dict(gates)
    salts = dict(gates["fit_salt"]) if isinstance(gates["fit_salt"], dict) else {}
    salts = dict(salts)
    salts.update(
        {
            "algebra_hinge": 101,
            "algebra_focal": 102,
            "algebra_soft_ce": 103,
            "algebra_infonce": 104,
        }
    )
    local["fit_salt"] = salts
    toy_rng = np.random.default_rng(12345)
    toy_x = []
    toy_y = []
    for law in range(N_LAWS):
        center = np.zeros(8, dtype=np.float64)
        center[law] = 4.0
        toy_x.append(center + toy_rng.normal(0.0, 0.05, size=(30, 8)))
        toy_y.append(np.full(30, law, dtype=np.int64))
    features = np.concatenate(toy_x, axis=0)
    labels = np.concatenate(toy_y, axis=0)
    for loss_name in ("hinge", "focal", "soft_ce"):
        if loss_name == "hinge":
            acc = _toy_accuracy("hinge", features, labels, local)
        elif loss_name == "focal":
            acc = _toy_accuracy("focal", features, labels, local)
        elif loss_name == "soft_ce":
            acc = _toy_accuracy("soft_ce", features, labels, local)
        else:
            never: Never = loss_name
            raise AssertionError(never)
        if acc < 0.95:
            raise RuntimeError(f"{loss_name} did not fit an easy cluster (acc={acc:.3f})")
    info_params = fit_infonce(features, labels, local, 0, "algebra_infonce", features.shape[1])
    embedded = project_embeddings(info_params, features, features.shape[1])
    info_hat = argmax_pick(cosine_to_prototypes(embedded, class_prototypes(embedded, labels, N_LAWS)))
    info_acc = float((info_hat == labels).mean())
    if info_acc < 0.95:
        raise RuntimeError(f"InfoNCE did not fit an easy cluster (acc={info_acc:.3f})")
