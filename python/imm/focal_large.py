"""Focal and plain cross-entropy on an EmbMiddle-scale step readout.

The trunk matches the scale-bakeoff large EmbMiddle: two GELU hidden layers
of width 1024. The last layer is a 5-way law head. The query is the unlabeled
pair, or one frame in the ablation. It has no mode bit and no law id.
Training may use k as the loss target. Test rows never enter the fit.
"""

from __future__ import annotations

from typing import Literal, Never

import numpy as np

from imm.geometry_world import apply_law, build_world, decode, rebuild

N_LAWS = 5
LossName = Literal["focal", "ce"]


def embmiddle_param_count(d: int, hidden: int) -> int:
    """Parameter count of EmbMiddle: Linear-GELU-Linear-GELU-Linear, d to d."""
    return (d * hidden + hidden) + (hidden * hidden + hidden) + (hidden * d + d)


def classifier_param_count(in_dim: int, hidden: int, n_laws: int) -> int:
    """Same depth and hidden width, with a law head instead of a d-dimensional output."""
    return (in_dim * hidden + hidden) + (hidden * hidden + hidden) + (hidden * n_laws + n_laws)


def erf_approx(x: np.ndarray) -> np.ndarray:
    """Abramowitz and Stegun 7.1.26. Absolute error is about 1.5e-7."""
    sign = np.sign(x)
    ax = np.abs(x)
    t = 1.0 / (1.0 + 0.3275911 * ax)
    poly = (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t
    return sign * (1.0 - poly * np.exp(-ax * ax))


def gelu(x: np.ndarray) -> np.ndarray:
    return 0.5 * x * (1.0 + erf_approx(x / np.sqrt(2.0)))


def gelu_prime(x: np.ndarray) -> np.ndarray:
    cdf = 0.5 * (1.0 + erf_approx(x / np.sqrt(2.0)))
    pdf = np.exp(-0.5 * x * x) / np.sqrt(2.0 * np.pi)
    return cdf + x * pdf


def softmax_probs(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=1, keepdims=True)


def focal_loss(logits: np.ndarray, y: np.ndarray, gamma: float) -> float:
    target = np.asarray(y, dtype=np.int64)
    prob = softmax_probs(logits)
    p_y = prob[np.arange(len(target)), target]
    log_p = np.log(np.clip(p_y, 1e-12, 1.0))
    return float(-np.mean(np.power(1.0 - p_y, gamma) * log_p))


def focal_grad(logits: np.ndarray, y: np.ndarray, gamma: float) -> np.ndarray:
    """Mean gradient of -(1 - p_y)^gamma log p_y through a temperature-1 softmax."""
    if gamma <= 0.0:
        raise ValueError("focal gamma must be positive")
    target = np.asarray(y, dtype=np.int64)
    prob = softmax_probs(logits)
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


def ce_loss(logits: np.ndarray, y: np.ndarray) -> float:
    target = np.asarray(y, dtype=np.int64)
    prob = softmax_probs(logits)
    p_y = prob[np.arange(len(target)), target]
    return float(-np.mean(np.log(np.clip(p_y, 1e-12, 1.0))))


def ce_grad(logits: np.ndarray, y: np.ndarray) -> np.ndarray:
    target = np.asarray(y, dtype=np.int64)
    prob = softmax_probs(logits)
    one_hot = np.zeros_like(prob)
    one_hot[np.arange(len(target)), target] = 1.0
    return (prob - one_hot) / float(len(target))


def require_unlabeled_width(features: np.ndarray, width: int) -> None:
    if features.ndim != 2:
        raise RuntimeError("input width does not match the unlabeled geometry")
    if int(features.shape[1]) == width + N_LAWS:
        raise RuntimeError("mode channel leaked into the fit")
    if int(features.shape[1]) != width:
        raise RuntimeError("input width does not match the unlabeled geometry")


def _fit_rng(gates: dict[str, object], seed: int, arm: str) -> np.random.Generator:
    salts = gates["fit_salt"]
    if not isinstance(salts, dict) or arm not in salts:
        raise KeyError(f"fit salt missing for {arm}")
    return np.random.default_rng(int(seed) + int(gates["init_salt"]) + int(salts[arm]))


def _kaiming_uniform(rng: np.random.Generator, fan_in: int, shape: tuple[int, ...]) -> np.ndarray:
    """PyTorch nn.Linear weight init: uniform(-1/sqrt(fan_in), 1/sqrt(fan_in))."""
    bound = 1.0 / np.sqrt(float(fan_in))
    return rng.uniform(-bound, bound, size=shape).astype(np.float64)


def init_params(
    rng: np.random.Generator,
    in_dim: int,
    hidden: int,
    n_laws: int,
) -> dict[str, np.ndarray]:
    return {
        "w1": _kaiming_uniform(rng, in_dim, (in_dim, hidden)),
        "b1": _kaiming_uniform(rng, in_dim, (hidden,)),
        "w2": _kaiming_uniform(rng, hidden, (hidden, hidden)),
        "b2": _kaiming_uniform(rng, hidden, (hidden,)),
        "w3": _kaiming_uniform(rng, hidden, (hidden, n_laws)),
        "b3": _kaiming_uniform(rng, hidden, (n_laws,)),
    }


def param_count(params: dict[str, np.ndarray]) -> int:
    return int(sum(value.size for value in params.values()))


def forward(
    params: dict[str, np.ndarray],
    x: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    pre1 = x @ params["w1"] + params["b1"]
    hidden1 = gelu(pre1)
    pre2 = hidden1 @ params["w2"] + params["b2"]
    hidden2 = gelu(pre2)
    logits = hidden2 @ params["w3"] + params["b3"]
    return pre1, hidden1, pre2, hidden2, logits


def logits_of(params: dict[str, np.ndarray], features: np.ndarray, width: int) -> np.ndarray:
    require_unlabeled_width(features, width)
    _pre1, _h1, _pre2, _h2, logits = forward(params, np.asarray(features, dtype=np.float64))
    return logits


def _loss_grad(loss: LossName, logits: np.ndarray, y: np.ndarray, gamma: float) -> np.ndarray:
    if loss == "focal":
        return focal_grad(logits, y, gamma)
    if loss == "ce":
        return ce_grad(logits, y)
    never: Never = loss
    raise AssertionError(never)


def backward(
    params: dict[str, np.ndarray],
    x: np.ndarray,
    pre1: np.ndarray,
    hidden1: np.ndarray,
    pre2: np.ndarray,
    hidden2: np.ndarray,
    grad_logits: np.ndarray,
) -> dict[str, np.ndarray]:
    grad_w3 = hidden2.T @ grad_logits
    grad_b3 = grad_logits.sum(axis=0)
    grad_hidden2 = grad_logits @ params["w3"].T
    grad_pre2 = grad_hidden2 * gelu_prime(pre2)
    grad_w2 = hidden1.T @ grad_pre2
    grad_b2 = grad_pre2.sum(axis=0)
    grad_hidden1 = grad_pre2 @ params["w2"].T
    grad_pre1 = grad_hidden1 * gelu_prime(pre1)
    grad_w1 = x.T @ grad_pre1
    grad_b1 = grad_pre1.sum(axis=0)
    return {
        "w1": grad_w1,
        "b1": grad_b1,
        "w2": grad_w2,
        "b2": grad_b2,
        "w3": grad_w3,
        "b3": grad_b3,
    }


def _adamw_apply(
    params: dict[str, np.ndarray],
    grads: dict[str, np.ndarray],
    moment: dict[str, np.ndarray],
    second: dict[str, np.ndarray],
    step: int,
    gates: dict[str, object],
) -> None:
    """Decoupled AdamW, the public EmbMiddle optimizer, on every parameter."""
    beta1 = float(gates["adam_beta1"])
    beta2 = float(gates["adam_beta2"])
    eps = float(gates["adam_eps"])
    lr = float(gates["lr"])
    wd = float(gates["weight_decay"])
    for name, grad in grads.items():
        moment[name] = beta1 * moment[name] + (1.0 - beta1) * grad
        second[name] = beta2 * second[name] + (1.0 - beta2) * (grad * grad)
        bias1 = 1.0 - beta1**step
        bias2 = 1.0 - beta2**step
        step_size = lr / bias1
        denom = np.sqrt(second[name]) / np.sqrt(bias2) + eps
        params[name] *= 1.0 - lr * wd
        params[name] -= step_size * moment[name] / denom


def fit_classifier(
    loss: LossName,
    features: np.ndarray,
    y: np.ndarray,
    gates: dict[str, object],
    seed: int,
    arm: str,
    width: int,
) -> dict[str, np.ndarray]:
    """Minibatch AdamW. The lattice is not a parameter. k is a target, not an input."""
    require_unlabeled_width(features, width)
    x = np.asarray(features, dtype=np.float64)
    target = np.asarray(y, dtype=np.int64)
    if target.shape != (x.shape[0],):
        raise ValueError("loss target must be one law index per row")
    if not np.isin(target, (0, 1, 2, 3, 4)).all():
        raise ValueError("loss target is not a law index in 0..4")
    hidden = int(gates["geom_hidden"])
    n_laws = int(gates["n_laws"])
    rng = _fit_rng(gates, seed, arm)
    params = init_params(rng, width, hidden, n_laws)
    expected = classifier_param_count(width, hidden, n_laws)
    if param_count(params) != expected:
        raise RuntimeError("classifier parameter count drifted")
    moment = {name: np.zeros_like(value) for name, value in params.items()}
    second = {name: np.zeros_like(value) for name, value in params.items()}
    batch = int(gates["batch_size"])
    gamma = float(gates["focal_gamma"])
    step = 0
    n = x.shape[0]
    for _epoch in range(int(gates["train_epochs"])):
        order = rng.permutation(n)
        for start in range(0, n, batch):
            step += 1
            idx = order[start : start + batch]
            xb = x[idx]
            yb = target[idx]
            pre1, hidden1, pre2, hidden2, logits = forward(params, xb)
            grad_logits = _loss_grad(loss, logits, yb, gamma)
            grads = backward(params, xb, pre1, hidden1, pre2, hidden2, grad_logits)
            _adamw_apply(params, grads, moment, second, step, gates)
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


def algebra_checks(gates: dict[str, object]) -> None:
    """Loss, GELU, width, and parameter-count identities. No campaign seed is fit."""
    d = int(gates["frame_d"])
    hidden = int(gates["geom_hidden"])
    d_mu = int(gates["d_mu"])
    d_slot = int(gates["d_slot"])
    if d_mu + d_slot != d:
        raise RuntimeError("frame dimension is not μ plus σ")
    if embmiddle_param_count(d, hidden) != int(gates["embmiddle_reference_params"]):
        raise RuntimeError("EmbMiddle reference parameter count drifted")
    if classifier_param_count(d * 2, hidden, N_LAWS) != int(gates["classifier_step_params"]):
        raise RuntimeError("step-head parameter count drifted")
    if classifier_param_count(d, hidden, N_LAWS) != int(gates["classifier_point_params"]):
        raise RuntimeError("point-head parameter count drifted")
    if int(gates["public_fair_d"]) != 64 or int(gates["public_fair_hidden"]) != 256:
        raise RuntimeError("public fair EmbMiddle citation drifted")
    if str(gates["scale_point"]) != "large":
        raise RuntimeError("this run is not the large bake-off point")
    try:
        require_unlabeled_width(np.zeros((2, d * 2 + N_LAWS), dtype=np.float64), d * 2)
    except RuntimeError:
        rejected = True
    else:
        rejected = False
    if not rejected:
        raise RuntimeError("a mode-width feature was accepted")

    probe = np.array([0.0], dtype=np.float64)
    if abs(float(gelu_prime(probe)[0]) - 0.5) > 1e-12:
        raise RuntimeError("GELU derivative at 0 is not 1/2")
    grid = np.linspace(-1.5, 1.5, 7).astype(np.float64)
    _close("gelu", gelu_prime(grid), _finite_difference(lambda block: float(gelu(block).sum()), grid), 1e-6)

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
    ce_y = np.array([0, 3], dtype=np.int64)
    _close(
        "cross-entropy",
        ce_grad(focal_logits, ce_y),
        _finite_difference(lambda block: ce_loss(block, ce_y), focal_logits),
        1e-5,
    )

    rng = np.random.default_rng(11)
    tiny = init_params(rng, 4, 3, N_LAWS)
    batch = rng.normal(size=(5, 4))
    labels = np.array([0, 1, 2, 3, 4], dtype=np.int64)

    def tiny_loss(w1: np.ndarray) -> float:
        local = dict(tiny)
        local["w1"] = w1
        _p1, _h1, _p2, _h2, logits = forward(local, batch)
        return focal_loss(logits, labels, gamma)

    pre1, hidden1, pre2, hidden2, logits = forward(tiny, batch)
    analytic = backward(tiny, batch, pre1, hidden1, pre2, hidden2, focal_grad(logits, labels, gamma))
    _close("trunk", analytic["w1"], _finite_difference(tiny_loss, tiny["w1"], 1e-5), 1e-4)

    world = build_world(0, gates)
    c = np.array([0, 1], dtype=np.int64)
    s = np.array([1, 4], dtype=np.int64)
    k = np.array([0, 4], dtype=np.int64)
    before = rebuild(world, c, s)
    c2, s2 = apply_law(c, s, k, int(world["n_cab"]), int(gates["n_slots"]))
    after = rebuild(world, c2, s2)
    dec_c, dec_s = decode(world, before)
    if not np.array_equal(dec_c, c) or not np.array_equal(dec_s, s):
        raise RuntimeError("clean decode failed in the large frame")
    if after.shape[1] != d or before.shape[1] != d:
        raise RuntimeError("rebuild width is not the large frame")

    local = dict(gates)
    local["geom_hidden"] = 16
    local["train_epochs"] = 25
    local["batch_size"] = 32
    salts = dict(gates["fit_salt"]) if isinstance(gates["fit_salt"], dict) else {}
    salts = dict(salts)
    salts["algebra_focal"] = 201
    salts["algebra_ce"] = 202
    local["fit_salt"] = salts
    toy_rng = np.random.default_rng(12345)
    toy_x = []
    toy_y = []
    for law in range(N_LAWS):
        center = np.zeros(8, dtype=np.float64)
        center[law] = 3.0
        toy_x.append(center + toy_rng.normal(0.0, 0.05, size=(40, 8)))
        toy_y.append(np.full(40, law, dtype=np.int64))
    features = np.concatenate(toy_x, axis=0)
    toy_labels = np.concatenate(toy_y, axis=0)
    for loss_name, arm in (("focal", "algebra_focal"), ("ce", "algebra_ce")):
        if loss_name == "focal":
            params = fit_classifier("focal", features, toy_labels, local, 0, arm, 8)
        elif loss_name == "ce":
            params = fit_classifier("ce", features, toy_labels, local, 0, arm, 8)
        else:
            never: Never = loss_name
            raise AssertionError(never)
        pred = softmax_probs(logits_of(params, features, 8)).argmax(axis=1)
        acc = float((pred == toy_labels).mean())
        if acc < 0.95:
            raise RuntimeError(f"{loss_name} did not fit an easy cluster (acc={acc:.3f})")
