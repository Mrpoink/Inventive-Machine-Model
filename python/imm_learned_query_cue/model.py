"""Writer, demo encoder, and linear chooser.

Eval uses the writer and the chooser only. The demo encoder is a training
target. Nothing here indexes a planted direction by the true law.
"""

from __future__ import annotations

import hashlib
import inspect

import numpy as np

EVAL_KEYS = ("Ww1", "bw1", "Ww2", "bw2", "Wc", "bc")
WRITER_KEYS = ("Ww1", "bw1", "Ww2", "bw2")


def init_params(seed: int, gate: dict, d: int) -> dict[str, np.ndarray]:
    rng = np.random.Generator(np.random.PCG64(int(seed) + int(gate["rng_offset"]["init"])))
    h = int(gate["opt"]["hidden"])
    scale = float(gate["opt"]["init_scale"])
    n_laws = int(gate["n_laws"])
    n_demos = int(gate["n_demos"])
    enc_in = n_demos * d

    def gauss(shape: tuple[int, ...]) -> np.ndarray:
        return rng.normal(0.0, scale, size=shape).astype(np.float64)

    return {
        "Ww1": gauss((h, d)),
        "bw1": np.zeros(h, dtype=np.float64),
        "Ww2": gauss((d, h)),
        "bw2": np.zeros(d, dtype=np.float64),
        "Wc": np.zeros((n_laws, d), dtype=np.float64),
        "bc": np.zeros(n_laws, dtype=np.float64),
        "Ew1": gauss((h, enc_in)),
        "Eb1": np.zeros(h, dtype=np.float64),
        "Ew2": gauss((d, h)),
        "Eb2": np.zeros(d, dtype=np.float64),
        "Hd": gauss((n_laws, d)),
        "bd": np.zeros(n_laws, dtype=np.float64),
    }


def _tanh_mlp(
    x: np.ndarray, w1: np.ndarray, b1: np.ndarray, w2: np.ndarray, b2: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    pre_h = x @ w1.T + b1
    hidden = np.tanh(pre_h)
    pre_y = hidden @ w2.T + b2
    out = np.tanh(pre_y)
    return out, hidden, pre_y


def writer_mark(params: dict[str, np.ndarray], x: np.ndarray) -> np.ndarray:
    mark, _, _ = _tanh_mlp(x, params["Ww1"], params["bw1"], params["Ww2"], params["bw2"])
    return mark


def eval_marked_query(
    params: dict[str, np.ndarray], x: np.ndarray, alpha: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return mark, marked query, logits. Inputs are params, x, and a scalar alpha."""
    mark = writer_mark(params, x)
    query = x + float(alpha) * mark
    logits = query @ params["Wc"].T + params["bc"]
    return mark, query, logits


def predict(logits: np.ndarray) -> np.ndarray:
    return np.argmax(logits, axis=1).astype(np.int64)


def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=1, keepdims=True)


def margins(probs: np.ndarray, chosen: np.ndarray) -> np.ndarray:
    taken = probs[np.arange(probs.shape[0]), chosen]
    masked = probs.copy()
    masked[np.arange(probs.shape[0]), chosen] = -1.0
    rival = np.max(masked, axis=1)
    return taken - rival


def _ce_grad(logits: np.ndarray, labels: np.ndarray) -> tuple[float, np.ndarray]:
    probs = softmax(logits)
    n = logits.shape[0]
    picked = probs[np.arange(n), labels]
    loss = float(-np.mean(np.log(np.clip(picked, 1e-30, 1.0))))
    grad = probs.copy()
    grad[np.arange(n), labels] -= 1.0
    grad /= n
    return loss, grad


def _mlp_backward(
    x: np.ndarray,
    hidden: np.ndarray,
    out: np.ndarray,
    d_out: np.ndarray,
    w2: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    d_pre_y = d_out * (1.0 - out * out)
    dw2 = d_pre_y.T @ hidden
    db2 = np.sum(d_pre_y, axis=0)
    d_hidden = d_pre_y @ w2
    d_pre_h = d_hidden * (1.0 - hidden * hidden)
    dw1 = d_pre_h.T @ x
    db1 = np.sum(d_pre_h, axis=0)
    return dw1, db1, dw2, db2


def forward_losses(
    params: dict[str, np.ndarray],
    x: np.ndarray,
    demo_in: np.ndarray,
    labels: np.ndarray,
    alpha: float,
    gate: dict,
    use_writer: bool,
) -> tuple[float, dict[str, np.ndarray], dict[str, float]]:
    """Mean losses and analytic gradients. Demo targets are stop-gradient."""
    weights = gate["loss"]
    zero = {key: np.zeros_like(val) for key, val in params.items()}
    if not use_writer:
        logits = x @ params["Wc"].T + params["bc"]
        loss, d_logits = _ce_grad(logits, labels)
        zero["Wc"] = d_logits.T @ x
        zero["bc"] = np.sum(d_logits, axis=0)
        return loss, zero, {"ce": loss, "match": 0.0, "demo_ce": 0.0, "total": loss}

    mark, w_hidden, _ = _tanh_mlp(
        x, params["Ww1"], params["bw1"], params["Ww2"], params["bw2"]
    )
    target, e_hidden, _ = _tanh_mlp(
        demo_in, params["Ew1"], params["Eb1"], params["Ew2"], params["Eb2"]
    )
    query = x + float(alpha) * mark
    logits = query @ params["Wc"].T + params["bc"]
    ce, d_logits = _ce_grad(logits, labels)
    d_query = d_logits @ params["Wc"]
    d_mark_ce = float(alpha) * d_query

    diff = mark - target
    match = float(np.mean(diff * diff))
    d_mark_match = (2.0 * diff) / float(diff.size)

    demo_logits = target @ params["Hd"].T + params["bd"]
    demo_ce, d_demo_logits = _ce_grad(demo_logits, labels)
    d_target = d_demo_logits @ params["Hd"]

    d_mark = float(weights["ce"]) * d_mark_ce + float(weights["match"]) * d_mark_match
    dw1, db1, dw2, db2 = _mlp_backward(x, w_hidden, mark, d_mark, params["Ww2"])
    ew1, eb1, ew2, eb2 = _mlp_backward(
        demo_in, e_hidden, target, float(weights["demo_ce"]) * d_target, params["Ew2"]
    )
    zero["Ww1"] = dw1
    zero["bw1"] = db1
    zero["Ww2"] = dw2
    zero["bw2"] = db2
    zero["Wc"] = float(weights["ce"]) * (d_logits.T @ query)
    zero["bc"] = float(weights["ce"]) * np.sum(d_logits, axis=0)
    zero["Ew1"] = ew1
    zero["Eb1"] = eb1
    zero["Ew2"] = ew2
    zero["Eb2"] = eb2
    zero["Hd"] = float(weights["demo_ce"]) * (d_demo_logits.T @ target)
    zero["bd"] = float(weights["demo_ce"]) * np.sum(d_demo_logits, axis=0)
    total = (
        float(weights["ce"]) * ce
        + float(weights["match"]) * match
        + float(weights["demo_ce"]) * demo_ce
    )
    return total, zero, {"ce": ce, "match": match, "demo_ce": demo_ce, "total": total}


def adam_fit(
    params: dict[str, np.ndarray],
    x: np.ndarray,
    demo_in: np.ndarray,
    labels: np.ndarray,
    alpha: float,
    gate: dict,
    use_writer: bool,
) -> dict[str, float]:
    opt = gate["opt"]
    lr = float(opt["lr"])
    b1 = float(opt["beta1"])
    b2 = float(opt["beta2"])
    eps = float(opt["eps"])
    wd = float(opt["weight_decay"])
    steps = int(opt["steps"])
    moment = {key: np.zeros_like(val) for key, val in params.items()}
    second = {key: np.zeros_like(val) for key, val in params.items()}
    last: dict[str, float] = {}
    for step in range(1, steps + 1):
        _loss, grads, parts = forward_losses(
            params, x, demo_in, labels, alpha, gate, use_writer
        )
        b1t = 1.0 - b1**step
        b2t = 1.0 - b2**step
        for key in params:
            grad = grads[key] + wd * params[key]
            moment[key] = b1 * moment[key] + (1.0 - b1) * grad
            second[key] = b2 * second[key] + (1.0 - b2) * (grad * grad)
            update = (moment[key] / b1t) / (np.sqrt(second[key] / b2t) + eps)
            params[key] = params[key] - lr * update
        last = parts
    return last


def score_split(
    params: dict[str, np.ndarray],
    x: np.ndarray,
    labels: np.ndarray,
    alpha: float,
    use_writer: bool,
) -> dict[str, float | int | np.ndarray]:
    if use_writer:
        _mark, _query, logits = eval_marked_query(params, x, alpha)
    else:
        logits = x @ params["Wc"].T + params["bc"]
    chosen = predict(logits)
    probs = softmax(logits)
    margin = margins(probs, chosen)
    correct = int(np.sum(chosen == labels))
    n = int(labels.shape[0])
    return {
        "correct": correct,
        "n": n,
        "accuracy": correct / n,
        "mean_margin": float(np.mean(margin)),
        "pred": chosen,
        "logits": logits,
    }


def demo_head_accuracy(
    params: dict[str, np.ndarray], demo_in: np.ndarray, labels: np.ndarray
) -> float:
    target, _, _ = _tanh_mlp(
        demo_in, params["Ew1"], params["Eb1"], params["Ew2"], params["Eb2"]
    )
    logits = target @ params["Hd"].T + params["bd"]
    chosen = predict(logits)
    return float(np.mean(chosen == labels))


def assert_eval_is_query_only() -> None:
    mark_params = set(inspect.signature(writer_mark).parameters)
    eval_params = set(inspect.signature(eval_marked_query).parameters)
    if mark_params != {"params", "x"}:
        raise RuntimeError(f"writer_mark parameters are {sorted(mark_params)}")
    if eval_params != {"params", "x", "alpha"}:
        raise RuntimeError(f"eval_marked_query parameters are {sorted(eval_params)}")


def invariance_max_abs(params: dict[str, np.ndarray], x: np.ndarray, alpha: float) -> float:
    """The mark and the logits are a function of x, the weights, and alpha."""
    mark_a, _, logits_a = eval_marked_query(params, x, alpha)
    x_copy = np.array(x, copy=True)
    x_copy += 0.0
    mark_b, _, logits_b = eval_marked_query(params, x_copy, alpha)
    mark_gap = float(np.max(np.abs(mark_a - mark_b)))
    logit_gap = float(np.max(np.abs(logits_a - logits_b)))
    return max(mark_gap, logit_gap)


def mark_dropped_gap(params: dict[str, np.ndarray], x: np.ndarray) -> float:
    _mark, _query, logits = eval_marked_query(params, x, 0.0)
    direct = x @ params["Wc"].T + params["bc"]
    return float(np.max(np.abs(logits - direct)))


def _set_one(params: dict[str, np.ndarray], key: str, index: tuple[int, ...], value: float) -> None:
    params[key][index] = value


def _nudge(
    params: dict[str, np.ndarray],
    key: str,
    index: tuple[int, ...],
    eps: float,
    fn,
) -> float:
    original = float(params[key][index])
    _set_one(params, key, index, original + eps)
    plus = float(fn())
    _set_one(params, key, index, original - eps)
    minus = float(fn())
    _set_one(params, key, index, original)
    return (plus - minus) / (2.0 * eps)


def probe_gradients(gate: dict) -> float:
    """Max absolute gap between analytic and centered finite-difference gradients.

    The match target is stop-gradient, so encoder weights are checked against
    the demo loss only. A second backward with the match weight at zero must
    leave those encoder gradients unchanged.
    """
    rng = np.random.default_rng(123)
    d = 5
    h = 4
    n = 6
    n_laws = int(gate["n_laws"])
    n_demos = int(gate["n_demos"])
    tiny = dict(gate)
    opt = dict(gate["opt"])
    opt["hidden"] = h
    tiny["opt"] = opt
    params = init_params(123, tiny, d)
    params["Wc"] = rng.normal(0.0, 0.05, size=params["Wc"].shape).astype(np.float64)
    params["bc"] = rng.normal(0.0, 0.05, size=params["bc"].shape).astype(np.float64)
    x = rng.normal(size=(n, d)).astype(np.float64)
    demo_in = rng.normal(size=(n, n_demos * d)).astype(np.float64)
    labels = rng.integers(0, n_laws, size=n)
    alpha = 1.0
    _loss, grads, _parts = forward_losses(params, x, demo_in, labels, alpha, gate, True)

    def total() -> float:
        value, _grad, _part = forward_losses(params, x, demo_in, labels, alpha, gate, True)
        return value

    def weighted_query_and_demo() -> float:
        _value, _grad, parts = forward_losses(params, x, demo_in, labels, alpha, gate, True)
        return float(gate["loss"]["ce"]) * float(parts["ce"]) + float(gate["loss"]["demo_ce"]) * float(
            parts["demo_ce"]
        )

    eps = 1e-6
    worst = 0.0
    for key, index in (("Ww1", (0, 0)), ("bw1", (1,)), ("Wc", (2, 1)), ("Hd", (3, 0)), ("bd", (4,))):
        numeric = _nudge(params, key, index, eps, total)
        worst = max(worst, abs(numeric - float(grads[key][index])))
    numeric_encoder = _nudge(params, "Ew1", (0, 1), eps, weighted_query_and_demo)
    worst = max(worst, abs(numeric_encoder - float(grads["Ew1"][(0, 1)])))

    nomatch = dict(gate)
    nomatch["loss"] = dict(gate["loss"])
    nomatch["loss"]["match"] = 0.0
    _loss2, grads_nomatch, _parts2 = forward_losses(params, x, demo_in, labels, alpha, nomatch, True)
    worst = max(worst, float(np.max(np.abs(grads["Ew1"] - grads_nomatch["Ew1"]))))
    worst = max(worst, float(np.max(np.abs(grads["Ew2"] - grads_nomatch["Ew2"]))))

    def part(which: str) -> float:
        _value, _grad, parts = forward_losses(params, x, demo_in, labels, alpha, gate, True)
        return float(parts[which])

    worst = max(worst, abs(_nudge(params, "Ww1", (0, 0), eps, lambda: part("demo_ce"))))
    worst = max(worst, abs(_nudge(params, "Ew1", (0, 0), eps, lambda: part("ce"))))
    return worst


def params_bytes_hash(params: dict[str, np.ndarray]) -> str:
    digest = hashlib.sha256()
    for key in sorted(params):
        digest.update(key.encode())
        arr = np.ascontiguousarray(params[key])
        digest.update(str(arr.shape).encode())
        digest.update(str(arr.dtype).encode())
        digest.update(arr.tobytes())
    return digest.hexdigest()
