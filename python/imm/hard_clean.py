"""Algorithmic hardness on a clean unlabeled step.

Hard-example mining, a gamma/temperature curriculum, label smoothing plus
soft-s, and a gradient penalty on teacher ties. The training features are the
clean concat. Nothing in this module adds noise to an input. Test queries
stay unlabeled: no mode bit, no law name, and no oracle k.
"""

from __future__ import annotations

from typing import Literal, Never

import numpy as np

from imm.ce_sidecar import argmax_pick, explained_step_scores, require_unlabeled_width, softmax_probs
from imm.step_losses import (
    _adam_apply,
    _apply_hidden_grad,
    _check_hard_target,
    _finite_difference,
    _fit_seed,
    _init_mlp,
    _logits,
    focal_grad,
    focal_loss,
    soft_ce_grad,
    soft_ce_loss,
)

FitKind = Literal["hard_mine", "curriculum", "smooth_soft_s", "tie_penalty"]


def _one_hot(y: np.ndarray, n_laws: int) -> np.ndarray:
    return np.eye(n_laws, dtype=np.float64)[_check_hard_target(y)]


def _progress(epoch: int, epochs: int) -> float:
    if epochs < 2:
        raise ValueError("a curriculum needs at least two epochs")
    if epoch < 1 or epoch > epochs:
        raise ValueError("epoch is outside the locked schedule")
    return (epoch - 1) / (epochs - 1)


def curriculum_gamma(epoch: int, epochs: int, gamma_end: float) -> float:
    """Linear schedule from 0 on the first epoch to gamma_end on the last."""
    if gamma_end < 0.0:
        raise ValueError("curriculum gamma end must be non-negative")
    return float(gamma_end) * _progress(epoch, epochs)


def curriculum_temperature(epoch: int, epochs: int, start: float, end: float) -> float:
    """Linear schedule from start on the first epoch to end on the last."""
    if start <= 0.0 or end <= 0.0:
        raise ValueError("curriculum temperature must stay positive")
    progress = _progress(epoch, epochs)
    return float(start) + (float(end) - float(start)) * progress


def curriculum_loss(logits: np.ndarray, y: np.ndarray, gamma: float, temperature: float) -> float:
    """Focal CE on softmax(logits / temperature). Gamma 0 is plain CE."""
    if temperature <= 0.0:
        raise ValueError("curriculum temperature must be positive")
    scaled = np.asarray(logits, dtype=np.float64) / float(temperature)
    hard = _check_hard_target(y)
    if gamma == 0.0:
        return soft_ce_loss(scaled, _one_hot(hard, int(logits.shape[1])))
    if gamma > 0.0:
        return focal_loss(scaled, hard, gamma)
    raise ValueError("curriculum gamma must be non-negative")


def curriculum_grad(logits: np.ndarray, y: np.ndarray, gamma: float, temperature: float) -> np.ndarray:
    """Gradient of curriculum_loss with respect to the raw logits."""
    if temperature <= 0.0:
        raise ValueError("curriculum temperature must be positive")
    scaled = np.asarray(logits, dtype=np.float64) / float(temperature)
    hard = _check_hard_target(y)
    if gamma == 0.0:
        grad_scaled = soft_ce_grad(scaled, _one_hot(hard, int(logits.shape[1])))
    elif gamma > 0.0:
        grad_scaled = focal_grad(scaled, hard, gamma)
    else:
        raise ValueError("curriculum gamma must be non-negative")
    return grad_scaled / float(temperature)


def smoothed_hard(y: np.ndarray, n_laws: int, eps: float) -> np.ndarray:
    """(1 - eps) * one_hot + eps / n_laws. eps is the locked smoothing mass."""
    if eps < 0.0 or eps > 1.0:
        raise ValueError("label smoothing epsilon must lie in [0, 1]")
    hard = _one_hot(y, n_laws)
    return (1.0 - float(eps)) * hard + float(eps) / float(n_laws)


def smooth_soft_loss(logits: np.ndarray, y: np.ndarray, teacher: np.ndarray, eps: float) -> float:
    """Sum of mean CE to the smoothed hard label and mean CE to soft-s.

    There is no mixing weight. The two means are added.
    """
    n_laws = int(logits.shape[1])
    smooth = smoothed_hard(y, n_laws, eps)
    soft = np.asarray(teacher, dtype=np.float64)
    return soft_ce_loss(logits, smooth) + soft_ce_loss(logits, soft)


def smooth_soft_grad(logits: np.ndarray, y: np.ndarray, teacher: np.ndarray, eps: float) -> np.ndarray:
    """Sum of the two mean gradients."""
    n_laws = int(logits.shape[1])
    smooth = smoothed_hard(y, n_laws, eps)
    soft = np.asarray(teacher, dtype=np.float64)
    return soft_ce_grad(logits, smooth) + soft_ce_grad(logits, soft)


def teacher_tie_mask(scores: np.ndarray) -> np.ndarray:
    """Rows where two laws share the best rebuild-fit score. Exact collisions."""
    if scores.ndim != 2 or scores.shape[1] < 2:
        raise ValueError("teacher scores must be (item, law)")
    top = scores.max(axis=1, keepdims=True)
    tied = np.abs(scores - top) <= 1e-8
    return tied.sum(axis=1) >= 2


def _gram_quad(w1: np.ndarray, w2: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Per-row squared Frobenius norm of the stopped-ReLU input Jacobian."""
    gram_w1 = w1.T @ w1
    gram_w2 = w2 @ w2.T
    mixed = gram_w1 * gram_w2
    mid = mask @ mixed
    return np.sum(mid * mask, axis=1)


def tie_penalty_value(w1: np.ndarray, w2: np.ndarray, mask: np.ndarray, lam: float, d_in: int) -> float:
    """Mean over tie rows of ||J||_F^2 / d_in, times lambda.

    `mask` is the stopped ReLU pattern on the tie rows, shape (n_tie, hidden).
    """
    if lam < 0.0:
        raise ValueError("tie penalty coefficient must be non-negative")
    if d_in < 1:
        raise ValueError("input width must be positive")
    if len(mask) == 0 or lam == 0.0:
        return 0.0
    quad = _gram_quad(w1, w2, mask)
    return float(lam * np.mean(quad) / float(d_in))


def tie_penalty_grads(
    w1: np.ndarray,
    w2: np.ndarray,
    mask: np.ndarray,
    lam: float,
    d_in: int,
) -> dict[str, np.ndarray]:
    """Gradient of the tie penalty. The ReLU mask is treated as constant."""
    grad_w1 = np.zeros_like(w1)
    grad_w2 = np.zeros_like(w2)
    if lam == 0.0 or len(mask) == 0:
        return {"w1": grad_w1, "w2": grad_w2}
    gram_w1 = w1.T @ w1
    gram_w2 = w2 @ w2.T
    coincidence = mask.T @ mask
    scale = 2.0 * float(lam) / (float(len(mask)) * float(d_in))
    grad_w1 = scale * (w1 @ (coincidence * gram_w2))
    grad_w2 = scale * ((gram_w1 * coincidence) @ w2)
    return {"w1": grad_w1, "w2": grad_w2}


def _mine_index(logits: np.ndarray, y: np.ndarray, n_keep: int) -> np.ndarray:
    """Hardest rows by cross-entropy. The lowest index wins a CE tie."""
    hard = _check_hard_target(y)
    prob = softmax_probs(logits, 1.0)
    ce = -np.log(np.clip(prob[np.arange(len(hard)), hard], 1e-12, 1.0))
    order = np.lexsort((np.arange(len(hard)), -ce))
    if n_keep < 1 or n_keep > len(hard):
        raise ValueError("mine keep count is outside the batch")
    return order[:n_keep]


def _data_grad(
    kind: FitKind,
    logits: np.ndarray,
    y: np.ndarray,
    teacher: np.ndarray | None,
    gates: dict[str, object],
    epoch: int,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Return the logit gradient and, for mining, the row index it was taken on.

    A None index means the gradient is the full-batch mean.
    """
    hard = _check_hard_target(y)
    n_laws = int(gates["n_laws"])
    epochs = int(gates["train_epochs"])
    if kind == "hard_mine":
        warmup = int(gates["mine_warmup_epochs"])
        if epoch <= warmup:
            return soft_ce_grad(logits, _one_hot(hard, n_laws)), None
        n_keep = len(hard) // 2
        if float(gates["mine_keep_fraction"]) != 0.5:
            raise RuntimeError("mine keep fraction is not one half")
        chosen = _mine_index(logits, hard, n_keep)
        grad = soft_ce_grad(logits[chosen], _one_hot(hard[chosen], n_laws))
        return grad, chosen
    if kind == "curriculum":
        gamma = curriculum_gamma(epoch, epochs, float(gates["curriculum_gamma_end"]))
        temperature = curriculum_temperature(
            epoch,
            epochs,
            float(gates["curriculum_temperature_start"]),
            float(gates["curriculum_temperature_end"]),
        )
        return curriculum_grad(logits, hard, gamma, temperature), None
    if kind == "smooth_soft_s":
        if teacher is None:
            raise ValueError("label smoothing plus soft-s needs the clean teacher")
        return smooth_soft_grad(logits, hard, teacher, float(gates["label_smooth_eps"])), None
    if kind == "tie_penalty":
        return soft_ce_grad(logits, _one_hot(hard, n_laws)), None
    never: Never = kind
    raise AssertionError(never)


def fit_clean(
    kind: FitKind,
    features: np.ndarray,
    y: np.ndarray,
    teacher: np.ndarray | None,
    tie_rows: np.ndarray | None,
    gates: dict[str, object],
    seed: int,
    arm: str,
    width: int,
) -> tuple[dict[str, np.ndarray], dict[str, int]]:
    """Full-batch Adam on clean features. The lattice is not a parameter.

    Mining drops easy rows from the mean after the warmup. The curriculum
    changes gamma and the loss temperature. The tie penalty is added to plain
    CE on rows the teacher already calls a collision. No call adds input noise.
    """
    if bool(gates["train_input_noise"]):
        raise RuntimeError("train input noise is banned")
    require_unlabeled_width(features, width)
    x = np.asarray(features, dtype=np.float64)
    hard = _check_hard_target(y)
    if len(hard) != len(x):
        raise ValueError("labels and features differ in length")
    if kind == "smooth_soft_s":
        if teacher is None or int(teacher.shape[0]) != len(hard):
            raise ValueError("soft-s teacher does not match the training rows")
    tie = np.zeros(len(hard), dtype=bool)
    if kind == "tie_penalty":
        if tie_rows is None or int(len(tie_rows)) != len(hard):
            raise ValueError("tie mask does not match the training rows")
        tie = np.asarray(tie_rows, dtype=bool)
    rng = _fit_seed(gates, seed, arm)
    hidden = int(gates["mlp_hidden"])
    n_laws = int(gates["n_laws"])
    params = _init_mlp(rng, width, hidden, n_laws, float(gates["init_scale"]))
    moment = {name: np.zeros_like(value) for name, value in params.items()}
    second = {name: np.zeros_like(value) for name, value in params.items()}
    l2 = float(gates["l2"])
    lr = float(gates["mlp_lr"])
    lam = float(gates["tie_penalty_lambda"])
    epochs = int(gates["train_epochs"])
    kept = len(hard)
    for epoch in range(1, epochs + 1):
        pre, hidden_h, logits = _logits(params, x)
        grad, chosen = _data_grad(kind, logits, hard, teacher, gates, epoch)
        if chosen is None:
            grads = _apply_hidden_grad(params, x, pre, hidden_h, grad, l2)
            kept = len(hard)
        else:
            grads = _apply_hidden_grad(params, x[chosen], pre[chosen], hidden_h[chosen], grad, l2)
            kept = int(len(chosen))
        if kind == "tie_penalty" and bool(np.any(tie)) and lam > 0.0:
            mask = (pre[tie] > 0.0).astype(np.float64)
            extra = tie_penalty_grads(params["w1"], params["w2"], mask, lam, width)
            grads["w1"] = grads["w1"] + extra["w1"]
            grads["w2"] = grads["w2"] + extra["w2"]
        _adam_apply(params, grads, moment, second, epoch, gates, lr)
    info = {
        "mine_kept_n": int(kept) if kind == "hard_mine" else 0,
        "teacher_tie_n": int(tie.sum()) if kind == "tie_penalty" else 0,
    }
    return params, info


def _direct_row_sq(w1: np.ndarray, w2: np.ndarray, mask_row: np.ndarray) -> float:
    active = w1 * mask_row[None, :]
    jacobian = active @ w2
    return float(np.sum(jacobian * jacobian))


def algebra_checks(gates: dict[str, object]) -> None:
    """Loss identities on toy arrays. This does not score a campaign seed."""
    if bool(gates["train_input_noise"]):
        raise RuntimeError("train input noise is banned")
    if int(gates["mine_warmup_epochs"]) != 60 or float(gates["mine_keep_fraction"]) != 0.5:
        raise RuntimeError("mining schedule drifted")
    if float(gates["label_smooth_eps"]) != 0.1:
        raise RuntimeError("label smoothing epsilon drifted")
    if float(gates["tie_penalty_lambda"]) != 1.0:
        raise RuntimeError("tie penalty coefficient drifted")
    epochs = int(gates["train_epochs"])
    if curriculum_gamma(1, epochs, float(gates["curriculum_gamma_end"])) != 0.0:
        raise RuntimeError("curriculum does not start at gamma 0")
    if curriculum_gamma(epochs, epochs, float(gates["curriculum_gamma_end"])) != float(gates["curriculum_gamma_end"]):
        raise RuntimeError("curriculum does not end at the locked gamma")
    if curriculum_temperature(1, epochs, 2.0, 1.0) != 2.0:
        raise RuntimeError("curriculum does not start at temperature 2")
    if curriculum_temperature(epochs, epochs, 2.0, 1.0) != 1.0:
        raise RuntimeError("curriculum does not end at temperature 1")

    logits = np.array(
        [[0.2, -0.4, 0.1, 0.0, -0.2], [0.3, 0.5, -0.7, 0.1, 0.4], [0.0, 0.2, -0.2, 0.8, -0.4]],
        dtype=np.float64,
    )
    y = np.array([2, 1, 3], dtype=np.int64)
    for gamma, temperature in ((0.0, 2.0), (2.0, 1.0), (1.0, 1.5)):
        analytic = curriculum_grad(logits, y, gamma, temperature)
        numeric = _finite_difference(
            lambda block: curriculum_loss(block, y, gamma, temperature),
            logits,
        )
        if not np.allclose(analytic, numeric, rtol=1e-4, atol=1e-5):
            gap = float(np.max(np.abs(analytic - numeric)))
            raise RuntimeError(f"curriculum gradient disagrees with finite differences (max abs {gap:.3e})")

    teacher = np.array(
        [[0.7, 0.1, 0.2, 0.0, 0.0], [0.0, 0.5, 0.1, 0.2, 0.2], [0.0, 0.0, 0.5, 0.5, 0.0]],
        dtype=np.float64,
    )
    eps = float(gates["label_smooth_eps"])
    smooth = smoothed_hard(y, 5, eps)
    if not np.allclose(smooth.sum(axis=1), 1.0):
        raise RuntimeError("smoothed hard labels do not sum to 1")
    analytic = smooth_soft_grad(logits, y, teacher, eps)
    numeric = _finite_difference(lambda block: smooth_soft_loss(block, y, teacher, eps), logits)
    if not np.allclose(analytic, numeric, rtol=1e-4, atol=1e-5):
        gap = float(np.max(np.abs(analytic - numeric)))
        raise RuntimeError(f"smooth+soft gradient disagrees with finite differences (max abs {gap:.3e})")

    scores = np.array(
        [[1.0, 0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 1.0, 0.0], [0.0, 0.0, 0.5, 0.5, 0.0]],
        dtype=np.float64,
    )
    ties = teacher_tie_mask(scores)
    if ties.tolist() != [False, True, True]:
        raise RuntimeError("teacher tie mask missed a collision or marked a unique row")

    rng = np.random.default_rng(5)
    w1 = rng.normal(0.0, 0.2, size=(6, 4))
    w2 = rng.normal(0.0, 0.2, size=(4, 5))
    mask = (rng.random((3, 4)) > 0.3).astype(np.float64)
    for row in range(len(mask)):
        gram = float(_gram_quad(w1, w2, mask[row : row + 1])[0])
        direct = _direct_row_sq(w1, w2, mask[row])
        if abs(gram - direct) > 1e-8:
            raise RuntimeError("Jacobian gram form disagrees with the explicit product")
    lam = float(gates["tie_penalty_lambda"])
    d_in = int(w1.shape[0])
    grads = tie_penalty_grads(w1, w2, mask, lam, d_in)
    numeric_w1 = _finite_difference(lambda block: tie_penalty_value(block, w2, mask, lam, d_in), w1)
    numeric_w2 = _finite_difference(lambda block: tie_penalty_value(w1, block, mask, lam, d_in), w2)
    if not np.allclose(grads["w1"], numeric_w1, rtol=1e-4, atol=1e-6):
        gap = float(np.max(np.abs(grads["w1"] - numeric_w1)))
        raise RuntimeError(f"tie-penalty W1 gradient disagrees with finite differences (max abs {gap:.3e})")
    if not np.allclose(grads["w2"], numeric_w2, rtol=1e-4, atol=1e-6):
        gap = float(np.max(np.abs(grads["w2"] - numeric_w2)))
        raise RuntimeError(f"tie-penalty W2 gradient disagrees with finite differences (max abs {gap:.3e})")

    ce = np.array([0.2, 0.2, 1.5, 0.2], dtype=np.float64)
    order = np.lexsort((np.arange(len(ce)), -ce))
    if int(order[0]) != 2 or int(order[1]) != 0:
        raise RuntimeError("hard mining did not keep the hardest row, then the lowest index")

    local = dict(gates)
    salts = dict(gates["fit_salt"]) if isinstance(gates["fit_salt"], dict) else {}
    salts = dict(salts)
    salts["algebra_mine"] = 301
    salts["algebra_curriculum"] = 302
    salts["algebra_smooth"] = 303
    salts["algebra_tie"] = 304
    local["fit_salt"] = salts
    local["train_epochs"] = 40
    local["mine_warmup_epochs"] = 5
    toy_rng = np.random.default_rng(12345)
    toy_x = []
    toy_y = []
    for law in range(5):
        center = np.zeros(8, dtype=np.float64)
        center[law] = 4.0
        toy_x.append(center + toy_rng.normal(0.0, 0.05, size=(30, 8)))
        toy_y.append(np.full(30, law, dtype=np.int64))
    features = np.concatenate(toy_x, axis=0)
    labels = np.concatenate(toy_y, axis=0)
    eye = np.eye(5, dtype=np.float64)[labels]
    tie_toy = np.zeros(len(labels), dtype=bool)
    tie_toy[:10] = True
    for kind, teacher_arg, tie_arg, salt_arm in (
        ("hard_mine", None, None, "algebra_mine"),
        ("curriculum", None, None, "algebra_curriculum"),
        ("smooth_soft_s", eye, None, "algebra_smooth"),
        ("tie_penalty", None, tie_toy, "algebra_tie"),
    ):
        params, _info = fit_clean(
            kind,  # type: ignore[arg-type]
            features,
            labels,
            teacher_arg,
            tie_arg,
            local,
            0,
            salt_arm,
            features.shape[1],
        )
        _pre, _hidden, pred_logits = _logits(params, features)
        acc = float((argmax_pick(softmax_probs(pred_logits, 1.0)) == labels).mean())
        if acc < 0.95:
            raise RuntimeError(f"{kind} did not fit an easy cluster (acc={acc:.3f})")
