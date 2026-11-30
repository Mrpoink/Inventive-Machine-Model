"""Unrolled residual head for an unlabeled step.

Three residual iterations sharpen a soft code of the before frame by
correlating the reconstruction residual with the frozen banks. Each law is
then a fixed permutation of that code. The logit is a learned positive gain
times the negative squared rebuild error. The head is five scalars. It does
not read a concatenated feature vector and it does not call hard decode.

The frozen residual below is a diagnostic. It is not a trained arm.
"""

from __future__ import annotations

from typing import Literal

import numpy as np

from imm.geometry_world import apply_law, decode, rebuild

N_LAWS = 5
N_PARAMS = 5
HeadKind = Literal["residual", "distill"]


def _mirror_index(n_slots: int) -> np.ndarray:
    return (-np.arange(n_slots)) % n_slots


def softmax_rows(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max(axis=-1, keepdims=True)
    out = np.exp(z)
    out /= out.sum(axis=-1, keepdims=True)
    return out


def softmax_backward(prob: np.ndarray, grad_prob: np.ndarray) -> np.ndarray:
    dot = np.sum(prob * grad_prob, axis=-1, keepdims=True)
    return prob * (grad_prob - dot)


def permute_codes(cabinet: np.ndarray, slot: np.ndarray, law: int) -> tuple[np.ndarray, np.ndarray]:
    """Push a soft address through one frozen law. Law indices match apply_law."""
    if law == 0:
        return cabinet, np.roll(slot, 1, axis=-1)
    if law == 1:
        return cabinet, np.roll(slot, 3, axis=-1)
    if law == 2:
        return cabinet, slot[..., _mirror_index(slot.shape[-1])]
    if law == 3:
        return cabinet, slot
    if law == 4:
        return np.roll(cabinet, 1, axis=-1), slot
    raise ValueError(f"unhandled law {law}")


def adjoint_codes(grad_cabinet: np.ndarray, grad_slot: np.ndarray, law: int) -> tuple[np.ndarray, np.ndarray]:
    """Adjoint of permute_codes. Mirror is an involution, so it is its own adjoint."""
    if law == 0:
        return grad_cabinet, np.roll(grad_slot, -1, axis=-1)
    if law == 1:
        return grad_cabinet, np.roll(grad_slot, -3, axis=-1)
    if law == 2:
        return grad_cabinet, grad_slot[..., _mirror_index(grad_slot.shape[-1])]
    if law == 3:
        return grad_cabinet, grad_slot
    if law == 4:
        return np.roll(grad_cabinet, -1, axis=-1), grad_slot
    raise ValueError(f"unhandled law {law}")


def positive_scalar(raw: float, limit: float) -> float:
    return float(np.exp(np.clip(raw, -limit, limit)))


def positive_grad_factor(raw: float, limit: float) -> float:
    if raw <= -limit or raw >= limit:
        return 0.0
    return float(np.exp(raw))


def clip_alpha(raw: float, limit: float) -> float:
    return float(np.clip(raw, -limit, limit))


def alpha_open(raw: float, limit: float) -> bool:
    return -limit < raw < limit


def unpack_residual(raw: np.ndarray, gates: dict[str, object]) -> tuple[float, float, np.ndarray]:
    if raw.shape != (N_PARAMS,):
        raise ValueError("unrolled head has five scalars")
    limit = float(gates["positive_clip"])
    alpha_limit = float(gates["alpha_clip"])
    scale = positive_scalar(float(raw[0]), limit)
    beta = positive_scalar(float(raw[1]), limit)
    alphas = np.array([clip_alpha(float(raw[2 + t]), alpha_limit) for t in range(3)], dtype=np.float64)
    return scale, beta, alphas


def _split(frames_before: np.ndarray, frames_after: np.ndarray, d_mu: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    before = np.asarray(frames_before, dtype=np.float64)
    after = np.asarray(frames_after, dtype=np.float64)
    if before.ndim != 2 or after.shape != before.shape:
        raise ValueError("before and after must share a frame shape")
    if before.shape[1] <= d_mu:
        raise ValueError("frame is shorter than the cabinet block")
    return before[:, :d_mu], before[:, d_mu:], after[:, :d_mu], after[:, d_mu:]


def soft_distances(before_mu: np.ndarray, before_slot: np.ndarray, mu: np.ndarray, sigma: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    dist_c = ((before_mu[:, None, :] - mu[None, :, :]) ** 2).sum(axis=-1)
    dist_s = ((before_slot[:, None, :] - sigma[None, :, :]) ** 2).sum(axis=-1)
    return dist_c, dist_s


def law_energies(
    cabinet: np.ndarray,
    slot: np.ndarray,
    mu: np.ndarray,
    sigma: np.ndarray,
    after_mu: np.ndarray,
    after_slot: np.ndarray,
) -> np.ndarray:
    """Squared rebuild error of each law. Shape (item, law)."""
    energies = np.empty((cabinet.shape[0], N_LAWS), dtype=np.float64)
    for law in range(N_LAWS):
        pred_c, pred_s = permute_codes(cabinet, slot, law)
        pred_mu = pred_c @ mu
        pred_slot = pred_s @ sigma
        gap_mu = pred_mu - after_mu
        gap_slot = pred_slot - after_slot
        energies[:, law] = np.sum(gap_mu * gap_mu, axis=-1) + np.sum(gap_slot * gap_slot, axis=-1)
    return energies


def unrolled_energies(
    before: np.ndarray,
    after: np.ndarray,
    mu: np.ndarray,
    sigma: np.ndarray,
    beta: float,
    alphas: np.ndarray,
) -> np.ndarray:
    """Residual iterations, then the five law energies. No hard decode."""
    before_mu, before_slot, after_mu, after_slot = _split(before, after, mu.shape[1])
    dist_c, dist_s = soft_distances(before_mu, before_slot, mu, sigma)
    cabinet_logit = -beta * dist_c
    slot_logit = -beta * dist_s
    gram_c = mu @ mu.T
    gram_s = sigma @ sigma.T
    bank_c = before_mu @ mu.T
    bank_s = before_slot @ sigma.T
    for alpha in alphas:
        cabinet = softmax_rows(cabinet_logit)
        slot = softmax_rows(slot_logit)
        cabinet_logit = cabinet_logit + alpha * (bank_c - cabinet @ gram_c)
        slot_logit = slot_logit + alpha * (bank_s - slot @ gram_s)
    return law_energies(softmax_rows(cabinet_logit), softmax_rows(slot_logit), mu, sigma, after_mu, after_slot)


def unrolled_logits(
    before: np.ndarray,
    after: np.ndarray,
    mu: np.ndarray,
    sigma: np.ndarray,
    raw: np.ndarray,
    gates: dict[str, object],
) -> np.ndarray:
    scale, beta, alphas = unpack_residual(raw, gates)
    return -scale * unrolled_energies(before, after, mu, sigma, beta, alphas)


def _log_softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max(axis=-1, keepdims=True)
    return z - np.log(np.exp(z).sum(axis=-1, keepdims=True))


def cross_entropy_and_grad(
    logits: np.ndarray,
    y: np.ndarray,
    teacher: np.ndarray | None,
) -> tuple[float, np.ndarray]:
    """Mean hard CE, plus mean soft CE when a teacher is present."""
    log_prob = _log_softmax(logits)
    prob = np.exp(log_prob)
    target = np.asarray(y, dtype=np.int64)
    rows = np.arange(len(target))
    n = float(len(target))
    loss = float(-log_prob[rows, target].mean())
    grad = np.array(prob, copy=True)
    grad[rows, target] -= 1.0
    grad /= n
    if teacher is not None:
        soft = np.asarray(teacher, dtype=np.float64)
        if soft.shape != logits.shape:
            raise ValueError("teacher shape does not match the logits")
        loss += float(-np.sum(soft * log_prob) / n)
        grad += (prob - soft) / n
    return loss, grad


def residual_loss_and_grad(
    raw: np.ndarray,
    before: np.ndarray,
    after: np.ndarray,
    y: np.ndarray,
    teacher: np.ndarray | None,
    mu: np.ndarray,
    sigma: np.ndarray,
    gates: dict[str, object],
) -> tuple[float, np.ndarray]:
    """Analytic gradient of the unrolled residual loss at `raw`."""
    limit = float(gates["positive_clip"])
    alpha_limit = float(gates["alpha_clip"])
    scale = positive_scalar(float(raw[0]), limit)
    beta = positive_scalar(float(raw[1]), limit)
    alphas = [clip_alpha(float(raw[2 + t]), alpha_limit) for t in range(3)]
    before_mu, before_slot, after_mu, after_slot = _split(before, after, mu.shape[1])
    dist_c, dist_s = soft_distances(before_mu, before_slot, mu, sigma)
    gram_c = mu @ mu.T
    gram_s = sigma @ sigma.T
    bank_c = before_mu @ mu.T
    bank_s = before_slot @ sigma.T
    cabinet_logit = -beta * dist_c
    slot_logit = -beta * dist_s
    saved_c: list[np.ndarray] = []
    saved_s: list[np.ndarray] = []
    saved_corr_c: list[np.ndarray] = []
    saved_corr_s: list[np.ndarray] = []
    for alpha in alphas:
        cabinet = softmax_rows(cabinet_logit)
        slot = softmax_rows(slot_logit)
        corr_c = bank_c - cabinet @ gram_c
        corr_s = bank_s - slot @ gram_s
        saved_c.append(cabinet)
        saved_s.append(slot)
        saved_corr_c.append(corr_c)
        saved_corr_s.append(corr_s)
        cabinet_logit = cabinet_logit + alpha * corr_c
        slot_logit = slot_logit + alpha * corr_s
    cabinet = softmax_rows(cabinet_logit)
    slot = softmax_rows(slot_logit)
    energies = np.empty((before.shape[0], N_LAWS), dtype=np.float64)
    grad_cabinet = np.zeros_like(cabinet)
    grad_slot = np.zeros_like(slot)
    logits = np.empty_like(energies)
    pred_cache: list[tuple[np.ndarray, np.ndarray]] = []
    for law in range(N_LAWS):
        pred_c, pred_s = permute_codes(cabinet, slot, law)
        pred_mu = pred_c @ mu
        pred_slot = pred_s @ sigma
        gap_mu = pred_mu - after_mu
        gap_slot = pred_slot - after_slot
        energies[:, law] = np.sum(gap_mu * gap_mu, axis=-1) + np.sum(gap_slot * gap_slot, axis=-1)
        pred_cache.append((gap_mu, gap_slot))
    logits = -scale * energies
    loss, grad_logits = cross_entropy_and_grad(logits, y, teacher)
    grad_energy = grad_logits * (-scale)
    for law in range(N_LAWS):
        gap_mu, gap_slot = pred_cache[law]
        coef = grad_energy[:, law][:, None]
        d_pred_mu = coef * (2.0 * gap_mu)
        d_pred_slot = coef * (2.0 * gap_slot)
        d_c, d_s = adjoint_codes(d_pred_mu @ mu.T, d_pred_slot @ sigma.T, law)
        grad_cabinet += d_c
        grad_slot += d_s
    grad_u = softmax_backward(cabinet, grad_cabinet)
    grad_v = softmax_backward(slot, grad_slot)
    grad_alpha = np.zeros(3, dtype=np.float64)
    for step in range(2, -1, -1):
        grad_alpha[step] = float(np.sum(grad_u * saved_corr_c[step]) + np.sum(grad_v * saved_corr_s[step]))
        d_cabinet = -alphas[step] * (grad_u @ gram_c)
        d_slot = -alphas[step] * (grad_v @ gram_s)
        grad_u = grad_u + softmax_backward(saved_c[step], d_cabinet)
        grad_v = grad_v + softmax_backward(saved_s[step], d_slot)
    grad_beta = float(np.sum(grad_u * (-dist_c)) + np.sum(grad_v * (-dist_s)))
    grad_scale = float(np.sum(grad_logits * (-energies)))
    grad = np.zeros(N_PARAMS, dtype=np.float64)
    grad[0] = grad_scale * positive_grad_factor(float(raw[0]), limit)
    grad[1] = grad_beta * positive_grad_factor(float(raw[1]), limit)
    for step in range(3):
        if alpha_open(float(raw[2 + step]), alpha_limit):
            grad[2 + step] = grad_alpha[step]
    return loss, grad


def adam_update(
    raw: np.ndarray,
    grad: np.ndarray,
    moment: np.ndarray,
    second: np.ndarray,
    step: int,
    lr: float,
    beta1: float,
    beta2: float,
    eps: float,
) -> None:
    moment[:] = beta1 * moment + (1.0 - beta1) * grad
    second[:] = beta2 * second + (1.0 - beta2) * (grad * grad)
    mhat = moment / (1.0 - beta1**step)
    vhat = second / (1.0 - beta2**step)
    raw -= lr * mhat / (np.sqrt(vhat) + eps)


def fit_unrolled(
    kind: HeadKind,
    before: np.ndarray,
    after: np.ndarray,
    y: np.ndarray,
    teacher: np.ndarray | None,
    mu: np.ndarray,
    sigma: np.ndarray,
    gates: dict[str, object],
) -> np.ndarray:
    """Full-batch Adam from the zero vector. The fit salt does not enter."""
    if kind == "residual" and teacher is not None:
        raise ValueError("residual head trains on the hard label only")
    if kind == "distill" and teacher is None:
        raise ValueError("distill head needs the soft rebuild-fit teacher")
    if kind != "residual" and kind != "distill":
        raise ValueError(f"unhandled head {kind}")
    raw = np.zeros(N_PARAMS, dtype=np.float64)
    moment = np.zeros(N_PARAMS, dtype=np.float64)
    second = np.zeros(N_PARAMS, dtype=np.float64)
    lr = float(gates["unroll_lr"])
    l2 = float(gates["l2"])
    epochs = int(gates["train_epochs"])
    beta1 = float(gates["adam_beta1"])
    beta2 = float(gates["adam_beta2"])
    eps = float(gates["adam_eps"])
    target = None if kind == "residual" else teacher
    for epoch in range(1, epochs + 1):
        loss, grad = residual_loss_and_grad(raw, before, after, y, target, mu, sigma, gates)
        if not np.isfinite(loss) or not np.isfinite(grad).all():
            raise RuntimeError(f"unrolled {kind} became non-finite at epoch {epoch}")
        grad = grad + l2 * raw
        adam_update(raw, grad, moment, second, epoch, lr, beta1, beta2, eps)
    return raw


def frozen_residual_scores(
    world: dict[str, object],
    before: np.ndarray,
    after: np.ndarray,
    n_slots: int,
) -> np.ndarray:
    """Negative squared distance after a hard decode. Diagnostic only."""
    start_c, start_s = decode(world, before)
    n_cab = int(world["n_cab"])
    observed = np.asarray(after, dtype=np.float64)
    scores = np.empty((before.shape[0], N_LAWS), dtype=np.float64)
    for law in range(N_LAWS):
        kk = np.full(before.shape[0], law, dtype=np.int64)
        next_c, next_s = apply_law(start_c, start_s, kk, n_cab, n_slots)
        predicted = rebuild(world, next_c, next_s).astype(np.float64)
        delta = predicted - observed
        scores[:, law] = -np.sum(delta * delta, axis=1)
    return scores


def _finite_difference_grad(
    raw: np.ndarray,
    before: np.ndarray,
    after: np.ndarray,
    y: np.ndarray,
    teacher: np.ndarray | None,
    mu: np.ndarray,
    sigma: np.ndarray,
    gates: dict[str, object],
    eps: float,
) -> np.ndarray:
    grad = np.zeros_like(raw)
    for index in range(raw.shape[0]):
        plus = np.array(raw, copy=True)
        minus = np.array(raw, copy=True)
        plus[index] += eps
        minus[index] -= eps
        loss_plus, _ = residual_loss_and_grad(plus, before, after, y, teacher, mu, sigma, gates)
        loss_minus, _ = residual_loss_and_grad(minus, before, after, y, teacher, mu, sigma, gates)
        grad[index] = (loss_plus - loss_minus) / (2.0 * eps)
    return grad


def algebra_checks(gates: dict[str, object]) -> None:
    """Identities for the unroll. This does not score a campaign seed."""
    from imm.geometry_world import build_world, sample_grid

    n_slots = int(gates["n_slots"])
    probe_gates = dict(gates)
    world = build_world(12345, probe_gates)
    mu = world["mu"]
    sigma = world["sigma"]
    if not isinstance(mu, np.ndarray) or not isinstance(sigma, np.ndarray):
        raise TypeError("probe banks must be arrays")
    rng = np.random.default_rng(12345)
    train_c = world["train_c"]
    if not isinstance(train_c, np.ndarray):
        raise TypeError("probe cabinets missing")
    _x, c, s, k = sample_grid(world, train_c[:2], 1, rng, probe_gates)
    before = rebuild(world, c, s)
    next_c, next_s = apply_law(c, s, k, int(world["n_cab"]), n_slots)
    after = rebuild(world, next_c, next_s)
    sharp = np.zeros(N_PARAMS, dtype=np.float64)
    sharp[0] = 0.0
    sharp[1] = float(gates["positive_clip"]) - 1e-6
    logits = unrolled_logits(before, after, mu, sigma, sharp, gates)
    frozen = frozen_residual_scores(world, before, after, n_slots)
    if logits.argmax(axis=1).tolist() != frozen.argmax(axis=1).tolist():
        raise RuntimeError("high-beta unroll does not match the frozen residual argmax")
    swapped = unrolled_logits(before, before, mu, sigma, sharp, gates)
    if np.array_equal(swapped.argmax(axis=1), logits.argmax(axis=1)):
        raise RuntimeError("unrolled head ignored the after frame")
    raw = np.array([0.2, -0.3, 0.1, -0.15, 0.05], dtype=np.float64)
    loss, analytic = residual_loss_and_grad(raw, before, after, k, None, mu, sigma, gates)
    numeric = _finite_difference_grad(raw, before, after, k, None, mu, sigma, gates, 1e-5)
    if not np.isfinite(loss) or not np.allclose(analytic, numeric, rtol=1e-4, atol=1e-5):
        raise RuntimeError(f"unrolled gradient mismatch analytic {analytic} numeric {numeric}")
    teacher = np.full((len(k), N_LAWS), 1.0 / N_LAWS, dtype=np.float64)
    _soft_loss, soft_analytic = residual_loss_and_grad(raw, before, after, k, teacher, mu, sigma, gates)
    soft_numeric = _finite_difference_grad(raw, before, after, k, teacher, mu, sigma, gates, 1e-5)
    if not np.allclose(soft_analytic, soft_numeric, rtol=1e-4, atol=1e-5):
        raise RuntimeError("distill gradient mismatch")
    if int(gates["unroll_steps"]) != 3 or int(gates["n_params"]) != N_PARAMS:
        raise RuntimeError("unroll width drifted")
