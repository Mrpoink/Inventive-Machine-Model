"""Energy head with a few anchored descent steps.

Each law starts from the same soft code of the before frame and takes three
gradient steps on its own anchored rebuild energy. The anchor keeps the code
on the observed before frame. The logit is a learned positive gain times the
negative data energy after those steps. Five scalars. The law permutations
and the banks stay frozen. This is not a black-box MLP, and it does not call
hard decode.
"""

from __future__ import annotations

import numpy as np

from imm.unrolled_residual import (
    N_LAWS,
    N_PARAMS,
    adam_update,
    adjoint_codes,
    cross_entropy_and_grad,
    permute_codes,
    positive_scalar,
    softmax_backward,
    softmax_rows,
    soft_distances,
)

def unpack_energy(raw: np.ndarray, gates: dict[str, object]) -> tuple[float, float, np.ndarray]:
    if raw.shape != (N_PARAMS,):
        raise ValueError("energy head has five scalars")
    limit = float(gates["positive_clip"])
    scale = positive_scalar(float(raw[0]), limit)
    beta = positive_scalar(float(raw[1]), limit)
    etas = np.array([positive_scalar(float(raw[2 + t]), limit) for t in range(3)], dtype=np.float64)
    return scale, beta, etas


def _data_energy_and_pull(
    cabinet_logit: np.ndarray,
    slot_logit: np.ndarray,
    law: int,
    mu: np.ndarray,
    sigma: np.ndarray,
    before_mu: np.ndarray,
    before_slot: np.ndarray,
    after_mu: np.ndarray,
    after_slot: np.ndarray,
    anchor: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Data energy, plus the gradient of data energy + anchor energy."""
    cabinet = softmax_rows(cabinet_logit)
    slot = softmax_rows(slot_logit)
    pred_c, pred_s = permute_codes(cabinet, slot, law)
    pred_mu = pred_c @ mu
    pred_slot = pred_s @ sigma
    gap_mu = pred_mu - after_mu
    gap_slot = pred_slot - after_slot
    energy = np.sum(gap_mu * gap_mu, axis=-1) + np.sum(gap_slot * gap_slot, axis=-1)
    recon_mu = cabinet @ mu
    recon_slot = slot @ sigma
    d_cabinet, d_slot = adjoint_codes((2.0 * gap_mu) @ mu.T, (2.0 * gap_slot) @ sigma.T, law)
    d_cabinet = d_cabinet + anchor * ((2.0 * (recon_mu - before_mu)) @ mu.T)
    d_slot = d_slot + anchor * ((2.0 * (recon_slot - before_slot)) @ sigma.T)
    return energy, softmax_backward(cabinet, d_cabinet), softmax_backward(slot, d_slot)


def energy_energies(
    before: np.ndarray,
    after: np.ndarray,
    mu: np.ndarray,
    sigma: np.ndarray,
    beta: float,
    etas: np.ndarray,
    anchor: float,
    update_clip: float,
) -> np.ndarray:
    """Three anchored steps per law, then the data energy only."""
    before = np.asarray(before, dtype=np.float64)
    after = np.asarray(after, dtype=np.float64)
    d_mu = mu.shape[1]
    before_mu = before[:, :d_mu]
    before_slot = before[:, d_mu:]
    after_mu = after[:, :d_mu]
    after_slot = after[:, d_mu:]
    dist_c, dist_s = soft_distances(before_mu, before_slot, mu, sigma)
    base_c = -beta * dist_c
    base_s = -beta * dist_s
    energies = np.empty((before.shape[0], N_LAWS), dtype=np.float64)
    for law in range(N_LAWS):
        cabinet_logit = base_c
        slot_logit = base_s
        for eta in etas:
            _energy, grad_c, grad_s = _data_energy_and_pull(
                cabinet_logit,
                slot_logit,
                law,
                mu,
                sigma,
                before_mu,
                before_slot,
                after_mu,
                after_slot,
                anchor,
            )
            step_c = np.clip(eta * grad_c, -update_clip, update_clip)
            step_s = np.clip(eta * grad_s, -update_clip, update_clip)
            cabinet_logit = cabinet_logit - step_c
            slot_logit = slot_logit - step_s
        final, _grad_c, _grad_s = _data_energy_and_pull(
            cabinet_logit,
            slot_logit,
            law,
            mu,
            sigma,
            before_mu,
            before_slot,
            after_mu,
            after_slot,
            anchor,
        )
        energies[:, law] = final
    return energies


def energy_logits(
    before: np.ndarray,
    after: np.ndarray,
    mu: np.ndarray,
    sigma: np.ndarray,
    raw: np.ndarray,
    gates: dict[str, object],
) -> np.ndarray:
    scale, beta, etas = unpack_energy(raw, gates)
    energies = energy_energies(
        before,
        after,
        mu,
        sigma,
        beta,
        etas,
        float(gates["anchor_lambda"]),
        float(gates["descent_update_clip"]),
    )
    return -scale * energies


def _energy_loss(
    raw: np.ndarray,
    before: np.ndarray,
    after: np.ndarray,
    y: np.ndarray,
    mu: np.ndarray,
    sigma: np.ndarray,
    gates: dict[str, object],
) -> float:
    logits = energy_logits(before, after, mu, sigma, raw, gates)
    loss, _grad = cross_entropy_and_grad(logits, y, None)
    return loss


def energy_loss_and_grad(
    raw: np.ndarray,
    before: np.ndarray,
    after: np.ndarray,
    y: np.ndarray,
    mu: np.ndarray,
    sigma: np.ndarray,
    gates: dict[str, object],
) -> tuple[float, np.ndarray]:
    """Central difference through the clipped descent. Five scalars."""
    eps = float(gates["fd_eps"])
    loss = _energy_loss(raw, before, after, y, mu, sigma, gates)
    grad = np.zeros(N_PARAMS, dtype=np.float64)
    for index in range(N_PARAMS):
        plus = np.array(raw, copy=True)
        minus = np.array(raw, copy=True)
        plus[index] += eps
        minus[index] -= eps
        loss_plus = _energy_loss(plus, before, after, y, mu, sigma, gates)
        loss_minus = _energy_loss(minus, before, after, y, mu, sigma, gates)
        grad[index] = (loss_plus - loss_minus) / (2.0 * eps)
    return loss, grad


def fit_energy(
    before: np.ndarray,
    after: np.ndarray,
    y: np.ndarray,
    mu: np.ndarray,
    sigma: np.ndarray,
    gates: dict[str, object],
) -> np.ndarray:
    """Full-batch Adam from the zero vector. The fit salt does not enter."""
    raw = np.zeros(N_PARAMS, dtype=np.float64)
    moment = np.zeros(N_PARAMS, dtype=np.float64)
    second = np.zeros(N_PARAMS, dtype=np.float64)
    lr = float(gates["unroll_lr"])
    l2 = float(gates["l2"])
    epochs = int(gates["train_epochs"])
    beta1 = float(gates["adam_beta1"])
    beta2 = float(gates["adam_beta2"])
    eps = float(gates["adam_eps"])
    for epoch in range(1, epochs + 1):
        loss, grad = energy_loss_and_grad(raw, before, after, y, mu, sigma, gates)
        if not np.isfinite(loss) or not np.isfinite(grad).all():
            raise RuntimeError(f"energy head became non-finite at epoch {epoch}")
        grad = grad + l2 * raw
        adam_update(raw, grad, moment, second, epoch, lr, beta1, beta2, eps)
    return raw


def algebra_checks(gates: dict[str, object]) -> None:
    """Descent identities. This does not score a campaign seed."""
    from imm.geometry_world import apply_law, build_world, rebuild, sample_grid
    from imm.unrolled_residual import frozen_residual_scores

    n_slots = int(gates["n_slots"])
    world = build_world(12345, gates)
    mu = world["mu"]
    sigma = world["sigma"]
    if not isinstance(mu, np.ndarray) or not isinstance(sigma, np.ndarray):
        raise TypeError("probe banks must be arrays")
    rng = np.random.default_rng(12345)
    train_c = world["train_c"]
    if not isinstance(train_c, np.ndarray):
        raise TypeError("probe cabinets missing")
    _x, c, s, k = sample_grid(world, train_c[:1], 1, rng, gates)
    before = rebuild(world, c, s)
    next_c, next_s = apply_law(c, s, k, int(world["n_cab"]), n_slots)
    after = rebuild(world, next_c, next_s)
    beta = positive_scalar(float(gates["positive_clip"]) - 1e-6, float(gates["positive_clip"]))
    still = energy_energies(
        before,
        after,
        mu,
        sigma,
        beta,
        np.zeros(3, dtype=np.float64),
        float(gates["anchor_lambda"]),
        float(gates["descent_update_clip"]),
    )
    frozen = frozen_residual_scores(world, before, after, n_slots)
    if still.argmin(axis=1).tolist() != frozen.argmax(axis=1).tolist():
        raise RuntimeError("zero-step energy does not match the frozen residual")
    soft_beta = 2.0
    start = energy_energies(
        before,
        after,
        mu,
        sigma,
        soft_beta,
        np.zeros(3, dtype=np.float64),
        float(gates["anchor_lambda"]),
        float(gates["descent_update_clip"]),
    )
    moved = energy_energies(
        before,
        after,
        mu,
        sigma,
        soft_beta,
        np.array([0.05, 0.0, 0.0], dtype=np.float64),
        float(gates["anchor_lambda"]),
        float(gates["descent_update_clip"]),
    )
    true_before = float(start[np.arange(len(k)), k].mean())
    true_after = float(moved[np.arange(len(k)), k].mean())
    if true_after > true_before + 1e-8:
        raise RuntimeError("one anchored step raised the true-law energy")
    if int(gates["energy_steps"]) != 3:
        raise RuntimeError("energy depth drifted")
