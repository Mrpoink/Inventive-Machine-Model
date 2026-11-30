"""Train-time step noise and an unweighted focal-plus-distill loss.

The query at test is the unlabeled pair. Noise is added only to the training
features. The teacher is rebuild-fit s on the clean training pair. Hard k is a
training target. Neither is a channel on the test query.
"""

from __future__ import annotations

import math
from typing import Literal, Never

import numpy as np

from imm.ce_sidecar import argmax_pick, expected_width, require_unlabeled_width, softmax_probs
from imm.geometry_world import build_world
from imm.step_losses import (
    _adam_apply,
    _apply_hidden_grad,
    _check_hard_target,
    _fit_seed,
    _finite_difference,
    _init_mlp,
    _logits,
    focal_grad,
    focal_loss,
    law_orbit_frames,
    soft_ce_grad,
    soft_ce_loss,
    teacher_targets,
)

FitKind = Literal["ce", "focal_distill"]


def slot_chord(slot_scale: float, n_slots: int) -> float:
    """Euclidean length of one slot step on the frozen circle."""
    if n_slots < 2:
        raise ValueError("a slot chord needs at least two slots")
    return 2.0 * float(slot_scale) * math.sin(math.pi / float(n_slots))


def _epoch_rng(gates: dict[str, object], seed: int, arm: str, epoch: int) -> np.random.Generator:
    salts = gates["fit_salt"]
    if not isinstance(salts, dict) or arm not in salts:
        raise KeyError(f"fit salt missing for {arm}")
    salt = int(seed) + int(gates["init_salt"]) + int(salts[arm]) + int(gates["train_noise_salt"]) + int(epoch)
    return np.random.default_rng(salt)


def focal_distill_loss(logits: np.ndarray, y: np.ndarray, teacher: np.ndarray, gamma: float) -> float:
    """Sum of mean focal CE and mean soft CE. There is no mixing weight."""
    return focal_loss(logits, y, gamma) + soft_ce_loss(logits, teacher)


def focal_distill_grad(
    logits: np.ndarray,
    y: np.ndarray,
    teacher: np.ndarray,
    gamma: float,
) -> np.ndarray:
    """Sum of the two mean gradients. A weight is not a free parameter."""
    return focal_grad(logits, y, gamma) + soft_ce_grad(logits, teacher)


def _one_hot(y: np.ndarray, n_laws: int) -> np.ndarray:
    target = _check_hard_target(y)
    return np.eye(n_laws, dtype=np.float64)[target]


def _data_grad(
    kind: FitKind,
    logits: np.ndarray,
    y: np.ndarray,
    teacher: np.ndarray | None,
    gates: dict[str, object],
) -> np.ndarray:
    n_laws = int(gates["n_laws"])
    hard = _check_hard_target(y)
    if kind == "ce":
        return soft_ce_grad(logits, _one_hot(hard, n_laws))
    if kind == "focal_distill":
        if teacher is None:
            raise ValueError("focal+distill needs the clean teacher")
        soft = np.asarray(teacher, dtype=np.float64)
        return focal_distill_grad(logits, hard, soft, float(gates["focal_gamma"]))
    never: Never = kind
    raise AssertionError(never)


def _hard_correct(logits: np.ndarray, y: np.ndarray) -> int:
    return int((argmax_pick(softmax_probs(logits, 1.0)) == _check_hard_target(y)).sum())


def fit_hardened(
    kind: FitKind,
    features: np.ndarray,
    y: np.ndarray,
    teacher: np.ndarray | None,
    gates: dict[str, object],
    seed: int,
    arm: str,
    width: int,
    *,
    noise: bool,
) -> tuple[dict[str, np.ndarray], int]:
    """Full-batch Adam. Noise, when on, is a fresh draw each epoch.

    The returned count is hard-label accuracy of the batch that entered the
    last update. A noise arm counts that noisy batch. A clean arm counts the
    clean batch. The lattice is not a parameter.
    """
    require_unlabeled_width(features, width)
    x = np.asarray(features, dtype=np.float64)
    hard = _check_hard_target(y)
    if kind == "focal_distill":
        if teacher is None:
            raise ValueError("focal+distill needs the clean teacher")
        if int(teacher.shape[0]) != len(hard):
            raise ValueError("teacher and hard labels differ in length")
    rng = _fit_seed(gates, seed, arm)
    hidden = int(gates["mlp_hidden"])
    n_laws = int(gates["n_laws"])
    params = _init_mlp(rng, width, hidden, n_laws, float(gates["init_scale"]))
    moment = {name: np.zeros_like(value) for name, value in params.items()}
    second = {name: np.zeros_like(value) for name, value in params.items()}
    l2 = float(gates["l2"])
    lr = float(gates["mlp_lr"])
    std = float(gates["train_noise_std"])
    if noise and std <= 0.0:
        raise ValueError("train noise std must be positive when noise is on")
    last_correct = 0
    epochs = int(gates["train_epochs"])
    for epoch in range(1, epochs + 1):
        batch = x
        if noise:
            draw = _epoch_rng(gates, seed, arm, epoch).normal(0.0, std, size=x.shape)
            batch = x + draw
        pre, hidden_h, logits = _logits(params, batch)
        if epoch == epochs:
            last_correct = _hard_correct(logits, hard)
        grad = _data_grad(kind, logits, hard, teacher, gates)
        grads = _apply_hidden_grad(params, batch, pre, hidden_h, grad, l2)
        _adam_apply(params, grads, moment, second, epoch, gates, lr)
    return params, last_correct


def algebra_checks(gates: dict[str, object]) -> None:
    """Loss identities and the locked chord. This does not score a campaign seed."""
    chord = slot_chord(float(gates["slot_scale"]), int(gates["n_slots"]))
    if float(gates["train_noise_std"]) != chord:
        raise RuntimeError("train noise std is not one slot chord")
    if abs(chord - 0.13656322541128976) > 0.0:
        raise RuntimeError("slot chord drifted from the locked literal")
    width = expected_width("concat", gates)
    base = int(gates["d_mu"]) + int(gates["d_slot"])
    if width != base * 2 or expected_width("point", gates) != base:
        raise RuntimeError("unlabeled feature width drifted")
    try:
        require_unlabeled_width(np.zeros((2, width + int(gates["n_laws"])), dtype=np.float64), width)
    except RuntimeError:
        rejected = True
    else:
        rejected = False
    if not rejected:
        raise RuntimeError("a mode-width feature was accepted")

    logits = np.array(
        [[0.2, -0.4, 0.1, 0.0, -0.2], [0.3, 0.5, -0.7, 0.1, 0.4]],
        dtype=np.float64,
    )
    y = np.array([2, 1], dtype=np.int64)
    gamma = float(gates["focal_gamma"])
    teacher = np.array(
        [[0.7, 0.1, 0.2, 0.0, 0.0], [0.0, 0.5, 0.1, 0.2, 0.2]],
        dtype=np.float64,
    )
    analytic = focal_distill_grad(logits, y, teacher, gamma)
    numeric = _finite_difference(lambda block: focal_distill_loss(block, y, teacher, gamma), logits)
    if not np.allclose(analytic, numeric, rtol=1e-4, atol=1e-5):
        gap = float(np.max(np.abs(analytic - numeric)))
        raise RuntimeError(f"focal+distill gradient disagrees with finite differences (max abs {gap:.3e})")
    eye = _one_hot(y, int(gates["n_laws"]))
    ce = soft_ce_grad(logits, eye)
    again = _data_grad("ce", logits, y, None, gates)
    if not np.allclose(ce, again):
        raise RuntimeError("plain CE gradient is not soft CE on a one-hot")

    n_slots = int(gates["n_slots"])
    world = build_world(0, gates)
    c = np.array([0, 0, 0, 1], dtype=np.int64)
    s = np.array([1, 0, 4, 3], dtype=np.int64)
    k = np.array([0, 3, 3, 4], dtype=np.int64)
    frames = law_orbit_frames(world, c, s, k, 1, n_slots)
    soft = teacher_targets(world, frames, n_slots)
    if not np.allclose(soft.sum(axis=1), 1.0):
        raise RuntimeError("teacher targets do not sum to 1")
    if abs(float(soft[1, 2]) - 0.5) > 1e-8 or abs(float(soft[1, 3]) - 0.5) > 1e-8:
        raise RuntimeError("slot-0 stay was not a mirror/stay soft tie")

    local = dict(gates)
    salts = dict(gates["fit_salt"]) if isinstance(gates["fit_salt"], dict) else {}
    salts = dict(salts)
    salts["algebra_ce"] = 201
    salts["algebra_both"] = 202
    local["fit_salt"] = salts
    toy_rng = np.random.default_rng(12345)
    toy_x = []
    toy_y = []
    for law in range(int(gates["n_laws"])):
        center = np.zeros(8, dtype=np.float64)
        center[law] = 4.0
        toy_x.append(center + toy_rng.normal(0.0, 0.05, size=(30, 8)))
        toy_y.append(np.full(30, law, dtype=np.int64))
    features = np.concatenate(toy_x, axis=0)
    labels = np.concatenate(toy_y, axis=0)
    eye_teacher = np.eye(int(gates["n_laws"]), dtype=np.float64)[labels]
    clean_params, _clean_hit = fit_hardened(
        "ce", features, labels, None, local, 0, "algebra_ce", features.shape[1], noise=False
    )
    _pre, _hidden, clean_logits = _logits(clean_params, features)
    clean_acc = float((argmax_pick(softmax_probs(clean_logits, 1.0)) == labels).mean())
    both_params, _both_hit = fit_hardened(
        "focal_distill",
        features,
        labels,
        eye_teacher,
        local,
        0,
        "algebra_both",
        features.shape[1],
        noise=False,
    )
    _pre, _hidden, both_logits = _logits(both_params, features)
    both_acc = float((argmax_pick(softmax_probs(both_logits, 1.0)) == labels).mean())
    if clean_acc < 0.95 or both_acc < 0.95:
        raise RuntimeError(f"hardened losses missed an easy cluster (ce={clean_acc:.3f}, both={both_acc:.3f})")
