#!/usr/bin/env python3
"""Hinge, focal, InfoNCE, rebuild residual, and distillation against plain CE and s.

The pre-register hash is checked before any seed is scored. Eligible arms see
unlabeled frames only. Mode bits, a law-name label, and oracle k are controls
and cannot win. Matching the scorer's picks is not a new win.
"""

from __future__ import annotations

import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Callable, Never

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from imm.ce_sidecar import (
    argmax_pick,
    collision_count,
    expected_width,
    explained_step_scores,
    features_from_frames,
    fit_sidecar,
    law_orbit_frames,
    require_unlabeled_width,
    score_margin_sum,
    sidecar_logits,
    softmax_probs,
)
from imm.geometry_world import (
    build_world,
    confusion,
    decode,
    iso_mask,
    path_hits,
    residual_class,
    sample_grid,
    sha_array,
)
from imm.step_loss_gates import (
    ARM_SPEC,
    GATES,
    LAW_NAMES,
    gate_hash,
    judge_campaign,
    mi_gap_from_seeds,
    preregister_markdown,
    read_preregister_hash,
)
from imm.step_losses import (
    LossName,
    algebra_checks,
    class_prototypes,
    cosine_to_prototypes,
    fit_infonce,
    fit_mlp,
    project_embeddings,
    residual_scores,
    teacher_targets,
)

ROOT = Path(__file__).resolve().parents[1]
REPO_PREREGISTER = ROOT / "docs" / "harder_step_losses_preregister.md"
DEFAULT_OUT = ROOT / "public" / "data" / "experiment_harder_step_losses.json"
DEFAULT_RESULTS = ROOT / "RESULTS_HARDER_STEP_LOSSES.md"
DEFAULT_MEDIA = ROOT / "public" / "data" / "harder_step_losses_media"
STORE_DOCS = Path("/cursor/stores/bc-2f2b707f-b5e4-489f-9f8c-a4db0006b184/docs")
STORE_MEDIA = Path("/cursor/stores/bc-2f2b707f-b5e4-489f-9f8c-a4db0006b184/media")
STORE_FRONTMATTER = """---
cursor:
  subagentId: "bc-83ed497a-dd99-58a2-96e6-55d2064d43b6"
---

"""
N_LAWS = int(GATES["n_laws"])
ScoreFn = Callable[[np.ndarray], np.ndarray]


def _noise(seed: int, stream: str, shape: tuple[int, ...]) -> np.ndarray:
    streams = GATES["noise_streams"]
    offset = int(streams[stream])
    rng = np.random.default_rng(int(seed) + int(GATES["noise_rng_salt"]) + offset)
    return rng.normal(0.0, float(GATES["noise_trap_std"]), size=shape).astype(np.float32)


def _pack(
    k_hat: np.ndarray,
    k: np.ndarray,
    c: np.ndarray,
    s: np.ndarray,
    k_zero: np.ndarray,
    k_shuffle: np.ndarray,
    k_noise: np.ndarray,
    k_train: np.ndarray,
    k_train_gold: np.ndarray,
    scores: np.ndarray,
    n_cab: int,
    n_slots: int,
    unique: np.ndarray,
    scorer_hat: np.ndarray,
) -> dict[str, object]:
    k_hat = k_hat.astype(np.int64)
    k = k.astype(np.int64)
    iso = iso_mask(k, list(GATES["iso_laws"]))
    gold_class = residual_class(k, GATES)
    record: dict[str, object] = {
        "k_correct": int((k_hat == k).sum()),
        "t1_correct": int(path_hits(c, s, k_hat, k, 1, n_cab, n_slots).sum()),
        "t4_correct": int(path_hits(c, s, k_hat, k, 4, n_cab, n_slots).sum()),
        "wrong_t1_correct": int(path_hits(c, s, k_hat, (k + 1) % N_LAWS, 1, n_cab, n_slots).sum()),
        "wrong_label_correct": int((k_hat == (k + 1) % N_LAWS).sum()),
        "zero_correct": int((k_zero.astype(np.int64) == k).sum()),
        "shuffle_correct": int((k_shuffle.astype(np.int64) == k).sum()),
        "noise_correct": int((k_noise.astype(np.int64) == k).sum()),
        "n": int(len(k)),
        "train_correct": int((k_train.astype(np.int64) == k_train_gold.astype(np.int64)).sum()),
        "train_n": int(len(k_train_gold)),
        "iso_n": int(iso.sum()),
        "iso_correct": int((k_hat[iso] == k[iso]).sum()) if int(iso.sum()) else 0,
        "iso_shuffle_correct": int((k_shuffle.astype(np.int64)[iso] == k[iso]).sum()) if int(iso.sum()) else 0,
        "iso_noise_correct": int((k_noise.astype(np.int64)[iso] == k[iso]).sum()) if int(iso.sum()) else 0,
        "nontie_n": int(unique.sum()),
        "nontie_correct": int((k_hat[unique] == k[unique]).sum()) if int(unique.sum()) else 0,
        "nontie_scorer_correct": int((scorer_hat[unique] == k[unique]).sum()) if int(unique.sum()) else 0,
        "confusion": confusion(k, k_hat, N_LAWS),
        "pred_sha256": sha_array(k_hat),
        "score_sha256": sha_array(np.ascontiguousarray(scores, dtype=np.float64)),
        "margin_sum_micro": int(round(score_margin_sum(scores) * 1_000_000)),
        "collision_n": collision_count(scores),
    }
    for label, pred in (
        ("correct", k_hat),
        ("shuffle_correct", k_shuffle.astype(np.int64)),
        ("noise_correct", k_noise.astype(np.int64)),
    ):
        pred_class = residual_class(pred, GATES)
        for cls in range(3):
            mask = gold_class == cls
            if label == "correct":
                record[f"class{cls}_n"] = int(mask.sum())
            record[f"class{cls}_{label}"] = int((pred_class[mask] == cls).sum())
    return record


def _repaired(frames: np.ndarray, perm: np.ndarray) -> np.ndarray:
    out = np.array(frames, copy=True)
    if frames.shape[1] > 1:
        out[:, 1:] = frames[perm, 1:]
    return out


def _unique_mask(scores: np.ndarray) -> np.ndarray:
    top = scores.max(axis=1, keepdims=True)
    tied = np.abs(scores - top) <= 1e-8
    return tied.sum(axis=1) == 1


def _matrix(scores: np.ndarray, k: np.ndarray) -> dict[str, object]:
    total = np.zeros((N_LAWS, N_LAWS), dtype=np.float64)
    count = np.zeros(N_LAWS, dtype=np.int64)
    for law in range(N_LAWS):
        mask = k.astype(np.int64) == law
        count[law] = int(mask.sum())
        if count[law]:
            total[law] = scores[mask].sum(axis=0)
    return {"sum": total.tolist(), "count": count.tolist()}


def _from_scores(
    score_fn: ScoreFn,
    frames: np.ndarray,
    frames_train: np.ndarray,
    k_te: np.ndarray,
    c_te: np.ndarray,
    s_te: np.ndarray,
    k_tr: np.ndarray,
    perm: np.ndarray,
    noise: np.ndarray,
    n_cab: int,
    n_slots: int,
    unique: np.ndarray,
    scorer_hat: np.ndarray,
) -> tuple[dict[str, object], np.ndarray]:
    clean = score_fn(frames)
    zero = score_fn(np.zeros_like(frames))
    shuffled = score_fn(_repaired(frames, perm))
    noisy = score_fn(frames + noise)
    trained = score_fn(frames_train)
    packed = _pack(
        argmax_pick(clean),
        k_te,
        c_te,
        s_te,
        argmax_pick(zero),
        argmax_pick(shuffled),
        argmax_pick(noisy),
        argmax_pick(trained),
        k_tr,
        clean,
        n_cab,
        n_slots,
        unique,
        scorer_hat,
    )
    return packed, clean


def _probability_fn(params: dict[str, np.ndarray], feature: str, width: int) -> ScoreFn:
    temperature = float(GATES["softmax_temperature"])

    def probs(block: np.ndarray) -> np.ndarray:
        logits = sidecar_logits("mlp", params, features_from_frames(feature, block), width)  # type: ignore[arg-type]
        return softmax_probs(logits, temperature)

    return probs


def _score_prior_ce(
    feature: str,
    arm: str,
    seed: int,
    frames: np.ndarray,
    frames_train: np.ndarray,
    k_te: np.ndarray,
    c_te: np.ndarray,
    s_te: np.ndarray,
    k_tr: np.ndarray,
    perm: np.ndarray,
    n_cab: int,
    n_slots: int,
    noise: np.ndarray,
    unique: np.ndarray,
    scorer_hat: np.ndarray,
) -> tuple[dict[str, object], np.ndarray]:
    """Plain CE through the prior fitter. The test matrix has no mode channel."""
    width = expected_width(feature, GATES)  # type: ignore[arg-type]
    x_tr = features_from_frames(feature, frames_train)  # type: ignore[arg-type]
    require_unlabeled_width(x_tr, width)
    params = fit_sidecar("mlp", x_tr, k_tr, GATES, seed, arm, width)
    return _from_scores(
        _probability_fn(params, feature, width),
        frames,
        frames_train,
        k_te,
        c_te,
        s_te,
        k_tr,
        perm,
        noise,
        n_cab,
        n_slots,
        unique,
        scorer_hat,
    )


def _score_mlp_loss(
    loss: LossName,
    arm: str,
    seed: int,
    world: dict[str, object],
    frames: np.ndarray,
    frames_train: np.ndarray,
    k_te: np.ndarray,
    c_te: np.ndarray,
    s_te: np.ndarray,
    k_tr: np.ndarray,
    perm: np.ndarray,
    n_cab: int,
    n_slots: int,
    noise: np.ndarray,
    unique: np.ndarray,
    scorer_hat: np.ndarray,
) -> tuple[dict[str, object], np.ndarray]:
    width = expected_width("concat", GATES)
    x_tr = features_from_frames("concat", frames_train)
    require_unlabeled_width(x_tr, width)
    if loss == "soft_ce":
        target: np.ndarray = teacher_targets(world, frames_train, n_slots)
    elif loss == "hinge" or loss == "focal":
        target = k_tr
    else:
        never: Never = loss
        raise AssertionError(never)
    params = fit_mlp(loss, x_tr, target, GATES, seed, arm, width)
    return _from_scores(
        _probability_fn(params, "concat", width),
        frames,
        frames_train,
        k_te,
        c_te,
        s_te,
        k_tr,
        perm,
        noise,
        n_cab,
        n_slots,
        unique,
        scorer_hat,
    )


def _score_infonce(
    arm: str,
    seed: int,
    frames: np.ndarray,
    frames_train: np.ndarray,
    k_te: np.ndarray,
    c_te: np.ndarray,
    s_te: np.ndarray,
    k_tr: np.ndarray,
    perm: np.ndarray,
    n_cab: int,
    n_slots: int,
    noise: np.ndarray,
    unique: np.ndarray,
    scorer_hat: np.ndarray,
) -> tuple[dict[str, object], np.ndarray]:
    width = expected_width("concat", GATES)
    x_tr = features_from_frames("concat", frames_train)
    require_unlabeled_width(x_tr, width)
    params = fit_infonce(x_tr, k_tr, GATES, seed, arm, width)
    protos = class_prototypes(project_embeddings(params, x_tr, width), k_tr, N_LAWS)

    def scores(block: np.ndarray) -> np.ndarray:
        embedded = project_embeddings(params, features_from_frames("concat", block), width)
        return cosine_to_prototypes(embedded, protos)

    return _from_scores(
        scores, frames, frames_train, k_te, c_te, s_te, k_tr, perm, noise, n_cab, n_slots, unique, scorer_hat
    )


def _score_residual(
    world: dict[str, object],
    frames: np.ndarray,
    frames_train: np.ndarray,
    k_te: np.ndarray,
    c_te: np.ndarray,
    s_te: np.ndarray,
    k_tr: np.ndarray,
    perm: np.ndarray,
    n_cab: int,
    n_slots: int,
    noise: np.ndarray,
    unique: np.ndarray,
    scorer_hat: np.ndarray,
) -> tuple[dict[str, object], np.ndarray]:
    def scores(block: np.ndarray) -> np.ndarray:
        if block.shape[1] < 2:
            raise RuntimeError("residual scoring saw a single frame")
        return residual_scores(world, block[:, 0, :], block[:, 1, :], n_slots)

    return _from_scores(
        scores, frames, frames_train, k_te, c_te, s_te, k_tr, perm, noise, n_cab, n_slots, unique, scorer_hat
    )


def _refuse_banned_eligible() -> None:
    for name in GATES["eligible"]:
        spec = ARM_SPEC[name]
        observation = str(spec["observation"])
        banned = spec["contains_k"] or spec["query_only"] or observation in {"x+mode", "oracle_k"} or "mode" in observation
        if banned:
            raise RuntimeError(f"refusing to score eligible arm {name} with a banned observation")


def _residual_curve(world: dict[str, object], cabinet: int, n_slots: int) -> dict[str, object]:
    """One held cabinet. The curve is the residual surface, not a scored gate."""
    slots = np.arange(n_slots, dtype=np.int64)
    c = np.full(n_slots, cabinet, dtype=np.int64)
    curves: dict[str, list[list[float]]] = {}
    for law, name in enumerate(LAW_NAMES):
        frames = law_orbit_frames(world, c, slots, np.full(n_slots, law, dtype=np.int64), 1, n_slots)
        curves[name] = residual_scores(world, frames[:, 0, :], frames[:, 1, :], n_slots).tolist()
    return {"cabinet": int(cabinet), "slots": slots.tolist(), "residual_by_true_law": curves}


def run_seed(seed: int) -> dict[str, object]:
    if int(seed) == int(GATES["debug_seed_excluded"]):
        raise RuntimeError("debug seed 100 is excluded")
    _refuse_banned_eligible()
    world = build_world(seed, GATES)
    mu = world["mu"]
    sigma = world["sigma"]
    if not isinstance(mu, np.ndarray) or not isinstance(sigma, np.ndarray):
        raise TypeError("world banks must be arrays")
    mu_hash = sha_array(mu)
    sigma_hash = sha_array(sigma)
    n_cab = int(world["n_cab"])
    n_slots = int(GATES["n_slots"])
    data_rng = np.random.default_rng(seed)
    train_c = world["train_c"]
    held_c = world["held_c"]
    if not isinstance(train_c, np.ndarray) or not isinstance(held_c, np.ndarray):
        raise TypeError("cabinet index arrays missing")
    _x_tr, c_tr, s_tr, k_tr = sample_grid(world, train_c, int(GATES["train_reps"]), data_rng, GATES)
    x_te, c_te, s_te, k_te = sample_grid(world, held_c, int(GATES["test_reps"]), data_rng, GATES)
    overlap = int(np.intersect1d(c_tr, c_te).size)
    if overlap != 0:
        raise RuntimeError("held cabinets leaked into the sidecar train set")
    dec_c, dec_s = decode(world, x_te)
    decode_correct = int(((dec_c == c_te) & (dec_s == s_te)).sum())
    if decode_correct != len(x_te):
        raise RuntimeError("clean decode of held x is not exact")
    perm = np.random.default_rng(seed + int(GATES["attack_salt"])).permutation(len(k_te))
    steps_orbit = int(GATES["n_views"]) - 1
    orbit_te = law_orbit_frames(world, c_te, s_te, k_te, steps_orbit, n_slots)
    orbit_tr = law_orbit_frames(world, c_tr, s_tr, k_tr, steps_orbit, n_slots)
    step_te = orbit_te[:, : int(GATES["traj_frames"]), :]
    step_tr = orbit_tr[:, : int(GATES["traj_frames"]), :]
    point_te = orbit_te[:, :1, :]
    point_tr = orbit_tr[:, :1, :]
    step_noise = _noise(seed, "step", step_te.shape)
    point_noise = _noise(seed, "point", point_te.shape)
    shared = (k_te, c_te, s_te, k_tr, perm, n_cab, n_slots)

    law_scores = explained_step_scores(world, orbit_te, n_slots)
    scorer_hat = argmax_pick(law_scores)
    unique = _unique_mask(law_scores)
    law_pack = _pack(
        scorer_hat,
        k_te,
        c_te,
        s_te,
        argmax_pick(explained_step_scores(world, np.zeros_like(orbit_te), n_slots)),
        argmax_pick(explained_step_scores(world, _repaired(orbit_te, perm), n_slots)),
        argmax_pick(explained_step_scores(world, orbit_te + _noise(seed, "orbit", orbit_te.shape), n_slots)),
        argmax_pick(explained_step_scores(world, orbit_tr, n_slots)),
        k_tr,
        law_scores,
        n_cab,
        n_slots,
        unique,
        scorer_hat,
    )
    hinge_pack, hinge_scores = _score_mlp_loss("hinge", "hinge_mlp", seed, world, step_te, step_tr, *shared, step_noise, unique, scorer_hat)
    focal_pack, focal_scores = _score_mlp_loss("focal", "focal_mlp", seed, world, step_te, step_tr, *shared, step_noise, unique, scorer_hat)
    distill_pack, distill_scores = _score_mlp_loss(
        "soft_ce", "distill_mlp", seed, world, step_te, step_tr, *shared, step_noise, unique, scorer_hat
    )
    info_pack, info_scores = _score_infonce("infonce_mlp", seed, step_te, step_tr, *shared, step_noise, unique, scorer_hat)
    residual_pack, residual_score_rows = _score_residual(
        world, step_te, step_tr, *shared, step_noise, unique, scorer_hat
    )
    plain_pack, plain_scores = _score_prior_ce(
        "concat", "plain_ce", seed, step_te, step_tr, *shared, step_noise, unique, scorer_hat
    )
    point_pack, point_scores = _score_prior_ce(
        "point", "no_step_ce", seed, point_te, point_tr, *shared, point_noise, unique, scorer_hat
    )

    mode = np.eye(N_LAWS, dtype=np.float64)[k_te]
    mode_pack = _pack(
        argmax_pick(mode),
        k_te,
        c_te,
        s_te,
        argmax_pick(np.zeros_like(mode)),
        argmax_pick(mode[perm]),
        argmax_pick(mode),
        k_tr.copy(),
        k_tr,
        mode,
        n_cab,
        n_slots,
        unique,
        scorer_hat,
    )
    oracle_scores = np.eye(N_LAWS, dtype=np.float64)[k_te]
    oracle_pack = _pack(
        k_te.copy(),
        k_te,
        c_te,
        s_te,
        k_te.copy(),
        k_te.copy(),
        k_te.copy(),
        k_tr.copy(),
        k_tr,
        oracle_scores,
        n_cab,
        n_slots,
        unique,
        scorer_hat,
    )
    demo_rng = np.random.default_rng(seed + int(GATES["demo_salt"]))
    cd = demo_rng.integers(0, n_cab, size=len(k_te))
    sd = demo_rng.integers(0, n_slots, size=len(k_te))
    same = (cd == c_te) & (sd == s_te)
    sd = np.array(sd, copy=True)
    sd[same] = (sd[same] + 1) % n_slots
    cd_tr = demo_rng.integers(0, n_cab, size=len(k_tr))
    sd_tr = demo_rng.integers(0, n_slots, size=len(k_tr))
    demo = law_orbit_frames(world, cd, sd, k_te, 1, n_slots)
    demo_tr = law_orbit_frames(world, cd_tr, sd_tr, k_tr, 1, n_slots)
    demo_scores = explained_step_scores(world, demo, n_slots)
    demo_pack = _pack(
        argmax_pick(demo_scores),
        k_te,
        c_te,
        s_te,
        argmax_pick(explained_step_scores(world, np.zeros_like(demo), n_slots)),
        argmax_pick(explained_step_scores(world, _repaired(demo, perm), n_slots)),
        argmax_pick(explained_step_scores(world, demo + _noise(seed, "demo", demo.shape), n_slots)),
        argmax_pick(explained_step_scores(world, demo_tr, n_slots)),
        k_tr,
        demo_scores,
        n_cab,
        n_slots,
        unique,
        scorer_hat,
    )
    constant_scores = np.zeros((len(k_te), N_LAWS), dtype=np.float64)
    constant_pack = _pack(
        np.zeros(len(k_te), dtype=np.int64),
        k_te,
        c_te,
        s_te,
        np.zeros(len(k_te), dtype=np.int64),
        np.zeros(len(k_te), dtype=np.int64),
        np.zeros(len(k_te), dtype=np.int64),
        np.zeros(len(k_tr), dtype=np.int64),
        k_tr,
        constant_scores,
        n_cab,
        n_slots,
        unique,
        scorer_hat,
    )
    if sha_array(mu) != mu_hash or sha_array(sigma) != sigma_hash:
        raise RuntimeError("μ/σ changed during the seed")
    held0 = int(GATES["n_train_cab"])
    addr = ((c_te - held0) * n_slots + s_te).astype(np.int64)
    arms = {
        "hinge_mlp": hinge_pack,
        "focal_mlp": focal_pack,
        "infonce_mlp": info_pack,
        "rebuild_residual": residual_pack,
        "distill_mlp": distill_pack,
        "plain_ce": plain_pack,
        "no_step_ce": point_pack,
        "law_scorer": law_pack,
        "constant_prior": constant_pack,
        "mode_bits": mode_pack,
        "oracle_rebuild": oracle_pack,
        "one_demo": demo_pack,
    }
    missing = [name for name in ARM_SPEC if name not in arms]
    if missing:
        raise KeyError("arms not scored: " + ", ".join(missing))
    record: dict[str, object] = {
        "seed": int(seed),
        "mu_hash": mu_hash,
        "sigma_hash": sigma_hash,
        "mu_hash_after": sha_array(mu),
        "sigma_hash_after": sha_array(sigma),
        "decode_correct": decode_correct,
        "decode_n": int(len(x_te)),
        "train_test_cabinet_overlap": overlap,
        "feature_width": {
            "delta": expected_width("delta", GATES),
            "concat": expected_width("concat", GATES),
            "point": expected_width("point", GATES),
        },
        "addr": addr.tolist(),
        "k": k_te.astype(np.int64).tolist(),
        "arms": arms,
        "matrices": {
            "hinge_mlp": _matrix(hinge_scores, k_te),
            "focal_mlp": _matrix(focal_scores, k_te),
            "infonce_mlp": _matrix(info_scores, k_te),
            "rebuild_residual": _matrix(residual_score_rows, k_te),
            "distill_mlp": _matrix(distill_scores, k_te),
            "plain_ce": _matrix(plain_scores, k_te),
            "no_step_ce": _matrix(point_scores, k_te),
            "law_scorer": _matrix(law_scores, k_te),
        },
    }
    if int(seed) == int(GATES["seeds"][0]):
        record["slot_curve"] = _residual_curve(world, int(held_c[0]), n_slots)
    return record


def _mean_matrix(records: list[dict[str, object]], key: str) -> list[list[float]]:
    total = np.zeros((N_LAWS, N_LAWS), dtype=np.float64)
    count = np.zeros(N_LAWS, dtype=np.float64)
    for record in records:
        matrices = record["matrices"]
        if not isinstance(matrices, dict):
            raise TypeError("matrices missing")
        block = matrices[key]
        total += np.asarray(block["sum"], dtype=np.float64)
        count += np.asarray(block["count"], dtype=np.float64)
    mean = np.zeros_like(total)
    for law in range(N_LAWS):
        if count[law] > 0:
            mean[law] = total[law] / count[law]
    return mean.tolist()


def _fmt(value: float) -> str:
    return f"{value:.3f}"


def results_markdown(payload: dict[str, object]) -> str:
    judgment = payload["judgment"]
    if not isinstance(judgment, dict):
        raise TypeError("judgment missing")
    overall = str(judgment["overall"])
    winner = str(judgment["winner"])
    new_win = bool(judgment["claims_new_win"])
    lines = [
        "# Harder step losses",
        "",
        f"Overall: `{overall}`. Winner: **{winner}**. New win over s: **{str(new_win).lower()}**. "
        f"Beats plain CE: **{str(bool(judgment['beats_plain_ce'])).lower()}**. "
        "Query-only open-k: **FAIL**. Not a general model.",
        "",
        "Gates were hashed before seeds 0–3 and fresh seed 7. Chance is 0.20. "
        "The query has no mode bit. The same picks as the rebuild scorer are not a new mechanism.",
        "",
        f"Gate hash `{payload['gate_hash']}`. MI gap on seeds 0–3: {_fmt(float(payload['mi_gap']))} bits. "
        f"Plain CE pooled count {payload['plain_ce_pooled_correct']}/{payload['plain_ce_pooled_n']} "
        f"against the published {payload['prior_ce_pooled_correct']}/{payload['prior_ce_pooled_n']}.",
        "",
        "| Arm | Role | Verdict | Reason | Pooled k | Margin | Nontie k | Within iso | Same as s | Beats s | Beats CE |",
        "|---|---|---|---|---:|---:|---:|---:|---|---|---|",
    ]
    arms = judgment["arms"]
    if not isinstance(arms, dict):
        raise TypeError("arms missing")
    for name, row in arms.items():
        pooled = row["pooled"]
        lines.append(
            "| {name} | {role} | {verdict} | {reason} | {k} | {margin} | {nontie} | {iso} | {same} | {beats} | {beats_ce} |".format(
                name=name,
                role=row["role"],
                verdict=row["verdict"],
                reason=row["reason"],
                k=_fmt(float(pooled["k"])),
                margin=_fmt(float(pooled["margin"])),
                nontie=_fmt(float(pooled["nontie_k"])),
                iso=_fmt(float(pooled["within_iso"])),
                same="yes" if row["same_picks_as_scorer"] else "no",
                beats="yes" if row["beats_rebuild_fit"] else "no",
                beats_ce="yes" if row["beats_plain_ce"] else "no",
            )
        )
    lines.extend(
        [
            "",
            "Figures: `public/data/harder_step_losses_media/harder-step-losses-score-matrix.png`, "
            "`public/data/harder_step_losses_media/harder-step-losses-one-frame.png`, "
            "`public/data/harder_step_losses_media/harder-step-losses-residual-vs-slot.png`.",
            "",
            "Mode bits stay banned at test. This does not close query-only open-k.",
        ]
    )
    return "\n".join(lines) + "\n"


def _heat(ax: plt.Axes, grid: np.ndarray, title: str, vmin: float, vmax: float) -> None:
    ax.imshow(grid, vmin=vmin, vmax=vmax, cmap="viridis")
    labels = list(LAW_NAMES)
    ax.set_xticks(range(N_LAWS), labels, rotation=30, ha="right")
    ax.set_yticks(range(N_LAWS), labels)
    ax.set_xlabel("scored law")
    ax.set_ylabel("true law")
    ax.set_title(title)
    mid = 0.5 * (vmin + vmax)
    for i in range(N_LAWS):
        for j in range(N_LAWS):
            color = "black" if grid[i, j] > mid else "white"
            ax.text(j, i, f"{grid[i, j]:.2f}", ha="center", va="center", color=color, fontsize=7)


def _write_plots(payload: dict[str, object], media_dir: Path) -> None:
    media_dir.mkdir(parents=True, exist_ok=True)
    seeds = {int(seed) for seed in GATES["seeds"]}
    records = [record for record in payload["seeds"] if int(record["seed"]) in seeds]  # type: ignore[index]
    panels = (
        ("hinge_mlp", "hinge, probability", 0.0, 1.0),
        ("focal_mlp", "focal CE, probability", 0.0, 1.0),
        ("distill_mlp", "distill, probability", 0.0, 1.0),
        ("plain_ce", "plain CE, probability", 0.0, 1.0),
        ("infonce_mlp", "InfoNCE, cosine", -1.0, 1.0),
        ("rebuild_residual", "neg squared residual", None, None),
        ("no_step_ce", "no-step CE, probability", 0.0, 1.0),
        ("law_scorer", "rebuild-fit s", 0.0, 1.0),
    )
    fig, axes = plt.subplots(2, 4, figsize=(16.4, 8.2), constrained_layout=True)
    for ax, (key, title, vmin, vmax) in zip(axes.ravel(), panels):
        grid = np.asarray(_mean_matrix(records, key), dtype=np.float64)
        if vmin is None or vmax is None:
            vmin = float(grid.min())
            vmax = float(max(grid.max(), 0.0))
            if abs(vmax - vmin) < 1e-8:
                vmax = vmin + 1.0
        _heat(ax, grid, title, float(vmin), float(vmax))
    fig.suptitle("Mean score on seeds 0–3. The query has no mode bit.", fontsize=12)
    fig.savefig(media_dir / "harder-step-losses-score-matrix.png", dpi=140, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(12.4, 4.2), constrained_layout=True)
    for ax, key, title in zip(
        axes,
        ("no_step_ce", "plain_ce", "law_scorer"),
        ("one frame, plain CE", "unlabeled step, plain CE", "rebuild-fit s"),
    ):
        _heat(ax, np.asarray(_mean_matrix(records, key), dtype=np.float64), title, 0.0, 1.0)
    fig.savefig(media_dir / "harder-step-losses-one-frame.png", dpi=140, bbox_inches="tight")
    plt.close(fig)

    curve = None
    for record in payload["seeds"]:  # type: ignore[index]
        if int(record["seed"]) == int(GATES["seeds"][0]) and "slot_curve" in record:
            curve = record["slot_curve"]
    if curve is None:
        raise RuntimeError("residual slot curve missing")
    fig, axes = plt.subplots(1, N_LAWS, figsize=(12.8, 3.4), sharey=True, constrained_layout=True)
    slots = curve["slots"]
    colors = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#D55E00"]
    labels = list(LAW_NAMES)
    for ax, name in zip(axes, labels):
        grid = np.asarray(curve["residual_by_true_law"][name], dtype=np.float64)
        for law, law_name in enumerate(labels):
            ax.plot(slots, grid[:, law], color=colors[law], label=law_name, linewidth=1.6)
        ax.set_title(name)
        ax.set_xlabel("start slot")
        ax.set_xticks([0, 8, 15])
        ax.axhline(0.0, color="0.5", linewidth=0.6)
    axes[0].set_ylabel("neg squared residual")
    axes[-1].legend(loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False)
    fig.suptitle(
        f"Seed {GATES['seeds'][0]}, cabinet {curve['cabinet']}. Zero is an exact rebuild.",
        fontsize=11,
    )
    fig.savefig(media_dir / "harder-step-losses-residual-vs-slot.png", dpi=140, bbox_inches="tight")
    plt.close(fig)


def _jsonify(obj: object) -> object:
    if isinstance(obj, dict):
        return {str(key): _jsonify(value) for key, value in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonify(value) for value in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


def _check_preregister(path: Path) -> None:
    if not path.is_file():
        raise SystemExit(f"pre-register missing: {path}")
    recorded = read_preregister_hash(path.read_text())
    live = gate_hash()
    if recorded != live:
        raise SystemExit(f"gate hash mismatch at {path}: recorded {recorded} live {live}")


def _summary_numbers(payload: dict[str, object]) -> dict[str, object]:
    judgment = payload["judgment"]
    if not isinstance(judgment, dict):
        raise TypeError("judgment missing")
    arms_out: dict[str, object] = {}
    arms = judgment["arms"]
    if not isinstance(arms, dict):
        raise TypeError("arms missing")
    keep = (
        "verdict",
        "reason",
        "eligible",
        "role",
        "observation",
        "pick",
        "native_score",
        "margin_floor",
        "margin_ok",
        "failed_gates",
        "same_picks_as_scorer",
        "same_picks_as_plain_ce",
        "beats_rebuild_fit",
        "beats_plain_ce",
        "pooled",
        "blind",
        "fresh",
        "confusion_pooled",
    )
    for name, row in arms.items():
        arms_out[name] = {key: row[key] for key in keep}
    return {
        "cursor": {"subagentId": "bc-83ed497a-dd99-58a2-96e6-55d2064d43b6"},
        "overall": judgment["overall"],
        "winner": judgment["winner"],
        "claims_new_win": judgment["claims_new_win"],
        "beats_rebuild_fit": judgment["beats_rebuild_fit"],
        "beats_plain_ce": judgment["beats_plain_ce"],
        "plain_ce_ahead_of_scorer": judgment["plain_ce_ahead_of_scorer"],
        "plain_ce_pooled_correct": payload["plain_ce_pooled_correct"],
        "plain_ce_pooled_n": payload["plain_ce_pooled_n"],
        "prior_ce_pooled_correct": payload["prior_ce_pooled_correct"],
        "prior_ce_pooled_n": payload["prior_ce_pooled_n"],
        "query_only_open_k": "FAIL",
        "scorer_separates": judgment["scorer_separates"],
        "verify": payload.get("verify"),
        "is_general_model": False,
        "gate_hash": payload["gate_hash"],
        "mi_gap": payload["mi_gap"],
        "mi_bits": payload["mi_bits"],
        "mi_shuffle_bits": payload["mi_shuffle_bits"],
        "voids": judgment["voids"],
        "mean_matrices": payload["mean_matrices"],
        "arms": arms_out,
    }


def _write_store_docs(payload: dict[str, object], media_dir: Path) -> None:
    if not STORE_DOCS.is_dir():
        return
    _write_plots(payload, STORE_MEDIA)
    numbers = _summary_numbers(payload)
    (STORE_DOCS / "harder-step-losses-numbers.json").write_text(json.dumps(numbers, indent=2) + "\n")
    if media_dir != STORE_MEDIA:
        return


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--emit-preregister", action="store_true")
    parser.add_argument("--algebra-only", action="store_true")
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    parser.add_argument("--results", default=str(DEFAULT_RESULTS))
    parser.add_argument("--media-dir", default=str(DEFAULT_MEDIA))
    parser.add_argument("--store-media", default=str(STORE_MEDIA))
    args = parser.parse_args()
    if args.algebra_only:
        algebra_checks(GATES)
        print("algebra ok")
        return
    if args.emit_preregister:
        text = preregister_markdown()
        REPO_PREREGISTER.parent.mkdir(parents=True, exist_ok=True)
        REPO_PREREGISTER.write_text(text)
        if STORE_DOCS.is_dir():
            (STORE_DOCS / "harder-step-losses-preregister.md").write_text(STORE_FRONTMATTER + text)
        print(gate_hash())
        return
    _check_preregister(REPO_PREREGISTER)
    if STORE_DOCS.is_dir():
        _check_preregister(STORE_DOCS / "harder-step-losses-preregister.md")
    algebra_checks(GATES)
    seeds = [int(seed) for seed in GATES["seeds"]] + [int(GATES["fresh_seed"])]
    records = []
    for seed in seeds:
        started = time.perf_counter()
        records.append(run_seed(seed))
        print(f"seed {seed} done in {time.perf_counter() - started:.1f}s", file=sys.stderr)
    mi = mi_gap_from_seeds(records)
    judgment = judge_campaign(records, mi_gap=float(mi["mi_gap"]))
    scored = {int(seed) for seed in GATES["seeds"]}
    scored_records = [record for record in records if int(record["seed"]) in scored]
    plain_correct = int(sum(int(record["arms"]["plain_ce"]["k_correct"]) for record in scored_records))  # type: ignore[index]
    plain_n = int(sum(int(record["arms"]["plain_ce"]["n"]) for record in scored_records))  # type: ignore[index]
    matrix_keys = (
        "hinge_mlp",
        "focal_mlp",
        "infonce_mlp",
        "rebuild_residual",
        "distill_mlp",
        "plain_ce",
        "no_step_ce",
        "law_scorer",
    )
    payload = {
        "gate_hash": gate_hash(),
        "mi_gap": mi["mi_gap"],
        "mi_bits": mi["mi_bits"],
        "mi_shuffle_bits": mi["mi_shuffle_bits"],
        "query_only_open_k": "FAIL",
        "is_general_model": False,
        "claims_new_win": judgment["claims_new_win"],
        "beats_rebuild_fit": judgment["beats_rebuild_fit"],
        "beats_plain_ce": judgment["beats_plain_ce"],
        "plain_ce_ahead_of_scorer": judgment["plain_ce_ahead_of_scorer"],
        "plain_ce_pooled_correct": plain_correct,
        "plain_ce_pooled_n": plain_n,
        "prior_ce_pooled_correct": int(GATES["prior_ce_pooled_correct"]),
        "prior_ce_pooled_n": int(GATES["prior_ce_pooled_n"]),
        "seeds": records,
        "judgment": judgment,
        "mean_matrices": {key: _mean_matrix(scored_records, key) for key in matrix_keys},
    }
    clean = _jsonify(payload)
    if not isinstance(clean, dict):
        raise TypeError("payload did not serialize")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(clean, indent=2) + "\n")
    Path(args.results).write_text(results_markdown(clean))
    _write_plots(clean, Path(args.media_dir))
    if args.store_media and Path(args.store_media).parent.is_dir():
        _write_store_docs(clean, Path(args.store_media))
    summary = {
        "overall": judgment["overall"],
        "winner": judgment["winner"],
        "claims_new_win": judgment["claims_new_win"],
        "beats_rebuild_fit": judgment["beats_rebuild_fit"],
        "beats_plain_ce": judgment["beats_plain_ce"],
        "plain_ce_ahead_of_scorer": judgment["plain_ce_ahead_of_scorer"],
        "plain_ce_pooled_correct": plain_correct,
        "plain_ce_pooled_n": plain_n,
        "scorer_separates": judgment["scorer_separates"],
        "voids": judgment["voids"],
        "arms": {
            name: {
                "verdict": row["verdict"],
                "reason": row["reason"],
                "k": row["pooled"]["k"],
                "margin": row["pooled"]["margin"],
                "nontie_k": row["pooled"]["nontie_k"],
                "within_iso": row["pooled"]["within_iso"],
                "blind_k": row["blind"]["k"],
                "fresh_k": row["fresh"]["k"],
                "fresh_margin": row["fresh"]["margin"],
                "train_label": row["pooled"]["train_label"],
                "same_picks_as_scorer": row["same_picks_as_scorer"],
                "same_picks_as_plain_ce": row["same_picks_as_plain_ce"],
                "beats_rebuild_fit": row["beats_rebuild_fit"],
                "beats_plain_ce": row["beats_plain_ce"],
                "failed_gates": row["failed_gates"],
            }
            for name, row in judgment["arms"].items()
        },
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
