#!/usr/bin/env python3
"""Focal CE versus plain CE on the large EmbMiddle step readout.

The pre-register hash is checked before any scored seed. Eligible arms see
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
import time
from pathlib import Path
from typing import Callable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from imm.focal_large import (
    LossName,
    algebra_checks,
    classifier_param_count,
    embmiddle_param_count,
    fit_classifier,
    logits_of,
    param_count,
    softmax_probs,
)
from imm.focal_large_gates import (
    ARM_SPEC,
    GATES,
    LAW_NAMES,
    gate_hash,
    judge_campaign,
    mi_gap_from_seeds,
    preregister_markdown,
    read_preregister_hash,
)
from imm.geometry_world import (
    apply_law,
    build_world,
    confusion,
    decode,
    iso_mask,
    path_hits,
    rebuild,
    residual_class,
    sample_grid,
    sha_array,
)

ROOT = Path(__file__).resolve().parents[1]
REPO_PREREGISTER = ROOT / "docs" / "focal_large_model_preregister.md"
DEFAULT_OUT = ROOT / "public" / "data" / "experiment_focal_large_model.json"
DEFAULT_RESULTS = ROOT / "RESULTS_FOCAL_LARGE_MODEL.md"
DEFAULT_MEDIA = ROOT / "public" / "data" / "focal_large_model_media"
STORE_DOCS = Path("/cursor/stores/bc-2f2b707f-b5e4-489f-9f8c-a4db0006b184/docs")
STORE_MEDIA = Path("/cursor/stores/bc-2f2b707f-b5e4-489f-9f8c-a4db0006b184/media")
STORE_FRONTMATTER = """---
cursor:
  subagentId: "bc-d53f9609-c382-5421-b08d-590dc9f52534"
---

"""
N_LAWS = int(GATES["n_laws"])
ScoreFn = Callable[[np.ndarray], np.ndarray]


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


def explained_step_scores(world: dict[str, object], frames: np.ndarray, n_slots: int) -> np.ndarray:
    """s(law | frames). One frame has no step, so every law scores 0."""
    if frames.ndim != 3:
        raise ValueError("frames must be (item, time, dim)")
    n, steps, _dim = frames.shape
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
        scores[:, law] = hits / float(n_edges)
    return scores


def concat_pair(frames: np.ndarray) -> np.ndarray:
    if frames.ndim != 3 or frames.shape[1] < 2:
        raise ValueError("a pair needs two frames")
    return np.concatenate((frames[:, 0, :], frames[:, 1, :]), axis=1).astype(np.float64)


def point_frame(frames: np.ndarray) -> np.ndarray:
    if frames.ndim != 3 or frames.shape[1] < 1:
        raise ValueError("a point needs one frame")
    return np.array(frames[:, 0, :], dtype=np.float64, copy=True)


def argmax_pick(scores: np.ndarray) -> np.ndarray:
    """Lowest law index wins a tie. np.argmax already does that."""
    return scores.argmax(axis=1).astype(np.int64)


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


def _noise(seed: int, stream: str, shape: tuple[int, ...]) -> np.ndarray:
    streams = GATES["noise_streams"]
    offset = int(streams[stream])
    rng = np.random.default_rng(int(seed) + int(GATES["noise_rng_salt"]) + offset)
    return rng.normal(0.0, float(GATES["noise_trap_std"]), size=shape).astype(np.float64)


def _repaired(frames: np.ndarray, perm: np.ndarray) -> np.ndarray:
    out = np.array(frames, copy=True)
    if frames.shape[1] > 1:
        out[:, 1:] = frames[perm, 1:]
    return out


def _unique_mask(scores: np.ndarray) -> np.ndarray:
    top = scores.max(axis=1, keepdims=True)
    tied = np.abs(scores - top) <= 1e-8
    return tied.sum(axis=1) == 1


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


def _probability_fn(params: dict[str, np.ndarray], kind: str, width: int) -> ScoreFn:
    def probs(block: np.ndarray) -> np.ndarray:
        if kind == "concat":
            features = concat_pair(block)
        elif kind == "point":
            features = point_frame(block)
        else:
            raise ValueError(f"unknown feature kind {kind}")
        return softmax_probs(logits_of(params, features, width))

    return probs


def _score_readout(
    loss: LossName,
    arm: str,
    kind: str,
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
) -> tuple[dict[str, object], np.ndarray, int]:
    if kind == "concat":
        x_tr = concat_pair(frames_train)
        width = int(GATES["frame_d"]) * 2
    elif kind == "point":
        x_tr = point_frame(frames_train)
        width = int(GATES["frame_d"])
    else:
        raise ValueError(f"unknown feature kind {kind}")
    params = fit_classifier(loss, x_tr, k_tr, GATES, seed, arm, width)
    packed, clean = _from_scores(
        _probability_fn(params, kind, width),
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
    return packed, clean, param_count(params)


def _matrix(scores: np.ndarray, k: np.ndarray) -> dict[str, object]:
    total = np.zeros((N_LAWS, N_LAWS), dtype=np.float64)
    count = np.zeros(N_LAWS, dtype=np.int64)
    for law in range(N_LAWS):
        mask = k.astype(np.int64) == law
        count[law] = int(mask.sum())
        if count[law]:
            total[law] = scores[mask].sum(axis=0)
    return {"sum": total.tolist(), "count": count.tolist()}


def _refuse_banned_eligible() -> None:
    for name in GATES["eligible"]:
        spec = ARM_SPEC[name]
        observation = str(spec["observation"])
        banned = (
            spec["contains_k"]
            or spec["query_only"]
            or observation in {"x+mode", "oracle_k"}
            or "mode" in observation
        )
        if banned:
            raise RuntimeError(f"refusing to score eligible arm {name} with a banned observation")


def run_seed(seed: int) -> dict[str, object]:
    if int(seed) == int(GATES["debug_seed_excluded"]):
        raise RuntimeError("debug seed 100 is excluded")
    _refuse_banned_eligible()
    started = time.time()
    world = build_world(seed, GATES)
    mu = world["mu"]
    sigma = world["sigma"]
    if not isinstance(mu, np.ndarray) or not isinstance(sigma, np.ndarray):
        raise TypeError("world banks must be arrays")
    mu_hash = sha_array(mu)
    sigma_hash = sha_array(sigma)
    n_cab = int(world["n_cab"])
    n_slots = int(GATES["n_slots"])
    frame_d = int(GATES["frame_d"])
    data_rng = np.random.default_rng(seed)
    train_c = world["train_c"]
    held_c = world["held_c"]
    if not isinstance(train_c, np.ndarray) or not isinstance(held_c, np.ndarray):
        raise TypeError("cabinet index arrays missing")
    _x_tr, c_tr, s_tr, k_tr = sample_grid(world, train_c, int(GATES["train_reps"]), data_rng, GATES)
    x_te, c_te, s_te, k_te = sample_grid(world, held_c, int(GATES["test_reps"]), data_rng, GATES)
    overlap = int(np.intersect1d(c_tr, c_te).size)
    if overlap != 0:
        raise RuntimeError("held cabinets leaked into the readout train set")
    dec_c, dec_s = decode(world, x_te)
    decode_correct = int(((dec_c == c_te) & (dec_s == s_te)).sum())
    if decode_correct != len(x_te):
        raise RuntimeError("clean decode of held x is not exact")
    if int(x_te.shape[1]) != frame_d:
        raise RuntimeError("frame width is not the large bake-off dimension")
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
    focal_pack, focal_scores, params_step = _score_readout(
        "focal", "focal_emb", "concat", seed, step_te, step_tr, *shared, step_noise, unique, scorer_hat
    )
    plain_pack, plain_scores, params_plain = _score_readout(
        "ce", "plain_ce", "concat", seed, step_te, step_tr, *shared, step_noise, unique, scorer_hat
    )
    if params_plain != params_step:
        raise RuntimeError("plain CE and focal do not share the step-head size")
    point_pack, point_scores, params_point = _score_readout(
        "ce", "no_step_ce", "point", seed, point_te, point_tr, *shared, point_noise, unique, scorer_hat
    )
    reference = embmiddle_param_count(frame_d, int(GATES["geom_hidden"]))
    if params_step != classifier_param_count(frame_d * 2, int(GATES["geom_hidden"]), N_LAWS):
        raise RuntimeError("step head param count drifted")
    if params_point != classifier_param_count(frame_d, int(GATES["geom_hidden"]), N_LAWS):
        raise RuntimeError("point head param count drifted")
    if reference != int(GATES["embmiddle_reference_params"]):
        raise RuntimeError("EmbMiddle reference count drifted")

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
        "focal_emb": focal_pack,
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
        "feature_width": {"concat": frame_d * 2, "point": frame_d},
        "params_step": int(params_step),
        "params_point": int(params_point),
        "reference_embmiddle_params": int(reference),
        "mode_channel_in_query": False,
        "seconds": round(time.time() - started, 3),
        "addr": addr.tolist(),
        "k": k_te.astype(np.int64).tolist(),
        "arms": arms,
        "matrices": {
            "focal_emb": _matrix(focal_scores, k_te),
            "plain_ce": _matrix(plain_scores, k_te),
            "no_step_ce": _matrix(point_scores, k_te),
            "law_scorer": _matrix(law_scores, k_te),
        },
    }
    print(
        f"seed {seed}: focal {focal_pack['k_correct']}/{focal_pack['n']} "
        f"plain {plain_pack['k_correct']}/{plain_pack['n']} "
        f"s {law_pack['k_correct']}/{law_pack['n']} "
        f"in {record['seconds']}s",
        flush=True,
    )
    return record


def probe_train(seed: int) -> None:
    """Train accuracy only, on the excluded debug seed. Held-out k is not read."""
    if int(seed) != int(GATES["debug_seed_excluded"]):
        raise RuntimeError("the train probe is only allowed on debug seed 100")
    world = build_world(seed, GATES)
    data_rng = np.random.default_rng(seed)
    train_c = world["train_c"]
    if not isinstance(train_c, np.ndarray):
        raise TypeError("cabinet index arrays missing")
    _x, c, s, k = sample_grid(world, train_c, int(GATES["train_reps"]), data_rng, GATES)
    frames = law_orbit_frames(world, c, s, k, 1, int(GATES["n_slots"]))
    features = concat_pair(frames[:, :2, :])
    width = int(GATES["frame_d"]) * 2
    for loss, arm in (("focal", "focal_emb"), ("ce", "plain_ce")):
        started = time.time()
        if loss == "focal":
            params = fit_classifier("focal", features, k, GATES, seed, arm, width)
        else:
            params = fit_classifier("ce", features, k, GATES, seed, arm, width)
        pred = argmax_pick(softmax_probs(logits_of(params, features, width)))
        acc = float((pred == k).mean())
        print(f"probe seed {seed} {arm} train_acc {acc:.4f} seconds {time.time() - started:.1f}", flush=True)


def _mean_matrix(records: list[dict[str, object]], key: str) -> np.ndarray:
    total = np.zeros((N_LAWS, N_LAWS), dtype=np.float64)
    count = np.zeros(N_LAWS, dtype=np.float64)
    for record in records:
        matrices = record["matrices"]
        if not isinstance(matrices, dict):
            raise TypeError("matrices missing")
        block = matrices[key]
        if not isinstance(block, dict):
            raise TypeError("matrix block missing")
        total += np.asarray(block["sum"], dtype=np.float64)
        count += np.asarray(block["count"], dtype=np.float64)
    return total / np.maximum(count[:, None], 1.0)


def _heat(ax: plt.Axes, grid: np.ndarray, title: str) -> None:
    image = ax.imshow(grid, vmin=0.0, vmax=1.0, cmap="magma")
    ax.set_xticks(range(N_LAWS), LAW_NAMES, rotation=45, ha="right")
    ax.set_yticks(range(N_LAWS), LAW_NAMES)
    ax.set_title(title)
    ax.set_xlabel("score")
    ax.set_ylabel("true law")
    for i in range(N_LAWS):
        for j in range(N_LAWS):
            ax.text(j, i, f"{grid[i, j]:.2f}", ha="center", va="center", color="white", fontsize=8)
    return image


def _write_plots(records: list[dict[str, object]], media_dir: Path) -> None:
    media_dir.mkdir(parents=True, exist_ok=True)
    pooled = [record for record in records if int(record["seed"]) in {int(seed) for seed in GATES["seeds"]}]
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.2))
    titles = {
        "focal_emb": "focal CE",
        "plain_ce": "plain CE",
        "law_scorer": "rebuild-fit s",
    }
    image = None
    for ax, key in zip(axes, ("focal_emb", "plain_ce", "law_scorer")):
        image = _heat(ax, _mean_matrix(pooled, key), titles[key])
    if image is not None:
        fig.colorbar(image, ax=axes, fraction=0.046, pad=0.04)
    fig.suptitle("Large EmbMiddle step readout, seeds 0–3")
    fig.tight_layout()
    fig.savefig(media_dir / "focal-large-model-score-matrix.png", dpi=140)
    plt.close(fig)


def _check_preregister(path: Path) -> None:
    if not path.is_file():
        raise RuntimeError(f"pre-register missing: {path}")
    recorded = read_preregister_hash(path.read_text())
    live = gate_hash()
    if recorded != live:
        raise RuntimeError(f"pre-register hash {recorded} does not match the gate blob {live}")


def _summary(judgment: dict[str, object], mi: dict[str, float]) -> dict[str, object]:
    arms = judgment["arms"]
    if not isinstance(arms, dict):
        raise TypeError("judgment arms missing")
    out: dict[str, object] = {
        "overall": judgment["overall"],
        "winner": judgment["winner"],
        "claims_new_win": judgment["claims_new_win"],
        "beats_rebuild_fit": judgment["beats_rebuild_fit"],
        "beats_plain_ce": judgment["beats_plain_ce"],
        "query_only_open_k": judgment["query_only_open_k"],
        "is_general_model": judgment["is_general_model"],
        "verify": "PENDING",
        "gate_hash": gate_hash(),
        "mi_gap": mi["mi_gap"],
        "scale_point": GATES["scale_point"],
        "frame_d": GATES["frame_d"],
        "geom_hidden": GATES["geom_hidden"],
        "embmiddle_reference_params": GATES["embmiddle_reference_params"],
        "classifier_step_params": GATES["classifier_step_params"],
        "train_epochs": GATES["train_epochs"],
    }
    for name, row in arms.items():
        if not isinstance(row, dict):
            continue
        pooled = row["pooled"]
        fresh = row["fresh"]
        blind = row["blind"]
        if not isinstance(pooled, dict) or not isinstance(fresh, dict) or not isinstance(blind, dict):
            continue
        out[name] = {
            "verdict": row["verdict"],
            "reason": row["reason"],
            "pooled_k": pooled["k"],
            "pooled_correct": int(pooled["k_correct"]),
            "pooled_n": int(pooled["n"]),
            "pooled_margin": pooled["margin"],
            "blind_k": blind["k"],
            "blind_margin": blind["margin"],
            "fresh_k": fresh["k"],
            "fresh_correct": int(fresh["k_correct"]),
            "fresh_n": int(fresh["n"]),
            "fresh_margin": fresh["margin"],
            "nontie_k": pooled["nontie_k"],
            "within_iso": pooled["within_iso"],
            "train_label": pooled["train_label"],
            "beats_rebuild_fit": row["beats_rebuild_fit"],
            "beats_plain_ce": row["beats_plain_ce"],
            "same_picks_as_scorer": row["same_picks_as_scorer"],
        }
    return out


def _jsonify(obj: object) -> object:
    if isinstance(obj, dict):
        return {str(key): _jsonify(value) for key, value in obj.items()}
    if isinstance(obj, list):
        return [_jsonify(value) for value in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    return obj


def results_markdown(summary: dict[str, object]) -> str:
    def line(name: str) -> str:
        row = summary[name]
        if not isinstance(row, dict):
            raise TypeError(name)
        return (
            f"| {name} | {row['verdict']} | {row['pooled_correct']}/{row['pooled_n']} "
            f"| {float(row['pooled_k']):.3f} | {float(row['pooled_margin']):.3f} "
            f"| {row['fresh_correct']}/{row['fresh_n']} | {float(row['fresh_k']):.3f} "
            f"| {float(row['fresh_margin']):.3f} |"
        )

    rows = "\n".join(line(name) for name in ("law_scorer", "plain_ce", "focal_emb", "no_step_ce"))
    return f"""# Focal CE on the large EmbMiddle

Overall `{summary['overall']}`. Winner `{summary['winner']}`. Beats rebuild-fit: `{summary['beats_rebuild_fit']}`. Beats plain CE: `{summary['beats_plain_ce']}`. Query-only open-k: `{summary['query_only_open_k']}`. Not a general model.

Scale point `{summary['scale_point']}`: frame d={summary['frame_d']}, hidden={summary['geom_hidden']}, reference EmbMiddle params {summary['embmiddle_reference_params']}, step head {summary['classifier_step_params']}, epochs {summary['train_epochs']}. Gate `{summary['gate_hash']}`.

| Arm | Verdict | Pooled count | Pooled k | Pooled margin | Fresh count | Fresh k | Fresh margin |
|---|---|---:|---:|---:|---:|---:|---:|
{rows}

Mode bits stay a banned control. The tiny sidecar citation is plain CE 2432/4096 and focal 2661/4096 (margin 0.454). Those counts are not gates on this trunk.
"""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--emit-preregister", action="store_true")
    parser.add_argument("--algebra-only", action="store_true")
    parser.add_argument("--probe-train", action="store_true")
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    parser.add_argument("--results", default=str(DEFAULT_RESULTS))
    parser.add_argument("--media-dir", default=str(DEFAULT_MEDIA))
    args = parser.parse_args()
    algebra_checks(GATES)
    if args.algebra_only:
        print("algebra PASS", flush=True)
        return
    if args.probe_train:
        probe_train(int(GATES["debug_seed_excluded"]))
        return
    if args.emit_preregister:
        text = preregister_markdown()
        REPO_PREREGISTER.parent.mkdir(parents=True, exist_ok=True)
        REPO_PREREGISTER.write_text(text)
        store_path = STORE_DOCS / "focal-large-model-preregister.md"
        store_path.write_text(STORE_FRONTMATTER + text)
        print(f"wrote pre-register {gate_hash()}", flush=True)
        return
    _check_preregister(REPO_PREREGISTER)
    _check_preregister(STORE_DOCS / "focal-large-model-preregister.md")
    seeds = [int(seed) for seed in GATES["seeds"]] + [int(GATES["fresh_seed"])]
    records = [run_seed(seed) for seed in seeds]
    mi = mi_gap_from_seeds(records)
    judgment = judge_campaign(records, mi_gap=float(mi["mi_gap"]))
    summary = _summary(judgment, mi)
    payload = {
        "cursor": {"subagentId": "bc-d53f9609-c382-5421-b08d-590dc9f52534"},
        "gate_hash": gate_hash(),
        "mi": mi,
        "summary": summary,
        "judgment": judgment,
        "seeds": records,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(_jsonify(payload), indent=2, sort_keys=True) + "\n")
    Path(args.results).write_text(results_markdown(summary))
    _write_plots(records, Path(args.media_dir))
    store_numbers = STORE_DOCS / "focal-large-model-numbers.json"
    store_numbers.write_text(json.dumps(_jsonify({"summary": summary, "judgment": judgment, "mi": mi}), indent=2, sort_keys=True) + "\n")
    store_plot = STORE_MEDIA / "focal-large-model-score-matrix.png"
    store_plot.write_bytes((Path(args.media_dir) / "focal-large-model-score-matrix.png").read_bytes())
    print(json.dumps(_jsonify(summary), indent=2, sort_keys=True), flush=True)
    if judgment["overall"] == "VOID":
        raise SystemExit("campaign VOID: " + "; ".join(str(item) for item in judgment["voids"]))


if __name__ == "__main__":
    main()
