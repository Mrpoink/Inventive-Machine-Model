#!/usr/bin/env python3
"""Residual and energy heads against plain CE and rebuild-fit s.

The pre-register hash is checked before any campaign seed is scored. The
attempts read an unlabeled step. Mode bits and train-time input noise cannot
win. Matching the scorer's picks is not a new win.
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Callable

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
from imm.energy_head import algebra_checks as energy_algebra
from imm.energy_head import energy_logits, fit_energy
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
from imm.residual_energy_gates import (
    ARM_SPEC,
    GATES,
    LAW_NAMES,
    gate_hash,
    judge_campaign,
    mi_gap_from_seeds,
    preregister_markdown,
    read_preregister_hash,
)
from imm.unrolled_residual import N_PARAMS, algebra_checks as residual_algebra
from imm.unrolled_residual import fit_unrolled, frozen_residual_scores, unrolled_logits

N_LAWS = 5
ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "public" / "data" / "experiment_residual_energy.json"
DEFAULT_RESULTS = ROOT / "RESULTS_RESIDUAL_ENERGY.md"
DEFAULT_MEDIA = ROOT / "public" / "data" / "residual_energy_media"
REPO_PREREGISTER = ROOT / "docs" / "residual_energy_preregister.md"
STORE = Path("/cursor/stores/bc-2f2b707f-b5e4-489f-9f8c-a4db0006b184")
STORE_DOCS = STORE / "docs"
STORE_MEDIA = STORE / "media"
STORE_FRONTMATTER = """---
cursor:
  subagentId: "bc-a61804ab-468d-560d-931d-ad334930228c"
---

"""
ScoreFn = Callable[[np.ndarray], np.ndarray]


def _noise(seed: int, stream: str, shape: tuple[int, ...]) -> np.ndarray:
    streams = GATES["noise_streams"]
    if not isinstance(streams, dict):
        raise TypeError("noise streams missing")
    rng = np.random.default_rng(int(seed) + int(GATES["noise_rng_salt"]) + int(streams[stream]))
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


def _pair(block: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if block.ndim != 3 or block.shape[1] < 2:
        raise ValueError("a learned head reads a two-frame step")
    return np.asarray(block[:, 0, :], dtype=np.float64), np.asarray(block[:, 1, :], dtype=np.float64)


def _teacher(world: dict[str, object], frames: np.ndarray, n_slots: int) -> np.ndarray:
    scores = explained_step_scores(world, frames, n_slots)
    total = scores.sum(axis=1, keepdims=True)
    if np.any(total <= 0.0):
        raise RuntimeError("rebuild-fit teacher assigned no law")
    return scores / total


def _probability_fn(params: dict[str, np.ndarray], feature: str, width: int) -> ScoreFn:
    temperature = float(GATES["softmax_temperature"])

    def probs(block: np.ndarray) -> np.ndarray:
        logits = sidecar_logits("mlp", params, features_from_frames(feature, block), width)  # type: ignore[arg-type]
        return softmax_probs(logits, temperature)

    return probs


def _unrolled_fn(raw: np.ndarray, mu: np.ndarray, sigma: np.ndarray) -> ScoreFn:
    temperature = float(GATES["softmax_temperature"])

    def probs(block: np.ndarray) -> np.ndarray:
        before, after = _pair(block)
        logits = unrolled_logits(before, after, mu, sigma, raw, GATES)
        return softmax_probs(logits, temperature)

    return probs


def _energy_fn(raw: np.ndarray, mu: np.ndarray, sigma: np.ndarray) -> ScoreFn:
    temperature = float(GATES["softmax_temperature"])

    def probs(block: np.ndarray) -> np.ndarray:
        before, after = _pair(block)
        logits = energy_logits(before, after, mu, sigma, raw, GATES)
        return softmax_probs(logits, temperature)

    return probs


def _refuse_banned_eligible() -> None:
    if bool(GATES["train_input_noise"]):
        raise RuntimeError("refusing to score with train input noise")
    for name in GATES["eligible"]:
        spec = ARM_SPEC[name]
        observation = str(spec["observation"])
        banned = (
            spec["contains_k"]
            or spec["query_only"]
            or observation in {"x+mode", "oracle_k"}
            or "mode" in observation
            or "noise" in observation
        )
        if banned:
            raise RuntimeError(f"refusing to score eligible arm {name} with a banned observation")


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
    _x_te, c_te, s_te, k_te = sample_grid(world, held_c, int(GATES["test_reps"]), data_rng, GATES)
    overlap = int(np.intersect1d(c_tr, c_te).size)
    if overlap != 0:
        raise RuntimeError("held cabinets leaked into the train set")
    steps_orbit = int(GATES["n_views"]) - 1
    orbit_te = law_orbit_frames(world, c_te, s_te, k_te, steps_orbit, n_slots)
    orbit_tr = law_orbit_frames(world, c_tr, s_tr, k_tr, steps_orbit, n_slots)
    step_te = orbit_te[:, : int(GATES["traj_frames"]), :]
    step_tr = orbit_tr[:, : int(GATES["traj_frames"]), :]
    point_te = orbit_te[:, :1, :]
    point_tr = orbit_tr[:, :1, :]
    dec_c, dec_s = decode(world, step_te[:, 0, :])
    decode_correct = int(((dec_c == c_te) & (dec_s == s_te)).sum())
    if decode_correct != len(k_te):
        raise RuntimeError("clean decode of held x is not exact")
    perm = np.random.default_rng(seed + int(GATES["attack_salt"])).permutation(len(k_te))
    step_noise = _noise(seed, "step", step_te.shape)
    point_noise = _noise(seed, "point", point_te.shape)
    before_tr = np.asarray(step_tr[:, 0, :], dtype=np.float64)
    after_tr = np.asarray(step_tr[:, 1, :], dtype=np.float64)
    law_scores = explained_step_scores(world, orbit_te, n_slots)
    scorer_hat = argmax_pick(law_scores)
    unique = _unique_mask(law_scores)
    shared = (k_te, c_te, s_te, k_tr, perm, n_cab, n_slots, unique, scorer_hat)

    def _score(score_fn: ScoreFn, frames: np.ndarray, frames_train: np.ndarray, noise: np.ndarray) -> tuple[dict[str, object], np.ndarray]:
        return _from_scores(score_fn, frames, frames_train, *shared[:5], noise, n_cab, n_slots, unique, scorer_hat)

    raw_params: dict[str, list[float]] = {}
    arm_scores: dict[str, np.ndarray] = {}
    arms: dict[str, object] = {}

    def _timed(name: str, fn: Callable[[], tuple[dict[str, object], np.ndarray]]) -> None:
        started = time.perf_counter()
        packed, scores = fn()
        arms[name] = packed
        arm_scores[name] = scores
        print(
            f"seed {seed} {name} {packed['k_correct']}/{packed['n']} in {time.perf_counter() - started:.1f}s",
            file=sys.stderr,
        )

    def _fit_unrolled(kind: str) -> None:
        teacher = _teacher(world, step_tr, n_slots) if kind == "distill" else None
        head = "distill" if kind == "distill" else "residual"
        raw = fit_unrolled(head, before_tr, after_tr, k_tr, teacher, mu, sigma, GATES)  # type: ignore[arg-type]
        if raw.shape != (N_PARAMS,):
            raise RuntimeError("unrolled head width drifted")
        raw_params["unrolled_residual" if kind == "residual" else "unrolled_distill"] = [float(value) for value in raw]

        def _run() -> tuple[dict[str, object], np.ndarray]:
            return _score(_unrolled_fn(raw, mu, sigma), step_te, step_tr, step_noise)

        _timed("unrolled_residual" if kind == "residual" else "unrolled_distill", _run)

    _fit_unrolled("residual")
    _fit_unrolled("distill")

    def _fit_energy() -> None:
        raw = fit_energy(before_tr, after_tr, k_tr, mu, sigma, GATES)
        if raw.shape != (N_PARAMS,):
            raise RuntimeError("energy head width drifted")
        raw_params["energy_hopfield"] = [float(value) for value in raw]

        def _run() -> tuple[dict[str, object], np.ndarray]:
            return _score(_energy_fn(raw, mu, sigma), step_te, step_tr, step_noise)

        _timed("energy_hopfield", _run)

    _fit_energy()

    def _fit_ce(feature: str, arm: str, frames: np.ndarray, frames_train: np.ndarray, noise: np.ndarray) -> None:
        width = expected_width(feature, GATES)  # type: ignore[arg-type]
        x_tr = features_from_frames(feature, frames_train)  # type: ignore[arg-type]
        require_unlabeled_width(x_tr, width)
        params = fit_sidecar("mlp", x_tr, k_tr, GATES, seed, arm, width)

        def _run() -> tuple[dict[str, object], np.ndarray]:
            return _score(_probability_fn(params, feature, width), frames, frames_train, noise)

        _timed(arm, _run)

    _fit_ce("concat", "plain_ce", step_te, step_tr, step_noise)
    _fit_ce("point", "no_step_ce", point_te, point_tr, point_noise)

    def _frozen() -> tuple[dict[str, object], np.ndarray]:
        def scores_of(block: np.ndarray) -> np.ndarray:
            before, after = _pair(block)
            return frozen_residual_scores(world, before, after, n_slots)

        return _score(scores_of, step_te, step_tr, step_noise)

    _timed("frozen_residual", _frozen)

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
    arms["law_scorer"] = law_pack
    arm_scores["law_scorer"] = law_scores
    print(f"seed {seed} law_scorer {law_pack['k_correct']}/{law_pack['n']}", file=sys.stderr)

    mode = np.eye(N_LAWS, dtype=np.float64)[k_te]
    arms["mode_bits"] = _pack(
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
    arms["oracle_rebuild"] = _pack(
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
    arms["one_demo"] = _pack(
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
    arms["constant_prior"] = _pack(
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
    missing = [name for name in ARM_SPEC if name not in arms]
    if missing:
        raise KeyError("arms not scored: " + ", ".join(missing))
    held0 = int(GATES["n_train_cab"])
    addr = ((c_te - held0) * n_slots + s_te).astype(np.int64)
    matrices = {name: _matrix(arm_scores[name], k_te) for name in arm_scores}
    return {
        "seed": int(seed),
        "mu_hash": mu_hash,
        "sigma_hash": sigma_hash,
        "mu_hash_after": sha_array(mu),
        "sigma_hash_after": sha_array(sigma),
        "decode_correct": decode_correct,
        "decode_n": int(len(k_te)),
        "train_test_cabinet_overlap": overlap,
        "head_calls_decode": False,
        "attempt_n_params": int(N_PARAMS),
        "feature_width": {
            "delta": expected_width("delta", GATES),
            "concat": expected_width("concat", GATES),
            "point": expected_width("point", GATES),
        },
        "raw_params": raw_params,
        "addr": addr.tolist(),
        "k": k_te.astype(np.int64).tolist(),
        "arms": arms,
        "matrices": matrices,
    }


def _mean_matrix(records: list[dict[str, object]], key: str) -> list[list[float]]:
    total = np.zeros((N_LAWS, N_LAWS), dtype=np.float64)
    count = np.zeros(N_LAWS, dtype=np.float64)
    for record in records:
        matrices = record["matrices"]
        if not isinstance(matrices, dict) or key not in matrices:
            continue
        block = matrices[key]
        if not isinstance(block, dict):
            continue
        total += np.asarray(block["sum"], dtype=np.float64)
        count += np.asarray(block["count"], dtype=np.float64)
    mean = np.zeros_like(total)
    for law in range(N_LAWS):
        if count[law] > 0:
            mean[law] = total[law] / count[law]
    return mean.tolist()


def _heat(ax: plt.Axes, grid: np.ndarray, title: str) -> None:
    image = ax.imshow(grid, vmin=0.0, vmax=1.0, cmap="viridis")
    ax.set_xticks(range(N_LAWS), list(LAW_NAMES), rotation=45, ha="right")
    ax.set_yticks(range(N_LAWS), list(LAW_NAMES))
    ax.set_title(title)
    ax.figure.colorbar(image, ax=ax, fraction=0.046, pad=0.04)


def _write_plots(payload: dict[str, object], media_dir: Path) -> None:
    media_dir.mkdir(parents=True, exist_ok=True)
    matrices = payload["mean_matrices"]
    if not isinstance(matrices, dict):
        return
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.6))
    keys = ("unrolled_residual", "energy_hopfield", "plain_ce", "law_scorer")
    for ax, key in zip(axes, keys):
        grid = np.asarray(matrices[key], dtype=np.float64)
        shown = grid / np.clip(grid.sum(axis=1, keepdims=True), 1e-8, None)
        _heat(ax, shown, key)
    fig.tight_layout()
    fig.savefig(media_dir / "residual-energy-score-matrix.png", dpi=140)
    plt.close(fig)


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
    arms = judgment["arms"]
    if not isinstance(arms, dict):
        raise TypeError("arms missing")
    keep = (
        "verdict",
        "reason",
        "eligible",
        "role",
        "margin_floor",
        "margin_ok",
        "failed_gates",
        "same_picks_as_scorer",
        "same_picks_as_plain_ce",
        "same_picks_as_frozen",
        "beats_rebuild_fit",
        "beats_plain_ce",
        "gap_closed",
        "pooled",
        "blind",
        "fresh",
        "confusion_pooled",
    )
    return {
        "cursor": {"subagentId": "bc-a61804ab-468d-560d-931d-ad334930228c"},
        "overall": judgment["overall"],
        "winner": judgment["winner"],
        "claims_new_win": judgment["claims_new_win"],
        "beats_rebuild_fit": judgment["beats_rebuild_fit"],
        "beats_plain_ce": judgment["beats_plain_ce"],
        "gap_closed": judgment["gap_closed"],
        "architecture_claim": judgment["architecture_claim"],
        "query_only_open_k": "FAIL",
        "is_general_model": False,
        "scorer_separates": judgment["scorer_separates"],
        "gate_hash": payload["gate_hash"],
        "mi_gap": payload["mi_gap"],
        "mi_bits": payload["mi_bits"],
        "mi_shuffle_bits": payload["mi_shuffle_bits"],
        "voids": judgment["voids"],
        "plain_ce_pooled_correct": payload["plain_ce_pooled_correct"],
        "plain_ce_pooled_n": payload["plain_ce_pooled_n"],
        "no_step_pooled_correct": payload["no_step_pooled_correct"],
        "law_scorer_pooled_correct": payload["law_scorer_pooled_correct"],
        "law_scorer_pooled_n": payload["law_scorer_pooled_n"],
        "mean_matrices": payload["mean_matrices"],
        "arms": {name: {key: row[key] for key in keep} for name, row in arms.items()},
    }


def results_markdown(payload: dict[str, object]) -> str:
    judgment = payload["judgment"]
    if not isinstance(judgment, dict):
        raise TypeError("judgment missing")
    lines = [
        "# Residual and energy bakeoff",
        "",
        f"Overall: {judgment['overall']}. Winner: {judgment['winner']}.",
        f"Architecture claim: {judgment['architecture_claim']}.",
        f"New win over rebuild-fit s: {judgment['claims_new_win']}.",
        f"Beats plain CE: {judgment['beats_plain_ce']}. Gap closed: {judgment['gap_closed']}.",
        "",
        "| Arm | Verdict | Pooled k | Margin | Blind k | Fresh k | Same as s | Beats CE |",
        "|---|---|---:|---:|---:|---:|---|---|",
    ]
    arms = judgment["arms"]
    if not isinstance(arms, dict):
        raise TypeError("arms missing")
    for name, row in arms.items():
        if not isinstance(row, dict):
            continue
        pooled = row["pooled"]
        blind = row["blind"]
        fresh = row["fresh"]
        if not isinstance(pooled, dict) or not isinstance(blind, dict) or not isinstance(fresh, dict):
            continue
        lines.append(
            f"| {name} | {row['verdict']} | {pooled['k']:.3f} | {pooled['margin']:.3f} | "
            f"{blind['k']:.3f} | {fresh['k']:.3f} | {row['same_picks_as_scorer']} | {row['beats_plain_ce']} |"
        )
    lines.append("")
    lines.append("Query-only open-k: FAIL. Not a general model.")
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--emit-preregister", action="store_true")
    parser.add_argument("--algebra-only", action="store_true")
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    parser.add_argument("--results", default=str(DEFAULT_RESULTS))
    parser.add_argument("--media-dir", default=str(DEFAULT_MEDIA))
    args = parser.parse_args()
    if args.algebra_only:
        residual_algebra(GATES)
        energy_algebra(GATES)
        print("algebra ok")
        return
    if args.emit_preregister:
        text = preregister_markdown()
        REPO_PREREGISTER.parent.mkdir(parents=True, exist_ok=True)
        REPO_PREREGISTER.write_text(text)
        if STORE_DOCS.is_dir():
            (STORE_DOCS / "residual-energy-bakeoff-preregister.md").write_text(STORE_FRONTMATTER + text)
        print(gate_hash())
        return
    _check_preregister(REPO_PREREGISTER)
    if STORE_DOCS.is_dir():
        _check_preregister(STORE_DOCS / "residual-energy-bakeoff-preregister.md")
    residual_algebra(GATES)
    energy_algebra(GATES)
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
    def _sum_arm(name: str, key: str) -> int:
        return int(sum(int(record["arms"][name][key]) for record in scored_records))  # type: ignore[index]

    matrix_keys = (
        "unrolled_residual",
        "energy_hopfield",
        "unrolled_distill",
        "plain_ce",
        "no_step_ce",
        "law_scorer",
        "frozen_residual",
    )
    payload = {
        "gate_hash": gate_hash(),
        "mi_gap": mi["mi_gap"],
        "mi_bits": mi["mi_bits"],
        "mi_shuffle_bits": mi["mi_shuffle_bits"],
        "query_only_open_k": "FAIL",
        "is_general_model": False,
        "plain_ce_pooled_correct": _sum_arm("plain_ce", "k_correct"),
        "plain_ce_pooled_n": _sum_arm("plain_ce", "n"),
        "no_step_pooled_correct": _sum_arm("no_step_ce", "k_correct"),
        "law_scorer_pooled_correct": _sum_arm("law_scorer", "k_correct"),
        "law_scorer_pooled_n": _sum_arm("law_scorer", "n"),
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
    if STORE_DOCS.is_dir():
        _write_plots(clean, STORE_MEDIA)
        numbers = _summary_numbers(clean)
        (STORE_DOCS / "residual-energy-bakeoff-numbers.json").write_text(json.dumps(numbers, indent=2) + "\n")
    print(json.dumps({
        "overall": judgment["overall"],
        "winner": judgment["winner"],
        "architecture_claim": judgment["architecture_claim"],
        "claims_new_win": judgment["claims_new_win"],
        "beats_plain_ce": judgment["beats_plain_ce"],
        "gap_closed": judgment["gap_closed"],
        "voids": judgment["voids"],
        "arms": {
            name: {
                "verdict": row["verdict"],
                "k": row["pooled"]["k"],
                "margin": row["pooled"]["margin"],
                "blind_k": row["blind"]["k"],
                "fresh_k": row["fresh"]["k"],
                "same_picks_as_scorer": row["same_picks_as_scorer"],
                "beats_plain_ce": row["beats_plain_ce"],
                "gap_closed": row["gap_closed"],
                "failed_gates": row["failed_gates"],
            }
            for name, row in judgment["arms"].items()
        },
    }, indent=2))


if __name__ == "__main__":
    main()
