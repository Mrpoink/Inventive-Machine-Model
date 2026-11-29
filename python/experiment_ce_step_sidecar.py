#!/usr/bin/env python3
"""CE sidecar and known-step memory, against rebuild-fit s.

The pre-register hash is checked before any seed is scored. Eligible arms see
unlabeled frames only. Mode bits, a law-name label, and oracle k are controls
and cannot win. Matching the scorer's picks is not a new win.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Literal

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from imm.ce_gates import (
    ARM_SPEC,
    GATES,
    LAW_NAMES,
    gate_hash,
    judge_campaign,
    mi_gap_from_seeds,
    preregister_markdown,
    read_preregister_hash,
)
from imm.ce_sidecar import (
    algebra_checks,
    argmax_pick,
    choose_pick,
    collision_count,
    expected_width,
    explained_step_scores,
    features_from_frames,
    fit_sidecar,
    law_orbit_frames,
    memory_class_scores,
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

ROOT = Path(__file__).resolve().parents[1]
REPO_PREREGISTER = ROOT / "docs" / "ce_step_sidecar_preregister.md"
DEFAULT_OUT = ROOT / "public" / "data" / "experiment_ce_step_sidecar.json"
DEFAULT_RESULTS = ROOT / "RESULTS_CE_STEP_SIDECAR.md"
DEFAULT_MEDIA = ROOT / "public" / "data" / "ce_step_sidecar_media"
STORE_DOCS = Path("/cursor/stores/bc-2f2b707f-b5e4-489f-9f8c-a4db0006b184/docs")
STORE_MEDIA = Path("/cursor/stores/bc-2f2b707f-b5e4-489f-9f8c-a4db0006b184/media")
STORE_FRONTMATTER = """---
cursor:
  subagentId: "bc-4b58d365-d56e-577d-93ee-c5468bc54814"
---

"""
N_LAWS = int(GATES["n_laws"])
FeatureKind = Literal["delta", "concat", "point"]
ModelKind = Literal["linear", "mlp"]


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


def _soft_rng(seed: int, arm: str, trap: int) -> np.random.Generator:
    salts = GATES["softmax_arm_salt"]
    return np.random.default_rng(int(seed) + int(GATES["softmax_salt"]) + int(salts[arm]) + int(trap))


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


def _score_sidecar(
    kind: ModelKind,
    feature: FeatureKind,
    arm: str,
    seed: int,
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
    width = expected_width(feature, GATES)
    x_tr = features_from_frames(feature, frames_train)
    require_unlabeled_width(x_tr, width)
    params = fit_sidecar(kind, x_tr, k_tr, GATES, seed, arm, width)
    temperature = float(GATES["softmax_temperature"])

    def probs(block: np.ndarray) -> np.ndarray:
        return softmax_probs(sidecar_logits(kind, params, features_from_frames(feature, block), width), temperature)

    clean = probs(frames)
    zero = probs(np.zeros_like(frames))
    shuffled = probs(_repaired(frames, perm))
    noisy = probs(frames + noise)
    trained = probs(frames_train)
    return (
        _pack(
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
        ),
        clean,
    )


def _score_memory(
    feature: FeatureKind,
    arm: str,
    pick: Literal["argmax", "softmax"],
    seed: int,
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
    width = expected_width(feature, GATES)
    bank = features_from_frames(feature, frames_train)
    require_unlabeled_width(bank, width)
    temperature = float(GATES["softmax_temperature"])
    offsets = [int(value) for value in GATES["softmax_trap_offsets"]]

    def masses(block: np.ndarray) -> np.ndarray:
        query = features_from_frames(feature, block)
        require_unlabeled_width(query, width)
        return memory_class_scores(query, bank, k_tr, N_LAWS)

    def chosen(block: np.ndarray, trap: int) -> tuple[np.ndarray, np.ndarray]:
        scores = masses(block)
        if pick == "softmax":
            return choose_pick(pick, scores, _soft_rng(seed, arm, trap), temperature), scores
        return choose_pick(pick, scores, np.random.default_rng(0), temperature), scores

    clean_hat, clean = chosen(frames, 0)
    zero_hat, _ = chosen(np.zeros_like(frames), offsets[0])
    shuf_hat, _ = chosen(_repaired(frames, perm), offsets[1])
    noise_hat, _ = chosen(frames + noise, offsets[2])
    train_hat, _ = chosen(frames_train, offsets[3])
    return (
        _pack(
            clean_hat,
            k_te,
            c_te,
            s_te,
            zero_hat,
            shuf_hat,
            noise_hat,
            train_hat,
            k_tr,
            clean,
            n_cab,
            n_slots,
            unique,
            scorer_hat,
        ),
        clean,
    )


def run_seed(seed: int) -> dict[str, object]:
    if int(seed) == int(GATES["debug_seed_excluded"]):
        raise RuntimeError("debug seed 100 is excluded")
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

    linear_pack, linear_scores = _score_sidecar(
        "linear", "delta", "ce_linear_delta", seed, step_te, step_tr, k_te, c_te, s_te, k_tr,
        perm, step_noise, n_cab, n_slots, unique, scorer_hat,
    )
    mlp_pack, mlp_scores = _score_sidecar(
        "mlp", "concat", "ce_mlp_concat", seed, step_te, step_tr, k_te, c_te, s_te, k_tr,
        perm, step_noise, n_cab, n_slots, unique, scorer_hat,
    )
    linear_point_pack, linear_point_scores = _score_sidecar(
        "linear", "point", "ce_linear_point", seed, point_te, point_tr, k_te, c_te, s_te, k_tr,
        perm, point_noise, n_cab, n_slots, unique, scorer_hat,
    )
    mlp_point_pack, mlp_point_scores = _score_sidecar(
        "mlp", "point", "ce_mlp_point", seed, point_te, point_tr, k_te, c_te, s_te, k_tr,
        perm, point_noise, n_cab, n_slots, unique, scorer_hat,
    )
    memory_pack, memory_scores = _score_memory(
        "delta", "memory_attention_argmax", "argmax", seed, step_te, step_tr, k_te, c_te, s_te, k_tr,
        perm, step_noise, n_cab, n_slots, unique, scorer_hat,
    )
    memory_soft_pack, memory_soft_scores = _score_memory(
        "delta", "memory_attention_softmax", "softmax", seed, step_te, step_tr, k_te, c_te, s_te, k_tr,
        perm, step_noise, n_cab, n_slots, unique, scorer_hat,
    )
    memory_point_pack, memory_point_scores = _score_memory(
        "point", "memory_point_argmax", "argmax", seed, point_te, point_tr, k_te, c_te, s_te, k_tr,
        perm, point_noise, n_cab, n_slots, unique, scorer_hat,
    )
    memory_point_soft_pack, memory_point_soft_scores = _score_memory(
        "point", "memory_point_softmax", "softmax", seed, point_te, point_tr, k_te, c_te, s_te, k_tr,
        perm, point_noise, n_cab, n_slots, unique, scorer_hat,
    )
    if memory_soft_scores.tobytes() != memory_scores.tobytes():
        raise RuntimeError("memory softmax and argmax were scored on different arrays")
    if memory_point_soft_scores.tobytes() != memory_point_scores.tobytes():
        raise RuntimeError("point-memory softmax and argmax were scored on different arrays")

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
        "ce_linear_delta": linear_pack,
        "ce_mlp_concat": mlp_pack,
        "ce_linear_point": linear_point_pack,
        "ce_mlp_point": mlp_point_pack,
        "memory_attention_argmax": memory_pack,
        "memory_attention_softmax": memory_soft_pack,
        "memory_point_argmax": memory_point_pack,
        "memory_point_softmax": memory_point_soft_pack,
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
            "ce_linear_delta": _matrix(linear_scores, k_te),
            "ce_mlp_concat": _matrix(mlp_scores, k_te),
            "ce_linear_point": _matrix(linear_point_scores, k_te),
            "ce_mlp_point": _matrix(mlp_point_scores, k_te),
            "memory_attention": _matrix(memory_scores, k_te),
            "memory_point": _matrix(memory_point_scores, k_te),
            "law_scorer": _matrix(law_scores, k_te),
        },
    }
    if int(seed) == int(GATES["seeds"][0]):
        record["slot_curve"] = _slot_curve(world, int(held_c[0]), n_slots, seed)
    return record


def _slot_curve(world: dict[str, object], cabinet: int, n_slots: int, seed: int) -> dict[str, object]:
    """One held cabinet, every slot and law. The curve is not a scored gate."""
    slots = np.arange(n_slots, dtype=np.int64)
    c = np.full(n_slots, cabinet, dtype=np.int64)
    train_c = world["train_c"]
    if not isinstance(train_c, np.ndarray):
        raise TypeError("cabinet index arrays missing")
    data_rng = np.random.default_rng(seed)
    _x_tr, c_tr, s_tr, k_tr = sample_grid(world, train_c, int(GATES["train_reps"]), data_rng, GATES)
    step_tr = law_orbit_frames(world, c_tr, s_tr, k_tr, 1, n_slots)
    bank = features_from_frames("delta", step_tr)
    curves: dict[str, list[list[float]]] = {}
    for law, name in enumerate(LAW_NAMES):
        frames = law_orbit_frames(world, c, slots, np.full(n_slots, law, dtype=np.int64), 1, n_slots)
        query = features_from_frames("delta", frames)
        curves[name] = memory_class_scores(query, bank, k_tr, N_LAWS).tolist()
    return {"seed": int(seed), "cabinet": cabinet, "slots": slots.tolist(), "memory_by_true_law": curves}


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
    if new_win:
        claim = "A sidecar or memory arm beat rebuild-fit s on the pre-registered accuracy gates."
    else:
        claim = "Neither the CE sidecar nor known-step memory beat rebuild-fit s."
    lines = [
        "# CE step sidecar",
        "",
        f"Overall: `{overall}`. Winner: **{winner}**. New win over s: **{str(new_win).lower()}**. "
        "Query-only open-k: **FAIL**. Not a general model.",
        "",
        claim,
        "",
        "Gates were hashed before seeds 0–3 and fresh seed 7. Chance is 0.20. "
        "The query has no mode bit. Training may use k. Test rows do not. "
        "The same picks as the rebuild scorer are not a new mechanism.",
        "",
        f"Gate hash `{payload['gate_hash']}`. MI gap on seeds 0–3: {_fmt(float(payload['mi_gap']))} bits.",
        "",
        "| Arm | Role | Verdict | Reason | Pooled k | Margin | Nontie k | Within iso | Same picks as s | Beats s |",
        "|---|---|---|---|---:|---:|---:|---:|---|---|",
    ]
    arms = judgment["arms"]
    if not isinstance(arms, dict):
        raise TypeError("arms missing")
    for name, row in arms.items():
        pooled = row["pooled"]
        lines.append(
            "| {name} | {role} | {verdict} | {reason} | {k} | {margin} | {nontie} | {iso} | {same} | {beats} |".format(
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
            )
        )
    lines.extend(
        [
            "",
            "Figures: `public/data/ce_step_sidecar_media/ce-step-sidecar-score-matrix.png`, "
            "`public/data/ce_step_sidecar_media/ce-step-sidecar-one-frame.png`, "
            "`public/data/ce_step_sidecar_media/ce-step-sidecar-memory-vs-slot.png`.",
            "",
            "This does not close query-only open-k. Mode bits stay banned at test.",
        ]
    )
    return "\n".join(lines) + "\n"


def _heat(ax: plt.Axes, grid: np.ndarray, title: str, vmin: float, vmax: float, cmap: str) -> plt.cm.ScalarMappable:
    image = ax.imshow(grid, vmin=vmin, vmax=vmax, cmap=cmap)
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
    return image


def _write_plots(payload: dict[str, object], media_dir: Path) -> None:
    media_dir.mkdir(parents=True, exist_ok=True)
    seeds = {int(seed) for seed in GATES["seeds"]}
    records = [record for record in payload["seeds"] if int(record["seed"]) in seeds]  # type: ignore[index]
    linear = np.asarray(_mean_matrix(records, "ce_linear_delta"), dtype=np.float64)
    mlp = np.asarray(_mean_matrix(records, "ce_mlp_concat"), dtype=np.float64)
    memory = np.asarray(_mean_matrix(records, "memory_attention"), dtype=np.float64)
    scorer = np.asarray(_mean_matrix(records, "law_scorer"), dtype=np.float64)
    point = np.asarray(_mean_matrix(records, "ce_mlp_point"), dtype=np.float64)
    memory_point = np.asarray(_mean_matrix(records, "memory_point"), dtype=np.float64)

    fig, axes = plt.subplots(1, 4, figsize=(16.4, 4.2), constrained_layout=True)
    _heat(axes[0], linear, "linear CE on Δ", 0.0, 1.0, "viridis")
    _heat(axes[1], mlp, "MLP CE on concat", 0.0, 1.0, "viridis")
    _heat(axes[2], memory, "memory attention", 0.0, 1.0, "viridis")
    image = _heat(axes[3], scorer, "rebuild-fit s", 0.0, 1.0, "viridis")
    fig.colorbar(image, ax=axes[3], fraction=0.046, pad=0.04)
    fig.suptitle("Mean score on seeds 0–3. CE and memory are probabilities. s is a fraction.", fontsize=11)
    fig.savefig(media_dir / "ce-step-sidecar-score-matrix.png", dpi=140, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(8.8, 4.2), constrained_layout=True)
    _heat(axes[0], point, "MLP, one frame", 0.0, 1.0, "viridis")
    image = _heat(axes[1], memory_point, "memory, one frame", 0.0, 1.0, "viridis")
    fig.colorbar(image, ax=axes[1], fraction=0.046, pad=0.04)
    fig.savefig(media_dir / "ce-step-sidecar-one-frame.png", dpi=140, bbox_inches="tight")
    plt.close(fig)

    curve = None
    for record in payload["seeds"]:  # type: ignore[index]
        if int(record["seed"]) == int(GATES["seeds"][0]) and "slot_curve" in record:
            curve = record["slot_curve"]
    if curve is None:
        raise RuntimeError("slot curve missing")
    fig, axes = plt.subplots(1, N_LAWS, figsize=(12.8, 3.4), sharey=True, constrained_layout=True)
    slots = curve["slots"]
    colors = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#D55E00"]
    labels = list(LAW_NAMES)
    for ax, name in zip(axes, labels):
        grid = np.asarray(curve["memory_by_true_law"][name], dtype=np.float64)
        for law, law_name in enumerate(labels):
            ax.plot(slots, grid[:, law], color=colors[law], label=law_name, linewidth=1.6)
        ax.set_title(name)
        ax.set_xlabel("start slot")
        ax.set_xticks([0, 8, 15])
    axes[0].set_ylabel("attention mass")
    axes[-1].legend(loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False)
    fig.suptitle(
        f"Seed {curve['seed']}, cabinet {curve['cabinet']}. Query step attends to stored training steps.",
        fontsize=11,
    )
    fig.savefig(media_dir / "ce-step-sidecar-memory-vs-slot.png", dpi=140, bbox_inches="tight")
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
        "beats_rebuild_fit",
        "pooled",
        "blind",
        "fresh",
        "confusion_pooled",
    )
    for name, row in arms.items():
        arms_out[name] = {key: row[key] for key in keep}
    return {
        "cursor": {"subagentId": "bc-4b58d365-d56e-577d-93ee-c5468bc54814"},
        "overall": judgment["overall"],
        "winner": judgment["winner"],
        "claims_new_win": judgment["claims_new_win"],
        "beats_rebuild_fit": judgment["beats_rebuild_fit"],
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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--emit-preregister", action="store_true")
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    parser.add_argument("--results", default=str(DEFAULT_RESULTS))
    parser.add_argument("--media-dir", default=str(DEFAULT_MEDIA))
    parser.add_argument("--store-media", default=str(STORE_MEDIA))
    args = parser.parse_args()
    if args.emit_preregister:
        text = preregister_markdown()
        REPO_PREREGISTER.parent.mkdir(parents=True, exist_ok=True)
        REPO_PREREGISTER.write_text(text)
        if STORE_DOCS.is_dir():
            (STORE_DOCS / "ce-step-sidecar-preregister.md").write_text(STORE_FRONTMATTER + text)
        print(gate_hash())
        return
    _check_preregister(REPO_PREREGISTER)
    store_pre = STORE_DOCS / "ce-step-sidecar-preregister.md"
    if STORE_DOCS.is_dir():
        _check_preregister(store_pre)
    algebra_checks(GATES)
    seeds = [int(seed) for seed in GATES["seeds"]] + [int(GATES["fresh_seed"])]
    records = [run_seed(seed) for seed in seeds]
    mi = mi_gap_from_seeds(records)
    judgment = judge_campaign(records, mi_gap=float(mi["mi_gap"]))
    scored = {int(seed) for seed in GATES["seeds"]}
    scored_records = [record for record in records if int(record["seed"]) in scored]
    payload = {
        "gate_hash": gate_hash(),
        "mi_gap": mi["mi_gap"],
        "mi_bits": mi["mi_bits"],
        "mi_shuffle_bits": mi["mi_shuffle_bits"],
        "query_only_open_k": "FAIL",
        "is_general_model": False,
        "claims_new_win": judgment["claims_new_win"],
        "beats_rebuild_fit": judgment["beats_rebuild_fit"],
        "seeds": records,
        "judgment": judgment,
        "mean_matrices": {
            "ce_linear_delta": _mean_matrix(scored_records, "ce_linear_delta"),
            "ce_mlp_concat": _mean_matrix(scored_records, "ce_mlp_concat"),
            "ce_linear_point": _mean_matrix(scored_records, "ce_linear_point"),
            "ce_mlp_point": _mean_matrix(scored_records, "ce_mlp_point"),
            "memory_attention": _mean_matrix(scored_records, "memory_attention"),
            "memory_point": _mean_matrix(scored_records, "memory_point"),
            "law_scorer": _mean_matrix(scored_records, "law_scorer"),
        },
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
        _write_plots(clean, Path(args.store_media))
        numbers = _summary_numbers(clean)
        (STORE_DOCS / "ce-step-sidecar-numbers.json").write_text(json.dumps(numbers, indent=2) + "\n")
    summary = {
        "overall": judgment["overall"],
        "winner": judgment["winner"],
        "claims_new_win": judgment["claims_new_win"],
        "beats_rebuild_fit": judgment["beats_rebuild_fit"],
        "scorer_separates": judgment["scorer_separates"],
        "voids": judgment["voids"],
        "arms": {
            name: {
                "verdict": row["verdict"],
                "reason": row["reason"],
                "k": row["pooled"]["k"],
                "margin": row["pooled"]["margin"],
                "nontie_k": row["pooled"]["nontie_k"],
                "train_label": row["pooled"]["train_label"],
                "same_picks_as_scorer": row["same_picks_as_scorer"],
                "beats_rebuild_fit": row["beats_rebuild_fit"],
                "failed_gates": row["failed_gates"],
            }
            for name, row in judgment["arms"].items()
        },
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
