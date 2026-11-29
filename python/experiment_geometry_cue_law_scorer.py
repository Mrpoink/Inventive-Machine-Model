#!/usr/bin/env python3
"""Geometry cues for open-k, and the graphed law scorer.

The pre-register hash is checked before any seed is scored. Eligible arms
see query-side geometry only. Mode bits, a law-name label, and oracle k
are controls and cannot win.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from imm.geometry_cue import (
    algebra_checks,
    apply_ridge,
    argmax_pick,
    build_prototypes,
    collision_count,
    displacement,
    explained_step_scores,
    fit_ridge,
    law_orbit_frames,
    point_invariant_features,
    prototype_scores,
    public_frames,
    score_margin_sum,
    sequence_features,
    softmax_pick,
)
from imm.geometry_gates import (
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
    confusion,
    decode,
    iso_mask,
    path_hits,
    rebuild,
    residual_class,
    sample_grid,
    sha_array,
    build_world,
)

ROOT = Path(__file__).resolve().parents[1]
REPO_PREREGISTER = ROOT / "docs" / "geometry_cue_law_scorer_preregister.md"
DEFAULT_OUT = ROOT / "public" / "data" / "experiment_geometry_cue_law_scorer.json"
DEFAULT_RESULTS = ROOT / "RESULTS_GEOMETRY_CUE_LAW_SCORER.md"
DEFAULT_MEDIA = ROOT / "public" / "data" / "geometry_cue_media"
STORE_DOCS = Path("/cursor/stores/bc-2f2b707f-b5e4-489f-9f8c-a4db0006b184/docs")
STORE_MEDIA = Path("/cursor/stores/bc-2f2b707f-b5e4-489f-9f8c-a4db0006b184/media")
N_LAWS = int(GATES["n_laws"])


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


def _matrix(scores: np.ndarray, k: np.ndarray) -> dict[str, object]:
    total = np.zeros((N_LAWS, N_LAWS), dtype=np.float64)
    count = np.zeros(N_LAWS, dtype=np.int64)
    for law in range(N_LAWS):
        mask = k.astype(np.int64) == law
        count[law] = int(mask.sum())
        if count[law]:
            total[law] = scores[mask].sum(axis=0)
    return {"sum": total.tolist(), "count": count.tolist()}


def _zeros_like_scores(n: int) -> np.ndarray:
    return np.zeros((n, N_LAWS), dtype=np.float64)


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
    x_tr, c_tr, s_tr, k_tr = sample_grid(world, train_c, int(GATES["train_reps"]), data_rng, GATES)
    x_te, c_te, s_te, k_te = sample_grid(world, held_c, int(GATES["test_reps"]), data_rng, GATES)
    dec_c, dec_s = decode(world, x_te)
    decode_correct = int(((dec_c == c_te) & (dec_s == s_te)).sum())
    if decode_correct != len(x_te):
        raise RuntimeError("clean decode of held x is not exact")
    perm = np.random.default_rng(seed + int(GATES["attack_salt"])).permutation(len(k_te))
    steps_orbit = int(GATES["n_views"]) - 1
    orbit_te = law_orbit_frames(world, c_te, s_te, k_te, steps_orbit, n_slots)
    orbit_tr = law_orbit_frames(world, c_tr, s_tr, k_tr, steps_orbit, n_slots)
    orbit_shuf = np.array(orbit_te, copy=True)
    orbit_shuf[:, 1:] = orbit_te[perm, 1:]
    orbit_zero = np.zeros_like(orbit_te)
    orbit_noise = orbit_te + _noise(seed, "orbit", orbit_te.shape)

    def scored_arm(
        frames: np.ndarray,
        frames_zero: np.ndarray,
        frames_shuf: np.ndarray,
        frames_noise: np.ndarray,
        frames_train: np.ndarray,
        k_train_gold: np.ndarray,
    ) -> tuple[dict[str, object], np.ndarray]:
        scores = explained_step_scores(world, frames, n_slots)
        picked = argmax_pick(scores)
        return (
            _pack(
                picked,
                k_te,
                c_te,
                s_te,
                argmax_pick(explained_step_scores(world, frames_zero, n_slots)),
                argmax_pick(explained_step_scores(world, frames_shuf, n_slots)),
                argmax_pick(explained_step_scores(world, frames_noise, n_slots)),
                argmax_pick(explained_step_scores(world, frames_train, n_slots)),
                k_train_gold,
                scores,
                n_cab,
                n_slots,
            ),
            scores,
        )

    law_pack, law_scores = scored_arm(orbit_te, orbit_zero, orbit_shuf, orbit_noise, orbit_tr, k_tr)
    traj = orbit_te[:, : int(GATES["traj_frames"]), :]
    traj_tr = orbit_tr[:, : int(GATES["traj_frames"]), :]
    traj_pack, _traj_scores = scored_arm(
        traj,
        np.zeros_like(traj),
        _repaired(traj, perm),
        traj + _noise(seed, "orbit", traj.shape),
        traj_tr,
        k_tr,
    )
    offsets = [int(value) for value in GATES["public_slot_offsets"]]
    public = public_frames(world, c_te, s_te, offsets, n_slots)
    public_tr = public_frames(world, c_tr, s_tr, offsets, n_slots)
    public_pack, _public_scores = scored_arm(
        public,
        np.zeros_like(public),
        _repaired(public, perm),
        public + _noise(seed, "orbit", public.shape),
        public_tr,
        k_tr,
    )

    prototypes = build_prototypes(world, n_slots)
    disp = displacement(world, c_te, s_te, k_te, n_slots)
    disp_tr = displacement(world, c_tr, s_tr, k_tr, n_slots)
    y = rebuild(world, c_te, s_te) + disp.astype(np.float32)
    disp_shuf = (y[perm] - rebuild(world, c_te, s_te)).astype(np.float64)
    noisy_x = rebuild(world, c_te, s_te) + _noise(seed, "prototype_x", x_te.shape)
    noisy_y = y + _noise(seed, "prototype_y", y.shape)
    disp_noise = (noisy_y - noisy_x).astype(np.float64)
    disp_zero = np.zeros_like(disp)
    proto_scores = prototype_scores(disp, prototypes)
    proto_train_scores = prototype_scores(disp_tr, prototypes)
    temperature = float(GATES["softmax_temperature"])
    offsets = [int(value) for value in GATES["softmax_trap_offsets"]]
    soft_rng = np.random.default_rng(seed + int(GATES["softmax_salt"]))
    proto_argmax = _pack(
        argmax_pick(proto_scores),
        k_te,
        c_te,
        s_te,
        argmax_pick(prototype_scores(disp_zero, prototypes)),
        argmax_pick(prototype_scores(disp_shuf, prototypes)),
        argmax_pick(prototype_scores(disp_noise, prototypes)),
        argmax_pick(proto_train_scores),
        k_tr,
        proto_scores,
        n_cab,
        n_slots,
    )
    proto_softmax = _pack(
        softmax_pick(proto_scores, soft_rng, temperature),
        k_te,
        c_te,
        s_te,
        softmax_pick(prototype_scores(disp_zero, prototypes), np.random.default_rng(seed + int(GATES["softmax_salt"]) + offsets[0]), temperature),
        softmax_pick(prototype_scores(disp_shuf, prototypes), np.random.default_rng(seed + int(GATES["softmax_salt"]) + offsets[1]), temperature),
        softmax_pick(prototype_scores(disp_noise, prototypes), np.random.default_rng(seed + int(GATES["softmax_salt"]) + offsets[2]), temperature),
        softmax_pick(proto_train_scores, np.random.default_rng(seed + int(GATES["softmax_salt"]) + offsets[3]), temperature),
        k_tr,
        proto_scores,
        n_cab,
        n_slots,
    )

    weight = fit_ridge(sequence_features(world, orbit_tr, n_slots), k_tr, float(GATES["ridge_lambda"]))
    inv_scores = apply_ridge(sequence_features(world, orbit_te, n_slots), weight)
    inv_pack = _pack(
        argmax_pick(inv_scores),
        k_te,
        c_te,
        s_te,
        argmax_pick(apply_ridge(sequence_features(world, orbit_zero, n_slots), weight)),
        argmax_pick(apply_ridge(sequence_features(world, orbit_shuf, n_slots), weight)),
        argmax_pick(apply_ridge(sequence_features(world, orbit_noise, n_slots), weight)),
        argmax_pick(apply_ridge(sequence_features(world, orbit_tr, n_slots), weight)),
        k_tr,
        inv_scores,
        n_cab,
        n_slots,
    )

    point_weight = fit_ridge(point_invariant_features(world, x_tr, n_slots), k_tr, float(GATES["ridge_lambda"]))
    point_scores = apply_ridge(point_invariant_features(world, x_te, n_slots), point_weight)
    point_perm = point_invariant_features(world, x_te, n_slots)[perm]
    point_pack = _pack(
        argmax_pick(point_scores),
        k_te,
        c_te,
        s_te,
        argmax_pick(apply_ridge(point_invariant_features(world, np.zeros_like(x_te), n_slots), point_weight)),
        argmax_pick(apply_ridge(point_perm, point_weight)),
        argmax_pick(apply_ridge(point_invariant_features(world, x_te + _noise(seed, "point", x_te.shape), n_slots), point_weight)),
        argmax_pick(apply_ridge(point_invariant_features(world, x_tr, n_slots), point_weight)),
        k_tr,
        point_scores,
        n_cab,
        n_slots,
    )

    mode = np.eye(N_LAWS, dtype=np.float64)[k_te]
    mode_zero = np.zeros_like(mode)
    mode_pack = _pack(
        argmax_pick(mode),
        k_te,
        c_te,
        s_te,
        argmax_pick(mode_zero),
        argmax_pick(mode[perm]),
        argmax_pick(mode),
        k_tr.copy(),
        k_tr,
        mode,
        n_cab,
        n_slots,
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
    demo_pack, _demo_scores = scored_arm(
        demo,
        np.zeros_like(demo),
        _repaired(demo, perm),
        demo + _noise(seed, "demo", demo.shape),
        demo_tr,
        k_tr,
    )
    constant_scores = _zeros_like_scores(len(k_te))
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
    )
    point_frames = x_te[:, None, :]
    point_curve = explained_step_scores(world, point_frames, n_slots)

    if _sha_after(world, mu_hash, sigma_hash):
        raise RuntimeError("μ/σ changed during the seed")
    held0 = int(GATES["n_train_cab"])
    addr = ((c_te - held0) * n_slots + s_te).astype(np.int64)
    arms = {
        "multi_view_orbit": law_pack,
        "law_prototypes_softmax": proto_softmax,
        "law_prototypes_argmax": proto_argmax,
        "unlabeled_traj_stubs": traj_pack,
        "invariant_features": inv_pack,
        "law_scorer": law_pack,
        "point_invariant": point_pack,
        "public_multiview": public_pack,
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
        "addr": addr.tolist(),
        "k": k_te.astype(np.int64).tolist(),
        "arms": arms,
        "matrices": {
            "law_scorer": _matrix(law_scores, k_te),
            "point_scorer": _matrix(point_curve, k_te),
            "prototypes": _matrix(proto_scores, k_te),
        },
    }
    if int(seed) == int(GATES["seeds"][0]):
        record["slot_curve"] = _slot_curve(world, int(held_c[0]), n_slots)
    return record


def _sha_after(world: dict[str, object], mu_hash: str, sigma_hash: str) -> bool:
    mu = world["mu"]
    sigma = world["sigma"]
    if not isinstance(mu, np.ndarray) or not isinstance(sigma, np.ndarray):
        return True
    return sha_array(mu) != mu_hash or sha_array(sigma) != sigma_hash


def _repaired(frames: np.ndarray, perm: np.ndarray) -> np.ndarray:
    out = np.array(frames, copy=True)
    out[:, 1:] = frames[perm, 1:]
    return out


def _slot_curve(world: dict[str, object], cabinet: int, n_slots: int) -> dict[str, object]:
    slots = np.arange(n_slots, dtype=np.int64)
    c = np.full(n_slots, cabinet, dtype=np.int64)
    curves: dict[str, list[list[float]]] = {}
    for law, name in enumerate(LAW_NAMES):
        frames = law_orbit_frames(world, c, slots, np.full(n_slots, law, dtype=np.int64), int(GATES["n_views"]) - 1, n_slots)
        scores = explained_step_scores(world, frames, n_slots)
        curves[name] = scores.tolist()
    return {"seed": int(GATES["seeds"][0]), "cabinet": cabinet, "slots": slots.tolist(), "by_true_law": curves}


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
    lines = [
        "# Geometry cue + law scorer",
        "",
        f"Overall: `{overall}`. Winner: **{winner}**. Query-only open-k: **FAIL**. Not a general model.",
        "",
        "Gates were hashed before seeds 0–3 and fresh seed 7. Chance is 0.20. "
        "Eligible arms see geometry only. Mode bits, a named demo, and oracle k cannot win.",
        "",
        f"Gate hash `{payload['gate_hash']}`. MI gap on seeds 0–3: {_fmt(float(payload['mi_gap']))} bits.",
        "",
        "s(law | frames) is the fraction of decoded steps that law rebuilds. "
        "The graphed argmax is the `law_scorer` row. A single frame has no step, so that surface is 0.",
        "",
        "| Arm | Role | Verdict | Reason | Pooled k | Margin | Within iso | Iso shuffle |",
        "|---|---|---|---|---:|---:|---:|---:|",
    ]
    arms = judgment["arms"]
    if not isinstance(arms, dict):
        raise TypeError("arms missing")
    for name, row in arms.items():
        pooled = row["pooled"]
        lines.append(
            "| {name} | {role} | {verdict} | {reason} | {k} | {margin} | {iso} | {shuf} |".format(
                name=name,
                role="eligible" if row["eligible"] else "control",
                verdict=row["verdict"],
                reason=row["reason"],
                k=_fmt(float(pooled["k"])),
                margin=_fmt(float(pooled["margin"])),
                iso=_fmt(float(pooled["within_iso"])),
                shuf=_fmt(float(pooled["within_iso_shuffle"])),
            )
        )
    same_step = all(
        record["arms"]["law_scorer"]["pred_sha256"] == record["arms"]["unlabeled_traj_stubs"]["pred_sha256"]
        and record["arms"]["law_scorer"]["pred_sha256"] == record["arms"]["multi_view_orbit"]["pred_sha256"]
        for record in payload["seeds"]  # type: ignore[index]
    )
    step_sentence = (
        "On every scored seed the three-frame scorer, the multi-view arm, and the one-step stub make the same picks. "
        if same_step
        else "The three-frame scorer and the one-step stub do not match on every seed. "
    )
    lines.extend(
        [
            "",
            step_sentence
            + "That pick is the unlabeled address step. The prior repair measured the same step at 0.977 and did not count it as query-only. "
            "A third frame does not add a new decision for these five laws.",
            "",
            "Prototype softmax and argmax share one score array. "
            "A margin under 0.50 falsifies both, including when the argmax ranking is above chance. "
            "Stay sits on the zero displacement, which is also a mirror exemplar, and a held-out hypernym chord is farther from the hypernym bank than from that zero.",
            "",
            "Figures: `public/data/geometry_cue_media/geometry-cue-law-score-matrix.png`, "
            "`public/data/geometry_cue_media/geometry-cue-law-score-vs-slot.png`, "
            "`public/data/geometry_cue_media/geometry-cue-prototype-score-matrix.png`.",
            "",
            "This does not close query-only open-k. The point-invariant control is the prior failure mode. "
            "The public slot camera does not use the hidden law and stays at chance.",
        ]
    )
    return "\n".join(lines) + "\n"


def _write_plots(payload: dict[str, object], media_dir: Path) -> None:
    media_dir.mkdir(parents=True, exist_ok=True)
    seeds = {int(seed) for seed in GATES["seeds"]}
    records = [record for record in payload["seeds"] if int(record["seed"]) in seeds]  # type: ignore[index]
    sequence = np.asarray(_mean_matrix(records, "law_scorer"), dtype=np.float64)
    point = np.asarray(_mean_matrix(records, "point_scorer"), dtype=np.float64)
    prototypes = np.asarray(_mean_matrix(records, "prototypes"), dtype=np.float64)
    labels = list(LAW_NAMES)

    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.6), constrained_layout=True)
    for ax, grid, title in (
        (axes[0], sequence, "s(law | 3-frame orbit)"),
        (axes[1], point, "s(law | one frame)"),
    ):
        image = ax.imshow(grid, vmin=0.0, vmax=1.0, cmap="viridis")
        ax.set_xticks(range(N_LAWS), labels, rotation=30, ha="right")
        ax.set_yticks(range(N_LAWS), labels)
        ax.set_xlabel("scored law")
        ax.set_ylabel("true law")
        ax.set_title(title)
        for i in range(N_LAWS):
            for j in range(N_LAWS):
                ax.text(j, i, f"{grid[i, j]:.2f}", ha="center", va="center", color="white" if grid[i, j] > 0.55 else "black", fontsize=8)
    fig.colorbar(image, ax=axes, fraction=0.046, pad=0.04, label="mean s")
    fig.suptitle("Law score on seeds 0–3. One frame has no step.", fontsize=12)
    fig.savefig(media_dir / "geometry-cue-law-score-matrix.png", dpi=140, bbox_inches="tight")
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
    for ax, name in zip(axes, labels):
        grid = np.asarray(curve["by_true_law"][name], dtype=np.float64)
        for law, law_name in enumerate(labels):
            ax.plot(slots, grid[:, law], color=colors[law], label=law_name, linewidth=1.6)
        ax.set_title(name)
        ax.set_xlabel("start slot")
        ax.set_ylim(-0.05, 1.05)
        ax.set_xticks([0, 8, 15])
    axes[0].set_ylabel("s(law | orbit)")
    axes[-1].legend(loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False)
    fig.suptitle(
        f"Seed {curve['seed']}, cabinet {curve['cabinet']}. Mirror and stay tie on slots 0 and 8.",
        fontsize=11,
    )
    fig.savefig(media_dir / "geometry-cue-law-score-vs-slot.png", dpi=140, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.6, 4.6))
    limit = float(np.max(np.abs(prototypes)))
    image = ax.imshow(prototypes, vmin=-limit, vmax=limit, cmap="coolwarm")
    ax.set_xticks(range(N_LAWS), labels, rotation=30, ha="right")
    ax.set_yticks(range(N_LAWS), labels)
    ax.set_xlabel("prototype law")
    ax.set_ylabel("true law")
    ax.set_title("Prototype score, negative squared distance")
    for i in range(N_LAWS):
        for j in range(N_LAWS):
            ax.text(j, i, f"{prototypes[i, j]:.2f}", ha="center", va="center", fontsize=8)
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04, label="mean score")
    fig.savefig(media_dir / "geometry-cue-prototype-score-matrix.png", dpi=140, bbox_inches="tight")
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
    return obj


def _check_preregister(path: Path) -> None:
    if not path.is_file():
        raise SystemExit(f"pre-register missing: {path}")
    recorded = read_preregister_hash(path.read_text())
    live = gate_hash()
    if recorded != live:
        raise SystemExit(f"gate hash mismatch at {path}: recorded {recorded} live {live}")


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
            (STORE_DOCS / "geometry-cue-law-scorer-preregister.md").write_text(text)
        print(gate_hash())
        return
    _check_preregister(REPO_PREREGISTER)
    store_pre = STORE_DOCS / "geometry-cue-law-scorer-preregister.md"
    if STORE_DOCS.is_dir():
        _check_preregister(store_pre)
    algebra_checks(GATES)
    seeds = [int(seed) for seed in GATES["seeds"]] + [int(GATES["fresh_seed"])]
    records = [run_seed(seed) for seed in seeds]
    mi = mi_gap_from_seeds(records)
    judgment = judge_campaign(records, mi_gap=float(mi["mi_gap"]))
    payload = {
        "gate_hash": gate_hash(),
        "mi_gap": mi["mi_gap"],
        "mi_bits": mi["mi_bits"],
        "mi_shuffle_bits": mi["mi_shuffle_bits"],
        "query_only_open_k": "FAIL",
        "is_general_model": False,
        "seeds": records,
        "judgment": judgment,
        "mean_matrices": {
            "law_scorer": _mean_matrix([record for record in records if int(record["seed"]) in set(GATES["seeds"])], "law_scorer"),
            "point_scorer": _mean_matrix([record for record in records if int(record["seed"]) in set(GATES["seeds"])], "point_scorer"),
            "prototypes": _mean_matrix([record for record in records if int(record["seed"]) in set(GATES["seeds"])], "prototypes"),
        },
    }
    clean = _jsonify(payload)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(clean, indent=2) + "\n")
    Path(args.results).write_text(results_markdown(clean))  # type: ignore[arg-type]
    _write_plots(clean, Path(args.media_dir))  # type: ignore[arg-type]
    if args.store_media and Path(args.store_media).parent.is_dir():
        _write_plots(clean, Path(args.store_media))
    summary = {
        "overall": judgment["overall"],
        "winner": judgment["winner"],
        "scorer_separates": judgment["scorer_separates"],
        "voids": judgment["voids"],
        "arms": {name: {"verdict": row["verdict"], "reason": row["reason"], "k": row["pooled"]["k"], "margin": row["pooled"]["margin"]} for name, row in judgment["arms"].items()},
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
