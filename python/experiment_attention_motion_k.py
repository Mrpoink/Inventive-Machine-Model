#!/usr/bin/env python3
"""Attention over unlabeled motion steps, against rebuild-fit s.

The pre-register hash is checked before any seed is scored. Eligible arms
see unlabeled frames only. Mode bits, a law-name label, and oracle k are
controls and cannot win. Matching the scorer's picks is not a new win.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from imm.attention_gates import (
    ARM_SPEC,
    GATES,
    LAW_NAMES,
    gate_hash,
    judge_campaign,
    mi_gap_from_seeds,
    preregister_markdown,
    read_preregister_hash,
)
from imm.attention_motion import (
    algebra_checks,
    argmax_pick,
    attended_step_scores,
    collision_count,
    explained_step_scores,
    law_orbit_frames,
    score_margin_sum,
    softmax_pick,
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
REPO_PREREGISTER = ROOT / "docs" / "attention_motion_k_preregister.md"
DEFAULT_OUT = ROOT / "public" / "data" / "experiment_attention_motion_k.json"
DEFAULT_RESULTS = ROOT / "RESULTS_ATTENTION_MOTION_K.md"
DEFAULT_MEDIA = ROOT / "public" / "data" / "attention_motion_media"
STORE_DOCS = Path("/cursor/stores/bc-2f2b707f-b5e4-489f-9f8c-a4db0006b184/docs")
STORE_MEDIA = Path("/cursor/stores/bc-2f2b707f-b5e4-489f-9f8c-a4db0006b184/media")
STORE_FRONTMATTER = """---
cursor:
  subagentId: "bc-4a06ad23-780a-5945-bb88-9d0bbad1dccf"
---

"""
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


def _soft_rng(seed: int, arm: str, trap: int) -> np.random.Generator:
    salts = GATES["softmax_arm_salt"]
    return np.random.default_rng(int(seed) + int(GATES["softmax_salt"]) + int(salts[arm]) + int(trap))


def _pick_pair(
    world: dict[str, object],
    frames: np.ndarray,
    n_slots: int,
    seed: int,
    arm: str,
    trap: int,
    pick: str,
) -> tuple[np.ndarray, np.ndarray]:
    scores = attended_step_scores(world, frames, n_slots)
    if pick == "argmax":
        return argmax_pick(scores), scores
    if pick == "softmax":
        temperature = float(GATES["softmax_temperature"])
        return softmax_pick(scores, _soft_rng(seed, arm, trap), temperature), scores
    raise ValueError(f"unhandled pick {pick}")


def _score_attention(
    world: dict[str, object],
    seed: int,
    arm: str,
    pick: str,
    frames: np.ndarray,
    frames_zero: np.ndarray,
    frames_shuf: np.ndarray,
    frames_noise: np.ndarray,
    frames_train: np.ndarray,
    k_te: np.ndarray,
    c_te: np.ndarray,
    s_te: np.ndarray,
    k_tr: np.ndarray,
    n_cab: int,
    n_slots: int,
) -> tuple[dict[str, object], np.ndarray]:
    offsets = [int(value) for value in GATES["softmax_trap_offsets"]]
    chosen, scores = _pick_pair(world, frames, n_slots, seed, arm, 0, pick)
    zero_hat, _ = _pick_pair(world, frames_zero, n_slots, seed, arm, offsets[0], pick)
    shuf_hat, _ = _pick_pair(world, frames_shuf, n_slots, seed, arm, offsets[1], pick)
    noise_hat, _ = _pick_pair(world, frames_noise, n_slots, seed, arm, offsets[2], pick)
    train_hat, _ = _pick_pair(world, frames_train, n_slots, seed, arm, offsets[3], pick)
    return (
        _pack(chosen, k_te, c_te, s_te, zero_hat, shuf_hat, noise_hat, train_hat, k_tr, scores, n_cab, n_slots),
        scores,
    )


def _matrix(scores: np.ndarray, k: np.ndarray) -> dict[str, object]:
    total = np.zeros((N_LAWS, N_LAWS), dtype=np.float64)
    count = np.zeros(N_LAWS, dtype=np.int64)
    for law in range(N_LAWS):
        mask = k.astype(np.int64) == law
        count[law] = int(mask.sum())
        if count[law]:
            total[law] = scores[mask].sum(axis=0)
    return {"sum": total.tolist(), "count": count.tolist()}


def _repaired(frames: np.ndarray, perm: np.ndarray) -> np.ndarray:
    out = np.array(frames, copy=True)
    out[:, 1:] = frames[perm, 1:]
    return out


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

    def attend(
        arm: str,
        pick: str,
        frames: np.ndarray,
        frames_train: np.ndarray,
        stream: str,
    ) -> tuple[dict[str, object], np.ndarray]:
        return _score_attention(
            world,
            seed,
            arm,
            pick,
            frames,
            np.zeros_like(frames),
            _repaired(frames, perm) if frames.shape[1] > 1 else frames,
            frames + _noise(seed, stream, frames.shape),
            frames_train,
            k_te,
            c_te,
            s_te,
            k_tr,
            n_cab,
            n_slots,
        )

    step_argmax, step_scores = attend("attention_step_argmax", "argmax", step_te, step_tr, "step")
    step_softmax, step_scores_soft = attend("attention_step_softmax", "softmax", step_te, step_tr, "step")
    orbit_argmax, orbit_scores = attend("attention_orbit_argmax", "argmax", orbit_te, orbit_tr, "orbit")
    orbit_softmax, orbit_scores_soft = attend("attention_orbit_softmax", "softmax", orbit_te, orbit_tr, "orbit")
    point_argmax, point_scores = attend("attention_point_argmax", "argmax", point_te, point_tr, "point")
    point_softmax, point_scores_soft = attend("attention_point_softmax", "softmax", point_te, point_tr, "point")
    if step_scores_soft.tobytes() != step_scores.tobytes():
        raise RuntimeError("step softmax and argmax were scored on different arrays")
    if orbit_scores_soft.tobytes() != orbit_scores.tobytes():
        raise RuntimeError("orbit softmax and argmax were scored on different arrays")
    if point_scores_soft.tobytes() != point_scores.tobytes():
        raise RuntimeError("point softmax and argmax were scored on different arrays")

    law_scores = explained_step_scores(world, orbit_te, n_slots)
    law_pack = _pack(
        argmax_pick(law_scores),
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
    )
    if sha_array(mu) != mu_hash or sha_array(sigma) != sigma_hash:
        raise RuntimeError("μ/σ changed during the seed")
    held0 = int(GATES["n_train_cab"])
    addr = ((c_te - held0) * n_slots + s_te).astype(np.int64)
    arms = {
        "attention_step_argmax": step_argmax,
        "attention_step_softmax": step_softmax,
        "attention_orbit_argmax": orbit_argmax,
        "attention_orbit_softmax": orbit_softmax,
        "attention_point_argmax": point_argmax,
        "attention_point_softmax": point_softmax,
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
        "addr": addr.tolist(),
        "k": k_te.astype(np.int64).tolist(),
        "arms": arms,
        "matrices": {
            "attention_step": _matrix(step_scores, k_te),
            "attention_orbit": _matrix(orbit_scores, k_te),
            "attention_point": _matrix(point_scores, k_te),
            "law_scorer": _matrix(law_scores, k_te),
        },
    }
    if int(seed) == int(GATES["seeds"][0]):
        record["slot_curve"] = _slot_curve(world, int(held_c[0]), n_slots)
    return record


def _slot_curve(world: dict[str, object], cabinet: int, n_slots: int) -> dict[str, object]:
    slots = np.arange(n_slots, dtype=np.int64)
    c = np.full(n_slots, cabinet, dtype=np.int64)
    attended: dict[str, list[list[float]]] = {}
    explained: dict[str, list[list[float]]] = {}
    for law, name in enumerate(LAW_NAMES):
        frames = law_orbit_frames(world, c, slots, np.full(n_slots, law, dtype=np.int64), 1, n_slots)
        attended[name] = attended_step_scores(world, frames, n_slots).tolist()
        explained[name] = explained_step_scores(world, frames, n_slots).tolist()
    return {
        "seed": int(GATES["seeds"][0]),
        "cabinet": cabinet,
        "slots": slots.tolist(),
        "attention_by_true_law": attended,
        "scorer_by_true_law": explained,
    }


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
        claim = "An attention arm beat rebuild-fit s with different picks."
    else:
        claim = "No attention arm is a new win over rebuild-fit s."
    lines = [
        "# Attention over motion",
        "",
        f"Overall: `{overall}`. Winner: **{winner}**. New win over s: **{str(new_win).lower()}**. "
        "Query-only open-k: **FAIL**. Not a general model.",
        "",
        claim,
        "",
        "Gates were hashed before seeds 0–3 and fresh seed 7. Chance is 0.20. "
        "Eligible arms see unlabeled frames only. Mode bits and oracle k cannot win. "
        "The same picks as the rebuild scorer are not a new mechanism.",
        "",
        f"Gate hash `{payload['gate_hash']}`. MI gap on seeds 0–3: {_fmt(float(payload['mi_gap']))} bits.",
        "",
        "Attention logits are the mean negative squared distance from the observed "
        "frame difference to each law's rebuilt step. Temperature is 1. A single frame scores 0.",
        "",
        "| Arm | Role | Verdict | Reason | Pooled k | Margin | Within iso | Same picks as s |",
        "|---|---|---|---|---:|---:|---:|---|",
    ]
    arms = judgment["arms"]
    if not isinstance(arms, dict):
        raise TypeError("arms missing")
    for name, row in arms.items():
        pooled = row["pooled"]
        lines.append(
            "| {name} | {role} | {verdict} | {reason} | {k} | {margin} | {iso} | {same} |".format(
                name=name,
                role=row["role"],
                verdict=row["verdict"],
                reason=row["reason"],
                k=_fmt(float(pooled["k"])),
                margin=_fmt(float(pooled["margin"])),
                iso=_fmt(float(pooled["within_iso"])),
                same="yes" if row["same_picks_as_scorer"] else "no",
            )
        )
    lines.extend(
        [
            "",
            "Figures: `public/data/attention_motion_media/attention-motion-score-matrix.png`, "
            "`public/data/attention_motion_media/attention-motion-one-frame.png`, "
            "`public/data/attention_motion_media/attention-motion-score-vs-slot.png`.",
            "",
            "This does not close query-only open-k. Mode bits stay banned.",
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
    step = np.asarray(_mean_matrix(records, "attention_step"), dtype=np.float64)
    orbit = np.asarray(_mean_matrix(records, "attention_orbit"), dtype=np.float64)
    point = np.asarray(_mean_matrix(records, "attention_point"), dtype=np.float64)
    scorer = np.asarray(_mean_matrix(records, "law_scorer"), dtype=np.float64)
    labels = list(LAW_NAMES)

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.4), constrained_layout=True)
    limit = float(max(abs(step.min()), abs(orbit.min()), 1e-6))
    _heat(axes[0], step, "attention, one step", -limit, 0.0, "magma")
    _heat(axes[1], orbit, "attention, three-frame orbit", -limit, 0.0, "magma")
    image = _heat(axes[2], scorer, "rebuild-fit s", 0.0, 1.0, "viridis")
    fig.colorbar(image, ax=axes[2], fraction=0.046, pad=0.04)
    fig.suptitle("Mean score on seeds 0–3. Attention is negative squared distance. s is a fraction.", fontsize=11)
    fig.savefig(media_dir / "attention-motion-score-matrix.png", dpi=140, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.2, 4.4), constrained_layout=True)
    image = _heat(ax, point, "attention, one frame", 0.0, 1.0, "viridis")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04, label="mean score")
    fig.savefig(media_dir / "attention-motion-one-frame.png", dpi=140, bbox_inches="tight")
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
        grid = np.asarray(curve["attention_by_true_law"][name], dtype=np.float64)
        for law, law_name in enumerate(labels):
            ax.plot(slots, grid[:, law], color=colors[law], label=law_name, linewidth=1.6)
        ax.set_title(name)
        ax.set_xlabel("start slot")
        ax.set_xticks([0, 8, 15])
    axes[0].set_ylabel("attention logit")
    axes[-1].legend(loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False)
    fig.suptitle(
        f"Seed {curve['seed']}, cabinet {curve['cabinet']}. One unlabeled step. Mirror and stay tie on slots 0 and 8.",
        fontsize=11,
    )
    fig.savefig(media_dir / "attention-motion-score-vs-slot.png", dpi=140, bbox_inches="tight")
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
            (STORE_DOCS / "attention-motion-k-preregister.md").write_text(STORE_FRONTMATTER + text)
        print(gate_hash())
        return
    _check_preregister(REPO_PREREGISTER)
    store_pre = STORE_DOCS / "attention-motion-k-preregister.md"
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
        "seeds": records,
        "judgment": judgment,
        "mean_matrices": {
            "attention_step": _mean_matrix(scored_records, "attention_step"),
            "attention_orbit": _mean_matrix(scored_records, "attention_orbit"),
            "attention_point": _mean_matrix(scored_records, "attention_point"),
            "law_scorer": _mean_matrix(scored_records, "law_scorer"),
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
        "claims_new_win": judgment["claims_new_win"],
        "scorer_separates": judgment["scorer_separates"],
        "voids": judgment["voids"],
        "arms": {
            name: {
                "verdict": row["verdict"],
                "reason": row["reason"],
                "k": row["pooled"]["k"],
                "margin": row["pooled"]["margin"],
                "same_picks_as_scorer": row["same_picks_as_scorer"],
            }
            for name, row in judgment["arms"].items()
        },
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
