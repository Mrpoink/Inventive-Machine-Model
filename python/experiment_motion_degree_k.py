#!/usr/bin/env python3
"""Continuous motion degree versus discrete rebuild, for open-k.

The pre-register hash is checked before any seed is scored. Eligible arms
see an unlabeled step's degree only. Mode bits are not an arm. Oracle k
cannot win. Continuous MAE is recorded and is not a pass.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from imm.motion_degree import (
    algebra_checks,
    argmax_pick,
    canonical_degrees,
    collision_count,
    degree_mae,
    degrees_from_frames,
    explained_step_scores,
    law_orbit_frames,
    neg_sq_scores,
    score_margin_sum,
    softmax_pick,
)
from imm.motion_gates import (
    ARM_SPEC,
    GATES,
    LAW_NAMES,
    gate_hash,
    judge_campaign,
    mi_gap_from_seeds,
    preregister_markdown,
    read_preregister_hash,
)
from imm.motion_world import (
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
REPO_PREREGISTER = ROOT / "docs" / "motion_degree_k_preregister.md"
DEFAULT_OUT = ROOT / "public" / "data" / "experiment_motion_degree_k.json"
DEFAULT_RESULTS = ROOT / "RESULTS_MOTION_DEGREE_K.md"
DEFAULT_MEDIA = ROOT / "public" / "data" / "motion_degree_media"
STORE = Path("/cursor/stores/bc-2f2b707f-b5e4-489f-9f8c-a4db0006b184")
STORE_DOCS = STORE / "docs"
STORE_MEDIA = STORE / "media"
STORE_FRONT = """---
cursor:
  subagentId: "bc-608ff4a1-0344-540f-819b-ac2a27f8c83e"
---

"""
N_LAWS = int(GATES["n_laws"])
N_SLOTS = int(GATES["n_slots"])


def _noise(seed: int, shape: tuple[int, ...]) -> np.ndarray:
    offset = int(GATES["noise_streams"]["orbit"])
    rng = np.random.default_rng(int(seed) + int(GATES["noise_rng_salt"]) + offset)
    return rng.normal(0.0, float(GATES["noise_trap_std"]), size=shape).astype(np.float32)


def _micro(total: float) -> int:
    return int(round(total * 1_000_000))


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
    mae_err: np.ndarray,
    mae_null: np.ndarray,
    n_cab: int,
) -> dict[str, object]:
    k_hat = k_hat.astype(np.int64)
    k = k.astype(np.int64)
    iso = iso_mask(k, list(GATES["iso_laws"]))
    gold_class = residual_class(k, GATES)
    record: dict[str, object] = {
        "k_correct": int((k_hat == k).sum()),
        "t1_correct": int(path_hits(c, s, k_hat, k, 1, n_cab, N_SLOTS).sum()),
        "t4_correct": int(path_hits(c, s, k_hat, k, 4, n_cab, N_SLOTS).sum()),
        "wrong_t1_correct": int(path_hits(c, s, k_hat, (k + 1) % N_LAWS, 1, n_cab, N_SLOTS).sum()),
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
        "margin_sum_micro": _micro(score_margin_sum(scores)),
        "degree_mae_sum_micro": _micro(float(mae_err.sum())),
        "degree_null_mae_sum_micro": _micro(float(mae_null.sum())),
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


def _score_matrix(scores: np.ndarray, k: np.ndarray) -> dict[str, object]:
    total = np.zeros((N_LAWS, N_LAWS), dtype=np.float64)
    count = np.zeros(N_LAWS, dtype=np.int64)
    kk = k.astype(np.int64)
    for law in range(N_LAWS):
        mask = kk == law
        count[law] = int(mask.sum())
        if count[law]:
            total[law] = scores[mask].sum(axis=0)
    return {"sum": total.tolist(), "count": count.tolist()}


def _bundle(
    world: dict[str, object],
    frames: np.ndarray,
    scalar_canon: np.ndarray,
    signed_canon: np.ndarray,
) -> dict[str, np.ndarray]:
    scalar, signed = degrees_from_frames(world, frames, N_SLOTS)
    return {
        "scalar": scalar,
        "signed": signed,
        "scalar_scores": neg_sq_scores(scalar, scalar_canon),
        "signed_scores": neg_sq_scores(signed, signed_canon),
    }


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
    steps = int(GATES["n_views"]) - 1
    orbit = law_orbit_frames(world, c_te, s_te, k_te, steps, N_SLOTS)
    orbit_tr = law_orbit_frames(world, c_tr, s_tr, k_tr, steps, N_SLOTS)
    orbit_shuf = np.array(orbit, copy=True)
    orbit_shuf[:, 1:] = orbit[perm, 1:]
    orbit_zero = np.zeros_like(orbit)
    orbit_noise = orbit + _noise(seed, orbit.shape)
    scalar_canon, signed_canon = canonical_degrees(world, N_SLOTS)
    clean = _bundle(world, orbit, scalar_canon, signed_canon)
    zero = _bundle(world, orbit_zero, scalar_canon, signed_canon)
    shuf = _bundle(world, orbit_shuf, scalar_canon, signed_canon)
    noisy = _bundle(world, orbit_noise, scalar_canon, signed_canon)
    train = _bundle(world, orbit_tr, scalar_canon, signed_canon)
    scalar_err, scalar_null = degree_mae(clean["scalar"], scalar_canon, k_te)
    signed_err, signed_null = degree_mae(clean["signed"], signed_canon, k_te)
    zero_err, zero_null = degree_mae(np.zeros(len(k_te)), scalar_canon, k_te)

    def family_pack(family: str, pick: str, rng: np.random.Generator | None) -> dict[str, object]:
        score_key = f"{family}_scores"
        err, null = (scalar_err, scalar_null) if family == "scalar" else (signed_err, signed_null)
        scores = clean[score_key]
        if pick == "argmax":
            chosen = argmax_pick(scores)
            zero_hat = argmax_pick(zero[score_key])
            shuf_hat = argmax_pick(shuf[score_key])
            noise_hat = argmax_pick(noisy[score_key])
            train_hat = argmax_pick(train[score_key])
        elif pick == "softmax":
            if rng is None:
                raise RuntimeError("softmax pick needs a generator")
            temperature = float(GATES["softmax_temperature"])
            chosen = softmax_pick(scores, rng, temperature)
            zero_hat = softmax_pick(zero[score_key], rng, temperature)
            shuf_hat = softmax_pick(shuf[score_key], rng, temperature)
            noise_hat = softmax_pick(noisy[score_key], rng, temperature)
            train_hat = softmax_pick(train[score_key], rng, temperature)
        else:
            raise ValueError(f"unhandled pick {pick}")
        return _pack(
            chosen, k_te, c_te, s_te, zero_hat, shuf_hat, noise_hat, train_hat, k_tr, scores, err, null, n_cab
        )

    soft_rng = {
        family: np.random.default_rng(seed + int(GATES["softmax_salt"]) + int(GATES["softmax_streams"][family]))
        for family in ("scalar", "signed")
    }
    arms: dict[str, object] = {}
    for name, spec in ARM_SPEC.items():
        family = str(spec["family"])
        pick = str(spec["pick"])
        if family in {"scalar", "signed"} and pick in {"argmax", "softmax"} and spec["observation"] == "unlabeled_step_degree":
            arms[name] = family_pack(family, pick, soft_rng[family] if pick == "softmax" else None)

    discrete_scores = explained_step_scores(world, orbit, N_SLOTS)
    arms["discrete_rebuild"] = _pack(
        argmax_pick(discrete_scores),
        k_te,
        c_te,
        s_te,
        argmax_pick(explained_step_scores(world, orbit_zero, N_SLOTS)),
        argmax_pick(explained_step_scores(world, orbit_shuf, N_SLOTS)),
        argmax_pick(explained_step_scores(world, orbit_noise, N_SLOTS)),
        argmax_pick(explained_step_scores(world, orbit_tr, N_SLOTS)),
        k_tr,
        discrete_scores,
        scalar_err,
        scalar_null,
        n_cab,
    )
    point = orbit[:, :1, :]
    point_zero = np.zeros_like(point)
    point_shuf = point[perm]
    point_noise = point + _noise(seed + 1, point.shape)
    point_scalar, _point_signed = degrees_from_frames(world, point, N_SLOTS)
    if point.shape[1] != 1 or not np.all(point_scalar == 0.0):
        raise RuntimeError("query-only saw a step")
    point_scores = neg_sq_scores(point_scalar, scalar_canon)
    if not np.all(argmax_pick(point_scores) == 3):
        raise RuntimeError("query-only degree did not snap to stay")
    arms["query_only"] = _pack(
        argmax_pick(point_scores),
        k_te,
        c_te,
        s_te,
        argmax_pick(neg_sq_scores(degrees_from_frames(world, point_zero, N_SLOTS)[0], scalar_canon)),
        argmax_pick(neg_sq_scores(degrees_from_frames(world, point_shuf, N_SLOTS)[0], scalar_canon)),
        argmax_pick(neg_sq_scores(degrees_from_frames(world, point_noise, N_SLOTS)[0], scalar_canon)),
        argmax_pick(neg_sq_scores(np.zeros(len(k_tr)), scalar_canon)),
        k_tr,
        point_scores,
        zero_err,
        zero_null,
        n_cab,
    )
    oracle_scores = np.zeros((len(k_te), N_LAWS), dtype=np.float64)
    zeros = np.zeros(len(k_te), dtype=np.int64)
    arms["oracle_rebuild"] = _pack(
        k_te,
        k_te,
        c_te,
        s_te,
        zeros,
        zeros,
        zeros,
        k_tr,
        k_tr,
        oracle_scores,
        np.zeros(len(k_te)),
        np.zeros(len(k_te)),
        n_cab,
    )
    scalar_arm = arms["scalar_degree_argmax"]
    discrete_arm = arms["discrete_rebuild"]
    if not isinstance(scalar_arm, dict) or not isinstance(discrete_arm, dict):
        raise TypeError("arm records missing")
    if scalar_arm["degree_mae_sum_micro"] != discrete_arm["degree_mae_sum_micro"]:
        raise RuntimeError("baseline and scalar degree disagree on the same frames")
    if arms["scalar_degree_argmax"]["score_sha256"] != arms["scalar_degree_softmax"]["score_sha256"]:  # type: ignore[index]
        raise RuntimeError("scalar picks diverged in score")
    if arms["signed_degree_argmax"]["score_sha256"] != arms["signed_degree_softmax"]["score_sha256"]:  # type: ignore[index]
        raise RuntimeError("signed picks diverged in score")
    held0 = int(held_c[0])
    addr = ((c_te - held0) * N_SLOTS + s_te).astype(np.int64)
    slot_sum = np.zeros((N_LAWS, N_SLOTS), dtype=np.float64)
    slot_count = np.zeros((N_LAWS, N_SLOTS), dtype=np.int64)
    np.add.at(slot_sum, (k_te, s_te), clean["scalar"])
    np.add.at(slot_count, (k_te, s_te), 1)
    return {
        "seed": int(seed),
        "decode_correct": decode_correct,
        "decode_n": int(len(x_te)),
        "mu_hash": mu_hash,
        "mu_hash_after": sha_array(mu),
        "sigma_hash": sigma_hash,
        "sigma_hash_after": sha_array(sigma),
        "addr": addr.tolist(),
        "k": k_te.astype(np.int64).tolist(),
        "canonical_scalar": scalar_canon.tolist(),
        "canonical_signed": signed_canon.tolist(),
        "arms": arms,
        "score_matrix": {
            "scalar": _score_matrix(clean["scalar_scores"], k_te),
            "signed": _score_matrix(clean["signed_scores"], k_te),
        },
        "slot_scalar_sum": slot_sum.tolist(),
        "slot_count": slot_count.tolist(),
    }


def _check_preregister(path: Path) -> None:
    if not path.is_file():
        raise SystemExit(f"missing pre-register {path}")
    recorded = read_preregister_hash(path.read_text())
    live = gate_hash()
    if recorded != live:
        raise SystemExit(f"pre-register hash {recorded} != live {live}")


def _mean_matrix(records: list[dict[str, object]], family: str) -> np.ndarray:
    total = np.zeros((N_LAWS, N_LAWS), dtype=np.float64)
    count = np.zeros(N_LAWS, dtype=np.float64)
    for record in records:
        if int(record["seed"]) not in set(GATES["seeds"]):
            continue
        block = record["score_matrix"][family]  # type: ignore[index]
        total += np.asarray(block["sum"], dtype=np.float64)
        count += np.asarray(block["count"], dtype=np.float64)
    return total / np.maximum(count[:, None], 1.0)


def _slot_mean(records: list[dict[str, object]]) -> tuple[np.ndarray, np.ndarray]:
    total = np.zeros((N_LAWS, N_SLOTS), dtype=np.float64)
    count = np.zeros((N_LAWS, N_SLOTS), dtype=np.float64)
    for record in records:
        if int(record["seed"]) not in set(GATES["seeds"]):
            continue
        total += np.asarray(record["slot_scalar_sum"], dtype=np.float64)
        count += np.asarray(record["slot_count"], dtype=np.float64)
    present = count > 0
    mean = np.zeros_like(total)
    mean[present] = total[present] / count[present]
    return mean, count


def _write_plots(records: list[dict[str, object]], media_dir: Path) -> list[Path]:
    media_dir.mkdir(parents=True, exist_ok=True)
    STORE_MEDIA.mkdir(parents=True, exist_ok=True)
    canon = np.asarray(records[0]["canonical_scalar"], dtype=np.float64)
    scalar = _mean_matrix(records, "scalar")
    signed = _mean_matrix(records, "signed")
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.2), constrained_layout=True)
    for ax, grid, title in (
        (axes[0], scalar, "Scalar degree"),
        (axes[1], signed, "Signed degree"),
    ):
        image = ax.imshow(grid, cmap="magma", vmin=min(scalar.min(), signed.min()), vmax=0.0)
        ax.set_title(title)
        ax.set_xlabel("Scored law")
        ax.set_ylabel("True law")
        ax.set_xticks(range(N_LAWS), list(LAW_NAMES), rotation=40, ha="right")
        ax.set_yticks(range(N_LAWS), list(LAW_NAMES))
        for i in range(N_LAWS):
            for j in range(N_LAWS):
                ink = "black" if grid[i, j] > -0.2 else "white"
                ax.text(j, i, f"{grid[i, j]:.2f}", ha="center", va="center", color=ink, fontsize=8)
        fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.suptitle("Mean negative squared degree, seeds 0–3")
    matrix_path = media_dir / "motion-degree-score-matrix.png"
    fig.savefig(matrix_path, dpi=140)
    plt.close(fig)

    slot_mean, slot_count = _slot_mean(records)
    fig, ax = plt.subplots(figsize=(7.4, 4.2), constrained_layout=True)
    slots = np.arange(N_SLOTS)
    colors = ("#0072B2", "#E69F00", "#009E73", "#000000", "#D55E00")
    for law, name in enumerate(LAW_NAMES):
        observed = slot_mean[law]
        mask = slot_count[law] > 0
        ax.plot(slots[mask], observed[mask], color=colors[law], marker="o", ms=3.5, label=name)
        ax.axhline(canon[law], color=colors[law], lw=0.8, ls="--", alpha=0.7)
    ax.set_xlabel("Start slot")
    ax.set_ylabel("Scalar degree (chord)")
    ax.set_xticks(slots)
    ax.set_title("Observed chord versus each law's one canonical degree")
    ax.legend(frameon=False, ncol=3)
    slot_path = media_dir / "motion-degree-vs-slot.png"
    fig.savefig(slot_path, dpi=140)
    plt.close(fig)
    written = [matrix_path, slot_path]
    for path in written:
        target = STORE_MEDIA / path.name
        target.write_bytes(path.read_bytes())
    return written


def _fmt(value: float) -> str:
    return f"{value:.3f}"


def _results_markdown(payload: dict[str, object]) -> str:
    judgment = payload["judgment"]
    if not isinstance(judgment, dict):
        raise TypeError("judgment missing")
    lines = [
        "# Motion degree (continuous)",
        "",
        f"Overall: `{judgment['overall']}`. Winner: **{judgment['winner']}**. "
        f"Query-only open-k: **FAIL**. Soft surface flat: **{judgment['soft_surface_flat']}**. "
        "Not a general model. Continuous MAE is not a pass.",
        "",
        f"Gate hash `{payload['gate_hash']}`. MI gap on seeds 0–3: {_fmt(float(payload['mi_gap']))} bits. "
        f"Discrete baseline pooled k: {_fmt(float(judgment['baseline_k']))}.",
        "",
        "| Arm | Verdict | Reason | k | margin | degree MAE | zero | shuffle | noise |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    arms = judgment["arms"]
    if not isinstance(arms, dict):
        raise TypeError("arms missing")
    for name, row in arms.items():
        pooled = row["pooled"]
        lines.append(
            f"| {name} | {row['verdict']} | {row['reason']} | {_fmt(float(pooled['k']))} | "
            f"{_fmt(float(pooled['margin']))} | {_fmt(float(pooled['degree_mae']))} | "
            f"{_fmt(float(pooled['zero_k']))} | {_fmt(float(pooled['shuffle_k']))} | {_fmt(float(pooled['noise_k']))} |"
        )
    lines.extend(
        [
            "",
            "Eligible arms are the four degree picks. Discrete rebuild is the baseline and cannot win. "
            "Query-only is one frame. Mode bits are not an arm.",
            "",
        ]
    )
    return "\n".join(lines)


def _numbers(payload: dict[str, object]) -> dict[str, object]:
    judgment = payload["judgment"]
    if not isinstance(judgment, dict):
        raise TypeError("judgment missing")
    return {
        "cursor": {"subagentId": "bc-608ff4a1-0344-540f-819b-ac2a27f8c83e"},
        "overall": judgment["overall"],
        "winner": judgment["winner"],
        "query_only_open_k": judgment["query_only_open_k"],
        "is_general_model": False,
        "mae_is_a_pass": False,
        "soft_surface_flat": judgment["soft_surface_flat"],
        "baseline_separates": judgment["baseline_separates"],
        "baseline_k": judgment["baseline_k"],
        "query_k": judgment["query_k"],
        "gate_hash": payload["gate_hash"],
        "mi_gap": payload["mi_gap"],
        "mi_bits": payload["mi_bits"],
        "mi_shuffle_bits": payload["mi_shuffle_bits"],
        "canonical_scalar": payload["canonical_scalar"],
        "canonical_signed": payload["canonical_signed"],
        "voids": judgment["voids"],
        "arms": judgment["arms"],
    }


def _emit_preregister() -> None:
    text = preregister_markdown()
    REPO_PREREGISTER.parent.mkdir(parents=True, exist_ok=True)
    REPO_PREREGISTER.write_text(text)
    STORE_DOCS.mkdir(parents=True, exist_ok=True)
    (STORE_DOCS / "motion-degree-k-preregister.md").write_text(STORE_FRONT + text)
    print(gate_hash())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--emit-preregister", action="store_true")
    parser.add_argument("--algebra-only", action="store_true")
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    parser.add_argument("--results", default=str(DEFAULT_RESULTS))
    parser.add_argument("--media-dir", default=str(DEFAULT_MEDIA))
    args = parser.parse_args()
    if args.emit_preregister:
        _emit_preregister()
        return
    _check_preregister(REPO_PREREGISTER)
    store_pre = STORE_DOCS / "motion-degree-k-preregister.md"
    if store_pre.is_file():
        _check_preregister(store_pre)
    algebra_checks(GATES)
    if args.algebra_only:
        print(f"algebra PASS {gate_hash()}")
        return
    seeds = [int(seed) for seed in GATES["seeds"]] + [int(GATES["fresh_seed"])]
    records = [run_seed(seed) for seed in seeds]
    canon = np.asarray(records[0]["canonical_scalar"], dtype=np.float64)
    signed = np.asarray(records[0]["canonical_signed"], dtype=np.float64)
    for record in records[1:]:
        if not np.allclose(record["canonical_scalar"], canon) or not np.allclose(record["canonical_signed"], signed):
            raise RuntimeError("canonical degree moved across seeds")
    mi = mi_gap_from_seeds(records)
    judgment = judge_campaign(records, mi_gap=float(mi["mi_gap"]))
    payload: dict[str, object] = {
        "gate_hash": gate_hash(),
        "mi_gap": mi["mi_gap"],
        "mi_bits": mi["mi_bits"],
        "mi_shuffle_bits": mi["mi_shuffle_bits"],
        "canonical_scalar": canon.tolist(),
        "canonical_signed": signed.tolist(),
        "judgment": judgment,
        "seeds": records,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2) + "\n")
    Path(args.results).write_text(_results_markdown(payload))
    _write_plots(records, Path(args.media_dir))
    STORE_DOCS.mkdir(parents=True, exist_ok=True)
    (STORE_DOCS / "motion-degree-k-numbers.json").write_text(json.dumps(_numbers(payload), indent=2) + "\n")
    print(json.dumps({"overall": judgment["overall"], "winner": judgment["winner"], "voids": judgment["voids"]}))


if __name__ == "__main__":
    main()
