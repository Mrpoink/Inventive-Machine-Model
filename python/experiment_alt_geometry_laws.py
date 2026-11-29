#!/usr/bin/env python3
"""Alternate geometries for open-k: rotate, scale, axis-swap, and plus thicken.

The pre-register hash is checked before any scored seed. Eligible arms see
an unlabeled step only. There is no mode bit and no oracle k.
"""

from __future__ import annotations

import argparse
import json
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from imm.alt_geometry import (
    algebra_checks,
    apply_ridge,
    argmax_pick,
    bank_fns,
    collision_count,
    confusion,
    decode,
    explained_scores,
    fit_ridge,
    law_frames,
    path_match,
    point_features,
    sample_addresses,
    score_margin_sum,
    sha_array,
    build_world,
)
from imm.alt_geometry_gates import (
    ARM_SPEC,
    GATES,
    gate_hash,
    judge_campaign,
    mi_gap_from_seeds,
    plus_offdiag,
    preregister_markdown,
    read_preregister_hash,
)

ROOT = Path(__file__).resolve().parents[1]
REPO_PREREGISTER = ROOT / "docs" / "alt_geometry_laws_preregister.md"
DEFAULT_OUT = ROOT / "public" / "data" / "experiment_alt_geometry_laws.json"
DEFAULT_RESULTS = ROOT / "RESULTS_ALT_GEOMETRY_LAWS.md"
DEFAULT_MEDIA = ROOT / "public" / "data" / "alt_geometry_media"
STORE = Path("/cursor/stores/bc-2f2b707f-b5e4-489f-9f8c-a4db0006b184")
STORE_PREREGISTER = STORE / "docs" / "alt-geometry-laws-preregister.md"
STORE_NUMBERS = STORE / "docs" / "alt-geometry-laws-numbers.json"
STORE_MEDIA = STORE / "media"
FRONTMATTER = """---
cursor:
  subagentId: "bc-c898885d-28c3-5935-82c8-2b5322d7f4c7"
---

"""
STEP_ARMS = ("geo_vector_step", "geo_address_step", "arith_step", "original_step")


def _noise(seed: int, stream: str, shape: tuple[int, ...]) -> np.ndarray:
    offset = int(GATES["noise_streams"][stream])
    rng = np.random.default_rng(int(seed) + int(GATES["noise_rng_salt"]) + offset)
    return rng.normal(0.0, float(GATES["noise_trap_std"]), size=shape).astype(np.float32)


def _iso(bank: str) -> list[int]:
    return [int(item) for item in GATES["banks"][bank]["iso_laws"]]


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
    world: dict[str, Any],
    fns: list[Any],
    compare: str,
    iso_laws: list[int],
) -> dict[str, Any]:
    k_hat = k_hat.astype(np.int64)
    k = k.astype(np.int64)
    n_laws = int(scores.shape[1])
    tol = float(GATES["match_tol"])
    iso = np.isin(k, np.asarray(iso_laws, dtype=np.int64))
    law_n = np.bincount(k, minlength=n_laws)
    law_correct = np.bincount(k, weights=(k_hat == k).astype(np.float64), minlength=n_laws)
    table = confusion(k, k_hat, n_laws)
    margin_sum = score_margin_sum(scores)
    self_fit = int(np.isclose(scores[np.arange(len(k)), k], 1.0).sum()) if scores.shape[1] == n_laws else 0
    return {
        "k_correct": int((k_hat == k).sum()),
        "t1_correct": int(path_match(world, c, s, k_hat, k, 1, fns, compare, tol).sum()),
        "t4_correct": int(path_match(world, c, s, k_hat, k, 4, fns, compare, tol).sum()),
        "wrong_t1_correct": int(
            path_match(world, c, s, k_hat, (k + 1) % n_laws, 1, fns, compare, tol).sum()
        ),
        "wrong_label_correct": int((k_hat == (k + 1) % n_laws).sum()),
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
        "confusion": table.tolist(),
        "law_correct": law_correct.astype(np.int64).tolist(),
        "law_n": law_n.astype(np.int64).tolist(),
        "pred_sha256": sha_array(k_hat),
        "score_sha256": sha_array(np.ascontiguousarray(scores, dtype=np.float64)),
        "margin_sum_micro": int(round(margin_sum * 1_000_000)),
        "collision_n": collision_count(scores),
        "self_fit_correct": self_fit,
        "nonzero_pick": int((k_hat != 0).sum()),
    }


def _draw(rng: np.random.Generator, n: int, bank: str) -> np.ndarray:
    return rng.integers(0, int(GATES["banks"][bank]["n_laws"]), size=n)


def run_seed(seed: int, *, allow_debug: bool = False) -> dict[str, Any]:
    if int(seed) == int(GATES["debug_seed_excluded"]) and not allow_debug:
        raise RuntimeError("debug seed 100 is excluded")
    world = build_world(seed, GATES)
    mu_hash = sha_array(world["mu"])
    sigma_hash = sha_array(world["sigma"])
    n_slots = int(GATES["n_slots"])
    tol = float(GATES["match_tol"])
    x_tr, c_tr, s_tr = sample_addresses(world, world["train_c"], int(GATES["train_reps"]), n_slots)
    x_te, c_te, s_te = sample_addresses(world, world["held_c"], int(GATES["test_reps"]), n_slots)
    dec_c, dec_s = decode(world, x_te)
    decode_correct = int(((dec_c == c_te) & (dec_s == s_te)).sum())
    if decode_correct != len(x_te):
        raise RuntimeError("clean decode of held x is not exact")
    rng = np.random.default_rng(int(seed))
    k_tr = {bank: _draw(rng, len(c_tr), bank) for bank in ("geometry", "arithmetic", "original")}
    k_te = {bank: _draw(rng, len(c_te), bank) for bank in ("geometry", "arithmetic", "original")}
    perm = np.random.default_rng(int(seed) + int(GATES["attack_salt"])).permutation(len(c_te))
    held0 = int(np.asarray(world["held_c"])[0])
    addr = (c_te - held0) * n_slots + s_te
    if int(addr.min()) < 0 or int(addr.max()) >= int(GATES["n_held_cab"]) * n_slots:
        raise RuntimeError("held address index out of range")

    arms: dict[str, Any] = {}

    def score_step(arm: str, bank: str, compare: str, stream: str, frames_n: int) -> None:
        spec = bank_fns(bank)
        fns = [fn for _name, fn in spec]
        iso = _iso(bank)
        k = k_te[bank]
        k_train = k_tr[bank]
        frames = law_frames(world, c_te, s_te, k, frames_n, fns)
        train_frames = law_frames(world, c_tr, s_tr, k_train, frames_n, fns)
        shuffled = np.array(frames, copy=True)
        if frames_n >= 2:
            shuffled[:, 1:] = frames[perm, 1:]
        zeroed = np.zeros_like(frames)
        noisy = frames + _noise(seed, stream, frames.shape)
        scores = explained_scores(world, frames, fns, compare, tol)
        packed = _pack(
            argmax_pick(scores),
            k,
            c_te,
            s_te,
            argmax_pick(explained_scores(world, zeroed, fns, compare, tol)),
            argmax_pick(explained_scores(world, shuffled, fns, compare, tol)),
            argmax_pick(explained_scores(world, noisy, fns, compare, tol)),
            argmax_pick(explained_scores(world, train_frames, fns, compare, tol)),
            k_train,
            scores,
            world,
            fns,
            compare,
            iso,
        )
        arms[arm] = packed

    score_step("geo_vector_step", "geometry", "vector", "geometry", int(GATES["step_frames"]))
    score_step("geo_address_step", "geometry", "address", "geometry", int(GATES["step_frames"]))
    score_step("arith_step", "arithmetic", "address", "arithmetic", int(GATES["step_frames"]))
    score_step("original_step", "original", "address", "original", int(GATES["step_frames"]))
    score_step("geo_single_frame", "geometry", "vector", "geometry", 1)
    score_step("arith_single_frame", "arithmetic", "address", "arithmetic", 1)

    def score_ridge(arm: str, bank: str, stream: str) -> None:
        spec = bank_fns(bank)
        fns = [fn for _name, fn in spec]
        k = k_te[bank]
        k_train = k_tr[bank]
        feat = point_features(world, x_te, fns)
        feat_tr = point_features(world, x_tr, fns)
        expect = int(GATES["point_feature_dim"][bank])
        if feat.shape[1] != expect:
            raise RuntimeError(f"{arm} feature width drifted")
        weight = fit_ridge(feat_tr, k_train, len(fns), float(GATES["ridge_lambda"]))
        scores = apply_ridge(feat, weight)
        zero_scores = apply_ridge(point_features(world, np.zeros_like(x_te), fns), weight)
        shuf_scores = apply_ridge(feat[perm], weight)
        noisy_x = x_te + _noise(seed, stream, x_te.shape)
        noise_scores = apply_ridge(point_features(world, noisy_x, fns), weight)
        compare = "vector" if bank == "geometry" else "address"
        arms[arm] = _pack(
            argmax_pick(scores),
            k,
            c_te,
            s_te,
            argmax_pick(zero_scores),
            argmax_pick(shuf_scores),
            argmax_pick(noise_scores),
            argmax_pick(apply_ridge(feat_tr, weight)),
            k_train,
            scores,
            world,
            fns,
            compare,
            _iso(bank),
        )

    score_ridge("geo_query_ridge", "geometry", "query_geometry")
    score_ridge("arith_query_ridge", "arithmetic", "query_arithmetic")

    geo_fns = [fn for _name, fn in bank_fns("geometry")]
    zero_scores = np.zeros((len(c_te), len(geo_fns)), dtype=np.float64)
    arms["constant_prior"] = _pack(
        np.zeros(len(c_te), dtype=np.int64),
        k_te["geometry"],
        c_te,
        s_te,
        np.zeros(len(c_te), dtype=np.int64),
        np.zeros(len(c_te), dtype=np.int64),
        np.zeros(len(c_te), dtype=np.int64),
        np.zeros(len(c_tr), dtype=np.int64),
        k_tr["geometry"],
        zero_scores,
        world,
        geo_fns,
        "vector",
        _iso("geometry"),
    )
    # The constant pick is not a generating law, so self-fit is not defined.
    arms["constant_prior"]["self_fit_correct"] = int(len(c_te))

    if sha_array(world["mu"]) != mu_hash or sha_array(world["sigma"]) != sigma_hash:
        raise RuntimeError("frozen bank moved")
    for arm in STEP_ARMS:
        if int(arms[arm]["self_fit_correct"]) != int(arms[arm]["n"]):
            raise RuntimeError(f"{arm} does not explain its own step")
    for arm in ("geo_single_frame", "arith_single_frame", "constant_prior"):
        if int(arms[arm]["nonzero_pick"]) != 0 or int(arms[arm]["margin_sum_micro"]) != 0:
            raise RuntimeError(f"{arm} was not a flat zero score")
    if arms["geo_single_frame"]["pred_sha256"] != arms["constant_prior"]["pred_sha256"]:
        raise RuntimeError("single frame and constant prior picks differ")
    if arms["geo_single_frame"]["score_sha256"] != arms["constant_prior"]["score_sha256"]:
        raise RuntimeError("single frame and constant prior scores differ")
    off = plus_offdiag(arms["arith_step"]["confusion"])
    if off != 0:
        raise RuntimeError(f"plus family off-diagonal is {off}")
    missing = [name for name in ARM_SPEC if name not in arms]
    if missing:
        raise RuntimeError("missing arms " + ",".join(missing))
    return {
        "seed": int(seed),
        "decode_correct": decode_correct,
        "decode_n": int(len(c_te)),
        "mu_hash": mu_hash,
        "mu_hash_after": sha_array(world["mu"]),
        "sigma_hash": sigma_hash,
        "sigma_hash_after": sha_array(world["sigma"]),
        "plus_offdiag": off,
        "addr": addr.astype(np.int64).tolist(),
        "k_geo": k_te["geometry"].astype(np.int64).tolist(),
        "k_arith": k_te["arithmetic"].astype(np.int64).tolist(),
        "arms": arms,
    }


def _recall(arm: dict[str, Any], index: int) -> float:
    total = int(arm["law_n"][index])
    if total <= 0:
        raise RuntimeError("smoke law has no rows")
    return int(arm["law_correct"][index]) / total


def _rate(arm: dict[str, Any], key: str) -> float:
    return int(arm[key]) / int(arm["n"])


def smoke() -> None:
    """Excluded seed 100. Structural checks only. Not a scored result."""
    algebra_checks(GATES)
    record = run_seed(int(GATES["debug_seed_excluded"]), allow_debug=True)
    address = record["arms"]["geo_address_step"]
    vector = record["arms"]["geo_vector_step"]
    arith = record["arms"]["arith_step"]
    if _recall(address, GEO_RADIUS_HALF) != 0.0:
        raise RuntimeError("address score selected radius_half")
    if _recall(vector, GEO_RADIUS2) != 1.0 or _recall(vector, GEO_RADIUS_HALF) != 1.0:
        raise RuntimeError("vector score missed a radius law")
    if _recall(arith, ARITH_PLUS1) != 1.0 or _recall(arith, ARITH_PLUS3) != 1.0:
        raise RuntimeError("plus1 or plus3 was not recovered")
    cap = float(GATES["trap_k_max"])
    for arm in ("geo_vector_step", "geo_address_step", "arith_step"):
        for trap in ("zero_correct", "shuffle_correct", "noise_correct"):
            if _rate(record["arms"][arm], trap) > cap:
                raise RuntimeError(f"smoke trap {arm} {trap} above {cap}")
    for arm in ("geo_query_ridge", "arith_query_ridge", "constant_prior"):
        if _rate(record["arms"][arm], "k_correct") > float(GATES["query_k_max"]):
            raise RuntimeError(f"smoke {arm} beat the query cap")
    if _rate(record["arms"]["original_step"], "k_correct") < float(GATES["original_k_min"]):
        raise RuntimeError("smoke original harness missed its floor")
    print("smoke PASS seed 100 excluded")


GEO_RADIUS2 = 3
GEO_RADIUS_HALF = 4
ARITH_PLUS1 = 0
ARITH_PLUS3 = 2


def _check_preregister(path: Path) -> None:
    if not path.is_file():
        raise SystemExit(f"missing pre-register {path}. Write it before scoring.")
    found = read_preregister_hash(path.read_text())
    if found != gate_hash():
        raise SystemExit(f"pre-register hash mismatch in {path}")


def _write_preregister() -> None:
    body = preregister_markdown()
    REPO_PREREGISTER.parent.mkdir(parents=True, exist_ok=True)
    REPO_PREREGISTER.write_text(body)
    STORE_PREREGISTER.parent.mkdir(parents=True, exist_ok=True)
    STORE_PREREGISTER.write_text(FRONTMATTER + body)
    if read_preregister_hash(body) != gate_hash():
        raise RuntimeError("pre-register hash was not written")
    print(gate_hash())


def _plot(matrix: list[list[int]], names: list[str], path: Path, title: str) -> None:
    arr = np.asarray(matrix, dtype=np.float64)
    row = arr.sum(axis=1, keepdims=True)
    frac = np.divide(arr, np.maximum(row, 1.0))
    fig, ax = plt.subplots(figsize=(8.2, 6.8))
    image = ax.imshow(frac, vmin=0.0, vmax=1.0, cmap="Blues")
    ax.set_xticks(range(len(names)), names, rotation=45, ha="right")
    ax.set_yticks(range(len(names)), names)
    ax.set_xlabel("picked law")
    ax.set_ylabel("true law")
    ax.set_title(title)
    for i in range(len(names)):
        for j in range(len(names)):
            color = "white" if frac[i, j] >= 0.65 else "black"
            ax.text(j, i, f"{frac[i, j]:.2f}", ha="center", va="center", fontsize=7, color=color)
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def _fmt(value: float) -> str:
    return f"{value:.3f}"


def _results_markdown(campaign: dict[str, Any], digest: str) -> str:
    lines = [
        "# Alternate orthogonal law geometries",
        "",
        f"Overall: `{campaign['overall']}`. Winner: **{campaign['winner']}**. "
        f"Query-only open-k: **{campaign['query_only_open_k']}**. Not a general model.",
        "",
        "Gates were hashed before seeds 0–3 and fresh seed 7. Eligible arms see one unlabeled step. "
        "There is no mode bit and no oracle k.",
        "",
        f"Gate hash `{digest}`.",
        "",
        "| Arm | Verdict | Pooled k | Margin | Within iso | Min per-law |",
        "|---|---|---:|---:|---:|---:|",
    ]
    ordered = [name for name in ARM_SPEC if name in campaign["arms"]]
    for name in ordered:
        row = campaign["arms"][name]
        pooled = row["pooled"]
        lines.append(
            f"| {name} | {row['verdict']} | {_fmt(pooled['k'])} | {_fmt(pooled['margin'])} | "
            f"{_fmt(pooled['within_iso'])} | {_fmt(pooled['min_per_law_recall'])} |"
        )
    vector = campaign["arms"]["geo_vector_step"]["per_law_recalls"]["pooled"]
    address = campaign["arms"]["geo_address_step"]["per_law_recalls"]["pooled"]
    arith = campaign["arms"]["arith_step"]["per_law_recalls"]["pooled"]
    geo_names = campaign["arms"]["geo_vector_step"]["law_names"]
    arith_names = campaign["arms"]["arith_step"]["law_names"]
    lines.extend(
        [
            "",
            "Vector compare keeps the slot radius. Address compare decodes it away. "
            f"Pooled radius_half recall is {_fmt(address[geo_names.index('radius_half')])} "
            "under the address score and "
            f"{_fmt(vector[geo_names.index('radius_half')])} under the vector score. "
            "The address arm's k above 0.50 is not a separation: every radius_half row is called radius2.",
            "",
            "Plus1 through plus7 do not collide with each other. "
            + ", ".join(
                f"{name} {_fmt(arith[arith_names.index(name)])}"
                for name in ("plus1", "plus2", "plus3", "plus4", "plus5", "plus6", "plus7")
            )
            + ". Mirror still ties stay on slots 0 and 8, and mirror ties plus2, plus4, and plus6 on two slots each.",
            "",
            "Step 4 on the geometry bank lands back on the start for every rotation and for axis_swap, "
            "so t4 saturates. Per-law recall is the separation.",
            "",
            "One frame and a ridge on x alone stay at chance. That is the prior query-only failure on these banks.",
            "",
        ]
    )
    if campaign["voids"]:
        lines.append("Voids: " + "; ".join(campaign["voids"]))
        lines.append("")
    return "\n".join(lines)


def _scored_at() -> str:
    now = datetime.now(ZoneInfo("America/Indianapolis"))
    return now.strftime("%A %b %-d, %Y, %-I:%M %p America/Indianapolis")


def run_scored(out: Path, results: Path, media: Path) -> dict[str, Any]:
    algebra_checks(GATES)
    _check_preregister(REPO_PREREGISTER)
    _check_preregister(STORE_PREREGISTER)
    seeds = [int(seed) for seed in GATES["seeds"]] + [int(GATES["fresh_seed"])]
    records = [run_seed(seed) for seed in seeds]
    mi_geo = mi_gap_from_seeds(records, "k_geo", int(GATES["banks"]["geometry"]["n_laws"]))
    mi_arith = mi_gap_from_seeds(records, "k_arith", int(GATES["banks"]["arithmetic"]["n_laws"]))
    campaign = judge_campaign(records, mi_gap=max(mi_geo["mi_gap"], mi_arith["mi_gap"]))
    campaign["mi_geometry"] = mi_geo
    campaign["mi_arithmetic"] = mi_arith
    campaign["gate_hash"] = gate_hash()
    campaign["scored_at"] = _scored_at()
    payload = {
        "gate_hash": gate_hash(),
        "scored_at": campaign["scored_at"],
        "campaign": campaign,
        "records": records,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    results.write_text(_results_markdown(campaign, gate_hash()))
    plots = {
        "geo_vector_step": media / "alt-geometry-vector-confusion.png",
        "geo_address_step": media / "alt-geometry-address-confusion.png",
        "arith_step": media / "alt-geometry-arith-confusion.png",
    }
    STORE_MEDIA.mkdir(parents=True, exist_ok=True)
    for arm, path in plots.items():
        row = campaign["arms"][arm]
        _plot(row["confusion_pooled"], row["law_names"], path, f"{arm} {row['verdict']}")
        shutil.copyfile(path, STORE_MEDIA / path.name)
    numbers = {
        "cursor": {"subagentId": "bc-c898885d-28c3-5935-82c8-2b5322d7f4c7"},
        "gate_hash": gate_hash(),
        "scored_at": campaign["scored_at"],
        "overall": campaign["overall"],
        "winner": campaign["winner"],
        "query_only_open_k": campaign["query_only_open_k"],
        "is_general_model": False,
        "voids": campaign["voids"],
        "mi_geometry": mi_geo,
        "mi_arithmetic": mi_arith,
        "arms": campaign["arms"],
    }
    STORE_NUMBERS.parent.mkdir(parents=True, exist_ok=True)
    STORE_NUMBERS.write_text(json.dumps(numbers, indent=2, sort_keys=True) + "\n")
    print(
        f"{campaign['overall']} winner={campaign['winner']} "
        f"query_only={campaign['query_only_open_k']} voids={len(campaign['voids'])}"
    )
    return campaign


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--write-preregister", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--media", type=Path, default=DEFAULT_MEDIA)
    args = parser.parse_args()
    if args.write_preregister:
        algebra_checks(GATES)
        _write_preregister()
        return
    if args.smoke:
        smoke()
        return
    run_scored(args.out, args.results, args.media)


if __name__ == "__main__":
    main()
