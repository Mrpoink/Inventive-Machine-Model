"""Fit the query-only chooser and apply the locked gates.

The step displacement is scored and stored. `judge` does not take it.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

from imm_query_cue_inject.chooser import fit_linear, score_split
from imm_query_cue_inject.gates import EXPECTED_GATE_HASH, load_gates
from imm_query_cue_inject.world import build_world, queries, sample_rows, step_delta

INDIANAPOLIS = timezone(timedelta(hours=-5))
MI_KEYS = ("train_cabinet", "train_slot", "test_cabinet", "test_slot")


def wilson_low(correct: int, n_rows: int, z: float) -> float:
    phat = correct / n_rows
    z2 = z * z
    denom = 1.0 + z2 / n_rows
    center = (phat + z2 / (2.0 * n_rows)) / denom
    half = z * np.sqrt((phat * (1.0 - phat) / n_rows) + z2 / (4.0 * n_rows * n_rows)) / denom
    return float(center - half)


def plugin_mi(left: np.ndarray, right: np.ndarray, n_left: int, n_right: int) -> float:
    joint = np.zeros((n_left, n_right), dtype=np.float64)
    np.add.at(joint, (left, right), 1.0)
    probs = joint / joint.sum()
    left_marg = probs.sum(axis=1, keepdims=True)
    right_marg = probs.sum(axis=0, keepdims=True)
    mask = probs > 0.0
    term = np.zeros_like(probs)
    term[mask] = probs[mask] * np.log2(probs[mask] / (left_marg * right_marg)[mask])
    return float(term.sum())


def mi_gap(
    left: np.ndarray,
    right: np.ndarray,
    n_left: int,
    n_right: int,
    rng: np.random.Generator,
    n_shuf: int,
) -> float:
    observed = plugin_mi(left, right, n_left, n_right)
    shuffled = [
        plugin_mi(left, rng.permutation(right), n_left, n_right)
        for _ in range(n_shuf)
    ]
    return observed - float(np.mean(shuffled))


def class_fraction(labels: np.ndarray, n_laws: int) -> list[float]:
    counts = np.bincount(labels, minlength=n_laws).astype(np.float64)
    return (counts / counts.sum()).tolist()


def local_cabinets(cabinets: np.ndarray, cabinet_ids: np.ndarray) -> np.ndarray:
    index = {int(cid): i for i, cid in enumerate(cabinet_ids)}
    return np.fromiter((index[int(c)] for c in cabinets), dtype=np.int64, count=len(cabinets))


def pool(scores: list[dict], z: float) -> dict:
    n_rows = sum(int(row["n"]) for row in scores)
    correct = sum(int(row["correct"]) for row in scores)
    margin_sum = float(sum(float(row["margin_sum"]) for row in scores))
    return {
        "n": n_rows,
        "correct": correct,
        "accuracy": correct / n_rows,
        "wilson_low": wilson_low(correct, n_rows, z),
        "mean_margin": margin_sum / n_rows,
        "margin_sum": margin_sum,
    }


def judge(seeds_out: dict, pooled: dict, gates: dict) -> dict:
    """Score the query arm and the controls. The step baseline is not an input."""
    limits = gates["void_if"]
    bar = gates["survive"]
    void: list[str] = []
    if pooled["alpha0"]["accuracy"] > limits["alpha0_pooled_max"]:
        void.append(
            f"alpha0 pooled accuracy {pooled['alpha0']['accuracy']:.4f} "
            f"> {limits['alpha0_pooled_max']}"
        )
    if pooled["shuffle"]["accuracy"] > limits["shuffle_pooled_max"]:
        void.append(
            f"shuffled-label pooled accuracy {pooled['shuffle']['accuracy']:.4f} "
            f"> {limits['shuffle_pooled_max']}"
        )
    if pooled["cue_removed"]["accuracy"] > limits["cue_removed_pooled_max"]:
        void.append(
            f"cue-removed pooled accuracy {pooled['cue_removed']['accuracy']:.4f} "
            f"> {limits['cue_removed_pooled_max']}"
        )
    low = limits["class_fraction_min"]
    high = limits["class_fraction_max"]
    for seed, row in seeds_out.items():
        if row["alpha0_accuracy"] > limits["alpha0_seed_max"]:
            void.append(f"alpha0 seed {seed} accuracy {row['alpha0_accuracy']:.4f}")
        if row["shuffle_accuracy"] > limits["shuffle_seed_max"]:
            void.append(f"shuffle seed {seed} accuracy {row['shuffle_accuracy']:.4f}")
        if row["cue_removed_accuracy"] > limits["cue_removed_seed_max"]:
            void.append(
                f"cue-removed seed {seed} accuracy {row['cue_removed_accuracy']:.4f}"
            )
        if row["constant_accuracy"] > limits["constant_prior_seed_max"]:
            void.append(f"constant prior seed {seed} accuracy {row['constant_accuracy']:.4f}")
        for split_name, fractions in (
            ("train", row["train_fraction"]),
            ("test", row["test_fraction"]),
        ):
            for law_id, share in enumerate(fractions):
                if share < low or share > high:
                    void.append(
                        f"class fraction seed {seed} {split_name} law {law_id} is {share:.4f}"
                    )
        for key in MI_KEYS:
            gap = row["mi_gap"][key]
            if gap > limits["mi_gap_max_bits"]:
                void.append(f"mi gap seed {seed} {key} is {gap:.4f} bits")

    fail: list[str] = []
    if not void:
        for seed, row in seeds_out.items():
            if row["query_accuracy"] < bar["per_seed_accuracy_min"]:
                fail.append(
                    f"seed {seed} query accuracy {row['query_accuracy']:.4f} "
                    f"< {bar['per_seed_accuracy_min']}"
                )
        query = pooled["query"]
        if query["accuracy"] < bar["pooled_accuracy_min"]:
            fail.append(
                f"pooled query accuracy {query['accuracy']:.4f} < {bar['pooled_accuracy_min']}"
            )
        if query["wilson_low"] < bar["pooled_wilson_low_min"]:
            fail.append(
                f"pooled wilson low {query['wilson_low']:.4f} < {bar['pooled_wilson_low_min']}"
            )
        if query["mean_margin"] < bar["pooled_mean_margin_min"]:
            fail.append(
                f"pooled mean margin {query['mean_margin']:.4f} < {bar['pooled_mean_margin_min']}"
            )

    if void:
        verdict = "VOID"
        winner = "NONE"
        reading = (
            "A control left its band. The eligible accuracy is not evidence for the claim."
        )
    elif fail:
        verdict = "FAIL"
        winner = "NONE"
        reading = (
            "The planted direction did not clear the held-out bar. "
            "A step score cannot fill that miss."
        )
    else:
        verdict = "SURVIVE"
        winner = "query_cue_linear"
        reading = (
            "The planted direction inside the query is readable on held-out cabinets. "
            "Unmarked queries stay with the alpha-zero control. "
            "The step baseline is outside this claim."
        )
    return {
        "verdict": verdict,
        "winner": winner,
        "is_general_model": False,
        "query_only_open_k": False,
        "step_counts_as_win": False,
        "void_reasons": void,
        "fail_reasons": fail,
        "reading": reading,
    }


def _check_preregister(path: Path) -> None:
    text = path.read_text()
    if EXPECTED_GATE_HASH not in text:
        raise RuntimeError("preregister does not contain the locked hash")
    if "before any chooser fit" not in text:
        raise RuntimeError("preregister is missing the before-fit marker")


def _score_constant(labels: np.ndarray) -> dict:
    n_rows = int(len(labels))
    correct = int(np.sum(labels == 0))
    return {
        "n": n_rows,
        "correct": correct,
        "accuracy": correct / n_rows,
        "margin_sum": 0.0,
        "mean_margin": 0.0,
    }


def _split_mi(cabinets, slots, laws, cabinet_ids, gates, rng) -> tuple[float, float]:
    local = local_cabinets(cabinets, cabinet_ids)
    n_shuf = int(gates["void_if"]["mi_shuffles"])
    n_laws = int(gates["n_laws"])
    cabinet_gap = mi_gap(local, laws, len(cabinet_ids), n_laws, rng, n_shuf)
    slot_gap = mi_gap(slots, laws, int(gates["n_slots"]), n_laws, rng, n_shuf)
    return cabinet_gap, slot_gap


def run_seed(seed: int, gates: dict) -> dict:
    world = build_world(seed, gates)
    if set(world.train_cabinets.tolist()) & set(world.held_cabinets.tolist()):
        raise RuntimeError("train and held cabinets overlap")
    n_slots = int(gates["n_slots"])
    n_laws = int(gates["n_laws"])
    alpha = float(gates["alpha"])
    train_rng = np.random.default_rng(seed + int(gates["rng_offset"]["train_k"]))
    test_rng = np.random.default_rng(seed + int(gates["rng_offset"]["test_k"]))
    c_tr, s_tr, k_tr = sample_rows(
        world.train_cabinets, n_slots, int(gates["train_reps"]), n_laws, train_rng
    )
    c_te, s_te, k_te = sample_rows(
        world.held_cabinets, n_slots, int(gates["test_reps"]), n_laws, test_rng
    )
    expected_train = 24 * 16 * 4
    expected_test = 8 * 16 * 4
    if len(k_tr) != expected_train or len(k_te) != expected_test:
        raise RuntimeError("row counts do not match the lock")

    q_tr = queries(c_tr, s_tr, k_tr, world, alpha)
    q_te = queries(c_te, s_te, k_te, world, alpha)
    a_tr = queries(c_tr, s_tr, k_tr, world, 0.0)
    a_te = queries(c_te, s_te, k_te, world, 0.0)
    if not np.allclose(q_te - a_te, alpha * world.directions[k_te], atol=1e-10):
        raise RuntimeError("held-out query is not address plus the planted tag")
    if q_te.shape[1] != int(gates["d"]):
        raise RuntimeError("query width changed")

    weights, bias = fit_linear(q_tr, k_tr, gates)
    if seed == 0:
        weights_again, bias_again = fit_linear(q_tr, k_tr, gates)
        if not (np.array_equal(weights, weights_again) and np.array_equal(bias, bias_again)):
            raise RuntimeError("seed 0 fit is not bitwise stable")
    if weights.shape != (n_laws, int(gates["d"])):
        raise RuntimeError("eligible weight is not 5 by 24")

    query_test = score_split(weights, bias, q_te, k_te)
    query_train = score_split(weights, bias, q_tr, k_tr)
    removed = score_split(weights, bias, a_te, k_te)

    w0, b0 = fit_linear(a_tr, k_tr, gates)
    alpha0 = score_split(w0, b0, a_te, k_te)

    shuf_rng = np.random.default_rng(seed + int(gates["rng_offset"]["shuffle"]))
    k_shuf = shuf_rng.permutation(k_tr)
    w_s, b_s = fit_linear(q_tr, k_shuf, gates)
    shuffled = score_split(w_s, b_s, q_te, k_te)

    delta_tr = step_delta(c_tr, s_tr, k_tr, world, world.train_cabinets)
    delta_te = step_delta(c_te, s_te, k_te, world, world.held_cabinets)
    if delta_tr.shape[1] != int(gates["d"]):
        raise RuntimeError("step feature width changed")
    w_d, b_d = fit_linear(delta_tr, k_tr, gates)
    step = score_split(w_d, b_d, delta_te, k_te)

    train_mi_rng = np.random.default_rng(seed + int(gates["rng_offset"]["mi_train"]))
    test_mi_rng = np.random.default_rng(seed + int(gates["rng_offset"]["mi_test"]))
    train_cab, train_slot = _split_mi(
        c_tr, s_tr, k_tr, world.train_cabinets, gates, train_mi_rng
    )
    test_cab, test_slot = _split_mi(
        c_te, s_te, k_te, world.held_cabinets, gates, test_mi_rng
    )
    if world.mu.flags.writeable or world.sigma.flags.writeable or world.directions.flags.writeable:
        raise RuntimeError("frozen geometry was unlocked")

    return {
        "query": query_test,
        "query_train_accuracy": query_train["accuracy"],
        "alpha0": alpha0,
        "shuffle": shuffled,
        "cue_removed": removed,
        "constant": _score_constant(k_te),
        "step": step,
        "train_fraction": class_fraction(k_tr, n_laws),
        "test_fraction": class_fraction(k_te, n_laws),
        "mi_gap": {
            "train_cabinet": train_cab,
            "train_slot": train_slot,
            "test_cabinet": test_cab,
            "test_slot": test_slot,
        },
    }


def _public_score(row: dict) -> dict:
    return {
        "n": int(row["n"]),
        "correct": int(row["correct"]),
        "accuracy": float(row["accuracy"]),
        "wilson_low": None,
        "mean_margin": float(row["mean_margin"]),
        "margin_sum": float(row["margin_sum"]),
    }


def run_campaign(preregister: str) -> dict:
    path = Path(preregister)
    _check_preregister(path)
    gates = load_gates()
    z = float(gates["survive"]["wilson_z"])
    per_seed = {int(seed): run_seed(int(seed), gates) for seed in gates["seeds"]}
    names = ("query", "alpha0", "shuffle", "cue_removed", "constant", "step")
    pooled = {name: pool([per_seed[seed][name] for seed in per_seed], z) for name in names}
    if pooled["query"]["n"] != 2560:
        raise RuntimeError("pooled held-out count is not 5 * 512")

    seeds_for_judge = {}
    for seed, row in per_seed.items():
        seeds_for_judge[seed] = {
            "query_accuracy": row["query"]["accuracy"],
            "alpha0_accuracy": row["alpha0"]["accuracy"],
            "shuffle_accuracy": row["shuffle"]["accuracy"],
            "cue_removed_accuracy": row["cue_removed"]["accuracy"],
            "constant_accuracy": row["constant"]["accuracy"],
            "train_fraction": row["train_fraction"],
            "test_fraction": row["test_fraction"],
            "mi_gap": row["mi_gap"],
        }
    judged = judge(
        seeds_for_judge,
        {
            "query": pooled["query"],
            "alpha0": pooled["alpha0"],
            "shuffle": pooled["shuffle"],
            "cue_removed": pooled["cue_removed"],
        },
        gates,
    )
    published_seeds = {}
    for seed, row in per_seed.items():
        published_seeds[str(seed)] = {
            "query_cue_linear": _public_score(row["query"]),
            "query_train_accuracy": float(row["query_train_accuracy"]),
            "alpha0_linear": _public_score(row["alpha0"]),
            "shuffled_label_linear": _public_score(row["shuffle"]),
            "cue_removed_test": _public_score(row["cue_removed"]),
            "constant_prior": _public_score(row["constant"]),
            "step_delta_linear": _public_score(row["step"]),
            "train_fraction": row["train_fraction"],
            "test_fraction": row["test_fraction"],
            "mi_gap_bits": row["mi_gap"],
        }
        published_seeds[str(seed)]["query_cue_linear"]["wilson_low"] = wilson_low(
            row["query"]["correct"], row["query"]["n"], z
        )
    for name in names:
        pooled[name]["wilson_low"] = float(pooled[name]["wilson_low"])
    stamp = datetime.now(INDIANAPOLIS).isoformat(timespec="seconds")
    return {
        "campaign": "query-cue-inject",
        "gate_hash": EXPECTED_GATE_HASH,
        "generated_at_america_indianapolis": stamp,
        "chance": float(gates["chance"]),
        "alpha": float(gates["alpha"]),
        "seeds": [int(seed) for seed in gates["seeds"]],
        "verdict": judged["verdict"],
        "winner": judged["winner"],
        "is_general_model": judged["is_general_model"],
        "query_only_open_k": judged["query_only_open_k"],
        "step_counts_as_win": judged["step_counts_as_win"],
        "reading": judged["reading"],
        "void_reasons": judged["void_reasons"],
        "fail_reasons": judged["fail_reasons"],
        "pooled": {
            "query_cue_linear": pooled["query"],
            "alpha0_linear": pooled["alpha0"],
            "shuffled_label_linear": pooled["shuffle"],
            "cue_removed_test": pooled["cue_removed"],
            "constant_prior": pooled["constant"],
            "step_delta_linear": pooled["step"],
        },
        "per_seed": published_seeds,
        "package_source_sha256": _package_source_hash(),
        "git_head": _git_head(),
    }


def _package_source_hash() -> str:
    root = Path(__file__).resolve().parent
    digest = hashlib.sha256()
    for path in sorted(root.glob("*.py")):
        digest.update(path.name.encode())
        digest.update(b"\0")
        digest.update(path.read_bytes())
    return digest.hexdigest()


def _git_head() -> str | None:
    repo = Path(__file__).resolve().parents[2]
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=repo,
            text=True,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Planted query-cue chooser")
    parser.add_argument("--preregister", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    record = run_campaign(args.preregister)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
    query = record["pooled"]["query_cue_linear"]
    print(
        f"{record['verdict']} query_acc={query['accuracy']:.4f} "
        f"wilson_low={query['wilson_low']:.4f} margin={query['mean_margin']:.4f}"
    )


if __name__ == "__main__":
    main()
