#!/usr/bin/env python3
"""Recompute the motion-degree gates and rerun fresh seed 7.

A stored verdict string is not evidence. Counts are. A flat degree surface
must not pass, a mode bit must not be an arm, and a continuous MAE must not
be a pass.
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import numpy as np

from experiment_motion_degree_k import REPO_PREREGISTER, STORE_DOCS, run_seed
from imm.motion_degree import algebra_checks
from imm.motion_gates import ARM_SPEC, GATES, gate_hash, judge_campaign, open_gate_failures, read_preregister_hash

ROOT = Path(__file__).resolve().parents[1]


def _zero_margin(records: list[dict[str, object]], arm: str) -> None:
    for record in records:
        block = record["arms"][arm]  # type: ignore[index]
        block["margin_sum_micro"] = 0


def _copy_passing_counts(records: list[dict[str, object]], source: str, dest: str) -> None:
    for record in records:
        src = record["arms"][source]  # type: ignore[index]
        dst = record["arms"][dest]  # type: ignore[index]
        for key, value in src.items():
            if key in {"confusion", "pred_sha256", "score_sha256"}:
                continue
            dst[key] = copy.deepcopy(value)


def _perfect_shuffle(records: list[dict[str, object]], arm: str) -> None:
    for record in records:
        block = record["arms"][arm]  # type: ignore[index]
        block["iso_shuffle_correct"] = block["iso_n"]
        block["shuffle_correct"] = block["n"]


def synthetic_checks(records: list[dict[str, object]]) -> dict[str, bool]:
    flat_records = copy.deepcopy(records)
    for name in GATES["eligible"]:
        _zero_margin(flat_records, name)
    flat = judge_campaign(flat_records, mi_gap=0.0)
    flat_blocked = all(
        flat["arms"][name]["verdict"] == "FALSIFIED" and flat["arms"][name]["reason"] == "flat_margin"
        for name in GATES["eligible"]
    )

    tied = copy.deepcopy(records)
    _copy_passing_counts(tied, "discrete_rebuild", "scalar_degree_argmax")
    tied_judge = judge_campaign(tied, mi_gap=0.0)
    tie_can_pass = tied_judge["arms"]["scalar_degree_argmax"]["verdict"] == "SURVIVE"

    worse = copy.deepcopy(records)
    _copy_passing_counts(worse, "discrete_rebuild", "scalar_degree_argmax")
    for record in worse:
        block = record["arms"]["scalar_degree_argmax"]  # type: ignore[index]
        block["k_correct"] = int(round(0.2 * int(block["n"])))
    worse_judge = judge_campaign(worse, mi_gap=0.0)
    worse_blocked = (
        worse_judge["arms"]["scalar_degree_argmax"]["verdict"] == "FALSIFIED"
        and "worse_than_discrete" in worse_judge["arms"]["scalar_degree_argmax"]["failed_gates"].get("pooled", [])
    )

    leaked = copy.deepcopy(records)
    for record in leaked:
        block = record["arms"]["query_only"]  # type: ignore[index]
        block["k_correct"] = block["n"]
    leak_judge = judge_campaign(leaked, mi_gap=0.0)
    query_void = leak_judge["overall"] == "VOID"

    shuffle_records = copy.deepcopy(records)
    _perfect_shuffle(shuffle_records, "scalar_degree_argmax")
    shuffle_judge = judge_campaign(shuffle_records, mi_gap=0.0)
    shuffle_void = shuffle_judge["overall"] == "VOID"

    spec = ARM_SPEC["scalar_degree_argmax"]
    spec["contains_k"] = True
    try:
        stuffed = judge_campaign(copy.deepcopy(records), mi_gap=0.0)
        stuffed_void = stuffed["overall"] == "VOID"
    finally:
        spec["contains_k"] = False

    mode_absent = "mode_bits" not in ARM_SPEC and all("mode" not in str(row["observation"]) for row in ARM_SPEC.values())
    oracle_blocked = not bool(ARM_SPEC["oracle_rebuild"]["eligible"]) and bool(ARM_SPEC["oracle_rebuild"]["contains_k"])
    baseline_blocked = not bool(ARM_SPEC["discrete_rebuild"]["eligible"])
    eligible_clean = all(
        not ARM_SPEC[name]["contains_k"] and not ARM_SPEC[name]["query_only"] and "mode" not in str(ARM_SPEC[name]["observation"])
        for name in GATES["eligible"]
    )
    mae_not_a_gate = "degree_mae" not in open_gate_names()
    eye = np.eye(int(GATES["n_laws"]), dtype=np.float64)
    k = np.arange(int(GATES["n_laws"]), dtype=np.int64)
    probe = float((eye[k].argmax(1) == k).mean())
    return {
        "flat_margin_blocked": flat_blocked,
        "tie_with_discrete_can_survive": tie_can_pass,
        "worse_than_discrete_blocked": worse_blocked,
        "query_leak_void": query_void,
        "shuffled_isometry_void": shuffle_void,
        "stuffed_k_void": stuffed_void,
        "mode_bits_absent": mode_absent,
        "oracle_k_blocked": oracle_blocked,
        "baseline_not_eligible": baseline_blocked,
        "eligible_degree_only": eligible_clean,
        "mae_is_not_a_gate": mae_not_a_gate,
        "one_hot_probe_is_one": probe == 1.0,
    }


def open_gate_names() -> str:
    code = open_gate_failures.__code__
    return str(code.co_names) + str(code.co_consts)


def _seed_block(record: dict[str, object], arm: str) -> dict[str, object]:
    block = record["arms"][arm]  # type: ignore[index]
    if not isinstance(block, dict):
        raise TypeError("arm block missing")
    return block


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp", default=str(ROOT / "public" / "data" / "experiment_motion_degree_k.json"))
    parser.add_argument("--preregister", default=str(REPO_PREREGISTER))
    parser.add_argument("--out", default=str(ROOT / "public" / "data" / "verify_motion_degree_k.json"))
    parser.add_argument("--skip-rerun", action="store_true")
    args = parser.parse_args()
    payload = json.loads(Path(args.exp).read_text())
    live = gate_hash()
    recorded = read_preregister_hash(Path(args.preregister).read_text())
    store_pre = STORE_DOCS / "motion-degree-k-preregister.md"
    store_hash = read_preregister_hash(store_pre.read_text()) if store_pre.is_file() else None
    algebra_checks(GATES)
    recomputed = judge_campaign(payload["seeds"], mi_gap=float(payload["mi_gap"]))
    stored = payload["judgment"]
    mismatches: list[str] = []
    if stored.get("overall") != recomputed["overall"] or stored.get("winner") != recomputed["winner"]:
        mismatches.append("judgment overall/winner")
    for name in ARM_SPEC:
        if stored["arms"][name]["verdict"] != recomputed["arms"][name]["verdict"]:
            mismatches.append(f"verdict {name}")
        if abs(float(stored["arms"][name]["pooled"]["k"]) - float(recomputed["arms"][name]["pooled"]["k"])) > 1e-12:
            mismatches.append(f"k {name}")
    if recorded != live or store_hash != live:
        mismatches.append("gate hash")
    if payload.get("gate_hash") != live:
        mismatches.append("payload hash")
    fresh_id = int(GATES["fresh_seed"])
    stored_fresh = next(record for record in payload["seeds"] if int(record["seed"]) == fresh_id)
    if not args.skip_rerun:
        rerun = run_seed(fresh_id)
        for name in ARM_SPEC:
            old = _seed_block(stored_fresh, name)
            new = _seed_block(rerun, name)
            if int(old["k_correct"]) != int(new["k_correct"]) or int(old["margin_sum_micro"]) != int(new["margin_sum_micro"]):
                mismatches.append(f"fresh rerun {name}")
            if old["score_sha256"] != new["score_sha256"]:
                mismatches.append(f"fresh score {name}")
    else:
        rerun = None
    checks = synthetic_checks(payload["seeds"])
    failed_checks = [name for name, ok in checks.items() if not ok]
    query_k = float(recomputed["query_k"])
    if query_k > float(GATES["query_k_max"]):
        mismatches.append("query-only above chance")
    eligible_fail = all(recomputed["arms"][name]["verdict"] == "FALSIFIED" for name in GATES["eligible"])
    result = {
        "verify": "VERIFIED" if not mismatches and not failed_checks else "FAIL",
        "gate_hash": live,
        "overall": recomputed["overall"],
        "winner": recomputed["winner"],
        "voids": recomputed["voids"],
        "mismatches": mismatches,
        "failed_checks": failed_checks,
        "checks": checks,
        "eligible_all_falsified": eligible_fail,
        "query_k": query_k,
        "baseline_k": recomputed["baseline_k"],
        "soft_surface_flat": recomputed["soft_surface_flat"],
        "mae_is_a_pass": False,
        "mode_bits_arm": "mode_bits" in ARM_SPEC,
        "fresh_rerun": rerun is not None,
    }
    Path(args.out).write_text(json.dumps(result, indent=2) + "\n")
    numbers_path = STORE_DOCS / "motion-degree-k-numbers.json"
    if numbers_path.is_file():
        numbers = json.loads(numbers_path.read_text())
        numbers["verify"] = result["verify"]
        numbers["verify_checks"] = checks
        numbers_path.write_text(json.dumps(numbers, indent=2) + "\n")
    if result["verify"] != "VERIFIED":
        raise SystemExit(json.dumps(result, indent=2))
    print(json.dumps({"verify": result["verify"], "overall": result["overall"], "winner": result["winner"]}))


if __name__ == "__main__":
    main()
