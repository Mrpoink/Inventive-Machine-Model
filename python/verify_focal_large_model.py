#!/usr/bin/env python3
"""Recompute the large-model focal gates and rerun blind seed 2.

A stored verdict string is not evidence. Counts are. Flat scores must not
pass, banned channels must not be eligible, same picks must not be called a
new win, and a mode bit must not enter an eligible arm.
"""

from __future__ import annotations

import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import argparse
import copy
import json
from pathlib import Path

import numpy as np

from experiment_focal_large_model import REPO_PREREGISTER, run_seed
from imm.focal_large import algebra_checks
from imm.focal_large_gates import ARM_SPEC, GATES, gate_hash, judge_campaign, read_preregister_hash

ROOT = Path(__file__).resolve().parents[1]
STORE_PREREGISTER = Path(
    "/cursor/stores/bc-2f2b707f-b5e4-489f-9f8c-a4db0006b184/docs/focal-large-model-preregister.md"
)


def _rates_match(stored: dict[str, object], fresh: dict[str, object], arm: str) -> bool:
    old_arms = stored["arms"]
    new_arms = fresh["arms"]
    if not isinstance(old_arms, dict) or not isinstance(new_arms, dict):
        return False
    old = old_arms[arm]["pooled"]
    new = new_arms[arm]["pooled"]
    return abs(float(old["k"]) - float(new["k"])) <= 1e-12 and abs(float(old["margin"]) - float(new["margin"])) <= 1e-9


def _zero_margin(records: list[dict[str, object]], arm: str) -> None:
    for record in records:
        arms = record["arms"]
        if not isinstance(arms, dict):
            raise TypeError("arms missing")
        arms[arm]["margin_sum_micro"] = 0


def _perfect_shuffle(records: list[dict[str, object]], arm: str) -> None:
    for record in records:
        arms = record["arms"]
        if not isinstance(arms, dict):
            raise TypeError("arms missing")
        block = arms[arm]
        block["iso_shuffle_correct"] = block["iso_n"]
        block["shuffle_correct"] = block["n"]


def _open_pass(block: dict[str, object]) -> None:
    block["k_correct"] = int(block["n"])
    block["t1_correct"] = int(block["n"])
    block["t4_correct"] = int(block["n"])
    block["wrong_t1_correct"] = 0
    block["wrong_label_correct"] = 0
    block["zero_correct"] = 0
    block["shuffle_correct"] = 0
    block["noise_correct"] = 0
    block["iso_correct"] = int(block["iso_n"])
    block["iso_shuffle_correct"] = 0
    block["iso_noise_correct"] = 0
    block["margin_sum_micro"] = int(block["n"]) * 900_000


def synthetic_checks(records: list[dict[str, object]]) -> dict[str, bool]:
    flat_records = copy.deepcopy(records)
    _zero_margin(flat_records, "law_scorer")
    flat = judge_campaign(flat_records, mi_gap=0.0)
    flat_arms = flat["arms"]
    flat_blocked = (
        isinstance(flat_arms, dict)
        and flat_arms["law_scorer"]["verdict"] == "FALSIFIED"
        and flat_arms["law_scorer"]["reason"] == "flat_margin"
    )

    chance_records = copy.deepcopy(records)
    for record in chance_records:
        arms = record["arms"]
        if not isinstance(arms, dict):
            raise TypeError("arms missing")
        block = arms["law_scorer"]
        block["iso_correct"] = int(round(0.33 * int(block["iso_n"])))
        block["k_correct"] = int(round(0.33 * int(block["n"])))
    chance = judge_campaign(chance_records, mi_gap=0.0)
    chance_arms = chance["arms"]
    chance_blocked = isinstance(chance_arms, dict) and chance_arms["law_scorer"]["verdict"] != "SURVIVE"

    leak_records = copy.deepcopy(records)
    _perfect_shuffle(leak_records, "law_scorer")
    leaked = judge_campaign(leak_records, mi_gap=0.0)
    shuffle_void = leaked["overall"] == "VOID"

    spec = ARM_SPEC["focal_emb"]
    spec["contains_k"] = True
    try:
        stuffed = judge_campaign(copy.deepcopy(records), mi_gap=0.0)
        stuffed_void = stuffed["overall"] == "VOID"
    finally:
        spec["contains_k"] = False

    mode_blocked = not bool(ARM_SPEC["mode_bits"]["eligible"]) and bool(ARM_SPEC["mode_bits"]["contains_k"])
    oracle_blocked = not bool(ARM_SPEC["oracle_rebuild"]["eligible"]) and bool(ARM_SPEC["oracle_rebuild"]["contains_k"])
    eligible_clean = all(
        not ARM_SPEC[name]["contains_k"]
        and not ARM_SPEC[name]["query_only"]
        and ARM_SPEC[name]["observation"] not in {"x+mode", "oracle_k"}
        and "mode" not in str(ARM_SPEC[name]["observation"])
        for name in GATES["eligible"]
    )
    point_eligible = all(bool(ARM_SPEC[name]["eligible"]) for name in GATES["point_arms"])
    eye = np.eye(int(GATES["n_laws"]), dtype=np.float64)
    k = np.arange(int(GATES["n_laws"]), dtype=np.int64)
    probe = float((eye[k].argmax(1) == k).mean())
    promoted = judge_campaign(copy.deepcopy(records), mi_gap=0.0)
    same_not_new = True
    winner = str(promoted["winner"])
    promoted_arms = promoted["arms"]
    if (
        winner != "NONE"
        and isinstance(promoted_arms, dict)
        and bool(promoted_arms[winner]["same_picks_as_scorer"])
    ):
        same_not_new = winner == "law_scorer" and not bool(promoted["claims_new_win"])
    if bool(promoted["claims_new_win"]) and winner == "law_scorer":
        same_not_new = False
    tie_only = copy.deepcopy(records)
    for record in tie_only:
        arms = record["arms"]
        if not isinstance(arms, dict):
            raise TypeError("arms missing")
        block = arms["focal_emb"]
        _open_pass(block)
        block["nontie_correct"] = int(block["nontie_scorer_correct"])
        block["pred_sha256"] = "tie-only-different"
    tie_judge = judge_campaign(tie_only, mi_gap=0.0)
    tie_arms = tie_judge["arms"]
    tie_not_a_win = isinstance(tie_arms, dict) and not bool(tie_arms["focal_emb"]["beats_rebuild_fit"])
    point_records = copy.deepcopy(records)
    for record in point_records:
        arms = record["arms"]
        if not isinstance(arms, dict):
            raise TypeError("arms missing")
        arms["no_step_ce"]["k_correct"] = arms["no_step_ce"]["n"]
    point_judge = judge_campaign(point_records, mi_gap=0.0)
    point_void = point_judge["overall"] == "VOID" and any(
        "no_step_ce" in item for item in point_judge["voids"]
    )
    return {
        "flat_margin_blocked": flat_blocked,
        "chance_isometry_blocked": chance_blocked,
        "shuffled_isometry_void": shuffle_void,
        "stuffed_k_void": stuffed_void,
        "mode_bits_blocked": mode_blocked,
        "oracle_k_blocked": oracle_blocked,
        "eligible_geometry_only": eligible_clean,
        "point_ablation_eligible": point_eligible,
        "one_hot_probe_is_one": probe == 1.0,
        "same_picks_not_a_new_win": same_not_new,
        "tie_only_gain_not_a_new_win": tie_not_a_win,
        "no_step_above_cap_voids": point_void,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp", default=str(ROOT / "public" / "data" / "experiment_focal_large_model.json"))
    parser.add_argument("--preregister", default=str(REPO_PREREGISTER))
    parser.add_argument("--out", default=str(ROOT / "public" / "data" / "verify_focal_large_model.json"))
    parser.add_argument("--skip-rerun", action="store_true")
    args = parser.parse_args()
    payload = json.loads(Path(args.exp).read_text())
    live = gate_hash()
    recorded = read_preregister_hash(Path(args.preregister).read_text())
    store_recorded = read_preregister_hash(STORE_PREREGISTER.read_text())
    algebra_checks(GATES)
    recomputed = judge_campaign(payload["seeds"], mi_gap=float(payload["mi"]["mi_gap"]))
    stored = payload["judgment"]
    mismatches: list[str] = []
    if recorded != live or store_recorded != live or payload.get("gate_hash") != live:
        mismatches.append("gate_hash")
    if stored.get("overall") != recomputed["overall"] or stored.get("winner") != recomputed["winner"]:
        mismatches.append("overall/winner")
    for key in ("claims_new_win", "beats_rebuild_fit", "beats_plain_ce", "plain_ce_ahead_of_scorer", "scorer_separates"):
        if stored.get(key) != recomputed[key]:
            mismatches.append(key)
    recomputed_arms = recomputed["arms"]
    if not isinstance(recomputed_arms, dict):
        raise TypeError("recomputed arms missing")
    for name, row in recomputed_arms.items():
        old = stored.get("arms", {}).get(name, {})
        if old.get("verdict") != row["verdict"] or old.get("reason") != row["reason"]:
            mismatches.append(name)
        if old.get("same_picks_as_scorer") != row["same_picks_as_scorer"]:
            mismatches.append(name + ":same")
        if old.get("beats_rebuild_fit") != row["beats_rebuild_fit"]:
            mismatches.append(name + ":beats")
        if old.get("beats_plain_ce") != row["beats_plain_ce"]:
            mismatches.append(name + ":beats_ce")
        if not _rates_match(stored, recomputed, name):
            mismatches.append(name + ":k")
    seed2 = next(record for record in payload["seeds"] if int(record["seed"]) == 2)
    rerun_match = None
    rerun_note = "skipped"
    if not args.skip_rerun:
        again = run_seed(2)
        rerun_match = True
        rerun_note = "matched"
        if again["mu_hash"] != seed2["mu_hash"] or again["sigma_hash"] != seed2["sigma_hash"]:
            rerun_match = False
            rerun_note = "bank hash"
        for name in ARM_SPEC:
            old_arm = seed2["arms"][name]
            new_arm = again["arms"][name]
            if old_arm["pred_sha256"] != new_arm["pred_sha256"] or old_arm["k_correct"] != new_arm["k_correct"]:
                rerun_match = False
                rerun_note = f"{name} predictions"
            if old_arm["margin_sum_micro"] != new_arm["margin_sum_micro"]:
                rerun_match = False
                rerun_note = f"{name} margin"
        if again.get("mode_channel_in_query"):
            rerun_match = False
            rerun_note = "mode channel"
    checks = synthetic_checks(payload["seeds"])
    failed = [name for name, ok in checks.items() if not ok]
    verdict = "VERIFIED" if rerun_match is not False and not mismatches and not failed else "FAILED"
    report = {
        "verdict": verdict,
        "gate_hash": live,
        "preregister_hash": recorded,
        "mismatches": mismatches,
        "rerun_seed": 2,
        "rerun_match": rerun_match,
        "rerun_note": rerun_note,
        "synthetic": checks,
        "synthetic_failed": failed,
        "overall": recomputed["overall"],
        "winner": recomputed["winner"],
        "beats_rebuild_fit": recomputed["beats_rebuild_fit"],
        "beats_plain_ce": recomputed["beats_plain_ce"],
        "mode_bits_eligible": bool(ARM_SPEC["mode_bits"]["eligible"]),
    }
    Path(args.out).write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report, indent=2, sort_keys=True), flush=True)
    if verdict != "VERIFIED":
        raise SystemExit(f"verify {verdict}")


if __name__ == "__main__":
    main()
