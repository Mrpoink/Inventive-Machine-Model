#!/usr/bin/env python3
"""Recompute the clean-step hardness gates and rerun blind seed 2.

A stored verdict string is not evidence. Counts are. Flat scores must not
pass, banned channels must not be eligible, same picks must not be called a
new win, and a frozen-bank edit must void the run.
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

from experiment_hard_clean import REPO_PREREGISTER, run_seed
from imm.hard_clean import algebra_checks
from imm.hard_clean_gates import ARM_SPEC, GATES, gate_hash, judge_campaign, read_preregister_hash

ROOT = Path(__file__).resolve().parents[1]


def _rates_match(stored: dict[str, object], fresh: dict[str, object], arm: str) -> bool:
    old = stored["arms"][arm]["pooled"]  # type: ignore[index]
    new = fresh["arms"][arm]["pooled"]  # type: ignore[index]
    return abs(float(old["k"]) - float(new["k"])) <= 1e-12 and abs(float(old["margin"]) - float(new["margin"])) <= 1e-9


def _zero_margin(records: list[dict[str, object]], arm: str) -> None:
    for record in records:
        record["arms"][arm]["margin_sum_micro"] = 0  # type: ignore[index]


def _perfect_shuffle(records: list[dict[str, object]], arm: str) -> None:
    for record in records:
        block = record["arms"][arm]  # type: ignore[index]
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
    flat_blocked = flat["arms"]["law_scorer"]["verdict"] == "FALSIFIED" and flat["arms"]["law_scorer"]["reason"] == "flat_margin"

    chance_records = copy.deepcopy(records)
    for record in chance_records:
        block = record["arms"]["law_scorer"]
        block["iso_correct"] = int(round(0.33 * int(block["iso_n"])))
        block["k_correct"] = int(round(0.33 * int(block["n"])))
    chance = judge_campaign(chance_records, mi_gap=0.0)
    chance_blocked = chance["arms"]["law_scorer"]["verdict"] != "SURVIVE"

    leak_records = copy.deepcopy(records)
    _perfect_shuffle(leak_records, "law_scorer")
    leaked = judge_campaign(leak_records, mi_gap=0.0)
    shuffle_void = leaked["overall"] == "VOID"

    spec = ARM_SPEC["hard_mine"]
    spec["contains_k"] = True
    try:
        stuffed = judge_campaign(copy.deepcopy(records), mi_gap=0.0)
        stuffed_void = stuffed["overall"] == "VOID"
    finally:
        spec["contains_k"] = False

    mode_blocked = not bool(ARM_SPEC["mode_bits"]["eligible"]) and bool(ARM_SPEC["mode_bits"]["contains_k"])
    oracle_blocked = not bool(ARM_SPEC["oracle_rebuild"]["eligible"]) and bool(ARM_SPEC["oracle_rebuild"]["contains_k"])
    noise_banned = not bool(GATES["train_input_noise"])
    eligible_clean = all(
        not ARM_SPEC[name]["contains_k"]
        and not ARM_SPEC[name]["query_only"]
        and ARM_SPEC[name]["observation"] not in {"x+mode", "oracle_k", "x"}
        and "mode" not in str(ARM_SPEC[name]["observation"])
        and "noise" not in str(ARM_SPEC[name]["observation"])
        for name in GATES["eligible"]
    )
    point_eligible = all(bool(ARM_SPEC[name]["eligible"]) for name in GATES["point_arms"])
    eye = np.eye(int(GATES["n_laws"]), dtype=np.float64)
    k = np.arange(int(GATES["n_laws"]), dtype=np.int64)
    probe = float((eye[k].argmax(1) == k).mean())
    promoted = judge_campaign(copy.deepcopy(records), mi_gap=0.0)
    same_not_new = True
    winner = str(promoted["winner"])
    if winner != "NONE" and bool(promoted["arms"][winner]["same_picks_as_scorer"]):
        same_not_new = winner == "law_scorer" and not bool(promoted["claims_new_win"])
    if bool(promoted["claims_new_win"]) and winner == "law_scorer":
        same_not_new = False
    tie_only = copy.deepcopy(records)
    for record in tie_only:
        block = record["arms"]["hard_mine"]
        _open_pass(block)
        block["nontie_correct"] = int(block["nontie_scorer_correct"])
        block["pred_sha256"] = "tie-only-different"
    tie_judge = judge_campaign(tie_only, mi_gap=0.0)
    tie_not_a_win = not bool(tie_judge["arms"]["hard_mine"]["beats_rebuild_fit"])
    point_records = copy.deepcopy(records)
    for record in point_records:
        record["arms"]["no_step_ce"]["k_correct"] = record["arms"]["no_step_ce"]["n"]
    point_judge = judge_campaign(point_records, mi_gap=0.0)
    point_void = point_judge["overall"] == "VOID" and any("no_step_ce" in item for item in point_judge["voids"])
    return {
        "flat_margin_blocked": flat_blocked,
        "chance_isometry_blocked": chance_blocked,
        "shuffled_isometry_void": shuffle_void,
        "stuffed_k_void": stuffed_void,
        "mode_bits_blocked": mode_blocked,
        "oracle_k_blocked": oracle_blocked,
        "train_input_noise_banned": noise_banned,
        "eligible_geometry_only": eligible_clean,
        "point_ablation_eligible": point_eligible,
        "one_hot_probe_is_one": probe == 1.0,
        "same_picks_not_a_new_win": same_not_new,
        "tie_only_gain_not_a_new_win": tie_not_a_win,
        "no_step_above_cap_voids": point_void,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp", default=str(ROOT / "public" / "data" / "experiment_hard_clean.json"))
    parser.add_argument("--preregister", default=str(REPO_PREREGISTER))
    parser.add_argument("--out", default=str(ROOT / "public" / "data" / "verify_hard_clean.json"))
    parser.add_argument("--media-dir", default=str(ROOT / "public" / "data" / "hard_clean_media"))
    parser.add_argument("--skip-rerun", action="store_true")
    args = parser.parse_args()
    payload = json.loads(Path(args.exp).read_text())
    live = gate_hash()
    recorded = read_preregister_hash(Path(args.preregister).read_text())
    algebra_checks(GATES)
    recomputed = judge_campaign(payload["seeds"], mi_gap=float(payload["mi_gap"]))
    stored = payload["judgment"]
    mismatches: list[str] = []
    if stored.get("overall") != recomputed["overall"] or stored.get("winner") != recomputed["winner"]:
        mismatches.append("overall/winner")
    for key in (
        "claims_new_win",
        "beats_rebuild_fit",
        "beats_plain_ce",
        "beats_focal",
        "plain_ce_ahead_of_scorer",
        "scorer_separates",
    ):
        if stored.get(key) != recomputed[key]:
            mismatches.append(key)
    for name, row in recomputed["arms"].items():
        old = stored.get("arms", {}).get(name, {})
        if old.get("verdict") != row["verdict"] or old.get("reason") != row["reason"]:
            mismatches.append(name)
        if old.get("same_picks_as_scorer") != row["same_picks_as_scorer"]:
            mismatches.append(name + ":same")
        if old.get("same_picks_as_plain_ce") != row["same_picks_as_plain_ce"]:
            mismatches.append(name + ":same_ce")
        if old.get("beats_rebuild_fit") != row["beats_rebuild_fit"]:
            mismatches.append(name + ":beats")
        if old.get("beats_plain_ce") != row["beats_plain_ce"]:
            mismatches.append(name + ":beats_ce")
        if old.get("beats_focal") != row["beats_focal"]:
            mismatches.append(name + ":beats_focal")
        if not _rates_match(stored, recomputed, name):
            mismatches.append(name + ":k")
    seed2 = next(record for record in payload["seeds"] if int(record["seed"]) == 2)
    rerun_match = None
    rerun_note = "skipped"
    if not args.skip_rerun:
        again = run_seed(2)
        rerun_match = True
        rerun_note = "pred hashes"
        if again["mu_hash"] != seed2["mu_hash"] or again["decode_correct"] != seed2["decode_correct"]:
            rerun_match = False
            rerun_note = "world"
        for name, arm in again["arms"].items():
            if arm["pred_sha256"] != seed2["arms"][name]["pred_sha256"]:
                rerun_match = False
                rerun_note = name
                break
            if arm["score_sha256"] != seed2["arms"][name]["score_sha256"]:
                rerun_match = False
                rerun_note = name + ":score"
                break
    tampered = copy.deepcopy(payload["seeds"])
    tampered[0]["mu_hash_after"] = "tampered"
    tamper_judge = judge_campaign(tampered, mi_gap=float(payload["mi_gap"]))
    checks = synthetic_checks(payload["seeds"])
    hard_fails: list[str] = []
    if recorded != live or payload.get("gate_hash") != live:
        hard_fails.append("gate_hash")
    if mismatches:
        hard_fails.append("recompute")
    if rerun_match is False:
        hard_fails.append("blind_rerun")
    if tamper_judge["overall"] != "VOID":
        hard_fails.append("frozen_tamper")
    if not all(checks.values()):
        hard_fails.append("synthetic")
    if payload.get("query_only_open_k") != "FAIL" or stored.get("query_only_open_k") != "FAIL":
        hard_fails.append("query_only_claim")
    if payload.get("is_general_model") or stored.get("is_general_model"):
        hard_fails.append("general_model_claim")
    if abs(float(GATES["chance"]) - 0.2) > 1e-12:
        hard_fails.append("chance")
    if bool(GATES["train_input_noise"]):
        hard_fails.append("train_input_noise")
    if any(int(record["seed"]) == int(GATES["debug_seed_excluded"]) for record in payload["seeds"]):
        hard_fails.append("debug_seed")
    for name in GATES["eligible"]:
        observation = str(ARM_SPEC[name]["observation"])
        if observation in {"x+mode", "oracle_k"} or "mode" in observation or "noise" in observation or ARM_SPEC[name]["contains_k"]:
            hard_fails.append("eligible_mode:" + name)
    if ARM_SPEC["mode_bits"]["eligible"]:
        hard_fails.append("mode_bits_eligible")
    if bool(recomputed["claims_new_win"]):
        winner = str(recomputed["winner"])
        if winner not in recomputed["arms"] or not bool(recomputed["arms"][winner]["beats_rebuild_fit"]):
            hard_fails.append("new_win_without_a_beater")
        for name in GATES["attempt_arms"]:
            row = recomputed["arms"][name]
            if not row["beats_rebuild_fit"]:
                continue
            scorer = recomputed["arms"]["law_scorer"]["pooled"]
            if float(row["pooled"]["k"]) <= float(scorer["k"]) or float(row["pooled"]["nontie_k"]) <= float(scorer["nontie_k"]):
                hard_fails.append("beater_not_ahead:" + name)
            if row["same_picks_as_scorer"]:
                hard_fails.append("same_picks_called_new:" + name)
    else:
        winner = str(recomputed["winner"])
        if winner != "NONE" and winner != "law_scorer" and bool(recomputed["arms"][winner].get("beats_rebuild_fit")):
            hard_fails.append("beater_not_claimed")
    if winner != "NONE" and bool(recomputed["arms"][winner]["same_picks_as_scorer"]) and bool(recomputed["claims_new_win"]):
        hard_fails.append("same_picks_called_new")
    matrices = payload.get("mean_matrices", {})
    point = np.asarray(matrices.get("no_step_ce"), dtype=np.float64)
    if point.shape != (5, 5):
        hard_fails.append("point_surface")
    sequence = np.asarray(matrices.get("law_scorer"), dtype=np.float64)
    if sequence.shape != (5, 5):
        hard_fails.append("sequence_surface")
    elif stored.get("scorer_separates") and float(np.mean(np.diag(sequence))) < 0.90:
        hard_fails.append("sequence_diagonal")
    media = Path(args.media_dir)
    for name in (
        "hard-clean-score-matrix.png",
        "hard-clean-one-frame.png",
    ):
        path = media / name
        if not path.is_file() or path.stat().st_size < 1000:
            hard_fails.append("plot:" + name)
    verdict = "VERIFIED" if not hard_fails else "NOT_VERIFIED"
    out = {
        "verdict": verdict,
        "hard_fails": hard_fails,
        "mismatches": mismatches,
        "gate_hash_live": live,
        "gate_hash_preregister": recorded,
        "gate_hash_json": payload.get("gate_hash"),
        "recomputed_overall": recomputed["overall"],
        "recomputed_winner": recomputed["winner"],
        "recomputed_claims_new_win": recomputed["claims_new_win"],
        "recomputed_beats_rebuild_fit": recomputed["beats_rebuild_fit"],
        "recomputed_beats_plain_ce": recomputed["beats_plain_ce"],
        "recomputed_beats_focal": recomputed["beats_focal"],
        "recomputed_voids": recomputed["voids"],
        "scorer_separates": recomputed["scorer_separates"],
        "synthetic": checks,
        "frozen_tamper_overall": tamper_judge["overall"],
        "blind_seed2_match": rerun_match,
        "blind_seed2_note": rerun_note,
        "query_only_open_k": "FAIL",
        "is_general_model": False,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2) + "\n")
    store_docs = Path("/cursor/stores/bc-2f2b707f-b5e4-489f-9f8c-a4db0006b184/docs")
    if store_docs.is_dir():
        (store_docs / "hard-clean-verify.json").write_text(json.dumps(out, indent=2) + "\n")
    print(
        json.dumps(
            {
                "verdict": verdict,
                "hard_fails": hard_fails,
                "overall": recomputed["overall"],
                "winner": recomputed["winner"],
                "synthetic": checks,
                "blind_seed2_match": rerun_match,
                "blind_seed2_note": rerun_note,
            },
            indent=2,
        )
    )
    if hard_fails:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
