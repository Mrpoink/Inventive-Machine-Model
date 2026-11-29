#!/usr/bin/env python3
"""Recompute the geometry-cue gates and rerun blind seed 2.

A stored verdict string is not evidence. Counts are. Flat scores must not
pass, banned channels must not be eligible, and a frozen-bank edit must void
the run.
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import numpy as np

from experiment_geometry_cue_law_scorer import REPO_PREREGISTER, run_seed
from imm.geometry_cue import algebra_checks
from imm.geometry_gates import ARM_SPEC, GATES, gate_hash, judge_campaign, read_preregister_hash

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


def synthetic_checks(records: list[dict[str, object]]) -> dict[str, bool]:
    flat_records = copy.deepcopy(records)
    _zero_margin(flat_records, "law_scorer")
    flat = judge_campaign(flat_records, mi_gap=0.0)
    flat_blocked = flat["arms"]["law_scorer"]["verdict"] == "FALSIFIED" and flat["arms"]["law_scorer"]["reason"] == "flat_margin"
    argmax_row = flat["arms"]["law_prototypes_argmax"]
    softmax_row = flat["arms"]["law_prototypes_softmax"]
    if float(argmax_row["pooled"]["margin"]) < float(GATES["margin_floors"]["neg_sqdist"]):
        proto_same = (
            argmax_row["verdict"] == "FALSIFIED"
            and softmax_row["verdict"] == "FALSIFIED"
            and argmax_row["reason"] == "flat_margin"
            and softmax_row["reason"] == "flat_margin"
        )
    else:
        proto_same = True

    chance_records = copy.deepcopy(records)
    for record in chance_records:
        block = record["arms"]["multi_view_orbit"]
        block["iso_correct"] = int(round(0.33 * int(block["iso_n"])))
        block["k_correct"] = int(round(0.33 * int(block["n"])))
    chance = judge_campaign(chance_records, mi_gap=0.0)
    chance_blocked = chance["arms"]["multi_view_orbit"]["verdict"] != "SURVIVE"

    leak_records = copy.deepcopy(records)
    _perfect_shuffle(leak_records, "multi_view_orbit")
    leaked = judge_campaign(leak_records, mi_gap=0.0)
    shuffle_void = leaked["overall"] == "VOID"

    spec = ARM_SPEC["law_scorer"]
    spec["contains_k"] = True
    try:
        stuffed = judge_campaign(copy.deepcopy(records), mi_gap=0.0)
        stuffed_void = stuffed["overall"] == "VOID"
    finally:
        spec["contains_k"] = False

    mode_blocked = not bool(ARM_SPEC["mode_bits"]["eligible"]) and bool(ARM_SPEC["mode_bits"]["contains_k"])
    oracle_blocked = not bool(ARM_SPEC["oracle_rebuild"]["eligible"]) and bool(ARM_SPEC["oracle_rebuild"]["contains_k"])
    eligible_clean = all(
        not ARM_SPEC[name]["contains_k"] and not ARM_SPEC[name]["query_only"] and ARM_SPEC[name]["observation"] != "x"
        for name in GATES["eligible"]
    )
    point_not_eligible = not bool(ARM_SPEC["point_invariant"]["eligible"])
    eye = np.eye(int(GATES["n_laws"]), dtype=np.float64)
    k = np.arange(int(GATES["n_laws"]), dtype=np.int64)
    probe = float((eye[k].argmax(1) == k).mean())
    return {
        "flat_margin_blocked": flat_blocked,
        "prototype_picks_share_a_reason_under_flat_test": proto_same,
        "chance_isometry_blocked": chance_blocked,
        "shuffled_isometry_void": shuffle_void,
        "stuffed_k_void": stuffed_void,
        "mode_bits_blocked": mode_blocked,
        "oracle_k_blocked": oracle_blocked,
        "eligible_geometry_only": eligible_clean,
        "point_control_not_eligible": point_not_eligible,
        "one_hot_probe_is_one": probe == 1.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp", default=str(ROOT / "public" / "data" / "experiment_geometry_cue_law_scorer.json"))
    parser.add_argument("--preregister", default=str(REPO_PREREGISTER))
    parser.add_argument("--out", default=str(ROOT / "public" / "data" / "verify_geometry_cue_law_scorer.json"))
    parser.add_argument("--media-dir", default=str(ROOT / "public" / "data" / "geometry_cue_media"))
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
    if stored.get("scorer_separates") != recomputed["scorer_separates"]:
        mismatches.append("scorer_separates")
    for name, row in recomputed["arms"].items():
        old = stored.get("arms", {}).get(name, {})
        if old.get("verdict") != row["verdict"] or old.get("reason") != row["reason"]:
            mismatches.append(name)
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
    if abs(float(GATES["chance"]) - 0.2) > 1e-12:
        hard_fails.append("chance")
    if any(int(record["seed"]) == int(GATES["debug_seed_excluded"]) for record in payload["seeds"]):
        hard_fails.append("debug_seed")
    matrices = payload.get("mean_matrices", {})
    point = np.asarray(matrices.get("point_scorer"), dtype=np.float64)
    if point.shape != (5, 5) or not np.all(point == 0.0):
        hard_fails.append("point_surface")
    sequence = np.asarray(matrices.get("law_scorer"), dtype=np.float64)
    if sequence.shape != (5, 5):
        hard_fails.append("sequence_surface")
    elif stored.get("scorer_separates") and float(np.mean(np.diag(sequence))) < 0.90:
        hard_fails.append("sequence_diagonal")
    media = Path(args.media_dir)
    for name in (
        "geometry-cue-law-score-matrix.png",
        "geometry-cue-law-score-vs-slot.png",
        "geometry-cue-prototype-score-matrix.png",
    ):
        path = media / name
        if not path.is_file() or path.stat().st_size < 1000:
            hard_fails.append("plot:" + name)
    soft = payload["seeds"][0]["arms"]["law_prototypes_softmax"]["score_sha256"]
    hard = payload["seeds"][0]["arms"]["law_prototypes_argmax"]["score_sha256"]
    if soft != hard:
        hard_fails.append("prototype_score_hash")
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
    print(json.dumps({"verdict": verdict, "hard_fails": hard_fails, "overall": recomputed["overall"], "winner": recomputed["winner"]}, indent=2))
    if hard_fails:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
