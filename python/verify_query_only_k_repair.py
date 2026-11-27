#!/usr/bin/env python3
"""Recompute the query-only k gates and rerun blind seed 2.

A stored verdict string is not evidence. Counts are. The synthetic arm proves
the judge can return PASS, and that chance-level isometries cannot.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from experiment_query_only_k_repair import (
    ARM_SPEC,
    GATES,
    ROOT,
    eligible_pass,
    gate_hash,
    judge_campaign,
    read_preregister_hash,
    run_seed,
)

PASSING = {
    "k": 0.82,
    "t1": 0.80,
    "t4": 0.72,
    "wrong_law_t1": 0.04,
    "wrong_label": 0.05,
    "zero_k": 0.20,
    "shuffle_k": 0.21,
    "noise_k": 0.19,
    "train_label": 0.22,
    "within_iso": 0.75,
    "within_iso_shuffle": 0.22,
    "within_iso_noise": 0.24,
    "class_balanced": 0.80,
    "class_balanced_shuffle": 0.34,
    "class_balanced_noise": 0.33,
}


def _spec_attempt() -> dict[str, object]:
    return dict(ARM_SPEC["invariant_symmetry"])


def synthetic_checks() -> dict[str, bool]:
    spec = _spec_attempt()
    can_pass = eligible_pass(PASSING, PASSING, PASSING, 0.25, 0.25, 0.25, spec)
    chance_iso = dict(PASSING)
    chance_iso["within_iso"] = 0.33
    iso_blocked = not eligible_pass(chance_iso, chance_iso, chance_iso, 0.25, 0.25, 0.25, spec)
    shuffled = dict(PASSING)
    shuffled["within_iso_shuffle"] = 0.70
    shuffle_blocked = not eligible_pass(shuffled, PASSING, PASSING, 0.25, 0.25, 0.25, spec)
    mode_spec = dict(ARM_SPEC["mode_bits"])
    mode_blocked = not eligible_pass(PASSING, PASSING, PASSING, 0.25, 0.25, 0.25, mode_spec)
    leaked = dict(spec)
    leaked["contains_k"] = True
    leak_blocked = not eligible_pass(PASSING, PASSING, PASSING, 0.25, 0.25, 0.25, leaked)
    eye = np.eye(int(GATES["n_laws"]), dtype=np.float32)
    k = np.array([0, 1, 2, 3, 4], dtype=np.int64)
    probe = float((eye[k].argmax(1) == k).mean())
    return {
        "synthetic_pass_fires": can_pass,
        "chance_isometry_blocked": iso_blocked,
        "shuffled_isometry_blocked": shuffle_blocked,
        "mode_bits_blocked": mode_blocked,
        "stuffed_k_blocked": leak_blocked,
        "one_hot_probe_is_one": probe == 1.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp", default=str(ROOT / "public" / "data" / "experiment_query_only_k_repair.json"))
    parser.add_argument("--preregister", default=str(ROOT / "docs" / "query_only_k_repair_preregister.md"))
    parser.add_argument("--out", default=str(ROOT / "public" / "data" / "verify_query_only_k_repair.json"))
    parser.add_argument("--skip-rerun", action="store_true")
    args = parser.parse_args()
    payload = json.loads(Path(args.exp).read_text())
    live = gate_hash()
    recorded = read_preregister_hash(Path(args.preregister))
    recomputed = judge_campaign(payload["seeds"])
    stored = payload["judgment"]
    arm_match = True
    mismatches: list[str] = []
    if stored.get("overall") != recomputed["overall"] or stored.get("winner") != recomputed["winner"]:
        arm_match = False
        mismatches.append("overall/winner")
    stored_arms = stored.get("arms", {})
    for name, row in recomputed["arms"].items():
        old = stored_arms.get(name, {})
        if old.get("verdict") != row["verdict"] or old.get("iso_separation") != row["iso_separation"]:
            arm_match = False
            mismatches.append(name)
        if abs(float(old.get("pooled", {}).get("k", -1)) - float(row["pooled"]["k"])) > 1e-12:
            arm_match = False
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
    tampered = json.loads(json.dumps(payload["seeds"]))
    tampered[0]["mu_hash_after"] = "tampered"
    tamper_judge = judge_campaign(tampered)
    checks = synthetic_checks()
    invariant = recomputed["arms"]["invariant_symmetry"]
    eligible_clean = all(
        ARM_SPEC[name]["observation"] == "x" and not ARM_SPEC[name]["contains_k"]
        for name in GATES["eligible"]
    )
    hard_fails = []
    if recorded != live or payload.get("gate_hash") != live:
        hard_fails.append("gate_hash")
    if not arm_match:
        hard_fails.append("recompute")
    if rerun_match is False:
        hard_fails.append("blind_rerun")
    if tamper_judge["overall"] != "VOID":
        hard_fails.append("frozen_tamper")
    if not all(checks.values()):
        hard_fails.append("synthetic")
    if not eligible_clean:
        hard_fails.append("eligible_observation")
    if invariant["iso_separation"] == "PASS" and invariant["iso_indistinguishable"]:
        hard_fails.append("iso_flag_conflict")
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
        "invariant_symmetry": {
            "verdict": invariant["verdict"],
            "iso_separation": invariant["iso_separation"],
            "class_claim": invariant["class_claim"],
            "iso_indistinguishable": invariant["iso_indistinguishable"],
            "pooled_k": invariant["pooled"]["k"],
            "pooled_within_iso": invariant["pooled"]["within_iso"],
            "pooled_class_balanced": invariant["pooled"]["class_balanced"],
            "pooled_wrong_label": invariant["pooled"]["wrong_label"],
            "blind_within_iso": invariant["blind"]["within_iso"],
            "fresh_within_iso": invariant["fresh"]["within_iso"],
        },
        "synthetic": checks,
        "frozen_tamper_overall": tamper_judge["overall"],
        "blind_seed2_match": rerun_match,
        "blind_seed2_note": rerun_note,
        "is_general_model": False,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps({"verdict": verdict, "hard_fails": hard_fails, "invariant": out["invariant_symmetry"]}, indent=2))
    if hard_fails:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
