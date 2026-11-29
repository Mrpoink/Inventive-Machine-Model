#!/usr/bin/env python3
"""Adversarial check of the alternate-geometry run.

Re-reads the pre-register hash, reruns every scored seed, and rejects a mode
bit, an oracle k, a scored debug seed, or a hash that moved.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from experiment_alt_geometry_laws import (
    REPO_PREREGISTER,
    STORE_PREREGISTER,
    run_seed,
)
from imm.alt_geometry import algebra_checks
from imm.alt_geometry_gates import (
    ARM_SPEC,
    GATES,
    gate_hash,
    judge_campaign,
    mi_gap_from_seeds,
    read_preregister_hash,
)

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_IN = ROOT / "public" / "data" / "experiment_alt_geometry_laws.json"
DEFAULT_OUT = ROOT / "public" / "data" / "verify_alt_geometry_laws.json"
BANNED = ("mode_bit", "mode bit", "oracle", "law_id", "law-id", "law_name")


def _fail(reasons: list[str], out: Path) -> None:
    payload = {"status": "FAIL", "reasons": reasons, "gate_hash": gate_hash()}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print("FAIL")
    for reason in reasons:
        print(reason)
    sys.exit(1)


def main() -> None:
    reasons: list[str] = []
    try:
        algebra_checks(GATES)
    except RuntimeError as exc:
        reasons.append(f"algebra: {exc}")
    digest = gate_hash()
    for path in (REPO_PREREGISTER, STORE_PREREGISTER):
        if not path.is_file():
            reasons.append(f"missing pre-register {path}")
            continue
        found = read_preregister_hash(path.read_text())
        if found != digest:
            reasons.append(f"hash mismatch {path}")
    for name, spec in ARM_SPEC.items():
        blob = json.dumps(spec)
        if any(marker in blob for marker in BANNED):
            reasons.append(f"{name} carries a banned marker")
        if spec["contains_k"]:
            reasons.append(f"{name} contains k")
        if spec["eligible"] and spec["query_only"]:
            reasons.append(f"{name} is an eligible query-only arm")
        if spec["eligible"] and spec["observation"] != "unlabeled_step":
            reasons.append(f"{name} eligible observation is {spec['observation']}")
    if reasons:
        _fail(reasons, DEFAULT_OUT)
    if not DEFAULT_IN.is_file():
        _fail([f"missing {DEFAULT_IN}"], DEFAULT_OUT)
    payload = json.loads(DEFAULT_IN.read_text())
    if payload.get("gate_hash") != digest:
        reasons.append("experiment json hash drifted")
    records = payload["records"]
    seeds = [int(record["seed"]) for record in records]
    if int(GATES["debug_seed_excluded"]) in seeds:
        reasons.append("debug seed 100 was scored")
    expected = [int(seed) for seed in GATES["seeds"]] + [int(GATES["fresh_seed"])]
    if seeds != expected:
        reasons.append(f"seed list {seeds} != {expected}")
    rerun = [run_seed(seed) for seed in expected]
    for original, fresh in zip(records, rerun):
        if int(original["seed"]) != int(fresh["seed"]):
            reasons.append("rerun seed order drifted")
            continue
        for arm in ARM_SPEC:
            left = original["arms"][arm]
            right = fresh["arms"][arm]
            if left["pred_sha256"] != right["pred_sha256"] or left["score_sha256"] != right["score_sha256"]:
                reasons.append(f"seed {original['seed']} {arm} hash mismatch")
    mi_geo = mi_gap_from_seeds(rerun, "k_geo", int(GATES["banks"]["geometry"]["n_laws"]))
    mi_arith = mi_gap_from_seeds(rerun, "k_arith", int(GATES["banks"]["arithmetic"]["n_laws"]))
    campaign = judge_campaign(rerun, mi_gap=max(mi_geo["mi_gap"], mi_arith["mi_gap"]))
    stored = payload["campaign"]
    if campaign["overall"] != stored["overall"] or campaign["winner"] != stored["winner"]:
        reasons.append(
            f"judge {campaign['overall']}/{campaign['winner']} != stored {stored['overall']}/{stored['winner']}"
        )
    if campaign["query_only_open_k"] != "FAIL":
        reasons.append(f"query-only status {campaign['query_only_open_k']}")
    if campaign["is_general_model"]:
        reasons.append("campaign claimed a general model")
    if campaign["voids"]:
        reasons.append("voids: " + "; ".join(campaign["voids"]))
    for name in GATES["eligible"]:
        if campaign["arms"][name]["verdict"] != stored["arms"][name]["verdict"]:
            reasons.append(f"{name} verdict drifted")
    if reasons:
        _fail(reasons, DEFAULT_OUT)
    result: dict[str, Any] = {
        "status": "VERIFIED",
        "gate_hash": digest,
        "overall": campaign["overall"],
        "winner": campaign["winner"],
        "query_only_open_k": campaign["query_only_open_k"],
        "is_general_model": False,
        "seeds_rerun": expected,
        "mi_geometry_gap": mi_geo["mi_gap"],
        "mi_arithmetic_gap": mi_arith["mi_gap"],
        "eligible": {
            name: campaign["arms"][name]["verdict"] for name in GATES["eligible"]
        },
    }
    DEFAULT_OUT.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print("VERIFIED")
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
