#!/usr/bin/env python3
"""Recompute amend-suite gates and retrain one fresh seed.

known_t4 compares a powered vector with itself. That sanity check is not the
reapply claim. The claim is: the network learns step 1 on ducks, the address
is gone by step 2, and that learned copy misses a gorilla. emit_gorilla is
recorded and is not a gate.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from experiment_amend_suite import judge_idea, run_seed


def main() -> None:
    ap = argparse.ArgumentParser()
    root = Path(__file__).resolve().parents[1]
    ap.add_argument("--epochs", type=int, default=16)
    ap.add_argument("--out", default=str(root / "public" / "data" / "verify_amend_suite.json"))
    args = ap.parse_args()
    exp_path = root / "public" / "data" / "experiment_amend_suite.json"
    payload = json.loads(exp_path.read_text())
    names = list(payload["runs"][0]["ideas"])
    per_seed = []
    match = True
    for run in payload["runs"]:
        recomputed = {}
        for name, row in run["ideas"].items():
            again = judge_idea(name, row["metrics"])
            recomputed[name] = again["status"]
            match = match and again["status"] == row["status"] and again["gates"] == row["gates"]
        per_seed.append({"seed": run["seed"], "file": {n: run["ideas"][n]["status"] for n in names}, "recomputed": recomputed})

    readout_is_required = True
    full_set_passed = True
    for run in payload["runs"]:
        full_set_passed = full_set_passed and run["final"]["names"] == names and run["final"]["passed"]
        for level in run["combinations"]["levels"]:
            for item in level["results"]:
                has_readout = "readout" in item["names"]
                if has_readout != bool(item["passed"]):
                    readout_is_required = False

    fresh = run_seed(2, args.epochs, torch.device("cpu"))
    fresh_status = {n: fresh["ideas"][n]["status"] for n in names}
    fresh_pass = all(status == "PASS" for status in fresh_status.values())
    fresh_final = fresh["final"]["names"] == names and fresh["final"]["passed"]
    agreed = payload["agreed_passers"] == names
    stable = match and agreed and readout_is_required and full_set_passed and fresh_pass and fresh_final
    overall = "AMEND_SUITE_VERIFIED" if stable else "AMEND_SUITE_NOT_VERIFIED"
    headline_keys = {
        "readout": ["nn_gorilla", "nn_zero", "proj_gorilla", "proj_seen"],
        "word": ["seen_context", "shuffle_context", "gorilla_table", "gorilla_unregistered"],
        "pose": ["gorilla", "zero", "shuffle"],
        "mode": ["plus", "mirror", "flipped"],
        "abstain": ["legal_abstain", "null_abstain", "threshold", "null_dist_p50"],
        "reapply": [
            "duck_t1",
            "duck_t1_cos",
            "duck_t2",
            "mlp_t1",
            "known_t4",
            "known_t4_snap_cos",
            "known_t4_moved",
            "emit_seen_t4",
            "emit_mlp_t4",
            "emit_addr_overlap",
            "emit_gorilla_t4",
        ],
    }
    out = {
        "title": "Verify amend suite",
        "overall": overall,
        "continuity_with_published": False,
        "gates_match_file": match,
        "readout_required_for_every_combo": readout_is_required,
        "agreed_passers": payload["agreed_passers"],
        "per_seed": per_seed,
        "fresh_seed": {
            "seed": 2,
            "status": fresh_status,
            "final": fresh["final"]["names"],
            "final_passed": fresh["final"]["passed"],
            "final_metrics": fresh["final"]["metrics"],
            "metrics": {name: {k: fresh["ideas"][name]["metrics"][k] for k in keys} for name, keys in headline_keys.items()},
        },
        "notes": {
            "known_t4": "legacy tautology field NN(W^4x)==NN(W^4x); gate now uses known_t4_snap_cos + known_t4_moved",
            "emit_gorilla_t4": "not a gate; overlap with trained landings is recorded as emit_addr_overlap",
            "joint_word": "registration table, so a correct address makes the word id correct",
        },
    }
    Path(args.out).write_text(json.dumps(out, indent=2))
    print(json.dumps({"overall": overall, "fresh": fresh_status, "final": fresh["final"]["names"], "final_metrics": fresh["final"]["metrics"]}, indent=2))
    raise SystemExit(0 if overall == "AMEND_SUITE_VERIFIED" else 1)


if __name__ == "__main__":
    main()
