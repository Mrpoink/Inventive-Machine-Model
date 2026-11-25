#!/usr/bin/env python3
"""Adversarial verify open-naming levers: recompute gates; fresh seed; traps."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from experiment_open_naming_levers import (
    ARMS,
    GATES,
    check_gate,
    judge_arm,
    load_words,
    run_arm,
)


def main():
    ap = argparse.ArgumentParser()
    root = Path(__file__).resolve().parents[1]
    ap.add_argument("--fresh-seed", type=int, default=7)
    ap.add_argument("--words", default="/tmp/words_alpha.txt")
    ap.add_argument("--n-known", type=int, default=20)
    ap.add_argument("--n-held", type=int, default=16)
    ap.add_argument(
        "--exp",
        default=str(root / "public" / "data" / "experiment_open_naming_levers.json"),
    )
    ap.add_argument(
        "--out",
        default=str(root / "public" / "data" / "verify_open_naming_levers.json"),
    )
    args = ap.parse_args()
    payload = json.loads(Path(args.exp).read_text())

    recompute = {
        a: judge_arm([r["metrics"] for r in payload["results"][a]["runs"]]) for a in ARMS
    }
    match = all(
        recompute[a]["verdict"] == payload["results"][a]["judgment"]["verdict"] for a in ARMS
    )

    src_ok = True
    for k, (metric, op, thr) in GATES.items():
        meta = payload["pre_registered_gates"][k]
        if meta["metric"] != metric or meta["op"] != op or meta["thr"] != thr:
            src_ok = False

    fresh = {}
    for arm in ARMS:
        rng = np.random.default_rng(args.fresh_seed)
        words = load_words(Path(args.words), args.n_known + args.n_held, args.fresh_seed)
        known, held = words[: args.n_known], words[args.n_known :]
        m = run_arm(arm, known, held, rng)
        ok = all(check_gate(op, m[key], thr) for key, op, thr in GATES.values()) and m[
            "mu_sigma_frozen"
        ]
        fresh[arm] = {"metrics": m, "pass": ok, "verdict": "PASS" if ok else "FAIL"}

    winner = payload.get("winner")
    neg_fresh_fail = fresh["beta_from_mu_sigma"]["verdict"] == "FAIL"
    traps = {
        "gates_source_intact": src_ok,
        "judgment_recompute_match": match,
        "winner_consistent": (winner is None)
        or (payload["results"][winner]["judgment"]["verdict"] == "PASS"),
        "all_frozen_fresh": all(fresh[a]["metrics"]["mu_sigma_frozen"] for a in ARMS),
        "shuffle_dies_fresh": all(fresh[a]["metrics"]["shuffle_trap"] <= 0.15 for a in ARMS),
        "negative_fails_fresh": neg_fresh_fail,
        "lexicon_held_fails_fresh": fresh["lexicon_register"]["verdict"] == "FAIL",
    }
    verify_ok = all(traps.values())
    out = {
        "title": "Verify open-naming levers",
        "verdict": "VERIFIED" if verify_ok else "NOT_VERIFIED",
        "traps": traps,
        "recompute_verdicts": {a: recompute[a]["verdict"] for a in ARMS},
        "fresh_verdicts": {a: fresh[a]["verdict"] for a in ARMS},
        "fresh_held_soft": {a: fresh[a]["metrics"]["held_soft_word"] for a in ARMS},
        "fresh_held_register": {a: fresh[a]["metrics"]["held_register_hit"] for a in ARMS},
        "fresh_known": {a: fresh[a]["metrics"]["known_control"] for a in ARMS},
        "fresh_shuffle": {a: fresh[a]["metrics"]["shuffle_trap"] for a in ARMS},
        "winner": winner,
        "negative_arm_failed_as_expected": payload.get("negative_arm_failed_as_expected"),
    }
    Path(args.out).write_text(json.dumps(out, indent=2))
    print(
        json.dumps(
            {
                k: out[k]
                for k in (
                    "verdict",
                    "traps",
                    "fresh_verdicts",
                    "fresh_held_register",
                    "winner",
                )
            },
            indent=2,
        )
    )
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
