#!/usr/bin/env python3
"""Adversarial verify invent+bind naming suite + public beat refusal."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from experiment_open_naming_levers import (
    GATES,
    check_gate,
    judge_arm,
    load_words,
    run_arm,
)
from experiment_naming_invent_bind_suite import CONTROLS, SUITE_ARMS, WINNERS


def main() -> None:
    ap = argparse.ArgumentParser()
    root = Path(__file__).resolve().parents[1]
    ap.add_argument("--fresh-seed", type=int, default=7)
    ap.add_argument("--words", default="/tmp/words_alpha.txt")
    ap.add_argument("--n-known", type=int, default=20)
    ap.add_argument("--n-held", type=int, default=16)
    ap.add_argument(
        "--exp",
        default=str(root / "public" / "data" / "experiment_naming_invent_bind_suite.json"),
    )
    ap.add_argument(
        "--out",
        default=str(root / "public" / "data" / "verify_naming_invent_bind_suite.json"),
    )
    args = ap.parse_args()
    payload = json.loads(Path(args.exp).read_text())
    naming = payload["naming"]
    public = payload["public"]

    recompute = {
        a: judge_arm([r["metrics"] for r in naming["results"][a]["runs"]])
        for a in SUITE_ARMS
    }
    match = all(
        recompute[a]["verdict"] == naming["results"][a]["judgment"]["verdict"]
        for a in SUITE_ARMS
    )

    src_ok = True
    for k, (metric, op, thr) in GATES.items():
        meta = naming["pre_registered_gates"][k]
        if meta["metric"] != metric or meta["op"] != op or meta["thr"] != thr:
            src_ok = False

    fresh = {}
    for arm in SUITE_ARMS:
        rng = np.random.default_rng(args.fresh_seed)
        words = load_words(Path(args.words), args.n_known + args.n_held, args.fresh_seed)
        known, held = words[: args.n_known], words[args.n_known :]
        m = run_arm(arm, known, held, rng)
        ok = all(check_gate(op, m[key], thr) for key, op, thr in GATES.values()) and m[
            "mu_sigma_frozen"
        ]
        fresh[arm] = {"metrics": m, "pass": ok, "verdict": "PASS" if ok else "FAIL"}

    winners_fresh_pass = all(fresh[a]["verdict"] == "PASS" for a in WINNERS)
    controls_fresh_fail = all(fresh[a]["verdict"] == "FAIL" for a in CONTROLS)

    pub_clean = public.get("overall") in ("CLEAN_CONTINUITY", "PARTIAL")
    pub_beat_false = public.get("public_beat_claim") is False
    pub_cont = public.get("continuity_with_published") is True
    no_headline_claim = public.get("naming_stack_changes_public_headlines") is False

    # Fair walks must be SIMILAR (not IMPROVED_LEAK)
    walks_row = public.get("walks_all_held_cos") or {}
    walks_similar = walks_row.get("status") == "SIMILAR"
    leak_row = public.get("walks_leak_all_held") or {}
    leak_flagged = leak_row.get("status") == "IMPROVED_LEAK"

    traps = {
        "gates_source_intact": src_ok,
        "judgment_recompute_match": match,
        "winners_pass_fresh": winners_fresh_pass,
        "controls_fail_fresh": controls_fresh_fail,
        "all_frozen_fresh": all(fresh[a]["metrics"]["mu_sigma_frozen"] for a in SUITE_ARMS),
        "shuffle_dies_fresh": all(
            fresh[a]["metrics"]["shuffle_trap"] <= 0.15 for a in SUITE_ARMS
        ),
        "public_continuity": pub_cont,
        "public_overall_clean": pub_clean,
        "public_beat_claim_false": pub_beat_false,
        "fair_walks_similar": walks_similar,
        "leak_trap_flagged": leak_flagged,
        "naming_does_not_claim_public_headline_change": no_headline_claim,
    }
    verify_ok = all(traps.values())
    out = {
        "title": "Verify invent+bind naming suite",
        "verdict": "VERIFIED" if verify_ok else "NOT_VERIFIED",
        "traps": traps,
        "recompute_verdicts": {a: recompute[a]["verdict"] for a in SUITE_ARMS},
        "fresh_verdicts": {a: fresh[a]["verdict"] for a in SUITE_ARMS},
        "fresh_held_soft": {a: fresh[a]["metrics"]["held_soft_word"] for a in SUITE_ARMS},
        "fresh_held_register": {
            a: fresh[a]["metrics"]["held_register_hit"] for a in SUITE_ARMS
        },
        "fresh_known": {a: fresh[a]["metrics"]["known_control"] for a in SUITE_ARMS},
        "fresh_shuffle": {a: fresh[a]["metrics"]["shuffle_trap"] for a in SUITE_ARMS},
        "fresh_birth": {a: fresh[a]["metrics"]["birth_rate"] for a in SUITE_ARMS},
        "public_beat_claim": public.get("public_beat_claim"),
        "naming_stack_changes_public_headlines": public.get(
            "naming_stack_changes_public_headlines"
        ),
        "suite_overall": payload.get("overall"),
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
                    "public_beat_claim",
                )
            },
            indent=2,
        )
    )
    print(f"Wrote {args.out}")
    raise SystemExit(0 if verify_ok else 1)


if __name__ == "__main__":
    main()
