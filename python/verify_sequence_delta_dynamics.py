#!/usr/bin/env python3
"""
Adversarial verify — Sequence Delta dynamics gate (IMM-47).

Recomputes lever gates from experiment JSON, asserts honesty (cold-k /
coords-only), confirms no 16-pass loop on seq mechs, and re-runs a fresh seed.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from experiment_sequence_delta_dynamics import (
    HONESTY_GATES,
    LEVER1_GATES,
    LEVER2_GATES,
    LEVER3_GATES,
    check_gate,
    judge_honesty,
    judge_lever1,
    judge_lever2,
    judge_lever3,
    mean_mechs,
    run_seed,
)


def recompute(payload: dict) -> list[str]:
    fails: list[str] = []
    if payload.get("public_beat_claim") is not False:
        fails.append("public_beat_claim must be false")
    if payload.get("is_general_model") is not False:
        fails.append("is_general_model must be false")
    if payload.get("mode_bits_not_open_k") is not True:
        fails.append("mode_bits_not_open_k must be true")

    means = payload["mechanisms_mean"]
    for name, block in means.items():
        if block.get("update") == "delta" and block.get("uses_sixteen_pass"):
            fails.append(f"{name}: seq delta must not use 16-pass loop")

    l1 = judge_lever1(means)
    l2 = judge_lever2(means)
    l3 = judge_lever3(means)
    for label, judged, stored in (
        ("per_token_sequence_dynamics", l1, payload["levers"]["per_token_sequence_dynamics"]),
        ("beta_unlock_0_2", l2, payload["levers"]["beta_unlock_0_2"]),
        ("dynamic_motion_keys", l3, payload["levers"]["dynamic_motion_keys"]),
    ):
        if judged["verdict"] != stored["verdict"]:
            fails.append(f"{label}: verdict mismatch recompute={judged['verdict']} stored={stored['verdict']}")
        for gname, g in judged["gates"].items():
            if gname not in stored["gates"]:
                continue
            if bool(g["pass"]) != bool(stored["gates"][gname]["pass"]):
                fails.append(f"{label}.{gname}: gate mismatch")

    hj = judge_honesty(payload["honesty_mean"])
    if hj["verdict"] != payload["honesty"]["verdict"]:
        fails.append("honesty verdict mismatch")
    if payload["honesty_mean"]["held_without_observe_bind"] > 0.15:
        fails.append("held_without_observe_bind honesty trap failed")
    if payload["honesty_mean"]["coords_only_orthography"] > 0.15:
        fails.append("coords_only_orthography honesty trap failed")

    # Householder unlock must have used β>1 when lever2 PASS claimed
    if payload["levers"]["beta_unlock_0_2"]["verdict"] == "PASS":
        if means["seq_delta_static_beta02"]["max_beta"] <= 1.0:
            fails.append("lever2 PASS but max_beta never > 1")

    expected = "PASS" if (
        all(payload["levers"][k]["verdict"] == "PASS" for k in payload["levers"])
        and payload["honesty"]["verdict"] == "PASS"
    ) else "FAIL"
    if payload["verdict"] != expected:
        fails.append(f"overall verdict inconsistent: stored={payload['verdict']} expected={expected}")

    return fails


def fresh_seed(args) -> tuple[list[str], dict]:
    fails: list[str] = []
    ns = SimpleNamespace(
        words=args.words,
        n_known=args.n_known,
        n_held=args.n_held,
        n_seq=args.n_seq,
    )
    seed = args.fresh_seed
    print(f"fresh seed {seed}", flush=True)
    r = run_seed(seed, ns)
    means = mean_mechs([r])
    l1 = judge_lever1(means)
    l2 = judge_lever2(means)
    l3 = judge_lever3(means)
    hj = judge_honesty(r["honesty"])
    detail = {
        "lever1": l1["verdict"],
        "lever2": l2["verdict"],
        "lever3": l3["verdict"],
        "honesty": hj["verdict"],
        "best_state": means["seq_delta_dyn_beta01"]["state_tracking"],
        "best_nest": means["seq_delta_dyn_beta01"]["nest_depth"],
        "best_bracket": means["seq_delta_dyn_beta01"]["bracket_valid"],
        "static_beta01_polarity": means["seq_delta_static_beta01"]["polarity"],
        "static_beta02_polarity": means["seq_delta_static_beta02"]["polarity"],
        "static_beta01_state": means["seq_delta_static_beta01"]["state_tracking"],
        "held_without": r["honesty"]["held_without_observe_bind"],
        "coords_only": r["honesty"]["coords_only_orthography"],
        "gates": {
            "lever1": l1["gates"],
            "lever2": l2["gates"],
            "lever3": l3["gates"],
            "honesty": hj["gates"],
        },
    }
    # Fresh seed must keep honesty; levers should not catastrophically reverse.
    if r["honesty"]["held_without_observe_bind"] > 0.15:
        fails.append("fresh: without-bind honesty failed")
    if r["honesty"]["coords_only_orthography"] > 0.15:
        fails.append("fresh: coords-only honesty failed")
    if means["seq_delta_dyn_beta01"]["state_tracking"] < 0.70:
        fails.append("fresh: dyn beta01 state collapsed")
    if means["seq_delta_dyn_beta01"]["nest_depth"] < 0.70:
        fails.append("fresh: dyn beta01 nest collapsed")
    # Dynamic keys should still beat static on parent-state
    if (
        means["seq_delta_dyn_beta01"]["state_tracking"]
        < means["seq_delta_static_beta01"]["state_tracking"] + 0.05
    ):
        fails.append("fresh: dynamic keys failed to beat static on parent-state")
    # Householder polarity unlock should still help under static keys
    if (
        means["seq_delta_static_beta02"]["polarity"]
        < means["seq_delta_static_beta01"]["polarity"] + 0.10
    ):
        fails.append("fresh: β unlock failed to lift polarity vs clipped")
    return fails, detail


def main():
    ap = argparse.ArgumentParser()
    root = Path(__file__).resolve().parents[1]
    ap.add_argument(
        "--experiment",
        default=str(root / "public" / "data" / "experiment_sequence_delta_dynamics.json"),
    )
    ap.add_argument(
        "--out",
        default=str(root / "public" / "data" / "verify_sequence_delta_dynamics.json"),
    )
    ap.add_argument("--words", default="/tmp/words_alpha.txt")
    ap.add_argument("--n-known", type=int, default=20)
    ap.add_argument("--n-held", type=int, default=16)
    ap.add_argument("--n-seq", type=int, default=16)
    ap.add_argument("--fresh-seed", type=int, default=7)
    ap.add_argument("--skip-fresh", action="store_true")
    args = ap.parse_args()
    t0 = time.time()
    payload = json.loads(Path(args.experiment).read_text())
    hard = recompute(payload)
    soft: list[str] = []
    fresh_detail: dict = {}
    if not args.skip_fresh:
        fresh_fails, fresh_detail = fresh_seed(args)
        hard.extend(fresh_fails)

    # Soft: whitening note present
    if "whitening_naming_note" not in payload:
        soft.append("missing whitening_naming_note")
    else:
        w = payload["whitening_naming_note"]
        if w.get("orth_mse_2pass", 1.0) > w.get("raw_mse_2pass", 0.0) + 1e-6:
            soft.append("whitened 2-pass MSE unexpectedly worse than raw")

    # Soft: prior coding cross-ref present
    if not payload.get("prior_coding_proxies"):
        soft.append("missing prior_coding_proxies")

    verdict = "VERIFIED" if not hard else "NOT_VERIFIED"
    out = {
        "title": "Verify sequence Delta dynamics",
        "verdict": verdict,
        "hard_fails": hard,
        "soft_fails": soft,
        "fresh_seed": args.fresh_seed,
        "fresh_detail": fresh_detail,
        "experiment_verdict": payload["verdict"],
        "lever_verdicts": payload.get("lever_verdicts"),
        "summary": payload.get("summary"),
        "public_beat_claim": False,
        "is_general_model": False,
        "elapsed_seconds": round(time.time() - t0, 2),
        "gate_catalog": {
            "lever1": {k: {"op": op, "thr": thr} for k, (op, thr) in LEVER1_GATES.items()},
            "lever2": {k: {"op": op, "thr": thr} for k, (op, thr) in LEVER2_GATES.items()},
            "lever3": {k: {"op": op, "thr": thr} for k, (op, thr) in LEVER3_GATES.items()},
            "honesty": {k: {"op": op, "thr": thr} for k, (op, thr) in HONESTY_GATES.items()},
        },
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2))
    print(json.dumps({"verdict": verdict, "hard_fails": hard, "soft_fails": soft}, indent=2))
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
