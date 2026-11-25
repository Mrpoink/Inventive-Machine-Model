#!/usr/bin/env python3
"""
Adversarial verify — Delta-rule binding gate (IMM-46).

Recomputes naming/stability/gorilla gates from experiment JSON, asserts
honesty (without-bind / coords-only stay weak), peer match to IMM-43
Hebbian/softmax-KV priors, and re-runs on a fresh seed.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from experiment_delta_rule_binding import (
    NAMING_GATES,
    PRIOR_HEBBIAN,
    check_gate,
    compare_to_prior,
    judge_naming,
    judge_stability,
    run_binding_seed,
)


def recompute(payload: dict) -> list[str]:
    fails: list[str] = []
    if payload.get("public_beat_claim") is not False:
        fails.append("public_beat_claim must be false")
    if payload.get("is_general_model") is not False:
        fails.append("is_general_model must be false")
    if payload.get("mode_bits_not_open_k") is not True:
        fails.append("mode_bits_not_open_k must be true")
    if not payload.get("mu_sigma_frozen"):
        fails.append("mu_sigma_frozen must be true")

    for mech, block in payload["mechanisms"].items():
        mean = block["judgment"]["mean"]
        judged = judge_naming(mean)
        if judged["verdict"] != block["judgment"]["verdict"]:
            fails.append(f"mechanisms.{mech}: verdict mismatch")
        for gname, (op, thr) in NAMING_GATES.items():
            ok = check_gate(op, mean[gname], thr)
            stored = block["judgment"]["gates"][gname]["pass"]
            if bool(ok) != bool(stored):
                fails.append(f"mechanisms.{mech}.{gname}: gate mismatch")

    for mech, block in payload["stability"].items():
        mean = {
            "held_after_repeat_passes": block["mean"]["held_after_repeat_passes"],
            "weight_norm_growth_ratio": block["mean"]["weight_norm_growth_ratio"],
        }
        judged = judge_stability(mean)
        if judged["verdict"] != block["judgment"]["verdict"]:
            # Hebbian may FAIL growth gate — only require stored judgment consistent
            for gname, g in judged["gates"].items():
                stored = block["judgment"]["gates"][gname]["pass"]
                if bool(g["pass"]) != bool(stored):
                    fails.append(f"stability.{mech}.{gname}: gate mismatch")

    delta = payload["mechanisms"]["normalized_delta_rule"]["judgment"]["mean"]
    if delta["held_without_observe_bind"] > 0.15:
        fails.append("held_without_observe_bind honesty trap failed")
    if delta["coords_only_orthography"] > 0.15:
        fails.append("coords_only_orthography honesty trap failed")
    if delta["held_with_observe_bind"] < 0.40:
        fails.append("delta held_with_observe_bind below gate")

    if not payload["gorilla_context"]["ok"]:
        fails.append("gorilla block-orth context not ok")
    if payload["gorilla_context"]["mean"]["block_orth_gorilla_plus1"] < 0.95:
        fails.append("block_orth gorilla collapsed")
    if payload["gorilla_context"]["mean"]["thaw_gorilla_plus1"] > 0.50:
        fails.append("thaw gorilla unexpectedly strong")

    peer = compare_to_prior(delta, PRIOR_HEBBIAN)
    if not peer["peer_ok"]:
        fails.append("delta does not peer prior IMM-43 Hebbian naming pattern")

    # If overall PASS claimed, stability and replace flags must hold
    if payload["verdict"] == "PASS":
        if payload["stability"]["normalized_delta_rule"]["judgment"]["verdict"] != "PASS":
            fails.append("overall PASS but delta stability FAIL")
        if not payload["comparison"]["vs_prior_hebbian_imm43"]["peer_ok"]:
            fails.append("overall PASS but vs_prior_hebbian peer_ok false")

    return fails


def fresh_seed(args) -> tuple[list[str], dict]:
    fails: list[str] = []
    ns = SimpleNamespace(words=args.words, n_known=args.n_known, n_held=args.n_held)
    seed = args.fresh_seed
    print(f"fresh seed {seed}", flush=True)
    r = run_binding_seed(seed, ns)
    d = r["mechanisms"]["normalized_delta_rule"]
    h = r["mechanisms"]["hebbian_outer"]
    g = r["gorilla_context"]
    detail = {
        "delta": d,
        "hebbian": h,
        "softmax": r["mechanisms"]["softmax_dynamic_kv"],
        "stability_delta_8": r["stability"]["normalized_delta_rule"][
            "held_after_repeat_passes"
        ],
        "stability_delta_growth": r["stability"]["normalized_delta_rule"][
            "weight_norm_growth_ratio"
        ],
        "stability_hebb_growth": r["stability"]["hebbian_outer"]["weight_norm_growth_ratio"],
        "gorilla": g,
    }
    if d["held_with_observe_bind"] < 0.40:
        fails.append("fresh: delta with-bind collapsed")
    if d["held_without_observe_bind"] > 0.15:
        fails.append("fresh: delta without-bind honesty failed")
    if d["coords_only_orthography"] > 0.15:
        fails.append("fresh: coords-only honesty failed")
    if h["held_with_observe_bind"] < 0.40:
        fails.append("fresh: hebbian with-bind collapsed")
    if g["block_orth_gorilla_plus1"] < 0.95:
        fails.append("fresh: block_orth gorilla collapsed")
    if g["thaw_gorilla_plus1"] > 0.50:
        fails.append("fresh: thaw gorilla unexpectedly strong")
    if r["stability"]["normalized_delta_rule"]["held_after_repeat_passes"] < 0.95:
        fails.append("fresh: delta stability held@8 collapsed")
    return fails, detail


def main():
    ap = argparse.ArgumentParser()
    root = Path(__file__).resolve().parents[1]
    ap.add_argument(
        "--experiment",
        default=str(root / "public" / "data" / "experiment_delta_rule_binding.json"),
    )
    ap.add_argument(
        "--out",
        default=str(root / "public" / "data" / "verify_delta_rule_binding.json"),
    )
    ap.add_argument("--words", default="/tmp/words_alpha.txt")
    ap.add_argument("--n-known", type=int, default=20)
    ap.add_argument("--n-held", type=int, default=16)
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

    # Soft: if replace claimed, delta growth should beat Hebb
    if payload.get("replaces_additive_hebbian") and not payload["comparison"][
        "beats_hebb_stability"
    ]:
        soft.append("replaces_additive_hebbian claimed but beats_hebb_stability false")

    s = payload["summary"]
    if abs(s["delta_held_with"] - 1.0) > 1e-9 and s["delta_held_with"] < 0.99:
        soft.append("delta held_with not at 1.0 pattern (still may PASS gate)")
    if s["delta_held_without"] > 0.0:
        soft.append("delta held_without > 0 (honesty still gated at 0.15)")

    verdict = "VERIFIED" if not hard else "NOT_VERIFIED"
    out = {
        "title": "Verify delta-rule binding",
        "verdict": verdict,
        "hard_fails": hard,
        "soft_fails": soft,
        "fresh_seed": args.fresh_seed,
        "fresh_detail": fresh_detail,
        "experiment_verdict": payload["verdict"],
        "replaces_additive_hebbian": payload["replaces_additive_hebbian"],
        "summary": payload.get("summary"),
        "public_beat_claim": False,
        "is_general_model": False,
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2))
    print(json.dumps({"verdict": verdict, "hard_fails": hard, "soft_fails": soft}, indent=2))
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
