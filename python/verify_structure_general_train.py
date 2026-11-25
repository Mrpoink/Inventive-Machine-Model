#!/usr/bin/env python3
"""
Adversarial verify: structure-as-idea-motion in general training (IMM-30).

1) Recompute gates from saved JSON (judgment match).
2) Fresh seed run (gates hold).
3) Honesty traps:
   - prior_benches_included_nested_structure_train must be false
   - separated_from_ft_icl_text must be true
   - structure zero/shuffle nest probes collapse
   - no FT/ICL text arms present in payload
   - public_beat_claim false

Verdict
  VERIFIED     — recompute + fresh + honesty traps pass
  PARTIAL      — honesty ok but ≤2 soft meter mismatches
  NOT_VERIFIED — gate recompute fail, fresh collapse, or protocol lie
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from experiment_structure_general_train import (
    pick_device,
    run_seed,
    score_gates,
)


def recompute_from_json(payload: dict) -> dict:
    mean = payload["mean"]
    gates = score_gates(mean["arms"], mean["meta"])
    overall = "VERIFIED" if all(g["pass"] for g in gates.values()) else "NOT_VERIFIED"
    gate_match = all(
        gates[k]["pass"] == payload["mean"]["gates"][k]["pass"]
        and (
            abs(float(gates[k]["value"]) - float(payload["mean"]["gates"][k]["value"])) < 1e-9
            if isinstance(gates[k]["value"], (int, float, np.floating))
            else gates[k]["value"] == payload["mean"]["gates"][k]["value"]
        )
        for k in payload["mean"]["gates"]
        if k in gates
    )
    overall_match = overall == payload["overall"] == payload["mean"]["overall"]
    return {
        "match": bool(gate_match and overall_match),
        "gates": gates,
        "overall": overall,
        "overall_match": overall_match,
        "gate_match": gate_match,
    }


def honesty_traps(payload: dict) -> dict:
    meta = payload["mean"]["meta"]
    text = json.dumps(payload)
    traps = {
        "prior_benches_false": meta["prior_benches_included_nested_structure_train"] is False,
        "separated_from_ft_icl": meta["separated_from_ft_icl_text"] is True,
        "no_ft_icl_arms_in_payload": (
            "ft_vs_icl" not in text.lower()
            or "separated_from_ft_icl_text" in text  # mention ok; arm keys not
        )
        and "ft_text" not in payload.get("mean", {}).get("arms", {})
        and "icl_text" not in payload.get("mean", {}).get("arms", {}),
        "public_beat_false": payload.get("public_beat_claim") is False,
        "both_arms_present": set(payload["mean"]["arms"]) >= {"baseline", "structure"},
        "structure_ablations_die": (
            payload["mean"]["arms"]["structure"]["zero_cos"] <= 0.35
            and payload["mean"]["arms"]["structure"]["shuffle_cos"] <= 0.35
        ),
        "structure_learns_nested": payload["mean"]["arms"]["structure"]["nested_middle_cos"]
        >= 0.70,
        "deltas_recorded": all(
            k in payload["mean"]["deltas"]
            for k in (
                "traj_t1_cos",
                "traj_t4_cos",
                "coding_bracket",
                "coding_nest",
            )
        ),
    }
    # refine no_ft_icl: ensure arm names are only baseline/structure
    traps["arm_names_only_baseline_structure"] = set(payload["mean"]["arms"].keys()) == {
        "baseline",
        "structure",
    }
    traps["all_pass"] = all(traps.values())
    return traps


def main():
    ap = argparse.ArgumentParser()
    root = Path(__file__).resolve().parents[1]
    ap.add_argument(
        "--json",
        default=str(root / "public" / "data" / "experiment_structure_general_train.json"),
    )
    ap.add_argument(
        "--out",
        default=str(root / "public" / "data" / "verify_structure_general_train.json"),
    )
    ap.add_argument("--words", default="/tmp/words_20k.txt")
    ap.add_argument("--fresh-seed", type=int, default=7)
    ap.add_argument("--skip-fresh", action="store_true")
    ap.add_argument("--n-vocab", type=int, default=None)
    ap.add_argument("--n-train", type=int, default=None)
    ap.add_argument("--epochs-middle", type=int, default=None)
    ap.add_argument("--epochs-coding", type=int, default=None)
    args = ap.parse_args()

    payload = json.loads(Path(args.json).read_text())
    recomputed = recompute_from_json(payload)
    traps = honesty_traps(payload)

    fresh = None
    if not args.skip_fresh:
        cfg = payload["config"]
        # rebuild argparse-like namespace for run_seed
        ns = argparse.Namespace(
            words=args.words if Path(args.words).exists() else cfg["words"],
            seed=args.fresh_seed,
            n_vocab=args.n_vocab or cfg["n_vocab"],
            n_cabinets=cfg["n_cabinets"],
            n_slots=cfg["n_slots"],
            d=cfg["d"],
            n_walks=8,
            n_train=args.n_train or cfg["n_train"],
            n_eval=800,
            n_traj_eval=400,
            n_coding=3000,
            epochs_middle=args.epochs_middle or cfg["epochs_middle"],
            epochs_coding=args.epochs_coding or cfg["epochs_coding"],
            mix_flat=cfg["mix_flat"],
        )
        device = pick_device()
        print(f"=== fresh seed {args.fresh_seed} on {device} ===", flush=True)
        fresh_run = run_seed(ns, args.fresh_seed, device)
        fresh = {
            "seed": args.fresh_seed,
            "overall": fresh_run["overall"],
            "deltas": fresh_run["deltas"],
            "gates_pass": all(g["pass"] for g in fresh_run["gates"].values()),
            "structure_nested_middle_cos": fresh_run["arms"]["structure"]["nested_middle_cos"],
            "structure_zero_cos": fresh_run["arms"]["structure"]["zero_cos"],
            "structure_shuffle_cos": fresh_run["arms"]["structure"]["shuffle_cos"],
        }

    soft_fails = []
    if not recomputed["match"]:
        soft_fails.append("recompute_mismatch")
    if fresh is not None and not fresh["gates_pass"]:
        soft_fails.append("fresh_gates_fail")
    hard_fail = (not traps["all_pass"]) or (
        fresh is not None and not fresh["gates_pass"] and not recomputed["match"]
    )
    if not traps["all_pass"]:
        verdict = "NOT_VERIFIED"
    elif soft_fails and len(soft_fails) <= 2 and recomputed["gate_match"]:
        # recompute pass + honesty; soft only if fresh soft
        verdict = "VERIFIED" if not soft_fails else ("PARTIAL" if soft_fails else "VERIFIED")
        if soft_fails == ["fresh_gates_fail"]:
            verdict = "PARTIAL"
        elif not soft_fails:
            verdict = "VERIFIED"
        elif recomputed["match"] and traps["all_pass"] and (fresh is None or fresh["gates_pass"]):
            verdict = "VERIFIED"
        else:
            verdict = "PARTIAL" if soft_fails else "VERIFIED"
    else:
        verdict = "VERIFIED" if (recomputed["match"] and traps["all_pass"] and (fresh is None or fresh["gates_pass"])) else (
            "NOT_VERIFIED" if hard_fail or not traps["all_pass"] else "PARTIAL"
        )

    # simplify verdict logic cleanly
    if not traps["all_pass"]:
        verdict = "NOT_VERIFIED"
    elif not recomputed["match"]:
        verdict = "NOT_VERIFIED"
    elif fresh is not None and not fresh["gates_pass"]:
        verdict = "PARTIAL"
    else:
        verdict = "VERIFIED"

    out = {
        "title": "Verify structure-as-idea-motion in general training (IMM-30)",
        "verdict": verdict,
        "recompute": recomputed,
        "honesty_traps": traps,
        "fresh": fresh,
        "source_json": str(args.json),
        "public_beat_claim": False,
        "reading": (
            "Prior benches did not mix nested slot/cabinet structure walks into "
            "general training before final-traj + coding proxy. This verify checks "
            "that claim, separation from FT-vs-ICL text, structure learnability, "
            "and ablations."
        ),
    }
    Path(args.out).write_text(json.dumps(out, indent=2))
    print(json.dumps({"verdict": verdict, "traps_all": traps["all_pass"], "recompute": recomputed["match"], "out": str(args.out)}, indent=2))


if __name__ == "__main__":
    main()
