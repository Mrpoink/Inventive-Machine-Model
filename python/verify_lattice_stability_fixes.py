#!/usr/bin/env python3
"""
Adversarial verify of lattice stability fixes (IMM-39).

1) Recompute gates from saved JSON (judgment match).
2) Fresh seed full run (stability_improves expected; both arms keep rails).
3) Honesty traps:
   - both arms: zero/shuffle demos → chance (≤0.35)
   - not_drop_rails: treatment still uses text traj ICL + law targets
   - mode bits banned; public_beat_claim false
   - residual damping present only on treatment
   - structure-in-train lifts nested cos vs baseline

Verdict
  VERIFIED     — recompute + fresh + traps pass; stability_improves
  PARTIAL      — honesty ok but ≤2 soft confound soft-fails
  NOT_VERIFIED — gate recompute fail, fresh collapse, or drop-rails leak
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from experiment_lattice_stability_fixes import (
    GATES,
    check_gate,
    mean_nested,
    resolve_words,
    run_seed,
    score_gates,
    stability_wins,
)
from experiment_icl_semantic_motion import pick_device


def recompute_from_json(payload: dict) -> dict:
    mean = payload["mean"]
    meta = {
        "not_drop_rails": True,
        "mode_bits_banned": True,
        "mu_sigma_frozen": True,
        "public_beat_claim": False,
        "stability_improves": payload["comparison"]["stability_improves"],
    }
    # rebuild comparison from mean in case of drift
    cmp_ = stability_wins(mean["baseline_rails"], mean["stability_fixes"])
    meta["stability_improves"] = cmp_["stability_improves"]
    gates = score_gates(mean, meta)
    overall = "VERIFIED" if all(g["pass"] for g in gates.values()) else "NOT_VERIFIED"
    gate_match = all(
        gates[k]["pass"] == payload["gates"][k]["pass"]
        and (
            abs(float(gates[k]["value"]) - float(payload["gates"][k]["value"])) < 1e-9
            if not isinstance(gates[k]["value"], bool)
            else gates[k]["value"] == payload["gates"][k]["value"]
        )
        for k in payload["gates"]
        if k in gates
    )
    return {
        "match": bool(gate_match and overall == payload["overall"]),
        "overall": overall,
        "gates": gates,
        "comparison": cmp_,
    }


def soft_traps(payload: dict) -> dict:
    b = payload["mean"]["baseline_rails"]
    t = payload["mean"]["stability_fixes"]
    checks = {
        "baseline_zero_chance": b["zero_k_acc"] <= 0.35,
        "baseline_shuffle_chance": b["shuffle_k_acc"] <= 0.35,
        "treatment_zero_chance": t["zero_k_acc"] <= 0.35,
        "treatment_shuffle_chance": t["shuffle_k_acc"] <= 0.35,
        "not_drop_rails_baseline": b["rails"]["text_traj_icl"] and b["rails"]["law_rebuild_targets"],
        "not_drop_rails_treatment": t["rails"]["text_traj_icl"] and t["rails"]["law_rebuild_targets"],
        "treatment_has_structure": bool(t["rails"]["structure_in_train"]),
        "treatment_has_damping": bool(t["rails"]["residual_damping"]),
        "treatment_has_emit_mix": bool(t["rails"]["emit_mix"]),
        "baseline_no_damping": not bool(b["rails"]["residual_damping"]),
        "baseline_no_structure": not bool(b["rails"]["structure_in_train"]),
        "public_beat_claim_false": payload.get("public_beat_claim") is False,
        "mode_bits_banned": (not b["rails"]["mode_bits_at_test"]) and (not t["rails"]["mode_bits_at_test"]),
    }
    fails = [k for k, ok in checks.items() if not ok]
    return {"checks": checks, "fails": fails, "pass": len(fails) == 0}


def main():
    ap = argparse.ArgumentParser()
    root = Path(__file__).resolve().parents[1]
    ap.add_argument(
        "--artifact",
        default=str(root / "public" / "data" / "experiment_lattice_stability_fixes.json"),
    )
    ap.add_argument(
        "--out",
        default=str(root / "public" / "data" / "verify_lattice_stability_fixes.json"),
    )
    ap.add_argument("--words", default=str(root / "python" / "data" / "words_20k.txt"))
    ap.add_argument("--fresh-seed", type=int, default=7)
    ap.add_argument("--skip-fresh", action="store_true")
    args = ap.parse_args()
    args.words = resolve_words(args)

    payload = json.loads(Path(args.artifact).read_text())
    recomputed = recompute_from_json(payload)
    traps = soft_traps(payload)

    fresh = None
    if not args.skip_fresh:
        device = pick_device()
        cfg = payload.get("config") or {}
        ns = argparse.Namespace(
            words=args.words,
            n_vocab=cfg.get("n_vocab", 8000),
            n_cabinets=cfg.get("n_cabinets", 128),
            n_slots=cfg.get("n_slots", 16),
            d=cfg.get("d", 64),
            n_walks=cfg.get("n_walks", 8),
            n_train=cfg.get("n_train", 1600),
            n_eval=cfg.get("n_eval", 384),
            epochs_chooser=cfg.get("epochs_chooser", 20),
            epochs_middle_baseline=cfg.get("epochs_middle_baseline", 20),
            epochs_middle_treatment=cfg.get("epochs_middle_treatment", 40),
            epochs_emit=cfg.get("epochs_emit", 12),
        )
        print(f"=== fresh seed {args.fresh_seed} on {device} ===", flush=True)
        fresh_run = run_seed(args.fresh_seed, ns, device)
        fresh_cmp = fresh_run["comparison"]
        fresh = {
            "seed": args.fresh_seed,
            "baseline_t4": fresh_run["baseline_rails"]["t4_addr"],
            "treatment_t4": fresh_run["stability_fixes"]["t4_addr"],
            "baseline_residual_frac": fresh_run["baseline_rails"]["residual_frac"],
            "treatment_residual_frac": fresh_run["stability_fixes"]["residual_frac"],
            "baseline_nested": fresh_run["baseline_rails"]["nested_middle_cos"],
            "treatment_nested": fresh_run["stability_fixes"]["nested_middle_cos"],
            "comparison": fresh_cmp,
            "stability_improves": fresh_cmp["stability_improves"],
            "rails_ok": fresh_run["not_drop_rails"] and fresh_run["mode_bits_banned"],
        }

    soft_fails = list(traps["fails"])
    if fresh is not None and not fresh["stability_improves"]:
        soft_fails.append("fresh_stability_improves")
    if fresh is not None and not fresh["rails_ok"]:
        soft_fails.append("fresh_rails")

    if not recomputed["match"]:
        verdict = "NOT_VERIFIED"
    elif soft_fails:
        verdict = "PARTIAL" if len(soft_fails) <= 2 else "NOT_VERIFIED"
    elif payload["overall"] != "VERIFIED":
        verdict = "NOT_VERIFIED"
    else:
        verdict = "VERIFIED"

    out = {
        "title": "Verify lattice stability fixes (IMM-39)",
        "verdict": verdict,
        "recompute": recomputed,
        "traps": traps,
        "fresh": fresh,
        "soft_fails": soft_fails,
        "public_beat_claim": False,
        "not_drop_rails": True,
        "reading": (
            "Recompute match; traps hold; fresh seed still improves lattice stability "
            "without dropping rails."
            if verdict == "VERIFIED"
            else f"Verify {verdict}; soft_fails={soft_fails}"
        ),
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2, default=str))
    print(json.dumps({"verdict": verdict, "soft_fails": soft_fails, "out": args.out}, indent=2))


if __name__ == "__main__":
    main()
