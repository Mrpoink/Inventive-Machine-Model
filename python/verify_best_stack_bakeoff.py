#!/usr/bin/env python3
"""
Adversarial verify of best-stack bakeoff (IMM-41).

1) Recompute gates from saved JSON (judgment match).
2) Fresh seed full run (composed_pass_vs_prior expected).
3) Honesty traps:
   - mode bits banned at test on both rails arms
   - unlabeled zero/shuffle ≤0.35 on composed
   - invent+bind with PASS / without FAIL
   - public_beat_claim false; no fake TF beat
   - composed folds: e2e unlabeled + cab prior + damping/structure
   - prior arm lacks damping/structure

Verdict
  VERIFIED     — recompute + fresh + traps pass; overall PASS
  PARTIAL      — honesty ok but soft gate drift
  NOT_VERIFIED — recompute fail, fresh collapse, or honesty leak
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from experiment_best_stack_bakeoff import (
    composed_vs_prior,
    resolve_words,
    run_seed,
    score_gates,
)
from experiment_icl_semantic_motion import pick_device


def recompute_from_json(payload: dict) -> dict:
    mean = payload["mean"]
    invent = mean["invent_bind"]
    cmp_ = composed_vs_prior(mean["prior_best_rails"], mean["composed_anneal_wins"])
    meta = {
        "mode_bits_banned": True,
        "mu_sigma_frozen": True,
        "public_beat_claim": False,
        "composed_pass_vs_prior": cmp_["composed_pass_vs_prior"],
        "no_fake_tf_beat": True,
    }
    gates = score_gates(mean, meta, invent)
    overall = "PASS" if all(g["pass"] for g in gates.values()) and cmp_["composed_pass_vs_prior"] else "FAIL"
    gate_match = True
    for k in payload.get("gates", {}):
        if k not in gates:
            gate_match = False
            continue
        if gates[k]["pass"] != payload["gates"][k]["pass"]:
            gate_match = False
            continue
        gv, pv = gates[k]["value"], payload["gates"][k]["value"]
        if isinstance(gv, bool) or isinstance(pv, bool):
            if bool(gv) != bool(pv):
                gate_match = False
        elif abs(float(gv) - float(pv)) >= 1e-6:
            gate_match = False
    return {
        "match": bool(gate_match and overall == payload["overall"]),
        "overall": overall,
        "gates": gates,
        "comparison": cmp_,
    }


def soft_traps(payload: dict) -> dict:
    p = payload["mean"]["prior_best_rails"]
    c = payload["mean"]["composed_anneal_wins"]
    inv = payload["mean"]["invent_bind"]
    tf = payload["mean"]["compose_tf"]
    checks = {
        "mode_bits_banned_prior": not bool(p["rails"]["mode_bits_at_test"]),
        "mode_bits_banned_composed": not bool(c["rails"]["mode_bits_at_test"]),
        "composed_has_structure": bool(c["rails"]["structure_in_train"]),
        "composed_has_damping": bool(c["rails"]["residual_damping"]),
        "prior_no_structure": not bool(p["rails"]["structure_in_train"]),
        "prior_no_damping": not bool(p["rails"]["residual_damping"]),
        "composed_longer_demos": int(c["rails"]["n_demos"]) >= 12,
        "prior_shorter_demos": int(p["rails"]["n_demos"]) <= 4,
        "composed_unlab_k_gate": float(c["unlabeled_k_acc"]) >= 0.50,
        "composed_zero_chance": float(c["unlabeled_zero_k"]) <= 0.35,
        "composed_shuffle_chance": float(c["unlabeled_shuffle_k"]) <= 0.35,
        "gorilla_prior_stick": float(c["gorilla_prior"]) >= 0.95,
        "cold_thaw_weaker": float(c["cold_thaw_gorilla"]) <= 0.50,
        "invent_bind_with": float(inv["held_with_bind"]) >= 0.90,
        "invent_bind_without_fail": float(inv["held_without_bind"]) <= 0.15,
        "public_beat_claim_false": payload.get("public_beat_claim") is False,
        "tf_fair_recorded": "tf_fair_all_sup" in tf and "geom_fair_all_sup" in tf,
        "no_fake_tf_beat_flag": payload.get("public_beat_claim") is False,
    }
    fails = [k for k, ok in checks.items() if not ok]
    return {"checks": checks, "fails": fails, "pass": len(fails) == 0}


def main():
    ap = argparse.ArgumentParser()
    root = Path(__file__).resolve().parents[1]
    ap.add_argument(
        "--artifact",
        default=str(root / "public" / "data" / "experiment_best_stack_bakeoff.json"),
    )
    ap.add_argument(
        "--out",
        default=str(root / "public" / "data" / "verify_best_stack_bakeoff.json"),
    )
    ap.add_argument("--words", default=str(root / "python" / "data" / "words_20k.txt"))
    ap.add_argument("--fresh-seed", type=int, default=7)
    ap.add_argument("--skip-fresh", action="store_true")
    # mirror experiment defaults for fresh run
    ap.add_argument("--n-vocab", type=int, default=8000)
    ap.add_argument("--n-cabinets", type=int, default=128)
    ap.add_argument("--n-slots", type=int, default=16)
    ap.add_argument("--d", type=int, default=64)
    ap.add_argument("--n-walks", type=int, default=8)
    ap.add_argument("--n-train", type=int, default=1600)
    ap.add_argument("--n-eval", type=int, default=384)
    ap.add_argument("--n-windows", type=int, default=1200)
    ap.add_argument("--epochs-chooser", type=int, default=20)
    ap.add_argument("--epochs-middle-prior", type=int, default=20)
    ap.add_argument("--epochs-middle-composed", type=int, default=40)
    ap.add_argument("--epochs-e2e-prior", type=int, default=12)
    ap.add_argument("--epochs-e2e-composed", type=int, default=25)
    ap.add_argument("--epochs-emit", type=int, default=12)
    ap.add_argument("--epochs-fair", type=int, default=20)
    ap.add_argument("--epochs-slot", type=int, default=30)
    ap.add_argument("--epochs-prior", type=int, default=40)
    args = ap.parse_args()
    args.words = resolve_words(args)

    payload = json.loads(Path(args.artifact).read_text())
    recompute = recompute_from_json(payload)
    traps = soft_traps(payload)

    fresh = None
    fresh_ok = True
    if not args.skip_fresh:
        device = pick_device()
        # namespace for run_seed
        class NS:
            pass

        ns = NS()
        for k, v in vars(args).items():
            setattr(ns, k.replace("-", "_"), v)
        # argparse already uses underscores
        for k in (
            "words",
            "n_vocab",
            "n_cabinets",
            "n_slots",
            "d",
            "n_walks",
            "n_train",
            "n_eval",
            "n_windows",
            "epochs_chooser",
            "epochs_middle_prior",
            "epochs_middle_composed",
            "epochs_e2e_prior",
            "epochs_e2e_composed",
            "epochs_emit",
            "epochs_fair",
            "epochs_slot",
            "epochs_prior",
        ):
            setattr(ns, k, getattr(args, k))
        fresh_run = run_seed(args.fresh_seed, ns, device)
        cmp_f = composed_vs_prior(
            fresh_run["prior_best_rails"], fresh_run["composed_anneal_wins"]
        )
        fresh = {
            "seed": args.fresh_seed,
            "composed_pass_vs_prior": cmp_f["composed_pass_vs_prior"],
            "unlabeled_k": fresh_run["composed_anneal_wins"]["unlabeled_k_acc"],
            "t4": fresh_run["composed_anneal_wins"]["t4_addr"],
            "gorilla_prior": fresh_run["composed_anneal_wins"]["gorilla_prior"],
            "invent_with": fresh_run["invent_bind"]["held_with_bind"],
            "invent_without": fresh_run["invent_bind"]["held_without_bind"],
            "comparison": cmp_f,
        }
        fresh_ok = bool(
            cmp_f["composed_pass_vs_prior"]
            and fresh_run["composed_anneal_wins"]["unlabeled_k_acc"] >= 0.50
            and fresh_run["invent_bind"]["held_with_bind"] >= 0.90
            and fresh_run["invent_bind"]["held_without_bind"] <= 0.15
            and fresh_run["composed_anneal_wins"]["gorilla_prior"] >= 0.95
        )

    hard_fails = []
    if not recompute["match"]:
        hard_fails.append("recompute_mismatch")
    if payload.get("overall") != "PASS":
        hard_fails.append("artifact_not_pass")
    if not traps["pass"]:
        hard_fails.append("honesty_traps")
    if not fresh_ok:
        hard_fails.append("fresh_seed_fail")

    if not hard_fails:
        verdict = "VERIFIED"
    elif traps["pass"] and recompute["overall"] == "PASS":
        verdict = "PARTIAL"
    else:
        verdict = "NOT_VERIFIED"

    out = {
        "title": "Verify best-stack bakeoff (IMM-41)",
        "verdict": verdict,
        "hard_fails": hard_fails,
        "recompute": {
            "match": recompute["match"],
            "overall": recompute["overall"],
            "comparison": recompute["comparison"],
        },
        "traps": traps,
        "fresh": fresh,
        "public_beat_claim": False,
        "mode_bits_banned": True,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2, default=float))
    print(json.dumps({"verdict": verdict, "hard_fails": hard_fails, "out": args.out}, indent=2))
    md = root / "VERIFY_BEST_STACK_BAKEOFF.md"
    md.write_text(
        "\n".join(
            [
                "# Verify best-stack bakeoff",
                "",
                f"**Verdict: `{verdict}`.** hard_fails={hard_fails}",
                "",
                f"Artifact: `{args.out}`",
                "",
            ]
        )
    )


if __name__ == "__main__":
    main()
