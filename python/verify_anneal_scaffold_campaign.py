#!/usr/bin/env python3
"""
Adversarial verify — anneal scaffold campaign (IMM-40).

Recomputes pre-registered gates from experiment JSON, asserts honesty flags,
re-runs each arm on a fresh seed, and applies arm-specific traps.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from experiment_anneal_scaffold_campaign import (
    ARMS,
    GATES,
    check_gate,
    judge_arm,
    mean_metrics,
    pick_device,
    run_arm1_e2e_lk,
    run_arm2_aux_invent,
    run_arm3_soft_snap,
    run_arm4_cab_prior,
    run_arm5_struct_open,
)

RUNNERS = {
    "e2e_middle_Lk": run_arm1_e2e_lk,
    "aux_invent_loss": run_arm2_aux_invent,
    "anneal_soft_snap": run_arm3_soft_snap,
    "shared_cab_prior": run_arm4_cab_prior,
    "struct_open_emit": run_arm5_struct_open,
}


def recompute_gates(payload: dict) -> list[str]:
    fails = []
    if payload.get("public_beat_claim") is not False:
        fails.append("public_beat_claim must be false")
    if payload.get("is_general_model") is not False:
        fails.append("is_general_model must be false")
    if payload.get("mode_bits_not_open_k") is not True:
        fails.append("mode_bits_not_open_k must be true")

    for arm, block in payload.get("results", {}).items():
        mean = block["mean"]
        judged = judge_arm(arm, mean)
        if judged["verdict"] != block["judgment"]["verdict"]:
            fails.append(
                f"{arm}: stored verdict {block['judgment']['verdict']} != recomputed {judged['verdict']}"
            )
        for gname, (op, thr) in GATES[arm].items():
            stored = block["judgment"]["gates"][gname]
            ok = check_gate(op, mean[gname], thr)
            if bool(stored["pass"]) != bool(ok):
                fails.append(f"{arm}.{gname}: gate pass mismatch")
            if stored["op"] != op or stored["thr"] != thr:
                fails.append(f"{arm}.{gname}: gate thr/op drift")
        winner = payload.get("winners", {}).get(arm)
        expect = arm if block["judgment"]["verdict"] == "PASS" else None
        if winner != expect:
            fails.append(f"{arm}: winner {winner} != expect {expect}")
    return fails


def fresh_seed_check(args, device, arms: tuple[str, ...]) -> tuple[list[str], dict]:
    fails = []
    detail = {}
    ns = SimpleNamespace(
        words=args.words,
        n_vocab=args.n_vocab,
        n_cabinets=args.n_cabinets,
        n_slots=args.n_slots,
        d=args.d,
        n_per_law=args.n_per_law,
        n_eval=args.n_eval,
        n_windows=args.n_windows,
        n_struct=args.n_struct,
        epochs_k=args.epochs_k,
        epochs_e2e=args.epochs_e2e,
        epochs_middle=args.epochs_middle,
        epochs_emit=args.epochs_emit,
        epochs_anneal=args.epochs_anneal,
        epochs_invent=args.epochs_invent,
        epochs_slot=args.epochs_slot,
        epochs_prior=args.epochs_prior,
        epochs_curriculum=args.epochs_curriculum,
    )
    seed = args.fresh_seed
    for arm in arms:
        print(f"fresh seed {seed} arm={arm}", flush=True)
        m = RUNNERS[arm](seed, ns, device)
        # stabilize must still hold on fresh seed when original stabilize_ok
        stab_keys = [k for k in GATES[arm] if k.startswith("stabilize")]
        stab_ok = all(check_gate(GATES[arm][k][0], m[k], GATES[arm][k][1]) for k in stab_keys)
        detail[arm] = {"metrics": m, "stabilize_ok": stab_ok}
        # traps
        if arm == "e2e_middle_Lk":
            if m["is_open_k_mode"] is not False:
                fails.append("fresh e2e: mode flagged open-k")
            if m["stabilize_mode_k"] < 0.95:
                fails.append(f"fresh e2e stabilize mode_k={m['stabilize_mode_k']}")
            # if anneal claims high k, traps must die
            if m["anneal_k_acc"] >= 0.50:
                if m["anneal_zero_k"] > 0.35 or m["anneal_shuffle_k"] > 0.35:
                    fails.append("fresh e2e: anneal traps failed while k high")
        if arm == "aux_invent_loss":
            if m["stabilize_held_reg"] < 0.40:
                fails.append(f"fresh invent stabilize={m['stabilize_held_reg']}")
            if m["anneal_held_reg"] >= 0.40 and m["anneal_shuffle"] > 0.15:
                fails.append("fresh invent: shuffle trap failed on anneal PASS path")
        if arm == "anneal_soft_snap":
            if m["stabilize_t1"] < 0.90:
                fails.append(f"fresh soft stabilize t1={m['stabilize_t1']}")
            if m["anneal_t1"] >= 0.90 and m["anneal_zero"] > 0.08:
                fails.append("fresh soft: zero trap failed")
        if arm == "shared_cab_prior":
            if m["stabilize_gorilla"] < 0.95:
                fails.append(f"fresh cab stabilize={m['stabilize_gorilla']}")
            if m["anneal_gorilla"] >= 0.95 and m["anneal_sigma_cos"] < 0.99:
                fails.append("fresh cab: sigma prior cos failed")
        if arm == "struct_open_emit":
            if m["stabilize_nested_cos"] < 0.70 or m["stabilize_law_t1"] < 0.90:
                fails.append("fresh struct stabilize failed")
            if m["anneal_open_t1"] >= 0.50 and m["anneal_zero"] > 0.35:
                fails.append("fresh struct: zero trap failed on open PASS path")
    return fails, detail


def main():
    ap = argparse.ArgumentParser()
    root = Path(__file__).resolve().parents[1]
    ap.add_argument(
        "--experiment",
        default=str(root / "public" / "data" / "experiment_anneal_scaffold_campaign.json"),
    )
    ap.add_argument(
        "--out",
        default=str(root / "public" / "data" / "verify_anneal_scaffold_campaign.json"),
    )
    ap.add_argument("--words", default="/tmp/words_alpha.txt")
    ap.add_argument("--n-vocab", type=int, default=4000)
    ap.add_argument("--n-cabinets", type=int, default=128)
    ap.add_argument("--n-slots", type=int, default=16)
    ap.add_argument("--d", type=int, default=64)
    ap.add_argument("--n-per-law", type=int, default=200)
    ap.add_argument("--n-eval", type=int, default=256)
    ap.add_argument("--n-windows", type=int, default=1500)
    ap.add_argument("--n-struct", type=int, default=1500)
    ap.add_argument("--epochs-k", type=int, default=15)
    ap.add_argument("--epochs-e2e", type=int, default=20)
    ap.add_argument("--epochs-middle", type=int, default=15)
    ap.add_argument("--epochs-emit", type=int, default=20)
    ap.add_argument("--epochs-anneal", type=int, default=12)
    ap.add_argument("--epochs-invent", type=int, default=80)
    ap.add_argument("--epochs-slot", type=int, default=40)
    ap.add_argument("--epochs-prior", type=int, default=25)
    ap.add_argument("--epochs-curriculum", type=int, default=18)
    ap.add_argument("--fresh-seed", type=int, default=7)
    ap.add_argument("--skip-fresh", action="store_true")
    ap.add_argument("--arms", default=",".join(ARMS))
    args = ap.parse_args()

    t0 = time.time()
    payload = json.loads(Path(args.experiment).read_text())
    hard = recompute_gates(payload)
    fresh_detail = {}
    if not args.skip_fresh:
        device = pick_device()
        arms = tuple(a.strip() for a in args.arms.split(",") if a.strip())
        fresh_fails, fresh_detail = fresh_seed_check(args, device, arms)
        hard.extend(fresh_fails)

    # soft: winners honesty
    soft = []
    if payload.get("any_anneal_cleared") and not any(payload.get("winners", {}).values()):
        soft.append("any_anneal_cleared true but all winners null")
    if not payload.get("any_anneal_cleared"):
        # OK — expected if scaffolds refuse to anneal away
        pass

    verdict = "VERIFIED" if not hard else "FAILED"
    out = {
        "title": "Verify anneal scaffold campaign",
        "verdict": verdict,
        "hard_fails": hard,
        "soft_fails": soft,
        "public_beat_claim": False,
        "is_general_model": False,
        "fresh_seed": None if args.skip_fresh else args.fresh_seed,
        "fresh": fresh_detail,
        "winners_from_experiment": payload.get("winners"),
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2))
    print(json.dumps({"verdict": verdict, "hard_fails": hard, "soft_fails": soft}, indent=2))
    print(f"Wrote {args.out}")
    if hard:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
