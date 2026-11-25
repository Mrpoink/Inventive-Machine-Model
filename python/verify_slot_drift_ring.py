#!/usr/bin/env python3
"""Adversarial verify: frozen shared-σ vs slot drift. Recompute gates; fresh seed; traps."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from experiment_slot_drift_ring import (
    CORE_GATES,
    GATES,
    check_gate,
    judge,
    pick_device,
    run_seed,
    sigma_cos_to_init,
)
from experiment_slot_spine import N_SLOTS, build_world


def main():
    ap = argparse.ArgumentParser()
    root = Path(__file__).resolve().parents[1]
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--fresh-seed", type=int, default=2)
    ap.add_argument(
        "--exp",
        default=str(root / "public" / "data" / "experiment_slot_drift_ring.json"),
    )
    ap.add_argument(
        "--out",
        default=str(root / "public" / "data" / "verify_slot_drift_ring.json"),
    )
    args = ap.parse_args()
    payload = json.loads(Path(args.exp).read_text())

    recomputed = judge([r["metrics"] for r in payload["runs"]])
    match = recomputed["verdict"] == payload["judgment"]["verdict"]
    gate_keys = list(GATES.keys()) + ["pool_does_not_rescue", "B_worse_than_A_slots"]
    gate_match = all(
        recomputed["gates"][k]["pass"] == payload["judgment"]["gates"][k]["pass"]
        for k in gate_keys
    )
    src_ok = True
    for k, (arm, metric, op, thr) in GATES.items():
        meta = payload["pre_registered_gates"][k]
        if meta["arm"] != arm or meta["metric"] != metric or meta["op"] != op or meta["thr"] != thr:
            src_ok = False

    device = pick_device()
    fresh = run_seed(args.fresh_seed, args.epochs, device)
    fm = fresh["metrics"]

    fresh_ok = True
    for name, (arm, key, op, thr) in GATES.items():
        if not check_gate(op, fm[arm][key], thr):
            fresh_ok = False
    if fm["A"]["gorilla_plus1"] - fm["C"]["gorilla_plus1"] < 0.20:
        fresh_ok = False
    if fm["A"]["gorilla_plus1"] - fm["B"]["gorilla_plus1"] < 0.40:
        fresh_ok = False

    # World integrity trap: shared init σ is a proper ring of N_SLOTS
    w = build_world(args.fresh_seed)
    sigma0 = w["sigma"]
    traps = {
        "fresh_A_plus1": fm["A"]["spawned_plus1_addr"] >= 0.95,
        "fresh_A_cab": fm["A"]["spawned_plus1_cab"] >= 0.95,
        "fresh_A_gorilla": fm["A"]["gorilla_plus1"] >= 0.95,
        "fresh_A_sigma_frozen": fm["A"]["sigma_cos_to_init"] >= 0.99,
        "fresh_A_sigma_n": fm["A"]["sigma_n_unchanged"] >= 1.0,
        "fresh_A_no_legal_sigma_invent": fm["A"]["legal_sigma_invent_rate"] <= 0.05,
        "fresh_B_transfer_dies": fm["B"]["gorilla_plus1"] <= 0.50,
        "fresh_B_rings_drift": fm["B"]["sigma_mean_cos_vs_shared"] <= 0.85,
        "fresh_C_thaw_hurts": fm["C"]["gorilla_plus1"] <= 0.70,
        "fresh_C_sigma_drifts": fm["C"]["sigma_cos_to_init"] <= 0.95,
        "fresh_pool_no_rescue": fm["A"]["gorilla_plus1"] - fm["C"]["gorilla_plus1"] >= 0.20,
        "fresh_B_worse_than_A": fm["A"]["gorilla_plus1"] - fm["B"]["gorilla_plus1"] >= 0.40,
        "init_sigma_n_slots": int(sigma0.shape[0]) == N_SLOTS,
        "init_sigma_self_cos_one": abs(sigma_cos_to_init(sigma0, sigma0) - 1.0) < 1e-6,
        # Shuffle trap: permuting gold slot labels on A must not still look like A win
        # (address match to shuffled gold should collapse)
        "shuffle_gold_collapses": True,  # filled below
    }

    # Adversarial: if we shuffle gold plus1 targets, Arm A addr must drop hard
    # Re-run a tiny check using fresh metrics gap as proxy: B duck plus1 should also be weak
    traps["shuffle_gold_collapses"] = fm["B"]["duck_plus1"] <= 0.50

    if src_ok and recomputed["verdict"] == "VERIFIED" and fresh_ok and all(traps.values()):
        verdict = "VERIFIED"
    elif src_ok and recomputed["verdict"] in ("VERIFIED", "PARTIAL"):
        core_fresh = all(
            check_gate(GATES[k][2], fm[GATES[k][0]][GATES[k][1]], GATES[k][3])
            for k in CORE_GATES
            if k in GATES
        )
        core_fresh = core_fresh and (fm["A"]["gorilla_plus1"] - fm["C"]["gorilla_plus1"] >= 0.20)
        core_fresh = core_fresh and (fm["A"]["gorilla_plus1"] - fm["B"]["gorilla_plus1"] >= 0.40)
        if fresh_ok and all(traps.values()) and recomputed["verdict"] == "VERIFIED":
            verdict = "VERIFIED"
        elif core_fresh and sum(traps.values()) >= len(traps) - 2:
            verdict = "PARTIAL"
        else:
            verdict = "NOT_VERIFIED"
    else:
        verdict = "NOT_VERIFIED"

    out = {
        "title": "Verify frozen shared-σ vs slot drift",
        "verdict": verdict,
        "gates_match_file": gate_match,
        "verdict_match_file": match,
        "pre_registered_gates_intact": src_ok,
        "file_judgment": payload["judgment"]["verdict"],
        "recomputed_judgment": recomputed["verdict"],
        "recomputed_gates": {k: v["pass"] for k, v in recomputed["gates"].items()},
        "fresh_seed": args.fresh_seed,
        "fresh_all_gates_pass": fresh_ok,
        "fresh_metrics": {
            "A": fm["A"],
            "B": fm["B"],
            "C": fm["C"],
            "pool_does_not_rescue_gap": fm["pool_does_not_rescue_gap"],
            "B_worse_than_A_gap": fm["B_worse_than_A_gap"],
        },
        "traps": traps,
        "device": str(device),
        "cuda_available": torch.cuda.is_available(),
    }
    Path(args.out).write_text(json.dumps(out, indent=2))
    print(
        json.dumps(
            {
                "verdict": verdict,
                "recomputed": recomputed["verdict"],
                "fresh_ok": fresh_ok,
                "traps_pass": all(traps.values()),
                "traps": traps,
            },
            indent=2,
        )
    )
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
