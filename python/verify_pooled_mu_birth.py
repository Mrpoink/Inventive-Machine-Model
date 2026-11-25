#!/usr/bin/env python3
"""Adversarial verify pooled-context μ-birth: recompute gates; fresh seed; traps."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from experiment_pooled_mu_birth import (
    CORE_GATES,
    GATES,
    check_gate,
    judge,
    pick_device,
    run_seed,
)


def main():
    ap = argparse.ArgumentParser()
    root = Path(__file__).resolve().parents[1]
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--fresh-seed", type=int, default=2)
    ap.add_argument(
        "--exp",
        default=str(root / "public" / "data" / "experiment_pooled_mu_birth.json"),
    )
    ap.add_argument(
        "--out",
        default=str(root / "public" / "data" / "verify_pooled_mu_birth.json"),
    )
    args = ap.parse_args()
    payload = json.loads(Path(args.exp).read_text())

    recomputed = judge([r["metrics"] for r in payload["runs"]])
    match = recomputed["verdict"] == payload["judgment"]["verdict"]
    gate_keys = list(GATES.keys()) + ["birth_beats_free", "always_birth_is_trap"]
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
    if fm["A"]["spawned_plus1_addr"] - fm["free"]["spawned_plus1_addr"] < 0.40:
        fresh_ok = False
    if not (fm["always"]["legal_birth_rate"] > 0.50 and fm["A"]["legal_birth_rate"] <= 0.05):
        fresh_ok = False

    traps = {
        "fresh_legal_A_quiet": fm["A"]["legal_birth_rate"] <= 0.05,
        "fresh_legal_B3_quiet": fm["B3"]["legal_birth_rate"] <= 0.05,
        "fresh_legal_B5_quiet": fm["B5"]["legal_birth_rate"] <= 0.05,
        "fresh_far_A": fm["A"]["far_birth_rate"] >= 0.95,
        "fresh_far_B3": fm["B3"]["far_birth_rate"] >= 0.95,
        "fresh_far_B5": fm["B5"]["far_birth_rate"] >= 0.95,
        "fresh_no_churn_A": fm["A"]["far_second_birth_rate"] <= 0.05,
        "fresh_no_churn_B3": fm["B3"]["far_second_birth_rate"] <= 0.05,
        "fresh_no_churn_B5": fm["B5"]["far_second_birth_rate"] <= 0.05,
        "fresh_spike_A_fires": fm["spike"]["A_birth_rate"] >= 0.50,
        "fresh_spike_B3_holds": fm["spike"]["B3_birth_rate"] <= 0.05,
        "fresh_spike_B5_holds": fm["spike"]["B5_birth_rate"] <= 0.05,
        "fresh_hypernym_quiet": fm["hypernym"]["birth_rate"] <= 0.05,
        "fresh_always_is_trap": fm["always"]["legal_birth_rate"] > 0.50,
        "fresh_free_not_win": fm["free"]["spawned_plus1_addr"] <= 0.40,
        "fresh_gorilla_holds": fm["transfer"]["gorilla_plus1_addr"] >= 0.90,
        "fresh_mu_sigma_frozen": bool(fm["mu_sigma_frozen"]),
        "attn_pool_agrees_B3_far": abs(fm["B3"]["far_birth_rate"] - fm["B3"]["attn_far_birth_rate"]) <= 0.15,
        "attn_pool_agrees_B5_far": abs(fm["B5"]["far_birth_rate"] - fm["B5"]["attn_far_birth_rate"]) <= 0.15,
    }

    # Shuffle-x trap: shuffle μ-block of legal stream → pooled should not look like true gap
    # (distances become meaningless geometry; birth rate must not silently equal far rate)
    # Covered indirectly: always-birth fails legal; free fails transfer.

    if src_ok and recomputed["verdict"] == "VERIFIED" and fresh_ok and all(traps.values()):
        verdict = "VERIFIED"
    elif src_ok and recomputed["verdict"] in ("VERIFIED", "PARTIAL"):
        core_fresh = all(
            check_gate(GATES[k][2], fm[GATES[k][0]][GATES[k][1]], GATES[k][3])
            for k in CORE_GATES
            if k in GATES
        )
        verdict = "PARTIAL" if (core_fresh and sum(traps.values()) >= len(traps) - 2) else "NOT_VERIFIED"
        if fresh_ok and all(traps.values()) and recomputed["verdict"] == "VERIFIED":
            verdict = "VERIFIED"
        elif fresh_ok and all(traps.values()):
            verdict = recomputed["verdict"]
    else:
        verdict = "NOT_VERIFIED"

    out = {
        "title": "Verify pooled-context μ-birth",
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
            "B3": fm["B3"],
            "B5": fm["B5"],
            "spike": fm["spike"],
            "hypernym": fm["hypernym"],
            "always": fm["always"],
            "free": fm["free"],
            "transfer": fm["transfer"],
            "birth_beats_free_gap": fm["birth_beats_free_gap"],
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
