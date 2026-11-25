#!/usr/bin/env python3
"""Adversarial verify IMM-2: recompute pre-registered gates; fresh seed; traps."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from experiment_imm2_attn_gated_motion import GATES, check_gate, judge, pick_device, run_seed


def main():
    ap = argparse.ArgumentParser()
    root = Path(__file__).resolve().parents[1]
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--fresh-seed", type=int, default=2)
    ap.add_argument(
        "--exp",
        default=str(root / "public" / "data" / "experiment_imm2_attn_gated_motion.json"),
    )
    ap.add_argument(
        "--out",
        default=str(root / "public" / "data" / "verify_imm2_attn_gated_motion.json"),
    )
    args = ap.parse_args()
    payload = json.loads(Path(args.exp).read_text())
    recomputed = judge([r["metrics"] for r in payload["runs"]])
    match = recomputed["verdict"] == payload["judgment"]["verdict"]
    gate_keys = list(GATES.keys()) + ["A_beats_B_gorilla"]
    gate_match = all(
        recomputed["gates"][k]["pass"] == payload["judgment"]["gates"][k]["pass"]
        for k in gate_keys
    )

    src_gates_ok = True
    for k, (arm, metric, op, thr) in GATES.items():
        meta = payload["pre_registered_gates"][k]
        if meta["arm"] != arm or meta["metric"] != metric or meta["op"] != op or meta["thr"] != thr:
            src_gates_ok = False

    device = pick_device()
    fresh = run_seed(args.fresh_seed, args.epochs, device)
    fresh_ok = True
    for name, (arm, key, op, thr) in GATES.items():
        if not check_gate(op, fresh["metrics"][arm][key], thr):
            fresh_ok = False
    if fresh["metrics"]["A"]["gorilla_addr"] - fresh["metrics"]["B"]["gorilla_t1_addr"] < 0.40:
        fresh_ok = False

    # Trap: wrong-law must stay below threshold on fresh
    traps = {
        "fresh_A_wrong_law": fresh["metrics"]["A"]["wrong_law_addr"] <= 0.25,
        "fresh_A_zero": fresh["metrics"]["A"]["zero_addr"] <= 0.08,
        "fresh_B_dies_t2": fresh["metrics"]["B"]["duck_t2_addr"] <= 0.25,
    }

    if match and gate_match and src_gates_ok and recomputed["verdict"] == "VERIFIED" and fresh_ok and all(traps.values()):
        verdict = "VERIFIED"
    elif recomputed["verdict"] in ("VERIFIED", "PARTIAL") and src_gates_ok:
        verdict = "PARTIAL"
    else:
        verdict = "NOT_VERIFIED"

    out = {
        "title": "Verify IMM-2 attention-gated motion",
        "verdict": verdict,
        "gates_match_file": gate_match,
        "verdict_match_file": match,
        "pre_registered_gates_intact": src_gates_ok,
        "file_judgment": payload["judgment"]["verdict"],
        "recomputed_judgment": recomputed["verdict"],
        "recomputed_gates": {k: v["pass"] for k, v in recomputed["gates"].items()},
        "fresh_seed": args.fresh_seed,
        "fresh_all_gates_pass": fresh_ok,
        "fresh_metrics": fresh["metrics"],
        "traps": traps,
        "device": str(device),
        "cuda_available": torch.cuda.is_available(),
    }
    Path(args.out).write_text(json.dumps(out, indent=2))
    print(json.dumps({"verdict": verdict, "recomputed": recomputed["verdict"], "fresh_ok": fresh_ok, "traps": traps}, indent=2))
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
