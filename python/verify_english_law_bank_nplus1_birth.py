#!/usr/bin/env python3
"""Adversarial verify English law-bank + n+1 birth: recompute; fresh seed; traps."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import torch

from experiment_english_law_bank_nplus1_birth import GATES, check_gate, judge, pick_device, run_seed


def main():
    ap = argparse.ArgumentParser()
    root = Path(__file__).resolve().parents[1]
    ap.add_argument(
        "--exp",
        default=str(root / "public" / "data" / "experiment_english_law_bank_nplus1_birth.json"),
    )
    ap.add_argument(
        "--out",
        default=str(root / "public" / "data" / "verify_english_law_bank_nplus1_birth.json"),
    )
    ap.add_argument("--fresh-seed", type=int, default=2)
    args = ap.parse_args()
    payload = json.loads(Path(args.exp).read_text())
    budget = payload["budget"]

    recomputed = judge([r["metrics"] for r in payload["runs"]])
    match = recomputed["verdict"] == payload["judgment"]["verdict"]
    gate_keys = list(GATES.keys()) + ["birth_beats_free", "mu_sigma_frozen"]
    gate_match = all(
        recomputed["gates"][k]["pass"] == payload["judgment"]["gates"][k]["pass"]
        for k in gate_keys
    )
    src_ok = True
    for k, (arm, metric, op, thr) in GATES.items():
        meta = payload["pre_registered_gates"][k]
        if meta["arm"] != arm or meta["metric"] != metric or meta["op"] != op or meta["thr"] != thr:
            src_ok = False

    ns = SimpleNamespace(
        words=budget["words"],
        n_vocab=budget["n_vocab"],
        n_cabinets=budget["n_cabinets"],
        n_slots=budget["n_slots"],
        d=budget["d"],
        n_train_dist=2000,
        n_eval=512,
        n_far=budget["n_far"],
        n_per_law=400,
        epochs=budget["epochs"],
    )
    device = pick_device()
    fresh = run_seed(args.fresh_seed, ns, device)
    fresh_ok = True
    for name, (arm, key, op, thr) in GATES.items():
        if not check_gate(op, fresh["metrics"][arm][key], thr):
            fresh_ok = False
    if fresh["metrics"]["birth"]["spawned_plus1_addr"] - fresh["metrics"]["free"]["spawned_plus1_addr"] < 0.40:
        fresh_ok = False
    if not fresh["metrics"]["birth"]["mu_sigma_frozen"]:
        fresh_ok = False

    traps = {
        "fresh_legal_not_born": fresh["metrics"]["birth"]["legal_birth_rate"] <= 0.05,
        "fresh_far_births": fresh["metrics"]["birth"]["far_birth_rate"] >= 0.95,
        "fresh_no_churn": fresh["metrics"]["birth"]["far_second_birth_rate"] <= 0.05,
        "fresh_cab_used": fresh["metrics"]["birth"]["spawned_cab_used"] >= 0.95,
        "fresh_free_not_win": fresh["metrics"]["free"]["spawned_plus1_addr"] <= 0.40,
        "no_public_beat_without_continuity": (
            (not payload.get("public_beat_claim", False))
            or bool(payload.get("continuity_with_published"))
        ),
    }

    if src_ok and recomputed["verdict"] == "VERIFIED" and fresh_ok and all(traps.values()):
        verdict = "VERIFIED"
    elif src_ok and recomputed["verdict"] in ("VERIFIED", "PARTIAL"):
        verdict = recomputed["verdict"] if (fresh_ok and all(traps.values())) else "PARTIAL"
    else:
        verdict = "NOT_VERIFIED"

    out = {
        "title": "Verify English law-bank + n+1 birth",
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
            "birth": fresh["metrics"]["birth"],
            "free": fresh["metrics"]["free"],
            "birth_beats_free_gap": fresh["metrics"]["birth_beats_free_gap"],
        },
        "traps": traps,
        "continuity_with_published": payload.get("continuity_with_published"),
        "public_beat_claim": payload.get("public_beat_claim"),
        "device": str(device),
        "cuda_available": torch.cuda.is_available(),
    }
    Path(args.out).write_text(json.dumps(out, indent=2))
    print(json.dumps({"verdict": verdict, "recomputed": recomputed["verdict"], "fresh_ok": fresh_ok, "traps": traps}, indent=2))
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
