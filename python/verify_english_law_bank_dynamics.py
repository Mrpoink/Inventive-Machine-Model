#!/usr/bin/env python3
"""Adversarial verify English law-bank dynamics: recompute gates; fresh seed; traps."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import torch

from experiment_english_law_bank_dynamics import GATES, check_gate, judge, pick_device, run_seed


def main():
    ap = argparse.ArgumentParser()
    root = Path(__file__).resolve().parents[1]
    ap.add_argument(
        "--exp",
        default=str(root / "public" / "data" / "experiment_english_law_bank_dynamics.json"),
    )
    ap.add_argument(
        "--out",
        default=str(root / "public" / "data" / "verify_english_law_bank_dynamics.json"),
    )
    ap.add_argument("--fresh-seed", type=int, default=2)
    args = ap.parse_args()
    payload = json.loads(Path(args.exp).read_text())
    budget = payload["budget"]

    recomputed = judge([r["metrics"] for r in payload["runs"]])
    match = recomputed["verdict"] == payload["judgment"]["verdict"]
    gate_keys = list(GATES.keys()) + ["mode_beats_free", "mu_sigma_frozen"]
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
        n_per_law=budget["n_per_law"],
        n_eval=512,
        epochs=budget["epochs"],
    )
    device = pick_device()
    fresh = run_seed(args.fresh_seed, ns, device)
    fresh_ok = True
    for name, (arm, key, op, thr) in GATES.items():
        if not check_gate(op, fresh["metrics"][arm][key], thr):
            fresh_ok = False
    if fresh["metrics"]["mode"]["gorilla_addr"] - fresh["metrics"]["free"]["gorilla_addr"] < 0.40:
        fresh_ok = False
    if not fresh["metrics"]["mu_sigma_frozen"]:
        fresh_ok = False

    traps = {
        "fresh_wrong_law": fresh["metrics"]["mode"]["wrong_law_addr"] <= 0.25,
        "fresh_zero": fresh["metrics"]["mode"]["zero_addr"] <= 0.08,
        "fresh_free_not_win": fresh["metrics"]["free"]["gorilla_addr"] <= 0.40,
        "fresh_frozen": fresh["metrics"]["mu_sigma_frozen"],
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
        "title": "Verify English law-bank next-idea dynamics",
        "verdict": verdict,
        "gates_match_file": gate_match,
        "verdict_match_file": match,
        "pre_registered_gates_intact": src_ok,
        "file_judgment": payload["judgment"]["verdict"],
        "recomputed_judgment": recomputed["verdict"],
        "recomputed_gates": {k: v["pass"] for k, v in recomputed["gates"].items()},
        "fresh_seed": args.fresh_seed,
        "fresh_all_gates_pass": fresh_ok,
        "fresh_metrics": fresh["metrics"],
        "traps": traps,
        "continuity_with_published": payload.get("continuity_with_published"),
        "public_beat_claim": payload.get("public_beat_claim"),
        "device": str(device),
        "cuda_available": torch.cuda.is_available(),
    }
    Path(args.out).write_text(json.dumps(out, indent=2))
    print(
        json.dumps(
            {"verdict": verdict, "recomputed": recomputed["verdict"], "fresh_ok": fresh_ok, "traps": traps},
            indent=2,
        )
    )
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
