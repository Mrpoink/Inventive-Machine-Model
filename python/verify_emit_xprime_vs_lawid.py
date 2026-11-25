#!/usr/bin/env python3
"""Adversarial verify emit A/B after rebuild: recompute gates; fresh seed; traps."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from experiment_emit_xprime_vs_lawid import (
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
    ap.add_argument("--words", default="/tmp/words_alpha.txt")
    ap.add_argument("--n-vocab", type=int, default=10000)
    ap.add_argument("--n-cabinets", type=int, default=256)
    ap.add_argument("--n-slots", type=int, default=16)
    ap.add_argument("--d", type=int, default=64)
    ap.add_argument("--n-per-law", type=int, default=600)
    ap.add_argument("--n-eval", type=int, default=512)
    ap.add_argument("--epochs-middle", type=int, default=30)
    ap.add_argument("--epochs-emit", type=int, default=40)
    ap.add_argument("--fresh-seed", type=int, default=2)
    ap.add_argument(
        "--exp",
        default=str(root / "public" / "data" / "experiment_emit_xprime_vs_lawid.json"),
    )
    ap.add_argument(
        "--out",
        default=str(root / "public" / "data" / "verify_emit_xprime_vs_lawid.json"),
    )
    args = ap.parse_args()
    payload = json.loads(Path(args.exp).read_text())

    recomputed = judge([r["metrics"] for r in payload["runs"]])
    match = recomputed["verdict"] == payload["judgment"]["verdict"]
    gate_keys = list(GATES.keys()) + ["mu_sigma_frozen"]
    gate_match = all(
        recomputed["gates"][k]["pass"] == payload["judgment"]["gates"][k]["pass"]
        for k in gate_keys
    )

    src_ok = True
    for k, (arm, metric, op, thr) in GATES.items():
        meta = payload["pre_registered_gates"][k]
        if meta["arm"] != arm or meta["metric"] != metric or meta["op"] != op or meta["thr"] != thr:
            src_ok = False

    continuity = bool(payload.get("continuity_with_published"))
    public_beat = bool(payload.get("public_beat_claim"))

    device = pick_device()
    # reuse argparse namespace shape expected by run_seed
    fresh = run_seed(args.fresh_seed, args, device)
    fresh_ok = bool(fresh["metrics"]["mu_sigma_frozen"])
    for name, (arm, key, op, thr) in GATES.items():
        if not check_gate(op, fresh["metrics"][arm][key], thr):
            fresh_ok = False

    traps = {
        "fresh_A_zero": fresh["metrics"]["A"]["zero_addr"] <= 0.08,
        "fresh_A_shuffle": fresh["metrics"]["A"]["shuffle_addr"] <= 0.20,
        "fresh_A_wrong_rebuild": fresh["metrics"]["A"]["wrong_rebuild_addr"] <= 0.25,
        "fresh_B_zero": fresh["metrics"]["B"]["zero_addr"] <= 0.08,
        "fresh_B_shuffle": fresh["metrics"]["B"]["shuffle_addr"] <= 0.20,
        "fresh_B_wrong_rebuild": fresh["metrics"]["B"]["wrong_rebuild_addr"] <= 0.25,
        "fresh_B_lawid_alone_dies": fresh["metrics"]["B"]["zero_x_with_k_addr"] <= 0.15,
        "fresh_B_wrong_rebuild_gold_k_dies": fresh["metrics"]["B"]["wrong_rebuild_gold_k_addr"]
        <= 0.25,
        "fresh_mu_sigma_frozen": bool(fresh["metrics"]["mu_sigma_frozen"]),
        "no_public_beat_claim": public_beat is False,
        "continuity_flag_honest": (not continuity)
        or (
            payload.get("budget", {}).get("n_vocab") == 20000
            and payload.get("budget", {}).get("n_cabinets") == 256
        ),
    }

    core_file_ok = all(recomputed["gates"][k]["pass"] for k in CORE_GATES)

    if (
        src_ok
        and match
        and gate_match
        and recomputed["verdict"] == "VERIFIED"
        and fresh_ok
        and all(traps.values())
    ):
        verdict = "VERIFIED"
    elif src_ok and recomputed["verdict"] in ("VERIFIED", "PARTIAL") and core_file_ok:
        if fresh_ok and all(traps.values()) and recomputed["verdict"] == "VERIFIED":
            verdict = "VERIFIED"
        else:
            verdict = "PARTIAL"
    else:
        verdict = "NOT_VERIFIED"

    out = {
        "title": "Verify emit A/B after lattice rebuild",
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
        "continuity_with_published": continuity,
        "public_beat_claim": public_beat,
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
                "traps": traps,
                "continuity_with_published": continuity,
                "public_beat_claim": public_beat,
            },
            indent=2,
        )
    )
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
