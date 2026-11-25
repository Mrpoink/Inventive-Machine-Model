#!/usr/bin/env python3
"""Adversarial verify constrained multi-step emit: recompute gates; fresh seed; traps."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from experiment_constrained_emit_multistep import (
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
    ap.add_argument("--epochs-middle", type=int, default=30)
    ap.add_argument("--epochs-emit", type=int, default=40)
    ap.add_argument("--fresh-seed", type=int, default=2)
    ap.add_argument("--words", default="/tmp/words_alpha.txt")
    ap.add_argument("--n-vocab", type=int, default=10000)
    ap.add_argument("--n-cabinets", type=int, default=256)
    ap.add_argument("--n-slots", type=int, default=16)
    ap.add_argument("--d", type=int, default=64)
    ap.add_argument("--n-per-law", type=int, default=600)
    ap.add_argument("--n-eval", type=int, default=512)
    ap.add_argument(
        "--exp",
        default=str(root / "public" / "data" / "experiment_constrained_emit_multistep.json"),
    )
    ap.add_argument(
        "--out",
        default=str(root / "public" / "data" / "verify_constrained_emit_multistep.json"),
    )
    args = ap.parse_args()
    payload = json.loads(Path(args.exp).read_text())

    recomputed = judge([r["metrics"] for r in payload["runs"]])
    match = recomputed["verdict"] == payload["judgment"]["verdict"]
    gate_keys = list(GATES.keys()) + ["law_beats_raw", "law_beats_snap", "mu_sigma_frozen"]
    gate_match = all(
        recomputed["gates"][k]["pass"] == payload["judgment"]["gates"][k]["pass"]
        for k in gate_keys
    )
    src_ok = True
    for k, (arm, metric, op, thr) in GATES.items():
        meta = payload["pre_registered_gates"][k]
        if meta["arm"] != arm or meta["metric"] != metric or meta["op"] != op or meta["thr"] != thr:
            src_ok = False

    class NS:
        pass

    ns = NS()
    ns.words = args.words
    ns.n_vocab = args.n_vocab
    ns.n_cabinets = args.n_cabinets
    ns.n_slots = args.n_slots
    ns.d = args.d
    ns.n_per_law = args.n_per_law
    ns.n_eval = args.n_eval
    ns.epochs_middle = args.epochs_middle
    ns.epochs_emit = args.epochs_emit

    device = pick_device()
    fresh = run_seed(args.fresh_seed, ns, device)
    fm = fresh["metrics"]

    fresh_ok = True
    for name, (arm, key, op, thr) in GATES.items():
        if not check_gate(op, fm[arm][key], thr):
            fresh_ok = False
    if fm["law_beats_raw_gap"] < 0.40 or fm["law_beats_snap_gap"] < 0.40:
        fresh_ok = False
    if not fm["mu_sigma_frozen"]:
        fresh_ok = False

    traps = {
        "fresh_B_t1": fm["B"]["t1_addr"] >= 0.90,
        "fresh_B_t4": fm["B"]["t4_addr"] >= 0.75,
        "fresh_A_raw_fails": fm["A"]["raw_yhat_addr"] <= 0.40,
        "fresh_A_snap_fails": fm["A"]["snap_yhat_addr"] <= 0.40,
        "fresh_A_free_t3_fails": fm["A"]["free_rollout_t3_addr"] <= 0.40,
        "fresh_law_beats_raw": fm["law_beats_raw_gap"] >= 0.40,
        "fresh_law_beats_snap": fm["law_beats_snap_gap"] >= 0.40,
        "fresh_zero": fm["B"]["zero_addr"] <= 0.08,
        "fresh_shuffle": fm["B"]["shuffle_addr"] <= 0.20,
        "fresh_wrong_rebuild": fm["B"]["wrong_rebuild_addr"] <= 0.25,
        "fresh_frozen": bool(fm["mu_sigma_frozen"]),
        "snap_encode_not_gold": fm["A"]["snap_encode_match_gold"] <= 0.50,
        "no_public_beat_claim": payload.get("public_beat_claim") is False,
        "continuity_not_overclaimed": payload.get("continuity_with_published") is False
        or payload.get("public_beat_claim") is False,
    }

    if src_ok and recomputed["verdict"] == "VERIFIED" and fresh_ok and all(traps.values()):
        verdict = "VERIFIED"
    elif src_ok and recomputed["verdict"] in ("VERIFIED", "PARTIAL"):
        core_fresh = all(
            check_gate(GATES[k][2], fm[GATES[k][0]][GATES[k][1]], GATES[k][3])
            for k in CORE_GATES
            if k in GATES
        )
        core_fresh = (
            core_fresh
            and fm["law_beats_raw_gap"] >= 0.40
            and fm["law_beats_snap_gap"] >= 0.40
            and bool(fm["mu_sigma_frozen"])
        )
        if fresh_ok and all(traps.values()) and recomputed["verdict"] == "VERIFIED":
            verdict = "VERIFIED"
        elif core_fresh and sum(traps.values()) >= len(traps) - 2:
            verdict = "PARTIAL"
        else:
            verdict = "NOT_VERIFIED"
    else:
        verdict = "NOT_VERIFIED"

    out = {
        "title": "Verify constrained multi-step emit",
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
            "B": {k: fm["B"][k] for k in fm["B"] if not k.endswith("_n")},
            "C": fm["C"],
            "law_beats_raw_gap": fm["law_beats_raw_gap"],
            "law_beats_snap_gap": fm["law_beats_snap_gap"],
            "mu_sigma_frozen": fm["mu_sigma_frozen"],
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
