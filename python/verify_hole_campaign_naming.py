#!/usr/bin/env python3
"""Adversarial verify naming campaign: recompute gates; fresh seed on winner/all."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from experiment_emit_xprime_vs_lawid import catalog_matrix, pick_device
from experiment_hole_campaign_naming import (
    GATES,
    MECHS,
    check_gate,
    judge_mech,
    registered_pairs,
    run_mech,
    split_holdout,
)
from experiment_open_english_walks_compare import build_open_english_tokenizer


def main():
    ap = argparse.ArgumentParser()
    root = Path(__file__).resolve().parents[1]
    ap.add_argument("--fresh-seed", type=int, default=2)
    ap.add_argument("--words", default="/tmp/words_alpha.txt")
    ap.add_argument("--n-vocab", type=int, default=10000)
    ap.add_argument("--n-cabinets", type=int, default=256)
    ap.add_argument("--n-slots", type=int, default=16)
    ap.add_argument("--d", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--n-train-icl", type=int, default=2000)
    ap.add_argument(
        "--exp",
        default=str(root / "public" / "data" / "experiment_hole_campaign_naming.json"),
    )
    ap.add_argument(
        "--out",
        default=str(root / "public" / "data" / "verify_hole_campaign_naming.json"),
    )
    args = ap.parse_args()
    payload = json.loads(Path(args.exp).read_text())

    recompute = {m: judge_mech([r["metrics"] for r in payload["results"][m]["runs"]]) for m in MECHS}
    match = all(
        recompute[m]["verdict"] == payload["results"][m]["judgment"]["verdict"] for m in MECHS
    )
    src_ok = True
    for k, (metric, op, thr) in GATES.items():
        meta = payload["pre_registered_gates"][k]
        if meta["metric"] != metric or meta["op"] != op or meta["thr"] != thr:
            src_ok = False

    device = pick_device()
    ns = SimpleNamespace(epochs=args.epochs, n_train_icl=args.n_train_icl)
    fresh = {}
    for mech in MECHS:
        rng = np.random.default_rng(args.fresh_seed)
        tok, _ = build_open_english_tokenizer(
            Path(args.words), args.n_vocab, args.n_cabinets, args.n_slots, args.d, args.fresh_seed
        )
        known, held = split_holdout(registered_pairs(tok), rng, 0.25)
        m = run_mech(mech, tok, known, held, catalog_matrix(tok), device, rng, args.fresh_seed, ns)
        ok = all(check_gate(op, m[key], thr) for key, op, thr in GATES.values()) and m["mu_sigma_frozen"]
        fresh[mech] = {"metrics": m, "pass": ok, "verdict": "PASS" if ok else "FAIL"}

    winner = payload.get("winner")
    traps = {
        "gates_source_intact": src_ok,
        "judgment_recompute_match": match,
        "winner_consistent": (winner is None)
        or (payload["results"][winner]["judgment"]["verdict"] == "PASS"),
        "all_frozen_fresh": all(fresh[m]["metrics"]["mu_sigma_frozen"] for m in MECHS),
        "shuffle_dies_fresh": all(fresh[m]["metrics"]["shuffle_trap_addr"] <= 0.15 for m in MECHS),
    }
    verify_ok = all(traps.values())
    out = {
        "title": "Verify hole campaign naming",
        "verdict": "VERIFIED" if verify_ok else "NOT_VERIFIED",
        "traps": traps,
        "recompute_verdicts": {m: recompute[m]["verdict"] for m in MECHS},
        "fresh_verdicts": {m: fresh[m]["verdict"] for m in MECHS},
        "fresh_held": {m: fresh[m]["metrics"]["held_addr_acc"] for m in MECHS},
        "winner": winner,
        "device": str(device),
    }
    Path(args.out).write_text(json.dumps(out, indent=2))
    print(json.dumps({k: out[k] for k in ("verdict", "traps", "fresh_verdicts", "fresh_held", "winner")}, indent=2))
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
