#!/usr/bin/env python3
"""Adversarial verify query-only k campaign."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from experiment_emit_xprime_vs_lawid import check_gate, make_parent, pick_device
from experiment_hole_campaign_query_k import GATES, MECHS, judge_mech, run_mech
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
    ap.add_argument("--n-per-law", type=int, default=400)
    ap.add_argument("--n-eval", type=int, default=512)
    ap.add_argument("--epochs-middle", type=int, default=25)
    ap.add_argument("--epochs-chooser", type=int, default=30)
    ap.add_argument(
        "--exp",
        default=str(root / "public" / "data" / "experiment_hole_campaign_query_k.json"),
    )
    ap.add_argument(
        "--out",
        default=str(root / "public" / "data" / "verify_hole_campaign_query_k.json"),
    )
    args = ap.parse_args()
    payload = json.loads(Path(args.exp).read_text())
    recompute = {m: judge_mech([r["metrics"] for r in payload["results"][m]["runs"]]) for m in MECHS}
    match = all(recompute[m]["verdict"] == payload["results"][m]["judgment"]["verdict"] for m in MECHS)
    src_ok = all(
        payload["pre_registered_gates"][k]["thr"] == thr and payload["pre_registered_gates"][k]["op"] == op
        for k, (_, op, thr) in GATES.items()
    )

    class NS:
        pass

    ns = NS()
    ns.n_per_law = args.n_per_law
    ns.n_eval = args.n_eval
    ns.epochs_middle = args.epochs_middle
    ns.epochs_chooser = args.epochs_chooser

    device = pick_device()
    fresh = {}
    for mech in MECHS:
        rng = np.random.default_rng(args.fresh_seed)
        tok, _ = build_open_english_tokenizer(
            Path(args.words), args.n_vocab, args.n_cabinets, args.n_slots, args.d, args.fresh_seed
        )
        m = run_mech(mech, tok, make_parent(tok.n_cabinets), device, rng, args.fresh_seed, ns)
        ok = all(check_gate(op, m[key], thr) for key, op, thr in GATES.values()) and m["mu_sigma_frozen"]
        fresh[mech] = {"metrics": m, "verdict": "PASS" if ok else "FAIL"}

    winner = payload.get("winner")
    traps = {
        "gates_source_intact": src_ok,
        "judgment_recompute_match": match,
        "winner_consistent": winner is None or payload["results"][winner]["judgment"]["verdict"] == "PASS",
        "oracle_alive_fresh": all(fresh[m]["metrics"]["oracle_t1_addr"] >= 0.90 for m in MECHS),
        "noise_not_win_fresh": all(fresh[m]["metrics"]["noise_x_k_acc"] <= 0.35 for m in MECHS),
    }
    out = {
        "title": "Verify hole campaign query-k",
        "verdict": "VERIFIED" if all(traps.values()) else "NOT_VERIFIED",
        "traps": traps,
        "recompute_verdicts": {m: recompute[m]["verdict"] for m in MECHS},
        "fresh_verdicts": {m: fresh[m]["verdict"] for m in MECHS},
        "fresh_k_acc": {m: fresh[m]["metrics"]["query_k_acc"] for m in MECHS},
        "winner": winner,
        "device": str(device),
    }
    Path(args.out).write_text(json.dumps(out, indent=2))
    print(json.dumps({k: out[k] for k in ("verdict", "traps", "fresh_verdicts", "fresh_k_acc", "winner")}, indent=2))
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
