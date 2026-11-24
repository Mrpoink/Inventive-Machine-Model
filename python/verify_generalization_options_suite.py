#!/usr/bin/env python3
"""Verify generalization options suite + stop protocol."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    root = Path(__file__).resolve().parents[1]
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--out",
        default=str(root / "public" / "data" / "verify_generalization_options_suite.json"),
    )
    ap.add_argument("--reuse", action="store_true", help="reuse existing experiment JSON")
    args = ap.parse_args()
    exp_path = root / "public" / "data" / "experiment_generalization_options_suite.json"
    if not args.reuse:
        cmd = [
            sys.executable,
            str(root / "python" / "experiment_generalization_options_suite.py"),
            "--seed",
            str(args.seed),
            "--out",
            str(exp_path),
        ]
        print("Running:", " ".join(cmd), flush=True)
        subprocess.check_call(cmd)
    data = json.loads(exp_path.read_text())
    v = data["verdict"]
    g = v["gaps"]

    checks = {
        "decoder_A_strong": g["decoder"]["A_addr_word"]["acc"] >= 0.9,
        "decoder_C_plague_or_fail": g["decoder"]["scores"]["C"] < 0,
        "lattice_no_winner": g["lattice"]["winner"] is None,
        "lattice_plague_tied": (
            max(g["lattice"][m]["ag_acc"] for m in ["A_structured", "B_cluster", "C_learned"])
            <= g["lattice"]["plague_random"]["ag_acc"] + 0.05
        ),
        "routing_A_wins": g["routing"]["winner"] == "A",
        "routing_A_noise_dead": g["routing"]["A_procrustes"]["noise_acc80"] <= 0.05,
        "scale_has_winner": g["scale"]["winner"] in ("B", "C"),
        "adapt_has_winner": g["adapt"]["winner"] in ("A", "B", "C"),
        "stop_no_best_general": bool(v["stop"]) and "NO_BEST" in v["overall"],
        "combo_not_ok": not v["permutation"].get("combo_ok", False),
    }
    ok = all(checks.values())
    out = {
        "overall": "OPTIONS_SUITE_VERIFIED_STOP" if ok else "OPTIONS_SUITE_VERIFY_FAIL",
        "verified": ok,
        "checks": checks,
        "winners": v["winners"],
        "stop_reason": v.get("stop_reason"),
        "partial_keepers": v.get("partial_keepers"),
        "rerun_prior_benchmarks": False,
        "rerun_note": (
            "Skipped: no verified best general combo; prior PUBLIC_FEWSHOT_VERIFIED / "
            "FAIR_TF_BENCHMARK_VERIFIED / OPEN_ENGLISH_WALKS_VERIFIED still stand."
        ),
    }
    Path(args.out).write_text(
        json.dumps({"title": "Verify options suite", "verdict": out, "source_overall": v["overall"]}, indent=2)
    )
    print(json.dumps(out, indent=2))
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
