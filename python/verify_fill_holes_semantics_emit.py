#!/usr/bin/env python3
"""Verify hole-fill semantics + constrained emit claims."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    root = Path(__file__).resolve().parents[1]
    ap.add_argument("--reuse", action="store_true")
    ap.add_argument(
        "--out",
        default=str(root / "public" / "data" / "verify_fill_holes_semantics_emit.json"),
    )
    args = ap.parse_args()
    exp = root / "public" / "data" / "experiment_fill_holes_semantics_emit.json"
    if not args.reuse:
        subprocess.check_call(
            [
                sys.executable,
                str(root / "python" / "experiment_fill_holes_semantics_emit.py"),
                "--out",
                str(exp),
            ]
        )
    v = json.loads(exp.read_text())["verdict"]
    h1, h2, c = v["hole1"], v["hole2"], v["combine"]
    checks = {
        "hole1_ran": "verdict" in h1,
        "hole2_ran": "verdict" in h2,
        "hole2_ablations_recorded": "ablation_gap_zero" in h2 and "ablation_gap_shuf" in h2,
        "plague_controls_present": "plague_random" in h1["results"]
        and (
            "plague_broken_semantics" in h1["results"]
            or "plague_shuffle_labels" in h1["results"]
        ),
        "no_false_general_lm": c.get("general_lm_unlocked") is False,
        "honest_overall": v["overall"] in (
            "HOLES_UNFILLED",
            "HOLES_PARTIAL_FILL",
            "HOLES_FILLED",
        ),
    }
    # If hole2 claims PASS, ablations must hold
    if h2.get("verdict") == "HOLE2_PASS":
        checks["hole2_ablations_real"] = (
            h2["ablation_gap_zero"] >= 0.15 and h2["ablation_gap_shuf"] >= 0.10
        )
    if h1.get("verdict") == "HOLE1_PASS":
        checks["hole1_beats_plague"] = h1["scores"][h1["winner"]] > 0
    ok = all(checks.values())
    out = {
        "overall": "FILL_HOLES_VERIFIED" if ok else "FILL_HOLES_VERIFY_FAIL",
        "verified": ok,
        "checks": checks,
        "hole1_verdict": h1.get("verdict"),
        "hole1_winner": h1.get("winner"),
        "hole2_verdict": h2.get("verdict"),
        "combine_verdict": c.get("verdict"),
        "decoder_still_problem_child": h2.get("verdict") != "HOLE2_PASS"
        or h1.get("verdict") != "HOLE1_PASS",
    }
    Path(args.out).write_text(json.dumps({"title": "Verify fill holes", "verdict": out}, indent=2))
    print(json.dumps(out, indent=2))
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
