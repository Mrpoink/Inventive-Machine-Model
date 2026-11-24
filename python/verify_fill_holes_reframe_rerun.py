#!/usr/bin/env python3
"""Verify reframed hole-fill rerun (no AG topic probe)."""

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
        default=str(root / "public" / "data" / "verify_fill_holes_reframe_rerun.json"),
    )
    args = ap.parse_args()
    exp = root / "public" / "data" / "experiment_fill_holes_reframe_rerun.json"
    if not args.reuse:
        subprocess.check_call(
            [
                sys.executable,
                str(root / "python" / "experiment_fill_holes_reframe_rerun.py"),
                "--out",
                str(exp),
            ]
        )
    v = json.loads(exp.read_text())["verdict"]
    h1, h2, c = v["hole1"], v["hole2"], v["combine"]
    checks = {
        "no_ag_topic_meter": "ag_acc" not in h1.get("results", {})
        and "label_majority" not in h1.get("results", {}),
        "relatedness_meter": "related_pair" in h1.get("meter", ""),
        "plague_random_present": "plague_random" in h1["results"],
        "hole2_ablations": h2.get("zero_x", 1) <= 0.05 and h2.get("shuf_x", 1) <= 0.05
        if h2.get("verdict") == "HOLE2_PASS"
        else True,
        "general_lm_false": c.get("general_lm_unlocked") is False,
        "reframe_doc_cited": v.get("reframe") == "DECODER_PROBLEM_REFRAME.md",
    }
    ok = all(checks.values())
    out = {
        "overall": "REFRAME_RERUN_VERIFIED" if ok else "REFRAME_RERUN_VERIFY_FAIL",
        "verified": ok,
        "checks": checks,
        "hole1": h1.get("verdict"),
        "hole1_winner": h1.get("winner"),
        "hole2": h2.get("verdict"),
        "combine": c.get("verdict"),
    }
    Path(args.out).write_text(json.dumps({"title": "Verify reframe rerun", "verdict": out}, indent=2))
    print(json.dumps(out, indent=2))
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
