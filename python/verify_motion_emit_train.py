#!/usr/bin/env python3
"""Verify geometric motion→emit training claims."""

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
        default=str(root / "public" / "data" / "verify_motion_emit_train.json"),
    )
    args = ap.parse_args()
    exp = root / "public" / "data" / "experiment_motion_emit_train.json"
    if not args.reuse:
        subprocess.check_call(
            [
                sys.executable,
                str(root / "python" / "experiment_motion_emit_train.py"),
                "--out",
                str(exp),
            ]
        )
    v = json.loads(exp.read_text())["verdict"]
    m = v["metrics"]
    g = v["verified_gates"]
    checks = {
        "middle_learns_motion": g.get("middle_learns_motion", False),
        "emit_on_gold_y": g.get("emit_on_gold_y", False),
        "emit_prefers_y_over_x": g.get("emit_uses_motion_not_x", False),
        "ablations_hurt": g.get("yhat_beats_ablation", False),
        "example_present": "example" in v and "x_t_shape" in v["example"],
        "example_d64": v.get("example", {}).get("d") == 64,
        "hard_example_md_exists": (root / "MOTION_EMIT_HARD_EXAMPLE.md").exists(),
    }
    ok = all(checks.values())
    out = {
        "overall": "MOTION_EMIT_VERIFIED" if ok else "MOTION_EMIT_VERIFY_FAIL",
        "verified": ok,
        "checks": checks,
        "metrics": m,
        "example_words": {
            "word_t": v["example"]["word_t"],
            "word_next_gold": v["example"]["word_next_gold"],
            "word_pred_from_yhat": v["example"]["word_pred_from_yhat"],
            "word_pred_from_gold_y": v["example"]["word_pred_from_gold_y"],
        },
    }
    Path(args.out).write_text(json.dumps({"title": "Verify motion emit", "verdict": out}, indent=2))
    print(json.dumps(out, indent=2))
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
