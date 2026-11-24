#!/usr/bin/env python3
"""Verify Path A then Path B semantics claims."""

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
        default=str(root / "public" / "data" / "verify_semantics_path_ab.json"),
    )
    args = ap.parse_args()
    exp = root / "public" / "data" / "experiment_semantics_path_ab.json"
    if not args.reuse:
        subprocess.check_call(
            [sys.executable, str(root / "python" / "experiment_semantics_path_ab.py")]
        )
    v = json.loads(exp.read_text())["verdict"]
    a, b = v["path_a"], v["path_b"]
    checks = {
        "a_overall_pass": a["overall"] == "PATH_A_PASS",
        "a_gates": all(a["verified_gates"][k] for k in (
            "all_rt_ok",
            "best_push_beats_random",
            "best_push_beats_structured",
            "best_push_samecab_vs_random",
        )),
        "b_ablations": b["verified_gates"]["ablations_ok"],
        "b_rt": b["verified_gates"]["all_rt_ok"],
        "b_reported": b["overall"] in ("PATH_B_HELPS", "PATH_B_NO_HELP"),
    }
    # B "helps" is the scientific claim to surface, not required for verify script exit
    # if A failed — still verify honesty of gates
    ok = all(checks.values()) and checks["a_overall_pass"]
    out = {
        "overall": "PATH_AB_VERIFIED" if ok else "PATH_AB_VERIFY_FAIL",
        "verified": ok,
        "checks": checks,
        "path_a": {
            "overall": a["overall"],
            "best": a["best_push_arm"],
            "gap": a["best_push_gap"],
            "push_margin_vs_wiki2": a["verified_gates"].get("push_beats_prior_wiki2_margin"),
        },
        "path_b": {
            "overall": b["overall"],
            "best_sem": b["best_semantics_arm"],
            "best_emit": b["best_emit_arm"],
            "sem_gaps": {k: r["semantics_gap"] for k, r in b["arms"].items()},
            "emit_yhat": {k: r["emit_yhat"] for k, r in b["arms"].items()},
            "gates": b["verified_gates"],
        },
    }
    Path(args.out).write_text(json.dumps({"title": "Verify path A/B", "verdict": out}, indent=2))
    print(json.dumps(out, indent=2))
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
