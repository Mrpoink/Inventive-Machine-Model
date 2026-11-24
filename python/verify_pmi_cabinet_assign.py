#!/usr/bin/env python3
"""Verify PMI→cabinet assignment claims (compose x, not GloVe x)."""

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
        default=str(root / "public" / "data" / "verify_pmi_cabinet_assign.json"),
    )
    args = ap.parse_args()
    exp = root / "public" / "data" / "experiment_pmi_cabinet_assign.json"
    if not args.reuse:
        subprocess.check_call(
            [sys.executable, str(root / "python" / "experiment_pmi_cabinet_assign.py")]
        )
    v = json.loads(exp.read_text())["verdict"]
    checks = dict(v["verified_gates"])
    checks["overall_pass"] = v["overall"] == "PMI_ASSIGN_PASS"
    checks["no_glove_as_x_meta"] = "Not GloVe-as-motion-space" in v["meta"]["note"]
    ok = all(checks.values())
    out = {
        "overall": "PMI_ASSIGN_VERIFIED" if ok else "PMI_ASSIGN_VERIFY_FAIL",
        "verified": ok,
        "checks": checks,
        "best_cooccur_arm": v.get("best_cooccur_arm"),
        "gaps": {k: a["gap"] for k, a in v["arms"].items()},
        "same_cab": {k: a["same_cabinet_rate"] for k, a in v["arms"].items()},
        "interpretation": (
            "PASS means Wiki co-occur→cabinets beats random/structured on related-pair meter. "
            "glove_cluster is a contrast arm (GloVe only for labels; x still compose)."
        ),
    }
    Path(args.out).write_text(json.dumps({"title": "Verify PMI assign", "verdict": out}, indent=2))
    print(json.dumps(out, indent=2))
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
