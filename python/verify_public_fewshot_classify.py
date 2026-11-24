#!/usr/bin/env python3
"""Re-verify public few-shot classify protocol (SST-2 / AG News)."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    root = Path(__file__).resolve().parents[1]
    ap.add_argument("--n-seeds", type=int, default=2)
    ap.add_argument(
        "--out",
        default=str(root / "public" / "data" / "verify_public_fewshot_classify.json"),
    )
    args = ap.parse_args()
    exp = root / "python" / "experiment_public_fewshot_classify.py"
    cmd = [
        sys.executable,
        str(exp),
        "--n-seeds",
        str(args.n_seeds),
        "--max-train",
        "6000",
        "--epochs-full",
        "6",
        "--epochs-kshot",
        "40",
        "--k-shots",
        "16",
        "32",
        "--out",
        str(args.out),
    ]
    print("Running:", " ".join(cmd), flush=True)
    subprocess.check_call(cmd)
    data = json.loads(Path(args.out).read_text())
    verd = data["verdict"]
    runs = data["runs"]
    extra = {
        "has_sst2": all("sst2" in r for r in runs),
        "has_ag_news": all("ag_news" in r for r in runs),
        "has_best_cases": all(
            "best_case_oracle_full" in r["sst2"]["arms"]["full"]
            and "best_case_arm_acc" in r["sst2"]["arms"]["k16"]
            and "best_case_oracle_full" in r["ag_news"]["arms"]["full"]
            for r in runs
        ),
        "same_eval_n_sst2": all(
            r["sst2"]["n_eval"] == runs[0]["sst2"]["n_eval"] for r in runs
        ),
        "same_eval_n_ag": all(
            r["ag_news"]["n_eval"] == runs[0]["ag_news"]["n_eval"] for r in runs
        ),
    }
    checks = dict(verd["checks"])
    checks.update(extra)
    ok = all(checks.values()) and verd["protocol_ok"]
    out = {
        "overall": "PUBLIC_FEWSHOT_VERIFIED" if ok else "PUBLIC_FEWSHOT_VERIFY_FAIL",
        "verified": ok,
        "checks": checks,
        "summary": verd["summary"],
        "n_seeds": args.n_seeds,
    }
    Path(args.out).write_text(
        json.dumps({"title": "Verify public few-shot", "verdict": out, "source": verd}, indent=2)
    )
    print(json.dumps(out, indent=2))
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
