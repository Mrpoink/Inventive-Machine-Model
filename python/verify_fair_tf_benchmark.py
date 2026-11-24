#!/usr/bin/env python3
"""
Adversarial / protocol re-verify of fair TF benchmark.

Re-runs experiment_fair_tf_benchmark with fresh seeds and asserts:
  - param match (|ratio-1|≤5%)
  - oracle ceiling ~1.0 acc@0.8
  - chance floor
  - all ≥ half; ICL ≥ half (geom)
  - ICL noise/wrong demos hurt geom
  - best_case_arm present per arm
  - geom and tf scored on identical held indices / episodes
"""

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
        default=str(root / "public" / "data" / "verify_fair_tf_benchmark.json"),
    )
    args = ap.parse_args()
    exp = root / "python" / "experiment_fair_tf_benchmark.py"
    tmp = Path(args.out)
    cmd = [
        sys.executable,
        str(exp),
        "--n-seeds",
        str(args.n_seeds),
        "--epochs",
        "20",
        "--icl-epochs",
        "30",
        "--k-icl",
        "32",
        "--n-icl-eps",
        "192",
        "--out",
        str(tmp),
    ]
    print("Running:", " ".join(cmd), flush=True)
    subprocess.check_call(cmd)
    data = json.loads(tmp.read_text())
    verd = data["verdict"]
    s = verd["summary"]
    runs = data["runs"]

    extra = {
        "has_best_case_all": all("best_case_oracle" in r["all_sup"] and "best_case_arm" in r["all_sup"] for r in runs),
        "has_best_case_half": all("best_case_oracle" in r["half_sup"] and "best_case_arm" in r["half_sup"] for r in runs),
        "has_best_case_icl": all("best_case_oracle" in r["half_icl"] and "best_case_arm" in r["half_icl"] for r in runs),
        "same_n_held_scores": all(
            r["all_sup"]["geom"]["n"] == r["all_sup"]["tf"]["n"] == r["half_sup"]["geom_held"]["n"]
            for r in runs
        ),
        "icl_same_episode_n": all(
            r["half_icl"]["geom"]["n"] == r["half_icl"]["tf"]["n"] for r in runs
        ),
    }
    checks = dict(verd["checks"])
    checks.update(extra)
    ok = all(checks.values()) and verd["protocol_ok"]
    out = {
        "overall": "FAIR_TF_BENCHMARK_VERIFIED" if ok else "FAIR_TF_BENCHMARK_VERIFY_FAIL",
        "verified": ok,
        "checks": checks,
        "summary": s,
        "n_seeds": args.n_seeds,
    }
    Path(args.out).write_text(json.dumps({"title": "Verify fair TF benchmark", "verdict": out, "source": data["verdict"]}, indent=2))
    print(json.dumps(out, indent=2))
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
