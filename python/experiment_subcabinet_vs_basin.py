#!/usr/bin/env python3
"""Entry point for the sub-cabinet versus basin-encoder bakeoff."""

from __future__ import annotations

import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

from imm_subcabinet_basin.run import assert_preregistered, load_gates, run_bakeoff  # noqa: E402


def jsonify(obj):
    if isinstance(obj, dict):
        return {str(k): jsonify(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [jsonify(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    return obj


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("scored", "blind", "plumbing"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    gates = load_gates()
    if args.mode == "scored":
        assert_preregistered(gates)
        seeds = [int(s) for s in gates["scored_seeds"]]
        repeat = True
    elif args.mode == "blind":
        assert_preregistered(gates)
        seeds = [int(gates["blind_seed"])]
        repeat = False
    else:
        seeds = [int(gates["plumbing_seed"])]
        repeat = False
    result = run_bakeoff(seeds, gates, with_repeat=repeat)
    result["mode"] = args.mode
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(jsonify(result), indent=2, sort_keys=True) + "\n")
    print(
        json.dumps(
            {
                "mode": args.mode,
                "overall": result["overall"],
                "A": result["arm_a"]["verdict"],
                "B": result["arm_b"]["verdict"],
                "C": result["arm_c"]["verdict"],
                "hard_fails": result["hard_fails"],
                "out": str(args.out),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
