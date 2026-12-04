"""CLI entrypoint for imm_v1_13_wu_sidecar (--cache, --smoke, --pool, --judge)."""

from __future__ import annotations

import argparse
import os

for _env_k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_env_k, "1")
os.environ.setdefault("PYTHONHASHSEED", "0")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "1")

import json

from imm_v1_13_wu_sidecar.cache_hfinal import ensure_caches
from imm_v1_13_wu_sidecar.pool_jobs import aggregate_and_judge, run_pool, run_smoke
from imm_v1_13_wu_sidecar.stats_utils import configure_determinism, load_gates


def main() -> None:
    parser = argparse.ArgumentParser(prog="imm_v1_13_wu_sidecar")
    parser.add_argument("--cache", action="store_true", help="Build H_final de-sinked cache once.")
    parser.add_argument("--smoke", action="store_true", help="Run ONLY seed=209 smoke check and stop.")
    parser.add_argument("--pool", action="store_true", help="Run 12-seed pool (Phase 2 only).")
    parser.add_argument("--judge", action="store_true", help="Run CPU read-only aggregation.")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--device", type=str, default="cuda:0")
    args = parser.parse_args()

    if args.cache:
        dev = configure_determinism(args.device)
        p124, p3 = ensure_caches(dev)
        print(json.dumps({"caches": [str(p124), str(p3)]}, indent=2))
        return

    if args.smoke:
        run_smoke(device_str=args.device)
        return

    if args.pool:
        print(json.dumps(run_pool(workers=int(args.workers), device_str=args.device), indent=2))
        return

    if args.judge:
        print(json.dumps(aggregate_and_judge(load_gates()), indent=2))
        return

    parser.print_help()


if __name__ == "__main__":
    main()
