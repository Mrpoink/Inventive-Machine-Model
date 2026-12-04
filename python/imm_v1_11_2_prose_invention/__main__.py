"""CLI entry point for Stage 1.11:2 Qwen3 Prose Invention."""

from __future__ import annotations

import argparse

from imm_v1_11_2_prose_invention.cache_v1_11_hmid import ensure_caches
from imm_v1_11_2_prose_invention.pool_jobs import MAX_WORKERS, run_pool, run_smoke
from imm_v1_11_2_prose_invention.stats_utils import configure_determinism


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 1.11:2 Qwen3 Prose Invention runner.")
    parser.add_argument("--smoke", action="store_true", help="Run seed=209 smoke test ONLY.")
    parser.add_argument("--pool", action="store_true", help="Run full 12-seed pool.")
    parser.add_argument("--cache-only", action="store_true", help="Build H_mid cache only.")
    parser.add_argument("--workers", type=int, default=MAX_WORKERS)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    if args.cache_only:
        dev = configure_determinism(args.device)
        ensure_caches(dev)
        return
    if args.smoke:
        run_smoke(device_str=args.device)
        return
    if args.pool:
        run_pool(workers=int(args.workers), device_str=args.device)
        return
    parser.print_help()


if __name__ == "__main__":
    main()
