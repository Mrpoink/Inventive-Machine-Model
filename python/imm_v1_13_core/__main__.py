"""CLI entrypoint for Stage 1.13 Core Refinement."""

from __future__ import annotations

import argparse
import os

for _env_k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_env_k, "1")
os.environ.setdefault("PYTHONHASHSEED", "0")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

from imm_v1_13_core.pool_jobs import aggregate_and_judge, load_gates, run_pool, run_smoke


def main() -> None:
    p = argparse.ArgumentParser(description="Stage 1.13 Core Refinement (1.13:1 & 1.13:2)")
    p.add_argument("--smoke", action="store_true", help="Run ONLY seed=209 smoke check")
    p.add_argument("--pool", action="store_true", help="Run full 12-seed pool (GPU 0)")
    p.add_argument("--aggregate", action="store_true", help="Read-only aggregation over existing 12-seed JSONs")
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()

    if args.smoke:
        res = run_smoke(device=args.device)
        w = res["seed_val_winner"]
        print(
            f"[1.13-smoke seed=209] wall={res['wall_clock_s']:.1f}s vram={res['peak_vram_mib']:.1f}MiB "
            f"m_best_1_13_1={res['m_best_val_1_13_1']} winner={w['trunk']}+{w['manager_actual']} "
            f"val={w['val_composite']:.4f} test={w['test_composite']:.4f} (diff={w['test_diff_vs_t4_m0']:+.4f})"
        )
    elif args.pool:
        out = run_pool(device=args.device)
        print(f"[1.13-pool] decision={out['promotion_gate']['decision']} repeat_gap={out['repeat_gap']:.2e}")
    elif args.aggregate:
        out = aggregate_and_judge(load_gates())
        print(f"[1.13-agg] decision={out['promotion_gate']['decision']} repeat_gap={out['repeat_gap']:.2e}")
    else:
        p.error("Specify --smoke, --pool, or --aggregate")


if __name__ == "__main__":
    main()
