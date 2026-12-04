"""CLI entrypoint for Stage 1.15 Zero-Retrain Diagnostic & Scaling Audit."""

from __future__ import annotations

import argparse
import os

for _env_k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_env_k, "1")
os.environ.setdefault("PYTHONHASHSEED", "0")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

from imm_v1_15_diagnostics.pool_jobs import aggregate_and_judge, load_gates, run_pool, run_smoke


def main() -> None:
    p = argparse.ArgumentParser(description="Stage 1.15 Zero-Retrain Diagnostic & Scaling Audit")
    p.add_argument("--smoke", action="store_true", help="Run ONLY seed=209 smoke audit")
    p.add_argument("--pool", action="store_true", help="Run full 12-seed diagnostic pool")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--aggregate", action="store_true")
    args = p.parse_args()

    if args.smoke:
        res = run_smoke(device=args.device)
        print(
            f"[1.15-smoke seed=209] wall={res['wall_clock_s']:.1f}s vram={res['peak_vram_mib']:.1f}MiB "
            f"dominance={res['stage_1_15_1']['dominance_passed']} "
            f"o1_bytes={res['stage_1_15_2']['o1_state_bytes_audit']['T2048']} "
            f"future_peek={res['future_peek_max']:.2e} scramble={res['y_test_scramble_gap']:.2e}"
        )
    elif args.pool:
        out = run_pool(workers=args.workers, device=args.device)
        print(f"[1.15-pool] dominance_all={out['dominance_passed_all']} repeat_gap={out['repeat_gap']:.2e}")
    elif args.aggregate:
        out = aggregate_and_judge(load_gates())
        print(f"[1.15-agg] dominance_all={out['dominance_passed_all']} repeat_gap={out['repeat_gap']:.2e}")
    else:
        p.error("Specify --smoke, --pool, or --aggregate")


if __name__ == "__main__":
    main()
