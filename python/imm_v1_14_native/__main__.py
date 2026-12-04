"""CLI entrypoint for Stage 1.14 Native Core, Hazard Monitoring, & Active S5."""

from __future__ import annotations

import argparse
import os

for _env_k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_env_k, "1")
os.environ.setdefault("PYTHONHASHSEED", "0")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

from imm_v1_14_native.pool_jobs import aggregate_and_judge, load_gates, run_pool, run_smoke


def main() -> None:
    p = argparse.ArgumentParser(description="Stage 1.14 Native Core & Hazard Runner")
    p.add_argument("--smoke", action="store_true", help="Run ONLY seed=209 smoke check")
    p.add_argument("--stage", default="1_14_123", choices=("1_14_12", "1_14_3", "1_14_123", "1_14_4", "all"))
    p.add_argument("--seeds", nargs="+", type=int, default=None)
    p.add_argument("--repeat", action="store_true")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--u-star", default=None, help="Optional Val-selected trunk (U0..U5) for 1_14_4")
    p.add_argument("--f-star", default=None, help="Optional Val-selected filter (F0..F6) for 1_14_4")
    p.add_argument("--aggregate", action="store_true")
    p.add_argument("--cross-gpu-check", action="store_true")
    args = p.parse_args()

    if args.smoke:
        out = run_smoke(stage=args.stage, device=args.device, u_star=args.u_star, f_star=args.f_star)
        if "core" in out:
            r = out["core"]
            w = r["seed_val_winner"]
            h = r["stage_1_14_1"]
            print(
                f"[1.14-core-smoke seed=209] wall={r['wall_clock_s']:.1f}s vram={r['peak_vram_mib']:.1f}MiB "
                f"f_best={r['f_best_val_1_14_2']} winner={w['trunk']}+{w['filter_actual']} "
                f"val={w['val_composite']:.4f} test={w['test_composite']:.4f} (diff={w['test_diff_vs_u0_f0']:+.4f}) "
                f"haz_auroc={h['lead1_prefailure_auroc']['pooled']['h_combined']:.4f} "
                f"h_fliplock={h['lead1_prefailure_auroc']['pooled']['h_fliplock']:.4f}"
            )
    elif args.aggregate:
        out = aggregate_and_judge(load_gates())
        print(f"[1.14-agg] decision={out['promotion_gate']['decision']} repeat_gap={out['repeat_gap']:.2e}")
    elif args.cross_gpu_check:
        from imm_v1_14_native.runner_1_14 import run_seed_1_14_core
        res = run_seed_1_14_core(seed=int(load_gates()["smoke_seed"]), repeat=False, device=args.device)
        print(f"[1.14-cross-gpu] device={args.device} u0_f0={res['stage_1_14_3']['U0']['F0']['test_composite']:.6f}")
    else:
        run_pool(
            stage=args.stage,
            seeds=args.seeds,
            include_repeat=args.repeat,
            workers=args.workers,
            device=args.device,
            u_star=args.u_star,
            f_star=args.f_star,
        )


if __name__ == "__main__":
    main()
