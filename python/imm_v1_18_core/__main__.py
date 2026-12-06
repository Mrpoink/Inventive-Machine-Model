"""CLI entrypoint for Stage 1.18 Bilinear Action-State Coupling & Uncollapsed 4-Octant Rollout."""

from __future__ import annotations

import argparse
import os

for _env_k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_env_k, "1")
os.environ.setdefault("PYTHONHASHSEED", "0")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")

from imm_v1_18_core.pool_jobs import aggregate_and_judge, load_gates, run_pool, run_smoke


def main() -> None:
    p = argparse.ArgumentParser(description="Stage 1.18 Zero-Scaffold IMM Runner")
    p.add_argument("--phase", default="core", choices=("core", "cuda", "all"))
    p.add_argument("--smoke", action="store_true", help="Run ONLY seed=209 smoke check")
    p.add_argument("--seeds", nargs="+", type=int, default=None)
    p.add_argument("--repeat", action="store_true")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--aggregate", action="store_true")
    args = p.parse_args()

    if args.smoke:
        out = run_smoke(phase=args.phase, device=args.device)
        if "core" in out:
            r = out["core"]
            w = r["seed_val_winner"]
            print(
                f"[1.18-core-smoke seed={r['seed']}] wall={r['wall_clock_s']:.1f}s vram={r['peak_vram_mib']:.1f}MiB "
                f"winner={w['arm']} val={w['val_composite']:.4f} test={w['test_composite']:.4f} "
                f"(diff_i0={w['test_diff_vs_i0']:+.4f}, diff_i1={w['test_diff_vs_i1']:+.4f}) "
                f"g0_n7_diff={r['g0_n7_parity_diff']:.2e} i1_h5_diff={r['i1_h5_parity_diff']:.2e} "
                f"future_peek={r['future_peek_max']:.2e} scramble={r['y_test_scramble_gap']:.2e}"
            )
        if "cuda" in out:
            rk = out["cuda"]
            print(f"[1.18-cuda-smoke seed={rk['seed']}] wall={rk['wall_clock_s']:.1f}s")
    elif args.aggregate:
        out = aggregate_and_judge(load_gates())
        g = out["promotion_gate"]
        print(
            f"[1.18-agg] decision={g['decision']} i_star={g['i_star']} "
            f"diff_i1={g['mean_test_diff_vs_i1']:+.4f} p={g['wilcoxon_p_vs_i1']:.6g}"
        )
    else:
        run_pool(
            phase=args.phase,
            seeds=args.seeds,
            include_repeat=args.repeat,
            workers=args.workers,
            device=args.device,
        )


if __name__ == "__main__":
    main()
