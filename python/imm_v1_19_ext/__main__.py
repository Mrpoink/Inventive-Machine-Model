"""CLI entrypoint for Stage 1.19 External Long-Horizon Benchmark (StateBench + BABILong)."""

from __future__ import annotations

import argparse
import os

for _env_k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_env_k, "1")
os.environ.setdefault("PYTHONHASHSEED", "0")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")

from imm_v1_19_ext.pool_jobs import aggregate_and_judge, load_gates, run_pool, run_smoke


def main() -> None:
    p = argparse.ArgumentParser(description="Stage 1.19 External Benchmark (StateBench + BABILong)")
    p.add_argument("--phase", default="train", choices=("train", "eval", "all"))
    p.add_argument("--smoke", action="store_true", help="Run ONLY seed=209 smoke check")
    p.add_argument("--seeds", nargs="+", type=int, default=None)
    p.add_argument("--repeat", action="store_true")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--aggregate", action="store_true")
    args = p.parse_args()

    if args.smoke:
        out = run_smoke(phase=args.phase, device=args.device)
        if "train" in out:
            r = out["train"]
            print(
                f"[1.19-train-smoke seed={r['seed']}] wall={r['wall_clock_s']:.1f}s vram={r['peak_vram_mib']:.1f}MiB "
                f"ckpt={r['ckpt_path']} future_peek={r['audits']['future_peek_max']:.2e} "
                f"scramble={r['audits']['y_test_scramble_gap']:.2e}"
            )
            for arm in r["arms"]:
                ar = r["results"][arm]
                v_sb = ar["val"]["statebench_1x"]["acc"]
                t_sb = ar["test"]["statebench_1x"]["acc"]
                v_bb = ar["val"]["babilong_0k"]["acc"]
                t_bb = ar["test"]["babilong_0k"]["acc"]
                line = f"  {arm:20s} SB_1x(val={v_sb:.4f}, test={t_sb:.4f}) BB_0k(val={v_bb:.4f}, test={t_bb:.4f})"
                if "o1_ref_test" in ar:
                    rsb = ar["o1_ref_test"]["statebench_1x"]["acc"]
                    rbb = ar["o1_ref_test"]["babilong_0k"]["acc"]
                    line += f" | o1_ref(SB_1x={rsb:.4f}, BB_0k={rbb:.4f}, bytes={ar['o1_state_bytes']})"
                print(line)
        if "eval" in out:
            re_out = out["eval"]
            aud = re_out["audits"]
            print(
                f"[1.19-eval-smoke seed={re_out['seed']}] wall={re_out['wall_clock_s']:.1f}s "
                f"vram={re_out['peak_vram_mib']:.1f}MiB max_mean_ld={aud['max_mean_logit_diff']:.2e} "
                f"min_acc_diff={aud['min_acc_diff']:+.4e} fp={aud['future_peek_max']:.2e} "
                f"rep_cuda={aud['repeat_gap_cuda']:.2e} min_eig_zs={aud['min_eig_lam_eff_zs']:.4f}"
            )
            for arm in re_out["arms"]:
                sb_d = re_out["results"][arm]["statebench"]
                bb_d = re_out["results"][arm]["babilong"]
                def _fa(d: dict) -> str:
                    return "OOM" if d.get("oom") or d.get("acc") is None else f"{d['acc']:.4f}"
                print(
                    f"  {arm:20s} SB(1x={_fa(sb_d['test_1x'])}, 4x={_fa(sb_d['test_4x'])}, 16x={_fa(sb_d['test_16x'])}) "
                    f"BB(0k={_fa(bb_d['0k'])}, 1k={_fa(bb_d['1k'])}, 4k={_fa(bb_d['4k'])}, "
                    f"16k={_fa(bb_d['16k'])}, 32k={_fa(bb_d['32k'])})"
                )
    elif args.aggregate:
        out = aggregate_and_judge(load_gates())
        print(f"[1.19-agg] seeds={out['seeds']} arms={list(out['arms'].keys())}")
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
