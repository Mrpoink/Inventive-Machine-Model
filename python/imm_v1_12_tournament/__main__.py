"""CLI entrypoint for imm_v1_12_tournament (--smoke, --pool, --run-1-12-4)."""

from __future__ import annotations

import argparse
import json
import os

for _env_k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_env_k, "1")
os.environ.setdefault("PYTHONHASHSEED", "0")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

from imm_v1_12_tournament.pool_jobs import (  # noqa: E402
    DATA_DIR,
    load_gates,
    run_1_12_4_promotion_hook,
    run_pool,
    run_smoke_1_12_4,
    seed_json_path,
)
from imm_v1_12_tournament.tournament import run_seed_tournament, select_and_judge_1_12_3  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(prog="imm_v1_12_tournament")
    parser.add_argument("--smoke", action="store_true", help="Run ONLY seed=209 smoke check and stop.")
    parser.add_argument("--pool", action="store_true", help="Run 12-seed pool (Phase 2 only).")
    parser.add_argument("--smoke-1-12-4", action="store_true", help="Run ONLY seed=209 smoke check for Stage 1.12:4 and stop.")
    parser.add_argument("--run-1-12-4", action="store_true", help="CLI hook for Stage 1.12:4 promotion step.")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", type=str, default="cuda:0")
    args = parser.parse_args()

    gates = load_gates()
    if args.smoke:
        s = int(gates["smoke_seed"])
        res = run_seed_tournament(seed=s, repeat=False, device=args.device)
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        out_path = seed_json_path(s, repeat=False, smoke=True)
        out_path.write_text(json.dumps(res, indent=2) + "\n")
        smoke_verdict = select_and_judge_1_12_3([res], gates)
        print(
            json.dumps(
                {
                    "smoke_seed": s,
                    "out_path": str(out_path),
                    "v111_ckpt_used": res["v111_ckpt_path"],
                    "wall_clock_s": res["wall_clock_s"],
                    "peak_vram_mib": res["peak_vram_mib"],
                    "future_peek_max": res["future_peek_max"],
                    "y_test_scramble_gap": res["y_test_scramble_gap"],
                    "state_bytes_audit": res["state_bytes_audit"],
                    "streaming_vs_buffered_gap": res["streaming_vs_buffered_gap"],
                    "stage_1_12_1_test_composite": {
                        k: round(v["test_composite"], 4) for k, v in res["stage_1_12_1"].items()
                    },
                    "stage_1_12_2_test_composite": {
                        t: {m: round(v["test_composite"], 4) for m, v in md.items()}
                        for t, md in res["stage_1_12_2"].items()
                    },
                    "smoke_1_12_3_preview": smoke_verdict,
                },
                indent=2,
            )
        )
        return

    if args.pool:
        print(json.dumps(run_pool(workers=int(args.workers), device=args.device), indent=2))
        return

    if args.smoke_1_12_4:
        print(json.dumps(run_smoke_1_12_4(device=args.device), indent=2))
        return

    if args.run_1_12_4:
        print(json.dumps(run_1_12_4_promotion_hook(device=args.device, workers=int(args.workers)), indent=2))
        return

    parser.print_help()


if __name__ == "__main__":
    main()
