"""CLI entrypoint for imm_v1_11_1_stress."""

from __future__ import annotations

import argparse
import json
import os

for _env_k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_env_k, "1")
os.environ.setdefault("PYTHONHASHSEED", "0")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

from imm_v1_11_1_stress.pool_jobs import DATA_DIR, load_gates, run_pool, seed_json_path  # noqa: E402
from imm_v1_11_1_stress.run_stress import run_seed_v111  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(prog="imm_v1_11_1_stress")
    parser.add_argument("--smoke", action="store_true", help="Run ONLY seed=209 smoke check and stop.")
    parser.add_argument("--pool", action="store_true", help="Run 12-seed pool (Phase 2 only).")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", type=str, default="cuda:0")
    args = parser.parse_args()

    gates = load_gates()
    if args.smoke:
        s = int(gates["smoke_seed"])
        res = run_seed_v111(seed=s, repeat=False, device=args.device)
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        out_path = seed_json_path(s, repeat=False, smoke=True)
        out_path.write_text(json.dumps(res, indent=2) + "\n")
        print(
            json.dumps(
                {
                    "smoke_seed": s,
                    "out_path": str(out_path),
                    "ckpt_path": res["ckpt_path"],
                    "wall_clock_s": res["wall_clock_s"],
                    "peak_vram_mib": res["peak_vram_mib"],
                    "future_peek_max": res["future_peek_max"],
                    "y_test_scramble_gap": res["y_test_scramble_gap"],
                    "results_summary": {
                        arm: {
                            "S1_all": round(v["slices"]["S1"]["all"]["acc"], 4),
                            "S2_all": round(v["slices"]["S2"]["all"]["acc"], 4),
                            "S2_irrev": round(v["slices"]["S2"]["irreversible"]["acc"], 4),
                            "S3_ctx": round(v["slices"]["S3"]["contextual"]["acc"], 4),
                            "S4_q": round(v["slices"]["S4"]["pytrace_query"]["acc"], 4),
                            "ece_overall": round(v["xray"]["ece_calibration"]["overall"], 4),
                        }
                        for arm, v in res["results"].items()
                    },
                },
                indent=2,
            )
        )
        return

    if args.pool:
        print(json.dumps(run_pool(workers=int(args.workers), device=args.device), indent=2))
        return

    parser.print_help()


if __name__ == "__main__":
    main()
