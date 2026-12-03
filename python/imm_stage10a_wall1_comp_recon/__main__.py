"""CLI entrypoint for imm_stage10a_wall1_comp_recon."""

from __future__ import annotations

import argparse
import json
import os

for _env_k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_env_k, "1")
os.environ.setdefault("PYTHONHASHSEED", "0")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

from imm_stage10a_wall1_comp_recon.pool_jobs import (  # noqa: E402
    DATA_DIR,
    load_gates,
    run_pool,
    run_single_seed,
    seed_json_path,
)


def main() -> None:
    parser = argparse.ArgumentParser(prog="imm_stage10a_wall1_comp_recon")
    parser.add_argument("--smoke", action="store_true", help="Run ONLY seed=209 smoke check and stop.")
    parser.add_argument("--pool", action="store_true", help="Run 12-seed pool (NOT for Phase 1 smoke!).")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", type=str, default="cuda:0")
    args = parser.parse_args()

    gates = load_gates()
    if args.smoke:
        s = int(gates["smoke_seed"])
        res = run_single_seed(seed=s, repeat=False, device=args.device)
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        out_path = seed_json_path(s, repeat=False, smoke=True)
        out_path.write_text(json.dumps(res, indent=2) + "\n")
        print(
            json.dumps(
                {
                    "smoke_seed": s,
                    "out_path": str(out_path),
                    "wall_clock_s": res["wall_clock_s"],
                    "peak_vram_mib": res["peak_vram_mib"],
                    "proto_a_held_novel_p2_all": {
                        k: round(v["held_novel"]["p2_all"]["acc"], 4)
                        for k, v in res["protocol_a"]["results"].items()
                    },
                    "proto_b_contextual": {
                        k: round(v["contextual"]["acc"], 4)
                        for k, v in res["protocol_b"]["results"].items()
                    },
                    "proto_b_core_bleed": round(res["protocol_b"]["core_physics_bleed"], 4),
                    "xray_oracle_vs_s1_vs_s4": {
                        "oracle_m_ceiling_acc": round(res["xray_diagnostics"]["oracle_m_ceiling_acc"], 4),
                        "single_start_gn_acc": round(res["xray_diagnostics"]["single_start_gn_acc"], 4),
                        "multistart_gn_acc": round(res["xray_diagnostics"]["multistart_gn_acc"], 4),
                    },
                },
                indent=2,
            )
        )
        return

    if args.pool:
        out = run_pool(workers=int(args.workers), device=args.device)
        print(json.dumps(out, indent=2))
        return

    parser.print_help()


if __name__ == "__main__":
    main()
