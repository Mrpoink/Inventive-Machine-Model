"""CLI entrypoint for imm_stage4d_sequential_rivals."""

from __future__ import annotations

import argparse
import json
import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

from imm_latent_physics_world.world import VOCAB_SIZE, assert_world_sha
from imm_stage4a_rls.model import AffineStableRLSModel, assert_param_band, device_report, set_device
from imm_stage4d_sequential_rivals.campaign import gate_sha256, judge_scorecard, load_gates, run_plumbing
from imm_stage4d_sequential_rivals.model import GatedDeltaNetModel, TTTLinearModel
from imm_stage4d_sequential_rivals.pool_jobs import run_pool


def main() -> None:
    parser = argparse.ArgumentParser(prog="imm_stage4d_sequential_rivals")
    sub = parser.add_subparsers(dest="cmd", required=True)
    for c in ("selfcheck", "plumbing", "pool", "judge"):
        sub.add_parser(c)
    args = parser.parse_args()

    gates = load_gates()
    world_sha = assert_world_sha(gates["world_sha"])
    set_device("cuda:0")

    if args.cmd == "selfcheck":
        m_dn = GatedDeltaNetModel(VOCAB_SIZE, int(gates["ff_trunk"]), int(gates["ff_dn"]))
        m_ttt = TTTLinearModel(VOCAB_SIZE, int(gates["ff_trunk"]), int(gates["ff_ttt"]))
        m_rls = AffineStableRLSModel(VOCAB_SIZE, arm="obs_filtered")
        assert_param_band(m_dn.param_breakdown(), "4d-GatedDeltaNet")
        assert_param_band(m_ttt.param_breakdown(), "4d-TTT-Linear")
        assert_param_band(m_rls.param_breakdown(), "4d-RLS-ObsFiltered-BayesCal")
        print(
            json.dumps(
                {
                    "selfcheck": "ok",
                    "gate_hash": gate_sha256(),
                    "world_sha": world_sha,
                    "params": {
                        "4d-GatedDeltaNet": m_dn.param_breakdown(),
                        "4d-TTT-Linear": m_ttt.param_breakdown(),
                        "4d-RLS-ObsFiltered-BayesCal": m_rls.param_breakdown(),
                    },
                    "compute": device_report(),
                },
                indent=2,
            )
        )
    elif args.cmd == "plumbing":
        print(json.dumps(run_plumbing(), indent=2))
    elif args.cmd == "pool":
        print(json.dumps(run_pool(), indent=2))
    elif args.cmd == "judge":
        sc = judge_scorecard()
        dn = sc["pooled"]["arms"]["gated_deltanet"]
        ttt = sc["pooled"]["arms"]["ttt_linear"]
        rls = sc["pooled"]["arms"]["rls_obs_bayescal"]
        print(
            json.dumps(
                {
                    "judge": "ok",
                    "repeat_gap": sc["repeat_gap"],
                    "max_delta_acc_point_vs_bayescal": sc["max_delta_acc_point_vs_bayescal"],
                    "rls_point_vs_stage4a_max_acc_diff": sc["rls_point_vs_stage4a_max_acc_diff"],
                    "peak_vram_mib": sc["peak_vram_mib"],
                    "wall_clock_seconds": sc["wall_clock_seconds"],
                    "deltanet_hs_concat_p2_t0": dn["modes"]["concat"]["held_seen"]["p2_t0"],
                    "ttt_hs_concat_p2_t0": ttt["modes"]["concat"]["held_seen"]["p2_t0"],
                    "rls_point_hs_p2_t0": rls["modes"]["persistent_point"]["held_seen"]["p2_t0"],
                    "rls_bayescal_hs_p2_t0": rls["modes"]["persistent_bayescal"]["held_seen"]["p2_t0"],
                    "rls_kappas": rls["kappas"],
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
