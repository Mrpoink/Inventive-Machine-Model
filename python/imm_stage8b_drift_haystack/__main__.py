"""CLI entrypoint for imm_stage8b_drift_haystack."""

from __future__ import annotations

import argparse
import json
import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch

torch.set_num_threads(1)

from imm_latent_physics_world.world import VOCAB_SIZE, assert_world_sha  # noqa: E402
from imm_stage4a_rls.model import AffineStableRLSModel, assert_param_band, device_report, set_device  # noqa: E402
from imm_stage8b_drift_haystack.campaign import gate_sha256, judge_scorecard, load_gates, run_plumbing  # noqa: E402
from imm_stage8b_drift_haystack.models import PosFreeGatedDeltaNetModel, PosFreeTTTLinearModel  # noqa: E402
from imm_stage8b_drift_haystack.pool_jobs import run_pool  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(prog="imm_stage8b_drift_haystack")
    sub = parser.add_subparsers(dest="cmd", required=True)
    for c in ("selfcheck", "plumbing", "pool", "judge"):
        sub.add_parser(c)
    args = parser.parse_args()

    gates = load_gates()
    world_sha = assert_world_sha(gates["world_sha"])
    set_device("cuda:0")

    if args.cmd == "selfcheck":
        m_dn = PosFreeGatedDeltaNetModel(VOCAB_SIZE, int(gates["ff_trunk"]), int(gates["ff_dn"]))
        m_ttt = PosFreeTTTLinearModel(VOCAB_SIZE, int(gates["ff_trunk"]), int(gates["ff_ttt"]))
        m_rls = AffineStableRLSModel(VOCAB_SIZE, arm="obs_filtered")
        assert_param_band(m_dn.param_breakdown(), "8b-GatedDeltaNet")
        assert_param_band(m_ttt.param_breakdown(), "8b-TTT-Linear")
        assert_param_band(m_rls.param_breakdown(), "8b-IMM-ObsFiltered")
        print(
            json.dumps(
                {
                    "selfcheck": "ok",
                    "gate_hash": gate_sha256(),
                    "world_sha": world_sha,
                    "params": {
                        "8b-GatedDeltaNet": m_dn.param_breakdown(),
                        "8b-TTT-Linear": m_ttt.param_breakdown(),
                        "8b-IMM-ObsFiltered": m_rls.param_breakdown(),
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
        print(
            json.dumps(
                {
                    "judge": "ok",
                    "gate_hash": sc["gate_hash"],
                    "world_sha": sc["world_sha"],
                    "repeat_gap": sc["repeat_gap"],
                    "future_peek_t36_max": sc["future_peek_t36_max"],
                    "peak_vram_mib": sc["peak_vram_mib"],
                    "wall_clock_seconds": sc["wall_clock_seconds"],
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
