"""CLI entrypoint for imm_stage6b_joint_prefix_verified."""

from __future__ import annotations

import argparse
import json
import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch

from imm_latent_physics_world.world import VOCAB_SIZE, assert_world_sha
from imm_stage4a_rls.model import AffineStableRLSModel, assert_param_band, device_report, set_device
from imm_stage6a_thought_to_text.model import assert_dec_param_band
from imm_stage6b_joint_prefix_verified.campaign import (
    gate_sha256,
    judge_scorecard,
    load_gates,
    run_plumbing,
    run_sweep209,
)
from imm_stage6b_joint_prefix_verified.model import PrefixARDecoder6b
from imm_stage6b_joint_prefix_verified.pool_jobs import run_pool


def main() -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.set_num_threads(1)

    parser = argparse.ArgumentParser(prog="imm_stage6b_joint_prefix_verified")
    sub = parser.add_subparsers(dest="cmd", required=True)
    for c in ("selfcheck", "sweep209", "plumbing", "pool", "judge"):
        sub.add_parser(c)
    args = parser.parse_args()

    gates = load_gates()
    world_sha = assert_world_sha(gates["world_sha"])
    set_device("cuda:0")

    if args.cmd == "selfcheck":
        core = AffineStableRLSModel(vocab_size=VOCAB_SIZE, arm="obs_filtered")
        assert_param_band(core.param_breakdown(), "core-obs_filtered")
        assert core.param_breakdown()["non_emb"] == int(gates["core_non_emb_expected"])

        d_det = PrefixARDecoder6b(detach_prefix=True)
        d_jnt = PrefixARDecoder6b(detach_prefix=False)
        assert d_det.param_breakdown()["non_emb"] == int(gates["dec_non_emb_expected"])
        assert d_jnt.param_breakdown()["non_emb"] == int(gates["dec_non_emb_expected"])
        assert_dec_param_band(d_det.param_breakdown(), "6b-Detached-PrefixAR")
        assert_dec_param_band(d_jnt.param_breakdown(), "6b-Joint-PrefixAR")
        print(
            json.dumps(
                {
                    "selfcheck": "ok",
                    "gate_hash": gate_sha256(),
                    "world_sha": world_sha,
                    "core_params": core.param_breakdown(),
                    "dec_params": {
                        "detached_prefix_ar": d_det.param_breakdown(),
                        "joint_prefix_ar": d_jnt.param_breakdown(),
                    },
                    "compute": device_report(),
                },
                indent=2,
            )
        )
    elif args.cmd == "sweep209":
        print(json.dumps(run_sweep209(), indent=2))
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
                    "repeat_gap": sc["repeat_gap"],
                    "core_delta_vs_4a_obs": sc["core_delta_vs_4a_obs"],
                    "detached_greedy_vs_6a_delta": sc["detached_greedy_vs_6a_delta"],
                    "peak_vram_mib": sc["peak_vram_mib"],
                    "wall_clock_seconds": sc["wall_clock_seconds"],
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
