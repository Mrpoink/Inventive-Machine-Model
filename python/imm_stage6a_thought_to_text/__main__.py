"""CLI entrypoint for imm_stage6a_thought_to_text."""

from __future__ import annotations

import argparse
import json
import os

import torch

from imm_latent_physics_world.world import VOCAB_SIZE, assert_world_sha
from imm_stage4a_rls.model import AffineStableRLSModel, assert_param_band, device_report, set_device
from imm_stage6a_thought_to_text.campaign import gate_sha256, judge_scorecard, load_gates, run_plumbing
from imm_stage6a_thought_to_text.model import PosMLPDecoder, PrefixARDecoder, assert_dec_param_band
from imm_stage6a_thought_to_text.pool_jobs import run_pool


def main() -> None:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(1)

    parser = argparse.ArgumentParser(prog="imm_stage6a_thought_to_text")
    sub = parser.add_subparsers(dest="cmd", required=True)
    for c in ("selfcheck", "plumbing", "pool", "judge"):
        sub.add_parser(c)
    args = parser.parse_args()

    gates = load_gates()
    world_sha = assert_world_sha(gates["world_sha"])
    set_device("cuda:0")

    if args.cmd == "selfcheck":
        core = AffineStableRLSModel(vocab_size=VOCAB_SIZE, arm="obs_filtered")
        assert_param_band(core.param_breakdown(), "core-obs_filtered")
        assert core.param_breakdown()["non_emb"] == int(gates["core_non_emb_expected"])

        d_mlp = PosMLPDecoder(hidden=int(gates["posmlp_hidden"]), d_dec=int(gates["d_dec"]))
        d_ar = PrefixARDecoder(use_fsq=False)
        d_fsq = PrefixARDecoder(use_fsq=True)
        assert_dec_param_band(d_mlp.param_breakdown(), "6a-Joint-PosMLP")
        assert_dec_param_band(d_ar.param_breakdown(), "6a-Detached-PrefixAR")
        assert_dec_param_band(d_fsq.param_breakdown(), "6a-Detached-PrefixAR-FSQ-Verified")
        print(
            json.dumps(
                {
                    "selfcheck": "ok",
                    "gate_hash": gate_sha256(),
                    "world_sha": world_sha,
                    "core_params": core.param_breakdown(),
                    "dec_params": {
                        "joint_posmlp": d_mlp.param_breakdown(),
                        "detached_prefix_ar": d_ar.param_breakdown(),
                        "detached_prefix_ar_fsq_verified": d_fsq.param_breakdown(),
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
                    "repeat_gap": sc["repeat_gap"],
                    "core_delta_vs_4a_obs": sc["core_delta_vs_4a_obs"],
                    "peak_vram_mib": sc["peak_vram_mib"],
                    "wall_clock_seconds": sc["wall_clock_seconds"],
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
