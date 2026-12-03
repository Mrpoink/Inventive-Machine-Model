"""CLI entrypoint for imm_stage7b_json_schema_invention (GPU 1 ONLY)."""

from __future__ import annotations

import argparse
import json
import os

os.environ["CUDA_VISIBLE_DEVICES"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import torch

from imm_stage7b_json_schema_invention.campaign import (
    gate_sha256,
    judge_scorecard,
    load_gates,
    run_plumbing,
)
from imm_stage7b_json_schema_invention.model import (
    D_MODEL,
    D_MU,
    D_SIGMA,
    AffineStableRLSModel,
    CausalTFRoPEModel,
    DeltaProductModel,
    Mamba2SSDModel,
    PrefixARDecoder7b,
    TTTLinearModel,
    assert_core_param_band,
    assert_dec_param_band,
    device_report,
    set_device,
)
from imm_stage7b_json_schema_invention.pool_jobs import run_pool
from imm_stage7b_json_schema_invention.world import VOCAB_SIZE, assert_world_sha


def main() -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.set_num_threads(1)

    parser = argparse.ArgumentParser(prog="imm_stage7b_json_schema_invention")
    sub = parser.add_subparsers(dest="cmd", required=True)
    for c in ("selfcheck", "plumbing", "pool", "judge"):
        sub.add_parser(c)
    args = parser.parse_args()

    gates = load_gates()
    world_sha = assert_world_sha(gates["world_sha"])
    set_device("cuda:0")

    if args.cmd == "selfcheck":
        core_models = {
            "causaltf_rope": CausalTFRoPEModel(VOCAB_SIZE, ff_trunk=int(gates["ff_trunk"]), ff_tf=int(gates["ff_tf_rope"])),
            "mamba2_ssd": Mamba2SSDModel(VOCAB_SIZE, ff_trunk=int(gates["ff_trunk"]), ff_mamba=int(gates["ff_mamba2"])),
            "deltaproduct": DeltaProductModel(VOCAB_SIZE, ff_trunk=int(gates["ff_trunk"]), ff_dp=int(gates["ff_deltaprod"])),
            "ttt_linear": TTTLinearModel(VOCAB_SIZE, ff_trunk=int(gates["ff_trunk"]), ff_ttt=int(gates["ff_ttt"])),
            "imm_v1": AffineStableRLSModel(VOCAB_SIZE),
        }
        dec_imm = PrefixARDecoder7b(d_cond=D_MU + D_SIGMA, ff_dec=int(gates["ff_dec_imm"]))
        dec_riv = PrefixARDecoder7b(d_cond=D_MODEL, ff_dec=int(gates["ff_dec_rival"]))
        for k, m in core_models.items():
            assert_core_param_band(m.param_breakdown(), k)
        assert_dec_param_band(dec_imm.param_breakdown(), "imm_v1-dec")
        assert_dec_param_band(dec_riv.param_breakdown(), "rival-dec")
        print(
            json.dumps(
                {
                    "selfcheck": "ok",
                    "gate_hash": gate_sha256(),
                    "world_sha": world_sha,
                    "core_params": {k: m.param_breakdown() for k, m in core_models.items()},
                    "dec_params": {"imm_v1": dec_imm.param_breakdown(), "rivals": dec_riv.param_breakdown()},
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
                    "peak_vram_mib": sc["peak_vram_mib"],
                    "wall_clock_seconds": sc["wall_clock_seconds"],
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
