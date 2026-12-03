"""CLI entrypoint for imm_stage4c_mlp_readout."""

from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import argparse
import json

import torch

torch.set_num_threads(1)

from imm_latent_physics_world.world import VOCAB_SIZE, assert_world_sha
from imm_stage4a_rls.model import assert_param_band, device_report, set_device
from imm_stage4c_mlp_readout.campaign import (
    gate_sha256,
    judge_scorecard,
    load_gates,
    run_plumbing,
)
from imm_stage4c_mlp_readout.model import MLPReadoutStableRLSModel
from imm_stage4c_mlp_readout.pool_jobs import run_pool


def main() -> None:
    parser = argparse.ArgumentParser(prog="imm_stage4c_mlp_readout")
    sub = parser.add_subparsers(dest="cmd", required=True)
    for c in ("selfcheck", "plumbing", "pool", "judge"):
        sub.add_parser(c)
    args = parser.parse_args()

    gates = load_gates()
    world_sha = assert_world_sha(gates["world_sha"])
    set_device("cuda:0")

    if args.cmd == "selfcheck":
        m = MLPReadoutStableRLSModel(
            vocab_size=VOCAB_SIZE,
            ff_sig=int(gates["ff_sig"]),
            mlp_hidden=int(gates["mlp_hidden"]),
        )
        pinfo = m.param_breakdown()
        assert_param_band(pinfo, "4c-MLPOut")
        assert pinfo["non_emb"] == int(gates["non_emb_expected"]), (
            f"Expected non_emb={gates['non_emb_expected']}, got {pinfo['non_emb']}"
        )
        print(
            json.dumps(
                {
                    "selfcheck": "ok",
                    "gate_hash": gate_sha256(),
                    "world_sha": world_sha,
                    "params": pinfo,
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
        m_a = sc["pooled"]["arms"]["mlp_out"]
        mn_a = sc["pooled"]["arms"]["mlp_out_nuc"]
        print(
            json.dumps(
                {
                    "judge": "ok",
                    "repeat_gap": sc["repeat_gap"],
                    "peak_vram_mib": sc["peak_vram_mib"],
                    "wall_clock_seconds": sc["wall_clock_seconds"],
                    "mlp_out": {
                        "hs_p2_t0": m_a["modes"]["persistent"]["held_seen"]["p2_t0"]["acc"],
                        "hs_p2_all": m_a["modes"]["persistent"]["held_seen"]["p2_all"]["acc"],
                        "hn_p2_t0": m_a["modes"]["persistent"]["held_novel"]["p2_t0"]["acc"],
                        "hn_p2_all": m_a["modes"]["persistent"]["held_novel"]["p2_all"]["acc"],
                        "mdl_auroc": m_a["mdl"]["nll_auroc_held_vs_noise"],
                        "m_eff_rank": m_a["m_train_spectrum"]["eff_rank"],
                    },
                    "mlp_out_nuc": {
                        "hs_p2_t0": mn_a["modes"]["persistent"]["held_seen"]["p2_t0"]["acc"],
                        "hs_p2_all": mn_a["modes"]["persistent"]["held_seen"]["p2_all"]["acc"],
                        "hn_p2_t0": mn_a["modes"]["persistent"]["held_novel"]["p2_t0"]["acc"],
                        "hn_p2_all": mn_a["modes"]["persistent"]["held_novel"]["p2_all"]["acc"],
                        "mdl_auroc": mn_a["mdl"]["nll_auroc_held_vs_noise"],
                        "m_eff_rank": mn_a["m_train_spectrum"]["eff_rank"],
                    },
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
