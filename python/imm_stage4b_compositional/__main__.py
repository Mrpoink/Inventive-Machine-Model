"""CLI entrypoint for imm_stage4b_compositional."""

from __future__ import annotations

import argparse
import json

from imm_latent_physics_world.world import VOCAB_SIZE, assert_world_sha
from imm_stage4a_rls.model import AffineStableRLSModel, assert_param_band, device_report, set_device
from imm_stage4b_compositional.campaign import (
    gate_sha256,
    judge_scorecard,
    load_gates,
    run_plumbing,
    sweep_lambda_nuc_seed209,
)
from imm_stage4b_compositional.pool_jobs import run_pool


def main() -> None:
    parser = argparse.ArgumentParser(prog="imm_stage4b_compositional")
    sub = parser.add_subparsers(dest="cmd", required=True)
    for c in ("sweep209", "selfcheck", "plumbing", "pool", "judge"):
        sub.add_parser(c)
    args = parser.parse_args()

    gates = load_gates()
    world_sha = assert_world_sha(gates["world_sha"])
    set_device("cuda:0")

    if args.cmd == "sweep209":
        print(json.dumps(sweep_lambda_nuc_seed209(), indent=2))
    elif args.cmd == "selfcheck":
        m = AffineStableRLSModel(vocab_size=VOCAB_SIZE, arm="obs_filtered")
        pinfo = m.param_breakdown()
        assert_param_band(pinfo, "4b-ObsFiltered")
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
        nn_a = sc["pooled"]["arms"]["nuc_norm"]
        nd_a = sc["pooled"]["arms"]["nuc_drop"]
        print(
            json.dumps(
                {
                    "judge": "ok",
                    "repeat_gap": sc["repeat_gap"],
                    "peak_vram_mib": sc["peak_vram_mib"],
                    "wall_clock_seconds": sc["wall_clock_seconds"],
                    "nuc_norm": {
                        "hs_p2_t0": nn_a["modes"]["persistent"]["held_seen"]["p2_t0"]["acc"],
                        "hs_p2_all": nn_a["modes"]["persistent"]["held_seen"]["p2_all"]["acc"],
                        "hn_p2_t0": nn_a["modes"]["persistent"]["held_novel"]["p2_t0"]["acc"],
                        "hn_p2_all": nn_a["modes"]["persistent"]["held_novel"]["p2_all"]["acc"],
                        "mdl_auroc": nn_a["mdl"]["nll_auroc_held_vs_noise"],
                        "m_eff_rank": nn_a["m_train_spectrum"]["eff_rank"],
                    },
                    "nuc_drop": {
                        "hs_p2_t0": nd_a["modes"]["persistent"]["held_seen"]["p2_t0"]["acc"],
                        "hs_p2_all": nd_a["modes"]["persistent"]["held_seen"]["p2_all"]["acc"],
                        "hn_p2_t0": nd_a["modes"]["persistent"]["held_novel"]["p2_t0"]["acc"],
                        "hn_p2_all": nd_a["modes"]["persistent"]["held_novel"]["p2_all"]["acc"],
                        "mdl_auroc": nd_a["mdl"]["nll_auroc_held_vs_noise"],
                        "m_eff_rank": nd_a["m_train_spectrum"]["eff_rank"],
                    },
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
