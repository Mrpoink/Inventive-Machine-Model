"""CLI entrypoint for imm_stage4a_rls."""

from __future__ import annotations

import argparse
import json

from imm_latent_physics_world.world import VOCAB_SIZE, assert_world_sha
from imm_stage4a_rls.campaign import gate_sha256, judge_scorecard, load_gates, run_plumbing
from imm_stage4a_rls.model import AffineStableRLSModel, assert_param_band, device_report, set_device
from imm_stage4a_rls.pool_jobs import run_pool


def main() -> None:
    parser = argparse.ArgumentParser(prog="imm_stage4a_rls")
    sub = parser.add_subparsers(dest="cmd", required=True)
    for c in ("selfcheck", "plumbing", "pool", "judge"):
        sub.add_parser(c)
    args = parser.parse_args()

    gates = load_gates()
    world_sha = assert_world_sha(gates["world_sha"])
    set_device("cuda:0")

    if args.cmd == "selfcheck":
        m_raw = AffineStableRLSModel(vocab_size=VOCAB_SIZE, arm="raw")
        m_obs = AffineStableRLSModel(vocab_size=VOCAB_SIZE, arm="obs_filtered")
        assert_param_band(m_raw.param_breakdown(), "4a-Stable-RLS-Raw")
        assert_param_band(m_obs.param_breakdown(), "4a-Stable-RLS-ObsFiltered")
        print(
            json.dumps(
                {
                    "selfcheck": "ok",
                    "gate_hash": gate_sha256(),
                    "world_sha": world_sha,
                    "params": {
                        "4a-Stable-RLS-Raw": m_raw.param_breakdown(),
                        "4a-Stable-RLS-ObsFiltered": m_obs.param_breakdown(),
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
        obs = sc["pooled"]["arms"]["obs_filtered"]
        raw = sc["pooled"]["arms"]["raw"]
        print(
            json.dumps(
                {
                    "judge": "ok",
                    "repeat_gap": sc["repeat_gap"],
                    "peak_vram_mib": sc["peak_vram_mib"],
                    "wall_clock_seconds": sc["wall_clock_seconds"],
                    "raw_hs_ep_t2_5": raw["modes"]["episodic"]["held_seen"]["p1_t2_5"]["acc"],
                    "obs_hs_ep_t2_5": obs["modes"]["episodic"]["held_seen"]["p1_t2_5"]["acc"],
                    "obs_hs_per_p2_t0": obs["modes"]["persistent"]["held_seen"]["p2_t0"]["acc"],
                    "obs_hn_per_p2_t0": obs["modes"]["persistent"]["held_novel"]["p2_t0"]["acc"],
                    "obs_mdl_auroc": obs["mdl"]["nll_auroc_held_vs_noise"],
                    "raw_mdl_auroc": raw["mdl"]["nll_auroc_held_vs_noise"],
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
