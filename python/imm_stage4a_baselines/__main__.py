"""CLI entrypoint for imm_stage4a_baselines."""

from __future__ import annotations

import argparse
import json

from imm_latent_physics_world.world import assert_world_sha
from imm_stage4a_baselines.campaign import (
    gate_sha256,
    judge_scorecard,
    load_gates,
    run_plumbing,
)
from imm_stage4a_baselines.model import (
    CausalTFModel,
    FF_CAUSAL,
    FF_ZEROMETA,
    StableZeroMetaModel,
    assert_param_band,
    device_report,
    set_device,
)
from imm_stage4a_baselines.pool_jobs import run_pool


def main() -> None:
    parser = argparse.ArgumentParser(prog="imm_stage4a_baselines")
    sub = parser.add_subparsers(dest="cmd", required=True)
    for c in ("selfcheck", "plumbing", "pool", "judge"):
        sub.add_parser(c)
    args = parser.parse_args()

    gates = load_gates()
    world_sha = assert_world_sha(gates["world_sha"])
    set_device("cuda:0")

    if args.cmd == "selfcheck":
        from imm_latent_physics_world.world import VOCAB_SIZE

        tf = CausalTFModel(vocab_size=VOCAB_SIZE, ff=FF_CAUSAL)
        zm = StableZeroMetaModel(vocab_size=VOCAB_SIZE, ff=FF_ZEROMETA)
        assert_param_band(tf.param_breakdown(), "4a-CausalTF")
        assert_param_band(zm.param_breakdown(), "4a-Stable-ZeroMeta")
        print(
            json.dumps(
                {
                    "selfcheck": "ok",
                    "gate_hash": gate_sha256(),
                    "world_sha": world_sha,
                    "params": {
                        "4a-CausalTF": tf.param_breakdown(),
                        "4a-Stable-ZeroMeta": zm.param_breakdown(),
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
                    "peak_vram_mib": sc["peak_vram_mib"],
                    "wall_clock_seconds": sc["wall_clock_seconds"],
                    "causaltf_single_held_seen_p2_t0": sc["pooled"]["arms"]["causaltf_single"]["splits"]["held_seen"]["p2_t0"]["acc"],
                    "causaltf_concat_held_seen_p2_t0": sc["pooled"]["arms"]["causaltf_concat"]["splits"]["held_seen"]["p2_t0"]["acc"],
                    "causaltf_concat_held_novel_p2_t0": sc["pooled"]["arms"]["causaltf_concat"]["splits"]["held_novel"]["p2_t0"]["acc"],
                    "zerometa_held_seen_p2_t0": sc["pooled"]["arms"]["stable_zerometa"]["splits"]["held_seen"]["p2_t0"]["acc"],
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
