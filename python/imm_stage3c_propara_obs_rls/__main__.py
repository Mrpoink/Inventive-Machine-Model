"""CLI entrypoint for imm_stage3c_propara_obs_rls."""

from __future__ import annotations

import argparse
import json

from imm_stage3a_realworld.dataset import load_propara
from imm_stage3b_propara_rls.model import device_report, set_device
from imm_stage3c_propara_obs_rls.campaign import DEFAULT_RAW_DIR, gate_hash, judge_scorecard, load_gates, run_plumbing
from imm_stage3c_propara_obs_rls.model import ObsFilteredProParaRLSModel, assert_non_emb_band
from imm_stage3c_propara_obs_rls.pool_jobs import run_pool


def main() -> None:
    parser = argparse.ArgumentParser(prog="imm_stage3c_propara_obs_rls")
    sub = parser.add_subparsers(dest="cmd", required=True)
    for c in ("selfcheck", "plumbing", "pool", "judge"):
        sub.add_parser(c)
    args = parser.parse_args()

    gates = load_gates()
    set_device("cuda:0")

    if args.cmd == "selfcheck":
        b = load_propara(raw_dir=DEFAULT_RAW_DIR, seed=int(gates["plumbing_seed"]), add_negatives=True, strict_sha=True)
        assert b.dataset_sha == gates["dataset"]["expected_dataset_sha"]
        m1 = ObsFilteredProParaRLSModel(b.vocab_size, len(b.train_entities), ent_masked_sigma=False)
        m2 = ObsFilteredProParaRLSModel(b.vocab_size, len(b.train_entities), ent_masked_sigma=True)
        print(
            json.dumps(
                {
                    "selfcheck": "ok",
                    "gate_hash": gate_hash(gates),
                    "dataset_sha": b.dataset_sha,
                    "params": {
                        "obs_rls": assert_non_emb_band(m1),
                        "obs_rls_entmasked": assert_non_emb_band(m2),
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
        summary = {"judge": "ok", "repeat_gap": sc["repeat_gap"], "peak_vram_mib": sc["peak_vram_mib"], "wall_clock_seconds": sc["wall_clock_seconds"]}
        for ak in ("obs_rls", "obs_rls_entmasked"):
            p = sc["pooled"]["arms"][ak]["modes"]
            summary[ak] = {
                "off_held": p["rls_off"]["metrics"]["slices"]["held"]["acc"] if "metrics" in p["rls_off"] else p["rls_off"]["slices"]["held"]["acc"],
                "per_held": p["rls_on_persistent"]["slices"]["held"]["acc"],
                "per_para2": p["rls_on_persistent"]["slices"]["held_para2_plus"]["acc"],
                "mdl_all_absent": p["rls_on_persistent"]["mdl"]["step_t_ge_1_mdl_auroc"],
                "mdl_held_only": p["rls_on_persistent"]["mdl"]["held_only_t_ge_1_mdl_auroc"],
                "mean_m_norm": p["rls_on_persistent"]["mdl"]["mean_m_norm"],
            }
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
