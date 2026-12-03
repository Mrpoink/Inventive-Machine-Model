"""CLI entrypoint for imm_stage5b_fb15k237."""

from __future__ import annotations

import argparse
import json
import os

os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

from imm_stage5b_fb15k237.campaign import (
    _verify_split_invariants,
    gate_hash,
    judge_scorecard,
    load_gates,
    run_plumbing,
)
from imm_stage5b_fb15k237.dataset import build_fb15k237_dehubbed_bundle
from imm_stage5b_fb15k237.model import (
    CausalTFModel,
    GatedDeltaNetModel,
    SetObsRLSModel,
    assert_param_band,
    device_report,
    set_device,
)
from imm_stage5b_fb15k237.pool_jobs import run_pool


def main() -> None:
    parser = argparse.ArgumentParser(prog="imm_stage5b_fb15k237")
    sub = parser.add_subparsers(dest="cmd", required=True)
    for c in ("selfcheck", "plumbing", "pool", "judge"):
        sub.add_parser(c)
    args = parser.parse_args()

    gates = load_gates()
    set_device("cuda:0")

    if args.cmd == "selfcheck":
        b = build_fb15k237_dehubbed_bundle(expected_split_sha=str(gates["expected_split_sha"]))
        _verify_split_invariants(b, gates)
        m_tf = CausalTFModel(b.vocab_size, ff=int(gates["ff_causaltf"]))
        m_dn = GatedDeltaNetModel(b.vocab_size, ff=int(gates["ff_deltanet"]))
        m_rls = SetObsRLSModel(
            b.vocab_size,
            len(b.train_entities),
            ff_rel=int(gates["ff_set_rel"]),
            ff_obs=int(gates["ff_set_obs"]),
            d_sigma=int(gates["d_sigma"]),
            d_mu=int(gates["d_mu"]),
            n_ops=int(gates["n_ops"]),
            s_init=float(gates["s_init"]),
        )
        p_tf = m_tf.param_breakdown()
        p_dn = m_dn.param_breakdown()
        p_rls = m_rls.param_breakdown()
        assert_param_band(p_tf, "5b-CausalTF", int(gates["non_emb_lo"]), int(gates["non_emb_hi"]))
        assert_param_band(p_dn, "5b-GatedDeltaNet", int(gates["non_emb_lo"]), int(gates["non_emb_hi"]))
        assert_param_band(p_rls, "5b-SetObsRLS", int(gates["non_emb_lo"]), int(gates["non_emb_hi"]))
        print(
            json.dumps(
                {
                    "selfcheck": "ok",
                    "gate_hash": gate_hash(gates),
                    "split_sha256": b.split_sha256,
                    "diagnostics": b.split_diagnostics,
                    "params": {"causaltf": p_tf, "gated_deltanet": p_dn, "set_obs_rls": p_rls},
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
        summary = {
            "judge": "ok",
            "gate_hash": sc["gate_hash"],
            "split_sha256": sc["split_sha256"],
            "repeat_gap": sc["repeat_gap"],
            "peak_vram_mib": sc["peak_vram_mib"],
            "wall_clock_seconds": sc["wall_clock_seconds"],
            "causaltf_single_s2_all": sc["pooled"]["causaltf"]["modes"]["single_session"]["slices"]["s2_all"],
            "causaltf_concat_s2_all": sc["pooled"]["causaltf"]["modes"]["concat_icl"]["slices"]["s2_all"],
            "deltanet_single_s2_all": sc["pooled"]["gated_deltanet"]["modes"]["single_session"]["slices"]["s2_all"],
            "deltanet_concat_s2_all": sc["pooled"]["gated_deltanet"]["modes"]["concat_icl"]["slices"]["s2_all"],
            "setrls_off_s2_all": sc["pooled"]["set_obs_rls"]["modes"]["off"]["slices"]["s2_all"],
            "setrls_ep_s2_all": sc["pooled"]["set_obs_rls"]["modes"]["episodic"]["slices"]["s2_all"],
            "setrls_pt_s2_all": sc["pooled"]["set_obs_rls"]["modes"]["persistent_point"]["slices"]["s2_all"],
            "setrls_bc_s2_all": sc["pooled"]["set_obs_rls"]["modes"]["persistent_bayescal"]["slices"]["s2_all"],
            "setrls_mdl": sc["pooled"]["set_obs_rls"]["mdl"],
        }
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
