"""CLI entrypoint for imm_stage5a_fb15k237."""

from __future__ import annotations

import argparse
import json
import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

from imm_stage5a_fb15k237.campaign import (
    _verify_split_invariants,
    gate_hash,
    judge_scorecard,
    load_gates,
    run_plumbing,
)
from imm_stage5a_fb15k237.dataset import build_fb15k237_inductive_bundle
from imm_stage5a_fb15k237.model import (
    CausalTFModel,
    ObsRLSModel,
    StableZeroMetaModel,
    assert_param_band,
    device_report,
    set_device,
)
from imm_stage5a_fb15k237.pool_jobs import run_pool


def main() -> None:
    parser = argparse.ArgumentParser(prog="imm_stage5a_fb15k237")
    sub = parser.add_subparsers(dest="cmd", required=True)
    for c in ("selfcheck", "plumbing", "pool", "judge"):
        sub.add_parser(c)
    args = parser.parse_args()

    gates = load_gates()
    set_device("cuda:0")

    if args.cmd == "selfcheck":
        b = build_fb15k237_inductive_bundle(expected_split_sha=str(gates["expected_split_sha"]))
        _verify_split_invariants(b, gates)
        m_tf = CausalTFModel(b.vocab_size, ff=int(gates["ff_causaltf"]))
        m_zm = StableZeroMetaModel(
            b.vocab_size,
            ff=int(gates["ff_zerometa"]),
            d_sigma=int(gates["d_sigma"]),
            n_ops=int(gates["n_ops"]),
            h_dim=int(gates["h_dim"]),
            mlp_hidden=int(gates["mlp_hidden"]),
            s_init=float(gates["s_init"]),
        )
        m_rls = ObsRLSModel(
            b.vocab_size,
            len(b.train_entities),
            b.ent_tok_start,
            ff_sigma=int(gates["ff_obsrls_sigma"]),
            ff_obs=int(gates["ff_obsrls_obs"]),
            d_sigma=int(gates["d_sigma"]),
            d_mu=int(gates["d_mu"]),
            h_dim=int(gates["h_dim"]),
            n_ops=int(gates["n_ops"]),
            mlp_hidden=int(gates["mlp_hidden"]),
            s_init=float(gates["s_init"]),
        )
        p_tf = m_tf.param_breakdown()
        p_zm = m_zm.param_breakdown()
        p_rls = m_rls.param_breakdown()
        assert_param_band(p_tf, "5a-CausalTF", int(gates["non_emb_lo"]), int(gates["non_emb_hi"]))
        assert_param_band(p_zm, "5a-Stable-ZeroMeta", int(gates["non_emb_lo"]), int(gates["non_emb_hi"]))
        assert_param_band(p_rls, "5a-ObsRLS", int(gates["non_emb_lo"]), int(gates["non_emb_hi"]))
        print(
            json.dumps(
                {
                    "selfcheck": "ok",
                    "gate_hash": gate_hash(gates),
                    "split_sha256": b.split_sha256,
                    "diagnostics": b.split_diagnostics,
                    "params": {"causaltf": p_tf, "stable_zerometa": p_zm, "obs_rls": p_rls},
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
            "zerometa_s2_all": sc["pooled"]["stable_zerometa"]["modes"]["default"]["slices"]["s2_all"],
            "obsrls_off_s2_all": sc["pooled"]["obs_rls"]["modes"]["off"]["slices"]["s2_all"],
            "obsrls_ep_s2_all": sc["pooled"]["obs_rls"]["modes"]["episodic"]["slices"]["s2_all"],
            "obsrls_per_s2_all": sc["pooled"]["obs_rls"]["modes"]["persistent"]["slices"]["s2_all"],
            "obsrls_mdl": sc["pooled"]["obs_rls"]["mdl"],
        }
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
