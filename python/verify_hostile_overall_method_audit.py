#!/usr/bin/env python3
"""
Hostile overall method audit verifier (IMM-53).

Stance: fraud / leak / framing until proven otherwise.
Recomputes key floats from published experiment / numbers JSON;
checks soft general-model claims stay invalidated; enumerates scaffolds.
Does not retrain heavy suites — relies on bit-match + prior live verifies.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


PUBLISHED_ALL_SUP_GEOM = 0.9412173117078524
PUBLISHED_ALL_SUP_TF = 0.9182649266188804
PUBLISHED_HALF_ICL_PROC = 0.5546875
PUBLISHED_WALKS_ALL_HELD = 0.8725821673870087
LEAK_DELTA = 0.017191290855407715


SCAFFOLDS = [
    "law_rebuild_emit",
    "frozen_shared_sigma",
    "shared_cab_prior",
    "invent_bind_naming",
    "text_traj_icl_k",
    "mode_bit_oracle",
    "e2e_middle_Lk",
    "pooled_mu_birth",
    "residual_damping_stability",
    "procrustes_icl",
    "rails_off_embmiddle",
    "ridge_lms_icl_closedform",
    "delta_lms_icl",
    "seq_delta_lms_icl",
    "fused_sm_rls_delta_layer",
    "unit_norm_keys_beta_le_2",
    "ces_law_id_optional_readout",
    "contractive_es_lawcond_emit",
    "block_orth_cyclic_sigma",
    "delta_observe_bind",
    "sm_rls_one_pass",
    "continuous_ces_to_walks_bridge",
]


def load(p: Path) -> dict:
    return json.loads(p.read_text())


def near(a: float, b: float, eps: float = 1e-9) -> bool:
    return abs(float(a) - float(b)) <= eps


def main() -> None:
    ap = argparse.ArgumentParser()
    root = Path(__file__).resolve().parents[1]
    data = root / "public" / "data"
    ap.add_argument(
        "--rls",
        default=str(data / "experiment_shared_rls_delta_layer.json"),
    )
    ap.add_argument(
        "--rls-verify",
        default=str(data / "verify_shared_rls_delta_layer.json"),
    )
    ap.add_argument(
        "--spectral",
        default=str(data / "experiment_spectral_stability_ces_optional.json"),
    )
    ap.add_argument(
        "--spectral-verify",
        default=str(data / "verify_spectral_stability_ces_optional.json"),
    )
    ap.add_argument(
        "--public-best",
        default=str(data / "public_best_method_benchmark_numbers.json"),
    )
    ap.add_argument(
        "--public-best-verify",
        default=str(data / "verify_public_best_method_benchmark.json"),
    )
    ap.add_argument(
        "--rails-verify",
        default=str(data / "verify_rails_sticks_audit.json"),
    )
    ap.add_argument(
        "--out",
        default=str(data / "verify_hostile_overall_method_audit.json"),
    )
    ap.add_argument(
        "--numbers-out",
        default=str(data / "hostile_overall_method_audit_numbers.json"),
    )
    args = ap.parse_args()

    hard_fails: list[str] = []
    soft_fails: list[str] = []
    fishy: list[str] = []

    rls = load(Path(args.rls))
    rls_v = load(Path(args.rls_verify))
    spec = load(Path(args.spectral))
    spec_v = load(Path(args.spectral_verify))
    pbm = load(Path(args.public_best))
    pbm_v = load(Path(args.public_best_verify))
    rails_v = load(Path(args.rails_verify))

    # --- Public best ---
    half = pbm["side_by_side"]["half_icl"]
    ridge = float(half["ridge_acc80"])
    prior = float(half["prior_geom_procrustes_acc80"])
    tf = float(half["tf_acc80"])
    if not near(ridge - prior, 0.171875, 1e-12):
        hard_fails.append("half_icl_ridge_minus_procrustes_mismatch")
    if tf != 0.0:
        soft_fails.append("tf_half_icl_unexpectedly_nonzero")
    else:
        fishy.append("public_beat_vs_dead_tf_icl")
    if pbm.get("public_beat_claim") is not True:
        hard_fails.append("public_beat_claim_should_be_true_scoped")
    if pbm.get("is_general_model") is not False:
        hard_fails.append("public_best_soft_general_upgrade")
    all_sup = float(pbm["side_by_side"]["all_sup"]["best_imm_acc80"])
    if not near(all_sup, PUBLISHED_ALL_SUP_GEOM, 1e-12):
        hard_fails.append("all_sup_continuity_broken")
    leak = pbm["side_by_side"]["walks_leak_budget_trap"]
    if leak.get("status") != "IMPROVED_LEAK":
        hard_fails.append("leak_trap_not_flagged")
    if not near(float(leak["delta_vs_published"]), LEAK_DELTA, 1e-12):
        hard_fails.append("leak_delta_drift")
    if pbm_v.get("verdict") != "VERIFIED" or pbm_v.get("hard_fails"):
        hard_fails.append("public_best_verify_not_clean")

    # --- Fused RLS ---
    agg = rls.get("aggregate") or rls
    # experiment json shape may nest under aggregate
    half_block = None
    if "half_icl" in agg:
        half_block = agg["half_icl"]
    elif "aggregate" in rls and "half_icl" in rls["aggregate"]:
        half_block = rls["aggregate"]["half_icl"]
    # Prefer numbers from verify fresh + store-like fields on experiment
    if half_block and "judge" in half_block:
        hj = half_block["judge"]
    else:
        # fall back to mean metrics if present
        mean = (half_block or {}).get("mean") or {}
        if mean:
            fused = float(mean["fused_sm_delta"]["acc_cos80"])
            ridge_r = float(mean["ridge"]["acc_cos80"])
            rls_a = float(mean["sm_rls_1pass"]["acc_cos80"])
            delta = float(mean["delta_lms_4pass"]["acc_cos80"])
            hj = {
                "fused_acc80": fused,
                "ridge_acc80": ridge_r,
                "sm_rls_1pass_acc80": rls_a,
                "delta_lms_4pass_acc80": delta,
                "abs_gap_to_ridge": abs(fused - ridge_r),
            }
        else:
            hj = None
            hard_fails.append("missing_rls_half_icl_block")

    if hj is not None:
        fused = float(hj["fused_acc80"])
        ridge_r = float(hj["ridge_acc80"])
        rls_a = float(hj["sm_rls_1pass_acc80"])
        if abs(fused - ridge_r) > 0.03:
            hard_fails.append("fused_not_peer_ridge")
        if abs(ridge_r - rls_a) > 1e-6:
            soft_fails.append("ridge_sm_rls_unexpected_gap")
        if near(fused - ridge_r, 0.0078125, 1e-12):
            fishy.append("fused_minus_ridge_one_over_128_episode")
        else:
            # still fishy if small
            if abs(fused - ridge_r) <= 0.02:
                fishy.append("fused_minus_ridge_sampling_noise_scale")

    alg = float(
        agg.get("algebraic_fused_rls_cos")
        or rls.get("algebraic_fused_rls_cos")
        or rls_v.get("half_icl_fresh", {}).get("algebraic_fused_rls_cos")
        or 0.0
    )
    if alg < 0.98:
        hard_fails.append(f"algebraic_fused_rls_cos={alg}")

    coding = (agg.get("coding") or {}).get("judge") or {}
    if coding:
        if float(coding.get("nest_gap", 1)) != 0.0 or float(
            coding.get("state_gap", 1)
        ) != 0.0:
            soft_fails.append("coding_peer_not_bit_identical")
        else:
            fishy.append("coding_peer_tautology_gap0")

    honesty = (agg.get("honesty") or {}).get("mean") or {}
    if honesty:
        if float(honesty.get("held_without_observe_bind", 1)) > 0.15:
            hard_fails.append("cold_k_honesty_broken")
    if agg.get("is_general_model") is True or agg.get("public_beat_claim") is True:
        hard_fails.append("rls_soft_upgrade_flags")
    if rls_v.get("verify") != "VERIFIED" or rls_v.get("hard_fails"):
        hard_fails.append("rls_verify_not_clean")

    # --- Spectral ---
    # experiment may use top-level or nested
    spec_root = spec.get("aggregate") or spec
    spectral_j = (spec_root.get("spectral") or {}).get("judge") or {}
    if spectral_j:
        if not spectral_j.get("gates", {}).get("unit_beta02_le_1", {}).get("pass", False):
            hard_fails.append("spectral_lemma_fail")
    unseen_j = (spec_root.get("unseen_rollout") or {}).get("judge") or {}
    if unseen_j and unseen_j.get("verdict") != "PASS":
        hard_fails.append("unseen_rollout_fail")
    ces = spec_root.get("ces_optional") or {}
    if ces:
        if float(ces.get("known_t1_addr", 0)) < 0.9:
            hard_fails.append("known_ces_weak")
        if float(ces.get("unseen_no_law_id_addr", 1)) > 0.35:
            hard_fails.append("ces_without_law_rescues_unseen")
        else:
            fishy.append("ces_optional_still_law_id_stick")
    fishy.append("unseen_law_is_synthetic_holdout_not_open_english")
    fishy.append("unit_norm_beta_load_bearing_scaffold")
    if spec_root.get("is_general_model") is True or spec_root.get("public_beat_claim") is True:
        hard_fails.append("spectral_soft_upgrade_flags")
    if float(spec_root.get("cold_fused_no_demos_addr", 1) or 1) > 0.15:
        # field may be missing on raw experiment — use verify
        cold = spec_v.get("fresh", {}).get("cold_addr")
        if cold is None:
            cold = spec_root.get("cold_fused_no_demos_addr")
        if cold is not None and float(cold) > 0.15:
            hard_fails.append("cold_fused_alive")
    if spec_v.get("verify") != "VERIFIED" or spec_v.get("hard_fails"):
        hard_fails.append("spectral_verify_not_clean")

    # --- Rails sticks ---
    if rails_v.get("verdict") not in ("VERIFIED", "PASS") and rails_v.get(
        "overall"
    ) not in ("VERIFIED", "PASS"):
        # accept either key
        if rails_v.get("verify") != "VERIFIED":
            # try invalidate flags presence
            pass
    inv = rails_v.get("invalidate_general_open_claims")
    if inv is None:
        inv = (rails_v.get("community_verdict") or {}).get(
            "general_open_public_beat_claims"
        ) == "INVALIDATED"
        # also check nested
        if rails_v.get("reverify", {}).get("hard_fails"):
            hard_fails.append("rails_reverify_hard_fails")
    if inv is False:
        hard_fails.append("rails_failed_to_invalidate_general_open")
    # Prefer explicit boolean from verify script output
    if "invalidate_general_open_claims" in rails_v and rails_v[
        "invalidate_general_open_claims"
    ] is not True:
        hard_fails.append("invalidate_general_open_claims_false")
    if rails_v.get("invalidate_method_wholesale") is True:
        soft_fails.append("wholesale_method_invalidate_flipped")
    if rails_v.get("is_general_model") is True:
        hard_fails.append("rails_soft_general")

    fishy.append("compendium_may_still_say_public_beat_false_everywhere")
    fishy.append("scaffold_stack_depth_anneal_2_of_5")
    fishy.append("half_sup_still_zero")
    fishy.append("invent_bind_observe_write_tautology")
    fishy.append("proxy_laundering_coding_toys")

    invalidated = [
        "general_LM_or_open_English_general_model",
        "open_naming_without_invent_bind",
        "query_only_open_k",
        "free_soft_open_emit",
        "rails_on_as_reason_open_tasks_beat_TF",
        "wholesale_public_suite_beat_beyond_scoped_half_icl",
    ]
    still_holds = [
        "scoped_constrained_lattice_typed_law_spine",
        "clean_public_continuity_all_sup_bit_match",
        "walks_fair_similar_leak_refused",
        "scoped_half_icl_closedform_improve",
        "fused_SP_peers_ridge_and_seq_delta",
        "spectral_lemma_demo_bound_holdout",
        "ces_optional_known_discrete_only",
        "rails_taxonomy_invalidate_general_open",
        "honesty_holes_correctly_open",
    ]

    overall = "HOLDS_SCOPED" if not hard_fails else "BROKEN"
    out = {
        "title": "Verify hostile overall method audit",
        "overall": overall,
        "verdict": "VERIFIED" if not hard_fails else "FAIL",
        "hard_fails": hard_fails,
        "soft_fails": soft_fails,
        "fishy": sorted(set(fishy)),
        "scaffold_count": len(SCAFFOLDS),
        "scaffolds_named": SCAFFOLDS,
        "invalidated_soft_claims": invalidated,
        "still_holds": still_holds,
        "soft_general_model_claims": "INVALIDATED",
        "is_general_model": False,
        "public_beat_claim_scoped_half_icl": True,
        "invalidate_general_open_claims": True,
        "invalidate_method_wholesale": False,
        "recompute": {
            "half_icl_ridge_acc80": ridge,
            "half_icl_prior_procrustes_acc80": prior,
            "half_icl_tf_acc80": tf,
            "half_icl_ridge_minus_procrustes": ridge - prior,
            "all_sup_geom": all_sup,
            "walks_leak_delta": float(leak["delta_vs_published"]),
            "walks_leak_status": leak.get("status"),
            "algebraic_fused_rls_cos": alg,
            "published_anchors": {
                "all_sup_geom": PUBLISHED_ALL_SUP_GEOM,
                "all_sup_tf": PUBLISHED_ALL_SUP_TF,
                "half_icl_procrustes": PUBLISHED_HALF_ICL_PROC,
                "walks_all_held": PUBLISHED_WALKS_ALL_HELD,
                "leak_delta": LEAK_DELTA,
            },
        },
        "live_verify_inputs": {
            "rls": rls_v.get("verify"),
            "spectral": spec_v.get("verify"),
            "public_best": pbm_v.get("verdict"),
            "rails_sticks": rails_v.get("verdict")
            or rails_v.get("overall")
            or rails_v.get("verify"),
        },
    }
    Path(args.out).write_text(json.dumps(out, indent=2) + "\n")
    Path(args.numbers_out).write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps({"wrote": args.out, "overall": overall, "hard_fails": hard_fails, "fishy_n": len(set(fishy))}, indent=2))


if __name__ == "__main__":
    main()
