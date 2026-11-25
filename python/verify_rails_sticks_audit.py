#!/usr/bin/env python3
"""
Adversarial re-verify for IMM-38 rails sticks community audit.

Hostile stance: sticks vs honest crutches vs load-bearing design.
No soft-pedal upgrades to general model / public beat.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def load(p: Path) -> dict:
    return json.loads(p.read_text())


def main() -> None:
    ap = argparse.ArgumentParser()
    root = Path(__file__).resolve().parents[1]
    data = root / "public" / "data"
    ap.add_argument("--rails-exp", default=str(data / "experiment_rails_off_open_tasks.json"))
    ap.add_argument("--rails-verify", default=str(data / "verify_rails_off_open_tasks.json"))
    ap.add_argument("--emit", default=str(data / "experiment_crutch_emit_lock.json"))
    ap.add_argument("--sigma", default=str(data / "experiment_crutch_frozen_sigma.json"))
    ap.add_argument("--naming", default=str(data / "experiment_crutch_invent_bind.json"))
    ap.add_argument("--k", default=str(data / "experiment_crutch_text_traj_k.json"))
    ap.add_argument("--birth", default=str(data / "experiment_crutch_pooled_birth.json"))
    ap.add_argument("--crutch-verify", default=str(data / "verify_crutch_options_campaign.json"))
    ap.add_argument("--out", default=str(data / "verify_rails_sticks_audit.json"))
    args = ap.parse_args()

    traps: dict[str, bool] = {}
    soft: dict[str, object] = {}

    rails_v = load(Path(args.rails_verify))
    rails_e = load(Path(args.rails_exp))
    crutch_v = load(Path(args.crutch_verify))
    emit = load(Path(args.emit))
    sigma = load(Path(args.sigma))
    naming = load(Path(args.naming))
    kdoc = load(Path(args.k))
    birth = load(Path(args.birth))

    traps["rails_off_verify_ok"] = rails_v.get("verdict") == "VERIFIED" and not rails_v.get(
        "hard_fails"
    )
    traps["crutch_verify_ok"] = crutch_v.get("overall") == "VERIFIED"
    traps["public_beat_false"] = (
        rails_e.get("public_beat_claim") is False
        and emit.get("public_beat_claim") is False
        and crutch_v.get("public_beat_claim") is False
    )

    s = rails_e.get("summary") or {}
    fc = s.get("fair_compose") or {}
    traps["rebuild_continuous_dies"] = float(fc.get("rails_on_all_sup_rebuild", 1)) == 0.0
    traps["rails_off_compose_strong"] = float(fc.get("rails_off_all_sup", 0)) > 0.90
    traps["mode_oracle_perfect"] = float(fc.get("rails_on_mode_oracle", 0)) == 1.0
    traps["mode_noise_hurts"] = float(fc.get("rails_on_mode_noise", 1)) < 0.25
    traps["icl_crutch_vs_tf"] = float(fc.get("rails_on_half_icl", 0)) > float(
        fc.get("tf_half_icl", 1)
    ) + 0.10
    traps["coding_tf_win_recorded"] = bool((s.get("beats") or {}).get("coding_bracket_tf_wins"))
    traps["n_compete_recorded"] = int(s.get("n_compete") or 0) == 4

    # Mode open-k ban
    mode_flags = []
    for r in rails_e.get("fair_compose_runs") or []:
        mode_flags.append(r.get("rails_on", {}).get("is_open_k_mode") is False)
    traps["mode_not_open_k"] = bool(mode_flags) and all(mode_flags)
    traps["k_mode_bits_not_open"] = kdoc.get("controls", {}).get("mode_bits_is_open_k") is False

    # Emit drop
    traps["emit_hard_pass"] = emit["results"]["hard_law_rebuild"]["judgment"]["verdict"] == "PASS"
    traps["emit_free_fail"] = emit["results"]["free_yhat_nn_snap"]["judgment"]["verdict"] == "FAIL"
    traps["emit_proc_fail"] = (
        emit["results"]["procrustes_free_emit"]["judgment"]["verdict"] == "FAIL"
    )
    traps["emit_soft_fail"] = emit["results"]["soft_mix_snap_emit"]["judgment"]["verdict"] == "FAIL"

    # Sigma drop
    traps["sigma_shared_pass"] = (
        sigma["results"]["shared_frozen"]["judgment"]["verdict"] == "PASS"
    )
    for arm in ("per_cab_sigma", "thawed_shared", "mu_only_no_sigma", "vq_slot_codebook"):
        traps[f"sigma_{arm}_fail"] = sigma["results"][arm]["judgment"]["verdict"] == "FAIL"

    # Naming
    traps["naming_bind_pass"] = (
        naming["results"]["birth_beta_bind"]["judgment"]["verdict"] == "PASS"
    )
    traps["naming_char_fail"] = naming["results"]["char_cs_probe"]["judgment"]["verdict"] == "FAIL"

    # k cues
    traps["query_only_chance"] = (
        float(kdoc["results"]["query_only"]["judgment"]["mean"]["k_acc"]) <= 0.35
    )
    traps["demo_k_pass"] = kdoc["results"]["ft_text_demo_vote"]["judgment"]["verdict"] == "PASS"
    traps["unlabeled_fail"] = kdoc["results"]["unlabeled_window"]["judgment"]["verdict"] == "FAIL"

    # Birth
    traps["pooled_spike_low"] = (
        float(birth["results"]["pooled_k3_mean"]["judgment"]["mean"]["spike_birth_rate"]) <= 0.05
    )
    traps["single_spikes"] = (
        float(birth["results"]["single_step_tau"]["judgment"]["mean"]["spike_birth_rate"]) >= 0.40
    )
    traps["single_not_pooled_eligible"] = (
        birth["results"]["single_step_tau"]["judgment"]["pooled_win_eligible"] is False
    )

    # Classification honesty (informational locked claims)
    soft["invalidate_method_wholesale"] = False
    soft["invalidate_general_open_claims"] = True
    soft["is_general_model"] = False
    soft["rebuild_is_harmful_on_continuous"] = True
    soft["mode_is_stick"] = True
    soft["no_drop_crutch_replacement"] = True

    hard_fails = [k for k, v in traps.items() if not v]
    verdict = "VERIFIED" if not hard_fails else "FAIL"

    # Community reading locked — refuse soft upgrades
    community = {
        "general_open_public_beat_claims": "INVALIDATED",
        "free_motion_free_emit_claims": "INVALIDATED",
        "unsupervised_open_naming_claims": "INVALIDATED",
        "query_only_open_k_claims": "INVALIDATED",
        "scoped_constrained_architecture_paper": "NOT_INVALIDATED_IF_HONEST_SCOPE",
        "wholesale_method_is_fake": False,
        "bottom_line": (
            "Rails mixed: load-bearing for constrained spine; "
            "sticks/crutches for soft general/open claims. "
            "Laundering rails into general LM invalidates. "
            "Wholesale fake-method verdict refused."
        ),
    }

    out = {
        "title": "Rails sticks community audit — adversarial verify",
        "task": "IMM-38",
        "verdict": verdict,
        "adversarial": verdict,
        "public_beat_claim": False,
        "is_general_model": False,
        "invalidate_method_wholesale": False,
        "invalidate_general_open_claims": True,
        "traps": traps,
        "soft": soft,
        "hard_fails": hard_fails,
        "soft_fails": [],
        "community_verdict": community,
        "echo": {
            "rails_off_n_compete": s.get("n_compete"),
            "rebuild_all_sup": fc.get("rails_on_all_sup_rebuild"),
            "mode_oracle": fc.get("rails_on_mode_oracle"),
            "mode_noise": fc.get("rails_on_mode_noise"),
            "half_icl": fc.get("rails_on_half_icl"),
            "tf_half_icl": fc.get("tf_half_icl"),
        },
    }
    Path(args.out).write_text(json.dumps(out, indent=2))
    print(
        json.dumps(
            {
                "verdict": verdict,
                "hard_fails": hard_fails,
                "invalidate_general_open_claims": True,
                "invalidate_method_wholesale": False,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
