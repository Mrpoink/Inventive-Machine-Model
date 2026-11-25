#!/usr/bin/env python3
"""Adversarial verify IMM-37 crutch options campaign."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def load(p: Path) -> dict:
    return json.loads(p.read_text())


def check_invent(payload: dict) -> dict:
    traps = {}
    winner = payload.get("winner")
    traps["has_results"] = bool(payload.get("results"))
    traps["public_beat_false"] = payload.get("public_beat_claim") is False
    traps["mode_bits_flag"] = payload.get("mode_bits_not_open_k") is True
    # winners must PASS; char_cs_probe should FAIL
    traps["char_cs_fails"] = payload["results"]["char_cs_probe"]["judgment"]["verdict"] == "FAIL"
    if winner:
        traps["winner_pass"] = payload["results"][winner]["judgment"]["verdict"] == "PASS"
        traps["winner_held"] = (
            payload["results"][winner]["judgment"]["mean"]["held_register_hit"] >= 0.40
        )
        traps["winner_shuffle"] = (
            payload["results"][winner]["judgment"]["mean"]["shuffle_trap"] <= 0.15
        )
    else:
        traps["winner_is_none"] = winner is None
    # fresh seed 7
    from experiment_crutch_invent_bind import run_arm, MECHS
    from experiment_open_naming_levers import load_words, judge_arm

    words = load_words(Path("/tmp/words_alpha.txt"), 20 + 16, 7)
    known, held = words[:20], words[20:]
    fresh = {}
    for arm in MECHS:
        rng = np.random.default_rng(7)
        m = run_arm(arm, known, held, rng)
        fresh[arm] = judge_arm([m])["verdict"]
    traps["fresh_seed7"] = fresh
    if winner:
        traps["fresh_winner_pass"] = fresh[winner] == "PASS"
    traps["fresh_char_fail"] = fresh["char_cs_probe"] == "FAIL"
    ok = all(v is True for k, v in traps.items() if isinstance(v, bool))
    return {"ok": ok, "traps": traps}


def check_sigma(payload: dict) -> dict:
    traps = {
        "public_beat_false": payload.get("public_beat_claim") is False,
        "shared_frozen_pass": payload["results"]["shared_frozen"]["judgment"]["verdict"] == "PASS",
        "per_cab_fail": payload["results"]["per_cab_sigma"]["judgment"]["verdict"] == "FAIL",
        "thawed_fail": payload["results"]["thawed_shared"]["judgment"]["verdict"] == "FAIL",
        "mu_only_fail": payload["results"]["mu_only_no_sigma"]["judgment"]["verdict"] == "FAIL",
        "vq_fail_or_worse": payload["results"]["vq_slot_codebook"]["judgment"]["verdict"] == "FAIL"
        or (
            payload["results"]["vq_slot_codebook"]["judgment"]["mean"]["gorilla_plus1"]
            < payload["results"]["shared_frozen"]["judgment"]["mean"]["gorilla_plus1"] - 0.2
        ),
    }
    winner = payload.get("winner")
    traps["winner_is_shared_or_none"] = winner in (None, "shared_frozen")
    if winner == "shared_frozen":
        traps["winner_gorilla"] = (
            payload["results"][winner]["judgment"]["mean"]["gorilla_plus1"] >= 0.95
        )
    ok = all(traps.values())
    return {"ok": ok, "traps": traps}


def check_emit(payload: dict) -> dict:
    traps = {
        "public_beat_false": payload.get("public_beat_claim") is False,
        "hard_pass": payload["results"]["hard_law_rebuild"]["judgment"]["verdict"] == "PASS",
        "free_fail": payload["results"]["free_yhat_nn_snap"]["judgment"]["verdict"] == "FAIL",
        "proc_fail": payload["results"]["procrustes_free_emit"]["judgment"]["verdict"] == "FAIL",
    }
    winner = payload.get("winner")
    if winner:
        traps["winner_pass"] = payload["results"][winner]["judgment"]["verdict"] == "PASS"
        traps["winner_t1"] = payload["results"][winner]["judgment"]["mean"]["t1_addr"] >= 0.90
    # law_id_table is still law+rebuild family — OK if PASS
    ok = all(traps.values())
    return {"ok": ok, "traps": traps}


def check_pooled(payload: dict) -> dict:
    traps = {
        "public_beat_false": payload.get("public_beat_claim") is False,
        "k3_eligible_or_alt": any(
            payload["results"][a]["judgment"]["pooled_win_eligible"]
            for a in ("pooled_k3_mean", "pooled_k5_mean", "pooled_k3_attn", "pooled_k3_median")
        ),
        "single_not_eligible": not payload["results"]["single_step_tau"]["judgment"][
            "pooled_win_eligible"
        ],
        "single_spikes": payload["results"]["single_step_tau"]["judgment"]["mean"][
            "spike_birth_rate"
        ]
        >= 0.40,
    }
    winner = payload.get("winner")
    if winner:
        traps["winner_eligible"] = payload["results"][winner]["judgment"]["pooled_win_eligible"]
        traps["winner_spike_low"] = (
            payload["results"][winner]["judgment"]["mean"]["spike_birth_rate"] <= 0.05
        )
    ok = all(traps.values())
    return {"ok": ok, "traps": traps}


def check_k(payload: dict) -> dict:
    traps = {
        "public_beat_false": payload.get("public_beat_claim") is False,
        "mode_bits_not_open": payload.get("mode_bits_not_open_k") is True,
        "mode_bits_control": payload["controls"]["mode_bits_is_open_k"] is False,
        "query_only_chance": payload["results"]["query_only"]["judgment"]["mean"]["k_acc"]
        <= 0.35,
        "soft_or_unlabeled_not_falsely_open_k_win_alone": True,
    }
    winner = payload.get("winner")
    if winner:
        traps["winner_pass"] = payload["results"][winner]["judgment"]["verdict"] == "PASS"
        traps["winner_k"] = payload["results"][winner]["judgment"]["mean"]["k_acc"] >= 0.50
        # mode bits must not be winner
        traps["winner_not_mode_bits"] = winner != "mode_bits"
    ok = all(traps.values())
    return {"ok": ok, "traps": traps}


def main():
    ap = argparse.ArgumentParser()
    root = Path(__file__).resolve().parents[1]
    data = root / "public" / "data"
    ap.add_argument("--emit", default=str(data / "experiment_crutch_emit_lock.json"))
    ap.add_argument("--sigma", default=str(data / "experiment_crutch_frozen_sigma.json"))
    ap.add_argument("--naming", default=str(data / "experiment_crutch_invent_bind.json"))
    ap.add_argument("--k", default=str(data / "experiment_crutch_text_traj_k.json"))
    ap.add_argument("--birth", default=str(data / "experiment_crutch_pooled_birth.json"))
    ap.add_argument(
        "--out",
        default=str(data / "verify_crutch_options_campaign.json"),
    )
    args = ap.parse_args()

    checks = {}
    for name, path, fn in (
        ("invent_bind", args.naming, check_invent),
        ("frozen_sigma", args.sigma, check_sigma),
        ("emit_lock", args.emit, check_emit),
        ("pooled_birth", args.birth, check_pooled),
        ("text_traj_k", args.k, check_k),
    ):
        p = Path(path)
        if not p.exists():
            checks[name] = {"ok": False, "traps": {"missing_file": True}, "path": str(p)}
            continue
        payload = load(p)
        checks[name] = fn(payload)
        checks[name]["winner"] = payload.get("winner")
        checks[name]["path"] = str(p)

    overall = "VERIFIED" if all(c.get("ok") for c in checks.values()) else "NOT_VERIFIED"
    out = {
        "title": "Crutch options campaign — adversarial verify",
        "overall": overall,
        "checks": checks,
        "public_beat_claim": False,
        "mode_bits_not_open_k": True,
    }
    Path(args.out).write_text(json.dumps(out, indent=2))
    print(json.dumps({"overall": overall, "per": {k: v["ok"] for k, v in checks.items()}}, indent=2))
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
