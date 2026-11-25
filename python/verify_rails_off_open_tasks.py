#!/usr/bin/env python3
"""
Adversarial verify for rails-off vs ComposeTF open tasks (IMM-36).

Hard traps (all must pass for VERIFIED):
  - params matched (|ratio-1|≤0.05) on fair compose
  - public_beat_claim is false
  - mode_oracle marked is_open_k=false
  - mode_noise hurts vs mode_oracle
  - coding rails_applicable=false (no fake law rail on brackets)
  - coding rails_on_acc == rails_off_acc (identical free GeomPoolClf)
  - cot wrong_law_plus1x2 dies (<0.25)
  - ICL Procrustes ≫ TF half_icl under matched light setup (crutch recorded)
  - all four tasks present with rails_off + tf scores

Soft:
  - fair compose rails_off ≈ published geom all_sup within TOL
  - continuity with fair TF all_sup published
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


TOL = 0.05
PUB = {
    "all_sup_geom_acc80": 0.9412173117078524,
    "all_sup_tf_acc80": 0.9182649266188804,
}


def load(p: Path) -> dict:
    return json.loads(p.read_text())


def similar(a, b, tol=TOL) -> bool:
    if a is None or b is None:
        return False
    return abs(float(a) - float(b)) <= tol


def main():
    ap = argparse.ArgumentParser()
    root = Path(__file__).resolve().parents[1]
    data = root / "public" / "data"
    ap.add_argument(
        "--exp",
        default=str(data / "experiment_rails_off_open_tasks.json"),
    )
    ap.add_argument(
        "--out",
        default=str(data / "verify_rails_off_open_tasks.json"),
    )
    args = ap.parse_args()

    doc = load(Path(args.exp))
    summary = doc.get("summary") or {}
    fair = summary.get("fair_compose") or {}
    lc = summary.get("long_context") or {}
    coding = summary.get("coding") or {}
    cot = summary.get("cot") or {}
    beats = summary.get("beats") or {}

    traps: dict = {}
    soft: dict = {}

    traps["experiment_present"] = bool(doc)
    traps["summary_present"] = "fair_compose" in summary and "coding" in summary
    traps["public_beat_claim_false"] = doc.get("public_beat_claim") is False

    # Param match
    ratio = fair.get("param_ratio")
    traps["params_matched"] = ratio is not None and abs(float(ratio) - 1.0) <= 0.05

    # Assignment
    if doc.get("fair_compose_runs"):
        rts = [float(r.get("assignment_rt") or 0) for r in doc["fair_compose_runs"]]
        traps["assignment_ok"] = all(r >= 0.95 for r in rts)
    else:
        traps["assignment_ok"] = False

    # Mode oracle not open-k
    mode_flags = []
    for r in doc.get("fair_compose_runs") or []:
        mode_flags.append(r.get("rails_on", {}).get("is_open_k_mode") is False)
    traps["mode_not_open_k"] = bool(mode_flags) and all(mode_flags)
    traps["mode_noise_hurts"] = bool(beats.get("mode_noise_hurts"))

    # Coding honesty
    traps["coding_rails_not_applicable"] = coding.get("rails_applicable") is False
    coding_runs = doc.get("coding_runs") or []
    same = True
    for r in coding_runs:
        for key in ("bracket_valid", "nest_depth"):
            arm = r.get(key) or {}
            if abs(float(arm.get("rails_off_acc", -1)) - float(arm.get("rails_on_acc", -2))) > 1e-9:
                same = False
    traps["coding_rails_on_equals_off"] = bool(coding_runs) and same

    # CoT wrong law dies
    traps["cot_wrong_law_dies"] = bool(beats.get("cot_wrong_law_dies")) or (
        cot.get("rails_on_wrong_law") is not None and float(cot["rails_on_wrong_law"]) < 0.25
    )

    # ICL crutch vs TF ICL
    traps["icl_crutch_beats_tf_icl"] = bool(beats.get("icl_crutch_beats_tf_icl")) or (
        fair.get("rails_on_half_icl") is not None
        and fair.get("tf_half_icl") is not None
        and float(fair["rails_on_half_icl"]) > float(fair["tf_half_icl"]) + 0.10
    )

    # All tasks have rails_off + tf
    traps["fair_compose_scores"] = (
        fair.get("rails_off_all_sup") is not None and fair.get("tf_all_sup") is not None
    )
    traps["long_context_scores"] = lc.get("rails_off") is not None and lc.get("tf") is not None
    traps["coding_scores"] = (
        coding.get("bracket_rails_off") is not None and coding.get("bracket_tf") is not None
    )
    traps["cot_scores"] = (
        cot.get("rails_off_direct") is not None and cot.get("tf_direct") is not None
    )

    # No fake beat: if coding TF wins, must be recorded
    if coding.get("bracket_tf") is not None and coding.get("bracket_rails_off") is not None:
        if float(coding["bracket_tf"]) > float(coding["bracket_rails_off"]) + 0.02:
            traps["coding_tf_win_recorded"] = bool(beats.get("coding_bracket_tf_wins"))
        else:
            traps["coding_tf_win_recorded"] = True  # TF did not win; N/A pass
    else:
        traps["coding_tf_win_recorded"] = False

    # Soft continuity
    soft["rails_off_vs_published_geom"] = {
        "now": fair.get("rails_off_all_sup"),
        "published": PUB["all_sup_geom_acc80"],
        "similar": similar(fair.get("rails_off_all_sup"), PUB["all_sup_geom_acc80"]),
    }
    soft["tf_vs_published"] = {
        "now": fair.get("tf_all_sup"),
        "published": PUB["all_sup_tf_acc80"],
        "similar": similar(fair.get("tf_all_sup"), PUB["all_sup_tf_acc80"], tol=0.08),
    }

    hard_fails = [k for k, v in traps.items() if not v]
    soft_fails = [
        k
        for k, v in soft.items()
        if isinstance(v, dict) and v.get("similar") is False
    ]

    if hard_fails:
        verdict = "FAIL"
    elif soft_fails:
        verdict = "PARTIAL"
    else:
        verdict = "VERIFIED"

    # Architecture compete claim (informational, not a hard trap)
    compete = summary.get("rails_off_competes_with_tf") or {}
    architecture_claim = {
        "rails_off_competes_with_tf": compete,
        "n_compete": summary.get("n_compete"),
        "note": (
            "Compete = rails_off within 0.02 of TF on meter. "
            "Not a public beat. Coding rails do not apply."
        ),
    }

    out = {
        "verdict": verdict,
        "adversarial": verdict if verdict == "VERIFIED" else verdict,
        "traps": traps,
        "soft": soft,
        "hard_fails": hard_fails,
        "soft_fails": soft_fails,
        "public_beat_claim": False,
        "architecture_claim": architecture_claim,
        "summary_echo": {
            "fair_compose": fair,
            "long_context": lc,
            "coding": coding,
            "cot": cot,
            "reading": summary.get("reading"),
        },
    }
    Path(args.out).write_text(json.dumps(out, indent=2))
    print(json.dumps({"verdict": verdict, "hard_fails": hard_fails, "soft_fails": soft_fails}, indent=2))


if __name__ == "__main__":
    main()
