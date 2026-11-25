#!/usr/bin/env python3
"""
Adversarial verify — spectral stability + CES-optional (IMM-51 follow-on).

Fresh seed 7 recompute; spectral lemma; unseen drift vs unstable; CES scope.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from types import SimpleNamespace

import torch

from experiment_spectral_stability_ces_optional import (
    aggregate,
    judge_ces_optional,
    judge_spectral,
    judge_unseen_drift,
    run_seed,
)


def main() -> None:
    ap = argparse.ArgumentParser()
    root = Path(__file__).resolve().parents[1]
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--n-cabinets", type=int, default=32)
    ap.add_argument("--n-slots", type=int, default=16)
    ap.add_argument("--d", type=int, default=64)
    ap.add_argument("--T", type=int, default=4)
    ap.add_argument("--n-demos", type=int, default=128)
    ap.add_argument("--n-queries", type=int, default=48)
    ap.add_argument("--n-spectral-trials", type=int, default=48)
    ap.add_argument("--n-ces-train", type=int, default=2048)
    ap.add_argument("--n-ces-eval", type=int, default=256)
    ap.add_argument("--ces-epochs", type=int, default=12)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument(
        "--experiment",
        default=str(
            root / "public" / "data" / "experiment_spectral_stability_ces_optional.json"
        ),
    )
    ap.add_argument(
        "--out",
        default=str(
            root / "public" / "data" / "verify_spectral_stability_ces_optional.json"
        ),
    )
    args = ap.parse_args()
    t0 = time.time()
    hard_fails: list[str] = []

    exp_path = Path(args.experiment)
    if not exp_path.exists():
        hard_fails.append("missing_experiment_json")
        exp = {}
    else:
        exp = json.loads(exp_path.read_text())
    agg = (exp.get("aggregate") or {}) if exp else {}

    ns = SimpleNamespace(**{k: getattr(args, k) for k in (
        "n_cabinets", "n_slots", "d", "T", "n_demos", "n_queries",
        "n_spectral_trials", "n_ces_train", "n_ces_eval", "ces_epochs", "hidden",
    )})
    device = torch.device("cpu")
    fresh = run_seed(ns, int(args.seed), device)
    fresh_agg = aggregate([fresh])

    if not fresh["spectral"]["lemma_pass"]:
        hard_fails.append("spectral_lemma_failed_fresh")
    if fresh_agg["spectral"]["judge"]["verdict"] != "PASS":
        hard_fails.append("spectral_judge_fail")
    if fresh_agg["unseen_rollout"]["judge"]["verdict"] != "PASS":
        hard_fails.append(
            f"unseen_drift_fail cos={fresh_agg['unseen_rollout']['judge']['stable_t4_path_cos']:.3f}"
        )
    if fresh_agg["ces_optional"]["judge"]["verdict"] != "PASS":
        hard_fails.append("ces_optional_scope_fail")
    if float(fresh["cold_fused_no_demos_addr"]) > 0.25:
        hard_fails.append("cold_fused_not_honest")

    stored = agg.get("overall")
    if stored and stored != fresh_agg["overall"]:
        hard_fails.append(
            f"overall_flip_exp={stored}_fresh={fresh_agg['overall']}"
        )
    if agg.get("public_beat_claim") is True:
        hard_fails.append("public_beat_claim_must_be_false")
    if agg.get("is_general_model") is True:
        hard_fails.append("is_general_model_must_be_false")

    # Re-judge stored means if present
    if agg.get("spectral"):
        sj = judge_spectral(agg["spectral"]["mean"])
        if sj["verdict"] != agg["spectral"]["judge"]["verdict"]:
            hard_fails.append("stored_spectral_verdict_mismatch")
    if agg.get("unseen_rollout"):
        uj = judge_unseen_drift(
            agg["unseen_rollout"]["stable"],
            agg["unseen_rollout"]["unstable_beta3"],
            agg["unseen_rollout"]["unstable_nonunit"],
        )
        if uj["verdict"] != agg["unseen_rollout"]["judge"]["verdict"]:
            hard_fails.append("stored_unseen_verdict_mismatch")
    if agg.get("ces_optional"):
        cj = judge_ces_optional(
            agg["ces_optional"]["known_t1_addr"],
            agg["ces_optional"]["unseen_no_law_id_addr"],
        )
        if cj["verdict"] != agg["ces_optional"]["judge"]["verdict"]:
            hard_fails.append("stored_ces_verdict_mismatch")

    verified = len(hard_fails) == 0
    payload = {
        "title": "Verify spectral stability + CES-optional",
        "verify": "VERIFIED" if verified else "FAILED",
        "hard_fails": hard_fails,
        "elapsed_sec": time.time() - t0,
        "fresh_seed": int(args.seed),
        "fresh_overall": fresh_agg["overall"],
        "fresh": {
            "spectral": fresh_agg["spectral"]["judge"],
            "unseen": fresh_agg["unseen_rollout"]["judge"],
            "ces_optional": fresh_agg["ces_optional"]["judge"],
            "cold_addr": float(fresh["cold_fused_no_demos_addr"]),
        },
        "experiment_overall": stored,
        "public_beat_claim": False,
        "is_general_model": False,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2))
    print(json.dumps({
        "wrote": str(out),
        "verify": payload["verify"],
        "hard_fails": hard_fails,
        "fresh_overall": fresh_agg["overall"],
    }, indent=2))


if __name__ == "__main__":
    main()
