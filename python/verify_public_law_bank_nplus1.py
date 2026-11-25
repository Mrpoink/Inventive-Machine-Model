#!/usr/bin/env python3
"""Adversarial verify public law-bank+n+1 suite: recompute comparisons + birth gates."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

from experiment_english_law_bank_nplus1_birth import GATES as BIRTH_GATES
from experiment_english_law_bank_nplus1_birth import check_gate, judge as judge_birth
from experiment_english_law_bank_nplus1_birth import pick_device, run_seed
from experiment_imm3_public_recheck import PUBLISHED
from experiment_public_law_bank_nplus1 import IMPROVE_EPS, TOL_SIMILAR, cmp, fair_means, walks_means


def main():
    ap = argparse.ArgumentParser()
    root = Path(__file__).resolve().parents[1]
    ap.add_argument(
        "--exp",
        default=str(root / "public" / "data" / "experiment_public_law_bank_nplus1.json"),
    )
    ap.add_argument(
        "--out",
        default=str(root / "public" / "data" / "verify_public_law_bank_nplus1.json"),
    )
    ap.add_argument("--fresh-seed", type=int, default=2)
    args = ap.parse_args()
    payload = json.loads(Path(args.exp).read_text())

    fair = json.loads(Path(payload["artifacts"]["fair"]).read_text())
    walks = json.loads(Path(payload["artifacts"]["walks"]).read_text())
    fair_now, walks_now = fair_means(fair), walks_means(walks)
    comparisons, surprises = [], []
    pub_f, pub_w = PUBLISHED["fair_tf"], PUBLISHED["open_walks"]
    cmp("fair_all_sup_geom_acc80", fair_now.get("all_sup_geom_acc80"), pub_f["all_sup_geom_acc80"], comparisons, surprises)
    cmp("fair_all_sup_tf_acc80", fair_now.get("all_sup_tf_acc80"), pub_f["all_sup_tf_acc80"], comparisons, surprises)
    cmp("fair_half_sup_geom_acc80", fair_now.get("half_sup_geom_acc80"), pub_f["half_sup_geom_acc80"], comparisons, surprises)
    cmp("fair_half_icl_geom_acc80", fair_now.get("half_icl_geom_acc80"), pub_f["half_icl_geom_acc80"], comparisons, surprises)
    cmp("fair_half_icl_tf_acc80", fair_now.get("half_icl_tf_acc80"), pub_f["half_icl_tf_acc80"], comparisons, surprises)
    cmp("walks_all_held_cos", walks_now.get("all_held_cos"), pub_w["all_held_cos"], comparisons, surprises)
    cmp("walks_half_held_cos", walks_now.get("half_held_cos"), pub_w["half_held_cos"], comparisons, surprises)
    cmp("walks_half_icl_held_cos", walks_now.get("half_icl_held_cos"), pub_w["half_icl_held_cos"], comparisons, surprises)

    birth = json.loads(Path(payload["artifacts"]["birth"]).read_text())
    birth_re = judge_birth([r["metrics"] for r in birth["runs"]])

    device = pick_device()
    ns = SimpleNamespace(
        words=birth["budget"]["words"],
        n_vocab=birth["budget"]["n_vocab"],
        n_cabinets=birth["budget"]["n_cabinets"],
        n_slots=birth["budget"]["n_slots"],
        d=birth["budget"]["d"],
        n_train_dist=2000,
        n_eval=512,
        n_far=64,
        n_per_law=400,
        epochs=birth["budget"]["epochs"],
    )
    fresh = run_seed(args.fresh_seed, ns, device)
    fresh_ok = all(
        check_gate(op, fresh["metrics"][arm][key], thr) for _, (arm, key, op, thr) in BIRTH_GATES.items()
    )
    if fresh["metrics"]["birth"]["spawned_plus1_addr"] - fresh["metrics"]["free"]["spawned_plus1_addr"] < 0.40:
        fresh_ok = False

    continuity = bool(payload.get("continuity_with_published"))
    beat = bool(payload.get("public_beat_claim"))
    traps = {
        "no_beat_without_continuity_and_clean": (not beat) or (continuity and not surprises),
        "fresh_birth_ok": fresh_ok,
        "fresh_cab_used": fresh["metrics"]["birth"]["spawned_cab_used"] >= 0.95,
        "fresh_free_not_win": fresh["metrics"]["free"]["spawned_plus1_addr"] <= 0.40,
        "gates_intact": birth_re["verdict"] == birth["judgment"]["verdict"],
    }

    if (
        continuity
        and not surprises
        and birth_re["verdict"] == "VERIFIED"
        and fresh_ok
        and all(traps.values())
        and not beat
    ):
        # suite may still be PARTIAL if surprises empty — require equal-or-worse
        if all(c["status"] in ("SIMILAR", "WORSE") for c in comparisons):
            verdict = "VERIFIED"
        else:
            verdict = "PARTIAL"
    elif birth_re["verdict"] == "NOT_VERIFIED" or any(c["status"] == "MISSING" for c in comparisons):
        verdict = "NOT_VERIFIED"
    else:
        verdict = "PARTIAL"

    out = {
        "title": "Verify public law-bank + n+1 suite",
        "verdict": verdict,
        "continuity_with_published": continuity,
        "public_beat_claim": beat,
        "file_verdict": payload.get("verdict"),
        "recomputed_comparisons": comparisons,
        "surprising_improvements": surprises,
        "birth_recomputed": birth_re["verdict"],
        "fresh_seed": args.fresh_seed,
        "fresh_birth_ok": fresh_ok,
        "fresh_metrics": {
            "birth": fresh["metrics"]["birth"],
            "free": fresh["metrics"]["free"],
        },
        "traps": traps,
        "improve_eps": IMPROVE_EPS,
        "tol_similar": TOL_SIMILAR,
    }
    Path(args.out).write_text(json.dumps(out, indent=2))
    print(
        json.dumps(
            {
                "verdict": verdict,
                "continuity": continuity,
                "surprises": surprises,
                "birth": birth_re["verdict"],
                "fresh_ok": fresh_ok,
            },
            indent=2,
        )
    )
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
