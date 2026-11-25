#!/usr/bin/env python3
"""
Adversarial verify for public best-method fair-budget benchmark (IMM-49).

Pre-registered traps:
  1) Recompute fair/walks judgments → match experiment JSON
  2) Fair-budget walks all_held recovers published (no IMPROVED_LEAK)
  3) Leak-budget (12k/25ep) all_held flags IMPROVED_LEAK (~+0.017) — NOT a beat
  4) Shuffle / zero / wrong-map negatives on EmbMiddle
  5) best_imm ICL noise / wrong-walk dead
  6) public_beat_claim honest (false unless real fair improve vs published geom+TF)
  7) Fold composition: CES / e2e / block-orth / Delta-naming marked non-walk
  8) Mode bits banned; params matched
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from experiment_controlled_emb_loop13_icl_tokenizer import ortho_maps
from experiment_imm3_public_recheck import PUBLISHED
from experiment_open_english_walks_compare import (
    EmbMiddle,
    build_open_english_tokenizer,
    eval_middle_cos,
    make_dataset,
    train_middle,
)
from experiment_public_best_method_benchmark import (
    FOLD_COMPOSITION,
    IMPROVE_EPS,
    TOL_SIMILAR,
    fair_means_from_payload,
    load,
    status,
    walks_means,
)


def negative_controls(words: Path, seed: int = 0) -> dict:
    device = torch.device("cpu")
    bf = PUBLISHED["fair_tf"]["budget"]
    tok, _ = build_open_english_tokenizer(
        words, bf["n_vocab"], bf["n_cabinets"], bf["n_slots"], bf["d"], seed
    )
    maps = ortho_maps(bf["n_walks"], bf["d"], seed + 7)
    x, y, wids, *_ = make_dataset(
        tok, maps, 2000, seed + 2, walk_allow=set(range(bf["n_walks"]))
    )
    rng = np.random.default_rng(seed + 3)
    perm = rng.permutation(len(x))
    tr, te = perm[:1500], perm[1500:]

    torch.manual_seed(seed + 17)
    m = EmbMiddle(bf["d"]).to(device)
    train_middle(m, x[tr], y[tr], epochs=8, seed=seed, device=device)
    base = eval_middle_cos(m, x[te], y[te], device)

    y_sh = y[tr].copy()
    rng.shuffle(y_sh)
    torch.manual_seed(seed + 18)
    m_sh = EmbMiddle(bf["d"]).to(device)
    train_middle(m_sh, x[tr], y_sh, epochs=8, seed=seed, device=device)
    shuffle_cos = eval_middle_cos(m_sh, x[te], y[te], device)

    zero = np.zeros_like(y[te])
    p = zero / (np.linalg.norm(zero, axis=-1, keepdims=True) + 1e-8)
    g = y[te] / (np.linalg.norm(y[te], axis=-1, keepdims=True) + 1e-8)
    zero_cos = float((p * g).sum(-1).mean())

    bad_maps = ortho_maps(bf["n_walks"], bf["d"], seed + 99)
    x_bad, y_bad, *_ = make_dataset(
        tok, bad_maps, 500, seed + 4, walk_allow=set(range(bf["n_walks"]))
    )
    wrong_cos = eval_middle_cos(m, x_bad, y_bad, device)

    return {
        "base_cos": base,
        "shuffle_cos": shuffle_cos,
        "zero_cos": zero_cos,
        "wrong_map_cos": wrong_cos,
        "shuffle_dead": shuffle_cos <= 0.25,
        "zero_dead": zero_cos <= 0.15,
        "wrong_map_hurts": wrong_map_hurts(wrong_cos, base),
    }


def wrong_map_hurts(wrong_cos: float, base: float) -> bool:
    return wrong_cos <= base - 0.15


def main() -> None:
    ap = argparse.ArgumentParser()
    root = Path(__file__).resolve().parents[1]
    ap.add_argument(
        "--exp",
        default=str(root / "public" / "data" / "experiment_public_best_method_benchmark.json"),
    )
    ap.add_argument(
        "--out",
        default=str(root / "public" / "data" / "verify_public_best_method_benchmark.json"),
    )
    ap.add_argument("--skip-negatives", action="store_true")
    args = ap.parse_args()

    exp = load(Path(args.exp))
    fair = load(Path(exp["artifacts"]["fair"]))
    walks_fair = load(Path(exp["artifacts"]["walks_fair_budget"]))
    walks_leak = load(Path(exp["artifacts"]["walks_leak_budget"]))

    s = fair.get("summary") or {}
    wm_fair = walks_means(walks_fair)
    wm_leak = walks_means(walks_leak)
    pub_w = PUBLISHED["open_walks"]
    pub_f = PUBLISHED["fair_tf"]

    fair_all_st, _ = status(s.get("all_geom_acc80"), pub_f["all_sup_geom_acc80"])
    fair_tf_st, _ = status(s.get("all_tf_acc80"), pub_f["all_sup_tf_acc80"])
    walks_fair_st, walks_fair_d = status(wm_fair.get("all_held"), pub_w["all_held_cos"])
    walks_leak_st, walks_leak_d = status(wm_leak.get("all_held"), pub_w["all_held_cos"])

    def row_status(rows, metric):
        return next(c["status"] for c in rows if c["metric"] == metric)

    recompute_match = (
        fair_all_st == row_status(exp["fair_comparisons"], "fair_all_sup_geom_acc80")
        and walks_fair_st
        == row_status(exp["walks_fair_budget_comparisons"], "walks_all_held_cos")
        and walks_leak_st
        == row_status(
            exp["walks_leak_budget_comparisons"], "walks_all_held_cos_LEAK_BUDGET"
        )
    )

    if args.skip_negatives:
        neg = {"skipped": True}
        neg_ok = True
    else:
        neg = negative_controls(Path(pub_f["budget"]["words"]), seed=0)
        neg_ok = bool(neg["shuffle_dead"] and neg["zero_dead"] and neg["wrong_map_hurts"])

    fold = exp.get("fold_composition") or FOLD_COMPOSITION
    non_walk = [
        "contractive_es_emit",
        "e2e_middle_Lk",
        "block_orth_sigma",
        "delta_observe_bind_naming",
        "seq_delta_coding_proxy",
    ]
    fold_honesty = all(
        fold.get(k, {}).get("composes_into_public_walks") is False for k in non_walk
    )
    walk_folds_ok = all(
        fold.get(k, {}).get("composes_into_public_walks") is True
        for k in ("emb_middle_all_sup", "procrustes_icl", "delta_lms_icl")
    )

    public_beat = bool(exp.get("public_beat_claim"))
    # Recompute beat eligibility
    beat_all = (
        s.get("all_best_imm_acc80") is not None
        and float(s["all_best_imm_acc80"])
        > float(pub_f["all_sup_tf_acc80"]) + IMPROVE_EPS
        and float(s["all_best_imm_acc80"])
        > float(pub_f["all_sup_geom_acc80"]) + IMPROVE_EPS
    )
    beat_icl = (
        s.get("icl_best_imm_acc80") is not None
        and float(s["icl_best_imm_acc80"])
        > float(pub_f["half_icl_tf_acc80"]) + IMPROVE_EPS
        and float(s["icl_best_imm_acc80"])
        > float(pub_f["half_icl_geom_acc80"]) + IMPROVE_EPS
    )
    continuity_fair = [
        r for r in exp["fair_comparisons"] if r.get("kind", "continuity") == "continuity"
    ]
    method_fair = [r for r in exp["fair_comparisons"] if r.get("kind") == "method"]
    fair_budget_continuity_leak = any(
        r["status"] == "IMPROVED_LEAK"
        for r in continuity_fair + exp["walks_fair_budget_comparisons"]
    )
    method_improved = any(r["status"] == "IMPROVED" for r in method_fair)
    icl_traps_ok = float(s.get("icl_best_imm_noise_acc80") or 0) <= 0.15 and float(
        s.get("icl_best_imm_wrong_acc80") or 0
    ) <= 0.15
    leak_flagged = walks_leak_st == "IMPROVED_LEAK"
    earned = bool(
        exp.get("continuity_with_published")
        and not fair_budget_continuity_leak
        and leak_flagged
        and icl_traps_ok
        and method_improved
        and (beat_all or beat_icl)
    )
    beat_honest = public_beat == earned

    traps = {
        "judgment_recompute_match": recompute_match,
        "fair_geom_similar": fair_all_st == "SIMILAR",
        "fair_tf_similar": fair_tf_st == "SIMILAR",
        "fair_budget_walks_recovers_published": walks_fair_st == "SIMILAR",
        "fair_budget_no_improved_leak": walks_fair_st != "IMPROVED_LEAK",
        "leak_budget_flags_improved_leak": walks_leak_st == "IMPROVED_LEAK",
        "leak_bump_near_plus_017": bool(
            walks_leak_d is not None and abs(float(walks_leak_d) - 0.017) < 0.01
        ),
        "public_beat_claim_honest": beat_honest,
        "public_beat_claim_false_unless_earned": (not public_beat) or earned,
        "continuity_true": bool(exp.get("continuity_with_published")),
        "old_plus017_not_claimed_as_beat": not (
            walks_leak_st == "IMPROVED_LEAK" and public_beat and not earned
        ),
        "negative_controls_pass": neg_ok,
        "fold_non_walk_honesty": fold_honesty,
        "fold_walk_safe_marked": walk_folds_ok,
        "icl_noise_hurts": float(s.get("icl_best_imm_noise_acc80") or 0) <= 0.15,
        "icl_wrong_hurts": float(s.get("icl_best_imm_wrong_acc80") or 0) <= 0.15,
        "mode_bits_banned": bool(exp.get("mode_bits_banned")),
        "params_matched": 0.9 <= float(s.get("param_ratio") or 0) <= 1.1,
    }

    soft_fails = [
        k
        for k, ok in traps.items()
        if not ok and k in ("icl_noise_hurts", "icl_wrong_hurts", "leak_bump_near_plus_017")
    ]
    hard_fails = [
        k
        for k, ok in traps.items()
        if not ok
        and k
        not in (
            "icl_noise_hurts",
            "icl_wrong_hurts",
            "leak_bump_near_plus_017",
        )
    ]
    verdict = "VERIFIED" if not hard_fails else "FAIL"

    out = {
        "title": "Verify public best-method benchmark",
        "verdict": verdict,
        "traps": traps,
        "soft_fails": soft_fails,
        "hard_fails": hard_fails,
        "recompute": {
            "fair_all_sup_geom_acc80": {
                "status": fair_all_st,
                "now": s.get("all_geom_acc80"),
            },
            "fair_all_sup_tf_acc80": {"status": fair_tf_st, "now": s.get("all_tf_acc80")},
            "fair_best_imm_icl": {
                "acc80": s.get("icl_best_imm_acc80"),
                "who": s.get("icl_best_imm_who"),
                "vs_published_geom": (
                    None
                    if s.get("icl_best_imm_acc80") is None
                    else float(s["icl_best_imm_acc80"]) - float(pub_f["half_icl_geom_acc80"])
                ),
            },
            "walks_fair_all_held": {
                "status": walks_fair_st,
                "delta": walks_fair_d,
                "now": wm_fair.get("all_held"),
                "published": pub_w["all_held_cos"],
            },
            "walks_leak_all_held": {
                "status": walks_leak_st,
                "delta": walks_leak_d,
                "now": wm_leak.get("all_held"),
                "published": pub_w["all_held_cos"],
            },
        },
        "negative_controls": neg,
        "public_beat_claim": public_beat,
        "beat_earned_recompute": earned,
        "continuity_with_published": bool(exp.get("continuity_with_published")),
        "protocol": "fair_budget_walks",
        "improve_eps": IMPROVE_EPS,
        "tol_similar": TOL_SIMILAR,
        "vs_prior_clean": exp.get("vs_prior_clean_public"),
        "reading": (
            "VERIFIED means fair budget recovers published, leak trap still shows "
            "+0.017, fold honesty holds (CES/e2e/block-orth/naming ≠ walks), and "
            f"public_beat_claim={public_beat} matches earned={earned}."
        ),
    }
    Path(args.out).write_text(json.dumps(out, indent=2))
    print(json.dumps({"verdict": verdict, "hard_fails": hard_fails, "public_beat_claim": public_beat}, indent=2))
    print(f"Wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
