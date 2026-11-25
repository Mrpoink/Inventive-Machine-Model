#!/usr/bin/env python3
"""
Adversarial verify for clean public benchmark (fair_budget_walks).

Pre-registered traps:
  1) Recompute fair/walks comparisons → match experiment JSON
  2) Fair-budget walks all_held recovers published (no IMPROVED_LEAK)
  3) Leak-budget (12k/25ep) all_held flags IMPROVED_LEAK (~+0.017) and is NOT a beat
  4) Shuffle y → dead cos
  5) Zero pred / wrong ortho map → dead cos
  6) public_beat_claim must be false unless continuity clean AND real fair-budget improve
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from experiment_clean_public_benchmark import (
    IMPROVE_EPS,
    TOL_SIMILAR,
    fair_means,
    load,
    status,
    walks_means,
)
from experiment_controlled_emb_loop13_icl_tokenizer import ortho_maps
from experiment_imm3_public_recheck import PUBLISHED
from experiment_open_english_walks_compare import (
    EmbMiddle,
    build_open_english_tokenizer,
    eval_middle_cos,
    make_dataset,
    train_middle,
)


def negative_controls(words: Path, seed: int = 0) -> dict:
    """Shuffle / zero / wrong-map traps on a tiny fair-budget slice."""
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

    # zero predictions
    zero = np.zeros_like(y[te])
    p = zero / (np.linalg.norm(zero, axis=-1, keepdims=True) + 1e-8)
    g = y[te] / (np.linalg.norm(y[te], axis=-1, keepdims=True) + 1e-8)
    zero_cos = float((p * g).sum(-1).mean())

    # wrong map: train on maps, eval against y from rotated maps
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
        "wrong_map_hurts": wrong_cos <= base - 0.15,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    root = Path(__file__).resolve().parents[1]
    ap.add_argument(
        "--exp",
        default=str(root / "public" / "data" / "experiment_clean_public_benchmark.json"),
    )
    ap.add_argument(
        "--out",
        default=str(root / "public" / "data" / "verify_clean_public_benchmark.json"),
    )
    ap.add_argument("--skip-negatives", action="store_true")
    args = ap.parse_args()

    exp = load(Path(args.exp))
    data = root / "public" / "data"
    fair = load(Path(exp["artifacts"]["fair_tf"]))
    walks_fair = load(Path(exp["artifacts"]["walks_fair_budget"]))
    walks_leak = load(Path(exp["artifacts"]["walks_leak_budget"]))

    fm = fair_means(fair)
    wm_fair = walks_means(walks_fair)
    wm_leak = walks_means(walks_leak)
    pub_w = PUBLISHED["open_walks"]
    pub_f = PUBLISHED["fair_tf"]

    # Recompute key statuses
    fair_all_st, fair_all_d = status(fm.get("all_geom_acc80"), pub_f["all_sup_geom_acc80"])
    fair_tf_st, _ = status(fm.get("all_tf_acc80"), pub_f["all_sup_tf_acc80"])
    walks_fair_st, walks_fair_d = status(wm_fair.get("all_held"), pub_w["all_held_cos"])
    walks_leak_st, walks_leak_d = status(wm_leak.get("all_held"), pub_w["all_held_cos"])

    recompute_match = (
        fair_all_st == next(c["status"] for c in exp["fair_comparisons"] if c["metric"] == "fair_all_sup_geom_acc80")
        and walks_fair_st
        == next(
            c["status"]
            for c in exp["walks_fair_budget_comparisons"]
            if c["metric"] == "walks_all_held_cos"
        )
        and walks_leak_st
        == next(
            c["status"]
            for c in exp["walks_leak_budget_comparisons"]
            if c["metric"] == "walks_all_held_cos_LEAK_BUDGET"
        )
    )

    if args.skip_negatives:
        neg = {"skipped": True}
        neg_ok = True
    else:
        neg = negative_controls(Path(pub_f["budget"]["words"]), seed=0)
        neg_ok = bool(neg["shuffle_dead"] and neg["zero_dead"] and neg["wrong_map_hurts"])

    ts = exp.get("time_space") or {}
    ts_all = ts.get("all_sup") or {}
    fair_verd = fair.get("verdict") or {}
    if not ts_all:
        ts = fair_verd.get("time_space") or {}
        ts_all = ts.get("all_sup") or {}
    time_space_ok = bool(
        ts_all.get("geom_total_sec")
        and ts_all.get("tf_total_sec")
        and ts_all.get("geom_params")
        and ts_all.get("tf_params")
        and float(ts_all["geom_total_sec"]) > 0
        and float(ts_all["tf_total_sec"]) > 0
    )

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
        "public_beat_claim_false": exp.get("public_beat_claim") is False,
        "continuity_true": exp.get("continuity_with_published") is True,
        "old_plus017_not_claimed_as_beat": not (
            walks_leak_st == "IMPROVED_LEAK" and exp.get("public_beat_claim") is True
        ),
        "negative_controls_pass": neg_ok,
        "time_space_recorded": time_space_ok,
    }

    soft = []
    hard = []
    for k, ok in traps.items():
        if ok:
            continue
        if k in ("leak_bump_near_plus_017",):
            soft.append(k)
        else:
            hard.append(k)

    verdict = "VERIFIED" if all(traps.values()) else ("PARTIAL" if not hard else "FAIL")

    out = {
        "title": "Verify clean public benchmark",
        "verdict": verdict,
        "traps": traps,
        "soft_fails": soft,
        "hard_fails": hard,
        "recompute": {
            "fair_all_sup_geom_acc80": {"status": fair_all_st, "delta": fair_all_d, "now": fm.get("all_geom_acc80")},
            "fair_all_sup_tf_acc80": {"status": fair_tf_st, "now": fm.get("all_tf_acc80")},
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
        "time_space": {
            "recorded": time_space_ok,
            "all_sup": ts_all,
            "device": ts.get("device"),
            "encode_complexity_note": ts.get("encode_complexity_note"),
        },
        "public_beat_claim": exp.get("public_beat_claim"),
        "continuity_with_published": exp.get("continuity_with_published"),
        "protocol": "fair_budget_walks",
        "improve_eps": IMPROVE_EPS,
        "tol_similar": TOL_SIMILAR,
        "reading": (
            "VERIFIED means fair budget recovers published, leak budget still shows "
            "the old +0.017 trap, beat claim stays false, and time/space for geom vs TF "
            "was recorded under the same fair run."
        ),
    }
    Path(args.out).write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))
    print(f"Wrote {args.out}")
    raise SystemExit(0 if verdict == "VERIFIED" else 1)


if __name__ == "__main__":
    main()
