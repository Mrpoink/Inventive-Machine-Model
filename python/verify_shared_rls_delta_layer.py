#!/usr/bin/env python3
"""
Adversarial verify — shared RLS-Delta fused layer (IMM-51).

Fresh seed 7: half_icl / coding / honesty; algebraic fused≈RLS; traps.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from experiment_controlled_emb_loop13_icl_tokenizer import ortho_maps
from experiment_imm3_public_recheck import PUBLISHED
from experiment_open_english_walks_compare import (
    build_open_english_tokenizer,
    make_dataset,
)
from experiment_shared_rls_delta_layer import (
    RIDGE_ANCHOR_ACC,
    algebraic_fused_vs_rls_cos,
    judge_coding,
    judge_half_icl,
    judge_honesty,
    naming_honesty_snapshot,
    run_coding_seed,
    run_half_icl_seed,
)


def main() -> None:
    ap = argparse.ArgumentParser()
    root = Path(__file__).resolve().parents[1]
    bf = PUBLISHED["fair_tf"]["budget"]
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--n-vocab", type=int, default=bf["n_vocab"])
    ap.add_argument("--n-cabinets", type=int, default=bf["n_cabinets"])
    ap.add_argument("--n-slots", type=int, default=bf["n_slots"])
    ap.add_argument("--d", type=int, default=bf["d"])
    ap.add_argument("--n-walks", type=int, default=bf["n_walks"])
    ap.add_argument("--n-train", type=int, default=bf["n_train"])
    ap.add_argument("--n-test", type=int, default=bf["n_test"])
    ap.add_argument("--k-icl", type=int, default=32)
    ap.add_argument("--n-icl-eps", type=int, default=64)
    ap.add_argument("--n-seq", type=int, default=24)
    ap.add_argument("--n-known", type=int, default=20)
    ap.add_argument("--n-held", type=int, default=16)
    ap.add_argument("--words", type=str, default=bf["words"])
    ap.add_argument("--naming-words", type=str, default="/tmp/words_alpha.txt")
    ap.add_argument(
        "--experiment",
        default=str(root / "public" / "data" / "experiment_shared_rls_delta_layer.json"),
    )
    ap.add_argument(
        "--out",
        default=str(root / "public" / "data" / "verify_shared_rls_delta_layer.json"),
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

    seed = int(args.seed)
    ns = SimpleNamespace(**{k: getattr(args, k) for k in (
        "n_vocab", "n_cabinets", "n_slots", "d", "n_walks", "n_train", "n_test",
        "k_icl", "n_icl_eps", "n_seq", "n_known", "n_held", "words", "naming_words",
    )})

    tok, _ = build_open_english_tokenizer(
        Path(args.words), args.n_vocab, args.n_cabinets, args.n_slots, args.d, seed
    )
    maps = ortho_maps(args.n_walks, args.d, seed + 7)
    all_w = set(range(args.n_walks))
    held_w = all_w - set(range(0, args.n_walks, 2))
    x, y, wid, *_ = make_dataset(
        tok, maps, args.n_train + args.n_test, seed + 2, walk_allow=all_w
    )

    half = run_half_icl_seed(ns, seed, tok, x, y, wid, held_w)
    coding = run_coding_seed(seed, n_seq=args.n_seq)
    honesty = naming_honesty_snapshot(
        seed,
        SimpleNamespace(
            words=args.naming_words, n_known=args.n_known, n_held=args.n_held
        ),
    )
    half_judge = judge_half_icl(
        {k: half[k] for k in (
            "ridge", "delta_lms_4pass", "sm_rls_1pass", "fused_sm_delta"
        )}
    )
    coding_judge = judge_coding(
        coding["fused_sm_delta_dyn_beta01"], coding["seq_delta_dyn_beta01"]
    )
    honesty_judge = judge_honesty(honesty)
    alg = algebraic_fused_vs_rls_cos(seed=seed)

    if alg < 0.98:
        hard_fails.append(f"fused_not_rls_equivalent_cos={alg:.4f}")
    if float(half["fused_noise"]["acc_cos80"]) > 0.15:
        hard_fails.append("fused_noise_trap_alive")
    if float(half["fused_wrong_walk"]["acc_cos80"]) > 0.15:
        hard_fails.append("fused_wrong_walk_trap_alive")
    if float(honesty["held_without_observe_bind"]) > 0.15:
        hard_fails.append("cold_k_honesty_trap")
    if float(honesty["coords_only_orthography"]) > 0.15:
        hard_fails.append("coords_only_honesty_trap")
    if abs(float(half["ridge"]["acc_cos80"]) - RIDGE_ANCHOR_ACC) > 0.12:
        hard_fails.append(
            f"ridge_far_from_imm49 fresh={half['ridge']['acc_cos80']} anchor={RIDGE_ANCHOR_ACC}"
        )

    stored_overall = agg.get("overall")
    fresh_overall = (
        "PASS"
        if (
            half_judge["verdict"] == "PASS"
            and coding_judge["verdict"] == "PASS"
            and honesty_judge["verdict"] == "PASS"
        )
        else "FAIL"
    )
    if stored_overall and stored_overall != fresh_overall:
        hard_fails.append(
            f"overall_verdict_flip_exp={stored_overall}_fresh={fresh_overall}"
        )

    if agg.get("public_beat_claim") is True:
        hard_fails.append("public_beat_claim_must_be_false")
    if agg.get("is_general_model") is True:
        hard_fails.append("is_general_model_must_be_false")

    verified = len(hard_fails) == 0
    payload = {
        "title": "Verify shared RLS-Delta fused layer (IMM-51)",
        "verify": "VERIFIED" if verified else "FAILED",
        "hard_fails": hard_fails,
        "elapsed_sec": time.time() - t0,
        "fresh_seed": seed,
        "half_icl_fresh": {
            "judge": half_judge,
            "ridge_acc80": float(half["ridge"]["acc_cos80"]),
            "sm_rls_acc80": float(half["sm_rls_1pass"]["acc_cos80"]),
            "fused_acc80": float(half["fused_sm_delta"]["acc_cos80"]),
            "delta_lms_acc80": float(half["delta_lms_4pass"]["acc_cos80"]),
            "noise_acc80": float(half["fused_noise"]["acc_cos80"]),
            "wrong_walk_acc80": float(half["fused_wrong_walk"]["acc_cos80"]),
            "algebraic_fused_rls_cos": alg,
        },
        "coding_fresh": {
            "judge": coding_judge,
            "fused_nest": float(coding["fused_sm_delta_dyn_beta01"]["nest_depth"]),
            "fused_state": float(coding["fused_sm_delta_dyn_beta01"]["state_tracking"]),
            "sep_nest": float(coding["seq_delta_dyn_beta01"]["nest_depth"]),
            "sep_state": float(coding["seq_delta_dyn_beta01"]["state_tracking"]),
        },
        "honesty_fresh": {
            "judge": honesty_judge,
            "held_with": float(honesty["held_with_observe_bind"]),
            "held_without_cold_k": float(honesty["held_without_observe_bind"]),
            "coords_only": float(honesty["coords_only_orthography"]),
        },
        "experiment_overall": stored_overall,
        "fresh_overall": fresh_overall,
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
        "fresh_overall": fresh_overall,
    }, indent=2))


if __name__ == "__main__":
    main()
