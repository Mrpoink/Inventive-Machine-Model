#!/usr/bin/env python3
"""
Adversarial verify for RLS / CES walk-bridge (IMM-50).

Fresh seed 7 recompute of both levers; trap checks; claim honesty.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from experiment_controlled_emb_loop13_icl_tokenizer import ortho_maps
from experiment_fair_tf_benchmark import build_episodes, score
from experiment_imm3_public_recheck import PUBLISHED
from experiment_open_english_walks_compare import (
    build_open_english_tokenizer,
    make_dataset,
)
from experiment_rls_ces_walk_bridge import (
    DELTA_LMS_ANCHOR_ACC,
    RIDGE_ANCHOR_ACC,
    aggregate,
    delta_lms_predict,
    judge_lever1,
    judge_lever2,
    run_lever1_seed,
    run_lever2_seed,
    sherman_morrison_rls_one_pass,
    whitened_lms_one_pass,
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
    ap.add_argument("--epochs", type=int, default=bf["epochs"])
    ap.add_argument("--k-icl", type=int, default=32)
    ap.add_argument("--n-icl-eps", type=int, default=64)
    ap.add_argument("--n-icl-train-eps", type=int, default=64)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--words", type=str, default=bf["words"])
    ap.add_argument(
        "--experiment",
        default=str(root / "public" / "data" / "experiment_rls_ces_walk_bridge.json"),
    )
    ap.add_argument(
        "--out",
        default=str(root / "public" / "data" / "verify_rls_ces_walk_bridge.json"),
    )
    args = ap.parse_args()
    t0 = time.time()
    device = torch.device("cpu")
    ns = SimpleNamespace(**{k: getattr(args, k) for k in (
        "n_vocab", "n_cabinets", "n_slots", "d", "n_walks", "n_train", "n_test",
        "epochs", "k_icl", "n_icl_eps", "n_icl_train_eps", "hidden", "words",
    )})

    hard_fails: list[str] = []

    exp_path = Path(args.experiment)
    if not exp_path.exists():
        hard_fails.append("missing_experiment_json")
        exp = {}
    else:
        exp = json.loads(exp_path.read_text())

    agg = (exp.get("aggregate") or {}) if exp else {}
    l1 = (agg.get("lever1") or {}).get("judge") or {}
    l2 = (agg.get("lever2") or {}).get("judge") or {}

    # --- fresh seed 7 ---
    seed = int(args.seed)
    tok, ameta = build_open_english_tokenizer(
        Path(args.words), args.n_vocab, args.n_cabinets, args.n_slots, args.d, seed
    )
    maps = ortho_maps(args.n_walks, args.d, seed + 7)
    all_w = set(range(args.n_walks))
    train_w = set(range(0, args.n_walks, 2))
    held_w = all_w - train_w
    x, y, wid, *_ = make_dataset(
        tok, maps, args.n_train + args.n_test, seed + 2, walk_allow=all_w
    )
    rng = np.random.default_rng(seed + 3)
    perm = rng.permutation(len(x))
    tr = perm[: args.n_train]
    te = perm[args.n_train : args.n_train + args.n_test]
    te_held = te[np.isin(wid[te], list(held_w))]

    l1_fresh = run_lever1_seed(ns, seed, tok, x, y, wid, held_w)
    l2_fresh = run_lever2_seed(
        ns, seed, device, tok, x, y, wid, maps, train_w, held_w, tr, te_held
    )

    # Re-judge fresh
    l1_mean_fresh = {k: l1_fresh[k] for k in (
        "ridge", "delta_lms_4pass", "delta_lms_1pass",
        "whitened_lms_1pass", "sm_rls_1pass",
    )}
    l1_judge_fresh = judge_lever1(l1_mean_fresh)
    l2_mean_fresh = {
        "all_sup": l2_fresh["all_sup"],
        "half_icl": l2_fresh["half_icl"],
        "walks_fair": {
            "ces_held_cos": l2_fresh["walks_fair"]["ces_held_cos"],
            "emb_held_cos": l2_fresh["walks_fair"]["emb_held_cos"],
        },
    }
    l2_judge_fresh = judge_lever2(
        l2_mean_fresh,
        l2_fresh["all_sup"]["emb_middle"],
        l2_fresh["walks_fair"]["emb_held_cos"],
    )

    # Algebraic RLS≈ridge check on a tiny synthetic episode (numerical)
    rng2 = np.random.default_rng(0)
    d, k = 16, 24
    w_true = rng2.normal(size=(d, d))
    sx = rng2.normal(size=(1, k, d)).astype(np.float32)
    sx /= np.linalg.norm(sx, axis=-1, keepdims=True) + 1e-8
    sy = np.einsum("ij,bkj->bki", w_true, sx).astype(np.float32)
    qx = rng2.normal(size=(1, d)).astype(np.float32)
    qx /= np.linalg.norm(qx, axis=-1, keepdims=True) + 1e-8
    # compare predictions
    from experiment_controlled_emb_loop14_icl_closedform import predict_closedform

    pr = predict_closedform(qx, sx, sy, method="ridge", ridge=1e-2)
    ps = sherman_morrison_rls_one_pass(sx, sy, qx, ridge=1e-2)
    cos_rls_ridge = float(
        (pr[0] / (np.linalg.norm(pr[0]) + 1e-8))
        @ (ps[0] / (np.linalg.norm(ps[0]) + 1e-8))
    )
    if cos_rls_ridge < 0.98:
        hard_fails.append(f"rls_not_ridge_equivalent_cos={cos_rls_ridge:.4f}")

    # Negatives must die for lever1 online best
    if float(l1_fresh["best_online_noise"]["acc_cos80"]) > 0.15:
        hard_fails.append("lever1_noise_trap_alive")
    if float(l1_fresh["best_online_wrong_walk"]["acc_cos80"]) > 0.15:
        hard_fails.append("lever1_wrong_walk_trap_alive")

    # Cold honesty lever2
    if float(l2_fresh["half_icl"]["ces_zero_ctx"]["acc_cos80"]) > 0.20:
        hard_fails.append("lever2_cold_zero_ctx_not_honest")

    # Mode bits / general model / public beat honesty
    if agg.get("public_beat_claim") is True and l2.get("verdict") != "PASS":
        hard_fails.append("public_beat_claim_without_lever2_pass")
    if agg.get("is_general_model") is True:
        hard_fails.append("is_general_model_must_be_false")

    # Verdict consistency: experiment judge vs fresh should agree on PASS/FAIL
    if l1 and l1.get("verdict") != l1_judge_fresh["verdict"]:
        # allow soft drift only if both FAIL or both PASS; flag flip
        hard_fails.append(
            f"lever1_verdict_flip_exp={l1.get('verdict')}_fresh={l1_judge_fresh['verdict']}"
        )
    if l2 and l2.get("verdict") != l2_judge_fresh["verdict"]:
        hard_fails.append(
            f"lever2_verdict_flip_exp={l2.get('verdict')}_fresh={l2_judge_fresh['verdict']}"
        )

    # Anchor continuity: ridge should be near IMM-49 on fair protocol
    ridge_fresh = float(l1_fresh["ridge"]["acc_cos80"])
    if abs(ridge_fresh - RIDGE_ANCHOR_ACC) > 0.12:
        hard_fails.append(
            f"ridge_far_from_imm49_anchor fresh={ridge_fresh} anchor={RIDGE_ANCHOR_ACC}"
        )

    verified = len(hard_fails) == 0
    payload = {
        "title": "Verify RLS / CES walk-bridge (IMM-50)",
        "verify": "VERIFIED" if verified else "FAILED",
        "hard_fails": hard_fails,
        "elapsed_sec": time.time() - t0,
        "fresh_seed": seed,
        "lever1_fresh": {
            "judge": l1_judge_fresh,
            "ridge_acc80": float(l1_fresh["ridge"]["acc_cos80"]),
            "delta_lms_4pass_acc80": float(l1_fresh["delta_lms_4pass"]["acc_cos80"]),
            "sm_rls_1pass_acc80": float(l1_fresh["sm_rls_1pass"]["acc_cos80"]),
            "whitened_lms_1pass_acc80": float(l1_fresh["whitened_lms_1pass"]["acc_cos80"]),
            "delta_lms_1pass_acc80": float(l1_fresh["delta_lms_1pass"]["acc_cos80"]),
            "noise_acc80": float(l1_fresh["best_online_noise"]["acc_cos80"]),
            "wrong_walk_acc80": float(l1_fresh["best_online_wrong_walk"]["acc_cos80"]),
            "algebraic_rls_ridge_cos": cos_rls_ridge,
        },
        "lever2_fresh": {
            "judge": l2_judge_fresh,
            "all_sup_ces": float(l2_fresh["all_sup"]["ces_e2e_ctx"]["acc_cos80"]),
            "all_sup_emb": float(l2_fresh["all_sup"]["emb_middle"]["acc_cos80"]),
            "half_icl_ces_sd": float(l2_fresh["half_icl"]["ces_seq_delta_ctx"]["acc_cos80"]),
            "half_icl_zero": float(l2_fresh["half_icl"]["ces_zero_ctx"]["acc_cos80"]),
            "walks_ces_cos": float(l2_fresh["walks_fair"]["ces_held_cos"]),
            "walks_emb_cos": float(l2_fresh["walks_fair"]["emb_held_cos"]),
        },
        "experiment_judges": {"lever1": l1, "lever2": l2, "overall": agg.get("overall")},
        "anchors": {
            "ridge": RIDGE_ANCHOR_ACC,
            "delta_lms": DELTA_LMS_ANCHOR_ACC,
        },
        "public_beat_claim": False,
        "is_general_model": False,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2))
    print(json.dumps({"wrote": str(out), "verify": payload["verify"], "hard_fails": hard_fails}, indent=2))


if __name__ == "__main__":
    main()
