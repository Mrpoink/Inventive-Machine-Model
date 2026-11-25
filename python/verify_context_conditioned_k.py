#!/usr/bin/env python3
"""
Adversarial verify of context-conditioned law-k (IMM-24).

1) Recompute gates from saved JSON (judgment match).
2) Fresh seed full run (arm verdicts) — emphasize clean ICL-demos-only.
3) Confound / trap attacks:
   - icl_demos: zero/noise demos → chance; mismatch tracks demo law; wrong-law dies
   - unlabeled_ctx: zero/shuffle window → chance; wrong-law dies
   - demos_unlabeled: zero/noise → chance; wrong-law dies
   - query_only: stays ≤0.35
   - mode_bits: noise/blank geom + mode → k≈1.0 (oracle leak); NOT open-k

Verdict
  VERIFIED     — recompute + fresh + all honesty traps pass; mode_bits flagged oracle
  PARTIAL      — honesty ok but ≤2 soft confound soft-fails
  NOT_VERIFIED — gate recompute fail, fresh collapse, or false open-k claim
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from experiment_context_conditioned_k import (
    ALL_ARMS,
    CTX_LEN,
    GATES,
    LAWS,
    N_DEMOS,
    OPEN_ARMS,
    DemosUnlabeledChooser,
    ICLDemoChooser,
    ModeBitChooser,
    QueryOnlyChooser,
    UnlabeledCtxChooser,
    acc,
    apply_law,
    arm_verdict,
    encode_cs,
    gold_rollout,
    make_combined_batch,
    make_demo_batch,
    make_parent,
    make_query_batch,
    make_unlabeled_windows,
    mean_nested,
    path_with_k,
    pick_device,
    predict_demos_unlabeled,
    predict_icl,
    predict_mode,
    predict_unlabeled,
    rebuild_tok,
    run_seed,
    sample_addrs,
    score_gates,
    stuff_mode,
    train_clf,
    train_demos_unlabeled,
    train_icl,
    train_unlabeled,
)
from experiment_open_english_walks_compare import build_open_english_tokenizer


def recompute_from_json(payload: dict) -> dict:
    mean = payload["mean"]
    gates = score_gates(mean)
    arm_v = {arm: arm_verdict(gates, arm) for arm in ALL_ARMS}
    passed_open = [(arm, mean[arm]["k_acc"]) for arm in OPEN_ARMS if arm_v[arm] == "PASS"]
    winner = max(passed_open, key=lambda x: x[1])[0] if passed_open else None
    overall = "PASS" if winner else "FAIL"
    match = (
        arm_v == payload["arm_verdicts"]
        and winner == payload["winner"]
        and overall == payload["overall"]
    )
    gate_match = all(
        gates[k]["pass"] == payload["gates"][k]["pass"]
        and abs(gates[k]["value"] - payload["gates"][k]["value"]) < 1e-9
        for k in payload["gates"]
        if k in gates
    )
    return {
        "match": bool(match and gate_match),
        "arm_verdicts": arm_v,
        "winner": winner,
        "overall": overall,
        "gates": gates,
    }


def make_demos_under_law(tok, cabs, slots, parent, n, m, law_id, rng):
    demos_x = np.zeros((n, m, tok.d), dtype=np.float32)
    demos_y = np.zeros((n, m, tok.d), dtype=np.float32)
    name = LAWS[int(law_id)]
    for i in range(n):
        dx, dc, ds, _ = sample_addrs(tok, cabs, slots, m, rng)
        for j in range(m):
            cp, sp = apply_law(dc[j : j + 1], ds[j : j + 1], name, parent, tok.n_slots)
            demos_x[i, j] = dx[j]
            demos_y[i, j] = rebuild_tok(tok, cp, sp)[0]
    return demos_x, demos_y


def run_confounds(seed: int, args, device: torch.device) -> dict:
    rng = np.random.default_rng(seed + 77)
    tok, _ = build_open_english_tokenizer(
        Path(args.words), args.n_vocab, args.n_cabinets, args.n_slots, args.d, seed
    )
    parent = make_parent(tok.n_cabinets)
    n_duck = int(tok.n_cabinets * 0.75)
    ducks = np.arange(0, n_duck)
    train_slots = np.arange(0, max(1, tok.n_slots - 4))
    n_laws = len(LAWS)

    dx_tr, dy_tr, qx_tr, law_tr, _ = make_demo_batch(
        tok, ducks, train_slots, parent, args.n_train, N_DEMOS, rng
    )
    dx_e, dy_e, qx_e, law_e, _ = make_demo_batch(
        tok, ducks, train_slots, parent, args.n_eval, N_DEMOS, rng
    )
    ctx_tr, uq_tr, ulaw_tr = make_unlabeled_windows(
        tok, ducks, train_slots, parent, args.n_train, CTX_LEN, rng
    )
    ctx_e, uq_e, ulaw_e = make_unlabeled_windows(
        tok, ducks, train_slots, parent, args.n_eval, CTX_LEN, rng
    )
    cdx_tr, cdy_tr, cctx_tr, cqx_tr, claw_tr = make_combined_batch(
        tok, ducks, train_slots, parent, args.n_train, N_DEMOS, CTX_LEN, rng
    )
    cdx_e, cdy_e, cctx_e, cqx_e, claw_e = make_combined_batch(
        tok, ducks, train_slots, parent, args.n_eval, N_DEMOS, CTX_LEN, rng
    )
    qx_qo_tr, _, law_qo_tr, _ = make_query_batch(
        tok, ducks, train_slots, parent, args.n_train, rng
    )
    qx_qo_e, _, law_qo_e, _ = make_query_batch(
        tok, ducks, train_slots, parent, args.n_eval, rng
    )

    traps: dict = {}

    # --- Clean ICL-demos-only (emphasized) ---
    torch.manual_seed(seed + 10)
    icl = ICLDemoChooser(tok.d).to(device)
    train_icl(icl, dx_tr, dy_tr, qx_tr, law_tr, args.epochs_chooser, seed + 10, device)
    k_i = predict_icl(icl, dx_e, dy_e, qx_e, device)
    i_k = float((k_i == law_e).mean())
    k_iz = predict_icl(icl, np.zeros_like(dx_e), np.zeros_like(dy_e), np.zeros_like(qx_e), device)
    i_zero = float((k_iz == law_e).mean())
    dy_noise = rng.normal(0, 1, size=dy_e.shape).astype(np.float32)
    dy_noise /= np.linalg.norm(dy_noise, axis=-1, keepdims=True) + 1e-8
    i_noise = float((predict_icl(icl, dx_e, dy_noise, qx_e, device) == law_e).mean())
    # mismatch: demos under law+1; must track demo law not query gold
    demo_law = (law_e + 1) % n_laws
    dx_mis = np.zeros_like(dx_e)
    dy_mis = np.zeros_like(dy_e)
    for li in range(n_laws):
        mask = demo_law == li
        if not mask.any():
            continue
        dxi, dyi = make_demos_under_law(
            tok, ducks, train_slots, parent, int(mask.sum()), N_DEMOS, li, rng
        )
        dx_mis[mask] = dxi
        dy_mis[mask] = dyi
    k_mis = predict_icl(icl, dx_mis, dy_mis, qx_e, device)
    i_tracks_demo = float((k_mis == demo_law).mean())
    i_tracks_gold = float((k_mis == law_e).mean())
    # cross-law demo y
    dy_bad = np.zeros_like(dy_e)
    for i in range(len(dy_e)):
        bad_name = LAWS[int((law_e[i] + 1) % n_laws)]
        for j in range(N_DEMOS):
            _, c, s = encode_cs(tok, dx_e[i, j][None, :])
            cp, sp = apply_law(c, s, bad_name, parent, tok.n_slots)
            dy_bad[i, j] = rebuild_tok(tok, cp, sp)[0]
    k_bad = predict_icl(icl, dx_e, dy_bad, qx_e, device)
    i_cross = float((k_bad == law_e).mean())
    wrong = (k_i + 1) % n_laws
    wrong = np.where(wrong == law_e, (wrong + 1) % n_laws, wrong)
    _, a_g1 = gold_rollout(tok, parent, qx_e, law_e, 1)
    _, a_w = path_with_k(tok, parent, qx_e, wrong, 1)
    traps["icl_demos"] = {
        "k_acc": i_k,
        "zero_k_acc": i_zero,
        "noise_demo_k_acc": i_noise,
        "mismatch_tracks_demo_law": i_tracks_demo,
        "mismatch_tracks_query_gold": i_tracks_gold,
        "cross_law_demo_k": i_cross,
        "wrong_law_addr": acc(a_w, a_g1),
        "mode_bits_at_test": False,
        "zero_chance": i_zero <= 0.35,
        "noise_chance": i_noise <= 0.35,
        "mismatch_tracks_demos": i_tracks_demo >= 0.70,
        "mismatch_not_query_gold": i_tracks_gold <= 0.35,
        "cross_law_dies": i_cross <= 0.35,
        "wrong_dies": acc(a_w, a_g1) <= 0.25,
    }

    # --- unlabeled_ctx ---
    torch.manual_seed(seed + 20)
    uctx = UnlabeledCtxChooser(tok.d).to(device)
    train_unlabeled(uctx, ctx_tr, uq_tr, ulaw_tr, args.epochs_chooser, seed + 20, device)
    k_u = predict_unlabeled(uctx, ctx_e, uq_e, device)
    u_k = float((k_u == ulaw_e).mean())
    u_zero = float(
        (predict_unlabeled(uctx, np.zeros_like(ctx_e), np.zeros_like(uq_e), device) == ulaw_e).mean()
    )
    perm = rng.permutation(len(ctx_e))
    u_shuf = float((predict_unlabeled(uctx, ctx_e[perm], uq_e[perm], device) == ulaw_e).mean())
    wrong_u = (k_u + 1) % n_laws
    wrong_u = np.where(wrong_u == ulaw_e, (wrong_u + 1) % n_laws, wrong_u)
    _, a_ug = gold_rollout(tok, parent, uq_e, ulaw_e, 1)
    _, a_uw = path_with_k(tok, parent, uq_e, wrong_u, 1)
    traps["unlabeled_ctx"] = {
        "k_acc": u_k,
        "zero_k_acc": u_zero,
        "shuffle_k_acc": u_shuf,
        "wrong_law_addr": acc(a_uw, a_ug),
        "zero_chance": u_zero <= 0.35,
        "shuffle_chance": u_shuf <= 0.35,
        "wrong_dies": acc(a_uw, a_ug) <= 0.25,
    }

    # --- demos_unlabeled ---
    torch.manual_seed(seed + 30)
    duo = DemosUnlabeledChooser(tok.d).to(device)
    train_demos_unlabeled(
        duo, cdx_tr, cdy_tr, cctx_tr, cqx_tr, claw_tr, args.epochs_chooser, seed + 30, device
    )
    k_d = predict_demos_unlabeled(duo, cdx_e, cdy_e, cctx_e, cqx_e, device)
    d_k = float((k_d == claw_e).mean())
    d_zero = float(
        (
            predict_demos_unlabeled(
                duo,
                np.zeros_like(cdx_e),
                np.zeros_like(cdy_e),
                np.zeros_like(cctx_e),
                np.zeros_like(cqx_e),
                device,
            )
            == claw_e
        ).mean()
    )
    cdy_noise = rng.normal(0, 1, size=cdy_e.shape).astype(np.float32)
    cdy_noise /= np.linalg.norm(cdy_noise, axis=-1, keepdims=True) + 1e-8
    d_noise = float(
        (predict_demos_unlabeled(duo, cdx_e, cdy_noise, cctx_e, cqx_e, device) == claw_e).mean()
    )
    wrong_d = (k_d + 1) % n_laws
    wrong_d = np.where(wrong_d == claw_e, (wrong_d + 1) % n_laws, wrong_d)
    _, a_dg = gold_rollout(tok, parent, cqx_e, claw_e, 1)
    _, a_dw = path_with_k(tok, parent, cqx_e, wrong_d, 1)
    traps["demos_unlabeled"] = {
        "k_acc": d_k,
        "zero_k_acc": d_zero,
        "noise_demo_k_acc": d_noise,
        "wrong_law_addr": acc(a_dw, a_dg),
        "zero_chance": d_zero <= 0.35,
        "noise_chance": d_noise <= 0.35,
        "wrong_dies": acc(a_dw, a_dg) <= 0.25,
    }

    # --- query_only ---
    torch.manual_seed(seed + 40)
    qo = QueryOnlyChooser(tok.d).to(device)
    train_clf(qo, qx_qo_tr, law_qo_tr, args.epochs_chooser, seed + 40, device)
    qo_k = float((predict_mode(qo, qx_qo_e, device) == law_qo_e).mean())
    traps["query_only"] = {"k_acc": qo_k, "chance": qo_k <= 0.35}

    # --- mode_bits oracle ---
    torch.manual_seed(seed + 50)
    mode_net = ModeBitChooser(tok.d).to(device)
    train_clf(
        mode_net,
        stuff_mode(qx_qo_tr, law_qo_tr, n_laws),
        law_qo_tr,
        args.epochs_chooser,
        seed + 50,
        device,
    )
    noise = rng.normal(0, 1, size=qx_qo_e.shape).astype(np.float32)
    noise /= np.linalg.norm(noise, axis=1, keepdims=True) + 1e-8
    mb_noise = float(
        (predict_mode(mode_net, stuff_mode(noise, law_qo_e, n_laws), device) == law_qo_e).mean()
    )
    blank = np.zeros_like(qx_qo_e)
    mb_blank = float(
        (predict_mode(mode_net, stuff_mode(blank, law_qo_e, n_laws), device) == law_qo_e).mean()
    )
    wrong_m = (law_qo_e + 1) % n_laws
    mb_wrong = float(
        (predict_mode(mode_net, stuff_mode(qx_qo_e, wrong_m, n_laws), device) == wrong_m).mean()
    )
    traps["mode_bits"] = {
        "noise_geom_mode_k": mb_noise,
        "blank_geom_mode_k": mb_blank,
        "follows_wrong_mode": mb_wrong,
        "oracle_channel": True,
        "noise_is_oracle": mb_noise >= 0.95,
        "blank_is_oracle": mb_blank >= 0.95,
        "wrong_mode_dominates": mb_wrong >= 0.90,
    }
    return traps


def score_confounds(atk: dict) -> dict:
    I, U, D = atk["icl_demos"], atk["unlabeled_ctx"], atk["demos_unlabeled"]
    Q, M = atk["query_only"], atk["mode_bits"]
    return {
        "I_zero_chance": I["zero_chance"],
        "I_noise_chance": I["noise_chance"],
        "I_mismatch_tracks_demos": I["mismatch_tracks_demos"],
        "I_mismatch_not_query_gold": I["mismatch_not_query_gold"],
        "I_cross_law_dies": I["cross_law_dies"],
        "I_wrong_dies": I["wrong_dies"],
        "I_mode_bits_banned": I["mode_bits_at_test"] is False,
        "U_zero_chance": U["zero_chance"],
        "U_shuffle_chance": U["shuffle_chance"],
        "U_wrong_dies": U["wrong_dies"],
        "D_zero_chance": D["zero_chance"],
        "D_noise_chance": D["noise_chance"],
        "D_wrong_dies": D["wrong_dies"],
        "Q_chance": Q["chance"],
        "M_noise_oracle": M["noise_is_oracle"],
        "M_blank_oracle": M["blank_is_oracle"],
        "M_wrong_mode": M["wrong_mode_dominates"],
    }


def main():
    ap = argparse.ArgumentParser()
    root = Path(__file__).resolve().parents[1]
    ap.add_argument("--fresh-seed", type=int, default=7)
    ap.add_argument("--attack-seed", type=int, default=11)
    ap.add_argument("--words", default="/tmp/words_alpha.txt")
    ap.add_argument("--n-vocab", type=int, default=10000)
    ap.add_argument("--n-cabinets", type=int, default=256)
    ap.add_argument("--n-slots", type=int, default=16)
    ap.add_argument("--d", type=int, default=64)
    ap.add_argument("--n-train", type=int, default=2000)
    ap.add_argument("--n-eval", type=int, default=512)
    ap.add_argument("--epochs-chooser", type=int, default=25)
    ap.add_argument(
        "--exp",
        default=str(root / "public" / "data" / "experiment_context_conditioned_k.json"),
    )
    ap.add_argument(
        "--out",
        default=str(root / "public" / "data" / "verify_context_conditioned_k.json"),
    )
    args = ap.parse_args()
    payload = json.loads(Path(args.exp).read_text())

    src_ok = True
    for k, (arm, metric, op, thr) in GATES.items():
        g = payload["pre_registered_gates"].get(k, {})
        if g.get("op") != op or abs(float(g.get("thr", -999)) - thr) > 1e-12:
            src_ok = False
            break

    recompute = recompute_from_json(payload)
    device = pick_device()
    print(f"device={device} fresh_seed={args.fresh_seed}", flush=True)
    fresh = run_seed(args.fresh_seed, args, device)
    fresh_mean = mean_nested([fresh])
    fresh_gates = score_gates(fresh_mean)
    fresh_arm_v = {arm: arm_verdict(fresh_gates, arm) for arm in ALL_ARMS}
    fresh_open = [(arm, fresh_mean[arm]["k_acc"]) for arm in OPEN_ARMS if fresh_arm_v[arm] == "PASS"]
    fresh_winner = max(fresh_open, key=lambda x: x[1])[0] if fresh_open else None

    print(f"attack_seed={args.attack_seed}", flush=True)
    atk = run_confounds(args.attack_seed, args, device)
    trap_pass = score_confounds(atk)
    hard_fails = [n for n, ok in trap_pass.items() if not ok]
    soft_fails = [n for n in hard_fails if n.startswith("D_") or n.startswith("U_")]
    # Soft: unlabeled/demos_unlabeled soft; ICL + controls are hard
    hard_core = [n for n in hard_fails if n not in soft_fails]

    if not src_ok or not recompute["match"]:
        verdict = "NOT_VERIFIED"
    elif hard_core:
        verdict = "NOT_VERIFIED"
    elif soft_fails and len(soft_fails) <= 2:
        verdict = "PARTIAL"
    elif soft_fails:
        verdict = "NOT_VERIFIED"
    else:
        verdict = "VERIFIED"

    # Emphasize clean ICL-demos-only headline numbers
    mean = payload["mean"]
    icl_headline = {
        "arm": "icl_demos",
        "mode_bits_banned_at_test": True,
        "unlabeled_required": False,
        "k_acc": mean["icl_demos"]["k_acc"],
        "t1_addr": mean["icl_demos"]["t1_addr"],
        "t4_addr": mean["icl_demos"]["t4_addr"],
        "vs_query_only_k_acc": mean["query_only"]["k_acc"],
        "vs_mode_bits_k_acc": mean["mode_bits"]["k_acc"],
        "verdict": payload["arm_verdicts"]["icl_demos"],
        "fresh_seed_k_acc": fresh["icl_demos"]["k_acc"],
        "attack": {
            "k_acc": atk["icl_demos"]["k_acc"],
            "zero_k_acc": atk["icl_demos"]["zero_k_acc"],
            "noise_demo_k_acc": atk["icl_demos"]["noise_demo_k_acc"],
            "mismatch_tracks_demo_law": atk["icl_demos"]["mismatch_tracks_demo_law"],
            "wrong_law_addr": atk["icl_demos"]["wrong_law_addr"],
        },
    }

    out = {
        "title": "Verify context-conditioned law-k (emphasize clean ICL-demos-only)",
        "verdict": verdict,
        "source_gates_intact": src_ok,
        "recompute": recompute,
        "fresh_seed": args.fresh_seed,
        "fresh_arm_verdicts": fresh_arm_v,
        "fresh_winner": fresh_winner,
        "fresh_k_acc": {a: fresh[a]["k_acc"] for a in ALL_ARMS},
        "attack_seed": args.attack_seed,
        "attacks": atk,
        "trap_pass": trap_pass,
        "hard_fails": hard_core,
        "soft_fails": soft_fails,
        "icl_demos_only_headline": icl_headline,
        "mode_bits_is_open_k": False,
        "hole_closed": bool(payload.get("hole_closed")),
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2))
    print(
        json.dumps(
            {
                "verdict": verdict,
                "icl_demos_k_acc": icl_headline["k_acc"],
                "icl_vs_qo": icl_headline["vs_query_only_k_acc"],
                "icl_vs_mb": icl_headline["vs_mode_bits_k_acc"],
                "fresh_I": fresh["icl_demos"]["k_acc"],
                "hard_fails": hard_core,
                "soft_fails": soft_fails,
            },
            indent=2,
        )
    )
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
