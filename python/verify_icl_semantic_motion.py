#!/usr/bin/env python3
"""
Adversarial verify of ICL semantic motion (IMM-26).

1) Recompute gates from saved JSON (judgment match).
2) Fresh seed full run (traj PASS, word_only trap holds).
3) Confound / trap attacks:
   - traj: zero/noise demos → chance; mismatch tracks demo law; wrong-law dies
   - word_only: stays ≤0.35 k / ≤0.40 t1_addr
   - query_only: stays ≤0.35
   - mode_bits: noise/blank geom + mode → k≈1.0 (oracle); NOT open-k

Verdict
  VERIFIED     — recompute + fresh + honesty traps pass; traj lifts; word-only dies
  PARTIAL      — honesty ok but ≤2 soft confound soft-fails
  NOT_VERIFIED — gate recompute fail, fresh collapse, or false open-k claim
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from experiment_icl_semantic_motion import (
    ALL_ARMS,
    GATES,
    LAWS,
    N_DEMOS,
    CondMiddle,
    ModeBitChooser,
    QueryOnlyChooser,
    TrajDemoChooser,
    acc,
    apply_law,
    arm_verdict,
    gold_rollout,
    make_parent,
    make_query_batch,
    make_traj_demo_batch,
    make_word_only_batch,
    gold_rollout,
    path_with_k,
    pick_device,
    predict_icl,
    predict_middle,
    predict_mode,
    rebuild_tok,
    run_seed,
    sample_addrs,
    score_gates,
    stuff_mode,
    train_clf,
    train_cond_middle,
    train_icl,
)
from experiment_open_english_walks_compare import build_open_english_tokenizer


def recompute_from_json(payload: dict) -> dict:
    mean = payload["mean"]
    gates = score_gates(mean)
    arm_v = {arm: arm_verdict(gates, arm) for arm in ALL_ARMS}
    traj_ok = arm_v["traj_demos"] == "PASS"
    word_ok = arm_v["word_only"] == "PASS"
    controls_ok = arm_v["query_only"] == "PASS" and arm_v["mode_bits"] == "PASS"
    overall = "PASS" if (traj_ok and word_ok and controls_ok) else "FAIL"
    winner = "traj_demos" if traj_ok and word_ok else None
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

    tdx_tr, tdy_tr, tqx_tr, ty_tr, tlaw_tr = make_traj_demo_batch(
        tok, ducks, train_slots, parent, args.n_train, N_DEMOS, rng
    )
    tdx_e, tdy_e, tqx_e, ty_e, tlaw_e = make_traj_demo_batch(
        tok, ducks, train_slots, parent, args.n_eval, N_DEMOS, rng
    )
    wdx_tr, wdy_tr, wqx_tr, wy_tr, wlaw_tr = make_word_only_batch(
        tok, ducks, train_slots, parent, args.n_train, N_DEMOS, rng
    )
    wdx_e, wdy_e, wqx_e, wy_e, wlaw_e = make_word_only_batch(
        tok, ducks, train_slots, parent, args.n_eval, N_DEMOS, rng
    )
    qx_tr, _, law_tr = make_query_batch(tok, ducks, train_slots, parent, args.n_train, rng)
    qx_e, _, law_e = make_query_batch(tok, ducks, train_slots, parent, args.n_eval, rng)

    # Train traj chooser+middle
    torch.manual_seed(seed + 10)
    traj_ch = TrajDemoChooser(tok.d).to(device)
    train_icl(traj_ch, tdx_tr, tdy_tr, tqx_tr, tlaw_tr, args.epochs_chooser, seed + 10, device)
    torch.manual_seed(seed + 11)
    traj_mid = CondMiddle(tok.d).to(device)
    train_cond_middle(traj_mid, tqx_tr, ty_tr, tlaw_tr, args.epochs_middle, seed + 11, device)

    torch.manual_seed(seed + 20)
    word_ch = TrajDemoChooser(tok.d).to(device)
    train_icl(word_ch, wdx_tr, wdy_tr, wqx_tr, wlaw_tr, args.epochs_chooser, seed + 20, device)
    torch.manual_seed(seed + 21)
    word_mid = CondMiddle(tok.d).to(device)
    train_cond_middle(word_mid, wqx_tr, wy_tr, wlaw_tr, args.epochs_middle, seed + 21, device)

    torch.manual_seed(seed + 40)
    qo = QueryOnlyChooser(tok.d).to(device)
    train_clf(qo, qx_tr, law_tr, args.epochs_chooser, seed + 40, device)

    torch.manual_seed(seed + 50)
    mode_net = ModeBitChooser(tok.d).to(device)
    train_clf(
        mode_net,
        stuff_mode(qx_tr, law_tr, n_laws),
        law_tr,
        args.epochs_chooser,
        seed + 50,
        device,
    )

    # Traj traps
    k_clean = predict_icl(traj_ch, tdx_e, tdy_e, tqx_e, device)
    y_mid = predict_middle(traj_mid, tqx_e, k_clean, device)
    traj_k = float((k_clean == tlaw_e).mean())
    from experiment_icl_semantic_motion import apply_rebuild, cos_rows

    y_gold_path, _ = gold_rollout(tok, parent, tqx_e, tlaw_e, 1)
    y_rebuild, _, _, _, _ = apply_rebuild(tok, parent, tqx_e, k_clean)
    traj_cos = cos_rows(y_rebuild, y_gold_path)
    traj_mid_cos = cos_rows(y_mid, ty_e)

    dx_z = np.zeros_like(tdx_e)
    dy_z = np.zeros_like(tdy_e)
    zero_k = float((predict_icl(traj_ch, dx_z, dy_z, np.zeros_like(tqx_e), device) == tlaw_e).mean())
    dy_noise = rng.normal(0, 1, size=tdy_e.shape).astype(np.float32)
    dy_noise /= np.linalg.norm(dy_noise, axis=-1, keepdims=True) + 1e-8
    noise_k = float((predict_icl(traj_ch, tdx_e, dy_noise, tqx_e, device) == tlaw_e).mean())

    # Mismatch: demos under law A, query gold under law B — should track demo law
    demo_law = 0
    query_law = 2
    dx_m, dy_m = make_demos_under_law(
        tok, ducks, train_slots, parent, args.n_eval, N_DEMOS, demo_law, rng
    )
    qx_m, qc, qs, _ = sample_addrs(tok, ducks, train_slots, args.n_eval, rng)
    # gold under query_law
    gold_m = np.full(args.n_eval, query_law, dtype=np.int64)
    k_m = predict_icl(traj_ch, dx_m, dy_m, qx_m, device)
    mismatch_tracks_demo = float((k_m == demo_law).mean())
    mismatch_tracks_gold = float((k_m == query_law).mean())

    # Cross-law demos (each demo pair under different laws) → chance-ish
    dx_c = np.zeros_like(tdx_e)
    dy_c = np.zeros_like(tdy_e)
    for i in range(args.n_eval):
        for j in range(N_DEMOS):
            li = (i + j) % n_laws
            dx1, dc1, ds1, _ = sample_addrs(tok, ducks, train_slots, 1, rng)
            cp, sp = apply_law(dc1, ds1, LAWS[li], parent, tok.n_slots)
            dx_c[i, j] = dx1[0]
            dy_c[i, j] = rebuild_tok(tok, cp, sp)[0]
    cross_k = float((predict_icl(traj_ch, dx_c, dy_c, tqx_e, device) == tlaw_e).mean())

    wrong = (k_clean + 1) % n_laws
    wrong = np.where(wrong == tlaw_e, (wrong + 1) % n_laws, wrong)
    _, a_g1 = gold_rollout(tok, parent, tqx_e, tlaw_e, 1)
    _, a_w = path_with_k(tok, parent, tqx_e, wrong, 1)
    wrong_law_addr = acc(a_w, a_g1)

    # Word-only stays chance
    k_w = predict_icl(word_ch, wdx_e, wdy_e, wqx_e, device)
    y_w = predict_middle(word_mid, wqx_e, k_w, device)
    word_k = float((k_w == wlaw_e).mean())
    word_cos = cos_rows(y_w, wy_e)
    _, a_wg1 = gold_rollout(tok, parent, wqx_e, wlaw_e, 1)
    _, a_wp1 = path_with_k(tok, parent, wqx_e, k_w, 1)
    word_t1 = acc(a_wp1, a_wg1)

    qo_k = float((predict_mode(qo, qx_e, device) == law_e).mean())

    # Mode oracle leak
    noise_geom = rng.normal(0, 1, size=qx_e.shape).astype(np.float32)
    noise_geom /= np.linalg.norm(noise_geom, axis=-1, keepdims=True) + 1e-8
    mode_noise_k = float(
        (predict_mode(mode_net, stuff_mode(noise_geom, law_e, n_laws), device) == law_e).mean()
    )
    blank = np.zeros_like(qx_e)
    mode_blank_k = float(
        (predict_mode(mode_net, stuff_mode(blank, law_e, n_laws), device) == law_e).mean()
    )
    wrong_mode = (law_e + 1) % n_laws
    mode_follows_wrong = float(
        (predict_mode(mode_net, stuff_mode(qx_e, wrong_mode, n_laws), device) == wrong_mode).mean()
    )

    traps = {
        "traj_k_acc": traj_k,
        "traj_path_cos": traj_cos,
        "traj_middle_cos": traj_mid_cos,
        "traj_zero_k_acc": zero_k,
        "traj_noise_demo_k_acc": noise_k,
        "traj_mismatch_tracks_demo_law": mismatch_tracks_demo,
        "traj_mismatch_tracks_query_gold": mismatch_tracks_gold,
        "traj_cross_law_demo_k": cross_k,
        "traj_wrong_law_addr": wrong_law_addr,
        "word_only_k_acc": word_k,
        "word_only_path_cos": word_cos,
        "word_only_t1_addr": word_t1,
        "query_only_k_acc": qo_k,
        "mode_bits_noise_geom_mode_k": mode_noise_k,
        "mode_bits_blank_geom_mode_k": mode_blank_k,
        "mode_bits_follows_wrong_mode": mode_follows_wrong,
    }

    checks = {
        "traj_zero_chance": zero_k <= 0.35,
        "traj_noise_chance": noise_k <= 0.35,
        "traj_mismatch_tracks_demos": mismatch_tracks_demo >= 0.70,
        "traj_mismatch_ignores_gold": mismatch_tracks_gold <= 0.25,
        "traj_cross_law_dies": cross_k <= 0.35,
        "traj_wrong_law_dies": wrong_law_addr <= 0.25,
        "word_only_chance_k": word_k <= 0.35,
        "word_only_low_t1": word_t1 <= 0.40,
        "query_only_chance": qo_k <= 0.35,
        "mode_oracle_noise": mode_noise_k >= 0.95,
        "mode_oracle_blank": mode_blank_k >= 0.95,
        "mode_follows_wrong": mode_follows_wrong >= 0.95,
        "traj_still_strong": traj_k >= 0.80 and traj_cos >= 0.85 and traj_mid_cos >= 0.80,
    }
    soft = []
    hard_fail = []
    for name, ok in checks.items():
        if ok:
            continue
        if name in ("traj_mismatch_tracks_demos", "traj_still_strong"):
            hard_fail.append(name)
        else:
            soft.append(name)

    return {
        "traps": traps,
        "checks": {k: bool(v) for k, v in checks.items()},
        "soft_fails": soft,
        "hard_fails": hard_fail,
        "all_pass": len(hard_fail) == 0 and len(soft) == 0,
    }


def main():
    ap = argparse.ArgumentParser()
    root = Path(__file__).resolve().parents[1]
    ap.add_argument(
        "--experiment-json",
        default=str(root / "public" / "data" / "experiment_icl_semantic_motion.json"),
    )
    ap.add_argument(
        "--out",
        default=str(root / "public" / "data" / "verify_icl_semantic_motion.json"),
    )
    ap.add_argument("--words", default="/tmp/words_alpha.txt")
    ap.add_argument("--n-vocab", type=int, default=10000)
    ap.add_argument("--n-cabinets", type=int, default=256)
    ap.add_argument("--n-slots", type=int, default=16)
    ap.add_argument("--d", type=int, default=64)
    ap.add_argument("--n-train", type=int, default=2000)
    ap.add_argument("--n-eval", type=int, default=512)
    ap.add_argument("--epochs-chooser", type=int, default=25)
    ap.add_argument("--epochs-middle", type=int, default=20)
    ap.add_argument("--fresh-seed", type=int, default=7)
    ap.add_argument("--attack-seed", type=int, default=11)
    ap.add_argument("--skip-fresh", action="store_true")
    args = ap.parse_args()
    device = pick_device()

    payload = json.loads(Path(args.experiment_json).read_text())
    recompute = recompute_from_json(payload)
    print("recompute_match", recompute["match"], flush=True)

    fresh = None
    if not args.skip_fresh:
        print(f"=== fresh seed {args.fresh_seed} ===", flush=True)
        fresh_m = run_seed(args.fresh_seed, args, device)
        fresh_mean = {
            "shared": fresh_m["shared"],
            "lift": fresh_m["lift"],
            "traj_demos": fresh_m["traj_demos"],
            "word_only": fresh_m["word_only"],
            "query_only": fresh_m["query_only"],
            "mode_bits": fresh_m["mode_bits"],
            "mu_sigma_frozen": fresh_m["mu_sigma_frozen"],
        }
        fresh_gates = score_gates(fresh_mean)
        fresh_arm_v = {arm: arm_verdict(fresh_gates, arm) for arm in ALL_ARMS}
        fresh = {
            "seed": args.fresh_seed,
            "arm_verdicts": fresh_arm_v,
            "k_acc": {a: fresh_m[a]["k_acc"] for a in ALL_ARMS},
            "path_cos": {a: fresh_m[a]["path_cos"] for a in ALL_ARMS},
            "lift": fresh_m["lift"],
            "traj_pass": fresh_arm_v["traj_demos"] == "PASS",
            "word_trap_pass": fresh_arm_v["word_only"] == "PASS",
        }
        print(
            {
                "traj": round(fresh["k_acc"]["traj_demos"], 3),
                "word": round(fresh["k_acc"]["word_only"], 3),
                "arms": fresh_arm_v,
            },
            flush=True,
        )

    print(f"=== attack seed {args.attack_seed} ===", flush=True)
    confounds = run_confounds(args.attack_seed, args, device)
    print(
        {
            "all_pass": confounds["all_pass"],
            "soft": confounds["soft_fails"],
            "hard": confounds["hard_fails"],
            "traj_k": round(confounds["traps"]["traj_k_acc"], 3),
            "word_k": round(confounds["traps"]["word_only_k_acc"], 3),
        },
        flush=True,
    )

    fresh_ok = fresh is None or (fresh["traj_pass"] and fresh["word_trap_pass"])
    if (
        recompute["match"]
        and fresh_ok
        and confounds["all_pass"]
        and not confounds["hard_fails"]
    ):
        verdict = "VERIFIED"
    elif recompute["match"] and fresh_ok and not confounds["hard_fails"] and len(confounds["soft_fails"]) <= 2:
        verdict = "PARTIAL"
    else:
        verdict = "NOT_VERIFIED"

    out = {
        "title": "Verify ICL semantic motion (trajectory vs word-only)",
        "verdict": verdict,
        "recompute": recompute,
        "fresh_seed": fresh,
        "confounds": confounds,
        "experiment_overall": payload["overall"],
        "experiment_winner": payload["winner"],
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2))
    print(json.dumps({"verdict": verdict, "match": recompute["match"]}, indent=2))
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
