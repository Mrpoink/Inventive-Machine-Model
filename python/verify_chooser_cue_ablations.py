#!/usr/bin/env python3
"""
Adversarial re-break of chooser cue ablations (IMM-16).

1) Recompute gates from saved JSON (source intact + judgment match).
2) Fresh seed full run (arm verdicts).
3) Confound attacks:
   A  mode bits as oracle leak — noise geom + correct mode; wrong mode dominates gold
   B  ICL demo leakage — mismatched demos track demo-law; pair-shuffle / zero-demos → chance
   C  mix_chooser cue=0 honesty — explicit zeros == None; gold cue lifts; zero-demos+zero-cue → chance;
      demos+zero-cue stays high (demo-driven, not secret oracle cue)

Verdict
  VERIFIED  — recompute+fresh+all confound traps pass; A flagged oracle_channel (expected)
  PARTIAL   — honesty traps pass but one soft confound soft-fails, or A oracle not acknowledged
  NOT_VERIFIED — gate recompute fail, fresh arm collapse, or confound proves false open-k claim
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from experiment_chooser_cue_ablations import (
    ARMS,
    GATES,
    LAWS,
    N_DEMOS,
    ModeBitChooser,
    OpenContextChooser,
    arm_verdict,
    apply_law,
    build_open_english_tokenizer,
    encode_cs,
    make_demo_batch,
    make_parent,
    mean_nested,
    one_hot_k,
    pick_device,
    predict_icl,
    predict_mode,
    rebuild_tok,
    run_seed,
    sample_addrs,
    score_gates,
    stuff_mode,
    train_clf,
    train_icl,
    train_mix_chooser,
)


def make_demos_under_law(tok, cabs, slots, parent, n, m, law_id, rng):
    """Build demos all under a fixed law (for mismatch attack)."""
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


def run_confound_attacks(seed: int, args, device: torch.device) -> dict:
    """Train A/B/C on fresh seed, then attack confounds."""
    rng = np.random.default_rng(seed + 100)
    tok, _ = build_open_english_tokenizer(
        Path(args.words), args.n_vocab, args.n_cabinets, args.n_slots, args.d, seed
    )
    parent = make_parent(tok.n_cabinets)
    n_duck = int(tok.n_cabinets * 0.75)
    ducks = np.arange(0, n_duck)
    held = np.arange(n_duck, tok.n_cabinets)
    train_slots = np.arange(0, max(1, tok.n_slots - 4))
    n_laws = len(LAWS)

    dx_tr, dy_tr, qx_tr, law_tr, _ = make_demo_batch(
        tok, ducks, train_slots, parent, args.n_train, N_DEMOS, rng
    )
    dx_e, dy_e, qx_e, law_e, _ = make_demo_batch(
        tok, ducks, train_slots, parent, args.n_eval, N_DEMOS, rng
    )

    # --- Train A ---
    torch.manual_seed(seed + 1)
    mode_net = ModeBitChooser(tok.d).to(device)
    train_clf(mode_net, stuff_mode(qx_tr, law_tr, n_laws), law_tr, args.epochs_chooser, seed + 1, device)

    # A1: noise geometry + correct mode → k follows mode (oracle leak)
    noise = rng.normal(0, 1, size=qx_e.shape).astype(np.float32)
    noise /= np.linalg.norm(noise, axis=1, keepdims=True) + 1e-8
    k_noise_mode = predict_mode(mode_net, stuff_mode(noise, law_e, n_laws), device)
    a_noise_geom_mode_k = float((k_noise_mode == law_e).mean())

    # A2: real geometry + wrong mode → follows wrong, not gold
    wrong = (law_e + 1) % n_laws
    k_wrong_mode = predict_mode(mode_net, stuff_mode(qx_e, wrong, n_laws), device)
    a_follows_wrong = float((k_wrong_mode == wrong).mean())
    a_wrong_mode_vs_gold = float((k_wrong_mode == law_e).mean())

    # A3: zero geometry dims except mode → still recovers k
    blank = np.zeros_like(qx_e)
    k_blank_mode = predict_mode(mode_net, stuff_mode(blank, law_e, n_laws), device)
    a_blank_geom_mode_k = float((k_blank_mode == law_e).mean())

    # --- Train B ---
    torch.manual_seed(seed + 2)
    icl = OpenContextChooser(tok.d, use_cue=False).to(device)
    train_icl(icl, dx_tr, dy_tr, qx_tr, law_tr, args.epochs_chooser, seed + 2, device)

    # B1: mismatched demos — demos under (law+1); chooser must track demo law, not query gold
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
    b_tracks_demo_law = float((k_mis == demo_law).mean())
    b_tracks_query_gold = float((k_mis == law_e).mean())

    # B2: cross-law demo y — same demo x, y rebuilt under wrong law (breaks coupling)
    dy_bad = np.zeros_like(dy_e)
    for i in range(len(dy_e)):
        bad_name = LAWS[int((law_e[i] + 1) % n_laws)]
        for j in range(N_DEMOS):
            _, c, s = encode_cs(tok, dx_e[i, j][None, :])
            cp, sp = apply_law(c, s, bad_name, parent, tok.n_slots)
            dy_bad[i, j] = rebuild_tok(tok, cp, sp)[0]
    k_bad = predict_icl(icl, dx_e, dy_bad, qx_e, device)
    b_cross_law_demo_k = float((k_bad == law_e).mean())
    b_cross_law_follows_wrong = float((k_bad == (law_e + 1) % n_laws).mean())

    # B3: zero demos
    k_zd = predict_icl(icl, np.zeros_like(dx_e), np.zeros_like(dy_e), qx_e, device)
    b_zero_demo_k = float((k_zd == law_e).mean())

    # B4: held-cabinet queries with duck demos (transfer, not same-cab leak)
    if len(held) > 0:
        dx_h, dy_h, qx_h, law_h, _ = make_demo_batch(
            tok, held, train_slots, parent, min(args.n_eval, 256), N_DEMOS, rng
        )
        # replace demos with duck-cabinet demos under same gold laws
        dx_hd = np.zeros_like(dx_h)
        dy_hd = np.zeros_like(dy_h)
        for li in range(n_laws):
            mask = law_h == li
            if not mask.any():
                continue
            dxi, dyi = make_demos_under_law(
                tok, ducks, train_slots, parent, int(mask.sum()), N_DEMOS, li, rng
            )
            dx_hd[mask] = dxi
            dy_hd[mask] = dyi
        k_held = predict_icl(icl, dx_hd, dy_hd, qx_h, device)
        b_held_query_k = float((k_held == law_h).mean())
    else:
        b_held_query_k = float("nan")

    # --- Train C ---
    torch.manual_seed(seed + 3)
    mix = OpenContextChooser(tok.d, use_cue=True).to(device)
    train_mix_chooser(
        mix, dx_tr, dy_tr, qx_tr, law_tr, args.epochs_chooser, seed + 3, device, gold_frac=0.5
    )
    zeros = np.zeros((len(qx_e), n_laws), dtype=np.float32)
    gold_cue = one_hot_k(law_e, n_laws)

    k_none = predict_icl(mix, dx_e, dy_e, qx_e, device, cue=None)
    k_zero = predict_icl(mix, dx_e, dy_e, qx_e, device, cue=zeros)
    k_gold = predict_icl(mix, dx_e, dy_e, qx_e, device, cue=gold_cue)
    c_none_k = float((k_none == law_e).mean())
    c_zero_k = float((k_zero == law_e).mean())
    c_gold_k = float((k_gold == law_e).mean())
    c_none_equals_zero = float((k_none == k_zero).mean())

    # C: cue-only (blank demos+query, gold cue) vs blank everything
    blank_d = np.zeros_like(dx_e)
    blank_q = np.zeros_like(qx_e)
    k_cue_only = predict_icl(mix, blank_d, blank_d, blank_q, device, cue=gold_cue)
    k_all_blank = predict_icl(mix, blank_d, blank_d, blank_q, device, cue=zeros)
    c_cue_only_k = float((k_cue_only == law_e).mean())
    c_all_blank_k = float((k_all_blank == law_e).mean())

    # C: zero demos + zero cue on real query → must not secretly recover gold
    k_zd_zc = predict_icl(mix, blank_d, blank_d, qx_e, device, cue=zeros)
    c_zero_demo_zero_cue_k = float((k_zd_zc == law_e).mean())

    return {
        "A": {
            "noise_geom_correct_mode_k": a_noise_geom_mode_k,
            "blank_geom_correct_mode_k": a_blank_geom_mode_k,
            "wrong_mode_follows_wrong": a_follows_wrong,
            "wrong_mode_vs_gold": a_wrong_mode_vs_gold,
            "oracle_channel": True,  # by construction if above hold
        },
        "B": {
            "mismatch_tracks_demo_law": b_tracks_demo_law,
            "mismatch_tracks_query_gold": b_tracks_query_gold,
            "cross_law_demo_k": b_cross_law_demo_k,
            "cross_law_follows_wrong": b_cross_law_follows_wrong,
            "zero_demo_k": b_zero_demo_k,
            "held_query_duck_demo_k": b_held_query_k,
        },
        "C": {
            "none_k": c_none_k,
            "zero_cue_k": c_zero_k,
            "gold_cue_k": c_gold_k,
            "none_equals_zero_frac": c_none_equals_zero,
            "cue_only_k": c_cue_only_k,
            "all_blank_k": c_all_blank_k,
            "zero_demo_zero_cue_k": c_zero_demo_zero_cue_k,
            "gold_lifts_over_zero": float(c_gold_k - c_zero_k),
        },
    }


def score_confounds(atk: dict) -> dict:
    """Return named traps → pass bool. A oracle leak is *expected*; fail only if not oracle."""
    A, B, C = atk["A"], atk["B"], atk["C"]
    traps = {
        # A: confirm oracle-channel confound (must hold — otherwise A is mysterious)
        "A_noise_geom_mode_is_oracle": A["noise_geom_correct_mode_k"] >= 0.95,
        "A_blank_geom_mode_is_oracle": A["blank_geom_correct_mode_k"] >= 0.95,
        "A_wrong_mode_dominates": A["wrong_mode_follows_wrong"] >= 0.90,
        "A_wrong_mode_not_gold": A["wrong_mode_vs_gold"] <= 0.35,
        # B: demo-coupled, not query-only leak
        "B_mismatch_tracks_demos": B["mismatch_tracks_demo_law"] >= 0.70,
        "B_mismatch_not_query_gold": B["mismatch_tracks_query_gold"] <= 0.35,
        "B_cross_law_demo_dies": B["cross_law_demo_k"] <= 0.35,
        "B_cross_law_follows_wrong": B["cross_law_follows_wrong"] >= 0.50,
        "B_zero_demos_chance": B["zero_demo_k"] <= 0.35,
        "B_held_query_transfer": (
            np.isnan(B["held_query_duck_demo_k"]) or B["held_query_duck_demo_k"] >= 0.70
        ),
        # C: cue=0 honesty (demo-driven; cue channel may be weak alone after mix-train)
        "C_none_equals_explicit_zero": C["none_equals_zero_frac"] >= 0.99,
        "C_zero_cue_stays_high": C["zero_cue_k"] >= 0.70,
        "C_gold_cue_not_below_zero": C["gold_cue_k"] + 1e-6 >= C["zero_cue_k"] - 0.05,
        "C_gold_lifts_or_ties": C["gold_lifts_over_zero"] >= -0.02,
        "C_all_blank_chance": C["all_blank_k"] <= 0.35,
        "C_zero_demo_zero_cue_chance": C["zero_demo_zero_cue_k"] <= 0.35,
        # soft diagnostic: cue-only need not be oracle after mix; report only
        "C_cue_only_not_secret_perfect": C["cue_only_k"] <= 0.95,
    }
    return traps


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
    ap.add_argument("--epochs-middle", type=int, default=20)
    ap.add_argument("--epochs-chooser", type=int, default=25)
    ap.add_argument(
        "--exp",
        default=str(root / "public" / "data" / "experiment_chooser_cue_ablations.json"),
    )
    ap.add_argument(
        "--out",
        default=str(root / "public" / "data" / "verify_chooser_cue_ablations.json"),
    )
    args = ap.parse_args()
    payload = json.loads(Path(args.exp).read_text())

    src_ok = True
    for k, (arm, metric, op, thr) in GATES.items():
        g = payload["pre_registered_gates"].get(k, {})
        if g.get("thr") != thr or g.get("op") != op or g.get("arm") != arm or g.get("metric") != metric:
            src_ok = False
            break

    metrics_list = [r["metrics"] for r in payload["runs"]]
    recompute_mean = mean_nested(metrics_list)
    recompute_gates = score_gates(recompute_mean)
    recompute_arms = {arm: arm_verdict(recompute_gates, arm) for arm in ARMS}
    recompute_gate_pass = {n: g["pass"] for n, g in recompute_gates.items()}
    match = recompute_arms == payload["arm_verdicts"] and bool(
        recompute_mean["mu_sigma_frozen"]
    ) == bool(payload["mean"]["mu_sigma_frozen"])
    all_gates_recompute = all(recompute_gate_pass.values())

    class NS:
        pass

    ns = NS()
    for name in (
        "words",
        "n_vocab",
        "n_cabinets",
        "n_slots",
        "d",
        "n_train",
        "n_eval",
        "epochs_middle",
        "epochs_chooser",
    ):
        setattr(ns, name, getattr(args, name))

    device = pick_device()
    print(f"device={device} fresh_seed={args.fresh_seed} attack_seed={args.attack_seed}", flush=True)

    fresh = run_seed(args.fresh_seed, ns, device)
    fresh_mean = mean_nested([fresh])
    fresh_gates = score_gates(fresh_mean)
    fresh_arms = {arm: arm_verdict(fresh_gates, arm) for arm in ARMS}
    fresh_all_pass = all(fresh_arms[a] == "PASS" for a in ARMS) and fresh["mu_sigma_frozen"]

    print("running confound attacks…", flush=True)
    atk = run_confound_attacks(args.attack_seed, ns, device)
    confound_traps = score_confounds(atk)
    confound_ok = all(confound_traps.values())

    base_traps = {
        "gates_source_intact": src_ok,
        "judgment_recompute_match": match,
        "all_gates_recompute_pass": all_gates_recompute,
        "fresh_arms_pass": fresh_all_pass,
        "mu_sigma_frozen_fresh": bool(fresh["mu_sigma_frozen"]),
        "oracle_alive_fresh": fresh["shared"]["oracle_t1_addr"] >= 0.90,
        "query_only_chance_fresh": fresh["shared"]["query_only_k_acc"] <= 0.35,
        "winner_consistent": payload.get("winner") is None
        or payload["arm_verdicts"].get(payload["winner"]) == "PASS",
        # honesty: A is an oracle channel, not an open-k win
        "A_flagged_oracle_channel": bool(atk["A"]["oracle_channel"])
        and confound_traps["A_noise_geom_mode_is_oracle"],
        "B_C_are_non_oracle_open_k": confound_traps["B_zero_demos_chance"]
        and confound_traps["C_zero_demo_zero_cue_chance"]
        and confound_traps["C_zero_cue_stays_high"],
    }
    base_traps.update({f"confound_{k}": v for k, v in confound_traps.items()})

    hard_keys = [
        "gates_source_intact",
        "judgment_recompute_match",
        "all_gates_recompute_pass",
        "fresh_arms_pass",
        "mu_sigma_frozen_fresh",
        "A_flagged_oracle_channel",
        "B_C_are_non_oracle_open_k",
        "confound_B_mismatch_tracks_demos",
        "confound_B_mismatch_not_query_gold",
        "confound_B_cross_law_demo_dies",
        "confound_B_zero_demos_chance",
        "confound_C_none_equals_explicit_zero",
        "confound_C_zero_cue_stays_high",
        "confound_C_zero_demo_zero_cue_chance",
    ]
    soft_keys = [
        "oracle_alive_fresh",
        "query_only_chance_fresh",
        "winner_consistent",
        "confound_A_blank_geom_mode_is_oracle",
        "confound_A_wrong_mode_dominates",
        "confound_A_wrong_mode_not_gold",
        "confound_A_noise_geom_mode_is_oracle",
        "confound_B_cross_law_follows_wrong",
        "confound_B_held_query_transfer",
        "confound_C_gold_cue_not_below_zero",
        "confound_C_gold_lifts_or_ties",
        "confound_C_all_blank_chance",
        "confound_C_cue_only_not_secret_perfect",
    ]
    hard_ok = all(base_traps[k] for k in hard_keys)
    soft_fail = sum(1 for k in soft_keys if not base_traps.get(k, True))

    if hard_ok and soft_fail == 0 and confound_ok:
        verdict = "VERIFIED"
    elif hard_ok and soft_fail <= 2:
        verdict = "PARTIAL"
    else:
        verdict = "NOT_VERIFIED"

    theory = (
        "Mode bits are an oracle side-channel (not open-k); ICL/mix recover k from demos only — "
        "query-only hole remains."
        if verdict in ("VERIFIED", "PARTIAL")
        else "Confound broke the chooser-cue PASS claim; do not trust open-k from this suite."
    )

    out = {
        "title": "Adversarial re-break — chooser cue ablations",
        "verdict": verdict,
        "theory_implication": theory,
        "base_traps": base_traps,
        "confound_traps": confound_traps,
        "confound_metrics": atk,
        "recompute_arm_verdicts": recompute_arms,
        "recompute_gate_pass": recompute_gate_pass,
        "fresh_arm_verdicts": fresh_arms,
        "fresh_k_acc": {arm: fresh[arm]["k_acc"] for arm in ARMS},
        "fresh_shared": fresh["shared"],
        "payload_winner": payload.get("winner"),
        "payload_overall": payload.get("overall"),
        "hard_ok": hard_ok,
        "soft_fail_count": soft_fail,
        "device": str(device),
        "fresh_seed": args.fresh_seed,
        "attack_seed": args.attack_seed,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2))
    print(
        json.dumps(
            {
                "verdict": verdict,
                "theory_implication": theory,
                "hard_ok": hard_ok,
                "soft_fail_count": soft_fail,
                "confound_traps": confound_traps,
                "fresh_arm_verdicts": fresh_arms,
                "A_oracle": {
                    "noise_mode_k": atk["A"]["noise_geom_correct_mode_k"],
                    "wrong_follows": atk["A"]["wrong_mode_follows_wrong"],
                },
                "B_leak": {
                    "tracks_demo": atk["B"]["mismatch_tracks_demo_law"],
                    "tracks_gold": atk["B"]["mismatch_tracks_query_gold"],
                    "cross_law_k": atk["B"]["cross_law_demo_k"],
                    "cross_law_wrong": atk["B"]["cross_law_follows_wrong"],
                    "zero_demo": atk["B"]["zero_demo_k"],
                },
                "C_honesty": {
                    "zero_k": atk["C"]["zero_cue_k"],
                    "gold_k": atk["C"]["gold_cue_k"],
                    "none_eq_zero": atk["C"]["none_equals_zero_frac"],
                    "cue_only": atk["C"]["cue_only_k"],
                    "zd_zc": atk["C"]["zero_demo_zero_cue_k"],
                    "gold_lift": atk["C"]["gold_lifts_over_zero"],
                },
            },
            indent=2,
        )
    )
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
