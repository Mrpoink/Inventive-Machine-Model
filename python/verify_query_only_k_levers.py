#!/usr/bin/env python3
"""
Adversarial verify of query-only law-k levers (IMM-22).

1) Recompute gates from saved JSON (judgment match).
2) Fresh seed full run (arm verdicts).
3) Confound / trap attacks:
   - unlabeled_ctx: zero window / shuffled window → ~chance; wrong-law path dies
   - mix_residual / soft_ring_mix: zero/shuffle x → ~chance; wrong-law path dies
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

from experiment_query_only_k_levers import (
    ALL_ARMS,
    LAWS,
    OPEN_ARMS,
    ModeBitChooser,
    QueryOnlyChooser,
    ResidualLawHead,
    UnlabeledCtxChooser,
    acc,
    arm_verdict,
    gold_rollout,
    make_parent,
    make_query_batch,
    make_unlabeled_windows,
    mean_nested,
    path_with_k,
    pick_device,
    predict_mode,
    predict_unlabeled,
    run_seed,
    score_gates,
    soft_alpha_energy,
    soft_alpha_from_residual,
    soft_ring_step,
    stuff_mode,
    train_clf,
    train_mix_residual,
    train_unlabeled,
)
from experiment_open_english_walks_compare import (
    EmbMiddle,
    build_open_english_tokenizer,
    train_middle,
)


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
    # also check each gate pass bit matches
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

    qx_tr, qy_tr, law_tr, _ = make_query_batch(
        tok, ducks, train_slots, parent, args.n_train, rng
    )
    qx_e, qy_e, law_e, _ = make_query_batch(
        tok, ducks, train_slots, parent, args.n_eval, rng
    )
    ctx_tr, uq_tr, ulaw_tr = make_unlabeled_windows(
        tok, ducks, train_slots, parent, args.n_train, 4, rng
    )
    ctx_e, uq_e, ulaw_e = make_unlabeled_windows(
        tok, ducks, train_slots, parent, args.n_eval, 4, rng
    )

    traps = {}

    # --- unlabeled_ctx ---
    torch.manual_seed(seed + 10)
    uctx = UnlabeledCtxChooser(tok.d).to(device)
    train_unlabeled(uctx, ctx_tr, uq_tr, ulaw_tr, args.epochs_chooser, seed + 10, device)
    k_u = predict_unlabeled(uctx, ctx_e, uq_e, device)
    u_k = float((k_u == ulaw_e).mean())
    k_uz = predict_unlabeled(uctx, np.zeros_like(ctx_e), np.zeros_like(uq_e), device)
    u_zero = float((k_uz == ulaw_e).mean())
    perm = rng.permutation(len(ctx_e))
    k_us = predict_unlabeled(uctx, ctx_e[perm], uq_e[perm], device)
    u_shuf = float((k_us == ulaw_e).mean())
    # wrong law path
    wrong = (k_u + 1) % n_laws
    wrong = np.where(wrong == ulaw_e, (wrong + 1) % n_laws, wrong)
    _, a_g1 = gold_rollout(tok, parent, uq_e, ulaw_e, 1)
    _, a_w = path_with_k(tok, parent, uq_e, wrong, 1)
    traps["unlabeled_ctx"] = {
        "k_acc": u_k,
        "zero_k_acc": u_zero,
        "shuffle_k_acc": u_shuf,
        "wrong_law_addr": acc(a_w, a_g1),
        "zero_chance": u_zero <= 0.35,
        "shuffle_chance": u_shuf <= 0.35,
        "wrong_dies": acc(a_w, a_g1) <= 0.25,
    }

    # --- mix_residual ---
    torch.manual_seed(seed + 20)
    middle = EmbMiddle(tok.d, hidden=256).to(device)
    head = ResidualLawHead(tok.d).to(device)
    train_middle(middle, qx_tr, qy_tr, max(5, args.epochs_middle // 2), seed + 20, device)
    train_mix_residual(
        middle, head, qx_tr, qy_tr, law_tr, args.epochs_chooser, seed + 21, device
    )

    def alpha_res(x):
        return soft_alpha_from_residual(middle, head, x, device)

    k_m = alpha_res(qx_e).argmax(1)
    m_k = float((k_m == law_e).mean())
    m_zero = float((alpha_res(np.zeros_like(qx_e)).argmax(1) == law_e).mean())
    m_shuf = float((alpha_res(qx_e[rng.permutation(len(qx_e))]).argmax(1) == law_e).mean())
    wrong_m = (k_m + 1) % n_laws
    wrong_m = np.where(wrong_m == law_e, (wrong_m + 1) % n_laws, wrong_m)
    _, a_g1q = gold_rollout(tok, parent, qx_e, law_e, 1)
    _, a_wm = path_with_k(tok, parent, qx_e, wrong_m, 1)
    traps["mix_residual"] = {
        "k_acc": m_k,
        "zero_k_acc": m_zero,
        "shuffle_k_acc": m_shuf,
        "wrong_law_addr": acc(a_wm, a_g1q),
        "zero_chance": m_zero <= 0.35,
        "shuffle_chance": m_shuf <= 0.35,
        "wrong_dies": acc(a_wm, a_g1q) <= 0.25,
    }

    # --- soft_ring_mix ---
    torch.manual_seed(seed + 30)
    mid_s = EmbMiddle(tok.d, hidden=256).to(device)
    train_middle(mid_s, qx_tr, qy_tr, args.epochs_middle, seed + 30, device)

    def alpha_e(x):
        return soft_alpha_energy(mid_s, tok, parent, x, device)

    k_s = alpha_e(qx_e).argmax(1)
    # one soft step vs gold
    soft_x, soft_a, _ = soft_ring_step(tok, parent, qx_e, alpha_e(qx_e))
    s_t1 = acc(soft_a, a_g1q)
    s_k = float((k_s == law_e).mean())
    s_zero = float((alpha_e(np.zeros_like(qx_e)).argmax(1) == law_e).mean())
    s_shuf = float((alpha_e(qx_e[rng.permutation(len(qx_e))]).argmax(1) == law_e).mean())
    wrong_s = (k_s + 1) % n_laws
    wrong_s = np.where(wrong_s == law_e, (wrong_s + 1) % n_laws, wrong_s)
    _, a_ws = path_with_k(tok, parent, qx_e, wrong_s, 1)
    traps["soft_ring_mix"] = {
        "k_acc": s_k,
        "t1_soft_addr": s_t1,
        "zero_k_acc": s_zero,
        "shuffle_k_acc": s_shuf,
        "wrong_law_addr": acc(a_ws, a_g1q),
        "zero_chance": s_zero <= 0.35,
        "shuffle_chance": s_shuf <= 0.35,
        "wrong_dies": acc(a_ws, a_g1q) <= 0.25,
    }

    # --- query_only control ---
    torch.manual_seed(seed + 40)
    qo = QueryOnlyChooser(tok.d).to(device)
    train_clf(qo, qx_tr, law_tr, args.epochs_chooser, seed + 40, device)
    qo_k = float((predict_mode(qo, qx_e, device) == law_e).mean())
    traps["query_only"] = {
        "k_acc": qo_k,
        "is_chance": qo_k <= 0.35,
    }

    # --- mode_bits oracle leak ---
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
    noise = rng.normal(0, 1, size=qx_e.shape).astype(np.float32)
    noise /= np.linalg.norm(noise, axis=1, keepdims=True) + 1e-8
    k_noise = predict_mode(mode_net, stuff_mode(noise, law_e, n_laws), device)
    blank = np.zeros_like(qx_e)
    k_blank = predict_mode(mode_net, stuff_mode(blank, law_e, n_laws), device)
    wrong_mode = (law_e + 1) % n_laws
    k_wrong = predict_mode(mode_net, stuff_mode(qx_e, wrong_mode, n_laws), device)
    traps["mode_bits"] = {
        "noise_geom_mode_k": float((k_noise == law_e).mean()),
        "blank_geom_mode_k": float((k_blank == law_e).mean()),
        "follows_wrong_mode": float((k_wrong == wrong_mode).mean()),
        "oracle_leak": float((k_noise == law_e).mean()) >= 0.90
        and float((k_blank == law_e).mean()) >= 0.90,
        "is_open_k": False,
    }

    return traps


def judge_traps(traps: dict) -> dict:
    checks = {
        "U_zero_chance": traps["unlabeled_ctx"]["zero_chance"],
        "U_shuffle_chance": traps["unlabeled_ctx"]["shuffle_chance"],
        "U_wrong_dies": traps["unlabeled_ctx"]["wrong_dies"],
        "M_zero_chance": traps["mix_residual"]["zero_chance"],
        "M_shuffle_chance": traps["mix_residual"]["shuffle_chance"],
        "M_wrong_dies": traps["mix_residual"]["wrong_dies"],
        "S_zero_chance": traps["soft_ring_mix"]["zero_chance"],
        "S_shuffle_chance": traps["soft_ring_mix"]["shuffle_chance"],
        "S_wrong_dies": traps["soft_ring_mix"]["wrong_dies"],
        "query_only_chance": traps["query_only"]["is_chance"],
        "mode_bits_oracle_leak": traps["mode_bits"]["oracle_leak"],
        "mode_bits_not_open_k": traps["mode_bits"]["is_open_k"] is False,
    }
    soft_keys = ("U_shuffle_chance", "M_shuffle_chance", "S_shuffle_chance")
    hard = [k for k in checks if k not in soft_keys]
    hard_pass = all(checks[k] for k in hard)
    soft_fail = sum(1 for k in soft_keys if not checks[k])
    if hard_pass and soft_fail == 0:
        verdict = "VERIFIED"
    elif hard_pass and soft_fail <= 2:
        verdict = "PARTIAL"
    else:
        verdict = "NOT_VERIFIED"
    return {"verdict": verdict, "checks": checks, "soft_fail_count": soft_fail}


def main():
    ap = argparse.ArgumentParser()
    root = Path(__file__).resolve().parents[1]
    ap.add_argument(
        "--experiment",
        default=str(root / "public" / "data" / "experiment_query_only_k_levers.json"),
    )
    ap.add_argument(
        "--out",
        default=str(root / "public" / "data" / "verify_query_only_k_levers.json"),
    )
    ap.add_argument("--words", default="/tmp/words_alpha.txt")
    ap.add_argument("--n-vocab", type=int, default=10000)
    ap.add_argument("--n-cabinets", type=int, default=256)
    ap.add_argument("--n-slots", type=int, default=16)
    ap.add_argument("--d", type=int, default=64)
    ap.add_argument("--n-train", type=int, default=2000)
    ap.add_argument("--n-eval", type=int, default=512)
    ap.add_argument("--epochs-middle", type=int, default=20)
    ap.add_argument("--epochs-chooser", type=int, default=25)
    ap.add_argument("--fresh-seed", type=int, default=7)
    ap.add_argument("--attack-seed", type=int, default=11)
    ap.add_argument("--skip-fresh", action="store_true")
    args = ap.parse_args()
    device = pick_device()

    payload = json.loads(Path(args.experiment).read_text())
    recomputed = recompute_from_json(payload)

    fresh = None
    if not args.skip_fresh:
        print(f"fresh seed {args.fresh_seed} on {device}", flush=True)
        m = run_seed(args.fresh_seed, args, device)
        mean = mean_nested([m])
        gates = score_gates(mean)
        arm_v = {arm: arm_verdict(gates, arm) for arm in ALL_ARMS}
        passed_open = [(arm, mean[arm]["k_acc"]) for arm in OPEN_ARMS if arm_v[arm] == "PASS"]
        winner = max(passed_open, key=lambda x: x[1])[0] if passed_open else None
        fresh = {
            "seed": args.fresh_seed,
            "arm_verdicts": arm_v,
            "winner": winner,
            "overall": "PASS" if winner else "FAIL",
            "k_acc": {a: mean[a]["k_acc"] for a in ALL_ARMS},
            "mean": mean,
            "gates": gates,
        }
        print({"fresh": fresh["arm_verdicts"], "k": fresh["k_acc"]}, flush=True)

    print(f"confound attacks seed {args.attack_seed}", flush=True)
    traps = run_confounds(args.attack_seed, args, device)
    trap_j = judge_traps(traps)
    print(trap_j, flush=True)

    # overall verify
    fresh_ok = True
    if fresh is not None:
        # expect same qualitative: open arms FAIL, controls behave
        fresh_ok = (
            fresh["overall"] == payload["overall"]
            and fresh["arm_verdicts"]["query_only"] == "PASS"
            and fresh["arm_verdicts"]["mode_bits"] == "PASS"
            and all(fresh["arm_verdicts"][a] == "FAIL" for a in OPEN_ARMS)
            if payload["overall"] == "FAIL"
            else fresh["winner"] is not None
        )

    if recomputed["match"] and fresh_ok and trap_j["verdict"] == "VERIFIED":
        verify = "VERIFIED"
    elif recomputed["match"] and trap_j["verdict"] in ("VERIFIED", "PARTIAL") and fresh_ok:
        verify = "PARTIAL"
    else:
        verify = "NOT_VERIFIED"

    out = {
        "title": "Verify query-only law-k levers",
        "verify": verify,
        "recompute": recomputed,
        "fresh": fresh,
        "traps": traps,
        "trap_judgment": trap_j,
        "hole_closed": bool(payload.get("hole_closed", False)),
        "reading": (
            "Open-k levers fail or stay chance under traps; mode_bits is oracle leak; "
            "query-only hole remains"
            if not payload.get("hole_closed")
            else "An open-k lever passed gates"
        ),
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2))
    print(json.dumps({"verify": verify, "hole_closed": out["hole_closed"]}, indent=2))
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
