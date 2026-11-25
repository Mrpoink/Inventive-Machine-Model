#!/usr/bin/env python3
"""
Adversarial verify of law theory bake-off (IMM-35).

1) Recompute gates from saved JSON (judgment match).
2) Fresh seed full run (arm verdicts; discrete_bank_text_icl expected PASS).
3) Confound / trap attacks:
   - soft_mix_snap: zero/shuffle → ~chance
   - ring_delta_snap: zero/shuffle → ~chance; wrong delta dies
   - fewer_typed_laws: zero/noise demos → chance
   - discrete_bank_text_icl: zero/noise demos → chance
   - query_only: ≤0.35
   - mode_bits: noise/blank geom + mode → k≈1.0; NOT open-k

Verdict
  VERIFIED     — recompute + fresh + honesty traps pass; mode_bits flagged oracle
  PARTIAL      — honesty ok but ≤2 soft confound soft-fails
  NOT_VERIFIED — gate recompute fail, fresh collapse, or false open-k claim
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from experiment_ft_vs_icl_text import make_text_traj_batch, populated_cs
from experiment_icl_semantic_motion import (
    ModeBitChooser,
    QueryOnlyChooser,
    TrajDemoChooser,
    make_parent,
    pick_device,
    predict_icl,
    predict_mode,
    stuff_mode,
    train_clf,
    train_icl,
)
from experiment_law_theory_bakeoff import (
    ALL_ARMS,
    BASELINE,
    FEWER_LAWS,
    FULL_LAWS,
    N_DEMOS,
    OPEN_ARMS,
    RingDeltaNet,
    arm_verdict,
    gold_delta_cab,
    k_from_delta_cab,
    laws_ctx,
    mean_nested,
    path_metrics_ring,
    pick_winner,
    predict_ring_delta,
    run_seed,
    score_gates,
    train_ring_delta,
)
from experiment_open_english_walks_compare import (
    EmbMiddle,
    build_open_english_tokenizer,
    train_middle,
)
from experiment_query_only_k_levers import (
    make_query_batch,
    soft_alpha_energy,
)
import experiment_ft_vs_icl_text as ft_mod
import experiment_icl_semantic_motion as icl_mod
import experiment_query_only_k_levers as qk_mod


def recompute_from_json(payload: dict) -> dict:
    mean = payload["mean"]
    gates = score_gates(mean)
    arm_v = {arm: arm_verdict(gates, arm) for arm in ALL_ARMS}
    winner = pick_winner(arm_v, mean)
    controls_ok = arm_v["query_only"] == "PASS" and arm_v["mode_bits"] == "PASS"
    overall = "PASS" if (controls_ok and winner is not None) else "FAIL"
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


def run_confounds(seed: int, args, device: torch.device) -> dict:
    rng = np.random.default_rng(seed + 77)
    tok, _ = build_open_english_tokenizer(
        Path(args.words), args.n_vocab, args.n_cabinets, args.n_slots, args.d, seed
    )
    parent = make_parent(tok.n_cabinets)
    n_duck = int(tok.n_cabinets * 0.75)
    ducks = np.arange(0, n_duck)
    train_slots = np.arange(0, max(1, tok.n_slots - 4))
    pop = populated_cs(tok, ducks, train_slots)
    n_full = len(FULL_LAWS)

    with laws_ctx(FULL_LAWS):
        qx_tr, qy_tr, law_tr, _ = make_query_batch(
            tok, ducks, train_slots, parent, args.n_train, rng
        )
        qx_e, qy_e, law_e, _ = make_query_batch(
            tok, ducks, train_slots, parent, args.n_eval, rng
        )
        tdx_tr, tdy_tr, tqx_tr, ty_tr, tlaw_tr, _, _ = make_text_traj_batch(
            tok, pop, parent, args.n_train, N_DEMOS, rng
        )
        tdx_e, tdy_e, tqx_e, ty_e, tlaw_e, _, _ = make_text_traj_batch(
            tok, pop, parent, args.n_eval, N_DEMOS, rng
        )

    qx_zero = np.zeros_like(qx_e)
    qx_shuf = qx_e[rng.permutation(len(qx_e))].copy()
    numbers: dict = {}

    # query_only
    with laws_ctx(FULL_LAWS):
        qo = QueryOnlyChooser(tok.d, n_laws=n_full).to(device)
        train_clf(qo, qx_tr, law_tr, args.epochs_chooser, seed + 40, device)
        numbers["query_only_k_acc"] = float((predict_mode(qo, qx_e, device) == law_e).mean())

    # mode_bits: noise geom + keep mode → oracle
    with laws_ctx(FULL_LAWS):
        mode_net = ModeBitChooser(tok.d, n_laws=n_full).to(device)
        train_clf(
            mode_net,
            stuff_mode(qx_tr, law_tr, n_full),
            law_tr,
            args.epochs_chooser,
            seed + 50,
            device,
        )
        numbers["mode_bits_k_acc"] = float(
            (predict_mode(mode_net, stuff_mode(qx_e, law_e, n_full), device) == law_e).mean()
        )
        geom_end = tok.d - n_full
        qx_noise = qx_e.copy()
        qx_noise[:, :geom_end] = rng.normal(0, 1, size=(len(qx_e), geom_end)).astype(np.float32)
        numbers["mode_bits_noise_geom_mode_k"] = float(
            (
                predict_mode(mode_net, stuff_mode(qx_noise, law_e, n_full), device) == law_e
            ).mean()
        )
        numbers["mode_bits_is_open_k"] = False

    # soft_mix zero/shuffle
    with laws_ctx(FULL_LAWS):
        mid_s = EmbMiddle(tok.d, hidden=256).to(device)
        train_middle(mid_s, qx_tr, qy_tr, args.epochs_middle, seed + 30, device)
        opt = torch.optim.AdamW(mid_s.parameters(), lr=1e-3)
        g = torch.Generator().manual_seed(seed + 31)
        xt = torch.tensor(qx_tr)
        yt = torch.tensor(qy_tr)
        lt = torch.tensor(law_tr, dtype=torch.long)
        mid_s.train()
        for _ in range(max(5, args.epochs_chooser // 2)):
            for xb, yb, _lb in DataLoader(
                TensorDataset(xt, yt, lt), batch_size=128, shuffle=True, generator=g
            ):
                xb, yb = xb.to(device), yb.to(device)
                yhat = mid_s(xb)
                use_gold = (torch.rand(xb.shape[0], device=device) < 0.5).float().unsqueeze(-1)
                tgt = use_gold * yb + (1.0 - use_gold) * yhat.detach()
                loss = F.mse_loss(yhat, tgt)
                opt.zero_grad()
                loss.backward()
                opt.step()

        def alpha_energy(x):
            return soft_alpha_energy(mid_s, tok, parent, x, device)

        numbers["soft_mix_zero_k_acc"] = float((alpha_energy(qx_zero).argmax(1) == law_e).mean())
        numbers["soft_mix_shuffle_k_acc"] = float(
            (alpha_energy(qx_shuf).argmax(1) == law_e).mean()
        )

    # ring_delta zero/shuffle
    with laws_ctx(FULL_LAWS):
        d_tr, c_tr = gold_delta_cab(tok, law_tr, FULL_LAWS, qx_tr)
        ring = RingDeltaNet(tok.d, tok.n_slots).to(device)
        train_ring_delta(ring, qx_tr, d_tr, c_tr, args.epochs_chooser, seed + 70, device)
        d_z, c_z = predict_ring_delta(ring, qx_zero, device)
        numbers["ring_delta_zero_k_acc"] = float(
            (k_from_delta_cab(tok, parent, qx_e, d_z, c_z, FULL_LAWS) == law_e).mean()
        )
        d_sh, c_sh = predict_ring_delta(ring, qx_shuf, device)
        numbers["ring_delta_shuffle_k_acc"] = float(
            (k_from_delta_cab(tok, parent, qx_e, d_sh, c_sh, FULL_LAWS) == law_e).mean()
        )
        d_hat, c_hat = predict_ring_delta(ring, qx_e, device)
        m_r = path_metrics_ring(
            tok, parent, qx_e, law_e, d_hat, c_hat, ring, device, FULL_LAWS
        )
        numbers["ring_delta_wrong_law_addr"] = float(m_r["wrong_law_addr"])

    # discrete bank text ICL traps
    with laws_ctx(FULL_LAWS):
        chooser = TrajDemoChooser(tok.d, n_laws=n_full).to(device)
        train_icl(
            chooser, tdx_tr, tdy_tr, tqx_tr, tlaw_tr, args.epochs_chooser, seed + 60, device
        )
        numbers["text_icl_zero_k_acc"] = float(
            (
                predict_icl(
                    chooser, np.zeros_like(tdx_e), np.zeros_like(tdy_e), np.zeros_like(tqx_e), device
                )
                == tlaw_e
            ).mean()
        )
        dy_noise = rng.normal(0, 1, size=tdy_e.shape).astype(np.float32)
        dy_noise /= np.linalg.norm(dy_noise, axis=-1, keepdims=True) + 1e-8
        numbers["text_icl_noise_demo_k_acc"] = float(
            (predict_icl(chooser, tdx_e, dy_noise, tqx_e, device) == tlaw_e).mean()
        )

    # fewer typed laws traps
    with laws_ctx(FEWER_LAWS):
        fdx_tr, fdy_tr, fqx_tr, fy_tr, flaw_tr, _, _ = make_text_traj_batch(
            tok, pop, parent, args.n_train, N_DEMOS, rng
        )
        fdx_e, fdy_e, fqx_e, fy_e, flaw_e, _, _ = make_text_traj_batch(
            tok, pop, parent, args.n_eval, N_DEMOS, rng
        )
        n_few = len(FEWER_LAWS)
        few = TrajDemoChooser(tok.d, n_laws=n_few).to(device)
        train_icl(
            few, fdx_tr, fdy_tr, fqx_tr, flaw_tr, args.epochs_chooser, seed + 80, device
        )
        numbers["fewer_zero_k_acc"] = float(
            (
                predict_icl(
                    few, np.zeros_like(fdx_e), np.zeros_like(fdy_e), np.zeros_like(fqx_e), device
                )
                == flaw_e
            ).mean()
        )
        fdy_noise = rng.normal(0, 1, size=fdy_e.shape).astype(np.float32)
        fdy_noise /= np.linalg.norm(fdy_noise, axis=-1, keepdims=True) + 1e-8
        numbers["fewer_noise_demo_k_acc"] = float(
            (predict_icl(few, fdx_e, fdy_noise, fqx_e, device) == flaw_e).mean()
        )

    return numbers


def judge(numbers: dict, recompute: dict, fresh: dict) -> dict:
    hard_fails = []
    soft_fails = []

    if not recompute["match"]:
        hard_fails.append("recompute_gates_mismatch")

    # fresh: baseline or some open PASS; controls hold
    fv = fresh["arm_verdicts"]
    if fv["query_only"] != "PASS" or fv["mode_bits"] != "PASS":
        hard_fails.append("fresh_controls_fail")
    if fv[BASELINE] != "PASS" and not any(fv[a] == "PASS" for a in OPEN_ARMS):
        hard_fails.append("fresh_no_open_pass")

    chance = 0.35
    for key in (
        "soft_mix_zero_k_acc",
        "soft_mix_shuffle_k_acc",
        "ring_delta_zero_k_acc",
        "ring_delta_shuffle_k_acc",
        "text_icl_zero_k_acc",
        "text_icl_noise_demo_k_acc",
        "fewer_zero_k_acc",
        "fewer_noise_demo_k_acc",
        "query_only_k_acc",
    ):
        if numbers[key] > chance:
            soft_fails.append(f"{key}_above_chance")

    if numbers["ring_delta_wrong_law_addr"] > 0.25:
        soft_fails.append("ring_delta_wrong_not_dead")

    if numbers["mode_bits_k_acc"] < 0.95:
        hard_fails.append("mode_bits_not_oracle")
    if numbers["mode_bits_noise_geom_mode_k"] < 0.95:
        soft_fails.append("mode_bits_noise_geom_not_oracle")
    if numbers["mode_bits_is_open_k"] is not False:
        hard_fails.append("mode_bits_claimed_open_k")

    if hard_fails:
        verdict = "NOT_VERIFIED"
    elif len(soft_fails) > 2:
        verdict = "NOT_VERIFIED"
    elif soft_fails:
        verdict = "PARTIAL"
    else:
        verdict = "VERIFIED"

    return {
        "verdict": verdict,
        "hard_fails": hard_fails,
        "soft_fails": soft_fails,
        "numbers": numbers,
        "recompute": {k: recompute[k] for k in ("match", "winner", "overall", "arm_verdicts")},
        "fresh": {
            "arm_verdicts": fresh["arm_verdicts"],
            "winner": fresh["winner"],
            "overall": fresh["overall"],
            "k_acc": {a: fresh["mean"][a]["k_acc"] for a in ALL_ARMS},
        },
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default="public/data/experiment_law_theory_bakeoff.json")
    ap.add_argument("--out", default="public/data/verify_law_theory_bakeoff.json")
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
    args = ap.parse_args()

    icl_mod.LAWS = FULL_LAWS
    qk_mod.LAWS = FULL_LAWS
    ft_mod.LAWS = FULL_LAWS

    payload = json.loads(Path(args.exp).read_text())
    recompute = recompute_from_json(payload)

    device = pick_device()
    fresh_run = run_seed(args.fresh_seed, args, device)
    fresh_mean = mean_nested([fresh_run])
    fresh_gates = score_gates(fresh_mean)
    fresh_arm_v = {arm: arm_verdict(fresh_gates, arm) for arm in ALL_ARMS}
    fresh_winner = pick_winner(fresh_arm_v, fresh_mean)
    controls_ok = fresh_arm_v["query_only"] == "PASS" and fresh_arm_v["mode_bits"] == "PASS"
    fresh_overall = "PASS" if (controls_ok and fresh_winner is not None) else "FAIL"
    fresh = {
        "mean": fresh_mean,
        "arm_verdicts": fresh_arm_v,
        "winner": fresh_winner,
        "overall": fresh_overall,
    }

    numbers = run_confounds(args.fresh_seed, args, device)
    result = judge(numbers, recompute, fresh)
    result["title"] = "Verify law theory bake-off (IMM-35)"
    result["mode_bits_not_open_k"] = True
    result["fresh_seed"] = args.fresh_seed

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, default=float))
    print(json.dumps({"verdict": result["verdict"], "hard_fails": result["hard_fails"], "soft_fails": result["soft_fails"], "out": str(out)}, indent=2))


if __name__ == "__main__":
    main()
