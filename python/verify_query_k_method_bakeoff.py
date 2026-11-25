#!/usr/bin/env python3
"""
Adversarial verify of query-k / context-k method bake-off (IMM-34).

1) Recompute gates from saved JSON (judgment match).
2) Fresh seed full run (arm verdicts; text_traj_icl expected PASS).
3) Confound / trap attacks:
   - unlabeled_window: zero/shuffle → ~chance
   - soft_mix_snap: zero/shuffle → ~chance; wrong-law dies
   - task_mode_prefix: cue=0 honesty (none≡zero); zero demos → chance
   - text_traj_icl: zero/noise demos → chance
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

from experiment_chooser_cue_ablations import (
    OpenContextChooser,
    make_demo_batch,
    train_mix_chooser,
)
from experiment_chooser_cue_ablations import predict_icl as predict_cue_icl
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
from experiment_open_english_walks_compare import (
    EmbMiddle,
    build_open_english_tokenizer,
    train_middle,
)
from experiment_query_k_method_bakeoff import (
    ALL_ARMS,
    CURRENT_BEST,
    LAWS,
    N_DEMOS,
    OPEN_ARMS,
    arm_verdict,
    mean_nested,
    pick_winner,
    run_seed,
    score_gates,
)
from experiment_query_only_k_levers import (
    UnlabeledCtxChooser,
    make_query_batch,
    make_unlabeled_windows,
    predict_unlabeled,
    soft_alpha_energy,
    train_unlabeled,
)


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
    dx_tr, dy_tr, dqx_tr, dlaw_tr, _ = make_demo_batch(
        tok, ducks, train_slots, parent, args.n_train, N_DEMOS, rng
    )
    dx_e, dy_e, dqx_e, dlaw_e, _ = make_demo_batch(
        tok, ducks, train_slots, parent, args.n_eval, N_DEMOS, rng
    )
    tdx_tr, tdy_tr, tqx_tr, _ty_tr, tlaw_tr, _, _ = make_text_traj_batch(
        tok, pop, parent, args.n_train, N_DEMOS, rng
    )
    tdx_e, tdy_e, tqx_e, _ty_e, tlaw_e, _, _ = make_text_traj_batch(
        tok, pop, parent, args.n_eval, N_DEMOS, rng
    )

    numbers: dict = {}
    hard_fails: list[str] = []
    soft_fails: list[str] = []

    # query_only chance
    torch.manual_seed(seed + 40)
    qo = QueryOnlyChooser(tok.d).to(device)
    train_clf(qo, qx_tr, law_tr, args.epochs_chooser, seed + 40, device)
    qo_k = float((predict_mode(qo, qx_e, device) == law_e).mean())
    numbers["query_only_k_acc"] = qo_k
    if qo_k > 0.35:
        hard_fails.append("query_only_not_chance")

    # mode_bits oracle leak
    torch.manual_seed(seed + 50)
    mode_net = ModeBitChooser(tok.d).to(device)
    train_clf(
        mode_net, stuff_mode(qx_tr, law_tr, n_laws), law_tr, args.epochs_chooser, seed + 50, device
    )
    mb_k = float(
        (predict_mode(mode_net, stuff_mode(qx_e, law_e, n_laws), device) == law_e).mean()
    )
    numbers["mode_bits_k_acc"] = mb_k
    # noise geom + mode kept
    noise = rng.normal(0, 1, size=qx_e.shape).astype(np.float32)
    noise /= np.linalg.norm(noise, axis=1, keepdims=True) + 1e-8
    mb_noise = float(
        (predict_mode(mode_net, stuff_mode(noise, law_e, n_laws), device) == law_e).mean()
    )
    numbers["mode_bits_noise_geom_mode_k"] = mb_noise
    if mb_k < 0.95:
        hard_fails.append("mode_bits_k_low")
    if mb_noise < 0.90:
        hard_fails.append("mode_bits_not_oracle_on_noise_geom")
    numbers["mode_bits_is_open_k"] = False

    # unlabeled zero/shuffle
    torch.manual_seed(seed + 10)
    uctx = UnlabeledCtxChooser(tok.d).to(device)
    train_unlabeled(uctx, ctx_tr, uq_tr, ulaw_tr, args.epochs_chooser, seed + 10, device)
    u_k = float((predict_unlabeled(uctx, ctx_e, uq_e, device) == ulaw_e).mean())
    u_zero = float(
        (
            predict_unlabeled(uctx, np.zeros_like(ctx_e), np.zeros_like(uq_e), device) == ulaw_e
        ).mean()
    )
    u_shuf = float(
        (
            predict_unlabeled(
                uctx,
                ctx_e[rng.permutation(len(ctx_e))],
                uq_e[rng.permutation(len(uq_e))],
                device,
            )
            == ulaw_e
        ).mean()
    )
    numbers["unlabeled_k_acc"] = u_k
    numbers["unlabeled_zero_k_acc"] = u_zero
    numbers["unlabeled_shuffle_k_acc"] = u_shuf
    if u_zero > 0.35 or u_shuf > 0.35:
        hard_fails.append("unlabeled_traps_not_chance")

    # soft_mix zero/shuffle
    torch.manual_seed(seed + 30)
    mid_s = EmbMiddle(tok.d, hidden=256).to(device)
    train_middle(mid_s, qx_tr, qy_tr, args.epochs_middle, seed + 30, device)
    opt = torch.optim.AdamW(mid_s.parameters(), lr=1e-3)
    g = torch.Generator().manual_seed(seed + 31)
    xt, yt, lt = torch.tensor(qx_tr), torch.tensor(qy_tr), torch.tensor(law_tr, dtype=torch.long)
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

    s_k = float((alpha_energy(qx_e).argmax(1) == law_e).mean())
    s_zero = float((alpha_energy(np.zeros_like(qx_e)).argmax(1) == law_e).mean())
    s_shuf = float((alpha_energy(qx_e[rng.permutation(len(qx_e))]).argmax(1) == law_e).mean())
    numbers["soft_mix_k_acc"] = s_k
    numbers["soft_mix_zero_k_acc"] = s_zero
    numbers["soft_mix_shuffle_k_acc"] = s_shuf
    if s_zero > 0.35 or s_shuf > 0.35:
        hard_fails.append("soft_mix_traps_not_chance")

    # task_mode_prefix honesty
    torch.manual_seed(seed + 20)
    prefix = OpenContextChooser(tok.d, use_cue=True).to(device)
    train_mix_chooser(prefix, dx_tr, dy_tr, dqx_tr, dlaw_tr, args.epochs_chooser, seed + 20, device)
    k_none = predict_cue_icl(prefix, dx_e, dy_e, dqx_e, device, cue=None)
    k_zero = predict_cue_icl(
        prefix, dx_e, dy_e, dqx_e, device, cue=np.zeros((len(dqx_e), n_laws), np.float32)
    )
    equiv = float((k_none == k_zero).mean())
    p_k = float((k_none == dlaw_e).mean())
    p_zd = float(
        (
            predict_cue_icl(
                prefix,
                np.zeros_like(dx_e),
                np.zeros_like(dy_e),
                np.zeros_like(dqx_e),
                device,
                cue=None,
            )
            == dlaw_e
        ).mean()
    )
    numbers["prefix_k_acc"] = p_k
    numbers["prefix_cue0_none_equiv"] = equiv
    numbers["prefix_zero_demo_k_acc"] = p_zd
    if equiv < 0.99:
        hard_fails.append("prefix_cue0_not_honest")
    if p_zd > 0.35:
        hard_fails.append("prefix_zero_demo_not_chance")

    # text_traj_icl traps
    torch.manual_seed(seed + 60)
    traj = TrajDemoChooser(tok.d).to(device)
    train_icl(traj, tdx_tr, tdy_tr, tqx_tr, tlaw_tr, args.epochs_chooser, seed + 60, device)
    t_k = float((predict_icl(traj, tdx_e, tdy_e, tqx_e, device) == tlaw_e).mean())
    t_zero = float(
        (
            predict_icl(traj, np.zeros_like(tdx_e), np.zeros_like(tdy_e), np.zeros_like(tqx_e), device)
            == tlaw_e
        ).mean()
    )
    dy_noise = rng.normal(0, 1, size=tdy_e.shape).astype(np.float32)
    dy_noise /= np.linalg.norm(dy_noise, axis=-1, keepdims=True) + 1e-8
    t_noise = float((predict_icl(traj, tdx_e, dy_noise, tqx_e, device) == tlaw_e).mean())
    numbers["text_traj_icl_k_acc"] = t_k
    numbers["text_traj_icl_zero_k_acc"] = t_zero
    numbers["text_traj_icl_noise_demo_k_acc"] = t_noise
    if t_k < 0.70:
        soft_fails.append("text_traj_icl_k_soft_low_on_attack_seed")
    if t_zero > 0.35 or t_noise > 0.35:
        hard_fails.append("text_traj_icl_traps_not_chance")

    return {
        "numbers": numbers,
        "hard_fails": hard_fails,
        "soft_fails": soft_fails,
        "ok": len(hard_fails) == 0,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--experiment", default="public/data/experiment_query_k_method_bakeoff.json")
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
    ap.add_argument("--out", default="public/data/verify_query_k_method_bakeoff.json")
    args = ap.parse_args()

    payload = json.loads(Path(args.experiment).read_text())
    recomputed = recompute_from_json(payload)

    device = pick_device()
    fresh = run_seed(args.fresh_seed, args, device)
    fresh_mean = mean_nested([fresh])
    fresh_gates = score_gates(fresh_mean)
    fresh_arm_v = {arm: arm_verdict(fresh_gates, arm) for arm in ALL_ARMS}
    fresh_winner = pick_winner(fresh_arm_v, fresh_mean)
    fresh_controls = fresh_arm_v["query_only"] == "PASS" and fresh_arm_v["mode_bits"] == "PASS"
    fresh_ok = bool(
        fresh_controls
        and fresh_arm_v[CURRENT_BEST] == "PASS"
        and fresh_winner is not None
    )

    confounds = run_confounds(args.attack_seed, args, device)

    if not recomputed["match"]:
        verdict = "NOT_VERIFIED"
    elif not fresh_ok or not confounds["ok"]:
        verdict = "NOT_VERIFIED"
    elif confounds["soft_fails"]:
        verdict = "PARTIAL" if len(confounds["soft_fails"]) <= 2 else "NOT_VERIFIED"
    else:
        verdict = "VERIFIED"

    out = {
        "title": "Verify query-k / context-k method bake-off (IMM-34)",
        "verdict": verdict,
        "recompute": recomputed,
        "fresh_seed": {
            "seed": args.fresh_seed,
            "arm_verdicts": fresh_arm_v,
            "winner": fresh_winner,
            "k_acc": {a: fresh_mean[a]["k_acc"] for a in ALL_ARMS},
            "text_traj_icl_k_acc": fresh_mean[CURRENT_BEST]["k_acc"],
            "ok": fresh_ok,
        },
        "adversarial": {
            "attack_seed": args.attack_seed,
            **confounds,
        },
        "mode_bits_not_open_k": True,
        "open_arms": list(OPEN_ARMS),
        "current_best": CURRENT_BEST,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2, default=float))
    print(json.dumps({"verdict": verdict, "out": args.out, "fresh_ok": fresh_ok, "confound_ok": confounds["ok"], "recompute_match": recomputed["match"]}, indent=2))


if __name__ == "__main__":
    main()
