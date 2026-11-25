#!/usr/bin/env python3
"""
Query-k / context-k method bake-off vs current best (text traj ICL) — IMM-34.

Claim
  Head-to-head compare query-k / context-k methods against the current best
  open method (text lattice trajectory ICL). Mode bits remain an oracle
  side-channel (NOT open-k).

Arms
  1 unlabeled_window   — unlabeled trajectory window → chooser (no y, no mode)
  2 task_mode_prefix   — demos + mix-train task/mode cue; eval cue=0 (honest)
  3 soft_mix_snap      — soft mix over L then snap (energy soft-L)
  4 text_traj_icl      — current best: text lattice traj demos → TrajDemoChooser
  5 query_only         — MLP(x)→k chance control
  6 mode_bits          — mode-bit oracle (is_open_k=false)

PRE-REGISTERED GATES (frozen at first committed run)
  --- text_traj_icl / task_mode_prefix (ICL-class; demos present) ---
  {arm}_k_acc / t1 / t4     >= 0.80 / 0.80 / 0.70
  {arm}_wrong_law_addr      <= 0.25
  {arm}_zero_k_acc          <= 0.35
  {arm}_shuffle_k_acc       <= 0.35
  --- unlabeled_window / soft_mix_snap (no labeled demos) ---
  {arm}_k_acc / t1 / t4     >= 0.50 / 0.50 / 0.40
  {arm}_wrong_law_addr      <= 0.25
  {arm}_zero_k_acc          <= 0.35
  {arm}_shuffle_k_acc       <= 0.35
  --- controls ---
  query_only_k_acc          <= 0.35
  mode_bits_k_acc           >= 0.95
  mode_bits_is_open_k       == False
  oracle_t1_addr            >= 0.90
  mu_sigma_frozen           true
  open_arms_mode_bits_banned_at_test == true

Winner
  Best open arm by k_acc among PASS open arms
  {unlabeled_window, task_mode_prefix, soft_mix_snap, text_traj_icl}.
  mode_bits PASS as control does NOT win open-k / does NOT close the hole.
"""

from __future__ import annotations

import argparse
import json
import time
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
from experiment_ft_vs_icl_text import (
    eval_icl_arm,
    make_text_traj_batch,
    populated_cs,
)
from experiment_icl_semantic_motion import (
    CondMiddle,
    ModeBitChooser,
    QueryOnlyChooser,
    TrajDemoChooser,
    acc,
    check_gate,
    gold_rollout,
    make_parent,
    path_with_k,
    pick_device,
    predict_mode,
    stuff_mode,
    train_clf,
    train_cond_middle,
    train_icl,
)
from experiment_open_english_walks_compare import (
    EmbMiddle,
    build_open_english_tokenizer,
    train_middle,
)
from experiment_query_only_k_levers import (
    UnlabeledCtxChooser,
    make_query_batch,
    make_unlabeled_windows,
    path_metrics as path_metrics_qk,
    path_metrics_soft,
    predict_unlabeled,
    soft_alpha_energy,
    train_unlabeled,
)

LAWS = ("plus1", "plus3", "mirror", "synonym_stay", "hypernym_move")
N_DEMOS = 4
CTX_LEN = 4

OPEN_ARMS = (
    "unlabeled_window",
    "task_mode_prefix",
    "soft_mix_snap",
    "text_traj_icl",
)
CONTROL_ARMS = ("query_only", "mode_bits")
ALL_ARMS = OPEN_ARMS + CONTROL_ARMS
CURRENT_BEST = "text_traj_icl"

# ICL-class arms (demos at test)
ICL_CLASS = ("text_traj_icl", "task_mode_prefix")
# No-demo open candidates
NODEMO_OPEN = ("unlabeled_window", "soft_mix_snap")

GATES = {
    "oracle_t1_addr": ("shared", "oracle_t1_addr", ">=", 0.90),
    "query_only_k_acc": ("query_only", "k_acc", "<=", 0.35),
    "mode_bits_k_acc": ("mode_bits", "k_acc", ">=", 0.95),
    # text_traj_icl
    "T_k_acc": ("text_traj_icl", "k_acc", ">=", 0.80),
    "T_t1_addr": ("text_traj_icl", "t1_addr", ">=", 0.80),
    "T_t4_addr": ("text_traj_icl", "t4_addr", ">=", 0.70),
    "T_wrong_law_addr": ("text_traj_icl", "wrong_law_addr", "<=", 0.25),
    "T_zero_k_acc": ("text_traj_icl", "zero_k_acc", "<=", 0.35),
    "T_shuffle_k_acc": ("text_traj_icl", "shuffle_k_acc", "<=", 0.35),
    # task_mode_prefix (honest cue=0)
    "P_k_acc": ("task_mode_prefix", "k_acc", ">=", 0.80),
    "P_t1_addr": ("task_mode_prefix", "t1_addr", ">=", 0.80),
    "P_t4_addr": ("task_mode_prefix", "t4_addr", ">=", 0.70),
    "P_wrong_law_addr": ("task_mode_prefix", "wrong_law_addr", "<=", 0.25),
    "P_zero_k_acc": ("task_mode_prefix", "zero_k_acc", "<=", 0.35),
    "P_shuffle_k_acc": ("task_mode_prefix", "shuffle_k_acc", "<=", 0.35),
    # unlabeled_window
    "U_k_acc": ("unlabeled_window", "k_acc", ">=", 0.50),
    "U_t1_addr": ("unlabeled_window", "t1_addr", ">=", 0.50),
    "U_t4_addr": ("unlabeled_window", "t4_addr", ">=", 0.40),
    "U_wrong_law_addr": ("unlabeled_window", "wrong_law_addr", "<=", 0.25),
    "U_zero_k_acc": ("unlabeled_window", "zero_k_acc", "<=", 0.35),
    "U_shuffle_k_acc": ("unlabeled_window", "shuffle_k_acc", "<=", 0.35),
    # soft_mix_snap
    "S_k_acc": ("soft_mix_snap", "k_acc", ">=", 0.50),
    "S_t1_addr": ("soft_mix_snap", "t1_addr", ">=", 0.50),
    "S_t4_addr": ("soft_mix_snap", "t4_addr", ">=", 0.40),
    "S_wrong_law_addr": ("soft_mix_snap", "wrong_law_addr", "<=", 0.25),
    "S_zero_k_acc": ("soft_mix_snap", "zero_k_acc", "<=", 0.35),
    "S_shuffle_k_acc": ("soft_mix_snap", "shuffle_k_acc", "<=", 0.35),
}


def run_seed(seed: int, args, device: torch.device) -> dict:
    rng = np.random.default_rng(seed)
    tok, _ = build_open_english_tokenizer(
        Path(args.words), args.n_vocab, args.n_cabinets, args.n_slots, args.d, seed
    )
    mu0, sig0 = tok.mu.copy(), tok.sigma.copy()
    parent = make_parent(tok.n_cabinets)
    n_duck = int(tok.n_cabinets * 0.75)
    ducks = np.arange(0, n_duck)
    train_slots = np.arange(0, max(1, tok.n_slots - 4))
    pop = populated_cs(tok, ducks, train_slots)
    n_laws = len(LAWS)

    # Shared query batches (no-demo arms + controls)
    qx_tr, qy_tr, law_tr, _ = make_query_batch(
        tok, ducks, train_slots, parent, args.n_train, rng
    )
    qx_e, qy_e, law_e, _ = make_query_batch(
        tok, ducks, train_slots, parent, args.n_eval, rng
    )

    # Unlabeled windows
    ctx_tr, uq_tr, ulaw_tr = make_unlabeled_windows(
        tok, ducks, train_slots, parent, args.n_train, CTX_LEN, rng
    )
    ctx_e, uq_e, ulaw_e = make_unlabeled_windows(
        tok, ducks, train_slots, parent, args.n_eval, CTX_LEN, rng
    )

    # Vector traj demos for task_mode_prefix (honest cue)
    dx_tr, dy_tr, dqx_tr, dlaw_tr, _ = make_demo_batch(
        tok, ducks, train_slots, parent, args.n_train, N_DEMOS, rng
    )
    dx_e, dy_e, dqx_e, dlaw_e, _ = make_demo_batch(
        tok, ducks, train_slots, parent, args.n_eval, N_DEMOS, rng
    )

    # Text traj demos for current-best ICL
    tdx_tr, tdy_tr, tqx_tr, ty_tr, tlaw_tr, _, _ = make_text_traj_batch(
        tok, pop, parent, args.n_train, N_DEMOS, rng
    )
    tdx_e, tdy_e, tqx_e, ty_e, tlaw_e, t_demo_txt, t_query_txt = make_text_traj_batch(
        tok, pop, parent, args.n_eval, N_DEMOS, rng
    )

    qx_zero = np.zeros_like(qx_e)
    qx_shuf = qx_e[rng.permutation(len(qx_e))].copy()
    ctx_zero = np.zeros_like(ctx_e)
    ctx_shuf = ctx_e[rng.permutation(len(ctx_e))].copy()
    uq_shuf = uq_e[rng.permutation(len(uq_e))].copy()

    _, a_g1 = gold_rollout(tok, parent, qx_e, law_e, 1)
    _, a_o = path_with_k(tok, parent, qx_e, law_e, 1)
    oracle_t1 = acc(a_o, a_g1)

    out: dict = {
        "shared": {
            "oracle_t1_addr": float(oracle_t1),
            "chance": 1.0 / n_laws,
            "mode_bits_banned_at_test_for_open_arms": True,
        },
    }

    # --- query_only ---
    torch.manual_seed(seed + 40)
    qo = QueryOnlyChooser(tok.d).to(device)
    train_clf(qo, qx_tr, law_tr, args.epochs_chooser, seed + 40, device)
    k_qo = predict_mode(qo, qx_e, device)
    m_qo = path_metrics_qk(tok, parent, qx_e, law_e, k_qo)
    m_qo["zero_k_acc"] = float((predict_mode(qo, qx_zero, device) == law_e).mean())
    m_qo["shuffle_k_acc"] = float((predict_mode(qo, qx_shuf, device) == law_e).mean())
    m_qo["mode_bits_at_test"] = False
    out["query_only"] = m_qo

    # --- mode_bits oracle ---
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
    k_mb = predict_mode(mode_net, stuff_mode(qx_e, law_e, n_laws), device)
    m_mb = path_metrics_qk(tok, parent, qx_e, law_e, k_mb)
    xs_z = qx_e.copy()
    xs_z[:, -n_laws:] = 0.0
    m_mb["zero_k_acc"] = float((predict_mode(mode_net, xs_z, device) == law_e).mean())
    geom_end = tok.d - n_laws
    qx_gshuf = qx_e.copy()
    qx_gshuf[:, :geom_end] = qx_e[rng.permutation(len(qx_e)), :geom_end]
    m_mb["shuffle_k_acc"] = float(
        (predict_mode(mode_net, stuff_mode(qx_gshuf, law_e, n_laws), device) == law_e).mean()
    )
    m_mb["is_open_k"] = False
    m_mb["oracle_channel"] = True
    m_mb["mode_bits_at_test"] = True
    out["mode_bits"] = m_mb

    # --- unlabeled_window ---
    torch.manual_seed(seed + 10)
    uctx = UnlabeledCtxChooser(tok.d).to(device)
    train_unlabeled(uctx, ctx_tr, uq_tr, ulaw_tr, args.epochs_chooser, seed + 10, device)
    k_u = predict_unlabeled(uctx, ctx_e, uq_e, device)
    m_u = path_metrics_qk(tok, parent, uq_e, ulaw_e, k_u)
    m_u["zero_k_acc"] = float(
        (predict_unlabeled(uctx, ctx_zero, np.zeros_like(uq_e), device) == ulaw_e).mean()
    )
    m_u["shuffle_k_acc"] = float(
        (predict_unlabeled(uctx, ctx_shuf, uq_shuf, device) == ulaw_e).mean()
    )
    m_u["mode_bits_at_test"] = False
    out["unlabeled_window"] = m_u

    # --- soft_mix_snap ---
    torch.manual_seed(seed + 30)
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

    m_s = path_metrics_soft(tok, parent, qx_e, law_e, alpha_energy)
    m_s["zero_k_acc"] = float((alpha_energy(qx_zero).argmax(1) == law_e).mean())
    m_s["shuffle_k_acc"] = float((alpha_energy(qx_shuf).argmax(1) == law_e).mean())
    m_s["mode_bits_at_test"] = False
    out["soft_mix_snap"] = m_s

    # --- task_mode_prefix (honest cue=0 at test) ---
    torch.manual_seed(seed + 20)
    prefix_chooser = OpenContextChooser(tok.d, use_cue=True).to(device)
    train_mix_chooser(
        prefix_chooser, dx_tr, dy_tr, dqx_tr, dlaw_tr, args.epochs_chooser, seed + 20, device
    )
    # honest: cue channel zeros at test
    k_p = predict_cue_icl(prefix_chooser, dx_e, dy_e, dqx_e, device, cue=None)
    m_p = path_metrics_qk(tok, parent, dqx_e, dlaw_e, k_p)
    m_p["zero_k_acc"] = float(
        (
            predict_cue_icl(
                prefix_chooser,
                np.zeros_like(dx_e),
                np.zeros_like(dy_e),
                np.zeros_like(dqx_e),
                device,
                cue=None,
            )
            == dlaw_e
        ).mean()
    )
    perm = rng.permutation(len(dx_e))
    m_p["shuffle_k_acc"] = float(
        (
            predict_cue_icl(
                prefix_chooser,
                dx_e[perm],
                dy_e[perm],
                dqx_e[rng.permutation(len(dqx_e))],
                device,
                cue=None,
            )
            == dlaw_e
        ).mean()
    )
    # honesty diagnostic: cue=0 ≡ explicit zero cue
    zero_cue = np.zeros((len(dqx_e), n_laws), dtype=np.float32)
    k_explicit_zero = predict_cue_icl(
        prefix_chooser, dx_e, dy_e, dqx_e, device, cue=zero_cue
    )
    m_p["cue0_none_equiv"] = float((k_p == k_explicit_zero).mean())
    m_p["honest_cue_at_test"] = True
    m_p["mode_bits_at_test"] = False
    out["task_mode_prefix"] = m_p

    # --- text_traj_icl (current best) ---
    torch.manual_seed(seed + 60)
    traj_chooser = TrajDemoChooser(tok.d).to(device)
    train_icl(traj_chooser, tdx_tr, tdy_tr, tqx_tr, tlaw_tr, args.epochs_chooser, seed + 60, device)
    mid = CondMiddle(tok.d, n_laws=n_laws).to(device)
    train_cond_middle(mid, tqx_tr, ty_tr, tlaw_tr, args.epochs_middle, seed + 61, device)
    m_t = eval_icl_arm(
        tok, parent, traj_chooser, mid, tdx_e, tdy_e, tqx_e, ty_e, tlaw_e, device, rng
    )
    out["text_traj_icl"] = m_t

    frozen = bool(np.allclose(tok.mu, mu0) and np.allclose(tok.sigma, sig0))
    out["mu_sigma_frozen"] = frozen
    out["n_laws"] = n_laws
    out["n_populated_cs"] = int(len(pop))
    out["seed"] = int(seed)
    # keep a couple readable text demos for the verdict
    if seed == 0:
        from experiment_ft_vs_icl_text import pick_concrete_examples

        out["text_examples"] = pick_concrete_examples(t_demo_txt, t_query_txt, tlaw_e, n=2)
    return out


def mean_nested(runs):
    keys = ("shared",) + ALL_ARMS
    mean = {k: {} for k in keys}
    for k in keys:
        metric_keys = [
            mk
            for mk in runs[0][k].keys()
            if isinstance(runs[0][k][mk], (int, float, bool, np.floating, np.integer, np.bool_))
        ]
        for mk in metric_keys:
            vals = [r[k][mk] for r in runs]
            if isinstance(vals[0], (bool, np.bool_)):
                mean[k][mk] = bool(all(vals))
            else:
                mean[k][mk] = float(np.mean(vals))
    mean["mu_sigma_frozen"] = all(r["mu_sigma_frozen"] for r in runs)
    return mean


def score_gates(mean: dict) -> dict:
    gates = {}
    for name, (arm, key, op, thr) in GATES.items():
        val = float(mean[arm][key])
        gates[name] = {"value": val, "op": op, "thr": thr, "pass": check_gate(op, val, thr)}
    gates["mu_sigma_frozen"] = {
        "value": float(mean["mu_sigma_frozen"]),
        "op": "==",
        "thr": 1.0,
        "pass": bool(mean["mu_sigma_frozen"]),
    }
    gates["mode_bits_not_open_k"] = {
        "value": 0.0 if mean["mode_bits"].get("is_open_k", False) else 1.0,
        "op": "==",
        "thr": 1.0,
        "pass": not bool(mean["mode_bits"].get("is_open_k", True)),
    }
    gates["open_arms_mode_bits_banned"] = {
        "value": 1.0
        if all(not mean[a].get("mode_bits_at_test", True) for a in OPEN_ARMS)
        else 0.0,
        "op": "==",
        "thr": 1.0,
        "pass": all(not mean[a].get("mode_bits_at_test", True) for a in OPEN_ARMS),
    }
    return gates


def arm_verdict(gates: dict, arm: str) -> str:
    shared = ("oracle_t1_addr", "mu_sigma_frozen", "open_arms_mode_bits_banned")
    if arm == "query_only":
        needed = ["query_only_k_acc", "oracle_t1_addr", "mu_sigma_frozen"]
    elif arm == "mode_bits":
        needed = ["mode_bits_k_acc", "mode_bits_not_open_k", "oracle_t1_addr", "mu_sigma_frozen"]
    elif arm == "text_traj_icl":
        needed = [n for n in gates if n.startswith("T_")] + list(shared)
    elif arm == "task_mode_prefix":
        needed = [n for n in gates if n.startswith("P_")] + list(shared)
    elif arm == "unlabeled_window":
        needed = [n for n in gates if n.startswith("U_")] + list(shared)
    elif arm == "soft_mix_snap":
        needed = [n for n in gates if n.startswith("S_")] + list(shared)
    else:
        raise ValueError(arm)
    return "PASS" if all(gates[n]["pass"] for n in needed) else "FAIL"


def pick_winner(arm_v: dict, mean: dict):
    passed = [(arm, mean[arm]["k_acc"]) for arm in OPEN_ARMS if arm_v[arm] == "PASS"]
    if not passed:
        return None
    return max(passed, key=lambda x: x[1])[0]


def write_results_md(path: Path, payload: dict) -> None:
    mean = payload["mean"]
    arm_v = payload["arm_verdicts"]
    lines = [
        "# Query-k / context-k method bake-off (IMM-34)",
        "",
        f"**Overall: `{payload['overall']}`.** Winner: **{payload['winner']}**. "
        f"Adversarial verify: see `verify_query_k_method_bakeoff.py`. "
        f"Mode bits not open-k.",
        "",
        f"Current best baseline: **`{CURRENT_BEST}`**. "
        f"Beats current best (open): **{payload.get('beats_current_best')}**.",
        "",
        "## Winner table",
        "",
        "| Arm | Role | Verdict | k_acc | t1 | t4 | wrong_law | zero_k | shuffle_k |",
        "|-----|------|:-------:|------:|---:|---:|----------:|-------:|----------:|",
    ]
    roles = {
        "unlabeled_window": "unlabeled traj window",
        "task_mode_prefix": "honest cue=0 (+ demos)",
        "soft_mix_snap": "soft mix over L → snap",
        "text_traj_icl": "current best (text traj ICL)",
        "query_only": "chance control",
        "mode_bits": "oracle (NOT open-k)",
    }
    for arm in ALL_ARMS:
        m = mean[arm]
        star = "**" if arm == payload["winner"] else ""
        lines.append(
            f"| {star}{arm}{star} | {roles[arm]} | {arm_v[arm]} | "
            f"{m['k_acc']:.3f} | {m['t1_addr']:.3f} | {m['t4_addr']:.3f} | "
            f"{m.get('wrong_law_addr', float('nan')):.3f} | "
            f"{m.get('zero_k_acc', float('nan')):.3f} | "
            f"{m.get('shuffle_k_acc', float('nan')):.3f} |"
        )
    lines += [
        "",
        f"Shared: oracle_t1={mean['shared']['oracle_t1_addr']:.3f}; "
        f"μ/σ frozen={mean['mu_sigma_frozen']}; chance≈{mean['shared']['chance']:.2f}; "
        f"open arms mode_bits_at_test=false; mode_bits.is_open_k="
        f"{mean['mode_bits'].get('is_open_k', False)}.",
        "",
        "## Gates (pre-registered)",
        "ICL-class (text_traj_icl, task_mode_prefix): k/t1/t4 ≥0.80/0.80/0.70; "
        "wrong≤0.25; zero/shuffle ≤0.35.",
        "No-demo open (unlabeled_window, soft_mix_snap): k/t1/t4 ≥0.50/0.50/0.40; traps ≤0.35/0.25.",
        "Controls: query_only_k≤0.35; mode_bits_k≥0.95 + is_open_k=false.",
        "",
        "## Reading",
        payload["reading"],
        "",
        "## Reproduce",
        "```bash",
        "PYTHONPATH=python python python/experiment_query_k_method_bakeoff.py",
        "PYTHONPATH=python python python/verify_query_k_method_bakeoff.py",
        "```",
        "",
        "## Artifacts",
        "- `public/data/experiment_query_k_method_bakeoff.json`",
        "- `public/data/verify_query_k_method_bakeoff.json`",
        "- `python/experiment_query_k_method_bakeoff.py`",
        "- `python/verify_query_k_method_bakeoff.py`",
        "",
    ]
    path.write_text("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--words", default="/tmp/words_alpha.txt")
    ap.add_argument("--n-vocab", type=int, default=10000)
    ap.add_argument("--n-cabinets", type=int, default=256)
    ap.add_argument("--n-slots", type=int, default=16)
    ap.add_argument("--d", type=int, default=64)
    ap.add_argument("--n-train", type=int, default=2000)
    ap.add_argument("--n-eval", type=int, default=512)
    ap.add_argument("--epochs-chooser", type=int, default=25)
    ap.add_argument("--epochs-middle", type=int, default=20)
    ap.add_argument("--n-seeds", type=int, default=2)
    ap.add_argument("--out", default="public/data/experiment_query_k_method_bakeoff.json")
    ap.add_argument("--results-md", default="RESULTS_QUERY_K_METHOD_BAKEOFF.md")
    args = ap.parse_args()

    # Prefer frequency lexicon when present (matches prior IMM runs).
    if Path("/tmp/words_20k.txt").exists() and args.words == "/tmp/words_alpha.txt":
        # build_open_english_tokenizer prefers /tmp/words_20k.txt internally
        pass

    device = pick_device()
    t0 = time.time()
    runs = [run_seed(s, args, device) for s in range(args.n_seeds)]
    mean = mean_nested(runs)
    gates = score_gates(mean)
    arm_v = {arm: arm_verdict(gates, arm) for arm in ALL_ARMS}
    winner = pick_winner(arm_v, mean)
    controls_ok = arm_v["query_only"] == "PASS" and arm_v["mode_bits"] == "PASS"
    # Overall PASS if current best holds OR any open method beats it while controls hold.
    overall = "PASS" if (controls_ok and winner is not None) else "FAIL"
    best_k = mean[CURRENT_BEST]["k_acc"]
    beats = False
    if winner and winner != CURRENT_BEST and arm_v[CURRENT_BEST] == "PASS":
        beats = mean[winner]["k_acc"] > best_k + 1e-9
    elif winner and winner != CURRENT_BEST and arm_v[CURRENT_BEST] != "PASS":
        beats = True

    if winner == CURRENT_BEST:
        reading = (
            f"**`{CURRENT_BEST}` remains the open winner** "
            f"(k_acc={mean[CURRENT_BEST]['k_acc']:.3f}). "
            f"unlabeled_window k={mean['unlabeled_window']['k_acc']:.3f} "
            f"({arm_v['unlabeled_window']}); "
            f"soft_mix_snap k={mean['soft_mix_snap']['k_acc']:.3f} "
            f"({arm_v['soft_mix_snap']}); "
            f"task_mode_prefix (honest cue) k={mean['task_mode_prefix']['k_acc']:.3f} "
            f"({arm_v['task_mode_prefix']}). "
            "Mode bits are oracle (not open-k). Query-only stays ~chance. "
            "No-demo query-k / unlabeled context still do not beat text traj ICL."
        )
    elif winner is None:
        reading = (
            "No open arm PASS. Controls may still hold. "
            "Query-k / context-k methods failed their gates; current best also failed."
        )
    else:
        reading = (
            f"**`{winner}` beats current best `{CURRENT_BEST}`** on open gates "
            f"(k={mean[winner]['k_acc']:.3f} vs {best_k:.3f}). "
            "Mode bits remain oracle, not an open-k win."
        )

    payload = {
        "title": "Query-k / context-k method bake-off vs text traj ICL (IMM-34)",
        "claim": (
            "Head-to-head bake-off of unlabeled window, task/mode prefix (honest cue), "
            "soft mix→snap, text traj ICL, query-only, and mode-bits oracle. "
            "Mode bits are NOT open-k. Winner is best PASS open arm by k_acc."
        ),
        "device": str(device),
        "laws": list(LAWS),
        "n_demos": N_DEMOS,
        "ctx_len": CTX_LEN,
        "current_best": CURRENT_BEST,
        "open_arms": list(OPEN_ARMS),
        "control_arms": list(CONTROL_ARMS),
        "pre_registered_gates": {k: list(v) for k, v in GATES.items()},
        "runs": runs,
        "mean": mean,
        "gates": gates,
        "arm_verdicts": arm_v,
        "winner": winner,
        "beats_current_best": bool(beats),
        "overall": overall,
        "hole_closed_query_only": False,  # query-only open-k hole separate
        "reading": reading,
        "wall_sec": time.time() - t0,
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, default=float))
    write_results_md(Path(args.results_md), payload)
    print(
        json.dumps(
            {
                "overall": overall,
                "winner": winner,
                "beats_current_best": beats,
                "arm_verdicts": arm_v,
                "k_acc": {a: mean[a]["k_acc"] for a in ALL_ARMS},
                "wall_sec": payload["wall_sec"],
                "out": str(out_path),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
