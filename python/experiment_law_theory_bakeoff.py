#!/usr/bin/env python3
"""
Law theory bake-off (IMM-35).

Claim
  Compare alternatives to the full discrete law bank + text traj ICL:
    (1) fewer typed laws (stay / ±1 / mirror / hypernym)
    (2) soft mix over L then snap
    (3) ring delta then snap
  Mode bits banned at test for open arms (oracle control only).

Arms
  1 fewer_typed_laws       — text traj ICL on FEWER bank
                             (synonym_stay, plus1, mirror, hypernym_move)
                             drops plus3; ±1 = unit ring step (plus1)
  2 soft_mix_snap          — soft mix over FULL discrete L rebuilds → lattice snap
  3 ring_delta_snap        — predict (Δs, cab_mode) then snap; no discrete k emit
  4 discrete_bank_text_icl — FULL bank + text traj ICL (baseline / current best)
  5 query_only             — MLP(x)→k chance control (FULL bank)
  6 mode_bits              — mode-bit oracle (is_open_k=false)

PRE-REGISTERED GATES (frozen at first committed run)
  --- discrete_bank_text_icl / fewer_typed_laws (ICL-class) ---
  {arm}_k_acc / t1 / t4     >= 0.80 / 0.80 / 0.70
  {arm}_wrong_law_addr      <= 0.25
  {arm}_zero_k_acc          <= 0.35
  {arm}_shuffle_k_acc       <= 0.35
  --- soft_mix_snap / ring_delta_snap (no typed-k demos) ---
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
  {fewer_typed_laws, soft_mix_snap, ring_delta_snap, discrete_bank_text_icl}.
  mode_bits PASS as control does NOT win open theory / does NOT close holes.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

import experiment_ft_vs_icl_text as ft_mod
import experiment_icl_semantic_motion as icl_mod
import experiment_query_only_k_levers as qk_mod
from experiment_ft_vs_icl_text import make_text_traj_batch, populated_cs
from experiment_icl_semantic_motion import (
    CondMiddle,
    ModeBitChooser,
    QueryOnlyChooser,
    TrajDemoChooser,
    acc,
    check_gate,
    encode_cs,
    gold_rollout,
    make_parent,
    path_metrics,
    path_with_k,
    pick_device,
    predict_icl,
    predict_middle,
    predict_mode,
    rebuild_tok,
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
    addr_of,
    make_query_batch,
    path_metrics as path_metrics_qk,
    path_metrics_soft,
    soft_alpha_energy,
)

FULL_LAWS = ("plus1", "plus3", "mirror", "synonym_stay", "hypernym_move")
# Fewer typed laws: stay / ±1 / mirror / hypernym (4 vs FULL's 5; ±1 = unit ring step plus1; drop plus3)
FEWER_LAWS = ("synonym_stay", "plus1", "mirror", "hypernym_move")
N_DEMOS = 4

OPEN_ARMS = (
    "fewer_typed_laws",
    "soft_mix_snap",
    "ring_delta_snap",
    "discrete_bank_text_icl",
)
CONTROL_ARMS = ("query_only", "mode_bits")
ALL_ARMS = OPEN_ARMS + CONTROL_ARMS
BASELINE = "discrete_bank_text_icl"
ICL_CLASS = ("discrete_bank_text_icl", "fewer_typed_laws")
NODEMO_OPEN = ("soft_mix_snap", "ring_delta_snap")

GATES = {
    "oracle_t1_addr": ("shared", "oracle_t1_addr", ">=", 0.90),
    "query_only_k_acc": ("query_only", "k_acc", "<=", 0.35),
    "mode_bits_k_acc": ("mode_bits", "k_acc", ">=", 0.95),
    "D_k_acc": ("discrete_bank_text_icl", "k_acc", ">=", 0.80),
    "D_t1_addr": ("discrete_bank_text_icl", "t1_addr", ">=", 0.80),
    "D_t4_addr": ("discrete_bank_text_icl", "t4_addr", ">=", 0.70),
    "D_wrong_law_addr": ("discrete_bank_text_icl", "wrong_law_addr", "<=", 0.25),
    "D_zero_k_acc": ("discrete_bank_text_icl", "zero_k_acc", "<=", 0.35),
    "D_shuffle_k_acc": ("discrete_bank_text_icl", "shuffle_k_acc", "<=", 0.35),
    "F_k_acc": ("fewer_typed_laws", "k_acc", ">=", 0.80),
    "F_t1_addr": ("fewer_typed_laws", "t1_addr", ">=", 0.80),
    "F_t4_addr": ("fewer_typed_laws", "t4_addr", ">=", 0.70),
    "F_wrong_law_addr": ("fewer_typed_laws", "wrong_law_addr", "<=", 0.25),
    "F_zero_k_acc": ("fewer_typed_laws", "zero_k_acc", "<=", 0.35),
    "F_shuffle_k_acc": ("fewer_typed_laws", "shuffle_k_acc", "<=", 0.35),
    "S_k_acc": ("soft_mix_snap", "k_acc", ">=", 0.50),
    "S_t1_addr": ("soft_mix_snap", "t1_addr", ">=", 0.50),
    "S_t4_addr": ("soft_mix_snap", "t4_addr", ">=", 0.40),
    "S_wrong_law_addr": ("soft_mix_snap", "wrong_law_addr", "<=", 0.25),
    "S_zero_k_acc": ("soft_mix_snap", "zero_k_acc", "<=", 0.35),
    "S_shuffle_k_acc": ("soft_mix_snap", "shuffle_k_acc", "<=", 0.35),
    "R_k_acc": ("ring_delta_snap", "k_acc", ">=", 0.50),
    "R_t1_addr": ("ring_delta_snap", "t1_addr", ">=", 0.50),
    "R_t4_addr": ("ring_delta_snap", "t4_addr", ">=", 0.40),
    "R_wrong_law_addr": ("ring_delta_snap", "wrong_law_addr", "<=", 0.25),
    "R_zero_k_acc": ("ring_delta_snap", "zero_k_acc", "<=", 0.35),
    "R_shuffle_k_acc": ("ring_delta_snap", "shuffle_k_acc", "<=", 0.35),
}


@contextlib.contextmanager
def laws_ctx(laws: tuple[str, ...]):
    """Temporarily patch module-level LAWS used by shared helpers."""
    saved = {
        "icl": icl_mod.LAWS,
        "qk": qk_mod.LAWS,
        "ft": ft_mod.LAWS,
    }
    icl_mod.LAWS = laws
    qk_mod.LAWS = laws
    ft_mod.LAWS = laws
    try:
        yield
    finally:
        icl_mod.LAWS = saved["icl"]
        qk_mod.LAWS = saved["qk"]
        ft_mod.LAWS = saved["ft"]


def law_to_delta_cab(name: str, s: int, n_slots: int) -> tuple[int, int]:
    """Map typed law → (ring Δs mod S, cab_mode 0=stay/1=parent)."""
    if name == "plus1":
        return 1, 0
    if name == "minus1":
        return (n_slots - 1) % n_slots, 0
    if name == "plus3":
        return 3, 0
    if name == "mirror":
        return (n_slots - 2 * int(s)) % n_slots, 0
    if name == "synonym_stay":
        return 0, 0
    if name == "hypernym_move":
        return 0, 1
    raise ValueError(name)


def apply_ring_delta(c, s, delta, cab_mode, parent, n_slots):
    c = np.asarray(c, dtype=np.int64)
    s = np.asarray(s, dtype=np.int64)
    delta = np.asarray(delta, dtype=np.int64)
    cab_mode = np.asarray(cab_mode, dtype=np.int64)
    s2 = (s + delta) % n_slots
    c2 = np.where(cab_mode == 1, parent[c], c)
    return c2.astype(np.int64), s2.astype(np.int64)


class RingDeltaNet(nn.Module):
    """Predict slot ring delta + cab mode; snap replaces typed-k emit."""

    def __init__(self, d: int, n_slots: int, hidden: int = 256):
        super().__init__()
        self.n_slots = n_slots
        self.backbone = nn.Sequential(
            nn.Linear(d, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
        )
        self.delta_head = nn.Linear(hidden, n_slots)
        self.cab_head = nn.Linear(hidden, 2)

    def forward(self, x):
        h = self.backbone(x)
        return self.delta_head(h), self.cab_head(h)


def train_ring_delta(model, x, delta, cab, epochs, seed, device):
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    g = torch.Generator().manual_seed(seed)
    xt = torch.tensor(x)
    dt = torch.tensor(delta, dtype=torch.long)
    ct = torch.tensor(cab, dtype=torch.long)
    model.train()
    for _ in range(epochs):
        for xb, db, cb in DataLoader(
            TensorDataset(xt, dt, ct), batch_size=128, shuffle=True, generator=g
        ):
            xb, db, cb = xb.to(device), db.to(device), cb.to(device)
            d_logits, c_logits = model(xb)
            loss = F.cross_entropy(d_logits, db) + F.cross_entropy(c_logits, cb)
            opt.zero_grad()
            loss.backward()
            opt.step()


@torch.no_grad()
def predict_ring_delta(model, x, device):
    model.eval()
    d_logits, c_logits = model(torch.tensor(x, device=device))
    delta = d_logits.argmax(-1).cpu().numpy().astype(np.int64)
    cab = c_logits.argmax(-1).cpu().numpy().astype(np.int64)
    return delta, cab


def k_from_delta_cab(tok, parent, x, delta, cab_mode, laws: tuple[str, ...]):
    """Recover discrete k by matching snapped address to each typed law rebuild."""
    _, c, s = encode_cs(tok, x)
    c2, s2 = apply_ring_delta(c, s, delta, cab_mode, parent, tok.n_slots)
    pred = addr_of(c2, s2, tok.n_slots)
    n = len(x)
    scores = np.zeros((n, len(laws)), dtype=np.float32)
    for li, name in enumerate(laws):
        cp, sp = qk_mod.apply_law(c, s, name, parent, tok.n_slots)
        gold = addr_of(cp, sp, tok.n_slots)
        scores[:, li] = (pred == gold).astype(np.float32)
    return scores.argmax(axis=1).astype(np.int64)


def path_ring_delta(tok, parent, x0, delta0, cab0, T, model, device):
    """Roll T steps: each step predict (δ,cab) from current x, snap, rebuild."""
    x = x0.copy()
    a = None
    for t in range(T):
        if t == 0:
            delta, cab = delta0, cab0
        else:
            delta, cab = predict_ring_delta(model, x, device)
        _, c, s = encode_cs(tok, x)
        c2, s2 = apply_ring_delta(c, s, delta, cab, parent, tok.n_slots)
        a = addr_of(c2, s2, tok.n_slots)
        x = rebuild_tok(tok, c2, s2)
    return x, a


def path_metrics_ring(tok, parent, x0, law_e, delta, cab, model, device, laws):
    with laws_ctx(laws):
        _, a_g1 = gold_rollout(tok, parent, x0, law_e, 1)
        _, a_g4 = gold_rollout(tok, parent, x0, law_e, 4)
    _, a_p1 = path_ring_delta(tok, parent, x0, delta, cab, 1, model, device)
    _, a_p4 = path_ring_delta(tok, parent, x0, delta, cab, 4, model, device)
    k_pred = k_from_delta_cab(tok, parent, x0, delta, cab, laws)
    # wrong: flip cab mode or add +1 to delta
    wrong_delta = (delta + 1) % tok.n_slots
    wrong_cab = 1 - cab
    _, a_w1 = path_ring_delta(tok, parent, x0, wrong_delta, wrong_cab, 1, model, device)
    return {
        "k_acc": float((k_pred == law_e).mean()),
        "t1_addr": acc(a_p1, a_g1),
        "t4_addr": acc(a_p4, a_g4),
        "wrong_law_addr": acc(a_w1, a_g1),
        "delta_acc": float(
            (
                np.array(
                    [
                        law_to_delta_cab(laws[int(li)], int(s), tok.n_slots)[0]
                        for li, s in zip(law_e, encode_cs(tok, x0)[2])
                    ]
                )
                == delta
            ).mean()
        ),
        "cab_acc": float(
            (
                np.array(
                    [
                        law_to_delta_cab(laws[int(li)], int(s), tok.n_slots)[1]
                        for li, s in zip(law_e, encode_cs(tok, x0)[2])
                    ]
                )
                == cab
            ).mean()
        ),
    }


def gold_delta_cab(tok, laws_ids, laws, x):
    _, c, s = encode_cs(tok, x)
    delta = np.zeros(len(x), dtype=np.int64)
    cab = np.zeros(len(x), dtype=np.int64)
    for i, li in enumerate(laws_ids):
        d, cm = law_to_delta_cab(laws[int(li)], int(s[i]), tok.n_slots)
        delta[i] = d
        cab[i] = cm
    return delta, cab


def eval_text_icl(tok, parent, chooser, middle, dx, dy, qx, y_gold, law_e, device, rng, n_laws: int):
    """Like eval_icl_arm but passes n_laws at call-time (defaults bind at import)."""
    k_pred = predict_icl(chooser, dx, dy, qx, device)
    y_mid = predict_middle(middle, qx, k_pred, device, n_laws=n_laws)
    m = path_metrics(tok, parent, qx, law_e, k_pred, y_gold, y_mid)
    m["zero_k_acc"] = float(
        (
            predict_icl(chooser, np.zeros_like(dx), np.zeros_like(dy), np.zeros_like(qx), device)
            == law_e
        ).mean()
    )
    perm = rng.permutation(len(dx))
    m["shuffle_k_acc"] = float(
        (
            predict_icl(chooser, dx[perm], dy[perm], qx[rng.permutation(len(qx))], device) == law_e
        ).mean()
    )
    dy_noise = rng.normal(0, 1, size=dy.shape).astype(np.float32)
    dy_noise /= np.linalg.norm(dy_noise, axis=-1, keepdims=True) + 1e-8
    m["noise_demo_k_acc"] = float((predict_icl(chooser, dx, dy_noise, qx, device) == law_e).mean())
    m["mode_bits_at_test"] = False
    return m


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
        tdx_e, tdy_e, tqx_e, ty_e, tlaw_e, t_demo_txt, t_query_txt = make_text_traj_batch(
            tok, pop, parent, args.n_eval, N_DEMOS, rng
        )

    qx_zero = np.zeros_like(qx_e)
    qx_shuf = qx_e[rng.permutation(len(qx_e))].copy()

    with laws_ctx(FULL_LAWS):
        _, a_g1 = gold_rollout(tok, parent, qx_e, law_e, 1)
        _, a_o = path_with_k(tok, parent, qx_e, law_e, 1)
        oracle_t1 = acc(a_o, a_g1)

    out: dict = {
        "shared": {
            "oracle_t1_addr": float(oracle_t1),
            "chance_full": 1.0 / n_full,
            "chance_fewer": 1.0 / len(FEWER_LAWS),
            "mode_bits_banned_at_test_for_open_arms": True,
            "full_laws": list(FULL_LAWS),
            "fewer_laws": list(FEWER_LAWS),
        },
    }

    # --- query_only (FULL) ---
    with laws_ctx(FULL_LAWS):
        torch.manual_seed(seed + 40)
        qo = QueryOnlyChooser(tok.d, n_laws=n_full).to(device)
        train_clf(qo, qx_tr, law_tr, args.epochs_chooser, seed + 40, device)
        k_qo = predict_mode(qo, qx_e, device)
        m_qo = path_metrics_qk(tok, parent, qx_e, law_e, k_qo)
        m_qo["zero_k_acc"] = float((predict_mode(qo, qx_zero, device) == law_e).mean())
        m_qo["shuffle_k_acc"] = float((predict_mode(qo, qx_shuf, device) == law_e).mean())
        m_qo["mode_bits_at_test"] = False
        out["query_only"] = m_qo

    # --- mode_bits oracle (FULL) ---
    with laws_ctx(FULL_LAWS):
        torch.manual_seed(seed + 50)
        mode_net = ModeBitChooser(tok.d, n_laws=n_full).to(device)
        train_clf(
            mode_net,
            stuff_mode(qx_tr, law_tr, n_full),
            law_tr,
            args.epochs_chooser,
            seed + 50,
            device,
        )
        k_mb = predict_mode(mode_net, stuff_mode(qx_e, law_e, n_full), device)
        m_mb = path_metrics_qk(tok, parent, qx_e, law_e, k_mb)
        xs_z = qx_e.copy()
        xs_z[:, -n_full:] = 0.0
        m_mb["zero_k_acc"] = float((predict_mode(mode_net, xs_z, device) == law_e).mean())
        geom_end = tok.d - n_full
        qx_gshuf = qx_e.copy()
        qx_gshuf[:, :geom_end] = qx_e[rng.permutation(len(qx_e)), :geom_end]
        m_mb["shuffle_k_acc"] = float(
            (
                predict_mode(mode_net, stuff_mode(qx_gshuf, law_e, n_full), device) == law_e
            ).mean()
        )
        m_mb["is_open_k"] = False
        m_mb["oracle_channel"] = True
        m_mb["mode_bits_at_test"] = True
        out["mode_bits"] = m_mb

    # --- soft_mix_snap (FULL bank soft L → snap) ---
    with laws_ctx(FULL_LAWS):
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

    # --- ring_delta_snap ---
    with laws_ctx(FULL_LAWS):
        torch.manual_seed(seed + 70)
        d_tr, c_tr = gold_delta_cab(tok, law_tr, FULL_LAWS, qx_tr)
        d_e, c_e = gold_delta_cab(tok, law_e, FULL_LAWS, qx_e)
        ring = RingDeltaNet(tok.d, tok.n_slots).to(device)
        train_ring_delta(ring, qx_tr, d_tr, c_tr, args.epochs_chooser, seed + 70, device)
        d_hat, c_hat = predict_ring_delta(ring, qx_e, device)
        m_r = path_metrics_ring(
            tok, parent, qx_e, law_e, d_hat, c_hat, ring, device, FULL_LAWS
        )
        d_z, c_z = predict_ring_delta(ring, qx_zero, device)
        m_r["zero_k_acc"] = float(
            (k_from_delta_cab(tok, parent, qx_e, d_z, c_z, FULL_LAWS) == law_e).mean()
        )
        d_sh, c_sh = predict_ring_delta(ring, qx_shuf, device)
        m_r["shuffle_k_acc"] = float(
            (k_from_delta_cab(tok, parent, qx_e, d_sh, c_sh, FULL_LAWS) == law_e).mean()
        )
        m_r["mode_bits_at_test"] = False
        out["ring_delta_snap"] = m_r

    # --- discrete_bank_text_icl (FULL baseline) ---
    with laws_ctx(FULL_LAWS):
        torch.manual_seed(seed + 60)
        traj_chooser = TrajDemoChooser(tok.d, n_laws=n_full).to(device)
        train_icl(
            traj_chooser, tdx_tr, tdy_tr, tqx_tr, tlaw_tr, args.epochs_chooser, seed + 60, device
        )
        mid = CondMiddle(tok.d, n_laws=n_full).to(device)
        train_cond_middle(
            mid, tqx_tr, ty_tr, tlaw_tr, args.epochs_middle, seed + 61, device, n_laws=n_full
        )
        m_t = eval_text_icl(
            tok,
            parent,
            traj_chooser,
            mid,
            tdx_e,
            tdy_e,
            tqx_e,
            ty_e,
            tlaw_e,
            device,
            rng,
            n_laws=n_full,
        )
        out["discrete_bank_text_icl"] = m_t

    # --- fewer_typed_laws (text traj ICL on FEWER bank) ---
    with laws_ctx(FEWER_LAWS):
        fdx_tr, fdy_tr, fqx_tr, fy_tr, flaw_tr, _, _ = make_text_traj_batch(
            tok, pop, parent, args.n_train, N_DEMOS, rng
        )
        fdx_e, fdy_e, fqx_e, fy_e, flaw_e, f_demo_txt, f_query_txt = make_text_traj_batch(
            tok, pop, parent, args.n_eval, N_DEMOS, rng
        )
        torch.manual_seed(seed + 80)
        n_few = len(FEWER_LAWS)
        few_chooser = TrajDemoChooser(tok.d, n_laws=n_few).to(device)
        train_icl(
            few_chooser, fdx_tr, fdy_tr, fqx_tr, flaw_tr, args.epochs_chooser, seed + 80, device
        )
        mid_f = CondMiddle(tok.d, n_laws=n_few).to(device)
        train_cond_middle(
            mid_f, fqx_tr, fy_tr, flaw_tr, args.epochs_middle, seed + 81, device, n_laws=n_few
        )
        m_f = eval_text_icl(
            tok,
            parent,
            few_chooser,
            mid_f,
            fdx_e,
            fdy_e,
            fqx_e,
            fy_e,
            flaw_e,
            device,
            rng,
            n_laws=n_few,
        )
        m_f["n_laws"] = n_few
        m_f["laws"] = list(FEWER_LAWS)
        out["fewer_typed_laws"] = m_f

    frozen = bool(np.allclose(tok.mu, mu0) and np.allclose(tok.sigma, sig0))
    out["mu_sigma_frozen"] = frozen
    out["n_laws_full"] = n_full
    out["n_laws_fewer"] = len(FEWER_LAWS)
    out["n_populated_cs"] = int(len(pop))
    out["seed"] = int(seed)
    if seed == 0:
        from experiment_ft_vs_icl_text import pick_concrete_examples

        with laws_ctx(FULL_LAWS):
            out["text_examples_full"] = pick_concrete_examples(
                t_demo_txt, t_query_txt, tlaw_e, n=2
            )
        with laws_ctx(FEWER_LAWS):
            out["text_examples_fewer"] = pick_concrete_examples(
                f_demo_txt, f_query_txt, flaw_e, n=2
            )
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
            vals = [r[k][mk] for r in runs if mk in r[k]]
            if not vals:
                continue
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
    gates["open_arms_mode_bits_banned"] = {
        "value": 1.0
        if all(not mean[a].get("mode_bits_at_test", True) for a in OPEN_ARMS)
        else 0.0,
        "op": "==",
        "thr": 1.0,
        "pass": all(not mean[a].get("mode_bits_at_test", True) for a in OPEN_ARMS),
    }
    gates["mode_bits_is_open_k"] = {
        "value": 0.0 if mean["mode_bits"].get("is_open_k") is False else 1.0,
        "op": "==",
        "thr": 0.0,
        "pass": mean["mode_bits"].get("is_open_k") is False,
    }
    return gates


def arm_verdict(gates: dict, arm: str) -> str:
    shared = ("oracle_t1_addr", "mu_sigma_frozen", "open_arms_mode_bits_banned")
    if arm == "discrete_bank_text_icl":
        needed = [n for n in gates if n.startswith("D_")] + list(shared)
    elif arm == "fewer_typed_laws":
        needed = [n for n in gates if n.startswith("F_")] + list(shared)
    elif arm == "soft_mix_snap":
        needed = [n for n in gates if n.startswith("S_")] + list(shared)
    elif arm == "ring_delta_snap":
        needed = [n for n in gates if n.startswith("R_")] + list(shared)
    elif arm == "query_only":
        needed = ["query_only_k_acc"] + list(shared)
    elif arm == "mode_bits":
        needed = ["mode_bits_k_acc", "mode_bits_is_open_k"] + list(shared)
    else:
        needed = list(shared)
    return "PASS" if all(gates[n]["pass"] for n in needed if n in gates) else "FAIL"


def pick_winner(arm_v: dict, mean: dict):
    cands = [a for a in OPEN_ARMS if arm_v.get(a) == "PASS"]
    if not cands:
        return None
    return max(cands, key=lambda a: mean[a]["k_acc"])


def write_results_md(path: Path, payload: dict) -> None:
    mean = payload["mean"]
    arm_v = payload["arm_verdicts"]
    lines = [
        "# Law theory bake-off (IMM-35)",
        "",
        f"**Overall: `{payload['overall']}`.** Winner: **{payload['winner']}**. "
        f"Baseline `{BASELINE}`: `{arm_v[BASELINE]}`. "
        f"Verify target: adversarial `VERIFIED`.",
        "",
        "Mode bits banned at test for open arms. Alternatives: fewer typed laws, "
        "soft mix→snap, ring delta→snap vs discrete bank + text traj ICL.",
        "",
        "## Winner table",
        "",
        "| Arm | Role | Verdict | k_acc | t1 | t4 | wrong_law | zero_k | shuffle_k |",
        "|-----|------|:-------:|------:|---:|---:|----------:|-------:|----------:|",
    ]
    roles = {
        "fewer_typed_laws": "stay/±1/mirror/hypernym + text ICL",
        "soft_mix_snap": "soft mix over L → snap",
        "ring_delta_snap": "ring Δ then snap",
        "discrete_bank_text_icl": "FULL discrete bank + text traj ICL",
        "query_only": "chance control",
        "mode_bits": "oracle (`is_open_k=false`)",
    }
    for arm in ALL_ARMS:
        m = mean[arm]
        mark = "**" if arm == payload["winner"] else ""
        lines.append(
            f"| {mark}{arm}{mark} | {roles[arm]} | {arm_v[arm]} | "
            f"{m['k_acc']:.3f} | {m['t1_addr']:.3f} | {m['t4_addr']:.3f} | "
            f"{m['wrong_law_addr']:.3f} | {m['zero_k_acc']:.3f} | {m['shuffle_k_acc']:.3f} |"
        )
    lines += [
        "",
        f"Shared: oracle_t1={mean['shared']['oracle_t1_addr']:.3f}; "
        f"μ/σ frozen={mean['mu_sigma_frozen']}; "
        f"chance_full≈{mean['shared']['chance_full']:.2f}; "
        f"chance_fewer≈{mean['shared']['chance_fewer']:.2f}.",
        "",
        "## Reading",
        "",
        payload["reading"],
        "",
        "## Artifacts",
        "- `public/data/experiment_law_theory_bakeoff.json`",
        "- `public/data/verify_law_theory_bakeoff.json`",
        "- `python/experiment_law_theory_bakeoff.py`",
        "- `python/verify_law_theory_bakeoff.py`",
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
    ap.add_argument("--out", default="public/data/experiment_law_theory_bakeoff.json")
    ap.add_argument("--results-md", default="RESULTS_LAW_THEORY_BAKEOFF.md")
    args = ap.parse_args()

    device = pick_device()
    t0 = time.time()
    # Ensure baseline module LAWS start at FULL
    icl_mod.LAWS = FULL_LAWS
    qk_mod.LAWS = FULL_LAWS
    ft_mod.LAWS = FULL_LAWS

    runs = [run_seed(s, args, device) for s in range(args.n_seeds)]
    mean = mean_nested(runs)
    gates = score_gates(mean)
    arm_v = {arm: arm_verdict(gates, arm) for arm in ALL_ARMS}
    winner = pick_winner(arm_v, mean)
    controls_ok = arm_v["query_only"] == "PASS" and arm_v["mode_bits"] == "PASS"
    overall = "PASS" if (controls_ok and winner is not None) else "FAIL"
    base_k = mean[BASELINE]["k_acc"]
    beats = False
    if winner and winner != BASELINE and arm_v[BASELINE] == "PASS":
        beats = mean[winner]["k_acc"] > base_k + 1e-9
    elif winner and winner != BASELINE and arm_v[BASELINE] != "PASS":
        beats = True

    if winner == BASELINE:
        reading = (
            f"**`{BASELINE}` remains the open winner** "
            f"(k_acc={mean[BASELINE]['k_acc']:.3f}). "
            f"fewer_typed_laws k={mean['fewer_typed_laws']['k_acc']:.3f} "
            f"({arm_v['fewer_typed_laws']}); "
            f"soft_mix_snap k={mean['soft_mix_snap']['k_acc']:.3f} "
            f"({arm_v['soft_mix_snap']}); "
            f"ring_delta_snap k={mean['ring_delta_snap']['k_acc']:.3f} "
            f"({arm_v['ring_delta_snap']}). "
            "Soft/delta snap do not displace typed discrete bank + text traj ICL. "
            "Mode bits are oracle (not open-k)."
        )
    elif winner is None:
        reading = (
            "No open arm PASS. Controls may still hold. "
            "Law-theory alternatives failed their gates; discrete bank baseline also failed."
        )
    else:
        reading = (
            f"**`{winner}` beats baseline `{BASELINE}`** on open gates "
            f"(k={mean[winner]['k_acc']:.3f} vs {base_k:.3f}). "
            "Mode bits remain oracle, not an open-k win."
        )

    payload = {
        "title": "Law theory bake-off — fewer / soft / delta vs discrete bank text ICL (IMM-35)",
        "claim": (
            "Bake-off of fewer typed laws (stay/±1/mirror/hypernym), soft mix→snap, "
            "ring delta→snap vs discrete FULL bank + text traj ICL. "
            "Mode bits are NOT open-k. Winner is best PASS open arm by k_acc."
        ),
        "device": str(device),
        "full_laws": list(FULL_LAWS),
        "fewer_laws": list(FEWER_LAWS),
        "n_demos": N_DEMOS,
        "baseline": BASELINE,
        "open_arms": list(OPEN_ARMS),
        "control_arms": list(CONTROL_ARMS),
        "pre_registered_gates": {k: list(v) for k, v in GATES.items()},
        "runs": runs,
        "mean": mean,
        "gates": gates,
        "arm_verdicts": arm_v,
        "winner": winner,
        "beats_baseline": bool(beats),
        "overall": overall,
        "mode_bits_not_open_k": True,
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
                "beats_baseline": beats,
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
