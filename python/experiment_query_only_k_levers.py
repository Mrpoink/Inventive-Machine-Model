#!/usr/bin/env python3
"""
Query-only law-k levers (IMM-22).

Hole
  Infer law index k without labeled (x→y) demos and without a mode-bit oracle.

Arms
  1 unlabeled_ctx   — unlabeled trajectory window → chooser (no y labels, no mode bits)
  2 mix_residual    — mix-train EmbMiddle on residual dynamics → hard k / soft L
  3 soft_ring_mix   — soft mix over L (ring deltas) then snap; not single index emit
  4 query_only      — MLP(x)→k baseline (expect ~chance ≈ 1/|LAWS|)
  5 mode_bits       — mode-bit oracle control (expect ≈1.0; NOT open-k)

Adversarial traps (per open arm / shared)
  zero_x / shuffle_x / wrong_law path collapse; mode_bits flagged oracle_channel.

PRE-REGISTERED GATES (do not edit after first committed run)
  --- open-k candidate arms (unlabeled_ctx, mix_residual, soft_ring_mix) ---
  {arm}_k_acc              >= 0.50
  {arm}_t1_addr            >= 0.50
  {arm}_t4_addr            >= 0.40
  {arm}_wrong_law_addr     <= 0.25
  {arm}_zero_k_acc         <= 0.35
  {arm}_shuffle_k_acc      <= 0.35
  --- controls ---
  query_only_k_acc         <= 0.35
  mode_bits_k_acc          >= 0.95
  mode_bits_is_open_k      == False   (oracle channel; not counted as open-k win)
  oracle_t1_addr           >= 0.90
  mu_sigma_frozen          true

Overall
  Winner = best open-k PASS arm by k_acc among {1,2,3}; else NONE.
  mode_bits PASS as control does not close the hole.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from experiment_open_english_walks_compare import (
    EmbMiddle,
    build_open_english_tokenizer,
    train_middle,
)

LAWS = ("plus1", "plus3", "mirror", "synonym_stay", "hypernym_move")
OPEN_ARMS = ("unlabeled_ctx", "mix_residual", "soft_ring_mix")
CONTROL_ARMS = ("query_only", "mode_bits")
ALL_ARMS = OPEN_ARMS + CONTROL_ARMS
CTX_LEN = 4  # unlabeled window length (x0..x{CTX_LEN-1} under shared law)

# --- PRE-REGISTERED GATES (frozen at first commit) ---------------------------
GATES = {
    "oracle_t1_addr": ("shared", "oracle_t1_addr", ">=", 0.90),
    "query_only_k_acc": ("query_only", "k_acc", "<=", 0.35),
    "mode_bits_k_acc": ("mode_bits", "k_acc", ">=", 0.95),
    "U_k_acc": ("unlabeled_ctx", "k_acc", ">=", 0.50),
    "U_t1_addr": ("unlabeled_ctx", "t1_addr", ">=", 0.50),
    "U_t4_addr": ("unlabeled_ctx", "t4_addr", ">=", 0.40),
    "U_wrong_law_addr": ("unlabeled_ctx", "wrong_law_addr", "<=", 0.25),
    "U_zero_k_acc": ("unlabeled_ctx", "zero_k_acc", "<=", 0.35),
    "U_shuffle_k_acc": ("unlabeled_ctx", "shuffle_k_acc", "<=", 0.35),
    "M_k_acc": ("mix_residual", "k_acc", ">=", 0.50),
    "M_t1_addr": ("mix_residual", "t1_addr", ">=", 0.50),
    "M_t4_addr": ("mix_residual", "t4_addr", ">=", 0.40),
    "M_wrong_law_addr": ("mix_residual", "wrong_law_addr", "<=", 0.25),
    "M_zero_k_acc": ("mix_residual", "zero_k_acc", "<=", 0.35),
    "M_shuffle_k_acc": ("mix_residual", "shuffle_k_acc", "<=", 0.35),
    "S_k_acc": ("soft_ring_mix", "k_acc", ">=", 0.50),
    "S_t1_addr": ("soft_ring_mix", "t1_addr", ">=", 0.50),
    "S_t4_addr": ("soft_ring_mix", "t4_addr", ">=", 0.40),
    "S_wrong_law_addr": ("soft_ring_mix", "wrong_law_addr", "<=", 0.25),
    "S_zero_k_acc": ("soft_ring_mix", "zero_k_acc", "<=", 0.35),
    "S_shuffle_k_acc": ("soft_ring_mix", "shuffle_k_acc", "<=", 0.35),
}


def check_gate(op: str, val: float, thr: float) -> bool:
    if op == ">=":
        return val >= thr
    if op == "<=":
        return val <= thr
    raise ValueError(op)


def pick_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def make_parent(n_cab: int) -> np.ndarray:
    p = np.arange(n_cab, dtype=np.int64)
    p[1::2] = p[1::2] - 1
    return p


def apply_law(c, s, kind, parent, n_slots):
    c = np.asarray(c, dtype=np.int64)
    s = np.asarray(s, dtype=np.int64)
    if kind == "plus1":
        return c, (s + 1) % n_slots
    if kind == "minus1":
        return c, (s - 1) % n_slots
    if kind == "plus3":
        return c, (s + 3) % n_slots
    if kind == "mirror":
        return c, (n_slots - s) % n_slots
    if kind == "synonym_stay":
        return c, s
    if kind == "hypernym_move":
        return parent[c], s
    raise ValueError(kind)


def addr_of(c, s, n_slots):
    return (np.asarray(c, dtype=np.int64) * n_slots + np.asarray(s, dtype=np.int64)).astype(
        np.int64
    )


def rebuild_tok(tok, c, s):
    return tok.compose(addr_of(c, s, tok.n_slots), add_noise=False).astype(np.float32)


def encode_cs(tok, x):
    a = tok.encode_vec(x, method="factorized")
    c = a // tok.n_slots
    s = a % tok.n_slots
    return a.astype(np.int64), c.astype(np.int64), s.astype(np.int64)


def acc(a, b) -> float:
    return float((np.asarray(a) == np.asarray(b)).mean())


def sample_addrs(tok, cabs, slots, n, rng):
    c = rng.choice(np.asarray(cabs, dtype=np.int64), size=n)
    s = rng.choice(np.asarray(slots, dtype=np.int64), size=n)
    a = addr_of(c, s, tok.n_slots)
    x = tok.compose(a, add_noise=True, rng=rng).astype(np.float32)
    return x, c, s, a


def apply_rebuild(tok, parent, x, law_id, law_force=None):
    law = np.asarray(law_force if law_force is not None else law_id, dtype=np.int64)
    _, c, s = encode_cs(tok, x)
    c_out = np.empty_like(c)
    s_out = np.empty_like(s)
    for i, li in enumerate(law):
        co, so = apply_law(c[i : i + 1], s[i : i + 1], LAWS[int(li)], parent, tok.n_slots)
        c_out[i] = int(np.asarray(co).reshape(-1)[0])
        s_out[i] = int(np.asarray(so).reshape(-1)[0])
    y = rebuild_tok(tok, c_out, s_out)
    return y, addr_of(c_out, s_out, tok.n_slots), c_out, s_out, law


def gold_rollout(tok, parent, x0, law_id, T):
    x = x0
    a = None
    for _ in range(T):
        x, a, _, _, _ = apply_rebuild(tok, parent, x, law_id)
    return x, a


def path_with_k(tok, parent, x0, k_arr, T):
    x = x0.copy()
    a = None
    for _ in range(T):
        x, a, _, _, _ = apply_rebuild(tok, parent, x, k_arr)
    return x, a


def one_hot_k(laws: np.ndarray, n_laws: int) -> np.ndarray:
    oh = np.zeros((len(laws), n_laws), dtype=np.float32)
    oh[np.arange(len(laws)), laws.astype(np.int64)] = 1.0
    return oh


def stuff_mode(x: np.ndarray, laws: np.ndarray, n_laws: int) -> np.ndarray:
    out = x.copy()
    out[:, -n_laws:] = 0.0
    out[np.arange(len(laws)), -n_laws + laws.astype(np.int64)] = 1.0
    return out


def make_query_batch(tok, cabs, slots, parent, n, rng):
    """Independent (x, law) queries — law is scoring label only."""
    laws = rng.integers(0, len(LAWS), size=n)
    x = np.zeros((n, tok.d), dtype=np.float32)
    y = np.zeros((n, tok.d), dtype=np.float32)
    gold_addr = np.zeros(n, dtype=np.int64)
    for i, li in enumerate(laws):
        qx, qc, qs, _ = sample_addrs(tok, cabs, slots, 1, rng)
        x[i] = qx[0]
        cp, sp = apply_law(qc, qs, LAWS[int(li)], parent, tok.n_slots)
        y[i] = rebuild_tok(tok, cp, sp)[0]
        gold_addr[i] = int(cp[0] * tok.n_slots + sp[0])
    return x, y, laws.astype(np.int64), gold_addr


def make_unlabeled_windows(tok, cabs, slots, parent, n, m, rng):
    """
    Unlabeled trajectory windows under a shared latent law.
    ctx[i, t] = x_t after t applications of law; no y labels, no mode bits.
    Query = x_m (next state to continue from); gold law for scoring only.
    """
    laws = rng.integers(0, len(LAWS), size=n)
    ctx = np.zeros((n, m, tok.d), dtype=np.float32)
    query = np.zeros((n, tok.d), dtype=np.float32)
    for i, li in enumerate(laws):
        name = LAWS[int(li)]
        x, c, s, _ = sample_addrs(tok, cabs, slots, 1, rng)
        cur_x, cur_c, cur_s = x[0], int(c[0]), int(s[0])
        for t in range(m):
            ctx[i, t] = cur_x
            cp, sp = apply_law(
                np.array([cur_c]), np.array([cur_s]), name, parent, tok.n_slots
            )
            cur_c, cur_s = int(cp[0]), int(sp[0])
            cur_x = rebuild_tok(tok, np.array([cur_c]), np.array([cur_s]))[0]
        query[i] = cur_x
    return ctx, query, laws.astype(np.int64)


def rebuild_all_laws(tok, parent, x):
    """For each law k, rebuild(law_k(x)). Shape (n, K, d)."""
    n = len(x)
    out = np.zeros((n, len(LAWS), tok.d), dtype=np.float32)
    addrs = np.zeros((n, len(LAWS)), dtype=np.int64)
    for li, name in enumerate(LAWS):
        _, c, s = encode_cs(tok, x)
        cp, sp = apply_law(c, s, name, parent, tok.n_slots)
        out[:, li] = rebuild_tok(tok, cp, sp)
        addrs[:, li] = addr_of(cp, sp, tok.n_slots)
    return out, addrs


def soft_ring_step(tok, parent, x, alpha):
    """
    Soft mix over law rebuilds then snap to lattice.
    alpha: (n, K) mixture weights (rows sum ~1).
    Returns snapped x', addr, hard k=argmax(alpha).
    """
    bank, addrs = rebuild_all_laws(tok, parent, x)
    # soft point in ambient space
    y_soft = (bank * alpha[:, :, None]).sum(axis=1).astype(np.float32)
    a_hat = tok.encode_vec(y_soft, method="factorized").astype(np.int64)
    c = a_hat // tok.n_slots
    s = a_hat % tok.n_slots
    y_snap = rebuild_tok(tok, c, s)
    k_hard = alpha.argmax(axis=1).astype(np.int64)
    return y_snap, a_hat, k_hard


def path_soft_mix(tok, parent, x0, alpha_fn, T):
    """Roll T steps with soft mix+snap; alpha_fn(x)->(n,K)."""
    x = x0.copy()
    a = None
    ks = []
    for _ in range(T):
        alpha = alpha_fn(x)
        x, a, k = soft_ring_step(tok, parent, x, alpha)
        ks.append(k)
    return x, a, ks


class QueryOnlyChooser(nn.Module):
    def __init__(self, d: int, n_laws: int = len(LAWS)):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, 128), nn.GELU(), nn.Linear(128, n_laws))

    def forward(self, x):
        return self.net(x)


class ModeBitChooser(nn.Module):
    def __init__(self, d: int, n_laws: int = len(LAWS)):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, 128), nn.GELU(), nn.Linear(128, n_laws))

    def forward(self, x):
        return self.net(x)


class UnlabeledCtxChooser(nn.Module):
    """Chooser over unlabeled trajectory window + query (no y, no mode)."""

    def __init__(self, d: int, n_laws: int = len(LAWS), hidden: int = 128):
        super().__init__()
        self.tok = nn.Sequential(nn.Linear(d, hidden), nn.GELU())
        self.query = nn.Sequential(nn.Linear(d, hidden), nn.GELU())
        self.head = nn.Linear(hidden * 2, n_laws)

    def forward(self, ctx, query):
        # ctx: (B, M, d)
        h = self.tok(ctx).mean(dim=1)
        q = self.query(query)
        return self.head(torch.cat((h, q), dim=-1))


class ResidualLawHead(nn.Module):
    """Map residual / middle features → soft law logits."""

    def __init__(self, d: int, n_laws: int = len(LAWS)):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d * 2, 128), nn.GELU(), nn.Linear(128, 128), nn.GELU(), nn.Linear(128, n_laws)
        )

    def forward(self, x, yhat):
        return self.net(torch.cat((x, yhat - x), dim=-1))


def train_clf(model, x, y, epochs, seed, device, lr=1e-3, bs=128):
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    g = torch.Generator().manual_seed(seed)
    xt, yt = torch.tensor(x), torch.tensor(y, dtype=torch.long)
    model.train()
    for _ in range(epochs):
        for xb, yb in DataLoader(TensorDataset(xt, yt), batch_size=bs, shuffle=True, generator=g):
            xb, yb = xb.to(device), yb.to(device)
            loss = F.cross_entropy(model(xb), yb)
            opt.zero_grad()
            loss.backward()
            opt.step()


def train_unlabeled(model, ctx, query, laws, epochs, seed, device):
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    g = torch.Generator().manual_seed(seed)
    tctx = torch.tensor(ctx)
    tq = torch.tensor(query)
    tl = torch.tensor(laws, dtype=torch.long)
    model.train()
    for _ in range(epochs):
        for a, q, y in DataLoader(
            TensorDataset(tctx, tq, tl), batch_size=128, shuffle=True, generator=g
        ):
            a, q, y = a.to(device), q.to(device), y.to(device)
            loss = F.cross_entropy(model(a, q), y)
            opt.zero_grad()
            loss.backward()
            opt.step()


def train_mix_residual(middle, head, x, y, laws, epochs, seed, device, gold_frac=0.5):
    """
    Mix-train: middle toward gold y OR soft-mix rebuild from current soft L;
    residual head CE → gold k. Detach soft path so head learns residual dynamics.
    """
    opt = torch.optim.AdamW(list(middle.parameters()) + list(head.parameters()), lr=1e-3)
    g = torch.Generator().manual_seed(seed)
    xt = torch.tensor(x)
    yt = torch.tensor(y)
    lt = torch.tensor(laws, dtype=torch.long)
    # precompute rebuild bank for soft targets (numpy→torch per batch)
    middle.train()
    head.train()
    for _ in range(epochs):
        for xb, yb, lb in DataLoader(
            TensorDataset(xt, yt, lt), batch_size=128, shuffle=True, generator=g
        ):
            xb, yb, lb = xb.to(device), yb.to(device), lb.to(device)
            yhat = middle(xb)
            logits = head(xb, yhat.detach())
            # Mix-train middle: gold y vs detached self-pred (residual dynamics)
            use_gold = (torch.rand(xb.shape[0], device=device) < gold_frac).float().unsqueeze(-1)
            tgt = use_gold * yb + (1.0 - use_gold) * yhat.detach()
            loss_mid = F.mse_loss(yhat, tgt)
            loss_ce = F.cross_entropy(logits, lb)
            loss = loss_mid + loss_ce
            opt.zero_grad()
            loss.backward()
            opt.step()


@torch.no_grad()
def predict_mode(model, x, device):
    model.eval()
    return model(torch.tensor(x, device=device)).argmax(-1).cpu().numpy().astype(np.int64)


@torch.no_grad()
def predict_unlabeled(model, ctx, query, device):
    model.eval()
    logits = model(torch.tensor(ctx, device=device), torch.tensor(query, device=device))
    return logits.argmax(-1).cpu().numpy().astype(np.int64)


@torch.no_grad()
def soft_alpha_from_residual(middle, head, x, device):
    middle.eval()
    head.eval()
    xt = torch.tensor(x, device=device)
    yhat = middle(xt)
    logits = head(xt, yhat)
    return F.softmax(logits, dim=-1).cpu().numpy().astype(np.float32)


@torch.no_grad()
def soft_alpha_energy(middle, tok, parent, x, device):
    """Soft L from cos(middle(x), rebuild_k(x))."""
    middle.eval()
    yhat = middle(torch.tensor(x, device=device)).cpu().numpy().astype(np.float32)
    bank, _ = rebuild_all_laws(tok, parent, x)
    # cos sims
    yh = yhat / (np.linalg.norm(yhat, axis=1, keepdims=True) + 1e-8)
    bk = bank / (np.linalg.norm(bank, axis=2, keepdims=True) + 1e-8)
    cos = (bk * yh[:, None, :]).sum(axis=2)
    # temperature softmax
    cos = cos - cos.max(axis=1, keepdims=True)
    e = np.exp(cos * 8.0)
    return (e / (e.sum(axis=1, keepdims=True) + 1e-8)).astype(np.float32)


def path_metrics(tok, parent, x0, law_e, k_pred):
    _, a_g1 = gold_rollout(tok, parent, x0, law_e, 1)
    _, a_g4 = gold_rollout(tok, parent, x0, law_e, 4)
    _, a_p1 = path_with_k(tok, parent, x0, k_pred, 1)
    _, a_p4 = path_with_k(tok, parent, x0, k_pred, 4)
    wrong = (k_pred + 1 + np.arange(len(k_pred)) % (len(LAWS) - 1)) % len(LAWS)
    wrong = np.where(wrong == law_e, (wrong + 1) % len(LAWS), wrong)
    _, a_w1 = path_with_k(tok, parent, x0, wrong, 1)
    return {
        "k_acc": float((k_pred == law_e).mean()),
        "t1_addr": acc(a_p1, a_g1),
        "t4_addr": acc(a_p4, a_g4),
        "wrong_law_addr": acc(a_w1, a_g1),
    }


def path_metrics_soft(tok, parent, x0, law_e, alpha_fn):
    _, a_g1 = gold_rollout(tok, parent, x0, law_e, 1)
    _, a_g4 = gold_rollout(tok, parent, x0, law_e, 4)
    _, a_p1, ks1 = path_soft_mix(tok, parent, x0, alpha_fn, 1)
    _, a_p4, ks4 = path_soft_mix(tok, parent, x0, alpha_fn, 4)
    k0 = ks1[0]
    wrong = (k0 + 1) % len(LAWS)
    wrong = np.where(wrong == law_e, (wrong + 1) % len(LAWS), wrong)

    def wrong_alpha(x):
        a = alpha_fn(x)
        # force wrong hard index: put mass on wrong
        out = np.zeros_like(a)
        out[np.arange(len(wrong)), wrong] = 1.0
        return out

    _, a_w1, _ = path_soft_mix(tok, parent, x0, wrong_alpha, 1)
    return {
        "k_acc": float((k0 == law_e).mean()),
        "t1_addr": acc(a_p1, a_g1),
        "t4_addr": acc(a_p4, a_g4),
        "wrong_law_addr": acc(a_w1, a_g1),
        "soft_entropy": float((-(alpha_fn(x0) * np.log(alpha_fn(x0) + 1e-8)).sum(1).mean())),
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
    n_laws = len(LAWS)

    # Shared query batches
    qx_tr, qy_tr, law_tr, _ = make_query_batch(
        tok, ducks, train_slots, parent, args.n_train, rng
    )
    qx_e, qy_e, law_e, _ = make_query_batch(
        tok, ducks, train_slots, parent, args.n_eval, rng
    )

    # Unlabeled windows (train/eval) — same law distribution
    ctx_tr, uq_tr, ulaw_tr = make_unlabeled_windows(
        tok, ducks, train_slots, parent, args.n_train, CTX_LEN, rng
    )
    ctx_e, uq_e, ulaw_e = make_unlabeled_windows(
        tok, ducks, train_slots, parent, args.n_eval, CTX_LEN, rng
    )

    # Traps
    qx_zero = np.zeros_like(qx_e)
    qx_shuf = qx_e[rng.permutation(len(qx_e))].copy()
    ctx_zero = np.zeros_like(ctx_e)
    ctx_shuf = ctx_e.copy()
    ctx_shuf[:] = ctx_e[rng.permutation(len(ctx_e))]
    uq_shuf = uq_e[rng.permutation(len(uq_e))].copy()

    _, a_g1 = gold_rollout(tok, parent, qx_e, law_e, 1)
    _, a_o = path_with_k(tok, parent, qx_e, law_e, 1)
    oracle_t1 = acc(a_o, a_g1)

    out: dict = {
        "shared": {"oracle_t1_addr": oracle_t1, "chance": 1.0 / n_laws},
    }

    # --- 4 query_only control ---
    torch.manual_seed(seed + 40)
    qo = QueryOnlyChooser(tok.d).to(device)
    train_clf(qo, qx_tr, law_tr, args.epochs_chooser, seed + 40, device)
    k_qo = predict_mode(qo, qx_e, device)
    m_qo = path_metrics(tok, parent, qx_e, law_e, k_qo)
    m_qo["zero_k_acc"] = float((predict_mode(qo, qx_zero, device) == law_e).mean())
    m_qo["shuffle_k_acc"] = float((predict_mode(qo, qx_shuf, device) == law_e).mean())
    out["query_only"] = m_qo

    # --- 5 mode_bits oracle control ---
    torch.manual_seed(seed + 50)
    mode_net = ModeBitChooser(tok.d).to(device)
    train_clf(mode_net, stuff_mode(qx_tr, law_tr, n_laws), law_tr, args.epochs_chooser, seed + 50, device)
    k_mb = predict_mode(mode_net, stuff_mode(qx_e, law_e, n_laws), device)
    m_mb = path_metrics(tok, parent, qx_e, law_e, k_mb)
    xs_z = qx_e.copy()
    xs_z[:, -n_laws:] = 0.0
    m_mb["zero_k_acc"] = float((predict_mode(mode_net, xs_z, device) == law_e).mean())
    # shuffle geometry, keep mode → k still recovered (oracle leak)
    geom_end = tok.d - n_laws
    qx_gshuf = qx_e.copy()
    qx_gshuf[:, :geom_end] = qx_e[rng.permutation(len(qx_e)), :geom_end]
    m_mb["shuffle_k_acc"] = float(
        (predict_mode(mode_net, stuff_mode(qx_gshuf, law_e, n_laws), device) == law_e).mean()
    )
    m_mb["is_open_k"] = False
    m_mb["oracle_channel"] = True
    out["mode_bits"] = m_mb

    # --- 1 unlabeled context window ---
    torch.manual_seed(seed + 10)
    uctx = UnlabeledCtxChooser(tok.d).to(device)
    train_unlabeled(uctx, ctx_tr, uq_tr, ulaw_tr, args.epochs_chooser, seed + 10, device)
    k_u = predict_unlabeled(uctx, ctx_e, uq_e, device)
    # Path metrics on the query state uq_e under predicted k vs gold ulaw_e
    m_u = path_metrics(tok, parent, uq_e, ulaw_e, k_u)
    m_u["zero_k_acc"] = float(
        (predict_unlabeled(uctx, ctx_zero, np.zeros_like(uq_e), device) == ulaw_e).mean()
    )
    m_u["shuffle_k_acc"] = float(
        (predict_unlabeled(uctx, ctx_shuf, uq_shuf, device) == ulaw_e).mean()
    )
    out["unlabeled_ctx"] = m_u

    # --- 2 mix-train residual middle → k / soft L ---
    torch.manual_seed(seed + 20)
    middle = EmbMiddle(tok.d, hidden=256).to(device)
    head = ResidualLawHead(tok.d).to(device)
    # warm middle on gold residual dynamics first
    train_middle(middle, qx_tr, qy_tr, max(5, args.epochs_middle // 2), seed + 20, device)
    train_mix_residual(
        middle, head, qx_tr, qy_tr, law_tr, args.epochs_chooser, seed + 21, device, gold_frac=0.5
    )

    def alpha_res(x):
        return soft_alpha_from_residual(middle, head, x, device)

    m_m = path_metrics_soft(tok, parent, qx_e, law_e, alpha_res)
    m_m["zero_k_acc"] = float((alpha_res(qx_zero).argmax(1) == law_e).mean())
    m_m["shuffle_k_acc"] = float((alpha_res(qx_shuf).argmax(1) == law_e).mean())
    # also report hard-from-head without soft path
    with torch.no_grad():
        xt = torch.tensor(qx_e, device=device)
        k_hard = head(xt, middle(xt)).argmax(-1).cpu().numpy()
    m_m["hard_head_k_acc"] = float((k_hard == law_e).mean())
    out["mix_residual"] = m_m

    # --- 3 soft ring mix then snap ---
    # Reuse energy soft-L from a freshly mix-trained middle (no k head required at emit)
    torch.manual_seed(seed + 30)
    mid_s = EmbMiddle(tok.d, hidden=256).to(device)
    train_middle(mid_s, qx_tr, qy_tr, args.epochs_middle, seed + 30, device)
    # light mix: half batches toward soft energy rebuild
    opt = torch.optim.AdamW(mid_s.parameters(), lr=1e-3)
    g = torch.Generator().manual_seed(seed + 31)
    xt = torch.tensor(qx_tr)
    yt = torch.tensor(qy_tr)
    lt = torch.tensor(law_tr, dtype=torch.long)
    mid_s.train()
    for _ in range(max(5, args.epochs_chooser // 2)):
        for xb, yb, lb in DataLoader(
            TensorDataset(xt, yt, lt), batch_size=128, shuffle=True, generator=g
        ):
            xb, yb = xb.to(device), yb.to(device)
            yhat = mid_s(xb)
            # soft energy target: mix gold y with yhat (residual mix-train)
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
    out["soft_ring_mix"] = m_s

    frozen = bool(np.allclose(tok.mu, mu0) and np.allclose(tok.sigma, sig0))
    out["mu_sigma_frozen"] = frozen
    out["n_laws"] = n_laws
    return out


def mean_nested(runs):
    keys = ("shared",) + ALL_ARMS
    mean = {k: {} for k in keys}
    for k in keys:
        metric_keys = [mk for mk in runs[0][k].keys() if isinstance(runs[0][k][mk], (int, float, bool, np.floating, np.integer))]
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
    # mode_bits must be marked not open-k
    gates["mode_bits_not_open_k"] = {
        "value": 0.0 if mean["mode_bits"].get("is_open_k", False) else 1.0,
        "op": "==",
        "thr": 1.0,
        "pass": not bool(mean["mode_bits"].get("is_open_k", True)),
    }
    return gates


def arm_verdict(gates: dict, arm: str) -> str:
    shared = ("oracle_t1_addr", "mu_sigma_frozen")
    if arm == "query_only":
        needed = ["query_only_k_acc", *shared]
    elif arm == "mode_bits":
        needed = ["mode_bits_k_acc", "mode_bits_not_open_k", *shared]
    elif arm == "unlabeled_ctx":
        needed = [n for n in gates if n.startswith("U_")] + list(shared)
    elif arm == "mix_residual":
        needed = [n for n in gates if n.startswith("M_")] + list(shared)
    elif arm == "soft_ring_mix":
        needed = [n for n in gates if n.startswith("S_")] + list(shared)
    else:
        raise ValueError(arm)
    return "PASS" if all(gates[n]["pass"] for n in needed) else "FAIL"


def main():
    ap = argparse.ArgumentParser()
    root = Path(__file__).resolve().parents[1]
    ap.add_argument("--words", default="/tmp/words_alpha.txt")
    ap.add_argument("--n-vocab", type=int, default=10000)
    ap.add_argument("--n-cabinets", type=int, default=256)
    ap.add_argument("--n-slots", type=int, default=16)
    ap.add_argument("--d", type=int, default=64)
    ap.add_argument("--n-train", type=int, default=2000)
    ap.add_argument("--n-eval", type=int, default=512)
    ap.add_argument("--epochs-middle", type=int, default=20)
    ap.add_argument("--epochs-chooser", type=int, default=25)
    ap.add_argument("--n-seeds", type=int, default=2)
    ap.add_argument(
        "--out",
        default=str(root / "public" / "data" / "experiment_query_only_k_levers.json"),
    )
    args = ap.parse_args()
    device = pick_device()
    t0 = time.time()
    print(f"device={device}", flush=True)

    pre = {k: {"arm": a, "metric": m, "op": op, "thr": thr} for k, (a, m, op, thr) in GATES.items()}
    pre["mu_sigma_frozen"] = {"arm": "shared", "metric": "mu_sigma_frozen", "op": "==", "thr": 1.0}
    pre["mode_bits_not_open_k"] = {
        "arm": "mode_bits",
        "metric": "is_open_k",
        "op": "==",
        "thr": 0.0,
    }

    runs = []
    for seed in range(args.n_seeds):
        print(f"=== seed {seed} ===", flush=True)
        m = run_seed(seed, args, device)
        runs.append({"seed": seed, "metrics": m})
        print(
            {
                "U": round(m["unlabeled_ctx"]["k_acc"], 3),
                "M": round(m["mix_residual"]["k_acc"], 3),
                "S": round(m["soft_ring_mix"]["k_acc"], 3),
                "qo": round(m["query_only"]["k_acc"], 3),
                "mb": round(m["mode_bits"]["k_acc"], 3),
                "frozen": m["mu_sigma_frozen"],
            },
            flush=True,
        )

    metrics_list = [r["metrics"] for r in runs]
    mean = mean_nested(metrics_list)
    gates = score_gates(mean)
    arm_v = {arm: arm_verdict(gates, arm) for arm in ALL_ARMS}
    passed_open = [(arm, mean[arm]["k_acc"]) for arm in OPEN_ARMS if arm_v[arm] == "PASS"]
    winner = max(passed_open, key=lambda x: x[1])[0] if passed_open else None
    overall = "PASS" if winner else "FAIL"

    payload = {
        "title": "Query-only law-k levers — unlabeled ctx / mix residual / soft ring / controls",
        "claim": (
            "Infer k without labeled demos or mode oracle; test unlabeled window, "
            "mix-train residual middle→soft L, soft ring mix+snap; "
            "query-only≈chance; mode-bits≈1.0 oracle (not open-k)."
        ),
        "device": str(device),
        "laws": list(LAWS),
        "ctx_len": CTX_LEN,
        "pre_registered_gates": pre,
        "runs": runs,
        "mean": mean,
        "gates": gates,
        "arm_verdicts": arm_v,
        "open_arms": list(OPEN_ARMS),
        "winner": winner,
        "winner_note": (
            f"{winner} passed open-k gates"
            if winner
            else "NONE — no open-k lever passed; mode_bits oracle does not close hole"
        ),
        "overall": overall,
        "hole_closed": bool(winner),
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(payload, indent=2))
    print(
        json.dumps(
            {
                "overall": overall,
                "winner": winner,
                "arm_verdicts": arm_v,
                "k_acc": {a: mean[a]["k_acc"] for a in ALL_ARMS},
            },
            indent=2,
        )
    )
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
