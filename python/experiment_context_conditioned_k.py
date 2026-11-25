#!/usr/bin/env python3
"""
Context-conditioned law-k (IMM-24).

Claim
  Recover law index k from context alone — ICL (x→y) demos and/or an unlabeled
  trajectory window — with mode bits banned at test. Compare against query-only x
  (chance) and a mode-bits oracle control (not an open-k claim).

Arms
  1 icl_demos       — labeled demos + query → chooser (no mode bits)
  2 unlabeled_ctx   — unlabeled trajectory window + query (no y, no mode)
  3 demos_unlabeled — demos + unlabeled window + query (no mode)
  4 query_only      — MLP(x)→k chance control (expect ≈1/|LAWS|)
  5 mode_bits       — mode-bit oracle control (expect ≈1.0; NOT open-k)

Adversarial traps
  zero / shuffle context → chance; wrong-law path dies; ICL noise demos → chance;
  mode_bits noise/blank geom + mode → k≈1.0 (oracle channel).

PRE-REGISTERED GATES (do not edit after first committed run)
  --- ICL-class open arms (icl_demos, demos_unlabeled) ---
  {arm}_k_acc              >= 0.80
  {arm}_t1_addr            >= 0.80
  {arm}_t4_addr            >= 0.70
  {arm}_wrong_law_addr     <= 0.25
  {arm}_zero_k_acc         <= 0.35
  {arm}_shuffle_k_acc      <= 0.35
  {arm}_noise_demo_k_acc   <= 0.35   # icl_demos / demos_unlabeled
  --- unlabeled_ctx ---
  U_k_acc                  >= 0.50
  U_t1_addr                >= 0.50
  U_t4_addr                >= 0.40
  U_wrong_law_addr         <= 0.25
  U_zero_k_acc             <= 0.35
  U_shuffle_k_acc          <= 0.35
  --- controls ---
  query_only_k_acc         <= 0.35
  mode_bits_k_acc          >= 0.95
  mode_bits_is_open_k      == False
  oracle_t1_addr           >= 0.90
  mu_sigma_frozen          true
  open_arms_mode_bits_banned_at_test == true

Overall
  Winner = best open-context PASS arm by k_acc among {icl_demos, unlabeled_ctx,
  demos_unlabeled}; else NONE. mode_bits PASS as control does not close the hole.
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

from experiment_open_english_walks_compare import build_open_english_tokenizer

LAWS = ("plus1", "plus3", "mirror", "synonym_stay", "hypernym_move")
OPEN_ARMS = ("icl_demos", "unlabeled_ctx", "demos_unlabeled")
CONTROL_ARMS = ("query_only", "mode_bits")
ALL_ARMS = OPEN_ARMS + CONTROL_ARMS
N_DEMOS = 4
CTX_LEN = 4

# --- PRE-REGISTERED GATES (frozen at first commit) ---------------------------
GATES = {
    "oracle_t1_addr": ("shared", "oracle_t1_addr", ">=", 0.90),
    "query_only_k_acc": ("query_only", "k_acc", "<=", 0.35),
    "mode_bits_k_acc": ("mode_bits", "k_acc", ">=", 0.95),
    "I_k_acc": ("icl_demos", "k_acc", ">=", 0.80),
    "I_t1_addr": ("icl_demos", "t1_addr", ">=", 0.80),
    "I_t4_addr": ("icl_demos", "t4_addr", ">=", 0.70),
    "I_wrong_law_addr": ("icl_demos", "wrong_law_addr", "<=", 0.25),
    "I_zero_k_acc": ("icl_demos", "zero_k_acc", "<=", 0.35),
    "I_shuffle_k_acc": ("icl_demos", "shuffle_k_acc", "<=", 0.35),
    "I_noise_demo_k_acc": ("icl_demos", "noise_demo_k_acc", "<=", 0.35),
    "U_k_acc": ("unlabeled_ctx", "k_acc", ">=", 0.50),
    "U_t1_addr": ("unlabeled_ctx", "t1_addr", ">=", 0.50),
    "U_t4_addr": ("unlabeled_ctx", "t4_addr", ">=", 0.40),
    "U_wrong_law_addr": ("unlabeled_ctx", "wrong_law_addr", "<=", 0.25),
    "U_zero_k_acc": ("unlabeled_ctx", "zero_k_acc", "<=", 0.35),
    "U_shuffle_k_acc": ("unlabeled_ctx", "shuffle_k_acc", "<=", 0.35),
    "D_k_acc": ("demos_unlabeled", "k_acc", ">=", 0.80),
    "D_t1_addr": ("demos_unlabeled", "t1_addr", ">=", 0.80),
    "D_t4_addr": ("demos_unlabeled", "t4_addr", ">=", 0.70),
    "D_wrong_law_addr": ("demos_unlabeled", "wrong_law_addr", "<=", 0.25),
    "D_zero_k_acc": ("demos_unlabeled", "zero_k_acc", "<=", 0.35),
    "D_shuffle_k_acc": ("demos_unlabeled", "shuffle_k_acc", "<=", 0.35),
    "D_noise_demo_k_acc": ("demos_unlabeled", "noise_demo_k_acc", "<=", 0.35),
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


def stuff_mode(x: np.ndarray, laws: np.ndarray, n_laws: int) -> np.ndarray:
    out = x.copy()
    out[:, -n_laws:] = 0.0
    out[np.arange(len(laws)), -n_laws + laws.astype(np.int64)] = 1.0
    return out


def make_query_batch(tok, cabs, slots, parent, n, rng):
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


def make_demo_batch(tok, cabs, slots, parent, n, m, rng):
    laws = rng.integers(0, len(LAWS), size=n)
    demos_x = np.zeros((n, m, tok.d), dtype=np.float32)
    demos_y = np.zeros((n, m, tok.d), dtype=np.float32)
    query = np.zeros((n, tok.d), dtype=np.float32)
    gold_addr = np.zeros(n, dtype=np.int64)
    for i, li in enumerate(laws):
        name = LAWS[int(li)]
        dx, dc, ds, _ = sample_addrs(tok, cabs, slots, m, rng)
        for j in range(m):
            cp, sp = apply_law(dc[j : j + 1], ds[j : j + 1], name, parent, tok.n_slots)
            demos_x[i, j] = dx[j]
            demos_y[i, j] = rebuild_tok(tok, cp, sp)[0]
        qx, qc, qs, _ = sample_addrs(tok, cabs, slots, 1, rng)
        query[i] = qx[0]
        cp, sp = apply_law(qc, qs, name, parent, tok.n_slots)
        gold_addr[i] = int(cp[0] * tok.n_slots + sp[0])
    return demos_x, demos_y, query, laws.astype(np.int64), gold_addr


def make_unlabeled_windows(tok, cabs, slots, parent, n, m, rng):
    """Unlabeled trajectory windows under a shared latent law (no y, no mode)."""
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


def make_combined_batch(tok, cabs, slots, parent, n, n_demos, ctx_len, rng):
    """
    Shared latent law: ICL demos + unlabeled trajectory window + query.
    Mode bits never present.
    """
    laws = rng.integers(0, len(LAWS), size=n)
    demos_x = np.zeros((n, n_demos, tok.d), dtype=np.float32)
    demos_y = np.zeros((n, n_demos, tok.d), dtype=np.float32)
    ctx = np.zeros((n, ctx_len, tok.d), dtype=np.float32)
    query = np.zeros((n, tok.d), dtype=np.float32)
    for i, li in enumerate(laws):
        name = LAWS[int(li)]
        dx, dc, ds, _ = sample_addrs(tok, cabs, slots, n_demos, rng)
        for j in range(n_demos):
            cp, sp = apply_law(dc[j : j + 1], ds[j : j + 1], name, parent, tok.n_slots)
            demos_x[i, j] = dx[j]
            demos_y[i, j] = rebuild_tok(tok, cp, sp)[0]
        x, c, s, _ = sample_addrs(tok, cabs, slots, 1, rng)
        cur_x, cur_c, cur_s = x[0], int(c[0]), int(s[0])
        for t in range(ctx_len):
            ctx[i, t] = cur_x
            cp, sp = apply_law(
                np.array([cur_c]), np.array([cur_s]), name, parent, tok.n_slots
            )
            cur_c, cur_s = int(cp[0]), int(sp[0])
            cur_x = rebuild_tok(tok, np.array([cur_c]), np.array([cur_s]))[0]
        query[i] = cur_x
    return demos_x, demos_y, ctx, query, laws.astype(np.int64)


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


class ICLDemoChooser(nn.Module):
    """Pick law k from M labeled (x→y) demos + query. Mode bits banned."""

    def __init__(self, d: int, n_laws: int = len(LAWS), hidden: int = 128):
        super().__init__()
        self.pair = nn.Sequential(nn.Linear(2 * d, hidden), nn.GELU(), nn.Linear(hidden, hidden))
        self.query = nn.Sequential(nn.Linear(d, hidden), nn.GELU())
        self.head = nn.Linear(hidden * 2, n_laws)

    def forward(self, demos_x, demos_y, query):
        pair = self.pair(torch.cat((demos_x, demos_y), dim=-1))
        ctx = pair.mean(dim=1)
        q = self.query(query)
        return self.head(torch.cat((ctx, q), dim=-1))


class UnlabeledCtxChooser(nn.Module):
    """Chooser over unlabeled trajectory window + query (no y, no mode)."""

    def __init__(self, d: int, n_laws: int = len(LAWS), hidden: int = 128):
        super().__init__()
        self.tok = nn.Sequential(nn.Linear(d, hidden), nn.GELU())
        self.query = nn.Sequential(nn.Linear(d, hidden), nn.GELU())
        self.head = nn.Linear(hidden * 2, n_laws)

    def forward(self, ctx, query):
        h = self.tok(ctx).mean(dim=1)
        q = self.query(query)
        return self.head(torch.cat((h, q), dim=-1))


class DemosUnlabeledChooser(nn.Module):
    """ICL demos + unlabeled window + query; mode bits banned."""

    def __init__(self, d: int, n_laws: int = len(LAWS), hidden: int = 128):
        super().__init__()
        self.pair = nn.Sequential(nn.Linear(2 * d, hidden), nn.GELU(), nn.Linear(hidden, hidden))
        self.uctx = nn.Sequential(nn.Linear(d, hidden), nn.GELU())
        self.query = nn.Sequential(nn.Linear(d, hidden), nn.GELU())
        self.head = nn.Linear(hidden * 3, n_laws)

    def forward(self, demos_x, demos_y, uctx, query):
        pair = self.pair(torch.cat((demos_x, demos_y), dim=-1)).mean(dim=1)
        u = self.uctx(uctx).mean(dim=1)
        q = self.query(query)
        return self.head(torch.cat((pair, u, q), dim=-1))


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


def train_icl(model, dx, dy, qx, laws, epochs, seed, device):
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    g = torch.Generator().manual_seed(seed)
    tdx, tdy, tqx, tlt = (
        torch.tensor(dx),
        torch.tensor(dy),
        torch.tensor(qx),
        torch.tensor(laws, dtype=torch.long),
    )
    model.train()
    for _ in range(epochs):
        for a, b, q, y in DataLoader(
            TensorDataset(tdx, tdy, tqx, tlt), batch_size=128, shuffle=True, generator=g
        ):
            a, b, q, y = a.to(device), b.to(device), q.to(device), y.to(device)
            loss = F.cross_entropy(model(a, b, q), y)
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


def train_demos_unlabeled(model, dx, dy, uctx, qx, laws, epochs, seed, device):
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    g = torch.Generator().manual_seed(seed)
    tensors = (
        torch.tensor(dx),
        torch.tensor(dy),
        torch.tensor(uctx),
        torch.tensor(qx),
        torch.tensor(laws, dtype=torch.long),
    )
    model.train()
    for _ in range(epochs):
        for a, b, u, q, y in DataLoader(
            TensorDataset(*tensors), batch_size=128, shuffle=True, generator=g
        ):
            a, b, u, q, y = a.to(device), b.to(device), u.to(device), q.to(device), y.to(device)
            loss = F.cross_entropy(model(a, b, u, q), y)
            opt.zero_grad()
            loss.backward()
            opt.step()


@torch.no_grad()
def predict_mode(model, x, device):
    model.eval()
    return model(torch.tensor(x, device=device)).argmax(-1).cpu().numpy().astype(np.int64)


@torch.no_grad()
def predict_icl(model, dx, dy, qx, device):
    model.eval()
    logits = model(
        torch.tensor(dx, device=device),
        torch.tensor(dy, device=device),
        torch.tensor(qx, device=device),
    )
    return logits.argmax(-1).cpu().numpy().astype(np.int64)


@torch.no_grad()
def predict_unlabeled(model, ctx, query, device):
    model.eval()
    logits = model(torch.tensor(ctx, device=device), torch.tensor(query, device=device))
    return logits.argmax(-1).cpu().numpy().astype(np.int64)


@torch.no_grad()
def predict_demos_unlabeled(model, dx, dy, uctx, qx, device):
    model.eval()
    logits = model(
        torch.tensor(dx, device=device),
        torch.tensor(dy, device=device),
        torch.tensor(uctx, device=device),
        torch.tensor(qx, device=device),
    )
    return logits.argmax(-1).cpu().numpy().astype(np.int64)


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

    # ICL demos batches
    dx_tr, dy_tr, qx_tr, law_tr, _ = make_demo_batch(
        tok, ducks, train_slots, parent, args.n_train, N_DEMOS, rng
    )
    dx_e, dy_e, qx_e, law_e, _ = make_demo_batch(
        tok, ducks, train_slots, parent, args.n_eval, N_DEMOS, rng
    )

    # Unlabeled windows
    ctx_tr, uq_tr, ulaw_tr = make_unlabeled_windows(
        tok, ducks, train_slots, parent, args.n_train, CTX_LEN, rng
    )
    ctx_e, uq_e, ulaw_e = make_unlabeled_windows(
        tok, ducks, train_slots, parent, args.n_eval, CTX_LEN, rng
    )

    # Combined demos + unlabeled
    cdx_tr, cdy_tr, cctx_tr, cqx_tr, claw_tr = make_combined_batch(
        tok, ducks, train_slots, parent, args.n_train, N_DEMOS, CTX_LEN, rng
    )
    cdx_e, cdy_e, cctx_e, cqx_e, claw_e = make_combined_batch(
        tok, ducks, train_slots, parent, args.n_eval, N_DEMOS, CTX_LEN, rng
    )

    # Query-only / mode-bits share independent queries
    qx_qo_tr, _, law_qo_tr, _ = make_query_batch(
        tok, ducks, train_slots, parent, args.n_train, rng
    )
    qx_qo_e, _, law_qo_e, _ = make_query_batch(
        tok, ducks, train_slots, parent, args.n_eval, rng
    )

    # Traps
    qx_zero = np.zeros_like(qx_e)
    qx_shuf = qx_e[rng.permutation(len(qx_e))].copy()
    ctx_zero = np.zeros_like(ctx_e)
    ctx_shuf = ctx_e[rng.permutation(len(ctx_e))].copy()
    uq_shuf = uq_e[rng.permutation(len(uq_e))].copy()
    dx_zero = np.zeros_like(dx_e)
    dy_zero = np.zeros_like(dy_e)
    dy_noise = rng.normal(0, 1, size=dy_e.shape).astype(np.float32)
    dy_noise /= np.linalg.norm(dy_noise, axis=-1, keepdims=True) + 1e-8
    cdx_zero = np.zeros_like(cdx_e)
    cdy_zero = np.zeros_like(cdy_e)
    cctx_zero = np.zeros_like(cctx_e)
    cqx_zero = np.zeros_like(cqx_e)
    perm_c = rng.permutation(len(cdx_e))
    cdx_shuf, cdy_shuf = cdx_e[perm_c].copy(), cdy_e[perm_c].copy()
    cctx_shuf, cqx_shuf = cctx_e[perm_c].copy(), cqx_e[perm_c].copy()
    cdy_noise = rng.normal(0, 1, size=cdy_e.shape).astype(np.float32)
    cdy_noise /= np.linalg.norm(cdy_noise, axis=-1, keepdims=True) + 1e-8

    _, a_g1 = gold_rollout(tok, parent, qx_e, law_e, 1)
    _, a_o = path_with_k(tok, parent, qx_e, law_e, 1)
    oracle_t1 = acc(a_o, a_g1)

    out: dict = {
        "shared": {
            "oracle_t1_addr": oracle_t1,
            "chance": 1.0 / n_laws,
            "mode_bits_banned_at_test_for_open_arms": True,
        },
    }

    # --- query_only control ---
    torch.manual_seed(seed + 40)
    qo = QueryOnlyChooser(tok.d).to(device)
    train_clf(qo, qx_qo_tr, law_qo_tr, args.epochs_chooser, seed + 40, device)
    k_qo = predict_mode(qo, qx_qo_e, device)
    m_qo = path_metrics(tok, parent, qx_qo_e, law_qo_e, k_qo)
    m_qo["zero_k_acc"] = float((predict_mode(qo, np.zeros_like(qx_qo_e), device) == law_qo_e).mean())
    m_qo["shuffle_k_acc"] = float(
        (predict_mode(qo, qx_qo_e[rng.permutation(len(qx_qo_e))], device) == law_qo_e).mean()
    )
    out["query_only"] = m_qo

    # --- mode_bits oracle control (NOT open-k) ---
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
    k_mb = predict_mode(mode_net, stuff_mode(qx_qo_e, law_qo_e, n_laws), device)
    m_mb = path_metrics(tok, parent, qx_qo_e, law_qo_e, k_mb)
    xs_z = qx_qo_e.copy()
    xs_z[:, -n_laws:] = 0.0
    m_mb["zero_k_acc"] = float((predict_mode(mode_net, xs_z, device) == law_qo_e).mean())
    geom_end = tok.d - n_laws
    qx_gshuf = qx_qo_e.copy()
    qx_gshuf[:, :geom_end] = qx_qo_e[rng.permutation(len(qx_qo_e)), :geom_end]
    m_mb["shuffle_k_acc"] = float(
        (predict_mode(mode_net, stuff_mode(qx_gshuf, law_qo_e, n_laws), device) == law_qo_e).mean()
    )
    m_mb["is_open_k"] = False
    m_mb["oracle_channel"] = True
    out["mode_bits"] = m_mb

    # --- icl_demos (mode bits banned) ---
    torch.manual_seed(seed + 10)
    icl = ICLDemoChooser(tok.d).to(device)
    train_icl(icl, dx_tr, dy_tr, qx_tr, law_tr, args.epochs_chooser, seed + 10, device)
    k_i = predict_icl(icl, dx_e, dy_e, qx_e, device)
    m_i = path_metrics(tok, parent, qx_e, law_e, k_i)
    m_i["zero_k_acc"] = float((predict_icl(icl, dx_zero, dy_zero, qx_zero, device) == law_e).mean())
    m_i["shuffle_k_acc"] = float(
        (predict_icl(icl, dx_e[rng.permutation(len(dx_e))], dy_e[rng.permutation(len(dy_e))], qx_shuf, device) == law_e).mean()
    )
    m_i["noise_demo_k_acc"] = float((predict_icl(icl, dx_e, dy_noise, qx_e, device) == law_e).mean())
    m_i["mode_bits_at_test"] = False
    out["icl_demos"] = m_i

    # --- unlabeled_ctx ---
    torch.manual_seed(seed + 20)
    uctx = UnlabeledCtxChooser(tok.d).to(device)
    train_unlabeled(uctx, ctx_tr, uq_tr, ulaw_tr, args.epochs_chooser, seed + 20, device)
    k_u = predict_unlabeled(uctx, ctx_e, uq_e, device)
    m_u = path_metrics(tok, parent, uq_e, ulaw_e, k_u)
    m_u["zero_k_acc"] = float(
        (predict_unlabeled(uctx, ctx_zero, np.zeros_like(uq_e), device) == ulaw_e).mean()
    )
    m_u["shuffle_k_acc"] = float(
        (predict_unlabeled(uctx, ctx_shuf, uq_shuf, device) == ulaw_e).mean()
    )
    m_u["mode_bits_at_test"] = False
    out["unlabeled_ctx"] = m_u

    # --- demos + unlabeled ---
    torch.manual_seed(seed + 30)
    duo = DemosUnlabeledChooser(tok.d).to(device)
    train_demos_unlabeled(
        duo, cdx_tr, cdy_tr, cctx_tr, cqx_tr, claw_tr, args.epochs_chooser, seed + 30, device
    )
    k_d = predict_demos_unlabeled(duo, cdx_e, cdy_e, cctx_e, cqx_e, device)
    m_d = path_metrics(tok, parent, cqx_e, claw_e, k_d)
    m_d["zero_k_acc"] = float(
        (
            predict_demos_unlabeled(duo, cdx_zero, cdy_zero, cctx_zero, cqx_zero, device) == claw_e
        ).mean()
    )
    m_d["shuffle_k_acc"] = float(
        (predict_demos_unlabeled(duo, cdx_shuf, cdy_shuf, cctx_shuf, cqx_shuf, device) == claw_e).mean()
    )
    m_d["noise_demo_k_acc"] = float(
        (predict_demos_unlabeled(duo, cdx_e, cdy_noise, cctx_e, cqx_e, device) == claw_e).mean()
    )
    m_d["mode_bits_at_test"] = False
    out["demos_unlabeled"] = m_d

    frozen = bool(np.allclose(tok.mu, mu0) and np.allclose(tok.sigma, sig0))
    out["mu_sigma_frozen"] = frozen
    out["n_laws"] = n_laws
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
    open_banned = all(
        mean[arm].get("mode_bits_at_test", True) is False for arm in OPEN_ARMS
    )
    gates["open_arms_mode_bits_banned_at_test"] = {
        "value": 1.0 if open_banned else 0.0,
        "op": "==",
        "thr": 1.0,
        "pass": bool(open_banned),
    }
    return gates


def arm_verdict(gates: dict, arm: str) -> str:
    shared = ("oracle_t1_addr", "mu_sigma_frozen", "open_arms_mode_bits_banned_at_test")
    if arm == "query_only":
        needed = ["query_only_k_acc", "oracle_t1_addr", "mu_sigma_frozen"]
    elif arm == "mode_bits":
        needed = ["mode_bits_k_acc", "mode_bits_not_open_k", "oracle_t1_addr", "mu_sigma_frozen"]
    elif arm == "icl_demos":
        needed = [n for n in gates if n.startswith("I_")] + list(shared)
    elif arm == "unlabeled_ctx":
        needed = [n for n in gates if n.startswith("U_")] + list(shared)
    elif arm == "demos_unlabeled":
        needed = [n for n in gates if n.startswith("D_")] + list(shared)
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
    ap.add_argument("--epochs-chooser", type=int, default=25)
    ap.add_argument("--n-seeds", type=int, default=2)
    ap.add_argument(
        "--out",
        default=str(root / "public" / "data" / "experiment_context_conditioned_k.json"),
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
    pre["open_arms_mode_bits_banned_at_test"] = {
        "arm": "shared",
        "metric": "mode_bits_banned_at_test_for_open_arms",
        "op": "==",
        "thr": 1.0,
    }

    runs = []
    for seed in range(args.n_seeds):
        print(f"=== seed {seed} ===", flush=True)
        m = run_seed(seed, args, device)
        runs.append({"seed": seed, "metrics": m})
        print(
            {
                "I": round(m["icl_demos"]["k_acc"], 3),
                "U": round(m["unlabeled_ctx"]["k_acc"], 3),
                "D": round(m["demos_unlabeled"]["k_acc"], 3),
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
        "title": "Context-conditioned law-k — ICL demos / unlabeled ctx / demos+unlabeled / controls",
        "claim": (
            "Recover k from ICL demos and/or unlabeled context window with mode bits "
            "banned at test; query-only≈chance; mode-bits≈1.0 oracle (not open-k)."
        ),
        "device": str(device),
        "laws": list(LAWS),
        "n_demos": N_DEMOS,
        "ctx_len": CTX_LEN,
        "pre_registered_gates": pre,
        "runs": runs,
        "mean": mean,
        "gates": gates,
        "arm_verdicts": arm_v,
        "open_arms": list(OPEN_ARMS),
        "winner": winner,
        "winner_note": (
            f"{winner} passed open context-k gates"
            if winner
            else "NONE — no open context-k arm passed; mode_bits oracle does not close hole"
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
