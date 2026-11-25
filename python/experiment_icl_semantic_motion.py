#!/usr/bin/env python3
"""
ICL semantic motion (IMM-26) — trajectory demos vs word-only glossaries.

Claim
  ICL demos that are lattice trajectories
      x → x' = rebuild(μ_c, σ_{L_k(s)})
  under a fixed shared L_k recover law index k and lift path cos when
  chooser + CondMiddle are trained to match rebuild x'.
  Word-only glossary demos (surfaces without before→after L_k motion) fail
  (~chance). Mode bits banned at test for open arms.

Arms
  1 traj_demos  — (x, x') lattice trajectory demos + query → chooser;
                  CondMiddle(x, k̂) → x'; mode bits banned
  2 word_only   — glossary demos: same-cabinet word pairs WITHOUT L_k motion;
                  same chooser+middle. Expect FAIL / chance
  3 query_only  — MLP(x)→k chance control
  4 mode_bits   — oracle control (NOT open-k); expect ≈1.0

PRE-REGISTERED GATES (do not edit after first committed run)
  --- traj_demos (open) ---
  T_k_acc              >= 0.80
  T_path_cos           >= 0.85   # cos(rebuild(L_k̂,x), gold x')
  T_middle_cos         >= 0.80   # CondMiddle(x,k̂) vs gold x'
  T_t1_addr            >= 0.80
  T_t4_addr            >= 0.70
  T_wrong_law_addr     <= 0.25
  T_zero_k_acc         <= 0.35
  T_shuffle_k_acc      <= 0.35
  T_noise_demo_k_acc   <= 0.35
  --- word_only (expect fail to recover k / path addr) ---
  W_k_acc              <= 0.35
  W_t1_addr            <= 0.40
  --- controls ---
  query_only_k_acc     <= 0.35
  mode_bits_k_acc      >= 0.95
  mode_bits_is_open_k  == False
  oracle_t1_addr       >= 0.90
  mu_sigma_frozen      true
  open_arms_mode_bits_banned_at_test == true
  traj_lifts_vs_word   (T_k_acc - W_k_acc) >= 0.40
  traj_lifts_path_cos  (T_path_cos - W_path_cos) >= 0.08
  traj_lifts_t1_addr   (T_t1_addr - W_t1_addr) >= 0.40

Overall
  PASS iff traj_demos PASS and word_only stays chance (gates) and lift gates hold.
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
OPEN_ARMS = ("traj_demos", "word_only")
CONTROL_ARMS = ("query_only", "mode_bits")
ALL_ARMS = OPEN_ARMS + CONTROL_ARMS
N_DEMOS = 4

# --- PRE-REGISTERED GATES (frozen at first commit) ---------------------------
GATES = {
    "oracle_t1_addr": ("shared", "oracle_t1_addr", ">=", 0.90),
    "query_only_k_acc": ("query_only", "k_acc", "<=", 0.35),
    "mode_bits_k_acc": ("mode_bits", "k_acc", ">=", 0.95),
    "T_k_acc": ("traj_demos", "k_acc", ">=", 0.80),
    "T_path_cos": ("traj_demos", "path_cos", ">=", 0.85),
    "T_middle_cos": ("traj_demos", "middle_cos", ">=", 0.80),
    "T_t1_addr": ("traj_demos", "t1_addr", ">=", 0.80),
    "T_t4_addr": ("traj_demos", "t4_addr", ">=", 0.70),
    "T_wrong_law_addr": ("traj_demos", "wrong_law_addr", "<=", 0.25),
    "T_zero_k_acc": ("traj_demos", "zero_k_acc", "<=", 0.35),
    "T_shuffle_k_acc": ("traj_demos", "shuffle_k_acc", "<=", 0.35),
    "T_noise_demo_k_acc": ("traj_demos", "noise_demo_k_acc", "<=", 0.35),
    "W_k_acc": ("word_only", "k_acc", "<=", 0.35),
    "W_t1_addr": ("word_only", "t1_addr", "<=", 0.40),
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


def cos_rows(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)
    an = a / (np.linalg.norm(a, axis=-1, keepdims=True) + 1e-8)
    bn = b / (np.linalg.norm(b, axis=-1, keepdims=True) + 1e-8)
    return float((an * bn).sum(-1).mean())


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


def one_hot_k(laws: np.ndarray, n_laws: int) -> np.ndarray:
    oh = np.zeros((len(laws), n_laws), dtype=np.float32)
    oh[np.arange(len(laws)), laws.astype(np.int64)] = 1.0
    return oh


def make_query_batch(tok, cabs, slots, parent, n, rng):
    laws = rng.integers(0, len(LAWS), size=n)
    x = np.zeros((n, tok.d), dtype=np.float32)
    y = np.zeros((n, tok.d), dtype=np.float32)
    for i, li in enumerate(laws):
        qx, qc, qs, _ = sample_addrs(tok, cabs, slots, 1, rng)
        x[i] = qx[0]
        cp, sp = apply_law(qc, qs, LAWS[int(li)], parent, tok.n_slots)
        y[i] = rebuild_tok(tok, cp, sp)[0]
    return x, y, laws.astype(np.int64)


def make_traj_demo_batch(tok, cabs, slots, parent, n, m, rng):
    """Lattice trajectory demos: (x, x'=rebuild under shared L_k) + query."""
    laws = rng.integers(0, len(LAWS), size=n)
    demos_x = np.zeros((n, m, tok.d), dtype=np.float32)
    demos_y = np.zeros((n, m, tok.d), dtype=np.float32)
    query = np.zeros((n, tok.d), dtype=np.float32)
    y_gold = np.zeros((n, tok.d), dtype=np.float32)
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
        y_gold[i] = rebuild_tok(tok, cp, sp)[0]
    return demos_x, demos_y, query, y_gold, laws.astype(np.int64)


def make_word_only_batch(tok, cabs, slots, parent, n, m, rng):
    """
    Glossary / word-only demos: same-cabinet surface pairs WITHOUT L_k motion.
    Episode still has a latent law for the query gold (for scoring), but demos
    never show before→after under that law.
    """
    laws = rng.integers(0, len(LAWS), size=n)
    demos_x = np.zeros((n, m, tok.d), dtype=np.float32)
    demos_y = np.zeros((n, m, tok.d), dtype=np.float32)
    query = np.zeros((n, tok.d), dtype=np.float32)
    y_gold = np.zeros((n, tok.d), dtype=np.float32)
    for i, li in enumerate(laws):
        name = LAWS[int(li)]
        for j in range(m):
            c = int(rng.choice(np.asarray(cabs, dtype=np.int64)))
            s1, s2 = rng.choice(np.asarray(slots, dtype=np.int64), size=2)
            demos_x[i, j] = rebuild_tok(tok, np.array([c]), np.array([s1]))[0]
            # glossary peer in same cabinet — not apply_law under episode L_k
            demos_y[i, j] = rebuild_tok(tok, np.array([c]), np.array([s2]))[0]
        qx, qc, qs, _ = sample_addrs(tok, cabs, slots, 1, rng)
        query[i] = qx[0]
        cp, sp = apply_law(qc, qs, name, parent, tok.n_slots)
        y_gold[i] = rebuild_tok(tok, cp, sp)[0]
    return demos_x, demos_y, query, y_gold, laws.astype(np.int64)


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


class TrajDemoChooser(nn.Module):
    """Pick law k from M demo pairs + query. Mode bits banned."""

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


class CondMiddle(nn.Module):
    """Predict rebuild x' from query x + law-k one-hot (from chooser at test)."""

    def __init__(self, d: int, n_laws: int = len(LAWS), hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d + n_laws, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, d),
        )

    def forward(self, x, k_oh):
        return self.net(torch.cat((x, k_oh), dim=-1))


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


def train_cond_middle(model, x, y, laws, epochs, seed, device, n_laws: int = len(LAWS)):
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3)
    g = torch.Generator().manual_seed(seed)
    xt = torch.tensor(x)
    yt = torch.tensor(y)
    kt = torch.tensor(one_hot_k(laws, n_laws))
    model.train()
    for _ in range(epochs):
        for xb, yb, kb in DataLoader(
            TensorDataset(xt, yt, kt), batch_size=128, shuffle=True, generator=g
        ):
            xb, yb, kb = xb.to(device), yb.to(device), kb.to(device)
            pred = model(xb, kb)
            pc = F.normalize(pred, dim=-1)
            gc = F.normalize(yb, dim=-1)
            loss = (1 - (pc * gc).sum(-1)).mean()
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
def predict_middle(model, x, k_pred, device, n_laws: int = len(LAWS)):
    model.eval()
    k_oh = one_hot_k(k_pred, n_laws)
    pred = model(torch.tensor(x, device=device), torch.tensor(k_oh, device=device))
    return pred.cpu().numpy().astype(np.float32)


def path_metrics(tok, parent, x0, law_e, k_pred, y_gold, y_mid):
    y_path, a_g1 = gold_rollout(tok, parent, x0, law_e, 1)
    # a_g1 from gold; rebuild path under predicted k
    y_rebuild, a_p1, _, _, _ = apply_rebuild(tok, parent, x0, k_pred)
    _, a_g4 = gold_rollout(tok, parent, x0, law_e, 4)
    _, a_p4 = path_with_k(tok, parent, x0, k_pred, 4)
    wrong = (k_pred + 1 + np.arange(len(k_pred)) % (len(LAWS) - 1)) % len(LAWS)
    wrong = np.where(wrong == law_e, (wrong + 1) % len(LAWS), wrong)
    _, a_w1 = path_with_k(tok, parent, x0, wrong, 1)
    return {
        "k_acc": float((k_pred == law_e).mean()),
        "path_cos": cos_rows(y_rebuild, y_path),
        "middle_cos": cos_rows(y_mid, y_gold),
        "t1_addr": acc(a_p1, a_g1),
        "t4_addr": acc(a_p4, a_g4),
        "wrong_law_addr": acc(a_w1, a_g1),
    }


def eval_demo_arm(tok, parent, chooser, middle, dx, dy, qx, y_gold, law_e, device, rng):
    k_pred = predict_icl(chooser, dx, dy, qx, device)
    y_mid = predict_middle(middle, qx, k_pred, device)
    m = path_metrics(tok, parent, qx, law_e, k_pred, y_gold, y_mid)
    dx_z = np.zeros_like(dx)
    dy_z = np.zeros_like(dy)
    qx_z = np.zeros_like(qx)
    m["zero_k_acc"] = float((predict_icl(chooser, dx_z, dy_z, qx_z, device) == law_e).mean())
    perm = rng.permutation(len(dx))
    m["shuffle_k_acc"] = float(
        (predict_icl(chooser, dx[perm], dy[perm], qx[rng.permutation(len(qx))], device) == law_e).mean()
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
    n_laws = len(LAWS)

    # Trajectory demos
    tdx_tr, tdy_tr, tqx_tr, ty_tr, tlaw_tr = make_traj_demo_batch(
        tok, ducks, train_slots, parent, args.n_train, N_DEMOS, rng
    )
    tdx_e, tdy_e, tqx_e, ty_e, tlaw_e = make_traj_demo_batch(
        tok, ducks, train_slots, parent, args.n_eval, N_DEMOS, rng
    )

    # Word-only glossary demos
    wdx_tr, wdy_tr, wqx_tr, wy_tr, wlaw_tr = make_word_only_batch(
        tok, ducks, train_slots, parent, args.n_train, N_DEMOS, rng
    )
    wdx_e, wdy_e, wqx_e, wy_e, wlaw_e = make_word_only_batch(
        tok, ducks, train_slots, parent, args.n_eval, N_DEMOS, rng
    )

    # Query-only / mode-bits
    qx_qo_tr, y_qo_tr, law_qo_tr = make_query_batch(
        tok, ducks, train_slots, parent, args.n_train, rng
    )
    qx_qo_e, y_qo_e, law_qo_e = make_query_batch(
        tok, ducks, train_slots, parent, args.n_eval, rng
    )

    _, a_g1 = gold_rollout(tok, parent, tqx_e, tlaw_e, 1)
    _, a_o = path_with_k(tok, parent, tqx_e, tlaw_e, 1)
    oracle_t1 = acc(a_o, a_g1)

    out: dict = {
        "shared": {
            "oracle_t1_addr": oracle_t1,
            "chance": 1.0 / n_laws,
            "mode_bits_banned_at_test_for_open_arms": True,
        },
    }

    # --- query_only ---
    torch.manual_seed(seed + 40)
    qo = QueryOnlyChooser(tok.d).to(device)
    train_clf(qo, qx_qo_tr, law_qo_tr, args.epochs_chooser, seed + 40, device)
    k_qo = predict_mode(qo, qx_qo_e, device)
    # query-only has no CondMiddle; middle_cos uses rebuild(k̂) as stand-in
    y_qo_hat, _, _, _, _ = apply_rebuild(tok, parent, qx_qo_e, k_qo)
    m_qo = path_metrics(tok, parent, qx_qo_e, law_qo_e, k_qo, y_qo_e, y_qo_hat)
    m_qo["zero_k_acc"] = float((predict_mode(qo, np.zeros_like(qx_qo_e), device) == law_qo_e).mean())
    m_qo["shuffle_k_acc"] = float(
        (predict_mode(qo, qx_qo_e[rng.permutation(len(qx_qo_e))], device) == law_qo_e).mean()
    )
    out["query_only"] = m_qo

    # --- mode_bits oracle (NOT open-k) ---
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
    y_mb_hat, _, _, _, _ = apply_rebuild(tok, parent, qx_qo_e, k_mb)
    m_mb = path_metrics(tok, parent, qx_qo_e, law_qo_e, k_mb, y_qo_e, y_mb_hat)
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

    # --- traj_demos: chooser + CondMiddle, mode banned ---
    torch.manual_seed(seed + 10)
    traj_ch = TrajDemoChooser(tok.d).to(device)
    train_icl(traj_ch, tdx_tr, tdy_tr, tqx_tr, tlaw_tr, args.epochs_chooser, seed + 10, device)
    torch.manual_seed(seed + 11)
    traj_mid = CondMiddle(tok.d).to(device)
    train_cond_middle(
        traj_mid, tqx_tr, ty_tr, tlaw_tr, args.epochs_middle, seed + 11, device, n_laws=n_laws
    )
    out["traj_demos"] = eval_demo_arm(
        tok, parent, traj_ch, traj_mid, tdx_e, tdy_e, tqx_e, ty_e, tlaw_e, device, rng
    )

    # --- word_only glossary: same architecture, demos lack L_k motion ---
    torch.manual_seed(seed + 20)
    word_ch = TrajDemoChooser(tok.d).to(device)
    train_icl(word_ch, wdx_tr, wdy_tr, wqx_tr, wlaw_tr, args.epochs_chooser, seed + 20, device)
    torch.manual_seed(seed + 21)
    word_mid = CondMiddle(tok.d).to(device)
    train_cond_middle(
        word_mid, wqx_tr, wy_tr, wlaw_tr, args.epochs_middle, seed + 21, device, n_laws=n_laws
    )
    out["word_only"] = eval_demo_arm(
        tok, parent, word_ch, word_mid, wdx_e, wdy_e, wqx_e, wy_e, wlaw_e, device, rng
    )

    frozen = bool(np.allclose(tok.mu, mu0) and np.allclose(tok.sigma, sig0))
    out["mu_sigma_frozen"] = bool(np.allclose(tok.mu, mu0) and np.allclose(tok.sigma, sig0))
    out["n_laws"] = n_laws
    out["lift"] = {
        "k_acc": float(out["traj_demos"]["k_acc"] - out["word_only"]["k_acc"]),
        "path_cos": float(out["traj_demos"]["path_cos"] - out["word_only"]["path_cos"]),
        "t1_addr": float(out["traj_demos"]["t1_addr"] - out["word_only"]["t1_addr"]),
    }
    return out


def mean_nested(runs):
    keys = ("shared", "lift") + ALL_ARMS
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
    open_banned = all(mean[arm].get("mode_bits_at_test", True) is False for arm in OPEN_ARMS)
    gates["open_arms_mode_bits_banned_at_test"] = {
        "value": 1.0 if open_banned else 0.0,
        "op": "==",
        "thr": 1.0,
        "pass": bool(open_banned),
    }
    lift_k = float(mean["lift"]["k_acc"])
    lift_cos = float(mean["lift"]["path_cos"])
    lift_t1 = float(mean["lift"]["t1_addr"])
    gates["traj_lifts_vs_word"] = {
        "value": lift_k,
        "op": ">=",
        "thr": 0.40,
        "pass": lift_k >= 0.40,
    }
    gates["traj_lifts_path_cos"] = {
        "value": lift_cos,
        "op": ">=",
        "thr": 0.08,
        "pass": lift_cos >= 0.08,
    }
    gates["traj_lifts_t1_addr"] = {
        "value": lift_t1,
        "op": ">=",
        "thr": 0.40,
        "pass": lift_t1 >= 0.40,
    }
    return gates


def arm_verdict(gates: dict, arm: str) -> str:
    shared = ("oracle_t1_addr", "mu_sigma_frozen", "open_arms_mode_bits_banned_at_test")
    if arm == "query_only":
        needed = ["query_only_k_acc", "oracle_t1_addr", "mu_sigma_frozen"]
    elif arm == "mode_bits":
        needed = ["mode_bits_k_acc", "mode_bits_not_open_k", "oracle_t1_addr", "mu_sigma_frozen"]
    elif arm == "traj_demos":
        needed = [n for n in gates if n.startswith("T_")] + list(shared) + [
            "traj_lifts_vs_word",
            "traj_lifts_path_cos",
            "traj_lifts_t1_addr",
        ]
    elif arm == "word_only":
        # PASS means the trap holds: word-only stays chance / low path addr
        needed = ["W_k_acc", "W_t1_addr", "oracle_t1_addr", "mu_sigma_frozen"]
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
    ap.add_argument("--epochs-middle", type=int, default=20)
    ap.add_argument("--n-seeds", type=int, default=2)
    ap.add_argument(
        "--out",
        default=str(root / "public" / "data" / "experiment_icl_semantic_motion.json"),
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
    pre["traj_lifts_vs_word"] = {"arm": "lift", "metric": "k_acc", "op": ">=", "thr": 0.40}
    pre["traj_lifts_path_cos"] = {"arm": "lift", "metric": "path_cos", "op": ">=", "thr": 0.08}
    pre["traj_lifts_t1_addr"] = {"arm": "lift", "metric": "t1_addr", "op": ">=", "thr": 0.40}

    runs = []
    for seed in range(args.n_seeds):
        print(f"=== seed {seed} ===", flush=True)
        m = run_seed(seed, args, device)
        runs.append({"seed": seed, "metrics": m})
        print(
            {
                "traj_k": round(m["traj_demos"]["k_acc"], 3),
                "traj_cos": round(m["traj_demos"]["path_cos"], 3),
                "word_k": round(m["word_only"]["k_acc"], 3),
                "word_cos": round(m["word_only"]["path_cos"], 3),
                "qo": round(m["query_only"]["k_acc"], 3),
                "mb": round(m["mode_bits"]["k_acc"], 3),
                "lift_k": round(m["lift"]["k_acc"], 3),
                "frozen": m["mu_sigma_frozen"],
            },
            flush=True,
        )

    metrics_list = [r["metrics"] for r in runs]
    mean = mean_nested(metrics_list)
    gates = score_gates(mean)
    arm_v = {arm: arm_verdict(gates, arm) for arm in ALL_ARMS}
    traj_ok = arm_v["traj_demos"] == "PASS"
    word_trap_ok = arm_v["word_only"] == "PASS"
    controls_ok = arm_v["query_only"] == "PASS" and arm_v["mode_bits"] == "PASS"
    overall = "PASS" if (traj_ok and word_trap_ok and controls_ok) else "FAIL"
    winner = "traj_demos" if traj_ok and word_trap_ok else None

    payload = {
        "title": "ICL semantic motion — trajectory demos vs word-only glossaries",
        "claim": (
            "Lattice trajectory ICL demos (x→rebuild under fixed L_k) recover k and lift "
            "path cos with chooser+CondMiddle; word-only glossary demos fail; mode bits banned."
        ),
        "device": str(device),
        "laws": list(LAWS),
        "n_demos": N_DEMOS,
        "pre_registered_gates": pre,
        "runs": runs,
        "mean": mean,
        "gates": gates,
        "arm_verdicts": arm_v,
        "open_arms": list(OPEN_ARMS),
        "winner": winner,
        "winner_note": (
            "traj_demos lift k/path_cos; word_only trap holds"
            if winner
            else "FAIL — traj did not lift or word-only did not stay chance"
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
                "path_cos": {
                    a: mean[a]["path_cos"] for a in ALL_ARMS if "path_cos" in mean[a]
                },
                "lift": mean["lift"],
            },
            indent=2,
        )
    )
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
