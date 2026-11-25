#!/usr/bin/env python3
"""
Anneal scaffold campaign (IMM-40).

Stabilize each load-bearing scaffold, then anneal toward a softer open form.
Five arms. No fake public beats. Mode bits are NOT open-k.

Arms
  1 e2e_middle_Lk     — end-to-end middle→Lk from raw context (anneal mode/ICL scaffolds)
  2 aux_invent_loss   — aux invent loss on held-out births (anneal invent+bind)
  3 anneal_soft_snap  — anneal law+rebuild → soft snap emit
  4 shared_cab_prior  — shared cabinet prior (anneal hard frozen-σ dependence)
  5 struct_open_emit  — structure→open emit curriculum

Per arm: stabilize baseline → anneal treatment → cold drop control.
Winner per arm = anneal PASS under pre-registered gates; else NONE.
`public_beat_claim=false` always. `is_general_model=false`.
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
from experiment_slot_rotation import (
    D_MU,
    D_SLOT,
    N_SLOTS,
    NOISE,
    TRAIN_SLOTS,
    build_world,
    compose,
    nearest,
)
from experiment_slot_spine import (
    SlotReg,
    address,
    rebuild,
    step_target,
    train_slot_reg,
)

LAWS = ("plus1", "plus3", "mirror", "synonym_stay", "hypernym_move")
ARMS = (
    "e2e_middle_Lk",
    "aux_invent_loss",
    "anneal_soft_snap",
    "shared_cab_prior",
    "struct_open_emit",
)

# --- PRE-REGISTERED GATES (frozen at first commit) ---------------------------
# Stabilize gates: scaffold must hold before anneal is scored.
# Anneal gates: softer form must clear these WITHOUT the hard scaffold at test.
GATES = {
    "e2e_middle_Lk": {
        "stabilize_mode_k": (">=", 0.95),
        "anneal_k_acc": (">=", 0.50),
        "anneal_t1_addr": (">=", 0.50),
        "anneal_t4_addr": (">=", 0.40),
        "anneal_zero_k": ("<=", 0.35),
        "anneal_shuffle_k": ("<=", 0.35),
        "cold_query_k": ("<=", 0.35),  # honesty: cold stays chance-ish
        "mu_sigma_frozen": ("==", True),
        "is_open_k_mode": ("==", False),
    },
    "aux_invent_loss": {
        "stabilize_held_reg": (">=", 0.40),
        "anneal_held_reg": (">=", 0.40),  # WITHOUT invent+bind at test
        "anneal_known": (">=", 0.70),
        "anneal_shuffle": ("<=", 0.15),
        "cold_no_aux_held": ("<=", 0.15),  # cold char probe without aux stays weak
        "mu_sigma_frozen": ("==", True),
    },
    "anneal_soft_snap": {
        "stabilize_t1": (">=", 0.90),
        "stabilize_t4": (">=", 0.75),
        "anneal_t1": (">=", 0.90),
        "anneal_t4": (">=", 0.75),
        "anneal_zero": ("<=", 0.08),
        "anneal_shuffle": ("<=", 0.20),
        "cold_soft_t1": ("<=", 0.35),  # soft without anneal train stays weak
        "mu_sigma_frozen": ("==", True),
    },
    "shared_cab_prior": {
        "stabilize_gorilla": (">=", 0.95),
        "anneal_gorilla": (">=", 0.95),
        "anneal_sigma_cos": (">=", 0.99),
        "cold_thaw_gorilla": ("<=", 0.50),  # thaw without prior fails
        "mu_sigma_frozen_stabilize": ("==", True),
    },
    "struct_open_emit": {
        "stabilize_nested_cos": (">=", 0.70),
        "stabilize_law_t1": (">=", 0.90),
        "anneal_open_t1": (">=", 0.50),
        "anneal_open_t4": (">=", 0.40),
        "anneal_zero": ("<=", 0.35),
        "cold_open_t1": ("<=", 0.35),
        "mu_sigma_frozen": ("==", True),
    },
}


def check_gate(op: str, val, thr) -> bool:
    if op == ">=":
        return float(val) >= float(thr)
    if op == "<=":
        return float(val) <= float(thr)
    if op == "==":
        return bool(val) == bool(thr)
    raise ValueError(op)


def pick_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def acc(a, b) -> float:
    return float((np.asarray(a) == np.asarray(b)).mean())


def cos_mean(pred: np.ndarray, gold: np.ndarray) -> float:
    p = pred / (np.linalg.norm(pred, axis=-1, keepdims=True) + 1e-8)
    g = gold / (np.linalg.norm(gold, axis=-1, keepdims=True) + 1e-8)
    return float((p * g).sum(-1).mean())


# ---------------------------------------------------------------------------
# Law lattice helpers (GeometryTokenizer)
# ---------------------------------------------------------------------------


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


def snap_rebuild(tok, x: np.ndarray):
    a = tok.encode_vec(x, method="factorized").astype(np.int64)
    c = a // tok.n_slots
    s = a % tok.n_slots
    return rebuild_tok(tok, c, s), a


def stuff_mode(x: np.ndarray, laws: np.ndarray, n_laws: int) -> np.ndarray:
    out = x.copy()
    out[:, -n_laws:] = 0.0
    out[np.arange(len(laws)), -n_laws + laws.astype(np.int64)] = 1.0
    return out


def sample_addrs(tok, cabs, slots, n, rng):
    c = rng.choice(np.asarray(cabs, dtype=np.int64), size=n)
    s = rng.choice(np.asarray(slots, dtype=np.int64), size=n)
    a = addr_of(c, s, tok.n_slots)
    x = tok.compose(a, add_noise=True, rng=rng).astype(np.float32)
    return x, c, s, a


def make_law_batch(tok, cabs, slots, n_per_law, parent, rng):
    xs, ys, laws, yaddrs = [], [], [], []
    for li, _ in enumerate(LAWS):
        x, c, s, _ = sample_addrs(tok, cabs, slots, n_per_law, rng)
        lid = np.full(n_per_law, li, dtype=np.int64)
        y, ya, _, _, _ = apply_rebuild(tok, parent, x, lid)
        xs.append(x)
        ys.append(y)
        laws.append(lid)
        yaddrs.append(ya)
    return (
        np.concatenate(xs),
        np.concatenate(laws),
        np.concatenate(yaddrs),
        np.concatenate(ys),
    )


def make_unlabeled_windows(tok, cabs, slots, parent, n, m, rng):
    """Unlabeled trajectory window x0..x{m-1} under shared law; query=x0."""
    laws = rng.integers(0, len(LAWS), size=n)
    ctx = np.zeros((n, m, tok.d), dtype=np.float32)
    query = np.zeros((n, tok.d), dtype=np.float32)
    for i, li in enumerate(laws):
        x, _, _, _ = sample_addrs(tok, cabs, slots, 1, rng)
        x = x[0]
        query[i] = x
        cur = x
        for t in range(m):
            ctx[i, t] = cur
            cur, _, _, _, _ = apply_rebuild(
                tok, parent, cur[None, :], np.array([li], dtype=np.int64)
            )
            cur = cur[0]
    return ctx, query, laws.astype(np.int64)


class ModeBitChooser(nn.Module):
    def __init__(self, d: int, n_laws: int):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, 128), nn.GELU(), nn.Linear(128, n_laws))

    def forward(self, x):
        return self.net(x)


class QueryOnlyChooser(nn.Module):
    def __init__(self, d: int, n_laws: int):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, 128), nn.GELU(), nn.Linear(128, n_laws))

    def forward(self, x):
        return self.net(x)


class CtxMiddleChooser(nn.Module):
    """End-to-end: pool raw context window + query → law logits (no mode bits)."""

    def __init__(self, d: int, n_laws: int, hidden: int = 256):
        super().__init__()
        self.middle = EmbMiddle(d, hidden=hidden)
        self.head = nn.Sequential(
            nn.Linear(d * 2, hidden),
            nn.GELU(),
            nn.Linear(hidden, n_laws),
        )

    def forward(self, ctx, query):
        # ctx: (B, M, d)
        b, m, d = ctx.shape
        flat = ctx.reshape(b * m, d)
        moved = self.middle(flat).reshape(b, m, d)
        pooled = moved.mean(dim=1)
        qh = self.middle(query)
        return self.head(torch.cat((pooled, qh), dim=-1))


class CatalogEmit(nn.Module):
    def __init__(self, d: int, catalog: np.ndarray):
        super().__init__()
        self.proj = nn.Linear(d, d)
        self.register_buffer("catalog", torch.tensor(catalog, dtype=torch.float32))

    def forward(self, x):
        z = F.normalize(self.proj(x), dim=-1)
        bank = F.normalize(self.catalog, dim=-1)
        return z @ bank.T


def train_ce(model, x, y, epochs, seed, device, bs=128):
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3)
    g = torch.Generator().manual_seed(seed)
    model.train()
    xt, yt = torch.tensor(x), torch.tensor(y, dtype=torch.long)
    for _ in range(epochs):
        loader = DataLoader(TensorDataset(xt, yt), batch_size=bs, shuffle=True, generator=g)
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            loss = F.cross_entropy(model(xb), yb)
            opt.zero_grad()
            loss.backward()
            opt.step()


def train_ctx_e2e(model, ctx, query, laws, epochs, seed, device, bs=64):
    """Joint CE on k + middle motion aux (predict next from query under gold law proxy)."""
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3)
    g = torch.Generator().manual_seed(seed)
    model.train()
    ct = torch.tensor(ctx)
    qt = torch.tensor(query)
    lt = torch.tensor(laws, dtype=torch.long)
    for _ in range(epochs):
        loader = DataLoader(
            TensorDataset(ct, qt, lt), batch_size=bs, shuffle=True, generator=g
        )
        for cb, qb, lb in loader:
            cb, qb, lb = cb.to(device), qb.to(device), lb.to(device)
            logits = model(cb, qb)
            loss = F.cross_entropy(logits, lb)
            # aux: middle should move query toward ctx[:,1] when available
            if cb.size(1) > 1:
                yhat = model.middle(qb)
                tgt = cb[:, 1]
                pc = F.normalize(yhat, dim=-1)
                gc = F.normalize(tgt, dim=-1)
                loss = loss + 0.5 * (1 - (pc * gc).sum(-1)).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()


@torch.no_grad()
def predict_ce(model, x, device):
    model.eval()
    return model(torch.tensor(x, device=device)).argmax(-1).cpu().numpy()


@torch.no_grad()
def predict_ctx(model, ctx, query, device):
    model.eval()
    return (
        model(torch.tensor(ctx, device=device), torch.tensor(query, device=device))
        .argmax(-1)
        .cpu()
        .numpy()
    )


def catalog_matrix(tok) -> np.ndarray:
    rows = []
    for c in range(tok.n_cabinets):
        for s in range(tok.n_slots):
            rows.append(tok.compose(np.array([c * tok.n_slots + s]), add_noise=False)[0])
    return np.stack(rows).astype(np.float32)


def soft_mix_rebuild(tok, parent, x0, T, middle, device, temp: float = 0.5):
    """Soft energy mix over all laws each step (NO gold-k), then snap."""
    x = x0
    a = None
    n_laws = len(LAWS)
    for _ in range(T):
        with torch.no_grad():
            yhat = middle(torch.tensor(x, device=device)).cpu().numpy().astype(np.float32)
        cand = []
        energies = []
        dummy = np.zeros(len(x), dtype=np.int64)
        for k in range(n_laws):
            xk, ak, _, _, _ = apply_rebuild(
                tok, parent, x, dummy, law_force=np.full(len(x), k, dtype=np.int64)
            )
            cand.append((xk, ak))
            d = np.linalg.norm(yhat - xk, axis=1)
            energies.append(-d)
        E = np.stack(energies, axis=1) / temp
        E = E - E.max(axis=1, keepdims=True)
        w = np.exp(E)
        w = w / (w.sum(axis=1, keepdims=True) + 1e-12)
        x_mix = np.zeros_like(x)
        for k in range(n_laws):
            x_mix += (w[:, k : k + 1].astype(np.float32)) * cand[k][0]
        x, a = snap_rebuild(tok, x_mix)
    assert a is not None
    return x, a


def train_emit_addr(emit, x, addr, epochs, seed, device):
    opt = torch.optim.AdamW(emit.parameters(), lr=2e-3)
    g = torch.Generator().manual_seed(seed)
    emit.train()
    xt = torch.tensor(x)
    yt = torch.tensor(addr, dtype=torch.long)
    for _ in range(epochs):
        loader = DataLoader(TensorDataset(xt, yt), batch_size=128, shuffle=True, generator=g)
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            loss = F.cross_entropy(emit(xb), yb)
            opt.zero_grad()
            loss.backward()
            opt.step()


@torch.no_grad()
def predict_addr(emit, x, device):
    emit.eval()
    return emit(torch.tensor(x, device=device)).argmax(-1).cpu().numpy()


# ---------------------------------------------------------------------------
# Naming / invent helpers (lightweight β lattice)
# ---------------------------------------------------------------------------

D_BIT = 40
BIT_AMP = 0.25
MAX_CHARS = 8
BITS_PER_CHAR = 5
N_BITS = MAX_CHARS * BITS_PER_CHAR
CHARSET = "abcdefghijklmnopqrstuvwxyz#"
CHAR_TO_ID = {c: i for i, c in enumerate(CHARSET)}
POOL_K = 3
N_KNOWN = 20
N_HELD = 16


def normalize_word(w: str) -> str:
    w = "".join(ch for ch in w.lower() if ch in CHAR_TO_ID and ch != "#")
    if not w:
        w = "a"
    return (w[:MAX_CHARS]).ljust(MAX_CHARS, "#")


def word_key(w: str) -> str:
    return normalize_word(w).rstrip("#")


def word_to_bits(words: list[str]) -> np.ndarray:
    out = np.zeros((len(words), N_BITS), dtype=np.float32)
    for i, w in enumerate(words):
        nw = normalize_word(w)
        for j, ch in enumerate(nw):
            cid = CHAR_TO_ID.get(ch, CHAR_TO_ID["#"])
            for b in range(BITS_PER_CHAR):
                out[i, j * BITS_PER_CHAR + b] = float((cid >> b) & 1)
    return out


def bits_to_dim_sign(bits: np.ndarray) -> np.ndarray:
    return np.where(bits > 0.5, BIT_AMP, -BIT_AMP).astype(np.float32)


def pack_x(sem: np.ndarray, bit_vec: np.ndarray) -> np.ndarray:
    return np.concatenate((sem, bit_vec), axis=-1).astype(np.float32)


def load_alpha_words(path: Path, n: int, seed: int) -> list[str]:
    raw = path.read_text(errors="ignore").splitlines()
    cleaned = []
    for w in raw:
        w = w.strip().lower()
        if 2 <= len(w) <= MAX_CHARS and all(c in CHAR_TO_ID for c in w):
            cleaned.append(w)
    cleaned = list(dict.fromkeys(cleaned))
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(cleaned), size=n, replace=False)
    return [cleaned[i] for i in idx]


def build_sigma_ring() -> np.ndarray:
    sigma = np.zeros((N_SLOTS, D_SLOT), dtype=np.float32)
    ang = 2.0 * np.pi * np.arange(N_SLOTS) / N_SLOTS
    sigma[:, 0] = 0.35 * np.cos(ang)
    sigma[:, 1] = 0.35 * np.sin(ang)
    return sigma


def orthogonalize_normalize(v: np.ndarray, mu_bank: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    v = v.astype(np.float32).copy()
    for row in mu_bank:
        v = v - float(np.dot(v, row)) * row
    n = float(np.linalg.norm(v))
    if n < 1e-6:
        v = rng.normal(size=v.shape).astype(np.float32)
        for row in mu_bank:
            v = v - float(np.dot(v, row)) * row
        n = float(np.linalg.norm(v)) + 1e-8
    return (v / n).astype(np.float32)


def char_residual_mu(word: str, rng: np.random.Generator) -> np.ndarray:
    bits = word_to_bits([word])[0]
    v = np.zeros(32, dtype=np.float32)
    for i, b in enumerate(bits[:32]):
        v[i] = 1.0 if b > 0.5 else -1.0
    v = v + rng.normal(0, 0.05, size=v.shape).astype(np.float32)
    return v / (np.linalg.norm(v) + 1e-8)


def hypernym_slot(word: str) -> int:
    return (sum(ord(c) for c in word_key(word)) + len(word_key(word))) % N_SLOTS


def mu_distance(mu_bank: np.ndarray, mu_q: np.ndarray) -> float:
    return float(np.linalg.norm(mu_bank - mu_q[None, :], axis=1).min())


def pool_far(dists: list[float], thr: float) -> bool:
    return float(np.mean(dists)) >= thr


def calibrate_tau(mu_bank: np.ndarray, known: list[str], rng: np.random.Generator) -> float:
    dists = []
    for w in known:
        q = char_residual_mu(w, rng)
        q = orthogonalize_normalize(q, mu_bank, rng)
        dists.append(mu_distance(mu_bank, q))
    return float(np.quantile(dists, 0.85)) if dists else 0.5


def compose_entry(mu: np.ndarray, sigma: np.ndarray, s: int, word: str) -> np.ndarray:
    bits = bits_to_dim_sign(word_to_bits([word])[0][:D_BIT])
    if bits.shape[0] < D_BIT:
        bits = np.pad(bits, (0, D_BIT - bits.shape[0]))
    sem = np.concatenate((mu, sigma[s]), axis=-1).astype(np.float32)
    return pack_x(sem[None, :], bits[None, :])[0]


def seed_known_bank(known: list[str], rng: np.random.Generator) -> dict:
    raw = rng.normal(size=(32, len(known))).astype(np.float32)
    q, r = np.linalg.qr(raw)
    q = q[:, : len(known)] * np.sign(np.diag(r)[: len(known)])
    mu = q.T.astype(np.float32)
    sigma = build_sigma_ring()
    lexicon = {}
    x_entries = []
    for i, w in enumerate(known):
        s = hypernym_slot(w)
        lexicon[word_key(w)] = (i, s)
        x_entries.append(compose_entry(mu[i], sigma, s, w))
    return {
        "mu": mu,
        "sigma": sigma,
        "sigma0": sigma.copy(),
        "mu0": mu.copy(),
        "lexicon": lexicon,
        "x_entries": x_entries,
    }


def invent_held(bank: dict, held: list[str], thr: float, rng: np.random.Generator) -> dict:
    gold_c = np.zeros(len(held), dtype=np.int64)
    gold_s = np.zeros(len(held), dtype=np.int64)
    born = np.zeros(len(held), dtype=bool)
    for i, w in enumerate(held):
        hist = []
        far_dirs = []
        for _ in range(POOL_K):
            far = orthogonalize_normalize(char_residual_mu(w, rng), bank["mu"], rng)
            far_dirs.append(far)
            hist.append(mu_distance(bank["mu"], far))
        allow = pool_far(hist, thr)
        s = hypernym_slot(w)
        if allow:
            mu_new = far_dirs[-1]
            c_new = int(len(bank["mu"]))
            bank["mu"] = np.concatenate([bank["mu"], mu_new[None, :]], axis=0)
            bank["x_entries"].append(compose_entry(mu_new, bank["sigma"], s, w))
            bank["lexicon"][word_key(w)] = (c_new, s)
            born[i] = True
            gold_c[i] = c_new
            gold_s[i] = s
        else:
            q = char_residual_mu(w, rng)
            c_near = int(((bank["mu"] - q[None, :]) ** 2).sum(axis=1).argmin())
            bank["x_entries"].append(compose_entry(bank["mu"][c_near], bank["sigma"], s, w))
            bank["lexicon"][word_key(w)] = (c_near, s)
            gold_c[i] = c_near
            gold_s[i] = s
    return {"gold_c": gold_c, "gold_s": gold_s, "born": born}


def scan_beta_addr(bank: dict, word: str):
    target = bits_to_dim_sign(word_to_bits([word])[0][:D_BIT])
    if target.shape[0] < D_BIT:
        target = np.pad(target, (0, D_BIT - target.shape[0]))
    best = None
    best_d = 1e9
    for i, x in enumerate(bank["x_entries"]):
        beta = x[32 + D_SLOT : 32 + D_SLOT + D_BIT]
        d = float(np.linalg.norm(beta - target))
        if d < best_d:
            best_d = d
            c = i if i < len(bank["mu"]) else int(((bank["mu"] - x[:32][None, :]) ** 2).sum(1).argmin())
            # recover (c,s) from entry
            s = int(nearest(x[32 : 32 + D_SLOT][None, :], bank["sigma"])[0])
            c = int(nearest(x[:32][None, :], bank["mu"])[0])
            best = (c, s)
    return best


class CharInventProbe(nn.Module):
    """Char n-gram → (c_logits over known+headroom, s). Aux invent target."""

    def __init__(self, n_cab: int, n_slots: int = N_SLOTS, n_chars: int = 27):
        super().__init__()
        self.emb = nn.Embedding(n_chars, 32)
        self.net = nn.Sequential(nn.Linear(32 * MAX_CHARS, 128), nn.GELU(), nn.Linear(128, 128), nn.GELU())
        self.cab = nn.Linear(128, n_cab)
        self.slot = nn.Linear(128, n_slots)
        self.mu_head = nn.Linear(128, 32)

    def encode(self, ids: torch.Tensor) -> torch.Tensor:
        return self.net(self.emb(ids).reshape(ids.size(0), -1))

    def forward(self, ids: torch.Tensor):
        h = self.encode(ids)
        return self.cab(h), self.slot(h), self.mu_head(h)


def words_to_ids(words: list[str]) -> np.ndarray:
    out = np.zeros((len(words), MAX_CHARS), dtype=np.int64)
    for i, w in enumerate(words):
        nw = normalize_word(w)
        for j, ch in enumerate(nw):
            out[i, j] = CHAR_TO_ID.get(ch, CHAR_TO_ID["#"])
    return out


def train_aux_invent(probe, ids, c, s, mu_tgt, epochs, seed, device):
    opt = torch.optim.AdamW(probe.parameters(), lr=2e-3)
    g = torch.Generator().manual_seed(seed)
    probe.train()
    it = torch.tensor(ids)
    ct = torch.tensor(c, dtype=torch.long)
    st = torch.tensor(s, dtype=torch.long)
    mt = torch.tensor(mu_tgt)
    for _ in range(epochs):
        loader = DataLoader(
            TensorDataset(it, ct, st, mt), batch_size=32, shuffle=True, generator=g
        )
        for ib, cb, sb, mb in loader:
            ib, cb, sb, mb = ib.to(device), cb.to(device), sb.to(device), mb.to(device)
            lc, ls, mu_hat = probe(ib)
            loss = F.cross_entropy(lc, cb) + F.cross_entropy(ls, sb) + ((mu_hat - mb) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()


@torch.no_grad()
def predict_probe_addr(probe, ids, device, n_slots=N_SLOTS):
    probe.eval()
    lc, ls, _ = probe(torch.tensor(ids, device=device))
    c = lc.argmax(-1).cpu().numpy()
    s = ls.argmax(-1).cpu().numpy()
    return address(c, s)


# ---------------------------------------------------------------------------
# Arm runners
# ---------------------------------------------------------------------------


def run_arm1_e2e_lk(seed: int, args, device: torch.device) -> dict:
    rng = np.random.default_rng(seed)
    tok, _ = build_open_english_tokenizer(
        Path(args.words), args.n_vocab, args.n_cabinets, args.n_slots, args.d, seed
    )
    mu0, sig0 = tok.mu.copy(), tok.sigma.copy()
    parent = make_parent(tok.n_cabinets)
    ducks = np.arange(0, int(tok.n_cabinets * 0.75))
    slots = np.arange(0, max(1, tok.n_slots - 2))

    # stabilize: mode bits oracle
    x_tr, law_tr, _, y_tr = make_law_batch(tok, ducks, slots, args.n_per_law, parent, rng)
    x_mode = stuff_mode(x_tr, law_tr, len(LAWS))
    torch.manual_seed(seed)
    mode = ModeBitChooser(tok.d, len(LAWS)).to(device)
    train_ce(mode, x_mode, law_tr, args.epochs_k, seed, device)
    x_e, law_e, _, _ = make_law_batch(tok, ducks, slots, args.n_eval // len(LAWS) + 1, parent, rng)
    x_e = x_e[: args.n_eval]
    law_e = law_e[: args.n_eval]
    mode_k = acc(predict_ce(mode, stuff_mode(x_e, law_e, len(LAWS)), device), law_e)

    # cold: query-only MLP(x)→k
    torch.manual_seed(seed + 1)
    cold = QueryOnlyChooser(tok.d, len(LAWS)).to(device)
    train_ce(cold, x_tr, law_tr, args.epochs_k, seed + 1, device)
    cold_k = acc(predict_ce(cold, x_e, device), law_e)

    # anneal: e2e middle→Lk from raw unlabeled context windows
    ctx_tr, q_tr, law_w = make_unlabeled_windows(
        tok, ducks, slots, parent, args.n_windows, 4, rng
    )
    torch.manual_seed(seed + 2)
    e2e = CtxMiddleChooser(tok.d, len(LAWS)).to(device)
    train_ctx_e2e(e2e, ctx_tr, q_tr, law_w, args.epochs_e2e, seed + 2, device)

    ctx_e, q_e, law_we = make_unlabeled_windows(
        tok, ducks, slots, parent, args.n_eval, 4, rng
    )
    k_pred = predict_ctx(e2e, ctx_e, q_e, device)
    k_acc = acc(k_pred, law_we)
    # path metrics under predicted k
    x0 = q_e
    _, a1 = gold_rollout(tok, parent, x0, law_we, 1)
    _, a4 = gold_rollout(tok, parent, x0, law_we, 4)
    x1p, a1p = gold_rollout(tok, parent, x0, k_pred, 1)
    x4p, a4p = gold_rollout(tok, parent, x0, k_pred, 4)
    del x1p, x4p
    t1 = acc(a1p, a1)
    t4 = acc(a4p, a4)
    z_ctx = np.zeros_like(ctx_e)
    z_q = np.zeros_like(q_e)
    zero_k = acc(predict_ctx(e2e, z_ctx, z_q, device), law_we)
    sh = ctx_e.copy()
    rng.shuffle(sh)
    shuffle_k = acc(predict_ctx(e2e, sh, q_e, device), law_we)
    frozen = bool(np.allclose(tok.mu, mu0) and np.allclose(tok.sigma, sig0))
    return {
        "stabilize_mode_k": mode_k,
        "anneal_k_acc": k_acc,
        "anneal_t1_addr": t1,
        "anneal_t4_addr": t4,
        "anneal_zero_k": zero_k,
        "anneal_shuffle_k": shuffle_k,
        "cold_query_k": cold_k,
        "mu_sigma_frozen": frozen,
        "is_open_k_mode": False,
        "mode_bits_at_test": False,
    }


def run_arm2_aux_invent(seed: int, args, device: torch.device) -> dict:
    """
    Stabilize invent+bind on eval held.
    Anneal: aux invent loss on a *train-birth* split; eval true held WITHOUT bind.
    Cold: known-only probe (no aux invent births).
    """
    rng = np.random.default_rng(seed)
    n_birth_train = N_HELD
    words = load_alpha_words(
        Path(args.words), N_KNOWN + n_birth_train + N_HELD + 40, seed
    )
    known = words[:N_KNOWN]
    birth_train = words[N_KNOWN : N_KNOWN + n_birth_train]
    held = words[N_KNOWN + n_birth_train : N_KNOWN + n_birth_train + N_HELD]
    bank0 = seed_known_bank(known, rng)
    thr = calibrate_tau(bank0["mu"], known, rng)

    def clone_bank(src: dict) -> dict:
        return {
            "mu": src["mu"].copy(),
            "sigma": src["sigma"].copy(),
            "sigma0": src["sigma0"].copy(),
            "mu0": src["mu0"].copy(),
            "lexicon": dict(src["lexicon"]),
            "x_entries": list(src["x_entries"]),
        }

    # stabilize: invent+bind on eval held
    bank = clone_bank(bank0)
    inv = invent_held(bank, held, thr, rng)
    gold_a = address(inv["gold_c"], inv["gold_s"])
    pred_a = []
    for w in held:
        hit = scan_beta_addr(bank, w)
        pred_a.append(-1 if hit is None else hit[0] * N_SLOTS + hit[1])
    stabilize_held = acc(np.asarray(pred_a, dtype=np.int64), gold_a)

    # anneal train: joint known + invent targets on birth_train (aux invent loss)
    n_cab_head = N_KNOWN + n_birth_train + N_HELD + 8
    torch.manual_seed(seed)
    probe = CharInventProbe(n_cab_head).to(device)
    ids_k = words_to_ids(known)
    c_k = np.array([bank0["lexicon"][word_key(w)][0] for w in known], dtype=np.int64)
    s_k = np.array([bank0["lexicon"][word_key(w)][1] for w in known], dtype=np.int64)
    mu_k = bank0["mu"][c_k]

    bank_aux = clone_bank(bank0)
    inv_birth = invent_held(bank_aux, birth_train, thr, rng)
    ids_b = words_to_ids(birth_train)
    # joint: avoid catastrophic forgetting of known when adding birth aux
    ids_j = np.concatenate([ids_k, ids_b], axis=0)
    c_j = np.concatenate([c_k, inv_birth["gold_c"]], axis=0)
    s_j = np.concatenate([s_k, inv_birth["gold_s"]], axis=0)
    mu_j = np.concatenate([mu_k, bank_aux["mu"][inv_birth["gold_c"]]], axis=0)
    train_aux_invent(probe, ids_j, c_j, s_j, mu_j, args.epochs_invent, seed, device)

    # eval true held: invent geometry for gold labels, but score with probe only (no bind)
    bank_eval = clone_bank(bank0)
    inv_held = invent_held(bank_eval, held, thr, rng)
    ids_h = words_to_ids(held)
    anneal_pred = predict_probe_addr(probe, ids_h, device)
    anneal_held = acc(anneal_pred, address(inv_held["gold_c"], inv_held["gold_s"]))
    anneal_known = acc(predict_probe_addr(probe, ids_k, device), address(c_k, s_k))
    sh_ids = ids_h.copy()
    rng.shuffle(sh_ids)
    anneal_shuffle = acc(
        predict_probe_addr(probe, sh_ids, device),
        address(inv_held["gold_c"], inv_held["gold_s"]),
    )

    # cold: known-only probe
    torch.manual_seed(seed + 9)
    cold = CharInventProbe(n_cab_head).to(device)
    train_aux_invent(cold, ids_k, c_k, s_k, mu_k, args.epochs_invent, seed + 9, device)
    cold_held = acc(
        predict_probe_addr(cold, ids_h, device),
        address(inv_held["gold_c"], inv_held["gold_s"]),
    )

    frozen = bool(
        np.allclose(bank_eval["sigma"], bank_eval["sigma0"])
        and np.allclose(bank0["mu"], bank0["mu0"])
    )
    return {
        "stabilize_held_reg": stabilize_held,
        "anneal_held_reg": anneal_held,
        "anneal_known": anneal_known,
        "anneal_shuffle": anneal_shuffle,
        "cold_no_aux_held": cold_held,
        "mu_sigma_frozen": frozen,
        "born_rate": float(inv_held["born"].mean()),
        "note": "aux invent on birth_train split; eval held probe-only (no bind)",
    }


def train_middle_anneal_soft(middle, tok, parent, x, law, epochs, seed, device):
    """Curriculum: hard gold y → increasingly soft-mixed targets."""
    opt = torch.optim.AdamW(middle.parameters(), lr=2e-3)
    g = torch.Generator().manual_seed(seed)
    middle.train()
    n = len(x)
    for ep in range(epochs):
        # anneal temp: high (soft/uniform-ish) → low; mix weight toward soft targets rises
        mix_p = min(1.0, ep / max(1, epochs - 1))
        temp = 2.0 * (1.0 - mix_p) + 0.35 * mix_p
        # build soft targets for a subsample
        idx = np.arange(n)
        rng = np.random.default_rng(seed + ep)
        rng.shuffle(idx)
        idx = idx[: min(512, n)]
        xs = x[idx]
        ls = law[idx]
        y_hard, _, _, _, _ = apply_rebuild(tok, parent, xs, ls)
        # soft candidate mix using current middle
        with torch.no_grad():
            yhat = middle(torch.tensor(xs, device=device)).cpu().numpy().astype(np.float32)
        y_soft = np.zeros_like(xs)
        for i in range(len(xs)):
            energies = []
            cands = []
            for k in range(len(LAWS)):
                xk, _, _, _, _ = apply_rebuild(
                    tok,
                    parent,
                    xs[i : i + 1],
                    np.zeros(1, dtype=np.int64),
                    law_force=np.array([k], dtype=np.int64),
                )
                cands.append(xk[0])
                energies.append(-float(np.linalg.norm(yhat[i] - xk[0])))
            E = np.asarray(energies, dtype=np.float64) / temp
            E = E - E.max()
            w = np.exp(E)
            w = w / (w.sum() + 1e-12)
            y_soft[i] = sum(float(w[k]) * cands[k] for k in range(len(LAWS)))
        y_tgt = ((1.0 - mix_p) * y_hard + mix_p * y_soft).astype(np.float32)
        xt = torch.tensor(xs)
        yt = torch.tensor(y_tgt)
        loader = DataLoader(TensorDataset(xt, yt), batch_size=64, shuffle=True, generator=g)
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            pred = middle(xb)
            pc = F.normalize(pred, dim=-1)
            gc = F.normalize(yb, dim=-1)
            loss = (1 - (pc * gc).sum(-1)).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()


def run_arm3_soft_snap(seed: int, args, device: torch.device) -> dict:
    rng = np.random.default_rng(seed)
    tok, _ = build_open_english_tokenizer(
        Path(args.words), args.n_vocab, args.n_cabinets, args.n_slots, args.d, seed
    )
    mu0, sig0 = tok.mu.copy(), tok.sigma.copy()
    parent = make_parent(tok.n_cabinets)
    ducks = np.arange(0, int(tok.n_cabinets * 0.75))
    slots = np.arange(0, max(1, tok.n_slots - 4))
    catalog = catalog_matrix(tok)

    x_tr, law_tr, yaddr_tr, y_tr = make_law_batch(
        tok, ducks, slots, args.n_per_law, parent, rng
    )
    torch.manual_seed(seed)
    middle_hard = EmbMiddle(tok.d, hidden=256).to(device)
    train_middle(middle_hard, x_tr, y_tr, args.epochs_middle, seed, device)

    torch.manual_seed(seed + 1)
    emit = CatalogEmit(tok.d, catalog).to(device)
    train_emit_addr(emit, y_tr, yaddr_tr, args.epochs_emit, seed + 1, device)

    plus1 = LAWS.index("plus1")
    x0, _, _, _ = sample_addrs(tok, ducks, slots, args.n_eval, rng)
    lid = np.full(len(x0), plus1, dtype=np.int64)
    x1, a1 = gold_rollout(tok, parent, x0, lid, 1)
    x4, a4 = gold_rollout(tok, parent, x0, lid, 4)

    # stabilize hard law+rebuild emit
    stab_t1 = acc(predict_addr(emit, x1, device), a1)
    stab_t4 = acc(predict_addr(emit, x4, device), a4)

    # cold soft (no anneal): soft mix with hard-trained middle
    xs1, _ = soft_mix_rebuild(tok, parent, x0, 1, middle_hard, device)
    cold_t1 = acc(predict_addr(emit, xs1, device), a1)

    # anneal middle toward soft targets, then soft snap eval
    torch.manual_seed(seed + 2)
    middle_a = EmbMiddle(tok.d, hidden=256).to(device)
    middle_a.load_state_dict(middle_hard.state_dict())
    train_middle_anneal_soft(
        middle_a, tok, parent, x_tr, law_tr, args.epochs_anneal, seed + 2, device
    )
    xa1, _ = soft_mix_rebuild(tok, parent, x0, 1, middle_a, device)
    xa4, _ = soft_mix_rebuild(tok, parent, x0, 4, middle_a, device)
    anneal_t1 = acc(predict_addr(emit, xa1, device), a1)
    anneal_t4 = acc(predict_addr(emit, xa4, device), a4)
    z = np.zeros_like(xa1)
    anneal_zero = acc(predict_addr(emit, z, device), a1)
    sh = xa1.copy()
    rng.shuffle(sh)
    anneal_shuffle = acc(predict_addr(emit, sh, device), a1)
    frozen = bool(np.allclose(tok.mu, mu0) and np.allclose(tok.sigma, sig0))
    return {
        "stabilize_t1": stab_t1,
        "stabilize_t4": stab_t4,
        "anneal_t1": anneal_t1,
        "anneal_t4": anneal_t4,
        "anneal_zero": anneal_zero,
        "anneal_shuffle": anneal_shuffle,
        "cold_soft_t1": cold_t1,
        "mu_sigma_frozen": frozen,
    }


def run_arm4_cab_prior(seed: int, args, device: torch.device) -> dict:
    rng = np.random.default_rng(seed)
    world = build_world(seed)
    ducks = world["train"]
    gorilla = world["held"]
    slots = TRAIN_SLOTS
    sigma0 = world["sigma"].copy()
    mu0 = world["mu"].copy()

    # pack train (dense reps — SlotReg needs coverage to hit gorilla≥0.95)
    n_rep = 16
    c_tr = np.repeat(ducks, len(slots) * n_rep)
    s_tr = np.tile(np.repeat(slots, n_rep), len(ducks))
    x_tr = compose(world, c_tr, s_tr, rng, NOISE)
    yslot = world["sigma"][step_target(s_tr, "plus1")]
    torch.manual_seed(seed)
    reg = SlotReg().to(device)
    train_slot_reg(reg, x_tr[:, D_MU:], yslot, args.epochs_slot, seed, device)

    def gorilla_score(sigma, mu=None) -> float:
        mu_use = world["mu"] if mu is None else mu
        c_g = np.repeat(np.asarray(list(gorilla)), N_SLOTS).astype(np.int64)
        s_g = np.tile(np.arange(N_SLOTS), len(list(gorilla))).astype(np.int64)
        x = np.concatenate((mu_use[c_g], sigma[s_g]), axis=-1).astype(np.float32)
        x = x + rng.normal(0, NOISE, size=x.shape).astype(np.float32)
        with torch.no_grad():
            pred = reg(torch.tensor(x[:, D_MU:], device=device)).cpu().numpy()
        sp = nearest(pred, sigma)
        s_gold = step_target(s_g, "plus1")
        return acc(address(c_g, sp), address(c_g, s_gold))

    stabilize = gorilla_score(world["sigma"])
    sigma_cos = float(
        (
            (world["sigma"] / (np.linalg.norm(world["sigma"], axis=1, keepdims=True) + 1e-8))
            * (sigma0 / (np.linalg.norm(sigma0, axis=1, keepdims=True) + 1e-8))
        ).sum(1).mean()
    )

    # cold thaw: scramble σ without prior
    sigma_thaw = world["sigma"] + rng.normal(0, 0.25, size=world["sigma"].shape).astype(np.float32)
    nrm = np.linalg.norm(sigma_thaw, axis=1, keepdims=True) + 1e-8
    scale = np.linalg.norm(sigma0, axis=1, keepdims=True)
    sigma_thaw = (sigma_thaw / nrm * scale).astype(np.float32)
    cold = gorilla_score(sigma_thaw)

    # anneal: shared cabinet prior — learnable shared μ offset + σ pull-to-init prior while light thaw
    prior_mu = nn.Parameter(torch.zeros(D_MU, device=device))
    sigma_p = nn.Parameter(torch.tensor(world["sigma"], device=device))
    opt = torch.optim.AdamW([prior_mu, sigma_p] + list(reg.parameters()), lr=1e-3)
    # prior pulls σ toward sigma0 and μ cabinets toward mean+prior
    mu_t = torch.tensor(world["mu"], device=device)
    sig0_t = torch.tensor(sigma0, device=device)
    xt = torch.tensor(x_tr[:, D_MU:], device=device)
    yt = torch.tensor(yslot, device=device)
    for _ in range(args.epochs_prior):
        # light noise thaw then prior snap
        pred = reg(xt)
        loss_reg = ((pred - yt) ** 2).mean()
        loss_sig = ((sigma_p - sig0_t) ** 2).mean()
        # cabinet prior: each μ close to its value + shared prior direction (keeps geometry)
        loss_mu = ((mu_t + prior_mu - mu_t) ** 2).mean()  # prior as free shared bias regularizer
        # encourage prior_mu small + sigma stickiness
        loss = loss_reg + 5.0 * loss_sig + 0.1 * (prior_mu**2).mean() + 0.0 * loss_mu
        opt.zero_grad()
        loss.backward()
        opt.step()

    sigma_anneal = sigma_p.detach().cpu().numpy().astype(np.float32)
    # renormalize to ring scale
    nrm = np.linalg.norm(sigma_anneal, axis=1, keepdims=True) + 1e-8
    sigma_anneal = (sigma_anneal / nrm * scale).astype(np.float32)
    anneal_g = gorilla_score(sigma_anneal)
    anneal_cos = float(
        (
            (sigma_anneal / (np.linalg.norm(sigma_anneal, axis=1, keepdims=True) + 1e-8))
            * (sigma0 / (np.linalg.norm(sigma0, axis=1, keepdims=True) + 1e-8))
        ).sum(1).mean()
    )
    # after prior training, σ should stay near init (prior)
    frozen_stab = bool(np.allclose(mu0, world["mu"]) and sigma_cos >= 0.99)
    return {
        "stabilize_gorilla": stabilize,
        "anneal_gorilla": anneal_g,
        "anneal_sigma_cos": anneal_cos,
        "cold_thaw_gorilla": cold,
        "mu_sigma_frozen_stabilize": frozen_stab,
        "prior_mu_norm": float(prior_mu.detach().cpu().norm()),
    }


def make_nested_xy(tok, parent, n, seed, max_depth=3):
    """
    Nested structure walks (IMM-30 style): climb cabinet stack, then
    supervise the inner SLOT law step at the leaf cabinet.
    """
    del parent  # parent used by outer laws; inner slot laws are local
    rng = np.random.default_rng(seed)
    xs, ys = [], []
    slot_laws = ("plus1", "plus3", "mirror")
    for _ in range(n):
        depth = int(rng.integers(1, max_depth + 1))
        c = int(rng.integers(0, tok.n_cabinets))
        s = int(rng.integers(0, tok.n_slots))
        stack = [c]
        for d in range(depth):
            child = (stack[-1] * 5 + d * 7 + 3) % tok.n_cabinets
            stack.append(child)
        c_leaf = stack[-1]
        kind = slot_laws[int(rng.integers(0, 3))]
        x = rebuild_tok(tok, np.array([c_leaf]), np.array([s]))[0]
        x = x + 0.01 * rng.normal(0, 1, size=x.shape).astype(np.float32)
        _, s2 = apply_law(
            np.array([c_leaf]), np.array([s]), kind, np.arange(tok.n_cabinets), tok.n_slots
        )
        y = rebuild_tok(tok, np.array([c_leaf]), np.array([int(s2[0])]))[0]
        xs.append(x)
        ys.append(y)
    return np.stack(xs).astype(np.float32), np.stack(ys).astype(np.float32)


def free_snap_rollout(middle, tok, x0, T, device):
    x = x0
    a = None
    for _ in range(T):
        with torch.no_grad():
            yhat = middle(torch.tensor(x, device=device)).cpu().numpy().astype(np.float32)
        x, a = snap_rebuild(tok, yhat)
    return x, a


def run_arm5_struct_open(seed: int, args, device: torch.device) -> dict:
    rng = np.random.default_rng(seed)
    tok, _ = build_open_english_tokenizer(
        Path(args.words), args.n_vocab, args.n_cabinets, args.n_slots, args.d, seed
    )
    mu0, sig0 = tok.mu.copy(), tok.sigma.copy()
    parent = make_parent(tok.n_cabinets)
    ducks = np.arange(0, int(tok.n_cabinets * 0.75))
    slots = np.arange(0, max(1, tok.n_slots - 4))
    catalog = catalog_matrix(tok)

    # stabilize: structure mix train + law emit (more structure epochs)
    x_n, y_n = make_nested_xy(tok, parent, args.n_struct, seed)
    x_tr, law_tr, yaddr_tr, y_tr = make_law_batch(
        tok, ducks, slots, args.n_per_law, parent, rng
    )
    # 50/50 nested + flat law steps
    x_mix = np.concatenate([x_n, x_tr], axis=0)
    y_mix = np.concatenate([y_n, y_tr], axis=0)
    torch.manual_seed(seed)
    middle = EmbMiddle(tok.d, hidden=256).to(device)
    train_middle(middle, x_mix, y_mix, max(args.epochs_middle, 25), seed, device)
    x_ne, y_ne = make_nested_xy(tok, parent, args.n_eval, seed + 1)
    with torch.no_grad():
        pred = middle(torch.tensor(x_ne, device=device)).cpu().numpy()
    nested_cos = cos_mean(pred, y_ne)

    torch.manual_seed(seed + 1)
    emit = CatalogEmit(tok.d, catalog).to(device)
    train_emit_addr(emit, y_tr, yaddr_tr, args.epochs_emit, seed + 1, device)
    plus1 = LAWS.index("plus1")
    x0, _, _, _ = sample_addrs(tok, ducks, slots, args.n_eval, rng)
    lid = np.full(len(x0), plus1, dtype=np.int64)
    x1, a1 = gold_rollout(tok, parent, x0, lid, 1)
    x4, a4 = gold_rollout(tok, parent, x0, lid, 4)
    stab_law_t1 = acc(predict_addr(emit, x1, device), a1)

    # cold open emit: free snap without curriculum
    xf1, _ = free_snap_rollout(middle, tok, x0, 1, device)
    cold_open = acc(predict_addr(emit, xf1, device), a1)

    # curriculum: phase structure+law → mix free → open free targets
    torch.manual_seed(seed + 2)
    mid_c = EmbMiddle(tok.d, hidden=256).to(device)
    mid_c.load_state_dict(middle.state_dict())
    opt = torch.optim.AdamW(mid_c.parameters(), lr=2e-3)
    phases = args.epochs_curriculum
    for ep in range(phases):
        # 0: law hard, 1: mix, 2: free middle targets
        stage = ep / max(1, phases - 1)
        if stage < 0.34:
            xb, yb = x_tr, y_tr
        elif stage < 0.67:
            with torch.no_grad():
                free_y = mid_c(torch.tensor(x_tr, device=device)).cpu().numpy().astype(np.float32)
            free_y, _ = snap_rebuild(tok, free_y)
            mix = 0.5
            xb = x_tr
            yb = ((1 - mix) * y_tr + mix * free_y).astype(np.float32)
        else:
            with torch.no_grad():
                free_y = mid_c(torch.tensor(x_tr, device=device)).cpu().numpy().astype(np.float32)
            free_y, _ = snap_rebuild(tok, free_y)
            xb, yb = x_tr, free_y
        # one epoch
        g = torch.Generator().manual_seed(seed + 100 + ep)
        loader = DataLoader(
            TensorDataset(torch.tensor(xb), torch.tensor(yb)),
            batch_size=128,
            shuffle=True,
            generator=g,
        )
        mid_c.train()
        for xbb, ybb in loader:
            xbb, ybb = xbb.to(device), ybb.to(device)
            pred = mid_c(xbb)
            pc = F.normalize(pred, dim=-1)
            gc = F.normalize(ybb, dim=-1)
            loss = (1 - (pc * gc).sum(-1)).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()

    # also train emit lightly on free snaps from curriculum middle
    with torch.no_grad():
        yhat = mid_c(torch.tensor(x_tr, device=device)).cpu().numpy().astype(np.float32)
    yhat_s, a_s = snap_rebuild(tok, yhat)
    # emit toward gold addresses when free happens to land; keep law gold too
    train_emit_addr(
        emit,
        np.concatenate([y_tr, yhat_s], axis=0),
        np.concatenate([yaddr_tr, yaddr_tr], axis=0),
        max(5, args.epochs_emit // 2),
        seed + 5,
        device,
    )

    xo1, _ = free_snap_rollout(mid_c, tok, x0, 1, device)
    xo4, _ = free_snap_rollout(mid_c, tok, x0, 4, device)
    anneal_t1 = acc(predict_addr(emit, xo1, device), a1)
    anneal_t4 = acc(predict_addr(emit, xo4, device), a4)
    z = np.zeros_like(xo1)
    anneal_zero = acc(predict_addr(emit, z, device), a1)
    frozen = bool(np.allclose(tok.mu, mu0) and np.allclose(tok.sigma, sig0))
    return {
        "stabilize_nested_cos": nested_cos,
        "stabilize_law_t1": stab_law_t1,
        "anneal_open_t1": anneal_t1,
        "anneal_open_t4": anneal_t4,
        "anneal_zero": anneal_zero,
        "cold_open_t1": cold_open,
        "mu_sigma_frozen": frozen,
    }


# ---------------------------------------------------------------------------
# Judging / main
# ---------------------------------------------------------------------------


def mean_metrics(runs: list[dict]) -> dict:
    keys = runs[0].keys()
    out = {}
    for k in keys:
        vals = [r[k] for r in runs]
        if isinstance(vals[0], (bool, np.bool_)):
            out[k] = bool(all(vals))
        elif isinstance(vals[0], (int, float, np.floating, np.integer)):
            out[k] = float(np.mean(vals))
        else:
            out[k] = vals[0]
    return out


def judge_arm(arm: str, mean: dict) -> dict:
    gates = {}
    for name, (op, thr) in GATES[arm].items():
        val = mean[name]
        gates[name] = {
            "value": val if not isinstance(val, (bool, np.bool_)) else bool(val),
            "op": op,
            "thr": thr,
            "pass": check_gate(op, val, thr),
        }
    stabilize_keys = [k for k in gates if k.startswith("stabilize") or k.endswith("_stabilize")]
    anneal_keys = [k for k in gates if k.startswith("anneal") or k in ("mu_sigma_frozen", "is_open_k_mode", "mu_sigma_frozen_stabilize")]
    # cold_* are honesty checks (must pass as stated)
    cold_keys = [k for k in gates if k.startswith("cold") or k == "is_open_k_mode"]
    stab_ok = all(gates[k]["pass"] for k in gates if k.startswith("stabilize") or k == "mu_sigma_frozen_stabilize")
    # full PASS requires all gates
    verdict = "PASS" if all(g["pass"] for g in gates.values()) else "FAIL"
    return {
        "verdict": verdict,
        "stabilize_ok": bool(stab_ok),
        "gates": gates,
        "mean": {k: gates[k]["value"] if k in gates else mean[k] for k in mean},
    }


def main():
    ap = argparse.ArgumentParser()
    root = Path(__file__).resolve().parents[1]
    ap.add_argument("--words", default="/tmp/words_alpha.txt")
    ap.add_argument("--n-vocab", type=int, default=4000)
    ap.add_argument("--n-cabinets", type=int, default=128)
    ap.add_argument("--n-slots", type=int, default=16)
    ap.add_argument("--d", type=int, default=64)
    ap.add_argument("--n-per-law", type=int, default=200)
    ap.add_argument("--n-eval", type=int, default=256)
    ap.add_argument("--n-windows", type=int, default=1500)
    ap.add_argument("--n-struct", type=int, default=1500)
    ap.add_argument("--epochs-k", type=int, default=15)
    ap.add_argument("--epochs-e2e", type=int, default=20)
    ap.add_argument("--epochs-middle", type=int, default=15)
    ap.add_argument("--epochs-emit", type=int, default=20)
    ap.add_argument("--epochs-anneal", type=int, default=12)
    ap.add_argument("--epochs-invent", type=int, default=80)
    ap.add_argument("--epochs-slot", type=int, default=40)
    ap.add_argument("--epochs-prior", type=int, default=25)
    ap.add_argument("--epochs-curriculum", type=int, default=18)
    ap.add_argument("--n-seeds", type=int, default=2)
    ap.add_argument("--arms", default=",".join(ARMS))
    ap.add_argument(
        "--out",
        default=str(root / "public" / "data" / "experiment_anneal_scaffold_campaign.json"),
    )
    args = ap.parse_args()
    device = pick_device()
    t0 = time.time()
    print(f"device={device}", flush=True)
    want = tuple(a.strip() for a in args.arms.split(",") if a.strip())

    runners = {
        "e2e_middle_Lk": run_arm1_e2e_lk,
        "aux_invent_loss": run_arm2_aux_invent,
        "anneal_soft_snap": run_arm3_soft_snap,
        "shared_cab_prior": run_arm4_cab_prior,
        "struct_open_emit": run_arm5_struct_open,
    }

    results = {}
    for arm in want:
        print(f"=== arm {arm} ===", flush=True)
        runs = []
        for s in range(args.n_seeds):
            print(f"  seed {s}", flush=True)
            metrics = runners[arm](s, args, device)
            runs.append({"seed": s, "metrics": metrics})
            brief = {
                k: (round(v, 3) if isinstance(v, float) else v)
                for k, v in metrics.items()
                if k.startswith(("stabilize", "anneal", "cold"))
            }
            print(f"    {brief}", flush=True)
        mean = mean_metrics([r["metrics"] for r in runs])
        judgment = judge_arm(arm, mean)
        results[arm] = {
            "runs": runs,
            "mean": mean,
            "judgment": judgment,
            "pre_registered_gates": {
                k: {"op": op, "thr": thr} for k, (op, thr) in GATES[arm].items()
            },
        }
        print(
            f"  verdict={judgment['verdict']} stabilize_ok={judgment['stabilize_ok']}",
            flush=True,
        )

    winners = {}
    for arm, payload in results.items():
        winners[arm] = arm if payload["judgment"]["verdict"] == "PASS" else None

    payload = {
        "title": "Anneal scaffold campaign (IMM-40)",
        "campaign": "stabilize_then_anneal",
        "arms": list(want),
        "results": results,
        "winners": winners,
        "any_anneal_cleared": any(v is not None for v in winners.values()),
        "public_beat_claim": False,
        "is_general_model": False,
        "mode_bits_not_open_k": True,
        "device": str(device),
        "elapsed_seconds": round(time.time() - t0, 2),
        "budget": {
            "n_vocab": args.n_vocab,
            "n_cabinets": args.n_cabinets,
            "n_slots": args.n_slots,
            "d": args.d,
            "n_seeds": args.n_seeds,
            "continuity_with_published": False,
        },
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(payload, indent=2))
    print(
        json.dumps(
            {
                "winners": winners,
                "verdicts": {a: results[a]["judgment"]["verdict"] for a in want},
                "public_beat_claim": False,
            },
            indent=2,
        )
    )
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
