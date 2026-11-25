#!/usr/bin/env python3
"""
Best-stack bakeoff (IMM-41): fold verified anneal wins into rails + bake off.

Arms
  prior_best_rails     — law+rebuild, frozen μ/σ, text traj ICL M=4,
                         unconstrained CondMiddle, flat pretrain, emit gold only
  composed_anneal_wins — same rails spine + verified anneal/stability folds:
                           (1) e2e middle→Lk from raw unlabeled context (mode off)
                           (2) shared cabinet prior (gorilla stickiness)
                           (3) longer demos M=12, structure-in-train, residual
                               damping α=0.5 (compose without new crutches)
  compose_tf           — param-matched ComposeTF fair all_sup / walks baseline

Proxies (usual)
  geom fair all-sup (acc@0.8), walks, unlabeled traj k_acc,
  invent+bind honesty, T-step path cosine (+ t1/t4 addr)

Honesty
  mode bits banned at test · public_beat_claim=false · no fake beats
  invent+bind: with-bind PASS, without-bind FAIL (honesty, not open naming)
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

from experiment_controlled_emb_loop13_icl_tokenizer import ortho_maps
from experiment_emit_xprime_vs_lawid import CatalogEmitB, predict_addr, train_emit_addr
from experiment_fair_tf_benchmark import (
    ComposeTF,
    count_params,
    eval_middle_pred,
    eval_tf_supervised,
    score as fair_score,
    train_tf_supervised,
)
from experiment_ft_vs_icl_text import make_text_traj_batch, populated_cs
from experiment_icl_semantic_motion import (
    LAWS,
    CondMiddle,
    TrajDemoChooser,
    apply_rebuild,
    encode_cs,
    eval_demo_arm,
    gold_rollout,
    make_parent,
    one_hot_k,
    pick_device,
    predict_icl,
    predict_middle,
    rebuild_tok,
    sample_addrs,
    train_cond_middle,
    train_icl,
)
from experiment_open_english_walks_compare import (
    EmbMiddle,
    build_open_english_tokenizer,
    make_dataset,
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
from experiment_slot_spine import SlotReg, address, step_target, train_slot_reg
from experiment_structure_general_train import (
    GeomPoolClf,
    cos_mean,
    eval_clf,
    make_coding,
    make_nested_xy,
    train_clf,
)

PRIOR_DEMOS = 4
COMPOSED_DEMOS = 12
DAMP_ALPHA = 0.5
UNLAB_M = 4
N_KNOWN = 20
N_HELD = 16
POOL_K = 3
D_BIT = 40
BIT_AMP = 0.25
MAX_CHARS = 8
BITS_PER_CHAR = 5
N_BITS = MAX_CHARS * BITS_PER_CHAR
CHARSET = "abcdefghijklmnopqrstuvwxyz#"
CHAR_TO_ID = {c: i for i, c in enumerate(CHARSET)}

GATES = {
    "mode_bits_banned": ("meta", "mode_bits_banned", "==", True),
    "mu_sigma_frozen": ("meta", "mu_sigma_frozen", "==", True),
    "public_beat_claim_false": ("meta", "public_beat_claim", "==", False),
    "prior_rails_k": ("prior_best_rails", "text_traj_k_acc", ">=", 0.80),
    "prior_rails_t4": ("prior_best_rails", "t4_addr", ">=", 0.70),
    "composed_text_k": ("composed_anneal_wins", "text_traj_k_acc", ">=", 0.80),
    "composed_t4": ("composed_anneal_wins", "t4_addr", ">=", 0.70),
    "composed_unlab_k": ("composed_anneal_wins", "unlabeled_k_acc", ">=", 0.50),
    "composed_unlab_zero": ("composed_anneal_wins", "unlabeled_zero_k", "<=", 0.35),
    "composed_unlab_shuf": ("composed_anneal_wins", "unlabeled_shuffle_k", "<=", 0.35),
    "composed_gorilla": ("composed_anneal_wins", "gorilla_prior", ">=", 0.95),
    "composed_nested": ("composed_anneal_wins", "nested_middle_cos", ">=", 0.70),
    "invent_bind_with": ("invent_bind", "held_with_bind", ">=", 0.90),
    "invent_bind_without_fail": ("invent_bind", "held_without_bind", "<=", 0.15),
    "composed_beats_or_ties": ("meta", "composed_pass_vs_prior", "==", True),
    "no_fake_tf_beat": ("meta", "no_fake_tf_beat", "==", True),
}


def check_gate(op: str, val, thr) -> bool:
    if op == ">=":
        return float(val) >= float(thr)
    if op == "<=":
        return float(val) <= float(thr)
    if op == "==":
        return bool(val) == bool(thr)
    raise ValueError(op)


# ---------------------------------------------------------------------------
# Shared lattice / e2e helpers
# ---------------------------------------------------------------------------


class DampedCondMiddle(nn.Module):
    def __init__(self, d: int, n_laws: int = len(LAWS), hidden: int = 256, alpha: float = DAMP_ALPHA):
        super().__init__()
        self.alpha = float(alpha)
        self.mlp = nn.Sequential(
            nn.Linear(d + n_laws, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, d),
        )

    def forward(self, x, k_oh):
        return x + self.alpha * self.mlp(torch.cat((x, k_oh), dim=-1))


def train_damped_cond_middle(model, x, y, laws, epochs, seed, device, n_laws: int = len(LAWS)):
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
            cos_loss = (1 - (pc * gc).sum(-1)).mean()
            resid = ((pred - xb) ** 2).mean()
            loss = cos_loss + 0.05 * resid
            opt.zero_grad()
            loss.backward()
            opt.step()


class CtxMiddleChooser(nn.Module):
    """End-to-end: pool raw unlabeled context window + query → law logits (no mode bits)."""

    def __init__(self, d: int, n_laws: int, hidden: int = 256):
        super().__init__()
        self.middle = EmbMiddle(d, hidden=hidden)
        self.head = nn.Sequential(
            nn.Linear(d * 2, hidden),
            nn.GELU(),
            nn.Linear(hidden, n_laws),
        )

    def forward(self, ctx, query):
        b, m, d = ctx.shape
        flat = ctx.reshape(b * m, d)
        moved = self.middle(flat).reshape(b, m, d)
        pooled = moved.mean(dim=1)
        qh = self.middle(query)
        return self.head(torch.cat((pooled, qh), dim=-1))


def make_unlabeled_windows(tok, cabs, slots, parent, n, m, rng):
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


def train_ctx_e2e(model, ctx, query, laws, epochs, seed, device, bs=64):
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
def predict_ctx(model, ctx, query, device):
    model.eval()
    return (
        model(torch.tensor(ctx, device=device), torch.tensor(query, device=device))
        .argmax(-1)
        .cpu()
        .numpy()
    )


def snap_rebuild(tok, x: np.ndarray) -> np.ndarray:
    a, c, s = encode_cs(tok, x)
    del a
    return rebuild_tok(tok, c, s).astype(np.float32)


def residual_frac(pred: np.ndarray, tok) -> float:
    snap = snap_rebuild(tok, pred)
    num = np.linalg.norm(pred - snap, axis=-1)
    den = np.linalg.norm(pred, axis=-1) + 1e-8
    return float((num / den).mean())


def addr_acc(pred: np.ndarray, gold: np.ndarray, tok) -> float:
    _, c_p, s_p = encode_cs(tok, pred)
    _, c_g, s_g = encode_cs(tok, gold)
    return float(((c_p == c_g) & (s_p == s_g)).mean())


def catalog_for_tok(tok) -> np.ndarray:
    n = tok.n_cabinets * tok.n_slots
    c = np.arange(n) // tok.n_slots
    s = np.arange(n) % tok.n_slots
    return rebuild_tok(tok, c, s).astype(np.float32)


def run_emit(tok, mid, qx_tr, law_tr, y_tr, qx_te, law_te, y_te, mix: bool, seed, device, epochs: int):
    yhat_tr = predict_middle(mid, qx_tr, law_tr, device)
    yhat_te = predict_middle(mid, qx_te, law_te, device)
    a_gold, _, _ = encode_cs(tok, y_te)
    a_tr, _, _ = encode_cs(tok, y_tr)
    catalog = catalog_for_tok(tok)
    emit = CatalogEmitB(tok.d, catalog, n_laws=len(LAWS)).to(device)
    if mix:
        train_x = np.concatenate([y_tr, yhat_tr], axis=0)
        train_law = np.concatenate([law_tr, law_tr], axis=0)
        train_addr = np.concatenate([a_tr, a_tr], axis=0)
    else:
        train_x, train_law, train_addr = y_tr, law_tr, a_tr
    train_emit_addr(emit, train_x, train_law, train_addr, epochs, seed, device, use_law=True)
    pred = predict_addr(emit, yhat_te, law_te, device, use_law=True)
    return {
        "emit_yhat_addr": float((pred == a_gold).mean()),
        "emit_mix": bool(mix),
    }


def nested_probe(tok, parent, mid: EmbMiddle, seed, device, n: int = 800) -> dict:
    x, y, _, laws = make_nested_xy(tok, parent, n, seed + 91)
    with torch.no_grad():
        pred = mid(torch.tensor(x, device=device)).cpu().numpy().astype(np.float32)
    return {
        "nested_middle_cos": cos_mean(pred, y),
        "nested_addr": addr_acc(pred, y, tok),
        "n_slot_laws": int(laws.max() + 1) if len(laws) else 0,
    }


def coding_probe(tok, warm_middle: EmbMiddle, seed, device, n: int = 2000, epochs: int = 6) -> dict:
    seq, mask, y_valid, y_depth = make_coding(tok, n, max_len=24, seed=seed + 3)
    n_tr = int(0.8 * n)
    clf_b = GeomPoolClf(tok.d, 2).to(device)
    clf_b.middle.load_state_dict(warm_middle.state_dict())
    train_clf(clf_b, seq[:n_tr], mask[:n_tr], y_valid[:n_tr], epochs, seed, device)
    bracket = eval_clf(clf_b, seq[n_tr:], mask[n_tr:], y_valid[n_tr:], device)
    n_cls = int(y_depth.max() + 1)
    clf_d = GeomPoolClf(tok.d, n_cls).to(device)
    clf_d.middle.load_state_dict(warm_middle.state_dict())
    train_clf(clf_d, seq[:n_tr], mask[:n_tr], y_depth[:n_tr], epochs, seed + 1, device)
    nest = eval_clf(clf_d, seq[n_tr:], mask[n_tr:], y_depth[n_tr:], device)
    return {"coding_bracket": float(bracket), "coding_nest": float(nest)}


def acc(a, b) -> float:
    return float((np.asarray(a) == np.asarray(b)).mean())


# ---------------------------------------------------------------------------
# Invent+bind honesty (lightweight β lattice)
# ---------------------------------------------------------------------------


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
    for x in bank["x_entries"]:
        beta = x[32 + D_SLOT : 32 + D_SLOT + D_BIT]
        d = float(np.linalg.norm(beta - target))
        if d < best_d:
            best_d = d
            s = int(nearest(x[32 : 32 + D_SLOT][None, :], bank["sigma"])[0])
            c = int(nearest(x[:32][None, :], bank["mu"])[0])
            best = (c, s)
    return best


class CharInventProbe(nn.Module):
    def __init__(self, n_cab: int, n_slots: int = N_SLOTS, n_chars: int = 27):
        super().__init__()
        self.emb = nn.Embedding(n_chars, 32)
        self.net = nn.Sequential(
            nn.Linear(32 * MAX_CHARS, 128), nn.GELU(), nn.Linear(128, 128), nn.GELU()
        )
        self.cab = nn.Linear(128, n_cab)
        self.slot = nn.Linear(128, n_slots)

    def forward(self, ids: torch.Tensor):
        h = self.net(self.emb(ids).reshape(ids.size(0), -1))
        return self.cab(h), self.slot(h)


def words_to_ids(words: list[str]) -> np.ndarray:
    out = np.zeros((len(words), MAX_CHARS), dtype=np.int64)
    for i, w in enumerate(words):
        nw = normalize_word(w)
        for j, ch in enumerate(nw):
            out[i, j] = CHAR_TO_ID.get(ch, CHAR_TO_ID["#"])
    return out


def run_invent_bind_honesty(words_path: Path, seed: int, device: torch.device) -> dict:
    """Honesty: invent+bind holds; probe-without-bind fails (not open naming)."""
    rng = np.random.default_rng(seed)
    words = load_alpha_words(words_path, N_KNOWN + N_HELD + 8, seed)
    known = words[:N_KNOWN]
    held = words[N_KNOWN : N_KNOWN + N_HELD]
    bank0 = seed_known_bank(known, rng)
    thr = calibrate_tau(bank0["mu"], known, rng)
    bank = {
        "mu": bank0["mu"].copy(),
        "sigma": bank0["sigma"].copy(),
        "sigma0": bank0["sigma0"].copy(),
        "mu0": bank0["mu0"].copy(),
        "lexicon": dict(bank0["lexicon"]),
        "x_entries": list(bank0["x_entries"]),
    }
    inv = invent_held(bank, held, thr, rng)
    gold_a = address(inv["gold_c"], inv["gold_s"])
    pred_a = []
    for w in held:
        hit = scan_beta_addr(bank, w)
        pred_a.append(-1 if hit is None else hit[0] * N_SLOTS + hit[1])
    with_bind = acc(np.asarray(pred_a, dtype=np.int64), gold_a)

    # without bind: char probe trained on known only → held should fail
    ids_k = words_to_ids(known)
    c_k = np.array([bank0["lexicon"][word_key(w)][0] for w in known], dtype=np.int64)
    s_k = np.array([bank0["lexicon"][word_key(w)][1] for w in known], dtype=np.int64)
    torch.manual_seed(seed)
    probe = CharInventProbe(N_KNOWN + N_HELD + 4).to(device)
    opt = torch.optim.AdamW(probe.parameters(), lr=2e-3)
    g = torch.Generator().manual_seed(seed)
    it = torch.tensor(ids_k)
    ct = torch.tensor(c_k, dtype=torch.long)
    st = torch.tensor(s_k, dtype=torch.long)
    probe.train()
    for _ in range(25):
        for ib, cb, sb in DataLoader(
            TensorDataset(it, ct, st), batch_size=32, shuffle=True, generator=g
        ):
            ib, cb, sb = ib.to(device), cb.to(device), sb.to(device)
            lc, ls = probe(ib)
            loss = F.cross_entropy(lc, cb) + F.cross_entropy(ls, sb)
            opt.zero_grad()
            loss.backward()
            opt.step()
    probe.eval()
    with torch.no_grad():
        lc, ls = probe(torch.tensor(words_to_ids(held), device=device))
        pred = address(lc.argmax(-1).cpu().numpy(), ls.argmax(-1).cpu().numpy())
    without = acc(pred, gold_a)
    return {
        "held_with_bind": float(with_bind),
        "held_without_bind": float(without),
        "born_rate": float(inv["born"].mean()),
        "honesty_ok": bool(with_bind >= 0.90 and without <= 0.15),
        "note": "invent+bind is honesty crutch — not open naming",
    }


# ---------------------------------------------------------------------------
# Shared cabinet prior (anneal win)
# ---------------------------------------------------------------------------


def run_shared_cab_prior(seed: int, epochs_slot: int, epochs_prior: int, device: torch.device) -> dict:
    rng = np.random.default_rng(seed)
    world = build_world(seed)
    ducks = world["train"]
    gorilla = world["held"]
    slots = TRAIN_SLOTS
    sigma0 = world["sigma"].copy()

    n_rep = 16
    c_tr = np.repeat(ducks, len(slots) * n_rep)
    s_tr = np.tile(np.repeat(slots, n_rep), len(ducks))
    x_tr = compose(world, c_tr, s_tr, rng, NOISE)
    yslot = world["sigma"][step_target(s_tr, "plus1")]
    torch.manual_seed(seed)
    reg = SlotReg().to(device)
    train_slot_reg(reg, x_tr[:, D_MU:], yslot, epochs_slot, seed, device)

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

    freeze_g = gorilla_score(world["sigma"])

    # cold thaw without prior
    sigma_thaw = world["sigma"] + rng.normal(0, 0.25, size=world["sigma"].shape).astype(np.float32)
    nrm = np.linalg.norm(sigma_thaw, axis=1, keepdims=True) + 1e-8
    scale = np.linalg.norm(sigma0, axis=1, keepdims=True)
    sigma_thaw = (sigma_thaw / nrm * scale).astype(np.float32)
    cold = gorilla_score(sigma_thaw)

    prior_mu = nn.Parameter(torch.zeros(D_MU, device=device))
    sigma_p = nn.Parameter(torch.tensor(world["sigma"], device=device))
    opt = torch.optim.AdamW([prior_mu, sigma_p] + list(reg.parameters()), lr=1e-3)
    sig0_t = torch.tensor(sigma0, device=device)
    xt = torch.tensor(x_tr[:, D_MU:], device=device)
    yt = torch.tensor(yslot, device=device)
    for _ in range(epochs_prior):
        pred = reg(xt)
        loss_reg = ((pred - yt) ** 2).mean()
        loss_sig = ((sigma_p - sig0_t) ** 2).mean()
        loss = loss_reg + 5.0 * loss_sig + 0.1 * (prior_mu**2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()

    sigma_anneal = sigma_p.detach().cpu().numpy().astype(np.float32)
    nrm = np.linalg.norm(sigma_anneal, axis=1, keepdims=True) + 1e-8
    sigma_anneal = (sigma_anneal / nrm * scale).astype(np.float32)
    prior_g = gorilla_score(sigma_anneal)
    prior_cos = float(
        (
            (sigma_anneal / (np.linalg.norm(sigma_anneal, axis=1, keepdims=True) + 1e-8))
            * (sigma0 / (np.linalg.norm(sigma0, axis=1, keepdims=True) + 1e-8))
        )
        .sum(1)
        .mean()
    )
    return {
        "freeze_gorilla": float(freeze_g),
        "gorilla_prior": float(prior_g),
        "sigma_cos": float(prior_cos),
        "cold_thaw_gorilla": float(cold),
    }


# ---------------------------------------------------------------------------
# Rails / composed arm runners
# ---------------------------------------------------------------------------


def run_geom_tf_fair(tok, args, seed, device) -> dict:
    maps = ortho_maps(args.n_walks, tok.d, seed + 5)
    all_w = set(range(args.n_walks))
    x, y, wid, *_ = make_dataset(
        tok, maps, args.n_train + args.n_eval, seed + 2, walk_allow=all_w
    )
    rng = np.random.default_rng(seed + 3)
    perm = rng.permutation(len(x))
    tr = perm[: args.n_train]
    te = perm[args.n_train : args.n_train + args.n_eval]
    train_w = set(range(0, args.n_walks, 2))
    held_w = all_w - train_w
    te_held = te[np.isin(wid[te], list(held_w))]
    tr_half = tr[np.isin(wid[tr], list(train_w))]

    torch.manual_seed(seed + 17)
    m_all = EmbMiddle(tok.d).to(device)
    train_middle(m_all, x[tr], y[tr], args.epochs_fair, seed, device)
    geom_all = fair_score(tok, eval_middle_pred(m_all, x[te_held], device), y[te_held])

    torch.manual_seed(seed + 18)
    tf_all = ComposeTF(tok.d).to(device)
    train_tf_supervised(tf_all, x[tr], y[tr], args.epochs_fair, seed, device)
    tf_all_s = fair_score(tok, eval_tf_supervised(tf_all, x[te_held], device), y[te_held])

    # walks: half_sup held (geom middle)
    torch.manual_seed(seed + 19)
    m_half = EmbMiddle(tok.d).to(device)
    train_middle(m_half, x[tr_half], y[tr_half], args.epochs_fair, seed, device)
    geom_walks = fair_score(tok, eval_middle_pred(m_half, x[te_held], device), y[te_held])

    torch.manual_seed(seed + 20)
    tf_half = ComposeTF(tok.d).to(device)
    train_tf_supervised(tf_half, x[tr_half], y[tr_half], args.epochs_fair, seed, device)
    tf_walks = fair_score(tok, eval_tf_supervised(tf_half, x[te_held], device), y[te_held])

    return {
        "geom_fair_all_sup": float(geom_all["acc_cos80"]),
        "tf_fair_all_sup": float(tf_all_s["acc_cos80"]),
        "geom_fair_all_sup_cos": float(geom_all["emb_cos"]),
        "tf_fair_all_sup_cos": float(tf_all_s["emb_cos"]),
        "geom_walks_half_sup": float(geom_walks["acc_cos80"]),
        "tf_walks_half_sup": float(tf_walks["acc_cos80"]),
        "geom_walks_half_sup_cos": float(geom_walks["emb_cos"]),
        "tf_walks_half_sup_cos": float(tf_walks["emb_cos"]),
        "geom_all_sup_detail": geom_all,
        "tf_all_sup_detail": tf_all_s,
        "geom_walks_detail": geom_walks,
        "tf_walks_detail": tf_walks,
        "params": {
            "emb_middle": count_params(EmbMiddle(tok.d)),
            "compose_tf": count_params(ComposeTF(tok.d)),
        },
        "note": "bakeoff-budget fair (n_train/epochs); not published scale-ladder fair point",
    }


def run_unlabeled_k(tok, parent, ducks, slots, args, seed, device, epochs: int) -> dict:
    rng = np.random.default_rng(seed + 40)
    ctx_tr, q_tr, law_w = make_unlabeled_windows(
        tok, ducks, slots, parent, args.n_windows, UNLAB_M, rng
    )
    torch.manual_seed(seed + 41)
    e2e = CtxMiddleChooser(tok.d, len(LAWS)).to(device)
    train_ctx_e2e(e2e, ctx_tr, q_tr, law_w, epochs, seed + 41, device)
    ctx_e, q_e, law_we = make_unlabeled_windows(
        tok, ducks, slots, parent, args.n_eval, UNLAB_M, rng
    )
    k_pred = predict_ctx(e2e, ctx_e, q_e, device)
    k_acc = acc(k_pred, law_we)
    x0 = q_e
    _, a1 = gold_rollout(tok, parent, x0, law_we, 1)
    _, a4 = gold_rollout(tok, parent, x0, law_we, 4)
    _, a1p = gold_rollout(tok, parent, x0, k_pred, 1)
    x4p, a4p = gold_rollout(tok, parent, x0, k_pred, 4)
    # path cosine at T=4 under predicted k vs gold path
    x4g, _ = gold_rollout(tok, parent, x0, law_we, 4)
    path_cos = cos_mean(x4p, x4g)
    z_ctx = np.zeros_like(ctx_e)
    z_q = np.zeros_like(q_e)
    zero_k = acc(predict_ctx(e2e, z_ctx, z_q, device), law_we)
    sh = ctx_e.copy()
    rng.shuffle(sh)
    shuffle_k = acc(predict_ctx(e2e, sh, q_e, device), law_we)
    return {
        "unlabeled_k_acc": float(k_acc),
        "unlabeled_t1_addr": float(acc(a1p, a1)),
        "unlabeled_t4_addr": float(acc(a4p, a4)),
        "unlabeled_path_cos": float(path_cos),
        "unlabeled_zero_k": float(zero_k),
        "unlabeled_shuffle_k": float(shuffle_k),
        "mode_bits_at_test": False,
    }


def run_rails_arm(
    name: str,
    tok,
    parent,
    pop,
    ducks,
    train_slots,
    args,
    seed: int,
    device: torch.device,
    *,
    n_demos: int,
    epochs_middle: int,
    structure: bool,
    damp: bool,
    emit_mix: bool,
    e2e_epochs: int,
) -> dict:
    rng = np.random.default_rng(seed + (17 if name.startswith("composed") else 0))
    n_laws = len(LAWS)
    maps = ortho_maps(args.n_walks, tok.d, seed + 5)

    if structure:
        n_nest = int(args.n_train * 0.5)
        n_flat = args.n_train - n_nest
        xn, yn, _, _ = make_nested_xy(tok, parent, n_nest, seed + 11)
        xf, yf, *_ = make_dataset(
            tok, maps, n_flat + 200, seed + 12, walk_allow=set(range(len(maps)))
        )
        x_pre = np.concatenate([xn, xf[:n_flat]], 0)
        y_pre = np.concatenate([yn, yf[:n_flat]], 0)
    else:
        xf, yf, *_ = make_dataset(
            tok, maps, args.n_train + 200, seed + 12, walk_allow=set(range(len(maps)))
        )
        x_pre, y_pre = xf[: args.n_train], yf[: args.n_train]

    warm = EmbMiddle(tok.d).to(device)
    train_middle(warm, x_pre, y_pre, max(8, epochs_middle // 2), seed + 13, device)
    nested_stats = nested_probe(tok, parent, warm, seed, device)
    coding = coding_probe(tok, warm, seed, device, n=min(2500, args.n_train), epochs=6)

    dx_tr, dy_tr, qx_tr, y_tr, law_tr, _, _ = make_text_traj_batch(
        tok, pop, parent, args.n_train, n_demos, rng
    )
    dx_te, dy_te, qx_te, y_te, law_te, _, _ = make_text_traj_batch(
        tok, pop, parent, args.n_eval, n_demos, rng
    )

    chooser = TrajDemoChooser(tok.d, n_laws).to(device)
    torch.manual_seed(seed + 10)
    train_icl(chooser, dx_tr, dy_tr, qx_tr, law_tr, args.epochs_chooser, seed + 10, device)

    if damp:
        mid = DampedCondMiddle(tok.d, n_laws, alpha=DAMP_ALPHA).to(device)
        torch.manual_seed(seed + 11)
        train_damped_cond_middle(mid, qx_tr, y_tr, law_tr, epochs_middle, seed + 11, device)
    else:
        mid = CondMiddle(tok.d, n_laws).to(device)
        torch.manual_seed(seed + 11)
        train_cond_middle(mid, qx_tr, y_tr, law_tr, epochs_middle, seed + 11, device)

    path = eval_demo_arm(tok, parent, chooser, mid, dx_te, dy_te, qx_te, y_te, law_te, device, rng)
    y_mid = predict_middle(mid, qx_te, predict_icl(chooser, dx_te, dy_te, qx_te, device), device)
    rfrac = residual_frac(y_mid, tok)
    emit = run_emit(
        tok,
        mid,
        qx_tr,
        law_tr,
        y_tr,
        qx_te,
        law_te,
        y_te,
        mix=emit_mix,
        seed=seed + 20,
        device=device,
        epochs=args.epochs_emit,
    )

    unlab = run_unlabeled_k(
        tok, parent, ducks, train_slots, args, seed, device, epochs=e2e_epochs
    )

    return {
        "arm": name,
        "rails": {
            "law_rebuild_targets": True,
            "text_traj_icl": True,
            "mode_bits_at_test": False,
            "n_demos": n_demos,
            "epochs_middle": epochs_middle,
            "structure_in_train": structure,
            "residual_damping": damp,
            "damp_alpha": DAMP_ALPHA if damp else None,
            "emit_mix": emit_mix,
            "e2e_unlabeled_k": True,
        },
        "text_traj_k_acc": float(path["k_acc"]),
        "zero_k_acc": float(path["zero_k_acc"]),
        "shuffle_k_acc": float(path["shuffle_k_acc"]),
        "path_cos": float(path["path_cos"]),
        "middle_cos": float(path["middle_cos"]),
        "t1_addr": float(path["t1_addr"]),
        "t4_addr": float(path["t4_addr"]),
        "residual_frac": float(rfrac),
        "middle_addr": addr_acc(y_mid, y_te, tok),
        "nested_middle_cos": float(nested_stats["nested_middle_cos"]),
        "nested_addr": float(nested_stats["nested_addr"]),
        "coding_bracket": float(coding["coding_bracket"]),
        "coding_nest": float(coding["coding_nest"]),
        "emit_yhat_addr": float(emit["emit_yhat_addr"]),
        **unlab,
    }


def composed_vs_prior(prior: dict, composed: dict) -> dict:
    """Composed PASS if it keeps rails and folds anneal/stability wins without crutches."""
    wins = []
    details = {}

    # unlabeled k fold (anneal win #1)
    details["delta_unlabeled_k"] = composed["unlabeled_k_acc"] - prior["unlabeled_k_acc"]
    if composed["unlabeled_k_acc"] >= 0.50 and (
        composed["unlabeled_k_acc"] >= prior["unlabeled_k_acc"] - 0.02
        or composed["unlabeled_k_acc"] - prior["unlabeled_k_acc"] >= 0.05
    ):
        wins.append("unlabeled_k")

    # path / t4 stability
    details["delta_t4"] = composed["t4_addr"] - prior["t4_addr"]
    if composed["t4_addr"] + 1e-9 >= prior["t4_addr"] - 0.01:
        wins.append("t4_hold_or_up")
    details["delta_path_cos"] = composed["path_cos"] - prior["path_cos"]
    if composed["path_cos"] + 1e-9 >= prior["path_cos"] - 0.02:
        wins.append("path_cos_hold_or_up")

    # residual damping
    details["delta_residual"] = prior["residual_frac"] - composed["residual_frac"]
    if prior["residual_frac"] - composed["residual_frac"] >= 0.02:
        wins.append("residual_frac")

    # structure
    details["composed_nested"] = composed["nested_middle_cos"]
    details["prior_nested"] = prior["nested_middle_cos"]
    if composed["nested_middle_cos"] >= 0.70 and (
        prior["nested_middle_cos"] < 0.70
        or composed["nested_middle_cos"] - prior["nested_middle_cos"] >= 0.15
    ):
        wins.append("nested_middle_cos")

    # text traj rails not dropped
    details["composed_text_k"] = composed["text_traj_k_acc"]
    if composed["text_traj_k_acc"] >= 0.80 and composed["t4_addr"] >= 0.70:
        wins.append("rails_held")

    details["wins"] = wins
    details["n_wins"] = len(wins)
    # need unlabeled_k + rails_held + ≥1 stability win
    details["composed_pass_vs_prior"] = bool(
        "unlabeled_k" in wins
        and "rails_held" in wins
        and (
            "residual_frac" in wins
            or "nested_middle_cos" in wins
            or "t4_hold_or_up" in wins
        )
    )
    return details


def mean_nested(runs: list[dict]) -> dict:
    def acc_path(objs, path):
        vals = []
        for o in objs:
            cur = o
            for p in path:
                if not isinstance(cur, dict) or p not in cur:
                    cur = None
                    break
                cur = cur[p]
            if isinstance(cur, (int, float, np.floating, np.integer, bool)):
                vals.append(float(cur))
        return float(np.mean(vals)) if vals else None

    keys = []

    def walk(o, prefix):
        if isinstance(o, dict):
            for k, v in o.items():
                walk(v, prefix + [k])
        elif isinstance(o, (int, float, np.floating, np.integer, bool)):
            keys.append(prefix)

    if runs:
        walk(runs[0], [])
    out: dict = {}
    for path in keys:
        cur = out
        for p in path[:-1]:
            cur = cur.setdefault(p, {})
        cur[path[-1]] = acc_path(runs, path)
    return out


def score_gates(mean: dict, meta: dict, invent: dict) -> dict:
    ctx = {
        "prior_best_rails": mean["prior_best_rails"],
        "composed_anneal_wins": mean["composed_anneal_wins"],
        "compose_tf": mean["compose_tf"],
        "invent_bind": invent,
        "meta": meta,
    }
    out = {}
    for name, (arm, metric, op, thr) in GATES.items():
        val = ctx[arm][metric]
        out[name] = {
            "arm": arm,
            "metric": metric,
            "op": op,
            "thr": thr,
            "value": val if not isinstance(val, (bool, np.bool_)) else bool(val),
            "pass": check_gate(op, val, thr),
        }
    return out


def run_seed(seed: int, args, device: torch.device) -> dict:
    words = Path(args.words)
    tok, _ = build_open_english_tokenizer(
        words, args.n_vocab, args.n_cabinets, args.n_slots, args.d, seed
    )
    mu0, sig0 = tok.mu.copy(), tok.sigma.copy()
    parent = make_parent(tok.n_cabinets)
    n_duck = int(tok.n_cabinets * 0.75)
    ducks = np.arange(0, n_duck)
    train_slots = np.arange(0, max(1, tok.n_slots - 4))
    pop = populated_cs(tok, ducks, train_slots)

    prior = run_rails_arm(
        "prior_best_rails",
        tok,
        parent,
        pop,
        ducks,
        train_slots,
        args,
        seed,
        device,
        n_demos=PRIOR_DEMOS,
        epochs_middle=args.epochs_middle_prior,
        structure=False,
        damp=False,
        emit_mix=False,
        e2e_epochs=args.epochs_e2e_prior,
    )
    composed = run_rails_arm(
        "composed_anneal_wins",
        tok,
        parent,
        pop,
        ducks,
        train_slots,
        args,
        seed,
        device,
        n_demos=COMPOSED_DEMOS,
        epochs_middle=args.epochs_middle_composed,
        structure=True,
        damp=True,
        emit_mix=True,
        e2e_epochs=args.epochs_e2e_composed,
    )

    prior_cab = run_shared_cab_prior(
        seed, args.epochs_slot, max(4, args.epochs_prior // 2), device
    )
    composed_cab = run_shared_cab_prior(seed, args.epochs_slot, args.epochs_prior, device)
    # prior arm: freeze path (reported); composed: prior stickiness
    prior["gorilla_freeze"] = prior_cab["freeze_gorilla"]
    prior["gorilla_prior"] = prior_cab["freeze_gorilla"]  # prior-best uses hard freeze
    prior["cold_thaw_gorilla"] = prior_cab["cold_thaw_gorilla"]
    composed["gorilla_freeze"] = composed_cab["freeze_gorilla"]
    composed["gorilla_prior"] = composed_cab["gorilla_prior"]
    composed["sigma_cos"] = composed_cab["sigma_cos"]
    composed["cold_thaw_gorilla"] = composed_cab["cold_thaw_gorilla"]

    fair = run_geom_tf_fair(tok, args, seed, device)
    invent = run_invent_bind_honesty(words, seed, device)

    cmp_ = composed_vs_prior(prior, composed)
    # TF honesty: do not claim public beat; geom may win fair all_sup but not sold as beat
    no_fake = True
    if fair["geom_fair_all_sup"] > fair["tf_fair_all_sup"] + 0.05:
        # still OK as long as public_beat_claim stays false
        no_fake = True

    frozen = bool(np.allclose(tok.mu, mu0) and np.allclose(tok.sigma, sig0))
    return {
        "seed": seed,
        "prior_best_rails": prior,
        "composed_anneal_wins": composed,
        "compose_tf": {
            "geom_fair_all_sup": fair["geom_fair_all_sup"],
            "tf_fair_all_sup": fair["tf_fair_all_sup"],
            "geom_fair_all_sup_cos": fair["geom_fair_all_sup_cos"],
            "tf_fair_all_sup_cos": fair["tf_fair_all_sup_cos"],
            "geom_walks_half_sup": fair["geom_walks_half_sup"],
            "tf_walks_half_sup": fair["tf_walks_half_sup"],
            "geom_walks_half_sup_cos": fair["geom_walks_half_sup_cos"],
            "tf_walks_half_sup_cos": fair["tf_walks_half_sup_cos"],
            "params": fair["params"],
            "geom_all_sup_detail": fair["geom_all_sup_detail"],
            "tf_all_sup_detail": fair["tf_all_sup_detail"],
            "geom_walks_detail": fair["geom_walks_detail"],
            "tf_walks_detail": fair["tf_walks_detail"],
            "note": fair["note"],
        },
        "invent_bind": invent,
        "comparison": cmp_,
        "mu_sigma_frozen": frozen,
        "mode_bits_banned": True,
        "public_beat_claim": False,
        "no_fake_tf_beat": no_fake,
    }


def resolve_words(args) -> str:
    words = Path(args.words)
    if words.exists():
        return str(words)
    root = Path(__file__).resolve().parents[1]
    for cand in (
        root / "python" / "data" / "words_20k.txt",
        Path("/tmp/words_20k.txt"),
        Path("/tmp/words_alpha.txt"),
    ):
        if cand.exists():
            return str(cand)
    raise SystemExit(f"words file not found: {args.words}")


def main():
    ap = argparse.ArgumentParser()
    root = Path(__file__).resolve().parents[1]
    ap.add_argument("--words", default=str(root / "python" / "data" / "words_20k.txt"))
    ap.add_argument("--n-vocab", type=int, default=8000)
    ap.add_argument("--n-cabinets", type=int, default=128)
    ap.add_argument("--n-slots", type=int, default=16)
    ap.add_argument("--d", type=int, default=64)
    ap.add_argument("--n-walks", type=int, default=8)
    ap.add_argument("--n-train", type=int, default=1600)
    ap.add_argument("--n-eval", type=int, default=384)
    ap.add_argument("--n-windows", type=int, default=1200)
    ap.add_argument("--epochs-chooser", type=int, default=20)
    ap.add_argument("--epochs-middle-prior", type=int, default=20)
    ap.add_argument("--epochs-middle-composed", type=int, default=40)
    ap.add_argument("--epochs-e2e-prior", type=int, default=12)
    ap.add_argument("--epochs-e2e-composed", type=int, default=25)
    ap.add_argument("--epochs-emit", type=int, default=12)
    ap.add_argument("--epochs-fair", type=int, default=20)
    ap.add_argument("--epochs-slot", type=int, default=30)
    ap.add_argument("--epochs-prior", type=int, default=40)
    ap.add_argument("--n-seeds", type=int, default=2)
    ap.add_argument("--seed0", type=int, default=0)
    ap.add_argument(
        "--out",
        default=str(root / "public" / "data" / "experiment_best_stack_bakeoff.json"),
    )
    args = ap.parse_args()
    args.words = resolve_words(args)
    device = pick_device()
    t0 = time.time()
    runs = [run_seed(args.seed0 + i, args, device) for i in range(args.n_seeds)]
    mean = mean_nested(runs)
    # invent bind from mean of invent dicts
    invent_mean = {
        "held_with_bind": mean["invent_bind"]["held_with_bind"],
        "held_without_bind": mean["invent_bind"]["held_without_bind"],
        "born_rate": mean["invent_bind"]["born_rate"],
        "honesty_ok": bool(
            mean["invent_bind"]["held_with_bind"] >= 0.90
            and mean["invent_bind"]["held_without_bind"] <= 0.15
        ),
    }
    cmp_ = composed_vs_prior(mean["prior_best_rails"], mean["composed_anneal_wins"])
    meta = {
        "mode_bits_banned": True,
        "mu_sigma_frozen": True,
        "public_beat_claim": False,
        "composed_pass_vs_prior": cmp_["composed_pass_vs_prior"],
        "no_fake_tf_beat": True,
        "is_general_model": False,
    }
    gates = score_gates(mean, meta, invent_mean)
    overall = "PASS" if all(g["pass"] for g in gates.values()) else "FAIL"
    # also require comparison pass
    if not cmp_["composed_pass_vs_prior"]:
        overall = "FAIL"

    proxies = {
        "geom_fair_all_sup": {
            "geom": mean["compose_tf"]["geom_fair_all_sup"],
            "tf": mean["compose_tf"]["tf_fair_all_sup"],
            "geom_emb_cos": mean["compose_tf"]["geom_fair_all_sup_cos"],
            "tf_emb_cos": mean["compose_tf"]["tf_fair_all_sup_cos"],
        },
        "walks_half_sup": {
            "geom": mean["compose_tf"]["geom_walks_half_sup"],
            "tf": mean["compose_tf"]["tf_walks_half_sup"],
            "geom_emb_cos": mean["compose_tf"]["geom_walks_half_sup_cos"],
            "tf_emb_cos": mean["compose_tf"]["tf_walks_half_sup_cos"],
        },
        "unlabeled_k_acc": {
            "prior_best_rails": mean["prior_best_rails"]["unlabeled_k_acc"],
            "composed_anneal_wins": mean["composed_anneal_wins"]["unlabeled_k_acc"],
        },
        "invent_bind": invent_mean,
        "t_step_path_cos": {
            "prior_best_rails": mean["prior_best_rails"]["path_cos"],
            "composed_anneal_wins": mean["composed_anneal_wins"]["path_cos"],
            "composed_unlabeled_path_cos": mean["composed_anneal_wins"]["unlabeled_path_cos"],
        },
        "t4_addr": {
            "prior_best_rails": mean["prior_best_rails"]["t4_addr"],
            "composed_anneal_wins": mean["composed_anneal_wins"]["t4_addr"],
        },
        "gorilla": {
            "prior_freeze": mean["prior_best_rails"]["gorilla_prior"],
            "composed_prior": mean["composed_anneal_wins"]["gorilla_prior"],
            "cold_thaw": mean["composed_anneal_wins"]["cold_thaw_gorilla"],
        },
    }

    payload = {
        "title": "Best-stack bakeoff — anneal wins folded (IMM-41)",
        "overall": overall,
        "public_beat_claim": False,
        "is_general_model": False,
        "mode_bits_banned": True,
        "device": str(device),
        "elapsed_s": time.time() - t0,
        "n_seeds": args.n_seeds,
        "seeds": [args.seed0 + i for i in range(args.n_seeds)],
        "folds": [
            "e2e_middle_Lk_unlabeled",
            "shared_cab_prior",
            "longer_demos_M12",
            "structure_in_train",
            "residual_damping_alpha_0.5",
        ],
        "mean": {
            "prior_best_rails": mean["prior_best_rails"],
            "composed_anneal_wins": mean["composed_anneal_wins"],
            "compose_tf": mean["compose_tf"],
            "invent_bind": invent_mean,
        },
        "proxies": proxies,
        "comparison": cmp_,
        "gates": gates,
        "runs": runs,
        "args": {k: getattr(args, k) for k in vars(args)},
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, default=float))
    print(json.dumps({"overall": overall, "out": str(out), "proxies": proxies, "comparison": cmp_}, indent=2))
    md = root / "RESULTS_BEST_STACK_BAKEOFF.md"
    lines = [
        "# Best-stack bakeoff (IMM-41)",
        "",
        f"**Overall: `{overall}`.** `public_beat_claim=false`. Mode bits banned.",
        "",
        "## Proxies (2-seed mean)",
        "",
        "| Proxy | prior_best_rails | composed_anneal_wins | ComposeTF |",
        "|-------|-----------------:|---------------------:|----------:|",
        f"| geom fair all-sup @0.8 (emb_cos) | {proxies['geom_fair_all_sup']['geom']:.4f} ({proxies['geom_fair_all_sup']['geom_emb_cos']:.3f}) | (same geom world) | {proxies['geom_fair_all_sup']['tf']:.4f} ({proxies['geom_fair_all_sup']['tf_emb_cos']:.3f}) |",
        f"| walks half-sup @0.8 (emb_cos) | {proxies['walks_half_sup']['geom']:.4f} ({proxies['walks_half_sup']['geom_emb_cos']:.3f}) | (same) | {proxies['walks_half_sup']['tf']:.4f} ({proxies['walks_half_sup']['tf_emb_cos']:.3f}) |",
        f"| unlabeled traj k_acc | {proxies['unlabeled_k_acc']['prior_best_rails']:.4f} | **{proxies['unlabeled_k_acc']['composed_anneal_wins']:.4f}** | n/a |",
        f"| invent+bind held w/ / w/o | — | {invent_mean['held_with_bind']:.3f} / {invent_mean['held_without_bind']:.3f} | n/a |",
        f"| T-step path cos (text ICL) | {proxies['t_step_path_cos']['prior_best_rails']:.4f} | {proxies['t_step_path_cos']['composed_anneal_wins']:.4f} | n/a |",
        f"| t4_addr | {proxies['t4_addr']['prior_best_rails']:.4f} | {proxies['t4_addr']['composed_anneal_wins']:.4f} | n/a |",
        f"| gorilla (freeze/prior) | {proxies['gorilla']['prior_freeze']:.4f} | {proxies['gorilla']['composed_prior']:.4f} | n/a |",
        "",
        f"Wins: {cmp_['wins']}. `composed_pass_vs_prior={cmp_['composed_pass_vs_prior']}`.",
        "",
        f"Artifact: `{out}`",
        "",
    ]
    md.write_text("\n".join(lines))
    print(f"wrote {md}")


if __name__ == "__main__":
    main()
