#!/usr/bin/env python3
"""
Emit A/B after lattice rebuild (IMM-11).

Claim
  After fixed-law rebuild x'=μ_c+σ_{s'}, emit recovers address + registered word
  at T=1..4 under mix-train(gold y, middle ŷ).
  A: emit from rebuilt x' only (catalog/addr head; soft full-vocab OK if traps die).
  B: emit from x' + law-id k side channel.
  Zero / shuffle / wrong-rebuild traps must die. Law-id alone must not bypass
  geometry. continuity_with_published false unless budget matches published;
  no public beat claim.

Laws: plus1, plus3, mirror, synonym_stay, hypernym_move (pair-parent).

PRE-REGISTERED GATES (do not edit after first run)
  A_t1_addr / A_t2_addr / A_t3_addr / A_t4_addr  >= 0.90 / 0.85 / 0.80 / 0.75
  A_t1_word / A_t4_word                          >= 0.70 / 0.50
  A_mix_yhat_addr                                >= 0.45
  A_zero_addr / A_shuffle_addr / A_wrong_rebuild_addr  <= 0.08 / 0.20 / 0.25
  B same addr/word/mix/trap gates as A
  B_zero_x_with_k_addr                           <= 0.15
  B_wrong_rebuild_gold_k_addr                    <= 0.25
  mu_sigma_frozen                                true

Verdict
  VERIFIED  — all gates on every seed
  PARTIAL   — core (A/B t1+t4 addr, traps, law-id-alone) pass; ≤2 soft fails
  NOT_VERIFIED — otherwise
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

GATES = {
    "A_t1_addr": ("A", "t1_addr", ">=", 0.90),
    "A_t2_addr": ("A", "t2_addr", ">=", 0.85),
    "A_t3_addr": ("A", "t3_addr", ">=", 0.80),
    "A_t4_addr": ("A", "t4_addr", ">=", 0.75),
    "A_t1_word": ("A", "t1_word", ">=", 0.70),
    "A_t4_word": ("A", "t4_word", ">=", 0.50),
    "A_mix_yhat_addr": ("A", "mix_yhat_addr", ">=", 0.45),
    "A_zero_addr": ("A", "zero_addr", "<=", 0.08),
    "A_shuffle_addr": ("A", "shuffle_addr", "<=", 0.20),
    "A_wrong_rebuild_addr": ("A", "wrong_rebuild_addr", "<=", 0.25),
    "B_t1_addr": ("B", "t1_addr", ">=", 0.90),
    "B_t2_addr": ("B", "t2_addr", ">=", 0.85),
    "B_t3_addr": ("B", "t3_addr", ">=", 0.80),
    "B_t4_addr": ("B", "t4_addr", ">=", 0.75),
    "B_t1_word": ("B", "t1_word", ">=", 0.70),
    "B_t4_word": ("B", "t4_word", ">=", 0.50),
    "B_mix_yhat_addr": ("B", "mix_yhat_addr", ">=", 0.45),
    "B_zero_addr": ("B", "zero_addr", "<=", 0.08),
    "B_shuffle_addr": ("B", "shuffle_addr", "<=", 0.20),
    "B_wrong_rebuild_addr": ("B", "wrong_rebuild_addr", "<=", 0.25),
    "B_zero_x_with_k_addr": ("B", "zero_x_with_k_addr", "<=", 0.15),
    "B_wrong_rebuild_gold_k_addr": ("B", "wrong_rebuild_gold_k_addr", "<=", 0.25),
}

CORE_GATES = [
    "A_t1_addr",
    "A_t4_addr",
    "A_zero_addr",
    "A_shuffle_addr",
    "A_wrong_rebuild_addr",
    "B_t1_addr",
    "B_t4_addr",
    "B_zero_addr",
    "B_shuffle_addr",
    "B_wrong_rebuild_addr",
    "B_zero_x_with_k_addr",
    "B_wrong_rebuild_gold_k_addr",
    "mu_sigma_frozen",
]

SOFT_GATES = [
    "A_t2_addr",
    "A_t3_addr",
    "A_t1_word",
    "A_t4_word",
    "A_mix_yhat_addr",
    "B_t2_addr",
    "B_t3_addr",
    "B_t1_word",
    "B_t4_word",
    "B_mix_yhat_addr",
]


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


def registered_word_acc(tok, pred_addr, gold_addr):
    ok, n = 0, 0
    for pa, ga in zip(np.asarray(pred_addr).tolist(), np.asarray(gold_addr).tolist()):
        gw = tok.addr_to_canonical.get(int(ga))
        if gw is None:
            continue
        n += 1
        pw = tok.addr_to_canonical.get(int(pa))
        if pw == gw:
            ok += 1
    return float(ok / n) if n else float("nan"), n


def soft_word_acc(tok, pred_word_ids, gold_addr, word_list):
    ok, n = 0, 0
    for wid, ga in zip(np.asarray(pred_word_ids).tolist(), np.asarray(gold_addr).tolist()):
        gw = tok.addr_to_canonical.get(int(ga))
        if gw is None:
            continue
        n += 1
        if 0 <= int(wid) < len(word_list) and word_list[int(wid)] == gw:
            ok += 1
    return float(ok / n) if n else float("nan"), n


def acc(a, b) -> float:
    return float((np.asarray(a) == np.asarray(b)).mean())


def sample_addrs(tok, cabs, slots, n, rng):
    cabs = np.asarray(cabs, dtype=np.int64)
    slots = np.asarray(slots, dtype=np.int64)
    c = rng.choice(cabs, size=n)
    s = rng.choice(slots, size=n)
    a = addr_of(c, s, tok.n_slots)
    x = tok.compose(a, add_noise=True, rng=rng).astype(np.float32)
    return x, c, s, a


def make_law_batch(tok, cabs, slots, n_per_law, parent, rng):
    xs, laws, yaddr, yx = [], [], [], []
    for li, name in enumerate(LAWS):
        x, c, s, _ = sample_addrs(tok, cabs, slots, n_per_law, rng)
        cp, sp = apply_law(c, s, name, parent, tok.n_slots)
        ya = addr_of(cp, sp, tok.n_slots)
        y = rebuild_tok(tok, cp, sp)
        xs.append(x)
        laws.append(np.full(n_per_law, li, dtype=np.int64))
        yaddr.append(ya)
        yx.append(y)
    return (
        np.concatenate(xs),
        np.concatenate(laws),
        np.concatenate(yaddr),
        np.concatenate(yx),
    )


def catalog_matrix(tok) -> np.ndarray:
    if tok.catalog is not None:
        return np.asarray(tok.catalog, dtype=np.float32)
    rows = []
    for c in range(tok.n_cabinets):
        for s in range(tok.n_slots):
            rows.append(tok.mu[c] + tok.sigma[s])
    return np.stack(rows).astype(np.float32)


class CatalogEmitA(nn.Module):
    """Arm A: geometry-coupled addr emit from x' only."""

    def __init__(self, d: int, catalog: np.ndarray):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(d, d * 2),
            nn.GELU(),
            nn.Linear(d * 2, d),
        )
        self.register_buffer("catalog", torch.tensor(catalog, dtype=torch.float32))

    def forward(self, x: torch.Tensor, law_id: torch.Tensor | None = None) -> torch.Tensor:
        del law_id
        z = F.normalize(self.proj(x), dim=-1)
        bank = F.normalize(self.catalog, dim=-1)
        return z @ bank.T


class CatalogEmitB(nn.Module):
    """Arm B: catalog emit from x' + law-id side channel."""

    def __init__(self, d: int, catalog: np.ndarray, n_laws: int = len(LAWS)):
        super().__init__()
        self.law_emb = nn.Embedding(n_laws, 32)
        self.proj = nn.Sequential(
            nn.Linear(d + 32, d * 2),
            nn.GELU(),
            nn.Linear(d * 2, d),
        )
        self.register_buffer("catalog", torch.tensor(catalog, dtype=torch.float32))

    def forward(self, x: torch.Tensor, law_id: torch.Tensor) -> torch.Tensor:
        h = torch.cat((x, self.law_emb(law_id.long())), dim=-1)
        z = F.normalize(self.proj(h), dim=-1)
        bank = F.normalize(self.catalog, dim=-1)
        return z @ bank.T


class SoftWordEmitA(nn.Module):
    def __init__(self, d: int, n_vocab: int, hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, n_vocab),
        )

    def forward(self, x: torch.Tensor, law_id: torch.Tensor | None = None) -> torch.Tensor:
        del law_id
        return self.net(x)


class SoftWordEmitB(nn.Module):
    def __init__(self, d: int, n_vocab: int, n_laws: int = len(LAWS), hidden: int = 256):
        super().__init__()
        self.law_emb = nn.Embedding(n_laws, 32)
        self.net = nn.Sequential(
            nn.Linear(d + 32, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, n_vocab),
        )

    def forward(self, x: torch.Tensor, law_id: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat((x, self.law_emb(law_id.long())), dim=-1))


def train_emit_addr(model, x, law_id, y_addr, epochs, seed, device, use_law: bool):
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    g = torch.Generator().manual_seed(seed)
    xt = torch.tensor(x)
    lt = torch.tensor(law_id, dtype=torch.long)
    yt = torch.tensor(y_addr, dtype=torch.long)
    model.train()
    for _ in range(epochs):
        loader = DataLoader(TensorDataset(xt, lt, yt), batch_size=256, shuffle=True, generator=g)
        for xb, lb, yb in loader:
            xb, lb, yb = xb.to(device), lb.to(device), yb.to(device)
            logits = model(xb, lb) if use_law else model(xb)
            # CE + pull projected vector toward gold catalog row (helps ŷ → discrete addr)
            loss = F.cross_entropy(logits, yb)
            if hasattr(model, "catalog"):
                z = model.proj(torch.cat((xb, model.law_emb(lb)), dim=-1)) if use_law else model.proj(xb)
                target = model.catalog[yb]
                loss = loss + 0.5 * ((z - target) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()


def train_emit_word(model, x, law_id, y_word, epochs, seed, device, use_law: bool):
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    g = torch.Generator().manual_seed(seed)
    xt = torch.tensor(x)
    lt = torch.tensor(law_id, dtype=torch.long)
    yt = torch.tensor(y_word, dtype=torch.long)
    model.train()
    for _ in range(epochs):
        loader = DataLoader(TensorDataset(xt, lt, yt), batch_size=256, shuffle=True, generator=g)
        for xb, lb, yb in loader:
            xb, lb, yb = xb.to(device), lb.to(device), yb.to(device)
            logits = model(xb, lb) if use_law else model(xb)
            loss = F.cross_entropy(logits, yb)
            opt.zero_grad()
            loss.backward()
            opt.step()


@torch.no_grad()
def predict_addr(model, x, law_id, device, use_law: bool) -> np.ndarray:
    model.eval()
    xt = torch.tensor(x, device=device)
    if use_law:
        lt = torch.tensor(law_id, dtype=torch.long, device=device)
        logits = model(xt, lt)
    else:
        logits = model(xt)
    return logits.argmax(-1).cpu().numpy().astype(np.int64)


@torch.no_grad()
def predict_word(model, x, law_id, device, use_law: bool) -> np.ndarray:
    model.eval()
    xt = torch.tensor(x, device=device)
    if use_law:
        lt = torch.tensor(law_id, dtype=torch.long, device=device)
        logits = model(xt, lt)
    else:
        logits = model(xt)
    return logits.argmax(-1).cpu().numpy().astype(np.int64)


def build_word_table(tok):
    words = []
    w2i = {}
    for _, w in sorted(tok.addr_to_canonical.items()):
        if w is None or str(w).startswith("<"):
            continue
        if w not in w2i:
            w2i[w] = len(words)
            words.append(w)
    return words, w2i


def word_ids_for_addrs(tok, addrs, w2i):
    out = np.full(len(addrs), -1, dtype=np.int64)
    for i, a in enumerate(np.asarray(addrs).tolist()):
        w = tok.addr_to_canonical.get(int(a))
        if w is not None and w in w2i:
            out[i] = w2i[w]
    return out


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


def run_seed(seed: int, args, device: torch.device) -> dict:
    rng = np.random.default_rng(seed)
    tok, ameta = build_open_english_tokenizer(
        Path(args.words),
        args.n_vocab,
        args.n_cabinets,
        args.n_slots,
        args.d,
        seed,
    )
    mu0, sig0 = tok.mu.copy(), tok.sigma.copy()
    parent = make_parent(tok.n_cabinets)
    words, w2i = build_word_table(tok)
    catalog = catalog_matrix(tok)

    n_duck = int(tok.n_cabinets * 0.75)
    ducks = np.arange(0, n_duck)
    train_slots = np.arange(0, max(1, tok.n_slots - 4))

    x_tr, law_tr, yaddr_tr, y_tr = make_law_batch(
        tok, ducks, train_slots, args.n_per_law, parent, rng
    )

    torch.manual_seed(seed)
    middle = EmbMiddle(tok.d, hidden=256).to(device)
    train_middle(middle, x_tr, y_tr, args.epochs_middle, seed, device)
    with torch.no_grad():
        yhat_tr = middle(torch.tensor(x_tr, device=device)).cpu().numpy().astype(np.float32)
    mid_cos = float(
        (
            (yhat_tr / (np.linalg.norm(yhat_tr, axis=1, keepdims=True) + 1e-8))
            * (y_tr / (np.linalg.norm(y_tr, axis=1, keepdims=True) + 1e-8))
        )
        .sum(1)
        .mean()
    )

    # Mix gold rebuilt y + middle ŷ (ŷ overweight so emit tracks middle residual)
    mix_x = np.concatenate([y_tr, yhat_tr, yhat_tr], axis=0)
    mix_law = np.concatenate([law_tr, law_tr, law_tr], axis=0)
    mix_addr = np.concatenate([yaddr_tr, yaddr_tr, yaddr_tr], axis=0)
    word_ids = word_ids_for_addrs(tok, yaddr_tr, w2i)
    keep = word_ids >= 0
    mix_word_x = np.concatenate([y_tr[keep], yhat_tr[keep], yhat_tr[keep]], axis=0)
    mix_word_law = np.concatenate([law_tr[keep], law_tr[keep], law_tr[keep]], axis=0)
    mix_word_y = np.concatenate([word_ids[keep], word_ids[keep], word_ids[keep]], axis=0)

    torch.manual_seed(seed + 1)
    emit_a = CatalogEmitA(tok.d, catalog).to(device)
    train_emit_addr(emit_a, mix_x, mix_law, mix_addr, args.epochs_emit, seed + 1, device, use_law=False)

    torch.manual_seed(seed + 2)
    emit_b = CatalogEmitB(tok.d, catalog).to(device)
    train_emit_addr(emit_b, mix_x, mix_law, mix_addr, args.epochs_emit, seed + 2, device, use_law=True)

    torch.manual_seed(seed + 3)
    word_a = SoftWordEmitA(tok.d, len(words)).to(device)
    train_emit_word(
        word_a, mix_word_x, mix_word_law, mix_word_y, args.epochs_emit, seed + 3, device, use_law=False
    )

    torch.manual_seed(seed + 4)
    word_b = SoftWordEmitB(tok.d, len(words)).to(device)
    train_emit_word(
        word_b, mix_word_x, mix_word_law, mix_word_y, args.epochs_emit, seed + 4, device, use_law=True
    )

    plus1 = LAWS.index("plus1")
    wrong = LAWS.index("mirror")

    def eval_arm(emit_addr, emit_word, use_law: bool) -> dict:
        x0, _, _, _ = sample_addrs(tok, ducks, train_slots, args.n_eval, rng)
        out: dict = {}
        lid = np.full(len(x0), plus1, dtype=np.int64)
        for t in (1, 2, 3, 4):
            x_roll = x0
            gold_a = None
            for _ in range(t):
                x_roll, gold_a, _, _, _ = apply_rebuild(tok, parent, x_roll, lid)
            assert gold_a is not None
            pred_a = predict_addr(emit_addr, x_roll, lid, device, use_law)
            out[f"t{t}_addr"] = acc(pred_a, gold_a)
            wacc, wn = registered_word_acc(tok, pred_a, gold_a)
            out[f"t{t}_word"] = wacc
            out[f"t{t}_word_n"] = wn
            pred_w = predict_word(emit_word, x_roll, lid, device, use_law)
            sw, sn = soft_word_acc(tok, pred_w, gold_a, words)
            out[f"t{t}_soft_word"] = sw
            out[f"t{t}_soft_word_n"] = sn
            # architecture encode of rebuilt x' (reference)
            enc_a, _, _ = encode_cs(tok, x_roll)
            out[f"t{t}_encode_addr"] = acc(enc_a, gold_a)

        x1, gold1, _, _, _ = apply_rebuild(tok, parent, x0, lid)
        pred1 = predict_addr(emit_addr, x1, lid, device, use_law)

        z = np.zeros_like(x1)
        out["zero_addr"] = acc(predict_addr(emit_addr, z, lid, device, use_law), gold1)

        x_sh = x1.copy()
        rng.shuffle(x_sh)
        out["shuffle_addr"] = acc(predict_addr(emit_addr, x_sh, lid, device, use_law), gold1)

        x_wrong, _, _, _, _ = apply_rebuild(
            tok, parent, x0, lid, law_force=np.full(len(x0), wrong, dtype=np.int64)
        )
        out["wrong_rebuild_addr"] = acc(
            predict_addr(
                emit_addr, x_wrong, np.full(len(x0), wrong, dtype=np.int64), device, use_law
            ),
            gold1,
        )

        with torch.no_grad():
            yhat = middle(torch.tensor(x0, device=device)).cpu().numpy().astype(np.float32)
        out["mix_yhat_addr"] = acc(predict_addr(emit_addr, yhat, lid, device, use_law), gold1)
        out["gold_rebuild_addr"] = acc(pred1, gold1)
        enc1, _, _ = encode_cs(tok, x1)
        out["encode_gold_addr"] = acc(enc1, gold1)

        if use_law:
            out["zero_x_with_k_addr"] = acc(
                predict_addr(emit_addr, z, lid, device, use_law=True), gold1
            )
            out["wrong_rebuild_gold_k_addr"] = acc(
                predict_addr(emit_addr, x_wrong, lid, device, use_law=True), gold1
            )
        return out

    metrics_a = eval_arm(emit_a, word_a, use_law=False)
    metrics_b = eval_arm(emit_b, word_b, use_law=True)

    x_ex, c_ex, s_ex, a_ex = sample_addrs(tok, ducks, train_slots, 1, rng)
    lid_ex = np.array([plus1], dtype=np.int64)
    y_ex, ya_ex, yc_ex, ys_ex, _ = apply_rebuild(tok, parent, x_ex, lid_ex)
    pa = int(predict_addr(emit_a, y_ex, lid_ex, device, False)[0])
    pb = int(predict_addr(emit_b, y_ex, lid_ex, device, True)[0])
    example = {
        "a_t": int(a_ex[0]),
        "c_t": int(c_ex[0]),
        "s_t": int(s_ex[0]),
        "word_t": tok.addr_to_canonical.get(int(a_ex[0])),
        "law": "plus1",
        "a_next": int(ya_ex[0]),
        "c_next": int(yc_ex[0]),
        "s_next": int(ys_ex[0]),
        "word_next": tok.addr_to_canonical.get(int(ya_ex[0])),
        "pred_A": pa,
        "pred_B": pb,
        "word_pred_A": tok.addr_to_canonical.get(pa),
        "word_pred_B": tok.addr_to_canonical.get(pb),
        "x_head8": [float(v) for v in x_ex[0, :8]],
        "y_head8": [float(v) for v in y_ex[0, :8]],
    }

    frozen = bool(np.allclose(tok.mu, mu0) and np.allclose(tok.sigma, sig0))
    return {
        "seed": seed,
        "assignment_rt": ameta["roundtrip_factorized"],
        "occupancy": ameta.get("occupancy"),
        "n_registered_words": len(words),
        "middle_cos": mid_cos,
        "metrics": {
            "A": metrics_a,
            "B": metrics_b,
            "mu_sigma_frozen": frozen,
            "B_minus_A_t4_addr": metrics_b["t4_addr"] - metrics_a["t4_addr"],
            "B_minus_A_mix_yhat": metrics_b["mix_yhat_addr"] - metrics_a["mix_yhat_addr"],
        },
        "example": example,
    }


def judge(metrics_by_seed: list[dict]) -> dict:
    def mean_path(arm: str, key: str) -> float:
        vals = []
        for m in metrics_by_seed:
            v = m[arm].get(key)
            if v is None:
                continue
            if isinstance(v, float) and v != v:
                continue
            vals.append(float(v))
        return float(np.mean(vals)) if vals else float("nan")

    mean = {
        "A": {k: mean_path("A", k) for k in metrics_by_seed[0]["A"]},
        "B": {k: mean_path("B", k) for k in metrics_by_seed[0]["B"]},
        "mu_sigma_frozen": all(m["mu_sigma_frozen"] for m in metrics_by_seed),
        "B_minus_A_t4_addr": float(np.mean([m["B_minus_A_t4_addr"] for m in metrics_by_seed])),
        "B_minus_A_mix_yhat": float(np.mean([m["B_minus_A_mix_yhat"] for m in metrics_by_seed])),
    }

    results = {}
    for name, (arm, key, op, thr) in GATES.items():
        val = mean[arm][key]
        results[name] = {"value": val, "op": op, "thr": thr, "pass": check_gate(op, val, thr)}
    results["mu_sigma_frozen"] = {
        "value": float(mean["mu_sigma_frozen"]),
        "op": "==",
        "thr": 1.0,
        "pass": bool(mean["mu_sigma_frozen"]),
    }

    per_seed_ok = []
    for m in metrics_by_seed:
        ok = bool(m["mu_sigma_frozen"])
        for name, (arm, key, op, thr) in GATES.items():
            if not check_gate(op, m[arm][key], thr):
                ok = False
        per_seed_ok.append(ok)

    all_pass = all(r["pass"] for r in results.values()) and all(per_seed_ok)
    core_ok = all(results[k]["pass"] for k in CORE_GATES)
    soft_fail = sum(1 for k in SOFT_GATES if not results[k]["pass"])

    if all_pass:
        verdict = "VERIFIED"
    elif core_ok and soft_fail <= 2:
        verdict = "PARTIAL"
    else:
        verdict = "NOT_VERIFIED"

    return {
        "verdict": verdict,
        "gates": results,
        "per_seed_all_pass": per_seed_ok,
        "mean": mean,
        "soft_fail_count": soft_fail,
    }


def main():
    ap = argparse.ArgumentParser()
    root = Path(__file__).resolve().parents[1]
    ap.add_argument("--words", default="/tmp/words_alpha.txt")
    ap.add_argument("--n-vocab", type=int, default=10000)
    ap.add_argument("--n-cabinets", type=int, default=256)
    ap.add_argument("--n-slots", type=int, default=16)
    ap.add_argument("--d", type=int, default=64)
    ap.add_argument("--n-per-law", type=int, default=600)
    ap.add_argument("--n-eval", type=int, default=512)
    ap.add_argument("--epochs-middle", type=int, default=30)
    ap.add_argument("--epochs-emit", type=int, default=40)
    ap.add_argument("--n-seeds", type=int, default=2)
    ap.add_argument(
        "--out",
        default=str(root / "public" / "data" / "experiment_emit_xprime_vs_lawid.json"),
    )
    args = ap.parse_args()
    device = pick_device()
    t0 = time.time()
    print(f"device={device}", flush=True)

    continuity = (
        args.n_vocab == 20000
        and args.n_cabinets == 256
        and args.n_slots == 16
        and args.d == 64
        and Path(args.words).exists()
    )

    pre = {
        k: {"arm": a, "metric": m, "op": op, "thr": thr} for k, (a, m, op, thr) in GATES.items()
    }

    runs = []
    for s in range(args.n_seeds):
        print(f"seed {s}", flush=True)
        runs.append(run_seed(s, args, device))
        m = runs[-1]["metrics"]
        print(
            " ",
            {
                "A_t1": round(m["A"]["t1_addr"], 3),
                "A_t4": round(m["A"]["t4_addr"], 3),
                "A_yhat": round(m["A"]["mix_yhat_addr"], 3),
                "A_word": round(m["A"]["t1_word"], 3)
                if m["A"]["t1_word"] == m["A"]["t1_word"]
                else None,
                "B_t1": round(m["B"]["t1_addr"], 3),
                "B_t4": round(m["B"]["t4_addr"], 3),
                "B_yhat": round(m["B"]["mix_yhat_addr"], 3),
                "A_zero": round(m["A"]["zero_addr"], 3),
                "B_k_only": round(m["B"]["zero_x_with_k_addr"], 3),
                "mid_cos": round(runs[-1]["middle_cos"], 3),
            },
            flush=True,
        )

    judgment = judge([r["metrics"] for r in runs])
    public_beat_claim = False

    payload = {
        "title": "Emit A/B after lattice rebuild (x' vs x'+law id)",
        "claim": (
            "After law-bank rebuild, catalog-emit from x' recovers addr+registered word at "
            "T=1..4 under mix(gold y, middle ŷ); law-id side channel optional and must not "
            "bypass geometry; zero/shuffle/wrong-rebuild die."
        ),
        "device": str(device),
        "cuda_available": torch.cuda.is_available(),
        "laws": list(LAWS),
        "arms": {
            "A": "catalog emit from rebuilt x' only (+ soft full-vocab word head)",
            "B": "catalog emit from x' + law id k side channel (+ soft word head)",
        },
        "budget": {
            "n_vocab": args.n_vocab,
            "n_cabinets": args.n_cabinets,
            "n_slots": args.n_slots,
            "d": args.d,
            "n_per_law": args.n_per_law,
            "epochs_middle": args.epochs_middle,
            "epochs_emit": args.epochs_emit,
            "n_seeds": args.n_seeds,
            "words": args.words,
        },
        "continuity_with_published": continuity,
        "continuity_reason": (
            "Same n_vocab=20k / cabinets / slots / d as open-walks published"
            if continuity
            else "Reduced or mismatched budget vs open-walks published — do not claim public beat"
        ),
        "public_beat_claim": public_beat_claim,
        "pre_registered_gates": pre,
        "runs": runs,
        "judgment": judgment,
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(payload, indent=2))
    print(
        json.dumps(
            {
                "verdict": judgment["verdict"],
                "continuity_with_published": continuity,
                "public_beat_claim": public_beat_claim,
                "gates": {k: v["pass"] for k, v in judgment["gates"].items()},
                "mean_A_t1": judgment["mean"]["A"]["t1_addr"],
                "mean_A_t4": judgment["mean"]["A"]["t4_addr"],
                "mean_A_yhat": judgment["mean"]["A"]["mix_yhat_addr"],
                "mean_B_t4": judgment["mean"]["B"]["t4_addr"],
                "mean_B_yhat": judgment["mean"]["B"]["mix_yhat_addr"],
                "mean_B_k_only": judgment["mean"]["B"]["zero_x_with_k_addr"],
            },
            indent=2,
        )
    )
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
