#!/usr/bin/env python3
"""
Chooser cue ablations for law index k (IMM-16).

Claim
  Under frozen shared σ (and μ), motion is always apply_law → rebuild.
  Law index k is selected by one of three cue regimes; query-only x alone
  is chance; wrong-law / shuffle traps must die when the claim is cue-coupled.

Arms
  A  mode_bits   — one-hot law mode bits stuffed into last K dims of input
  B  icl_demos   — ICL (x→y) demos + query → ContextChooser → k
  C  mix_chooser — same context demos; mix-train gold-k / hat-k cue channel;
                   query-time cue channel = zeros (no oracle k)

Controls
  query_only     — MLP(x) → k (chance baseline ≈ 1/|LAWS|)
  wrong_law      — force wrong k at apply (path addr must collapse)
  shuffle        — shuffle query x (A/B/C cue-dependent collapse checks)

PRE-REGISTERED GATES (do not edit after first committed run)
  --- per cue arm (A/B/C) ---
  {arm}_k_acc            >= 0.80
  {arm}_t1_addr          >= 0.80
  {arm}_t4_addr          >= 0.70
  {arm}_wrong_law_addr   <= 0.25
  {arm}_shuffle_addr     <= 0.20   # shuffle query geometry; keep cue
  --- controls / honesty ---
  oracle_t1_addr         >= 0.90
  query_only_k_acc       <= 0.35   # x alone ~ chance
  A_zero_mode_k_acc      <= 0.35   # blank mode bits → chance
  B_noise_demo_k_acc     <= 0.35   # scrambled demo y → chance
  C_query_no_oracle_k    >= 0.70   # mix-trained; eval with zero cue channel
  mu_sigma_frozen        true

Verdict
  PASS per arm if that arm's gates + shared honesty gates pass.
  Overall winner = best PASS arm by k_acc; else NONE.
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
N_DEMOS = 4
ARMS = ("mode_bits", "icl_demos", "mix_chooser")

# --- PRE-REGISTERED GATES (frozen at first commit) ---------------------------
GATES = {
    "oracle_t1_addr": ("shared", "oracle_t1_addr", ">=", 0.90),
    "query_only_k_acc": ("shared", "query_only_k_acc", "<=", 0.35),
    "A_k_acc": ("mode_bits", "k_acc", ">=", 0.80),
    "A_t1_addr": ("mode_bits", "t1_addr", ">=", 0.80),
    "A_t4_addr": ("mode_bits", "t4_addr", ">=", 0.70),
    "A_wrong_law_addr": ("mode_bits", "wrong_law_addr", "<=", 0.25),
    "A_shuffle_addr": ("mode_bits", "shuffle_addr", "<=", 0.20),
    "A_zero_mode_k_acc": ("mode_bits", "zero_mode_k_acc", "<=", 0.35),
    "B_k_acc": ("icl_demos", "k_acc", ">=", 0.80),
    "B_t1_addr": ("icl_demos", "t1_addr", ">=", 0.80),
    "B_t4_addr": ("icl_demos", "t4_addr", ">=", 0.70),
    "B_wrong_law_addr": ("icl_demos", "wrong_law_addr", "<=", 0.25),
    "B_shuffle_addr": ("icl_demos", "shuffle_addr", "<=", 0.20),
    "B_noise_demo_k_acc": ("icl_demos", "noise_demo_k_acc", "<=", 0.35),
    "C_k_acc": ("mix_chooser", "k_acc", ">=", 0.80),
    "C_t1_addr": ("mix_chooser", "t1_addr", ">=", 0.80),
    "C_t4_addr": ("mix_chooser", "t4_addr", ">=", 0.70),
    "C_wrong_law_addr": ("mix_chooser", "wrong_law_addr", "<=", 0.25),
    "C_shuffle_addr": ("mix_chooser", "shuffle_addr", "<=", 0.20),
    "C_query_no_oracle_k": ("mix_chooser", "k_acc", ">=", 0.70),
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
    """Overwrite last n_laws dims with one-hot mode bits (geometry truncated)."""
    out = x.copy()
    out[:, -n_laws:] = 0.0
    out[np.arange(len(laws)), -n_laws + laws.astype(np.int64)] = 1.0
    return out


class ModeBitChooser(nn.Module):
    def __init__(self, d: int, n_laws: int = len(LAWS)):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, 128), nn.GELU(), nn.Linear(128, n_laws))

    def forward(self, x):
        return self.net(x)


class QueryOnlyChooser(nn.Module):
    def __init__(self, d: int, n_laws: int = len(LAWS)):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, 128), nn.GELU(), nn.Linear(128, n_laws))

    def forward(self, x):
        return self.net(x)


class OpenContextChooser(nn.Module):
    """Pick law k from M demo (x→y) pairs + query x. Optional cue channel."""

    def __init__(self, d: int, n_laws: int = len(LAWS), hidden: int = 128, use_cue: bool = False):
        super().__init__()
        self.use_cue = use_cue
        self.n_laws = n_laws
        self.pair = nn.Sequential(nn.Linear(2 * d, hidden), nn.GELU(), nn.Linear(hidden, hidden))
        self.query = nn.Sequential(nn.Linear(d, hidden), nn.GELU())
        in_dim = hidden * 2 + (n_laws if use_cue else 0)
        self.head = nn.Linear(in_dim, n_laws)

    def forward(self, demos_x, demos_y, query, cue=None):
        pair = self.pair(torch.cat((demos_x, demos_y), dim=-1))
        ctx = pair.mean(dim=1)
        q = self.query(query)
        h = torch.cat((ctx, q), dim=-1)
        if self.use_cue:
            if cue is None:
                cue = torch.zeros(query.shape[0], self.n_laws, device=query.device, dtype=query.dtype)
            h = torch.cat((h, cue), dim=-1)
        return self.head(h)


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


def train_mix_chooser(model, dx, dy, qx, laws, epochs, seed, device, gold_frac=0.5):
    """Mix gold-k one-hot cue with hat-k (detached self-pred) cue; CE → gold k."""
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    g = torch.Generator().manual_seed(seed)
    tdx = torch.tensor(dx)
    tdy = torch.tensor(dy)
    tqx = torch.tensor(qx)
    tlt = torch.tensor(laws, dtype=torch.long)
    n_laws = len(LAWS)
    model.train()
    for _ in range(epochs):
        for a, b, q, y in DataLoader(
            TensorDataset(tdx, tdy, tqx, tlt), batch_size=128, shuffle=True, generator=g
        ):
            a, b, q, y = a.to(device), b.to(device), q.to(device), y.to(device)
            B = y.shape[0]
            gold_cue = F.one_hot(y, num_classes=n_laws).float()
            with torch.no_grad():
                hat_logits = model(a, b, q, cue=torch.zeros(B, n_laws, device=device))
                hat = F.one_hot(hat_logits.argmax(-1), num_classes=n_laws).float()
            use_gold = (torch.rand(B, device=device) < gold_frac).float().unsqueeze(-1)
            cue = use_gold * gold_cue + (1.0 - use_gold) * hat
            loss = F.cross_entropy(model(a, b, q, cue=cue), y)
            opt.zero_grad()
            loss.backward()
            opt.step()


@torch.no_grad()
def predict_mode(model, x, device):
    model.eval()
    return model(torch.tensor(x, device=device)).argmax(-1).cpu().numpy().astype(np.int64)


@torch.no_grad()
def predict_icl(model, dx, dy, qx, device, cue=None):
    model.eval()
    kwargs = {}
    if cue is not None:
        kwargs["cue"] = torch.tensor(cue, device=device)
    logits = model(
        torch.tensor(dx, device=device),
        torch.tensor(dy, device=device),
        torch.tensor(qx, device=device),
        **kwargs,
    )
    return logits.argmax(-1).cpu().numpy().astype(np.int64)


def path_metrics(tok, parent, x0, law_e, k_pred):
    _, a_g1 = gold_rollout(tok, parent, x0, law_e, 1)
    _, a_g4 = gold_rollout(tok, parent, x0, law_e, 4)
    _, a_p1 = path_with_k(tok, parent, x0, k_pred, 1)
    _, a_p4 = path_with_k(tok, parent, x0, k_pred, 4)
    wrong = (k_pred + 1 + np.arange(len(k_pred)) % (len(LAWS) - 1)) % len(LAWS)
    # ensure != gold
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

    # Shared train/eval demo batches (same distribution for B/C/controls)
    dx_tr, dy_tr, qx_tr, law_tr, _ = make_demo_batch(
        tok, ducks, train_slots, parent, args.n_train, N_DEMOS, rng
    )
    dx_e, dy_e, qx_e, law_e, _ = make_demo_batch(
        tok, ducks, train_slots, parent, args.n_eval, N_DEMOS, rng
    )

    # Warm middle (for honesty that spine is alive; not used as free motion win)
    torch.manual_seed(seed)
    y_tr = np.zeros_like(qx_tr)
    for i, li in enumerate(law_tr):
        _, c, s = encode_cs(tok, qx_tr[i : i + 1])
        cp, sp = apply_law(c, s, LAWS[int(li)], parent, tok.n_slots)
        y_tr[i] = rebuild_tok(tok, cp, sp)[0]
    middle = EmbMiddle(tok.d, hidden=256).to(device)
    train_middle(middle, qx_tr, y_tr, args.epochs_middle, seed, device)

    # --- Control: query-only ---
    torch.manual_seed(seed + 11)
    qo = QueryOnlyChooser(tok.d).to(device)
    train_clf(qo, qx_tr, law_tr, args.epochs_chooser, seed + 11, device)
    k_qo = predict_mode(qo, qx_e, device)
    query_only_k_acc = float((k_qo == law_e).mean())

    _, a_g1 = gold_rollout(tok, parent, qx_e, law_e, 1)
    _, a_o = path_with_k(tok, parent, qx_e, law_e, 1)
    oracle_t1 = acc(a_o, a_g1)

    # Cross-batch shuffle of geometry dims (keep last n_laws intact for mode stuffing)
    geom_end = tok.d - n_laws
    qx_shuf = qx_e.copy()
    qx_shuf[:, :geom_end] = qx_shuf[rng.permutation(len(qx_shuf)), :geom_end]

    shared = {
        "oracle_t1_addr": oracle_t1,
        "query_only_k_acc": query_only_k_acc,
    }

    out = {"shared": shared, "mode_bits": {}, "icl_demos": {}, "mix_chooser": {}}

    # --- A: mode bits ---
    torch.manual_seed(seed + 1)
    mode_net = ModeBitChooser(tok.d).to(device)
    xs_tr = stuff_mode(qx_tr, law_tr, n_laws)
    train_clf(mode_net, xs_tr, law_tr, args.epochs_chooser, seed + 1, device)
    xs_e = stuff_mode(qx_e, law_e, n_laws)
    k_a = predict_mode(mode_net, xs_e, device)
    m_a = path_metrics(tok, parent, qx_e, law_e, k_a)
    # Shuffle geometry, keep gold mode bits → k from mode OK, path addr vs gold dies
    xs_shuf = stuff_mode(qx_shuf, law_e, n_laws)
    k_shuf = predict_mode(mode_net, xs_shuf, device)
    _, a_shuf = path_with_k(tok, parent, qx_shuf, k_shuf, 1)
    m_a["shuffle_addr"] = acc(a_shuf, a_g1)
    m_a["shuffle_mode_k_acc"] = float((k_shuf == law_e).mean())
    xs_z = qx_e.copy()
    xs_z[:, -n_laws:] = 0.0
    k_z = predict_mode(mode_net, xs_z, device)
    m_a["zero_mode_k_acc"] = float((k_z == law_e).mean())
    out["mode_bits"] = m_a

    # --- B: ICL demos ---
    torch.manual_seed(seed + 2)
    icl = OpenContextChooser(tok.d, use_cue=False).to(device)
    train_icl(icl, dx_tr, dy_tr, qx_tr, law_tr, args.epochs_chooser, seed + 2, device)
    k_b = predict_icl(icl, dx_e, dy_e, qx_e, device)
    m_b = path_metrics(tok, parent, qx_e, law_e, k_b)
    k_b_shuf = predict_icl(icl, dx_e, dy_e, qx_shuf, device)
    _, a_b_shuf = path_with_k(tok, parent, qx_shuf, k_b_shuf, 1)
    m_b["shuffle_addr"] = acc(a_b_shuf, a_g1)
    dy_noise = rng.normal(0, 1, size=dy_e.shape).astype(np.float32)
    dy_noise /= np.linalg.norm(dy_noise, axis=-1, keepdims=True) + 1e-8
    k_noise = predict_icl(icl, dx_e, dy_noise, qx_e, device)
    m_b["noise_demo_k_acc"] = float((k_noise == law_e).mean())
    out["icl_demos"] = m_b

    # --- C: mix-trained chooser (gold k + hat k cue mix); query cue = 0 ---
    torch.manual_seed(seed + 3)
    mix = OpenContextChooser(tok.d, use_cue=True).to(device)
    train_mix_chooser(
        mix, dx_tr, dy_tr, qx_tr, law_tr, args.epochs_chooser, seed + 3, device, gold_frac=0.5
    )
    zero_cue = np.zeros((len(qx_e), n_laws), dtype=np.float32)
    k_c = predict_icl(mix, dx_e, dy_e, qx_e, device, cue=zero_cue)
    m_c = path_metrics(tok, parent, qx_e, law_e, k_c)
    k_c_shuf = predict_icl(mix, dx_e, dy_e, qx_shuf, device, cue=zero_cue)
    _, a_c_shuf = path_with_k(tok, parent, qx_shuf, k_c_shuf, 1)
    m_c["shuffle_addr"] = acc(a_c_shuf, a_g1)
    gold_cue = one_hot_k(law_e, n_laws)
    k_c_oracle = predict_icl(mix, dx_e, dy_e, qx_e, device, cue=gold_cue)
    m_c["oracle_cue_k_acc"] = float((k_c_oracle == law_e).mean())
    out["mix_chooser"] = m_c

    frozen = bool(np.allclose(tok.mu, mu0) and np.allclose(tok.sigma, sig0))
    out["mu_sigma_frozen"] = frozen
    out["n_laws"] = n_laws
    return out


def mean_nested(runs):
    """Average numeric leaves under arm/shared keys."""
    keys = ("shared",) + ARMS
    mean = {k: {} for k in keys}
    for k in keys:
        metric_keys = runs[0][k].keys()
        for mk in metric_keys:
            mean[k][mk] = float(np.mean([r[k][mk] for r in runs]))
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
    return gates


def arm_verdict(gates: dict, arm: str) -> str:
    prefix = {"mode_bits": "A_", "icl_demos": "B_", "mix_chooser": "C_"}[arm]
    needed = [n for n in gates if n.startswith(prefix) or n in ("oracle_t1_addr", "query_only_k_acc", "mu_sigma_frozen")]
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
        default=str(root / "public" / "data" / "experiment_chooser_cue_ablations.json"),
    )
    args = ap.parse_args()
    device = pick_device()
    t0 = time.time()
    print(f"device={device}", flush=True)

    pre = {k: {"arm": a, "metric": m, "op": op, "thr": thr} for k, (a, m, op, thr) in GATES.items()}
    pre["mu_sigma_frozen"] = {"arm": "shared", "metric": "mu_sigma_frozen", "op": "==", "thr": 1.0}

    runs = []
    for seed in range(args.n_seeds):
        print(f"=== seed {seed} ===", flush=True)
        m = run_seed(seed, args, device)
        runs.append({"seed": seed, "metrics": m})
        print(
            {
                "qo": round(m["shared"]["query_only_k_acc"], 3),
                "A_k": round(m["mode_bits"]["k_acc"], 3),
                "B_k": round(m["icl_demos"]["k_acc"], 3),
                "C_k": round(m["mix_chooser"]["k_acc"], 3),
                "frozen": m["mu_sigma_frozen"],
            },
            flush=True,
        )

    metrics_list = [r["metrics"] for r in runs]
    mean = mean_nested(metrics_list)
    gates = score_gates(mean)
    arm_v = {arm: arm_verdict(gates, arm) for arm in ARMS}
    passed = [(arm, mean[arm]["k_acc"]) for arm in ARMS if arm_v[arm] == "PASS"]
    winner = max(passed, key=lambda x: x[1])[0] if passed else None
    overall = "PASS" if winner else "FAIL"

    payload = {
        "title": "Chooser cue ablations — mode bits / ICL demos / mix-trained chooser",
        "claim": (
            "Frozen σ; always apply_law→rebuild; compare cue regimes for law index k; "
            "query-only x is chance; wrong-law/shuffle traps."
        ),
        "device": str(device),
        "laws": list(LAWS),
        "n_demos": N_DEMOS,
        "pre_registered_gates": pre,
        "runs": runs,
        "mean": mean,
        "gates": gates,
        "arm_verdicts": arm_v,
        "winner": winner,
        "overall": overall,
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(payload, indent=2))
    print(
        json.dumps(
            {"overall": overall, "winner": winner, "arm_verdicts": arm_v, "k_acc": {a: mean[a]["k_acc"] for a in ARMS}},
            indent=2,
        )
    )
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
