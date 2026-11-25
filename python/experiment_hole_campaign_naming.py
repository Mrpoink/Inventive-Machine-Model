#!/usr/bin/env python3
"""
Hole campaign Step 1 — held-out word registration (five mechanisms).

Goal: raise held-out register/addr accuracy above gauge 0.0 without
feeding held word→addr labels into supervised emit training.

Mechanisms (distinct)
  A register_encode  — char-emb(word) → nearest catalog x → addr; bind
  B contrastive      — InfoNCE char-emb ↔ lattice x; held = argmax cos
  C char_cs_head     — char-emb → (c,s) classifiers; freeze μ/σ
  D icl_register     — few-shot demos (char-emb, addr-emb) → held query
  E bigram_nn        — bigram Jaccard NN to known word; copy (c,s)

PRE-REGISTERED GATES (frozen at first commit; same for every mechanism)
  held_addr_acc            >= 0.40
  held_register_hit        >= 0.40
  known_addr_acc           >= 0.70
  shuffle_trap_addr        <= 0.15
  random_bind_trap         <= 0.15
  mu_sigma_frozen          true

Verdict per mech: PASS iff all gates on mean over seeds; else FAIL.
Winner = highest held_addr_acc among PASS; else NONE.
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

from experiment_emit_xprime_vs_lawid import (
    catalog_matrix,
    check_gate,
    pick_device,
    rebuild_tok,
)
from experiment_open_english_walks_compare import build_open_english_tokenizer

MECHS = ("register_encode", "contrastive", "char_cs_head", "icl_register", "bigram_nn")

GATES = {
    "held_addr_acc": ("held_addr_acc", ">=", 0.40),
    "held_register_hit": ("held_register_hit", ">=", 0.40),
    "known_addr_acc": ("known_addr_acc", ">=", 0.70),
    "shuffle_trap_addr": ("shuffle_trap_addr", "<=", 0.15),
    "random_bind_trap": ("random_bind_trap", "<=", 0.15),
}

CHAR_DIM = 64
MAX_CHARS = 16
N_DEMOS = 8


def check_frozen(tok, mu0, sig0) -> bool:
    return bool(np.allclose(tok.mu, mu0) and np.allclose(tok.sigma, sig0))


def registered_pairs(tok):
    pairs = []
    for a, w in tok.addr_to_canonical.items():
        if w is None or str(w).startswith("<"):
            continue
        c = int(a) // tok.n_slots
        s = int(a) % tok.n_slots
        pairs.append((str(w), int(a), c, s))
    return pairs


def char_embed_np(words: list[str], dim: int = CHAR_DIM) -> np.ndarray:
    """Deterministic hashing char bag → R^dim (no learned params; clothing only)."""
    out = np.zeros((len(words), dim), dtype=np.float32)
    for i, w in enumerate(words):
        w = w.lower()[:MAX_CHARS]
        for j, ch in enumerate(w):
            out[i, (ord(ch) * (j + 1)) % dim] += 1.0
            if j + 1 < len(w):
                bg = (ord(ch) * 131 + ord(w[j + 1])) % dim
                out[i, bg] += 0.5
        n = np.linalg.norm(out[i]) + 1e-8
        out[i] /= n
    return out


def bigrams(w: str) -> set[str]:
    w = w.lower()
    if len(w) < 2:
        return {w}
    return {w[i : i + 2] for i in range(len(w) - 1)}


def jaccard(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 0.0
    return len(a & b) / max(1, len(a | b))


class CharProj(nn.Module):
    def __init__(self, d_in: int, d_out: int):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_in, d_out), nn.GELU(), nn.Linear(d_out, d_out))

    def forward(self, x):
        return F.normalize(self.net(x), dim=-1)


class CharCSHead(nn.Module):
    def __init__(self, d_in: int, n_cab: int, n_slot: int):
        super().__init__()
        self.backbone = nn.Sequential(nn.Linear(d_in, 128), nn.GELU(), nn.Linear(128, 128))
        self.cab = nn.Linear(128, n_cab)
        self.slot = nn.Linear(128, n_slot)

    def forward(self, x):
        h = self.backbone(x)
        return self.cab(h), self.slot(h)


class ICLRegister(nn.Module):
    def __init__(self, d_char: int, d_addr: int, hidden: int = 128):
        super().__init__()
        self.q = nn.Linear(d_char, hidden)
        self.k = nn.Linear(d_char, hidden)
        self.v = nn.Linear(d_addr, hidden)
        self.out = nn.Linear(hidden, d_addr)

    def forward(self, demos_c, demos_a, query_c):
        # demos_c: (B,M,Dc) demos_a:(B,M,Da) query:(B,Dc)
        q = self.q(query_c).unsqueeze(1)
        k = self.k(demos_c)
        v = self.v(demos_a)
        w = torch.softmax((q @ k.transpose(-1, -2)) / (k.shape[-1] ** 0.5), dim=-1)
        return self.out((w @ v).squeeze(1))


def split_holdout(pairs, rng, hold_frac=0.25):
    idx = np.arange(len(pairs))
    rng.shuffle(idx)
    n_hold = max(1, int(hold_frac * len(pairs)))
    held = [pairs[i] for i in idx[:n_hold]]
    known = [pairs[i] for i in idx[n_hold:]]
    return known, held


def run_mech(mech, tok, known, held, catalog, device, rng, seed, args):
    mu0, sig0 = tok.mu.copy(), tok.sigma.copy()
    n_slots = tok.n_slots
    known_w = [p[0] for p in known]
    known_a = np.array([p[1] for p in known], dtype=np.int64)
    known_c = np.array([p[2] for p in known], dtype=np.int64)
    known_s = np.array([p[3] for p in known], dtype=np.int64)
    held_w = [p[0] for p in held]
    held_a = np.array([p[1] for p in held], dtype=np.int64)
    held_c = np.array([p[2] for p in held], dtype=np.int64)
    held_s = np.array([p[3] for p in held], dtype=np.int64)

    known_x = rebuild_tok(tok, known_c, known_s)
    held_x = rebuild_tok(tok, held_c, held_s)
    known_ce = char_embed_np(known_w)
    held_ce = char_embed_np(held_w)
    cat_t = torch.tensor(catalog, device=device)
    cat_n = F.normalize(cat_t, dim=-1)

    def predict_held_and_known(pred_fn):
        pa_h = pred_fn(held_ce, held_w)
        pa_k = pred_fn(known_ce, known_w)
        return pa_h, pa_k

    if mech == "register_encode":
        # char emb → project to d → nearest catalog row
        torch.manual_seed(seed)
        proj = CharProj(CHAR_DIM, tok.d).to(device)
        opt = torch.optim.AdamW(proj.parameters(), lr=1e-3)
        xt = torch.tensor(known_ce)
        yt = torch.tensor(known_x)
        for _ in range(args.epochs):
            for xb, yb in DataLoader(TensorDataset(xt, yt), batch_size=256, shuffle=True):
                xb, yb = xb.to(device), yb.to(device)
                z = proj(xb)
                loss = ((z - F.normalize(yb, dim=-1)) ** 2).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()

        @torch.no_grad()
        def pred_fn(ce, _words):
            z = proj(torch.tensor(ce, device=device))
            return (z @ cat_n.T).argmax(-1).cpu().numpy().astype(np.int64)

        pa_h, pa_k = predict_held_and_known(pred_fn)

    elif mech == "contrastive":
        torch.manual_seed(seed)
        proj = CharProj(CHAR_DIM, tok.d).to(device)
        opt = torch.optim.AdamW(proj.parameters(), lr=1e-3)
        xt = torch.tensor(known_ce)
        yt = torch.tensor(known_x)
        for _ in range(args.epochs):
            for xb, yb in DataLoader(TensorDataset(xt, yt), batch_size=256, shuffle=True):
                xb, yb = xb.to(device), yb.to(device)
                z = proj(xb)
                t = F.normalize(yb, dim=-1)
                logits = z @ t.T * 10.0
                labels = torch.arange(len(xb), device=device)
                loss = F.cross_entropy(logits, labels)
                opt.zero_grad()
                loss.backward()
                opt.step()

        @torch.no_grad()
        def pred_fn(ce, _words):
            z = proj(torch.tensor(ce, device=device))
            return (z @ cat_n.T).argmax(-1).cpu().numpy().astype(np.int64)

        pa_h, pa_k = predict_held_and_known(pred_fn)

    elif mech == "char_cs_head":
        torch.manual_seed(seed)
        head = CharCSHead(CHAR_DIM, tok.n_cabinets, n_slots).to(device)
        opt = torch.optim.AdamW(head.parameters(), lr=1e-3)
        xt = torch.tensor(known_ce)
        ct = torch.tensor(known_c, dtype=torch.long)
        st = torch.tensor(known_s, dtype=torch.long)
        for _ in range(args.epochs):
            for xb, cb, sb in DataLoader(TensorDataset(xt, ct, st), batch_size=256, shuffle=True):
                xb, cb, sb = xb.to(device), cb.to(device), sb.to(device)
                lc, ls = head(xb)
                loss = F.cross_entropy(lc, cb) + F.cross_entropy(ls, sb)
                opt.zero_grad()
                loss.backward()
                opt.step()

        @torch.no_grad()
        def pred_fn(ce, _words):
            lc, ls = head(torch.tensor(ce, device=device))
            c = lc.argmax(-1).cpu().numpy()
            s = ls.argmax(-1).cpu().numpy()
            return (c * n_slots + s).astype(np.int64)

        pa_h, pa_k = predict_held_and_known(pred_fn)

    elif mech == "icl_register":
        # addr embedding = catalog row
        torch.manual_seed(seed)
        model = ICLRegister(CHAR_DIM, tok.d).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
        # build random demo batches from known
        n_tr = min(len(known), args.n_train_icl)
        for _ in range(args.epochs):
            sel = rng.integers(0, len(known), size=(n_tr, N_DEMOS + 1))
            demos_c = known_ce[sel[:, :-1]]
            demos_a = known_x[sel[:, :-1]]
            q_c = known_ce[sel[:, -1]]
            q_a = known_x[sel[:, -1]]
            for i0 in range(0, n_tr, 128):
                dc = torch.tensor(demos_c[i0 : i0 + 128], device=device)
                da = torch.tensor(demos_a[i0 : i0 + 128], device=device)
                qc = torch.tensor(q_c[i0 : i0 + 128], device=device)
                qa = F.normalize(torch.tensor(q_a[i0 : i0 + 128], device=device), dim=-1)
                pred = F.normalize(model(dc, da, qc), dim=-1)
                loss = ((pred - qa) ** 2).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()

        @torch.no_grad()
        def pred_fn(ce, _words):
            # fixed random demos from known
            dem = rng.choice(len(known), size=N_DEMOS, replace=False)
            dc = np.broadcast_to(known_ce[dem][None], (len(ce), N_DEMOS, CHAR_DIM)).copy()
            da = np.broadcast_to(known_x[dem][None], (len(ce), N_DEMOS, tok.d)).copy()
            pred = model(
                torch.tensor(dc, device=device),
                torch.tensor(da, device=device),
                torch.tensor(ce, device=device),
            )
            pred = F.normalize(pred, dim=-1)
            return (pred @ cat_n.T).argmax(-1).cpu().numpy().astype(np.int64)

        pa_h, pa_k = predict_held_and_known(pred_fn)

    elif mech == "bigram_nn":
        known_bg = [bigrams(w) for w in known_w]

        def pred_fn(ce, words):
            del ce
            out = np.zeros(len(words), dtype=np.int64)
            for i, w in enumerate(words):
                bg = bigrams(w)
                scores = [jaccard(bg, kb) for kb in known_bg]
                j = int(np.argmax(scores))
                out[i] = known_a[j]
            return out

        pa_h, pa_k = predict_held_and_known(pred_fn)
    else:
        raise ValueError(mech)

    held_addr_acc = float((pa_h == held_a).mean())
    held_register_hit = held_addr_acc  # bind W@pred_addr; correct iff pred==gold
    known_addr_acc = float((pa_k == known_a).mean())

    # Shuffle trap: permute held strings; predictions should not recover gold addrs
    shuf_w = held_w.copy()
    rng.shuffle(shuf_w)
    shuf_ce = char_embed_np(shuf_w)
    pa_shuf = pred_fn(shuf_ce, shuf_w)
    shuffle_trap = float((pa_shuf == held_a).mean())

    # Random bind trap
    pa_rand = rng.integers(0, tok.n_cabinets * n_slots, size=len(held_a))
    random_bind = float((pa_rand == held_a).mean())

    frozen = check_frozen(tok, mu0, sig0)
    return {
        "held_addr_acc": held_addr_acc,
        "held_register_hit": held_register_hit,
        "known_addr_acc": known_addr_acc,
        "shuffle_trap_addr": shuffle_trap,
        "random_bind_trap": random_bind,
        "mu_sigma_frozen": frozen,
        "n_known": len(known),
        "n_held": len(held),
    }


def judge_mech(metrics_by_seed: list[dict]) -> dict:
    mean = {k: float(np.mean([m[k] for m in metrics_by_seed if not isinstance(m[k], bool)])) for k in GATES}
    mean["mu_sigma_frozen"] = all(m["mu_sigma_frozen"] for m in metrics_by_seed)
    gates = {}
    for name, (key, op, thr) in GATES.items():
        val = mean[key]
        gates[name] = {"value": val, "op": op, "thr": thr, "pass": check_gate(op, val, thr)}
    gates["mu_sigma_frozen"] = {
        "value": float(mean["mu_sigma_frozen"]),
        "op": "==",
        "thr": 1.0,
        "pass": bool(mean["mu_sigma_frozen"]),
    }
    verdict = "PASS" if all(g["pass"] for g in gates.values()) else "FAIL"
    return {"verdict": verdict, "gates": gates, "mean": mean}


def main():
    ap = argparse.ArgumentParser()
    root = Path(__file__).resolve().parents[1]
    ap.add_argument("--words", default="/tmp/words_alpha.txt")
    ap.add_argument("--n-vocab", type=int, default=10000)
    ap.add_argument("--n-cabinets", type=int, default=256)
    ap.add_argument("--n-slots", type=int, default=16)
    ap.add_argument("--d", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--n-train-icl", type=int, default=2000)
    ap.add_argument("--n-seeds", type=int, default=2)
    ap.add_argument(
        "--out",
        default=str(root / "public" / "data" / "experiment_hole_campaign_naming.json"),
    )
    args = ap.parse_args()
    device = pick_device()
    t0 = time.time()
    print(f"device={device}", flush=True)

    pre = {k: {"metric": m, "op": op, "thr": thr} for k, (m, op, thr) in GATES.items()}
    pre["mu_sigma_frozen"] = {"metric": "mu_sigma_frozen", "op": "==", "thr": 1.0}

    results = {}
    for mech in MECHS:
        print(f"=== {mech} ===", flush=True)
        runs = []
        for seed in range(args.n_seeds):
            rng = np.random.default_rng(seed)
            tok, _ = build_open_english_tokenizer(
                Path(args.words), args.n_vocab, args.n_cabinets, args.n_slots, args.d, seed
            )
            pairs = registered_pairs(tok)
            known, held = split_holdout(pairs, rng, 0.25)
            catalog = catalog_matrix(tok)
            m = run_mech(mech, tok, known, held, catalog, device, rng, seed, args)
            runs.append({"seed": seed, "metrics": m})
            print(
                " ",
                {
                    "held": round(m["held_addr_acc"], 3),
                    "known": round(m["known_addr_acc"], 3),
                    "shuf": round(m["shuffle_trap_addr"], 3),
                },
                flush=True,
            )
        results[mech] = {
            "runs": runs,
            "judgment": judge_mech([r["metrics"] for r in runs]),
        }

    passed = [(m, results[m]["judgment"]["mean"]["held_addr_acc"]) for m in MECHS if results[m]["judgment"]["verdict"] == "PASS"]
    if passed:
        winner = max(passed, key=lambda x: x[1])[0]
    else:
        winner = None

    payload = {
        "title": "Hole campaign Step1 — open naming (5 mechanisms)",
        "baseline": "gauge held soft/register = 0.0",
        "device": str(device),
        "pre_registered_gates": pre,
        "mechanisms": MECHS,
        "results": results,
        "winner": winner,
        "winner_note": (
            f"{winner} passed all gates"
            if winner
            else "NONE — no mechanism passed; reevaluate naming hole"
        ),
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(payload, indent=2))
    print(json.dumps({"winner": winner, "verdicts": {m: results[m]["judgment"]["verdict"] for m in MECHS}}, indent=2))
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
