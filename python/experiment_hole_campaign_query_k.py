#!/usr/bin/env python3
"""
Hole campaign Step 2 — query-only law index k (no ICL demos, no oracle k).

Mechanisms
  A slot_mlp           — MLP(slot residual) → law (no cue embedding)
  B energy_consistency — argmin_k ||middle(x) - rebuild(law_k(x))||
  C enumerate_snap     — argmin_k encode-distance after apply+rebuild vs middle snap
  D law_bank_attn      — attention over law bank from query slot only
  E prior_plus1        — always plus1 contentful prior (baseline)

PRE-REGISTERED GATES
  query_k_acc          >= 0.50
  query_t1_path_addr   >= 0.50
  query_t4_path_addr   >= 0.40
  oracle_t1_addr       >= 0.90
  noise_x_k_acc        <= 0.35
  mu_sigma_frozen      true

Winner = best query_k_acc among PASS; else NONE.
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
    LAWS,
    acc,
    apply_law,
    apply_rebuild,
    check_gate,
    encode_cs,
    make_law_batch,
    make_parent,
    pick_device,
    rebuild_tok,
    sample_addrs,
)
from experiment_open_english_walks_compare import EmbMiddle, build_open_english_tokenizer, train_middle

MECHS = ("slot_mlp", "energy_consistency", "enumerate_snap", "law_bank_attn", "prior_plus1")

GATES = {
    "query_k_acc": ("query_k_acc", ">=", 0.50),
    "query_t1_path_addr": ("query_t1_path_addr", ">=", 0.50),
    "query_t4_path_addr": ("query_t4_path_addr", ">=", 0.40),
    "oracle_t1_addr": ("oracle_t1_addr", ">=", 0.90),
    "noise_x_k_acc": ("noise_x_k_acc", "<=", 0.35),
}


class SlotMLP(nn.Module):
    def __init__(self, d: int, n_laws: int = len(LAWS)):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, 128), nn.GELU(), nn.Linear(128, n_laws))

    def forward(self, slot):
        return self.net(slot)


class LawBankAttn(nn.Module):
    def __init__(self, d: int, n_laws: int = len(LAWS)):
        super().__init__()
        self.query = nn.Sequential(nn.Linear(d, 64), nn.GELU(), nn.Linear(64, 32))
        self.law_emb = nn.Embedding(n_laws, 32)

    def forward(self, slot):
        q = self.query(slot)
        return (q @ self.law_emb.weight.T) / (32**0.5)


def slot_features(tok, x, c):
    return (x - tok.mu[c]).astype(np.float32)


def gold_rollout(tok, parent, x0, law_id, T):
    x = x0
    a = None
    for _ in range(T):
        x, a, _, _, _ = apply_rebuild(tok, parent, x, law_id)
    return x, a


def path_with_k(tok, parent, x0, k_fn, T):
    x = x0.copy()
    a = None
    ks = []
    for _ in range(T):
        k = k_fn(x)
        ks.append(k)
        x, a, _, _, _ = apply_rebuild(tok, parent, x, k)
    return x, a, ks


def run_mech(mech, tok, parent, device, rng, seed, args):
    mu0, sig0 = tok.mu.copy(), tok.sigma.copy()
    n_duck = int(tok.n_cabinets * 0.75)
    ducks = np.arange(0, n_duck)
    train_slots = np.arange(0, max(1, tok.n_slots - 4))

    x_tr, law_tr, _, y_tr = make_law_batch(tok, ducks, train_slots, args.n_per_law, parent, rng)
    _, c_tr, _ = encode_cs(tok, x_tr)
    slots_tr = slot_features(tok, x_tr, c_tr)

    torch.manual_seed(seed)
    middle = EmbMiddle(tok.d, hidden=256).to(device)
    train_middle(middle, x_tr, y_tr, args.epochs_middle, seed, device)

    plus1 = LAWS.index("plus1")

    if mech == "slot_mlp":
        torch.manual_seed(seed + 1)
        model = SlotMLP(tok.d).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
        st = torch.tensor(slots_tr)
        lt = torch.tensor(law_tr, dtype=torch.long)
        for _ in range(args.epochs_chooser):
            for sb, lb in DataLoader(TensorDataset(st, lt), batch_size=256, shuffle=True):
                sb, lb = sb.to(device), lb.to(device)
                loss = F.cross_entropy(model(sb), lb)
                opt.zero_grad()
                loss.backward()
                opt.step()

        @torch.no_grad()
        def k_fn(x):
            _, c, _ = encode_cs(tok, x)
            slot = torch.tensor(slot_features(tok, x, c), device=device)
            return model(slot).argmax(-1).cpu().numpy().astype(np.int64)

    elif mech == "law_bank_attn":
        torch.manual_seed(seed + 1)
        model = LawBankAttn(tok.d).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
        st = torch.tensor(slots_tr)
        lt = torch.tensor(law_tr, dtype=torch.long)
        for _ in range(args.epochs_chooser):
            for sb, lb in DataLoader(TensorDataset(st, lt), batch_size=256, shuffle=True):
                sb, lb = sb.to(device), lb.to(device)
                loss = F.cross_entropy(model(sb), lb)
                opt.zero_grad()
                loss.backward()
                opt.step()

        @torch.no_grad()
        def k_fn(x):
            _, c, _ = encode_cs(tok, x)
            slot = torch.tensor(slot_features(tok, x, c), device=device)
            return model(slot).argmax(-1).cpu().numpy().astype(np.int64)

    elif mech == "energy_consistency":
        @torch.no_grad()
        def k_fn(x):
            with torch.no_grad():
                yhat = middle(torch.tensor(x, device=device)).cpu().numpy().astype(np.float32)
            scores = []
            for li, name in enumerate(LAWS):
                _, c, s = encode_cs(tok, x)
                cp, sp = apply_law(c, s, name, parent, tok.n_slots)
                yk = rebuild_tok(tok, cp, sp)
                # energy = 1 - cos
                cos = (yhat * yk).sum(1) / (
                    (np.linalg.norm(yhat, axis=1) + 1e-8) * (np.linalg.norm(yk, axis=1) + 1e-8)
                )
                scores.append(cos)
            # pick law with max cos(middle(x), rebuild(k))
            stacked = np.stack(scores, axis=1)
            return stacked.argmax(1).astype(np.int64)

    elif mech == "enumerate_snap":
        @torch.no_grad()
        def k_fn(x):
            with torch.no_grad():
                yhat = middle(torch.tensor(x, device=device)).cpu().numpy().astype(np.float32)
            a_hat = tok.encode_vec(yhat, method="factorized").astype(np.int64)
            _, c, s = encode_cs(tok, x)
            # Score each law by cos(middle(x), rebuild(k)); snap match as bonus
            scores = []
            for name in LAWS:
                cp, sp = apply_law(c, s, name, parent, tok.n_slots)
                yk = rebuild_tok(tok, cp, sp)
                cos = (yhat * yk).sum(1) / (
                    (np.linalg.norm(yhat, axis=1) + 1e-8) * (np.linalg.norm(yk, axis=1) + 1e-8)
                )
                ya = cp * tok.n_slots + sp
                bonus = (ya == a_hat).astype(np.float32) * 0.1
                scores.append(cos + bonus)
            return np.stack(scores, axis=1).argmax(1).astype(np.int64)

    elif mech == "prior_plus1":

        def k_fn(x):
            return np.full(len(x), plus1, dtype=np.int64)

    else:
        raise ValueError(mech)

    # Eval: (x, law) from law-batch distribution — law is label only for scoring
    x0, law_e, _, _ = make_law_batch(tok, ducks, train_slots, max(1, args.n_eval // len(LAWS)), parent, rng)
    # subsample to n_eval
    if len(x0) > args.n_eval:
        sel = rng.choice(len(x0), size=args.n_eval, replace=False)
        x0, law_e = x0[sel], law_e[sel]

    k_pred = k_fn(x0)
    query_k_acc = float((k_pred == law_e).mean())

    _, a_g1 = gold_rollout(tok, parent, x0, law_e, 1)
    _, a_p1, _ = path_with_k(tok, parent, x0, k_fn, 1)
    _, a_g4 = gold_rollout(tok, parent, x0, law_e, 4)
    _, a_p4, _ = path_with_k(tok, parent, x0, k_fn, 4)

    x_o, a_o = gold_rollout(tok, parent, x0, law_e, 1)
    oracle_t1 = acc(a_o, a_g1)

    # Noise trap
    x_noise = rng.normal(0, 1, size=x0.shape).astype(np.float32)
    x_noise /= np.linalg.norm(x_noise, axis=1, keepdims=True) + 1e-8
    k_noise = k_fn(x_noise)
    noise_k = float((k_noise == law_e).mean())

    frozen = bool(np.allclose(tok.mu, mu0) and np.allclose(tok.sigma, sig0))
    return {
        "query_k_acc": query_k_acc,
        "query_t1_path_addr": acc(a_p1, a_g1),
        "query_t4_path_addr": acc(a_p4, a_g4),
        "oracle_t1_addr": oracle_t1,
        "noise_x_k_acc": noise_k,
        "mu_sigma_frozen": frozen,
    }


def judge_mech(metrics_by_seed):
    mean = {
        k: float(np.mean([m[k] for m in metrics_by_seed]))
        for k in (
            "query_k_acc",
            "query_t1_path_addr",
            "query_t4_path_addr",
            "oracle_t1_addr",
            "noise_x_k_acc",
        )
    }
    mean["mu_sigma_frozen"] = all(m["mu_sigma_frozen"] for m in metrics_by_seed)
    gates = {}
    for name, (key, op, thr) in GATES.items():
        gates[name] = {
            "value": mean[key],
            "op": op,
            "thr": thr,
            "pass": check_gate(op, mean[key], thr),
        }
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
    ap.add_argument("--n-per-law", type=int, default=400)
    ap.add_argument("--n-eval", type=int, default=512)
    ap.add_argument("--epochs-middle", type=int, default=25)
    ap.add_argument("--epochs-chooser", type=int, default=30)
    ap.add_argument("--n-seeds", type=int, default=2)
    ap.add_argument(
        "--out",
        default=str(root / "public" / "data" / "experiment_hole_campaign_query_k.json"),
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
            parent = make_parent(tok.n_cabinets)
            m = run_mech(mech, tok, parent, device, rng, seed, args)
            runs.append({"seed": seed, "metrics": m})
            print(
                " ",
                {
                    "k": round(m["query_k_acc"], 3),
                    "t1": round(m["query_t1_path_addr"], 3),
                    "t4": round(m["query_t4_path_addr"], 3),
                    "noise": round(m["noise_x_k_acc"], 3),
                },
                flush=True,
            )
        results[mech] = {"runs": runs, "judgment": judge_mech([r["metrics"] for r in runs])}

    passed = [
        (m, results[m]["judgment"]["mean"]["query_k_acc"])
        for m in MECHS
        if results[m]["judgment"]["verdict"] == "PASS"
    ]
    winner = max(passed, key=lambda x: x[1])[0] if passed else None

    payload = {
        "title": "Hole campaign Step2 — query-only open k (5 mechanisms)",
        "baseline": "gauge query-only k_acc≈0.195",
        "device": str(device),
        "pre_registered_gates": pre,
        "mechanisms": MECHS,
        "results": results,
        "winner": winner,
        "winner_note": f"{winner} passed" if winner else "NONE — no mechanism passed",
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(payload, indent=2))
    print(json.dumps({"winner": winner, "verdicts": {m: results[m]["judgment"]["verdict"] for m in MECHS}}, indent=2))
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
