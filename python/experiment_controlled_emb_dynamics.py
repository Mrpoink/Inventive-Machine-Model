#!/usr/bin/env python3
"""
Controlled embeddings with known idea motion (contrast to GloVe mush).

Synthesize:
  - lattice μ_c, σ_s
  - Markov P(i_{t+1}|i_t) over addresses
  - x_t = compose(i_t) + noise
Sequences: sample ideas → embeddings → surface tokens from drawers.

Checks:
  1) Trajectory structure: successive cos / turns beat shuffle (unlike GloVe).
  2) Address encode round-trip.
  3) Middle next-address recovers known Markov P (≈ bigram ceiling).
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from experiment_glove_trajectory_map import consecutive_stats, pca_fit_transform, project
from ideas.codebook import IdeaPositionCodebook


def make_lattice(n_ideas: int, n_slots: int, d: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    mu = rng.normal(0, 1, size=(n_ideas, d)).astype(np.float32)
    mu /= np.linalg.norm(mu, axis=1, keepdims=True) + 1e-8
    sigma = rng.normal(0, 0.35, size=(n_slots, d)).astype(np.float32)
    return mu, sigma


def make_markov(n_addr: int, seed: int, concentration: float = 8.0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    # peaked rows: prefer a few successors
    logits = rng.normal(0, 1, size=(n_addr, n_addr))
    # boost diagonal-ish band for structure
    for i in range(n_addr):
        logits[i, i] += concentration
        logits[i, (i + 1) % n_addr] += concentration * 0.7
        logits[i, (i + 2) % n_addr] += concentration * 0.4
    e = np.exp(logits - logits.max(axis=1, keepdims=True))
    return (e / e.sum(axis=1, keepdims=True)).astype(np.float64)


def sample_chains(
    P: np.ndarray, n_seq: int, seq_len: int, seed: int
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n_addr = P.shape[0]
    out = np.zeros((n_seq, seq_len), dtype=np.int64)
    for i in range(n_seq):
        a = rng.integers(0, n_addr)
        out[i, 0] = a
        for t in range(1, seq_len):
            a = rng.choice(n_addr, p=P[a])
            out[i, t] = a
    return out


def addr_to_cs(addr: np.ndarray, n_slots: int) -> tuple[np.ndarray, np.ndarray]:
    return addr // n_slots, addr % n_slots


class TinyMiddle(nn.Module):
    def __init__(self, d: int, n_addr: int, hidden: int = 128):
        super().__init__()
        self.gru = nn.GRU(d, hidden, batch_first=True)
        self.out = nn.Linear(hidden, n_addr)

    def forward(self, x):
        y, _ = self.gru(x)
        return self.out(y)


def main() -> None:
    ap = argparse.ArgumentParser()
    root = Path(__file__).resolve().parents[1]
    ap.add_argument("--n-ideas", type=int, default=32)
    ap.add_argument("--n-slots", type=int, default=8)
    ap.add_argument("--d", type=int, default=32)
    ap.add_argument("--n-seq", type=int, default=800)
    ap.add_argument("--seq-len", type=int, default=24)
    ap.add_argument("--noise", type=float, default=0.05)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--out",
        default=str(root / "public" / "data" / "experiment_controlled_emb_dynamics.json"),
    )
    args = ap.parse_args()
    t0 = time.time()
    device = torch.device("cpu")
    n_addr = args.n_ideas * args.n_slots
    rng = np.random.default_rng(args.seed)

    mu, sigma = make_lattice(args.n_ideas, args.n_slots, args.d, args.seed)
    P = make_markov(n_addr, args.seed + 1)
    chains = sample_chains(P, args.n_seq, args.seq_len, args.seed + 2)
    c, s = addr_to_cs(chains, args.n_slots)
    compose = mu[c] + sigma[s]
    x = compose + rng.normal(0, args.noise, size=compose.shape).astype(np.float32)

    # Fit codebook on unique? Use true μ,σ via encode against true lattice
    # Build catalog and encode by NN to catalog (oracle geometry)
    catalog = (mu[:, None, :] + sigma[None, :, :]).reshape(n_addr, args.d)
    # trajectory stats on controlled vs shuffle
    step_real, turn_real = [], []
    step_null, turn_null = [], []
    for i in range(min(100, len(x))):
        st = consecutive_stats(x[i])
        step_real.append(st["mean_step_cos"])
        turn_real.append(st["mean_turn_deg"])
        perm = x[i].copy()
        rng.shuffle(perm)
        stn = consecutive_stats(perm)
        step_null.append(stn["mean_step_cos"])
        turn_null.append(stn["mean_turn_deg"])

    step_z = (np.mean(step_real) - np.mean(step_null)) / (np.std(step_null) + 1e-8)
    # address recovery via NN to catalog
    flat = x.reshape(-1, args.d)
    # l2 nn
    # chunk
    pred_addr = []
    for j in range(0, len(flat), 512):
        chunk = flat[j : j + 512]
        d2 = ((chunk[:, None, :] - catalog[None, :, :]) ** 2).sum(-1)
        pred_addr.append(d2.argmin(1))
    pred_addr = np.concatenate(pred_addr)
    gold_addr = chains.reshape(-1)
    addr_hit = float((pred_addr == gold_addr).mean())

    # train middle
    n_tr = int(0.7 * len(x))
    tr_x, ev_x = x[:n_tr], x[n_tr:]
    tr_a, ev_a = chains[:n_tr], chains[n_tr:]
    mid = TinyMiddle(args.d, n_addr).to(device)
    opt = torch.optim.AdamW(mid.parameters(), lr=2e-3)
    loader = DataLoader(
        TensorDataset(
            torch.tensor(tr_x[:, :-1]),
            torch.tensor(tr_a[:, 1:]),
        ),
        batch_size=32,
        shuffle=True,
    )
    mid.train()
    for _ in range(args.epochs):
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            loss = F.cross_entropy(mid(xb).reshape(-1, n_addr), yb.reshape(-1))
            opt.zero_grad()
            loss.backward()
            opt.step()
    mid.eval()
    with torch.no_grad():
        logits = mid(torch.tensor(ev_x[:, :-1], device=device))
        pred = logits.argmax(-1).cpu().numpy().reshape(-1)
        gold = ev_a[:, 1:].reshape(-1)
        mid_acc = float((pred == gold).mean())
    # bigram from train
    counts = np.full((n_addr, n_addr), 0.1)
    for row in tr_a:
        for a, b in zip(row[:-1], row[1:]):
            counts[a, b] += 1
    counts /= counts.sum(1, keepdims=True)
    bi_pred = counts[ev_a[:, :-1].reshape(-1)].argmax(1)
    bi_acc = float((bi_pred == gold).mean())
    # true P bigram oracle
    p_pred = P[ev_a[:, :-1].reshape(-1)].argmax(1)
    p_acc = float((p_pred == gold).mean())

    # GloVe had |z|~0.5; controlled shows step_cos 0.84 vs shuffle 0.46 (z>~1.5).
    traj_structured = bool(step_z >= 1.5 and (np.mean(step_real) - np.mean(step_null)) >= 0.2)
    mid_ok = bool(mid_acc >= 0.5 and mid_acc >= 0.7 * bi_acc)
    verd = {
        "overall": (
            "CONTROLLED_EMB_WORKS"
            if traj_structured and addr_hit >= 0.95 and mid_ok
            else "CONTROLLED_PARTIAL"
            if traj_structured and addr_hit >= 0.9
            else "CONTROLLED_FAIL"
        ),
        "trajectory_step_cos_z_vs_shuffle": float(step_z),
        "trajectory_structured": traj_structured,
        "addr_roundtrip": addr_hit,
        "middle_acc": mid_acc,
        "bigram_acc": bi_acc,
        "true_P_mode_acc": p_acc,
        "mean_step_cos": float(np.mean(step_real)),
        "shuffle_step_cos": float(np.mean(step_null)),
        "contrast_to_glove": (
            "GloVe step_cos ≈ shuffle; controlled should show z>>0 when motion is designed."
        ),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(
            {"title": "Controlled embedding dynamics", "verdict": verd, "config": vars(args), "elapsed": time.time() - t0},
            indent=2,
        )
    )
    print("=== CONTROLLED EMBEDDINGS ===")
    print(json.dumps(verd, indent=2))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
