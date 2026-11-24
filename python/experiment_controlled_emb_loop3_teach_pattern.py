#!/usr/bin/env python3
"""
Controlled emb loop 3 — teach the transition PATTERN, not just seen edges.

World: same recipe (x = μ+σ+ε, Markov P with ring bias self/+1/+2).
Invent = predict withheld medium-freq edges without training CE on them.

Middles:
  1) memorize_gru     — baseline (Loop2 failure mode)
  2) ring_head        — shared offset biases {0,+1,+2,...} + weak ctx
  3) ring_only        — offsets only (no ctx) — pure pattern ceiling for invent
  4) factor_trans     — addr embed → MLP → next-addr logits (shared rule)
  5) ring_plus_gru    — GRU residual over ring prior

Integrity: shuffle control, ceiling (train with held), beat unigram+restricted.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from experiment_controlled_emb_dynamics import (
    TinyMiddle,
    make_lattice,
    make_markov,
    sample_chains,
)
from experiment_controlled_emb_loop2 import (
    build_bigrams,
    catalog_of,
    emit_embeddings,
    held_metrics,
    nn_addr,
)
from experiment_nplus1_loop5_invent_reform import pair_mask
from experiment_nplus1_loop6_transition_scale import choose_freq_transition_holdout


class RingHead(nn.Module):
    """
    logits[b,t,a'] = ctx_bias[b,t,a'] + sum_k w_k * 1[a' == (a_t + k) mod N]
    w_k shared across all addresses — this IS the teachable pattern.
    """

    def __init__(self, d: int, n_addr: int, offsets: tuple[int, ...] = (0, 1, 2, 3, -1), hidden: int = 64):
        super().__init__()
        self.n_addr = n_addr
        self.offsets = list(offsets)
        self.w = nn.Parameter(torch.zeros(len(offsets)))
        # small context term so it can deviate when evidence exists
        self.ctx = nn.Sequential(
            nn.Linear(d, hidden),
            nn.GELU(),
            nn.Linear(hidden, n_addr),
        )
        self.ctx_scale = nn.Parameter(torch.tensor(0.1))

    def forward(self, x: torch.Tensor, prev_addr: torch.Tensor) -> torch.Tensor:
        # x (B,T,d), prev_addr (B,T)
        b, t, _ = x.shape
        ctx = self.ctx(x) * self.ctx_scale
        ring = torch.zeros(b, t, self.n_addr, device=x.device, dtype=x.dtype)
        for i, k in enumerate(self.offsets):
            tgt = (prev_addr + k) % self.n_addr
            ring.scatter_add_(
                2,
                tgt.unsqueeze(-1),
                self.w[i].expand(b, t, 1),
            )
        return ctx + ring


class RingOnly(nn.Module):
    """Pattern-only: no context path — invent upper bound if ring matches P."""

    def __init__(self, n_addr: int, offsets: tuple[int, ...] = (0, 1, 2, 3, -1)):
        super().__init__()
        self.n_addr = n_addr
        self.offsets = list(offsets)
        self.w = nn.Parameter(torch.zeros(len(offsets)))

    def forward(self, x: torch.Tensor, prev_addr: torch.Tensor) -> torch.Tensor:
        b, t = prev_addr.shape
        ring = torch.zeros(b, t, self.n_addr, device=prev_addr.device, dtype=torch.float32)
        for i, k in enumerate(self.offsets):
            tgt = (prev_addr + k) % self.n_addr
            ring.scatter_add_(2, tgt.unsqueeze(-1), self.w[i].expand(b, t, 1))
        return ring


class FactorTransition(nn.Module):
    """Shared rule: embed(prev_addr) + pool(ctx) → next logits."""

    def __init__(self, d: int, n_addr: int, hidden: int = 128):
        super().__init__()
        self.addr_emb = nn.Embedding(n_addr, hidden)
        self.ctx = nn.GRU(d, hidden, batch_first=True)
        self.out = nn.Sequential(
            nn.Linear(hidden * 2, hidden),
            nn.GELU(),
            nn.Linear(hidden, n_addr),
        )

    def forward(self, x: torch.Tensor, prev_addr: torch.Tensor) -> torch.Tensor:
        h, _ = self.ctx(x)
        ae = self.addr_emb(prev_addr)
        return self.out(torch.cat([h, ae], dim=-1))


class RingPlusGRU(nn.Module):
    def __init__(self, d: int, n_addr: int, hidden: int = 128):
        super().__init__()
        self.ring = RingOnly(n_addr)
        self.gru = TinyMiddle(d, n_addr, hidden=hidden)
        self.res_scale = nn.Parameter(torch.tensor(0.5))

    def forward(self, x: torch.Tensor, prev_addr: torch.Tensor) -> torch.Tensor:
        return self.ring(x, prev_addr) + self.res_scale * self.gru(x)


def train_middle(
    middle: nn.Module,
    x_tr: np.ndarray,
    a_tr: np.ndarray,
    held: set,
    n_addr: int,
    epochs: int,
    seed: int,
    device: torch.device,
    *,
    mask_held: bool,
    shuffle: bool,
    needs_prev: bool,
) -> None:
    an = a_tr[:, 1:].copy()
    ap = a_tr[:, :-1].copy()
    if shuffle:
        rng = np.random.default_rng(seed + 99)
        flat = an.reshape(-1).copy()
        rng.shuffle(flat)
        an = flat.reshape(an.shape)
    opt = torch.optim.AdamW(middle.parameters(), lr=2e-3, weight_decay=1e-4)
    g = torch.Generator().manual_seed(seed + 3)
    loader = DataLoader(
        TensorDataset(
            torch.tensor(x_tr[:, :-1]),
            torch.tensor(ap),
            torch.tensor(an),
        ),
        batch_size=32,
        shuffle=True,
        generator=g,
    )
    held_codes = {a * n_addr + b for a, b in held}
    middle.train()
    for _ in range(epochs):
        for xb, apt, at in loader:
            xb, apt, at = xb.to(device), apt.to(device), at.to(device)
            logits = middle(xb, apt) if needs_prev else middle(xb)
            flat = logits.reshape(-1, n_addr)
            atf, aptf = at.reshape(-1), apt.reshape(-1)
            if mask_held:
                codes = aptf * n_addr + atf
                allowed = ~torch.isin(
                    codes,
                    torch.tensor(list(held_codes), device=device, dtype=codes.dtype),
                )
            else:
                allowed = torch.ones_like(atf, dtype=torch.bool)
            if not allowed.any():
                continue
            loss = F.cross_entropy(flat[allowed], atf[allowed])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(middle.parameters(), 1.0)
            opt.step()


@torch.no_grad()
def eval_middle(
    middle: nn.Module,
    x_ev: np.ndarray,
    a_ev: np.ndarray,
    held: set,
    bigram_rest: np.ndarray,
    bigram_full: np.ndarray,
    device: torch.device,
    needs_prev: bool,
) -> dict:
    middle.eval()
    xb = torch.tensor(x_ev[:, :-1], device=device)
    ap = torch.tensor(a_ev[:, :-1], device=device)
    logits = middle(xb, ap) if needs_prev else middle(xb)
    pred = logits.argmax(-1).cpu().numpy().reshape(-1)
    gold = a_ev[:, 1:].reshape(-1)
    prev = a_ev[:, :-1].reshape(-1)
    return held_metrics(pred, gold, prev, held, bigram_rest, bigram_full)


def run_condition(
    name: str,
    factory,
    needs_prev: bool,
    x_tr, a_tr, x_ev, a_ev,
    held, bigram_rest, bigram_full, n_addr,
    epochs, seed, device,
    mask_held: bool,
    shuffle: bool,
) -> dict:
    torch.manual_seed(seed + 17)
    mid = factory().to(device)
    train_middle(
        mid, x_tr, a_tr, held, n_addr, epochs, seed, device,
        mask_held=mask_held, shuffle=shuffle, needs_prev=needs_prev,
    )
    metrics = eval_middle(
        mid, x_ev, a_ev, held, bigram_rest, bigram_full, device, needs_prev
    )
    # learned ring weights if present
    extra = {}
    if hasattr(mid, "w"):
        extra["ring_w"] = mid.w.detach().cpu().tolist()
    if hasattr(mid, "ring") and hasattr(mid.ring, "w"):
        extra["ring_w"] = mid.ring.w.detach().cpu().tolist()
    print(
        f"  {name}: held={metrics.get('middle', float('nan')):.3f} "
        f"uni={metrics.get('unigram', float('nan')):.3f} "
        f"full={metrics.get('full_bi', float('nan')):.3f} "
        f"Δuni={metrics.get('beats_uni', float('nan')):+.3f} "
        f"Δrest={metrics.get('beats_rest', float('nan')):+.3f} "
        f"rec={metrics.get('recovery_full', float('nan')):.2f}"
        + (f" w={np.round(extra['ring_w'], 2).tolist()}" if "ring_w" in extra else ""),
        flush=True,
    )
    return {"condition": name, "eval": metrics, **extra}


def main() -> None:
    ap = argparse.ArgumentParser()
    root = Path(__file__).resolve().parents[1]
    ap.add_argument("--n-ideas", type=int, default=32)
    ap.add_argument("--n-slots", type=int, default=8)
    ap.add_argument("--d", type=int, default=32)
    ap.add_argument("--n-seq", type=int, default=1200)
    ap.add_argument("--seq-len", type=int, default=24)
    ap.add_argument("--tokens-per-addr", type=int, default=3)
    ap.add_argument("--noise", type=float, default=0.05)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--trans-holdout-frac", type=float, default=0.15)
    ap.add_argument("--min-edge-count", type=int, default=3)
    ap.add_argument("--n-seeds", type=int, default=2)
    ap.add_argument(
        "--out",
        default=str(root / "public" / "data" / "experiment_controlled_emb_loop3_teach_pattern.json"),
    )
    args = ap.parse_args()
    device = torch.device("cpu")
    t0 = time.time()
    n_addr = args.n_ideas * args.n_slots

    all_runs = []
    for seed in range(args.n_seeds):
        print(f"seed {seed}", flush=True)
        rng = np.random.default_rng(seed)
        mu, sigma = make_lattice(args.n_ideas, args.n_slots, args.d, seed)
        catalog = catalog_of(mu, sigma)
        P = make_markov(n_addr, seed + 1)
        chains = sample_chains(P, args.n_seq, args.seq_len, seed + 2)
        x, _ = emit_embeddings(
            chains, mu, sigma, args.n_slots, args.noise, rng, args.tokens_per_addr
        )
        # geom sanity
        addr_hit = float((nn_addr(x.reshape(-1, args.d), catalog) == chains.reshape(-1)).mean())

        n_tr = int(0.7 * len(chains))
        tr_a, ev_a = chains[:n_tr], chains[n_tr:]
        tr_x, ev_x = x[:n_tr], x[n_tr:]
        held, held_stats = choose_freq_transition_holdout(
            tr_a, args.trans_holdout_frac, seed + 33, min_count=args.min_edge_count
        )
        prev = tr_a[:, :-1].reshape(-1)
        nxt = tr_a[:, 1:].reshape(-1)
        bigram_rest, bigram_full = build_bigrams(prev, nxt, n_addr, held)

        # how often held edges are ring-consistent (offset in {0,1,2})
        held_list = list(held)
        ring_frac = float(
            np.mean([((b - a) % n_addr) in (0, 1, 2) for a, b in held_list])
        )

        rows = []
        # shuffle control on memorize
        rows.append(
            run_condition(
                "shuffle_memorize",
                lambda: TinyMiddle(args.d, n_addr),
                False,
                tr_x, tr_a, ev_x, ev_a, held, bigram_rest, bigram_full, n_addr,
                args.epochs, seed, device, True, True,
            )
        )
        rows.append(
            run_condition(
                "memorize_gru",
                lambda: TinyMiddle(args.d, n_addr),
                False,
                tr_x, tr_a, ev_x, ev_a, held, bigram_rest, bigram_full, n_addr,
                args.epochs, seed, device, True, False,
            )
        )
        rows.append(
            run_condition(
                "ceiling_memorize",
                lambda: TinyMiddle(args.d, n_addr),
                False,
                tr_x, tr_a, ev_x, ev_a, held, bigram_rest, bigram_full, n_addr,
                args.epochs, seed, device, False, False,
            )
        )
        rows.append(
            run_condition(
                "ring_only",
                lambda: RingOnly(n_addr),
                True,
                tr_x, tr_a, ev_x, ev_a, held, bigram_rest, bigram_full, n_addr,
                args.epochs, seed, device, True, False,
            )
        )
        rows.append(
            run_condition(
                "ring_head",
                lambda: RingHead(args.d, n_addr),
                True,
                tr_x, tr_a, ev_x, ev_a, held, bigram_rest, bigram_full, n_addr,
                args.epochs, seed, device, True, False,
            )
        )
        rows.append(
            run_condition(
                "factor_trans",
                lambda: FactorTransition(args.d, n_addr),
                True,
                tr_x, tr_a, ev_x, ev_a, held, bigram_rest, bigram_full, n_addr,
                args.epochs, seed, device, True, False,
            )
        )
        rows.append(
            run_condition(
                "ring_plus_gru",
                lambda: RingPlusGRU(args.d, n_addr),
                True,
                tr_x, tr_a, ev_x, ev_a, held, bigram_rest, bigram_full, n_addr,
                args.epochs, seed, device, True, False,
            )
        )

        all_runs.append(
            {
                "seed": seed,
                "addr_roundtrip": addr_hit,
                "held_stats": held_stats,
                "held_ring_frac": ring_frac,
                "conditions": rows,
            }
        )

    def agg(cond: str, key: str) -> float:
        xs = []
        for r in all_runs:
            for c in r["conditions"]:
                if c["condition"] != cond:
                    continue
                v = c["eval"].get(key, float("nan"))
                if isinstance(v, (int, float)) and v == v:
                    xs.append(float(v))
        return float(np.mean(xs)) if xs else float("nan")

    mem = agg("memorize_gru", "middle")
    ring = agg("ring_only", "middle")
    ring_h = agg("ring_head", "middle")
    factor = agg("factor_trans", "middle")
    ring_g = agg("ring_plus_gru", "middle")
    ceil = agg("ceiling_memorize", "middle")
    shuf = agg("shuffle_memorize", "middle")
    uni = agg("memorize_gru", "unigram")
    full = agg("memorize_gru", "full_bi")

    best_name, best = max(
        [
            ("ring_only", ring),
            ("ring_head", ring_h),
            ("factor_trans", factor),
            ("ring_plus_gru", ring_g),
            ("memorize_gru", mem),
        ],
        key=lambda t: t[1] if t[1] == t[1] else -1,
    )
    best_beats_uni = agg(best_name, "beats_uni")
    best_rec = agg(best_name, "recovery_full")
    shuffle_dead = shuf <= uni + 0.02

    if not shuffle_dead:
        overall = "INVALID_SHUFFLE"
    elif best_beats_uni >= 0.05 and best_rec >= 0.4 and best >= mem + 0.05:
        overall = "PATTERN_TEACH_INVENT_PASS"
    elif best_beats_uni >= 0.02 and best >= mem + 0.03:
        overall = "PATTERN_TEACH_INVENT_PARTIAL"
    else:
        overall = "PATTERN_TEACH_INVENT_FAIL"

    verd = {
        "overall": overall,
        "best_middle": best_name,
        "best_held_acc": best,
        "best_beats_unigram": best_beats_uni,
        "best_recovery_of_full": best_rec,
        "memorize_held": mem,
        "ring_only_held": ring,
        "ring_head_held": ring_h,
        "factor_held": factor,
        "ring_plus_gru_held": ring_g,
        "ceiling_held": ceil,
        "shuffle_held": shuf,
        "unigram_held": uni,
        "full_bigram_held": full,
        "integrity_shuffle_dead": shuffle_dead,
        "mean_held_ring_frac": float(np.mean([r["held_ring_frac"] for r in all_runs])),
        "note": (
            "Invent pass requires teaching shared ring/factor structure so withheld "
            "edges that follow the pattern are recovered without direct CE on them."
        ),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(
            {
                "title": "Controlled emb loop3 teach transition pattern",
                "verdict": verd,
                "runs": all_runs,
                "config": vars(args) | {"device": str(device)},
                "elapsed": time.time() - t0,
            },
            indent=2,
            default=str,
        )
    )
    print("\n=== CONTROLLED LOOP3 TEACH PATTERN ===")
    print(json.dumps(verd, indent=2))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
