#!/usr/bin/env python3
"""
Adversarial reverify of Loop3 ring_only invent (~0.90).

Suspicion: held edges are ~97% ring-offsets by construction of make_markov,
so a shared ring head "invents" only because the holdout set is in-pattern.

Falsifiable checks:
  C1: Hardcoded oracle (always prefer +0,+1,+2 by fixed weights) on held ≈ ring_only
  C2: Untrained ring (w=0) / random w held acc
  C3: Hold out ONLY off-ring edges → ring_only must COLLAPSE
  C4: Hold out ONLY on-ring edges → ring_only stays high (cheap invent)
  C5: Chance among ring candidates (uniform on {a,a+1,a+2}) baseline
  C6: Train ring_only on non-held; compare held on-ring vs off-ring split of same eval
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

from experiment_controlled_emb_dynamics import make_lattice, make_markov, sample_chains
from experiment_controlled_emb_loop2 import build_bigrams, emit_embeddings, held_metrics
from experiment_controlled_emb_loop3_teach_pattern import RingOnly, train_middle, eval_middle
from experiment_nplus1_loop5_invent_reform import pair_mask
from experiment_nplus1_loop6_transition_scale import choose_freq_transition_holdout


def edge_offset(a: int, b: int, n_addr: int) -> int:
    return int((b - a) % n_addr)


def split_held_by_ring(held: set[tuple[int, int]], n_addr: int, ring=(0, 1, 2)):
    on = {e for e in held if edge_offset(*e, n_addr) in ring}
    off = held - on
    return on, off


def choose_offring_holdout(addr_windows, frac, seed, min_count, n_addr, ring=(0, 1, 2)):
    """Hold out medium-freq edges that are NOT ring offsets (hard invent for ring)."""
    prev = addr_windows[:, :-1].reshape(-1)
    nxt = addr_windows[:, 1:].reshape(-1)
    from collections import Counter

    counts = Counter(zip(prev.tolist(), nxt.tolist()))
    pool = [
        (p, c)
        for p, c in counts.items()
        if c >= min_count and edge_offset(p[0], p[1], n_addr) not in ring
    ]
    if len(pool) < 5:
        # fallback: any off-ring regardless of count
        pool = [
            (p, c)
            for p, c in counts.items()
            if edge_offset(p[0], p[1], n_addr) not in ring
        ]
    rng = np.random.default_rng(seed)
    rng.shuffle(pool)
    k = max(1, int(len(pool) * frac)) if pool else 0
    held = {pool[i][0] for i in range(min(k, len(pool)))}
    return held, {"n_pool_offring": float(len(pool)), "n_held": float(len(held))}


def choose_onring_holdout(addr_windows, frac, seed, min_count, n_addr, ring=(0, 1, 2)):
    prev = addr_windows[:, :-1].reshape(-1)
    nxt = addr_windows[:, 1:].reshape(-1)
    from collections import Counter

    counts = Counter(zip(prev.tolist(), nxt.tolist()))
    pool = [
        (p, c)
        for p, c in counts.items()
        if c >= min_count and edge_offset(p[0], p[1], n_addr) in ring
    ]
    rng = np.random.default_rng(seed)
    rng.shuffle(pool)
    k = max(1, int(len(pool) * frac))
    held = {pool[i][0] for i in range(min(k, len(pool)))}
    return held, {"n_pool_onring": float(len(pool)), "n_held": float(len(held))}


@torch.no_grad()
def fixed_ring_predict(prev: np.ndarray, n_addr: int, weights: dict[int, float]) -> np.ndarray:
    """Argmax over ring offsets with fixed weights; no training."""
    # score each candidate offset
    best = np.zeros(len(prev), dtype=np.int64)
    best_s = np.full(len(prev), -1e9)
    for k, w in weights.items():
        cand = (prev + k) % n_addr
        # constant score w for that cand — pick max w; ties → smaller k order
        mask = w >= best_s
        best[mask] = cand[mask]
        best_s[mask] = w
    return best


def acc_on(pred, gold, prev, held):
    m = pair_mask(prev, gold, held)
    if not m.any():
        return float("nan"), 0
    return float((pred[m] == gold[m]).mean()), int(m.sum())


def main():
    ap = argparse.ArgumentParser()
    root = Path(__file__).resolve().parents[1]
    ap.add_argument("--n-seeds", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--n-seq", type=int, default=1200)
    ap.add_argument(
        "--out",
        default=str(root / "public" / "data" / "verify_ring_invent_claims.json"),
    )
    args = ap.parse_args()
    device = torch.device("cpu")
    t0 = time.time()
    n_ideas, n_slots, d = 32, 8, 32
    n_addr = n_ideas * n_slots
    results = []

    for seed in range(args.n_seeds):
        rng = np.random.default_rng(seed)
        mu, sigma = make_lattice(n_ideas, n_slots, d, seed)
        P = make_markov(n_addr, seed + 1)
        chains = sample_chains(P, args.n_seq, 24, seed + 2)
        x, _ = emit_embeddings(chains, mu, sigma, n_slots, 0.05, rng, 3)
        n_tr = int(0.7 * len(chains))
        tr_a, ev_a = chains[:n_tr], chains[n_tr:]
        tr_x, ev_x = x[:n_tr], x[n_tr:]

        # --- standard Loop3-style holdout ---
        held, _ = choose_freq_transition_holdout(tr_a, 0.15, seed + 33, min_count=3)
        on, off = split_held_by_ring(held, n_addr)
        prev_tr = tr_a[:, :-1].reshape(-1)
        nxt_tr = tr_a[:, 1:].reshape(-1)
        bigram_rest, bigram_full = build_bigrams(prev_tr, nxt_tr, n_addr, held)

        # train ring_only maskheld
        torch.manual_seed(seed)
        mid = RingOnly(n_addr).to(device)
        train_middle(
            mid, tr_x, tr_a, held, n_addr, args.epochs, seed, device,
            mask_held=True, shuffle=False, needs_prev=True,
        )
        mid.eval()
        with torch.no_grad():
            logits = mid(
                torch.tensor(ev_x[:, :-1], device=device),
                torch.tensor(ev_a[:, :-1], device=device),
            )
            pred = logits.argmax(-1).cpu().numpy().reshape(-1)
        gold = ev_a[:, 1:].reshape(-1)
        prev = ev_a[:, :-1].reshape(-1)
        held_acc, n_held = acc_on(pred, gold, prev, held)
        on_acc, n_on = acc_on(pred, gold, prev, on)
        off_acc, n_off = acc_on(pred, gold, prev, off)

        # C1 hardcoded oracle matching make_markov boosts
        hard = fixed_ring_predict(prev, n_addr, {0: 1.0, 1: 0.7, 2: 0.4})
        hard_acc, _ = acc_on(hard, gold, prev, held)

        # C5 uniform among {0,1,2} — pick mode of gold offsets on TRAIN non-held ring
        uni_ring = fixed_ring_predict(prev, n_addr, {0: 1.0, 1: 1.0, 2: 1.0})  # tie → 0
        # better: always +0 (self) only
        self_only = fixed_ring_predict(prev, n_addr, {0: 1.0})
        plus1 = fixed_ring_predict(prev, n_addr, {1: 1.0})

        # C2 untrained
        mid0 = RingOnly(n_addr).to(device)
        with torch.no_grad():
            pred0 = mid0(
                torch.tensor(ev_x[:, :-1], device=device),
                torch.tensor(ev_a[:, :-1], device=device),
            ).argmax(-1).cpu().numpy().reshape(-1)
        untrained_acc, _ = acc_on(pred0, gold, prev, held)

        # C3 off-ring holdout world
        held_off, off_stats = choose_offring_holdout(
            tr_a, 0.5, seed + 44, 2, n_addr
        )
        br2, bf2 = build_bigrams(prev_tr, nxt_tr, n_addr, held_off)
        torch.manual_seed(seed)
        mid_off = RingOnly(n_addr).to(device)
        train_middle(
            mid_off, tr_x, tr_a, held_off, n_addr, args.epochs, seed, device,
            mask_held=True, shuffle=False, needs_prev=True,
        )
        m_off = eval_middle(
            mid_off, ev_x, ev_a, held_off, br2, bf2, device, True
        )

        # C4 on-ring-only holdout
        held_on, on_stats = choose_onring_holdout(tr_a, 0.15, seed + 55, 3, n_addr)
        br3, bf3 = build_bigrams(prev_tr, nxt_tr, n_addr, held_on)
        torch.manual_seed(seed)
        mid_on = RingOnly(n_addr).to(device)
        train_middle(
            mid_on, tr_x, tr_a, held_on, n_addr, args.epochs, seed, device,
            mask_held=True, shuffle=False, needs_prev=True,
        )
        m_on = eval_middle(
            mid_on, ev_x, ev_a, held_on, br3, bf3, device, True
        )

        row = {
            "seed": seed,
            "standard_held_ring_frac": float(len(on) / max(1, len(held))),
            "ring_only_held": held_acc,
            "ring_only_held_onring": on_acc,
            "ring_only_held_offring": off_acc,
            "n_held_eval": n_held,
            "n_on": n_on,
            "n_off": n_off,
            "hardcoded_ring_oracle_held": hard_acc,
            "self_only_held": acc_on(self_only, gold, prev, held)[0],
            "plus1_only_held": acc_on(plus1, gold, prev, held)[0],
            "untrained_ring_held": untrained_acc,
            "learned_w": mid.w.detach().cpu().tolist(),
            "offring_holdout_eval": m_off,
            "onring_holdout_eval": m_on,
            "offring_holdout_stats": off_stats,
            "onring_holdout_stats": on_stats,
            "gap_vs_hardcoded": float(held_acc - hard_acc),
        }
        print(json.dumps(row, indent=2, default=str), flush=True)
        results.append(row)

    def mean(key):
        xs = []
        for r in results:
            v = r
            for p in key.split("."):
                v = v[p] if isinstance(v, dict) else float("nan")
            if isinstance(v, (int, float)) and v == v:
                xs.append(float(v))
        return float(np.mean(xs)) if xs else float("nan")

    # Verdicts
    c1 = mean("gap_vs_hardcoded")
    # If learned ≈ hardcoded, the 0.90 is the world prior, not clever invent
    claims = [
        {
            "id": "C1",
            "claim": "Learned ring_only invent >> hardcoded ring oracle",
            "value": {"learned": mean("ring_only_held"), "hardcoded": mean("hardcoded_ring_oracle_held"), "gap": c1},
            "verdict": (
                "NOT VERIFIED — inflated"
                if abs(c1) <= 0.05
                else "VERIFIED"
                if c1 >= 0.05
                else "NOT VERIFIED"
            ),
        },
        {
            "id": "C3",
            "claim": "ring_only invent stays high when holdout is OFF-ring",
            "value": mean("offring_holdout_eval.middle"),
            "verdict": (
                "NOT VERIFIED — ring invent fails off-pattern (expected)"
                if mean("offring_holdout_eval.middle") < 0.1
                else "SURPRISE_HIGH"
                if mean("offring_holdout_eval.middle") >= 0.3
                else "WEAK"
            ),
        },
        {
            "id": "C4",
            "claim": "On-ring-only holdout is easy for ring_only",
            "value": mean("onring_holdout_eval.middle"),
            "verdict": "VERIFIED" if mean("onring_holdout_eval.middle") >= 0.7 else "NOT VERIFIED",
        },
        {
            "id": "C0",
            "claim": "Standard holdout is mostly on-ring (confound)",
            "value": mean("standard_held_ring_frac"),
            "verdict": (
                "CONFOUND CONFIRMED"
                if mean("standard_held_ring_frac") >= 0.9
                else "mild"
            ),
        },
    ]
    overall = (
        "LOOP3_INVENT_INFLATED"
        if mean("standard_held_ring_frac") >= 0.9 and abs(c1) <= 0.05
        else "LOOP3_INVENT_REAL"
        if mean("offring_holdout_eval.middle") >= 0.3
        else "LOOP3_INVENT_PATTERN_ONLY"
    )
    out = {
        "title": "Verify ring invent claims",
        "overall": overall,
        "claims": claims,
        "means": {
            "ring_only_held": mean("ring_only_held"),
            "hardcoded": mean("hardcoded_ring_oracle_held"),
            "offring_held": mean("offring_holdout_eval.middle"),
            "onring_held": mean("onring_holdout_eval.middle"),
            "held_ring_frac": mean("standard_held_ring_frac"),
            "untrained": mean("untrained_ring_held"),
            "self_only": mean("self_only_held"),
            "plus1_only": mean("plus1_only_held"),
        },
        "runs": results,
        "elapsed": time.time() - t0,
    }
    Path(args.out).write_text(json.dumps(out, indent=2, default=str))
    print("\n=== VERIFY RING INVENT ===")
    print(json.dumps({"overall": overall, "claims": claims, "means": out["means"]}, indent=2))
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
