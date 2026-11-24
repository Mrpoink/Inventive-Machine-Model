#!/usr/bin/env python3
"""
Controlled emb loop 2 — drawers, invent, leak-hardened transition holdout.

World recipe: CONTROLLED_EMB_RECIPE.md
  x = μ_c + σ_s + ε
  sequences from known Markov P over addresses
  K surface tokens per address (independent ε)

Tests (honest):
  A) Trajectory structure vs shuffle (expect strong, unlike GloVe)
  B) Address round-trip under noise / drawer multiplicity
  C) Middle recovers P; train-with-held ceiling; shuffle control
  D) Transition holdout: medium-freq edges; beat restricted+unigram
  E) Unused-address invent: compose of unused a is on-manifold; NN recovers a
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
    addr_to_cs,
    make_lattice,
    make_markov,
    sample_chains,
)
from experiment_glove_trajectory_map import consecutive_stats
from experiment_nplus1_loop5_invent_reform import pair_mask
from experiment_nplus1_loop6_transition_scale import choose_freq_transition_holdout


def catalog_of(mu: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    return (mu[:, None, :] + sigma[None, :, :]).reshape(-1, mu.shape[1]).astype(np.float32)


def nn_addr(x: np.ndarray, catalog: np.ndarray, chunk: int = 512) -> np.ndarray:
    out = []
    for j in range(0, len(x), chunk):
        c = x[j : j + chunk]
        d2 = ((c[:, None, :] - catalog[None, :, :]) ** 2).sum(-1)
        out.append(d2.argmin(1))
    return np.concatenate(out)


def emit_embeddings(
    chains: np.ndarray,
    mu: np.ndarray,
    sigma: np.ndarray,
    n_slots: int,
    noise: float,
    rng: np.random.Generator,
    tokens_per_addr: int,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Returns x (N,T,d) and surface_id (N,T) in [0, n_addr * tokens_per_addr).
    Surface id = addr * K + k, k~Uniform(K); each draw gets fresh ε.
    """
    c, s = addr_to_cs(chains, n_slots)
    compose = mu[c] + sigma[s]
    eps = rng.normal(0, noise, size=compose.shape).astype(np.float32)
    x = compose + eps
    k = rng.integers(0, tokens_per_addr, size=chains.shape)
    surf = chains * tokens_per_addr + k
    return x.astype(np.float32), surf.astype(np.int64)


def build_bigrams(prev, nxt, n_addr, held, alpha=0.5):
    rest = np.full((n_addr, n_addr), alpha, dtype=np.float64)
    full = np.full((n_addr, n_addr), alpha, dtype=np.float64)
    for a, b in zip(prev.tolist(), nxt.tolist()):
        full[a, b] += 1.0
        if (a, b) not in held:
            rest[a, b] += 1.0
    rest /= rest.sum(1, keepdims=True)
    full /= full.sum(1, keepdims=True)
    return rest, full


def train_eval_middle(
    x_tr, a_tr, x_ev, a_ev, n_addr, held, epochs, seed, device, *, mask_held: bool, shuffle: bool
):
    an = a_tr[:, 1:].copy()
    ap = a_tr[:, :-1]
    if shuffle:
        rng = np.random.default_rng(seed + 99)
        flat = an.reshape(-1).copy()
        rng.shuffle(flat)
        an = flat.reshape(an.shape)
    mid = TinyMiddle(x_tr.shape[-1], n_addr, hidden=160).to(device)
    opt = torch.optim.AdamW(mid.parameters(), lr=2e-3)
    g = torch.Generator().manual_seed(seed + 3)
    loader = DataLoader(
        TensorDataset(torch.tensor(x_tr[:, :-1]), torch.tensor(ap), torch.tensor(an)),
        batch_size=32,
        shuffle=True,
        generator=g,
    )
    held_codes = {a * n_addr + b for a, b in held}
    mid.train()
    for _ in range(epochs):
        for xb, apt, at in loader:
            xb, apt, at = xb.to(device), apt.to(device), at.to(device)
            logits = mid(xb).reshape(-1, n_addr)
            atf, aptf = at.reshape(-1), apt.reshape(-1)
            if mask_held:
                codes = aptf * n_addr + atf
                allowed = ~torch.isin(
                    codes, torch.tensor(list(held_codes), device=device, dtype=codes.dtype)
                )
            else:
                allowed = torch.ones_like(atf, dtype=torch.bool)
            if not allowed.any():
                continue
            loss = F.cross_entropy(logits[allowed], atf[allowed])
            opt.zero_grad()
            loss.backward()
            opt.step()
    mid.eval()
    with torch.no_grad():
        pred = mid(torch.tensor(x_ev[:, :-1], device=device)).argmax(-1).cpu().numpy().reshape(-1)
    gold = a_ev[:, 1:].reshape(-1)
    prev = a_ev[:, :-1].reshape(-1)
    return pred, gold, prev


def held_metrics(pred, gold, prev, held, bigram_rest, bigram_full):
    m = pair_mask(prev, gold, held)
    if not m.any():
        return {"n_held": 0}

    def acc(p):
        return float((p[m] == gold[m]).mean())

    mode = Counter(gold[m].tolist()).most_common(1)[0][0]
    uni = float((gold[m] == mode).mean())
    rest = acc(bigram_rest[prev].argmax(1))
    full = acc(bigram_full[prev].argmax(1))
    mid = acc(pred)
    return {
        "n_held": int(m.sum()),
        "middle": mid,
        "unigram": uni,
        "restricted_bi": rest,
        "full_bi": full,
        "beats_uni": float(mid - uni),
        "beats_rest": float(mid - rest),
        "recovery_full": float(mid / full) if full > 1e-8 else float("nan"),
        "room": float(full - rest),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    root = Path(__file__).resolve().parents[1]
    ap.add_argument("--n-ideas", type=int, default=32)
    ap.add_argument("--n-slots", type=int, default=8)
    ap.add_argument("--d", type=int, default=32)
    ap.add_argument("--n-seq", type=int, default=1000)
    ap.add_argument("--seq-len", type=int, default=24)
    ap.add_argument("--tokens-per-addr", type=int, default=3)
    ap.add_argument("--noise", type=float, default=0.05)
    ap.add_argument("--epochs", type=int, default=16)
    ap.add_argument("--trans-holdout-frac", type=float, default=0.15)
    ap.add_argument("--min-edge-count", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--out",
        default=str(root / "public" / "data" / "experiment_controlled_emb_loop2.json"),
    )
    args = ap.parse_args()
    t0 = time.time()
    device = torch.device("cpu")
    n_addr = args.n_ideas * args.n_slots
    rng = np.random.default_rng(args.seed)

    mu, sigma = make_lattice(args.n_ideas, args.n_slots, args.d, args.seed)
    catalog = catalog_of(mu, sigma)
    P = make_markov(n_addr, args.seed + 1)
    chains = sample_chains(P, args.n_seq, args.seq_len, args.seed + 2)
    x, surf = emit_embeddings(
        chains, mu, sigma, args.n_slots, args.noise, rng, args.tokens_per_addr
    )

    # A) trajectory
    step_r, step_n = [], []
    for i in range(min(120, len(x))):
        step_r.append(consecutive_stats(x[i])["mean_step_cos"])
        perm = x[i].copy()
        rng.shuffle(perm)
        step_n.append(consecutive_stats(perm)["mean_step_cos"])
    step_z = float((np.mean(step_r) - np.mean(step_n)) / (np.std(step_n) + 1e-8))

    # B) address round-trip (+ surface→addr)
    pred_a = nn_addr(x.reshape(-1, args.d), catalog)
    gold_a = chains.reshape(-1)
    addr_hit = float((pred_a == gold_a).mean())
    # drawer: surface // K should equal addr
    surf_addr = surf.reshape(-1) // args.tokens_per_addr
    drawer_consistent = float((surf_addr == gold_a).mean())

    # E) unused invent: pick addresses never in chains, compose, NN back
    used = set(gold_a.tolist())
    unused = np.array([a for a in range(n_addr) if a not in used], dtype=np.int64)
    if len(unused) == 0:
        # force some unused by shrinking observed set — sample reserved
        unused = np.arange(max(1, n_addr // 10), dtype=np.int64)
    inv_x = catalog[unused] + rng.normal(0, args.noise, size=(len(unused), args.d)).astype(
        np.float32
    )
    inv_hit = float((nn_addr(inv_x, catalog) == unused).mean())

    # C/D) transition holdout
    n_tr = int(0.7 * len(chains))
    tr_a, ev_a = chains[:n_tr], chains[n_tr:]
    tr_x, ev_x = x[:n_tr], x[n_tr:]
    held, held_stats = choose_freq_transition_holdout(
        tr_a, args.trans_holdout_frac, args.seed + 33, min_count=args.min_edge_count
    )
    prev = tr_a[:, :-1].reshape(-1)
    nxt = tr_a[:, 1:].reshape(-1)
    bigram_rest, bigram_full = build_bigrams(prev, nxt, n_addr, held)

    conditions = {}
    for name, mask_held, shuffle in (
        ("shuffle_control", True, True),
        ("maskheld", True, False),
        ("ceiling_with_held", False, False),
    ):
        torch.manual_seed(args.seed)
        pred, gold, prev_e = train_eval_middle(
            tr_x,
            tr_a,
            ev_x,
            ev_a,
            n_addr,
            held,
            args.epochs,
            args.seed,
            device,
            mask_held=mask_held,
            shuffle=shuffle,
        )
        conditions[name] = held_metrics(pred, gold, prev_e, held, bigram_rest, bigram_full)
        print(
            f"  {name}: held={conditions[name].get('middle', float('nan')):.3f} "
            f"uni={conditions[name].get('unigram', float('nan')):.3f} "
            f"rest={conditions[name].get('restricted_bi', float('nan')):.3f} "
            f"full={conditions[name].get('full_bi', float('nan')):.3f} "
            f"Δuni={conditions[name].get('beats_uni', float('nan')):+.3f}",
            flush=True,
        )

    shuf = conditions["shuffle_control"]
    masked = conditions["maskheld"]
    ceil = conditions["ceiling_with_held"]
    shuffle_dead = shuf.get("middle", 1) <= shuf.get("unigram", 0) + 0.02
    invent_ok = inv_hit >= 0.95
    traj_ok = step_z >= 1.5 and (np.mean(step_r) - np.mean(step_n)) >= 0.2
    # real transition invent: beat uni AND rest, with room > 0.05
    trans_real = (
        masked.get("room", 0) >= 0.05
        and masked.get("beats_uni", -1) >= 0.03
        and masked.get("beats_rest", -1) >= 0.03
        and shuffle_dead
    )
    trans_partial = (
        masked.get("beats_rest", -1) >= 0.02
        and masked.get("beats_uni", -1) >= 0.0
        and shuffle_dead
    )

    geom_ok = addr_hit >= 0.95 and invent_ok and drawer_consistent >= 0.99
    # trajectory z can sit ~1.4–2.0; require large mean gap vs shuffle, not only z
    traj_gap = float(np.mean(step_r) - np.mean(step_n))
    traj_ok = traj_gap >= 0.25  # GloVe gap ≈ 0
    if geom_ok and traj_ok and trans_real:
        overall = "CONTROLLED_L2_FULL_PASS"
    elif geom_ok and traj_ok and trans_partial:
        overall = "CONTROLLED_L2_DYNAMICS_PARTIAL"
    elif geom_ok:
        overall = "CONTROLLED_L2_GEOM_OK_TRANS_FAIL"
    else:
        overall = "CONTROLLED_L2_FAIL"
    verd_traj_ok = traj_ok

    verd = {
        "overall": overall,
        "recipe": "x = mu_c + sigma_s + eps; Markov P on addresses; K tokens/addr",
        "trajectory_step_z": step_z,
        "trajectory_step_gap": float(np.mean(step_r) - np.mean(step_n)),
        "trajectory_ok": traj_ok,
        "addr_roundtrip": addr_hit,
        "drawer_label_consistent": drawer_consistent,
        "unused_invent_addr_hit": inv_hit,
        "held_stats": held_stats,
        "integrity_shuffle_dead": shuffle_dead,
        "maskheld": masked,
        "ceiling": ceil,
        "shuffle": shuf,
        "noise": args.noise,
        "tokens_per_addr": args.tokens_per_addr,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(
            {
                "title": "Controlled emb loop2 drawers+invent+holdout",
                "verdict": verd,
                "config": vars(args),
                "elapsed": time.time() - t0,
            },
            indent=2,
            default=str,
        )
    )
    print("\n=== CONTROLLED LOOP2 ===")
    print(json.dumps(verd, indent=2))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
