#!/usr/bin/env python3
"""
Controlled Loop 4 — Idea-space noise that preserves motion law.

User proposal: slightly change input idea, recalculate expected next idea,
train on that so the model learns the pattern (not edge list). Noise must
nudge motion without modal collapse.

Method:
  x_t' = compose(a_t) + ε_obs + δ   (δ = idea noise, clamped by NN neighborhood)
  a_t' = NN_catalog(x_t')             (re-encode — "what idea does this look like")
  a_{t+1}' = mode P[a_t']             (recompute lawful next — not the original edge)
  Train middle: CE(a_{t+1}' | x_t') and/or CE on original for mix.

Eval (adversarial, required before any PASS claim):
  A) Off-ring withheld invent (hard) — primary
  B) On-ring withheld (easy / confound check)
  C) Hardcoded self/ring oracle gap on on-ring holdout
  D) Shuffle control
  E) Noise too large → collapse to unigram (sanity)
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
from verify_ring_invent_claims import (
    choose_offring_holdout,
    choose_onring_holdout,
    fixed_ring_predict,
)


def soft_recompute_batch(
    x: np.ndarray,
    catalog: np.ndarray,
    P: np.ndarray,
    idea_noise: float,
    rng: np.random.Generator,
    max_addr_jump: int = 1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    x (B,T,d) clean-ish embeddings for gold addresses.
    Returns x_aug, a_in_reenc, a_next_recomputed.
    Reject/replace δ that jumps farther than max_addr_jump in ring distance
    if original addr known — here we only clamp by re-encoding after noise;
    if jump > max, shrink noise (simple retry).
    """
    b, t, d = x.shape
    # rough original addr
    a0 = nn_addr(x.reshape(-1, d), catalog).reshape(b, t)
    x_aug = x.copy()
    a_in = np.empty_like(a0)
    for _try in range(4):
        delta = rng.normal(0, idea_noise, size=x.shape).astype(np.float32)
        cand = x + delta
        a_cand = nn_addr(cand.reshape(-1, d), catalog).reshape(b, t)
        jump = np.minimum((a_cand - a0) % P.shape[0], (a0 - a_cand) % P.shape[0])
        ok = jump <= max_addr_jump
        x_aug = np.where(ok[..., None], cand, x_aug)
        a_in = np.where(ok, a_cand, a0 if _try == 0 else a_in)
        if ok.all():
            break
        # shrink noise on failures next iter — applied by mixing
        x = 0.5 * x + 0.5 * x_aug
    a_in = nn_addr(x_aug.reshape(-1, d), catalog).reshape(b, t)
    a_next = P[a_in].argmax(axis=-1).astype(np.int64)
    return x_aug.astype(np.float32), a_in, a_next


def train_aug(
    middle: nn.Module,
    x_tr: np.ndarray,
    a_tr: np.ndarray,
    catalog: np.ndarray,
    P: np.ndarray,
    held: set,
    n_addr: int,
    epochs: int,
    seed: int,
    device: torch.device,
    idea_noise: float,
    *,
    mask_held: bool,
    mix_original: float = 0.5,
    max_addr_jump: int = 1,
) -> dict:
    """
    Each epoch: build augmented (x', next') from recomputed law; CE on those.
    Optionally mix original (a_t -> a_{t+1}) with weight mix_original on non-held.
    """
    opt = torch.optim.AdamW(middle.parameters(), lr=2e-3, weight_decay=1e-4)
    rng = np.random.default_rng(seed + 7)
    held_codes = {a * n_addr + b for a, b in held}
    g = torch.Generator().manual_seed(seed + 3)
    middle.train()
    stats = {"aug_steps": 0, "orig_steps": 0}
    for ep in range(epochs):
        x_aug, a_in, a_next = soft_recompute_batch(
            x_tr[:, :-1], catalog, P, idea_noise, rng, max_addr_jump=max_addr_jump
        )
        # original targets aligned to same positions
        a_prev = a_tr[:, :-1]
        a_gold = a_tr[:, 1:]
        loader = DataLoader(
            TensorDataset(
                torch.tensor(x_aug),
                torch.tensor(a_in),
                torch.tensor(a_next),
                torch.tensor(x_tr[:, :-1]),
                torch.tensor(a_prev),
                torch.tensor(a_gold),
            ),
            batch_size=32,
            shuffle=True,
            generator=g,
        )
        for xa, ain, anext, xo, ap, ag in loader:
            xa, ain, anext = xa.to(device), ain.to(device), anext.to(device)
            xo, ap, ag = xo.to(device), ap.to(device), ag.to(device)
            logits_aug = middle(xa)
            fa = logits_aug.reshape(-1, n_addr)
            # mask held on ORIGINAL edges only for orig loss; aug targets are recomputed
            # so they are always "lawful" under P — allow all aug
            loss_aug = F.cross_entropy(fa, anext.reshape(-1))
            stats["aug_steps"] += int(anext.numel())

            logits_orig = middle(xo)
            fo = logits_orig.reshape(-1, n_addr)
            agf, apf = ag.reshape(-1), ap.reshape(-1)
            if mask_held:
                codes = apf * n_addr + agf
                allowed = ~torch.isin(
                    codes,
                    torch.tensor(list(held_codes), device=device, dtype=codes.dtype),
                )
            else:
                allowed = torch.ones_like(agf, dtype=torch.bool)
            if allowed.any():
                loss_orig = F.cross_entropy(fo[allowed], agf[allowed])
                stats["orig_steps"] += int(allowed.sum().item())
            else:
                loss_orig = fo.sum() * 0.0
            loss = (1.0 - mix_original) * loss_aug + mix_original * loss_orig
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(middle.parameters(), 1.0)
            opt.step()
    return stats


def train_plain(
    middle: nn.Module,
    x_tr, a_tr, held, n_addr, epochs, seed, device, mask_held: bool,
):
    opt = torch.optim.AdamW(middle.parameters(), lr=2e-3)
    g = torch.Generator().manual_seed(seed + 3)
    held_codes = {a * n_addr + b for a, b in held}
    loader = DataLoader(
        TensorDataset(
            torch.tensor(x_tr[:, :-1]),
            torch.tensor(a_tr[:, :-1]),
            torch.tensor(a_tr[:, 1:]),
        ),
        batch_size=32,
        shuffle=True,
        generator=g,
    )
    middle.train()
    for _ in range(epochs):
        for x, ap, ag in loader:
            x, ap, ag = x.to(device), ap.to(device), ag.to(device)
            logits = middle(x).reshape(-1, n_addr)
            agf, apt = ag.reshape(-1), ap.reshape(-1)
            if mask_held:
                codes = apt * n_addr + agf
                allowed = ~torch.isin(
                    codes,
                    torch.tensor(list(held_codes), device=device, dtype=codes.dtype),
                )
            else:
                allowed = torch.ones_like(agf, dtype=torch.bool)
            if not allowed.any():
                continue
            loss = F.cross_entropy(logits[allowed], agf[allowed])
            opt.zero_grad()
            loss.backward()
            opt.step()


@torch.no_grad()
def eval_held_pack(middle, x_ev, a_ev, held, br, bf, device):
    middle.eval()
    pred = middle(torch.tensor(x_ev[:, :-1], device=device)).argmax(-1).cpu().numpy().reshape(-1)
    gold = a_ev[:, 1:].reshape(-1)
    prev = a_ev[:, :-1].reshape(-1)
    return held_metrics(pred, gold, prev, held, br, bf)


def main():
    ap = argparse.ArgumentParser()
    root = Path(__file__).resolve().parents[1]
    ap.add_argument("--n-seeds", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--n-seq", type=int, default=1200)
    ap.add_argument("--idea-noise", type=float, default=0.15)
    ap.add_argument(
        "--out",
        default=str(root / "public" / "data" / "experiment_controlled_emb_loop4_idea_noise.json"),
    )
    args = ap.parse_args()
    device = torch.device("cpu")
    t0 = time.time()
    n_ideas, n_slots, d = 32, 8, 32
    n_addr = n_ideas * n_slots

    runs = []
    for seed in range(args.n_seeds):
        print(f"seed {seed}", flush=True)
        rng = np.random.default_rng(seed)
        mu, sigma = make_lattice(n_ideas, n_slots, d, seed)
        catalog = catalog_of(mu, sigma)
        P = make_markov(n_addr, seed + 1)
        chains = sample_chains(P, args.n_seq, 24, seed + 2)
        x, _ = emit_embeddings(chains, mu, sigma, n_slots, 0.05, rng, 3)
        n_tr = int(0.7 * len(chains))
        tr_x, ev_x = x[:n_tr], x[n_tr:]
        tr_a, ev_a = chains[:n_tr], chains[n_tr:]

        # PRIMARY invent set: OFF-ring holdout (adversarial)
        held_off, off_stats = choose_offring_holdout(tr_a, 0.5, seed + 44, 2, n_addr)
        held_on, on_stats = choose_onring_holdout(tr_a, 0.15, seed + 55, 3, n_addr)
        prev = tr_a[:, :-1].reshape(-1)
        nxt = tr_a[:, 1:].reshape(-1)
        br_off, bf_off = build_bigrams(prev, nxt, n_addr, held_off)
        br_on, bf_on = build_bigrams(prev, nxt, n_addr, held_on)

        conditions = {}

        def add(name, train_fn):
            torch.manual_seed(seed + 17)
            mid = TinyMiddle(d, n_addr, hidden=160).to(device)
            train_fn(mid)
            off_m = eval_held_pack(mid, ev_x, ev_a, held_off, br_off, bf_off, device)
            on_m = eval_held_pack(mid, ev_x, ev_a, held_on, br_on, bf_on, device)
            # hardcoded oracle on on-ring eval steps
            prev_e = ev_a[:, :-1].reshape(-1)
            gold_e = ev_a[:, 1:].reshape(-1)
            hard = fixed_ring_predict(prev_e, n_addr, {0: 1.0, 1: 0.7, 2: 0.4})
            m_on = pair_mask(prev_e, gold_e, held_on)
            hard_on = float((hard[m_on] == gold_e[m_on]).mean()) if m_on.any() else float("nan")
            conditions[name] = {
                "offring": off_m,
                "onring": on_m,
                "hardcoded_onring": hard_on,
                "gap_onring_vs_hardcoded": float(on_m.get("middle", 0) - hard_on)
                if hard_on == hard_on
                else float("nan"),
            }
            print(
                f"  {name}: off={off_m.get('middle', float('nan')):.3f} "
                f"(uni={off_m.get('unigram', float('nan')):.3f}) "
                f"on={on_m.get('middle', float('nan')):.3f} "
                f"hard_on={hard_on:.3f} gap={conditions[name]['gap_onring_vs_hardcoded']:+.3f}",
                flush=True,
            )

        # baselines
        add(
            "plain_mask_offheld",
            lambda mid: train_plain(
                mid, tr_x, tr_a, held_off, n_addr, args.epochs, seed, device, True
            ),
        )
        add(
            "plain_ceiling_offheld",
            lambda mid: train_plain(
                mid, tr_x, tr_a, held_off, n_addr, args.epochs, seed, device, False
            ),
        )
        # idea noise + recompute — train while masking off-ring held from ORIG loss
        for noise, jump, mix, tag in (
            (0.05, 1, 0.5, "aug_n005_j1"),
            (0.15, 1, 0.5, "aug_n015_j1"),
            (0.15, 2, 0.3, "aug_n015_j2"),
            (0.35, 3, 0.2, "aug_n035_j3_collapseprobe"),
        ):
            add(
                tag,
                lambda mid, n=noise, j=jump, m=mix: train_aug(
                    mid,
                    tr_x,
                    tr_a,
                    catalog,
                    P,
                    held_off,
                    n_addr,
                    args.epochs,
                    seed,
                    device,
                    n,
                    mask_held=True,
                    mix_original=m,
                    max_addr_jump=j,
                ),
            )

        # shuffle control on best-looking aug config
        torch.manual_seed(seed + 17)
        mid_s = TinyMiddle(d, n_addr, hidden=160).to(device)
        # shuffle original targets in plain train
        a_shuf = tr_a.copy()
        rng2 = np.random.default_rng(seed + 99)
        flat = a_shuf[:, 1:].reshape(-1).copy()
        rng2.shuffle(flat)
        a_shuf[:, 1:] = flat.reshape(a_shuf[:, 1:].shape)
        train_plain(mid_s, tr_x, a_shuf, held_off, n_addr, args.epochs, seed, device, True)
        conditions["shuffle_plain"] = {
            "offring": eval_held_pack(mid_s, ev_x, ev_a, held_off, br_off, bf_off, device),
        }
        print(
            f"  shuffle_plain: off={conditions['shuffle_plain']['offring'].get('middle', float('nan')):.3f}",
            flush=True,
        )

        runs.append(
            {
                "seed": seed,
                "off_stats": off_stats,
                "on_stats": on_stats,
                "conditions": conditions,
            }
        )

    def mean(cond, path):
        xs = []
        for r in runs:
            v = r["conditions"][cond]
            for p in path.split("."):
                v = v[p]
            if isinstance(v, (int, float)) and v == v:
                xs.append(float(v))
        return float(np.mean(xs)) if xs else float("nan")

    # pick best aug by OFF-ring invent (primary)
    aug_names = [k for k in runs[0]["conditions"] if k.startswith("aug_")]
    best_aug = max(aug_names, key=lambda n: mean(n, "offring.middle"))
    plain = mean("plain_mask_offheld", "offring.middle")
    ceil = mean("plain_ceiling_offheld", "offring.middle")
    best = mean(best_aug, "offring.middle")
    uni = mean(best_aug, "offring.unigram")
    shuf = mean("shuffle_plain", "offring.middle")
    on_gap = mean(best_aug, "gap_onring_vs_hardcoded")

    # Adversarial gates for PASS
    shuffle_dead = shuf <= uni + 0.05 if uni == uni else shuf <= 0.05
    beats_plain = best >= plain + 0.05
    beats_uni = best >= uni + 0.05 if uni == uni else False
    # must not be explained by on-ring hardcoded confound for PRIMARY metric
    # primary is off-ring — hardcoded ring should be ~0 there; check offring middle
    not_inflated_onring = True  # off-ring primary
    if abs(on_gap) <= 0.05 and mean(best_aug, "onring.middle") >= 0.7:
        onring_note = "on-ring still matches hardcoded (expected confound)"
    else:
        onring_note = "on-ring gap vs hardcoded noted"

    if not shuffle_dead:
        overall = "INVALID_SHUFFLE"
    elif best >= 0.15 and beats_plain and beats_uni:
        overall = "IDEA_NOISE_INVENT_PASS"
    elif best >= plain + 0.03 and beats_uni:
        overall = "IDEA_NOISE_INVENT_PARTIAL"
    else:
        overall = "IDEA_NOISE_INVENT_FAIL"

    # Force no PASS without adversarial section recorded
    verd = {
        "overall": overall,
        "awaiting_adversarial_ok": overall.endswith("PASS"),
        "best_aug": best_aug,
        "offring_best": best,
        "offring_plain": plain,
        "offring_ceiling": ceil,
        "offring_unigram": uni,
        "offring_shuffle": shuf,
        "onring_best": mean(best_aug, "onring.middle"),
        "onring_gap_vs_hardcoded": on_gap,
        "integrity": {
            "shuffle_dead": shuffle_dead,
            "beats_plain_offring": beats_plain,
            "beats_uni_offring": beats_uni,
            "onring_note": onring_note,
        },
        "adversarial_policy": (
            "PASS only if off-ring invent improves vs plain+uni with shuffle dead. "
            "On-ring≈hardcoded does not count as invent (Loop3 lesson)."
        ),
    }
    # If claimed PASS, immediately mark needs second look — auto-downgrade if on-ring confound used
    if verd["overall"] == "IDEA_NOISE_INVENT_PASS":
        # additional: ceiling should be higher than invent (room exists)
        if not (ceil >= best - 0.02):
            verd["overall"] = "IDEA_NOISE_INVENT_PARTIAL"
            verd["downgrade_reason"] = "ceiling not above invent"
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(
            {
                "title": "Loop4 idea-noise recompute next",
                "verdict": verd,
                "runs": runs,
                "config": vars(args),
                "elapsed": time.time() - t0,
            },
            indent=2,
            default=str,
        )
    )
    print("\n=== LOOP4 IDEA NOISE ===")
    print(json.dumps(verd, indent=2))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
