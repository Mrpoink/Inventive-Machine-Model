#!/usr/bin/env python3
"""
Loop 6 — Forced mode-flip augmentation (autonomous).

Train only mode-0 states. On a fraction p of the batch, FORCE z into mode-1
(set zmean strongly positive), recompute y'=f(x'), train. Eval on held mode-1.

Adversarial gates (PASS requires all):
  - plain ≈ always_f0 on mode-1
  - forced-flip beats plain and always_f0 by >= 0.05
  - context-only noise does NOT unlock
  - shuffle dead
  - ceiling high
  - n_mode1 >= 500
  - mode_match on mode-1 >= 0.5 for winner
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from experiment_controlled_emb_loop5_twomode import (
    Middle,
    apply_f,
    eval_pack,
    make_world,
    sample_states,
)


def force_mode(x: np.ndarray, k: int, target_mode: int, strength: float = 1.2) -> np.ndarray:
    out = x.copy()
    sign = 1.0 if target_mode == 1 else -1.0
    out[..., -k:] = sign * strength
    return out.astype(np.float32)


def train_forced(
    middle,
    x: np.ndarray,
    w0, w1, k,
    epochs: int,
    seed: int,
    device,
    *,
    flip_p: float,
    noise_c: float,
    shuffle_y: bool,
    max_noise_frac: float = 0.4,
) -> dict:
    rng = np.random.default_rng(seed + 11)
    y0 = apply_f(x, w0, w1, k)
    opt = torch.optim.AdamW(middle.parameters(), lr=2e-3)
    g = torch.Generator().manual_seed(seed + 3)
    middle.train()
    n_flip = 0
    n_tot = 0
    for _ in range(epochs):
        xa = x.copy()
        # forced flips
        flip = rng.random(len(x)) < flip_p
        n_flip += int(flip.sum())
        n_tot += len(x)
        if flip.any():
            xa[flip] = force_mode(xa[flip], k, target_mode=1)
        if noise_c > 0:
            delta = np.zeros_like(xa)
            delta[..., :-k] = rng.normal(0, noise_c, size=xa[..., :-k].shape)
            step = np.linalg.norm(y0 - x, axis=-1, keepdims=True) + 1e-8
            dn = np.linalg.norm(delta, axis=-1, keepdims=True) + 1e-8
            delta *= np.minimum(1.0, (max_noise_frac * step) / dn)
            xa = xa + delta.astype(np.float32)
        ya = apply_f(xa, w0, w1, k)
        if shuffle_y:
            ya = ya.copy()
            rng.shuffle(ya)
        loader = DataLoader(
            TensorDataset(torch.tensor(xa), torch.tensor(ya)),
            batch_size=64,
            shuffle=True,
            generator=g,
        )
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            pred = middle(xb)
            pc = F.normalize(pred[:, :-k], dim=-1)
            gc = F.normalize(yb[:, :-k], dim=-1)
            loss = (1 - (pc * gc).sum(-1)).mean() + 0.2 * F.mse_loss(pred[:, -k:], yb[:, -k:])
            opt.zero_grad()
            loss.backward()
            opt.step()
    return {"flip_frac_realized": n_flip / max(1, n_tot)}


def main():
    ap = argparse.ArgumentParser()
    root = Path(__file__).resolve().parents[1]
    ap.add_argument("--n-seeds", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--n", type=int, default=16000)
    ap.add_argument("--d", type=int, default=32)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument(
        "--out",
        default=str(root / "public" / "data" / "experiment_controlled_emb_loop6_forced_flip.json"),
    )
    args = ap.parse_args()
    device = torch.device("cpu")
    t0 = time.time()
    runs = []

    for seed in range(args.n_seeds):
        print(f"seed {seed}", flush=True)
        w0, w1 = make_world(args.d, args.k, seed)
        x_all = sample_states(args.n, args.d, args.k, seed + 2)
        y_all = apply_f(x_all, w0, w1, args.k)
        zmean = x_all[:, -args.k:].mean(-1)
        thr = 0.4
        mode0 = zmean < -thr
        mode1 = zmean > thr
        x_tr = x_all[mode0]
        conditions = {}

        def run(name, flip_p, noise_c, shuffle, train_x=None):
            tx = x_tr if train_x is None else train_x
            torch.manual_seed(seed + 17)
            mid = Middle(args.d).to(device)
            st = train_forced(
                mid, tx, w0, w1, args.k, args.epochs, seed, device,
                flip_p=flip_p, noise_c=noise_c, shuffle_y=shuffle,
            )
            mid.eval()
            with torch.no_grad():
                pred = mid(torch.tensor(x_all, device=device)).cpu().numpy()
            m1 = eval_pack(pred, x_all, y_all, w0, w1, args.k, mode1)["held"]
            m0 = eval_pack(pred, x_all, y_all, w0, w1, args.k, mode0)["held"]
            conditions[name] = {"mode1": m1, "mode0": m0, "train_stats": st}
            print(
                f"  {name}: m1={m1['cos_c']:.3f} mode={m1['mode_match']:.3f} "
                f"a0={m1['always0']:.3f} a1={m1['always1']:.3f} "
                f"m0={m0['cos_c']:.3f} flip={st['flip_frac_realized']:.2f}",
                flush=True,
            )

        run("plain", 0.0, 0.0, False)
        run("flip_p025", 0.25, 0.0, False)
        run("flip_p050", 0.50, 0.0, False)
        run("flip_p075", 0.75, 0.0, False)
        run("flip_p050_cnoise", 0.50, 0.25, False)
        run("cnoise_only", 0.0, 0.35, False)
        run("shuffle_flip050", 0.50, 0.0, True)
        run("ceiling", 0.0, 0.0, False, train_x=x_all)

        runs.append({"seed": seed, "n0": int(mode0.sum()), "n1": int(mode1.sum()), "conditions": conditions})

    def mean(cond, split, key):
        xs = [float(r["conditions"][cond][split][key]) for r in runs
              if r["conditions"][cond][split][key] == r["conditions"][cond][split][key]]
        return float(np.mean(xs)) if xs else float("nan")

    plain = mean("plain", "mode1", "cos_c")
    a0 = mean("plain", "mode1", "always0")
    a1 = mean("plain", "mode1", "always1")
    candidates = ["flip_p025", "flip_p050", "flip_p075", "flip_p050_cnoise"]
    best = max(candidates, key=lambda n: mean(n, "mode1", "cos_c"))
    best_c = mean(best, "mode1", "cos_c")
    best_mm = mean(best, "mode1", "mode_match")
    c_only = mean("cnoise_only", "mode1", "cos_c")
    shuf = mean("shuffle_flip050", "mode1", "cos_c")
    ceil = mean("ceiling", "mode1", "cos_c")
    meanb = mean(best, "mode1", "mean")
    n1 = mean(best, "mode1", "n")

    shuffle_dead = shuf <= meanb + 0.08
    setup_ok = plain <= a0 + 0.08 and a1 >= 0.9 and ceil >= 0.9 and n1 >= 500
    unlock = best_c >= plain + 0.05 and best_c >= a0 + 0.05
    feature = best_c >= c_only + 0.05
    mode_ok = best_mm >= 0.5

    if not setup_ok:
        overall = "INVALID_SETUP"
    elif not shuffle_dead:
        overall = "INVALID_SHUFFLE"
    elif unlock and feature and mode_ok:
        overall = "FORCED_FLIP_PASS"
    elif unlock and feature:
        overall = "FORCED_FLIP_PARTIAL"
    else:
        overall = "FORCED_FLIP_FAIL"

    # inflation: if best still near a0
    if overall.endswith(("PASS", "PARTIAL")) and best_c <= a0 + 0.02:
        overall = "FORCED_FLIP_INFLATED"
    # adversarial: compare to always a1 — recovering a1 is the goal, not inflation
    verd = {
        "loop": 6,
        "overall": overall,
        "best": best,
        "mode1_cos": {n: mean(n, "mode1", "cos_c") for n in
                      ["plain", "flip_p025", "flip_p050", "flip_p075", "flip_p050_cnoise",
                       "cnoise_only", "shuffle_flip050", "ceiling"]},
        "mode1_mode_match": {n: mean(n, "mode1", "mode_match") for n in
                             ["plain", best, "cnoise_only", "ceiling"]},
        "oracles": {"always_f0": a0, "always_f1": a1},
        "adversarial": {
            "setup_ok": setup_ok,
            "shuffle_dead": shuffle_dead,
            "unlock": unlock,
            "feature_vs_cnoise": feature,
            "mode_match_ok": mode_ok,
            "gap_best_to_f1": a1 - best_c,
            "n_mode1": n1,
        },
        "next": (
            "If PASS: adversarial stress (lower flip_p, verify not memorizing force_mode constant). "
            "If FAIL: curriculum flip schedule or explicit mode head + MoE."
        ),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"title": "Loop6 forced mode-flip", "verdict": verd, "runs": runs,
                               "config": vars(args), "elapsed": time.time() - t0}, indent=2, default=str))
    print("\n=== LOOP6 ===")
    print(json.dumps(verd, indent=2))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
