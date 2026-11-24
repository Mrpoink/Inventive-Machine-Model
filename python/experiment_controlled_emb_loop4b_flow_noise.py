#!/usr/bin/env python3
"""
Loop 4b — Continuous idea flow + local noise (user proposal, testable).

Discrete off-ring invent was vacuous (n_held≈2–4, P has ~0 off-ring mass).
Here motion is a known continuous map f on R^d:

  x_{t+1} = f(x_t) = normalize(W x_t) + optional lattice snap noise

Training (duck/walk features):
  x' = x + δ  (small),  y' = f(x')   # recompute expected next after nudge
  loss = ||g(x') - y'||^2
  clamp ||δ|| so we don't collapse (max relative step)

Invent / generalization (adversarial):
  Hold out a REGION of state space (PCA half-space or radius band) from
  seeing those x as training *inputs*. Train on complement with noise aug.
  Eval MSE / direction cos on held region vs:
    - no-aug baseline
    - shuffle targets
    - identity / mean predictors
    - train-with-held ceiling

PASS only if held-region prediction beats baselines with shuffle dead.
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


def make_flow(d: int, seed: int) -> np.ndarray:
    """Orthogonal-ish linear map (rotation-like) as known dynamics."""
    rng = np.random.default_rng(seed)
    a = rng.normal(0, 1, size=(d, d)).astype(np.float64)
    # QR → orthogonal
    q, _ = np.linalg.qr(a)
    # mix with identity so not pure scramble
    w = 0.7 * q + 0.3 * np.eye(d)
    return w.astype(np.float32)


def apply_f(x: np.ndarray, w: np.ndarray) -> np.ndarray:
    y = x @ w.T
    n = np.linalg.norm(y, axis=-1, keepdims=True) + 1e-8
    return (y / n).astype(np.float32)


def sample_traj(n_seq: int, seq_len: int, d: int, w: np.ndarray, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    x0 = rng.normal(0, 1, size=(n_seq, d)).astype(np.float32)
    x0 /= np.linalg.norm(x0, axis=1, keepdims=True) + 1e-8
    out = np.zeros((n_seq, seq_len, d), dtype=np.float32)
    out[:, 0] = x0
    for t in range(1, seq_len):
        out[:, t] = apply_f(out[:, t - 1], w)
    return out


class FlowMiddle(nn.Module):
    def __init__(self, d: int, hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, d),
        )

    def forward(self, x):
        # predict next vector; normalize like f
        y = self.net(x)
        return F.normalize(y, dim=-1)


def region_mask(x_flat: np.ndarray, seed: int) -> np.ndarray:
    """Hold out half-space in top PCA direction — large, non-vacuous region."""
    mu = x_flat.mean(0)
    xc = x_flat - mu
    _, _, vt = np.linalg.svd(xc, full_matrices=False)
    v = vt[0]
    scores = xc @ v
    thr = np.median(scores)
    # hold out scores > thr
    return scores > thr


def cos_metric(pred: np.ndarray, gold: np.ndarray) -> float:
    p = pred / (np.linalg.norm(pred, axis=-1, keepdims=True) + 1e-8)
    g = gold / (np.linalg.norm(gold, axis=-1, keepdims=True) + 1e-8)
    return float((p * g).sum(-1).mean())


def train(
    middle: nn.Module,
    x_in: np.ndarray,
    y: np.ndarray,
    epochs: int,
    seed: int,
    device: torch.device,
    *,
    idea_noise: float = 0.0,
    max_noise_frac: float = 0.35,
    shuffle_y: bool = False,
) -> None:
    """
    x_in (N,d), y (N,d) = f(x) gold.
    If idea_noise>0: x'=x+δ clamped, y'=f(x') recomputed with provided w via closure —
    caller passes already-paired arrays OR we need w. Simpler: pass w into train.
    """
    raise NotImplementedError


def train_with_w(
    middle: nn.Module,
    x_in: np.ndarray,
    w: np.ndarray,
    epochs: int,
    seed: int,
    device: torch.device,
    *,
    idea_noise: float,
    max_noise_frac: float,
    shuffle_y: bool,
) -> dict:
    rng = np.random.default_rng(seed + 11)
    y_clean = apply_f(x_in, w)
    opt = torch.optim.AdamW(middle.parameters(), lr=2e-3)
    g = torch.Generator().manual_seed(seed + 3)
    middle.train()
    n_aug = 0
    for _ in range(epochs):
        if idea_noise > 0:
            delta = rng.normal(0, idea_noise, size=x_in.shape).astype(np.float32)
            # clamp: ||δ|| <= max_noise_frac * typical step ||f(x)-x||
            step = np.linalg.norm(y_clean - x_in, axis=-1, keepdims=True) + 1e-8
            dn = np.linalg.norm(delta, axis=-1, keepdims=True) + 1e-8
            scale = np.minimum(1.0, (max_noise_frac * step) / dn)
            delta = delta * scale
            xa = x_in + delta
            ya = apply_f(xa, w)  # recompute expected next — core user idea
            n_aug += len(xa)
        else:
            xa, ya = x_in, y_clean.copy()
        if shuffle_y:
            # break pairing AFTER recompute (otherwise aug rebuilds lawful y)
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
            loss = (1 - (pred * yb).sum(-1)).mean()  # cosine loss
            opt.zero_grad()
            loss.backward()
            opt.step()
    return {"aug_points": n_aug}


@torch.no_grad()
def eval_split(middle, x, w, mask, device):
    middle.eval()
    y = apply_f(x, w)
    pred = middle(torch.tensor(x, device=device)).cpu().numpy()
    # also baselines
    identity_cos = cos_metric(x, y)
    mean_pred = np.repeat(y.mean(0, keepdims=True), len(x), axis=0)
    mean_cos = cos_metric(mean_pred, y)
    # true f oracle
    oracle = cos_metric(y, y)  # 1.0
    held = mask
    seen = ~mask
    return {
        "held_cos": cos_metric(pred[held], y[held]) if held.any() else float("nan"),
        "seen_cos": cos_metric(pred[seen], y[seen]) if seen.any() else float("nan"),
        "held_n": int(held.sum()),
        "seen_n": int(seen.sum()),
        "held_identity_cos": cos_metric(x[held], y[held]) if held.any() else float("nan"),
        "held_mean_cos": cos_metric(mean_pred[held], y[held]) if held.any() else float("nan"),
        "held_oracle_f_cos": 1.0,
    }


def main():
    ap = argparse.ArgumentParser()
    root = Path(__file__).resolve().parents[1]
    ap.add_argument("--n-seeds", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--n-seq", type=int, default=800)
    ap.add_argument("--seq-len", type=int, default=20)
    ap.add_argument("--d", type=int, default=32)
    ap.add_argument(
        "--out",
        default=str(root / "public" / "data" / "experiment_controlled_emb_loop4b_flow_noise.json"),
    )
    args = ap.parse_args()
    device = torch.device("cpu")
    t0 = time.time()

    runs = []
    for seed in range(args.n_seeds):
        print(f"seed {seed}", flush=True)
        w = make_flow(args.d, seed)
        traj = sample_traj(args.n_seq, args.seq_len, args.d, w, seed + 2)
        # pairs (x_t, x_{t+1})
        x_all = traj[:, :-1].reshape(-1, args.d)
        # region holdout on INPUT space
        held_m = region_mask(x_all, seed + 9)
        x_tr = x_all[~held_m]
        # eval uses all; metrics split by mask
        conditions = {}

        def run(name, noise, shuffle):
            torch.manual_seed(seed + 17)
            mid = FlowMiddle(args.d).to(device)
            train_with_w(
                mid, x_tr, w, args.epochs, seed, device,
                idea_noise=noise, max_noise_frac=0.35, shuffle_y=shuffle,
            )
            # ceiling: train on all x
            metrics = eval_split(mid, x_all, w, held_m, device)
            conditions[name] = metrics
            print(
                f"  {name}: held_cos={metrics['held_cos']:.3f} "
                f"seen={metrics['seen_cos']:.3f} "
                f"id={metrics['held_identity_cos']:.3f} "
                f"mean={metrics['held_mean_cos']:.3f} n_held={metrics['held_n']}",
                flush=True,
            )

        run("plain_no_aug", 0.0, False)
        run("aug_n005", 0.05, False)
        run("aug_n015", 0.15, False)
        run("aug_n030", 0.30, False)
        run("shuffle_aug015", 0.15, True)
        # ceiling: train including held region
        torch.manual_seed(seed + 17)
        mid_c = FlowMiddle(args.d).to(device)
        train_with_w(
            mid_c, x_all, w, args.epochs, seed, device,
            idea_noise=0.15, max_noise_frac=0.35, shuffle_y=False,
        )
        conditions["ceiling_aug015"] = eval_split(mid_c, x_all, w, held_m, device)
        print(
            f"  ceiling_aug015: held_cos={conditions['ceiling_aug015']['held_cos']:.3f}",
            flush=True,
        )
        runs.append({"seed": seed, "conditions": conditions})

    def mean(cond, key):
        xs = [float(r["conditions"][cond][key]) for r in runs if r["conditions"][cond][key] == r["conditions"][cond][key]]
        return float(np.mean(xs)) if xs else float("nan")

    best = max(
        ["plain_no_aug", "aug_n005", "aug_n015", "aug_n030"],
        key=lambda n: mean(n, "held_cos"),
    )
    best_h = mean(best, "held_cos")
    plain = mean("plain_no_aug", "held_cos")
    shuf = mean("shuffle_aug015", "held_cos")
    ident = mean(best, "held_identity_cos")
    meanb = mean(best, "held_mean_cos")
    ceil = mean("ceiling_aug015", "held_cos")
    shuffle_dead = shuf <= meanb + 0.05  # shouldn't beat mean much

    # PASS: aug beats plain on held, beats identity & mean, shuffle dead, n_held large
    n_held = mean(best, "held_n")
    if n_held < 100:
        overall = "INVALID_SMALL_HELD"
    elif not shuffle_dead:
        overall = "INVALID_SHUFFLE"
    elif best_h >= plain + 0.03 and best_h >= ident + 0.05 and best_h >= meanb + 0.05:
        overall = "FLOW_NOISE_PASS"
    elif best_h >= plain + 0.02:
        overall = "FLOW_NOISE_PARTIAL"
    else:
        overall = "FLOW_NOISE_FAIL"

    # Adversarial: if PASS, check gap vs ceiling isn't weird and shuffle
    adv = {
        "held_n": n_held,
        "shuffle_dead": shuffle_dead,
        "beats_plain": best_h - plain,
        "beats_identity": best_h - ident,
        "beats_mean": best_h - meanb,
        "gap_to_ceiling": ceil - best_h,
        "hardcoded_identity_not_sufficient": best_h > ident + 0.05,
    }
    if overall == "FLOW_NOISE_PASS" and not adv["hardcoded_identity_not_sufficient"]:
        overall = "FLOW_NOISE_INFLATED"
        adv["retract"] = "held cos ≈ identity predictor"

    verd = {
        "overall": overall,
        "best": best,
        "held_cos_best": best_h,
        "held_cos_plain": plain,
        "held_cos_shuffle": shuf,
        "held_cos_ceiling": ceil,
        "held_identity": ident,
        "held_mean": meanb,
        "adversarial": adv,
        "note": (
            "User idea: nudge input idea, recompute f(x'), train. "
            "Invent = generalize flow to held-out input region. "
            "Loop4 discrete off-ring was vacuous; this is the fair test."
        ),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(
            {"title": "Loop4b continuous flow + idea noise", "verdict": verd, "runs": runs, "config": vars(args), "elapsed": time.time() - t0},
            indent=2,
            default=str,
        )
    )
    print("\n=== LOOP4B FLOW NOISE ===")
    print(json.dumps(verd, indent=2))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
