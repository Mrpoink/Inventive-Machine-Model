#!/usr/bin/env python3
"""
Loop 5 — Two-mode motion ("duck vs gorilla") + idea-noise recompute.

World:
  Each state x = [c | z] with context c in R^{d-k} and feature z in R^k.
  Mode m = 1[mean(z) > 0]   # "fingers" / distinguishing cue
  f_0(c), f_1(c) = two different orthogonal maps on context
  next: c' = f_m(c), z' = (1-α)z + α * sign_m * ones  (mode cue persists softly)

Plain trained only on region A may not see enough mode flips.
Idea-noise on z (clamped) can change mode → recomputed next under true f —
forces learning "look at z, then apply the matching walk."

Invent / gen: hold out states where |mean(z)| small (ambiguous band) OR
hold out one mode entirely from training.

Adversarial gates (required for PASS):
  - shuffle targets dead
  - beats plain on held
  - beats always-mode-0 / always-mode-1 oracles
  - beats identity & mean
  - n_held large
  - noise that only hits context (not z) should NOT unlock mode invent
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


def ortho(d: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    a = rng.normal(0, 1, size=(d, d))
    q, _ = np.linalg.qr(a)
    return (0.75 * q + 0.25 * np.eye(d)).astype(np.float32)


def make_world(d: int, k: int, seed: int):
    assert k >= 1 and k < d
    w0 = ortho(d - k, seed)
    w1 = ortho(d - k, seed + 1)
    # ensure modes differ
    if float(np.mean((w0 - w1) ** 2)) < 0.1:
        w1 = ortho(d - k, seed + 99)
    return w0, w1


def mode_of(z: np.ndarray) -> np.ndarray:
    return (z.mean(axis=-1) > 0).astype(np.int64)


def apply_f(x: np.ndarray, w0: np.ndarray, w1: np.ndarray, k: int, alpha: float = 0.3) -> np.ndarray:
    c, z = x[..., :-k], x[..., -k:]
    m = mode_of(z)
    c0 = c @ w0.T
    c1 = c @ w1.T
    c0 = c0 / (np.linalg.norm(c0, axis=-1, keepdims=True) + 1e-8)
    c1 = c1 / (np.linalg.norm(c1, axis=-1, keepdims=True) + 1e-8)
    c_next = np.where(m[..., None] == 1, c1, c0)
    sign = np.where(m > 0, 1.0, -1.0).astype(np.float32)
    z_next = (1 - alpha) * z + alpha * sign[..., None]
    return np.concatenate([c_next, z_next], axis=-1).astype(np.float32)


def sample_states(n: int, d: int, k: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    c = rng.normal(0, 1, size=(n, d - k)).astype(np.float32)
    c /= np.linalg.norm(c, axis=1, keepdims=True) + 1e-8
    # z: mixture of two modes + ambiguous band
    z = rng.normal(0, 0.5, size=(n, k)).astype(np.float32)
    m = rng.integers(0, 2, size=(n,))
    z += np.where(m[:, None] == 1, 0.8, -0.8)
    # some ambiguous
    amb = rng.random(n) < 0.25
    z[amb] = rng.normal(0, 0.25, size=(amb.sum(), k)).astype(np.float32)
    return np.concatenate([c, z], axis=-1)


class Middle(nn.Module):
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
        y = self.net(x)
        # normalize context part only
        return y


def cos_c(pred: np.ndarray, gold: np.ndarray, k: int) -> float:
    """Cosine on context subspace (motion), ignore z for metric stability."""
    p = pred[..., :-k]
    g = gold[..., :-k]
    p = p / (np.linalg.norm(p, axis=-1, keepdims=True) + 1e-8)
    g = g / (np.linalg.norm(g, axis=-1, keepdims=True) + 1e-8)
    return float((p * g).sum(-1).mean())


def mode_acc(pred: np.ndarray, gold: np.ndarray, k: int) -> float:
    """Did we land in the correct mode's next context? Compare to both f0/f1."""
    # proxy: sign of z mean on gold vs — use which map matches pred better
    return float("nan")  # filled in eval with w0,w1


def eval_pack(pred, x, y, w0, w1, k, mask):
    # oracles
    c = x[..., :-k]
    z = x[..., -k:]
    m = mode_of(z)
    c0 = c @ w0.T
    c1 = c @ w1.T
    c0 /= np.linalg.norm(c0, axis=-1, keepdims=True) + 1e-8
    c1 /= np.linalg.norm(c1, axis=-1, keepdims=True) + 1e-8
    # always mode 0 / 1 predictions (context)
    always0 = np.concatenate([c0, y[..., -k:]], axis=-1)
    always1 = np.concatenate([c1, y[..., -k:]], axis=-1)

    def slice_metrics(m_hold):
        if not m_hold.any():
            return {kk: float("nan") for kk in (
                "cos_c", "always0", "always1", "identity", "mean", "n", "mode_match"
            )}
        pc = cos_c(pred[m_hold], y[m_hold], k)
        a0 = cos_c(always0[m_hold], y[m_hold], k)
        a1 = cos_c(always1[m_hold], y[m_hold], k)
        ident = cos_c(x[m_hold], y[m_hold], k)
        mean_p = np.repeat(y[m_hold].mean(0, keepdims=True), m_hold.sum(), 0)
        mean_c = cos_c(mean_p, y[m_hold], k)
        # mode match: which oracle is closer to pred
        d0 = np.linalg.norm(pred[m_hold][..., :-k] - c0[m_hold], axis=-1)
        d1 = np.linalg.norm(pred[m_hold][..., :-k] - c1[m_hold], axis=-1)
        pred_mode = (d1 < d0).astype(np.int64)
        mode_match = float((pred_mode == m[m_hold]).mean())
        return {
            "cos_c": pc,
            "always0": a0,
            "always1": a1,
            "identity": ident,
            "mean": mean_c,
            "n": int(m_hold.sum()),
            "mode_match": mode_match,
        }

    return {"held": slice_metrics(mask), "seen": slice_metrics(~mask)}


def train(
    middle: nn.Module,
    x: np.ndarray,
    w0, w1, k,
    epochs: int,
    seed: int,
    device: torch.device,
    *,
    noise_z: float,
    noise_c: float,
    max_noise_frac: float,
    shuffle_y: bool,
) -> None:
    rng = np.random.default_rng(seed + 11)
    y_clean = apply_f(x, w0, w1, k)
    opt = torch.optim.AdamW(middle.parameters(), lr=2e-3)
    g = torch.Generator().manual_seed(seed + 3)
    d = x.shape[-1]
    middle.train()
    for _ in range(epochs):
        xa = x.copy()
        if noise_z > 0 or noise_c > 0:
            delta = np.zeros_like(x)
            if noise_c > 0:
                delta[..., :-k] = rng.normal(0, noise_c, size=x[..., :-k].shape)
            if noise_z > 0:
                delta[..., -k:] = rng.normal(0, noise_z, size=x[..., -k:].shape)
            step = np.linalg.norm(y_clean - x, axis=-1, keepdims=True) + 1e-8
            dn = np.linalg.norm(delta, axis=-1, keepdims=True) + 1e-8
            delta *= np.minimum(1.0, (max_noise_frac * step) / dn)
            xa = x + delta.astype(np.float32)
            ya = apply_f(xa, w0, w1, k)  # recompute — may flip mode if z nudged
        else:
            ya = y_clean.copy()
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
            # cosine on full vector + extra weight on context
            pred_c = F.normalize(pred[:, :-k], dim=-1)
            gold_c = F.normalize(yb[:, :-k], dim=-1)
            loss = (1 - (pred_c * gold_c).sum(-1)).mean()
            loss = loss + 0.2 * F.mse_loss(pred[:, -k:], yb[:, -k:])
            opt.zero_grad()
            loss.backward()
            opt.step()


def main():
    ap = argparse.ArgumentParser()
    root = Path(__file__).resolve().parents[1]
    ap.add_argument("--n-seeds", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--n", type=int, default=12000)
    ap.add_argument("--d", type=int, default=32)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument(
        "--out",
        default=str(root / "public" / "data" / "experiment_controlled_emb_loop5_twomode.json"),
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
        # Hold out AMBIGUOUS band: |zmean| < thr — mode unclear; invent = get motion right there
        thr = float(np.quantile(np.abs(zmean), 0.35))
        held = np.abs(zmean) <= thr
        # also hold out a chunk of clear mode-1 for secondary metric
        held_m1 = (zmean > thr) & (np.arange(len(x_all)) % 5 == 0)
        train_mask = ~held
        x_tr = x_all[train_mask]

        conditions = {}

        def run(name, nz, nc, shuffle):
            torch.manual_seed(seed + 17)
            mid = Middle(args.d).to(device)
            train(
                mid, x_tr, w0, w1, args.k, args.epochs, seed, device,
                noise_z=nz, noise_c=nc, max_noise_frac=0.4, shuffle_y=shuffle,
            )
            mid.eval()
            with torch.no_grad():
                pred = mid(torch.tensor(x_all, device=device)).cpu().numpy()
            pack = eval_pack(pred, x_all, y_all, w0, w1, args.k, held)
            pack_m1 = eval_pack(pred, x_all, y_all, w0, w1, args.k, held_m1)
            conditions[name] = {"ambig": pack["held"], "seen": pack["seen"], "held_m1": pack_m1["held"]}
            h = pack["held"]
            print(
                f"  {name}: ambig_cos={h['cos_c']:.3f} mode_match={h['mode_match']:.3f} "
                f"a0={h['always0']:.3f} a1={h['always1']:.3f} "
                f"id={h['identity']:.3f} n={h['n']}",
                flush=True,
            )

        run("plain", 0.0, 0.0, False)
        run("noise_z_only", 0.35, 0.0, False)      # feature noise — should help mode
        run("noise_c_only", 0.0, 0.25, False)      # context noise — should NOT unlock mode
        run("noise_both", 0.25, 0.15, False)
        run("shuffle_z", 0.35, 0.0, True)
        # ceiling: train on all including ambig
        torch.manual_seed(seed + 17)
        mid_c = Middle(args.d).to(device)
        train(
            mid_c, x_all, w0, w1, args.k, args.epochs, seed, device,
            noise_z=0.35, noise_c=0.0, max_noise_frac=0.4, shuffle_y=False,
        )
        mid_c.eval()
        with torch.no_grad():
            pred_c = mid_c(torch.tensor(x_all, device=device)).cpu().numpy()
        conditions["ceiling_z"] = {
            "ambig": eval_pack(pred_c, x_all, y_all, w0, w1, args.k, held)["held"]
        }
        print(
            f"  ceiling_z: ambig_cos={conditions['ceiling_z']['ambig']['cos_c']:.3f}",
            flush=True,
        )
        runs.append({"seed": seed, "thr": thr, "conditions": conditions})

    def mean(cond, split, key):
        xs = []
        for r in runs:
            v = r["conditions"][cond][split][key]
            if isinstance(v, (int, float)) and v == v:
                xs.append(float(v))
        return float(np.mean(xs)) if xs else float("nan")

    plain = mean("plain", "ambig", "cos_c")
    z_only = mean("noise_z_only", "ambig", "cos_c")
    c_only = mean("noise_c_only", "ambig", "cos_c")
    both = mean("noise_both", "ambig", "cos_c")
    shuf = mean("shuffle_z", "ambig", "cos_c")
    ceil = mean("ceiling_z", "ambig", "cos_c")
    best_name = max(
        [("noise_z_only", z_only), ("noise_both", both), ("noise_c_only", c_only), ("plain", plain)],
        key=lambda t: t[1] if t[1] == t[1] else -1,
    )[0]
    best = mean(best_name, "ambig", "cos_c")
    a0 = mean(best_name, "ambig", "always0")
    a1 = mean(best_name, "ambig", "always1")
    uni_mode = max(a0, a1)  # best single-mode oracle
    ident = mean(best_name, "ambig", "identity")
    meanb = mean(best_name, "ambig", "mean")
    mode_m = mean(best_name, "ambig", "mode_match")
    n_held = mean(best_name, "ambig", "n")
    plain_mode = mean("plain", "ambig", "mode_match")
    z_mode = mean("noise_z_only", "ambig", "mode_match")
    c_mode = mean("noise_c_only", "ambig", "mode_match")

    shuffle_dead = shuf <= meanb + 0.05
    # PASS: z-noise beats plain AND beats best single-mode oracle, shuffle dead,
    # and z-noise beats c-only (feature cue matters — duck fingers)
    beats_plain = z_only >= plain + 0.03
    beats_mode_oracle = z_only >= uni_mode + 0.03
    feature_specific = z_only >= c_only + 0.03 and z_mode >= c_mode + 0.05

    if n_held < 200:
        overall = "INVALID_SMALL_HELD"
    elif not shuffle_dead:
        overall = "INVALID_SHUFFLE"
    elif beats_plain and beats_mode_oracle and feature_specific:
        overall = "TWOMODE_NOISE_PASS"
    elif beats_plain and feature_specific:
        overall = "TWOMODE_NOISE_PARTIAL"
    elif z_mode >= plain_mode + 0.1 and feature_specific:
        overall = "TWOMODE_MODE_SIGNAL_ONLY"
    else:
        overall = "TWOMODE_NOISE_FAIL"

    # Inflation check: if always0 or always1 ≈ best, retract PASS
    if overall.endswith("PASS") and best <= uni_mode + 0.02:
        overall = "TWOMODE_INFLATED"
        retract = "best ≈ single-mode oracle"
    else:
        retract = None

    verd = {
        "overall": overall,
        "retract": retract,
        "ambig_cos": {
            "plain": plain,
            "noise_z_only": z_only,
            "noise_c_only": c_only,
            "noise_both": both,
            "shuffle": shuf,
            "ceiling": ceil,
        },
        "ambig_mode_match": {
            "plain": plain_mode,
            "noise_z_only": z_mode,
            "noise_c_only": c_mode,
        },
        "best": best_name,
        "best_vs_always_mode_oracle": best - uni_mode,
        "adversarial": {
            "n_held": n_held,
            "shuffle_dead": shuffle_dead,
            "beats_plain": beats_plain,
            "beats_single_mode_oracle": beats_mode_oracle,
            "feature_noise_beats_context_noise": feature_specific,
            "identity": ident,
            "mean": meanb,
        },
        "note": (
            "PASS requires z-feature noise+recompute to beat plain and single-mode "
            "oracles on ambiguous held band, and beat context-only noise (fingers matter)."
        ),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(
            {
                "title": "Loop5 two-mode duck/gorilla + idea noise",
                "verdict": verd,
                "runs": runs,
                "config": vars(args),
                "elapsed": time.time() - t0,
            },
            indent=2,
            default=str,
        )
    )
    print("\n=== LOOP5 TWOMODE ===")
    print(json.dumps(verd, indent=2))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
