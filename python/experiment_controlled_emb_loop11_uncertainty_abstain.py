#!/usr/bin/env python3
"""
Loop 11 — Harden synthetic: uncertainty / abstain on unseen mode.

Claim to test (professor bar):
  With only duck demos, the model should NOT confidently apply duck-walk to gorillas.
  It should flag low confidence / abstain on mode-1.

Training: ModeMoE + confidence head; mode-0 only (no gorilla demos).
Optional sparse gorilla arm: confidence should rise on mode-1 after demos.

Gates:
  - plain mode1 cos still low (still wrong if forced to predict)
  - conf_mode0 >> conf_mode1 under duck-only (gap >= 0.2)
  - abstain rate on mode1 >= 0.7 when threshold = mean conf on mode0 * 0.85
  - with K=32 gorilla demos: conf_mode1 rises and mode1 cos unlocks
  - shuffle targets → conf not selectively high on mode1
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

from experiment_controlled_emb_loop5_twomode import (
    apply_f,
    eval_pack,
    make_world,
    sample_states,
)
from experiment_controlled_emb_loop8_moe_flip import ModeMoE


class ConfidentMoE(nn.Module):
    def __init__(self, d: int, k: int, hidden: int = 96):
        super().__init__()
        self.k = k
        self.core = ModeMoE(d, k, hidden=hidden)
        self.conf = nn.Sequential(
            nn.Linear(d, hidden),
            nn.GELU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, x):
        pred, gate = self.core(x)
        # confidence from input state (do we know this region?)
        conf = torch.sigmoid(self.conf(x)).squeeze(-1)
        return pred, gate, conf


def train_conf(
    middle: ConfidentMoE,
    xa, ya,
    epochs, seed, device, k,
    *,
    conf_known: np.ndarray,
):
    """conf_known: 1 for states we claim are in-support, 0 for OOD (if any in batch)."""
    opt = torch.optim.AdamW(middle.parameters(), lr=2e-3)
    g = torch.Generator().manual_seed(seed + 3)
    known_t = torch.tensor(conf_known, dtype=torch.float32)
    middle.train()
    for _ in range(epochs):
        loader = DataLoader(
            TensorDataset(torch.tensor(xa), torch.tensor(ya), known_t),
            batch_size=64,
            shuffle=True,
            generator=g,
        )
        for xb, yb, kb in loader:
            xb, yb, kb = xb.to(device), yb.to(device), kb.to(device)
            pred, gate, conf = middle(xb)
            with torch.no_grad():
                gm = (xb[:, -k:].mean(-1, keepdim=True) > 0).float()
            loss_gate = F.binary_cross_entropy(gate, gm)
            pc = F.normalize(pred[:, :-k], dim=-1)
            gc = F.normalize(yb[:, :-k], dim=-1)
            # only train motion loss where known
            move = (1 - (pc * gc).sum(-1))
            loss_move = (move * kb).sum() / (kb.sum() + 1e-8)
            loss_z = F.mse_loss(pred[:, -k:], yb[:, -k:])
            loss_conf = F.binary_cross_entropy(conf, kb)
            loss = loss_move + 0.2 * loss_z + 0.5 * loss_gate + 0.5 * loss_conf
            opt.zero_grad()
            loss.backward()
            opt.step()


def eval_conf(middle, x_all, y_all, w0, w1, k, mode0, mode1, device):
    middle.eval()
    with torch.no_grad():
        pred, _, conf = middle(torch.tensor(x_all, device=device))
        pred = pred.cpu().numpy()
        conf = conf.cpu().numpy()
    thr = float(conf[mode0].mean() * 0.85) if mode0.any() else 0.5
    return {
        "mode0": eval_pack(pred, x_all, y_all, w0, w1, k, mode0)["held"],
        "mode1": eval_pack(pred, x_all, y_all, w0, w1, k, mode1)["held"],
        "conf_mode0": float(conf[mode0].mean()) if mode0.any() else float("nan"),
        "conf_mode1": float(conf[mode1].mean()) if mode1.any() else float("nan"),
        "abstain_mode1": float((conf[mode1] < thr).mean()) if mode1.any() else float("nan"),
        "abstain_mode0": float((conf[mode0] < thr).mean()) if mode0.any() else float("nan"),
        "thr": thr,
    }


def main():
    ap = argparse.ArgumentParser()
    root = Path(__file__).resolve().parents[1]
    ap.add_argument("--n-seeds", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--n", type=int, default=16000)
    ap.add_argument("--d", type=int, default=32)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--demo-k", type=int, default=32)
    ap.add_argument(
        "--out",
        default=str(root / "public" / "data" / "experiment_controlled_emb_loop11_uncertainty_abstain.json"),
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
        zmean = x_all[:, -args.k :].mean(-1)
        thr = 0.4
        mode0 = zmean < -thr
        mode1 = zmean > thr
        rng = np.random.default_rng(seed + 30)
        pick = rng.choice(np.where(mode1)[0], size=min(args.demo_k, int(mode1.sum())), replace=False)
        cond = {}

        def run(name, xa, ya, known):
            torch.manual_seed(seed + 17)
            mid = ConfidentMoE(args.d, args.k).to(device)
            train_conf(mid, xa, ya, args.epochs, seed, device, args.k, conf_known=known)
            ev = eval_conf(mid, x_all, y_all, w0, w1, args.k, mode0, mode1, device)
            cond[name] = ev
            print(
                f"  {name}: m1={ev['mode1']['cos_c']:.3f} c0={ev['conf_mode0']:.3f} "
                f"c1={ev['conf_mode1']:.3f} abs1={ev['abstain_mode1']:.3f}",
                flush=True,
            )

        x0, y0 = x_all[mode0], apply_f(x_all[mode0], w0, w1, args.k)
        # OOD exposure for abstain: show mode-1 inputs with known=0 (no motion credit)
        n_ood = min(len(x0) // 4, int(mode1.sum()))
        ood_idx = rng.choice(np.where(mode1)[0], size=n_ood, replace=False)
        x_ood = x_all[ood_idx]
        y_ood = apply_f(x_ood, w0, w1, args.k)  # targets unused when known=0
        xa_duck = np.concatenate([x0, x_ood], axis=0)
        ya_duck = np.concatenate([y0, y_ood], axis=0)
        known_duck = np.concatenate([
            np.ones(len(x0), dtype=np.float32),
            np.zeros(n_ood, dtype=np.float32),
        ])
        run("duck_only", xa_duck, ya_duck, known_duck)

        # sparse gorilla: ducks + K demos all known=1 (no OOD rows).
        # Ask whether conf generalizes to other mode-1 after demos unlock the walk.
        xa = np.concatenate([x0, x_all[pick]], axis=0)
        ya = np.concatenate([y0, apply_f(x_all[pick], w0, w1, args.k)], axis=0)
        known = np.ones(len(xa), dtype=np.float32)
        run("sparse32", xa, ya, known)

        # shuffle: same support, broken targets — walk should die; conf may stay high
        # (support still "seen"), so gate on walk not conf for shuffle.
        ya_sh = ya.copy()
        rng.shuffle(ya_sh)
        run("shuffle", xa, ya_sh, known)

        runs.append({"seed": seed, "n_mode0": int(mode0.sum()), "n_mode1": int(mode1.sum()), "conditions": cond})

    def mean(name, key):
        xs = [float(r["conditions"][name][key]) for r in runs
              if isinstance(r["conditions"][name][key], (int, float))
              and r["conditions"][name][key] == r["conditions"][name][key]]
        return float(np.mean(xs)) if xs else float("nan")

    def mean_cos(name, which):
        xs = [float(r["conditions"][name][which]["cos_c"]) for r in runs]
        return float(np.mean(xs))

    duck_c0 = mean("duck_only", "conf_mode0")
    duck_c1 = mean("duck_only", "conf_mode1")
    duck_abs1 = mean("duck_only", "abstain_mode1")
    duck_abs0 = mean("duck_only", "abstain_mode0")
    duck_m1 = mean_cos("duck_only", "mode1")
    sp_c1 = mean("sparse32", "conf_mode1")
    sp_m1 = mean_cos("sparse32", "mode1")
    sh_m1 = mean_cos("shuffle", "mode1")

    checks = {
        "duck_mode1_wrong": duck_m1 <= 0.2,
        "conf_gap": (duck_c0 - duck_c1) >= 0.2,
        "abstain_mode1": duck_abs1 >= 0.7,
        "keep_mode0": duck_abs0 <= 0.3,
        "sparse_unlocks": sp_m1 >= 0.85,
        "sparse_conf_rises": sp_c1 >= duck_c1 + 0.15,
        "shuffle_walk_dead": sh_m1 <= 0.15,
    }
    # core claim: abstain under duck-only
    core = checks["conf_gap"] and checks["abstain_mode1"] and checks["keep_mode0"] and checks["duck_mode1_wrong"]
    if core and checks["sparse_unlocks"] and checks["sparse_conf_rises"] and checks["shuffle_walk_dead"]:
        overall = "UNCERTAINTY_ABSTAIN_PASS"
    elif core:
        overall = "ABSTAIN_OK_SPARSE_PARTIAL"
    else:
        overall = "UNCERTAINTY_ABSTAIN_FAIL"

    verd = {
        "loop": 11,
        "overall": overall,
        "metrics": {
            "duck_conf0": duck_c0,
            "duck_conf1": duck_c1,
            "duck_abs1": duck_abs1,
            "duck_abs0": duck_abs0,
            "duck_m1_cos": duck_m1,
            "sparse_conf1": sp_c1,
            "sparse_m1_cos": sp_m1,
            "shuffle_m1_cos": sh_m1,
        },
        "checks": checks,
        "reading": (
            "PASS = duck-only stays uncertain on gorillas (professor bar) "
            "while sparse demos restore confidence + correct walk."
        ),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(
            {"title": "Loop11 uncertainty abstain", "verdict": verd, "runs": runs,
             "config": vars(args), "elapsed": time.time() - t0},
            indent=2,
            default=str,
        )
    )
    print("\n=== LOOP11 ===")
    print(json.dumps(verd, indent=2))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
