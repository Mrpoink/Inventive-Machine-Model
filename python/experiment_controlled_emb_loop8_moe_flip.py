#!/usr/bin/env python3
"""
Loop 8 — Mode-gated MoE + lower flip_p (efficiency / shape of learner).

Given L6–L7: forced flip + correct recompute unlocks f1 and uses z.
Ask: can an explicit mode head + two specialists match/beat MLP with less flip?

Adversarial: scramble-z, wrong-recompute, plain, cnoise, shuffle; require uses_z.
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
    Middle,
    apply_f,
    cos_c,
    eval_pack,
    make_world,
    mode_of,
    sample_states,
)
from experiment_controlled_emb_loop6_forced_flip import force_mode


class ModeMoE(nn.Module):
    """Predict mode from z-ish features; mix two context maps."""

    def __init__(self, d: int, k: int, hidden: int = 96):
        super().__init__()
        self.k = k
        self.mode = nn.Sequential(
            nn.Linear(k, hidden),
            nn.GELU(),
            nn.Linear(hidden, 1),
        )
        self.f0 = nn.Sequential(nn.Linear(d - k, hidden), nn.GELU(), nn.Linear(hidden, d - k))
        self.f1 = nn.Sequential(nn.Linear(d - k, hidden), nn.GELU(), nn.Linear(hidden, d - k))
        self.z_head = nn.Linear(k, k)

    def forward(self, x):
        c, z = x[:, : -self.k], x[:, -self.k :]
        gate = torch.sigmoid(self.mode(z))  # (B,1) ~ P(mode1)
        c0 = F.normalize(self.f0(c), dim=-1)
        c1 = F.normalize(self.f1(c), dim=-1)
        c_out = (1 - gate) * c0 + gate * c1
        z_out = self.z_head(z)
        return torch.cat([c_out, z_out], dim=-1), gate


def train_model(
    middle: nn.Module,
    x: np.ndarray,
    w0, w1, k,
    epochs, seed, device,
    *,
    flip_p: float,
    is_moe: bool,
    shuffle_y: bool = False,
    wrong_recompute: bool = False,
):
    rng = np.random.default_rng(seed + 11)
    opt = torch.optim.AdamW(middle.parameters(), lr=2e-3)
    g = torch.Generator().manual_seed(seed + 3)
    middle.train()
    for _ in range(epochs):
        xa = x.copy()
        flip = rng.random(len(xa)) < flip_p
        if flip.any():
            xa[flip] = force_mode(xa[flip], k, 1)
        if wrong_recompute:
            ya = apply_f(x, w0, w1, k)
        else:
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
            if is_moe:
                pred, gate = middle(xb)
                m = mode_of(yb[:, -k:].detach().cpu().numpy())
                # soft target gate from true next mode of input xa... use input z mode
                with torch.no_grad():
                    gm = (xb[:, -k:].mean(-1, keepdim=True) > 0).float()
                loss_gate = F.binary_cross_entropy(gate, gm)
            else:
                pred = middle(xb)
                loss_gate = 0.0
            pc = F.normalize(pred[:, :-k], dim=-1)
            gc = F.normalize(yb[:, :-k], dim=-1)
            loss = (1 - (pc * gc).sum(-1)).mean() + 0.2 * F.mse_loss(pred[:, -k:], yb[:, -k:])
            loss = loss + 0.5 * loss_gate
            opt.zero_grad()
            loss.backward()
            opt.step()


def eval_mid(middle, x_all, y_all, w0, w1, k, mode1, mode0, device, is_moe):
    middle.eval()
    with torch.no_grad():
        if is_moe:
            pred, _ = middle(torch.tensor(x_all, device=device))
            pred = pred.cpu().numpy()
        else:
            pred = middle(torch.tensor(x_all, device=device)).cpu().numpy()
    return {
        "mode1": eval_pack(pred, x_all, y_all, w0, w1, k, mode1)["held"],
        "mode0": eval_pack(pred, x_all, y_all, w0, w1, k, mode0)["held"],
    }


def scramble_check(middle, x_all, y_all, mode1, k, w0, w1, device, is_moe):
    x_scr = x_all.copy()
    x_scr[mode1] = force_mode(x_scr[mode1], k, 0)
    middle.eval()
    with torch.no_grad():
        t = torch.tensor(x_scr[mode1], device=device)
        pred = (middle(t)[0] if is_moe else middle(t)).cpu().numpy()
    return {
        "vs_m1_gold": cos_c(pred, y_all[mode1], k),
        "vs_f0": cos_c(pred, apply_f(x_scr[mode1], w0, w1, k), k),
    }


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
        default=str(root / "public" / "data" / "experiment_controlled_emb_loop8_moe_flip.json"),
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
        x_tr = x_all[mode0]
        conditions = {}

        def run(name, cls, flip_p, is_moe, shuffle=False, wrong=False):
            torch.manual_seed(seed + 17)
            mid = cls().to(device)
            train_model(
                mid, x_tr, w0, w1, args.k, args.epochs, seed, device,
                flip_p=flip_p, is_moe=is_moe, shuffle_y=shuffle, wrong_recompute=wrong,
            )
            ev = eval_mid(mid, x_all, y_all, w0, w1, args.k, mode1, mode0, device, is_moe)
            scr = scramble_check(mid, x_all, y_all, mode1, args.k, w0, w1, device, is_moe)
            conditions[name] = {**ev, "scramble": scr}
            print(
                f"  {name}: m1={ev['mode1']['cos_c']:.3f} mm={ev['mode1']['mode_match']:.3f} "
                f"scr_m1={scr['vs_m1_gold']:.3f} scr_f0={scr['vs_f0']:.3f}",
                flush=True,
            )

        run("mlp_plain", lambda: Middle(args.d), 0.0, False)
        run("mlp_flip015", lambda: Middle(args.d), 0.15, False)
        run("mlp_flip050", lambda: Middle(args.d), 0.50, False)
        run("moe_plain", lambda: ModeMoE(args.d, args.k), 0.0, True)
        run("moe_flip015", lambda: ModeMoE(args.d, args.k), 0.15, True)
        run("moe_flip050", lambda: ModeMoE(args.d, args.k), 0.50, True)
        run("moe_shuffle050", lambda: ModeMoE(args.d, args.k), 0.50, True, shuffle=True)
        run("moe_wrong050", lambda: ModeMoE(args.d, args.k), 0.50, True, wrong=True)

        runs.append({"seed": seed, "conditions": conditions})

    def mean(cond, path):
        xs = []
        for r in runs:
            v = r["conditions"][cond]
            for p in path.split("."):
                v = v[p]
            if isinstance(v, (int, float)) and v == v:
                xs.append(float(v))
        return float(np.mean(xs)) if xs else float("nan")

    # efficiency: best low-flip that passes gates
    def passes(name):
        m1 = mean(name, "mode1.cos_c")
        plain = mean("mlp_plain", "mode1.cos_c")
        scr = mean(name, "scramble.vs_m1_gold")
        scr_f0 = mean(name, "scramble.vs_f0")
        mm = mean(name, "mode1.mode_match")
        return (
            m1 >= plain + 0.05
            and mm >= 0.5
            and scr <= m1 - 0.2
            and scr_f0 >= 0.5
        )

    shuf = mean("moe_shuffle050", "mode1.cos_c")
    wrong = mean("moe_wrong050", "mode1.cos_c")
    shuffle_dead = shuf <= 0.15
    wrong_fails = wrong <= mean("mlp_plain", "mode1.cos_c") + 0.1

    ranked = []
    for name, p in [
        ("moe_flip015", 0.15),
        ("mlp_flip015", 0.15),
        ("moe_flip050", 0.50),
        ("mlp_flip050", 0.50),
    ]:
        ranked.append((name, p, mean(name, "mode1.cos_c"), passes(name)))

    verified = [r for r in ranked if r[3] and shuffle_dead and wrong_fails]
    if verified:
        # prefer lower flip_p then higher cos
        verified.sort(key=lambda t: (t[1], -t[2]))
        best = verified[0]
        overall = "MOE_OR_MLP_FLIP_VERIFIED"
        if best[1] <= 0.15:
            overall = "LOW_FLIP_VERIFIED"
    else:
        best = max(ranked, key=lambda t: t[2])
        overall = "LOOP8_NO_VERIFIED_WINNER"

    verd = {
        "loop": 8,
        "overall": overall,
        "best": {"name": best[0], "flip_p": best[1], "mode1_cos": best[2], "passes_gates": best[3]},
        "table": {n: {"cos": mean(n, "mode1.cos_c"), "mm": mean(n, "mode1.mode_match"),
                      "scr_m1": mean(n, "scramble.vs_m1_gold"), "passes": passes(n)}
                  for n, _, _, _ in ranked},
        "adversarial": {
            "shuffle_dead": shuffle_dead,
            "wrong_recompute_fails": wrong_fails,
            "moe_shuffle_cos": shuf,
            "moe_wrong_cos": wrong,
        },
        "next": "Loop9: curriculum flip + final audit summary across L6-8",
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"title": "Loop8 MoE vs MLP flip", "verdict": verd, "runs": runs,
                               "config": vars(args), "elapsed": time.time() - t0}, indent=2, default=str))
    print("\n=== LOOP8 ===")
    print(json.dumps(verd, indent=2))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
