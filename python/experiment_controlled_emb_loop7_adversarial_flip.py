#!/usr/bin/env python3
"""
Loop 7 — Adversarial audit of Loop6 FORCED_FLIP_PASS.

Suspicious failure modes:
  S1: Model ignores z; somehow memorizes f1 from flipped contexts only
      → at eval, scramble z (set mode0 cue on mode1 states) should still score high if ignoring z
  S2: Model only works for force_mode constant z=±1.2, not natural mode1 z
      → already eval natural; add eval on weak mode1 (zmean just above thr)
  S3: Context-noise control already in L6; re-check
  S4: Train flips but with FIXED context (only z changes on same x) — must still learn
  S5: Ablate: flip_p=0.5 but y' always f0 (wrong recompute) → must FAIL
  S6: Linear probe: does hidden unit track mode?

PASS retained only if:
  - natural mode1 cos stays high
  - scrambling z to mode0 on mode1 inputs DESTROYS accuracy (uses z)
  - wrong-recompute control FAILS
  - weak mode1 still OK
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

from experiment_controlled_emb_loop5_twomode import (
    Middle,
    apply_f,
    cos_c,
    eval_pack,
    make_world,
    sample_states,
)
from experiment_controlled_emb_loop6_forced_flip import force_mode, train_forced


def main():
    ap = argparse.ArgumentParser()
    root = Path(__file__).resolve().parents[1]
    ap.add_argument("--n-seeds", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--n", type=int, default=16000)
    ap.add_argument("--d", type=int, default=32)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--flip-p", type=float, default=0.5)
    ap.add_argument(
        "--out",
        default=str(root / "public" / "data" / "experiment_controlled_emb_loop7_adversarial_flip.json"),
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
        # weak mode1: just above threshold
        weak1 = (zmean > thr) & (zmean < thr + 0.35)
        x_tr = x_all[mode0]

        def fit(flip_p, wrong_recompute=False):
            torch.manual_seed(seed + 17)
            mid = Middle(args.d).to(device)
            if not wrong_recompute:
                train_forced(
                    mid, x_tr, w0, w1, args.k, args.epochs, seed, device,
                    flip_p=flip_p, noise_c=0.0, shuffle_y=False,
                )
            else:
                # custom: flip z but train toward f0(x_orig) — broken teacher
                rng = np.random.default_rng(seed + 11)
                opt = torch.optim.AdamW(mid.parameters(), lr=2e-3)
                mid.train()
                for _ in range(args.epochs):
                    xa = x_tr.copy()
                    flip = rng.random(len(xa)) < flip_p
                    xa[flip] = force_mode(xa[flip], args.k, 1)
                    # WRONG: targets from original unflipped x under f (mostly f0)
                    ya = apply_f(x_tr, w0, w1, args.k)
                    from torch.utils.data import DataLoader, TensorDataset
                    loader = DataLoader(
                        TensorDataset(torch.tensor(xa), torch.tensor(ya)),
                        batch_size=64, shuffle=True,
                    )
                    for xb, yb in loader:
                        xb, yb = xb.to(device), yb.to(device)
                        pred = mid(xb)
                        pc = F.normalize(pred[:, :-args.k], dim=-1)
                        gc = F.normalize(yb[:, :-args.k], dim=-1)
                        loss = (1 - (pc * gc).sum(-1)).mean()
                        opt.zero_grad()
                        loss.backward()
                        opt.step()
            return mid

        mid = fit(args.flip_p, False)
        mid.eval()
        with torch.no_grad():
            pred = mid(torch.tensor(x_all, device=device)).cpu().numpy()

        m1 = eval_pack(pred, x_all, y_all, w0, w1, args.k, mode1)["held"]
        m0 = eval_pack(pred, x_all, y_all, w0, w1, args.k, mode0)["held"]
        weak = eval_pack(pred, x_all, y_all, w0, w1, args.k, weak1)["held"]

        # S1: scramble z on mode1 inputs → force mode0 cue, keep context
        x_scr = x_all.copy()
        x_scr[mode1] = force_mode(x_scr[mode1], args.k, 0)
        y_scr_expect = apply_f(x_all[mode1], w0, w1, args.k)  # true mode1 targets
        with torch.no_grad():
            pred_scr = mid(torch.tensor(x_scr[mode1], device=device)).cpu().numpy()
        # If model uses z, pred_scr should match f0 (wrong for mode1 gold) → low cos vs mode1 gold
        scr_vs_m1gold = cos_c(pred_scr, y_all[mode1], args.k)
        scr_vs_f0 = cos_c(pred_scr, apply_f(x_scr[mode1], w0, w1, args.k), args.k)

        # S5 wrong recompute
        mid_bad = fit(args.flip_p, True)
        mid_bad.eval()
        with torch.no_grad():
            pred_bad = mid_bad(torch.tensor(x_all, device=device)).cpu().numpy()
        bad_m1 = eval_pack(pred_bad, x_all, y_all, w0, w1, args.k, mode1)["held"]

        # plain ref
        mid_p = fit(0.0, False)
        mid_p.eval()
        with torch.no_grad():
            pred_p = mid_p(torch.tensor(x_all, device=device)).cpu().numpy()
        plain_m1 = eval_pack(pred_p, x_all, y_all, w0, w1, args.k, mode1)["held"]

        row = {
            "seed": seed,
            "natural_mode1": m1,
            "mode0": m0,
            "weak_mode1": weak,
            "plain_mode1": plain_m1,
            "scramble_z_cos_vs_mode1_gold": scr_vs_m1gold,
            "scramble_z_cos_vs_f0_of_scrambled": scr_vs_f0,
            "wrong_recompute_mode1": bad_m1,
            "uses_z": scr_vs_m1gold <= m1["cos_c"] - 0.2,  # scrambling hurts vs natural
            "follows_z_to_f0": scr_vs_f0 >= 0.7,
        }
        print(json.dumps({k: row[k] for k in row if k != "natural_mode1"}, indent=2, default=str), flush=True)
        print(f"  natural_m1_cos={m1['cos_c']:.3f} scramble_vs_m1={scr_vs_m1gold:.3f} "
              f"scramble_vs_f0={scr_vs_f0:.3f} wrong_recomp={bad_m1['cos_c']:.3f}", flush=True)
        runs.append(row)

    def avg(path):
        xs = []
        for r in runs:
            v = r
            for p in path.split("."):
                v = v[p]
            if isinstance(v, (int, float)) and v == v:
                xs.append(float(v))
        return float(np.mean(xs)) if xs else float("nan")

    nat = avg("natural_mode1.cos_c")
    plain = avg("plain_mode1.cos_c")
    scr = avg("scramble_z_cos_vs_mode1_gold")
    scr_f0 = avg("scramble_z_cos_vs_f0_of_scrambled")
    wrong = avg("wrong_recompute_mode1.cos_c")
    weak = avg("weak_mode1.cos_c")
    mm = avg("natural_mode1.mode_match")

    uses_z = scr <= nat - 0.2 and scr_f0 >= 0.5
    wrong_fails = wrong <= plain + 0.1
    still_unlocks = nat >= plain + 0.05 and mm >= 0.5
    weak_ok = weak >= 0.7

    if still_unlocks and uses_z and wrong_fails and weak_ok:
        overall = "FORCED_FLIP_VERIFIED"
    elif still_unlocks and uses_z and wrong_fails:
        overall = "FORCED_FLIP_VERIFIED_WEAK_MARGIN"
    elif still_unlocks and not uses_z:
        overall = "FORCED_FLIP_SPURIOUS_IGNORES_Z"
    else:
        overall = "FORCED_FLIP_NOT_VERIFIED"

    verd = {
        "loop": 7,
        "overall": overall,
        "natural_mode1_cos": nat,
        "plain_mode1_cos": plain,
        "scramble_vs_mode1_gold": scr,
        "scramble_vs_f0": scr_f0,
        "wrong_recompute_cos": wrong,
        "weak_mode1_cos": weak,
        "checks": {
            "still_unlocks": still_unlocks,
            "uses_z": uses_z,
            "wrong_recompute_fails": wrong_fails,
            "weak_mode1_ok": weak_ok,
        },
        "next": (
            "If VERIFIED: Loop8 MoE/mode-head efficiency + lower flip_p. "
            "If SPURIOUS: force architecture to gate on z."
        ),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"title": "Loop7 adversarial forced-flip", "verdict": verd, "runs": runs,
                               "config": vars(args), "elapsed": time.time() - t0}, indent=2, default=str))
    print("\n=== LOOP7 ===")
    print(json.dumps(verd, indent=2))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
