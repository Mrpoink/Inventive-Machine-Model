#!/usr/bin/env python3
"""
Loop 5b — Hard two-mode invent: never train on mode-1 states.

Train only clear mode-0 (zmean < -thr).
Eval on clear mode-1 (zmean > +thr).

Idea-noise on z can flip mode-0 → mode-1 during training; recompute y'=f(x')
exposes f_1. Plain never sees f_1 → should fail mode-1 eval.

Adversarial:
  - shuffle dead
  - noise_z beats plain on mode-1
  - noise_c (context only) does NOT unlock mode-1
  - beats always-f0 oracle on mode-1
  - ceiling (train both modes) upper bound
  - n_held large
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from experiment_controlled_emb_loop5_twomode import (
    Middle,
    apply_f,
    eval_pack,
    make_world,
    mode_of,
    sample_states,
    train,
)


def main():
    ap = argparse.ArgumentParser()
    root = Path(__file__).resolve().parents[1]
    ap.add_argument("--n-seeds", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=35)
    ap.add_argument("--n", type=int, default=16000)
    ap.add_argument("--d", type=int, default=32)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument(
        "--out",
        default=str(root / "public" / "data" / "experiment_controlled_emb_loop5b_mode_holdout.json"),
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
        # train ONLY mode0
        x_tr = x_all[mode0]
        assert len(x_tr) > 500, len(x_tr)

        conditions = {}

        def run(name, nz, nc, shuffle, train_x):
            torch.manual_seed(seed + 17)
            mid = Middle(args.d).to(device)
            train(
                mid, train_x, w0, w1, args.k, args.epochs, seed, device,
                noise_z=nz, noise_c=nc, max_noise_frac=0.5, shuffle_y=shuffle,
            )
            mid.eval()
            with torch.no_grad():
                pred = mid(torch.tensor(x_all, device=device)).cpu().numpy()
            m1 = eval_pack(pred, x_all, y_all, w0, w1, args.k, mode1)["held"]
            m0 = eval_pack(pred, x_all, y_all, w0, w1, args.k, mode0)["held"]
            conditions[name] = {"mode1": m1, "mode0": m0}
            print(
                f"  {name}: m1_cos={m1['cos_c']:.3f} m1_mode={m1['mode_match']:.3f} "
                f"a0={m1['always0']:.3f} a1={m1['always1']:.3f} "
                f"m0_cos={m0['cos_c']:.3f} n1={m1['n']}",
                flush=True,
            )

        run("plain", 0.0, 0.0, False, x_tr)
        # stronger z noise to flip into mode1 during train
        run("noise_z_flip", 0.9, 0.0, False, x_tr)
        run("noise_z_med", 0.5, 0.0, False, x_tr)
        run("noise_c_only", 0.0, 0.35, False, x_tr)
        run("noise_both", 0.7, 0.2, False, x_tr)
        run("shuffle_z", 0.9, 0.0, True, x_tr)
        # ceiling: both modes
        run("ceiling", 0.5, 0.0, False, x_all)

        runs.append(
            {
                "seed": seed,
                "n_train_m0": int(mode0.sum()),
                "n_eval_m1": int(mode1.sum()),
                "conditions": conditions,
            }
        )

    def mean(cond, split, key):
        xs = []
        for r in runs:
            v = r["conditions"][cond][split][key]
            if isinstance(v, (int, float)) and v == v:
                xs.append(float(v))
        return float(np.mean(xs)) if xs else float("nan")

    plain = mean("plain", "mode1", "cos_c")
    zf = mean("noise_z_flip", "mode1", "cos_c")
    zm = mean("noise_z_med", "mode1", "cos_c")
    c_only = mean("noise_c_only", "mode1", "cos_c")
    both = mean("noise_both", "mode1", "cos_c")
    shuf = mean("shuffle_z", "mode1", "cos_c")
    ceil = mean("ceiling", "mode1", "cos_c")
    always0 = mean("noise_z_flip", "mode1", "always0")
    always1 = mean("noise_z_flip", "mode1", "always1")
    plain_mode = mean("plain", "mode1", "mode_match")
    zf_mode = mean("noise_z_flip", "mode1", "mode_match")
    c_mode = mean("noise_c_only", "mode1", "mode_match")
    meanb = mean("noise_z_flip", "mode1", "mean")
    n1 = mean("noise_z_flip", "mode1", "n")

    best_name, best = max(
        [("noise_z_flip", zf), ("noise_z_med", zm), ("noise_both", both), ("plain", plain)],
        key=lambda t: t[1],
    )
    shuffle_dead = shuf <= meanb + 0.08
    # plain should be near always0 (wrong mode) if holdout works
    plain_near_f0 = abs(plain - always0) <= 0.08 or plain <= always0 + 0.05
    unlock = best >= plain + 0.05 and best_name != "plain"
    feature = best >= c_only + 0.05
    beats_wrong_oracle = best >= always0 + 0.05
    toward_right = best >= (always0 + always1) / 2  # closer to mid/right than pure wrong

    if n1 < 200:
        overall = "INVALID_SMALL"
    elif not shuffle_dead:
        overall = "INVALID_SHUFFLE"
    elif not plain_near_f0 and plain >= always1 - 0.05:
        overall = "INVALID_PLAIN_ALREADY_HAS_M1"  # holdout leak / too easy
    elif unlock and feature and beats_wrong_oracle:
        overall = "MODE_HOLDOUT_NOISE_PASS"
    elif unlock and feature:
        overall = "MODE_HOLDOUT_NOISE_PARTIAL"
    else:
        overall = "MODE_HOLDOUT_NOISE_FAIL"

    if overall.endswith("PASS") and best <= always1 + 0.02 and always1 > always0 + 0.2:
        # if we match always1 exactly might still be OK invent — that's the goal
        pass
    if overall.endswith("PASS") and best <= always0 + 0.02:
        overall = "MODE_HOLDOUT_INFLATED"
        retract = "still ≈ always-f0"
    else:
        retract = None

    verd = {
        "overall": overall,
        "retract": retract,
        "mode1_cos": {
            "plain": plain,
            "noise_z_flip": zf,
            "noise_z_med": zm,
            "noise_c_only": c_only,
            "noise_both": both,
            "shuffle": shuf,
            "ceiling": ceil,
            "always_f0": always0,
            "always_f1": always1,
        },
        "mode1_mode_match": {"plain": plain_mode, "noise_z_flip": zf_mode, "noise_c_only": c_mode},
        "best": best_name,
        "adversarial": {
            "n_mode1": n1,
            "shuffle_dead": shuffle_dead,
            "plain_near_always_f0": plain_near_f0,
            "z_noise_unlocks": unlock,
            "feature_beats_context_noise": feature,
            "beats_wrong_mode_oracle": beats_wrong_oracle,
        },
        "note": (
            "Train only mode-0; eval mode-1. PASS = z-noise+recompute exposes f1 "
            "and beats plain/f0/context-noise under shuffle-dead."
        ),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(
            {"title": "Loop5b mode-1 holdout + z-noise invent", "verdict": verd, "runs": runs, "config": vars(args), "elapsed": time.time() - t0},
            indent=2,
            default=str,
        )
    )
    print("\n=== LOOP5B MODE HOLDOUT ===")
    print(json.dumps(verd, indent=2))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
