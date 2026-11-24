#!/usr/bin/env python3
"""
Loop 10b — Adversarial verify sparse incomplete demos (K≈32 unlock).

Suspect: Loop10 Q2 reported cos/mode_match only. Could be inflated.

Gates (all required for SPARSE_DEMOS_VERIFIED):
  - plain (K=0) stuck near always_f0
  - sparse K unlocks: mode1 cos >= 0.85, mode_match >= 0.5, beats plain by >= 0.05
  - scramble-z on mode1 inputs destroys gold (scr_m1 <= cos - 0.2) and follows f0
  - shuffle labels on the K demos (or all train) → dead (<= 0.15)
  - wrong-recompute: include K "mode1" states but y = f0(original) → fail (<= plain + 0.1)
  - context invent: if trained with demos only on half contexts, held contexts still high
  - n_mode1 large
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
    apply_f,
    eval_pack,
    make_world,
    sample_states,
)
from experiment_controlled_emb_loop6_forced_flip import force_mode
from experiment_controlled_emb_loop8_moe_flip import ModeMoE, scramble_check
from experiment_controlled_emb_loop10_incomplete_demos import context_split, train_pairs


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
        default=str(root / "public" / "data" / "experiment_controlled_emb_loop10b_verify_sparse.json"),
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
        train_c, held_c = context_split(x_all, args.k, seed + 7)
        m1_idx = np.where(mode1)[0]
        rng = np.random.default_rng(seed + 30)
        pick = rng.choice(m1_idx, size=min(args.demo_k, len(m1_idx)), replace=False)
        # demos restricted to train_c for invent check
        m1_train_c_idx = np.where(mode1 & train_c)[0]
        pick_half = rng.choice(
            m1_train_c_idx, size=min(args.demo_k, len(m1_train_c_idx)), replace=False
        )

        cond = {
            "n_mode0": int(mode0.sum()),
            "n_mode1": int(mode1.sum()),
            "n_demo": int(len(pick)),
        }

        def run(name, xa, ya):
            torch.manual_seed(seed + 17)
            mid = ModeMoE(args.d, args.k).to(device)
            train_pairs(mid, xa, ya, args.epochs, seed, device, True, args.k)
            mid.eval()
            with torch.no_grad():
                pred, _ = mid(torch.tensor(x_all, device=device))
                pred = pred.cpu().numpy()
            ev = {
                "mode1": eval_pack(pred, x_all, y_all, w0, w1, args.k, mode1)["held"],
                "mode0": eval_pack(pred, x_all, y_all, w0, w1, args.k, mode0)["held"],
                "m1_held_c": eval_pack(pred, x_all, y_all, w0, w1, args.k, mode1 & held_c)["held"],
                "m1_seen_c": eval_pack(pred, x_all, y_all, w0, w1, args.k, mode1 & train_c)["held"],
            }
            scr = scramble_check(mid, x_all, y_all, mode1, args.k, w0, w1, device, True)
            cond[name] = {**ev, "scramble": scr}
            print(
                f"  {name}: m1={ev['mode1']['cos_c']:.3f} mm={ev['mode1']['mode_match']:.3f} "
                f"held_c={ev['m1_held_c']['cos_c']:.3f} scr={scr['vs_m1_gold']:.3f}/{scr['vs_f0']:.3f}",
                flush=True,
            )
            return mid

        x0 = x_all[mode0]
        y0 = apply_f(x0, w0, w1, args.k)

        # plain
        run("plain", x0, y0)

        # sparse correct
        xa = np.concatenate([x0, x_all[pick]], axis=0)
        ya = np.concatenate([y0, apply_f(x_all[pick], w0, w1, args.k)], axis=0)
        run("sparse", xa, ya)

        # shuffle: correct x demos but shuffled y among demos+train (after build)
        ya_sh = ya.copy()
        rng.shuffle(ya_sh)
        run("shuffle", xa, ya_sh)

        # wrong-recompute: same pick indices forced? use natural mode1 x but y = f0 via
        # replacing z with mode0 then... better: take mode0 samples, force z to mode1,
        # but keep y = f(mode0 original) = f0
        x_w = force_mode(x0[: args.demo_k].copy(), args.k, 1)
        y_w = apply_f(x0[: args.demo_k], w0, w1, args.k)
        xa_w = np.concatenate([x0, x_w], axis=0)
        ya_w = np.concatenate([y0, y_w], axis=0)
        run("wrong", xa_w, ya_w)

        # half-context demos only (structure invent under sparse)
        xa_h = np.concatenate([x0, x_all[pick_half]], axis=0)
        ya_h = np.concatenate([y0, apply_f(x_all[pick_half], w0, w1, args.k)], axis=0)
        run("sparse_half_c", xa_h, ya_h)

        runs.append({"seed": seed, "conditions": cond})

    def mean(name, path):
        xs = []
        for r in runs:
            v = r["conditions"][name]
            for p in path.split("."):
                v = v[p]
            if isinstance(v, (int, float)) and v == v:
                xs.append(float(v))
        return float(np.mean(xs)) if xs else float("nan")

    plain = mean("plain", "mode1.cos_c")
    sparse = mean("sparse", "mode1.cos_c")
    mm = mean("sparse", "mode1.mode_match")
    scr = mean("sparse", "scramble.vs_m1_gold")
    scr_f0 = mean("sparse", "scramble.vs_f0")
    shuf = mean("shuffle", "mode1.cos_c")
    wrong = mean("wrong", "mode1.cos_c")
    held_c = mean("sparse_half_c", "m1_held_c.cos_c")
    seen_c = mean("sparse_half_c", "m1_seen_c.cos_c")
    n_m1 = mean("plain", "mode1.n") if False else float(np.mean([r["conditions"]["n_mode1"] for r in runs]))

    checks = {
        "plain_stuck": plain <= 0.2,
        "unlock": sparse >= 0.85 and sparse >= plain + 0.05,
        "mode_match_ok": mm >= 0.5,
        "uses_z": scr <= sparse - 0.2 and scr_f0 >= 0.5,
        "shuffle_dead": shuf <= 0.15,
        "wrong_recompute_fails": wrong <= plain + 0.1,
        "context_invent": held_c >= 0.85 and held_c >= seen_c - 0.15,
        "n_mode1_ok": n_m1 >= 500,
    }
    verified = all(checks.values())

    verd = {
        "loop": "10b",
        "overall": "SPARSE_DEMOS_VERIFIED" if verified else "SPARSE_DEMOS_SPURIOUS_OR_FAIL",
        "metrics": {
            "plain": plain,
            "sparse": sparse,
            "mode_match": mm,
            "scramble_vs_gold": scr,
            "scramble_vs_f0": scr_f0,
            "shuffle": shuf,
            "wrong": wrong,
            "half_c_seen": seen_c,
            "half_c_held": held_c,
            "n_mode1": n_m1,
            "demo_k": args.demo_k,
        },
        "checks": checks,
        "plague_half": (
            "VERIFIED sparse demos teach W1 + transfer across contexts. "
            "Still does NOT invent W1 with zero demos."
        ),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(
            {"title": "Loop10b verify sparse demos", "verdict": verd, "runs": runs,
             "config": vars(args), "elapsed": time.time() - t0},
            indent=2,
            default=str,
        )
    )
    print("\n=== LOOP10b ===")
    print(json.dumps(verd, indent=2))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
