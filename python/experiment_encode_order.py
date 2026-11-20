#!/usr/bin/env python3
"""
Test: fit-time peel vs encode-time peel for noisy sample Idea assignment.

Fit μ,σ with alt_slot_first on prototypes (catalog).
Assign noisy samples three ways:
  1) cabinet_raw   — nearest μ on raw x          (current weak path)
  2) drawer_then_cabinet — nearest σ on raw x, subtract, then nearest μ
  3) cabinet_then_drawer — nearest μ on raw x, residual→σ (idea-first encode)

```bash
cd python && python3 experiment_encode_order.py --scales S M --n-seeds 5
```
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from experiment_ideas import SCALES, make_world
from ideas.discovery import _alt_minimize, _kmeans, hungarian_accuracy
from statsutil import mean_ci_95

WORLDS = ["blobs", "additive", "slot_dominates", "close_cabinets", "heavy_noise"]


def fit_slot_first(
    proto: np.ndarray, n_ideas: int, n_slots: int, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    mu, lab = _alt_minimize(proto, n_ideas, n_slots, seed=seed, slot_first=True)
    resid = proto - mu[lab]
    if float((resid ** 2).sum()) < 1e-10:
        sigma = np.zeros((n_slots, proto.shape[1]), dtype=np.float32)
    else:
        sigma, _ = _kmeans(resid, n_slots, seed=seed + 11)
    # refresh μ from proto under labels
    for j in range(n_ideas):
        m = lab == j
        if m.any():
            mu[j] = proto[m].mean(axis=0)
    return mu.astype(np.float32), sigma.astype(np.float32)


def assign_cabinet_raw(x: np.ndarray, mu: np.ndarray) -> np.ndarray:
    d2 = ((x[:, None, :] - mu[None, :, :]) ** 2).sum(axis=2)
    return d2.argmin(axis=1).astype(np.int64)


def assign_drawer_then_cabinet(
    x: np.ndarray, mu: np.ndarray, sigma: np.ndarray
) -> np.ndarray:
    # loud factor first: which drawer sticker?
    r2 = ((x[:, None, :] - sigma[None, :, :]) ** 2).sum(axis=2)
    # Better: residual to... actually for additive x≈μ+σ, nearest σ alone is wrong
    # if μ not zero. Use: for each candidate s, debiased = x - σ_s, then best (c,s)
    # Joint argmin_{c,s} ||x - μ_c - σ_s|| is the correct encode; drawer-then-cabinet
    # approximates by picking s that minimizes min_c ||x - μ_c - σ_s|| then c.
    n_slots = sigma.shape[0]
    best_s = np.zeros(len(x), dtype=np.int64)
    best_cost = np.full(len(x), np.inf)
    for s in range(n_slots):
        deb = x - sigma[s]
        d2 = ((deb[:, None, :] - mu[None, :, :]) ** 2).sum(axis=2)
        cost = d2.min(axis=1)
        better = cost < best_cost
        best_cost[better] = cost[better]
        best_s[better] = s
    deb = x - sigma[best_s]
    d2 = ((deb[:, None, :] - mu[None, :, :]) ** 2).sum(axis=2)
    return d2.argmin(axis=1).astype(np.int64)


def assign_cabinet_then_drawer(
    x: np.ndarray, mu: np.ndarray, sigma: np.ndarray
) -> np.ndarray:
    c = assign_cabinet_raw(x, mu)
    # (drawer unused for Idea id — this is the weak Idea path)
    return c


def assign_joint(x: np.ndarray, mu: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    """Exact additive encode: argmin_{c,s} ||x - μ_c - σ_s||, return c."""
    n_c, n_s = mu.shape[0], sigma.shape[0]
    best_c = np.zeros(len(x), dtype=np.int64)
    best_cost = np.full(len(x), np.inf)
    for c in range(n_c):
        for s in range(n_s):
            recon = mu[c] + sigma[s]
            cost = ((x - recon) ** 2).sum(axis=1)
            better = cost < best_cost
            best_cost[better] = cost[better]
            best_c[better] = c
    return best_c


ASSIGNERS = [
    "cabinet_raw",
    "drawer_then_cabinet",
    "cabinet_then_drawer",
    "joint_compose",
]


def run_one(scale_name: str, world: str, assigner: str, seed: int) -> dict[str, Any]:
    scale = SCALES[scale_name]
    w = make_world(world, scale, seed)
    mu, sigma = fit_slot_first(
        w["prototypes"], w["n_ideas"], w["n_slots"], seed
    )
    # proto recovery sanity
    proto_lab = assign_joint(w["prototypes"], mu, sigma)
    proto_h = hungarian_accuracy(proto_lab, w["proto_true"], w["n_ideas"])

    x = w["features"]
    true = w["true_ideas"]
    if assigner == "cabinet_raw":
        pred = assign_cabinet_raw(x, mu)
    elif assigner == "drawer_then_cabinet":
        pred = assign_drawer_then_cabinet(x, mu, sigma)
    elif assigner == "cabinet_then_drawer":
        pred = assign_cabinet_then_drawer(x, mu, sigma)
    elif assigner == "joint_compose":
        pred = assign_joint(x, mu, sigma)
    else:
        raise ValueError(assigner)

    return {
        "scale": scale_name,
        "world": world,
        "assigner": assigner,
        "seed": seed,
        "proto_hungarian": proto_h,
        "sample_hungarian": hungarian_accuracy(pred, true, w["n_ideas"]),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scales", nargs="+", default=["S", "M"])
    ap.add_argument("--worlds", nargs="+", default=WORLDS)
    ap.add_argument("--assigners", nargs="+", default=ASSIGNERS)
    ap.add_argument("--n-seeds", type=int, default=5)
    ap.add_argument(
        "--out",
        default=str(
            Path(__file__).resolve().parents[1]
            / "public"
            / "data"
            / "experiment_encode_order.json"
        ),
    )
    args = ap.parse_args()
    seeds = list(range(args.n_seeds))
    print(
        f"ENCODE ORDER TEST scales={args.scales} worlds={args.worlds} "
        f"assigners={args.assigners}"
    )
    t0 = time.time()
    runs = []
    for sn in args.scales:
        for world in args.worlds:
            for assigner in args.assigners:
                for seed in seeds:
                    r = run_one(sn, world, assigner, seed)
                    print(
                        f"→ {sn}/{world}/{assigner}/s{seed}  "
                        f"sample_H={r['sample_hungarian']:.3f} "
                        f"proto_H={r['proto_hungarian']:.3f}",
                        flush=True,
                    )
                    runs.append(r)

    by: dict[str, list] = {}
    for r in runs:
        key = f"{r['scale']}/{r['world']}/{r['assigner']}"
        by.setdefault(key, []).append(r)
    summary = {
        key: {
            "sample_hungarian": mean_ci_95([float(x["sample_hungarian"]) for x in rs]),
            "proto_hungarian": mean_ci_95([float(x["proto_hungarian"]) for x in rs]),
        }
        for key, rs in sorted(by.items())
    }

    claims = []
    for sn in args.scales:
        key_raw = f"{sn}/slot_dominates/cabinet_raw"
        key_dtc = f"{sn}/slot_dominates/drawer_then_cabinet"
        key_j = f"{sn}/slot_dominates/joint_compose"
        if key_raw in summary and key_dtc in summary:
            delta = (
                summary[key_dtc]["sample_hungarian"]["mean"]
                - summary[key_raw]["sample_hungarian"]["mean"]
            )
            claims.append(
                {
                    "claim": f"{sn}: drawer_then_cabinet beats cabinet_raw by >0.15 on slot_dominates",
                    "supported": delta > 0.15,
                    "delta": delta,
                    "raw": summary[key_raw]["sample_hungarian"]["mean"],
                    "dtc": summary[key_dtc]["sample_hungarian"]["mean"],
                }
            )
        if key_raw in summary and key_j in summary:
            delta = (
                summary[key_j]["sample_hungarian"]["mean"]
                - summary[key_raw]["sample_hungarian"]["mean"]
            )
            claims.append(
                {
                    "claim": f"{sn}: joint_compose beats cabinet_raw by >0.15 on slot_dominates",
                    "supported": delta > 0.15,
                    "delta": delta,
                    "raw": summary[key_raw]["sample_hungarian"]["mean"],
                    "joint": summary[key_j]["sample_hungarian"]["mean"],
                }
            )

    n = sum(1 for c in claims if c["supported"])
    verd = {
        "overall": "ENCODE_ORDER_FIXES_SAMPLES" if n >= 2 else "ENCODE_ORDER_MIXED",
        "n_supported": n,
        "n_claims": len(claims),
        "claims": claims,
    }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(
            {
                "title": "Encode-time peel order on noisy samples",
                "config": {
                    "scales": args.scales,
                    "worlds": args.worlds,
                    "assigners": args.assigners,
                    "seeds": seeds,
                },
                "runs": runs,
                "summary": summary,
                "verdict": verd,
                "elapsed_seconds": time.time() - t0,
            },
            indent=2,
        )
    )
    print("\n=== VERDICT ===")
    print(json.dumps(verd, indent=2))
    print("\n=== sample_H means ===")
    for key, e in summary.items():
        print(
            f"{key:48s} sample={e['sample_hungarian']['mean']:.3f} "
            f"[{e['sample_hungarian']['ci95_low']:.3f},{e['sample_hungarian']['ci95_high']:.3f}]"
        )
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
