#!/usr/bin/env python3
"""
Focused Step-1 test: peel methods for Idea clustering + cluster differentiation.

Methods: kmeans | alt_minimize | alt_slot_first | auto_peel
  auto_peel = run idea-first and slot-first; keep lower additive recon error.

Differentiation score:
  sep = mean_inter_centroid_dist / (mean_intra_cluster_dist + eps)
  Higher = cabinets more distinct after the method's embedding view.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from experiment_ideas import SCALES, make_world
from ideas.discovery import (
    _alt_minimize,
    _kmeans,
    adjusted_rand_index,
    hungarian_accuracy,
)
from statsutil import mean_ci_95

WORLDS = ["blobs", "additive", "slot_dominates", "close_cabinets", "heavy_noise"]
METHODS = ["kmeans", "alt_minimize", "alt_slot_first", "auto_peel"]


def _recon_additive(
    x: np.ndarray, mu: np.ndarray, labels: np.ndarray, n_slots: int, seed: int
) -> float:
    resid = x - mu[labels]
    if float((resid ** 2).sum()) < 1e-10:
        return float(((x - mu[labels]) ** 2).mean())
    sigma, slot_lab = _kmeans(resid, n_slots, seed=seed)
    recon = mu[labels] + sigma[slot_lab]
    return float(((x - recon) ** 2).mean())


def _fit(
    method: str, x: np.ndarray, n_ideas: int, n_slots: int, seed: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Returns labels, centroids, view_x (space used for differentiation)."""
    if method == "kmeans":
        mu, lab = _kmeans(x, n_ideas, seed=seed)
        return lab, mu, x
    if method == "alt_minimize":
        mu, lab = _alt_minimize(x, n_ideas, n_slots, seed=seed, slot_first=False)
        # differentiation on debiased view
        resid = x - mu[lab]
        sigma, slot_lab = _kmeans(resid, n_slots, seed=seed + 99)
        view = x - sigma[slot_lab]
        return lab, mu, view
    if method == "alt_slot_first":
        mu, lab = _alt_minimize(x, n_ideas, n_slots, seed=seed, slot_first=True)
        resid = x - mu[lab]
        sigma, slot_lab = _kmeans(resid, n_slots, seed=seed + 99)
        view = x - sigma[slot_lab]
        return lab, mu, view
    if method == "auto_peel":
        cands = []
        for slot_first in (False, True):
            mu, lab = _alt_minimize(
                x, n_ideas, n_slots, seed=seed, slot_first=slot_first
            )
            err = _recon_additive(x, mu, lab, n_slots, seed=seed + 7)
            cands.append((err, mu, lab, slot_first))
        err, mu, lab, sf = min(cands, key=lambda t: t[0])
        resid = x - mu[lab]
        if float((resid ** 2).sum()) > 1e-10:
            sigma, slot_lab = _kmeans(resid, n_slots, seed=seed + 99)
            view = x - sigma[slot_lab]
        else:
            view = x
        return lab, mu, view
    raise ValueError(method)


def differentiation(view: np.ndarray, labels: np.ndarray, mu: np.ndarray) -> dict[str, float]:
    """How distinct are the recovered Idea clumps in `view`?"""
    k = mu.shape[0]
    intra = []
    for j in range(k):
        m = labels == j
        if int(m.sum()) < 2:
            continue
        intra.append(float(np.linalg.norm(view[m] - mu[j], axis=1).mean()))
    mean_intra = float(np.mean(intra)) if intra else float("nan")
    inter = []
    for a in range(k):
        for b in range(a + 1, k):
            inter.append(float(np.linalg.norm(mu[a] - mu[b])))
    mean_inter = float(np.mean(inter)) if inter else float("nan")
    sep = mean_inter / (mean_intra + 1e-8) if mean_intra == mean_intra else float("nan")
    return {
        "mean_intra": mean_intra,
        "mean_inter": mean_inter,
        "sep_ratio": sep,
    }


def run_one(scale_name: str, world: str, method: str, seed: int) -> dict[str, Any]:
    scale = SCALES[scale_name]
    w = make_world(world, scale, seed)
    x = w["prototypes"]
    true = w["proto_true"]
    lab, mu, view = _fit(method, x, w["n_ideas"], w["n_slots"], seed)
    # map centroids into view space for fair sep
    mu_view = np.zeros_like(mu)
    for j in range(w["n_ideas"]):
        m = lab == j
        mu_view[j] = view[m].mean(axis=0) if m.any() else mu[j]
    diff = differentiation(view, lab, mu_view)
    return {
        "scale": scale_name,
        "world": world,
        "method": method,
        "seed": seed,
        "hungarian": hungarian_accuracy(lab, true, w["n_ideas"]),
        "ari": adjusted_rand_index(lab, true),
        **diff,
        "recon": _recon_additive(x, mu, lab, w["n_slots"], seed + 3),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scales", nargs="+", default=["S", "M"])
    ap.add_argument("--worlds", nargs="+", default=WORLDS)
    ap.add_argument("--methods", nargs="+", default=METHODS)
    ap.add_argument("--n-seeds", type=int, default=5)
    ap.add_argument(
        "--out",
        default=str(
            Path(__file__).resolve().parents[1]
            / "public"
            / "data"
            / "experiment_ideas_peel.json"
        ),
    )
    args = ap.parse_args()
    seeds = list(range(args.n_seeds))
    print(
        f"PEEL TEST scales={args.scales} worlds={args.worlds} "
        f"methods={args.methods} seeds={seeds}"
    )
    t0 = time.time()
    runs: list[dict[str, Any]] = []
    for sn in args.scales:
        for world in args.worlds:
            for method in args.methods:
                for seed in seeds:
                    r = run_one(sn, world, method, seed)
                    print(
                        f"→ {sn}/{world}/{method}/s{seed}  "
                        f"H={r['hungarian']:.3f} sep={r['sep_ratio']:.2f} "
                        f"intra={r['mean_intra']:.3f} inter={r['mean_inter']:.3f}",
                        flush=True,
                    )
                    runs.append(r)

    by: dict[str, list[dict[str, Any]]] = {}
    for r in runs:
        key = f"{r['scale']}/{r['world']}/{r['method']}"
        by.setdefault(key, []).append(r)
    summary = {}
    for key, rs in sorted(by.items()):
        summary[key] = {
            m: mean_ci_95([float(x[m]) for x in rs])
            for m in ("hungarian", "ari", "sep_ratio", "mean_intra", "mean_inter", "recon")
        }

    # claims
    claims = []
    for world, method, thr in (
        ("slot_dominates", "alt_slot_first", 0.9),
        ("slot_dominates", "auto_peel", 0.9),
        ("close_cabinets", "alt_minimize", 0.9),
        ("close_cabinets", "auto_peel", 0.85),
        ("blobs", "auto_peel", 0.95),
    ):
        good = []
        for sn in args.scales:
            key = f"{sn}/{world}/{method}"
            if key in summary and summary[key]["hungarian"]["ci95_low"] > thr:
                good.append(key)
        claims.append(
            {
                "claim": f"{method} H CI_low>{thr} on {world}",
                "supported": bool(good),
                "supported_by": good,
            }
        )
    # differentiation: on slot_dominates, alt_slot_first sep >> kmeans sep
    sep_wins = []
    for sn in args.scales:
        k = f"{sn}/slot_dominates/kmeans"
        a = f"{sn}/slot_dominates/alt_slot_first"
        if k in summary and a in summary:
            if summary[a]["sep_ratio"]["mean"] > summary[k]["sep_ratio"]["mean"] + 0.5:
                sep_wins.append(
                    f"{sn}: {summary[a]['sep_ratio']['mean']:.2f} vs "
                    f"{summary[k]['sep_ratio']['mean']:.2f}"
                )
    claims.append(
        {
            "claim": "alt_slot_first raises sep_ratio vs kmeans on slot_dominates",
            "supported": bool(sep_wins),
            "supported_by": sep_wins,
        }
    )
    n = sum(1 for c in claims if c["supported"])
    verd = {
        "overall": "PEEL_CLUSTERING_PASS" if n >= 4 else "PEEL_CLUSTERING_MIXED",
        "n_supported": n,
        "n_claims": len(claims),
        "claims": claims,
    }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "title": "Peel methods — Idea clustering + differentiation",
        "metrics": {
            "hungarian": "Idea id recovery vs truth (perm-invariant)",
            "sep_ratio": "mean_inter_centroid / mean_intra (higher = more distinct Ideas)",
        },
        "config": {
            "scales": args.scales,
            "worlds": args.worlds,
            "methods": args.methods,
            "seeds": seeds,
        },
        "runs": runs,
        "summary": summary,
        "verdict": verd,
        "elapsed_seconds": time.time() - t0,
        "next_step": "Step 2 — shared position hand given Ideas (METHOD.md)",
    }
    out.write_text(json.dumps(payload, indent=2))
    print("\n=== VERDICT ===")
    print(json.dumps(verd, indent=2))
    print("\n=== H / sep means ===")
    for key, e in summary.items():
        if key.split("/")[-1] in METHODS:
            print(
                f"{key:40s} H={e['hungarian']['mean']:.3f}  "
                f"sep={e['sep_ratio']['mean']:.2f}"
            )
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
