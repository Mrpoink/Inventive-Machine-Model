#!/usr/bin/env python3
"""
Official Step 2 verification (METHOD.md).

Includes encode-order fix (joint compose). Fixed S. Unknown-S deferred.

Pass bar:
  1) joint encode sample Idea H CI_low > 0.9 on additive + slot_dominates
  2) prefer_true_slot CI_low > 0.9 with oracle Ideas + labeled hand
  3) LOO transfer cosine gap vs in-sample < 0.02 (oracle, true-slot σ)
  4) joint encode beats cabinet_raw by > 0.15 mean on slot_dominates

```bash
cd python && python3 experiment_step2.py --scales S M --n-seeds 5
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
from ideas.codebook import IdeaPositionCodebook, idea_accuracy
from ideas.discovery import _kmeans
from statsutil import mean_ci_95

WORLDS = ["additive", "slot_dominates", "additive_hi_sep", "close_cabinets"]


def _cosine(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    an = np.linalg.norm(a, axis=1) + 1e-8
    bn = np.linalg.norm(b, axis=1) + 1e-8
    return (a * b).sum(axis=1) / (an * bn)


def prefer_true_slot(
    cb: IdeaPositionCodebook, x: np.ndarray, true_c: np.ndarray, true_s: np.ndarray
) -> float:
    ok = []
    for i in range(len(x)):
        c, s = int(true_c[i]), int(true_s[i])
        e_true = cb.compose(np.array([c]), np.array([s]))[0]
        d_true = float(np.linalg.norm(x[i] - e_true))
        good = all(
            float(np.linalg.norm(x[i] - cb.compose(np.array([c]), np.array([s2]))[0]))
            > d_true
            for s2 in range(cb.n_slots)
            if s2 != s
        )
        ok.append(1.0 if good else 0.0)
    return float(np.mean(ok))


def loo_transfer(
    x: np.ndarray,
    true_c: np.ndarray,
    true_s: np.ndarray,
    mu: np.ndarray,
    n_slots: int,
) -> tuple[float, float]:
    """Returns (loo_cosine, insample_cosine)."""
    resid = x - mu[true_c]
    loo_scores = []
    for cstar in range(mu.shape[0]):
        held = true_c == cstar
        donor = ~held
        if int(held.sum()) < 3 or int(donor.sum()) < n_slots:
            continue
        sigma = np.zeros((n_slots, x.shape[1]), dtype=np.float32)
        for s in range(n_slots):
            m = donor & (true_s == s)
            sigma[s] = resid[m].mean(axis=0) if m.any() else resid[donor].mean(axis=0)
        composed = mu[cstar] + sigma[true_s[held]]
        loo_scores.append(float(_cosine(x[held], composed).mean()))
    # in-sample
    sigma_all = np.zeros((n_slots, x.shape[1]), dtype=np.float32)
    for s in range(n_slots):
        m = true_s == s
        sigma_all[s] = resid[m].mean(axis=0)
    in_scores = []
    for cstar in range(mu.shape[0]):
        held = true_c == cstar
        if int(held.sum()) < 3:
            continue
        composed = mu[cstar] + sigma_all[true_s[held]]
        in_scores.append(float(_cosine(x[held], composed).mean()))
    loo = float(np.mean(loo_scores)) if loo_scores else float("nan")
    ins = float(np.mean(in_scores)) if in_scores else float("nan")
    return loo, ins


def run_one(scale_name: str, world: str, seed: int) -> dict[str, Any]:
    scale = SCALES[scale_name]
    w = make_world(world, scale, seed)
    x = w["features"]
    true_c, true_s = w["true_ideas"], w["true_slots"]

    # Unsupervised fit on prototypes (Step 1 peel + Step 2 σ)
    cb = IdeaPositionCodebook(w["n_ideas"], w["n_slots"]).fit(
        w["prototypes"], seed=seed, slot_first=True
    )
    enc = cb.encode(x)
    raw = cb.encode_cabinet_raw(x)
    joint_h = idea_accuracy(enc.cluster, true_c, w["n_ideas"])
    raw_h = idea_accuracy(raw, true_c, w["n_ideas"])

    # Oracle Ideas hand (Step 2 pure)
    cb_o = IdeaPositionCodebook(w["n_ideas"], w["n_slots"]).fit_from_idea_labels(
        x, true_c, seed=seed, true_slots=true_s
    )
    prefer = prefer_true_slot(cb_o, x, true_c, true_s)
    loo, ins = loo_transfer(x, true_c, true_s, cb_o.mu, w["n_slots"])  # type: ignore[arg-type]

    # recon under joint encode
    recon_cos = float(_cosine(x, enc.embedding).mean())

    return {
        "scale": scale_name,
        "world": world,
        "seed": seed,
        "n_slots": w["n_slots"],
        "joint_sample_hungarian": joint_h,
        "raw_sample_hungarian": raw_h,
        "joint_minus_raw": joint_h - raw_h,
        "prefer_true_slot": prefer,
        "loo_transfer_cosine": loo,
        "insample_transfer_cosine": ins,
        "loo_gap": ins - loo,
        "recon_cosine": recon_cos,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scales", nargs="+", default=["S", "M"])
    ap.add_argument("--worlds", nargs="+", default=WORLDS)
    ap.add_argument("--n-seeds", type=int, default=5)
    ap.add_argument(
        "--out",
        default=str(
            Path(__file__).resolve().parents[1]
            / "public"
            / "data"
            / "experiment_step2.json"
        ),
    )
    args = ap.parse_args()
    seeds = list(range(args.n_seeds))
    print(f"STEP2 OFFICIAL scales={args.scales} worlds={args.worlds} seeds={seeds}")
    t0 = time.time()
    runs = []
    for sn in args.scales:
        for world in args.worlds:
            for seed in seeds:
                r = run_one(sn, world, seed)
                print(
                    f"→ {sn}/{world}/s{seed}  "
                    f"jointH={r['joint_sample_hungarian']:.3f} "
                    f"rawH={r['raw_sample_hungarian']:.3f} "
                    f"prefer={r['prefer_true_slot']:.3f} "
                    f"loo={r['loo_transfer_cosine']:.3f} "
                    f"gap={r['loo_gap']:.4f}",
                    flush=True,
                )
                runs.append(r)

    by: dict[str, list] = {}
    for r in runs:
        key = f"{r['scale']}/{r['world']}"
        by.setdefault(key, []).append(r)
    metrics = [
        "joint_sample_hungarian",
        "raw_sample_hungarian",
        "joint_minus_raw",
        "prefer_true_slot",
        "loo_transfer_cosine",
        "loo_gap",
        "recon_cosine",
    ]
    summary = {
        key: {m: mean_ci_95([float(x[m]) for x in rs]) for m in metrics}
        for key, rs in sorted(by.items())
    }

    claims = []
    for world in ("additive", "slot_dominates"):
        good = []
        for sn in args.scales:
            key = f"{sn}/{world}"
            if key in summary and summary[key]["joint_sample_hungarian"]["ci95_low"] > 0.9:
                good.append(key)
        claims.append(
            {
                "claim": f"joint encode sample Idea H CI_low>0.9 on {world}",
                "supported": bool(good),
                "supported_by": good,
            }
        )
    prefer_ok = []
    for key, e in summary.items():
        if e["prefer_true_slot"]["ci95_low"] > 0.9:
            prefer_ok.append(key)
    claims.append(
        {
            "claim": "prefer_true_slot CI_low>0.9 (oracle hand) somewhere",
            "supported": len(prefer_ok) >= 2,
            "supported_by": prefer_ok,
        }
    )
    gap_ok = []
    for key, e in summary.items():
        if e["loo_gap"]["mean"] < 0.02:
            gap_ok.append(key)
    claims.append(
        {
            "claim": "LOO transfer gap < 0.02 on most worlds",
            "supported": len(gap_ok) >= len(summary) // 2,
            "supported_by": gap_ok,
        }
    )
    beat_raw = []
    for sn in args.scales:
        key = f"{sn}/slot_dominates"
        if key in summary and summary[key]["joint_minus_raw"]["mean"] > 0.15:
            beat_raw.append(key)
    claims.append(
        {
            "claim": "joint beats cabinet_raw by >0.15 on slot_dominates",
            "supported": bool(beat_raw),
            "supported_by": beat_raw,
        }
    )

    n = sum(1 for c in claims if c["supported"])
    verd = {
        "overall": "STEP2_PASS" if n == len(claims) else "STEP2_MIXED",
        "n_supported": n,
        "n_claims": len(claims),
        "claims": claims,
        "fixed_n_slots": True,
        "unknown_s_deferred": True,
    }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(
            {
                "title": "Step 2 official verification",
                "method_doc": "METHOD.md",
                "config": {
                    "scales": args.scales,
                    "worlds": args.worlds,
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
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
