#!/usr/bin/env python3
"""
Measure cross-Idea drawer transfer (fixed S). No new methods — diagnose only.

Protocol (leave-one-Idea-out):
  For each held-out Idea c*:
    1. Fit shared σ using ONLY other Ideas' residuals
    2. On points in c*, compose μ_{c*} + σ_s and score vs true x
  Compare to in-sample σ (fit using all Ideas, including c*).

Fixed drawer count S (= scale.n_slots). Unknown-S deferred.

```bash
cd python && python3 experiment_transfer.py --scales S M --n-seeds 5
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

WORLDS = ["additive", "additive_hi_sep", "slot_dominates", "close_cabinets"]
# How we get Idea ids on samples
IDEA_SOURCES = ["oracle", "auto_peel"]
# How we build σ from the donor Ideas
SIGMA_MODES = [
    "true_slot_means",  # average residual per true slot id (needs slot labels on donors)
    "kmeans_residuals",  # k-means donor residuals into S (no slot labels)
]


def _cosine(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    an = np.linalg.norm(a, axis=1) + 1e-8
    bn = np.linalg.norm(b, axis=1) + 1e-8
    return (a * b).sum(axis=1) / (an * bn)


def _auto_peel_proto_labels(
    proto: np.ndarray, n_ideas: int, n_slots: int, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    cands = []
    for slot_first in (False, True):
        mu, lab = _alt_minimize(
            proto, n_ideas, n_slots, seed=seed, slot_first=slot_first
        )
        resid = proto - mu[lab]
        if float((resid ** 2).sum()) < 1e-10:
            err = 0.0
        else:
            sigma, sl = _kmeans(resid, n_slots, seed=seed + 3)
            err = float(((proto - (mu[lab] + sigma[sl])) ** 2).mean())
        cands.append((err, lab, mu))
    _err, lab, mu = min(cands, key=lambda t: t[0])
    return lab, mu


def _idea_assignment(
    source: str, world: dict[str, Any], seed: int
) -> tuple[np.ndarray, np.ndarray, float]:
    """Returns (idea_labels on samples, mu [C,d], hungarian vs true)."""
    x = world["features"]
    true = world["true_ideas"]
    c, s = world["n_ideas"], world["n_slots"]
    if source == "oracle":
        mu = np.zeros((c, x.shape[1]), dtype=np.float32)
        for j in range(c):
            m = true == j
            mu[j] = x[m].mean(axis=0)
        return true.copy(), mu, 1.0
    lab_p, mu_p = _auto_peel_proto_labels(world["prototypes"], c, s, seed)
    # remap peel labels to truth via hungarian on prototypes for stable μ indexing
    # Use μ from samples under peel assignment
    d2 = ((x[:, None, :] - mu_p[None, :, :]) ** 2).sum(axis=2)
    lab = d2.argmin(axis=1).astype(np.int64)
    # rebuild μ from sample assignment
    mu = np.zeros((c, x.shape[1]), dtype=np.float32)
    for j in range(c):
        m = lab == j
        mu[j] = x[m].mean(axis=0) if m.any() else mu_p[j]
    return lab, mu, hungarian_accuracy(lab, true, c)


def _sigma_from_donors(
    resid: np.ndarray,
    donor_mask: np.ndarray,
    true_slots: np.ndarray,
    n_slots: int,
    mode: str,
    seed: int,
) -> np.ndarray:
    don = donor_mask
    if mode == "true_slot_means":
        sigma = np.zeros((n_slots, resid.shape[1]), dtype=np.float32)
        for s in range(n_slots):
            m = don & (true_slots == s)
            if m.any():
                sigma[s] = resid[m].mean(axis=0)
            else:
                sigma[s] = resid[don].mean(axis=0) if don.any() else 0.0
        return sigma
    if mode == "kmeans_residuals":
        sigma, _ = _kmeans(resid[don], n_slots, seed=seed)
        return sigma
    raise ValueError(mode)


def _score_transfer(
    x: np.ndarray,
    resid: np.ndarray,
    mu_c: np.ndarray,
    sigma: np.ndarray,
    true_slots_held: np.ndarray | None,
    mode: str,
) -> dict[str, float]:
    """Score held-out Idea points under transferred σ."""
    n_slots = sigma.shape[0]
    if mode == "true_slot_means":
        assert true_slots_held is not None
        slots = true_slots_held
    else:
        r2 = ((resid[:, None, :] - sigma[None, :, :]) ** 2).sum(axis=2)
        slots = r2.argmin(axis=1)
    composed = mu_c + sigma[slots]
    cos = _cosine(x, composed)
    # prefer assigned/true slot vs next slot
    wrong = (slots + 1) % n_slots
    wrong_e = mu_c + sigma[wrong]
    prefer = (_cosine(x, composed) > _cosine(x, wrong_e)).astype(np.float64)
    # vs cabinet-only baseline (no drawer)
    cab_only = np.repeat(mu_c[None, :], len(x), axis=0)
    cos_cab = _cosine(x, cab_only)
    return {
        "transfer_cosine": float(cos.mean()),
        "transfer_prefer": float(prefer.mean()),
        "cabinet_only_cosine": float(cos_cab.mean()),
        "transfer_minus_cabinet": float(cos.mean() - cos_cab.mean()),
    }


def leave_one_idea_out(
    x: np.ndarray,
    idea_lab: np.ndarray,
    mu: np.ndarray,
    true_slots: np.ndarray,
    n_slots: int,
    mode: str,
    seed: int,
) -> dict[str, float]:
    resid = x - mu[idea_lab]
    per = []
    for cstar in range(mu.shape[0]):
        held = idea_lab == cstar
        donor = ~held
        if int(held.sum()) < 3 or int(donor.sum()) < n_slots:
            continue
        sigma = _sigma_from_donors(resid, donor, true_slots, n_slots, mode, seed + cstar)
        sc = _score_transfer(
            x[held],
            resid[held],
            mu[cstar],
            sigma,
            true_slots[held] if mode == "true_slot_means" else None,
            mode,
        )
        per.append(sc)
    if not per:
        return {
            "transfer_cosine": float("nan"),
            "transfer_prefer": float("nan"),
            "cabinet_only_cosine": float("nan"),
            "transfer_minus_cabinet": float("nan"),
        }
    return {k: float(np.mean([p[k] for p in per])) for k in per[0]}


def in_sample_sigma(
    x: np.ndarray,
    idea_lab: np.ndarray,
    mu: np.ndarray,
    true_slots: np.ndarray,
    n_slots: int,
    mode: str,
    seed: int,
) -> dict[str, float]:
    """Upper bound: σ fit on all Ideas (including the ones we score)."""
    resid = x - mu[idea_lab]
    all_m = np.ones(len(x), dtype=bool)
    sigma = _sigma_from_donors(resid, all_m, true_slots, n_slots, mode, seed)
    # score each idea with this global σ (still report mean over ideas)
    per = []
    for cstar in range(mu.shape[0]):
        held = idea_lab == cstar
        if int(held.sum()) < 3:
            continue
        sc = _score_transfer(
            x[held],
            resid[held],
            mu[cstar],
            sigma,
            true_slots[held] if mode == "true_slot_means" else None,
            mode,
        )
        per.append(sc)
    if not per:
        return {
            "insample_cosine": float("nan"),
            "insample_prefer": float("nan"),
            "insample_minus_cabinet": float("nan"),
        }
    return {
        "insample_cosine": float(np.mean([p["transfer_cosine"] for p in per])),
        "insample_prefer": float(np.mean([p["transfer_prefer"] for p in per])),
        "insample_minus_cabinet": float(
            np.mean([p["transfer_minus_cabinet"] for p in per])
        ),
    }


def run_one(
    scale_name: str, world: str, idea_source: str, sigma_mode: str, seed: int
) -> dict[str, Any]:
    scale = SCALES[scale_name]
    w = make_world(world, scale, seed)
    idea_lab, mu, idea_h = _idea_assignment(idea_source, w, seed)
    loo = leave_one_idea_out(
        w["features"], idea_lab, mu, w["true_slots"], w["n_slots"], sigma_mode, seed
    )
    ins = in_sample_sigma(
        w["features"], idea_lab, mu, w["true_slots"], w["n_slots"], sigma_mode, seed
    )
    return {
        "scale": scale_name,
        "world": world,
        "idea_source": idea_source,
        "sigma_mode": sigma_mode,
        "seed": seed,
        "n_slots": w["n_slots"],
        "idea_hungarian": idea_h,
        **{f"loo_{k}": v for k, v in loo.items()},
        **ins,
        "loo_gap": float(ins["insample_cosine"] - loo["transfer_cosine"])
        if loo["transfer_cosine"] == loo["transfer_cosine"]
        else float("nan"),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scales", nargs="+", default=["S", "M"])
    ap.add_argument("--worlds", nargs="+", default=WORLDS)
    ap.add_argument("--idea-sources", nargs="+", default=IDEA_SOURCES)
    ap.add_argument("--sigma-modes", nargs="+", default=SIGMA_MODES)
    ap.add_argument("--n-seeds", type=int, default=5)
    ap.add_argument(
        "--out",
        default=str(
            Path(__file__).resolve().parents[1]
            / "public"
            / "data"
            / "experiment_transfer.json"
        ),
    )
    args = ap.parse_args()
    seeds = list(range(args.n_seeds))
    print(
        f"TRANSFER MEASURE scales={args.scales} worlds={args.worlds} "
        f"ideas={args.idea_sources} sigma={args.sigma_modes} S=fixed"
    )
    t0 = time.time()
    runs: list[dict[str, Any]] = []
    for sn in args.scales:
        for world in args.worlds:
            for src in args.idea_sources:
                for mode in args.sigma_modes:
                    for seed in seeds:
                        r = run_one(sn, world, src, mode, seed)
                        print(
                            f"→ {sn}/{world}/{src}/{mode}/s{seed}  "
                            f"loo_cos={r['loo_transfer_cosine']:.3f} "
                            f"in_cos={r['insample_cosine']:.3f} "
                            f"Δcab={r['loo_transfer_minus_cabinet']:.3f} "
                            f"pref={r['loo_transfer_prefer']:.3f} "
                            f"gap={r['loo_gap']:.3f}",
                            flush=True,
                        )
                        runs.append(r)

    by: dict[str, list] = {}
    for r in runs:
        key = f"{r['scale']}/{r['world']}/{r['idea_source']}/{r['sigma_mode']}"
        by.setdefault(key, []).append(r)
    metrics = [
        "idea_hungarian",
        "loo_transfer_cosine",
        "loo_transfer_prefer",
        "loo_transfer_minus_cabinet",
        "insample_cosine",
        "insample_prefer",
        "loo_gap",
    ]
    summary = {
        key: {m: mean_ci_95([float(x[m]) for x in rs]) for m in metrics}
        for key, rs in sorted(by.items())
    }

    # Diagnostic claims only (what is true today)
    claims = []
    for world in args.worlds:
        key = f"S/{world}/oracle/true_slot_means"
        if key not in summary:
            # try M
            key = f"M/{world}/oracle/true_slot_means"
        if key not in summary:
            continue
        e = summary[key]
        claims.append(
            {
                "claim": f"LOO transfer beats cabinet-only on {world} (oracle, true slots, Δ CI_low>0.05)",
                "supported": bool(
                    e["loo_transfer_minus_cabinet"]["ci95_low"] > 0.05
                ),
                "supported_by": [key]
                if e["loo_transfer_minus_cabinet"]["ci95_low"] > 0.05
                else [],
                "loo_cos": e["loo_transfer_cosine"]["mean"],
                "delta_cab": e["loo_transfer_minus_cabinet"]["mean"],
                "gap_vs_insample": e["loo_gap"]["mean"],
            }
        )
    # kmeans residual LOO without slot labels
    for world in ("additive", "slot_dominates"):
        good = []
        for sn in args.scales:
            key = f"{sn}/{world}/oracle/kmeans_residuals"
            if key in summary and summary[key]["loo_transfer_minus_cabinet"]["mean"] > 0.05:
                good.append(key)
        claims.append(
            {
                "claim": f"LOO kmeans_residuals beats cabinet-only on {world} (mean Δ>0.05)",
                "supported": bool(good),
                "supported_by": good,
            }
        )

    n = sum(1 for c in claims if c["supported"])
    verd = {
        "overall": "TRANSFER_WORKS" if n >= max(2, len(claims) // 2) else "TRANSFER_WEAK",
        "n_supported": n,
        "n_claims": len(claims),
        "claims": claims,
        "note": "Measurement only; fixed S; no new method.",
    }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(
            {
                "title": "Cross-Idea transfer measurement (fixed S)",
                "protocol": (
                    "Leave-one-Idea-out: fit σ on other Ideas only; score compose on held-out Idea. "
                    "Fixed n_slots. Unknown-S deferred."
                ),
                "config": {
                    "scales": args.scales,
                    "worlds": args.worlds,
                    "idea_sources": args.idea_sources,
                    "sigma_modes": args.sigma_modes,
                    "seeds": seeds,
                    "fixed_n_slots": True,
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
    print("\n=== LOO transfer_cosine / Δcabinet / gap (oracle × true_slot_means) ===")
    for key, e in summary.items():
        if key.endswith("/oracle/true_slot_means"):
            print(
                f"{key:48s} loo={e['loo_transfer_cosine']['mean']:.3f} "
                f"Δcab={e['loo_transfer_minus_cabinet']['mean']:.3f} "
                f"gap={e['loo_gap']['mean']:.3f} "
                f"pref={e['loo_transfer_prefer']['mean']:.3f}"
            )
    print("\n=== LOO (oracle × kmeans_residuals) ===")
    for key, e in summary.items():
        if key.endswith("/oracle/kmeans_residuals"):
            print(
                f"{key:48s} loo={e['loo_transfer_cosine']['mean']:.3f} "
                f"Δcab={e['loo_transfer_minus_cabinet']['mean']:.3f} "
                f"gap={e['loo_gap']['mean']:.3f}"
            )
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
