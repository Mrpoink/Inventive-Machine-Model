#!/usr/bin/env python3
"""
Test shared-slot tokenizers (residual VQ + radial distance-from-centroid).

Your idea
---------
Cluster tokens; order within-cluster positions with a SHARED rule
(radial: slot0 = closest to centroid; or residual VQ shared σ).
Embedding e = μ_c + σ_s. New clusters reuse σ.

Critical tests
--------------
1) Fit recon: encode x→(c,s)→μ_c+σ_s ≈ x
2) Cross-cluster slot transfer: estimate σ_s using all clusters EXCEPT c*;
   on cluster c*, compose μ_{c*}+σ_s and compare to true points
   (this is the real "shared formal positions" test)
3) New-cluster spawn: add μ_new, reuse σ; recon of new points
4) Radial sanity: mean ||x-μ|| increases with slot index
5) Flat k-means baseline (no shared slots / cannot transfer slots)
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from shared_slot_tokenizers import FlatKMeansTokenizer, RadialSlotTokenizer, ResidualVQTokenizer
from statsutil import mean_ci_95, paired_ttest
from train import make_synthetic_world, set_seed


@dataclass(frozen=True)
class Scale:
    name: str
    n_clusters: int
    n_slots: int
    feature_dim: int
    noise: float


SCALES = [
    Scale("S", 8, 5, 32, 0.05),
    Scale("M", 24, 5, 64, 0.08),
    Scale("L", 48, 5, 96, 0.10),
]


def cosine(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a_n = a / (np.linalg.norm(a, axis=-1, keepdims=True) + 1e-8)
    b_n = b / (np.linalg.norm(b, axis=-1, keepdims=True) + 1e-8)
    return (a_n * b_n).sum(axis=-1)


def make_points(world: dict, noise: float, seed: int, n_per_token: int = 10):
    rng = np.random.default_rng(seed)
    feats = world["features"]
    n_slots = world["n_slots"]
    xs, tids, cs, ss = [], [], [], []
    for tid in range(world["n_tokens"]):
        base = feats[tid]
        for _ in range(n_per_token):
            x = base + noise * rng.normal(0, 1, size=base.shape).astype(np.float32)
            x = (x / (np.linalg.norm(x) + 1e-8)).astype(np.float32)
            xs.append(x)
            tids.append(tid)
            cs.append(tid // n_slots)
            ss.append(tid % n_slots)
    return (
        np.stack(xs),
        np.array(tids, np.int64),
        np.array(cs, np.int64),
        np.array(ss, np.int64),
    )


def cross_cluster_transfer(tok, x: np.ndarray, method: str) -> dict[str, float]:
    """
    For each cluster c*:
      - rebuild σ from residuals of all points NOT in c*
      - for points in c*, compose μ[c*] + σ[s] using slots assigned within c*
      - measure cosine to true x
    Also compare to wrong-slot compose.
    """
    enc = tok.encode(x)
    mu = tok.mu
    assert mu is not None
    scores = []
    prefer = []
    for cstar in range(tok.n_clusters):
        in_c = enc.cluster == cstar
        out_c = ~in_c
        if in_c.sum() < 3 or out_c.sum() < tok.n_slots:
            continue
        # rebuild sigma from other clusters only
        if method == "residual_vq":
            # nearest of out-of-cluster residuals clustered into n_slots
            from shared_slot_tokenizers import _kmeans

            sigma, _ = _kmeans(enc.residual[out_c], tok.n_slots, seed=0)
        else:
            # radial: mean residual per slot using OUT-of-cluster points' slot labels
            # Recompute slots for out points with existing thresholds, average residuals
            sigma = np.zeros_like(tok.sigma)
            for s in range(tok.n_slots):
                m = out_c & (enc.slot == s)
                if m.any():
                    sigma[s] = enc.residual[m].mean(axis=0)
                else:
                    sigma[s] = tok.sigma[s]
        # assign slots inside c* using the tokenizer's rule on those points
        xc = x[in_c]
        # local encode against fixed mu[c*] only
        resid = xc - mu[cstar]
        dist = np.linalg.norm(resid, axis=1)
        if method == "radial":
            slots = tok._slot_from_dist(dist)
        else:
            r2 = ((resid[:, None, :] - sigma[None, :, :]) ** 2).sum(axis=2)
            slots = r2.argmin(axis=1)
        composed = mu[cstar] + sigma[slots]
        scores.append(float(cosine(xc, composed).mean()))
        wrong = (slots + 1) % tok.n_slots
        wrong_e = mu[cstar] + sigma[wrong]
        prefer.append(float((cosine(xc, composed) > cosine(xc, wrong_e)).mean()))
    return {
        "transfer_cosine": float(np.mean(scores)) if scores else float("nan"),
        "transfer_prefer_true_slot": float(np.mean(prefer)) if prefer else float("nan"),
    }


def run_one(method: str, scale: Scale, seed: int) -> dict[str, Any]:
    set_seed(seed)
    world = make_synthetic_world(scale.n_clusters, scale.n_slots, scale.feature_dim, seed=seed)
    x, _, _, _ = make_points(world, scale.noise, seed=seed, n_per_token=10)

    if method == "flat":
        tok_f = FlatKMeansTokenizer(n_codes=scale.n_clusters * scale.n_slots).fit(x, seed=seed)
        ids, emb = tok_f.encode(x)
        return {
            "method": method,
            "scale": scale.name,
            "seed": seed,
            "recon_cosine": float(cosine(x, emb).mean()),
            "transfer_cosine": float("nan"),  # cannot transfer shared slots
            "transfer_prefer_true_slot": float("nan"),
            "new_cluster_recon_cosine": float("nan"),
            "new_cluster_assign_rate": float("nan"),
            "new_cluster_forced_compose_cosine": float("nan"),
            "radial_monotonic": float("nan"),
            "n_codes_used": int(len(set(ids.tolist()))),
        }

    if method == "residual_vq":
        tok = ResidualVQTokenizer(scale.n_clusters, scale.n_slots).fit(x, seed=seed)
    else:
        tok = RadialSlotTokenizer(scale.n_clusters, scale.n_slots).fit(x, seed=seed)

    enc = tok.encode(x)
    recon = float(cosine(x, enc.embedding).mean())
    transfer = cross_cluster_transfer(tok, x, method)

    # Radial monotonic distances
    radial_mono = float("nan")
    if method == "radial":
        means = []
        for s in range(scale.n_slots):
            m = enc.slot == s
            means.append(float(enc.distance[m].mean()) if m.any() else float("nan"))
        ok = all(
            means[i] <= means[i + 1] + 1e-6
            for i in range(len(means) - 1)
            if means[i] == means[i] and means[i + 1] == means[i + 1]
        )
        radial_mono = float(ok)
        slot0_closer = float(means[0] < means[-1]) if means[0] == means[0] and means[-1] == means[-1] else float("nan")
    else:
        means = None
        slot0_closer = float("nan")

    # New cluster spawn
    rng = np.random.default_rng(seed + 7)
    new_center = rng.normal(0, 1, size=(scale.feature_dim,)).astype(np.float32)
    new_center /= np.linalg.norm(new_center) + 1e-8
    samples = []
    for s in range(scale.n_slots):
        for _ in range(8):
            direction = rng.normal(0, 1, size=(scale.feature_dim,)).astype(np.float32)
            direction /= np.linalg.norm(direction) + 1e-8
            mag = 0.05 + 0.12 * s
            x_new = new_center + mag * direction
            x_new /= np.linalg.norm(x_new) + 1e-8
            samples.append(x_new)
    samples_arr = np.stack(samples)
    new_id = tok.spawn_cluster(new_center)
    enc_new = tok.encode(samples_arr)
    forced = tok.compose(np.full(len(samples_arr), new_id, dtype=np.int64), enc_new.slot)

    return {
        "method": method,
        "scale": scale.name,
        "seed": seed,
        "recon_cosine": recon,
        "transfer_cosine": transfer["transfer_cosine"],
        "transfer_prefer_true_slot": transfer["transfer_prefer_true_slot"],
        "new_cluster_recon_cosine": float(cosine(samples_arr, enc_new.embedding).mean()),
        "new_cluster_assign_rate": float((enc_new.cluster == new_id).mean()),
        "new_cluster_forced_compose_cosine": float(cosine(samples_arr, forced).mean()),
        "radial_monotonic": radial_mono,
        "radial_slot0_closer": slot0_closer,
        "mean_dist_by_slot": means,
        "n_codes_used": int(len(set(zip(enc.cluster.tolist(), enc.slot.tolist())))),
    }


def summarize(runs: list[dict[str, Any]]) -> dict[str, Any]:
    metrics = [
        "recon_cosine",
        "transfer_cosine",
        "transfer_prefer_true_slot",
        "new_cluster_recon_cosine",
        "new_cluster_assign_rate",
        "new_cluster_forced_compose_cosine",
        "radial_monotonic",
        "radial_slot0_closer",
    ]
    by: dict[tuple[str, str], list] = {}
    for r in runs:
        by.setdefault((r["scale"], r["method"]), []).append(r)
    out: dict[str, Any] = {"by_scale_method": {}, "pairwise": []}
    for (scale, method), rows in sorted(by.items()):
        entry = {"n_seeds": len(rows), "metrics": {}}
        for m in metrics:
            vals = [float(r[m]) for r in rows if r.get(m) is not None and r[m] == r[m]]
            if vals:
                entry["metrics"][m] = mean_ci_95(vals)
        out["by_scale_method"][f"{scale}/{method}"] = entry

    for scale in sorted({s for s, _ in by}):
        for treatment in ("residual_vq", "radial"):
            trows = sorted(by.get((scale, treatment), []), key=lambda r: r["seed"])
            # compare transfer vs chance-ish floor: no flat transfer — compare residual vs radial
            other = "radial" if treatment == "residual_vq" else "residual_vq"
            orows = {r["seed"]: r for r in by.get((scale, other), [])}
            paired = [r for r in trows if r["seed"] in orows]
            if len(paired) >= 2:
                for metric in ("transfer_cosine", "new_cluster_forced_compose_cosine", "recon_cosine"):
                    a = [float(r[metric]) for r in paired]
                    b = [float(orows[r["seed"]][metric]) for r in paired]
                    out["pairwise"].append(
                        {
                            "scale": scale,
                            "treatment": treatment,
                            "control": other,
                            "metric": metric,
                            **paired_ttest(a, b),
                        }
                    )
    return out


def verdict(summary: dict[str, Any]) -> dict[str, Any]:
    claims = []
    for method in ("residual_vq", "radial"):
        for metric, thr, label in (
            ("recon_cosine", 0.75, "fit recon cosine CI_low>0.75"),
            ("transfer_cosine", 0.70, "cross-cluster slot transfer cosine CI_low>0.70"),
            ("transfer_prefer_true_slot", 0.55, "transfer prefers true slot CI_low>0.55"),
            ("new_cluster_forced_compose_cosine", 0.75, "new cluster reuses slots CI_low>0.75"),
        ):
            good = []
            for key, entry in summary["by_scale_method"].items():
                if not key.endswith("/" + method):
                    continue
                m = entry["metrics"].get(metric)
                if m and m["ci95_low"] > thr:
                    good.append(key)
            claims.append(
                {
                    "claim": f"{method}: {label}",
                    "supported": bool(good),
                    "supported_by": good,
                }
            )
    radial_claims = []
    for key, entry in summary["by_scale_method"].items():
        if "/radial" not in key:
            continue
        m = entry["metrics"].get("radial_slot0_closer")
        if m and m["mean"] >= 0.8:
            radial_claims.append(key)
    claims.append(
        {
            "claim": "radial: slot0 closer to centroid than last slot",
            "supported": bool(radial_claims),
            "supported_by": radial_claims,
        }
    )
    n = sum(1 for c in claims if c["supported"])
    if n >= 7:
        overall = "SHARED_SLOT_TOKENIZERS_WORK"
    elif n >= 3:
        overall = "SHARED_SLOT_TOKENIZERS_MIXED"
    else:
        overall = "SHARED_SLOT_TOKENIZERS_FAIL"
    return {"overall": overall, "n_supported": n, "n_claims": len(claims), "claims": claims}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scales", nargs="+", default=["S", "M", "L"])
    ap.add_argument("--methods", nargs="+", default=["radial", "residual_vq", "flat"])
    ap.add_argument("--n-seeds", type=int, default=5)
    ap.add_argument("--seed-start", type=int, default=0)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument(
        "--out",
        default=str(
            Path(__file__).resolve().parents[1]
            / "public"
            / "data"
            / "experiment_shared_slots.json"
        ),
    )
    args = ap.parse_args()
    if args.quick:
        args.scales = ["S", "M"]
        args.n_seeds = 3

    scales = [s for s in SCALES if s.name in args.scales]
    seeds = list(range(args.seed_start, args.seed_start + args.n_seeds))
    print(f"SHARED-SLOT RUN scales={[s.name for s in scales]} methods={args.methods} seeds={seeds}")
    t0 = time.time()
    runs = []
    for scale in scales:
        for method in args.methods:
            for seed in seeds:
                print(f"→ {scale.name}/{method}/seed={seed}")
                r = run_one(method, scale, seed)
                runs.append(r)
                print(
                    f"  recon={r['recon_cosine']:.3f} transfer={r['transfer_cosine']:.3f} "
                    f"prefer={r['transfer_prefer_true_slot']:.3f} "
                    f"new={r['new_cluster_forced_compose_cosine']:.3f}"
                )

    summary = summarize(runs)
    artifact = {
        "title": "Shared-slot tokenizers: radial + residual VQ",
        "user_idea": (
            "Cluster tokens; slot by distance from centroid (slot0 most prototypical) "
            "or shared residual codes; e=μ_c+σ_s; new clusters reuse σ."
        ),
        "config": {"scales": [asdict(s) for s in scales], "methods": args.methods, "seeds": seeds},
        "runs": runs,
        "summary": summary,
        "verdict": verdict(summary),
        "elapsed_seconds": time.time() - t0,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(artifact, indent=2))

    print("\n=== MEANS ===")
    for key, entry in summary["by_scale_method"].items():
        def g(m):
            return entry["metrics"].get(m, {})

        print(
            f"{key:22s} recon={g('recon_cosine').get('mean', float('nan')):.3f} "
            f"transfer={g('transfer_cosine').get('mean', float('nan')):.3f} "
            f"[{g('transfer_cosine').get('ci95_low', float('nan')):.3f},"
            f"{g('transfer_cosine').get('ci95_high', float('nan')):.3f}] "
            f"prefer={g('transfer_prefer_true_slot').get('mean', float('nan')):.3f} "
            f"new={g('new_cluster_forced_compose_cosine').get('mean', float('nan')):.3f}"
        )
    print("\n=== VERDICT ===")
    print(json.dumps(artifact["verdict"], indent=2))
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
