#!/usr/bin/env python3
"""
Step 1 — unsupervised Idea discovery (METHOD.md), including messy worlds.

Core claim under test:
  Plain distance clustering finds Ideas when cabinets are separable.
  When shared drawers dominate or cabinets sit close, Ideas blur —
  that is the roadblock. `alt_minimize` tries to un-blur by alternating
  Idea / shared-slot fits.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ideas.discovery import Method, discover_ideas, hungarian_accuracy
from statsutil import mean_ci_95

METHODS: list[Method] = [
    "kmeans",
    "spherical_kmeans",
    "kmeans_seq_mean",
    "alt_minimize",
    "alt_slot_first",
    "kmeans_k_double",
    "random",
    "oracle_mu",
]

# Easy + messy. Messy = cabinets not cleanly separable in raw embedding space.
DEFAULT_WORLDS = [
    "blobs",
    "additive",
    "additive_hi_sep",
    "slot_dominates",  # ||σ|| >> cabinet separation
    "close_cabinets",  # Idea pairs nearly coincide
    "heavy_noise",  # large isotropic noise
]


@dataclass
class Scale:
    name: str
    n_ideas: int
    n_slots: int
    dim: int
    samples_per_cell: int


SCALES = {
    "S": Scale("S", 8, 5, 32, 24),
    "M": Scale("M", 16, 5, 48, 20),
}


def _l2_normalize(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    n = np.linalg.norm(x, axis=1, keepdims=True) + eps
    return (x / n).astype(np.float32)


def _additive_world(
    scale: Scale,
    seed: int,
    *,
    kind: str,
    idea_scale: float,
    slot_scale: float,
    noise: float,
    close_pair_frac: float = 0.0,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    c, s, d = scale.n_ideas, scale.n_slots, scale.dim
    mu = _l2_normalize(rng.normal(0, 1, size=(c, d)).astype(np.float32)) * idea_scale
    if close_pair_frac > 0:
        n_pairs = max(1, int(close_pair_frac * c / 2))
        for p in range(n_pairs):
            a, b = 2 * p, 2 * p + 1
            if b < c:
                # park B almost on top of A
                mu[b] = mu[a] + 0.05 * rng.normal(0, 1, size=d).astype(np.float32)
    sigma = _l2_normalize(rng.normal(0, 1, size=(s, d)).astype(np.float32)) * slot_scale
    feats, ideas, slots = [], [], []
    for i in range(c):
        for j in range(s):
            for _ in range(scale.samples_per_cell):
                x = mu[i] + sigma[j] + noise * rng.normal(0, 1, size=d).astype(np.float32)
                feats.append(x.astype(np.float32))
                ideas.append(i)
                slots.append(j)
    features = np.stack(feats)
    prototypes = np.zeros((c * s, d), dtype=np.float32)
    proto_true = np.zeros(c * s, dtype=np.int64)
    for i in range(c):
        for j in range(s):
            tid = i * s + j
            prototypes[tid] = (mu[i] + sigma[j]).astype(np.float32)
            proto_true[tid] = i
    return {
        "kind": kind,
        "features": features,
        "true_ideas": np.array(ideas, dtype=np.int64),
        "prototypes": prototypes,
        "proto_true": proto_true,
        "oracle_mu": mu.astype(np.float32),
        "n_ideas": c,
        "n_slots": s,
        "true_slots": np.array(slots, dtype=np.int64),
        "idea_scale": idea_scale,
        "slot_scale": slot_scale,
        "noise": noise,
    }


def make_world(kind: str, scale: Scale, seed: int) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    c, s, d = scale.n_ideas, scale.n_slots, scale.dim

    if kind == "blobs":
        mu = _l2_normalize(rng.normal(0, 1, size=(c, d)).astype(np.float32))
        feats, ideas = [], []
        for i in range(c):
            for _ in range(scale.samples_per_cell * s):
                x = mu[i] + 0.05 * rng.normal(0, 1, size=d).astype(np.float32)
                feats.append(_l2_normalize(x[None, :])[0])
                ideas.append(i)
        proto, proto_idea = [], []
        for i in range(c):
            for _slot in range(s):
                proto.append(mu[i])
                proto_idea.append(i)
        return {
            "kind": kind,
            "features": np.stack(feats),
            "true_ideas": np.array(ideas, dtype=np.int64),
            "prototypes": np.stack(proto).astype(np.float32),
            "proto_true": np.array(proto_idea, dtype=np.int64),
            "oracle_mu": mu,
            "n_ideas": c,
            "n_slots": s,
            "idea_scale": 1.0,
            "slot_scale": 0.0,
            "noise": 0.05,
        }

    configs = {
        "additive": dict(idea_scale=1.0, slot_scale=0.35, noise=0.08),
        "additive_hi_sep": dict(idea_scale=2.5, slot_scale=0.35, noise=0.08),
        # Messy: drawers larger than cabinet spacing → Ideas not separable by distance
        "slot_dominates": dict(idea_scale=0.45, slot_scale=1.2, noise=0.08),
        # Messy: several Idea pairs almost identical
        "close_cabinets": dict(
            idea_scale=1.0, slot_scale=0.35, noise=0.08, close_pair_frac=0.5
        ),
        # Messy: isotropic noise swamps structure
        "heavy_noise": dict(idea_scale=1.0, slot_scale=0.35, noise=0.55),
    }
    if kind not in configs:
        raise ValueError(f"unknown world {kind}")
    return _additive_world(scale, seed, kind=kind, **configs[kind])


def make_sequences(
    world: dict[str, Any],
    n_seq: int,
    seq_len: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    proto = world["prototypes"]
    v = proto.shape[0]
    n_slots = world["n_slots"]
    ids = np.zeros((n_seq, seq_len), dtype=np.int64)
    for i in range(n_seq):
        tid = int(rng.integers(0, v))
        for t in range(seq_len):
            ids[i, t] = tid
            idea = tid // n_slots
            slot = (tid % n_slots + 1) % n_slots
            if rng.random() < 0.15:
                idea = int(rng.integers(0, world["n_ideas"]))
            tid = idea * n_slots + slot
    feats = proto[ids]
    noise = 0.05 * rng.normal(0, 1, size=feats.shape).astype(np.float32)
    return ids, feats + noise


def run_one(
    scale: Scale,
    world_kind: str,
    method: Method,
    seed: int,
) -> dict[str, Any]:
    world = make_world(world_kind, scale, seed)
    seq_ids, seq_feats = make_sequences(world, n_seq=256, seq_len=16, seed=seed + 7)
    res = discover_ideas(
        world["prototypes"],
        world["n_ideas"],
        world["proto_true"],
        method,
        seed=seed,
        n_slots=world["n_slots"],
        seq_token_ids=seq_ids,
        seq_features=seq_feats,
        oracle_centroids=world["oracle_mu"],
    )
    sample_acc = float("nan")
    if res.centroids is not None:
        d2 = ((world["features"][:, None, :] - res.centroids[None, :, :]) ** 2).sum(
            axis=2
        )
        pred = d2.argmin(axis=1)
        sample_acc = hungarian_accuracy(pred, world["true_ideas"], world["n_ideas"])
    return {
        "scale": scale.name,
        "world": world_kind,
        "method": method,
        "seed": seed,
        "proto_hungarian": res.hungarian_acc,
        "proto_ari": res.ari,
        "sample_hungarian": sample_acc,
        "idea_scale": world.get("idea_scale"),
        "slot_scale": world.get("slot_scale"),
        "noise": world.get("noise"),
    }


def summarize(runs: list[dict[str, Any]]) -> dict[str, Any]:
    by: dict[str, list[dict[str, Any]]] = {}
    for r in runs:
        key = f"{r['scale']}/{r['world']}/{r['method']}"
        by.setdefault(key, []).append(r)
    out: dict[str, Any] = {"by_key": {}}
    for key, rs in sorted(by.items()):
        out["by_key"][key] = {
            "n": len(rs),
            "proto_hungarian": mean_ci_95([float(x["proto_hungarian"]) for x in rs]),
            "proto_ari": mean_ci_95([float(x["proto_ari"]) for x in rs]),
            "sample_hungarian": mean_ci_95(
                [
                    float(x["sample_hungarian"])
                    for x in rs
                    if x["sample_hungarian"] == x["sample_hungarian"]
                ]
            ),
        }
    return out


def verdict(summary: dict[str, Any]) -> dict[str, Any]:
    claims: list[dict[str, Any]] = []

    def _keys_for(world: str, method: str) -> list[str]:
        suf = f"/{world}/{method}"
        return [k for k in summary["by_key"] if k.endswith(suf)]

    def _claim_ci(world: str, method: str, thr: float, label: str) -> None:
        good = []
        for key in _keys_for(world, method):
            m = summary["by_key"][key]["proto_hungarian"]
            if m and m["ci95_low"] > thr:
                good.append(key)
        claims.append(
            {"claim": label, "supported": bool(good), "supported_by": good}
        )

    _claim_ci("blobs", "kmeans", 0.85, "kmeans recovers Ideas on blobs (CI_low>0.85)")
    _claim_ci(
        "additive", "kmeans", 0.85, "kmeans recovers Ideas on additive (CI_low>0.85)"
    )

    messy_worlds = ("slot_dominates", "close_cabinets", "heavy_noise")
    for w in messy_worlds:
        weak = []
        for key in _keys_for(w, "kmeans"):
            m = summary["by_key"][key]["proto_hungarian"]
            # "fails cleanly" = mean clearly below easy-world bar
            if m and m["mean"] < 0.7:
                weak.append(key)
        claims.append(
            {
                "claim": f"kmeans struggles on messy/{w} (mean<0.7 somewhere)",
                "supported": bool(weak),
                "supported_by": weak,
                "note": "supported = mess successfully stresses plain k-means",
            }
        )

    # Un-blur methods vs plain kmeans on the hard messy world
    for method, label in (
        ("alt_minimize", "alt_minimize"),
        ("alt_slot_first", "alt_slot_first"),
    ):
        wins = []
        for scale in ("S", "M"):
            k_key = f"{scale}/slot_dominates/kmeans"
            a_key = f"{scale}/slot_dominates/{method}"
            if k_key not in summary["by_key"] or a_key not in summary["by_key"]:
                continue
            km = summary["by_key"][k_key]["proto_hungarian"]["mean"]
            am = summary["by_key"][a_key]["proto_hungarian"]["mean"]
            if am - km > 0.1:
                wins.append(f"{scale}: {am:.3f}-{km:.3f}")
        claims.append(
            {
                "claim": f"{label} beats kmeans by >0.1 mean on slot_dominates",
                "supported": bool(wins),
                "supported_by": wins,
            }
        )
    # close cabinets: alt should recover
    close_wins = []
    for scale in ("S", "M"):
        k_key = f"{scale}/close_cabinets/kmeans"
        a_key = f"{scale}/close_cabinets/alt_minimize"
        if k_key in summary["by_key"] and a_key in summary["by_key"]:
            km = summary["by_key"][k_key]["proto_hungarian"]["mean"]
            am = summary["by_key"][a_key]["proto_hungarian"]["mean"]
            if am - km > 0.1:
                close_wins.append(f"{scale}: {am:.3f}-{km:.3f}")
    claims.append(
        {
            "claim": "alt_minimize beats kmeans by >0.1 mean on close_cabinets",
            "supported": bool(close_wins),
            "supported_by": close_wins,
        }
    )

    oracle_ok = []
    for key, e in summary["by_key"].items():
        if not key.endswith("/oracle_mu"):
            continue
        m = e["proto_hungarian"]
        if m and m["ci95_low"] > 0.9:
            oracle_ok.append(key)
    claims.append(
        {
            "claim": "oracle_mu strong on most worlds (CI_low>0.9)",
            "supported": len(oracle_ok) >= 3,
            "supported_by": oracle_ok,
        }
    )

    n = sum(1 for c in claims if c["supported"])
    blobs_ok = any(
        c["supported"] and "blobs" in c["claim"] for c in claims
    )
    mess_hurts = any(
        c["supported"] and "struggles on messy" in c["claim"] for c in claims
    )
    alt_helps = any(
        c["supported"] and "beats kmeans" in c["claim"] for c in claims
    )
    slot_first_helps = any(
        c["supported"] and "alt_slot_first beats" in c["claim"] for c in claims
    )
    if blobs_ok and mess_hurts and slot_first_helps:
        overall = "IDEA_DISCOVERY_MESSY_PROGRESS"
    elif blobs_ok and mess_hurts and alt_helps:
        overall = "IDEA_DISCOVERY_MESSY_PARTIAL"
    elif blobs_ok and mess_hurts:
        overall = "IDEA_DISCOVERY_MESSY_EXPOSED"
    elif blobs_ok:
        overall = "IDEA_DISCOVERY_EASY_ONLY"
    else:
        overall = "IDEA_DISCOVERY_FAIL"
    return {"overall": overall, "n_supported": n, "n_claims": len(claims), "claims": claims}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scales", nargs="+", default=["S", "M"])
    ap.add_argument("--worlds", nargs="+", default=DEFAULT_WORLDS)
    ap.add_argument("--methods", nargs="+", default=list(METHODS))
    ap.add_argument("--n-seeds", type=int, default=5)
    ap.add_argument("--seed-start", type=int, default=0)
    ap.add_argument(
        "--out",
        default=str(
            Path(__file__).resolve().parents[1]
            / "public"
            / "data"
            / "experiment_ideas.json"
        ),
    )
    args = ap.parse_args()
    seeds = list(range(args.seed_start, args.seed_start + args.n_seeds))
    print(
        f"IDEA DISCOVERY (MESSY) scales={args.scales} worlds={args.worlds} "
        f"methods={args.methods} seeds={seeds}"
    )
    t0 = time.time()
    runs: list[dict[str, Any]] = []
    for sn in args.scales:
        scale = SCALES[sn]
        for world in args.worlds:
            for method in args.methods:
                for seed in seeds:
                    print(f"→ {sn}/{world}/{method}/seed={seed}", flush=True)
                    r = run_one(scale, world, method, seed)  # type: ignore[arg-type]
                    print(
                        f"  proto_H={r['proto_hungarian']:.3f} ari={r['proto_ari']:.3f} "
                        f"sample_H={r['sample_hungarian']:.3f}",
                        flush=True,
                    )
                    runs.append(r)
    summary = summarize(runs)
    verd = verdict(summary)
    payload = {
        "title": "Step 1 — unsupervised Idea discovery (messy worlds)",
        "method_doc": "METHOD.md",
        "roadblock": (
            "Ideas are hard to recover by distance when cabinets are not cleanly "
            "separable — shared drawers dominate, cabinets sit close, or noise is large."
        ),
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
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2))
    print("\n=== VERDICT ===")
    print(json.dumps(verd, indent=2))
    # compact table
    print("\n=== MEANS (proto_H) ===")
    keep = {"kmeans", "alt_minimize", "alt_slot_first", "oracle_mu"}
    for key, e in sorted(summary["by_key"].items()):
        if key.split("/")[-1] in keep:
            m = e["proto_hungarian"]
            print(f"{key:42s} {m['mean']:.3f} [{m['ci95_low']:.3f},{m['ci95_high']:.3f}]")
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
