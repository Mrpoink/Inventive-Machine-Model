#!/usr/bin/env python3
"""
Step 1 — unsupervised Idea discovery (METHOD.md).

Question: can we decompose embeddings into Idea clusters without labels?

Worlds:
  blobs          — separated Gaussians (must pass)
  additive       — x = μ_c + σ_s + noise (Ideas blurred by shared positions)
  additive_hi_sep — same with larger Idea separation
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ideas.discovery import Method, discover_ideas
from statsutil import mean_ci_95

METHODS: list[Method] = [
    "kmeans",
    "spherical_kmeans",
    "kmeans_seq_mean",
    "random",
    "oracle_mu",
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


def make_world(
    kind: str,
    scale: Scale,
    seed: int,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    c, s, d = scale.n_ideas, scale.n_slots, scale.dim
    if kind == "blobs":
        mu = _l2_normalize(rng.normal(0, 1, size=(c, d)).astype(np.float32))
        # large separation, tiny within-Idea noise; ignore slots for generation
        feats = []
        ideas = []
        for i in range(c):
            for _ in range(scale.samples_per_cell * s):
                x = mu[i] + 0.05 * rng.normal(0, 1, size=d).astype(np.float32)
                feats.append(_l2_normalize(x[None, :])[0])
                ideas.append(i)
        features = np.stack(feats)
        true = np.array(ideas, dtype=np.int64)
        # prototypes = Idea means (one row per "token" = idea×dummy slot for API parity)
        proto = []
        proto_idea = []
        for i in range(c):
            for _slot in range(s):
                proto.append(mu[i])
                proto_idea.append(i)
        prototypes = np.stack(proto).astype(np.float32)
        proto_true = np.array(proto_idea, dtype=np.int64)
        return {
            "kind": kind,
            "features": features,
            "true_ideas": true,
            "prototypes": prototypes,
            "proto_true": proto_true,
            "oracle_mu": mu,
            "n_ideas": c,
            "n_slots": s,
        }

    # additive / additive_hi_sep
    sep = 1.0 if kind == "additive" else 2.5
    mu = _l2_normalize(rng.normal(0, 1, size=(c, d)).astype(np.float32)) * sep
    sigma = _l2_normalize(rng.normal(0, 1, size=(s, d)).astype(np.float32)) * 0.35
    # orthogonalize slots a bit against Idea means (optional soft)
    feats = []
    ideas = []
    slots = []
    for i in range(c):
        for j in range(s):
            for _ in range(scale.samples_per_cell):
                x = mu[i] + sigma[j] + 0.08 * rng.normal(0, 1, size=d).astype(np.float32)
                feats.append(x.astype(np.float32))
                ideas.append(i)
                slots.append(j)
    features = np.stack(feats)
    true = np.array(ideas, dtype=np.int64)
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
        "true_ideas": true,
        "prototypes": prototypes,
        "proto_true": proto_true,
        "oracle_mu": mu.astype(np.float32),
        "n_ideas": c,
        "n_slots": s,
        "true_slots": np.array(slots, dtype=np.int64),
    }


def make_sequences(
    world: dict[str, Any],
    n_seq: int,
    seq_len: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Emit token-id sequences + embedded features for seq-mean pooling."""
    rng = np.random.default_rng(seed)
    proto = world["prototypes"]
    v = proto.shape[0]
    n_slots = world["n_slots"]
    ids = np.zeros((n_seq, seq_len), dtype=np.int64)
    for i in range(n_seq):
        tid = int(rng.integers(0, v))
        for t in range(seq_len):
            ids[i, t] = tid
            # mostly walk next slot in same Idea (drawer walk)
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
    # Discover on prototypes (catalog rows) — the vocabulary Ideas
    res = discover_ideas(
        world["prototypes"],
        world["n_ideas"],
        world["proto_true"],
        method,
        seed=seed,
        seq_token_ids=seq_ids,
        seq_features=seq_feats,
        oracle_centroids=world["oracle_mu"],
    )
    # Also score assignment of noisy samples → nearest discovered centroid
    sample_acc = float("nan")
    if res.centroids is not None:
        d2 = (
            (world["features"][:, None, :] - res.centroids[None, :, :]) ** 2
        ).sum(axis=2)
        pred = d2.argmin(axis=1)
        from ideas.discovery import hungarian_accuracy

        sample_acc = hungarian_accuracy(pred, world["true_ideas"], world["n_ideas"])
    return {
        "scale": scale.name,
        "world": world_kind,
        "method": method,
        "seed": seed,
        "proto_hungarian": res.hungarian_acc,
        "proto_ari": res.ari,
        "sample_hungarian": sample_acc,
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
                [float(x["sample_hungarian"]) for x in rs if x["sample_hungarian"] == x["sample_hungarian"]]
            ),
        }
    return out


def verdict(summary: dict[str, Any]) -> dict[str, Any]:
    claims = []
    def _keys_for(world: str, method: str) -> list[str]:
        # exact trailing "/{world}/{method}" — avoid kmeans matching kmeans_seq_mean
        suf = f"/{world}/{method}"
        return [k for k in summary["by_key"] if k.endswith(suf)]

    # blobs: kmeans must work
    for method in ("kmeans", "spherical_kmeans"):
        good = []
        for key in _keys_for("blobs", method):
            e = summary["by_key"][key]
            m = e["proto_hungarian"]
            if m and m["ci95_low"] > 0.85:
                good.append(key)
        claims.append(
            {
                "claim": f"{method} recovers Ideas on blobs (CI_low>0.85)",
                "supported": bool(good),
                "supported_by": good,
            }
        )
    # additive: document whether plain kmeans fails
    add_ok = []
    add_fail = []
    for key in _keys_for("additive", "kmeans"):
        e = summary["by_key"][key]
        m = e["proto_hungarian"]
        if m and m["mean"] < 0.6:
            add_fail.append(key)
        if m and m["ci95_low"] > 0.85:
            add_ok.append(key)
    claims.append(
        {
            "claim": "kmeans recovers Ideas on additive lattice (CI_low>0.85)",
            "supported": bool(add_ok),
            "supported_by": add_ok,
            "note": "failure expected if shared positions blur Ideas — lists hard keys",
            "hard_keys": add_fail,
        }
    )
    hi_ok = []
    for key in _keys_for("additive_hi_sep", "kmeans"):
        e = summary["by_key"][key]
        m = e["proto_hungarian"]
        if m and m["ci95_low"] > 0.7:
            hi_ok.append(key)
    claims.append(
        {
            "claim": "kmeans recovers Ideas on additive_hi_sep (CI_low>0.7)",
            "supported": bool(hi_ok),
            "supported_by": hi_ok,
        }
    )
    # oracle sanity
    oracle_ok = []
    for key, e in summary["by_key"].items():
        if not key.endswith("/oracle_mu"):
            continue
        m = e["proto_hungarian"]
        if m and m["ci95_low"] > 0.95:
            oracle_ok.append(key)
    claims.append(
        {
            "claim": "oracle_mu nearly perfect (CI_low>0.95)",
            "supported": len(oracle_ok) >= 1,
            "supported_by": oracle_ok,
        }
    )
    n = sum(1 for c in claims if c["supported"])
    blobs_pass = all(
        c["supported"] for c in claims if "blobs" in c["claim"]
    )
    if blobs_pass and any(c["claim"].startswith("kmeans recovers Ideas on additive") and c["supported"] for c in claims):
        overall = "IDEA_DISCOVERY_PASS"
    elif blobs_pass:
        overall = "IDEA_DISCOVERY_BLOBS_ONLY"
    else:
        overall = "IDEA_DISCOVERY_FAIL"
    return {"overall": overall, "n_supported": n, "n_claims": len(claims), "claims": claims}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scales", nargs="+", default=["S", "M"])
    ap.add_argument(
        "--worlds",
        nargs="+",
        default=["blobs", "additive", "additive_hi_sep"],
    )
    ap.add_argument("--methods", nargs="+", default=list(METHODS))
    ap.add_argument("--n-seeds", type=int, default=5)
    ap.add_argument("--seed-start", type=int, default=0)
    ap.add_argument(
        "--out",
        default=str(Path(__file__).resolve().parents[1] / "public" / "data" / "experiment_ideas.json"),
    )
    args = ap.parse_args()
    seeds = list(range(args.seed_start, args.seed_start + args.n_seeds))
    print(
        f"IDEA DISCOVERY RUN scales={args.scales} worlds={args.worlds} "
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
        "title": "Step 1 — unsupervised Idea discovery",
        "method_doc": "METHOD.md",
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
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
