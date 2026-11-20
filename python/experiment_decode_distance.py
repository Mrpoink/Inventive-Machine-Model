#!/usr/bin/env python3
"""
Distance decode: idea_e → (c,p) → token via distance-to-distance matching.

Does NOT assume idea_e and tok_emb share coordinates.
Pipeline:
  1) Map idea_e → (c,p) by nearest lattice point in Idea-space (μ+σ).
  2) Form address vector e = μ_c + σ_p.
  3) Match e to a tokenizer row by comparing *distance profiles*
     (distances from the query to every catalog Idea vs distances from each
     tok_emb to every tok_emb) — then take the closest profile.
  4) User-facing output = that token id.

Controls:
  - direct_nn: argmin ||idea_e - tok_emb|| (fails if spaces are rotated)
  - lattice_nn_aligned: (c,p)→e then NN in *Idea* table (upper bound when spaces match)
  - bijection: (c,p)→ catalog id via stored map (oracle inventory)

```bash
cd python && python3 experiment_decode_distance.py --scales S M --n-seeds 5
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
from ideas.codebook import IdeaPositionCodebook
from statsutil import mean_ci_95

WORLDS = ["additive", "slot_dominates", "additive_hi_sep"]


def lattice_table(mu: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    c, d = mu.shape
    s = sigma.shape[0]
    out = np.zeros((c * s, d), dtype=np.float32)
    for i in range(c):
        for j in range(s):
            out[i * s + j] = mu[i] + sigma[j]
    return out


def nn_l2(x: np.ndarray, table: np.ndarray) -> np.ndarray:
    flat = x.reshape(-1, x.shape[-1]).astype(np.float32)
    a2 = (flat ** 2).sum(1, keepdims=True)
    b2 = (table ** 2).sum(1)
    dist = a2 + b2[None, :] - 2 * (flat @ table.T)
    return dist.argmin(1).reshape(x.shape[:-1])


def pairwise_dist_rows(a: np.ndarray, bank: np.ndarray) -> np.ndarray:
    """For each row of a, distances to every row of bank → (n, m)."""
    a = a.astype(np.float32)
    bank = bank.astype(np.float32)
    a2 = (a ** 2).sum(1, keepdims=True)
    b2 = (bank ** 2).sum(1)
    return np.sqrt(np.maximum(a2 + b2[None, :] - 2 * (a @ bank.T), 0.0))


def distance_profile_match(
    query_e: np.ndarray,
    idea_bank: np.ndarray,
    tok_bank: np.ndarray,
) -> np.ndarray:
    """
    Match each query by distance-profile against tok rows.
    idea_bank[j] and tok_bank[j] are paired catalog entries (same index = same address).
    Profile = distances to all catalog Idea points; compare to each token's
    distances to all tok_bank rows (same index order).
    """
    # query profiles vs idea catalog
    q_prof = pairwise_dist_rows(query_e, idea_bank)  # (n, V)
    # each token's profile vs tok catalog (V, V)
    tok_prof = pairwise_dist_rows(tok_bank, tok_bank)
    # for each query, find tok minimizing ||q_prof - tok_prof[k]||
    # (n, V, V) diffs is heavy; do chunked
    n, v = q_prof.shape
    pred = np.zeros(n, dtype=np.int64)
    # ||q - t_k||^2 = ||q||^2 + ||t_k||^2 - 2 q·t_k
    q2 = (q_prof ** 2).sum(1, keepdims=True)
    t2 = (tok_prof ** 2).sum(1)
    dots = q_prof @ tok_prof.T
    dist2 = q2 + t2[None, :] - 2 * dots
    return dist2.argmin(1)


def random_orthogonal(dim: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    a = rng.normal(0, 1, size=(dim, dim)).astype(np.float32)
    q, _ = np.linalg.qr(a)
    # ensure det>0 rotation-like
    if np.linalg.det(q) < 0:
        q[:, 0] *= -1
    return q.astype(np.float32)


def run_one(scale_name: str, world: str, seed: int) -> dict[str, Any]:
    scale = SCALES[scale_name]
    w = make_world(world, scale, seed)
    n_ideas, n_slots = w["n_ideas"], w["n_slots"]
    proto = w["prototypes"].astype(np.float32)  # "true" idea-space catalog (= tok in aligned case)
    gold_ids = np.arange(len(proto), dtype=np.int64)

    cb = IdeaPositionCodebook(n_ideas, n_slots).fit(proto, seed=seed, peel="auto")
    assert cb.mu is not None and cb.sigma is not None
    idea_bank = lattice_table(cb.mu, cb.sigma)
    cov = cb.catalog_coverage(proto)["coverage"]

    # Noisy idea_e queries from true addresses
    rng = np.random.default_rng(seed + 3)
    # sample each catalog address a few times with noise
    reps = 4
    true_ids = np.repeat(gold_ids, reps)
    idea_e = proto[true_ids] + 0.05 * rng.normal(0, 1, size=(len(true_ids), proto.shape[1])).astype(
        np.float32
    )

    # --- aligned tokenizer table (same space as idea prototypes) ---
    tok_aligned = proto.copy()

    # --- rotated tokenizer table (same pairwise geometry, different axes) ---
    q = random_orthogonal(proto.shape[1], seed + 17)
    tok_rotated = (proto @ q.T).astype(np.float32)

    # 1) idea_e → (c,p) in Idea-space
    enc = cb.encode(idea_e)
    pred_cp_ids = enc.cluster * n_slots + enc.slot
    e_hat = cb.compose(enc.cluster, enc.slot)

    # Map codebook (c,p) ids → world token ids via idea_bank NN to proto (aligned)
    # After auto_peel coverage~1, this is near-permutation.
    cp_to_world = nn_l2(idea_bank, proto)

    def acc(pred: np.ndarray, gold: np.ndarray) -> float:
        return float((pred == gold).mean())

    # Decoders
    # A) direct NN idea_e → tok (aligned / rotated)
    direct_aligned = nn_l2(idea_e, tok_aligned)
    direct_rotated = nn_l2(idea_e, tok_rotated)

    # B) lattice (c,p) → world via bijection through cp_to_world
    bijection = cp_to_world[pred_cp_ids]

    # C) (c,p)→e then direct NN into tok table
    lattice_nn_aligned = nn_l2(e_hat, tok_aligned)
    lattice_nn_rotated = nn_l2(e_hat, tok_rotated)

    # D) distance-profile match (idea bank vs tok bank, paired by world index order)
    # Use world-ordered idea vectors = proto as idea_bank_world for fair pairing with tok rows
    idea_bank_world = proto  # index i = world token i
    dist_aligned = distance_profile_match(e_hat, idea_bank_world, tok_aligned)
    dist_rotated = distance_profile_match(e_hat, idea_bank_world, tok_rotated)
    # Also from raw idea_e (before re-compose) — should be similar
    dist_from_raw_rot = distance_profile_match(idea_e, idea_bank_world, tok_rotated)

    return {
        "scale": scale_name,
        "world": world,
        "seed": seed,
        "peel_choice": cb.peel_choice,
        "catalog_coverage": float(cov),
        "cp_recovery_acc": acc(bijection, true_ids),  # idea_e→(c,p)→id
        "direct_nn_aligned": acc(direct_aligned, true_ids),
        "direct_nn_rotated": acc(direct_rotated, true_ids),
        "lattice_nn_aligned": acc(lattice_nn_aligned, true_ids),
        "lattice_nn_rotated": acc(lattice_nn_rotated, true_ids),
        "dist_profile_aligned": acc(dist_aligned, true_ids),
        "dist_profile_rotated": acc(dist_rotated, true_ids),
        "dist_profile_raw_rotated": acc(dist_from_raw_rot, true_ids),
        "chance": 1.0 / len(proto),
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
            / "experiment_decode_distance.json"
        ),
    )
    args = ap.parse_args()
    seeds = list(range(args.n_seeds))
    print(
        f"DECODE DISTANCE scales={args.scales} worlds={args.worlds} seeds={args.n_seeds}",
        flush=True,
    )
    t0 = time.time()
    runs: list[dict[str, Any]] = []
    for sn in args.scales:
        for world in args.worlds:
            for seed in seeds:
                r = run_one(sn, world, seed)
                print(
                    f"→ {sn}/{world}/s{seed}  "
                    f"cp={r['cp_recovery_acc']:.3f} "
                    f"dirA={r['direct_nn_aligned']:.3f} dirR={r['direct_nn_rotated']:.3f} "
                    f"distR={r['dist_profile_rotated']:.3f} "
                    f"cov={r['catalog_coverage']:.2f}",
                    flush=True,
                )
                runs.append(r)

    by: dict[str, list] = {}
    for r in runs:
        by.setdefault(f"{r['scale']}/{r['world']}", []).append(r)
    metrics = [
        "cp_recovery_acc",
        "direct_nn_aligned",
        "direct_nn_rotated",
        "lattice_nn_aligned",
        "lattice_nn_rotated",
        "dist_profile_aligned",
        "dist_profile_rotated",
        "dist_profile_raw_rotated",
        "catalog_coverage",
    ]
    summary = {
        k: {m: mean_ci_95([float(x[m]) for x in rs]) for m in metrics}
        for k, rs in sorted(by.items())
    }

    claims = []
    # When spaces aligned, direct NN works
    aligned_ok = [
        k for k, e in summary.items() if e["direct_nn_aligned"]["ci95_low"] > 0.9
    ]
    claims.append(
        {
            "claim": "direct NN works when spaces aligned (CI_low>0.9)",
            "supported": bool(aligned_ok),
            "supported_by": aligned_ok,
        }
    )
    # When rotated, direct NN fails (~chance)
    rotated_direct_fail = [
        k
        for k, e in summary.items()
        if e["direct_nn_rotated"]["ci95_high"] < 0.15
    ]
    claims.append(
        {
            "claim": "direct NN fails under rotation (CI_high<0.15)",
            "supported": bool(rotated_direct_fail),
            "supported_by": rotated_direct_fail,
        }
    )
    # Distance profile recovers under rotation
    dist_ok = [
        k
        for k, e in summary.items()
        if e["dist_profile_rotated"]["ci95_low"] > 0.9
    ]
    claims.append(
        {
            "claim": "distance-profile recovers under rotation (CI_low>0.9)",
            "supported": bool(dist_ok),
            "supported_by": dist_ok,
        }
    )
    # idea_e → (c,p) recovery
    cp_ok = [
        k for k, e in summary.items() if e["cp_recovery_acc"]["ci95_low"] > 0.9
    ]
    claims.append(
        {
            "claim": "idea_e→(c,p) recovery CI_low>0.9",
            "supported": bool(cp_ok),
            "supported_by": cp_ok,
        }
    )

    n = sum(1 for c in claims if c["supported"])
    overall = (
        "DECODE_DISTANCE_PASS"
        if n >= 3
        else ("DECODE_DISTANCE_MIXED" if n >= 2 else "DECODE_DISTANCE_FAIL")
    )
    verd = {"overall": overall, "n_supported": n, "n_claims": len(claims), "claims": claims}

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(
            {
                "title": "Distance decode: idea_e → (c,p) → token via distance profiles",
                "idea": (
                    "Map idea_e to (c,p) on the Idea lattice; match distance-to-distance "
                    "against tokenizer embeddings; output closest token. "
                    "Rotated tok table shows direct NN is random; profiles are not."
                ),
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
    print("\n=== means ===")
    for k, e in summary.items():
        print(
            f"{k:28s} cp={e['cp_recovery_acc']['mean']:.3f} "
            f"dirA={e['direct_nn_aligned']['mean']:.3f} "
            f"dirR={e['direct_nn_rotated']['mean']:.3f} "
            f"distR={e['dist_profile_rotated']['mean']:.3f}"
        )
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
