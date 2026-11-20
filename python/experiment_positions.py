#!/usr/bin/env python3
"""
Step 2 — shared position (drawer) hand, given Idea labels.

Given each point's Idea id (oracle or Step-1 peel), fit shared drawers σ_s
and score: prefer-true-slot, compose cosine, slot Hungarian.

```bash
cd python && python3 experiment_positions.py --scales S M --n-seeds 5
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
from shared_slot_tokenizers import RadialSlotTokenizer, ResidualVQTokenizer
from statsutil import mean_ci_95

HANDS = ["labeled_residual", "residual_vq", "radial"]
IDEA_SOURCES = ["oracle", "auto_peel", "alt_slot_first", "alt_minimize"]
WORLDS = ["additive", "slot_dominates", "close_cabinets", "additive_hi_sep"]


def _auto_peel_ideas(
    x: np.ndarray, n_ideas: int, n_slots: int, seed: int
) -> np.ndarray:
    cands = []
    for slot_first in (False, True):
        mu, lab = _alt_minimize(x, n_ideas, n_slots, seed=seed, slot_first=slot_first)
        resid = x - mu[lab]
        if float((resid ** 2).sum()) < 1e-10:
            err = 0.0
        else:
            sigma, slot_lab = _kmeans(resid, n_slots, seed=seed + 3)
            err = float(((x - (mu[lab] + sigma[slot_lab])) ** 2).mean())
        cands.append((err, lab))
    return min(cands, key=lambda t: t[0])[1]


def _align_slots(
    sigma: np.ndarray, pred_slots: np.ndarray, true_slots: np.ndarray
) -> np.ndarray:
    """Permute σ rows so slot ids match true slots (Hungarian on contingency)."""
    k = sigma.shape[0]
    conf = np.zeros((k, k), dtype=np.int64)
    for p, t in zip(pred_slots.tolist(), true_slots.tolist()):
        if 0 <= p < k and 0 <= t < k:
            conf[t, p] += 1
    # greedy: true_row → pred_col
    mapping = np.zeros(k, dtype=np.int64)  # new_index(true) <- old pred
    used = set()
    flat = [((t, p), int(conf[t, p])) for t in range(k) for p in range(k)]
    assigned_t = set()
    for (t, p), _v in sorted(flat, key=lambda z: -z[1]):
        if t in assigned_t or p in used:
            continue
        mapping[t] = p
        assigned_t.add(t)
        used.add(p)
    for t in range(k):
        if t not in assigned_t:
            for p in range(k):
                if p not in used:
                    mapping[t] = p
                    used.add(p)
                    break
    return sigma[mapping].astype(np.float32)


class LabeledResidualHand:
    """Step-2 hand: μ from Idea labels; shared σ from residual k-means."""

    def __init__(self, n_ideas: int, n_slots: int):
        self.n_ideas = n_ideas
        self.n_slots = n_slots
        self.mu: np.ndarray | None = None
        self.sigma: np.ndarray | None = None

    def fit(
        self,
        x: np.ndarray,
        idea_labels: np.ndarray,
        seed: int = 0,
        true_slots: np.ndarray | None = None,
    ) -> "LabeledResidualHand":
        x = x.astype(np.float32)
        self.mu = np.zeros((self.n_ideas, x.shape[1]), dtype=np.float32)
        for j in range(self.n_ideas):
            m = idea_labels == j
            self.mu[j] = x[m].mean(axis=0) if m.any() else x[j % len(x)]
        resid = x - self.mu[idea_labels]
        self.sigma, pred_s = _kmeans(resid, self.n_slots, seed=seed)
        if true_slots is not None:
            self.sigma = _align_slots(self.sigma, pred_s, true_slots)
        return self

    def encode(self, x: np.ndarray):
        assert self.mu is not None and self.sigma is not None
        d2 = ((x[:, None, :] - self.mu[None, :, :]) ** 2).sum(axis=2)
        c = d2.argmin(axis=1)
        resid = x - self.mu[c]
        r2 = ((resid[:, None, :] - self.sigma[None, :, :]) ** 2).sum(axis=2)
        s = r2.argmin(axis=1)

        class _E:
            pass

        e = _E()
        e.cluster, e.slot = c, s
        e.embedding = self.mu[c] + self.sigma[s]
        return e

    def compose(self, clusters: np.ndarray, slots: np.ndarray) -> np.ndarray:
        assert self.mu is not None and self.sigma is not None
        return self.mu[clusters] + self.sigma[slots]


def _idea_labels_on_samples(
    source: str, world: dict[str, Any], seed: int
) -> tuple[np.ndarray, float]:
    x = world["features"]
    true = world["true_ideas"]
    c, s = world["n_ideas"], world["n_slots"]
    if source == "oracle":
        return true.copy(), 1.0
    proto = world["prototypes"]
    if source == "auto_peel":
        lab_p = _auto_peel_ideas(proto, c, s, seed)
    elif source == "alt_slot_first":
        _, lab_p = _alt_minimize(proto, c, s, seed=seed, slot_first=True)
    elif source == "alt_minimize":
        _, lab_p = _alt_minimize(proto, c, s, seed=seed, slot_first=False)
    else:
        raise ValueError(source)
    mu = np.zeros((c, proto.shape[1]), dtype=np.float32)
    for j in range(c):
        m = lab_p == j
        mu[j] = proto[m].mean(axis=0) if m.any() else proto[j]
    d2 = ((x[:, None, :] - mu[None, :, :]) ** 2).sum(axis=2)
    lab = d2.argmin(axis=1).astype(np.int64)
    return lab, hungarian_accuracy(lab, true, c)


def _fit_hand(
    hand: str,
    x: np.ndarray,
    idea_lab: np.ndarray,
    n_ideas: int,
    n_slots: int,
    seed: int,
    true_slots: np.ndarray | None = None,
):
    if hand == "labeled_residual":
        return LabeledResidualHand(n_ideas, n_slots).fit(
            x, idea_lab, seed=seed, true_slots=true_slots
        )
    if hand == "residual_vq":
        tok = ResidualVQTokenizer(n_ideas, n_slots).fit(x, seed=seed)
        mu = np.zeros_like(tok.mu)
        for j in range(n_ideas):
            m = idea_lab == j
            mu[j] = x[m].mean(axis=0) if m.any() else tok.mu[j]
        tok.mu = mu
        # re-encode residuals with snapped μ, align σ to true slots if given
        resid = x - tok.mu[idea_lab]
        sigma, pred_s = _kmeans(resid, n_slots, seed=seed + 1)
        tok.sigma = (
            _align_slots(sigma, pred_s, true_slots) if true_slots is not None else sigma
        )
        return tok
    if hand == "radial":
        tok = RadialSlotTokenizer(n_ideas, n_slots).fit(x, seed=seed)
        mu = np.zeros_like(tok.mu)
        for j in range(n_ideas):
            m = idea_lab == j
            mu[j] = x[m].mean(axis=0) if m.any() else tok.mu[j]
        tok.mu = mu
        return tok
    raise ValueError(hand)


def _slot_metrics(
    tok, features: np.ndarray, true_ideas: np.ndarray, true_slots: np.ndarray, n_slots: int
) -> dict[str, float]:
    enc = tok.encode(features)
    prefer = []
    cos = []
    for i in range(len(features)):
        c = int(true_ideas[i])
        s = int(true_slots[i])
        e_true = tok.compose(np.array([c]), np.array([s]))[0]
        d_true = float(np.linalg.norm(features[i] - e_true))
        ok = all(
            np.linalg.norm(features[i] - tok.compose(np.array([c]), np.array([s2]))[0])
            > d_true
            for s2 in range(n_slots)
            if s2 != s
        )
        prefer.append(1.0 if ok else 0.0)
        cos.append(
            float(
                np.dot(features[i], e_true)
                / (np.linalg.norm(features[i]) * np.linalg.norm(e_true) + 1e-8)
            )
        )
    return {
        "prefer_true_slot": float(np.mean(prefer)),
        "compose_cosine": float(np.mean(cos)),
        "slot_hungarian": float(hungarian_accuracy(enc.slot, true_slots, n_slots)),
    }


def run_one(
    scale_name: str, world_kind: str, idea_source: str, hand: str, seed: int
) -> dict[str, Any]:
    scale = SCALES[scale_name]
    world = make_world(world_kind, scale, seed)
    idea_lab, idea_h = _idea_labels_on_samples(idea_source, world, seed)
    tok = _fit_hand(
        hand,
        world["features"],
        idea_lab,
        world["n_ideas"],
        world["n_slots"],
        seed,
        true_slots=world["true_slots"],
    )
    metrics = _slot_metrics(
        tok, world["features"], world["true_ideas"], world["true_slots"], world["n_slots"]
    )
    return {
        "scale": scale_name,
        "world": world_kind,
        "idea_source": idea_source,
        "hand": hand,
        "seed": seed,
        "idea_hungarian": idea_h,
        **metrics,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scales", nargs="+", default=["S", "M"])
    ap.add_argument("--worlds", nargs="+", default=WORLDS)
    ap.add_argument("--idea-sources", nargs="+", default=IDEA_SOURCES)
    ap.add_argument("--hands", nargs="+", default=HANDS)
    ap.add_argument("--n-seeds", type=int, default=5)
    ap.add_argument(
        "--out",
        default=str(
            Path(__file__).resolve().parents[1]
            / "public"
            / "data"
            / "experiment_positions.json"
        ),
    )
    args = ap.parse_args()
    seeds = list(range(args.n_seeds))
    print(
        f"STEP2 POSITIONS scales={args.scales} worlds={args.worlds} "
        f"ideas={args.idea_sources} hands={args.hands}"
    )
    t0 = time.time()
    runs: list[dict[str, Any]] = []
    for sn in args.scales:
        for world in args.worlds:
            for src in args.idea_sources:
                for hand in args.hands:
                    for seed in seeds:
                        r = run_one(sn, world, src, hand, seed)
                        print(
                            f"→ {sn}/{world}/{src}/{hand}/s{seed}  "
                            f"ideaH={r['idea_hungarian']:.3f} "
                            f"prefer={r['prefer_true_slot']:.3f} "
                            f"cos={r['compose_cosine']:.3f} "
                            f"slotH={r['slot_hungarian']:.3f}",
                            flush=True,
                        )
                        runs.append(r)
    by: dict[str, list] = {}
    for r in runs:
        key = f"{r['scale']}/{r['world']}/{r['idea_source']}/{r['hand']}"
        by.setdefault(key, []).append(r)
    summary = {
        key: {
            m: mean_ci_95([float(x[m]) for x in rs])
            for m in ("idea_hungarian", "prefer_true_slot", "compose_cosine", "slot_hungarian")
        }
        for key, rs in sorted(by.items())
    }
    claims = []
    for hand in ("labeled_residual", "residual_vq"):
        good = []
        for key, e in summary.items():
            if f"/oracle/{hand}" not in key:
                continue
            if e["prefer_true_slot"]["ci95_low"] > 0.7:
                good.append(key)
        claims.append(
            {
                "claim": f"oracle Ideas + {hand}: prefer_true_slot CI_low>0.7",
                "supported": bool(good),
                "supported_by": good,
            }
        )
    peel_ok = []
    for sn in args.scales:
        for world in ("additive", "slot_dominates"):
            key = f"{sn}/{world}/auto_peel/labeled_residual"
            if key in summary and summary[key]["prefer_true_slot"]["mean"] > 0.7:
                peel_ok.append(key)
    claims.append(
        {
            "claim": "auto_peel + labeled_residual prefer mean>0.7 on additive/slot_dominates",
            "supported": bool(peel_ok),
            "supported_by": peel_ok,
        }
    )
    radial_weak = []
    for key, e in summary.items():
        if "/oracle/radial" not in key:
            continue
        if e["prefer_true_slot"]["mean"] + 0.15 < summary.get(
            key.replace("/radial", "/labeled_residual"), {}
        ).get("prefer_true_slot", {}).get("mean", 1.0):
            radial_weak.append(key)
    claims.append(
        {
            "claim": "radial prefer weaker than labeled_residual under oracle Ideas",
            "supported": bool(radial_weak),
            "supported_by": radial_weak,
        }
    )
    n = sum(1 for c in claims if c["supported"])
    verd = {
        "overall": "POSITION_HAND_PASS" if n >= 3 else "POSITION_HAND_MIXED",
        "n_supported": n,
        "n_claims": len(claims),
        "claims": claims,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(
            {
                "title": "Step 2 — shared position hand given Ideas",
                "method_doc": "METHOD.md",
                "config": {
                    "scales": args.scales,
                    "worlds": args.worlds,
                    "idea_sources": args.idea_sources,
                    "hands": args.hands,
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
    print("\n=== prefer means (oracle / auto_peel × labeled_residual) ===")
    for key, e in summary.items():
        if key.endswith("/labeled_residual") and (
            "/oracle/" in key or "/auto_peel/" in key
        ):
            print(
                f"{key:55s} prefer={e['prefer_true_slot']['mean']:.3f} "
                f"ideaH={e['idea_hungarian']['mean']:.3f}"
            )
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
