#!/usr/bin/env python3
"""
Loop 1 — Emb↔Idea↔Emb under honest invent pressure.

Fit peel lattice on SEEN tokens only (holdout never shapes μ,σ).
Then for holdout embeddings measure:
  A) assign: nearest existing (c,s) compose  → recon / address
  B) spawn: pick best slot s, set μ_new = x - σ_s (new cabinet) → recon

Goal: seamless translate for points the lattice never trained on.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from experiment_phase1_real_emb import choose_type_holdout, load_glove
from experiment_phase2_text import build_vocab_glove, read_wikitext
from ideas.codebook import IdeaPositionCodebook


def cos_row(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    an = a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-8)
    bn = b / (np.linalg.norm(b, axis=1, keepdims=True) + 1e-8)
    return (an * bn).sum(1)


def encode_joint(x: np.ndarray, mu: np.ndarray, sigma: np.ndarray):
    n = len(x)
    best_d = np.full(n, np.inf)
    best_c = np.zeros(n, dtype=np.int64)
    best_s = np.zeros(n, dtype=np.int64)
    for s in range(len(sigma)):
        resid = x - sigma[s]
        d2 = (
            (resid ** 2).sum(1, keepdims=True)
            + (mu ** 2).sum(1)
            - 2 * (resid @ mu.T)
        )
        c = d2.argmin(1)
        dmin = d2[np.arange(n), c]
        take = dmin < best_d
        best_d[take] = dmin[take]
        best_c[take] = c[take]
        best_s[take] = s
    comp = mu[best_c] + sigma[best_s]
    return best_c, best_s, comp.astype(np.float32)


def spawn_cabinets(x: np.ndarray, mu: np.ndarray, sigma: np.ndarray):
    """For each x, choose s minimizing ||x - (μ* + σ_s)|| after μ* := x-σ_s (exact recon)."""
    # Exact: μ_new = x - σ_s ⇒ compose = x always. Pick s that keeps μ_new near existing mus
    # for "seamless" — prefer s maximizing cos(μ_new, nearest old μ) or min ||μ_new|| jump
    n = len(x)
    c_new = np.arange(len(mu), len(mu) + n)  # virtual ids
    best_s = np.zeros(n, dtype=np.int64)
    mu_new = np.zeros((n, x.shape[1]), dtype=np.float32)
    scores = np.full(n, -np.inf)
    mu_n = mu / (np.linalg.norm(mu, axis=1, keepdims=True) + 1e-8)
    for s in range(len(sigma)):
        mstar = x - sigma[s]
        mn = mstar / (np.linalg.norm(mstar, axis=1, keepdims=True) + 1e-8)
        # similarity to nearest existing cabinet
        sim = (mn @ mu_n.T).max(1)
        take = sim > scores
        scores[take] = sim[take]
        best_s[take] = s
        mu_new[take] = mstar[take]
    comp = mu_new + sigma[best_s]
    return c_new, best_s, comp.astype(np.float32), mu_new


def eval_set(x: np.ndarray, comp: np.ndarray, label: str) -> dict[str, float]:
    c = cos_row(x, comp)
    return {
        f"{label}_cos_mean": float(c.mean()),
        f"{label}_cos_p10": float(np.quantile(c, 0.1)),
        f"{label}_mse": float(((x - comp) ** 2).mean()),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    root = Path(__file__).resolve().parents[1]
    ap.add_argument("--glove", default=str(root / "data" / "glove" / "glove.6B.50d.txt"))
    ap.add_argument("--wikitext-dir", default=str(root / "data" / "wikitext-2-raw"))
    ap.add_argument("--max-vocab", type=int, default=1000)
    ap.add_argument("--glove-max", type=int, default=40000)
    ap.add_argument("--min-freq", type=int, default=5)
    ap.add_argument("--holdout-frac", type=float, default=0.1)
    ap.add_argument("--n-seeds", type=int, default=2)
    ap.add_argument("--fixed-cs", default="256,16")
    ap.add_argument(
        "--out",
        default=str(root / "public" / "data" / "experiment_emb_idea_emb_loop1.json"),
    )
    args = ap.parse_args()

    print("LOOP1 emb↔idea↔emb seen-fit + holdout assign/spawn", flush=True)
    t0 = time.time()
    ni, ns = map(int, args.fixed_cs.split(","))
    g_words, g_emb = load_glove(Path(args.glove), args.glove_max)
    train_toks = read_wikitext(Path(args.wikitext_dir) / "wiki.train.raw")
    words, emb, _ = build_vocab_glove(
        train_toks, g_words, g_emb, args.max_vocab, args.min_freq
    )

    runs = []
    for seed in range(args.n_seeds):
        holdout = choose_type_holdout(len(words), args.holdout_frac, seed)
        seen_idx = np.array([i for i in range(len(words)) if i not in holdout])
        hold_idx = np.array(sorted(holdout))
        cb = IdeaPositionCodebook(ni, ns).fit(emb[seen_idx], seed=seed, peel="auto")
        assert cb.mu is not None and cb.sigma is not None
        mu, sigma = cb.mu, cb.sigma

        # seen translate
        cs, ss, comps = encode_joint(emb[seen_idx], mu, sigma)
        seen_m = eval_set(emb[seen_idx], comps, "seen_assign")
        # holdout assign (no spawn)
        ch, sh, comph = encode_joint(emb[hold_idx], mu, sigma)
        hold_a = eval_set(emb[hold_idx], comph, "hold_assign")
        # holdout spawn
        _, sp_s, comp_sp, mu_new = spawn_cabinets(emb[hold_idx], mu, sigma)
        hold_s = eval_set(emb[hold_idx], comp_sp, "hold_spawn")
        # after spawn, address roundtrip on expanded lattice
        mu2 = np.concatenate([mu, mu_new], axis=0)
        c2, s2, c2comp = encode_joint(emb[hold_idx], mu2, sigma)
        # should recover near exact
        hold_rt = eval_set(emb[hold_idx], c2comp, "hold_spawn_reencode")

        row = {
            "seed": seed,
            "n_seen": float(len(seen_idx)),
            "n_hold": float(len(hold_idx)),
            "n_mu_fit": float(len(mu)),
            **seen_m,
            **hold_a,
            **hold_s,
            **hold_rt,
            "spawn_beats_assign_cos": float(
                hold_s["hold_spawn_cos_mean"] - hold_a["hold_assign_cos_mean"]
            ),
        }
        print(
            f"seed {seed}: seen_cos={row['seen_assign_cos_mean']:.3f} "
            f"hold_assign={row['hold_assign_cos_mean']:.3f} "
            f"hold_spawn={row['hold_spawn_cos_mean']:.3f} "
            f"reenc={row['hold_spawn_reencode_cos_mean']:.3f}",
            flush=True,
        )
        runs.append(row)

    def m(key: str) -> float:
        return float(np.mean([r[key] for r in runs]))

    spawn_win = m("hold_spawn_cos_mean") >= 0.95
    assign_ok = m("hold_assign_cos_mean") >= 0.75
    overall = (
        "LOOP1_SPAWN_SEAMLESS"
        if spawn_win
        else "LOOP1_ASSIGN_PARTIAL"
        if assign_ok
        else "LOOP1_HOLD_FAIL"
    )
    verd = {
        "loop": 1,
        "overall": overall,
        "seen_assign_cos": m("seen_assign_cos_mean"),
        "hold_assign_cos": m("hold_assign_cos_mean"),
        "hold_spawn_cos": m("hold_spawn_cos_mean"),
        "hold_spawn_reencode_cos": m("hold_spawn_reencode_cos_mean"),
        "next": (
            "Loop2: invent embeddings on UNUSED (c,s) / new μ without gold token; "
            "verify emb↔idea↔emb identity for invented rows + mix with real vocab"
        ),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(
            {"title": "Loop1 emb-idea-emb holdout assign vs spawn", "verdict": verd, "runs": runs, "config": vars(args), "elapsed": time.time() - t0},
            indent=2,
        )
    )
    print("\n=== LOOP1 VERDICT ===")
    print(json.dumps(verd, indent=2))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
