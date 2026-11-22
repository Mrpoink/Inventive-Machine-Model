#!/usr/bin/env python3
"""
Encoder geometry hunt (translation only).

Mythbusters ladder over peel / pca_kmeans / learned additive μ+σ.
Metrics: E1a address roundtrip, E3 recon cos/mse, separation, coverage,
holdout E1a/E3. No next-token.

See ENCODER_CONTRACT.md and PHASE_ENCODER_GEOMETRY.md.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from experiment_dynamics_ablation import l2_nn_ids
from experiment_phase1_real_emb import choose_type_holdout, load_glove
from experiment_phase2_text import build_vocab_glove, read_wikitext
from ideas.pca_maps import build_mapper
from statsutil import mean_ci_95


@dataclass(frozen=True)
class Rung:
    name: str
    method: str  # peel_kmeans | pca_kmeans | learned_additive
    n_ideas: int
    n_slots: int
    pca_dim: int = 16
    epochs: int = 0


def catalog_from_mu_sigma(mu: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    rows = []
    for c in range(len(mu)):
        for s in range(len(sigma)):
            rows.append(mu[c] + sigma[s])
    return np.stack(rows, axis=0).astype(np.float32)


def encode_joint(x: np.ndarray, mu: np.ndarray, sigma: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Hard joint assign argmin_{c,s} ||x - mu_c - sigma_s||."""
    # (N, C, S) expensive if large — do per batch of c
    n, d = x.shape
    c_n, s_n = len(mu), len(sigma)
    best_d = np.full(n, np.inf, dtype=np.float64)
    best_c = np.zeros(n, dtype=np.int64)
    best_s = np.zeros(n, dtype=np.int64)
    # for each slot, compare to all cabinets: x - sigma_s vs mu
    for s in range(s_n):
        resid = x - sigma[s]
        # dist to each mu
        r2 = (resid ** 2).sum(1, keepdims=True)
        m2 = (mu ** 2).sum(1)
        d2 = r2 + m2 - 2 * (resid @ mu.T)
        c = d2.argmin(1)
        dmin = d2[np.arange(n), c]
        take = dmin < best_d
        best_d[take] = dmin[take]
        best_c[take] = c[take]
        best_s[take] = s
    composed = mu[best_c] + sigma[best_s]
    return best_c, best_s, composed.astype(np.float32)


def eval_geometry(
    x: np.ndarray,
    clusters: np.ndarray,
    slots: np.ndarray,
    composed: np.ndarray,
    catalog: np.ndarray,
    n_slots: int,
    holdout: set[int],
) -> dict[str, float]:
    addr = clusters * n_slots + slots
    pred_addr = l2_nn_ids(composed, catalog)
    e1a = float((pred_addr == addr).mean())

    # recon
    xn = x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-8)
    cn = composed / (np.linalg.norm(composed, axis=1, keepdims=True) + 1e-8)
    cos = float((xn * cn).sum(1).mean())
    mse = float(((x - composed) ** 2).mean())

    # separation: mean nearest-other catalog L2 / mean within-drawer radius
    # within: distance emb to its compose
    within = np.sqrt(((x - composed) ** 2).sum(1) + 1e-12)
    # between: for each catalog row, min dist to other catalog rows
    c2 = (catalog ** 2).sum(1, keepdims=True)
    dcat = c2 + c2.T - 2 * (catalog @ catalog.T)
    np.fill_diagonal(dcat, np.inf)
    nn_other = np.sqrt(dcat.min(1) + 1e-12)
    sep = float(nn_other.mean() / (within.mean() + 1e-8))

    n_unique = len(np.unique(addr))
    coverage = n_unique / max(len(catalog), 1)
    vocab_cov = n_unique / max(len(x), 1)
    _, counts = np.unique(addr, return_counts=True)
    mean_drawer = float(counts.mean())

    hold_l = list(holdout)
    seen = np.array([i for i in range(len(x)) if i not in holdout])
    un = np.array(hold_l) if hold_l else np.array([], dtype=np.int64)

    def subset_e1a(ids: np.ndarray) -> float:
        if len(ids) == 0:
            return float("nan")
        return float((pred_addr[ids] == addr[ids]).mean())

    def subset_cos(ids: np.ndarray) -> float:
        if len(ids) == 0:
            return float("nan")
        return float((xn[ids] * cn[ids]).sum(1).mean())

    return {
        "E1a_address_roundtrip": e1a,
        "E1a_seen": subset_e1a(seen),
        "E1a_unseen": subset_e1a(un),
        "E3_cos": cos,
        "E3_cos_seen": subset_cos(seen),
        "E3_cos_unseen": subset_cos(un),
        "E3_mse": mse,
        "separation_ratio": sep,
        "n_unique_addr": float(n_unique),
        "catalog_fill": float(coverage),
        "vocab_addr_frac": float(vocab_cov),
        "mean_tokens_per_addr": mean_drawer,
        "n_catalog": float(len(catalog)),
    }


class LearnedAdditive(nn.Module):
    def __init__(self, n_ideas: int, n_slots: int, dim: int, seed: int):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.mu = nn.Parameter(torch.randn(n_ideas, dim, generator=g) * 0.1)
        self.sigma = nn.Parameter(torch.randn(n_slots, dim, generator=g) * 0.1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # x (B,D) — hard assign in no-grad, recon with params
        with torch.no_grad():
            # (B, C, S) via loop on S for memory
            b = x.shape[0]
            best = torch.full((b,), float("inf"), device=x.device)
            best_c = torch.zeros(b, dtype=torch.long, device=x.device)
            best_s = torch.zeros(b, dtype=torch.long, device=x.device)
            for s in range(self.sigma.shape[0]):
                resid = x - self.sigma[s]
                d2 = (
                    (resid ** 2).sum(-1, keepdim=True)
                    + (self.mu ** 2).sum(-1)
                    - 2 * (resid @ self.mu.T)
                )
                c = d2.argmin(-1)
                dmin = d2[torch.arange(b, device=x.device), c]
                take = dmin < best
                best = torch.where(take, dmin, best)
                best_c = torch.where(take, c, best_c)
                best_s = torch.where(take, torch.full_like(best_s, s), best_s)
        composed = self.mu[best_c] + self.sigma[best_s]
        return best_c, best_s, composed


def fit_learned(
    x: np.ndarray, n_ideas: int, n_slots: int, epochs: int, seed: int, device: torch.device
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    model = LearnedAdditive(n_ideas, n_slots, x.shape[1], seed).to(device)
    # init mu with kmeans-ish random subset
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(x), size=min(n_ideas, len(x)), replace=False)
    with torch.no_grad():
        model.mu.copy_(torch.tensor(x[idx], device=device))
        model.sigma.zero_()
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-5)
    loader = DataLoader(
        TensorDataset(torch.tensor(x, dtype=torch.float32)),
        batch_size=min(512, len(x)),
        shuffle=True,
    )
    model.train()
    for _ in range(epochs):
        for (batch,) in loader:
            batch = batch.to(device)
            _, _, comp = model(batch)
            loss = F.mse_loss(comp, batch)
            # mild push: separate mus
            mu = model.mu
            # penalize tiny pairwise distances
            d = torch.cdist(mu, mu)
            d = d + torch.eye(len(mu), device=device) * 1e6
            sep_loss = F.relu(0.5 - d).mean()
            opt.zero_grad(set_to_none=True)
            (loss + 0.01 * sep_loss).backward()
            opt.step()
    model.eval()
    with torch.no_grad():
        mu = model.mu.detach().cpu().numpy().astype(np.float32)
        sigma = model.sigma.detach().cpu().numpy().astype(np.float32)
    c, s, comp = encode_joint(x, mu, sigma)
    return c, s, comp, mu, sigma


def run_rung(
    rung: Rung, emb: np.ndarray, holdout: set[int], device: torch.device, seed: int
) -> dict[str, float]:
    if rung.method in ("peel_kmeans", "pca_kmeans"):
        mapper = build_mapper(
            rung.method, rung.n_ideas, rung.n_slots, pca_dim=rung.pca_dim
        )
        mapper.fit(emb, seed=seed)
        enc = mapper.encode(emb)
        c = enc.cluster.astype(np.int64)
        s = enc.slot.astype(np.int64)
        comp = enc.embedding.astype(np.float32)
        n_slots = int(mapper.n_slots)
        if hasattr(mapper, "composed_catalog"):
            catalog = mapper.composed_catalog()
        else:
            assert mapper.mu is not None and mapper.sigma is not None
            catalog = catalog_from_mu_sigma(mapper.mu, mapper.sigma)
        metrics = eval_geometry(emb, c, s, comp, catalog, n_slots, holdout)
    elif rung.method == "learned_additive":
        c, s, comp, mu, sigma = fit_learned(
            emb, rung.n_ideas, rung.n_slots, rung.epochs, seed, device
        )
        catalog = catalog_from_mu_sigma(mu, sigma)
        metrics = eval_geometry(emb, c, s, comp, catalog, sigma.shape[0], holdout)
    else:
        raise ValueError(rung.method)
    metrics.update(
        {
            "method": rung.method,  # type: ignore
            "n_ideas": float(rung.n_ideas),
            "n_slots": float(rung.n_slots),
            "rung": rung.name,  # type: ignore
            "capacity": float(rung.n_ideas * rung.n_slots),
            "capacity_ge_v": float(rung.n_ideas * rung.n_slots >= len(emb)),
        }
    )
    return metrics


def default_ladder(v: int, epochs: int) -> list[Rung]:
    """Standard → escalate C,S → capacity≥V → learned parallel."""
    rungs: list[Rung] = []
    # standard
    for method in ("peel_kmeans", "pca_kmeans"):
        rungs.append(Rung(f"{method}_c64_s8", method, 64, 8, 16, 0))
    # escalate capacity
    grid = [(64, 8), (128, 8), (128, 16), (256, 16), (512, 16)]
    # ensure last has C*S >= V
    need_c = int(np.ceil(v / 16))
    grid.append((max(need_c, 64), 16))
    for c, s in grid:
        for method in ("peel_kmeans", "pca_kmeans", "learned_additive"):
            name = f"{method}_c{c}_s{s}"
            if any(r.name == name for r in rungs):
                continue
            rungs.append(
                Rung(
                    name,
                    method,
                    c,
                    s,
                    16,
                    epochs if method == "learned_additive" else 0,
                )
            )
    return rungs


def main() -> None:
    ap = argparse.ArgumentParser()
    root = Path(__file__).resolve().parents[1]
    ap.add_argument("--glove", default=str(root / "data" / "glove" / "glove.6B.50d.txt"))
    ap.add_argument("--wikitext-dir", default=str(root / "data" / "wikitext-2-raw"))
    ap.add_argument("--max-vocab", type=int, default=1000)
    ap.add_argument("--glove-max", type=int, default=40000)
    ap.add_argument("--min-freq", type=int, default=5)
    ap.add_argument("--holdout-frac", type=float, default=0.05)
    ap.add_argument("--n-seeds", type=int, default=2)
    ap.add_argument("--learned-epochs", type=int, default=40)
    ap.add_argument("--smoke", action="store_true", help="tiny ladder")
    ap.add_argument(
        "--out",
        default=str(root / "public" / "data" / "experiment_encoder_geometry_hunt.json"),
    )
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"ENCODER GEOMETRY HUNT device={device}", flush=True)
    t0 = time.time()

    g_words, g_emb = load_glove(Path(args.glove), args.glove_max)
    wt = Path(args.wikitext_dir)
    train_toks = read_wikitext(wt / "wiki.train.raw")
    words, emb, _ = build_vocab_glove(
        train_toks, g_words, g_emb, args.max_vocab, args.min_freq
    )
    v = len(words)
    print(f"vocab={v}", flush=True)

    if args.smoke:
        ladder = [
            Rung("peel_c32_s4", "peel_kmeans", 32, 4),
            Rung("pca_c32_s4", "pca_kmeans", 32, 4, 8),
            Rung("learned_c32_s4", "learned_additive", 32, 4, 8, 15),
            Rung("peel_c128_s16", "peel_kmeans", 128, 16),
            Rung("learned_c128_s16", "learned_additive", 128, 16, 8, 15),
        ]
    else:
        ladder = default_ladder(v, args.learned_epochs)

    all_runs = []
    for seed in range(args.n_seeds):
        holdout = choose_type_holdout(v, args.holdout_frac, seed)
        print(f"seed {seed} holdout={len(holdout)} rungs={len(ladder)}", flush=True)
        for rung in ladder:
            print(f"  {rung.name}…", flush=True)
            try:
                m = run_rung(rung, emb, holdout, device, seed)
            except Exception as e:
                print(f"    FAIL {e}", flush=True)
                m = {
                    "rung": rung.name,
                    "method": rung.method,
                    "error": str(e),
                    "E1a_address_roundtrip": float("nan"),
                    "E3_cos": float("nan"),
                }
            m["seed"] = seed
            print(
                f"    E1a={m.get('E1a_address_roundtrip', float('nan')):.3f} "
                f"cos={m.get('E3_cos', float('nan')):.3f} "
                f"sep={m.get('separation_ratio', float('nan')):.2f} "
                f"unique={m.get('n_unique_addr', float('nan')):.0f}/"
                f"{m.get('n_catalog', float('nan')):.0f}",
                flush=True,
            )
            all_runs.append(m)

    by: dict[str, list] = {}
    for r in all_runs:
        by.setdefault(str(r.get("rung")), []).append(r)
    keys = [
        "E1a_address_roundtrip",
        "E1a_seen",
        "E1a_unseen",
        "E3_cos",
        "E3_cos_seen",
        "E3_cos_unseen",
        "E3_mse",
        "separation_ratio",
        "n_unique_addr",
        "vocab_addr_frac",
        "mean_tokens_per_addr",
    ]
    summary = {}
    for k, rs in sorted(by.items()):
        summary[k] = {
            m: mean_ci_95([float(x[m]) for x in rs if x.get(m) == x.get(m)])
            for m in keys
            if any(x.get(m) == x.get(m) for x in rs)
        }

    def g(rung: str, metric: str) -> float:
        if rung not in summary or metric not in summary[rung]:
            return float("nan")
        return summary[rung][metric]["mean"]

    # best by E3_cos among finite
    scored = [(g(r, "E3_cos"), g(r, "E1a_address_roundtrip"), r) for r in summary]
    scored = [t for t in scored if t[0] == t[0]]
    scored.sort(reverse=True)
    best = scored[0] if scored else (float("nan"), float("nan"), "")
    e1_pass = [r for r in summary if g(r, "E1a_address_roundtrip") >= 0.95]
    cos_pass = [r for r in summary if g(r, "E3_cos") >= 0.85]

    if e1_pass and cos_pass:
        overall = "ENCODER_GEOM_PASS"
    elif cos_pass or (best[0] == best[0] and best[0] >= 0.7):
        overall = "ENCODER_GEOM_PARTIAL"
    else:
        overall = "ENCODER_GEOM_FAIL"

    verd = {
        "overall": overall,
        "best_rung": best[2],
        "best_E3_cos": best[0],
        "best_E1a": best[1],
        "rungs_E1a_ge_0.95": e1_pass,
        "rungs_E3_cos_ge_0.85": cos_pass,
        "bars": {"E1a": 0.95, "E3_cos": 0.85},
    }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(
            {
                "title": "Encoder geometry hunt (Mythbusters ladder)",
                "config": vars(args) | {"device": str(device), "vocab": v},
                "verdict": verd,
                "summary": summary,
                "runs": all_runs,
                "elapsed_seconds": time.time() - t0,
            },
            indent=2,
            default=str,
        )
    )
    print("\n=== VERDICT ===")
    print(json.dumps(verd, indent=2))
    print("=== top rungs by E3_cos ===")
    for cos, e1a, r in scored[:8]:
        print(f"  {r:40s} cos={cos:.3f} E1a={e1a:.3f}")
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
