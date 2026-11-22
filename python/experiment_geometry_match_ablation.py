#!/usr/bin/env python3
"""
Battery: known techniques for matching / aligning unclear geometries.

Align token GloVe rows X with Idea-composed vectors Y=compose(Φ(X)),
then measure recover + Wiki S0-in-aligned-space + seen/unseen token recover.

Techniques: identity, centering, procrustes, linear_lstsq, cca, mlp, infonce,
sinkhorn_barycentric.

See PHASE_GEOMETRY_MATCH.md.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from experiment_dynamics_ablation import l2_nn_ids, split_windows
from experiment_phase1_real_emb import choose_type_holdout, load_glove
from experiment_phase2_text import build_vocab_glove, read_wikitext, tokens_to_windows
from ideas.pca_maps import build_mapper
from statsutil import mean_ci_95

TECHNIQUES = [
    "identity",
    "center",
    "procrustes",
    "linear_lstsq",
    "cca",
    "mlp",
    "infonce",
    "sinkhorn",
]


def self_recover(queries: np.ndarray, table: np.ndarray) -> float:
    pred = l2_nn_ids(queries, table)
    return float((pred == np.arange(len(queries))).mean())


def s0_of_seq(seq: np.ndarray, states: np.ndarray, emb: np.ndarray) -> float:
    x = states[:, :-1].reshape(-1, states.shape[-1])
    cur = seq[:, :-1].reshape(-1)
    g = seq[:, 1:].reshape(-1)
    pred = l2_nn_ids(x, emb, exclude_ids=cur)
    return float((pred == g).mean())


def align_procrustes(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Return R (D,D) orthogonal minimizing ||xR - y||."""
    xc = x - x.mean(0)
    yc = y - y.mean(0)
    u, _, vt = np.linalg.svd(xc.T @ yc, full_matrices=False)
    r = u @ vt
    return r.astype(np.float32)


def align_linear(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Least squares W: xW ≈ y; return W (D,D)."""
    w, _, _, _ = np.linalg.lstsq(x, y, rcond=None)
    return w.astype(np.float32)


def align_cca(x: np.ndarray, y: np.ndarray, n_comp: int = 16) -> tuple[np.ndarray, np.ndarray]:
    """Return (Wx, Wy) projecting to shared dim; use sklearn if present else SVD CCA-ish."""
    try:
        from sklearn.cross_decomposition import CCA

        n_comp = min(n_comp, x.shape[1], y.shape[1], x.shape[0] // 2)
        cca = CCA(n_components=n_comp, max_iter=500)
        cca.fit(x, y)
        return cca.x_weights_.astype(np.float32), cca.y_weights_.astype(np.float32)
    except Exception:
        # fallback: procrustes on top-PCs
        n_comp = min(n_comp, x.shape[1], y.shape[1])
        # PCA-ish via SVD
        ux, _, _ = np.linalg.svd(x - x.mean(0), full_matrices=False)
        uy, _, _ = np.linalg.svd(y - y.mean(0), full_matrices=False)
        # map x into y's top components via lstsq on projected
        xp = (x - x.mean(0)) @ ux[:n_comp].T
        yp = (y - y.mean(0)) @ uy[:n_comp].T
        w = align_linear(xp, yp)
        wx = ux[:n_comp].T @ w
        wy = uy[:n_comp].T
        return wx.astype(np.float32), wy.astype(np.float32)


def train_mlp_align(
    x: np.ndarray, y: np.ndarray, device: torch.device, epochs: int, seed: int
) -> nn.Module:
    torch.manual_seed(seed)
    d = x.shape[1]
    model = nn.Sequential(nn.Linear(d, d * 2), nn.ReLU(), nn.Linear(d * 2, d)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3)
    loader = DataLoader(
        TensorDataset(torch.tensor(x), torch.tensor(y)), batch_size=256, shuffle=True
    )
    model.train()
    for _ in range(epochs):
        for a, b in loader:
            a, b = a.to(device), b.to(device)
            loss = F.mse_loss(model(a), b)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    model.eval()
    return model


def train_infonce(
    x: np.ndarray, y: np.ndarray, device: torch.device, epochs: int, seed: int
) -> nn.Module:
    torch.manual_seed(seed)
    d = x.shape[1]
    fx = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Linear(d, d)).to(device)
    fy = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Linear(d, d)).to(device)
    opt = torch.optim.AdamW(list(fx.parameters()) + list(fy.parameters()), lr=2e-3)
    n = len(x)
    bs = min(256, n)
    fx.train()
    fy.train()
    for _ in range(epochs):
        idx = np.random.default_rng(seed).integers(0, n, size=bs)
        # reseed differently each epoch
        idx = np.random.randint(0, n, size=bs)
        a = torch.tensor(x[idx], device=device)
        b = torch.tensor(y[idx], device=device)
        zx = F.normalize(fx(a), dim=-1)
        zy = F.normalize(fy(b), dim=-1)
        logits = zx @ zy.T / 0.07
        tgt = torch.arange(bs, device=device)
        loss = F.cross_entropy(logits, tgt)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

    class Pair(nn.Module):
        def __init__(self):
            super().__init__()
            self.fx = fx
            self.fy = fy

    m = Pair()
    m.eval()
    return m


def sinkhorn_barycentric(
    x: np.ndarray, y: np.ndarray, epsilon: float = 0.05, iters: int = 50
) -> np.ndarray:
    """Soft OT plan x→y; return barycentric map images for each x row (in y space)."""
    # cost = L2^2
    x2 = (x ** 2).sum(1, keepdims=True)
    y2 = (y ** 2).sum(1, keepdims=True).T
    c = x2 + y2 - 2 * (x @ y.T)
    k = np.exp(-c / (epsilon * (np.median(c) + 1e-6))).astype(np.float64)
    n, m = k.shape
    u = np.ones(n) / n
    v = np.ones(m) / m
    for _ in range(iters):
        u = (1.0 / n) / (k @ v + 1e-12)
        v = (1.0 / m) / (k.T @ u + 1e-12)
    p = u[:, None] * k * v[None, :]
    p = p / (p.sum(1, keepdims=True) + 1e-12)
    return (p @ y).astype(np.float32)


def apply_technique(
    name: str,
    x: np.ndarray,
    y: np.ndarray,
    device: torch.device,
    epochs: int,
    seed: int,
) -> np.ndarray:
    """Return x mapped into a space comparable to y (same shape as y)."""
    if name == "identity":
        return x.astype(np.float32)
    if name == "center":
        return (x - x.mean(0) + y.mean(0)).astype(np.float32)
    if name == "procrustes":
        r = align_procrustes(x, y)
        return ((x - x.mean(0)) @ r + y.mean(0)).astype(np.float32)
    if name == "linear_lstsq":
        w = align_linear(x, y)
        return (x @ w).astype(np.float32)
    if name == "cca":
        wx, wy = align_cca(x, y)
        # map both to shared; compare in shared: return x projected, and we'll also project y for table
        return (x @ wx).astype(np.float32)
    if name == "mlp":
        model = train_mlp_align(x, y, device, epochs, seed)
        with torch.no_grad():
            return model(torch.tensor(x, device=device)).cpu().numpy().astype(np.float32)
    if name == "infonce":
        pair = train_infonce(x, y, device, epochs, seed)
        with torch.no_grad():
            return (
                F.normalize(pair.fx(torch.tensor(x, device=device)), dim=-1)
                .cpu()
                .numpy()
                .astype(np.float32)
            )
    if name == "sinkhorn":
        return sinkhorn_barycentric(x, y)
    raise ValueError(name)


def y_table_for(name: str, x: np.ndarray, y: np.ndarray, mapped_x: np.ndarray) -> np.ndarray:
    """Decode table in the same space as mapped_x."""
    if name == "cca":
        wx, wy = align_cca(x, y)
        return (y @ wy).astype(np.float32)
    if name == "infonce":
        # need same fy space — recompute quickly with identity fallback: use y normalized
        # caller passes mapped from fx; use fy on y by re-fitting is expensive.
        # Use mapped_x's dim: project y with linear lstsq into mapped space
        w = align_linear(y, mapped_x)
        return (y @ w).astype(np.float32)
    return y.astype(np.float32)


def main() -> None:
    ap = argparse.ArgumentParser()
    root = Path(__file__).resolve().parents[1]
    ap.add_argument("--glove", default=str(root / "data" / "glove" / "glove.6B.50d.txt"))
    ap.add_argument("--wikitext-dir", default=str(root / "data" / "wikitext-2-raw"))
    ap.add_argument("--max-vocab", type=int, default=1000)
    ap.add_argument("--glove-max", type=int, default=40000)
    ap.add_argument("--min-freq", type=int, default=5)
    ap.add_argument("--seq-len", type=int, default=32)
    ap.add_argument("--max-windows", type=int, default=2000)
    ap.add_argument("--stride", type=int, default=16)
    ap.add_argument("--holdout-frac", type=float, default=0.05)
    ap.add_argument("--n-seeds", type=int, default=2)
    ap.add_argument("--max-epochs", type=int, default=25)
    ap.add_argument("--mapper", default="pca_kmeans")
    ap.add_argument("--fixed-cs", default="64,8")
    ap.add_argument("--pca-dim", type=int, default=16)
    ap.add_argument("--tech", nargs="+", default=TECHNIQUES)
    ap.add_argument(
        "--out",
        default=str(root / "public" / "data" / "experiment_geometry_match_ablation.json"),
    )
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"GEOMETRY MATCH device={device} tech={args.tech}", flush=True)
    t0 = time.time()
    ni, ns = map(int, args.fixed_cs.split(","))

    g_words, g_emb = load_glove(Path(args.glove), args.glove_max)
    wt = Path(args.wikitext_dir)
    train_toks = read_wikitext(wt / "wiki.train.raw")
    valid_toks = (
        read_wikitext(wt / "wiki.valid.raw") if (wt / "wiki.valid.raw").exists() else []
    )
    words, emb, stoi = build_vocab_glove(
        train_toks, g_words, g_emb, args.max_vocab, args.min_freq
    )

    all_runs = []
    for seed in range(args.n_seeds):
        holdout = choose_type_holdout(len(words), args.holdout_frac, seed)
        hold_l = list(holdout)
        mapper = build_mapper(args.mapper, ni, ns, pca_dim=args.pca_dim)
        mapper.fit(emb, seed=seed)
        y = mapper.encode(emb).embedding.astype(np.float32)
        x = emb.astype(np.float32)

        wiki_seq, _ = tokens_to_windows(
            train_toks + valid_toks,
            stoi,
            args.seq_len,
            args.stride,
            args.max_windows,
            seed=seed + 21,
        )
        _, ev = split_windows(wiki_seq, 0.7, seed + 3)

        print(f"seed {seed} holdout={len(holdout)}", flush=True)
        for tech in args.tech:
            print(f"  {tech}…", flush=True)
            mapped = apply_technique(tech, x, y, device, args.max_epochs, seed)
            table = y_table_for(tech, x, y, mapped)
            # if dims differ (cca), table already matched
            if mapped.shape[1] != table.shape[1]:
                # pad/truncate
                d = min(mapped.shape[1], table.shape[1])
                mapped = mapped[:, :d]
                table = table[:, :d]

            recover_all = self_recover(mapped, table)
            # seen/unseen recover: is token i's mapped vector NN to table row i?
            pred = l2_nn_ids(mapped, table)
            correct = pred == np.arange(len(emb))
            seen_ids = np.array([i for i in range(len(emb)) if i not in holdout])
            un_ids = np.array(hold_l)
            rec_seen = float(correct[seen_ids].mean()) if len(seen_ids) else float("nan")
            rec_un = float(correct[un_ids].mean()) if len(un_ids) else float("nan")

            # S0: states = mapped[token]; decode against emb (original) or table?
            # Use mapped states decoded to table indices as token preds
            st = mapped[ev]
            # predict next token id via NN in table space
            q = st[:, :-1].reshape(-1, st.shape[-1])
            gold = ev[:, 1:].reshape(-1)
            cur = ev[:, :-1].reshape(-1)
            # exclude current token row in table
            pred_n = l2_nn_ids(q, table, exclude_ids=cur)
            hold_m = np.isin(gold, hold_l)
            seen_m = ~hold_m
            s0_seen = float((pred_n[seen_m] == gold[seen_m]).mean()) if seen_m.any() else float("nan")
            s0_un = float((pred_n[hold_m] == gold[hold_m]).mean()) if hold_m.any() else float("nan")
            s0_all = float((pred_n == gold).mean())

            row = {
                "seed": seed,
                "tech": tech,
                "recover_all": recover_all,
                "recover_seen": rec_seen,
                "recover_unseen": rec_un,
                "s0_all": s0_all,
                "s0_seen": s0_seen,
                "s0_unseen": s0_un,
                "mse_to_y": float(((mapped - table) ** 2).mean())
                if mapped.shape == table.shape
                else float("nan"),
            }
            print(
                f"    recover seen={rec_seen:.3f} un={rec_un:.3f} | "
                f"s0 seen={s0_seen:.4f} un={s0_un:.4f}",
                flush=True,
            )
            all_runs.append(row)

    by: dict[str, list] = {}
    for r in all_runs:
        by.setdefault(r["tech"], []).append(r)
    keys = ["recover_all", "recover_seen", "recover_unseen", "s0_all", "s0_seen", "s0_unseen"]
    summary = {
        t: {m: mean_ci_95([float(x[m]) for x in rs if x.get(m) == x.get(m)]) for m in keys}
        for t, rs in sorted(by.items())
    }

    def g(t: str, m: str) -> float:
        return summary[t][m]["mean"] if t in summary and m in summary[t] else float("nan")

    best_s0 = max((g(t, "s0_seen") for t in args.tech), default=float("nan"))
    best_rec = max((g(t, "recover_seen") for t in args.tech), default=float("nan"))
    raw_s0 = g("identity", "s0_seen")
    lift = best_s0 >= max(0.05, 5 * raw_s0) if raw_s0 == raw_s0 else False

    verd = {
        "overall": (
            "GEOM_MATCH_S0_SIGNAL"
            if lift
            else "GEOM_MATCH_ALIGN_ONLY"
            if best_rec == best_rec and best_rec >= 0.5
            else "GEOM_MATCH_WEAK"
        ),
        "best_s0_seen": best_s0,
        "best_recover_seen": best_rec,
        "identity_s0_seen": raw_s0,
        "s0_lift": bool(lift),
    }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(
            {
                "title": "Geometry match technique battery (X=GloVe, Y=Idea compose)",
                "config": vars(args) | {"device": str(device)},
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
    print("=== techniques (seen) ===")
    for t in args.tech:
        print(
            f"  {t:14s} recover={g(t,'recover_seen'):.3f} s0={g(t,'s0_seen'):.4f} "
            f"un_s0={g(t,'s0_unseen'):.4f}"
        )
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
