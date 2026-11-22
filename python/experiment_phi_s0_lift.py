#!/usr/bin/env python3
"""
Phi S0-lift: can a contextual map of frozen GloVe make Wiki next-token
locally geometric under open NN decode?

Frozen E. Holdout types masked from train loss.
See PHASE_PHI_S0.md.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Callable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from experiment_dynamics_ablation import l2_nn_ids, metrics_open_decode, split_windows
from experiment_phase1_real_emb import (
    build_sequences,
    choose_type_holdout,
    load_glove,
)
from experiment_phase2_text import build_vocab_glove, read_wikitext, tokens_to_windows
from statsutil import mean_ci_95

PHI_ALL = ["raw", "bigram_mean", "ctx_mlp", "residual_ctx"]


def mean_gold_rank(hat: np.ndarray, gold: np.ndarray, emb: np.ndarray, batch: int = 1024) -> float:
    """1-based mean rank of gold row under L2 distance to hat."""
    t = emb.astype(np.float32)
    t2 = (t ** 2).sum(axis=1)
    ranks = []
    for i in range(0, len(hat), batch):
        qb = hat[i : i + batch].astype(np.float32)
        gb = gold[i : i + batch]
        q2 = (qb ** 2).sum(axis=1, keepdims=True)
        d2 = q2 + t2 - 2 * (qb @ t.T)
        order = np.argsort(d2, axis=1)
        # rank of gold: position in sorted distances
        # compare order == gold[:,None]
        hits = order == gb[:, None]
        r = hits.argmax(axis=1) + 1
        ranks.append(r)
    return float(np.concatenate(ranks).mean())


def flatten_ctx(
    seq: np.ndarray, emb: np.ndarray, ctx: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    For each position t=ctx-1 .. T-2:
      context emb stack for w_{t-ctx+1:t}, gold = w_{t+1}, cur_id = w_t
    Returns ctx_emb (N, ctx, D), cur_emb (N,D), gold (N,), cur_ids (N,)
    """
    b, tlen = seq.shape
    d = emb.shape[1]
    assert tlen > ctx
    xs, curs, golds, cids = [], [], [], []
    for t in range(ctx - 1, tlen - 1):
        # context tokens ending at t
        win = seq[:, t - ctx + 1 : t + 1]  # (B, ctx)
        xs.append(emb[win])
        curs.append(emb[seq[:, t]])
        golds.append(seq[:, t + 1])
        cids.append(seq[:, t])
    ctx_emb = np.concatenate(xs, axis=0).astype(np.float32)
    cur_emb = np.concatenate(curs, axis=0).astype(np.float32)
    gold = np.concatenate(golds, axis=0)
    cur_ids = np.concatenate(cids, axis=0)
    assert ctx_emb.shape == (len(gold), ctx, d)
    return ctx_emb, cur_emb, gold, cur_ids


class CtxMLP(nn.Module):
    def __init__(self, dim: int, ctx: int, hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(ctx * dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, dim),
        )

    def forward(self, ctx_flat: torch.Tensor) -> torch.Tensor:
        return self.net(ctx_flat)


class ResidualCtx(nn.Module):
    def __init__(self, dim: int, ctx: int, hidden: int = 256):
        super().__init__()
        self.delta = nn.Sequential(
            nn.Linear(ctx * dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, dim),
        )

    def forward(self, ctx_flat: torch.Tensor, cur: torch.Tensor) -> torch.Tensor:
        return cur + self.delta(ctx_flat)


def train_phi(
    kind: str,
    ctx_emb: np.ndarray,
    cur_emb: np.ndarray,
    gold: np.ndarray,
    emb: np.ndarray,
    holdout: set[int],
    device: torch.device,
    epochs: int,
    seed: int,
    lr: float = 2e-3,
) -> Callable[[np.ndarray, np.ndarray], np.ndarray]:
    torch.manual_seed(seed)
    ctx_n, ctx, dim = ctx_emb.shape
    allowed = ~np.isin(gold, list(holdout))
    if int(allowed.sum()) < 16:
        allowed = np.ones(len(gold), dtype=bool)

    flat = ctx_emb[allowed].reshape(int(allowed.sum()), -1)
    cur = cur_emb[allowed]
    target = emb[gold[allowed]].astype(np.float32)

    if kind == "ctx_mlp":
        model: nn.Module = CtxMLP(dim, ctx)
    elif kind == "residual_ctx":
        model = ResidualCtx(dim, ctx)
    else:
        raise ValueError(kind)
    model = model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    xt = torch.tensor(flat, dtype=torch.float32)
    ct = torch.tensor(cur, dtype=torch.float32)
    yt = torch.tensor(target, dtype=torch.float32)
    loader = DataLoader(TensorDataset(xt, ct, yt), batch_size=256, shuffle=True)

    model.train()
    for _ in range(epochs):
        for a, c, y in loader:
            a, c, y = a.to(device), c.to(device), y.to(device)
            if kind == "ctx_mlp":
                hat = model(a)
            else:
                hat = model(a, c)
            loss = F.mse_loss(hat, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

    model.eval()

    @torch.no_grad()
    def predict(ctx_e: np.ndarray, cur_e: np.ndarray) -> np.ndarray:
        out = []
        flat_all = ctx_e.reshape(len(ctx_e), -1)
        for i in range(0, len(ctx_e), 2048):
            a = torch.tensor(flat_all[i : i + 2048], dtype=torch.float32, device=device)
            if kind == "ctx_mlp":
                out.append(model(a).cpu().numpy())
            else:
                c = torch.tensor(cur_e[i : i + 2048], dtype=torch.float32, device=device)
                out.append(model(a, c).cpu().numpy())
        return np.concatenate(out, axis=0)

    return predict


def predict_closed(
    kind: str, ctx_emb: np.ndarray, cur_emb: np.ndarray
) -> tuple[np.ndarray, np.ndarray | None]:
    if kind == "raw":
        return cur_emb, None  # exclude filled by caller with cur_ids
    if kind == "bigram_mean":
        # last two in context
        if ctx_emb.shape[1] >= 2:
            return 0.5 * (ctx_emb[:, -2] + ctx_emb[:, -1]), None
        return cur_emb, None
    raise ValueError(kind)


def run_phi(
    kind: str,
    emb: np.ndarray,
    seq: np.ndarray,
    holdout: set[int],
    ctx: int,
    device: torch.device,
    epochs: int,
    seed: int,
    clean_seq: np.ndarray | None,
    train_frac: float,
) -> dict[str, float]:
    train_seq, eval_seq = split_windows(seq, train_frac, seed + 77)
    ev_ctx, ev_cur, ev_gold, ev_cids = flatten_ctx(eval_seq, emb, ctx)
    if len(ev_gold) == 0:
        return {"error": 1.0}

    predict = None
    exclude: np.ndarray | None = None
    if kind in ("raw", "bigram_mean"):
        hat, _ = predict_closed(kind, ev_ctx, ev_cur)
        if kind == "raw":
            exclude = ev_cids
    else:
        tr_ctx, tr_cur, tr_gold, _ = flatten_ctx(train_seq, emb, ctx)
        predict = train_phi(
            kind, tr_ctx, tr_cur, tr_gold, emb, holdout, device, epochs, seed
        )
        hat = predict(ev_ctx, ev_cur)

    state_mse = float(((hat - emb[ev_gold]) ** 2).mean())
    rank = mean_gold_rank(hat, ev_gold, emb)

    clean_hat = clean_gold = clean_ex = None
    if clean_seq is not None and len(clean_seq):
        c_ctx, c_cur, c_gold, c_ids = flatten_ctx(clean_seq, emb, ctx)
        if kind in ("raw", "bigram_mean"):
            clean_hat, _ = predict_closed(kind, c_ctx, c_cur)
            if kind == "raw":
                clean_ex = c_ids
        else:
            assert predict is not None
            clean_hat = predict(c_ctx, c_cur)
        clean_gold = c_gold

    m = metrics_open_decode(
        hat, ev_gold, emb, holdout, clean_gold, clean_hat, exclude, clean_ex
    )
    # For learned/bigram, "s0_like" = open decode hit rate (same as overall acc on all gold)
    pred = l2_nn_ids(hat, emb, exclude_ids=exclude)
    m["open_acc"] = float((pred == ev_gold).mean())
    m["mean_rank"] = rank
    m["state_mse"] = state_mse
    m["n_train_windows"] = float(len(train_seq))
    m["n_eval_windows"] = float(len(eval_seq))
    m["phi"] = kind  # type: ignore[assignment]
    return m


def main() -> None:
    ap = argparse.ArgumentParser()
    root = Path(__file__).resolve().parents[1]
    ap.add_argument("--glove", default=str(root / "data" / "glove" / "glove.6B.50d.txt"))
    ap.add_argument("--wikitext-dir", default=str(root / "data" / "wikitext-2-raw"))
    ap.add_argument("--max-vocab", type=int, default=1000)
    ap.add_argument("--glove-max", type=int, default=40000)
    ap.add_argument("--min-freq", type=int, default=5)
    ap.add_argument("--seq-len", type=int, default=32)
    ap.add_argument("--ctx", type=int, default=4)
    ap.add_argument("--n-det-seq", type=int, default=2000)
    ap.add_argument("--max-windows", type=int, default=3000)
    ap.add_argument("--stride", type=int, default=16)
    ap.add_argument("--holdout-frac", type=float, default=0.05)
    ap.add_argument("--n-seeds", type=int, default=2)
    ap.add_argument("--max-epochs", type=int, default=30)
    ap.add_argument("--train-frac", type=float, default=0.7)
    ap.add_argument("--phi", nargs="+", default=PHI_ALL)
    ap.add_argument("--worlds", nargs="+", default=["det_nn", "wiki"])
    ap.add_argument(
        "--out",
        default=str(root / "public" / "data" / "experiment_phi_s0_lift.json"),
    )
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"PHI S0-LIFT device={device} phi={args.phi}", flush=True)
    t0 = time.time()

    g_words, g_emb = load_glove(Path(args.glove), args.glove_max)
    wt = Path(args.wikitext_dir)
    train_toks = read_wikitext(wt / "wiki.train.raw")
    valid_toks = (
        read_wikitext(wt / "wiki.valid.raw") if (wt / "wiki.valid.raw").exists() else []
    )
    words, emb, stoi = build_vocab_glove(
        train_toks, g_words, g_emb, args.max_vocab, args.min_freq
    )
    print(f"vocab={len(words)} ctx={args.ctx}", flush=True)

    all_runs: list[dict] = []
    for seed in range(args.n_seeds):
        holdout = choose_type_holdout(len(words), args.holdout_frac, seed)
        det_seq, det_meta = build_sequences(
            emb, args.n_det_seq, args.seq_len, seed + 7, "det_nn"
        )
        wiki_seq, wiki_meta = tokens_to_windows(
            train_toks + valid_toks,
            stoi,
            args.seq_len,
            args.stride,
            args.max_windows,
            seed=seed + 21,
        )
        hold_l = list(holdout)
        clean_mask = ~np.isin(wiki_seq, hold_l).any(axis=1)
        clean_seq = wiki_seq[clean_mask]
        if len(clean_seq) > 400:
            rng = np.random.default_rng(seed + 3)
            clean_seq = clean_seq[rng.choice(len(clean_seq), size=400, replace=False)]

        worlds = {
            "det_nn": det_seq,
            "wiki": wiki_seq,
        }
        print(
            f"seed {seed}: holdout={len(holdout)} det_base={det_meta['nn_baseline_acc']:.3f} "
            f"wiki_bi={wiki_meta['bigram_acc']:.3f} clean={len(clean_seq)}",
            flush=True,
        )

        for world in args.worlds:
            seq = worlds[world]
            cprobe = clean_seq if world == "wiki" else None
            for phi in args.phi:
                print(f"  {world}/{phi}…", flush=True)
                row = run_phi(
                    phi,
                    emb,
                    seq,
                    holdout,
                    args.ctx,
                    device,
                    args.max_epochs,
                    seed,
                    cprobe,
                    args.train_frac,
                )
                row.update(
                    {
                        "seed": seed,
                        "world": world,
                        "phi": phi,
                        "n_vocab": float(len(words)),
                        "wiki_bigram": float(wiki_meta["bigram_acc"]),
                    }
                )
                print(
                    f"    open={row['open_acc']:.4f} seen={row['acc_seen']:.4f} "
                    f"hold={row['acc_hold']:.4f} rank={row['mean_rank']:.1f} "
                    f"fp={row.get('fp_hold', float('nan')):.3f}",
                    flush=True,
                )
                all_runs.append(row)

    by: dict[str, list] = {}
    for r in all_runs:
        by.setdefault(f"{r['world']}|{r['phi']}", []).append(r)
    keys_m = [
        "open_acc",
        "acc_seen",
        "acc_hold",
        "fp_hold",
        "mean_rank",
        "state_mse",
        "clean_acc",
    ]
    summary = {
        k: {
            m: mean_ci_95([float(x[m]) for x in rs if x.get(m) == x.get(m)])
            for m in keys_m
            if any(x.get(m) == x.get(m) for x in rs)
        }
        for k, rs in sorted(by.items())
    }

    def g(world: str, phi: str, metric: str) -> float:
        key = f"{world}|{phi}"
        if key not in summary or metric not in summary[key]:
            return float("nan")
        return summary[key][metric]["mean"]

    raw_s0 = g("wiki", "raw", "open_acc")
    best_seen = max(
        (g("wiki", p, "acc_seen") for p in args.phi if g("wiki", p, "acc_seen") == g("wiki", p, "acc_seen")),
        default=float("nan"),
    )
    best_hold = max(
        (g("wiki", p, "acc_hold") for p in args.phi if g("wiki", p, "acc_hold") == g("wiki", p, "acc_hold")),
        default=float("nan"),
    )
    lift = (
        best_seen / raw_s0
        if raw_s0 == raw_s0 and raw_s0 > 0 and best_seen == best_seen
        else float("nan")
    )

    # Bars (honest, low hope)
    signal = bool(best_seen == best_seen and raw_s0 == raw_s0 and best_seen >= max(0.05, 5.0 * raw_s0))
    invent = bool(best_hold == best_hold and best_hold >= 0.05)
    det_ok = bool(g("det_nn", "raw", "open_acc") >= 0.9)

    if invent and signal:
        overall = "PHI_INVENT"
    elif signal:
        overall = "PHI_S0_SIGNAL"
    else:
        overall = "PHI_NO_LIFT"

    verd = {
        "overall": overall,
        "checks": {
            "det_raw_high": det_ok,
            "wiki_raw_low": bool(raw_s0 == raw_s0 and raw_s0 < 0.05),
            "seen_lift_ge_5x_or_0.05": signal,
            "hold_ge_0.05": invent,
        },
        "wiki_raw_open": raw_s0,
        "best_wiki_seen": best_seen,
        "best_wiki_hold": best_hold,
        "seen_lift_vs_raw": lift,
    }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(
            {
                "title": "Phi S0-lift (contextual GloVe → open decode)",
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
    print("=== wiki highlights ===")
    for phi in args.phi:
        print(
            f"  {phi:14s} open={g('wiki',phi,'open_acc'):.4f} "
            f"seen={g('wiki',phi,'acc_seen'):.4f} hold={g('wiki',phi,'acc_hold'):.4f} "
            f"rank={g('wiki',phi,'mean_rank'):.1f} fp={g('wiki',phi,'fp_hold'):.3f}"
        )
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
