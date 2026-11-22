#!/usr/bin/env python3
"""
Harder push on raw GloVe only (no Idea):
  (1) CE / rank loss into frozen E (not MSE to gold vector)
  (2) Richer context (longer ctx, wider MLP)

Holdout masked from train targets. Open L2 NN decode for metrics.
See PHASE_PHI_EMB_HARDER.md.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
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
from experiment_phi_s0_lift import flatten_ctx, mean_gold_rank, predict_closed
from statsutil import mean_ci_95


@dataclass(frozen=True)
class Variant:
    name: str
    phi: str  # raw | ctx_mlp | residual_ctx
    loss: str  # none | mse | ce_l2
    ctx: int
    hidden: int


DEFAULT_VARIANTS = [
    Variant("raw_c4", "raw", "none", 4, 0),
    Variant("mlp_mse_c4_h256", "ctx_mlp", "mse", 4, 256),
    Variant("mlp_ce_c4_h256", "ctx_mlp", "ce_l2", 4, 256),  # (1)
    Variant("mlp_ce_c8_h256", "ctx_mlp", "ce_l2", 8, 256),  # (1)+(2)
    Variant("mlp_ce_c16_h512", "ctx_mlp", "ce_l2", 16, 512),  # (2) hard
    Variant("res_ce_c8_h512", "residual_ctx", "ce_l2", 8, 512),
]


class CtxMLP(nn.Module):
    def __init__(self, dim: int, ctx: int, hidden: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(ctx * dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, dim),
        )

    def forward(self, ctx_flat: torch.Tensor, cur: torch.Tensor) -> torch.Tensor:
        return self.net(ctx_flat)


class ResidualCtx(nn.Module):
    def __init__(self, dim: int, ctx: int, hidden: int):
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
    phi: str,
    loss_kind: str,
    ctx_emb: np.ndarray,
    cur_emb: np.ndarray,
    gold: np.ndarray,
    emb: np.ndarray,
    holdout: set[int],
    device: torch.device,
    epochs: int,
    seed: int,
    hidden: int,
    lr: float = 2e-3,
    ce_temp: float = 0.1,
) -> Callable[[np.ndarray, np.ndarray], np.ndarray]:
    torch.manual_seed(seed)
    _, ctx, dim = ctx_emb.shape
    allowed = ~np.isin(gold, list(holdout))
    if int(allowed.sum()) < 16:
        allowed = np.ones(len(gold), dtype=bool)

    flat = ctx_emb[allowed].reshape(int(allowed.sum()), -1)
    cur = cur_emb[allowed]
    y_idx = gold[allowed]
    y_vec = emb[y_idx].astype(np.float32)

    if phi == "ctx_mlp":
        model: nn.Module = CtxMLP(dim, ctx, hidden)
    elif phi == "residual_ctx":
        model = ResidualCtx(dim, ctx, hidden)
    else:
        raise ValueError(phi)
    model = model.to(device)
    emb_t = torch.tensor(emb, dtype=torch.float32, device=device)
    emb_t2 = (emb_t ** 2).sum(dim=1)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    xt = torch.tensor(flat, dtype=torch.float32)
    ct = torch.tensor(cur, dtype=torch.float32)
    yt = torch.tensor(y_vec, dtype=torch.float32)
    yi = torch.tensor(y_idx, dtype=torch.int64)
    loader = DataLoader(TensorDataset(xt, ct, yt, yi), batch_size=256, shuffle=True)

    model.train()
    for _ in range(epochs):
        for a, c, yv, yid in loader:
            a, c, yv, yid = a.to(device), c.to(device), yv.to(device), yid.to(device)
            hat = model(a, c)
            if loss_kind == "mse":
                loss = F.mse_loss(hat, yv)
            elif loss_kind == "ce_l2":
                # logits_i = -||hat - E_i||^2 / temp  (rank into frozen E)
                q2 = (hat ** 2).sum(dim=1, keepdim=True)
                d2 = q2 + emb_t2 - 2.0 * (hat @ emb_t.T)
                logits = -d2 / ce_temp
                loss = F.cross_entropy(logits, yid)
            else:
                raise ValueError(loss_kind)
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
            c = torch.tensor(cur_e[i : i + 2048], dtype=torch.float32, device=device)
            out.append(model(a, c).cpu().numpy())
        return np.concatenate(out, axis=0)

    return predict


def run_variant(
    v: Variant,
    emb: np.ndarray,
    seq: np.ndarray,
    holdout: set[int],
    device: torch.device,
    epochs: int,
    seed: int,
    clean_seq: np.ndarray | None,
    train_frac: float,
) -> dict[str, float]:
    # Need seq_len > ctx
    train_seq, eval_seq = split_windows(seq, train_frac, seed + 77)
    if eval_seq.shape[1] <= v.ctx:
        return {"error": 1.0, "open_acc": float("nan")}

    ev_ctx, ev_cur, ev_gold, ev_cids = flatten_ctx(eval_seq, emb, v.ctx)
    exclude: np.ndarray | None = None
    predict = None

    if v.phi == "raw":
        hat, _ = predict_closed("raw", ev_ctx, ev_cur)
        exclude = ev_cids
    else:
        tr_ctx, tr_cur, tr_gold, _ = flatten_ctx(train_seq, emb, v.ctx)
        predict = train_phi(
            v.phi,
            v.loss,
            tr_ctx,
            tr_cur,
            tr_gold,
            emb,
            holdout,
            device,
            epochs,
            seed,
            v.hidden,
        )
        hat = predict(ev_ctx, ev_cur)

    state_mse = float(((hat - emb[ev_gold]) ** 2).mean())
    rank = mean_gold_rank(hat, ev_gold, emb)

    clean_hat = clean_gold = clean_ex = None
    if clean_seq is not None and len(clean_seq) and clean_seq.shape[1] > v.ctx:
        c_ctx, c_cur, c_gold, c_ids = flatten_ctx(clean_seq, emb, v.ctx)
        if v.phi == "raw":
            clean_hat, _ = predict_closed("raw", c_ctx, c_cur)
            clean_ex = c_ids
        else:
            assert predict is not None
            clean_hat = predict(c_ctx, c_cur)
        clean_gold = c_gold

    m = metrics_open_decode(
        hat, ev_gold, emb, holdout, clean_gold, clean_hat, exclude, clean_ex
    )
    pred = l2_nn_ids(hat, emb, exclude_ids=exclude)
    m["open_acc"] = float((pred == ev_gold).mean())
    m["mean_rank"] = rank
    m["state_mse"] = state_mse
    m["variant"] = v.name  # type: ignore[assignment]
    m["phi"] = v.phi  # type: ignore[assignment]
    m["loss"] = v.loss  # type: ignore[assignment]
    m["ctx"] = float(v.ctx)
    m["hidden"] = float(v.hidden)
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
    ap.add_argument("--n-det-seq", type=int, default=2000)
    ap.add_argument("--max-windows", type=int, default=3000)
    ap.add_argument("--stride", type=int, default=16)
    ap.add_argument("--holdout-frac", type=float, default=0.05)
    ap.add_argument("--n-seeds", type=int, default=2)
    ap.add_argument("--max-epochs", type=int, default=30)
    ap.add_argument("--train-frac", type=float, default=0.7)
    ap.add_argument(
        "--variants",
        nargs="+",
        default=[v.name for v in DEFAULT_VARIANTS],
        help="Subset of variant names",
    )
    ap.add_argument(
        "--out",
        default=str(root / "public" / "data" / "experiment_phi_emb_harder.json"),
    )
    args = ap.parse_args()

    variants = [v for v in DEFAULT_VARIANTS if v.name in set(args.variants)]
    if not variants:
        raise SystemExit(f"no variants matched {args.variants}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"PHI EMB HARDER device={device} variants={[v.name for v in variants]}", flush=True)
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
    print(f"vocab={len(words)}", flush=True)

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

        print(
            f"seed {seed}: holdout={len(holdout)} det_base={det_meta['nn_baseline_acc']:.3f} "
            f"wiki_bi={wiki_meta['bigram_acc']:.3f}",
            flush=True,
        )

        for world, seq, cprobe in (
            ("det_nn", det_seq, None),
            ("wiki", wiki_seq, clean_seq),
        ):
            for v in variants:
                # skip heavy learned on det except raw + one ce sanity
                if world == "det_nn" and v.name not in ("raw_c4", "mlp_ce_c4_h256"):
                    continue
                print(f"  {world}/{v.name}…", flush=True)
                row = run_variant(
                    v,
                    emb,
                    seq,
                    holdout,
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
        by.setdefault(f"{r['world']}|{r['variant']}", []).append(r)
    keys_m = ["open_acc", "acc_seen", "acc_hold", "fp_hold", "mean_rank", "state_mse"]
    summary = {
        k: {
            m: mean_ci_95([float(x[m]) for x in rs if x.get(m) == x.get(m)])
            for m in keys_m
            if any(x.get(m) == x.get(m) for x in rs)
        }
        for k, rs in sorted(by.items())
    }

    def g(world: str, variant: str, metric: str) -> float:
        key = f"{world}|{variant}"
        if key not in summary or metric not in summary[key]:
            return float("nan")
        return summary[key][metric]["mean"]

    raw = g("wiki", "raw_c4", "open_acc")
    wiki_vars = [v.name for v in variants]
    best_seen = max(
        (g("wiki", n, "acc_seen") for n in wiki_vars if g("wiki", n, "acc_seen") == g("wiki", n, "acc_seen")),
        default=float("nan"),
    )
    best_hold = max(
        (g("wiki", n, "acc_hold") for n in wiki_vars if g("wiki", n, "acc_hold") == g("wiki", n, "acc_hold")),
        default=float("nan"),
    )
    best_name_seen = max(
        wiki_vars,
        key=lambda n: g("wiki", n, "acc_seen") if g("wiki", n, "acc_seen") == g("wiki", n, "acc_seen") else -1.0,
    )
    mse_seen = g("wiki", "mlp_mse_c4_h256", "acc_seen")
    ce_seen = g("wiki", "mlp_ce_c4_h256", "acc_seen")
    rich_seen = g("wiki", "mlp_ce_c16_h512", "acc_seen")

    signal = bool(best_seen == best_seen and raw == raw and best_seen >= max(0.05, 5.0 * raw))
    invent = bool(best_hold == best_hold and best_hold >= 0.05)
    ce_beats_mse = bool(
        ce_seen == ce_seen and mse_seen == mse_seen and ce_seen >= mse_seen + 0.02
    )
    richer_helps = bool(
        rich_seen == rich_seen and ce_seen == ce_seen and rich_seen >= ce_seen + 0.02
    )

    if invent and signal:
        overall = "EMB_HARDER_INVENT"
    elif signal and (ce_beats_mse or richer_helps):
        overall = "EMB_HARDER_SIGNAL"
    elif signal:
        overall = "EMB_HARDER_SAME_AS_MSE"
    else:
        overall = "EMB_HARDER_NO_LIFT"

    verd = {
        "overall": overall,
        "checks": {
            "det_raw_high": bool(g("det_nn", "raw_c4", "open_acc") >= 0.9),
            "wiki_raw_low": bool(raw == raw and raw < 0.05),
            "seen_signal": signal,
            "hold_ge_0.05": invent,
            "ce_beats_mse_by_0.02": ce_beats_mse,
            "c16_h512_beats_ce_c4_by_0.02": richer_helps,
        },
        "wiki_raw_open": raw,
        "best_wiki_seen": best_seen,
        "best_wiki_seen_variant": best_name_seen,
        "best_wiki_hold": best_hold,
        "mse_c4_seen": mse_seen,
        "ce_c4_seen": ce_seen,
        "ce_c16_h512_seen": rich_seen,
    }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(
            {
                "title": "Raw-emb harder: CE-into-E + richer context",
                "config": vars(args) | {"device": str(device)},
                "variants": [v.__dict__ for v in variants],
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
    print("=== wiki ===")
    for v in variants:
        print(
            f"  {v.name:22s} seen={g('wiki',v.name,'acc_seen'):.4f} "
            f"hold={g('wiki',v.name,'acc_hold'):.4f} "
            f"rank={g('wiki',v.name,'mean_rank'):.1f} "
            f"fp={g('wiki',v.name,'fp_hold'):.3f}"
        )
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
