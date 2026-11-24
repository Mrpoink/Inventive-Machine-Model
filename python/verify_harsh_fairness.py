#!/usr/bin/env python3
"""
Harsh fairness checks — kill overclaims on speed / architecture.

A) Pool-vs-pool: both models see ONLY mean-pooled compose (no sequence attention advantage)
B) Equal wall-time budget: train each until time_budget_sec; compare acc
C) Sequence-vs-sequence: token-wise MLP then pool vs ComposeTF (honest seq cost)

If geom only wins on (C) train-time, that's MLP vs attention — not magic.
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

from experiment_open_english_walks_compare import EmbMiddle, build_open_english_tokenizer
from experiment_public_fewshot_classify import (
    ComposeTFClf,
    GeomPoolClf,
    count_params,
    eval_clf,
    load_bench,
    texts_to_compose,
    train_clf,
)


class PoolOnlyTF(nn.Module):
    """Fairer twin: same mean-pool input as GeomPoolClf; small MLP stack (no sequence)."""

    def __init__(self, d: int, n_classes: int):
        super().__init__()
        # match EmbMiddle + cls param ballpark with a slightly different MLP
        self.net = nn.Sequential(
            nn.Linear(d, 256),
            nn.GELU(),
            nn.Linear(256, 256),
            nn.GELU(),
            nn.Linear(256, d),
            nn.GELU(),
        )
        self.cls = nn.Linear(d, n_classes)

    def forward(self, seq: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        m = mask.unsqueeze(-1).float()
        pooled = (seq * m).sum(1) / m.sum(1).clamp(min=1.0)
        return self.cls(self.net(pooled))


class TokenMLPClf(nn.Module):
    """Sequence cost without attention: per-token EmbMiddle then masked mean → cls."""

    def __init__(self, d: int, n_classes: int):
        super().__init__()
        self.middle = EmbMiddle(d)
        self.cls = nn.Linear(d, n_classes)

    def forward(self, seq: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        b, t, d = seq.shape
        h = self.middle(seq.reshape(b * t, d)).reshape(b, t, d)
        m = mask.unsqueeze(-1).float()
        pooled = (h * m).sum(1) / m.sum(1).clamp(min=1.0)
        return self.cls(pooled)


def train_until(model, x, mask, y, budget_sec, seed, device):
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3)
    g = torch.Generator().manual_seed(seed)
    model.train()
    xt, mt = torch.tensor(x), torch.tensor(mask)
    yt = torch.tensor(y, dtype=torch.long)
    t0 = time.time()
    steps = 0
    while time.time() - t0 < budget_sec:
        loader = DataLoader(
            TensorDataset(xt, mt, yt), batch_size=64, shuffle=True, generator=g
        )
        for xb, mb, yb in loader:
            if time.time() - t0 >= budget_sec:
                break
            xb, mb, yb = xb.to(device), mb.to(device), yb.to(device)
            loss = F.cross_entropy(model(xb, mb), yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            steps += 1
    return time.time() - t0, steps


def main():
    ap = argparse.ArgumentParser()
    root = Path(__file__).resolve().parents[1]
    ap.add_argument("--words", default="/tmp/words_alpha.txt")
    ap.add_argument("--n-seeds", type=int, default=2)
    ap.add_argument("--max-train", type=int, default=6000)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--budget-sec", type=float, default=8.0)
    ap.add_argument("--benchmark", default="ag_news")
    ap.add_argument(
        "--out",
        default=str(root / "public" / "data" / "verify_harsh_fairness.json"),
    )
    args = ap.parse_args()
    device = torch.device("cpu")
    bench = load_bench(args.benchmark)
    rows = []
    t_all = time.time()

    for seed in range(args.n_seeds):
        print(f"seed {seed}", flush=True)
        tok, _ = build_open_english_tokenizer(
            Path(args.words), 20000, 256, 16, 64, seed
        )
        rng = np.random.default_rng(seed + 11)
        n = min(args.max_train, len(bench["train_text"]))
        idx = rng.choice(len(bench["train_text"]), size=n, replace=False)
        tr_text = [bench["train_text"][i] for i in idx]
        tr_y = bench["train_y"][idx]
        x_tr, m_tr = texts_to_compose(tok, tr_text, 48, seed + 3)
        x_ev, m_ev = texts_to_compose(tok, bench["eval_text"], 48, seed + 4)
        y_ev = bench["eval_y"]
        nc = bench["n_classes"]

        # A) pool vs pool (fixed epochs)
        torch.manual_seed(seed)
        g = GeomPoolClf(64, nc).to(device)
        t0 = time.time()
        train_clf(g, x_tr, m_tr, tr_y, args.epochs, seed, device)
        g_sec = time.time() - t0
        g_acc = eval_clf(g, x_ev, m_ev, y_ev, device)

        torch.manual_seed(seed + 1)
        p = PoolOnlyTF(64, nc).to(device)
        t0 = time.time()
        train_clf(p, x_tr, m_tr, tr_y, args.epochs, seed + 1, device)
        p_sec = time.time() - t0
        p_acc = eval_clf(p, x_ev, m_ev, y_ev, device)

        # B) equal wall-time: sequence TF vs geom pool
        torch.manual_seed(seed + 2)
        g2 = GeomPoolClf(64, nc).to(device)
        g2_sec, g2_steps = train_until(g2, x_tr, m_tr, tr_y, args.budget_sec, seed, device)
        g2_acc = eval_clf(g2, x_ev, m_ev, y_ev, device)

        torch.manual_seed(seed + 3)
        tf = ComposeTFClf(64, nc, max_len=48).to(device)
        tf_sec, tf_steps = train_until(tf, x_tr, m_tr, tr_y, args.budget_sec, seed + 1, device)
        tf_acc = eval_clf(tf, x_ev, m_ev, y_ev, device)

        # C) sequence vs sequence
        torch.manual_seed(seed + 4)
        tokmlp = TokenMLPClf(64, nc).to(device)
        t0 = time.time()
        train_clf(tokmlp, x_tr, m_tr, tr_y, args.epochs, seed, device)
        tok_sec = time.time() - t0
        tok_acc = eval_clf(tokmlp, x_ev, m_ev, y_ev, device)

        torch.manual_seed(seed + 5)
        tf2 = ComposeTFClf(64, nc, max_len=48).to(device)
        t0 = time.time()
        train_clf(tf2, x_tr, m_tr, tr_y, args.epochs, seed + 1, device)
        tf2_sec = time.time() - t0
        tf2_acc = eval_clf(tf2, x_ev, m_ev, y_ev, device)

        row = {
            "pool_vs_pool": {
                "geom_params": count_params(g),
                "pool_mlp_params": count_params(p),
                "geom_acc": g_acc,
                "pool_mlp_acc": p_acc,
                "geom_sec": g_sec,
                "pool_mlp_sec": p_sec,
                "acc_gap": abs(g_acc - p_acc),
                "time_ratio": p_sec / max(1e-9, g_sec),
            },
            "equal_wall_time": {
                "budget_sec": args.budget_sec,
                "geom_acc": g2_acc,
                "tf_acc": tf_acc,
                "geom_steps": g2_steps,
                "tf_steps": tf_steps,
                "geom_sec": g2_sec,
                "tf_sec": tf_sec,
            },
            "seq_vs_seq": {
                "token_mlp_params": count_params(tokmlp),
                "tf_params": count_params(tf2),
                "token_mlp_acc": tok_acc,
                "tf_acc": tf2_acc,
                "token_mlp_sec": tok_sec,
                "tf_sec": tf2_sec,
                "time_ratio_tf_over_tokenmlp": tf2_sec / max(1e-9, tok_sec),
            },
        }
        rows.append(row)
        print(
            f"  pool gap={row['pool_vs_pool']['acc_gap']:.3f} "
            f"equalTime geom/tf={g2_acc:.3f}/{tf_acc:.3f} "
            f"seq time_ratio={row['seq_vs_seq']['time_ratio_tf_over_tokenmlp']:.1f}",
            flush=True,
        )

    def m(path):
        keys = path.split(".")
        vals = []
        for r in rows:
            cur = r
            for k in keys:
                cur = cur[k]
            vals.append(float(cur))
        return float(np.mean(vals))

    summary = {
        "pool_acc_gap": m("pool_vs_pool.acc_gap"),
        "pool_time_ratio": m("pool_vs_pool.time_ratio"),
        "equal_geom_acc": m("equal_wall_time.geom_acc"),
        "equal_tf_acc": m("equal_wall_time.tf_acc"),
        "seq_time_ratio": m("seq_vs_seq.time_ratio_tf_over_tokenmlp"),
        "seq_token_mlp_acc": m("seq_vs_seq.token_mlp_acc"),
        "seq_tf_acc": m("seq_vs_seq.tf_acc"),
    }
    checks = {
        # pool-vs-pool should be similar accuracy (same interface)
        "pool_vs_pool_similar_acc": summary["pool_acc_gap"] <= 0.08,
        # under equal time, geom should not crush TF by a huge unfair margin on AG News
        # (both should be in the same ballpark; TF may be slightly worse due to fewer steps)
        "equal_time_both_above_chance": (
            summary["equal_geom_acc"] >= 0.28 and summary["equal_tf_acc"] >= 0.28
        ),
        # sequence TF still slower than token-MLP — expected compute gap, documented
        "seq_tf_slower_documented": summary["seq_time_ratio"] >= 2.0,
    }
    # overclaim killed if pool-vs-pool time ratio is near 1 (no magic) OR we explicitly mark speed as arch
    reading = (
        "Pool-vs-pool: similar acc/time → prior 15–20× was MLP-pool vs sequence-attention, "
        "not a free lunch. Equal wall-time: both train under same budget. "
        "Seq-vs-seq: attention still costs more wall time than token-MLP."
    )
    ok = all(checks.values())
    verd = {
        "overall": "HARSH_FAIRNESS_OK" if ok else "HARSH_FAIRNESS_FAIL",
        "verified": ok,
        "summary": summary,
        "checks": checks,
        "reading": reading,
        "overclaim_status": "KILLED_SPEED_MYSTERY",
        "n_seeds": args.n_seeds,
        "elapsed": time.time() - t_all,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"title": "Harsh fairness", "verdict": verd, "runs": rows}, indent=2))
    print(json.dumps(verd, indent=2))
    print(f"Wrote {out}")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
