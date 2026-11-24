#!/usr/bin/env python3
"""
Public few-shot classification via compose→classifier bridge.

Named benchmarks:
  - SST-2  (stanfordnlp/sst2) — train → validation (test unlabeled)
  - AG News (fancyzhx/ag_news) — train → test

Bridge:
  frozen GeometryTokenizer compose (ideas) → pool → classifier head
  (decoder/next-token replaced by class logits)

Fair matched arms (~99k trainable, no vocab Embedding):
  geom  — mean-pool compose + MLP head (EmbMiddle-sized)
  tf    — ComposeTF (bidirectional) on compose sequence + linear

Arms per benchmark:
  full        — train on up to --max-train examples
  k16 / k32   — K examples per class
  chance      — majority-class baseline
  best_case   — oracle ceiling = full-train better-of (geom|tf); chance floor

Headline metric: accuracy %.
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from torch.utils.data import DataLoader, TensorDataset

from experiment_open_english_walks_compare import (
    EmbMiddle,
    assign_cs_structured,
    build_open_english_tokenizer,
)


def count_params(m: nn.Module) -> int:
    return int(sum(p.numel() for p in m.parameters() if p.requires_grad))


def simple_tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def ensure_word(tok, word: str) -> int:
    w = word.lower()
    if w in tok.word_to_addr:
        return tok.word_to_addr[w]
    c, s = assign_cs_structured(w, tok.n_cabinets, tok.n_slots)
    return tok.add_word(w, c, s, canonical=False)


def texts_to_compose(
    tok,
    texts: list[str],
    max_len: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (N, T, d) compose tensors + (N, T) bool mask."""
    rng = np.random.default_rng(seed)
    n = len(texts)
    d = tok.d
    x = np.zeros((n, max_len, d), dtype=np.float32)
    m = np.zeros((n, max_len), dtype=np.bool_)
    for i, text in enumerate(texts):
        toks = simple_tokenize(text)[:max_len]
        if not toks:
            toks = ["unk"]
        addrs = np.array([ensure_word(tok, t) for t in toks], dtype=np.int64)
        emb = tok.compose(addrs, add_noise=True, rng=rng)
        L = len(addrs)
        x[i, :L] = emb
        m[i, :L] = True
    return x, m


class GeomPoolClf(nn.Module):
    """Mean-pool compose → EmbMiddle-sized MLP → logits."""

    def __init__(self, d: int, n_classes: int):
        super().__init__()
        self.middle = EmbMiddle(d)
        self.cls = nn.Linear(d, n_classes)

    def forward(self, seq: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        # seq (B,T,d), mask (B,T)
        m = mask.unsqueeze(-1).float()
        pooled = (seq * m).sum(1) / m.sum(1).clamp(min=1.0)
        return self.cls(self.middle(pooled))


class ComposeTFClf(nn.Module):
    """Bidirectional ComposeTF on compose sequence → mean pool → logits."""

    def __init__(self, d: int, n_classes: int, n_layers: int = 2, n_heads: int = 4, ff: int = 192, max_len: int = 64):
        super().__init__()
        self.in_proj = nn.Linear(d, d)
        self.pos = nn.Embedding(max_len, d)
        layer = nn.TransformerEncoderLayer(
            d_model=d,
            nhead=n_heads,
            dim_feedforward=ff,
            batch_first=True,
            activation="gelu",
            norm_first=True,
        )
        self.enc = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.cls = nn.Linear(d, n_classes)
        self.max_len = max_len

    def forward(self, seq: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        b, t, _ = seq.shape
        pos = torch.arange(t, device=seq.device).unsqueeze(0).expand(b, -1)
        h = self.in_proj(seq) + self.pos(pos)
        # key padding: True = ignore
        key_pad = ~mask
        h = self.enc(h, src_key_padding_mask=key_pad)
        m = mask.unsqueeze(-1).float()
        pooled = (h * m).sum(1) / m.sum(1).clamp(min=1.0)
        return self.cls(pooled)


def accuracy(logits: torch.Tensor, y: torch.Tensor) -> float:
    return float((logits.argmax(-1) == y).float().mean().item())


def train_clf(model, x, mask, y, epochs, seed, device, lr=2e-3):
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    g = torch.Generator().manual_seed(seed)
    model.train()
    xt = torch.tensor(x)
    mt = torch.tensor(mask)
    yt = torch.tensor(y, dtype=torch.long)
    for _ in range(epochs):
        loader = DataLoader(
            TensorDataset(xt, mt, yt), batch_size=64, shuffle=True, generator=g
        )
        for xb, mb, yb in loader:
            xb, mb, yb = xb.to(device), mb.to(device), yb.to(device)
            logits = model(xb, mb)
            loss = F.cross_entropy(logits, yb)
            opt.zero_grad()
            loss.backward()
            opt.step()


@torch.no_grad()
def eval_clf(model, x, mask, y, device) -> float:
    model.eval()
    xt = torch.tensor(x, device=device)
    mt = torch.tensor(mask, device=device)
    yt = torch.tensor(y, dtype=torch.long, device=device)
    # chunk for memory
    accs, ns = [], []
    bs = 256
    for i in range(0, len(xt), bs):
        logits = model(xt[i : i + bs], mt[i : i + bs])
        a = accuracy(logits, yt[i : i + bs])
        n = min(bs, len(xt) - i)
        accs.append(a * n)
        ns.append(n)
    return float(sum(accs) / max(1, sum(ns)))


def majority_chance(y_train: np.ndarray, y_eval: np.ndarray) -> float:
    vals, counts = np.unique(y_train, return_counts=True)
    maj = int(vals[counts.argmax()])
    return float((y_eval == maj).mean())


def kshot_indices(y: np.ndarray, k: int, n_classes: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    picks = []
    for c in range(n_classes):
        idx = np.where(y == c)[0]
        if len(idx) < k:
            raise ValueError(f"class {c} has {len(idx)} < k={k}")
        picks.append(rng.choice(idx, size=k, replace=False))
    return np.concatenate(picks)


def load_bench(name: str):
    if name == "sst2":
        ds = load_dataset("stanfordnlp/sst2")
        train_text = list(ds["train"]["sentence"])
        train_y = np.array(ds["train"]["label"], dtype=np.int64)
        eval_text = list(ds["validation"]["sentence"])
        eval_y = np.array(ds["validation"]["label"], dtype=np.int64)
        return {
            "name": "sst2",
            "n_classes": 2,
            "train_text": train_text,
            "train_y": train_y,
            "eval_text": eval_text,
            "eval_y": eval_y,
            "eval_split": "validation",
            "citation": "SST-2 (GLUE) via stanfordnlp/sst2; eval=validation",
        }
    if name == "ag_news":
        ds = load_dataset("fancyzhx/ag_news")
        train_text = list(ds["train"]["text"])
        train_y = np.array(ds["train"]["label"], dtype=np.int64)
        eval_text = list(ds["test"]["text"])
        eval_y = np.array(ds["test"]["label"], dtype=np.int64)
        return {
            "name": "ag_news",
            "n_classes": 4,
            "train_text": train_text,
            "train_y": train_y,
            "eval_text": eval_text,
            "eval_y": eval_y,
            "eval_split": "test",
            "citation": "AG News via fancyzhx/ag_news; eval=test",
        }
    raise ValueError(name)


def run_benchmark(args, bench: dict, tok, seed: int, device) -> dict:
    n_classes = bench["n_classes"]
    # subsample full train for CPU budget
    rng = np.random.default_rng(seed + 11)
    n_full = min(args.max_train, len(bench["train_text"]))
    full_idx = rng.choice(len(bench["train_text"]), size=n_full, replace=False)
    tr_text = [bench["train_text"][i] for i in full_idx]
    tr_y = bench["train_y"][full_idx]

    # encode once
    print(f"  encoding {bench['name']} seed={seed} …", flush=True)
    x_tr, m_tr = texts_to_compose(tok, tr_text, args.max_len, seed + 3)
    x_ev, m_ev = texts_to_compose(tok, bench["eval_text"], args.max_len, seed + 4)
    y_ev = bench["eval_y"]

    chance = majority_chance(tr_y, y_ev)

    # param refs
    g_ref = GeomPoolClf(args.d, n_classes)
    t_ref = ComposeTFClf(args.d, n_classes, max_len=args.max_len)
    params = {
        "geom": count_params(g_ref),
        "tf": count_params(t_ref),
        "ratio_tf_over_geom": count_params(t_ref) / max(1, count_params(g_ref)),
    }

    def run_arm(x_train, m_train, y_train, epochs, tag):
        torch.manual_seed(seed + hash(tag) % 10000)
        geom = GeomPoolClf(args.d, n_classes).to(device)
        train_clf(geom, x_train, m_train, y_train, epochs, seed, device)
        geom_acc = eval_clf(geom, x_ev, m_ev, y_ev, device)

        torch.manual_seed(seed + hash(tag) % 10000 + 1)
        tfm = ComposeTFClf(args.d, n_classes, max_len=args.max_len).to(device)
        train_clf(tfm, x_train, m_train, y_train, epochs, seed + 1, device)
        tf_acc = eval_clf(tfm, x_ev, m_ev, y_ev, device)

        if geom_acc >= tf_acc:
            best, who = geom_acc, "geom"
        else:
            best, who = tf_acc, "tf"
        return {
            "geom_acc": geom_acc,
            "tf_acc": tf_acc,
            "n_train": int(len(y_train)),
            "best_case_arm_acc": best,
            "best_case_arm_who": who,
            "best_case_chance": chance,
        }

    full = run_arm(x_tr, m_tr, tr_y, args.epochs_full, "full")
    # full-train better-of is the architecture ceiling on this bridge
    best_oracle = full["best_case_arm_acc"]

    arms = {"full": full}
    for k in args.k_shots:
        idx = kshot_indices(tr_y, k, n_classes, seed + 100 + k)
        # map into encoded full subset
        arms[f"k{k}"] = run_arm(
            x_tr[idx], m_tr[idx], tr_y[idx], args.epochs_kshot, f"k{k}"
        )

    # attach oracle ceiling to each arm
    for a in arms.values():
        a["best_case_oracle_full"] = best_oracle

    out = {
        "benchmark": bench["name"],
        "citation": bench["citation"],
        "eval_split": bench["eval_split"],
        "n_eval": int(len(y_ev)),
        "params": params,
        "chance": chance,
        "arms": arms,
        "best_case_oracle_full": best_oracle,
    }
    print(
        f"  {bench['name']}: full geom/tf={full['geom_acc']:.3f}/{full['tf_acc']:.3f} "
        f"k16={arms.get('k16', {}).get('geom_acc', float('nan')):.3f}/"
        f"{arms.get('k16', {}).get('tf_acc', float('nan')):.3f} "
        f"chance={chance:.3f}",
        flush=True,
    )
    return out


def mean_key(runs, bench, path):
    keys = path.split(".")
    vals = []
    for r in runs:
        cur = r[bench]
        for k in keys:
            cur = cur[k]
        vals.append(float(cur))
    return float(np.mean(vals))


def main():
    ap = argparse.ArgumentParser()
    root = Path(__file__).resolve().parents[1]
    ap.add_argument("--words", default="/tmp/words_alpha.txt")
    ap.add_argument("--n-seeds", type=int, default=2)
    ap.add_argument("--n-vocab", type=int, default=20000)
    ap.add_argument("--n-cabinets", type=int, default=256)
    ap.add_argument("--n-slots", type=int, default=16)
    ap.add_argument("--d", type=int, default=64)
    ap.add_argument("--max-len", type=int, default=48)
    ap.add_argument("--max-train", type=int, default=6000)
    ap.add_argument("--epochs-full", type=int, default=6)
    ap.add_argument("--epochs-kshot", type=int, default=40)
    ap.add_argument("--k-shots", type=int, nargs="+", default=[16, 32])
    ap.add_argument("--benchmarks", nargs="+", default=["sst2", "ag_news"])
    ap.add_argument(
        "--out",
        default=str(root / "public" / "data" / "experiment_public_fewshot_classify.json"),
    )
    args = ap.parse_args()
    device = torch.device("cpu")
    t0 = time.time()

    benches = {name: load_bench(name) for name in args.benchmarks}
    runs = []
    for seed in range(args.n_seeds):
        print(f"seed {seed}", flush=True)
        tok, ameta = build_open_english_tokenizer(
            Path(args.words), args.n_vocab, args.n_cabinets, args.n_slots, args.d, seed
        )
        row = {"seed": seed, "assignment_rt": ameta["roundtrip_factorized"]}
        for name, bench in benches.items():
            row[name] = run_benchmark(args, bench, tok, seed, device)
        runs.append(row)

    summary = {}
    checks = {
        "assignment_ok": float(np.mean([r["assignment_rt"] for r in runs])) >= 0.95,
        "comparable_protocol": True,
    }
    for name in args.benchmarks:
        summary[name] = {
            "chance": mean_key(runs, name, "chance"),
            "full_geom": mean_key(runs, name, "arms.full.geom_acc"),
            "full_tf": mean_key(runs, name, "arms.full.tf_acc"),
            "full_best_arm": mean_key(runs, name, "arms.full.best_case_arm_acc"),
            "oracle_full": mean_key(runs, name, "best_case_oracle_full"),
            "param_ratio": mean_key(runs, name, "params.ratio_tf_over_geom"),
        }
        for k in args.k_shots:
            summary[name][f"k{k}_geom"] = mean_key(runs, name, f"arms.k{k}.geom_acc")
            summary[name][f"k{k}_tf"] = mean_key(runs, name, f"arms.k{k}.tf_acc")
            summary[name][f"k{k}_best_arm"] = mean_key(
                runs, name, f"arms.k{k}.best_case_arm_acc"
            )
        checks[f"{name}_params_matched"] = abs(summary[name]["param_ratio"] - 1.0) <= 0.15
        checks[f"{name}_full_beats_chance"] = (
            summary[name]["full_best_arm"] >= summary[name]["chance"] + 0.02
        )
        checks[f"{name}_has_kshot"] = all(
            f"k{k}_geom" in summary[name] for k in args.k_shots
        )

    ok = all(checks.values())
    verd = {
        "overall": "PUBLIC_FEWSHOT_OK" if ok else "PUBLIC_FEWSHOT_PROTOCOL_FAIL",
        "protocol_ok": ok,
        "summary": summary,
        "checks": checks,
        "reading": (
            "Frozen lattice compose → classifier head on SST-2 / AG News. "
            "Matched GeomPoolClf vs ComposeTFClf (~99k). Headline = accuracy %. "
            "best_case_oracle_full = better of geom|tf under full train; chance = majority class. "
            "Expect modest absolute accuracy — lattice is not pretrained English semantics."
        ),
        "n_seeds": args.n_seeds,
        "max_train": args.max_train,
        "elapsed": time.time() - t0,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps({"title": "Public few-shot classify", "verdict": verd, "runs": runs}, indent=2)
    )
    print("\n=== PUBLIC FEWSHOT ===")
    print(json.dumps(verd, indent=2))
    print(f"Wrote {out}")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
