#!/usr/bin/env python3
"""
Time/space comparison: GeomPoolClf vs ComposeTFClf on SST-2 + AG News.

Measures (per model, same data):
  - trainable params
  - peak RSS delta during train+eval (Linux)
  - wall-clock train + eval
  - lattice footprint (mu+sigma+lexicon estimate)

Not a throughput leaderboard — comparable resource profile under the public bridge.
"""

from __future__ import annotations

import argparse
import json
import resource
import time
from pathlib import Path

import numpy as np
import torch

from experiment_open_english_walks_compare import build_open_english_tokenizer
from experiment_public_fewshot_classify import (
    ComposeTFClf,
    GeomPoolClf,
    count_params,
    eval_clf,
    load_bench,
    texts_to_compose,
    train_clf,
)


def rss_mb() -> float:
    # Linux: ru_maxrss is KB
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def lattice_bytes(tok) -> dict:
    mu = int(tok.mu.nbytes)
    sig = int(tok.sigma.nbytes)
    # lexicon approx: word strings + int addrs (rough)
    lex = sum(len(w) + 8 for w in tok.word_to_addr)
    cat = int(tok.catalog.nbytes) if tok.catalog is not None else 0
    return {
        "mu_bytes": mu,
        "sigma_bytes": sig,
        "catalog_bytes": cat,
        "lexicon_est_bytes": lex,
        "total_est_mb": (mu + sig + cat + lex) / (1024 * 1024),
    }


def profile_model(name, model, x_tr, m_tr, y_tr, x_ev, m_ev, y_ev, epochs, seed, device):
    # force RSS sample before
    rss0 = rss_mb()
    t0 = time.time()
    train_clf(model, x_tr, m_tr, y_tr, epochs, seed, device)
    train_s = time.time() - t0
    t1 = time.time()
    acc = eval_clf(model, x_ev, m_ev, y_ev, device)
    eval_s = time.time() - t1
    rss1 = rss_mb()
    return {
        "model": name,
        "params": count_params(model),
        "train_sec": train_s,
        "eval_sec": eval_s,
        "total_sec": train_s + eval_s,
        "acc": acc,
        "rss_before_mb": rss0,
        "rss_after_mb": rss1,
        "rss_delta_mb": max(0.0, rss1 - rss0),
        "peak_rss_mb": rss1,
    }


def run_bench(args, bench_name: str, tok, seed: int, device) -> dict:
    bench = load_bench(bench_name)
    rng = np.random.default_rng(seed + 11)
    n = min(args.max_train, len(bench["train_text"]))
    idx = rng.choice(len(bench["train_text"]), size=n, replace=False)
    tr_text = [bench["train_text"][i] for i in idx]
    tr_y = bench["train_y"][idx]

    t_enc0 = time.time()
    x_tr, m_tr = texts_to_compose(tok, tr_text, args.max_len, seed + 3)
    x_ev, m_ev = texts_to_compose(tok, bench["eval_text"], args.max_len, seed + 4)
    encode_sec = time.time() - t_enc0
    y_ev = bench["eval_y"]

    torch.manual_seed(seed)
    geom = GeomPoolClf(args.d, bench["n_classes"]).to(device)
    g = profile_model(
        "geom", geom, x_tr, m_tr, tr_y, x_ev, m_ev, y_ev, args.epochs, seed, device
    )

    torch.manual_seed(seed + 1)
    tfm = ComposeTFClf(args.d, bench["n_classes"], max_len=args.max_len).to(device)
    t = profile_model(
        "tf", tfm, x_tr, m_tr, tr_y, x_ev, m_ev, y_ev, args.epochs, seed + 1, device
    )

    return {
        "benchmark": bench_name,
        "n_train": n,
        "n_eval": int(len(y_ev)),
        "encode_sec": encode_sec,
        "geom": g,
        "tf": t,
        "speedup_train_geom_over_tf": t["train_sec"] / max(1e-9, g["train_sec"]),
        "speedup_total_geom_over_tf": t["total_sec"] / max(1e-9, g["total_sec"]),
    }


def main():
    ap = argparse.ArgumentParser()
    root = Path(__file__).resolve().parents[1]
    ap.add_argument("--words", default="/tmp/words_alpha.txt")
    ap.add_argument("--n-seeds", type=int, default=2)
    ap.add_argument("--n-vocab", type=int, default=20000)
    ap.add_argument("--d", type=int, default=64)
    ap.add_argument("--max-len", type=int, default=48)
    ap.add_argument("--max-train", type=int, default=6000)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--benchmarks", nargs="+", default=["sst2", "ag_news"])
    ap.add_argument(
        "--out",
        default=str(root / "public" / "data" / "benchmark_time_space.json"),
    )
    args = ap.parse_args()
    device = torch.device("cpu")
    t0 = time.time()
    rows = []
    lattice = None
    for seed in range(args.n_seeds):
        print(f"seed {seed}", flush=True)
        tok, _ = build_open_english_tokenizer(
            Path(args.words), args.n_vocab, 256, 16, args.d, seed
        )
        if lattice is None:
            lattice = lattice_bytes(tok)
        seed_row = {"seed": seed}
        for b in args.benchmarks:
            print(f"  {b}", flush=True)
            seed_row[b] = run_bench(args, b, tok, seed, device)
            print(
                f"    geom {seed_row[b]['geom']['total_sec']:.1f}s "
                f"tf {seed_row[b]['tf']['total_sec']:.1f}s "
                f"peakRSS~{max(seed_row[b]['geom']['peak_rss_mb'], seed_row[b]['tf']['peak_rss_mb']):.0f}MB",
                flush=True,
            )
        rows.append(seed_row)

    def avg(bench, model, key):
        return float(np.mean([r[bench][model][key] for r in rows]))

    summary = {
        "lattice": lattice,
        "benchmarks": {},
    }
    for b in args.benchmarks:
        summary["benchmarks"][b] = {
            "geom_params": avg(b, "geom", "params"),
            "tf_params": avg(b, "tf", "params"),
            "geom_train_sec": avg(b, "geom", "train_sec"),
            "tf_train_sec": avg(b, "tf", "train_sec"),
            "geom_eval_sec": avg(b, "geom", "eval_sec"),
            "tf_eval_sec": avg(b, "tf", "eval_sec"),
            "geom_total_sec": avg(b, "geom", "total_sec"),
            "tf_total_sec": avg(b, "tf", "total_sec"),
            "geom_peak_rss_mb": avg(b, "geom", "peak_rss_mb"),
            "tf_peak_rss_mb": avg(b, "tf", "peak_rss_mb"),
            "geom_acc": avg(b, "geom", "acc"),
            "tf_acc": avg(b, "tf", "acc"),
            "encode_sec": float(np.mean([r[b]["encode_sec"] for r in rows])),
            "train_speedup_geom_over_tf": float(
                np.mean([r[b]["speedup_train_geom_over_tf"] for r in rows])
            ),
        }

    verd = {
        "overall": "TIME_SPACE_PROFILED",
        "summary": summary,
        "n_seeds": args.n_seeds,
        "elapsed": time.time() - t0,
        "note": (
            "Peak RSS is process cumulative max (Linux ru_maxrss); deltas are noisy when "
            "models run sequentially in one process. Prefer wall-time and param counts for comparison."
        ),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"title": "Time/space profile", "verdict": verd, "runs": rows}, indent=2))
    print(json.dumps(verd, indent=2))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
