#!/usr/bin/env python3
"""
Phase 2.4 — definition/naming support → natural WikiText usage query.
See PHASE2_DEFINE.md.
"""

from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from experiment_phase1_real_emb import (
    _peak_mem_mb,
    _reset_peak_mem,
    choose_type_holdout,
    fit_codebook_grid,
    load_glove,
)
from experiment_phase2_acquire import (
    adapt_word,
    blind_holdout_rows,
    eval_word_query,
    filter_windows_without,
    pretrain_arm,
    windows_containing,
)
from experiment_phase2_oneshot import prototype_fill
from experiment_phase2_text import build_vocab_glove, read_wikitext, tokens_to_windows
from ideas.codebook import IdeaPositionCodebook
from statsutil import mean_ci_95

# Naming / definition frames. `{w}` is the novel word; all other tokens must be in-vocab.
DEFINE_TEMPLATES = [
    "this is called a {w}",
    "this is known as {w}",
    "another name for this is {w}",
    "people call this {w}",
    "the word for this is {w}",
    "one word for this is {w}",
    "they refer to this as {w}",
    "a common name is {w}",
    "it is called {w}",
    "we call this {w}",
    "the term for this is {w}",
    "also known as {w}",
]


def _pad_left(ids: list[int], seq_len: int, pad_id: int) -> list[int]:
    if len(ids) >= seq_len:
        return ids[-seq_len:]
    return [pad_id] * (seq_len - len(ids)) + ids


def build_definition_support(
    word_id: int,
    word_str: str,
    stoi: dict[str, int],
    seq_len: int,
    k: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Synthetic windows where gold next == word_id at the final position."""
    pad = stoi.get("the", next(iter(stoi.values())))
    rows: list[list[int]] = []
    templates = list(DEFINE_TEMPLATES)
    rng.shuffle(templates)
    for tmpl in templates:
        text = tmpl.format(w=word_str)
        toks = text.split()
        ids: list[int] = []
        ok = True
        for t in toks:
            if t == word_str:
                ids.append(word_id)
            elif t in stoi:
                ids.append(stoi[t])
            else:
                ok = False
                break
        if not ok or word_id not in ids:
            continue
        # Ensure last token is the word so final next-predict slot is clean:
        # window = context… + word  → evaluate positions where gold==word.
        if ids[-1] != word_id:
            ids.append(word_id)
        win = _pad_left(ids, seq_len, pad)
        rows.append(win)
        if len(rows) >= k:
            break
    # If templates exhausted, duplicate with light left-pad jitter
    while 0 < len(rows) < k:
        base = list(rows[len(rows) % len(rows)])
        shift = int(rng.integers(0, 3))
        base = [pad] * shift + base
        rows.append(_pad_left(base, seq_len, pad))
    if not rows:
        return np.zeros((0, seq_len), dtype=np.int64)
    return np.asarray(rows[:k], dtype=np.int64)


def run_seed(
    emb_oracle: np.ndarray,
    words: list[str],
    stoi: dict[str, int],
    stream_ids_full: np.ndarray,
    holdout: set[int],
    acquire_words: list[int],
    arms: list[str],
    seed: int,
    device: torch.device,
    pretrain_epochs: int,
    temp: float,
    ce_weight: float,
    support_k: int,
    query_q: int,
    adapt_steps: int,
    adapt_lr: float,
    seq_len: int,
    codebook: IdeaPositionCodebook,
) -> list[dict[str, Any]]:
    rng = np.random.default_rng(seed + 99)
    emb_blind, _ = blind_holdout_rows(emb_oracle, holdout, seed=seed + 7)
    pretrain_seq = filter_windows_without(stream_ids_full, holdout)
    if len(pretrain_seq) < 100:
        raise SystemExit("Too few pretrain windows after filtering acquire words")

    results: list[dict[str, Any]] = []
    for arm in arms:
        print(f"  pretrain {arm} on {len(pretrain_seq)} windows…", flush=True)
        _reset_peak_mem(device)
        t0 = time.perf_counter()
        model = pretrain_arm(
            arm,
            emb_blind,
            pretrain_seq,
            device,
            pretrain_epochs,
            seed,
            temp,
            ce_weight,
            codebook if arm == "lattice_A" else None,
        )
        pretrain_s = time.perf_counter() - t0
        mem = _peak_mem_mb(device)

        buckets: dict[str, list[float]] = {
            "none_acc": [],
            "proto_acc": [],
            "sgd_acc": [],
            "none_mrr": [],
            "proto_mrr": [],
            "sgd_mrr": [],
        }
        n_ok = 0
        for w in acquire_words:
            support = build_definition_support(
                w, words[w], stoi, seq_len, support_k, rng
            )
            query = windows_containing(
                stream_ids_full, w, as_target=True, limit=query_q, rng=rng
            )
            if len(support) == 0 or len(query) == 0:
                continue
            n_ok += 1

            r_none = eval_word_query(
                arm, model, emb_blind, query, w, device, temp, codebook if arm == "lattice_A" else None
            )

            model_p = copy.deepcopy(model)
            emb_p = prototype_fill(
                arm, model_p, emb_blind.copy(), w, support, device, codebook if arm == "lattice_A" else None
            )
            r_proto = eval_word_query(
                arm, model_p, emb_p, query, w, device, temp, codebook if arm == "lattice_A" else None
            )

            model_s = copy.deepcopy(model)
            emb_s = adapt_word(
                arm,
                model_s,
                emb_blind.copy(),
                w,
                support,
                device,
                temp,
                adapt_steps,
                adapt_lr,
                codebook if arm == "lattice_A" else None,
            )
            r_sgd = eval_word_query(
                arm, model_s, emb_s, query, w, device, temp, codebook if arm == "lattice_A" else None
            )

            if r_none["acc"] == r_none["acc"]:
                buckets["none_acc"].append(r_none["acc"])
                buckets["none_mrr"].append(r_none["mrr"])
            if r_proto["acc"] == r_proto["acc"]:
                buckets["proto_acc"].append(r_proto["acc"])
                buckets["proto_mrr"].append(r_proto["mrr"])
            if r_sgd["acc"] == r_sgd["acc"]:
                buckets["sgd_acc"].append(r_sgd["acc"])
                buckets["sgd_mrr"].append(r_sgd["mrr"])

        def avg(xs: list[float]) -> float:
            return float(np.mean(xs)) if xs else float("nan")

        row = {
            "arm": arm,
            "seed": seed,
            "n_words_eval": float(n_ok),
            "none_acc": avg(buckets["none_acc"]),
            "none_mrr": avg(buckets["none_mrr"]),
            "proto_acc": avg(buckets["proto_acc"]),
            "proto_mrr": avg(buckets["proto_mrr"]),
            "sgd_acc": avg(buckets["sgd_acc"]),
            "sgd_mrr": avg(buckets["sgd_mrr"]),
            "proto_minus_none": avg(buckets["proto_acc"]) - avg(buckets["none_acc"])
            if buckets["proto_acc"] and buckets["none_acc"]
            else float("nan"),
            "best_minus_none": max(avg(buckets["proto_acc"]), avg(buckets["sgd_acc"]))
            - avg(buckets["none_acc"])
            if buckets["none_acc"] and buckets["proto_acc"] and buckets["sgd_acc"]
            else float("nan"),
            "pretrain_seconds": pretrain_s,
            "peak_alloc_mb": mem["peak_alloc_mb"],
            "n_params": float(sum(p.numel() for p in model.parameters())),
            "chance": 1.0 / emb_oracle.shape[0],
        }
        print(
            f"→ s{seed}/{arm:12s} none={row['none_acc']:.3f} "
            f"proto={row['proto_acc']:.3f} sgd={row['sgd_acc']:.3f} "
            f"Δbest={row['best_minus_none']:+.3f} words={n_ok}",
            flush=True,
        )
        results.append(row)
    return results


def main() -> None:
    ap = argparse.ArgumentParser()
    root = Path(__file__).resolve().parents[1]
    ap.add_argument("--glove", default=str(root / "data" / "glove" / "glove.6B.50d.txt"))
    ap.add_argument("--wikitext-dir", default=str(root / "data" / "wikitext-2-raw"))
    ap.add_argument("--max-vocab", type=int, default=2000)
    ap.add_argument("--glove-max", type=int, default=40000)
    ap.add_argument("--min-freq", type=int, default=5)
    ap.add_argument("--seq-len", type=int, default=32)
    ap.add_argument("--stride", type=int, default=16)
    ap.add_argument("--max-windows", type=int, default=6000)
    ap.add_argument("--holdout-frac", type=float, default=0.05)
    ap.add_argument("--n-acquire", type=int, default=30)
    ap.add_argument("--support-k", type=int, default=8)
    ap.add_argument("--query-q", type=int, default=16)
    ap.add_argument("--adapt-steps", type=int, default=80)
    ap.add_argument("--adapt-lr", type=float, default=5e-2)
    ap.add_argument("--pretrain-epochs", type=int, default=30)
    ap.add_argument("--n-seeds", type=int, default=2)
    ap.add_argument("--temp", type=float, default=0.3)
    ap.add_argument("--ce-weight", type=float, default=0.25)
    ap.add_argument(
        "--arms",
        nargs="+",
        default=["flat_untied", "tied_ce", "raw_dist", "lattice_A"],
    )
    ap.add_argument("--fixed-cs", default="512,8")
    ap.add_argument(
        "--out",
        default=str(root / "public" / "data" / "experiment_phase2_define.json"),
    )
    args = ap.parse_args()

    glove_path = Path(args.glove)
    wt = Path(args.wikitext_dir)
    if not glove_path.exists():
        raise SystemExit("Run phase1_download_glove.py")
    if not (wt / "wiki.train.raw").exists():
        raise SystemExit("Run phase2_download_wikitext.py")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"PHASE2 DEFINE device={device} arms={args.arms}", flush=True)
    t0 = time.time()

    g_words, g_emb = load_glove(glove_path, args.glove_max)
    train_toks = read_wikitext(wt / "wiki.train.raw")
    valid_toks = read_wikitext(wt / "wiki.valid.raw") if (wt / "wiki.valid.raw").exists() else []
    words, emb, stoi = build_vocab_glove(
        train_toks, g_words, g_emb, args.max_vocab, args.min_freq
    )
    # Drop templates that need missing glue words (report once).
    missing = sorted(
        {
            t
            for tmpl in DEFINE_TEMPLATES
            for t in tmpl.replace("{w}", "X").split()
            if t != "X" and t not in stoi
        }
    )
    if missing:
        print(f"note: glue OOV (templates may skip): {missing[:12]}", flush=True)
    print(f"vocab={len(words)}", flush=True)

    a, b = args.fixed_cs.split(",")
    fixed_cs = (int(a), int(b))
    cb, meta = fit_codebook_grid(emb, seed=0, grid=[fixed_cs], pick="coverage", fixed_cs=fixed_cs)
    print(
        f"codebook C={meta['chosen_C']} S={meta['chosen_S']} cov={meta['coverage']:.3f}",
        flush=True,
    )

    all_runs: list[dict[str, Any]] = []
    for seed in range(args.n_seeds):
        holdout = choose_type_holdout(len(words), args.holdout_frac, seed)
        rng = np.random.default_rng(seed + 3)
        acquire_words = list(
            rng.choice(sorted(holdout), size=min(args.n_acquire, len(holdout)), replace=False)
        )
        stream = train_toks + valid_toks
        seq, text_meta = tokens_to_windows(
            stream, stoi, args.seq_len, args.stride, args.max_windows, seed=seed + 21
        )
        print(
            f"seed {seed}: holdout={len(holdout)} acquire_eval={len(acquire_words)} "
            f"windows={len(seq)} bigram={text_meta['bigram_acc']:.3f}",
            flush=True,
        )
        runs = run_seed(
            emb,
            words,
            stoi,
            seq,
            holdout,
            acquire_words,
            args.arms,
            seed,
            device,
            args.pretrain_epochs,
            args.temp,
            args.ce_weight,
            args.support_k,
            args.query_q,
            args.adapt_steps,
            args.adapt_lr,
            args.seq_len,
            cb,
        )
        for r in runs:
            r["n_vocab"] = len(words)
            r["catalog_coverage"] = meta["coverage"]
        all_runs.extend(runs)

    by: dict[str, list] = {}
    for r in all_runs:
        by.setdefault(r["arm"], []).append(r)
    keys = [
        "none_acc",
        "proto_acc",
        "sgd_acc",
        "proto_minus_none",
        "best_minus_none",
        "none_mrr",
        "proto_mrr",
        "sgd_mrr",
        "pretrain_seconds",
        "peak_alloc_mb",
    ]
    summary = {
        a: {
            m: mean_ci_95([float(x[m]) for x in rs if x[m] == x[m]])
            for m in keys
            if any(x[m] == x[m] for x in rs)
        }
        for a, rs in sorted(by.items())
    }

    def m(arm: str, key: str) -> float:
        if arm not in summary or key not in summary[arm]:
            return float("nan")
        return summary[arm][key]["mean"]

    def best_mode(arm: str) -> float:
        return max(m(arm, "proto_acc"), m(arm, "sgd_acc"))

    chance = 1.0 / len(words)
    best_none = max((m(a, "none_acc") for a in summary), default=0.0)
    best_any = max((best_mode(a) for a in summary), default=0.0)
    d1 = best_none <= 2 * chance + 0.02
    d2 = best_any >= best_none + 0.05 if best_none == best_none else False
    d3 = "lattice_A" in summary and best_mode("lattice_A") >= m("lattice_A", "none_acc") + 0.05
    d4 = (
        "lattice_A" in summary
        and "raw_dist" in summary
        and best_mode("lattice_A") >= best_mode("raw_dist") - 0.02
    )
    if not d2:
        overall = "P24_NO_DEFINE"
    elif d1 and d2 and d3 and d4:
        overall = "P24_IDEAS_DEFINE"
    elif d1 and d2 and d3:
        overall = "P24_DEFINE_OK"
    elif d1 and d2:
        overall = "P24_DEFINE_OK_NO_IDEA"
    else:
        overall = "P24_MIXED"

    verd = {
        "overall": overall,
        "claims": [
            {"claim": "D1 none weak", "supported": bool(d1), "best_none": best_none, "chance": chance},
            {"claim": "D2 define→usage helps", "supported": bool(d2), "best_any": best_any},
            {"claim": "D3 lattice define→usage", "supported": bool(d3)},
            {"claim": "D4 lattice ≥ raw", "supported": bool(d4)},
        ],
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(
            {
                "title": "Phase 2.4 definition teach → usage query",
                "config": vars(args) | {"device": str(device)},
                "verdict": verd,
                "summary": summary,
                "runs": all_runs,
                "codebook": {k: meta[k] for k in meta if k != "trials"},
                "elapsed_seconds": time.time() - t0,
            },
            indent=2,
            default=str,
        )
    )
    print("\n=== VERDICT ===")
    print(json.dumps(verd, indent=2))
    print("=== means ===")
    for a, e in summary.items():
        print(
            f"{a:12s} none={e['none_acc']['mean']:.3f} "
            f"proto={e['proto_acc']['mean']:.3f} sgd={e['sgd_acc']['mean']:.3f} "
            f"Δbest={e['best_minus_none']['mean']:+.3f}"
        )
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
