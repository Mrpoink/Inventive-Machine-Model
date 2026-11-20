#!/usr/bin/env python3
"""
Phase 2.3 — one-shot / prototype acquisition (no SGD required).
See PHASE2_ONESHOT.md.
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
import torch.nn.functional as F

from experiment_phase1_real_emb import (
    DistHead,
    FlatUntied,
    TiedCE,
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
from experiment_phase2_text import build_vocab_glove, read_wikitext, tokens_to_windows
from ideas.codebook import IdeaPositionCodebook
from statsutil import mean_ci_95


def split_target_windows(
    seq: np.ndarray,
    word: int,
    support_k: int,
    query_q: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Disjoint support/query where gold next == word somewhere in the window."""
    all_t = windows_containing(seq, word, as_target=True, limit=support_k + query_q + 8, rng=rng)
    if len(all_t) < 2:
        empty = np.zeros((0, seq.shape[1]), dtype=np.int64)
        return empty, empty
    rng.shuffle(all_t)
    n_sup = min(support_k, max(1, len(all_t) // 2))
    n_q = min(query_q, len(all_t) - n_sup)
    if n_q < 1:
        empty = np.zeros((0, seq.shape[1]), dtype=np.int64)
        return empty, empty
    return all_t[:n_sup], all_t[n_sup : n_sup + n_q]


@torch.no_grad()
def prototype_fill(
    arm: str,
    model: nn.Module,
    emb_work: np.ndarray,
    word: int,
    support: np.ndarray,
    device: torch.device,
    codebook: IdeaPositionCodebook | None,
) -> np.ndarray:
    """Closed-form: place decode vector at mean model prediction on support (no SGD)."""
    if len(support) == 0:
        return emb_work
    out = emb_work.copy()
    emb_t = torch.tensor(emb_work, dtype=torch.float32, device=device)
    yb = torch.tensor(support, dtype=torch.long, device=device)
    xb = emb_t[yb[:, :-1]]
    gold = yb[:, 1:]
    mask = gold == word
    if int(mask.sum()) == 0:
        return out

    if arm == "flat_untied":
        assert isinstance(model, FlatUntied)
        h = model.trunk(xb)
        vec = h[mask].mean(dim=0)
        # Norm-match other class rows so proto cannot win via ‖h‖² inflation.
        other = torch.ones(model.out.weight.shape[0], dtype=torch.bool, device=device)
        other[word] = False
        target_norm = model.out.weight.data[other].norm(dim=1).median().clamp(min=1e-3)
        vec = vec / (vec.norm() + 1e-8) * target_norm
        model.out.weight.data[word] = vec
        return out

    if arm == "tied_ce":
        assert isinstance(model, TiedCE)
        e_hat = F.normalize(model.to_e(model.trunk(xb)), dim=-1)
        vec = e_hat[mask].mean(dim=0)
        out[word] = F.normalize(vec, dim=0).cpu().numpy()
        return out

    if arm in ("raw_dist", "lattice_A"):
        assert isinstance(model, DistHead)
        # Same raw-E path used at acquire eval (lattice pretrain, raw spell).
        e_hat = model.forward_e(xb)
        vec = e_hat[mask].mean(dim=0)
        out[word] = F.normalize(vec, dim=0).cpu().numpy()
        return out

    raise ValueError(arm)


def run_seed(
    emb_oracle: np.ndarray,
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
            "none_mrr": [],
            "proto_acc": [],
            "proto_mrr": [],
            "sgd_acc": [],
            "sgd_mrr": [],
        }
        n_ok = 0
        for w in acquire_words:
            support, query = split_target_windows(
                stream_ids_full, w, support_k, query_q, rng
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
            "sgd_minus_proto": avg(buckets["sgd_acc"]) - avg(buckets["proto_acc"])
            if buckets["sgd_acc"] and buckets["proto_acc"]
            else float("nan"),
            "pretrain_seconds": pretrain_s,
            "peak_alloc_mb": mem["peak_alloc_mb"],
            "n_params": float(sum(p.numel() for p in model.parameters())),
            "chance": 1.0 / emb_oracle.shape[0],
        }
        print(
            f"→ s{seed}/{arm:12s} none={row['none_acc']:.3f} "
            f"proto={row['proto_acc']:.3f} sgd={row['sgd_acc']:.3f} "
            f"Δproto={row['proto_minus_none']:+.3f} words={n_ok}",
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
        default=str(root / "public" / "data" / "experiment_phase2_oneshot.json"),
    )
    args = ap.parse_args()

    glove_path = Path(args.glove)
    wt = Path(args.wikitext_dir)
    if not glove_path.exists():
        raise SystemExit("Run phase1_download_glove.py")
    if not (wt / "wiki.train.raw").exists():
        raise SystemExit("Run phase2_download_wikitext.py")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"PHASE2 ONESHOT device={device} arms={args.arms}", flush=True)
    t0 = time.time()

    g_words, g_emb = load_glove(glove_path, args.glove_max)
    train_toks = read_wikitext(wt / "wiki.train.raw")
    valid_toks = read_wikitext(wt / "wiki.valid.raw") if (wt / "wiki.valid.raw").exists() else []
    words, emb, stoi = build_vocab_glove(
        train_toks, g_words, g_emb, args.max_vocab, args.min_freq
    )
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
        "sgd_minus_proto",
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

    chance = 1.0 / len(words)
    best_none = max((m(a, "none_acc") for a in summary), default=0.0)
    best_proto = max((m(a, "proto_acc") for a in summary), default=0.0)
    o1 = best_none <= 2 * chance + 0.02
    o2 = best_proto >= best_none + 0.05 if best_none == best_none else False
    o3 = (
        "lattice_A" in summary
        and m("lattice_A", "proto_acc") >= m("lattice_A", "none_acc") + 0.05
    )
    o4 = (
        "lattice_A" in summary
        and "raw_dist" in summary
        and m("lattice_A", "proto_acc") >= m("raw_dist", "proto_acc") - 0.02
    )
    if not o2:
        overall = "P23_NO_ONESHOT"
    elif o1 and o2 and o3 and o4:
        overall = "P23_IDEAS_ONESHOT"
    elif o1 and o2 and o3:
        overall = "P23_ONESHOT_OK"
    elif o1 and o2:
        overall = "P23_ONESHOT_OK_NO_IDEA"
    else:
        overall = "P23_MIXED"

    verd = {
        "overall": overall,
        "claims": [
            {"claim": "O1 none weak", "supported": bool(o1), "best_none": best_none, "chance": chance},
            {"claim": "O2 prototype helps", "supported": bool(o2), "best_proto": best_proto},
            {"claim": "O3 lattice prototype works", "supported": bool(o3)},
            {"claim": "O4 lattice ≥ raw prototype", "supported": bool(o4)},
        ],
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(
            {
                "title": "Phase 2.3 one-shot / prototype acquisition",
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
            f"Δproto={e['proto_minus_none']['mean']:+.3f}"
        )
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
