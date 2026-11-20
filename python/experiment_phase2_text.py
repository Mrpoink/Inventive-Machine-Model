#!/usr/bin/env python3
"""
Phase 2.1 — WikiText-2 next-token with frozen GloVe (see PHASE2.md).

Arms: flat_untied, tied_ce, raw_dist, lattice_A
Sequences come from real text windows — not det_nn emb walks.
"""

from __future__ import annotations

import argparse
import json
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from experiment_phase1_real_emb import (
    DistHead,
    FlatUntied,
    TiedCE,
    _peak_mem_mb,
    _reset_peak_mem,
    _train_lattice_A,
    addr_logits_to_token_logits,
    choose_type_holdout,
    diagnose_slot_encode,
    eval_logits,
    fit_codebook_grid,
    load_glove,
    logits_ce,
    logits_dist,
    train_ce_model,
    train_dist_model,
)
from ideas.codebook import IdeaPositionCodebook
from statsutil import mean_ci_95

WORD_RE = re.compile(r"[a-z]+(?:'[a-z]+)?|[0-9]+")


def read_wikitext(path: Path) -> list[str]:
    text = path.read_text(encoding="utf-8", errors="ignore").lower()
    return WORD_RE.findall(text)


def build_vocab_glove(
    tokens: list[str],
    glove_words: list[str],
    glove_emb: np.ndarray,
    max_vocab: int,
    min_freq: int,
) -> tuple[list[str], np.ndarray, dict[str, int]]:
    glove_index = {w: i for i, w in enumerate(glove_words)}
    counts = Counter(t for t in tokens if t in glove_index)
    ranked = [w for w, c in counts.most_common() if c >= min_freq]
    ranked = ranked[:max_vocab]
    if len(ranked) < 50:
        raise SystemExit(f"Vocab too small ({len(ranked)}). Lower --min-freq or check data.")
    emb = np.stack([glove_emb[glove_index[w]] for w in ranked]).astype(np.float32)
    emb = emb / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-8)
    stoi = {w: i for i, w in enumerate(ranked)}
    return ranked, emb, stoi


def tokens_to_windows(
    tokens: list[str],
    stoi: dict[str, int],
    seq_len: int,
    stride: int,
    max_windows: int,
    seed: int,
) -> tuple[np.ndarray, dict[str, float]]:
    ids = [stoi[t] for t in tokens if t in stoi]
    if len(ids) < seq_len + 1:
        raise SystemExit("Not enough in-vocab tokens for windows")
    starts = list(range(0, len(ids) - seq_len + 1, max(1, stride)))
    rng = np.random.default_rng(seed)
    if len(starts) > max_windows:
        starts = list(rng.choice(starts, size=max_windows, replace=False))
        starts.sort()
    windows = np.stack([ids[s : s + seq_len] for s in starts]).astype(np.int64)
    # unigram / bigram baselines on these windows
    prev, nxt = windows[:, :-1], windows[:, 1:]
    # empirical bigram: most common next given prev in this set
    bigram: dict[int, Counter] = {}
    for p, n in zip(prev.reshape(-1).tolist(), nxt.reshape(-1).tolist()):
        bigram.setdefault(p, Counter())[n] += 1
    pred_bi = np.array(
        [bigram[int(p)].most_common(1)[0][0] if int(p) in bigram else -1 for p in prev.reshape(-1)],
        dtype=np.int64,
    ).reshape(prev.shape)
    bi_acc = float((pred_bi == nxt).mean())
    uni = Counter(nxt.reshape(-1).tolist()).most_common(1)[0][0]
    uni_acc = float((nxt == uni).mean())
    meta = {
        "n_windows": float(len(windows)),
        "n_token_stream": float(len(ids)),
        "bigram_acc": bi_acc,
        "unigram_acc": uni_acc,
        "chance": 1.0 / len(stoi),
    }
    return windows, meta


def _encode_seq(
    emb: np.ndarray, seq_ids: np.ndarray, cb: IdeaPositionCodebook
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    flat = emb[seq_ids.reshape(-1)]
    enc = cb.encode(flat)
    shape = seq_ids.shape
    return (
        enc.embedding.reshape(*shape, -1),
        enc.cluster.reshape(shape),
        enc.slot.reshape(shape),
    )


def nll_from_logits(logits: np.ndarray, gold: np.ndarray, mask: np.ndarray) -> float:
    if int(mask.sum()) == 0:
        return float("nan")
    # log_softmax NLL
    x = logits[mask]
    g = gold[mask]
    x = x - x.max(axis=1, keepdims=True)
    logp = x - np.log(np.exp(x).sum(axis=1, keepdims=True) + 1e-12)
    return float((-logp[np.arange(len(g)), g]).mean())


def run_one(
    emb: np.ndarray,
    seq_ids: np.ndarray,
    holdout: set[int],
    arm: str,
    seed: int,
    device: torch.device,
    epochs: int,
    temp: float,
    ce_weight: float,
    codebook: IdeaPositionCodebook | None,
) -> dict[str, Any]:
    y = seq_ids
    n_train = int(0.8 * len(y))
    dim = emb.shape[1]
    n_vocab = emb.shape[0]
    gold_te = y[n_train:][:, 1:]
    prev_te = y[n_train:][:, :-1]
    # dummy nearest (unused for language; keep API)
    nearest = np.arange(n_vocab)

    _reset_peak_mem(device)
    t0 = time.perf_counter()
    addr_seen = float("nan")
    addr_hold = float("nan")
    mean_drawer = float("nan")

    if arm == "flat_untied":
        x = emb[seq_ids]
        model: nn.Module = FlatUntied(dim, n_vocab)
        model = train_ce_model(model, x[:n_train], y[:n_train], holdout, epochs, seed, device)
        lg = logits_ce(model, x[n_train:], device)
    elif arm == "tied_ce":
        x = emb[seq_ids]
        model = TiedCE(dim, emb)
        model = train_ce_model(model, x[:n_train], y[:n_train], holdout, epochs, seed, device)
        lg = logits_ce(model, x[n_train:], device)
    elif arm == "raw_dist":
        x = emb[seq_ids]
        model = DistHead(dim, dim, emb)
        model = train_dist_model(
            model, x[:n_train], y[:n_train], holdout, epochs, seed, device, temp, ce_weight, False
        )
        lg = logits_dist(model, x[n_train:], temp, device)
    elif arm == "lattice_A":
        assert codebook is not None
        x, clusters, slots = _encode_seq(emb, seq_ids, codebook)
        L = codebook.composed_catalog()
        enc_all = codebook.encode(emb)
        token_addr = enc_all.cluster * codebook.n_slots + enc_all.slot
        _, counts = np.unique(token_addr, return_counts=True)
        mean_drawer = float(counts.mean())
        addr_y = clusters * codebook.n_slots + slots
        model = DistHead(dim, dim, L)
        model = _train_lattice_A(
            model,
            x[:n_train],
            addr_y[:n_train],
            y[:n_train],
            holdout,
            epochs,
            seed,
            device,
            temp,
            ce_weight,
        )
        addr_lg = logits_dist(model, x[n_train:], temp, device)
        gold_addr = addr_y[n_train:][:, 1:]
        hold_m = np.isin(gold_te, list(holdout))
        seen_m = ~hold_m
        pred_a = addr_lg.argmax(-1)
        if seen_m.any():
            addr_seen = float((pred_a[seen_m] == gold_addr[seen_m]).mean())
        if hold_m.any():
            addr_hold = float((pred_a[hold_m] == gold_addr[hold_m]).mean())
        lg = addr_logits_to_token_logits(addr_lg, token_addr)
    else:
        raise ValueError(arm)

    wall = time.perf_counter() - t0
    mem = _peak_mem_mb(device)
    metrics = eval_logits(lg, gold_te, prev_te, holdout, n_vocab, nearest)
    hold_m = np.isin(gold_te, list(holdout))
    seen_m = ~hold_m
    metrics["seen_nll"] = nll_from_logits(lg, gold_te, seen_m)
    metrics["holdout_nll"] = nll_from_logits(lg, gold_te, hold_m)
    metrics["seen_ppl"] = float(np.exp(metrics["seen_nll"])) if metrics["seen_nll"] == metrics["seen_nll"] else float("nan")
    metrics["holdout_ppl"] = (
        float(np.exp(metrics["holdout_nll"])) if metrics["holdout_nll"] == metrics["holdout_nll"] else float("nan")
    )
    metrics["addr_seen_acc"] = addr_seen
    metrics["addr_holdout_acc"] = addr_hold
    metrics["mean_drawer_size"] = mean_drawer
    metrics["wall_seconds"] = wall
    metrics["train_seconds"] = wall
    metrics["eval_seconds"] = 0.0
    metrics["peak_alloc_mb"] = mem["peak_alloc_mb"]
    metrics["peak_reserved_mb"] = mem["peak_reserved_mb"]
    metrics["rss_peak_mb"] = mem["rss_peak_mb"]
    metrics["n_params"] = int(sum(p.numel() for p in model.parameters()))
    return {"arm": arm, "seed": seed, **metrics}


def main() -> None:
    ap = argparse.ArgumentParser()
    root = Path(__file__).resolve().parents[1]
    ap.add_argument("--glove", default=str(root / "data" / "glove" / "glove.6B.50d.txt"))
    ap.add_argument("--wikitext-dir", default=str(root / "data" / "wikitext-2-raw"))
    ap.add_argument("--max-vocab", type=int, default=2000)
    ap.add_argument("--glove-max", type=int, default=40000, help="GloVe rows to load")
    ap.add_argument("--min-freq", type=int, default=5)
    ap.add_argument("--seq-len", type=int, default=32)
    ap.add_argument("--stride", type=int, default=16)
    ap.add_argument("--max-windows", type=int, default=4000)
    ap.add_argument("--holdout-frac", type=float, default=0.05)
    ap.add_argument("--n-seeds", type=int, default=3)
    ap.add_argument("--max-epochs", type=int, default=40)
    ap.add_argument("--temp", type=float, default=0.3)
    ap.add_argument("--ce-weight", type=float, default=0.25)
    ap.add_argument(
        "--arms",
        nargs="+",
        default=["flat_untied", "tied_ce", "raw_dist", "lattice_A"],
    )
    ap.add_argument("--fixed-cs", default="512,8")
    ap.add_argument("--codebook-pick", choices=["recon", "coverage", "capacity"], default="coverage")
    ap.add_argument(
        "--grid",
        default="128,8;256,8;512,8;512,16",
    )
    ap.add_argument(
        "--out",
        default=str(root / "public" / "data" / "experiment_phase2_text.json"),
    )
    args = ap.parse_args()

    glove_path = Path(args.glove)
    wt_dir = Path(args.wikitext_dir)
    if not glove_path.exists():
        raise SystemExit(f"Missing {glove_path}. Run: python3 phase1_download_glove.py")
    train_path = wt_dir / "wiki.train.raw"
    valid_path = wt_dir / "wiki.valid.raw"
    if not train_path.exists():
        raise SystemExit(f"Missing {train_path}. Run: python3 phase2_download_wikitext.py")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(
        f"PHASE2 device={device} max_vocab={args.max_vocab} arms={args.arms} fixed_cs={args.fixed_cs}",
        flush=True,
    )
    t_all = time.time()

    print("Loading GloVe…", flush=True)
    g_words, g_emb = load_glove(glove_path, args.glove_max)
    print(f"GloVe {len(g_words)}×{g_emb.shape[1]}", flush=True)

    print("Reading WikiText…", flush=True)
    train_toks = read_wikitext(train_path)
    valid_toks = read_wikitext(valid_path) if valid_path.exists() else []
    print(f"train tokens={len(train_toks)} valid={len(valid_toks)}", flush=True)

    words, emb, stoi = build_vocab_glove(
        train_toks, g_words, g_emb, args.max_vocab, args.min_freq
    )
    print(f"vocab={len(words)} (freq≥{args.min_freq} ∩ GloVe)", flush=True)

    fixed_cs = None
    if args.fixed_cs.strip():
        a, b = args.fixed_cs.split(",")
        fixed_cs = (int(a), int(b))
    grid = []
    for part in args.grid.split(";"):
        part = part.strip()
        if not part:
            continue
        c, s = part.split(",")
        grid.append((int(c), int(s)))

    cb0, meta0 = fit_codebook_grid(
        emb, seed=0, grid=grid or [(512, 8)], pick=args.codebook_pick, fixed_cs=fixed_cs
    )
    print(
        f"codebook C={meta0['chosen_C']} S={meta0['chosen_S']} "
        f"cov={meta0['coverage']:.3f} drawer≈{meta0.get('mean_drawer', float('nan')):.2f}",
        flush=True,
    )
    print(f"slot_diag: {diagnose_slot_encode(cb0, emb)}", flush=True)

    seeds = list(range(args.n_seeds))
    runs: list[dict[str, Any]] = []
    text_meta_last: dict[str, float] = {}
    codebooks_meta = []

    for seed in seeds:
        holdout = choose_type_holdout(len(words), args.holdout_frac, seed)
        # mix train+valid streams for more windows; holdout is type-level
        stream = train_toks + valid_toks
        seq, text_meta = tokens_to_windows(
            stream, stoi, args.seq_len, args.stride, args.max_windows, seed=seed + 17
        )
        text_meta_last = text_meta
        cb, meta = fit_codebook_grid(
            emb, seed=seed, grid=grid or [(512, 8)], pick=args.codebook_pick, fixed_cs=fixed_cs
        )
        codebooks_meta.append({"seed": seed, **meta})
        print(
            f"seed {seed}: holdout={len(holdout)} windows={int(text_meta['n_windows'])} "
            f"bigram={text_meta['bigram_acc']:.3f} chance={text_meta['chance']:.4f} "
            f"C,S=({meta['chosen_C']},{meta['chosen_S']}) cov={meta['coverage']:.3f}",
            flush=True,
        )
        for arm in args.arms:
            r = run_one(
                emb,
                seq,
                holdout,
                arm,
                seed,
                device,
                args.max_epochs,
                args.temp,
                args.ce_weight,
                cb if arm == "lattice_A" else None,
            )
            r.update(
                {
                    "n_vocab": len(words),
                    "catalog_coverage": meta["coverage"],
                    "codebook_C": meta["chosen_C"],
                    "codebook_S": meta["chosen_S"],
                    "bigram_acc": text_meta["bigram_acc"],
                    "unigram_acc": text_meta["unigram_acc"],
                }
            )
            extra = ""
            if r["addr_holdout_acc"] == r["addr_holdout_acc"]:
                extra = f" addr_s={r['addr_seen_acc']:.3f} addr_h={r['addr_holdout_acc']:.3f}"
            peak = r["peak_alloc_mb"]
            peak_s = f"{peak:.1f}MB" if peak == peak else f"rss={r['rss_peak_mb']:.0f}"
            print(
                f"→ s{seed}/{arm:14s} seen={r['seen_acc']:.3f} hold={r['holdout_acc']:.3f} "
                f"sPPL={r['seen_ppl']:.1f} hPPL={r['holdout_ppl']:.1f} "
                f"t={r['wall_seconds']:.1f}s peak={peak_s}{extra}",
                flush=True,
            )
            runs.append(r)

    by: dict[str, list] = {}
    for r in runs:
        by.setdefault(r["arm"], []).append(r)
    keys = [
        "holdout_acc",
        "seen_acc",
        "seen_mrr",
        "holdout_mrr",
        "seen_ppl",
        "holdout_ppl",
        "addr_seen_acc",
        "addr_holdout_acc",
        "wall_seconds",
        "peak_alloc_mb",
        "n_params",
    ]
    summary = {
        a: {
            m: mean_ci_95([float(x[m]) for x in rs if x[m] == x[m]])
            for m in keys
            if any(x[m] == x[m] for x in rs)
        }
        for a, rs in sorted(by.items())
    }

    def mean_of(arm: str, key: str) -> float:
        if arm not in summary or key not in summary[arm]:
            return float("nan")
        return summary[arm][key]["mean"]

    best_seen = max((summary[a]["seen_acc"]["mean"] for a in summary), default=0.0)
    chance = float(text_meta_last.get("chance", 1.0 / max(len(words), 1)))
    t1 = best_seen >= max(0.08, 5 * chance)
    flat_h = mean_of("flat_untied", "holdout_acc")
    tied_h = mean_of("tied_ce", "holdout_acc")
    raw_h = mean_of("raw_dist", "holdout_acc")
    lat_h = mean_of("lattice_A", "holdout_acc")
    lat_addr = mean_of("lattice_A", "addr_holdout_acc")
    t2 = ("flat_untied" not in summary) or (flat_h == flat_h and flat_h <= 0.02)
    t3 = any(
        mean_of(a, "holdout_acc") >= 0.05
        for a in ("tied_ce", "raw_dist")
        if a in summary
    )
    t4 = (
        "lattice_A" in summary
        and lat_h == lat_h
        and lat_h >= 0.05
        and (lat_addr != lat_addr or lat_addr >= 0.20)
    )
    t5 = (
        "lattice_A" in summary
        and "flat_untied" in summary
        and lat_h == lat_h
        and flat_h == flat_h
        and lat_h >= flat_h + 0.05
    )
    ref_seen = max(
        (
            mean_of(a, "seen_acc")
            for a in ("flat_untied", "tied_ce", "raw_dist")
            if a in summary and mean_of(a, "seen_acc") == mean_of(a, "seen_acc")
        ),
        default=float("nan"),
    )
    t6 = bool(
        "lattice_A" in summary
        and ref_seen == ref_seen
        and mean_of("lattice_A", "seen_acc") >= 0.7 * ref_seen
    )
    t7 = (
        "lattice_A" in summary
        and "raw_dist" in summary
        and lat_h == lat_h
        and raw_h == raw_h
        and lat_h >= raw_h + 0.02
    )
    if not t1:
        overall = "P21_TASK_WEAK"
    elif not t4:
        overall = "P21_NO_IDEA_INVENT"
    elif t1 and t2 and t4 and t5 and t6:
        overall = "P21_PASS_BEAT_RAW" if t7 else "P21_PASS"
    else:
        overall = "P21_MIXED"

    claims = [
        {"claim": "T1 task learnable (seen≫chance)", "supported": bool(t1), "best_seen": best_seen, "chance": chance},
        {"claim": "T2 flat_untied hold≤0.02", "supported": bool(t2)},
        {"claim": "T3 tied/raw invent hold≥0.05", "supported": bool(t3)},
        {"claim": "T4 lattice invent", "supported": bool(t4)},
        {"claim": "T5 lattice beat flat hold", "supported": bool(t5)},
        {"claim": "T6 lattice seen competitive", "supported": bool(t6)},
        {"claim": "T7 lattice beat raw_dist hold", "supported": bool(t7)},
    ]
    verd = {
        "overall": overall,
        "claims": claims,
        "text_meta": text_meta_last,
        "codebook_seed0": {k: meta0[k] for k in meta0 if k != "trials"},
    }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(
            {
                "title": "Phase 2.1 WikiText-2 + frozen GloVe",
                "config": vars(args) | {"device": str(device), "n_vocab": len(words)},
                "verdict": verd,
                "summary": summary,
                "runs": runs,
                "codebooks_per_seed": codebooks_meta,
                "elapsed_seconds": time.time() - t_all,
            },
            indent=2,
            default=str,
        )
    )
    print("\n=== VERDICT ===")
    print(json.dumps(verd, indent=2))
    print("=== means ===")
    for a, e in summary.items():
        line = (
            f"{a:14s} seen={e['seen_acc']['mean']:.3f} hold={e['holdout_acc']['mean']:.3f} "
            f"sPPL={e.get('seen_ppl', {}).get('mean', float('nan')):.1f} "
            f"hPPL={e.get('holdout_ppl', {}).get('mean', float('nan')):.1f}"
        )
        if "addr_holdout_acc" in e:
            line += f" addr_h={e['addr_holdout_acc']['mean']:.3f}"
        if "wall_seconds" in e:
            line += f" | t={e['wall_seconds']['mean']:.1f}s"
        print(line)
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
