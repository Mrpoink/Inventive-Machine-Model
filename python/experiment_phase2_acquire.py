#!/usr/bin/env python3
"""
Phase 2.2 — lexical acquisition: novel word in support → produce on query.
See PHASE2_ACQUIRE.md.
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
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from experiment_phase1_real_emb import (
    DistHead,
    FlatUntied,
    TiedCE,
    _peak_mem_mb,
    _reset_peak_mem,
    _train_lattice_A,
    addr_logits_to_token_logits,
    choose_type_holdout,
    dist_logits,
    fit_codebook_grid,
    load_glove,
    logits_ce,
    logits_dist,
    train_ce_model,
    train_dist_model,
)
from experiment_phase2_text import (
    build_vocab_glove,
    read_wikitext,
    tokens_to_windows,
)
from ideas.codebook import IdeaPositionCodebook
from statsutil import mean_ci_95


def windows_containing(
    seq: np.ndarray, word: int, as_target: bool, limit: int, rng: np.random.Generator
) -> np.ndarray:
    """as_target=True → next token is word; else word appears anywhere in window."""
    if as_target:
        mask = (seq[:, 1:] == word).any(axis=1)
    else:
        mask = (seq == word).any(axis=1)
    idx = np.where(mask)[0]
    if len(idx) == 0:
        return np.zeros((0, seq.shape[1]), dtype=np.int64)
    if len(idx) > limit:
        idx = rng.choice(idx, size=limit, replace=False)
    return seq[idx]


def blind_holdout_rows(
    emb: np.ndarray, holdout: set[int], seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """Return (working emb with random rows for holdout, oracle emb copy)."""
    oracle = emb.copy()
    work = emb.copy()
    rng = np.random.default_rng(seed)
    for h in holdout:
        v = rng.normal(size=emb.shape[1]).astype(np.float32)
        v /= np.linalg.norm(v) + 1e-8
        work[h] = v
    return work, oracle


def filter_windows_without(seq: np.ndarray, ban: set[int]) -> np.ndarray:
    if not ban:
        return seq
    ban_l = list(ban)
    mask = ~np.isin(seq, ban_l).any(axis=1)
    return seq[mask]


@torch.no_grad()
def predict_acc(
    logits: np.ndarray, gold: np.ndarray, word: int
) -> dict[str, float]:
    """Accuracy / MRR on positions where gold == word."""
    mask = gold == word
    if int(mask.sum()) == 0:
        return {"acc": float("nan"), "mrr": float("nan"), "n": 0.0}
    lg = logits[mask]
    g = gold[mask]
    pred = lg.argmax(-1)
    acc = float((pred == g).mean())
    order = np.argsort(-lg, axis=1)
    ranks = (order == g[:, None]).argmax(axis=1) + 1
    return {"acc": acc, "mrr": float((1.0 / ranks).mean()), "n": float(len(g))}


def build_inputs(
    arm: str,
    seq: np.ndarray,
    emb: np.ndarray,
    codebook: IdeaPositionCodebook | None,
) -> np.ndarray:
    if arm == "lattice_A":
        assert codebook is not None
        flat = emb[seq.reshape(-1)]
        enc = codebook.encode(flat)
        return enc.embedding.reshape(*seq.shape, -1)
    return emb[seq]


def _expand_addr(addr_lg: torch.Tensor, token_addr: np.ndarray) -> torch.Tensor:
    ta = torch.tensor(token_addr, device=addr_lg.device, dtype=torch.long)
    return addr_lg[:, :, ta]


def adapt_word(
    arm: str,
    model: nn.Module,
    emb_work: np.ndarray,
    word: int,
    support: np.ndarray,
    device: torch.device,
    temp: float,
    adapt_steps: int,
    lr: float,
    codebook: IdeaPositionCodebook | None,
) -> np.ndarray:
    """Adapt only emb row (and flat out row). Returns updated emb_work."""
    if len(support) == 0:
        return emb_work
    emb_t = torch.tensor(emb_work, dtype=torch.float32, device=device)
    row = nn.Parameter(emb_t[word].clone())
    params: list[nn.Parameter] = [row]
    out_row = None
    if arm == "flat_untied":
        assert isinstance(model, FlatUntied)
        out_row = nn.Parameter(model.out.weight[word].detach().clone())
        params.append(out_row)
    opt = torch.optim.Adam(params, lr=lr)
    model.eval()  # trunk frozen
    for _ in range(adapt_steps):
        # sample a mini-batch of support windows
        idx = np.random.randint(0, len(support), size=min(16, len(support)))
        sb = support[idx]
        yb = torch.tensor(sb, dtype=torch.long, device=device)
        E = emb_t.detach().clone()
        E[word] = F.normalize(row, dim=0)
        # Differentiable lookup so the acquire row gets input-/output-side grads.
        xb = E[yb[:, :-1]]
        if arm == "flat_untied":
            assert isinstance(model, FlatUntied) and out_row is not None
            h = model.trunk(xb)
            W = model.out.weight.detach().clone()
            W[word] = out_row
            b = model.out.bias.detach()
            logits = F.linear(h, W, b)
        elif arm == "tied_ce":
            assert isinstance(model, TiedCE)
            h = F.normalize(model.to_e(model.trunk(xb)), dim=-1)
            logits = h @ E.T
        elif arm in ("raw_dist", "lattice_A"):
            # Acquire the emb row via distance CE (encode→L is not differentiable).
            # lattice_A still *evaluates* with lattice decode after adapt.
            assert isinstance(model, DistHead)
            e_hat = model.to_e(model.trunk(xb))
            logits = dist_logits(e_hat, E, temp)
        else:
            raise ValueError(arm)
        tgt = yb[:, 1:]
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), tgt.reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    out = emb_work.copy()
    with torch.no_grad():
        out[word] = F.normalize(row, dim=0).cpu().numpy()
        if arm == "flat_untied" and out_row is not None:
            assert isinstance(model, FlatUntied)
            model.out.weight.data[word] = out_row.detach()
    return out


@torch.no_grad()
def eval_word_query(
    arm: str,
    model: nn.Module,
    emb: np.ndarray,
    query: np.ndarray,
    word: int,
    device: torch.device,
    temp: float,
    codebook: IdeaPositionCodebook | None,
) -> dict[str, float]:
    if len(query) == 0:
        return {"acc": float("nan"), "mrr": float("nan"), "n": 0.0}
    x_np = build_inputs(arm, query, emb, codebook)
    xb = torch.tensor(x_np, dtype=torch.float32, device=device)
    emb_t = torch.tensor(emb, dtype=torch.float32, device=device)
    if arm == "flat_untied":
        lg = model(xb[:, :-1]).cpu().numpy()
    elif arm == "tied_ce":
        assert isinstance(model, TiedCE)
        model.E.copy_(emb_t)
        lg = model(xb[:, :-1]).cpu().numpy()
    elif arm == "raw_dist":
        assert isinstance(model, DistHead)
        model.E.copy_(emb_t)
        lg = model(xb[:, :-1], temp).cpu().numpy()
    else:
        # After acquire, spell with distance over E (same objective used in adapt).
        # Pretrain was lattice (model.E is L); do not overwrite L — score vs emb_t.
        assert isinstance(model, DistHead)
        xb_raw = emb_t[torch.tensor(query[:, :-1], device=device)]
        e_hat = model.forward_e(xb_raw)
        lg = dist_logits(e_hat, emb_t, temp).cpu().numpy()
    gold = query[:, 1:]
    return predict_acc(lg, gold, word)


def pretrain_arm(
    arm: str,
    emb: np.ndarray,
    seq: np.ndarray,
    device: torch.device,
    epochs: int,
    seed: int,
    temp: float,
    ce_weight: float,
    codebook: IdeaPositionCodebook | None,
) -> nn.Module:
    empty_hold: set[int] = set()
    dim = emb.shape[1]
    v = emb.shape[0]
    if arm == "flat_untied":
        model: nn.Module = FlatUntied(dim, v)
        return train_ce_model(model, emb[seq], seq, empty_hold, epochs, seed, device)
    if arm == "tied_ce":
        model = TiedCE(dim, emb)
        return train_ce_model(model, emb[seq], seq, empty_hold, epochs, seed, device)
    if arm == "raw_dist":
        model = DistHead(dim, dim, emb)
        return train_dist_model(
            model, emb[seq], seq, empty_hold, epochs, seed, device, temp, ce_weight, False
        )
    assert codebook is not None
    flat = emb[seq.reshape(-1)]
    enc = codebook.encode(flat)
    x = enc.embedding.reshape(*seq.shape, -1)
    addr_y = (enc.cluster * codebook.n_slots + enc.slot).reshape(seq.shape)
    L = codebook.composed_catalog()
    model = DistHead(dim, dim, L)
    return _train_lattice_A(
        model, x, addr_y, seq, empty_hold, epochs, seed, device, temp, ce_weight
    )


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

    results = []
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

        acc_no, mrr_no = [], []
        acc_ad, mrr_ad = [], []
        acc_or, mrr_or = [], []
        n_ok = 0
        for w in acquire_words:
            support = windows_containing(stream_ids_full, w, as_target=False, limit=support_k, rng=rng)
            query = windows_containing(stream_ids_full, w, as_target=True, limit=query_q, rng=rng)
            if len(support) == 0 or len(query) == 0:
                continue
            n_ok += 1
            # no adapt (blind)
            r0 = eval_word_query(
                arm, model, emb_blind, query, w, device, temp, codebook if arm == "lattice_A" else None
            )
            # adapt
            model_ad = copy.deepcopy(model)
            emb_ad = adapt_word(
                arm,
                model_ad,
                emb_blind.copy(),
                w,
                support,
                device,
                temp,
                adapt_steps,
                adapt_lr,
                codebook if arm == "lattice_A" else None,
            )
            r1 = eval_word_query(
                arm, model_ad, emb_ad, query, w, device, temp, codebook if arm == "lattice_A" else None
            )
            # oracle emb, no adapt
            r2 = eval_word_query(
                arm, model, emb_oracle, query, w, device, temp, codebook if arm == "lattice_A" else None
            )
            if r0["acc"] == r0["acc"]:
                acc_no.append(r0["acc"])
                mrr_no.append(r0["mrr"])
            if r1["acc"] == r1["acc"]:
                acc_ad.append(r1["acc"])
                mrr_ad.append(r1["mrr"])
            if r2["acc"] == r2["acc"]:
                acc_or.append(r2["acc"])
                mrr_or.append(r2["mrr"])

        def avg(xs: list[float]) -> float:
            return float(np.mean(xs)) if xs else float("nan")

        row = {
            "arm": arm,
            "seed": seed,
            "n_words_eval": float(n_ok),
            "no_adapt_acc": avg(acc_no),
            "no_adapt_mrr": avg(mrr_no),
            "adapt_acc": avg(acc_ad),
            "adapt_mrr": avg(mrr_ad),
            "oracle_acc": avg(acc_or),
            "oracle_mrr": avg(mrr_or),
            "adapt_minus_no": avg(acc_ad) - avg(acc_no) if acc_ad and acc_no else float("nan"),
            "pretrain_seconds": pretrain_s,
            "peak_alloc_mb": mem["peak_alloc_mb"],
            "n_params": float(sum(p.numel() for p in model.parameters())),
            "chance": 1.0 / emb_oracle.shape[0],
        }
        print(
            f"→ s{seed}/{arm:12s} no_adapt={row['no_adapt_acc']:.3f} "
            f"adapt={row['adapt_acc']:.3f} oracle={row['oracle_acc']:.3f} "
            f"Δ={row['adapt_minus_no']:+.3f} words={n_ok}",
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
    ap.add_argument("--n-acquire", type=int, default=30, help="words to evaluate acquisition on")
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
        default=str(root / "public" / "data" / "experiment_phase2_acquire.json"),
    )
    args = ap.parse_args()

    glove_path = Path(args.glove)
    wt = Path(args.wikitext_dir)
    if not glove_path.exists():
        raise SystemExit("Run phase1_download_glove.py")
    if not (wt / "wiki.train.raw").exists():
        raise SystemExit("Run phase2_download_wikitext.py")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"PHASE2 ACQUIRE device={device} arms={args.arms}", flush=True)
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
    # codebook on full oracle emb (structure); acquire rows blinded only in working table
    cb, meta = fit_codebook_grid(emb, seed=0, grid=[fixed_cs], pick="coverage", fixed_cs=fixed_cs)
    print(
        f"codebook C={meta['chosen_C']} S={meta['chosen_S']} cov={meta['coverage']:.3f}",
        flush=True,
    )

    all_runs: list[dict[str, Any]] = []
    for seed in range(args.n_seeds):
        holdout = choose_type_holdout(len(words), args.holdout_frac, seed)
        rng = np.random.default_rng(seed + 3)
        acquire_words = list(rng.choice(sorted(holdout), size=min(args.n_acquire, len(holdout)), replace=False))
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
        "no_adapt_acc",
        "adapt_acc",
        "oracle_acc",
        "adapt_minus_no",
        "no_adapt_mrr",
        "adapt_mrr",
        "oracle_mrr",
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
    best_no = max((m(a, "no_adapt_acc") for a in summary), default=0.0)
    best_ad = max((m(a, "adapt_acc") for a in summary), default=0.0)
    a1 = best_no <= 2 * chance + 0.02
    a2 = best_ad >= best_no + 0.05 if best_no == best_no else False
    a3 = (
        "lattice_A" in summary
        and m("lattice_A", "adapt_acc") >= m("lattice_A", "no_adapt_acc") + 0.05
    )
    a4 = (
        "lattice_A" in summary
        and "tied_ce" in summary
        and m("lattice_A", "adapt_acc") >= m("tied_ce", "adapt_acc") - 0.02
    )
    if not a2:
        overall = "P22_NO_ACQUIRE"
    elif a1 and a2 and a3 and a4:
        overall = "P22_IDEAS_COMPETE"
    elif a1 and a2 and a3:
        overall = "P22_ACQUIRE_OK"
    elif a1 and a2:
        overall = "P22_ACQUIRE_OK_NO_IDEA"
    else:
        overall = "P22_MIXED"

    verd = {
        "overall": overall,
        "claims": [
            {"claim": "A1 no_adapt weak", "supported": bool(a1), "best_no_adapt": best_no, "chance": chance},
            {"claim": "A2 adapt helps", "supported": bool(a2), "best_adapt": best_ad},
            {"claim": "A3 lattice adapt helps", "supported": bool(a3)},
            {"claim": "A4 lattice ≥ tied adapt", "supported": bool(a4)},
        ],
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(
            {
                "title": "Phase 2.2 lexical acquisition",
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
            f"{a:12s} no_adapt={e['no_adapt_acc']['mean']:.3f} "
            f"adapt={e['adapt_acc']['mean']:.3f} oracle={e['oracle_acc']['mean']:.3f} "
            f"Δ={e['adapt_minus_no']['mean']:+.3f}"
        )
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
