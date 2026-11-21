#!/usr/bin/env python3
"""
Phase 0→1 ablation on real GloVe + WikiText.
See PHASE0_REAL_ABLATION.md — find where the approved ladder breaks.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from experiment_phase1_real_emb import (
    DistHead,
    FlatUntied,
    TiedCE,
    _train_lattice_A,
    build_sequences,
    choose_type_holdout,
    diagnose_slot_encode,
    dist_logits,
    fit_codebook_grid,
    load_glove,
    train_ce_model,
    train_dist_model,
)
from experiment_phase2_text import build_vocab_glove, read_wikitext, tokens_to_windows
from ideas.codebook import IdeaPositionCodebook
from statsutil import mean_ci_95


def stage0_transition_geometry(emb: np.ndarray, seq: np.ndarray) -> dict[str, float]:
    """Is gold next the embedding nearest neighbor of prev? (core Phase-1 assumption)."""
    prev = seq[:, :-1].reshape(-1)
    nxt = seq[:, 1:].reshape(-1)
    # 1-NN graph
    sim = emb @ emb.T
    np.fill_diagonal(sim, -np.inf)
    nn1 = sim.argmax(axis=1)
    # top-5
    k = min(5, emb.shape[0] - 1)
    topk = np.argpartition(-sim, kth=k, axis=1)[:, :k]

    nn1_hit = float((nn1[prev] == nxt).mean())
    topk_hit = float(np.array([nxt[i] in topk[prev[i]] for i in range(len(prev))]).mean())
    # rank of gold under cosine to prev (1 = nearest)
    # sample for speed if huge
    n = len(prev)
    idx = np.arange(n)
    if n > 20000:
        idx = np.random.default_rng(0).choice(n, size=20000, replace=False)
    ranks = []
    for i in idx:
        p, g = int(prev[i]), int(nxt[i])
        order = np.argsort(-sim[p])
        ranks.append(int(np.where(order == g)[0][0]) + 1)
    ranks_a = np.asarray(ranks, dtype=np.float64)
    return {
        "nn1_hit": nn1_hit,
        "topk5_hit": topk_hit,
        "mean_rank_gold": float(ranks_a.mean()),
        "median_rank_gold": float(np.median(ranks_a)),
        "mrr_gold": float((1.0 / ranks_a).mean()),
        "chance": 1.0 / emb.shape[0],
        "n_pairs": float(n),
    }


def stage1_codebook(emb: np.ndarray, seed: int, fixed_cs: tuple[int, int]) -> dict[str, Any]:
    cb, meta = fit_codebook_grid(emb, seed=seed, grid=[fixed_cs], pick="coverage", fixed_cs=fixed_cs)
    diag = diagnose_slot_encode(cb, emb)
    # random baseline recon: random assignment to C×S composed rows
    rng = np.random.default_rng(seed + 11)
    L = cb.composed_catalog()
    rand_idx = rng.integers(0, len(L), size=len(emb))
    rand_recon = float(((emb - L[rand_idx]) ** 2).mean())
    enc = cb.encode(emb)
    recon = float(((emb - enc.embedding) ** 2).mean())
    return {
        "codebook": {k: meta[k] for k in meta if k != "trials"},
        "diag": diag,
        "recon": recon,
        "random_addr_recon": rand_recon,
        "recon_vs_random": recon / (rand_recon + 1e-12),
        "cb": cb,
    }


def stage2_roundtrip(cb: IdeaPositionCodebook, emb: np.ndarray) -> dict[str, float]:
    enc = cb.encode(emb)
    composed = enc.embedding
    # nearest token in emb to composed vector
    # for each i, is argmin_j ||composed_i - emb_j|| == i?
    # use sim on normalized
    c = composed / (np.linalg.norm(composed, axis=1, keepdims=True) + 1e-8)
    e = emb / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-8)
    nn = (c @ e.T).argmax(axis=1)
    recover = float((nn == np.arange(len(emb))).mean())
    addr = enc.cluster * cb.n_slots + enc.slot
    n_unique = len(np.unique(addr))
    # collision: fraction of tokens that share address with another
    _, counts = np.unique(addr, return_counts=True)
    collide_frac = float((counts > 1).sum() / max(len(counts), 1))
    mean_drawer = float(counts.mean())
    return {
        "self_recover": recover,
        "n_unique_addr": float(n_unique),
        "coverage": n_unique / len(emb),
        "frac_addrs_colliding": collide_frac,
        "mean_drawer": mean_drawer,
        "chance": 1.0 / len(emb),
    }


def stage3_idea_lm_signal(cb: IdeaPositionCodebook, emb: np.ndarray, seq: np.ndarray) -> dict[str, float]:
    flat = emb[seq.reshape(-1)]
    enc = cb.encode(flat)
    addr = (enc.cluster * cb.n_slots + enc.slot).reshape(seq.shape)
    # empirical bigram acc for tokens and addresses
    def bigram_acc(ids: np.ndarray) -> float:
        prev, nxt = ids[:, :-1], ids[:, 1:]
        from collections import Counter

        table: dict[int, Counter] = {}
        for p, n in zip(prev.reshape(-1).tolist(), nxt.reshape(-1).tolist()):
            table.setdefault(p, Counter())[n] += 1
        pred = np.array(
            [table[int(p)].most_common(1)[0][0] if int(p) in table else -1 for p in prev.reshape(-1)],
            dtype=np.int64,
        )
        return float((pred == nxt.reshape(-1)).mean())

    tok_bi = bigram_acc(seq)
    addr_bi = bigram_acc(addr)
    # same-cabinet transitions
    cab = enc.cluster.reshape(seq.shape)
    same_cab = float((cab[:, :-1] == cab[:, 1:]).mean())
    return {
        "token_bigram_acc": tok_bi,
        "addr_bigram_acc": addr_bi,
        "addr_minus_token_bigram": addr_bi - tok_bi,
        "same_cabinet_transition": same_cab,
    }


def stage4_holdout_placement(
    cb: IdeaPositionCodebook, emb: np.ndarray, holdout: set[int]
) -> dict[str, float]:
    enc = cb.encode(emb)
    addr = enc.cluster * cb.n_slots + enc.slot
    hold = np.array(sorted(holdout), dtype=np.int64)
    seen = np.array([i for i in range(len(emb)) if i not in holdout], dtype=np.int64)
    hold_addr = addr[hold]
    seen_addr = set(addr[seen].tolist())
    # fraction of holdout addresses also used by a seen token
    overlap = float(np.mean([int(a in seen_addr) for a in hold_addr]))
    return {
        "n_holdout": float(len(hold)),
        "hold_unique_addr": float(len(np.unique(hold_addr))),
        "hold_addr_overlaps_seen": overlap,
        "mean_hold_drawer_global": float(len(emb) / max(len(np.unique(addr)), 1)),
    }


def _acc_seen_hold(logits: np.ndarray, gold: np.ndarray, holdout: set[int]) -> dict[str, float]:
    hold_m = np.isin(gold, list(holdout))
    seen_m = ~hold_m
    pred = logits.argmax(-1)

    def acc(mask: np.ndarray) -> float:
        if int(mask.sum()) == 0:
            return float("nan")
        return float((pred[mask] == gold[mask]).mean())

    return {"seen_acc": acc(seen_m), "holdout_acc": acc(hold_m)}


def _eval_heads(
    emb: np.ndarray,
    seq: np.ndarray,
    holdout: set[int],
    cb: IdeaPositionCodebook,
    device: torch.device,
    epochs: int,
    seed: int,
    temp: float,
    ce_weight: float,
    arms: list[str],
) -> list[dict[str, float]]:
    """Short train + seen/hold (+ addr for lattice). Approved Phase-1/2.1 style metrics only."""
    from experiment_phase1_real_emb import addr_logits_to_token_logits

    results = []
    v, dim = emb.shape
    gold = seq[:, 1:]
    for arm in arms:
        if arm == "flat_untied":
            model: torch.nn.Module = FlatUntied(dim, v)
            model = train_ce_model(model, emb[seq], seq, holdout, epochs, seed, device)
            with torch.no_grad():
                xb = torch.tensor(emb[seq[:, :-1]], dtype=torch.float32, device=device)
                lg = model(xb).cpu().numpy()
            row = {"arm": arm, **_acc_seen_hold(lg, gold, holdout)}
        elif arm == "tied_ce":
            model = TiedCE(dim, emb)
            model = train_ce_model(model, emb[seq], seq, holdout, epochs, seed, device)
            with torch.no_grad():
                xb = torch.tensor(emb[seq[:, :-1]], dtype=torch.float32, device=device)
                lg = model(xb).cpu().numpy()
            row = {"arm": arm, **_acc_seen_hold(lg, gold, holdout)}
        elif arm == "raw_dist":
            model = DistHead(dim, dim, emb)
            model = train_dist_model(
                model, emb[seq], seq, holdout, epochs, seed, device, temp, ce_weight, False
            )
            with torch.no_grad():
                xb = torch.tensor(emb[seq[:, :-1]], dtype=torch.float32, device=device)
                lg = model(xb, temp).cpu().numpy()
            row = {"arm": arm, **_acc_seen_hold(lg, gold, holdout)}
        else:
            flat = emb[seq.reshape(-1)]
            enc = cb.encode(flat)
            x = enc.embedding.reshape(*seq.shape, -1)
            addr_y = (enc.cluster * cb.n_slots + enc.slot).reshape(seq.shape)
            L = cb.composed_catalog()
            model = DistHead(dim, dim, L)
            model = _train_lattice_A(
                model, x, addr_y, seq, holdout, epochs, seed, device, temp, ce_weight
            )
            enc_all = cb.encode(emb)
            token_addr = enc_all.cluster * cb.n_slots + enc_all.slot
            with torch.no_grad():
                xb = torch.tensor(x[:, :-1], dtype=torch.float32, device=device)
                addr_lg = model(xb, temp).cpu().numpy()
            tok_lg = addr_logits_to_token_logits(addr_lg, token_addr)
            row = {"arm": arm, **_acc_seen_hold(tok_lg, gold, holdout)}
            gold_addr = addr_y[:, 1:]
            pred_addr = addr_lg.argmax(-1)
            hold_m = np.isin(gold, list(holdout))
            seen_m = ~hold_m
            row["addr_seen_acc"] = (
                float((pred_addr[seen_m] == gold_addr[seen_m]).mean()) if seen_m.any() else float("nan")
            )
            row["addr_hold_acc"] = (
                float((pred_addr[hold_m] == gold_addr[hold_m]).mean()) if hold_m.any() else float("nan")
            )
        results.append(row)
        print(
            f"    {arm:12s} seen={row.get('seen_acc', float('nan')):.3f} "
            f"hold={row.get('holdout_acc', float('nan')):.3f}"
            + (
                f" addr_h={row.get('addr_hold_acc', float('nan')):.3f}"
                if "addr_hold_acc" in row
                else ""
            ),
            flush=True,
        )
    return results


def judge_stages(s0: dict, s1: dict, s2: dict, s3: dict, s5: list, s6: list) -> dict[str, Any]:
    chance = s0["chance"]
    # Phase-1 fuel: next≈emb-NN. On det_nn this is ~1.0; on WikiText it should fail hard.
    s0_pass = s0["nn1_hit"] >= 0.25
    s0_strong = s0["nn1_hit"] >= 0.5
    s1_pass = s1["recon_vs_random"] <= 0.5 and s1["codebook"]["coverage"] >= 0.4
    s2_pass = s2["self_recover"] >= max(0.1, 20 * chance)
    s3_pass = s3["addr_bigram_acc"] >= 0.05  # some next-address predictability
    # invent on wiki
    def best_hold(runs: list[dict]) -> float:
        if not runs:
            return float("nan")
        return max((r.get("holdout_acc", 0.0) for r in runs), default=0.0)

    s5_invent = best_hold(s5) >= 0.05 if s5 else False
    s6_invent = best_hold(s6) >= 0.40 if s6 else False

    first_fail = None
    order = [
        ("S0_transition_geometry", s0_pass),
        ("S1_codebook", s1_pass),
        ("S2_roundtrip", s2_pass),
        ("S3_idea_signal", s3_pass),
        ("S5_wiki_invent", s5_invent),
        ("S6_det_nn_invent", s6_invent),
    ]
    for name, ok in order:
        if not ok:
            first_fail = name
            break

    return {
        "first_fail": first_fail or "NONE",
        "checks": {
            "S0_pass_weak": s0_pass,
            "S0_strong_nn_half": s0_strong,
            "S1_codebook": s1_pass,
            "S2_roundtrip": s2_pass,
            "S3_idea_signal": s3_pass,
            "S5_wiki_invent": s5_invent,
            "S6_det_nn_invent": s6_invent,
        },
        "narrative": (
            "WikiText next-token is not emb 1-NN; geometric invent heads lose their Phase-1 fuel."
            if not s0_strong and s6_invent
            else "See checks."
        ),
    }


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
    ap.add_argument("--max-windows", type=int, default=4000)
    ap.add_argument("--n-det-seq", type=int, default=2000)
    ap.add_argument("--holdout-frac", type=float, default=0.05)
    ap.add_argument("--n-seeds", type=int, default=2)
    ap.add_argument("--max-epochs", type=int, default=25)
    ap.add_argument("--temp", type=float, default=0.3)
    ap.add_argument("--ce-weight", type=float, default=0.25)
    ap.add_argument("--fixed-cs", default="512,8")
    ap.add_argument(
        "--arms",
        nargs="+",
        default=["flat_untied", "tied_ce", "raw_dist", "lattice_A"],
    )
    ap.add_argument(
        "--out",
        default=str(root / "public" / "data" / "experiment_phase0_real_ablation.json"),
    )
    ap.add_argument("--skip-heads", action="store_true", help="S0–S4 only (fast)")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"PHASE0 REAL ABLATION device={device}", flush=True)
    t0 = time.time()

    g_words, g_emb = load_glove(Path(args.glove), args.glove_max)
    wt = Path(args.wikitext_dir)
    train_toks = read_wikitext(wt / "wiki.train.raw")
    valid_toks = read_wikitext(wt / "wiki.valid.raw") if (wt / "wiki.valid.raw").exists() else []
    words, emb, stoi = build_vocab_glove(
        train_toks, g_words, g_emb, args.max_vocab, args.min_freq
    )
    print(f"vocab={len(words)} dim={emb.shape[1]}", flush=True)

    a, b = args.fixed_cs.split(",")
    fixed_cs = (int(a), int(b))

    seed_payloads = []
    for seed in range(args.n_seeds):
        print(f"\n=== seed {seed} ===", flush=True)
        holdout = choose_type_holdout(len(words), args.holdout_frac, seed)
        seq, text_meta = tokens_to_windows(
            train_toks + valid_toks,
            stoi,
            args.seq_len,
            args.stride,
            args.max_windows,
            seed=seed + 21,
        )
        print(
            f"wiki windows={len(seq)} bigram={text_meta['bigram_acc']:.3f} "
            f"holdout={len(holdout)}",
            flush=True,
        )

        print("  S0 transition geometry…", flush=True)
        s0 = stage0_transition_geometry(emb, seq)
        print(
            f"    nn1={s0['nn1_hit']:.4f} top5={s0['topk5_hit']:.4f} "
            f"median_rank={s0['median_rank_gold']:.1f} mrr={s0['mrr_gold']:.4f}",
            flush=True,
        )

        print("  S1 codebook…", flush=True)
        s1 = stage1_codebook(emb, seed, fixed_cs)
        cb: IdeaPositionCodebook = s1.pop("cb")
        print(
            f"    cov={s1['codebook']['coverage']:.3f} recon={s1['recon']:.5f} "
            f"vs_rand={s1['recon_vs_random']:.3f}",
            flush=True,
        )

        print("  S2 round-trip…", flush=True)
        s2 = stage2_roundtrip(cb, emb)
        print(
            f"    recover={s2['self_recover']:.3f} cov={s2['coverage']:.3f} "
            f"mean_drawer={s2['mean_drawer']:.2f}",
            flush=True,
        )

        print("  S3 idea-language signal…", flush=True)
        s3 = stage3_idea_lm_signal(cb, emb, seq)
        print(
            f"    tok_bi={s3['token_bigram_acc']:.3f} addr_bi={s3['addr_bigram_acc']:.3f} "
            f"same_cab={s3['same_cabinet_transition']:.3f}",
            flush=True,
        )

        print("  S4 holdout placement…", flush=True)
        s4 = stage4_holdout_placement(cb, emb, holdout)
        print(
            f"    hold_addr_overlap_seen={s4['hold_addr_overlaps_seen']:.3f}",
            flush=True,
        )

        s5: list[dict[str, float]] = []
        s6: list[dict[str, float]] = []
        if not args.skip_heads:
            print("  S5 heads on WikiText…", flush=True)
            s5 = _eval_heads(
                emb,
                seq,
                holdout,
                cb,
                device,
                args.max_epochs,
                seed,
                args.temp,
                args.ce_weight,
                args.arms,
            )
            print("  S6 heads on det_nn (same E)…", flush=True)
            det_seq, det_meta = build_sequences(
                emb, args.n_det_seq, args.seq_len, seed + 7, "det_nn"
            )
            print(f"    det_nn baseline={det_meta['nn_baseline_acc']:.3f}", flush=True)
            s6 = _eval_heads(
                emb,
                det_seq,
                holdout,
                cb,
                device,
                args.max_epochs,
                seed,
                args.temp,
                args.ce_weight,
                args.arms,
            )
            for r in s6:
                r["nn_baseline"] = det_meta["nn_baseline_acc"]

        verdict = judge_stages(s0, s1, s2, s3, s5, s6)
        print(f"  first_fail={verdict['first_fail']}", flush=True)

        seed_payloads.append(
            {
                "seed": seed,
                "text_meta": text_meta,
                "n_holdout": len(holdout),
                "S0": s0,
                "S1": s1,
                "S2": s2,
                "S3": s3,
                "S4": s4,
                "S5_wiki_heads": s5,
                "S6_det_nn_heads": s6,
                "verdict": verdict,
            }
        )

    # aggregate S0 etc.
    def mean_s(key_path: list[str]) -> float:
        vals = []
        for sp in seed_payloads:
            cur: Any = sp
            for k in key_path:
                cur = cur[k]
            if cur == cur:
                vals.append(float(cur))
        return float(np.mean(vals)) if vals else float("nan")

    summary = {
        "S0_nn1_hit": mean_s(["S0", "nn1_hit"]),
        "S0_topk5_hit": mean_s(["S0", "topk5_hit"]),
        "S0_median_rank": mean_s(["S0", "median_rank_gold"]),
        "S1_coverage": mean_s(["S1", "codebook", "coverage"]),
        "S1_recon_vs_random": mean_s(["S1", "recon_vs_random"]),
        "S2_self_recover": mean_s(["S2", "self_recover"]),
        "S3_token_bigram": mean_s(["S3", "token_bigram_acc"]),
        "S3_addr_bigram": mean_s(["S3", "addr_bigram_acc"]),
        "first_fails": [sp["verdict"]["first_fail"] for sp in seed_payloads],
    }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "title": "Phase 0→1 real-data ablation",
        "config": vars(args) | {"device": str(device)},
        "summary": summary,
        "seeds": seed_payloads,
        "elapsed_seconds": time.time() - t0,
    }
    out.write_text(json.dumps(payload, indent=2, default=str))
    print("\n=== SUMMARY ===")
    print(json.dumps(summary, indent=2))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
