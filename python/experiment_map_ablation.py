#!/usr/bin/env python3
"""
Map ablation: peel_kmeans vs pca_grid vs pca_kmeans (+ time-augmented variants).
See PHASE_MAP_ABLATION.md.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from experiment_phase0_real_ablation import _acc_seen_hold, stage0_transition_geometry
from experiment_phase1_real_emb import (
    DistHead,
    FlatUntied,
    TiedCE,
    _train_lattice_A,
    addr_logits_to_token_logits,
    build_sequences,
    choose_type_holdout,
    load_glove,
    train_ce_model,
    train_dist_model,
)
from experiment_phase2_text import build_vocab_glove, read_wikitext, tokens_to_windows
from ideas.time_aug import TimeAugMapper, build_mapper_any
from statsutil import mean_ci_95


def map_quality(mapper: Any, emb: np.ndarray) -> dict[str, float]:
    # Time maps: canonical t=0.5; compare recover in emb dims only
    if isinstance(mapper, TimeAugMapper):
        enc = mapper.encode(emb, t_norm=0.5)
        composed = enc.embedding[:, : emb.shape[1]]
        cov = mapper.catalog_coverage(emb, t_norm=0.5)
        recon = float(((emb - composed) ** 2).mean())
    else:
        enc = mapper.encode(emb)
        composed = enc.embedding
        cov = mapper.catalog_coverage(emb)
        recon = float(((emb - composed) ** 2).mean())
    c = composed / (np.linalg.norm(composed, axis=1, keepdims=True) + 1e-8)
    e = emb / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-8)
    nn = (c @ e.T).argmax(axis=1)
    recover = float((nn == np.arange(len(emb))).mean())
    # time-stability: fraction of tokens whose address changes from t=0 to t=1
    addr_shift = float("nan")
    if isinstance(mapper, TimeAugMapper):
        a0 = mapper.encode(emb, t_norm=0.0)
        a1 = mapper.encode(emb, t_norm=1.0)
        id0 = a0.cluster * mapper.n_slots + a0.slot
        id1 = a1.cluster * mapper.n_slots + a1.slot
        addr_shift = float((id0 != id1).mean())
    return {
        "recon": recon,
        "coverage": float(cov["coverage"]),
        "self_recover": recover,
        "n_ideas": float(mapper.n_ideas),
        "n_slots": float(mapper.n_slots),
        "capacity": float(mapper.n_ideas * mapper.n_slots),
        "addr_shift_t0_t1": addr_shift,
    }


def _lattice_xy(
    mapper: Any, emb: np.ndarray, seq: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Return x (composed inputs), addr_y, token_addr expander, in_dim."""
    if isinstance(mapper, TimeAugMapper):
        enc = mapper.encode_seq(seq, emb)
        x = enc.embedding.reshape(*seq.shape, -1)
        addr_y = (enc.cluster * mapper.n_slots + enc.slot).reshape(seq.shape)
        # token addresses depend on absolute position index within window
        token_addr = mapper.token_addr_table(emb, seq.shape[1])  # (T, V)
        in_dim = x.shape[-1]
        return x, addr_y, token_addr, in_dim
    flat = emb[seq.reshape(-1)]
    enc = mapper.encode(flat)
    x = enc.embedding.reshape(*seq.shape, -1)
    addr_y = (enc.cluster * mapper.n_slots + enc.slot).reshape(seq.shape)
    enc_all = mapper.encode(emb)
    token_addr = enc_all.cluster * mapper.n_slots + enc_all.slot  # (V,)
    return x, addr_y, token_addr, x.shape[-1]


def _expand_addr_logits(addr_lg: np.ndarray, token_addr: np.ndarray) -> np.ndarray:
    """addr_lg (B, T, A); token_addr (V,) or (T, V) → (B, T, V)."""
    if token_addr.ndim == 1:
        return addr_logits_to_token_logits(addr_lg, token_addr)
    # position-dependent
    b, t, _a = addr_lg.shape
    v = token_addr.shape[1]
    out = np.empty((b, t, v), dtype=np.float32)
    for p in range(t):
        out[:, p, :] = addr_lg[:, p, token_addr[p]]
    return out


def eval_heads_on_seq(
    emb: np.ndarray,
    seq: np.ndarray,
    holdout: set[int],
    mapper: Any,
    device: torch.device,
    epochs: int,
    seed: int,
    temp: float,
    ce_weight: float,
    arms: list[str],
) -> list[dict[str, float]]:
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
            x, addr_y, token_addr, in_dim = _lattice_xy(mapper, emb, seq)
            L = mapper.composed_catalog()
            model = DistHead(in_dim, L.shape[1], L)
            model = _train_lattice_A(
                model, x, addr_y, seq, holdout, epochs, seed, device, temp, ce_weight
            )
            with torch.no_grad():
                xb = torch.tensor(x[:, :-1], dtype=torch.float32, device=device)
                addr_lg = model(xb, temp).cpu().numpy()
            # token_addr for left context positions 0..T-2
            if token_addr.ndim == 2:
                ta = token_addr[:-1]  # (T-1, V) aligned with logits time
            else:
                ta = token_addr
            tok_lg = _expand_addr_logits(addr_lg, ta)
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
        extra = ""
        if "addr_hold_acc" in row:
            extra = f" addr_h={row['addr_hold_acc']:.3f}"
        print(
            f"      {arm:12s} seen={row['seen_acc']:.3f} hold={row['holdout_acc']:.3f}{extra}",
            flush=True,
        )
    return results


def fit_mapper(
    name: str,
    emb: np.ndarray,
    fit_seq: np.ndarray,
    fixed_cs: tuple[int, int],
    pca_dim: int,
    seed: int,
) -> Any:
    mapper = build_mapper_any(name, fixed_cs[0], fixed_cs[1], pca_dim=pca_dim)
    if isinstance(mapper, TimeAugMapper):
        mapper.fit(emb, fit_seq, seed=seed)
    else:
        mapper.fit(emb, seed=seed)
    return mapper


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
    ap.add_argument("--max-epochs", type=int, default=40)
    ap.add_argument("--temp", type=float, default=0.3)
    ap.add_argument("--ce-weight", type=float, default=0.25)
    ap.add_argument("--fixed-cs", default="256,8")
    ap.add_argument("--pca-dim", type=int, default=16)
    ap.add_argument(
        "--maps",
        nargs="+",
        default=[
            "peel_kmeans",
            "pca_grid",
            "pca_kmeans",
            "time_peel_kmeans",
            "time_pca_grid",
            "time_pca_kmeans",
        ],
    )
    ap.add_argument(
        "--arms",
        nargs="+",
        default=["flat_untied", "tied_ce", "raw_dist", "lattice_A"],
    )
    ap.add_argument("--skip-wiki", action="store_true")
    ap.add_argument(
        "--out",
        default=str(root / "public" / "data" / "experiment_map_ablation.json"),
    )
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"MAP ABLATION device={device} maps={args.maps}", flush=True)
    t0 = time.time()

    g_words, g_emb = load_glove(Path(args.glove), args.glove_max)
    wt = Path(args.wikitext_dir)
    train_toks = read_wikitext(wt / "wiki.train.raw")
    valid_toks = read_wikitext(wt / "wiki.valid.raw") if (wt / "wiki.valid.raw").exists() else []
    words, emb, stoi = build_vocab_glove(
        train_toks, g_words, g_emb, args.max_vocab, args.min_freq
    )
    print(f"vocab={len(words)}", flush=True)
    a, b = args.fixed_cs.split(",")
    fixed_cs = (int(a), int(b))

    all_runs: list[dict[str, Any]] = []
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
        s0 = stage0_transition_geometry(emb, wiki_seq)
        print(
            f"\nseed {seed}: holdout={len(holdout)} det_nn_base={det_meta['nn_baseline_acc']:.3f} "
            f"wiki_nn1={s0['nn1_hit']:.4f}",
            flush=True,
        )

        for map_name in args.maps:
            print(f"  map={map_name}", flush=True)
            # Fit time maps on the world they'll be used for separately below;
            # use det_seq for quality + det heads; refit on wiki_seq for wiki heads.
            mapper_det = fit_mapper(map_name, emb, det_seq, fixed_cs, args.pca_dim, seed)
            mq = map_quality(mapper_det, emb)
            print(
                f"    quality recon={mq['recon']:.5f} cov={mq['coverage']:.3f} "
                f"recover={mq['self_recover']:.3f} shift={mq['addr_shift_t0_t1']} "
                f"peel={getattr(mapper_det, 'peel_choice', None)}",
                flush=True,
            )

            print("    det_nn heads…", flush=True)
            det_heads = eval_heads_on_seq(
                emb,
                det_seq,
                holdout,
                mapper_det,
                device,
                args.max_epochs,
                seed,
                args.temp,
                args.ce_weight,
                args.arms,
            )
            wiki_heads: list[dict[str, float]] = []
            if not args.skip_wiki:
                mapper_wiki = fit_mapper(
                    map_name, emb, wiki_seq, fixed_cs, args.pca_dim, seed + 1
                )
                print("    wiki heads…", flush=True)
                wiki_heads = eval_heads_on_seq(
                    emb,
                    wiki_seq,
                    holdout,
                    mapper_wiki,
                    device,
                    max(8, args.max_epochs // 2),
                    seed,
                    args.temp,
                    args.ce_weight,
                    args.arms,
                )

            for h in det_heads:
                all_runs.append(
                    {
                        "seed": seed,
                        "map": map_name,
                        "world": "det_nn",
                        "nn_baseline": det_meta["nn_baseline_acc"],
                        **mq,
                        **h,
                        "peel": getattr(mapper_det, "peel_choice", None),
                    }
                )
            for h in wiki_heads:
                all_runs.append(
                    {
                        "seed": seed,
                        "map": map_name,
                        "world": "wiki",
                        "wiki_nn1": s0["nn1_hit"],
                        **mq,
                        **h,
                        "peel": getattr(mapper_det, "peel_choice", None),
                    }
                )

    by: dict[str, list] = {}
    for r in all_runs:
        key = f"{r['map']}|{r['world']}|{r['arm']}"
        by.setdefault(key, []).append(r)

    summary = {}
    for key, rs in sorted(by.items()):
        summary[key] = {
            "seen_acc": mean_ci_95([float(x["seen_acc"]) for x in rs]),
            "holdout_acc": mean_ci_95([float(x["holdout_acc"]) for x in rs]),
            "coverage": mean_ci_95([float(x["coverage"]) for x in rs]),
            "recon": mean_ci_95([float(x["recon"]) for x in rs]),
            "self_recover": mean_ci_95([float(x["self_recover"]) for x in rs]),
        }
        if any(
            x.get("addr_hold_acc") == x.get("addr_hold_acc")
            for x in rs
            if "addr_hold_acc" in x
        ):
            summary[key]["addr_hold_acc"] = mean_ci_95(
                [
                    float(x["addr_hold_acc"])
                    for x in rs
                    if x.get("addr_hold_acc") == x.get("addr_hold_acc")
                ]
            )
        if any(x.get("addr_shift_t0_t1") == x.get("addr_shift_t0_t1") for x in rs):
            summary[key]["addr_shift_t0_t1"] = mean_ci_95(
                [
                    float(x["addr_shift_t0_t1"])
                    for x in rs
                    if x.get("addr_shift_t0_t1") == x.get("addr_shift_t0_t1")
                ]
            )

    def hold(map_name: str, world: str, arm: str) -> float:
        k = f"{map_name}|{world}|{arm}"
        if k not in summary:
            return float("nan")
        return summary[k]["holdout_acc"]["mean"]

    peel_lat = hold("peel_kmeans", "det_nn", "lattice_A")
    time_peel_lat = hold("time_peel_kmeans", "det_nn", "lattice_A")
    time_pca_lat = hold("time_pca_kmeans", "det_nn", "lattice_A")
    pca_lat = hold("pca_kmeans", "det_nn", "lattice_A")
    best_time = max(
        (x for x in (time_peel_lat, time_pca_lat, hold("time_pca_grid", "det_nn", "lattice_A")) if x == x),
        default=float("nan"),
    )
    base_best = max(
        (x for x in (peel_lat, pca_lat) if x == x),
        default=float("nan"),
    )
    time_helps = (
        best_time == best_time
        and base_best == base_best
        and best_time >= base_best + 0.02
    )
    wiki_still_dead = all(
        hold(m, "wiki", a) < 0.05
        for m in args.maps
        for a in args.arms
        if f"{m}|wiki|{a}" in summary
    )
    verd = {
        "overall": "TIME_HELPS_DET_NN" if time_helps else "TIME_NO_GAIN",
        "claims": [
            {
                "claim": "best time-* lattice hold ≥ best non-time + 0.02 on det_nn",
                "supported": bool(time_helps),
                "peel_lattice_hold": peel_lat,
                "pca_kmeans_lattice_hold": pca_lat,
                "time_peel_lattice_hold": time_peel_lat,
                "time_pca_kmeans_lattice_hold": time_pca_lat,
                "time_pca_grid_lattice_hold": hold("time_pca_grid", "det_nn", "lattice_A"),
            },
            {
                "claim": "wiki invent still dead for all maps",
                "supported": bool(wiki_still_dead) if not args.skip_wiki else None,
            },
        ],
    }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(
            {
                "title": "Map ablation peel vs PCA vs time-aug",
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
    print("=== det_nn lattice hold by map ===")
    for m in args.maps:
        print(f"  {m:18s} lattice_h={hold(m, 'det_nn', 'lattice_A'):.3f}")
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
