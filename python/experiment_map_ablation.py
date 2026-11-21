#!/usr/bin/env python3
"""
Map ablation: peel_kmeans vs pca_grid vs pca_kmeans.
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
from ideas.pca_maps import build_mapper
from statsutil import mean_ci_95


def map_quality(mapper: Any, emb: np.ndarray) -> dict[str, float]:
    enc = mapper.encode(emb)
    recon = float(((emb - enc.embedding) ** 2).mean())
    cov = mapper.catalog_coverage(emb)
    # self-recover via nearest emb row to composed
    c = enc.embedding / (np.linalg.norm(enc.embedding, axis=1, keepdims=True) + 1e-8)
    e = emb / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-8)
    nn = (c @ e.T).argmax(axis=1)
    recover = float((nn == np.arange(len(emb))).mean())
    return {
        "recon": recon,
        "coverage": float(cov["coverage"]),
        "self_recover": recover,
        "n_ideas": float(mapper.n_ideas),
        "n_slots": float(mapper.n_slots),
        "capacity": float(mapper.n_ideas * mapper.n_slots),
    }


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
            flat = emb[seq.reshape(-1)]
            enc = mapper.encode(flat)
            x = enc.embedding.reshape(*seq.shape, -1)
            addr_y = (enc.cluster * mapper.n_slots + enc.slot).reshape(seq.shape)
            L = mapper.composed_catalog()
            model = DistHead(dim, dim, L)
            model = _train_lattice_A(
                model, x, addr_y, seq, holdout, epochs, seed, device, temp, ce_weight
            )
            enc_all = mapper.encode(emb)
            token_addr = enc_all.cluster * mapper.n_slots + enc_all.slot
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
        extra = ""
        if "addr_hold_acc" in row:
            extra = f" addr_h={row['addr_hold_acc']:.3f}"
        print(
            f"      {arm:12s} seen={row['seen_acc']:.3f} hold={row['holdout_acc']:.3f}{extra}",
            flush=True,
        )
    return results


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
        default=["peel_kmeans", "pca_grid", "pca_kmeans"],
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
            mapper = build_mapper(
                map_name, fixed_cs[0], fixed_cs[1], pca_dim=args.pca_dim
            )
            mapper.fit(emb, seed=seed)
            mq = map_quality(mapper, emb)
            print(
                f"    quality recon={mq['recon']:.5f} cov={mq['coverage']:.3f} "
                f"recover={mq['self_recover']:.3f} peel={getattr(mapper, 'peel_choice', None)}",
                flush=True,
            )

            print("    det_nn heads…", flush=True)
            det_heads = eval_heads_on_seq(
                emb,
                det_seq,
                holdout,
                mapper,
                device,
                args.max_epochs,
                seed,
                args.temp,
                args.ce_weight,
                args.arms,
            )
            wiki_heads: list[dict[str, float]] = []
            if not args.skip_wiki:
                print("    wiki heads…", flush=True)
                wiki_heads = eval_heads_on_seq(
                    emb,
                    wiki_seq,
                    holdout,
                    mapper,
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
                        "peel": getattr(mapper, "peel_choice", None),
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
                        "peel": getattr(mapper, "peel_choice", None),
                    }
                )

    # summary by map×world×arm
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
        if any(x.get("addr_hold_acc") == x.get("addr_hold_acc") for x in rs if "addr_hold_acc" in x):
            summary[key]["addr_hold_acc"] = mean_ci_95(
                [float(x["addr_hold_acc"]) for x in rs if x.get("addr_hold_acc") == x.get("addr_hold_acc")]
            )

    def hold(map_name: str, world: str, arm: str) -> float:
        k = f"{map_name}|{world}|{arm}"
        if k not in summary:
            return float("nan")
        return summary[k]["holdout_acc"]["mean"]

    # claims
    peel_lat = hold("peel_kmeans", "det_nn", "lattice_A")
    grid_lat = hold("pca_grid", "det_nn", "lattice_A")
    km_lat = hold("pca_kmeans", "det_nn", "lattice_A")
    peel_raw = hold("peel_kmeans", "det_nn", "raw_dist")
    best_alt = max(
        (x for x in (grid_lat, km_lat) if x == x),
        default=float("nan"),
    )
    c_map_beats = best_alt == best_alt and peel_lat == peel_lat and best_alt >= peel_lat + 0.02
    wiki_still_dead = all(
        hold(m, "wiki", a) < 0.05
        for m in args.maps
        for a in args.arms
        if f"{m}|wiki|{a}" in summary
    )
    verd = {
        "overall": (
            "MAP_HELPS_DET_NN"
            if c_map_beats
            else "MAP_NO_GAIN"
            if peel_lat == peel_lat
            else "MAP_INCOMPLETE"
        ),
        "claims": [
            {
                "claim": "pca map lattice hold ≥ peel + 0.02 on det_nn",
                "supported": bool(c_map_beats),
                "peel_lattice_hold": peel_lat,
                "pca_grid_lattice_hold": grid_lat,
                "pca_kmeans_lattice_hold": km_lat,
                "peel_raw_hold": peel_raw,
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
                "title": "Map ablation peel vs PCA",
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
    print("=== det_nn lattice / raw hold by map ===")
    for m in args.maps:
        print(
            f"  {m:12s} lattice_h={hold(m, 'det_nn', 'lattice_A'):.3f} "
            f"raw_h={hold(m, 'det_nn', 'raw_dist'):.3f}"
        )
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
