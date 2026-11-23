#!/usr/bin/env python3
"""
Gen-3: apply gen1+gen2+Friday lessons.

Gen1: MSE projection hurts recover / no s0.
Gen2: residual+InfoNCE preserves recover, still no open-NN s0.
Friday/G_JOINT: compose→attention decoder wins SEEN (~0.89), unseen=0.

Gen3 hypothesis: residual g ON TOP of compose, jointly with attention
decoder (token CE, holdout masked). Expect seen ≥ compose_raw; check unseen.

Also log open-NN s0 of residual-mapped compose (should stay ~flat).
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

from experiment_dynamics_ablation import l2_nn_ids, split_windows
from experiment_idea_g_joint_decoder import AttnDecoder
from experiment_idea_pipeline_seen_unseen import split_acc
from experiment_learned_projection import metrics_recover_s0
from experiment_learned_projection_v2 import ResidualMap
from experiment_phase1_real_emb import choose_type_holdout, load_glove
from experiment_phase2_text import build_vocab_glove, read_wikitext, tokens_to_windows
from ideas.pca_maps import build_mapper


def main() -> None:
    ap = argparse.ArgumentParser()
    root = Path(__file__).resolve().parents[1]
    ap.add_argument("--glove", default=str(root / "data" / "glove" / "glove.6B.50d.txt"))
    ap.add_argument("--wikitext-dir", default=str(root / "data" / "wikitext-2-raw"))
    ap.add_argument("--max-vocab", type=int, default=1000)
    ap.add_argument("--glove-max", type=int, default=40000)
    ap.add_argument("--min-freq", type=int, default=5)
    ap.add_argument("--seq-len", type=int, default=32)
    ap.add_argument("--max-windows", type=int, default=2000)
    ap.add_argument("--stride", type=int, default=16)
    ap.add_argument("--holdout-frac", type=float, default=0.05)
    ap.add_argument("--n-seeds", type=int, default=2)
    ap.add_argument("--max-epochs", type=int, default=12)
    ap.add_argument("--fixed-cs", default="256,16")
    ap.add_argument("--n-layers", type=int, default=2)
    ap.add_argument(
        "--out",
        default=str(root / "public" / "data" / "experiment_learned_projection_v3.json"),
    )
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"PROJ gen3 residual-g + attn decoder device={device}", flush=True)
    t0 = time.time()
    ni, ns = map(int, args.fixed_cs.split(","))

    g_words, g_emb = load_glove(Path(args.glove), args.glove_max)
    wt = Path(args.wikitext_dir)
    train_toks = read_wikitext(wt / "wiki.train.raw")
    valid_toks = (
        read_wikitext(wt / "wiki.valid.raw") if (wt / "wiki.valid.raw").exists() else []
    )
    words, emb, stoi = build_vocab_glove(
        train_toks, g_words, g_emb, args.max_vocab, args.min_freq
    )
    d = emb.shape[1]
    n_heads = 2 if d % 2 == 0 else 1

    runs = []
    for seed in range(args.n_seeds):
        torch.manual_seed(seed)
        holdout = choose_type_holdout(len(words), args.holdout_frac, seed)
        mapper = build_mapper("peel_kmeans", ni, ns)
        mapper.fit(emb, seed=seed)
        enc = mapper.encode(emb)
        compose = enc.embedding.astype(np.float32)
        tok2idea = enc.cluster.astype(np.int64)
        tok2slot = enc.slot.astype(np.int64)
        n_slots = int(mapper.n_slots)
        catalog = mapper.composed_catalog()
        addr = tok2idea * n_slots + tok2slot

        wiki, _ = tokens_to_windows(
            train_toks + valid_toks,
            stoi,
            args.seq_len,
            args.stride,
            args.max_windows,
            seed=seed + 21,
        )
        tr, ev = split_windows(wiki, 0.7, seed + 19)

        def pack(tok: np.ndarray):
            ctx = emb[tok[:, :-1]].astype(np.float32)
            tgt = tok[:, 1:].astype(np.int64)
            a = addr[tgt]
            comp = catalog[a]
            return ctx, comp, tgt

        tr_ctx, tr_comp, tr_tgt = pack(tr)
        ev_ctx, ev_comp, ev_tgt = pack(ev)

        for name, use_residual in (("compose_raw", False), ("residual_g", True)):
            g_mod: nn.Module | None
            if use_residual:
                g_mod = ResidualMap(d, hidden=128, alpha_init=0.1).to(device)
            else:
                g_mod = None
            dec = AttnDecoder(len(words), d, n_heads=n_heads, n_layers=args.n_layers).to(
                device
            )
            params = list(dec.parameters()) + ([] if g_mod is None else list(g_mod.parameters()))
            opt = torch.optim.AdamW(params, lr=2e-3, weight_decay=1e-4)
            loader = DataLoader(
                TensorDataset(
                    torch.tensor(tr_ctx), torch.tensor(tr_comp), torch.tensor(tr_tgt)
                ),
                batch_size=min(32, len(tr)),
                shuffle=True,
            )
            dec.train()
            if g_mod is not None:
                g_mod.train()
            for _ in range(args.max_epochs):
                for ctx, comp, tgt in loader:
                    ctx, comp, tgt = ctx.to(device), comp.to(device), tgt.to(device)
                    ivec = comp if g_mod is None else g_mod(comp)
                    logits = dec(ctx, ivec)
                    flat_l = logits.reshape(-1, len(words))
                    flat_t = tgt.reshape(-1)
                    allowed = ~torch.isin(
                        flat_t,
                        torch.tensor(list(holdout), device=device, dtype=flat_t.dtype),
                    )
                    loss = (
                        F.cross_entropy(flat_l[allowed], flat_t[allowed])
                        if allowed.any()
                        else flat_l.sum() * 0.0
                    )
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(params, 1.0)
                    opt.step()

            dec.eval()
            if g_mod is not None:
                g_mod.eval()
            with torch.no_grad():
                ctx = torch.tensor(ev_ctx, device=device)
                comp = torch.tensor(ev_comp, device=device)
                ivec = comp if g_mod is None else g_mod(comp)
                pred = dec(ctx, ivec).argmax(-1).cpu().numpy().reshape(-1)
                gold = ev_tgt.reshape(-1)
            tok_m = split_acc(pred, gold, holdout)

            # open-NN s0 of mapped compose table
            if g_mod is None:
                mapped = compose
            else:
                mapped = []
                with torch.no_grad():
                    t = torch.tensor(compose, device=device)
                    for i in range(0, len(t), 2048):
                        mapped.append(g_mod(t[i : i + 2048]).cpu().numpy())
                mapped = np.concatenate(mapped, axis=0)
            s0m = metrics_recover_s0(mapped, emb, addr, catalog, ev, holdout)

            row = {
                "seed": seed,
                "method": name,
                "decoder_acc_seen": tok_m["acc_seen"],
                "decoder_acc_unseen": tok_m["acc_unseen"],
                "s0_seen": s0m["s0_seen"],
                "s0_unseen": s0m["s0_unseen"],
                "recover_token_seen": s0m["recover_token_seen"],
            }
            if g_mod is not None and hasattr(g_mod, "alpha"):
                row["alpha"] = float(g_mod.alpha.detach().cpu())
            print(
                f"seed {seed} {name}: dec_seen={row['decoder_acc_seen']:.3f} "
                f"dec_un={row['decoder_acc_unseen']:.3f} s0_seen={row['s0_seen']:.4f}",
                flush=True,
            )
            runs.append(row)

    def mean_for(method: str, key: str) -> float:
        xs = [float(r[key]) for r in runs if r["method"] == method and r.get(key) == r.get(key)]
        return float(np.mean(xs)) if xs else float("nan")

    raw_s = mean_for("compose_raw", "decoder_acc_seen")
    res_s = mean_for("residual_g", "decoder_acc_seen")
    un = max(mean_for("compose_raw", "decoder_acc_unseen"), mean_for("residual_g", "decoder_acc_unseen"))

    if un >= 0.05:
        overall = "PROJ_GEN3_UNSEEN_SIGNAL"
    elif res_s >= raw_s + 0.02:
        overall = "PROJ_GEN3_RESIDUAL_HELPS_SEEN"
    elif abs(res_s - raw_s) <= 0.02:
        overall = "PROJ_GEN3_RESIDUAL_PARITY"
    else:
        overall = "PROJ_GEN3_RESIDUAL_HURTS"

    verd = {
        "generation": 3,
        "overall": overall,
        "compose_raw_decoder_seen": raw_s,
        "residual_g_decoder_seen": res_s,
        "best_decoder_unseen": un,
        "compose_raw_s0_seen": mean_for("compose_raw", "s0_seen"),
        "residual_g_s0_seen": mean_for("residual_g", "s0_seen"),
        "lessons_applied": [
            "gen1: avoid hard MSE projection",
            "gen2: residual preserves recover; open-NN s0 stays dead",
            "Friday: joint attn+compose for seen",
        ],
        "stop_rule": (
            "Open-NN invent via g(compose) exhausted; residual≠invent. "
            "Next research should be idea-level dynamics/spawn, not more g-projections."
        ),
    }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(
            {
                "title": "Learned projection gen3 (residual g + attn decoder)",
                "config": vars(args) | {"device": str(device)},
                "verdict": verd,
                "runs": runs,
                "elapsed_seconds": time.time() - t0,
            },
            indent=2,
            default=str,
        )
    )
    print("\n=== VERDICT gen3 ===")
    print(json.dumps(verd, indent=2))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
