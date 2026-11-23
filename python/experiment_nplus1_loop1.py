#!/usr/bin/env python3
"""
N+1 Loop 1 — Next-address prediction in compose/idea space.

Uses: peel lattice, compose as state, Friday-style attn token decoder.
Middle: predict next catalog address (c*S+s) from compose sequence.
Metrics: idea/address acc + token acc (teacher idea vs pipeline), seen/unseen.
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

from experiment_dynamics_ablation import split_windows
from experiment_idea_g_joint_decoder import AttnDecoder
from experiment_idea_pipeline_seen_unseen import split_acc
from experiment_phase1_real_emb import (
    build_sequences,
    choose_type_holdout,
    load_glove,
)
from experiment_phase2_text import build_vocab_glove, read_wikitext, tokens_to_windows
from ideas.codebook import IdeaPositionCodebook


class NextAddressGRU(nn.Module):
    def __init__(self, d: int, n_addr: int, hidden: int = 128):
        super().__init__()
        self.gru = nn.GRU(d, hidden, batch_first=True)
        self.out = nn.Linear(hidden, n_addr)

    def forward(self, comp_seq: torch.Tensor) -> torch.Tensor:
        y, _ = self.gru(comp_seq)
        return self.out(y)


def main() -> None:
    ap = argparse.ArgumentParser()
    root = Path(__file__).resolve().parents[1]
    ap.add_argument("--glove", default=str(root / "data" / "glove" / "glove.6B.50d.txt"))
    ap.add_argument("--wikitext-dir", default=str(root / "data" / "wikitext-2-raw"))
    ap.add_argument("--max-vocab", type=int, default=1000)
    ap.add_argument("--glove-max", type=int, default=40000)
    ap.add_argument("--min-freq", type=int, default=5)
    ap.add_argument("--seq-len", type=int, default=32)
    ap.add_argument("--n-det-seq", type=int, default=1000)
    ap.add_argument("--max-windows", type=int, default=2000)
    ap.add_argument("--stride", type=int, default=16)
    ap.add_argument("--holdout-frac", type=float, default=0.05)
    ap.add_argument("--n-seeds", type=int, default=2)
    ap.add_argument("--max-epochs", type=int, default=12)
    ap.add_argument("--fixed-cs", default="256,16")
    ap.add_argument(
        "--out",
        default=str(root / "public" / "data" / "experiment_nplus1_loop1.json"),
    )
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"N+1 LOOP1 next-address device={device}", flush=True)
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
    n_addr = ni * ns

    runs = []
    for seed in range(args.n_seeds):
        torch.manual_seed(seed)
        np.random.seed(seed)
        holdout = choose_type_holdout(len(words), args.holdout_frac, seed)
        cb = IdeaPositionCodebook(ni, ns).fit(emb, seed=seed, peel="auto")
        assert cb.mu is not None and cb.sigma is not None
        enc = cb.encode(emb)
        compose = enc.embedding.astype(np.float32)
        addr = (enc.cluster * cb.n_slots + enc.slot).astype(np.int64)
        catalog = cb.composed_catalog().astype(np.float32)
        n_addr = len(catalog)

        det, _ = build_sequences(emb, args.n_det_seq, args.seq_len, seed + 7, "det_nn")
        wiki, wmeta = tokens_to_windows(
            train_toks + valid_toks,
            stoi,
            args.seq_len,
            args.stride,
            args.max_windows,
            seed=seed + 21,
        )
        print(f"seed {seed} holdout={len(holdout)} wiki_bi={wmeta['bigram_acc']:.3f}", flush=True)

        for world, seq in (("det_nn", det), ("wiki", wiki)):
            tr, ev = split_windows(seq, 0.7, seed + 11)

            def pack(tok: np.ndarray):
                # compose seq for all positions; predict next addr/token at t from 0..t
                comp = compose[tok]
                ad = addr[tok]
                # inputs[:-1], targets[1:]
                return (
                    comp[:, :-1].astype(np.float32),
                    ad[:, :-1].astype(np.int64),
                    ad[:, 1:].astype(np.int64),
                    tok[:, 1:].astype(np.int64),
                    compose[tok[:, 1:]].astype(np.float32),
                )

            tr_c, tr_ain, tr_at, tr_wt, tr_cn = pack(tr)
            ev_c, ev_ain, ev_at, ev_wt, ev_cn = pack(ev)

            middle = NextAddressGRU(d, n_addr, hidden=128).to(device)
            dec = AttnDecoder(len(words), d, n_heads=n_heads, n_layers=2).to(device)
            opt = torch.optim.AdamW(
                list(middle.parameters()) + list(dec.parameters()), lr=2e-3, weight_decay=1e-4
            )
            g = torch.Generator().manual_seed(seed + 101)
            loader = DataLoader(
                TensorDataset(
                    torch.tensor(tr_c),
                    torch.tensor(tr_at),
                    torch.tensor(tr_wt),
                    torch.tensor(tr_cn),
                ),
                batch_size=min(32, len(tr)),
                shuffle=True,
                generator=g,
            )
            middle.train()
            dec.train()
            for _ in range(args.max_epochs):
                for comp_in, a_tgt, w_tgt, comp_next in loader:
                    comp_in = comp_in.to(device)
                    a_tgt = a_tgt.to(device)
                    w_tgt = w_tgt.to(device)
                    comp_next = comp_next.to(device)
                    logits_a = middle(comp_in)
                    # teacher compose for decoder
                    logits_w = dec(comp_in, comp_next)
                    fa = logits_a.reshape(-1, n_addr)
                    fw = logits_w.reshape(-1, len(words))
                    at = a_tgt.reshape(-1)
                    wt = w_tgt.reshape(-1)
                    allowed = ~torch.isin(
                        wt, torch.tensor(list(holdout), device=device, dtype=wt.dtype)
                    )
                    loss = torch.tensor(0.0, device=device)
                    if allowed.any():
                        loss = loss + F.cross_entropy(fa[allowed], at[allowed])
                        loss = loss + F.cross_entropy(fw[allowed], wt[allowed])
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()

            middle.eval()
            dec.eval()
            with torch.no_grad():
                cin = torch.tensor(ev_c, device=device)
                cn = torch.tensor(ev_cn, device=device)
                la = middle(cin)
                pred_a = la.argmax(-1).cpu().numpy().reshape(-1)
                gold_a = ev_at.reshape(-1)
                gold_w = ev_wt.reshape(-1)
                # teacher token
                tok_tf = dec(cin, cn).argmax(-1).cpu().numpy().reshape(-1)
                # pipeline: predicted address → catalog compose → decoder
                pred_comp = catalog[la.argmax(-1).cpu().numpy()]
                tok_pipe = (
                    dec(cin, torch.tensor(pred_comp, device=device))
                    .argmax(-1)
                    .cpu()
                    .numpy()
                    .reshape(-1)
                )

            # address accuracy split by gold token holdout
            hold_m = np.isin(gold_w, list(holdout))
            seen_m = ~hold_m

            def aacc(m):
                if int(m.sum()) == 0:
                    return float("nan")
                return float((pred_a[m] == gold_a[m]).mean())

            # chance address among used?
            row = {
                "seed": seed,
                "world": world,
                "addr_acc_seen": aacc(seen_m),
                "addr_acc_unseen": aacc(hold_m),
                "tok_teacher_seen": split_acc(tok_tf, gold_w, holdout)["acc_seen"],
                "tok_teacher_unseen": split_acc(tok_tf, gold_w, holdout)["acc_unseen"],
                "tok_pipe_seen": split_acc(tok_pipe, gold_w, holdout)["acc_seen"],
                "tok_pipe_unseen": split_acc(tok_pipe, gold_w, holdout)["acc_unseen"],
                "chance_addr": 1.0 / n_addr,
                "wiki_bigram": float(wmeta["bigram_acc"]),
            }
            print(
                f"  {world}: addr_seen={row['addr_acc_seen']:.3f} "
                f"tok_tf={row['tok_teacher_seen']:.3f} tok_pipe={row['tok_pipe_seen']:.3f}",
                flush=True,
            )
            runs.append(row)

    def mean(world: str, key: str) -> float:
        xs = [float(r[key]) for r in runs if r["world"] == world and r.get(key) == r.get(key)]
        return float(np.mean(xs)) if xs else float("nan")

    wiki_addr = mean("wiki", "addr_acc_seen")
    wiki_pipe = mean("wiki", "tok_pipe_seen")
    det_addr = mean("det_nn", "addr_acc_seen")
    verd = {
        "loop": 1,
        "overall": (
            "N1_ADDR_SIGNAL"
            if wiki_addr >= 0.15
            else "N1_ADDR_WEAK"
        ),
        "wiki_addr_seen": wiki_addr,
        "wiki_tok_teacher_seen": mean("wiki", "tok_teacher_seen"),
        "wiki_tok_pipe_seen": wiki_pipe,
        "wiki_tok_pipe_unseen": mean("wiki", "tok_pipe_unseen"),
        "det_addr_seen": det_addr,
        "next": (
            "Loop2: predict next compose continuously (residual from current) "
            "+ NN to catalog; compare addr hit / pipe token to Loop1 discrete CE"
        ),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(
            {
                "title": "N+1 loop1 next-address",
                "verdict": verd,
                "runs": runs,
                "config": vars(args) | {"device": str(device)},
                "elapsed": time.time() - t0,
            },
            indent=2,
            default=str,
        )
    )
    print("\n=== N+1 LOOP1 ===")
    print(json.dumps(verd, indent=2))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
