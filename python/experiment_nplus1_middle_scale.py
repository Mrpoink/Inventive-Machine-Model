#!/usr/bin/env python3
"""
N+1 middle scale-up: bigger / longer-context next-address AR.

Prior (Loop1): GRU(128) Wiki addr ~0.13; teacher tok|compose ~0.88.
Here: Transformer middle over compose sequence, more layers/heads/dim,
longer seq, more windows — still discrete next-address CE + compose decode.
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
from experiment_nplus1_loop1 import NextAddressGRU
from experiment_phase1_real_emb import choose_type_holdout, load_glove
from experiment_phase2_text import build_vocab_glove, read_wikitext, tokens_to_windows
from ideas.codebook import IdeaPositionCodebook


class NextAddressTransformer(nn.Module):
    def __init__(
        self,
        d: int,
        n_addr: int,
        d_model: int = 128,
        n_heads: int = 4,
        n_layers: int = 4,
        max_len: int = 128,
    ):
        super().__init__()
        self.in_proj = nn.Linear(d, d_model)
        self.pos = nn.Embedding(max_len, d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 4,
            batch_first=True,
            activation="gelu",
            norm_first=True,
        )
        self.enc = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.out = nn.Linear(d_model, n_addr)
        self.max_len = max_len

    def forward(self, comp_seq: torch.Tensor) -> torch.Tensor:
        b, t, _ = comp_seq.shape
        x = self.in_proj(comp_seq) + self.pos(torch.arange(t, device=comp_seq.device))
        mask = torch.triu(
            torch.ones(t, t, device=comp_seq.device, dtype=torch.bool), diagonal=1
        )
        h = self.enc(x, mask=mask)
        return self.out(h)


def train_eval(
    middle: nn.Module,
    dec: nn.Module,
    compose: np.ndarray,
    addr: np.ndarray,
    catalog: np.ndarray,
    words: list,
    holdout: set,
    tr: np.ndarray,
    ev: np.ndarray,
    device: torch.device,
    max_epochs: int,
    n_addr: int,
) -> dict:
    def pack(tok: np.ndarray):
        comp = compose[tok]
        ad = addr[tok]
        return (
            comp[:, :-1].astype(np.float32),
            ad[:, 1:].astype(np.int64),
            tok[:, 1:].astype(np.int64),
            compose[tok[:, 1:]].astype(np.float32),
        )

    tr_c, tr_a, tr_w, tr_cn = pack(tr)
    ev_c, ev_a, ev_w, ev_cn = pack(ev)
    opt = torch.optim.AdamW(
        list(middle.parameters()) + list(dec.parameters()), lr=1.5e-3, weight_decay=1e-4
    )
    loader = DataLoader(
        TensorDataset(
            torch.tensor(tr_c),
            torch.tensor(tr_a),
            torch.tensor(tr_w),
            torch.tensor(tr_cn),
        ),
        batch_size=min(24, len(tr)),
        shuffle=True,
    )
    middle.train()
    dec.train()
    for _ in range(max_epochs):
        for cin, a_tgt, w_tgt, cn in loader:
            cin = cin.to(device)
            a_tgt = a_tgt.to(device)
            w_tgt = w_tgt.to(device)
            cn = cn.to(device)
            la = middle(cin)
            lw = dec(cin, cn)
            fa = la.reshape(-1, n_addr)
            fw = lw.reshape(-1, len(words))
            at = a_tgt.reshape(-1)
            wt = w_tgt.reshape(-1)
            allowed = ~torch.isin(
                wt, torch.tensor(list(holdout), device=device, dtype=wt.dtype)
            )
            if not allowed.any():
                continue
            loss = F.cross_entropy(fa[allowed], at[allowed]) + F.cross_entropy(
                fw[allowed], wt[allowed]
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(
                list(middle.parameters()) + list(dec.parameters()), 1.0
            )
            opt.step()

    middle.eval()
    dec.eval()
    with torch.no_grad():
        cin = torch.tensor(ev_c, device=device)
        cn = torch.tensor(ev_cn, device=device)
        la = middle(cin)
        pred_a = la.argmax(-1).cpu().numpy().reshape(-1)
        gold_a = ev_a.reshape(-1)
        gold_w = ev_w.reshape(-1)
        tok_tf = dec(cin, cn).argmax(-1).cpu().numpy().reshape(-1)
        pred_comp = catalog[la.argmax(-1).cpu().numpy()]
        tok_pipe = (
            dec(cin, torch.tensor(pred_comp, device=device))
            .argmax(-1)
            .cpu()
            .numpy()
            .reshape(-1)
        )
    hold_m = np.isin(gold_w, list(holdout))
    seen_m = ~hold_m

    def aacc(m):
        if int(m.sum()) == 0:
            return float("nan")
        return float((pred_a[m] == gold_a[m]).mean())

    return {
        "addr_acc_seen": aacc(seen_m),
        "addr_acc_unseen": aacc(hold_m),
        "tok_teacher_seen": split_acc(tok_tf, gold_w, holdout)["acc_seen"],
        "tok_pipe_seen": split_acc(tok_pipe, gold_w, holdout)["acc_seen"],
        "tok_pipe_unseen": split_acc(tok_pipe, gold_w, holdout)["acc_unseen"],
        "n_params_middle": int(sum(p.numel() for p in middle.parameters())),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    root = Path(__file__).resolve().parents[1]
    ap.add_argument("--glove", default=str(root / "data" / "glove" / "glove.6B.50d.txt"))
    ap.add_argument("--wikitext-dir", default=str(root / "data" / "wikitext-2-raw"))
    ap.add_argument("--max-vocab", type=int, default=1000)
    ap.add_argument("--glove-max", type=int, default=40000)
    ap.add_argument("--min-freq", type=int, default=5)
    ap.add_argument("--seq-len", type=int, default=64)
    ap.add_argument("--max-windows", type=int, default=4000)
    ap.add_argument("--stride", type=int, default=16)
    ap.add_argument("--holdout-frac", type=float, default=0.05)
    ap.add_argument("--n-seeds", type=int, default=2)
    ap.add_argument("--max-epochs", type=int, default=16)
    ap.add_argument("--include-large-tf", action="store_true")
    ap.add_argument("--fixed-cs", default="256,16")
    ap.add_argument(
        "--out",
        default=str(root / "public" / "data" / "experiment_nplus1_middle_scale.json"),
    )
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"N+1 MIDDLE SCALE device={device}", flush=True)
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
    n_heads_dec = 2 if d % 2 == 0 else 1

    runs = []
    for seed in range(args.n_seeds):
        holdout = choose_type_holdout(len(words), args.holdout_frac, seed)
        cb = IdeaPositionCodebook(ni, ns).fit(emb, seed=seed, peel="auto")
        enc = cb.encode(emb)
        compose = enc.embedding.astype(np.float32)
        addr = (enc.cluster * cb.n_slots + enc.slot).astype(np.int64)
        catalog = cb.composed_catalog().astype(np.float32)
        n_addr = len(catalog)

        wiki, wmeta = tokens_to_windows(
            train_toks + valid_toks,
            stoi,
            args.seq_len,
            args.stride,
            args.max_windows,
            seed=seed + 21,
        )
        tr, ev = split_windows(wiki, 0.7, seed + 11)
        print(
            f"seed {seed} holdout={len(holdout)} wiki_bi={wmeta['bigram_acc']:.3f} "
            f"tr={len(tr)} ev={len(ev)}",
            flush=True,
        )

        variants = [
            (
                "gru128_baseline",
                NextAddressGRU(d, n_addr, hidden=128).to(device),
            ),
            (
                "gru256",
                NextAddressGRU(d, n_addr, hidden=256).to(device),
            ),
            (
                "tf_d128_l4_h4",
                NextAddressTransformer(
                    d, n_addr, d_model=128, n_heads=4, n_layers=4, max_len=args.seq_len
                ).to(device),
            ),
        ]
        if args.include_large_tf:
            variants.append(
                (
                    "tf_d192_l6_h6",
                    NextAddressTransformer(
                        d,
                        n_addr,
                        d_model=192,
                        n_heads=6,
                        n_layers=6,
                        max_len=args.seq_len,
                    ).to(device),
                )
            )

        for name, middle in variants:
            dec = AttnDecoder(len(words), d, n_heads=n_heads_dec, n_layers=2).to(device)
            row = train_eval(
                middle,
                dec,
                compose,
                addr,
                catalog,
                words,
                holdout,
                tr,
                ev,
                device,
                args.max_epochs,
                n_addr,
            )
            row.update(
                {
                    "seed": seed,
                    "variant": name,
                    "wiki_bigram": float(wmeta["bigram_acc"]),
                    "seq_len": args.seq_len,
                    "max_windows": args.max_windows,
                }
            )
            print(
                f"  {name}: addr={row['addr_acc_seen']:.3f} "
                f"tf={row['tok_teacher_seen']:.3f} pipe={row['tok_pipe_seen']:.3f} "
                f"params={row['n_params_middle']}",
                flush=True,
            )
            runs.append(row)

    def mean_var(variant: str, key: str) -> float:
        xs = [float(r[key]) for r in runs if r["variant"] == variant]
        return float(np.mean(xs)) if xs else float("nan")

    base = mean_var("gru128_baseline", "addr_acc_seen")
    best_name = max(
        {r["variant"] for r in runs},
        key=lambda v: mean_var(v, "addr_acc_seen"),
    )
    best = mean_var(best_name, "addr_acc_seen")
    verd = {
        "overall": (
            "MIDDLE_SCALE_HELPS"
            if best >= base + 0.05
            else "MIDDLE_SCALE_MARGINAL"
            if best >= base + 0.02
            else "MIDDLE_SCALE_NO_GAIN"
        ),
        "baseline_gru128_addr": base,
        "best_variant": best_name,
        "best_addr": best,
        "best_tok_teacher": mean_var(best_name, "tok_teacher_seen"),
        "best_tok_pipe": mean_var(best_name, "tok_pipe_seen"),
        "by_variant": {
            v: {
                "addr": mean_var(v, "addr_acc_seen"),
                "pipe": mean_var(v, "tok_pipe_seen"),
                "teacher": mean_var(v, "tok_teacher_seen"),
            }
            for v in sorted({r["variant"] for r in runs})
        },
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(
            {
                "title": "N+1 middle scale-up",
                "verdict": verd,
                "runs": runs,
                "config": vars(args) | {"device": str(device)},
                "elapsed": time.time() - t0,
            },
            indent=2,
            default=str,
        )
    )
    print("\n=== N+1 MIDDLE SCALE ===")
    print(json.dumps(verd, indent=2))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
