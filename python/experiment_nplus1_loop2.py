#!/usr/bin/env python3
"""
N+1 Loop 2 — Continuous next-compose (residual) + catalog NN.

Applies Loop1: discrete address CE may be weak on Wiki; try predicting
Δ in compose space: hat = compose_t + f(compose_{≤t}), then NN to catalog.
Token decode with predicted compose (Friday). Compare to identity baseline
(next = current compose — should fail) and to Loop1 numbers if present.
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
from experiment_phase1_real_emb import (
    build_sequences,
    choose_type_holdout,
    load_glove,
)
from experiment_phase2_text import build_vocab_glove, read_wikitext, tokens_to_windows
from ideas.codebook import IdeaPositionCodebook


class NextComposeResidual(nn.Module):
    def __init__(self, d: int, hidden: int = 128):
        super().__init__()
        self.gru = nn.GRU(d, hidden, batch_first=True)
        self.delta = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, d),
        )

    def forward(self, comp_seq: torch.Tensor) -> torch.Tensor:
        y, _ = self.gru(comp_seq)
        return comp_seq + self.delta(y)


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
        default=str(root / "public" / "data" / "experiment_nplus1_loop2.json"),
    )
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"N+1 LOOP2 next-compose residual device={device}", flush=True)
    t0 = time.time()
    ni, ns = map(int, args.fixed_cs.split(","))

    p1 = root / "public" / "data" / "experiment_nplus1_loop1.json"
    loop1 = json.loads(p1.read_text())["verdict"] if p1.exists() else {}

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
        np.random.seed(seed)
        holdout = choose_type_holdout(len(words), args.holdout_frac, seed)
        cb = IdeaPositionCodebook(ni, ns).fit(emb, seed=seed, peel="auto")
        enc = cb.encode(emb)
        compose = enc.embedding.astype(np.float32)
        addr = (enc.cluster * cb.n_slots + enc.slot).astype(np.int64)
        catalog = cb.composed_catalog().astype(np.float32)

        det, _ = build_sequences(emb, args.n_det_seq, args.seq_len, seed + 7, "det_nn")
        wiki, _ = tokens_to_windows(
            train_toks + valid_toks,
            stoi,
            args.seq_len,
            args.stride,
            args.max_windows,
            seed=seed + 21,
        )

        for world, seq in (("det_nn", det), ("wiki", wiki)):
            tr, ev = split_windows(seq, 0.7, seed + 11)

            def pack2(tok):
                comp = compose[tok]
                ad = addr[tok]
                return (
                    comp[:, :-1].astype(np.float32),
                    comp[:, 1:].astype(np.float32),
                    ad[:, 1:].astype(np.int64),
                    tok[:, 1:].astype(np.int64),
                )

            tr_in, tr_next, tr_a, tr_w = pack2(tr)
            ev_in, ev_next, ev_a, ev_w = pack2(ev)

            mid = NextComposeResidual(d).to(device)
            dec = AttnDecoder(len(words), d, n_heads=n_heads, n_layers=2).to(device)
            opt = torch.optim.AdamW(
                list(mid.parameters()) + list(dec.parameters()), lr=2e-3, weight_decay=1e-4
            )
            g = torch.Generator().manual_seed(seed + 101)
            loader = DataLoader(
                TensorDataset(
                    torch.tensor(tr_in),
                    torch.tensor(tr_next),
                    torch.tensor(tr_w),
                ),
                batch_size=min(32, len(tr)),
                shuffle=True,
                generator=g,
            )
            mid.train()
            dec.train()
            for _ in range(args.max_epochs):
                for cin, cn, wt in loader:
                    cin, cn, wt = cin.to(device), cn.to(device), wt.to(device)
                    hat = mid(cin)
                    logits = dec(cin, cn)  # teacher compose for token
                    flat = logits.reshape(-1, len(words))
                    wtf = wt.reshape(-1)
                    allowed = ~torch.isin(
                        wtf, torch.tensor(list(holdout), device=device, dtype=wtf.dtype)
                    )
                    # Holdout-mask middle MSE (Opus leak fix) — only seen next tokens.
                    if allowed.any():
                        loss_m = F.mse_loss(hat.reshape(-1, d)[allowed], cn.reshape(-1, d)[allowed])
                        loss_t = F.cross_entropy(flat[allowed], wtf[allowed])
                    else:
                        loss_m = hat.sum() * 0.0
                        loss_t = flat.sum() * 0.0
                    loss = loss_m + loss_t
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()

            mid.eval()
            dec.eval()
            with torch.no_grad():
                cin = torch.tensor(ev_in, device=device)
                cn = torch.tensor(ev_next, device=device)
                hat = mid(cin)
                hat_np = hat.cpu().numpy().reshape(-1, d)
                gold_a = ev_a.reshape(-1)
                gold_w = ev_w.reshape(-1)
                pred_a = l2_nn_ids(hat_np, catalog)
                # baselines: current compose as next (no move)
                cur_np = ev_in.reshape(-1, d)
                pred_a_cur = l2_nn_ids(cur_np, catalog)
                tok_tf = dec(cin, cn).argmax(-1).cpu().numpy().reshape(-1)
                tok_pipe = dec(cin, hat).argmax(-1).cpu().numpy().reshape(-1)

            hold_m = np.isin(gold_w, list(holdout))
            seen_m = ~hold_m

            def aacc(pred, m):
                if int(m.sum()) == 0:
                    return float("nan")
                return float((pred[m] == gold_a[m]).mean())

            row = {
                "seed": seed,
                "world": world,
                "addr_acc_seen": aacc(pred_a, seen_m),
                "addr_acc_unseen": aacc(pred_a, hold_m),
                "addr_acc_seen_identity": aacc(pred_a_cur, seen_m),
                "tok_teacher_seen": split_acc(tok_tf, gold_w, holdout)["acc_seen"],
                "tok_pipe_seen": split_acc(tok_pipe, gold_w, holdout)["acc_seen"],
                "tok_pipe_unseen": split_acc(tok_pipe, gold_w, holdout)["acc_unseen"],
                "compose_mse": float(((hat_np - ev_next.reshape(-1, d)) ** 2).mean()),
            }
            print(
                f"  {world}: addr_seen={row['addr_acc_seen']:.3f} "
                f"(id={row['addr_acc_seen_identity']:.3f}) "
                f"pipe={row['tok_pipe_seen']:.3f}",
                flush=True,
            )
            runs.append(row)

    def mean(world, key):
        xs = [float(r[key]) for r in runs if r["world"] == world and r.get(key) == r.get(key)]
        return float(np.mean(xs)) if xs else float("nan")

    wa = mean("wiki", "addr_acc_seen")
    wi = mean("wiki", "addr_acc_seen_identity")
    l1a = loop1.get("wiki_addr_seen", float("nan"))
    beats_id = wa >= wi + 0.02
    beats_l1 = wa == wa and l1a == l1a and wa >= l1a + 0.02
    verd = {
        "loop": 2,
        "overall": (
            "N2_COMPOSE_BEATS_L1"
            if beats_l1
            else "N2_BEATS_IDENTITY"
            if beats_id
            else "N2_NO_GAIN"
        ),
        "from_loop1": loop1,
        "wiki_addr_seen": wa,
        "wiki_addr_identity": wi,
        "wiki_tok_pipe_seen": mean("wiki", "tok_pipe_seen"),
        "wiki_tok_pipe_unseen": mean("wiki", "tok_pipe_unseen"),
        "det_addr_seen": mean("det_nn", "addr_acc_seen"),
        "next": (
            "Loop3: drawer-restricted token softmax (only tokens in predicted address); "
            "probe mass on unused addresses for embedding-invent n+1"
        ),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(
            {
                "title": "N+1 loop2 next-compose residual",
                "verdict": verd,
                "runs": runs,
                "config": vars(args) | {"device": str(device)},
                "elapsed": time.time() - t0,
            },
            indent=2,
            default=str,
        )
    )
    print("\n=== N+1 LOOP2 ===")
    print(json.dumps(verd, indent=2))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
