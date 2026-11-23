#!/usr/bin/env python3
"""
Loop 3 — Compose-as-canonical embedding (seamless shared space).

Applies Loop1–2: spawn/invent work when the emb *is* the lattice point.
Here every vocab token is quantized to compose(encode(e));
invented unused addresses are appended as new embeddings.
Encoder = joint assign; Decoder conditioning = compose vector (identity g).
Measure emb↔idea↔emb for real+invented in ONE table.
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
from experiment_emb_idea_emb_loop1 import cos_row, encode_joint
from experiment_idea_g_joint_decoder import AttnDecoder
from experiment_idea_pipeline_seen_unseen import split_acc
from experiment_phase1_real_emb import choose_type_holdout, load_glove
from experiment_phase2_text import build_vocab_glove, read_wikitext, tokens_to_windows
from ideas.codebook import IdeaPositionCodebook


def main() -> None:
    ap = argparse.ArgumentParser()
    root = Path(__file__).resolve().parents[1]
    ap.add_argument("--glove", default=str(root / "data" / "glove" / "glove.6B.50d.txt"))
    ap.add_argument("--wikitext-dir", default=str(root / "data" / "wikitext-2-raw"))
    ap.add_argument("--max-vocab", type=int, default=1000)
    ap.add_argument("--glove-max", type=int, default=40000)
    ap.add_argument("--min-freq", type=int, default=5)
    ap.add_argument("--seq-len", type=int, default=32)
    ap.add_argument("--max-windows", type=int, default=1500)
    ap.add_argument("--stride", type=int, default=16)
    ap.add_argument("--holdout-frac", type=float, default=0.05)
    ap.add_argument("--n-seeds", type=int, default=2)
    ap.add_argument("--max-epochs", type=int, default=10)
    ap.add_argument("--fixed-cs", default="256,16")
    ap.add_argument("--n-invent", type=int, default=40)
    ap.add_argument(
        "--out",
        default=str(root / "public" / "data" / "experiment_emb_idea_emb_loop3.json"),
    )
    args = ap.parse_args()
    print("LOOP3 compose-as-canonical + invent batch", flush=True)
    t0 = time.time()
    ni, ns = map(int, args.fixed_cs.split(","))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    g_words, g_emb = load_glove(Path(args.glove), args.glove_max)
    wt = Path(args.wikitext_dir)
    train_toks = read_wikitext(wt / "wiki.train.raw")
    valid_toks = (
        read_wikitext(wt / "wiki.valid.raw") if (wt / "wiki.valid.raw").exists() else []
    )
    words, emb_raw, stoi = build_vocab_glove(
        train_toks, g_words, g_emb, args.max_vocab, args.min_freq
    )

    p2 = root / "public" / "data" / "experiment_emb_idea_emb_loop2.json"
    loop2 = json.loads(p2.read_text())["verdict"] if p2.exists() else {}

    runs = []
    for seed in range(args.n_seeds):
        rng = np.random.default_rng(seed + 7)
        holdout = choose_type_holdout(len(words), args.holdout_frac, seed)
        cb = IdeaPositionCodebook(ni, ns).fit(emb_raw, seed=seed, peel="auto")
        assert cb.mu is not None and cb.sigma is not None
        mu, sigma = cb.mu, cb.sigma
        enc = cb.encode(emb_raw)
        # canonical emb = compose
        emb = enc.embedding.astype(np.float32)
        addr = enc.cluster * cb.n_slots + enc.slot

        used = set(zip(enc.cluster.tolist(), enc.slot.tolist()))
        unused = [(c, s) for c in range(len(mu)) for s in range(len(sigma)) if (c, s) not in used]
        rng.shuffle(unused)
        unused = unused[: args.n_invent]
        invented = np.stack([mu[c] + sigma[s] for c, s in unused]).astype(np.float32)
        inv_addr = np.array([c * cb.n_slots + s for c, s in unused], dtype=np.int64)

        # unified table
        table = np.concatenate([emb, invented], axis=0)
        n_real = len(emb)

        # --- emb→idea→emb on real (compose canonical; many-to-one) ---
        c, s, comp = encode_joint(emb, mu, sigma)
        real_cos = float(cos_row(emb, comp).mean())
        pred = l2_nn_ids(comp, table)
        # Exact token self-hit is WRONG under many-to-one; require same address
        # (or invented unique id). For real rows, map pred→addr via table side.
        real_addr = addr
        pred_addr = np.empty(len(pred), dtype=np.int64)
        real_m = pred < n_real
        pred_addr[real_m] = addr[pred[real_m]]
        pred_addr[~real_m] = inv_addr[pred[~real_m] - n_real]
        real_addr_hit = float((pred_addr == real_addr).mean())
        real_tok_hit = float((pred == np.arange(n_real)).mean())

        # --- invented (unique unused addresses → should exact-hit) ---
        ci, si, compi = encode_joint(invented, mu, sigma)
        inv_cos = float(cos_row(invented, compi).mean())
        pred_i = l2_nn_ids(compi, table)
        inv_ids = np.arange(n_real, n_real + len(invented))
        inv_hit = float((pred_i == inv_ids).mean())

        # --- decoder: condition on compose (canonical), teacher idea from target ---
        wiki, _ = tokens_to_windows(
            train_toks + valid_toks,
            stoi,
            args.seq_len,
            args.stride,
            args.max_windows,
            seed=seed + 21,
        )
        tr, ev = split_windows(wiki, 0.7, seed + 3)

        def pack(tok: np.ndarray):
            # context uses canonical emb
            ctx = emb[tok[:, :-1]]
            tgt = tok[:, 1:]
            idea_vec = emb[tgt]  # compose of gold target (canonical)
            return ctx.astype(np.float32), idea_vec.astype(np.float32), tgt.astype(np.int64)

        tr_ctx, tr_idea, tr_tgt = pack(tr)
        ev_ctx, ev_idea, ev_tgt = pack(ev)

        d = emb.shape[1]
        n_heads = 2 if d % 2 == 0 else 1
        dec = AttnDecoder(n_real, d, n_heads=n_heads, n_layers=2).to(device)
        # note: decoder vocab = real only; invent is translation test not LM invent
        opt = torch.optim.AdamW(dec.parameters(), lr=2e-3)
        loader = DataLoader(
            TensorDataset(torch.tensor(tr_ctx), torch.tensor(tr_idea), torch.tensor(tr_tgt)),
            batch_size=min(32, len(tr)),
            shuffle=True,
        )
        dec.train()
        for _ in range(args.max_epochs):
            for ctx, idea, tgt in loader:
                ctx, idea, tgt = ctx.to(device), idea.to(device), tgt.to(device)
                logits = dec(ctx, idea)
                flat_l = logits.reshape(-1, n_real)
                flat_t = tgt.reshape(-1)
                allowed = ~torch.isin(
                    flat_t, torch.tensor(list(holdout), device=device, dtype=flat_t.dtype)
                )
                loss = (
                    F.cross_entropy(flat_l[allowed], flat_t[allowed])
                    if allowed.any()
                    else flat_l.sum() * 0.0
                )
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
        dec.eval()
        with torch.no_grad():
            pred_t = (
                dec(
                    torch.tensor(ev_ctx, device=device),
                    torch.tensor(ev_idea, device=device),
                )
                .argmax(-1)
                .cpu()
                .numpy()
                .reshape(-1)
            )
        dec_m = split_acc(pred_t, ev_tgt.reshape(-1), holdout)

        # Seamless probe: feed invented compose as "idea" conditioning — decoder
        # should still run (distribution over real tokens); measure entropy not invent.
        with torch.no_grad():
            # take one step contexts from eval, replace idea with invented vectors
            B = min(64, len(ev_ctx))
            ctx = torch.tensor(ev_ctx[:B], device=device)
            # broadcast first invent vec
            idea = torch.tensor(invented[:1], device=device).expand(B, ev_ctx.shape[1], d)
            logits = dec(ctx, idea)
            probs = F.softmax(logits[:, -1], dim=-1)
            ent = float((-(probs * (probs + 1e-8).log()).sum(-1).mean()).cpu())

        row = {
            "seed": seed,
            "real_quant_cos": real_cos,
            "real_addr_nn_hit": real_addr_hit,
            "real_token_nn_hit": real_tok_hit,
            "invent_recon_cos": inv_cos,
            "invent_self_nn_hit": inv_hit,
            "decoder_seen": dec_m["acc_seen"],
            "decoder_unseen": dec_m["acc_unseen"],
            "invent_condition_entropy": ent,
            "n_invent": float(len(invented)),
            "n_unused_pool": float(len(unused)),
        }
        print(
            f"seed {seed}: real_addr_hit={real_addr_hit:.3f} "
            f"real_tok_hit={real_tok_hit:.3f} invent_hit={inv_hit:.3f} "
            f"dec_seen={dec_m['acc_seen']:.3f} dec_un={dec_m['acc_unseen']:.3f}",
            flush=True,
        )
        runs.append(row)

    def m(k: str) -> float:
        return float(np.mean([r[k] for r in runs]))

    translate_ok = m("real_addr_nn_hit") >= 0.95 and m("invent_self_nn_hit") >= 0.95
    dec_ok = m("decoder_seen") >= 0.5
    overall = (
        "LOOP3_SEAMLESS_BRIDGE"
        if translate_ok and dec_ok
        else "LOOP3_TRANSLATE_OK_DECODER_WEAK"
        if translate_ok
        else "LOOP3_PARTIAL"
    )
    verd = {
        "loop": 3,
        "overall": overall,
        "from_loop2": loop2,
        "real_addr_nn_hit": m("real_addr_nn_hit"),
        "real_token_nn_hit": m("real_token_nn_hit"),
        "invent_self_nn_hit": m("invent_self_nn_hit"),
        "decoder_seen": m("decoder_seen"),
        "decoder_unseen": m("decoder_unseen"),
        "theory": (
            "Canonical emb := lattice compose. Real tokens: many-to-one → score "
            "address hit not token id. Invented unused (c,s): unique → exact NN hit. "
            "Decoder consumes compose (Friday). Embedding invent = allocate address; "
            "token invent still needs decoder targets."
        ),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(
            {
                "title": "Loop3 compose-as-canonical seamless bridge",
                "verdict": verd,
                "runs": runs,
                "config": vars(args) | {"device": str(device)},
                "elapsed": time.time() - t0,
            },
            indent=2,
            default=str,
        )
    )
    print("\n=== LOOP3 VERDICT ===")
    print(json.dumps(verd, indent=2))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
