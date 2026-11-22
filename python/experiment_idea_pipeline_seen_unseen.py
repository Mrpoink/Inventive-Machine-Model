#!/usr/bin/env python3
"""
Architecture ablation: Encoder (token→idea) + middle (next-idea) + decoder (token|idea,ctx).

Every decode metric is split SEEN vs UNSEEN (type holdout tokens).
Encoder is translation-only (no NTP). Middle/decoder are sequence models.

See PHASE_IDEA_PIPELINE.md and ENCODER_CONTRACT.md.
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
from experiment_phase1_real_emb import (
    build_sequences,
    choose_type_holdout,
    load_glove,
)
from experiment_phase2_text import build_vocab_glove, read_wikitext, tokens_to_windows
from ideas.pca_maps import build_mapper
from statsutil import mean_ci_95


class NextIdeaGRU(nn.Module):
    """Middle: idea-id sequence → next idea logits."""

    def __init__(self, n_ideas: int, dim: int = 64, hidden: int = 128):
        super().__init__()
        self.emb = nn.Embedding(n_ideas, dim)
        self.gru = nn.GRU(dim, hidden, batch_first=True)
        self.out = nn.Linear(hidden, n_ideas)

    def forward(self, idea_ids: torch.Tensor) -> torch.Tensor:
        # idea_ids (B, T)
        x = self.emb(idea_ids)
        y, _ = self.gru(x)
        return self.out(y)  # (B, T, n_ideas)


class TokenGivenIdeaDecoder(nn.Module):
    """Decoder: context token emb + idea emb → vocab logits (generative, LM-style)."""

    def __init__(self, n_vocab: int, n_ideas: int, emb_dim: int, hidden: int = 128):
        super().__init__()
        self.idea_emb = nn.Embedding(n_ideas, emb_dim)
        self.ctx = nn.GRU(emb_dim, hidden, batch_first=True)
        self.fuse = nn.Sequential(
            nn.Linear(hidden + emb_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, n_vocab),
        )

    def forward(
        self, tok_emb_ctx: torch.Tensor, idea_ids: torch.Tensor
    ) -> torch.Tensor:
        # tok_emb_ctx (B, T, D) context up through t; idea_ids (B, T) idea for step t+1 target align
        y, _ = self.ctx(tok_emb_ctx)
        ie = self.idea_emb(idea_ids)
        return self.fuse(torch.cat([y, ie], dim=-1))


def token_to_idea_ids(mapper, emb: np.ndarray) -> np.ndarray:
    enc = mapper.encode(emb.astype(np.float32))
    # idea = cabinet id (many tokens per idea); keep slot for diagnostics
    return enc.cluster.astype(np.int64), enc.slot.astype(np.int64)


def build_idea_seq(token_seq: np.ndarray, tok2idea: np.ndarray) -> np.ndarray:
    return tok2idea[token_seq]


def masked_ce(
    logits: torch.Tensor, target: torch.Tensor, allowed: torch.Tensor
) -> torch.Tensor:
    """logits (N,C), target (N,), allowed (N,) bool."""
    if allowed.sum() == 0:
        return logits.sum() * 0.0
    return F.cross_entropy(logits[allowed], target[allowed])


def split_acc(
    pred: np.ndarray, gold: np.ndarray, holdout: set[int]
) -> dict[str, float]:
    hold_m = np.isin(gold, list(holdout))
    seen_m = ~hold_m

    def acc(m: np.ndarray) -> float:
        if int(m.sum()) == 0:
            return float("nan")
        return float((pred[m] == gold[m]).mean())

    return {
        "acc_seen": acc(seen_m),
        "acc_unseen": acc(hold_m),
        "acc_all": float((pred == gold).mean()) if len(gold) else float("nan"),
        "n_seen": float(seen_m.sum()),
        "n_unseen": float(hold_m.sum()),
    }


def run_seed(
    emb: np.ndarray,
    words: list[str],
    holdout: set[int],
    det_seq: np.ndarray,
    wiki_seq: np.ndarray,
    mapper_name: str,
    n_ideas: int,
    n_slots: int,
    pca_dim: int,
    device: torch.device,
    epochs: int,
    seed: int,
    train_frac: float,
    idea_ctx: int,
) -> dict:
    mapper = build_mapper(mapper_name, n_ideas, n_slots, pca_dim=pca_dim)
    mapper.fit(emb, seed=seed)
    tok2idea, tok2slot = token_to_idea_ids(mapper, emb)
    n_idea = int(tok2idea.max()) + 1

    # --- Encoder gates (translation only) ---
    if hasattr(mapper, "inner") or mapper_name.startswith("pca") or True:
        # stage2 expects IdeaPositionCodebook-like; for pca_kmeans use emb roundtrip via encode
        enc = mapper.encode(emb)
        composed = enc.embedding
        c = composed / (np.linalg.norm(composed, axis=1, keepdims=True) + 1e-8)
        e = emb / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-8)
        nn_ids = (c @ e.T).argmax(axis=1)
        e1 = float((nn_ids == np.arange(len(emb))).mean())
        cov = float(len(np.unique(enc.cluster * n_slots + enc.slot)) / len(emb))
    enc_metrics = {
        "E1_roundtrip": e1,
        "E2_coverage": cov,
        "n_ideas_used": float(len(np.unique(tok2idea))),
        "mean_tokens_per_idea": float(len(emb) / max(len(np.unique(tok2idea)), 1)),
    }

    results = {"encoder": enc_metrics, "worlds": {}}

    for world, seq in (("det_nn", det_seq), ("wiki", wiki_seq)):
        tr, ev = split_windows(seq, train_frac, seed + 11)
        # ideas
        tr_i = build_idea_seq(tr, tok2idea)
        ev_i = build_idea_seq(ev, tok2idea)

        # flatten teacher-forced next prediction positions
        # use full prefix in GRU; train on all timesteps t predicting t+1
        def pack(tok: np.ndarray, idea: np.ndarray):
            # inputs: tok[:, :-1] emb, idea targets idea[:, 1:], token targets tok[:, 1:]
            # idea input to decoder for target step = idea[:, 1:] (teacher)
            # middle input idea[:, :-1] predicts idea[:, 1:]
            return (
                emb[tok[:, :-1]].astype(np.float32),
                idea[:, :-1].astype(np.int64),
                idea[:, 1:].astype(np.int64),
                tok[:, 1:].astype(np.int64),
            )

        tr_ctx, tr_i_in, tr_i_tgt, tr_w_tgt = pack(tr, tr_i)
        ev_ctx, ev_i_in, ev_i_tgt, ev_w_tgt = pack(ev, ev_i)

        middle = NextIdeaGRU(n_idea, dim=64, hidden=128).to(device)
        decoder = TokenGivenIdeaDecoder(
            len(words), n_idea, emb.shape[1], hidden=128
        ).to(device)
        opt = torch.optim.AdamW(
            list(middle.parameters()) + list(decoder.parameters()),
            lr=2e-3,
            weight_decay=1e-4,
        )

        # train tensors flat batches by window
        B = tr_ctx.shape[0]
        xt = torch.tensor(tr_ctx)
        ii = torch.tensor(tr_i_in)
        it = torch.tensor(tr_i_tgt)
        wt = torch.tensor(tr_w_tgt)
        loader = DataLoader(
            TensorDataset(xt, ii, it, wt), batch_size=min(64, max(1, B)), shuffle=True
        )

        middle.train()
        decoder.train()
        for _ in range(epochs):
            for ctx, i_in, i_tgt, w_tgt in loader:
                ctx = ctx.to(device)
                i_in = i_in.to(device)
                i_tgt = i_tgt.to(device)
                w_tgt = w_tgt.to(device)
                idea_logits = middle(i_in)  # (B,T,I)
                # decoder uses teacher idea ids for next step
                tok_logits = decoder(ctx, i_tgt)

                # flatten
                il = idea_logits.reshape(-1, n_idea)
                itf = i_tgt.reshape(-1)
                tl = tok_logits.reshape(-1, len(words))
                wtf = w_tgt.reshape(-1)
                # mask holdout token targets for BOTH losses (unseen tokens)
                allowed = ~torch.isin(
                    wtf, torch.tensor(list(holdout), device=device, dtype=wtf.dtype)
                )
                loss = masked_ce(il, itf, allowed) + masked_ce(tl, wtf, allowed)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(
                    list(middle.parameters()) + list(decoder.parameters()), 1.0
                )
                opt.step()

        # eval
        middle.eval()
        decoder.eval()
        with torch.no_grad():
            ctx = torch.tensor(ev_ctx, device=device)
            i_in = torch.tensor(ev_i_in, device=device)
            i_tgt = torch.tensor(ev_i_tgt, device=device)
            idea_logits = middle(i_in)
            pred_idea = idea_logits.argmax(-1).cpu().numpy().reshape(-1)
            gold_idea = ev_i_tgt.reshape(-1)
            gold_tok = ev_w_tgt.reshape(-1)

            # teacher-forced idea → token
            tok_tf = decoder(ctx, i_tgt).argmax(-1).cpu().numpy().reshape(-1)
            # predicted idea → token (pipeline)
            pred_idea_b = idea_logits.argmax(-1)
            tok_pipe = decoder(ctx, pred_idea_b).argmax(-1).cpu().numpy().reshape(-1)

        # idea accuracy split by whether gold *token* is seen/unseen
        def idea_split(pred_i, gold_i, gold_w):
            hold_m = np.isin(gold_w, list(holdout))
            seen_m = ~hold_m

            def acc(m):
                if int(m.sum()) == 0:
                    return float("nan")
                return float((pred_i[m] == gold_i[m]).mean())

            return {"idea_acc_seen": acc(seen_m), "idea_acc_unseen": acc(hold_m)}

        world_row = {
            "teacher_token": split_acc(tok_tf, gold_tok, holdout),
            "pipeline_token": split_acc(tok_pipe, gold_tok, holdout),
            "next_idea": idea_split(pred_idea, gold_idea, gold_tok),
            "chance_token": 1.0 / len(words),
            "chance_idea": 1.0 / n_idea,
        }
        results["worlds"][world] = world_row
        print(
            f"  {world}: enc E1={e1:.3f} | "
            f"tok_tf seen={world_row['teacher_token']['acc_seen']:.3f} "
            f"unseen={world_row['teacher_token']['acc_unseen']:.3f} | "
            f"tok_pipe seen={world_row['pipeline_token']['acc_seen']:.3f} "
            f"unseen={world_row['pipeline_token']['acc_unseen']:.3f} | "
            f"idea seen={world_row['next_idea']['idea_acc_seen']:.3f} "
            f"unseen={world_row['next_idea']['idea_acc_unseen']:.3f}",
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
    ap.add_argument("--n-det-seq", type=int, default=1500)
    ap.add_argument("--max-windows", type=int, default=2500)
    ap.add_argument("--stride", type=int, default=16)
    ap.add_argument("--holdout-frac", type=float, default=0.05)
    ap.add_argument("--n-seeds", type=int, default=2)
    ap.add_argument("--max-epochs", type=int, default=20)
    ap.add_argument("--train-frac", type=float, default=0.7)
    ap.add_argument("--mapper", default="pca_kmeans")
    ap.add_argument("--fixed-cs", default="64,8")
    ap.add_argument("--pca-dim", type=int, default=16)
    ap.add_argument("--idea-ctx", type=int, default=32, help="unused placeholder; GRU uses full prefix")
    ap.add_argument(
        "--out",
        default=str(root / "public" / "data" / "experiment_idea_pipeline_seen_unseen.json"),
    )
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"IDEA PIPELINE seen/unseen device={device}", flush=True)
    t0 = time.time()
    a, b = args.fixed_cs.split(",")
    n_ideas, n_slots = int(a), int(b)

    g_words, g_emb = load_glove(Path(args.glove), args.glove_max)
    wt = Path(args.wikitext_dir)
    train_toks = read_wikitext(wt / "wiki.train.raw")
    valid_toks = (
        read_wikitext(wt / "wiki.valid.raw") if (wt / "wiki.valid.raw").exists() else []
    )
    words, emb, stoi = build_vocab_glove(
        train_toks, g_words, g_emb, args.max_vocab, args.min_freq
    )
    print(f"vocab={len(words)} ideas={n_ideas} slots={n_slots}", flush=True)

    runs = []
    for seed in range(args.n_seeds):
        holdout = choose_type_holdout(len(words), args.holdout_frac, seed)
        det_seq, _ = build_sequences(emb, args.n_det_seq, args.seq_len, seed + 7, "det_nn")
        wiki_seq, wmeta = tokens_to_windows(
            train_toks + valid_toks,
            stoi,
            args.seq_len,
            args.stride,
            args.max_windows,
            seed=seed + 21,
        )
        print(f"seed {seed} holdout={len(holdout)} wiki_bi={wmeta['bigram_acc']:.3f}", flush=True)
        row = run_seed(
            emb,
            words,
            holdout,
            det_seq,
            wiki_seq,
            args.mapper,
            n_ideas,
            n_slots,
            args.pca_dim,
            device,
            args.max_epochs,
            seed,
            args.train_frac,
            args.idea_ctx,
        )
        row["seed"] = seed
        runs.append(row)

    # summarize wiki teacher/pipeline seen vs unseen
    def collect(path):
        vals = []
        for r in runs:
            cur = r
            for p in path:
                cur = cur[p]
            if cur == cur:
                vals.append(float(cur))
        return mean_ci_95(vals) if vals else {"mean": float("nan")}

    summary = {
        "wiki_teacher_seen": collect(["worlds", "wiki", "teacher_token", "acc_seen"]),
        "wiki_teacher_unseen": collect(["worlds", "wiki", "teacher_token", "acc_unseen"]),
        "wiki_pipeline_seen": collect(["worlds", "wiki", "pipeline_token", "acc_seen"]),
        "wiki_pipeline_unseen": collect(["worlds", "wiki", "pipeline_token", "acc_unseen"]),
        "wiki_idea_seen": collect(["worlds", "wiki", "next_idea", "idea_acc_seen"]),
        "wiki_idea_unseen": collect(["worlds", "wiki", "next_idea", "idea_acc_unseen"]),
        "det_teacher_seen": collect(["worlds", "det_nn", "teacher_token", "acc_seen"]),
        "E1_roundtrip": collect(["encoder", "E1_roundtrip"]),
    }

    ts = summary["wiki_teacher_seen"]["mean"]
    tu = summary["wiki_teacher_unseen"]["mean"]
    ps = summary["wiki_pipeline_seen"]["mean"]
    e1 = summary["E1_roundtrip"]["mean"]

    seen_ok = bool(ts == ts and ts >= 0.15)  # modest bar for tiny model
    enc_ok = bool(e1 == e1 and e1 >= 0.5)
    if not enc_ok:
        overall = "PIPELINE_ENCODER_WEAK"
    elif not seen_ok:
        overall = "PIPELINE_SEEN_FAIL"
    elif tu == tu and tu >= 0.05:
        overall = "PIPELINE_UNSEEN_SIGNAL"
    else:
        overall = "PIPELINE_SEEN_ONLY"

    verd = {
        "overall": overall,
        "checks": {
            "encoder_E1_ge_0.5": enc_ok,
            "wiki_teacher_seen_ge_0.15": seen_ok,
            "wiki_teacher_unseen_ge_0.05": bool(tu == tu and tu >= 0.05),
        },
        "summary_means": {k: summary[k]["mean"] for k in summary},
    }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(
            {
                "title": "Idea pipeline: next-idea + token|idea decode (seen vs unseen)",
                "config": vars(args) | {"device": str(device)},
                "verdict": verd,
                "summary": summary,
                "runs": runs,
                "elapsed_seconds": time.time() - t0,
                "notes": {
                    "idea_token_rate": "1:1 (one idea id per token position)",
                    "generative": "yes — autoregressive GRU decoder conditioned on idea id",
                    "holdout": "masked from train CE for idea+token; eval reports seen vs unseen",
                },
            },
            indent=2,
            default=str,
        )
    )
    print("\n=== VERDICT ===")
    print(json.dumps(verd, indent=2))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
