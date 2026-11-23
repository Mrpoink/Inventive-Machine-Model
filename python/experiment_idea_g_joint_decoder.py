#!/usr/bin/env python3
"""
Joint g: idea compose → decoder conditioning space, vs free idea Embedding.

Encoder = frozen peel lattice (translation). Teacher idea = encode(gold).
Decoder = attention over token context + condition on g(idea).
Variants: free_emb | compose_raw | g_linear | g_mlp
Always report token acc_seen / acc_unseen (holdout masked in train).

Suggestion lineage: Friday → joint deterministic g into token-emb subspace.
See PHASE_IDEA_G_JOINT.md.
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
from experiment_idea_pipeline_seen_unseen import split_acc
from experiment_phase1_real_emb import (
    build_sequences,
    choose_type_holdout,
    load_glove,
)
from experiment_phase2_text import build_vocab_glove, read_wikitext, tokens_to_windows
from ideas.pca_maps import build_mapper
from statsutil import mean_ci_95

VARIANTS = ["free_emb", "compose_raw", "g_linear", "g_mlp"]


class AttnDecoder(nn.Module):
    """Causal-ish attention over context token embs; condition on idea vector."""

    def __init__(self, n_vocab: int, d_model: int, n_heads: int = 4, n_layers: int = 2):
        super().__init__()
        self.tok_proj = nn.Linear(d_model, d_model)
        self.idea_proj = nn.Linear(d_model, d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 4,
            batch_first=True,
            activation="gelu",
            norm_first=True,
        )
        self.enc = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.out = nn.Linear(d_model, n_vocab)

    def forward(self, tok_emb: torch.Tensor, idea_vec: torch.Tensor) -> torch.Tensor:
        # tok_emb (B,T,D), idea_vec (B,T,D) aligned to predict next at each t
        x = self.tok_proj(tok_emb) + self.idea_proj(idea_vec)
        t = x.size(1)
        # causal mask
        mask = torch.triu(torch.ones(t, t, device=x.device, dtype=torch.bool), diagonal=1)
        h = self.enc(x, mask=mask)
        return self.out(h)


class IdeaConditioner(nn.Module):
    """g: maps idea representation → decoder conditioning vector (D)."""

    def __init__(self, variant: str, n_ideas: int, d: int):
        super().__init__()
        self.variant = variant
        self.n_ideas = n_ideas
        self.d = d
        if variant == "free_emb":
            self.emb = nn.Embedding(n_ideas, d)
            nn.init.normal_(self.emb.weight, std=0.02)
            self.g: nn.Module | None = None
        elif variant == "compose_raw":
            self.emb = None
            self.g = None  # identity
        elif variant == "g_linear":
            self.emb = None
            self.g = nn.Linear(d, d, bias=True)
        elif variant == "g_mlp":
            self.emb = None
            self.g = nn.Sequential(
                nn.Linear(d, d * 2),
                nn.GELU(),
                nn.Linear(d * 2, d),
            )
        else:
            raise ValueError(variant)

    def forward(
        self, idea_ids: torch.Tensor, compose_vec: torch.Tensor
    ) -> torch.Tensor:
        if self.variant == "free_emb":
            assert self.emb is not None
            return self.emb(idea_ids)
        if self.variant == "compose_raw":
            return compose_vec
        assert self.g is not None
        return self.g(compose_vec)


def build_compose_table(mapper, n_ideas: int, n_slots: int) -> np.ndarray:
    """(n_ideas * n_slots, D) catalog row = compose(c,s)."""
    return mapper.composed_catalog().astype(np.float32)


def run_variant(
    variant: str,
    emb: np.ndarray,
    tok2idea: np.ndarray,
    tok2slot: np.ndarray,
    catalog: np.ndarray,
    n_ideas: int,
    n_slots: int,
    seq: np.ndarray,
    holdout: set[int],
    device: torch.device,
    epochs: int,
    seed: int,
    train_frac: float,
    n_heads: int,
    n_layers: int,
) -> dict[str, float]:
    torch.manual_seed(seed)
    tr, ev = split_windows(seq, train_frac, seed + 19)
    d = emb.shape[1]

    def pack(tok: np.ndarray):
        # context emb at positions 0..T-2; target token 1..T-1
        # teacher idea/slot from gold target token
        ctx = emb[tok[:, :-1]].astype(np.float32)
        tgt = tok[:, 1:].astype(np.int64)
        idea = tok2idea[tgt]
        slot = tok2slot[tgt]
        addr = idea * n_slots + slot
        comp = catalog[addr]
        return ctx, idea, comp, tgt

    tr_ctx, tr_idea, tr_comp, tr_tgt = pack(tr)
    ev_ctx, ev_idea, ev_comp, ev_tgt = pack(ev)

    cond = IdeaConditioner(variant, n_ideas, d).to(device)
    dec = AttnDecoder(emb.shape[0], d, n_heads=n_heads, n_layers=n_layers).to(device)
    params = list(dec.parameters()) + list(cond.parameters())
    opt = torch.optim.AdamW(params, lr=2e-3, weight_decay=1e-4)

    ds = TensorDataset(
        torch.tensor(tr_ctx),
        torch.tensor(tr_idea),
        torch.tensor(tr_comp),
        torch.tensor(tr_tgt),
    )
    loader = DataLoader(ds, batch_size=min(32, max(1, len(tr))), shuffle=True)

    cond.train()
    dec.train()
    for _ in range(epochs):
        for ctx, idea, comp, tgt in loader:
            ctx = ctx.to(device)
            idea = idea.to(device)
            comp = comp.to(device)
            tgt = tgt.to(device)
            ivec = cond(idea, comp)
            logits = dec(ctx, ivec)
            flat_l = logits.reshape(-1, emb.shape[0])
            flat_t = tgt.reshape(-1)
            allowed = ~torch.isin(
                flat_t, torch.tensor(list(holdout), device=device, dtype=flat_t.dtype)
            )
            if allowed.any():
                loss = F.cross_entropy(flat_l[allowed], flat_t[allowed])
            else:
                loss = flat_l.sum() * 0.0
            # light pull of g(compose) toward gold token emb (joint geometry)
            if variant in ("g_linear", "g_mlp", "compose_raw"):
                gold_e = torch.tensor(emb, device=device)[flat_t]
                ivec_f = ivec.reshape(-1, d)
                if allowed.any():
                    loss = loss + 0.1 * F.mse_loss(ivec_f[allowed], gold_e[allowed])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()

    cond.eval()
    dec.eval()
    with torch.no_grad():
        ctx = torch.tensor(ev_ctx, device=device)
        idea = torch.tensor(ev_idea, device=device)
        comp = torch.tensor(ev_comp, device=device)
        ivec = cond(idea, comp)
        pred = dec(ctx, ivec).argmax(-1).cpu().numpy().reshape(-1)
        gold = ev_tgt.reshape(-1)

    metrics = split_acc(pred, gold, holdout)
    metrics["variant"] = variant  # type: ignore
    metrics["chance"] = 1.0 / emb.shape[0]
    # idea-conditioning injectivity proxy: distinct ideas → distinct g vectors (train catalog sample)
    with torch.no_grad():
        # one vector per idea: mean compose over slots used, or slot 0
        ids = torch.arange(min(n_ideas, 256), device=device)
        # use catalog row idea*n_slots + 0
        addrs = ids.cpu().numpy() * n_slots
        addrs = np.clip(addrs, 0, len(catalog) - 1)
        cv = torch.tensor(catalog[addrs], device=device)
        gv = cond(ids, cv).cpu().numpy()
        # pairwise uniqueness
        uniq = len({tuple(np.round(v, 5)) for v in gv})
        metrics["g_unique_frac"] = float(uniq / max(len(gv), 1))
    return metrics


def main() -> None:
    ap = argparse.ArgumentParser()
    root = Path(__file__).resolve().parents[1]
    ap.add_argument("--glove", default=str(root / "data" / "glove" / "glove.6B.50d.txt"))
    ap.add_argument("--wikitext-dir", default=str(root / "data" / "wikitext-2-raw"))
    ap.add_argument("--max-vocab", type=int, default=1000)
    ap.add_argument("--glove-max", type=int, default=40000)
    ap.add_argument("--min-freq", type=int, default=5)
    ap.add_argument("--seq-len", type=int, default=32)
    ap.add_argument("--n-det-seq", type=int, default=1200)
    ap.add_argument("--max-windows", type=int, default=2500)
    ap.add_argument("--stride", type=int, default=16)
    ap.add_argument("--holdout-frac", type=float, default=0.05)
    ap.add_argument("--n-seeds", type=int, default=2)
    ap.add_argument("--max-epochs", type=int, default=15)
    ap.add_argument("--train-frac", type=float, default=0.7)
    ap.add_argument("--fixed-cs", default="256,16")
    ap.add_argument("--n-heads", type=int, default=2)
    ap.add_argument("--n-layers", type=int, default=2)
    ap.add_argument("--variants", nargs="+", default=VARIANTS)
    ap.add_argument(
        "--out",
        default=str(root / "public" / "data" / "experiment_idea_g_joint_decoder.json"),
    )
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # GloVe dim 50 — n_heads must divide d_model; project issue: use d=50, heads in {1,2,5,10}
    if 50 % args.n_heads != 0:
        args.n_heads = 2 if 50 % 2 == 0 else 1
    print(f"IDEA g-JOINT device={device} variants={args.variants} heads={args.n_heads}", flush=True)
    t0 = time.time()
    n_ideas, n_slots = map(int, args.fixed_cs.split(","))

    g_words, g_emb = load_glove(Path(args.glove), args.glove_max)
    wt = Path(args.wikitext_dir)
    train_toks = read_wikitext(wt / "wiki.train.raw")
    valid_toks = (
        read_wikitext(wt / "wiki.valid.raw") if (wt / "wiki.valid.raw").exists() else []
    )
    words, emb, stoi = build_vocab_glove(
        train_toks, g_words, g_emb, args.max_vocab, args.min_freq
    )
    print(f"vocab={len(words)} lattice={n_ideas}x{n_slots}", flush=True)

    all_runs = []
    for seed in range(args.n_seeds):
        holdout = choose_type_holdout(len(words), args.holdout_frac, seed)
        mapper = build_mapper("peel_kmeans", n_ideas, n_slots)
        mapper.fit(emb, seed=seed)
        enc = mapper.encode(emb)
        tok2idea = enc.cluster.astype(np.int64)
        tok2slot = enc.slot.astype(np.int64)
        n_ideas = int(mapper.n_ideas)
        n_slots = int(mapper.n_slots)
        catalog = build_compose_table(mapper, n_ideas, n_slots)

        det_seq, _ = build_sequences(emb, args.n_det_seq, args.seq_len, seed + 7, "det_nn")
        wiki_seq, wmeta = tokens_to_windows(
            train_toks + valid_toks,
            stoi,
            args.seq_len,
            args.stride,
            args.max_windows,
            seed=seed + 21,
        )
        print(
            f"seed {seed} holdout={len(holdout)} wiki_bi={wmeta['bigram_acc']:.3f} "
            f"E3hint_cov={len(np.unique(tok2idea*n_slots+tok2slot))}",
            flush=True,
        )

        for world, seq in (("det_nn", det_seq), ("wiki", wiki_seq)):
            for variant in args.variants:
                print(f"  {world}/{variant}…", flush=True)
                m = run_variant(
                    variant,
                    emb,
                    tok2idea,
                    tok2slot,
                    catalog,
                    n_ideas,
                    n_slots,
                    seq,
                    holdout,
                    device,
                    args.max_epochs,
                    seed,
                    args.train_frac,
                    args.n_heads,
                    args.n_layers,
                )
                m.update({"seed": seed, "world": world, "n_vocab": float(len(words))})
                print(
                    f"    seen={m['acc_seen']:.3f} unseen={m['acc_unseen']:.3f} "
                    f"g_unique={m['g_unique_frac']:.2f}",
                    flush=True,
                )
                all_runs.append(m)

    by: dict[str, list] = {}
    for r in all_runs:
        by.setdefault(f"{r['world']}|{r['variant']}", []).append(r)
    keys = ["acc_seen", "acc_unseen", "acc_all", "g_unique_frac"]
    summary = {
        k: {
            m: mean_ci_95([float(x[m]) for x in rs if x.get(m) == x.get(m)])
            for m in keys
            if any(x.get(m) == x.get(m) for x in rs)
        }
        for k, rs in sorted(by.items())
    }

    def g(world: str, variant: str, metric: str) -> float:
        key = f"{world}|{variant}"
        if key not in summary or metric not in summary[key]:
            return float("nan")
        return summary[key][metric]["mean"]

    free_s = g("wiki", "free_emb", "acc_seen")
    best_g = max(
        (g("wiki", v, "acc_seen") for v in args.variants if v != "free_emb"),
        default=float("nan"),
    )
    best_name = max(
        [v for v in args.variants if v != "free_emb"] or ["none"],
        key=lambda v: g("wiki", v, "acc_seen")
        if g("wiki", v, "acc_seen") == g("wiki", v, "acc_seen")
        else -1.0,
    )
    un = max((g("wiki", v, "acc_unseen") for v in args.variants), default=float("nan"))
    beats = bool(
        best_g == best_g and free_s == free_s and best_g >= free_s + 0.02
    )

    if un == un and un >= 0.05:
        overall = "G_JOINT_UNSEEN_SIGNAL"
    elif beats:
        overall = "G_JOINT_SEEN_WIN"
    elif free_s == free_s and free_s >= 0.15:
        overall = "G_JOINT_SEEN_OK_NO_GAIN"
    else:
        overall = "G_JOINT_WEAK"

    verd = {
        "overall": overall,
        "wiki_free_seen": free_s,
        "wiki_best_g_seen": best_g,
        "wiki_best_g_variant": best_name,
        "wiki_best_unseen": un,
        "g_beats_free_by_0.02": beats,
        "lineage": "Friday suggestion → joint deterministic g into token space",
    }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(
            {
                "title": "Joint g(idea→token-space) + attention decoder vs free Embedding",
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
    print("=== wiki ===")
    for v in args.variants:
        print(
            f"  {v:12s} seen={g('wiki',v,'acc_seen'):.3f} "
            f"unseen={g('wiki',v,'acc_unseen'):.3f} "
            f"uniq={g('wiki',v,'g_unique_frac'):.2f}"
        )
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
