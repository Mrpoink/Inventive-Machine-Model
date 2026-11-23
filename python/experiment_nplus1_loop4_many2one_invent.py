#!/usr/bin/env python3
"""
N+1 Loop 4 — Many-to-one lattice + bigram-residual middle + invent stress test.

User concern: holdout next-compose/address invent needs a teachable whole-system
pattern. This run makes that the explicit problem child:

  1) Fit lattice on SEEN embeddings only; encode holdouts after.
  2) Ablate capacity: near-1:1 vs forced many-to-one drawers.
  3) Middle: raw address CE vs bigram-residual (+ optional entropy).
  4) Invent metrics: holdout addr hit, open-NN to holdout compose/emb.
  5) Oracle ceilings on holdout steps (bigram / unigram) — if oracle ≈ chance,
     invent is not teachable at this grain.

Teacher token decode on gold compose stays as the known-working control.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from experiment_dynamics_ablation import l2_nn_ids, split_windows
from experiment_idea_g_joint_decoder import AttnDecoder
from experiment_idea_pipeline_seen_unseen import split_acc
from experiment_phase1_real_emb import choose_type_holdout, load_glove
from experiment_phase2_text import build_vocab_glove, read_wikitext, tokens_to_windows
from ideas.codebook import IdeaPositionCodebook


class BigramResidualMiddle(nn.Module):
    """logits = log_bigram[prev_addr] + f(compose_ctx). Beats collapse by defaulting to counts."""

    def __init__(self, d: int, n_addr: int, hidden: int = 192, n_layers: int = 2):
        super().__init__()
        self.n_addr = n_addr
        self.in_proj = nn.Linear(d, hidden)
        self.pos = nn.Embedding(256, hidden)
        layer = nn.TransformerEncoderLayer(
            d_model=hidden,
            nhead=4 if hidden % 4 == 0 else 2,
            dim_feedforward=hidden * 4,
            batch_first=True,
            activation="gelu",
            norm_first=True,
        )
        self.enc = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.out = nn.Linear(hidden, n_addr)
        # log-bigram table (A,A) — registered buffer, set from counts
        self.register_buffer("log_bigram", torch.zeros(n_addr, n_addr))

    def set_bigram(self, table: np.ndarray) -> None:
        # table: probs (A,A) with smoothing already
        self.log_bigram.copy_(torch.tensor(np.log(table + 1e-12), dtype=torch.float32))

    def forward(self, comp_seq: torch.Tensor, prev_addr: torch.Tensor) -> torch.Tensor:
        b, t, _ = comp_seq.shape
        x = self.in_proj(comp_seq) + self.pos(torch.arange(t, device=comp_seq.device))
        mask = torch.triu(
            torch.ones(t, t, device=comp_seq.device, dtype=torch.bool), diagonal=1
        )
        h = self.enc(x, mask=mask)
        residual = self.out(h)
        base = self.log_bigram[prev_addr]  # (B,T,A)
        return base + residual


class RawAddressMiddle(nn.Module):
    def __init__(self, d: int, n_addr: int, hidden: int = 192, n_layers: int = 2):
        super().__init__()
        self.in_proj = nn.Linear(d, hidden)
        self.pos = nn.Embedding(256, hidden)
        layer = nn.TransformerEncoderLayer(
            d_model=hidden,
            nhead=4 if hidden % 4 == 0 else 2,
            dim_feedforward=hidden * 4,
            batch_first=True,
            activation="gelu",
            norm_first=True,
        )
        self.enc = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.out = nn.Linear(hidden, n_addr)

    def forward(self, comp_seq: torch.Tensor, prev_addr: torch.Tensor | None = None) -> torch.Tensor:
        b, t, _ = comp_seq.shape
        x = self.in_proj(comp_seq) + self.pos(torch.arange(t, device=comp_seq.device))
        mask = torch.triu(
            torch.ones(t, t, device=comp_seq.device, dtype=torch.bool), diagonal=1
        )
        return self.out(self.enc(x, mask=mask))


def fit_seen_only_codebook(
    emb: np.ndarray, holdout: set[int], ni: int, ns: int, seed: int
) -> tuple[IdeaPositionCodebook, np.ndarray, np.ndarray, np.ndarray, dict]:
    """Fit on seen rows; encode all rows (holdouts land on nearest compose)."""
    seen_idx = np.array([i for i in range(len(emb)) if i not in holdout], dtype=np.int64)
    cb = IdeaPositionCodebook(ni, ns).fit(emb[seen_idx], seed=seed, peel="auto")
    enc_all = cb.encode(emb)
    compose = enc_all.embedding.astype(np.float32)
    addr = (enc_all.cluster * cb.n_slots + enc_all.slot).astype(np.int64)
    catalog = cb.composed_catalog().astype(np.float32)
    # drawer stats on seen only
    seen_addr = addr[seen_idx]
    counts = Counter(seen_addr.tolist())
    sizes = list(counts.values()) if counts else [0]
    stats = {
        "n_used_addr": float(len(counts)),
        "mean_drawer": float(np.mean(sizes)),
        "median_drawer": float(np.median(sizes)),
        "frac_singleton": float(np.mean([s == 1 for s in sizes])),
        "max_drawer": float(max(sizes) if sizes else 0),
        "n_addr_catalog": float(len(catalog)),
    }
    return cb, compose, addr, catalog, stats


def build_bigram(addr_windows: np.ndarray, n_addr: int, alpha: float = 0.5) -> np.ndarray:
    """addr_windows (N,T); transitions from t->t+1. Returns smoothed (A,A) probs."""
    counts = np.full((n_addr, n_addr), alpha, dtype=np.float64)
    prev = addr_windows[:, :-1].reshape(-1)
    nxt = addr_windows[:, 1:].reshape(-1)
    for a, b in zip(prev.tolist(), nxt.tolist()):
        counts[a, b] += 1.0
    counts /= counts.sum(axis=1, keepdims=True)
    return counts


def oracle_holdout_ceilings(
    prev_a: np.ndarray,
    next_a: np.ndarray,
    next_w: np.ndarray,
    holdout: set[int],
    bigram: np.ndarray,
) -> dict:
    """Ceilings on steps where gold next token is holdout."""
    m = np.isin(next_w, list(holdout))
    if not m.any():
        return {
            "n_holdout_steps": 0,
            "unigram_addr": float("nan"),
            "bigram_addr": float("nan"),
            "chance_addr": float("nan"),
            "teachable_gap": float("nan"),
        }
    pa, na = prev_a[m], next_a[m]
    # unigram over ALL next addresses in this holdout-step set
    mode = Counter(na.tolist()).most_common(1)[0][0]
    uni = float((na == mode).mean())
    bi_pred = bigram[pa].argmax(axis=1)
    bi = float((bi_pred == na).mean())
    chance = 1.0 / bigram.shape[0]
    return {
        "n_holdout_steps": int(m.sum()),
        "unigram_addr": uni,
        "bigram_addr": bi,
        "chance_addr": chance,
        # if bigram barely beats chance, no teachable transition pattern for invent
        "teachable_gap": float(bi - chance),
        "bigram_beats_unigram": bool(bi > uni + 0.01),
    }


def train_middle_decoder(
    middle: nn.Module,
    dec: nn.Module,
    tr_pack: dict,
    holdout: set[int],
    n_addr: int,
    n_vocab: int,
    d: int,
    device: torch.device,
    epochs: int,
    seed: int,
    entropy_w: float,
    use_prev_addr: bool,
) -> None:
    g = torch.Generator().manual_seed(seed + 101)
    tensors = [
        torch.tensor(tr_pack["comp_in"]),
        torch.tensor(tr_pack["addr_prev"]),
        torch.tensor(tr_pack["addr_next"]),
        torch.tensor(tr_pack["tok_next"]),
        torch.tensor(tr_pack["comp_next"]),
    ]
    loader = DataLoader(
        TensorDataset(*tensors),
        batch_size=min(24, len(tr_pack["comp_in"])),
        shuffle=True,
        generator=g,
    )
    opt = torch.optim.AdamW(
        list(middle.parameters()) + list(dec.parameters()), lr=1.5e-3, weight_decay=1e-4
    )
    middle.train()
    dec.train()
    for _ in range(epochs):
        for cin, ap, an, wt, cn in loader:
            cin, ap, an, wt, cn = (
                cin.to(device),
                ap.to(device),
                an.to(device),
                wt.to(device),
                cn.to(device),
            )
            logits_a = (
                middle(cin, ap) if use_prev_addr else middle(cin)
            )
            logits_w = dec(cin, cn)
            fa = logits_a.reshape(-1, n_addr)
            fw = logits_w.reshape(-1, n_vocab)
            at = an.reshape(-1)
            wtf = wt.reshape(-1)
            allowed = ~torch.isin(
                wtf, torch.tensor(list(holdout), device=device, dtype=wtf.dtype)
            )
            if not allowed.any():
                continue
            loss = F.cross_entropy(fa[allowed], at[allowed]) + F.cross_entropy(
                fw[allowed], wtf[allowed]
            )
            if entropy_w > 0:
                # encourage non-collapse on allowed positions
                p = F.softmax(fa[allowed], dim=-1)
                ent = -(p * (p + 1e-12).log()).sum(dim=-1).mean()
                # maximize entropy => subtract
                loss = loss - entropy_w * ent
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(
                list(middle.parameters()) + list(dec.parameters()), 1.0
            )
            opt.step()


@torch.no_grad()
def eval_pack(
    middle: nn.Module,
    dec: nn.Module,
    pack: dict,
    compose: np.ndarray,
    addr: np.ndarray,
    catalog: np.ndarray,
    emb: np.ndarray,
    holdout: set[int],
    bigram: np.ndarray,
    device: torch.device,
    use_prev_addr: bool,
) -> dict:
    cin = torch.tensor(pack["comp_in"], device=device)
    ap = torch.tensor(pack["addr_prev"], device=device)
    logits_a = middle(cin, ap) if use_prev_addr else middle(cin)
    pred_a = logits_a.argmax(-1).cpu().numpy().reshape(-1)
    gold_a = pack["addr_next"].reshape(-1)
    gold_w = pack["tok_next"].reshape(-1)
    prev_a = pack["addr_prev"].reshape(-1)
    cn = torch.tensor(pack["comp_next"], device=device)
    tok_tf = dec(cin, cn).argmax(-1).cpu().numpy().reshape(-1)
    pred_comp = catalog[pred_a]
    tok_pipe = (
        dec(cin, torch.tensor(pred_comp.reshape(*logits_a.shape[:2], -1), device=device))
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

    # collapse diagnostic
    mode_a = Counter(pred_a.tolist()).most_common(1)[0][0]
    mode_frac = float((pred_a == mode_a).mean())
    bi_pred = bigram[prev_a].argmax(axis=1)
    bi_acc_seen = float((bi_pred[seen_m] == gold_a[seen_m]).mean()) if seen_m.any() else float("nan")

    # invent stress — PROBLEM CHILD
    invent = {
        "addr_hit": float("nan"),
        "compose_cos_to_gold": float("nan"),
        "open_nn_token_hit": float("nan"),
        "open_nn_to_holdout_emb_cos": float("nan"),
        "n": int(hold_m.sum()),
    }
    if hold_m.any():
        invent["addr_hit"] = float((pred_a[hold_m] == gold_a[hold_m]).mean())
        pc = pred_comp.reshape(-1, catalog.shape[1])[hold_m]
        gc = pack["comp_next"].reshape(-1, catalog.shape[1])[hold_m]
        # cosine
        pc_n = pc / (np.linalg.norm(pc, axis=1, keepdims=True) + 1e-8)
        gc_n = gc / (np.linalg.norm(gc, axis=1, keepdims=True) + 1e-8)
        invent["compose_cos_to_gold"] = float((pc_n * gc_n).sum(axis=1).mean())
        # open NN over full vocab embeddings
        nn_tok = l2_nn_ids(pc, emb)
        invent["open_nn_token_hit"] = float((nn_tok == gold_w[hold_m]).mean())
        # cosine of predicted compose to gold holdout raw emb
        ge = emb[gold_w[hold_m]]
        ge_n = ge / (np.linalg.norm(ge, axis=1, keepdims=True) + 1e-8)
        invent["open_nn_to_holdout_emb_cos"] = float((pc_n * ge_n).sum(axis=1).mean())

    ceilings = oracle_holdout_ceilings(prev_a, gold_a, gold_w, holdout, bigram)

    return {
        "addr_seen": aacc(seen_m),
        "addr_unseen": aacc(hold_m),
        "tok_teacher_seen": split_acc(tok_tf, gold_w, holdout)["acc_seen"],
        "tok_pipe_seen": split_acc(tok_pipe, gold_w, holdout)["acc_seen"],
        "tok_pipe_unseen": split_acc(tok_pipe, gold_w, holdout)["acc_unseen"],
        "mode_frac": mode_frac,
        "beats_bigram_seen": float(
            aacc(seen_m) - bi_acc_seen if aacc(seen_m) == aacc(seen_m) else float("nan")
        ),
        "bigram_addr_seen": bi_acc_seen,
        "invent": invent,
        "oracle_holdout": ceilings,
    }


def pack_windows(tok: np.ndarray, compose: np.ndarray, addr: np.ndarray) -> dict:
    return {
        "comp_in": compose[tok][:, :-1].astype(np.float32),
        "addr_prev": addr[tok][:, :-1].astype(np.int64),
        "addr_next": addr[tok][:, 1:].astype(np.int64),
        "tok_next": tok[:, 1:].astype(np.int64),
        "comp_next": compose[tok][:, 1:].astype(np.float32),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    root = Path(__file__).resolve().parents[1]
    ap.add_argument("--glove", default=str(root / "data" / "glove" / "glove.6B.50d.txt"))
    ap.add_argument("--wikitext-dir", default=str(root / "data" / "wikitext-2-raw"))
    ap.add_argument("--max-vocab", type=int, default=1000)
    ap.add_argument("--glove-max", type=int, default=40000)
    ap.add_argument("--min-freq", type=int, default=5)
    ap.add_argument("--seq-len", type=int, default=48)
    ap.add_argument("--max-windows", type=int, default=2500)
    ap.add_argument("--stride", type=int, default=16)
    ap.add_argument("--holdout-frac", type=float, default=0.05)
    ap.add_argument("--n-seeds", type=int, default=2)
    ap.add_argument("--max-epochs", type=int, default=12)
    ap.add_argument(
        "--out",
        default=str(root / "public" / "data" / "experiment_nplus1_loop4_many2one_invent.json"),
    )
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"N+1 LOOP4 many2one+invent device={device}", flush=True)
    t0 = time.time()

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

    # capacity ablations: near-1:1 vs many-to-one
    lattices = [
        ("near1to1_256x16", 256, 16),
        ("many2one_64x8", 64, 8),
        ("many2one_32x8", 32, 8),
    ]
    middles = [
        ("raw_tf", "raw", 0.0),
        ("bigram_residual", "bigram", 0.0),
        ("bigram_residual_ent", "bigram", 0.05),
    ]

    runs = []
    for seed in range(args.n_seeds):
        torch.manual_seed(seed)
        np.random.seed(seed)
        holdout = choose_type_holdout(len(words), args.holdout_frac, seed)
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

        for lat_name, ni, ns in lattices:
            cb, compose, addr, catalog, stats = fit_seen_only_codebook(
                emb, holdout, ni, ns, seed
            )
            n_addr = len(catalog)
            print(
                f"  lattice {lat_name}: mean_drawer={stats['mean_drawer']:.2f} "
                f"singleton={stats['frac_singleton']:.2f} used={stats['n_used_addr']:.0f}/{n_addr}",
                flush=True,
            )
            # bigram from train windows only (seen-target steps still fine)
            tr_addr = addr[tr]
            bigram = build_bigram(tr_addr, n_addr)
            tr_pack = pack_windows(tr, compose, addr)
            ev_pack = pack_windows(ev, compose, addr)

            for mid_name, mid_kind, ent_w in middles:
                if mid_kind == "bigram":
                    middle = BigramResidualMiddle(d, n_addr).to(device)
                    middle.set_bigram(bigram)
                    use_prev = True
                else:
                    middle = RawAddressMiddle(d, n_addr).to(device)
                    use_prev = False
                dec = AttnDecoder(len(words), d, n_heads=n_heads, n_layers=2).to(device)
                train_middle_decoder(
                    middle,
                    dec,
                    tr_pack,
                    holdout,
                    n_addr,
                    len(words),
                    d,
                    device,
                    args.max_epochs,
                    seed,
                    ent_w,
                    use_prev,
                )
                middle.eval()
                dec.eval()
                metrics = eval_pack(
                    middle,
                    dec,
                    ev_pack,
                    compose,
                    addr,
                    catalog,
                    emb,
                    holdout,
                    bigram,
                    device,
                    use_prev,
                )
                row = {
                    "seed": seed,
                    "lattice": lat_name,
                    "middle": mid_name,
                    "n_ideas": ni,
                    "n_slots": ns,
                    "drawer_stats": stats,
                    "wiki_bigram_tok": float(wmeta["bigram_acc"]),
                    **{k: v for k, v in metrics.items() if k not in ("invent", "oracle_holdout")},
                    "invent": metrics["invent"],
                    "oracle_holdout": metrics["oracle_holdout"],
                }
                print(
                    f"    {mid_name}: addr_seen={row['addr_seen']:.3f} "
                    f"(bi={row['bigram_addr_seen']:.3f} Δ={row['beats_bigram_seen']:+.3f}) "
                    f"mode={row['mode_frac']:.2f} "
                    f"invent_addr={row['invent']['addr_hit']:.3f} "
                    f"oracle_bi={row['oracle_holdout']['bigram_addr']:.3f} "
                    f"teach_gap={row['oracle_holdout']['teachable_gap']:.4f}",
                    flush=True,
                )
                runs.append(row)

    # aggregate verdicts
    def mean_for(lat: str, mid: str, key: str) -> float:
        xs = []
        for r in runs:
            if r["lattice"] != lat or r["middle"] != mid:
                continue
            v = r
            for part in key.split("."):
                v = v[part]
            if v == v:
                xs.append(float(v))
        return float(np.mean(xs)) if xs else float("nan")

    # pick best middle on many2one for beating bigram
    focus_lat = "many2one_64x8"
    best_mid = max(
        [m[0] for m in middles],
        key=lambda m: mean_for(focus_lat, m, "beats_bigram_seen"),
    )
    invent_addr = mean_for(focus_lat, best_mid, "invent.addr_hit")
    oracle_gap = mean_for(focus_lat, best_mid, "oracle_holdout.teachable_gap")
    beats = mean_for(focus_lat, best_mid, "beats_bigram_seen")
    mean_drawer = mean_for(focus_lat, best_mid, "drawer_stats.mean_drawer")

    # teachability verdict for invent
    if oracle_gap != oracle_gap or oracle_gap < 0.01:
        invent_verdict = "INVENT_NOT_TEACHABLE_AT_THIS_GRAIN"
    elif invent_addr >= max(0.05, mean_for(focus_lat, best_mid, "oracle_holdout.chance_addr") * 3):
        invent_verdict = "INVENT_SIGNAL"
    else:
        invent_verdict = "INVENT_TEACHABLE_BUT_UNLEARNED"

    verd = {
        "loop": 4,
        "overall": invent_verdict,
        "focus_lattice": focus_lat,
        "best_middle": best_mid,
        "mean_drawer_focus": mean_drawer,
        "beats_bigram_seen": beats,
        "invent_addr_hit": invent_addr,
        "invent_compose_cos": mean_for(focus_lat, best_mid, "invent.compose_cos_to_gold"),
        "invent_open_nn_tok": mean_for(focus_lat, best_mid, "invent.open_nn_token_hit"),
        "oracle_holdout_bigram": mean_for(focus_lat, best_mid, "oracle_holdout.bigram_addr"),
        "oracle_teachable_gap": oracle_gap,
        "teacher_tok_seen": mean_for(focus_lat, best_mid, "tok_teacher_seen"),
        "by_lattice_drawer": {
            lat: mean_for(lat, "raw_tf", "drawer_stats.mean_drawer") for lat, _, _ in lattices
        },
        "note": (
            "Invent stress is the problem child: if oracle_teachable_gap≈0, no "
            "transition pattern exists for holdout addresses; if gap>0 but invent≈0, "
            "pattern exists but middle didn't learn it."
        ),
    }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(
            {
                "title": "N+1 loop4 many-to-one + invent stress",
                "verdict": verd,
                "runs": runs,
                "config": vars(args) | {"device": str(device)},
                "elapsed": time.time() - t0,
            },
            indent=2,
            default=str,
        )
    )
    print("\n=== N+1 LOOP4 ===")
    print(json.dumps(verd, indent=2))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
