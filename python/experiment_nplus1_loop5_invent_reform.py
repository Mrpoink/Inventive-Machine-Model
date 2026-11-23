#!/usr/bin/env python3
"""
N+1 Loop 5 — Reformulate invent (not type-holdout next-addr CE).

Two invent definitions (user concern from L4: type-holdout invent not teachable):

A) Transition holdout: withhold a fraction of (prev_addr → next_addr) bigrams from
   middle training; both endpoints may still appear elsewhere. Ask: can the middle
   predict held-out transitions from longer context? Oracle = count bigram on
   allowed transitions only.

B) Unused-address proposal: at high-entropy steps, propose an unused catalog
   address (or top-k unused by residual score). Score by:
   - reconstruction: compose(addr) vs gold next compose (when available)
   - open-NN: does proposed compose retrieve a real vocab token?
   - false-positive: on easy/low-entropy steps, proposals should stay rare

Also keeps teacher tok|compose as control.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from experiment_dynamics_ablation import l2_nn_ids, split_windows
from experiment_idea_g_joint_decoder import AttnDecoder
from experiment_idea_pipeline_seen_unseen import split_acc
from experiment_nplus1_loop4_many2one_invent import (
    BigramResidualMiddle,
    RawAddressMiddle,
    build_bigram,
    fit_seen_only_codebook,
    pack_windows,
)
from experiment_phase1_real_emb import choose_type_holdout, load_glove
from experiment_phase2_text import build_vocab_glove, read_wikitext, tokens_to_windows


def choose_transition_holdout(
    addr_windows: np.ndarray, frac: float, seed: int
) -> set[tuple[int, int]]:
    """Hold out unique (prev, next) address pairs by frequency-stratified sample."""
    prev = addr_windows[:, :-1].reshape(-1)
    nxt = addr_windows[:, 1:].reshape(-1)
    pairs = list(zip(prev.tolist(), nxt.tolist()))
    uniq = list(Counter(pairs).keys())
    rng = np.random.default_rng(seed)
    rng.shuffle(uniq)
    k = max(1, int(len(uniq) * frac))
    return set(uniq[:k])


def pair_mask(prev: np.ndarray, nxt: np.ndarray, held: set[tuple[int, int]]) -> np.ndarray:
    out = np.zeros(len(prev), dtype=bool)
    for i, (a, b) in enumerate(zip(prev.tolist(), nxt.tolist())):
        out[i] = (a, b) in held
    return out


def train_transition_middle(
    middle: nn.Module,
    dec: nn.Module,
    tr_pack: dict,
    held_pairs: set[tuple[int, int]],
    type_holdout: set[int],
    n_addr: int,
    n_vocab: int,
    device: torch.device,
    epochs: int,
    seed: int,
    use_prev: bool,
) -> None:
    g = torch.Generator().manual_seed(seed + 101)
    loader = DataLoader(
        TensorDataset(
            torch.tensor(tr_pack["comp_in"]),
            torch.tensor(tr_pack["addr_prev"]),
            torch.tensor(tr_pack["addr_next"]),
            torch.tensor(tr_pack["tok_next"]),
            torch.tensor(tr_pack["comp_next"]),
        ),
        batch_size=min(24, len(tr_pack["comp_in"])),
        shuffle=True,
        generator=g,
    )
    opt = torch.optim.AdamW(
        list(middle.parameters()) + list(dec.parameters()), lr=1.5e-3, weight_decay=1e-4
    )
    middle.train()
    dec.train()
    held_list = list(held_pairs)
    # for fast membership: hash via a* n_addr + b
    held_codes = set(a * n_addr + b for a, b in held_list)

    for _ in range(epochs):
        for cin, ap, an, wt, cn in loader:
            cin, ap, an, wt, cn = (
                cin.to(device),
                ap.to(device),
                an.to(device),
                wt.to(device),
                cn.to(device),
            )
            logits_a = middle(cin, ap) if use_prev else middle(cin)
            logits_w = dec(cin, cn)
            fa = logits_a.reshape(-1, n_addr)
            fw = logits_w.reshape(-1, n_vocab)
            at = an.reshape(-1)
            apt = ap.reshape(-1)
            wtf = wt.reshape(-1)
            codes = apt * n_addr + at
            not_held = ~torch.isin(
                codes, torch.tensor(list(held_codes), device=device, dtype=codes.dtype)
            )
            not_type = ~torch.isin(
                wtf, torch.tensor(list(type_holdout), device=device, dtype=wtf.dtype)
            )
            allowed = not_held & not_type
            if not allowed.any():
                continue
            loss = F.cross_entropy(fa[allowed], at[allowed]) + F.cross_entropy(
                fw[allowed], wtf[allowed]
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()


@torch.no_grad()
def eval_transition_invent(
    middle: nn.Module,
    dec: nn.Module,
    pack: dict,
    held_pairs: set[tuple[int, int]],
    type_holdout: set[int],
    bigram_restricted: np.ndarray,
    bigram_full: np.ndarray,
    catalog: np.ndarray,
    device: torch.device,
    use_prev: bool,
) -> dict:
    cin = torch.tensor(pack["comp_in"], device=device)
    ap = torch.tensor(pack["addr_prev"], device=device)
    logits = middle(cin, ap) if use_prev else middle(cin)
    pred = logits.argmax(-1).cpu().numpy().reshape(-1)
    gold_a = pack["addr_next"].reshape(-1)
    gold_w = pack["tok_next"].reshape(-1)
    prev_a = pack["addr_prev"].reshape(-1)
    held_m = pair_mask(prev_a, gold_a, held_pairs)
    seen_m = ~held_m
    bi_rest = bigram_restricted[prev_a].argmax(axis=1)
    bi_full = bigram_full[prev_a].argmax(axis=1)

    def aacc(pred_a, m):
        if int(m.sum()) == 0:
            return float("nan")
        return float((pred_a[m] == gold_a[m]).mean())

    cn = torch.tensor(pack["comp_next"], device=device)
    tok_tf = dec(cin, cn).argmax(-1).cpu().numpy().reshape(-1)

    # restricted bigram cannot use held pairs (fair count baseline without those edges)
    # full bigram = count upper bound if those edges were observed
    rest_held = aacc(bi_rest, held_m)
    full_held = aacc(bi_full, held_m)
    mid_held = aacc(pred, held_m)
    chance = 1.0 / logits.shape[-1]
    # teachable room = how much full counts beat restricted (signal that was withheld)
    room = (
        float(full_held - rest_held)
        if full_held == full_held and rest_held == rest_held
        else float("nan")
    )

    return {
        "addr_seen_trans": aacc(pred, seen_m),
        "addr_held_trans": mid_held,
        "bigram_restricted_held": rest_held,
        "bigram_full_held": full_held,
        "withheld_signal_room": room,
        "teachable_gap_held": float(full_held - chance) if full_held == full_held else float("nan"),
        "beats_restricted_held": float(mid_held - rest_held)
        if mid_held == mid_held and rest_held == rest_held
        else float("nan"),
        "recovery_of_full_bigram": float(mid_held / full_held)
        if mid_held == mid_held and full_held and full_held > 1e-8
        else float("nan"),
        "n_held_steps": int(held_m.sum()),
        "tok_teacher_seen": split_acc(tok_tf, gold_w, type_holdout)["acc_seen"],
        "mode_frac": float((pred == Counter(pred.tolist()).most_common(1)[0][0]).mean()),
    }


def unused_addresses(addr: np.ndarray, n_addr: int) -> np.ndarray:
    used = set(addr.tolist())
    return np.array([i for i in range(n_addr) if i not in used], dtype=np.int64)


@torch.no_grad()
def eval_unused_proposals(
    middle: nn.Module,
    pack: dict,
    catalog: np.ndarray,
    emb: np.ndarray,
    unused: np.ndarray,
    device: torch.device,
    use_prev: bool,
    top_ent_frac: float = 0.2,
) -> dict:
    """
    Propose unused addresses on the top-entropy fraction of steps.
    Score by recon cos vs gold next compose; compare to random unused.
    """
    if len(unused) == 0:
        return {
            "n_high_ent": 0,
            "propose_rate": 0.0,
            "recon_cos_when_proposed": float("nan"),
            "beats_random_unused_recon": float("nan"),
            "recon_cos_all": float("nan"),
            "mean_ent_norm": float("nan"),
            "pred_is_unused_frac": float("nan"),
            "random_unused_recon_cos": float("nan"),
        }

    cin = torch.tensor(pack["comp_in"], device=device)
    ap = torch.tensor(pack["addr_prev"], device=device)
    logits = middle(cin, ap) if use_prev else middle(cin)
    probs = F.softmax(logits, dim=-1)
    ent = -(probs * (probs + 1e-12).log()).sum(dim=-1)
    ent_n = (ent / np.log(logits.shape[-1])).cpu().numpy().reshape(-1)
    gold_comp = pack["comp_next"].reshape(-1, catalog.shape[1])
    pred_a = logits.argmax(-1).cpu().numpy().reshape(-1)

    k = max(1, int(len(ent_n) * top_ent_frac))
    thresh = np.partition(ent_n, -k)[-k]
    high = ent_n >= thresh

    unused_t = torch.tensor(unused, device=device)
    unused_logits = logits.reshape(-1, logits.shape[-1])[:, unused_t]
    best_u_idx = unused_logits.argmax(dim=-1).cpu().numpy()
    proposed = unused[best_u_idx]
    prop_comp = catalog[proposed]

    def cos(a, b):
        an = a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-8)
        bn = b / (np.linalg.norm(b, axis=1, keepdims=True) + 1e-8)
        return (an * bn).sum(axis=1)

    recon = cos(prop_comp, gold_comp)
    rng = np.random.default_rng(0)
    rand_u = rng.choice(unused, size=len(proposed), replace=True)
    rand_cos = cos(catalog[rand_u], gold_comp)
    # also: argmax over FULL catalog vs unused-only — does model prefer used slots?
    return {
        "n_high_ent": int(high.sum()),
        "propose_rate": float(high.mean()),
        "recon_cos_when_proposed": float(recon[high].mean()) if high.any() else float("nan"),
        "recon_cos_all": float(recon.mean()),
        "beats_random_unused_recon": float(recon[high].mean() - rand_cos[high].mean())
        if high.any()
        else float("nan"),
        "beats_random_unused_recon_all": float(recon.mean() - rand_cos.mean()),
        "mean_ent_norm": float(ent_n.mean()),
        "pred_is_unused_frac": float(np.isin(pred_a, unused).mean()),
        "random_unused_recon_cos": float(rand_cos[high].mean()) if high.any() else float("nan"),
        "ent_thresh_used": float(thresh),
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
    ap.add_argument("--max-windows", type=int, default=2000)
    ap.add_argument("--stride", type=int, default=16)
    ap.add_argument("--holdout-frac", type=float, default=0.05)
    ap.add_argument("--trans-holdout-frac", type=float, default=0.15)
    ap.add_argument("--n-seeds", type=int, default=2)
    ap.add_argument("--max-epochs", type=int, default=12)
    ap.add_argument("--fixed-cs", default="64,8")
    ap.add_argument(
        "--out",
        default=str(root / "public" / "data" / "experiment_nplus1_loop5_invent_reform.json"),
    )
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"N+1 LOOP5 invent-reform device={device}", flush=True)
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
        np.random.seed(seed)
        type_holdout = choose_type_holdout(len(words), args.holdout_frac, seed)
        # type holdout still used only to keep decoder fair; invent is transition/unused
        cb, compose, addr, catalog, stats = fit_seen_only_codebook(
            emb, type_holdout, ni, ns, seed
        )
        n_addr = len(catalog)
        unused = unused_addresses(addr, n_addr)

        wiki, wmeta = tokens_to_windows(
            train_toks + valid_toks,
            stoi,
            args.seq_len,
            args.stride,
            args.max_windows,
            seed=seed + 21,
        )
        tr, ev = split_windows(wiki, 0.7, seed + 11)
        held = choose_transition_holdout(addr[tr], args.trans_holdout_frac, seed + 33)
        prev = addr[tr][:, :-1].reshape(-1)
        nxt = addr[tr][:, 1:].reshape(-1)
        allow_m = ~pair_mask(prev, nxt, held)
        bigram_rest = np.full((n_addr, n_addr), 0.5, dtype=np.float64)
        bigram_full = np.full((n_addr, n_addr), 0.5, dtype=np.float64)
        for a, b, ok in zip(prev.tolist(), nxt.tolist(), allow_m.tolist()):
            bigram_full[a, b] += 1.0
            if ok:
                bigram_rest[a, b] += 1.0
        bigram_rest /= bigram_rest.sum(axis=1, keepdims=True)
        bigram_full /= bigram_full.sum(axis=1, keepdims=True)

        tr_pack = pack_windows(tr, compose, addr)
        ev_pack = pack_windows(ev, compose, addr)
        print(
            f"seed {seed} drawers={stats['mean_drawer']:.2f} held_pairs={len(held)} "
            f"unused_addr={len(unused)}",
            flush=True,
        )

        for mid_name, kind in (("raw_tf", "raw"), ("bigram_residual", "bigram")):
            if kind == "bigram":
                middle = BigramResidualMiddle(d, n_addr).to(device)
                # residual over RESTRICTED bigram (no held edges) — must invent withheld edges
                middle.set_bigram(bigram_rest)
                use_prev = True
            else:
                middle = RawAddressMiddle(d, n_addr).to(device)
                use_prev = False
            dec = AttnDecoder(len(words), d, n_heads=n_heads, n_layers=2).to(device)
            train_transition_middle(
                middle,
                dec,
                tr_pack,
                held,
                type_holdout,
                n_addr,
                len(words),
                device,
                args.max_epochs,
                seed,
                use_prev,
            )
            middle.eval()
            dec.eval()
            trans = eval_transition_invent(
                middle,
                dec,
                ev_pack,
                held,
                type_holdout,
                bigram_rest,
                bigram_full,
                catalog,
                device,
                use_prev,
            )
            unused_m = eval_unused_proposals(
                middle, ev_pack, catalog, emb, unused, device, use_prev
            )
            row = {
                "seed": seed,
                "middle": mid_name,
                "drawer_stats": stats,
                "n_held_pairs": len(held),
                "n_unused_addr": int(len(unused)),
                "transition_invent": trans,
                "unused_proposal": unused_m,
            }
            print(
                f"  {mid_name}: held={trans['addr_held_trans']:.3f} "
                f"(rest_bi={trans['bigram_restricted_held']:.3f} "
                f"full_bi={trans['bigram_full_held']:.3f} "
                f"room={trans['withheld_signal_room']:.3f} "
                f"Δrest={trans['beats_restricted_held']:+.3f}) "
                f"unused_reconΔ={unused_m['beats_random_unused_recon']:+.3f} "
                f"pred_unused={unused_m['pred_is_unused_frac']:.3f}",
                flush=True,
            )
            runs.append(row)

    def mean(mid: str, path: str) -> float:
        xs = []
        for r in runs:
            if r["middle"] != mid:
                continue
            v = r
            for p in path.split("."):
                v = v[p]
            if isinstance(v, (int, float)) and v == v:
                xs.append(float(v))
        return float(np.mean(xs)) if xs else float("nan")

    best = max(
        ("raw_tf", "bigram_residual"),
        key=lambda m: mean(m, "transition_invent.addr_held_trans"),
    )
    held_acc = mean(best, "transition_invent.addr_held_trans")
    rest = mean(best, "transition_invent.bigram_restricted_held")
    full = mean(best, "transition_invent.bigram_full_held")
    room = mean(best, "transition_invent.withheld_signal_room")
    beats_rest = mean(best, "transition_invent.beats_restricted_held")
    recovery = mean(best, "transition_invent.recovery_of_full_bigram")
    unused_d = mean(best, "unused_proposal.beats_random_unused_recon")

    if room < 0.02:
        trans_v = "TRANSITION_NO_WITHHELD_SIGNAL"
    elif held_acc >= full - 0.02 and held_acc >= rest + 0.03:
        trans_v = "TRANSITION_INVENT_SIGNAL"
    elif beats_rest >= 0.02:
        trans_v = "TRANSITION_PARTIAL_GENERALIZATION"
    elif room >= 0.05:
        trans_v = "TRANSITION_TEACHABLE_UNLEARNED"
    else:
        trans_v = "TRANSITION_WEAK"

    unused_v = (
        "UNUSED_PROPOSAL_SIGNAL"
        if unused_d >= 0.05
        else "UNUSED_PROPOSAL_WEAK"
        if unused_d >= 0.02
        else "UNUSED_PROPOSAL_NULL"
    )

    verd = {
        "loop": 5,
        "overall": f"{trans_v}+{unused_v}",
        "best_middle": best,
        "transition_invent_addr": held_acc,
        "bigram_restricted_held": rest,
        "bigram_full_held": full,
        "withheld_signal_room": room,
        "beats_restricted": beats_rest,
        "recovery_of_full_bigram": recovery,
        "unused_beats_random_recon": unused_d,
        "unused_pred_frac": mean(best, "unused_proposal.pred_is_unused_frac"),
        "teacher_tok_seen": mean(best, "transition_invent.tok_teacher_seen"),
        "interpretation": (
            "room = full_bigram - restricted_bigram on held edges (signal we withheld). "
            "Invent = middle recovers that without seeing those edges. "
            "Unused = top-entropy unused-slot proposals beat random unused on recon cos."
        ),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(
            {
                "title": "N+1 loop5 invent reform (transition + unused)",
                "verdict": verd,
                "runs": runs,
                "config": vars(args) | {"device": str(device)},
                "elapsed": time.time() - t0,
            },
            indent=2,
            default=str,
        )
    )
    print("\n=== N+1 LOOP5 ===")
    print(json.dumps(verd, indent=2))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
