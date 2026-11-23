#!/usr/bin/env python3
"""
Adversarial re-verification of RESULTS_NPLUS1_LOOPS.md on fresh seeds (base 999).

Same data pipeline and model classes as experiment_nplus1_loop{1,2,3}.py, torch
seeded per run. Adds non-learned baselines (unigram / bigram / context-free drawer
lookup), sanity checks (catalog==compose, identity snap, decoder causality, window
overlap), holdout-masked middle losses for Loop2/Loop3 next to the original
unmasked ones, and a longer-training probe of the discrete middle plus a
same-size token GRU LM.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from experiment_dynamics_ablation import l2_nn_ids, split_windows
from experiment_idea_g_joint_decoder import AttnDecoder
from experiment_nplus1_loop1 import NextAddressGRU
from experiment_nplus1_loop2 import NextComposeResidual
from experiment_nplus1_loop3 import DrawerDecoder, apply_drawer_mask
from experiment_phase1_real_emb import build_sequences, choose_type_holdout, load_glove
from experiment_phase2_text import build_vocab_glove, read_wikitext, tokens_to_windows
from ideas.codebook import IdeaPositionCodebook

SEED_BASE = 999
ROOT = Path(__file__).resolve().parents[1]
LR = 2e-3
WD = 1e-4


@dataclass
class Lattice:
    compose: np.ndarray
    addr: np.ndarray
    catalog: np.ndarray
    drawer_size: np.ndarray
    dmask: np.ndarray
    hold: np.ndarray

    @property
    def n_vocab(self) -> int:
        return len(self.addr)

    @property
    def n_addr(self) -> int:
        return len(self.catalog)


def acc(pred: np.ndarray, gold: np.ndarray, m: np.ndarray) -> float:
    if int(m.sum()) == 0:
        return float("nan")
    return float((pred[m] == gold[m]).mean())


def nanmean(xs: list[float]) -> float:
    xs = [float(x) for x in xs if x == x]
    return float(np.mean(xs)) if xs else float("nan")


def pack(tok: np.ndarray, lat: Lattice) -> dict[str, np.ndarray]:
    comp = lat.compose[tok]
    return {
        "ctx": comp[:, :-1].astype(np.float32),
        "next_comp": comp[:, 1:].astype(np.float32),
        "next_addr": lat.addr[tok[:, 1:]].astype(np.int64),
        "next_tok": tok[:, 1:].astype(np.int64),
        "cur_addr": lat.addr[tok[:, :-1]].astype(np.int64),
    }


def make_loader(arrays: list[np.ndarray], seed: int) -> DataLoader:
    g = torch.Generator().manual_seed(seed)
    ds = TensorDataset(*[torch.tensor(a) for a in arrays])
    return DataLoader(ds, batch_size=min(32, len(arrays[0])), shuffle=True, generator=g)


def drawer_lookup_table(tr: np.ndarray, lat: Lattice) -> np.ndarray:
    """Gold next address -> most frequent non-holdout train target in that drawer (no context)."""
    nxt = tr[:, 1:].reshape(-1)
    nxt = nxt[~np.isin(nxt, lat.hold)]
    counts = np.bincount(nxt, minlength=lat.n_vocab).astype(np.float64)
    counts[lat.hold] = -1.0
    table = np.full(lat.n_addr, int(np.argmax(counts)), dtype=np.int64)
    for a in np.flatnonzero(lat.drawer_size):
        members = np.flatnonzero(lat.addr == a)
        members = members[counts[members] >= 0]
        if len(members):
            table[a] = members[int(np.argmax(counts[members]))]
    return table


def lookup_baselines(
    tr: np.ndarray, ev: np.ndarray, lat: Lattice, table: np.ndarray
) -> dict[str, float]:
    tr_cur, tr_nxt = tr[:, :-1].reshape(-1), tr[:, 1:].reshape(-1)
    ev_cur, ev_nxt = ev[:, :-1].reshape(-1), ev[:, 1:].reshape(-1)
    tr_ok = ~np.isin(tr_nxt, lat.hold)
    ev_seen = ~np.isin(ev_nxt, lat.hold)
    out: dict[str, float] = {}
    for name, f in (("addr", lambda x: lat.addr[x]), ("tok", lambda x: x)):
        c_tr, n_tr = f(tr_cur)[tr_ok], f(tr_nxt)[tr_ok]
        c_ev, n_ev = f(ev_cur), f(ev_nxt)
        uni = Counter(n_tr.tolist()).most_common(1)[0][0]
        follow: dict[int, Counter] = {}
        for c, n in zip(c_tr.tolist(), n_tr.tolist()):
            follow.setdefault(c, Counter())[n] += 1
        best = {c: cnt.most_common(1)[0][0] for c, cnt in follow.items()}
        pred_bi = np.array([best.get(c, uni) for c in c_ev.tolist()], dtype=np.int64)
        out[f"{name}_unigram_seen"] = acc(np.full_like(n_ev, uni), n_ev, ev_seen)
        out[f"{name}_bigram_seen"] = acc(pred_bi, n_ev, ev_seen)
        out[f"{name}_repeat_current_seen"] = acc(c_ev, n_ev, ev_seen)
    gold_addr = lat.addr[ev_nxt]
    out["drawer_lookup_given_gold_addr_seen"] = acc(table[gold_addr], ev_nxt, ev_seen)
    out["gold_addr_singleton_frac_seen"] = float((lat.drawer_size[gold_addr] == 1)[ev_seen].mean())
    tr_pairs = set(zip(tr_cur.tolist(), tr_nxt.tolist()))
    out["eval_bigram_pair_in_train_frac"] = float(
        np.mean([(c, n) in tr_pairs for c, n in zip(ev_cur.tolist(), ev_nxt.tolist())])
    )
    return out


def window_overlap(tr: np.ndarray, ev: np.ndarray, half: int) -> dict[str, float]:
    tr_l, ev_l = tr.tolist(), ev.tolist()
    full = {tuple(w) for w in tr_l}
    heads = {tuple(w[:half]) for w in tr_l}
    tails = {tuple(w[-half:]) for w in tr_l}
    dup = sum(tuple(w) in full for w in ev_l)
    half_ov = sum((tuple(w[:half]) in tails) or (tuple(w[-half:]) in heads) for w in ev_l)
    return {
        "eval_window_exact_dup_frac": dup / len(ev_l),
        "eval_window_half_overlap_frac": half_ov / len(ev_l),
    }


@torch.no_grad()
def causality_probe(dec: torch.nn.Module, ctx: torch.Tensor, nxt: torch.Tensor, t0: int = 10) -> dict[str, float]:
    base = dec(ctx, nxt)
    g = torch.Generator().manual_seed(0)
    ctx2, nxt2 = ctx.clone(), nxt.clone()
    ctx2[:, t0 + 1 :] = torch.randn(ctx2[:, t0 + 1 :].shape, generator=g)
    nxt2[:, t0 + 1 :] = torch.randn(nxt2[:, t0 + 1 :].shape, generator=g)
    pert = dec(ctx2, nxt2)
    return {
        "causal_maxdiff_past": float((base[:, : t0 + 1] - pert[:, : t0 + 1]).abs().max()),
        "causal_maxdiff_future": float((base[:, t0 + 1 :] - pert[:, t0 + 1 :]).abs().max()),
    }


def collapse_stats(pred: np.ndarray, train_targets: np.ndarray, train_tok: np.ndarray, hold: np.ndarray) -> dict[str, float]:
    """How close a next-address/token predictor is to the constant train-unigram guess."""
    uni = Counter(train_targets[~np.isin(train_tok, hold)].tolist()).most_common(1)[0][0]
    _, counts = np.unique(pred, return_counts=True)
    return {
        "pred_n_distinct": float(len(counts)),
        "pred_mode_frac": float(counts.max() / len(pred)),
        "pred_eq_train_unigram_frac": float((pred == uni).mean()),
    }


def run_loop1(
    tr: np.ndarray, ev: np.ndarray, lat: Lattice, d: int, n_heads: int, seed: int, epochs: int, table: np.ndarray
) -> dict[str, float]:
    P, E = pack(tr, lat), pack(ev, lat)
    V, A = lat.n_vocab, lat.n_addr
    torch.manual_seed(seed)
    middle = NextAddressGRU(d, A, hidden=128)
    dec = AttnDecoder(V, d, n_heads=n_heads, n_layers=2)
    opt = torch.optim.AdamW(list(middle.parameters()) + list(dec.parameters()), lr=LR, weight_decay=WD)
    hold_t = torch.tensor(lat.hold)
    dl = make_loader([P["ctx"], P["next_addr"], P["next_tok"], P["next_comp"]], seed)
    middle.train()
    dec.train()
    for _ in range(epochs):
        for cin, a_tgt, w_tgt, cn in dl:
            fa = middle(cin).reshape(-1, A)
            fw = dec(cin, cn).reshape(-1, V)
            at, wt = a_tgt.reshape(-1), w_tgt.reshape(-1)
            ok = ~torch.isin(wt, hold_t)
            if not ok.any():
                continue
            loss = F.cross_entropy(fa[ok], at[ok]) + F.cross_entropy(fw[ok], wt[ok])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    middle.eval()
    dec.eval()
    with torch.no_grad():
        cin, cn = torch.tensor(E["ctx"]), torch.tensor(E["next_comp"])
        pa_bt = middle(cin).argmax(-1).numpy()
        tok_tf = dec(cin, cn).argmax(-1).numpy().reshape(-1)
        tok_pipe = dec(cin, torch.tensor(lat.catalog[pa_bt])).argmax(-1).numpy().reshape(-1)
        causal = causality_probe(dec, cin[:64], cn[:64])
    pa = pa_bt.reshape(-1)
    ga, gw = E["next_addr"].reshape(-1), E["next_tok"].reshape(-1)
    unseen = np.isin(gw, lat.hold)
    seen = ~unseen
    hit = pa == ga
    multi = lat.drawer_size[ga] > 1
    return {
        "addr_seen": acc(pa, ga, seen),
        "addr_unseen": acc(pa, ga, unseen),
        "tok_teacher_seen": acc(tok_tf, gw, seen),
        "tok_teacher_unseen": acc(tok_tf, gw, unseen),
        "tok_pipe_seen": acc(tok_pipe, gw, seen),
        "tok_pipe_unseen": acc(tok_pipe, gw, unseen),
        "tok_pipe_seen_when_addr_hit": acc(tok_pipe, gw, seen & hit),
        "tok_pipe_seen_when_addr_miss": acc(tok_pipe, gw, seen & ~hit),
        "frac_seen_gold_in_multi_drawer": float(multi[seen].mean()),
        "tok_teacher_seen_multi_drawer": acc(tok_tf, gw, seen & multi),
        "drawer_lookup_seen_multi_drawer": acc(table[ga], gw, seen & multi),
        "teacher_emits_holdout_rate": float(np.isin(tok_tf, lat.hold).mean()),
        "pipe_emits_holdout_rate": float(np.isin(tok_pipe, lat.hold).mean()),
        "n_eval_seen": int(seen.sum()),
        "n_eval_unseen": int(unseen.sum()),
        **causal,
        **{
            f"addr_{k}": v
            for k, v in collapse_stats(pa, P["next_addr"].reshape(-1), P["next_tok"].reshape(-1), lat.hold).items()
        },
    }


def run_loop2(
    tr: np.ndarray, ev: np.ndarray, lat: Lattice, d: int, n_heads: int, seed: int, epochs: int, mask_mid: bool
) -> dict[str, float]:
    P, E = pack(tr, lat), pack(ev, lat)
    V = lat.n_vocab
    torch.manual_seed(seed)
    mid = NextComposeResidual(d)
    dec = AttnDecoder(V, d, n_heads=n_heads, n_layers=2)
    opt = torch.optim.AdamW(list(mid.parameters()) + list(dec.parameters()), lr=LR, weight_decay=WD)
    hold_t = torch.tensor(lat.hold)
    dl = make_loader([P["ctx"], P["next_comp"], P["next_tok"]], seed)
    mid.train()
    dec.train()
    for _ in range(epochs):
        for cin, cn, wt in dl:
            hat = mid(cin)
            wtf = wt.reshape(-1)
            ok = ~torch.isin(wtf, hold_t)
            if not ok.any():
                continue
            if mask_mid:
                loss_m = F.mse_loss(hat.reshape(-1, d)[ok], cn.reshape(-1, d)[ok])
            else:
                loss_m = F.mse_loss(hat, cn)
            flat = dec(cin, cn).reshape(-1, V)
            loss = loss_m + F.cross_entropy(flat[ok], wtf[ok])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    mid.eval()
    dec.eval()
    with torch.no_grad():
        cin, cn = torch.tensor(E["ctx"]), torch.tensor(E["next_comp"])
        hat = mid(cin)
        hat_np = hat.numpy().reshape(-1, d)
        tok_tf = dec(cin, cn).argmax(-1).numpy().reshape(-1)
        tok_pipe = dec(cin, hat).argmax(-1).numpy().reshape(-1)
    pa = l2_nn_ids(hat_np, lat.catalog)
    used = np.flatnonzero(lat.drawer_size > 0)
    pa_used = used[l2_nn_ids(hat_np, lat.catalog[used])]
    pa_id = l2_nn_ids(E["ctx"].reshape(-1, d), lat.catalog)
    ga, gw = E["next_addr"].reshape(-1), E["next_tok"].reshape(-1)
    unseen = np.isin(gw, lat.hold)
    seen = ~unseen
    return {
        "addr_seen": acc(pa, ga, seen),
        "addr_unseen": acc(pa, ga, unseen),
        "addr_seen_nn_used_addrs_only": acc(pa_used, ga, seen),
        "addr_seen_identity": acc(pa_id, ga, seen),
        "identity_snaps_to_current_addr_frac": float((pa_id == E["cur_addr"].reshape(-1)).mean()),
        "pred_addr_is_unused_frac": float((lat.drawer_size[pa] == 0).mean()),
        "tok_teacher_seen": acc(tok_tf, gw, seen),
        "tok_pipe_seen": acc(tok_pipe, gw, seen),
        "tok_pipe_unseen": acc(tok_pipe, gw, unseen),
        "pipe_emits_holdout_rate": float(np.isin(tok_pipe, lat.hold).mean()),
        "compose_mse": float(((hat_np - E["next_comp"].reshape(-1, d)) ** 2).mean()),
    }


def run_loop3(
    tr: np.ndarray, ev: np.ndarray, lat: Lattice, d: int, seed: int, epochs: int, mask_mid: bool
) -> dict[str, float]:
    P, E = pack(tr, lat), pack(ev, lat)
    V, A = lat.n_vocab, lat.n_addr
    torch.manual_seed(seed)
    middle = NextAddressGRU(d, A)
    dec = DrawerDecoder(V, d)
    dmask_t = torch.tensor(lat.dmask)
    opt = torch.optim.AdamW(list(middle.parameters()) + list(dec.parameters()), lr=LR, weight_decay=WD)
    hold_t = torch.tensor(lat.hold)
    dl = make_loader([P["ctx"], P["next_addr"], P["next_comp"], P["next_tok"]], seed)
    middle.train()
    dec.train()
    for _ in range(epochs):
        for cin, a_tgt, cn, wt in dl:
            fa, at = middle(cin).reshape(-1, A), a_tgt.reshape(-1)
            wtf = wt.reshape(-1)
            ok = ~torch.isin(wtf, hold_t)
            if not ok.any():
                continue
            loss_a = F.cross_entropy(fa[ok], at[ok]) if mask_mid else F.cross_entropy(fa, at)
            raw = dec(cin, cn)
            fw = apply_drawer_mask(raw, a_tgt, dmask_t).reshape(-1, V)
            loss = (
                loss_a
                + F.cross_entropy(fw[ok], wtf[ok])
                + 0.3 * F.cross_entropy(raw.reshape(-1, V)[ok], wtf[ok])
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    middle.eval()
    dec.eval()
    with torch.no_grad():
        cin, cn = torch.tensor(E["ctx"]), torch.tensor(E["next_comp"])
        a_gold = torch.tensor(E["next_addr"])
        pa_t = middle(cin).argmax(-1)
        raw_tf = dec(cin, cn)
        tok_tf = apply_drawer_mask(raw_tf, a_gold, dmask_t).argmax(-1).numpy().reshape(-1)
        tok_tf_nomask = raw_tf.argmax(-1).numpy().reshape(-1)
        pred_comp = torch.tensor(lat.catalog[pa_t.numpy()])
        tok_pipe = apply_drawer_mask(dec(cin, pred_comp), pa_t, dmask_t).argmax(-1).numpy().reshape(-1)
    pa = pa_t.numpy().reshape(-1)
    ga, gw = E["next_addr"].reshape(-1), E["next_tok"].reshape(-1)
    unseen = np.isin(gw, lat.hold)
    seen = ~unseen
    single = lat.drawer_size[ga] == 1
    return {
        "addr_seen": acc(pa, ga, seen),
        "addr_unseen": acc(pa, ga, unseen),
        "tok_teacher_drawer_seen": acc(tok_tf, gw, seen),
        "tok_teacher_drawer_unseen": acc(tok_tf, gw, unseen),
        "tok_teacher_nomask_seen": acc(tok_tf_nomask, gw, seen),
        "tok_teacher_nomask_unseen": acc(tok_tf_nomask, gw, unseen),
        "tok_pipe_drawer_seen": acc(tok_pipe, gw, seen),
        "tok_pipe_drawer_unseen": acc(tok_pipe, gw, unseen),
        "frac_unseen_gold_in_singleton_drawer": float(single[unseen].mean()) if unseen.any() else float("nan"),
        "teacher_drawer_emits_holdout_rate": float(np.isin(tok_tf, lat.hold).mean()),
        "pipe_drawer_emits_holdout_rate": float(np.isin(tok_pipe, lat.hold).mean()),
    }


def run_middle_probe(
    tr: np.ndarray,
    ev: np.ndarray,
    lat: Lattice,
    d: int,
    seed: int,
    epochs: int,
    checkpoints: set[int],
    target: str,
) -> list[dict[str, float]]:
    """Loop1 middle (GRU) trained alone for longer; target addr (A-way) or tok (plain V-way LM)."""
    P, E = pack(tr, lat), pack(ev, lat)
    key = "next_addr" if target == "addr" else "next_tok"
    n_out = lat.n_addr if target == "addr" else lat.n_vocab
    torch.manual_seed(seed)
    model = NextAddressGRU(d, n_out, hidden=128)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    hold_t = torch.tensor(lat.hold)
    dl = make_loader([P["ctx"], P[key], P["next_tok"]], seed)
    n_sub = min(len(tr), 400)

    def predict(S: dict[str, np.ndarray], n: int) -> np.ndarray:
        model.eval()
        with torch.no_grad():
            pred = model(torch.tensor(S["ctx"][:n])).argmax(-1).numpy().reshape(-1)
        model.train()
        return pred

    def score(S: dict[str, np.ndarray], n: int, pred: np.ndarray) -> float:
        gw = S["next_tok"][:n].reshape(-1)
        return acc(pred, S[key][:n].reshape(-1), ~np.isin(gw, lat.hold))

    curve = []
    model.train()
    for ep in range(1, epochs + 1):
        for cin, y, wt in dl:
            ok = ~torch.isin(wt.reshape(-1), hold_t)
            if not ok.any():
                continue
            loss = F.cross_entropy(model(cin).reshape(-1, n_out)[ok], y.reshape(-1)[ok])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        if ep in checkpoints:
            pe, pt = predict(E, len(ev)), predict(P, n_sub)
            curve.append(
                {
                    "epoch": ep,
                    "eval_seen": score(E, len(ev), pe),
                    "train_seen": score(P, n_sub, pt),
                    **collapse_stats(pe, P[key].reshape(-1), P["next_tok"].reshape(-1), lat.hold),
                }
            )
    return curve


def fmt(x: float) -> str:
    return "nan" if x != x else f"{x:.3f}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--glove", default=str(ROOT / "data" / "glove" / "glove.6B.50d.txt"))
    ap.add_argument("--wikitext-dir", default=str(ROOT / "data" / "wikitext-2-raw"))
    ap.add_argument("--max-vocab", type=int, default=1000)
    ap.add_argument("--glove-max", type=int, default=40000)
    ap.add_argument("--min-freq", type=int, default=5)
    ap.add_argument("--seq-len", type=int, default=32)
    ap.add_argument("--n-det-seq", type=int, default=1000)
    ap.add_argument("--max-windows", type=int, default=1500)
    ap.add_argument("--stride", type=int, default=16)
    ap.add_argument("--holdout-frac", type=float, default=0.05)
    ap.add_argument("--n-seeds", type=int, default=2)
    ap.add_argument("--seed-index-start", type=int, default=0)
    ap.add_argument("--max-epochs", type=int, default=8)
    ap.add_argument("--probe-epochs", type=int, default=32)
    ap.add_argument("--fixed-cs", default="256,16")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--sections", default="loop1,loop2,loop3,probe")
    ap.add_argument(
        "--out", default="/tmp/verify-this/nplus1-claims/treatment/opus_verify_nplus1.json"
    )
    args = ap.parse_args()
    sections = set(args.sections.split(","))
    full_run = sections >= {"loop1", "loop2", "loop3", "probe"}
    torch.set_num_threads(args.threads)
    t0 = time.time()
    ni, ns = map(int, args.fixed_cs.split(","))
    probe_ckpts = {e for e in (args.max_epochs, 2 * args.max_epochs, args.probe_epochs) if e <= args.probe_epochs}
    commit = subprocess.run(
        ["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True
    ).stdout.strip()
    print(
        f"VERIFY N+1 seed_base={SEED_BASE} seeds={SEED_BASE + args.seed_index_start}.."
        f"{SEED_BASE + args.seed_index_start + args.n_seeds - 1} epochs={args.max_epochs} "
        f"windows={args.max_windows} cs={args.fixed_cs} threads={args.threads} "
        f"sections={args.sections} commit={commit[:8]}",
        flush=True,
    )

    g_words, g_emb = load_glove(Path(args.glove), args.glove_max)
    wt_dir = Path(args.wikitext_dir)
    train_toks = read_wikitext(wt_dir / "wiki.train.raw")
    valid_toks = read_wikitext(wt_dir / "wiki.valid.raw") if (wt_dir / "wiki.valid.raw").exists() else []
    words, emb, stoi = build_vocab_glove(train_toks, g_words, g_emb, args.max_vocab, args.min_freq)
    d = emb.shape[1]
    n_heads = 2 if d % 2 == 0 else 1
    print(f"vocab={len(words)} d={d} load={time.time() - t0:.1f}s", flush=True)

    runs: list[dict] = []
    for i in range(args.seed_index_start, args.seed_index_start + args.n_seeds):
        seed = SEED_BASE + i
        ts = time.time()
        hold = np.array(sorted(choose_type_holdout(len(words), args.holdout_frac, seed)), dtype=np.int64)
        cb = IdeaPositionCodebook(ni, ns).fit(emb, seed=seed, peel="auto")
        enc = cb.encode(emb)
        compose = enc.embedding.astype(np.float32)
        addr = (enc.cluster * cb.n_slots + enc.slot).astype(np.int64)
        catalog = cb.composed_catalog().astype(np.float32)
        drawer_size = np.bincount(addr, minlength=len(catalog))
        dmask = np.zeros((len(catalog), len(words)), dtype=bool)
        dmask[addr, np.arange(len(words))] = True
        lat = Lattice(compose, addr, catalog, drawer_size, dmask, hold)
        lattice_info = {
            "peel": cb.peel_choice,
            "n_addr": int(len(catalog)),
            "n_used_addr": int((drawer_size > 0).sum()),
            "vocab_in_singleton_drawer_frac": float((drawer_size[addr] == 1).mean()),
            "catalog_row_equals_compose": bool(np.allclose(catalog[addr], compose, atol=1e-6)),
            "n_holdout": int(len(hold)),
        }
        print(f"\n=== seed {seed} lattice {lattice_info} fit={time.time() - ts:.1f}s", flush=True)

        det, _ = build_sequences(emb, args.n_det_seq, args.seq_len, seed + 7, "det_nn")
        wiki, wmeta = tokens_to_windows(
            train_toks + valid_toks, stoi, args.seq_len, args.stride, args.max_windows, seed=seed + 21
        )
        for world, seq in (("det_nn", det), ("wiki", wiki)):
            tw = time.time()
            tr, ev = split_windows(seq, 0.7, seed + 11)
            table = drawer_lookup_table(tr, lat)
            row: dict = {"seed": seed, "world": world, "lattice": lattice_info}
            row["baselines"] = lookup_baselines(tr, ev, lat, table) | window_overlap(tr, ev, args.seq_len // 2)
            if world == "wiki":
                row["baselines"]["wiki_bigram_in_sample_from_tokens_to_windows"] = float(wmeta["bigram_acc"])
            if "loop1" in sections:
                row["loop1"] = run_loop1(tr, ev, lat, d, n_heads, seed, args.max_epochs, table)
            if "loop2" in sections:
                row["loop2_orig"] = run_loop2(tr, ev, lat, d, n_heads, seed, args.max_epochs, mask_mid=False)
                row["loop2_fixed"] = run_loop2(tr, ev, lat, d, n_heads, seed, args.max_epochs, mask_mid=True)
            if "loop3" in sections and world == "wiki":
                row["loop3_orig"] = run_loop3(tr, ev, lat, d, seed, args.max_epochs, mask_mid=False)
                row["loop3_fixed"] = run_loop3(tr, ev, lat, d, seed, args.max_epochs, mask_mid=True)
            if "probe" in sections:
                if world == "wiki":
                    row["probe_tok_lm"] = run_middle_probe(
                        tr, ev, lat, d, seed, args.probe_epochs, probe_ckpts, "tok"
                    )
                row["probe_addr_middle"] = run_middle_probe(
                    tr, ev, lat, d, seed, args.probe_epochs, probe_ckpts, "addr"
                )
            row["elapsed"] = time.time() - tw
            runs.append(row)

            b = row["baselines"]
            print(f"--- seed {seed} world={world} n_tr={len(tr)} n_ev={len(ev)} ({row['elapsed']:.0f}s)", flush=True)
            print(
                f"  baselines: addr_uni={fmt(b['addr_unigram_seen'])} addr_bigram={fmt(b['addr_bigram_seen'])} "
                f"tok_bigram={fmt(b['tok_bigram_seen'])} repeat_addr={fmt(b['addr_repeat_current_seen'])} "
                f"drawer_lookup|gold_addr={fmt(b['drawer_lookup_given_gold_addr_seen'])} "
                f"singleton_frac={fmt(b['gold_addr_singleton_frac_seen'])} "
                f"pair_in_train={fmt(b['eval_bigram_pair_in_train_frac'])} "
                f"win_dup={fmt(b['eval_window_exact_dup_frac'])} win_half_ov={fmt(b['eval_window_half_overlap_frac'])}",
                flush=True,
            )
            if "loop1" in row:
                l1 = row["loop1"]
                print(
                    f"  L1: addr_seen={fmt(l1['addr_seen'])} tok_teacher={fmt(l1['tok_teacher_seen'])} "
                    f"tok_pipe={fmt(l1['tok_pipe_seen'])} pipe|hit={fmt(l1['tok_pipe_seen_when_addr_hit'])} "
                    f"pipe|miss={fmt(l1['tok_pipe_seen_when_addr_miss'])} "
                    f"teacher_multi={fmt(l1['tok_teacher_seen_multi_drawer'])} "
                    f"lookup_multi={fmt(l1['drawer_lookup_seen_multi_drawer'])} "
                    f"unseen tf={fmt(l1['tok_teacher_unseen'])} pipe={fmt(l1['tok_pipe_unseen'])} "
                    f"emit_hold tf={fmt(l1['teacher_emits_holdout_rate'])} pipe={fmt(l1['pipe_emits_holdout_rate'])} "
                    f"causal past={l1['causal_maxdiff_past']:.2e} future={l1['causal_maxdiff_future']:.2e} "
                    f"pred_addr distinct={l1['addr_pred_n_distinct']:.0f} mode_frac={fmt(l1['addr_pred_mode_frac'])} "
                    f"eq_unigram={fmt(l1['addr_pred_eq_train_unigram_frac'])}",
                    flush=True,
                )
            for tag in ("loop2_orig", "loop2_fixed"):
                if tag not in row:
                    continue
                l2 = row[tag]
                print(
                    f"  {tag}: addr_seen={fmt(l2['addr_seen'])} addr_unseen={fmt(l2['addr_unseen'])} "
                    f"addr_used_only={fmt(l2['addr_seen_nn_used_addrs_only'])} id={fmt(l2['addr_seen_identity'])} "
                    f"id_snap_ok={fmt(l2['identity_snaps_to_current_addr_frac'])} "
                    f"pred_unused={fmt(l2['pred_addr_is_unused_frac'])} tok_tf={fmt(l2['tok_teacher_seen'])} "
                    f"pipe={fmt(l2['tok_pipe_seen'])} pipe_unseen={fmt(l2['tok_pipe_unseen'])} "
                    f"mse={l2['compose_mse']:.5f}",
                    flush=True,
                )
            for tag in ("loop3_orig", "loop3_fixed"):
                if tag not in row:
                    continue
                l3 = row[tag]
                print(
                    f"  {tag}: addr_seen={fmt(l3['addr_seen'])} addr_unseen={fmt(l3['addr_unseen'])} "
                    f"tf_drawer={fmt(l3['tok_teacher_drawer_seen'])} tf_nomask={fmt(l3['tok_teacher_nomask_seen'])} "
                    f"pipe={fmt(l3['tok_pipe_drawer_seen'])} | unseen tf_drawer={fmt(l3['tok_teacher_drawer_unseen'])} "
                    f"tf_nomask={fmt(l3['tok_teacher_nomask_unseen'])} pipe={fmt(l3['tok_pipe_drawer_unseen'])} "
                    f"unseen_singleton={fmt(l3['frac_unseen_gold_in_singleton_drawer'])}",
                    flush=True,
                )
            for tag in ("probe_tok_lm", "probe_addr_middle"):
                if tag in row:
                    print(f"  {tag}: {row[tag]}", flush=True)

    if not full_run:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(
            json.dumps(
                {"title": "N+1 verify (partial sections)", "seed_base": SEED_BASE, "commit": commit,
                 "config": vars(args), "runs": runs, "elapsed": time.time() - t0},
                indent=2,
                default=str,
            )
        )
        print(f"Partial run (sections={args.sections}): claims skipped. Wrote {out}", flush=True)
        return

    def vals(world: str, part: str, key: str) -> list[float]:
        return [r[part][key] for r in runs if r["world"] == world and part in r]

    tf = vals("wiki", "loop1", "tok_teacher_seen")
    ad = vals("wiki", "loop1", "addr_seen")
    pp = vals("wiki", "loop1", "tok_pipe_seen")
    probe_wiki = [max(c["eval_seen"] for c in r["probe_addr_middle"]) for r in runs if r["world"] == "wiki"]
    probe_det = [max(c["eval_seen"] for c in r["probe_addr_middle"]) for r in runs if r["world"] == "det_nn"]
    unseen_keys = [
        ("det_nn", "loop1", "tok_teacher_unseen"),
        ("det_nn", "loop1", "tok_pipe_unseen"),
        ("wiki", "loop1", "tok_teacher_unseen"),
        ("wiki", "loop1", "tok_pipe_unseen"),
        ("det_nn", "loop2_orig", "tok_pipe_unseen"),
        ("det_nn", "loop2_fixed", "tok_pipe_unseen"),
        ("wiki", "loop2_orig", "tok_pipe_unseen"),
        ("wiki", "loop2_fixed", "tok_pipe_unseen"),
        ("wiki", "loop3_orig", "tok_pipe_drawer_unseen"),
        ("wiki", "loop3_fixed", "tok_pipe_drawer_unseen"),
    ]
    unseen = {f"{w}/{p}/{k}": vals(w, p, k) for w, p, k in unseen_keys}
    claims = {
        "C1_wiki_teacher_tok_ge_0.80": {
            "per_seed": tf,
            "mean": nanmean(tf),
            "pass": all(v >= 0.80 for v in tf),
        },
        "C2_wiki_addr_roughly_0.10_0.20_and_lt_0.40": {
            "per_seed": ad,
            "mean": nanmean(ad),
            "pass_band_0.08_0.22": all(0.08 <= v <= 0.22 for v in ad),
            "pass_lt_0.40": all(v < 0.40 for v in ad),
            "probe_middle_best_eval_addr_wiki": probe_wiki,
            "probe_middle_best_eval_addr_det_nn": probe_det,
        },
        "C3_wiki_pipe_approx_addr_not_teacher": {
            "pipe": pp,
            "addr": ad,
            "teacher": tf,
            "abs_pipe_minus_addr": [abs(p - a) for p, a in zip(pp, ad)],
            "teacher_minus_pipe": [t - p for t, p in zip(tf, pp)],
            "pass": all(abs(p - a) <= 0.03 for p, a in zip(pp, ad)) and all(t - p >= 0.40 for t, p in zip(tf, pp)),
        },
        "C4_loop2_det_ge_0.70_wiki_le_0.05": {
            "det_orig": vals("det_nn", "loop2_orig", "addr_seen"),
            "det_fixed": vals("det_nn", "loop2_fixed", "addr_seen"),
            "wiki_orig": vals("wiki", "loop2_orig", "addr_seen"),
            "wiki_fixed": vals("wiki", "loop2_fixed", "addr_seen"),
            "pass_orig": all(v >= 0.70 for v in vals("det_nn", "loop2_orig", "addr_seen"))
            and all(v <= 0.05 for v in vals("wiki", "loop2_orig", "addr_seen")),
            "pass_fixed": all(v >= 0.70 for v in vals("det_nn", "loop2_fixed", "addr_seen"))
            and all(v <= 0.05 for v in vals("wiki", "loop2_fixed", "addr_seen")),
        },
        "C5_unseen_tok_le_0.01": {
            "values": unseen,
            "pass": all(v <= 0.01 for xs in unseen.values() for v in xs if v == v),
            "extra_loop3_teacher_drawer_unseen_orig": vals("wiki", "loop3_orig", "tok_teacher_drawer_unseen"),
            "extra_loop3_teacher_drawer_unseen_fixed": vals("wiki", "loop3_fixed", "tok_teacher_drawer_unseen"),
        },
    }
    print("\n=== CLAIMS (thresholds pre-registered in claim.md) ===", flush=True)
    print(json.dumps(claims, indent=2), flush=True)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(
            {
                "title": "Adversarial re-verify of N+1 loops (fresh seeds)",
                "seed_base": SEED_BASE,
                "commit": commit,
                "torch": torch.__version__,
                "config": vars(args),
                "claims": claims,
                "runs": runs,
                "elapsed": time.time() - t0,
            },
            indent=2,
            default=str,
        )
    )
    print(f"Wrote {out} elapsed={time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
