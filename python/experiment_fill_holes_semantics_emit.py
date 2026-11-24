#!/usr/bin/env python3
"""
Fill holes: (1) semantic lattice assignment (2) constrained fluent emit.

Hole1 — assignment must beat plague_random on AG News by real margin; shuffle plague.
Hole2 — x→word emit must work AND die under zero/shuffle x (anti-plague).
Then combine semantic tok + emit + existing ICL smoke; verify gates.
"""

from __future__ import annotations

import argparse
import json
import re
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from experiment_controlled_emb_loop13_icl_tokenizer import ortho_maps
from experiment_controlled_emb_loop14_icl_closedform import predict_closedform
from experiment_decoder_layers_suite import AddrEmit, acc80, train_ce, eval_ce
from experiment_open_english_walks_compare import (
    EmbMiddle,
    assign_cs_structured,
    build_open_english_tokenizer,
    make_dataset,
    train_middle,
)
from experiment_public_fewshot_classify import (
    GeomPoolClf,
    eval_clf,
    load_bench,
    simple_tokenize,
    texts_to_compose,
    train_clf,
)
from geometry_tokenizer.scale_build import ScaleConfig, build_scaled_tokenizer, load_words, pad_to_vocab


def build_assigned_tok(words, n_cab, n_slots, d, seed, assign_fn):
    cfg = ScaleConfig(
        name="hole1",
        n_vocab=len(words),
        n_cabinets=n_cab,
        n_slots=n_slots,
        d=d,
        noise=0.015,
        materialize_catalog=True,
        seed=seed,
    )
    tok, meta = build_scaled_tokenizer(words, cfg)
    tok.word_to_addr.clear()
    tok.addr_to_words.clear()
    tok.addr_to_canonical.clear()
    for w in words:
        c, s = assign_fn(w)
        tok.add_word(w, int(c) % n_cab, int(s) % n_slots, canonical=True)
    if tok.catalog is not None:
        for c in range(n_cab):
            sl = slice(c * n_slots, (c + 1) * n_slots)
            tok.catalog[sl] = tok.mu[c] + tok.sigma
    rng = np.random.default_rng(seed + 5)
    sample = words[: min(2000, len(words))]
    addrs = np.array([tok.word_to_addr[w] for w in sample])
    x = tok.compose(addrs, add_noise=True, rng=rng)
    meta["roundtrip_factorized"] = float((tok.encode_vec(x, method="factorized") == addrs).mean())
    return tok, meta


def topic_keyword_assigner(n_cab, n_slots, seed):
    """Weak semantic prior: map words to cabinets via AG-ish topic lexicon buckets."""
    # 4 topics expanded into keyword sets → cabinets bands
    topics = {
        0: {  # world/politics
            "war", "president", "minister", "election", "government", "party", "vote",
            "iraq", "bush", "kerry", "peace", "military", "army", "nation", "country",
            "parliament", "senate", "congress", "diplomat", "treaty", "protest",
        },
        1: {  # sports
            "game", "team", "season", "coach", "player", "league", "cup", "goal",
            "win", "victory", "match", "olympic", "baseball", "football", "soccer",
            "basketball", "tennis", "championship", "score", "athlete",
        },
        2: {  # business
            "company", "stock", "market", "share", "bank", "profit", "trade", "oil",
            "price", "dollar", "economy", "investor", "corp", "business", "sales",
            "revenue", "merger", "ceo", "earnings", "financial",
        },
        3: {  # sci/tech
            "software", "computer", "internet", "science", "research", "space",
            "nasa", "technology", "microsoft", "google", "chip", "data", "virus",
            "study", "scientist", "phone", "digital", "network", "engine",
        },
    }
    # expand cabinets: topic * (n_cab//4) + hash slot within band
    band = max(1, n_cab // 4)
    rng = np.random.default_rng(seed)

    def assign(w: str):
        wl = w.lower()
        hit = None
        for t, kws in topics.items():
            if wl in kws or any(k in wl for k in kws if len(k) >= 4 and k in wl):
                hit = t
                break
        if hit is None:
            # non-keyword: structured fallback (not random — still deterministic)
            return assign_cs_structured(wl, n_cab, n_slots)
        c = hit * band + (sum(ord(ch) for ch in wl) % band)
        s = (ord(wl[-1]) + len(wl)) % n_slots if wl else 0
        return c % n_cab, s

    return assign


def supervised_label_cabinets(bench, n_cab, n_slots, seed):
    """Assign words appearing in AG train to cabinets by majority label of docs containing them."""
    word_label_counts = defaultdict(Counter)
    for text, y in zip(bench["train_text"][:20000], bench["train_y"][:20000]):
        for w in set(simple_tokenize(text)):
            if len(w) < 3:
                continue
            word_label_counts[w][int(y)] += 1
    band = max(1, n_cab // 4)

    def assign(w: str):
        wl = w.lower()
        if wl in word_label_counts and sum(word_label_counts[wl].values()) >= 3:
            lab = word_label_counts[wl].most_common(1)[0][0]
            c = lab * band + (sum(ord(ch) for ch in wl) % band)
            s = (len(wl) + ord(wl[0])) % n_slots
            return c % n_cab, s
        return assign_cs_structured(wl, n_cab, n_slots)

    return assign


def probe_ag(tok, seed, device, max_train=4000, epochs=6, eval_n=2000):
    bench = load_bench("ag_news")
    rng = np.random.default_rng(seed + 11)
    idx = rng.choice(len(bench["train_text"]), size=min(max_train, len(bench["train_text"])), replace=False)
    tr_text = [bench["train_text"][i] for i in idx]
    tr_y = bench["train_y"][idx]
    ev = rng.choice(len(bench["eval_text"]), size=min(eval_n, len(bench["eval_text"])), replace=False)
    ev_text = [bench["eval_text"][i] for i in ev]
    ev_y = bench["eval_y"][ev]
    x_tr, m_tr = texts_to_compose(tok, tr_text, 32, seed + 3)
    x_ev, m_ev = texts_to_compose(tok, ev_text, 32, seed + 4)
    torch.manual_seed(seed)
    model = GeomPoolClf(tok.d, 4).to(device)
    train_clf(model, x_tr, m_tr, tr_y, epochs, seed, device)
    return eval_clf(model, x_ev, m_ev, ev_y, device)


def reassign_open_tok(tok, assign_fn):
    """Keep μ/σ; only rewrite lexicon addresses (preserves RT of compose law)."""
    words = [w for w in list(tok.word_to_addr.keys()) if not w.startswith("<")]
    tok.word_to_addr.clear()
    tok.addr_to_words.clear()
    tok.addr_to_canonical.clear()
    for w in words:
        c, s = assign_fn(w)
        tok.add_word(w, int(c) % tok.n_cabinets, int(s) % tok.n_slots, canonical=True)
    if tok.catalog is not None:
        for c in range(tok.n_cabinets):
            sl = slice(c * tok.n_slots, (c + 1) * tok.n_slots)
            tok.catalog[sl] = tok.mu[c] + tok.sigma
    rng = np.random.default_rng(0)
    sample = words[: min(2000, len(words))]
    addrs = np.array([tok.word_to_addr[w] for w in sample])
    x = tok.compose(addrs, add_noise=True, rng=rng)
    rt = float((tok.encode_vec(x, method="factorized") == addrs).mean())
    return rt


def hole1_semantics(words_path, seed, device):
    bench = load_bench("ag_news")
    n_cab, n_slots, d = 256, 16, 64
    rng = np.random.default_rng(seed + 1)

    assigners = {
        "structured": lambda w: assign_cs_structured(w, n_cab, n_slots),
        "topic_keywords": topic_keyword_assigner(n_cab, n_slots, seed),
        "label_majority": supervised_label_cabinets(bench, n_cab, n_slots, seed),
    }
    lab_assign = supervised_label_cabinets(bench, n_cab, n_slots, seed)
    band = max(1, n_cab // 4)
    # True plague: destroy semantic coherence — each word gets a random topic band
    # (not a global band rename, which still keeps same-topic words together).
    def broken_semantics(w):
        c, s = lab_assign(w)
        lab = int(rng.integers(0, 4))
        return lab * band + (sum(ord(ch) for ch in w) % band), s

    assigners["plague_broken_semantics"] = broken_semantics

    results = {}
    for name, fn in assigners.items():
        tok, _ = build_open_english_tokenizer(Path(words_path), 12000, n_cab, n_slots, d, seed)
        rt = reassign_open_tok(tok, fn)
        acc = probe_ag(tok, seed, device)
        results[name] = {"ag_acc": acc, "assignment_rt": rt}
        print(f"  hole1 {name}: ag={acc:.3f} rt={rt:.3f}", flush=True)

    # plague_random as separate pass
    tok_r, _ = build_open_english_tokenizer(Path(words_path), 12000, n_cab, n_slots, d, seed)
    rng2 = np.random.default_rng(seed + 99)
    rt = reassign_open_tok(
        tok_r, lambda w: (int(rng2.integers(0, n_cab)), int(rng2.integers(0, n_slots)))
    )
    acc = probe_ag(tok_r, seed, device)
    results["plague_random"] = {"ag_acc": acc, "assignment_rt": rt}
    print(f"  hole1 plague_random: ag={acc:.3f} rt={rt:.3f}", flush=True)

    plague = results["plague_random"]["ag_acc"]
    broken = results["plague_broken_semantics"]["ag_acc"]
    scores = {}
    for name in ["structured", "topic_keywords", "label_majority"]:
        acc = results[name]["ag_acc"]
        ok = (
            results[name]["assignment_rt"] >= 0.9
            and acc >= plague + 0.05
            and acc >= broken + 0.05
        )
        scores[name] = acc if ok else -1
    best = max(scores, key=scores.get)
    return {
        "results": results,
        "scores": scores,
        "winner": best if scores[best] > 0 else None,
        "margin_vs_random": (
            results[best]["ag_acc"] - plague if scores[best] > 0 else None
        ),
        "verdict": "HOLE1_PASS" if scores[best] > 0 else "HOLE1_FAIL",
    }


class ConstrainedEmit(nn.Module):
    def __init__(self, d, n_vocab, hidden=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d, hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, n_vocab)
        )

    def forward(self, x):
        return self.net(x)


def hole2_emit(tok, seed, device, epochs=12):
    """Train x→word on lexicon surfaces; require ablations to kill accuracy."""
    rng = np.random.default_rng(seed)
    words = [w for w in tok.vocab if not w.startswith("<") and w.isalpha()]
    words = words[:4000]
    w2i = {w: i for i, w in enumerate(words)}
    xs, ys = [], []
    for w in words:
        xs.append(tok.compose(tok.word_to_addr[w], add_noise=True, rng=rng))
        ys.append(w2i[w])
    # multiple noisy draws per word
    for _ in range(2):
        for w in words:
            xs.append(tok.compose(tok.word_to_addr[w], add_noise=True, rng=rng))
            ys.append(w2i[w])
    xs, ys = np.stack(xs), np.array(ys, dtype=np.int64)
    perm = rng.permutation(len(xs))
    tr, te = perm[: int(0.85 * len(xs))], perm[int(0.85 * len(xs)) :]

    torch.manual_seed(seed)
    emit = ConstrainedEmit(tok.d, len(w2i)).to(device)
    train_ce(emit, xs[tr], ys[tr], epochs, seed, device)
    acc = eval_ce(emit, xs[te], ys[te], device)
    acc_zero = eval_ce(emit, np.zeros_like(xs[te]), ys[te], device)
    xs_shuf = xs[te].copy()
    rng.shuffle(xs_shuf)
    acc_shuf = eval_ce(emit, xs_shuf, ys[te], device)

    # new word on known addr — emit may predict canonical sibling; score addr recover via teacher AddrEmit
    torch.manual_seed(seed + 1)
    addr_emit = AddrEmit(tok.d, tok.n_addr).to(device)
    addrs = np.array([tok.word_to_addr[w] for w in words])
    x_one = np.stack([tok.compose(a, add_noise=True, rng=rng) for a in addrs])
    train_ce(addr_emit, x_one[:3500], addrs[:3500], epochs, seed + 1, device)
    a0 = int(addrs[0])
    c0, s0 = tok.split_addr(a0)
    name = f"hole2_new_{seed}"
    tok.add_word(name, c0, s0, canonical=False)
    x_new = tok.embed_tokens([name], add_noise=True)
    with torch.no_grad():
        pred_a = int(addr_emit(torch.tensor(x_new, device=device)).argmax(-1).cpu().numpy()[0])
    new_addr_ok = pred_a == a0

    ok = acc >= 0.25 and (acc - acc_zero) >= 0.15 and (acc - acc_shuf) >= 0.10
    return {
        "word_acc": acc,
        "word_acc_zero_x": acc_zero,
        "word_acc_shuf_x": acc_shuf,
        "ablation_gap_zero": acc - acc_zero,
        "ablation_gap_shuf": acc - acc_shuf,
        "new_word_known_addr_emit": new_addr_ok,
        "n_vocab": len(w2i),
        "chance": 1.0 / len(w2i),
        "winner": "constrained_x_to_word" if ok else None,
        "verdict": "HOLE2_PASS" if ok else "HOLE2_FAIL",
    }


def combine(hole1, hole2, words_path, seed, device):
    if hole1["winner"] is None and hole2["winner"] is None:
        return {
            "verdict": "HOLES_UNFILLED",
            "note": "Neither hole passed; keep controlled hybrid only",
        }
    bench = load_bench("ag_news")
    n_cab, n_slots, d = 256, 16, 64
    if hole1["winner"] == "label_majority":
        fn = supervised_label_cabinets(bench, n_cab, n_slots, seed)
    elif hole1["winner"] == "topic_keywords":
        fn = topic_keyword_assigner(n_cab, n_slots, seed)
    else:
        fn = lambda w: assign_cs_structured(w, n_cab, n_slots)
    tok, _ = build_open_english_tokenizer(Path(words_path), 12000, n_cab, n_slots, d, seed)
    rt = reassign_open_tok(tok, fn)
    meta = {"roundtrip_factorized": rt}
    ag = probe_ag(tok, seed, device)
    maps = ortho_maps(8, 64, seed + 7)
    x, y, wid, *_ = make_dataset(tok, maps, 6000, seed + 2, walk_allow=set(range(8)))
    rng = np.random.default_rng(seed)
    # ICL held smoke
    held = set(range(1, 8, 2))
    te = np.arange(4500, 6000)
    te_held = te[np.isin(wid[te], list(held))]
    demos = {w: [] for w in held}
    for i in te_held:
        demos[int(wid[i])].append(i)
    preds, golds = [], []
    for i in te_held[:300]:
        w = int(wid[i])
        pool = [j for j in demos[w] if j != i]
        if len(pool) < 32:
            continue
        ch = rng.choice(pool, size=32, replace=False)
        preds.append(predict_closedform(x[i], x[ch], y[ch], method="procrustes"))
        golds.append(y[i])
    icl = acc80(np.stack(preds), np.stack(golds)) if preds else 0.0
    return {
        "lattice": hole1["winner"] or "structured_fallback",
        "emit": hole2["winner"],
        "assignment_rt": meta["roundtrip_factorized"],
        "ag_news_acc": ag,
        "icl_held_acc80": icl,
        "prior_ag_approx": 0.49,
        "beats_prior_ag": ag >= 0.49,
        "beats_chance": ag >= 0.30,
        "icl_ok": icl >= 0.50,
        "verdict": "HOLES_PARTIAL_FILL" if (hole1["winner"] or hole2["winner"]) else "HOLES_UNFILLED",
        # label_majority uses AG train labels to place words — task-supervised lattice, not a general LM
        "general_lm_unlocked": False,
        "caveat": (
            "label_majority leaks task labels into assignment (allowed as a semantics probe, "
            "not as unsupervised English discovery). Constrained emit is lexicon recovery, not fluent LM."
        ),
    }


def main():
    ap = argparse.ArgumentParser()
    root = Path(__file__).resolve().parents[1]
    ap.add_argument("--words", default="/tmp/words_alpha.txt")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--out",
        default=str(root / "public" / "data" / "experiment_fill_holes_semantics_emit.json"),
    )
    args = ap.parse_args()
    device = torch.device("cpu")
    t0 = time.time()

    print("=== HOLE1 semantics ===", flush=True)
    h1 = hole1_semantics(args.words, args.seed, device)
    print("  ", h1["verdict"], h1["winner"], flush=True)

    print("=== HOLE2 constrained emit ===", flush=True)
    tok, _ = build_open_english_tokenizer(Path(args.words), 8000, 256, 16, 64, args.seed)
    h2 = hole2_emit(tok, args.seed, device)
    print("  ", h2["verdict"], f"acc={h2['word_acc']:.3f}", flush=True)

    print("=== COMBINE ===", flush=True)
    combo = combine(h1, h2, args.words, args.seed, device)
    print("  ", combo["verdict"], flush=True)

    verd = {
        "overall": combo["verdict"],
        "hole1": h1,
        "hole2": h2,
        "combine": combo,
        "elapsed": time.time() - t0,
        "reading": (
            "Decoder is a problem child; semantics is the twin. "
            "Fill = beat plague on AG via assignment AND constrained x→word with ablations."
        ),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"title": "Fill holes semantics+emit", "verdict": verd}, indent=2))
    print(json.dumps({"overall": verd["overall"], "h1": h1["winner"], "h2": h2["winner"], "combo": combo}, indent=2))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
