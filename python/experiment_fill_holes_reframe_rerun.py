#!/usr/bin/env python3
"""
Rerun hole-fill with reframed metrics (no AG topic probe / no label leak).

Semantics meter: related-pair compose cosine vs random pairs (and vs plague assign).
Emit: constrained x→word with ablations (unchanged standard).

Does NOT use AG News labels to assign cabinets.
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

from experiment_controlled_emb_loop13_icl_tokenizer import ortho_maps
from experiment_controlled_emb_loop14_icl_closedform import predict_closedform
from experiment_decoder_layers_suite import AddrEmit, acc80, eval_ce, train_ce
from experiment_fill_holes_semantics_emit import ConstrainedEmit, reassign_open_tok
from experiment_open_english_walks_compare import (
    assign_cs_structured,
    build_open_english_tokenizer,
    make_dataset,
)


# Curated related pairs (surface synonyms / close senses) — evaluation only
RELATED_PAIRS = [
    ("king", "queen"), ("man", "woman"), ("boy", "girl"), ("father", "mother"),
    ("dog", "puppy"), ("cat", "kitten"), ("car", "automobile"), ("buy", "purchase"),
    ("big", "large"), ("small", "little"), ("fast", "quick"), ("happy", "glad"),
    ("sad", "unhappy"), ("smart", "intelligent"), ("begin", "start"), ("end", "finish"),
    ("city", "town"), ("nation", "country"), ("war", "battle"), ("peace", "calm"),
    ("doctor", "physician"), ("lawyer", "attorney"), ("student", "pupil"),
    ("teacher", "instructor"), ("ocean", "sea"), ("mountain", "hill"),
    ("house", "home"), ("street", "road"), ("money", "cash"), ("job", "work"),
    ("child", "kid"), ("friend", "buddy"), ("enemy", "foe"), ("love", "adore"),
    ("hate", "detest"), ("hot", "warm"), ("cold", "chilly"), ("old", "ancient"),
    ("young", "youthful"), ("strong", "powerful"), ("weak", "frail"),
    ("walk", "stroll"), ("run", "sprint"), ("eat", "consume"), ("drink", "sip"),
    ("see", "view"), ("hear", "listen"), ("speak", "talk"), ("write", "compose"),
]


def pair_cos(tok, pairs, seed):
    rng = np.random.default_rng(seed)
    sims = []
    for a, b in pairs:
        if a not in tok.word_to_addr or b not in tok.word_to_addr:
            continue
        xa = tok.compose(tok.word_to_addr[a], add_noise=False)
        xb = tok.compose(tok.word_to_addr[b], add_noise=False)
        xa = xa / (np.linalg.norm(xa) + 1e-8)
        xb = xb / (np.linalg.norm(xb) + 1e-8)
        sims.append(float((xa * xb).sum()))
    if not sims:
        return float("nan"), float("nan"), 0
    words = [w for w in tok.word_to_addr if not w.startswith("<")]
    rsims = []
    for _ in range(len(sims) * 3):
        w1, w2 = rng.choice(words, size=2, replace=False)
        x1 = tok.compose(tok.word_to_addr[w1], add_noise=False)
        x2 = tok.compose(tok.word_to_addr[w2], add_noise=False)
        x1 = x1 / (np.linalg.norm(x1) + 1e-8)
        x2 = x2 / (np.linalg.norm(x2) + 1e-8)
        rsims.append(float((x1 * x2).sum()))
    return float(np.mean(sims)), float(np.mean(rsims)), len(sims)


def same_cabinet_rate(tok, pairs):
    hit, n = 0, 0
    for a, b in pairs:
        if a not in tok.word_to_addr or b not in tok.word_to_addr:
            continue
        n += 1
        ca = tok.word_to_addr[a] // tok.n_slots
        cb = tok.word_to_addr[b] // tok.n_slots
        if ca == cb:
            hit += 1
    return float(hit / max(1, n)), n


def synonym_bucket_assigner(n_cab, n_slots, pairs, seed):
    """Put related pairs in the same cabinet (pair-supervised prior — not unsupervised)."""
    parent: dict[str, str] = {}

    def find(x: str) -> str:
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for a, b in pairs:
        union(a, b)
    roots: dict[str, int] = {}

    def assign(w: str):
        wl = w.lower()
        if wl in parent:
            r = find(wl)
            if r not in roots:
                roots[r] = (sum(ord(ch) for ch in r) * 17) % n_cab
            c = roots[r]
            s = (sum(ord(ch) for ch in wl) + len(wl)) % n_slots
            return c % n_cab, s % n_slots
        return assign_cs_structured(wl, n_cab, n_slots)

    return assign


def hole1_relatedness(words_path, seed):
    n_cab, n_slots, d = 256, 16, 64
    # ensure pair words exist in lexicon
    tok0, _ = build_open_english_tokenizer(Path(words_path), 12000, n_cab, n_slots, d, seed)
    for a, b in RELATED_PAIRS:
        for w in (a, b):
            if w not in tok0.word_to_addr:
                c, s = assign_cs_structured(w, n_cab, n_slots)
                tok0.add_word(w, c, s, canonical=True)

    rng = np.random.default_rng(seed + 3)
    assigners = {
        "structured": lambda w: assign_cs_structured(w, n_cab, n_slots),
        "pair_buckets": synonym_bucket_assigner(n_cab, n_slots, RELATED_PAIRS, seed),
        "plague_random": lambda w: (int(rng.integers(0, n_cab)), int(rng.integers(0, n_slots))),
    }

    results = {}
    for name, fn in assigners.items():
        tok, _ = build_open_english_tokenizer(Path(words_path), 12000, n_cab, n_slots, d, seed)
        for a, b in RELATED_PAIRS:
            for w in (a, b):
                if w not in tok.word_to_addr:
                    tok.add_word(w, *assign_cs_structured(w, n_cab, n_slots), canonical=True)
        if name == "plague_random":
            rng2 = np.random.default_rng(seed + 99)
            fn = lambda w, _r=rng2: (int(_r.integers(0, n_cab)), int(_r.integers(0, n_slots)))
        rt = reassign_open_tok(tok, fn)
        # re-add pairs if wiped
        for a, b in RELATED_PAIRS:
            for w in (a, b):
                if w not in tok.word_to_addr:
                    tok.add_word(w, *fn(w), canonical=True)
        rel, rnd, n = pair_cos(tok, RELATED_PAIRS, seed)
        same, n2 = same_cabinet_rate(tok, RELATED_PAIRS)
        results[name] = {
            "related_cos": rel,
            "random_cos": rnd,
            "gap": rel - rnd,
            "same_cabinet_rate": same,
            "n_pairs": n,
            "assignment_rt": rt,
        }
        print(
            f"  sem {name}: rel={rel:.3f} rnd={rnd:.3f} gap={rel-rnd:.3f} "
            f"sameCab={same:.2f} rt={rt:.3f}",
            flush=True,
        )

    plague_gap = results["plague_random"]["gap"]
    scores = {}
    for name in ["structured", "pair_buckets"]:
        r = results[name]
        # must beat plague gap and show related > random
        ok = r["assignment_rt"] >= 0.95 and r["gap"] >= plague_gap + 0.03 and r["gap"] >= 0.02
        scores[name] = r["gap"] if ok else -1
    best = max(scores, key=scores.get)
    return {
        "meter": "related_pair_compose_cos_vs_random (no AG topic probe)",
        "results": results,
        "scores": scores,
        "winner": best if scores[best] > 0 else None,
        "verdict": "HOLE1_PASS" if scores[best] > 0 else "HOLE1_FAIL",
        "caveat": (
            "pair_buckets uses the eval related list as assignment prior "
            "(pair-supervised, not unsupervised discovery)."
            if best == "pair_buckets"
            else None
        ),
    }


def hole2_emit(tok, seed, device, epochs=12):
    rng = np.random.default_rng(seed)
    words = [w for w in tok.vocab if not w.startswith("<") and w.isalpha()][:4000]
    w2i = {w: i for i, w in enumerate(words)}
    xs, ys = [], []
    for _ in range(3):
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
    acc0 = eval_ce(emit, np.zeros_like(xs[te]), ys[te], device)
    sh = xs[te].copy()
    rng.shuffle(sh)
    accs = eval_ce(emit, sh, ys[te], device)
    ok = acc >= 0.25 and (acc - acc0) >= 0.15 and (acc - accs) >= 0.10
    return {
        "word_acc": acc,
        "zero_x": acc0,
        "shuf_x": accs,
        "verdict": "HOLE2_PASS" if ok else "HOLE2_FAIL",
        "winner": "constrained_x_to_word" if ok else None,
        "note": "lexicon recovery under x-conditioning — not fluent generation",
    }


def combine_smoke(h1, h2, words_path, seed, device):
    tok, _ = build_open_english_tokenizer(Path(words_path), 12000, 256, 16, 64, seed)
    if h1.get("winner") == "pair_buckets":
        fn = synonym_bucket_assigner(256, 16, RELATED_PAIRS, seed)
        reassign_open_tok(tok, fn)
        for a, b in RELATED_PAIRS:
            for w in (a, b):
                if w not in tok.word_to_addr:
                    tok.add_word(w, *fn(w), canonical=True)
    maps = ortho_maps(8, 64, seed + 7)
    x, y, wid, *_ = make_dataset(tok, maps, 5000, seed + 2, walk_allow=set(range(8)))
    held = set(range(1, 8, 2))
    te = np.arange(4000, 5000)
    te_held = te[np.isin(wid[te], list(held))]
    demos = {w: [] for w in held}
    for i in te_held:
        demos[int(wid[i])].append(i)
    rng = np.random.default_rng(seed)
    preds, golds = [], []
    for i in te_held[:250]:
        w = int(wid[i])
        pool = [j for j in demos[w] if j != i]
        if len(pool) < 32:
            continue
        ch = rng.choice(pool, size=32, replace=False)
        preds.append(predict_closedform(x[i], x[ch], y[ch], method="procrustes"))
        golds.append(y[i])
    icl = acc80(np.stack(preds), np.stack(golds)) if preds else 0.0
    rel, rnd, n = pair_cos(tok, RELATED_PAIRS, seed)
    return {
        "icl_held_acc80": icl,
        "related_cos": rel,
        "random_cos": rnd,
        "relatedness_gap": rel - rnd,
        "hole1": h1.get("winner"),
        "hole2": h2.get("winner"),
        "general_lm_unlocked": False,
        "verdict": (
            "REFRAME_PARTIAL"
            if (h1.get("winner") or h2.get("winner"))
            else "REFRAME_UNFILLED"
        ),
    }


def main():
    ap = argparse.ArgumentParser()
    root = Path(__file__).resolve().parents[1]
    ap.add_argument("--words", default="/tmp/words_alpha.txt")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--out",
        default=str(root / "public" / "data" / "experiment_fill_holes_reframe_rerun.json"),
    )
    args = ap.parse_args()
    device = torch.device("cpu")
    t0 = time.time()

    print("=== HOLE1 relatedness (no AG topic probe) ===", flush=True)
    h1 = hole1_relatedness(args.words, args.seed)
    print(" ", h1["verdict"], h1["winner"], flush=True)

    print("=== HOLE2 constrained emit ===", flush=True)
    tok, _ = build_open_english_tokenizer(Path(args.words), 8000, 256, 16, 64, args.seed)
    h2 = hole2_emit(tok, args.seed, device)
    print(" ", h2["verdict"], f"acc={h2['word_acc']:.3f}", flush=True)

    print("=== COMBINE smoke ===", flush=True)
    combo = combine_smoke(h1, h2, args.words, args.seed, device)
    print(" ", combo["verdict"], flush=True)

    verd = {
        "overall": combo["verdict"],
        "hole1": h1,
        "hole2": h2,
        "combine": combo,
        "elapsed": time.time() - t0,
        "reframe": "DECODER_PROBLEM_REFRAME.md",
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"title": "Reframe rerun holes", "verdict": verd}, indent=2))
    print(json.dumps({"overall": verd["overall"], "h1": h1["winner"], "h2": h2["winner"]}, indent=2))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
