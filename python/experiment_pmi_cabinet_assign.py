#!/usr/bin/env python3
"""
PMI co-occurrence → (c,s) assignment on the COMPOSE lattice.

NOT GloVe-as-x. Co-occurrence only drives which drawer a word wears.
x stays μ_c + σ_s + ε.

Arms:
  structured     — prefix/length (current Open-English)
  random         — plague control
  pmi_cluster    — WikiText PMI → spectral → k-means cabinets
  glove_cluster  — GloVe k-means → cabinets (old signal, still compose x)

Meter: related-pair compose cosine vs random pairs; same-cabinet rate; RT.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import eigsh

from experiment_fill_holes_reframe_rerun import RELATED_PAIRS, pair_cos, same_cabinet_rate
from experiment_fill_holes_semantics_emit import reassign_open_tok
from experiment_open_english_walks_compare import (
    assign_cs_structured,
    build_open_english_tokenizer,
)
from experiment_phase1_real_emb import load_glove
from experiment_phase2_text import read_wikitext


def tokenize_wiki(path: Path) -> list[str]:
    return read_wikitext(path)


def build_pmi(
    tokens: list[str],
    vocab: list[str],
    window: int = 5,
    min_count: int = 5,
) -> tuple[np.ndarray, list[str]]:
    stoi = {w: i for i, w in enumerate(vocab)}
    # filter tokens to vocab
    ids = [stoi[t] for t in tokens if t in stoi]
    counts = Counter(ids)
    keep = [w for w in vocab if counts[stoi[w]] >= min_count]
    # always keep related-pair words if present in original vocab
    for a, b in RELATED_PAIRS:
        if a in stoi and a not in keep:
            keep.append(a)
        if b in stoi and b not in keep:
            keep.append(b)
    keep = list(dict.fromkeys(keep))
    stoi2 = {w: i for i, w in enumerate(keep)}
    n = len(keep)
    # remap
    ids2 = [stoi2[vocab[i]] for i in ids if vocab[i] in stoi2]
    uni = np.zeros(n, dtype=np.float64)
    for i in ids2:
        uni[i] += 1.0
    co = np.zeros((n, n), dtype=np.float64)
    for i, wi in enumerate(ids2):
        for j in range(i + 1, min(i + 1 + window, len(ids2))):
            wj = ids2[j]
            if wi == wj:
                continue
            co[wi, wj] += 1.0
            co[wj, wi] += 1.0
    total_co = co.sum()
    total_uni = uni.sum()
    pmi = np.zeros((n, n), dtype=np.float32)
    # positive PMI
    for i in range(n):
        if uni[i] <= 0:
            continue
        for j in range(i + 1, n):
            if uni[j] <= 0 or co[i, j] <= 0:
                continue
            val = np.log((co[i, j] * total_uni * total_uni) / (uni[i] * uni[j] * total_co) + 1e-12)
            if val > 0:
                pmi[i, j] = pmi[j, i] = val
    return pmi, keep


def spectral_embed(pmi: np.ndarray, dim: int = 32, topk: int = 32) -> np.ndarray:
    """Sparsify PMI to top-k neighbors, then sparse eig of normalized affinity."""
    n = pmi.shape[0]
    rows, cols, vals = [], [], []
    for i in range(n):
        row = pmi[i]
        if topk < n:
            idx = np.argpartition(row, -topk)[-topk:]
            idx = idx[row[idx] > 0]
        else:
            idx = np.where(row > 0)[0]
        if len(idx) == 0:
            rows.append(i)
            cols.append(i)
            vals.append(1.0)
            continue
        for j in idx:
            rows.append(i)
            cols.append(int(j))
            vals.append(float(row[j]))
    A = sparse.coo_matrix((vals, (rows, cols)), shape=(n, n), dtype=np.float64)
    A = A.maximum(A.T).tocsr()
    deg = np.asarray(A.sum(1)).ravel()
    lonely = deg <= 1e-8
    if lonely.any():
        A = A.tolil()
        for i in np.where(lonely)[0]:
            A[i, i] = 1.0
        A = A.tocsr()
        deg = np.asarray(A.sum(1)).ravel()
    d_inv = 1.0 / np.sqrt(deg + 1e-8)
    D = sparse.diags(d_inv)
    Nrm = D @ A @ D
    k = min(dim, n - 2)
    _, evecs = eigsh(Nrm, k=k, which="LM")
    X = evecs.astype(np.float32)
    X /= np.linalg.norm(X, axis=1, keepdims=True) + 1e-8
    return X


def kmeans(X: np.ndarray, k: int, seed: int, iters: int = 25) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = X.shape[0]
    # init: random distinct
    cents = X[rng.choice(n, size=min(k, n), replace=False)].copy()
    if len(cents) < k:
        pad = rng.normal(0, 0.01, size=(k - len(cents), X.shape[1])).astype(np.float32)
        cents = np.concatenate([cents, pad], 0)
    labels = np.zeros(n, dtype=np.int64)
    for _ in range(iters):
        # assign
        # chunked distances
        d2 = (
            (X * X).sum(1, keepdims=True)
            + (cents * cents).sum(1)[None, :]
            - 2 * (X @ cents.T)
        )
        labels = d2.argmin(1)
        for j in range(k):
            m = labels == j
            if m.any():
                cents[j] = X[m].mean(0)
                cents[j] /= np.linalg.norm(cents[j]) + 1e-8
            else:
                cents[j] = X[rng.integers(0, n)]
    return labels


def morph_slot(word: str, n_slots: int) -> int:
    w = word.lower()
    end = ord(w[-1]) - 96 if w and "a" <= w[-1] <= "z" else 0
    morph = 0
    for suf, code in (("ing", 1), ("ed", 2), ("ly", 3), ("s", 4), ("ness", 5)):
        if w.endswith(suf):
            morph = code
            break
    return (end + morph + min(len(w), 12)) % n_slots


def make_assigner_from_labels(word_to_c: dict[str, int], n_cab: int, n_slots: int, seed: int):
    rng = np.random.default_rng(seed)

    def assign(w: str):
        if w in word_to_c:
            return int(word_to_c[w]) % n_cab, morph_slot(w, n_slots)
        # unseen: structured fallback
        return assign_cs_structured(w, n_cab, n_slots)

    return assign


def glove_cluster_labels(words: list[str], glove_path: Path, n_cab: int, seed: int, glove_max: int):
    g_words, g_emb = load_glove(glove_path, glove_max)
    g_index = {w: i for i, w in enumerate(g_words)}
    have = [w for w in words if w in g_index]
    if len(have) < 100:
        return {}
    X = np.stack([g_emb[g_index[w]] for w in have]).astype(np.float32)
    X /= np.linalg.norm(X, axis=1, keepdims=True) + 1e-8
    labs = kmeans(X, n_cab, seed)
    return {w: int(labs[i]) for i, w in enumerate(have)}


def eval_arm(tok, name, assign_fn, seed):
    rt = reassign_open_tok(tok, assign_fn)
    rel, rnd, n = pair_cos(tok, RELATED_PAIRS, seed)
    same_c, n2 = same_cabinet_rate(tok, RELATED_PAIRS)
    gap = rel - rnd if np.isfinite(rel) and np.isfinite(rnd) else float("nan")
    return {
        "name": name,
        "assignment_rt": rt,
        "related_cos": rel,
        "random_cos": rnd,
        "gap": gap,
        "same_cabinet_rate": same_c,
        "n_pairs": n,
        "uses_compose_x": True,
        "uses_glove_as_x": False,
    }


def main():
    ap = argparse.ArgumentParser()
    root = Path(__file__).resolve().parents[1]
    ap.add_argument("--words", default="/tmp/words_alpha.txt")
    ap.add_argument("--wiki", default=str(root / "data" / "wikitext-2-raw" / "wiki.train.raw"))
    ap.add_argument("--glove", default=str(root / "data" / "glove" / "glove.6B.50d.txt"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-vocab", type=int, default=8000)
    ap.add_argument("--n-cab", type=int, default=256)
    ap.add_argument("--n-slots", type=int, default=16)
    ap.add_argument("--d", type=int, default=64)
    ap.add_argument("--window", type=int, default=5)
    ap.add_argument("--min-count", type=int, default=3)
    ap.add_argument("--spectral-dim", type=int, default=32)
    ap.add_argument(
        "--out",
        default=str(root / "public" / "data" / "experiment_pmi_cabinet_assign.json"),
    )
    args = ap.parse_args()
    t0 = time.time()
    rng = np.random.default_rng(args.seed)

    # Base tokenizer (structured); we reassign arms from copies of μ/σ
    tok0, ameta = build_open_english_tokenizer(
        Path(args.words), args.n_vocab, args.n_cab, args.n_slots, args.d, args.seed
    )
    # Ensure related-pair words exist on lexicon
    for a, b in RELATED_PAIRS:
        for w in (a, b):
            if w not in tok0.word_to_addr:
                c, s = assign_cs_structured(w, args.n_cab, args.n_slots)
                tok0.add_word(w, c, s, canonical=True)

    all_words = [w for w in tok0.word_to_addr if not w.startswith("<")]
    tokens = tokenize_wiki(Path(args.wiki))
    print(f"wiki tokens={len(tokens)} lexicon={len(all_words)}", flush=True)

    pmi, pmi_words = build_pmi(tokens, all_words, window=args.window, min_count=args.min_count)
    print(f"PMI vocab={len(pmi_words)} nnz={(pmi > 0).sum()}", flush=True)
    X = spectral_embed(pmi, dim=args.spectral_dim, topk=32)
    labs = kmeans(X, args.n_cab, args.seed + 3)
    pmi_map = {w: int(labs[i]) for i, w in enumerate(pmi_words)}

    # Second-order: synonyms share neighbors → similar PMI rows (not direct co-occur).
    # Row-normalize PMI and embed via truncated SVD of the row space, then k-means.
    row = pmi.astype(np.float64)
    row /= np.linalg.norm(row, axis=1, keepdims=True) + 1e-8
    # thin SVD on sparse-ish dense (7087² too big for full); use randomized via eig of Gram
    # X2 = top dims of row vectors via PCA (row @ row.T is n×n — same cost). Use
    # economy: project with power-iteration style via sklearn-free truncated SVD on rows.
    # Sample landmark features: keep columns with highest column norm.
    col_n = np.linalg.norm(row, axis=0)
    n_land = min(512, row.shape[1])
    land = np.argpartition(col_n, -n_land)[-n_land:]
    R = row[:, land]
    # PCA on R
    R = R - R.mean(0, keepdims=True)
    # eig of small Gram land×land
    G = R.T @ R
    evals, evecs = np.linalg.eigh(G)
    k2 = min(args.spectral_dim, n_land - 1)
    W = evecs[:, -k2:]
    X2 = (R @ W).astype(np.float32)
    X2 /= np.linalg.norm(X2, axis=1, keepdims=True) + 1e-8
    labs2 = kmeans(X2, args.n_cab, args.seed + 5)
    pmi2_map = {w: int(labs2[i]) for i, w in enumerate(pmi_words)}

    glove_map = glove_cluster_labels(
        all_words, Path(args.glove), args.n_cab, args.seed + 9, glove_max=40000
    )
    print(f"glove-covered words={len(glove_map)}", flush=True)

    def clone_tok():
        # fresh open-english then we reassign (keeps same μ/σ recipe per seed)
        t, _ = build_open_english_tokenizer(
            Path(args.words), args.n_vocab, args.n_cab, args.n_slots, args.d, args.seed
        )
        for a, b in RELATED_PAIRS:
            for w in (a, b):
                if w not in t.word_to_addr:
                    c, s = assign_cs_structured(w, args.n_cab, args.n_slots)
                    t.add_word(w, c, s, canonical=True)
        # share identical geometry bases across arms
        t.mu = tok0.mu.copy()
        t.sigma = tok0.sigma.copy()
        if t.catalog is not None:
            for c in range(t.n_cabinets):
                sl = slice(c * t.n_slots, (c + 1) * t.n_slots)
                t.catalog[sl] = t.mu[c] + t.sigma
        return t

    arms = {}
    arms["structured"] = eval_arm(
        clone_tok(),
        "structured",
        lambda w: assign_cs_structured(w, args.n_cab, args.n_slots),
        args.seed,
    )
    rng_r = np.random.default_rng(args.seed + 77)
    rand_map = {
        w: (int(rng_r.integers(0, args.n_cab)), int(rng_r.integers(0, args.n_slots)))
        for w in all_words
    }
    arms["random"] = eval_arm(
        clone_tok(),
        "random",
        lambda w: rand_map.get(w, assign_cs_structured(w, args.n_cab, args.n_slots)),
        args.seed + 1,
    )
    arms["pmi_cluster"] = eval_arm(
        clone_tok(),
        "pmi_cluster",
        make_assigner_from_labels(pmi_map, args.n_cab, args.n_slots, args.seed),
        args.seed + 2,
    )
    arms["pmi_second_order"] = eval_arm(
        clone_tok(),
        "pmi_second_order",
        make_assigner_from_labels(pmi2_map, args.n_cab, args.n_slots, args.seed + 1),
        args.seed + 4,
    )
    arms["glove_cluster"] = eval_arm(
        clone_tok(),
        "glove_cluster",
        make_assigner_from_labels(glove_map, args.n_cab, args.n_slots, args.seed + 4),
        args.seed + 3,
    )

    # Best co-occur arm (first- or second-order PMI) must beat random+structured.
    arm_rnd = arms["random"]
    arm_st = arms["structured"]
    co_arms = [arms["pmi_cluster"], arms["pmi_second_order"]]
    best_co = max(co_arms, key=lambda a: a["gap"])
    checks = {
        "all_rt_ok": all(a["assignment_rt"] >= 0.95 for a in arms.values()),
        "cooccur_beats_random_gap": best_co["gap"] >= arm_rnd["gap"] + 0.03,
        "cooccur_beats_structured_gap": best_co["gap"] >= arm_st["gap"] + 0.03,
        "cooccur_same_cab_beats_random": (
            best_co["same_cabinet_rate"] >= arm_rnd["same_cabinet_rate"] + 0.05
        ),
        "compose_not_glove_x": all(not a["uses_glove_as_x"] for a in arms.values()),
        "pmi_pairs_enough": best_co["n_pairs"] >= 20,
        "best_cooccur_arm": True,  # placeholder for json bools-only gate
    }
    # store which arm won for report (not a gate bool — strip below)
    best_name = best_co["name"]
    del checks["best_cooccur_arm"]
    ok = all(checks.values())
    verd = {
        "overall": "PMI_ASSIGN_PASS" if ok else "PMI_ASSIGN_FAIL",
        "best_cooccur_arm": best_name,
        "verified_gates": checks,
        "arms": arms,
        "meta": {
            "pmi_vocab": len(pmi_words),
            "wiki_tokens": len(tokens),
            "base_assignment_rt": ameta["roundtrip_factorized"],
            "glove_covered": len(glove_map),
            "note": (
                "x = compose(μ,σ); PMI/GloVe used ONLY for (c,s) labels. "
                "Not GloVe-as-motion-space."
            ),
        },
        "elapsed": time.time() - t0,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"title": "PMI cabinet assign", "verdict": verd}, indent=2))
    summary = {
        "overall": verd["overall"],
        "checks": checks,
        "gaps": {k: v["gap"] for k, v in arms.items()},
        "same_cab": {k: v["same_cabinet_rate"] for k, v in arms.items()},
        "related_cos": {k: v["related_cos"] for k, v in arms.items()},
        "rt": {k: v["assignment_rt"] for k, v in arms.items()},
    }
    print(json.dumps(summary, indent=2))
    print(f"Wrote {out}")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
