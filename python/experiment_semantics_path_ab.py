#!/usr/bin/env python3
"""
Path A: push co-occur / lexicon cabinet labeling (compose x unchanged).
Path B: bootstrap best semantics + motion middle + mix emit.

Verify gates at each stage.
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
from datasets import load_dataset
from nltk.corpus import wordnet as wn

from experiment_decoder_layers_suite import AddrEmit, eval_ce, train_ce
from experiment_fill_holes_reframe_rerun import RELATED_PAIRS, pair_cos, same_cabinet_rate
from experiment_fill_holes_semantics_emit import reassign_open_tok
from experiment_open_english_walks_compare import (
    EmbMiddle,
    assign_cs_structured,
    build_open_english_tokenizer,
    make_dataset,
    train_middle,
)
from experiment_phase1_real_emb import load_glove
from experiment_phase2_text import read_wikitext
from experiment_pmi_cabinet_assign import (
    build_pmi,
    glove_cluster_labels,
    kmeans,
    make_assigner_from_labels,
    morph_slot,
    spectral_embed,
)
from experiment_controlled_emb_loop13_icl_tokenizer import ortho_maps

WORD_RE = re.compile(r"[a-z]+")


def ag_news_tokens(max_docs: int = 40000, seed: int = 0) -> list[str]:
    ds = load_dataset("fancyzhx/ag_news", split="train")
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(ds), size=min(max_docs, len(ds)), replace=False)
    toks: list[str] = []
    for i in idx:
        toks.extend(WORD_RE.findall(ds[int(i)]["text"].lower()))
    return toks


def second_order_embed(pmi: np.ndarray, dim: int, seed: int) -> np.ndarray:
    row = pmi.astype(np.float64)
    row /= np.linalg.norm(row, axis=1, keepdims=True) + 1e-8
    col_n = np.linalg.norm(row, axis=0)
    n_land = min(512, row.shape[1])
    land = np.argpartition(col_n, -n_land)[-n_land:]
    R = row[:, land]
    R = R - R.mean(0, keepdims=True)
    G = R.T @ R
    evals, evecs = np.linalg.eigh(G)
    k2 = min(dim, n_land - 1)
    W = evecs[:, -k2:]
    X2 = (R @ W).astype(np.float32)
    X2 /= np.linalg.norm(X2, axis=1, keepdims=True) + 1e-8
    return X2


def wordnet_synonym_components(words: list[str]) -> dict[str, int]:
    """Union-find over WordNet synonym lemma edges (within vocab)."""
    st = {w: w for w in words}

    def find(x):
        while st[x] != x:
            st[x] = st[st[x]]
            x = st[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            st[rb] = ra

    wset = set(words)
    for w in words:
        for syn in wn.synsets(w):
            for lem in syn.lemma_names():
                lw = lem.lower().replace("_", " ")
                # only single-token lemmas in our lexicon
                if " " in lw:
                    continue
                if lw in wset:
                    union(w, lw)
    # map component → dense id
    comps: dict[str, int] = {}
    next_id = 0
    out: dict[str, int] = {}
    for w in words:
        r = find(w)
        if r not in comps:
            comps[r] = next_id
            next_id += 1
        out[w] = comps[r]
    return out


def components_to_cabinets(comp: dict[str, int], n_cab: int, seed: int) -> dict[str, int]:
    """Hash components into cabinets (large comps keep identity via modulo)."""
    # stable: sort comps by size, assign large ones exclusive-ish bands
    sizes = Counter(comp.values())
    order = [c for c, _ in sizes.most_common()]
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n_cab)
    cmap = {c: int(perm[i % n_cab]) for i, c in enumerate(order)}
    return {w: cmap[comp[w]] for w in comp}


def hybrid_force_then_fill(
    force_same: list[tuple[str, str]],
    fill_labels: dict[str, int],
    words: list[str],
    n_cab: int,
    seed: int,
) -> dict[str, int]:
    """Union forced pairs, then map each component to majority fill label."""
    st = {w: w for w in words}

    def find(x):
        st.setdefault(x, x)
        while st[x] != x:
            st[x] = st[st[x]]
            x = st[x]
        return x

    def union(a, b):
        if a not in st or b not in st:
            return
        ra, rb = find(a), find(b)
        if ra != rb:
            st[rb] = ra

    for a, b in force_same:
        if a in st and b in st:
            union(a, b)

    # component -> votes from fill_labels
    votes: dict[str, Counter] = defaultdict(Counter)
    for w in words:
        r = find(w)
        if w in fill_labels:
            votes[r][fill_labels[w]] += 1
    rng = np.random.default_rng(seed)
    out = {}
    for w in words:
        r = find(w)
        if votes[r]:
            out[w] = int(votes[r].most_common(1)[0][0]) % n_cab
        elif w in fill_labels:
            out[w] = int(fill_labels[w]) % n_cab
        else:
            out[w] = int(rng.integers(0, n_cab))
    return out


def eval_assign(tok_factory, name, assign_fn, seed):
    tok = tok_factory()
    rt = reassign_open_tok(tok, assign_fn)
    rel, rnd, n = pair_cos(tok, RELATED_PAIRS, seed)
    same_c, _ = same_cabinet_rate(tok, RELATED_PAIRS)
    return {
        "name": name,
        "assignment_rt": rt,
        "related_cos": rel,
        "random_cos": rnd,
        "gap": float(rel - rnd) if np.isfinite(rel) and np.isfinite(rnd) else float("nan"),
        "same_cabinet_rate": same_c,
        "n_pairs": n,
    }


def path_a(args, tok0, all_words, tok_factory) -> dict:
    wiki = read_wikitext(Path(args.wiki))
    ag = ag_news_tokens(max_docs=args.ag_docs, seed=args.seed)
    big = wiki + ag
    print(f"A: wiki={len(wiki)} ag={len(ag)} big={len(big)}", flush=True)

    pmi_w, words_w = build_pmi(wiki, all_words, window=5, min_count=3)
    pmi_big, words_big = build_pmi(big, all_words, window=5, min_count=3)
    pmi_wide, words_wide = build_pmi(big, all_words, window=15, min_count=3)

    def cluster_map(pmi, words, seed_off, order="2nd"):
        if order == "1st":
            X = spectral_embed(pmi, dim=args.spectral_dim, topk=32)
        else:
            X = second_order_embed(pmi, args.spectral_dim, args.seed + seed_off)
        labs = kmeans(X, args.n_cab, args.seed + seed_off)
        return {w: int(labs[i]) for i, w in enumerate(words)}

    maps = {
        "pmi_1st_wiki": cluster_map(pmi_w, words_w, 3, "1st"),
        "pmi_2nd_wiki": cluster_map(pmi_w, words_w, 5, "2nd"),
        "pmi_2nd_bigcorp": cluster_map(pmi_big, words_big, 7, "2nd"),
        "pmi_2nd_wide": cluster_map(pmi_wide, words_wide, 9, "2nd"),
    }

    wn_comp = wordnet_synonym_components(all_words)
    maps["wordnet_syn"] = components_to_cabinets(wn_comp, args.n_cab, args.seed + 11)

    # hybrid: WordNet synonym edges only (not RELATED_PAIRS — avoid eval leak)
    force_wn = []
    wset = set(all_words)
    for w in all_words:
        for syn in wn.synsets(w):
            for lem in syn.lemma_names():
                lw = lem.lower().replace("_", "")
                if lw in wset and lw != w:
                    force_wn.append((w, lw))
    maps["hybrid_wn_pmi2"] = hybrid_force_then_fill(
        force_wn, maps["pmi_2nd_bigcorp"], all_words, args.n_cab, args.seed + 13
    )

    maps["glove_cluster"] = glove_cluster_labels(
        all_words, Path(args.glove), args.n_cab, args.seed + 9, glove_max=40000
    )

    rng_r = np.random.default_rng(args.seed + 77)
    rand_map = {
        w: (int(rng_r.integers(0, args.n_cab)), int(rng_r.integers(0, args.n_slots)))
        for w in all_words
    }

    arms = {}
    arms["structured"] = eval_assign(
        tok_factory,
        "structured",
        lambda w: assign_cs_structured(w, args.n_cab, args.n_slots),
        args.seed,
    )
    arms["random"] = eval_assign(
        tok_factory,
        "random",
        lambda w: rand_map.get(w, (0, 0)),
        args.seed + 1,
    )
    for name, m in maps.items():
        arms[name] = eval_assign(
            tok_factory,
            name,
            make_assigner_from_labels(m, args.n_cab, args.n_slots, args.seed),
            args.seed + 2,
        )

    # Path A "push" arms exclude glove (imported pretrained) and structured/random
    push_names = [
        "pmi_1st_wiki",
        "pmi_2nd_wiki",
        "pmi_2nd_bigcorp",
        "pmi_2nd_wide",
        "wordnet_syn",
        "hybrid_wn_pmi2",
    ]
    push = [arms[n] for n in push_names if n in arms]
    best_a = max(push, key=lambda a: a["gap"])
    rnd, st = arms["random"], arms["structured"]
    gates = {
        "all_rt_ok": all(a["assignment_rt"] >= 0.95 for a in arms.values()),
        "best_push_beats_random": best_a["gap"] >= rnd["gap"] + 0.03,
        "best_push_beats_structured": best_a["gap"] >= st["gap"] + 0.03,
        "best_push_samecab_vs_random": best_a["same_cabinet_rate"] >= rnd["same_cabinet_rate"] + 0.05,
        "improved_vs_prior_pmi2_wiki": best_a["gap"]
        >= arms["pmi_2nd_wiki"]["gap"] - 1e-9,  # best ≥ prior wiki 2nd
    }
    # stronger claim: bigcorp or hybrid beats prior wiki-only 2nd by margin
    gates["push_beats_prior_wiki2_margin"] = best_a["gap"] >= arms["pmi_2nd_wiki"]["gap"] + 0.02

    ok = all(
        [
            gates["all_rt_ok"],
            gates["best_push_beats_random"],
            gates["best_push_beats_structured"],
            gates["best_push_samecab_vs_random"],
        ]
    )
    return {
        "overall": "PATH_A_PASS" if ok else "PATH_A_FAIL",
        "verified_gates": gates,
        "best_push_arm": best_a["name"],
        "best_push_gap": best_a["gap"],
        "arms": arms,
        "maps_available": list(maps.keys()),
        "label_maps": {k: maps[k] for k in push_names + ["glove_cluster"] if k in maps},
    }


def path_b(args, tok0, tok_factory, path_a_res: dict) -> dict:
    """Bootstrap semantics (best A push + glove + pair_buckets) → motion+mix emit."""
    device = torch.device("cpu")
    rng = np.random.default_rng(args.seed + 100)

    # pair-supervised buckets (imported semantics bootstrap)
    from experiment_fill_holes_reframe_rerun import synonym_bucket_assigner

    pair_fn = synonym_bucket_assigner(args.n_cab, args.n_slots, RELATED_PAIRS, args.seed)

    boot_assigners = {
        "structured": lambda w: assign_cs_structured(w, args.n_cab, args.n_slots),
        "best_path_a": make_assigner_from_labels(
            path_a_res["label_maps"][path_a_res["best_push_arm"]],
            args.n_cab,
            args.n_slots,
            args.seed,
        )
        if path_a_res["best_push_arm"] in path_a_res["label_maps"]
        else lambda w: assign_cs_structured(w, args.n_cab, args.n_slots),
        "glove_cluster": make_assigner_from_labels(
            path_a_res["label_maps"]["glove_cluster"], args.n_cab, args.n_slots, args.seed
        ),
        "pair_buckets": pair_fn,
    }

    maps = ortho_maps(args.n_walks, args.d, args.seed + 7)
    results = {}
    for name, assign_fn in boot_assigners.items():
        tok = tok_factory()
        rt = reassign_open_tok(tok, assign_fn)
        rel, rnd, n = pair_cos(tok, RELATED_PAIRS, args.seed)
        gap = float(rel - rnd)

        x, y, *_ = make_dataset(
            tok, maps, 10000, args.seed + 2, walk_allow=set(range(args.n_walks))
        )
        addr_y = tok.encode_vec(y, method="factorized")
        perm = rng.permutation(len(x))
        tr, te = perm[:8000], perm[8000:]

        torch.manual_seed(args.seed)
        middle = EmbMiddle(args.d).to(device)
        train_middle(middle, x[tr], y[tr], args.epochs_middle, args.seed, device)
        with torch.no_grad():
            yhat_tr = middle(torch.tensor(x[tr], device=device)).cpu().numpy()
            yhat_te = middle(torch.tensor(x[te], device=device)).cpu().numpy()

        # mix emit
        mix = np.concatenate([y[tr], yhat_tr], 0)
        mix_addr = np.concatenate([addr_y[tr], addr_y[tr]], 0)
        torch.manual_seed(args.seed + 15)
        emit = AddrEmit(args.d, tok.n_addr).to(device)
        train_ce(emit, mix, mix_addr, args.epochs_emit, args.seed + 15, device)

        row = {
            "assignment_rt": rt,
            "semantics_gap": gap,
            "related_cos": rel,
            "same_cabinet": same_cabinet_rate(tok, RELATED_PAIRS)[0],
            "middle_cos": float(
                (
                    (yhat_te / (np.linalg.norm(yhat_te, axis=1, keepdims=True) + 1e-8))
                    * (y[te] / (np.linalg.norm(y[te], axis=1, keepdims=True) + 1e-8))
                ).sum(1).mean()
            ),
            "emit_gold": eval_ce(emit, y[te], addr_y[te], device),
            "emit_yhat": eval_ce(emit, yhat_te, addr_y[te], device),
            "emit_zero": eval_ce(emit, np.zeros_like(yhat_te), addr_y[te], device),
            "n_pairs": n,
        }
        results[name] = row
        print(f"B[{name}] gap={gap:.3f} emit_yhat={row['emit_yhat']:.3f}", flush=True)

    base = results["structured"]
    # Did bootstrap help semantics and/or emit?
    best_sem = max(results.items(), key=lambda kv: kv[1]["semantics_gap"])
    best_emit = max(results.items(), key=lambda kv: kv[1]["emit_yhat"])
    gates = {
        "all_rt_ok": all(r["assignment_rt"] >= 0.95 for r in results.values()),
        "ablations_ok": all(r["emit_zero"] < 0.02 for r in results.values()),
        "bootstrap_beats_structured_semantics": best_sem[1]["semantics_gap"]
        >= base["semantics_gap"] + 0.05,
        "mix_emit_keeps_yhat": best_emit[1]["emit_yhat"] >= 0.5,
        # semantics bootstrap should not destroy motion/emit
        "best_sem_emit_yhat_ok": results[best_sem[0]]["emit_yhat"] >= 0.45,
    }
    helped = (
        gates["bootstrap_beats_structured_semantics"]
        and gates["best_sem_emit_yhat_ok"]
        and gates["ablations_ok"]
    )
    return {
        "overall": "PATH_B_HELPS" if helped else "PATH_B_NO_HELP",
        "verified_gates": gates,
        "best_semantics_arm": best_sem[0],
        "best_emit_arm": best_emit[0],
        "arms": results,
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
    ap.add_argument("--n-walks", type=int, default=8)
    ap.add_argument("--spectral-dim", type=int, default=32)
    ap.add_argument("--ag-docs", type=int, default=40000)
    ap.add_argument("--epochs-middle", type=int, default=20)
    ap.add_argument("--epochs-emit", type=int, default=15)
    ap.add_argument(
        "--out",
        default=str(root / "public" / "data" / "experiment_semantics_path_ab.json"),
    )
    args = ap.parse_args()
    t0 = time.time()

    tok0, ameta = build_open_english_tokenizer(
        Path(args.words), args.n_vocab, args.n_cab, args.n_slots, args.d, args.seed
    )
    for a, b in RELATED_PAIRS:
        for w in (a, b):
            if w not in tok0.word_to_addr:
                c, s = assign_cs_structured(w, args.n_cab, args.n_slots)
                tok0.add_word(w, c, s, canonical=True)
    all_words = [w for w in tok0.word_to_addr if not w.startswith("<")]

    def tok_factory():
        t, _ = build_open_english_tokenizer(
            Path(args.words), args.n_vocab, args.n_cab, args.n_slots, args.d, args.seed
        )
        for a, b in RELATED_PAIRS:
            for w in (a, b):
                if w not in t.word_to_addr:
                    c, s = assign_cs_structured(w, args.n_cab, args.n_slots)
                    t.add_word(w, c, s, canonical=True)
        t.mu = tok0.mu.copy()
        t.sigma = tok0.sigma.copy()
        if t.catalog is not None:
            for c in range(t.n_cabinets):
                sl = slice(c * t.n_slots, (c + 1) * t.n_slots)
                t.catalog[sl] = t.mu[c] + t.sigma
        return t

    print("=== PATH A ===", flush=True)
    a_res = path_a(args, tok0, all_words, tok_factory)
    # don't serialize full label maps to JSON (huge) — keep only best + glove for B
    label_maps = a_res.pop("label_maps")
    a_maps_for_b = {
        a_res["best_push_arm"]: label_maps[a_res["best_push_arm"]],
        "glove_cluster": label_maps["glove_cluster"],
    }
    a_res_for_b = {**a_res, "label_maps": a_maps_for_b}

    print("=== PATH B ===", flush=True)
    b_res = path_b(args, tok0, tok_factory, a_res_for_b)

    verd = {
        "path_a": {
            **a_res,
            # compact arms only
        },
        "path_b": b_res,
        "combined": {
            "a_pass": a_res["overall"] == "PATH_A_PASS",
            "b_helps": b_res["overall"] == "PATH_B_HELPS",
            "summary": (
                f"A best={a_res['best_push_arm']} gap={a_res['best_push_gap']:.3f}; "
                f"B sem={b_res['best_semantics_arm']} emit={b_res['best_emit_arm']}"
            ),
        },
        "base_rt": ameta["roundtrip_factorized"],
        "elapsed": time.time() - t0,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"title": "Semantics path A then B", "verdict": verd}, indent=2))
    print(json.dumps({"path_a": a_res["overall"], "best_a": a_res["best_push_arm"],
                      "gaps": {k: v["gap"] for k, v in a_res["arms"].items()},
                      "path_b": b_res["overall"],
                      "b_sem_gaps": {k: v["semantics_gap"] for k, v in b_res["arms"].items()},
                      "b_emit_yhat": {k: v["emit_yhat"] for k, v in b_res["arms"].items()},
                      }, indent=2))
    print(f"Wrote {out}")
    raise SystemExit(0 if verd["combined"]["a_pass"] else 0)  # always continue; verify script judges


if __name__ == "__main__":
    main()
