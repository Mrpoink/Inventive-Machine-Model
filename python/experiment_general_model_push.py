#!/usr/bin/env python3
"""
Push toward a general model across the four remaining gaps.
Verify each gap with explicit gates; report holes left.

Gap1 Scale labeling: WordNet+PMI2 hybrid on larger vocab; held-out pair meter
Gap2 Fluent emit: multi-step next-word from ŷ sequence; ablations must die
Gap3 Knowledge/long: T-step walk rollouts (cos@T, addr@T)
Gap4 Transfer: freeze μ/σ + middle/emit; register domain words; ICL vs no-ICL
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from nltk.corpus import wordnet as wn

from experiment_controlled_emb_loop13_icl_tokenizer import ortho_maps
from experiment_controlled_emb_loop14_icl_closedform import predict_closedform
from experiment_decoder_layers_suite import AddrEmit, eval_ce, train_ce
from experiment_fill_holes_reframe_rerun import RELATED_PAIRS, pair_cos, same_cabinet_rate
from experiment_fill_holes_semantics_emit import ConstrainedEmit, reassign_open_tok
from experiment_open_english_walks_compare import (
    EmbMiddle,
    assign_cs_structured,
    build_open_english_tokenizer,
    make_dataset,
    train_middle,
)
from experiment_phase2_text import read_wikitext
from experiment_pmi_cabinet_assign import build_pmi, kmeans, make_assigner_from_labels, morph_slot
from experiment_semantics_path_ab import (
    ag_news_tokens,
    hybrid_force_then_fill,
    second_order_embed,
)


def split_pairs(pairs, seed, hold_frac=0.3):
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(pairs))
    n_hold = max(1, int(len(pairs) * hold_frac))
    hold = [pairs[i] for i in idx[:n_hold]]
    use = [pairs[i] for i in idx[n_hold:]]
    return use, hold


def build_scaled_hybrid_map(all_words, n_cab, seed, wiki_path, ag_docs):
    wiki = read_wikitext(Path(wiki_path))
    ag = ag_news_tokens(max_docs=ag_docs, seed=seed)
    tokens = wiki + ag
    pmi, pmi_words = build_pmi(tokens, all_words, window=10, min_count=2)
    X = second_order_embed(pmi, 32, seed)
    labs = kmeans(X, n_cab, seed + 3)
    pmi_map = {w: int(labs[i]) for i, w in enumerate(pmi_words)}
    force_wn = []
    wset = set(all_words)
    for w in all_words:
        for syn in wn.synsets(w):
            for lem in syn.lemma_names():
                lw = lem.lower().replace("_", "")
                if lw in wset and lw != w:
                    force_wn.append((w, lw))
    return hybrid_force_then_fill(force_wn, pmi_map, all_words, n_cab, seed + 5), len(tokens), len(pmi_words)


def gap1_scale(tok0, all_words, args):
    use_pairs, hold_pairs = split_pairs(RELATED_PAIRS, args.seed)
    hybrid_map, n_tok, n_pmi = build_scaled_hybrid_map(
        all_words, args.n_cab, args.seed, args.wiki, args.ag_docs
    )
    # structured baseline on held-out pairs
    tok_s = clone_tok(tok0, args)
    reassign_open_tok(tok_s, lambda w: assign_cs_structured(w, args.n_cab, args.n_slots))
    rel_s, rnd_s, n_s = pair_cos(tok_s, hold_pairs, args.seed)
    gap_s = rel_s - rnd_s

    tok_h = clone_tok(tok0, args)
    rt = reassign_open_tok(
        tok_h, make_assigner_from_labels(hybrid_map, args.n_cab, args.n_slots, args.seed)
    )
    rel_h, rnd_h, n_h = pair_cos(tok_h, hold_pairs, args.seed)
    gap_h = rel_h - rnd_h
    same_h, _ = same_cabinet_rate(tok_h, hold_pairs)
    # also full-list for continuity
    rel_full, rnd_full, n_full = pair_cos(tok_h, RELATED_PAIRS, args.seed)

    gates = {
        "rt_ok": rt >= 0.95,
        "heldout_beats_structured": gap_h >= gap_s + 0.05,
        "heldout_pairs_enough": n_h >= 8,
        "same_cab_heldout": same_h >= 0.08,
        "vocab_scaled": len(all_words) >= 8000,
    }
    return {
        "overall": "GAP1_PASS" if all(gates.values()) else "GAP1_FAIL",
        "gates": gates,
        "metrics": {
            "rt": rt,
            "heldout_gap_hybrid": gap_h,
            "heldout_gap_structured": gap_s,
            "heldout_same_cab": same_h,
            "heldout_n": n_h,
            "full_gap": rel_full - rnd_full,
            "n_corpus_tokens": n_tok,
            "n_pmi_vocab": n_pmi,
            "n_lexicon": len(all_words),
            "n_use_pairs_not_in_meter": len(use_pairs),
        },
        "hybrid_map": hybrid_map,
        "tok": tok_h,
    }


class SeqEmit(nn.Module):
    """Emit next surface id from current idea vector (constrained)."""

    def __init__(self, d, n_vocab, hidden=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d, hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, n_vocab)
        )

    def forward(self, x):
        return self.net(x)


def gap2_fluent(tok, maps, args, device):
    """
    Fluency proxy under geometry constraint:
      mix-train emit: y / ŷ → surface word of NN(y)
      single-step + T=3 middle rollout; ablations must collapse.
    """
    rng = np.random.default_rng(args.seed + 20)
    x_all, y_all, wid_all, *_ = make_dataset(
        tok, maps, 10000, args.seed + 3, walk_allow=set(range(args.n_walks))
    )
    addr_all = tok.encode_vec(y_all, method="factorized")
    words: list[str] = []
    w2i: dict[str, int] = {}
    for a in addr_all:
        w = tok.decode_addr(int(a))
        if isinstance(w, list):
            w = w[0]
        if w.startswith("<"):
            continue
        if w not in w2i:
            w2i[w] = len(words)
            words.append(w)
    if len(w2i) < 50:
        return {
            "overall": "GAP2_FAIL",
            "gates": {"enough_surfaces": False},
            "metrics": {"n_vocab": len(w2i)},
            "middle": None,
            "emit": None,
        }

    torch.manual_seed(args.seed)
    middle = EmbMiddle(args.d).to(device)
    perm2 = rng.permutation(len(x_all))
    trm, tem = perm2[:8000], perm2[8000:9500]
    train_middle(middle, x_all[trm], y_all[trm], args.epochs_middle, args.seed, device)
    with torch.no_grad():
        yhat_tr = middle(torch.tensor(x_all[trm], device=device)).cpu().numpy()
        yhat_te = middle(torch.tensor(x_all[tem], device=device)).cpu().numpy()

    def word_id_for_vec(vec: np.ndarray) -> int | None:
        a = int(tok.encode_vec(vec[None, :], method="factorized")[0])
        w = tok.decode_addr(a)
        if isinstance(w, list):
            w = w[0]
        return w2i.get(w)

    keep_tr, word_ids = [], []
    for i in range(len(trm)):
        wid = word_id_for_vec(y_all[trm[i]])
        if wid is not None:
            keep_tr.append(i)
            word_ids.append(wid)
    keep_tr = np.array(keep_tr)
    word_ids = np.array(word_ids, dtype=np.int64)
    mix_x = np.concatenate([y_all[trm][keep_tr], yhat_tr[keep_tr]], 0)
    mix_y = np.concatenate([word_ids, word_ids], 0)

    torch.manual_seed(args.seed + 4)
    emit = SeqEmit(args.d, len(w2i)).to(device)
    train_ce(emit, mix_x, mix_y, args.epochs_emit, args.seed + 4, device)

    gold_words, valid = [], []
    for j in range(len(tem)):
        wid = word_id_for_vec(y_all[tem[j]])
        if wid is not None:
            gold_words.append(wid)
            valid.append(j)
    valid = np.array(valid)
    gold_words = np.array(gold_words, dtype=np.int64)
    yhat_v = yhat_te[valid]
    y_v = y_all[tem][valid]
    acc_yhat = eval_ce(emit, yhat_v, gold_words, device)
    acc_gold = eval_ce(emit, y_v, gold_words, device)
    acc_zero = eval_ce(emit, np.zeros_like(yhat_v), gold_words, device)
    shuf = yhat_v.copy()
    rng.shuffle(shuf)
    acc_shuf = eval_ce(emit, shuf, gold_words, device)

    T = 3
    n_roll = 200
    roll_acc, roll_acc_zero = [], []
    with torch.no_grad():
        for k in range(n_roll):
            i0 = int(tem[k % len(tem)])
            xt = torch.tensor(x_all[i0 : i0 + 1], device=device)
            y_gold = torch.tensor(y_all[i0 : i0 + 1], device=device)
            ok_steps = ok_zero = steps = 0
            for t in range(T):
                yt = middle(xt)
                if t > 0:
                    y_gold = middle(y_gold)
                a_gold = int(tok.encode_vec(y_gold.cpu().numpy(), method="factorized")[0])
                w = tok.decode_addr(a_gold)
                if isinstance(w, list):
                    w = w[0]
                if w not in w2i:
                    xt = yt
                    continue
                gid = w2i[w]
                pred = int(emit(yt).argmax(-1).cpu().numpy()[0])
                pred_z = int(emit(torch.zeros_like(yt)).argmax(-1).cpu().numpy()[0])
                steps += 1
                ok_steps += int(pred == gid)
                ok_zero += int(pred_z == gid)
                xt = yt
            if steps:
                roll_acc.append(ok_steps / steps)
                roll_acc_zero.append(ok_zero / steps)

    roll_mean = float(np.mean(roll_acc)) if roll_acc else 0.0
    roll_zero = float(np.mean(roll_acc_zero)) if roll_acc_zero else 0.0

    gates = {
        "enough_surfaces": len(w2i) >= 50,
        "emit_on_gold": acc_gold >= 0.35,
        "emit_on_yhat": acc_yhat >= 0.25,
        "ablation_zero": acc_yhat >= acc_zero + 0.15,
        "ablation_shuf": acc_yhat >= acc_shuf + 0.10,
        "rollout_beats_zero": roll_mean >= roll_zero + 0.10,
    }
    n_ok = sum(gates.values())
    return {
        "overall": "GAP2_PASS" if all(gates.values()) else "GAP2_PARTIAL" if n_ok >= 4 else "GAP2_FAIL",
        "gates": gates,
        "metrics": {
            "n_vocab_surfaces": len(w2i),
            "acc_gold_y": acc_gold,
            "acc_yhat": acc_yhat,
            "acc_zero": acc_zero,
            "acc_shuf": acc_shuf,
            "rollout_T3_acc": roll_mean,
            "rollout_T3_zero": roll_zero,
        },
        "middle": middle,
        "emit": emit,
    }


def gap3_multistep(tok, middle, maps, args, device):
    """Multi-step idea knowledge: rollout middle T steps vs true W^T x."""
    rng = np.random.default_rng(args.seed + 30)
    x, y, wid, *_ = make_dataset(
        tok, maps, 4000, args.seed + 4, walk_allow=set(range(args.n_walks))
    )
    T = 4
    cos_at = {t: [] for t in range(1, T + 1)}
    addr_at = {t: [] for t in range(1, T + 1)}
    with torch.no_grad():
        for i in range(800):
            w = int(wid[i])
            W = maps[w]
            xt = x[i].copy()
            true = x[i].copy()
            pred = torch.tensor(xt[None, :], device=device)
            for t in range(1, T + 1):
                true = (W @ true)
                true = true / (np.linalg.norm(true) + 1e-8)
                pred = middle(pred)
                p = pred.cpu().numpy()[0]
                p = p / (np.linalg.norm(p) + 1e-8)
                cos_at[t].append(float((p * true).sum()))
                a_p = int(tok.encode_vec(p[None, :], method="factorized")[0])
                a_t = int(tok.encode_vec(true[None, :], method="factorized")[0])
                addr_at[t].append(float(a_p == a_t))
    metrics = {
        f"cos_t{t}": float(np.mean(cos_at[t])) for t in range(1, T + 1)
    }
    metrics.update({f"addr_t{t}": float(np.mean(addr_at[t])) for t in range(1, T + 1)})
    # shuffle control at t=1
    shuf = list(cos_at[1])
    rng.shuffle(shuf)
    metrics["cos_t1_shuf_pairs"] = float(np.mean(shuf))  # meaningless order — use random vecs
    rnd = []
    for i in range(800):
        a = x[i] / (np.linalg.norm(x[i]) + 1e-8)
        b = rng.normal(size=args.d).astype(np.float32)
        b /= np.linalg.norm(b) + 1e-8
        rnd.append(float((a * b).sum()))
    metrics["cos_random_baseline"] = float(np.mean(rnd))

    gates = {
        "t1_strong": metrics["cos_t1"] >= 0.75,
        "t2_above_random": metrics["cos_t2"] >= metrics["cos_random_baseline"] + 0.25,
        "t4_degrades_but_alive": metrics["cos_t4"] >= metrics["cos_random_baseline"] + 0.10,
        "addr_t1": metrics["addr_t1"] >= 0.25,
    }
    return {
        "overall": "GAP3_PASS" if all(gates.values()) else "GAP3_PARTIAL" if gates["t1_strong"] else "GAP3_FAIL",
        "gates": gates,
        "metrics": metrics,
    }


def gap4_transfer(tok, maps, args, device):
    """
    Freeze μ/σ. Train middle ONLY on seen walks. Register domain words.
    Eval held walk: frozen middle vs closed-form ICL demos on registered surfaces.
    """
    rng = np.random.default_rng(args.seed + 40)

    # pick a held walk
    held_walk = args.n_walks - 1
    train_walks = set(range(args.n_walks - 1))
    x_tr, y_tr, wid_tr, *_ = make_dataset(
        tok, maps, 6000, args.seed + 5, walk_allow=train_walks
    )
    x_h, y_h, wid_h, *_ = make_dataset(
        tok, maps, 1500, args.seed + 6, walk_allow={held_walk}
    )

    # middle trained without held walk (fair transfer)
    torch.manual_seed(args.seed + 41)
    middle = EmbMiddle(args.d).to(device)
    train_middle(middle, x_tr, y_tr, args.epochs_middle, args.seed + 41, device)
    middle.eval()
    for p in middle.parameters():
        p.requires_grad_(False)

    # register synthetic domain words on random unused-ish addresses
    domain = [f"dom_{i}_{args.seed}" for i in range(32)]
    occupied = set(tok.word_to_addr.values())
    free = [a for a in range(tok.n_addr) if a not in occupied][:64]
    if len(free) < 32:
        free = list(range(tok.n_addr))[:64]
    registered = []
    for i, name in enumerate(domain):
        a = free[i % len(free)]
        c, s = tok.split_addr(a)
        tok.add_word(name, c, s, canonical=True)
        registered.append((name, a, c, s))

    # build ICL demos on held walk using registered surfaces' compose vectors
    # demos: (compose(addr_i), normalize(W compose(addr_i)))
    W = maps[held_walk]
    K = 32
    xs_d, ys_d = [], []
    for i in range(K):
        name, a, c, s = registered[i % len(registered)]
        xv = tok.compose(a, add_noise=False)
        yv = W @ xv
        yv = yv / (np.linalg.norm(yv) + 1e-8)
        xs_d.append(xv)
        ys_d.append(yv)
    xs_d = np.stack(xs_d).astype(np.float32)
    ys_d = np.stack(ys_d).astype(np.float32)

    # no-ICL: frozen middle on held
    with torch.no_grad():
        pred_mid = middle(torch.tensor(x_h, device=device)).cpu().numpy()
    cos_mid = float(
        (
            (pred_mid / (np.linalg.norm(pred_mid, axis=1, keepdims=True) + 1e-8))
            * (y_h / (np.linalg.norm(y_h, axis=1, keepdims=True) + 1e-8))
        )
        .sum(1)
        .mean()
    )

    # ICL Procrustes on held queries
    preds = [predict_closedform(x_h[i], xs_d, ys_d, method="procrustes") for i in range(len(x_h))]
    preds = np.stack(preds)
    cos_icl = float(
        (
            (preds / (np.linalg.norm(preds, axis=1, keepdims=True) + 1e-8))
            * (y_h / (np.linalg.norm(y_h, axis=1, keepdims=True) + 1e-8))
        )
        .sum(1)
        .mean()
    )

    # trap: noise demos
    xs_n = rng.normal(size=xs_d.shape).astype(np.float32)
    ys_n = rng.normal(size=ys_d.shape).astype(np.float32)
    preds_n = [predict_closedform(x_h[i], xs_n, ys_n, method="procrustes") for i in range(min(400, len(x_h)))]
    preds_n = np.stack(preds_n)
    y_sub = y_h[: len(preds_n)]
    cos_noise = float(
        (
            (preds_n / (np.linalg.norm(preds_n, axis=1, keepdims=True) + 1e-8))
            * (y_sub / (np.linalg.norm(y_sub, axis=1, keepdims=True) + 1e-8))
        )
        .sum(1)
        .mean()
    )

    # registration alone without ICL: new word compose → middle (should NOT unlock held walk)
    x_reg = np.stack([tok.compose(a, add_noise=False) for _, a, _, _ in registered]).astype(np.float32)
    y_reg = np.stack([(W @ xv) / (np.linalg.norm(W @ xv) + 1e-8) for xv in x_reg]).astype(np.float32)
    with torch.no_grad():
        pred_reg = middle(torch.tensor(x_reg, device=device)).cpu().numpy()
    cos_reg_only = float(
        (
            (pred_reg / (np.linalg.norm(pred_reg, axis=1, keepdims=True) + 1e-8))
            * (y_reg / (np.linalg.norm(y_reg, axis=1, keepdims=True) + 1e-8))
        )
        .sum(1)
        .mean()
    )

    gates = {
        "mu_sigma_frozen": True,  # by construction
        "icl_beats_middle_on_held": cos_icl >= cos_mid + 0.15,
        "icl_beats_noise": cos_icl >= cos_noise + 0.25,
        "registration_alone_weak_on_held_law": cos_reg_only < 0.35 or cos_icl >= cos_reg_only + 0.2,
        "icl_strong": cos_icl >= 0.55,
    }
    return {
        "overall": "GAP4_PASS" if all(gates.values()) else "GAP4_PARTIAL" if gates["icl_beats_noise"] else "GAP4_FAIL",
        "gates": gates,
        "metrics": {
            "cos_middle_held": cos_mid,
            "cos_icl_held": cos_icl,
            "cos_noise_demos": cos_noise,
            "cos_register_only": cos_reg_only,
            "n_registered": len(registered),
            "held_walk": held_walk,
        },
    }


def clone_tok(tok0, args):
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


def main():
    ap = argparse.ArgumentParser()
    root = Path(__file__).resolve().parents[1]
    ap.add_argument("--words", default="/tmp/words_alpha.txt")
    ap.add_argument("--wiki", default=str(root / "data" / "wikitext-2-raw" / "wiki.train.raw"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-vocab", type=int, default=12000)
    ap.add_argument("--n-cab", type=int, default=256)
    ap.add_argument("--n-slots", type=int, default=16)
    ap.add_argument("--d", type=int, default=64)
    ap.add_argument("--n-walks", type=int, default=8)
    ap.add_argument("--ag-docs", type=int, default=50000)
    ap.add_argument("--epochs-middle", type=int, default=20)
    ap.add_argument("--epochs-emit", type=int, default=12)
    ap.add_argument(
        "--out",
        default=str(root / "public" / "data" / "experiment_general_model_push.json"),
    )
    args = ap.parse_args()
    device = torch.device("cpu")
    t0 = time.time()

    print("Building base tokenizer…", flush=True)
    tok0, ameta = build_open_english_tokenizer(
        Path(args.words), args.n_vocab, args.n_cab, args.n_slots, args.d, args.seed
    )
    for a, b in RELATED_PAIRS:
        for w in (a, b):
            if w not in tok0.word_to_addr:
                c, s = assign_cs_structured(w, args.n_cab, args.n_slots)
                tok0.add_word(w, c, s, canonical=True)
    all_words = [w for w in tok0.word_to_addr if not w.startswith("<")]
    maps = ortho_maps(args.n_walks, args.d, args.seed + 7)

    print("=== GAP1 scale labeling ===", flush=True)
    g1 = gap1_scale(tok0, all_words, args)
    tok = g1.pop("tok")
    hybrid_map = g1.pop("hybrid_map")
    print(json.dumps({"overall": g1["overall"], "metrics": g1["metrics"], "gates": g1["gates"]}, indent=2))

    print("=== GAP2 fluent emit ===", flush=True)
    g2 = gap2_fluent(tok, maps, args, device)
    middle = g2.pop("middle")
    emit = g2.pop("emit")
    g2.pop("w2i", None)
    g2.pop("words", None)
    print(json.dumps({"overall": g2["overall"], "metrics": g2["metrics"], "gates": g2["gates"]}, indent=2))

    print("=== GAP3 multi-step ===", flush=True)
    if middle is None:
        torch.manual_seed(args.seed)
        middle = EmbMiddle(args.d).to(device)
        x, y, *_ = make_dataset(tok, maps, 8000, args.seed + 2, walk_allow=set(range(args.n_walks)))
        train_middle(middle, x[:6000], y[:6000], args.epochs_middle, args.seed, device)
    g3 = gap3_multistep(tok, middle, maps, args, device)
    print(json.dumps({"overall": g3["overall"], "metrics": g3["metrics"], "gates": g3["gates"]}, indent=2))

    print("=== GAP4 transfer ===", flush=True)
    g4 = gap4_transfer(tok, maps, args, device)
    print(json.dumps({"overall": g4["overall"], "metrics": g4["metrics"], "gates": g4["gates"]}, indent=2))

    holes = []
    if g1["overall"] != "GAP1_PASS":
        holes.append("Gap1: scaled labeling failed held-out semantic meter")
    else:
        holes.append("Gap1: PASS on held-out pairs, but still lexicon-assisted (WordNet) — not pure unsupervised")
    if g2["overall"] != "GAP2_PASS":
        holes.append("Gap2: constrained fluent multi-step emit incomplete vs open English LM")
    else:
        holes.append("Gap2: constrained rollout OK; still not open-ended fluent generation / large vocab LM")
    if g3["overall"] != "GAP3_PASS":
        holes.append("Gap3: multi-step idea knowledge weak or collapsing with horizon")
    else:
        holes.append("Gap3: short-horizon walk knowledge OK; not world knowledge / long documents")
    if g4["overall"] != "GAP4_PASS":
        holes.append("Gap4: freeze+register+ICL transfer incomplete")
    else:
        holes.append("Gap4: toy transfer PASS; not proven on real domain corpora / public tasks")

    passes = sum(
        1
        for g in (g1, g2, g3, g4)
        if g["overall"] in ("GAP1_PASS", "GAP2_PASS", "GAP3_PASS", "GAP4_PASS", "GAP2_PARTIAL", "GAP3_PARTIAL", "GAP4_PARTIAL")
        and "PASS" in g["overall"]
    )
    partials = sum(1 for g in (g1, g2, g3, g4) if "PARTIAL" in g["overall"])

    verd = {
        "overall": "GENERAL_PUSH_MEASURED",
        "gap1": g1,
        "gap2": g2,
        "gap3": g3,
        "gap4": g4,
        "n_pass": passes,
        "n_partial": partials,
        "holes_left": holes,
        "base_rt": ameta["roundtrip_factorized"],
        "elapsed": time.time() - t0,
    }
    # drop non-json
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({"title": "General model push", "verdict": verd}, indent=2))
    print(json.dumps({"overall": verd["overall"], "n_pass": passes, "n_partial": partials, "holes_left": holes}, indent=2))
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
