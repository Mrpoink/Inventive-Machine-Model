#!/usr/bin/env python3
"""
Open-English assignment quality + walk generalization vs Transformer.

Assignment: frequency-ordered open lexicon → (c,s) with structured buckets
(not pure blake hash): prefix band + length → cabinet; morph/length → slot.

World: each cabinet maps to a walk id (linear near-ortho map). 
x = compose(word); y = normalize(W_{walk} x).

Arms:
  A) all_walks     — train middle on all walks
  B) half_walks    — train on half of walks; eval held walks with NO ICL
  C) half_icl      — same train; held walks use closed-form Procrustes ICL (K demos)
  D) transformer   — standard Transformer next-token (+ emb head) on same sequences

Expectation: A ≥ C ≫ B on held walks; C close to A (not night/day). Transformer
reported on same metrics for fair comparison.

Adversarial: shuffle targets dead for neural; ICL noise demos dead; assignment RT gates.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from experiment_controlled_emb_loop13_icl_tokenizer import apply_map, ortho_maps
from experiment_controlled_emb_loop14_icl_closedform import fit_linear_map, predict_closedform
from geometry_tokenizer.scale_build import (
    ScaleConfig,
    build_scaled_tokenizer,
    load_words,
    pad_to_vocab,
    rss_mb,
)
from geometry_tokenizer.tokenizer import GeometryTokenizer


def assign_cs_structured(word: str, n_cabinets: int, n_slots: int) -> tuple[int, int]:
    """Open-English v2 assignment: prefix + length → c; morph/length → s."""
    w = word.lower()
    # prefix band from first letters
    pref = 0
    for ch in w[:3]:
        pref = pref * 27 + (ord(ch) - 96 if "a" <= ch <= "z" else 0)
    length_band = min(len(w), 12)
    c = (pref + 17 * length_band) % n_cabinets
    # slot from ending / length
    end = ord(w[-1]) - 96 if w and "a" <= w[-1] <= "z" else 0
    morph = 0
    for suf, code in (("ing", 1), ("ed", 2), ("ly", 3), ("s", 4), ("ness", 5)):
        if w.endswith(suf):
            morph = code
            break
    s = (end + morph + length_band) % n_slots
    return c, s


def build_open_english_tokenizer(
    words_path: Path,
    n_vocab: int,
    n_cabinets: int,
    n_slots: int,
    d: int,
    seed: int,
    sigma_std: float = 0.08,
    noise: float = 0.015,
) -> tuple[GeometryTokenizer, dict]:
    # prefer frequency list order if 20k file present alongside
    freq = Path("/tmp/words_20k.txt")
    if freq.exists():
        base = load_words(freq, max_words=n_vocab)
        rest = load_words(words_path, max_words=n_vocab)
        seen = set(base)
        for w in rest:
            if w not in seen:
                base.append(w)
                seen.add(w)
            if len(base) >= n_vocab:
                break
        words = pad_to_vocab(base, n_vocab, seed=seed)
    else:
        words = pad_to_vocab(load_words(words_path, max_words=n_vocab), n_vocab, seed=seed)

    cfg = ScaleConfig(
        name="open_en",
        n_vocab=n_vocab,
        n_cabinets=n_cabinets,
        n_slots=n_slots,
        d=d,
        noise=noise,
        materialize_catalog=True,
        seed=seed,
    )
    # build with hash first then reassign structured
    tok, meta = build_scaled_tokenizer(words, cfg)
    tok.word_to_addr.clear()
    tok.addr_to_words.clear()
    tok.addr_to_canonical.clear()
    drawer = np.zeros(tok.n_addr, dtype=np.int32)
    for w in words:
        c, s = assign_cs_structured(w, n_cabinets, n_slots)
        a = c * n_slots + s
        tok.word_to_addr[w] = a
        tok.addr_to_words.setdefault(a, []).append(w)
        if a not in tok.addr_to_canonical:
            tok.addr_to_canonical[a] = w
        drawer[a] += 1
    rng = np.random.default_rng(seed + 5)
    tok.sigma = rng.normal(0, sigma_std, size=tok.sigma.shape).astype(np.float32)
    if tok.catalog is not None:
        for c in range(n_cabinets):
            sl = slice(c * n_slots, (c + 1) * n_slots)
            tok.catalog[sl] = tok.mu[c] + tok.sigma
    tok.noise = noise
    # assignment quality
    sample = words[: min(5000, len(words))]
    addrs = np.array([tok.word_to_addr[w] for w in sample])
    x = tok.compose(addrs, add_noise=True, rng=rng)
    rt = float((tok.encode_vec(x, method="factorized") == addrs).mean())
    meta.update({
        "assignment": "structured_prefix_length",
        "roundtrip_factorized": rt,
        "occupancy": float((drawer > 0).mean()),
        "max_drawer": int(drawer.max()),
        "n_realish": sum(1 for w in words if w.isalpha() and not w.startswith("w") or True),
    })
    return tok, meta


def walk_id_from_addr(addr: int, n_slots: int, n_walks: int) -> int:
    c = int(addr) // n_slots
    return c % n_walks


class EmbMiddle(nn.Module):
    def __init__(self, d: int, hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, d),
        )

    def forward(self, x):
        return self.net(x)


class TinyTransformerLM(nn.Module):
    """Standard transformer next-token (+ optional emb prediction)."""

    def __init__(self, n_vocab: int, d: int, n_layers: int = 2, n_heads: int = 4, max_len: int = 32):
        super().__init__()
        self.tok = nn.Embedding(n_vocab, d)
        self.pos = nn.Embedding(max_len, d)
        layer = nn.TransformerEncoderLayer(
            d_model=d, nhead=n_heads, dim_feedforward=d * 4, batch_first=True, activation="gelu"
        )
        self.enc = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.lm_head = nn.Linear(d, n_vocab)
        self.emb_head = nn.Linear(d, d)
        self.max_len = max_len

    def forward(self, ids):
        # ids: (B, T)
        b, t = ids.shape
        pos = torch.arange(t, device=ids.device).unsqueeze(0).expand(b, -1)
        h = self.tok(ids) + self.pos(pos)
        # causal mask
        mask = torch.triu(torch.ones(t, t, device=ids.device), diagonal=1).bool()
        h = self.enc(h, mask=mask)
        return self.lm_head(h), self.emb_head(h)


def make_dataset(
    tok: GeometryTokenizer,
    maps: list[np.ndarray],
    n: int,
    seed: int,
    walk_allow: set[int] | None,
):
    """Returns x, y, walk_ids, word_ids, next_word_ids for allowed walks."""
    rng = np.random.default_rng(seed)
    words = [w for w in tok.vocab if not w.startswith("<")]
    xs, ys, wids, tids, ntids = [], [], [], [], []
    n_walks = len(maps)
    word_to_id = {w: i for i, w in enumerate(sorted(tok.word_to_addr.keys()))}
    id_to_word = {i: w for w, i in word_to_id.items()}
    # canonical word per addr for next-token target
    attempts = 0
    while len(xs) < n and attempts < n * 50:
        attempts += 1
        w = words[int(rng.integers(0, len(words)))]
        a = tok.word_to_addr[w]
        wid = walk_id_from_addr(a, tok.n_slots, n_walks)
        if walk_allow is not None and wid not in walk_allow:
            continue
        x = tok.compose(a, add_noise=True, rng=rng)
        y = apply_map(x[None, :], maps[wid])[0]
        # next token = decode nearest catalog of y
        a2 = int(tok.encode_vec(y, method="factorized"))
        w2 = tok.decode_addr(a2)
        if isinstance(w2, list):
            w2 = w2[0]
        if w2 not in word_to_id:
            # map canonical
            w2 = tok.addr_to_canonical.get(a2, w)
            if w2 not in word_to_id:
                continue
        xs.append(x)
        ys.append(y)
        wids.append(wid)
        tids.append(word_to_id[w])
        ntids.append(word_to_id[w2])
    return (
        np.stack(xs).astype(np.float32),
        np.stack(ys).astype(np.float32),
        np.array(wids, dtype=np.int64),
        np.array(tids, dtype=np.int64),
        np.array(ntids, dtype=np.int64),
        word_to_id,
        id_to_word,
    )


def train_middle(model, x, y, epochs, seed, device):
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3)
    g = torch.Generator().manual_seed(seed)
    model.train()
    xt, yt = torch.tensor(x), torch.tensor(y)
    for _ in range(epochs):
        loader = DataLoader(TensorDataset(xt, yt), batch_size=128, shuffle=True, generator=g)
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            pred = model(xb)
            pc = F.normalize(pred, dim=-1)
            gc = F.normalize(yb, dim=-1)
            loss = (1 - (pc * gc).sum(-1)).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()


@torch.no_grad()
def eval_middle_cos(model, x, y, device):
    model.eval()
    pred = model(torch.tensor(x, device=device)).cpu().numpy()
    p = pred / (np.linalg.norm(pred, axis=-1, keepdims=True) + 1e-8)
    g = y / (np.linalg.norm(y, axis=-1, keepdims=True) + 1e-8)
    return float((p * g).sum(-1).mean())


def eval_icl_cos(x, y, walk_ids, maps, tok, k_demo, seed, walk_set):
    """For each query in walk_set, fit W from K demos of that walk (from train pool)."""
    rng = np.random.default_rng(seed)
    # build demo pools per walk from x,y
    demos = {w: [] for w in walk_set}
    for i, wid in enumerate(walk_ids):
        if wid in demos:
            demos[wid].append((x[i], y[i]))
    preds, golds = [], []
    for i, wid in enumerate(walk_ids):
        if wid not in walk_set:
            continue
        pool = demos[wid]
        if len(pool) < k_demo:
            continue
        # exclude i if present — sample other demos
        idxs = rng.choice(len(pool), size=k_demo, replace=False)
        xs = np.stack([pool[j][0] for j in idxs])
        ys = np.stack([pool[j][1] for j in idxs])
        # ensure query not identical row: fine for now
        pred = predict_closedform(x[i], xs, ys, method="procrustes")
        preds.append(pred)
        golds.append(y[i])
    if not preds:
        return float("nan")
    pred = np.stack(preds)
    gold = np.stack(golds)
    p = pred / (np.linalg.norm(pred, axis=-1, keepdims=True) + 1e-8)
    g = gold / (np.linalg.norm(gold, axis=-1, keepdims=True) + 1e-8)
    return float((p * g).sum(-1).mean())


def train_transformer(model, ids_in, ids_out, emb_out, epochs, seed, device):
    """ids_in: (N,T), predict last position vs ids_out / emb_out."""
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3)
    g = torch.Generator().manual_seed(seed)
    model.train()
    # use T=4 short contexts: repeat token for simplicity as length-4 history of same id
    # better: pack sequences — use single-step with T=1 causal (still a transformer)
    xin = torch.tensor(ids_in[:, None], dtype=torch.long)  # (N,1)
    yid = torch.tensor(ids_out, dtype=torch.long)
    yemb = torch.tensor(emb_out, dtype=torch.float32)
    for _ in range(epochs):
        loader = DataLoader(
            TensorDataset(xin, yid, yemb), batch_size=128, shuffle=True, generator=g
        )
        for xb, yb, eb in loader:
            xb, yb, eb = xb.to(device), yb.to(device), eb.to(device)
            logits, ehat = model(xb)
            loss_tok = F.cross_entropy(logits[:, -1], yb)
            pe = F.normalize(ehat[:, -1], dim=-1)
            ge = F.normalize(eb, dim=-1)
            loss_emb = (1 - (pe * ge).sum(-1)).mean()
            loss = loss_tok + loss_emb
            opt.zero_grad()
            loss.backward()
            opt.step()


@torch.no_grad()
def eval_transformer(model, ids_in, ids_out, emb_out, device):
    model.eval()
    xin = torch.tensor(ids_in[:, None], device=device)
    logits, ehat = model(xin)
    pred_id = logits[:, -1].argmax(-1).cpu().numpy()
    tok_acc = float((pred_id == ids_out).mean())
    e = ehat[:, -1].cpu().numpy()
    p = e / (np.linalg.norm(e, axis=-1, keepdims=True) + 1e-8)
    g = emb_out / (np.linalg.norm(emb_out, axis=-1, keepdims=True) + 1e-8)
    emb_cos = float((p * g).sum(-1).mean())
    return {"token_acc": tok_acc, "emb_cos": emb_cos}


def main():
    ap = argparse.ArgumentParser()
    root = Path(__file__).resolve().parents[1]
    ap.add_argument("--words", default="/tmp/words_alpha.txt")
    ap.add_argument("--n-vocab", type=int, default=20000)
    ap.add_argument("--n-cabinets", type=int, default=256)
    ap.add_argument("--n-slots", type=int, default=16)
    ap.add_argument("--d", type=int, default=64)
    ap.add_argument("--n-walks", type=int, default=8)
    ap.add_argument("--n-train", type=int, default=12000)
    ap.add_argument("--n-test", type=int, default=3000)
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--k-icl", type=int, default=32)
    ap.add_argument("--n-seeds", type=int, default=2)
    ap.add_argument(
        "--out",
        default=str(root / "public" / "data" / "experiment_open_english_walks_compare.json"),
    )
    args = ap.parse_args()
    device = torch.device("cpu")
    t0 = time.time()
    runs = []

    for seed in range(args.n_seeds):
        print(f"\n=== seed {seed} ===", flush=True)
        tok, ameta = build_open_english_tokenizer(
            Path(args.words), args.n_vocab, args.n_cabinets, args.n_slots, args.d, seed
        )
        print(
            f"  assignment RT={ameta['roundtrip_factorized']:.3f} "
            f"occ={ameta['occupancy']:.3f} max_drawer={ameta['max_drawer']}",
            flush=True,
        )
        maps = ortho_maps(args.n_walks, args.d, seed + 7)
        all_walks = set(range(args.n_walks))
        train_walks = set(range(0, args.n_walks, 2))  # half
        held_walks = all_walks - train_walks

        x_all, y_all, w_all, tid_all, ntid_all, w2i, i2w = make_dataset(
            tok, maps, args.n_train + args.n_test, seed + 2, walk_allow=all_walks
        )
        # split indices
        rng = np.random.default_rng(seed + 3)
        perm = rng.permutation(len(x_all))
        tr, te = perm[: args.n_train], perm[args.n_train : args.n_train + args.n_test]
        # filter train by arm
        tr_all = tr
        tr_half = tr[np.isin(w_all[tr], list(train_walks))]
        te_seen = te[np.isin(w_all[te], list(train_walks))]
        te_held = te[np.isin(w_all[te], list(held_walks))]

        results = {"assignment": ameta}

        # A) all walks
        torch.manual_seed(seed + 17)
        m_all = EmbMiddle(args.d).to(device)
        train_middle(m_all, x_all[tr_all], y_all[tr_all], args.epochs, seed, device)
        results["all_walks"] = {
            "seen_cos": eval_middle_cos(m_all, x_all[te_seen], y_all[te_seen], device),
            "held_cos": eval_middle_cos(m_all, x_all[te_held], y_all[te_held], device),
            "overall_cos": eval_middle_cos(m_all, x_all[te], y_all[te], device),
        }
        print(f"  all_walks overall={results['all_walks']['overall_cos']:.3f} "
              f"held={results['all_walks']['held_cos']:.3f}", flush=True)

        # B) half walks no ICL
        torch.manual_seed(seed + 18)
        m_half = EmbMiddle(args.d).to(device)
        train_middle(m_half, x_all[tr_half], y_all[tr_half], args.epochs, seed, device)
        results["half_walks"] = {
            "seen_cos": eval_middle_cos(m_half, x_all[te_seen], y_all[te_seen], device),
            "held_cos": eval_middle_cos(m_half, x_all[te_held], y_all[te_held], device),
            "overall_cos": eval_middle_cos(m_half, x_all[te], y_all[te], device),
        }
        print(f"  half_walks overall={results['half_walks']['overall_cos']:.3f} "
              f"held={results['half_walks']['held_cos']:.3f}", flush=True)

        # C) half + ICL on held (and overall = seen middle + held ICL)
        held_icl = eval_icl_cos(
            x_all[te_held], y_all[te_held], w_all[te_held], maps, tok,
            args.k_icl, seed + 99, held_walks,
        )
        # demos from train_half pool for ICL
        # recompute using demos from tr_half only
        def icl_held_from_train():
            rng = np.random.default_rng(seed + 100)
            demos = {w: [] for w in held_walks}
            # held walks absent from train — demos must come from test held pool support split
            # fair ICL: use support set carved from te_held (few-shot at test), not train
            idx = te_held
            for i in idx:
                demos[int(w_all[i])].append((x_all[i], y_all[i]))
            preds, golds = [], []
            for i in idx:
                wid = int(w_all[i])
                pool = demos[wid]
                if len(pool) <= args.k_icl:
                    continue
                # leave-one-out demos
                others = [p for p in pool if not np.allclose(p[0], x_all[i])]
                if len(others) < args.k_icl:
                    continue
                ch = rng.choice(len(others), size=args.k_icl, replace=False)
                xs = np.stack([others[j][0] for j in ch])
                ys = np.stack([others[j][1] for j in ch])
                preds.append(predict_closedform(x_all[i], xs, ys, method="procrustes"))
                golds.append(y_all[i])
            pred = np.stack(preds)
            gold = np.stack(golds)
            p = pred / (np.linalg.norm(pred, axis=-1, keepdims=True) + 1e-8)
            g = gold / (np.linalg.norm(gold, axis=-1, keepdims=True) + 1e-8)
            return float((p * g).sum(-1).mean())

        held_icl = icl_held_from_train()
        seen_cos = results["half_walks"]["seen_cos"]
        # overall mix approx by size
        n_s, n_h = len(te_seen), len(te_held)
        overall_icl = (seen_cos * n_s + held_icl * n_h) / max(1, n_s + n_h)
        # adversarial ICL noise
        rng = np.random.default_rng(seed + 101)
        # quick noise check on one held walk
        noise_cos = float("nan")
        if len(te_held):
            i0 = int(te_held[0])
            wid = int(w_all[i0])
            pool = [(x_all[i], y_all[i]) for i in te_held if int(w_all[i]) == wid]
            if len(pool) > args.k_icl:
                ch = rng.choice(len(pool), size=args.k_icl, replace=False)
                xs = np.stack([pool[j][0] for j in ch])
                ys = rng.normal(0, 1, size=xs.shape).astype(np.float32)
                pred = predict_closedform(x_all[i0], xs, ys, method="procrustes")
                g = y_all[i0] / (np.linalg.norm(y_all[i0]) + 1e-8)
                p = pred / (np.linalg.norm(pred) + 1e-8)
                noise_cos = float(np.dot(p, g))

        results["half_icl"] = {
            "seen_cos": seen_cos,
            "held_cos": held_icl,
            "overall_cos": overall_icl,
            "noise_demo_cos": noise_cos,
        }
        print(f"  half_icl overall={overall_icl:.3f} held={held_icl:.3f} noise={noise_cos:.3f}", flush=True)

        # D) transformer baseline on same splits (all walks train for fair LM ceiling;
        #    also half-walk train for apples-to-apples with B)
        n_vocab = len(w2i)
        torch.manual_seed(seed + 20)
        tf_all = TinyTransformerLM(n_vocab, args.d).to(device)
        train_transformer(
            tf_all, tid_all[tr_all], ntid_all[tr_all], y_all[tr_all], args.epochs, seed, device
        )
        results["transformer_all"] = {
            "overall": eval_transformer(tf_all, tid_all[te], ntid_all[te], y_all[te], device),
            "seen": eval_transformer(tf_all, tid_all[te_seen], ntid_all[te_seen], y_all[te_seen], device),
            "held": eval_transformer(tf_all, tid_all[te_held], ntid_all[te_held], y_all[te_held], device),
        }
        torch.manual_seed(seed + 21)
        tf_half = TinyTransformerLM(n_vocab, args.d).to(device)
        train_transformer(
            tf_half, tid_all[tr_half], ntid_all[tr_half], y_all[tr_half], args.epochs, seed, device
        )
        results["transformer_half"] = {
            "overall": eval_transformer(tf_half, tid_all[te], ntid_all[te], y_all[te], device),
            "seen": eval_transformer(tf_half, tid_all[te_seen], ntid_all[te_seen], y_all[te_seen], device),
            "held": eval_transformer(tf_half, tid_all[te_held], ntid_all[te_held], y_all[te_held], device),
        }
        print(
            f"  tf_all emb={results['transformer_all']['overall']['emb_cos']:.3f} "
            f"tok={results['transformer_all']['overall']['token_acc']:.3f} | "
            f"tf_half held_emb={results['transformer_half']['held']['emb_cos']:.3f}",
            flush=True,
        )

        # shuffle control for all_walks middle
        y_sh = y_all[tr_all].copy()
        rng.shuffle(y_sh)
        torch.manual_seed(seed + 22)
        m_sh = EmbMiddle(args.d).to(device)
        train_middle(m_sh, x_all[tr_all], y_sh, max(5, args.epochs // 3), seed, device)
        results["shuffle_dead"] = eval_middle_cos(m_sh, x_all[te], y_all[te], device)

        runs.append({
            "seed": seed,
            "n_train_half": int(len(tr_half)),
            "n_te_seen": int(len(te_seen)),
            "n_te_held": int(len(te_held)),
            "results": results,
        })

    def mean_path(path):
        xs = []
        for r in runs:
            v = r["results"]
            for p in path.split("."):
                v = v[p]
            if isinstance(v, (int, float)) and v == v:
                xs.append(float(v))
        return float(np.mean(xs)) if xs else float("nan")

    table = {
        "assignment_rt": mean_path("assignment.roundtrip_factorized"),
        "all_overall": mean_path("all_walks.overall_cos"),
        "all_held": mean_path("all_walks.held_cos"),
        "half_overall": mean_path("half_walks.overall_cos"),
        "half_held": mean_path("half_walks.held_cos"),
        "half_icl_overall": mean_path("half_icl.overall_cos"),
        "half_icl_held": mean_path("half_icl.held_cos"),
        "half_icl_noise": mean_path("half_icl.noise_demo_cos"),
        "tf_all_emb": mean_path("transformer_all.overall.emb_cos"),
        "tf_all_tok": mean_path("transformer_all.overall.token_acc"),
        "tf_half_held_emb": mean_path("transformer_half.held.emb_cos"),
        "tf_half_held_tok": mean_path("transformer_half.held.token_acc"),
        "shuffle_dead": mean_path("shuffle_dead"),
    }

    # expectation gates
    gap_all_half = table["all_held"] - table["half_held"]
    gap_icl_half = table["half_icl_held"] - table["half_held"]
    gap_all_icl = table["all_held"] - table["half_icl_held"]
    checks = {
        "assignment_ok": table["assignment_rt"] >= 0.95,
        "all_beats_half_held": gap_all_half >= 0.15,
        "icl_beats_half_held": gap_icl_half >= 0.15,
        "icl_near_all": gap_all_icl <= 0.25,  # not night/day
        "icl_noise_dead": table["half_icl_noise"] <= 0.35,
        "shuffle_dead": table["shuffle_dead"] <= 0.25,
    }
    # qualitative ranking message
    ranking_ok = (
        table["all_held"] >= table["half_icl_held"] - 0.05
        and table["half_icl_held"] >= table["half_held"] + 0.15
    )
    checks["expected_order"] = ranking_ok

    if all(checks.values()):
        overall = "OPEN_ENGLISH_WALKS_PASS"
    elif checks["assignment_ok"] and checks["icl_beats_half_held"] and checks["expected_order"]:
        overall = "OPEN_ENGLISH_WALKS_PARTIAL"
    else:
        overall = "OPEN_ENGLISH_WALKS_FAIL"

    verd = {
        "overall": overall,
        "table": table,
        "checks": checks,
        "deltas": {
            "all_minus_half_held": gap_all_half,
            "icl_minus_half_held": gap_icl_half,
            "all_minus_icl_held": gap_all_icl,
        },
        "reading": (
            "Open-English structured assignment + multi-walk world. "
            "Expect all ≥ half+ICL ≫ half on held walks; transformer reported for parity."
        ),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(
            {"title": "Open English walks vs transformer", "verdict": verd, "runs": runs,
             "config": vars(args), "elapsed": time.time() - t0, "rss_mb": rss_mb()},
            indent=2,
            default=str,
        )
    )
    print("\n=== OPEN ENGLISH WALKS ===")
    print(json.dumps(verd, indent=2))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
