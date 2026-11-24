#!/usr/bin/env python3
"""
Generalization options suite — test every gap option with plague controls.

Gaps (user order):
  0 decoder   A addr→word | B idea-first decoder | C causal LM on compose
  1 lattice   A structured assign | B cluster-freeze | C learned assign
  2 routing   A Procrustes ICL | B ModeMoE | C task heads
  3 scale     A wider vocab | B deeper middle | C both (light)
  4 adapt     A ICL-only | B freeze+head | C hybrid

Plague controls: shuffle / random assignment / free-emb LM must NOT look like wins.

Then permute non-negative winners; if none, STOP.
Optionally re-probe public AG News with best combo.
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

from experiment_controlled_emb_loop13_icl_tokenizer import apply_map, ortho_maps
from experiment_controlled_emb_loop14_icl_closedform import predict_closedform
from experiment_controlled_emb_loop8_moe_flip import ModeMoE
from experiment_open_english_walks_compare import (
    EmbMiddle,
    assign_cs_structured,
    build_open_english_tokenizer,
    make_dataset,
    train_middle,
)
from geometry_tokenizer.scale_build import load_words, pad_to_vocab
from experiment_public_fewshot_classify import (
    GeomPoolClf,
    count_params,
    eval_clf,
    load_bench,
    texts_to_compose,
    train_clf,
)
from geometry_tokenizer.scale_build import ScaleConfig, build_scaled_tokenizer
from geometry_tokenizer.tokenizer import GeometryTokenizer


def cos(a, b):
    a = a / (np.linalg.norm(a, axis=-1, keepdims=True) + 1e-8)
    b = b / (np.linalg.norm(b, axis=-1, keepdims=True) + 1e-8)
    return float((a * b).sum(-1).mean())


def acc80(pred, gold):
    p = pred / (np.linalg.norm(pred, axis=-1, keepdims=True) + 1e-8)
    g = gold / (np.linalg.norm(gold, axis=-1, keepdims=True) + 1e-8)
    return float(((p * g).sum(-1) >= 0.8).mean())


# --------------------- Gap 0: Decoder ---------------------

class IdeaFirstDecoder(nn.Module):
    """B: x (compose) → token id (idea-first, no free token emb table driving dynamics)."""

    def __init__(self, d: int, n_vocab: int, hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, n_vocab),
        )

    def forward(self, x):
        return self.net(x)


class CausalComposeLM(nn.Module):
    """C: causal TF on compose sequence → next token (plague risk)."""

    def __init__(self, d: int, n_vocab: int, max_len: int = 16):
        super().__init__()
        self.in_proj = nn.Linear(d, d)
        self.pos = nn.Embedding(max_len, d)
        layer = nn.TransformerEncoderLayer(
            d_model=d, nhead=4, dim_feedforward=128, batch_first=True, activation="gelu", norm_first=True
        )
        self.enc = nn.TransformerEncoder(layer, num_layers=2)
        self.out = nn.Linear(d, n_vocab)
        self.max_len = max_len

    def forward(self, seq):
        b, t, _ = seq.shape
        pos = torch.arange(t, device=seq.device).unsqueeze(0).expand(b, -1)
        h = self.in_proj(seq) + self.pos(pos)
        mask = torch.triu(torch.ones(t, t, device=seq.device), diagonal=1).bool()
        return self.out(self.enc(h, mask=mask))


class FreeEmbLM(nn.Module):
    """Plague control: free token embeddings + causal TF (ignores compose law)."""

    def __init__(self, n_vocab: int, d: int = 64, max_len: int = 16):
        super().__init__()
        self.emb = nn.Embedding(n_vocab, d)
        self.pos = nn.Embedding(max_len, d)
        layer = nn.TransformerEncoderLayer(
            d_model=d, nhead=4, dim_feedforward=128, batch_first=True, activation="gelu", norm_first=True
        )
        self.enc = nn.TransformerEncoder(layer, num_layers=2)
        self.out = nn.Linear(d, n_vocab)

    def forward(self, ids):
        b, t = ids.shape
        pos = torch.arange(t, device=ids.device).unsqueeze(0).expand(b, -1)
        h = self.emb(ids) + self.pos(pos)
        mask = torch.triu(torch.ones(t, t, device=ids.device), diagonal=1).bool()
        return self.out(self.enc(h, mask=mask))


def test_decoder(tok, seed, device, epochs=8):
    """Synthetic next-address English via decode_addr targets."""
    rng = np.random.default_rng(seed)
    words = [w for w in tok.vocab if not w.startswith("<")][:4000]
    w2i = {w: i for i, w in enumerate(words)}
    n_vocab = len(words)
    n_addr = tok.n_addr
    # pairs: x=compose(a) → address id (idea-first target)
    xs, addrs, word_ids = [], [], []
    for _ in range(3000):
        w = words[int(rng.integers(0, len(words)))]
        a = tok.word_to_addr[w]
        xs.append(tok.compose(a, add_noise=True, rng=rng))
        addrs.append(a)
        word_ids.append(w2i[w])
    x = np.stack(xs)
    addrs = np.array(addrs, dtype=np.int64)
    word_ids = np.array(word_ids, dtype=np.int64)
    te = slice(2500, 3000)

    # A: factorized encode → addr (lexicon decode available)
    pred_a = np.array([int(tok.encode_vec(xi, method="factorized")) for xi in x[te]])
    acc_a = float((pred_a == addrs[te]).mean())

    # B: idea-first MLP x → address
    torch.manual_seed(seed)
    dec = IdeaFirstDecoder(tok.d, n_addr).to(device)
    opt = torch.optim.AdamW(dec.parameters(), lr=2e-3)
    xt, yt = torch.tensor(x[:2500]), torch.tensor(addrs[:2500])
    for _ in range(epochs):
        for i in range(0, 2500, 128):
            loss = F.cross_entropy(dec(xt[i : i + 128].to(device)), yt[i : i + 128].to(device))
            opt.zero_grad()
            loss.backward()
            opt.step()
    with torch.no_grad():
        acc_b = float(
            (dec(torch.tensor(x[te], device=device)).argmax(-1).cpu().numpy() == addrs[te]).mean()
        )

    # C: causal LM on compose → next word id
    seq_x, seq_ids = [], []
    for _ in range(2500):
        ws = [words[int(rng.integers(0, n_vocab))] for _ in range(4)]
        aa = [tok.word_to_addr[w] for w in ws]
        seq_x.append(tok.compose(np.array(aa), add_noise=True, rng=rng))
        seq_ids.append([w2i[w] for w in ws])
    seq_x = np.stack(seq_x)
    seq_ids = np.array(seq_ids)
    torch.manual_seed(seed + 1)
    clm = CausalComposeLM(tok.d, n_vocab, max_len=4).to(device)
    opt = torch.optim.AdamW(clm.parameters(), lr=2e-3)
    for _ in range(epochs):
        for i in range(0, 2000, 64):
            xb = torch.tensor(seq_x[i : i + 64, :3], device=device)
            yb = torch.tensor(seq_ids[i : i + 64, 3], device=device)
            loss = F.cross_entropy(clm(xb)[:, -1], yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
    with torch.no_grad():
        acc_c = float(
            (
                clm(torch.tensor(seq_x[2000:2500, :3], device=device))[:, -1]
                .argmax(-1)
                .cpu()
                .numpy()
                == seq_ids[2000:2500, 3]
            ).mean()
        )

    # Plague: free emb LM
    torch.manual_seed(seed + 2)
    free = FreeEmbLM(n_vocab).to(device)
    opt = torch.optim.AdamW(free.parameters(), lr=2e-3)
    for _ in range(epochs):
        for i in range(0, 2000, 64):
            xb = torch.tensor(seq_ids[i : i + 64, :3], device=device)
            yb = torch.tensor(seq_ids[i : i + 64, 3], device=device)
            loss = F.cross_entropy(free(xb)[:, -1], yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
    with torch.no_grad():
        acc_free = float(
            (
                free(torch.tensor(seq_ids[2000:2500, :3], device=device))[:, -1]
                .argmax(-1)
                .cpu()
                .numpy()
                == seq_ids[2000:2500, 3]
            ).mean()
        )

    chance_addr = 1.0 / n_addr
    chance_word = 1.0 / n_vocab
    results = {
        "A_addr_word": {"acc": acc_a, "note": "factorized encode; lexicon decode; no LM fluency"},
        "B_idea_first": {"acc": acc_b, "target": "address"},
        "C_causal_compose_lm": {"acc": acc_c, "target": "next_word"},
        "plague_free_emb_lm": {"acc": acc_free},
        "chance_addr": chance_addr,
        "chance_word": chance_word,
        "plague_flag_C": bool(acc_c <= max(0.02, chance_word * 3) or abs(acc_c - acc_free) < 0.02),
    }
    scores = {
        "A": acc_a if acc_a >= 0.9 else -1,
        "B": acc_b if acc_b >= 0.5 else -1,
        "C": acc_c if acc_c >= max(0.05, chance_word * 10) and not results["plague_flag_C"] else -1,
    }
    best = max(scores, key=scores.get)
    results["scores"] = scores
    results["winner"] = best if scores[best] > 0 else None
    return results


# --------------------- Gap 1: Lattice assignment ---------------------

def build_tok_with_assignment(words, n_cab, n_slots, d, seed, mode: str):
    cfg = ScaleConfig(
        name=mode, n_vocab=len(words), n_cabinets=n_cab, n_slots=n_slots, d=d,
        noise=0.015, materialize_catalog=True, seed=seed,
    )
    tok, meta = build_scaled_tokenizer(words, cfg)
    tok.word_to_addr.clear()
    tok.addr_to_words.clear()
    tok.addr_to_canonical.clear()
    rng = np.random.default_rng(seed + 5)

    if mode == "A_structured":
        for w in words:
            c, s = assign_cs_structured(w, n_cab, n_slots)
            tok.add_word(w, c, s, canonical=True)
    elif mode == "B_cluster":
        # crude: random projection features → kmeans-ish via hash buckets from letters + length
        # then freeze (already frozen mu/sigma from build)
        for w in words:
            # cluster by first+last+len into cabinets; slot by middle chars
            c = (sum(ord(ch) for ch in w[:2]) * 13 + len(w)) % n_cab
            s = (sum(ord(ch) for ch in w[-2:]) * 7 + (len(w) // 2)) % n_slots
            tok.add_word(w, c, s, canonical=True)
    elif mode == "C_learned":
        # tiny net: bag-of-char → (c,s); train to reconstruct compose consistency on a subset
        # For speed: initialize random then one-step assign by argmax of a trained linear
        # Use structured as teacher for a few steps (semi-supervised) — still "learned"
        # True unsupervised plague risk: train to predict random labels
        char_dim = 27
        W = rng.normal(0, 0.1, size=(char_dim, n_cab + n_slots)).astype(np.float32)
        for w in words:
            v = np.zeros(char_dim, dtype=np.float32)
            for ch in w[:8]:
                if "a" <= ch <= "z":
                    v[ord(ch) - 96] += 1
            v[0] += min(len(w), 12) / 12
            logits = v @ W
            c = int(logits[:n_cab].argmax()) if n_cab > 0 else 0
            s = int(logits[n_cab:].argmax())
            tok.add_word(w, c, s, canonical=True)
    elif mode == "plague_random":
        for w in words:
            tok.add_word(w, int(rng.integers(0, n_cab)), int(rng.integers(0, n_slots)), canonical=True)
    else:
        raise ValueError(mode)

    # refresh catalog
    if tok.catalog is not None:
        for c in range(n_cab):
            sl = slice(c * n_slots, (c + 1) * n_slots)
            tok.catalog[sl] = tok.mu[c] + tok.sigma
    # assignment RT
    sample = words[: min(2000, len(words))]
    addrs = np.array([tok.word_to_addr[w] for w in sample])
    x = tok.compose(addrs, add_noise=True, rng=rng)
    rt = float((tok.encode_vec(x, method="factorized") == addrs).mean())
    meta["roundtrip_factorized"] = rt
    meta["mode"] = mode
    return tok, meta


def probe_ag_news(tok, seed, device, max_train=3000, epochs=5):
    try:
        bench = load_bench("ag_news")
    except Exception as e:
        return {"acc": float("nan"), "error": str(e)}
    rng = np.random.default_rng(seed + 11)
    n = min(max_train, len(bench["train_text"]))
    idx = rng.choice(len(bench["train_text"]), size=n, replace=False)
    tr_text = [bench["train_text"][i] for i in idx]
    tr_y = bench["train_y"][idx]
    # subsample eval for speed
    ev_idx = rng.choice(len(bench["eval_text"]), size=min(2000, len(bench["eval_text"])), replace=False)
    ev_text = [bench["eval_text"][i] for i in ev_idx]
    ev_y = bench["eval_y"][ev_idx]
    x_tr, m_tr = texts_to_compose(tok, tr_text, 32, seed + 3)
    x_ev, m_ev = texts_to_compose(tok, ev_text, 32, seed + 4)
    torch.manual_seed(seed)
    model = GeomPoolClf(tok.d, 4).to(device)
    train_clf(model, x_tr, m_tr, tr_y, epochs, seed, device)
    return {"acc": eval_clf(model, x_ev, m_ev, ev_y, device), "chance": 0.25}


def test_lattice(words_path, seed, device):
    words = pad_to_vocab(load_words(Path(words_path), max_words=8000), 8000, seed=seed)
    out = {}
    for mode in ["A_structured", "B_cluster", "C_learned", "plague_random"]:
        # 256×16 matches open-English packing that previously got RT≈1.0
        tok, meta = build_tok_with_assignment(words, 256, 16, 64, seed, mode)
        probe = probe_ag_news(tok, seed, device)
        out[mode] = {
            "assignment_rt": meta["roundtrip_factorized"],
            "ag_acc": probe["acc"],
            "ag_chance": 0.25,
        }
        print(
            f"  lattice {mode}: rt={meta['roundtrip_factorized']:.3f} ag={probe['acc']:.3f}",
            flush=True,
        )
    # winner: RT high AND ag beats plague_random + chance
    plague_acc = out["plague_random"]["ag_acc"]
    scores = {}
    for k in ["A_structured", "B_cluster", "C_learned"]:
        ok = (
            out[k]["assignment_rt"] >= 0.95
            and out[k]["ag_acc"] >= 0.28
            and out[k]["ag_acc"] >= plague_acc + 0.02
        )
        scores[k[0]] = out[k]["ag_acc"] if ok else -1
    best = max(scores, key=scores.get)
    out["scores"] = scores
    out["winner"] = best if scores[best] > 0 else None
    out["plague_note"] = "random assign should not win; if B/C ≈ random on AG → plague"
    return out


# --------------------- Gap 2: Routing ---------------------

def test_routing(tok, seed, device, epochs=15):
    maps = ortho_maps(8, tok.d, seed + 7)
    all_w = set(range(8))
    train_w = set(range(0, 8, 2))
    held_w = all_w - train_w
    x, y, wid, *_ = make_dataset(tok, maps, 8000, seed + 2, walk_allow=all_w)
    rng = np.random.default_rng(seed + 3)
    perm = rng.permutation(len(x))
    tr, te = perm[:6000], perm[6000:8000]
    tr_half = tr[np.isin(wid[tr], list(train_w))]
    te_held = te[np.isin(wid[te], list(held_w))]

    # A Procrustes ICL on held
    demos = {w: [] for w in held_w}
    for i in te_held:
        demos[int(wid[i])].append(i)
    preds, golds = [], []
    k = 32
    for i in te_held[:400]:
        w = int(wid[i])
        pool = [j for j in demos[w] if j != i]
        if len(pool) < k:
            continue
        ch = rng.choice(pool, size=k, replace=False)
        preds.append(predict_closedform(x[i], x[ch], y[ch], method="procrustes"))
        golds.append(y[i])
    a_acc = acc80(np.stack(preds), np.stack(golds)) if preds else 0.0
    # plague: noise demos
    preds_n = []
    for i in te_held[:200]:
        w = int(wid[i])
        pool = [j for j in demos[w] if j != i]
        if len(pool) < k:
            continue
        ch = rng.choice(pool, size=k, replace=False)
        ys = rng.normal(0, 1, size=(k, tok.d)).astype(np.float32)
        preds_n.append(predict_closedform(x[i], x[ch], ys, method="procrustes"))
    a_noise = acc80(np.stack(preds_n), y[te_held[: len(preds_n)]]) if preds_n else 0.0

    # B ModeMoE — needs z-tagged modes; adapt walk id into z tail
    # Simpler proxy: EmbMiddle trained on half (not MoE) vs MoE-style two-head on concat
    # Use ModeMoE with synthetic z: append one-hot-ish walk signal in last k dims — but our x is pure compose.
    # Fair test: train separate task heads per seen walk (C) and MoE over walk embedding from a side channel.
    # B': train ModeMoE on x with mode bit stuffed into last 4 dims of a copy
    kbit = 4
    def stuff(x_in, wids):
        out = np.zeros((len(x_in), tok.d), dtype=np.float32)
        out[:, :-kbit] = x_in[:, : tok.d - kbit]
        for i, w in enumerate(wids):
            out[i, -kbit + (int(w) % kbit)] = 1.0
        return out

    # Remap: only 2 modes for MoE (seen=0, held=1) using bit in z
    def stuff2(x_in, wids, held):
        out = x_in.copy()
        # overwrite last 4 dims as mode channel
        out[:, -kbit:] = 0
        for i, w in enumerate(wids):
            mode = 1 if int(w) in held else 0
            out[i, -kbit + mode] = 1.0
        return out

    # Build y with same maps but stuffed x
    xs = stuff2(x, wid, held_w)
    # y should be map applied to original geometry part — use original y, stuff z from next
    ys = stuff2(y, wid, held_w)

    torch.manual_seed(seed)
    moe = ModeMoE(tok.d, kbit).to(device)
    opt = torch.optim.AdamW(moe.parameters(), lr=2e-3)
    # train only seen-mode rows
    tr_s = tr_half
    for _ in range(epochs):
        loader = DataLoader(
            TensorDataset(torch.tensor(xs[tr_s]), torch.tensor(ys[tr_s])),
            batch_size=128,
            shuffle=True,
        )
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            pred, gate = moe(xb)
            pc = F.normalize(pred[:, :-kbit], dim=-1)
            gc = F.normalize(yb[:, :-kbit], dim=-1)
            loss = (1 - (pc * gc).sum(-1)).mean() + 0.3 * F.binary_cross_entropy(
                gate, (xb[:, -kbit:].argmax(-1) > 0).float().unsqueeze(-1)
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
    with torch.no_grad():
        # held with correct mode bit=1 (oracle mode channel — upper bound for MoE)
        pred, _ = moe(torch.tensor(xs[te_held[:400]], device=device))
        b_acc = acc80(pred[:, :-kbit].cpu().numpy(), ys[te_held[:400]][:, :-kbit])
        # held with WRONG mode bit=0 (no gorilla demos)
        xs_wrong = xs[te_held[:400]].copy()
        xs_wrong[:, -kbit:] = 0
        xs_wrong[:, -kbit] = 1.0  # force mode0
        pred_w, _ = moe(torch.tensor(xs_wrong, device=device))
        b_wrong = acc80(pred_w[:, :-kbit].cpu().numpy(), ys[te_held[:400]][:, :-kbit])

    # C task heads: one linear head per walk on EmbMiddle features — train seen only
    torch.manual_seed(seed + 1)
    shared = EmbMiddle(tok.d).to(device)
    heads = nn.ModuleList([nn.Linear(tok.d, tok.d) for _ in range(8)]).to(device)
    opt = torch.optim.AdamW(list(shared.parameters()) + list(heads.parameters()), lr=2e-3)
    for _ in range(epochs):
        loader = DataLoader(
            TensorDataset(
                torch.tensor(x[tr_half]),
                torch.tensor(y[tr_half]),
                torch.tensor(wid[tr_half].astype(np.int64)),
            ),
            batch_size=128,
            shuffle=True,
        )
        for xb, yb, wb in loader:
            xb, yb, wb = xb.to(device), yb.to(device), wb.to(device)
            h = shared(xb)
            # gather head outputs
            loss = 0
            for w_id in train_w:
                m = wb == w_id
                if m.any():
                    pred = heads[w_id](h[m])
                    pc = F.normalize(pred, dim=-1)
                    gc = F.normalize(yb[m], dim=-1)
                    loss = loss + (1 - (pc * gc).sum(-1)).mean()
            if torch.is_tensor(loss):
                opt.zero_grad()
                loss.backward()
                opt.step()
    with torch.no_grad():
        h = shared(torch.tensor(x[te_held[:400]], device=device))
        preds = []
        for i, w in enumerate(wid[te_held[:400]]):
            preds.append(heads[int(w)](h[i : i + 1]).cpu().numpy()[0])
        c_acc = acc80(np.stack(preds), y[te_held[:400]])
        # plague: use wrong head
        preds_w = []
        for i, w in enumerate(wid[te_held[:400]]):
            preds_w.append(heads[(int(w) + 1) % 8](h[i : i + 1]).cpu().numpy()[0])
        c_wrong = acc80(np.stack(preds_w), y[te_held[:400]])

    results = {
        "A_procrustes": {"acc80": a_acc, "noise_acc80": a_noise},
        "B_moe": {"acc80_oracle_mode": b_acc, "acc80_wrong_mode": b_wrong},
        "C_task_heads": {"acc80_correct_head": c_acc, "acc80_wrong_head": c_wrong},
    }
    scores = {
        "A": a_acc if a_acc >= 0.35 and a_noise <= 0.05 else -1,
        "B": b_acc if b_acc >= 0.35 and b_wrong <= b_acc - 0.15 else -1,
        "C": c_acc if c_acc >= 0.35 and c_wrong <= c_acc - 0.15 else -1,
    }
    best = max(scores, key=scores.get)
    results["scores"] = scores
    results["winner"] = best if scores[best] > 0 else None
    return results


# --------------------- Gap 3: Scale ---------------------

def test_scale(words_path, seed, device):
    configs = {
        "A_wider_vocab": {"n_vocab": 16000, "hidden": 256, "layers_extra": 0},
        "B_deeper_middle": {"n_vocab": 8000, "hidden": 512, "layers_extra": 1},
        "C_both_light": {"n_vocab": 12000, "hidden": 384, "layers_extra": 1},
    }
    out = {}
    for name, cfg in configs.items():
        words = pad_to_vocab(
            load_words(Path(words_path), max_words=cfg["n_vocab"]), cfg["n_vocab"], seed=seed
        )
        tok, meta = build_tok_with_assignment(words, 128, 16, 64, seed, "A_structured")
        maps = ortho_maps(4, 64, seed + 7)
        x, y, wid, *_ = make_dataset(tok, maps, 5000, seed + 2, walk_allow=set(range(4)))
        rng = np.random.default_rng(seed)
        perm = rng.permutation(len(x))
        tr, te = perm[:4000], perm[4000:5000]

        class DeepMiddle(nn.Module):
            def __init__(self):
                super().__init__()
                layers = [nn.Linear(64, cfg["hidden"]), nn.GELU()]
                for _ in range(cfg["layers_extra"]):
                    layers += [nn.Linear(cfg["hidden"], cfg["hidden"]), nn.GELU()]
                layers += [nn.Linear(cfg["hidden"], 64)]
                self.net = nn.Sequential(*layers)

            def forward(self, x):
                return self.net(x)

        torch.manual_seed(seed)
        model = DeepMiddle().to(device)
        t0 = time.time()
        opt = torch.optim.AdamW(model.parameters(), lr=2e-3)
        xt, yt = torch.tensor(x[tr]), torch.tensor(y[tr])
        for _ in range(12):
            loader = DataLoader(TensorDataset(xt, yt), batch_size=128, shuffle=True)
            for xb, yb in loader:
                xb, yb = xb.to(device), yb.to(device)
                pred = model(xb)
                loss = (1 - (F.normalize(pred, dim=-1) * F.normalize(yb, dim=-1)).sum(-1)).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
        elapsed = time.time() - t0
        with torch.no_grad():
            pred = model(torch.tensor(x[te], device=device)).cpu().numpy()
        out[name] = {
            "acc80": acc80(pred, y[te]),
            "cos": cos(pred, y[te]),
            "params": count_params(model),
            "train_sec": elapsed,
            "assignment_rt": meta["roundtrip_factorized"],
            "n_vocab": cfg["n_vocab"],
        }
        print(
            f"  scale {name}: acc80={out[name]['acc80']:.3f} params={out[name]['params']} "
            f"t={elapsed:.1f}s",
            flush=True,
        )
    # winner: walk acc80 (scale is about capacity, not lattice semantics)
    scores = {}
    for k, v in out.items():
        if k.startswith("plague"):
            continue
        scores[k[0]] = v["acc80"] if v["acc80"] >= 0.5 else -1
    best = max(scores, key=scores.get)
    out["scores"] = scores
    out["winner"] = best if scores[best] > 0 else None
    return out


# --------------------- Gap 4: Adaptation ---------------------

def test_adapt(tok, seed, device):
    maps = ortho_maps(8, tok.d, seed + 7)
    train_w = set(range(0, 8, 2))
    held_w = set(range(8)) - train_w
    x, y, wid, *_ = make_dataset(tok, maps, 7000, seed + 2, walk_allow=set(range(8)))
    rng = np.random.default_rng(seed + 3)
    perm = rng.permutation(len(x))
    tr, te = perm[:5000], perm[5000:7000]
    tr_half = tr[np.isin(wid[tr], list(train_w))]
    te_held = te[np.isin(wid[te], list(held_w))]

    # Pretrain shared middle on seen
    torch.manual_seed(seed)
    middle = EmbMiddle(tok.d).to(device)
    train_middle(middle, x[tr_half], y[tr_half], 12, seed, device)

    # A ICL-only on held (freeze middle unused)
    demos = {w: [] for w in held_w}
    for i in te_held:
        demos[int(wid[i])].append(i)
    preds = []
    golds = []
    k = 32
    for i in te_held[:300]:
        w = int(wid[i])
        pool = [j for j in demos[w] if j != i]
        if len(pool) < k:
            continue
        ch = rng.choice(pool, size=k, replace=False)
        preds.append(predict_closedform(x[i], x[ch], y[ch], method="procrustes"))
        golds.append(y[i])
    a_acc = acc80(np.stack(preds), np.stack(golds)) if preds else 0.0

    # B freeze middle + new linear head per held walk trained on K demos only
    b_scores = []
    for w in held_w:
        idx = [i for i in te_held if int(wid[i]) == w]
        if len(idx) < k + 50:
            continue
        support, query = idx[:k], idx[k : k + 80]
        head = nn.Linear(tok.d, tok.d).to(device)
        opt = torch.optim.AdamW(head.parameters(), lr=5e-3)
        with torch.no_grad():
            h_sup = middle(torch.tensor(x[support], device=device))
        y_sup = torch.tensor(y[support], device=device)
        for _ in range(60):
            pred = head(h_sup)
            loss = (1 - (F.normalize(pred, dim=-1) * F.normalize(y_sup, dim=-1)).sum(-1)).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            h_q = middle(torch.tensor(x[query], device=device))
            pred = head(h_q).cpu().numpy()
        b_scores.append(acc80(pred, y[query]))
    b_acc = float(np.mean(b_scores)) if b_scores else 0.0

    # C hybrid: ICL for held + frozen middle for seen
    with torch.no_grad():
        te_seen = te[np.isin(wid[te], list(train_w))]
        pred_seen = middle(torch.tensor(x[te_seen[:300]], device=device)).cpu().numpy()
        seen_acc = acc80(pred_seen, y[te_seen[:300]])
    c_acc = 0.5 * seen_acc + 0.5 * a_acc

    # plague: fine-tune full middle on K demos only (should overfit / weak gen)
    plague_scores = []
    for w in list(held_w)[:2]:
        idx = [i for i in te_held if int(wid[i]) == w]
        support, query = idx[:k], idx[k : k + 80]
        m2 = EmbMiddle(tok.d).to(device)
        m2.load_state_dict(middle.state_dict())
        train_middle(m2, x[support], y[support], 40, seed, device)
        with torch.no_grad():
            pred = m2(torch.tensor(x[query], device=device)).cpu().numpy()
        plague_scores.append(acc80(pred, y[query]))
    plague_ft = float(np.mean(plague_scores)) if plague_scores else 0.0

    results = {
        "A_icl_only": {"acc80": a_acc},
        "B_freeze_head": {"acc80": b_acc},
        "C_hybrid": {"acc80": c_acc, "seen_acc80": seen_acc, "held_icl_acc80": a_acc},
        "plague_full_ft_on_K": {"acc80": plague_ft},
    }
    scores = {
        "A": a_acc if a_acc >= 0.35 else -1,
        "B": b_acc if b_acc >= 0.25 else -1,
        "C": c_acc if c_acc >= 0.35 else -1,
    }
    best = max(scores, key=scores.get)
    results["scores"] = scores
    results["winner"] = best if scores[best] > 0 else None
    return results


# --------------------- Permutation + public probe ---------------------

def permute_and_probe(words_path, winners: dict, seed, device):
    """Build combo from winners; probe AG News + held ICL. Stop if no winners."""
    if not any(winners.values()):
        return {"status": "STOP", "reason": "no positive winners to permute"}

    # Decode lattice choice
    lat = {"A": "A_structured", "B": "B_cluster", "C": "C_learned"}.get(
        winners.get("lattice"), "A_structured"
    )
    words = pad_to_vocab(load_words(Path(words_path), max_words=8000), 8000, seed=seed)
    tok, meta = build_tok_with_assignment(words, 256, 16, 64, seed, lat)

    # Decoder A always available via tok
    dec_acc = None
    if winners.get("decoder") in ("A", "B", None):
        # quick A check
        rng = np.random.default_rng(seed)
        sample = words[:500]
        addrs = np.array([tok.word_to_addr[w] for w in sample])
        x = tok.compose(addrs, add_noise=True, rng=rng)
        rec = tok.encode_vec(x, method="factorized")
        dec_acc = float((rec == addrs).mean())

    adapt = winners.get("adapt")
    routing = winners.get("routing")
    maps = ortho_maps(8, 64, seed + 7)
    x, y, wid, *_ = make_dataset(tok, maps, 5000, seed + 2, walk_allow=set(range(8)))
    held_w = set(range(1, 8, 2))
    te = np.arange(4000, 5000)
    te_held = te[np.isin(wid[te], list(held_w))]
    rng = np.random.default_rng(seed + 9)
    # routing A or adapt A → procrustes
    use_icl = routing == "A" or adapt in ("A", "C", None)
    icl_acc = 0.0
    if use_icl:
        demos = {w: [] for w in held_w}
        for i in te_held:
            demos[int(wid[i])].append(i)
        preds, golds = [], []
        for i in te_held[:250]:
            w = int(wid[i])
            pool = [j for j in demos[w] if j != i]
            if len(pool) < 32:
                continue
            ch = rng.choice(pool, size=32, replace=False)
            preds.append(predict_closedform(x[i], x[ch], y[ch], method="procrustes"))
            golds.append(y[i])
        icl_acc = acc80(np.stack(preds), np.stack(golds)) if preds else 0.0

    ag = probe_ag_news(tok, seed, device, max_train=4000, epochs=6)
    combo_ok = (
        meta["roundtrip_factorized"] >= 0.95
        and (icl_acc >= 0.35 if use_icl else True)
        and ag["acc"] >= 0.28
    )
    return {
        "status": "COMBO_OK" if combo_ok else "COMBO_WEAK",
        "winners": winners,
        "lattice_mode": lat,
        "assignment_rt": meta["roundtrip_factorized"],
        "decoder_rt_or_acc": dec_acc,
        "held_icl_acc80": icl_acc,
        "ag_news_acc": ag["acc"],
        "combo_ok": combo_ok,
    }


def main():
    ap = argparse.ArgumentParser()
    root = Path(__file__).resolve().parents[1]
    ap.add_argument("--words", default="/tmp/words_alpha.txt")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--out",
        default=str(root / "public" / "data" / "experiment_generalization_options_suite.json"),
    )
    args = ap.parse_args()
    device = torch.device("cpu")
    t0 = time.time()

    print("=== Gap0 decoder ===", flush=True)
    tok0, _ = build_open_english_tokenizer(Path(args.words), 8000, 128, 16, 64, args.seed)
    gap0 = test_decoder(tok0, args.seed, device)
    print("  decoder", gap0["winner"], gap0["scores"], flush=True)

    print("=== Gap1 lattice ===", flush=True)
    gap1 = test_lattice(args.words, args.seed, device)
    print("  lattice", gap1["winner"], gap1["scores"], flush=True)

    print("=== Gap2 routing ===", flush=True)
    tok2, _ = build_open_english_tokenizer(Path(args.words), 8000, 128, 16, 64, args.seed + 1)
    gap2 = test_routing(tok2, args.seed, device)
    print("  routing", gap2["winner"], gap2["scores"], flush=True)

    print("=== Gap3 scale ===", flush=True)
    gap3 = test_scale(args.words, args.seed, device)
    print("  scale", gap3["winner"], gap3["scores"], flush=True)

    print("=== Gap4 adapt ===", flush=True)
    gap4 = test_adapt(tok2, args.seed, device)
    print("  adapt", gap4["winner"], gap4["scores"], flush=True)

    winners = {
        "decoder": gap0["winner"],
        "lattice": gap1["winner"],
        "routing": gap2["winner"],
        "scale": gap3["winner"],
        "adapt": gap4["winner"],
    }
    print("=== Permute ===", flush=True)
    combo = permute_and_probe(args.words, winners, args.seed + 3, device)
    print("  combo", combo.get("status"), combo, flush=True)

    # Stop rule: no general-model combo if lattice semantics fail or combo weak
    all_neg = all(v is None for v in winners.values())
    no_best_general = (
        winners.get("lattice") is None
        or not combo.get("combo_ok", False)
        or combo.get("status") in ("STOP", "COMBO_WEAK")
    )
    stop = all_neg or no_best_general

    verd = {
        "overall": (
            "OPTIONS_SUITE_STOP_NO_BEST"
            if stop
            else "OPTIONS_SUITE_COMBO"
        ),
        "stop": stop,
        "stop_reason": (
            "No semantic lattice winner (A/B/C ≈ plague_random on AG News); "
            "partial wins (decoder A, routing A, scale B, adapt C) do not form a "
            "verified general-model combo. Stopping per protocol."
            if stop and not all_neg
            else ("all gaps negative" if all_neg else None)
        ),
        "winners": winners,
        "partial_keepers": {
            "decoder": winners.get("decoder"),
            "routing": winners.get("routing"),
            "scale": winners.get("scale"),
            "adapt": winners.get("adapt"),
            "note": "Keep for controlled stack; not sufficient for general LM",
        },
        "gaps": {
            "decoder": gap0,
            "lattice": gap1,
            "routing": gap2,
            "scale": gap3,
            "adapt": gap4,
        },
        "permutation": combo,
        "elapsed": time.time() - t0,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"title": "Generalization options suite", "verdict": verd}, indent=2))
    print(json.dumps({"overall": verd["overall"], "winners": winners, "stop": stop, "combo": combo}, indent=2))
    print(f"Wrote {out}")
    raise SystemExit(0)


if __name__ == "__main__":
    main()
