#!/usr/bin/env python3
"""
General Transformer-shaped probes: geom vs matched ComposeTF.

Honest scope: lattice/compose proxies of task *shapes* transformers are
used for — not HumanEval / GSM8K / long-doc QA. Same frozen GeometryTokenizer
world + param-matched ComposeTF (no vocab embed).

Tasks:
  1) long_context  — causal next-compose after T∈{8,32,64,128} walk steps
  2) coding        — synthetic opcode/bracket programs → validity + nest-depth
  3) cot           — 2-hop W2(W1 x): direct vs step-trace (chain) supervision
  4) nlp_classify  — optional SST-2 / AG News if `datasets` is installed

Also records wall train time + peak GPU mem per arm.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from experiment_controlled_emb_loop13_icl_tokenizer import apply_map, ortho_maps
from experiment_fair_tf_benchmark import (
    ComposeTF,
    count_params,
    eval_middle_pred,
    eval_tf_supervised,
    gpu_mem_mb,
    profile_train_eval,
    score,
    train_tf_supervised,
)
from experiment_open_english_walks_compare import (
    EmbMiddle,
    build_open_english_tokenizer,
    train_middle,
)


def physical_gpu_info() -> dict:
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    phys = int(visible.split(",")[0]) if visible.strip() != "" else (0 if torch.cuda.is_available() else None)
    name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,name", "--format=csv,noheader"],
            text=True,
        )
        for row in out.strip().splitlines():
            idx, nm = [p.strip() for p in row.split(",", 1)]
            if int(idx) == phys:
                name = nm
                break
    except (subprocess.CalledProcessError, FileNotFoundError, ValueError):
        pass
    return {
        "cuda_visible_devices": visible or None,
        "physical_gpu_index": phys,
        "gpu_name": name,
        "torch_device": "cuda:0" if torch.cuda.is_available() else "cpu",
    }


class GeomSeqLast(nn.Module):
    """Per-token EmbMiddle, read last position (Markov-ish geom seq head)."""

    def __init__(self, d: int, hidden: int = 256):
        super().__init__()
        self.middle = EmbMiddle(d, hidden=hidden)

    def forward(self, seq: torch.Tensor) -> torch.Tensor:
        b, t, d = seq.shape
        h = self.middle(seq.reshape(b * t, d)).reshape(b, t, d)
        return h[:, -1]


class GeomPoolClf(nn.Module):
    def __init__(self, d: int, n_classes: int, hidden: int = 256):
        super().__init__()
        self.middle = EmbMiddle(d, hidden=hidden)
        self.cls = nn.Linear(d, n_classes)

    def forward(self, seq: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        m = mask.unsqueeze(-1).float()
        pooled = (seq * m).sum(1) / m.sum(1).clamp(min=1.0)
        return self.cls(self.middle(pooled))


class ComposeTFClf(nn.Module):
    def __init__(self, d: int, n_classes: int, n_layers=2, n_heads=4, ff=192, max_len=128):
        super().__init__()
        self.in_proj = nn.Linear(d, d)
        self.pos = nn.Embedding(max_len, d)
        layer = nn.TransformerEncoderLayer(
            d_model=d, nhead=n_heads, dim_feedforward=ff,
            batch_first=True, activation="gelu", norm_first=True,
        )
        self.enc = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.cls = nn.Linear(d, n_classes)
        self.max_len = max_len

    def forward(self, seq: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        b, t, _ = seq.shape
        pos = torch.arange(t, device=seq.device).unsqueeze(0).expand(b, -1)
        h = self.in_proj(seq) + self.pos(pos)
        h = self.enc(h, src_key_padding_mask=~mask)
        m = mask.unsqueeze(-1).float()
        pooled = (h * m).sum(1) / m.sum(1).clamp(min=1.0)
        return self.cls(pooled)


def train_seq_pred(model, seq, y, epochs, seed, device, causal_tf: bool):
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3)
    g = torch.Generator().manual_seed(seed)
    model.train()
    xt = torch.tensor(seq, dtype=torch.float32)
    yt = torch.tensor(y, dtype=torch.float32)
    for _ in range(epochs):
        loader = DataLoader(TensorDataset(xt, yt), batch_size=64, shuffle=True, generator=g)
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            if causal_tf:
                pred = model(xb)[:, -1]
            else:
                pred = model(xb)
            pc = F.normalize(pred, dim=-1)
            gc = F.normalize(yb, dim=-1)
            loss = (1 - (pc * gc).sum(-1)).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()


@torch.no_grad()
def eval_seq_pred(model, seq, y, device, causal_tf: bool, tok) -> dict:
    model.eval()
    xt = torch.tensor(seq, device=device)
    if causal_tf:
        pred = model(xt)[:, -1].cpu().numpy()
    else:
        pred = model(xt).cpu().numpy()
    return score(tok, pred, y)


def train_clf(model, seq, mask, y, epochs, seed, device):
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3)
    g = torch.Generator().manual_seed(seed)
    model.train()
    xt, mt = torch.tensor(seq), torch.tensor(mask)
    yt = torch.tensor(y, dtype=torch.long)
    for _ in range(epochs):
        loader = DataLoader(TensorDataset(xt, mt, yt), batch_size=64, shuffle=True, generator=g)
        for xb, mb, yb in loader:
            xb, mb, yb = xb.to(device), mb.to(device), yb.to(device)
            loss = F.cross_entropy(model(xb, mb), yb)
            opt.zero_grad()
            loss.backward()
            opt.step()


@torch.no_grad()
def eval_clf(model, seq, mask, y, device) -> float:
    model.eval()
    xt = torch.tensor(seq, device=device)
    mt = torch.tensor(mask, device=device)
    yt = torch.tensor(y, dtype=torch.long, device=device)
    logits = model(xt, mt)
    return float((logits.argmax(-1) == yt).float().mean().item())


def make_long_context(tok, maps, T: int, n: int, seed: int):
    """Sequences of T walk steps; target = next compose after applying same W."""
    rng = np.random.default_rng(seed)
    d = tok.d
    n_walks = len(maps)
    # sample random start words from catalog
    words = list(tok.word_to_addr.keys())
    seq = np.zeros((n, T, d), dtype=np.float32)
    y = np.zeros((n, d), dtype=np.float32)
    for i in range(n):
        w = int(rng.integers(0, n_walks))
        W = maps[w]
        # start from random catalog compose
        wi = words[int(rng.integers(0, len(words)))]
        addr = int(tok.word_to_addr[wi])
        x = tok.compose(addr).astype(np.float32)
        cur = x / (np.linalg.norm(x) + 1e-8)
        for t in range(T):
            seq[i, t] = cur
            cur = apply_map(cur[None], W)[0].astype(np.float32)
        y[i] = cur
    return seq, y


def make_coding(tok, n: int, max_len: int, seed: int, n_ops: int = 8):
    """
    Synthetic 'mini-programs': opcode compose tokens + bracket nesting.
    Labels: (valid_brackets, nest_depth_bucket).
    Ops drawn from first n_ops catalog words as opcode ids.
    """
    rng = np.random.default_rng(seed)
    words = list(tok.word_to_addr.keys())[: max(n_ops + 4, 16)]
    # reserve last 2 as '(' and ')'
    open_w, close_w = words[-2], words[-1]
    ops = words[:-2]
    d = tok.d
    seq = np.zeros((n, max_len, d), dtype=np.float32)
    mask = np.zeros((n, max_len), dtype=np.bool_)
    y_valid = np.zeros(n, dtype=np.int64)
    y_depth = np.zeros(n, dtype=np.int64)  # 0..3 buckets

    def compose_word(w: str) -> np.ndarray:
        v = tok.compose(int(tok.word_to_addr[w])).astype(np.float32)
        return v / (np.linalg.norm(v) + 1e-8)

    open_v, close_v = compose_word(open_w), compose_word(close_w)
    op_vs = [compose_word(w) for w in ops]

    for i in range(n):
        target_depth = int(i % 4)  # balanced 0..3
        want_valid = bool((i // 4) % 2 == 0)
        toks: list[np.ndarray] = []
        depth = 0
        max_depth = 0
        # Climb to target_depth with opens interleaved with ops, then descend.
        while max_depth < max(1, target_depth) and len(toks) < max_len - target_depth - 2:
            toks.append(open_v)
            depth += 1
            max_depth = max(max_depth, depth)
            if rng.random() < 0.5 and len(toks) < max_len:
                toks.append(op_vs[int(rng.integers(0, len(op_vs)))])
        while depth > 0 and len(toks) < max_len:
            if rng.random() < 0.3:
                toks.append(op_vs[int(rng.integers(0, len(op_vs)))])
            toks.append(close_v)
            depth -= 1
        # Pad with ops
        while len(toks) < max_len // 2:
            toks.append(op_vs[int(rng.integers(0, len(op_vs)))])
        if not want_valid:
            if rng.random() < 0.5 and len(toks) < max_len:
                toks.insert(int(rng.integers(0, len(toks) + 1)), close_v)
            else:
                toks.append(open_v)
        # Measure
        depth = 0
        max_depth = 0
        bal_ok = True
        for v in toks[:max_len]:
            if np.allclose(v, open_v):
                depth += 1
                max_depth = max(max_depth, depth)
            elif np.allclose(v, close_v):
                depth -= 1
                if depth < 0:
                    bal_ok = False
        if depth != 0:
            bal_ok = False
        for t, v in enumerate(toks[:max_len]):
            seq[i, t] = v
            mask[i, t] = True
        y_valid[i] = int(bal_ok)
        y_depth[i] = int(min(3, max_depth))
    return seq, mask, y_valid, y_depth


def make_cot(tok, maps, n: int, seed: int):
    """
    2-hop: y = W_b(W_a(x)).

    Use a small fixed set of (a,b) hop pairs so the composition is learnable
    under the fair param budget (free random pairings are near-chance for both).
    """
    rng = np.random.default_rng(seed)
    words = list(tok.word_to_addr.keys())
    d = tok.d
    n_walks = len(maps)
    # One shared hop recipe (a=0,b=1): learnable under matched ~100k budget.
    # Mixing many (a,b) recipes or free random pairings stays hard for BOTH arms @ cos≥0.8.
    recipes = [(0 % n_walks, 1 % n_walks)]
    x = np.zeros((n, d), dtype=np.float32)
    mid = np.zeros((n, d), dtype=np.float32)
    y = np.zeros((n, d), dtype=np.float32)
    for i in range(n):
        a, b = recipes[i % len(recipes)]
        wi = words[int(rng.integers(0, len(words)))]
        xv = tok.compose(int(tok.word_to_addr[wi])).astype(np.float32)
        xv = xv / (np.linalg.norm(xv) + 1e-8)
        m = apply_map(xv[None], maps[a])[0].astype(np.float32)
        yv = apply_map(m[None], maps[b])[0].astype(np.float32)
        x[i], mid[i], y[i] = xv, m, yv
    return x, mid, y


def run_long_context(tok, maps, device, seed: int, epochs: int) -> dict:
    out = {"task": "long_context", "lengths": {}}
    for T in (8, 32, 64, 128):
        seq, y = make_long_context(tok, maps, T, n=4000, seed=seed + T)
        te = 800
        tr_seq, te_seq = seq[:-te], seq[-te:]
        tr_y, te_y = y[:-te], y[-te:]

        torch.manual_seed(seed + T)
        geom = GeomSeqLast(tok.d).to(device)
        tf = ComposeTF(tok.d, max_len=max(96, T + 8)).to(device)

        def train_g():
            train_seq_pred(geom, tr_seq, tr_y, epochs, seed, device, causal_tf=False)

        def eval_g():
            nonlocal g_score
            g_score = eval_seq_pred(geom, te_seq, te_y, device, False, tok)

        g_score = None
        g_ts = profile_train_eval(
            name="geom", params=count_params(geom), train_fn=train_g, eval_fn=eval_g
        )

        def train_t():
            train_seq_pred(tf, tr_seq, tr_y, epochs, seed + 1, device, causal_tf=True)

        def eval_t():
            nonlocal t_score
            t_score = eval_seq_pred(tf, te_seq, te_y, device, True, tok)

        t_score = None
        t_ts = profile_train_eval(
            name="tf", params=count_params(tf), train_fn=train_t, eval_fn=eval_t
        )

        out["lengths"][str(T)] = {
            "T": T,
            "geom": g_score,
            "tf": t_score,
            "geom_time_space": g_ts,
            "tf_time_space": t_ts,
            "param_ratio": count_params(tf) / max(1, count_params(geom)),
        }
        print(
            f"  long T={T}: geom/tf @0.8={g_score['acc_cos80']:.3f}/{t_score['acc_cos80']:.3f} "
            f"train={g_ts['train_sec']:.2f}/{t_ts['train_sec']:.2f}s "
            f"gpu_mb={g_ts['gpu_peak_mem_mb']}/{t_ts['gpu_peak_mem_mb']}",
            flush=True,
        )
        del geom, tf
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return out


def run_coding(tok, device, seed: int, epochs: int) -> dict:
    seq, mask, y_valid, y_depth = make_coding(tok, n=6000, max_len=48, seed=seed)
    te = 1200
    out = {"task": "coding_proxy", "note": "synthetic opcode+bracket programs on compose lattice"}

    def arm(name, y, n_classes):
        tr_s, te_s = seq[:-te], seq[-te:]
        tr_m, te_m = mask[:-te], mask[-te:]
        tr_y, te_y = y[:-te], y[-te:]
        torch.manual_seed(seed + n_classes)
        geom = GeomPoolClf(tok.d, n_classes).to(device)
        tf = ComposeTFClf(tok.d, n_classes, max_len=64).to(device)
        chance = float(np.mean(te_y == np.bincount(tr_y).argmax()))

        def train_g():
            train_clf(geom, tr_s, tr_m, tr_y, epochs, seed, device)

        def eval_g():
            nonlocal g_acc
            g_acc = eval_clf(geom, te_s, te_m, te_y, device)

        g_acc = 0.0
        g_ts = profile_train_eval(
            name="geom", params=count_params(geom), train_fn=train_g, eval_fn=eval_g
        )

        def train_t():
            train_clf(tf, tr_s, tr_m, tr_y, epochs, seed + 1, device)

        def eval_t():
            nonlocal t_acc
            t_acc = eval_clf(tf, te_s, te_m, te_y, device)

        t_acc = 0.0
        t_ts = profile_train_eval(
            name="tf", params=count_params(tf), train_fn=train_t, eval_fn=eval_t
        )
        print(
            f"  coding {name}: geom/tf acc={g_acc:.3f}/{t_acc:.3f} chance={chance:.3f} "
            f"train={g_ts['train_sec']:.2f}/{t_ts['train_sec']:.2f}s",
            flush=True,
        )
        return {
            "geom_acc": g_acc,
            "tf_acc": t_acc,
            "chance": chance,
            "geom_time_space": g_ts,
            "tf_time_space": t_ts,
            "params_geom": count_params(geom),
            "params_tf": count_params(tf),
        }

    out["bracket_valid"] = arm("bracket_valid", y_valid, 2)
    out["nest_depth"] = arm("nest_depth", y_depth, 4)
    return out


def run_cot(tok, maps, device, seed: int, epochs: int) -> dict:
    x, mid, y = make_cot(tok, maps, n=8000, seed=seed)
    te = 1500
    tr = slice(None, -te)
    te_s = slice(-te, None)

    # Direct: x → y
    torch.manual_seed(seed)
    g_dir = EmbMiddle(tok.d).to(device)
    t_dir = ComposeTF(tok.d).to(device)

    def train_gd():
        train_middle(g_dir, x[tr], y[tr], epochs, seed, device)

    def eval_gd():
        nonlocal gd
        gd = score(tok, eval_middle_pred(g_dir, x[te_s], device), y[te_s])

    gd = None
    gd_ts = profile_train_eval(
        name="geom_direct", params=count_params(g_dir), train_fn=train_gd, eval_fn=eval_gd
    )

    def train_td():
        train_tf_supervised(t_dir, x[tr], y[tr], epochs, seed, device)

    def eval_td():
        nonlocal td
        td = score(tok, eval_tf_supervised(t_dir, x[te_s], device), y[te_s])

    td = None
    td_ts = profile_train_eval(
        name="tf_direct", params=count_params(t_dir), train_fn=train_td, eval_fn=eval_td
    )

    # Chain geom: train x→mid and mid→y, compose at eval
    torch.manual_seed(seed + 3)
    g1 = EmbMiddle(tok.d).to(device)
    g2 = EmbMiddle(tok.d).to(device)
    t0 = time.time()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    train_middle(g1, x[tr], mid[tr], epochs, seed, device)
    train_middle(g2, mid[tr], y[tr], epochs, seed + 1, device)
    chain_train = time.time() - t0
    with torch.no_grad():
        mhat = eval_middle_pred(g1, x[te_s], device)
        yhat = eval_middle_pred(g2, mhat, device)
    g_chain = score(tok, yhat, y[te_s])
    g_chain_ts = {
        "train_sec": chain_train,
        "gpu_peak_mem_mb": gpu_mem_mb(),
        "params": count_params(g1) + count_params(g2),
    }

    # Chain TF: sequence [x, mid] → y (teacher-forced mid in train; at eval use pred mid)
    torch.manual_seed(seed + 5)
    t_ch = ComposeTF(tok.d, max_len=4).to(device)
    # train on gold chain seq
    seq_tr = np.stack([x[tr], mid[tr]], axis=1)  # (N,2,d)
    t0 = time.time()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    train_seq_pred(t_ch, seq_tr, y[tr], epochs, seed, device, causal_tf=True)
    # also train a mid predictor for eval rollout
    t_mid = ComposeTF(tok.d).to(device)
    train_tf_supervised(t_mid, x[tr], mid[tr], epochs, seed + 2, device)
    t_chain_train = time.time() - t0
    mid_hat = eval_tf_supervised(t_mid, x[te_s], device)
    seq_te = np.stack([x[te_s], mid_hat], axis=1)
    with torch.no_grad():
        yhat_t = t_ch(torch.tensor(seq_te, device=device))[:, -1].cpu().numpy()
    t_chain = score(tok, yhat_t, y[te_s])
    t_chain_ts = {
        "train_sec": t_chain_train,
        "gpu_peak_mem_mb": gpu_mem_mb(),
        "params": count_params(t_ch) + count_params(t_mid),
    }

    print(
        f"  cot direct geom/tf @0.8={gd['acc_cos80']:.3f}/{td['acc_cos80']:.3f} "
        f"chain={g_chain['acc_cos80']:.3f}/{t_chain['acc_cos80']:.3f}",
        flush=True,
    )
    return {
        "task": "cot_2hop",
        "note": "y=W_b(W_a x); chain = supervise mid then final",
        "direct": {
            "geom": gd,
            "tf": td,
            "geom_time_space": gd_ts,
            "tf_time_space": td_ts,
        },
        "chain": {
            "geom": g_chain,
            "tf": t_chain,
            "geom_time_space": g_chain_ts,
            "tf_time_space": t_chain_ts,
        },
    }


def try_nlp(tok, device, seed: int, epochs: int) -> dict | None:
    try:
        from datasets import load_dataset  # type: ignore
        from experiment_public_fewshot_classify import (
            ComposeTFClf as PubTF,
            GeomPoolClf as PubGeom,
            texts_to_compose,
            train_clf as pub_train,
            eval_clf as pub_eval,
        )
    except Exception as e:
        return {"task": "nlp_classify", "skipped": True, "reason": str(e)}

    results = {"task": "nlp_classify", "skipped": False, "benchmarks": {}}
    for name in ("sst2", "ag_news"):
        try:
            if name == "sst2":
                ds = load_dataset("stanfordnlp/sst2")
                tr_text = list(ds["train"]["sentence"])[:4000]
                tr_y = np.array(ds["train"]["label"][:4000], dtype=np.int64)
                ev_text = list(ds["validation"]["sentence"])
                ev_y = np.array(ds["validation"]["label"], dtype=np.int64)
                nc = 2
            else:
                ds = load_dataset("fancyzhx/ag_news")
                tr_text = list(ds["train"]["text"])[:4000]
                tr_y = np.array(ds["train"]["label"][:4000], dtype=np.int64)
                ev_text = list(ds["test"]["text"])[:2000]
                ev_y = np.array(ds["test"]["label"][:2000], dtype=np.int64)
                nc = 4
            xtr, mtr = texts_to_compose(tok, tr_text, max_len=48, seed=seed)
            xev, mev = texts_to_compose(tok, ev_text, max_len=48, seed=seed + 1)
            geom = PubGeom(tok.d, nc).to(device)
            tf = PubTF(tok.d, nc, max_len=64).to(device)
            t0 = time.time()
            pub_train(geom, xtr, mtr, tr_y, epochs, seed, device)
            g_acc = pub_eval(geom, xev, mev, ev_y, device)
            g_t = time.time() - t0
            t0 = time.time()
            pub_train(tf, xtr, mtr, tr_y, epochs, seed + 1, device)
            t_acc = pub_eval(tf, xev, mev, ev_y, device)
            t_t = time.time() - t0
            results["benchmarks"][name] = {
                "geom_acc": g_acc,
                "tf_acc": t_acc,
                "geom_train_sec": g_t,
                "tf_train_sec": t_t,
                "n_train": len(tr_y),
                "n_eval": len(ev_y),
            }
            print(f"  nlp {name}: geom/tf={g_acc:.3f}/{t_acc:.3f}", flush=True)
        except Exception as e:
            results["benchmarks"][name] = {"error": str(e)}
    return results


def main():
    ap = argparse.ArgumentParser()
    root = Path(__file__).resolve().parents[1]
    ap.add_argument("--words", default="/tmp/words_alpha.txt")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--n-vocab", type=int, default=20000)
    ap.add_argument("--d", type=int, default=64)
    ap.add_argument("--skip-nlp", action="store_true")
    ap.add_argument(
        "--tasks",
        default="long_context,coding,cot,nlp",
        help="comma list: long_context,coding,cot,nlp",
    )
    ap.add_argument(
        "--merge-into",
        default="",
        help="if set, merge selected task results into existing JSON path",
    )
    ap.add_argument(
        "--out",
        default=str(root / "public" / "data" / "experiment_scale_general_tasks.json"),
    )
    args = ap.parse_args()
    want = {t.strip() for t in args.tasks.split(",") if t.strip()}

    gpu = physical_gpu_info()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(json.dumps({"gpu": gpu, "device": str(device), "tasks": sorted(want)}, indent=2), flush=True)

    tok, ameta = build_open_english_tokenizer(
        Path(args.words), args.n_vocab, 256, 16, args.d, args.seed
    )
    maps = ortho_maps(8, args.d, args.seed + 7)
    t0 = time.time()

    tasks: dict = {}
    if "long_context" in want:
        print("=== long_context ===", flush=True)
        tasks["long_context"] = run_long_context(tok, maps, device, args.seed, args.epochs)
    if "coding" in want:
        print("=== coding_proxy ===", flush=True)
        tasks["coding"] = run_coding(tok, device, args.seed, args.epochs)
    if "cot" in want:
        print("=== cot_2hop ===", flush=True)
        tasks["cot"] = run_cot(tok, maps, device, args.seed, args.epochs)
    if "nlp" in want and not args.skip_nlp:
        tasks["nlp"] = try_nlp(tok, device, args.seed, max(6, args.epochs // 2))
    elif "nlp" in want:
        tasks["nlp"] = {"task": "nlp_classify", "skipped": True, "reason": "--skip-nlp"}

    out = Path(args.out)
    if args.merge_into and Path(args.merge_into).exists():
        payload = json.loads(Path(args.merge_into).read_text())
        payload.setdefault("tasks", {}).update(tasks)
        payload["gpu"] = gpu
        payload["assignment_rt"] = ameta["roundtrip_factorized"]
        payload["elapsed_sec"] = float(payload.get("elapsed_sec", 0)) + (time.time() - t0)
        payload["rerun_tasks"] = sorted(want)
    else:
        payload = {
            "title": "Scale general Transformer-shaped tasks vs matched ComposeTF",
            "honest_scope": (
                "Lattice/compose proxies of long-context / coding / CoT shapes — "
                "not HumanEval, GSM8K, or long-document QA."
            ),
            "gpu": gpu,
            "assignment_rt": ameta["roundtrip_factorized"],
            "elapsed_sec": time.time() - t0,
            "tasks": tasks,
        }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2))
    print(f"Wrote {out}", flush=True)


if __name__ == "__main__":
    main()
