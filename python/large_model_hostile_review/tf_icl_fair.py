#!/usr/bin/env python3
"""Is ComposeTF's half_icl = 0.0 architectural, or a training-budget artifact?

Same param-matched ComposeTF (d=64, 2 layers, 4 heads, ff=192, max_len=2K+1),
same cosine loss, evaluated on the exact published held-walk episodes
(build_episodes(..., rng=seed+50)). Three meta-training regimes:

  published : 4 fixed train-walk maps, 8 AdamW steps (IMM-49 defaults)
  fixed4    : 4 fixed train-walk maps, N steps (task diversity still 4)
  garg      : fresh W = 0.75Q + 0.25I per episode, x from train-walk rows only, N steps

No held-walk cabinet, map, or row is used in training.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from paths import WORDS, out_path

from experiment_controlled_emb_loop13_icl_tokenizer import ortho_maps  # noqa: E402
from experiment_fair_tf_benchmark import (  # noqa: E402
    ComposeTF,
    build_episodes,
    count_params,
    eval_tf_icl,
    score,
    train_tf_icl,
    train_tf_supervised,
)
from experiment_imm3_public_recheck import PUBLISHED  # noqa: E402
from experiment_open_english_walks_compare import (  # noqa: E402
    build_open_english_tokenizer,
    make_dataset,
)

BF = PUBLISHED["fair_tf"]["budget"]
K = 32


def fresh_maps(rng: np.random.Generator, n: int, d: int) -> np.ndarray:
    a = rng.normal(0, 1, size=(n, d, d))
    q, _ = np.linalg.qr(a)
    return (0.75 * q + 0.25 * np.eye(d)[None]).astype(np.float32)


def sample_batch(x, pools, train_walks, maps_fixed, rng, bsz, d, garg: bool):
    seq = np.zeros((bsz, 2 * K + 1, d), dtype=np.float32)
    gold = np.zeros((bsz, d), dtype=np.float32)
    ws = fresh_maps(rng, bsz, d) if garg else None
    for b in range(bsz):
        w = int(rng.choice(train_walks))
        idx = rng.choice(pools[w], size=K + 1, replace=False)
        xs = x[idx]
        W = ws[b] if garg else maps_fixed[w]
        ys = xs @ W.T
        ys /= np.linalg.norm(ys, axis=-1, keepdims=True) + 1e-8
        seq[b, 0 : 2 * K : 2] = xs[:K]
        seq[b, 1 : 2 * K : 2] = ys[:K]
        seq[b, -1] = xs[K]
        gold[b] = ys[K]
    return seq, gold


def train_regime(model, x, pools, train_walks, maps, steps, seed, garg, bsz=64, lr=1e-3):
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, steps))
    rng = np.random.default_rng(seed)
    model.train()
    for _ in range(steps):
        seq, gold = sample_batch(x, pools, train_walks, maps, rng, bsz, x.shape[1], garg)
        pred = model(torch.tensor(seq))[:, -1]
        loss = (1 - (F.normalize(pred, dim=-1) * F.normalize(torch.tensor(gold), dim=-1)).sum(-1)).mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()


def run_seed(seed: int, steps: int) -> dict:
    tok, _ = build_open_english_tokenizer(
        WORDS, BF["n_vocab"], BF["n_cabinets"], BF["n_slots"], BF["d"], seed
    )
    maps = ortho_maps(BF["n_walks"], BF["d"], seed + 7)
    all_w = set(range(BF["n_walks"]))
    train_w = set(range(0, BF["n_walks"], 2))
    held_w = all_w - train_w
    x, y, wid, *_ = make_dataset(tok, maps, BF["n_train"] + BF["n_test"], seed + 2, walk_allow=all_w)
    rng = np.random.default_rng(seed + 3)
    perm = rng.permutation(len(x))
    tr = perm[: BF["n_train"]]
    tr_half = tr[np.isin(wid[tr], list(train_w))]
    sx, sy, qx, qy = build_episodes(x, y, wid, held_w, K, 64, np.random.default_rng(seed + 50))

    pools = {w: [int(i) for i in tr_half if int(wid[i]) == w] for w in train_w}
    train_walks = sorted(train_w)
    device = torch.device("cpu")
    out = {"seed": seed, "steps": steps}

    torch.manual_seed(seed + 21)
    tf_pub = ComposeTF(BF["d"], max_len=2 * K + 1)
    out["params"] = count_params(tf_pub)
    train_tf_supervised(tf_pub, x[tr_half], y[tr_half], max(5, BF["epochs"] // 2), seed, device)
    train_tf_icl(tf_pub, x[tr_half], y[tr_half], wid[tr_half], train_w, K, 8, 64, seed + 9, device)
    out["published_8_steps"] = score(tok, eval_tf_icl(tf_pub, sx, sy, qx, device), qy)

    for name, garg in (("fixed4_maps", False), ("garg_fresh_maps", True)):
        torch.manual_seed(seed + 21)
        m = ComposeTF(BF["d"], max_len=2 * K + 1)
        t0 = time.time()
        train_regime(m, x, pools, train_walks, maps, steps, seed + 9, garg)
        out[name] = score(tok, eval_tf_icl(m, sx, sy, qx, device), qy)
        out[name]["train_sec"] = time.time() - t0
        print(seed, name, out[name], flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--out", default=str(out_path("tf_icl_fair.json")))
    args = ap.parse_args()
    torch.set_num_threads(4)
    runs = [run_seed(s, args.steps) for s in args.seeds]
    mean = {
        k: {m: float(np.mean([r[k][m] for r in runs])) for m in ("acc_cos80", "addr_acc", "emb_cos")}
        for k in ("published_8_steps", "fixed4_maps", "garg_fresh_maps")
    }
    payload = {"steps": args.steps, "mean": mean, "runs": runs}
    Path(args.out).write_text(json.dumps(payload, indent=2))
    print(json.dumps(mean, indent=1))


if __name__ == "__main__":
    main()
