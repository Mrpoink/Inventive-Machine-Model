#!/usr/bin/env python3
"""
Loop 10 — Incomplete demos + inference-time adapt (no English).

Questions:
  Q1 Structure invent on context: teach f1 on half of contexts; does it transfer
     to held-out contexts? (linear W1 reuse — true structure, not walk memorization)
  Q2 Sparse demos: how few mode-1 pairs unlock held mode-1 if mixed into mode-0 train?
  Q3 Inference-time adapt: pretrain mode-0 only, then SGD on K support mode-1 pairs
     (pseudo-training at "inference") — does that unlock query mode-1?

Not tested here: English sentences → motion (no text channel in Middle).
See RESULTS note for why a sentence alone cannot write W1 without a compiler/LLM.

Adversarial: scramble-z, wrong-recompute on adapt path, shuffle support labels.
"""

from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from experiment_controlled_emb_loop5_twomode import (
    Middle,
    apply_f,
    cos_c,
    eval_pack,
    make_world,
    sample_states,
)
from experiment_controlled_emb_loop6_forced_flip import force_mode
from experiment_controlled_emb_loop8_moe_flip import ModeMoE, scramble_check


def context_split(x: np.ndarray, k: int, seed: int):
    """Split by first context coord sign — half-spaces of the sphere."""
    c0 = x[:, 0]
    rng = np.random.default_rng(seed)
    # jitter threshold so split isn't empty
    thr = float(np.median(c0))
    train_c = c0 <= thr
    held_c = ~train_c
    # ensure both nonempty
    if train_c.sum() < 100 or held_c.sum() < 100:
        perm = rng.permutation(len(x))
        mid = len(x) // 2
        train_c = np.zeros(len(x), dtype=bool)
        train_c[perm[:mid]] = True
        held_c = ~train_c
    return train_c, held_c


def train_pairs(middle, xa, ya, epochs, seed, device, is_moe, k):
    opt = torch.optim.AdamW(middle.parameters(), lr=2e-3)
    g = torch.Generator().manual_seed(seed + 3)
    middle.train()
    for _ in range(epochs):
        loader = DataLoader(
            TensorDataset(torch.tensor(xa), torch.tensor(ya)),
            batch_size=64,
            shuffle=True,
            generator=g,
        )
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            if is_moe:
                pred, gate = middle(xb)
                with torch.no_grad():
                    gm = (xb[:, -k:].mean(-1, keepdim=True) > 0).float()
                loss_gate = F.binary_cross_entropy(gate, gm)
            else:
                pred = middle(xb)
                loss_gate = 0.0
            pc = F.normalize(pred[:, :-k], dim=-1)
            gc = F.normalize(yb[:, :-k], dim=-1)
            loss = (1 - (pc * gc).sum(-1)).mean() + 0.2 * F.mse_loss(pred[:, -k:], yb[:, -k:])
            loss = loss + 0.5 * loss_gate
            opt.zero_grad()
            loss.backward()
            opt.step()


def adapt_sgd(middle, x_sup, y_sup, steps, lr, device, is_moe, k, shuffle_y=False, seed=0):
    """Few-shot inference-time adapt on support only."""
    mid = copy.deepcopy(middle)
    mid.train()
    opt = torch.optim.SGD(mid.parameters(), lr=lr)
    xa = x_sup.copy()
    ya = y_sup.copy()
    if shuffle_y:
        rng = np.random.default_rng(seed + 99)
        rng.shuffle(ya)
    xt = torch.tensor(xa, device=device)
    yt = torch.tensor(ya, device=device)
    for _ in range(steps):
        if is_moe:
            pred, gate = mid(xt)
            with torch.no_grad():
                gm = (xt[:, -k:].mean(-1, keepdim=True) > 0).float()
            loss_gate = F.binary_cross_entropy(gate, gm)
        else:
            pred = mid(xt)
            loss_gate = 0.0
        pc = F.normalize(pred[:, :-k], dim=-1)
        gc = F.normalize(yt[:, :-k], dim=-1)
        loss = (1 - (pc * gc).sum(-1)).mean() + 0.2 * F.mse_loss(pred[:, -k:], yt[:, -k:])
        loss = loss + 0.5 * loss_gate
        opt.zero_grad()
        loss.backward()
        opt.step()
    return mid


def eval_mid(middle, x_all, y_all, w0, w1, k, mask, device, is_moe):
    middle.eval()
    with torch.no_grad():
        t = torch.tensor(x_all, device=device)
        pred = (middle(t)[0] if is_moe else middle(t)).cpu().numpy()
    return eval_pack(pred, x_all, y_all, w0, w1, k, mask)["held"]


def main():
    ap = argparse.ArgumentParser()
    root = Path(__file__).resolve().parents[1]
    ap.add_argument("--n-seeds", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--n", type=int, default=16000)
    ap.add_argument("--d", type=int, default=32)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--adapt-steps", type=int, default=60)
    ap.add_argument("--adapt-lr", type=float, default=5e-2)
    ap.add_argument(
        "--out",
        default=str(root / "public" / "data" / "experiment_controlled_emb_loop10_incomplete_demos.json"),
    )
    args = ap.parse_args()
    device = torch.device("cpu")
    t0 = time.time()
    runs = []
    sparse_ks = [0, 8, 32, 128, 512]

    for seed in range(args.n_seeds):
        print(f"seed {seed}", flush=True)
        w0, w1 = make_world(args.d, args.k, seed)
        x_all = sample_states(args.n, args.d, args.k, seed + 2)
        y_all = apply_f(x_all, w0, w1, args.k)
        zmean = x_all[:, -args.k :].mean(-1)
        thr = 0.4
        mode0 = zmean < -thr
        mode1 = zmean > thr
        train_c, held_c = context_split(x_all, args.k, seed + 7)

        # mode1 ∩ train_c = demos for structure invent; mode1 ∩ held_c = invent eval
        m1_train_c = mode1 & train_c
        m1_held_c = mode1 & held_c
        m0 = mode0

        conditions = {
            "n_mode0": int(m0.sum()),
            "n_m1_train_c": int(m1_train_c.sum()),
            "n_m1_held_c": int(m1_held_c.sum()),
        }

        def make_moe():
            return ModeMoE(args.d, args.k)

        # --- Q1: context invent under taught mode-1 half ---
        torch.manual_seed(seed + 17)
        mid = make_moe().to(device)
        xa = np.concatenate([x_all[m0], x_all[m1_train_c]], axis=0)
        ya = apply_f(xa, w0, w1, args.k)
        train_pairs(mid, xa, ya, args.epochs, seed, device, True, args.k)
        conditions["struct_invent"] = {
            "m1_seen_c": eval_mid(mid, x_all, y_all, w0, w1, args.k, m1_train_c, device, True),
            "m1_held_c": eval_mid(mid, x_all, y_all, w0, w1, args.k, m1_held_c, device, True),
            "scramble": scramble_check(mid, x_all, y_all, mode1, args.k, w0, w1, device, True),
        }
        print(
            f"  struct: seen={conditions['struct_invent']['m1_seen_c']['cos_c']:.3f} "
            f"held={conditions['struct_invent']['m1_held_c']['cos_c']:.3f}",
            flush=True,
        )

        # --- Q2: sparse mode-1 demos mixed into mode-0 ---
        conditions["sparse"] = {}
        for K in sparse_ks:
            torch.manual_seed(seed + 17 + K)
            mid = make_moe().to(device)
            rng = np.random.default_rng(seed + 30 + K)
            idx = np.where(mode1)[0]
            if K == 0 or len(idx) == 0:
                pick = np.array([], dtype=int)
            else:
                pick = rng.choice(idx, size=min(K, len(idx)), replace=False)
            xa = x_all[m0]
            ya = apply_f(xa, w0, w1, args.k)
            if len(pick):
                xa = np.concatenate([xa, x_all[pick]], axis=0)
                ya = np.concatenate([ya, apply_f(x_all[pick], w0, w1, args.k)], axis=0)
            train_pairs(mid, xa, ya, args.epochs, seed, device, True, args.k)
            ev = eval_mid(mid, x_all, y_all, w0, w1, args.k, mode1, device, True)
            conditions["sparse"][f"K{K}"] = ev
            print(f"  sparse K={K}: m1={ev['cos_c']:.3f} mm={ev['mode_match']:.3f}", flush=True)

        # --- Q3: inference-time adapt after mode-0 pretrain ---
        torch.manual_seed(seed + 17)
        mid0 = make_moe().to(device)
        train_pairs(
            mid0, x_all[m0], apply_f(x_all[m0], w0, w1, args.k),
            args.epochs, seed, device, True, args.k,
        )
        plain = eval_mid(mid0, x_all, y_all, w0, w1, args.k, mode1, device, True)
        conditions["ttt"] = {"plain": plain}
        rng = np.random.default_rng(seed + 50)
        m1_idx = np.where(mode1)[0]
        for K in [8, 32, 128]:
            pick = rng.choice(m1_idx, size=min(K, len(m1_idx)), replace=False)
            # hold out support from query eval
            query = mode1.copy()
            query[pick] = False
            x_sup = x_all[pick]
            y_sup = apply_f(x_sup, w0, w1, args.k)
            mid_a = adapt_sgd(
                mid0, x_sup, y_sup, args.adapt_steps, args.adapt_lr, device, True, args.k,
            )
            mid_sh = adapt_sgd(
                mid0, x_sup, y_sup, args.adapt_steps, args.adapt_lr, device, True, args.k,
                shuffle_y=True, seed=seed,
            )
            # wrong recompute: z flipped to mode1 but y stays f0(original)
            x_wrong = force_mode(x_all[m0][:K].copy(), args.k, 1)
            y_wrong = apply_f(x_all[m0][:K], w0, w1, args.k)  # still f0 targets
            mid_w = adapt_sgd(
                mid0, x_wrong, y_wrong, args.adapt_steps, args.adapt_lr, device, True, args.k,
            )
            conditions["ttt"][f"K{K}"] = {
                "query": eval_mid(mid_a, x_all, y_all, w0, w1, args.k, query, device, True),
                "shuffle": eval_mid(mid_sh, x_all, y_all, w0, w1, args.k, query, device, True),
                "wrong_recompute": eval_mid(mid_w, x_all, y_all, w0, w1, args.k, mode1, device, True),
                "scramble": scramble_check(mid_a, x_all, y_all, mode1, args.k, w0, w1, device, True),
            }
            print(
                f"  ttt K={K}: q={conditions['ttt'][f'K{K}']['query']['cos_c']:.3f} "
                f"shuf={conditions['ttt'][f'K{K}']['shuffle']['cos_c']:.3f}",
                flush=True,
            )

        runs.append({"seed": seed, "conditions": conditions})

    def mean_path(getter):
        xs = []
        for r in runs:
            v = getter(r["conditions"])
            if isinstance(v, (int, float)) and v == v:
                xs.append(float(v))
        return float(np.mean(xs)) if xs else float("nan")

    struct_seen = mean_path(lambda c: c["struct_invent"]["m1_seen_c"]["cos_c"])
    struct_held = mean_path(lambda c: c["struct_invent"]["m1_held_c"]["cos_c"])
    struct_scr = mean_path(lambda c: c["struct_invent"]["scramble"]["vs_m1_gold"])
    struct_pass = struct_held >= 0.85 and struct_held >= struct_seen - 0.15 and struct_scr <= 0.3

    sparse_table = {
        f"K{K}": mean_path(lambda c, K=K: c["sparse"][f"K{K}"]["cos_c"]) for K in sparse_ks
    }
    # unlock = first K with cos >= 0.85
    unlock_k = None
    for K in sparse_ks:
        if sparse_table[f"K{K}"] >= 0.85:
            unlock_k = K
            break

    ttt_plain = mean_path(lambda c: c["ttt"]["plain"]["cos_c"])
    ttt_table = {}
    for K in [8, 32, 128]:
        q = mean_path(lambda c, K=K: c["ttt"][f"K{K}"]["query"]["cos_c"])
        sh = mean_path(lambda c, K=K: c["ttt"][f"K{K}"]["shuffle"]["cos_c"])
        wr = mean_path(lambda c, K=K: c["ttt"][f"K{K}"]["wrong_recompute"]["cos_c"])
        scr = mean_path(lambda c, K=K: c["ttt"][f"K{K}"]["scramble"]["vs_m1_gold"])
        ttt_table[f"K{K}"] = {
            "query": q,
            "shuffle": sh,
            "wrong": wr,
            "scr_m1": scr,
            "passes": q >= 0.85 and sh <= 0.2 and wr <= ttt_plain + 0.15 and scr <= q - 0.2,
        }
    ttt_any = any(v["passes"] for v in ttt_table.values())

    if struct_pass and unlock_k is not None and ttt_any:
        overall = "INCOMPLETE_DEMOS_PASS"
    elif struct_pass or unlock_k is not None or ttt_any:
        overall = "INCOMPLETE_DEMOS_PARTIAL"
    else:
        overall = "INCOMPLETE_DEMOS_FAIL"

    verd = {
        "loop": 10,
        "overall": overall,
        "Q1_structure_invent": {
            "seen_c_cos": struct_seen,
            "held_c_cos": struct_held,
            "scramble_vs_gold": struct_scr,
            "passes": struct_pass,
            "reading": (
                "PASS means W1 transfers across unseen contexts (linear structure), "
                "not only memorized demo walks."
            ),
        },
        "Q2_sparse_demos": {
            "table": sparse_table,
            "unlock_K": unlock_k,
        },
        "Q3_inference_adapt": {
            "plain": ttt_plain,
            "table": ttt_table,
            "any_pass": ttt_any,
            "reading": (
                "SGD on K support (x,y) pairs after duck-only pretrain. "
                "English sentence alone is NOT a channel here."
            ),
        },
        "english_sentence": {
            "tested": False,
            "verdict": "NOT_APPLICABLE_NO_TEXT_CHANNEL",
            "note": (
                "A sentence cannot write W1 into Middle without (a) demos→adapt, "
                "(b) in-context demo pairs, or (c) a language→map compiler / LLM prior."
            ),
        },
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(
            {
                "title": "Loop10 incomplete demos + inference adapt",
                "verdict": verd,
                "runs": runs,
                "config": vars(args),
                "elapsed": time.time() - t0,
            },
            indent=2,
            default=str,
        )
    )
    print("\n=== LOOP10 ===")
    print(json.dumps(verd, indent=2))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
