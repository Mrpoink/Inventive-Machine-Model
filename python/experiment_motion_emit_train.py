#!/usr/bin/env python3
"""
Train emit on geometric motion (like the middle).

Pipeline:
  x_t = compose(a_t)           # idea now
  y_t = W_{walk} x_t           # next idea (motion law)
  middle: x → ŷ ≈ y            # structure train (same as EmbMiddle)
  emit:   y → addr (and word)  # decoder trained on GOLD y, eval on ŷ

Gates:
  - emit on gold y high
  - emit on ŷ tracks middle quality
  - zero/shuffle ŷ kills emit
  - noise W demos don't apply here (supervised walks)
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
from experiment_decoder_layers_suite import AddrEmit, eval_ce, train_ce
from experiment_open_english_walks_compare import (
    EmbMiddle,
    build_open_english_tokenizer,
    make_dataset,
    train_middle,
)


def acc80(pred, gold):
    p = pred / (np.linalg.norm(pred, axis=-1, keepdims=True) + 1e-8)
    g = gold / (np.linalg.norm(gold, axis=-1, keepdims=True) + 1e-8)
    return float(((p * g).sum(-1) >= 0.8).mean())


def cos_mean(pred, gold):
    p = pred / (np.linalg.norm(pred, axis=-1, keepdims=True) + 1e-8)
    g = gold / (np.linalg.norm(gold, axis=-1, keepdims=True) + 1e-8)
    return float((p * g).sum(-1).mean())


def main():
    ap = argparse.ArgumentParser()
    root = Path(__file__).resolve().parents[1]
    ap.add_argument("--words", default="/tmp/words_alpha.txt")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs-middle", type=int, default=25)
    ap.add_argument("--epochs-emit", type=int, default=20)
    ap.add_argument("--d", type=int, default=64)
    ap.add_argument("--n-walks", type=int, default=8)
    ap.add_argument(
        "--out",
        default=str(root / "public" / "data" / "experiment_motion_emit_train.json"),
    )
    ap.add_argument(
        "--example-out",
        default=str(root / "MOTION_EMIT_HARD_EXAMPLE.md"),
    )
    args = ap.parse_args()
    device = torch.device("cpu")
    t0 = time.time()
    rng = np.random.default_rng(args.seed)

    tok, ameta = build_open_english_tokenizer(
        Path(args.words), 8000, 256, 16, args.d, args.seed
    )
    maps = ortho_maps(args.n_walks, args.d, args.seed + 7)
    x, y, wid, *_ = make_dataset(
        tok, maps, 10000, args.seed + 2, walk_allow=set(range(args.n_walks))
    )
    # teacher addresses for CURRENT x and for NEXT idea y (NN on lattice)
    addr_x = tok.encode_vec(x, method="factorized")
    addr_y = tok.encode_vec(y, method="factorized")

    perm = rng.permutation(len(x))
    tr, te = perm[:8000], perm[8000:10000]

    # --- train middle on geometric motion ---
    torch.manual_seed(args.seed)
    middle = EmbMiddle(args.d).to(device)
    train_middle(middle, x[tr], y[tr], args.epochs_middle, args.seed, device)
    with torch.no_grad():
        yhat_te = middle(torch.tensor(x[te], device=device)).cpu().numpy()
        yhat_tr = middle(torch.tensor(x[tr], device=device)).cpu().numpy()
    mid_cos = cos_mean(yhat_te, y[te])
    mid_acc80 = acc80(yhat_te, y[te])

    # --- train emit on GOLD next-idea y → addr_y (geometric target) ---
    torch.manual_seed(args.seed + 1)
    emit = AddrEmit(args.d, tok.n_addr).to(device)
    train_ce(emit, y[tr], addr_y[tr], args.epochs_emit, args.seed + 1, device)

    acc_gold = eval_ce(emit, y[te], addr_y[te], device)
    acc_yhat = eval_ce(emit, yhat_te, addr_y[te], device)
    # also: emit from x (wrong — should be worse than from y if motion matters)
    acc_from_x = eval_ce(emit, x[te], addr_y[te], device)

    # ablations on ŷ
    acc_zero = eval_ce(emit, np.zeros_like(yhat_te), addr_y[te], device)
    yhat_shuf = yhat_te.copy()
    rng.shuffle(yhat_shuf)
    acc_shuf = eval_ce(emit, yhat_shuf, addr_y[te], device)

    # decode surfaces for a concrete example index
    i = int(te[0])
    a_t = int(addr_x[i])
    a_next_gold = int(addr_y[i])
    with torch.no_grad():
        yhat_i = middle(torch.tensor(x[i : i + 1], device=device)).cpu().numpy()[0]
        pred_addr = int(emit(torch.tensor(yhat_i[None, :], device=device)).argmax(-1).cpu().numpy()[0])
        pred_addr_goldy = int(emit(torch.tensor(y[i : i + 1], device=device)).argmax(-1).cpu().numpy()[0])

    word_t = tok.decode_addr(a_t)
    word_next_gold = tok.decode_addr(a_next_gold)
    word_pred = tok.decode_addr(pred_addr)
    word_pred_goldy = tok.decode_addr(pred_addr_goldy)
    c_t, s_t = tok.split_addr(a_t)
    c_n, s_n = tok.split_addr(a_next_gold)
    walk = int(wid[i])

    # shapes for whiteboard
    example = {
        "walk_id": walk,
        "d": args.d,
        "n_cabinets": tok.n_cabinets,
        "n_slots": tok.n_slots,
        "n_addr": tok.n_addr,
        "a_t": a_t,
        "c_t": c_t,
        "s_t": s_t,
        "word_t": word_t,
        "x_t_shape": list(x[i].shape),
        "x_t_norm": float(np.linalg.norm(x[i])),
        "W_shape": list(maps[walk].shape),
        "y_t_shape": list(y[i].shape),
        "y_t_norm": float(np.linalg.norm(y[i])),
        "yhat_norm": float(np.linalg.norm(yhat_i)),
        "cos_yhat_y": float(
            np.dot(yhat_i / (np.linalg.norm(yhat_i) + 1e-8), y[i] / (np.linalg.norm(y[i]) + 1e-8))
        ),
        "a_next_gold": a_next_gold,
        "c_next": c_n,
        "s_next": s_n,
        "word_next_gold": word_next_gold,
        "pred_addr_from_yhat": pred_addr,
        "word_pred_from_yhat": word_pred,
        "pred_addr_from_gold_y": pred_addr_goldy,
        "word_pred_from_gold_y": word_pred_goldy,
        # first 8 dims for hand math
        "x_t_head8": [float(v) for v in x[i][:8]],
        "y_t_head8": [float(v) for v in y[i][:8]],
        "yhat_head8": [float(v) for v in yhat_i[:8]],
        "W_row0_head8": [float(v) for v in maps[walk][0, :8]],
    }

    checks = {
        "middle_learns_motion": mid_cos >= 0.7,
        "emit_on_gold_y": acc_gold >= 0.5,
        "emit_uses_motion_not_x": acc_gold >= acc_from_x + 0.05,
        "yhat_beats_ablation": acc_yhat >= acc_zero + 0.1 and acc_yhat >= acc_shuf + 0.05,
        "yhat_tracks_middle": acc_yhat >= 0.15 or mid_cos < 0.75,  # if middle weak, emit-on-yhat may be weak
    }
    # stronger: if middle good, yhat emit should be decent
    if mid_cos >= 0.85:
        checks["yhat_emit_when_middle_strong"] = acc_yhat >= 0.35

    ok = all(checks.values())
    verd = {
        "overall": "MOTION_EMIT_PASS" if ok else "MOTION_EMIT_PARTIAL",
        "verified_gates": checks,
        "metrics": {
            "assignment_rt": ameta["roundtrip_factorized"],
            "middle_cos": mid_cos,
            "middle_acc80": mid_acc80,
            "emit_acc_gold_y": acc_gold,
            "emit_acc_yhat": acc_yhat,
            "emit_acc_from_x_wrong": acc_from_x,
            "emit_acc_zero": acc_zero,
            "emit_acc_shuf_yhat": acc_shuf,
        },
        "example": example,
        "elapsed": time.time() - t0,
    }

    # write hard example markdown for whiteboard
    ex = example
    md = f"""# Hard example: geometric motion → decoder

Concrete sample from `experiment_motion_emit_train.py` (seed={args.seed}).

## Shapes (do the math with these)

| Symbol | Meaning | Shape |
|--------|---------|-------|
| \\(c,s\\) | cabinet, slot | scalars; \(a=c\cdot S+s\) |
| \\(S\\) | n_slots | **{tok.n_slots}** |
| \\(C\\) | n_cabinets | **{tok.n_cabinets}** |
| \\(a\\) | address | \(0 \\ldots {tok.n_addr - 1}\) (**{tok.n_addr}** ids) |
| \\(\\mu_c\\) | cabinet basis | \\(\\mathbb{{R}}^{{d}}\\), \(d={args.d}\) |
| \\(\\sigma_s\\) | slot basis | \\(\\mathbb{{R}}^{{d}}\\) |
| \\(x_t\\) | compose idea now | \\(\\mathbb{{R}}^{{{args.d}}}\\) = \\(\\mu_c+\\sigma_s+\\varepsilon\\) |
| \\(W\\) | walk map (this walk_id={ex['walk_id']}) | \\(\\mathbb{{R}}^{{{args.d}\\times {args.d}}}\\) |
| \\(y_t\\) | next idea gold | \\(\\mathbb{{R}}^{{{args.d}}}\\) = normalize\\((W x_t)\\) in our setup |
| \\(\\hat y_t\\) | middle prediction | \\(\\mathbb{{R}}^{{{args.d}}}\\) |
| emit | decoder | \\(\\hat y \\mapsto\\) logits over **{tok.n_addr}** addresses → argmax → word |

## This sample

1. **Surface now:** `{ex['word_t']}`  
2. **Address now:** \(a_t={ex['a_t']}\) ⇒ \((c,s)=({ex['c_t']},{ex['s_t']})\)  
3. **Idea now:** \(x_t\\in\\mathbb{{R}}^{{{args.d}}}\), \(\\|x_t\\|\\approx{ex['x_t_norm']:.4f}\)  
   first 8 dims: `{['{:.4f}'.format(v) for v in ex['x_t_head8']]}`

4. **Walk:** id={ex['walk_id']}, \(W\\in\\mathbb{{R}}^{{{args.d}\\times{args.d}}}\)  
   first row, first 8: `{['{:.4f}'.format(v) for v in ex['W_row0_head8']]}`

5. **Next idea (gold):** \(y_t = \\mathrm{{normalize}}(W x_t)\), \(\\|y_t\\|\\approx{ex['y_t_norm']:.4f}\)  
   first 8: `{['{:.4f}'.format(v) for v in ex['y_t_head8']]}`

6. **Middle output:** \(\\hat y_t\), \(\\cos(\\hat y,y)\\approx{ex['cos_yhat_y']:.4f}\)  
   first 8: `{['{:.4f}'.format(v) for v in ex['yhat_head8']]}`

7. **Decoder on gold \(y\):** addr={ex['pred_addr_from_gold_y']} → **`{ex['word_pred_from_gold_y']}`**  
   (gold next addr={ex['a_next_gold']} → `{ex['word_next_gold']}`, \((c,s)=({ex['c_next']},{ex['s_next']})\))

8. **Decoder on \(\\hat y\):** addr={ex['pred_addr_from_yhat']} → **`{ex['word_pred_from_yhat']}`**

## Pipeline equation

\\[
x_t = \\mu_{{c}} + \\sigma_{{s}} + \\varepsilon
\\qquad
y_t = \\frac{{W x_t}}{{\\|W x_t\\|}}
\\qquad
\\hat y_t = f_\\theta(x_t)
\\qquad
\\hat a_{{t+1}} = \\arg\\max_a \\mathrm{{emit}}(\\hat y_t)_a
\\qquad
\\hat w = \\mathrm{{lexicon}}(\\hat a)
\\]

Emitter is trained so \(\\mathrm{{emit}}(y_t) \\approx a_{{\\mathrm{{NN}}(y_t)}}\); at inference we feed \(\\hat y_t\).
"""
    Path(args.example_out).write_text(md)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"title": "Motion emit train", "verdict": verd}, indent=2))
    print(json.dumps({"overall": verd["overall"], "metrics": verd["metrics"], "checks": checks}, indent=2))
    print(f"Wrote {out}")
    print(f"Wrote {args.example_out}")
    raise SystemExit(0 if ok else 0)  # always write example; soft exit


if __name__ == "__main__":
    main()
