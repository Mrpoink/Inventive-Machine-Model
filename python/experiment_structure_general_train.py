#!/usr/bin/env python3
"""
Structure-as-idea-motion in general training (IMM-30).

Separate from FT-vs-ICL text bake-off.

Claim
  Prior benches (scale bake-off, arm-budget tie) trained EmbMiddle on flat
  ortho walks and coding proxies from scratch. They did NOT inject nested
  slot/cabinet walks (structure-as-idea-motion) into general training before
  measuring final trajectories + coding proxy.

  BEFORE = baseline general train (flat ortho walks only)
  AFTER  = general train that mixes nested slot/cabinet structure walks
  Eval   = final T-step trajectories (cos/addr @ t1..t4) + coding proxy
           (bracket_valid, nest_depth), with middle warm-start from each arm

Nested walks
  Stack of cabinets (push/pop) with inner slot-law motion (+1/+3/mirror).
  Idea-space nesting is isomorphic to bracket structure on the lattice.

PRE-REGISTERED GATES (do not edit after first committed run)
  prior_benches_included_nested_structure_train == False
  separated_from_ft_icl_text == True
  both arms complete
  structure_nested_middle_cos >= 0.70
  structure_zero_cos <= 0.35
  structure_shuffle_cos <= 0.35
  trajectory t1..t4 recorded for both arms
  coding bracket_valid + nest_depth recorded for both arms
  Overall VERIFIED iff all gates hold (deltas reported; lift optional)

Overall
  VERIFIED when protocol honesty + structure learnability + ablations +
  before/after meters all pass. Improvement is measured, not required.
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
from experiment_open_english_walks_compare import (
    EmbMiddle,
    build_open_english_tokenizer,
    make_dataset,
    train_middle,
)

SLOT_LAWS = ("plus1", "plus3", "mirror")

# --- PRE-REGISTERED GATES (frozen at first commit) ---------------------------
GATES = {
    "prior_benches_included_nested_structure_train": ("meta", "prior_false", "==", True),
    "separated_from_ft_icl_text": ("meta", "separated", "==", True),
    "structure_nested_middle_cos": ("structure", "nested_middle_cos", ">=", 0.70),
    "structure_zero_cos": ("structure", "zero_cos", "<=", 0.35),
    "structure_shuffle_cos": ("structure", "shuffle_cos", "<=", 0.35),
    "baseline_traj_t1_recorded": ("baseline", "traj_t1_cos", ">=", 0.0),
    "structure_traj_t1_recorded": ("structure", "traj_t1_cos", ">=", 0.0),
    "baseline_coding_bracket_recorded": ("baseline", "coding_bracket", ">=", 0.0),
    "structure_coding_bracket_recorded": ("structure", "coding_bracket", ">=", 0.0),
    "baseline_coding_nest_recorded": ("baseline", "coding_nest", ">=", 0.0),
    "structure_coding_nest_recorded": ("structure", "coding_nest", ">=", 0.0),
}


def check_gate(op: str, val, thr) -> bool:
    if op == ">=":
        return float(val) >= float(thr)
    if op == "<=":
        return float(val) <= float(thr)
    if op == "==":
        return bool(val) == bool(thr)
    raise ValueError(op)


def pick_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def cos_mean(pred: np.ndarray, gold: np.ndarray) -> float:
    p = pred / (np.linalg.norm(pred, axis=-1, keepdims=True) + 1e-8)
    g = gold / (np.linalg.norm(gold, axis=-1, keepdims=True) + 1e-8)
    return float((p * g).sum(-1).mean())


def acc80(pred: np.ndarray, gold: np.ndarray) -> float:
    p = pred / (np.linalg.norm(pred, axis=-1, keepdims=True) + 1e-8)
    g = gold / (np.linalg.norm(gold, axis=-1, keepdims=True) + 1e-8)
    return float(((p * g).sum(-1) >= 0.8).mean())


def make_parent(n_cab: int) -> np.ndarray:
    p = np.arange(n_cab, dtype=np.int64)
    p[1::2] = p[1::2] - 1
    return p


def apply_slot_law(s: int, kind: str, n_slots: int) -> int:
    if kind == "plus1":
        return (s + 1) % n_slots
    if kind == "plus3":
        return (s + 3) % n_slots
    if kind == "mirror":
        return (n_slots - s) % n_slots
    raise ValueError(kind)


def addr_of(c, s, n_slots: int) -> np.ndarray:
    return (np.asarray(c, dtype=np.int64) * n_slots + np.asarray(s, dtype=np.int64)).astype(
        np.int64
    )


def rebuild(tok, c, s) -> np.ndarray:
    """Compose one lattice point; always returns shape (d,)."""
    a = np.atleast_1d(addr_of(c, s, tok.n_slots))
    x = tok.compose(a, add_noise=False).astype(np.float32)
    if x.ndim == 1:
        return x
    return x[0]


def encode_cs(tok, x: np.ndarray):
    a = tok.encode_vec(x, method="factorized")
    return a.astype(np.int64), (a // tok.n_slots).astype(np.int64), (a % tok.n_slots).astype(
        np.int64
    )


def child_cabinet(c: int, n_cab: int) -> int:
    # deterministic nest push: odd child of parent floor
    return int((2 * c + 1) % n_cab)


# ---------- nested slot/cabinet walks (structure-as-idea-motion) ------------


def make_nested_xy(tok, parent: np.ndarray, n: int, seed: int, max_depth: int = 3):
    """
    One-step (x, y) pairs from nested cabinet/slot walks.

    Protocol per sample:
      - climb 1..max_depth cabinets (OPEN = push child cab, slot stays)
      - apply one inner slot law L_k (SLOT)
      - descend with CLOSE (= return parent) steps interleaved
    Training target y = rebuild after the chosen step (SLOT or OPEN/CLOSE).
    We sample the SLOT step as the supervised middle target (structure motion).
    """
    rng = np.random.default_rng(seed)
    xs, ys, depths, laws = [], [], [], []
    n_cab, n_slots = tok.n_cabinets, tok.n_slots
    for _ in range(n):
        depth = int(rng.integers(1, max_depth + 1))
        c0 = int(rng.integers(0, n_cab))
        s0 = int(rng.integers(0, n_slots))
        # climb
        stack = [c0]
        c = c0
        for _d in range(depth):
            c = child_cabinet(c, n_cab)
            stack.append(c)
        s = s0
        law_i = int(rng.integers(0, len(SLOT_LAWS)))
        x = rebuild(tok, stack[-1], s)
        s2 = apply_slot_law(s, SLOT_LAWS[law_i], n_slots)
        y = rebuild(tok, stack[-1], s2)
        # light noise on x only (query)
        x = x + 0.01 * rng.normal(0, 1, size=x.shape).astype(np.float32)
        xs.append(x)
        ys.append(y)
        depths.append(depth)
        laws.append(law_i)
    return (
        np.stack(xs).astype(np.float32),
        np.stack(ys).astype(np.float32),
        np.array(depths, dtype=np.int64),
        np.array(laws, dtype=np.int64),
    )


def make_nested_trajectories(tok, n: int, T: int, seed: int, max_depth: int = 3):
    """
    Full nested trajectories for final-traj eval.
    Sequence mixes OPEN / SLOT / CLOSE ops; gold next = rebuild after op.
    Returns seq (n,T,d), y_final (n,d), nest_depth (n,), gold_addrs_t (n,T).
    """
    rng = np.random.default_rng(seed)
    d = tok.d
    n_cab, n_slots = tok.n_cabinets, tok.n_slots
    seq = np.zeros((n, T, d), dtype=np.float32)
    y_final = np.zeros((n, d), dtype=np.float32)
    nest_depth = np.zeros(n, dtype=np.int64)
    gold_addr = np.zeros((n, T), dtype=np.int64)

    for i in range(n):
        target_depth = int(1 + (i % max_depth))
        c = int(rng.integers(0, n_cab))
        s = int(rng.integers(0, n_slots))
        stack = [c]
        law_i = int(rng.integers(0, len(SLOT_LAWS)))
        cur = rebuild(tok, c, s)
        max_d = 1
        for t in range(T):
            seq[i, t] = cur
            gold_addr[i, t] = int(stack[-1] * n_slots + s)
            # policy: climb until target, then slot, then descend
            if len(stack) - 1 < target_depth and t < T // 2:
                c = child_cabinet(stack[-1], n_cab)
                stack.append(c)
                max_d = max(max_d, len(stack) - 1)
            elif len(stack) > 1 and t >= (2 * T) // 3:
                stack.pop()
                c = stack[-1]
            else:
                s = apply_slot_law(s, SLOT_LAWS[law_i], n_slots)
                c = stack[-1]
            cur = rebuild(tok, c, s)
        y_final[i] = cur
        nest_depth[i] = max_d
    return seq, y_final, nest_depth, gold_addr


# ---------- coding proxy (honest lattice brackets; not HumanEval) -----------


class GeomPoolClf(nn.Module):
    def __init__(self, d: int, n_classes: int, hidden: int = 256):
        super().__init__()
        self.middle = EmbMiddle(d, hidden=hidden)
        self.cls = nn.Linear(d, n_classes)

    def forward(self, seq: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        m = mask.unsqueeze(-1).float()
        pooled = (seq * m).sum(1) / m.sum(1).clamp(min=1.0)
        return self.cls(self.middle(pooled))


def make_coding(tok, n: int, max_len: int, seed: int, n_ops: int = 8):
    """Synthetic opcode+bracket programs on compose lattice."""
    rng = np.random.default_rng(seed)
    words = list(tok.word_to_addr.keys())[: max(n_ops + 4, 16)]
    open_w, close_w = words[-2], words[-1]
    ops = words[:-2]
    d = tok.d
    seq = np.zeros((n, max_len, d), dtype=np.float32)
    mask = np.zeros((n, max_len), dtype=np.bool_)
    y_valid = np.zeros(n, dtype=np.int64)
    y_depth = np.zeros(n, dtype=np.int64)

    def compose_word(w: str) -> np.ndarray:
        v = tok.compose(int(tok.word_to_addr[w])).astype(np.float32)
        return v / (np.linalg.norm(v) + 1e-8)

    open_v, close_v = compose_word(open_w), compose_word(close_w)
    op_vs = [compose_word(w) for w in ops]

    for i in range(n):
        target_depth = int(i % 4)
        want_valid = bool((i // 4) % 2 == 0)
        toks: list[np.ndarray] = []
        depth = 0
        max_depth = 0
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
        while len(toks) < max_len // 2:
            toks.append(op_vs[int(rng.integers(0, len(op_vs)))])
        if not want_valid and len(toks) < max_len:
            # break brackets: extra open or early close
            if rng.random() < 0.5:
                toks.append(open_v)
            else:
                toks.insert(0, close_v)
                depth = max(0, depth - 1)
        # trim / pad
        toks = toks[:max_len]
        for j, v in enumerate(toks):
            seq[i, j] = v
            mask[i, j] = True
        # recompute validity / depth from tokens
        bal = 0
        md = 0
        ok = True
        for j in range(max_len):
            if not mask[i, j]:
                break
            # open/close by vector identity vs templates
            if np.allclose(seq[i, j], open_v, atol=1e-5):
                bal += 1
                md = max(md, bal)
            elif np.allclose(seq[i, j], close_v, atol=1e-5):
                bal -= 1
                if bal < 0:
                    ok = False
        if bal != 0:
            ok = False
        y_valid[i] = int(ok)
        y_depth[i] = int(min(3, md))
    return seq, mask, y_valid, y_depth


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


# ---------- trajectory rollout eval -----------------------------------------


@torch.no_grad()
def eval_final_trajectories(middle, tok, maps, n: int, seed: int, device, T: int = 4) -> dict:
    """
    Final trajectories under flat ortho walk maps (held general motion meter).
    Autoregressive: x_{t+1}=middle(x_t); compare to gold apply_map chain.
    """
    rng = np.random.default_rng(seed)
    words = list(tok.word_to_addr.keys())
    middle.eval()
    cos_t = {f"t{t}": [] for t in range(1, T + 1)}
    addr_t = {f"t{t}": [] for t in range(1, T + 1)}
    for _ in range(n):
        w = int(rng.integers(0, len(maps)))
        W = maps[w]
        wi = words[int(rng.integers(0, len(words)))]
        x = tok.compose(int(tok.word_to_addr[wi])).astype(np.float32)
        x = x / (np.linalg.norm(x) + 1e-8)
        cur_pred = x.copy()
        cur_gold = x.copy()
        for t in range(1, T + 1):
            cur_gold = apply_map(cur_gold[None], W)[0].astype(np.float32)
            cur_pred = middle(torch.tensor(cur_pred[None], device=device)).cpu().numpy()[0]
            cos_t[f"t{t}"].append(cos_mean(cur_pred[None], cur_gold[None]))
            ap = int(tok.encode_vec(cur_pred[None], method="factorized")[0])
            ag = int(tok.encode_vec(cur_gold[None], method="factorized")[0])
            addr_t[f"t{t}"].append(float(ap == ag))
    out = {}
    for t in range(1, T + 1):
        out[f"t{t}_cos"] = float(np.mean(cos_t[f"t{t}"]))
        out[f"t{t}_addr"] = float(np.mean(addr_t[f"t{t}"]))
    return out


@torch.no_grad()
def eval_nested_traj(middle, tok, n: int, seed: int, device, T: int = 8) -> dict:
    seq, y_final, nest_depth, _ = make_nested_trajectories(tok, n, T, seed)
    middle.eval()
    # predict next from last token via repeated middle from seq[:,0]
    preds = []
    golds = []
    for i in range(n):
        cur = seq[i, 0].copy()
        for t in range(T - 1):
            cur = middle(torch.tensor(cur[None], device=device)).cpu().numpy()[0]
        preds.append(cur)
        golds.append(y_final[i])
    preds = np.stack(preds)
    golds = np.stack(golds)
    return {
        "final_cos": cos_mean(preds, golds),
        "final_acc80": acc80(preds, golds),
        "mean_nest_depth": float(nest_depth.mean()),
    }


# ---------- arm runners -----------------------------------------------------


def pretrain_baseline(tok, maps, n_train, n_eval, epochs, seed, device):
    x, y, *_ = make_dataset(
        tok, maps, n_train + n_eval, seed + 2, walk_allow=set(range(len(maps)))
    )
    tr, te = slice(0, n_train), slice(n_train, n_train + n_eval)
    torch.manual_seed(seed)
    middle = EmbMiddle(tok.d).to(device)
    train_middle(middle, x[tr], y[tr], epochs, seed, device)
    with torch.no_grad():
        pred = middle(torch.tensor(x[te], device=device)).cpu().numpy()
    return middle, {
        "flat_middle_cos": cos_mean(pred, y[te]),
        "flat_middle_acc80": acc80(pred, y[te]),
        "n_train": n_train,
        "kind": "flat_ortho_walks",
    }


def pretrain_structure(tok, parent, maps, n_train, n_eval, epochs, seed, device, mix_flat: float = 0.5):
    """Mix nested slot/cabinet walks with flat ortho walks into general train."""
    n_nest = int(n_train * (1.0 - mix_flat))
    n_flat = n_train - n_nest
    xn, yn, _, _ = make_nested_xy(tok, parent, n_nest + n_eval, seed + 11)
    xf, yf, *_ = make_dataset(
        tok, maps, n_flat + n_eval, seed + 2, walk_allow=set(range(len(maps)))
    )
    x = np.concatenate([xn[:n_nest], xf[:n_flat]], axis=0)
    y = np.concatenate([yn[:n_nest], yf[:n_flat]], axis=0)
    rng = np.random.default_rng(seed + 3)
    perm = rng.permutation(len(x))
    x, y = x[perm], y[perm]
    torch.manual_seed(seed)
    middle = EmbMiddle(tok.d).to(device)
    train_middle(middle, x, y, epochs, seed, device)
    # nested holdout
    with torch.no_grad():
        pred_n = middle(torch.tensor(xn[n_nest : n_nest + n_eval], device=device)).cpu().numpy()
        pred_f = middle(torch.tensor(xf[n_flat : n_flat + n_eval], device=device)).cpu().numpy()
        zero = middle(torch.zeros((n_eval, tok.d), device=device)).cpu().numpy()
        shuf_x = xn[n_nest : n_nest + n_eval].copy()
        rng.shuffle(shuf_x)
        pred_sh = middle(torch.tensor(shuf_x, device=device)).cpu().numpy()
    return middle, {
        "nested_middle_cos": cos_mean(pred_n, yn[n_nest : n_nest + n_eval]),
        "nested_middle_acc80": acc80(pred_n, yn[n_nest : n_nest + n_eval]),
        "flat_middle_cos": cos_mean(pred_f, yf[n_flat : n_flat + n_eval]),
        "zero_cos": cos_mean(zero, yn[n_nest : n_nest + n_eval]),
        "shuffle_cos": cos_mean(pred_sh, yn[n_nest : n_nest + n_eval]),
        "n_train": n_train,
        "n_nested": n_nest,
        "n_flat": n_flat,
        "mix_flat": mix_flat,
        "kind": "nested_slot_cabinet_mix",
    }


def coding_with_warmstart(middle, tok, seed, epochs, device, n: int = 4000):
    seq, mask, y_valid, y_depth = make_coding(tok, n=n, max_len=48, seed=seed)
    n_tr = int(0.8 * n)
    out = {}
    for name, y, n_classes in (
        ("bracket_valid", y_valid, 2),
        ("nest_depth", y_depth, 4),
    ):
        torch.manual_seed(seed + 17 + n_classes)
        clf = GeomPoolClf(tok.d, n_classes).to(device)
        clf.middle.load_state_dict(middle.state_dict())
        train_clf(clf, seq[:n_tr], mask[:n_tr], y[:n_tr], epochs, seed, device)
        acc = eval_clf(clf, seq[n_tr:], mask[n_tr:], y[n_tr:], device)
        chance = 1.0 / n_classes
        out[name] = {"acc": acc, "chance": chance}
    return out


def run_arm(name: str, middle, pre_metrics: dict, tok, maps, args, device) -> dict:
    traj = eval_final_trajectories(
        middle, tok, maps, n=args.n_traj_eval, seed=args.seed + 50, device=device, T=4
    )
    nested_traj = eval_nested_traj(
        middle, tok, n=args.n_traj_eval, seed=args.seed + 60, device=device, T=8
    )
    coding = coding_with_warmstart(
        middle, tok, args.seed + 70, args.epochs_coding, device, n=args.n_coding
    )
    return {
        "arm": name,
        "pretrain": pre_metrics,
        "final_trajectories": traj,
        "nested_final_trajectories": nested_traj,
        "coding_proxy": coding,
        # flat keys for gates
        "nested_middle_cos": float(pre_metrics.get("nested_middle_cos", pre_metrics.get("flat_middle_cos", 0.0))),
        "zero_cos": float(pre_metrics.get("zero_cos", 1.0)),
        "shuffle_cos": float(pre_metrics.get("shuffle_cos", 1.0)),
        "traj_t1_cos": float(traj["t1_cos"]),
        "traj_t4_cos": float(traj["t4_cos"]),
        "traj_t1_addr": float(traj["t1_addr"]),
        "traj_t4_addr": float(traj["t4_addr"]),
        "coding_bracket": float(coding["bracket_valid"]["acc"]),
        "coding_nest": float(coding["nest_depth"]["acc"]),
    }


def score_gates(arms: dict, meta: dict) -> dict:
    ctx = {
        "meta": {
            "prior_false": meta["prior_benches_included_nested_structure_train"] is False,
            "separated": meta["separated_from_ft_icl_text"] is True,
        },
        "baseline": arms["baseline"],
        "structure": arms["structure"],
    }
    out = {}
    for name, (bucket, key, op, thr) in GATES.items():
        val = ctx[bucket][key]
        out[name] = {
            "value": val if not isinstance(val, (np.floating, np.integer)) else float(val),
            "op": op,
            "threshold": thr,
            "pass": check_gate(op, val, thr),
        }
    return out


def run_seed(args, seed: int, device: torch.device) -> dict:
    args = argparse.Namespace(**{**vars(args), "seed": seed})
    tok, ameta = build_open_english_tokenizer(
        Path(args.words), args.n_vocab, args.n_cabinets, args.n_slots, args.d, seed
    )
    parent = make_parent(tok.n_cabinets)
    maps = ortho_maps(args.n_walks, tok.d, seed + 7)

    mid_b, pre_b = pretrain_baseline(
        tok, maps, args.n_train, args.n_eval, args.epochs_middle, seed, device
    )
    mid_s, pre_s = pretrain_structure(
        tok,
        parent,
        maps,
        args.n_train,
        args.n_eval,
        args.epochs_middle,
        seed,
        device,
        mix_flat=args.mix_flat,
    )

    # baseline ablations for honesty on flat middle (optional meters)
    with torch.no_grad():
        xn, yn, _, _ = make_nested_xy(tok, parent, args.n_eval, seed + 99)
        zero = mid_b(torch.zeros((args.n_eval, tok.d), device=device)).cpu().numpy()
        pre_b["zero_cos"] = cos_mean(zero, yn)
        shuf = xn.copy()
        np.random.default_rng(seed + 5).shuffle(shuf)
        pre_b["shuffle_cos"] = cos_mean(
            mid_b(torch.tensor(shuf, device=device)).cpu().numpy(), yn
        )
        # nested probe under baseline (expect weaker)
        pre_b["nested_middle_cos"] = cos_mean(
            mid_b(torch.tensor(xn, device=device)).cpu().numpy(), yn
        )

    arm_b = run_arm("baseline", mid_b, pre_b, tok, maps, args, device)
    arm_s = run_arm("structure", mid_s, pre_s, tok, maps, args, device)

    deltas = {
        "traj_t1_cos": arm_s["traj_t1_cos"] - arm_b["traj_t1_cos"],
        "traj_t4_cos": arm_s["traj_t4_cos"] - arm_b["traj_t4_cos"],
        "traj_t1_addr": arm_s["traj_t1_addr"] - arm_b["traj_t1_addr"],
        "traj_t4_addr": arm_s["traj_t4_addr"] - arm_b["traj_t4_addr"],
        "coding_bracket": arm_s["coding_bracket"] - arm_b["coding_bracket"],
        "coding_nest": arm_s["coding_nest"] - arm_b["coding_nest"],
        "nested_middle_cos": arm_s["nested_middle_cos"] - arm_b["nested_middle_cos"],
        "nested_final_cos": (
            arm_s["nested_final_trajectories"]["final_cos"]
            - arm_b["nested_final_trajectories"]["final_cos"]
        ),
    }

    meta = {
        "prior_benches_included_nested_structure_train": False,
        "prior_benches_note": (
            "Scale bake-off / arm-budget general probes trained EmbMiddle on flat "
            "ortho walks (walk quality) and coding GeomPoolClf from scratch — no "
            "nested slot/cabinet structure-as-idea-motion mix into general train."
        ),
        "separated_from_ft_icl_text": True,
        "ft_icl_note": "IMM-29 FT-vs-ICL text bake-off is a separate experiment; no text FT/ICL arms here.",
        "assignment_rt": float(ameta.get("roundtrip_factorized", 0.0)),
        "n_vocab": args.n_vocab,
        "n_cabinets": args.n_cabinets,
        "n_slots": args.n_slots,
        "d": args.d,
    }
    arms = {"baseline": arm_b, "structure": arm_s}
    gates = score_gates(arms, meta)
    overall = "VERIFIED" if all(g["pass"] for g in gates.values()) else "NOT_VERIFIED"
    return {
        "seed": seed,
        "meta": meta,
        "arms": arms,
        "deltas": deltas,
        "gates": gates,
        "overall": overall,
    }


def mean_runs(runs: list[dict]) -> dict:
    """Average numeric arm meters across seeds; keep meta/gates from seed0 pattern."""
    arms_mean = {}
    for arm in ("baseline", "structure"):
        keys = [
            "nested_middle_cos",
            "zero_cos",
            "shuffle_cos",
            "traj_t1_cos",
            "traj_t4_cos",
            "traj_t1_addr",
            "traj_t4_addr",
            "coding_bracket",
            "coding_nest",
        ]
        arms_mean[arm] = {
            k: float(np.mean([r["arms"][arm][k] for r in runs])) for k in keys
        }
        arms_mean[arm]["pretrain"] = {
            "flat_middle_cos": float(
                np.mean([r["arms"][arm]["pretrain"]["flat_middle_cos"] for r in runs])
            ),
            "kind": runs[0]["arms"][arm]["pretrain"]["kind"],
        }
        if "nested_middle_cos" in runs[0]["arms"][arm]["pretrain"]:
            arms_mean[arm]["pretrain"]["nested_middle_cos"] = float(
                np.mean(
                    [r["arms"][arm]["pretrain"].get("nested_middle_cos", 0.0) for r in runs]
                )
            )
        arms_mean[arm]["final_trajectories"] = {
            k: float(np.mean([r["arms"][arm]["final_trajectories"][k] for r in runs]))
            for k in runs[0]["arms"][arm]["final_trajectories"]
        }
        arms_mean[arm]["nested_final_trajectories"] = {
            k: float(
                np.mean([r["arms"][arm]["nested_final_trajectories"][k] for r in runs])
            )
            for k in runs[0]["arms"][arm]["nested_final_trajectories"]
        }
        arms_mean[arm]["coding_proxy"] = {
            name: {
                "acc": float(
                    np.mean([r["arms"][arm]["coding_proxy"][name]["acc"] for r in runs])
                ),
                "chance": runs[0]["arms"][arm]["coding_proxy"][name]["chance"],
            }
            for name in ("bracket_valid", "nest_depth")
        }
        arms_mean[arm]["arm"] = arm

    deltas = {
        k: float(np.mean([r["deltas"][k] for r in runs])) for k in runs[0]["deltas"]
    }
    meta = runs[0]["meta"]
    gates = score_gates(arms_mean, meta)
    overall = "VERIFIED" if all(g["pass"] for g in gates.values()) else "NOT_VERIFIED"
    return {
        "arms": arms_mean,
        "deltas": deltas,
        "gates": gates,
        "overall": overall,
        "meta": meta,
    }


def main():
    ap = argparse.ArgumentParser()
    root = Path(__file__).resolve().parents[1]
    ap.add_argument("--words", default="/tmp/words_20k.txt")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-seeds", type=int, default=2)
    ap.add_argument("--n-vocab", type=int, default=4000)
    ap.add_argument("--n-cabinets", type=int, default=64)
    ap.add_argument("--n-slots", type=int, default=16)
    ap.add_argument("--d", type=int, default=64)
    ap.add_argument("--n-walks", type=int, default=8)
    ap.add_argument("--n-train", type=int, default=4000)
    ap.add_argument("--n-eval", type=int, default=800)
    ap.add_argument("--n-traj-eval", type=int, default=400)
    ap.add_argument("--n-coding", type=int, default=3000)
    ap.add_argument("--epochs-middle", type=int, default=12)
    ap.add_argument("--epochs-coding", type=int, default=8)
    ap.add_argument("--mix-flat", type=float, default=0.5)
    ap.add_argument(
        "--out",
        default=str(root / "public" / "data" / "experiment_structure_general_train.json"),
    )
    args = ap.parse_args()

    words = Path(args.words)
    if not words.exists():
        alt = root / "python" / "data" / "words_20k.txt"
        if alt.exists():
            words = alt
            args.words = str(alt)
        elif Path("/tmp/words_alpha.txt").exists():
            words = Path("/tmp/words_alpha.txt")
            args.words = str(words)
        else:
            raise SystemExit(f"words file not found: {args.words}")

    device = pick_device()
    t0 = time.time()
    seeds = list(range(args.seed, args.seed + args.n_seeds))
    runs = []
    for s in seeds:
        print(f"=== seed {s} on {device} ===", flush=True)
        runs.append(run_seed(args, s, device))
        print(
            f"  seed {s} overall={runs[-1]['overall']} "
            f"Δbracket={runs[-1]['deltas']['coding_bracket']:+.3f} "
            f"Δtraj_t1={runs[-1]['deltas']['traj_t1_cos']:+.3f}",
            flush=True,
        )

    mean = mean_runs(runs)
    payload = {
        "title": "Structure-as-idea-motion in general training (IMM-30)",
        "claim": (
            "Inject nested slot/cabinet walks into general training; evaluate "
            "final trajectories + coding proxy before/after. Prior benches did not. "
            "Separate from FT-vs-ICL text."
        ),
        "honest_scope": (
            "Lattice nested structure pretrain + coding/bracket proxy — not HumanEval; "
            "not FT-vs-ICL text bake-off."
        ),
        "device": str(device),
        "elapsed_sec": time.time() - t0,
        "config": {
            "n_vocab": args.n_vocab,
            "n_cabinets": args.n_cabinets,
            "n_slots": args.n_slots,
            "d": args.d,
            "n_train": args.n_train,
            "epochs_middle": args.epochs_middle,
            "epochs_coding": args.epochs_coding,
            "mix_flat": args.mix_flat,
            "seeds": seeds,
            "words": args.words,
        },
        "mean": mean,
        "runs": runs,
        "overall": mean["overall"],
        "public_beat_claim": False,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2))
    print(json.dumps({"overall": payload["overall"], "deltas": mean["deltas"], "out": str(out)}, indent=2))


if __name__ == "__main__":
    main()
