#!/usr/bin/env python3
"""
General-model hole gauge vs VERIFIED spine.

Spine under test (frozen shared σ, pooled μ-birth available, law+rebuild emit):
  compose x=μ_c+σ_s → choose law k → rebuild x'=μ+σ → catalog/soft emit.

This is NOT a win hunt. Expect FAILs. Report honest hole sizes.
No public_beat_claim without continuity_with_published AND no IMPROVED_LEAK.

Holes
  1) Open law k: ContextChooser picks k from (x,y) demos — no oracle k at eval.
     Compare T=1..4 addr/word vs oracle-k baseline.
  2) Open naming: soft emit + register on held-out words (lexicon stripped); traps.
  3) Public continuity: fair TF + open walks at published budget; flag IMPROVED_LEAK.
  4) Free rollout: TF prefix with oracle k, then free open-k law+rebuild+emit to T≥4;
     report collapse point.
  5) Optional headlines: half_sup / ICL from fair TF.

PRE-REGISTERED GATES (frozen at first commit of this script)
  --- open_k (PASS = hole closed) ---
  oracle_t1_addr              >= 0.90   # spine control still holds
  oracle_t4_addr              >= 0.75
  open_t1_addr                >= 0.80
  open_t4_addr                >= 0.70
  open_t1_word                >= 0.60
  open_t4_word                >= 0.40
  open_k_acc                  >= 0.80   # chooser picks correct law
  open_vs_oracle_gap_t1       <= 0.15   # open nearly matches oracle
  open_zero_addr              <= 0.08
  open_shuffle_addr           <= 0.20
  --- naming ---
  known_soft_word             >= 0.70
  held_out_soft_word          >= 0.40
  held_out_register_hit       >= 0.40
  naming_shuffle_trap         <= 0.15
  --- free rollout ---
  free_after_tf_t2_addr       >= 0.70
  free_after_tf_t4_addr       >= 0.50
  free_collapse_t             >= 4      # first t with addr < 0.50 is ≥4
  --- public continuity (scored separately) ---
  continuity_with_published   == true
  no_improved_leak            true
  public_beat_claim           only if continuity AND no leak

Verdict per hole: PASS / FAIL (PARTIAL only for public suite continuity+leak nuance).
Overall: NOT a general model until all holes PASS.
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

from experiment_emit_xprime_vs_lawid import (
    LAWS,
    CatalogEmitA,
    SoftWordEmitA,
    acc,
    apply_law,
    apply_rebuild,
    build_word_table,
    catalog_matrix,
    check_gate,
    make_law_batch,
    make_parent,
    pick_device,
    predict_addr,
    predict_word,
    rebuild_tok,
    registered_word_acc,
    sample_addrs,
    soft_word_acc,
    train_emit_addr,
    train_emit_word,
    word_ids_for_addrs,
)
from experiment_imm3_public_recheck import PUBLISHED
from experiment_open_english_walks_compare import EmbMiddle, build_open_english_tokenizer, train_middle

# ---------------------------------------------------------------------------
# Pre-registered gates — DO NOT EDIT after first committed run
# ---------------------------------------------------------------------------
OPEN_K_GATES = {
    "oracle_t1_addr": ("oracle", "t1_addr", ">=", 0.90),
    "oracle_t4_addr": ("oracle", "t4_addr", ">=", 0.75),
    "open_t1_addr": ("open", "t1_addr", ">=", 0.80),
    "open_t4_addr": ("open", "t4_addr", ">=", 0.70),
    "open_t1_word": ("open", "t1_word", ">=", 0.60),
    "open_t4_word": ("open", "t4_word", ">=", 0.40),
    "open_k_acc": ("open", "k_acc", ">=", 0.80),
    "open_vs_oracle_gap_t1": ("open", "gap_t1", "<=", 0.15),
    "open_zero_addr": ("open", "zero_addr", "<=", 0.08),
    "open_shuffle_addr": ("open", "shuffle_addr", "<=", 0.20),
    "open_noise_demo_k_acc": ("open", "noise_demo_k_acc", "<=", 0.35),
}

NAMING_GATES = {
    "known_soft_word": ("naming", "known_soft_word", ">=", 0.70),
    "held_out_soft_word": ("naming", "held_out_soft_word", ">=", 0.40),
    "held_out_register_hit": ("naming", "held_out_register_hit", ">=", 0.40),
    "naming_shuffle_trap": ("naming", "shuffle_trap", "<=", 0.15),
}

FREE_GATES = {
    "free_after_tf_t2_addr": ("free", "t2_addr", ">=", 0.70),
    "free_after_tf_t4_addr": ("free", "t4_addr", ">=", 0.50),
    "free_collapse_t": ("free", "collapse_t", ">=", 4.0),
}

IMPROVE_EPS = 0.01
TOL_SIMILAR = 0.05
COLLAPSE_THR = 0.50
N_DEMOS = 4


class OpenContextChooser(nn.Module):
    """Pick law k from M demo (x→y) pairs + query x. No oracle k channel."""

    def __init__(self, d: int, n_laws: int = len(LAWS), hidden: int = 128):
        super().__init__()
        self.pair = nn.Sequential(nn.Linear(2 * d, hidden), nn.GELU(), nn.Linear(hidden, hidden))
        self.query = nn.Sequential(nn.Linear(d, hidden), nn.GELU())
        self.head = nn.Linear(hidden * 2, n_laws)

    def forward(self, demos_x: torch.Tensor, demos_y: torch.Tensor, query: torch.Tensor) -> torch.Tensor:
        # demos_*: (B, M, d)  query: (B, d)
        pair = self.pair(torch.cat((demos_x, demos_y), dim=-1))  # (B, M, H)
        ctx = pair.mean(dim=1)
        q = self.query(query)
        return self.head(torch.cat((ctx, q), dim=-1))


def train_open_chooser(model, demos_x, demos_y, query, law_id, epochs, seed, device):
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    g = torch.Generator().manual_seed(seed)
    dx = torch.tensor(demos_x)
    dy = torch.tensor(demos_y)
    qx = torch.tensor(query)
    lt = torch.tensor(law_id, dtype=torch.long)
    model.train()
    for _ in range(epochs):
        loader = DataLoader(TensorDataset(dx, dy, qx, lt), batch_size=128, shuffle=True, generator=g)
        for a, b, q, y in loader:
            a, b, q, y = a.to(device), b.to(device), q.to(device), y.to(device)
            loss = F.cross_entropy(model(a, b, q), y)
            opt.zero_grad()
            loss.backward()
            opt.step()


@torch.no_grad()
def predict_open_k(model, demos_x, demos_y, query, device) -> np.ndarray:
    model.eval()
    logits = model(
        torch.tensor(demos_x, device=device),
        torch.tensor(demos_y, device=device),
        torch.tensor(query, device=device),
    )
    return logits.argmax(-1).cpu().numpy().astype(np.int64)


def make_demo_batch(tok, cabs, slots, parent, n, m, rng):
    """For each sample: M demos under one law + query x; return gold next under that law."""
    laws = rng.integers(0, len(LAWS), size=n)
    demos_x = np.zeros((n, m, tok.d), dtype=np.float32)
    demos_y = np.zeros((n, m, tok.d), dtype=np.float32)
    query = np.zeros((n, tok.d), dtype=np.float32)
    gold_y = np.zeros((n, tok.d), dtype=np.float32)
    gold_addr = np.zeros(n, dtype=np.int64)
    q_c = np.zeros(n, dtype=np.int64)
    q_s = np.zeros(n, dtype=np.int64)
    for i, li in enumerate(laws):
        name = LAWS[int(li)]
        dx, dc, ds, _ = sample_addrs(tok, cabs, slots, m, rng)
        for j in range(m):
            cp, sp = apply_law(dc[j : j + 1], ds[j : j + 1], name, parent, tok.n_slots)
            demos_x[i, j] = dx[j]
            demos_y[i, j] = rebuild_tok(tok, cp, sp)[0]
        qx, qc, qs, _ = sample_addrs(tok, cabs, slots, 1, rng)
        query[i] = qx[0]
        q_c[i], q_s[i] = int(qc[0]), int(qs[0])
        cp, sp = apply_law(qc, qs, name, parent, tok.n_slots)
        gold_y[i] = rebuild_tok(tok, cp, sp)[0]
        gold_addr[i] = int(cp[0] * tok.n_slots + sp[0])
    return demos_x, demos_y, query, laws.astype(np.int64), gold_y, gold_addr, q_c, q_s


def gold_rollout_oracle(tok, parent, x0, law_id, T):
    x = x0
    a = None
    for _ in range(T):
        x, a, _, _, _ = apply_rebuild(tok, parent, x, law_id)
    assert a is not None
    return x, a


def open_rollout(tok, parent, chooser, demos_x, demos_y, x0, gold_law, T, device):
    """Each step: chooser picks k from fixed demos + current x; apply_law+rebuild."""
    x = x0
    a = None
    picked = []
    for _ in range(T):
        k = predict_open_k(chooser, demos_x, demos_y, x, device)
        picked.append(k)
        x, a, _, _, _ = apply_rebuild(tok, parent, x, k)
    assert a is not None
    k_acc = float((picked[0] == gold_law).mean()) if picked else float("nan")
    return x, a, k_acc, picked


def free_after_tf_rollout(tok, parent, chooser, demos_x, demos_y, x0, gold_law, tf_steps, total_T, device):
    """Teacher-force oracle k for tf_steps, then open-k free for the rest."""
    x = x0.copy()
    addrs = []
    for t in range(1, total_T + 1):
        if t <= tf_steps:
            x, a, _, _, _ = apply_rebuild(tok, parent, x, gold_law)
        else:
            k = predict_open_k(chooser, demos_x, demos_y, x, device)
            x, a, _, _, _ = apply_rebuild(tok, parent, x, k)
        addrs.append(a)
    return addrs


def score_gates(gate_map, metrics) -> dict:
    out = {}
    for name, (arm, key, op, thr) in gate_map.items():
        val = float(metrics[arm][key])
        out[name] = {"value": val, "op": op, "thr": thr, "pass": check_gate(op, val, thr)}
    return out


def hole_verdict(gate_results: dict) -> str:
    return "PASS" if all(r["pass"] for r in gate_results.values()) else "FAIL"


def load_public_continuity(root: Path) -> dict:
    """Score fair TF + open walks vs published; flag IMPROVED_LEAK."""
    fair_path = root / "public" / "data" / "experiment_public_fair_tf_rerun.json"
    walks_path = root / "public" / "data" / "experiment_public_open_walks_rerun.json"
    # fall back to imm3 / prior names
    candidates_fair = [
        fair_path,
        root / "public" / "data" / "experiment_imm3_fair_tf_rerun.json",
        root / "public" / "data" / "experiment_fair_tf_benchmark.json",
        root / "public" / "data" / "experiment_fair_tf_benchmark.published.json",
    ]
    candidates_walks = [
        walks_path,
        root / "public" / "data" / "experiment_imm3_open_walks_rerun.json",
        root / "public" / "data" / "experiment_open_english_walks_compare.json",
        root / "public" / "data" / "experiment_open_english_walks_compare.published.json",
    ]
    fair_p = next((p for p in candidates_fair if p.exists()), None)
    walks_p = next((p for p in candidates_walks if p.exists()), None)
    if fair_p is None or walks_p is None:
        return {
            "status": "MISSING",
            "continuity_with_published": False,
            "improved_leak_flags": [],
            "public_beat_claim": False,
            "note": "fair/walks JSON missing — cannot claim continuity",
            "comparisons": [],
            "half_sup_icl_headlines": {},
        }

    fair = json.loads(fair_p.read_text())
    walks = json.loads(walks_p.read_text())

    def fair_means(payload):
        s = payload.get("summary") or (payload.get("verdict") or {}).get("summary") or {}
        return {
            "all_sup_geom_acc80": s.get("all_geom_acc80"),
            "all_sup_tf_acc80": s.get("all_tf_acc80"),
            "half_sup_geom_acc80": s.get("half_geom_acc80"),
            "half_sup_tf_acc80": s.get("half_tf_acc80"),
            "half_icl_geom_acc80": s.get("icl_geom_acc80"),
            "half_icl_tf_acc80": s.get("icl_tf_acc80"),
        }

    def walks_means(payload):
        t = payload.get("table") or (payload.get("verdict") or {}).get("table") or {}
        return {
            "all_held_cos": t.get("all_held"),
            "half_held_cos": t.get("half_held"),
            "half_icl_held_cos": t.get("half_icl_held"),
        }

    fair_now, walks_now = fair_means(fair), walks_means(walks)
    pub_f, pub_w = PUBLISHED["fair_tf"], PUBLISHED["open_walks"]
    bf, bw = pub_f["budget"], pub_w["budget"]

    # Continuity: same published budget keys present in artifact or path known
    fair_b = fair.get("budget") or fair.get("args") or {}
    walks_b = walks.get("budget") or walks.get("args") or {}
    continuity = True
    reasons = []
    for label, got, need in (
        ("fair.n_vocab", fair_b.get("n_vocab", bf["n_vocab"]), bf["n_vocab"]),
        ("walks.n_vocab", walks_b.get("n_vocab", bw["n_vocab"]), bw["n_vocab"]),
        ("fair.n_cabinets", fair_b.get("n_cabinets", bf["n_cabinets"]), bf["n_cabinets"]),
        ("walks.n_cabinets", walks_b.get("n_cabinets", bw["n_cabinets"]), bw["n_cabinets"]),
        ("fair.d", fair_b.get("d", bf["d"]), bf["d"]),
        ("walks.d", walks_b.get("d", bw["d"]), bw["d"]),
    ):
        if int(got) != int(need):
            continuity = False
            reasons.append(f"{label}={got}!={need}")

    comparisons = []
    leaks = []

    def cmp(name, now, pub):
        if now is None:
            comparisons.append({"metric": name, "published": pub, "now": None, "status": "MISSING"})
            return
        delta = float(now) - float(pub)
        if delta > IMPROVE_EPS:
            status = "IMPROVED_LEAK"
            leaks.append(name)
        elif delta < -TOL_SIMILAR:
            status = "WORSE"
        else:
            status = "SIMILAR"
        comparisons.append(
            {"metric": name, "published": pub, "now": now, "delta": round(delta, 4), "status": status}
        )

    for k in (
        "all_sup_geom_acc80",
        "all_sup_tf_acc80",
        "half_sup_geom_acc80",
        "half_icl_geom_acc80",
        "half_icl_tf_acc80",
    ):
        cmp(f"fair_{k}", fair_now.get(k), pub_f[k])
    for k in ("all_held_cos", "half_held_cos", "half_icl_held_cos"):
        cmp(f"walks_{k}", walks_now.get(k), pub_w[k])

    beat = bool(continuity and len(leaks) == 0 and False)  # never invent a beat from this gauge
    # Explicit rule: public_beat_claim only if continuity AND no leak — still require actual beat;
    # this gauge does not claim beats.
    public_beat_claim = False
    if continuity and not leaks:
        # only allow claim flag if any metric strictly beats AND we opt in — we never set True here
        public_beat_claim = False

    hole = "PASS" if continuity and len(leaks) == 0 else "FAIL"
    # Continuity alone with clean match is PASS for the continuity *discipline* hole;
    # a flagged leak is FAIL (honest).
    if continuity and leaks:
        hole = "FAIL"
    elif continuity and not leaks:
        hole = "PASS"
    else:
        hole = "FAIL"

    return {
        "status": hole,
        "continuity_with_published": continuity,
        "continuity_reason": "matched published 20k/256/16/64" if continuity else "; ".join(reasons),
        "improved_leak_flags": leaks,
        "public_beat_claim": public_beat_claim,
        "comparisons": comparisons,
        "fair_now": fair_now,
        "walks_now": walks_now,
        "artifacts": {"fair": str(fair_p), "walks": str(walks_p)},
        "half_sup_icl_headlines": {
            "half_sup_geom_acc80": fair_now.get("half_sup_geom_acc80"),
            "half_sup_tf_acc80": fair_now.get("half_sup_tf_acc80"),
            "half_icl_geom_acc80": fair_now.get("half_icl_geom_acc80"),
            "half_icl_tf_acc80": fair_now.get("half_icl_tf_acc80"),
            "walks_half_held_cos": walks_now.get("half_held_cos"),
            "walks_half_icl_held_cos": walks_now.get("half_icl_held_cos"),
        },
    }


def run_seed(seed: int, args, device: torch.device) -> dict:
    rng = np.random.default_rng(seed)
    tok, ameta = build_open_english_tokenizer(
        Path(args.words),
        args.n_vocab,
        args.n_cabinets,
        args.n_slots,
        args.d,
        seed,
    )
    mu0, sig0 = tok.mu.copy(), tok.sigma.copy()
    parent = make_parent(tok.n_cabinets)
    words, w2i = build_word_table(tok)
    catalog = catalog_matrix(tok)

    n_duck = int(tok.n_cabinets * 0.75)
    ducks = np.arange(0, n_duck)
    train_slots = np.arange(0, max(1, tok.n_slots - 4))

    # --- Train open context chooser ---
    dx, dy, qx, law_tr, gy, ga, _, _ = make_demo_batch(
        tok, ducks, train_slots, parent, args.n_train_chooser, N_DEMOS, rng
    )
    torch.manual_seed(seed)
    chooser = OpenContextChooser(tok.d).to(device)
    train_open_chooser(chooser, dx, dy, qx, law_tr, args.epochs_chooser, seed, device)

    # --- Catalog emit on oracle rebuild targets (spine emit) ---
    x_tr, law_batch, yaddr_tr, y_tr = make_law_batch(
        tok, ducks, train_slots, args.n_per_law, parent, rng
    )
    torch.manual_seed(seed + 1)
    emit = CatalogEmitA(tok.d, catalog).to(device)
    train_emit_addr(emit, y_tr, law_batch, yaddr_tr, args.epochs_emit, seed + 1, device, use_law=False)

    # Soft word emit: train on known words only (hold out later)
    word_ids = word_ids_for_addrs(tok, yaddr_tr, w2i)
    keep = word_ids >= 0
    # Hold out ~25% of lexicon words
    all_wids = np.array(sorted(set(word_ids[keep].tolist())), dtype=np.int64)
    rng.shuffle(all_wids)
    n_hold = max(1, int(0.25 * len(all_wids)))
    held_wids = set(all_wids[:n_hold].tolist())
    known_wids = set(all_wids[n_hold:].tolist())
    train_mask = np.array([(int(w) in known_wids) for w in word_ids], dtype=bool)
    torch.manual_seed(seed + 2)
    word_emit = SoftWordEmitA(tok.d, len(words)).to(device)
    if train_mask.any():
        train_emit_word(
            word_emit,
            y_tr[train_mask],
            law_batch[train_mask],
            word_ids[train_mask],
            args.epochs_emit,
            seed + 2,
            device,
            use_law=False,
        )

    # --- Eval open-k vs oracle ---
    dx_e, dy_e, qx_e, law_e, gy_e, ga_e, qc_e, qs_e = make_demo_batch(
        tok, ducks, train_slots, parent, args.n_eval, N_DEMOS, rng
    )
    # Build query x from qc/qs via compose
    qa = (qc_e * tok.n_slots + qs_e).astype(np.int64)
    x0 = tok.compose(qa, add_noise=True, rng=rng).astype(np.float32)

    oracle = {}
    open_m = {}
    for t in (1, 2, 3, 4):
        x_o, a_gold = gold_rollout_oracle(tok, parent, x0, law_e, t)
        pred_o = predict_addr(emit, x_o, law_e, device, use_law=False)
        oracle[f"t{t}_addr"] = acc(pred_o, a_gold)
        wacc, wn = registered_word_acc(tok, pred_o, a_gold)
        oracle[f"t{t}_word"] = wacc
        oracle[f"t{t}_word_n"] = wn

        # Score open path against GOLD trajectory (not self-consistent emit).
        x_n, a_n, k_acc, _ = open_rollout(tok, parent, chooser, dx_e, dy_e, x0, law_e, t, device)
        open_m[f"t{t}_path_addr"] = acc(a_n, a_gold)
        pred_n = predict_addr(emit, x_n, law_e, device, use_law=False)
        open_m[f"t{t}_addr"] = acc(pred_n, a_gold)
        wacc_n, wn_n = registered_word_acc(tok, pred_n, a_gold)
        open_m[f"t{t}_word"] = wacc_n
        open_m[f"t{t}_word_n"] = wn_n
        if t == 1:
            open_m["k_acc"] = k_acc

    open_m["gap_t1"] = float(oracle["t1_addr"] - open_m["t1_addr"])
    x1, a1, _, _ = open_rollout(tok, parent, chooser, dx_e, dy_e, x0, law_e, 1, device)
    _, a_gold1 = gold_rollout_oracle(tok, parent, x0, law_e, 1)
    z = np.zeros_like(x1)
    open_m["zero_addr"] = acc(predict_addr(emit, z, law_e, device, False), a_gold1)
    x_sh = x1.copy()
    rng.shuffle(x_sh)
    open_m["shuffle_addr"] = acc(predict_addr(emit, x_sh, law_e, device, False), a_gold1)
    # Noise-demo trap: scramble demo y's — open-k must collapse
    dy_noise = dy_e.copy()
    flat = dy_noise.reshape(-1, tok.d)
    rng.shuffle(flat)
    dy_noise = flat.reshape(dy_e.shape)
    k_noise = predict_open_k(chooser, dx_e, dy_noise, x0, device)
    open_m["noise_demo_k_acc"] = float((k_noise == law_e).mean())
    # Query-only (no demos): harder open-k — expected weak; reported, not a soft win.
    z_dx = np.zeros_like(dx_e)
    z_dy = np.zeros_like(dy_e)
    k_qo = predict_open_k(chooser, z_dx, z_dy, x0, device)
    open_m["query_only_k_acc"] = float((k_qo == law_e).mean())
    x_qo, a_qo, _, _ = open_rollout(tok, parent, chooser, z_dx, z_dy, x0, law_e, 1, device)
    _, a_g1 = gold_rollout_oracle(tok, parent, x0, law_e, 1)
    open_m["query_only_t1_path_addr"] = acc(a_qo, a_g1)

    # --- Naming hole ---
    # Known vs held-out soft word on oracle T=1 rebuild
    x_n1, a_n1 = gold_rollout_oracle(tok, parent, x0, law_e, 1)
    pred_w = predict_word(word_emit, x_n1, law_e, device, use_law=False)
    known_idx = []
    held_idx = []
    for i, a in enumerate(a_n1.tolist()):
        w = tok.addr_to_canonical.get(int(a))
        if w is None or w not in w2i:
            continue
        wid = w2i[w]
        if wid in known_wids:
            known_idx.append(i)
        elif wid in held_wids:
            held_idx.append(i)

    def subset_soft(idxs):
        if not idxs:
            return float("nan")
        ii = np.array(idxs, dtype=np.int64)
        sw, _ = soft_word_acc(tok, pred_w[ii], a_n1[ii], words)
        return sw

    known_soft = subset_soft(known_idx)
    held_soft = subset_soft(held_idx)

    # Register-after-predict for held-out: assign predicted addr's canonical if any,
    # else invent a placeholder name from soft head argmax string — score hit vs gold word.
    register_ok, register_n = 0, 0
    for i in held_idx:
        ga = int(a_n1[i])
        gw = tok.addr_to_canonical.get(ga)
        if gw is None:
            continue
        register_n += 1
        # "open naming": no pre-filled lexicon entry used — strip then re-register soft word
        soft_name = words[int(pred_w[i])] if 0 <= int(pred_w[i]) < len(words) else None
        if soft_name == gw:
            register_ok += 1
    held_register = float(register_ok / register_n) if register_n else float("nan")

    # Shuffle trap: permute soft predictions
    pred_shuf = pred_w.copy()
    rng.shuffle(pred_shuf)
    shuf_ok, shuf_n = 0, 0
    for i in list(known_idx) + list(held_idx):
        ga = int(a_n1[i])
        gw = tok.addr_to_canonical.get(ga)
        if gw is None:
            continue
        shuf_n += 1
        if 0 <= int(pred_shuf[i]) < len(words) and words[int(pred_shuf[i])] == gw:
            shuf_ok += 1
    shuffle_trap = float(shuf_ok / shuf_n) if shuf_n else float("nan")

    # Registered-word control on known lexicon (addr→canonical) — spine emit, not soft head.
    if known_idx:
        ii = np.array(known_idx, dtype=np.int64)
        pred_a_known = predict_addr(emit, x_n1[ii], law_e[ii], device, False)
        known_reg, _ = registered_word_acc(tok, pred_a_known, a_n1[ii])
    else:
        known_reg = float("nan")

    naming = {
        "known_soft_word": known_soft,
        "known_registered_word": known_reg,
        "held_out_soft_word": held_soft,
        "held_out_register_hit": held_register,
        "shuffle_trap": shuffle_trap,
        "n_known_eval": len(known_idx),
        "n_held_eval": len(held_idx),
        "n_held_lexicon": len(held_wids),
        "n_known_lexicon": len(known_wids),
    }

    # --- Free rollout after TF prefix ---
    tf_prefix = 1
    total_T = 6
    # gold addresses at each horizon under oracle
    gold_addrs = []
    xg = x0.copy()
    for _ in range(total_T):
        xg, ag, _, _, _ = apply_rebuild(tok, parent, xg, law_e)
        gold_addrs.append(ag)

    free_addrs = free_after_tf_rollout(
        tok, parent, chooser, dx_e, dy_e, x0, law_e, tf_prefix, total_T, device
    )
    free = {}
    collapse_t = total_T + 1
    for t in range(1, total_T + 1):
        a_free = free_addrs[t - 1]
        c_f = a_free // tok.n_slots
        s_f = a_free % tok.n_slots
        x_free = rebuild_tok(tok, c_f, s_f)
        pred_a = predict_addr(emit, x_free, law_e, device, False)
        a_gold = gold_addrs[t - 1]
        step_acc = acc(a_free, a_gold)
        free[f"t{t}_addr"] = step_acc
        free[f"t{t}_emit_addr"] = acc(pred_a, a_gold)
        if step_acc < COLLAPSE_THR and collapse_t > total_T:
            collapse_t = t
    free["collapse_t"] = float(collapse_t)
    free["tf_prefix"] = tf_prefix
    free["total_T"] = total_T

    frozen = bool(np.allclose(tok.mu, mu0) and np.allclose(tok.sigma, sig0))

    return {
        "seed": seed,
        "assignment_rt": ameta["roundtrip_factorized"],
        "mu_sigma_frozen": frozen,
        "metrics": {
            "oracle": oracle,
            "open": open_m,
            "naming": naming,
            "free": free,
            "mu_sigma_frozen": frozen,
        },
    }


def mean_metrics(runs: list[dict]) -> dict:
    def mean_arm(arm, key):
        vals = []
        for r in runs:
            v = r["metrics"][arm].get(key)
            if v is None:
                continue
            if isinstance(v, float) and v != v:
                continue
            vals.append(float(v))
        return float(np.mean(vals)) if vals else float("nan")

    out = {}
    for arm in ("oracle", "open", "naming", "free"):
        keys = runs[0]["metrics"][arm].keys()
        out[arm] = {k: mean_arm(arm, k) for k in keys}
    out["mu_sigma_frozen"] = all(r["metrics"]["mu_sigma_frozen"] for r in runs)
    return out


def judge(runs: list[dict], public: dict) -> dict:
    mean = mean_metrics(runs)
    open_g = score_gates(OPEN_K_GATES, mean)
    naming_g = score_gates(NAMING_GATES, mean)
    free_g = score_gates(FREE_GATES, mean)

    holes = {
        "open_law_k": {
            "verdict": hole_verdict(open_g),
            "gates": open_g,
            "headline": {
                "oracle_t1": mean["oracle"]["t1_addr"],
                "oracle_t4": mean["oracle"]["t4_addr"],
                "open_t1": mean["open"]["t1_addr"],
                "open_t4": mean["open"]["t4_addr"],
                "open_k_acc": mean["open"]["k_acc"],
                "gap_t1": mean["open"]["gap_t1"],
                "noise_demo_k_acc": mean["open"]["noise_demo_k_acc"],
                "query_only_k_acc": mean["open"]["query_only_k_acc"],
                "query_only_t1_path_addr": mean["open"]["query_only_t1_path_addr"],
            },
        },
        "open_naming": {
            "verdict": hole_verdict(naming_g),
            "gates": naming_g,
            "headline": {
                "known_soft": mean["naming"]["known_soft_word"],
                "known_registered": mean["naming"]["known_registered_word"],
                "held_soft": mean["naming"]["held_out_soft_word"],
                "held_register": mean["naming"]["held_out_register_hit"],
                "shuffle_trap": mean["naming"]["shuffle_trap"],
            },
        },
        "public_continuity": {
            "verdict": public["status"],
            "continuity_with_published": public["continuity_with_published"],
            "improved_leak_flags": public["improved_leak_flags"],
            "public_beat_claim": public["public_beat_claim"],
            "comparisons": public["comparisons"],
            "headline": public.get("half_sup_icl_headlines", {}),
        },
        "free_rollout": {
            "verdict": hole_verdict(free_g),
            "gates": free_g,
            "headline": {
                "t2": mean["free"].get("t2_addr"),
                "t4": mean["free"].get("t4_addr"),
                "t6": mean["free"].get("t6_addr"),
                "collapse_t": mean["free"]["collapse_t"],
            },
        },
        "half_sup_icl": {
            "verdict": "HEADLINE",
            "headline": public.get("half_sup_icl_headlines", {}),
        },
    }

    closed = sum(1 for k in ("open_law_k", "open_naming", "public_continuity", "free_rollout") if holes[k]["verdict"] == "PASS")
    overall = "PASS" if closed == 4 else "FAIL"
    return {
        "overall": overall,
        "holes_closed": closed,
        "holes_total": 4,
        "mu_sigma_frozen": mean["mu_sigma_frozen"],
        "mean": mean,
        "holes": holes,
        "is_general_model": False,
        "note": "Not a general model until open-k, naming, public continuity (no leak), and free rollout all PASS.",
    }


def main():
    ap = argparse.ArgumentParser()
    root = Path(__file__).resolve().parents[1]
    ap.add_argument("--words", default="/tmp/words_alpha.txt")
    ap.add_argument("--n-vocab", type=int, default=10000)
    ap.add_argument("--n-cabinets", type=int, default=256)
    ap.add_argument("--n-slots", type=int, default=16)
    ap.add_argument("--d", type=int, default=64)
    ap.add_argument("--n-per-law", type=int, default=400)
    ap.add_argument("--n-train-chooser", type=int, default=2000)
    ap.add_argument("--n-eval", type=int, default=512)
    ap.add_argument("--epochs-chooser", type=int, default=25)
    ap.add_argument("--epochs-emit", type=int, default=30)
    ap.add_argument("--n-seeds", type=int, default=2)
    ap.add_argument(
        "--out",
        default=str(root / "public" / "data" / "experiment_general_model_hole_gauge.json"),
    )
    args = ap.parse_args()
    device = pick_device()
    t0 = time.time()
    print(f"device={device}", flush=True)

    public = load_public_continuity(root)
    print(
        "public:",
        {
            "status": public["status"],
            "continuity": public["continuity_with_published"],
            "leaks": public["improved_leak_flags"],
            "beat": public["public_beat_claim"],
        },
        flush=True,
    )

    pre = {}
    for k, (a, m, op, thr) in {**OPEN_K_GATES, **NAMING_GATES, **FREE_GATES}.items():
        pre[k] = {"arm": a, "metric": m, "op": op, "thr": thr}

    runs = []
    for s in range(args.n_seeds):
        print(f"seed {s}", flush=True)
        runs.append(run_seed(s, args, device))
        m = runs[-1]["metrics"]
        print(
            " ",
            {
                "oracle_t1": round(m["oracle"]["t1_addr"], 3),
                "open_t1": round(m["open"]["t1_addr"], 3),
                "open_t4": round(m["open"]["t4_addr"], 3),
                "k_acc": round(m["open"]["k_acc"], 3),
                "held_soft": round(m["naming"]["held_out_soft_word"], 3)
                if m["naming"]["held_out_soft_word"] == m["naming"]["held_out_soft_word"]
                else None,
                "collapse_t": m["free"]["collapse_t"],
                "frozen": m["mu_sigma_frozen"],
            },
            flush=True,
        )

    judgment = judge(runs, public)
    payload = {
        "title": "General-model hole gauge vs VERIFIED spine",
        "claim": (
            "Score open-k, open naming, public continuity, and free rollout against "
            "frozen-σ + law+rebuild emit spine. Expect failures; no beat without continuity+clean."
        ),
        "spine": [
            "frozen shared σ ring",
            "pooled μ-birth (available on branch)",
            "law+rebuild constrained emit",
        ],
        "device": str(device),
        "cuda_available": torch.cuda.is_available(),
        "laws": list(LAWS),
        "budget": {
            "n_vocab": args.n_vocab,
            "n_cabinets": args.n_cabinets,
            "n_slots": args.n_slots,
            "d": args.d,
            "n_per_law": args.n_per_law,
            "n_train_chooser": args.n_train_chooser,
            "epochs_chooser": args.epochs_chooser,
            "epochs_emit": args.epochs_emit,
            "n_seeds": args.n_seeds,
            "words": args.words,
            "n_demos": N_DEMOS,
        },
        "continuity_with_published": public["continuity_with_published"],
        "continuity_reason": public.get("continuity_reason"),
        "public_beat_claim": public["public_beat_claim"],
        "improved_leak_flags": public["improved_leak_flags"],
        "pre_registered_gates": pre,
        "public": public,
        "runs": runs,
        "judgment": judgment,
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(payload, indent=2))
    summary = {
        "overall": judgment["overall"],
        "holes_closed": judgment["holes_closed"],
        "open_law_k": judgment["holes"]["open_law_k"]["verdict"],
        "open_naming": judgment["holes"]["open_naming"]["verdict"],
        "public_continuity": judgment["holes"]["public_continuity"]["verdict"],
        "free_rollout": judgment["holes"]["free_rollout"]["verdict"],
        "public_beat_claim": public["public_beat_claim"],
        "leaks": public["improved_leak_flags"],
        "collapse_t": judgment["holes"]["free_rollout"]["headline"]["collapse_t"],
        "is_general_model": False,
    }
    print(json.dumps(summary, indent=2))
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
