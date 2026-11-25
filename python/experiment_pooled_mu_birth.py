#!/usr/bin/env python3
"""
Pooled-context μ-birth with frozen σ ring.

Theory
  Keep σ frozen. Invent = new μ only (Gram–Schmidt), rebuild x'=μ_new+σ_s.
  Spurious-birth control: invent only if pooled μ-distance over a short window
  (mean or attn pool of K recent residuals) stays above τ for K steps —
  not a single-token spike.
  Hypernym is a bank law on existing cabinets; must not be confused with invent.
  After spawn, μ_new frozen; middle only chooses L on shared ring.

Arms
  A: single-step far→birth (baseline n+1)
  B: pooled K-step τ gate (K∈{3,5}), same τ quantile family; mean + attn pools
  Control: free invent / always-birth must fail traps

PRE-REGISTERED GATES (do not edit after first run)
  A_legal_birth_rate           <= 0.05
  B3_legal_birth_rate          <= 0.05
  B5_legal_birth_rate          <= 0.05
  A_far_birth_rate             >= 0.95
  B3_far_birth_rate            >= 0.95
  B5_far_birth_rate            >= 0.95
  A_far_second_birth_rate      <= 0.05
  B3_far_second_birth_rate     <= 0.05
  B5_far_second_birth_rate     <= 0.05
  A_spawned_plus1_addr         >= 0.95
  A_spawned_plus1_cab          >= 0.95
  B3_spawned_plus1_addr        >= 0.95
  B3_spawned_plus1_cab         >= 0.95
  B5_spawned_plus1_addr        >= 0.95
  B5_spawned_plus1_cab         >= 0.95
  free_spawned_plus1           <= 0.40
  always_birth_legal_rate      >= 0.50   # trap: always-birth IS a failure mode
  always_birth_not_a_win       always_birth_legal_rate > 0.50 AND A_legal <= 0.05
  spike_A_may_birth            A_spike_birth_rate >= 0.50
  spike_B3_no_birth            B3_spike_birth_rate <= 0.05
  spike_B5_no_birth            B5_spike_birth_rate <= 0.05
  hypernym_no_invent           hypernym_birth_rate <= 0.05
  gorilla_after_birth          gorilla_plus1_addr >= 0.90
  free_gorilla_not_win         free_gorilla_addr <= 0.40
  birth_beats_free             A_spawned_plus1_addr >= free_spawned_plus1 + 0.40

Verdict
  VERIFIED  — all gates on every seed
  PARTIAL   — core A/B legal+far+churn+spike+hypernym+free-not-win pass; ≤2 soft fails
  NOT_VERIFIED — otherwise
"""

from __future__ import annotations

import argparse
import json
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch

from experiment_amend_suite import mu_distance, null_queries
from experiment_cabinet_nplus1_birth import (
    active_world,
    invent_or_assign,
    orthogonalize_normalize,
    pack,
    snap_plus1,
)
from experiment_fixed_law_bank_motion import apply_law, make_parent
from experiment_open_english_walks_compare import EmbMiddle, train_middle
from experiment_slot_spine import (
    D,
    D_MU,
    N_SLOTS,
    NOISE,
    SlotReg,
    address,
    build_world,
    compose,
    nearest,
    read_c,
    read_s,
    rebuild,
    step_target,
    train_slot_reg,
)

# ---------------------------------------------------------------------------
# Pre-registered gates — frozen at first commit of this script
# ---------------------------------------------------------------------------
GATES = {
    "A_legal_birth_rate": ("A", "legal_birth_rate", "<=", 0.05),
    "B3_legal_birth_rate": ("B3", "legal_birth_rate", "<=", 0.05),
    "B5_legal_birth_rate": ("B5", "legal_birth_rate", "<=", 0.05),
    "A_far_birth_rate": ("A", "far_birth_rate", ">=", 0.95),
    "B3_far_birth_rate": ("B3", "far_birth_rate", ">=", 0.95),
    "B5_far_birth_rate": ("B5", "far_birth_rate", ">=", 0.95),
    "A_far_second_birth_rate": ("A", "far_second_birth_rate", "<=", 0.05),
    "B3_far_second_birth_rate": ("B3", "far_second_birth_rate", "<=", 0.05),
    "B5_far_second_birth_rate": ("B5", "far_second_birth_rate", "<=", 0.05),
    "A_spawned_plus1_addr": ("A", "spawned_plus1_addr", ">=", 0.95),
    "A_spawned_plus1_cab": ("A", "spawned_plus1_cab", ">=", 0.95),
    "B3_spawned_plus1_addr": ("B3", "spawned_plus1_addr", ">=", 0.95),
    "B3_spawned_plus1_cab": ("B3", "spawned_plus1_cab", ">=", 0.95),
    "B5_spawned_plus1_addr": ("B5", "spawned_plus1_addr", ">=", 0.95),
    "B5_spawned_plus1_cab": ("B5", "spawned_plus1_cab", ">=", 0.95),
    "free_spawned_plus1": ("free", "spawned_plus1_addr", "<=", 0.40),
    "spike_A_may_birth": ("spike", "A_birth_rate", ">=", 0.50),
    "spike_B3_no_birth": ("spike", "B3_birth_rate", "<=", 0.05),
    "spike_B5_no_birth": ("spike", "B5_birth_rate", "<=", 0.05),
    "hypernym_no_invent": ("hypernym", "birth_rate", "<=", 0.05),
    "gorilla_after_birth": ("transfer", "gorilla_plus1_addr", ">=", 0.90),
    "free_gorilla_not_win": ("transfer", "free_gorilla_addr", "<=", 0.40),
}

CORE_GATES = [
    "A_legal_birth_rate",
    "B3_legal_birth_rate",
    "B5_legal_birth_rate",
    "A_far_birth_rate",
    "B3_far_birth_rate",
    "B5_far_birth_rate",
    "A_far_second_birth_rate",
    "B3_far_second_birth_rate",
    "B5_far_second_birth_rate",
    "spike_A_may_birth",
    "spike_B3_no_birth",
    "spike_B5_no_birth",
    "hypernym_no_invent",
    "free_spawned_plus1",
    "birth_beats_free",
]

SOFT_GATES = [
    "A_spawned_plus1_addr",
    "A_spawned_plus1_cab",
    "B3_spawned_plus1_addr",
    "B3_spawned_plus1_cab",
    "B5_spawned_plus1_addr",
    "B5_spawned_plus1_cab",
    "gorilla_after_birth",
    "free_gorilla_not_win",
    "always_birth_is_trap",
]


def check_gate(op: str, val: float, thr: float) -> bool:
    if op == ">=":
        return val >= thr
    if op == "<=":
        return val <= thr
    raise ValueError(op)


def pick_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def acc(a, b) -> float:
    return float((np.asarray(a) == np.asarray(b)).mean())


def attn_pool_distances(dists: list[float], rng: np.random.Generator | None = None) -> float:
    """Softmax attention over distances with a fixed positive query (far-seeking)."""
    d = np.asarray(dists, dtype=np.float64)
    # query favors large distances (spurious far mass)
    logits = d * 4.0
    w = np.exp(logits - logits.max())
    w = w / (w.sum() + 1e-12)
    return float((w * d).sum())


def pool_distance(dists: list[float], kind: str) -> float:
    if kind == "mean":
        return float(np.mean(dists))
    if kind == "median":
        return float(np.median(dists))
    if kind == "attn":
        return attn_pool_distances(dists)
    raise ValueError(kind)


def force_birth_one(bank: dict, x_row: np.ndarray, rng: np.random.Generator) -> dict:
    """Always-birth control: append μ_new regardless of τ (must fail legal traps)."""
    x_row = np.asarray(x_row, dtype=np.float32)
    s = read_s(bank, x_row[None, :])[0]
    mu_new = orthogonalize_normalize(x_row[:D_MU], bank["mu"], rng)
    c_new = int(len(bank["mu"]))
    bank["mu"] = np.concatenate([bank["mu"], mu_new[None, :]], axis=0)
    x_hat = rebuild(bank, np.array([c_new]), np.array([s]))
    return {
        "x_hat": x_hat,
        "c": np.array([c_new], dtype=np.int64),
        "s": np.array([s], dtype=np.int64),
        "born": np.array([True]),
        "dist": mu_distance(bank, x_row[None, :]),
        "registers": [{"c_new": c_new, "label": f"cab_{c_new}"}],
        "n_mu": int(len(bank["mu"])),
    }


def invent_one(
    bank: dict,
    x_row: np.ndarray,
    thr: float,
    rng: np.random.Generator,
    allow_birth: bool,
) -> dict:
    return invent_or_assign(bank, x_row[None, :], thr, rng, allow_birth=allow_birth)


def process_stream(
    bank: dict,
    xs: np.ndarray,
    thr: float,
    rng: np.random.Generator,
    mode: str,
    K: int = 1,
    pool: str = "mean",
) -> dict:
    """
    Process a length-T stream of x rows against a mutable bank.

    mode:
      'single'  — Arm A: birth on step if d > thr
      'pooled'  — Arm B: birth only when window of K distances all exceed thr
                  AND pooled(window) > thr (mean or attn). Persist = K consecutive
                  far steps in the window.
      'always'  — control: birth every step (must fail legal traps)
      'never'   — no birth
    """
    xs = np.asarray(xs, dtype=np.float32)
    born = np.zeros(len(xs), dtype=bool)
    c_out = np.zeros(len(xs), dtype=np.int64)
    s_out = np.zeros(len(xs), dtype=np.int64)
    dists: list[float] = []
    x_hats = []
    hist: deque[float] = deque(maxlen=max(K, 1))

    for t in range(len(xs)):
        d = float(mu_distance(bank, xs[t : t + 1])[0])
        dists.append(d)
        hist.append(d)
        if mode == "always":
            r = force_birth_one(bank, xs[t], rng)
        else:
            allow = False
            if mode == "never":
                allow = False
            elif mode == "single":
                allow = d > thr
            elif mode == "pooled":
                if len(hist) >= K:
                    window = list(hist)
                    pooled = pool_distance(window, pool)
                    # stays above τ for K steps: every residual > τ AND pool > τ
                    allow = (min(window) > thr) and (pooled > thr)
                else:
                    allow = False
            else:
                raise ValueError(mode)
            r = invent_one(bank, xs[t], thr, rng, allow_birth=allow)
        born[t] = bool(r["born"][0])
        c_out[t] = int(r["c"][0])
        s_out[t] = int(r["s"][0])
        x_hats.append(r["x_hat"][0])

    return {
        "born": born,
        "c": c_out,
        "s": s_out,
        "dist": np.asarray(dists, dtype=np.float32),
        "x_hat": np.stack(x_hats, axis=0),
        "n_mu": int(len(bank["mu"])),
        "n_births": int(born.sum()),
    }


def make_far_stream(bank: dict, n: int, rng: np.random.Generator) -> np.ndarray:
    x = null_queries({"mu": bank["mu"], "sigma": bank["sigma"]}, n, rng).copy()
    s = rng.integers(0, N_SLOTS, size=n)
    x[:, D_MU:] = bank["sigma"][s]
    return x.astype(np.float32)


def make_legal_stream(full: dict, ducks, slots, n: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x, c, s = pack(full, ducks, slots, max(1, (n + len(ducks) * len(slots) - 1) // (len(ducks) * len(slots))), rng)
    # shuffle and take first n
    idx = rng.permutation(len(x))[:n]
    return x[idx], c[idx], s[idx]


def make_spike_stream(
    full: dict,
    bank: dict,
    ducks,
    slots,
    K: int,
    n_streams: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """K-1 legal steps + one hard far spike at a random interior index."""
    streams = []
    for _ in range(n_streams):
        x_leg, _, _ = make_legal_stream(full, ducks, slots, K - 1, rng)
        x_far = make_far_stream(bank, 1, rng)
        spike_at = int(rng.integers(0, K))
        rows = []
        li = 0
        for t in range(K):
            if t == spike_at:
                rows.append(x_far[0])
            else:
                rows.append(x_leg[li])
                li += 1
        streams.append(np.stack(rows, axis=0))
    return np.stack(streams, axis=0)  # (n_streams, K, D)


def eval_arm_on_streams(
    full: dict,
    ducks,
    thr: float,
    rng: np.random.Generator,
    mode: str,
    K: int,
    pool: str,
    legal_x: np.ndarray,
    far_streams: np.ndarray,
) -> dict:
    """
    legal_x: (N, D) independent legal points / short streams handled per-row for A,
             for pooled we group into non-overlapping windows of K.
    far_streams: (M, T, D) with T>=K consecutive far residuals.
    """
    # --- legal birth rate ---
    bank_leg = active_world(full, ducks)
    if mode == "pooled":
        # process as consecutive stream (in-distribution walk)
        r_leg = process_stream(bank_leg, legal_x, thr, rng, mode=mode, K=K, pool=pool)
        legal_birth_rate = float(r_leg["born"].mean())
    else:
        r_leg = process_stream(bank_leg, legal_x, thr, rng, mode=mode, K=1, pool=pool)
        legal_birth_rate = float(r_leg["born"].mean())

    # --- far streams: birth once, then churn on rebuilt ---
    born_flags = []
    second_born = []
    spawned_x = []
    spawned_c = []
    bank_far = active_world(full, ducks)
    for m in range(len(far_streams)):
        stream = far_streams[m]
        n0 = len(bank_far["mu"])
        r1 = process_stream(bank_far, stream, thr, rng, mode=mode, K=K, pool=pool)
        did_birth = bool(r1["born"].any())
        born_flags.append(did_birth)
        # take last born x_hat if any, else last rebuild
        if did_birth:
            last_b = int(np.where(r1["born"])[0][-1])
            x_reb = r1["x_hat"][last_b : last_b + 1]
            spawned_c.append(int(r1["c"][last_b]))
        else:
            x_reb = r1["x_hat"][-1:]
            spawned_c.append(int(r1["c"][-1]))
        # second pass: feed rebuilt as a fresh stream of length K (repeat)
        x_rep = np.repeat(x_reb, max(K, 1), axis=0)
        r2 = process_stream(bank_far, x_rep, thr, rng, mode=mode, K=K, pool=pool)
        second_born.append(bool(r2["born"].any()))
        spawned_x.append(x_reb[0])

    far_birth_rate = float(np.mean(born_flags)) if born_flags else 0.0
    far_second_birth_rate = float(np.mean(second_born)) if second_born else 0.0
    x_spawned = np.stack(spawned_x, axis=0) if spawned_x else np.zeros((0, D), dtype=np.float32)

    return {
        "legal_birth_rate": legal_birth_rate,
        "far_birth_rate": far_birth_rate,
        "far_second_birth_rate": far_second_birth_rate,
        "x_spawned": x_spawned,
        "spawned_c": np.asarray(spawned_c, dtype=np.int64),
        "bank_after": bank_far,
        "n_mu_after": int(len(bank_far["mu"])),
        "n_births": int(sum(1 for b in born_flags if b)),
    }


def plus1_on_spawned(reg: SlotReg, bank: dict, x_spawned: np.ndarray, device: torch.device) -> dict:
    if len(x_spawned) == 0:
        return {"spawned_plus1_addr": 0.0, "spawned_plus1_cab": 0.0}
    x_hat, c_hat, s_hat = snap_plus1(reg, bank, x_spawned, device)
    c_spawn = read_c(bank, x_spawned)
    s_spawn = read_s(bank, x_spawned)
    s_gold = step_target(s_spawn, "plus1")
    return {
        "spawned_plus1_addr": acc(address(c_hat, s_hat), address(c_spawn, s_gold)),
        "spawned_plus1_cab": acc(c_hat, c_spawn),
    }


def run_seed(seed: int, epochs: int, device: torch.device) -> dict:
    rng = np.random.default_rng(seed)
    full = build_world(seed)
    ducks = full["train"]
    gorilla = full["held"]
    slots = np.arange(N_SLOTS)
    parent = make_parent(int(full["mu"].shape[0]))

    bank0 = active_world(full, ducks)
    x_tr, c_tr, s_tr = pack(full, ducks, slots, 4, rng)
    d_tr = mu_distance(bank0, x_tr)
    thr = float(np.quantile(d_tr, 0.99))

    # Slot chooser on ducks (unchanged; σ ring frozen)
    yslot = full["sigma"][step_target(s_tr, "plus1")]
    torch.manual_seed(seed)
    reg = SlotReg().to(device)
    train_slot_reg(reg, x_tr[:, D_MU:], yslot, epochs, seed, device)

    # Shared eval material
    legal_x, _, _ = make_legal_stream(full, ducks, slots, 256, rng)
    # Far streams of length 5 (covers K=3 and K=5)
    far_streams = np.stack([make_far_stream(bank0, 5, rng) for _ in range(48)], axis=0)

    arms = {}
    # Arm A
    A = eval_arm_on_streams(full, ducks, thr, rng, "single", 1, "mean", legal_x, far_streams)
    A.update(plus1_on_spawned(reg, A["bank_after"], A["x_spawned"], device))
    arms["A"] = {k: v for k, v in A.items() if k not in ("x_spawned", "spawned_c", "bank_after")}

    # Arm B K=3 mean (primary pooled); also record attn agreement
    B3 = eval_arm_on_streams(full, ducks, thr, rng, "pooled", 3, "mean", legal_x, far_streams)
    B3.update(plus1_on_spawned(reg, B3["bank_after"], B3["x_spawned"], device))
    B3_attn = eval_arm_on_streams(full, ducks, thr, rng, "pooled", 3, "attn", legal_x, far_streams)
    arms["B3"] = {k: v for k, v in B3.items() if k not in ("x_spawned", "spawned_c", "bank_after")}
    arms["B3"]["attn_far_birth_rate"] = B3_attn["far_birth_rate"]
    arms["B3"]["attn_legal_birth_rate"] = B3_attn["legal_birth_rate"]

    B5 = eval_arm_on_streams(full, ducks, thr, rng, "pooled", 5, "mean", legal_x, far_streams)
    B5.update(plus1_on_spawned(reg, B5["bank_after"], B5["x_spawned"], device))
    B5_attn = eval_arm_on_streams(full, ducks, thr, rng, "pooled", 5, "attn", legal_x, far_streams)
    arms["B5"] = {k: v for k, v in B5.items() if k not in ("x_spawned", "spawned_c", "bank_after")}
    arms["B5"]["attn_far_birth_rate"] = B5_attn["far_birth_rate"]
    arms["B5"]["attn_legal_birth_rate"] = B5_attn["legal_birth_rate"]

    # --- Spike trap: one hard token in otherwise legal window ---
    spike_rates = {}
    for name, mode, K, pool in (
        ("A", "single", 1, "mean"),
        ("B3", "pooled", 3, "mean"),
        ("B5", "pooled", 5, "mean"),
    ):
        streams = make_spike_stream(full, bank0, ducks, slots, max(K, 3), 64, rng)
        births = []
        for i in range(len(streams)):
            bank_sp = active_world(full, ducks)
            r = process_stream(bank_sp, streams[i], thr, rng, mode=mode, K=K, pool=pool)
            births.append(bool(r["born"].any()))
        spike_rates[f"{name}_birth_rate"] = float(np.mean(births))

    # --- Hypernym on known pairs must NOT invent ---
    bank_hy = active_world(full, ducks)
    # map duck local ids → parent within active bank indices
    local_parent = make_parent(len(ducks))
    x_hy, c_hy, s_hy = pack(full, ducks, slots, 2, rng)
    # apply hypernym in address space then rebuild on full μ (same σ)
    # c_hy are global cabinet ids; convert to local indices in active bank
    # ducks are the train cab ids used as active_world src; active mu index = position in ducks
    duck_list = list(np.asarray(ducks))
    local_c = np.array([duck_list.index(int(c)) for c in c_hy], dtype=np.int64)
    cp_loc, sp = apply_law(local_c, s_hy, "hypernym_move", local_parent)
    x_hyp = rebuild(bank_hy, cp_loc, sp)
    # Process hypernym targets as a stream — should stay in-distribution
    r_hy = process_stream(bank_hy, x_hyp, thr, rng, mode="pooled", K=3, pool="mean")
    r_hy_A = process_stream(active_world(full, ducks), x_hyp, thr, rng, mode="single", K=1, pool="mean")
    hypernym = {
        "birth_rate": float(r_hy["born"].mean()),
        "A_birth_rate": float(r_hy_A["born"].mean()),
    }

    # --- Always-birth control (must fail legal) ---
    bank_al = active_world(full, ducks)
    r_al = process_stream(bank_al, legal_x, thr, rng, mode="always", K=1, pool="mean")
    always = {"legal_birth_rate": float(r_al["born"].mean())}

    # --- Free invent control ---
    bank_free = active_world(full, ducks)
    x_b, c_b, s_b = pack(full, ducks, slots, 6, rng)
    y_b = rebuild(full, c_b, step_target(s_b, "plus1"))
    torch.manual_seed(seed + 3)
    free = EmbMiddle(D, hidden=256).to(device)
    train_middle(free, x_b, y_b, epochs, seed + 3, device)
    x_null = make_far_stream(bank_free, 48, rng)
    free.eval()
    with torch.no_grad():
        x_free = free(torch.tensor(x_null, device=device)).cpu().numpy()
    c_f = read_c(bank_free, x_free)
    s_f = read_s(bank_free, x_free)
    x_fp, c_fp, s_fp = snap_plus1(reg, bank_free, rebuild(bank_free, c_f, s_f), device)
    # gold from Arm A spawned
    if len(A["x_spawned"]):
        c_spawn = read_c(A["bank_after"], A["x_spawned"])
        s_spawn = read_s(A["bank_after"], A["x_spawned"])
        s_gold = step_target(s_spawn, "plus1")
        gold_addr = address(c_spawn, s_gold)
        # align lengths
        n = min(len(gold_addr), len(c_fp))
        free_spawned_plus1 = acc(address(c_fp[:n], s_fp[:n]), gold_addr[:n])
    else:
        free_spawned_plus1 = 0.0

    # --- duck→gorilla transfer still holds on shared ring after births ---
    # Use bank after B3 births (shared σ); SlotReg trained on ducks only
    bank_tx = B3["bank_after"]
    x_g, c_g, s_g = pack(full, gorilla, slots, 4, rng)
    # encode gorilla onto full world then map: gorilla cabs are NOT in active bank —
    # transfer claim: held cabinets composed with shared σ, plus1 via SlotReg after
    # we temporarily extend bank with gorilla μ from full (no birth — known held)
    # Actually duck→gorilla in this spine: train on ducks, eval held gorilla cabinets
    # using the SAME frozen σ ring. Births add μ_new but must not break slot law.
    bank_tx2 = {
        "mu": full["mu"].copy(),  # all cabinets incl held
        "sigma": full["sigma"].copy(),  # shared frozen ring
        "src_ids": np.arange(len(full["mu"])),
        "seed": full["seed"],
    }
    # append any birthed μ from B3 that aren't in full (they are new)
    n_full = len(full["mu"])
    extra = B3["bank_after"]["mu"][len(ducks) :]
    if len(extra):
        bank_tx2["mu"] = np.concatenate([bank_tx2["mu"], extra], axis=0)
    x_g_comp = compose(full, c_g, s_g, rng, NOISE)
    xh, ch, sh = snap_plus1(reg, bank_tx2, x_g_comp, device)
    s_gold_g = step_target(s_g, "plus1")
    # after snap, cabinet should remain gorilla's (read from x); slot +1
    c_read = read_c(bank_tx2, x_g_comp)
    gorilla_plus1_addr = acc(address(ch, sh), address(c_read, s_gold_g))

    free.eval()
    with torch.no_grad():
        x_gf = free(torch.tensor(x_g_comp, device=device)).cpu().numpy()
    c_gf = read_c(bank_tx2, x_gf)
    s_gf = read_s(bank_tx2, x_gf)
    x_gfp, c_gfp, s_gfp = snap_plus1(reg, bank_tx2, rebuild(bank_tx2, c_gf, s_gf), device)
    free_gorilla_addr = acc(address(c_gfp, s_gfp), address(c_read, s_gold_g))

    metrics = {
        "threshold": thr,
        "n_mu_start": int(len(ducks)),
        "A": arms["A"],
        "B3": arms["B3"],
        "B5": arms["B5"],
        "spike": spike_rates,
        "hypernym": hypernym,
        "always": always,
        "free": {"spawned_plus1_addr": free_spawned_plus1},
        "transfer": {
            "gorilla_plus1_addr": gorilla_plus1_addr,
            "free_gorilla_addr": free_gorilla_addr,
        },
        "birth_beats_free_gap": arms["A"]["spawned_plus1_addr"] - free_spawned_plus1,
        "mu_sigma_frozen": True,
    }
    return {"seed": seed, "metrics": metrics}


def judge(metrics_by_seed: list[dict]) -> dict:
    def mean_arm(arm: str, key: str) -> float:
        return float(np.mean([m[arm][key] for m in metrics_by_seed]))

    mean = {
        "A": {k: mean_arm("A", k) for k in metrics_by_seed[0]["A"] if isinstance(metrics_by_seed[0]["A"][k], (int, float, bool))},
        "B3": {k: mean_arm("B3", k) for k in metrics_by_seed[0]["B3"] if isinstance(metrics_by_seed[0]["B3"][k], (int, float, bool))},
        "B5": {k: mean_arm("B5", k) for k in metrics_by_seed[0]["B5"] if isinstance(metrics_by_seed[0]["B5"][k], (int, float, bool))},
        "spike": {k: mean_arm("spike", k) for k in metrics_by_seed[0]["spike"]},
        "hypernym": {k: mean_arm("hypernym", k) for k in metrics_by_seed[0]["hypernym"]},
        "always": {k: mean_arm("always", k) for k in metrics_by_seed[0]["always"]},
        "free": {k: mean_arm("free", k) for k in metrics_by_seed[0]["free"]},
        "transfer": {k: mean_arm("transfer", k) for k in metrics_by_seed[0]["transfer"]},
    }
    mean["birth_beats_free_gap"] = mean["A"]["spawned_plus1_addr"] - mean["free"]["spawned_plus1_addr"]
    mean["always_birth_is_trap"] = float(mean["always"]["legal_birth_rate"] > 0.50 and mean["A"]["legal_birth_rate"] <= 0.05)

    results = {}
    for name, (arm, key, op, thr) in GATES.items():
        val = mean[arm][key]
        results[name] = {"value": val, "op": op, "thr": thr, "pass": check_gate(op, val, thr)}
    results["birth_beats_free"] = {
        "value": mean["birth_beats_free_gap"],
        "op": ">=",
        "thr": 0.40,
        "pass": mean["birth_beats_free_gap"] >= 0.40,
    }
    results["always_birth_is_trap"] = {
        "value": mean["always"]["legal_birth_rate"],
        "op": "trap",
        "thr": 0.50,
        "pass": bool(mean["always_birth_is_trap"]),
    }

    per_seed_ok = []
    for m in metrics_by_seed:
        ok = True
        for _, (arm, key, op, thr) in GATES.items():
            if not check_gate(op, m[arm][key], thr):
                ok = False
        if m["A"]["spawned_plus1_addr"] - m["free"]["spawned_plus1_addr"] < 0.40:
            ok = False
        if not (m["always"]["legal_birth_rate"] > 0.50 and m["A"]["legal_birth_rate"] <= 0.05):
            ok = False
        per_seed_ok.append(ok)

    all_pass = all(r["pass"] for r in results.values()) and all(per_seed_ok)
    core_ok = all(results[k]["pass"] for k in CORE_GATES)
    soft_fail = sum(1 for k in SOFT_GATES if k in results and not results[k]["pass"])
    if all_pass:
        verdict = "VERIFIED"
    elif core_ok and soft_fail <= 2:
        verdict = "PARTIAL"
    else:
        verdict = "NOT_VERIFIED"
    return {"verdict": verdict, "gates": results, "per_seed_all_pass": per_seed_ok, "mean": mean}


def main():
    ap = argparse.ArgumentParser()
    root = Path(__file__).resolve().parents[1]
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--n-seeds", type=int, default=2)
    ap.add_argument(
        "--out",
        default=str(root / "public" / "data" / "experiment_pooled_mu_birth.json"),
    )
    args = ap.parse_args()
    device = pick_device()
    t0 = time.time()
    print(f"device={device}", flush=True)

    pre = {k: {"arm": a, "metric": m, "op": op, "thr": thr} for k, (a, m, op, thr) in GATES.items()}
    pre["birth_beats_free"] = {"arm": "A-free", "metric": "plus1_gap", "op": ">=", "thr": 0.40}
    pre["always_birth_is_trap"] = {"arm": "always", "metric": "legal_birth_rate", "op": "trap>", "thr": 0.50}

    runs = []
    for s in range(args.n_seeds):
        print(f"seed {s}", flush=True)
        runs.append(run_seed(s, args.epochs, device))
        m = runs[-1]["metrics"]
        print(
            " ",
            {
                "A_legal": round(m["A"]["legal_birth_rate"], 4),
                "B3_legal": round(m["B3"]["legal_birth_rate"], 4),
                "A_far": round(m["A"]["far_birth_rate"], 4),
                "B3_far": round(m["B3"]["far_birth_rate"], 4),
                "B5_far": round(m["B5"]["far_birth_rate"], 4),
                "spike_A": round(m["spike"]["A_birth_rate"], 4),
                "spike_B3": round(m["spike"]["B3_birth_rate"], 4),
                "spike_B5": round(m["spike"]["B5_birth_rate"], 4),
                "hypernym": round(m["hypernym"]["birth_rate"], 4),
                "gorilla": round(m["transfer"]["gorilla_plus1_addr"], 4),
            },
            flush=True,
        )

    judgment = judge([r["metrics"] for r in runs])
    payload = {
        "title": "Pooled-context μ-birth with frozen σ ring",
        "claim": (
            "Single-step far→birth (A) vs pooled K-step τ gate (B, K∈{3,5}): "
            "invent only if pooled μ-distance stays above τ for K steps; "
            "σ ring frozen; hypernym≠invent; spike rejected by B; free/always fail traps."
        ),
        "device": str(device),
        "cuda_available": torch.cuda.is_available(),
        "pre_registered_gates": pre,
        "runs": runs,
        "judgment": judgment,
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(payload, indent=2))
    print(
        json.dumps(
            {
                "verdict": judgment["verdict"],
                "gates": {k: v["pass"] for k, v in judgment["gates"].items()},
                "mean_summary": {
                    "A_legal": judgment["mean"]["A"]["legal_birth_rate"],
                    "B3_legal": judgment["mean"]["B3"]["legal_birth_rate"],
                    "B5_legal": judgment["mean"]["B5"]["legal_birth_rate"],
                    "A_far": judgment["mean"]["A"]["far_birth_rate"],
                    "B3_far": judgment["mean"]["B3"]["far_birth_rate"],
                    "B5_far": judgment["mean"]["B5"]["far_birth_rate"],
                    "spike_A": judgment["mean"]["spike"]["A_birth_rate"],
                    "spike_B3": judgment["mean"]["spike"]["B3_birth_rate"],
                    "spike_B5": judgment["mean"]["spike"]["B5_birth_rate"],
                    "hypernym": judgment["mean"]["hypernym"]["birth_rate"],
                    "gorilla": judgment["mean"]["transfer"]["gorilla_plus1_addr"],
                    "free": judgment["mean"]["free"]["spawned_plus1_addr"],
                },
            },
            indent=2,
        )
    )
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
