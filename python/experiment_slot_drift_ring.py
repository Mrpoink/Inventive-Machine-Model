#!/usr/bin/env python3
"""
Frozen shared-σ ring vs slot drift.

Claim
  Slot drift is controlled by ONE shared frozen σ ring, not by pooled μ-birth.
  There is NOT one σ bank per cabinet. Pooled μ-birth alone cannot rescue
  slot drift under thawed / per-cabinet σ.

Arms
  A: shared frozen {σ_s}; μ-birth allowed (single-step); laws + rebuild
  B: per-cabinet σ (private ring per cab; SlotReg still shared-ring trained)
  C: pooled K=3 μ-birth with thawed/noisy σ (pool must not rescue slots)

PRE-REGISTERED GATES (do not edit after first run)
  A_spawned_plus1_addr          >= 0.95
  A_spawned_plus1_cab           >= 0.95
  A_gorilla_plus1               >= 0.95
  A_sigma_cos_to_init           >= 0.99
  A_sigma_n_unchanged           == True   (n_sigma stays N_SLOTS)
  A_legal_sigma_invent_rate     <= 0.05
  B_gorilla_plus1               <= 0.50   # cross-cab transfer dies
  B_sigma_mean_cos_vs_shared    <= 0.85   # private rings drift from shared
  C_gorilla_plus1               <= 0.70   # thawed σ breaks transfer
  C_sigma_cos_to_init           <= 0.95   # thawed drifts
  pool_does_not_rescue          C_gorilla_plus1 <= A_gorilla_plus1 - 0.20
  B_worse_than_A_slots          B_gorilla_plus1 <= A_gorilla_plus1 - 0.40

Verdict
  VERIFIED  — all gates on every seed
  PARTIAL   — A freeze + B fails-transfer + pool-not-rescue pass; ≤2 soft fails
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

from experiment_amend_suite import mu_distance
from experiment_cabinet_nplus1_birth import (
    active_world,
    orthogonalize_normalize,
    pack,
    snap_plus1,
)
from experiment_pooled_mu_birth import (
    make_far_stream,
    make_legal_stream,
    plus1_on_spawned,
    pool_distance,
    process_stream,
)
from experiment_slot_spine import (
    D_MU,
    D_SLOT,
    N_SLOTS,
    NOISE,
    SlotReg,
    address,
    build_world,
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
    "A_spawned_plus1_addr": ("A", "spawned_plus1_addr", ">=", 0.95),
    "A_spawned_plus1_cab": ("A", "spawned_plus1_cab", ">=", 0.95),
    "A_gorilla_plus1": ("A", "gorilla_plus1", ">=", 0.95),
    "A_sigma_cos_to_init": ("A", "sigma_cos_to_init", ">=", 0.99),
    "A_sigma_n_unchanged": ("A", "sigma_n_unchanged", ">=", 1.0),
    "A_legal_sigma_invent_rate": ("A", "legal_sigma_invent_rate", "<=", 0.05),
    "B_gorilla_plus1": ("B", "gorilla_plus1", "<=", 0.50),
    "B_sigma_mean_cos_vs_shared": ("B", "sigma_mean_cos_vs_shared", "<=", 0.85),
    "C_gorilla_plus1": ("C", "gorilla_plus1", "<=", 0.70),
    "C_sigma_cos_to_init": ("C", "sigma_cos_to_init", "<=", 0.95),
}

CORE_GATES = [
    "A_spawned_plus1_addr",
    "A_spawned_plus1_cab",
    "A_gorilla_plus1",
    "A_sigma_cos_to_init",
    "A_sigma_n_unchanged",
    "A_legal_sigma_invent_rate",
    "B_gorilla_plus1",
    "pool_does_not_rescue",
    "B_worse_than_A_slots",
]

SOFT_GATES = [
    "B_sigma_mean_cos_vs_shared",
    "C_gorilla_plus1",
    "C_sigma_cos_to_init",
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


def row_cos(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    num = (a * b).sum(axis=-1)
    den = (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1)) + 1e-12
    return (num / den).astype(np.float64)


def sigma_cos_to_init(sigma: np.ndarray, sigma0: np.ndarray) -> float:
    return float(row_cos(sigma, sigma0).mean())


def thaw_sigma(sigma: np.ndarray, rng: np.random.Generator, noise: float = 0.25) -> np.ndarray:
    """Thaw: add noise and re-normalize rows — drifts the shared ring."""
    out = sigma.astype(np.float64) + rng.normal(0, noise, size=sigma.shape)
    n = np.linalg.norm(out, axis=-1, keepdims=True) + 1e-12
    # preserve SLOT_SCALE-ish magnitude of original
    scale = np.linalg.norm(sigma, axis=-1, keepdims=True) + 1e-12
    return (out / n * scale).astype(np.float32)


def make_per_cab_sigma(
    shared: np.ndarray,
    n_cab: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """
    One private σ ring per cabinet: random slot permutation + small rotation
    in the 2D plane used by the lattice. Slot ids no longer align across cabs.
    """
    rings = np.zeros((n_cab, N_SLOTS, D_SLOT), dtype=np.float32)
    for c in range(n_cab):
        perm = rng.permutation(N_SLOTS)
        ring = shared[perm].copy()
        # 2D plane rotation of dims 0,1
        ang = float(rng.uniform(0.4, 2.8))
        ca, sa = np.cos(ang), np.sin(ang)
        xy = ring[:, :2].copy()
        ring[:, 0] = ca * xy[:, 0] - sa * xy[:, 1]
        ring[:, 1] = sa * xy[:, 0] + ca * xy[:, 1]
        # optional extra dim jitter so rings aren't congruent under global rot
        if D_SLOT > 2:
            ring[:, 2:] = ring[:, 2:] + rng.normal(0, 0.05, size=ring[:, 2:].shape).astype(np.float32)
        rings[c] = ring
    return rings


def compose_per_cab(
    mu: np.ndarray,
    sigma_per_cab: np.ndarray,
    c: np.ndarray,
    s: np.ndarray,
    rng: np.random.Generator,
    noise: float,
) -> np.ndarray:
    c = np.asarray(c, dtype=np.int64)
    s = np.asarray(s, dtype=np.int64)
    x = np.concatenate((mu[c], sigma_per_cab[c, s]), axis=-1).astype(np.float32)
    if noise > 0:
        x = x + rng.normal(0, noise, size=x.shape).astype(np.float32)
    return x


def rebuild_per_cab(mu: np.ndarray, sigma_per_cab: np.ndarray, c: np.ndarray, s: np.ndarray) -> np.ndarray:
    c = np.asarray(c, dtype=np.int64)
    s = np.asarray(s, dtype=np.int64)
    return np.concatenate((mu[c], sigma_per_cab[c, s]), axis=-1).astype(np.float32)


@torch.no_grad()
def snap_plus1_per_cab(
    reg: SlotReg,
    mu: np.ndarray,
    sigma_per_cab: np.ndarray,
    x: np.ndarray,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    SlotReg (trained on shared ring) predicts next slot vector; snap to each
    cabinet's private ring. Tests whether private σ banks break transfer.
    """
    reg.eval()
    slot = torch.tensor(x[:, D_MU:], device=device)
    hat = reg(slot).cpu().numpy()
    c = nearest(x[:, :D_MU], mu)
    s_next = np.zeros(len(x), dtype=np.int64)
    for i in range(len(x)):
        s_next[i] = int(nearest(hat[i : i + 1], sigma_per_cab[c[i]])[0])
    x_hat = rebuild_per_cab(mu, sigma_per_cab, c, s_next)
    return x_hat, c, s_next


def invent_mu_thaw_sigma(
    bank: dict,
    x: np.ndarray,
    thr: float,
    rng: np.random.Generator,
    allow_birth: bool,
    thaw_on_birth: bool,
) -> dict:
    """Like invent_or_assign, but optionally thaws σ whenever a μ is born."""
    x = np.asarray(x, dtype=np.float32)
    d = mu_distance(bank, x)
    nearest_c = nearest(x[:, :D_MU], bank["mu"])
    s = read_s(bank, x)
    c_out = nearest_c.copy()
    born = np.zeros(len(x), dtype=bool)
    sigma_invented = np.zeros(len(x), dtype=bool)

    for i in range(len(x)):
        if (not allow_birth) or d[i] <= thr:
            c_out[i] = int(nearest_c[i])
            continue
        mu_new = orthogonalize_normalize(x[i, :D_MU], bank["mu"], rng)
        c_new = int(len(bank["mu"]))
        bank["mu"] = np.concatenate([bank["mu"], mu_new[None, :]], axis=0)
        c_out[i] = c_new
        born[i] = True
        if thaw_on_birth:
            bank["sigma"] = thaw_sigma(bank["sigma"], rng, noise=0.20)
            sigma_invented[i] = True

    x_hat = rebuild(bank, c_out, s)
    return {
        "x_hat": x_hat,
        "c": c_out,
        "s": s,
        "born": born,
        "sigma_invented": sigma_invented,
        "dist": d,
        "n_mu": int(len(bank["mu"])),
        "n_sigma": int(len(bank["sigma"])),
    }


def process_stream_thaw(
    bank: dict,
    xs: np.ndarray,
    thr: float,
    rng: np.random.Generator,
    mode: str,
    K: int = 1,
    pool: str = "mean",
    thaw_on_birth: bool = False,
) -> dict:
    """Stream processor with optional σ thaw on μ-birth (Arm C)."""
    xs = np.asarray(xs, dtype=np.float32)
    born = np.zeros(len(xs), dtype=bool)
    sigma_inv = np.zeros(len(xs), dtype=bool)
    c_out = np.zeros(len(xs), dtype=np.int64)
    s_out = np.zeros(len(xs), dtype=np.int64)
    x_hats = []
    hist: deque[float] = deque(maxlen=max(K, 1))

    for t in range(len(xs)):
        d = float(mu_distance(bank, xs[t : t + 1])[0])
        hist.append(d)
        allow = False
        if mode == "single":
            allow = d > thr
        elif mode == "pooled":
            if len(hist) >= K:
                window = list(hist)
                pooled = pool_distance(window, pool)
                allow = (min(window) > thr) and (pooled > thr)
            else:
                allow = False
        else:
            raise ValueError(mode)
        r = invent_mu_thaw_sigma(bank, xs[t : t + 1], thr, rng, allow, thaw_on_birth)
        born[t] = bool(r["born"][0])
        sigma_inv[t] = bool(r["sigma_invented"][0])
        c_out[t] = int(r["c"][0])
        s_out[t] = int(r["s"][0])
        x_hats.append(r["x_hat"][0])

    return {
        "born": born,
        "sigma_invented": sigma_inv,
        "c": c_out,
        "s": s_out,
        "x_hat": np.stack(x_hats, axis=0),
        "n_mu": int(len(bank["mu"])),
        "n_sigma": int(len(bank["sigma"])),
        "n_births": int(born.sum()),
    }


def gorilla_plus1_shared(
    reg: SlotReg,
    full: dict,
    bank_after: dict,
    ducks,
    gorilla,
    rng: np.random.Generator,
    device: torch.device,
) -> float:
    bank_tx = {
        "mu": full["mu"].copy(),
        "sigma": bank_after["sigma"].copy(),
        "src_ids": np.arange(len(full["mu"])),
        "seed": full["seed"],
    }
    extra = bank_after["mu"][len(ducks) :]
    if len(extra):
        bank_tx["mu"] = np.concatenate([bank_tx["mu"], extra], axis=0)
    slots = np.arange(N_SLOTS)
    x_g, c_g, s_g = pack(full, gorilla, slots, 4, rng)
    # Recompose with the arm's σ (may be thawed)
    x_g = np.concatenate((full["mu"][c_g], bank_tx["sigma"][s_g]), axis=-1).astype(np.float32)
    x_g = x_g + rng.normal(0, NOISE, size=x_g.shape).astype(np.float32)
    _, ch, sh = snap_plus1(reg, bank_tx, x_g, device)
    s_gold = step_target(s_g, "plus1")
    c_read = read_c(bank_tx, x_g)
    return acc(address(ch, sh), address(c_read, s_gold))


def gorilla_plus1_per_cab(
    reg: SlotReg,
    full: dict,
    sigma_per_cab: np.ndarray,
    gorilla,
    rng: np.random.Generator,
    device: torch.device,
) -> float:
    slots = np.arange(N_SLOTS)
    c_g = np.repeat(np.asarray(gorilla), len(slots) * 4).astype(np.int64)
    s_g = np.tile(np.repeat(slots, 4), len(gorilla)).astype(np.int64)
    x_g = compose_per_cab(full["mu"], sigma_per_cab, c_g, s_g, rng, NOISE)
    _, ch, sh = snap_plus1_per_cab(reg, full["mu"], sigma_per_cab, x_g, device)
    s_gold = step_target(s_g, "plus1")
    c_read = nearest(x_g[:, :D_MU], full["mu"])
    return acc(address(ch, sh), address(c_read, s_gold))


def run_seed(seed: int, epochs: int, device: torch.device) -> dict:
    rng = np.random.default_rng(seed)
    full = build_world(seed)
    ducks = full["train"]
    gorilla = full["held"]
    slots = np.arange(N_SLOTS)
    sigma0 = full["sigma"].copy()

    bank0 = active_world(full, ducks)
    x_tr, c_tr, s_tr = pack(full, ducks, slots, 4, rng)
    d_tr = mu_distance(bank0, x_tr)
    thr = float(np.quantile(d_tr, 0.99))

    # SlotReg on shared frozen ring (ducks)
    yslot = full["sigma"][step_target(s_tr, "plus1")]
    torch.manual_seed(seed)
    reg = SlotReg().to(device)
    train_slot_reg(reg, x_tr[:, D_MU:], yslot, epochs, seed, device)

    legal_x, _, _ = make_legal_stream(full, ducks, slots, 256, rng)
    far_streams = np.stack([make_far_stream(bank0, 5, rng) for _ in range(48)], axis=0)

    # -------------------------------------------------------------------------
    # Arm A: shared frozen σ + single-step μ-birth
    # -------------------------------------------------------------------------
    bank_A = active_world(full, ducks)
    sigma_A0 = bank_A["sigma"].copy()
    n_sigma_A0 = len(bank_A["sigma"])
    # legal: must not invent σ (σ bank immutable under A)
    r_leg_A = process_stream(bank_A, legal_x, thr, rng, mode="single", K=1, pool="mean")
    # reset bank for far births (legal pass already proved no birth→no σ invent)
    bank_A = active_world(full, ducks)
    spawned_x = []
    spawned_c = []
    for m in range(len(far_streams)):
        stream = far_streams[m]
        r1 = process_stream(bank_A, stream, thr, rng, mode="single", K=1, pool="mean")
        if r1["born"].any():
            last_b = int(np.where(r1["born"])[0][-1])
            spawned_x.append(r1["x_hat"][last_b])
            spawned_c.append(int(r1["c"][last_b]))
        else:
            spawned_x.append(r1["x_hat"][-1])
            spawned_c.append(int(r1["c"][-1]))
    x_spawn_A = np.stack(spawned_x, axis=0)
    plus_A = plus1_on_spawned(reg, bank_A, x_spawn_A, device)
    gorilla_A = gorilla_plus1_shared(reg, full, bank_A, ducks, gorilla, rng, device)
    # legal σ invent: under A, σ never grows / never changes — rate = 0 by construction
    # also check: after legal stream, σ identical
    bank_leg_check = active_world(full, ducks)
    _ = process_stream(bank_leg_check, legal_x, thr, rng, mode="single", K=1, pool="mean")
    legal_sigma_changed = not np.allclose(bank_leg_check["sigma"], sigma_A0)
    # if any legal birth happened, still σ unchanged (μ-only invent)
    A = {
        "spawned_plus1_addr": plus_A["spawned_plus1_addr"],
        "spawned_plus1_cab": plus_A["spawned_plus1_cab"],
        "gorilla_plus1": gorilla_A,
        "sigma_cos_to_init": sigma_cos_to_init(bank_A["sigma"], sigma0),
        "sigma_n_unchanged": float(len(bank_A["sigma"]) == n_sigma_A0 and len(bank_A["sigma"]) == N_SLOTS),
        "legal_sigma_invent_rate": float(legal_sigma_changed),  # 0.0 or 1.0; gate ≤0.05
        "legal_birth_rate": float(r_leg_A["born"].mean()),
        "n_mu_after": int(len(bank_A["mu"])),
        "n_sigma_after": int(len(bank_A["sigma"])),
    }

    # -------------------------------------------------------------------------
    # Arm B: per-cabinet σ (private rings) — μ-birth still allowed on shared API
    #         but eval uses private rings → expect transfer death
    # -------------------------------------------------------------------------
    n_all = int(full["mu"].shape[0])
    sigma_pc = make_per_cab_sigma(sigma0, n_all, rng)
    # μ-birth on shared frozen σ bank (same as A) — births themselves OK; do not
    # require private rings for spawned cabs (gorilla/duck eval uses full μ ids).
    bank_B_mu = active_world(full, ducks)
    for m in range(min(16, len(far_streams))):
        _ = process_stream(bank_B_mu, far_streams[m], thr, rng, mode="single", K=1, pool="mean")
    n_mu_B = len(bank_B_mu["mu"])
    # mean cos of private rings vs shared (ducks + held)
    cos_vs = []
    for c in list(ducks) + list(gorilla):
        cos_vs.append(float(row_cos(sigma_pc[int(c)], sigma0).mean()))
    gorilla_B = gorilla_plus1_per_cab(reg, full, sigma_pc, gorilla, rng, device)
    # Evaluate plus1 on duck cabinets under private rings (cross-slot alignment break)
    c_duck = np.repeat(np.asarray(ducks[:8]), N_SLOTS).astype(np.int64)
    s_duck = np.tile(np.arange(N_SLOTS), 8).astype(np.int64)
    x_duck_pc = compose_per_cab(full["mu"], sigma_pc, c_duck, s_duck, rng, NOISE)
    _, c_hat_B, s_hat_B = snap_plus1_per_cab(reg, full["mu"], sigma_pc, x_duck_pc, device)
    s_gold_d = step_target(s_duck, "plus1")
    duck_plus1_B = acc(address(c_hat_B, s_hat_B), address(c_duck, s_gold_d))

    B = {
        "gorilla_plus1": gorilla_B,
        "duck_plus1": duck_plus1_B,
        "sigma_mean_cos_vs_shared": float(np.mean(cos_vs)),
        "n_mu_after": n_mu_B,
        "n_sigma_rings": int(n_all),
    }

    # -------------------------------------------------------------------------
    # Arm C: pooled K=3 μ-birth + thaw σ on each birth — pool must not rescue
    # -------------------------------------------------------------------------
    bank_C = active_world(full, ducks)
    for m in range(len(far_streams)):
        _ = process_stream_thaw(
            bank_C, far_streams[m], thr, rng, mode="pooled", K=3, pool="mean", thaw_on_birth=True
        )
    gorilla_C = gorilla_plus1_shared(reg, full, bank_C, ducks, gorilla, rng, device)
    # also: legal stream under C should not invent σ if no birth
    bank_C_leg = active_world(full, ducks)
    r_leg_C = process_stream_thaw(
        bank_C_leg, legal_x, thr, rng, mode="pooled", K=3, pool="mean", thaw_on_birth=True
    )
    C = {
        "gorilla_plus1": gorilla_C,
        "sigma_cos_to_init": sigma_cos_to_init(bank_C["sigma"], sigma0),
        "legal_birth_rate": float(r_leg_C["born"].mean()),
        "legal_sigma_invent_rate": float(r_leg_C["sigma_invented"].mean()),
        "n_mu_after": int(len(bank_C["mu"])),
        "n_sigma_after": int(len(bank_C["sigma"])),
        "far_births": int(len(bank_C["mu"]) - len(ducks)),
    }

    metrics = {
        "threshold": thr,
        "n_mu_start": int(len(ducks)),
        "A": A,
        "B": B,
        "C": C,
        "pool_does_not_rescue_gap": A["gorilla_plus1"] - C["gorilla_plus1"],
        "B_worse_than_A_gap": A["gorilla_plus1"] - B["gorilla_plus1"],
    }
    return {"seed": seed, "metrics": metrics}


def judge(metrics_by_seed: list[dict]) -> dict:
    def mean_arm(arm: str, key: str) -> float:
        return float(np.mean([m[arm][key] for m in metrics_by_seed]))

    mean = {
        "A": {k: mean_arm("A", k) for k in metrics_by_seed[0]["A"]},
        "B": {k: mean_arm("B", k) for k in metrics_by_seed[0]["B"]},
        "C": {k: mean_arm("C", k) for k in metrics_by_seed[0]["C"]},
    }
    mean["pool_does_not_rescue_gap"] = mean["A"]["gorilla_plus1"] - mean["C"]["gorilla_plus1"]
    mean["B_worse_than_A_gap"] = mean["A"]["gorilla_plus1"] - mean["B"]["gorilla_plus1"]

    results = {}
    for name, (arm, key, op, thr) in GATES.items():
        val = mean[arm][key]
        results[name] = {"value": val, "op": op, "thr": thr, "pass": check_gate(op, val, thr)}

    results["pool_does_not_rescue"] = {
        "value": mean["pool_does_not_rescue_gap"],
        "op": ">=",
        "thr": 0.20,
        "pass": mean["pool_does_not_rescue_gap"] >= 0.20,
    }
    results["B_worse_than_A_slots"] = {
        "value": mean["B_worse_than_A_gap"],
        "op": ">=",
        "thr": 0.40,
        "pass": mean["B_worse_than_A_gap"] >= 0.40,
    }

    per_seed_ok = []
    for m in metrics_by_seed:
        ok = True
        for _, (arm, key, op, thr) in GATES.items():
            if not check_gate(op, m[arm][key], thr):
                ok = False
        if m["A"]["gorilla_plus1"] - m["C"]["gorilla_plus1"] < 0.20:
            ok = False
        if m["A"]["gorilla_plus1"] - m["B"]["gorilla_plus1"] < 0.40:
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
        default=str(root / "public" / "data" / "experiment_slot_drift_ring.json"),
    )
    args = ap.parse_args()
    device = pick_device()
    t0 = time.time()
    print(f"device={device}", flush=True)

    pre = {k: {"arm": a, "metric": m, "op": op, "thr": thr} for k, (a, m, op, thr) in GATES.items()}
    pre["pool_does_not_rescue"] = {
        "arm": "A-C",
        "metric": "gorilla_gap",
        "op": ">=",
        "thr": 0.20,
    }
    pre["B_worse_than_A_slots"] = {
        "arm": "A-B",
        "metric": "gorilla_gap",
        "op": ">=",
        "thr": 0.40,
    }

    runs = []
    for s in range(args.n_seeds):
        print(f"seed {s}", flush=True)
        runs.append(run_seed(s, args.epochs, device))
        m = runs[-1]["metrics"]
        print(
            " ",
            {
                "A_plus1": round(m["A"]["spawned_plus1_addr"], 4),
                "A_gorilla": round(m["A"]["gorilla_plus1"], 4),
                "A_sig_cos": round(m["A"]["sigma_cos_to_init"], 4),
                "B_gorilla": round(m["B"]["gorilla_plus1"], 4),
                "B_sig_cos": round(m["B"]["sigma_mean_cos_vs_shared"], 4),
                "C_gorilla": round(m["C"]["gorilla_plus1"], 4),
                "C_sig_cos": round(m["C"]["sigma_cos_to_init"], 4),
            },
            flush=True,
        )

    judgment = judge([r["metrics"] for r in runs])
    payload = {
        "title": "Frozen shared-σ ring vs slot drift",
        "claim": (
            "Slot drift is controlled by one shared frozen σ ring, not by pooled "
            "μ-birth. Per-cabinet σ breaks duck→gorilla / plus1; pooled birth with "
            "thawed σ does not rescue slot metrics vs freeze."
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
                    "A_plus1": judgment["mean"]["A"]["spawned_plus1_addr"],
                    "A_gorilla": judgment["mean"]["A"]["gorilla_plus1"],
                    "A_sig_cos": judgment["mean"]["A"]["sigma_cos_to_init"],
                    "B_gorilla": judgment["mean"]["B"]["gorilla_plus1"],
                    "B_sig_cos": judgment["mean"]["B"]["sigma_mean_cos_vs_shared"],
                    "C_gorilla": judgment["mean"]["C"]["gorilla_plus1"],
                    "C_sig_cos": judgment["mean"]["C"]["sigma_cos_to_init"],
                    "pool_gap": judgment["mean"]["pool_does_not_rescue_gap"],
                    "AB_gap": judgment["mean"]["B_worse_than_A_gap"],
                },
            },
            indent=2,
        )
    )
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
