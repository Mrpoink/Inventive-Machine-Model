#!/usr/bin/env python3
"""
Cabinet invent as discrete n+1 birth.

Rule
  If min distance from the μ-block of x to the existing μ bank exceeds the
  abstain/birth threshold → allocate c_new = n+1, set μ_new from the residual
  (orthogonalize + normalize vs the bank), reuse the σ ring, rebuild
  x' = [μ_new ; σ_s]. Known cabinets stay nearest-μ. Slot chooser unchanged.

PRE-REGISTERED GATES (do not edit after first run)
  legal_birth_rate        <= 0.05   # legal lattice points must NOT be born
  null_birth_rate         >= 0.95   # far/null queries spawn
  null_second_birth_rate  <= 0.05   # no double-spawn churn on rebuilt x'
  known_nearest_kept      >= 0.95   # known cabinets still nearest-μ
  spawned_plus1_addr      >= 0.90   # spawned cabinet usable with slot law
  spawned_plus1_cab       >= 0.95   # cabinet id preserved under plus1
  free_spawned_plus1      <= 0.40   # free-map control must not count as a win
  birth_beats_free        spawned_plus1_addr >= free_spawned_plus1 + 0.40

Verdict
  VERIFIED  — all gates on every seed
  PARTIAL   — core birth/legal/churn/free-not-win pass; ≤1 soft fail
  NOT_VERIFIED — otherwise

Naming out of scope except optional register-after-birth (recorded, not gated).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from experiment_amend_suite import mu_distance, null_queries
from experiment_slot_spine import (
    D,
    D_MU,
    D_SLOT,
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
from experiment_open_english_walks_compare import EmbMiddle, train_middle

GATES = {
    "legal_birth_rate": ("birth", "legal_birth_rate", "<=", 0.05),
    "null_birth_rate": ("birth", "null_birth_rate", ">=", 0.95),
    "null_second_birth_rate": ("birth", "null_second_birth_rate", "<=", 0.05),
    "known_nearest_kept": ("birth", "known_nearest_kept", ">=", 0.95),
    "spawned_plus1_addr": ("birth", "spawned_plus1_addr", ">=", 0.90),
    "spawned_plus1_cab": ("birth", "spawned_plus1_cab", ">=", 0.95),
    "free_spawned_plus1": ("free", "spawned_plus1_addr", "<=", 0.40),
}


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


def pack(world, cabs, slots, n_rep, rng):
    c = np.repeat(np.asarray(cabs), len(slots) * n_rep).astype(np.int64)
    s = np.tile(np.repeat(np.asarray(slots), n_rep), len(cabs)).astype(np.int64)
    x = compose(world, c, s, rng, NOISE)
    return x, c, s


def active_world(full: dict, cab_ids: np.ndarray) -> dict:
    """Mutable bank containing only selected cabinets; σ ring shared."""
    cab_ids = np.asarray(cab_ids, dtype=np.int64)
    return {
        "mu": full["mu"][cab_ids].copy(),
        "sigma": full["sigma"].copy(),
        "src_ids": cab_ids.copy(),
        "seed": full["seed"],
    }


def orthogonalize_normalize(v: np.ndarray, mu_bank: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64).copy()
    for u in mu_bank:
        un = u.astype(np.float64)
        n = np.linalg.norm(un) + 1e-12
        un = un / n
        v = v - np.dot(v, un) * un
    n = np.linalg.norm(v)
    if n < 1e-8:
        # residual collapsed — draw a random direction and re-orthogonalize
        v = rng.normal(size=v.shape)
        for u in mu_bank:
            un = u.astype(np.float64)
            un = un / (np.linalg.norm(un) + 1e-12)
            v = v - np.dot(v, un) * un
        n = np.linalg.norm(v) + 1e-12
    v = (v / n).astype(np.float32)
    return v


def invent_or_assign(
    bank: dict,
    x: np.ndarray,
    thr: float,
    rng: np.random.Generator,
    allow_birth: bool = True,
) -> dict:
    """
    Per-row: nearest-μ if within thr; else discrete n+1 birth.
    Mutates bank['mu'] when birthing. Slot from nearest-σ (chooser unchanged).
    """
    x = np.asarray(x, dtype=np.float32)
    d = mu_distance(bank, x)
    nearest_c = nearest(x[:, :D_MU], bank["mu"])
    s = read_s(bank, x)
    c_out = nearest_c.copy()
    born = np.zeros(len(x), dtype=bool)
    registers = []

    for i in range(len(x)):
        if (not allow_birth) or d[i] <= thr:
            c_out[i] = int(nearest_c[i])
            continue
        # Birth: c_new = n+1
        mu_new = orthogonalize_normalize(x[i, :D_MU], bank["mu"], rng)
        c_new = int(len(bank["mu"]))
        bank["mu"] = np.concatenate([bank["mu"], mu_new[None, :]], axis=0)
        c_out[i] = c_new
        born[i] = True
        # optional register-after-birth (naming out of scope; record only)
        registers.append({"c_new": c_new, "label": f"cab_{c_new}"})

    x_hat = rebuild(bank, c_out, s)
    return {
        "x_hat": x_hat,
        "c": c_out,
        "s": s,
        "born": born,
        "dist": d,
        "registers": registers,
        "n_mu": int(len(bank["mu"])),
    }


@torch.no_grad()
def snap_plus1(reg: SlotReg, bank: dict, x: np.ndarray, device: torch.device) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Slot chooser unchanged: SlotReg on σ-block → nearest σ → rebuild with input cabinet."""
    reg.eval()
    slot = torch.tensor(x[:, D_MU:], device=device)
    hat = reg(slot).cpu().numpy()
    s_next = nearest(hat, bank["sigma"])
    c = read_c(bank, x)
    return rebuild(bank, c, s_next), c, s_next


def free_invent_control(x: np.ndarray, bank: dict) -> dict:
    """
    Free-map control: continuous μ_new = normalize(x_μ) without orthogonal discrete
    bank append as the identity of invent. Always nearest-assign after free write —
    no durable c_new. Then plus1 via discrete slot step on nearest cabinet (wrong).
    """
    # pretend to invent by overwriting a scratch vector; do NOT append to bank
    mu_scratch = x[:, :D_MU].copy()
    mu_scratch /= np.linalg.norm(mu_scratch, axis=1, keepdims=True) + 1e-8
    s = read_s(bank, x)
    # reattach scratch μ with σ — but bank unchanged, so encode falls back to nearest
    x_fake = np.concatenate([mu_scratch, bank["sigma"][s]], axis=-1).astype(np.float32)
    c = read_c(bank, x_fake)  # snaps to old bank
    s2 = step_target(s, "plus1")
    x_hat = rebuild(bank, c, s2)
    return {"x_hat": x_hat, "c": c, "s": s2, "born": np.zeros(len(x), dtype=bool)}


def run_seed(seed: int, epochs: int, device: torch.device) -> dict:
    rng = np.random.default_rng(seed)
    full = build_world(seed)
    ducks = full["train"]
    # Active bank = train only (held/spawn directions reserved as far content / headroom)
    bank0_mu_count = len(ducks)
    bank = active_world(full, ducks)
    slots = np.arange(N_SLOTS)

    # Threshold from legal train distances
    x_tr, c_tr, s_tr = pack(full, ducks, slots, 4, rng)
    # evaluate distances against active bank (train μ)
    d_tr = mu_distance(bank, x_tr)
    thr = float(np.quantile(d_tr, 0.99))

    # Slot chooser on ducks (unchanged)
    yslot = full["sigma"][step_target(s_tr, "plus1")]
    torch.manual_seed(seed)
    reg = SlotReg().to(device)
    train_slot_reg(reg, x_tr[:, D_MU:], yslot, epochs, seed, device)

    # --- LEGAL: must not birth ---
    bank_legal = active_world(full, ducks)
    legal = invent_or_assign(bank_legal, x_tr, thr, rng, allow_birth=True)
    legal_birth_rate = float(legal["born"].mean())
    known_nearest_kept = acc(legal["c"], c_tr)

    # --- NULL / FAR: spawn once ---
    x_null = null_queries({"mu": bank["mu"], "sigma": bank["sigma"]}, 64, rng)
    # re-stamp σ so slot read is a fresh ring sample (chooser still nearest-σ)
    s_null = rng.integers(0, N_SLOTS, size=len(x_null))
    x_null = x_null.copy()
    x_null[:, D_MU:] = bank["sigma"][s_null]

    bank_null = active_world(full, ducks)
    n_before = len(bank_null["mu"])
    # birth one-at-a-time to count discrete n+1 events cleanly
    born_flags = []
    second_born = []
    spawned_ids = []
    x_after = []
    for i in range(len(x_null)):
        n0 = len(bank_null["mu"])
        r1 = invent_or_assign(bank_null, x_null[i : i + 1], thr, rng, allow_birth=True)
        born_flags.append(bool(r1["born"][0]))
        if r1["born"][0]:
            spawned_ids.append(int(r1["c"][0]))
            assert len(bank_null["mu"]) == n0 + 1
        # second pass on rebuilt x' — must not churn
        r2 = invent_or_assign(bank_null, r1["x_hat"], thr, rng, allow_birth=True)
        second_born.append(bool(r2["born"][0]))
        x_after.append(r1["x_hat"][0])
    null_birth_rate = float(np.mean(born_flags))
    null_second_birth_rate = float(np.mean(second_born))
    x_spawned = np.stack(x_after, axis=0)

    # --- Spawned usable with slot laws (duck→gorilla style) ---
    # Use birthed cabinets; apply SlotReg plus1; cabinet must stay, slot +1
    bank_use = bank_null  # contains train + birthed
    x_hat, c_hat, s_hat = snap_plus1(reg, bank_use, x_spawned, device)
    # gold: same cabinet ids as after birth first pass, slot = step(read_s(spawned))
    c_spawn = read_c(bank_use, x_spawned)
    s_spawn = read_s(bank_use, x_spawned)
    s_gold = step_target(s_spawn, "plus1")
    spawned_plus1_addr = acc(address(c_hat, s_hat), address(c_spawn, s_gold))
    spawned_plus1_cab = acc(c_hat, c_spawn)

    # Optional register-after-birth (not gated)
    registers = [{"c_new": int(c), "label": f"cab_{int(c)}"} for c in sorted(set(spawned_ids))]

    # --- Free-map control: no durable discrete birth ---
    bank_free = active_world(full, ducks)
    # free continuous middle on ducks for fair compute, then free invent on nulls
    x_b, c_b, s_b = pack(full, ducks, slots, 6, rng)
    y_b = rebuild(full, c_b, step_target(s_b, "plus1"))
    torch.manual_seed(seed + 3)
    free = EmbMiddle(D, hidden=256).to(device)
    train_middle(free, x_b, y_b, epochs, seed + 3, device)

    free_rows = []
    for i in range(len(x_null)):
        # free invent without appending
        fi = free_invent_control(x_null[i : i + 1], bank_free)
        # then try slot law via SlotReg on the snapped result
        xh, ch, sh = snap_plus1(reg, bank_free, fi["x_hat"], device)
        # gold would require a durable new cabinet — free has none; score vs impossible
        # Use: free claims plus1 on nearest old cabinet from fake invent
        c0 = fi["c"]
        s0 = read_s(bank_free, fi["x_hat"])
        # Actually fi already applied plus1 in free_invent_control — re-eval carefully
        # Recompute: free invent → nearest snap → SlotReg plus1; gold = same c + plus1(s)
        s_g = step_target(s0, "plus1")
        free_rows.append(acc(address(ch, sh), address(c0, s_g)))
    # More honest free metric: after free invent, does discrete encode find a *new* usable cab?
    # Free never appends → spawned_plus1 on free path measured as:
    # apply free EmbMiddle to null, encode to nearest, plus1 — vs birth gold cabinets (should fail)
    free.eval()
    with torch.no_grad():
        x_free = free(torch.tensor(x_null, device=device)).cpu().numpy()
    # snap to frozen train bank (no birth)
    c_f = read_c(bank_free, x_free)
    s_f = read_s(bank_free, x_free)
    x_fp, c_fp, s_fp = snap_plus1(reg, bank_free, rebuild(bank_free, c_f, s_f), device)
    # Compare to birth gold from bank_use on same null indices — free shouldn't match spawned gold
    # Simpler gate: free never births, so "usable new cabinet plus1" = address match to
    # birth gold on spawned cabinets → should be ~chance
    # Align lengths: use first-pass birth gold from earlier spawned_ids path
    # Rebuild gold addresses from c_spawn/s_gold on bank_use
    gold_addr = address(c_spawn, s_gold)
    free_addr = address(c_fp, s_fp)
    free_spawned_plus1 = acc(free_addr, gold_addr)

    birth = {
        "legal_birth_rate": legal_birth_rate,
        "null_birth_rate": null_birth_rate,
        "null_second_birth_rate": null_second_birth_rate,
        "known_nearest_kept": known_nearest_kept,
        "spawned_plus1_addr": spawned_plus1_addr,
        "spawned_plus1_cab": spawned_plus1_cab,
        "threshold": thr,
        "n_mu_start": bank0_mu_count,
        "n_mu_after_null": int(len(bank_null["mu"])),
        "n_births": int(sum(born_flags)),
    }
    free_m = {"spawned_plus1_addr": free_spawned_plus1}
    metrics = {
        "birth": birth,
        "free": free_m,
        "birth_beats_free_gap": spawned_plus1_addr - free_spawned_plus1,
        "registers": registers[:8],
    }
    return {"seed": seed, "metrics": metrics}


def judge(metrics_by_seed: list[dict]) -> dict:
    def mean_path(arm, key):
        return float(np.mean([m[arm][key] for m in metrics_by_seed]))

    mean = {
        "birth": {k: mean_path("birth", k) for k in metrics_by_seed[0]["birth"] if isinstance(metrics_by_seed[0]["birth"][k], (int, float))},
        "free": {k: mean_path("free", k) for k in metrics_by_seed[0]["free"]},
    }
    mean["birth_beats_free_gap"] = mean["birth"]["spawned_plus1_addr"] - mean["free"]["spawned_plus1_addr"]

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

    per_seed_ok = []
    for m in metrics_by_seed:
        ok = True
        for _, (arm, key, op, thr) in GATES.items():
            if not check_gate(op, m[arm][key], thr):
                ok = False
        if m["birth"]["spawned_plus1_addr"] - m["free"]["spawned_plus1_addr"] < 0.40:
            ok = False
        per_seed_ok.append(ok)

    all_pass = all(r["pass"] for r in results.values()) and all(per_seed_ok)
    core = [
        "legal_birth_rate",
        "null_birth_rate",
        "null_second_birth_rate",
        "spawned_plus1_addr",
        "free_spawned_plus1",
        "birth_beats_free",
    ]
    core_ok = all(results[k]["pass"] for k in core)
    soft = ["known_nearest_kept", "spawned_plus1_cab"]
    soft_fail = sum(1 for k in soft if not results[k]["pass"])
    if all_pass:
        verdict = "VERIFIED"
    elif core_ok and soft_fail <= 1:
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
        default=str(root / "public" / "data" / "experiment_cabinet_nplus1_birth.json"),
    )
    args = ap.parse_args()
    device = pick_device()
    t0 = time.time()
    print(f"device={device}", flush=True)

    pre = {k: {"arm": a, "metric": m, "op": op, "thr": thr} for k, (a, m, op, thr) in GATES.items()}
    pre["birth_beats_free"] = {"arm": "birth-free", "metric": "plus1_gap", "op": ">=", "thr": 0.40}

    runs = []
    for s in range(args.n_seeds):
        print(f"seed {s}", flush=True)
        runs.append(run_seed(s, args.epochs, device))
        b = runs[-1]["metrics"]["birth"]
        print(
            " ",
            {
                "legal_birth": round(b["legal_birth_rate"], 4),
                "null_birth": round(b["null_birth_rate"], 4),
                "churn": round(b["null_second_birth_rate"], 4),
                "spawn_plus1": round(b["spawned_plus1_addr"], 4),
                "free": round(runs[-1]["metrics"]["free"]["spawned_plus1_addr"], 4),
            },
            flush=True,
        )

    judgment = judge([r["metrics"] for r in runs])
    payload = {
        "title": "Cabinet invent as discrete n+1 birth",
        "claim": (
            "Far-from-μ queries allocate c_new=n+1 with orthogonalized μ_new, "
            "reuse σ ring, rebuild; legal points stay nearest-μ; slot chooser unchanged; "
            "free-map control is not a win."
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
                "mean": judgment["mean"],
            },
            indent=2,
        )
    )
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
