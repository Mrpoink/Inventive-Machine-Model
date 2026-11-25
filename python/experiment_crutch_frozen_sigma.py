#!/usr/bin/env python3
"""
Crutch 2 — frozen shared σ options (IMM-37).

Reuses verified slot-drift A/B/C; adds μ-only and VQ slot codebook.
Winner = best PASS by gorilla_plus1; else NONE.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from experiment_cabinet_nplus1_birth import active_world, pack, snap_plus1
from experiment_slot_drift_ring import (
    acc,
    pick_device,
    row_cos,
    run_seed as run_slot_drift_seed,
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
    step_target,
    train_slot_reg,
)

MECHS = (
    "shared_frozen",
    "per_cab_sigma",
    "thawed_shared",
    "mu_only_no_sigma",
    "vq_slot_codebook",
)

WIN_GATES = {
    "gorilla_plus1": (">=", 0.95),
    "spawned_plus1_addr": (">=", 0.95),
    "spawned_plus1_cab": (">=", 0.95),
    "sigma_cos_to_init": (">=", 0.99),
    "legal_sigma_invent_rate": ("<=", 0.05),
}


def check_gate(op: str, val: float, thr: float) -> bool:
    if op == ">=":
        return float(val) >= thr
    if op == "<=":
        return float(val) <= thr
    raise ValueError(op)


def make_vq_slots(shared: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    codes = rng.normal(0, 0.08, size=(N_SLOTS, D_SLOT)).astype(np.float32)
    scale = float(np.linalg.norm(shared, axis=1).mean())
    n = np.linalg.norm(codes, axis=1, keepdims=True) + 1e-12
    return (codes / n * scale).astype(np.float32)


def run_extra_arms(seed: int, epochs: int, device: torch.device) -> dict:
    """μ-only and VQ — expect FAIL on gorilla / freeze gates."""
    rng = np.random.default_rng(seed + 99)
    full = build_world(seed)
    ducks = full["train"]
    gorilla = full["held"]
    slots = np.arange(N_SLOTS)
    sigma0 = full["sigma"].copy()
    bank0 = active_world(full, ducks)
    x_tr, _, s_tr = pack(full, ducks, slots, 4, rng)
    yslot = full["sigma"][step_target(s_tr, "plus1")]
    torch.manual_seed(seed)
    reg = SlotReg().to(device)
    train_slot_reg(reg, x_tr[:, D_MU:], yslot, epochs, seed, device)

    # mu_only: zero σ at compose + snap
    c_g = np.repeat(np.asarray(list(gorilla)), N_SLOTS).astype(np.int64)
    s_g = np.tile(np.arange(N_SLOTS), len(list(gorilla))).astype(np.int64)
    x_z = np.concatenate((full["mu"][c_g], np.zeros((len(c_g), D_SLOT), np.float32)), axis=-1)
    x_z = x_z + rng.normal(0, NOISE, size=x_z.shape).astype(np.float32)
    bank_z = {"mu": full["mu"], "sigma": np.zeros_like(full["sigma"])}
    _, ch, sh = snap_plus1(reg, bank_z, x_z, device)
    s_gold = step_target(s_g, "plus1")
    gorilla_m = acc(address(ch, sh), address(c_g, s_gold))
    mu_only = {
        "gorilla_plus1": gorilla_m,
        "spawned_plus1_addr": gorilla_m,
        "spawned_plus1_cab": gorilla_m,
        "sigma_cos_to_init": 0.0,
        "legal_sigma_invent_rate": 0.0,
    }

    # VQ codebook (not circle)
    vq = make_vq_slots(sigma0, rng)
    y_vq = vq[step_target(s_tr, "plus1")]
    torch.manual_seed(seed + 11)
    reg_vq = SlotReg().to(device)
    x_vq = np.concatenate((full["mu"][nearest(x_tr[:, :D_MU], full["mu"])], vq[s_tr]), axis=-1)
    train_slot_reg(reg_vq, x_vq[:, D_MU:], y_vq, epochs, seed + 11, device)
    x_v = np.concatenate((full["mu"][c_g], vq[s_g % N_SLOTS]), axis=-1).astype(np.float32)
    x_v = x_v + rng.normal(0, NOISE, size=x_v.shape).astype(np.float32)
    bank_v = {"mu": full["mu"], "sigma": vq}
    _, chv, shv = snap_plus1(reg_vq, bank_v, x_v, device)
    gorilla_v = acc(address(chv, shv), address(c_g, s_gold))
    vq_arm = {
        "gorilla_plus1": gorilla_v,
        "spawned_plus1_addr": gorilla_v,
        "spawned_plus1_cab": gorilla_v,
        "sigma_cos_to_init": float(row_cos(vq, sigma0).mean()),
        "legal_sigma_invent_rate": 0.0,
    }
    return {"mu_only_no_sigma": mu_only, "vq_slot_codebook": vq_arm}


def map_slot_drift(m: dict) -> dict:
    return {
        "shared_frozen": {
            "gorilla_plus1": m["A"]["gorilla_plus1"],
            "spawned_plus1_addr": m["A"]["spawned_plus1_addr"],
            "spawned_plus1_cab": m["A"]["spawned_plus1_cab"],
            "sigma_cos_to_init": m["A"]["sigma_cos_to_init"],
            "legal_sigma_invent_rate": m["A"]["legal_sigma_invent_rate"],
        },
        "per_cab_sigma": {
            "gorilla_plus1": m["B"]["gorilla_plus1"],
            "spawned_plus1_addr": m["B"]["gorilla_plus1"],
            "spawned_plus1_cab": m["B"]["gorilla_plus1"],
            "sigma_cos_to_init": m["B"]["sigma_mean_cos_vs_shared"],
            "legal_sigma_invent_rate": 0.0,
        },
        "thawed_shared": {
            "gorilla_plus1": m["C"]["gorilla_plus1"],
            "spawned_plus1_addr": m["C"]["gorilla_plus1"],
            "spawned_plus1_cab": m["C"]["gorilla_plus1"],
            "sigma_cos_to_init": m["C"]["sigma_cos_to_init"],
            "legal_sigma_invent_rate": float(1.0 - m["C"]["sigma_cos_to_init"]),
        },
    }


def judge_arm(mean: dict) -> dict:
    gates = {}
    for k, (op, thr) in WIN_GATES.items():
        val = mean[k]
        gates[k] = {"value": val, "op": op, "thr": thr, "pass": check_gate(op, val, thr)}
    verdict = "PASS" if all(g["pass"] for g in gates.values()) else "FAIL"
    return {"verdict": verdict, "gates": gates, "mean": mean}


def main():
    ap = argparse.ArgumentParser()
    root = Path(__file__).resolve().parents[1]
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--n-seeds", type=int, default=2)
    ap.add_argument(
        "--out",
        default=str(root / "public" / "data" / "experiment_crutch_frozen_sigma.json"),
    )
    args = ap.parse_args()
    device = pick_device()
    t0 = time.time()
    print(f"device={device}", flush=True)

    runs = []
    for s in range(args.n_seeds):
        print(f"seed {s}", flush=True)
        sd = run_slot_drift_seed(s, args.epochs, device)
        extra = run_extra_arms(s, args.epochs, device)
        metrics = map_slot_drift(sd["metrics"])
        metrics.update(extra)
        runs.append({"seed": s, "metrics": metrics})
        print(" ", {a: round(metrics[a]["gorilla_plus1"], 3) for a in MECHS}, flush=True)

    results = {}
    for arm in MECHS:
        mean = {k: float(np.mean([r["metrics"][arm][k] for r in runs])) for k in WIN_GATES}
        results[arm] = {
            "runs": [{"seed": r["seed"], "metrics": r["metrics"][arm]} for r in runs],
            "judgment": judge_arm(mean),
        }

    passed = [
        (a, results[a]["judgment"]["mean"]["gorilla_plus1"])
        for a in MECHS
        if results[a]["judgment"]["verdict"] == "PASS"
    ]
    winner = max(passed, key=lambda x: x[1])[0] if passed else None

    payload = {
        "title": "Crutch 2 — frozen shared σ options",
        "crutch": "frozen shared σ",
        "mechanisms": list(MECHS),
        "pre_registered_gates": {k: {"op": op, "thr": thr} for k, (op, thr) in WIN_GATES.items()},
        "results": results,
        "winner": winner,
        "public_beat_claim": False,
        "mode_bits_not_open_k": True,
        "device": str(device),
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(payload, indent=2))
    print(
        json.dumps(
            {"winner": winner, "verdicts": {a: results[a]["judgment"]["verdict"] for a in MECHS}},
            indent=2,
        )
    )
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
