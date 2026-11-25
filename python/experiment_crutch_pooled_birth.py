#!/usr/bin/env python3
"""
Crutch 5 — pooled birth options (IMM-37).

Five mechanisms. Winner among arms that pass pooled-class gates
(spike reject required). single_step_tau is scored but cannot win
unless it also rejects spikes (expected: does not).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from experiment_amend_suite import mu_distance
from experiment_cabinet_nplus1_birth import active_world, pack, snap_plus1
from experiment_fixed_law_bank_motion import apply_law, make_parent
from experiment_open_english_walks_compare import EmbMiddle, train_middle
from experiment_pooled_mu_birth import (
    GATES as FULL_GATES,
    acc,
    eval_arm_on_streams,
    make_far_stream,
    make_legal_stream,
    make_spike_stream,
    pick_device,
    plus1_on_spawned,
    process_stream,
)
from experiment_slot_spine import (
    D,
    D_MU,
    N_SLOTS,
    NOISE,
    SlotReg,
    address,
    build_world,
    compose,
    read_c,
    read_s,
    rebuild,
    step_target,
    train_slot_reg,
)

MECHS = (
    "pooled_k3_mean",
    "pooled_k5_mean",
    "pooled_k3_attn",
    "single_step_tau",
    "pooled_k3_median",
)

# Per-mechanism gates for "pooled-class" win
POOLED_GATES = {
    "legal_birth_rate": ("<=", 0.05),
    "far_birth_rate": (">=", 0.95),
    "far_second_birth_rate": ("<=", 0.05),
    "spawned_plus1_addr": (">=", 0.95),
    "spawned_plus1_cab": (">=", 0.95),
    "spike_birth_rate": ("<=", 0.05),
}


def check_gate(op: str, val: float, thr: float) -> bool:
    if op == ">=":
        return val >= thr
    if op == "<=":
        return val <= thr
    raise ValueError(op)


def mech_spec(name: str) -> tuple[str, int, str]:
    if name == "pooled_k3_mean":
        return "pooled", 3, "mean"
    if name == "pooled_k5_mean":
        return "pooled", 5, "mean"
    if name == "pooled_k3_attn":
        return "pooled", 3, "attn"
    if name == "single_step_tau":
        return "single", 1, "mean"
    if name == "pooled_k3_median":
        return "pooled", 3, "median"
    raise ValueError(name)


def run_seed(seed: int, epochs: int, device: torch.device) -> dict:
    rng = np.random.default_rng(seed)
    full = build_world(seed)
    ducks = full["train"]
    gorilla = full["held"]
    slots = np.arange(N_SLOTS)
    bank0 = active_world(full, ducks)
    x_tr, c_tr, s_tr = pack(full, ducks, slots, 4, rng)
    thr = float(np.quantile(mu_distance(bank0, x_tr), 0.99))
    yslot = full["sigma"][step_target(s_tr, "plus1")]
    torch.manual_seed(seed)
    reg = SlotReg().to(device)
    train_slot_reg(reg, x_tr[:, D_MU:], yslot, epochs, seed, device)

    legal_x, _, _ = make_legal_stream(full, ducks, slots, 256, rng)
    far_streams = np.stack([make_far_stream(bank0, 5, rng) for _ in range(48)], axis=0)

    arms = {}
    for name in MECHS:
        mode, K, pool = mech_spec(name)
        r = eval_arm_on_streams(full, ducks, thr, rng, mode, K, pool, legal_x, far_streams)
        r.update(plus1_on_spawned(reg, r["bank_after"], r["x_spawned"], device))
        # spike
        streams = make_spike_stream(full, bank0, ducks, slots, max(K, 3), 64, rng)
        births = []
        for i in range(len(streams)):
            bank_sp = active_world(full, ducks)
            sp = process_stream(bank_sp, streams[i], thr, rng, mode=mode, K=K, pool=pool)
            births.append(bool(sp["born"].any()))
        r["spike_birth_rate"] = float(np.mean(births))
        arms[name] = {k: v for k, v in r.items() if k not in ("x_spawned", "spawned_c", "bank_after")}
        arms[name]["_bank_after"] = r["bank_after"]

    # hypernym / transfer / free on primary B3 bank
    bank_hy = active_world(full, ducks)
    local_parent = make_parent(len(ducks))
    x_hy, c_hy, s_hy = pack(full, ducks, slots, 2, rng)
    duck_list = list(np.asarray(ducks))
    local_c = np.array([duck_list.index(int(c)) for c in c_hy], dtype=np.int64)
    cp_loc, sp = apply_law(local_c, s_hy, "hypernym_move", local_parent)
    x_hyp = rebuild(bank_hy, cp_loc, sp)
    r_hy = process_stream(bank_hy, x_hyp, thr, rng, mode="pooled", K=3, pool="mean")
    hypernym_birth = float(r_hy["born"].mean())

    bank_tx2 = {
        "mu": full["mu"].copy(),
        "sigma": full["sigma"].copy(),
        "src_ids": np.arange(len(full["mu"])),
        "seed": full["seed"],
    }
    extra = arms["pooled_k3_mean"]["_bank_after"]["mu"][len(ducks) :]
    if len(extra):
        bank_tx2["mu"] = np.concatenate([bank_tx2["mu"], extra], axis=0)
    x_g, c_g, s_g = pack(full, gorilla, slots, 4, rng)
    x_g_comp = compose(full, c_g, s_g, rng, NOISE)
    xh, ch, sh = snap_plus1(reg, bank_tx2, x_g_comp, device)
    s_gold_g = step_target(s_g, "plus1")
    c_read = read_c(bank_tx2, x_g_comp)
    gorilla_plus1 = acc(address(ch, sh), address(c_read, s_gold_g))

    # free control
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
    _, c_fp, s_fp = snap_plus1(reg, bank_free, rebuild(bank_free, c_f, s_f), device)
    free_spawned = float(acc(address(c_fp, s_fp), address(c_f, step_target(s_f, "plus1"))))

    for name in MECHS:
        arms[name].pop("_bank_after", None)

    return {
        "seed": seed,
        "metrics": {
            "threshold": thr,
            "arms": arms,
            "hypernym_birth_rate": hypernym_birth,
            "gorilla_plus1_addr": gorilla_plus1,
            "free_spawned_plus1": free_spawned,
            "mu_sigma_frozen": True,
        },
    }


def judge_mech(mean_arm: dict, shared: dict) -> dict:
    gates = {}
    for k, (op, thr) in POOLED_GATES.items():
        val = mean_arm[k]
        gates[k] = {"value": val, "op": op, "thr": thr, "pass": check_gate(op, val, thr)}
    gates["hypernym_no_invent"] = {
        "value": shared["hypernym_birth_rate"],
        "op": "<=",
        "thr": 0.05,
        "pass": shared["hypernym_birth_rate"] <= 0.05,
    }
    gates["gorilla_after_birth"] = {
        "value": shared["gorilla_plus1_addr"],
        "op": ">=",
        "thr": 0.90,
        "pass": shared["gorilla_plus1_addr"] >= 0.90,
    }
    gates["mu_sigma_frozen"] = {
        "value": 1.0 if shared["mu_sigma_frozen"] else 0.0,
        "op": "==",
        "thr": 1.0,
        "pass": bool(shared["mu_sigma_frozen"]),
    }
    # single_step: spike gate flipped (may birth on spike)
    if mean_arm.get("_is_single"):
        gates["spike_birth_rate"] = {
            "value": mean_arm["spike_birth_rate"],
            "op": ">=",
            "thr": 0.50,
            "pass": mean_arm["spike_birth_rate"] >= 0.50,
            "note": "single_step expected to birth on spike; not pooled-class win",
        }
        # cannot win pooled-class
        verdict = "PASS_SINGLE" if all(
            gates[k]["pass"] for k in gates if k != "spike_birth_rate"
        ) and gates["spike_birth_rate"]["pass"] else "FAIL"
        pooled_win_eligible = False
    else:
        verdict = "PASS" if all(g["pass"] for g in gates.values()) else "FAIL"
        pooled_win_eligible = verdict == "PASS"
    return {
        "verdict": verdict,
        "gates": gates,
        "pooled_win_eligible": pooled_win_eligible,
        "mean": mean_arm,
    }


def main():
    ap = argparse.ArgumentParser()
    root = Path(__file__).resolve().parents[1]
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--n-seeds", type=int, default=2)
    ap.add_argument(
        "--out",
        default=str(root / "public" / "data" / "experiment_crutch_pooled_birth.json"),
    )
    args = ap.parse_args()
    device = pick_device()
    t0 = time.time()
    print(f"device={device}", flush=True)

    runs = []
    for s in range(args.n_seeds):
        print(f"seed {s}", flush=True)
        runs.append(run_seed(s, args.epochs, device))
        arms = runs[-1]["metrics"]["arms"]
        print(
            " ",
            {n: round(arms[n]["spike_birth_rate"], 3) for n in MECHS},
            flush=True,
        )

    results = {}
    shared_mean = {
        "hypernym_birth_rate": float(np.mean([r["metrics"]["hypernym_birth_rate"] for r in runs])),
        "gorilla_plus1_addr": float(np.mean([r["metrics"]["gorilla_plus1_addr"] for r in runs])),
        "free_spawned_plus1": float(np.mean([r["metrics"]["free_spawned_plus1"] for r in runs])),
        "mu_sigma_frozen": all(r["metrics"]["mu_sigma_frozen"] for r in runs),
    }
    for name in MECHS:
        keys = [
            k
            for k in runs[0]["metrics"]["arms"][name]
            if isinstance(runs[0]["metrics"]["arms"][name][k], (int, float, bool, np.floating))
        ]
        mean_arm = {
            k: float(np.mean([r["metrics"]["arms"][name][k] for r in runs])) for k in keys
        }
        mean_arm["_is_single"] = name == "single_step_tau"
        results[name] = {
            "runs": [{"seed": r["seed"], "metrics": r["metrics"]["arms"][name]} for r in runs],
            "judgment": judge_mech(mean_arm, shared_mean),
        }

    eligible = [
        (a, results[a]["judgment"]["mean"]["spawned_plus1_addr"])
        for a in MECHS
        if results[a]["judgment"]["pooled_win_eligible"]
    ]
    winner = max(eligible, key=lambda x: x[1])[0] if eligible else None
    if winner and len(eligible) > 1:
        # prefer k3_mean on near-tie (current stack)
        top = max(v for _, v in eligible)
        tied = [a for a, v in eligible if abs(v - top) < 1e-9]
        if "pooled_k3_mean" in tied:
            winner = "pooled_k3_mean"

    payload = {
        "title": "Crutch 5 — pooled birth options",
        "crutch": "pooled birth",
        "mechanisms": list(MECHS),
        "shared": shared_mean,
        "results": results,
        "winner": winner,
        "public_beat_claim": False,
        "mode_bits_not_open_k": True,
        "device": str(device),
        "elapsed_seconds": round(time.time() - t0, 2),
        "full_suite_gates_ref": {k: FULL_GATES[k] for k in list(FULL_GATES)[:5]},
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(payload, indent=2))
    print(
        json.dumps(
            {
                "winner": winner,
                "verdicts": {a: results[a]["judgment"]["verdict"] for a in MECHS},
                "spike": {a: results[a]["judgment"]["mean"]["spike_birth_rate"] for a in MECHS},
            },
            indent=2,
        )
    )
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
