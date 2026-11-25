#!/usr/bin/env python3
"""Adversarial check of the slot-rotation claims.

Does not trust the experiment's printed overall. Recomputes every gate,
rechecks the lattice identities with its own rotation math, checks that the
slot meter is not vacuous (oracle hits, copy misses), and retrains one fresh seed.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

from experiment_slot_rotation import (
    D_MU,
    HELD_SLOTS,
    N_SLOTS,
    TRAIN_SLOTS,
    build_world,
    compose,
    judge,
    nearest,
    run_seed,
    target_step,
)


def lattice_audit(seed: int = 0) -> dict[str, bool]:
    world = build_world(seed)
    sigma = world["sigma"]
    theta = 2.0 * np.pi / N_SLOTS
    c = np.cos(theta)
    s = np.sin(theta)
    xy = sigma[:, :2]
    rot = np.stack((c * xy[:, 0] - s * xy[:, 1], s * xy[:, 0] + c * xy[:, 1]), axis=1)
    rolled = np.roll(sigma[:, :2], -1, axis=0)
    gram = world["mu"] @ world["mu"].T
    eye = np.eye(len(world["mu"]), dtype=np.float32)
    # oracle vs copy on a clean held batch, using this file's nearest call
    cabs = world["held"]
    slots = np.arange(N_SLOTS)
    cc = np.repeat(cabs, len(slots))
    ss = np.tile(slots, len(cabs))
    rng = np.random.default_rng(seed + 99)
    x = compose(world, cc, ss, rng, noise=0.0)
    y = target_step(world, cc, ss, 1)
    oracle_slot = float((nearest(y[:, D_MU:], world["sigma"]) == (ss + 1) % N_SLOTS).mean())
    copy_slot = float((nearest(x[:, D_MU:], world["sigma"]) == (ss + 1) % N_SLOTS).mean())
    oracle_cab = float((nearest(y[:, :D_MU], world["mu"]) == cc).mean())
    return {
        "rotation_is_next_slot": bool(np.max(np.abs(rot - rolled)) < 1e-5),
        "mu_mutually_orthogonal": bool(np.max(np.abs(gram - eye)) < 1e-5),
        "oracle_slot_is_one": oracle_slot == 1.0,
        "oracle_cab_is_one": oracle_cab == 1.0,
        "copy_slot_is_zero": copy_slot == 0.0,
        "held_drawers_disjoint": bool(set(HELD_SLOTS.tolist()).isdisjoint(TRAIN_SLOTS.tolist())),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    root = Path(__file__).resolve().parents[1]
    ap.add_argument("--reuse", action="store_true")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--out", default=str(root / "public" / "data" / "verify_slot_rotation.json"))
    args = ap.parse_args()
    exp_path = root / "public" / "data" / "experiment_slot_rotation.json"
    if not args.reuse:
        subprocess.check_call(
            [sys.executable, str(root / "python" / "experiment_slot_rotation.py"), "--epochs", str(args.epochs), "--out", str(exp_path)]
        )
    payload = json.loads(exp_path.read_text())
    audit = lattice_audit(0)
    per_seed = []
    recomputed_ok = True
    operator_all = True
    circle_all = True
    for run in payload["runs"]:
        again = judge(run["metrics"])
        match = again["overall"] == run["judgment"]["overall"]
        recomputed_ok = recomputed_ok and match
        operator_all = operator_all and all(again["operator"].values())
        circle_all = circle_all and all(again["circle"].values())
        failed = [name for name, ok in {**again["operator"], **again["circle"]}.items() if not ok]
        per_seed.append(
            {
                "seed": run["seed"],
                "file_overall": run["judgment"]["overall"],
                "recomputed_overall": again["overall"],
                "match": match,
                "failed_gates": failed,
            }
        )

    fresh = run_seed(2, args.epochs, torch.device("cpu"))
    fresh_op = all(fresh["judgment"]["operator"].values())
    fresh_circ = all(fresh["judgment"]["circle"].values())
    operator_all = operator_all and fresh_op
    circle_all = circle_all and fresh_circ

    audit_ok = all(audit.values())
    if audit_ok and recomputed_ok and operator_all and circle_all:
        overall = "SLOT_ROTATION_VERIFIED"
    elif audit_ok and recomputed_ok and operator_all:
        overall = "SLOT_OPERATOR_VERIFIED_CIRCLE_FAIL"
    elif audit_ok and recomputed_ok:
        overall = "SLOT_ROTATION_NOT_VERIFIED"
    else:
        overall = "SLOT_ROTATION_AUDIT_FAIL"

    out = {
        "title": "Verify slot rotation",
        "overall": overall,
        "audit": audit,
        "per_seed": per_seed,
        "fresh_seed": {
            "seed": fresh["seed"],
            "overall": fresh["judgment"]["overall"],
            "failed_gates": [k for k, v in {**fresh["judgment"]["operator"], **fresh["judgment"]["circle"]}.items() if not v],
            "metrics": fresh["metrics"],
            "example": fresh["example"],
        },
    }
    Path(args.out).write_text(json.dumps(out, indent=2))
    print(json.dumps({"overall": overall, "audit": audit, "per_seed": per_seed, "fresh_overall": fresh["judgment"]["overall"], "fresh_failed": out["fresh_seed"]["failed_gates"]}, indent=2))
    confirmed = overall in {"SLOT_ROTATION_VERIFIED", "SLOT_OPERATOR_VERIFIED_CIRCLE_FAIL"}
    raise SystemExit(0 if confirmed else 1)


if __name__ == "__main__":
    main()
