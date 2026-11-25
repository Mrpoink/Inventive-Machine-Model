#!/usr/bin/env python3
"""Recompute slot-spine gates and retrain one fresh seed.

The published English numbers are not treated as confirmed by this file.
A pass here means the rebuild claims and the stated failures replicate.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

from experiment_slot_rotation import N_SLOTS, build_world
from experiment_slot_spine import address, judge, rebuild, run_slot_seed, step_target


def geometry_audit(seed: int = 0) -> dict[str, bool]:
    world = build_world(seed)
    sigma = world["sigma"]
    theta = 2.0 * np.pi / N_SLOTS
    c = np.cos(theta)
    s = np.sin(theta)
    xy = sigma[:, :2]
    rot = np.stack((c * xy[:, 0] - s * xy[:, 1], s * xy[:, 0] + c * xy[:, 1]), axis=1)
    rolled = np.roll(sigma[:, :2], -1, axis=0)
    cabs = world["held"][:2]
    slots = np.array([12, 13])
    cc = np.repeat(cabs, len(slots))
    ss = np.tile(slots, len(cabs))
    gold_s = step_target(ss, "plus1")
    vec = rebuild(world, cc, gold_s)
    # rebuilt vector's slot block is exactly σ of the next drawer
    slot_ok = np.max(np.abs(vec[:, 56:] - world["sigma"][gold_s])) < 1e-5
    addr_ok = bool(np.array_equal(address(cc, gold_s), cc * N_SLOTS + gold_s))
    return {
        "plus1_is_next_circle_point": bool(np.max(np.abs(rot - rolled)) < 1e-5),
        "rebuild_slot_is_sigma": bool(slot_ok),
        "address_is_c_times_s": addr_ok,
    }


def holds(metrics: dict) -> dict[str, bool]:
    return {
        "rebuild_gorilla": metrics["gorilla_plus_address"] >= 0.95,
        "smear_dies": metrics["smear_gorilla_address"] <= 0.15,
        "plus3": metrics["plus3_address"] >= 0.85 and metrics["plus3_unroll_address"] >= 0.85,
        "mirror": metrics["mirror_trained_gorilla_address"] >= 0.85,
        "t4": metrics["t4_address"] >= 0.80,
        "icl_mirror": metrics["icl_mirror_address"] >= 0.90 and metrics["icl_noise_address"] <= 0.25,
        "pose_not_stable": metrics["pose_gorilla_address"] < 0.85,
        "catalog_emit_misses_gorilla": metrics["emit_catalog_recon_gorilla"] <= 0.10,
        "catalog_emit_hits_seen": metrics["emit_catalog_gold_seen"] >= 0.80,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    root = Path(__file__).resolve().parents[1]
    ap.add_argument("--reuse", action="store_true")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--out", default=str(root / "public" / "data" / "verify_slot_spine.json"))
    args = ap.parse_args()
    exp_path = root / "public" / "data" / "experiment_slot_spine.json"
    if not args.reuse:
        subprocess.check_call([sys.executable, str(root / "python" / "experiment_slot_spine.py"), "--epochs", str(args.epochs), "--out", str(exp_path)])
    payload = json.loads(exp_path.read_text())
    audit = geometry_audit(0)
    per_seed = []
    match = True
    for run in payload["runs"]:
        again = judge(run["metrics"])
        match = match and again["overall"] == run["judgment"]["overall"]
        per_seed.append({
            "seed": run["seed"],
            "file_overall": run["judgment"]["overall"],
            "recomputed_overall": again["overall"],
            "holds": holds(run["metrics"]),
            "failed_gates": [k for k, v in {**again["operator"], **again["negative_control"]}.items() if not v],
        })
    fresh = run_slot_seed(2, args.epochs, torch.device("cpu"))
    fresh_holds = holds(fresh["metrics"])
    stable = all(audit.values()) and match and all(all(h["holds"].values()) for h in per_seed) and all(fresh_holds.values())
    # continuity stays false even when the slot claims replicate
    published_untouched = payload.get("continuity_with_published") is False
    if stable and published_untouched:
        overall = "SLOT_SPINE_PARTIAL_VERIFIED"
    elif stable:
        overall = "SLOT_SPINE_AUDIT_FAIL"
    else:
        overall = "SLOT_SPINE_NOT_VERIFIED"
    out = {
        "title": "Verify slot spine",
        "overall": overall,
        "continuity_with_published": False,
        "audit": audit,
        "per_seed": per_seed,
        "fresh_seed": {
            "seed": 2,
            "overall": fresh["judgment"]["overall"],
            "holds": fresh_holds,
            "failed_gates": [k for k, v in {**fresh["judgment"]["operator"], **fresh["judgment"]["negative_control"]}.items() if not v],
            "example": fresh["example"],
            "metrics_headline": {
                k: fresh["metrics"][k]
                for k in (
                    "gorilla_plus_address",
                    "smear_gorilla_address",
                    "plus3_address",
                    "pose_gorilla_address",
                    "t4_address",
                    "emit_catalog_gold_seen",
                    "emit_catalog_recon_gorilla",
                    "icl_mirror_address",
                )
            },
        },
    }
    Path(args.out).write_text(json.dumps(out, indent=2))
    print(json.dumps({"overall": overall, "audit": audit, "per_seed": per_seed, "fresh": out["fresh_seed"]["overall"], "fresh_holds": fresh_holds, "fresh_failed": out["fresh_seed"]["failed_gates"]}, indent=2))
    raise SystemExit(0 if overall == "SLOT_SPINE_PARTIAL_VERIFIED" else 1)


if __name__ == "__main__":
    main()
