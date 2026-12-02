"""Runner for PR #74 capacity-matched Unfactored / Causal TF baselines.

Threads are 1. Torch is 2.15. Scored seeds refuse to start until the preregister
names the gate hash.
"""

from __future__ import annotations

import json
import os
import sys
import time

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import numpy as np
import torch

torch.set_num_threads(1)
try:
    torch.set_num_interop_threads(1)
except RuntimeError:
    pass

from imm_nonmultiset_world.world import contains_held, memoryless_mixture, scramble, train_epoch
from imm_stage2_pr74_baselines.audit import audit_sources
from imm_stage2_pr74_baselines.campaign import (
    PREREG_PATH,
    PUBLIC_PATH,
    SEED_DIR,
    gate_hash,
    judge,
    load_gates,
    oracle_ok,
    plumbing,
    pool_seeds,
    require_preregistered,
    run_seed,
    world_identity,
)
from imm_stage2_pr74_baselines.model import (
    BASIN_TAU,
    CausalTransformer,
    SlotDelta,
    UnfactoredEncoder,
    assert_param_band,
    param_count,
)


def selfcheck() -> None:
    gates = load_gates()
    mix = memoryless_mixture()
    if abs(mix - 17.0 / 64.0) > 1e-12:
        raise SystemExit(f"mixture {mix}")
    if abs(mix - float(gates["memoryless_mixture"])) > 1e-12:
        raise SystemExit("gates mixture drifted")
    identity = world_identity(gates)
    if not identity["world_matches_gates"]:
        raise SystemExit(f"world identity {identity}")
    oracle = oracle_ok(gates)
    if not oracle["pass"]:
        raise SystemExit(f"oracle {oracle}")
    if abs(float(BASIN_TAU) - 0.0975) > 5e-4:
        raise SystemExit(f"basin tau {BASIN_TAU}")
    probe = train_epoch(51, 0)
    if any(contains_held(ep["tokens"]) for ep in probe):
        raise SystemExit("held token in train")
    scrambled = scramble(probe[:4], 51)
    for raw, moved in zip(probe[:4], scrambled):
        for step in range(4):
            subj = int(raw["subject_indices"][step])
            if int(raw["tokens"][step][subj]) != int(moved["tokens"][step][subj]):
                raise SystemExit("scramble moved the subject")
    if audit_sources():
        raise SystemExit(f"audit {audit_sources()}")
    encoder = UnfactoredEncoder(ff=int(gates["unfactored"]["ff"]))
    delta = SlotDelta(74, 64)
    peer = CausalTransformer(
        d_model=int(gates["causal_tf"]["d_model"]),
        ff=int(gates["causal_tf"]["ff"]),
        n_layers=int(gates["causal_tf"]["n_layers"]),
        n_heads=int(gates["causal_tf"]["n_head"]),
    )
    unf_n = param_count(encoder) + param_count(delta)
    causal_n = param_count(peer)
    assert_param_band(unf_n, name="unfactored")
    assert_param_band(causal_n, name="causal_tf")
    print(
        json.dumps(
            {
                "ok": True,
                "gate_hash": gate_hash(gates),
                "unfactored_params": unf_n,
                "causal_tf_params": causal_n,
                "basin_tau": float(BASIN_TAU),
                "oracle_min": oracle["min"],
            },
            sort_keys=True,
        )
    )


def _write_seed(record: dict, repeat: bool = False) -> Path:
    SEED_DIR.mkdir(parents=True, exist_ok=True)
    name = f"seed_{record['seed']}_repeat.json" if repeat else f"seed_{record['seed']}.json"
    path = SEED_DIR / name
    path.write_text(json.dumps(record, sort_keys=True, indent=2))
    return path


def cmd_plumbing() -> None:
    gates = load_gates()
    report = plumbing(gates)
    print(json.dumps(report, sort_keys=True, indent=2))


def cmd_seed(seed: int, scored: bool = True, repeat: bool = False) -> None:
    gates = load_gates() if not scored else require_preregistered()
    record = run_seed(int(seed), gates, scored=scored, repeat=repeat)
    path = _write_seed(record, repeat=repeat)
    print(json.dumps({"wrote": str(path), "seed": seed, "seconds": record["seconds"], "hard_fails": record["hard_fails"]}, sort_keys=True))


def cmd_assemble() -> None:
    gates = load_gates()
    records = []
    for seed in gates["scored_seeds"]:
        path = SEED_DIR / f"seed_{seed}.json"
        if not path.exists():
            raise SystemExit(f"missing {path}")
        records.append(json.loads(path.read_text()))
    pooled = pool_seeds(records, gates)
    verdict = judge(pooled, gates)
    # repeat check
    repeat_path = SEED_DIR / f"seed_{gates['repeat_seed']}_repeat.json"
    repeat_gap = None
    if repeat_path.exists():
        repeat = json.loads(repeat_path.read_text())
        base = next(r for r in records if r["seed"] == int(gates["repeat_seed"]))
        repeat_gap = abs(float(base["arms"]["unfactored"]["primary"]) - float(repeat["arms"]["unfactored"]["primary"]))
        if repeat_gap > 1e-4:
            verdict["overall"] = "FAIL"
            verdict["hard_fails"] = list(verdict.get("hard_fails", [])) + ["repeat_mismatch"]
    blind = None
    blind_path = SEED_DIR / f"seed_{gates['blind_seed']}.json"
    if blind_path.exists():
        blind = json.loads(blind_path.read_text())
    payload = {
        "gate_hash": gate_hash(gates),
        "pooled": pooled,
        "verdict": verdict,
        "repeat_gap": repeat_gap,
        "blind": {
            "unfactored": blind["arms"]["unfactored"] if blind else None,
            "causal_tf": blind["arms"]["causal_tf"] if blind else None,
        }
        if blind
        else None,
        "seeds": [rec["seed"] for rec in records],
        "public_beat_claim": False,
        "is_general_model": False,
        "machine": "local BigDaddysUbuntuMachine",
        "torch": torch.__version__,
    }
    PUBLIC_PATH.parent.mkdir(parents=True, exist_ok=True)
    PUBLIC_PATH.write_text(json.dumps(payload, sort_keys=True, indent=2))
    print(json.dumps({"wrote": str(PUBLIC_PATH), "overall": verdict["overall"]}, sort_keys=True))


def main(argv: list[str]) -> None:
    if len(argv) < 2:
        raise SystemExit("usage: python -m imm_stage2_pr74_baselines {selfcheck,plumbing,seed,blind,repeat,assemble}")
    cmd = argv[1]
    if cmd == "selfcheck":
        selfcheck()
        return
    if cmd == "plumbing":
        cmd_plumbing()
        return
    if cmd == "seed":
        if len(argv) < 3:
            raise SystemExit("seed <N>")
        cmd_seed(int(argv[2]), scored=True, repeat=False)
        return
    if cmd == "blind":
        gates = require_preregistered()
        cmd_seed(int(gates["blind_seed"]), scored=True, repeat=False)
        return
    if cmd == "repeat":
        gates = require_preregistered()
        cmd_seed(int(gates["repeat_seed"]), scored=True, repeat=True)
        return
    if cmd == "assemble":
        cmd_assemble()
        return
    raise SystemExit(f"unknown command {cmd}")


if __name__ == "__main__":
    main(sys.argv)
