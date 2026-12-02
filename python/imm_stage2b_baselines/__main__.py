"""Runner for Stage 2b random_distractor Unfactored / Causal TF baselines.

Pinned to CUDA_VISIBLE_DEVICES=1 (RTX 3060) as cuda:0. Plumbing seed 209 is a
single process. Scored seeds launch via multiprocessing spawn with max_workers=4.
Scored seeds refuse to start until the preregister names the gate hash.
"""

from __future__ import annotations

import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "1")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ.setdefault("IMM_DEVICE", "cuda:0")

import torch

torch.set_num_threads(1)
try:
    torch.set_num_interop_threads(1)
except RuntimeError:
    pass

from imm_nonmultiset_world.world import contains_held, memoryless_mixture, scramble, train_epoch
from imm_stage2b_baselines.audit import audit_sources
from imm_stage2b_baselines.campaign import (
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
from imm_stage2b_baselines.model import (
    BASIN_TAU,
    CausalTransformer,
    SlotDelta,
    UnfactoredEncoder,
    assert_param_band,
    configure_cuda_determinism,
    param_count,
    resolve_device,
    runtime_gpu_meta,
    seed_torch,
)


def _configure_worker() -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "1")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    os.environ.setdefault("IMM_DEVICE", "cuda:0")
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    configure_cuda_determinism()
    resolve_device("cuda:0")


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
    if str(gates["train_regime"]) != "random_distractor":
        raise SystemExit(f"train_regime {gates['train_regime']}")
    if int(gates["threads"]) != 1:
        raise SystemExit("threads must be 1")
    if int(gates["max_workers"]) != 4:
        raise SystemExit("max_workers must be 4")
    if float(gates["traps"]["scramble_role_max"]) != 0.3:
        raise SystemExit("scramble hard bar must be 0.30")
    meta = runtime_gpu_meta()
    if not meta["is_cuda"]:
        raise SystemExit("selfcheck requires CUDA")
    if meta["gpu_name"] != gates["gpu_name"]:
        raise SystemExit(f"gpu_name mismatch {meta['gpu_name']} vs {gates['gpu_name']}")
    probe = train_epoch(51, 0, regime=str(gates["train_regime"]))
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
    device = resolve_device()
    encoder = UnfactoredEncoder(ff=int(gates["unfactored"]["ff"])).to(device)
    delta = SlotDelta(74, 64).to(device)
    peer = CausalTransformer(
        d_model=int(gates["causal_tf"]["d_model"]),
        ff=int(gates["causal_tf"]["ff"]),
        n_layers=int(gates["causal_tf"]["n_layers"]),
        n_heads=int(gates["causal_tf"]["n_head"]),
    ).to(device)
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
                "train_regime": gates["train_regime"],
                "max_workers": gates["max_workers"],
                "prereg_path": str(PREREG_PATH),
                **meta,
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
    _configure_worker()
    gates = load_gates() if not scored else require_preregistered()
    record = run_seed(int(seed), gates, scored=scored, repeat=repeat)
    path = _write_seed(record, repeat=repeat)
    print(
        json.dumps(
            {
                "wrote": str(path),
                "seed": seed,
                "seconds": record["seconds"],
                "hard_fails": record["hard_fails"],
                "train_regime": record["train_regime"],
                "gpu_name": record.get("gpu_name"),
                "is_cuda": record.get("is_cuda"),
            },
            sort_keys=True,
        )
    )


def _pool_worker(job: dict) -> dict:
    """Spawn worker: one scored seed (or repeat) on the pinned GPU."""
    _configure_worker()
    seed = int(job["seed"])
    repeat = bool(job.get("repeat", False))
    gates = require_preregistered()
    record = run_seed(seed, gates, scored=True, repeat=repeat)
    path = _write_seed(record, repeat=repeat)
    return {
        "wrote": str(path),
        "seed": seed,
        "repeat": repeat,
        "seconds": record["seconds"],
        "hard_fails": record["hard_fails"],
        "gpu_name": record.get("gpu_name"),
        "is_cuda": record.get("is_cuda"),
    }


def cmd_pool() -> None:
    """Multi-seed GPU pool after plumbing + preregister lock. spawn, max_workers=4."""
    gates = require_preregistered()
    max_workers = int(gates["max_workers"])
    if max_workers != 4:
        raise SystemExit("max_workers must be 4")
    jobs = [{"seed": int(seed), "repeat": False} for seed in gates["scored_seeds"]]
    jobs.append({"seed": int(gates["blind_seed"]), "repeat": False})
    jobs.append({"seed": int(gates["repeat_seed"]), "repeat": True})
    # Skip jobs that already have outputs (resume-safe).
    pending = []
    for job in jobs:
        name = f"seed_{job['seed']}_repeat.json" if job["repeat"] else f"seed_{job['seed']}.json"
        if (SEED_DIR / name).exists():
            print(json.dumps({"skip_existing": name}, sort_keys=True))
            continue
        pending.append(job)
    if not pending:
        print(json.dumps({"ok": True, "pending": 0, "max_workers": max_workers}, sort_keys=True))
        return
    ctx = get_context("spawn")
    results = []
    with ProcessPoolExecutor(max_workers=max_workers, mp_context=ctx) as pool:
        futures = {pool.submit(_pool_worker, job): job for job in pending}
        for fut in as_completed(futures):
            job = futures[fut]
            try:
                result = fut.result()
            except Exception as exc:  # noqa: BLE001 — surface worker failures
                raise SystemExit(f"pool worker failed seed={job}: {exc}") from exc
            results.append(result)
            print(json.dumps(result, sort_keys=True), flush=True)
    print(json.dumps({"ok": True, "completed": len(results), "max_workers": max_workers}, sort_keys=True))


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
    repeat_path = SEED_DIR / f"seed_{gates['repeat_seed']}_repeat.json"
    repeat_gap = None
    if repeat_path.exists():
        repeat = json.loads(repeat_path.read_text())
        base = next(r for r in records if r["seed"] == int(gates["repeat_seed"]))
        repeat_gap = abs(
            float(base["arms"]["unfactored"]["primary"])
            - float(repeat["arms"]["unfactored"]["primary"])
        )
        if repeat_gap > float(gates.get("repeat_gap_max", 1e-4)):
            verdict["overall"] = "FAIL"
            verdict["hard_fails"] = list(verdict.get("hard_fails", [])) + ["repeat_mismatch"]
    blind = None
    blind_path = SEED_DIR / f"seed_{gates['blind_seed']}.json"
    if blind_path.exists():
        blind = json.loads(blind_path.read_text())
    meta = runtime_gpu_meta()
    wall = float(sum(float(rec.get("seconds", 0.0)) for rec in records))
    payload = {
        "gate_hash": gate_hash(gates),
        "pooled": pooled,
        "verdict": verdict,
        "repeat_gap": repeat_gap,
        "blind": {
            "unfactored": blind["arms"]["unfactored"] if blind else None,
            "causal_tf": blind["arms"]["causal_tf"] if blind else None,
            "regimes": blind["regimes"] if blind else None,
        }
        if blind
        else None,
        "seeds": [rec["seed"] for rec in records],
        "train_regime": gates["train_regime"],
        "public_beat_claim": False,
        "is_general_model": False,
        "machine": "local BigDaddysUbuntuMachine",
        "torch": torch.__version__,
        "torch_wheel": gates.get("torch_wheel"),
        "max_workers": int(gates["max_workers"]),
        "gpu_name": gates.get("gpu_name"),
        "cuda_version": gates.get("cuda_version"),
        "cuda_visible_devices": gates.get("cuda_visible_devices"),
        "sum_seed_seconds": wall,
        "runtime_gpu_meta": meta,
    }
    PUBLIC_PATH.parent.mkdir(parents=True, exist_ok=True)
    PUBLIC_PATH.write_text(json.dumps(payload, sort_keys=True, indent=2))
    print(json.dumps({"wrote": str(PUBLIC_PATH), "overall": verdict["overall"]}, sort_keys=True))


def main(argv: list[str]) -> None:
    if len(argv) < 2:
        raise SystemExit(
            "usage: python -m imm_stage2b_baselines "
            "{selfcheck,plumbing,seed,blind,repeat,pool,assemble}"
        )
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
    if cmd == "pool":
        cmd_pool()
        return
    if cmd == "assemble":
        cmd_assemble()
        return
    raise SystemExit(f"unknown command {cmd}")


if __name__ == "__main__":
    main(sys.argv)
