"""Picklable spawn workers for Stage-3a multi-seed GPU pool on RTX 3060."""

from __future__ import annotations

import json
import os
import time


def _pin_worker_env() -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = "1"
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ.setdefault("IMM_DEVICE", "cuda:0")


def _wait_vram_or_sleep(min_gb: float = 2.5, sleep_s: float = 5.0) -> float:
    """Require free VRAM before seed work (share GPU 1 with Worker B)."""
    import torch

    from imm_stage3a_realworld.model import free_vram_gb, set_device

    set_device("cuda:0")
    while True:
        free = free_vram_gb()
        if free >= float(min_gb):
            return free
        time.sleep(float(sleep_s))


def score_seed_job(job: tuple[int, bool]) -> dict:
    """Train + score one seed (or seed-51 repeat) on cuda:0 under CUDA_VISIBLE_DEVICES=1."""
    _pin_worker_env()
    seed, repeat = job

    import torch

    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass

    from imm_stage3a_realworld.campaign import SEED_DIR, load_gates, require_preregistered, run_seed
    from imm_stage3a_realworld.model import device_report, get_device, set_device

    gates = require_preregistered()
    _wait_vram_or_sleep(float(gates["min_free_vram_gb"]), float(gates["vram_retry_sleep_s"]))
    set_device("cuda:0")
    if not torch.cuda.is_available() or get_device().type != "cuda":
        raise RuntimeError(f"worker seed={seed} not on CUDA")

    SEED_DIR.mkdir(parents=True, exist_ok=True)
    name = f"seed_{int(seed)}_repeat.json" if repeat else f"seed_{int(seed)}.json"
    path = SEED_DIR / name
    if path.exists():
        return {
            "seed": int(seed),
            "repeat": bool(repeat),
            "skipped": True,
            "path": str(path),
            "compute": device_report(),
        }

    started = time.time()
    record = run_seed(int(seed), gates, scored=True)
    record["repeat"] = bool(repeat)
    record["seconds"] = time.time() - started
    path.write_text(json.dumps(record, indent=2, sort_keys=True, default=str))

    winner = record["winner"]
    summary = {
        "seed": int(seed),
        "repeat": bool(repeat),
        "seconds": record["seconds"],
        "compute": record.get("compute") or device_report(),
        "winner": winner,
        "winner_primary": record["winner_primary"],
        "imm_acc": record["arms"]["imm_allcrutches"]["metrics"]["slices"]["overall"]["acc"],
        "imm_held_acc": record["arms"]["imm_allcrutches"]["metrics"]["slices"]["held"]["acc"],
        "unf_acc": record["arms"]["unfactored"]["metrics"]["slices"]["overall"]["acc"],
        "causal_acc": record["arms"]["causal_tf"]["metrics"]["slices"]["overall"]["acc"],
        "path": str(path),
    }
    print(json.dumps(summary), flush=True)
    return summary
