"""Picklable spawn workers for the Stage-2c knockouts multi-seed GPU pool.

Must live outside `__main__` so ProcessPoolExecutor(spawn) can unpickle
the worker under `imm_stage2c_knockouts_a.pool_jobs`.
"""

from __future__ import annotations

import json
import os
import time


def _pin_worker_env() -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ.setdefault("IMM_DEVICE", "cuda:0")


def score_seed_job(job: tuple[int, bool]) -> dict:
    """Train + score one seed (or seed-51 repeat) on cuda:0. Returns a summary dict."""
    _pin_worker_env()
    seed, repeat = job

    import torch

    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass

    from imm_stage2c_knockouts_a.campaign import SEED_DIR, require_preregistered, run_seed
    from imm_stage2c_knockouts_a.model import device_report, get_device, set_device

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

    gates = require_preregistered()
    started = time.time()
    record = run_seed(int(seed), gates, scored=True)
    record["repeat"] = bool(repeat)
    record["seconds"] = time.time() - started
    path.write_text(json.dumps(record, indent=2, sort_keys=True))

    summary = {
        "seed": int(seed),
        "repeat": bool(repeat),
        "seconds": record["seconds"],
        "peak_vram_bytes": record.get("peak_vram_bytes"),
        "compute": record.get("compute") or device_report(),
        "path": str(path),
        "arms": {},
    }
    for arm_name, arm in record["arms"].items():
        summary["arms"][arm_name] = {
            "role": arm["held"]["role_acc"],
            "hard_next": arm["held"]["hard_next"],
            "nll": arm["held"]["nll"],
            "birth_fixed": arm["regimes"]["fixed_distractor"]["birth"]["rate"],
            "adv_mod": arm["binding"]["adv_role_mod"],
        }
    print(json.dumps(summary), flush=True)
    return summary
