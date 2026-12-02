"""Picklable spawn workers for the Stage-2b multi-seed GPU pool.

Must live outside `__main__` so ProcessPoolExecutor(spawn) can unpickle
the worker under `imm_stage2b_twoview.pool_jobs`.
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

    from imm_stage2b_twoview.campaign import SEED_DIR, require_preregistered, run_seed
    from imm_stage2b_twoview.model import device_report, get_device, set_device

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

    coupled = record["arms"]["twoview_coupled"]
    detached = record["arms"]["twoview_detached"]
    summary = {
        "seed": int(seed),
        "repeat": bool(repeat),
        "seconds": record["seconds"],
        "compute": record.get("compute") or device_report(),
        "coupled_role": coupled["held"]["role_acc"],
        "coupled_hard_next": coupled["held"]["hard_next"],
        "coupled_nll": coupled["held"]["nll"],
        "coupled_birth_fixed": coupled["regimes"]["fixed_distractor"]["birth"]["rate"],
        "coupled_adv_mod": coupled["binding"]["adv_role_mod"],
        "detached_role": detached["held"]["role_acc"],
        "detached_hard_next": detached["held"]["hard_next"],
        "detached_nll": detached["held"]["nll"],
        "detached_birth_fixed": detached["regimes"]["fixed_distractor"]["birth"]["rate"],
        "detached_adv_mod": detached["binding"]["adv_role_mod"],
        "path": str(path),
    }
    print(json.dumps(summary), flush=True)
    return summary
