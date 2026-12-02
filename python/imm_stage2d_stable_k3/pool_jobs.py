"""Picklable spawn workers for Stage 2d Stable-Matrix multi-seed GPU pool."""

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


def _light_vram_wait(max_wait_s: int = 30) -> dict:
    """Optional short wait if GPU is momentarily busy (no 2.5GiB sharing guard)."""
    import torch

    waited = 0
    while waited < max_wait_s:
        free, total = torch.cuda.mem_get_info()
        if int(free) > 512 * 1024**2:
            return {"free_bytes": int(free), "total_bytes": int(total), "waited_seconds": waited}
        time.sleep(2)
        waited += 2
    free, total = torch.cuda.mem_get_info()
    return {"free_bytes": int(free), "total_bytes": int(total), "waited_seconds": waited}


def score_seed_job(job: tuple[int, bool]) -> dict:
    """Train + score one seed (or seed-51 repeat) on cuda:0."""
    _pin_worker_env()
    seed, repeat = job

    import torch

    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass

    from imm_stage2d_stable_k3.campaign import SEED_DIR, require_preregistered, run_seed
    from imm_stage2d_stable_k3.model import device_report, get_device, set_device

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

    vram = _light_vram_wait()
    gates = require_preregistered()
    started = time.time()
    record = run_seed(int(seed), gates, scored=True)
    record["repeat"] = bool(repeat)
    record["seconds"] = time.time() - started
    record["vram_wait"] = vram
    path.write_text(json.dumps(record, indent=2, sort_keys=True))

    s1 = record["arms"]["s1_stable_matrix_k3"]
    s2 = record["arms"]["s2_stable_matrix_k3_recon"]
    summary = {
        "seed": int(seed),
        "repeat": bool(repeat),
        "seconds": record["seconds"],
        "path": str(path),
        "peak_vram_bytes": record.get("peak_vram_bytes"),
        "vram_wait": vram,
        "compute": device_report(),
        "s1_role": s1["held"]["role_acc"],
        "s1_hard_next": s1["held"]["hard_next"],
        "s1_nll": s1["held"]["nll"],
        "s2_role": s2["held"]["role_acc"],
        "s2_hard_next": s2["held"]["hard_next"],
        "s2_nll": s2["held"]["nll"],
    }
    return summary