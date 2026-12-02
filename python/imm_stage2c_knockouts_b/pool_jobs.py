"""Picklable spawn workers for the Stage-2c K3/K4 multi-seed GPU pool.

Must live outside `__main__` so ProcessPoolExecutor(spawn) can unpickle
the worker under `imm_stage2c_knockouts_b.pool_jobs`.

Shares physical GPU 1 (RTX 3060) with Worker C. Before scoring a seed,
waits until free VRAM >= 2.5 GiB (never OOM).
"""

from __future__ import annotations

import json
import os
import time


VRAM_GUARD_BYTES = int(2.5 * 1024**3)


def _pin_worker_env() -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = "1"
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ.setdefault("IMM_DEVICE", "cuda:0")


def _wait_for_vram(min_free: int = VRAM_GUARD_BYTES) -> dict:
    import torch

    waited = 0
    while True:
        free, total = torch.cuda.mem_get_info()
        if int(free) >= int(min_free):
            return {
                "free_bytes": int(free),
                "total_bytes": int(total),
                "waited_seconds": int(waited),
                "guard_bytes": int(min_free),
            }
        time.sleep(5)
        waited += 5


def score_seed_job(job: tuple[int, bool]) -> dict:
    """Train + score one seed (or seed-51 repeat) on cuda:0 under GPU 1 pin."""
    _pin_worker_env()
    seed, repeat = job

    import torch

    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass

    from imm_stage2c_knockouts_b.campaign import SEED_DIR, require_preregistered, run_seed
    from imm_stage2c_knockouts_b.model import device_report, get_device, set_device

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

    vram = _wait_for_vram()
    gates = require_preregistered()
    started = time.time()
    record = run_seed(int(seed), gates, scored=True)
    record["repeat"] = bool(repeat)
    record["seconds"] = time.time() - started
    record["vram_guard"] = vram
    path.write_text(json.dumps(record, indent=2, sort_keys=True))

    k3 = record["arms"]["k3_no_direct_role_sup"]
    k4 = record["arms"]["k4_no_fixed_ortho_m"]
    summary = {
        "seed": int(seed),
        "repeat": bool(repeat),
        "seconds": record["seconds"],
        "path": str(path),
        "peak_vram_bytes": record.get("peak_vram_bytes"),
        "vram_guard": vram,
        "compute": device_report(),
        "k3_role": k3["held"]["role_acc"],
        "k3_hard_next": k3["held"]["hard_next"],
        "k3_nll": k3["held"]["nll"],
        "k4_role": k4["held"]["role_acc"],
        "k4_hard_next": k4["held"]["hard_next"],
        "k4_nll": k4["held"]["nll"],
        "k4_free_mu_moved": k4.get("free_mu_moved"),
    }
    return summary
