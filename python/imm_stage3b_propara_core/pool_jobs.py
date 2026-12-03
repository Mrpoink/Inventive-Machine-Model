"""Picklable spawn workers for Stage 3b ProPara Core (GPU 0, max_workers=4)."""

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
    _pin_worker_env()
    seed, repeat = job

    import torch

    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass

    from imm_stage3b_propara_core.campaign import SEED_DIR, require_preregistered, run_seed
    from imm_stage3b_propara_core.model import device_report, get_device, set_device

    set_device("cuda:0")
    if not torch.cuda.is_available() or get_device().type != "cuda":
        raise RuntimeError(f"worker seed={seed} not on CUDA")

    SEED_DIR.mkdir(parents=True, exist_ok=True)
    name = f"seed_{int(seed)}_repeat.json" if repeat else f"seed_{int(seed)}.json"
    path = SEED_DIR / name
    if path.exists():
        return {"seed": int(seed), "repeat": bool(repeat), "skipped": True, "path": str(path)}

    gates = require_preregistered()
    started = time.time()
    record = run_seed(int(seed), gates, scored=True)
    record["repeat"] = bool(repeat)
    record["seconds"] = time.time() - started
    path.write_text(json.dumps(record, indent=2, sort_keys=True))

    zm = record["arms"]["stable_zerometa"]["metrics"]["slices"]
    gc = record["arms"]["stable_gated_coupling"]["metrics"]["slices"]
    return {
        "seed": int(seed),
        "repeat": bool(repeat),
        "seconds": record["seconds"],
        "peak_vram_bytes": record["peak_vram_bytes"],
        "compute": device_report(),
        "zerometa_overall_acc": zm["overall"]["acc"],
        "zerometa_held_acc": zm["held"]["acc"],
        "gated_overall_acc": gc["overall"]["acc"],
        "gated_held_acc": gc["held"]["acc"],
    }
