"""Picklable spawn workers for Stage 3b ProPara RLS Invention (GPU 1, max_workers=3)."""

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


def score_seed_job(job: tuple[int, bool]) -> dict:
    _pin_worker_env()
    seed, repeat = job

    import torch

    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass

    from imm_stage3b_propara_rls.campaign import SEED_DIR, require_preregistered, run_seed
    from imm_stage3b_propara_rls.model import device_report, get_device, set_device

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

    off = record["modes"]["rls_off"]["metrics"]["slices"]
    ep = record["modes"]["rls_on_episodic"]["metrics"]["slices"]
    per = record["modes"]["rls_on_persistent"]["metrics"]["slices"]
    return {
        "seed": int(seed),
        "repeat": bool(repeat),
        "seconds": record["seconds"],
        "peak_vram_bytes": record["peak_vram_bytes"],
        "compute": device_report(),
        "rls_off_held_acc": off["held"]["acc"],
        "rls_ep_held_acc": ep["held"]["acc"],
        "rls_per_held_acc": per["held"]["acc"],
        "mdl_auroc_t1": record["modes"]["rls_on_persistent"]["mdl"].get("step_t_ge_1_mdl_auroc"),
    }
