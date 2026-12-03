"""Parallel GPU 1 spawn pool runner for Stage 3c ProPara E_obs-Filtered RLS."""

from __future__ import annotations

import json
import multiprocessing as mp
import os
import time
from typing import Any

from imm_stage3b_propara_rls.model import set_device
from imm_stage3c_propara_obs_rls.campaign import SEED_DIR, _seed_path, load_gates, run_seed

MAX_WORKERS = 3


def _worker(args: tuple[int, bool]) -> dict[str, Any]:
    seed, repeat = args
    os.environ["CUDA_VISIBLE_DEVICES"] = "1"
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    set_device("cuda:0")
    res = run_seed(seed=seed, repeat=repeat)
    SEED_DIR.mkdir(parents=True, exist_ok=True)
    _seed_path(seed, repeat=repeat).write_text(json.dumps(res, indent=2) + "\n")
    return {
        "seed": int(seed),
        "repeat": bool(repeat),
        "wall_clock_s": res["wall_clock_s"],
        "peak_vram_bytes": res["peak_vram_bytes"],
        "obs_rls_held_per": res["arms"]["obs_rls"]["modes"]["rls_on_persistent"]["metrics"]["slices"]["held"]["acc"],
        "obs_rls_mdl_all": res["arms"]["obs_rls"]["modes"]["rls_on_persistent"]["mdl"]["step_t_ge_1_mdl_auroc"],
        "entm_held_per": res["arms"]["obs_rls_entmasked"]["modes"]["rls_on_persistent"]["metrics"]["slices"]["held"]["acc"],
        "entm_mdl_all": res["arms"]["obs_rls_entmasked"]["modes"]["rls_on_persistent"]["mdl"]["step_t_ge_1_mdl_auroc"],
    }


def run_pool() -> dict[str, Any]:
    gates = load_gates()
    SEED_DIR.mkdir(parents=True, exist_ok=True)
    jobs: list[tuple[int, bool]] = [(int(s), False) for s in gates["scored_seeds"]]
    jobs.append((int(gates["repeat_seed"]), True))
    jobs.append((int(gates["blind_seed"]), False))

    t0 = time.perf_counter()
    ctx = mp.get_context("spawn")
    results = []
    with ctx.Pool(processes=MAX_WORKERS) as pool:
        for out in pool.imap_unordered(_worker, jobs):
            print(json.dumps({"pool_done": out}), flush=True)
            results.append(out)
    wall = float(time.perf_counter() - t0)
    (SEED_DIR / "pool_meta.json").write_text(
        json.dumps({"wall_clock_seconds": wall, "max_workers": MAX_WORKERS, "results": results}, indent=2) + "\n"
    )
    return {"pool_wall_seconds": wall, "n_jobs": len(results)}
