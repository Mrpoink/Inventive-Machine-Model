"""Parallel GPU 0 spawn pool runner (max_workers=4) for Stage 5b FB15k-237."""

from __future__ import annotations

import json
import multiprocessing as mp
import os
import time
from typing import Any

os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

from imm_stage5b_fb15k237.campaign import SEED_DIR, _seed_path, load_gates, run_seed
from imm_stage5b_fb15k237.model import set_device

MAX_WORKERS = 4


def _worker(args: tuple[int, bool]) -> dict[str, Any]:
    seed, repeat = args
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    set_device("cuda:0")
    res = run_seed(seed=seed, repeat=repeat)
    SEED_DIR.mkdir(parents=True, exist_ok=True)
    _seed_path(seed, repeat=repeat).write_text(json.dumps(res, indent=2) + "\n")
    return {
        "seed": int(seed),
        "repeat": bool(repeat),
        "wall_clock_s": res["wall_clock_s"],
        "peak_vram_bytes": res["peak_vram_bytes"],
        "tf_concat_s2_all_filt1": res["models"]["causaltf"]["modes"]["concat_icl"]["s2_all"]["filt_top1"],
        "dn_concat_s2_all_filt1": res["models"]["gated_deltanet"]["modes"]["concat_icl"]["s2_all"]["filt_top1"],
        "rls_bc_s2_all_filt1": res["models"]["set_obs_rls"]["modes"]["persistent_bayescal"]["s2_all"]["filt_top1"],
        "rls_bc_s2_all_nll": res["models"]["set_obs_rls"]["modes"]["persistent_bayescal"]["s2_all"]["nll"],
        "rls_mdl_auroc": res["models"]["set_obs_rls"]["mdl"]["mdl_auroc_nll"],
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
