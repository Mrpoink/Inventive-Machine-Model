"""Parallel GPU 1 ProcessPoolExecutor (spawn, max_workers=3) for Stage 8b."""

from __future__ import annotations

import json
import multiprocessing as mp
import os
import time
from concurrent.futures import ProcessPoolExecutor
from typing import Any

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

from imm_stage4a_rls.model import set_device
from imm_stage8b_drift_haystack.campaign import DATA_DIR, _seed_path, load_gates, run_seed

MAX_WORKERS = 3


def _worker(args: tuple[int, bool]) -> dict[str, Any]:
    seed, repeat = args
    os.environ["CUDA_VISIBLE_DEVICES"] = "1"
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    import torch
    torch.set_num_threads(1)

    set_device("cuda:0")
    res = run_seed(seed=seed, repeat=repeat)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    _seed_path(seed, repeat=repeat).write_text(json.dumps(res, indent=2) + "\n")
    return {
        "seed": int(seed),
        "repeat": bool(repeat),
        "wall_clock_s": res["wall_clock_s"],
        "peak_vram_bytes": res["peak_vram_bytes"],
        "p1_unseen_surp_settled_acc": res["protocol1"]["unseen"]["rls_surprise_forget"]["post_flip_settled"]["acc"],
        "p1_unseen_stat_settled_acc": res["protocol1"]["unseen"]["rls_static"]["post_flip_settled"]["acc"],
        "p2_bonf_f1": res["protocol2"]["bonferroni_mahalanobis_manager"]["detection"]["f1"],
        "p2_naive_f1": res["protocol2"]["naive_stage4a_manager"]["detection"]["f1"],
        "p3_e_obs_it_route_acc": res["protocol3"]["rls_e_obs_it_router"]["it_routing_acc_final"],
        "p3_e_obs_dist_acc": res["protocol3"]["rls_e_obs_it_router"]["slices"]["distractor_all"]["acc"],
        "p3_recency_dist_acc": res["protocol3"]["rls_recency_heuristic"]["slices"]["distractor_all"]["acc"],
    }


def run_pool() -> dict[str, Any]:
    gates = load_gates()
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    jobs: list[tuple[int, bool]] = [(int(s), False) for s in gates["seeds"]]
    jobs.append((int(gates["repeat_seed"]), True))
    jobs.append((int(gates["blind_seed"]), False))

    t0 = time.perf_counter()
    ctx = mp.get_context("spawn")
    results = []
    with ProcessPoolExecutor(max_workers=MAX_WORKERS, mp_context=ctx) as ex:
        for out in ex.map(_worker, jobs):
            print(json.dumps({"pool_done": out}), flush=True)
            results.append(out)
    wall = float(time.perf_counter() - t0)
    (DATA_DIR / "pool_meta.json").write_text(
        json.dumps({"wall_clock_seconds": wall, "max_workers": MAX_WORKERS, "results": results}, indent=2) + "\n"
    )
    return {"pool_wall_seconds": wall, "n_jobs": len(results)}
