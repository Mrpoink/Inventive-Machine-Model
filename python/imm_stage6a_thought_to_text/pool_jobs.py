"""Parallel GPU 1 spawn pool runner for Stage 6a Deterministic Thought-to-Text Decoder."""

from __future__ import annotations

import json
import multiprocessing as mp
import os
import time
from typing import Any

import torch

from imm_stage4a_rls.model import set_device
from imm_stage6a_thought_to_text.campaign import DATA_DIR, _seed_path, load_gates, run_seed

MAX_WORKERS = 3


def _worker(args: tuple[int, bool]) -> dict[str, Any]:
    seed, repeat = args
    os.environ["CUDA_VISIBLE_DEVICES"] = "1"
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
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
        "joint_hs_p2_all": res["arms"]["joint_posmlp"]["modes"]["persistent"]["held_seen"]["p2_all"]["acc"],
        "joint_hs_e2e": res["arms"]["joint_posmlp"]["thought_to_text"]["held_seen"]["p2_all"]["e2e_state_acc"],
        "ar_hs_e2e": res["arms"]["detached_prefix_ar"]["thought_to_text"]["held_seen"]["p2_all"]["e2e_state_acc"],
        "fsq_hs_e2e": res["arms"]["detached_prefix_ar_fsq_verified"]["thought_to_text"]["held_seen"]["p2_all"]["e2e_state_acc"],
        "fsq_hn_e2e": res["arms"]["detached_prefix_ar_fsq_verified"]["thought_to_text"]["held_novel"]["p2_all"]["e2e_state_acc"],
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
    with ctx.Pool(processes=MAX_WORKERS) as pool:
        for out in pool.imap_unordered(_worker, jobs):
            print(json.dumps({"pool_done": out}), flush=True)
            results.append(out)
    wall = float(time.perf_counter() - t0)
    (DATA_DIR / "pool_meta.json").write_text(
        json.dumps({"wall_clock_seconds": wall, "max_workers": MAX_WORKERS, "results": results}, indent=2) + "\n"
    )
    return {"pool_wall_seconds": wall, "n_jobs": len(results)}
