"""Parallel GPU 0 spawn pool runner for Stage 7a Coding Mechanics Suite."""

from __future__ import annotations

import json
import multiprocessing as mp
import os
import time
from typing import Any

import torch

from imm_stage7a_code_syntax_exec.campaign import DATA_DIR, _seed_path, load_gates, run_seed
from imm_stage7a_code_syntax_exec.models import MODEL_NAMES, set_device


def _worker(args: tuple[int, bool]) -> dict[str, Any]:
    seed, repeat = args
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"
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
        "peak_vram_mib": float(res["peak_vram_bytes"] / (1024 * 1024)),
        "dyck_ood_closing_acc": {
            m: round(res["models"][m]["dyck"]["ood_test"]["closing_acc"], 4) for m in MODEL_NAMES
        },
        "pytrace_ood_acc": {
            m: round(res["models"][m]["pytrace"]["ood_test"]["overall_acc"], 4) for m in MODEL_NAMES
        },
    }


def run_pool() -> dict[str, Any]:
    gates = load_gates()
    max_workers = int(gates["max_workers"])
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    jobs: list[tuple[int, bool]] = [(int(s), False) for s in gates["seeds"]]
    jobs.append((int(gates["repeat_seed"]), True))
    jobs.append((int(gates["blind_seed"]), False))

    t0 = time.perf_counter()
    ctx = mp.get_context("spawn")
    results = []
    with ctx.Pool(processes=max_workers) as pool:
        for out in pool.imap_unordered(_worker, jobs):
            print(json.dumps({"pool_done": out}), flush=True)
            results.append(out)
    wall = float(time.perf_counter() - t0)
    (DATA_DIR / "pool_meta.json").write_text(
        json.dumps({"wall_clock_seconds": wall, "max_workers": max_workers, "results": results}, indent=2) + "\n"
    )
    return {"pool_wall_seconds": wall, "n_jobs": len(results)}
