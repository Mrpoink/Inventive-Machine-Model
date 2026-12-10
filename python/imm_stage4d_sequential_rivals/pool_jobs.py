"""Parallel GPU 1 spawn pool runner (max_workers=3) for Stage 4d Sequential Rivals + BayesCal."""

from __future__ import annotations

import json
import multiprocessing as mp
import os
import time
from typing import Any

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

from imm_stage4d_sequential_rivals.campaign import DATA_DIR, _seed_path, load_gates, run_seed
from imm_stage4d_sequential_rivals.model import set_device

MAX_WORKERS = 3


def _worker(args: tuple[int, bool]) -> dict[str, Any]:
    seed, repeat = args
    os.environ["CUDA_VISIBLE_DEVICES"] = "1"
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    set_device("cuda:0")
    res = run_seed(seed=seed, repeat=repeat)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    _seed_path(seed, repeat=repeat).write_text(json.dumps(res, indent=2) + "\n")
    return {
        "seed": int(seed),
        "repeat": bool(repeat),
        "wall_clock_s": res["wall_clock_s"],
        "peak_vram_bytes": res["peak_vram_bytes"],
        "dn_hs_concat_p2_t0": res["arms"]["gated_deltanet"]["modes"]["concat"]["held_seen"]["p2_t0"]["acc"],
        "ttt_hs_concat_p2_t0": res["arms"]["ttt_linear"]["modes"]["concat"]["held_seen"]["p2_t0"]["acc"],
        "rls_kappa": res["arms"]["rls_obs_bayescal"]["bayescal_calibration"]["kappa"],
        "rls_hs_bc_p2_t0": res["arms"]["rls_obs_bayescal"]["modes"]["persistent_bayescal"]["held_seen"]["p2_t0"]["acc"],
        "rls_hs_bc_p2_t0_nll": res["arms"]["rls_obs_bayescal"]["modes"]["persistent_bayescal"]["held_seen"]["p2_t0"]["nll"],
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
