"""Smoke runner, 1-worker pool runner, and CPU read-only aggregator for Stage 1.13:3 & 1.13:4."""

from __future__ import annotations

import json
import multiprocessing as mp
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import torch

from imm_v1_13_wu_sidecar.cache_hfinal import ensure_caches
from imm_v1_13_wu_sidecar.stats_utils import (
    DOCS_DIR,
    PACKAGE_DIR,
    SEED_DIR,
    configure_determinism,
    device_report,
    exact_wilcoxon_two_sided,
    gate_sha256,
    load_gates,
    max_abs_record_diff,
    seed_everything,
    verify_zero_oracle_ast,
    write_json_atomic,
)
from imm_v1_13_wu_sidecar.train_and_knockout import run_seed_1_13

MAX_WORKERS = 1


def _seed_path(seed: int, repeat: bool = False, smoke: bool = False) -> Path:
    if smoke:
        return SEED_DIR / f"seed_{int(seed)}_smoke.json"
    suf = "_repeat" if repeat else ""
    return SEED_DIR / f"seed_{int(seed)}{suf}.json"


def run_seed(seed: int, repeat: bool = False, device_str: str = "cuda:0") -> dict[str, Any]:
    dev = configure_determinism(device_str)
    seed_everything(seed)
    gates = load_gates()
    ensure_caches(dev)

    code_files = [
        PACKAGE_DIR / "models.py",
        PACKAGE_DIR / "prose_p4_world.py",
        PACKAGE_DIR / "train_and_knockout.py",
    ]
    ast_violations = verify_zero_oracle_ast(code_files)
    if ast_violations:
        raise RuntimeError(f"Zero-Oracle AST violations: {ast_violations}")

    res = run_seed_1_13(seed=int(seed), gates=gates, repeat=repeat, device=dev)
    res["compute"] = device_report(dev)
    res["xray_diagnostics"]["zero_oracle_ast_violations"] = ast_violations
    return res


def run_smoke(device_str: str = "cuda:0") -> Path:
    gates = load_gates()
    seed = int(gates["plumbing_seed"])
    res = run_seed(seed=seed, repeat=False, device_str=device_str)
    out_p = _seed_path(seed, repeat=False, smoke=True)
    write_json_atomic(out_p, res)
    print(json.dumps({"smoke_done": str(out_p), "wall_clock_s": res["wall_clock_s"]}, indent=2), flush=True)
    return out_p


def _worker(args: tuple[int, bool, str]) -> dict[str, Any]:
    seed, repeat, device_str = args
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "1")
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    os.environ["PYTHONHASHSEED"] = "0"
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[k] = "1"
    torch.set_num_threads(1)

    res = run_seed(seed=seed, repeat=repeat, device_str=device_str)
    write_json_atomic(_seed_path(seed, repeat=repeat, smoke=False), res)
    return {
        "seed": int(seed),
        "repeat": bool(repeat),
        "wall_clock_s": res["wall_clock_s"],
        "r0_p1": res["arms"]["1.13-IMM-Sidecar-R0"]["p1"]["text_acc"],
        "r1_p1": res["arms"]["1.13-IMM-Sidecar-R1"]["p1"]["text_acc"],
        "r4_p4": res["arms"]["1.13-IMM-Sidecar-R4"]["p4"]["consequence_acc"],
        "p3_held": res["task_p3_propara"]["held_acc"],
    }


def run_pool(workers: int = MAX_WORKERS, device_str: str = "cuda:0") -> dict[str, Any]:
    gates = load_gates()
    dev = configure_determinism(device_str)
    ensure_caches(dev)

    jobs = [(int(s), False, device_str) for s in gates["seeds"]] + [
        (int(gates["repeat_seed"]), True, device_str),
        (int(gates["blind_seed"]), False, device_str),
    ]
    t0 = time.perf_counter()
    ctx = mp.get_context("spawn")
    results = []
    with ProcessPoolExecutor(max_workers=int(workers), mp_context=ctx) as ex:
        for out in ex.map(_worker, jobs):
            print(json.dumps({"pool_done": out}), flush=True)
            results.append(out)
    wall = float(time.perf_counter() - t0)
    write_json_atomic(SEED_DIR / "pool_meta.json", {"wall_clock_seconds": wall, "workers": int(workers), "results": results})
    return {"pool_wall_seconds": wall, "n_jobs": len(results), "summary": aggregate_and_judge(gates)}


def _stat_block(vals: list[float]) -> dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }


def aggregate_and_judge(gates: dict[str, Any] | None = None) -> dict[str, Any]:
    g = gates if gates is not None else load_gates()
    seeds = [int(s) for s in g["seeds"]]
    records = [json.loads(_seed_path(s).read_text()) for s in seeds]
    rep = json.loads(_seed_path(int(g["repeat_seed"]), repeat=True).read_text())
    base = json.loads(_seed_path(int(g["repeat_seed"]), repeat=False).read_text())
    blind = json.loads(_seed_path(int(g["blind_seed"]), repeat=False).read_text())

    pool_meta_p = SEED_DIR / "pool_meta.json"
    pool_meta = json.loads(pool_meta_p.read_text()) if pool_meta_p.exists() else {}
    rep_gap = float(max_abs_record_diff(base, rep))

    arms_summary: dict[str, Any] = {}
    for arm in records[0]["arms"]:
        entry: dict[str, Any] = {"params": records[0]["arms"][arm]["params"]}
        for pk in ("p1", "p2", "p4"):
            if pk in records[0]["arms"][arm]:
                entry[pk] = {
                    mk: _stat_block([float(r["arms"][arm][pk][mk]) for r in records])
                    for mk in records[0]["arms"][arm][pk]
                    if isinstance(records[0]["arms"][arm][pk][mk], (int, float)) and mk != "n"
                }
        for ek in ("standalone_gen_chat_ppl_drift_pct", "zero_mem_ppl_drift_pct", "extra_context_tokens", "r2_low_conf_poison_rate", "r3_abstention_precision"):
            if ek in records[0]["arms"][arm]:
                entry[ek] = _stat_block([float(r["arms"][arm][ek]) for r in records])
        arms_summary[arm] = entry

    wilcoxon_vs_gdn: dict[str, Any] = {}
    for mode in ("R0", "R1", "R3"):
        imm_k, gdn_k = f"1.13-IMM-Sidecar-{mode}", f"1.13-GatedDeltaNet-Sidecar-{mode}"
        wilcoxon_vs_gdn[mode] = {}
        for pk, mk in (("p1", "text_acc"), ("p2", "text_acc"), ("p4", "consequence_acc")):
            iv = [float(r["arms"][imm_k][pk][mk]) for r in records]
            gv = [float(r["arms"][gdn_k][pk][mk]) for r in records]
            wilcoxon_vs_gdn[mode][f"{pk}_{mk}"] = {
                "imm_mean": float(np.mean(iv)),
                "gdn_mean": float(np.mean(gv)),
                "mean_diff": float(np.mean([a - b for a, b in zip(iv, gv)])),
                "p_two_sided": float(exact_wilcoxon_two_sided(iv, gv)),
            }

    p3_summary = {
        "params": records[0]["task_p3_propara"]["params"],
        **{
            k: _stat_block([float(r["task_p3_propara"][k]) for r in records])
            for k in ("overall_acc", "held_acc", "held_nll", "held_macro_f1", "mdl_auroc", "snr_state_over_phrasing", "e_obs_erank")
        },
    }

    numbers = {
        "stage": g["stage"],
        "gate_hash": gate_sha256(),
        "public_beat_claim": False,
        "is_general_model": False,
        "n_main_seeds": len(seeds),
        "seeds": seeds,
        "pool_wall_seconds": float(pool_meta.get("wall_clock_seconds", 0.0)),
        "repeat_gap": rep_gap,
        "arms_summary": arms_summary,
        "wilcoxon_imm_vs_gdn": wilcoxon_vs_gdn,
        "task_p3_summary": p3_summary,
        "blind_seed_8": {
            "r0_p1": blind["arms"]["1.13-IMM-Sidecar-R0"]["p1"]["text_acc"],
            "r1_p1": blind["arms"]["1.13-IMM-Sidecar-R1"]["p1"]["text_acc"],
            "r4_p4": blind["arms"]["1.13-IMM-Sidecar-R4"]["p4"]["consequence_acc"],
            "p3_held": blind["task_p3_propara"]["held_acc"],
        },
    }
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    write_json_atomic(DOCS_DIR / "v1.13-wu-sidecar-numbers.json", numbers)
    return numbers
