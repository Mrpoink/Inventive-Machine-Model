"""Pool jobs & verdict aggregator for Stage 1.11:1 Standing Baseline Stress."""

from __future__ import annotations

import hashlib
import json
import multiprocessing as mp
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from imm_v1_11_1_stress.run_stress import run_seed_v111
from imm_v1_11_1_stress.stats_utils import exact_wilcoxon_two_sided

GATES_PATH = Path(__file__).resolve().parent / "gates.json"
REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "public" / "data" / "v1_11_1_stress"
DOCS_DIR = REPO_ROOT / "docs"
NUMBERS_PATH = DOCS_DIR / "v1_11_1-stress-numbers.json"
VERDICT_PATH = DOCS_DIR / "v1_11_1-stress-verdict.md"


def load_gates() -> dict[str, Any]:
    return json.loads(GATES_PATH.read_text())


def gate_sha256() -> str:
    return hashlib.sha256(GATES_PATH.read_bytes()).hexdigest()


def seed_json_path(seed: int, repeat: bool = False, smoke: bool = False) -> Path:
    if smoke:
        return DATA_DIR / f"seed_{seed}_smoke.json"
    if repeat:
        return DATA_DIR / f"seed_{seed}_repeat.json"
    return DATA_DIR / f"seed_{seed}.json"


def _pool_worker(args: tuple[int, bool, str]) -> dict[str, Any]:
    seed, repeat, device = args
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[k] = "1"
    os.environ["PYTHONHASHSEED"] = "0"
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

    res = run_seed_v111(seed=seed, repeat=repeat, device=device)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    seed_json_path(seed, repeat=repeat, smoke=False).write_text(json.dumps(res, indent=2) + "\n")
    imm = res["results"]["1.11-IMM-Baseline"]["slices"]
    return {
        "seed": int(seed),
        "repeat": bool(repeat),
        "wall_clock_s": res["wall_clock_s"],
        "s1_all": imm["S1"]["all"]["acc"],
        "s2_all": imm["S2"]["all"]["acc"],
        "s3_ctx": imm["S3"]["contextual"]["acc"],
        "s4_q": imm["S4"]["pytrace_query"]["acc"],
    }


def aggregate_and_judge(gates: dict[str, Any]) -> dict[str, Any]:
    seeds = [int(s) for s in gates["seeds"]]
    records = [json.loads(seed_json_path(s).read_text()) for s in seeds]
    rep = json.loads(seed_json_path(int(gates["repeat_seed"]), repeat=True).read_text())
    base = json.loads(seed_json_path(int(gates["repeat_seed"]), repeat=False).read_text())
    blind = json.loads(seed_json_path(int(gates["blind_seed"]), repeat=False).read_text())

    rep_gap = abs(
        rep["results"]["1.11-IMM-Baseline"]["slices"]["S1"]["all"]["acc"]
        - base["results"]["1.11-IMM-Baseline"]["slices"]["S1"]["all"]["acc"]
    )

    arms = ["0p-Majority", "0p-ActionMarginal", "1.11-GatedDeltaNet-Fair", "1.11-CausalTF-RoPE-Fair", "1.11-IMM-Baseline"]
    summary: dict[str, Any] = {}
    for arm in arms:
        s1 = [r["results"][arm]["slices"]["S1"]["all"]["acc"] for r in records]
        s2 = [r["results"][arm]["slices"]["S2"]["all"]["acc"] for r in records]
        s3 = [r["results"][arm]["slices"]["S3"]["contextual"]["acc"] for r in records]
        s4 = [r["results"][arm]["slices"]["S4"]["pytrace_query"]["acc"] for r in records]
        ece = [r["results"][arm]["xray"]["ece_calibration"]["overall"] for r in records]
        summary[arm] = {
            "S1_all_mean": float(np.mean(s1)),
            "S1_all_std": float(np.std(s1, ddof=1)),
            "S2_all_mean": float(np.mean(s2)),
            "S2_all_std": float(np.std(s2, ddof=1)),
            "S3_ctx_mean": float(np.mean(s3)),
            "S3_ctx_std": float(np.std(s3, ddof=1)),
            "S4_query_mean": float(np.mean(s4)),
            "S4_query_std": float(np.std(s4, ddof=1)),
            "ece_overall_mean": float(np.mean(ece)),
        }

    imm_s1 = [r["results"]["1.11-IMM-Baseline"]["slices"]["S1"]["all"]["acc"] for r in records]
    imm_s2 = [r["results"]["1.11-IMM-Baseline"]["slices"]["S2"]["all"]["acc"] for r in records]
    wilcoxon_vs_dn = {
        "S1_p": exact_wilcoxon_two_sided([a - b for a, b in zip(imm_s1, [r["results"]["1.11-GatedDeltaNet-Fair"]["slices"]["S1"]["all"]["acc"] for r in records])]),
        "S2_p": exact_wilcoxon_two_sided([a - b for a, b in zip(imm_s2, [r["results"]["1.11-GatedDeltaNet-Fair"]["slices"]["S2"]["all"]["acc"] for r in records])]),
    }

    numbers = {
        "stage": gates["stage"],
        "gate_hash": gate_sha256(),
        "public_beat_claim": False,
        "is_general_model": False,
        "n_main_seeds": len(seeds),
        "repeat_gap": float(rep_gap),
        "blind_seed_8": blind["results"]["1.11-IMM-Baseline"]["slices"],
        "summary": summary,
        "wilcoxon_vs_dn": wilcoxon_vs_dn,
    }
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    NUMBERS_PATH.write_text(json.dumps(numbers, indent=2) + "\n")
    VERDICT_PATH.write_text(
        "# Stage 1.11:1 Standing Baseline Stress Verdict\n\n"
        f"- **Repeat gap:** `{rep_gap:.1e}`\n"
        f"- **1.11-IMM-Baseline (`S1 / S2 / S3_ctx / S4`):** "
        f"`{summary['1.11-IMM-Baseline']['S1_all_mean']:.4f} / {summary['1.11-IMM-Baseline']['S2_all_mean']:.4f} / "
        f"{summary['1.11-IMM-Baseline']['S3_ctx_mean']:.4f} / {summary['1.11-IMM-Baseline']['S4_query_mean']:.4f}`\n"
    )
    return numbers


def run_pool(workers: int = 4, device: str = "cuda:0") -> dict[str, Any]:
    gates = load_gates()
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    jobs = [(int(s), False, device) for s in gates["seeds"]] + [(int(gates["repeat_seed"]), True, device), (int(gates["blind_seed"]), False, device)]
    t0 = time.perf_counter()
    ctx = mp.get_context("spawn")
    results = []
    with ProcessPoolExecutor(max_workers=int(workers), mp_context=ctx) as ex:
        for out in ex.map(_pool_worker, jobs):
            print(json.dumps({"pool_done": out}), flush=True)
            results.append(out)
    wall = float(time.perf_counter() - t0)
    (DATA_DIR / "pool_meta.json").write_text(json.dumps({"wall_clock_seconds": wall, "results": results}, indent=2) + "\n")
    return {"pool_wall_seconds": wall, "numbers": aggregate_and_judge(gates)}
