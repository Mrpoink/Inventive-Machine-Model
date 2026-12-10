"""Pool jobs & read-only aggregation for Stage 1.15 Zero-Retrain Diagnostic & Scaling Audit."""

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

from imm_v1_15_diagnostics.runner_1_15 import run_seed_1_15

GATES_PATH = Path(__file__).resolve().parent / "gates.json"
REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "public" / "data" / "v1_15_diagnostics"
DOCS_DIR = REPO_ROOT / "docs"
NUMBERS_PATH = DOCS_DIR / "v1.15-diagnostics-numbers.json"
VERDICT_PATH = DOCS_DIR / "v1.15-diagnostics-verdict.md"

_REPEAT_IGNORE_KEYS = frozenset({
    "wall_clock_s", "ms_per_step", "peak_vram_mib", "repeat",
    "compute", "v112_ckpt_path", "v114_ckpt_path",
})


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

    res = run_seed_1_15(seed=seed, repeat=repeat, device=device)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    seed_json_path(seed, repeat=repeat, smoke=False).write_text(json.dumps(res, indent=2) + "\n")
    return {
        "seed": int(seed),
        "repeat": bool(repeat),
        "wall_clock_s": res["wall_clock_s"],
        "peak_vram_mib": res["peak_vram_mib"],
    }


def _stats(xs: list[float]) -> dict[str, float]:
    arr = np.asarray(xs, dtype=np.float64)
    return {
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }


def _max_numeric_diff(a: Any, b: Any) -> float:
    if isinstance(a, dict) and isinstance(b, dict):
        mx = 0.0
        for k in a:
            if k in _REPEAT_IGNORE_KEYS:
                continue
            if k in b:
                mx = max(mx, _max_numeric_diff(a[k], b[k]))
        return mx
    if isinstance(a, list) and isinstance(b, list):
        return max((_max_numeric_diff(x, y) for x, y in zip(a, b)), default=0.0)
    if isinstance(a, (int, float)) and not isinstance(a, bool) and isinstance(b, (int, float)) and not isinstance(b, bool):
        return float(abs(float(a) - float(b)))
    return 0.0


def aggregate_and_judge(gates: dict[str, Any]) -> dict[str, Any]:
    seeds = [int(s) for s in gates["seeds"]]
    records = [json.loads(seed_json_path(s).read_text()) for s in seeds]
    rep = json.loads(seed_json_path(int(gates["repeat_seed"]), repeat=True).read_text())
    base = json.loads(seed_json_path(int(gates["repeat_seed"]), repeat=False).read_text())
    blind = json.loads(seed_json_path(int(gates["blind_seed"]), repeat=False).read_text())

    rep_gap = _max_numeric_diff(base, rep)
    future_peek_max = max(float(r["future_peek_max"]) for r in records + [rep, blind])
    scramble_gap_max = max(float(r["y_test_scramble_gap"]) for r in records + [rep, blind])
    peak_vram_mib_max = max(float(r.get("peak_vram_mib", 0.0)) for r in records + [rep, blind])
    dominance_all = all(bool(r["stage_1_15_1"]["dominance_passed"]) for r in records + [rep, blind])

    # Summarize 1.15:1 scoreboard across 10 seeds
    by_slice: dict[str, list[dict[str, float]]] = {}
    for r in records:
        for row in r["stage_1_15_1"]["scoreboard"]:
            by_slice.setdefault(row["slice"], []).append(row)
    cols = [
        "0p_Majority", "0p_ActionMarginal", "0p_floor", "CausalTF-RoPE-Fair",
        "GatedDeltaNet-Fair", "T4+N7", "U1+F0", "Bayes_8Drawer", "Bayes_Unbounded",
        "Headroom_Captured_Pct", "Solvable_Headroom_Remaining",
    ]
    scoreboard_summary = [
        {"slice": sl, **{c: _stats([float(row[c]) for row in rows]) for c in cols}}
        for sl, rows in by_slice.items()
    ]
    scoreboard_summary.sort(key=lambda r: r["Solvable_Headroom_Remaining"]["mean"], reverse=True)

    # Summarize 1.15:2
    summary_2a = {}
    for t_s in [str(x) for x in gates["t_sweep"]]:
        arms = list(records[0]["stage_1_15_2"]["audit_2A_stream_length"][t_s]["arms"].keys())
        summary_2a[t_s] = {
            "arms": {
                an: {
                    "overall_acc": _stats([float(r["stage_1_15_2"]["audit_2A_stream_length"][t_s]["arms"][an]["overall_acc"]) for r in records]),
                    "final_quarter_acc": _stats([float(r["stage_1_15_2"]["audit_2A_stream_length"][t_s]["arms"][an]["final_quarter_acc"]) for r in records]),
                }
                for an in arms
            },
            "cond_lambda_max": _stats([float(r["stage_1_15_2"]["audit_2A_stream_length"][t_s]["cond_lambda_max"]) for r in records]),
            "min_eig_lambda": _stats([float(r["stage_1_15_2"]["audit_2A_stream_length"][t_s]["min_eig_lambda"]) for r in records]),
        }

    # Summarize 1.15:3 action blindness & sphere renorm
    sr_keys = list(records[0]["stage_1_15_3"]["sphere_renorm_comparison"].keys())
    ab_keys = list(records[0]["stage_1_15_3"]["s2_action_blindness"].keys())
    summary_1_15_3 = {
        "sphere_renorm_comparison": {k: _stats([float(r["stage_1_15_3"]["sphere_renorm_comparison"][k]) for r in records]) for k in sr_keys},
        "s2_action_blindness": {k: _stats([float(r["stage_1_15_3"]["s2_action_blindness"][k]) for r in records]) for k in ab_keys},
    }

    out = {
        "stage": gates["stage"],
        "gate_hash": gate_sha256(),
        "public_beat_claim": False,
        "is_general_model": False,
        "n_main_seeds": len(records),
        "repeat_gap": rep_gap,
        "future_peek_max": future_peek_max,
        "y_test_scramble_gap": scramble_gap_max,
        "peak_vram_mib_max": peak_vram_mib_max,
        "dominance_passed_all": dominance_all,
        "stage_1_15_1_scoreboard_summary": scoreboard_summary,
        "stage_1_15_2_summary_2A": summary_2a,
        "stage_1_15_3_summary": summary_1_15_3,
    }
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    NUMBERS_PATH.write_text(json.dumps(out, indent=2) + "\n")
    VERDICT_PATH.write_text(
        "# Stage 1.15 Zero-Retrain Diagnostic & Scaling Audit Verdict\n\n"
        f"- **Dominance Passed All**: `{dominance_all}`\n"
        f"- **Invariants**: `repeat_gap={rep_gap:.2e}`, `future_peek_max={future_peek_max:.2e}`, `scramble_gap={scramble_gap_max:.2e}`\n"
    )
    return out


def run_pool(workers: int = 1, device: str = "cuda:0") -> dict[str, Any]:
    gates = load_gates()
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    jobs: list[tuple[int, bool, str]] = [(int(s), False, device) for s in gates["seeds"]]
    jobs.append((int(gates["repeat_seed"]), True, device))
    jobs.append((int(gates["blind_seed"]), False, device))

    t0 = time.perf_counter()
    ctx = mp.get_context("spawn")
    summaries = []
    with ProcessPoolExecutor(max_workers=max(1, int(workers)), mp_context=ctx) as ex:
        for res in ex.map(_pool_worker, jobs):
            summaries.append(res)
    pool_wall = float(time.perf_counter() - t0)
    (DATA_DIR / "pool_meta.json").write_text(json.dumps({"pool_wall_seconds": pool_wall, "jobs": summaries}, indent=2) + "\n")
    return aggregate_and_judge(gates)


def run_smoke(device: str = "cuda:0") -> dict[str, Any]:
    gates = load_gates()
    seed = int(gates["smoke_seed"])
    res = run_seed_1_15(seed=seed, repeat=False, device=device)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    seed_json_path(seed, smoke=True).write_text(json.dumps(res, indent=2) + "\n")
    return res
