"""Pool jobs, Val-only selection, Do-No-Harm judge, & read-only aggregation for Stage 1.13."""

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

from imm_v1_11_1_stress.stats_utils import exact_wilcoxon_two_sided
from imm_v1_13_core.core_1_13 import TRUNK_ORDER_1_13, run_seed_1_13
from imm_v1_13_core.filters_1_13 import FILTERS_1_13_1

GATES_PATH = Path(__file__).resolve().parent / "gates.json"
REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "public" / "data" / "v1_13_core_refinement"
DOCS_DIR = REPO_ROOT / "docs"
NUMBERS_PATH = DOCS_DIR / "v1_13-core-numbers.json"
VERDICT_PATH = DOCS_DIR / "v1_13-core-verdict.md"

_REPEAT_IGNORE_KEYS = frozenset({
    "wall_clock_s", "scan_speedup_x", "scan_ms", "seq_ms",
    "peak_vram_mib", "repeat", "compute", "ckpt_path",
    "v112_ckpt_path", "v113_ckpt_path",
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

    res = run_seed_1_13(seed=seed, repeat=repeat, device=device)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    seed_json_path(seed, repeat=repeat, smoke=False).write_text(json.dumps(res, indent=2) + "\n")
    return {
        "seed": int(seed),
        "repeat": bool(repeat),
        "wall_clock_s": res["wall_clock_s"],
        "winner": res["seed_val_winner"],
        "t4_m0_test": res["stage_1_13_2"]["T4"]["M0"]["test_composite"],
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
    """Recursively compute max abs diff ignoring timing/latency/speedup/meta fields."""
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


def _summarize_entry_pool(
    entries: list[dict[str, Any]],
    baseline_entries: list[dict[str, Any]],
) -> dict[str, Any]:
    val_c = [float(e["val_composite"]) for e in entries]
    test_c = [float(e["test_composite"]) for e in entries]
    base_c = [float(e["test_composite"]) for e in baseline_entries]
    diffs = [t - b for t, b in zip(test_c, base_c)]

    slice_specs = (
        ("S1_all", "S1", "all"),
        ("S1_post_flip", "S1", "post_flip"),
        ("S1_it_probe", "S1", "it_probe"),
        ("S1_filler", "S1", "filler"),
        ("S2_all", "S2", "all"),
        ("S2_abelian", "S2", "abelian"),
        ("S2_swap_shift", "S2", "swap_shift"),
        ("S2_irreversible", "S2", "irreversible"),
        ("S3_core_all", "S3", "core_all"),
        ("S3_contextual", "S3", "contextual"),
        ("S3_hop8_core", "S3", "hop8_core"),
        ("S4_pytrace_query", "S4", "pytrace_query"),
    )
    slices_stats = {
        k_out: _stats([float(e["test_slices"][sk][sub]["acc"]) for e in entries])
        for k_out, sk, sub in slice_specs
    }

    xray_keys = (
        "blip_false_reset_rate",
        "true_flip_reset_rate",
        "flip_phantom_clone_birth_rate",
        "pronoun_misroute_under_flip_rate",
        "recurring_entity_retention_12_in_8",
        "post_flip_recovery_steps",
        "abelian_swap_err",
        "irreversible_vs_reversible_acc_gap",
        "irreversible_fsm_acc",
        "hop8_core_bleed",
        "pytrace_grad_survival_ratio",
    )
    xray_stats: dict[str, Any] = {
        xk: _stats([float(e["xray"][xk]) for e in entries])
        for xk in xray_keys
        if xk in entries[0]["xray"]
    }
    if all("pytrace_acc_gain" in e["xray"] for e in entries):
        xray_stats["pytrace_acc_gain"] = _stats([float(e["xray"]["pytrace_acc_gain"]) for e in entries])
    for ek in ("overall", "epistemic", "aleatoric"):
        xray_stats[f"ece_{ek}"] = _stats([float(e["xray"]["ece_calibration"][ek]) for e in entries])

    return {
        "val_composite": _stats(val_c),
        "val_composite_mean": float(np.mean(val_c)),
        "test_composite": _stats(test_c),
        "test_composite_mean": float(np.mean(test_c)),
        "vs_t4_m0": {
            "mean_diff": float(np.mean(diffs)),
            "std_diff": float(np.std(diffs, ddof=1)) if len(diffs) > 1 else 0.0,
            "p_two_sided": exact_wilcoxon_two_sided(diffs),
            "wins": int(sum(1 for d in diffs if d > 0)),
        },
        "slices": slices_stats,
        "xray": xray_stats,
    }


def aggregate_and_judge(gates: dict[str, Any]) -> dict[str, Any]:
    """Read-only 12-seed aggregation over locked seed JSONs -> docs/v1_13-core-{numbers.json,verdict.md}."""
    seeds = [int(s) for s in gates["seeds"]]
    records = [json.loads(seed_json_path(s).read_text()) for s in seeds]
    rep = json.loads(seed_json_path(int(gates["repeat_seed"]), repeat=True).read_text())
    base = json.loads(seed_json_path(int(gates["repeat_seed"]), repeat=False).read_text())
    blind = json.loads(seed_json_path(int(gates["blind_seed"]), repeat=False).read_text())

    rep_gap = _max_numeric_diff(base, rep)
    future_peek_max = max(float(r["future_peek_max"]) for r in records + [rep, blind])
    scramble_gap_max = max(float(r["y_test_scramble_gap"]) for r in records + [rep, blind])
    peak_vram_mib_max = max(float(r.get("peak_vram_mib", 0.0)) for r in records + [rep, blind])

    t4_m0_entries = [r["stage_1_13_1"]["M0"] for r in records]
    summary_1_13_1 = {
        m_name: _summarize_entry_pool([r["stage_1_13_1"][m_name] for r in records], t4_m0_entries)
        for m_name in FILTERS_1_13_1
    }
    m_best_pool = max(("M1", "M2", "M3"), key=lambda m_n: summary_1_13_1[m_n]["val_composite_mean"])

    summary_1_13_2: dict[str, dict[str, Any]] = {}
    for t_name in TRUNK_ORDER_1_13:
        summary_1_13_2[t_name] = {}
        for alias in ("M0", "M_best"):
            summary_1_13_2[t_name][alias] = _summarize_entry_pool(
                [r["stage_1_13_2"][t_name][alias] for r in records], t4_m0_entries
            )

    best_pair = max(
        ((t_n, m_a) for t_n in TRUNK_ORDER_1_13 for m_a in ("M0", "M_best")),
        key=lambda pm: summary_1_13_2[pm[0]][pm[1]]["val_composite_mean"],
    )
    t_star, m_star_alias = best_pair
    cand_test = [float(r["stage_1_13_2"][t_star][m_star_alias]["test_composite"]) for r in records]
    base_test = [float(r["stage_1_13_2"]["T4"]["M0"]["test_composite"]) for r in records]
    diffs = [c - b for c, b in zip(cand_test, base_test)]
    p_val = exact_wilcoxon_two_sided(diffs)

    slice_diffs = {}
    for sk, sub in (("S1", "all"), ("S2", "all"), ("S3", "contextual"), ("S4", "pytrace_query")):
        c_s = [float(r["stage_1_13_2"][t_star][m_star_alias]["test_slices"][sk][sub]["acc"]) for r in records]
        b_s = [float(r["stage_1_13_2"]["T4"]["M0"]["test_slices"][sk][sub]["acc"]) for r in records]
        slice_diffs[f"{sk}_{sub}"] = float(np.mean([x - y for x, y in zip(c_s, b_s)]))
    min_slice_diff = min(slice_diffs.values())

    mean_diff = float(np.mean(diffs))
    promote = (
        (
            (mean_diff > 0.0 and p_val <= float(gates["promote_p_max"]))
            or (mean_diff >= float(gates["promote_neutral_diff_min"]) and p_val > float(gates["promote_neutral_p_min"]))
        )
        and min_slice_diff >= float(gates["promote_min_slice_diff"])
    )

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
        "scan_speedup_x": _stats([float(r["scan_benchmark"]["scan_speedup_x"]) for r in records]),
        "m_best_pool_val": m_best_pool,
        "stage_1_13_1_summary": summary_1_13_1,
        "stage_1_13_2_summary": summary_1_13_2,
        "promotion_gate": {
            "val_selected": {"trunk": t_star, "manager_alias": m_star_alias, "val_composite_mean": summary_1_13_2[t_star][m_star_alias]["val_composite_mean"]},
            "held_test_vs_t4_m0": {
                "candidate_mean": float(np.mean(cand_test)),
                "baseline_mean": float(np.mean(base_test)),
                "mean_diff": mean_diff,
                "wilcoxon_p": p_val,
                "slice_diffs": slice_diffs,
                "min_slice_diff": min_slice_diff,
            },
            "decision": "PROMOTE_CANDIDATE" if promote else "KEEP_T4_M0",
        },
        "blind_seed_8": {
            "t4_m0_test": blind["stage_1_13_2"]["T4"]["M0"]["test_composite"],
            "winner_test": blind["stage_1_13_2"][t_star][m_star_alias]["test_composite"],
            "diff": blind["stage_1_13_2"][t_star][m_star_alias]["test_composite"] - blind["stage_1_13_2"]["T4"]["M0"]["test_composite"],
        },
    }

    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    NUMBERS_PATH.write_text(json.dumps(out, indent=2) + "\n")
    lines = [
        "# Stage 1.13 Core Refinement Verdict\n",
        f"- **Decision**: `{out['promotion_gate']['decision']}` (`{t_star}+{m_star_alias}` vs `T4+M0`)",
        f"- **Val M_best (1.13:1)**: `{m_best_pool}`",
        f"- **Held-Test Composite**: `{np.mean(cand_test):.4f}` vs `{np.mean(base_test):.4f}` (`diff={mean_diff:+.4f}`, `Wilcoxon p={p_val:.6f}`)",
        f"- **Invariants**: `repeat_gap={rep_gap:.2e}`, `future_peek_max={future_peek_max:.2e}`, `scramble_gap={scramble_gap_max:.2e}`, `scan_speedup_x={out['scan_speedup_x']['mean']:.2f}x`",
    ]
    VERDICT_PATH.write_text("\n".join(lines) + "\n")
    return out


def run_pool(device: str = "cuda:0") -> dict[str, Any]:
    gates = load_gates()
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    jobs: list[tuple[int, bool, str]] = [(int(s), False, device) for s in gates["seeds"]]
    jobs.append((int(gates["repeat_seed"]), True, device))
    jobs.append((int(gates["blind_seed"]), False, device))

    t0 = time.perf_counter()
    ctx = mp.get_context("spawn")
    summaries = []
    with ProcessPoolExecutor(max_workers=1, mp_context=ctx) as ex:
        for res in ex.map(_pool_worker, jobs):
            summaries.append(res)
            print(f"[1.13-pool] seed={res['seed']} repeat={res['repeat']} wall={res['wall_clock_s']:.1f}s t4_m0={res['t4_m0_test']:.4f}")
    pool_wall = float(time.perf_counter() - t0)
    (DATA_DIR / "pool_meta.json").write_text(json.dumps({"pool_wall_seconds": pool_wall, "jobs": summaries}, indent=2) + "\n")
    return aggregate_and_judge(gates)


def run_smoke(device: str = "cuda:0") -> dict[str, Any]:
    gates = load_gates()
    seed = int(gates["smoke_seed"])
    res = run_seed_1_13(seed=seed, repeat=False, device=device)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    out_path = seed_json_path(seed, smoke=True)
    out_path.write_text(json.dumps(res, indent=2) + "\n")
    return res
