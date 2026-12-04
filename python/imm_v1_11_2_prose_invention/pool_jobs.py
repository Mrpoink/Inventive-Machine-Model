"""Single-seed runner, smoke runner, and 1-worker pool runner for Stage 1.11:2."""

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
import torch

from imm_v1_11_2_prose_invention.cache_v1_11_hmid import ensure_caches
from imm_v1_11_2_prose_invention.stats_utils import (
    GATES_PATH,
    PACKAGE_DIR,
    SEED_DIR,
    WORKTREE_ROOT,
    configure_determinism,
    device_report,
    exact_wilcoxon_two_sided,
    load_gates,
    max_abs_record_diff,
    seed_everything,
    verify_v112_purity,
    verify_zero_oracle_ast,
    write_json_atomic,
)
from imm_v1_11_2_prose_invention.task_p1_p2_prose import run_tasks_p1_p2
from imm_v1_11_2_prose_invention.task_p3_propara import run_task_p3_propara
from imm_v1_11_2_prose_invention.xray import compute_xray_v111

MAX_WORKERS = 1


def run_seed(seed: int, repeat: bool = False, device_str: str = "cuda:0") -> dict[str, Any]:
    dev = configure_determinism(device_str)
    seed_everything(seed)
    gates = load_gates()
    ensure_caches(dev)

    code_files = [
        PACKAGE_DIR / "models.py",
        PACKAGE_DIR / "prose_world.py",
        PACKAGE_DIR / "task_p1_p2_prose.py",
        PACKAGE_DIR / "task_p3_propara.py",
        PACKAGE_DIR / "xray.py",
    ]
    ast_violations = verify_zero_oracle_ast(code_files)
    if ast_violations:
        raise RuntimeError(f"Zero-Oracle AST violations: {ast_violations}")
    purity_violations = verify_v112_purity(code_files)
    if purity_violations:
        raise RuntimeError(f"1.12 Purity violations: {purity_violations}")

    t0 = time.perf_counter()
    p12 = run_tasks_p1_p2(seed=int(seed), gates=gates, device=dev)
    print(f"[v1.11:2 seed={seed}] Tasks P1+P2 done in {time.perf_counter() - t0:.2f}s", flush=True)
    t_p3 = time.perf_counter()
    p3 = run_task_p3_propara(seed=int(seed), gates=gates, device=dev)
    print(f"[v1.11:2 seed={seed}] Task P3 done in {time.perf_counter() - t_p3:.2f}s", flush=True)

    xray = compute_xray_v111(p12, p3, ast_violations, purity_violations)
    wall = float(time.perf_counter() - t0)

    return {
        "stage": gates["stage"],
        "seed": int(seed),
        "repeat": bool(repeat),
        "compute": device_report(dev),
        "wall_clock_s": wall,
        "public_beat_claim": False,
        "is_general_model": False,
        "tasks_p1_p2": p12["arms"],
        "task_p3_propara": p3,
        "side_by_side_examples": p12["side_by_side_examples"],
        "xray_diagnostics": xray,
    }


def _seed_path(seed: int, repeat: bool = False, smoke: bool = False) -> Path:
    if smoke:
        return SEED_DIR / f"seed_{int(seed)}_smoke.json"
    suf = "_repeat" if repeat else ""
    return SEED_DIR / f"seed_{int(seed)}{suf}.json"


def _worker(args: tuple[int, bool, str]) -> dict[str, Any]:
    seed, repeat, device_str = args
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "1")
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    os.environ["PYTHONHASHSEED"] = "0"
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"
    torch.set_num_threads(1)

    res = run_seed(seed=seed, repeat=repeat, device_str=device_str)
    write_json_atomic(_seed_path(seed, repeat=repeat, smoke=False), res)
    return {
        "seed": int(seed),
        "repeat": bool(repeat),
        "wall_clock_s": res["wall_clock_s"],
        "p1_imm_acc": res["xray_diagnostics"]["imm_unseen_chain_acc"],
        "p2_ab_gain": res["xray_diagnostics"]["ab_composition_gain"],
        "p3_snr": res["xray_diagnostics"]["snr_state_over_phrasing"],
    }


def run_smoke(device_str: str = "cuda:0") -> Path:
    gates = load_gates()
    seed = int(gates["plumbing_seed"])
    res = run_seed(seed=seed, repeat=False, device_str=device_str)
    out_path = _seed_path(seed, repeat=False, smoke=True)
    write_json_atomic(out_path, res)
    print(json.dumps({"smoke_done": str(out_path), "wall_clock_s": res["wall_clock_s"]}), flush=True)
    return out_path


def run_pool(workers: int = MAX_WORKERS, device_str: str = "cuda:0") -> dict[str, Any]:
    gates = load_gates()
    dev = configure_determinism(device_str)
    ensure_caches(dev)

    jobs: list[tuple[int, bool, str]] = [(int(s), False, device_str) for s in gates["seeds"]]
    jobs.append((int(gates["repeat_seed"]), True, device_str))
    jobs.append((int(gates["blind_seed"]), False, device_str))

    t0 = time.perf_counter()
    ctx = mp.get_context("spawn")
    results = []
    with ProcessPoolExecutor(max_workers=int(workers), mp_context=ctx) as ex:
        for out in ex.map(_worker, jobs):
            print(json.dumps({"pool_done": out}), flush=True)
            results.append(out)
    wall = float(time.perf_counter() - t0)
    write_json_atomic(SEED_DIR / "pool_meta.json", {"wall_clock_seconds": wall, "workers": int(workers), "results": results})
    return {"pool_wall_seconds": wall, "n_jobs": len(results)}


def _stat_block(vals: list[float]) -> dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }


def _paired_wilcoxon(x_vals: list[float], y_vals: list[float]) -> dict[str, float]:
    diffs = [float(a) - float(b) for a, b in zip(x_vals, y_vals)]
    return {
        "mean_diff": float(np.mean(diffs)),
        "std_diff": float(np.std(diffs, ddof=1)) if len(diffs) > 1 else 0.0,
        "p_two_sided": float(exact_wilcoxon_two_sided(x_vals, y_vals)),
    }


def aggregate_and_judge(gates: dict[str, Any] | None = None) -> dict[str, Any]:
    """Read-only CPU aggregation over locked 12-seed JSONs -> docs/v1.11.2-prose-{numbers.json,verdict.md}."""
    g = gates if gates is not None else load_gates()
    seeds = [int(s) for s in g["seeds"]]
    records = [json.loads(_seed_path(s, repeat=False, smoke=False).read_text()) for s in seeds]
    rep_rec = json.loads(_seed_path(int(g["repeat_seed"]), repeat=True, smoke=False).read_text())
    base_rec = json.loads(_seed_path(int(g["repeat_seed"]), repeat=False, smoke=False).read_text())
    blind_rec = json.loads(_seed_path(int(g["blind_seed"]), repeat=False, smoke=False).read_text())

    pool_meta_path = SEED_DIR / "pool_meta.json"
    pool_meta = json.loads(pool_meta_path.read_text()) if pool_meta_path.exists() else {}
    gate_hash = hashlib.sha256(GATES_PATH.read_bytes()).hexdigest()
    rep_gap = float(max_abs_record_diff(base_rec, rep_rec))

    arm_names = (
        "0p-Lexical-Empirical",
        "1.11-Qwen3-NoMemory",
        "1.11-Qwen3-TurnRAG-Top4",
        "1.11-Qwen3-GatedDeltaNet-Adapter",
        "1.11-Qwen3-IMMv2-Hybrid",
    )
    imm_name = "1.11-Qwen3-IMMv2-Hybrid"
    tasks_p1_p2_summary: dict[str, Any] = {"arms": {}, "wilcoxon_imm_vs_rivals": {}}

    for arm in arm_names:
        arm_entry: dict[str, Any] = {"params": records[0]["tasks_p1_p2"][arm]["params"]}
        if arm == "0p-Lexical-Empirical":
            arm_entry["p1"] = {"text_acc": _stat_block([r["tasks_p1_p2"][arm]["p1"]["text_acc"] for r in records])}
            arm_entry["p2"] = {"text_acc": _stat_block([r["tasks_p1_p2"][arm]["p2"]["text_acc"] for r in records])}
        else:
            for pk in ("p1", "p2"):
                arm_entry[pk] = {
                    mk: _stat_block([r["tasks_p1_p2"][arm][pk][mk] for r in records])
                    for mk in ("text_acc", "logit_acc", "nll", "stale_anecdote_err")
                }
            for ek in ("zero_mem_ppl_drift_pct", "standalone_gen_chat_ppl_drift_pct", "extra_context_tokens", "query_latency_ms"):
                arm_entry[ek] = _stat_block([r["tasks_p1_p2"][arm][ek] for r in records])
            if "train_wall_clock_s" in records[0]["tasks_p1_p2"][arm]:
                arm_entry["train_wall_clock_s"] = _stat_block([r["tasks_p1_p2"][arm]["train_wall_clock_s"] for r in records])
                arm_entry["peak_vram_bytes"] = _stat_block([r["tasks_p1_p2"][arm]["peak_vram_bytes"] for r in records])
        tasks_p1_p2_summary["arms"][arm] = arm_entry

    for rival in arm_names:
        if rival == imm_name:
            continue
        r_cmp: dict[str, Any] = {}
        metrics = ("text_acc",) if rival == "0p-Lexical-Empirical" else ("text_acc", "logit_acc", "nll", "stale_anecdote_err")
        for pk in ("p1", "p2"):
            r_cmp[pk] = {
                mk: _paired_wilcoxon(
                    [r["tasks_p1_p2"][imm_name][pk][mk] for r in records],
                    [r["tasks_p1_p2"][rival][pk][mk] for r in records],
                )
                for mk in metrics
            }
        tasks_p1_p2_summary["wilcoxon_imm_vs_rivals"][rival] = r_cmp

    p3_keys = (
        "overall_acc",
        "overall_nll",
        "held_acc",
        "held_nll",
        "held_macro_f1",
        "mdl_auroc",
        "snr_state_over_phrasing",
        "e_obs_erank",
    )
    task_p3_summary = {
        "params": records[0]["task_p3_propara"]["params"],
        **{k: _stat_block([r["task_p3_propara"][k] for r in records]) for k in p3_keys},
    }

    xray_num_keys = (
        "snr_state_over_phrasing",
        "e_obs_erank",
        "active_cabs_per_stream",
        "propara_mdl_auroc",
        "turnrag_stale_anecdote_err",
        "imm_unseen_chain_acc",
        "ab_composition_gain",
        "zero_mem_ppl_drift_pct",
        "standalone_gen_chat_ppl_drift_pct",
        "lexical_shortcut_held_acc",
        "future_peek_err",
        "y_test_scramble_gap",
    )
    xray_summary: dict[str, Any] = {
        k: _stat_block([r["xray_diagnostics"][k] for r in records]) for k in xray_num_keys
    }
    all_recs = records + [rep_rec, blind_rec]
    xray_summary["zero_oracle_ast_violations_max"] = max(len(r["xray_diagnostics"]["zero_oracle_ast_violations"]) for r in all_recs)
    xray_summary["v112_purity_violations_max"] = max(len(r["xray_diagnostics"]["v112_purity_violations"]) for r in all_recs)

    gate_checks = {
        "repeat_exact": bool(rep_gap <= float(g["repeat_tol"])),
        "zero_oracle_ast": bool(xray_summary["zero_oracle_ast_violations_max"] == 0),
        "v112_purity": bool(xray_summary["v112_purity_violations_max"] == 0),
        "future_peek": bool(xray_summary["future_peek_err"]["max"] <= float(g["future_peek_max"])),
        "y_test_scramble": bool(xray_summary["y_test_scramble_gap"]["max"] == float(g["y_test_scramble_gap_exact"])),
        "zero_mem_ppl_drift": bool(xray_summary["zero_mem_ppl_drift_pct"]["mean"] <= float(g["zero_mem_ppl_drift_max"])),
        "standalone_gen_chat_ppl_drift": bool(xray_summary["standalone_gen_chat_ppl_drift_pct"]["mean"] <= float(g["standalone_gen_chat_ppl_drift_max"])),
        "lexical_shortcut_below_max": bool(xray_summary["lexical_shortcut_held_acc"]["max"] <= float(g["lexical_shortcut_max"])),
        "p1_unseen_chain_acc": bool(xray_summary["imm_unseen_chain_acc"]["mean"] >= float(g["p1_unseen_chain_acc_min"])),
        "p2_ab_composition_gain": bool(xray_summary["ab_composition_gain"]["mean"] >= float(g["p2_ab_composition_gain_min"])),
        "p3_snr_state_over_phrasing": bool(xray_summary["snr_state_over_phrasing"]["mean"] >= float(g["p3_snr_state_over_phrasing_min"])),
        "p3_mdl_auroc": bool(xray_summary["propara_mdl_auroc"]["mean"] >= float(g["p3_mdl_auroc_min"])),
        "p3_active_cabs": bool(xray_summary["active_cabs_per_stream"]["mean"] <= float(g["p3_active_cabs_max"])),
    }
    gates_passed = bool(all(gate_checks.values()))

    blind_summary = {
        "seed": int(g["blind_seed"]),
        "tasks_p1_p2": {
            arm: {
                k: blind_rec["tasks_p1_p2"][arm][k]
                for k in blind_rec["tasks_p1_p2"][arm]
                if k in ("p1", "p2", "zero_mem_ppl_drift_pct", "standalone_gen_chat_ppl_drift_pct", "extra_context_tokens")
            }
            for arm in arm_names
        },
        "task_p3_propara": blind_rec["task_p3_propara"],
        "xray_diagnostics": blind_rec["xray_diagnostics"],
    }

    numbers = {
        "stage": g["stage"],
        "gate_hash": gate_hash,
        "public_beat_claim": False,
        "is_general_model": False,
        "n_main_seeds": len(seeds),
        "seeds": seeds,
        "repeat_seed": int(g["repeat_seed"]),
        "blind_seed": int(g["blind_seed"]),
        "pool_wall_seconds": float(pool_meta.get("wall_clock_seconds", 0.0)),
        "repeat_gap": rep_gap,
        "blind_seed_8": blind_summary,
        "tasks_p1_p2_summary": tasks_p1_p2_summary,
        "task_p3_summary": task_p3_summary,
        "xray_summary": xray_summary,
        "gate_checks": gate_checks,
        "gates_passed": gates_passed,
    }

    docs_dir = WORKTREE_ROOT / "docs"
    docs_dir.mkdir(parents=True, exist_ok=True)
    write_json_atomic(docs_dir / "v1.11.2-prose-numbers.json", numbers)

    def _pm(d: dict[str, float]) -> str:
        return f"`{d['mean']:.4f} ± {d['std']:.4f}`"

    md = [
        "# Stage 1.11:2 (`Qwen3-0.6B` Prose Invention & Unsegmented ProPara) Verdict",
        "",
        f"- **Stage:** `{g['stage']}`",
        f"- **Gate Hash:** `{gate_hash}`",
        "- **Flags:** `public_beat_claim = false`, `is_general_model = false`",
        f"- **Pool (`12` seeds: `51..60`, `51_repeat`, blind `8`):** `pool_wall_seconds = {numbers['pool_wall_seconds']:.2f} s`, `repeat_gap = {rep_gap:.1e}`, `future_peek_max = {xray_summary['future_peek_err']['max']:.1e}`, `y_test_scramble_max = {xray_summary['y_test_scramble_gap']['max']:.1e}`, `zero_oracle_ast_violations_max = {xray_summary['zero_oracle_ast_violations_max']}`, `v112_purity_violations_max = {xray_summary['v112_purity_violations_max']}`",
        f"- **All Gates Passed (`gates_passed`):** **`{gates_passed}`**",
        "",
        "## 1. Tasks P1 & P2 (`10`-seed `51..60`)",
        "",
        "| Arm | `Params` | `P1 text_acc` | `P1 nll` | `P1 stale_err` | `P2 text_acc` | `P2 nll` | `ZeroMem Drift%` | `GenChat Drift%` | `Extra Toks` |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for arm in arm_names:
        ae = tasks_p1_p2_summary["arms"][arm]
        pt = ae["params"]["trainable"]
        if arm == "0p-Lexical-Empirical":
            md.append(f"| `{arm}` | `{pt}` | {_pm(ae['p1']['text_acc'])} | — | — | {_pm(ae['p2']['text_acc'])} | — | — | — | — |")
        else:
            md.append(
                f"| `{arm}` | `{pt}` | {_pm(ae['p1']['text_acc'])} | {_pm(ae['p1']['nll'])} | {_pm(ae['p1']['stale_anecdote_err'])} | "
                f"{_pm(ae['p2']['text_acc'])} | {_pm(ae['p2']['nll'])} | {_pm(ae['zero_mem_ppl_drift_pct'])} | "
                f"{_pm(ae['standalone_gen_chat_ppl_drift_pct'])} | {_pm(ae['extra_context_tokens'])} |"
            )

    md.extend([
        "",
        "### Paired Two-Sided Wilcoxon (`1.11-Qwen3-IMMv2-Hybrid` vs Rivals)",
        "",
        "| Rival | `P1 text_acc diff (p)` | `P1 nll diff (p)` | `P2 text_acc diff (p)` | `P2 nll diff (p)` |",
        "| --- | ---: | ---: | ---: | ---: |",
    ])
    for rival, cmp_d in tasks_p1_p2_summary["wilcoxon_imm_vs_rivals"].items():
        p1_t = cmp_d["p1"]["text_acc"]
        p2_t = cmp_d["p2"]["text_acc"]
        p1_n = cmp_d["p1"].get("nll")
        p2_n = cmp_d["p2"].get("nll")
        p1_ns = f"`{p1_n['mean_diff']:+.4f}` (`{p1_n['p_two_sided']:.5f}`)" if p1_n else "—"
        p2_ns = f"`{p2_n['mean_diff']:+.4f}` (`{p2_n['p_two_sided']:.5f}`)" if p2_n else "—"
        md.append(
            f"| `{rival}` | `{p1_t['mean_diff']:+.4f}` (`{p1_t['p_two_sided']:.5f}`) | {p1_ns} | "
            f"`{p2_t['mean_diff']:+.4f}` (`{p2_t['p_two_sided']:.5f}`) | {p2_ns} |"
        )

    md.extend([
        "",
        "## 2. Task P3 (`Unsegmented ProPara`, `10`-seed `51..60`)",
        "",
        f"- `overall_acc`: {_pm(task_p3_summary['overall_acc'])}, `held_acc`: {_pm(task_p3_summary['held_acc'])}, `held_nll`: {_pm(task_p3_summary['held_nll'])}, `held_macro_f1`: {_pm(task_p3_summary['held_macro_f1'])}, `mdl_auroc`: {_pm(task_p3_summary['mdl_auroc'])}, `snr_state_over_phrasing`: {_pm(task_p3_summary['snr_state_over_phrasing'])}, `e_obs_erank`: {_pm(task_p3_summary['e_obs_erank'])}",
        "",
        "## 3. X-Ray & Gate Checks",
        "",
        "| Check | Status | Observed (`10`-seed `mean ± std`) |",
        "| --- | :---: | ---: |",
    ])
    obs_map = {
        "repeat_exact": f"`max={rep_gap:.1e}` (tol `{g['repeat_tol']}`)",
        "zero_oracle_ast": f"`max={xray_summary['zero_oracle_ast_violations_max']}`",
        "v112_purity": f"`max={xray_summary['v112_purity_violations_max']}`",
        "future_peek": f"`max={xray_summary['future_peek_err']['max']:.1e}`",
        "y_test_scramble": f"`max={xray_summary['y_test_scramble_gap']['max']:.1e}`",
        "zero_mem_ppl_drift": f"{_pm(xray_summary['zero_mem_ppl_drift_pct'])} (<= `{g['zero_mem_ppl_drift_max']}`)",
        "standalone_gen_chat_ppl_drift": f"{_pm(xray_summary['standalone_gen_chat_ppl_drift_pct'])} (<= `{g['standalone_gen_chat_ppl_drift_max']}`)",
        "lexical_shortcut_below_max": f"{_pm(xray_summary['lexical_shortcut_held_acc'])} (max `{xray_summary['lexical_shortcut_held_acc']['max']:.4f}` <= `{g['lexical_shortcut_max']}`)",
        "p1_unseen_chain_acc": f"{_pm(xray_summary['imm_unseen_chain_acc'])} (>= `{g['p1_unseen_chain_acc_min']}`)",
        "p2_ab_composition_gain": f"{_pm(xray_summary['ab_composition_gain'])} (>= `{g['p2_ab_composition_gain_min']}`)",
        "p3_snr_state_over_phrasing": f"{_pm(xray_summary['snr_state_over_phrasing'])} (>= `{g['p3_snr_state_over_phrasing_min']}`)",
        "p3_mdl_auroc": f"{_pm(xray_summary['propara_mdl_auroc'])} (>= `{g['p3_mdl_auroc_min']}`)",
        "p3_active_cabs": f"{_pm(xray_summary['active_cabs_per_stream'])} (<= `{g['p3_active_cabs_max']}`)",
    }
    for ck, ok in gate_checks.items():
        md.append(f"| `{ck}` | {'PASS' if ok else 'FAIL'} | {obs_map[ck]} |")

    (docs_dir / "v1.11.2-prose-verdict.md").write_text("\n".join(md) + "\n")
    return numbers
