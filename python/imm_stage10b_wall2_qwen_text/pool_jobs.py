"""Single-seed runner and ProcessPoolExecutor (max_workers=2) for Stage 10b Wall 2."""

from __future__ import annotations

import json
import multiprocessing as mp
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import torch

from imm_stage10b_wall2_qwen_text.cache_qwen_hmid import ensure_caches
from imm_stage10b_wall2_qwen_text.stats_utils import (
    PACKAGE_DIR,
    SEED_DIR,
    WORKTREE_ROOT,
    configure_determinism,
    device_report,
    exact_wilcoxon_two_sided,
    load_gates,
    max_abs_record_diff,
    seed_everything,
    verify_zero_oracle_ast,
    write_json_atomic,
)
from imm_stage10b_wall2_qwen_text.task_b1_propara import run_task_b1
from imm_stage10b_wall2_qwen_text.task_b2_longmemeval import run_task_b2
from imm_stage10b_wall2_qwen_text.xray import compute_xray_diagnostics

MAX_WORKERS = 2


def run_seed(seed: int, repeat: bool = False, device_str: str = "cuda:0") -> dict[str, Any]:
    """Run Task B1, Task B2, AST anti-cheat audit, and X-Ray diagnostics for one seed."""
    dev = configure_determinism(device_str)
    seed_everything(seed)
    gates = load_gates()
    ensure_caches(dev)

    ast_violations = verify_zero_oracle_ast(
        [
            PACKAGE_DIR / "models.py",
            PACKAGE_DIR / "propara_loader.py",
            PACKAGE_DIR / "task_b1_propara.py",
            PACKAGE_DIR / "task_b2_longmemeval.py",
        ]
    )
    if ast_violations:
        raise RuntimeError(f"Zero-Oracle AST violations: {ast_violations}")

    t0 = time.perf_counter()
    b1 = run_task_b1(seed=int(seed), gates=gates, device=dev)
    print(f"[stage10b seed={seed}] Task B1 done in {time.perf_counter() - t0:.2f}s", flush=True)
    t_b2 = time.perf_counter()
    b2 = run_task_b2(seed=int(seed), gates=gates, device=dev)
    print(f"[stage10b seed={seed}] Task B2 done in {time.perf_counter() - t_b2:.2f}s", flush=True)
    xray = compute_xray_diagnostics(b1["xray_b1"], b2["xray_b2"])
    wall = float(time.perf_counter() - t0)

    return {
        "stage": gates["stage"],
        "seed": int(seed),
        "repeat": bool(repeat),
        "compute": device_report(dev),
        "wall_clock_s": wall,
        "zero_oracle_ast_violations": ast_violations,
        "zero_prefix_ce_diff": b2["zero_prefix_ce_diff"],
        "public_beat_claim": False,
        "is_general_model": False,
        "task_b1_propara": b1["arms"],
        "task_b2_longmemeval": b2["arms"],
        "side_by_side_examples": b2["side_by_side_examples"],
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
        "b1_imm_pers_held": res["task_b1_propara"]["10b-Qwen3-IMMv2-Persistent"]["slices"]["held"]["acc"],
        "b2_imm_recall": res["task_b2_longmemeval"]["10b-Qwen3-IMMv2-Hybrid"]["substring_recall"],
        "b2_gdn_recall": res["task_b2_longmemeval"]["10b-Qwen3-GatedDeltaNet-Adapter"]["substring_recall"],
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


def _stat_summary(vals: list[float]) -> dict[str, float]:
    import numpy as np
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }


def _paired_wilcoxon(vals_a: list[float], vals_b: list[float]) -> dict[str, float]:
    diffs = [float(a) - float(b) for a, b in zip(vals_a, vals_b)]
    return {
        "mean_diff": float(sum(diffs) / max(len(diffs), 1)),
        "p_two_sided": float(exact_wilcoxon_two_sided(vals_a, vals_b)),
    }


def aggregate_and_judge() -> dict[str, Any]:
    """Pure read-only post-pool aggregator writing docs/stage10b-numbers.json and docs/stage10b-verdict.md."""
    import hashlib
    import numpy as np

    gates = load_gates()
    gate_hash = hashlib.sha256(json.dumps(gates, sort_keys=True, separators=(",", ":")).encode()).hexdigest()

    seeds = [int(s) for s in gates["seeds"]]
    repeat_seed = int(gates["repeat_seed"])
    blind_seed = int(gates["blind_seed"])

    main_records = [json.loads(_seed_path(s, repeat=False).read_text()) for s in seeds]
    rep_base = json.loads(_seed_path(repeat_seed, repeat=False).read_text())
    rep_run = json.loads(_seed_path(repeat_seed, repeat=True).read_text())
    blind_rec = json.loads(_seed_path(blind_seed, repeat=False).read_text())
    pool_meta = json.loads((SEED_DIR / "pool_meta.json").read_text())

    all_records = main_records + [rep_run, blind_rec]
    ignore_timing = {
        "wall_clock_s", "train_wall_clock_s", "peak_vram_bytes", "repeat", "elapsed_s", "ms", "query_latency_ms"
    }
    repeat_gap = max_abs_record_diff(rep_base, rep_run, ignore_keys=ignore_timing)
    ast_viol_max = max(len(r.get("zero_oracle_ast_violations", [])) for r in all_records)
    zero_pref_diff_max = max(float(r.get("zero_prefix_ce_diff", 0.0)) for r in all_records)

    # 1. Task B1 Summary
    b1_arms = [
        "0p-Majority-Present",
        "0p-ActionStep-Empirical",
        "10b-Qwen3-CausalHead",
        "10b-Qwen3-GatedDeltaNet",
        "10b-Qwen3-IMMv2-Episodic",
        "10b-Qwen3-IMMv2-Persistent",
    ]
    b1_slices = (
        ("held_acc", ("slices", "held", "acc")),
        ("held_nll", ("slices", "held", "nll")),
        ("held_macro_f1", ("slices", "held", "macro_f1")),
        ("seen_acc", ("slices", "seen", "acc")),
        ("held_t_ge_1_acc", ("slices", "held_t_ge_1", "acc")),
        ("held_para2_plus_acc", ("slices", "held_para2_plus", "acc")),
    )
    b1_arm_stats: dict[str, Any] = {}
    for arm in b1_arms:
        d_arm: dict[str, Any] = {
            "params_trainable": int(main_records[0]["task_b1_propara"][arm]["params"]["trainable"])
        }
        for label, keys in b1_slices:
            vals = [float(r["task_b1_propara"][arm][keys[0]][keys[1]][keys[2]]) for r in main_records]
            d_arm[label] = _stat_summary(vals)
        if arm == "10b-Qwen3-IMMv2-Persistent":
            mdl_vals = [float(r["task_b1_propara"][arm]["mdl_auroc"]) for r in main_records]
            d_arm["mdl_auroc"] = _stat_summary(mdl_vals)
        b1_arm_stats[arm] = d_arm

    imm_p = "10b-Qwen3-IMMv2-Persistent"
    b1_wilcoxon: dict[str, Any] = {}
    imm_p_hacc = [float(r["task_b1_propara"][imm_p]["slices"]["held"]["acc"]) for r in main_records]
    imm_p_hnll = [float(r["task_b1_propara"][imm_p]["slices"]["held"]["nll"]) for r in main_records]
    for rival in b1_arms:
        if rival == imm_p:
            continue
        riv_hacc = [float(r["task_b1_propara"][rival]["slices"]["held"]["acc"]) for r in main_records]
        riv_hnll = [float(r["task_b1_propara"][rival]["slices"]["held"]["nll"]) for r in main_records]
        b1_wilcoxon[f"{imm_p}_vs_{rival}"] = {
            "held_acc": _paired_wilcoxon(imm_p_hacc, riv_hacc),
            "held_nll": _paired_wilcoxon(imm_p_hnll, riv_hnll),
        }

    # 2. Task B2 Summary
    b2_arms = [
        "10b-Qwen3-NoMemory",
        "10b-Qwen3-TurnRAG-Top4",
        "10b-Qwen3-GatedDeltaNet-Adapter",
        "10b-Qwen3-IMMv2-Hybrid",
    ]
    b2_metrics = (
        "substring_recall",
        "token_f1",
        "stale_fact_intrusion_pct",
        "abstention_acc_pct",
        "balanced_abstention_acc_pct",
        "abstention_abs_recall_pct",
        "abstention_nonabs_spec_pct",
        "general_chat_ppl",
        "general_chat_ppl_drift_pct",
        "extra_context_tokens",
        "query_latency_ms",
    )
    b2_cats = list(main_records[0]["task_b2_longmemeval"]["10b-Qwen3-IMMv2-Hybrid"]["per_category"].keys())
    b2_arm_stats: dict[str, Any] = {}
    for arm in b2_arms:
        d_arm = {
            "params_trainable": int(main_records[0]["task_b2_longmemeval"][arm]["params"]["trainable"])
        }
        for m in b2_metrics:
            vals = [float(r["task_b2_longmemeval"][arm][m]) for r in main_records]
            d_arm[m] = _stat_summary(vals)
        per_cat_mean: dict[str, Any] = {}
        for cat in b2_cats:
            per_cat_mean[cat] = {
                "n": int(main_records[0]["task_b2_longmemeval"][arm]["per_category"][cat]["n"]),
                "substring_recall_mean": float(
                    np.mean([float(r["task_b2_longmemeval"][arm]["per_category"][cat]["substring_recall"]) for r in main_records])
                ),
                "token_f1_mean": float(
                    np.mean([float(r["task_b2_longmemeval"][arm]["per_category"][cat]["token_f1"]) for r in main_records])
                ),
            }
        d_arm["per_category"] = per_cat_mean
        b2_arm_stats[arm] = d_arm

    imm_h = "10b-Qwen3-IMMv2-Hybrid"
    b2_wilcoxon: dict[str, Any] = {}
    for rival in ("10b-Qwen3-NoMemory", "10b-Qwen3-TurnRAG-Top4", "10b-Qwen3-GatedDeltaNet-Adapter"):
        comp: dict[str, Any] = {}
        for m in ("substring_recall", "token_f1", "balanced_abstention_acc_pct", "stale_fact_intrusion_pct"):
            va = [float(r["task_b2_longmemeval"][imm_h][m]) for r in main_records]
            vb = [float(r["task_b2_longmemeval"][rival][m]) for r in main_records]
            comp[m] = _paired_wilcoxon(va, vb)
        b2_wilcoxon[f"{imm_h}_vs_{rival}"] = comp
    b2_wilcoxon["10b-Qwen3-GatedDeltaNet-Adapter_vs_10b-Qwen3-NoMemory"] = {
        "token_f1": _paired_wilcoxon(
            [float(r["task_b2_longmemeval"]["10b-Qwen3-GatedDeltaNet-Adapter"]["token_f1"]) for r in main_records],
            [float(r["task_b2_longmemeval"]["10b-Qwen3-NoMemory"]["token_f1"]) for r in main_records],
        )
    }

    # 3. X-Ray Summary
    xray_keys = list(main_records[0]["xray_diagnostics"].keys())
    xray_summary = {
        k: {
            "mean": float(np.mean([float(r["xray_diagnostics"][k]) for r in main_records])),
            "std": float(np.std([float(r["xray_diagnostics"][k]) for r in main_records], ddof=1)),
        }
        for k in xray_keys
    }

    # 4. Blind Seed 8
    blind_b1 = {}
    for arm in ("10b-Qwen3-IMMv2-Persistent", "10b-Qwen3-GatedDeltaNet", "0p-ActionStep-Empirical"):
        sl = blind_rec["task_b1_propara"][arm]["slices"]
        entry = {
            "held_acc": float(sl["held"]["acc"]),
            "held_nll": float(sl["held"]["nll"]),
            "held_macro_f1": float(sl["held"]["macro_f1"]),
            "seen_acc": float(sl["seen"]["acc"]),
        }
        if arm == "10b-Qwen3-IMMv2-Persistent":
            entry["mdl_auroc"] = float(blind_rec["task_b1_propara"][arm]["mdl_auroc"])
        blind_b1[arm] = entry

    blind_b2 = {}
    for arm in b2_arms:
        src = blind_rec["task_b2_longmemeval"][arm]
        blind_b2[arm] = {
            m: float(src[m])
            for m in (
                "substring_recall",
                "token_f1",
                "balanced_abstention_acc_pct",
                "abstention_abs_recall_pct",
                "stale_fact_intrusion_pct",
                "general_chat_ppl_drift_pct",
            )
        }

    # 5. Pre-locked Gate Checks
    b1_pers_held = b1_arm_stats[imm_p]["held_acc"]["mean"]
    b1_pers_mdl = b1_arm_stats[imm_p]["mdl_auroc"]["mean"]
    w_maj = b1_wilcoxon[f"{imm_p}_vs_0p-Majority-Present"]["held_acc"]
    w_act = b1_wilcoxon[f"{imm_p}_vs_0p-ActionStep-Empirical"]["held_acc"]

    b2_imm_rec = b2_arm_stats[imm_h]["substring_recall"]["mean"]
    b2_imm_f1 = b2_arm_stats[imm_h]["token_f1"]["mean"]
    b2_imm_stale = b2_arm_stats[imm_h]["stale_fact_intrusion_pct"]["mean"]
    b2_imm_bal_abs = b2_arm_stats[imm_h]["balanced_abstention_acc_pct"]["mean"]
    b2_imm_abs_rec = b2_arm_stats[imm_h]["abstention_abs_recall_pct"]["mean"]
    b2_imm_drift = abs(b2_arm_stats[imm_h]["general_chat_ppl_drift_pct"]["mean"])
    w_nomem_rec = b2_wilcoxon[f"{imm_h}_vs_10b-Qwen3-NoMemory"]["substring_recall"]
    w_nomem_f1 = b2_wilcoxon[f"{imm_h}_vs_10b-Qwen3-NoMemory"]["token_f1"]

    p_b1_ok = all(
        int(gates["b1_param_lo"]) <= b1_arm_stats[a]["params_trainable"] <= int(gates["b1_param_hi"])
        for a in ("10b-Qwen3-CausalHead", "10b-Qwen3-GatedDeltaNet", "10b-Qwen3-IMMv2-Episodic", "10b-Qwen3-IMMv2-Persistent")
    )
    p_gdn_b2 = b2_arm_stats["10b-Qwen3-GatedDeltaNet-Adapter"]["params_trainable"]
    p_imm_b2 = b2_arm_stats[imm_h]["params_trainable"]
    p_b2_ok = (
        int(gates["b2_param_lo"]) <= p_gdn_b2 <= int(gates["b2_param_hi"])
        and int(gates["b2_param_lo"]) <= p_imm_b2 <= int(gates["b2_param_hi"])
        and abs(p_gdn_b2 - p_imm_b2) / float(max(p_gdn_b2, p_imm_b2)) <= 0.05
    )

    gate_checks = {
        "repeat_determinism": {
            "observed": float(repeat_gap),
            "threshold": f"<= {float(gates['repeat_tol'])}",
            "passed": bool(repeat_gap <= float(gates["repeat_tol"])),
        },
        "zero_oracle_ast": {
            "observed": int(ast_viol_max),
            "threshold": "== 0",
            "passed": bool(ast_viol_max == 0),
        },
        "param_parity_b1_b2": {
            "observed": {"b1_ok": p_b1_ok, "b2_gdn": p_gdn_b2, "b2_imm": p_imm_b2},
            "threshold": "B1 [85.5k,94.5k], B2 [1.14M,1.26M] +-5%",
            "passed": bool(p_b1_ok and p_b2_ok),
        },
        "b1_held_acc_min": {
            "observed": float(b1_pers_held),
            "threshold": f">= {float(gates['b1_held_acc_min'])}",
            "passed": bool(b1_pers_held >= float(gates["b1_held_acc_min"])),
        },
        "b1_must_beat_floors": {
            "observed": {"vs_majority": w_maj, "vs_actionstep": w_act},
            "threshold": f"diff > 0 & p <= {float(gates['b1_must_beat_floors_p_max'])}",
            "passed": bool(
                w_maj["mean_diff"] > 0 and w_maj["p_two_sided"] <= float(gates["b1_must_beat_floors_p_max"])
                and w_act["mean_diff"] > 0 and w_act["p_two_sided"] <= float(gates["b1_must_beat_floors_p_max"])
            ),
        },
        "b1_mdl_auroc_min": {
            "observed": float(b1_pers_mdl),
            "threshold": f">= {float(gates['b1_mdl_auroc_min'])}",
            "passed": bool(b1_pers_mdl >= float(gates["b1_mdl_auroc_min"])),
        },
        "b2_substring_recall_min": {
            "observed": float(b2_imm_rec),
            "threshold": f">= {float(gates['b2_substring_recall_min'])}",
            "passed": bool(b2_imm_rec >= float(gates["b2_substring_recall_min"])),
        },
        "b2_token_f1_min": {
            "observed": float(b2_imm_f1),
            "threshold": f">= {float(gates['b2_token_f1_min'])}",
            "passed": bool(b2_imm_f1 >= float(gates["b2_token_f1_min"])),
        },
        "b2_stale_intrusion_max": {
            "observed": float(b2_imm_stale),
            "threshold": f"<= {float(gates['b2_stale_intrusion_max'])}",
            "passed": bool(b2_imm_stale <= float(gates["b2_stale_intrusion_max"])),
        },
        "b2_balanced_abstention_acc_min": {
            "observed": float(b2_imm_bal_abs),
            "threshold": f">= {float(gates['b2_balanced_abstention_acc_min'])}",
            "passed": bool(b2_imm_bal_abs >= float(gates["b2_balanced_abstention_acc_min"])),
        },
        "b2_abs_recall_min": {
            "observed": float(b2_imm_abs_rec),
            "threshold": f">= {float(gates['b2_abs_recall_min'])}",
            "passed": bool(b2_imm_abs_rec >= float(gates["b2_abs_recall_min"])),
        },
        "b2_gen_chat_ppl_abs_drift_max": {
            "observed": float(b2_imm_drift),
            "threshold": f"<= {float(gates['b2_gen_chat_ppl_abs_drift_max'])}",
            "passed": bool(b2_imm_drift <= float(gates["b2_gen_chat_ppl_abs_drift_max"])),
        },
        "b2_must_beat_nomem": {
            "observed": {"substring_recall": w_nomem_rec, "token_f1": w_nomem_f1},
            "threshold": f"diff > 0 & p <= {float(gates['b2_must_beat_nomem_p_max'])}",
            "passed": bool(
                w_nomem_rec["mean_diff"] > 0 and w_nomem_rec["p_two_sided"] <= float(gates["b2_must_beat_nomem_p_max"])
                and w_nomem_f1["mean_diff"] > 0 and w_nomem_f1["p_two_sided"] <= float(gates["b2_must_beat_nomem_p_max"])
            ),
        },
    }
    gates_passed = all(bool(v["passed"]) for v in gate_checks.values())

    numbers = {
        "stage": gates["stage"],
        "gate_hash": gate_hash,
        "n_main_seeds": len(seeds),
        "seeds": seeds,
        "repeat_seed": repeat_seed,
        "blind_seed": blind_seed,
        "public_beat_claim": False,
        "is_general_model": False,
        "repeat_gap": float(repeat_gap),
        "pool_wall_seconds": float(pool_meta["wall_clock_seconds"]),
        "zero_oracle_ast_violations_max": int(ast_viol_max),
        "zero_prefix_ce_diff_max": float(zero_pref_diff_max),
        "task_b1_summary": {"arms": b1_arm_stats, "wilcoxon_tests": b1_wilcoxon},
        "task_b2_summary": {"arms": b2_arm_stats, "wilcoxon_tests": b2_wilcoxon},
        "xray_summary": xray_summary,
        "blind_seed_8": {"task_b1": blind_b1, "task_b2": blind_b2},
        "gate_checks": gate_checks,
        "gates_passed": bool(gates_passed),
    }

    docs_dir = WORKTREE_ROOT / "docs"
    docs_dir.mkdir(parents=True, exist_ok=True)
    write_json_atomic(docs_dir / "stage10b-numbers.json", numbers)

    # Render honest verdict markdown
    lines = [
        "# Stage 10b Wall 2 Verdict: Frozen Qwen3-0.6B Real-Text Grounding & X-Ray",
        "",
        f"- **Overall Gates Passed (`gates_passed`):** `{gates_passed}`",
        f"- **Seeds:** `51..60` (`n=10`), Repeat `51_repeat` (`max_abs_diff = {repeat_gap:.2e}`), Blind `8`",
        f"- **Pool Wall Clock:** `{pool_meta['wall_clock_seconds']:.1f} s` on RTX 3060 (`--workers {pool_meta['workers']}`)",
        f"- **Governance:** `zero_oracle_ast_violations_max = {ast_viol_max}`, `zero_prefix_ce_diff_max = {zero_pref_diff_max:.6f}`, `public_beat_claim = false`, `is_general_model = false`",
        "",
        "## Task B1: ProPara R2 Next-State (10-Seed Summary)",
        "",
        "| Arm | Trainable | Held Acc | Held NLL | Held F1 | Seen Acc | Held t>=1 | Held para2+ |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm in b1_arms:
        a = b1_arm_stats[arm]
        lines.append(
            f"| `{arm}` | {a['params_trainable']:,} | "
            f"{a['held_acc']['mean']:.4f} ± {a['held_acc']['std']:.4f} | "
            f"{a['held_nll']['mean']:.4f} ± {a['held_nll']['std']:.4f} | "
            f"{a['held_macro_f1']['mean']:.4f} | "
            f"{a['seen_acc']['mean']:.4f} | "
            f"{a['held_t_ge_1_acc']['mean']:.4f} | "
            f"{a['held_para2_plus_acc']['mean']:.4f} |"
        )
    lines.extend([
        "",
        f"- `10b-Qwen3-IMMv2-Persistent` `mdl_auroc`: **{b1_arm_stats[imm_p]['mdl_auroc']['mean']:.4f} ± {b1_arm_stats[imm_p]['mdl_auroc']['std']:.4f}** (R2 ref `0.4304`)",
        f"- Paired Wilcoxon (`{imm_p}` Held Acc): vs `0p-Majority-Present` `Δ={w_maj['mean_diff']:+.4f}` (`p={w_maj['p_two_sided']:.5f}`); "
        f"vs `0p-ActionStep-Empirical` `Δ={w_act['mean_diff']:+.4f}` (`p={w_act['p_two_sided']:.5f}`); "
        f"vs `10b-Qwen3-CausalHead` `Δ={b1_wilcoxon[f'{imm_p}_vs_10b-Qwen3-CausalHead']['held_acc']['mean_diff']:+.4f}` (`p={b1_wilcoxon[f'{imm_p}_vs_10b-Qwen3-CausalHead']['held_acc']['p_two_sided']:.5f}`); "
        f"vs `10b-Qwen3-GatedDeltaNet` `Δ={b1_wilcoxon[f'{imm_p}_vs_10b-Qwen3-GatedDeltaNet']['held_acc']['mean_diff']:+.4f}` (`p={b1_wilcoxon[f'{imm_p}_vs_10b-Qwen3-GatedDeltaNet']['held_acc']['p_two_sided']:.5f}`); "
        f"vs `10b-Qwen3-IMMv2-Episodic` `Δ={b1_wilcoxon[f'{imm_p}_vs_10b-Qwen3-IMMv2-Episodic']['held_acc']['mean_diff']:+.4f}` (`p={b1_wilcoxon[f'{imm_p}_vs_10b-Qwen3-IMMv2-Episodic']['held_acc']['p_two_sided']:.5f}`).",
        "",
        "## Task B2: LongMemEval-Oracle 16 Sessions (10-Seed Summary)",
        "",
        "| Arm | Trainable | Sub Recall | Token F1 | Stale Intr % | Bal Abs % | Abs Rec % | NonAbs Spec % | GC PPL | GC Drift % | Extra Tok | Lat (ms) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for arm in b2_arms:
        a = b2_arm_stats[arm]
        lines.append(
            f"| `{arm}` | {a['params_trainable']:,} | "
            f"{a['substring_recall']['mean']:.4f} ± {a['substring_recall']['std']:.4f} | "
            f"{a['token_f1']['mean']:.4f} ± {a['token_f1']['std']:.4f} | "
            f"{a['stale_fact_intrusion_pct']['mean']:.2f}% | "
            f"{a['balanced_abstention_acc_pct']['mean']:.2f}% | "
            f"{a['abstention_abs_recall_pct']['mean']:.2f}% | "
            f"{a['abstention_nonabs_spec_pct']['mean']:.2f}% | "
            f"{a['general_chat_ppl']['mean']:.2f} | "
            f"{a['general_chat_ppl_drift_pct']['mean']:+.2f}% | "
            f"{a['extra_context_tokens']['mean']:.1f} | "
            f"{a['query_latency_ms']['mean']:.1f} |"
        )
    lines.extend(["", "### B2 Paired Wilcoxon (`10b-Qwen3-IMMv2-Hybrid` vs Rivals)"])
    for comp_name, comp in b2_wilcoxon.items():
        parts = [f"{m}: `Δ={v['mean_diff']:+.4f}` (`p={v['p_two_sided']:.5f}`)" for m, v in comp.items()]
        lines.append(f"- `{comp_name}`: " + ", ".join(parts))

    lines.extend([
        "",
        "## Mechanistic X-Ray Summary (10 Seeds)",
        "",
        "| Diagnostic | Mean ± Std |",
        "|---|---:|",
    ])
    for k, v in xray_summary.items():
        lines.append(f"| `{k}` | {v['mean']:.4f} ± {v['std']:.4f} |")

    lines.extend([
        "",
        "## Blind Seed 8 Holdout",
        "",
        f"- **B1:** `IMMv2-Persistent` Held Acc `{blind_b1['10b-Qwen3-IMMv2-Persistent']['held_acc']:.4f}` (`mdl_auroc={blind_b1['10b-Qwen3-IMMv2-Persistent']['mdl_auroc']:.4f}`), "
        f"`GatedDeltaNet` `{blind_b1['10b-Qwen3-GatedDeltaNet']['held_acc']:.4f}`, `0p-ActionStep-Empirical` `{blind_b1['0p-ActionStep-Empirical']['held_acc']:.4f}`.",
        "- **B2:** " + ", ".join(
            f"`{a}` (rec={blind_b2[a]['substring_recall']:.4f}, f1={blind_b2[a]['token_f1']:.4f}, bal_abs={blind_b2[a]['balanced_abstention_acc_pct']:.1f}%, drift={blind_b2[a]['general_chat_ppl_drift_pct']:+.1f}%)"
            for a in b2_arms
        ),
        "",
        "## Pre-Locked Gate Evaluation",
        "",
        "| Gate | Observed | Threshold | Status |",
        "|---|---|---|---|",
    ])
    for gname, ginfo in gate_checks.items():
        status = "PASS" if ginfo["passed"] else "FAIL"
        obs = ginfo["observed"]
        obs_str = f"{obs:.4f}" if isinstance(obs, float) else json.dumps(obs)
        lines.append(f"| `{gname}` | `{obs_str}` | `{ginfo['threshold']}` | **{status}** |")

    (docs_dir / "stage10b-verdict.md").write_text("\n".join(lines) + "\n")
    return numbers
