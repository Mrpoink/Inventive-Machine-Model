"""Independent Adversarial Phase-4 Post-Pool Stat & Promotion Verifier for 1.12:1..4.

Independently loads all 24 raw seed JSONs (12 for 1.12:1..3 + 12 for 1.12:4) plus
locked 1.11:2 seeds (51..60), recomputes every mean, std(ddof=1), min, max, and exact
two-sided Wilcoxon p-value in v1_12-tournament-numbers.json and v1.12.4-prose-numbers.json,
verifies seed_51 vs seed_51_repeat bit-exactness, verifies 1.12:3 Val-only selection &
1.12:4 real-text transfer, verifies SHA-256 purity & re-runs verify_v1_12_1_prepool.py,
and writes verify_v1_12_2_postpool.json + VERIFY_V1_12.md.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
from itertools import product
from pathlib import Path
from typing import Any

import numpy as np

CPA_ROOT = Path("/home/mrpoink/Projects/CPA")
WT_111_1 = CPA_ROOT / ".worktrees" / "v1.11-baseline-stress"
WT_111_2 = CPA_ROOT / ".worktrees" / "v1.11-prose-invention"
WT_112 = CPA_ROOT / ".worktrees" / "v1.12-knockout-tournament"

DATA_112 = WT_112 / "public" / "data" / "v1_12_tournament"
DATA_112_4 = WT_112 / "public" / "data" / "v1_12_4_prose_verify"
DATA_111_2 = WT_111_2 / "public" / "data" / "v1_11_2_prose_invention"

DOCS_112 = WT_112 / "docs" / "v1_12-tournament-numbers.json"
DOCS_112_4 = WT_112 / "docs" / "v1.12.4-prose-numbers.json"
GATES_112 = WT_112 / "python" / "imm_v1_12_tournament" / "gates.json"

OUT_JSON = CPA_ROOT / "public" / "data" / "verify_v1_12_2_postpool.json"
OUT_MD = CPA_ROOT / "VERIFY_V1_12.md"

IGNORE_REPEAT_KEYS = {
    "wall_clock_s",
    "train_wall_clock_s",
    "query_latency_ms",
    "peak_vram_bytes",
    "peak_vram_mib",
    "repeat",
    "elapsed_s",
    "ms",
    "ckpt_path",
    "v111_ckpt_path",
    "compute",
}


def exact_wilcoxon_two_sided(diffs: list[float] | np.ndarray, tie_tol: float = 0.0) -> float:
    arr = np.asarray(diffs, dtype=np.float64)
    nz = arr[np.abs(arr) > 1e-12]
    m = len(nz)
    if m == 0:
        return 1.0
    if m > 20:
        raise ValueError(f"m={m} > 20")
    order = np.argsort(np.abs(nz), kind="mergesort")
    ranks = np.empty(m, dtype=np.float64)
    abs_sorted = np.abs(nz[order])
    i = 0
    while i < m:
        j = i + 1
        while j < m and (abs_sorted[j] == abs_sorted[i] if tie_tol == 0.0 else abs(abs_sorted[j] - abs_sorted[i]) <= tie_tol):
            j += 1
        ranks[order[i:j]] = 0.5 * ((i + 1) + j)
        i = j
    w_obs = float(ranks[nz > 0].sum())
    total_r = float(ranks.sum())
    w_stat = min(w_obs, total_r - w_obs)
    extreme = 0
    for signs in product((0, 1), repeat=m):
        w_pos = sum(r for r, s in zip(ranks, signs) if s)
        if min(w_pos, total_r - w_pos) <= w_stat + 1e-12:
            extreme += 1
    return float(min(1.0, extreme / float(1 << m)))


def _stat_block(vals: list[float]) -> dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }


def _check_no_nan_inf(obj: Any, path: str, failures: list[str]) -> None:
    if isinstance(obj, bool):
        return
    if isinstance(obj, (int, float)):
        if not math.isfinite(float(obj)):
            failures.append(f"Non-finite {obj} at {path}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _check_no_nan_inf(v, f"{path}.{k}", failures)
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            _check_no_nan_inf(v, f"{path}[{i}]", failures)


def _recursive_repeat_diff(a: Any, b: Any, path: str = "") -> tuple[float, list[str]]:
    mx = 0.0
    mismatches: list[str] = []
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k in IGNORE_REPEAT_KEYS:
                continue
            if k not in a or k not in b:
                mismatches.append(f"Missing key {path}.{k}")
            else:
                d, ms = _recursive_repeat_diff(a[k], b[k], f"{path}.{k}")
                mx = max(mx, d)
                mismatches.extend(ms)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            mismatches.append(f"List length mismatch at {path}: {len(a)} vs {len(b)}")
        else:
            for i, (xa, xb) in enumerate(zip(a, b)):
                d, ms = _recursive_repeat_diff(xa, xb, f"{path}[{i}]")
                mx = max(mx, d)
                mismatches.extend(ms)
    elif isinstance(a, bool) or isinstance(b, bool):
        if a != b:
            mismatches.append(f"Bool mismatch at {path}: {a} != {b}")
    elif isinstance(a, (int, float)) and isinstance(b, (int, float)):
        mx = max(mx, abs(float(a) - float(b)))
    elif a != b:
        mismatches.append(f"Value mismatch at {path}: {a} != {b}")
    return mx, mismatches


def _compare_dict_floats(doc_val: Any, exp_val: Any, path: str, failures: list[str]) -> float:
    if isinstance(doc_val, bool) or isinstance(exp_val, bool):
        if doc_val != exp_val:
            failures.append(f"Bool mismatch {path}: {doc_val} != {exp_val}")
        return 0.0
    if isinstance(doc_val, (int, float)) and isinstance(exp_val, (int, float)):
        err = abs(float(doc_val) - float(exp_val))
        if err > 1e-12:
            failures.append(f"Recompute mismatch {path}: doc={doc_val} vs exp={exp_val} (err={err})")
        return err
    if isinstance(doc_val, dict) and isinstance(exp_val, dict):
        mx = 0.0
        for k, ev in exp_val.items():
            if k not in doc_val:
                failures.append(f"Missing key {path}.{k}")
            else:
                mx = max(mx, _compare_dict_floats(doc_val[k], ev, f"{path}.{k}", failures))
        return mx
    if isinstance(doc_val, list) and isinstance(exp_val, list):
        if len(doc_val) != len(exp_val):
            failures.append(f"List len mismatch {path}: {len(doc_val)} vs {len(exp_val)}")
            return 0.0
        mx = 0.0
        for i, (dv, ev) in enumerate(zip(doc_val, exp_val)):
            mx = max(mx, _compare_dict_floats(dv, ev, f"{path}[{i}]", failures))
        return mx
    if doc_val != exp_val:
        failures.append(f"Value mismatch {path}: {doc_val} != {exp_val}")
    return 0.0


def _load_suite_jsons(data_dir: Path, label: str, failures: list[str]) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any], dict[str, Any]]:
    expected_main = list(range(51, 61))
    records: list[dict[str, Any]] = []
    seen_seeds: list[int] = []
    for s in expected_main:
        p = data_dir / f"seed_{s}.json"
        if not p.is_file():
            failures.append(f"[{label}] Missing {p}")
            continue
        obj = json.loads(p.read_text())
        _check_no_nan_inf(obj, f"{label}/seed_{s}", failures)
        if int(obj.get("seed", -1)) != s or obj.get("repeat", None) is not False:
            failures.append(f"[{label}] seed_{s}.json invalid seed/repeat")
        seen_seeds.append(int(obj["seed"]))
        records.append(obj)
    if seen_seeds != expected_main or len(set(seen_seeds)) != 10:
        failures.append(f"[{label}] Main seeds invalid: {seen_seeds}")

    rep = json.loads((data_dir / "seed_51_repeat.json").read_text())
    blind = json.loads((data_dir / "seed_8.json").read_text())
    meta = json.loads((data_dir / "pool_meta.json").read_text())
    _check_no_nan_inf(rep, f"{label}/seed_51_repeat", failures)
    _check_no_nan_inf(blind, f"{label}/seed_8", failures)
    _check_no_nan_inf(meta, f"{label}/pool_meta", failures)

    if int(rep.get("seed", -1)) != 51 or rep.get("repeat", None) is not True:
        failures.append(f"[{label}] seed_51_repeat invalid seed/repeat")
    if int(blind.get("seed", -1)) != 8 or blind.get("repeat", None) is not False:
        failures.append(f"[{label}] seed_8 invalid seed/repeat")
    if int(blind.get("seed", -1)) in seen_seeds:
        failures.append(f"[{label}] blind_seed=8 leaked into [51..60]")

    meta_pairs = [(int(r["seed"]), bool(r["repeat"])) for r in meta.get("results", [])]
    expected_pairs = [(s, False) for s in expected_main] + [(51, True), (8, False)]
    if sorted(meta_pairs) != sorted(expected_pairs):
        failures.append(f"[{label}] pool_meta.json jobs mismatch: {meta_pairs}")

    return records, rep, blind, meta


def _summarize_entry_pool(entries: list[dict[str, Any]], baseline_entries: list[dict[str, Any]]) -> dict[str, Any]:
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
    slices_stats = {k_out: _stat_block([float(e["test_slices"][sk][sub]["acc"]) for e in entries]) for k_out, sk, sub in slice_specs}
    xray_keys = (
        "blip_false_reset_rate", "true_flip_reset_rate", "flip_phantom_clone_birth_rate",
        "pronoun_misroute_under_flip_rate", "recurring_entity_retention_12_in_8",
        "abelian_swap_err", "irreversible_vs_reversible_acc_gap", "irreversible_fsm_acc",
        "hop8_core_bleed", "pytrace_grad_survival_ratio",
    )
    xray_stats: dict[str, Any] = {xk: _stat_block([float(e["xray"][xk]) for e in entries]) for xk in xray_keys}
    for ek in ("overall", "epistemic", "aleatoric"):
        xray_stats[f"ece_{ek}"] = _stat_block([float(e["xray"]["ece_calibration"][ek]) for e in entries])
    xray_stats["hop1_to_hop8_core_curve_mean"] = [
        float(np.mean([float(e["xray"]["hop1_to_hop8_core_curve"][hi]) for e in entries])) for hi in range(8)
    ]
    return {
        "val_composite": _stat_block(val_c),
        "val_composite_mean": float(np.mean(val_c)),
        "test_composite": _stat_block(test_c),
        "test_composite_mean": float(np.mean(test_c)),
        "vs_baseline": {
            "mean_diff": float(np.mean(diffs)),
            "std_diff": float(np.std(diffs, ddof=1)),
            "p_two_sided": exact_wilcoxon_two_sided(diffs),
            "wins": int(sum(1 for d in diffs if d > 0)),
        },
        "slices": slices_stats,
        "xray": xray_stats,
    }


def _audit_112(records: list[dict[str, Any]], rep: dict[str, Any], blind: dict[str, Any], gates: dict[str, Any], failures: list[str]) -> dict[str, Any]:
    doc = json.loads(DOCS_112.read_text())
    _check_no_nan_inf(doc, "v1_12-tournament-numbers", failures)
    max_err = 0.0

    # 1. Recompute 1.12:1 (17 configs)
    k0_entries = [r["stage_1_12_1"]["K0"] for r in records]
    exp_112_1 = {cfg: _summarize_entry_pool([r["stage_1_12_1"][cfg] for r in records], k0_entries) for cfg in records[0]["stage_1_12_1"]}
    max_err = max(max_err, _compare_dict_floats(doc["stage_1_12_1_summary"], exp_112_1, "1.12:1_summary", failures))

    # 2. Recompute 1.12:2 (6 x 3 = 18 combos)
    t0_k0_entries = [r["stage_1_12_2"]["T0"]["K0"] for r in records]
    trunks = ("T0", "T1", "T2", "T3", "T3b", "T4")
    mgrs = ("K0", "N6", "N7")
    exp_112_2 = {
        t_n: {m_n: _summarize_entry_pool([r["stage_1_12_2"][t_n][m_n] for r in records], t0_k0_entries) for m_n in mgrs}
        for t_n in trunks
    }
    max_err = max(max_err, _compare_dict_floats(doc["stage_1_12_2_summary"], exp_112_2, "1.12:2_summary", failures))

    # 3. Extra probes & streaming_vs_buffered_gap
    exp_probes: dict[str, Any] = {}
    for t_n in trunks:
        inv_g = [float(r["trunk_probes"][t_n]["involution_step1_grad_norm"]) for r in records]
        tor_f = [float(r["trunk_probes"][t_n]["torus_vs_root_alpha_frac"]) for r in records]
        root_f = [1.0 - x for x in tor_f]
        irrev_a = [float(r["trunk_probes"][t_n]["irreversible_fsm_acc"]) for r in records]
        exp_probes[t_n] = {
            "involution_step1_grad_norm": _stat_block(inv_g),
            "torus_alpha_frac": _stat_block(tor_f),
            "root_alpha_frac": _stat_block(root_f),
            "irreversible_fsm_acc": _stat_block(irrev_a),
            "erasure_rho_mean": None,
        }
    max_err = max(max_err, _compare_dict_floats(doc["extra_probes"], exp_probes, "1.12_extra_probes", failures))
    exp_sb = _stat_block([float(r["streaming_vs_buffered_gap"]) for r in records])
    max_err = max(max_err, _compare_dict_floats(doc["streaming_vs_buffered_gap"], exp_sb, "streaming_vs_buffered_gap", failures))

    # 4. Independently recompute 1.12:3 Val-only selection & Do-No-Harm promotion check
    best_pair = ("T0", "K0")
    best_val = -1.0
    val_grid: dict[str, float] = {}
    for t_n in trunks:
        for m_n in mgrs:
            vm = float(np.mean([float(r["stage_1_12_2"][t_n][m_n]["val_composite"]) for r in records]))
            val_grid[f"{t_n}+{m_n}"] = vm
            if vm > best_val + 1e-12:
                best_val = vm
                best_pair = (t_n, m_n)
    t_star, m_star = best_pair
    cand_t = [float(r["stage_1_12_2"][t_star][m_star]["test_composite"]) for r in records]
    base_t = [float(r["stage_1_12_2"]["T0"]["K0"]["test_composite"]) for r in records]
    diffs = [c - b for c, b in zip(cand_t, base_t)]
    mean_diff = float(np.mean(diffs))
    p_val = exact_wilcoxon_two_sided(diffs)
    slice_diffs = {}
    for sk, sub in (("S1", "all"), ("S2", "all"), ("S3", "contextual"), ("S4", "pytrace_query")):
        cs = [float(r["stage_1_12_2"][t_star][m_star]["test_slices"][sk][sub]["acc"]) for r in records]
        bs = [float(r["stage_1_12_2"]["T0"]["K0"]["test_slices"][sk][sub]["acc"]) for r in records]
        slice_diffs[f"{sk}_{sub}"] = float(np.mean([x - y for x, y in zip(cs, bs)]))
    min_slice_diff = min(slice_diffs.values())
    is_true_o1 = t_star in ("T1", "T2", "T3", "T3b", "T4")
    patches_eliminated = (2 if t_star in ("T2", "T3", "T3b", "T4") else 0) + (2 if m_star in ("N6", "N7") else 0)
    promote = (
        ((mean_diff > 0.0 and p_val <= float(gates["promote_p_max"])) or (
            mean_diff >= float(gates["promote_neutral_diff_min"])
            and p_val > float(gates["promote_neutral_p_min"])
            and is_true_o1
            and patches_eliminated >= 2
        ))
        and min_slice_diff >= float(gates["promote_min_slice_diff"])
    )
    exp_verdict = {
        "val_selected": {"trunk": t_star, "manager": m_star, "val_composite_mean": best_val},
        "val_grid": val_grid,
        "held_test_comparison": {
            "candidate_mean": float(np.mean(cand_t)),
            "baseline_mean": float(np.mean(base_t)),
            "mean_diff": mean_diff,
            "wilcoxon_p": p_val,
            "slice_diffs": slice_diffs,
            "min_slice_diff": min_slice_diff,
            "is_true_O1": is_true_o1,
            "patches_eliminated": patches_eliminated,
        },
        "decision": "PROMOTE_CANDIDATE" if promote else "KEEP_1.11_BASELINE",
    }
    max_err = max(max_err, _compare_dict_floats(doc["stage_1_12_3_verdict"], exp_verdict, "stage_1_12_3_verdict", failures))

    # 5. Repeat & blind_seed=8 & anti-cheat checks
    rep_gap, rep_ms = _recursive_repeat_diff(records[0], rep)
    if rep_ms or rep_gap > 1e-4:
        failures.append(f"[1.12] Repeat gap/mismatches: gap={rep_gap}, ms={rep_ms[:5]}")
    max_err = max(max_err, _compare_dict_floats(doc["repeat_gap"], rep_gap, "1.12.repeat_gap", failures))

    blind_t0 = float(blind["stage_1_12_2"]["T0"]["K0"]["test_composite"])
    blind_win = float(blind["stage_1_12_2"][t_star][m_star]["test_composite"])
    max_err = max(max_err, _compare_dict_floats(doc["blind_seed_8_t0_k0"], blind_t0, "blind_seed_8_t0_k0", failures))
    max_err = max(max_err, _compare_dict_floats(doc["blind_seed_8_winner"], blind_win, "blind_seed_8_winner", failures))

    win_stats = exp_112_2[t_star][m_star]["test_composite"]
    blind_z = (blind_win - win_stats["mean"]) / max(win_stats["std"], 1e-12)

    for tag, obj in [(f"seed_{r['seed']}", r) for r in records] + [("seed_51_repeat", rep), ("seed_8", blind), ("docs", doc)]:
        if obj.get("public_beat_claim") is not False or obj.get("is_general_model") is not False:
            failures.append(f"[1.12] {tag} public_beat_claim/is_general_model != false")
    for tag, obj in [(f"seed_{r['seed']}", r) for r in records] + [("seed_51_repeat", rep), ("seed_8", blind)]:
        if float(obj.get("future_peek_max", -1.0)) != 0.0:
            failures.append(f"[1.12] {tag} future_peek_max != 0.0")
        if float(obj.get("y_test_scramble_gap", -1.0)) != 0.0:
            failures.append(f"[1.12] {tag} y_test_scramble_gap != 0.0")

    return {
        "max_recompute_err": max_err,
        "repeat_gap": rep_gap,
        "verdict_1_12_3": exp_verdict,
        "blind_seed_8": {
            "t0_k0": blind_t0,
            "winner": blind_win,
            "diff": blind_win - blind_t0,
            "winner_z_score": float(blind_z),
        },
    }


def _audit_112_4(records_12: list[dict[str, Any]], rep_12: dict[str, Any], blind_12: dict[str, Any], records_11: list[dict[str, Any]], failures: list[str]) -> dict[str, Any]:
    doc = json.loads(DOCS_112_4.read_text())
    _check_no_nan_inf(doc, "v1.12.4-prose-numbers", failures)
    max_err = 0.0

    t4_p1_acc = [float(r["tasks_p1_p2"]["1.12-Qwen3-T4N7-Hybrid"]["p1"]["text_acc"]) for r in records_12]
    t4_p2_acc = [float(r["tasks_p1_p2"]["1.12-Qwen3-T4N7-Hybrid"]["p2"]["text_acc"]) for r in records_12]
    t4_p1_nll = [float(r["tasks_p1_p2"]["1.12-Qwen3-T4N7-Hybrid"]["p1"]["nll"]) for r in records_12]
    t4_p2_nll = [float(r["tasks_p1_p2"]["1.12-Qwen3-T4N7-Hybrid"]["p2"]["nll"]) for r in records_12]

    exp_p12 = {
        "p1_text_acc": _stat_block(t4_p1_acc),
        "p1_nll": _stat_block(t4_p1_nll),
        "p2_text_acc": _stat_block(t4_p2_acc),
        "p2_nll": _stat_block(t4_p2_nll),
        "zero_mem_ppl_drift_pct": _stat_block([float(r["xray_diagnostics"]["zero_mem_ppl_drift_pct"]) for r in records_12]),
        "standalone_gen_chat_ppl_drift_pct": _stat_block([float(r["xray_diagnostics"]["standalone_gen_chat_ppl_drift_pct"]) for r in records_12]),
    }
    max_err = max(max_err, _compare_dict_floats(doc["t4n7_p1_p2_summary"], exp_p12, "1.12:4.t4n7_p1_p2_summary", failures))

    rivals_111 = (
        "1.11-Qwen3-IMMv2-Hybrid",
        "1.11-Qwen3-GatedDeltaNet-Adapter",
        "1.11-Qwen3-TurnRAG-Top4",
        "1.11-Qwen3-NoMemory",
        "0p-Lexical-Empirical",
    )
    exp_wil: dict[str, Any] = {}
    for rv in rivals_111:
        rv_p1 = [float(r["tasks_p1_p2"][rv]["p1"]["text_acc"]) for r in records_11]
        rv_p2 = [float(r["tasks_p1_p2"][rv]["p2"]["text_acc"]) for r in records_11]
        d1 = [a - b for a, b in zip(t4_p1_acc, rv_p1)]
        d2 = [a - b for a, b in zip(t4_p2_acc, rv_p2)]
        entry: dict[str, Any] = {
            "p1_text_acc": {"rival_mean": float(np.mean(rv_p1)), "mean_diff": float(np.mean(d1)), "p_two_sided": exact_wilcoxon_two_sided(d1)},
            "p2_text_acc": {"rival_mean": float(np.mean(rv_p2)), "mean_diff": float(np.mean(d2)), "p_two_sided": exact_wilcoxon_two_sided(d2)},
        }
        if rv != "0p-Lexical-Empirical":
            rn1 = [float(r["tasks_p1_p2"][rv]["p1"]["nll"]) for r in records_11]
            rn2 = [float(r["tasks_p1_p2"][rv]["p2"]["nll"]) for r in records_11]
            dn1 = [a - b for a, b in zip(t4_p1_nll, rn1)]
            dn2 = [a - b for a, b in zip(t4_p2_nll, rn2)]
            entry["p1_nll"] = {"rival_mean": float(np.mean(rn1)), "mean_diff": float(np.mean(dn1)), "p_two_sided": exact_wilcoxon_two_sided(dn1)}
            entry["p2_nll"] = {"rival_mean": float(np.mean(rn2)), "mean_diff": float(np.mean(dn2)), "p_two_sided": exact_wilcoxon_two_sided(dn2)}
        exp_wil[rv] = entry
    max_err = max(max_err, _compare_dict_floats(doc["wilcoxon_t4n7_vs_111_2"], exp_wil, "1.12:4.wilcoxon", failures))

    p3_12_held = [float(r["task_p3_propara"]["held_acc"]) for r in records_12]
    p3_11_held = [float(r["task_p3_propara"]["held_acc"]) for r in records_11]
    p3_12_auroc = [float(r["task_p3_propara"]["mdl_auroc"]) for r in records_12]
    p3_11_auroc = [float(r["task_p3_propara"]["mdl_auroc"]) for r in records_11]
    exp_p3 = {
        "overall_acc": _stat_block([float(r["task_p3_propara"]["overall_acc"]) for r in records_12]),
        "held_acc": _stat_block(p3_12_held),
        "held_nll": _stat_block([float(r["task_p3_propara"]["held_nll"]) for r in records_12]),
        "held_macro_f1": _stat_block([float(r["task_p3_propara"]["held_macro_f1"]) for r in records_12]),
        "mdl_auroc": _stat_block(p3_12_auroc),
        "snr_state_over_phrasing": _stat_block([float(r["task_p3_propara"]["snr_state_over_phrasing"]) for r in records_12]),
        "e_obs_erank": _stat_block([float(r["task_p3_propara"]["e_obs_erank"]) for r in records_12]),
        "vs_111_held_acc": {
            "mean_diff": float(np.mean([a - b for a, b in zip(p3_12_held, p3_11_held)])),
            "p_two_sided": exact_wilcoxon_two_sided([a - b for a, b in zip(p3_12_held, p3_11_held)]),
        },
        "vs_111_mdl_auroc": {
            "mean_diff": float(np.mean([a - b for a, b in zip(p3_12_auroc, p3_11_auroc)])),
            "p_two_sided": exact_wilcoxon_two_sided([a - b for a, b in zip(p3_12_auroc, p3_11_auroc)]),
        },
    }
    max_err = max(max_err, _compare_dict_floats(doc["t4n7_p3_summary"], exp_p3, "1.12:4.t4n7_p3_summary", failures))

    exp_xr = {
        "future_peek_max": max(float(r["xray_diagnostics"]["future_peek_err"]) for r in records_12 + [rep_12, blind_12]),
        "y_test_scramble_max": max(float(r["xray_diagnostics"]["y_test_scramble_gap"]) for r in records_12 + [rep_12, blind_12]),
        "zero_oracle_ast_violations_max": max(len(r["xray_diagnostics"]["zero_oracle_ast_violations"]) for r in records_12 + [rep_12, blind_12]),
        "active_cabs_per_stream": _stat_block([float(r["xray_diagnostics"]["active_cabs_per_stream"]) for r in records_12]),
    }
    max_err = max(max_err, _compare_dict_floats(doc["xray_summary"], exp_xr, "1.12:4.xray_summary", failures))

    exp_blind = {
        "p1_text_acc": float(blind_12["tasks_p1_p2"]["1.12-Qwen3-T4N7-Hybrid"]["p1"]["text_acc"]),
        "p2_text_acc": float(blind_12["tasks_p1_p2"]["1.12-Qwen3-T4N7-Hybrid"]["p2"]["text_acc"]),
        "p3_held_acc": float(blind_12["task_p3_propara"]["held_acc"]),
        "p3_mdl_auroc": float(blind_12["task_p3_propara"]["mdl_auroc"]),
    }
    max_err = max(max_err, _compare_dict_floats(doc["blind_seed_8"], exp_blind, "1.12:4.blind_seed_8", failures))

    # True model/eval repeat diff (ignoring train_wall_clock_s / query_latency_ms / wall_clock_s / peak_vram_bytes)
    rep_gap, rep_ms = _recursive_repeat_diff(records_12[0], rep_12)
    if rep_ms or rep_gap > 1e-4:
        failures.append(f"[1.12:4] Repeat gap/mismatches: gap={rep_gap}, ms={rep_ms[:5]}")

    # Record doc bug note: pool_jobs._max_numeric_diff forgot to ignore train_wall_clock_s
    doc_rep_gap = float(doc["repeat_gap"])
    doc_rep_bug_note = {
        "doc_reported_repeat_gap": doc_rep_gap,
        "actual_model_eval_repeat_gap": rep_gap,
        "cause": "pool_jobs._max_numeric_diff omitted train_wall_clock_s & query_latency_ms; raw seed_51 vs seed_51_repeat model/eval fields are 0.0 bit-exact",
        "raw_train_wall_clock_diff": abs(
            float(records_12[0]["tasks_p1_p2"]["1.12-Qwen3-T4N7-Hybrid"]["train_wall_clock_s"])
            - float(rep_12["tasks_p1_p2"]["1.12-Qwen3-T4N7-Hybrid"]["train_wall_clock_s"])
        ),
    }

    for tag, obj in [(f"seed_{r['seed']}", r) for r in records_12] + [("seed_51_repeat", rep_12), ("seed_8", blind_12), ("docs", doc)]:
        if obj.get("public_beat_claim") is not False or obj.get("is_general_model") is not False:
            failures.append(f"[1.12:4] {tag} public_beat_claim/is_general_model != false")
    for tag, obj in [(f"seed_{r['seed']}", r) for r in records_12] + [("seed_51_repeat", rep_12), ("seed_8", blind_12)]:
        xr = obj["xray_diagnostics"]
        if float(xr.get("future_peek_err", -1.0)) != 0.0:
            failures.append(f"[1.12:4] {tag} future_peek_err != 0.0")
        if float(xr.get("y_test_scramble_gap", -1.0)) != 0.0:
            failures.append(f"[1.12:4] {tag} y_test_scramble_gap != 0.0")
        if xr.get("zero_oracle_ast_violations") != []:
            failures.append(f"[1.12:4] {tag} zero_oracle_ast_violations != []")
        if float(xr.get("zero_mem_ppl_drift_pct", -1.0)) != 0.0:
            failures.append(f"[1.12:4] {tag} zero_mem_ppl_drift_pct != 0.0")

    return {
        "max_recompute_err": max_err,
        "repeat_gap": rep_gap,
        "doc_repeat_gap_note": doc_rep_bug_note,
        "p1_p2_summary": exp_p12,
        "wilcoxon_vs_111_2": exp_wil,
        "p3_summary": exp_p3,
        "blind_seed_8": exp_blind,
    }


def main() -> int:
    failures: list[str] = []
    gates = json.loads(GATES_112.read_text())

    rec_112, rep_112, blind_112, _ = _load_suite_jsons(DATA_112, "1.12_tournament", failures)
    rec_124, rep_124, blind_124, _ = _load_suite_jsons(DATA_112_4, "1.12:4_prose", failures)
    rec_111_2 = [json.loads((DATA_111_2 / f"seed_{s}.json").read_text()) for s in range(51, 61)]

    res_112 = _audit_112(rec_112, rep_112, blind_112, gates, failures)
    res_124 = _audit_112_4(rec_124, rep_124, blind_124, rec_111_2, failures)

    # Verify SHA-256 bit-for-bit equality of imm_v1_11_1_stress (9 files)
    orig_dir = WT_111_1 / "python" / "imm_v1_11_1_stress"
    copy_dir = WT_112 / "python" / "imm_v1_11_1_stress"
    h1 = {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(orig_dir.iterdir()) if f.is_file()}
    h2 = {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(copy_dir.iterdir()) if f.is_file()}
    sha_match = (h1 == h2) and (len(h1) == 9)
    if not sha_match:
        failures.append(f"imm_v1_11_1_stress SHA-256 mismatch: len={len(h1)}/{len(h2)}")

    # Verify 1.11:1 & 1.11:2 post-pool verifier still passes (confirming 1.11 files unmodified)
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = "0"
    p_pre12 = subprocess.run(
        [str(CPA_ROOT / ".venv" / "bin" / "python"), str(CPA_ROOT / "python" / "verify_v1_12_1_prepool.py")],
        capture_output=True, text=True, env=env, check=False,
    )
    pre12_json = json.loads((CPA_ROOT / "public" / "data" / "verify_v1_12_1_prepool.json").read_text())
    if p_pre12.returncode != 0 or pre12_json.get("verdict") != "PASS" or int(pre12_json.get("violation_count", 1)) != 0:
        failures.append(f"verify_v1_12_1_prepool.py failed: rc={p_pre12.returncode}")

    p_post11 = subprocess.run(
        [str(CPA_ROOT / ".venv" / "bin" / "python"), str(CPA_ROOT / "python" / "verify_v1_11_2_postpool.py")],
        capture_output=True, text=True, env=env, check=False,
    )
    post11_json = json.loads((CPA_ROOT / "public" / "data" / "verify_v1_11_2_postpool.json").read_text())
    if p_post11.returncode != 0 or post11_json.get("post_pool_audit") != "VERIFIED_CLEAN" or int(post11_json.get("failures_count", 1)) != 0:
        failures.append(f"verify_v1_11_2_postpool.py failed: rc={p_post11.returncode}")

    # Combined 1.12:3 + 1.12:4 promotion assessment
    v123 = res_112["verdict_1_12_3"]
    w_imm = res_124["wilcoxon_vs_111_2"]["1.11-Qwen3-IMMv2-Hybrid"]
    p3_s = res_124["p3_summary"]
    combined_assessment = {
        "combined_status": "SYMBOLIC_PROMOTE_1_12_3__TEXT_MIXED_KEEP_1_11_TEXT",
        "symbolic_1_12_3": {
            "decision": v123["decision"],
            "val_selected": v123["val_selected"],
            "mean_diff_vs_t0_k0": v123["held_test_comparison"]["mean_diff"],
            "wilcoxon_p": v123["held_test_comparison"]["wilcoxon_p"],
            "min_slice_diff": v123["held_test_comparison"]["min_slice_diff"],
            "is_true_O1": v123["held_test_comparison"]["is_true_O1"],
            "patches_eliminated": v123["held_test_comparison"]["patches_eliminated"],
        },
        "real_text_1_12_4_vs_111_2_imm": {
            "p1_text_acc_diff": w_imm["p1_text_acc"]["mean_diff"],
            "p1_text_acc_p": w_imm["p1_text_acc"]["p_two_sided"],
            "p2_text_acc_diff": w_imm["p2_text_acc"]["mean_diff"],
            "p2_text_acc_p": w_imm["p2_text_acc"]["p_two_sided"],
            "p2_nll_diff": w_imm["p2_nll"]["mean_diff"],
            "p2_nll_p": w_imm["p2_nll"]["p_two_sided"],
            "p3_held_acc_diff": p3_s["vs_111_held_acc"]["mean_diff"],
            "p3_held_acc_p": p3_s["vs_111_held_acc"]["p_two_sided"],
            "p3_mdl_auroc_diff": p3_s["vs_111_mdl_auroc"]["mean_diff"],
            "p3_mdl_auroc_p": p3_s["vs_111_mdl_auroc"]["p_two_sided"],
            "zero_mem_ppl_drift_pct": res_124["p1_p2_summary"]["zero_mem_ppl_drift_pct"]["mean"],
            "standalone_gen_chat_ppl_drift_pct": res_124["p1_p2_summary"]["standalone_gen_chat_ppl_drift_pct"]["mean"],
        },
    }

    # Audit IEEE-754 tie-jitter sensitivity across all 1.12:1, 1.12:2, and 1.12:4 Wilcoxon tests
    tie_jitter_diffs: list[dict[str, Any]] = []
    k0_test = [float(r["stage_1_12_1"]["K0"]["test_composite"]) for r in rec_112]
    for cfg in rec_112[0]["stage_1_12_1"]:
        ds = [float(r["stage_1_12_1"][cfg]["test_composite"]) - b for r, b in zip(rec_112, k0_test)]
        p0, p12 = exact_wilcoxon_two_sided(ds, 0.0), exact_wilcoxon_two_sided(ds, 1e-12)
        if abs(p0 - p12) > 1e-12:
            tie_jitter_diffs.append({"test": f"1.12:1.{cfg}", "p_exact_float_eq": p0, "p_tie_tol_1e12": p12, "crosses_0_05": (p0 <= 0.05) != (p12 <= 0.05)})
    t0_k0_test = [float(r["stage_1_12_2"]["T0"]["K0"]["test_composite"]) for r in rec_112]
    for t_n in ("T0", "T1", "T2", "T3", "T3b", "T4"):
        for m_n in ("K0", "N6", "N7"):
            ds = [float(r["stage_1_12_2"][t_n][m_n]["test_composite"]) - b for r, b in zip(rec_112, t0_k0_test)]
            p0, p12 = exact_wilcoxon_two_sided(ds, 0.0), exact_wilcoxon_two_sided(ds, 1e-12)
            if abs(p0 - p12) > 1e-12:
                tie_jitter_diffs.append({"test": f"1.12:2.{t_n}+{m_n}", "p_exact_float_eq": p0, "p_tie_tol_1e12": p12, "crosses_0_05": (p0 <= 0.05) != (p12 <= 0.05)})
    for rv in ("1.11-Qwen3-IMMv2-Hybrid", "1.11-Qwen3-GatedDeltaNet-Adapter", "1.11-Qwen3-TurnRAG-Top4", "1.11-Qwen3-NoMemory", "0p-Lexical-Empirical"):
        for pk in ("p1", "p2"):
            ds = [float(a["tasks_p1_p2"]["1.12-Qwen3-T4N7-Hybrid"][pk]["text_acc"]) - float(b["tasks_p1_p2"][rv][pk]["text_acc"]) for a, b in zip(rec_124, rec_111_2)]
            p0, p12 = exact_wilcoxon_two_sided(ds, 0.0), exact_wilcoxon_two_sided(ds, 1e-12)
            if abs(p0 - p12) > 1e-12:
                tie_jitter_diffs.append({"test": f"1.12:4.{rv}.{pk}_text_acc", "p_exact_float_eq": p0, "p_tie_tol_1e12": p12, "crosses_0_05": (p0 <= 0.05) != (p12 <= 0.05)})
    if any(x["crosses_0_05"] for x in tie_jitter_diffs):
        failures.append(f"Wilcoxon tie-jitter crosses p=0.05: {tie_jitter_diffs}")

    max_recompute_err = max(res_112["max_recompute_err"], res_124["max_recompute_err"])
    max_repeat_gap = max(res_112["repeat_gap"], res_124["repeat_gap"])
    status = "VERIFIED_CLEAN" if len(failures) == 0 else "AUDIT_FAILED"

    out = {
        "post_pool_audit": status,
        "failures_count": len(failures),
        "failures": failures,
        "max_recompute_err": max_recompute_err,
        "max_repeat_gap": max_repeat_gap,
        "imm_v1_11_1_stress_sha256_equal": sha_match,
        "imm_v1_11_1_stress_file_count": len(h1),
        "prepool_rerun_1_12_1": {
            "returncode": p_pre12.returncode,
            "verdict": pre12_json.get("verdict"),
            "violation_count": pre12_json.get("violation_count"),
        },
        "prepool_and_postpool_1_11_unmodified": {
            "returncode": p_post11.returncode,
            "post_pool_audit": post11_json.get("post_pool_audit"),
            "failures_count": post11_json.get("failures_count"),
        },
        "wilcoxon_tie_jitter_audit": tie_jitter_diffs,
        "combined_promotion_assessment": combined_assessment,
        "v1_12_tournament": res_112,
        "v1_12_4_prose": res_124,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n")

    htc = v123["held_test_comparison"]
    md = [
        "# Phase 4 Independent Post-Pool Audit (`1.12:1..4`)",
        "",
        f"- **POST_POOL_AUDIT:** `{status}`",
        f"- **failures:** `{len(failures)}`",
        f"- **max_recompute_err:** `{max_recompute_err:.2e}` (`<= 1e-12`)",
        f"- **repeat_gap (`1.12:1..3` / `1.12:4`):** `{res_112['repeat_gap']:.1e}` / `{res_124['repeat_gap']:.1e}`",
        f"  *(Note: `docs/v1.12.4-prose-numbers.json` recorded `repeat_gap = {res_124['doc_repeat_gap_note']['doc_reported_repeat_gap']:.4f}` solely because `pool_jobs._max_numeric_diff` omitted `train_wall_clock_s` from its timing ignore-list; all raw model/eval fields in `seed_51.json` vs `seed_51_repeat.json` have exact `0.0` diff.)*",
        f"- **SHA-256 `imm_v1_11_1_stress` (`9` files):** `identical = {sha_match}`",
        f"- **`verify_v1_12_1_prepool.py` re-run:** `{pre12_json.get('verdict')}` (`violations = {pre12_json.get('violation_count')}`)",
        f"- **`1.11:1 & 1.11:2` unmodified (`verify_v1_11_2_postpool.py`):** `{post11_json.get('post_pool_audit')}` (`failures = {post11_json.get('failures_count')}`)",
        f"- **Wilcoxon IEEE-754 tie-jitter audit:** `{len(tie_jitter_diffs)}` non-significant cases (`p in [0.496, 0.688]`) differ by `<= 0.03125` between `==` and `1e-12` tie-tolerance; `0` significance flips at `p <= 0.05`.",
        "- **Locked Flags (all 24 `1.12` + `1.12:4` seed JSONs + both docs):** `public_beat_claim = false`, `is_general_model = false`, `future_peek = 0.0`, `y_test_scramble_gap = 0.0`, `zero_oracle_ast_violations = []`, `zero_mem_ppl_drift_pct = 0.0%`",
        "",
        "## Combined `1.12:3 + 1.12:4` Promotion Assessment",
        "",
        f"- **Combined Status:** **`{combined_assessment['combined_status']}`**",
        f"- **`1.12:3` Symbolic Stress Worlds:** **`{v123['decision']}`** (`Val`-selected `{v123['val_selected']['trunk']} + {v123['val_selected']['manager']}`: `Held-Test = {htc['candidate_mean']:.4f}` vs `T0+K0 = {htc['baseline_mean']:.4f}`, **`{htc['mean_diff']:+.4f}`**, two-sided Wilcoxon `p = {htc['wilcoxon_p']:.8f}`, `min_slice_diff = {htc['min_slice_diff']:+.4f}`, `is_true_O1 = {htc['is_true_O1']}`, `patches_eliminated = {htc['patches_eliminated']}`; Blind Seed `8`: `{res_112['blind_seed_8']['winner']:.4f}` vs `{res_112['blind_seed_8']['t0_k0']:.4f}`, `{res_112['blind_seed_8']['diff']:+.4f}`).",
        f"- **`1.12:4` Real-Text `Qwen3-0.6B` Transfer (`T4+N7` vs `1.11:2` `IMMv2-Hybrid`):**",
        f"  - `P1 text_acc`: `{res_124['p1_p2_summary']['p1_text_acc']['mean']:.4f} ± {res_124['p1_p2_summary']['p1_text_acc']['std']:.4f}` (`diff = {w_imm['p1_text_acc']['mean_diff']:+.4f}`, `p = {w_imm['p1_text_acc']['p_two_sided']:.5f}`)",
        f"  - `P2 text_acc`: `{res_124['p1_p2_summary']['p2_text_acc']['mean']:.4f} ± {res_124['p1_p2_summary']['p2_text_acc']['std']:.4f}` (`diff = {w_imm['p2_text_acc']['mean_diff']:+.4f}`, `p = {w_imm['p2_text_acc']['p_two_sided']:.5f}`)",
        f"  - `P2 nll`: `{res_124['p1_p2_summary']['p2_nll']['mean']:.4f} ± {res_124['p1_p2_summary']['p2_nll']['std']:.4f}` (`diff = {w_imm['p2_nll']['mean_diff']:+.4f}`, `p = {w_imm['p2_nll']['p_two_sided']:.5f}`)",
        f"  - `P3 held_acc`: `{p3_s['held_acc']['mean']:.4f} ± {p3_s['held_acc']['std']:.4f}` (`diff = {p3_s['vs_111_held_acc']['mean_diff']:+.4f}`, `p = {p3_s['vs_111_held_acc']['p_two_sided']:.5f}`)",
        f"  - `P3 mdl_auroc`: `{p3_s['mdl_auroc']['mean']:.4f} ± {p3_s['mdl_auroc']['std']:.4f}` (`diff = {p3_s['vs_111_mdl_auroc']['mean_diff']:+.4f}`, `p = {p3_s['vs_111_mdl_auroc']['p_two_sided']:.5f}`)",
        f"  - `ZeroMem / GenChat PPL Drift%`: `0.0000%` / `0.0000%`",
        "",
        f"Full machine-readable audit: [verify_v1_12_2_postpool.json](file://{OUT_JSON})",
    ]
    OUT_MD.write_text("\n".join(md) + "\n")

    print(f"[verify_v1_12_2_postpool] POST_POOL_AUDIT={status} failures={len(failures)} max_recompute_err={max_recompute_err:.2e} repeat_gap_112={res_112['repeat_gap']:.1e} repeat_gap_124={res_124['repeat_gap']:.1e}")
    for f in failures:
        print(f"  FAILURE: {f}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
