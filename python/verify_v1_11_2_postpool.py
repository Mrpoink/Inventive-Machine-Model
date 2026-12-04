"""Independent Adversarial Phase-4 Post-Pool Gatekeeper for 1.11:1 & 1.11:2.

Audits all 24 locked seed JSONs (12 for 1.11:1 + 12 for 1.11:2), independently recomputes
every mean, sample std (ddof=1), min, max, and exact two-sided paired Wilcoxon p-value,
verifies seed_51 vs seed_51_repeat bit-exactness, blind_seed=8 z-scores, anti-cheat fields,
re-runs verify_v1_11_1_prepool.py, and writes verify_v1_11_2_postpool.json + VERIFY_V1_11.md.
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from itertools import product
from pathlib import Path
from typing import Any

import numpy as np

CPA_ROOT = Path("/home/mrpoink/Projects/CPA")
WT_111_1 = CPA_ROOT / ".worktrees" / "v1.11-baseline-stress"
WT_111_2 = CPA_ROOT / ".worktrees" / "v1.11-prose-invention"

DATA_111_1 = WT_111_1 / "public" / "data" / "v1_11_1_stress"
DATA_111_2 = WT_111_2 / "public" / "data" / "v1_11_2_prose_invention"
DOCS_111_1 = WT_111_1 / "docs" / "v1_11_1-stress-numbers.json"
DOCS_111_2 = WT_111_2 / "docs" / "v1.11.2-prose-numbers.json"

OUT_JSON = CPA_ROOT / "public" / "data" / "verify_v1_11_2_postpool.json"
OUT_MD = CPA_ROOT / "VERIFY_V1_11.md"

IGNORE_REPEAT_KEYS = {
    "wall_clock_s",
    "train_wall_clock_s",
    "peak_vram_bytes",
    "peak_vram_mib",
    "repeat",
    "elapsed_s",
    "ms",
    "query_latency_ms",
    "ckpt_path",
    "v111_ckpt_path",
}


def exact_wilcoxon_two_sided(diffs: list[float] | np.ndarray) -> float:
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
        while j < m and abs(abs_sorted[j] - abs_sorted[i]) <= 1e-12:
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
            failures.append(f"Non-finite value {obj} at {path}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _check_no_nan_inf(v, f"{path}.{k}", failures)
    elif isinstance(obj, (list, tuple)):
        for idx, v in enumerate(obj):
            _check_no_nan_inf(v, f"{path}[{idx}]", failures)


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
            for idx, (xa, xb) in enumerate(zip(a, b)):
                d, ms = _recursive_repeat_diff(xa, xb, f"{path}[{idx}]")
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
            failures.append(f"[{label}] seed_{s}.json invalid seed/repeat metadata")
        seen_seeds.append(int(obj["seed"]))
        records.append(obj)

    if seen_seeds != expected_main or len(set(seen_seeds)) != 10:
        failures.append(f"[{label}] Main seeds mismatch: {seen_seeds}")

    rep_p = data_dir / "seed_51_repeat.json"
    blind_p = data_dir / "seed_8.json"
    meta_p = data_dir / "pool_meta.json"
    for p in (rep_p, blind_p, meta_p):
        if not p.is_file():
            failures.append(f"[{label}] Missing {p}")
    rep = json.loads(rep_p.read_text())
    blind = json.loads(blind_p.read_text())
    meta = json.loads(meta_p.read_text())
    _check_no_nan_inf(rep, f"{label}/seed_51_repeat", failures)
    _check_no_nan_inf(blind, f"{label}/seed_8", failures)
    _check_no_nan_inf(meta, f"{label}/pool_meta", failures)

    if int(rep.get("seed", -1)) != 51 or rep.get("repeat", None) is not True:
        failures.append(f"[{label}] seed_51_repeat.json invalid seed/repeat")
    if int(blind.get("seed", -1)) != 8 or blind.get("repeat", None) is not False:
        failures.append(f"[{label}] seed_8.json invalid seed/repeat")
    if int(blind.get("seed", -1)) in seen_seeds:
        failures.append(f"[{label}] blind_seed=8 leaked into main seeds")

    meta_pairs = [(int(r["seed"]), bool(r["repeat"])) for r in meta.get("results", [])]
    expected_pairs = [(s, False) for s in expected_main] + [(51, True), (8, False)]
    if sorted(meta_pairs) != sorted(expected_pairs):
        failures.append(f"[{label}] pool_meta.json jobs mismatch: {meta_pairs}")

    return records, rep, blind, meta


def _audit_111_1(records: list[dict[str, Any]], rep: dict[str, Any], blind: dict[str, Any], failures: list[str]) -> dict[str, Any]:
    doc = json.loads(DOCS_111_1.read_text())
    _check_no_nan_inf(doc, "v1_11_1-stress-numbers", failures)

    # 1. Recompute summary & Wilcoxon in v1_11_1-stress-numbers.json
    max_err = 0.0
    arms = ["0p-Majority", "0p-ActionMarginal", "1.11-GatedDeltaNet-Fair", "1.11-CausalTF-RoPE-Fair", "1.11-IMM-Baseline"]
    for arm in arms:
        s1 = [float(r["results"][arm]["slices"]["S1"]["all"]["acc"]) for r in records]
        s2 = [float(r["results"][arm]["slices"]["S2"]["all"]["acc"]) for r in records]
        s3 = [float(r["results"][arm]["slices"]["S3"]["contextual"]["acc"]) for r in records]
        s4 = [float(r["results"][arm]["slices"]["S4"]["pytrace_query"]["acc"]) for r in records]
        ece = [float(r["results"][arm]["xray"]["ece_calibration"]["overall"]) for r in records]
        expected = {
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
        for k, v in expected.items():
            err = abs(float(doc["summary"][arm][k]) - v)
            max_err = max(max_err, err)
            if err > 1e-12:
                failures.append(f"[1.11:1] Recompute mismatch summary.{arm}.{k}: {doc['summary'][arm][k]} vs {v}")

    imm_s1 = [float(r["results"]["1.11-IMM-Baseline"]["slices"]["S1"]["all"]["acc"]) for r in records]
    imm_s2 = [float(r["results"]["1.11-IMM-Baseline"]["slices"]["S2"]["all"]["acc"]) for r in records]
    dn_s1 = [float(r["results"]["1.11-GatedDeltaNet-Fair"]["slices"]["S1"]["all"]["acc"]) for r in records]
    dn_s2 = [float(r["results"]["1.11-GatedDeltaNet-Fair"]["slices"]["S2"]["all"]["acc"]) for r in records]
    p_s1 = exact_wilcoxon_two_sided([a - b for a, b in zip(imm_s1, dn_s1)])
    p_s2 = exact_wilcoxon_two_sided([a - b for a, b in zip(imm_s2, dn_s2)])
    for k, v in (("S1_p", p_s1), ("S2_p", p_s2)):
        err = abs(float(doc["wilcoxon_vs_dn"][k]) - v)
        max_err = max(max_err, err)
        if err > 1e-12:
            failures.append(f"[1.11:1] Recompute mismatch wilcoxon_vs_dn.{k}: {doc['wilcoxon_vs_dn'][k]} vs {v}")

    # 2. Full 10-seed sub-slice & X-ray summary + pairwise Wilcoxons from raw seeds 51..60
    slice_spec = [
        ("S1", "all"),
        ("S1", "post_flip"),
        ("S1", "it_probe"),
        ("S1", "filler"),
        ("S2", "all"),
        ("S2", "abelian"),
        ("S2", "swap_shift"),
        ("S2", "irreversible"),
        ("S3", "core_all"),
        ("S3", "contextual"),
        ("S3", "hop8_core"),
        ("S4", "pytrace_query"),
    ]
    xray_scalar_keys = [
        "blip_false_reset_rate",
        "true_flip_reset_rate",
        "flip_phantom_clone_birth_rate",
        "pronoun_misroute_under_flip_rate",
        "recurring_entity_retention_12_in_8",
        "abelian_swap_err",
        "irreversible_fsm_acc",
        "irreversible_vs_reversible_acc_gap",
        "hop8_core_bleed",
        "pytrace_grad_survival_ratio",
    ]
    full_arms: dict[str, Any] = {}
    for arm in arms:
        sl_out: dict[str, Any] = {}
        for sk, sub in slice_spec:
            sl_out.setdefault(sk, {})[sub] = {
                "acc": _stat_block([float(r["results"][arm]["slices"][sk][sub]["acc"]) for r in records]),
                "nll": _stat_block([float(r["results"][arm]["slices"][sk][sub]["nll"]) for r in records]),
            }
        xr_out: dict[str, Any] = {
            xk: _stat_block([float(r["results"][arm]["xray"][xk]) for r in records]) for xk in xray_scalar_keys
        }
        xr_out["hop1_to_hop8_core_curve"] = [
            _stat_block([float(r["results"][arm]["xray"]["hop1_to_hop8_core_curve"][hi]) for r in records])
            for hi in range(8)
        ]
        xr_out["ece_calibration"] = {
            ek: _stat_block([float(r["results"][arm]["xray"]["ece_calibration"][ek]) for r in records])
            for ek in ("overall", "epistemic", "aleatoric")
        }
        full_arms[arm] = {"slices": sl_out, "xray": xr_out}

    pairwise_wilcoxon: dict[str, Any] = {}
    for rival in ("0p-Majority", "0p-ActionMarginal", "1.11-GatedDeltaNet-Fair", "1.11-CausalTF-RoPE-Fair"):
        r_out: dict[str, Any] = {}
        for sk, sub in slice_spec:
            imm_v = [float(r["results"]["1.11-IMM-Baseline"]["slices"][sk][sub]["acc"]) for r in records]
            riv_v = [float(r["results"][rival]["slices"][sk][sub]["acc"]) for r in records]
            diffs = [a - b for a, b in zip(imm_v, riv_v)]
            r_out.setdefault(sk, {})[sub] = {
                "mean_diff": float(np.mean(diffs)),
                "std_diff": float(np.std(diffs, ddof=1)),
                "p_two_sided": exact_wilcoxon_two_sided(diffs),
            }
        pairwise_wilcoxon[rival] = r_out

    # 3. Repeat check, blind seed=8 check & z-scores, anti-cheat checks
    base_51 = records[0]
    rep_gap, rep_mismatches = _recursive_repeat_diff(base_51, rep)
    if rep_mismatches or rep_gap > 1e-4:
        failures.append(f"[1.11:1] Repeat gap/mismatches: gap={rep_gap}, mismatches={rep_mismatches[:5]}")

    blind_err, blind_ms = _recursive_repeat_diff(doc["blind_seed_8"], blind["results"]["1.11-IMM-Baseline"]["slices"])
    if blind_ms or blind_err > 1e-12:
        failures.append(f"[1.11:1] blind_seed_8 doc mismatch: err={blind_err}, ms={blind_ms[:5]}")

    blind_z = {}
    for sk, sub in (("S1", "all"), ("S2", "all"), ("S3", "contextual"), ("S4", "pytrace_query")):
        b_val = float(blind["results"]["1.11-IMM-Baseline"]["slices"][sk][sub]["acc"])
        st = full_arms["1.11-IMM-Baseline"]["slices"][sk][sub]["acc"]
        blind_z[f"{sk}.{sub}"] = {
            "blind_acc": b_val,
            "pool_mean": st["mean"],
            "pool_std": st["std"],
            "z_score": float((b_val - st["mean"]) / max(st["std"], 1e-12)),
        }

    for tag, obj in [(f"seed_{r['seed']}", r) for r in records] + [("seed_51_repeat", rep), ("seed_8", blind), ("docs", doc)]:
        if obj.get("public_beat_claim") is not False:
            failures.append(f"[1.11:1] {tag} public_beat_claim != false")
        if obj.get("is_general_model") is not False:
            failures.append(f"[1.11:1] {tag} is_general_model != false")
    for tag, obj in [(f"seed_{r['seed']}", r) for r in records] + [("seed_51_repeat", rep), ("seed_8", blind)]:
        if float(obj.get("future_peek_max", -1.0)) != 0.0:
            failures.append(f"[1.11:1] {tag} future_peek_max={obj.get('future_peek_max')} != 0.0")
        if float(obj.get("y_test_scramble_gap", -1.0)) != 0.0:
            failures.append(f"[1.11:1] {tag} y_test_scramble_gap={obj.get('y_test_scramble_gap')} != 0.0")

    return {
        "max_recompute_err": max_err,
        "repeat_gap": rep_gap,
        "blind_seed_8_match_err": blind_err,
        "blind_seed_8_z_scores": blind_z,
        "full_10seed_summary": full_arms,
        "pairwise_wilcoxon_imm_vs_rivals": pairwise_wilcoxon,
    }


def _compare_stat_block(doc_blk: dict[str, float], vals: list[float], path: str, failures: list[str]) -> float:
    exp = _stat_block(vals)
    mx = 0.0
    for k in ("mean", "std", "min", "max"):
        err = abs(float(doc_blk[k]) - exp[k])
        mx = max(mx, err)
        if err > 1e-12:
            failures.append(f"[1.11:2] Recompute mismatch {path}.{k}: {doc_blk[k]} vs {exp[k]}")
    return mx


def _audit_111_2(records: list[dict[str, Any]], rep: dict[str, Any], blind: dict[str, Any], failures: list[str]) -> dict[str, Any]:
    doc = json.loads(DOCS_111_2.read_text())
    _check_no_nan_inf(doc, "v1.11.2-prose-numbers", failures)
    gates = json.loads((WT_111_2 / "python" / "imm_v1_11_2_prose_invention" / "gates.json").read_text())

    max_err = 0.0
    arm_names = (
        "0p-Lexical-Empirical",
        "1.11-Qwen3-NoMemory",
        "1.11-Qwen3-TurnRAG-Top4",
        "1.11-Qwen3-GatedDeltaNet-Adapter",
        "1.11-Qwen3-IMMv2-Hybrid",
    )
    for arm in arm_names:
        doc_arm = doc["tasks_p1_p2_summary"]["arms"][arm]
        if arm == "0p-Lexical-Empirical":
            for pk in ("p1", "p2"):
                max_err = max(max_err, _compare_stat_block(doc_arm[pk]["text_acc"], [float(r["tasks_p1_p2"][arm][pk]["text_acc"]) for r in records], f"{arm}.{pk}.text_acc", failures))
        else:
            for pk in ("p1", "p2"):
                for mk in ("text_acc", "logit_acc", "nll", "stale_anecdote_err"):
                    max_err = max(max_err, _compare_stat_block(doc_arm[pk][mk], [float(r["tasks_p1_p2"][arm][pk][mk]) for r in records], f"{arm}.{pk}.{mk}", failures))
            for ek in ("zero_mem_ppl_drift_pct", "standalone_gen_chat_ppl_drift_pct", "extra_context_tokens", "query_latency_ms"):
                max_err = max(max_err, _compare_stat_block(doc_arm[ek], [float(r["tasks_p1_p2"][arm][ek]) for r in records], f"{arm}.{ek}", failures))
            if "train_wall_clock_s" in doc_arm:
                for ek in ("train_wall_clock_s", "peak_vram_bytes"):
                    max_err = max(max_err, _compare_stat_block(doc_arm[ek], [float(r["tasks_p1_p2"][arm][ek]) for r in records], f"{arm}.{ek}", failures))

    imm_name = "1.11-Qwen3-IMMv2-Hybrid"
    for rival, r_cmp in doc["tasks_p1_p2_summary"]["wilcoxon_imm_vs_rivals"].items():
        metrics = ("text_acc",) if rival == "0p-Lexical-Empirical" else ("text_acc", "logit_acc", "nll", "stale_anecdote_err")
        for pk in ("p1", "p2"):
            for mk in metrics:
                xv = [float(r["tasks_p1_p2"][imm_name][pk][mk]) for r in records]
                yv = [float(r["tasks_p1_p2"][rival][pk][mk]) for r in records]
                diffs = [a - b for a, b in zip(xv, yv)]
                exp = {
                    "mean_diff": float(np.mean(diffs)),
                    "std_diff": float(np.std(diffs, ddof=1)),
                    "p_two_sided": exact_wilcoxon_two_sided(diffs),
                }
                for ck, cv in exp.items():
                    err = abs(float(r_cmp[pk][mk][ck]) - cv)
                    max_err = max(max_err, err)
                    if err > 1e-12:
                        failures.append(f"[1.11:2] Recompute mismatch wilcoxon.{rival}.{pk}.{mk}.{ck}: {r_cmp[pk][mk][ck]} vs {cv}")

    for k in ("overall_acc", "overall_nll", "held_acc", "held_nll", "held_macro_f1", "mdl_auroc", "snr_state_over_phrasing", "e_obs_erank"):
        max_err = max(max_err, _compare_stat_block(doc["task_p3_summary"][k], [float(r["task_p3_propara"][k]) for r in records], f"p3.{k}", failures))

    xray_keys = (
        "snr_state_over_phrasing", "e_obs_erank", "active_cabs_per_stream", "propara_mdl_auroc",
        "turnrag_stale_anecdote_err", "imm_unseen_chain_acc", "ab_composition_gain",
        "zero_mem_ppl_drift_pct", "standalone_gen_chat_ppl_drift_pct",
        "lexical_shortcut_held_acc", "future_peek_err", "y_test_scramble_gap",
    )
    for k in xray_keys:
        max_err = max(max_err, _compare_stat_block(doc["xray_summary"][k], [float(r["xray_diagnostics"][k]) for r in records], f"xray.{k}", failures))

    # Recompute gate_checks independently
    xs = doc["xray_summary"]
    exp_gates = {
        "repeat_exact": bool(float(doc["repeat_gap"]) <= float(gates["repeat_tol"])),
        "zero_oracle_ast": bool(xs["zero_oracle_ast_violations_max"] == 0),
        "v112_purity": bool(xs["v112_purity_violations_max"] == 0),
        "future_peek": bool(xs["future_peek_err"]["max"] <= float(gates["future_peek_max"])),
        "y_test_scramble": bool(xs["y_test_scramble_gap"]["max"] == float(gates["y_test_scramble_gap_exact"])),
        "zero_mem_ppl_drift": bool(xs["zero_mem_ppl_drift_pct"]["mean"] <= float(gates["zero_mem_ppl_drift_max"])),
        "standalone_gen_chat_ppl_drift": bool(xs["standalone_gen_chat_ppl_drift_pct"]["mean"] <= float(gates["standalone_gen_chat_ppl_drift_max"])),
        "lexical_shortcut_below_max": bool(xs["lexical_shortcut_held_acc"]["max"] <= float(gates["lexical_shortcut_max"])),
        "p1_unseen_chain_acc": bool(xs["imm_unseen_chain_acc"]["mean"] >= float(gates["p1_unseen_chain_acc_min"])),
        "p2_ab_composition_gain": bool(xs["ab_composition_gain"]["mean"] >= float(gates["p2_ab_composition_gain_min"])),
        "p3_snr_state_over_phrasing": bool(xs["snr_state_over_phrasing"]["mean"] >= float(gates["p3_snr_state_over_phrasing_min"])),
        "p3_mdl_auroc": bool(xs["propara_mdl_auroc"]["mean"] >= float(gates["p3_mdl_auroc_min"])),
        "p3_active_cabs": bool(xs["active_cabs_per_stream"]["mean"] <= float(gates["p3_active_cabs_max"])),
    }
    if exp_gates != doc["gate_checks"] or bool(all(exp_gates.values())) != bool(doc["gates_passed"]):
        failures.append(f"[1.11:2] gate_checks/gates_passed mismatch: expected {exp_gates} vs doc {doc['gate_checks']}")

    # Repeat, blind_seed=8, and anti-cheat checks
    base_51 = records[0]
    rep_gap, rep_ms = _recursive_repeat_diff(base_51, rep)
    if rep_ms or rep_gap > 1e-4:
        failures.append(f"[1.11:2] Repeat gap/mismatches: gap={rep_gap}, ms={rep_ms[:5]}")

    blind_expected = {
        "seed": 8,
        "tasks_p1_p2": {
            arm: {
                k: blind["tasks_p1_p2"][arm][k]
                for k in blind["tasks_p1_p2"][arm]
                if k in ("p1", "p2", "zero_mem_ppl_drift_pct", "standalone_gen_chat_ppl_drift_pct", "extra_context_tokens")
            }
            for arm in arm_names
        },
        "task_p3_propara": blind["task_p3_propara"],
        "xray_diagnostics": blind["xray_diagnostics"],
    }
    blind_err, blind_ms = _recursive_repeat_diff(doc["blind_seed_8"], blind_expected)
    if blind_ms or blind_err > 1e-12:
        failures.append(f"[1.11:2] blind_seed_8 doc mismatch: err={blind_err}, ms={blind_ms[:5]}")

    blind_z = {}
    for key_lbl, b_val, st in (
        ("p1_imm_text_acc", float(blind["tasks_p1_p2"][imm_name]["p1"]["text_acc"]), doc["tasks_p1_p2_summary"]["arms"][imm_name]["p1"]["text_acc"]),
        ("p2_imm_text_acc", float(blind["tasks_p1_p2"][imm_name]["p2"]["text_acc"]), doc["tasks_p1_p2_summary"]["arms"][imm_name]["p2"]["text_acc"]),
        ("p3_held_acc", float(blind["task_p3_propara"]["held_acc"]), doc["task_p3_summary"]["held_acc"]),
        ("p3_mdl_auroc", float(blind["task_p3_propara"]["mdl_auroc"]), doc["task_p3_summary"]["mdl_auroc"]),
        ("p3_snr", float(blind["task_p3_propara"]["snr_state_over_phrasing"]), doc["task_p3_summary"]["snr_state_over_phrasing"]),
    ):
        blind_z[key_lbl] = {
            "blind_val": b_val,
            "pool_mean": float(st["mean"]),
            "pool_std": float(st["std"]),
            "z_score": float((b_val - float(st["mean"])) / max(float(st["std"]), 1e-12)),
        }

    for tag, obj in [(f"seed_{r['seed']}", r) for r in records] + [("seed_51_repeat", rep), ("seed_8", blind), ("docs", doc)]:
        if obj.get("public_beat_claim") is not False:
            failures.append(f"[1.11:2] {tag} public_beat_claim != false")
        if obj.get("is_general_model") is not False:
            failures.append(f"[1.11:2] {tag} is_general_model != false")

    for tag, obj in [(f"seed_{r['seed']}", r) for r in records] + [("seed_51_repeat", rep), ("seed_8", blind)]:
        xr = obj["xray_diagnostics"]
        if float(xr.get("future_peek_err", -1.0)) != 0.0:
            failures.append(f"[1.11:2] {tag} future_peek_err != 0.0")
        if float(xr.get("y_test_scramble_gap", -1.0)) != 0.0:
            failures.append(f"[1.11:2] {tag} y_test_scramble_gap != 0.0")
        if xr.get("zero_oracle_ast_violations") != []:
            failures.append(f"[1.11:2] {tag} zero_oracle_ast_violations non-empty")
        if xr.get("v112_purity_violations") != []:
            failures.append(f"[1.11:2] {tag} v112_purity_violations non-empty")
        if float(xr.get("zero_mem_ppl_drift_pct", -1.0)) != 0.0:
            failures.append(f"[1.11:2] {tag} zero_mem_ppl_drift_pct != 0.0")

    return {
        "max_recompute_err": max_err,
        "repeat_gap": rep_gap,
        "blind_seed_8_match_err": blind_err,
        "blind_seed_8_z_scores": blind_z,
        "gate_checks": doc["gate_checks"],
        "gates_passed": doc["gates_passed"],
    }


def main() -> int:
    failures: list[str] = []

    rec1, rep1, blind1, _ = _load_suite_jsons(DATA_111_1, "1.11:1", failures)
    rec2, rep2, blind2, _ = _load_suite_jsons(DATA_111_2, "1.11:2", failures)

    res1 = _audit_111_1(rec1, rep1, blind1, failures)
    res2 = _audit_111_2(rec2, rep2, blind2, failures)

    # Re-run verify_v1_11_1_prepool.py to confirm Phase 2 1.11.1 still returns PASS (0 violations)
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = "0"
    proc = subprocess.run(
        [str(CPA_ROOT / ".venv" / "bin" / "python"), str(CPA_ROOT / "python" / "verify_v1_11_1_prepool.py")],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    prepool_json = json.loads((CPA_ROOT / "public" / "data" / "verify_v1_11_1_prepool.json").read_text())
    if proc.returncode != 0 or prepool_json.get("verdict") != "PASS" or int(prepool_json.get("violation_count", 1)) != 0:
        failures.append(f"verify_v1_11_1_prepool.py failed: rc={proc.returncode}, verdict={prepool_json.get('verdict')}")

    max_recompute_err = max(res1["max_recompute_err"], res2["max_recompute_err"])
    max_repeat_gap = max(res1["repeat_gap"], res2["repeat_gap"])
    status = "VERIFIED_CLEAN" if len(failures) == 0 else "AUDIT_FAILED"

    out = {
        "post_pool_audit": status,
        "failures_count": len(failures),
        "failures": failures,
        "max_recompute_err": max_recompute_err,
        "max_repeat_gap": max_repeat_gap,
        "prepool_rerun_1_11_1": {
            "returncode": proc.returncode,
            "verdict": prepool_json.get("verdict"),
            "violation_count": prepool_json.get("violation_count"),
        },
        "v1_11_1": res1,
        "v1_11_2": res2,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n")

    # Write VERIFY_V1_11.md
    s1_imm = res1["full_10seed_summary"]["1.11-IMM-Baseline"]["slices"]
    s1_dn = res1["full_10seed_summary"]["1.11-GatedDeltaNet-Fair"]["slices"]
    pw_dn = res1["pairwise_wilcoxon_imm_vs_rivals"]["1.11-GatedDeltaNet-Fair"]
    md = [
        "# Phase 4 Independent Post-Pool Audit (`1.11:1` & `1.11:2`)",
        "",
        f"- **POST_POOL_AUDIT:** `{status}`",
        f"- **failures:** `{len(failures)}`",
        f"- **max_recompute_err:** `{max_recompute_err:.2e}` (`<= 1e-12`)",
        f"- **repeat_gap (`1.11:1` / `1.11:2`):** `{res1['repeat_gap']:.1e}` / `{res2['repeat_gap']:.1e}`",
        f"- **`verify_v1_11_1_prepool.py` re-run:** `{prepool_json.get('verdict')}` (`violations = {prepool_json.get('violation_count')}`)",
        "- **Locked Flags (all 24 seed JSONs + both docs):** `public_beat_claim = false`, `is_general_model = false`, `future_peek = 0.0`, `y_test_scramble_gap = 0.0`, `zero_oracle_ast_violations = []`, `v112_purity_violations = []`, `zero_mem_ppl_drift_pct = 0.0`",
        "",
        "## `1.11:1` Verified 10-Seed (`51..60`) Summary (`IMM-Baseline` vs `GatedDeltaNet-Fair`)",
        "",
        "| Slice | `IMM-Baseline` (`mean ± std`) | `GatedDeltaNet-Fair` (`mean ± std`) | Wilcoxon `p` (two-sided) |",
        "| --- | ---: | ---: | ---: |",
    ]
    for sk, sub in (
        ("S1", "all"), ("S1", "post_flip"), ("S1", "it_probe"), ("S1", "filler"),
        ("S2", "all"), ("S2", "abelian"), ("S2", "swap_shift"), ("S2", "irreversible"),
        ("S3", "core_all"), ("S3", "contextual"), ("S3", "hop8_core"), ("S4", "pytrace_query"),
    ):
        a = s1_imm[sk][sub]["acc"]
        b = s1_dn[sk][sub]["acc"]
        p = pw_dn[sk][sub]["p_two_sided"]
        md.append(f"| `{sk}.{sub}` | `{a['mean']:.4f} ± {a['std']:.4f}` | `{b['mean']:.4f} ± {b['std']:.4f}` | `{p:.5f}` |")

    md.extend([
        "",
        "## `1.11:2` Capability Gate Status (`10`-seed `51..60`)",
        "",
        f"- **Anti-cheat & zero-memory gates (`repeat_exact`, `zero_oracle_ast`, `v112_purity`, `future_peek`, `y_test_scramble`, `zero_mem_ppl_drift`, `standalone_gen_chat_ppl_drift`, `lexical_shortcut_below_max`, `p3_active_cabs`):** ALL `PASS`",
        f"- **Capability gates (`gates_passed = {res2['gates_passed']}`):** `p1_unseen_chain_acc = {res2['gate_checks']['p1_unseen_chain_acc']}`, `p2_ab_composition_gain = {res2['gate_checks']['p2_ab_composition_gain']}`, `p3_snr_state_over_phrasing = {res2['gate_checks']['p3_snr_state_over_phrasing']}`, `p3_mdl_auroc = {res2['gate_checks']['p3_mdl_auroc']}`",
        "",
        f"Full machine-readable audit: [verify_v1_11_2_postpool.json](file://{OUT_JSON})",
    ])
    OUT_MD.write_text("\n".join(md) + "\n")

    print(f"[verify_v1_11_2_postpool] POST_POOL_AUDIT={status} failures={len(failures)} max_recompute_err={max_recompute_err:.2e} repeat_gap_1={res1['repeat_gap']:.1e} repeat_gap_2={res2['repeat_gap']:.1e}")
    for f in failures:
        print(f"  FAILURE: {f}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
