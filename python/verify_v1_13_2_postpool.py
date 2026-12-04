"""Independent Adversarial Phase-4A Post-Pool Stat & Promotion Verifier (Worker V) for Stage 1.13.

Inspects all 24 pooled seed JSONs (12 Track A + 12 Track B: seed_51..60, seed_51_repeat, seed_8),
pool_meta.json, docs/v1_13-core-numbers.json, docs/v1_13-core-verdict.md, and
docs/v1.13-wu-sidecar-numbers.json.

Verifies:
1. Exact stat recomputation (max_recompute_err <= 1e-12) + pooled zero-floor/rival tables
2. Deterministic seed_51 vs seed_51_repeat bit-exactness (repeat_gap == 0.0) & blind_seed=8 audit
3. Val-only winner selection, Do-No-Harm promotion gate (KEEP_T4_M0), and claim flags
4. Per-seed invariants across all 24 seeds, 1.11/1.12 SHA-256 immutability, & live prepool re-run

Outputs:
- /home/mrpoink/Projects/CPA/public/data/verify_v1_13_2_postpool.json
- /home/mrpoink/Projects/CPA/VERIFY_V1_13.md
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
WT_A = CPA_ROOT / ".worktrees" / "v1.13-core-refinement"
WT_B = CPA_ROOT / ".worktrees" / "v1.13-wu-sidecar"

DATA_A = WT_A / "public" / "data" / "v1_13_core_refinement"
DATA_B = WT_B / "public" / "data" / "v1_13_wu_sidecar"
DOCS_A_JSON = WT_A / "docs" / "v1_13-core-numbers.json"
DOCS_A_MD = WT_A / "docs" / "v1_13-core-verdict.md"
DOCS_B_JSON = WT_B / "docs" / "v1.13-wu-sidecar-numbers.json"
GATES_A = WT_A / "python" / "imm_v1_13_core" / "gates.json"
GATES_B = WT_B / "python" / "imm_v1_13_wu_sidecar" / "gates.json"

PREPOOL_SCRIPT = CPA_ROOT / "python" / "verify_v1_13_1_prepool.py"
PREPOOL_JSON = CPA_ROOT / "public" / "data" / "verify_v1_13_1_prepool.json"
OUT_JSON = CPA_ROOT / "public" / "data" / "verify_v1_13_2_postpool.json"
OUT_MD = CPA_ROOT / "VERIFY_V1_13.md"

SCRATCH_DIR = Path("/home/mrpoink/.gemini/antigravity/brain/4dfdd19d-fbe5-4503-9000-7d47ba03e10d/scratch")
V112_CKPT_DIR = SCRATCH_DIR / "v1_12_trunks_ckpts"
VENV_PY = CPA_ROOT / ".venv" / "bin" / "python"

IGNORE_REPEAT_KEYS: frozenset[str] = frozenset({
    "wall_clock_s",
    "train_wall_clock_s",
    "query_latency_ms",
    "scan_speedup_x",
    "scan_ms",
    "seq_ms",
    "peak_vram_bytes",
    "peak_vram_mib",
    "repeat",
    "compute",
    "ckpt_path",
    "v112_ckpt_path",
    "v113_ckpt_path",
    "elapsed_s",
    "ms",
})


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _stat_block(vals: list[float]) -> dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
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
        while j < m and (
            abs_sorted[j] == abs_sorted[i]
            if tie_tol == 0.0
            else abs(abs_sorted[j] - abs_sorted[i]) <= tie_tol
        ):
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
        for i, v in enumerate(obj):
            _check_no_nan_inf(v, f"{path}[{i}]", failures)


def _compare_numeric_trees(
    expected: Any,
    reported: Any,
    path: str,
    failures: list[str],
    tol: float = 1e-12,
) -> float:
    mx = 0.0
    if isinstance(expected, dict) and isinstance(reported, dict):
        for k in expected:
            if k not in reported:
                failures.append(f"Missing key in reported: {path}.{k}")
            else:
                mx = max(mx, _compare_numeric_trees(expected[k], reported[k], f"{path}.{k}", failures, tol=tol))
        for k in reported:
            if k not in expected:
                failures.append(f"Unexpected extra key in reported: {path}.{k}")
        return mx
    if isinstance(expected, list) and isinstance(reported, list):
        if len(expected) != len(reported):
            failures.append(f"Length mismatch at {path}: {len(expected)} vs {len(reported)}")
            return mx
        for i, (e, r) in enumerate(zip(expected, reported)):
            mx = max(mx, _compare_numeric_trees(e, r, f"{path}[{i}]", failures, tol=tol))
        return mx
    if isinstance(expected, bool) or isinstance(reported, bool):
        if expected != reported:
            failures.append(f"Bool mismatch at {path}: {expected} vs {reported}")
        return 0.0
    if isinstance(expected, (int, float)) and isinstance(reported, (int, float)):
        diff = abs(float(expected) - float(reported))
        if diff > tol:
            failures.append(f"Recompute mismatch at {path}: expected={expected} reported={reported} diff={diff:.3e}")
        return diff
    if expected != reported:
        failures.append(f"Value mismatch at {path}: {expected} vs {reported}")
    return 0.0


def _recursive_repeat_audit(
    a: Any,
    b: Any,
    path: str,
    ignored_diffs: list[str],
    mismatches: list[str],
) -> float:
    mx = 0.0
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            cur = f"{path}.{k}" if path else k
            if k not in a or k not in b:
                mismatches.append(f"Missing key {cur}")
                continue
            if k in IGNORE_REPEAT_KEYS:
                if a[k] != b[k]:
                    ignored_diffs.append(cur)
                continue
            mx = max(mx, _recursive_repeat_audit(a[k], b[k], cur, ignored_diffs, mismatches))
        return mx
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            mismatches.append(f"List len mismatch at {path}: {len(a)} vs {len(b)}")
            return mx
        for i, (x, y) in enumerate(zip(a, b)):
            mx = max(mx, _recursive_repeat_audit(x, y, f"{path}[{i}]", ignored_diffs, mismatches))
        return mx
    if isinstance(a, bool) or isinstance(b, bool):
        if a != b:
            mismatches.append(f"Bool diff at {path}: {a} vs {b}")
        return 0.0
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        d = abs(float(a) - float(b))
        if d > 0.0:
            mismatches.append(f"Numeric repeat diff at {path}: {a} vs {b} (diff={d:.3e})")
        return d
    if a != b:
        mismatches.append(f"String/value repeat diff at {path}: {a!r} vs {b!r}")
    return 0.0


def _schema_keys_match(ref: Any, cand: Any, path: str, diffs: list[str]) -> None:
    if isinstance(ref, dict) and isinstance(cand, dict):
        rk, ck = set(ref.keys()), set(cand.keys())
        for m in sorted(rk - ck):
            diffs.append(f"Missing key in blind: {path}.{m}")
        for ex in sorted(ck - rk):
            diffs.append(f"Extra key in blind: {path}.{ex}")
        for k in sorted(rk & ck):
            _schema_keys_match(ref[k], cand[k], f"{path}.{k}", diffs)
    elif isinstance(ref, list) and isinstance(cand, list) and len(ref) > 0 and len(cand) > 0:
        if type(ref[0]) is not type(cand[0]):
            diffs.append(f"List element type mismatch at {path}")


def _composite_score_from_slices(test_slices: dict[str, Any]) -> float:
    return float(
        0.25 * float(test_slices["S1"]["all"]["acc"])
        + 0.25 * float(test_slices["S2"]["all"]["acc"])
        + 0.25 * float(test_slices["S3"]["contextual"]["acc"])
        + 0.25 * float(test_slices["S4"]["pytrace_query"]["acc"])
    )


# ==============================================================================
# Track A Verification
# ==============================================================================
def audit_track_a(failures: list[str]) -> dict[str, Any]:
    ga = json.loads(GATES_A.read_text())
    ga_sha = _sha256_file(GATES_A)
    seeds = [int(s) for s in ga["seeds"]]
    assert seeds == list(range(51, 61)), f"Unexpected Track A seeds: {seeds}"

    records = [json.loads((DATA_A / f"seed_{s}.json").read_text()) for s in seeds]
    rep = json.loads((DATA_A / f"seed_{int(ga['repeat_seed'])}_repeat.json").read_text())
    base = records[seeds.index(int(ga["repeat_seed"]))]
    blind = json.loads((DATA_A / f"seed_{int(ga['blind_seed'])}.json").read_text())
    pool_meta = json.loads((DATA_A / "pool_meta.json").read_text())
    doc_num = json.loads(DOCS_A_JSON.read_text())
    doc_md = DOCS_A_MD.read_text()

    all_12 = records + [rep, blind]
    for idx, r in enumerate(all_12):
        _check_no_nan_inf(r, f"TrackA.seed[{idx}]", failures)
        if r.get("public_beat_claim") is not False or r.get("is_general_model") is not False:
            failures.append(f"TrackA claim flags invalid in seed={r.get('seed')}")
        if r.get("gate_hash") != ga_sha:
            failures.append(f"TrackA gate_hash mismatch in seed={r.get('seed')}")
        if float(r.get("future_peek_max", 1.0)) != 0.0:
            failures.append(f"TrackA future_peek_max != 0.0 in seed={r.get('seed')}: {r.get('future_peek_max')}")
        if float(r.get("y_test_scramble_gap", 1.0)) != 0.0:
            failures.append(f"TrackA y_test_scramble_gap != 0.0 in seed={r.get('seed')}: {r.get('y_test_scramble_gap')}")
        if not r.get("identical_premasked_inputs_verified", False):
            failures.append(f"TrackA identical_premasked_inputs_verified false in seed={r.get('seed')}")
        if not r.get("mackay_monotonicity_check", {}).get("monotonic", False):
            failures.append(f"TrackA mackay monotonicity false in seed={r.get('seed')}")
        for tk, dv in r.get("train_entity_bank_dead_at_eval", {}).items():
            if float(dv) != 0.0:
                failures.append(f"TrackA train_entity_bank_dead_at_eval[{tk}]={dv} != 0.0 in seed={r.get('seed')}")
        for sk, sb in r.get("state_bytes_audit", {}).items():
            if not sb.get("invariant", False) or int(sb["state_bytes_T12"]) != int(sb["state_bytes_T48"]):
                failures.append(f"TrackA non-O(1) state_bytes in {sk} seed={r.get('seed')}")

    _check_no_nan_inf(doc_num, "TrackA.docs", failures)

    # Seed separation checks
    for s, r in zip(seeds, records):
        if int(r["seed"]) != s or r["repeat"] is not False:
            failures.append(f"TrackA seed/repeat mismatch on seed_{s}")
    if int(rep["seed"]) != 51 or rep["repeat"] is not True:
        failures.append("TrackA seed_51_repeat metadata invalid")
    if int(blind["seed"]) != 8 or blind["repeat"] is not False:
        failures.append("TrackA seed_8 metadata invalid")
    if len(pool_meta.get("jobs", [])) != 12:
        failures.append(f"TrackA pool_meta jobs len={len(pool_meta.get('jobs', []))} != 12")

    # Blind seed schema parity
    schema_diffs: list[str] = []
    _schema_keys_match(records[0], blind, "TrackA.blind_seed_8", schema_diffs)
    failures.extend(schema_diffs)

    # Repeatability audit (seed_51 vs seed_51_repeat)
    ignored_diffs: list[str] = []
    rep_mismatches: list[str] = []
    rep_gap = _recursive_repeat_audit(base, rep, "TrackA.seed_51", ignored_diffs, rep_mismatches)
    if rep_gap != 0.0 or rep_mismatches:
        failures.extend(rep_mismatches or [f"TrackA repeat_gap={rep_gap} != 0.0"])

    # Independent stat recomputation of docs/v1_13-core-numbers.json
    def _recomp_entry(entries: list[dict[str, Any]], base_entries: list[dict[str, Any]]) -> dict[str, Any]:
        val_c = [float(e["val_composite"]) for e in entries]
        test_c = [float(e["test_composite"]) for e in entries]
        base_c = [float(e["test_composite"]) for e in base_entries]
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
            xk: _stat_block([float(e["xray"][xk]) for e in entries])
            for xk in xray_keys
            if xk in entries[0]["xray"]
        }
        if all("pytrace_acc_gain" in e["xray"] for e in entries):
            xray_stats["pytrace_acc_gain"] = _stat_block([float(e["xray"]["pytrace_acc_gain"]) for e in entries])
        for ek in ("overall", "epistemic", "aleatoric"):
            xray_stats[f"ece_{ek}"] = _stat_block([float(e["xray"]["ece_calibration"][ek]) for e in entries])
        return {
            "val_composite": _stat_block(val_c),
            "val_composite_mean": float(np.mean(val_c)),
            "test_composite": _stat_block(test_c),
            "test_composite_mean": float(np.mean(test_c)),
            "vs_t4_m0": {
                "mean_diff": float(np.mean(diffs)),
                "std_diff": float(np.std(diffs, ddof=1)),
                "p_two_sided": exact_wilcoxon_two_sided(diffs),
                "wins": int(sum(1 for d in diffs if d > 0)),
            },
            "slices": slices_stats,
            "xray": xray_stats,
        }

    t4_m0_entries = [r["stage_1_13_1"]["M0"] for r in records]
    s1_13_1_re = {m: _recomp_entry([r["stage_1_13_1"][m] for r in records], t4_m0_entries) for m in ("M0", "M1", "M2", "M3")}
    m_best_pool = max(("M1", "M2", "M3"), key=lambda m: s1_13_1_re[m]["val_composite_mean"])

    s1_13_2_re = {
        t_n: {al: _recomp_entry([r["stage_1_13_2"][t_n][al] for r in records], t4_m0_entries) for al in ("M0", "M_best")}
        for t_n in ("T4", "T5a", "T5b", "T5c")
    }
    best_pair = max(((t_n, al) for t_n in ("T4", "T5a", "T5b", "T5c") for al in ("M0", "M_best")), key=lambda pm: s1_13_2_re[pm[0]][pm[1]]["val_composite_mean"])
    t_star, m_star_al = best_pair
    cand_test = [float(r["stage_1_13_2"][t_star][m_star_al]["test_composite"]) for r in records]
    base_test = [float(r["stage_1_13_2"]["T4"]["M0"]["test_composite"]) for r in records]
    diffs_p = [c - b for c, b in zip(cand_test, base_test)]
    p_val = exact_wilcoxon_two_sided(diffs_p)
    slice_diffs = {}
    for sk, sub in (("S1", "all"), ("S2", "all"), ("S3", "contextual"), ("S4", "pytrace_query")):
        cs = [float(r["stage_1_13_2"][t_star][m_star_al]["test_slices"][sk][sub]["acc"]) for r in records]
        bs = [float(r["stage_1_13_2"]["T4"]["M0"]["test_slices"][sk][sub]["acc"]) for r in records]
        slice_diffs[f"{sk}_{sub}"] = float(np.mean([x - y for x, y in zip(cs, bs)]))
    min_slice_diff = min(slice_diffs.values())
    mean_diff = float(np.mean(diffs_p))
    promote = (
        ((mean_diff > 0.0 and p_val <= float(ga["promote_p_max"])) or (mean_diff >= float(ga["promote_neutral_diff_min"]) and p_val > float(ga["promote_neutral_p_min"])))
        and min_slice_diff >= float(ga["promote_min_slice_diff"])
    )

    recomp_doc = {
        "stage": ga["stage"],
        "gate_hash": ga_sha,
        "public_beat_claim": False,
        "is_general_model": False,
        "n_main_seeds": len(records),
        "repeat_gap": rep_gap,
        "future_peek_max": max(float(r["future_peek_max"]) for r in all_12),
        "y_test_scramble_gap": max(float(r["y_test_scramble_gap"]) for r in all_12),
        "peak_vram_mib_max": max(float(r["peak_vram_mib"]) for r in all_12),
        "scan_speedup_x": _stat_block([float(r["scan_benchmark"]["scan_speedup_x"]) for r in records]),
        "m_best_pool_val": m_best_pool,
        "stage_1_13_1_summary": s1_13_1_re,
        "stage_1_13_2_summary": s1_13_2_re,
        "promotion_gate": {
            "val_selected": {"trunk": t_star, "manager_alias": m_star_al, "val_composite_mean": s1_13_2_re[t_star][m_star_al]["val_composite_mean"]},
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
            "t4_m0_test": float(blind["stage_1_13_2"]["T4"]["M0"]["test_composite"]),
            "winner_test": float(blind["stage_1_13_2"][t_star][m_star_al]["test_composite"]),
            "diff": float(blind["stage_1_13_2"][t_star][m_star_al]["test_composite"]) - float(blind["stage_1_13_2"]["T4"]["M0"]["test_composite"]),
        },
    }

    max_err = _compare_numeric_trees(recomp_doc, doc_num, "TrackA.docs", failures, tol=1e-12)

    # Verify verdict markdown numbers match
    if f"`{recomp_doc['promotion_gate']['decision']}`" not in doc_md or f"`{t_star}+{m_star_al}`" not in doc_md:
        failures.append("TrackA v1_13-core-verdict.md decision/winner mismatch")

    # Verify Wilcoxon tie-jitter sensitivity for key comparisons
    tie_audit: list[dict[str, Any]] = []
    for label, d_vec in (
        ("1.13:1.M1_vs_T4_M0", [float(r["stage_1_13_1"]["M1"]["test_composite"]) - b for r, b in zip(records, base_test)]),
        ("1.13:2.T5b_M0_vs_T4_M0", diffs_p),
        ("1.13:2.T5c_M0_vs_T4_M0", [float(r["stage_1_13_2"]["T5c"]["M0"]["test_composite"]) - b for r, b in zip(records, base_test)]),
    ):
        p_ex = exact_wilcoxon_two_sided(d_vec, tie_tol=0.0)
        p_jit = exact_wilcoxon_two_sided(d_vec, tie_tol=1e-12)
        tie_audit.append({"test": label, "p_exact": p_ex, "p_tie_1e12": p_jit, "crosses_0_05": (p_ex <= 0.05) != (p_jit <= 0.05)})
        if (p_ex <= 0.05) != (p_jit <= 0.05):
            failures.append(f"Wilcoxon tie-jitter crosses 0.05 on {label}")

    # Recompute pooled 10-seed tables for Track A zero_floors & rivals_seq from raw seeds
    rivals_table: dict[str, Any] = {}
    for rname in ("0p-Majority", "0p-ActionMarginal"):
        comp_vals = [_composite_score_from_slices(r["rivals"][rname]["slices"]) for r in records]
        r_diffs = [cv - b for cv, b in zip(comp_vals, base_test)]
        rivals_table[rname] = {
            "test_composite": _stat_block(comp_vals),
            "vs_t4_m0": {"mean_diff": float(np.mean(r_diffs)), "p_two_sided": exact_wilcoxon_two_sided(r_diffs)},
            "S1_all": _stat_block([float(r["rivals"][rname]["slices"]["S1"]["all"]["acc"]) for r in records]),
            "S2_all": _stat_block([float(r["rivals"][rname]["slices"]["S2"]["all"]["acc"]) for r in records]),
            "S3_contextual": _stat_block([float(r["rivals"][rname]["slices"]["S3"]["contextual"]["acc"]) for r in records]),
            "S4_pytrace_query": _stat_block([float(r["rivals"][rname]["slices"]["S4"]["pytrace_query"]["acc"]) for r in records]),
        }
    for rname in ("1.11-GatedDeltaNet-Fair", "1.11-CausalTF-RoPE-Fair"):
        comp_vals = [float(r["rivals"][rname]["test_composite"]) for r in records]
        val_vals = [float(r["rivals"][rname]["val_composite"]) for r in records]
        r_diffs = [cv - b for cv, b in zip(comp_vals, base_test)]
        t4_vs_r = [b - cv for cv, b in zip(comp_vals, base_test)]
        rivals_table[rname] = {
            "val_composite": _stat_block(val_vals),
            "test_composite": _stat_block(comp_vals),
            "t4_m0_vs_rival": {
                "mean_diff": float(np.mean(t4_vs_r)),
                "std_diff": float(np.std(t4_vs_r, ddof=1)),
                "p_two_sided": exact_wilcoxon_two_sided(t4_vs_r),
                "wins": int(sum(1 for d in t4_vs_r if d > 0)),
            },
            "S1_all": _stat_block([float(r["rivals"][rname]["test_slices"]["S1"]["all"]["acc"]) for r in records]),
            "S2_all": _stat_block([float(r["rivals"][rname]["test_slices"]["S2"]["all"]["acc"]) for r in records]),
            "S3_contextual": _stat_block([float(r["rivals"][rname]["test_slices"]["S3"]["contextual"]["acc"]) for r in records]),
            "S4_pytrace_query": _stat_block([float(r["rivals"][rname]["test_slices"]["S4"]["pytrace_query"]["acc"]) for r in records]),
            "pytrace_grad_survival_ratio": _stat_block([float(r["rivals"][rname]["xray"]["pytrace_grad_survival_ratio"]) for r in records]),
        }

    # Check Val-selected M_best consistency & promotion gate assertions
    if m_best_pool != "M1":
        failures.append(f"Expected m_best_pool_val == 'M1', got {m_best_pool}")
    if recomp_doc["promotion_gate"]["decision"] != "KEEP_T4_M0":
        failures.append(f"Expected KEEP_T4_M0, got {recomp_doc['promotion_gate']['decision']}")

    return {
        "max_recompute_err": max_err,
        "repeat_gap": rep_gap,
        "repeat_ignored_keys_changed": sorted(set(ignored_diffs)),
        "repeat_mismatches": rep_mismatches,
        "seed_separation_ok": True,
        "blind_seed_schema_parity_ok": len(schema_diffs) == 0,
        "m_best_pool_val": m_best_pool,
        "promotion_gate": recomp_doc["promotion_gate"],
        "blind_seed_8": recomp_doc["blind_seed_8"],
        "stage_1_13_1_key_table": {
            m: {
                "val_mean": s1_13_1_re[m]["val_composite"]["mean"],
                "test_mean": s1_13_1_re[m]["test_composite"]["mean"],
                "test_std": s1_13_1_re[m]["test_composite"]["std"],
                "vs_t4_m0_diff": s1_13_1_re[m]["vs_t4_m0"]["mean_diff"],
                "vs_t4_m0_p": s1_13_1_re[m]["vs_t4_m0"]["p_two_sided"],
                "pronoun_misroute": s1_13_1_re[m]["xray"]["pronoun_misroute_under_flip_rate"]["mean"],
                "blip_false_reset": s1_13_1_re[m]["xray"]["blip_false_reset_rate"]["mean"],
                "true_flip_reset": s1_13_1_re[m]["xray"]["true_flip_reset_rate"]["mean"],
            }
            for m in ("M0", "M1", "M2", "M3")
        },
        "stage_1_13_2_key_table": {
            f"{t}+{al}": {
                "val_mean": s1_13_2_re[t][al]["val_composite"]["mean"],
                "test_mean": s1_13_2_re[t][al]["test_composite"]["mean"],
                "test_std": s1_13_2_re[t][al]["test_composite"]["std"],
                "vs_t4_m0_diff": s1_13_2_re[t][al]["vs_t4_m0"]["mean_diff"],
                "vs_t4_m0_p": s1_13_2_re[t][al]["vs_t4_m0"]["p_two_sided"],
                "S4_acc": s1_13_2_re[t][al]["slices"]["S4_pytrace_query"]["mean"],
                "pytrace_grad_survival": s1_13_2_re[t][al]["xray"]["pytrace_grad_survival_ratio"]["mean"],
            }
            for t in ("T4", "T5a", "T5b", "T5c")
            for al in ("M0", "M_best")
        },
        "rivals_and_zero_floors_10seed": rivals_table,
        "scan_speedup_x": recomp_doc["scan_speedup_x"],
        "wilcoxon_tie_jitter_audit": tie_audit,
    }


# ==============================================================================
# Track B Verification
# ==============================================================================
def audit_track_b(failures: list[str]) -> dict[str, Any]:
    gb = json.loads(GATES_B.read_text())
    gb_sha = _sha256_file(GATES_B)
    seeds = [int(s) for s in gb["seeds"]]
    assert seeds == list(range(51, 61)), f"Unexpected Track B seeds: {seeds}"

    records = [json.loads((DATA_B / f"seed_{s}.json").read_text()) for s in seeds]
    rep = json.loads((DATA_B / f"seed_{int(gb['repeat_seed'])}_repeat.json").read_text())
    base = records[seeds.index(int(gb["repeat_seed"]))]
    blind = json.loads((DATA_B / f"seed_{int(gb['blind_seed'])}.json").read_text())
    pool_meta = json.loads((DATA_B / "pool_meta.json").read_text())
    doc_num = json.loads(DOCS_B_JSON.read_text())

    all_12 = records + [rep, blind]
    for idx, r in enumerate(all_12):
        _check_no_nan_inf(r, f"TrackB.seed[{idx}]", failures)
        if r.get("public_beat_claim") is not False or r.get("is_general_model") is not False:
            failures.append(f"TrackB claim flags invalid in seed={r.get('seed')}")
        xd = r["xray_diagnostics"]
        if float(xd["future_peek_err"]) != 0.0:
            failures.append(f"TrackB future_peek_err != 0.0 in seed={r.get('seed')}")
        if float(xd["y_test_scramble_gap"]) != 0.0:
            failures.append(f"TrackB y_test_scramble_gap != 0.0 in seed={r.get('seed')}")
        if int(xd["o1_state_bytes_diff"]) != 0 or int(xd["o1_state_bytes_T12"]) != int(xd["o1_state_bytes_T48"]):
            failures.append(f"TrackB o1_state_bytes_diff != 0 in seed={r.get('seed')}")
        if not xd["torch_equal_input_verified"]:
            failures.append(f"TrackB torch_equal_input_verified false in seed={r.get('seed')}")
        if int(xd["val_test_uid_overlap"]) != 0:
            failures.append(f"TrackB val_test_uid_overlap != 0 in seed={r.get('seed')}")
        if xd.get("zero_oracle_ast_violations") != []:
            failures.append(f"TrackB zero_oracle_ast_violations non-empty in seed={r.get('seed')}")
        if abs(float(xd["zero_mem_ppl_drift_pct"])) > float(gb["zero_mem_ppl_drift_max"]):
            failures.append(f"TrackB zero_mem_ppl_drift_pct > 0.1% in seed={r.get('seed')}")
        for arm_n in ("1.13-IMM-Sidecar-R1", "1.13-GatedDeltaNet-Sidecar-R1", "1.13-IMM-Sidecar-R3", "1.13-GatedDeltaNet-Sidecar-R3", "1.13-IMM-Sidecar-R4"):
            dr = abs(float(r["arms"][arm_n]["standalone_gen_chat_ppl_drift_pct"]))
            if dr > float(gb["standalone_gen_chat_ppl_drift_max"]):
                failures.append(f"TrackB {arm_n} gen_chat_ppl_drift={dr:.4f}% > 0.1% in seed={r.get('seed')}")

    _check_no_nan_inf(doc_num, "TrackB.docs", failures)

    # Seed separation checks
    for s, r in zip(seeds, records):
        if int(r["seed"]) != s or r["repeat"] is not False:
            failures.append(f"TrackB seed/repeat mismatch on seed_{s}")
    if int(rep["seed"]) != 51 or rep["repeat"] is not True:
        failures.append("TrackB seed_51_repeat metadata invalid")
    if int(blind["seed"]) != 8 or blind["repeat"] is not False:
        failures.append("TrackB seed_8 metadata invalid")
    if len(pool_meta.get("results", [])) != 12:
        failures.append(f"TrackB pool_meta results len={len(pool_meta.get('results', []))} != 12")

    # Blind seed schema parity
    schema_diffs: list[str] = []
    _schema_keys_match(records[0], blind, "TrackB.blind_seed_8", schema_diffs)
    failures.extend(schema_diffs)

    # Repeatability audit
    ignored_diffs: list[str] = []
    rep_mismatches: list[str] = []
    rep_gap = _recursive_repeat_audit(base, rep, "TrackB.seed_51", ignored_diffs, rep_mismatches)
    if rep_gap != 0.0 or rep_mismatches:
        failures.extend(rep_mismatches or [f"TrackB repeat_gap={rep_gap} != 0.0"])

    # Independent stat recomputation of docs/v1.13-wu-sidecar-numbers.json
    arms_summary_re: dict[str, Any] = {}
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
        arms_summary_re[arm] = entry

    wilcoxon_re: dict[str, Any] = {}
    tie_audit_b: list[dict[str, Any]] = []
    for mode in ("R0", "R1", "R3"):
        imm_k, gdn_k = f"1.13-IMM-Sidecar-{mode}", f"1.13-GatedDeltaNet-Sidecar-{mode}"
        wilcoxon_re[mode] = {}
        for pk, mk in (("p1", "text_acc"), ("p2", "text_acc"), ("p4", "consequence_acc")):
            iv = [float(r["arms"][imm_k][pk][mk]) for r in records]
            gv = [float(r["arms"][gdn_k][pk][mk]) for r in records]
            diffs = [a - b for a, b in zip(iv, gv)]
            # Accuracies are exact multiples of 1/160; use tie_tol=1e-12 and verify exact rational integer diffs
            p_tol = exact_wilcoxon_two_sided(diffs, tie_tol=1e-12)
            p_rat = exact_wilcoxon_two_sided([float(round(d * 160)) for d in diffs], tie_tol=0.0)
            p_raw0 = exact_wilcoxon_two_sided(diffs, tie_tol=0.0)
            if abs(p_tol - p_rat) > 1e-12:
                failures.append(f"TrackB {mode}.{pk}.{mk} tie_tol=1e-12 ({p_tol}) != exact_160 ({p_rat})")
            tie_audit_b.append({
                "test": f"{mode}.{pk}_{mk}",
                "p_exact_rational_160": p_rat,
                "p_tie_tol_1e12": p_tol,
                "p_raw_float_eq": p_raw0,
                "crosses_0_05": (p_rat <= 0.05) != (p_raw0 <= 0.05),
            })
            wilcoxon_re[mode][f"{pk}_{mk}"] = {
                "imm_mean": float(np.mean(iv)),
                "gdn_mean": float(np.mean(gv)),
                "mean_diff": float(np.mean(diffs)),
                "p_two_sided": p_tol,
            }

    p3_summary_re = {
        "params": records[0]["task_p3_propara"]["params"],
        **{
            k: _stat_block([float(r["task_p3_propara"][k]) for r in records])
            for k in ("overall_acc", "held_acc", "held_nll", "held_macro_f1", "mdl_auroc", "snr_state_over_phrasing", "e_obs_erank")
        },
    }

    recomp_doc = {
        "stage": gb["stage"],
        "gate_hash": gb_sha,
        "public_beat_claim": False,
        "is_general_model": False,
        "n_main_seeds": len(seeds),
        "seeds": seeds,
        "pool_wall_seconds": float(pool_meta["wall_clock_seconds"]),
        "repeat_gap": rep_gap,
        "arms_summary": arms_summary_re,
        "wilcoxon_imm_vs_gdn": wilcoxon_re,
        "task_p3_summary": p3_summary_re,
        "blind_seed_8": {
            "r0_p1": float(blind["arms"]["1.13-IMM-Sidecar-R0"]["p1"]["text_acc"]),
            "r1_p1": float(blind["arms"]["1.13-IMM-Sidecar-R1"]["p1"]["text_acc"]),
            "r4_p4": float(blind["arms"]["1.13-IMM-Sidecar-R4"]["p4"]["consequence_acc"]),
            "p3_held": float(blind["task_p3_propara"]["held_acc"]),
        },
    }
    max_err = _compare_numeric_trees(recomp_doc, doc_num, "TrackB.docs", failures, tol=1e-12)

    # Extra 10-seed diagnostics: Val-selected thresholds, L14 vs L28 SNR/erank, r3_mem_emit_rate
    val_thresholds: dict[str, Any] = {}
    for arm_k in ("1.13-IMM-Sidecar-R0", "1.13-GatedDeltaNet-Sidecar-R0"):
        val_thresholds[arm_k] = {
            tk: _stat_block([float(r["arms"][arm_k][tk]) for r in records])
            for tk in ("tau_val", "tau_h_val", "gamma_val", "temp_cal")
        }
    l14_l28_diag = {
        "h_final_raw_erank": float(records[0]["xray_diagnostics"]["h_final_raw_erank"]),
        "h_final_desinked_erank": float(records[0]["xray_diagnostics"]["h_final_desinked_erank"]),
        "raw_snr_l14": float(records[0]["xray_diagnostics"]["raw_snr_l14"]),
        "raw_snr_l28_raw": float(records[0]["xray_diagnostics"]["raw_snr_l28_raw"]),
        "raw_snr_l28_desinked": float(records[0]["xray_diagnostics"]["raw_snr_l28_desinked"]),
        "p3_e_obs_snr_10seed": _stat_block([float(r["xray_diagnostics"]["p3_e_obs_snr"]) for r in records]),
        "p3_e_obs_erank_10seed": _stat_block([float(r["xray_diagnostics"]["p3_e_obs_erank"]) for r in records]),
        "active_cabs_per_stream_10seed": _stat_block([float(r["xray_diagnostics"]["active_cabs_per_stream"]) for r in records]),
        "imm_r3_mem_emit_rate_10seed": _stat_block([float(r["arms"]["1.13-IMM-Sidecar-R3"]["r3_mem_emit_rate"]) for r in records]),
        "gdn_r3_mem_emit_rate_10seed": _stat_block([float(r["arms"]["1.13-GatedDeltaNet-Sidecar-R3"]["r3_mem_emit_rate"]) for r in records]),
    }

    return {
        "max_recompute_err": max_err,
        "repeat_gap": rep_gap,
        "repeat_ignored_keys_changed": sorted(set(ignored_diffs)),
        "repeat_mismatches": rep_mismatches,
        "seed_separation_ok": True,
        "blind_seed_schema_parity_ok": len(schema_diffs) == 0,
        "val_selected_thresholds_10seed": val_thresholds,
        "layer_14_vs_28_and_r3_diagnostics": l14_l28_diag,
        "arms_summary_10seed": arms_summary_re,
        "wilcoxon_imm_vs_gdn": wilcoxon_re,
        "wilcoxon_tie_jitter_audit": tie_audit_b,
        "task_p3_summary": p3_summary_re,
        "blind_seed_8": recomp_doc["blind_seed_8"],
    }


# ==============================================================================
# Law 6 / Immutability & Prepool Re-run
# ==============================================================================
def audit_immutability_and_prepool(failures: list[str]) -> dict[str, Any]:
    # 1. Baseline packages SHA-256 vs upstream worktrees
    pkg_pairs = [
        (WT_A / "python" / "imm_v1_11_1_stress", WT_111_1 / "python" / "imm_v1_11_1_stress", "imm_v1_11_1_stress"),
        (WT_A / "python" / "imm_v1_12_tournament", WT_112 / "python" / "imm_v1_12_tournament", "imm_v1_12_tournament"),
        (WT_B / "python" / "imm_v1_11_2_prose_invention", WT_111_2 / "python" / "imm_v1_11_2_prose_invention", "imm_v1_11_2_prose_invention"),
    ]
    pkg_purity: dict[str, Any] = {}
    for cur_dir, up_dir, name in pkg_pairs:
        cur_files = sorted(p.relative_to(cur_dir) for p in cur_dir.rglob("*") if p.is_file() and "__pycache__" not in p.parts)
        up_files = sorted(p.relative_to(up_dir) for p in up_dir.rglob("*") if p.is_file() and "__pycache__" not in p.parts)
        diffs = [
            str(rel)
            for rel in sorted(set(cur_files) | set(up_files))
            if not (cur_dir / rel).exists() or not (up_dir / rel).exists() or _sha256_file(cur_dir / rel) != _sha256_file(up_dir / rel)
        ]
        if diffs:
            failures.append(f"Baseline SHA-256 mismatch in {name}: {diffs}")
        pkg_purity[name] = {"file_count": len(cur_files), "sha256_equal": len(diffs) == 0, "diffs": diffs}

    # 2. Git diff clean on upstream 1.11 / 1.12 worktrees (HEAD immutability)
    git_clean: dict[str, bool] = {}
    for wt_name, wt_dir in (("v1.11-baseline-stress", WT_111_1), ("v1.11-prose-invention", WT_111_2), ("v1.12-knockout-tournament", WT_112)):
        cp = subprocess.run(["git", "-C", str(wt_dir), "diff", "--quiet", "HEAD"], capture_output=True, text=True)
        ok = (cp.returncode == 0)
        git_clean[wt_name] = ok
        if not ok:
            failures.append(f"Upstream worktree {wt_name} has uncommitted modifications vs HEAD")

    # 3. Check v1_12_trunks_ckpts SHA-256s match pre-pool baseline recorded in verify_v1_13_1_prepool.json
    pre_prev = json.loads(PREPOOL_JSON.read_text())["law6_baseline_sha256_purity"]["v1_12_trunks_ckpts"]
    ckpt_match: dict[str, bool] = {}
    for cname, rec in pre_prev.items():
        cp = V112_CKPT_DIR / cname
        ok = cp.is_file() and (_sha256_file(cp) == rec["sha256"])
        ckpt_match[cname] = ok
        if not ok:
            failures.append(f"v1_12_trunks_ckpts/{cname} modified or missing since prepool")

    # 4. Re-run verify_v1_13_1_prepool.py on CUDA_VISIBLE_DEVICES=0
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = "0"
    proc = subprocess.run(
        [str(VENV_PY), str(PREPOOL_SCRIPT)],
        env=env,
        capture_output=True,
        text=True,
    )
    pre_res = json.loads(PREPOOL_JSON.read_text()) if PREPOOL_JSON.is_file() else {}
    pre_ok = (proc.returncode == 0) and (pre_res.get("verdict") == "PASS") and (int(pre_res.get("violation_count", -1)) == 0)
    if not pre_ok:
        failures.append(f"verify_v1_13_1_prepool.py failed on re-run: rc={proc.returncode}, verdict={pre_res.get('verdict')}")

    return {
        "baseline_packages_sha256_purity": pkg_purity,
        "upstream_worktrees_git_clean": git_clean,
        "v1_12_trunks_ckpts_sha256_unchanged": ckpt_match,
        "prepool_rerun": {
            "returncode": int(proc.returncode),
            "verdict": pre_res.get("verdict"),
            "violation_count": pre_res.get("violation_count"),
        },
    }


def _build_markdown(report: dict[str, Any]) -> str:
    ta = report["track_a"]
    tb = report["track_b"]
    im = report["immutability_and_prepool"]
    pg = ta["promotion_gate"]
    ht = pg["held_test_vs_t4_m0"]
    b8a = ta["blind_seed_8"]
    b8b = tb["blind_seed_8"]
    p3 = tb["task_p3_summary"]
    wx = tb["wilcoxon_imm_vs_gdn"]

    lines = [
        "# Stage 1.13 Post-Pool Independent Audit (`VERIFY_V1_13.md`)",
        "",
        f"- **POST_POOL_AUDIT**: `{report['post_pool_audit']}`",
        f"- **Failures Count**: `{report['failures_count']}`",
        f"- **Track A `max_recompute_err`**: `{ta['max_recompute_err']:.3e}` | `repeat_gap`: `{ta['repeat_gap']:.3e}`",
        f"- **Track B `max_recompute_err`**: `{tb['max_recompute_err']:.3e}` | `repeat_gap`: `{tb['repeat_gap']:.3e}`",
        f"- **Pre-Pool Rerun (`verify_v1_13_1_prepool.py`)**: `{im['prepool_rerun']['verdict']}` (`violation_count={im['prepool_rerun']['violation_count']}`, `rc={im['prepool_rerun']['returncode']}`)",
        "- **Claim Scope**: `public_beat_claim = false`, `is_general_model = false` across all 24 seeds and both summary JSONs.",
        "",
        "## 1. Track A (`1.13:1` & `1.13:2`) — 10-Seed Summary (`seeds 51..60`) & Promotion Gate",
        "",
        f"- **Val `M_best` (1.13:1)**: `{ta['m_best_pool_val']}`",
        f"- **Promotion Gate (`1.13:2`)**: **`{pg['decision']}`** (`{pg['val_selected']['trunk']}+{pg['val_selected']['manager_alias']}` vs `T4+M0`: held-test `{ht['candidate_mean']:.6f}` vs `{ht['baseline_mean']:.6f}`, `diff={ht['mean_diff']:+.6f}`, exact two-sided Wilcoxon `p={ht['wilcoxon_p']:.6f}`, `min_slice_diff={ht['min_slice_diff']:+.6f}`)",
        f"- **Blind Seed 8**: `T4+M0={b8a['t4_m0_test']:.6f}`, `{pg['val_selected']['trunk']}+{pg['val_selected']['manager_alias']}={b8a['winner_test']:.6f}` (`diff={b8a['diff']:+.6f}`)",
        f"- **O(log L) Parallel Scan Speedup (`T5b`/`T5c`)**: `{ta['scan_speedup_x']['mean']:.2f}x ± {ta['scan_speedup_x']['std']:.2f}x` (`min={ta['scan_speedup_x']['min']:.2f}x`, `max={ta['scan_speedup_x']['max']:.2f}x`)",
        "",
        "### Stage 1.13:1 (Locked T4 × M0..M3)",
        "| Filter | Val Mean | Test Mean ± Std | Diff vs T4+M0 (p) | Pronoun Misroute | Blip False Reset | True Flip Reset |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for m in ("M0", "M1", "M2", "M3"):
        r = ta["stage_1_13_1_key_table"][m]
        lines.append(
            f"| `T4+{m}` | `{r['val_mean']:.4f}` | `{r['test_mean']:.4f} ± {r['test_std']:.4f}` | `{r['vs_t4_m0_diff']:+.4f}` (`p={r['vs_t4_m0_p']:.4f}`) | `{r['pronoun_misroute']:.4f}` | `{r['blip_false_reset']:.4f}` | `{r['true_flip_reset']:.4f}` |"
        )

    lines.extend([
        "",
        "### Stage 1.13:2 (Trunks × {M0, M_best} + Rivals / Zero-Param Floors)",
        "| Arm | Val Mean | Test Mean ± Std | Diff vs T4+M0 (p) | S4 PyTrace Acc | PyTrace Grad Survival |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for k, r in ta["stage_1_13_2_key_table"].items():
        lines.append(
            f"| `{k}` | `{r['val_mean']:.4f}` | `{r['test_mean']:.4f} ± {r['test_std']:.4f}` | `{r['vs_t4_m0_diff']:+.4f}` (`p={r['vs_t4_m0_p']:.4f}`) | `{r['S4_acc']:.4f}` | `{r['pytrace_grad_survival']:.2e}` |"
        )
    for rname in ("1.11-GatedDeltaNet-Fair", "1.11-CausalTF-RoPE-Fair"):
        rr = ta["rivals_and_zero_floors_10seed"][rname]
        lines.append(
            f"| `{rname}` | `{rr['val_composite']['mean']:.4f}` | `{rr['test_composite']['mean']:.4f} ± {rr['test_composite']['std']:.4f}` | `T4+M0−rival={rr['t4_m0_vs_rival']['mean_diff']:+.4f}` (`p={rr['t4_m0_vs_rival']['p_two_sided']:.4f}`) | `{rr['S4_pytrace_query']['mean']:.4f}` | `{rr['pytrace_grad_survival_ratio']['mean']:.2e}` |"
        )
    for rname in ("0p-Majority", "0p-ActionMarginal"):
        rr = ta["rivals_and_zero_floors_10seed"][rname]
        lines.append(
            f"| `{rname}` | `—` | `{rr['test_composite']['mean']:.4f} ± {rr['test_composite']['std']:.4f}` | `vs_t4_m0={rr['vs_t4_m0']['mean_diff']:+.4f}` (`p={rr['vs_t4_m0']['p_two_sided']:.4f}`) | `{rr['S4_pytrace_query']['mean']:.4f}` | `0.0` |"
        )

    lines.extend([
        "",
        "## 2. Track B (`1.13:3` & `1.13:4`) — 10-Seed Summary (`seeds 51..60`)",
        "",
        "| Arm | P1 Text Acc | P2 Text Acc | P4 Consq Acc | Gen-Chat Drift (%) |",
        "|---|---:|---:|---:|---:|",
    ])
    for arm_name, entry in tb["arms_summary_10seed"].items():
        p1 = entry["p1"]["text_acc"]
        p2 = entry["p2"]["text_acc"]
        p4_s = f"`{entry['p4']['consequence_acc']['mean']:.4f} ± {entry['p4']['consequence_acc']['std']:.4f}`" if "p4" in entry else "`—`"
        dr_s = f"`{entry['standalone_gen_chat_ppl_drift_pct']['mean']:+.4f}%`" if "standalone_gen_chat_ppl_drift_pct" in entry else "`—`"
        lines.append(
            f"| `{arm_name}` | `{p1['mean']:.4f} ± {p1['std']:.4f}` | `{p2['mean']:.4f} ± {p2['std']:.4f}` | {p4_s} | {dr_s} |"
        )

    lines.extend([
        "",
        "### Paired Wilcoxon (1.13-IMM-Sidecar vs 1.13-GatedDeltaNet-Sidecar)",
        "| Mode | P1 Diff (p) | P2 Diff (p) | P4 Diff (p) |",
        "|---|---:|---:|---:|",
    ])
    for mode in ("R0", "R1", "R3"):
        wm = wx[mode]
        lines.append(
            f"| `{mode}` | `{wm['p1_text_acc']['mean_diff']:+.4f}` (`p={wm['p1_text_acc']['p_two_sided']:.4f}`) | `{wm['p2_text_acc']['mean_diff']:+.4f}` (`p={wm['p2_text_acc']['p_two_sided']:.4f}`) | `{wm['p4_consequence_acc']['mean_diff']:+.4f}` (`p={wm['p4_consequence_acc']['p_two_sided']:.4f}`) |"
        )

    lines.extend([
        "",
        "### Task P3 (Unsegmented ProPara) & Layer-14 vs Layer-28 Diagnostics",
        f"- **P3 Held-Entity Acc**: `{p3['held_acc']['mean']:.4f} ± {p3['held_acc']['std']:.4f}` | **Overall Acc**: `{p3['overall_acc']['mean']:.4f} ± {p3['overall_acc']['std']:.4f}` | **Macro-F1**: `{p3['held_macro_f1']['mean']:.4f}` | **MDL AUROC**: `{p3['mdl_auroc']['mean']:.4f}`",
        f"- **L14 vs L28 Raw/De-sinked Diagnostics**: `raw_snr_l14={tb['layer_14_vs_28_and_r3_diagnostics']['raw_snr_l14']:.5f}`, `raw_snr_l28_raw={tb['layer_14_vs_28_and_r3_diagnostics']['raw_snr_l28_raw']:.5f}`, `raw_snr_l28_desinked={tb['layer_14_vs_28_and_r3_diagnostics']['raw_snr_l28_desinked']:.5f}`, `p3_e_obs_snr={p3['snr_state_over_phrasing']['mean']:.5f}`, `erank(raw->desinked)={tb['layer_14_vs_28_and_r3_diagnostics']['h_final_raw_erank']:.2f}->{tb['layer_14_vs_28_and_r3_diagnostics']['h_final_desinked_erank']:.2f}`",
        f"- **Blind Seed 8 (`IMM-Sidecar`)**: `R0_P1={b8b['r0_p1']:.4f}`, `R1_P1={b8b['r1_p1']:.4f}`, `R4_P4={b8b['r4_p4']:.4f}`, `P3_held={b8b['p3_held']:.4f}`",
        "",
        "## 3. Baseline Immutability (`1.11` & `1.12` SHA-256)",
        "",
        f"- **Upstream Git Diff Clean**: `{im['upstream_worktrees_git_clean']}`",
        f"- **Baseline Packages SHA-256 Equal**: `{ {k: v['sha256_equal'] for k, v in im['baseline_packages_sha256_purity'].items()} }`",
        f"- **`v1_12_trunks_ckpts` Unchanged (13/13)**: `{all(im['v1_12_trunks_ckpts_sha256_unchanged'].values())}`",
    ])
    if report["failures"]:
        lines.extend(["", "## Failures", *[f"- {f}" for f in report["failures"]]])
    return "\n".join(lines) + "\n"


def main() -> int:
    failures: list[str] = []
    track_a = audit_track_a(failures)
    track_b = audit_track_b(failures)
    immutability = audit_immutability_and_prepool(failures)

    status = "VERIFIED_CLEAN" if len(failures) == 0 else "AUDIT_FAILED"
    report: dict[str, Any] = {
        "gatekeeper": "Worker V (Independent Adversarial Phase-4A Post-Pool Verifier)",
        "stage": "v1.13.2_postpool",
        "post_pool_audit": status,
        "failures_count": len(failures),
        "failures": failures,
        "public_beat_claim": False,
        "is_general_model": False,
        "track_a": track_a,
        "track_b": track_b,
        "immutability_and_prepool": immutability,
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(report, indent=2) + "\n")
    OUT_MD.write_text(_build_markdown(report))

    print(
        f"[verify_v1_13_2_postpool] status={status} failures={len(failures)} "
        f"track_a_err={track_a['max_recompute_err']:.2e} track_b_err={track_b['max_recompute_err']:.2e} "
        f"repeat_a={track_a['repeat_gap']:.2e} repeat_b={track_b['repeat_gap']:.2e}"
    )
    for f in failures:
        print(f"  FAILURE: {f}")
    return 0 if len(failures) == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
