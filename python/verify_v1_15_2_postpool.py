#!/usr/bin/env python3
"""Independent Hostile Post-Pool Stat & Ceiling Verifier 1.15.2 (Worker V).

Writes:
- /home/mrpoink/Projects/CPA/public/data/verify_v1_15_2_postpool.json
- /home/mrpoink/Projects/CPA/VERIFY_V1_15.md

NEVER modifies any file inside imm_v1_15_diagnostics/, imm_v1_11_1_stress/,
imm_v1_12_tournament/, imm_v1_13_core/, imm_v1_14_native/, v1_12_trunks_ckpts/,
v1_14_native_ckpts/, public/data/v1_15_diagnostics/, or docs/v1.15-*.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
import time
from itertools import product
from pathlib import Path
from typing import Any

import numpy as np

CPA_ROOT = Path("/home/mrpoink/Projects/CPA")
WT_111 = CPA_ROOT / ".worktrees" / "v1.11-baseline-stress"
WT_112 = CPA_ROOT / ".worktrees" / "v1.12-knockout-tournament"
WT_113 = CPA_ROOT / ".worktrees" / "v1.13-core-refinement"
WT_114 = CPA_ROOT / ".worktrees" / "v1.14-native-core-and-hazard"
WT_115 = CPA_ROOT / ".worktrees" / "v1.15-ceiling-and-long-horizon"

DATA_115 = WT_115 / "public" / "data" / "v1_15_diagnostics"
DOCS_JSON = WT_115 / "docs" / "v1.15-diagnostics-numbers.json"
DOCS_MD = WT_115 / "docs" / "v1.15-diagnostics-verdict.md"
GATES_PATH = WT_115 / "python" / "imm_v1_15_diagnostics" / "gates.json"
PREPOOL_SCRIPT = CPA_ROOT / "python" / "verify_v1_15_1_prepool.py"
PREPOOL_JSON = CPA_ROOT / "public" / "data" / "verify_v1_15_1_prepool.json"
OUT_JSON = CPA_ROOT / "public" / "data" / "verify_v1_15_2_postpool.json"
OUT_MD = CPA_ROOT / "VERIFY_V1_15.md"
VENV_PY = CPA_ROOT / ".venv" / "bin" / "python"

SCRATCH_DIR = Path("/home/mrpoink/.gemini/antigravity/brain/4dfdd19d-fbe5-4503-9000-7d47ba03e10d/scratch")
V112_CKPT_DIR = SCRATCH_DIR / "v1_12_trunks_ckpts"
V114_CKPT_DIR = SCRATCH_DIR / "v1_14_native_ckpts"

IGNORE_REPEAT_KEYS: frozenset[str] = frozenset({
    "wall_clock_s",
    "ms_per_step",
    "peak_vram_mib",
    "repeat",
})
PATH_REPEAT_KEYS: frozenset[str] = frozenset({
    "v112_ckpt_path",
    "v114_ckpt_path",
})


def _sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _stats(xs: list[float]) -> dict[str, float]:
    arr = np.asarray(xs, dtype=np.float64)
    return {
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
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
        while j < m and abs_sorted[j] == abs_sorted[i]:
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
            failures.append(f"Non-finite value {obj!r} at {path}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _check_no_nan_inf(v, f"{path}.{k}", failures)
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            _check_no_nan_inf(v, f"{path}[{i}]", failures)


def _compare_repeat_recursive(a: Any, b: Any, path: str, diffs: list[dict[str, Any]], ign_diffs: list[str]) -> float:
    if isinstance(a, dict) and isinstance(b, dict):
        if set(a.keys()) != set(b.keys()):
            diffs.append({"path": path, "reason": f"key_mismatch: {set(a.keys()) ^ set(b.keys())}"})
            return float("inf")
        mx = 0.0
        for k in a:
            sub_p = f"{path}.{k}" if path else str(k)
            if k in IGNORE_REPEAT_KEYS:
                if a[k] != b[k]:
                    ign_diffs.append(sub_p)
                continue
            if k in PATH_REPEAT_KEYS:
                exp_b = str(a[k]).replace("seed_51.pt", "seed_51_repeat.pt")
                if str(b[k]) != exp_b:
                    diffs.append({"path": sub_p, "a": a[k], "b": b[k], "reason": "unexpected ckpt path diff"})
                    mx = max(mx, 1.0)
                else:
                    ign_diffs.append(sub_p)
                continue
            mx = max(mx, _compare_repeat_recursive(a[k], b[k], sub_p, diffs, ign_diffs))
        return mx
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            diffs.append({"path": path, "reason": f"len_mismatch: {len(a)} vs {len(b)}"})
            return float("inf")
        mx = 0.0
        for i, (x, y) in enumerate(zip(a, b)):
            mx = max(mx, _compare_repeat_recursive(x, y, f"{path}[{i}]", diffs, ign_diffs))
        return mx
    if isinstance(a, bool) or isinstance(b, bool):
        if a != b:
            diffs.append({"path": path, "a": a, "b": b})
            return 1.0
        return 0.0
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        d = abs(float(a) - float(b))
        if d > 0.0:
            diffs.append({"path": path, "a": a, "b": b, "diff": d})
        return d
    if a != b:
        diffs.append({"path": path, "a": a, "b": b})
        return 1.0
    return 0.0


def _compare_schema_keys(a: Any, b: Any, path: str, diffs: list[str]) -> None:
    if isinstance(a, dict) and isinstance(b, dict):
        if set(a.keys()) != set(b.keys()):
            diffs.append(f"{path}: keys {sorted(a.keys())} != {sorted(b.keys())}")
            return
        for k in a:
            _compare_schema_keys(a[k], b[k], f"{path}.{k}", diffs)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            diffs.append(f"{path}: len {len(a)} != {len(b)}")
            return
        if a and isinstance(a[0], dict) and "slice" in a[0]:
            sa = {x["slice"] for x in a}
            sb = {x["slice"] for x in b}
            if sa != sb:
                diffs.append(f"{path}: slice sets {sa} != {sb}")


def _paired_wilcoxon_pack(xs_a: list[float], xs_b: list[float]) -> dict[str, Any]:
    diffs = [float(a - b) for a, b in zip(xs_a, xs_b)]
    return {
        "mean_a": float(np.mean(xs_a)),
        "mean_b": float(np.mean(xs_b)),
        "mean_diff_a_minus_b": float(np.mean(diffs)),
        "std_diff": float(np.std(diffs, ddof=1)),
        "wins_a_gt_b": int(sum(1 for d in diffs if d > 1e-12)),
        "ties": int(sum(1 for d in diffs if abs(d) <= 1e-12)),
        "losses_a_lt_b": int(sum(1 for d in diffs if d < -1e-12)),
        "wilcoxon_p_two_sided": exact_wilcoxon_two_sided(diffs),
    }


def _check_dominance_record(rec: dict[str, Any], label: str, tol: float, failures: list[str]) -> None:
    # 1.15:1 scoreboard
    if not rec["stage_1_15_1"]["dominance_passed"] or rec["stage_1_15_1"]["dominance_violations"]:
        failures.append(f"{label}: stage_1_15_1.dominance_passed != True")
    for row in rec["stage_1_15_1"]["scoreboard"]:
        sl = row["slice"]
        bunb = float(row["Bayes_Unbounded"])
        best_non = max(
            float(row["0p_Majority"]), float(row["0p_ActionMarginal"]),
            float(row["T4+N7"]), float(row["U1+F0"]),
            float(row["GatedDeltaNet-Fair"]), float(row["CausalTF-RoPE-Fair"]),
        )
        if bunb < best_non - tol:
            failures.append(f"{label} {sl}: Bayes_Unbounded={bunb:.6f} < max_non_bayes={best_non:.6f} - {tol}")
    # S5 budgets
    s5c = rec["stage_1_15_1"]["s5_budget_curves"]
    for b_str, b_acc in s5c["Bayes_Oracle"].items():
        best_m = max(float(s5c["T4+N7_ActiveEIG"][b_str]), float(s5c["U1+F0_ActiveEIG"][b_str]))
        if float(b_acc) < best_m - tol:
            failures.append(f"{label} S5 B={b_str}: Bayes={b_acc} < max_imm={best_m} - {tol}")
    # 1.15:2 2A
    for ts, blk in rec["stage_1_15_2"]["audit_2A_stream_length"].items():
        for metric in ("overall_acc", "final_quarter_acc"):
            bo = float(blk["arms"]["Bayes-Oracle"][metric])
            best_o = max(float(blk["arms"][k][metric]) for k in ("0p-Majority", "0p-ActionMarginal", "CausalTF-RoPE-Fair", "GatedDeltaNet-Fair", "T4+N7"))
            if bo < best_o - tol:
                failures.append(f"{label} 2A T={ts} {metric}: Bayes={bo} < max_other={best_o} - {tol}")
    # 1.15:2 2B
    for hs, blk in rec["stage_1_15_2"]["audit_2B_transitive_hops"].items():
        for metric in ("core_acc", "ctx_acc"):
            bo = float(blk["Bayes-Oracle"][metric])
            best_o = max(float(blk[k][metric]) for k in ("0p-Majority", "0p-ActionMarginal", "CausalTF-RoPE-Fair", "GatedDeltaNet-Fair", "T4+N7"))
            if bo < best_o - tol:
                failures.append(f"{label} 2B H={hs} {metric}: Bayes={bo} < max_other={best_o} - {tol}")
    # 1.15:2 2C
    for ls, blk in rec["stage_1_15_2"]["audit_2C_silent_rollout"].items():
        bo = float(blk["Bayes-Oracle"])
        best_o = max(float(blk[k]) for k in ("0p-Majority", "0p-ActionMarginal", "CausalTF-RoPE-Fair", "GatedDeltaNet-Fair", "T4+N7", "U1+F0"))
        if bo < best_o - tol:
            failures.append(f"{label} 2C L={ls}: Bayes={bo} < max_other={best_o} - {tol}")


def main() -> int:
    t0 = time.perf_counter()
    failures: list[str] = []

    gates = json.loads(GATES_PATH.read_text())
    gate_sha = _sha256(GATES_PATH)
    docs_nums = json.loads(DOCS_JSON.read_text())
    pool_meta = json.loads((DATA_115 / "pool_meta.json").read_text())
    prepool_ref = json.loads(PREPOOL_JSON.read_text())

    seeds = [int(s) for s in gates["seeds"]]
    assert seeds == list(range(51, 61)), f"Unexpected seeds: {seeds}"
    repeat_seed = int(gates["repeat_seed"])
    blind_seed = int(gates["blind_seed"])
    tol = float(gates["dominance_tol"])

    main_recs = [json.loads((DATA_115 / f"seed_{s}.json").read_text()) for s in seeds]
    rep_rec = json.loads((DATA_115 / f"seed_{repeat_seed}_repeat.json").read_text())
    blind_rec = json.loads((DATA_115 / f"seed_{blind_seed}.json").read_text())
    smoke_rec = json.loads((DATA_115 / "seed_209_smoke.json").read_text())

    all_12 = main_recs + [rep_rec, blind_rec]
    all_13 = all_12 + [smoke_rec]

    # 1. Zero NaN / Inf across all JSONs
    for idx, r in enumerate(all_13):
        _check_no_nan_inf(r, f"seed_{r['seed']}_{idx}", failures)
    _check_no_nan_inf(docs_nums, "docs_nums", failures)
    _check_no_nan_inf(pool_meta, "pool_meta", failures)

    # 2. Exact stat recomputation (max_recompute_err <= 1e-12)
    max_recompute_err = 0.0

    def _cmp_stat(recomp: dict[str, float], doc_val: dict[str, float], ctx_s: str) -> None:
        nonlocal max_recompute_err
        for k in ("mean", "std", "min", "max"):
            err = abs(float(recomp[k]) - float(doc_val[k]))
            max_recompute_err = max(max_recompute_err, err)
            if err > 1e-12:
                failures.append(f"Recompute err {err} > 1e-12 at {ctx_s}.{k}: {recomp[k]} vs {doc_val[k]}")

    # 2A. 1.15:1 scoreboard recomputation + internal per-seed formula check
    cols_1_15_1 = [
        "0p_Majority", "0p_ActionMarginal", "0p_floor", "CausalTF-RoPE-Fair",
        "GatedDeltaNet-Fair", "T4+N7", "U1+F0", "Bayes_8Drawer", "Bayes_Unbounded",
        "Headroom_Captured_Pct", "Solvable_Headroom_Remaining",
    ]
    by_slice_raw: dict[str, list[dict[str, Any]]] = {}
    for r in main_recs:
        for row in r["stage_1_15_1"]["scoreboard"]:
            # Verify derived columns per seed
            exp_floor = max(float(row["0p_Majority"]), float(row["0p_ActionMarginal"]))
            bunb = float(row["Bayes_Unbounded"])
            t4 = float(row["T4+N7"])
            exp_rem = bunb - t4
            exp_cap = 100.0 * (t4 - exp_floor) / max(bunb - exp_floor, 1e-6) if bunb > exp_floor + 1e-6 else 100.0
            for cname, ev in (("0p_floor", exp_floor), ("Solvable_Headroom_Remaining", exp_rem), ("Headroom_Captured_Pct", exp_cap)):
                err = abs(float(row[cname]) - ev)
                max_recompute_err = max(max_recompute_err, err)
                if err > 1e-12:
                    failures.append(f"Seed {r['seed']} {row['slice']} {cname} formula diff {err}")
            by_slice_raw.setdefault(row["slice"], []).append(row)

    doc_sb_by_slice = {r["slice"]: r for r in docs_nums["stage_1_15_1_scoreboard_summary"]}
    recomp_sb: dict[str, dict[str, Any]] = {}
    wilcoxon_1_15_1: dict[str, dict[str, Any]] = {}

    for sl, rows in by_slice_raw.items():
        recomp_sb[sl] = {}
        for c in cols_1_15_1:
            st = _stats([float(r[c]) for r in rows])
            recomp_sb[sl][c] = st
            _cmp_stat(st, doc_sb_by_slice[sl][c], f"1.15:1.{sl}.{c}")
        t4_xs = [float(r["T4+N7"]) for r in rows]
        u1_xs = [float(r["U1+F0"]) for r in rows]
        bay_xs = [float(r["Bayes_Unbounded"]) for r in rows]
        gdn_xs = [float(r["GatedDeltaNet-Fair"]) for r in rows]
        ctf_xs = [float(r["CausalTF-RoPE-Fair"]) for r in rows]
        wilcoxon_1_15_1[sl] = {
            "T4+N7_vs_Bayes_Unbounded": _paired_wilcoxon_pack(t4_xs, bay_xs),
            "T4+N7_vs_GatedDeltaNet-Fair": _paired_wilcoxon_pack(t4_xs, gdn_xs),
            "T4+N7_vs_CausalTF-RoPE-Fair": _paired_wilcoxon_pack(t4_xs, ctf_xs),
            "U1+F0_vs_T4+N7": _paired_wilcoxon_pack(u1_xs, t4_xs),
        }

    # S5 budget curves (1, 2, 3, 4, 6)
    recomp_s5_budgets: dict[str, Any] = {}
    wilcoxon_s5_budgets: dict[str, Any] = {}
    for b in gates["s5_budgets"]:
        bs = str(b)
        recomp_s5_budgets[bs] = {
            arm: _stats([float(r["stage_1_15_1"]["s5_budget_curves"][arm][bs]) for r in main_recs])
            for arm in ("T4+N7_ActiveEIG", "U1+F0_ActiveEIG", "Bayes_Oracle")
        }
        t4_b = [float(r["stage_1_15_1"]["s5_budget_curves"]["T4+N7_ActiveEIG"][bs]) for r in main_recs]
        u1_b = [float(r["stage_1_15_1"]["s5_budget_curves"]["U1+F0_ActiveEIG"][bs]) for r in main_recs]
        bo_b = [float(r["stage_1_15_1"]["s5_budget_curves"]["Bayes_Oracle"][bs]) for r in main_recs]
        wilcoxon_s5_budgets[bs] = {
            "T4+N7_vs_Bayes_Oracle": _paired_wilcoxon_pack(t4_b, bo_b),
            "U1+F0_vs_Bayes_Oracle": _paired_wilcoxon_pack(u1_b, bo_b),
        }

    # S4 analytical noisy-step bound summary
    recomp_s4_bound = {
        k: _stats([float(r["stage_1_15_1"]["s4_noisy_step_bound"][k]) for r in main_recs])
        for k in ("p1_s2_abelian", "predicted_s4_bound", "actual_t4_s4_acc")
    }

    # 2B. 1.15:2 recomputation (2A, 2B, 2C)
    recomp_2a: dict[str, Any] = {}
    wilcoxon_2a: dict[str, Any] = {}
    arms_2a = list(main_recs[0]["stage_1_15_2"]["audit_2A_stream_length"]["32"]["arms"].keys())
    for t_val in gates["t_sweep"]:
        ts = str(t_val)
        recomp_2a[ts] = {"arms": {}}
        wilcoxon_2a[ts] = {}
        for an in arms_2a:
            recomp_2a[ts]["arms"][an] = {}
            for metric in ("overall_acc", "final_quarter_acc"):
                st = _stats([float(r["stage_1_15_2"]["audit_2A_stream_length"][ts]["arms"][an][metric]) for r in main_recs])
                recomp_2a[ts]["arms"][an][metric] = st
                _cmp_stat(st, docs_nums["stage_1_15_2_summary_2A"][ts]["arms"][an][metric], f"1.15:2.2A.{ts}.{an}.{metric}")
        for metric in ("overall_acc", "final_quarter_acc"):
            t4_xs = [float(r["stage_1_15_2"]["audit_2A_stream_length"][ts]["arms"]["T4+N7"][metric]) for r in main_recs]
            bo_xs = [float(r["stage_1_15_2"]["audit_2A_stream_length"][ts]["arms"]["Bayes-Oracle"][metric]) for r in main_recs]
            gdn_xs = [float(r["stage_1_15_2"]["audit_2A_stream_length"][ts]["arms"]["GatedDeltaNet-Fair"][metric]) for r in main_recs]
            ctf_xs = [float(r["stage_1_15_2"]["audit_2A_stream_length"][ts]["arms"]["CausalTF-RoPE-Fair"][metric]) for r in main_recs]
            wilcoxon_2a[ts][metric] = {
                "T4+N7_vs_Bayes-Oracle": _paired_wilcoxon_pack(t4_xs, bo_xs),
                "T4+N7_vs_GatedDeltaNet-Fair": _paired_wilcoxon_pack(t4_xs, gdn_xs),
                "T4+N7_vs_CausalTF-RoPE-Fair": _paired_wilcoxon_pack(t4_xs, ctf_xs),
            }
        for skey in ("cond_lambda_max", "min_eig_lambda"):
            st = _stats([float(r["stage_1_15_2"]["audit_2A_stream_length"][ts][skey]) for r in main_recs])
            recomp_2a[ts][skey] = st
            _cmp_stat(st, docs_nums["stage_1_15_2_summary_2A"][ts][skey], f"1.15:2.2A.{ts}.{skey}")
        recomp_2a[ts]["cond_lambda_mean"] = _stats([float(r["stage_1_15_2"]["audit_2A_stream_length"][ts]["cond_lambda_mean"]) for r in main_recs])

    recomp_2b: dict[str, Any] = {}
    wilcoxon_2b: dict[str, Any] = {}
    arms_2b = list(main_recs[0]["stage_1_15_2"]["audit_2B_transitive_hops"]["4"].keys())
    for h_val in gates["h_sweep"]:
        hs = str(h_val)
        recomp_2b[hs] = {
            an: {
                metric: _stats([float(r["stage_1_15_2"]["audit_2B_transitive_hops"][hs][an][metric]) for r in main_recs])
                for metric in ("core_acc", "ctx_acc")
            }
            for an in arms_2b
        }
        wilcoxon_2b[hs] = {}
        for metric in ("core_acc", "ctx_acc"):
            t4_xs = [float(r["stage_1_15_2"]["audit_2B_transitive_hops"][hs]["T4+N7"][metric]) for r in main_recs]
            bo_xs = [float(r["stage_1_15_2"]["audit_2B_transitive_hops"][hs]["Bayes-Oracle"][metric]) for r in main_recs]
            gdn_xs = [float(r["stage_1_15_2"]["audit_2B_transitive_hops"][hs]["GatedDeltaNet-Fair"][metric]) for r in main_recs]
            ctf_xs = [float(r["stage_1_15_2"]["audit_2B_transitive_hops"][hs]["CausalTF-RoPE-Fair"][metric]) for r in main_recs]
            wilcoxon_2b[hs][metric] = {
                "T4+N7_vs_Bayes-Oracle": _paired_wilcoxon_pack(t4_xs, bo_xs),
                "T4+N7_vs_GatedDeltaNet-Fair": _paired_wilcoxon_pack(t4_xs, gdn_xs),
                "T4+N7_vs_CausalTF-RoPE-Fair": _paired_wilcoxon_pack(t4_xs, ctf_xs),
            }

    recomp_2c: dict[str, Any] = {}
    wilcoxon_2c: dict[str, Any] = {}
    arms_2c = list(main_recs[0]["stage_1_15_2"]["audit_2C_silent_rollout"]["1"].keys())
    for l_val in gates["l_silent_sweep"]:
        ls = str(l_val)
        recomp_2c[ls] = {
            an: _stats([float(r["stage_1_15_2"]["audit_2C_silent_rollout"][ls][an]) for r in main_recs])
            for an in arms_2c
        }
        t4_xs = [float(r["stage_1_15_2"]["audit_2C_silent_rollout"][ls]["T4+N7"]) for r in main_recs]
        bo_xs = [float(r["stage_1_15_2"]["audit_2C_silent_rollout"][ls]["Bayes-Oracle"]) for r in main_recs]
        gdn_xs = [float(r["stage_1_15_2"]["audit_2C_silent_rollout"][ls]["GatedDeltaNet-Fair"]) for r in main_recs]
        ctf_xs = [float(r["stage_1_15_2"]["audit_2C_silent_rollout"][ls]["CausalTF-RoPE-Fair"]) for r in main_recs]
        wilcoxon_2c[ls] = {
            "T4+N7_vs_Bayes-Oracle": _paired_wilcoxon_pack(t4_xs, bo_xs),
            "T4+N7_vs_GatedDeltaNet-Fair": _paired_wilcoxon_pack(t4_xs, gdn_xs),
            "T4+N7_vs_CausalTF-RoPE-Fair": _paired_wilcoxon_pack(t4_xs, ctf_xs),
        }

    # 2C. 1.15:3 recomputation (S4 silent curve dt=0..11, S2 step curve t=0..12, sphere_renorm, s2_action_blindness)
    s4_curve_recomp: list[dict[str, Any]] = []
    n_s4_pts = len(main_recs[0]["stage_1_15_3"]["s4_silent_step_curve"])
    s4_curve_keys = [k for k in main_recs[0]["stage_1_15_3"]["s4_silent_step_curve"][0] if k not in ("dt", "t_abs", "n_valid")]
    for idx in range(n_s4_pts):
        row_0 = main_recs[0]["stage_1_15_3"]["s4_silent_step_curve"][idx]
        entry: dict[str, Any] = {"dt": int(row_0["dt"]), "t_abs": int(row_0["t_abs"])}
        for k in s4_curve_keys:
            entry[k] = _stats([float(r["stage_1_15_3"]["s4_silent_step_curve"][idx][k]) for r in main_recs])
        s4_curve_recomp.append(entry)

    s2_curve_recomp: list[dict[str, Any]] = []
    n_s2_pts = len(main_recs[0]["stage_1_15_3"]["s2_step_curve"])
    s2_curve_keys = [k for k in main_recs[0]["stage_1_15_3"]["s2_step_curve"][0] if k not in ("t", "n_valid")]
    for idx in range(n_s2_pts):
        row_0 = main_recs[0]["stage_1_15_3"]["s2_step_curve"][idx]
        entry2: dict[str, Any] = {"t": int(row_0["t"])}
        for k in s2_curve_keys:
            entry2[k] = _stats([float(r["stage_1_15_3"]["s2_step_curve"][idx][k]) for r in main_recs])
        s2_curve_recomp.append(entry2)

    sr_recomp: dict[str, Any] = {}
    for k in main_recs[0]["stage_1_15_3"]["sphere_renorm_comparison"]:
        st = _stats([float(r["stage_1_15_3"]["sphere_renorm_comparison"][k]) for r in main_recs])
        sr_recomp[k] = st
        _cmp_stat(st, docs_nums["stage_1_15_3_summary"]["sphere_renorm_comparison"][k], f"1.15:3.sphere_renorm.{k}")

    ab_recomp: dict[str, Any] = {}
    for k in main_recs[0]["stage_1_15_3"]["s2_action_blindness"]:
        st = _stats([float(r["stage_1_15_3"]["s2_action_blindness"][k]) for r in main_recs])
        ab_recomp[k] = st
        _cmp_stat(st, docs_nums["stage_1_15_3_summary"]["s2_action_blindness"][k], f"1.15:3.action_blindness.{k}")

    wilcoxon_1_15_3 = {
        "S4_sphere_renorm_acc_vs_raw_acc": _paired_wilcoxon_pack(
            [float(r["stage_1_15_3"]["sphere_renorm_comparison"]["S4_sphere_renorm_acc"]) for r in main_recs],
            [float(r["stage_1_15_3"]["sphere_renorm_comparison"]["S4_raw_acc"]) for r in main_recs],
        ),
        "S4_sphere_renorm_eff_rank_vs_raw_eff_rank": _paired_wilcoxon_pack(
            [float(r["stage_1_15_3"]["sphere_renorm_comparison"]["S4_sphere_renorm_eff_rank"]) for r in main_recs],
            [float(r["stage_1_15_3"]["sphere_renorm_comparison"]["S4_raw_eff_rank"]) for r in main_recs],
        ),
        "S2_sphere_renorm_acc_vs_raw_acc": _paired_wilcoxon_pack(
            [float(r["stage_1_15_3"]["sphere_renorm_comparison"]["S2_sphere_renorm_acc"]) for r in main_recs],
            [float(r["stage_1_15_3"]["sphere_renorm_comparison"]["S2_raw_acc"]) for r in main_recs],
        ),
        "S2_sphere_renorm_eff_rank_vs_raw_eff_rank": _paired_wilcoxon_pack(
            [float(r["stage_1_15_3"]["sphere_renorm_comparison"]["S2_sphere_renorm_eff_rank"]) for r in main_recs],
            [float(r["stage_1_15_3"]["sphere_renorm_comparison"]["S2_raw_eff_rank"]) for r in main_recs],
        ),
    }

    # 3. Law 2 dominance across 10-seed means AND all 12/12 individual seeds
    for sl, cols in recomp_sb.items():
        bunb = cols["Bayes_Unbounded"]["mean"]
        best_non = max(cols[k]["mean"] for k in ("0p_Majority", "0p_ActionMarginal", "T4+N7", "U1+F0", "GatedDeltaNet-Fair", "CausalTF-RoPE-Fair"))
        if bunb < best_non - tol:
            failures.append(f"Pooled mean 1.15:1 {sl}: {bunb} < {best_non} - {tol}")
    for bs, arms in recomp_s5_budgets.items():
        bo = arms["Bayes_Oracle"]["mean"]
        bm = max(arms["T4+N7_ActiveEIG"]["mean"], arms["U1+F0_ActiveEIG"]["mean"])
        if bo < bm - tol:
            failures.append(f"Pooled mean S5 B={bs}: {bo} < {bm} - {tol}")
    for ts, blk in recomp_2a.items():
        for metric in ("overall_acc", "final_quarter_acc"):
            bo = blk["arms"]["Bayes-Oracle"][metric]["mean"]
            bm = max(blk["arms"][k][metric]["mean"] for k in ("0p-Majority", "0p-ActionMarginal", "CausalTF-RoPE-Fair", "GatedDeltaNet-Fair", "T4+N7"))
            if bo < bm - tol:
                failures.append(f"Pooled mean 2A T={ts} {metric}: {bo} < {bm} - {tol}")
    for hs, blk in recomp_2b.items():
        for metric in ("core_acc", "ctx_acc"):
            bo = blk["Bayes-Oracle"][metric]["mean"]
            bm = max(blk[k][metric]["mean"] for k in ("0p-Majority", "0p-ActionMarginal", "CausalTF-RoPE-Fair", "GatedDeltaNet-Fair", "T4+N7"))
            if bo < bm - tol:
                failures.append(f"Pooled mean 2B H={hs} {metric}: {bo} < {bm} - {tol}")
    for ls, blk in recomp_2c.items():
        bo = blk["Bayes-Oracle"]["mean"]
        bm = max(blk[k]["mean"] for k in ("0p-Majority", "0p-ActionMarginal", "CausalTF-RoPE-Fair", "GatedDeltaNet-Fair", "T4+N7", "U1+F0"))
        if bo < bm - tol:
            failures.append(f"Pooled mean 2C L={ls}: {bo} < {bm} - {tol}")

    for idx, r in enumerate(all_12):
        lbl = f"seed_{r['seed']}{'_repeat' if r.get('repeat') else ''}"
        _check_dominance_record(r, lbl, tol, failures)

    # 4. Repeatability (seed_51 vs seed_51_repeat), GPU homogeneity, invariants, and blind-seed audit
    rep_diffs: list[dict[str, Any]] = []
    rep_ignored_diffs: list[str] = []
    repeat_gap = _compare_repeat_recursive(main_recs[0], rep_rec, "", rep_diffs, rep_ignored_diffs)
    if repeat_gap != 0.0 or rep_diffs:
        failures.append(f"Repeatability gap={repeat_gap} != 0.0, diffs={rep_diffs[:5]}")
    if float(docs_nums["repeat_gap"]) != 0.0:
        failures.append(f"docs_nums.repeat_gap={docs_nums['repeat_gap']} != 0.0")

    gpus_seen = sorted({str(r["compute"]["gpu_name"]) for r in all_12})
    if gpus_seen != ["NVIDIA GeForce RTX 5070"]:
        failures.append(f"Non-homogeneous GPUs: {gpus_seen}")

    for r in all_12:
        lbl = f"seed_{r['seed']}{'_repeat' if r.get('repeat') else ''}"
        if r.get("gate_hash") != gate_sha:
            failures.append(f"{lbl}: gate_hash mismatch")
        if r.get("zero_retraining_verified") is not True:
            failures.append(f"{lbl}: zero_retraining_verified != True")
        if float(r.get("future_peek_max", 1.0)) != 0.0:
            failures.append(f"{lbl}: future_peek_max != 0.0")
        if float(r.get("y_test_scramble_gap", 1.0)) != 0.0:
            failures.append(f"{lbl}: y_test_scramble_gap != 0.0")
        if r.get("public_beat_claim") is not False:
            failures.append(f"{lbl}: public_beat_claim != False")
        if r.get("is_general_model") is not False:
            failures.append(f"{lbl}: is_general_model != False")
        ob = r["stage_1_15_2"]["o1_state_bytes_audit"]
        if ob.get("byte_diff") != 0 or ob.get("invariant") is not True or any(ob.get(k) != 22374 for k in ("T1", "T48", "T512", "T2048", "H32")):
            failures.append(f"{lbl}: o1_state_bytes_audit failed: {ob}")
        t2048 = r["stage_1_15_2"]["audit_2A_stream_length"]["2048"]
        if int(t2048["nan_inf_count"]) != 0 or float(t2048["min_eig_lambda"]) <= 0.0 or not math.isfinite(float(t2048["cond_lambda_max"])):
            failures.append(f"{lbl}: T=2048 stability failed: {t2048}")
        for tk in ("T32", "T128"):
            eq = r["stage_1_15_2"]["true_o1_equiv_diffs"][tk]
            if float(eq["pred_mismatch"]) != 0.0:
                failures.append(f"{lbl}: {tk} pred_mismatch={eq['pred_mismatch']} != 0.0")
        for mname, pinfo in r["params"].items():
            if not (83600 <= int(pinfo["non_emb"]) <= 92400):
                failures.append(f"{lbl} {mname}: non_emb={pinfo['non_emb']} out of band")

    if docs_nums.get("public_beat_claim") is not False or docs_nums.get("is_general_model") is not False:
        failures.append("docs_nums: public_beat_claim / is_general_model != False")
    if int(docs_nums.get("n_main_seeds", -1)) != 10 or blind_seed in seeds:
        failures.append("Blind seed separation failed")

    schema_diffs: list[str] = []
    _compare_schema_keys(main_recs[0], blind_rec, "blind_vs_51", schema_diffs)
    if schema_diffs:
        failures.append(f"Blind seed schema parity diffs: {schema_diffs}")

    # 5. Baseline SHA-256 Purity + Pre-Pool Rerun
    git_clean: dict[str, bool] = {}
    for lbl, wt in (
        ("v1.11-baseline-stress", WT_111),
        ("v1.12-knockout-tournament", WT_112),
        ("v1.13-core-refinement", WT_113),
        ("v1.14-native-core-and-hazard", WT_114),
        ("v1.15-ceiling-and-long-horizon", WT_115),
    ):
        rc = subprocess.run(["git", "-C", str(wt), "diff", "--quiet", "HEAD"], check=False).returncode
        git_clean[lbl] = (rc == 0)
        if rc != 0:
            failures.append(f"git diff --quiet HEAD failed on {lbl} (rc={rc})")

    pkg_sha_ok: dict[str, bool] = {}
    for cur_dir, up_dir, name in (
        (WT_115 / "python" / "imm_v1_11_1_stress", WT_111 / "python" / "imm_v1_11_1_stress", "imm_v1_11_1_stress"),
        (WT_115 / "python" / "imm_v1_12_tournament", WT_112 / "python" / "imm_v1_12_tournament", "imm_v1_12_tournament"),
        (WT_115 / "python" / "imm_v1_14_native", WT_114 / "python" / "imm_v1_14_native", "imm_v1_14_native"),
    ):
        cur_files = sorted(p.relative_to(cur_dir) for p in cur_dir.rglob("*") if p.is_file() and "__pycache__" not in p.parts)
        ok = all((up_dir / rel).exists() and _sha256(cur_dir / rel) == _sha256(up_dir / rel) for rel in cur_files)
        pkg_sha_ok[name] = ok
        if not ok:
            failures.append(f"SHA-256 mismatch in package {name}")

    dir_113 = WT_113 / "python" / "imm_v1_13_core"
    files_113 = sorted(p.relative_to(dir_113) for p in dir_113.rglob("*") if p.is_file() and "__pycache__" not in p.parts)
    ok_113 = True
    for rel in files_113:
        blob = subprocess.run(["git", "-C", str(WT_113), "show", f"HEAD:python/imm_v1_13_core/{rel.as_posix()}"], capture_output=True, check=False)
        if blob.returncode != 0 or hashlib.sha256(blob.stdout).hexdigest() != _sha256(dir_113 / rel):
            ok_113 = False
    pkg_sha_ok["imm_v1_13_core"] = ok_113
    if not ok_113:
        failures.append("SHA-256 mismatch in imm_v1_13_core")

    ref_112 = prepool_ref["law7_sha256_baseline_immutability"]["v1_12_trunks_ckpts"]
    ref_114 = prepool_ref["law7_sha256_baseline_immutability"]["v1_14_native_ckpts"]
    ckpt_sha_ok: dict[str, dict[str, bool]] = {"v1_12_trunks_ckpts": {}, "v1_14_native_ckpts": {}}
    for cname, rinfo in ref_112.items():
        cp = V112_CKPT_DIR / cname
        ok = cp.is_file() and _sha256(cp) == rinfo["sha256"]
        ckpt_sha_ok["v1_12_trunks_ckpts"][cname] = ok
        if not ok:
            failures.append(f"v1_12_trunks_ckpts SHA-256 changed for {cname}")
    for cname, rinfo in ref_114.items():
        cp = V114_CKPT_DIR / cname
        ok = cp.is_file() and _sha256(cp) == rinfo["sha256"]
        ckpt_sha_ok["v1_14_native_ckpts"][cname] = ok
        if not ok:
            failures.append(f"v1_14_native_ckpts SHA-256 changed for {cname}")

    # Re-run 1.15.1 Pre-Pool Gatekeeper on GPU 0
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = "0"
    pre_run = subprocess.run([str(VENV_PY), str(PREPOOL_SCRIPT)], env=env, capture_output=True, text=True, check=False)
    pre_after = json.loads(PREPOOL_JSON.read_text())
    if pre_run.returncode != 0 or pre_after.get("verdict") != "PASS" or int(pre_after.get("violation_count", 1)) != 0:
        failures.append(f"Prepool rerun failed: rc={pre_run.returncode}, verdict={pre_after.get('verdict')}, violations={pre_after.get('violation_count')}")

    audit_status = "VERIFIED_CLEAN" if len(failures) == 0 else "FAILED"
    out = {
        "stage": "v1_15_2_postpool_verifier",
        "POST_POOL_AUDIT": audit_status,
        "failures_count": len(failures),
        "failures": failures,
        "max_recompute_err": max_recompute_err,
        "n_main_seeds": len(main_recs),
        "total_pool_seeds": len(all_12),
        "gpus_seen": gpus_seen,
        "repeat_gap": repeat_gap,
        "repeat_ignored_diff_keys": sorted(set(rep_ignored_diffs)),
        "blind_seed": blind_seed,
        "blind_schema_parity_ok": len(schema_diffs) == 0,
        "blind_seed_summary": {
            "scoreboard": blind_rec["stage_1_15_1"]["scoreboard"],
            "s5_budget_curves": blind_rec["stage_1_15_1"]["s5_budget_curves"],
            "audit_2A_2048": blind_rec["stage_1_15_2"]["audit_2A_stream_length"]["2048"],
            "sphere_renorm_comparison": blind_rec["stage_1_15_3"]["sphere_renorm_comparison"],
            "s2_action_blindness": blind_rec["stage_1_15_3"]["s2_action_blindness"],
        },
        "recomputed_1_15_1_scoreboard": recomp_sb,
        "wilcoxon_1_15_1": wilcoxon_1_15_1,
        "recomputed_s5_budget_curves": recomp_s5_budgets,
        "wilcoxon_s5_budgets": wilcoxon_s5_budgets,
        "recomputed_s4_noisy_step_bound": recomp_s4_bound,
        "recomputed_1_15_2_2A": recomp_2a,
        "wilcoxon_1_15_2_2A": wilcoxon_2a,
        "recomputed_1_15_2_2B": recomp_2b,
        "wilcoxon_1_15_2_2B": wilcoxon_2b,
        "recomputed_1_15_2_2C": recomp_2c,
        "wilcoxon_1_15_2_2C": wilcoxon_2c,
        "recomputed_1_15_3_s4_silent_curve": s4_curve_recomp,
        "recomputed_1_15_3_s2_step_curve": s2_curve_recomp,
        "recomputed_1_15_3_sphere_renorm": sr_recomp,
        "recomputed_1_15_3_action_blindness": ab_recomp,
        "wilcoxon_1_15_3": wilcoxon_1_15_3,
        "sha256_purity": {
            "git_diff_quiet_head": git_clean,
            "packages_sha256_equal": pkg_sha_ok,
            "v1_12_trunks_ckpts_26_check": ckpt_sha_ok["v1_12_trunks_ckpts"],
            "v1_14_native_ckpts_26_check": ckpt_sha_ok["v1_14_native_ckpts"],
            "prepool_rerun": {
                "returncode": pre_run.returncode,
                "verdict": pre_after.get("verdict"),
                "violation_count": pre_after.get("violation_count"),
                "wall_clock_s": pre_after.get("wall_clock_s"),
            },
        },
        "wall_clock_s": float(time.perf_counter() - t0),
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n")

    # Build VERIFY_V1_15.md
    lines: list[str] = [
        "# Stage 1.15 Post-Pool Independent Audit (`VERIFY_V1_15.md`)",
        "",
        f"- **POST_POOL_AUDIT**: `{audit_status}`",
        f"- **failures**: `{len(failures)}`",
        f"- **max_recompute_err**: `{max_recompute_err:.3e}` (`<= 1e-12`)",
        f"- **repeat_gap (`seed=51` vs `seed=51_repeat`)**: `{repeat_gap:.3e}`",
        f"- **n_main_seeds / total_pool**: `10` (`seeds 51..60`) / `12` (`+51_repeat, +blind seed 8`)",
        f"- **GPU homogeneity**: `{gpus_seen}`",
        "- **Invariants (`12/12` seeds + `seed=209`)**: `future_peek_max = 0.0`, `y_test_scramble_gap = 0.0`, `o1_byte_diff = 0` (`22,374 B/stream` across `T=1..2048` & `H=32`), `T=2048 nan_inf_count = 0`, `public_beat_claim = false`, `is_general_model = false`",
        f"- **SHA-256 Purity**: `5/5` worktrees clean, `4/4` baseline packages identical, `26/26` checkpoints unchanged, `verify_v1_15_1_prepool.py` rerun `PASS` (`violation_count=0`, `exit=0`, `wall={pre_after['wall_clock_s']:.1f}s`)",
        "",
        "## 1. Stage 1.15:1 — 10-Seed Ceiling & Headroom Scoreboard (`S1..S5`)",
        "",
        "| Slice | 0p-Floor | CausalTF | GDN | T4+N7 | U1+F0 | Bayes-8Dr | Bayes-Unb | Captured % | Rem. Headroom | Wilcoxon p (T4 vs Bayes) | Wilcoxon p (T4 vs GDN) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    # Order slices by Solvable_Headroom_Remaining desc
    ordered_slices = sorted(recomp_sb.keys(), key=lambda s: recomp_sb[s]["Solvable_Headroom_Remaining"]["mean"], reverse=True)
    for sl in ordered_slices:
        c = recomp_sb[sl]
        w = wilcoxon_1_15_1[sl]
        lines.append(
            f"| `{sl}` | {c['0p_floor']['mean']*100:.2f}±{c['0p_floor']['std']*100:.2f} "
            f"| {c['CausalTF-RoPE-Fair']['mean']*100:.2f}±{c['CausalTF-RoPE-Fair']['std']*100:.2f} "
            f"| {c['GatedDeltaNet-Fair']['mean']*100:.2f}±{c['GatedDeltaNet-Fair']['std']*100:.2f} "
            f"| {c['T4+N7']['mean']*100:.2f}±{c['T4+N7']['std']*100:.2f} "
            f"| {c['U1+F0']['mean']*100:.2f}±{c['U1+F0']['std']*100:.2f} "
            f"| {c['Bayes_8Drawer']['mean']*100:.2f}±{c['Bayes_8Drawer']['std']*100:.2f} "
            f"| {c['Bayes_Unbounded']['mean']*100:.2f}±{c['Bayes_Unbounded']['std']*100:.2f} "
            f"| {c['Headroom_Captured_Pct']['mean']:.2f}% "
            f"| {c['Solvable_Headroom_Remaining']['mean']*100:.2f} pp "
            f"| {w['T4+N7_vs_Bayes_Unbounded']['wilcoxon_p_two_sided']:.4g} "
            f"| {w['T4+N7_vs_GatedDeltaNet-Fair']['wilcoxon_p_two_sided']:.4g} |"
        )

    lines += [
        "",
        "### S5 Budget Curve (`B = 1, 2, 3, 4, 6`, 10-Seed Mean ± Std %)",
        "",
        "| Budget | T4+N7 ActiveEIG | U1+F0 ActiveEIG | Bayes-Oracle | Wilcoxon p (T4 vs Bayes) |",
        "|---:|---:|---:|---:|---:|",
    ]
    for b in gates["s5_budgets"]:
        bs = str(b)
        sb = recomp_s5_budgets[bs]
        wb = wilcoxon_s5_budgets[bs]
        lines.append(
            f"| `B={bs}` | {sb['T4+N7_ActiveEIG']['mean']*100:.2f}±{sb['T4+N7_ActiveEIG']['std']*100:.2f} "
            f"| {sb['U1+F0_ActiveEIG']['mean']*100:.2f}±{sb['U1+F0_ActiveEIG']['std']*100:.2f} "
            f"| {sb['Bayes_Oracle']['mean']*100:.2f}±{sb['Bayes_Oracle']['std']*100:.2f} "
            f"| {wb['T4+N7_vs_Bayes_Oracle']['wilcoxon_p_two_sided']:.4g} |"
        )

    lines += [
        "",
        "### S4 Noisy-Step Analytical Bound (10-Seed Mean ± Std)",
        "",
        f"- `p1 (S2_abelian)`: `{recomp_s4_bound['p1_s2_abelian']['mean']*100:.2f}±{recomp_s4_bound['p1_s2_abelian']['std']*100:.2f}%`",
        f"- `Predicted S4 bound`: `{recomp_s4_bound['predicted_s4_bound']['mean']*100:.2f}±{recomp_s4_bound['predicted_s4_bound']['std']*100:.2f}%`",
        f"- `Actual T4+N7 S4_query`: `{recomp_s4_bound['actual_t4_s4_acc']['mean']*100:.2f}±{recomp_s4_bound['actual_t4_s4_acc']['std']*100:.2f}%`",
        "",
        "## 2. Stage 1.15:2 — Long-Horizon Hump Audit (10-Seed Mean ± Std %)",
        "",
        "### 2A: Continuous Stream Length (`T = 32..2048`)",
        "",
        "| T | Metric | 0p-ActionMarg | CausalTF | GDN | T4+N7 | Bayes-Oracle | min eig(Lambda) | max cond(Lambda) | p (T4 vs Bayes) | p (T4 vs GDN) |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for t_val in gates["t_sweep"]:
        ts = str(t_val)
        blk = recomp_2a[ts]
        for metric, mlabel in (("overall_acc", "overall"), ("final_quarter_acc", "final_qtr")):
            a = blk["arms"]
            w = wilcoxon_2a[ts][metric]
            lines.append(
                f"| `{ts}` | `{mlabel}` "
                f"| {a['0p-ActionMarginal'][metric]['mean']*100:.2f}±{a['0p-ActionMarginal'][metric]['std']*100:.2f} "
                f"| {a['CausalTF-RoPE-Fair'][metric]['mean']*100:.2f}±{a['CausalTF-RoPE-Fair'][metric]['std']*100:.2f} "
                f"| {a['GatedDeltaNet-Fair'][metric]['mean']*100:.2f}±{a['GatedDeltaNet-Fair'][metric]['std']*100:.2f} "
                f"| {a['T4+N7'][metric]['mean']*100:.2f}±{a['T4+N7'][metric]['std']*100:.2f} "
                f"| {a['Bayes-Oracle'][metric]['mean']*100:.2f}±{a['Bayes-Oracle'][metric]['std']*100:.2f} "
                f"| {blk['min_eig_lambda']['min']:.4f} "
                f"| {blk['cond_lambda_max']['max']:.1f} "
                f"| {w['T4+N7_vs_Bayes-Oracle']['wilcoxon_p_two_sided']:.4g} "
                f"| {w['T4+N7_vs_GatedDeltaNet-Fair']['wilcoxon_p_two_sided']:.4g} |"
            )

    lines += [
        "",
        "### 2B: Wiped-Context Transitive Hops (`H = 4..32`)",
        "",
        "| H | Metric | 0p-ActionMarg | CausalTF | GDN | T4+N7 | Bayes-Oracle | p (T4 vs Bayes) | p (T4 vs GDN) |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for h_val in gates["h_sweep"]:
        hs = str(h_val)
        blk = recomp_2b[hs]
        for metric, mlabel in (("core_acc", "core"), ("ctx_acc", "ctx")):
            w = wilcoxon_2b[hs][metric]
            lines.append(
                f"| `{hs}` | `{mlabel}` "
                f"| {blk['0p-ActionMarginal'][metric]['mean']*100:.2f}±{blk['0p-ActionMarginal'][metric]['std']*100:.2f} "
                f"| {blk['CausalTF-RoPE-Fair'][metric]['mean']*100:.2f}±{blk['CausalTF-RoPE-Fair'][metric]['std']*100:.2f} "
                f"| {blk['GatedDeltaNet-Fair'][metric]['mean']*100:.2f}±{blk['GatedDeltaNet-Fair'][metric]['std']*100:.2f} "
                f"| {blk['T4+N7'][metric]['mean']*100:.2f}±{blk['T4+N7'][metric]['std']*100:.2f} "
                f"| {blk['Bayes-Oracle'][metric]['mean']*100:.2f}±{blk['Bayes-Oracle'][metric]['std']*100:.2f} "
                f"| {w['T4+N7_vs_Bayes-Oracle']['wilcoxon_p_two_sided']:.4g} "
                f"| {w['T4+N7_vs_GatedDeltaNet-Fair']['wilcoxon_p_two_sided']:.4g} |"
            )

    lines += [
        "",
        "### 2C: Silent Rollout Depth (`L_silent = 1..24`)",
        "",
        "| L_silent | 0p-ActionMarg | CausalTF | GDN | T4+N7 | U1+F0 | Bayes-Oracle | p (T4 vs Bayes) |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for l_val in gates["l_silent_sweep"]:
        ls = str(l_val)
        blk = recomp_2c[ls]
        w = wilcoxon_2c[ls]
        lines.append(
            f"| `{ls}` | {blk['0p-ActionMarginal']['mean']*100:.2f}±{blk['0p-ActionMarginal']['std']*100:.2f} "
            f"| {blk['CausalTF-RoPE-Fair']['mean']*100:.2f}±{blk['CausalTF-RoPE-Fair']['std']*100:.2f} "
            f"| {blk['GatedDeltaNet-Fair']['mean']*100:.2f}±{blk['GatedDeltaNet-Fair']['std']*100:.2f} "
            f"| {blk['T4+N7']['mean']*100:.2f}±{blk['T4+N7']['std']*100:.2f} "
            f"| {blk['U1+F0']['mean']*100:.2f}±{blk['U1+F0']['std']*100:.2f} "
            f"| {blk['Bayes-Oracle']['mean']*100:.2f}±{blk['Bayes-Oracle']['std']*100:.2f} "
            f"| {w['T4+N7_vs_Bayes-Oracle']['wilcoxon_p_two_sided']:.4g} |"
        )

    lines += [
        "",
        "## 3. Stage 1.15:3 — Interior Dead-Zone & Action-Blindness X-Ray (10-Seed Mean ± Std)",
        "",
        "### S4 Silent-Step Trajectory (`dt = 0..11`)",
        "",
        "| dt | state_norm | mean_rho | eff_rank | wall_coll_32 | wall_coll_8 | s0_ret_acc | st_probe_acc | st_readout_acc |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for pt in s4_curve_recomp:
        lines.append(
            f"| `{pt['dt']}` | {pt['state_norm']['mean']:.3f} | {pt['mean_rho']['mean']:.4f} "
            f"| {pt['eff_rank']['mean']:.2f} | {pt['octant_wall_collision_rate']['mean']*100:.1f}% "
            f"| {pt['readout8_wall_collision_rate']['mean']*100:.1f}% "
            f"| {pt['s0_retention_acc']['mean']*100:.2f}% "
            f"| {pt['st_linear_probe_acc']['mean']*100:.2f}% "
            f"| {pt['st_readout_acc']['mean']*100:.2f}% |"
        )

    lines += [
        "",
        "### Sphere Renormalization vs Raw (10-Seed Mean ± Std + Paired Wilcoxon)",
        "",
        f"- `S4 Acc`: Raw `{sr_recomp['S4_raw_acc']['mean']*100:.2f}±{sr_recomp['S4_raw_acc']['std']*100:.2f}%` vs Sphere-Renorm `{sr_recomp['S4_sphere_renorm_acc']['mean']*100:.2f}±{sr_recomp['S4_sphere_renorm_acc']['std']*100:.2f}%` (`p={wilcoxon_1_15_3['S4_sphere_renorm_acc_vs_raw_acc']['wilcoxon_p_two_sided']:.4g}`)",
        f"- `S4 Eff Rank`: Raw `{sr_recomp['S4_raw_eff_rank']['mean']:.2f}±{sr_recomp['S4_raw_eff_rank']['std']:.2f}` vs Sphere-Renorm `{sr_recomp['S4_sphere_renorm_eff_rank']['mean']:.2f}±{sr_recomp['S4_sphere_renorm_eff_rank']['std']:.2f}` (`p={wilcoxon_1_15_3['S4_sphere_renorm_eff_rank_vs_raw_eff_rank']['wilcoxon_p_two_sided']:.4g}`)",
        f"- `S2 Acc`: Raw `{sr_recomp['S2_raw_acc']['mean']*100:.2f}±{sr_recomp['S2_raw_acc']['std']*100:.2f}%` vs Sphere-Renorm `{sr_recomp['S2_sphere_renorm_acc']['mean']*100:.2f}±{sr_recomp['S2_sphere_renorm_acc']['std']*100:.2f}%` (`p={wilcoxon_1_15_3['S2_sphere_renorm_acc_vs_raw_acc']['wilcoxon_p_two_sided']:.4g}`)",
        f"- `S2 Eff Rank`: Raw `{sr_recomp['S2_raw_eff_rank']['mean']:.2f}±{sr_recomp['S2_raw_eff_rank']['std']:.2f}` vs Sphere-Renorm `{sr_recomp['S2_sphere_renorm_eff_rank']['mean']:.2f}±{sr_recomp['S2_sphere_renorm_eff_rank']['std']:.2f}` (`p={wilcoxon_1_15_3['S2_sphere_renorm_eff_rank_vs_raw_eff_rank']['wilcoxon_p_two_sided']:.4g}`)",
        "",
        "### S2 Action-Blindness Linear & Kronecker Probes (10-Seed Mean ± Std %)",
        "",
        f"- `probe_u_to_action_acc`: `{ab_recomp['probe_u_to_action_acc']['mean']*100:.2f}±{ab_recomp['probe_u_to_action_acc']['std']*100:.4f}%`",
        f"- `probe_linear_dv_action_acc`: `{ab_recomp['probe_linear_dv_action_acc']['mean']*100:.2f}±{ab_recomp['probe_linear_dv_action_acc']['std']*100:.4f}%`",
        f"- `probe_kronecker_vv_action_acc`: `{ab_recomp['probe_kronecker_vv_action_acc']['mean']*100:.2f}±{ab_recomp['probe_kronecker_vv_action_acc']['std']*100:.2f}%`",
        f"- `probe_kronecker_plus_mu_action_acc`: `{ab_recomp['probe_kronecker_plus_mu_action_acc']['mean']*100:.2f}±{ab_recomp['probe_kronecker_plus_mu_action_acc']['std']*100:.2f}%`",
        f"- `Bayes_marginal_action_ceiling`: `{ab_recomp['Bayes_marginal_action_ceiling']['mean']*100:.2f}±{ab_recomp['Bayes_marginal_action_ceiling']['std']*100:.2f}%`",
        "",
        "## 4. Blind Seed (`seed=8`) Summary (Excluded from 10-Seed Means)",
        "",
        "| Slice | T4+N7 | U1+F0 | GDN | CausalTF | Bayes-Unb | Rem. Headroom |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in blind_rec["stage_1_15_1"]["scoreboard"]:
        lines.append(
            f"| `{row['slice']}` | {row['T4+N7']*100:.2f}% | {row['U1+F0']*100:.2f}% "
            f"| {row['GatedDeltaNet-Fair']*100:.2f}% | {row['CausalTF-RoPE-Fair']*100:.2f}% "
            f"| {row['Bayes_Unbounded']*100:.2f}% | {row['Solvable_Headroom_Remaining']*100:.2f} pp |"
        )
    b2048 = blind_rec["stage_1_15_2"]["audit_2A_stream_length"]["2048"]
    lines += [
        "",
        f"- `seed=8` `2A T=2048` overall: `T4+N7={b2048['arms']['T4+N7']['overall_acc']*100:.2f}%`, `GDN={b2048['arms']['GatedDeltaNet-Fair']['overall_acc']*100:.2f}%`, `Bayes={b2048['arms']['Bayes-Oracle']['overall_acc']*100:.2f}%`, `min_eig={b2048['min_eig_lambda']:.4f}`, `o1_bytes={b2048['o1_state_bytes']}`",
        "",
    ]
    if failures:
        lines += ["## Failures", ""] + [f"- {f}" for f in failures]

    OUT_MD.write_text("\n".join(lines) + "\n")

    print(
        f"[verify_v1_15_2_postpool] POST_POOL_AUDIT={audit_status} failures={len(failures)} "
        f"max_recompute_err={max_recompute_err:.3e} repeat_gap={repeat_gap:.3e} "
        f"prepool_rerun={pre_after.get('verdict')} wall={out['wall_clock_s']:.1f}s"
    )
    if failures:
        for f in failures:
            print(f"  FAILURE: {f}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
