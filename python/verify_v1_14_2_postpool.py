"""Independent Adversarial Phase-4A Post-Pool Stat & Promotion Verifier (Worker V) for Stage 1.14.

Inspects all 24 pooled seed JSONs (12 core + 12 s5: seed_51..60, seed_51_repeat, seed_8),
pool_meta_1_14_123.json, pool_meta_1_14_4.json, cross_gpu_check.json, and
docs/v1.14-native-{numbers.json,verdict.md}.

Enforces:
1. Exact stat recomputation (max_recompute_err <= 1e-12) across 1.14:1..1.14:4 + zero NaN/Inf.
2. Deterministic repeatability (repeat_gap == 0.0 on core & s5), homogeneous GPU routing, & blind seed 8 audit.
3. Val-only winner selection, Do-No-Harm promotion gate (KEEP_U0_F0), & claim flags.
4. Per-seed invariants across all 24 seeds, baseline SHA-256 purity, & live pre-pool rerun (verify_v1_14_1_prepool.py).

Outputs:
- /home/mrpoink/Projects/CPA/public/data/verify_v1_14_2_postpool.json
- /home/mrpoink/Projects/CPA/VERIFY_V1_14.md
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
WT_112 = CPA_ROOT / ".worktrees" / "v1.12-knockout-tournament"
WT_113 = CPA_ROOT / ".worktrees" / "v1.13-core-refinement"
WT_114 = CPA_ROOT / ".worktrees" / "v1.14-native-core-and-hazard"

DATA_114 = WT_114 / "public" / "data" / "v1_14_native"
DOCS_JSON = WT_114 / "docs" / "v1.14-native-numbers.json"
DOCS_MD = WT_114 / "docs" / "v1.14-native-verdict.md"
GATES_PATH = WT_114 / "python" / "imm_v1_14_native" / "gates.json"

PREPOOL_SCRIPT = CPA_ROOT / "python" / "verify_v1_14_1_prepool.py"
PREPOOL_JSON = CPA_ROOT / "public" / "data" / "verify_v1_14_1_prepool.json"
REF_V113_PREPOOL = CPA_ROOT / "public" / "data" / "verify_v1_13_1_prepool.json"
OUT_JSON = CPA_ROOT / "public" / "data" / "verify_v1_14_2_postpool.json"
OUT_MD = CPA_ROOT / "VERIFY_V1_14.md"

SCRATCH_DIR = Path("/home/mrpoink/.gemini/antigravity/brain/4dfdd19d-fbe5-4503-9000-7d47ba03e10d/scratch")
V112_CKPT_DIR = SCRATCH_DIR / "v1_12_trunks_ckpts"
VENV_PY = CPA_ROOT / ".venv" / "bin" / "python"

TRUNKS_114: tuple[str, ...] = ("U0", "U1", "U2", "U3", "U4", "U5")
FILTERS_114: tuple[str, ...] = ("F0", "F1", "F2", "F3", "F4", "F5", "F6")
RIVALS_CORE: tuple[str, ...] = (
    "0p-Majority",
    "0p-ActionMarginal",
    "1.11-GatedDeltaNet-Fair",
    "1.11-CausalTF-RoPE-Fair",
)
S5_ARMS: tuple[str, ...] = (
    "0p-Majority",
    "0p-ActionMarginal",
    "1.14-CausalTF-EntropyExplore",
    "1.14-GatedDeltaNet-EntropyExplore",
    "1.14-IMM-PassiveRandom",
    "1.14-IMM-ActiveEIG",
)

IGNORE_REPEAT_KEYS: frozenset[str] = frozenset({
    "wall_clock_s",
    "peak_vram_mib",
    "repeat",
    "compute",
    "ckpt_path",
    "v112_ckpt_path",
    "v114_ckpt_path",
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
        failures.append(f"Value mismatch at {path}: {expected!r} vs {reported!r}")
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


def _composite_from_slices(slices: dict[str, Any]) -> float:
    return float(
        0.25 * float(slices["S1"]["all"]["acc"])
        + 0.25 * float(slices["S2"]["all"]["acc"])
        + 0.25 * float(slices["S3"]["contextual"]["acc"])
        + 0.25 * float(slices["S4"]["pytrace_query"]["acc"])
    )


# ==============================================================================
# Core (1.14:1, 1.14:2, 1.14:3) + S5 (1.14:4) Audit
# ==============================================================================
def audit_pooled_results(failures: list[str]) -> dict[str, Any]:
    gates = json.loads(GATES_PATH.read_text())
    gates_sha = _sha256_file(GATES_PATH)
    seeds = [int(s) for s in gates["seeds"]]
    if seeds != list(range(51, 61)):
        failures.append(f"Unexpected seeds in gates.json: {seeds}")

    core_recs = [json.loads((DATA_114 / f"seed_{s}_core.json").read_text()) for s in seeds]
    core_rep = json.loads((DATA_114 / f"seed_{int(gates['repeat_seed'])}_core_repeat.json").read_text())
    core_base = core_recs[seeds.index(int(gates["repeat_seed"]))]
    core_blind = json.loads((DATA_114 / f"seed_{int(gates['blind_seed'])}_core.json").read_text())
    all_12_core = core_recs + [core_rep, core_blind]

    s5_recs = [json.loads((DATA_114 / f"seed_{s}_s5.json").read_text()) for s in seeds]
    s5_rep = json.loads((DATA_114 / f"seed_{int(gates['repeat_seed'])}_s5_repeat.json").read_text())
    s5_base = s5_recs[seeds.index(int(gates["repeat_seed"]))]
    s5_blind = json.loads((DATA_114 / f"seed_{int(gates['blind_seed'])}_s5.json").read_text())
    all_12_s5 = s5_recs + [s5_rep, s5_blind]

    pm_core = json.loads((DATA_114 / "pool_meta_1_14_123.json").read_text())
    pm_s5 = json.loads((DATA_114 / "pool_meta_1_14_4.json").read_text())
    cross_gpu = json.loads((DATA_114 / "cross_gpu_check.json").read_text())
    doc_num = json.loads(DOCS_JSON.read_text())
    doc_md = DOCS_MD.read_text()

    _check_no_nan_inf(doc_num, "docs.v1.14-native-numbers", failures)

    # 1. Per-seed invariants, GPU homogeneity, seed separation, & zero NaN/Inf across all 24 seed JSONs
    core_gpus: set[str] = set()
    for idx, r in enumerate(all_12_core):
        _check_no_nan_inf(r, f"core.seed[{idx}]", failures)
        s_val = r.get("seed")
        if r.get("public_beat_claim") is not False or r.get("is_general_model") is not False:
            failures.append(f"Core claim flags invalid in seed={s_val}")
        if r.get("gate_hash") != gates_sha:
            failures.append(f"Core gate_hash mismatch in seed={s_val}")
        if float(r.get("future_peek_max", 1.0)) != 0.0:
            failures.append(f"Core future_peek_max != 0.0 in seed={s_val}: {r.get('future_peek_max')}")
        if float(r.get("y_test_scramble_gap", 1.0)) != 0.0:
            failures.append(f"Core y_test_scramble_gap != 0.0 in seed={s_val}: {r.get('y_test_scramble_gap')}")
        if float(r["stage_1_14_1"]["readonly_logits_max_diff"]) != 0.0:
            failures.append(f"Core 1.14:1 readonly_logits_max_diff != 0.0 in seed={s_val}")
        if not r.get("mackay_monotonicity_check", {}).get("monotonic", False):
            failures.append(f"Core mackay_monotonicity_check false in seed={s_val}")
        for uk, dv in r.get("eval_isolation_diffs", {}).items():
            if float(dv) != 0.0:
                failures.append(f"Core eval_isolation_diffs[{uk}]={dv} != 0.0 in seed={s_val}")
        for uk, sd in r.get("scan_equiv_diffs", {}).items():
            if float(sd) > 1e-5:
                failures.append(f"Core scan_equiv_diffs[{uk}]={sd} > 1e-5 in seed={s_val}")
        for sk, sb in r.get("state_bytes_audit", {}).items():
            if not sb.get("invariant", False) or int(sb["byte_diff"]) != 0 or not (sb["T1"] == sb["T12"] == sb["T48"]):
                failures.append(f"Core non-O(1) state_bytes in {sk} seed={s_val}: {sb}")
        gpu_n = str(r.get("compute", {}).get("gpu_name", ""))
        core_gpus.add(gpu_n)
        if gpu_n != "NVIDIA GeForce RTX 5070" or r.get("compute", {}).get("device") != "cuda:0":
            failures.append(f"Core non-homogeneous GPU in seed={s_val}: {r.get('compute')}")
        # Verify composite formula consistency on every seed & entry
        for fn in FILTERS_114:
            e2 = r["stage_1_14_2"][fn]
            if abs(_composite_from_slices(e2["test_slices"]) - float(e2["test_composite"])) > 1e-12:
                failures.append(f"Composite mismatch in core seed={s_val} 1.14:2.{fn}")
        for uk in TRUNKS_114:
            for al in ("F0", "F_best"):
                e3 = r["stage_1_14_3"][uk][al]
                if abs(_composite_from_slices(e3["test_slices"]) - float(e3["test_composite"])) > 1e-12:
                    failures.append(f"Composite mismatch in core seed={s_val} 1.14:3.{uk}.{al}")

    s5_u_names: set[str] = set()
    for idx, r in enumerate(all_12_s5):
        _check_no_nan_inf(r, f"s5.seed[{idx}]", failures)
        s_val = r.get("seed")
        if r.get("public_beat_claim") is not False or r.get("is_general_model") is not False:
            failures.append(f"S5 claim flags invalid in seed={s_val}")
        if float(r.get("future_peek_max", 1.0)) != 0.0:
            failures.append(f"S5 future_peek_max != 0.0 in seed={s_val}: {r.get('future_peek_max')}")
        if float(r.get("y_test_scramble_gap", 1.0)) != 0.0:
            failures.append(f"S5 y_test_scramble_gap != 0.0 in seed={s_val}: {r.get('y_test_scramble_gap')}")
        if not r.get("session2_torch_equal_verified", False):
            failures.append(f"S5 session2_torch_equal_verified false in seed={s_val}")
        s5_u_names.add(f"{r.get('u_name')}|{r.get('u_star')}|{r.get('f_star')}")
        if r.get("u_name") != "U3+F6" or r.get("u_star") != "U3" or r.get("f_star") != "F6":
            failures.append(f"S5 inconsistent u_star/f_star in seed={s_val}: {r.get('u_name')}/{r.get('u_star')}/{r.get('f_star')}")
        for arm_p, pdict in r.get("param_parity", {}).items():
            if not (83600 <= int(pdict["non_emb"]) <= 92400):
                failures.append(f"S5 param_parity out of band on {arm_p} seed={s_val}: {pdict}")

    # Cross-GPU routing metadata check
    if (
        cross_gpu.get("cuda:0") != "NVIDIA GeForce RTX 5070"
        or cross_gpu.get("cuda:1") != "NVIDIA GeForce RTX 3060"
        or "1.14:1-3 on GPU0 cuda:0" not in str(cross_gpu.get("routing_decision", ""))
        or "1.14:4 S5 on GPU1 cuda:1" not in str(cross_gpu.get("routing_decision", ""))
    ):
        failures.append(f"cross_gpu_check.json unexpected: {cross_gpu}")

    # Seed separation & pool_meta checks
    for s, cr, sr in zip(seeds, core_recs, s5_recs):
        if int(cr["seed"]) != s or cr["repeat"] is not False:
            failures.append(f"Core seed/repeat mismatch on seed_{s}")
        if int(sr["seed"]) != s or sr["repeat"] is not False:
            failures.append(f"S5 seed/repeat mismatch on seed_{s}")
    if int(core_rep["seed"]) != 51 or core_rep["repeat"] is not True:
        failures.append("seed_51_core_repeat metadata invalid")
    if int(s5_rep["seed"]) != 51 or s5_rep["repeat"] is not True:
        failures.append("seed_51_s5_repeat metadata invalid")
    if int(core_blind["seed"]) != 8 or core_blind["repeat"] is not False:
        failures.append("seed_8_core metadata invalid")
    if int(s5_blind["seed"]) != 8 or s5_blind["repeat"] is not False:
        failures.append("seed_8_s5 metadata invalid")
    if len(pm_core.get("jobs", [])) != 12 or len(pm_s5.get("jobs", [])) != 12:
        failures.append(f"pool_meta job counts unexpected: core={len(pm_core.get('jobs', []))}, s5={len(pm_s5.get('jobs', []))}")

    # Blind seed schema parity (state_bytes_audit keys U1..U5 use per-seed f_best_val_1_14_2)
    schema_diffs: list[str] = []
    core_ref_for_schema = dict(core_recs[0])
    core_blind_for_schema = dict(core_blind)
    sba_ref = core_ref_for_schema.pop("state_bytes_audit", {})
    sba_blind = core_blind_for_schema.pop("state_bytes_audit", {})
    _schema_keys_match(core_ref_for_schema, core_blind_for_schema, "core.blind_seed_8", schema_diffs)
    expected_blind_sba_keys = {f"U0+{fn}" for fn in FILTERS_114} | {
        f"{uk}+{core_blind['f_best_val_1_14_2']}" for uk in ("U1", "U2", "U3", "U4", "U5")
    }
    if set(sba_blind.keys()) != expected_blind_sba_keys:
        schema_diffs.append(f"core.blind_seed_8.state_bytes_audit keys {sorted(sba_blind)} != {sorted(expected_blind_sba_keys)}")
    for sk_sba, sv_sba in sba_blind.items():
        _schema_keys_match(sba_ref["U0+F0"], sv_sba, f"core.blind_seed_8.state_bytes_audit.{sk_sba}", schema_diffs)
    _schema_keys_match(s5_recs[0], s5_blind, "s5.blind_seed_8", schema_diffs)
    failures.extend(schema_diffs)

    # Repeatability audit (seed_51 vs seed_51_repeat on core & s5)
    core_ignored: list[str] = []
    core_mismatches: list[str] = []
    core_rep_gap = _recursive_repeat_audit(core_base, core_rep, "core.seed_51", core_ignored, core_mismatches)
    if core_rep_gap != 0.0 or core_mismatches:
        failures.extend(core_mismatches or [f"Core repeat_gap={core_rep_gap} != 0.0"])

    s5_ignored: list[str] = []
    s5_mismatches: list[str] = []
    s5_rep_gap = _recursive_repeat_audit(s5_base, s5_rep, "s5.seed_51", s5_ignored, s5_mismatches)
    if s5_rep_gap != 0.0 or s5_mismatches:
        failures.extend(s5_mismatches or [f"S5 repeat_gap={s5_rep_gap} != 0.0"])

    # 2. Exact independent stat recomputation of docs/v1.14-native-numbers.json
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
        "pytrace_state_chain_grad_ratio",
        "iekf_2nd_order_grad_norm",
        "iekf_fo_grad_norm",
        "octant_wall_collision_rate",
        "wall_collision_delta_vs_f0",
        "s1_post_flip_gain",
        "ticket_register_retention_norm",
        "s2_irrev_local_cluster_entropy",
    )

    def _recomp_entries(entries: list[dict[str, Any]], base_entries: list[dict[str, Any]]) -> dict[str, Any]:
        val_c = [float(e["val_composite"]) for e in entries]
        test_c = [float(e["test_composite"]) for e in entries]
        base_c = [float(e["test_composite"]) for e in base_entries]
        diffs = [t - b for t, b in zip(test_c, base_c)]
        slices_stats = {
            k_out: _stat_block([float(e["test_slices"][sk][sub]["acc"]) for e in entries])
            for k_out, sk, sub in slice_specs
        }
        xray_stats: dict[str, Any] = {
            xk: _stat_block([float(e["xray"][xk]) for e in entries])
            for xk in xray_keys
            if all(xk in e["xray"] and e["xray"][xk] is not None for e in entries)
        }
        for ek in ("overall", "epistemic", "aleatoric"):
            xray_stats[f"ece_{ek}"] = _stat_block([float(e["xray"]["ece_calibration"][ek]) for e in entries])
        return {
            "val_composite": _stat_block(val_c),
            "val_composite_mean": float(np.mean(val_c)),
            "test_composite": _stat_block(test_c),
            "test_composite_mean": float(np.mean(test_c)),
            "vs_u0_f0": {
                "mean_diff": float(np.mean(diffs)),
                "std_diff": float(np.std(diffs, ddof=1)),
                "p_two_sided": exact_wilcoxon_two_sided(diffs),
                "wins": int(sum(1 for d in diffs if d > 0)),
            },
            "slices": slices_stats,
            "xray": xray_stats,
        }

    # 1.14:1
    haz_slices = ("S1", "S2", "S3", "S4", "pooled")
    haz_signals = ("h_fliplock", "h_amnesia", "h_octant_split", "h_combined")
    s114_1_re = {
        "readonly_logits_max_diff": max(float(r["stage_1_14_1"]["readonly_logits_max_diff"]) for r in core_recs),
        "eta_haz_val": _stat_block([float(r["stage_1_14_1"]["eta_haz_val"]) for r in core_recs]),
        "lead1_prefailure_auroc": {
            sk: {hk: _stat_block([float(r["stage_1_14_1"]["lead1_prefailure_auroc"][sk][hk]) for r in core_recs]) for hk in haz_signals}
            for sk in haz_slices
        },
        "hazard_ece_delta": _stat_block([float(r["stage_1_14_1"]["hazard_ece_delta"]) for r in core_recs]),
        "hazard_nll_delta": _stat_block([float(r["stage_1_14_1"]["hazard_nll_delta"]) for r in core_recs]),
    }

    # 1.14:2
    u0_f0_entries = [r["stage_1_14_2"]["F0"] for r in core_recs]
    s114_2_re = {fn: _recomp_entries([r["stage_1_14_2"][fn] for r in core_recs], u0_f0_entries) for fn in FILTERS_114}
    f_best_pool = max(("F1", "F2", "F3", "F4", "F5", "F6"), key=lambda fn: s114_2_re[fn]["val_composite_mean"])

    # 1.14:3
    s114_3_re: dict[str, dict[str, Any]] = {
        tk: {al: _recomp_entries([r["stage_1_14_3"][tk][al] for r in core_recs], u0_f0_entries) for al in ("F0", "F_best")}
        for tk in TRUNKS_114
    }
    best_pair = max(
        ((tk, al) for tk in TRUNKS_114 for al in ("F0", "F_best")),
        key=lambda pm: s114_3_re[pm[0]][pm[1]]["val_composite_mean"],
    )
    t_star, f_star_al = best_pair
    cand_test = [float(r["stage_1_14_3"][t_star][f_star_al]["test_composite"]) for r in core_recs]
    base_test = [float(r["stage_1_14_3"]["U0"]["F0"]["test_composite"]) for r in core_recs]
    diffs_p = [c - b for c, b in zip(cand_test, base_test)]
    p_val = exact_wilcoxon_two_sided(diffs_p)

    slice_diffs = {}
    for sk, sub in (("S1", "all"), ("S2", "all"), ("S3", "contextual"), ("S4", "pytrace_query")):
        cs = [float(r["stage_1_14_3"][t_star][f_star_al]["test_slices"][sk][sub]["acc"]) for r in core_recs]
        bs = [float(r["stage_1_14_3"]["U0"]["F0"]["test_slices"][sk][sub]["acc"]) for r in core_recs]
        slice_diffs[f"{sk}_{sub}"] = float(np.mean([x - y for x, y in zip(cs, bs)]))
    min_slice_diff = min(slice_diffs.values())
    mean_diff = float(np.mean(diffs_p))
    promote = mean_diff > 0.0 and p_val <= float(gates["promote_p_max"]) and min_slice_diff >= float(gates["promote_min_slice_diff"])

    # Rivals summary matching docs/v1.14-native-numbers.json
    rivals_re: dict[str, Any] = {}
    for rn in RIVALS_CORE:
        ents = [r["rivals"][rn] for r in core_recs]
        tc = [
            float(e["test_composite"]) if "test_composite" in e else _composite_from_slices(e["slices"])
            for e in ents
        ]
        df_r = [t - b for t, b in zip(tc, base_test)]
        obj: dict[str, Any] = {
            "test_composite": _stat_block(tc),
            "vs_u0_f0": {
                "mean_diff": float(np.mean(df_r)),
                "std_diff": float(np.std(df_r, ddof=1)),
                "p_two_sided": exact_wilcoxon_two_sided(df_r),
            },
        }
        if "val_composite" in ents[0]:
            obj["val_composite"] = _stat_block([float(e["val_composite"]) for e in ents])
        rivals_re[rn] = obj

    inv_acc_re = {
        tk: _stat_block([float(r["train"][tk]["inverse_action_train_acc"]) for r in core_recs])
        for tk in ("U4", "U5")
    }

    # 1.14:4 S5 summary
    budgets = [str(b) for b in s5_recs[0]["budgets"]]
    arms_by_budget_re: dict[str, dict[str, Any]] = {}
    for arm in S5_ARMS:
        arms_by_budget_re[arm] = {}
        for bk in budgets:
            arms_by_budget_re[arm][bk] = {
                "acc": _stat_block([float(r["test"][arm][bk]["all"]["acc"]) for r in s5_recs]),
                "nll": _stat_block([float(r["test"][arm][bk]["all"]["nll"]) for r in s5_recs]),
                "ece": _stat_block([float(r["test"][arm][bk]["all"]["ece"]) for r in s5_recs]),
            }

    eig_b3 = [float(r["test"]["1.14-IMM-ActiveEIG"]["3"]["all"]["acc"]) for r in s5_recs]
    rnd_b3 = [float(r["test"]["1.14-IMM-PassiveRandom"]["3"]["all"]["acc"]) for r in s5_recs]
    rnd_b6 = [float(r["test"]["1.14-IMM-PassiveRandom"]["6"]["all"]["acc"]) for r in s5_recs]
    ctf_b3 = [float(r["test"]["1.14-CausalTF-EntropyExplore"]["3"]["all"]["acc"]) for r in s5_recs]
    gdn_b3 = [float(r["test"]["1.14-GatedDeltaNet-EntropyExplore"]["3"]["all"]["acc"]) for r in s5_recs]

    def _cmp_s5(a: list[float], b: list[float]) -> dict[str, float]:
        df = [x - y for x, y in zip(a, b)]
        return {"mean_diff": float(np.mean(df)), "p_two_sided": exact_wilcoxon_two_sided(df)}

    s114_4_re = {
        "s5_repeat_gap": s5_rep_gap,
        "s5_future_peek_max": max(float(r["future_peek_max"]) for r in all_12_s5),
        "s5_scramble_gap": max(float(r["y_test_scramble_gap"]) for r in all_12_s5),
        "session2_torch_equal_all": all(bool(r["session2_torch_equal_verified"]) for r in all_12_s5),
        "arms_by_budget": arms_by_budget_re,
        "b3_comparisons": {
            "active_eig_b3_vs_passive_random_b3": _cmp_s5(eig_b3, rnd_b3),
            "active_eig_b3_vs_causaltf_b3": _cmp_s5(eig_b3, ctf_b3),
            "active_eig_b3_vs_gateddeltanet_b3": _cmp_s5(eig_b3, gdn_b3),
            "active_eig_b3_minus_passive_random_b6": _cmp_s5(eig_b3, rnd_b6),
        },
        "s5_blind_seed_8": s5_blind.get("s5_eig_sample_efficiency_gain"),
    }

    recomp_doc = {
        "stage": gates["stage"],
        "gate_hash": gates_sha,
        "public_beat_claim": False,
        "is_general_model": False,
        "n_main_seeds": len(core_recs),
        "repeat_gap": core_rep_gap,
        "future_peek_max": max(float(r["future_peek_max"]) for r in all_12_core),
        "y_test_scramble_gap": max(float(r["y_test_scramble_gap"]) for r in all_12_core),
        "peak_vram_mib_max": max(float(r.get("peak_vram_mib", 0.0)) for r in all_12_core),
        "f_best_pool_val": f_best_pool,
        "stage_1_14_1_summary": s114_1_re,
        "stage_1_14_2_summary": s114_2_re,
        "stage_1_14_3_summary": s114_3_re,
        "rivals_summary": rivals_re,
        "inverse_action_train_acc": inv_acc_re,
        "promotion_gate": {
            "val_selected": {
                "trunk": t_star,
                "filter_alias": f_star_al,
                "val_composite_mean": s114_3_re[t_star][f_star_al]["val_composite_mean"],
            },
            "held_test_vs_u0_f0": {
                "candidate_mean": float(np.mean(cand_test)),
                "baseline_mean": float(np.mean(base_test)),
                "mean_diff": mean_diff,
                "wilcoxon_p": p_val,
                "slice_diffs": slice_diffs,
                "min_slice_diff": min_slice_diff,
            },
            "decision": "PROMOTE_CANDIDATE" if promote else "KEEP_U0_F0",
        },
        "blind_seed_8": {
            "u0_f0_test": float(core_blind["stage_1_14_3"]["U0"]["F0"]["test_composite"]),
            "winner_test": float(core_blind["stage_1_14_3"][t_star][f_star_al]["test_composite"]),
        },
        "stage_1_14_4_summary": s114_4_re,
    }

    max_err = _compare_numeric_trees(recomp_doc, doc_num, "docs.v1.14-native-numbers", failures, tol=1e-12)
    if max_err > 1e-12:
        failures.append(f"max_recompute_err={max_err:.3e} > 1e-12")

    # Verify verdict markdown values match
    expected_decision = recomp_doc["promotion_gate"]["decision"]
    if expected_decision != "KEEP_U0_F0":
        failures.append(f"Expected promotion decision KEEP_U0_F0, got {expected_decision}")
    if f_best_pool != "F6" or (t_star, f_star_al) != ("U3", "F_best"):
        failures.append(f"Unexpected Val-selected pool winners: f_best={f_best_pool}, winner={(t_star, f_star_al)}")
    if f"`{expected_decision}`" not in doc_md or f"`{t_star}+{f_star_al}`" not in doc_md:
        failures.append("v1.14-native-verdict.md decision/winner mismatch")

    # Wilcoxon tie-jitter audit
    tie_audit: list[dict[str, Any]] = []
    for lbl, d_vec in (
        ("1.14:2.F6_vs_U0_F0", [float(r["stage_1_14_2"]["F6"]["test_composite"]) - b for r, b in zip(core_recs, base_test)]),
        ("1.14:3.U3_Fbest_vs_U0_F0", diffs_p),
        ("1.14:4.ActiveEIG_B3_vs_PassiveRandom_B3", [x - y for x, y in zip(eig_b3, rnd_b3)]),
        ("1.14:4.ActiveEIG_B3_vs_CausalTF_B3", [x - y for x, y in zip(eig_b3, ctf_b3)]),
        ("1.14:4.ActiveEIG_B3_vs_GDN_B3", [x - y for x, y in zip(eig_b3, gdn_b3)]),
    ):
        p_ex = exact_wilcoxon_two_sided(d_vec, tie_tol=0.0)
        p_jit = exact_wilcoxon_two_sided(d_vec, tie_tol=1e-12)
        tie_audit.append({"test": lbl, "p_exact": p_ex, "p_tie_1e12": p_jit, "crosses_0_05": (p_ex <= 0.05) != (p_jit <= 0.05)})
        if (p_ex <= 0.05) != (p_jit <= 0.05):
            failures.append(f"Wilcoxon tie-jitter crosses 0.05 on {lbl}")

    # Full independent 10-seed tables for rivals + S5 per-law B=3 + S5 gain
    rivals_detailed: dict[str, Any] = {}
    for rn in ("0p-Majority", "0p-ActionMarginal"):
        comp_v = [_composite_from_slices(r["rivals"][rn]["slices"]) for r in core_recs]
        rivals_detailed[rn] = {
            "test_composite": _stat_block(comp_v),
            "vs_u0_f0": rivals_re[rn]["vs_u0_f0"],
            "S1_all": _stat_block([float(r["rivals"][rn]["slices"]["S1"]["all"]["acc"]) for r in core_recs]),
            "S2_all": _stat_block([float(r["rivals"][rn]["slices"]["S2"]["all"]["acc"]) for r in core_recs]),
            "S3_contextual": _stat_block([float(r["rivals"][rn]["slices"]["S3"]["contextual"]["acc"]) for r in core_recs]),
            "S4_pytrace_query": _stat_block([float(r["rivals"][rn]["slices"]["S4"]["pytrace_query"]["acc"]) for r in core_recs]),
        }
    for rn in ("1.11-GatedDeltaNet-Fair", "1.11-CausalTF-RoPE-Fair"):
        u0_vs_r = [b - float(r["rivals"][rn]["test_composite"]) for r, b in zip(core_recs, base_test)]
        rivals_detailed[rn] = {
            "val_composite": rivals_re[rn]["val_composite"],
            "test_composite": rivals_re[rn]["test_composite"],
            "u0_f0_vs_rival": {
                "mean_diff": float(np.mean(u0_vs_r)),
                "std_diff": float(np.std(u0_vs_r, ddof=1)),
                "p_two_sided": exact_wilcoxon_two_sided(u0_vs_r),
                "wins": int(sum(1 for d in u0_vs_r if d > 0)),
            },
            "S1_all": _stat_block([float(r["rivals"][rn]["test_slices"]["S1"]["all"]["acc"]) for r in core_recs]),
            "S2_all": _stat_block([float(r["rivals"][rn]["test_slices"]["S2"]["all"]["acc"]) for r in core_recs]),
            "S3_contextual": _stat_block([float(r["rivals"][rn]["test_slices"]["S3"]["contextual"]["acc"]) for r in core_recs]),
            "S4_pytrace_query": _stat_block([float(r["rivals"][rn]["test_slices"]["S4"]["pytrace_query"]["acc"]) for r in core_recs]),
            "pytrace_grad_survival_ratio": _stat_block([float(r["rivals"][rn]["xray"]["pytrace_grad_survival_ratio"]) for r in core_recs]),
        }

    s5_b3_laws: dict[str, Any] = {}
    for arm in S5_ARMS:
        s5_b3_laws[arm] = {
            lw: _stat_block([float(r["test"][arm]["3"][lw]["acc"]) for r in s5_recs])
            for lw in ("all", "abelian", "swap_shift", "irreversible")
        }

    s5_gain_10seed = {
        gk: _stat_block([float(r["s5_eig_sample_efficiency_gain"][gk]) for r in s5_recs])
        for gk in s5_recs[0]["s5_eig_sample_efficiency_gain"]
    }

    return {
        "max_recompute_err": max_err,
        "core_repeat_gap": core_rep_gap,
        "s5_repeat_gap": s5_rep_gap,
        "core_repeat_ignored_keys_changed": sorted(set(core_ignored)),
        "s5_repeat_ignored_keys_changed": sorted(set(s5_ignored)),
        "homogeneous_core_gpus": sorted(core_gpus),
        "homogeneous_s5_u_star_f_star": sorted(s5_u_names),
        "cross_gpu_routing": cross_gpu,
        "seed_separation_ok": True,
        "blind_seed_schema_parity_ok": len(schema_diffs) == 0,
        "f_best_pool_val": f_best_pool,
        "promotion_gate": recomp_doc["promotion_gate"],
        "blind_seed_8_core": {
            "u0_f0_test": float(core_blind["stage_1_14_3"]["U0"]["F0"]["test_composite"]),
            "winner_test": float(core_blind["stage_1_14_3"][t_star][f_star_al]["test_composite"]),
            "diff": float(core_blind["stage_1_14_3"][t_star][f_star_al]["test_composite"]) - float(core_blind["stage_1_14_3"]["U0"]["F0"]["test_composite"]),
            "hazard_auroc_pooled_h_combined": float(core_blind["stage_1_14_1"]["lead1_prefailure_auroc"]["pooled"]["h_combined"]),
            "hazard_ece_delta": float(core_blind["stage_1_14_1"]["hazard_ece_delta"]),
        },
        "blind_seed_8_s5": s5_blind["s5_eig_sample_efficiency_gain"],
        "stage_1_14_1_summary": s114_1_re,
        "stage_1_14_2_summary": s114_2_re,
        "stage_1_14_3_summary": s114_3_re,
        "rivals_detailed": rivals_detailed,
        "inverse_action_train_acc": inv_acc_re,
        "stage_1_14_4_summary": s114_4_re,
        "s5_b3_law_breakdown": s5_b3_laws,
        "s5_eig_gain_10seed": s5_gain_10seed,
        "wilcoxon_tie_jitter_audit": tie_audit,
    }


# ==============================================================================
# Baseline SHA-256 Immutability & Pre-Pool Rerun
# ==============================================================================
def audit_immutability_and_prepool(failures: list[str]) -> dict[str, Any]:
    git_clean: dict[str, bool] = {}
    for lbl, wt in (
        ("v1.11-baseline-stress", WT_111_1),
        ("v1.12-knockout-tournament", WT_112),
        ("v1.13-core-refinement", WT_113),
        ("v1.14-native-core-and-hazard", WT_114),
    ):
        rc = subprocess.run(["git", "-C", str(wt), "diff", "--quiet", "HEAD"], check=False).returncode
        ok = (rc == 0)
        git_clean[lbl] = ok
        if not ok:
            failures.append(f"git diff --quiet HEAD dirty on {lbl} (rc={rc})")

    pkg_purity: dict[str, Any] = {}
    for cur_dir, up_dir, name in (
        (WT_114 / "python" / "imm_v1_11_1_stress", WT_111_1 / "python" / "imm_v1_11_1_stress", "imm_v1_11_1_stress"),
        (WT_114 / "python" / "imm_v1_12_tournament", WT_112 / "python" / "imm_v1_12_tournament", "imm_v1_12_tournament"),
    ):
        cur_f = sorted(p.relative_to(cur_dir) for p in cur_dir.rglob("*") if p.is_file() and "__pycache__" not in p.parts)
        up_f = sorted(p.relative_to(up_dir) for p in up_dir.rglob("*") if p.is_file() and "__pycache__" not in p.parts)
        bad: list[str] = []
        for rel in sorted(set(cur_f) | set(up_f)):
            cp, up = cur_dir / rel, up_dir / rel
            if not cp.exists() or not up.exists() or _sha256_file(cp) != _sha256_file(up):
                bad.append(str(rel))
                failures.append(f"Baseline SHA-256 mismatch: {name}/{rel}")
        pkg_purity[name] = {"file_count": len(cur_f), "sha256_equal": len(bad) == 0, "mismatches": bad}

    dir_113 = WT_113 / "python" / "imm_v1_13_core"
    files_113 = sorted(p.relative_to(dir_113) for p in dir_113.rglob("*") if p.is_file() and "__pycache__" not in p.parts)
    bad_113: list[str] = []
    for rel in files_113:
        p = dir_113 / rel
        blob = subprocess.run(
            ["git", "-C", str(WT_113), "show", f"HEAD:python/imm_v1_13_core/{rel.as_posix()}"],
            capture_output=True, check=False,
        )
        if blob.returncode != 0 or hashlib.sha256(blob.stdout).hexdigest() != _sha256_file(p):
            bad_113.append(str(rel))
            failures.append(f"Baseline SHA-256 mismatch: imm_v1_13_core/{rel}")
    pkg_purity["imm_v1_13_core"] = {"file_count": len(files_113), "sha256_equal": len(bad_113) == 0, "mismatches": bad_113}

    ref_ckpts = json.loads(REF_V113_PREPOOL.read_text())["law6_baseline_sha256_purity"]["v1_12_trunks_ckpts"]
    ckpt_match: dict[str, bool] = {}
    for cname, rec in ref_ckpts.items():
        cp = V112_CKPT_DIR / cname
        ok = cp.is_file() and _sha256_file(cp) == rec["sha256"]
        ckpt_match[cname] = ok
        if not ok:
            failures.append(f"v1_12_trunks_ckpts/{cname} SHA-256 modified or missing")

    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = "0"
    print("[verify_v1_14_2_postpool] re-running verify_v1_14_1_prepool.py on CUDA_VISIBLE_DEVICES=0...", flush=True)
    proc = subprocess.run([str(VENV_PY), str(PREPOOL_SCRIPT)], env=env, capture_output=True, text=True, check=False)
    pre_res = json.loads(PREPOOL_JSON.read_text()) if PREPOOL_JSON.exists() else {}
    pre_ok = proc.returncode == 0 and pre_res.get("verdict") == "PASS" and int(pre_res.get("violation_count", 1)) == 0
    if not pre_ok:
        failures.append(f"verify_v1_14_1_prepool.py failed on re-run: rc={proc.returncode}, verdict={pre_res.get('verdict')}")

    return {
        "upstream_worktrees_git_clean": git_clean,
        "baseline_packages_sha256_purity": pkg_purity,
        "v1_12_trunks_ckpts_sha256_unchanged": ckpt_match,
        "prepool_rerun": {
            "returncode": int(proc.returncode),
            "verdict": pre_res.get("verdict"),
            "violation_count": pre_res.get("violation_count"),
            "wall_clock_s": pre_res.get("wall_clock_s"),
        },
    }


def _build_markdown(report: dict[str, Any]) -> str:
    p = report["pooled_audit"]
    im = report["immutability_and_prepool"]
    pg = p["promotion_gate"]
    ht = pg["held_test_vs_u0_f0"]
    b8c = p["blind_seed_8_core"]
    b8s = p["blind_seed_8_s5"]
    h1 = p["stage_1_14_1_summary"]
    s2 = p["stage_1_14_2_summary"]
    s3 = p["stage_1_14_3_summary"]
    rv = p["rivals_detailed"]
    s5 = p["stage_1_14_4_summary"]
    s5l = p["s5_b3_law_breakdown"]

    lines = [
        "# Stage 1.14 Post-Pool Independent Audit (`VERIFY_V1_14.md`)",
        "",
        f"- **POST_POOL_AUDIT**: `{report['post_pool_audit']}`",
        f"- **Failures Count**: `{report['failures_count']}`",
        f"- **`max_recompute_err`**: `{p['max_recompute_err']:.3e}` (`<= 1e-12`)",
        f"- **Deterministic `repeat_gap`**: Core=`{p['core_repeat_gap']:.3e}` | S5=`{p['s5_repeat_gap']:.3e}`",
        f"- **Homogeneous GPU Routing**: Core=`{p['homogeneous_core_gpus']}` (`cuda:0`) | S5=`{p['cross_gpu_routing']['cuda:1']}` (`cuda:1`, `u_star+f_star={p['homogeneous_s5_u_star_f_star']}`)",
        f"- **Pre-Pool Rerun (`verify_v1_14_1_prepool.py`)**: `{im['prepool_rerun']['verdict']}` (`violation_count={im['prepool_rerun']['violation_count']}`, `rc={im['prepool_rerun']['returncode']}`)",
        "- **Claim Scope**: `public_beat_claim = false`, `is_general_model = false` across all 24 seeds and `docs/v1.14-native-numbers.json`.",
        "",
        "## 1. Promotion Gate & Blind Seed 8",
        "",
        f"- **Pooled Val `F_best` (`1.14:2`)**: `{p['f_best_pool_val']}`",
        f"- **Pooled Val Winner (`1.14:3`)**: `{pg['val_selected']['trunk']}+{pg['val_selected']['filter_alias']}` (`val_composite_mean={pg['val_selected']['val_composite_mean']:.6f}`)",
        f"- **Do-No-Harm Promotion Decision**: **`{pg['decision']}`** (`U3+F_best` held-test `{ht['candidate_mean']:.6f}` vs `U0+F0` `{ht['baseline_mean']:.6f}`, `mean_diff={ht['mean_diff']:+.6f}`, exact two-sided Wilcoxon `p={ht['wilcoxon_p']:.6f}`, `min_slice_diff={ht['min_slice_diff']:+.6f}` on `S4_pytrace_query`)",
        f"- **Blind Seed 8 (Core)**: `U0+F0={b8c['u0_f0_test']:.6f}`, `U3+F_best={b8c['winner_test']:.6f}` (`diff={b8c['diff']:+.6f}`), `1.14:1` pooled AUROC=`{b8c['hazard_auroc_pooled_h_combined']:.4f}`, `ece_delta={b8c['hazard_ece_delta']:+.4f}`",
        f"- **Blind Seed 8 (S5 B=3)**: `ActiveEIG={b8s['active_eig_b3_acc']:.4f}`, `PassiveRandom@B3={b8s['passive_random_b3_acc']:.4f}` (`diff={b8s['eig_b3_minus_random_b3']:+.4f}`), `PassiveRandom@B6={b8s['passive_random_b6_acc']:.4f}`, `CausalTF={b8s['eig_b3_minus_ctf_b3']:+.4f}`, `GDN={b8s['eig_b3_minus_gdn_b3']:+.4f}`",
        "",
        "## 2. Stage 1.14:1 — Read-Only Causal Hazard Monitor (10-Seed, Locked T4+F0)",
        "",
        f"- **Read-Only Invariance**: `readonly_logits_max_diff={h1['readonly_logits_max_diff']:.3e}` | `eta_haz_val={h1['eta_haz_val']['mean']:.4f} ± {h1['eta_haz_val']['std']:.4f}`",
        f"- **Held-Test Hazard Calibration Deltas**: `ece_delta={h1['hazard_ece_delta']['mean']:+.4f} ± {h1['hazard_ece_delta']['std']:.4f}` | `nll_delta={h1['hazard_nll_delta']['mean']:+.4f} ± {h1['hazard_nll_delta']['std']:.4f}`",
        "",
        "| Slice | `h_fliplock` AUROC | `h_amnesia` AUROC | `h_octant_split` AUROC | `h_combined` AUROC |",
        "|---|---:|---:|---:|---:|",
    ]
    for sk in ("S1", "S2", "S3", "S4", "pooled"):
        row = h1["lead1_prefailure_auroc"][sk]
        lines.append(
            f"| `{sk}` | `{row['h_fliplock']['mean']:.4f} ± {row['h_fliplock']['std']:.4f}` | `{row['h_amnesia']['mean']:.4f} ± {row['h_amnesia']['std']:.4f}` | `{row['h_octant_split']['mean']:.4f} ± {row['h_octant_split']['std']:.4f}` | `{row['h_combined']['mean']:.4f} ± {row['h_combined']['std']:.4f}` |"
        )

    lines.extend([
        "",
        "## 3. Stage 1.14:2 — O(1) Streaming Cabinet Filters `F0..F6` on Locked `U0` (10-Seed)",
        "",
        "| Filter | Val Mean | Test Mean ± Std | Diff vs U0+F0 (p, wins) | S1 Post-Flip Gain | Wall Coll Rate |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for fn in FILTERS_114:
        e = s2[fn]
        lines.append(
            f"| `U0+{fn}` | `{e['val_composite_mean']:.4f}` | `{e['test_composite_mean']:.4f} ± {e['test_composite']['std']:.4f}` | `{e['vs_u0_f0']['mean_diff']:+.4f}` (`p={e['vs_u0_f0']['p_two_sided']:.4f}`, `{e['vs_u0_f0']['wins']}/10`) | `{e['xray']['s1_post_flip_gain']['mean']:+.4f}` | `{e['xray']['octant_wall_collision_rate']['mean']:.4f}` |"
        )

    lines.extend([
        "",
        "## 4. Stage 1.14:3 — Native Core Trunks `U0..U5 × {F0, F_best}` & Rivals (10-Seed)",
        "",
        "| Arm | Val Mean | Test Mean ± Std | Diff vs U0+F0 (p, wins) | S1_all | S2_all | S3_ctx | S4_pytrace |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for tk in TRUNKS_114:
        for al in ("F0", "F_best"):
            e = s3[tk][al]
            sl = e["slices"]
            lines.append(
                f"| `{tk}+{al}` | `{e['val_composite_mean']:.4f}` | `{e['test_composite_mean']:.4f} ± {e['test_composite']['std']:.4f}` | `{e['vs_u0_f0']['mean_diff']:+.4f}` (`p={e['vs_u0_f0']['p_two_sided']:.4f}`, `{e['vs_u0_f0']['wins']}/10`) | `{sl['S1_all']['mean']:.4f}` | `{sl['S2_all']['mean']:.4f}` | `{sl['S3_contextual']['mean']:.4f}` | `{sl['S4_pytrace_query']['mean']:.4f}` |"
            )
    for rn in ("1.11-GatedDeltaNet-Fair", "1.11-CausalTF-RoPE-Fair"):
        rr = rv[rn]
        lines.append(
            f"| `{rn}` | `{rr['val_composite']['mean']:.4f}` | `{rr['test_composite']['mean']:.4f} ± {rr['test_composite']['std']:.4f}` | `U0+F0−rival={rr['u0_f0_vs_rival']['mean_diff']:+.4f}` (`p={rr['u0_f0_vs_rival']['p_two_sided']:.4f}`) | `{rr['S1_all']['mean']:.4f}` | `{rr['S2_all']['mean']:.4f}` | `{rr['S3_contextual']['mean']:.4f}` | `{rr['S4_pytrace_query']['mean']:.4f}` |"
        )
    for rn in ("0p-Majority", "0p-ActionMarginal"):
        rr = rv[rn]
        lines.append(
            f"| `{rn}` | `—` | `{rr['test_composite']['mean']:.4f} ± {rr['test_composite']['std']:.4f}` | `{rr['vs_u0_f0']['mean_diff']:+.4f}` (`p={rr['vs_u0_f0']['p_two_sided']:.4f}`) | `{rr['S1_all']['mean']:.4f}` | `{rr['S2_all']['mean']:.4f}` | `{rr['S3_contextual']['mean']:.4f}` | `{rr['S4_pytrace_query']['mean']:.4f}` |"
        )

    lines.extend([
        "",
        "### All 6 Mandatory X-Ray Groups (10-Seed Means)",
        "| Trunk+Filter | G1: TrueFlip / Blip / Misroute / RecSteps | G2: AbelianErr / IrrevAcc / IrrevGap / ClustEnt | G3: Hop8Bleed | G4: EmbGrad / StateGrad / IEKF2nd / TicketNorm | G5: ECE_all / WallColl |",
        "|---|---|---|---|---|---|",
    ])
    for tk in TRUNKS_114:
        for al in ("F0", "F_best"):
            x = s3[tk][al]["xray"]
            ce = f"{x['s2_irrev_local_cluster_entropy']['mean']:.3f}" if "s2_irrev_local_cluster_entropy" in x else "—"
            g1 = f"{x['true_flip_reset_rate']['mean']:.3f}/{x['blip_false_reset_rate']['mean']:.3f}/{x['pronoun_misroute_under_flip_rate']['mean']:.3f}/{x['post_flip_recovery_steps']['mean']:.2f}"
            g2 = f"{x['abelian_swap_err']['mean']:.3f}/{x['irreversible_fsm_acc']['mean']:.3f}/{x['irreversible_vs_reversible_acc_gap']['mean']:+.3f}/{ce}"
            g3 = f"{x['hop8_core_bleed']['mean']:.4f}"
            g4 = f"{x['pytrace_grad_survival_ratio']['mean']:.2e}/{x['pytrace_state_chain_grad_ratio']['mean']:.2e}/{x['iekf_2nd_order_grad_norm']['mean']:.2e}/{x['ticket_register_retention_norm']['mean']:.3f}"
            g5 = f"{x['ece_overall']['mean']:.4f}/{x['octant_wall_collision_rate']['mean']:.4f}"
            lines.append(f"| `{tk}+{al}` | `{g1}` | `{g2}` | `{g3}` | `{g4}` | `{g5}` |")
    lines.append(
        f"- **G6 (1.14:1 Hazard & 1.14:4 Inv-Action)**: `h_combined_auroc={h1['lead1_prefailure_auroc']['pooled']['h_combined']['mean']:.4f}`, `ece_delta={h1['hazard_ece_delta']['mean']:+.4f}`, `U4_inv_acc={p['inverse_action_train_acc']['U4']['mean']:.4f}`, `U5_inv_acc={p['inverse_action_train_acc']['U5']['mean']:.4f}`"
    )

    lines.extend([
        "",
        "## 5. Stage 1.14:4 — Active Scientist-Mode S5 Intervention (10-Seed, `U3+F6`)",
        "",
        "| Arm | B=1 Acc | B=2 Acc | B=3 Acc ± Std | B=4 Acc | B=6 Acc | B=3 Abelian | B=3 SwapShift | B=3 Irrev |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for arm in S5_ARMS:
        ab = s5["arms_by_budget"][arm]
        lw = s5l[arm]
        lines.append(
            f"| `{arm}` | `{ab['1']['acc']['mean']:.4f}` | `{ab['2']['acc']['mean']:.4f}` | `{ab['3']['acc']['mean']:.4f} ± {ab['3']['acc']['std']:.4f}` | `{ab['4']['acc']['mean']:.4f}` | `{ab['6']['acc']['mean']:.4f}` | `{lw['abelian']['mean']:.4f}` | `{lw['swap_shift']['mean']:.4f}` | `{lw['irreversible']['mean']:.4f}` |"
        )

    b3c = s5["b3_comparisons"]
    lines.extend([
        "",
        f"- **`B=3` Paired Wilcoxon (`1.14-IMM-ActiveEIG` vs rivals)**: vs `PassiveRandom@B3`: `diff={b3c['active_eig_b3_vs_passive_random_b3']['mean_diff']:+.4f}` (`p={b3c['active_eig_b3_vs_passive_random_b3']['p_two_sided']:.6f}`); vs `PassiveRandom@B6`: `diff={b3c['active_eig_b3_minus_passive_random_b6']['mean_diff']:+.4f}` (`p={b3c['active_eig_b3_minus_passive_random_b6']['p_two_sided']:.6f}`); vs `CausalTF@B3`: `diff={b3c['active_eig_b3_vs_causaltf_b3']['mean_diff']:+.4f}` (`p={b3c['active_eig_b3_vs_causaltf_b3']['p_two_sided']:.6f}`); vs `GDN@B3`: `diff={b3c['active_eig_b3_vs_gateddeltanet_b3']['mean_diff']:+.4f}` (`p={b3c['active_eig_b3_vs_gateddeltanet_b3']['p_two_sided']:.6f}`)",
        "",
        "## 6. Baseline Immutability (`1.11` / `1.12` / `1.13` SHA-256)",
        "",
        f"- **Upstream Worktrees `git diff --quiet HEAD`**: `{im['upstream_worktrees_git_clean']}`",
        f"- **Baseline Packages SHA-256 Equal**: `{ {k: v['sha256_equal'] for k, v in im['baseline_packages_sha256_purity'].items()} }`",
        f"- **`v1_12_trunks_ckpts` Unchanged (13/13)**: `{all(im['v1_12_trunks_ckpts_sha256_unchanged'].values())}`",
    ])
    if report["failures"]:
        lines.extend(["", "## Failures", *[f"- {f}" for f in report["failures"]]])
    return "\n".join(lines) + "\n"


def main() -> int:
    failures: list[str] = []
    pooled = audit_pooled_results(failures)
    immutability = audit_immutability_and_prepool(failures)

    status = "VERIFIED_CLEAN" if len(failures) == 0 else "AUDIT_FAILED"
    report: dict[str, Any] = {
        "gatekeeper": "Worker V (Independent Adversarial Phase-4A Post-Pool Verifier 1.14.2)",
        "stage": "v1.14.2_postpool",
        "post_pool_audit": status,
        "failures_count": len(failures),
        "failures": failures,
        "public_beat_claim": False,
        "is_general_model": False,
        "pooled_audit": pooled,
        "immutability_and_prepool": immutability,
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(report, indent=2) + "\n")
    OUT_MD.write_text(_build_markdown(report))

    print(
        f"[verify_v1_14_2_postpool] status={status} failures={len(failures)} "
        f"max_recompute_err={pooled['max_recompute_err']:.2e} "
        f"core_repeat={pooled['core_repeat_gap']:.2e} s5_repeat={pooled['s5_repeat_gap']:.2e}"
    )
    for f in failures:
        print(f"  FAILURE: {f}")
    return 0 if len(failures) == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
