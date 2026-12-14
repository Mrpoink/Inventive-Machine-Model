#!/usr/bin/env python3
"""Stage 1.37.1 Campaign Verifier, Statistical Aggregator (ddof=1, Exact 2^10 Wilcoxon, 4-Tier Scaling), and 5-CSV R Exporter."""

from __future__ import annotations

import os

for _env_k in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ.setdefault(_env_k, "1")
os.environ.setdefault("PYTHONHASHSEED", "0")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")

import argparse
import csv
import hashlib
import json
import math
import re
import sys
import threading
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "python") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "python"))

from imm_v1_11_1_stress.stats_utils import exact_wilcoxon_two_sided  # noqa: E402
from imm_v1_37_1_scaling.diagnostics_1_37_1 import _REPEAT_IGNORE_KEYS  # noqa: E402

STD_DDOF = 1
EXPECTED_INV_SHA256 = "bdd275604b895a6298b890ba210d2f5284825fec8e3802f4eed04f453a299b37"
SIGNED_BY_MODEL = "Gemini 4 Hydrogen High (gemini-4-hydrogen-tiered-high)"

STAGE1_POOLS: tuple[str, ...] = ("1A", "1B", "1C")
FULL_POOLS: tuple[str, ...] = ("1A", "1B", "1C", "2A", "2B")
TIER_NOMINAL_PARAMS: dict[str, int] = {
    "S_250k": 250_000,
    "M_1M": 1_000_000,
    "L_4M": 4_000_000,
    "XL_10M": 10_000_000,
}
POOL_FOR_TIER: dict[str, str] = {
    "S_250k": "1A",
    "M_1M": "2A",
    "L_4M": "1B",
    "XL_10M": "2B",
    "Core_88k": "1C",
}

EXTENDED_REPEAT_IGNORE_KEYS = frozenset(
    set(_REPEAT_IGNORE_KEYS)
    | {
        "checkpoint_complete",
        "device_index",
        "device_label",
        "elapsed_s",
        "eval_ms_per_query",
        "gpu_name",
        "peak_vram_mib",
        "repeat",
        "source_path",
        "timestamp_utc",
    }
)

FORBIDDEN_SUBSTRINGS = tuple(
    bytes.fromhex(h).decode("ascii")
    for h in (
        "2f686f6d652f",
        "6d72706f696e6b",
        "2e67656d696e69",
        "2f73637261746368",
    )
)

SUMMARY_COLUMNS = [
    "stage",
    "campaign_version",
    "benchmark",
    "split",
    "model_variant",
    "architecture_family",
    "is_imm",
    "gate_status",
    "n_seeds",
    "active_params",
    "total_params",
    "embedding_params",
    "o1_state_bytes",
    "primary_score",
    "primary_score_sd",
    "secondary_score",
    "secondary_score_sd",
    "nll_or_loss",
    "nll_or_loss_sd",
    "cal_nll",
    "cal_nll_sd",
    "ece_15",
    "beta_diff",
    "beta_diff_sd",
    "auroc",
    "latency_ms",
    "memory_mb",
    "p_value_wilcoxon",
    "source_path",
]

SEED_COLUMNS = [
    "seed",
    "is_repeat",
    "stage",
    "campaign_version",
    "benchmark",
    "split",
    "model_variant",
    "architecture_family",
    "is_imm",
    "block_size",
    "active_params",
    "o1_state_bytes",
    "accuracy",
    "nll_or_loss",
    "cal_nll",
    "ece_15",
    "beta_fact",
    "beta_distractor",
    "beta_diff",
    "latency_ms",
    "memory_mb",
    "source_path",
]

KERNEL_COLUMNS = [
    "campaign_version",
    "kernel_name",
    "model_variant",
    "tier",
    "device_label",
    "compute_cap",
    "precision_mode",
    "block_size",
    "batch_size",
    "seq_len_tokens",
    "n_blocks",
    "h_cab",
    "l_cab",
    "active_params",
    "o1_state_bytes",
    "latency_ms",
    "speedup_vs_baseline",
    "memory_mb",
    "bwd_smem_bytes",
    "max_fwd_diff",
    "max_rel_grad_err",
    "min_cos",
    "repeat_diff",
    "parity_pass",
    "source_path",
]

TRAINING_DYNAMICS_COLUMNS = [
    "campaign_version",
    "regime",
    "benchmark",
    "tier",
    "seed",
    "model_variant",
    "epoch",
    "is_final_epoch",
    "train_loss",
    "val_loss",
    "val_acc",
    "val_0k_acc",
    "val_s1",
    "val_s2",
    "val_s3",
    "val_s4",
    "corpus_dead_slots_frac",
    "per_trace_active_slots_mean",
    "a_fact_mean",
    "a_distractor_mean",
    "a_diff",
    "w_kv_mean",
    "gamma_rot_mean",
    "pointer_step_rad_mean",
    "rho_ptr_mean",
    "kappa_ptr_mean",
    "occ_total_mean",
    "occ_max_slot_mean",
    "c_marshal_mean",
    "kappa_marshal_mean",
    "gamma_vip_mean",
    "b_open_mean",
    "backpressure_p_mean",
    "vip_score_fact_mean",
    "vip_score_distractor_mean",
    "eta_vip_mean",
    "b_bar_mean",
    "bar_sink_share_fact_mean",
    "bar_sink_share_distractor_mean",
    "turnover_delta_mean",
    "kv_to_lie_coupling_rms",
    "rms_lie_out",
    "rms_kv_out",
    "lie_to_kv_rms_ratio",
    "alpha_kv_mean",
    "min_eig_lambda",
    "grad_rms_lie_monoid",
    "grad_rms_iekf_theta_q",
    "grad_rms_kv_wk",
    "grad_rms_kv_wv",
    "grad_rms_gate_a",
    "grad_rms_kv2lie",
    "grad_rms_marshal_vip",
    "lie_to_kv_wk_grad_ratio",
    "source_path",
]

FAILURE_FORENSICS_COLUMNS = [
    "campaign_version",
    "revision",
    "probe_id",
    "regime",
    "tier",
    "model_variant",
    "device_label",
    "gate_passed",
    "funnel_decision",
    "metric_name",
    "metric_value",
    "gate_threshold",
    "primary_failure_mode",
    "write_slot_entropy_norm",
    "read_slot_entropy_norm",
    "max_slot_write_share",
    "corpus_dead_slots_frac",
    "dead_slots_frac",
    "per_trace_active_slots_mean",
    "key_offdiag_cos_rms",
    "n_total",
    "n_errors",
    "err_recency_trap_frac",
    "err_majority_collapse_frac",
    "err_write_retention_miss_frac",
    "err_read_composition_miss_frac",
    "err_unwritten_or_evicted_frac",
    "err_slot_collision_smear_frac",
    "err_isolated_readout_miss_frac",
    "a_fact_mean",
    "a_distractor_mean",
    "a_diff",
    "w_kv_mean",
    "gamma_rot_mean",
    "pointer_step_rad_mean",
    "rho_ptr_mean",
    "kappa_ptr_mean",
    "occ_total_mean",
    "occ_max_slot_mean",
    "c_marshal_mean",
    "kappa_marshal_mean",
    "gamma_vip_mean",
    "b_open_mean",
    "backpressure_p_mean",
    "vip_score_fact_mean",
    "vip_score_distractor_mean",
    "eta_vip_mean",
    "b_bar_mean",
    "bar_sink_share_fact_mean",
    "bar_sink_share_distractor_mean",
    "turnover_delta_mean",
    "kv_to_lie_coupling_rms",
    "rms_lie_out",
    "rms_kv_out",
    "lie_to_kv_rms_ratio",
    "alpha_kv_mean",
    "min_eig_lambda",
    "wall_clock_s",
    "source_path",
]


def atomic_write_text(path: Path, text: str) -> None:
    """Atomically write UTF-8 text via temp file + flush + fsync + os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}.{threading.get_ident()}")
    with tmp.open("w", encoding="utf-8") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def atomic_write_json(path: Path, obj: Any) -> None:
    """Atomically write JSON with allow_nan=False."""
    atomic_write_text(path, json.dumps(obj, indent=2, allow_nan=False) + "\n")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _clean_source_path(name: str) -> str:
    return f"public/data/v1_37_1_scaling/{Path(name).name}"


def fmt_num(val: Any) -> str:
    if val is None or isinstance(val, bool):
        return "NA"
    if isinstance(val, int):
        return str(val)
    if isinstance(val, float):
        return repr(val) if math.isfinite(val) else "NA"
    return "NA"


def fmt_int(val: Any) -> str:
    if val is None or isinstance(val, bool):
        return "NA"
    if isinstance(val, (int, float)) and math.isfinite(float(val)):
        return str(int(round(float(val))))
    return "NA"


def fmt_bool(val: Any) -> str:
    if val is None:
        return "NA"
    return "TRUE" if bool(val) else "FALSE"


def fmt_str(val: Any) -> str:
    if val is None:
        return "NA"
    s = str(val).strip()
    return s if s else "NA"


def normalize_device(name: Any) -> str:
    if not name:
        return "NA"
    s = str(name).strip()
    if "5070" in s:
        return "RTX_5070"
    if "3060" in s:
        return "RTX_3060"
    if s.lower() == "cpu":
        return "CPU"
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", s).strip("_")
    return cleaned or "NA"


def classify_model(variant: str) -> tuple[str, bool]:
    v = variant.strip()
    vl = v.lower()
    if v.startswith("0p-") or v.startswith("0p_") or "zeroparam" in vl or "majority" in vl or "lastmention" in vl or "actionmarginal" in vl:
        return "ZeroParam", False
    if "oracle" in vl:
        return "Oracle", False
    if "causaltf" in vl:
        return "CausalTF", False
    if "gateddeltanet" in vl:
        return "GatedDeltaNet", False
    if "imm" in vl or v == "J2-Ref":
        return "IMM", True
    return "Other", False


def _mean_std_ddof1(vals: list[float]) -> dict[str, Any]:
    arr = np.asarray([float(v) for v in vals if v is not None and math.isfinite(float(v))], dtype=np.float64)
    n = int(arr.size)
    if n == 0:
        return {"n": 0, "mean": None, "std_ddof1": None}
    return {
        "n": n,
        "mean": float(arr.mean()),
        "std_ddof1": float(arr.std(ddof=STD_DDOF)) if n > 1 else None,
    }


def _count_nonfinite(obj: Any, path: str = "") -> list[str]:
    bad: list[str] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            bad.extend(_count_nonfinite(v, f"{path}.{k}" if path else str(k)))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            bad.extend(_count_nonfinite(v, f"{path}[{i}]"))
    elif isinstance(obj, float) and not math.isfinite(obj):
        bad.append(f"{path}={obj!r}")
    return bad


def _max_json_diff(a: Any, b: Any, path: str = "") -> tuple[float, str]:
    if isinstance(a, dict) and isinstance(b, dict):
        best_d, best_p = 0.0, ""
        for k in sorted(set(a.keys()) & set(b.keys())):
            if k in EXTENDED_REPEAT_IGNORE_KEYS:
                continue
            d, p = _max_json_diff(a[k], b[k], f"{path}.{k}" if path else str(k))
            if d > best_d:
                best_d, best_p = d, p
        return best_d, best_p
    if isinstance(a, list) and isinstance(b, list):
        best_d, best_p = 0.0, ""
        if len(a) != len(b):
            return 1.0, f"{path}.len({len(a)}!={len(b)})"
        for i, (xa, xb) in enumerate(zip(a, b)):
            d, p = _max_json_diff(xa, xb, f"{path}[{i}]")
            if d > best_d:
                best_d, best_p = d, p
        return best_d, best_p
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not (isinstance(a, bool) or isinstance(b, bool)):
        return abs(float(a) - float(b)), path
    return (0.0 if a == b else 1.0), path


def verify_static_locks() -> dict[str, Any]:
    """Verify IMMUTABLE_INVARIANTS_V137_1.json, Wave 3 Stage-0 unlock, and frozen_code_sha256.json."""
    failures: list[str] = []
    pub_dir = REPO_ROOT / "public" / "data" / "v1_37_1_scaling"
    inv_path = pub_dir / "IMMUTABLE_INVARIANTS_V137_1.json"
    inv_sha = _sha256_file(inv_path) if inv_path.is_file() else None
    if inv_sha != EXPECTED_INV_SHA256:
        failures.append(f"IMMUTABLE_INVARIANTS_V137_1.json sha256={inv_sha!r} != {EXPECTED_INV_SHA256!r}")

    ledger_path = pub_dir / "stage0_revision_ledger.json"
    ledger = json.loads(ledger_path.read_text(encoding="utf-8")) if ledger_path.is_file() else {}
    if ledger.get("stage1_unlocked") is not True:
        failures.append(f"stage0_revision_ledger.stage1_unlocked={ledger.get('stage1_unlocked')!r} != True")

    w3_path = pub_dir / "verify_v1_37_1_wave3.json"
    w3 = json.loads(w3_path.read_text(encoding="utf-8")) if w3_path.is_file() else {}
    if w3.get("WAVE3_VERDICT") != "VERIFIED_CLEAN":
        failures.append(f"verify_v1_37_1_wave3.WAVE3_VERDICT={w3.get('WAVE3_VERDICT')!r} != 'VERIFIED_CLEAN'")
    if w3.get("failure_count") != 0 or isinstance(w3.get("failure_count"), bool):
        failures.append(f"verify_v1_37_1_wave3.failure_count={w3.get('failure_count')!r} != 0")

    frozen_path = pub_dir / "frozen_code_sha256.json"
    frozen_status = "ABSENT"
    frozen_mismatches: list[str] = []
    if frozen_path.is_file():
        frozen = json.loads(frozen_path.read_text(encoding="utf-8"))
        files_map = frozen.get("files", {})
        for rel, entry in sorted(files_map.items()):
            exp_sha = entry.get("sha256") if isinstance(entry, dict) else entry
            fp = REPO_ROOT / rel
            if not fp.is_file():
                frozen_mismatches.append(f"{rel}:missing")
                continue
            got_sha = _sha256_file(fp)
            if got_sha != exp_sha:
                frozen_mismatches.append(f"{rel}:{got_sha[:12]}!={str(exp_sha)[:12]}")
        if frozen_mismatches:
            frozen_status = "MISMATCH"
            failures.append(f"frozen_code_sha256 mismatch: {frozen_mismatches}")
        else:
            frozen_status = f"MATCHED_{len(files_map)}"

    return {
        "passed": len(failures) == 0,
        "invariants_sha256": inv_sha,
        "stage1_unlocked": ledger.get("stage1_unlocked"),
        "wave3_verdict": w3.get("WAVE3_VERDICT"),
        "frozen_code_sha256_status": frozen_status,
        "frozen_mismatches": frozen_mismatches,
        "failures": failures,
    }


def _extract_param_nums(p: dict[str, Any] | None) -> tuple[Any, Any, Any]:
    if not isinstance(p, dict):
        return (None, None, None)
    total = p.get("total")
    emb = p.get("emb")
    non_emb = p.get("non_emb", p.get("active_non_emb", p.get("trainable")))
    return (non_emb, total, emb)


def _ols_log10(xs: list[float], ys: list[float]) -> dict[str, Any] | None:
    if len(xs) < 2 or len(xs) != len(ys):
        return None
    x = np.asarray(xs, dtype=np.float64)
    y = np.asarray(ys, dtype=np.float64)
    if not (np.isfinite(x).all() and np.isfinite(y).all()):
        return None
    xm, ym = float(x.mean()), float(y.mean())
    dx, dy = x - xm, y - ym
    ssx = float((dx * dx).sum())
    if ssx <= 1e-18:
        return None
    slope = float((dx * dy).sum() / ssx)
    intercept = float(ym - slope * xm)
    pred = intercept + slope * x
    ss_res = float(((y - pred) ** 2).sum())
    ss_tot = float((dy * dy).sum())
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 1e-18 else 1.0
    denom = math.sqrt(ssx * ss_tot)
    pearson_r = float((dx * dy).sum() / denom) if denom > 1e-18 else 0.0
    return {
        "n_tiers": int(len(xs)),
        "slope_per_decade": slope,
        "intercept": intercept,
        "r2": r2,
        "pearson_r": pearson_r,
        "delta_xl_minus_s": float(y[-1] - y[0]),
    }


def _pool_record_stats_and_invariants(
    pool: str,
    records: list[dict[str, Any]],
    repeat_rec: dict[str, Any] | None,
    smoke: bool,
    gates: dict[str, Any],
) -> tuple[dict[str, Any], list[str]]:
    """Aggregate one pool (ddof=1, exact 2^n Wilcoxon) and verify structural invariants."""
    failures: list[str] = []
    if not records:
        return {"pool": pool, "n_seeds": 0}, [f"Pool {pool}: zero records"]

    for rec in records + ([repeat_rec] if repeat_rec is not None else []):
        bad_nf = _count_nonfinite(rec, f"pool_{pool}_seed_{rec.get('seed')}")
        if bad_nf:
            failures.append(f"NaN/Inf in {pool} seed={rec.get('seed')}: {bad_nf[:5]}")
        if int(rec.get("seed", -1)) == 209:
            failures.append(f"Forbidden seed=209 found in pool {pool}")

    max_fp = 0.0
    max_sg = 0.0
    max_o1_diff = 0
    nan_inf_total = 0

    for rec in records:
        if "future_peek_max" in rec and rec["future_peek_max"] is not None:
            max_fp = max(max_fp, float(rec["future_peek_max"]))
        if "y_test_scramble_gap" in rec and rec["y_test_scramble_gap"] is not None:
            max_sg = max(max_sg, float(rec["y_test_scramble_gap"]))
        if "o1_byte_diff" in rec and rec["o1_byte_diff"] is not None:
            max_o1_diff = max(max_o1_diff, int(rec["o1_byte_diff"]))
        for arm, am in rec.get("arms", {}).items():
            if not isinstance(am, dict):
                continue
            if am.get("future_peek_max") is not None:
                max_fp = max(max_fp, float(am["future_peek_max"]))
            if am.get("y_test_scramble_gap") is not None:
                max_sg = max(max_sg, float(am["y_test_scramble_gap"]))
            if am.get("o1_byte_diff") is not None:
                max_o1_diff = max(max_o1_diff, int(am["o1_byte_diff"]))
            if am.get("nan_inf_count") is not None:
                nan_inf_total += int(am["nan_inf_count"])
            xr = am.get("xray")
            if isinstance(xr, dict) and xr.get("nan_inf_count") is not None:
                nan_inf_total += int(xr["nan_inf_count"])
        for _, audit in (rec.get("o1_byte_audit_2a") or {}).items():
            if isinstance(audit, dict) and audit.get("byte_diff") is not None:
                max_o1_diff = max(max_o1_diff, int(audit["byte_diff"]))

    # Also verify O(1) state bytes are invariant across all seeds per IMM arm
    for arm in records[0].get("arms", {}):
        if not classify_model(arm)[1]:
            continue
        o1_vals = [
            int(r["arms"][arm]["o1_state_bytes"])
            for r in records
            if isinstance(r.get("arms", {}).get(arm), dict) and r["arms"][arm].get("o1_state_bytes") is not None
        ]
        if o1_vals:
            max_o1_diff = max(max_o1_diff, max(o1_vals) - min(o1_vals))

    fp_limit = float(gates.get("future_peek_max", 1e-5))
    if max_fp > fp_limit:
        failures.append(f"Pool {pool}: future_peek_max={max_fp} > {fp_limit}")
    if max_sg != 0.0:
        failures.append(f"Pool {pool}: y_test_scramble_gap={max_sg} != 0.0")
    if max_o1_diff != 0:
        failures.append(f"Pool {pool}: o1_byte_diff={max_o1_diff} != 0")
    if nan_inf_total != 0:
        failures.append(f"Pool {pool}: nan_inf_count={nan_inf_total} != 0")

    rep_seed = int(gates.get("repeat_seed_stage2", 51) if pool in ("2A", "2B") else gates.get("repeat_seed_stage1", 51))
    repeat_audit: dict[str, Any]
    if repeat_rec is not None:
        base_rec = next((r for r in records if int(r["seed"]) == rep_seed), None)
        if base_rec is None:
            repeat_audit = {"status": "MISSING_BASE_SEED", "max_diff": None, "exact": False}
            failures.append(f"Pool {pool}: repeat seed {rep_seed} base record missing")
        else:
            d_val, d_path = _max_json_diff(base_rec, repeat_rec)
            exact_ok = float(d_val) <= float(gates.get("repeat_diff_max", 0.0))
            repeat_audit = {"status": "CHECKED", "max_diff": float(d_val), "path": d_path, "exact": bool(exact_ok)}
            if not exact_ok:
                failures.append(f"Pool {pool}: repeat_diff={d_val} > 0 at {d_path}")
    elif smoke:
        repeat_audit = {"status": "SMOKE_SKIPPED", "max_diff": 0.0, "path": "", "exact": True}
    else:
        repeat_audit = {"status": "MISSING_REPEAT", "max_diff": None, "exact": False}
        failures.append(f"Pool {pool}: missing seed_{rep_seed}_repeat.json")

    seeds = [int(r["seed"]) for r in records]
    arm_names = list(records[0]["arms"].keys())
    primary_arm = arm_names[0]

    if pool == "1C":
        arms_sum: dict[str, Any] = {}
        comp_by_arm: dict[str, list[float]] = {}
        slice_names = [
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
        for arm in arm_names:
            t_comp = [float(r["arms"][arm]["test_composite"]) for r in records]
            v_comp = [float(r["arms"][arm]["val_composite"]) for r in records]
            cal_nlls = [float(r["arms"][arm]["cal_nll"]) for r in records if r["arms"][arm].get("cal_nll") is not None]
            raw_nlls = [float(r["arms"][arm]["nll"]) for r in records if r["arms"][arm].get("nll") is not None]
            eces = [float(r["arms"][arm]["ece_15"]) for r in records if r["arms"][arm].get("ece_15") is not None]
            cal_eces = [float(r["arms"][arm]["cal_ece_15"]) for r in records if r["arms"][arm].get("cal_ece_15") is not None]
            vrams = [float(r["arms"][arm]["peak_vram_mib"]) for r in records if r["arms"][arm].get("peak_vram_mib") is not None]
            lats = [float(r["arms"][arm]["xray"]["ms_per_step"]) for r in records if (r["arms"][arm].get("xray") or {}).get("ms_per_step") is not None]
            adiffs = [
                float(r["arms"][arm]["diagnostics_core"]["gate_stats"]["a_diff"])
                for r in records
                if isinstance(r["arms"][arm].get("diagnostics_core"), dict)
            ]
            by_sl: dict[str, Any] = {}
            for s_grp, s_k in slice_names:
                s_accs = [float(r["arms"][arm]["test_slices"][s_grp][s_k]["acc"]) for r in records]
                s_nlls = [float(r["arms"][arm]["test_slices"][s_grp][s_k]["nll"]) for r in records]
                by_sl[f"{s_grp}_{s_k}"] = {
                    "acc": _mean_std_ddof1(s_accs),
                    "nll": _mean_std_ddof1(s_nlls),
                }
            comp_by_arm[arm] = t_comp
            arms_sum[arm] = {
                "param_counts": records[0]["arms"][arm].get("param_counts"),
                "o1_state_bytes": records[0]["arms"][arm].get("o1_state_bytes"),
                "val_composite": _mean_std_ddof1(v_comp),
                "test_composite": _mean_std_ddof1(t_comp),
                "nll": _mean_std_ddof1(raw_nlls),
                "cal_nll": _mean_std_ddof1(cal_nlls),
                "ece_15": _mean_std_ddof1(eces),
                "cal_ece_15": _mean_std_ddof1(cal_eces),
                "a_diff": _mean_std_ddof1(adiffs),
                "latency_ms": _mean_std_ddof1(lats),
                "peak_vram_mib": _mean_std_ddof1(vrams),
                "by_slice": by_sl,
            }
        wilcoxon: dict[str, Any] = {}
        for rival in arm_names[1:]:
            diffs = np.asarray(comp_by_arm[primary_arm], dtype=np.float64) - np.asarray(comp_by_arm[rival], dtype=np.float64)
            wilcoxon[rival] = {
                "test_composite_mean_diff": float(diffs.mean()),
                "test_composite_std_ddof1": float(diffs.std(ddof=STD_DDOF)) if diffs.size > 1 else None,
                "p_wilcoxon_2sided": float(exact_wilcoxon_two_sided(diffs)) if diffs.size >= 2 else None,
                "n_seeds": int(diffs.size),
            }
        summary = {
            "stage": "v1_37_1_scaling",
            "pool": "1C",
            "tier": "Core_88k",
            "smoke": bool(smoke),
            "n_seeds": len(seeds),
            "seeds": seeds,
            "primary_arm": primary_arm,
            "arms": arms_sum,
            "exact_wilcoxon": wilcoxon,
            "repeat_audit": repeat_audit,
            "structural_invariants": {
                "future_peek_max": float(max_fp),
                "y_test_scramble_gap": float(max_sg),
                "o1_byte_diff": int(max_o1_diff),
                "nan_inf_count": int(nan_inf_total),
                "repeat_diff": repeat_audit.get("max_diff"),
            },
            "public_beat_claim": False,
            "is_general_model": False,
            "signed_by_model": SIGNED_BY_MODEL,
        }
        return summary, failures

    split_names = list(records[0]["arms"][primary_arm]["splits"].keys())
    arms_sum_bb: dict[str, Any] = {}
    comp_acc_by_arm: dict[str, list[float]] = {}
    comp_cnll_by_arm: dict[str, list[float]] = {}
    split_acc_by_arm: dict[tuple[str, str], list[float]] = {}

    for arm in arm_names:
        by_sp: dict[str, Any] = {}
        for sp in split_names:
            sp_recs = [r["arms"][arm]["splits"][sp] for r in records if not r["arms"][arm]["splits"][sp].get("oom")]
            accs = [float(x["acc"]) for x in sp_recs]
            nlls = [float(x["nll"]) for x in sp_recs if x.get("nll") is not None]
            cnlls = [float(x["cal_nll"]) for x in sp_recs if x.get("cal_nll") is not None]
            eces = [float(x["ece_15"]) for x in sp_recs if x.get("ece_15") is not None]
            ceces = [float(x["cal_ece_15"]) for x in sp_recs if x.get("cal_ece_15") is not None]
            split_acc_by_arm[(arm, sp)] = accs
            by_sp[sp] = {
                "acc": _mean_std_ddof1(accs),
                "nll": _mean_std_ddof1(nlls),
                "cal_nll": _mean_std_ddof1(cnlls),
                "ece_15": _mean_std_ddof1(eces),
                "cal_ece_15": _mean_std_ddof1(ceces),
                "n_oom": sum(1 for r in records if r["arms"][arm]["splits"][sp].get("oom")),
            }
        c_accs = [
            float(np.mean([float(r["arms"][arm]["splits"][sp]["acc"]) for sp in split_names if not r["arms"][arm]["splits"][sp].get("oom")]))
            for r in records
        ]
        c_nlls = [
            float(np.mean([float(r["arms"][arm]["splits"][sp]["nll"]) for sp in split_names if (not r["arms"][arm]["splits"][sp].get("oom")) and r["arms"][arm]["splits"][sp].get("nll") is not None]))
            for r in records
        ]
        c_cnlls = [
            float(np.mean([float(r["arms"][arm]["splits"][sp]["cal_nll"]) for sp in split_names if not r["arms"][arm]["splits"][sp].get("oom")]))
            for r in records
        ]
        adiffs = [
            float(r["arms"][arm]["diagnostics_val_short_haystack"]["gate_stats"]["a_diff"])
            for r in records
            if isinstance(r["arms"][arm].get("diagnostics_val_short_haystack"), dict)
        ]
        lats = [float(r["arms"][arm]["eval_ms_per_query"]) for r in records if r["arms"][arm].get("eval_ms_per_query") is not None]
        vrams = [float(r["arms"][arm]["peak_vram_mib"]) for r in records if r["arms"][arm].get("peak_vram_mib") is not None]
        comp_acc_by_arm[arm] = c_accs
        comp_cnll_by_arm[arm] = c_cnlls
        arms_sum_bb[arm] = {
            "param_counts": records[0]["arms"][arm].get("param_counts"),
            "o1_state_bytes": records[0]["arms"][arm].get("o1_state_bytes"),
            "by_split": by_sp,
            "composite_acc": _mean_std_ddof1(c_accs),
            "composite_nll": _mean_std_ddof1(c_nlls),
            "composite_cal_nll": _mean_std_ddof1(c_cnlls),
            "a_diff": _mean_std_ddof1(adiffs),
            "latency_ms": _mean_std_ddof1(lats),
            "peak_vram_mib": _mean_std_ddof1(vrams),
        }

    wilcoxon_bb: dict[str, Any] = {}
    for rival in arm_names[1:]:
        diffs = np.asarray(comp_acc_by_arm[primary_arm], dtype=np.float64) - np.asarray(comp_acc_by_arm[rival], dtype=np.float64)
        nll_diffs = np.asarray(comp_cnll_by_arm[primary_arm], dtype=np.float64) - np.asarray(comp_cnll_by_arm[rival], dtype=np.float64)
        by_sp_wx: dict[str, Any] = {}
        for sp in split_names:
            pa = split_acc_by_arm[(primary_arm, sp)]
            ra = split_acc_by_arm[(rival, sp)]
            if len(pa) == len(ra) and len(pa) >= 2:
                sd = np.asarray(pa, dtype=np.float64) - np.asarray(ra, dtype=np.float64)
                by_sp_wx[sp] = {
                    "mean_diff": float(sd.mean()),
                    "std_diff_ddof1": float(sd.std(ddof=STD_DDOF)),
                    "p_wilcoxon_2sided": float(exact_wilcoxon_two_sided(sd)),
                }
        wilcoxon_bb[rival] = {
            "mean_diff": float(diffs.mean()),
            "std_diff_ddof1": float(diffs.std(ddof=STD_DDOF)) if diffs.size > 1 else None,
            "p_wilcoxon_2sided": float(exact_wilcoxon_two_sided(diffs)) if diffs.size >= 2 else None,
            "cal_nll_mean_diff": float(nll_diffs.mean()),
            "cal_nll_std_diff_ddof1": float(nll_diffs.std(ddof=STD_DDOF)) if nll_diffs.size > 1 else None,
            "cal_nll_p_wilcoxon_2sided": float(exact_wilcoxon_two_sided(nll_diffs)) if nll_diffs.size >= 2 else None,
            "by_split": by_sp_wx,
            "n_seeds": int(diffs.size),
        }

    summary_bb = {
        "stage": "v1_37_1_scaling",
        "pool": pool,
        "tier": str(records[0].get("tier", "")),
        "smoke": bool(smoke),
        "n_seeds": len(seeds),
        "seeds": seeds,
        "primary_arm": primary_arm,
        "arms": arms_sum_bb,
        "exact_wilcoxon": wilcoxon_bb,
        "repeat_audit": repeat_audit,
        "structural_invariants": {
            "future_peek_max": float(max_fp),
            "y_test_scramble_gap": float(max_sg),
            "o1_byte_diff": int(max_o1_diff),
            "nan_inf_count": int(nan_inf_total),
            "repeat_diff": repeat_audit.get("max_diff"),
        },
        "public_beat_claim": False,
        "is_general_model": False,
        "signed_by_model": SIGNED_BY_MODEL,
    }
    return summary_bb, failures


def compute_scaling_regressions(
    pool_summaries: dict[str, dict[str, Any]],
    pool_records: dict[str, list[dict[str, Any]]],
) -> dict[str, Any]:
    """Compute 4-tier log-linear scaling regressions (S_250k -> M_1M -> L_4M -> XL_10M)."""
    tiers = ("S_250k", "M_1M", "L_4M", "XL_10M")
    if not all(POOL_FOR_TIER[t] in pool_summaries for t in tiers):
        return {}
    arms = ("IMM-DualSpeed", "IMM-Standard", "GatedDeltaNet-Fair", "CausalTF-RoPE-Fair")
    out: dict[str, Any] = {"tiers": list(tiers), "by_arm": {}, "wilcoxon_slopes_vs_dualspeed": {}}

    per_seed_slopes: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))

    for arm in arms:
        xs_active: list[float] = []
        xs_nominal: list[float] = []
        y_comp_acc: list[float] = []
        y_comp_cnll: list[float] = []
        y_long_acc: list[float] = []
        y_vsh_acc: list[float] = []
        y_0k_acc: list[float] = []
        y_32k_acc: list[float] = []

        for tn in tiers:
            pn = POOL_FOR_TIER[tn]
            am = pool_summaries[pn]["arms"].get(arm)
            if not isinstance(am, dict):
                continue
            ap = (am.get("param_counts") or {}).get("non_emb") or TIER_NOMINAL_PARAMS[tn]
            xs_active.append(math.log10(float(ap)))
            xs_nominal.append(math.log10(float(TIER_NOMINAL_PARAMS[tn])))
            y_comp_acc.append(float(am["composite_acc"]["mean"]))
            y_comp_cnll.append(float(am["composite_cal_nll"]["mean"]))
            by_sp = am.get("by_split", {})
            lc_vals = [float(by_sp[sp]["acc"]["mean"]) for sp in ("8k", "16k", "32k") if sp in by_sp and by_sp[sp]["acc"]["mean"] is not None]
            y_long_acc.append(float(np.mean(lc_vals)) if lc_vals else 0.0)
            y_vsh_acc.append(float(by_sp["val_short_haystack"]["acc"]["mean"]))
            y_0k_acc.append(float(by_sp["0k"]["acc"]["mean"]))
            if "32k" in by_sp and by_sp["32k"]["acc"]["mean"] is not None:
                y_32k_acc.append(float(by_sp["32k"]["acc"]["mean"]))

        arm_reg = {
            "composite_acc_vs_log10_active": _ols_log10(xs_active, y_comp_acc),
            "composite_acc_vs_log10_nominal": _ols_log10(xs_nominal, y_comp_acc),
            "composite_cal_nll_vs_log10_active": _ols_log10(xs_active, y_comp_cnll),
            "long_context_acc_vs_log10_active": _ols_log10(xs_active, y_long_acc),
            "val_short_haystack_acc_vs_log10_active": _ols_log10(xs_active, y_vsh_acc),
            "0k_acc_vs_log10_active": _ols_log10(xs_active, y_0k_acc),
            "32k_acc_vs_log10_active": _ols_log10(xs_active[: len(y_32k_acc)], y_32k_acc) if len(y_32k_acc) == len(tiers) else None,
        }

        # Paired per-seed slopes across the 4 tiers
        seed_maps = [
            {int(r["seed"]): r["arms"][arm] for r in pool_records[POOL_FOR_TIER[tn]] if arm in r.get("arms", {})}
            for tn in tiers
        ]
        common_seeds = sorted(set.intersection(*(set(m.keys()) for m in seed_maps)))
        for sd in common_seeds:
            xs_s, ya_s, yn_s, ylc_s = [], [], [], []
            for tn, smap in zip(tiers, seed_maps):
                ad = smap[sd]
                ap_s = (ad.get("param_counts") or {}).get("non_emb") or TIER_NOMINAL_PARAMS[tn]
                xs_s.append(math.log10(float(ap_s)))
                splits = ad["splits"]
                accs = [float(splits[sp]["acc"]) for sp in splits if not splits[sp].get("oom")]
                cnlls = [float(splits[sp]["cal_nll"]) for sp in splits if not splits[sp].get("oom")]
                lcs = [float(splits[sp]["acc"]) for sp in ("8k", "16k", "32k") if sp in splits and not splits[sp].get("oom")]
                ya_s.append(float(np.mean(accs)))
                yn_s.append(float(np.mean(cnlls)))
                ylc_s.append(float(np.mean(lcs)) if lcs else 0.0)
            for mk, ys_k in (("composite_acc", ya_s), ("composite_cal_nll", yn_s), ("long_context_acc", ylc_s)):
                reg_s = _ols_log10(xs_s, ys_k)
                if reg_s is not None:
                    per_seed_slopes[arm][mk].append(float(reg_s["slope_per_decade"]))
        arm_reg["per_seed_slope_stats"] = {
            mk: _mean_std_ddof1(vals) for mk, vals in per_seed_slopes[arm].items()
        }
        out["by_arm"][arm] = arm_reg

    prim = "IMM-DualSpeed"
    for rival in arms[1:]:
        r_map: dict[str, Any] = {}
        for mk in ("composite_acc", "composite_cal_nll", "long_context_acc"):
            p_vals = per_seed_slopes[prim].get(mk, [])
            r_vals = per_seed_slopes[rival].get(mk, [])
            if len(p_vals) == len(r_vals) and len(p_vals) >= 2:
                diffs = np.asarray(p_vals, dtype=np.float64) - np.asarray(r_vals, dtype=np.float64)
                r_map[mk] = {
                    "mean_slope_diff": float(diffs.mean()),
                    "std_slope_diff_ddof1": float(diffs.std(ddof=STD_DDOF)),
                    "p_wilcoxon_2sided": float(exact_wilcoxon_two_sided(diffs)),
                }
        out["wilcoxon_slopes_vs_dualspeed"][rival] = r_map
    return out


def _make_summary_row(
    *,
    stage: str,
    campaign_version: str,
    benchmark: str,
    split: str,
    model_variant: str,
    gate_status: str,
    source_path: str,
    n_seeds: Any = None,
    active_params: Any = None,
    total_params: Any = None,
    embedding_params: Any = None,
    o1_state_bytes: Any = None,
    primary_score: Any = None,
    primary_score_sd: Any = None,
    secondary_score: Any = None,
    secondary_score_sd: Any = None,
    nll_or_loss: Any = None,
    nll_or_loss_sd: Any = None,
    cal_nll: Any = None,
    cal_nll_sd: Any = None,
    ece_15: Any = None,
    beta_diff: Any = None,
    beta_diff_sd: Any = None,
    latency_ms: Any = None,
    memory_mb: Any = None,
    p_value_wilcoxon: Any = None,
) -> dict[str, str]:
    arch, is_imm = classify_model(model_variant)
    return {
        "stage": fmt_str(stage),
        "campaign_version": fmt_str(campaign_version),
        "benchmark": fmt_str(benchmark),
        "split": fmt_str(split),
        "model_variant": fmt_str(model_variant),
        "architecture_family": arch,
        "is_imm": fmt_bool(is_imm),
        "gate_status": fmt_str(gate_status),
        "n_seeds": fmt_int(n_seeds),
        "active_params": fmt_int(active_params),
        "total_params": fmt_int(total_params),
        "embedding_params": fmt_int(embedding_params),
        "o1_state_bytes": fmt_int(o1_state_bytes),
        "primary_score": fmt_num(primary_score),
        "primary_score_sd": fmt_num(primary_score_sd),
        "secondary_score": fmt_num(secondary_score),
        "secondary_score_sd": fmt_num(secondary_score_sd),
        "nll_or_loss": fmt_num(nll_or_loss),
        "nll_or_loss_sd": fmt_num(nll_or_loss_sd),
        "cal_nll": fmt_num(cal_nll),
        "cal_nll_sd": fmt_num(cal_nll_sd),
        "ece_15": fmt_num(ece_15),
        "beta_diff": fmt_num(beta_diff),
        "beta_diff_sd": fmt_num(beta_diff_sd),
        "auroc": "NA",
        "latency_ms": fmt_num(latency_ms),
        "memory_mb": fmt_num(memory_mb),
        "p_value_wilcoxon": fmt_num(p_value_wilcoxon),
        "source_path": source_path,
    }


def _make_seed_row(
    *,
    seed: int,
    is_repeat: bool,
    stage: str,
    campaign_version: str,
    benchmark: str,
    split: str,
    model_variant: str,
    source_path: str,
    block_size: Any = None,
    active_params: Any = None,
    o1_state_bytes: Any = None,
    accuracy: Any = None,
    nll_or_loss: Any = None,
    cal_nll: Any = None,
    ece_15: Any = None,
    beta_fact: Any = None,
    beta_distractor: Any = None,
    beta_diff: Any = None,
    latency_ms: Any = None,
    memory_mb: Any = None,
) -> dict[str, str]:
    arch, is_imm = classify_model(model_variant)
    return {
        "seed": fmt_int(seed),
        "is_repeat": fmt_bool(is_repeat),
        "stage": fmt_str(stage),
        "campaign_version": fmt_str(campaign_version),
        "benchmark": fmt_str(benchmark),
        "split": fmt_str(split),
        "model_variant": fmt_str(model_variant),
        "architecture_family": arch,
        "is_imm": fmt_bool(is_imm),
        "block_size": fmt_int(block_size),
        "active_params": fmt_int(active_params),
        "o1_state_bytes": fmt_int(o1_state_bytes),
        "accuracy": fmt_num(accuracy),
        "nll_or_loss": fmt_num(nll_or_loss),
        "cal_nll": fmt_num(cal_nll),
        "ece_15": fmt_num(ece_15),
        "beta_fact": fmt_num(beta_fact),
        "beta_distractor": fmt_num(beta_distractor),
        "beta_diff": fmt_num(beta_diff),
        "latency_ms": fmt_num(latency_ms),
        "memory_mb": fmt_num(memory_mb),
        "source_path": source_path,
    }


def _make_kernel_row(
    *,
    campaign_version: str,
    kernel_name: str,
    model_variant: str,
    device_label: str,
    source_path: str,
    tier: Any = None,
    compute_cap: Any = None,
    precision_mode: Any = "fp32",
    block_size: Any = None,
    batch_size: Any = None,
    seq_len_tokens: Any = None,
    n_blocks: Any = None,
    h_cab: Any = None,
    l_cab: Any = None,
    active_params: Any = None,
    o1_state_bytes: Any = None,
    latency_ms: Any = None,
    speedup_vs_baseline: Any = None,
    memory_mb: Any = None,
    bwd_smem_bytes: Any = None,
    max_fwd_diff: Any = None,
    max_rel_grad_err: Any = None,
    min_cos: Any = None,
    repeat_diff: Any = None,
    parity_pass: Any = None,
) -> dict[str, str]:
    return {
        "campaign_version": fmt_str(campaign_version),
        "kernel_name": fmt_str(kernel_name),
        "model_variant": fmt_str(model_variant),
        "tier": fmt_str(tier),
        "device_label": normalize_device(device_label),
        "compute_cap": fmt_str(compute_cap),
        "precision_mode": fmt_str(precision_mode),
        "block_size": fmt_int(block_size),
        "batch_size": fmt_int(batch_size),
        "seq_len_tokens": fmt_int(seq_len_tokens),
        "n_blocks": fmt_int(n_blocks),
        "h_cab": fmt_int(h_cab),
        "l_cab": fmt_int(l_cab),
        "active_params": fmt_int(active_params),
        "o1_state_bytes": fmt_int(o1_state_bytes),
        "latency_ms": fmt_num(latency_ms),
        "speedup_vs_baseline": fmt_num(speedup_vs_baseline),
        "memory_mb": fmt_num(memory_mb),
        "bwd_smem_bytes": fmt_int(bwd_smem_bytes),
        "max_fwd_diff": fmt_num(max_fwd_diff),
        "max_rel_grad_err": fmt_num(max_rel_grad_err),
        "min_cos": fmt_num(min_cos),
        "repeat_diff": fmt_num(repeat_diff),
        "parity_pass": fmt_bool(parity_pass),
        "source_path": source_path,
    }


def _dynamics_row(
    *,
    campaign_version: str,
    regime: str,
    benchmark: str,
    tier: str,
    seed: int,
    model_variant: str,
    pt: dict[str, Any],
    is_final: bool,
    source_path: str,
) -> dict[str, str]:
    g_lie = pt.get("grad_rms_lie_monoid")
    g_wk = pt.get("grad_rms_kv_wk")
    g_ratio = (float(g_lie) / float(g_wk)) if (g_lie is not None and g_wk not in (None, 0, 0.0)) else None
    return {
        "campaign_version": fmt_str(campaign_version),
        "regime": fmt_str(regime),
        "benchmark": fmt_str(benchmark),
        "tier": fmt_str(tier),
        "seed": fmt_int(seed),
        "model_variant": fmt_str(model_variant),
        "epoch": fmt_int(pt.get("epoch")),
        "is_final_epoch": fmt_bool(is_final),
        "train_loss": fmt_num(pt.get("train_loss")),
        "val_loss": fmt_num(pt.get("val_loss")),
        "val_acc": fmt_num(pt.get("val_acc")),
        "val_0k_acc": fmt_num(pt.get("val_0k_acc")),
        "val_s1": fmt_num(pt.get("val_S1")),
        "val_s2": fmt_num(pt.get("val_S2")),
        "val_s3": fmt_num(pt.get("val_S3")),
        "val_s4": fmt_num(pt.get("val_S4")),
        "corpus_dead_slots_frac": fmt_num(pt.get("corpus_dead_slots_frac")),
        "per_trace_active_slots_mean": fmt_num(pt.get("per_trace_active_slots_mean")),
        "a_fact_mean": fmt_num(pt.get("a_fact_mean")),
        "a_distractor_mean": fmt_num(pt.get("a_distractor_mean")),
        "a_diff": fmt_num(pt.get("a_diff")),
        "w_kv_mean": fmt_num(pt.get("w_kv_mean")),
        "gamma_rot_mean": fmt_num(pt.get("gamma_rot_mean")),
        "pointer_step_rad_mean": fmt_num(pt.get("pointer_step_rad_mean")),
        "rho_ptr_mean": fmt_num(pt.get("rho_ptr_mean")),
        "kappa_ptr_mean": fmt_num(pt.get("kappa_ptr_mean")),
        "occ_total_mean": fmt_num(pt.get("occ_total_mean")),
        "occ_max_slot_mean": fmt_num(pt.get("occ_max_slot_mean")),
        "c_marshal_mean": fmt_num(pt.get("c_marshal_mean")),
        "kappa_marshal_mean": fmt_num(pt.get("kappa_marshal_mean")),
        "gamma_vip_mean": fmt_num(pt.get("gamma_vip_mean")),
        "b_open_mean": fmt_num(pt.get("b_open_mean")),
        "backpressure_p_mean": fmt_num(pt.get("backpressure_p_mean")),
        "vip_score_fact_mean": fmt_num(pt.get("vip_score_fact_mean")),
        "vip_score_distractor_mean": fmt_num(pt.get("vip_score_distractor_mean")),
        "eta_vip_mean": fmt_num(pt.get("eta_vip_mean")),
        "b_bar_mean": fmt_num(pt.get("b_bar_mean")),
        "bar_sink_share_fact_mean": fmt_num(pt.get("bar_sink_share_fact_mean")),
        "bar_sink_share_distractor_mean": fmt_num(pt.get("bar_sink_share_distractor_mean")),
        "turnover_delta_mean": fmt_num(pt.get("turnover_delta_mean")),
        "kv_to_lie_coupling_rms": fmt_num(pt.get("kv_to_lie_coupling_rms")),
        "rms_lie_out": fmt_num(pt.get("rms_lie_out")),
        "rms_kv_out": fmt_num(pt.get("rms_kv_out")),
        "lie_to_kv_rms_ratio": fmt_num(pt.get("lie_to_kv_rms_ratio")),
        "alpha_kv_mean": fmt_num(pt.get("alpha_kv_mean")),
        "min_eig_lambda": fmt_num(pt.get("min_eig_lambda")),
        "grad_rms_lie_monoid": fmt_num(g_lie),
        "grad_rms_iekf_theta_q": fmt_num(pt.get("grad_rms_iekf_theta_q")),
        "grad_rms_kv_wk": fmt_num(g_wk),
        "grad_rms_kv_wv": fmt_num(pt.get("grad_rms_kv_wv")),
        "grad_rms_gate_a": fmt_num(pt.get("grad_rms_gate_a")),
        "grad_rms_kv2lie": fmt_num(pt.get("grad_rms_kv2lie")),
        "grad_rms_marshal_vip": fmt_num(pt.get("grad_rms_marshal_vip")),
        "lie_to_kv_wk_grad_ratio": fmt_num(g_ratio),
        "source_path": source_path,
    }


def _forensics_row(
    *,
    campaign_version: str,
    revision: str,
    probe_id: str,
    regime: str,
    tier: str,
    model_variant: str,
    device_label: str,
    gate_passed: Any,
    funnel_decision: str,
    source_path: str,
    metric_name: str = "NA",
    metric_value: Any = None,
    gate_threshold: Any = None,
    primary_failure_mode: str = "NONE",
    slot_health: dict[str, Any] | None = None,
    error_tax: dict[str, Any] | None = None,
    gate_stats: dict[str, Any] | None = None,
    wall_clock_s: Any = None,
) -> dict[str, str]:
    sh = slot_health or {}
    et = error_tax or {}
    gs = gate_stats or {}
    return {
        "campaign_version": fmt_str(campaign_version),
        "revision": fmt_str(revision),
        "probe_id": fmt_str(probe_id),
        "regime": fmt_str(regime),
        "tier": fmt_str(tier),
        "model_variant": fmt_str(model_variant),
        "device_label": normalize_device(device_label),
        "gate_passed": fmt_bool(gate_passed),
        "funnel_decision": fmt_str(funnel_decision),
        "metric_name": fmt_str(metric_name),
        "metric_value": fmt_num(metric_value),
        "gate_threshold": fmt_num(gate_threshold),
        "primary_failure_mode": fmt_str(primary_failure_mode),
        "write_slot_entropy_norm": fmt_num(sh.get("write_slot_entropy_norm")),
        "read_slot_entropy_norm": fmt_num(sh.get("read_slot_entropy_norm")),
        "max_slot_write_share": fmt_num(sh.get("max_slot_write_share")),
        "corpus_dead_slots_frac": fmt_num(sh.get("corpus_dead_slots_frac")),
        "dead_slots_frac": fmt_num(sh.get("dead_slots_frac", sh.get("corpus_dead_slots_frac"))),
        "per_trace_active_slots_mean": fmt_num(sh.get("per_trace_active_slots_mean")),
        "key_offdiag_cos_rms": fmt_num(sh.get("key_offdiag_cos_rms")),
        "n_total": fmt_int(et.get("n_total")),
        "n_errors": fmt_int(et.get("n_errors")),
        "err_recency_trap_frac": fmt_num(et.get("err_recency_trap_frac")),
        "err_majority_collapse_frac": fmt_num(et.get("err_majority_collapse_frac")),
        "err_write_retention_miss_frac": fmt_num(et.get("err_write_retention_miss_frac")),
        "err_read_composition_miss_frac": fmt_num(et.get("err_read_composition_miss_frac")),
        "err_unwritten_or_evicted_frac": fmt_num(et.get("err_unwritten_or_evicted_frac")),
        "err_slot_collision_smear_frac": fmt_num(et.get("err_slot_collision_smear_frac")),
        "err_isolated_readout_miss_frac": fmt_num(et.get("err_isolated_readout_miss_frac")),
        "a_fact_mean": fmt_num(gs.get("a_fact_mean")),
        "a_distractor_mean": fmt_num(gs.get("a_distractor_mean")),
        "a_diff": fmt_num(gs.get("a_diff")),
        "w_kv_mean": fmt_num(gs.get("w_kv_mean")),
        "gamma_rot_mean": fmt_num(gs.get("gamma_rot_mean")),
        "pointer_step_rad_mean": fmt_num(gs.get("pointer_step_rad_mean")),
        "rho_ptr_mean": fmt_num(gs.get("rho_ptr_mean")),
        "kappa_ptr_mean": fmt_num(gs.get("kappa_ptr_mean")),
        "occ_total_mean": fmt_num(gs.get("occ_total_mean")),
        "occ_max_slot_mean": fmt_num(gs.get("occ_max_slot_mean")),
        "c_marshal_mean": fmt_num(gs.get("c_marshal_mean")),
        "kappa_marshal_mean": fmt_num(gs.get("kappa_marshal_mean")),
        "gamma_vip_mean": fmt_num(gs.get("gamma_vip_mean")),
        "b_open_mean": fmt_num(gs.get("b_open_mean")),
        "backpressure_p_mean": fmt_num(gs.get("backpressure_p_mean")),
        "vip_score_fact_mean": fmt_num(gs.get("vip_score_fact_mean")),
        "vip_score_distractor_mean": fmt_num(gs.get("vip_score_distractor_mean")),
        "eta_vip_mean": fmt_num(gs.get("eta_vip_mean")),
        "b_bar_mean": fmt_num(gs.get("b_bar_mean")),
        "bar_sink_share_fact_mean": fmt_num(gs.get("bar_sink_share_fact_mean")),
        "bar_sink_share_distractor_mean": fmt_num(gs.get("bar_sink_share_distractor_mean")),
        "turnover_delta_mean": fmt_num(gs.get("turnover_delta_mean")),
        "kv_to_lie_coupling_rms": fmt_num(gs.get("kv_to_lie_coupling_rms")),
        "rms_lie_out": fmt_num(gs.get("rms_lie_out")),
        "rms_kv_out": fmt_num(gs.get("rms_kv_out")),
        "lie_to_kv_rms_ratio": fmt_num(gs.get("lie_to_kv_rms_ratio")),
        "alpha_kv_mean": fmt_num(gs.get("alpha_kv_mean")),
        "min_eig_lambda": fmt_num(gs.get("min_eig_lambda")),
        "wall_clock_s": fmt_num(wall_clock_s),
        "source_path": source_path,
    }


def _collect_5_csvs(
    *,
    pool_summaries: dict[str, dict[str, Any]],
    pool_records: dict[str, list[dict[str, Any]]],
    repeat_records: dict[str, dict[str, Any]],
    latency_table: dict[str, Any] | None,
    structural_pass: bool,
    smoke: bool,
) -> tuple[list[dict[str, str]], list[dict[str, str]], list[dict[str, str]], list[dict[str, str]], list[dict[str, str]]]:
    summary_rows: list[dict[str, str]] = []
    seed_rows: list[dict[str, str]] = []
    kernel_rows: list[dict[str, str]] = []
    dynamics_rows: list[dict[str, str]] = []
    forensics_rows: list[dict[str, str]] = []

    gate_status = "PASS" if structural_pass else "FAIL"
    sfx = "_smoke" if smoke else ""

    for pool in sorted(pool_summaries.keys()):
        psum = pool_summaries[pool]
        cver = "v1.37.1:1" if pool in STAGE1_POOLS else "v1.37.1:2"
        tier = str(psum.get("tier", ""))
        bmk_base = "core_4slice" if pool == "1C" else "babilong"
        bmk = f"{bmk_base}_{pool}_{tier}"
        src_sum = _clean_source_path(f"micro_pool_{pool}_summary{sfx}.json")
        n_seeds = psum["n_seeds"]
        wx = psum.get("exact_wilcoxon", {})

        for arm, am in sorted(psum["arms"].items()):
            ap, tp, ep = _extract_param_nums(am.get("param_counts"))
            sb = am.get("o1_state_bytes")
            wx_arm = wx.get(arm, {}) if isinstance(wx.get(arm), dict) else {}
            lat_m = (am.get("latency_ms") or {}).get("mean")
            vram_m = (am.get("peak_vram_mib") or {}).get("mean")
            bd_d = am.get("a_diff") or {}

            if pool == "1C":
                tc = am["test_composite"]
                vc = am["val_composite"]
                cn = am.get("cal_nll") or {}
                rn = am.get("nll") or {}
                ec = am.get("ece_15") or {}
                summary_rows.append(
                    _make_summary_row(
                        stage="v1_37_1_scaling",
                        campaign_version=cver,
                        benchmark=bmk,
                        split="test_composite",
                        model_variant=arm,
                        gate_status=gate_status,
                        source_path=src_sum,
                        n_seeds=n_seeds,
                        active_params=ap,
                        total_params=tp,
                        embedding_params=ep,
                        o1_state_bytes=sb,
                        primary_score=tc.get("mean"),
                        primary_score_sd=tc.get("std_ddof1"),
                        secondary_score=vc.get("mean"),
                        secondary_score_sd=vc.get("std_ddof1"),
                        nll_or_loss=rn.get("mean"),
                        nll_or_loss_sd=rn.get("std_ddof1"),
                        cal_nll=cn.get("mean"),
                        cal_nll_sd=cn.get("std_ddof1"),
                        ece_15=ec.get("mean"),
                        beta_diff=bd_d.get("mean"),
                        beta_diff_sd=bd_d.get("std_ddof1"),
                        latency_ms=lat_m,
                        memory_mb=vram_m,
                        p_value_wilcoxon=wx_arm.get("p_wilcoxon_2sided"),
                    )
                )
                for sl_name, sm in sorted((am.get("by_slice") or {}).items()):
                    summary_rows.append(
                        _make_summary_row(
                            stage="v1_37_1_scaling",
                            campaign_version=cver,
                            benchmark=bmk,
                            split=sl_name,
                            model_variant=arm,
                            gate_status=gate_status,
                            source_path=src_sum,
                            n_seeds=n_seeds,
                            active_params=ap,
                            total_params=tp,
                            embedding_params=ep,
                            o1_state_bytes=sb,
                            primary_score=sm["acc"]["mean"],
                            primary_score_sd=sm["acc"]["std_ddof1"],
                            nll_or_loss=sm["nll"]["mean"],
                            nll_or_loss_sd=sm["nll"]["std_ddof1"],
                        )
                    )
            else:
                wx_sp_map = wx_arm.get("by_split", {}) if isinstance(wx_arm.get("by_split"), dict) else {}
                for sp, sm in sorted(am.get("by_split", {}).items()):
                    sp_p = (wx_sp_map.get(sp) or {}).get("p_wilcoxon_2sided")
                    summary_rows.append(
                        _make_summary_row(
                            stage="v1_37_1_scaling",
                            campaign_version=cver,
                            benchmark=bmk,
                            split=sp,
                            model_variant=arm,
                            gate_status=gate_status,
                            source_path=src_sum,
                            n_seeds=n_seeds,
                            active_params=ap,
                            total_params=tp,
                            embedding_params=ep,
                            o1_state_bytes=sb,
                            primary_score=sm["acc"]["mean"],
                            primary_score_sd=sm["acc"]["std_ddof1"],
                            nll_or_loss=(sm.get("nll") or {}).get("mean"),
                            nll_or_loss_sd=(sm.get("nll") or {}).get("std_ddof1"),
                            cal_nll=(sm.get("cal_nll") or {}).get("mean"),
                            cal_nll_sd=(sm.get("cal_nll") or {}).get("std_ddof1"),
                            ece_15=(sm.get("ece_15") or {}).get("mean"),
                            beta_diff=bd_d.get("mean") if sp == "val_short_haystack" else None,
                            beta_diff_sd=bd_d.get("std_ddof1") if sp == "val_short_haystack" else None,
                            latency_ms=lat_m if sp == "val_short_haystack" else None,
                            memory_mb=vram_m if sp == "val_short_haystack" else None,
                            p_value_wilcoxon=sp_p,
                        )
                    )
                ca = am["composite_acc"]
                ccn = am["composite_cal_nll"]
                cn = am.get("composite_nll") or {}
                summary_rows.append(
                    _make_summary_row(
                        stage="v1_37_1_scaling",
                        campaign_version=cver,
                        benchmark=bmk,
                        split="composite",
                        model_variant=arm,
                        gate_status=gate_status,
                        source_path=src_sum,
                        n_seeds=n_seeds,
                        active_params=ap,
                        total_params=tp,
                        embedding_params=ep,
                        o1_state_bytes=sb,
                        primary_score=ca.get("mean"),
                        primary_score_sd=ca.get("std_ddof1"),
                        nll_or_loss=cn.get("mean"),
                        nll_or_loss_sd=cn.get("std_ddof1"),
                        cal_nll=ccn.get("mean"),
                        cal_nll_sd=ccn.get("std_ddof1"),
                        beta_diff=bd_d.get("mean"),
                        beta_diff_sd=bd_d.get("std_ddof1"),
                        latency_ms=lat_m,
                        memory_mb=vram_m,
                        p_value_wilcoxon=wx_arm.get("p_wilcoxon_2sided"),
                    )
                )

    for pool in sorted(pool_records.keys()):
        cver = "v1.37.1:1" if pool in STAGE1_POOLS else "v1.37.1:2"
        all_recs = [(r, False) for r in pool_records[pool]]
        if pool in repeat_records:
            all_recs.append((repeat_records[pool], True))

        for rec, is_rep in all_recs:
            seed = int(rec["seed"])
            tier = str(rec.get("tier", ""))
            bmk_base = "core_4slice" if pool == "1C" else "babilong"
            bmk = f"{bmk_base}_{pool}_{tier}"
            rep_sfx = "_repeat" if is_rep else ("_smoke" if rec.get("smoke") else "")
            src_seed = _clean_source_path(f"micro_pool_{pool}_seed_{seed}{rep_sfx}.json")
            dev_lbl = rec.get("device_label") or (rec.get("device") or {}).get("gpu_name", "RTX_5070")

            for arm, am in sorted(rec.get("arms", {}).items()):
                ap, _, _ = _extract_param_nums(am.get("param_counts"))
                sb = am.get("o1_state_bytes")
                vram = am.get("peak_vram_mib")
                if pool == "1C":
                    dc = am.get("diagnostics_core") or {}
                    gs = dc.get("gate_stats") or {}
                    sh = dc.get("slot_health") or {}
                    et = dc.get("error_taxonomy") or {}
                    xr = am.get("xray") or {}
                    seed_rows.append(
                        _make_seed_row(
                            seed=seed,
                            is_repeat=is_rep,
                            stage="v1_37_1_scaling",
                            campaign_version=cver,
                            benchmark=bmk,
                            split="test_composite",
                            model_variant=arm,
                            source_path=src_seed,
                            block_size=1,
                            active_params=ap,
                            o1_state_bytes=sb,
                            accuracy=am.get("test_composite"),
                            nll_or_loss=am.get("nll"),
                            cal_nll=am.get("cal_nll"),
                            ece_15=am.get("ece_15"),
                            beta_fact=gs.get("a_fact_mean"),
                            beta_distractor=gs.get("a_distractor_mean"),
                            beta_diff=gs.get("a_diff"),
                            latency_ms=xr.get("ms_per_step"),
                            memory_mb=vram,
                        )
                    )
                    for s_grp, sub_d in sorted((am.get("test_slices") or {}).items()):
                        for s_k, sm in sorted(sub_d.items()):
                            seed_rows.append(
                                _make_seed_row(
                                    seed=seed,
                                    is_repeat=is_rep,
                                    stage="v1_37_1_scaling",
                                    campaign_version=cver,
                                    benchmark=bmk,
                                    split=f"{s_grp}_{s_k}",
                                    model_variant=arm,
                                    source_path=src_seed,
                                    block_size=1,
                                    active_params=ap,
                                    o1_state_bytes=sb,
                                    accuracy=sm.get("acc"),
                                    nll_or_loss=sm.get("nll"),
                                )
                            )
                    curve = (am.get("train_log") or {}).get("dynamics_curve") or []
                    if curve and not is_rep:
                        max_ep = max(int(pt["epoch"]) for pt in curve)
                        for pt in curve:
                            dynamics_rows.append(
                                _dynamics_row(
                                    campaign_version=cver,
                                    regime="statebench_core",
                                    benchmark=bmk,
                                    tier=tier,
                                    seed=seed,
                                    model_variant=arm,
                                    pt=pt,
                                    is_final=(int(pt["epoch"]) == max_ep),
                                    source_path=src_seed,
                                )
                            )
                    if isinstance(dc, dict) and gs and (seed == 51 and not is_rep):
                        forensics_rows.append(
                            _forensics_row(
                                campaign_version=cver,
                                revision=f"pool_{pool}_seed_{seed}",
                                probe_id=f"{pool}_core",
                                regime="statebench_core",
                                tier=tier,
                                model_variant=arm,
                                device_label=dev_lbl,
                                gate_passed=structural_pass,
                                funnel_decision=gate_status,
                                source_path=src_seed,
                                metric_name="test_composite",
                                metric_value=am.get("test_composite"),
                                slot_health=sh,
                                error_tax=et,
                                gate_stats=gs,
                                wall_clock_s=(am.get("train_log") or {}).get("train_wall_s"),
                            )
                        )
                else:
                    bs = am.get("block_size")
                    lat_ms = am.get("eval_ms_per_query")
                    dvsh = am.get("diagnostics_val_short_haystack") or {}
                    gs = dvsh.get("gate_stats") or {}
                    sh = dvsh.get("slot_health") or {}
                    et = dvsh.get("error_taxonomy") or {}
                    for sp, sm in sorted((am.get("splits") or {}).items()):
                        if sm.get("oom"):
                            continue
                        is_vsh = sp == "val_short_haystack"
                        seed_rows.append(
                            _make_seed_row(
                                seed=seed,
                                is_repeat=is_rep,
                                stage="v1_37_1_scaling",
                                campaign_version=cver,
                                benchmark=bmk,
                                split=sp,
                                model_variant=arm,
                                source_path=src_seed,
                                block_size=bs,
                                active_params=ap,
                                o1_state_bytes=sb,
                                accuracy=sm.get("acc"),
                                nll_or_loss=sm.get("nll"),
                                cal_nll=sm.get("cal_nll"),
                                ece_15=sm.get("ece_15"),
                                beta_fact=gs.get("a_fact_mean") if is_vsh else None,
                                beta_distractor=gs.get("a_distractor_mean") if is_vsh else None,
                                beta_diff=gs.get("a_diff") if is_vsh else None,
                                latency_ms=lat_ms if is_vsh else None,
                                memory_mb=vram if is_vsh else None,
                            )
                        )
                    curve = am.get("dynamics_curve") or []
                    if curve and not is_rep:
                        max_ep = max(int(pt["epoch"]) for pt in curve)
                        for pt in curve:
                            dynamics_rows.append(
                                _dynamics_row(
                                    campaign_version=cver,
                                    regime="babilong",
                                    benchmark=bmk,
                                    tier=tier,
                                    seed=seed,
                                    model_variant=arm,
                                    pt=pt,
                                    is_final=(int(pt["epoch"]) == max_ep),
                                    source_path=src_seed,
                                )
                            )
                    if isinstance(dvsh, dict) and gs and (seed == 51 and not is_rep):
                        forensics_rows.append(
                            _forensics_row(
                                campaign_version=cver,
                                revision=f"pool_{pool}_seed_{seed}",
                                probe_id=f"{pool}_babilong",
                                regime="babilong",
                                tier=tier,
                                model_variant=arm,
                                device_label=dev_lbl,
                                gate_passed=structural_pass,
                                funnel_decision=gate_status,
                                source_path=src_seed,
                                metric_name="val_short_acc",
                                metric_value=am.get("val_short_acc"),
                                slot_health=sh,
                                error_tax=et,
                                gate_stats=gs,
                                wall_clock_s=am.get("train_wall_s"),
                            )
                        )

    # Stage 2 latency/VRAM rows
    if isinstance(latency_table, dict):
        src_lat = _clean_source_path("latency_vram_table.json")
        for row in latency_table.get("rows", []):
            kernel_rows.append(
                _make_kernel_row(
                    campaign_version="v1.37.1:2",
                    kernel_name=row["kernel_name"],
                    model_variant=row["model_variant"],
                    tier=row.get("tier"),
                    device_label=row.get("device_label", "RTX_5070"),
                    compute_cap=row.get("compute_cap"),
                    precision_mode="fp32",
                    block_size=row.get("block_size"),
                    batch_size=row.get("batch_size"),
                    seq_len_tokens=row.get("seq_len_tokens"),
                    n_blocks=row.get("n_blocks"),
                    h_cab=row.get("h_cab"),
                    l_cab=row.get("l_cab"),
                    active_params=row.get("active_params"),
                    o1_state_bytes=row.get("o1_state_bytes"),
                    latency_ms=row.get("latency_ms"),
                    speedup_vs_baseline=row.get("speedup_vs_baseline"),
                    memory_mb=row.get("memory_mb"),
                    bwd_smem_bytes=row.get("bwd_smem_bytes"),
                    max_fwd_diff=row.get("max_fwd_diff"),
                    max_rel_grad_err=row.get("max_rel_grad_err"),
                    min_cos=row.get("min_cos"),
                    repeat_diff=row.get("repeat_diff"),
                    parity_pass=row.get("parity_pass"),
                    source_path=src_lat,
                )
            )

    # Also harvest Stage-0 Wave 3 napkin_probes_1_37_1.json telemetry if present
    np_path = REPO_ROOT / "public" / "data" / "v1_37_1_scaling" / "napkin_probes_1_37_1.json"
    if np_path.is_file():
        npd = json.loads(np_path.read_text(encoding="utf-8"))
        src_np = _clean_source_path("napkin_probes_1_37_1.json")
        p3 = npd.get("probe3_parity_o1_and_32k", {})
        iso = p3.get("iso_params", {})
        o1b = p3.get("o1_bytes", {})
        bwd_smem = p3.get("bwd_dyn_c16")
        ab_d = p3.get("latency_ab_vs_unfused") or {}
        ab_dev = ab_d.get("device", p3.get("cuda0_ref_device", "RTX_5070"))
        tier_hl = {"S_250k": (2, 2), "M_1M": (4, 2), "L_4M": (6, 2), "XL_10M": (8, 2)}
        for tn, td in sorted((ab_d.get("by_tier") or {}).items()):
            h_t, l_t = tier_hl.get(tn, (None, None))
            ap_t = ((iso.get(tn) or {}).get("IMM-DualSpeed") or {}).get("non_emb")
            sb_t = o1b.get(tn)
            for btag, bs_int in (("B1_32k", 1), ("B4_32k", 4)):
                bm = td.get(btag) or {}
                if bm.get("oom"):
                    continue
                b_short = btag.split("_", 1)[0]
                kernel_rows.append(
                    _make_kernel_row(
                        campaign_version="v1.37.1:0",
                        kernel_name=f"probe3_ab_32k_{tn}_{b_short}",
                        model_variant="IMM-DualSpeed",
                        tier=tn,
                        device_label=ab_dev,
                        block_size=16,
                        batch_size=bs_int,
                        seq_len_tokens=32768,
                        n_blocks=2048,
                        h_cab=h_t,
                        l_cab=l_t,
                        active_params=ap_t,
                        o1_state_bytes=sb_t,
                        latency_ms=bm.get("fused_ms_per_q"),
                        speedup_vs_baseline=bm.get("speedup_x"),
                        memory_mb=bm.get("fused_peak_vram_mib"),
                        bwd_smem_bytes=bwd_smem,
                        parity_pass=td.get("passed"),
                        source_path=src_np,
                    )
                )
                kernel_rows.append(
                    _make_kernel_row(
                        campaign_version="v1.37.1:0",
                        kernel_name=f"probe3_ab_32k_{tn}_{b_short}",
                        model_variant="IMM-DualSpeed-Unfused",
                        tier=tn,
                        device_label=ab_dev,
                        block_size=16,
                        batch_size=bs_int,
                        seq_len_tokens=32768,
                        n_blocks=2048,
                        h_cab=h_t,
                        l_cab=l_t,
                        active_params=ap_t,
                        o1_state_bytes=sb_t,
                        latency_ms=bm.get("unfused_ms_per_q"),
                        speedup_vs_baseline=1.0,
                        memory_mb=bm.get("unfused_peak_vram_mib"),
                        parity_pass=True,
                        source_path=src_np,
                    )
                )

    summary_rows.sort(key=lambda r: (r["campaign_version"], r["benchmark"], r["split"], r["model_variant"]))
    seed_rows.sort(key=lambda r: (r["campaign_version"], r["benchmark"], r["split"], r["model_variant"], int(r["seed"]), r["is_repeat"]))
    kernel_rows.sort(key=lambda r: (r["campaign_version"], r["kernel_name"], str(r["tier"]), r["device_label"], r["model_variant"]))
    dynamics_rows.sort(key=lambda r: (r["campaign_version"], r["regime"], str(r["tier"]), int(r["seed"]), r["model_variant"], int(r["epoch"])))
    forensics_rows.sort(key=lambda r: (r["campaign_version"], r["revision"], r["probe_id"], r["tier"], r["model_variant"]))
    return summary_rows, seed_rows, kernel_rows, dynamics_rows, forensics_rows


def write_and_validate_csv(
    path: Path,
    columns: list[str],
    rows: list[dict[str, str]],
    numeric_cols: set[str],
    bool_cols: set[str],
) -> int:
    import io

    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=columns, lineterminator="\n")
    writer.writeheader()
    for r in rows:
        writer.writerow({c: r[c] for c in columns})
    text = buf.getvalue()
    atomic_write_text(path, text)

    low = text.lower()
    for bad in FORBIDDEN_SUBSTRINGS:
        if bad in low:
            raise ValueError(f"Sanitization failure in {path.name}: forbidden substring {bad!r}")

    reader = csv.reader(io.StringIO(text))
    header = next(reader)
    if header != columns:
        raise ValueError(f"Header mismatch in {path.name}")
    for col in header:
        if not re.match(r"^[a-z][a-z0-9_]*$", col):
            raise ValueError(f"Non-snake_case column {col!r} in {path.name}")

    n_rows = 0
    for row_idx, row in enumerate(reader, start=2):
        if len(row) != len(columns):
            raise ValueError(f"{path.name}:{row_idx} col count {len(row)} != {len(columns)}")
        for col, val in zip(header, row):
            if val == "":
                raise ValueError(f"{path.name}:{row_idx} col {col} is empty string; expected 'NA'")
            if "±" in val or val.startswith("{") or val.startswith("["):
                raise ValueError(f"{path.name}:{row_idx} col {col} invalid formatting: {val}")
            if col in bool_cols and val not in ("TRUE", "FALSE", "NA"):
                raise ValueError(f"{path.name}:{row_idx} col {col} invalid bool: {val}")
            if col in numeric_cols and val != "NA":
                x = float(val)
                if not math.isfinite(x):
                    raise ValueError(f"{path.name}:{row_idx} col {col} non-finite: {val}")
            if col == "source_path" and (val.startswith("/") or ".worktrees" in val):
                raise ValueError(f"{path.name}:{row_idx} source_path not repo-relative: {val}")
        n_rows += 1
    return n_rows


def verify_campaign(
    *,
    phase: str,
    data_dir: Path,
    out_dir: Path,
    smoke: bool = False,
) -> dict[str, Any]:
    """Run campaign structural verification, statistical aggregation, scaling regression, and 5-CSV export."""
    gates_path = REPO_ROOT / "python" / "imm_v1_37_1_scaling" / "gates.json"
    gates = json.loads(gates_path.read_text(encoding="utf-8"))
    lock_check = verify_static_locks()
    failures: list[str] = list(lock_check["failures"])

    # Banned seed=209 scan across entire data_dir
    for p in sorted(data_dir.glob("*.json")):
        if "209" in p.name:
            failures.append(f"Forbidden seed=209 artifact present: {p.name}")

    pools = STAGE1_POOLS if phase == "stage1" else FULL_POOLS
    if not smoke:
        smoke_files = list(data_dir.glob("micro_pool_*_smoke.json"))
        prod_files = [p for p in data_dir.glob("micro_pool_*.json") if "_smoke" not in p.name]
        if smoke_files and not prod_files:
            smoke = True

    pool_records: dict[str, list[dict[str, Any]]] = {}
    repeat_records: dict[str, dict[str, Any]] = {}
    pool_summaries: dict[str, dict[str, Any]] = {}

    for pool in pools:
        if smoke:
            seeds = [int(gates.get("smoke_seed", 51))]
            sfx = "_smoke"
        else:
            seeds = [int(s) for s in (gates["stage2_seeds"] if pool in ("2A", "2B") else gates["funnel_seeds"])]
            sfx = ""
        if 209 in seeds:
            failures.append(f"seed=209 configured in pool {pool}")

        recs: list[dict[str, Any]] = []
        for s in seeds:
            sp_path = data_dir / f"micro_pool_{pool}_seed_{s}{sfx}.json"
            if not sp_path.is_file():
                failures.append(f"Missing pool {pool} seed file: {sp_path.name}")
                continue
            recs.append(json.loads(sp_path.read_text(encoding="utf-8")))
        pool_records[pool] = recs

        rep_seed = int(gates.get("repeat_seed_stage2", 51) if pool in ("2A", "2B") else gates.get("repeat_seed_stage1", 51))
        rep_path = data_dir / f"micro_pool_{pool}_seed_{rep_seed}_repeat{sfx}.json"
        if rep_path.is_file():
            repeat_records[pool] = json.loads(rep_path.read_text(encoding="utf-8"))

        if recs:
            psum, p_fails = _pool_record_stats_and_invariants(pool, recs, repeat_records.get(pool), smoke, gates)
            pool_summaries[pool] = psum
            failures.extend(p_fails)
            sum_out = out_dir / f"micro_pool_{pool}_summary{sfx}.json"
            atomic_write_json(sum_out, psum)

    latency_path = data_dir / "latency_vram_table.json"
    latency_table = json.loads(latency_path.read_text(encoding="utf-8")) if latency_path.is_file() else None
    if latency_table is not None:
        bad_lt = _count_nonfinite(latency_table, "latency_vram_table")
        if bad_lt:
            failures.append(f"NaN/Inf in latency_vram_table: {bad_lt[:5]}")

    scaling_reg = compute_scaling_regressions(pool_summaries, pool_records) if phase == "full" else {}

    structural_pass = len(failures) == 0
    summary_rows, seed_rows, kernel_rows, dynamics_rows, forensics_rows = _collect_5_csvs(
        pool_summaries=pool_summaries,
        pool_records=pool_records,
        repeat_records=repeat_records,
        latency_table=latency_table,
        structural_pass=structural_pass,
        smoke=smoke,
    )

    csv_dir = out_dir / "staged_csvs"
    csv_counts = {
        "imm_summary_metrics.csv": write_and_validate_csv(
            csv_dir / "imm_summary_metrics.csv",
            SUMMARY_COLUMNS,
            summary_rows,
            {
                "n_seeds", "active_params", "total_params", "embedding_params", "o1_state_bytes",
                "primary_score", "primary_score_sd", "secondary_score", "secondary_score_sd",
                "nll_or_loss", "nll_or_loss_sd", "cal_nll", "cal_nll_sd", "ece_15",
                "beta_diff", "beta_diff_sd", "auroc", "latency_ms", "memory_mb", "p_value_wilcoxon",
            },
            {"is_imm"},
        ),
        "imm_seed_runs.csv": write_and_validate_csv(
            csv_dir / "imm_seed_runs.csv",
            SEED_COLUMNS,
            seed_rows,
            {
                "seed", "block_size", "active_params", "o1_state_bytes",
                "accuracy", "nll_or_loss", "cal_nll", "ece_15",
                "beta_fact", "beta_distractor", "beta_diff", "latency_ms", "memory_mb",
            },
            {"is_repeat", "is_imm"},
        ),
        "imm_kernel_telemetry.csv": write_and_validate_csv(
            csv_dir / "imm_kernel_telemetry.csv",
            KERNEL_COLUMNS,
            kernel_rows,
            {
                "block_size", "batch_size", "seq_len_tokens", "n_blocks", "h_cab", "l_cab",
                "active_params", "o1_state_bytes", "latency_ms", "speedup_vs_baseline",
                "memory_mb", "bwd_smem_bytes", "max_fwd_diff", "max_rel_grad_err",
                "min_cos", "repeat_diff",
            },
            {"parity_pass"},
        ),
        "imm_training_dynamics.csv": write_and_validate_csv(
            csv_dir / "imm_training_dynamics.csv",
            TRAINING_DYNAMICS_COLUMNS,
            dynamics_rows,
            {
                "seed", "epoch", "train_loss", "val_loss", "val_acc", "val_0k_acc",
                "val_s1", "val_s2", "val_s3", "val_s4",
                "corpus_dead_slots_frac", "per_trace_active_slots_mean",
                "a_fact_mean", "a_distractor_mean", "a_diff", "w_kv_mean", "gamma_rot_mean",
                "pointer_step_rad_mean", "rho_ptr_mean", "kappa_ptr_mean",
                "occ_total_mean", "occ_max_slot_mean", "c_marshal_mean", "kappa_marshal_mean",
                "gamma_vip_mean", "b_open_mean", "backpressure_p_mean",
                "vip_score_fact_mean", "vip_score_distractor_mean",
                "eta_vip_mean", "b_bar_mean", "bar_sink_share_fact_mean", "bar_sink_share_distractor_mean",
                "turnover_delta_mean", "kv_to_lie_coupling_rms", "rms_lie_out", "rms_kv_out",
                "lie_to_kv_rms_ratio", "alpha_kv_mean", "min_eig_lambda",
                "grad_rms_lie_monoid", "grad_rms_iekf_theta_q", "grad_rms_kv_wk", "grad_rms_kv_wv",
                "grad_rms_gate_a", "grad_rms_kv2lie", "grad_rms_marshal_vip", "lie_to_kv_wk_grad_ratio",
            },
            {"is_final_epoch"},
        ),
        "imm_failure_forensics.csv": write_and_validate_csv(
            csv_dir / "imm_failure_forensics.csv",
            FAILURE_FORENSICS_COLUMNS,
            forensics_rows,
            {
                "metric_value", "gate_threshold",
                "write_slot_entropy_norm", "read_slot_entropy_norm", "max_slot_write_share",
                "corpus_dead_slots_frac", "dead_slots_frac", "per_trace_active_slots_mean",
                "key_offdiag_cos_rms", "n_total", "n_errors",
                "err_recency_trap_frac", "err_majority_collapse_frac",
                "err_write_retention_miss_frac", "err_read_composition_miss_frac",
                "err_unwritten_or_evicted_frac", "err_slot_collision_smear_frac",
                "err_isolated_readout_miss_frac",
                "a_fact_mean", "a_distractor_mean", "a_diff", "w_kv_mean", "gamma_rot_mean",
                "pointer_step_rad_mean", "rho_ptr_mean", "kappa_ptr_mean",
                "occ_total_mean", "occ_max_slot_mean", "c_marshal_mean", "kappa_marshal_mean",
                "gamma_vip_mean", "b_open_mean", "backpressure_p_mean",
                "vip_score_fact_mean", "vip_score_distractor_mean",
                "eta_vip_mean", "b_bar_mean", "bar_sink_share_fact_mean", "bar_sink_share_distractor_mean",
                "turnover_delta_mean", "kv_to_lie_coupling_rms", "rms_lie_out", "rms_kv_out",
                "lie_to_kv_rms_ratio", "alpha_kv_mean", "min_eig_lambda", "wall_clock_s",
            },
            {"gate_passed"},
        ),
    }

    report = {
        "schema": "imm_v1_37_1_campaign_verify_v1",
        "phase": phase,
        "smoke": bool(smoke),
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "verdict": "VERIFIED_CLEAN" if structural_pass else "STRUCTURAL_FAIL",
        "structural_pass": bool(structural_pass),
        "failure_count": len(failures),
        "failures": failures,
        "seed_209_excluded": not any("209" in f for f in failures),
        "ddof": STD_DDOF,
        "locks": lock_check,
        "pools": pool_summaries,
        "scaling_regressions": scaling_reg,
        "latency_vram_summary": latency_table.get("summary") if isinstance(latency_table, dict) else None,
        "csv_row_counts": csv_counts,
        "public_beat_claim": False,
        "is_general_model": False,
        "signed_by_model": SIGNED_BY_MODEL,
    }
    report_path = out_dir / f"verify_v1_37_1_campaign_{phase}.json"
    atomic_write_json(report_path, report)
    return report


def main() -> None:
    p = argparse.ArgumentParser(description="IMM v1.37.1 Stage B Campaign Verifier & 5-CSV Exporter")
    p.add_argument("--phase", default="full", choices=("stage1", "full"))
    p.add_argument("--data-dir", default="scratch/v1_37_1_results")
    p.add_argument("--out-dir", default="public/data/v1_37_1_scaling")
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()

    data_dir = Path(args.data_dir)
    if not data_dir.is_absolute():
        data_dir = REPO_ROOT / data_dir
    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = REPO_ROOT / out_dir

    rep = verify_campaign(phase=args.phase, data_dir=data_dir, out_dir=out_dir, smoke=bool(args.smoke))
    print(
        f"[verify_v1_37_1_campaign phase={args.phase} smoke={rep['smoke']}] "
        f"verdict={rep['verdict']} failures={rep['failure_count']} csvs={rep['csv_row_counts']}",
        flush=True,
    )
    if not rep["structural_pass"]:
        for f in rep["failures"]:
            print(f"  FAIL: {f}", file=sys.stderr, flush=True)
        sys.exit(2)


if __name__ == "__main__":
    main()
