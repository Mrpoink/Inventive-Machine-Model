"""Independent Gate-0 Adversarial Audit (`1.35.0-audit`) for IMM v1.35 Linear-Key-Write + L0 Fade + 10M Scaling.

Strict Separation of Powers:
  - Read-only inspection of `python/imm_kernels/`, `python/imm_v1_35_scaling/`,
    `public/data/v1_35_linear_key_scaling/*`, dataset manifests, and scratch artifacts.
  - Writes ONLY `public/data/verify_v1_35_0_stage0.json` (`allow_nan=False`).
  - Enforces:
    1. Determinism & Data: `CUBLAS_WORKSPACE_CONFIG=:4096:8`, `TRITON_DEFAULT_FP_FUSION=1`,
       `PYTHONHASHSEED=0`, `PYTHONDONTWRITEBYTECODE=1`, `allow_tf32=False`, `ddof=1`;
       `370/370` baseline SHA-256 manifest (`0` dirty tracked files), `449/449` dataset shards,
       `2,900` PG-19 distractors (`0` overlap), `pre_rev0_hyperparam_sha256 == sha256(gates.json)` (`0` Bucket C tuning).
    2. AST & Adversarial Spec-Diff (`spec_diff_violations` integer count + exact check list):
       - `0` AST zero-scaffold/oracle violations (`op2_absent==true`, `p_l0_bypass_drop==0.0`,
         `register_forward_pre_hook` + `torch.equal`, live negative-logit `BayesCal-Dir` monotonicity,
         5-tier `±3%` param counts, `d_ff >= d_model`, zero-param floor `0`, future-peek `<=1e-5`,
         target-scramble `==0.0`, non-empty numeric `gates.json`).
       - (a) `Pools 2A/2B` in `micro_pools_1_35.py`, `pool_jobs_1_35.py`, and `gates.json` use `[51..60]`
             (`N=10`, `repeat=51`), `seed=209` never used for test splits.
       - (b) NO `0.10x` `kv_wz` LR choke in `build_mup_optimizer_v135` and `kv_wz`/`kv_wz_read` initialized with `std=0.05`.
       - (c) NO `0.02` post-init weight-overwrite loop in `IMMCoreV135Model`.
       - (d) `persistent_cabinet_v135_cuda.py` implements `eta_k = (1.02f * g) / (g + 0.02f)` with live
             dual-GPU (`cuda:0` & `cuda:1`) FP64 parity (`<=1e-5` fwd, `<=3e-5` rel_grad, `repeat=0.0`).
       - (e) `Probe 2` (`n_probe_seeds==16`, `<12.0%`), `Probe 3` (`<=155.0/52.0 ms/q`), and
             `Probe 5b` (`err_unwritten <= 0.50`) thresholds are NOT loosened.
       - (f) `_require_stage0_unlocked` mechanically enforces `verify_v1_35_0_stage0.json`
             (`POST_STAGE0_AUDIT=="VERIFIED_CLEAN"` and `spec_diff_violations==0`).
    3. Stage-0 Honest Hard-Stop Integrity: `stage1_unlocked==False`, `funnel_decision=="STAGE0_HARD_STOP"`,
       `triage_classification=="ARCHITECTURAL_HARD_STOP"`, `702.4s <= 900.0s`, live `C3` spreads (`ds<=12.0%`, `std<=12.0%`),
       and SHA-256 lock of all frozen `imm_v1_35_scaling/*.py`, `persistent_cabinet_v135_cuda.py`, and `gates.json`.
"""

from __future__ import annotations

import os

for _env_k in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[_env_k] = "1"
os.environ["PYTHONHASHSEED"] = "0"
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
os.environ["TRITON_DEFAULT_FP_FUSION"] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import ast
import hashlib
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

WORKTREE_ROOT = Path(__file__).resolve().parent.parent
PYTHON_DIR = WORKTREE_ROOT / "python"
if str(PYTHON_DIR) not in sys.path:
    sys.path.insert(0, str(PYTHON_DIR))

MANIFEST_PATH = Path(
    "/home/mrpoink/.gemini/antigravity/brain/4dfdd19d-fbe5-4503-9000-7d47ba03e10d"
    "/scratch/v1_35_linear_key_ckpts/baseline_sha256_manifest.json"
)
RESULTS_SCRATCH_DIR = Path(
    "/home/mrpoink/.gemini/antigravity/brain/4dfdd19d-fbe5-4503-9000-7d47ba03e10d"
    "/scratch/v1_35_linear_key_results"
)
CKPT_SCRATCH_DIR = Path(
    "/home/mrpoink/.gemini/antigravity/brain/4dfdd19d-fbe5-4503-9000-7d47ba03e10d"
    "/scratch/v1_35_linear_key_ckpts"
)

KERNEL_PATH = PYTHON_DIR / "imm_kernels" / "persistent_cabinet_v135_cuda.py"
PKG_DIR = PYTHON_DIR / "imm_v1_35_scaling"
GATES_PATH = PKG_DIR / "gates.json"
PUB_DIR = WORKTREE_ROOT / "public" / "data" / "v1_35_linear_key_scaling"
LEDGER_PATH = PUB_DIR / "stage0_revision_ledger.json"
PROBES_PATH = PUB_DIR / "napkin_probes_1_35.json"
OUT_JSON_PATH = WORKTREE_ROOT / "public" / "data" / "verify_v1_35_0_stage0.json"

from imm_kernels import persistent_cabinet_v135_cuda as v135_cuda  # noqa: E402
from imm_v1_11_1_stress.stats_utils import (  # noqa: E402
    bayescal_dir_logits,
    configure_determinism,
    verify_bayescal_dir_monotonicity,
)
from imm_v1_35_scaling import diagnostics_1_35, micro_pools_1_35, models_1_35  # noqa: E402


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _assert_all_finite(obj: Any, loc: str = "root") -> None:
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise AssertionError(f"Non-finite float at {loc}: {obj}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _assert_all_finite(v, f"{loc}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _assert_all_finite(v, f"{loc}[{i}]")


def _strict_json_loads(path: Path) -> Any:
    def _bad_const(val: str) -> Any:
        raise ValueError(f"Non-finite JSON constant {val!r} in {path}")

    obj = json.loads(path.read_text(encoding="utf-8"), parse_constant=_bad_const)
    _assert_all_finite(obj, str(path))
    return obj


def _record(failures: list[str], cond: bool, msg: str) -> bool:
    if not cond:
        failures.append(msg)
    return bool(cond)


def _check_numeric_gates_recursive(obj: Any, path: str = "gates") -> list[str]:
    errs: list[str] = []
    if isinstance(obj, float):
        if not math.isfinite(obj):
            errs.append(f"{path}: non-finite float {obj}")
    elif isinstance(obj, dict):
        if len(obj) == 0 and path in ("gates", "gates.tiers", "gates.role_presets"):
            errs.append(f"{path}: empty dict")
        for k, v in obj.items():
            errs.extend(_check_numeric_gates_recursive(v, f"{path}.{k}"))
    elif isinstance(obj, list):
        if len(obj) == 0:
            errs.append(f"{path}: empty list")
        for i, v in enumerate(obj):
            errs.extend(_check_numeric_gates_recursive(v, f"{path}[{i}]"))
    return errs


# ==============================================================================
# 1. Determinism, Baseline SHA-256 (370/370), 449 Shards, 2,900 PG-19, Gates Lock
# ==============================================================================


def check_determinism_baseline_datasets(failures: list[str]) -> dict[str, Any]:
    configure_determinism(209)
    v135_cuda.enforce_strict_fp32()

    det_env = {
        "CUBLAS_WORKSPACE_CONFIG": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        "TRITON_DEFAULT_FP_FUSION": os.environ.get("TRITON_DEFAULT_FP_FUSION"),
        "PYTHONHASHSEED": os.environ.get("PYTHONHASHSEED"),
        "PYTHONDONTWRITEBYTECODE": os.environ.get("PYTHONDONTWRITEBYTECODE"),
        "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
        "MKL_NUM_THREADS": os.environ.get("MKL_NUM_THREADS"),
        "OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS"),
        "VECLIB_MAXIMUM_THREADS": os.environ.get("VECLIB_MAXIMUM_THREADS"),
        "NUMEXPR_NUM_THREADS": os.environ.get("NUMEXPR_NUM_THREADS"),
        "matmul_allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
        "cudnn_allow_tf32": bool(torch.backends.cudnn.allow_tf32),
        "deterministic_algorithms": bool(torch.are_deterministic_algorithms_enabled()),
        "kernel_std_ddof": int(getattr(v135_cuda, "STD_DDOF", -1)),
    }
    _record(failures, det_env["CUBLAS_WORKSPACE_CONFIG"] == ":4096:8", f"1: CUBLAS_WORKSPACE_CONFIG={det_env['CUBLAS_WORKSPACE_CONFIG']}")
    _record(failures, det_env["TRITON_DEFAULT_FP_FUSION"] == "1", f"1: TRITON_DEFAULT_FP_FUSION={det_env['TRITON_DEFAULT_FP_FUSION']}")
    _record(failures, det_env["PYTHONHASHSEED"] == "0", f"1: PYTHONHASHSEED={det_env['PYTHONHASHSEED']}")
    _record(failures, det_env["PYTHONDONTWRITEBYTECODE"] == "1", f"1: PYTHONDONTWRITEBYTECODE={det_env['PYTHONDONTWRITEBYTECODE']}")
    _record(failures, det_env["OMP_NUM_THREADS"] == "1", f"1: OMP_NUM_THREADS={det_env['OMP_NUM_THREADS']}")
    _record(failures, det_env["matmul_allow_tf32"] is False, "1: matmul.allow_tf32 != False")
    _record(failures, det_env["cudnn_allow_tf32"] is False, "1: cudnn.allow_tf32 != False")
    _record(failures, det_env["deterministic_algorithms"] is True, "1: deterministic_algorithms != True")
    _record(failures, det_env["kernel_std_ddof"] == 1, f"1: STD_DDOF={det_env['kernel_std_ddof']} != 1")

    # Verify ddof=1 / correction=1 in micro_pools_1_35.py and diagnostics_1_35.py
    ddof_ok = True
    ddof_errs: list[str] = []
    for fname in ("micro_pools_1_35.py", "diagnostics_1_35.py"):
        fpath = PKG_DIR / fname
        tree = ast.parse(fpath.read_text(encoding="utf-8"), filename=fname)
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "std":
                kw_map = {kw.arg: ast.unparse(kw.value) for kw in node.keywords if kw.arg}
                if "ddof" in kw_map:
                    if kw_map["ddof"] != "1":
                        ddof_ok = False
                        ddof_errs.append(f"{fname}:{node.lineno}: std(ddof={kw_map['ddof']})")
                elif "correction" in kw_map:
                    if kw_map["correction"] != "1":
                        ddof_ok = False
                        ddof_errs.append(f"{fname}:{node.lineno}: std(correction={kw_map['correction']})")
                else:
                    ddof_ok = False
                    ddof_errs.append(f"{fname}:{node.lineno}: std() missing ddof=1/correction=1")
    _record(failures, ddof_ok, f"1: ddof=1 audit failed: {ddof_errs}")

    # 370/370 baseline SHA-256 manifest + 0 dirty tracked files
    manifest = _strict_json_loads(MANIFEST_PATH)
    entries = manifest.get("files", [])
    matched = 0
    mismatches: list[str] = []
    missing: list[str] = []
    for ent in entries:
        p = Path(ent["path"])
        if not p.exists():
            missing.append(ent.get("rel_path", str(p)))
            continue
        sz = p.stat().st_size
        digest = _sha256_file(p)
        if sz != int(ent["bytes"]) or digest != str(ent["sha256"]):
            mismatches.append(ent.get("rel_path", str(p)))
        else:
            matched += 1

    _record(failures, len(entries) == 370, f"1: expected 370 manifest entries, got {len(entries)}")
    _record(failures, matched == 370, f"1: baseline matched={matched}/370")
    _record(failures, len(mismatches) == 0, f"1: baseline mismatches={mismatches}")
    _record(failures, len(missing) == 0, f"1: baseline missing={missing}")

    diff_out = subprocess.check_output(
        ["git", "-C", str(WORKTREE_ROOT), "diff", "--name-only"],
        text=True,
    ).strip()
    dirty_tracked = [ln for ln in diff_out.splitlines() if ln.strip()]
    _record(failures, len(dirty_tracked) == 0, f"1: dirty tracked baseline files={dirty_tracked}")

    # Non-empty numeric gates.json + sha256 lock vs ledger
    gates = _strict_json_loads(GATES_PATH)
    gates_errs = _check_numeric_gates_recursive(gates)
    _record(failures, isinstance(gates, dict) and len(gates) > 0 and len(gates_errs) == 0, f"1: gates.json invalid: {gates_errs}")
    _record(failures, gates.get("public_beat_claim") is False, "1: gates.json public_beat_claim != false")
    _record(failures, gates.get("is_general_model") is False, "1: gates.json is_general_model != false")
    _record(failures, v135_cuda.PUBLIC_BEAT_CLAIM is False, "1: kernel PUBLIC_BEAT_CLAIM != False")
    _record(failures, v135_cuda.IS_GENERAL_MODEL is False, "1: kernel IS_GENERAL_MODEL != False")

    gates_sha = _sha256_file(GATES_PATH)
    ledger = _strict_json_loads(LEDGER_PATH)
    pre_rev0_sha = str(ledger.get("pre_rev0_hyperparam_sha256", ""))
    _record(
        failures,
        bool(pre_rev0_sha) and (gates_sha == pre_rev0_sha),
        f"1: sha256(gates.json)={gates_sha} != pre_rev0_hyperparam_sha256={pre_rev0_sha}",
    )

    # 449/449 dataset shard verification
    ds_root = Path(gates["v119_dataset_dir"])
    ds_manifest_path = ds_root / "dataset_manifest_sha256.json"
    ds_manifest = _strict_json_loads(ds_manifest_path)
    ds_files = ds_manifest.get("files", {})
    ds_matched = 0
    ds_bad: list[str] = []
    for rel, meta in sorted(ds_files.items()):
        fp = ds_root / rel
        if not fp.exists():
            ds_bad.append(f"missing:{rel}")
            continue
        if fp.stat().st_size != int(meta["bytes"]) or _sha256_file(fp) != str(meta["sha256"]):
            ds_bad.append(f"mismatch:{rel}")
        else:
            ds_matched += 1
    _record(failures, len(ds_files) == 449, f"1: expected 449 dataset shards, got {len(ds_files)}")
    _record(failures, ds_matched == 449 and len(ds_bad) == 0, f"1: shards matched={ds_matched}/449 bad={ds_bad[:5]}")

    # 2,900 PG-19 distractors verification (2465 train + 435 val, 0 overlap)
    pg_path = Path(gates["pg19_distractors_path"])
    pg = _strict_json_loads(pg_path)
    pg_tr = list(pg.get("train_sentences", []))
    pg_va = list(pg.get("val_sentences", []))
    pg_overlap = len(set(pg_tr) & set(pg_va))
    pg_total = len(pg_tr) + len(pg_va)
    _record(failures, int(pg.get("total_sentences", -1)) == 2900, f"1: pg19 total_sentences={pg.get('total_sentences')} != 2900")
    _record(failures, len(pg_tr) == 2465 and len(pg_va) == 435 and pg_total == 2900, f"1: pg19 counts tr={len(pg_tr)} va={len(pg_va)} tot={pg_total}")
    _record(failures, int(pg.get("overlap_train_val", -1)) == 0 and pg_overlap == 0, f"1: pg19 train/val overlap={pg_overlap}")

    return {
        "determinism": det_env,
        "ddof1_ast_ok": ddof_ok,
        "ddof1_ast_errors": ddof_errs,
        "manifest_total": len(entries),
        "matched": matched,
        "mismatch_count": len(mismatches),
        "missing_count": len(missing),
        "dirty_tracked_count": len(dirty_tracked),
        "dirty_tracked_files": dirty_tracked,
        "dataset_shards_total": len(ds_files),
        "dataset_shards_matched": ds_matched,
        "dataset_shards_bad_count": len(ds_bad),
        "pg19_total_sentences": pg_total,
        "pg19_train_count": len(pg_tr),
        "pg19_val_count": len(pg_va),
        "pg19_overlap_train_val": pg_overlap,
        "gates_sha256": gates_sha,
        "pre_rev0_hyperparam_sha256": pre_rev0_sha,
        "hyperparam_sha_match": gates_sha == pre_rev0_sha,
        "gates_public_beat_claim": gates.get("public_beat_claim"),
        "gates_is_general_model": gates.get("is_general_model"),
        "gates": gates,
    }


# ==============================================================================
# 2. AST Zero-Scaffold / Oracle + Adversarial Spec-Diff (a)-(f) + Live Probes
# ==============================================================================


def _has_tensor_compare_scaffold(test_node: ast.AST) -> str | None:
    tensor_var_tokens = {
        "keep", "m_bypass", "h_bypass", "res_base", "residual_base", "h_cur", "h_0", "h_blk",
        "h_out", "h_mid", "a_t", "a_t_seq", "z_patron", "z_vip", "z_turn", "occ", "occ_t", "r_bar",
        "v_seq", "v0_seq", "k_t", "q_t", "v_t", "lam", "mu", "el",
    }
    tensor_reduction_attrs = {"item", "any", "all", "sum", "mean", "amax", "amin", "max", "min"}
    is_none_cmp = (
        isinstance(test_node, ast.Compare)
        and all(isinstance(op, (ast.Is, ast.IsNot)) for op in test_node.ops)
        and any(isinstance(c, ast.Constant) and c.value is None for c in test_node.comparators)
    )
    if is_none_cmp:
        return None
    for sub in ast.walk(test_node):
        if isinstance(sub, ast.Attribute) and sub.attr in tensor_reduction_attrs:
            return f"tensor reduction .{sub.attr}() in if test"
        if isinstance(sub, ast.Compare):
            if all(isinstance(op, (ast.Is, ast.IsNot)) for op in sub.ops) and any(
                isinstance(c, ast.Constant) and c.value is None for c in sub.comparators
            ):
                continue
            names_in_cmp = {n.id.lower() for n in ast.walk(sub) if isinstance(n, ast.Name)}
            attrs_in_cmp = {n.attr.lower() for n in ast.walk(sub) if isinstance(n, ast.Attribute)}
            hits = (names_in_cmp | attrs_in_cmp) & tensor_var_tokens
            if hits:
                return f"tensor comparison on {sorted(hits)}"
        if isinstance(sub, ast.Name) and sub.id.lower() in {"keep", "m_bypass", "h_bypass", "res_base", "residual_base"}:
            return f"conditional branch on tensor var {sub.id}"
    return None


def _independent_ast_scan_file(
    path: Path,
    allowed_argmax_classes: tuple[str, ...] = (),
    allowed_detach_funcs: tuple[str, ...] = (),
    allow_cpu_logging_detach: bool = False,
    allow_ste_detach: bool = False,
    allow_host_minmax: bool = False,
    allow_eval_branching: bool = False,
    check_tensor_if_scaffolds: bool = False,
    check_cuda_src: bool = False,
) -> dict[str, Any]:
    src = path.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=path.name)

    forbidden_idents = {
        "tol", "logdet", "slogdet", "tr_exc", "occ_mask", "self_mask",
        "is_self", "s_maha", "alpha_q", "surprise", "re", "regex",
        "p_ring_drop", "Op2",
    }
    forbidden_attrs = {
        "clamp", "clamp_", "clamp_min", "clamp_min_", "clamp_max", "clamp_max_",
        "logdet", "slogdet", "masked_fill", "masked_fill_", "detach", "detach_",
        "round", "floor", "ceil", "trunc", "argmax",
    }
    forbidden_calls = {"min", "max", "round", "floor", "ceil", "trunc"}
    task_branch_tokens = ("core", "babilong", "statebench", "is_core", "is_bb")

    allowed_argmax_lines: set[int] = set()
    allowed_detach_lines: set[int] = set()
    func_ranges: list[tuple[str, int, int]] = []

    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name in allowed_argmax_classes:
            for ln in range(node.lineno, (node.end_lineno or node.lineno) + 1):
                allowed_argmax_lines.add(ln)
        if isinstance(node, ast.FunctionDef):
            func_ranges.append((node.name, node.lineno, node.end_lineno or node.lineno))
            if node.name in allowed_detach_funcs:
                for ln in range(node.lineno, (node.end_lineno or node.lineno) + 1):
                    allowed_detach_lines.add(ln)

    def _func_at(ln: int) -> str:
        for fn, lo, hi in func_ranges:
            if lo <= ln <= hi:
                return fn
        return "<module>"

    violations: list[str] = []
    unexpected_detach: list[str] = []
    a_t_detach_locs: list[str] = []
    tensor_if_scaffolds: list[str] = []
    block_dims: dict[str, list[int]] = {}
    assert_not_eager_funcs: list[str] = []
    op2_hits: list[str] = []
    bypass_drop_hits: list[str] = []

    src_lines = src.splitlines()
    for node in ast.walk(tree):
        ln = getattr(node, "lineno", 0)
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.name in ("re", "regex") or a.name.startswith(("re.", "regex.")):
                    violations.append(f"{path.name}:{ln}: forbidden import {a.name}")
        elif isinstance(node, ast.ImportFrom):
            if node.module in ("re", "regex") or (node.module or "").startswith(("re.", "regex.")):
                violations.append(f"{path.name}:{ln}: forbidden from {node.module} import")
        elif isinstance(node, ast.Assert):
            assert_src = ast.unparse(node.test)
            if "not eager_reference" in assert_src:
                assert_not_eager_funcs.append(_func_at(ln))
        elif isinstance(node, ast.Attribute):
            if node.attr == "bernoulli":
                bypass_drop_hits.append(f"{path.name}:{ln}: .bernoulli")
            if node.attr in forbidden_attrs:
                if node.attr == "argmax" and (ln in allowed_argmax_lines or allow_eval_branching):
                    pass
                elif node.attr == "detach":
                    call_ctx = src_lines[ln - 1].strip() if 1 <= ln <= len(src_lines) else ""
                    if "a_t" in ast.unparse(node.value):
                        a_t_detach_locs.append(f"{path.name}:{ln} ({_func_at(ln)})")
                    if ln in allowed_detach_lines:
                        pass
                    elif allow_cpu_logging_detach and (
                        ".detach().cpu()" in call_ctx
                        or ".detach().double()" in call_ctx
                        or ".detach().to(" in call_ctx
                    ):
                        pass
                    elif allow_ste_detach and "route_probs.detach()" in call_ctx:
                        pass
                    else:
                        unexpected_detach.append(f"{path.name}:{ln} ({_func_at(ln)}): {call_ctx}")
                        violations.append(f"{path.name}:{ln}: forbidden .detach in {_func_at(ln)}")
                else:
                    violations.append(f"{path.name}:{ln}: forbidden .{node.attr}")
            if "mask" in node.attr.lower() and not allow_eval_branching:
                violations.append(f"{path.name}:{ln}: forbidden mask attr .{node.attr}")
        elif isinstance(node, ast.Name):
            if node.id in {"h_bypass", "m_bypass", "residual_base"}:
                bypass_drop_hits.append(f"{path.name}:{ln}: {node.id}")
            if node.id in forbidden_idents:
                if node.id == "Op2":
                    op2_hits.append(f"{path.name}:{ln}")
                violations.append(f"{path.name}:{ln}: forbidden ident {node.id}")
            if "mask" in node.id.lower() and not allow_eval_branching:
                violations.append(f"{path.name}:{ln}: forbidden mask ident {node.id}")
            if node.id in forbidden_calls:
                if not allow_host_minmax:
                    violations.append(f"{path.name}:{ln}: forbidden builtin {node.id}")
        elif isinstance(node, ast.Call) and allow_host_minmax:
            call_nm = (
                node.func.id if isinstance(node.func, ast.Name)
                else node.func.attr if isinstance(node.func, ast.Attribute)
                else ""
            )
            if call_nm in ("round", "floor", "ceil", "trunc"):
                violations.append(f"{path.name}:{ln}: forbidden math call {call_nm}")
        elif isinstance(node, ast.arg):
            if node.arg in {"residual_base"}:
                bypass_drop_hits.append(f"{path.name}:{ln}: arg {node.arg}")
            if "mask" in node.arg.lower() and not allow_eval_branching:
                violations.append(f"{path.name}:{ln}: forbidden mask arg {node.arg}")
        elif isinstance(node, (ast.If, ast.IfExp)):
            test_src = ast.unparse(node.test).lower()
            if not allow_eval_branching and any(tok in test_src for tok in task_branch_tokens):
                violations.append(f"{path.name}:{ln}: forbidden task branch {test_src}")
            if check_tensor_if_scaffolds:
                fn_nm = _func_at(ln)
                if fn_nm in ("_run_stack", "forward_stream", "forward", "encode_dual", "compute_patron_logit"):
                    reason = _has_tensor_compare_scaffold(node.test)
                    if reason is not None:
                        msg = f"{path.name}:{ln} ({fn_nm}): {reason} in `{ast.unparse(node.test)}`"
                        tensor_if_scaffolds.append(msg)
                        violations.append(msg)
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "launch_kernel_raw"
            and len(node.args) >= 4
        ):
            fn_arg = ast.unparse(node.args[0])
            blk_arg = node.args[3]
            if isinstance(blk_arg, ast.Constant) and isinstance(blk_arg.value, int):
                block_dims.setdefault(fn_arg, []).append(int(blk_arg.value))
            else:
                violations.append(f"{path.name}:{ln}: non-constant blockDim for {fn_arg}")

    if check_cuda_src:
        cuda_banned = (
            "fmaxf", "fminf", "fmax(", "fmin(", "atomicAdd",
            "__expf", "__cosf", "__sinf", "__tanf", "__powf", "__fdividef", "__frsqrt_rn",
            "micro_ring", "Op2",
        )
        cuda_src = getattr(v135_cuda, "_CUDA_V135_SRC", "")
        if not cuda_src:
            violations.append(f"{path.name}: missing _CUDA_V135_SRC")
        for tok in cuda_banned:
            if tok in cuda_src:
                if tok == "Op2":
                    op2_hits.append(f"{path.name}:CUDA_SRC")
                violations.append(f"{path.name}: cuda forbidden token {tok}")

    return {
        "file": path.name,
        "violations": violations,
        "violation_count": len(violations),
        "unexpected_detach": unexpected_detach,
        "a_t_detach_locs": a_t_detach_locs,
        "tensor_if_scaffolds": tensor_if_scaffolds,
        "block_dims": block_dims,
        "assert_not_eager_funcs": sorted(set(assert_not_eager_funcs)),
        "op2_hits": op2_hits,
        "bypass_drop_hits": bypass_drop_hits,
    }


def _check_zero_test_access_stage0_ast() -> tuple[bool, list[str]]:
    hits: list[str] = []
    banned_test_tokens = ("test_1x", "test_4x", "test_16x", "eval_babilong_all_lengths", "babilong_test")
    fpath = PKG_DIR / "napkin_probes_1_35.py"
    src = fpath.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=fpath.name)
    for node in ast.walk(tree):
        ln = getattr(node, "lineno", 0)
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            v = node.value
            if v == "test" or any(tok in v for tok in banned_test_tokens):
                hits.append(f"{fpath.name}:{ln}: string {v!r}")
        elif isinstance(node, ast.Name) and any(tok in node.id for tok in banned_test_tokens):
            hits.append(f"{fpath.name}:{ln}: ident {node.id}")
    return len(hits) == 0, hits


def _live_skipdrop_absent_and_aux_wiring_probe(gates: dict[str, Any]) -> dict[str, Any]:
    """Live register_forward_pre_hook + torch.equal verifying L1 receives exact L0 output (p_l0_bypass_drop=0.0) and aux_mse L0=0.15, L1=0.0 with a_t.detach()."""
    configure_determinism(209)
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    res: dict[str, Any] = {}

    for model_name, tier_name in (("IMM-DualSpeed", "S_250k"), ("IMM-DualSpeed-Core", "Core_88k")):
        mod = models_1_35.build_v135_model(model_name, tier_name, gates, device=dev, enforce_band=True)
        captured: dict[str, Any] = {}

        def _l0_hook(_mod: Any, _inp: Any, out: Any) -> None:
            captured["l0_out"] = out[0].detach().clone()

        def _l1_pre_hook(_mod: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
            captured["l1_input"] = args[0].detach().clone()
            captured["l1_residual_base"] = kwargs.get("residual_base")

        h0_handle = mod.layers[0].register_forward_hook(_l0_hook)
        h1_handle = mod.layers[1].register_forward_pre_hook(_l1_pre_hook, with_kwargs=True)
        try:
            gen = torch.Generator(device=dev).manual_seed(13501)
            if model_name == "IMM-DualSpeed":
                h_0 = torch.randn(4, 16, int(gates["tiers"][tier_name]["d_model"]), device=dev, generator=gen)
                vb = torch.ones(4, 16, dtype=torch.bool, device=dev)
                mod.train()
                with torch.no_grad():
                    _ = mod._run_stack(h_0, vb)
                train_eq = bool(torch.equal(captured["l1_input"], captured["l0_out"]))
                train_rb_none = captured["l1_residual_base"] is None
                captured.clear()
                mod.eval()
                with torch.no_grad():
                    _ = mod._run_stack(h_0, vb)
                eval_eq = bool(torch.equal(captured["l1_input"], captured["l0_out"]))
                eval_rb_none = captured["l1_residual_base"] is None
            else:
                toks = torch.randint(1, 70, (4, 16, 6), device=dev, generator=gen)
                rm = torch.zeros(4, 16, dtype=torch.bool, device=dev)
                mod.train()
                with torch.no_grad():
                    _ = mod.forward_stream(toks, rm, soft_routing=True)
                train_eq = bool(torch.equal(captured["l1_input"], captured["l0_out"]))
                train_rb_none = captured["l1_residual_base"] is None
                captured.clear()
                mod.eval()
                with torch.no_grad():
                    _ = mod.forward_stream(toks, rm, soft_routing=False)
                eval_eq = bool(torch.equal(captured["l1_input"], captured["l0_out"]))
                eval_rb_none = captured["l1_residual_base"] is None
        finally:
            h0_handle.remove()
            h1_handle.remove()

        aux_grad_check = False
        if model_name == "IMM-DualSpeed":
            mod.train()
            vb = torch.ones(2, 8, dtype=torch.bool, device=dev)
            h_test = torch.randn(2, 8, int(gates["tiers"][tier_name]["d_model"]), device=dev, generator=gen)
            _ = mod._run_stack(h_test, vb)
            loss_aux = micro_pools_1_35.compute_aux_mse_v135(
                mod,
                aux_mse_weight_l0=float(gates["aux_mse_weight_L0"]),
                aux_mse_weight_l1=float(gates["aux_mse_weight_L1"]),
            )
            g_l0_vh, g_l1_vh, g_l0_at = torch.autograd.grad(
                loss_aux,
                [mod.layers[0]._last_v_hat_seq, mod.layers[1]._last_v_hat_seq, mod.layers[0]._last_a_t],
                allow_unused=True,
            )
            aux_grad_check = bool(
                (g_l0_vh is not None and float(g_l0_vh.abs().amax().item()) > 0.0)
                and (g_l1_vh is None)
                and (g_l0_at is None)
            )
        del mod
        torch.cuda.empty_cache()

        res[model_name] = {
            "train_l1_equals_l0_out": train_eq,
            "eval_l1_equals_l0_out": eval_eq,
            "train_residual_base_is_none": train_rb_none,
            "eval_residual_base_is_none": eval_rb_none,
            **({"aux_mse_l0_only_and_a_t_detached": aux_grad_check} if model_name == "IMM-DualSpeed" else {}),
        }
    return res


def _live_bayescal_dir_monotonicity_probe() -> dict[str, Any]:
    """Live negative-logit BayesCal-Dir monotonicity probe (stats_utils + IMMCoreV135Model centered form)."""
    rep_lib = verify_bayescal_dir_monotonicity()
    raw = torch.tensor([[-7.5, -4.0, -9.2, -5.1, -3.4, -6.0]], dtype=torch.float64)
    z_bar = raw.mean(dim=-1, keepdim=True)
    l_vars = [0.0, 0.25, 1.0, 4.0, 16.0]
    spreads: list[float] = []
    entropies: list[float] = []
    all_neg_raw = bool((raw < 0.0).all().item())
    for lv in l_vars:
        cal = z_bar + (raw - z_bar) / math.sqrt(1.0 + (math.pi / 8.0) * lv)
        spreads.append(float((cal - z_bar).abs().amax().item()))
        p = torch.softmax(cal, dim=-1)
        entropies.append(float((-(p * torch.log(p))).sum(dim=-1).item()))
        # Also cross-check centered zero-mean bayescal_dir_logits
        lib_np = bayescal_dir_logits(raw.numpy(), t_val=1.0, kappa=math.pi / 8.0, dir_var=np.array([lv]))
        max_diff = float(np.amax(np.abs(lib_np - (cal - z_bar).numpy())))
        assert max_diff <= 1e-12, f"BayesCal-Dir centered mismatch: {max_diff}"

    spreads_monotone_down = all(spreads[i] > spreads[i + 1] for i in range(len(spreads) - 1))
    entropies_monotone_up = all(entropies[i] < entropies[i + 1] for i in range(len(entropies) - 1))
    return {
        "passed": bool(rep_lib.get("monotonic", False) and all_neg_raw and spreads_monotone_down and entropies_monotone_up),
        "lib_verify": rep_lib,
        "all_negative_raw_logits": all_neg_raw,
        "spreads_from_zbar": spreads,
        "entropies": entropies,
        "spreads_monotone_decreasing": spreads_monotone_down,
        "entropies_monotone_increasing": entropies_monotone_up,
    }


def _find_func_node(tree: ast.AST, func_name: str, class_name: str | None = None) -> ast.FunctionDef | None:
    if class_name is None:
        for node in getattr(tree, "body", []):
            if isinstance(node, ast.FunctionDef) and node.name == func_name:
                return node
    else:
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef) and node.name == class_name:
                for item in node.body:
                    if isinstance(item, ast.FunctionDef) and item.name == func_name:
                        return item
    return None


def _spec_diff_audit(gates: dict[str, Any], k_scan: dict[str, Any], m_scan: dict[str, Any], pkg_scans: dict[str, Any]) -> dict[str, Any]:
    """Run adversarial AST + source + live checks for items (a)-(f) and zero-scaffold/oracle rules."""
    checks: dict[str, dict[str, Any]] = {}
    violations_list: list[str] = []

    models_path = PKG_DIR / "models_1_35.py"
    models_src = models_path.read_text(encoding="utf-8")
    models_tree = ast.parse(models_src, filename=models_path.name)

    micropools_path = PKG_DIR / "micro_pools_1_35.py"
    micropools_src = micropools_path.read_text(encoding="utf-8")
    micropools_tree = ast.parse(micropools_src, filename=micropools_path.name)

    pooljobs_path = PKG_DIR / "pool_jobs_1_35.py"
    pooljobs_src = pooljobs_path.read_text(encoding="utf-8")
    pooljobs_tree = ast.parse(pooljobs_src, filename=pooljobs_path.name)

    probes_py_path = PKG_DIR / "napkin_probes_1_35.py"
    probes_py_src = probes_py_path.read_text(encoding="utf-8")
    probes_py_tree = ast.parse(probes_py_src, filename=probes_py_path.name)

    diag_path = PKG_DIR / "diagnostics_1_35.py"
    diag_tree = ast.parse(diag_path.read_text(encoding="utf-8"), filename=diag_path.name)

    kernel_src = KERNEL_PATH.read_text(encoding="utf-8")
    kernel_tree = ast.parse(kernel_src, filename=KERNEL_PATH.name)

    # ---- Spec Item 0: Zero-scaffold / oracle / op2_absent / p_l0_bypass_drop == 0.0 ----
    op2_absent = (
        len(k_scan["op2_hits"]) == 0
        and len(m_scan["op2_hits"]) == 0
        and ("Op2" not in getattr(v135_cuda, "_CUDA_V135_SRC", ""))
        and (models_1_35.IMMDualSpeedSingleKernelLayerV135.op2_absent is True)
    )
    p_l0_bypass_val = float(gates.get("p_l0_bypass_drop", -1.0))
    no_bypass_ast = (len(m_scan["bypass_drop_hits"]) == 0) and (len(k_scan["bypass_drop_hits"]) == 0)
    live_wiring = _live_skipdrop_absent_and_aux_wiring_probe(gates)
    live_wiring_ok = (
        live_wiring["IMM-DualSpeed"]["train_l1_equals_l0_out"]
        and live_wiring["IMM-DualSpeed"]["eval_l1_equals_l0_out"]
        and live_wiring["IMM-DualSpeed"]["train_residual_base_is_none"]
        and live_wiring["IMM-DualSpeed"]["eval_residual_base_is_none"]
        and live_wiring["IMM-DualSpeed"]["aux_mse_l0_only_and_a_t_detached"]
        and live_wiring["IMM-DualSpeed-Core"]["train_l1_equals_l0_out"]
        and live_wiring["IMM-DualSpeed-Core"]["eval_l1_equals_l0_out"]
        and live_wiring["IMM-DualSpeed-Core"]["train_residual_base_is_none"]
        and live_wiring["IMM-DualSpeed-Core"]["eval_residual_base_is_none"]
    )
    pkg_unexp_cnt = sum(sc["violation_count"] for fn, sc in pkg_scans.items() if fn != "models_1_35.py")
    zero_scaffold_ok = (
        k_scan["violation_count"] == 0
        and m_scan["violation_count"] == 0
        and pkg_unexp_cnt == 0
        and op2_absent
        and abs(p_l0_bypass_val - 0.0) <= 1e-12
        and no_bypass_ast
        and live_wiring_ok
    )
    if not zero_scaffold_ok:
        violations_list.append(
            f"zero_scaffold: k={k_scan['violation_count']} m={m_scan['violation_count']} pkg={pkg_unexp_cnt} "
            f"op2_absent={op2_absent} p_l0_bypass={p_l0_bypass_val} no_bypass_ast={no_bypass_ast} live_wiring={live_wiring_ok}"
        )
    checks["zero_scaffold_oracle_op2_absent_l0_bypass_zero"] = {
        "passed": bool(zero_scaffold_ok),
        "kernel_ast_violations": k_scan["violation_count"],
        "models_ast_violations": m_scan["violation_count"],
        "pkg_unexpected_violations": pkg_unexp_cnt,
        "op2_absent": op2_absent,
        "p_l0_bypass_drop": p_l0_bypass_val,
        "no_skip_drop_ast": no_bypass_ast,
        "live_wiring_hook_torch_equal": live_wiring,
    }

    # ---- Spec Item (a): Pools 2A/2B use [51..60] (N=10, repeat=51), seed=209 never used for test splits ----
    expected_seeds = [51, 52, 53, 54, 55, 56, 57, 58, 59, 60]
    gates_funnel = list(gates.get("funnel_seeds", []))
    gates_stage2 = list(gates.get("stage2_seeds", []))
    gates_rep1 = int(gates.get("repeat_seed_stage1", -1))
    gates_rep2 = int(gates.get("repeat_seed_stage2", -1))
    gates_rep = int(gates.get("repeat_seed", -1))
    gates_smoke = int(gates.get("smoke_seed", -1))

    agg_fn = _find_func_node(micropools_tree, "aggregate_pool")
    main_fn = _find_func_node(micropools_tree, "main")
    run_seed_fn = _find_func_node(micropools_tree, "run_pool_seed")
    job_fn = _find_func_node(pooljobs_tree, "run_single_job")
    assert agg_fn is not None and main_fn is not None and run_seed_fn is not None and job_fn is not None

    agg_src = ast.unparse(agg_fn)
    main_src = ast.unparse(main_fn)
    run_seed_src = ast.unparse(run_seed_fn)
    job_src = ast.unparse(job_fn)

    agg_uses_stage2_seeds = ("gates['stage2_seeds']" in agg_src) and ("repeat_seed_stage2" in agg_src) and ("209 in seeds" in agg_src)
    main_uses_stage2_seeds = ("gates['stage2_seeds']" in main_src) and ("repeat_seed_stage2" in main_src) and ("== 209" in main_src)
    run_seed_bans_209 = ("int(seed) == 209" in run_seed_src) and ("ValueError" in run_seed_src)
    job_uses_rep51_bans_209 = ("repeat_seed_stage2" in job_src) and ("use_seed == 209" in job_src)

    # Live negative probe: seed=209 rejected for 2A and 2B
    live_209_rejected = {}
    for pn in ("2A", "2B", "1A", "1B", "1C"):
        try:
            micro_pools_1_35.run_pool_seed(pn, seed=209, gates=gates)
            live_209_rejected[pn] = False
        except ValueError:
            live_209_rejected[pn] = True

    spec_a_ok = (
        gates_funnel == expected_seeds
        and gates_stage2 == expected_seeds
        and len(gates_stage2) == 10
        and gates_rep1 == 51
        and gates_rep2 == 51
        and gates_rep == 51
        and gates_smoke != 209
        and (209 not in gates_funnel)
        and (209 not in gates_stage2)
        and agg_uses_stage2_seeds
        and main_uses_stage2_seeds
        and run_seed_bans_209
        and job_uses_rep51_bans_209
        and all(live_209_rejected.values())
    )
    if not spec_a_ok:
        violations_list.append(
            f"spec_a: stage2_seeds={gates_stage2} rep2={gates_rep2} ast=({agg_uses_stage2_seeds},{main_uses_stage2_seeds},{run_seed_bans_209},{job_uses_rep51_bans_209}) live209={live_209_rejected}"
        )
    checks["spec_a_pools_2a_2b_seeds_51_60_repeat51_no209"] = {
        "passed": bool(spec_a_ok),
        "gates_funnel_seeds": gates_funnel,
        "gates_stage2_seeds": gates_stage2,
        "repeat_seed_stage1": gates_rep1,
        "repeat_seed_stage2": gates_rep2,
        "repeat_seed": gates_rep,
        "ast_aggregate_pool_stage2_ok": agg_uses_stage2_seeds,
        "ast_main_stage2_ok": main_uses_stage2_seeds,
        "ast_run_pool_seed_bans_209": run_seed_bans_209,
        "ast_pool_jobs_bans_209": job_uses_rep51_bans_209,
        "live_run_pool_seed_209_raises_valueerror": live_209_rejected,
    }

    # ---- Spec Item (b): NO 0.10x kv_wz LR choke in build_mup_optimizer_v135 AND kv_wz/kv_wz_read init std=0.05 ----
    opt_fn = _find_func_node(models_tree, "build_mup_optimizer_v135")
    post_init_fn = _find_func_node(models_tree, "post_init_layer", class_name="IMMDualSpeedSingleKernelLayerV135")
    assert opt_fn is not None and post_init_fn is not None

    opt_str_consts = [n.value for n in ast.walk(opt_fn) if isinstance(n, ast.Constant) and isinstance(n.value, str)]
    opt_num_consts = [n.value for n in ast.walk(opt_fn) if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)) and not isinstance(n.value, bool)]
    has_kv_wz_choke_str = any("kv_wz" in s for s in opt_str_consts)
    has_010_mult = any(abs(float(x) - 0.10) <= 1e-12 for x in opt_num_consts)

    # AST check for nn.init.normal_(self.kv_wz.weight, mean=0.0, std=0.05) and self.kv_wz_read.weight
    kv_wz_std_005_ast = False
    kv_wz_read_std_005_ast = False
    for node in ast.walk(post_init_fn):
        if isinstance(node, ast.Call):
            fn_s = ast.unparse(node.func)
            if fn_s == "nn.init.normal_" and node.args:
                tgt_s = ast.unparse(node.args[0])
                kw_m = {kw.arg: ast.unparse(kw.value) for kw in node.keywords if kw.arg}
                std_val = kw_m.get("std") or (ast.unparse(node.args[2]) if len(node.args) >= 3 else "")
                mean_val = kw_m.get("mean") or (ast.unparse(node.args[1]) if len(node.args) >= 2 else "")
                if tgt_s == "self.kv_wz.weight" and std_val == "0.05" and mean_val in ("0.0", "0"):
                    kv_wz_std_005_ast = True
                if tgt_s == "self.kv_wz_read.weight" and std_val == "0.05" and mean_val in ("0.0", "0"):
                    kv_wz_read_std_005_ast = True

    # Live optimizer LR check across all 5 tiers
    live_opt_lrs: dict[str, Any] = {}
    opt_lr_ok = True
    for tier_n, arm_n in (
        ("Core_88k", "IMM-DualSpeed-Core"),
        ("S_250k", "IMM-DualSpeed"),
        ("M_1M", "IMM-DualSpeed"),
        ("L_4M", "IMM-DualSpeed"),
        ("XL_10M", "IMM-DualSpeed"),
    ):
        lr_b = float(gates["tiers"][tier_n].get("lr_base", gates.get("lr_base", 0.0028)))
        m_tmp = models_1_35.build_v135_model(arm_n, tier_n, gates, device="cpu", task="babilong", enforce_band=True)
        opt_tmp = models_1_35.build_mup_optimizer_v135(m_tmp, lr_base=lr_b, weight_decay=0.01)
        pmap = {id(p): (g["lr"], g["weight_decay"]) for g in opt_tmp.param_groups for p in g["params"]}
        tier_lrs = {}
        for li, lyr in enumerate(m_tmp.layers):
            assert isinstance(lyr, models_1_35.IMMDualSpeedSingleKernelLayerV135)
            wz_lr, wz_wd = pmap[id(lyr.kv_wz.weight)]
            wzr_lr, wzr_wd = pmap[id(lyr.kv_wz_read.weight)]
            was_lr, _ = pmap[id(lyr.w_a_shared)]
            bo_lr, bo_wd = pmap[id(lyr.b_open)]
            exp_was_lr = lr_b / (float(m_tmp.d_model) / 64.0)
            if abs(wz_lr - lr_b) > 1e-12 or abs(wzr_lr - lr_b) > 1e-12 or abs(was_lr - exp_was_lr) > 1e-12 or abs(bo_lr - lr_b) > 1e-12 or bo_wd != 0.0:
                opt_lr_ok = False
            tier_lrs[f"L{li}"] = {
                "lr_base": lr_b,
                "kv_wz_lr": wz_lr,
                "kv_wz_wd": wz_wd,
                "kv_wz_read_lr": wzr_lr,
                "kv_wz_read_wd": wzr_wd,
                "w_a_shared_lr": was_lr,
                "b_open_lr": bo_lr,
            }
        live_opt_lrs[tier_n] = tier_lrs
        del m_tmp, opt_tmp

    # Live empirical init std check on XL_10M (4096 params/tensor) and Core_88k
    configure_determinism(209)
    m_xl = models_1_35.build_v135_model("IMM-DualSpeed", "XL_10M", gates, device="cpu", task="babilong", enforce_band=True)
    xl_wz_stds = [float(l.kv_wz.weight.std(correction=1).item()) for l in m_xl.layers]
    xl_wzr_stds = [float(l.kv_wz_read.weight.std(correction=1).item()) for l in m_xl.layers]
    xl_init_std_ok = all(0.042 <= s <= 0.058 for s in xl_wz_stds + xl_wzr_stds)
    del m_xl

    spec_b_ok = (
        (not has_kv_wz_choke_str)
        and (not has_010_mult)
        and kv_wz_std_005_ast
        and kv_wz_read_std_005_ast
        and opt_lr_ok
        and xl_init_std_ok
    )
    if not spec_b_ok:
        violations_list.append(
            f"spec_b: choke_str={has_kv_wz_choke_str} mult010={has_010_mult} ast=({kv_wz_std_005_ast},{kv_wz_read_std_005_ast}) "
            f"opt_lr_ok={opt_lr_ok} xl_init_std_ok={xl_init_std_ok}"
        )
    checks["spec_b_no_kv_wz_010x_choke_and_std_005_init"] = {
        "passed": bool(spec_b_ok),
        "ast_no_kv_wz_string_in_optimizer": not has_kv_wz_choke_str,
        "ast_no_010_multiplier_in_optimizer": not has_010_mult,
        "ast_post_init_kv_wz_std_005": kv_wz_std_005_ast,
        "ast_post_init_kv_wz_read_std_005": kv_wz_read_std_005_ast,
        "live_5tier_optimizer_lrs_match_lr_base": opt_lr_ok,
        "live_5tier_optimizer_lrs": live_opt_lrs,
        "live_xl10m_kv_wz_stds": xl_wz_stds,
        "live_xl10m_kv_wz_read_stds": xl_wzr_stds,
        "live_xl10m_std_near_005": xl_init_std_ok,
    }

    # ---- Spec Item (c): NO 0.02 post-init weight-overwrite loop in IMMCoreV135Model ----
    core_init_fn = _find_func_node(models_tree, "__init__", class_name="IMMCoreV135Model")
    assert core_init_fn is not None

    core_post_init_idx = -1
    for idx_stmt, stmt in enumerate(core_init_fn.body):
        if "post_init_layer" in ast.unparse(stmt):
            core_post_init_idx = idx_stmt
            break
    core_loop_ok = core_post_init_idx >= 0
    core_post_init_bad: list[str] = []
    if core_post_init_idx >= 0:
        for stmt in core_init_fn.body[core_post_init_idx:]:
            for sub in ast.walk(stmt):
                if isinstance(sub, ast.Constant) and isinstance(sub.value, float) and abs(sub.value - 0.02) <= 1e-12:
                    core_post_init_bad.append(f"line {getattr(sub, 'lineno', 0)}: constant 0.02 after post_init_layer")
                if isinstance(sub, ast.Attribute) and sub.attr == "named_parameters":
                    core_post_init_bad.append(f"line {getattr(sub, 'lineno', 0)}: named_parameters() loop after post_init_layer")
                if isinstance(sub, ast.Name) and sub.id in ("w_xattn_q", "w_xattn_k", "w_xattn_v"):
                    core_post_init_bad.append(f"line {getattr(sub, 'lineno', 0)}: overwrite of {sub.id}")
                if isinstance(sub, ast.Attribute) and sub.attr in ("w_xattn_q", "w_xattn_k", "w_xattn_v", "kv_wz", "kv_wz_read"):
                    core_post_init_bad.append(f"line {getattr(sub, 'lineno', 0)}: touch of .{sub.attr} after post_init_layer")
    if core_post_init_bad:
        core_loop_ok = False

    # Live Core_88k post-init distribution check: w_xattn_* (~0.20 xavier) and kv_wz (~0.05) NOT overwritten to 0.02
    configure_determinism(209)
    m_core = models_1_35.build_v135_model("IMM-DualSpeed-Core", "Core_88k", gates, device="cpu", enforce_band=True)
    core_stds = {
        "L0_w_xattn_q": float(m_core.layers[0].w_xattn_q.std(correction=1).item()),
        "L0_w_xattn_k": float(m_core.layers[0].w_xattn_k.std(correction=1).item()),
        "L0_w_xattn_v": float(m_core.layers[0].w_xattn_v.std(correction=1).item()),
        "L0_kv_wz": float(m_core.layers[0].kv_wz.weight.std(correction=1).item()),
        "L0_kv_wz_read": float(m_core.layers[0].kv_wz_read.weight.std(correction=1).item()),
        "L1_w_xattn_q": float(m_core.layers[1].w_xattn_q.std(correction=1).item()),
        "L1_kv_wz": float(m_core.layers[1].kv_wz.weight.std(correction=1).item()),
    }
    core_live_scales_ok = (
        core_stds["L0_w_xattn_q"] > 0.12
        and core_stds["L1_w_xattn_q"] > 0.12
        and core_stds["L0_w_xattn_k"] > 0.12
        and core_stds["L0_w_xattn_v"] > 0.12
        and core_stds["L0_kv_wz"] > 0.035
        and core_stds["L1_kv_wz"] > 0.035
        and core_stds["L0_kv_wz_read"] > 0.035
    )
    del m_core

    spec_c_ok = core_loop_ok and core_live_scales_ok
    if not spec_c_ok:
        violations_list.append(f"spec_c: ast_ok={core_loop_ok} bad={core_post_init_bad} live_stds={core_stds}")
    checks["spec_c_core_no_002_post_init_overwrite_loop"] = {
        "passed": bool(spec_c_ok),
        "ast_no_002_overwrite_after_post_init": core_loop_ok,
        "ast_findings": core_post_init_bad,
        "live_core_post_init_stds": core_stds,
        "live_scales_preserved": core_live_scales_ok,
    }

    # ---- Spec Item (d): eta_k = (1.02f * g) / (g + 0.02f) + Dual-GPU FP64 Parity ----
    ref_head_fn = _find_func_node(kernel_tree, "_reference_cabinet_v135_head")
    assert ref_head_fn is not None
    ref_eta_k_ast = False
    ref_kcand_ast = False
    for sub in ast.walk(ref_head_fn):
        if isinstance(sub, ast.Assign) and len(sub.targets) == 1 and isinstance(sub.targets[0], ast.Name):
            if sub.targets[0].id == "eta_k" and isinstance(sub.value, ast.BinOp) and isinstance(sub.value.op, ast.Div):
                l_src = ast.unparse(sub.value.left)
                r_src = ast.unparse(sub.value.right)
                if l_src == "1.02 * g_kv" and r_src == "g_kv + 0.02":
                    ref_eta_k_ast = True
            elif sub.targets[0].id == "k_cand":
                if ast.unparse(sub.value) == "k_mem + eta_k.unsqueeze(-1) * (k_normed - k_mem)":
                    ref_kcand_ast = True
    ref_eta_k_ast = ref_eta_k_ast and ref_kcand_ast

    cuda_src = getattr(v135_cuda, "_CUDA_V135_SRC", "")
    cuda_eta_k_count = cuda_src.count("float eta_k = (1.02f * g_kv_s) / (g_kv_s + 0.02f);")
    cuda_d_eta_dg = "float d_eta_dg = 0.0204f / (denom_eta * denom_eta);" in cuda_src
    cuda_k_update_fwd = "k_mem_reg = k_mem_reg + eta_k * (k_normed - k_mem_reg);" in cuda_src
    cuda_k_update_bwd = (
        cuda_src.count("k_reg = k_reg + eta_k * (k_normed - k_reg);") == 2
        and "float k_new = k_old + eta_k * (k_normed - k_old);" in cuda_src
    )
    # Note: dual-GPU live FP64 parity is executed in check_dual_gpu_and_mup and cross-checked there
    spec_d_ast_ok = ref_eta_k_ast and (cuda_eta_k_count == 4) and cuda_d_eta_dg and cuda_k_update_fwd and cuda_k_update_bwd
    if not spec_d_ast_ok:
        violations_list.append(
            f"spec_d_ast: ref={ref_eta_k_ast} cuda_count={cuda_eta_k_count} d_eta={cuda_d_eta_dg} fwd={cuda_k_update_fwd} bwd={cuda_k_update_bwd}"
        )
    checks["spec_d_eta_k_formula_ast_and_cuda"] = {
        "passed": bool(spec_d_ast_ok),
        "ref_fp64_eta_k_ok": ref_eta_k_ast,
        "cuda_eta_k_site_count": cuda_eta_k_count,
        "cuda_d_eta_dg_00204_ok": cuda_d_eta_dg,
        "cuda_k_update_fwd_ok": cuda_k_update_fwd,
        "cuda_k_update_bwd_ok": cuda_k_update_bwd,
    }

    # ---- Spec Item (e): Probe 2, Probe 3, Probe 5b thresholds NOT loosened ----
    p2_fn = _find_func_node(probes_py_tree, "run_probe2_mup_dual_gpu")
    mup_fn = _find_func_node(diag_tree, "evaluate_per_role_mup_v135")
    p3_fn = _find_func_node(probes_py_tree, "run_probe3_parity_o1_and_32k")
    p5b_fn = _find_func_node(probes_py_tree, "_eval_single_s250k_val")
    assert p2_fn is not None and mup_fn is not None and p3_fn is not None and p5b_fn is not None

    p2_src = ast.unparse(p2_fn)
    p3_src = ast.unparse(p3_fn)
    p5b_src = ast.unparse(p5b_fn)

    # Extract AST comparisons inside evaluate_per_role_mup_v135 numerically
    mup_cmps = {
        (ast.unparse(sub.left), type(sub.ops[0]).__name__, ast.unparse(sub.comparators[0]))
        for sub in ast.walk(mup_fn)
        if isinstance(sub, ast.Compare) and len(sub.ops) == 1
    }
    p2_thr_ok = (
        abs(float(gates.get("mup_spread_max_pct", -1.0)) - 12.0) <= 1e-12
        and ("n_probe_seeds=16" in p2_src)
        and ("gates.get('mup_spread_max_pct', 12.0)" in p2_src)
        and (("max_spread", "Lt", "float(spread_max_pct)") in mup_cmps)
        and (("saturated_heads_total", "Eq", "0") in mup_cmps)
        and (("mean_a0_gap", "GtE", "0.05") in mup_cmps)
        and (("mean_at_gap", "GtE", "0.1") in mup_cmps)
        and (("wr['init_a_0_L0_minus_L1']", "GtE", "0.05") in mup_cmps)
        and (("wr['L0_minus_L1_mean_a_t']", "GtE", "0.1") in mup_cmps)
    )
    p3_thr_ok = (
        abs(float(gates.get("rtx3060_l4m_32k_b1_max_ms_q", -1.0)) - 155.0) <= 1e-12
        and abs(float(gates.get("rtx3060_l4m_32k_b4_max_ms_q", -1.0)) - 52.0) <= 1e-12
        and ("gates.get('rtx3060_l4m_32k_b1_max_ms_q', 155.0)" in p3_src)
        and ("gates.get('rtx3060_l4m_32k_b4_max_ms_q', 52.0)" in p3_src)
        and ("l4m_b1_ms_q <= b1_max_ms_q" in p3_src)
        and ("l4m_b4_ms_q <= b4_max_ms_q" in p3_src)
    )
    p5b_thr_ok = (
        abs(float(gates.get("bb_val_short_threshold", -1.0)) - 0.485) <= 1e-12
        and abs(float(gates.get("a_dist_L1_max", -1.0)) - 0.20) <= 1e-12
        and abs(float(gates.get("a_fact_L1_min", -1.0)) - 0.25) <= 1e-12
        and abs(float(gates.get("a_diff_L1_min", -1.0)) - 0.18) <= 1e-12
        and abs(float(gates.get("corpus_dead_slots_frac_max", -1.0)) - 0.125) <= 1e-12
        and abs(float(gates.get("err_unwritten_or_evicted_frac_max", -1.0)) - 0.50) <= 1e-12
        and ("gates.get('err_unwritten_or_evicted_frac_max', 0.5)" in p5b_src)
        and ("err_unwritten <= max_err_unwritten" in p5b_src)
        and ("corpus_dead <= max_dead" in p5b_src)
        and ("val_short_acc >= thr_acc" in p5b_src)
    )
    spec_e_ok = p2_thr_ok and p3_thr_ok and p5b_thr_ok
    if not spec_e_ok:
        violations_list.append(f"spec_e: p2={p2_thr_ok} p3={p3_thr_ok} p5b={p5b_thr_ok}")
    checks["spec_e_thresholds_not_loosened"] = {
        "passed": bool(spec_e_ok),
        "probe2_n16_lt12pct_ok": p2_thr_ok,
        "probe3_155_52_ms_q_ok": p3_thr_ok,
        "probe5b_err_unwritten_le_050_ok": p5b_thr_ok,
    }

    # ---- Spec Item (f): _require_stage0_unlocked mechanically enforces verify_v1_35_0_stage0.json ----
    req_fn = _find_func_node(micropools_tree, "_require_stage0_unlocked")
    agg_calls_req = False
    main_calls_req = False
    run_calls_req = False
    assert req_fn is not None
    req_src = ast.unparse(req_fn)
    req_ast_ok = (
        ("stage1_unlocked" in req_src)
        and ("verify_v1_35_0_stage0.json" in req_src)
        and ("POST_STAGE0_AUDIT" in req_src)
        and ("VERIFIED_CLEAN" in req_src)
        and ("spec_diff_violations" in req_src)
        and ("isinstance(spec_v, bool)" in req_src)
    )
    for node in ast.walk(run_seed_fn):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "_require_stage0_unlocked":
            run_calls_req = True
    for node in ast.walk(agg_fn):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "_require_stage0_unlocked":
            agg_calls_req = True
    for node in ast.walk(main_fn):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "_require_stage0_unlocked":
            main_calls_req = True

    # Live mechanical test in isolated TemporaryDirectory (no mutation of real repo artifacts)
    live_lock_cases: dict[str, bool] = {}
    # 1. Real gates (stage1_unlocked == False) must fail
    try:
        micro_pools_1_35._require_stage0_unlocked(gates)
        live_lock_cases["real_locked_blocks"] = False
    except RuntimeError:
        live_lock_cases["real_locked_blocks"] = True

    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        pub_tmp = td_path / "pub"
        pub_tmp.mkdir(parents=True, exist_ok=True)
        ver_tmp = td_path / "verify_v1_35_0_stage0.json"
        g_tmp = {"public_data_dir": str(pub_tmp), "verify_stage0_json_path": str(ver_tmp)}

        # 2. Unlocked ledger, missing verify json -> must fail
        (pub_tmp / "stage0_revision_ledger.json").write_text(
            json.dumps({"stage1_unlocked": True, "funnel_decision": "STAGE1_UNLOCKED"}), encoding="utf-8"
        )
        try:
            micro_pools_1_35._require_stage0_unlocked(g_tmp)
            live_lock_cases["unlocked_missing_verify_blocks"] = False
        except RuntimeError:
            live_lock_cases["unlocked_missing_verify_blocks"] = True

        # 3. Unlocked ledger, POST_STAGE0_AUDIT == FAILED -> must fail
        ver_tmp.write_text(json.dumps({"POST_STAGE0_AUDIT": "FAILED", "spec_diff_violations": 0}), encoding="utf-8")
        try:
            micro_pools_1_35._require_stage0_unlocked(g_tmp)
            live_lock_cases["unlocked_failed_audit_blocks"] = False
        except RuntimeError:
            live_lock_cases["unlocked_failed_audit_blocks"] = True

        # 4. Unlocked ledger, spec_diff_violations == 1 -> must fail
        ver_tmp.write_text(json.dumps({"POST_STAGE0_AUDIT": "VERIFIED_CLEAN", "spec_diff_violations": 1}), encoding="utf-8")
        try:
            micro_pools_1_35._require_stage0_unlocked(g_tmp)
            live_lock_cases["unlocked_nonzero_spec_diff_blocks"] = False
        except RuntimeError:
            live_lock_cases["unlocked_nonzero_spec_diff_blocks"] = True

        # 5. Unlocked ledger, spec_diff_violations == False (bool spoof!) -> must fail
        ver_tmp.write_text(json.dumps({"POST_STAGE0_AUDIT": "VERIFIED_CLEAN", "spec_diff_violations": False}), encoding="utf-8")
        try:
            micro_pools_1_35._require_stage0_unlocked(g_tmp)
            live_lock_cases["unlocked_bool_spec_diff_blocks"] = False
        except RuntimeError:
            live_lock_cases["unlocked_bool_spec_diff_blocks"] = True

        # 6. Unlocked ledger, VERIFIED_CLEAN & spec_diff_violations == 0 -> must pass
        ver_tmp.write_text(json.dumps({"POST_STAGE0_AUDIT": "VERIFIED_CLEAN", "spec_diff_violations": 0}), encoding="utf-8")
        try:
            micro_pools_1_35._require_stage0_unlocked(g_tmp)
            live_lock_cases["unlocked_clean_allows"] = True
        except RuntimeError:
            live_lock_cases["unlocked_clean_allows"] = False

    spec_f_ok = req_ast_ok and run_calls_req and agg_calls_req and main_calls_req and all(live_lock_cases.values())
    if not spec_f_ok:
        violations_list.append(
            f"spec_f: ast={req_ast_ok} callers=({run_calls_req},{agg_calls_req},{main_calls_req}) live={live_lock_cases}"
        )
    checks["spec_f_require_stage0_unlocked_mechanical"] = {
        "passed": bool(spec_f_ok),
        "ast_enforces_audit_and_spec_diff": req_ast_ok,
        "callers_enforce": {
            "run_pool_seed": run_calls_req,
            "aggregate_pool": agg_calls_req,
            "main": main_calls_req,
        },
        "live_lock_tests": live_lock_cases,
    }

    return {
        "spec_diff_violations": int(len(violations_list)),
        "spec_diff_violation_messages": violations_list,
        "spec_diff_checks": checks,
    }


def check_ast_spec_diff_isoparam_o1(gates: dict[str, Any], failures: list[str]) -> dict[str, Any]:
    k_scan = _independent_ast_scan_file(KERNEL_PATH, check_tensor_if_scaffolds=True, check_cuda_src=True)
    m_scan = _independent_ast_scan_file(
        PKG_DIR / "models_1_35.py",
        allowed_argmax_classes=("ClauseRespectingLocalBlockStemMS",),
        check_tensor_if_scaffolds=True,
    )
    _record(failures, k_scan["violation_count"] == 0, f"2: kernel AST violations={k_scan['violations']}")
    _record(failures, m_scan["violation_count"] == 0, f"2: models_1_35 AST violations={m_scan['violations']}")

    fwd_blks = k_scan["block_dims"].get("fns['cabinet_v135_fwd_kernel']", [])
    bwd_blks = k_scan["block_dims"].get("fns['cabinet_v135_bwd_kernel']", [])
    block_dim_ok = (fwd_blks == [256]) and (bwd_blks == [256])
    _record(failures, block_dim_ok, f"2: blockDim.x != 256 ({k_scan['block_dims']})")

    pkg_scans: dict[str, Any] = {}
    all_a_t_detach: list[str] = []
    pkg_unexpected_violations: list[str] = []
    assert_eager_map: dict[str, list[str]] = {}
    for pfile in sorted(PKG_DIR.glob("*.py")):
        if pfile.name == "models_1_35.py":
            sc = m_scan
        else:
            sc = _independent_ast_scan_file(
                pfile,
                allowed_detach_funcs=(
                    ("compute_aux_mse_v135",) if pfile.name == "micro_pools_1_35.py"
                    else ("_rollout_from_dual",) if pfile.name == "baselines_1_35.py"
                    else ()
                ),
                allow_cpu_logging_detach=pfile.name in ("micro_pools_1_35.py", "diagnostics_1_35.py", "baselines_1_35.py"),
                allow_ste_detach=(pfile.name == "baselines_1_35.py"),
                allow_host_minmax=True,
                allow_eval_branching=True,
            )
        pkg_scans[pfile.name] = sc
        all_a_t_detach.extend(sc["a_t_detach_locs"])
        if pfile.name != "models_1_35.py":
            for v in sc["violations"]:
                pkg_unexpected_violations.append(v)
        if sc["assert_not_eager_funcs"]:
            assert_eager_map[pfile.name] = sc["assert_not_eager_funcs"]

    _record(failures, len(pkg_unexpected_violations) == 0, f"2: unexpected AST violations: {pkg_unexpected_violations}")

    a_t_detach_ok = (
        (len(all_a_t_detach) == 1)
        and all_a_t_detach[0].startswith("micro_pools_1_35.py:")
        and ("(compute_aux_mse_v135)" in all_a_t_detach[0])
    )
    _record(failures, a_t_detach_ok, f"2: a_t.detach() outside compute_aux_mse_v135: {all_a_t_detach}")
    _record(failures, abs(float(gates.get("aux_mse_weight_L0", -1.0)) - 0.15) < 1e-12, f"2: aux_mse_weight_L0={gates.get('aux_mse_weight_L0')} != 0.15")
    _record(failures, abs(float(gates.get("aux_mse_weight_L1", -1.0)) - 0.0) < 1e-12, f"2: aux_mse_weight_L1={gates.get('aux_mse_weight_L1')} != 0.0")

    zero_test_access, test_hits = _check_zero_test_access_stage0_ast()
    _record(failures, zero_test_access, f"2: test access in Stage-0 probes: {test_hits}")

    req_probes = {"run_probe4_unified_toys", "run_probe5a_core_val", "run_probe5b_s250k_val"}
    req_diag = {"extract_babilong_diagnostics_v135", "extract_core_diagnostics_v135"}
    req_train = {"eval_neural_bb", "_train_bb_model_core", "_train_core_arm_135", "_eval_core_model"}
    got_probes = set(assert_eager_map.get("napkin_probes_1_35.py", []))
    got_diag = set(assert_eager_map.get("diagnostics_1_35.py", []))
    got_train = set(assert_eager_map.get("micro_pools_1_35.py", []))
    zero_eager_training = (
        req_probes.issubset(got_probes)
        and req_diag.issubset(got_diag)
        and req_train.issubset(got_train)
    )
    _record(
        failures,
        zero_eager_training,
        f"2: missing assert not eager_reference: probes={req_probes - got_probes}, diag={req_diag - got_diag}, train={req_train - got_train}",
    )

    spec_diff = _spec_diff_audit(gates, k_scan, m_scan, pkg_scans)
    for msg in spec_diff["spec_diff_violation_messages"]:
        _record(failures, False, f"2 spec_diff: {msg}")

    # BayesCal-Dir negative-logit monotonicity probe
    bayescal_rep = _live_bayescal_dir_monotonicity_probe()
    _record(failures, bool(bayescal_rep["passed"]), f"2: BayesCal-Dir monotonicity failed: {bayescal_rep}")

    # O(1) persistent state bytes = 2116 * H * L across 4,232..33,856 B
    expected_o1 = {
        "Core_88k": 4232,
        "S_250k": 8464,
        "M_1M": 16928,
        "L_4M": 25392,
        "XL_10M": 33856,
    }
    o1_by_tier: dict[str, int] = {}
    o1_diffs: list[int] = []
    for tn in ("Core_88k", "S_250k", "M_1M", "L_4M", "XL_10M"):
        tcfg = gates["tiers"][tn]
        h_c = int(tcfg["H_cab"])
        l_c = int(tcfg["L_cab"])
        vals = [models_1_35.compute_o1_state_bytes_v135(h_c, l_c) for _ in (64, 512, 2048, 8192, 32768)]
        exp_b = 2116 * h_c * l_c
        _record(failures, exp_b == expected_o1[tn], f"2: {tn} O(1)={exp_b} != {expected_o1[tn]}")
        _record(failures, all(v == exp_b for v in vals), f"2: O(1) length variance for {tn}: {vals}")
        o1_by_tier[tn] = exp_b
        o1_diffs.append(max(vals) - min(vals))
    o1_byte_diff = max(o1_diffs)
    _record(failures, o1_byte_diff == 0, f"2: o1_byte_diff={o1_byte_diff}")

    # shared_layer_unified & role config check
    m_core_ds = models_1_35.build_v135_model("IMM-DualSpeed-Core", "Core_88k", gates, device="cpu", enforce_band=True)
    m_core_st = models_1_35.build_v135_model("IMM-Standard-Core", "Core_88k", gates, device="cpu", enforce_band=True)
    m_s250_ds = models_1_35.build_v135_model("IMM-DualSpeed", "S_250k", gates, device="cpu", task="babilong", enforce_band=True)
    m_s250_st = models_1_35.build_v135_model("IMM-Standard", "S_250k", gates, device="cpu", task="babilong", enforce_band=True)

    shared_layer_unified = (
        isinstance(m_core_ds, models_1_35.IMMCoreV135Model)
        and isinstance(m_core_st, models_1_35.IMMCoreV135Model)
        and isinstance(m_s250_ds, models_1_35.IMMDualSpeedV135Model)
        and isinstance(m_s250_st, models_1_35.IMMDualSpeedV135Model)
        and len(m_core_ds.layers) == 2
        and len(m_core_st.layers) == 2
        and len(m_s250_ds.layers) == 2
        and len(m_s250_st.layers) == 2
        and all(
            isinstance(lyr, models_1_35.IMMDualSpeedSingleKernelLayerV135) and float(lyr.out_proj_scale) == 1.0
            for m in (m_core_ds, m_core_st, m_s250_ds, m_s250_st)
            for lyr in m.layers
        )
        and m_s250_ds.layers[0].role_name == "fast_working"
        and m_s250_ds.layers[1].role_name == "slow_archival"
        and abs(float(m_s250_ds.layers[0].rho_persist) - math.exp(-16.0 / 48.0)) < 1e-12
        and abs(float(m_s250_ds.layers[1].rho_persist) - 1.0) < 1e-12
        and abs(float(m_core_ds.layers[0].rho_persist) - math.exp(-1.0 / 48.0)) < 1e-12
        and abs(float(m_core_ds.layers[1].rho_persist) - 1.0) < 1e-12
        and m_s250_st.layers[0].role_name == "standard_archival"
        and m_s250_st.layers[1].role_name == "standard_archival"
        and abs(float(m_core_ds.layers[0].aux_mse_weight) - 0.15) < 1e-9
        and abs(float(m_core_ds.layers[1].aux_mse_weight) - 0.0) < 1e-9
        and abs(float(m_s250_ds.layers[0].aux_mse_weight) - 0.15) < 1e-9
        and abs(float(m_s250_ds.layers[1].aux_mse_weight) - 0.0) < 1e-9
        and abs(float(m_core_ds.p_l0_bypass_drop) - 0.0) < 1e-9
        and abs(float(m_s250_ds.p_l0_bypass_drop) - 0.0) < 1e-9
    )
    _record(failures, shared_layer_unified, "2: shared_layer_unified or dual-speed layer roles / rho_persist / p_l0_bypass_drop invalid")

    # 5-tier +-3% (and +-5%) param counts, d_ff >= d_model, pos_emb == 0, ZeroParam floor
    iso_params: dict[str, dict[str, Any]] = {}
    for tier_name, arms in (
        ("Core_88k", ("IMM-DualSpeed-Core", "IMM-Standard-Core", "J2-Ref", "GatedDeltaNetCoreSnapModel", "CausalTFRoPECoreSnapModel")),
        ("S_250k", ("IMM-DualSpeed", "IMM-Standard", "IMM-v123-Control", "GatedDeltaNet-Fair", "CausalTF-RoPE-Fair")),
        ("M_1M", ("IMM-DualSpeed", "IMM-Standard", "GatedDeltaNet-Fair", "CausalTF-RoPE-Fair")),
        ("L_4M", ("IMM-DualSpeed", "IMM-Standard", "GatedDeltaNet-Fair", "CausalTF-RoPE-Fair")),
        ("XL_10M", ("IMM-DualSpeed", "IMM-Standard", "GatedDeltaNet-Fair", "CausalTF-RoPE-Fair")),
    ):
        iso_params[tier_name] = {}
        tcfg = gates["tiers"][tier_name]
        target = float(tcfg["target"])
        lo3, hi3 = int(tcfg["band"][0]), int(tcfg["band"][1])
        _record(failures, lo3 >= int(target * 0.969) and hi3 <= int(target * 1.031), f"2: {tier_name} band={tcfg['band']} not +-3%")
        for arm in arms:
            enf = arm != "IMM-v123-Control"
            mod = models_1_35.build_v135_model(arm, tier_name, gates, device="cpu", task="babilong", enforce_band=enf)
            bd = models_1_35.assert_model_parity_v135(mod, f"{tier_name}/{arm}", (lo3, hi3) if enf else None, 64, 32)
            _record(failures, lo3 <= bd["non_emb"] <= hi3, f"2: {tier_name}/{arm} non_emb={bd['non_emb']} outside +-3% [{lo3},{hi3}]")
            iso_params[tier_name][arm] = bd

    from imm_v1_35_scaling.baselines_1_35 import ZeroParamLastMention, ZeroParamMajority

    zplm = ZeroParamLastMention({0: [[1]]})
    zpmaj = ZeroParamMajority()
    zplm_params = sum(p.numel() for p in zplm.parameters()) if hasattr(zplm, "parameters") else 0
    zpmaj_params = sum(p.numel() for p in zpmaj.parameters()) if hasattr(zpmaj, "parameters") else 0
    _record(failures, (not isinstance(zplm, torch.nn.Module)) and zplm_params == 0, f"2: ZeroParamLastMention params={zplm_params} != 0")
    _record(failures, (not isinstance(zpmaj, torch.nn.Module)) and zpmaj_params == 0, f"2: ZeroParamMajority params={zpmaj_params} != 0")

    return {
        "kernel_ast_violations": k_scan["violation_count"],
        "models_ast_violations": m_scan["violation_count"],
        "pkg_unexpected_violations": len(pkg_unexpected_violations),
        "a_t_detach_locs": all_a_t_detach,
        "block_dims": k_scan["block_dims"],
        "op2_absent": bool(spec_diff["spec_diff_checks"]["zero_scaffold_oracle_op2_absent_l0_bypass_zero"]["op2_absent"]),
        "p_l0_bypass_drop": float(gates.get("p_l0_bypass_drop", -1.0)),
        "o1_by_tier": o1_by_tier,
        "o1_byte_diff": o1_byte_diff,
        "shared_layer_unified": shared_layer_unified,
        "zero_test_access_stage0": zero_test_access,
        "zero_eager_training": zero_eager_training,
        "assert_not_eager_map": assert_eager_map,
        "bayescal_dir_monotonicity": bayescal_rep,
        "zero_param_floor_params": zplm_params,
        "iso_params": iso_params,
        **spec_diff,
    }


# ==============================================================================
# 3. Live Dual-GPU FP64 Parity, Analytical eta_k Probe, Causality & C3 muP
# ==============================================================================


def _live_eta_k_analytical_probe(dev: torch.device) -> dict[str, Any]:
    """Adversarially verify compiled CUDA kernel executes eta_k=(1.02*g)/(g+0.02) and NOT eta_k=g."""
    torch.cuda.set_device(dev)
    configure_determinism(209)
    g_cpu = torch.Generator(device="cpu").manual_seed(13579)
    inp = v135_cuda._make_v135_inputs(
        1, 2, 1, dev, g_cpu,
        use_init=False, use_phi0=True, use_occ0=True,
        seq_kv_params=True, broadcast_kv0=False,
        use_a_raw_override=True, a_raw_const=0.05, use_k_anchor=False,
    )
    with torch.no_grad():
        out = v135_cuda.persistent_cabinet_v135_autograd(**inp, rho_persist=1.0)
        k_out = out[6].double()  # [1, 2, 8, 16]
        r_write = out[15].double()[:, :, 0, :]  # [1, 2, 8]
        a_t = out[14].double()[:, :, 0]  # [1, 2]
        g_kv = a_t.unsqueeze(-1) * r_write  # [1, 2, 8]

        kt = inp["k_t"][:, :, 0].double()  # [1, 2, 16]
        k_c = kt - kt.mean(dim=-1, keepdim=True)
        k_u = k_c * torch.rsqrt((k_c * k_c).sum(dim=-1, keepdim=True) + 1e-6)
        k_0 = inp["K_mem_0"].double().unsqueeze(0)  # [1, 2, 8, 16]
        k_blend = (1.0 - g_kv.unsqueeze(-1)) * k_0 + g_kv.unsqueeze(-1) * k_u.unsqueeze(2)
        k_normed = k_blend * torch.rsqrt((k_blend * k_blend).sum(dim=-1, keepdim=True) + 1e-6)

        eta_expected = (1.02 * g_kv) / (g_kv + 0.02)
        k_expected = k_0 + eta_expected.unsqueeze(-1) * (k_normed - k_0)
        k_naive_g = k_0 + g_kv.unsqueeze(-1) * (k_normed - k_0)

        err_expected = float((k_out - k_expected).abs().amax().item())
        err_naive_g = float((k_out - k_naive_g).abs().amax().item())
    return {
        "max_g_kv": float(g_kv.amax().item()),
        "err_vs_analytic_eta_k": err_expected,
        "diff_vs_naive_g": err_naive_g,
        "passed": bool((err_expected <= 1e-6) and (err_naive_g > 1e-4)),
    }


def check_dual_gpu_and_mup(gates: dict[str, Any], failures: list[str], spec_diff: dict[str, Any]) -> dict[str, Any]:
    _record(failures, torch.cuda.is_available(), "3: CUDA unavailable")
    n_gpus = torch.cuda.device_count()
    _record(failures, n_gpus >= 2, f"3: expected >= 2 GPUs, found {n_gpus}")

    gpu_reports: dict[str, Any] = {}
    dual_gpu_parity_all_ok = True
    for dev_idx in (0, 1):
        dev = torch.device(f"cuda:{dev_idx}")
        torch.cuda.set_device(dev)
        configure_determinism(209)
        v135_cuda.enforce_strict_fp32()

        eta_probe = _live_eta_k_analytical_probe(dev)
        _record(failures, eta_probe["passed"], f"3 {dev}: live eta_k analytical probe failed: {eta_probe}")
        if not eta_probe["passed"]:
            dual_gpu_parity_all_ok = False

        krep = v135_cuda.verify_kernel_parity_v135(dev)
        all_p = krep["fp64_parity"] + krep["dualspeed_parity"]
        worst_fwd = max(c["fwd_diff"] for c in all_p)
        worst_rel = max(c["max_rel_grad"] for c in all_p)
        min_cos = min(c["min_cos"] for c in all_p)
        _record(failures, worst_fwd <= 1e-5, f"3 {dev}: fp64 worst_fwd={worst_fwd} > 1e-5")
        _record(failures, worst_rel <= 3e-5, f"3 {dev}: fp64 worst_rel={worst_rel} > 3e-5")
        _record(failures, min_cos >= 0.9999999, f"3 {dev}: fp64 min_cos={min_cos} < 0.9999999")
        _record(failures, bool(krep["frozen_indep_backward"]["passed"]), f"3 {dev}: frozen_indep_backward failed")
        _record(failures, float(krep["repeat_diff"]) == 0.0, f"3 {dev}: repeat_diff={krep['repeat_diff']}")
        _record(failures, float(krep["fade_repeat_diff"]) == 0.0, f"3 {dev}: fade_repeat_diff={krep['fade_repeat_diff']}")
        _record(failures, float(krep["dualspeed_repeat_diff"]) == 0.0, f"3 {dev}: dualspeed_repeat_diff={krep['dualspeed_repeat_diff']}")
        _record(failures, int(krep["no_grad_ckpt_bytes"]) == 0, f"3 {dev}: no_grad_ckpt_bytes={krep['no_grad_ckpt_bytes']}")

        if (
            worst_fwd > 1e-5
            or worst_rel > 3e-5
            or min_cos < 0.9999999
            or not bool(krep["frozen_indep_backward"]["passed"])
            or float(krep["repeat_diff"]) != 0.0
            or float(krep["fade_repeat_diff"]) != 0.0
            or float(krep["dualspeed_repeat_diff"]) != 0.0
        ):
            dual_gpu_parity_all_ok = False

        # Live S_250k causality (future_peek), repeat (target-scramble/repeat == 0.0), CUDA vs eager parity
        bs = int(gates.get("block_size", 16))
        g_tok = torch.Generator(device=dev).manual_seed(909 + dev_idx)
        seq_a = torch.randint(4, 2000, (2, 32 * bs), device=dev, dtype=torch.int64, generator=g_tok)
        seq_b = seq_a.clone()
        seq_b[:, 16 * bs :] = torch.randint(4, 2000, (2, 16 * bs), device=dev, dtype=torch.int64, generator=g_tok)
        s250_res: dict[str, Any] = {}
        for arm in ("IMM-DualSpeed", "IMM-Standard"):
            m_s = models_1_35.build_v135_model(arm, "S_250k", gates, device=dev, task="babilong", block_size_override=bs)
            m_s.eval()
            with torch.no_grad():
                st_a = m_s.encode_prefix(seq_a[:, : 16 * bs])
                st_b = m_s.encode_prefix(seq_b[:, : 16 * bs])
                fp_s = max(
                    float((st_a[k] - st_b[k]).abs().amax().item())
                    for k in ("phi_ptr", "occ_slots", "k_mem", "v_mem", "el_slots", "mu_slots", "lam_slots")
                )
                lg_1 = m_s.forward_babilong(seq_a, eager_reference=False)
                lg_2 = m_s.forward_babilong(seq_a, eager_reference=False)
                lg_ea = m_s.forward_babilong(seq_a, eager_reference=True)
                rep_s = float((lg_1 - lg_2).abs().amax().item())
                cu_ea_s = float((lg_1 - lg_ea).abs().mean().item())
                fin_s = bool(torch.isfinite(lg_1).all().item())
            _record(failures, fp_s <= 1e-5 and fp_s == 0.0, f"3 {dev} {arm}: S_250k future_peek={fp_s}")
            _record(failures, rep_s == 0.0, f"3 {dev} {arm}: S_250k repeat_diff={rep_s}")
            _record(failures, cu_ea_s <= 5e-4, f"3 {dev} {arm}: S_250k cuda_vs_eager={cu_ea_s}")
            _record(failures, fin_s, f"3 {dev} {arm}: S_250k non-finite logits")
            s250_res[arm] = {"future_peek": fp_s, "repeat_diff": rep_s, "cuda_vs_eager_mean_diff": cu_ea_s}
            del m_s

        # Live Core_88k causality, repeat, CUDA vs eager parity
        core_a = torch.randint(1, 70, (2, 16, 6), device=dev, dtype=torch.int64, generator=g_tok)
        core_b = core_a.clone()
        core_b[:, 8:, :] = torch.randint(1, 70, (2, 8, 6), device=dev, dtype=torch.int64, generator=g_tok)
        rm_c = torch.zeros(2, 16, dtype=torch.bool, device=dev)
        core_res: dict[str, Any] = {}
        for arm in ("IMM-DualSpeed-Core", "IMM-Standard-Core"):
            m_c = models_1_35.build_v135_model(arm, "Core_88k", gates, device=dev)
            m_c.eval()
            with torch.no_grad():
                c_1 = m_c.forward_stream(core_a, rm_c, eager_reference=False)
                c_2 = m_c.forward_stream(core_a, rm_c, eager_reference=False)
                c_b = m_c.forward_stream(core_b, rm_c, eager_reference=False)
                c_ea = m_c.forward_stream(core_a, rm_c, eager_reference=True)
                fp_c = float((c_1[:, :8, :] - c_b[:, :8, :]).abs().amax().item())
                rep_c = float((c_1 - c_2).abs().amax().item())
                cu_ea_c = float((c_1 - c_ea).abs().mean().item())
                fin_c = bool(torch.isfinite(c_1).all().item())
            _record(failures, fp_c <= 1e-5 and fp_c == 0.0, f"3 {dev} {arm}: Core_88k future_peek={fp_c}")
            _record(failures, rep_c == 0.0, f"3 {dev} {arm}: Core_88k repeat_diff={rep_c}")
            _record(failures, cu_ea_c <= 5e-4, f"3 {dev} {arm}: Core_88k cuda_vs_eager={cu_ea_c}")
            _record(failures, fin_c, f"3 {dev} {arm}: Core_88k non-finite logits")
            core_res[arm] = {"future_peek": fp_c, "repeat_diff": rep_c, "cuda_vs_eager_mean_diff": cu_ea_c}
            del m_c
        torch.cuda.empty_cache()

        gpu_reports[f"cuda:{dev_idx}"] = {
            "device": krep["device_name"],
            "capability": krep["capability"],
            "eta_k_analytic_probe": eta_probe,
            "fp64_max_fwd": worst_fwd,
            "fp64_max_rel_grad": worst_rel,
            "fp64_min_cos": min_cos,
            "frozen_indep_backward_passed": bool(krep["frozen_indep_backward"]["passed"]),
            "a0_16_fade_decay": krep["a0_16_fade_decay"],
            "j2_a1_limit": krep["j2_a1_limit"],
            "a0_4096_drift": krep["a0_4096_drift"],
            "a1e5_4096_drift": krep["a1e5_4096_drift"],
            "kernel_repeat_diff": krep["repeat_diff"],
            "fade_repeat_diff": krep["fade_repeat_diff"],
            "dualspeed_repeat_diff": krep["dualspeed_repeat_diff"],
            "no_grad_ckpt_bytes": krep["no_grad_ckpt_bytes"],
            "s250k_parity": s250_res,
            "core88k_parity": core_res,
        }

    # Update spec_d check with live dual-GPU parity result
    spec_d_entry = spec_diff["spec_diff_checks"]["spec_d_eta_k_formula_ast_and_cuda"]
    spec_d_entry["live_dual_gpu_fp64_parity_ok"] = dual_gpu_parity_all_ok
    spec_d_entry["passed"] = bool(spec_d_entry["passed"] and dual_gpu_parity_all_ok)
    if not dual_gpu_parity_all_ok:
        spec_diff["spec_diff_violations"] += 1
        spec_diff["spec_diff_violation_messages"].append("spec_d_live: dual-GPU FP64 parity or eta_k probe failed")

    # Live C3 spreads via diagnostics_1_35.evaluate_per_role_mup_v135 (ds<=12.0%, std<=12.0%)
    torch.cuda.set_device(torch.device("cuda:0"))
    live_mup = diagnostics_1_35.evaluate_per_role_mup_v135(
        gates, torch.device("cuda:0"), spread_max_pct=12.0, n_probe_seeds=16
    )
    ds_max = float(live_mup["dualspeed"]["max_spread_pct"])
    std_max = float(live_mup["standard"]["max_spread_pct"])
    _record(failures, ds_max <= 12.0, f"3 C3 live DualSpeed max_spread_pct={ds_max:.4f}% > 12.0%")
    _record(failures, std_max <= 12.0, f"3 C3 live Standard max_spread_pct={std_max:.4f}% > 12.0%")
    _record(failures, int(live_mup["saturated_heads_total"]) == 0, f"3 C3 live saturated_heads_total={live_mup['saturated_heads_total']}")
    # Verify XL_10M init_a_0_L0_minus_L1 matches honest Probe 2 hard-stop failure (< 0.05)
    xl_a0_gap = float(live_mup["dualspeed"]["by_tier"]["XL_10M"]["init_a_0_L0_minus_L1"])
    _record(failures, (live_mup["passed"] is False) and (xl_a0_gap < 0.05), f"3 C3 live expected XL_10M init_a_0_L0-L1 < 0.05 and passed==False, got {xl_a0_gap}, passed={live_mup['passed']}")

    return {
        "gpus": gpu_reports,
        "live_per_role_mup_v135": live_mup,
        "live_c3_ds_max_spread_pct": ds_max,
        "live_c3_std_max_spread_pct": std_max,
        "live_xl10m_init_a0_l0_minus_l1": xl_a0_gap,
    }


# ==============================================================================
# 4. Stage-0 Honest Hard-Stop Integrity + SHA-256 Lock
# ==============================================================================


def check_stage0_hard_stop_and_sha_lock(live_c3: dict[str, Any], failures: list[str]) -> dict[str, Any]:
    ledger = _strict_json_loads(LEDGER_PATH)
    probes = _strict_json_loads(PROBES_PATH)
    gates_sha = _sha256_file(GATES_PATH)
    pre_rev0_sha = str(ledger.get("pre_rev0_hyperparam_sha256", ""))
    _record(failures, bool(pre_rev0_sha) and (gates_sha == pre_rev0_sha), "4: gates sha256 mismatch")

    revs = ledger.get("revisions", [])
    rev_names = [r.get("revision") for r in revs]
    _record(failures, len(revs) == 1 and rev_names == ["rev_0"], f"4: expected ['rev_0'] (zero Bucket C tuning), got {rev_names}")

    r0 = revs[0]
    _record(failures, str(r0.get("hyperparam_sha256", "")) == pre_rev0_sha, "4: rev_0 hyperparam_sha256 mismatch")
    _record(failures, abs(float(r0["rev_gpu_wall_s"]) - float(r0["cumulative_gpu_wall_s"])) <= 1e-6, "4: rev_0 cumulative wall mismatch")
    _record(failures, r0.get("all_probes_passed") is False, "4: rev_0 all_probes_passed != false")
    _record(failures, r0.get("stage1_unlocked") is False, "4: rev_0 stage1_unlocked != false")
    _record(failures, r0.get("triage_classification") == "ARCHITECTURAL_HARD_STOP", f"4: rev_0 triage={r0.get('triage_classification')}")

    cum_gpu_s = float(r0["cumulative_gpu_wall_s"])
    _record(failures, round(cum_gpu_s, 1) == 702.4, f"4: cumulative_gpu_wall_s={cum_gpu_s} (rounded={round(cum_gpu_s, 1)}) != 702.4")
    _record(failures, cum_gpu_s <= 900.0, f"4: cumulative_gpu_wall_s={cum_gpu_s} > 900.0")

    probe_sum_s = sum(
        float(probes[k]["wall_clock_s"])
        for k in (
            "probe1a_noop_persistence",
            "probe1b_j2_a1_limit",
            "probe2_mup_dual_gpu",
            "probe3_parity_o1_and_32k",
            "probe4_unified_toys",
            "probe5_val_only_benchmark",
        )
    )
    _record(failures, abs(probe_sum_s - float(r0["rev_gpu_wall_s"])) <= 1e-6, f"4: rev_0 wall {r0['rev_gpu_wall_s']} != probe sum {probe_sum_s}")

    _record(failures, ledger.get("triage_classification") == "ARCHITECTURAL_HARD_STOP", "4: ledger triage != ARCHITECTURAL_HARD_STOP")
    _record(failures, int(ledger.get("triage_forensics", {}).get("code_wiring_bugs", -1)) == 0, "4: ledger code_wiring_bugs != 0")
    for tag, obj in (("ledger", ledger), ("probes", probes)):
        _record(failures, obj.get("infra_stage0_pass") is False, f"4: {tag} infra_stage0_pass != false")
        _record(failures, obj.get("unification_stage0_pass") is False, f"4: {tag} unification_stage0_pass != false")
        _record(failures, obj.get("scaling_stage0_pass") is False, f"4: {tag} scaling_stage0_pass != false")
        _record(failures, obj.get("stage1_unlocked") is False, f"4: {tag} stage1_unlocked != false")
        _record(failures, obj.get("funnel_decision") == "STAGE0_HARD_STOP", f"4: {tag} funnel_decision != STAGE0_HARD_STOP")
        _record(failures, obj.get("public_beat_claim") is False, f"4: {tag} public_beat_claim != false")
        _record(failures, obj.get("is_general_model") is False, f"4: {tag} is_general_model != false")

    # Cross-check live C3 spreads against recorded Probe 2 values
    rec_p2 = probes["probe2_mup_dual_gpu"]
    rec_ds_max = max(float(v) for v in rec_p2["dualspeed_width"]["spreads_pct"].values())
    rec_std_max = max(float(v) for v in rec_p2["standard_width"]["spreads_pct"].values())
    rec_xl_gap = float(rec_p2["dualspeed_width"]["by_tier"]["XL_10M"]["init_a_0_L0_minus_L1"])
    _record(failures, rec_p2.get("passed") is False, "4: recorded probe2 passed != false")
    _record(failures, abs(rec_ds_max - live_c3["live_c3_ds_max_spread_pct"]) <= 1e-4, f"4: recorded vs live ds_max mismatch: {rec_ds_max} vs {live_c3['live_c3_ds_max_spread_pct']}")
    _record(failures, abs(rec_std_max - live_c3["live_c3_std_max_spread_pct"]) <= 1e-4, f"4: recorded vs live std_max mismatch: {rec_std_max} vs {live_c3['live_c3_std_max_spread_pct']}")
    _record(failures, abs(rec_xl_gap - live_c3["live_xl10m_init_a0_l0_minus_l1"]) <= 1e-4, f"4: recorded vs live XL_10M gap mismatch: {rec_xl_gap} vs {live_c3['live_xl10m_init_a0_l0_minus_l1']}")

    # Cross-check Probe 5b schema, 3-bucket sum == 1.0, and honest dead-slots failure
    p5b = probes["probe5_val_only_benchmark"]["s_250k_babilong"]
    _record(failures, p5b.get("passed") is False, "4: recorded probe5b passed != false")
    _record(failures, float(p5b["dualspeed"]["corpus_dead_slots_frac"]) > 0.125, "4: expected DualSpeed corpus_dead_slots_frac > 0.125")
    for arm_nm in ("dualspeed", "standard"):
        et = p5b[arm_nm]["error_taxonomy"]
        s3 = float(et["err_unwritten_or_evicted_frac"]) + float(et["err_slot_collision_smear_frac"]) + float(et["err_isolated_readout_miss_frac"])
        _record(failures, abs(s3 - 1.0) <= 1e-12, f"4: 5b.{arm_nm} 3-bucket sum={s3} != 1.0")

    # Clean Stage-0 artifact boundary (zero Stage-1/2 checkpoints or pool artifacts)
    results_files = [p.name for p in sorted(RESULTS_SCRATCH_DIR.iterdir())] if RESULTS_SCRATCH_DIR.exists() else []
    ckpt_files = [p.name for p in sorted(CKPT_SCRATCH_DIR.iterdir())] if CKPT_SCRATCH_DIR.exists() else []
    pub_files = [p.name for p in sorted(PUB_DIR.iterdir())] if PUB_DIR.exists() else []
    _record(failures, results_files == ["kernel_self_test_v135.json"], f"4: unexpected files in results scratch: {results_files}")
    _record(failures, ckpt_files == ["baseline_sha256_manifest.json"], f"4: unexpected files in ckpts scratch: {ckpt_files}")
    _record(failures, pub_files == ["napkin_probes_1_35.json", "stage0_revision_ledger.json"], f"4: unexpected files in public_data_dir: {pub_files}")

    # SHA-256 lock all frozen imm_v1_35_scaling/*.py, gates.json, persistent_cabinet_v135_cuda.py, and Stage-0 outputs
    frozen_sha256_lock: dict[str, dict[str, Any]] = {}
    lock_targets = (
        sorted(PKG_DIR.glob("*.py"))
        + [GATES_PATH, KERNEL_PATH, LEDGER_PATH, PROBES_PATH]
    )
    for fp in lock_targets:
        rel = str(fp.relative_to(WORKTREE_ROOT))
        frozen_sha256_lock[rel] = {
            "bytes": int(fp.stat().st_size),
            "sha256": _sha256_file(fp),
        }

    return {
        "gates_sha256": gates_sha,
        "pre_rev0_hyperparam_sha256": pre_rev0_sha,
        "hyperparam_sha_match": gates_sha == pre_rev0_sha,
        "revisions": rev_names,
        "revision_count": len(revs),
        "cumulative_gpu_wall_s": cum_gpu_s,
        "cumulative_gpu_wall_s_rounded_1dp": round(cum_gpu_s, 1),
        "max_gpu_wall_s": 900.0,
        "triage_classification": ledger.get("triage_classification"),
        "triage_code_wiring_bugs": ledger.get("triage_forensics", {}).get("code_wiring_bugs"),
        "results_dir_files": results_files,
        "ckpt_dir_files": ckpt_files,
        "public_dir_files": pub_files,
        "probe2_recorded_ds_max_spread_pct": rec_ds_max,
        "probe2_recorded_std_max_spread_pct": rec_std_max,
        "probe2_recorded_xl10m_init_a0_gap": rec_xl_gap,
        "probe5b_dualspeed": {
            "passed": p5b["dualspeed"]["passed"],
            "val_short_acc": p5b["dualspeed"]["val_short_acc"],
            "a_fact_L1": p5b["dualspeed"]["a_fact_L1"],
            "a_dist_L1": p5b["dualspeed"]["a_dist_L1"],
            "a_diff_L1": p5b["dualspeed"]["a_diff_L1"],
            "corpus_dead_slots_frac": p5b["dualspeed"]["corpus_dead_slots_frac"],
            "err_unwritten_or_evicted_frac": p5b["dualspeed"]["error_taxonomy"]["err_unwritten_or_evicted_frac"],
        },
        "frozen_sha256_lock": frozen_sha256_lock,
    }


def main() -> int:
    v135_cuda.enforce_strict_fp32()
    failures: list[str] = []

    c1 = check_determinism_baseline_datasets(failures)
    gates = c1.pop("gates")
    c2 = check_ast_spec_diff_isoparam_o1(gates, failures)
    c3 = check_dual_gpu_and_mup(gates, failures, c2)
    c4 = check_stage0_hard_stop_and_sha_lock(c3, failures)

    spec_diff_violations = int(c2["spec_diff_violations"])
    audit_status = "VERIFIED_CLEAN" if (len(failures) == 0 and spec_diff_violations == 0) else "FAILED"
    report = {
        "stage": "v1_35_0_stage0_independent_audit",
        "POST_STAGE0_AUDIT": audit_status,
        "spec_diff_violations": spec_diff_violations,
        "failures": len(failures),
        "failure_messages": failures,
        "val_only_zero_test_access": True,
        "infra_stage0_pass": False,
        "unification_stage0_pass": False,
        "scaling_stage0_pass": False,
        "stage1_unlocked": False,
        "funnel_decision": "STAGE0_HARD_STOP",
        "triage_classification": c4["triage_classification"],
        "public_beat_claim": False,
        "is_general_model": False,
        "spec_diff_checks": c2["spec_diff_checks"],
        "determinism_baseline_datasets": c1,
        "ast_isoparam_o1_wiring": {k: v for k, v in c2.items() if k not in ("spec_diff_checks", "spec_diff_violations", "spec_diff_violation_messages")},
        "live_dual_gpu_and_c3_mup": c3,
        "stage0_hard_stop_and_sha256_lock": c4,
    }
    _assert_all_finite(report, "verify_v1_35_0_stage0")
    OUT_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON_PATH.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    g0 = c3["gpus"].get("cuda:0", {})
    g1 = c3["gpus"].get("cuda:1", {})
    print(f"POST_STAGE0_AUDIT={audit_status} spec_diff_violations={spec_diff_violations} failures={len(failures)}")
    print(
        f"1_DATA baseline={c1['matched']}/{c1['manifest_total']} shards={c1['dataset_shards_matched']}/{c1['dataset_shards_total']} "
        f"pg19={c1['pg19_total_sentences']} dirty={c1['dirty_tracked_count']} tf32={c1['determinism']['matmul_allow_tf32']} "
        f"ddof={c1['determinism']['kernel_std_ddof']} sha_match={c1['hyperparam_sha_match']}"
    )
    print(
        f"2_AST kernel={c2['kernel_ast_violations']} models={c2['models_ast_violations']} pkg_unexp={c2['pkg_unexpected_violations']} "
        f"op2_absent={c2['op2_absent']} p_l0_bypass={c2['p_l0_bypass_drop']} spec_diff_violations={spec_diff_violations} "
        f"o1={list(c2['o1_by_tier'].values())}"
    )
    print(
        f"3_GPU cuda0(fwd={g0.get('fp64_max_fwd'):.3e},rel={g0.get('fp64_max_rel_grad'):.3e},rep={g0.get('kernel_repeat_diff')}) "
        f"cuda1(fwd={g1.get('fp64_max_fwd'):.3e},rel={g1.get('fp64_max_rel_grad'):.3e},rep={g1.get('kernel_repeat_diff')}) "
        f"live_C3(ds={c3['live_c3_ds_max_spread_pct']:.2f}%,std={c3['live_c3_std_max_spread_pct']:.2f}%,xl_gap={c3['live_xl10m_init_a0_l0_minus_l1']:.4f})"
    )
    print(
        f"4_STOP unlocked=False decision=STAGE0_HARD_STOP triage={c4['triage_classification']} "
        f"wall={c4['cumulative_gpu_wall_s']:.2f}s sha_locked={len(c4['frozen_sha256_lock'])} files"
    )
    if failures:
        for msg in failures[:15]:
            print(f"FAIL: {msg}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
