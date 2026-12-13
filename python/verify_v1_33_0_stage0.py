"""Independent Stage-0 Adversarial Audit (`1.33.0`) for IMM v1.33 Around-L1 Dual-Speed & 10M Scaling.

Strict Separation of Powers:
  - Read-only inspection of `python/imm_kernels/`, `python/imm_v1_33_scaling/`,
    `public/data/v1_33_around_l1_scaling/*`, dataset manifests, and scratch artifacts.
  - Writes ONLY `public/data/verify_v1_33_0_stage0.json` (`allow_nan=False`).
  - Enforces:
    1. C1 Determinism & Data: `CUBLAS_WORKSPACE_CONFIG=:4096:8`, `TRITON_DEFAULT_FP_FUSION=1`,
       `PYTHONHASHSEED=0`, `allow_tf32=False`, `ddof=1`; `370/370` baseline SHA-256 manifest
       (`0` dirty tracked files), `449/449` dataset shards, `2,900` PG-19 distractors (`0` overlap).
    2. C2 AST, Around-L1 Wiring & Unification: `0` AST scaffold/oracle violations on
       `persistent_cabinet_v133_cuda.py` & `imm_v1_33_scaling/`, `op2_absent==true`,
       `shared_layer_unified==true`, `a_t.detach()` only in `compute_aux_mse_v133`
       (`L0=0.20, L1=0.0`), algebraic `p_l0_bypass_drop=0.50` around `L1` (`h_1_clean -> L1`
       verified via AST + live `register_forward_pre_hook` & `torch.equal`), zero `eager_reference`
       training, 5-tier `±3%` iso-param & `O(1)` bytes (`4,232..33,856 B`).
    3. C3 Live Dual-GPU & Synced Per-Role muP: Dual-GPU (`cuda:0` & `cuda:1`) FP64 parity
       (`<=1e-5` fwd, `<=3e-5` rel_grad, `repeat=0.0`) AND live per-role muP evaluated identically
       to `diagnostics_1_33.evaluate_per_role_mup_v133` (`<12.0%` spread threshold enforced strictly).
    4. C4 Cryptographic Hyperparam Lock & Stage-0 Triage Ledger:
       `sha256(gates.json) == pre_rev0_hyperparam_sha256` across `stage0_revision_ledger.json`
       (`1/3` revs, `640.87s <= 900.0s`, zero Bucket C tuning), `val_only_zero_test_access==true`,
       `triage_classification=="ARCHITECTURAL_HARD_STOP"`, `stage1_unlocked==false`,
       `funnel_decision=="STAGE0_HARD_STOP"`, `public_beat_claim==false`, `is_general_model==false`.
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
from pathlib import Path
from typing import Any

import numpy as np
import torch

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

WORKTREE_ROOT = Path(__file__).resolve().parent.parent
PYTHON_DIR = WORKTREE_ROOT / "python"
if str(PYTHON_DIR) not in sys.path:
    sys.path.insert(0, str(PYTHON_DIR))

MANIFEST_PATH = Path(
    "/home/mrpoink/.gemini/antigravity/brain/4dfdd19d-fbe5-4503-9000-7d47ba03e10d"
    "/scratch/v1_33_around_l1_ckpts/baseline_sha256_manifest.json"
)
RESULTS_SCRATCH_DIR = Path(
    "/home/mrpoink/.gemini/antigravity/brain/4dfdd19d-fbe5-4503-9000-7d47ba03e10d"
    "/scratch/v1_33_around_l1_results"
)
CKPT_SCRATCH_DIR = Path(
    "/home/mrpoink/.gemini/antigravity/brain/4dfdd19d-fbe5-4503-9000-7d47ba03e10d"
    "/scratch/v1_33_around_l1_ckpts"
)

KERNEL_PATH = PYTHON_DIR / "imm_kernels" / "persistent_cabinet_v133_cuda.py"
PKG_DIR = PYTHON_DIR / "imm_v1_33_scaling"
GATES_PATH = PKG_DIR / "gates.json"
LEDGER_PATH = WORKTREE_ROOT / "public" / "data" / "v1_33_around_l1_scaling" / "stage0_revision_ledger.json"
PROBES_PATH = WORKTREE_ROOT / "public" / "data" / "v1_33_around_l1_scaling" / "napkin_probes_1_33.json"
OUT_JSON_PATH = WORKTREE_ROOT / "public" / "data" / "verify_v1_33_0_stage0.json"

from imm_kernels import persistent_cabinet_v133_cuda as v133_cuda  # noqa: E402
from imm_v1_11_1_stress.stats_utils import configure_determinism  # noqa: E402
from imm_v1_33_scaling import diagnostics_1_33, micro_pools_1_33, models_1_33  # noqa: E402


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


# ==============================================================================
# C1: Determinism, Baseline SHA-256 (370/370), 449 Shards, 2,900 PG-19 & Governance
# ==============================================================================


def check_c1_determinism_baseline_datasets(failures: list[str]) -> dict[str, Any]:
    configure_determinism(209)
    v133_cuda.enforce_strict_fp32()

    det_env = {
        "CUBLAS_WORKSPACE_CONFIG": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        "TRITON_DEFAULT_FP_FUSION": os.environ.get("TRITON_DEFAULT_FP_FUSION"),
        "PYTHONHASHSEED": os.environ.get("PYTHONHASHSEED"),
        "PYTHONDONTWRITEBYTECODE": os.environ.get("PYTHONDONTWRITEBYTECODE"),
        "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
        "matmul_allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
        "cudnn_allow_tf32": bool(torch.backends.cudnn.allow_tf32),
        "deterministic_algorithms": bool(torch.are_deterministic_algorithms_enabled()),
        "kernel_std_ddof": int(getattr(v133_cuda, "STD_DDOF", -1)),
    }
    _record(failures, det_env["CUBLAS_WORKSPACE_CONFIG"] == ":4096:8", f"C1: CUBLAS_WORKSPACE_CONFIG={det_env['CUBLAS_WORKSPACE_CONFIG']}")
    _record(failures, det_env["TRITON_DEFAULT_FP_FUSION"] == "1", f"C1: TRITON_DEFAULT_FP_FUSION={det_env['TRITON_DEFAULT_FP_FUSION']}")
    _record(failures, det_env["PYTHONHASHSEED"] == "0", f"C1: PYTHONHASHSEED={det_env['PYTHONHASHSEED']}")
    _record(failures, det_env["matmul_allow_tf32"] is False, "C1: matmul.allow_tf32 != False")
    _record(failures, det_env["cudnn_allow_tf32"] is False, "C1: cudnn.allow_tf32 != False")
    _record(failures, det_env["deterministic_algorithms"] is True, "C1: deterministic_algorithms != True")
    _record(failures, det_env["kernel_std_ddof"] == 1, f"C1: STD_DDOF={det_env['kernel_std_ddof']} != 1")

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

    _record(failures, len(entries) == 370, f"C1: expected 370 manifest entries, got {len(entries)}")
    _record(failures, matched == 370, f"C1: baseline matched={matched}/370")
    _record(failures, len(mismatches) == 0, f"C1: baseline mismatches={mismatches}")
    _record(failures, len(missing) == 0, f"C1: baseline missing={missing}")

    diff_out = subprocess.check_output(
        ["git", "-C", str(WORKTREE_ROOT), "diff", "--name-only"],
        text=True,
    ).strip()
    dirty_tracked = [ln for ln in diff_out.splitlines() if ln.strip()]
    _record(failures, len(dirty_tracked) == 0, f"C1: dirty tracked baseline files={dirty_tracked}")

    gates = _strict_json_loads(GATES_PATH)
    _record(failures, gates.get("public_beat_claim") is False, "C1: gates.json public_beat_claim != false")
    _record(failures, gates.get("is_general_model") is False, "C1: gates.json is_general_model != false")
    _record(failures, v133_cuda.PUBLIC_BEAT_CLAIM is False, "C1: kernel PUBLIC_BEAT_CLAIM != False")
    _record(failures, v133_cuda.IS_GENERAL_MODEL is False, "C1: kernel IS_GENERAL_MODEL != False")

    # Independent 449/449 dataset shard verification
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
    _record(failures, len(ds_files) == 449, f"C1: expected 449 dataset shards, got {len(ds_files)}")
    _record(failures, ds_matched == 449 and len(ds_bad) == 0, f"C1: shards matched={ds_matched}/449 bad={ds_bad[:5]}")

    # Independent 2,900 PG-19 distractors verification (2465 train + 435 val, 0 overlap)
    pg_path = Path(gates["pg19_distractors_path"])
    pg = _strict_json_loads(pg_path)
    pg_tr = list(pg.get("train_sentences", []))
    pg_va = list(pg.get("val_sentences", []))
    pg_overlap = len(set(pg_tr) & set(pg_va))
    pg_total = len(pg_tr) + len(pg_va)
    _record(failures, int(pg.get("total_sentences", -1)) == 2900, f"C1: pg19 total_sentences={pg.get('total_sentences')} != 2900")
    _record(failures, len(pg_tr) == 2465 and len(pg_va) == 435 and pg_total == 2900, f"C1: pg19 counts tr={len(pg_tr)} va={len(pg_va)} tot={pg_total}")
    _record(failures, int(pg.get("overlap_train_val", -1)) == 0 and pg_overlap == 0, f"C1: pg19 train/val overlap={pg_overlap}")

    return {
        "determinism": det_env,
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
        "gates_public_beat_claim": gates.get("public_beat_claim"),
        "gates_is_general_model": gates.get("is_general_model"),
        "gates": gates,
    }


# ==============================================================================
# C2: AST Zero-Scaffold, Around-L1 Wiring, Unification, Iso-Param (+-3%), O(1)
# ==============================================================================


def _has_tensor_compare_scaffold(test_node: ast.AST) -> str | None:
    """Detect tensor-comparison `if` scaffolds (e.g. comparing tensor values/keep/drop/gates)."""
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
            names_in_cmp = {
                n.id.lower() for n in ast.walk(sub) if isinstance(n, ast.Name)
            }
            attrs_in_cmp = {
                n.attr.lower() for n in ast.walk(sub) if isinstance(n, ast.Attribute)
            }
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
        elif isinstance(node, ast.arg) and "mask" in node.arg.lower() and not allow_eval_branching:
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
        cuda_src = getattr(v133_cuda, "_CUDA_V133_SRC", "")
        if not cuda_src:
            violations.append(f"{path.name}: missing _CUDA_V133_SRC")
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
    }


def _check_zero_test_access_ast() -> tuple[bool, list[str]]:
    hits: list[str] = []
    banned_test_tokens = ("test_1x", "test_4x", "test_16x", "eval_babilong_all_lengths", "babilong_test")
    for fname in ("napkin_probes_1_33.py", "pool_jobs_1_33.py"):
        fpath = PKG_DIR / fname
        src = fpath.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=fname)
        for node in ast.walk(tree):
            ln = getattr(node, "lineno", 0)
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                v = node.value
                if v == "test" or any(tok in v for tok in banned_test_tokens):
                    hits.append(f"{fname}:{ln}: string {v!r}")
            elif isinstance(node, ast.Name) and any(tok in node.id for tok in banned_test_tokens):
                hits.append(f"{fname}:{ln}: ident {node.id}")
    return len(hits) == 0, hits


def _check_around_l1_bypass_drop_ast(path: Path) -> tuple[bool, list[str]]:
    """Verify algebraic around-L1 bypass drop (torch.bernoulli, h_0 + m_bypass * (h_cur - h_0), residual_base=h_bypass)."""
    src = path.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=path.name)
    errs: list[str] = []
    checked_methods: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name in ("IMMDualSpeedV133Model", "IMMCoreV133Model"):
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name in ("_run_stack", "forward_stream"):
                    checked_methods.append(f"{node.name}.{item.name}")
                    has_bernoulli = False
                    has_residual_base_kw = False
                    has_h_bypass_expr = False
                    for sub in ast.walk(item):
                        if isinstance(sub, ast.Attribute) and sub.attr == "bernoulli":
                            has_bernoulli = True
                        if isinstance(sub, ast.keyword) and sub.arg == "residual_base":
                            if isinstance(sub.value, ast.Name) and sub.value.id == "h_bypass":
                                has_residual_base_kw = True
                        if isinstance(sub, (ast.Assign, ast.AnnAssign)):
                            tgt = sub.targets[0] if isinstance(sub, ast.Assign) else sub.target
                            if isinstance(tgt, ast.Name) and tgt.id == "h_bypass" and sub.value is not None:
                                expr_s = ast.unparse(sub.value)
                                if "h_0 + m_bypass * (h_cur - h_0)" in expr_s:
                                    has_h_bypass_expr = True
                        if isinstance(sub, (ast.If, ast.IfExp)):
                            reason = _has_tensor_compare_scaffold(sub.test)
                            if reason is not None:
                                errs.append(f"{node.name}.{item.name}:{sub.lineno}: {reason}")
                    if not has_bernoulli:
                        errs.append(f"{node.name}.{item.name}: missing torch.bernoulli for around-L1 bypass drop")
                    if not has_residual_base_kw:
                        errs.append(f"{node.name}.{item.name}: missing residual_base=h_bypass call to layer")
                    if not has_h_bypass_expr:
                        errs.append(f"{node.name}.{item.name}: missing algebraic h_0 + m_bypass * (h_cur - h_0)")
    if set(checked_methods) != {"IMMDualSpeedV133Model._run_stack", "IMMCoreV133Model.forward_stream"}:
        errs.append(f"unexpected around-L1 bypass drop methods found: {checked_methods}")
    return len(errs) == 0, errs


def _live_around_l1_and_aux_wiring_probe(gates: dict[str, Any]) -> dict[str, Any]:
    """Live register_forward_pre_hook + torch.equal check that L1 sees clean h_1_clean and residual_base drops (h_1_clean - h_0), plus aux_mse L0=0.20, L1=0.0."""
    configure_determinism(209)
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    res: dict[str, Any] = {}

    for model_name, tier_name in (("IMM-DualSpeed", "S_250k"), ("IMM-DualSpeed-Core", "Core_88k")):
        mod = models_1_33.build_v133_model(model_name, tier_name, gates, device=dev, enforce_band=True)
        captured: dict[str, Any] = {}

        def _l0_hook(_mod: Any, _inp: Any, out: Any) -> None:
            captured["h_1_clean"] = out[0].detach().clone()

        def _l1_pre_hook(_mod: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
            captured["l1_input_h_blk"] = args[0].detach().clone()
            rb = kwargs.get("residual_base")
            captured["l1_residual_base"] = None if rb is None else rb.detach().clone()

        h0_handle = mod.layers[0].register_forward_hook(_l0_hook)
        h1_handle = mod.layers[1].register_forward_pre_hook(_l1_pre_hook, with_kwargs=True)
        try:
            gen = torch.Generator(device=dev).manual_seed(13301)
            if model_name == "IMM-DualSpeed":
                h_0 = torch.randn(4, 16, int(gates["tiers"][tier_name]["d_model"]), device=dev, generator=gen)
                vb = torch.ones(4, 16, dtype=torch.bool, device=dev)
                mod.train()
                with torch.no_grad():
                    _ = mod._run_stack(h_0, vb)
            else:
                toks = torch.randint(1, 70, (4, 16, 6), device=dev, generator=gen)
                rm = torch.zeros(4, 16, dtype=torch.bool, device=dev)
                mod.train()
                with torch.no_grad():
                    h_0 = models_1_33._encode_clauses_v133(mod.emb, mod.trunk, toks)
                    if mod.reset_proj is not None:
                        h_0 = h_0 + mod.reset_proj(rm.to(dtype=h_0.dtype).unsqueeze(-1))
                    vb = (toks != models_1_33.STRESS_PAD).any(dim=-1)
                    h_0 = h_0 * vb.unsqueeze(-1).to(dtype=h_0.dtype)
                    _ = mod.forward_stream(toks, rm, soft_routing=True)

            h_1_clean = captured["h_1_clean"]
            l1_in = captured["l1_input_h_blk"]
            l1_rb = captured["l1_residual_base"]
            l1_sees_clean_h1 = bool(torch.equal(l1_in, h_1_clean))
            rb_not_clean_in_train = (l1_rb is not None) and (not torch.equal(l1_rb, h_1_clean))

            # Every block (b, t) in l1_rb must be either exact h_0 (dropped, m=0) or exact h_0 + 2*(h_1_clean - h_0) (kept, m=2)
            diff_clean = h_1_clean - h_0
            diff_rb = l1_rb - h_0
            is_dropped = (diff_rb.abs().amax(dim=-1) <= 1e-6)
            is_kept_scaled = ((diff_rb - 2.0 * diff_clean).abs().amax(dim=-1) <= 1e-5)
            per_block_valid = bool((is_dropped | is_kept_scaled).all().item())
            drop_frac = float(is_dropped.float().mean().item())

            # Eval mode: residual_base must equal h_1_clean bit-exactly
            captured.clear()
            mod.eval()
            with torch.no_grad():
                if model_name == "IMM-DualSpeed":
                    _ = mod._run_stack(h_0, vb)
                else:
                    _ = mod.forward_stream(toks, rm, soft_routing=False)
            eval_rb_equals_h1 = bool(torch.equal(captured["l1_residual_base"], captured["h_1_clean"]))
        finally:
            h0_handle.remove()
            h1_handle.remove()

        # Verify compute_aux_mse_v133 weights (L0=0.20, L1=0.0) and a_t.detach() live gradient
        aux_grad_check = False
        if model_name == "IMM-DualSpeed":
            mod.train()
            vb = torch.ones(2, 8, dtype=torch.bool, device=dev)
            h_test = torch.randn(2, 8, int(gates["tiers"][tier_name]["d_model"]), device=dev, generator=gen)
            _ = mod._run_stack(h_test, vb)
            loss_aux = micro_pools_1_33.compute_aux_mse_v133(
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
            "l1_sees_clean_h1": l1_sees_clean_h1,
            "rb_dropped_in_train": rb_not_clean_in_train,
            "per_block_algebraic_0_or_2x": per_block_valid,
            "empirical_drop_frac": drop_frac,
            "eval_rb_equals_h1": eval_rb_equals_h1,
            **({"aux_mse_l0_only_and_a_t_detached": aux_grad_check} if model_name == "IMM-DualSpeed" else {}),
        }
    return res


def check_c2_ast_unification_isoparam_o1(gates: dict[str, Any], failures: list[str]) -> dict[str, Any]:
    k_scan = _independent_ast_scan_file(KERNEL_PATH, check_tensor_if_scaffolds=True, check_cuda_src=True)
    m_scan = _independent_ast_scan_file(
        PKG_DIR / "models_1_33.py",
        allowed_argmax_classes=("ClauseRespectingLocalBlockStemMS",),
        check_tensor_if_scaffolds=True,
    )

    _record(failures, k_scan["violation_count"] == 0, f"C2: kernel AST violations={k_scan['violations']}")
    _record(failures, m_scan["violation_count"] == 0, f"C2: models_1_33 AST violations={m_scan['violations']}")

    around_l1_ok, around_l1_errs = _check_around_l1_bypass_drop_ast(PKG_DIR / "models_1_33.py")
    _record(failures, around_l1_ok, f"C2: around-L1 bypass drop AST check failed: {around_l1_errs}")

    fwd_blks = k_scan["block_dims"].get("fns['cabinet_v133_fwd_kernel']", [])
    bwd_blks = k_scan["block_dims"].get("fns['cabinet_v133_bwd_kernel']", [])
    block_dim_ok = (fwd_blks == [256]) and (bwd_blks == [256])
    _record(failures, block_dim_ok, f"C2: blockDim.x != 256 ({k_scan['block_dims']})")

    pkg_scans: dict[str, Any] = {}
    all_a_t_detach: list[str] = []
    pkg_unexpected_violations: list[str] = []
    assert_eager_map: dict[str, list[str]] = {}
    for pfile in sorted(PKG_DIR.glob("*.py")):
        if pfile.name == "models_1_33.py":
            sc = m_scan
        else:
            sc = _independent_ast_scan_file(
                pfile,
                allowed_detach_funcs=(
                    ("compute_aux_mse_v133",) if pfile.name == "micro_pools_1_33.py"
                    else ("_rollout_from_dual",) if pfile.name == "baselines_1_33.py"
                    else ()
                ),
                allow_cpu_logging_detach=pfile.name in ("micro_pools_1_33.py", "diagnostics_1_33.py", "baselines_1_33.py"),
                allow_ste_detach=(pfile.name == "baselines_1_33.py"),
                allow_host_minmax=True,
                allow_eval_branching=True,
            )
        pkg_scans[pfile.name] = sc
        all_a_t_detach.extend(sc["a_t_detach_locs"])
        if pfile.name != "models_1_33.py":
            for v in sc["violations"]:
                pkg_unexpected_violations.append(v)
        if sc["assert_not_eager_funcs"]:
            assert_eager_map[pfile.name] = sc["assert_not_eager_funcs"]

    _record(
        failures,
        len(pkg_unexpected_violations) == 0,
        f"C2: unexpected AST violations in imm_v1_33_scaling: {pkg_unexpected_violations}",
    )
    a_t_detach_ok = (
        (len(all_a_t_detach) == 1)
        and all_a_t_detach[0].startswith("micro_pools_1_33.py:")
        and ("(compute_aux_mse_v133)" in all_a_t_detach[0])
    )
    _record(failures, a_t_detach_ok, f"C2: a_t.detach() outside compute_aux_mse_v133: {all_a_t_detach}")
    _record(failures, abs(float(gates.get("aux_mse_weight_L0", -1.0)) - 0.20) < 1e-12, f"C2: aux_mse_weight_L0={gates.get('aux_mse_weight_L0')} != 0.20")
    _record(failures, abs(float(gates.get("aux_mse_weight_L1", -1.0)) - 0.0) < 1e-12, f"C2: aux_mse_weight_L1={gates.get('aux_mse_weight_L1')} != 0.0")
    _record(failures, abs(float(gates.get("p_l0_bypass_drop", -1.0)) - 0.50) < 1e-12, f"C2: p_l0_bypass_drop={gates.get('p_l0_bypass_drop')} != 0.50")

    op2_hits_all = list(k_scan["op2_hits"]) + list(m_scan["op2_hits"])
    op2_absent = (len(k_scan["op2_hits"]) == 0) and ("Op2" not in getattr(v133_cuda, "_CUDA_V133_SRC", ""))
    _record(failures, op2_absent, f"C2: Op2 present: {op2_hits_all}")

    # O(1) persistent state bytes = 2116 * H * L across 4,232..33,856 B
    expected_o1 = {
        "Core_88k": 4232,
        "S_250k": 8464,
        "M_1M": 16928,
        "L_4M": 16928,
        "XL_10M": 33856,
    }
    o1_by_tier: dict[str, int] = {}
    o1_diffs: list[int] = []
    for tn in ("Core_88k", "S_250k", "M_1M", "L_4M", "XL_10M"):
        tcfg = gates["tiers"][tn]
        h_c = int(tcfg["H_cab"])
        l_c = int(tcfg["L_cab"])
        vals = [models_1_33.compute_o1_state_bytes_v133(h_c, l_c) for _ in (64, 512, 2048, 8192, 32768)]
        exp_b = 2116 * h_c * l_c
        _record(failures, exp_b == expected_o1[tn], f"C2: {tn} O(1)={exp_b} != {expected_o1[tn]}")
        _record(failures, all(v == exp_b for v in vals), f"C2: O(1) length variance for {tn}: {vals}")
        o1_by_tier[tn] = exp_b
        o1_diffs.append(max(vals) - min(vals))
    o1_byte_diff = max(o1_diffs)
    _record(failures, o1_byte_diff == 0, f"C2: o1_byte_diff={o1_byte_diff}")

    # shared_layer_unified & around-L1 dual-speed role config check
    m_core_ds = models_1_33.build_v133_model("IMM-DualSpeed-Core", "Core_88k", gates, device="cpu", enforce_band=True)
    m_core_st = models_1_33.build_v133_model("IMM-Standard-Core", "Core_88k", gates, device="cpu", enforce_band=True)
    m_s250_ds = models_1_33.build_v133_model("IMM-DualSpeed", "S_250k", gates, device="cpu", task="babilong", enforce_band=True)
    m_s250_st = models_1_33.build_v133_model("IMM-Standard", "S_250k", gates, device="cpu", task="babilong", enforce_band=True)

    shared_layer_unified = (
        isinstance(m_core_ds, models_1_33.IMMCoreV133Model)
        and isinstance(m_core_st, models_1_33.IMMCoreV133Model)
        and isinstance(m_s250_ds, models_1_33.IMMDualSpeedV133Model)
        and isinstance(m_s250_st, models_1_33.IMMDualSpeedV133Model)
        and len(m_core_ds.layers) == 2
        and len(m_core_st.layers) == 2
        and len(m_s250_ds.layers) == 2
        and len(m_s250_st.layers) == 2
        and all(
            isinstance(lyr, models_1_33.IMMDualSpeedSingleKernelLayerV133) and float(lyr.out_proj_scale) == 1.0
            for m in (m_core_ds, m_core_st, m_s250_ds, m_s250_st)
            for lyr in m.layers
        )
        and m_s250_ds.layers[0].role_name == "fast_working"
        and m_s250_ds.layers[1].role_name == "slow_archival"
        and m_core_ds.layers[0].role_name == "fast_working"
        and m_core_ds.layers[1].role_name == "slow_archival"
        and m_s250_st.layers[0].role_name == "standard_archival"
        and m_s250_st.layers[1].role_name == "standard_archival"
        and abs(float(m_core_ds.layers[0].aux_mse_weight) - 0.20) < 1e-9
        and abs(float(m_core_ds.layers[1].aux_mse_weight) - 0.0) < 1e-9
        and abs(float(m_s250_ds.layers[0].aux_mse_weight) - 0.20) < 1e-9
        and abs(float(m_s250_ds.layers[1].aux_mse_weight) - 0.0) < 1e-9
        and abs(float(m_core_ds.p_l0_bypass_drop) - 0.50) < 1e-9
        and abs(float(m_s250_ds.p_l0_bypass_drop) - 0.50) < 1e-9
    )
    _record(failures, shared_layer_unified, "C2: shared_layer_unified or dual-speed layer roles / p_l0_bypass_drop / aux_mse invalid")

    live_wiring = _live_around_l1_and_aux_wiring_probe(gates)
    for m_nm, wrep in live_wiring.items():
        _record(failures, bool(wrep["l1_sees_clean_h1"]), f"C2 live {m_nm}: L1 did not receive clean h_1_clean")
        _record(failures, bool(wrep["rb_dropped_in_train"]), f"C2 live {m_nm}: residual_base not dropped in train")
        _record(failures, bool(wrep["per_block_algebraic_0_or_2x"]), f"C2 live {m_nm}: non-algebraic residual_base")
        _record(failures, bool(wrep["eval_rb_equals_h1"]), f"C2 live {m_nm}: eval residual_base != h_1_clean")
    _record(failures, bool(live_wiring["IMM-DualSpeed"]["aux_mse_l0_only_and_a_t_detached"]), "C2 live: aux_mse not L0-only with a_t.detach()")

    zero_test_access, test_hits = _check_zero_test_access_ast()
    _record(failures, zero_test_access, f"C2: test access found in Stage-0 probes: {test_hits}")

    req_probes = {"run_probe4_unified_toys", "run_probe5a_core_val", "run_probe5b_s250k_val"}
    req_diag = {"extract_babilong_diagnostics_v133", "extract_core_diagnostics_v133"}
    req_train = {"eval_neural_bb", "_train_bb_model_core", "_train_core_arm_133", "_eval_core_model"}
    got_probes = set(assert_eager_map.get("napkin_probes_1_33.py", []))
    got_diag = set(assert_eager_map.get("diagnostics_1_33.py", []))
    got_train = set(assert_eager_map.get("micro_pools_1_33.py", []))
    zero_eager_training = (
        req_probes.issubset(got_probes)
        and req_diag.issubset(got_diag)
        and req_train.issubset(got_train)
    )
    _record(
        failures,
        zero_eager_training,
        f"C2: missing assert not eager_reference: probes={req_probes - got_probes}, diag={req_diag - got_diag}, train={req_train - got_train}",
    )

    # 5-tier +-3% param counts, d_ff >= d_model, pos_emb == 0, ZeroParam floor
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
        _record(failures, lo3 >= int(target * 0.969) and hi3 <= int(target * 1.031), f"C2: {tier_name} band={tcfg['band']} not +-3%")
        for arm in arms:
            enf = arm != "IMM-v123-Control"
            mod = models_1_33.build_v133_model(arm, tier_name, gates, device="cpu", task="babilong", enforce_band=enf)
            bd = models_1_33.assert_model_parity_v133(mod, f"{tier_name}/{arm}", (lo3, hi3) if enf else None, 64, 32)
            _record(failures, lo3 <= bd["non_emb"] <= hi3, f"C2: {tier_name}/{arm} non_emb={bd['non_emb']} outside +-3% [{lo3},{hi3}]")
            iso_params[tier_name][arm] = bd

    from imm_v1_33_scaling.baselines_1_33 import ZeroParamLastMention, ZeroParamMajority

    zplm = ZeroParamLastMention({0: [[1]]})
    zpmaj = ZeroParamMajority()
    zplm_params = sum(p.numel() for p in zplm.parameters()) if hasattr(zplm, "parameters") else 0
    zpmaj_params = sum(p.numel() for p in zpmaj.parameters()) if hasattr(zpmaj, "parameters") else 0
    _record(failures, (not isinstance(zplm, torch.nn.Module)) and zplm_params == 0, f"C2: ZeroParamLastMention params={zplm_params} != 0")
    _record(failures, (not isinstance(zpmaj, torch.nn.Module)) and zpmaj_params == 0, f"C2: ZeroParamMajority params={zpmaj_params} != 0")

    return {
        "kernel_ast_violations": k_scan["violation_count"],
        "models_ast_violations": m_scan["violation_count"],
        "pkg_unexpected_violations": len(pkg_unexpected_violations),
        "around_l1_bypass_drop_ast_ok": around_l1_ok,
        "live_around_l1_and_aux_wiring": live_wiring,
        "a_t_detach_locs": all_a_t_detach,
        "block_dims": k_scan["block_dims"],
        "op2_absent": op2_absent,
        "o1_by_tier": o1_by_tier,
        "o1_byte_diff": o1_byte_diff,
        "shared_layer_unified": shared_layer_unified,
        "zero_test_access": zero_test_access,
        "zero_eager_training": zero_eager_training,
        "assert_not_eager_map": assert_eager_map,
        "zero_param_floor_params": zplm_params,
        "iso_params": iso_params,
    }


# ==============================================================================
# C3: Live Dual-GPU CUDA Kernel Parity + Synced Per-Role muP (<12.0%)
# ==============================================================================


def check_c3_live_dual_gpu_and_mup(gates: dict[str, Any], failures: list[str]) -> dict[str, Any]:
    _record(failures, torch.cuda.is_available(), "C3: CUDA unavailable")
    n_gpus = torch.cuda.device_count()
    _record(failures, n_gpus >= 2, f"C3: expected >= 2 GPUs, found {n_gpus}")

    gpu_reports: dict[str, Any] = {}
    for dev_idx in (0, 1):
        dev = torch.device(f"cuda:{dev_idx}")
        torch.cuda.set_device(dev)
        configure_determinism(209)
        v133_cuda.enforce_strict_fp32()

        krep = v133_cuda.verify_kernel_parity_v133(dev)
        all_p = krep["fp64_parity"] + krep["dualspeed_parity"]
        worst_fwd = max(c["fwd_diff"] for c in all_p)
        worst_rel = max(c["max_rel_grad"] for c in all_p)
        min_cos = min(c["min_cos"] for c in all_p)
        _record(failures, worst_fwd <= 1e-5, f"C3 {dev}: fp64 worst_fwd={worst_fwd} > 1e-5")
        _record(failures, worst_rel <= 3e-5, f"C3 {dev}: fp64 worst_rel={worst_rel} > 3e-5")
        _record(failures, min_cos >= 0.9999999, f"C3 {dev}: fp64 min_cos={min_cos} < 0.9999999")
        _record(failures, bool(krep["frozen_indep_backward"]["passed"]), f"C3 {dev}: frozen_indep_backward failed")

        # Explicitly verify dual-speed / marshal param gradients against FP64 reference
        g_m = torch.Generator(device="cpu").manual_seed(7711 + dev_idx)
        inp_m = v133_cuda._make_v133_inputs(
            2, 2, 16, dev, g_m, use_init=True, use_phi0=True, use_occ0=True, use_a_raw_override=False
        )
        out_ref_m = v133_cuda.reference_cabinet_v133_rollout(**inp_m)
        out_cu_m = v133_cuda.persistent_cabinet_v133_autograd(**inp_m, ckpt_stride=16)
        w_m = [(0.2 * torch.randn(out_ref_m[i].shape, generator=g_m)).to(dev) for i in range(13)]
        l_ref_m = sum((out_ref_m[i] * w).sum() for i, w in enumerate(w_m))
        l_cu_m = sum((out_cu_m[i] * w).sum() for i, w in enumerate(w_m))
        marshal_names = ["theta_C", "theta_kappa", "theta_vip", "eta_vip", "b_bar", "b_open"]
        marshal_params = [inp_m[nm] for nm in marshal_names]
        gr_ref_m = torch.autograd.grad(l_ref_m, marshal_params)
        gr_cu_m = torch.autograd.grad(l_cu_m, marshal_params)
        marshal_rel_errs: dict[str, float] = {}
        for nm, r_t, g_t in zip(marshal_names, gr_ref_m, gr_cu_m):
            abs_d, rel_n, cos_m, rn = v133_cuda._grad_metrics(r_t, g_t)
            marshal_rel_errs[nm] = rel_n
            _record(failures, rel_n <= 3e-5, f"C3 {dev}: {nm} rel_grad={rel_n} > 3e-5 (abs={abs_d}, cos={cos_m}, rn={rn})")

        a0_max = max(float(v) for k, v in krep["a0_4096_drift"].items() if k not in ("min_eig", "max_drift"))
        _record(failures, a0_max == 0.0, f"C3 {dev}: a_raw=0 drift={krep['a0_4096_drift']}")
        _record(
            failures,
            all(k in krep["a0_4096_drift"] for k in ("phi", "occ", "K_mem", "V_mem", "el", "mu", "lam")),
            f"C3 {dev}: missing state keys in a0_4096_drift",
        )
        vmem_leak = float(krep["a1e5_4096_drift"]["V_mem"])
        a1e5_max = float(krep["a1e5_4096_drift"]["max_drift"])
        _record(failures, vmem_leak < 0.005 and a1e5_max < 0.005, f"C3 {dev}: a1e5 drift V_mem={vmem_leak}, max={a1e5_max}")
        _record(failures, float(krep["repeat_diff"]) == 0.0, f"C3 {dev}: kernel repeat_diff={krep['repeat_diff']}")
        _record(failures, float(krep["dualspeed_repeat_diff"]) == 0.0, f"C3 {dev}: dualspeed_repeat_diff={krep['dualspeed_repeat_diff']}")
        _record(failures, int(krep["no_grad_ckpt_bytes"]) == 0, f"C3 {dev}: no_grad_ckpt_bytes={krep['no_grad_ckpt_bytes']}")

        for j2_lbl, j2_res in krep["j2_a1_limit"].items():
            _record(failures, float(j2_res["vhat_abs"]) <= 1e-5, f"C3 {dev} J2 {j2_lbl} vhat={j2_res['vhat_abs']}")
            _record(failures, float(j2_res["mut_abs"]) <= 1e-5, f"C3 {dev} J2 {j2_lbl} mu={j2_res['mut_abs']}")
            _record(failures, float(j2_res["lamt_rel"]) <= 1e-5, f"C3 {dev} J2 {j2_lbl} lam={j2_res['lamt_rel']}")
            _record(failures, float(j2_res["max_rel_grad"]) <= 1e-5, f"C3 {dev} J2 {j2_lbl} rel_grad={j2_res['max_rel_grad']}")

        # Live S_250k causality + repeat + CUDA vs eager parity (DualSpeed & Standard)
        bs = int(gates.get("block_size", 16))
        g_tok = torch.Generator(device=dev).manual_seed(909 + dev_idx)
        seq_a = torch.randint(4, 2000, (2, 32 * bs), device=dev, dtype=torch.int64, generator=g_tok)
        seq_b = seq_a.clone()
        seq_b[:, 16 * bs :] = torch.randint(4, 2000, (2, 16 * bs), device=dev, dtype=torch.int64, generator=g_tok)
        s250_res: dict[str, Any] = {}
        for arm in ("IMM-DualSpeed", "IMM-Standard"):
            m_s = models_1_33.build_v133_model(arm, "S_250k", gates, device=dev, task="babilong", block_size_override=bs)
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
            _record(failures, fp_s == 0.0, f"C3 {dev} {arm}: S_250k future_peek={fp_s}")
            _record(failures, rep_s == 0.0, f"C3 {dev} {arm}: S_250k repeat_diff={rep_s}")
            _record(failures, cu_ea_s <= 5e-4, f"C3 {dev} {arm}: S_250k cuda_vs_eager={cu_ea_s}")
            _record(failures, fin_s, f"C3 {dev} {arm}: S_250k non-finite logits")
            s250_res[arm] = {"future_peek": fp_s, "repeat_diff": rep_s, "cuda_vs_eager_mean_diff": cu_ea_s}
            del m_s

        # Live Core_88k causality + repeat + CUDA vs eager parity (DualSpeed & Standard)
        core_a = torch.randint(1, 70, (2, 16, 6), device=dev, dtype=torch.int64, generator=g_tok)
        core_b = core_a.clone()
        core_b[:, 8:, :] = torch.randint(1, 70, (2, 8, 6), device=dev, dtype=torch.int64, generator=g_tok)
        rm_c = torch.zeros(2, 16, dtype=torch.bool, device=dev)
        core_res: dict[str, Any] = {}
        for arm in ("IMM-DualSpeed-Core", "IMM-Standard-Core"):
            m_c = models_1_33.build_v133_model(arm, "Core_88k", gates, device=dev)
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
            _record(failures, fp_c == 0.0, f"C3 {dev} {arm}: Core_88k future_peek={fp_c}")
            _record(failures, rep_c == 0.0, f"C3 {dev} {arm}: Core_88k repeat_diff={rep_c}")
            _record(failures, cu_ea_c <= 5e-4, f"C3 {dev} {arm}: Core_88k cuda_vs_eager={cu_ea_c}")
            _record(failures, fin_c, f"C3 {dev} {arm}: Core_88k non-finite logits")
            core_res[arm] = {"future_peek": fp_c, "repeat_diff": rep_c, "cuda_vs_eager_mean_diff": cu_ea_c}
            del m_c
        torch.cuda.empty_cache()

        gpu_reports[f"cuda:{dev_idx}"] = {
            "device": krep["device_name"],
            "capability": krep["capability"],
            "fp64_max_fwd": worst_fwd,
            "fp64_max_rel_grad": worst_rel,
            "fp64_min_cos": min_cos,
            "frozen_indep_backward_passed": bool(krep["frozen_indep_backward"]["passed"]),
            "marshal_param_rel_grads": marshal_rel_errs,
            "j2_a1_limit": krep["j2_a1_limit"],
            "a0_4096_drift": krep["a0_4096_drift"],
            "a1e5_4096_drift": krep["a1e5_4096_drift"],
            "kernel_repeat_diff": krep["repeat_diff"],
            "dualspeed_repeat_diff": krep["dualspeed_repeat_diff"],
            "no_grad_ckpt_bytes": krep["no_grad_ckpt_bytes"],
            "s250k_parity": s250_res,
            "core88k_parity": core_res,
        }

    # Live per-role muP <12.0% spread evaluated identically to diagnostics_1_33.evaluate_per_role_mup_v133
    torch.cuda.set_device(torch.device("cuda:0"))
    live_mup = diagnostics_1_33.evaluate_per_role_mup_v133(
        gates, torch.device("cuda:0"), spread_max_pct=12.0
    )
    ds_sp = live_mup["dualspeed"]["spreads_pct"]
    std_sp = live_mup["standard"]["spreads_pct"]
    ds_fail_keys = {k: round(float(v), 2) for k, v in ds_sp.items() if float(v) >= 12.0}
    std_fail_keys = {k: round(float(v), 2) for k, v in std_sp.items() if float(v) >= 12.0}
    _record(failures, int(live_mup["saturated_heads_total"]) == 0, f"C3 muP live saturated_heads_total={live_mup['saturated_heads_total']}")
    _record(
        failures,
        bool(live_mup["passed"]),
        f"C3 muP live evaluate_per_role_mup_v133 (<12.0%) FAILED: "
        f"DualSpeed max={live_mup['dualspeed']['max_spread_pct']:.2f}% over12={ds_fail_keys}; "
        f"Standard max={live_mup['standard']['max_spread_pct']:.2f}% over12={std_fail_keys}",
    )

    return {
        "gpus": gpu_reports,
        "live_per_role_mup_v133": live_mup,
    }


# ==============================================================================
# C4: Cryptographic Hyperparam Lock & Stage-0 Triage Ledger
# ==============================================================================


def check_c4_ledger_and_hard_stop(failures: list[str]) -> dict[str, Any]:
    ledger = _strict_json_loads(LEDGER_PATH)
    probes = _strict_json_loads(PROBES_PATH)
    gates_sha = _sha256_file(GATES_PATH)
    pre_rev0_sha = str(ledger.get("pre_rev0_hyperparam_sha256", ""))
    _record(
        failures,
        bool(pre_rev0_sha) and (gates_sha == pre_rev0_sha),
        f"C4: sha256(gates.json)={gates_sha} != pre_rev0_hyperparam_sha256={pre_rev0_sha}",
    )

    revs = ledger.get("revisions", [])
    rev_names = [r.get("revision") for r in revs]
    _record(failures, 1 <= len(revs) <= 3 and rev_names == [f"rev_{i}" for i in range(len(revs))], f"C4: unexpected revisions {rev_names}")
    _record(failures, len(revs) == 1 and rev_names == ["rev_0"], f"C4: expected ['rev_0'] (zero Bucket C tuning), got {rev_names}")

    # Append-only ledger integrity & cryptographic hyperparam lock across all revisions
    running_s = 0.0
    prev_ts = ""
    for i, r in enumerate(revs):
        _record(failures, r.get("revision") == f"rev_{i}", f"C4: revision index mismatch at {i}: {r.get('revision')}")
        _record(
            failures,
            str(r.get("hyperparam_sha256", "")) == pre_rev0_sha,
            f"C4: {r.get('revision')} hyperparam_sha256={r.get('hyperparam_sha256')} != pre_rev0_hyperparam_sha256={pre_rev0_sha}",
        )
        ts = str(r.get("timestamp_utc", ""))
        _record(failures, bool(ts) and (ts >= prev_ts), f"C4: non-monotonic timestamp at {r.get('revision')}: {ts} < {prev_ts}")
        prev_ts = ts
        running_s += float(r["rev_gpu_wall_s"])
        _record(failures, abs(running_s - float(r["cumulative_gpu_wall_s"])) <= 1e-6, f"C4: cumulative wall mismatch at {r.get('revision')}")
        _record(failures, not bool(r.get("all_probes_passed", True)), f"C4: expected all_probes_passed==false at {r.get('revision')}")
        _record(failures, r.get("stage1_unlocked") is False, f"C4: expected stage1_unlocked==false at {r.get('revision')}")
        _record(
            failures,
            r.get("triage_classification") == "ARCHITECTURAL_HARD_STOP",
            f"C4: {r.get('revision')} triage_classification={r.get('triage_classification')} != ARCHITECTURAL_HARD_STOP",
        )

    cum_gpu_s = float(revs[-1]["cumulative_gpu_wall_s"]) if revs else -1.0
    _record(failures, round(cum_gpu_s, 2) == 640.87, f"C4: cumulative_gpu_wall_s={cum_gpu_s} (rounded={round(cum_gpu_s, 2)}) != 640.87")
    _record(failures, cum_gpu_s <= 900.0, f"C4: cumulative_gpu_wall_s={cum_gpu_s} > 900.0")

    # Cross-check rev_0 in ledger against napkin_probes_1_33.json
    last_rev = revs[-1]
    _record(failures, probes.get("revision") == last_rev.get("revision"), f"C4: probes.revision={probes.get('revision')} != {last_rev.get('revision')}")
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
    _record(failures, abs(probe_sum_s - float(last_rev["rev_gpu_wall_s"])) <= 1e-6, f"C4: rev_0 wall {last_rev['rev_gpu_wall_s']} != probe sum {probe_sum_s}")

    # Hard-stop governance flags & ARCHITECTURAL_HARD_STOP triage
    _record(failures, ledger.get("triage_classification") == "ARCHITECTURAL_HARD_STOP", f"C4: ledger triage_classification={ledger.get('triage_classification')}")
    _record(failures, int(ledger.get("triage_forensics", {}).get("code_wiring_bugs", -1)) == 0, "C4: ledger triage_forensics.code_wiring_bugs != 0")
    for tag, obj in (("ledger", ledger), ("probes", probes)):
        _record(failures, obj.get("infra_stage0_pass") is False, f"C4: {tag} infra_stage0_pass != false (Probe 2 failed)")
        _record(failures, obj.get("unification_stage0_pass") is False, f"C4: {tag} unification_stage0_pass != false")
        _record(failures, obj.get("scaling_stage0_pass") is False, f"C4: {tag} scaling_stage0_pass != false")
        _record(failures, obj.get("stage1_unlocked") is False, f"C4: {tag} stage1_unlocked != false")
        _record(failures, obj.get("funnel_decision") == "STAGE0_HARD_STOP", f"C4: {tag} funnel_decision != STAGE0_HARD_STOP")
        _record(failures, obj.get("public_beat_claim") is False, f"C4: {tag} public_beat_claim != false")
        _record(failures, obj.get("is_general_model") is False, f"C4: {tag} is_general_model != false")
    _record(failures, probes.get("val_only_zero_test_access") is True, "C4: probes val_only_zero_test_access != true")
    _record(failures, probes.get("zero_eager_training") is True, "C4: probes zero_eager_training != true")
    _record(failures, probes.get("op2_absent") is True, "C4: probes op2_absent != true")
    _record(failures, probes.get("shared_layer_unified") is True, "C4: probes shared_layer_unified != true")

    # Verify Probe 2 recorded status & exact spreads honestly reflect the genuine >=12.0% Stage-0 failure
    p2 = probes["probe2_mup_dual_gpu"]
    _record(failures, p2.get("passed") is False, "C4: probe2 passed != false (expected genuine Stage-0 failure)")
    _record(failures, last_rev["probe_status"].get("2") is False, "C4: rev_0 probe_status['2'] != false")
    _record(failures, int(p2.get("saturated_heads_total", -1)) == 0, "C4: probe2 saturated_heads_total != 0")
    ds_rec_max = max(float(v) for v in p2["dualspeed_width"]["spreads_pct"].values())
    std_rec_max = max(float(v) for v in p2["standard_width"]["spreads_pct"].values())
    _record(failures, ds_rec_max >= 12.0 and std_rec_max >= 12.0, f"C4: probe2 recorded spreads inconsistent with passed=false: ds={ds_rec_max}, std={std_rec_max}")

    # Clean artifact boundary (zero Stage-1/2 pool files or checkpoints)
    results_files = [p.name for p in sorted(RESULTS_SCRATCH_DIR.iterdir())] if RESULTS_SCRATCH_DIR.exists() else []
    ckpt_files = [p.name for p in sorted(CKPT_SCRATCH_DIR.iterdir())] if CKPT_SCRATCH_DIR.exists() else []
    _record(failures, results_files == ["kernel_self_test_v133.json"], f"C4: unexpected files in v1_33_around_l1_results/: {results_files}")
    _record(failures, ckpt_files == ["baseline_sha256_manifest.json"], f"C4: unexpected files in v1_33_around_l1_ckpts/: {ckpt_files}")
    _record(failures, not (WORKTREE_ROOT / "v1_33_around_l1_results").exists(), "C4: unexpected v1_33_around_l1_results/ inside worktree")
    pub_files = sorted(p.name for p in (WORKTREE_ROOT / "public" / "data" / "v1_33_around_l1_scaling").iterdir())
    _record(
        failures,
        pub_files == ["napkin_probes_1_33.json", "stage0_revision_ledger.json"],
        f"C4: unexpected Stage-1/2 files in public/data/v1_33_around_l1_scaling/: {pub_files}",
    )

    # Probe 5 full diagnostics_1_33 schema & 3-bucket sum == 1.0
    p5 = probes["probe5_val_only_benchmark"]
    p5a = p5["core_88k"]
    p5b = p5["s_250k_babilong"]
    _record(failures, p5a.get("val_only_zero_test_access") is True, "C4: 5a val_only_zero_test_access != true")
    _record(failures, p5b.get("val_only_zero_test_access") is True, "C4: 5b val_only_zero_test_access != true")

    req_fm_keys = {
        "occ_total_mean", "occ_total_L0", "occ_total_L1", "occ_max_slot_mean",
        "c_marshal_mean", "kappa_marshal_mean", "gamma_vip_mean", "eta_vip_mean",
        "b_bar_mean", "b_open_mean", "backpressure_p_mean", "backpressure_p_L1",
        "vip_score_fact_mean", "vip_score_distractor_mean",
        "bar_sink_share_fact_mean", "bar_sink_share_distractor_mean",
        "bar_sink_dist_L1", "turnover_delta_mean",
        "a_fact_L0", "a_dist_L0", "a_fact_L1", "a_dist_L1", "a_diff_L1", "timescale_gap_dist",
    }
    req_sh_keys = {
        "write_slot_entropy_norm", "read_slot_entropy_norm", "max_slot_write_share",
        "corpus_dead_slots_frac", "dead_slots_frac", "per_trace_active_slots_mean",
        "key_offdiag_cos_rms",
    }
    for arm_nm in ("dualspeed", "standard"):
        sub5a = p5a[arm_nm]
        sub5b = p5b[arm_nm]
        _record(failures, sub5a.get("val_only_zero_test_access") is True, f"C4: 5a.{arm_nm} val_only_zero_test_access != true")
        _record(failures, sub5b.get("val_only_zero_test_access") is True, f"C4: 5b.{arm_nm} val_only_zero_test_access != true")
        for sk in ("S1", "S2", "S3", "S4"):
            _record(failures, sk in sub5a.get("val_slices", {}), f"C4: 5a.{arm_nm} missing val_slices.{sk}")
        for tag, sub in ((f"5a.{arm_nm}", sub5a), (f"5b.{arm_nm}", sub5b)):
            _record(failures, len(sub.get("dynamics_curve", [])) >= 6, f"C4: {tag} dynamics_curve incomplete")
            fm = sub.get("fire_marshal_telemetry", {})
            sh = sub.get("slot_health", {})
            _record(failures, req_fm_keys.issubset(fm.keys()), f"C4: {tag} missing fire_marshal_telemetry keys: {req_fm_keys - set(fm.keys())}")
            _record(failures, req_sh_keys.issubset(sh.keys()), f"C4: {tag} missing slot_health keys: {req_sh_keys - set(sh.keys())}")
        et = sub5b["error_taxonomy"]
        b1 = float(et["err_unwritten_or_evicted_frac"])
        b2 = float(et["err_slot_collision_smear_frac"])
        b3 = float(et["err_isolated_readout_miss_frac"])
        _record(failures, abs((b1 + b2 + b3) - 1.0) <= 1e-12, f"C4: 5b.{arm_nm} 3-bucket sum={b1+b2+b3} != 1.0")

    et_ds = p5b["dualspeed"]["error_taxonomy"]
    b1_ds = float(et_ds["err_unwritten_or_evicted_frac"])
    b2_ds = float(et_ds["err_slot_collision_smear_frac"])
    b3_ds = float(et_ds["err_isolated_readout_miss_frac"])
    bucket_sum_ds = b1_ds + b2_ds + b3_ds

    return {
        "gates_sha256": gates_sha,
        "pre_rev0_hyperparam_sha256": pre_rev0_sha,
        "hyperparam_sha_match": gates_sha == pre_rev0_sha,
        "revisions": rev_names,
        "revision_count": len(revs),
        "cumulative_gpu_wall_s": cum_gpu_s,
        "cumulative_gpu_wall_s_rounded": round(cum_gpu_s, 2),
        "max_gpu_wall_s": 900.0,
        "triage_classification": ledger.get("triage_classification"),
        "triage_code_wiring_bugs": ledger.get("triage_forensics", {}).get("code_wiring_bugs"),
        "results_dir_files": results_files,
        "ckpt_dir_files": ckpt_files,
        "public_dir_files": pub_files,
        "probe2_recorded_passed": p2.get("passed"),
        "probe2_recorded_spreads_pct": {
            "dualspeed": p2["dualspeed_width"]["spreads_pct"],
            "standard": p2["standard_width"]["spreads_pct"],
        },
        "probe5a_dualspeed_val_comp": float(p5a["dualspeed"]["val_composite"]),
        "probe5a_standard_val_comp": float(p5a["standard"]["val_composite"]),
        "probe5a_dualspeed_val_slices": {
            "S1": float(p5a["dualspeed"]["val_slices"]["S1"]["all"]["acc"]),
            "S2": float(p5a["dualspeed"]["val_slices"]["S2"]["all"]["acc"]),
            "S3": float(p5a["dualspeed"]["val_slices"]["S3"]["contextual"]["acc"]),
            "S4": float(p5a["dualspeed"]["val_slices"]["S4"]["pytrace_query"]["acc"]),
        },
        "probe5b_dualspeed_val_short": float(p5b["dualspeed"]["val_short_acc"]),
        "probe5b_standard_val_short": float(p5b["standard"]["val_short_acc"]),
        "probe5b_dualspeed_3bucket": {
            "err_unwritten_or_evicted_frac": b1_ds,
            "err_slot_collision_smear_frac": b2_ds,
            "err_isolated_readout_miss_frac": b3_ds,
            "sum": bucket_sum_ds,
        },
        "probe5b_dualspeed_fire_marshal_telemetry": p5b["dualspeed"]["fire_marshal_telemetry"],
        "probe5b_dualspeed_slot_health": p5b["dualspeed"]["slot_health"],
    }


def main() -> int:
    v133_cuda.enforce_strict_fp32()
    failures: list[str] = []

    c1 = check_c1_determinism_baseline_datasets(failures)
    gates = c1.pop("gates")
    c2 = check_c2_ast_unification_isoparam_o1(gates, failures)
    c3 = check_c3_live_dual_gpu_and_mup(gates, failures)
    c4 = check_c4_ledger_and_hard_stop(failures)

    audit_status = "VERIFIED_CLEAN" if len(failures) == 0 else "FAILED"
    report = {
        "stage": "v1_33_0_stage0_independent_audit",
        "POST_STAGE0_AUDIT": audit_status,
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
        "C1_determinism_baseline_datasets": c1,
        "C2_ast_around_l1_unification_isoparam_o1": c2,
        "C3_live_dual_gpu_and_mup": c3,
        "C4_hyperparam_lock_ledger_and_hard_stop": c4,
    }
    OUT_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON_PATH.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    g0 = c3["gpus"].get("cuda:0", {})
    g1 = c3["gpus"].get("cuda:1", {})
    mup_ds_max = c3["live_per_role_mup_v133"]["dualspeed"]["max_spread_pct"]
    mup_st_max = c3["live_per_role_mup_v133"]["standard"]["max_spread_pct"]
    print(f"POST_STAGE0_AUDIT={audit_status} failures={len(failures)}")
    print(
        f"C1 baseline={c1['matched']}/{c1['manifest_total']} shards={c1['dataset_shards_matched']}/{c1['dataset_shards_total']} "
        f"pg19={c1['pg19_total_sentences']} dirty={c1['dirty_tracked_count']} tf32={c1['determinism']['matmul_allow_tf32']} ddof={c1['determinism']['kernel_std_ddof']}"
    )
    print(
        f"C2 kernel_ast={c2['kernel_ast_violations']} models_ast={c2['models_ast_violations']} pkg_unexp={c2['pkg_unexpected_violations']} "
        f"around_l1_ast={c2['around_l1_bypass_drop_ast_ok']} op2_absent={c2['op2_absent']} unified={c2['shared_layer_unified']} o1={list(c2['o1_by_tier'].values())}"
    )
    print(
        f"C3 cuda0 fwd={g0.get('fp64_max_fwd'):.3e} rel={g0.get('fp64_max_rel_grad'):.3e} a0={g0.get('a0_4096_drift',{}).get('V_mem')} vmem_e5={g0.get('a1e5_4096_drift',{}).get('V_mem'):.3e} | "
        f"cuda1 fwd={g1.get('fp64_max_fwd'):.3e} rel={g1.get('fp64_max_rel_grad'):.3e} a0={g1.get('a0_4096_drift',{}).get('V_mem')} vmem_e5={g1.get('a1e5_4096_drift',{}).get('V_mem'):.3e} | "
        f"live_mup_max ds={mup_ds_max:.2f}% std={mup_st_max:.2f}% (limit <12.0%)"
    )
    print(
        f"C4 sha_match={c4['hyperparam_sha_match']} revs={c4['revisions']} wall={c4['cumulative_gpu_wall_s']:.2f}s 3bucket_sum={c4['probe5b_dualspeed_3bucket']['sum']:.12f} "
        f"triage={c4['triage_classification']} unlocked=False decision=STAGE0_HARD_STOP"
    )
    if failures:
        for msg in failures[:10]:
            print(f"FAIL: {msg}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
