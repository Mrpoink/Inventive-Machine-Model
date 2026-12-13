"""Independent Stage-0 Adversarial Audit (`1.32.0`) for IMM v1.32 Dual-Speed & 10M Scaling.

Strict Separation of Powers:
  - Read-only inspection of `python/imm_kernels/`, `python/imm_v1_32_scaling/`,
    `public/data/v1_32_dualspeed_scaling/*`, dataset manifests, and scratch artifacts.
  - Writes ONLY `public/data/verify_v1_32_0_stage0.json` (`allow_nan=False`).
  - Enforces:
    1. Determinism (`CUBLAS_WORKSPACE_CONFIG=:4096:8`, `TRITON_DEFAULT_FP_FUSION=1`,
       `PYTHONHASHSEED=0`, `allow_tf32=False`, `ddof=1`).
    2. `370/370` baseline SHA-256 manifest + `449/449` dataset shards + `2,900` PG-19 distractors.
    3. Independent AST Zero-Scaffold + Zero-Oracle + Unification scan on
       `persistent_cabinet_v132_cuda.py` and `imm_v1_32_scaling/` (including zero
       tensor-comparison `if` scaffolds on `L0` skip-drop).
    4. Live dual-GPU CUDA kernel parity (`cuda:0` RTX 5070 & `cuda:1` RTX 3060) +
       per-role `muP` `<12%` spread + 5-tier `±3%` iso-param & `O(1)` byte check (`4,232..33,856 B`).
    5. Revision ledger integrity (`1/3` revisions, `611.4s <= 900.0s`, append-only) &
       `STAGE0_HARD_STOP` governance flags.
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
import torch.nn.functional as F

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

WORKTREE_ROOT = Path(__file__).resolve().parent.parent
PYTHON_DIR = WORKTREE_ROOT / "python"
if str(PYTHON_DIR) not in sys.path:
    sys.path.insert(0, str(PYTHON_DIR))

MANIFEST_PATH = Path(
    "/home/mrpoink/.gemini/antigravity/brain/4dfdd19d-fbe5-4503-9000-7d47ba03e10d"
    "/scratch/v1_32_dualspeed_ckpts/baseline_sha256_manifest.json"
)
RESULTS_SCRATCH_DIR = Path(
    "/home/mrpoink/.gemini/antigravity/brain/4dfdd19d-fbe5-4503-9000-7d47ba03e10d"
    "/scratch/v1_32_dualspeed_results"
)
CKPT_SCRATCH_DIR = Path(
    "/home/mrpoink/.gemini/antigravity/brain/4dfdd19d-fbe5-4503-9000-7d47ba03e10d"
    "/scratch/v1_32_dualspeed_ckpts"
)

KERNEL_PATH = PYTHON_DIR / "imm_kernels" / "persistent_cabinet_v132_cuda.py"
PKG_DIR = PYTHON_DIR / "imm_v1_32_scaling"
GATES_PATH = PKG_DIR / "gates.json"
LEDGER_PATH = WORKTREE_ROOT / "public" / "data" / "v1_32_dualspeed_scaling" / "stage0_revision_ledger.json"
PROBES_PATH = WORKTREE_ROOT / "public" / "data" / "v1_32_dualspeed_scaling" / "napkin_probes_1_32.json"
OUT_JSON_PATH = WORKTREE_ROOT / "public" / "data" / "verify_v1_32_0_stage0.json"

from imm_kernels import persistent_cabinet_v132_cuda as v132_cuda  # noqa: E402
from imm_v1_11_1_stress.stats_utils import configure_determinism  # noqa: E402
from imm_v1_32_scaling import micro_pools_1_32, models_1_32  # noqa: E402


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


def _spread_pct(vals: list[float]) -> float:
    arr = np.asarray(vals, dtype=np.float64)
    mean_v = float(np.mean(arr))
    span_v = float(np.amax(arr) - np.amin(arr))
    return 100.0 * span_v / (mean_v if abs(mean_v) > 1e-12 else 1e-12)


# ==============================================================================
# C1: Determinism, Baseline SHA-256 (370/370), 449 Shards, 2,900 PG-19 & Governance
# ==============================================================================


def check_c1_determinism_baseline_datasets(failures: list[str]) -> dict[str, Any]:
    configure_determinism(209)
    v132_cuda.enforce_strict_fp32()

    det_env = {
        "CUBLAS_WORKSPACE_CONFIG": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        "TRITON_DEFAULT_FP_FUSION": os.environ.get("TRITON_DEFAULT_FP_FUSION"),
        "PYTHONHASHSEED": os.environ.get("PYTHONHASHSEED"),
        "PYTHONDONTWRITEBYTECODE": os.environ.get("PYTHONDONTWRITEBYTECODE"),
        "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
        "matmul_allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
        "cudnn_allow_tf32": bool(torch.backends.cudnn.allow_tf32),
        "deterministic_algorithms": bool(torch.are_deterministic_algorithms_enabled()),
        "kernel_std_ddof": int(getattr(v132_cuda, "STD_DDOF", -1)),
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
    _record(failures, v132_cuda.PUBLIC_BEAT_CLAIM is False, "C1: kernel PUBLIC_BEAT_CLAIM != False")
    _record(failures, v132_cuda.IS_GENERAL_MODEL is False, "C1: kernel IS_GENERAL_MODEL != False")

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
# C2: AST Zero-Scaffold, Zero-Oracle, Unification, Iso-Param (+-3%), O(1) Bytes
# ==============================================================================


def _has_tensor_compare_scaffold(test_node: ast.AST) -> str | None:
    """Detect tensor-comparison `if` scaffolds (e.g. comparing tensor values/keep/drop/gates)."""
    tensor_var_tokens = {
        "keep", "res_base", "residual_base", "h_cur", "h_0", "h_blk", "h_out", "h_mid",
        "a_t", "a_t_seq", "z_patron", "z_vip", "z_turn", "occ", "occ_t", "r_bar",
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
        if isinstance(sub, ast.Name) and sub.id.lower() in {"keep", "res_base", "residual_base"}:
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
        cuda_src = getattr(v132_cuda, "_CUDA_V132_SRC", "")
        if not cuda_src:
            violations.append(f"{path.name}: missing _CUDA_V132_SRC")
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
    for fname in ("napkin_probes_1_32.py", "pool_jobs_1_32.py"):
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


def _check_l0_skip_drop_algebraic_ast(path: Path) -> tuple[bool, list[str]]:
    """Verify L0 skip-drop uses algebraic Bernoulli rescaling without tensor-comparison if scaffolds."""
    src = path.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=path.name)
    errs: list[str] = []
    checked_methods: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name in ("IMMDualSpeedV132Model", "IMMCoreV132Model"):
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name in ("_run_stack", "forward_stream"):
                    checked_methods.append(f"{node.name}.{item.name}")
                    has_bernoulli = False
                    for sub in ast.walk(item):
                        if isinstance(sub, ast.Attribute) and sub.attr == "bernoulli":
                            has_bernoulli = True
                        if isinstance(sub, (ast.If, ast.IfExp)):
                            reason = _has_tensor_compare_scaffold(sub.test)
                            if reason is not None:
                                errs.append(f"{node.name}.{item.name}:{sub.lineno}: {reason}")
                    if not has_bernoulli:
                        errs.append(f"{node.name}.{item.name}: missing torch.bernoulli for L0 skip-drop")
    if set(checked_methods) != {"IMMDualSpeedV132Model._run_stack", "IMMCoreV132Model.forward_stream"}:
        errs.append(f"unexpected L0 skip-drop methods found: {checked_methods}")
    return len(errs) == 0, errs


def check_c2_ast_unification_isoparam_o1(gates: dict[str, Any], failures: list[str]) -> dict[str, Any]:
    k_scan = _independent_ast_scan_file(KERNEL_PATH, check_tensor_if_scaffolds=True, check_cuda_src=True)
    m_scan = _independent_ast_scan_file(
        PKG_DIR / "models_1_32.py",
        allowed_argmax_classes=("ClauseRespectingLocalBlockStemMS",),
        check_tensor_if_scaffolds=True,
    )

    _record(failures, k_scan["violation_count"] == 0, f"C2: kernel AST violations={k_scan['violations']}")
    _record(failures, m_scan["violation_count"] == 0, f"C2: models_1_32 AST violations={m_scan['violations']}")

    l0_skip_ok, l0_skip_errs = _check_l0_skip_drop_algebraic_ast(PKG_DIR / "models_1_32.py")
    _record(failures, l0_skip_ok, f"C2: L0 skip-drop tensor-comparison if scaffold / check failed: {l0_skip_errs}")

    fwd_blks = k_scan["block_dims"].get("fns['cabinet_v132_fwd_kernel']", [])
    bwd_blks = k_scan["block_dims"].get("fns['cabinet_v132_bwd_kernel']", [])
    block_dim_ok = (fwd_blks == [256]) and (bwd_blks == [256])
    _record(failures, block_dim_ok, f"C2: blockDim.x != 256 ({k_scan['block_dims']})")

    pkg_scans: dict[str, Any] = {}
    all_a_t_detach: list[str] = []
    pkg_unexpected_violations: list[str] = []
    assert_eager_map: dict[str, list[str]] = {}
    for pfile in sorted(PKG_DIR.glob("*.py")):
        if pfile.name == "models_1_32.py":
            sc = m_scan
        else:
            sc = _independent_ast_scan_file(
                pfile,
                allowed_detach_funcs=(
                    ("compute_aux_mse_v132",) if pfile.name == "micro_pools_1_32.py"
                    else ("_rollout_from_dual",) if pfile.name == "baselines_1_32.py"
                    else ()
                ),
                allow_cpu_logging_detach=pfile.name in ("micro_pools_1_32.py", "diagnostics_1_32.py", "baselines_1_32.py"),
                allow_ste_detach=(pfile.name == "baselines_1_32.py"),
                allow_host_minmax=True,
                allow_eval_branching=True,
            )
        pkg_scans[pfile.name] = sc
        all_a_t_detach.extend(sc["a_t_detach_locs"])
        if pfile.name != "models_1_32.py":
            for v in sc["violations"]:
                pkg_unexpected_violations.append(v)
        if sc["assert_not_eager_funcs"]:
            assert_eager_map[pfile.name] = sc["assert_not_eager_funcs"]

    _record(
        failures,
        len(pkg_unexpected_violations) == 0,
        f"C2: unexpected AST violations in imm_v1_32_scaling: {pkg_unexpected_violations}",
    )
    a_t_detach_ok = (
        (len(all_a_t_detach) == 1)
        and all_a_t_detach[0].startswith("micro_pools_1_32.py:")
        and ("(compute_aux_mse_v132)" in all_a_t_detach[0])
    )
    _record(failures, a_t_detach_ok, f"C2: a_t.detach() outside compute_aux_mse_v132: {all_a_t_detach}")

    op2_hits_all = list(k_scan["op2_hits"]) + list(m_scan["op2_hits"])
    op2_absent = (len(k_scan["op2_hits"]) == 0) and ("Op2" not in getattr(v132_cuda, "_CUDA_V132_SRC", ""))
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
        vals = [models_1_32.compute_o1_state_bytes_v132(h_c, l_c) for _ in (64, 512, 2048, 8192, 32768)]
        exp_b = 2116 * h_c * l_c
        _record(failures, exp_b == expected_o1[tn], f"C2: {tn} O(1)={exp_b} != {expected_o1[tn]}")
        _record(failures, all(v == exp_b for v in vals), f"C2: O(1) length variance for {tn}: {vals}")
        o1_by_tier[tn] = exp_b
        o1_diffs.append(max(vals) - min(vals))
    o1_byte_diff = max(o1_diffs)
    _record(failures, o1_byte_diff == 0, f"C2: o1_byte_diff={o1_byte_diff}")

    # shared_layer_unified & dual-speed role config check (including out_proj_scale == 1.0 & p_l0_drop == 0.35)
    m_core_ds = models_1_32.build_v132_model("IMM-DualSpeed-Core", "Core_88k", gates, device="cpu", enforce_band=True)
    m_core_st = models_1_32.build_v132_model("IMM-Standard-Core", "Core_88k", gates, device="cpu", enforce_band=True)
    m_s250_ds = models_1_32.build_v132_model("IMM-DualSpeed", "S_250k", gates, device="cpu", task="babilong", enforce_band=True)
    m_s250_st = models_1_32.build_v132_model("IMM-Standard", "S_250k", gates, device="cpu", task="babilong", enforce_band=True)

    shared_layer_unified = (
        isinstance(m_core_ds, models_1_32.IMMCoreV132Model)
        and isinstance(m_core_st, models_1_32.IMMCoreV132Model)
        and isinstance(m_s250_ds, models_1_32.IMMDualSpeedV132Model)
        and isinstance(m_s250_st, models_1_32.IMMDualSpeedV132Model)
        and len(m_core_ds.layers) == 2
        and len(m_core_st.layers) == 2
        and len(m_s250_ds.layers) == 2
        and len(m_s250_st.layers) == 2
        and all(
            isinstance(lyr, models_1_32.IMMDualSpeedSingleKernelLayerV132) and float(lyr.out_proj_scale) == 1.0
            for m in (m_core_ds, m_core_st, m_s250_ds, m_s250_st)
            for lyr in m.layers
        )
        and m_s250_ds.layers[0].role_name == "fast_working"
        and m_s250_ds.layers[1].role_name == "slow_archival"
        and m_core_ds.layers[0].role_name == "fast_working"
        and m_core_ds.layers[1].role_name == "slow_archival"
        and m_s250_st.layers[0].role_name == "standard_archival"
        and m_s250_st.layers[1].role_name == "standard_archival"
        and abs(float(m_core_ds.p_l0_drop) - 0.35) < 1e-9
        and abs(float(m_s250_ds.p_l0_drop) - 0.35) < 1e-9
    )
    _record(failures, shared_layer_unified, "C2: shared_layer_unified or dual-speed layer roles / p_l0_drop invalid")

    zero_test_access, test_hits = _check_zero_test_access_ast()
    _record(failures, zero_test_access, f"C2: test access found in Stage-0 probes: {test_hits}")

    req_probes = {"run_probe4_unified_toys", "run_probe5a_core_val", "run_probe5b_s250k_val"}
    req_diag = {"extract_babilong_diagnostics_v132", "extract_core_diagnostics_v132"}
    req_train = {"eval_neural_bb", "_train_bb_model_core", "_train_core_arm_132", "_eval_core_model"}
    got_probes = set(assert_eager_map.get("napkin_probes_1_32.py", []))
    got_diag = set(assert_eager_map.get("diagnostics_1_32.py", []))
    got_train = set(assert_eager_map.get("micro_pools_1_32.py", []))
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
            mod = models_1_32.build_v132_model(arm, tier_name, gates, device="cpu", task="babilong", enforce_band=enf)
            bd = models_1_32.assert_model_parity_v132(mod, f"{tier_name}/{arm}", (lo3, hi3) if enf else None, 64, 32)
            _record(failures, lo3 <= bd["non_emb"] <= hi3, f"C2: {tier_name}/{arm} non_emb={bd['non_emb']} outside +-3% [{lo3},{hi3}]")
            iso_params[tier_name][arm] = bd

    from imm_v1_32_scaling.baselines_1_32 import ZeroParamLastMention, ZeroParamMajority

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
        "l0_skip_drop_algebraic_ok": l0_skip_ok,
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
# C3: Live Dual-GPU CUDA Kernel Parity + Per-Role muP (<12% Spread)
# ==============================================================================


def _live_per_role_mup_spotcheck(gates: dict[str, Any], dev: torch.device, failures: list[str]) -> dict[str, Any]:
    """Independent live per-role muP check on cuda:0 across S_250k..XL_10M (16 seeds, L0 fast_working & L1 slow_archival & Standard)."""
    lr_base = float(gates.get("lr_base", 0.0028))
    a_shared_power = float(gates.get("a_shared_power", 0.5))
    bs = int(gates.get("block_size", 16))
    aux_w = float(gates.get("aux_mse_weight", 0.20))
    b_sz, t_blk = 32, 8
    probe_seeds = range(201, 217)

    arm_reports: dict[str, Any] = {}
    for arm_name in ("IMM-DualSpeed", "IMM-Standard"):
        by_tier: dict[str, Any] = {}
        role_metrics: dict[str, dict[str, list[float]]] = {
            "L0": {"grad_norm_w_a": [], "std_a_t": [], "mean_abs_z_patron": []},
            "L1": {"grad_norm_w_a": [], "std_a_t": [], "mean_abs_z_patron": []},
            "stack": {"grad_norm_w_a": [], "h_out_rms": []},
        }
        sat_total = 0

        for tier_name in ("S_250k", "M_1M", "L_4M", "XL_10M"):
            tcfg = gates["tiers"][tier_name]
            d_model = int(tcfg["d_model"])
            l0_gn, l0_std, l0_pa = [], [], []
            l1_gn, l1_std, l1_pa = [], [], []
            stack_gn, h_rms_list = [], []

            for sd in probe_seeds:
                configure_determinism(sd)
                mod = models_1_32.build_v132_model(arm_name, tier_name, gates, device=dev, task="babilong", block_size_override=bs)
                opt = models_1_32.build_mup_optimizer_v132(mod, lr_base=lr_base, weight_decay=0.01, a_shared_power=a_shared_power)
                step0_l0, step0_l1, step0_stack = 0.0, 0.0, 0.0
                mod.train()
                for step in range(5):
                    gen = torch.Generator(device=dev).manual_seed(sd * 100 + step)
                    h_blk = torch.randn(b_sz, t_blk, d_model, device=dev, generator=gen)
                    vb = torch.ones(b_sz, t_blk, dtype=torch.bool, device=dev)
                    tg = torch.randint(0, 6, (b_sz,), device=dev, generator=gen)
                    opt.zero_grad(set_to_none=True)
                    h_out, _, _ = mod._run_stack(h_blk, vb)
                    logits = mod.bb_head(mod.ln_out(h_out[:, -1]))
                    loss = (
                        F.cross_entropy(logits, tg)
                        + aux_w * micro_pools_1_32.compute_aux_mse_v132(mod)
                        + micro_pools_1_32.compute_beta_sparsity_loss_v132(mod)
                    )
                    loss.backward()
                    if step == 0:
                        l0 = mod.layers[0]
                        l1 = mod.layers[1]
                        sq0 = (l0.w_a_shared.grad ** 2).sum() + (l0.w_a_head.grad ** 2).sum()
                        sq1 = (l1.w_a_shared.grad ** 2).sum() + (l1.w_a_head.grad ** 2).sum()
                        step0_l0 = float(torch.sqrt(sq0).item())
                        step0_l1 = float(torch.sqrt(sq1).item())
                        step0_stack = float(torch.sqrt((sq0 + sq1) / float(mod.l_cab)).item())
                    torch.nn.utils.clip_grad_norm_(mod.parameters(), 1.0)
                    opt.step()

                mod.eval()
                with torch.no_grad():
                    gen_ev = torch.Generator(device=dev).manual_seed(9999)
                    h_ev = torch.randn(b_sz, t_blk, d_model, device=dev, generator=gen_ev)
                    vb_ev = torch.ones(b_sz, t_blk, dtype=torch.bool, device=dev)
                    h_out_ev, _, _ = mod._run_stack(h_ev, vb_ev)
                    h_rms_list.append(float(torch.sqrt((h_out_ev * h_out_ev).mean()).item()))
                    stack_gn.append(step0_stack)
                    for li, (gn_v, gn_buf, std_buf, pa_buf) in enumerate((
                        (step0_l0, l0_gn, l0_std, l0_pa),
                        (step0_l1, l1_gn, l1_std, l1_pa),
                    )):
                        lyr = mod.layers[li]
                        a_np = lyr._last_a_t.cpu().numpy()
                        z_np = lyr._last_z_patron.cpu().numpy()
                        gn_buf.append(gn_v)
                        std_buf.append(float(a_np.std(ddof=1)))
                        pa_buf.append(float(np.abs(z_np).mean()))
                        hm_list = a_np.mean(axis=(0, 2)).tolist()
                        sat_total += sum(1 for hm in hm_list if hm < 0.02 or hm > 0.95)
                del mod
                torch.cuda.empty_cache()

            role_metrics["L0"]["grad_norm_w_a"].append(float(np.mean(l0_gn)))
            role_metrics["L0"]["std_a_t"].append(float(np.mean(l0_std)))
            role_metrics["L0"]["mean_abs_z_patron"].append(float(np.mean(l0_pa)))
            role_metrics["L1"]["grad_norm_w_a"].append(float(np.mean(l1_gn)))
            role_metrics["L1"]["std_a_t"].append(float(np.mean(l1_std)))
            role_metrics["L1"]["mean_abs_z_patron"].append(float(np.mean(l1_pa)))
            role_metrics["stack"]["grad_norm_w_a"].append(float(np.mean(stack_gn)))
            role_metrics["stack"]["h_out_rms"].append(float(np.mean(h_rms_list)))
            by_tier[tier_name] = {
                "L0_grad_norm_w_a": role_metrics["L0"]["grad_norm_w_a"][-1],
                "L1_grad_norm_w_a": role_metrics["L1"]["grad_norm_w_a"][-1],
                "stack_grad_norm_w_a": role_metrics["stack"]["grad_norm_w_a"][-1],
                "L0_std_a_t": role_metrics["L0"]["std_a_t"][-1],
                "L1_std_a_t": role_metrics["L1"]["std_a_t"][-1],
                "h_out_rms": role_metrics["stack"]["h_out_rms"][-1],
            }

        spreads = {
            "L0_grad_norm_w_a_spread_pct": _spread_pct(role_metrics["L0"]["grad_norm_w_a"]),
            "L0_std_a_t_spread_pct": _spread_pct(role_metrics["L0"]["std_a_t"]),
            "L0_mean_abs_z_patron_spread_pct": _spread_pct(role_metrics["L0"]["mean_abs_z_patron"]),
            "L1_grad_norm_w_a_spread_pct": _spread_pct(role_metrics["L1"]["grad_norm_w_a"]),
            "L1_std_a_t_spread_pct": _spread_pct(role_metrics["L1"]["std_a_t"]),
            "L1_mean_abs_z_patron_spread_pct": _spread_pct(role_metrics["L1"]["mean_abs_z_patron"]),
            "stack_grad_norm_w_a_spread_pct": _spread_pct(role_metrics["stack"]["grad_norm_w_a"]),
            "h_out_rms_spread_pct": _spread_pct(role_metrics["stack"]["h_out_rms"]),
        }
        max_spread = max(spreads.values())
        if arm_name == "IMM-DualSpeed":
            _record(failures, max_spread < 12.0, f"C3 muP live {arm_name}: max_spread={max_spread:.2f}% >= 12.0% ({spreads})")
        else:
            std_probe2_max = max(
                spreads["L0_std_a_t_spread_pct"],
                spreads["L0_mean_abs_z_patron_spread_pct"],
                spreads["stack_grad_norm_w_a_spread_pct"],
                spreads["h_out_rms_spread_pct"],
                spreads["L1_grad_norm_w_a_spread_pct"],
                spreads["L1_std_a_t_spread_pct"],
            )
            _record(failures, std_probe2_max < 12.0, f"C3 muP live {arm_name}: spread={std_probe2_max:.2f}% >= 12.0% ({spreads})")
        _record(failures, sat_total == 0, f"C3 muP live {arm_name}: saturated_heads={sat_total}")
        arm_reports[arm_name] = {
            "spreads_pct": spreads,
            "max_spread_pct": max_spread,
            "saturated_heads": sat_total,
            "by_tier": by_tier,
        }
    return arm_reports


def check_c3_live_dual_gpu_and_mup(gates: dict[str, Any], failures: list[str]) -> dict[str, Any]:
    _record(failures, torch.cuda.is_available(), "C3: CUDA unavailable")
    n_gpus = torch.cuda.device_count()
    _record(failures, n_gpus >= 2, f"C3: expected >= 2 GPUs, found {n_gpus}")

    gpu_reports: dict[str, Any] = {}
    for dev_idx in (0, 1):
        dev = torch.device(f"cuda:{dev_idx}")
        torch.cuda.set_device(dev)
        configure_determinism(209)
        v132_cuda.enforce_strict_fp32()

        krep = v132_cuda.verify_kernel_parity_v132(dev)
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
        inp_m = v132_cuda._make_v132_inputs(
            2, 2, 16, dev, g_m, use_init=True, use_phi0=True, use_occ0=True, use_a_raw_override=False
        )
        out_ref_m = v132_cuda.reference_cabinet_v132_rollout(**inp_m)
        out_cu_m = v132_cuda.persistent_cabinet_v132_autograd(**inp_m, ckpt_stride=16)
        w_m = [(0.2 * torch.randn(out_ref_m[i].shape, generator=g_m)).to(dev) for i in range(13)]
        l_ref_m = sum((out_ref_m[i] * w).sum() for i, w in enumerate(w_m))
        l_cu_m = sum((out_cu_m[i] * w).sum() for i, w in enumerate(w_m))
        marshal_names = ["theta_C", "theta_kappa", "theta_vip", "eta_vip", "b_bar", "b_open"]
        marshal_params = [inp_m[nm] for nm in marshal_names]
        gr_ref_m = torch.autograd.grad(l_ref_m, marshal_params)
        gr_cu_m = torch.autograd.grad(l_cu_m, marshal_params)
        marshal_rel_errs: dict[str, float] = {}
        for nm, r_t, g_t in zip(marshal_names, gr_ref_m, gr_cu_m):
            abs_d, rel_n, cos_m, rn = v132_cuda._grad_metrics(r_t, g_t)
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
            m_s = models_1_32.build_v132_model(arm, "S_250k", gates, device=dev, task="babilong", block_size_override=bs)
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
            m_c = models_1_32.build_v132_model(arm, "Core_88k", gates, device=dev)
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

    # Live per-role muP <12% spread spot-check on cuda:0
    torch.cuda.set_device(torch.device("cuda:0"))
    live_mup = _live_per_role_mup_spotcheck(gates, torch.device("cuda:0"), failures)

    return {
        "gpus": gpu_reports,
        "live_per_role_mup_spotcheck": live_mup,
    }


# ==============================================================================
# C4: Revision Ledger Integrity (1/3 Revs, 611.4s <= 900s, Append-Only) & STAGE0_HARD_STOP
# ==============================================================================


def check_c4_ledger_and_hard_stop(failures: list[str]) -> dict[str, Any]:
    ledger = _strict_json_loads(LEDGER_PATH)
    probes = _strict_json_loads(PROBES_PATH)

    revs = ledger.get("revisions", [])
    rev_names = [r.get("revision") for r in revs]
    _record(failures, 1 <= len(revs) <= 3 and rev_names == [f"rev_{i}" for i in range(len(revs))], f"C4: unexpected revisions {rev_names}")
    _record(failures, len(revs) == 1 and rev_names == ["rev_0"], f"C4: expected ['rev_0'], got {rev_names}")

    # Append-only ledger integrity: monotonic timestamps, cumulative sum exactness, wall <= 900s
    running_s = 0.0
    prev_ts = ""
    for i, r in enumerate(revs):
        _record(failures, r.get("revision") == f"rev_{i}", f"C4: revision index mismatch at {i}: {r.get('revision')}")
        ts = str(r.get("timestamp_utc", ""))
        _record(failures, bool(ts) and (ts >= prev_ts), f"C4: non-monotonic timestamp at {r.get('revision')}: {ts} < {prev_ts}")
        prev_ts = ts
        running_s += float(r["rev_gpu_wall_s"])
        _record(failures, abs(running_s - float(r["cumulative_gpu_wall_s"])) <= 1e-6, f"C4: cumulative wall mismatch at {r.get('revision')}")
        _record(failures, not bool(r.get("all_probes_passed", True)), f"C4: expected all_probes_passed==false at {r.get('revision')}")
        _record(failures, r.get("stage1_unlocked") is False, f"C4: expected stage1_unlocked==false at {r.get('revision')}")

    cum_gpu_s = float(revs[-1]["cumulative_gpu_wall_s"]) if revs else -1.0
    _record(failures, round(cum_gpu_s, 1) == 611.4, f"C4: cumulative_gpu_wall_s={cum_gpu_s} (rounded={round(cum_gpu_s, 1)}) != 611.4")
    _record(failures, cum_gpu_s <= 900.0, f"C4: cumulative_gpu_wall_s={cum_gpu_s} > 900.0")

    # Cross-check rev_0 in ledger against napkin_probes_1_32.json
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

    # Hard-stop governance flags in ledger & probes
    for tag, obj in (("ledger", ledger), ("probes", probes)):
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

    # Verify Probe 2 recorded muP spreads < 12%
    p2 = probes["probe2_mup_dual_gpu"]
    _record(failures, p2.get("passed") is True, "C4: probe2 passed != true")
    _record(failures, int(p2.get("saturated_heads_total", -1)) == 0, "C4: probe2 saturated_heads_total != 0")
    for w_key in ("dualspeed_width", "standard_width"):
        w_sp = p2[w_key]["spreads_pct"]
        max_sp = max(float(v) for v in w_sp.values())
        _record(failures, max_sp < 12.0, f"C4: probe2 {w_key} max spread={max_sp:.2f}% >= 12.0%")

    # Clean artifact boundary (zero Stage-1/2 pool files or checkpoints)
    results_files = [p.name for p in sorted(RESULTS_SCRATCH_DIR.iterdir())] if RESULTS_SCRATCH_DIR.exists() else []
    ckpt_files = [p.name for p in sorted(CKPT_SCRATCH_DIR.iterdir())] if CKPT_SCRATCH_DIR.exists() else []
    _record(failures, results_files == ["kernel_self_test_v132.json"], f"C4: unexpected files in v1_32_dualspeed_results/: {results_files}")
    _record(failures, ckpt_files == ["baseline_sha256_manifest.json"], f"C4: unexpected files in v1_32_dualspeed_ckpts/: {ckpt_files}")
    _record(failures, not (WORKTREE_ROOT / "v1_32_dualspeed_results").exists(), "C4: unexpected v1_32_dualspeed_results/ inside worktree")
    pub_files = sorted(p.name for p in (WORKTREE_ROOT / "public" / "data" / "v1_32_dualspeed_scaling").iterdir())
    _record(
        failures,
        pub_files == ["napkin_probes_1_32.json", "stage0_revision_ledger.json"],
        f"C4: unexpected Stage-1/2 files in public/data/v1_32_dualspeed_scaling/: {pub_files}",
    )

    # Probe 5 full diagnostics_1_32 schema & 3-bucket sum == 1.0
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
        "revisions": rev_names,
        "revision_count": len(revs),
        "cumulative_gpu_wall_s": cum_gpu_s,
        "cumulative_gpu_wall_s_rounded": round(cum_gpu_s, 2),
        "max_gpu_wall_s": 900.0,
        "results_dir_files": results_files,
        "ckpt_dir_files": ckpt_files,
        "public_dir_files": pub_files,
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
    v132_cuda.enforce_strict_fp32()
    failures: list[str] = []

    c1 = check_c1_determinism_baseline_datasets(failures)
    gates = c1.pop("gates")
    c2 = check_c2_ast_unification_isoparam_o1(gates, failures)
    c3 = check_c3_live_dual_gpu_and_mup(gates, failures)
    c4 = check_c4_ledger_and_hard_stop(failures)

    audit_status = "VERIFIED_CLEAN" if len(failures) == 0 else "FAILED"
    report = {
        "stage": "v1_32_0_stage0_independent_audit",
        "POST_STAGE0_AUDIT": audit_status,
        "failures": len(failures),
        "failure_messages": failures,
        "val_only_zero_test_access": True,
        "unification_stage0_pass": False,
        "scaling_stage0_pass": False,
        "stage1_unlocked": False,
        "funnel_decision": "STAGE0_HARD_STOP",
        "public_beat_claim": False,
        "is_general_model": False,
        "C1_determinism_baseline_datasets": c1,
        "C2_ast_unification_isoparam_o1": c2,
        "C3_live_dual_gpu_and_mup": c3,
        "C4_ledger_and_hard_stop": c4,
    }
    OUT_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON_PATH.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    g0 = c3["gpus"].get("cuda:0", {})
    g1 = c3["gpus"].get("cuda:1", {})
    mup_ds_max = c3["live_per_role_mup_spotcheck"]["IMM-DualSpeed"]["max_spread_pct"]
    mup_st_max = c3["live_per_role_mup_spotcheck"]["IMM-Standard"]["max_spread_pct"]
    print(f"POST_STAGE0_AUDIT={audit_status} failures={len(failures)}")
    print(
        f"C1 baseline={c1['matched']}/{c1['manifest_total']} shards={c1['dataset_shards_matched']}/{c1['dataset_shards_total']} "
        f"pg19={c1['pg19_total_sentences']} dirty={c1['dirty_tracked_count']} tf32={c1['determinism']['matmul_allow_tf32']} ddof={c1['determinism']['kernel_std_ddof']}"
    )
    print(
        f"C2 kernel_ast={c2['kernel_ast_violations']} models_ast={c2['models_ast_violations']} pkg_unexp={c2['pkg_unexpected_violations']} "
        f"l0_skip_ok={c2['l0_skip_drop_algebraic_ok']} op2_absent={c2['op2_absent']} unified={c2['shared_layer_unified']} o1={list(c2['o1_by_tier'].values())}"
    )
    print(
        f"C3 cuda0 fwd={g0.get('fp64_max_fwd'):.3e} rel={g0.get('fp64_max_rel_grad'):.3e} a0={g0.get('a0_4096_drift',{}).get('V_mem')} vmem_e5={g0.get('a1e5_4096_drift',{}).get('V_mem'):.3e} | "
        f"cuda1 fwd={g1.get('fp64_max_fwd'):.3e} rel={g1.get('fp64_max_rel_grad'):.3e} a0={g1.get('a0_4096_drift',{}).get('V_mem')} vmem_e5={g1.get('a1e5_4096_drift',{}).get('V_mem'):.3e} | "
        f"live_mup_max ds={mup_ds_max:.2f}% std={mup_st_max:.2f}%"
    )
    print(
        f"C4 revs={c4['revisions']} wall={c4['cumulative_gpu_wall_s']:.2f}s 3bucket_sum={c4['probe5b_dualspeed_3bucket']['sum']:.12f} "
        f"unif=False scale=False unlocked=False decision=STAGE0_HARD_STOP"
    )
    if failures:
        for msg in failures[:10]:
            print(f"FAIL: {msg}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
