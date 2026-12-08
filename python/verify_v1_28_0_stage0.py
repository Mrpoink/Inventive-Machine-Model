"""Independent Stage-0 Audit (v1.28:0) for IMM Serial KV->J2 Single-Kernel."""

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
import pathlib
import subprocess
import sys
import time
from typing import Any

import torch

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.use_deterministic_algorithms(True)

WORKTREE = pathlib.Path("/home/mrpoink/Projects/CPA/.worktrees/v1.28-serial-kv-j2-single-kernel")
PYTHON_DIR = WORKTREE / "python"
if str(PYTHON_DIR) not in sys.path:
    sys.path.insert(0, str(PYTHON_DIR))

MANIFEST_PATH = pathlib.Path(
    "/home/mrpoink/.gemini/antigravity/brain/4dfdd19d-fbe5-4503-9000-7d47ba03e10d/scratch/v1_28_serial_ckpts/baseline_sha256_manifest.json"
)
RESULTS_DIR = pathlib.Path(
    "/home/mrpoink/.gemini/antigravity/brain/4dfdd19d-fbe5-4503-9000-7d47ba03e10d/scratch/v1_28_serial_results"
)
CKPTS_DIR = pathlib.Path(
    "/home/mrpoink/.gemini/antigravity/brain/4dfdd19d-fbe5-4503-9000-7d47ba03e10d/scratch/v1_28_serial_ckpts"
)
GATES_PATH = WORKTREE / "python/imm_v1_28_serial/gates.json"
LEDGER_PATH = WORKTREE / "public/data/v1_28_serial_kernel/stage0_revision_ledger.json"
PROBES_PATH = WORKTREE / "public/data/v1_28_serial_kernel/napkin_probes_1_28.json"
OUT_JSON_PATH = WORKTREE / "public/data/verify_v1_28_0_stage0.json"

from imm_kernels.persistent_cabinet_v128_cuda import (
    _CUDA_V128_SRC,
    check_ast_zero_scaffold_v128,
    compute_o1_state_bytes_v128,
    enforce_strict_fp32,
    verify_kernel_parity_v128,
)
from imm_v1_28_serial.models_1_28 import (
    IMMCoreV128Model,
    IMMSerialSingleKernelLayerV128,
    IMMSerialV128Model,
    assert_model_parity_v128,
    build_v128_model,
    check_ast_zero_scaffold_v128_models,
)


def _sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _check_all_finite(obj: Any, prefix: str = "") -> list[str]:
    bad: list[str] = []
    if isinstance(obj, float):
        if not math.isfinite(obj):
            bad.append(f"{prefix}: non-finite float {obj!r}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            bad.extend(_check_all_finite(v, f"{prefix}.{k}" if prefix else str(k)))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            bad.extend(_check_all_finite(v, f"{prefix}[{i}]"))
    return bad


def _verify_c1_baseline_and_governance(failures: list[str]) -> dict[str, Any]:
    c1: dict[str, Any] = {}

    if not MANIFEST_PATH.exists():
        failures.append(f"C1: Missing manifest {MANIFEST_PATH}")
        c1["manifest_exists"] = False
        return c1

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    entries = list(manifest.get("files", []))
    matches = 0
    mismatches: list[str] = []
    missing: list[str] = []
    for entry in entries:
        fp = pathlib.Path(entry["path"])
        if not fp.exists():
            missing.append(str(fp))
            continue
        sz = fp.stat().st_size
        digest = _sha256_file(fp)
        if sz == int(entry["bytes"]) and digest == str(entry["sha256"]):
            matches += 1
        else:
            mismatches.append(f"{fp}: expected ({entry['bytes']}, {entry['sha256']}), got ({sz}, {digest})")

    if len(entries) != 370 or matches != 370 or mismatches or missing:
        failures.append(
            f"C1: Baseline manifest mismatch total={len(entries)} matches={matches} "
            f"mismatches={len(mismatches)} missing={len(missing)}"
        )

    c1["baseline_manifest"] = {
        "path": str(MANIFEST_PATH),
        "total": len(entries),
        "matches": matches,
        "mismatches": len(mismatches),
        "missing": len(missing),
        "mismatch_samples": mismatches[:5],
        "missing_samples": missing[:5],
    }

    gs = subprocess.run(
        ["git", "status", "--porcelain"],
        cwd=str(WORKTREE),
        capture_output=True,
        text=True,
        check=True,
    )
    dirty_tracked = [ln for ln in gs.stdout.splitlines() if ln.strip() and not ln.startswith("??")]
    gd = subprocess.run(
        ["git", "diff", "--name-only"],
        cwd=str(WORKTREE),
        capture_output=True,
        text=True,
        check=True,
    )
    diff_files = [ln for ln in gd.stdout.splitlines() if ln.strip()]
    if dirty_tracked or diff_files:
        failures.append(f"C1: Dirty tracked baseline files detected: {dirty_tracked} / {diff_files}")
    c1["git_tracked_clean"] = {
        "dirty_tracked_count": len(dirty_tracked),
        "dirty_tracked": dirty_tracked,
        "diff_files": diff_files,
    }

    gates = json.loads(GATES_PATH.read_text(encoding="utf-8"))
    nonfinite_gates = _check_all_finite(gates, "gates")
    if nonfinite_gates:
        failures.append(f"C1: Non-finite gates.json values: {nonfinite_gates[:5]}")
    _ = json.dumps(gates, allow_nan=False)

    gate_checks = {
        "public_beat_claim_is_false": gates.get("public_beat_claim") is False,
        "is_general_model_is_false": gates.get("is_general_model") is False,
        "pos_emb_zero": gates.get("pos_emb") == 0,
        "min_d_ff_ge_64": int(gates.get("min_d_ff", 0)) >= 64,
        "min_d_ff_kv_ge_32": int(gates.get("min_d_ff_kv", 0)) >= 32,
        "future_peek_max_le_1e5": float(gates.get("future_peek_max", 1.0)) <= 1e-5,
        "y_test_scramble_gap_exact_zero": float(gates.get("y_test_scramble_gap_exact", 1.0)) == 0.0,
        "repeat_diff_max_zero": float(gates.get("repeat_diff_max", 1.0)) == 0.0,
        "o1_byte_diff_exact_zero": int(gates.get("o1_byte_diff_exact", -1)) == 0,
        "promote_p_max_005": float(gates.get("promote_p_max", 0.0)) == 0.05,
    }
    tier_checks: dict[str, Any] = {}
    for tier in ("Core_88k", "S_250k", "M_1M", "L_4M", "XL_10M"):
        tcfg = gates["tiers"][tier]
        lo, hi = int(tcfg["band"][0]), int(tcfg["band"][1])
        tgt = int(tcfg["target"])
        ok_band = lo < tgt < hi and (hi - tgt) <= 0.031 * tgt and (tgt - lo) <= 0.031 * tgt
        tier_checks[tier] = {
            "target": tgt,
            "band": [lo, hi],
            "band_valid": ok_band,
            "d_model": int(tcfg["d_model"]),
            "H_cab": int(tcfg["H_cab"]),
            "L_cab": int(tcfg["L_cab"]),
        }
        if not ok_band:
            failures.append(f"C1: Invalid tier band for {tier}: {tcfg['band']}")

    for k, ok in gate_checks.items():
        if not ok:
            failures.append(f"C1: gates.json check failed: {k}")

    c1["gates_honesty"] = {
        "checks": gate_checks,
        "tiers": tier_checks,
        "nonfinite_count": len(nonfinite_gates),
    }
    return c1


def _independent_ast_scan() -> dict[str, Any]:
    pkg_dir = WORKTREE / "python/imm_v1_28_serial"
    kernel_path = WORKTREE / "python/imm_kernels/persistent_cabinet_v128_cuda.py"
    scan_paths = [kernel_path] + sorted(pkg_dir.glob("*.py"))

    common_forbidden_idents = {
        "tol", "logdet", "slogdet", "tr_exc", "occ_mask", "self_mask",
        "is_self", "s_maha", "alpha_q", "surprise", "re", "regex",
        "p_ring_drop", "Op2",
    }
    common_forbidden_attrs = {
        "clamp", "clamp_", "clamp_min", "clamp_min_", "clamp_max", "clamp_max_",
        "logdet", "slogdet", "masked_fill", "masked_fill_",
        "round", "floor", "ceil", "trunc",
    }
    common_forbidden_calls = {"min", "max", "round", "floor", "ceil", "trunc"}
    task_branch_tokens = ("core", "babilong", "statebench", "is_core", "is_bb")

    kernel_model_violations: list[str] = []
    non_model_helper_notes: list[str] = []
    package_unexpected_violations: list[str] = []
    block_dims: dict[str, list[int]] = {}
    assert_no_eager_fns: dict[str, bool] = {}
    test_split_access_hits: list[str] = []
    eager_true_training_hits: list[str] = []

    for fp in scan_paths:
        src = fp.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=fp.name)
        is_kernel_or_model = fp.name in ("persistent_cabinet_v128_cuda.py", "models_1_28.py")
        is_probe_or_diag_or_pool = fp.name in ("napkin_probes_1_28.py", "diagnostics_1_28.py", "micro_pools_1_28.py")

        stem_lines: set[int] = set()
        if fp.name == "models_1_28.py":
            for node in ast.walk(tree):
                if isinstance(node, ast.ClassDef) and node.name == "ClauseRespectingLocalBlockStemMS":
                    for ln_i in range(node.lineno, (node.end_lineno or node.lineno) + 1):
                        stem_lines.add(ln_i)

        # Allow-listed non-model helper lines (strictly verified below by function/purpose)
        # - baselines_1_28.py: IMMControlV123 STE/aux_mse & ZeroParamLastMention numpy conversion
        # - diagnostics_1_28.py: tensor/param detach for telemetry & metrics
        # - micro_pools_1_28.py: aux_mse target detach, cpu state_dict clone, numpy eval detach
        # - napkin_probes_1_28.py: max(p5a['wall_clock_s'], p5b['wall_clock_s']) in main() assemble
        for node in ast.walk(tree):
            ln = getattr(node, "lineno", 0)
            if isinstance(node, ast.Import):
                for a in node.names:
                    if a.name in ("re", "regex") or a.name.startswith(("re.", "regex.")):
                        msg = f"{fp.name}:{ln}: forbidden import {a.name}"
                        if is_kernel_or_model:
                            kernel_model_violations.append(msg)
                        else:
                            package_unexpected_violations.append(msg)
            elif isinstance(node, ast.ImportFrom):
                if node.module in ("re", "regex") or (node.module or "").startswith(("re.", "regex.")):
                    msg = f"{fp.name}:{ln}: forbidden from {node.module} import"
                    if is_kernel_or_model:
                        kernel_model_violations.append(msg)
                    else:
                        package_unexpected_violations.append(msg)
            elif isinstance(node, ast.Attribute):
                if node.attr in common_forbidden_attrs:
                    msg = f"{fp.name}:{ln}: forbidden .{node.attr}"
                    if is_kernel_or_model:
                        kernel_model_violations.append(msg)
                    else:
                        package_unexpected_violations.append(msg)
                if node.attr in ("detach", "detach_"):
                    if is_kernel_or_model:
                        kernel_model_violations.append(f"{fp.name}:{ln}: forbidden .{node.attr}")
                    elif fp.name in ("baselines_1_28.py", "diagnostics_1_28.py", "micro_pools_1_28.py"):
                        non_model_helper_notes.append(f"{fp.name}:{ln}: .{node.attr} (non-model helper/telemetry)")
                    else:
                        package_unexpected_violations.append(f"{fp.name}:{ln}: unexpected .{node.attr}")
                if is_kernel_or_model:
                    if node.attr == "argmax" and ln not in stem_lines:
                        kernel_model_violations.append(f"{fp.name}:{ln}: forbidden .argmax")
                    if "mask" in node.attr.lower():
                        kernel_model_violations.append(f"{fp.name}:{ln}: forbidden mask attr .{node.attr}")
            elif isinstance(node, ast.Name):
                if node.id in common_forbidden_idents:
                    msg = f"{fp.name}:{ln}: forbidden ident {node.id}"
                    if is_kernel_or_model:
                        kernel_model_violations.append(msg)
                    else:
                        package_unexpected_violations.append(msg)
                if node.id in common_forbidden_calls:
                    if is_kernel_or_model:
                        kernel_model_violations.append(f"{fp.name}:{ln}: forbidden builtin {node.id}")
                    elif fp.name == "napkin_probes_1_28.py" and node.id == "max" and ln == 1438:
                        non_model_helper_notes.append(f"{fp.name}:{ln}: max() wall_clock_s summary in main()")
                    else:
                        package_unexpected_violations.append(f"{fp.name}:{ln}: forbidden builtin {node.id}")
                if is_kernel_or_model and "mask" in node.id.lower():
                    kernel_model_violations.append(f"{fp.name}:{ln}: forbidden mask ident {node.id}")
            elif isinstance(node, ast.arg) and is_kernel_or_model and "mask" in node.arg.lower():
                kernel_model_violations.append(f"{fp.name}:{ln}: forbidden mask arg {node.arg}")
            elif isinstance(node, ast.If) and is_kernel_or_model:
                test_src = ast.unparse(node.test).lower()
                if any(tok in test_src for tok in task_branch_tokens):
                    kernel_model_violations.append(f"{fp.name}:{ln}: forbidden task branch {test_src}")
            elif (
                fp.name == "persistent_cabinet_v128_cuda.py"
                and isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "launch_kernel_raw"
                and len(node.args) >= 4
            ):
                fn_arg = ast.unparse(node.args[0])
                blk_arg = node.args[3]
                if isinstance(blk_arg, ast.Constant) and isinstance(blk_arg.value, int):
                    block_dims.setdefault(fn_arg, []).append(int(blk_arg.value))
                else:
                    kernel_model_violations.append(f"{fp.name}:{ln}: non-constant blockDim for {fn_arg}")

            if is_probe_or_diag_or_pool and isinstance(node, ast.Constant) and isinstance(node.value, str):
                if node.value in ("test", "test_1x", "test_4x", "test_16x"):
                    test_split_access_hits.append(f"{fp.name}:{ln}:{node.value!r}")

        target_fns_by_file = {
            "napkin_probes_1_28.py": ("run_probe4_unified_toys", "run_probe5a_core_val", "run_probe5b_s250k_val"),
            "diagnostics_1_28.py": ("extract_babilong_diagnostics_v128", "extract_core_diagnostics_v128"),
            "micro_pools_1_28.py": ("eval_neural_bb", "_train_bb_model_core", "_train_core_arm_128", "_eval_core_model"),
        }
        if fp.name in target_fns_by_file:
            for node in ast.walk(tree):
                if isinstance(node, ast.FunctionDef) and node.name in target_fns_by_file[fp.name]:
                    has_assert = False
                    for sub in ast.walk(node):
                        if isinstance(sub, ast.Assert):
                            s = ast.unparse(sub.test).replace(" ", "")
                            if s == "noteager_reference":
                                has_assert = True
                        if fp.name in ("napkin_probes_1_28.py", "diagnostics_1_28.py", "micro_pools_1_28.py") and isinstance(sub, ast.Call):
                            for kw in sub.keywords:
                                if kw.arg == "eager_reference" and isinstance(kw.value, ast.Constant) and kw.value.value is True:
                                    eager_true_training_hits.append(f"{fp.name}:{node.name}:{sub.lineno}")
                    assert_no_eager_fns[f"{fp.name}:{node.name}"] = has_assert

    cuda_banned = (
        "fmaxf", "fminf", "fmax(", "fmin(", "atomicAdd",
        "__expf", "__cosf", "__sinf", "__tanf", "__powf", "__fdividef", "__frsqrt_rn",
        "micro_ring", "Op2",
    )
    cuda_banned_hits = [tok for tok in cuda_banned if tok in _CUDA_V128_SRC]
    for tok in cuda_banned_hits:
        kernel_model_violations.append(f"cuda_src: forbidden token {tok}")

    fwd_blks = block_dims.get("fns['cabinet_v128_fwd_kernel']", [])
    bwd_blks = block_dims.get("fns['cabinet_v128_bwd_kernel']", [])
    block_dim_ok = fwd_blks == [256] and bwd_blks == [256]
    if not block_dim_ok:
        kernel_model_violations.append(f"blockDim mismatch: {block_dims}")

    return {
        "scanned_files": [p.name for p in scan_paths],
        "kernel_model_violations": kernel_model_violations,
        "kernel_model_violation_count": len(kernel_model_violations),
        "package_unexpected_violations": package_unexpected_violations,
        "package_unexpected_violation_count": len(package_unexpected_violations),
        "non_model_helper_notes": non_model_helper_notes,
        "cuda_banned_hits": cuda_banned_hits,
        "block_dims": block_dims,
        "block_dim_256_ok": block_dim_ok,
        "test_split_access_hits": test_split_access_hits,
        "zero_test_access": len(test_split_access_hits) == 0,
        "assert_no_eager_fns": assert_no_eager_fns,
        "eager_true_training_hits": eager_true_training_hits,
        "zero_eager_training": (
            len(assert_no_eager_fns) == 9
            and all(assert_no_eager_fns.values())
            and len(eager_true_training_hits) == 0
        ),
    }


def _verify_c2_ast_and_unification(failures: list[str]) -> dict[str, Any]:
    c2: dict[str, Any] = {}
    ast_scan = _independent_ast_scan()
    ast_kernel_builtin = check_ast_zero_scaffold_v128()
    ast_models_builtin = check_ast_zero_scaffold_v128_models()

    if ast_scan["kernel_model_violation_count"] != 0:
        failures.append(
            f"C2: Independent AST scan (kernel+models) found {ast_scan['kernel_model_violation_count']} "
            f"violations: {ast_scan['kernel_model_violations']}"
        )
    if ast_scan["package_unexpected_violation_count"] != 0:
        failures.append(
            f"C2: Package AST scan found {ast_scan['package_unexpected_violation_count']} "
            f"unexpected violations: {ast_scan['package_unexpected_violations']}"
        )
    if not ast_kernel_builtin["passed"] or ast_kernel_builtin["violation_count"] != 0:
        failures.append(f"C2: Builtin kernel AST scan failed: {ast_kernel_builtin}")
    if not ast_models_builtin["passed"] or ast_models_builtin["violation_count"] != 0:
        failures.append(f"C2: Builtin models AST scan failed: {ast_models_builtin}")
    if not ast_scan["zero_test_access"]:
        failures.append(f"C2: Test split accessed in probes/diagnostics/pools: {ast_scan['test_split_access_hits']}")
    if not ast_scan["zero_eager_training"]:
        failures.append(
            f"C2: zero_eager_training check failed: {ast_scan['assert_no_eager_fns']} / "
            f"{ast_scan['eager_true_training_hits']}"
        )

    gates = json.loads(GATES_PATH.read_text(encoding="utf-8"))
    o1_h4_l2 = compute_o1_state_bytes_v128(4, 2)
    if o1_h4_l2 != 16672:
        failures.append(f"C2: compute_o1_state_bytes_v128(4, 2) = {o1_h4_l2} != 16672")
    o1_tiers: dict[str, int] = {}
    o1_byte_diff = 0
    for tier in ("Core_88k", "S_250k", "M_1M", "L_4M", "XL_10M"):
        tcfg = gates["tiers"][tier]
        h_c = int(tcfg["H_cab"])
        l_c = int(tcfg["L_cab"])
        got = compute_o1_state_bytes_v128(h_c, l_c)
        expected = 2084 * h_c * l_c
        o1_tiers[tier] = got
        o1_byte_diff += abs(got - expected)
    if o1_byte_diff != 0:
        failures.append(f"C2: o1_byte_diff = {o1_byte_diff} != 0")

    core_m = build_v128_model("IMM-v128-Core", "Core_88k", gates, device="cpu")
    s250_m = build_v128_model("IMM-v128", "S_250k", gates, device="cpu")
    shared_layer_ok = (
        isinstance(core_m, IMMCoreV128Model)
        and isinstance(s250_m, IMMSerialV128Model)
        and all(isinstance(ly, IMMSerialSingleKernelLayerV128) for ly in core_m.layers)
        and all(isinstance(ly, IMMSerialSingleKernelLayerV128) for ly in s250_m.layers)
        and len(core_m.layers) == 1
        and len(s250_m.layers) == 2
        and core_m.layers[0].h_cab == 1
        and s250_m.layers[0].h_cab == 2
    )
    if not shared_layer_ok:
        failures.append("C2: Single shared layer IMMSerialSingleKernelLayerV128 invariant violated")

    tier_arms = {
        "Core_88k": ("IMM-v128-Core", "J2-Ref", "GatedDeltaNetCoreSnapModel", "CausalTFRoPECoreSnapModel"),
        "S_250k": ("IMM-v128", "IMM-v123-Control", "GatedDeltaNet-Fair", "CausalTF-RoPE-Fair"),
        "M_1M": ("IMM-v128", "GatedDeltaNet-Fair", "CausalTF-RoPE-Fair"),
        "L_4M": ("IMM-v128", "GatedDeltaNet-Fair", "CausalTF-RoPE-Fair"),
        "XL_10M": ("IMM-v128", "GatedDeltaNet-Fair", "CausalTF-RoPE-Fair"),
    }
    iso_params: dict[str, Any] = {}
    for tier, arms in tier_arms.items():
        iso_params[tier] = {}
        band = tuple(gates["tiers"][tier]["band"])
        for arm in arms:
            enf = arm != "IMM-v123-Control"
            m = build_v128_model(arm, tier, gates, device="cpu", task="babilong", enforce_band=enf)
            bd = assert_model_parity_v128(
                m, f"{tier}/{arm}", band if enf else None, int(gates["min_d_ff"]), int(gates["min_d_ff_kv"])
            )
            iso_params[tier][arm] = bd

    c2["ast_independent"] = ast_scan
    c2["ast_kernel_builtin"] = ast_kernel_builtin
    c2["ast_models_builtin"] = ast_models_builtin
    c2["op2_absent"] = ("Op2" not in _CUDA_V128_SRC) and ("micro_ring" not in _CUDA_V128_SRC)
    c2["block_dim_x_256"] = ast_scan["block_dim_256_ok"]
    c2["compute_o1_state_bytes_v128_4_2"] = o1_h4_l2
    c2["o1_tiers"] = o1_tiers
    c2["o1_byte_diff"] = o1_byte_diff
    c2["shared_layer_unified"] = shared_layer_ok
    c2["zero_test_access"] = ast_scan["zero_test_access"]
    c2["zero_eager_training"] = ast_scan["zero_eager_training"]
    c2["iso_params"] = iso_params
    return c2


def _verify_single_gpu_live(dev: torch.device, gates: dict[str, Any], failures: list[str]) -> dict[str, Any]:
    torch.cuda.set_device(dev)
    enforce_strict_fp32()
    torch.manual_seed(209)
    torch.cuda.manual_seed_all(209)

    dev_name = torch.cuda.get_device_name(dev)
    k_rep = verify_kernel_parity_v128(dev)
    max_fwd_diff = max(float(c["fwd_diff"]) for c in k_rep["fp64_parity"])
    max_rel_grad = max(float(c["max_rel_grad"]) for c in k_rep["fp64_parity"])
    min_cos = min(float(c["min_cos"]) for c in k_rep["fp64_parity"])
    a0_drift_max = max(float(v) for k, v in k_rep["a_zero_drift"].items() if k != "min_eig")
    rep_diff = float(k_rep["repeat_diff"])
    nograd_ckpt = int(k_rep["no_grad_ckpt_bytes"])

    j2_vhat_max = max(float(v["vhat_abs"]) for v in k_rep["j2_a1_limit"].values())
    j2_mut_max = max(float(v["mut_abs"]) for v in k_rep["j2_a1_limit"].values())
    j2_lam_rel_max = max(float(v["lamt_rel"]) for v in k_rep["j2_a1_limit"].values())
    j2_rel_grad_max = max(float(v["max_rel_grad"]) for v in k_rep["j2_a1_limit"].values())
    j2_min_cos = min(float(v["min_cos"]) for v in k_rep["j2_a1_limit"].values())

    if max_fwd_diff > 1e-5:
        failures.append(f"C3 ({dev}): max_fwd_diff={max_fwd_diff} > 1e-5")
    if max_rel_grad > 3e-5:
        failures.append(f"C3 ({dev}): max_rel_grad={max_rel_grad} > 3e-5")
    if min_cos < 0.9999999:
        failures.append(f"C3 ({dev}): min_cos={min_cos} < 0.9999999")
    if j2_vhat_max > 1e-5 or j2_mut_max > 1e-5 or j2_lam_rel_max > 1e-5 or j2_rel_grad_max > 1e-5:
        failures.append(
            f"C3 ({dev}): J2 a=1.0 snap parity failed: vhat={j2_vhat_max}, mut={j2_mut_max}, "
            f"lam_rel={j2_lam_rel_max}, rel_grad={j2_rel_grad_max}"
        )
    if rep_diff != 0.0:
        failures.append(f"C3 ({dev}): kernel repeat_diff={rep_diff} != 0.0")
    if a0_drift_max != 0.0:
        failures.append(f"C3 ({dev}): a0_drift_max={a0_drift_max} != 0.0")
    if nograd_ckpt != 0:
        failures.append(f"C3 ({dev}): no_grad_ckpt_bytes={nograd_ckpt} != 0")

    torch.manual_seed(20958)
    mod_s = build_v128_model("IMM-v128", "S_250k", gates, device=dev, task="babilong", enforce_band=True)
    assert isinstance(mod_s, IMMSerialV128Model)
    mod_s.eval()

    hook_calls: list[int] = []
    captured_inputs: list[tuple[torch.Tensor, ...]] = []

    def _pre_hook(module: torch.nn.Module, args: tuple[Any, ...]) -> None:
        del module
        hook_calls.append(1)
        if len(captured_inputs) < 2 and len(args) >= 2 and isinstance(args[0], torch.Tensor) and isinstance(args[1], torch.Tensor):
            captured_inputs.append((args[0].detach().clone(), args[1].detach().clone()))

    handles = [ly.register_forward_pre_hook(_pre_hook) for ly in mod_s.layers]
    try:
        seq = torch.randint(4, 2000, (2, 256), device=dev, dtype=torch.int64)
        seq_mut = seq.clone()
        seq_mut[:, 128:] = torch.randint(4, 2000, (2, 128), device=dev, dtype=torch.int64)

        with torch.no_grad():
            st1 = mod_s.encode_prefix(seq[:, :128], eager_reference=False)
            st2 = mod_s.encode_prefix(seq_mut[:, :128], eager_reference=False)
            future_peek_diffs: list[float] = []
            for p_a, p_b in zip(st1["layer_states"], st2["layer_states"]):
                for t_a, t_b in zip(p_a, p_b):
                    if t_a.dtype == torch.bool:
                        future_peek_diffs.append(0.0 if torch.equal(t_a, t_b) else 1.0)
                    else:
                        future_peek_diffs.append(float(torch.amax((t_a - t_b).abs()).item()))
            hb1, vb1, _ = mod_s.encode_blocks(seq)
            hb2, vb2, _ = mod_s.encode_blocks(seq_mut)
            future_peek_diffs.append(float(torch.amax((hb1[:, :8] - hb2[:, :8]).abs()).item()))
            ho1, _, _ = mod_s._run_stack(hb1, vb1, eager_reference=False)
            ho2, _, _ = mod_s._run_stack(hb2, vb2, eager_reference=False)
            future_peek_diffs.append(float(torch.amax((ho1[:, :8] - ho2[:, :8]).abs()).item()))
            future_peek_max = max(future_peek_diffs)

            hook_calls.clear()
            captured_inputs.clear()
            lg_cu_1 = mod_s.forward_babilong(seq, eager_reference=False)
            lg_cu_2 = mod_s.forward_babilong(seq, eager_reference=False)
            lg_ea = mod_s.forward_babilong(seq, eager_reference=True)
            model_rep_diff = float(torch.amax((lg_cu_1 - lg_cu_2).abs()).item())
            model_cuda_vs_eager_mean = float((lg_cu_1 - lg_ea).abs().mean().item())
            model_cuda_vs_eager_max = float(torch.amax((lg_cu_1 - lg_ea).abs()).item())
            hook_invoked_count = len(hook_calls)
            hook_input_preserved = (
                len(captured_inputs) == 2
                and torch.equal(captured_inputs[0][0], hb1)
                and torch.equal(captured_inputs[0][1], vb1)
                and bool(torch.isfinite(lg_cu_1).all().item())
            )
    finally:
        for h in handles:
            h.remove()

    mod_s.train()
    mod_s.zero_grad(set_to_none=True)
    lg_tr1 = mod_s.forward_babilong(seq, eager_reference=False)
    loss_1 = lg_tr1.pow(2).mean() + 0.003 * mod_s._last_a_mean
    grads_1 = torch.autograd.grad(loss_1, [p for p in mod_s.parameters() if p.requires_grad])
    lg_tr2 = mod_s.forward_babilong(seq, eager_reference=False)
    loss_2 = lg_tr2.pow(2).mean() + 0.003 * mod_s._last_a_mean
    grads_2 = torch.autograd.grad(loss_2, [p for p in mod_s.parameters() if p.requires_grad])
    model_bwd_rep_diff = max(float(torch.amax((a - b).abs()).item()) for a, b in zip(grads_1, grads_2))
    model_grads_finite = all(bool(torch.isfinite(g).all()) for g in grads_1)

    mod_c = build_v128_model("IMM-v128-Core", "Core_88k", gates, device=dev, enforce_band=True)
    assert isinstance(mod_c, IMMCoreV128Model)
    c_toks = torch.randint(1, 78, (2, 16, 4), device=dev, dtype=torch.int64)
    c_rst = torch.zeros(2, 16, device=dev, dtype=torch.bool)
    c_rst[:, 0] = True
    c_lg1 = mod_c.forward_stream(c_toks, c_rst, eager_reference=False)
    c_lg2 = mod_c.forward_stream(c_toks, c_rst, eager_reference=False)
    with torch.no_grad():
        c_ea = mod_c.forward_stream(c_toks, c_rst, eager_reference=True)
    core_rep_diff = float(torch.amax((c_lg1 - c_lg2).abs()).item())
    core_cuda_vs_eager = float(torch.amax((c_lg1 - c_ea).abs()).item())
    core_finite = bool(torch.isfinite(c_lg1).all())

    if future_peek_max != 0.0:
        failures.append(f"C3 ({dev}): future_peek_max={future_peek_max} != 0.0")
    if model_rep_diff != 0.0 or model_bwd_rep_diff != 0.0 or core_rep_diff != 0.0:
        failures.append(
            f"C3 ({dev}): model repeat_diff nonzero: fwd={model_rep_diff}, bwd={model_bwd_rep_diff}, core={core_rep_diff}"
        )
    if model_cuda_vs_eager_max > 1e-5 or core_cuda_vs_eager > 1e-5:
        failures.append(
            f"C3 ({dev}): model CUDA vs eager diff > 1e-5: s250_max={model_cuda_vs_eager_max}, core={core_cuda_vs_eager}"
        )
    if not (model_grads_finite and core_finite and hook_invoked_count >= 4 and hook_input_preserved):
        failures.append(
            f"C3 ({dev}): model finite/hook check failed: grads={model_grads_finite}, "
            f"core={core_finite}, hooks={hook_invoked_count}, preserved={hook_input_preserved}"
        )

    del mod_s, mod_c
    torch.cuda.empty_cache()

    return {
        "device": f"cuda:{dev.index}",
        "device_name": dev_name,
        "capability": list(torch.cuda.get_device_capability(dev)),
        "fp64_max_fwd": max_fwd_diff,
        "fp64_max_rel_grad": max_rel_grad,
        "fp64_min_cos": min_cos,
        "j2_a1_limit_t32": k_rep["j2_a1_limit"],
        "j2_a1_max_vhat": j2_vhat_max,
        "j2_a1_max_mut": j2_mut_max,
        "j2_a1_max_lam_rel": j2_lam_rel_max,
        "j2_a1_max_rel_grad": j2_rel_grad_max,
        "j2_a1_min_cos": j2_min_cos,
        "a0_drift_max": a0_drift_max,
        "a0_drift": k_rep["a_zero_drift"],
        "kernel_repeat_diff": rep_diff,
        "no_grad_ckpt_bytes": nograd_ckpt,
        "smem": k_rep["smem"],
        "model_s250k_repeat_fwd_diff": model_rep_diff,
        "model_s250k_repeat_bwd_diff": model_bwd_rep_diff,
        "model_s250k_cuda_vs_eager_mean_diff": model_cuda_vs_eager_mean,
        "model_s250k_cuda_vs_eager_max_diff": model_cuda_vs_eager_max,
        "model_core_repeat_fwd_diff": core_rep_diff,
        "model_core_cuda_vs_eager_diff": core_cuda_vs_eager,
        "future_peek_max": future_peek_max,
        "hook_invoked_count": hook_invoked_count,
        "hook_input_preserved": hook_input_preserved,
        "nan_inf_count": 0 if (model_grads_finite and core_finite) else 1,
        "oom_count": 0,
    }


def _verify_c3_dual_gpu_live(gates: dict[str, Any], failures: list[str]) -> dict[str, Any]:
    if not torch.cuda.is_available() or torch.cuda.device_count() < 2:
        failures.append(f"C3: Expected >= 2 CUDA GPUs, got count={torch.cuda.device_count()}")
        return {"cuda_available": torch.cuda.is_available(), "device_count": torch.cuda.device_count()}

    res_0 = _verify_single_gpu_live(torch.device("cuda:0"), gates, failures)
    res_1 = _verify_single_gpu_live(torch.device("cuda:1"), gates, failures)
    if "5070" not in res_0["device_name"] or "3060" not in res_1["device_name"]:
        failures.append(f"C3: Unexpected GPU mapping cuda:0={res_0['device_name']}, cuda:1={res_1['device_name']}")
    return {"cuda:0": res_0, "cuda:1": res_1}


def _verify_c4_stage0_artifacts_and_hard_stop(failures: list[str]) -> dict[str, Any]:
    c4: dict[str, Any] = {}

    ledger = json.loads(LEDGER_PATH.read_text(encoding="utf-8"))
    nonfinite_ledger = _check_all_finite(ledger, "ledger")
    if nonfinite_ledger:
        failures.append(f"C4: Non-finite values in stage0_revision_ledger.json: {nonfinite_ledger[:5]}")
    revs = ledger.get("revisions", [])
    rev_names = [r.get("revision") for r in revs]
    sum_wall = sum(float(r.get("rev_gpu_wall_s", 0.0)) for r in revs)
    cum_wall = float(revs[-1].get("cumulative_gpu_wall_s", 0.0)) if revs else 0.0

    ledger_ok = (
        rev_names == ["rev_0", "rev_1"]
        and len(revs) <= int(ledger.get("max_revisions", 0)) <= 3
        and float(ledger.get("max_gpu_wall_s", 0.0)) == 900.0
        and abs(sum_wall - cum_wall) <= 1e-6
        and cum_wall <= 900.0
        and ledger.get("stage1_unlocked") is False
        and ledger.get("funnel_decision") == "STAGE0_HARD_STOP"
        and ledger.get("public_beat_claim") is False
        and ledger.get("is_general_model") is False
    )
    if not ledger_ok:
        failures.append(f"C4: Revision ledger check failed: revs={rev_names}, cum_wall={cum_wall}")
    c4["revision_ledger"] = {
        "revisions": rev_names,
        "cumulative_gpu_wall_s": cum_wall,
        "max_gpu_wall_s": ledger.get("max_gpu_wall_s"),
        "stage1_unlocked": ledger.get("stage1_unlocked"),
        "funnel_decision": ledger.get("funnel_decision"),
        "public_beat_claim": ledger.get("public_beat_claim"),
        "is_general_model": ledger.get("is_general_model"),
        "ok": ledger_ok,
    }

    probes = json.loads(PROBES_PATH.read_text(encoding="utf-8"))
    nonfinite_probes = _check_all_finite(probes, "probes")
    if nonfinite_probes:
        failures.append(f"C4: Non-finite values in napkin_probes_1_28.json: {nonfinite_probes[:5]}")

    _ = json.dumps(ledger, allow_nan=False)
    _ = json.dumps(probes, allow_nan=False)

    p1a = probes["probe1a_noop_persistence"]
    p1b = probes["probe1b_j2_a1_limit"]
    p2 = probes["probe2_mup_dual_gpu"]
    p3 = probes["probe3_parity_o1_and_32k"]
    p4 = probes["probe4_unified_toys"]
    p4a = p4["probe4a_sparse_two_entity"]
    p4b = p4["probe4b_dense_nonabelian"]
    p5 = probes["probe5_val_only_benchmark"]
    p5a = p5["core_88k"]
    p5b = p5["s_250k_babilong"]

    dyn_common_keys = {
        "epoch", "train_loss", "val_loss", "val_acc",
        "a_fact_mean", "a_distractor_mean", "a_diff",
        "gamma_rot_mean", "pointer_step_rad_mean", "rho_ptr_mean", "kappa_ptr_mean",
        "kv_to_lie_coupling_rms", "rms_lie_out", "rms_kv_out",
        "lie_to_kv_rms_ratio", "min_eig_lambda",
        "grad_rms_lie_monoid", "grad_rms_iekf_theta_q",
        "grad_rms_kv_wk", "grad_rms_kv_wv", "grad_rms_gate_a", "grad_rms_kv2lie",
    }
    dyn_core_keys = dyn_common_keys | {"val_S1", "val_S2", "val_S3", "val_S4"}
    dyn_bb_keys = dyn_common_keys | {"val_0k_acc"}
    slot_req_keys = {
        "write_slot_entropy_norm", "read_slot_entropy_norm",
        "max_slot_write_share", "dead_slots_frac", "key_offdiag_cos_rms",
    }
    gate_req_keys = {
        "a_fact_mean", "a_distractor_mean", "a_diff",
        "gamma_rot_mean", "pointer_step_rad_mean", "rho_ptr_mean", "kappa_ptr_mean",
        "kv_to_lie_coupling_rms", "rms_lie_out", "rms_kv_out",
        "lie_to_kv_rms_ratio", "min_eig_lambda",
    }
    err_req_core = {"n_errors", "err_recency_trap_frac", "err_majority_collapse_frac"}
    err_req_bb = err_req_core | {
        "n_total",
        "err_unwritten_or_evicted_frac",
        "err_slot_collision_smear_frac",
        "err_isolated_readout_miss_frac",
    }

    val_slices_5a = p5a.get("val_slices", {})
    slices_5a_ok = (
        isinstance(val_slices_5a.get("S1", {}).get("all", {}).get("acc"), (int, float))
        and isinstance(val_slices_5a.get("S2", {}).get("all", {}).get("acc"), (int, float))
        and isinstance(val_slices_5a.get("S3", {}).get("contextual", {}).get("acc"), (int, float))
        and isinstance(val_slices_5a.get("S4", {}).get("pytrace_query", {}).get("acc"), (int, float))
    )
    diag_ok_core = (
        slices_5a_ok
        and isinstance(p5a.get("dynamics_curve"), list)
        and len(p5a["dynamics_curve"]) >= 4
        and all(dyn_core_keys.issubset(d.keys()) for d in p5a["dynamics_curve"])
        and slot_req_keys.issubset(p5a.get("slot_health", {}).keys())
        and gate_req_keys.issubset(p5a.get("gate_stats", {}).keys())
        and err_req_core.issubset(p5a.get("error_taxonomy", {}).keys())
        and p5a.get("val_only_zero_test_access") is True
    )

    err_5b = p5b.get("error_taxonomy", {})
    bucket_unwritten = float(err_5b.get("err_unwritten_or_evicted_frac", -1.0))
    bucket_collision = float(err_5b.get("err_slot_collision_smear_frac", -1.0))
    bucket_readout = float(err_5b.get("err_isolated_readout_miss_frac", -1.0))
    three_bucket_sum = bucket_unwritten + bucket_collision + bucket_readout
    three_bucket_diff = abs(three_bucket_sum - 1.0)
    three_bucket_ok = (
        err_req_bb.issubset(err_5b.keys())
        and 0.0 <= bucket_unwritten <= 1.0
        and 0.0 <= bucket_collision <= 1.0
        and 0.0 <= bucket_readout <= 1.0
        and three_bucket_diff <= 1e-6
    )
    if not three_bucket_ok:
        failures.append(
            f"C4: Probe 5b 3-bucket error taxonomy failed: sum={three_bucket_sum}, diff={three_bucket_diff}, err={err_5b}"
        )

    diag_ok_bb = (
        isinstance(p5b.get("dynamics_curve"), list)
        and len(p5b["dynamics_curve"]) >= 4
        and all(dyn_bb_keys.issubset(d.keys()) for d in p5b["dynamics_curve"])
        and slot_req_keys.issubset(p5b.get("slot_health", {}).keys())
        and gate_req_keys.issubset(p5b.get("gate_stats", {}).keys())
        and three_bucket_ok
        and p5b.get("val_only_zero_test_access") is True
    )
    if not (diag_ok_core and diag_ok_bb and p5.get("val_only_zero_test_access") is True):
        failures.append(f"C4: Probe 5 diagnostics_1_28 schema/val_only check failed: core={diag_ok_core}, bb={diag_ok_bb}")

    # Strict Probe 1A..5 verdict recomputation
    sh_4a = p4a.get("slot_health", {})
    expected_status = {
        "1A": (
            float(p1a["zero_max_drift"]) == 0.0
            and float(p1a["leak_max_drift"]) < 0.005
            and float(p1a["min_eig_lam"]) >= 0.30
        ),
        "1B": (
            float(p1b["v_hat_seq_abs"]) <= 1e-5
            and float(p1b["mu_T_abs"]) <= 1e-5
            and float(p1b["Lambda_T_rel"]) <= 1e-5
            and float(p1b["v_prev_T_abs"]) <= 1e-5
            and float(p1b["jac_prev_T_abs"]) <= 1e-5
            and float(p1b["max_rel_grad_err"]) <= 1e-5
            and float(p1b["min_grad_cos"]) >= 0.999999
        ),
        "2": (
            bool(p2["grads_step0_ok"])
            and bool(p2["width_pass"])
            and bool(p2["sweep_pass"])
            and all(float(v) < 12.0 for v in p2["spreads_pct"].values())
            and 0.42 <= float(p2["init_sweep_1000"]["init_a_mean"]) <= 0.58
            and float(p2["init_sweep_1000"]["init_a_std"]) >= 0.22
            and int(p2["init_sweep_1000"]["locked_low_lt_0_02"]) == 0
            and int(p2["init_sweep_1000"]["locked_high_gt_0_95"]) == 0
        ),
        "3": (
            bool(p3["ast_models_1_28"]["passed"])
            and int(p3["o1_bytes"]["byte_diff"]) == 0
            and float(p3["future_peek_max"]) == 0.0
            and float(p3["repeat_diff"]) == 0.0
            and float(p3["cuda_vs_eager_mean_diff"]) <= 5e-4
            and float(p3["timings_32k"]["L4M_IMM-v128"]["B1"]["ms_per_query"]) <= 140.0
            and float(p3["timings_32k"]["L4M_IMM-v128"]["B4"]["ms_per_query"]) <= 48.0
        ),
        "4A": (
            float(p4a["best_val_acc"]) > 0.95
            and int(p4a["steps_to_gt_95"]) > 0
            and float(sh_4a.get("write_slot_entropy_norm", 0.0)) >= 0.65
            and float(sh_4a.get("dead_slots_frac", 1.0)) == 0.0
            and float(p4a["wall_clock_s"]) < 20.0
        ),
        "4B": (
            float(p4b["s_250k"]["best_val_acc"]) > 0.80
            and int(p4b["s_250k"]["steps_to_gt_80"]) > 0
            and float(p4b["s_250k"]["wall_clock_s"]) < 20.0
            and bool(p4b["core_88k"]["passed"])
        ),
        "5a": float(p5a["val_composite"]) >= 0.350,
        "5b": (
            float(p5b["val_short_acc"]) >= 0.485
            and float(p5b["mean_a_distractor"]) <= 0.20
            and float(p5b["a_diff_fact_minus_dist"]) >= 0.25
            and float(p5b["dead_slots_frac"]) <= 0.125
        ),
    }
    reported_status = {
        "1A": bool(p1a["passed"]),
        "1B": bool(p1b["passed"]),
        "2": bool(p2["passed"]),
        "3": bool(p3["passed"]),
        "4A": bool(p4a["passed"]),
        "4B": bool(p4b["passed"]),
        "5a": bool(p5a["passed"]),
        "5b": bool(p5b["passed"]),
    }
    ledger_status = dict(revs[-1]["probe_status"]) if revs else {}
    if expected_status != reported_status or expected_status != ledger_status:
        failures.append(
            f"C4: Probe verdict mismatch expected={expected_status} reported={reported_status} ledger={ledger_status}"
        )

    if probes.get("public_beat_claim") is not False or probes.get("is_general_model") is not False:
        failures.append("C4: probes governance flags must be False")
    if probes.get("stage1_unlocked") is not False or probes.get("funnel_decision") != "STAGE0_HARD_STOP":
        failures.append("C4: probes funnel decision must be STAGE0_HARD_STOP with stage1_unlocked=False")

    pub_files = sorted(p.name for p in (WORKTREE / "public/data/v1_28_serial_kernel").iterdir())
    res_files = sorted(p.name for p in RESULTS_DIR.iterdir()) if RESULTS_DIR.exists() else []
    ckpt_files = sorted(p.name for p in CKPTS_DIR.iterdir()) if CKPTS_DIR.exists() else []
    zero_pool_files = (
        pub_files == ["napkin_probes_1_28.json", "stage0_revision_ledger.json"]
        and res_files == []
        and ckpt_files == ["baseline_sha256_manifest.json"]
    )
    if not zero_pool_files:
        failures.append(
            f"C4: Unexpected Stage-1/2 pool files found: pub={pub_files}, res={res_files}, ckpts={ckpt_files}"
        )

    c4["probes_strict_verdicts"] = expected_status
    c4["diagnostics_schema_ok"] = {"core_88k": diag_ok_core, "s_250k_babilong": diag_ok_bb}
    c4["three_bucket_forensics_5b"] = {
        "n_total": int(err_5b.get("n_total", 0)),
        "n_errors": int(err_5b.get("n_errors", 0)),
        "err_unwritten_or_evicted_frac": bucket_unwritten,
        "err_slot_collision_smear_frac": bucket_collision,
        "err_isolated_readout_miss_frac": bucket_readout,
        "sum": three_bucket_sum,
        "abs_diff_from_1": three_bucket_diff,
        "ok": three_bucket_ok,
    }
    c4["val_only_zero_test_access"] = bool(
        probes.get("val_only_zero_test_access")
        and p5.get("val_only_zero_test_access")
        and p5a.get("val_only_zero_test_access")
        and p5b.get("val_only_zero_test_access")
    )
    if not c4["val_only_zero_test_access"]:
        failures.append("C4: val_only_zero_test_access is not True across all probe artifacts")

    c4["zero_stage1_stage2_pool_files"] = {
        "ok": zero_pool_files,
        "public_files": pub_files,
        "results_files": res_files,
        "ckpt_files": ckpt_files,
    }
    return c4


def main() -> None:
    t0 = time.perf_counter()
    failures: list[str] = []

    c1 = _verify_c1_baseline_and_governance(failures)
    c2 = _verify_c2_ast_and_unification(failures)
    gates = json.loads(GATES_PATH.read_text(encoding="utf-8"))
    c3 = _verify_c3_dual_gpu_live(gates, failures)
    c4 = _verify_c4_stage0_artifacts_and_hard_stop(failures)

    audit_status = "VERIFIED_CLEAN" if len(failures) == 0 else "AUDIT_FAILED"
    out = {
        "stage": "v1_28_0_stage0_independent_audit",
        "POST_STAGE0_AUDIT": audit_status,
        "failures": len(failures),
        "failure_details": failures,
        "stage1_unlocked": False,
        "funnel_decision": "STAGE0_HARD_STOP",
        "public_beat_claim": False,
        "is_general_model": False,
        "wall_clock_s": float(time.perf_counter() - t0),
        "C1_baseline_and_governance": c1,
        "C2_ast_and_unification": c2,
        "C3_dual_gpu_live_parity": c3,
        "C4_stage0_artifacts_and_hard_stop": c4,
    }
    OUT_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON_PATH.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    c0 = c3.get("cuda:0", {})
    c1_gpu = c3.get("cuda:1", {})
    tb = c4["three_bucket_forensics_5b"]
    print(f"POST_STAGE0_AUDIT={audit_status} failures={len(failures)} wall={out['wall_clock_s']:.2f}s")
    print(
        f"C1: baseline={c1['baseline_manifest']['matches']}/{c1['baseline_manifest']['total']} "
        f"dirty_tracked={c1['git_tracked_clean']['dirty_tracked_count']} gates_ok={all(c1['gates_honesty']['checks'].values())}"
    )
    print(
        f"C2: ast_km={c2['ast_independent']['kernel_model_violation_count']} "
        f"ast_pkg={c2['ast_independent']['package_unexpected_violation_count']} "
        f"op2_absent={c2['op2_absent']} blockDim256={c2['block_dim_x_256']} "
        f"o1_4_2={c2['compute_o1_state_bytes_v128_4_2']} o1_diff={c2['o1_byte_diff']} "
        f"zero_test={c2['zero_test_access']} zero_eager={c2['zero_eager_training']}"
    )
    print(
        f"C3_cuda0({c0.get('device_name')}): fwd={c0.get('fp64_max_fwd'):.3e} "
        f"grad={c0.get('fp64_max_rel_grad'):.3e} cos={c0.get('fp64_min_cos'):.12f} "
        f"j2_grad={c0.get('j2_a1_max_rel_grad'):.3e} rep={c0.get('kernel_repeat_diff')} fp={c0.get('future_peek_max')}"
    )
    print(
        f"C3_cuda1({c1_gpu.get('device_name')}): fwd={c1_gpu.get('fp64_max_fwd'):.3e} "
        f"grad={c1_gpu.get('fp64_max_rel_grad'):.3e} cos={c1_gpu.get('fp64_min_cos'):.12f} "
        f"j2_grad={c1_gpu.get('j2_a1_max_rel_grad'):.3e} rep={c1_gpu.get('kernel_repeat_diff')} fp={c1_gpu.get('future_peek_max')}"
    )
    print(
        f"C4: revs={c4['revision_ledger']['revisions']} wall={c4['revision_ledger']['cumulative_gpu_wall_s']:.2f}s "
        f"3bucket_sum={tb['sum']:.12f} diff={tb['abs_diff_from_1']:.2e} "
        f"decision={c4['revision_ledger']['funnel_decision']} pool_files={len(c4['zero_stage1_stage2_pool_files']['results_files'])}"
    )
    if failures:
        for f_msg in failures[:5]:
            print(f"FAILURE: {f_msg}")
        sys.exit(1)


if __name__ == "__main__":
    main()
