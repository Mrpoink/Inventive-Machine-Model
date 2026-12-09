"""Independent Stage-0 Adversarial Audit (`1.30:0`) for IMM v1.30 Headcount Clicker + Bar Sink.

Strict Separation of Powers:
  - Read-only inspection of `python/imm_kernels/`, `python/imm_v1_30_bar_marshal/`, baseline manifest,
    `stage0_revision_ledger.json`, and `napkin_probes_1_30.json`.
  - Writes ONLY `public/data/verify_v1_30_0_stage0.json` (`allow_nan=False`).
  - Enforces C1 (Baseline & Governance), C2 (AST Zero-Scaffold & Single-Kernel Unification),
    C3 (Live Dual-GPU CUDA Kernel & Model Parity on cuda:0 RTX 5070 + cuda:1 RTX 3060),
    and C4 (Stage-0 Governance <=3 Revs, <=900s, Forensics & Hard Stop).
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

import torch

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

WORKTREE_ROOT = Path(__file__).resolve().parent.parent
PYTHON_DIR = WORKTREE_ROOT / "python"
if str(PYTHON_DIR) not in sys.path:
    sys.path.insert(0, str(PYTHON_DIR))

MANIFEST_PATH = Path(
    "/home/mrpoink/.gemini/antigravity/brain/4dfdd19d-fbe5-4503-9000-7d47ba03e10d"
    "/scratch/v1_30_bar_marshal_ckpts/baseline_sha256_manifest.json"
)
RESULTS_SCRATCH_DIR = Path(
    "/home/mrpoink/.gemini/antigravity/brain/4dfdd19d-fbe5-4503-9000-7d47ba03e10d"
    "/scratch/v1_30_bar_marshal_results"
)
CKPT_SCRATCH_DIR = Path(
    "/home/mrpoink/.gemini/antigravity/brain/4dfdd19d-fbe5-4503-9000-7d47ba03e10d"
    "/scratch/v1_30_bar_marshal_ckpts"
)

KERNEL_PATH = PYTHON_DIR / "imm_kernels" / "persistent_cabinet_v130_cuda.py"
MARSHAL_PKG_DIR = PYTHON_DIR / "imm_v1_30_bar_marshal"
GATES_PATH = MARSHAL_PKG_DIR / "gates.json"
LEDGER_PATH = WORKTREE_ROOT / "public" / "data" / "v1_30_bar_marshal" / "stage0_revision_ledger.json"
PROBES_PATH = WORKTREE_ROOT / "public" / "data" / "v1_30_bar_marshal" / "napkin_probes_1_30.json"
OUT_JSON_PATH = WORKTREE_ROOT / "public" / "data" / "verify_v1_30_0_stage0.json"

from imm_kernels import persistent_cabinet_v130_cuda as v130_cuda  # noqa: E402
from imm_v1_11_1_stress.stats_utils import configure_determinism  # noqa: E402
from imm_v1_30_bar_marshal import models_1_30  # noqa: E402


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _strict_json_loads(path: Path) -> Any:
    def _bad_const(val: str) -> Any:
        raise ValueError(f"Non-finite JSON constant {val!r} in {path}")

    obj = json.loads(path.read_text(encoding="utf-8"), parse_constant=_bad_const)
    _assert_all_finite(obj, str(path))
    return obj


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


def _record(failures: list[str], cond: bool, msg: str) -> bool:
    if not cond:
        failures.append(msg)
    return bool(cond)


# ==============================================================================
# C1: Baseline & Governance
# ==============================================================================


def check_c1_baseline_and_governance(failures: list[str]) -> dict[str, Any]:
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
    _record(failures, v130_cuda.PUBLIC_BEAT_CLAIM is False, "C1: kernel PUBLIC_BEAT_CLAIM != False")
    _record(failures, v130_cuda.IS_GENERAL_MODEL is False, "C1: kernel IS_GENERAL_MODEL != False")

    return {
        "manifest_total": len(entries),
        "matched": matched,
        "mismatch_count": len(mismatches),
        "missing_count": len(missing),
        "dirty_tracked_count": len(dirty_tracked),
        "dirty_tracked_files": dirty_tracked,
        "gates_public_beat_claim": gates.get("public_beat_claim"),
        "gates_is_general_model": gates.get("is_general_model"),
        "gates": gates,
    }


# ==============================================================================
# C2: AST Zero-Scaffold & Single-Kernel Unification
# ==============================================================================


def _independent_ast_scan_file(
    path: Path,
    allowed_argmax_classes: tuple[str, ...] = (),
    allowed_detach_funcs: tuple[str, ...] = (),
    allow_cpu_logging_detach: bool = False,
    allow_ste_detach: bool = False,
    allow_host_minmax: bool = False,
    allow_eval_branching: bool = False,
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
                if not (allow_host_minmax and node.id in ("min", "max")):
                    violations.append(f"{path.name}:{ln}: forbidden builtin {node.id}")
        elif isinstance(node, ast.arg) and "mask" in node.arg.lower() and not allow_eval_branching:
            violations.append(f"{path.name}:{ln}: forbidden mask arg {node.arg}")
        elif isinstance(node, ast.If) and not allow_eval_branching:
            test_src = ast.unparse(node.test).lower()
            if any(tok in test_src for tok in task_branch_tokens):
                violations.append(f"{path.name}:{ln}: forbidden task branch {test_src}")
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
        cuda_src = getattr(v130_cuda, "_CUDA_V130_SRC", "")
        if not cuda_src:
            violations.append(f"{path.name}: missing _CUDA_V130_SRC")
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
        "block_dims": block_dims,
        "assert_not_eager_funcs": sorted(set(assert_not_eager_funcs)),
        "op2_hits": op2_hits,
    }


def _check_zero_test_access_ast() -> tuple[bool, list[str]]:
    hits: list[str] = []
    banned_test_tokens = ("test_1x", "test_4x", "test_16x", "eval_babilong_all_lengths", "babilong_test")
    for fname in ("napkin_probes_1_30.py", "pool_jobs_1_30.py"):
        fpath = MARSHAL_PKG_DIR / fname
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


def check_c2_ast_and_unification(gates: dict[str, Any], failures: list[str]) -> dict[str, Any]:
    k_scan = _independent_ast_scan_file(KERNEL_PATH, check_cuda_src=True)
    m_scan = _independent_ast_scan_file(
        MARSHAL_PKG_DIR / "models_1_30.py",
        allowed_argmax_classes=("ClauseRespectingLocalBlockStemMS",),
    )

    _record(failures, k_scan["violation_count"] == 0, f"C2: kernel AST violations={k_scan['violations']}")
    _record(failures, m_scan["violation_count"] == 0, f"C2: models_1_30 AST violations={m_scan['violations']}")

    fwd_blks = k_scan["block_dims"].get("fns['cabinet_v130_fwd_kernel']", [])
    bwd_blks = k_scan["block_dims"].get("fns['cabinet_v130_bwd_kernel']", [])
    block_dim_ok = (fwd_blks == [256]) and (bwd_blks == [256])
    _record(failures, block_dim_ok, f"C2: blockDim.x != 256 ({k_scan['block_dims']})")

    pkg_scans: dict[str, Any] = {}
    all_a_t_detach: list[str] = []
    pkg_unexpected_violations: list[str] = []
    assert_eager_map: dict[str, list[str]] = {}
    for pfile in sorted(MARSHAL_PKG_DIR.glob("*.py")):
        if pfile.name == "models_1_30.py":
            sc = m_scan
        else:
            sc = _independent_ast_scan_file(
                pfile,
                allowed_detach_funcs=(
                    ("compute_aux_mse_v130",) if pfile.name == "micro_pools_1_30.py"
                    else ("_rollout_from_dual",) if pfile.name == "baselines_1_30.py"
                    else ()
                ),
                allow_cpu_logging_detach=pfile.name in ("micro_pools_1_30.py", "diagnostics_1_30.py", "baselines_1_30.py"),
                allow_ste_detach=(pfile.name == "baselines_1_30.py"),
                allow_host_minmax=True,
                allow_eval_branching=True,
            )
        pkg_scans[pfile.name] = sc
        all_a_t_detach.extend(sc["a_t_detach_locs"])
        if pfile.name != "models_1_30.py":
            for v in sc["violations"]:
                pkg_unexpected_violations.append(v)
        if sc["assert_not_eager_funcs"]:
            assert_eager_map[pfile.name] = sc["assert_not_eager_funcs"]

    _record(
        failures,
        len(pkg_unexpected_violations) == 0,
        f"C2: unexpected AST violations in imm_v1_30_bar_marshal: {pkg_unexpected_violations}",
    )
    a_t_detach_ok = (
        (len(all_a_t_detach) == 1)
        and all_a_t_detach[0].startswith("micro_pools_1_30.py:")
        and ("(compute_aux_mse_v130)" in all_a_t_detach[0])
    )
    _record(failures, a_t_detach_ok, f"C2: a_t.detach() outside compute_aux_mse_v130: {all_a_t_detach}")

    # op2_absent
    op2_hits_all = list(k_scan["op2_hits"]) + list(m_scan["op2_hits"])
    op2_absent = (len(k_scan["op2_hits"]) == 0) and ("Op2" not in getattr(v130_cuda, "_CUDA_V130_SRC", ""))
    _record(failures, op2_absent, f"C2: Op2 present: {op2_hits_all}")

    # O(1) persistent state bytes = 2116 * H * L
    o1_h4_l2 = models_1_30.compute_o1_state_bytes_v130(4, 2)
    _record(failures, o1_h4_l2 == 16928, f"C2: compute_o1_state_bytes_v130(4, 2)={o1_h4_l2} != 16928")
    o1_by_tier: dict[str, int] = {}
    o1_diffs: list[int] = []
    for tn in ("Core_88k", "S_250k", "M_1M", "L_4M", "XL_10M"):
        tcfg = gates["tiers"][tn]
        h_c = int(tcfg["H_cab"])
        l_c = int(tcfg["L_cab"])
        vals = [models_1_30.compute_o1_state_bytes_v130(h_c, l_c) for _ in (64, 512, 2048, 8192, 32768)]
        expected_b = 2116 * h_c * l_c
        _record(failures, all(v == expected_b for v in vals), f"C2: O(1) mismatch for {tn}: {vals} vs {expected_b}")
        o1_by_tier[tn] = expected_b
        o1_diffs.append(max(vals) - min(vals))
    o1_byte_diff = max(o1_diffs)
    _record(failures, o1_byte_diff == 0, f"C2: o1_byte_diff={o1_byte_diff}")

    # shared_layer_unified
    m_core = models_1_30.build_v130_model("IMM-v130-Core", "Core_88k", gates, device="cpu", enforce_band=True)
    m_s250 = models_1_30.build_v130_model("IMM-v130", "S_250k", gates, device="cpu", task="babilong", enforce_band=True)
    shared_layer_unified = (
        isinstance(m_core, models_1_30.IMMCoreV130Model)
        and isinstance(m_s250, models_1_30.IMMBarMarshalV130Model)
        and len(m_core.layers) == 1
        and len(m_s250.layers) == 2
        and all(isinstance(lyr, models_1_30.IMMBarMarshalSingleKernelLayerV130) for lyr in m_core.layers)
        and all(isinstance(lyr, models_1_30.IMMBarMarshalSingleKernelLayerV130) for lyr in m_s250.layers)
    )
    _record(failures, shared_layer_unified, "C2: shared_layer_unified != True")

    # zero_test_access
    zero_test_access, test_hits = _check_zero_test_access_ast()
    _record(failures, zero_test_access, f"C2: test access found in Stage-0 probes: {test_hits}")

    # zero_eager_training: check assert not eager_reference in 4A/4B, 5a/5b, diagnostics, trainers
    req_probes = {"run_probe4_unified_toys", "run_probe5a_core_val", "run_probe5b_s250k_val"}
    req_diag = {"extract_babilong_diagnostics_v130", "extract_core_diagnostics_v130"}
    req_train = {"eval_neural_bb", "_train_bb_model_core", "_train_core_arm_130", "_eval_core_model"}
    got_probes = set(assert_eager_map.get("napkin_probes_1_30.py", []))
    got_diag = set(assert_eager_map.get("diagnostics_1_30.py", []))
    got_train = set(assert_eager_map.get("micro_pools_1_30.py", []))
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

    # 5-tier +-5% param counts, d_ff >= d_model, pos_emb == 0, ZeroParam floor check
    iso_params: dict[str, dict[str, Any]] = {}
    for tier_name, arms in (
        ("Core_88k", ("IMM-v130-Core", "J2-Ref", "GatedDeltaNetCoreSnapModel", "CausalTFRoPECoreSnapModel")),
        ("S_250k", ("IMM-v130", "IMM-v123-Control", "GatedDeltaNet-Fair", "CausalTF-RoPE-Fair")),
        ("M_1M", ("IMM-v130", "GatedDeltaNet-Fair", "CausalTF-RoPE-Fair")),
        ("L_4M", ("IMM-v130", "GatedDeltaNet-Fair", "CausalTF-RoPE-Fair")),
        ("XL_10M", ("IMM-v130", "GatedDeltaNet-Fair", "CausalTF-RoPE-Fair")),
    ):
        iso_params[tier_name] = {}
        tcfg = gates["tiers"][tier_name]
        target = float(tcfg["target"])
        lo5, hi5 = int(target * 0.95), int(target * 1.05)
        band3 = tuple(int(x) for x in tcfg["band"])
        for arm in arms:
            enf = arm != "IMM-v123-Control"
            mod = models_1_30.build_v130_model(arm, tier_name, gates, device="cpu", task="babilong", enforce_band=enf)
            bd = models_1_30.assert_model_parity_v130(mod, f"{tier_name}/{arm}", band3 if enf else None, 64, 32)
            _record(failures, lo5 <= bd["non_emb"] <= hi5, f"C2: {tier_name}/{arm} non_emb={bd['non_emb']} outside +-5% [{lo5},{hi5}]")
            iso_params[tier_name][arm] = bd

    from imm_v1_30_bar_marshal.baselines_1_30 import ZeroParamLastMention, ZeroParamMajority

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
        "a_t_detach_locs": all_a_t_detach,
        "block_dims": k_scan["block_dims"],
        "op2_absent": op2_absent,
        "o1_h4_l2_bytes": o1_h4_l2,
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
# C3: Live Dual-GPU CUDA Kernel & Model Parity
# ==============================================================================


def check_c3_live_dual_gpu(gates: dict[str, Any], failures: list[str]) -> dict[str, Any]:
    _record(failures, torch.cuda.is_available(), "C3: CUDA unavailable")
    n_gpus = torch.cuda.device_count()
    _record(failures, n_gpus >= 2, f"C3: expected >= 2 GPUs, found {n_gpus}")

    gpu_reports: dict[str, Any] = {}
    for dev_idx in (0, 1):
        dev = torch.device(f"cuda:{dev_idx}")
        torch.cuda.set_device(dev)
        configure_determinism(209)
        v130_cuda.enforce_strict_fp32()

        # 1. Full kernel parity suite (FP64 ref, 4096-step a_raw=0 and a_raw=1e-5, J2 a=1.0 vs snap, repeat, no_grad ckpt)
        krep = v130_cuda.verify_kernel_parity_v130(dev)
        worst_fwd = max(c["fwd_diff"] for c in krep["fp64_parity"])
        worst_rel = max(c["max_rel_grad"] for c in krep["fp64_parity"])
        min_cos = min(c["min_cos"] for c in krep["fp64_parity"])
        _record(failures, worst_fwd <= 1e-5, f"C3 {dev}: fp64 worst_fwd={worst_fwd} > 1e-5")
        _record(failures, worst_rel <= 3e-5, f"C3 {dev}: fp64 worst_rel={worst_rel} > 3e-5")
        _record(failures, min_cos >= 0.9999999, f"C3 {dev}: fp64 min_cos={min_cos} < 0.9999999")

        # Explicitly verify theta_C, theta_kappa, theta_vip, eta_vip, b_bar, b_open gradients against FP64 reference
        g_m = torch.Generator(device="cpu").manual_seed(7711 + dev_idx)
        inp_m = v130_cuda._make_v130_inputs(
            2, 2, 16, dev, g_m, use_init=True, use_phi0=True, use_occ0=True, use_a_raw_override=False
        )
        out_ref_m = v130_cuda.reference_cabinet_v130_rollout(**inp_m)
        out_cu_m = v130_cuda.persistent_cabinet_v130_autograd(**inp_m, ckpt_stride=16)
        w_m = [(0.2 * torch.randn(out_ref_m[i].shape, generator=g_m)).to(dev) for i in range(13)]
        l_ref_m = sum((out_ref_m[i] * w).sum() for i, w in enumerate(w_m))
        l_cu_m = sum((out_cu_m[i] * w).sum() for i, w in enumerate(w_m))
        marshal_names = ["theta_C", "theta_kappa", "theta_vip", "eta_vip", "b_bar", "b_open"]
        marshal_params = [inp_m[nm] for nm in marshal_names]
        gr_ref_m = torch.autograd.grad(l_ref_m, marshal_params)
        gr_cu_m = torch.autograd.grad(l_cu_m, marshal_params)
        marshal_rel_errs: dict[str, float] = {}
        for nm, r_t, g_t in zip(marshal_names, gr_ref_m, gr_cu_m):
            abs_d, rel_n, cos_m, rn = v130_cuda._grad_metrics(r_t, g_t)
            marshal_rel_errs[nm] = rel_n
            _record(failures, rel_n <= 3e-5, f"C3 {dev}: {nm} rel_grad={rel_n} > 3e-5 (abs={abs_d}, cos={cos_m}, rn={rn})")

        # 4096-step drift checks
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
        _record(failures, int(krep["no_grad_ckpt_bytes"]) == 0, f"C3 {dev}: no_grad_ckpt_bytes={krep['no_grad_ckpt_bytes']}")

        # J2 a_raw=1.0, W_kv2lie=0 parity vs snap
        for j2_lbl, j2_res in krep["j2_a1_limit"].items():
            _record(failures, float(j2_res["vhat_abs"]) <= 1e-5, f"C3 {dev} J2 {j2_lbl} vhat={j2_res['vhat_abs']}")
            _record(failures, float(j2_res["mut_abs"]) <= 1e-5, f"C3 {dev} J2 {j2_lbl} mu={j2_res['mut_abs']}")
            _record(failures, float(j2_res["lamt_rel"]) <= 1e-5, f"C3 {dev} J2 {j2_lbl} lam={j2_res['lamt_rel']}")
            _record(failures, float(j2_res["max_rel_grad"]) <= 1e-5, f"C3 {dev} J2 {j2_lbl} rel_grad={j2_res['max_rel_grad']}")

        # 2. Live model-level future_peek == 0.0, repeat_diff == 0.0, CUDA vs eager parity, 0 NaN/Inf
        bs = int(gates.get("block_size", 16))
        m_s = models_1_30.build_v130_model("IMM-v130", "S_250k", gates, device=dev, task="babilong", block_size_override=bs)
        m_s.eval()
        g_tok = torch.Generator(device=dev).manual_seed(909 + dev_idx)
        seq_a = torch.randint(4, 2000, (2, 32 * bs), device=dev, dtype=torch.int64, generator=g_tok)
        seq_b = seq_a.clone()
        seq_b[:, 16 * bs :] = torch.randint(4, 2000, (2, 16 * bs), device=dev, dtype=torch.int64, generator=g_tok)
        with torch.no_grad():
            st_a = m_s.encode_prefix(seq_a[:, : 16 * bs])
            st_b = m_s.encode_prefix(seq_b[:, : 16 * bs])
            fp_s250 = max(
                float((st_a[k] - st_b[k]).abs().amax().item())
                for k in ("phi_ptr", "occ_slots", "k_mem", "v_mem", "el_slots", "mu_slots", "lam_slots")
            )
            lg_1 = m_s.forward_babilong(seq_a, eager_reference=False)
            lg_2 = m_s.forward_babilong(seq_a, eager_reference=False)
            lg_ea = m_s.forward_babilong(seq_a, eager_reference=True)
            rep_s250 = float((lg_1 - lg_2).abs().amax().item())
            cu_ea_s250 = float((lg_1 - lg_ea).abs().mean().item())
            finite_s250 = bool(torch.isfinite(lg_1).all().item())
        _record(failures, fp_s250 == 0.0, f"C3 {dev}: S_250k future_peek={fp_s250}")
        _record(failures, rep_s250 == 0.0, f"C3 {dev}: S_250k repeat_diff={rep_s250}")
        _record(failures, cu_ea_s250 <= 5e-4, f"C3 {dev}: S_250k cuda_vs_eager={cu_ea_s250}")
        _record(failures, finite_s250, f"C3 {dev}: S_250k non-finite logits")
        del m_s

        # Core_88k live causality + repeat + cuda_vs_eager
        m_c = models_1_30.build_v130_model("IMM-v130-Core", "Core_88k", gates, device=dev)
        m_c.eval()
        core_a = torch.randint(1, 70, (2, 16, 6), device=dev, dtype=torch.int64, generator=g_tok)
        core_b = core_a.clone()
        core_b[:, 8:, :] = torch.randint(1, 70, (2, 8, 6), device=dev, dtype=torch.int64, generator=g_tok)
        rm_c = torch.zeros(2, 16, dtype=torch.bool, device=dev)
        with torch.no_grad():
            c_1 = m_c.forward_stream(core_a, rm_c, eager_reference=False)
            c_2 = m_c.forward_stream(core_a, rm_c, eager_reference=False)
            c_b = m_c.forward_stream(core_b, rm_c, eager_reference=False)
            c_ea = m_c.forward_stream(core_a, rm_c, eager_reference=True)
            fp_core = float((c_1[:, :8, :] - c_b[:, :8, :]).abs().amax().item())
            rep_core = float((c_1 - c_2).abs().amax().item())
            cu_ea_core = float((c_1 - c_ea).abs().mean().item())
            finite_core = bool(torch.isfinite(c_1).all().item())
        _record(failures, fp_core == 0.0, f"C3 {dev}: Core_88k future_peek={fp_core}")
        _record(failures, rep_core == 0.0, f"C3 {dev}: Core_88k repeat_diff={rep_core}")
        _record(failures, cu_ea_core <= 5e-4, f"C3 {dev}: Core_88k cuda_vs_eager={cu_ea_core}")
        _record(failures, finite_core, f"C3 {dev}: Core_88k non-finite logits")
        del m_c
        torch.cuda.empty_cache()

        gpu_reports[f"cuda:{dev_idx}"] = {
            "device": krep["device_name"],
            "capability": krep["capability"],
            "fp64_max_fwd": worst_fwd,
            "fp64_max_rel_grad": worst_rel,
            "fp64_min_cos": min_cos,
            "marshal_param_rel_grads": marshal_rel_errs,
            "j2_a1_limit": krep["j2_a1_limit"],
            "a0_4096_drift": krep["a0_4096_drift"],
            "a1e5_4096_drift": krep["a1e5_4096_drift"],
            "kernel_repeat_diff": krep["repeat_diff"],
            "no_grad_ckpt_bytes": krep["no_grad_ckpt_bytes"],
            "s250k_future_peek": fp_s250,
            "s250k_repeat_diff": rep_s250,
            "s250k_cuda_vs_eager_mean_diff": cu_ea_s250,
            "core88k_future_peek": fp_core,
            "core88k_repeat_diff": rep_core,
            "core88k_cuda_vs_eager_mean_diff": cu_ea_core,
        }

    return gpu_reports


# ==============================================================================
# C4: Stage-0 Governance (<=3 Revs, <=900s), Forensics & Hard Stop
# ==============================================================================


def check_c4_stage0_governance_and_forensics(failures: list[str]) -> dict[str, Any]:
    ledger = _strict_json_loads(LEDGER_PATH)
    probes = _strict_json_loads(PROBES_PATH)

    revs = ledger.get("revisions", [])
    rev_names = [r.get("revision") for r in revs]
    _record(failures, len(revs) <= 3 and rev_names == ["rev_0", "rev_1", "rev_2"], f"C4: unexpected revisions {rev_names}")

    sum_gpu_s = sum(float(r["rev_gpu_wall_s"]) for r in revs)
    cum_gpu_s = float(revs[-1]["cumulative_gpu_wall_s"]) if revs else -1.0
    _record(failures, abs(sum_gpu_s - cum_gpu_s) <= 1e-6, f"C4: sum_gpu_s={sum_gpu_s} != cum_gpu_s={cum_gpu_s}")
    _record(failures, round(cum_gpu_s, 2) == 827.88, f"C4: cumulative_gpu_wall_s={cum_gpu_s} (rounded={round(cum_gpu_s, 2)}) != 827.88")
    _record(failures, cum_gpu_s <= 900.0, f"C4: cumulative_gpu_wall_s={cum_gpu_s} > 900.0")
    _record(failures, all(not bool(r.get("all_probes_passed", True)) for r in revs), "C4: expected all_probes_passed == false across Stage-0")

    # Hard-stop governance flags in ledger & probes
    for tag, obj in (("ledger", ledger), ("probes", probes)):
        _record(failures, obj.get("stage1_unlocked") is False, f"C4: {tag} stage1_unlocked != false")
        _record(failures, obj.get("funnel_decision") == "STAGE0_HARD_STOP", f"C4: {tag} funnel_decision != STAGE0_HARD_STOP")
        _record(failures, obj.get("public_beat_claim") is False, f"C4: {tag} public_beat_claim != false")
        _record(failures, obj.get("is_general_model") is False, f"C4: {tag} is_general_model != false")
    _record(failures, probes.get("val_only_zero_test_access") is True, "C4: probes val_only_zero_test_access != true")
    _record(failures, probes.get("zero_eager_training") is True, "C4: probes zero_eager_training != true")
    _record(failures, probes.get("op2_absent") is True, "C4: probes op2_absent != true")
    _record(failures, probes.get("shared_layer_unified") is True, "C4: probes shared_layer_unified != true")

    # Zero unlogged Stage-0 tuning artifacts & zero Stage-1/2 pool files or checkpoints
    results_files = [p.name for p in sorted(RESULTS_SCRATCH_DIR.iterdir())] if RESULTS_SCRATCH_DIR.exists() else []
    ckpt_files = [p.name for p in sorted(CKPT_SCRATCH_DIR.iterdir())] if CKPT_SCRATCH_DIR.exists() else []
    _record(failures, len(results_files) == 0, f"C4: unexpected files in v1_30_bar_marshal_results/: {results_files}")
    _record(
        failures,
        ckpt_files == ["baseline_sha256_manifest.json"],
        f"C4: unexpected files in v1_30_bar_marshal_ckpts/: {ckpt_files}",
    )
    _record(
        failures,
        not (WORKTREE_ROOT / "v1_30_bar_marshal_results").exists(),
        "C4: unexpected v1_30_bar_marshal_results/ inside worktree",
    )
    pub_files = sorted(p.name for p in (WORKTREE_ROOT / "public" / "data" / "v1_30_bar_marshal").iterdir())
    _record(
        failures,
        pub_files == ["napkin_probes_1_30.json", "stage0_revision_ledger.json"],
        f"C4: unexpected Stage-1/2 files in public/data/v1_30_bar_marshal/: {pub_files}",
    )

    # Probe 5 full diagnostics_1_30 schema & 3-bucket sum == 1.0
    p5 = probes["probe5_val_only_benchmark"]
    p5a = p5["core_88k"]
    p5b = p5["s_250k_babilong"]

    _record(failures, p5a.get("val_only_zero_test_access") is True, "C4: 5a val_only_zero_test_access != true")
    _record(failures, p5b.get("val_only_zero_test_access") is True, "C4: 5b val_only_zero_test_access != true")

    for sk in ("S1", "S2", "S3", "S4"):
        _record(failures, sk in p5a.get("val_slices", {}), f"C4: 5a missing val_slices.{sk}")

    req_fm_keys = {
        "occ_total_mean", "occ_max_slot_mean", "c_marshal_mean", "kappa_marshal_mean",
        "gamma_vip_mean", "eta_vip_mean", "b_bar_mean", "b_open_mean", "backpressure_p_mean",
        "vip_score_fact_mean", "vip_score_distractor_mean",
        "bar_sink_share_fact_mean", "bar_sink_share_distractor_mean", "turnover_delta_mean",
    }
    req_sh_keys = {
        "write_slot_entropy_norm", "read_slot_entropy_norm", "max_slot_write_share",
        "corpus_dead_slots_frac", "dead_slots_frac", "per_trace_active_slots_mean",
        "key_offdiag_cos_rms",
    }
    for nm, sub in (("5a", p5a), ("5b", p5b)):
        _record(failures, len(sub.get("dynamics_curve", [])) >= 6, f"C4: {nm} dynamics_curve incomplete")
        fm = sub.get("fire_marshal_telemetry", {})
        sh = sub.get("slot_health", {})
        _record(failures, req_fm_keys.issubset(fm.keys()), f"C4: {nm} missing fire_marshal_telemetry keys: {req_fm_keys - set(fm.keys())}")
        _record(failures, req_sh_keys.issubset(sh.keys()), f"C4: {nm} missing slot_health keys: {req_sh_keys - set(sh.keys())}")

    et5b = p5b["error_taxonomy"]
    b1 = float(et5b["err_unwritten_or_evicted_frac"])
    b2 = float(et5b["err_slot_collision_smear_frac"])
    b3 = float(et5b["err_isolated_readout_miss_frac"])
    bucket_sum = b1 + b2 + b3
    _record(failures, abs(bucket_sum - 1.0) <= 1e-12, f"C4: 5b 3-bucket sum={bucket_sum} != 1.0")

    return {
        "revisions": rev_names,
        "revision_count": len(revs),
        "cumulative_gpu_wall_s": cum_gpu_s,
        "cumulative_gpu_wall_s_rounded": round(cum_gpu_s, 2),
        "max_gpu_wall_s": 900.0,
        "results_dir_files": results_files,
        "ckpt_dir_files": ckpt_files,
        "public_dir_files": pub_files,
        "probe5a_val_comp": float(p5a["val_composite"]),
        "probe5a_val_slices": {
            "S1": float(p5a["val_slices"]["S1"]["all"]["acc"]),
            "S2": float(p5a["val_slices"]["S2"]["all"]["acc"]),
            "S3": float(p5a["val_slices"]["S3"]["contextual"]["acc"]),
            "S4": float(p5a["val_slices"]["S4"]["pytrace_query"]["acc"]),
        },
        "probe5b_val_short": float(p5b["val_short_acc"]),
        "probe5b_3bucket": {
            "err_unwritten_or_evicted_frac": b1,
            "err_slot_collision_smear_frac": b2,
            "err_isolated_readout_miss_frac": b3,
            "sum": bucket_sum,
        },
        "probe5b_fire_marshal_telemetry": p5b["fire_marshal_telemetry"],
        "probe5b_slot_health": p5b["slot_health"],
    }


def main() -> int:
    v130_cuda.enforce_strict_fp32()
    failures: list[str] = []

    c1 = check_c1_baseline_and_governance(failures)
    gates = c1.pop("gates")
    c2 = check_c2_ast_and_unification(gates, failures)
    c3 = check_c3_live_dual_gpu(gates, failures)
    c4 = check_c4_stage0_governance_and_forensics(failures)

    audit_status = "VERIFIED_CLEAN" if len(failures) == 0 else "FAILED"
    report = {
        "stage": "v1_30_0_stage0_independent_audit",
        "POST_STAGE0_AUDIT": audit_status,
        "failures": len(failures),
        "failure_messages": failures,
        "stage1_unlocked": False,
        "funnel_decision": "STAGE0_HARD_STOP",
        "public_beat_claim": False,
        "is_general_model": False,
        "C1_baseline_governance": c1,
        "C2_ast_unification": c2,
        "C3_live_dual_gpu": c3,
        "C4_stage0_forensics": c4,
    }
    OUT_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON_PATH.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")

    c3_0 = c3.get("cuda:0", {})
    c3_1 = c3.get("cuda:1", {})
    print(f"POST_STAGE0_AUDIT={audit_status} failures={len(failures)}")
    print(f"C1 baseline={c1['matched']}/{c1['manifest_total']} dirty={c1['dirty_tracked_count']} public_beat={c1['gates_public_beat_claim']} general={c1['gates_is_general_model']}")
    print(f"C2 kernel_ast={c2['kernel_ast_violations']} models_ast={c2['models_ast_violations']} pkg_unexp={c2['pkg_unexpected_violations']} op2_absent={c2['op2_absent']} o1_h4l2={c2['o1_h4_l2_bytes']} unified={c2['shared_layer_unified']}")
    print(f"C3 cuda0 fwd={c3_0.get('fp64_max_fwd'):.3e} rel={c3_0.get('fp64_max_rel_grad'):.3e} a0={c3_0.get('a0_4096_drift',{}).get('V_mem')} vmem_e5={c3_0.get('a1e5_4096_drift',{}).get('V_mem'):.3e}")
    print(f"C3 cuda1 fwd={c3_1.get('fp64_max_fwd'):.3e} rel={c3_1.get('fp64_max_rel_grad'):.3e} a0={c3_1.get('a0_4096_drift',{}).get('V_mem')} vmem_e5={c3_1.get('a1e5_4096_drift',{}).get('V_mem'):.3e}")
    print(f"C4 revs={c4['revisions']} wall={c4['cumulative_gpu_wall_s']:.2f}s 3bucket_sum={c4['probe5b_3bucket']['sum']:.12f} stage1_unlocked=False")
    if failures:
        for msg in failures[:6]:
            print(f"FAIL: {msg}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
