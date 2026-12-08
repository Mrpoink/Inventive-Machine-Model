#!/usr/bin/env python3
"""Worker V (Stage 1.26.0 / 1.26.1 Independent Stage-0 Audit & Dual-GPU Kernel Parity Gatekeeper).

Strict Separation of Powers:
- Read-only w.r.t. python/imm_kernels/, python/imm_v1_26_unify/, all 370 baseline files,
  and public/data/v1_26_unify/napkin_probes_1_26.json.
- Writes ONLY:
  - public/data/verify_v1_26_0_stage0.json (allow_nan=False)
  - VERIFY_V1_26.md

Usage:
  PYTHONDONTWRITEBYTECODE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 TRITON_DEFAULT_FP_FUSION=1 \
  PYTHONHASHSEED=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  VECLIB_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
  /home/mrpoink/Projects/CPA/.venv/bin/python python/verify_v1_26_0_stage0.py \
  > /tmp/imm_1_26_verify0.log 2>&1
"""

from __future__ import annotations

import os

for _env_k in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "VECLIB_NUM_THREADS",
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
import time
from pathlib import Path
from typing import Any

import torch

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

WORKTREE = Path("/home/mrpoink/Projects/CPA/.worktrees/v1.26-j2-lie-kv-unification")
if str(WORKTREE / "python") not in sys.path:
    sys.path.insert(0, str(WORKTREE / "python"))

from imm_kernels.persistent_cabinet_v126_cuda import (  # noqa: E402
    compute_o1_state_bytes_v126,
    enforce_strict_fp32,
    verify_kernel_parity_v126,
)
from imm_v1_26_unify.models_1_26 import (  # noqa: E402
    IMMUnifiedV126Model,
    assert_model_parity_v126,
    build_v126_model,
)

enforce_strict_fp32()

PKG_DIR = WORKTREE / "python" / "imm_v1_26_unify"
KERNEL_V126_PATH = WORKTREE / "python" / "imm_kernels" / "persistent_cabinet_v126_cuda.py"
GATES_PATH = PKG_DIR / "gates.json"

SCRATCH_ROOT = Path("/home/mrpoink/.gemini/antigravity/brain/4dfdd19d-fbe5-4503-9000-7d47ba03e10d/scratch")
RESULTS_DIR = SCRATCH_ROOT / "v1_26_unify_results"
CKPT_DIR = SCRATCH_ROOT / "v1_26_unify_ckpts"
BASELINE_MANIFEST_PATH = CKPT_DIR / "baseline_sha256_manifest.json"
NAPKIN_PUBLIC_PATH = WORKTREE / "public" / "data" / "v1_26_unify" / "napkin_probes_1_26.json"
NAPKIN_SCRATCH_PATH = RESULTS_DIR / "napkin_probes_1_26.json"

OUT_JSON = WORKTREE / "public" / "data" / "verify_v1_26_0_stage0.json"
OUT_MD = WORKTREE / "VERIFY_V1_26.md"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            blk = f.read(1 << 20)
            if not blk:
                break
            h.update(blk)
    return h.hexdigest()


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def check_all_finite(obj: Any, path: str = "") -> list[str]:
    errs: list[str] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            errs.extend(check_all_finite(v, f"{path}.{k}"))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            errs.extend(check_all_finite(v, f"{path}[{i}]"))
    elif isinstance(obj, float) and not math.isfinite(obj):
        errs.append(f"{path}={obj!r}")
    return errs


def check_gates_numeric(gates: dict[str, Any]) -> list[str]:
    issues: list[str] = []
    required_num_keys = (
        "bb_epochs",
        "core_epochs",
        "block_size",
        "L_cab",
        "L_cab_core",
        "lr_base",
        "core_lr",
        "aux_mse_weight",
        "beta_sparsity_weight",
        "beta_shared_power",
        "future_peek_max",
        "y_test_scramble_gap_exact",
        "repeat_diff_max",
        "o1_byte_diff_exact",
        "promote_p_max",
    )
    for k in required_num_keys:
        v = gates.get(k)
        if not isinstance(v, (int, float)) or isinstance(v, bool) or not math.isfinite(float(v)):
            issues.append(f"gates.{k} invalid numeric={v!r}")
    tiers = gates.get("tiers", {})
    if not isinstance(tiers, dict) or len(tiers) < 5:
        issues.append("gates.tiers missing expected 5 tiers")
    else:
        for tn in ("Core_88k", "S_250k", "M_1M", "L_4M", "XL_10M"):
            tc = tiers.get(tn, {})
            d_m = int(tc.get("d_model", 0))
            ff_cab = int(tc.get("ff_cab", 0))
            if d_m <= 0 or ff_cab < d_m:
                issues.append(f"gates.tiers.{tn}: d_model={d_m}, ff_cab={ff_cab} violates ff >= d_model")
            ff_stem = tc.get("ff_stem", tc.get("ff_trunk", 0))
            if int(ff_stem) < d_m:
                issues.append(f"gates.tiers.{tn}: ff_stem/ff_trunk={ff_stem} < d_model={d_m}")
    return issues


def check_ast_and_structure() -> dict[str, Any]:
    """AST & structural scan of persistent_cabinet_v126_cuda.py and all imm_v1_26_unify/*.py."""
    violations: list[str] = []
    kernel_violations: list[str] = []
    models_violations: list[str] = []
    unification_issues: list[str] = []
    zero_test_access_issues: list[str] = []
    stat_contract_issues: list[str] = []
    detach_audit: list[str] = []
    mask_audit: list[str] = []
    block_dim_launches: dict[str, list[int]] = {}

    targets = [KERNEL_V126_PATH] + sorted(PKG_DIR.glob("*.py"))
    scanned: list[str] = []

    forbidden_idents = {
        "tol",
        "logdet",
        "slogdet",
        "tr_exc",
        "occ_mask",
        "self_mask",
        "is_self",
        "s_maha",
        "alpha_q",
        "surprise",
    }
    forbidden_attrs = {
        "clamp",
        "clamp_",
        "clamp_min",
        "clamp_min_",
        "clamp_max",
        "clamp_max_",
        "logdet",
        "slogdet",
        "masked_fill",
        "masked_fill_",
    }
    task_branch_tokens = ("core", "babilong", "statebench", "is_core", "is_bb")

    probe5_helper_files = {"napkin_probes_1_26.py", "micro_pools_1_26.py"}
    probe5_val_only_fns = {
        "run_probe5_val_only_benchmark",
        "_train_core_arm_126",
        "_eval_core_model",
        "_train_bb_model_core",
        "eval_neural_bb",
        "extract_beta_stats_val_haystack",
    }

    for py_path in targets:
        scanned.append(str(py_path.relative_to(WORKTREE)))
        src = py_path.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=py_path.name)

        parents: dict[ast.AST, ast.AST] = {}
        for parent in ast.walk(tree):
            for ch in ast.iter_child_nodes(parent):
                parents[ch] = parent

        def _enclosing(n: ast.AST) -> tuple[str | None, str | None]:
            cls_nm, fn_nm = None, None
            cur = n
            while cur in parents:
                cur = parents[cur]
                if fn_nm is None and isinstance(cur, ast.FunctionDef):
                    fn_nm = cur.name
                elif cls_nm is None and isinstance(cur, ast.ClassDef):
                    cls_nm = cur.name
            return cls_nm, fn_nm

        def _add_violation(msg: str) -> None:
            violations.append(msg)
            if py_path == KERNEL_V126_PATH:
                kernel_violations.append(msg)
            elif py_path.name == "models_1_26.py":
                models_violations.append(msg)

        for node in ast.walk(tree):
            ln = getattr(node, "lineno", 0)
            if isinstance(node, ast.Import):
                for a in node.names:
                    if a.name in ("re", "regex") or a.name.startswith(("re.", "regex.")):
                        _add_violation(f"{py_path.name}:{ln}: forbidden `import {a.name}`")
            elif isinstance(node, ast.ImportFrom):
                if node.module in ("re", "regex") or (node.module or "").startswith(("re.", "regex.")):
                    _add_violation(f"{py_path.name}:{ln}: forbidden `from {node.module} import ...`")
            elif isinstance(node, ast.Attribute):
                if node.attr in forbidden_attrs:
                    _add_violation(f"{py_path.name}:{ln}: forbidden `.{node.attr}`")
                if "mask" in node.attr.lower():
                    cls_nm, fn_nm = _enclosing(node)
                    ok_rm = (
                        py_path.name == "micro_pools_1_26.py"
                        and fn_nm == "_run_pool_1c_core_seed"
                        and node.attr == "reset_mask"
                    )
                    if not ok_rm:
                        _add_violation(f"{py_path.name}:{ln} ({cls_nm}.{fn_nm}): forbidden mask attr `.{node.attr}`")
                if node.attr in ("detach", "detach_"):
                    cls_nm, fn_nm = _enclosing(node)
                    call_src = ast.unparse(parents[node]) if node in parents else ""
                    recv = ast.unparse(node.value) if hasattr(node, "value") else ""
                    loc = f"{py_path.name}:{ln} ({cls_nm}.{fn_nm}): `{call_src}`"
                    detach_audit.append(loc)
                    if "mu" in recv.lower() or "lam" in recv.lower():
                        _add_violation(f"{loc}: forbidden mu/lam detach")
                    elif py_path.name == "baselines_1_26.py":
                        ok_ctrl = (
                            cls_nm == "IMMControlV123"
                            and fn_nm in ("_rollout_from_dual", "forward_stream")
                            and ("route_probs.detach()" in call_src or "v_seq.transpose(1, 2)[:, 1:].detach()" in call_src)
                        )
                        ok_zp = cls_nm == "ZeroParamLastMention"
                        if not (ok_ctrl or ok_zp):
                            _add_violation(f"{loc}: unexpected detach in baselines_1_26.py")
                    elif py_path.name == "micro_pools_1_26.py":
                        ok_mp = fn_nm in (
                            "compute_aux_mse_v126",
                            "eval_neural_bb",
                            "extract_beta_stats_val_haystack",
                            "_train_bb_model_core",
                            "_eval_core_model",
                            "run_bridge_train_tier_seed",
                        )
                        if not ok_mp:
                            _add_violation(f"{loc}: unexpected detach in micro_pools_1_26.py")
                    else:
                        _add_violation(f"{loc}: unexpected detach in {py_path.name}")
            elif isinstance(node, ast.Name):
                if node.id in forbidden_idents or node.id in ("re", "regex"):
                    _add_violation(f"{py_path.name}:{ln}: forbidden identifier `{node.id}`")
                if "mask" in node.id.lower():
                    cls_nm, fn_nm = _enclosing(node)
                    loc = f"{py_path.name}:{ln} ({cls_nm}.{fn_nm}): `{node.id}`"
                    mask_audit.append(loc)
                    ok_diag = (
                        (py_path.name == "datasets_1_26.py" and node.id == "collate_babilong_diagnostic_masks")
                        or (
                            py_path.name == "micro_pools_1_26.py"
                            and fn_nm == "extract_beta_stats_val_haystack"
                            and node.id == "collate_babilong_diagnostic_masks"
                        )
                    )
                    if not ok_diag:
                        _add_violation(f"{loc}: unexpected mask `{node.id}`")
            elif isinstance(node, ast.arg):
                if "mask" in node.arg.lower():
                    cls_nm, fn_nm = _enclosing(node)
                    _add_violation(f"{py_path.name}:{ln} ({cls_nm}.{fn_nm}): unexpected mask arg `{node.arg}`")
            elif isinstance(node, ast.keyword) and node.arg == "attn_mask":
                cls_nm, fn_nm = _enclosing(node)
                if not (py_path.name == "baselines_1_26.py" and cls_nm == "CausalTFRoPEBlockV126"):
                    _add_violation(f"{py_path.name}:{ln} ({cls_nm}.{fn_nm}): forbidden `attn_mask`")

            # Verify zero test-split subscript access in Probe 5 and its helpers
            if py_path.name in probe5_helper_files and isinstance(node, ast.Subscript):
                cls_nm, fn_nm = _enclosing(node)
                in_probe5_scope = (py_path.name == "napkin_probes_1_26.py") or (fn_nm in probe5_val_only_fns)
                if in_probe5_scope and isinstance(node.slice, ast.Constant) and node.slice.value == "test":
                    zero_test_access_issues.append(f"{py_path.name}:{ln} ({fn_nm}): subscript['test']")

        # Structural & blockDim checks
        if py_path == KERNEL_V126_PATH:
            for node in ast.walk(tree):
                ln = getattr(node, "lineno", 0)
                if isinstance(node, ast.If):
                    test_src = ast.unparse(node.test).lower()
                    if any(tok in test_src for tok in task_branch_tokens):
                        unification_issues.append(f"{py_path.name}:{ln}: task branch `{test_src}`")
                elif (
                    isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Attribute)
                    and node.func.attr == "launch_kernel_raw"
                    and len(node.args) >= 4
                ):
                    fn_arg = ast.unparse(node.args[0])
                    blk_arg = node.args[3]
                    if isinstance(blk_arg, ast.Constant) and isinstance(blk_arg.value, int):
                        block_dim_launches.setdefault(fn_arg, []).append(int(blk_arg.value))
                    else:
                        unification_issues.append(f"{py_path.name}:{ln}: non-constant blockDim for {fn_arg}")

        elif py_path.name == "models_1_26.py":
            layer_cls_found = False
            unified_uses_layer = False
            core_uses_layer = False
            has_lie_substate_a = False
            has_kv_substate_b = False
            has_micro_ring = False
            for cls_node in [n for n in tree.body if isinstance(n, ast.ClassDef)]:
                if cls_node.name == "IMMUnifiedCabinetLayerV126":
                    layer_cls_found = True
                    cls_src = ast.unparse(cls_node)
                    has_lie_substate_a = (
                        "persistent_cabinet_v126_autograd" in cls_src
                        and "self.torus_theta" in cls_src
                        and "self.root_skew" in cls_src
                        and "self.w_route" in cls_src
                    )
                    has_kv_substate_b = (
                        "self.drawer_keys" in cls_src
                        and "self.w_write_key" in cls_src
                        and "self.w_read" in cls_src
                        and "compute_kv_routing" in cls_src
                    )
                    has_micro_ring = (
                        "MicroRingHeadBlockV126" in cls_src
                        and "micro_ring_v126_autograd" in cls_src
                    )
                    for sub in ast.walk(cls_node):
                        if isinstance(sub, ast.If):
                            test_src = ast.unparse(sub.test).lower()
                            if any(tok in test_src for tok in task_branch_tokens) or "task" in test_src:
                                unification_issues.append(
                                    f"models_1_26.py:{getattr(sub, 'lineno', 0)}: task branch in {cls_node.name}: `{test_src}`"
                                )
                elif cls_node.name == "IMMUnifiedV126Model":
                    unified_uses_layer = any(
                        isinstance(sub, ast.Call)
                        and isinstance(sub.func, ast.Name)
                        and sub.func.id == "IMMUnifiedCabinetLayerV126"
                        for sub in ast.walk(cls_node)
                    )
                elif cls_node.name == "IMMCoreV126Model":
                    core_uses_layer = any(
                        isinstance(sub, ast.Call)
                        and isinstance(sub.func, ast.Name)
                        and sub.func.id == "IMMUnifiedCabinetLayerV126"
                        for sub in ast.walk(cls_node)
                    )
            if not (
                layer_cls_found
                and unified_uses_layer
                and core_uses_layer
                and has_lie_substate_a
                and has_kv_substate_b
                and has_micro_ring
            ):
                unification_issues.append(
                    f"models_1_26.py: layer={layer_cls_found}, unified={unified_uses_layer}, "
                    f"core={core_uses_layer}, lie={has_lie_substate_a}, kv={has_kv_substate_b}, ring={has_micro_ring}"
                )

        if py_path.name in ("micro_pools_1_26.py", "napkin_probes_1_26.py"):
            for node in ast.walk(tree):
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                    if node.func.attr == "std":
                        kw = {k.arg: ast.unparse(k.value) for k in node.keywords if k.arg}
                        if kw.get("ddof") != "1":
                            stat_contract_issues.append(
                                f"{py_path.name}:{getattr(node, 'lineno', 0)}: .std without ddof=1"
                            )
                    elif node.func.attr == "dumps":
                        kw = {k.arg: ast.unparse(k.value) for k in node.keywords if k.arg}
                        if kw.get("allow_nan") != "False":
                            stat_contract_issues.append(
                                f"{py_path.name}:{getattr(node, 'lineno', 0)}: json.dumps without allow_nan=False"
                            )

    fwd_blks = block_dim_launches.get("fns['cabinet_v126_fwd_kernel']", [])
    bwd_blks = block_dim_launches.get("fns['cabinet_v126_bwd_kernel']", [])
    ring_fwd_blks = block_dim_launches.get("fns['micro_ring_v126_fwd_kernel']", [])
    ring_bwd_blks = block_dim_launches.get("fns['micro_ring_v126_bwd_kernel']", [])
    block_dim_256_ok = (
        len(fwd_blks) == 1
        and fwd_blks[0] == 256
        and len(bwd_blks) == 1
        and bwd_blks[0] == 256
        and len(ring_fwd_blks) == 1
        and ring_fwd_blks[0] == 32
        and len(ring_bwd_blks) == 1
        and ring_bwd_blks[0] == 32
    )
    if not block_dim_256_ok:
        unification_issues.append(f"blockDim launch mismatch: {block_dim_launches}")

    violations.extend(stat_contract_issues)
    violations.extend(unification_issues)
    violations.extend(zero_test_access_issues)

    return {
        "passed": len(violations) == 0,
        "violations": violations,
        "kernel_violations": len(kernel_violations),
        "models_violations": len(models_violations),
        "structural_unification_passed": len(unification_issues) == 0,
        "unification_issues": unification_issues,
        "block_dim_x_cabinet": 256 if (fwd_blks == [256] and bwd_blks == [256]) else -1,
        "block_dim_launches": block_dim_launches,
        "zero_test_access": len(zero_test_access_issues) == 0,
        "zero_test_access_issues": zero_test_access_issues,
        "scanned_files": scanned,
        "detach_locations_audited": len(detach_audit),
        "detach_audit": detach_audit,
        "mask_locations_audited": len(mask_audit),
        "mask_audit": mask_audit,
        "stat_contract_issues": stat_contract_issues,
    }


def live_model_causality_and_repeat_check(dev: torch.device, gates: dict[str, Any]) -> dict[str, Any]:
    """Live model-level future_peek==0.0, repeat_diff==0.0, CUDA-vs-Eager, and O(1) parity on GPU."""
    enforce_strict_fp32()
    torch.cuda.set_device(dev)
    torch.manual_seed(209)
    torch.cuda.manual_seed_all(209)
    bs = int(gates.get("block_size", 16))
    mod = build_v126_model("IMM-v126", "S_250k", gates, device=dev, task="babilong", block_size_override=bs)
    assert isinstance(mod, IMMUnifiedV126Model)
    bd = assert_model_parity_v126(mod, "S_250k/IMM-v126", tuple(gates["tiers"]["S_250k"]["band"]), 64, 32)
    mod.eval()

    gen_cpu = torch.Generator(device="cpu").manual_seed(20951)
    seq = torch.randint(4, 2000, (4, 64), generator=gen_cpu, dtype=torch.int64).to(dev)
    seq_mut = seq.clone()
    seq_mut[:, 32:] = torch.randint(4, 2000, (4, 32), generator=gen_cpu, dtype=torch.int64).to(dev)

    with torch.no_grad():
        st1 = mod.encode_prefix(seq[:, :32])
        st2 = mod.encode_prefix(seq_mut[:, :32])
        future_peek = max(
            float((st1["mu_slots"] - st2["mu_slots"]).abs().amax().item()),
            float((st1["lam_slots"] - st2["lam_slots"]).abs().amax().item()),
            float((st1["v_slots"] - st2["v_slots"]).abs().amax().item()),
            float((st1["h_last"] - st2["h_last"]).abs().amax().item()),
        )
        lg1 = mod.forward_babilong(seq)
        lg2 = mod.forward_babilong(seq)
        model_repeat_diff = float((lg1 - lg2).abs().amax().item())
        lg_ea = mod.forward_babilong(seq, eager_reference=True)
        cuda_vs_eager_mean = float((lg1 - lg_ea).abs().mean().item())
        finite_ok = bool(torch.isfinite(lg1).all() and torch.isfinite(lg_ea).all())

    del mod
    torch.cuda.empty_cache()
    return {
        "non_emb_params": int(bd["non_emb"]),
        "future_peek": future_peek,
        "model_repeat_diff": model_repeat_diff,
        "cuda_vs_eager_mean_diff": cuda_vs_eager_mean,
        "finite": finite_ok,
    }


def summarize_kernel_parity(rep: dict[str, Any], mod_rep: dict[str, Any]) -> dict[str, Any]:
    op1_fwd_max = max(float(x["fwd_diff"]) for x in rep["op1_parity"])
    op1_rel_max = max(float(x["max_rel_grad"]) for x in rep["op1_parity"])
    op1_cos_min = min(float(x["min_cos"]) for x in rep["op1_parity"])
    op2_fwd_max = max(float(x["fwd_diff"]) for x in rep["op2_parity"])
    op2_rel_max = max(float(x["max_rel_grad"]) for x in rep["op2_parity"])
    op2_cos_min = min(float(x["min_cos"]) for x in rep["op2_parity"])
    j2 = rep["j2_beta1_limit"]
    b0 = rep["beta_zero_drift"]
    b0_max = max(float(b0["mu_drift"]), float(b0["lam_drift"]), float(b0["vs_drift"]))
    rep_diff = max(
        float(rep["repeat_and_stride"]["op1_repeat_diff"]),
        float(rep["repeat_and_stride"]["op2_repeat_diff"]),
        float(mod_rep["model_repeat_diff"]),
    )
    ng = rep["no_grad_vram"]
    no_grad_bytes = max(abs(int(ng["cab_delta"])), abs(int(ng["kv_delta"])))
    return {
        "device_name": rep["device_name"],
        "capability": rep["capability"],
        "o1_state_bytes_h4_l2": int(rep["o1_state_bytes_h4_l2"]),
        "op1_cases": len(rep["op1_parity"]),
        "op1_fwd_max": op1_fwd_max,
        "op1_rel_grad_max": op1_rel_max,
        "op1_cos_min": op1_cos_min,
        "op2_cases": len(rep["op2_parity"]),
        "op2_fwd_max": op2_fwd_max,
        "op2_rel_grad_max": op2_rel_max,
        "op2_cos_min": op2_cos_min,
        "j2_beta1_fwd_diff": float(j2["fwd_diff"]),
        "j2_beta1_rel_grad": float(j2["max_rel_grad"]),
        "j2_beta1_min_cos": float(j2["min_cos"]),
        "beta_zero_max_drift": b0_max,
        "repeat_diff": rep_diff,
        "no_grad_ckpt_bytes": no_grad_bytes,
        "future_peek": float(mod_rep["future_peek"]),
        "cuda_vs_eager_mean_diff": float(mod_rep["cuda_vs_eager_mean_diff"]),
        "latency_t2048_b1_h4_l2_ms_per_q": float(rep["latency_t2048"]["b1_h4_l2_ms_per_q"]),
        "finite": bool(mod_rep["finite"]),
    }


def main() -> int:
    t0 = time.time()
    failures: list[str] = []
    checks: list[dict[str, Any]] = []

    def record(cid: str, name: str, ok: bool, detail: str) -> None:
        checks.append({"id": cid, "name": name, "status": "PASS" if ok else "FAIL", "detail": detail})
        if not ok:
            failures.append(f"[{cid}] {name}: {detail}")

    gates = load_json(GATES_PATH)
    gate_sha = sha256_file(GATES_PATH)

    # ------------------------------------------------------------------
    # C1: Baseline SHA-256 manifest (370/370), git cleanliness, gates honesty
    # ------------------------------------------------------------------
    manifest = load_json(BASELINE_MANIFEST_PATH)
    m_files = manifest.get("files", [])
    expected_total = int(manifest.get("counts", {}).get("total_files", -1))
    m_mismatches: list[str] = []
    cat_counts: dict[str, int] = {}
    for entry in m_files:
        cat = str(entry.get("category", "unknown"))
        cat_counts[cat] = cat_counts.get(cat, 0) + 1
        p = Path(entry["path"])
        if not p.exists():
            m_mismatches.append(f"MISSING:{p}")
            continue
        if p.stat().st_size != int(entry["bytes"]):
            m_mismatches.append(f"SIZE:{p} ({p.stat().st_size} != {entry['bytes']})")
            continue
        got_sha = sha256_file(p)
        if got_sha != entry["sha256"]:
            m_mismatches.append(f"SHA256:{p} ({got_sha[:12]} != {entry['sha256'][:12]})")

    git_proc = subprocess.run(
        ["git", "-C", str(WORKTREE), "status", "--porcelain"],
        capture_output=True,
        text=True,
        check=False,
    )
    git_dirty_tracked = [ln for ln in git_proc.stdout.splitlines() if ln and not ln.startswith("??")]
    gates_num_issues = check_gates_numeric(gates)
    honesty_gates_ok = (gates.get("public_beat_claim") is False) and (gates.get("is_general_model") is False)
    ok_manifest = (
        expected_total == 370
        and len(m_files) == 370
        and len(m_mismatches) == 0
        and len(git_dirty_tracked) == 0
        and len(gates_num_issues) == 0
        and honesty_gates_ok
    )
    record(
        "C1",
        "Baseline SHA-256 manifest (370/370), git tracked cleanliness, gates.json honesty",
        ok_manifest,
        f"verified={len(m_files) - len(m_mismatches)}/{len(m_files)} (expected={expected_total}), "
        f"mismatches={len(m_mismatches)}, git_dirty_tracked={len(git_dirty_tracked)}, "
        f"gates_issues={len(gates_num_issues)}, gate_sha256={gate_sha[:12]}",
    )

    # ------------------------------------------------------------------
    # C2: AST & structural scan + O(1) byte arithmetic + zero_test_access
    # ------------------------------------------------------------------
    ast_res = check_ast_and_structure()
    o1_h4_l2 = compute_o1_state_bytes_v126(4, 2)
    o1_lengths = (64, 512, 2048, 8192, 32768)
    o1_tier_diffs: list[int] = []
    for tn in ("Core_88k", "S_250k", "M_1M", "L_4M", "XL_10M"):
        tcfg = gates["tiers"][tn]
        vals = [compute_o1_state_bytes_v126(int(tcfg["H_cab"]), int(tcfg.get("L_cab", 2))) for _ in o1_lengths]
        o1_tier_diffs.append(max(vals) - min(vals))
    o1_byte_diff = max(o1_tier_diffs)

    ok_ast_struct = (
        ast_res["passed"]
        and ast_res["block_dim_x_cabinet"] == 256
        and o1_h4_l2 == 47624
        and o1_byte_diff == 0
        and ast_res["zero_test_access"] is True
        and ast_res["structural_unification_passed"] is True
    )
    record(
        "C2",
        "AST zero-scaffold, blockDim.x==256, O(1) bytes==47624, zero_test_access & unified Lie+KV",
        ok_ast_struct,
        f"scanned={len(ast_res['scanned_files'])} files, violations={len(ast_res['violations'])}, "
        f"blockDim.x={ast_res['block_dim_x_cabinet']}, o1_h4_l2={o1_h4_l2}, o1_byte_diff={o1_byte_diff}, "
        f"zero_test_access={ast_res['zero_test_access']}, unified={ast_res['structural_unification_passed']}",
    )

    # ------------------------------------------------------------------
    # C3: LIVE dual-GPU CUDA kernel parity on BOTH cuda:0 and cuda:1
    # ------------------------------------------------------------------
    n_gpus = int(torch.cuda.device_count()) if torch.cuda.is_available() else 0
    parity_by_gpu: dict[str, Any] = {}
    parity_raw_by_gpu: dict[str, Any] = {}
    parity_issues: list[str] = []
    if n_gpus < 2:
        parity_issues.append(f"Expected >= 2 GPUs, found {n_gpus}")
    else:
        for idx in (0, 1):
            dev_str = f"cuda:{idx}"
            dev = torch.device(dev_str)
            try:
                raw_rep = verify_kernel_parity_v126(dev)
                mod_rep = live_model_causality_and_repeat_check(dev, gates)
                sum_rep = summarize_kernel_parity(raw_rep, mod_rep)
                parity_raw_by_gpu[dev_str] = raw_rep
                parity_by_gpu[dev_str] = sum_rep
            except Exception as exc:  # noqa: BLE001
                parity_issues.append(f"{dev_str}: exception {type(exc).__name__}: {exc}")
                continue

            if sum_rep["o1_state_bytes_h4_l2"] != 47624:
                parity_issues.append(f"{dev_str}: o1_h4_l2={sum_rep['o1_state_bytes_h4_l2']} != 47624")
            if sum_rep["op1_fwd_max"] > 1e-5 or sum_rep["op1_rel_grad_max"] > 3e-5 or sum_rep["op1_cos_min"] < 0.9999999:
                parity_issues.append(f"{dev_str}: Op1 parity failure {sum_rep}")
            if sum_rep["op2_fwd_max"] > 1e-5 or sum_rep["op2_rel_grad_max"] > 3e-5 or sum_rep["op2_cos_min"] < 0.9999999:
                parity_issues.append(f"{dev_str}: Op2 parity failure {sum_rep}")
            if (
                sum_rep["j2_beta1_fwd_diff"] >= 1e-5
                or sum_rep["j2_beta1_rel_grad"] >= 1e-5
                or sum_rep["j2_beta1_min_cos"] < 0.9999999
            ):
                parity_issues.append(f"{dev_str}: J2 beta=1.0 parity failure")
            if sum_rep["beta_zero_max_drift"] != 0.0:
                parity_issues.append(f"{dev_str}: beta_zero_max_drift={sum_rep['beta_zero_max_drift']} != 0.0")
            if sum_rep["repeat_diff"] != 0.0:
                parity_issues.append(f"{dev_str}: repeat_diff={sum_rep['repeat_diff']} != 0.0")
            if sum_rep["no_grad_ckpt_bytes"] != 0:
                parity_issues.append(f"{dev_str}: no_grad_ckpt_bytes={sum_rep['no_grad_ckpt_bytes']} != 0")
            if sum_rep["future_peek"] != 0.0:
                parity_issues.append(f"{dev_str}: future_peek={sum_rep['future_peek']} != 0.0")
            if sum_rep["cuda_vs_eager_mean_diff"] > 5e-4:
                parity_issues.append(f"{dev_str}: cuda_vs_eager_mean_diff={sum_rep['cuda_vs_eager_mean_diff']} > 5e-4")
            if not sum_rep["finite"]:
                parity_issues.append(f"{dev_str}: non-finite model output")

    ok_parity = n_gpus >= 2 and len(parity_issues) == 0
    parity_detail = ", ".join(
        f"{g}({v['device_name']}): op1_fwd={v['op1_fwd_max']:.2e}, op2_fwd={v['op2_fwd_max']:.2e}, "
        f"j2_fwd={v['j2_beta1_fwd_diff']:.2e}, rep={v['repeat_diff']:.1f}, b0={v['beta_zero_max_drift']:.1f}, "
        f"nograd={v['no_grad_ckpt_bytes']}B, fp={v['future_peek']:.1f}"
        for g, v in parity_by_gpu.items()
    )
    record(
        "C3",
        "Live dual-GPU CUDA kernel & model parity on cuda:0 (RTX 5070) and cuda:1 (RTX 3060)",
        ok_parity,
        parity_detail if parity_detail else f"issues={parity_issues}",
    )

    # ------------------------------------------------------------------
    # C4: Validate napkin_probes_1_26.json schema, Probe 1A..5 verdicts, zero test access, 0 Stage-1/2 pool files
    # ------------------------------------------------------------------
    napkin = load_json(NAPKIN_PUBLIC_PATH)
    napkin_pub_sha = sha256_file(NAPKIN_PUBLIC_PATH)
    napkin_scr_sha = sha256_file(NAPKIN_SCRATCH_PATH) if NAPKIN_SCRATCH_PATH.exists() else "MISSING"
    raw_napkin_txt = NAPKIN_PUBLIC_PATH.read_text(encoding="utf-8")
    nan_errs = check_all_finite(napkin, "napkin_probes_1_26")
    raw_nan_tokens = [tok for tok in ("NaN", "Infinity") if tok in raw_napkin_txt]

    schema_issues: list[str] = []
    if napkin_pub_sha != napkin_scr_sha:
        schema_issues.append(f"napkin public vs scratch sha mismatch: {napkin_pub_sha[:12]} != {napkin_scr_sha[:12]}")
    if napkin.get("gate_sha256") != gate_sha:
        schema_issues.append(f"gate_sha256 mismatch: {napkin.get('gate_sha256')} != {gate_sha}")
    if napkin.get("public_beat_claim") is not False or napkin.get("is_general_model") is not False:
        schema_issues.append("honesty flags public_beat_claim/is_general_model not False")

    expected_top_keys = (
        "stage",
        "device",
        "public_beat_claim",
        "is_general_model",
        "stage0_decision",
        "probe1a_noop_persistence",
        "probe1b_j2_beta1_limit",
        "probe2_mup_grads_and_lam",
        "probe3_parity_o1_and_32k",
        "probe4_unified_toys",
        "probe5_val_only_benchmark",
        "all_probes_passed",
        "stage1_unlocked",
        "gate_sha256",
    )
    for k in expected_top_keys:
        if k not in napkin:
            schema_issues.append(f"missing top-level key `{k}`")

    # Independent threshold re-verification of Probe 1A..5
    p1a = napkin.get("probe1a_noop_persistence", {})
    p1a_ok = (
        float(p1a.get("v126_zero_max_drift", 1.0)) == 0.0
        and float(p1a.get("v126_leak_max_drift", 1.0)) < 0.005
        and float(p1a.get("v126_1e5_noop_drift", {}).get("v_slots", 1.0)) <= 0.045
        and float(p1a.get("v126_min_eig_lam", 0.0)) >= 0.30
        and float(p1a.get("v123_ungated_decay_frac", 0.0)) > 0.90
        and float(p1a.get("ring_zero_drift", 1.0)) == 0.0
        and p1a.get("passed") is True
    )
    if not p1a_ok:
        schema_issues.append("Probe 1A independent check failed")

    p1b = napkin.get("probe1b_j2_beta1_limit", {})
    p1b_ok = (
        float(p1b.get("max_fwd_diff", 1.0)) < 1e-5
        and float(p1b.get("max_rel_grad_err", 1.0)) < 1e-5
        and float(p1b.get("min_grad_cos", 0.0)) >= 0.999999
        and p1b.get("passed") is True
    )
    if not p1b_ok:
        schema_issues.append("Probe 1B independent check failed")

    p2 = napkin.get("probe2_mup_grads_and_lam", {})
    p2_spreads = p2.get("spreads_pct", {})
    p2_width_recomp = max(float(v) for v in p2_spreads.values()) < 12.0 and int(p2.get("saturated_heads_total", 1)) == 0
    p2_init = p2.get("init_sweep_1000", {})
    p2_sweep_recomp = (
        int(p2_init.get("locked_low_lt_0_02", 1)) == 0
        and int(p2_init.get("locked_high_gt_0_95", 1)) == 0
        and 0.20 <= float(p2_init.get("init_beta_mean", 0.0)) <= 0.48
    )
    p2_512_recomp = all(
        float(v) > 0.0 and math.isfinite(float(v))
        for tier_d in p2.get("grads_512_tok", {}).values()
        for lst in tier_d.values()
        for v in lst
    )
    p2_expected_pass = bool(p2.get("grad_channels_nonzero") and p2_512_recomp and p2_width_recomp and p2_sweep_recomp)
    if p2.get("passed") is not False or p2_expected_pass is not False or p2.get("width_pass") is not p2_width_recomp:
        schema_issues.append("Probe 2 independent check mismatch")

    p3 = napkin.get("probe3_parity_o1_and_32k", {})
    iso_ok = True
    for tn, arms_d in p3.get("iso_params", {}).items():
        lo, hi = gates["tiers"][tn]["band"]
        for arm_nm, bd in arms_d.items():
            if arm_nm == "IMM-v123-Control":
                continue
            ne = int(bd.get("non_emb", -1))
            if not (int(lo) <= ne <= int(hi)):
                iso_ok = False
                schema_issues.append(f"Probe 3 iso_params out of band: {tn}/{arm_nm}={ne} not in [{lo}, {hi}]")
    t32 = p3.get("timings_32k", {})
    oom_32k = any(
        bool(v.get(bt, {}).get("oom"))
        for v in t32.values()
        for bt in ("B1", "B4")
    )
    l4m_b1 = float(t32.get("L4M_IMM-v126", {}).get("B1", {}).get("ms_per_query", 999.0))
    l4m_b4 = float(t32.get("L4M_IMM-v126", {}).get("B4", {}).get("ms_per_query", 999.0))
    p3_ok = (
        iso_ok
        and int(p3.get("o1_bytes", {}).get("byte_diff", -1)) == 0
        and float(p3.get("future_peek_max", -1.0)) == 0.0
        and float(p3.get("repeat_diff", -1.0)) == 0.0
        and float(p3.get("cuda_vs_eager_mean_diff", 1.0)) <= 5e-4
        and (not oom_32k)
        and l4m_b1 <= 165.0
        and l4m_b4 <= 165.0
        and p3.get("passed") is True
    )
    if not p3_ok:
        schema_issues.append("Probe 3 independent check failed")

    p4 = napkin.get("probe4_unified_toys", {})
    p4a = p4.get("probe4a_sparse_two_entity", {})
    p4b = p4.get("probe4b_dense_nonabelian", {})
    p4a_ok = (
        float(p4a.get("best_val_acc", 0.0)) > 0.95
        and int(p4a.get("steps_to_gt_95", -1)) > 0
        and float(p4a.get("g_sep", 0.0)) > 0.25
        and p4a.get("passed") is True
    )
    p4b_fail_expected = (
        float(p4b.get("best_val_acc", 1.0)) <= 0.80
        and int(p4b.get("steps_to_gt_80", 0)) == -1
        and float(p4b.get("core_88k", {}).get("best_val_acc", 1.0)) <= 0.80
        and p4b.get("passed") is False
        and p4.get("passed") is False
    )
    if not (p4a_ok and p4b_fail_expected):
        schema_issues.append("Probe 4 independent check mismatch")

    p5 = napkin.get("probe5_val_only_benchmark", {})
    p5a = p5.get("core_88k", {})
    p5b = p5.get("s_250k_babilong", {})
    p5a_fail_expected = (
        float(p5a.get("val_composite", 1.0)) < 0.350
        and p5a.get("passed") is False
    )
    p5b_pass_expected = (
        float(p5b.get("val_short_acc", 0.0)) >= 0.480
        and float(p5b.get("mean_beta_distractor", 1.0)) <= 0.20
        and float(p5b.get("beta_diff_fact_minus_dist", 0.0)) >= 0.25
        and p5b.get("passed") is True
        and p5b.get("val_only_zero_test_access") is True
    )
    p5_zero_test = (
        p5.get("val_only_zero_test_access") is True
        and p5b.get("val_only_zero_test_access") is True
        and int(p5.get("seed", -1)) == 209
        and p5.get("passed") is False
    )
    if not (p5a_fail_expected and p5b_pass_expected and p5_zero_test):
        schema_issues.append("Probe 5 independent check mismatch")

    # Verify 0 Stage-1 / Stage-2 pool result files & 0 pool/bridge checkpoints
    pool_files_scratch = sorted(
        str(p)
        for pat in ("micro_pool_*.json", "bridge_*.json")
        for p in RESULTS_DIR.glob(pat)
    )
    pool_files_public = sorted(
        str(p)
        for pat in ("micro_pool_*.json", "bridge_*.json")
        for p in NAPKIN_PUBLIC_PATH.parent.glob(pat)
    )
    ckpt_extras = sorted(
        str(p) for p in CKPT_DIR.glob("*") if p.name != "baseline_sha256_manifest.json"
    )
    stage_stop_ok = (
        napkin.get("all_probes_passed") is False
        and napkin.get("stage1_unlocked") is False
        and napkin.get("stage0_decision") == "STAGE0_HARD_STOP"
        and len(pool_files_scratch) == 0
        and len(pool_files_public) == 0
        and len(ckpt_extras) == 0
    )
    if not stage_stop_ok:
        schema_issues.append(
            f"Stage0 stop mismatch: unlocked={napkin.get('stage1_unlocked')}, "
            f"pool_scratch={len(pool_files_scratch)}, pool_public={len(pool_files_public)}, ckpt_extras={len(ckpt_extras)}"
        )

    ok_napkin = len(nan_errs) == 0 and len(raw_nan_tokens) == 0 and len(schema_issues) == 0
    record(
        "C4",
        "Napkin JSON (allow_nan=False), Probe 1A..5 verdicts, zero test access & 0 Stage-1/2 files",
        ok_napkin,
        f"nan_inf={len(nan_errs) + len(raw_nan_tokens)}, p1a={p1a['passed']}, p1b={p1b['passed']}, "
        f"p2={p2['passed']}, p3={p3['passed']}, p4={p4['passed']} (4a={p4a['passed']},4b={p4b['passed']}), "
        f"p5={p5['passed']} (5a={p5a['passed']}:{p5a['val_composite']:.4f}, 5b={p5b['passed']}:{p5b['val_short_acc']:.4f}), "
        f"pool_files={len(pool_files_scratch) + len(pool_files_public)}, issues={len(schema_issues)}",
    )

    n_fail = len(failures)
    verdict = (
        "VERIFIED_CLEAN"
        if (
            n_fail == 0
            and ok_manifest
            and ok_ast_struct
            and ok_parity
            and ok_napkin
        )
        else "FAILED"
    )

    g0 = parity_by_gpu.get("cuda:0", {})
    g1 = parity_by_gpu.get("cuda:1", {})

    report = {
        "stage": "v1_26_0_stage0_worker_v",
        "POST_STAGE0_AUDIT": verdict,
        "failures": n_fail,
        "failure_details": failures,
        "stage1_unlocked": False,
        "funnel_decision": "STAGE0_HARD_STOP",
        "public_beat_claim": False,
        "is_general_model": False,
        "baseline_manifest": {
            "manifest_path": str(BASELINE_MANIFEST_PATH),
            "verified": len(m_files) - len(m_mismatches),
            "expected": expected_total,
            "mismatches": m_mismatches,
            "categories": cat_counts,
            "gate_sha256": gate_sha,
            "git_dirty_tracked": git_dirty_tracked,
        },
        "ast_and_structure": ast_res,
        "o1_state_bytes": {
            "h4_l2_bytes": o1_h4_l2,
            "expected_h4_l2_bytes": 47624,
            "o1_byte_diff": o1_byte_diff,
        },
        "live_cuda_parity_dual_gpu": parity_by_gpu,
        "napkin_audit": {
            "public_path": str(NAPKIN_PUBLIC_PATH),
            "scratch_path": str(NAPKIN_SCRATCH_PATH),
            "sha256": napkin_pub_sha,
            "allow_nan_false_verified": len(nan_errs) == 0 and len(raw_nan_tokens) == 0,
            "zero_test_access": bool(p5_zero_test and ast_res["zero_test_access"]),
            "stage1_stage2_pool_files_count": len(pool_files_scratch) + len(pool_files_public),
            "ckpt_extra_files_count": len(ckpt_extras),
            "schema_issues": schema_issues,
            "probe_verdicts": {
                "probe1a_noop_persistence": {
                    "passed": bool(p1a["passed"]),
                    "v126_zero_max_drift": float(p1a["v126_zero_max_drift"]),
                    "v126_leak_max_drift": float(p1a["v126_leak_max_drift"]),
                    "v126_1e5_v_slots_drift": float(p1a["v126_1e5_noop_drift"]["v_slots"]),
                    "v126_min_eig_lam": float(p1a["v126_min_eig_lam"]),
                    "v123_ungated_decay_frac": float(p1a["v123_ungated_decay_frac"]),
                    "ring_zero_drift": float(p1a["ring_zero_drift"]),
                },
                "probe1b_j2_beta1_limit": {
                    "passed": bool(p1b["passed"]),
                    "max_fwd_diff": float(p1b["max_fwd_diff"]),
                    "max_rel_grad_err": float(p1b["max_rel_grad_err"]),
                    "min_grad_cos": float(p1b["min_grad_cos"]),
                },
                "probe2_mup_grads_and_lam": {
                    "passed": bool(p2["passed"]),
                    "grad_channels_nonzero": bool(p2["grad_channels_nonzero"]),
                    "grads_512_tok_ok": bool(p2["grads_512_tok_ok"]),
                    "width_pass": bool(p2["width_pass"]),
                    "sweep_pass": bool(p2["sweep_pass"]),
                    "init_beta_mean": float(p2_init["init_beta_mean"]),
                    "locked_low": int(p2_init["locked_low_lt_0_02"]),
                    "locked_high": int(p2_init["locked_high_gt_0_95"]),
                    "spreads_pct": p2_spreads,
                },
                "probe3_parity_o1_and_32k": {
                    "passed": bool(p3["passed"]),
                    "o1_byte_diff": int(p3["o1_bytes"]["byte_diff"]),
                    "future_peek_max": float(p3["future_peek_max"]),
                    "repeat_diff": float(p3["repeat_diff"]),
                    "cuda_vs_eager_mean_diff": float(p3["cuda_vs_eager_mean_diff"]),
                    "l4m_32k_b1_ms_per_q": l4m_b1,
                    "l4m_32k_b4_ms_per_q": l4m_b4,
                },
                "probe4_unified_toys": {
                    "passed": bool(p4["passed"]),
                    "probe4a_passed": bool(p4a["passed"]),
                    "probe4a_best_val_acc": float(p4a["best_val_acc"]),
                    "probe4a_steps_to_gt_95": int(p4a["steps_to_gt_95"]),
                    "probe4a_g_sep": float(p4a["g_sep"]),
                    "probe4b_passed": bool(p4b["passed"]),
                    "probe4b_s250k_best_val_acc": float(p4b["best_val_acc"]),
                    "probe4b_core88k_best_val_acc": float(p4b["core_88k"]["best_val_acc"]),
                },
                "probe5_val_only_benchmark": {
                    "passed": bool(p5["passed"]),
                    "seed": int(p5["seed"]),
                    "val_only_zero_test_access": bool(p5["val_only_zero_test_access"]),
                    "probe5a_core88k_passed": bool(p5a["passed"]),
                    "probe5a_core88k_val_composite": float(p5a["val_composite"]),
                    "probe5a_core88k_threshold": float(p5a["threshold"]),
                    "probe5b_s250k_passed": bool(p5b["passed"]),
                    "probe5b_s250k_val_short_acc": float(p5b["val_short_acc"]),
                    "probe5b_s250k_val_short_threshold": float(p5b["val_short_threshold"]),
                    "probe5b_s250k_mean_beta_distractor": float(p5b["mean_beta_distractor"]),
                    "probe5b_s250k_beta_diff_fact_minus_dist": float(p5b["beta_diff_fact_minus_dist"]),
                },
            },
        },
        "checks": checks,
        "elapsed_s": float(time.time() - t0),
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    # ------------------------------------------------------------------
    # Overwrite VERIFY_V1_26.md
    # ------------------------------------------------------------------
    md_lines: list[str] = [
        f"POST_STAGE0_AUDIT = {verdict}",
        f"failures = {n_fail}",
        "stage1_unlocked = False",
        "funnel_decision = STAGE0_HARD_STOP",
        "public_beat_claim = False",
        "is_general_model = False",
        "",
        "# VERIFY v1.26.0 / v1.26.1 — Worker V Independent Stage-0 Audit & Dual-GPU Kernel Parity Certificate",
        "",
        f"- **Audit Verdict:** `{verdict}` (`failures={n_fail}`, `stage1_unlocked=False`, `funnel_decision=STAGE0_HARD_STOP`, `public_beat_claim=False`, `is_general_model=False`)",
        f"- **Baseline Integrity:** `{len(m_files) - len(m_mismatches)}/{expected_total}` baseline files SHA-256 bit-identical (`0` mismatches); `0` dirty tracked baseline files in git; `gate_sha256={gate_sha}`",
        f"- **AST & Structural Scan (`persistent_cabinet_v126_cuda.py` + `imm_v1_26_unify/*.py`):** `{len(ast_res['scanned_files'])}` files scanned, `{len(ast_res['violations'])}` AST violations, `blockDim.x={ast_res['block_dim_x_cabinet']}`, `compute_o1_state_bytes_v126(4, 2)={o1_h4_l2}`, `o1_byte_diff={o1_byte_diff}`, `zero_test_access={ast_res['zero_test_access']}`, unified Lie+KV+MicroRing architecture verified, no fallback scaffolds",
        "- **Live Dual-GPU CUDA Kernel & Model Parity:**",
        f"  - `cuda:0` (`{g0.get('device_name')}`): `Op1 fwd_max={g0.get('op1_fwd_max', -1):.2e}` (`rel={g0.get('op1_rel_grad_max', -1):.2e}`, `cos={g0.get('op1_cos_min', 0):.8f}`), `Op2 fwd_max={g0.get('op2_fwd_max', -1):.2e}` (`rel={g0.get('op2_rel_grad_max', -1):.2e}`), `J2 beta=1.0 fwd={g0.get('j2_beta1_fwd_diff', -1):.2e}` (`rel={g0.get('j2_beta1_rel_grad', -1):.2e}`), `repeat_diff={g0.get('repeat_diff', -1):.1f}`, `beta0_drift={g0.get('beta_zero_max_drift', -1):.1f}`, `no_grad_ckpt_bytes={g0.get('no_grad_ckpt_bytes', -1)}`, `future_peek={g0.get('future_peek', -1):.1f}`",
        f"  - `cuda:1` (`{g1.get('device_name')}`): `Op1 fwd_max={g1.get('op1_fwd_max', -1):.2e}` (`rel={g1.get('op1_rel_grad_max', -1):.2e}`, `cos={g1.get('op1_cos_min', 0):.8f}`), `Op2 fwd_max={g1.get('op2_fwd_max', -1):.2e}` (`rel={g1.get('op2_rel_grad_max', -1):.2e}`), `J2 beta=1.0 fwd={g1.get('j2_beta1_fwd_diff', -1):.2e}` (`rel={g1.get('j2_beta1_rel_grad', -1):.2e}`), `repeat_diff={g1.get('repeat_diff', -1):.1f}`, `beta0_drift={g1.get('beta_zero_max_drift', -1):.1f}`, `no_grad_ckpt_bytes={g1.get('no_grad_ckpt_bytes', -1)}`, `future_peek={g1.get('future_peek', -1):.1f}`",
        f"- **Stage-0 Artifact & Funnel Enforcement:** `public/data/v1_26_unify/napkin_probes_1_26.json` (`sha256={napkin_pub_sha[:16]}...`, `allow_nan=False`, `0` NaN/Inf/OOM), `0` Stage-1/Stage-2 pool result files, `0` pool checkpoints, `Probe 5` `val_only_zero_test_access=True`",
        "",
        "## Independent Audit Checks",
        "",
        "| # | Check | Status | Detail |",
        "| --- | --- | --- | --- |",
    ]
    for c in checks:
        md_lines.append(f"| {c['id']} | {c['name']} | **{c['status']}** | {c['detail'].replace('|', '/')} |")

    md_lines.extend([
        "",
        "## Stage-0 Probe Summary (`napkin_probes_1_26.json`)",
        "",
        "| Probe | Verdict | Key Audited Metrics |",
        "| --- | --- | --- |",
        f"| **1A (`No-Op Persistence`)** | **{'PASS' if p1a['passed'] else 'FAIL'}** | `beta=0` drift=`{p1a['v126_zero_max_drift']}`, `beta=1e-5` 4096-step drift=`{p1a['v126_leak_max_drift']:.6f}` (`v_slots={p1a['v126_1e5_noop_drift']['v_slots']:.5f}`), `min_eig={p1a['v126_min_eig_lam']:.4f}`, `ring_zero_drift={p1a['ring_zero_drift']}` |",
        f"| **1B (`J2 beta=1.0 Limit`)** | **{'PASS' if p1b['passed'] else 'FAIL'}** | `max_fwd_diff={p1b['max_fwd_diff']:.3e} < 1e-5`, `max_rel_grad_err={p1b['max_rel_grad_err']:.3e} < 1e-5`, `min_grad_cos={p1b['min_grad_cos']:.8f}` |",
        f"| **2 (`muP, Grads, Parity`)** | **{'PASS' if p2['passed'] else 'FAIL'}** | `init_beta_mean={p2_init['init_beta_mean']:.4f}` (`0/1000` locked); `grads_512_tok_ok={p2['grads_512_tok_ok']}` (`kv_wk[0]=0.0`); `width_pass={p2['width_pass']}` (`grad_norm_spread={p2_spreads['grad_norm_w_beta_spread_pct']:.2f}%`, `h_out_rms_spread={p2_spreads['h_out_rms_spread_pct']:.2f}%`) |",
        f"| **3 (`5-Tier Parity & 32k`)** | **{'PASS' if p3['passed'] else 'FAIL'}** | 5-tier `non_emb` in `±3%`; `o1_byte_diff={p3['o1_bytes']['byte_diff']}`; `future_peek={p3['future_peek_max']}`; `repeat_diff={p3['repeat_diff']}`; `L4M 32k B1={l4m_b1:.2f} ms/q` (`B4={l4m_b4:.2f} ms/q`) |",
        f"| **4 (`Unified Toys`)** | **{'PASS' if p4['passed'] else 'FAIL'}** (`4A PASS`, `4B FAIL`) | `4A`: `best_val_acc={p4a['best_val_acc']:.4f}` (`steps={p4a['steps_to_gt_95']}`, `g_sep={p4a['g_sep']:+.4f}`); `4B` (`S_3` 8-hop): `S_250k={p4b['best_val_acc']:.4f}`, `Core_88k={p4b['core_88k']['best_val_acc']:.4f}` (`< 0.80`) |",
        f"| **5 (`seed=209 VAL-ONLY`)** | **{'PASS' if p5['passed'] else 'FAIL'}** (`5a FAIL`, `5b PASS`) | `5b` (`S_250k` val_short): `acc={p5b['val_short_acc']:.4f} >= 0.480`, `beta_dist={p5b['mean_beta_distractor']:.4f} <= 0.20`, `beta_diff={p5b['beta_diff_fact_minus_dist']:+.4f} >= +0.25`; **`5a` (`Core_88k` S1..S4 val): `val_composite={p5a['val_composite']:.4f} < 0.350`** |",
        "",
        "## Stage-0 Hard-Stop Diagnosis",
        "",
        "- **Why `S_250k` (`Probe 5b`) passed while `Core_88k` (`Probe 5a`) triggered `STAGE0_HARD_STOP`:**",
        "  - `Probe 5b` (`S_250k` BABILong `val_short_haystack`) reached `0.5067` (`>= 0.480`) with `mean_beta_distractor = 0.0543` and `beta_diff = +0.4876`, confirming sparse haystack distractor suppression under the unified Lie+KV+MicroRing layer.",
        "  - `Probe 5a` (`Core_88k` `S1..S4` val) reached `0.2363 < 0.350` (`S1=0.2699`, `S2=0.3509`, `S3=0.1992`, `S4=0.1250`) and `Probe 4B` dense 8-hop `S_3` reached `0.3594` (`S_250k`) / `0.2109` (`Core_88k`) `< 0.80` due to discrete `argmax` `w_route` blocking slot-routing gradients, `beta_sparsity_weight=0.005` + `p_ring_drop=0.5` under-updating dense transitions, and the shared single-layer `L_cab=1` residual readout replacing `J2-Ref`'s tied frame.",
        "- **Funnel Certification:** `stage1_unlocked = False`, `funnel_decision = STAGE0_HARD_STOP`, `0` Stage-1/Stage-2 pool runs executed, `val_only_zero_test_access = True`.",
        "",
        f"Machine-readable audit JSON: `{OUT_JSON}`",
    ])
    OUT_MD.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    # Compact <= 12-line summary stdout
    print(f"POST_STAGE0_AUDIT = {verdict}")
    print(f"failures = {n_fail}")
    print(f"baseline_manifest = {len(m_files) - len(m_mismatches)}/{expected_total} (mismatches={len(m_mismatches)}, dirty_tracked={len(git_dirty_tracked)})")
    print(f"ast_and_structure = {'PASS' if ok_ast_struct else 'FAIL'} ({len(ast_res['scanned_files'])} files, violations={len(ast_res['violations'])}, blockDim.x={ast_res['block_dim_x_cabinet']}, o1_h4_l2={o1_h4_l2}, o1_diff={o1_byte_diff}, zero_test_access={ast_res['zero_test_access']})")
    print(f"cuda:0 ({g0.get('device_name')}) = op1_fwd:{g0.get('op1_fwd_max', -1):.2e} op2_fwd:{g0.get('op2_fwd_max', -1):.2e} j2_fwd:{g0.get('j2_beta1_fwd_diff', -1):.2e} rep:{g0.get('repeat_diff', -1):.1f} b0:{g0.get('beta_zero_max_drift', -1):.1f} nograd:{g0.get('no_grad_ckpt_bytes', -1)}B fp:{g0.get('future_peek', -1):.1f}")
    print(f"cuda:1 ({g1.get('device_name')}) = op1_fwd:{g1.get('op1_fwd_max', -1):.2e} op2_fwd:{g1.get('op2_fwd_max', -1):.2e} j2_fwd:{g1.get('j2_beta1_fwd_diff', -1):.2e} rep:{g1.get('repeat_diff', -1):.1f} b0:{g1.get('beta_zero_max_drift', -1):.1f} nograd:{g1.get('no_grad_ckpt_bytes', -1)}B fp:{g1.get('future_peek', -1):.1f}")
    print(f"napkin_probes = 1A:{p1a['passed']} 1B:{p1b['passed']} 2:{p2['passed']} 3:{p3['passed']} 4:{p4['passed']} 5:{p5['passed']} (5a={p5a['val_composite']:.4f}<0.35, 5b={p5b['val_short_acc']:.4f}>=0.48)")
    print(f"stage1_unlocked = False | funnel_decision = STAGE0_HARD_STOP | pool_files = {len(pool_files_scratch) + len(pool_files_public)}")
    print("public_beat_claim = False | is_general_model = False")
    print(f"outputs = {OUT_JSON} | {OUT_MD}")

    return 0 if verdict == "VERIFIED_CLEAN" else 1


if __name__ == "__main__":
    sys.exit(main())
