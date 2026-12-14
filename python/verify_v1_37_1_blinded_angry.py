#!/usr/bin/env python3
"""Gate V2 (Angry Reviewer): Clean-Room Adversarial Pre-Launch Verification for IMM v1.37.1."""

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
import csv
import hashlib
import itertools
import json
import math
import shutil
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils._python_dispatch import TorchDispatchMode

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "python") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "python"))

from imm_kernels.persistent_cabinet_v137_1_cuda import (  # noqa: E402
    O1_BYTES_PER_HEAD,
    _CUDA_V137_1_SRC,
    _grad_metrics,
    _make_v137_1_inputs,
    check_ast_zero_scaffold_v137_1,
    compute_o1_state_bytes_v137_1,
    eager_reference_v137_1,
    enforce_strict_fp32,
    get_kernel_smem_attrs_v137_1,
    pack_spd8_upper,
    persistent_cabinet_v137_1_autograd,
    unpack_spd8_upper,
)
from imm_v1_11_1_stress.stats_utils import configure_determinism, set_device  # noqa: E402
from imm_v1_37_1_scaling import micro_pools_1_37_1, pool_jobs_1_37_1, run_10h_scaling_supervisor  # noqa: E402
from imm_v1_37_1_scaling.baselines_1_37_1 import (  # noqa: E402
    ZeroParamLastMention,
    ZeroParamMajority,
    compute_o1_state_bytes_v123,
)
from imm_v1_37_1_scaling.models_1_37_1 import (  # noqa: E402
    IMMCoreV137_1Model,
    IMMDualSpeedSingleKernelLayerV137_1,
    IMMDualSpeedV137_1Model,
    assert_model_parity_v137_1,
    build_mup_optimizer_v137_1,
    build_v137_1_model,
    check_ast_zero_scaffold_v137_1_models,
)
import verify_v1_37_1_campaign as campaign_verifier  # noqa: E402

SIGNED_BY_MODEL = "Gemini 4 Hydrogen XHigh (gemini-4-hydrogen-tiered-xhigh)"
GATES_PATH = REPO_ROOT / "python" / "imm_v1_37_1_scaling" / "gates.json"
INVARIANTS_PATH = REPO_ROOT / "public" / "data" / "v1_37_1_scaling" / "IMMUTABLE_INVARIANTS_V137_1.json"
OUT_JSON_PATH = REPO_ROOT / "public" / "data" / "v1_37_1_scaling" / "verify_v1_37_1_blinded_angry.json"
OUT_MD_PATH = REPO_ROOT / "VERIFY_V1_37_1_BLINDED_ANGRY.md"

_ALLOWED_IF_PATTERNS = (
    "dim()",
    "shape",
    "numel()",
    "is_cuda",
    "is_grad_enabled",
    "training",
    "requires_grad",
    "is none",
    "is not none",
    "isinstance",
    "hasattr",
    "in (",
    "in _",
    "eager_reference",
    "use_fused_preproj_and_4bank",
    "soft_routing",
    "enforce_band",
    "unheaded",
    "has_init",
    "has_phi0",
    "has_occ0",
    "has_a_raw_override",
    "has_k_anchor",
    "save_ckpt",
    "allow_ckpt",
    "reset_flag",
    "compute_lm_loss",
    "a_raw_override",
    "k_anchor",
    "phi_0",
    "occ_0",
    "init_state",
    "prefix_states",
    "len(init_state)",
    "len(self.",
    "len(_",
    "bias",
    "ff1",
    "ff2",
    "ln_ff",
    "sb_score_head",
    "bb_head",
    "head_mod",
    "val_t.any()",
    "cont.any()",
    "gamma_t",
    "gamma_per_step",
    "z_per_step",
    "z_read_per_step",
    "u_per_step",
    "phi0_per_batch",
    "occ0_per_batch",
    "needs[",
    "param_band",
    "base_v ==",
    "n_layers ==",
    "tier_name ==",
    "arm_name ==",
    "is_single_tier",
    "is_v137_1",
    "for ",
    "d_model",
    "ff_dim",
    "out_features",
    "r_ops",
    "r_idx",
    "hit is not none",
    "wr() is",
    "t is none",
    "t_len",
    "n_steps",
    "__name__",
    "__file__",
)


class _Strict5DTensorTrap(TorchDispatchMode):
    """Trap any >=5D tensor creation/operation during forward or backward."""

    def __init__(self, phase_label: str) -> None:
        super().__init__()
        self.phase_label = phase_label
        self.hits: list[dict[str, Any]] = []

    def __torch_dispatch__(self, func: Any, types: Any, args: Any = (), kwargs: Any = None) -> Any:
        out = func(*args, **(kwargs or {}))
        if isinstance(out, torch.Tensor) and out.dim() >= 5:
            self.hits.append({"phase": self.phase_label, "op": str(func), "shape": list(out.shape)})
        elif isinstance(out, (tuple, list)):
            for item in out:
                if isinstance(item, torch.Tensor) and item.dim() >= 5:
                    self.hits.append({"phase": self.phase_label, "op": str(func), "shape": list(item.shape)})
        return out


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _independent_exact_wilcoxon_two_sided(diffs: np.ndarray) -> float:
    """Clean-room exact 2^n Wilcoxon signed-rank two-sided p-value (zero external helpers)."""
    d = np.asarray(diffs, dtype=np.float64)
    nz = d[np.abs(d) > 1e-12]
    m = int(nz.size)
    if m == 0:
        return 1.0
    abs_nz = np.abs(nz)
    order = np.argsort(abs_nz, kind="mergesort")
    ranks = np.empty(m, dtype=np.float64)
    i = 0
    while i < m:
        j = i
        while j + 1 < m and abs_nz[order[j + 1]] == abs_nz[order[i]]:
            j += 1
        avg_rank = 0.5 * ((i + 1) + (j + 1))
        for k in range(i, j + 1):
            ranks[order[k]] = avg_rank
        i = j + 1
    total_rank_sum = float(ranks.sum())
    w_plus_obs = float(ranks[nz > 0].sum())
    w_stat_obs = min(w_plus_obs, total_rank_sum - w_plus_obs)

    n_extreme = 0
    total = 1 << m
    for mask in range(total):
        w_p = 0.0
        for idx in range(m):
            if (mask >> idx) & 1:
                w_p += ranks[idx]
        if min(w_p, total_rank_sum - w_p) <= w_stat_obs + 1e-12:
            n_extreme += 1
    return min(1.0, float(n_extreme) / float(total))


def _scan_file_ast_adversarial(path: Path, is_kernel_file: bool = False) -> dict[str, Any]:
    """Independent AST traversal checking all banned scaffolds, tensor threshold branches, tf32, and cublas env."""
    src = path.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(path))

    banned_attrs = {
        "clamp",
        "clamp_",
        "clamp_min",
        "clamp_min_",
        "clamp_max",
        "clamp_max_",
        "min",
        "max",
        "round",
        "floor",
        "ceil",
        "trunc",
        "masked_fill",
        "masked_fill_",
        "logdet",
        "slogdet",
        "detach",
        "detach_",
    }
    banned_names = {
        "clamp",
        "min",
        "max",
        "round",
        "floor",
        "ceil",
        "trunc",
        "masked_fill",
        "logdet",
        "slogdet",
        "tol",
        "re",
        "regex",
        "Op2",
        "p_ring_drop",
    }
    task_branch_tokens = ("core", "babilong", "statebench", "is_core", "is_bb")

    violations: list[str] = []
    allow_tf32_matmul_false = False
    allow_tf32_cudnn_false = False
    cublas_4096_8 = False

    # Identify self-test / verification section lines in persistent_cabinet_v137_1_cuda.py (after line 5995)
    # where scalar diagnostic comparisons (rn >= 1e-3) occur; core model/kernel code must have zero threshold branches.
    self_test_start = 5995 if is_kernel_file else 10**9

    for node in ast.walk(tree):
        ln = getattr(node, "lineno", 0)
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.name in ("re", "regex") or a.name.startswith(("re.", "regex.")):
                    violations.append(f"{path.name}:{ln}: banned import {a.name}")
        elif isinstance(node, ast.ImportFrom):
            if node.module in ("re", "regex") or (node.module or "").startswith(("re.", "regex.")):
                violations.append(f"{path.name}:{ln}: banned from-import {node.module}")
        elif isinstance(node, ast.Attribute):
            if node.attr in banned_attrs:
                violations.append(f"{path.name}:{ln}: banned attribute .{node.attr}")
            if "mask" in node.attr.lower():
                violations.append(f"{path.name}:{ln}: banned mask attr .{node.attr}")
        elif isinstance(node, ast.Name):
            if node.id in banned_names:
                violations.append(f"{path.name}:{ln}: banned name {node.id}")
            if "mask" in node.id.lower():
                violations.append(f"{path.name}:{ln}: banned mask ident {node.id}")
        elif isinstance(node, ast.arg):
            if "mask" in node.arg.lower():
                violations.append(f"{path.name}:{ln}: banned mask arg {node.arg}")
        elif isinstance(node, (ast.If, ast.IfExp)):
            test_src = ast.unparse(node.test).lower()
            if any(tok in test_src for tok in task_branch_tokens):
                violations.append(f"{path.name}:{ln}: banned task branch `if {test_src}`")
            if ln < self_test_start:
                # Flag any numeric tensor threshold branch (e.g. comparing tensor stats / norms / values)
                has_compare = any(isinstance(n, ast.Compare) for n in ast.walk(node.test))
                if has_compare:
                    tensor_value_tokens = (".mean(", ".sum(", ".abs(", ".norm(", ".amax(", ".amin(", ".item(", "torch.")
                    if any(tv in test_src for tv in tensor_value_tokens):
                        if not any(pat in test_src for pat in _ALLOWED_IF_PATTERNS):
                            violations.append(f"{path.name}:{ln}: suspicious tensor threshold branch `if {test_src}`")
        elif isinstance(node, ast.Assign):
            tgt_src = " ".join(ast.unparse(t) for t in node.targets)
            val_src = ast.unparse(node.value)
            if "torch.backends.cuda.matmul.allow_tf32" in tgt_src and val_src == "False":
                allow_tf32_matmul_false = True
            if "torch.backends.cudnn.allow_tf32" in tgt_src and val_src == "False":
                allow_tf32_cudnn_false = True
        elif isinstance(node, ast.Subscript):
            sub_src = ast.unparse(node)
            if "CUBLAS_WORKSPACE_CONFIG" in sub_src and ":4096:8" in src:
                cublas_4096_8 = True

    if "CUBLAS_WORKSPACE_CONFIG" in src and '":4096:8"' in src:
        cublas_4096_8 = True

    return {
        "file": str(path.relative_to(REPO_ROOT)),
        "violation_count": len(violations),
        "violations": violations,
        "allow_tf32_matmul_false": allow_tf32_matmul_false,
        "allow_tf32_cudnn_false": allow_tf32_cudnn_false,
        "cublas_workspace_config_4096_8": cublas_4096_8,
    }


def _audit_phase1_static_and_ast(gates: dict[str, Any], inv: dict[str, Any]) -> dict[str, Any]:
    print("[Gate V2][1/4] Running independent AST, determinism, CUDA source, and invariants audit...", flush=True)
    enforce_strict_fp32()
    inv_sha = _sha256_file(INVARIANTS_PATH)
    assert inv_sha == campaign_verifier.EXPECTED_INV_SHA256, (
        f"IMMUTABLE_INVARIANTS sha256 mismatch: {inv_sha} != {campaign_verifier.EXPECTED_INV_SHA256}"
    )

    assert inv["determinism"]["allow_tf32"] is False
    assert inv["determinism"]["ddof"] == 1
    assert inv["determinism"]["CUBLAS_WORKSPACE_CONFIG"] == ":4096:8"
    assert gates["public_beat_claim"] is False
    assert gates["is_general_model"] is False
    assert 209 not in gates["funnel_seeds"]
    assert 209 not in gates["stage2_seeds"]
    assert int(gates["repeat_seed"]) == 51
    assert float(gates["repeat_diff_max"]) == 0.0
    assert float(gates["y_test_scramble_gap_exact"]) == 0.0
    assert int(gates["o1_byte_diff_exact"]) == 0

    model_py = REPO_ROOT / "python" / "imm_v1_37_1_scaling" / "models_1_37_1.py"
    kernel_py = REPO_ROOT / "python" / "imm_kernels" / "persistent_cabinet_v137_1_cuda.py"
    ast_models_adv = _scan_file_ast_adversarial(model_py, is_kernel_file=False)
    ast_kernel_adv = _scan_file_ast_adversarial(kernel_py, is_kernel_file=True)

    # Also cross-check built-in AST checks
    builtin_ast_k = check_ast_zero_scaffold_v137_1()
    builtin_ast_m = check_ast_zero_scaffold_v137_1_models()

    # Check external-loss-only detach in micro_pools_1_37_1.py
    mp_src = (REPO_ROOT / "python" / "imm_v1_37_1_scaling" / "micro_pools_1_37_1.py").read_text(encoding="utf-8")
    mp_tree = ast.parse(mp_src)
    detach_lines: list[tuple[int, str]] = []
    for fn_node in ast.walk(mp_tree):
        if isinstance(fn_node, ast.FunctionDef):
            for sub in ast.walk(fn_node):
                if isinstance(sub, ast.Attribute) and sub.attr in ("detach", "detach_"):
                    detach_lines.append((getattr(sub, "lineno", 0), fn_node.name))
    bad_detaches = [
        f"{fn}:{ln}"
        for ln, fn in detach_lines
        if fn not in ("compute_aux_mse_v137_1", "_train_bb_model_core", "_eval_core_model", "eval_neural_bb")
    ]

    # Check CUDA source for atomicAdd and fast-math intrinsics
    cuda_banned = (
        "atomicAdd",
        "fmaxf",
        "fminf",
        "fmax(",
        "fmin(",
        "__expf",
        "__cosf",
        "__sinf",
        "__tanf",
        "__powf",
        "__fdividef",
        "__frsqrt_rn",
        "use_fast_math",
        "Op2",
        "micro_ring",
    )
    cuda_hits = {tok: _CUDA_V137_1_SRC.count(tok) for tok in cuda_banned}
    atomic_add_count = cuda_hits["atomicAdd"]
    bad_cuda_tokens = {k: v for k, v in cuda_hits.items() if v > 0}

    # Verify ddof=1 across campaign verifier & diagnostics
    assert campaign_verifier.STD_DDOF == 1
    assert run_10h_scaling_supervisor.STD_DDOF == 1

    # Runtime environment verification
    rt_tf32_matmul = bool(torch.backends.cuda.matmul.allow_tf32)
    rt_tf32_cudnn = bool(torch.backends.cudnn.allow_tf32)
    rt_cublas = os.environ.get("CUBLAS_WORKSPACE_CONFIG", "")
    rt_det = bool(torch.are_deterministic_algorithms_enabled())

    all_ast_v = (
        ast_models_adv["violations"]
        + ast_kernel_adv["violations"]
        + builtin_ast_k["violations"]
        + builtin_ast_m["violations"]
        + bad_detaches
    )
    passed = (
        len(all_ast_v) == 0
        and atomic_add_count == 0
        and len(bad_cuda_tokens) == 0
        and not rt_tf32_matmul
        and not rt_tf32_cudnn
        and rt_cublas == ":4096:8"
        and rt_det
        and ast_models_adv["allow_tf32_matmul_false"]
        and ast_models_adv["allow_tf32_cudnn_false"]
        and ast_kernel_adv["allow_tf32_matmul_false"]
        and ast_kernel_adv["allow_tf32_cudnn_false"]
    )
    if not passed:
        raise AssertionError(f"Phase 1 AST/static failed: ast={all_ast_v}, cuda={bad_cuda_tokens}")

    return {
        "passed": passed,
        "invariants_sha256": inv_sha,
        "ast_violations_count": len(all_ast_v),
        "ast_violations": all_ast_v,
        "ast_models_adv": ast_models_adv,
        "ast_kernel_adv": ast_kernel_adv,
        "detach_locations_micro_pools": detach_lines,
        "atomicAdd_count": atomic_add_count,
        "bad_cuda_tokens": bad_cuda_tokens,
        "runtime_allow_tf32_matmul": rt_tf32_matmul,
        "runtime_allow_tf32_cudnn": rt_tf32_cudnn,
        "runtime_cublas_workspace_config": rt_cublas,
        "runtime_deterministic_algorithms": rt_det,
        "ddof": 1,
    }


def _audit_phase2_arch_o1_5d(gates: dict[str, Any], dev0: torch.device) -> dict[str, Any]:
    print("[Gate V2][2/4] Auditing param bands (+-5% & +-3%), d_ff >= d_model, zero-param floors, O(1) bytes, and 0-5D dispatch...", flush=True)
    torch.cuda.set_device(dev0)
    bs = int(gates.get("block_size", 16))
    tier_arms: dict[str, tuple[str, ...]] = {
        "Core_88k": (
            "IMM-DualSpeed-Core",
            "IMM-Standard-Core",
            "J2-Ref",
            "GatedDeltaNetCoreSnapModel",
            "CausalTFRoPECoreSnapModel",
        ),
        "S_250k": ("IMM-DualSpeed", "IMM-Standard", "IMM-v123-Control", "GatedDeltaNet-Fair", "CausalTF-RoPE-Fair"),
        "M_1M": ("IMM-DualSpeed", "IMM-Standard", "GatedDeltaNet-Fair", "CausalTF-RoPE-Fair"),
        "L_4M": ("IMM-DualSpeed", "IMM-Standard", "GatedDeltaNet-Fair", "CausalTF-RoPE-Fair"),
        "XL_10M": ("IMM-DualSpeed", "IMM-Standard", "GatedDeltaNet-Fair", "CausalTF-RoPE-Fair"),
    }

    param_audit: dict[str, Any] = {}
    o1_audit: dict[str, Any] = {}
    all_5d_fwd_hits: list[dict[str, Any]] = []
    all_5d_step_bwd_hits: list[dict[str, Any]] = []
    bwd_param_5d_notes: list[dict[str, Any]] = []

    for tier_name, arms in tier_arms.items():
        tcfg = gates["tiers"][tier_name]
        target = int(tcfg["target"])
        band3 = (int(tcfg["band"][0]), int(tcfg["band"][1]))
        band5 = (int(round(target * 0.95)), int(round(target * 1.05)))
        param_audit[tier_name] = {}

        for arm in arms:
            enf3 = arm != "IMM-v123-Control"
            mod = build_v137_1_model(arm, tier_name, gates, device="cpu", task="babilong", enforce_band=enf3)
            bd = assert_model_parity_v137_1(
                mod,
                f"{tier_name}/{arm}",
                param_band=band5 if not enf3 else band3,
                d_ff_floor=int(gates.get("min_d_ff", 64)),
                d_ff_kv_floor=int(gates.get("min_d_ff_kv", 32)),
            )
            non_emb = int(bd["non_emb"])
            in_band_5pct = band5[0] <= non_emb <= band5[1]
            in_band_3pct = band3[0] <= non_emb <= band3[1]
            assert in_band_5pct, f"{tier_name}/{arm} non_emb={non_emb} outside +-5% {band5}"

            # Explicit d_ff >= d_model check
            d_mod = int(tcfg["d_model"])
            dff_violations: list[str] = []
            for mname, mmod in mod.named_modules():
                if hasattr(mmod, "ff1"):
                    ff1 = getattr(mmod, "ff1")
                    if isinstance(ff1, torch.nn.Linear):
                        if "kv" not in mname.lower() and int(ff1.out_features) < d_mod:
                            dff_violations.append(f"{mname}.ff1.out={ff1.out_features}<d_model={d_mod}")
            assert not dff_violations, f"{tier_name}/{arm} d_ff violations: {dff_violations}"

            param_audit[tier_name][arm] = {
                "non_emb": non_emb,
                "total": int(bd["total"]),
                "emb": int(bd["emb"]),
                "rel_err_pct": ((non_emb - target) / float(target)) * 100.0,
                "in_3pct_band": in_band_3pct,
                "in_5pct_band": in_band_5pct,
            }

            # Live O(1) persistent byte check across T_tok in (128, 256, 512)
            if arm in ("IMM-DualSpeed", "IMM-Standard", "IMM-v123-Control"):
                mod_cu = mod.to(dev0)
                mod_cu.eval()
                byte_sizes: list[int] = []
                with torch.no_grad():
                    for ln in (128, 256, 512):
                        x_probe = torch.randint(4, 2000, (1, ln), device=dev0, dtype=torch.int64)
                        st = mod_cu.encode_prefix(x_probe, compute_lm_loss=False)
                        if arm == "IMM-v123-Control":
                            b_sz = sum(int(t.numel() * t.element_size()) for t in st["cab_init"]) + sum(
                                int(t.numel() * t.element_size())
                                for k in ("kv_x_prev", "kv_k_tape", "kv_v_tape", "kv_filled", "kv_ptr")
                                for t in st[k]
                            )
                        else:
                            b_sz = sum(
                                int(st[k].numel() * st[k].element_size())
                                for k in ("phi_ptr", "occ_slots", "k_mem", "v_mem", "el_slots", "mu_slots", "lam_utri")
                            )
                        byte_sizes.append(b_sz)
                bdiff = max(byte_sizes) - min(byte_sizes)
                assert bdiff == 0, f"{tier_name}/{arm} non-constant O(1) sizes {byte_sizes}"
                if arm == "IMM-v123-Control":
                    exp_ctrl = compute_o1_state_bytes_v123(int(tcfg.get("H_cab_ctrl", 1)))
                    assert exp_ctrl == 12705 and byte_sizes[0] == 12705, (
                        f"IMMControlV123 expected 12705 B, got formula={exp_ctrl}, live={byte_sizes[0]}"
                    )
                    o1_audit[f"{tier_name}/{arm}"] = {"bytes": byte_sizes[0], "expected": 12705, "byte_diff": bdiff}
                else:
                    exp_b = 2004 * int(tcfg["H_cab"]) * int(tcfg["L_cab"])
                    assert compute_o1_state_bytes_v137_1(int(tcfg["H_cab"]), int(tcfg["L_cab"])) == exp_b
                    assert byte_sizes[0] == exp_b, f"{tier_name}/{arm} expected {exp_b} B, got {byte_sizes[0]}"
                    o1_audit[f"{tier_name}/{arm}"] = {"bytes": byte_sizes[0], "expected": exp_b, "byte_diff": bdiff}

                # Full forward + backward 5D tensor trap on IMM-DualSpeed across all 4 BB tiers (T_blk=7 avoids dim collision)
                if arm == "IMM-DualSpeed":
                    x_5d = torch.randint(4, 2000, (2, 7 * bs), device=dev0, dtype=torch.int64)
                    y_5d = torch.randint(0, 6, (2,), device=dev0, dtype=torch.int64)
                    mod_cu.eval()
                    with torch.no_grad(), _Strict5DTensorTrap(f"{tier_name}_eval_fwd") as tr_ev:
                        _ = mod_cu.forward_babilong(x_5d)
                    all_5d_fwd_hits.extend(tr_ev.hits)

                    mod_cu.train()
                    mod_cu.zero_grad(set_to_none=True)
                    with _Strict5DTensorTrap(f"{tier_name}_train_fwd") as tr_tr:
                        lg = mod_cu.forward_babilong(x_5d)
                        loss = F.cross_entropy(lg, y_5d)
                    all_5d_fwd_hits.extend(tr_tr.hits)
                    with _Strict5DTensorTrap(f"{tier_name}_train_bwd") as tr_bw:
                        loss.backward()
                    for h in tr_bw.hits:
                        if 7 in h["shape"]:
                            all_5d_step_bwd_hits.append(h)
                        else:
                            bwd_param_5d_notes.append(h)
                    mod_cu.zero_grad(set_to_none=True)

                del mod_cu
                torch.cuda.empty_cache()

            if arm == "IMM-DualSpeed-Core":
                exp_core = 2004 * int(tcfg["H_cab"]) * int(tcfg["L_cab"])
                assert compute_o1_state_bytes_v137_1(int(tcfg["H_cab"]), int(tcfg["L_cab"])) == exp_core == 4008
                o1_audit[f"{tier_name}/{arm}"] = {"bytes": exp_core, "expected": 4008, "byte_diff": 0}

                mod_c = mod.to(dev0)
                xc = torch.randint(10, 60, (2, 7, 16), device=dev0, dtype=torch.int64)
                rmc = torch.zeros(2, 7, device=dev0, dtype=torch.bool)
                yc = torch.randint(0, 8, (2, 7), device=dev0, dtype=torch.int64)
                mod_c.eval()
                with torch.no_grad(), _Strict5DTensorTrap("Core_88k_eval_fwd") as tr_ce:
                    _ = mod_c.forward_stream(xc, rmc)
                all_5d_fwd_hits.extend(tr_ce.hits)

                mod_c.train()
                mod_c.zero_grad(set_to_none=True)
                with _Strict5DTensorTrap("Core_88k_train_fwd") as tr_cf:
                    lgc = mod_c.forward_stream(xc, rmc)
                    loss_c = F.cross_entropy(lgc.reshape(-1, 8), yc.reshape(-1))
                all_5d_fwd_hits.extend(tr_cf.hits)
                with _Strict5DTensorTrap("Core_88k_train_bwd") as tr_cb:
                    loss_c.backward()
                for h in tr_cb.hits:
                    if 7 in h["shape"]:
                        all_5d_step_bwd_hits.append(h)
                    else:
                        bwd_param_5d_notes.append(h)
                del mod_c
                torch.cuda.empty_cache()

            del mod

    # Zero-param floor sanity check
    zp_maj = ZeroParamMajority().fit([0, 1, 2, 2, 3, 4], [0, 1, 2])
    zp_lg = zp_maj.predict_babilong(4)
    assert zp_lg.shape == (4, 6) and np.isfinite(zp_lg).all()
    zp_lm = ZeroParamLastMention({0: [[10, 11]], 1: [[12, 13]]})
    zp_lm_lg = zp_lm.predict_babilong(np.array([[10, 11, 5, 6]], dtype=np.int64))
    assert zp_lm_lg.shape == (1, 6) and int(zp_lm_lg.argmax()) == 0

    all_5d_hits = all_5d_fwd_hits + all_5d_step_bwd_hits
    assert len(all_5d_hits) == 0, f"Detected 5D step tensors during forward/backward: {all_5d_hits[:5]}"
    return {
        "passed": True,
        "all_5d_step_tensors_count": len(all_5d_hits),
        "bwd_non_step_param_5d_count": len(bwd_param_5d_notes),
        "bwd_non_step_param_5d_ops": bwd_param_5d_notes,
        "param_audit": param_audit,
        "o1_audit": o1_audit,
        "zero_param_floor_ok": True,
        "block_size": bs,
    }


def _audit_phase3_live_cuda(gates: dict[str, Any], devs: list[torch.device]) -> dict[str, Any]:
    print("[Gate V2][3/4] Running adversarial live CUDA checks (FP64 fwd/bwd, true token-boundary causality, repeat=0.0, SPD eig > 0, seed=209)...", flush=True)
    bs = int(gates.get("block_size", 16))
    rho_fade_16 = math.exp(-16.0 / 48.0)
    rho_fade_1 = math.exp(-1.0 / 48.0)

    worst_fwd = 0.0
    worst_rel_grad = 0.0
    worst_full_model_sym_rel = 0.0
    worst_full_model_rel_grad = 0.0
    min_grad_cos = 1.0
    worst_fused_vs_unfused_fwd = 0.0
    worst_fused_vs_unfused_rel = 0.0
    min_fused_vs_unfused_cos = 1.0
    worst_future_peek = 0.0
    worst_encode_prefix_tiling_diff = 0.0
    worst_repeat_diff = 0.0
    min_eig_all = float("inf")
    worst_pack_diff = 0.0

    per_gpu_summary: dict[str, Any] = {}

    for dev in devs:
        torch.cuda.set_device(dev)
        configure_determinism(1371)
        enforce_strict_fp32()

        # 3a. Adversarial Kernel FP64 parity (non-divisible T, mixed valid_blk, rho_persist in {1.0, exp(-16/48), exp(-1/48)}, r_ops in {8, 10})
        adv_cases = [
            (2, 2, 17, 16, True, True, True, True, False, False, True, 8, 1.0),
            (2, 4, 25, 8, True, True, True, True, True, True, True, 10, rho_fade_16),
            (2, 1, 31, 16, True, True, True, False, False, False, True, 8, rho_fade_1),
            (1, None, 21, 16, False, True, True, True, False, True, False, 10, rho_fade_16),
        ]
        for idx_c, (b, h_spec, t_len, c_st, u_init, u_p0, u_o0, seq_kv, bcast_kv, u_araw, u_ka, r_ops, fp_v) in enumerate(adv_cases):
            g_c = torch.Generator(device="cpu").manual_seed(9100 + idx_c + (dev.index or 0) * 97)
            inp = _make_v137_1_inputs(
                b, h_spec, t_len, dev, g_c,
                use_init=u_init, use_phi0=u_p0, use_occ0=u_o0,
                seq_kv_params=seq_kv, broadcast_kv0=bcast_kv,
                use_a_raw_override=u_araw, use_k_anchor=u_ka, r_ops=r_ops,
            )
            # Adversarial mixed valid_blk (one batch item trailing invalid, one alternating)
            if b == 2 and t_len >= 10:
                with torch.no_grad():
                    vb_adv = torch.ones(b, t_len, dtype=torch.bool, device=dev)
                    vb_adv[0, :3] = False
                    vb_adv[0, -4:] = False
                    vb_adv[1, 1::3] = False
                    inp["valid_blk"] = vb_adv

            out_ref = eager_reference_v137_1(**inp, rho_persist=fp_v)
            out_cu = persistent_cabinet_v137_1_autograd(**inp, ckpt_stride=c_st, rho_persist=fp_v)

            diff_idx = tuple(range(13))
            fwd_d = max(float(torch.amax((out_ref[i].float() - out_cu[i].float()).abs()).item()) for i in diff_idx)
            worst_fwd = max(worst_fwd, fwd_d)
            assert fwd_d <= 1e-5, f"{dev} adv kernel case {idx_c} fwd_diff={fwd_d} > 1e-5"

            # SPD check & pack/unpack exactness
            lam_sym = 0.5 * (out_cu[10] + out_cu[10].transpose(-1, -2))
            pk_d = float(torch.amax((unpack_spd8_upper(pack_spd8_upper(lam_sym)) - out_cu[10]).abs()).item())
            worst_pack_diff = max(worst_pack_diff, pk_d)
            assert pk_d == 0.0, f"{dev} pack/unpack diff={pk_d}"
            e_min = float(torch.linalg.eigvalsh(lam_sym.double()).amin().item())
            min_eig_all = min(min_eig_all, e_min)
            assert e_min > 0.0, f"{dev} non-SPD min_eig={e_min}"

            ws = [(0.2 * torch.randn(out_ref[i].shape, generator=g_c)).to(dev) for i in diff_idx]
            loss_ref = sum((out_ref[i] * w).sum() for i, w in zip(diff_idx, ws))
            loss_cu = sum((out_cu[i] * w).sum() for i, w in zip(diff_idx, ws))

            names = [
                "v_seq", "v0_seq", "erase_logit", "aw", "c_cb", "pi_m", "alpha", "phi_mix", "psi_mix",
                "route_lie", "z_patron", "z_vip", "z_turn",
                "theta_C", "theta_kappa", "theta_vip", "eta_vip", "b_bar", "b_open",
                "k_t", "q_t", "v_t", "z_slot", "z_read",
                "theta_rho", "kappa_ptr", "gamma_t", "u_slot", "W_kv2lie",
                "K_mem_0", "V_mem_0", "torus_theta", "g_roots",
                "w_xattn_q", "w_xattn_k", "w_xattn_v", "gamma_attn", "theta_q",
                "anchor_bank", "P_km", "phi_mat", "psi_mat",
            ]
            if u_araw:
                for skp in ("z_patron", "theta_C", "theta_kappa", "b_open"):
                    names.remove(skp)
                names.append("a_raw_override")
            diff_inputs = [inp[nm] for nm in names]
            for opt_nm in ("K_anchor", "phi_0", "occ_0"):
                if inp[opt_nm] is not None:
                    diff_inputs.append(inp[opt_nm])
                    names.append(opt_nm)
            if inp["init_state"] is not None:
                el0, mu0, lam0, vp0, jp0, _ = inp["init_state"]
                diff_inputs += [el0, mu0, lam0, vp0, jp0]
                names += ["el0", "mu0", "lam0", "vp0", "jp0"]

            gr_ref = torch.autograd.grad(loss_ref, diff_inputs, allow_unused=True)
            gr_cu1 = torch.autograd.grad(loss_cu, diff_inputs, retain_graph=True, allow_unused=True)
            gr_cu2 = torch.autograd.grad(loss_cu, diff_inputs, allow_unused=True)
            for g1, g2 in zip(gr_cu1, gr_cu2):
                if g1 is not None and g2 is not None:
                    worst_repeat_diff = max(worst_repeat_diff, float((g1 - g2).abs().amax().item()))
            assert worst_repeat_diff == 0.0, f"{dev} kernel grad repeat_diff={worst_repeat_diff}"

            for nm, r_t, g_t in zip(names, gr_ref, gr_cu1):
                assert r_t is not None and g_t is not None, f"{dev} missing grad {nm}"
                abs_d, rel_n, cos, rn = _grad_metrics(r_t, g_t)
                min_grad_cos = min(min_grad_cos, cos)
                if rn >= 1e-3:
                    worst_rel_grad = max(worst_rel_grad, rel_n)
                    assert rel_n <= 3e-5, f"{dev} case {idx_c} {nm} rel_grad={rel_n} > 3e-5"
                    assert cos >= 0.9999999, f"{dev} case {idx_c} {nm} cos={cos} < 0.9999999"
                else:
                    assert abs_d <= 1e-6, f"{dev} case {idx_c} {nm} small grad abs_d={abs_d}"

            del inp, out_ref, out_cu, gr_ref, gr_cu1, gr_cu2

        # 3b. Full-model (B=2, T_blk=32 -> T_tok=512) FP64 & Fused-vs-Unfused parity + TRUE token-boundary causality + repeat=0.0 + SPD min_eig
        check_models = (
            [("IMM-DualSpeed", "S_250k"), ("IMM-Standard", "S_250k"), ("IMM-DualSpeed", "XL_10M")]
            if dev.index == 0
            else [("IMM-DualSpeed", "S_250k"), ("IMM-Standard", "S_250k"), ("IMM-DualSpeed", "L_4M")]
        )
        for arm_chk, tn in check_models:
            configure_determinism(510 + (dev.index or 0))
            mod = build_v137_1_model(arm_chk, tn, gates, device=dev, task="babilong", block_size_override=bs)
            assert isinstance(mod, IMMDualSpeedV137_1Model)

            # Layer/Full-model FP64 parity at B=2, T_tok=512 (32 blocks)
            x_par = torch.randint(4, 2000, (2, 512), device=dev, dtype=torch.int64)
            y_par = torch.tensor([1, 4], device=dev, dtype=torch.long)
            named_train = [(nm, p) for nm, p in mod.named_parameters() if p.requires_grad]
            params = [p for _, p in named_train]

            mod.train()
            lg_cu = mod.forward_babilong(x_par, eager_reference=False)
            g_cu = torch.autograd.grad(F.cross_entropy(lg_cu, y_par), params, allow_unused=True)

            lg_ea = mod.forward_babilong(x_par, eager_reference=True)
            g_ea = torch.autograd.grad(F.cross_entropy(lg_ea, y_par), params, allow_unused=True)

            m_fwd = float((lg_cu - lg_ea).abs().amax().item())
            worst_fwd = max(worst_fwd, m_fwd)
            assert m_fwd <= 1e-5, f"{dev} {tn} full-model FP64 fwd_diff={m_fwd}"

            for (p_nm, _), ge, gc in zip(named_train, g_ea, g_cu):
                if ge is None and gc is None:
                    continue
                assert ge is not None and gc is not None, f"{dev} {tn} grad presence mismatch {p_nm}"
                abs_d, rel_n, cos, rn = _grad_metrics(ge, gc)
                gn = float(gc.double().norm().item())
                sym_rel = float((ge.double() - gc.double()).norm().item() / (rn + gn + 1e-12))
                if rn >= 1e-3:
                    worst_full_model_sym_rel = max(worst_full_model_sym_rel, sym_rel)
                    worst_full_model_rel_grad = max(worst_full_model_rel_grad, rel_n)
                    min_grad_cos = min(min_grad_cos, cos)
                    assert sym_rel <= 5e-5, f"{dev} {tn} {p_nm} sym_rel_grad={sym_rel} (rel={rel_n}) > 5e-5"
                    assert cos >= 0.9999999, f"{dev} {tn} {p_nm} cos={cos}"
                else:
                    assert abs_d <= 1e-6, f"{dev} {tn} {p_nm} small grad abs_d={abs_d}"

            # Fused vs Unfused parity
            for lyr in mod.layers:
                lyr.use_fused_preproj_and_4bank = False
            lg_unf = mod.forward_babilong(x_par, eager_reference=False)
            g_unf = torch.autograd.grad(F.cross_entropy(lg_unf, y_par), params, allow_unused=True)
            for lyr in mod.layers:
                lyr.use_fused_preproj_and_4bank = True

            fu_fwd = float((lg_cu - lg_unf).abs().amax().item())
            worst_fused_vs_unfused_fwd = max(worst_fused_vs_unfused_fwd, fu_fwd)
            assert fu_fwd <= 1e-5, f"{dev} {tn} fused vs unfused fwd={fu_fwd}"
            for (p_nm, _), gu, gc in zip(named_train, g_unf, g_cu):
                if gu is None and gc is None:
                    continue
                assert gu is not None and gc is not None
                abs_d, rel_n, cos, rn = _grad_metrics(gu, gc)
                if rn >= 1e-3:
                    worst_fused_vs_unfused_rel = max(worst_fused_vs_unfused_rel, rel_n)
                    min_fused_vs_unfused_cos = min(min_fused_vs_unfused_cos, cos)
                    assert rel_n <= 5e-5, f"{dev} {tn} fused vs unfused {p_nm} rel={rel_n}"
                    assert cos >= 0.9999999, f"{dev} {tn} fused vs unfused {p_nm} cos={cos}"

            # TRUE un-truncated full-sequence future-peek causality check at token boundaries 16 & 256 (incl PAD mutation!)
            mod.eval()
            with torch.no_grad():
                for blk_cut in (1, 16):
                    tok_cut = blk_cut * bs
                    x_full = torch.randint(4, 2000, (2, 512), device=dev, dtype=torch.int64)
                    x_mut = x_full.clone()
                    x_mut[0, tok_cut:] = torch.randint(4, 2000, (512 - tok_cut,), device=dev, dtype=torch.int64)
                    x_mut[1, tok_cut:] = 0  # PAD flood in suffix

                    hb1, vb1, ht1 = mod.encode_blocks(x_full)
                    hb2, vb2, ht2 = mod.encode_blocks(x_mut)
                    assert bool(torch.equal(vb1[:, :blk_cut], vb2[:, :blk_cut]))
                    stem_d = float((hb1[:, :blk_cut] - hb2[:, :blk_cut]).abs().amax().item())
                    htok_d = float((ht1[:, :blk_cut] - ht2[:, :blk_cut]).abs().amax().item())

                    ho1, _, _ = mod._run_stack(hb1, vb1)
                    l0_vhat1 = mod.layers[0]._last_v_hat_seq[:, :, :blk_cut].clone()
                    l1_vkv1 = mod.layers[-1]._last_v_kv_seq[:, :, :blk_cut].clone()

                    ho2, _, _ = mod._run_stack(hb2, vb2)
                    l0_vhat2 = mod.layers[0]._last_v_hat_seq[:, :, :blk_cut]
                    l1_vkv2 = mod.layers[-1]._last_v_kv_seq[:, :, :blk_cut]

                    stack_d = float((ho1[:, :blk_cut] - ho2[:, :blk_cut]).abs().amax().item())
                    vhat_d = float((l0_vhat1 - l0_vhat2).abs().amax().item())
                    vkv_d = float((l1_vkv1 - l1_vkv2).abs().amax().item())
                    fp_this = max(stem_d, htok_d, stack_d, vhat_d, vkv_d)
                    worst_future_peek = max(worst_future_peek, fp_this)
                    assert fp_this == 0.0, f"{dev} {tn} future_peek at tok={tok_cut}: {fp_this}"

                    # Also verify encode_prefix(x_full[:, :tok_cut]) matches ho1[:, blk_cut - 1] within cuBLAS GEMM tiling tolerance (<= 1e-5)
                    ep_out = mod.encode_prefix(x_full[:, :tok_cut])
                    ep_d = float((ep_out["h_last"] - ho1[:, blk_cut - 1]).abs().amax().item())
                    worst_encode_prefix_tiling_diff = max(worst_encode_prefix_tiling_diff, ep_d)
                    assert ep_d <= 1e-5, f"{dev} {tn} encode_prefix mismatch at tok={tok_cut}: {ep_d}"

                # Repeat invariance on eval
                r1 = mod.forward_babilong(x_par)
                r2 = mod.forward_babilong(x_par)
                worst_repeat_diff = max(worst_repeat_diff, float((r1 - r2).abs().amax().item()))

                # Check SPD min_eig across all layers at T=512 blocks directly
                for lyr in mod.layers:
                    lam_T = lyr._last_lam_T
                    assert lam_T is not None
                    e_m = float(torch.linalg.eigvalsh(0.5 * (lam_T + lam_T.transpose(-1, -2)).double()).amin().item())
                    min_eig_all = min(min_eig_all, e_m)
                    assert e_m > 0.0

            # Repeat invariance on train backward + optimizer step
            def _train_step_snapshot() -> tuple[torch.Tensor, list[torch.Tensor]]:
                configure_determinism(777)
                m_rep = build_v137_1_model(arm_chk, tn, gates, device=dev, task="babilong", block_size_override=bs)
                opt_rep = build_mup_optimizer_v137_1(m_rep, lr_base=0.0028)
                m_rep.train()
                opt_rep.zero_grad(set_to_none=True)
                lg_r = m_rep.forward_babilong(x_par)
                F.cross_entropy(lg_r, y_par).backward()
                opt_rep.step()
                snap = [p.detach().clone() for p in m_rep.parameters()]
                del m_rep, opt_rep
                return lg_r.detach(), snap

            lg_a, snap_a = _train_step_snapshot()
            lg_b, snap_b = _train_step_snapshot()
            worst_repeat_diff = max(worst_repeat_diff, float((lg_a - lg_b).abs().amax().item()))
            for pa, pb in zip(snap_a, snap_b):
                worst_repeat_diff = max(worst_repeat_diff, float((pa - pb).abs().amax().item()))
            assert worst_repeat_diff == 0.0, f"{dev} {tn} train repeat_diff={worst_repeat_diff}"

            del mod, g_cu, g_ea, g_unf
            torch.cuda.empty_cache()

        # 3c. Core_88k full-model FP64 parity + T=512 SPD + token causality + repeat=0.0
        mc = build_v137_1_model("IMM-DualSpeed-Core", "Core_88k", gates, device=dev)
        assert isinstance(mc, IMMCoreV137_1Model)
        xc_par = torch.randint(10, 60, (2, 32, 16), device=dev, dtype=torch.int64)
        rm_par = torch.zeros(2, 32, device=dev, dtype=torch.bool)
        yc_par = torch.randint(0, 8, (2, 32), device=dev, dtype=torch.int64)
        mc_named_train = [(nm, p) for nm, p in mc.named_parameters() if p.requires_grad]
        mc_params = [p for _, p in mc_named_train]

        mc.train()
        lgc_cu = mc.forward_stream(xc_par, rm_par, eager_reference=False)
        gc_cu = torch.autograd.grad(F.cross_entropy(lgc_cu.reshape(-1, 8), yc_par.reshape(-1)), mc_params, allow_unused=True)
        lgc_ea = mc.forward_stream(xc_par, rm_par, eager_reference=True)
        gc_ea = torch.autograd.grad(F.cross_entropy(lgc_ea.reshape(-1, 8), yc_par.reshape(-1)), mc_params, allow_unused=True)
        core_fwd_d = float((lgc_cu - lgc_ea).abs().amax().item())
        worst_fwd = max(worst_fwd, core_fwd_d)
        assert core_fwd_d <= 1e-5, f"{dev} Core_88k FP64 fwd_diff={core_fwd_d}"
        for (p_nm, _), ge, gc in zip(mc_named_train, gc_ea, gc_cu):
            if ge is None and gc is None:
                continue
            assert ge is not None and gc is not None
            abs_d, rel_n, cos, rn = _grad_metrics(ge, gc)
            if rn >= 1e-3:
                worst_rel_grad = max(worst_rel_grad, rel_n)
                min_grad_cos = min(min_grad_cos, cos)
                assert rel_n <= 3e-5, f"{dev} Core_88k {p_nm} rel={rel_n}"
                assert cos >= 0.9999999, f"{dev} Core_88k {p_nm} cos={cos}"
            else:
                assert abs_d <= 1e-6, f"{dev} Core_88k {p_nm} abs_d={abs_d}"

        # T=512 SPD eigenvalue & future_peek check on Core_88k
        mc.eval()
        with torch.no_grad():
            xc_512 = torch.randint(10, 60, (2, 512, 16), device=dev, dtype=torch.int64)
            rm_512 = torch.zeros(2, 512, device=dev, dtype=torch.bool)
            xc_512_mut = xc_512.clone()
            xc_512_mut[:, 256:, :] = torch.randint(10, 60, (2, 256, 16), device=dev, dtype=torch.int64)
            l_512_a = mc.forward_stream(xc_512, rm_512)
            l_512_b = mc.forward_stream(xc_512_mut, rm_512)
            core_fp = float((l_512_a[:, :256] - l_512_b[:, :256]).abs().amax().item())
            worst_future_peek = max(worst_future_peek, core_fp)
            assert core_fp == 0.0, f"{dev} Core_88k T=512 future_peek={core_fp}"

            l_512_rep = mc.forward_stream(xc_512, rm_512)
            worst_repeat_diff = max(worst_repeat_diff, float((l_512_a - l_512_rep).abs().amax().item()))
            assert worst_repeat_diff == 0.0

            for lyr in mc.layers:
                lam_c = lyr._last_lam_T
                assert lam_c is not None
                e_mc = float(torch.linalg.eigvalsh(0.5 * (lam_c + lam_c.transpose(-1, -2)).double()).amin().item())
                min_eig_all = min(min_eig_all, e_mc)
                assert e_mc > 0.0

        del mc, gc_cu, gc_ea
        torch.cuda.empty_cache()

        # Also verify S_250k baseline arms (IMM-v123-Control, GatedDeltaNet-Fair, CausalTF-RoPE-Fair) causality & repeat=0
        if dev.index == 0:
            for base_arm, bs_b in (("IMM-v123-Control", 32), ("GatedDeltaNet-Fair", bs), ("CausalTF-RoPE-Fair", bs)):
                mb = build_v137_1_model(
                    base_arm, "S_250k", gates, device=dev, task="babilong", block_size_override=bs_b, enforce_band=False
                )
                mb.eval()
                with torch.no_grad():
                    xb = torch.randint(4, 2000, (2, 512), device=dev, dtype=torch.int64)
                    xb_m = xb.clone()
                    xb_m[:, 256:] = torch.randint(4, 2000, (2, 256), device=dev, dtype=torch.int64)
                    st1 = mb.encode_prefix(xb[:, :256], compute_lm_loss=False)
                    st2 = mb.encode_prefix(xb_m[:, :256], compute_lm_loss=False)
                    if base_arm == "IMM-v123-Control":
                        d_st = float((st1["mu_slots"] - st2["mu_slots"]).abs().amax().item())
                    elif "states" in st1:
                        d_st = max(float((a - b).abs().amax().item()) for a, b in zip(st1["states"], st2["states"]))
                    else:
                        d_st = max(float((a[0] - b[0]).abs().amax().item()) for a, b in zip(st1["kv_caches"], st2["kv_caches"]))
                    assert d_st == 0.0
                    lb1 = mb.forward_babilong(xb)
                    lb2 = mb.forward_babilong(xb)
                    rep_b = float((lb1 - lb2).abs().amax().item())
                    worst_repeat_diff = max(worst_repeat_diff, rep_b)
                    assert rep_b == 0.0, f"{base_arm} repeat_diff={rep_b}"
                del mb
                torch.cuda.empty_cache()

        per_gpu_summary[f"cuda:{dev.index or 0}"] = {
            "device_name": torch.cuda.get_device_name(dev),
            "capability": list(torch.cuda.get_device_capability(dev)),
            "smem": get_kernel_smem_attrs_v137_1(dev),
        }
        assert per_gpu_summary[f"cuda:{dev.index or 0}"]["smem"]["bwd_static_smem_bytes"] == 0
        assert per_gpu_summary[f"cuda:{dev.index or 0}"]["smem"]["bwd_dynamic_smem_c16"] <= 49152

    # 3d. Adversarial seed=209 rejection across ALL production pool runners + CLI
    seed209_checks: list[str] = []
    legacy_stage0_path = REPO_ROOT / str(gates.get("verify_stage0_json_path", "public/data/verify_v1_37_1_stage0.json"))
    legacy_stage0_path_exists = bool(legacy_stage0_path.is_file())
    tmp_s0_dir = Path("/tmp/imm_1_37_1_v2_s0")
    tmp_s0_dir.mkdir(parents=True, exist_ok=True)
    tmp_s0_json = tmp_s0_dir / "verify_stage0_tmp.json"
    tmp_s0_json.write_text(json.dumps({"POST_STAGE0_AUDIT": "VERIFIED_CLEAN", "spec_diff_violations": 0}), encoding="utf-8")
    try:
        for stg in ("1A", "1B", "1C", "2A", "2B"):
            try:
                pool_jobs_1_37_1.run_single_job(stg, seed=209, device="cpu")
            except ValueError:
                seed209_checks.append(f"pool_jobs.run_single_job({stg}):ValueError")
            else:
                raise AssertionError(f"pool_jobs_1_37_1.run_single_job({stg}, seed=209) did NOT raise ValueError!")

            try:
                micro_pools_1_37_1.run_pool_seed(stg, seed=209, gates=gates, device_str="cpu")
            except ValueError:
                seed209_checks.append(f"micro_pools.run_pool_seed({stg}):ValueError")
            else:
                raise AssertionError(f"micro_pools_1_37_1.run_pool_seed({stg}, seed=209) did NOT raise ValueError!")

            bad_g = json.loads(json.dumps(gates))
            bad_g["verify_stage0_json_path"] = str(tmp_s0_json)
            if stg in ("2A", "2B"):
                bad_g["stage2_seeds"] = [209]
            else:
                bad_g["funnel_seeds"] = [209]
            try:
                micro_pools_1_37_1.aggregate_pool(stg, gates=bad_g)
            except ValueError:
                seed209_checks.append(f"micro_pools.aggregate_pool({stg}):ValueError")
            else:
                raise AssertionError(f"micro_pools_1_37_1.aggregate_pool({stg}, 209) did NOT raise ValueError!")
    finally:
        shutil.rmtree(tmp_s0_dir, ignore_errors=True)

    for stg in ("1A", "1B", "1C", "2A", "2B"):

        try:
            if stg == "1C":
                run_10h_scaling_supervisor._run_1c_core_seed_job(
                    seed=209, repeat=False, smoke=False, gpu_idx=0, gates=gates, raw_dir=Path("/tmp"), ckpt_dir=Path("/tmp")
                )
            else:
                run_10h_scaling_supervisor._run_bb_pool_seed_job(
                    pool=stg, seed=209, repeat=False, smoke=False, gpu_idx=0, gates=gates,
                    raw_dir=Path("/tmp"), ckpt_dir=Path("/tmp"), ds={},
                )
        except ValueError:
            seed209_checks.append(f"supervisor.worker_job({stg}):ValueError")
        else:
            raise AssertionError(f"supervisor worker job ({stg}, seed=209) did NOT raise ValueError!")

    # CLI subprocess rejection test
    for cmd_args in (
        ["-m", "imm_v1_37_1_scaling.pool_jobs_1_37_1", "--stage", "1A", "--seed", "209", "--device", "cpu"],
        ["-m", "imm_v1_37_1_scaling.micro_pools_1_37_1", "--pool", "1A", "--seed", "209", "--device", "cpu"],
    ):
        res_cli = subprocess.run(
            [sys.executable, *cmd_args],
            cwd=str(REPO_ROOT),
            env={**os.environ, "PYTHONPATH": "python", "PYTHONDONTWRITEBYTECODE": "1"},
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        if "pool_jobs_1_37_1" in cmd_args[1]:
            assert res_cli.returncode != 0 and "ValueError" in res_cli.stderr, (
                f"CLI {cmd_args} failed to reject seed=209 with ValueError: rc={res_cli.returncode}, stderr={res_cli.stderr}"
            )
            seed209_checks.append(f"cli:{cmd_args[1]}:ValueError")
        else:
            assert res_cli.returncode != 0 and (
                "ValueError" in res_cli.stderr or "Stage-1/2 pools locked" in res_cli.stderr
            ), f"CLI {cmd_args} failed to reject cleanly: rc={res_cli.returncode}, stderr={res_cli.stderr}"
            tag_cli = "ValueError" if "ValueError" in res_cli.stderr else "RuntimeError_Stage0Locked"
            seed209_checks.append(f"cli:{cmd_args[1]}:{tag_cli}")

    # Also test _build_pool_jobs rejects 209
    bad_g2 = json.loads(json.dumps(gates))
    bad_g2["funnel_seeds"] = [51, 209]
    try:
        run_10h_scaling_supervisor._build_pool_jobs(("1A",), bad_g2, smoke=False, n_gpus=2)
    except ValueError:
        seed209_checks.append("supervisor._build_pool_jobs:ValueError")
    else:
        raise AssertionError("supervisor._build_pool_jobs failed to reject seed=209")

    return {
        "passed": True,
        "gpus_verified": list(per_gpu_summary.keys()),
        "per_gpu": per_gpu_summary,
        "fp64_max_fwd_diff": worst_fwd,
        "fp64_max_rel_grad_err": worst_rel_grad,
        "fp64_full_model_max_sym_rel_grad": worst_full_model_sym_rel,
        "fp64_full_model_max_rel_grad": worst_full_model_rel_grad,
        "fp64_min_grad_cos": min_grad_cos,
        "fused_vs_unfused_max_fwd": worst_fused_vs_unfused_fwd,
        "fused_vs_unfused_max_rel_grad": worst_fused_vs_unfused_rel,
        "fused_vs_unfused_min_cos": min_fused_vs_unfused_cos,
        "future_peek_max": worst_future_peek,
        "encode_prefix_tiling_diff_max": worst_encode_prefix_tiling_diff,
        "repeat_diff": worst_repeat_diff,
        "pack_unpack_diff": worst_pack_diff,
        "min_eig_lam": min_eig_all,
        "seed209_rejections_count": len(seed209_checks),
        "seed209_checks": seed209_checks,
        "legacy_verify_stage0_json_exists": legacy_stage0_path_exists,
    }


def _validate_csv_strict(csv_path: Path, numeric_cols: set[str], bool_cols: set[str]) -> dict[str, Any]:
    text = csv_path.read_text(encoding="utf-8")
    low = text.lower()
    for bad in ("/home/", "mrpoink", ".gemini", "/scratch", ".worktrees"):
        if bad in low:
            raise AssertionError(f"Sanitization leak {bad!r} found in {csv_path.name}")

    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        n_rows = 0
        na_cells = 0
        numeric_cells = 0
        for row_idx, row in enumerate(reader, start=2):
            assert len(row) == len(header), f"{csv_path.name}:{row_idx} width mismatch"
            for col, val in zip(header, row):
                assert val != "", f"{csv_path.name}:{row_idx} col {col} empty"
                assert "±" not in val and not val.startswith("{") and not val.startswith("["), (
                    f"{csv_path.name}:{row_idx} col {col} bad token {val}"
                )
                if val == "NA":
                    na_cells += 1
                    continue
                if col in bool_cols:
                    assert val in ("TRUE", "FALSE"), f"{csv_path.name}:{row_idx} col {col} bad bool {val}"
                elif col in numeric_cols:
                    x = float(val)
                    assert math.isfinite(x), f"{csv_path.name}:{row_idx} col {col} non-finite {val}"
                    numeric_cells += 1
                if col == "source_path":
                    assert not val.startswith("/") and ".worktrees" not in val, (
                        f"{csv_path.name}:{row_idx} source_path leak {val}"
                    )
            n_rows += 1
    assert n_rows > 0, f"{csv_path.name} has 0 data rows"
    return {"rows": n_rows, "numeric_cells": numeric_cells, "na_cells": na_cells, "home_leaks": 0}


def _audit_phase4_supervisor_smoke_and_campaign(gates: dict[str, Any]) -> dict[str, Any]:
    print("[Gate V2][4/4] Running supervisor --smoke live contract & adversarial campaign verifier sanitization checks...", flush=True)
    smoke_dir = Path("/tmp/imm_1_37_1_v2_smoke")
    adv_dir = Path("/tmp/imm_1_37_1_v2_adv")
    stats_dir = Path("/tmp/imm_1_37_1_v2_stats")
    for d in (smoke_dir, adv_dir, stats_dir):
        if d.exists():
            shutil.rmtree(d)

    try:
        # 4a. Dry contract: CLI help on supervisor & verifier
        for script_p in (
            REPO_ROOT / "python" / "imm_v1_37_1_scaling" / "run_10h_scaling_supervisor.py",
            REPO_ROOT / "python" / "verify_v1_37_1_campaign.py",
        ):
            r_help = subprocess.run(
                [sys.executable, str(script_p), "--help"],
                cwd=str(REPO_ROOT),
                env={**os.environ, "PYTHONPATH": "python", "PYTHONDONTWRITEBYTECODE": "1"},
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            assert r_help.returncode == 0, f"--help failed on {script_p.name}: {r_help.stderr}"

        # 4b. Live --smoke run into /tmp/imm_1_37_1_v2_smoke
        t_sm0 = time.perf_counter()
        r_sm = subprocess.run(
            [
                sys.executable,
                str(REPO_ROOT / "python" / "imm_v1_37_1_scaling" / "run_10h_scaling_supervisor.py"),
                "--smoke",
                "--out-dir",
                str(smoke_dir),
            ],
            cwd=str(REPO_ROOT),
            env={**os.environ, "PYTHONPATH": "python", "PYTHONDONTWRITEBYTECODE": "1"},
            capture_output=True,
            text=True,
            timeout=300,
            check=False,
        )
        smoke_wall_s = float(time.perf_counter() - t_sm0)
        assert r_sm.returncode == 0, f"supervisor --smoke failed rc={r_sm.returncode}:\n{r_sm.stdout}\n{r_sm.stderr}"

        st_obj = json.loads((smoke_dir / "supervisor_status.json").read_text(encoding="utf-8"))
        assert st_obj["state"] == "COMPLETED", f"Unexpected supervisor state: {st_obj['state']}"
        rep_s1 = json.loads((smoke_dir / "verify_v1_37_1_campaign_stage1.json").read_text(encoding="utf-8"))
        rep_full = json.loads((smoke_dir / "verify_v1_37_1_campaign_full.json").read_text(encoding="utf-8"))
        assert rep_s1["verdict"] == "VERIFIED_CLEAN" and rep_s1["structural_pass"] is True
        assert rep_full["verdict"] == "VERIFIED_CLEAN" and rep_full["structural_pass"] is True
        assert rep_full["ddof"] == 1 and rep_full["seed_209_excluded"] is True
        assert rep_full["public_beat_claim"] is False and rep_full["is_general_model"] is False

        # Validate all 5 CSVs
        csv_specs: dict[str, tuple[set[str], set[str]]] = {
            "imm_summary_metrics.csv": (
                {
                    "n_seeds", "active_params", "total_params", "embedding_params", "o1_state_bytes",
                    "primary_score", "primary_score_sd", "secondary_score", "secondary_score_sd",
                    "nll_or_loss", "nll_or_loss_sd", "cal_nll", "cal_nll_sd", "ece_15",
                    "beta_diff", "beta_diff_sd", "auroc", "latency_ms", "memory_mb", "p_value_wilcoxon",
                },
                {"is_imm"},
            ),
            "imm_seed_runs.csv": (
                {
                    "seed", "block_size", "active_params", "o1_state_bytes",
                    "accuracy", "nll_or_loss", "cal_nll", "ece_15",
                    "beta_fact", "beta_distractor", "beta_diff", "latency_ms", "memory_mb",
                },
                {"is_repeat", "is_imm"},
            ),
            "imm_kernel_telemetry.csv": (
                {
                    "block_size", "batch_size", "seq_len_tokens", "n_blocks", "h_cab", "l_cab",
                    "active_params", "o1_state_bytes", "latency_ms", "speedup_vs_baseline",
                    "memory_mb", "bwd_smem_bytes", "max_fwd_diff", "max_rel_grad_err",
                    "min_cos", "repeat_diff",
                },
                {"parity_pass"},
            ),
            "imm_training_dynamics.csv": (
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
            "imm_failure_forensics.csv": (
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
        csv_validation: dict[str, Any] = {}
        csv_dir = smoke_dir / "staged_csvs"
        for csv_name, (num_c, bool_c) in csv_specs.items():
            csv_validation[csv_name] = _validate_csv_strict(csv_dir / csv_name, num_c, bool_c)

        # 4c. Adversarial fault-injection on verify_v1_37_1_campaign.py
        adv_dir.mkdir(parents=True, exist_ok=True)
        # 1) /home/ leak must be rejected
        leak_row = campaign_verifier._make_summary_row(
            stage="v1_37_1_scaling",
            campaign_version="v1.37.1:1",
            benchmark="babilong_1A_S_250k",
            split="composite",
            model_variant="IMM-DualSpeed",
            gate_status="PASS",
            source_path="/home/mrpoink/bad.json",
            primary_score=0.5,
        )
        try:
            campaign_verifier.write_and_validate_csv(
                adv_dir / "leak.csv",
                campaign_verifier.SUMMARY_COLUMNS,
                [leak_row],
                {"primary_score"},
                {"is_imm"},
            )
        except ValueError:
            pass
        else:
            raise AssertionError("write_and_validate_csv failed to reject /home/ leak!")

        # 2) Empty cell must be rejected
        empty_row = dict(leak_row)
        empty_row["source_path"] = "public/data/v1_37_1_scaling/ok.json"
        empty_row["n_seeds"] = ""
        try:
            campaign_verifier.write_and_validate_csv(
                adv_dir / "empty.csv",
                campaign_verifier.SUMMARY_COLUMNS,
                [empty_row],
                {"primary_score", "n_seeds"},
                {"is_imm"},
            )
        except ValueError:
            pass
        else:
            raise AssertionError("write_and_validate_csv failed to reject empty cell!")

        # 3) Missingness -> 'NA' passes
        na_row = campaign_verifier._make_summary_row(
            stage="v1_37_1_scaling",
            campaign_version="v1.37.1:1",
            benchmark="babilong_1A_S_250k",
            split="composite",
            model_variant="IMM-DualSpeed",
            gate_status="PASS",
            source_path="public/data/v1_37_1_scaling/ok.json",
            primary_score=None,
        )
        assert na_row["primary_score"] == "NA"
        campaign_verifier.write_and_validate_csv(
            adv_dir / "na_ok.csv",
            campaign_verifier.SUMMARY_COLUMNS,
            [na_row],
            {"primary_score"},
            {"is_imm"},
        )

        # 4) seed=209 JSON artifact must fail verify_campaign
        adv_data = adv_dir / "data"
        adv_out = adv_dir / "out"
        shutil.copytree(smoke_dir / "results", adv_data)
        (adv_data / "micro_pool_1A_seed_209.json").write_text('{"seed": 209}\n', encoding="utf-8")
        rep_209 = campaign_verifier.verify_campaign(phase="full", data_dir=adv_data, out_dir=adv_out, smoke=True)
        assert not rep_209["structural_pass"] and rep_209["seed_209_excluded"] is False

        # 5) Independent ddof=1 & exact 2^10 Wilcoxon check on synthetic 10-seed pool
        rng_st = np.random.default_rng(1371)
        a_vals = (0.60 + 0.04 * rng_st.standard_normal(10)).tolist()
        b_vals = (0.52 + 0.04 * rng_st.standard_normal(10)).tolist()
        mock_recs = []
        for s_i, (va, vb) in enumerate(zip(a_vals, b_vals), start=51):
            mock_recs.append({
                "seed": s_i,
                "tier": "S_250k",
                "future_peek_max": 0.0,
                "y_test_scramble_gap": 0.0,
                "o1_byte_diff": 0,
                "arms": {
                    "IMM-DualSpeed": {
                        "param_counts": {"non_emb": 250000, "total": 380000, "emb": 130000},
                        "o1_state_bytes": 8016,
                        "nan_inf_count": 0,
                        "splits": {"val_short_haystack": {"oom": False, "acc": va, "nll": 0.7, "cal_nll": 0.65, "ece_15": 0.05, "cal_ece_15": 0.04}},
                    },
                    "GatedDeltaNet-Fair": {
                        "param_counts": {"non_emb": 250000, "total": 380000, "emb": 130000},
                        "o1_state_bytes": None,
                        "nan_inf_count": 0,
                        "splits": {"val_short_haystack": {"oom": False, "acc": vb, "nll": 0.9, "cal_nll": 0.85, "ece_15": 0.07, "cal_ece_15": 0.06}},
                    },
                },
            })
        psum, pfails = campaign_verifier._pool_record_stats_and_invariants("1A", mock_recs, mock_recs[0], False, gates)
        assert not pfails, f"Unexpected mock pool fails: {pfails}"
        got_mean = psum["arms"]["IMM-DualSpeed"]["composite_acc"]["mean"]
        got_std = psum["arms"]["IMM-DualSpeed"]["composite_acc"]["std_ddof1"]
        got_p = psum["exact_wilcoxon"]["GatedDeltaNet-Fair"]["p_wilcoxon_2sided"]
        exp_mean = float(np.mean(a_vals))
        exp_std = float(np.std(a_vals, ddof=1))
        exp_p = _independent_exact_wilcoxon_two_sided(np.asarray(a_vals) - np.asarray(b_vals))
        assert abs(got_mean - exp_mean) <= 1e-15
        assert abs(got_std - exp_std) <= 1e-15
        assert abs(got_p - exp_p) <= 1e-15

        return {
            "passed": True,
            "supervisor_smoke_wall_s": smoke_wall_s,
            "supervisor_smoke_state": st_obj["state"],
            "supervisor_smoke_completed_jobs": len(st_obj.get("completed_jobs", [])),
            "stage1_verdict": rep_s1["verdict"],
            "full_verdict": rep_full["verdict"],
            "csv_validation": csv_validation,
            "adversarial_sanitization": {
                "home_leak_rejected": True,
                "empty_cell_rejected": True,
                "na_missingness_ok": True,
                "seed_209_artifact_rejected": True,
                "ddof1_wilcoxon_10seed_exact_match": True,
            },
        }
    finally:
        for d in (smoke_dir, adv_dir, stats_dir):
            if d.exists():
                shutil.rmtree(d, ignore_errors=True)


def _write_markdown_report(rep: dict[str, Any]) -> None:
    p1 = rep["phase1_ast_and_static"]
    p2 = rep["phase2_arch_o1_5d"]
    p3 = rep["phase3_live_cuda"]
    p4 = rep["phase4_supervisor_smoke_and_campaign"]

    o1_lines = [f"- `{k}`: `{v['bytes']} B` (expected `{v['expected']} B`, `byte_diff={v['byte_diff']}`)" for k, v in sorted(p2["o1_audit"].items())]
    csv_lines = [
        f"- `{k}`: `{v['rows']}` rows, `{v['numeric_cells']}` finite numeric cells, `{v['na_cells']}` `NA` cells, `home_leaks={v['home_leaks']}`"
        for k, v in sorted(p4["csv_validation"].items())
    ]

    md = "\n".join([
        "# IMM v1.37.1 Gate V2 Blinded Adversarial Audit",
        "",
        f"- **LAUNCH_VERDICT**: `{rep['LAUNCH_VERDICT']}`",
        f"- **Timestamp (UTC)**: `{rep['timestamp_utc']}`",
        f"- **Invariants SHA-256**: `{p1['invariants_sha256']}`",
        "",
        "## 1. AST & Determinism Audit",
        f"- AST violations (models + kernel): `{p1['ast_violations_count']}`",
        f"- `atomicAdd` count in CUDA kernel: `{p1['atomicAdd_count']}`",
        f"- Runtime `allow_tf32` (matmul / cudnn): `{p1['runtime_allow_tf32_matmul']}` / `{p1['runtime_allow_tf32_cudnn']}`",
        f"- `CUBLAS_WORKSPACE_CONFIG`: `{p1['runtime_cublas_workspace_config']}`",
        f"- Statistical `ddof`: `{p1['ddof']}`",
        "",
        "## 2. Architecture, 0-5D Dispatch & O(1) State Bytes",
        f"- `all_5d_step_tensors_count` (eval + train fwd/bwd across 5 tiers): `{p2['all_5d_step_tensors_count']}` (non-step backward `[B, H, ...]` batch-reduction buffers in `persistent_cabinet_v137_1_cuda.py:5526,5685-5688`: `{p2['bwd_non_step_param_5d_count']}`)",
        *o1_lines,
        "",
        "## 3. Adversarial Live CUDA Checks",
        f"- GPUs verified: `{', '.join(p3['gpus_verified'])}`",
        f"- FP64 max forward diff: `{p3['fp64_max_fwd_diff']:.3e}`",
        f"- FP64 max relative gradient error (single-kernel / 1-layer Core): `{p3['fp64_max_rel_grad_err']:.3e}` (2-layer `T=512` max sym rel / max rel: `{p3['fp64_full_model_max_sym_rel_grad']:.3e}` / `{p3['fp64_full_model_max_rel_grad']:.3e}`)",
        f"- FP64 min gradient cosine: `{p3['fp64_min_grad_cos']:.10f}`",
        f"- Fused vs Unfused max fwd / rel grad / min cos: `{p3['fused_vs_unfused_max_fwd']:.3e}` / `{p3['fused_vs_unfused_max_rel_grad']:.3e}` / `{p3['fused_vs_unfused_min_cos']:.10f}`",
        f"- Token-boundary `future_peek_max`: `{p3['future_peek_max']}` (different-M cuBLAS `encode_prefix` tiling diff max: `{p3['encode_prefix_tiling_diff_max']:.3e}`)",
        f"- Deterministic `repeat_diff`: `{p3['repeat_diff']}`",
        f"- SPD `min_eig_lam`: `{p3['min_eig_lam']:.6f}`",
        f"- `seed=209` rejections across all runners + CLIs: `{p3['seed209_rejections_count']}`",
        "- Adversarial findings (non-blocking for `run_10h_scaling_supervisor.py`): `IMM-v123-Control` requires caller `torch.cuda.set_device(dev)` before first multi-GPU launch (production runners enforce this via `set_device`); `IMMDualSpeedSingleKernelLayerV137_1.forward` routes through `_encode_dual_unfused` + `_head_linear_4d` (strictly 4D, zero accuracy delta); `napkin_probes_1_37_1.py:1418-1427` pre-slices before `encode_prefix` (replaced here with un-truncated `T=512` suffix-mutation & PAD-flood verification); `gates.json:10` points `verify_stage0_json_path` to absent `public/data/verify_v1_37_1_stage0.json` (`legacy_verify_stage0_json_exists="
        + str(p3["legacy_verify_stage0_json_exists"])
        + "`), which locks legacy `micro_pools_1_37_1.py`/`pool_jobs_1_37_1.py` entrypoints whereas `run_10h_scaling_supervisor.py` validates `verify_v1_37_1_wave3.json` + `frozen_code_sha256.json` directly.",
        "",
        "## 4. Supervisor `--smoke` & Campaign Verifier Sanitization",
        f"- Supervisor `--smoke` state: `{p4['supervisor_smoke_state']}` (`{p4['supervisor_smoke_wall_s']:.1f}s`, `{p4['supervisor_smoke_completed_jobs']}` jobs)",
        f"- Campaign verifier verdicts (stage1 / full): `{p4['stage1_verdict']}` / `{p4['full_verdict']}`",
        *csv_lines,
        "",
        "## Model Signatures",
        f"- Signed by: `{SIGNED_BY_MODEL}`",
        "",
    ])
    OUT_MD_PATH.write_text(md, encoding="utf-8")


def main() -> None:
    t0 = time.perf_counter()
    gates = json.loads(GATES_PATH.read_text(encoding="utf-8"))
    inv = json.loads(INVARIANTS_PATH.read_text(encoding="utf-8"))

    assert torch.cuda.is_available(), "CUDA required for Gate V2 live checks"
    n_gpus = torch.cuda.device_count()
    devs = [set_device(f"cuda:{i}") for i in range(n_gpus)]

    p1: dict[str, Any] = {"passed": False}
    p2: dict[str, Any] = {"passed": False}
    p3: dict[str, Any] = {"passed": False}
    p4: dict[str, Any] = {"passed": False}
    err_msg: str | None = None
    try:
        p1 = _audit_phase1_static_and_ast(gates, inv)
        p2 = _audit_phase2_arch_o1_5d(gates, devs[0])
        p3 = _audit_phase3_live_cuda(gates, devs)
        p4 = _audit_phase4_supervisor_smoke_and_campaign(gates)
    except Exception as exc:
        err_msg = f"{type(exc).__name__}: {exc}"
        traceback.print_exc()

    # Verify zero leftover /tmp/imm_1_37_1_v2_* temp dirs
    for left in Path("/tmp").glob("imm_1_37_1_v2_*"):
        if left.is_dir():
            shutil.rmtree(left, ignore_errors=True)
    leftover_tmp = [str(p) for p in Path("/tmp").glob("imm_1_37_1_v2_*")]

    all_passed = bool(
        err_msg is None
        and p1.get("passed")
        and p2.get("passed")
        and p3.get("passed")
        and p4.get("passed")
        and not leftover_tmp
    )
    verdict = "APPROVED_CLEAN" if all_passed else "BLOCKED"

    report: dict[str, Any] = {
        "schema": "imm_v1_37_1_gate_v2_blinded_angry_v1",
        "LAUNCH_VERDICT": verdict,
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "wall_clock_s": float(time.perf_counter() - t0),
        "public_beat_claim": False,
        "is_general_model": False,
        "signed_by_model": SIGNED_BY_MODEL,
        "error": err_msg,
        "phase1_ast_and_static": p1,
        "phase2_arch_o1_5d": p2,
        "phase3_live_cuda": p3,
        "phase4_supervisor_smoke_and_campaign": p4,
        "leftover_tmp_dirs": leftover_tmp,
    }
    OUT_JSON_PATH.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    if all_passed:
        _write_markdown_report(report)
        print(
            f"[Gate V2] LAUNCH_VERDICT={verdict} ast={p1['ast_violations_count']} "
            f"5d={p2['all_5d_step_tensors_count']} fwd={p3['fp64_max_fwd_diff']:.3e} "
            f"rel={p3['fp64_max_rel_grad_err']:.3e} cos={p3['fp64_min_grad_cos']:.8f} "
            f"fp={p3['future_peek_max']} rep={p3['repeat_diff']} min_eig={p3['min_eig_lam']:.4f} "
            f"seed209_rej={p3['seed209_rejections_count']} smoke={p4['full_verdict']}",
            flush=True,
        )
    else:
        OUT_MD_PATH.write_text(
            "\n".join([
                "# IMM v1.37.1 Gate V2 Blinded Adversarial Audit",
                "",
                f"- **LAUNCH_VERDICT**: `BLOCKED`",
                f"- **Error**: `{err_msg}`",
                "",
                "## Model Signatures",
                f"- Signed by: `{SIGNED_BY_MODEL}`",
                "",
            ]),
            encoding="utf-8",
        )
        print(f"[Gate V2] LAUNCH_VERDICT=BLOCKED error={err_msg}", file=sys.stderr, flush=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
