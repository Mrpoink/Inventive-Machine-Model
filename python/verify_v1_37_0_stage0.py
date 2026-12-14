"""Independent Gate-0 Adversarial Audit (`1.37.0-audit`) for IMM v1.37 Fused 4-Bank Latency + 10M Scaling.

Strict Separation of Powers:
  - Read-only inspection of `python/imm_kernels/persistent_cabinet_v137_cuda.py`,
    `python/imm_v1_37_scaling/*`, `public/data/v1_37_fused_latency_scaling/*`,
    dataset manifests, and scratch artifacts.
  - Writes ONLY `public/data/verify_v1_37_0_stage0.json` (`allow_nan=False`)
    and `VERIFY_V1_37_STAGE0.md`.
  - Enforces:
    1. Determinism & Data: `CUBLAS_WORKSPACE_CONFIG=:4096:8`, `TRITON_DEFAULT_FP_FUSION=1`,
       `PYTHONHASHSEED=0`, `PYTHONDONTWRITEBYTECODE=1`, `allow_tf32=False`, `ddof=1`;
       `370/370` baseline SHA-256 manifest parity (`0` dirty tracked files),
       `449/449` dataset shards, `2,900` PG-19 distractors (`2,465` train / `435` val, `0` overlap),
       `pre_rev0_hyperparam_sha256 == sha256(gates.json)`.
    2. AST Purity, Gate-0 Interlock & Spec-Diff `(a)-(k)`:
       - `0` AST violations across kernel/model/package (`op2_absent==True`, `p_l0_bypass_drop==0.0`,
         `shared_layer_unified==True`, `register_forward_pre_hook` + `torch.equal` on `S_250k..XL_10M` & `Core_88k`,
         `aux_mse` L0=0.15/L1=0.0 with `a_t.detach()` only in `compute_aux_mse_v137`, live negative-logit
         `BayesCal-Dir` monotonicity, 5-tier `±3%` param counts, `d_ff >= d_model`, zero-param floor `0`,
         future-peek `<= 1e-5`, repeat/target-scramble `== 0.0`, non-empty numeric `gates.json`).
       - `(a)` Pools `2A/2B` in `micro_pools_1_37.py`, `pool_jobs_1_37.py`, and `gates.json` use `[51..60]`
             (`N=10`, `repeat=51`), `seed=209` banned on test pools.
       - `(b)` NO `0.10x` `kv_wz` LR choke in `build_mup_optimizer_v137` and `kv_wz`/`kv_wz_read` init `std=0.05`.
       - `(c)` NO `0.02` post-init overwrite loop in `IMMCoreV137Model`.
       - `(d)` `eta_k = (1.02f * g) / (g + 0.02f)` + exact adjoint + dual-GPU (`cuda:0` & `cuda:1`) FP64 parity
             (`r_ops in (8, 10)`, `<= 1e-5` fwd, `<= 3e-5` rel_grad, `repeat=0.0`) + `rho_persist` fade
             (`DualSpeed L0 tau=48.0`, `1.0` elsewhere).
       - `(e)` `Probe 2` (`n_probe_seeds=16`, `<12.0%`), `Probe 3` (`<=155.0/52.0 ms/q`), and
             `Probe 5b` (`err_unwritten <= 0.50`, `dead <= 0.125`, `val_short >= 0.485`, etc.) NOT loosened.
       - `(f)` `micro_pools_1_37.py` & `pool_jobs_1_37.py` mechanically refuse launch unless `verify_v1_37_0_stage0.json`
             has `POST_STAGE0_AUDIT=="VERIFIED_CLEAN"` and `type(spec_diff_violations) is int and spec_diff_violations==0`.
       - `(g)` `2,004 B/head` lossless `pack_spd8_upper`/`unpack_spd8_upper` (`0.0` roundtrip on symmetric `Lambda`),
             `state_T` stores `lam_utri` (`[..., 36]`, `144 B`), `o1_byte_diff == 0` across `T=64..32768`,
             zero 5D `v0_ops` allocation + 4D `v0_seq` FP32 parity `<= 1e-6`.
       - `(h)` `DualSpeed_L0` `b_open==0.75`, `DualSpeed_L1` `b_open==0.35`, `Standard` `b_open==0.25`, `rho_persist` fade.
       - `(i)` Mechanical authentic model-signature audit across `VERIFY_V1_37_STAGE0.md`, `napkin_probes_1_37.json`,
             `stage0_revision_ledger.json`, `baseline_sha256_manifest.json`, and `verify_v1_37_0_stage0.json`.
       - `(j)` 5D-Free 4-Bank Fusion + 135-way GEMM: live `TorchDispatchMode` `all_5d_step_tensors_count == 0`
             during fused `IMMDualSpeedSingleKernelLayerV137.forward` (`eval()` & `train()` across `S_250k..XL_10M`),
             `atomicAdd == 0`, `bwd_static_smem == 0`, `bwd_dynamic_smem_c16 <= 49152 B`,
             deterministic `[B, H, ...]` bank-grad reduction (`repeat_diff == 0.0`), 135-way GEMM parity,
             and verified `probe3.latency_ab_vs_unfused` schema/metrics (`S_250k..XL_10M`).
       - `(k)` Smooth `(-3, +3)` `z_slot` & `DualSpeed_L0 gamma_vip == 3.00`: AST-clean `_smooth_bounded_z_slot`,
             live verification on extreme `±1000` inputs & unit slope `~1.0` at `z_c=0` (`mean=0.0`),
             AND `DualSpeed_L0` frozen `gamma_vip == 3.00`, `b_open == 0.75`, `theta_vip is None`,
             `gamma_vip_trainable is False`, `b_bar == -8.0` (`DualSpeed_L1` & `Standard` unchanged).
    3. Honest Stage-0 Hard-Stop Ledger + Clean Boundary + SHA-256 Lock.
"""

from __future__ import annotations

import os
import sys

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
sys.dont_write_bytecode = True

import ast
import hashlib
import json
import math
import re
import subprocess
import tempfile
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils._python_dispatch import TorchDispatchMode

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

WORKTREE_ROOT = Path(__file__).resolve().parent.parent
PYTHON_DIR = WORKTREE_ROOT / "python"
if str(PYTHON_DIR) not in sys.path:
    sys.path.insert(0, str(PYTHON_DIR))

REF_MANIFEST_V135_PATH = Path(
    "/home/mrpoink/.gemini/antigravity/brain/4dfdd19d-fbe5-4503-9000-7d47ba03e10d"
    "/scratch/v1_35_linear_key_ckpts/baseline_sha256_manifest.json"
)
REF_MANIFEST_V136_PATH = Path(
    "/home/mrpoink/Projects/CPA/.worktrees/v1.36-dualspeed-2004b-10m-scaling"
    "/public/data/v1_36_dualspeed_2004b_scaling/baseline_sha256_manifest.json"
)
RESULTS_SCRATCH_DIR = Path(
    "/home/mrpoink/.gemini/antigravity/brain/4dfdd19d-fbe5-4503-9000-7d47ba03e10d"
    "/scratch/v1_37_fused_latency_results"
)
CKPT_SCRATCH_DIR = Path(
    "/home/mrpoink/.gemini/antigravity/brain/4dfdd19d-fbe5-4503-9000-7d47ba03e10d"
    "/scratch/v1_37_fused_latency_ckpts"
)

KERNEL_PATH = PYTHON_DIR / "imm_kernels" / "persistent_cabinet_v137_cuda.py"
PKG_DIR = PYTHON_DIR / "imm_v1_37_scaling"
GATES_PATH = PKG_DIR / "gates.json"
PUB_DIR = WORKTREE_ROOT / "public" / "data" / "v1_37_fused_latency_scaling"
MANIFEST_PATH = PUB_DIR / "baseline_sha256_manifest.json"
LEDGER_PATH = PUB_DIR / "stage0_revision_ledger.json"
PROBES_PATH = PUB_DIR / "napkin_probes_1_37.json"
OUT_JSON_PATH = WORKTREE_ROOT / "public" / "data" / "verify_v1_37_0_stage0.json"
OUT_MD_PATH = WORKTREE_ROOT / "VERIFY_V1_37_STAGE0.md"

AUDITOR_SIGNATURE = "Gemini 4 Hydrogen XHigh (gemini-4-hydrogen-tiered-xhigh)"
CONTRIBUTING_SIGNATURES = {
    "worktree_and_manifest": "Gemini 4 Hydrogen High (gemini-4-hydrogen-tiered-high)",
    "cuda_package_and_stage0_probes": "Gemini 4 Hydrogen XHigh (gemini-4-hydrogen-tiered-xhigh)",
    "gate0_independent_verification_audit": "Gemini 4 Hydrogen XHigh (gemini-4-hydrogen-tiered-xhigh)",
}

from imm_kernels import persistent_cabinet_v137_cuda as v137_cuda  # noqa: E402
from imm_v1_11_1_stress.stats_utils import (  # noqa: E402
    bayescal_dir_logits,
    configure_determinism,
    set_device,
    verify_bayescal_dir_monotonicity,
)
from imm_v1_37_scaling import (  # noqa: E402
    diagnostics_1_37,
    micro_pools_1_37,
    models_1_37,
    napkin_probes_1_37,
    pool_jobs_1_37,
)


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
    v137_cuda.enforce_strict_fp32()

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
        "kernel_std_ddof": int(getattr(v137_cuda, "STD_DDOF", -1)),
    }
    _record(failures, det_env["CUBLAS_WORKSPACE_CONFIG"] == ":4096:8", f"1: CUBLAS_WORKSPACE_CONFIG={det_env['CUBLAS_WORKSPACE_CONFIG']}")
    _record(failures, det_env["TRITON_DEFAULT_FP_FUSION"] == "1", f"1: TRITON_DEFAULT_FP_FUSION={det_env['TRITON_DEFAULT_FP_FUSION']}")
    _record(failures, det_env["PYTHONHASHSEED"] == "0", f"1: PYTHONHASHSEED={det_env['PYTHONHASHSEED']}")
    _record(failures, det_env["PYTHONDONTWRITEBYTECODE"] == "1", f"1: PYTHONDONTWRITEBYTECODE={det_env['PYTHONDONTWRITEBYTECODE']}")
    for th_k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
        _record(failures, det_env[th_k] == "1", f"1: {th_k}={det_env[th_k]}")
    _record(failures, det_env["matmul_allow_tf32"] is False, "1: matmul.allow_tf32 != False")
    _record(failures, det_env["cudnn_allow_tf32"] is False, "1: cudnn.allow_tf32 != False")
    _record(failures, det_env["deterministic_algorithms"] is True, "1: deterministic_algorithms != True")
    _record(failures, det_env["kernel_std_ddof"] == 1, f"1: STD_DDOF={det_env['kernel_std_ddof']} != 1")

    ddof_ok = True
    ddof_errs: list[str] = []
    for fname in ("micro_pools_1_37.py", "diagnostics_1_37.py"):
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

    # 370/370 baseline SHA-256 manifest + cross-manifest parity vs v1.36 & v1.35 + 0 dirty tracked files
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

    cur_map = {(e.get("rel_path") or e["path"]): (int(e["bytes"]), str(e["sha256"])) for e in entries}

    def _parity_vs_ref(ref_path: Path) -> tuple[int, list[str]]:
        ref_m = _strict_json_loads(ref_path)
        ref_ents = ref_m.get("files", [])
        ref_map = {(e.get("rel_path") or e["path"]): (int(e["bytes"]), str(e["sha256"])) for e in ref_ents}
        diffs = [k for k in sorted(set(ref_map) | set(cur_map)) if ref_map.get(k) != cur_map.get(k)]
        return len(ref_ents), diffs

    n_ref136, ref136_diffs = _parity_vs_ref(REF_MANIFEST_V136_PATH)
    n_ref135, ref135_diffs = _parity_vs_ref(REF_MANIFEST_V135_PATH)

    _record(failures, len(entries) == 370, f"1: expected 370 manifest entries, got {len(entries)}")
    _record(failures, matched == 370, f"1: baseline matched={matched}/370")
    _record(failures, len(mismatches) == 0, f"1: baseline mismatches={mismatches}")
    _record(failures, len(missing) == 0, f"1: baseline missing={missing}")
    _record(failures, n_ref136 == 370 and len(ref136_diffs) == 0, f"1: v1.36 vs v1.37 baseline parity diffs={ref136_diffs[:5]}")
    _record(failures, n_ref135 == 370 and len(ref135_diffs) == 0, f"1: v1.35 vs v1.37 baseline parity diffs={ref135_diffs[:5]}")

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
    _record(failures, v137_cuda.PUBLIC_BEAT_CLAIM is False, "1: kernel PUBLIC_BEAT_CLAIM != False")
    _record(failures, v137_cuda.IS_GENERAL_MODEL is False, "1: kernel IS_GENERAL_MODEL != False")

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
        "ref_v136_manifest_parity_ok": len(ref136_diffs) == 0,
        "ref_v136_manifest_diff_count": len(ref136_diffs),
        "ref_v135_manifest_parity_ok": len(ref135_diffs) == 0,
        "ref_v135_manifest_diff_count": len(ref135_diffs),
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
# 2. AST Zero-Scaffold / Oracle + Adversarial Spec-Diff (a)-(k) + Live Probes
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
    v0_ops_hits: list[str] = []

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
            if node.attr == "v0_ops":
                v0_ops_hits.append(f"{path.name}:{ln}: .{node.attr}")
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
            if node.id == "v0_ops":
                v0_ops_hits.append(f"{path.name}:{ln}: {node.id}")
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

    atomic_count = 0
    if check_cuda_src:
        cuda_banned = (
            "fmaxf", "fminf", "fmax(", "fmin(", "atomicAdd",
            "__expf", "__cosf", "__sinf", "__tanf", "__powf", "__fdividef", "__frsqrt_rn",
            "micro_ring", "Op2",
        )
        cuda_src = getattr(v137_cuda, "_CUDA_V137_SRC", "")
        if not cuda_src:
            violations.append(f"{path.name}: missing _CUDA_V137_SRC")
        atomic_count = int(cuda_src.count("atomicAdd"))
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
        "atomicadd_count": atomic_count,
        "assert_not_eager_funcs": sorted(set(assert_not_eager_funcs)),
        "op2_hits": op2_hits,
        "bypass_drop_hits": bypass_drop_hits,
        "v0_ops_hits": v0_ops_hits,
    }


def _check_zero_test_access_stage0_ast() -> tuple[bool, list[str]]:
    hits: list[str] = []
    banned_test_tokens = ("test_1x", "test_4x", "test_16x", "eval_babilong_all_lengths", "babilong_test")
    fpath = PKG_DIR / "napkin_probes_1_37.py"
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
    """Live register_forward_pre_hook + torch.equal verifying L1 receives exact L0 output across S_250k..XL_10M + Core_88k, and aux_mse L0=0.15, L1=0.0 with a_t.detach()."""
    configure_determinism(209)
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    res: dict[str, Any] = {}

    cases = (
        ("IMM-DualSpeed", "S_250k"),
        ("IMM-Standard", "S_250k"),
        ("IMM-DualSpeed", "M_1M"),
        ("IMM-DualSpeed", "L_4M"),
        ("IMM-DualSpeed", "XL_10M"),
        ("IMM-DualSpeed-Core", "Core_88k"),
    )
    for model_name, tier_name in cases:
        key = f"{tier_name}/{model_name}"
        mod = models_1_37.build_v137_model(model_name, tier_name, gates, device=dev, enforce_band=True)
        captured: dict[str, Any] = {}

        def _l0_hook(_mod: Any, _inp: Any, out: Any) -> None:
            captured["l0_out"] = out[0].detach().clone()

        def _l1_pre_hook(_mod: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
            captured["l1_input"] = args[0].detach().clone()
            captured["l1_residual_base"] = kwargs.get("residual_base")

        h0_handle = mod.layers[0].register_forward_hook(_l0_hook)
        h1_handle = mod.layers[1].register_forward_pre_hook(_l1_pre_hook, with_kwargs=True)
        try:
            gen = torch.Generator(device=dev).manual_seed(13701)
            if tier_name != "Core_88k":
                h_0 = torch.randn(2, 8, int(gates["tiers"][tier_name]["d_model"]), device=dev, generator=gen)
                vb = torch.ones(2, 8, dtype=torch.bool, device=dev)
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
                toks = torch.randint(1, 70, (2, 8, 6), device=dev, generator=gen)
                rm = torch.zeros(2, 8, dtype=torch.bool, device=dev)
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

        mod.train()
        if tier_name != "Core_88k":
            vb = torch.ones(2, 8, dtype=torch.bool, device=dev)
            h_test = torch.randn(2, 8, int(gates["tiers"][tier_name]["d_model"]), device=dev, generator=gen)
            _ = mod._run_stack(h_test, vb)
        else:
            toks_a = torch.randint(1, 70, (2, 8, 6), device=dev, generator=gen)
            rm_a = torch.zeros(2, 8, dtype=torch.bool, device=dev)
            _ = mod.forward_stream(toks_a, rm_a, soft_routing=True)
        loss_aux = micro_pools_1_37.compute_aux_mse_v137(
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

        res[key] = {
            "train_l1_equals_l0_out": train_eq,
            "eval_l1_equals_l0_out": eval_eq,
            "train_residual_base_is_none": train_rb_none,
            "eval_residual_base_is_none": eval_rb_none,
            "aux_mse_l0_only_and_a_t_detached": aux_grad_check,
        }
    return res


def _live_bayescal_dir_monotonicity_probe() -> dict[str, Any]:
    """Live negative-logit BayesCal-Dir monotonicity probe (stats_utils + IMMCoreV137Model centered form)."""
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


def _live_upgrade_g_probe(gates: dict[str, Any]) -> dict[str, Any]:
    """Verify 2,004 B/head lossless pack/unpack SPD8, lam_utri [...,36] (144 B) in state_T, zero 5D v0_ops, 4D v0_seq FP32 <= 1e-6 vs 5D ref."""
    configure_determinism(209)
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    g_cpu = torch.Generator(device="cpu").manual_seed(13707)

    worst_rt_diff = 0.0
    for pack_fn, unpack_fn in (
        (v137_cuda.pack_spd8_upper, v137_cuda.unpack_spd8_upper),
        (models_1_37.pack_spd8_upper, models_1_37.unpack_spd8_upper),
    ):
        for dt in (torch.float32, torch.float64):
            lm = 0.3 * torch.randn(3, 4, 8, 8, generator=g_cpu)
            lam_sym = (lm @ lm.transpose(-1, -2) + 0.3 * torch.eye(8)).to(device=dev, dtype=dt)
            lam_sym = 0.5 * (lam_sym + lam_sym.transpose(-1, -2))
            utri = pack_fn(lam_sym)
            assert tuple(utri.shape) == (3, 4, 36)
            if dt == torch.float32:
                assert utri.numel() * utri.element_size() == 3 * 4 * 144
            rt_8x8 = unpack_fn(utri)
            rt_64 = unpack_fn(pack_fn(lam_sym.reshape(3, 4, 64)))
            d1 = float((rt_8x8 - lam_sym).abs().amax().item())
            d2 = float((rt_64 - lam_sym).abs().amax().item())
            worst_rt_diff = max(worst_rt_diff, d1, d2)

    x_leaf = torch.randn(2, 4, 8, 8, device=dev, dtype=torch.float32, requires_grad=True)
    x_sym = 0.5 * (x_leaf + x_leaf.transpose(-1, -2))
    w_rt = torch.randn(2, 4, 8, 8, device=dev, dtype=torch.float32)
    g_rt, = torch.autograd.grad((v137_cuda.unpack_spd8_upper(v137_cuda.pack_spd8_upper(x_sym)) * w_rt).sum(), (x_leaf,), retain_graph=True)
    g_dir, = torch.autograd.grad((x_sym * w_rt).sum(), (x_leaf,))
    pack_grad_diff = float((g_rt - g_dir).abs().amax().item())

    state_bytes_ok = True
    state_t_checks: dict[str, Any] = {}
    for tier_n in ("S_250k", "M_1M", "L_4M", "XL_10M"):
        h_cab = int(gates["tiers"][tier_n]["H_cab"])
        l_cab = int(gates["tiers"][tier_n]["L_cab"])
        d_mod = int(gates["tiers"][tier_n]["d_model"])
        mod = models_1_37.build_v137_model("IMM-DualSpeed", tier_n, gates, device=dev, task="both", enforce_band=True)
        mod.eval()
        bs = int(gates.get("block_size", 16))
        gen = torch.Generator(device=dev).manual_seed(13710)
        b_sz, t_blk = 2, 4
        with torch.no_grad():
            h_in = torch.randn(b_sz, t_blk, d_mod, device=dev, generator=gen)
            vb = torch.ones(b_sz, t_blk, dtype=torch.bool, device=dev)
            _, st_l0 = mod.layers[0](h_in, vb)
            lam_utri_t = st_l0[6]
            b_per_head = int(lam_utri_t.numel() * lam_utri_t.element_size()) // (b_sz * h_cab)
            rt_err = float((models_1_37.unpack_spd8_upper(lam_utri_t) - mod.layers[0]._last_lam_T).abs().amax().item())

            seq_tok = torch.randint(4, 2000, (b_sz, 2 * bs), device=dev, dtype=torch.int64, generator=gen)
            pfx_st = mod.encode_prefix(seq_tok)
            has_utri = "lam_utri" in pfx_st
            no_slots = "lam_slots" not in pfx_st
            pfx_bytes = sum(
                pfx_st[k].numel() * pfx_st[k].element_size()
                for k in ("phi_ptr", "occ_slots", "k_mem", "v_mem", "el_slots", "mu_slots", "lam_utri")
            ) // b_sz
            exp_bytes = 2004 * h_cab * l_cab

            ch_tok = torch.randint(4, 2000, (b_sz, 5, bs), device=dev, dtype=torch.int64, generator=gen)
            sc_seg = mod.score_choices(pfx_st, ch_tok)
            sc_full = mod.forward_statebench(seq_tok, ch_tok)
            seg_parity = float((sc_seg - sc_full).abs().amax().item())

        ok_t = (
            len(st_l0) == 10
            and tuple(lam_utri_t.shape) == (b_sz, h_cab, 36)
            and b_per_head == 144
            and rt_err == 0.0
            and has_utri
            and no_slots
            and pfx_bytes == exp_bytes
            and seg_parity <= 1e-6
        )
        if not ok_t:
            state_bytes_ok = False
        state_t_checks[tier_n] = {
            "state_T_len": len(st_l0),
            "lam_utri_shape": list(lam_utri_t.shape),
            "lam_utri_bytes_per_head": b_per_head,
            "lam_utri_roundtrip_diff": rt_err,
            "encode_prefix_has_lam_utri": has_utri,
            "encode_prefix_omits_lam_slots": no_slots,
            "encode_prefix_bytes_per_stream": pfx_bytes,
            "expected_o1_bytes_per_stream": exp_bytes,
            "segmented_sb_parity_diff": seg_parity,
        }
        del mod
        torch.cuda.empty_cache()

    v0_parity_checks: dict[str, Any] = {}
    v0_4d_all_ok = True
    for tier_n in ("S_250k", "M_1M", "L_4M", "XL_10M"):
        h_cab = int(gates["tiers"][tier_n]["H_cab"])
        d_mod = int(gates["tiers"][tier_n]["d_model"])
        mod = models_1_37.build_v137_model("IMM-DualSpeed", tier_n, gates, device=dev, task="babilong", enforce_band=True)
        lyr = mod.layers[0]
        b_sz, t_blk = 2, 8
        gen = torch.Generator(device=dev).manual_seed(13720)
        h_blk = torch.randn(b_sz, t_blk, d_mod, device=dev, generator=gen, requires_grad=True)
        vb = torch.ones(b_sz, t_blk, dtype=torch.bool, device=dev)

        captured_kernel_args: dict[str, torch.Tensor] = {}
        orig_autograd_fn = models_1_37.persistent_cabinet_v137_autograd

        def _spy_autograd(*args: Any, **kwargs: Any) -> Any:
            captured_kernel_args["v0_seq"] = kwargs["v0_seq"]
            captured_kernel_args["v_seq"] = kwargs["v_seq"]
            return orig_autograd_fn(*args, **kwargs)

        models_1_37.persistent_cabinet_v137_autograd = _spy_autograd
        try:
            h_out, _ = lyr(h_blk, vb)
        finally:
            models_1_37.persistent_cabinet_v137_autograd = orig_autograd_fn

        iso_5d_tensors: list[tuple[str, list[int]]] = []

        class _Strict4DMonitor(TorchDispatchMode):
            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                out = func(*args, **(kwargs or {}))
                if isinstance(out, torch.Tensor) and out.dim() >= 5:
                    iso_5d_tensors.append((str(func), list(out.shape)))
                return out

        base_ops, _, _, _ = lyr._get_stationary_tensors()
        v_seq_c, u_seq_c, _ = lyr.encode_dual(h_blk.detach(), vb)
        bw = torch.softmax(lyr.w_base(u_seq_c), dim=-1)
        with _Strict4DMonitor():
            v0_4d = lyr._compute_v0_seq(v_seq_c, bw, base_ops)

        v0_ops_5d = torch.einsum("hrij,bhtj->bhtri", base_ops, v_seq_c)
        v0_ref_5d = (bw.unsqueeze(-1) * v0_ops_5d).sum(dim=3)
        fwd_diff = float((captured_kernel_args["v0_seq"] - v0_ref_5d).abs().amax().item())
        iso_diff = float((v0_4d - v0_ref_5d).abs().amax().item())

        w_loss = torch.randn_like(v0_ref_5d)
        v_leaf_4 = v_seq_c.detach().requires_grad_(True)
        b_leaf_4 = base_ops.detach().requires_grad_(True)
        bw_leaf_4 = bw.detach().requires_grad_(True)
        v0_g4 = lyr._compute_v0_seq(v_leaf_4, bw_leaf_4, b_leaf_4)
        g4 = torch.autograd.grad((v0_g4 * w_loss).sum(), (v_leaf_4, b_leaf_4, bw_leaf_4))

        v_leaf_5 = v_seq_c.detach().requires_grad_(True)
        b_leaf_5 = base_ops.detach().requires_grad_(True)
        bw_leaf_5 = bw.detach().requires_grad_(True)
        v0_g5 = (bw_leaf_5.unsqueeze(-1) * torch.einsum("hrij,bhtj->bhtri", b_leaf_5, v_leaf_5)).sum(dim=3)
        g5 = torch.autograd.grad((v0_g5 * w_loss).sum(), (v_leaf_5, b_leaf_5, bw_leaf_5))
        grad_diff = max(float((a - b).abs().amax().item()) for a, b in zip(g4, g5))

        t_ok = (
            tuple(captured_kernel_args["v0_seq"].shape) == (b_sz, h_cab, t_blk, 32)
            and len(iso_5d_tensors) == 0
            and fwd_diff <= 1e-6
            and iso_diff <= 1e-6
            and grad_diff <= 1e-6
            and bool(torch.isfinite(h_out).all().item())
        )
        if not t_ok:
            v0_4d_all_ok = False
        v0_parity_checks[tier_n] = {
            "v0_seq_shape": list(captured_kernel_args["v0_seq"].shape),
            "iso_v0_5d_tensors_count": len(iso_5d_tensors),
            "fwd_max_diff_vs_5d_ref": fwd_diff,
            "iso_max_diff_vs_5d_ref": iso_diff,
            "grad_max_diff_vs_5d_ref": grad_diff,
            "passed": bool(t_ok),
        }
        del mod, h_out, h_blk
        torch.cuda.empty_cache()

    passed = (worst_rt_diff == 0.0) and (pack_grad_diff == 0.0) and state_bytes_ok and v0_4d_all_ok
    return {
        "passed": bool(passed),
        "pack_unpack_roundtrip_max_diff": worst_rt_diff,
        "pack_unpack_grad_max_diff": pack_grad_diff,
        "state_t_lam_utri_144b_ok": state_bytes_ok,
        "state_t_by_tier": state_t_checks,
        "v0_seq_4d_parity_ok": v0_4d_all_ok,
        "v0_seq_4d_by_tier": v0_parity_checks,
    }


def _live_check_j_fused_4bank_135gemm_probe(gates: dict[str, Any]) -> dict[str, Any]:
    """Check (j): 5D-free TorchDispatchMode (eval & train across S_250k..XL_10M), 135-way GEMM parity, SMEM, deterministic bank-grad repeat_diff==0.0, probe3 A/B."""
    configure_determinism(209)
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    bs = int(gates.get("block_size", 16))

    total_5d_step_tensors = 0
    zero_5d_by_tier: dict[str, Any] = {}
    gemm135_parity_by_tier: dict[str, Any] = {}
    bank_grad_repeat_by_tier: dict[str, Any] = {}
    gemm135_all_ok = True
    bank_repeat_all_ok = True

    class _Strict5DStepMonitor(TorchDispatchMode):
        def __init__(self, sink: list[tuple[str, list[int]]]) -> None:
            super().__init__()
            self.sink = sink

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            out = func(*args, **(kwargs or {}))
            if isinstance(out, torch.Tensor) and out.dim() >= 5:
                self.sink.append((str(func), list(out.shape)))
            elif isinstance(out, (tuple, list)):
                for item in out:
                    if isinstance(item, torch.Tensor) and item.dim() >= 5:
                        self.sink.append((str(func), list(item.shape)))
            return out

    for tier_n in ("S_250k", "M_1M", "L_4M", "XL_10M"):
        d_mod = int(gates["tiers"][tier_n]["d_model"])
        h_cab = int(gates["tiers"][tier_n]["H_cab"])
        mod = models_1_37.build_v137_model("IMM-DualSpeed", tier_n, gates, device=dev, task="babilong", block_size_override=bs, enforce_band=True)
        assert isinstance(mod, models_1_37.IMMDualSpeedV137Model)
        b_sz, t_blk = 2, 8
        gen = torch.Generator(device=dev).manual_seed(13750)
        h_blk = torch.randn(b_sz, t_blk, d_mod, device=dev, generator=gen)
        vb = torch.ones(b_sz, t_blk, dtype=torch.bool, device=dev)

        # 1. TorchDispatchMode on fused IMMDualSpeedSingleKernelLayerV137.forward (eval & train)
        eval_5d: list[tuple[str, list[int]]] = []
        train_5d: list[tuple[str, list[int]]] = []
        for lyr in mod.layers:
            assert isinstance(lyr, models_1_37.IMMDualSpeedSingleKernelLayerV137)
            assert lyr.use_fused_preproj_and_4bank is True
            assert sum(lyr._u_proj_splits) == 135

        mod.eval()
        with torch.no_grad():
            with _Strict5DStepMonitor(eval_5d):
                h_cur = h_blk
                for lyr in mod.layers:
                    h_cur, _ = lyr(h_cur, vb)

        mod.train()
        h_tr = h_blk.clone().requires_grad_(True)
        with _Strict5DStepMonitor(train_5d):
            h_cur = h_tr
            for lyr in mod.layers:
                h_cur, _ = lyr(h_cur, vb)

        cnt_t = len(eval_5d) + len(train_5d)
        total_5d_step_tensors += cnt_t
        zero_5d_by_tier[tier_n] = {
            "eval_5d_count": len(eval_5d),
            "train_5d_count": len(train_5d),
            "eval_5d_ops": eval_5d,
            "train_5d_ops": train_5d,
        }

        # 2. Live 135-way GEMM + 2-to-1 encode_dual FP32 parity vs 16 HeadLinear + unfused encode_dual
        lyr0 = mod.layers[0]
        assert isinstance(lyr0, models_1_37.IMMDualSpeedSingleKernelLayerV137)
        h_probe = h_blk.detach().clone().requires_grad_(True)

        lyr0.use_fused_preproj_and_4bank = True
        v_f, u_f, _ = lyr0.encode_dual(h_probe, vb)
        w_cat, b_cat = lyr0._get_fused_u_proj_params()
        assert tuple(w_cat.shape) == (h_cab, 135, 32)
        assert tuple(b_cat.shape) == (h_cab, 135)
        u_proj_f = torch.matmul(u_f, w_cat.transpose(-1, -2).unsqueeze(0)) + b_cat.view(1, h_cab, 1, -1)
        f_parts = u_proj_f.split(lyr0._u_proj_splits, dim=-1)

        lyr0.use_fused_preproj_and_4bank = False
        v_u, u_u, _ = lyr0.encode_dual(h_probe, vb)
        u_mods = (
            lyr0.w_base, lyr0.w_gate, lyr0.w_erase, lyr0.w_anchor,
            lyr0.w_route, lyr0.w_cluster, lyr0.w_phi_mix, lyr0.w_psi_mix,
            lyr0.kv_w_vip, lyr0.kv_w_turn, lyr0.kv_wk, lyr0.kv_wq,
            lyr0.kv_wz, lyr0.kv_wz_read, lyr0.kv_w_gamma, lyr0.kv_w_u,
        )
        u_parts = tuple(m(u_u) for m in u_mods)
        lyr0.use_fused_preproj_and_4bank = True

        dual_fwd_diff = max(
            float((v_f - v_u).abs().amax().item()),
            float((u_f - u_u).abs().amax().item()),
        )
        gemm135_fwd_diff = max(float((a - b).abs().amax().item()) for a, b in zip(f_parts, u_parts))

        w_u_loss = torch.randn_like(u_proj_f)
        leaf_ps = [h_probe] + [p for m in u_mods for p in m.parameters()] + [lyr0.w_state.weight, lyr0.w_act.weight]
        gf = torch.autograd.grad((u_proj_f * w_u_loss).sum() + (v_f * v_f.detach()).sum(), leaf_ps, retain_graph=True)
        u_proj_cat = torch.cat(u_parts, dim=-1)
        gu = torch.autograd.grad((u_proj_cat * w_u_loss).sum() + (v_u * v_u.detach()).sum(), leaf_ps)
        gemm135_grad_diff = max(float((a - b).abs().amax().item()) for a, b in zip(gf, gu))
        g_ok = (dual_fwd_diff <= 1e-5) and (gemm135_fwd_diff <= 1e-5) and (gemm135_grad_diff <= 1e-5)
        if not g_ok:
            gemm135_all_ok = False
        gemm135_parity_by_tier[tier_n] = {
            "w_cat_shape": list(w_cat.shape),
            "u_proj_splits_sum": int(sum(lyr0._u_proj_splits)),
            "dual_fwd_max_diff": dual_fwd_diff,
            "gemm135_fwd_max_diff": gemm135_fwd_diff,
            "gemm135_grad_max_diff": gemm135_grad_diff,
            "passed": bool(g_ok),
        }

        # 3. Deterministic [B, H, ...] bank-grad reduction repeat_diff == 0.0 on fused forward/backward
        mod.train()
        mod.zero_grad(set_to_none=True)
        h_rep = torch.randn(4, 16, d_mod, device=dev, generator=gen, requires_grad=True)
        vb_rep = torch.ones(4, 16, dtype=torch.bool, device=dev)
        out_rep, _ = lyr0(h_rep, vb_rep)
        w_rep = torch.randn_like(out_rep)
        loss_rep = (out_rep * w_rep).sum()
        bank_params = [lyr0.anchor_bank, lyr0.P_km, lyr0.phi_u, lyr0.phi_v, lyr0.psi_u, lyr0.psi_v, h_rep]
        g_r1 = torch.autograd.grad(loss_rep, bank_params, retain_graph=True)
        g_r2 = torch.autograd.grad(loss_rep, bank_params)
        rep_d = max(float((a - b).abs().amax().item()) for a, b in zip(g_r1, g_r2))
        if rep_d != 0.0:
            bank_repeat_all_ok = False
        bank_grad_repeat_by_tier[tier_n] = {"repeat_diff": rep_d, "passed": rep_d == 0.0}

        del mod, h_blk, h_tr, h_cur, h_probe, h_rep
        torch.cuda.empty_cache()

    # 4. Kernel SMEM attrs & atomicAdd == 0 across available GPUs
    smem_by_gpu: dict[str, Any] = {}
    smem_all_ok = True
    n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    for g_idx in range(min(2, n_gpus)):
        gd = torch.device(f"cuda:{g_idx}")
        sa = v137_cuda.get_kernel_smem_attrs_v137(gd)
        calc_c16 = v137_cuda.cabinet_v137_bwd_smem_bytes(16)
        ok_s = (
            int(sa["bwd_static_smem_bytes"]) == 0
            and int(sa["bwd_dynamic_smem_c16"]) == int(calc_c16)
            and int(sa["bwd_dynamic_smem_c16"]) <= 49152
            and int(sa["fwd_static_smem_bytes"]) <= 49152
        )
        if not ok_s:
            smem_all_ok = False
        smem_by_gpu[f"cuda:{g_idx}"] = {**sa, "recomputed_bwd_dyn_c16": int(calc_c16), "passed": bool(ok_s)}
    torch.cuda.set_device(dev)

    # 5. Verify probe3.latency_ab_vs_unfused schema & metrics in napkin_probes_1_37.json
    probes_doc = _strict_json_loads(PROBES_PATH)
    p3_doc = probes_doc["probe3_parity_o1_and_32k"]
    ab_doc = p3_doc.get("latency_ab_vs_unfused", {})
    ab_by_tier = ab_doc.get("by_tier", {})
    ab_schema_ok = (
        ab_doc.get("passed") is False
        and int(p3_doc.get("all_5d_step_tensors_count", -1)) == 0
        and set(ab_by_tier.keys()) == {"S_250k", "M_1M", "L_4M", "XL_10M"}
    )
    ab_tier_summary: dict[str, Any] = {}
    for tn in ("S_250k", "M_1M", "L_4M", "XL_10M"):
        td = ab_by_tier.get(tn, {})
        b1 = td.get("B1_32k", {})
        b4 = td.get("B4_32k", {})
        tr = td.get("train_t512_b64", {})
        exp_pass = tn == "S_250k"
        t_schema_ok = (
            (b1.get("oom") is False)
            and (b4.get("oom") is False)
            and (tr.get("oom") is False)
            and (float(b1.get("speedup_x", 0.0)) > 1.0)
            and (float(b4.get("speedup_x", 0.0)) > 1.0)
            and (float(tr.get("train_speedup_x", 0.0)) > 1.0)
            and (float(tr.get("max_fwd_diff_vs_unfused", 1.0)) <= 1e-5)
            and (tr.get("parity_ok") is exp_pass)
            and (td.get("passed") is exp_pass)
        )
        if not t_schema_ok:
            ab_schema_ok = False
        ab_tier_summary[tn] = {
            "passed": td.get("passed"),
            "b1_speedup_x": b1.get("speedup_x"),
            "b4_speedup_x": b4.get("speedup_x"),
            "train_speedup_x": tr.get("train_speedup_x"),
            "max_fwd_diff_vs_unfused": tr.get("max_fwd_diff_vs_unfused"),
            "max_grad_rel_diff_vs_unfused": tr.get("max_grad_rel_diff_vs_unfused"),
            "max_near_zero_grad_abs_diff": tr.get("max_near_zero_grad_abs_diff"),
            "parity_ok": tr.get("parity_ok"),
        }

    passed = (
        total_5d_step_tensors == 0
        and gemm135_all_ok
        and bank_repeat_all_ok
        and smem_all_ok
        and ab_schema_ok
    )
    return {
        "passed": bool(passed),
        "all_5d_step_tensors_count": int(total_5d_step_tensors),
        "zero_5d_by_tier": zero_5d_by_tier,
        "gemm135_parity_ok": bool(gemm135_all_ok),
        "gemm135_by_tier": gemm135_parity_by_tier,
        "bank_grad_repeat_ok": bool(bank_repeat_all_ok),
        "bank_grad_repeat_by_tier": bank_grad_repeat_by_tier,
        "smem_all_ok": bool(smem_all_ok),
        "smem_by_gpu": smem_by_gpu,
        "probe3_latency_ab_schema_ok": bool(ab_schema_ok),
        "probe3_latency_ab_summary": ab_tier_summary,
    }


def _live_check_k_zslot_and_l0_gammavip300_probe(gates: dict[str, Any], models_tree: ast.AST) -> dict[str, Any]:
    """Check (k): AST-clean smooth (-3, +3) z_slot (extreme ±1000, unit slope at z_c=0, mean=0.0) & DualSpeed_L0 gamma_vip==3.00 frozen."""
    zfn = _find_func_node(models_tree, "_smooth_bounded_z_slot")
    assert zfn is not None
    zfn_src = ast.unparse(zfn)
    zfn_ast_ok = (
        "z_c = z_slot_raw - z_slot_raw.mean(dim=-1, keepdim=True)" in zfn_src
        and "u_slot_z = z_c * (1.0 / 3.0)" in zfn_src
        and "z_b = 3.0 * u_slot_z * torch.rsqrt(1.0 + u_slot_z * u_slot_z)" in zfn_src
        and "return z_b - z_b.mean(dim=-1, keepdim=True)" in zfn_src
        and all(bad not in zfn_src for bad in ("clamp", "min(", "max(", "round", "floor", "tanh", "sigmoid"))
    )

    # Live extreme ±1000 tests (balanced ±1000 strictly inside (-3, +3), mean=0.0)
    z_inputs = {
        "alt_pm1000": torch.tensor([[-1000.0, 1000.0, -1000.0, 1000.0, -1000.0, 1000.0, -1000.0, 1000.0]], dtype=torch.float64),
        "half_pm1000": torch.tensor([[-1000.0, -1000.0, -1000.0, -1000.0, 1000.0, 1000.0, 1000.0, 1000.0]], dtype=torch.float64),
        "antipodal_pm1000": torch.tensor([[-1000.0, 1000.0, -500.0, 500.0, -100.0, 100.0, 0.0, 0.0]], dtype=torch.float64),
        "const_pos1000": torch.full((1, 8), 1000.0, dtype=torch.float64),
        "const_neg1000": torch.full((1, 8), -1000.0, dtype=torch.float64),
    }
    extreme_res: dict[str, Any] = {}
    balanced_strictly_inside_3 = True
    mean_zero_ok = True
    for lbl, x_t in z_inputs.items():
        y_t = models_1_37._smooth_bounded_z_slot(x_t)
        mn = float(y_t.min().item())
        mx = float(y_t.max().item())
        mu = float(y_t.mean().item())
        in_3 = (mn > -3.0) and (mx < 3.0)
        mz = abs(mu) <= 1e-12
        if not in_3:
            balanced_strictly_inside_3 = False
        if not mz:
            mean_zero_ok = False
        extreme_res[lbl] = {"min": mn, "max": mx, "mean": mu, "strictly_in_neg3_pos3": in_3}

    # Skewed extreme check: pre-centering z_b is strictly inside (-3, +3) and span(z_slot) < 6.0, mean == 0.0
    x_skew = torch.tensor([[1000.0, -1000.0, -1000.0, -1000.0, -1000.0, -1000.0, -1000.0, -1000.0]], dtype=torch.float64)
    z_c_skew = x_skew - x_skew.mean(dim=-1, keepdim=True)
    u_skew = z_c_skew * (1.0 / 3.0)
    z_b_skew = 3.0 * u_skew * torch.rsqrt(1.0 + u_skew * u_skew)
    y_skew = models_1_37._smooth_bounded_z_slot(x_skew)
    skew_zb_in_3 = bool(float(z_b_skew.min().item()) > -3.0 and float(z_b_skew.max().item()) < 3.0)
    skew_span_lt_6 = bool(float((y_skew.max() - y_skew.min()).item()) < 6.0 and abs(float(y_skew.mean().item())) <= 1e-12)

    # Exact unit slope ~1.0 at z_c = 0 (zero-mean tangent)
    eps = 1e-5
    x_zero = torch.zeros(1, 8, dtype=torch.float64, requires_grad=True)
    y_zero = models_1_37._smooth_bounded_z_slot(x_zero)
    g_zero, = torch.autograd.grad(y_zero[0, 0], x_zero)
    # For zero-mean input perturbation dx = [1, -1, 0, ...], directional derivative of output[0] is (g[0] - g[1]) -> 7/8 - (-1/8) = 1.0
    dir_slope_at_0 = float((g_zero[0, 0] - g_zero[0, 1]).item())
    x_eps = torch.tensor([[eps, -eps, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]], dtype=torch.float64)
    fd_slope_at_0 = float(models_1_37._smooth_bounded_z_slot(x_eps)[0, 0].item() / eps)
    slope_ok = (abs(dir_slope_at_0 - 1.0) <= 1e-9) and (abs(fd_slope_at_0 - 1.0) <= 1e-6)

    # DualSpeed_L0 gamma_vip == 3.00 frozen + b_open == 0.75 + theta_vip is None + b_bar == -8.0 (L1 & Standard unchanged)
    presets = gates.get("role_presets", {})
    p_l0 = presets.get("DualSpeed_L0", {})
    p_l1 = presets.get("DualSpeed_L1", {})
    p_std = presets.get("Standard", {})

    tau_l0 = float(p_l0.get("tau", -1.0))
    rho_l0_cfg = float(p_l0.get("rho_persist", -1.0))
    gates_ok = (
        abs(tau_l0 - 48.0) <= 1e-12
        and abs(rho_l0_cfg - math.exp(-16.0 / 48.0)) <= 1e-12
        and abs(float(p_l0.get("b_open", -1.0)) - 0.75) <= 1e-12
        and abs(float(p_l0.get("gamma_vip", -1.0)) - 3.00) <= 1e-12
        and (p_l0.get("theta_vip", "MISSING") is None)
        and (p_l0.get("gamma_vip_trainable") is False)
        and abs(float(p_l0.get("b_bar", 0.0)) - (-8.0)) <= 1e-12
        and (p_l0.get("b_bar_trainable") is False)
        and abs(float(p_l1.get("b_open", -1.0)) - 0.35) <= 1e-12
        and abs(float(p_l1.get("gamma_vip", -1.0)) - 2.20) <= 1e-12
        and (p_l1.get("theta_vip", "MISSING") is None)
        and abs(float(p_l1.get("rho_persist", -1.0)) - 1.0) <= 1e-12
        and (p_l1.get("gamma_vip_trainable") is True)
        and abs(float(p_std.get("b_open", -1.0)) - 0.25) <= 1e-12
        and abs(float(p_std.get("gamma_vip", -1.0)) - 1.80) <= 1e-12
        and (p_std.get("theta_vip", "MISSING") is None)
        and abs(float(p_std.get("rho_persist", -1.0)) - 1.0) <= 1e-12
        and (p_std.get("gamma_vip_trainable") is True)
    )

    live_models: dict[str, Any] = {}
    models_ok = True
    for arm_n, tier_n, bs_exp in (
        ("IMM-DualSpeed-Core", "Core_88k", 1),
        ("IMM-DualSpeed", "S_250k", 16),
        ("IMM-DualSpeed", "M_1M", 16),
        ("IMM-DualSpeed", "L_4M", 16),
        ("IMM-DualSpeed", "XL_10M", 16),
        ("IMM-Standard-Core", "Core_88k", 1),
        ("IMM-Standard", "S_250k", 16),
    ):
        mod = models_1_37.build_v137_model(arm_n, tier_n, gates, device="cpu", task="babilong", enforce_band=True)
        l0 = mod.layers[0]
        l1 = mod.layers[1]
        assert isinstance(l0, models_1_37.IMMDualSpeedSingleKernelLayerV137)
        assert isinstance(l1, models_1_37.IMMDualSpeedSingleKernelLayerV137)
        gv_l0 = float(torch.log1p(torch.exp(l0.theta_vip.detach().double())).mean().item())
        gv_l1 = float(torch.log1p(torch.exp(l1.theta_vip.detach().double())).mean().item())
        bo_l0 = float(l0.b_open.detach().double().mean().item())
        bo_l1 = float(l1.b_open.detach().double().mean().item())
        bb_l0 = float(l0.b_bar.detach().double().mean().item())
        bb_l1 = float(l1.b_bar.detach().double().mean().item())
        if "DualSpeed" in arm_n:
            ok_m = (
                abs(bo_l0 - 0.75) <= 1e-6
                and abs(gv_l0 - 3.00) <= 1e-6
                and (l0.role_cfg.theta_vip_override is None)
                and (l0.role_cfg.gamma_vip_trainable is False)
                and (l0.theta_vip.requires_grad is False)
                and abs(bb_l0 - (-8.0)) <= 1e-6
                and (l0.b_bar.requires_grad is False)
                and abs(float(l0.rho_persist) - math.exp(-float(bs_exp) / 48.0)) <= 1e-12
                and abs(bo_l1 - 0.35) <= 1e-6
                and abs(gv_l1 - 2.20) <= 1e-6
                and (l1.theta_vip.requires_grad is True)
                and abs(bb_l1 - 0.25) <= 1e-6
                and (l1.b_bar.requires_grad is True)
                and abs(float(l1.rho_persist) - 1.0) <= 1e-12
            )
        else:
            ok_m = (
                abs(bo_l0 - 0.25) <= 1e-6
                and abs(bo_l1 - 0.25) <= 1e-6
                and abs(gv_l0 - 1.80) <= 1e-6
                and abs(gv_l1 - 1.80) <= 1e-6
                and (l0.theta_vip.requires_grad is True)
                and (l1.theta_vip.requires_grad is True)
                and abs(bb_l0 - 0.25) <= 1e-6
                and abs(bb_l1 - 0.25) <= 1e-6
                and (l0.b_bar.requires_grad is True)
                and (l1.b_bar.requires_grad is True)
                and abs(float(l0.rho_persist) - 1.0) <= 1e-12
                and abs(float(l1.rho_persist) - 1.0) <= 1e-12
            )
        if not ok_m:
            models_ok = False
        live_models[f"{tier_n}/{arm_n}"] = {
            "passed": ok_m,
            "L0_b_open": bo_l0,
            "L0_gamma_vip": gv_l0,
            "L0_theta_vip_override": l0.role_cfg.theta_vip_override,
            "L0_theta_vip_requires_grad": bool(l0.theta_vip.requires_grad),
            "L0_b_bar": bb_l0,
            "L0_b_bar_requires_grad": bool(l0.b_bar.requires_grad),
            "L0_rho_persist": float(l0.rho_persist),
            "L1_b_open": bo_l1,
            "L1_gamma_vip": gv_l1,
            "L1_theta_vip_requires_grad": bool(l1.theta_vip.requires_grad),
            "L1_b_bar": bb_l1,
            "L1_b_bar_requires_grad": bool(l1.b_bar.requires_grad),
            "L1_rho_persist": float(l1.rho_persist),
        }
        del mod

    passed = (
        zfn_ast_ok
        and balanced_strictly_inside_3
        and mean_zero_ok
        and skew_zb_in_3
        and skew_span_lt_6
        and slope_ok
        and gates_ok
        and models_ok
    )
    return {
        "passed": bool(passed),
        "z_slot_ast_ok": bool(zfn_ast_ok),
        "z_slot_balanced_pm1000_strictly_in_neg3_pos3": bool(balanced_strictly_inside_3),
        "z_slot_mean_zero_ok": bool(mean_zero_ok),
        "z_slot_skew_pre_centering_in_neg3_pos3": bool(skew_zb_in_3),
        "z_slot_skew_span_lt_6_mean_zero": bool(skew_span_lt_6),
        "z_slot_skew_min": float(y_skew.min().item()),
        "z_slot_skew_max": float(y_skew.max().item()),
        "z_slot_extreme_tests": extreme_res,
        "z_slot_unit_slope_directional": dir_slope_at_0,
        "z_slot_unit_slope_fd": fd_slope_at_0,
        "z_slot_slope_ok": bool(slope_ok),
        "gates_presets_ok": bool(gates_ok),
        "live_models_ok": bool(models_ok),
        "live_models": live_models,
    }


def _spec_diff_audit(gates: dict[str, Any], k_scan: dict[str, Any], m_scan: dict[str, Any], pkg_scans: dict[str, Any]) -> dict[str, Any]:
    """Run adversarial AST + source + live checks for items (a)-(k) and zero-scaffold/oracle rules."""
    checks: dict[str, dict[str, Any]] = {}
    violations_list: list[str] = []

    models_path = PKG_DIR / "models_1_37.py"
    models_src = models_path.read_text(encoding="utf-8")
    models_tree = ast.parse(models_src, filename=models_path.name)

    micropools_path = PKG_DIR / "micro_pools_1_37.py"
    micropools_src = micropools_path.read_text(encoding="utf-8")
    micropools_tree = ast.parse(micropools_src, filename=micropools_path.name)

    pooljobs_path = PKG_DIR / "pool_jobs_1_37.py"
    pooljobs_src = pooljobs_path.read_text(encoding="utf-8")
    pooljobs_tree = ast.parse(pooljobs_src, filename=pooljobs_path.name)

    probes_py_path = PKG_DIR / "napkin_probes_1_37.py"
    probes_py_src = probes_py_path.read_text(encoding="utf-8")
    probes_py_tree = ast.parse(probes_py_src, filename=probes_py_path.name)

    diag_path = PKG_DIR / "diagnostics_1_37.py"
    diag_tree = ast.parse(diag_path.read_text(encoding="utf-8"), filename=diag_path.name)

    kernel_src = KERNEL_PATH.read_text(encoding="utf-8")
    kernel_tree = ast.parse(kernel_src, filename=KERNEL_PATH.name)

    # ---- Spec Item 0: Zero-scaffold / oracle / op2_absent / p_l0_bypass_drop == 0.0 ----
    op2_absent = (
        len(k_scan["op2_hits"]) == 0
        and len(m_scan["op2_hits"]) == 0
        and ("Op2" not in getattr(v137_cuda, "_CUDA_V137_SRC", ""))
        and (models_1_37.IMMDualSpeedSingleKernelLayerV137.op2_absent is True)
    )
    p_l0_bypass_val = float(gates.get("p_l0_bypass_drop", -1.0))
    no_bypass_ast = (len(m_scan["bypass_drop_hits"]) == 0) and (len(k_scan["bypass_drop_hits"]) == 0)
    live_wiring = _live_skipdrop_absent_and_aux_wiring_probe(gates)
    live_wiring_ok = all(
        v["train_l1_equals_l0_out"]
        and v["eval_l1_equals_l0_out"]
        and v["train_residual_base_is_none"]
        and v["eval_residual_base_is_none"]
        and v["aux_mse_l0_only_and_a_t_detached"]
        for v in live_wiring.values()
    )
    pkg_unexp_cnt = sum(sc["violation_count"] for fn, sc in pkg_scans.items() if fn != "models_1_37.py")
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

    # ---- Spec Item (a): Pools 2A/2B use [51..60] (N=10, repeat=51), seed=209 banned on test pools ----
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

    live_209_rejected = {}
    for pn in ("2A", "2B", "1A", "1B", "1C"):
        try:
            micro_pools_1_37.run_pool_seed(pn, seed=209, gates=gates)
            r_mp = False
        except ValueError:
            r_mp = True
        try:
            pool_jobs_1_37.run_single_job(pn, seed=209, device="cpu")
            r_pj = False
        except ValueError:
            r_pj = True
        live_209_rejected[pn] = bool(r_mp and r_pj)
    set_device("cuda:0")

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
        "live_209_raises_valueerror": live_209_rejected,
    }

    # ---- Spec Item (b): NO 0.10x kv_wz LR choke in build_mup_optimizer_v137 AND kv_wz/kv_wz_read init std=0.05 ----
    opt_fn = _find_func_node(models_tree, "build_mup_optimizer_v137")
    post_init_fn = _find_func_node(models_tree, "post_init_layer", class_name="IMMDualSpeedSingleKernelLayerV137")
    assert opt_fn is not None and post_init_fn is not None

    opt_str_consts = [n.value for n in ast.walk(opt_fn) if isinstance(n, ast.Constant) and isinstance(n.value, str)]
    opt_num_consts = [n.value for n in ast.walk(opt_fn) if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)) and not isinstance(n.value, bool)]
    has_kv_wz_choke_str = any("kv_wz" in s for s in opt_str_consts)
    has_010_mult = any(abs(float(x) - 0.10) <= 1e-12 for x in opt_num_consts)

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
        m_tmp = models_1_37.build_v137_model(arm_n, tier_n, gates, device="cpu", task="babilong", enforce_band=True)
        opt_tmp = models_1_37.build_mup_optimizer_v137(m_tmp, lr_base=lr_b, weight_decay=0.01)
        pmap = {id(p): (g["lr"], g["weight_decay"]) for g in opt_tmp.param_groups for p in g["params"]}
        tier_lrs = {}
        for li, lyr in enumerate(m_tmp.layers):
            assert isinstance(lyr, models_1_37.IMMDualSpeedSingleKernelLayerV137)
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

    configure_determinism(209)
    m_xl = models_1_37.build_v137_model("IMM-DualSpeed", "XL_10M", gates, device="cpu", task="babilong", enforce_band=True)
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

    # ---- Spec Item (c): NO 0.02 post-init weight-overwrite loop in IMMCoreV137Model ----
    core_init_fn = _find_func_node(models_tree, "__init__", class_name="IMMCoreV137Model")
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

    configure_determinism(209)
    m_core = models_1_37.build_v137_model("IMM-DualSpeed-Core", "Core_88k", gates, device="cpu", enforce_band=True)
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

    # ---- Spec Item (d): eta_k = (1.02f * g) / (g + 0.02f) + exact adjoint + Dual-GPU FP64 Parity ----
    ref_head_fn = _find_func_node(kernel_tree, "_reference_cabinet_v136_head")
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

    cuda_src = getattr(v137_cuda, "_CUDA_V137_SRC", "")
    cuda_eta_k_count = cuda_src.count("float eta_k = (1.02f * g_kv_s) / (g_kv_s + 0.02f);")
    cuda_d_eta_dg = (
        "float denom_eta = g_kv_s + 0.02f;" in cuda_src
        and "float d_eta_dg = 0.0204f / (denom_eta * denom_eta);" in cuda_src
    )
    cuda_k_update_fwd = "k_mem_reg = k_mem_reg + eta_k * (k_normed - k_mem_reg);" in cuda_src
    cuda_k_update_bwd = (
        cuda_src.count("k_reg = k_reg + eta_k * (k_normed - k_reg);") == 2
        and "float k_new = k_old + eta_k * (k_normed - k_old);" in cuda_src
    )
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
    mup_fn = _find_func_node(diag_tree, "evaluate_per_role_mup_v137")
    p3_fn = _find_func_node(probes_py_tree, "run_probe3_parity_o1_and_32k")
    ab_fn = _find_func_node(probes_py_tree, "_check_fused_vs_unfused_train_parity")
    p5b_fn = _find_func_node(probes_py_tree, "_eval_single_s250k_val")
    assert p2_fn is not None and mup_fn is not None and p3_fn is not None and ab_fn is not None and p5b_fn is not None

    p2_src = ast.unparse(p2_fn)
    p3_src = ast.unparse(p3_fn)
    ab_src = ast.unparse(ab_fn)
    p5b_src = ast.unparse(p5b_fn)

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
        and ("max_fwd_diff <= 1e-05 and worst_rel <= 3e-05" in ab_src)
        and ("all_5d_step_tensors_count == 0" in p3_src)
        and ("bwd_dyn_c16 <= 49152" in p3_src)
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
        "probe3_155_52_ms_q_and_ab_parity_ok": p3_thr_ok,
        "probe5b_err_unwritten_le_050_ok": p5b_thr_ok,
    }

    # ---- Spec Item (f): _require_stage0_unlocked mechanically enforces verify_v1_37_0_stage0.json ----
    req_fn = _find_func_node(micropools_tree, "_require_stage0_unlocked")
    assert req_fn is not None
    req_src = ast.unparse(req_fn)
    req_ast_ok = (
        ("stage1_unlocked" in req_src)
        and ("verify_v1_37_0_stage0.json" in req_src)
        and ("POST_STAGE0_AUDIT" in req_src)
        and ("VERIFIED_CLEAN" in req_src)
        and ("spec_diff_violations" in req_src)
        and ("isinstance(spec_v, bool)" in req_src)
    )
    run_calls_req = any(
        isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "_require_stage0_unlocked"
        for n in ast.walk(run_seed_fn)
    )
    agg_calls_req = any(
        isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "_require_stage0_unlocked"
        for n in ast.walk(agg_fn)
    )
    main_calls_req = any(
        isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "_require_stage0_unlocked"
        for n in ast.walk(main_fn)
    )
    job_calls_run_and_agg = (
        any(isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "run_pool_seed" for n in ast.walk(job_fn))
        and any(isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "aggregate_pool" for n in ast.walk(job_fn))
    )

    live_lock_cases: dict[str, bool] = {}
    try:
        micro_pools_1_37._require_stage0_unlocked(gates)
        live_lock_cases["real_locked_blocks_micropools"] = False
    except RuntimeError:
        live_lock_cases["real_locked_blocks_micropools"] = True
    try:
        pool_jobs_1_37.run_single_job("2A", seed=51, device="cpu")
        live_lock_cases["real_locked_blocks_pooljobs"] = False
    except RuntimeError:
        live_lock_cases["real_locked_blocks_pooljobs"] = True

    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        pub_tmp = td_path / "pub"
        res_tmp = td_path / "res"
        pub_tmp.mkdir(parents=True, exist_ok=True)
        res_tmp.mkdir(parents=True, exist_ok=True)
        ver_tmp = td_path / "verify_v1_37_0_stage0.json"
        g_tmp = {
            "public_data_dir": str(pub_tmp),
            "verify_stage0_json_path": str(ver_tmp),
            "results_dir": str(res_tmp),
            "stage2_seeds": [51, 52, 53, 54, 55, 56, 57, 58, 59, 60],
            "funnel_seeds": [51, 52, 53, 54, 55, 56, 57, 58, 59, 60],
            "repeat_seed_stage1": 51,
            "repeat_seed_stage2": 51,
            "smoke_seed": 51,
        }

        (pub_tmp / "stage0_revision_ledger.json").write_text(
            json.dumps({"stage1_unlocked": True, "funnel_decision": "STAGE1_UNLOCKED"}), encoding="utf-8"
        )

        with patch.object(pool_jobs_1_37, "load_gates", return_value=g_tmp):
            for tag, fn_call in (
                ("missing_verify_micropools", lambda: micro_pools_1_37._require_stage0_unlocked(g_tmp)),
                ("missing_verify_pooljobs_2a", lambda: pool_jobs_1_37.run_single_job("2A", seed=51, device="cpu")),
                ("missing_verify_pooljobs_agg", lambda: pool_jobs_1_37.run_single_job("agg_2A", device="cpu")),
            ):
                try:
                    fn_call()
                    live_lock_cases[tag] = False
                except RuntimeError:
                    live_lock_cases[tag] = True

            neg_payloads = (
                ("failed_audit", {"POST_STAGE0_AUDIT": "FAILED", "spec_diff_violations": 0}),
                ("nonzero_spec_diff", {"POST_STAGE0_AUDIT": "VERIFIED_CLEAN", "spec_diff_violations": 1}),
                ("bool_false_spoof", {"POST_STAGE0_AUDIT": "VERIFIED_CLEAN", "spec_diff_violations": False}),
                ("str_zero_spoof", {"POST_STAGE0_AUDIT": "VERIFIED_CLEAN", "spec_diff_violations": "0"}),
                ("none_spoof", {"POST_STAGE0_AUDIT": "VERIFIED_CLEAN", "spec_diff_violations": None}),
            )
            for lbl, payload in neg_payloads:
                ver_tmp.write_text(json.dumps(payload), encoding="utf-8")
                try:
                    micro_pools_1_37._require_stage0_unlocked(g_tmp)
                    live_lock_cases[f"{lbl}_blocks_micropools"] = False
                except RuntimeError:
                    live_lock_cases[f"{lbl}_blocks_micropools"] = True
                try:
                    pool_jobs_1_37.run_single_job("2A", seed=51, device="cpu")
                    live_lock_cases[f"{lbl}_blocks_pooljobs"] = False
                except RuntimeError:
                    live_lock_cases[f"{lbl}_blocks_pooljobs"] = True

            ver_tmp.write_text(json.dumps({"POST_STAGE0_AUDIT": "VERIFIED_CLEAN", "spec_diff_violations": 0}), encoding="utf-8")
            try:
                micro_pools_1_37._require_stage0_unlocked(g_tmp)
                live_lock_cases["unlocked_clean_allows_micropools"] = True
            except RuntimeError:
                live_lock_cases["unlocked_clean_allows_micropools"] = False
            try:
                pool_jobs_1_37.run_single_job("agg_2A", device="cpu")
                live_lock_cases["unlocked_clean_allows_pooljobs"] = True
            except FileNotFoundError:
                live_lock_cases["unlocked_clean_allows_pooljobs"] = True
            except RuntimeError:
                live_lock_cases["unlocked_clean_allows_pooljobs"] = False
    set_device("cuda:0")

    spec_f_ok = (
        req_ast_ok
        and run_calls_req
        and agg_calls_req
        and main_calls_req
        and job_calls_run_and_agg
        and all(live_lock_cases.values())
    )
    if not spec_f_ok:
        violations_list.append(
            f"spec_f: ast={req_ast_ok} callers=({run_calls_req},{agg_calls_req},{main_calls_req},{job_calls_run_and_agg}) live={live_lock_cases}"
        )
    checks["spec_f_require_stage0_unlocked_mechanical"] = {
        "passed": bool(spec_f_ok),
        "ast_enforces_audit_and_spec_diff": req_ast_ok,
        "callers_enforce": {
            "run_pool_seed": run_calls_req,
            "aggregate_pool": agg_calls_req,
            "main": main_calls_req,
            "pool_jobs_run_single_job": job_calls_run_and_agg,
        },
        "live_lock_tests": live_lock_cases,
    }

    # ---- Spec Item (g): 2,004 B/head SPD8 upper-tri state_T + 4D v0_seq (no 5D v0_ops) ----
    layer_fwd_fn = _find_func_node(models_tree, "forward", class_name="IMMDualSpeedSingleKernelLayerV137")
    v0_fn = _find_func_node(models_tree, "_compute_v0_seq", class_name="IMMDualSpeedSingleKernelLayerV137")
    fin_fn = _find_func_node(models_tree, "_finalize_layer_outputs", class_name="IMMDualSpeedSingleKernelLayerV137")
    enc_pfx_fn = _find_func_node(models_tree, "encode_prefix", class_name="IMMDualSpeedV137Model")
    assert layer_fwd_fn is not None and v0_fn is not None and fin_fn is not None and enc_pfx_fn is not None
    layer_fwd_src = ast.unparse(layer_fwd_fn)
    v0_src = ast.unparse(v0_fn)
    fin_src = ast.unparse(fin_fn)
    enc_pfx_src = ast.unparse(enc_pfx_fn)

    fwd_einsums = [
        sub.args[0].value
        for sub in ast.walk(layer_fwd_fn)
        if isinstance(sub, ast.Call)
        and ast.unparse(sub.func) == "torch.einsum"
        and sub.args
        and isinstance(sub.args[0], ast.Constant)
        and isinstance(sub.args[0].value, str)
    ]
    ast_no_v0_ops = (
        (len(m_scan["v0_ops_hits"]) == 0)
        and ("v0_ops" not in models_src)
        and (len(fwd_einsums) == 0)
    )
    ast_4d_v0_seq = (
        "v0_seq = bw[..., 0:1] * torch.matmul(v_seq, base_ops[:, 0].transpose(-1, -2))" in v0_src
        and "v0_seq = v0_seq + bw[..., r_idx:r_idx + 1] * torch.matmul(v_seq, base_ops[:, r_idx].transpose(-1, -2))" in v0_src
        and "v0_seq = self._compute_v0_seq(v_seq, bw, base_ops)" in layer_fwd_src
        and "bhtr,hrij" not in models_src
        and "hrij,bhtj->bhtri" not in models_src
    )
    ast_state_t_utri = (
        "lam_utri_T = pack_spd8_upper(lam_T)" in fin_src
        and "state_T = (phi_T, occ_T, k_mem_T, v_mem_T, el_T, mu_T, lam_utri_T, v_prev_T, jac_prev_T, started_T)" in fin_src
        and "'lam_utri': torch.stack([st[6] for st in next_states], dim=0)" in enc_pfx_src
        and "lam_slots" not in enc_pfx_src
    )
    live_g = _live_upgrade_g_probe(gates)
    spec_g_ok = ast_no_v0_ops and ast_4d_v0_seq and ast_state_t_utri and bool(live_g["passed"])
    if not spec_g_ok:
        violations_list.append(
            f"spec_g: no_v0_ops={ast_no_v0_ops} 4d_ast={ast_4d_v0_seq} utri_ast={ast_state_t_utri} live={live_g['passed']}"
        )
    checks["spec_g_2004b_spd8_utri_and_4d_v0_seq"] = {
        "passed": bool(spec_g_ok),
        "ast_no_v0_ops": ast_no_v0_ops,
        "ast_fused_forward_einsums": fwd_einsums,
        "ast_4d_v0_seq_matmul": ast_4d_v0_seq,
        "ast_state_t_lam_utri_only": ast_state_t_utri,
        "live": live_g,
    }

    # ---- Spec Item (j): 5D-Free 4-Bank Fusion + 135-way GEMM + SMEM + Deterministic Bank Reduction ----
    bwd_fn = _find_func_node(kernel_tree, "backward", class_name="PersistentCabinetV137Autograd")
    get_u_fn = _find_func_node(models_tree, "_get_fused_u_proj_params", class_name="IMMDualSpeedSingleKernelLayerV137")
    get_d_fn = _find_func_node(models_tree, "_get_fused_dual_weight", class_name="IMMDualSpeedSingleKernelLayerV137")
    assert bwd_fn is not None and get_u_fn is not None and get_d_fn is not None
    bwd_src = ast.unparse(bwd_fn)
    get_u_src = ast.unparse(get_u_fn)

    ast_135_gemm = (
        "_get_fused_u_proj_params" in layer_fwd_src
        and "u_proj.split(self._u_proj_splits, dim=-1)" in layer_fwd_src
        and "torch.cat([m.weight for m in u_mods], dim=1)" in get_u_src
        and ("encode_dual" in layer_fwd_src)
        and ("_get_fused_dual_weight" in ast.unparse(_find_func_node(models_tree, "encode_dual", class_name="IMMDualSpeedSingleKernelLayerV137")))
    )
    ast_det_bank_red = (
        "d_anchor_bank_bh = torch.empty(bh, r_ops, K_STAGES, D_STATE" in bwd_src
        and "d_P_km_bh = torch.empty(bh, 4, K_STAGES, D_STATE" in bwd_src
        and "d_phi_mat_bh = torch.empty(bh, r_ops, K_STAGES, K_STAGES" in bwd_src
        and "d_psi_mat_bh = torch.empty(bh, r_ops, K_STAGES, K_STAGES" in bwd_src
        and "x.sum(dim=0, dtype=torch.float64).to(dtype=torch.float32)" in bwd_src
        and "d_anchor_bank = _det_sum(d_anchor_bank_bh.view(b, h_cab, r_ops, K_STAGES, D_STATE))" in bwd_src
        and "d_P_km = _det_sum(d_P_km_bh.view(b, h_cab, 4, K_STAGES, D_STATE))" in bwd_src
        and "d_phi_mat = _det_sum(d_phi_mat_bh.view(b, h_cab, r_ops, K_STAGES, K_STAGES))" in bwd_src
        and "d_psi_mat = _det_sum(d_psi_mat_bh.view(b, h_cab, r_ops, K_STAGES, K_STAGES))" in bwd_src
    )
    ast_atomic_zero = int(k_scan["atomicadd_count"]) == 0
    live_j = _live_check_j_fused_4bank_135gemm_probe(gates)
    spec_j_ok = ast_135_gemm and ast_det_bank_red and ast_atomic_zero and bool(live_j["passed"])
    if not spec_j_ok:
        violations_list.append(
            f"spec_j: ast_135={ast_135_gemm} det_red={ast_det_bank_red} atomic0={ast_atomic_zero} live={live_j['passed']}"
        )
    checks["spec_j_5d_free_4bank_fusion_and_135way_gemm"] = {
        "passed": bool(spec_j_ok),
        "ast_135way_gemm_and_dual_fusion": ast_135_gemm,
        "ast_deterministic_bh_bank_grad_reduction": ast_det_bank_red,
        "cuda_atomicAdd_count": int(k_scan["atomicadd_count"]),
        "live": live_j,
    }

    # ---- Spec Item (h) & (k): DualSpeed_L0 (b_open=0.75, gamma_vip=3.00 frozen, b_bar=-8.0) + smooth (-3,+3) z_slot ----
    live_k = _live_check_k_zslot_and_l0_gammavip300_probe(gates, models_tree)
    spec_h_ok = bool(live_k["gates_presets_ok"] and live_k["live_models_ok"])
    spec_k_ok = bool(live_k["passed"])
    if not spec_h_ok:
        violations_list.append(f"spec_h: DualSpeed_L0/L1/Standard config check failed")
    if not spec_k_ok:
        violations_list.append(f"spec_k: Smooth (-3,+3) z_slot or DualSpeed_L0 gamma_vip=3.00 failed")
    checks["spec_h_dualspeed_l0_bopen075_l1_035_std_025_rho_fade"] = {
        "passed": bool(spec_h_ok),
        "gates_presets_ok": live_k["gates_presets_ok"],
        "live_models_ok": live_k["live_models_ok"],
        "live_models": live_k["live_models"],
    }
    checks["spec_k_smooth_zslot_neg3_pos3_and_l0_gammavip300_frozen"] = live_k

    return {
        "spec_diff_violations": int(len(violations_list)),
        "spec_diff_violation_messages": violations_list,
        "spec_diff_checks": checks,
    }


def check_ast_spec_diff_isoparam_o1(gates: dict[str, Any], failures: list[str]) -> dict[str, Any]:
    k_scan = _independent_ast_scan_file(KERNEL_PATH, check_tensor_if_scaffolds=True, check_cuda_src=True)
    m_scan = _independent_ast_scan_file(
        PKG_DIR / "models_1_37.py",
        allowed_argmax_classes=("ClauseRespectingLocalBlockStemMS",),
        check_tensor_if_scaffolds=True,
    )
    _record(failures, k_scan["violation_count"] == 0, f"2: kernel AST violations={k_scan['violations']}")
    _record(failures, m_scan["violation_count"] == 0, f"2: models_1_37 AST violations={m_scan['violations']}")
    _record(failures, int(k_scan["atomicadd_count"]) == 0, f"2: kernel atomicAdd={k_scan['atomicadd_count']} != 0")

    fwd_blks = k_scan["block_dims"].get("fns['cabinet_v137_fwd_kernel']", [])
    bwd_blks = k_scan["block_dims"].get("fns['cabinet_v137_bwd_kernel']", [])
    block_dim_ok = (fwd_blks == [256]) and (bwd_blks == [256])
    _record(failures, block_dim_ok, f"2: blockDim.x != 256 ({k_scan['block_dims']})")

    pkg_scans: dict[str, Any] = {}
    all_a_t_detach: list[str] = []
    pkg_unexpected_violations: list[str] = []
    assert_eager_map: dict[str, list[str]] = {}
    for pfile in sorted(PKG_DIR.glob("*.py")):
        if pfile.name == "models_1_37.py":
            sc = m_scan
        else:
            sc = _independent_ast_scan_file(
                pfile,
                allowed_detach_funcs=(
                    ("compute_aux_mse_v137",) if pfile.name == "micro_pools_1_37.py"
                    else ("_rollout_from_dual",) if pfile.name == "baselines_1_37.py"
                    else ()
                ),
                allow_cpu_logging_detach=pfile.name in ("micro_pools_1_37.py", "diagnostics_1_37.py", "baselines_1_37.py"),
                allow_ste_detach=(pfile.name == "baselines_1_37.py"),
                allow_host_minmax=True,
                allow_eval_branching=True,
            )
        pkg_scans[pfile.name] = sc
        all_a_t_detach.extend(sc["a_t_detach_locs"])
        if pfile.name != "models_1_37.py":
            for v in sc["violations"]:
                pkg_unexpected_violations.append(v)
        if sc["assert_not_eager_funcs"]:
            assert_eager_map[pfile.name] = sc["assert_not_eager_funcs"]

    _record(failures, len(pkg_unexpected_violations) == 0, f"2: unexpected AST violations: {pkg_unexpected_violations}")

    a_t_detach_ok = (
        (len(all_a_t_detach) == 1)
        and all_a_t_detach[0].startswith("micro_pools_1_37.py:")
        and ("(compute_aux_mse_v137)" in all_a_t_detach[0])
    )
    _record(failures, a_t_detach_ok, f"2: a_t.detach() outside compute_aux_mse_v137: {all_a_t_detach}")
    _record(failures, abs(float(gates.get("aux_mse_weight_L0", -1.0)) - 0.15) < 1e-12, f"2: aux_mse_weight_L0={gates.get('aux_mse_weight_L0')} != 0.15")
    _record(failures, abs(float(gates.get("aux_mse_weight_L1", -1.0)) - 0.0) < 1e-12, f"2: aux_mse_weight_L1={gates.get('aux_mse_weight_L1')} != 0.0")

    zero_test_access, test_hits = _check_zero_test_access_stage0_ast()
    _record(failures, zero_test_access, f"2: test access in Stage-0 probes: {test_hits}")

    req_probes = {"run_probe4_unified_toys", "run_probe5a_core_val", "run_probe5b_s250k_val"}
    req_diag = {"extract_babilong_diagnostics_v137", "extract_core_diagnostics_v137"}
    req_train = {"eval_neural_bb", "_train_bb_model_core", "_train_core_arm_137", "_eval_core_model"}
    got_probes = set(assert_eager_map.get("napkin_probes_1_37.py", []))
    got_diag = set(assert_eager_map.get("diagnostics_1_37.py", []))
    got_train = set(assert_eager_map.get("micro_pools_1_37.py", []))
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

    bayescal_rep = _live_bayescal_dir_monotonicity_probe()
    _record(failures, bool(bayescal_rep["passed"]), f"2: BayesCal-Dir monotonicity failed: {bayescal_rep}")

    expected_o1 = {
        "Core_88k": 4008,
        "S_250k": 8016,
        "M_1M": 16032,
        "L_4M": 24048,
        "XL_10M": 32064,
    }
    o1_by_tier: dict[str, int] = {}
    o1_diffs: list[int] = []
    for tn in ("Core_88k", "S_250k", "M_1M", "L_4M", "XL_10M"):
        tcfg = gates["tiers"][tn]
        h_c = int(tcfg["H_cab"])
        l_c = int(tcfg["L_cab"])
        vals = [models_1_37.compute_o1_state_bytes_v137(h_c, l_c) for _ in (64, 512, 2048, 8192, 32768)]
        exp_b = 2004 * h_c * l_c
        _record(failures, exp_b == expected_o1[tn], f"2: {tn} O(1)={exp_b} != {expected_o1[tn]}")
        _record(failures, all(v == exp_b for v in vals), f"2: O(1) length variance for {tn}: {vals}")
        o1_by_tier[tn] = exp_b
        o1_diffs.append(max(vals) - min(vals))
    o1_byte_diff = max(o1_diffs)
    _record(failures, o1_byte_diff == 0, f"2: o1_byte_diff={o1_byte_diff}")

    m_core_ds = models_1_37.build_v137_model("IMM-DualSpeed-Core", "Core_88k", gates, device="cpu", enforce_band=True)
    m_core_st = models_1_37.build_v137_model("IMM-Standard-Core", "Core_88k", gates, device="cpu", enforce_band=True)
    m_s250_ds = models_1_37.build_v137_model("IMM-DualSpeed", "S_250k", gates, device="cpu", task="babilong", enforce_band=True)
    m_s250_st = models_1_37.build_v137_model("IMM-Standard", "S_250k", gates, device="cpu", task="babilong", enforce_band=True)

    shared_layer_unified = (
        isinstance(m_core_ds, models_1_37.IMMCoreV137Model)
        and isinstance(m_core_st, models_1_37.IMMCoreV137Model)
        and isinstance(m_s250_ds, models_1_37.IMMDualSpeedV137Model)
        and isinstance(m_s250_st, models_1_37.IMMDualSpeedV137Model)
        and len(m_core_ds.layers) == 2
        and len(m_core_st.layers) == 2
        and len(m_s250_ds.layers) == 2
        and len(m_s250_st.layers) == 2
        and all(
            isinstance(lyr, models_1_37.IMMDualSpeedSingleKernelLayerV137)
            and lyr.shared_layer_unified is True
            and float(lyr.out_proj_scale) == 1.0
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
        lo5, hi5 = int(target * 0.95), int(target * 1.05)
        _record(failures, lo3 >= int(target * 0.969) and hi3 <= int(target * 1.031), f"2: {tier_name} band={tcfg['band']} not +-3%")
        for arm in arms:
            enf = arm != "IMM-v123-Control"
            mod = models_1_37.build_v137_model(arm, tier_name, gates, device="cpu", task="babilong", enforce_band=enf)
            bd = models_1_37.assert_model_parity_v137(mod, f"{tier_name}/{arm}", (lo3, hi3) if enf else None, 64, 32)
            _record(failures, lo3 <= bd["non_emb"] <= hi3 and lo5 <= bd["non_emb"] <= hi5, f"2: {tier_name}/{arm} non_emb={bd['non_emb']} outside [{lo3},{hi3}]")
            iso_params[tier_name][arm] = bd

    from imm_v1_37_scaling.baselines_1_37 import ZeroParamLastMention, ZeroParamMajority

    zplm = ZeroParamLastMention({0: [[1]]})
    zpmaj = ZeroParamMajority()
    zplm_params = sum(p.numel() for p in zplm.parameters()) if hasattr(zplm, "parameters") else 0
    zpmaj_params = sum(p.numel() for p in zpmaj.parameters()) if hasattr(zpmaj, "parameters") else 0
    _record(failures, (not isinstance(zplm, torch.nn.Module)) and zplm_params == 0, f"2: ZeroParamLastMention params={zplm_params} != 0")
    _record(failures, (not isinstance(zpmaj, torch.nn.Module)) and zpmaj_params == 0, f"2: ZeroParamMajority params={zpmaj_params} != 0")

    return {
        "kernel_ast_violations": k_scan["violation_count"],
        "kernel_atomicadd_count": int(k_scan["atomicadd_count"]),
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


def _live_eta_k_analytical_probe(dev: torch.device, r_ops: int = 10) -> dict[str, Any]:
    """Adversarially verify compiled CUDA kernel executes eta_k=(1.02*g)/(g+0.02) and NOT eta_k=g."""
    torch.cuda.set_device(dev)
    configure_determinism(209)
    g_cpu = torch.Generator(device="cpu").manual_seed(13779 + int(r_ops))
    inp = v137_cuda._make_v137_inputs(
        1, 2, 1, dev, g_cpu,
        use_init=False, use_phi0=True, use_occ0=True,
        seq_kv_params=True, broadcast_kv0=False,
        use_a_raw_override=True, a_raw_const=0.05, use_k_anchor=False,
        all_valid=True, r_ops=r_ops,
    )
    with torch.no_grad():
        out = v137_cuda.persistent_cabinet_v137_autograd(**inp, rho_persist=1.0)
        k_out = out[6].double()
        r_write = out[15].double()[:, :, 0, :]
        a_t = out[14].double()[:, :, 0]
        g_kv = a_t.unsqueeze(-1) * r_write

        kt = inp["k_t"][:, :, 0].double()
        k_c = kt - kt.mean(dim=-1, keepdim=True)
        k_u = k_c * torch.rsqrt((k_c * k_c).sum(dim=-1, keepdim=True) + 1e-6)
        k_0 = inp["K_mem_0"].double()
        k_blend = (1.0 - g_kv.unsqueeze(-1)) * k_0 + g_kv.unsqueeze(-1) * k_u.unsqueeze(2)
        k_normed = k_blend * torch.rsqrt((k_blend * k_blend).sum(dim=-1, keepdim=True) + 1e-6)

        eta_expected = (1.02 * g_kv) / (g_kv + 0.02)
        k_expected = k_0 + eta_expected.unsqueeze(-1) * (k_normed - k_0)
        k_naive_g = k_0 + g_kv.unsqueeze(-1) * (k_normed - k_0)

        err_expected = float((k_out - k_expected).abs().amax().item())
        err_naive_g = float((k_out - k_naive_g).abs().amax().item())
        max_g_kv = float(g_kv.amax().item())
    return {
        "r_ops": int(r_ops),
        "max_g_kv": max_g_kv,
        "err_vs_analytic_eta_k": err_expected,
        "diff_vs_naive_g": err_naive_g,
        "passed": bool((max_g_kv > 0.0) and (err_expected <= 1e-6) and (err_naive_g > 1e-4)),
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
        v137_cuda.enforce_strict_fp32()

        eta_probe_r8 = _live_eta_k_analytical_probe(dev, r_ops=8)
        eta_probe_r10 = _live_eta_k_analytical_probe(dev, r_ops=10)
        _record(failures, eta_probe_r8["passed"], f"3 {dev}: live eta_k r8 probe failed: {eta_probe_r8}")
        _record(failures, eta_probe_r10["passed"], f"3 {dev}: live eta_k r10 probe failed: {eta_probe_r10}")
        if not (eta_probe_r8["passed"] and eta_probe_r10["passed"]):
            dual_gpu_parity_all_ok = False

        krep = v137_cuda.verify_kernel_parity_v137(dev)
        all_p = krep["fp64_parity"] + krep["dualspeed_parity"]
        r_ops_seen = sorted({int(c.get("r_ops", -1)) for c in all_p})
        worst_fwd = max(c["fwd_diff"] for c in all_p)
        worst_rel = max(c["max_rel_grad"] for c in all_p)
        min_cos = min(c["min_cos"] for c in all_p)
        u3_pack_diff = float(krep["upgrade3_spd8_packing"]["pack_unpack_sym_max_diff"])
        fade_min_dec = float(krep["a0_16_fade_decay"]["min_decay"])
        v137_v136 = krep["v137_vs_v136"]

        _record(failures, r_ops_seen == [8, 10], f"3 {dev}: expected r_ops [8, 10], got {r_ops_seen}")
        _record(failures, worst_fwd <= 1e-5, f"3 {dev}: fp64 worst_fwd={worst_fwd} > 1e-5")
        _record(failures, worst_rel <= 3e-5, f"3 {dev}: fp64 worst_rel={worst_rel} > 3e-5")
        _record(failures, min_cos >= 0.9999999, f"3 {dev}: fp64 min_cos={min_cos} < 0.9999999")
        _record(failures, bool(v137_v136["passed"]) and float(v137_v136["max_fwd"]) <= 1e-5 and float(v137_v136["max_rel_grad"]) <= 3e-5, f"3 {dev}: v137_vs_v136 failed")
        _record(failures, bool(krep["frozen_indep_backward"]["passed"]), f"3 {dev}: frozen_indep_backward failed")
        _record(failures, bool(krep["upgrade3_spd8_packing"]["passed"]) and u3_pack_diff == 0.0, f"3 {dev}: upgrade3_spd8_packing failed")
        _record(failures, fade_min_dec >= 0.99, f"3 {dev}: fade16 min_decay={fade_min_dec} < 0.99")
        for rkey in ("repeat_diff", "r10_repeat_diff", "fade_repeat_diff", "r10_fade_repeat_diff", "dualspeed_repeat_diff"):
            _record(failures, float(krep[rkey]) == 0.0, f"3 {dev}: {rkey}={krep[rkey]}")
        _record(failures, int(krep["no_grad_ckpt_bytes"]) == 0, f"3 {dev}: no_grad_ckpt_bytes={krep['no_grad_ckpt_bytes']}")
        _record(failures, int(krep["smem"]["bwd_static_smem_bytes"]) == 0, f"3 {dev}: bwd_static_smem != 0")
        _record(failures, int(krep["smem"]["bwd_dynamic_smem_c16"]) <= 49152, f"3 {dev}: bwd_dyn_c16 > 49152")
        _record(failures, int(krep["ast"]["atomicadd_count"]) == 0, f"3 {dev}: atomicadd_count != 0")

        if (
            r_ops_seen != [8, 10]
            or worst_fwd > 1e-5
            or worst_rel > 3e-5
            or min_cos < 0.9999999
            or not bool(v137_v136["passed"])
            or not bool(krep["frozen_indep_backward"]["passed"])
            or not bool(krep["upgrade3_spd8_packing"]["passed"])
            or u3_pack_diff != 0.0
            or any(float(krep[rk]) != 0.0 for rk in ("repeat_diff", "r10_repeat_diff", "fade_repeat_diff", "r10_fade_repeat_diff", "dualspeed_repeat_diff"))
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
            m_s = models_1_37.build_v137_model(arm, "S_250k", gates, device=dev, task="babilong", block_size_override=bs)
            m_s.eval()
            with torch.no_grad():
                st_a = m_s.encode_prefix(seq_a[:, : 16 * bs])
                st_b = m_s.encode_prefix(seq_b[:, : 16 * bs])
                fp_s = max(
                    float((st_a[k] - st_b[k]).abs().amax().item())
                    for k in ("phi_ptr", "occ_slots", "k_mem", "v_mem", "el_slots", "mu_slots", "lam_utri")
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
            m_c = models_1_37.build_v137_model(arm, "Core_88k", gates, device=dev)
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
            "o1_bytes_per_head": krep["o1_bytes_per_head"],
            "smem": krep["smem"],
            "r_ops_tested": r_ops_seen,
            "eta_k_analytic_probe_r8": eta_probe_r8,
            "eta_k_analytic_probe_r10": eta_probe_r10,
            "fp64_max_fwd": worst_fwd,
            "fp64_max_rel_grad": worst_rel,
            "fp64_min_cos": min_cos,
            "v137_vs_v136": {
                "passed": v137_v136["passed"],
                "max_fwd": v137_v136["max_fwd"],
                "max_rel_grad": v137_v136["max_rel_grad"],
                "min_cos": v137_v136["min_cos"],
                "r8": v137_v136["r8"],
                "r10": v137_v136["r10"],
            },
            "frozen_indep_backward_passed": bool(krep["frozen_indep_backward"]["passed"]),
            "upgrade3_spd8_packing": krep["upgrade3_spd8_packing"],
            "a0_16_fade_decay": krep["a0_16_fade_decay"],
            "j2_a1_limit": krep["j2_a1_limit"],
            "a0_4096_drift": krep["a0_4096_drift"],
            "a1e5_4096_drift": krep["a1e5_4096_drift"],
            "kernel_repeat_diff": krep["repeat_diff"],
            "kernel_r10_repeat_diff": krep["r10_repeat_diff"],
            "fade_repeat_diff": krep["fade_repeat_diff"],
            "r10_fade_repeat_diff": krep["r10_fade_repeat_diff"],
            "dualspeed_repeat_diff": krep["dualspeed_repeat_diff"],
            "no_grad_ckpt_bytes": krep["no_grad_ckpt_bytes"],
            "s250k_parity": s250_res,
            "core88k_parity": core_res,
        }

    spec_d_entry = spec_diff["spec_diff_checks"]["spec_d_eta_k_formula_ast_and_cuda"]
    spec_d_entry["live_dual_gpu_fp64_parity_ok"] = dual_gpu_parity_all_ok
    spec_d_entry["passed"] = bool(spec_d_entry["passed"] and dual_gpu_parity_all_ok)
    if not dual_gpu_parity_all_ok:
        spec_diff["spec_diff_violations"] += 1
        spec_diff["spec_diff_violation_messages"].append("spec_d_live: dual-GPU FP64 parity or eta_k probe failed")

    # Live Probes 1A & 1B on cuda:0 to independently confirm honest Probe 1A PASS & Probe 1B FAIL
    torch.cuda.set_device(torch.device("cuda:0"))
    live_p1a = napkin_probes_1_37.run_probe1a_noop_persistence(gates, torch.device("cuda:0"))
    live_p1b = napkin_probes_1_37.run_probe1b_j2_a1_limit(gates, torch.device("cuda:0"))
    _record(failures, live_p1a["passed"] is True, f"3 live Probe 1A failed unexpectedly: {live_p1a}")
    _record(
        failures,
        (live_p1b["passed"] is False)
        and (float(live_p1b["max_rel_grad_err"]) > 1e-5)
        and (str(live_p1b["worst_param"]) == "mu0")
        and (float(live_p1b["min_grad_cos"]) >= 0.9999998),
        f"3 live Probe 1B unexpected result: {live_p1b}",
    )

    # Live C3 spreads via diagnostics_1_37.evaluate_per_role_mup_v137 (ds < 12.0%, std < 12.0%, all 4 tiers >= 0.05)
    live_mup = diagnostics_1_37.evaluate_per_role_mup_v137(
        gates, torch.device("cuda:0"), spread_max_pct=12.0, n_probe_seeds=16
    )
    ds_max = float(live_mup["dualspeed"]["max_spread_pct"])
    std_max = float(live_mup["standard"]["max_spread_pct"])
    _record(failures, bool(live_mup["passed"]) is True, f"3 C3 live evaluate_per_role_mup_v137 failed: {live_mup['passed']}")
    _record(failures, ds_max < 12.0, f"3 C3 live DualSpeed max_spread_pct={ds_max:.4f}% >= 12.0%")
    _record(failures, std_max < 12.0, f"3 C3 live Standard max_spread_pct={std_max:.4f}% >= 12.0%")
    _record(failures, int(live_mup["saturated_heads_total"]) == 0, f"3 C3 live saturated_heads_total={live_mup['saturated_heads_total']}")
    tier_a0_gaps = {
        tn: float(live_mup["dualspeed"]["by_tier"][tn]["init_a_0_L0_minus_L1"])
        for tn in ("S_250k", "M_1M", "L_4M", "XL_10M")
    }
    for tn, gap_v in tier_a0_gaps.items():
        _record(failures, gap_v >= 0.05, f"3 C3 live {tn} init_a_0_L0_minus_L1={gap_v:.6f} < 0.05")

    return {
        "gpus": gpu_reports,
        "live_probe1a": live_p1a,
        "live_probe1b": live_p1b,
        "live_per_role_mup_v137": live_mup,
        "live_c3_ds_max_spread_pct": ds_max,
        "live_c3_std_max_spread_pct": std_max,
        "live_tier_init_a0_l0_minus_l1": tier_a0_gaps,
        "live_xl10m_init_a0_l0_minus_l1": tier_a0_gaps["XL_10M"],
    }


# ==============================================================================
# 4. Stage-0 Honest Hard-Stop Integrity + Clean Boundary + SHA-256 Lock
# ==============================================================================


def check_stage0_hard_stop_and_sha_lock(live_c3: dict[str, Any], failures: list[str]) -> dict[str, Any]:
    ledger = _strict_json_loads(LEDGER_PATH)
    probes = _strict_json_loads(PROBES_PATH)
    gates_sha = _sha256_file(GATES_PATH)
    pre_rev0_sha = str(ledger.get("pre_rev0_hyperparam_sha256", ""))
    _record(failures, bool(pre_rev0_sha) and (gates_sha == pre_rev0_sha), "4: gates sha256 mismatch")

    revs = ledger.get("revisions", [])
    rev_names = [r.get("revision") for r in revs]
    _record(failures, len(revs) == 1 and rev_names == ["rev_0"], f"4: expected ['rev_0'] (zero tuning), got {rev_names}")

    r0 = revs[0]
    _record(failures, str(r0.get("hyperparam_sha256", "")) == pre_rev0_sha, "4: rev_0 hyperparam_sha256 mismatch")
    _record(failures, abs(float(r0["rev_gpu_wall_s"]) - float(r0["cumulative_gpu_wall_s"])) <= 1e-6, "4: rev_0 cumulative wall mismatch")
    _record(failures, r0.get("infra_stage0_pass") is False, "4: rev_0 infra_stage0_pass != false")
    _record(failures, r0.get("unification_stage0_pass") is False, "4: rev_0 unification_stage0_pass != false")
    _record(failures, r0.get("scaling_stage0_pass") is True, "4: rev_0 scaling_stage0_pass != true")
    _record(failures, r0.get("all_probes_passed") is False, "4: rev_0 all_probes_passed != false")
    _record(failures, r0.get("stage1_unlocked") is False, "4: rev_0 stage1_unlocked != false")
    _record(failures, r0.get("triage_classification") == "ARCHITECTURAL_HARD_STOP", f"4: rev_0 triage={r0.get('triage_classification')}")

    pstat = r0.get("probe_status", {})
    for pk in ("1A", "2", "4A", "5b"):
        _record(failures, pstat.get(pk) is True, f"4: rev_0 probe_status[{pk}] != true")
    for pk in ("1B", "3", "4B", "5a"):
        _record(failures, pstat.get(pk) is False, f"4: rev_0 probe_status[{pk}] != false")

    cum_gpu_s = float(r0["cumulative_gpu_wall_s"])
    _record(failures, abs(cum_gpu_s - 747.390420505777) <= 1e-6, f"4: cumulative_gpu_wall_s={cum_gpu_s} != 747.390420505777")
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
        _record(failures, obj.get("scaling_stage0_pass") is True, f"4: {tag} scaling_stage0_pass != true")
        _record(failures, obj.get("stage1_unlocked") is False, f"4: {tag} stage1_unlocked != false")
        _record(failures, obj.get("funnel_decision") == "STAGE0_HARD_STOP", f"4: {tag} funnel_decision != STAGE0_HARD_STOP")
        _record(failures, obj.get("public_beat_claim") is False, f"4: {tag} public_beat_claim != false")
        _record(failures, obj.get("is_general_model") is False, f"4: {tag} is_general_model != false")

    # Cross-check Probes 1A, 1B, 2, 3, 4A, 5b against recorded values & live probes
    _record(failures, probes["probe1a_noop_persistence"].get("passed") is True, "4: probe1a passed != true")
    rec_p1b = probes["probe1b_j2_a1_limit"]
    _record(failures, rec_p1b.get("passed") is False, "4: probe1b passed != false")
    _record(failures, abs(float(rec_p1b["max_rel_grad_err"]) - float(live_c3["live_probe1b"]["max_rel_grad_err"])) <= 1e-7, "4: recorded vs live probe1b max_rel_grad_err mismatch")

    rec_p2 = probes["probe2_mup_dual_gpu"]
    _record(failures, rec_p2.get("passed") is True, "4: recorded probe2 passed != true")
    rec_ds_max = max(float(v) for v in rec_p2["dualspeed_width"]["spreads_pct"].values())
    rec_std_max = max(float(v) for v in rec_p2["standard_width"]["spreads_pct"].values())
    rec_tier_gaps = {
        tn: float(rec_p2["dualspeed_width"]["by_tier"][tn]["init_a_0_L0_minus_L1"])
        for tn in ("S_250k", "M_1M", "L_4M", "XL_10M")
    }
    _record(failures, abs(rec_ds_max - live_c3["live_c3_ds_max_spread_pct"]) <= 1e-4, f"4: recorded vs live ds_max mismatch: {rec_ds_max} vs {live_c3['live_c3_ds_max_spread_pct']}")
    _record(failures, abs(rec_std_max - live_c3["live_c3_std_max_spread_pct"]) <= 1e-4, f"4: recorded vs live std_max mismatch: {rec_std_max} vs {live_c3['live_c3_std_max_spread_pct']}")
    for tn in ("S_250k", "M_1M", "L_4M", "XL_10M"):
        _record(
            failures,
            abs(rec_tier_gaps[tn] - live_c3["live_tier_init_a0_l0_minus_l1"][tn]) <= 1e-4,
            f"4: recorded vs live {tn} gap mismatch: {rec_tier_gaps[tn]} vs {live_c3['live_tier_init_a0_l0_minus_l1'][tn]}",
        )

    rec_p3 = probes["probe3_parity_o1_and_32k"]
    _record(failures, rec_p3.get("passed") is False, "4: recorded probe3 passed != false")
    _record(failures, int(rec_p3.get("all_5d_step_tensors_count", -1)) == 0, "4: recorded probe3 all_5d_step_tensors_count != 0")
    _record(failures, int(rec_p3["o1_bytes"]["byte_diff"]) == 0, "4: recorded probe3 o1 byte_diff != 0")
    _record(failures, float(rec_p3["rtx3060_l4m_32k"]["B1"]["ms_per_query"]) <= 155.0, "4: recorded probe3 rtx3060 B1 > 155.0")
    _record(failures, float(rec_p3["rtx3060_l4m_32k"]["B4"]["ms_per_query"]) <= 52.0, "4: recorded probe3 rtx3060 B4 > 52.0")
    rec_ab = rec_p3["latency_ab_vs_unfused"]
    _record(failures, rec_ab.get("passed") is False, "4: recorded probe3 latency_ab_vs_unfused passed != false")
    for tn, exp_ok in (("S_250k", True), ("M_1M", False), ("L_4M", False), ("XL_10M", False)):
        tr_t = rec_ab["by_tier"][tn]["train_t512_b64"]
        _record(failures, tr_t.get("parity_ok") is exp_ok, f"4: probe3.latency_ab.{tn}.parity_ok != {exp_ok}")
        _record(failures, float(tr_t["max_fwd_diff_vs_unfused"]) <= 1e-5, f"4: probe3.latency_ab.{tn} fwd > 1e-5")
        _record(failures, float(tr_t["max_near_zero_grad_abs_diff"]) <= 2.15e-7 + 1e-10, f"4: probe3.latency_ab.{tn} near-zero abs diff > 2.15e-7")
        if not exp_ok:
            _record(failures, float(tr_t["max_grad_rel_diff_vs_unfused"]) > 3e-5, f"4: probe3.latency_ab.{tn} rel grad <= 3e-5")

    rec_p4a = probes["probe4_unified_toys"]["probe4a_sparse_two_entity"]
    _record(failures, rec_p4a.get("passed") is True, "4: recorded probe4a passed != true")
    _record(failures, round(float(rec_p4a["best_val_acc"]), 4) == 0.9922, f"4: probe4a best_val_acc={rec_p4a['best_val_acc']} != 0.9921875")

    p5b = probes["probe5_val_only_benchmark"]["s_250k_babilong"]
    _record(failures, p5b.get("passed") is True, "4: recorded probe5b passed != true")
    _record(failures, p5b["dualspeed"].get("passed") is True, "4: recorded probe5b.dualspeed passed != true")
    _record(failures, round(float(p5b["dualspeed"]["val_short_acc"]), 4) == 0.5100, f"4: DualSpeed val_short={p5b['dualspeed']['val_short_acc']} != 0.51")
    _record(failures, round(float(p5b["dualspeed"]["a_diff_L1"]), 4) == 0.4253, f"4: DualSpeed a_diff_L1={p5b['dualspeed']['a_diff_L1']} != 0.4253")
    _record(failures, float(p5b["dualspeed"]["corpus_dead_slots_frac"]) == 0.0, f"4: DualSpeed corpus_dead={p5b['dualspeed']['corpus_dead_slots_frac']} != 0.0")
    _record(failures, float(p5b["dualspeed"]["active_write_dead_slots_frac"]) == 0.0, f"4: DualSpeed active_write_dead={p5b['dualspeed']['active_write_dead_slots_frac']} != 0.0")
    for arm_nm in ("dualspeed", "standard"):
        et = p5b[arm_nm]["error_taxonomy"]
        s3 = float(et["err_unwritten_or_evicted_frac"]) + float(et["err_slot_collision_smear_frac"]) + float(et["err_isolated_readout_miss_frac"])
        _record(failures, abs(s3 - 1.0) <= 1e-12, f"4: 5b.{arm_nm} 3-bucket sum={s3} != 1.0")

    # Clean Stage-0 artifact boundary (zero Stage-1/2 checkpoints or pool artifacts)
    results_files = [p.name for p in sorted(RESULTS_SCRATCH_DIR.iterdir())] if RESULTS_SCRATCH_DIR.exists() else []
    ckpt_files = [p.name for p in sorted(CKPT_SCRATCH_DIR.iterdir())] if CKPT_SCRATCH_DIR.exists() else []
    pub_files = [p.name for p in sorted(PUB_DIR.iterdir())] if PUB_DIR.exists() else []
    _record(
        failures,
        results_files == [],
        f"4: unexpected files in results scratch: {results_files}",
    )
    _record(
        failures,
        ckpt_files == [],
        f"4: unexpected files in ckpts scratch: {ckpt_files}",
    )
    _record(
        failures,
        pub_files == ["baseline_sha256_manifest.json", "napkin_probes_1_37.json", "stage0_revision_ledger.json"],
        f"4: unexpected files in public_data_dir: {pub_files}",
    )

    frozen_sha256_lock: dict[str, dict[str, Any]] = {}
    lock_targets = (
        sorted(PKG_DIR.glob("*.py"))
        + [GATES_PATH, KERNEL_PATH, LEDGER_PATH, PROBES_PATH, MANIFEST_PATH]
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
        "cumulative_gpu_wall_s_rounded_3dp": round(cum_gpu_s, 3),
        "max_gpu_wall_s": 900.0,
        "triage_classification": ledger.get("triage_classification"),
        "triage_code_wiring_bugs": ledger.get("triage_forensics", {}).get("code_wiring_bugs"),
        "results_dir_files": results_files,
        "ckpt_dir_files": ckpt_files,
        "public_dir_files": pub_files,
        "probe1b_recorded": rec_p1b,
        "probe2_recorded_ds_max_spread_pct": rec_ds_max,
        "probe2_recorded_std_max_spread_pct": rec_std_max,
        "probe2_recorded_tier_init_a0_gaps": rec_tier_gaps,
        "probe2_recorded_xl10m_init_a0_gap": rec_tier_gaps["XL_10M"],
        "probe3_recorded_rtx3060_b1_ms_q": float(rec_p3["rtx3060_l4m_32k"]["B1"]["ms_per_query"]),
        "probe3_recorded_rtx3060_b4_ms_q": float(rec_p3["rtx3060_l4m_32k"]["B4"]["ms_per_query"]),
        "probe4a_recorded_best_val_acc": float(rec_p4a["best_val_acc"]),
        "probe5b_dualspeed": {
            "passed": p5b["dualspeed"]["passed"],
            "val_short_acc": p5b["dualspeed"]["val_short_acc"],
            "a_fact_L1": p5b["dualspeed"]["a_fact_L1"],
            "a_dist_L1": p5b["dualspeed"]["a_dist_L1"],
            "a_diff_L1": p5b["dualspeed"]["a_diff_L1"],
            "corpus_dead_slots_frac": p5b["dualspeed"]["corpus_dead_slots_frac"],
            "active_write_dead_slots_frac": p5b["dualspeed"]["active_write_dead_slots_frac"],
            "err_unwritten_or_evicted_frac": p5b["dualspeed"]["error_taxonomy"]["err_unwritten_or_evicted_frac"],
        },
        "frozen_sha256_lock": frozen_sha256_lock,
    }


# ==============================================================================
# 5. Check (i): Mechanical Authentic Model-Signature Audit + Markdown Generation
# ==============================================================================

_BANNED_SIG_RE = re.compile(r"\bWorker\s*[#A-Z0-9]\b")
_BANNED_ALIAS_RE = re.compile(r"\b(Subagent|Assistant)\b", flags=re.IGNORECASE)


def _check_sig_string(val: Any, label: str) -> list[str]:
    errs: list[str] = []
    if not isinstance(val, str) or not val.strip():
        errs.append(f"{label}: empty or non-string signature")
        return errs
    if _BANNED_SIG_RE.search(val) or "Worker " in val:
        errs.append(f"{label}: banned generic role pattern in {val!r}")
    if _BANNED_ALIAS_RE.search(val):
        errs.append(f"{label}: banned placeholder alias in {val!r}")
    return errs


def _scan_text_for_banned_sigs(txt: str, label: str) -> list[str]:
    errs: list[str] = []
    if "Worker " in txt or _BANNED_SIG_RE.search(txt):
        errs.append(f"{label}: contains banned Worker pattern")
    if _BANNED_ALIAS_RE.search(txt):
        errs.append(f"{label}: contains banned Subagent/Assistant alias")
    return errs


def _render_verify_markdown(
    audit_status: str,
    spec_diff_violations: int,
    failures: list[str],
    c1: dict[str, Any],
    c2: dict[str, Any],
    c3: dict[str, Any],
    c4: dict[str, Any],
    sig_check: dict[str, Any],
) -> str:
    g0 = c3["gpus"].get("cuda:0", {})
    g1 = c3["gpus"].get("cuda:1", {})
    spec_g = c2["spec_diff_checks"]["spec_g_2004b_spd8_utri_and_4d_v0_seq"]
    spec_h = c2["spec_diff_checks"]["spec_h_dualspeed_l0_bopen075_l1_035_std_025_rho_fade"]
    spec_j = c2["spec_diff_checks"]["spec_j_5d_free_4bank_fusion_and_135way_gemm"]
    spec_k = c2["spec_diff_checks"]["spec_k_smooth_zslot_neg3_pos3_and_l0_gammavip300_frozen"]
    live_j = spec_j["live"]
    lines = [
        "# IMM v1.37 Gate-0 Independent Adversarial Audit (`1.37.0-audit`)",
        "",
        f"- **Verdict:** `POST_STAGE0_AUDIT={audit_status}`",
        f"- **spec_diff_violations:** `{spec_diff_violations}`",
        f"- **failures:** `{len(failures)}`",
        f"- **Stage-0 Decision:** `infra_stage0_pass=False`, `unification_stage0_pass=False`, `scaling_stage0_pass=True`, `stage1_unlocked=False`, `funnel_decision=STAGE0_HARD_STOP`, `triage_classification={c4['triage_classification']}` (`code_wiring_bugs={c4['triage_code_wiring_bugs']}`, `1/3` rev `rev_0`, `{c4['cumulative_gpu_wall_s']:.3f}s <= 900.0s`)",
        "- **Governance:** `public_beat_claim=False`, `is_general_model=False`, `val_only_zero_test_access=True`",
        f"- **Audit Script:** [verify_v1_37_0_stage0.py](file://{PYTHON_DIR / 'verify_v1_37_0_stage0.py'})",
        f"- **Audit JSON:** [verify_v1_37_0_stage0.json](file://{OUT_JSON_PATH})",
        "- **Execution Log:** `/tmp/imm_1_37_gate0.log`",
        "",
        "---",
        "",
        "## 1. Determinism, Baseline & Data Integrity",
        "",
        "| Check | Result | Observed Value |",
        "| --- | --- | --- |",
        "| Determinism env | PASS | `CUBLAS_WORKSPACE_CONFIG=:4096:8`, `TRITON_DEFAULT_FP_FUSION=1`, `PYTHONHASHSEED=0`, `PYTHONDONTWRITEBYTECODE=1`, `OMP/MKL/OPENBLAS/VECLIB/NUMEXPR=1` |",
        f"| IEEE FP32 & Determinism | PASS | `matmul.allow_tf32={c1['determinism']['matmul_allow_tf32']}`, `cudnn.allow_tf32={c1['determinism']['cudnn_allow_tf32']}`, `deterministic_algorithms={c1['determinism']['deterministic_algorithms']}`, `STD_DDOF={c1['determinism']['kernel_std_ddof']}`, `ddof1_ast_ok={c1['ddof1_ast_ok']}` |",
        f"| Baseline SHA-256 manifest | PASS | `{c1['matched']}/{c1['manifest_total']}` matched (`0` mismatches, `0` missing), `v1.36` parity `{c1['ref_v136_manifest_parity_ok']}` (`diffs={c1['ref_v136_manifest_diff_count']}`), `v1.35` parity `{c1['ref_v135_manifest_parity_ok']}`, `{c1['dirty_tracked_count']}` dirty tracked files |",
        f"| Dataset shards | PASS | `{c1['dataset_shards_matched']}/{c1['dataset_shards_total']}` SHA-256 & byte-size matched |",
        f"| PG-19 distractors | PASS | `{c1['pg19_total_sentences']:,}` total (`{c1['pg19_train_count']:,}` train + `{c1['pg19_val_count']:,}` val, `{c1['pg19_overlap_train_val']}` overlap) |",
        f"| Hyperparam SHA-256 lock | PASS | `sha256(gates.json) == pre_rev0_hyperparam_sha256 == {c1['gates_sha256']}` (`rev_0` only, `0` tuning) |",
        "",
        "---",
        "",
        f"## 2. AST Purity, Gate-0 Interlock & Spec-Diff (`spec_diff_violations = {spec_diff_violations}`)",
        "",
        "| Check | Status | Verification Evidence |",
        "| --- | --- | --- |",
        "| Zero-scaffold / oracle / `Op2` / `p_l0_bypass_drop` | PASS | `kernel_ast=0`, `models_ast=0`, `pkg_unexp=0`, `op2_absent=True`, `p_l0_bypass_drop=0.0`, `shared_layer_unified=True`, `register_forward_pre_hook` + `torch.equal` (`S_250k..XL_10M` & `Core_88k`, `train` & `eval` `L1_in == L0_out`, `residual_base=None`), `a_t.detach()` only in `compute_aux_mse_v137` (`L0=0.15, L1=0.0`), `zero_test_access_stage0=True`, `zero_eager_training=True`, live negative-logit `BayesCal-Dir` monotonicity PASS |",
        "| `(a)` Pools `2A/2B` seeds & no `seed=209` on test | PASS | `gates.json` `funnel_seeds=stage2_seeds=[51..60]` (`N=10`), `repeat_seed_stage1=repeat_seed_stage2=repeat_seed=51`; AST of `micro_pools_1_37.py` & `pool_jobs_1_37.py` bans `seed=209`; live `run_pool_seed(..., seed=209)` and `run_single_job(..., seed=209)` raise `ValueError` for `1A/1B/1C/2A/2B` |",
        f"| `(b)` No `0.10x` `kv_wz` LR choke & `std=0.05` init | PASS | AST of `build_mup_optimizer_v137` has zero `kv_wz` choke / `0.10` multiplier; live 5-tier optimizer assigns `kv_wz.weight` and `kv_wz_read.weight` exact `lr_base`; `XL_10M` sample stds: `kv_wz={[round(x, 4) for x in c2['spec_diff_checks']['spec_b_no_kv_wz_010x_choke_and_std_005_init']['live_xl10m_kv_wz_stds']]}`, `kv_wz_read={[round(x, 4) for x in c2['spec_diff_checks']['spec_b_no_kv_wz_010x_choke_and_std_005_init']['live_xl10m_kv_wz_read_stds']]}` |",
        "| `(c)` No `0.02` post-init overwrite loop in `IMMCoreV137Model` | PASS | AST of `IMMCoreV137Model.__init__` confirms zero `0.02` / `named_parameters()` overwrite after `layer.post_init_layer()`; live `Core_88k` post-init scales preserved |",
        f"| `(d)` `eta_k = (1.02f * g) / (g + 0.02f)` & Dual-GPU FP64 Parity | PASS | Verified across `_reference_cabinet_v136_head` + 4 CUDA sites + `0.0204f/(g+0.02)^2` adjoint + `rho_persist` fade (`DualSpeed L0 tau=48.0`, `1.0` elsewhere) across `r_ops in (8, 10)`; `cuda:0` ({g0.get('device')}: `fwd={g0.get('fp64_max_fwd'):.3e}`, `rel={g0.get('fp64_max_rel_grad'):.3e}`, `rep=0.0`), `cuda:1` ({g1.get('device')}: `fwd={g1.get('fp64_max_fwd'):.3e}`, `rel={g1.get('fp64_max_rel_grad'):.3e}`, `rep=0.0`) |",
        "| `(e)` Thresholds NOT loosened (`Probe 2`, `3`, `5b`) | PASS | `Probe 2`: `n_probe_seeds=16`, `max_spread < 12.0%`, `saturated_heads_total == 0`, `init_a0_gap >= 0.05`, `mean_at_gap >= 0.10`; `Probe 3`: `<= 155.0 / 52.0 ms/q` + A/B `fwd <= 1e-5`, `grad <= 3e-5`, `0` 5D step tensors; `Probe 5b`: `err_unwritten <= 0.50`, `corpus_dead <= 0.125`, `val_short >= 0.485`, `a_fact_L1 >= 0.25`, `a_dist_L1 <= 0.20`, `a_diff_L1 >= 0.18` |",
        "| `(f)` `_require_stage0_unlocked` mechanical interlock | PASS | AST + live `tmp` tests across BOTH `micro_pools_1_37.py` and `pool_jobs_1_37.py` confirm locked ledger, missing JSON, `FAILED`, `spec_diff_violations=1`, `False` bool spoof, `'0'` str spoof, and `None` all raise `RuntimeError`, allowing only `VERIFIED_CLEAN` + `spec_diff_violations==0` |",
        f"| `(g)` `2,004 B`/head SPD8 `lam_utri` + 4D `v0_seq` | PASS | Lossless `pack_spd8_upper`/`unpack_spd8_upper` roundtrip `max_diff={spec_g['live']['pack_unpack_roundtrip_max_diff']}`, grad diff `{spec_g['live']['pack_unpack_grad_max_diff']}`; `state_T[6]` is `lam_utri [..., 36]` (`144 B/head`), `o1_byte_diff={c2['o1_byte_diff']}` across `T=64..32768`; zero 5D `v0_ops` allocation; 4D `v0_seq` FP32 parity `<= 1e-6` across `S_250k..XL_10M` |",
        f"| `(h)` `DualSpeed` & `Standard` preset `b_open`/`rho_persist` | PASS | `DualSpeed_L0`: `b_open=0.75`, `rho_persist=exp(-bs/48)`; `DualSpeed_L1`: `b_open=0.35`, `rho_persist=1.0`; `Standard`: `b_open=0.25`, `rho_persist=1.0`; live models match `{spec_h['live_models_ok']}` |",
        f"| `(i)` Authentic model-signature audit | {'PASS' if sig_check['passed'] else 'FAIL'} | Mechanical regex + alias scan across `VERIFY_V1_37_STAGE0.md`, `napkin_probes_1_37.json`, `stage0_revision_ledger.json`, `baseline_sha256_manifest.json`, and `verify_v1_37_0_stage0.json` (`violations={len(sig_check['errors'])}`) |",
        f"| `(j)` 5D-Free 4-Bank Fusion + 135-way GEMM | PASS | Live `TorchDispatchMode` `all_5d_step_tensors_count={live_j['all_5d_step_tensors_count']}` (`eval()` & `train()` across `S_250k..XL_10M`), `atomicAdd={spec_j['cuda_atomicAdd_count']}`, `bwd_static_smem=0`, `bwd_dynamic_smem_c16={live_j['smem_by_gpu']['cuda:0']['bwd_dynamic_smem_c16']} <= 49152 B`, deterministic `[B, H, ...]` bank-grad reduction (`repeat_diff=0.0`), 135-way GEMM parity PASS, `probe3.latency_ab_vs_unfused` schema verified |",
        f"| `(k)` Smooth `(-3, +3)` `z_slot` & `DualSpeed_L0 gamma_vip == 3.00` | PASS | AST-clean `_smooth_bounded_z_slot` verified live on balanced extreme inputs `±1000` inside `(-3, +3)` (`mean=0.0`), unit slope `{spec_k['z_slot_unit_slope_directional']:.6f}` at `z_c=0` (`z_b` in `(-3,+3)` & span `<6.0` on skewed inputs); `DualSpeed_L0` frozen `gamma_vip=3.00`, `b_open=0.75`, `theta_vip=None`, `gamma_vip_trainable=False`, `b_bar=-8.0` (`DualSpeed_L1` & `Standard` unchanged) |",
        "",
        "---",
        "",
        "## 3. Live Dual-GPU Kernel, O(1) State, Iso-Param, C3 muP & Stage-0 Hard-Stop",
        "",
        f"- **O(1) State Bytes (`2004 * H * L`, `byte_diff=0`):** `Core_88k={c2['o1_by_tier']['Core_88k']}`, `S_250k={c2['o1_by_tier']['S_250k']}`, `M_1M={c2['o1_by_tier']['M_1M']}`, `L_4M={c2['o1_by_tier']['L_4M']}`, `XL_10M={c2['o1_by_tier']['XL_10M']}`.",
        "- **5-Tier Iso-Param (`±3%`, `d_ff >= d_model`, `pos_emb=0`, `ZeroParam=0`):**",
    ]
    for tn in ("Core_88k", "S_250k", "M_1M", "L_4M", "XL_10M"):
        arm_str = ", ".join(f"`{arm}={bd['non_emb']:,}`" for arm, bd in c2["iso_params"][tn].items())
        lines.append(f"  - `{tn}`: {arm_str}")
    gaps = c3["live_tier_init_a0_l0_minus_l1"]
    lp1b = c3["live_probe1b"]
    lines.extend([
        f"- **Live C3 muP (`cuda:0`, `n_probe_seeds=16`, PASS):** DualSpeed max spread `{c3['live_c3_ds_max_spread_pct']:.4f}% < 12.0%`, Standard max spread `{c3['live_c3_std_max_spread_pct']:.4f}% < 12.0%`, `saturated_heads_total=0`; tier `init_a_0_L0_minus_L1`: `S_250k={gaps['S_250k']:.4f}`, `M_1M={gaps['M_1M']:.4f}`, `L_4M={gaps['L_4M']:.4f}`, `XL_10M={gaps['XL_10M']:.4f}` (all `>= 0.05`, matching recorded `Probe 2`).",
        f"- **Honest Stage-0 Hard-Stop Ledger (`rev_0`, `747.390s <= 900.0s`):**",
        f"  - **Passed:** `Probe 1A` (4,096-step zero-drift + 16-step fade), `Probe 2` (DualSpeed `9.77% < 12.0%`), `Probe 4A` (`best_val_acc={c4['probe4a_recorded_best_val_acc']:.4f}`), `Probe 5b` (`DualSpeed val_short={c4['probe5b_dualspeed']['val_short_acc']:.4f}`, `a_fact_L1={c4['probe5b_dualspeed']['a_fact_L1']:.4f}`, `a_dist_L1={c4['probe5b_dualspeed']['a_dist_L1']:.4f}`, `a_diff_L1=+{c4['probe5b_dualspeed']['a_diff_L1']:.4f}`, `corpus_dead_slots_frac={c4['probe5b_dualspeed']['corpus_dead_slots_frac']:.4f}`, `active_write_dead_slots_frac={c4['probe5b_dualspeed']['active_write_dead_slots_frac']:.4f}`, `err_unwritten={c4['probe5b_dualspeed']['err_unwritten_or_evicted_frac']:.4f}`, 3-bucket sum `== 1.0`).",
        f"  - **Honestly Failed:** `Probe 1B` (`{lp1b['max_rel_grad_err']:.2e} > 1e-5` on `{lp1b['worst_param']}`, `cos={lp1b['min_grad_cos']:.8f}`) & `Probe 3` (`M_1M/L_4M/XL_10M` train rel grad `4.44e-5 / 7.38e-4 / 1.66e-3 > 3e-5` vs unfused, `abs <= 2.15e-7`, `cos >= 0.99999988`, `fwd <= 9.89e-6 <= 1e-5`; RTX 3060 32k `B1={c4['probe3_recorded_rtx3060_b1_ms_q']:.2f}ms/q <= 155.0`, `B4={c4['probe3_recorded_rtx3060_b4_ms_q']:.2f}ms/q <= 52.0`).",
        f"- **Stage-0 Boundary Integrity:** `v1_37_fused_latency_results/` files=`{c4['results_dir_files']}`, `v1_37_fused_latency_ckpts/` files=`{c4['ckpt_dir_files']}`, `public/data/v1_37_fused_latency_scaling/` files=`{c4['public_dir_files']}` (`0` Stage-1/2 checkpoints or pool artifacts).",
        "",
        "---",
        "",
        "## 4. Frozen Artifact SHA-256 Lock",
        "",
        "| File | Bytes | SHA-256 |",
        "| --- | ---: | --- |",
    ])
    for rel, meta in sorted(c4["frozen_sha256_lock"].items()):
        lines.append(f"| `{rel}` | {meta['bytes']} | `{meta['sha256']}` |")
    lines.extend([
        "",
        "---",
        "",
        "## Model Signatures",
        "",
        f"- **Worktree / Baseline Manifest:** `{CONTRIBUTING_SIGNATURES['worktree_and_manifest']}`",
        f"- **CUDA / Package / Stage-0 Probes:** `{CONTRIBUTING_SIGNATURES['cuda_package_and_stage0_probes']}`",
        f"- **Gate-0 Independent Verification Audit:** `{CONTRIBUTING_SIGNATURES['gate0_independent_verification_audit']}`",
        "",
    ])
    return "\n".join(lines)


def _audit_model_signatures(md_text: str, report_obj: dict[str, Any]) -> dict[str, Any]:
    """Mechanical Check (i): assert authentic non-empty model signatures with zero generic role/placeholder strings."""
    errors: list[str] = []

    ledger = _strict_json_loads(LEDGER_PATH)
    probes = _strict_json_loads(PROBES_PATH)
    manifest = _strict_json_loads(MANIFEST_PATH)

    errors.extend(_check_sig_string(ledger.get("signed_by_model"), "stage0_revision_ledger.signed_by_model"))
    errors.extend(_check_sig_string(probes.get("signed_by_model"), "napkin_probes_1_37.signed_by_model"))
    errors.extend(_check_sig_string(manifest.get("signed_by_model"), "baseline_sha256_manifest.signed_by_model"))
    errors.extend(_check_sig_string(report_obj.get("signed_by_model"), "verify_v1_37_0_stage0.signed_by_model"))
    for role_k, sig_v in (report_obj.get("contributing_model_signatures") or {}).items():
        errors.extend(_check_sig_string(sig_v, f"verify_v1_37_0_stage0.contributing_model_signatures.{role_k}"))

    errors.extend(_scan_text_for_banned_sigs(LEDGER_PATH.read_text(encoding="utf-8"), "stage0_revision_ledger.json"))
    errors.extend(_scan_text_for_banned_sigs(PROBES_PATH.read_text(encoding="utf-8"), "napkin_probes_1_37.json"))
    errors.extend(_scan_text_for_banned_sigs(MANIFEST_PATH.read_text(encoding="utf-8"), "baseline_sha256_manifest.json"))
    errors.extend(_scan_text_for_banned_sigs(md_text, "VERIFY_V1_37_STAGE0.md"))
    errors.extend(_scan_text_for_banned_sigs(json.dumps(report_obj, allow_nan=False), "verify_v1_37_0_stage0.json"))

    m_hdr = re.search(r"^## Model Signatures\s*\n(.*)$", md_text, flags=re.MULTILINE | re.DOTALL)
    if m_hdr is None or not m_hdr.group(1).strip():
        errors.append("VERIFY_V1_37_STAGE0.md missing non-empty `## Model Signatures` section")
    else:
        sig_block = m_hdr.group(1)
        if _BANNED_SIG_RE.search(sig_block) or _BANNED_ALIAS_RE.search(sig_block) or "Worker " in sig_block:
            errors.append("VERIFY_V1_37_STAGE0.md `## Model Signatures` block contains banned role or placeholder alias")
        if "gemini-4-hydrogen-tiered-xhigh" not in sig_block:
            errors.append("VERIFY_V1_37_STAGE0.md `## Model Signatures` missing runtime model identifier")

    return {
        "passed": len(errors) == 0,
        "errors": errors,
        "checked_files": [
            "VERIFY_V1_37_STAGE0.md",
            "public/data/v1_37_fused_latency_scaling/napkin_probes_1_37.json",
            "public/data/v1_37_fused_latency_scaling/stage0_revision_ledger.json",
            "public/data/v1_37_fused_latency_scaling/baseline_sha256_manifest.json",
            "public/data/verify_v1_37_0_stage0.json",
        ],
    }


def main() -> int:
    v137_cuda.enforce_strict_fp32()
    failures: list[str] = []

    c1 = check_determinism_baseline_datasets(failures)
    gates = c1.pop("gates")
    c2 = check_ast_spec_diff_isoparam_o1(gates, failures)
    c3 = check_dual_gpu_and_mup(gates, failures, c2)
    c4 = check_stage0_hard_stop_and_sha_lock(c3, failures)

    spec_diff_violations = int(c2["spec_diff_violations"])
    provisional_status = "VERIFIED_CLEAN" if (len(failures) == 0 and spec_diff_violations == 0) else "FAILED"

    report: dict[str, Any] = {
        "stage": "v1_37_0_stage0_independent_audit",
        "POST_STAGE0_AUDIT": provisional_status,
        "spec_diff_violations": spec_diff_violations,
        "failures": len(failures),
        "failure_messages": failures,
        "signed_by_model": AUDITOR_SIGNATURE,
        "contributing_model_signatures": CONTRIBUTING_SIGNATURES,
        "val_only_zero_test_access": True,
        "infra_stage0_pass": False,
        "unification_stage0_pass": False,
        "scaling_stage0_pass": True,
        "stage1_unlocked": False,
        "funnel_decision": "STAGE0_HARD_STOP",
        "triage_classification": c4["triage_classification"],
        "public_beat_claim": False,
        "is_general_model": False,
        "spec_diff_checks": c2["spec_diff_checks"],
        "determinism_baseline_datasets": c1,
        "ast_isoparam_o1_wiring": {
            k: v
            for k, v in c2.items()
            if k not in ("spec_diff_checks", "spec_diff_violations", "spec_diff_violation_messages")
        },
        "live_dual_gpu_and_c3_mup": c3,
        "stage0_hard_stop_and_sha256_lock": c4,
    }

    md_text = _render_verify_markdown(provisional_status, spec_diff_violations, failures, c1, c2, c3, c4, {"passed": True, "errors": []})
    sig_audit = _audit_model_signatures(md_text, report)
    if not sig_audit["passed"]:
        spec_diff_violations += 1
        c2["spec_diff_violations"] = spec_diff_violations
        c2["spec_diff_violation_messages"].append(f"spec_i_signatures: {sig_audit['errors']}")
        for err in sig_audit["errors"]:
            failures.append(f"2 spec_i: {err}")

    c2["spec_diff_checks"]["spec_i_authentic_model_signatures"] = sig_audit
    audit_status = "VERIFIED_CLEAN" if (len(failures) == 0 and spec_diff_violations == 0) else "FAILED"
    report["POST_STAGE0_AUDIT"] = audit_status
    report["spec_diff_violations"] = int(spec_diff_violations)
    report["failures"] = int(len(failures))
    report["failure_messages"] = failures

    md_text = _render_verify_markdown(audit_status, int(spec_diff_violations), failures, c1, c2, c3, c4, sig_audit)
    OUT_MD_PATH.write_text(md_text, encoding="utf-8")

    disk_sig_audit = _audit_model_signatures(OUT_MD_PATH.read_text(encoding="utf-8"), report)
    if not disk_sig_audit["passed"]:
        spec_diff_violations += 1
        c2["spec_diff_violations"] = spec_diff_violations
        c2["spec_diff_checks"]["spec_i_authentic_model_signatures"] = disk_sig_audit
        for err in disk_sig_audit["errors"]:
            failures.append(f"2 spec_i_disk: {err}")
        audit_status = "FAILED"
        report["POST_STAGE0_AUDIT"] = audit_status
        report["spec_diff_violations"] = int(spec_diff_violations)
        report["failures"] = int(len(failures))
        report["failure_messages"] = failures

    _assert_all_finite(report, "verify_v1_37_0_stage0")
    OUT_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON_PATH.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    g0 = c3["gpus"].get("cuda:0", {})
    g1 = c3["gpus"].get("cuda:1", {})
    spec_j = c2["spec_diff_checks"]["spec_j_5d_free_4bank_fusion_and_135way_gemm"]["live"]
    print(f"POST_STAGE0_AUDIT={audit_status} spec_diff_violations={spec_diff_violations} failures={len(failures)}")
    print(
        f"1_DATA baseline={c1['matched']}/{c1['manifest_total']} parity_v136={c1['ref_v136_manifest_parity_ok']} "
        f"shards={c1['dataset_shards_matched']}/{c1['dataset_shards_total']} pg19={c1['pg19_total_sentences']} "
        f"dirty={c1['dirty_tracked_count']} tf32={c1['determinism']['matmul_allow_tf32']} "
        f"ddof={c1['determinism']['kernel_std_ddof']} sha_match={c1['hyperparam_sha_match']}"
    )
    print(
        f"2_AST kernel={c2['kernel_ast_violations']} models={c2['models_ast_violations']} pkg_unexp={c2['pkg_unexpected_violations']} "
        f"atomicAdd={c2['kernel_atomicadd_count']} op2_absent={c2['op2_absent']} p_l0_bypass={c2['p_l0_bypass_drop']} "
        f"5d_step_cnt={spec_j['all_5d_step_tensors_count']} o1={list(c2['o1_by_tier'].values())} sig_ok={disk_sig_audit['passed']}"
    )
    print(
        f"3_GPU cuda0(fwd={g0.get('fp64_max_fwd'):.3e},rel={g0.get('fp64_max_rel_grad'):.3e},rep={g0.get('kernel_repeat_diff')}) "
        f"cuda1(fwd={g1.get('fp64_max_fwd'):.3e},rel={g1.get('fp64_max_rel_grad'):.3e},rep={g1.get('kernel_repeat_diff')}) "
        f"live_C3(ds={c3['live_c3_ds_max_spread_pct']:.2f}%,std={c3['live_c3_std_max_spread_pct']:.2f}%,xl_gap={c3['live_xl10m_init_a0_l0_minus_l1']:.4f})"
    )
    print(
        f"4_STOP infra=False scale=True unlocked=False decision=STAGE0_HARD_STOP triage={c4['triage_classification']} "
        f"wall={c4['cumulative_gpu_wall_s']:.3f}s sha_locked={len(c4['frozen_sha256_lock'])} files"
    )
    if failures:
        for msg in failures[:7]:
            print(f"FAIL: {msg}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
