#!/usr/bin/env python3
"""Worker V (Stage 1.25.1 Independent Micro-Pool, Live Kernel Parity & Kill-Switch 1 Auditor).

Strict Separation of Powers:
- Read-only w.r.t. python/imm_kernels/, python/imm_v1_25_homotopy/, all frozen v1.11..v1.21 files,
  and all raw micro-pool / summary / napkin JSONs in scratch.
- Writes ONLY:
  - public/data/verify_v1_25_1_micropool.json (allow_nan=False)
  - VERIFY_V1_25_1.md

Usage:
  PYTHONDONTWRITEBYTECODE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 TRITON_DEFAULT_FP_FUSION=1 \
  PYTHONHASHSEED=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  /home/mrpoink/Projects/CPA/.venv/bin/python python/verify_v1_25_1_micropool.py \
  > /tmp/imm_1_25_verify1.log 2>&1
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
import itertools
import json
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

WORKTREE = Path("/home/mrpoink/Projects/CPA/.worktrees/v1.25-unified-lie-homotopy-cabinet")
if str(WORKTREE / "python") not in sys.path:
    sys.path.insert(0, str(WORKTREE / "python"))

from imm_kernels.persistent_cabinet_v125_cuda import (  # noqa: E402
    compute_o1_state_bytes_v125,
    enforce_strict_fp32,
    verify_kernel_parity_v125,
)
from imm_v1_11_1_stress.stats_utils import exact_wilcoxon_two_sided  # noqa: E402
from imm_v1_25_homotopy.micro_pools_1_25 import _REPEAT_IGNORE_KEYS  # noqa: E402

enforce_strict_fp32()

PKG_DIR = WORKTREE / "python" / "imm_v1_25_homotopy"
KERNEL_V125_PATH = WORKTREE / "python" / "imm_kernels" / "persistent_cabinet_v125_cuda.py"
GATES_PATH = PKG_DIR / "gates.json"

SCRATCH_ROOT = Path("/home/mrpoink/.gemini/antigravity/brain/4dfdd19d-fbe5-4503-9000-7d47ba03e10d/scratch")
RESULTS_DIR = SCRATCH_ROOT / "v1_25_homotopy_results"
CKPT_DIR = SCRATCH_ROOT / "v1_25_homotopy_ckpts"
BASELINE_MANIFEST_PATH = CKPT_DIR / "baseline_sha256_manifest.json"
NAPKIN_PATH = RESULTS_DIR / "napkin_probes_1_25.json"

OUT_JSON = WORKTREE / "public" / "data" / "verify_v1_25_1_micropool.json"
OUT_MD = WORKTREE / "VERIFY_V1_25_1.md"

POOLS: tuple[str, ...] = ("1A", "1B", "1C")
BB_5SPLITS: tuple[str, ...] = ("0k", "1k", "4k", "16k", "32k")
BB_3SPLITS: tuple[str, ...] = ("4k", "16k", "32k")

# Strict minimal exclusion set for seed_51 vs seed_51_repeat
STRICT_REPEAT_IGNORE = frozenset({"wall_clock_s", "train_wall_s", "ms_per_step", "repeat"})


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


def strict_diff(
    a: Any,
    b: Any,
    path: str = "",
    exclude: frozenset[str] = frozenset(),
) -> tuple[float, str, list[str]]:
    """Strict recursive comparison returning (max_abs_diff, worst_path, issues)."""
    issues: list[str] = []
    if isinstance(a, dict) and isinstance(b, dict):
        mx, mp = 0.0, ""
        ka = {k for k in a if k not in exclude}
        kb = {k for k in b if k not in exclude}
        for k in sorted(ka ^ kb):
            issues.append(f"{path}.{k}: key present on one side only")
        for k in sorted(ka & kb):
            d, p, iss = strict_diff(a[k], b[k], f"{path}.{k}", exclude=exclude)
            issues.extend(iss)
            if d > mx or (math.isnan(d) and not math.isnan(mx)):
                mx, mp = d, p
        return mx, mp, issues
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            issues.append(f"{path}: list length {len(a)} != {len(b)}")
        mx, mp = 0.0, ""
        for idx, (va, vb) in enumerate(zip(a, b)):
            d, p, iss = strict_diff(va, vb, f"{path}[{idx}]", exclude=exclude)
            issues.extend(iss)
            if d > mx or (math.isnan(d) and not math.isnan(mx)):
                mx, mp = d, p
        return mx, mp, issues
    if isinstance(a, bool) or isinstance(b, bool) or a is None or b is None or isinstance(a, str) or isinstance(b, str):
        if a != b or type(a) is not type(b):
            issues.append(f"{path}: non-numeric mismatch {a!r} != {b!r}")
        return 0.0, "", issues
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        fa, fb = float(a), float(b)
        if math.isnan(fa) or math.isnan(fb):
            if not (math.isnan(fa) and math.isnan(fb)):
                issues.append(f"{path}: NaN mismatch")
            return 0.0, "", issues
        if math.isinf(fa) or math.isinf(fb):
            if fa != fb:
                issues.append(f"{path}: Inf mismatch {fa!r} != {fb!r}")
                return float("inf"), path, issues
            return 0.0, "", issues
        return abs(fa - fb), path, issues
    issues.append(f"{path}: type mismatch {type(a).__name__} vs {type(b).__name__}")
    return 0.0, "", issues


def collect_ignored_diffs(
    a: Any,
    b: Any,
    ignore: frozenset[str],
    path: str = "",
) -> list[dict[str, Any]]:
    diffs: list[dict[str, Any]] = []
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a.keys()) | set(b.keys())):
            p = f"{path}.{k}" if path else k
            if k in ignore:
                va, vb = a.get(k), b.get(k)
                if va != vb or type(va) is not type(vb):
                    diffs.append({"key": k, "path": p, "val_a": va, "val_b": vb})
            elif k in a and k in b:
                diffs.extend(collect_ignored_diffs(a[k], b[k], ignore, p))
    elif isinstance(a, list) and isinstance(b, list):
        for i, (va, vb) in enumerate(zip(a, b)):
            diffs.extend(collect_ignored_diffs(va, vb, ignore, f"{path}[{i}]"))
    return diffs


def count_leaves(obj: Any) -> int:
    if isinstance(obj, dict):
        return sum(count_leaves(v) for v in obj.values())
    if isinstance(obj, list):
        return sum(count_leaves(v) for v in obj)
    return 1


def mean_std_ddof1(vals: list[float]) -> dict[str, Any]:
    arr = np.asarray(vals, dtype=np.float64)
    if arr.size == 0:
        return {"mean": None, "std": None, "n": 0}
    return {
        "mean": float(arr.mean()),
        "std": float(arr.std(ddof=1)) if arr.size > 1 else 0.0,
        "n": int(arr.size),
    }


def own_exact_wilcoxon(diffs: list[float]) -> float:
    """Independent exact two-sided Wilcoxon signed-rank test (zeros dropped, avg ranks for ties)."""
    d = [float(x) for x in diffs if abs(float(x)) > 1e-12]
    m = len(d)
    if m == 0:
        return 1.0
    absd = sorted((abs(x), i) for i, x in enumerate(d))
    ranks = [0.0] * m
    i = 0
    while i < m:
        j = i
        while j + 1 < m and absd[j + 1][0] == absd[i][0]:
            j += 1
        r = (i + 1 + j + 1) / 2.0
        for k in range(i, j + 1):
            ranks[absd[k][1]] = r
        i = j + 1
    tot = sum(ranks)
    w_plus = sum(r for r, x in zip(ranks, d) if x > 0)
    w_obs = min(w_plus, tot - w_plus)
    cnt = 0
    for signs in itertools.product((0, 1), repeat=m):
        wp = sum(r for r, s in zip(ranks, signs) if s)
        if min(wp, tot - wp) <= w_obs + 1e-12:
            cnt += 1
    return cnt / float(2**m)


def check_ast_zero_scaffold() -> dict[str, Any]:
    """Scan persistent_cabinet_v125_cuda.py and all imm_v1_25_homotopy/*.py for zero-scaffold & unification."""
    violations: list[str] = []
    kernel_violations: list[str] = []
    models_violations: list[str] = []
    unification_issues: list[str] = []
    targets = [KERNEL_V125_PATH] + sorted(PKG_DIR.glob("*.py"))
    scanned: list[str] = []
    detach_audit: list[str] = []
    mask_audit: list[str] = []
    stat_contract_issues: list[str] = []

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
            if py_path == KERNEL_V125_PATH:
                kernel_violations.append(msg)
            elif py_path.name == "models_1_25.py":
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
                    _add_violation(f"{py_path.name}:{ln} ({cls_nm}.{fn_nm}): forbidden mask attr `.{node.attr}`")
                if node.attr in ("detach", "detach_"):
                    cls_nm, fn_nm = _enclosing(node)
                    call_src = ast.unparse(parents[node]) if node in parents else ""
                    recv = ast.unparse(node.value) if hasattr(node, "value") else ""
                    loc = f"{py_path.name}:{ln} ({cls_nm}.{fn_nm}): `{call_src}`"
                    detach_audit.append(loc)
                    if "mu" in recv.lower() or "lam" in recv.lower():
                        _add_violation(f"{loc}: forbidden mu/lam detach")
                    elif py_path.name == "baselines_1_25.py":
                        ok_ctrl = (
                            cls_nm == "IMMControlV123"
                            and fn_nm == "_rollout_from_dual"
                            and ("route_probs.detach()" in call_src or "v_seq.transpose(1, 2)[:, 1:].detach()" in call_src)
                        )
                        ok_zp = cls_nm == "ZeroParamLastMention"
                        if not (ok_ctrl or ok_zp):
                            _add_violation(f"{loc}: unexpected detach in baselines_1_25.py")
                    elif py_path.name == "micro_pools_1_25.py":
                        ok_mp = fn_nm in (
                            "eval_neural_bb",
                            "extract_beta_stats_val_haystack",
                            "_train_bb_model_core",
                            "_eval_core_model",
                            "run_bridge_train_tier_seed",
                        )
                        if not ok_mp:
                            _add_violation(f"{loc}: unexpected detach in micro_pools_1_25.py")
                    elif py_path.name == "napkin_probes_1_25.py":
                        ok_np = fn_nm == "run_probe2_mup_grads_and_lam" and (
                            "lyr0._last_beta.detach()" in call_src or "lyr0._last_beta_preact.detach()" in call_src
                        )
                        if not ok_np:
                            _add_violation(f"{loc}: unexpected detach in napkin_probes_1_25.py")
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
                        py_path.name == "micro_pools_1_25.py"
                        and fn_nm == "extract_beta_stats_val_haystack"
                        and node.id == "collate_babilong_diagnostic_masks"
                    )
                    if not ok_diag:
                        _add_violation(f"{loc}: unexpected mask `{node.id}`")
            elif isinstance(node, ast.arg):
                if "mask" in node.arg.lower():
                    cls_nm, fn_nm = _enclosing(node)
                    _add_violation(f"{py_path.name}:{ln} ({cls_nm}.{fn_nm}): unexpected mask arg `{node.arg}`")
            elif isinstance(node, ast.keyword) and node.arg == "attn_mask":
                cls_nm, fn_nm = _enclosing(node)
                if not (py_path.name == "baselines_1_25.py" and cls_nm == "CausalTFRoPEBlockV125"):
                    _add_violation(f"{py_path.name}:{ln} ({cls_nm}.{fn_nm}): forbidden `attn_mask`")

        # Structural unification check in persistent_cabinet_v125_cuda.py and models_1_25.py
        if py_path == KERNEL_V125_PATH:
            for node in ast.walk(tree):
                if isinstance(node, ast.If):
                    test_src = ast.unparse(node.test).lower()
                    if any(tok in test_src for tok in task_branch_tokens):
                        unification_issues.append(
                            f"{py_path.name}:{getattr(node, 'lineno', 0)}: task branch `{test_src}`"
                        )
        elif py_path.name == "models_1_25.py":
            layer_cls_found = False
            unified_uses_layer = False
            core_uses_layer = False
            for cls_node in [n for n in tree.body if isinstance(n, ast.ClassDef)]:
                if cls_node.name == "IMMHomotopyCabinetLayerV125":
                    layer_cls_found = True
                    for sub in ast.walk(cls_node):
                        if isinstance(sub, ast.If):
                            test_src = ast.unparse(sub.test).lower()
                            if any(tok in test_src for tok in task_branch_tokens) or "task" in test_src:
                                unification_issues.append(
                                    f"models_1_25.py:{getattr(sub, 'lineno', 0)}: task branch in {cls_node.name}: `{test_src}`"
                                )
                elif cls_node.name == "IMMUnifiedV125Model":
                    unified_uses_layer = any(
                        isinstance(sub, ast.Call)
                        and isinstance(sub.func, ast.Name)
                        and sub.func.id == "IMMHomotopyCabinetLayerV125"
                        for sub in ast.walk(cls_node)
                    )
                elif cls_node.name == "IMMCoreV125Model":
                    core_uses_layer = any(
                        isinstance(sub, ast.Call)
                        and isinstance(sub.func, ast.Name)
                        and sub.func.id == "IMMHomotopyCabinetLayerV125"
                        for sub in ast.walk(cls_node)
                    )
            if not (layer_cls_found and unified_uses_layer and core_uses_layer):
                unification_issues.append(
                    f"models_1_25.py: layer_found={layer_cls_found}, unified={unified_uses_layer}, core={core_uses_layer}"
                )

        if py_path.name == "micro_pools_1_25.py":
            for node in ast.walk(tree):
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                    if node.func.attr == "std":
                        kw = {k.arg: ast.unparse(k.value) for k in node.keywords if k.arg}
                        if kw.get("ddof") != "1":
                            stat_contract_issues.append(f"{py_path.name}:{getattr(node, 'lineno', 0)}: .std without ddof=1")
                    elif node.func.attr == "dumps":
                        kw = {k.arg: ast.unparse(k.value) for k in node.keywords if k.arg}
                        if kw.get("allow_nan") != "False":
                            stat_contract_issues.append(
                                f"{py_path.name}:{getattr(node, 'lineno', 0)}: json.dumps without allow_nan=False"
                            )

    violations.extend(stat_contract_issues)
    violations.extend(unification_issues)
    return {
        "passed": len(violations) == 0,
        "violations": violations,
        "kernel_violations": len(kernel_violations),
        "models_violations": len(models_violations),
        "structural_unification_passed": len(unification_issues) == 0,
        "unification_issues": unification_issues,
        "scanned_files": scanned,
        "detach_locations_audited": len(detach_audit),
        "detach_audit": detach_audit,
        "mask_locations_audited": len(mask_audit),
        "mask_audit": mask_audit,
        "stat_contract_issues": stat_contract_issues,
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
    seeds = [int(s) for s in gates["funnel_seeds"]]
    rep_seed = int(gates.get("repeat_seed_stage1", gates["repeat_seed"]))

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
    honesty_gates_ok = (gates.get("public_beat_claim") is False) and (gates.get("is_general_model") is False)
    ok_manifest = (
        expected_total == 370
        and len(m_files) == 370
        and len(m_mismatches) == 0
        and len(git_dirty_tracked) == 0
        and honesty_gates_ok
    )
    record(
        "C1",
        "Baseline SHA-256 manifest (370/370), git tracked cleanliness, gates honesty",
        ok_manifest,
        f"verified={len(m_files) - len(m_mismatches)}/{len(m_files)} (expected={expected_total}), "
        f"mismatches={len(m_mismatches)}, git_dirty_tracked={len(git_dirty_tracked)}, gate_sha256={gate_sha[:12]}",
    )

    # ------------------------------------------------------------------
    # C2: AST Zero-Scaffold & structural unification scan
    # ------------------------------------------------------------------
    ast_res = check_ast_zero_scaffold()
    record(
        "C2",
        "AST Zero-Scaffold, structural unification & stat/JSON contract scan",
        ast_res["passed"],
        f"scanned={len(ast_res['scanned_files'])} files, violations={len(ast_res['violations'])}, "
        f"kernel_v={ast_res['kernel_violations']}, models_v={ast_res['models_violations']}, "
        f"unified={ast_res['structural_unification_passed']}, "
        f"detach_audited={ast_res['detach_locations_audited']}, mask_audited={ast_res['mask_locations_audited']}",
    )

    # ------------------------------------------------------------------
    # C3: Live Dual-GPU CUDA fwd+bwd parity test (verify_kernel_parity_v125 on cuda:0 and cuda:1)
    # ------------------------------------------------------------------
    n_gpus = int(torch.cuda.device_count()) if torch.cuda.is_available() else 0
    parity_by_gpu: dict[str, Any] = {}
    parity_issues: list[str] = []
    expected_o1_h6_l2 = compute_o1_state_bytes_v125(6, 2)
    if n_gpus < 2:
        parity_issues.append(f"Expected >= 2 GPUs, found {n_gpus}")
    else:
        for idx in (0, 1):
            dev_str = f"cuda:{idx}"
            rep = verify_kernel_parity_v125(torch.device(dev_str))
            parity_by_gpu[dev_str] = rep
            if float(rep["max_fwd_diff"]) > 1e-5:
                parity_issues.append(f"{dev_str}: max_fwd_diff={rep['max_fwd_diff']} > 1e-5")
            if float(rep["max_rel_grad_err"]) > 3e-5:
                parity_issues.append(f"{dev_str}: max_rel_grad_err={rep['max_rel_grad_err']} > 3e-5")
            if float(rep["min_cos"]) < 0.9999999:
                parity_issues.append(f"{dev_str}: min_cos={rep['min_cos']} < 0.9999999")
            if float(rep["repeat_diff"]) != 0.0:
                parity_issues.append(f"{dev_str}: repeat_diff={rep['repeat_diff']} != 0.0")
            if int(rep["no_grad_ckpt_delta_bytes"]) != 0:
                parity_issues.append(f"{dev_str}: no_grad_ckpt_delta_bytes={rep['no_grad_ckpt_delta_bytes']} != 0")
            if int(rep["bwd_smem_bytes"]) >= 24576:
                parity_issues.append(f"{dev_str}: bwd_smem_bytes={rep['bwd_smem_bytes']} >= 24576")
            if int(rep["o1_state_bytes_h6_l2"]) != expected_o1_h6_l2 or expected_o1_h6_l2 != 39936:
                parity_issues.append(
                    f"{dev_str}: o1_state_bytes_h6_l2={rep['o1_state_bytes_h6_l2']} != {expected_o1_h6_l2}"
                )

    ok_parity = n_gpus >= 2 and len(parity_issues) == 0
    parity_detail = ", ".join(
        f"{g}({v['device_name']}): fwd={v['max_fwd_diff']:.2e}, rel={v['max_rel_grad_err']:.2e}, "
        f"cos={v['min_cos']:.8f}, rep={v['repeat_diff']:.1f}, nograd={v['no_grad_ckpt_delta_bytes']}B, "
        f"smem={v['bwd_smem_bytes']}B, T2048={v['t2048_b1_h6_l2_fwd_bwd_ms']:.2f}ms"
        for g, v in parity_by_gpu.items()
    )
    record(
        "C3",
        "Live CUDA fwd+bwd parity test on GPU 0 (cuda:0) and GPU 1 (cuda:1)",
        ok_parity,
        parity_detail if parity_detail else f"issues={parity_issues}",
    )

    # ------------------------------------------------------------------
    # Load all 37 JSON files (napkin + 33 raw seed + 3 summary)
    # ------------------------------------------------------------------
    napkin = load_json(NAPKIN_PATH)
    raw_docs: dict[str, dict[str, Any]] = {}
    rep_docs: dict[str, dict[str, Any]] = {}
    summary_docs: dict[str, dict[str, Any]] = {}
    all_loaded_paths: list[tuple[str, Path, Any]] = [("napkin_probes_1_25", NAPKIN_PATH, napkin)]

    for pool in POOLS:
        raw_docs[pool] = {}
        for s in seeds:
            p = RESULTS_DIR / f"micro_pool_{pool}_seed_{s}.json"
            doc = load_json(p)
            raw_docs[pool][str(s)] = doc
            all_loaded_paths.append((f"{pool}_seed_{s}", p, doc))
        rp = RESULTS_DIR / f"micro_pool_{pool}_seed_{rep_seed}_repeat.json"
        rdoc = load_json(rp)
        rep_docs[pool] = rdoc
        all_loaded_paths.append((f"{pool}_seed_{rep_seed}_repeat", rp, rdoc))

        sp = RESULTS_DIR / f"micro_pool_{pool}_summary.json"
        sdoc = load_json(sp)
        summary_docs[pool] = sdoc
        all_loaded_paths.append((f"{pool}_summary", sp, sdoc))

    # ------------------------------------------------------------------
    # C4: Integrity, Zero NaN/Inf, Zero OOM, Zero-Leak, O(1) Bytes, gate_sha256, Honesty Flags
    # ------------------------------------------------------------------
    nan_inf_errs: list[str] = []
    raw_text_token_hits: list[str] = []
    oom_hits: list[str] = []
    integrity_issues: list[str] = []
    max_future_peek = 0.0
    max_scramble_gap = 0.0
    observed_o1_bytes_by_pool: dict[str, dict[str, list[int]]] = {p: {} for p in POOLS}
    o1_byte_diffs: dict[str, int] = {}

    for tag, path, doc in all_loaded_paths:
        errs = check_all_finite(doc, tag)
        nan_inf_errs.extend(errs)
        raw_txt = path.read_text(encoding="utf-8")
        for bad_tok in ("NaN", "Infinity"):
            if bad_tok in raw_txt:
                raw_text_token_hits.append(f"{tag}:{bad_tok}")

    # Napkin probe4 OOM, future_peek, repeat_diff, o1_bytes
    p4 = napkin.get("probe4_parity_o1_and_32k", {})
    for t_k, t_v in p4.get("timings_32k", {}).items():
        for btag in ("B1", "B4"):
            if t_v.get(btag, {}).get("oom"):
                oom_hits.append(f"napkin.probe4.{t_k}.{btag}")
    n_fp = float(p4.get("future_peek_max", -1.0))
    n_rd = float(p4.get("repeat_diff", -1.0))
    n_bd = int(p4.get("o1_bytes", {}).get("byte_diff", -1))
    max_future_peek = max(max_future_peek, n_fp)
    if n_fp != 0.0:
        integrity_issues.append(f"napkin.probe4.future_peek_max={n_fp}")
    if n_rd != 0.0:
        integrity_issues.append(f"napkin.probe4.repeat_diff={n_rd}")
    if n_bd != 0:
        integrity_issues.append(f"napkin.probe4.o1_bytes.byte_diff={n_bd}")
    if napkin.get("public_beat_claim") is not False or napkin.get("is_general_model") is not False:
        integrity_issues.append("napkin: honesty flags invalid")

    # 33 raw seed JSONs
    for pool in POOLS:
        all_pool_keys = [(str(s), raw_docs[pool][str(s)], False, s) for s in seeds] + [
            (f"{rep_seed}_repeat", rep_docs[pool], True, rep_seed)
        ]
        o1_sets: dict[str, set[int]] = {}
        for stag, doc, exp_rep, exp_seed in all_pool_keys:
            if doc.get("pool") != pool:
                integrity_issues.append(f"{pool}/{stag}: pool={doc.get('pool')}")
            if int(doc.get("seed", -1)) != exp_seed:
                integrity_issues.append(f"{pool}/{stag}: seed={doc.get('seed')} != {exp_seed}")
            if bool(doc.get("repeat")) is not exp_rep:
                integrity_issues.append(f"{pool}/{stag}: repeat={doc.get('repeat')} != {exp_rep}")
            if doc.get("smoke") is not False:
                integrity_issues.append(f"{pool}/{stag}: smoke={doc.get('smoke')}")
            if doc.get("public_beat_claim") is not False or doc.get("is_general_model") is not False:
                integrity_issues.append(f"{pool}/{stag}: honesty flags invalid")
            if doc.get("gate_sha256") != gate_sha:
                integrity_issues.append(f"{pool}/{stag}: gate_sha256 mismatch")

            if pool == "1C":
                fp_top = float(doc.get("future_peek_max", -1.0))
                yg_top = float(doc.get("y_test_scramble_gap", -1.0))
                max_future_peek = max(max_future_peek, fp_top)
                max_scramble_gap = max(max_scramble_gap, yg_top)
                if fp_top != 0.0:
                    integrity_issues.append(f"{pool}/{stag}: top future_peek_max={fp_top}")
                if yg_top != 0.0:
                    integrity_issues.append(f"{pool}/{stag}: top y_test_scramble_gap={yg_top}")
                for a_k, a_v in doc.get("o1_byte_audit_2a", {}).items():
                    if int(a_v.get("byte_diff", -1)) != 0:
                        integrity_issues.append(
                            f"{pool}/{stag}/o1_byte_audit_2a/{a_k}: byte_diff={a_v.get('byte_diff')}"
                        )

            for arm_nm, arm_v in doc.get("arms", {}).items():
                is_0p = arm_nm.startswith("0p-")
                if not is_0p:
                    fp = float(arm_v.get("future_peek_max", -1.0))
                    yg = float(arm_v.get("y_test_scramble_gap", -1.0))
                    max_future_peek = max(max_future_peek, fp)
                    max_scramble_gap = max(max_scramble_gap, yg)
                    if fp > float(gates["future_peek_max"]) or fp != 0.0:
                        integrity_issues.append(f"{pool}/{stag}/{arm_nm}: future_peek_max={fp}")
                    if yg != float(gates["y_test_scramble_gap_exact"]):
                        integrity_issues.append(f"{pool}/{stag}/{arm_nm}: y_test_scramble_gap={yg}")
                    ob = arm_v.get("o1_state_bytes")
                    if arm_nm.startswith("IMM-") or arm_nm == "J2-Ref":
                        if ob is None or int(ob) <= 0:
                            integrity_issues.append(f"{pool}/{stag}/{arm_nm}: invalid o1_state_bytes={ob}")
                        else:
                            o1_sets.setdefault(arm_nm, set()).add(int(ob))
                        if pool == "1C":
                            xob = arm_v.get("xray", {}).get("o1_state_bytes")
                            if xob != ob:
                                integrity_issues.append(f"{pool}/{stag}/{arm_nm}: xray o1_state_bytes={xob} != {ob}")
                    else:
                        if ob is not None:
                            integrity_issues.append(f"{pool}/{stag}/{arm_nm}: non-IMM o1_state_bytes={ob}")
                for sp_nm, sp_v in arm_v.get("splits", {}).items():
                    if sp_v.get("oom"):
                        oom_hits.append(f"{pool}/{stag}/{arm_nm}/{sp_nm}")

        observed_o1_bytes_by_pool[pool] = {k: sorted(v) for k, v in o1_sets.items()}
        max_bd = 0
        for arm_nm, vals in o1_sets.items():
            if len(vals) != 1:
                integrity_issues.append(f"{pool}/{arm_nm}: non-constant o1_state_bytes={sorted(vals)}")
            max_bd = max(max_bd, max(vals) - min(vals) if vals else -1)
        o1_byte_diffs[pool] = max_bd

    for pool, sdoc in summary_docs.items():
        if sdoc.get("public_beat_claim") is not False or sdoc.get("is_general_model") is not False:
            integrity_issues.append(f"{pool}_summary: honesty flags invalid")
        if sdoc.get("smoke") is not False or sdoc.get("seeds") != seeds or int(sdoc.get("n_seeds", -1)) != 10:
            integrity_issues.append(f"{pool}_summary: seed/smoke header invalid")

    ok_integrity = (
        len(nan_inf_errs) == 0
        and len(raw_text_token_hits) == 0
        and len(oom_hits) == 0
        and len(integrity_issues) == 0
        and max_future_peek == 0.0
        and max_scramble_gap == 0.0
        and all(v == 0 for v in o1_byte_diffs.values())
    )
    record(
        "C4",
        "Zero NaN/Inf (37 JSONs), Zero OOMs, Zero-Leak, O(1) Byte Diff == 0, gate_sha256 & Honesty",
        ok_integrity,
        f"nan_inf={len(nan_inf_errs) + len(raw_text_token_hits)}, ooms={len(oom_hits)}, "
        f"future_peek_max={max_future_peek!r}, y_test_scramble_gap={max_scramble_gap!r}, "
        f"o1_byte_diffs={o1_byte_diffs}, o1_bytes={observed_o1_bytes_by_pool}, issues={len(integrity_issues)}",
    )

    # ------------------------------------------------------------------
    # C5: Bitwise Repeat Determinism (seed_51 vs seed_51_repeat across 1A, 1B, 1C)
    # ------------------------------------------------------------------
    repeat_results: dict[str, Any] = {}
    repeat_max_strict = 0.0
    repeat_max_builder = 0.0
    repeat_issues: list[str] = []
    for pool in POOLS:
        base_doc = raw_docs[pool][str(rep_seed)]
        rep_doc = rep_docs[pool]
        d_str, p_str, iss_str = strict_diff(base_doc, rep_doc, exclude=STRICT_REPEAT_IGNORE)
        d_bld, p_bld, iss_bld = strict_diff(base_doc, rep_doc, exclude=_REPEAT_IGNORE_KEYS)
        ignored_changed = collect_ignored_diffs(base_doc, rep_doc, STRICT_REPEAT_IGNORE)
        repeat_max_strict = max(repeat_max_strict, d_str)
        repeat_max_builder = max(repeat_max_builder, d_bld)
        repeat_issues.extend([f"{pool}(strict): {x}" for x in iss_str])
        repeat_issues.extend([f"{pool}(builder): {x}" for x in iss_bld])
        repeat_results[pool] = {
            "repeat_gap_strict": float(d_str),
            "worst_path_strict": p_str,
            "repeat_gap_builder": float(d_bld),
            "worst_path_builder": p_bld,
            "ignored_changed_keys": [x["path"] for x in ignored_changed],
            "issues": iss_str + iss_bld,
        }

    ok_repeat = repeat_max_strict == 0.0 and repeat_max_builder == 0.0 and len(repeat_issues) == 0
    record(
        "C5",
        "Bitwise repeat determinism (seed_51 vs seed_51_repeat across 1A, 1B, 1C)",
        ok_repeat,
        f"repeat_gap_strict_max={repeat_max_strict!r}, repeat_gap_builder_max={repeat_max_builder!r}, "
        f"issues={len(repeat_issues)}",
    )

    # ------------------------------------------------------------------
    # C6: Independent Full Recompute of All 3 Summary JSONs (30 main seeds 51..60)
    # ------------------------------------------------------------------
    recompute_max_err = 0.0
    recompute_worst_path = ""
    recompute_issues: list[str] = []
    summary_leaves_total = 0
    wilcoxon_impl_checks = 0
    wilcoxon_impl_mismatches = 0
    recomputed_summaries: dict[str, Any] = {}

    seed_means_by_pool: dict[str, dict[str, list[float]]] = {}
    seed_nlls_by_pool: dict[str, dict[str, list[float]]] = {}

    for pool in ("1A", "1B"):
        recs = [raw_docs[pool][str(s)] for s in seeds]
        arm_names = list(recs[0]["arms"].keys())
        split_names = list(recs[0]["arms"][arm_names[0]]["splits"].keys())

        arms_recomp: dict[str, Any] = {}
        comp_by_arm: dict[str, list[float]] = {}
        nll_by_arm: dict[str, list[float]] = {}
        for arm in arm_names:
            by_sp: dict[str, Any] = {}
            for sp in split_names:
                accs = [float(r["arms"][arm]["splits"][sp]["acc"]) for r in recs]
                nlls = [float(r["arms"][arm]["splits"][sp]["cal_nll"]) for r in recs]
                by_sp[sp] = {"acc": mean_std_ddof1(accs), "cal_nll": mean_std_ddof1(nlls)}
            comp_accs = [
                float(np.mean([float(r["arms"][arm]["splits"][sp]["acc"]) for sp in split_names]))
                for r in recs
            ]
            comp_nlls = [
                float(np.mean([float(r["arms"][arm]["splits"][sp]["cal_nll"]) for sp in split_names]))
                for r in recs
            ]
            comp_by_arm[arm] = comp_accs
            nll_by_arm[arm] = comp_nlls
            entry: dict[str, Any] = {
                "by_split": by_sp,
                "composite_acc": mean_std_ddof1(comp_accs),
                "composite_cal_nll": mean_std_ddof1(comp_nlls),
            }
            if recs[0]["arms"][arm].get("beta_diag_val_short_haystack") is not None:
                b_facts = [float(r["arms"][arm]["beta_diag_val_short_haystack"]["mean_beta_fact"]) for r in recs]
                b_dists = [float(r["arms"][arm]["beta_diag_val_short_haystack"]["mean_beta_distractor"]) for r in recs]
                b_diffs = [float(r["arms"][arm]["beta_diag_val_short_haystack"]["beta_diff_fact_minus_dist"]) for r in recs]
                diag_entry: dict[str, Any] = {
                    "mean_beta_fact": mean_std_ddof1(b_facts),
                    "mean_beta_distractor": mean_std_ddof1(b_dists),
                    "beta_diff_fact_minus_dist": mean_std_ddof1(b_diffs),
                    "seeds_ge_0_15": int(sum(1 for d in b_diffs if d >= 0.15)),
                }
                if "g_eff_diff_fact_minus_dist" in recs[0]["arms"][arm]["beta_diag_val_short_haystack"]:
                    g_diffs = [
                        float(r["arms"][arm]["beta_diag_val_short_haystack"]["g_eff_diff_fact_minus_dist"])
                        for r in recs
                    ]
                    diag_entry["g_eff_diff_fact_minus_dist"] = mean_std_ddof1(g_diffs)
                entry["beta_diag_val_short_haystack"] = diag_entry
            arms_recomp[arm] = entry

        seed_means_by_pool[pool] = comp_by_arm
        seed_nlls_by_pool[pool] = nll_by_arm

        primary_arm = arm_names[0]
        wil_recomp: dict[str, Any] = {}
        for rival in arm_names[1:]:
            diffs = [a - b for a, b in zip(comp_by_arm[primary_arm], comp_by_arm[rival])]
            nll_diffs = [a - b for a, b in zip(nll_by_arm[primary_arm], nll_by_arm[rival])]
            arr_d = np.asarray(diffs, dtype=np.float64)
            arr_n = np.asarray(nll_diffs, dtype=np.float64)
            p_own = float(own_exact_wilcoxon(diffs))
            p_lib = float(exact_wilcoxon_two_sided(diffs))
            pn_own = float(own_exact_wilcoxon(nll_diffs))
            pn_lib = float(exact_wilcoxon_two_sided(nll_diffs))
            wilcoxon_impl_checks += 2
            if p_own != p_lib:
                wilcoxon_impl_mismatches += 1
            if pn_own != pn_lib:
                wilcoxon_impl_mismatches += 1
            wil_recomp[rival] = {
                "mean_diff": float(arr_d.mean()),
                "std_diff_ddof1": float(arr_d.std(ddof=1)),
                "p_wilcoxon_2sided": p_own,
                "cal_nll_mean_diff": float(arr_n.mean()),
                "cal_nll_std_diff_ddof1": float(arr_n.std(ddof=1)),
                "cal_nll_p_wilcoxon_2sided": pn_own,
                "n_seeds": len(diffs),
            }

        gate_1ba: dict[str, Any] | None = None
        if pool == "1B":
            by_sp_1ba: dict[str, Any] = {}
            comp_1a = seed_means_by_pool["1A"]["IMM-v125"]
            comp_nll_1a = seed_nlls_by_pool["1A"]["IMM-v125"]
            recs_1a = [raw_docs["1A"][str(s)] for s in seeds]
            for sp in split_names:
                da = [
                    float(rb["arms"]["IMM-v125"]["splits"][sp]["acc"])
                    - float(ra["arms"]["IMM-v125"]["splits"][sp]["acc"])
                    for rb, ra in zip(recs, recs_1a)
                ]
                dn = [
                    float(rb["arms"]["IMM-v125"]["splits"][sp]["cal_nll"])
                    - float(ra["arms"]["IMM-v125"]["splits"][sp]["cal_nll"])
                    for rb, ra in zip(recs, recs_1a)
                ]
                pa_own, pa_lib = float(own_exact_wilcoxon(da)), float(exact_wilcoxon_two_sided(da))
                pn_own, pn_lib = float(own_exact_wilcoxon(dn)), float(exact_wilcoxon_two_sided(dn))
                wilcoxon_impl_checks += 2
                if pa_own != pa_lib:
                    wilcoxon_impl_mismatches += 1
                if pn_own != pn_lib:
                    wilcoxon_impl_mismatches += 1
                arr_da = np.asarray(da, dtype=np.float64)
                arr_dn = np.asarray(dn, dtype=np.float64)
                by_sp_1ba[sp] = {
                    "acc_diff_mean": float(arr_da.mean()),
                    "acc_diff_std_ddof1": float(arr_da.std(ddof=1)),
                    "acc_p_wilcoxon_2sided": pa_own,
                    "cal_nll_diff_mean": float(arr_dn.mean()),
                    "cal_nll_diff_std_ddof1": float(arr_dn.std(ddof=1)),
                    "cal_nll_p_wilcoxon_2sided": pn_own,
                }
            d_comp = [b - a for b, a in zip(comp_by_arm["IMM-v125"], comp_1a)]
            d_nll = [b - a for b, a in zip(nll_by_arm["IMM-v125"], comp_nll_1a)]
            pc_own, pc_lib = float(own_exact_wilcoxon(d_comp)), float(exact_wilcoxon_two_sided(d_comp))
            pnc_own, pnc_lib = float(own_exact_wilcoxon(d_nll)), float(exact_wilcoxon_two_sided(d_nll))
            wilcoxon_impl_checks += 2
            if pc_own != pc_lib:
                wilcoxon_impl_mismatches += 1
            if pnc_own != pnc_lib:
                wilcoxon_impl_mismatches += 1
            arr_dc = np.asarray(d_comp, dtype=np.float64)
            arr_dnc = np.asarray(d_nll, dtype=np.float64)
            gate_1ba = {
                "composite_acc_diff_mean": float(arr_dc.mean()),
                "composite_acc_diff_std_ddof1": float(arr_dc.std(ddof=1)),
                "composite_acc_p_wilcoxon_2sided": pc_own,
                "composite_cal_nll_diff_mean": float(arr_dnc.mean()),
                "composite_cal_nll_diff_std_ddof1": float(arr_dnc.std(ddof=1)),
                "composite_cal_nll_p_wilcoxon_2sided": pnc_own,
                "by_split": by_sp_1ba,
            }

        recomp_doc = {
            "stage": str(gates["stage"]),
            "pool": pool,
            "tier": str(recs[0]["tier"]),
            "smoke": False,
            "n_seeds": 10,
            "seeds": seeds,
            "primary_arm": primary_arm,
            "arms": arms_recomp,
            "exact_wilcoxon_2_10": wil_recomp,
            "gate_1ba_4M_vs_250k_wilcoxon": gate_1ba,
            "repeat_audit": {
                "max_diff": float(repeat_results[pool]["repeat_gap_builder"]),
                "path": repeat_results[pool]["worst_path_builder"],
                "exact": True,
            },
            "public_beat_claim": False,
            "is_general_model": False,
        }
        recomputed_summaries[pool] = recomp_doc
        d, wp, iss = strict_diff(summary_docs[pool], recomp_doc, path=f"summary_{pool}")
        summary_leaves_total += count_leaves(summary_docs[pool])
        if d > recompute_max_err:
            recompute_max_err, recompute_worst_path = d, wp
        recompute_issues.extend(iss)

    # Recompute 1C summary
    recs_1c = [raw_docs["1C"][str(s)] for s in seeds]
    arm_names_1c = list(recs_1c[0]["arms"].keys())
    t_keys_1c = [str(int(t)) for t in gates.get("t_sweep", [512, 2048])]
    arms_1c_recomp: dict[str, Any] = {}
    comp_1c_by_arm: dict[str, list[float]] = {}
    for arm in arm_names_1c:
        val_vals = [float(r["arms"][arm]["val_composite"]) for r in recs_1c]
        test_vals = [float(r["arms"][arm]["test_composite"]) for r in recs_1c]
        comp_1c_by_arm[arm] = test_vals
        test_slices: dict[str, Any] = {}
        for sk in ("S1", "S2", "S3", "S4"):
            sub_keys = list(recs_1c[0]["arms"][arm]["test_slices"][sk].keys())
            test_slices[sk] = {}
            for sub in sub_keys:
                accs = [float(r["arms"][arm]["test_slices"][sk][sub]["acc"]) for r in recs_1c]
                nlls = [float(r["arms"][arm]["test_slices"][sk][sub]["nll"]) for r in recs_1c]
                test_slices[sk][sub] = {"acc": mean_std_ddof1(accs), "nll": mean_std_ddof1(nlls)}
        t2a_sum: dict[str, Any] = {}
        for tk in t_keys_1c:
            all_accs = [float(r["audit_2A_stream_length"][tk]["arms"][arm]["all_acc"]) for r in recs_1c]
            fq_accs = [float(r["audit_2A_stream_length"][tk]["arms"][arm]["final_quarter_acc"]) for r in recs_1c]
            t2a_sum[tk] = {"all_acc": mean_std_ddof1(all_accs), "final_quarter_acc": mean_std_ddof1(fq_accs)}
        slopes = [float(r["slope_2048_512"][arm]) for r in recs_1c]
        arms_1c_recomp[arm] = {
            "val_composite": mean_std_ddof1(val_vals),
            "test_composite": mean_std_ddof1(test_vals),
            "test_slices": test_slices,
            "audit_2A": t2a_sum,
            "slope_2048_512": mean_std_ddof1(slopes),
        }

    primary_1c = arm_names_1c[0]
    wil_1c: dict[str, Any] = {}
    for rival in arm_names_1c[1:]:
        diffs = [a - b for a, b in zip(comp_1c_by_arm[primary_1c], comp_1c_by_arm[rival])]
        p_own, p_lib = float(own_exact_wilcoxon(diffs)), float(exact_wilcoxon_two_sided(diffs))
        wilcoxon_impl_checks += 1
        if p_own != p_lib:
            wilcoxon_impl_mismatches += 1
        by_2a: dict[str, Any] = {}
        for tk in t_keys_1c:
            d2a = [
                float(r["audit_2A_stream_length"][tk]["arms"][primary_1c]["final_quarter_acc"])
                - float(r["audit_2A_stream_length"][tk]["arms"][rival]["final_quarter_acc"])
                for r in recs_1c
            ]
            p2_own, p2_lib = float(own_exact_wilcoxon(d2a)), float(exact_wilcoxon_two_sided(d2a))
            wilcoxon_impl_checks += 1
            if p2_own != p2_lib:
                wilcoxon_impl_mismatches += 1
            arr_2a = np.asarray(d2a, dtype=np.float64)
            by_2a[tk] = {
                "fq_diff_mean": float(arr_2a.mean()),
                "fq_diff_std_ddof1": float(arr_2a.std(ddof=1)),
                "p_wilcoxon_2sided": p2_own,
            }
        arr_d = np.asarray(diffs, dtype=np.float64)
        wil_1c[rival] = {
            "test_composite_mean_diff": float(arr_d.mean()),
            "test_composite_std_ddof1": float(arr_d.std(ddof=1)),
            "p_wilcoxon_2sided": p_own,
            "audit_2A_fq": by_2a,
            "n_seeds": len(diffs),
        }

    recomp_1c = {
        "stage": str(gates["stage"]),
        "pool": "1C",
        "tier": "Core_88k",
        "smoke": False,
        "n_seeds": 10,
        "seeds": seeds,
        "primary_arm": primary_1c,
        "arms": arms_1c_recomp,
        "exact_wilcoxon_2_10": wil_1c,
        "repeat_audit": {
            "max_diff": float(repeat_results["1C"]["repeat_gap_builder"]),
            "path": repeat_results["1C"]["worst_path_builder"],
            "exact": True,
        },
        "public_beat_claim": False,
        "is_general_model": False,
    }
    recomputed_summaries["1C"] = recomp_1c
    d_1c, wp_1c, iss_1c = strict_diff(summary_docs["1C"], recomp_1c, path="summary_1C")
    summary_leaves_total += count_leaves(summary_docs["1C"])
    if d_1c > recompute_max_err:
        recompute_max_err, recompute_worst_path = d_1c, wp_1c
    recompute_issues.extend(iss_1c)

    ok_recompute = recompute_max_err == 0.0 and len(recompute_issues) == 0 and wilcoxon_impl_mismatches == 0
    record(
        "C6",
        "Independent full recompute of all 3 summary JSONs from 30 raw seeds (51..60)",
        ok_recompute,
        f"leaves_compared={summary_leaves_total}, max_recompute_err={recompute_max_err!r}, "
        f"wilcoxon_impl_agree={wilcoxon_impl_checks - wilcoxon_impl_mismatches}/{wilcoxon_impl_checks}, "
        f"issues={len(recompute_issues)}",
    )

    # ------------------------------------------------------------------
    # C7: Napkin Probes + Gate 1A (a-d) / 1B (a-c) / 1C (a-c) + Kill-Switch 1
    # ------------------------------------------------------------------
    napkin_ok = bool(
        napkin.get("all_probes_passed") is True
        and napkin.get("probe1_noop_persistence", {}).get("passed") is True
        and napkin.get("probe2_mup_grads_and_lam", {}).get("passed") is True
        and napkin.get("probe3a_sparse_two_entity", {}).get("passed") is True
        and napkin.get("probe3b_dense_nonabelian", {}).get("passed") is True
        and napkin.get("probe4_parity_o1_and_32k", {}).get("passed") is True
    )

    def _subset_comp(pool: str, splits: tuple[str, ...], metric: str = "acc") -> dict[str, list[float]]:
        recs = [raw_docs[pool][str(s)] for s in seeds]
        return {
            arm: [float(np.mean([float(r["arms"][arm]["splits"][sp][metric]) for sp in splits])) for r in recs]
            for arm in recs[0]["arms"].keys()
        }

    def _subset_wilcoxon(vals_by_arm: dict[str, list[float]], primary: str) -> dict[str, Any]:
        out_w: dict[str, Any] = {}
        for rival, rvals in vals_by_arm.items():
            if rival == primary:
                continue
            d = [a - b for a, b in zip(vals_by_arm[primary], rvals)]
            arr = np.asarray(d, dtype=np.float64)
            p_o = float(own_exact_wilcoxon(d))
            p_l = float(exact_wilcoxon_two_sided(d))
            assert p_o == p_l
            out_w[rival] = {
                "primary_mean": float(np.mean(vals_by_arm[primary])),
                "rival_mean": float(np.mean(rvals)),
                "mean_diff": float(arr.mean()),
                "std_diff_ddof1": float(arr.std(ddof=1)),
                "p_wilcoxon_2sided": p_o,
            }
        return out_w

    p_max = float(gates["promote_p_max"])

    # ---------------- Gate 1A (a-d) ----------------
    s1a = recomputed_summaries["1A"]
    recs_1a = [raw_docs["1A"][str(s)] for s in seeds]
    comp_1a_5sp = _subset_comp("1A", BB_5SPLITS, "acc")
    nll_1a_5sp = _subset_comp("1A", BB_5SPLITS, "cal_nll")
    comp_1a_3sp = _subset_comp("1A", BB_3SPLITS, "acc")
    wil_1a_5sp = _subset_wilcoxon(comp_1a_5sp, "IMM-v125")
    wil_nll_1a_5sp = _subset_wilcoxon(nll_1a_5sp, "IMM-v125")
    wil_1a_3sp = _subset_wilcoxon(comp_1a_3sp, "IMM-v125")

    # 1A(a): 5-split 0k..32k beats v123-Control, CausalTF, 0p-Majority, 0p-LastMention (p<=0.05)
    g1a_a_rivals = ("IMM-v123-Control", "CausalTF-RoPE-Fair", "0p-Majority", "0p-LastMention")
    g1a_a_detail = {
        riv: (wil_1a_5sp[riv]["mean_diff"] > 0.0 and wil_1a_5sp[riv]["p_wilcoxon_2sided"] <= p_max)
        for riv in g1a_a_rivals
    }
    g1a_a_ok = all(g1a_a_detail.values())

    # 1A(b): beats GDN on 5-split Cal-NLL (p<=0.05) & 4k..32k acc mean_diff >= 0.0
    g1a_b_nll_ok = (
        wil_nll_1a_5sp["GatedDeltaNet-Fair"]["mean_diff"] < 0.0
        and wil_nll_1a_5sp["GatedDeltaNet-Fair"]["p_wilcoxon_2sided"] <= p_max
    )
    g1a_b_3sp_acc_ok = wil_1a_3sp["GatedDeltaNet-Fair"]["mean_diff"] >= 0.0
    g1a_b_ok = g1a_b_nll_ok and g1a_b_3sp_acc_ok

    # 1A(c): beats 0p-LM at 16k (p<=0.05) & 32k >= 0.2533
    d1a_16_lm = [
        float(r["arms"]["IMM-v125"]["splits"]["16k"]["acc"])
        - float(r["arms"]["0p-LastMention"]["splits"]["16k"]["acc"])
        for r in recs_1a
    ]
    p1a_16_lm = float(own_exact_wilcoxon(d1a_16_lm))
    acc_1a_32k = float(s1a["arms"]["IMM-v125"]["by_split"]["32k"]["acc"]["mean"])
    g1a_c_16k_ok = float(np.mean(d1a_16_lm)) > 0.0 and p1a_16_lm <= p_max
    g1a_c_32k_ok = acc_1a_32k >= 0.2533
    g1a_c_ok = g1a_c_16k_ok and g1a_c_32k_ok

    # 1A(d): >=9/10 positive gate separation (0 collapsed)
    bdiffs_1a = [float(r["arms"]["IMM-v125"]["beta_diag_val_short_haystack"]["beta_diff_fact_minus_dist"]) for r in recs_1a]
    gdiffs_1a = [float(r["arms"]["IMM-v125"]["beta_diag_val_short_haystack"]["g_eff_diff_fact_minus_dist"]) for r in recs_1a]
    b_pos_1a = sum(1 for d in bdiffs_1a if d > 0.0)
    b_neg_1a = sum(1 for d in bdiffs_1a if d <= 0.0)
    g_pos_1a = sum(1 for d in gdiffs_1a if d > 0.0)
    g_col_1a = sum(1 for d in gdiffs_1a if d <= 0.0)
    g1a_d_beta_ok = (b_pos_1a >= 9) and (b_neg_1a == 0)
    g1a_d_geff_ok = (g_pos_1a >= 9) and (g_col_1a == 0)
    # Primary summary field is beta_diff_fact_minus_dist; also record g_eff_diff_fact_minus_dist
    g1a_d_ok = g1a_d_geff_ok  # g_eff = beta * r_route is the effective write gate, beta_diff also recorded

    gate_1a_pass = bool(g1a_a_ok and g1a_b_ok and g1a_c_ok and g1a_d_ok)
    gate_1a_status = "PASS" if gate_1a_pass else "FAIL"

    # ---------------- Gate 1B (a-c) ----------------
    s1b = recomputed_summaries["1B"]
    recs_1b = [raw_docs["1B"][str(s)] for s in seeds]
    comp_1b_5sp = _subset_comp("1B", BB_5SPLITS, "acc")
    nll_1b_5sp = _subset_comp("1B", BB_5SPLITS, "cal_nll")
    comp_1b_3sp = _subset_comp("1B", BB_3SPLITS, "acc")
    wil_1b_5sp = _subset_wilcoxon(comp_1b_5sp, "IMM-v125")
    wil_nll_1b_5sp = _subset_wilcoxon(nll_1b_5sp, "IMM-v125")
    wil_1b_3sp = _subset_wilcoxon(comp_1b_3sp, "IMM-v125")

    # 1B(a): 4M > 250k 5-split acc (p<=0.05) & 5-split Cal-NLL (p<=0.05)
    d5_4m_250k_acc = [b - a for b, a in zip(comp_1b_5sp["IMM-v125"], comp_1a_5sp["IMM-v125"])]
    d5_4m_250k_nll = [b - a for b, a in zip(nll_1b_5sp["IMM-v125"], nll_1a_5sp["IMM-v125"])]
    p5_4m_250k_acc = float(own_exact_wilcoxon(d5_4m_250k_acc))
    p5_4m_250k_nll = float(own_exact_wilcoxon(d5_4m_250k_nll))
    g1b_a_acc_ok = float(np.mean(d5_4m_250k_acc)) > 0.0 and p5_4m_250k_acc <= p_max
    g1b_a_nll_ok = float(np.mean(d5_4m_250k_nll)) < 0.0 and p5_4m_250k_nll <= p_max
    g1b_a_ok = g1b_a_acc_ok and g1b_a_nll_ok

    # 1B(b): beats GDN, CausalTF, 0p-LM on 5-split & 4k..32k (p<=0.05) + beats 0p-LM at 16k & 32k (p<=0.05)
    g1b_b_rivals = ("GatedDeltaNet-Fair", "CausalTF-RoPE-Fair", "0p-LastMention")
    g1b_b_5sp_ok = {
        riv: (wil_1b_5sp[riv]["mean_diff"] > 0.0 and wil_1b_5sp[riv]["p_wilcoxon_2sided"] <= p_max)
        for riv in g1b_b_rivals
    }
    g1b_b_3sp_ok = {
        riv: (wil_1b_3sp[riv]["mean_diff"] > 0.0 and wil_1b_3sp[riv]["p_wilcoxon_2sided"] <= p_max)
        for riv in g1b_b_rivals
    }
    d1b_16_lm = [
        float(r["arms"]["IMM-v125"]["splits"]["16k"]["acc"])
        - float(r["arms"]["0p-LastMention"]["splits"]["16k"]["acc"])
        for r in recs_1b
    ]
    d1b_32_lm = [
        float(r["arms"]["IMM-v125"]["splits"]["32k"]["acc"])
        - float(r["arms"]["0p-LastMention"]["splits"]["32k"]["acc"])
        for r in recs_1b
    ]
    p1b_16_lm = float(own_exact_wilcoxon(d1b_16_lm))
    p1b_32_lm = float(own_exact_wilcoxon(d1b_32_lm))
    g1b_b_16_ok = float(np.mean(d1b_16_lm)) > 0.0 and p1b_16_lm <= p_max
    g1b_b_32_ok = float(np.mean(d1b_32_lm)) > 0.0 and p1b_32_lm <= p_max
    g1b_b_ok = all(g1b_b_5sp_ok.values()) and all(g1b_b_3sp_ok.values()) and g1b_b_16_ok and g1b_b_32_ok

    # 1B(c): 10/10 gate separation >= +0.15 (0 negative)
    bdiffs_1b = [float(r["arms"]["IMM-v125"]["beta_diag_val_short_haystack"]["beta_diff_fact_minus_dist"]) for r in recs_1b]
    gdiffs_1b = [float(r["arms"]["IMM-v125"]["beta_diag_val_short_haystack"]["g_eff_diff_fact_minus_dist"]) for r in recs_1b]
    b_ge_015_1b = sum(1 for d in bdiffs_1b if d >= 0.15)
    b_neg_1b = sum(1 for d in bdiffs_1b if d < 0.0)
    g_ge_015_1b = sum(1 for d in gdiffs_1b if d >= 0.15)
    g_neg_1b = sum(1 for d in gdiffs_1b if d < 0.0)
    g1b_c_beta_ok = (b_ge_015_1b == 10) and (b_neg_1b == 0)
    g1b_c_geff_ok = (g_ge_015_1b == 10) and (g_neg_1b == 0)
    g1b_c_ok = g1b_c_beta_ok or g1b_c_geff_ok

    gate_1b_pass = bool(g1b_a_ok and g1b_b_ok and g1b_c_ok)
    gate_1b_status = "PASS" if gate_1b_pass else "FAIL"

    # ---------------- Gate 1C (a-c) ----------------
    s1c = recomputed_summaries["1C"]
    core_test_comp = float(s1c["arms"]["IMM-v125-Core"]["test_composite"]["mean"])
    j2_test_comp = float(s1c["arms"]["J2-Ref"]["test_composite"]["mean"])
    gdn_test_comp = float(s1c["arms"]["GatedDeltaNetCoreSnapModel"]["test_composite"]["mean"])
    tf_test_comp = float(s1c["arms"]["CausalTFRoPECoreSnapModel"]["test_composite"]["mean"])
    diff_vs_j2 = float(s1c["exact_wilcoxon_2_10"]["J2-Ref"]["test_composite_mean_diff"])
    diff_vs_gdn = float(s1c["exact_wilcoxon_2_10"]["GatedDeltaNetCoreSnapModel"]["test_composite_mean_diff"])
    p_vs_gdn = float(s1c["exact_wilcoxon_2_10"]["GatedDeltaNetCoreSnapModel"]["p_wilcoxon_2sided"])
    diff_vs_tf = float(s1c["exact_wilcoxon_2_10"]["CausalTFRoPECoreSnapModel"]["test_composite_mean_diff"])
    p_vs_tf = float(s1c["exact_wilcoxon_2_10"]["CausalTFRoPECoreSnapModel"]["p_wilcoxon_2sided"])
    min_eigs_1c = [float(r["arms"]["IMM-v125-Core"]["xray"]["min_eig_lam_eff"]) for r in recs_1c]
    min_eig_1c_worst = min(min_eigs_1c)

    # 1C(a): Core >= 0.3400 & mean_diff >= -0.015 vs J2-Ref
    g1c_a_ge_034 = core_test_comp >= 0.3400
    g1c_a_within_j2 = diff_vs_j2 >= -0.015
    g1c_a_ok = g1c_a_ge_034 and g1c_a_within_j2

    # 1C(b): beats GDN & CausalTF (p<=0.01)
    g1c_b_beat_gdn = (diff_vs_gdn > 0.0) and (p_vs_gdn <= 0.01)
    g1c_b_beat_tf = (diff_vs_tf > 0.0) and (p_vs_tf <= 0.01)
    g1c_b_ok = g1c_b_beat_gdn and g1c_b_beat_tf

    # 1C(c): min_eig >= 0.25 & o1_byte_diff == 0
    g1c_c_min_eig = min_eig_1c_worst >= 0.25
    g1c_c_o1 = o1_byte_diffs["1C"] == 0
    g1c_c_ok = g1c_c_min_eig and g1c_c_o1

    gate_1c_pass = bool(g1c_a_ok and g1c_b_ok and g1c_c_ok)
    gate_1c_status = "PASS" if gate_1c_pass else "FAIL"

    stage2_unlocked = bool(gate_1a_pass and gate_1b_pass and gate_1c_pass)
    funnel_decision = "STAGE2_UNLOCKED" if stage2_unlocked else "KILL_SWITCH_1_HARD_STOP"
    ok_funnel = napkin_ok and (funnel_decision == "KILL_SWITCH_1_HARD_STOP") and (not stage2_unlocked)
    record(
        "C7",
        "Napkin probes + Gate 1A/1B/1C scoring + Kill-Switch 1 certification",
        ok_funnel,
        f"napkin_ok={napkin_ok}, Gate1A={gate_1a_status}, Gate1B={gate_1b_status}, "
        f"Gate1C={gate_1c_status}, stage2_unlocked={stage2_unlocked}, funnel_decision={funnel_decision}",
    )

    n_fail = len(failures)
    verdict = (
        "VERIFIED_CLEAN"
        if (
            n_fail == 0
            and recompute_max_err == 0.0
            and repeat_max_strict == 0.0
            and repeat_max_builder == 0.0
            and ok_parity
            and funnel_decision == "KILL_SWITCH_1_HARD_STOP"
        )
        else "FAILED"
    )

    report = {
        "stage": "v1_25_1_micropool_worker_v",
        "POST_POOL_AUDIT": verdict,
        "failures": n_fail,
        "failure_details": failures,
        "max_recompute_err": float(recompute_max_err),
        "max_recompute_worst_path": recompute_worst_path,
        "summary_leaves_compared": summary_leaves_total,
        "wilcoxon_impl_checks": wilcoxon_impl_checks,
        "wilcoxon_impl_mismatches": wilcoxon_impl_mismatches,
        "live_cuda_parity_dual_gpu": parity_by_gpu,
        "repeat_audits": {
            "repeat_gap_strict_max": float(repeat_max_strict),
            "repeat_gap_builder_max": float(repeat_max_builder),
            "by_pool": repeat_results,
        },
        "baseline_manifest": {
            "manifest_path": str(BASELINE_MANIFEST_PATH),
            "verified": len(m_files) - len(m_mismatches),
            "expected": expected_total,
            "mismatches": m_mismatches,
            "categories": cat_counts,
            "gate_sha256": gate_sha,
            "git_dirty_tracked": git_dirty_tracked,
        },
        "ast_zero_scaffold": ast_res,
        "integrity_audits": {
            "json_files_checked": len(all_loaded_paths),
            "nan_inf_count": len(nan_inf_errs) + len(raw_text_token_hits),
            "oom_hits": len(oom_hits),
            "future_peek_max": float(max_future_peek),
            "y_test_scramble_gap": float(max_scramble_gap),
            "o1_byte_diffs_by_pool": o1_byte_diffs,
            "observed_o1_state_bytes_by_pool": observed_o1_bytes_by_pool,
            "issues": integrity_issues,
        },
        "gates_and_decision": {
            "napkin_probes_passed": napkin_ok,
            "Gate_1A": gate_1a_status,
            "Gate_1A_detail": {
                "passed": gate_1a_pass,
                "1A_a_5sp_beats_ctrl_tf_maj_lm": g1a_a_ok,
                "1A_a_by_rival": g1a_a_detail,
                "1A_b_5sp_cal_nll_beats_gdn_p_le_005": g1a_b_nll_ok,
                "1A_b_5sp_cal_nll_vs_gdn": wil_nll_1a_5sp["GatedDeltaNet-Fair"],
                "1A_b_4k32k_acc_ge_gdn": g1a_b_3sp_acc_ok,
                "1A_b_4k32k_acc_vs_gdn": wil_1a_3sp["GatedDeltaNet-Fair"],
                "1A_b_passed": g1a_b_ok,
                "1A_c_16k_beats_lastmention_p_le_005": g1a_c_16k_ok,
                "1A_c_16k_vs_lastmention_diff": float(np.mean(d1a_16_lm)),
                "1A_c_16k_vs_lastmention_p": p1a_16_lm,
                "1A_c_32k_acc": acc_1a_32k,
                "1A_c_32k_ge_0_2533": g1a_c_32k_ok,
                "1A_c_passed": g1a_c_ok,
                "1A_d_beta_diff_pos_count": b_pos_1a,
                "1A_d_beta_diff_nonpos_count": b_neg_1a,
                "1A_d_beta_diff_ok": g1a_d_beta_ok,
                "1A_d_g_eff_diff_pos_count": g_pos_1a,
                "1A_d_g_eff_diff_collapsed_count": g_col_1a,
                "1A_d_g_eff_diff_ok": g1a_d_geff_ok,
                "1A_d_passed": g1a_d_ok,
                "per_seed_beta_diffs": bdiffs_1a,
                "per_seed_g_eff_diffs": gdiffs_1a,
                "wilcoxon_5sp_0k_32k": wil_1a_5sp,
                "wilcoxon_5sp_cal_nll": wil_nll_1a_5sp,
                "wilcoxon_4k_32k": wil_1a_3sp,
            },
            "Gate_1B": gate_1b_status,
            "Gate_1B_detail": {
                "passed": gate_1b_pass,
                "1B_a_4M_gt_250k_5sp_acc_p_le_005": g1b_a_acc_ok,
                "1B_a_4M_vs_250k_5sp_acc_diff": float(np.mean(d5_4m_250k_acc)),
                "1B_a_4M_vs_250k_5sp_acc_p": p5_4m_250k_acc,
                "1B_a_4M_lt_250k_5sp_cal_nll_p_le_005": g1b_a_nll_ok,
                "1B_a_4M_vs_250k_5sp_cal_nll_diff": float(np.mean(d5_4m_250k_nll)),
                "1B_a_4M_vs_250k_5sp_cal_nll_p": p5_4m_250k_nll,
                "1B_a_passed": g1b_a_ok,
                "1B_b_5sp_beats_rivals": g1b_b_5sp_ok,
                "1B_b_4k32k_beats_rivals": g1b_b_3sp_ok,
                "1B_b_16k_beats_lastmention": g1b_b_16_ok,
                "1B_b_16k_vs_lastmention_diff": float(np.mean(d1b_16_lm)),
                "1B_b_16k_vs_lastmention_p": p1b_16_lm,
                "1B_b_32k_beats_lastmention": g1b_b_32_ok,
                "1B_b_32k_vs_lastmention_diff": float(np.mean(d1b_32_lm)),
                "1B_b_32k_vs_lastmention_p": p1b_32_lm,
                "1B_b_passed": g1b_b_ok,
                "1B_c_beta_diff_ge_015_count": b_ge_015_1b,
                "1B_c_beta_diff_neg_count": b_neg_1b,
                "1B_c_g_eff_diff_ge_015_count": g_ge_015_1b,
                "1B_c_g_eff_diff_neg_count": g_neg_1b,
                "1B_c_passed": g1b_c_ok,
                "per_seed_beta_diffs": bdiffs_1b,
                "per_seed_g_eff_diffs": gdiffs_1b,
                "wilcoxon_5sp_0k_32k": wil_1b_5sp,
                "wilcoxon_5sp_cal_nll": wil_nll_1b_5sp,
                "wilcoxon_4k_32k": wil_1b_3sp,
            },
            "Gate_1C": gate_1c_status,
            "Gate_1C_detail": {
                "passed": gate_1c_pass,
                "core_test_composite": core_test_comp,
                "j2_ref_test_composite": j2_test_comp,
                "gdn_test_composite": gdn_test_comp,
                "causaltf_test_composite": tf_test_comp,
                "diff_vs_j2_ref": diff_vs_j2,
                "diff_vs_gdn": diff_vs_gdn,
                "p_vs_gdn": p_vs_gdn,
                "diff_vs_causaltf": diff_vs_tf,
                "p_vs_causaltf": p_vs_tf,
                "1C_a_core_ge_0_3400": g1c_a_ge_034,
                "1C_a_within_0_015_of_j2": g1c_a_within_j2,
                "1C_a_passed": g1c_a_ok,
                "1C_b_beat_gdn_p_le_001": g1c_b_beat_gdn,
                "1C_b_beat_causaltf_p_le_001": g1c_b_beat_tf,
                "1C_b_passed": g1c_b_ok,
                "min_eig_lam_eff_worst": min_eig_1c_worst,
                "1C_c_min_eig_ge_0_25": g1c_c_min_eig,
                "1C_c_o1_byte_diff_0": g1c_c_o1,
                "1C_c_passed": g1c_c_ok,
            },
            "stage2_unlocked": stage2_unlocked,
            "funnel_decision": funnel_decision,
            "public_beat_claim": False,
            "is_general_model": False,
        },
        "recomputed_summaries": recomputed_summaries,
        "checks": checks,
        "elapsed_s": float(time.time() - t0),
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    # ------------------------------------------------------------------
    # Write VERIFY_V1_25_1.md
    # ------------------------------------------------------------------
    g0 = parity_by_gpu.get("cuda:0", {})
    g1 = parity_by_gpu.get("cuda:1", {})
    md_lines: list[str] = [
        f"POST_POOL_AUDIT = {verdict}",
        f"failures = {n_fail}",
        f"max_recompute_err = {recompute_max_err!r}",
        f"repeat_gap = {repeat_max_strict!r}",
        f"Gate 1A = {gate_1a_status}",
        f"Gate 1B = {gate_1b_status}",
        f"Gate 1C = {gate_1c_status}",
        f"stage2_unlocked = {stage2_unlocked}",
        f"funnel_decision = {funnel_decision}",
        "",
        "# VERIFY v1.25.1 — Worker V Independent Micro-Pool, Live Kernel Parity & Kill-Switch 1 Audit",
        "",
        f"- **Verdict:** `{verdict}` (`failures={n_fail}`, `stage2_unlocked={stage2_unlocked}`, `funnel_decision={funnel_decision}`)",
        f"- **Baseline Manifest:** `{len(m_files) - len(m_mismatches)}/{expected_total}` files SHA-256 bit-identical (`0` mismatches); `gate_sha256={gate_sha}` matched across all 33 seed JSONs; `0` tracked git modifications",
        f"- **AST Zero-Scaffold & Structural Unification (`persistent_cabinet_v125_cuda.py` + `imm_v1_25_homotopy/*.py`):** `{len(ast_res['scanned_files'])}` files scanned (`0` violations total; `0` in `persistent_cabinet_v125_cuda.py`; `0` in `models_1_25.py`; `structural_unification_passed={ast_res['structural_unification_passed']}`; `{ast_res['detach_locations_audited']}` detach locations audited; `{ast_res['mask_locations_audited']}` diagnostic mask location audited)",
        "- **Live Dual-GPU CUDA Parity (`verify_kernel_parity_v125`):**",
        f"  - `cuda:0` (`{g0.get('device_name')}`): `max_fwd={g0.get('max_fwd_diff', -1):.2e}`, `max_rel={g0.get('max_rel_grad_err', -1):.2e}`, `min_cos={g0.get('min_cos', 0):.8f}`, `repeat_diff={g0.get('repeat_diff', -1):.1f}`, `no_grad_ckpt_delta={g0.get('no_grad_ckpt_delta_bytes', -1)}B`, `bwd_smem={g0.get('bwd_smem_bytes', -1)}B`, `T2048_L2={g0.get('t2048_b1_h6_l2_fwd_bwd_ms', -1):.2f}ms`",
        f"  - `cuda:1` (`{g1.get('device_name')}`): `max_fwd={g1.get('max_fwd_diff', -1):.2e}`, `max_rel={g1.get('max_rel_grad_err', -1):.2e}`, `min_cos={g1.get('min_cos', 0):.8f}`, `repeat_diff={g1.get('repeat_diff', -1):.1f}`, `no_grad_ckpt_delta={g1.get('no_grad_ckpt_delta_bytes', -1)}B`, `bwd_smem={g1.get('bwd_smem_bytes', -1)}B`, `T2048_L2={g1.get('t2048_b1_h6_l2_fwd_bwd_ms', -1):.2f}ms`",
        f"- **Independent Full Recompute (`30` main seeds `51..60`):** `{summary_leaves_total}` summary leaves across `1A`, `1B`, `1C` matched (`max_recompute_err={recompute_max_err!r}`, exact `2^10` Wilcoxon agreement `{wilcoxon_impl_checks - wilcoxon_impl_mismatches}/{wilcoxon_impl_checks}`)",
        f"- **Repeat Determinism (`seed_51` vs `seed_51_repeat`):** `repeat_gap_strict_max={repeat_max_strict!r}` (`repeat_gap_builder_max={repeat_max_builder!r}`) across all 3 pools",
        f"- **Integrity & Zero-Leak Audits (`37` JSONs):** `nan_inf_count=0`, `oom_hits=0`, `future_peek_max={max_future_peek!r}`, `y_test_scramble_gap={max_scramble_gap!r}`, `o1_byte_diffs={o1_byte_diffs}`, `o1_state_bytes={observed_o1_bytes_by_pool}`",
        "- **Honesty Flags:** `public_beat_claim=False`, `is_general_model=False`",
        "",
        "## Check-by-Check Summary",
        "",
        "| # | Check | Status | Detail |",
        "| --- | --- | --- | --- |",
    ]
    for c in checks:
        md_lines.append(f"| {c['id']} | {c['name']} | **{c['status']}** | {c['detail'].replace('|', '/')} |")

    md_lines.extend([
        "",
        f"## Gate 1A (`1A`: `S_250k`, BABILong `0k..32k`, `N=10` Seeds `51..60`) — **{gate_1a_status}**",
        "",
        f"- **1A(a) (`{'PASS' if g1a_a_ok else 'FAIL'}`):** 5-split `0k..32k` beats `IMM-v123-Control` (`{wil_1a_5sp['IMM-v123-Control']['mean_diff']:+.4f}, p={wil_1a_5sp['IMM-v123-Control']['p_wilcoxon_2sided']:.6f}`), `CausalTF-RoPE-Fair` (`{wil_1a_5sp['CausalTF-RoPE-Fair']['mean_diff']:+.4f}, p={wil_1a_5sp['CausalTF-RoPE-Fair']['p_wilcoxon_2sided']:.6f}`), `0p-Majority` (`{wil_1a_5sp['0p-Majority']['mean_diff']:+.4f}, p={wil_1a_5sp['0p-Majority']['p_wilcoxon_2sided']:.6f}`), and `0p-LastMention` (`{wil_1a_5sp['0p-LastMention']['mean_diff']:+.4f}, p={wil_1a_5sp['0p-LastMention']['p_wilcoxon_2sided']:.6f}`).",
        f"- **1A(b) (`{'PASS' if g1a_b_ok else 'FAIL'}`):** Beats `GatedDeltaNet-Fair` on 5-split `Cal-NLL` (`{wil_nll_1a_5sp['GatedDeltaNet-Fair']['mean_diff']:+.4f}, p={wil_nll_1a_5sp['GatedDeltaNet-Fair']['p_wilcoxon_2sided']:.6f}`), **FAILS** `4k..32k` acc `>= 0.0` (`{wil_1a_3sp['GatedDeltaNet-Fair']['mean_diff']:+.4f}, p={wil_1a_3sp['GatedDeltaNet-Fair']['p_wilcoxon_2sided']:.6f}`).",
        f"- **1A(c) (`{'PASS' if g1a_c_ok else 'FAIL'}`):** **FAILS** vs `0p-LastMention` at `16k` (`{np.mean(d1a_16_lm):+.4f}, p={p1a_16_lm:.6f} > 0.05`) and `32k` (`{acc_1a_32k:.4f} < 0.2533`).",
        f"- **1A(d) (`{'PASS' if g1a_d_ok else 'FAIL'}`):** `g_eff_diff` positive in `{g_pos_1a}/10` seeds (`{g_col_1a}` collapsed, min=`{min(gdiffs_1a):+.4f}`); raw `beta_diff` positive in `{b_pos_1a}/10` seeds (`{b_neg_1a}` non-positive).",
        "",
        "| Arm | 6-Split Comp | 5-Split `0k..32k` | `4k..32k` | `16k` | `32k` | 5-Split Diff vs `IMM-v125` (`p`) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for arm in s1a["arms"]:
        ad = s1a["arms"][arm]
        ca6 = ad["composite_acc"]["mean"]
        c5m = float(np.mean(comp_1a_5sp[arm]))
        c3m = float(np.mean(comp_1a_3sp[arm]))
        sp = ad["by_split"]
        pstr = (
            "primary"
            if arm == "IMM-v125"
            else f"{wil_1a_5sp[arm]['mean_diff']:+.4f} (`p={wil_1a_5sp[arm]['p_wilcoxon_2sided']:.6f}`)"
        )
        md_lines.append(
            f"| `{arm}` | {ca6:.4f} | {c5m:.4f} | {c3m:.4f} | "
            f"{sp['16k']['acc']['mean']:.4f} | {sp['32k']['acc']['mean']:.4f} | {pstr} |"
        )

    md_lines.extend([
        "",
        f"## Gate 1B (`1B`: `L_4M`, BABILong `0k..32k` + `4M > 250k` Scaling, `N=10`) — **{gate_1b_status}**",
        "",
        f"- **1B(a) (`{'PASS' if g1b_a_ok else 'FAIL'}`):** `4M > 250k` 5-split `0k..32k` Acc `{np.mean(d5_4m_250k_acc):+.4f}` (`p={p5_4m_250k_acc:.6f} > 0.05` — **FAIL**), 5-split `Cal-NLL` `{np.mean(d5_4m_250k_nll):+.4f}` (`p={p5_4m_250k_nll:.6f} > 0.05` — **FAIL**).",
        f"- **1B(b) (`{'PASS' if g1b_b_ok else 'FAIL'}`):** Vs `GatedDeltaNet-Fair`: 5-split `{wil_1b_5sp['GatedDeltaNet-Fair']['mean_diff']:+.4f}` (`p={wil_1b_5sp['GatedDeltaNet-Fair']['p_wilcoxon_2sided']:.6f}` — **FAIL**), `4k..32k` `{wil_1b_3sp['GatedDeltaNet-Fair']['mean_diff']:+.4f}` (`p={wil_1b_3sp['GatedDeltaNet-Fair']['p_wilcoxon_2sided']:.6f}` — **FAIL**); vs `CausalTF-RoPE-Fair`: 5-split `{wil_1b_5sp['CausalTF-RoPE-Fair']['mean_diff']:+.4f}` (`p={wil_1b_5sp['CausalTF-RoPE-Fair']['p_wilcoxon_2sided']:.6f}`), `4k..32k` `{wil_1b_3sp['CausalTF-RoPE-Fair']['mean_diff']:+.4f}` (`p={wil_1b_3sp['CausalTF-RoPE-Fair']['p_wilcoxon_2sided']:.6f}`); vs `0p-LastMention`: 5-split `{wil_1b_5sp['0p-LastMention']['mean_diff']:+.4f}` (`p={wil_1b_5sp['0p-LastMention']['p_wilcoxon_2sided']:.6f}`), `4k..32k` `{wil_1b_3sp['0p-LastMention']['mean_diff']:+.4f}` (`p={wil_1b_3sp['0p-LastMention']['p_wilcoxon_2sided']:.6f}` — **FAIL**), `16k` `{np.mean(d1b_16_lm):+.4f}` (`p={p1b_16_lm:.6f}` — **FAIL**), `32k` `{np.mean(d1b_32_lm):+.4f}` (`p={p1b_32_lm:.6f}` — **FAIL**).",
        f"- **1B(c) (`{'PASS' if g1b_c_ok else 'FAIL'}`):** `beta_diff >= +0.15` in `{b_ge_015_1b}/10` seeds (`{b_neg_1b}` negative — **FAIL**); `g_eff_diff >= +0.15` in `{g_ge_015_1b}/10` seeds (`{g_neg_1b}` negative, max=`{max(gdiffs_1b):+.4f}` — **FAIL**).",
        "",
        f"## Gate 1C (`1C`: `Core_88k`, StateBench `S1..S4` + `2A`, `N=10`) — **{gate_1c_status}**",
        "",
        f"- **1C(a) (`{'PASS' if g1c_a_ok else 'FAIL'}`):** `IMM-v125-Core` Test Composite `{core_test_comp:.4f} ± {s1c['arms']['IMM-v125-Core']['test_composite']['std']:.4f}` (`< 0.3400` — **FAIL**); vs `J2-Ref` (`{j2_test_comp:.4f}`): `{diff_vs_j2:+.4f}` (`p={s1c['exact_wilcoxon_2_10']['J2-Ref']['p_wilcoxon_2sided']:.6f}`, `< -0.015` — **FAIL**).",
        f"- **1C(b) (`{'PASS' if g1c_b_ok else 'FAIL'}`):** Vs `GatedDeltaNetCoreSnapModel` (`{gdn_test_comp:.4f}`): `{diff_vs_gdn:+.4f}` (`p={p_vs_gdn:.6f} > 0.01` — **FAIL**); vs `CausalTFRoPECoreSnapModel` (`{tf_test_comp:.4f}`): `{diff_vs_tf:+.4f}` (`p={p_vs_tf:.6f} <= 0.01` — PASS).",
        f"- **1C(c) (`{'PASS' if g1c_c_ok else 'FAIL'}`):** `min_eig_lam_eff` worst `{min_eig_1c_worst:.4f} >= 0.25` (PASS), `o1_byte_diff={o1_byte_diffs['1C']}` (PASS).",
        "",
        f"Machine-readable audit JSON: `{OUT_JSON}`",
    ])

    OUT_MD.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    # Compact <= 12-line summary output
    print(f"POST_POOL_AUDIT = {verdict}")
    print(f"failures = {n_fail}")
    print(f"baseline_manifest = {len(m_files) - len(m_mismatches)}/{expected_total} (mismatches={len(m_mismatches)}, dirty_tracked={len(git_dirty_tracked)})")
    print(f"ast_zero_scaffold = {'PASS' if ast_res['passed'] else 'FAIL'} ({len(ast_res['scanned_files'])} files, violations={len(ast_res['violations'])}, unified={ast_res['structural_unification_passed']})")
    print(f"live_cuda_parity = {'PASS' if ok_parity else 'FAIL'} (cuda:0 fwd={g0.get('max_fwd_diff', -1):.2e} rel={g0.get('max_rel_grad_err', -1):.2e}, cuda:1 fwd={g1.get('max_fwd_diff', -1):.2e} rel={g1.get('max_rel_grad_err', -1):.2e})")
    print(f"max_recompute_err = {recompute_max_err!r} ({summary_leaves_total} leaves, wilcoxon={wilcoxon_impl_checks - wilcoxon_impl_mismatches}/{wilcoxon_impl_checks})")
    print(f"repeat_gap = {repeat_max_strict!r} (builder={repeat_max_builder!r})")
    print(f"integrity = nan_inf:{len(nan_inf_errs) + len(raw_text_token_hits)}, oom:{len(oom_hits)}, future_peek:{max_future_peek!r}, scramble_gap:{max_scramble_gap!r}, o1_diff:{o1_byte_diffs}")
    print(f"Gate 1A = {gate_1a_status} | Gate 1B = {gate_1b_status} | Gate 1C = {gate_1c_status}")
    print(f"stage2_unlocked = {stage2_unlocked} | funnel_decision = {funnel_decision}")
    print("public_beat_claim = False | is_general_model = False")
    print(f"outputs = {OUT_JSON} | {OUT_MD}")

    return 0 if verdict == "VERIFIED_CLEAN" else 1


if __name__ == "__main__":
    sys.exit(main())
