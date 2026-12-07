"""Worker V (Hostile Pre-Pool Gatekeeper 1.21.1) — Independent 10-Law Auditor for IMM v1.21.

Strict Separation of Powers:
- NEVER modifies any files under imm_kernels/, imm_v1_21_snap/, frozen v1.11..v1.20 files, datasets, or .pt checkpoints.
- Writes ONLY public/data/verify_v1_21_1_prepool.json (allow_nan=False) and prints concise per-law summary.
- Enforces ALL 10 Hard Laws with zero relaxation; fails loudly (exit 1) on ANY violation.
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

import ast
import copy
import glob
import hashlib
import json
import math
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

WORKTREE_ROOT = Path("/home/mrpoink/Projects/CPA/.worktrees/v1.21-discrete-snap-and-algebra")
PKG_DIR = WORKTREE_ROOT / "python" / "imm_v1_21_snap"
SNAP_KERNEL_PATH = WORKTREE_ROOT / "python" / "imm_kernels" / "persistent_cabinet_snap_cuda.py"
GDN_KERNEL_PATH = WORKTREE_ROOT / "python" / "imm_kernels" / "gated_deltanet_autograd_cuda.py"

DATA_V120_PUB_DIR = WORKTREE_ROOT / "public" / "data" / "v1_20_bwd"
MANIFEST_DATA_PATH = DATA_V120_PUB_DIR / "dataset_manifest_sha256.json"
DISTRACTOR_MANIFEST_PATH = DATA_V120_PUB_DIR / "distractor_manifest_sha256.json"
OUT_JSON_PATH = WORKTREE_ROOT / "public" / "data" / "verify_v1_21_1_prepool.json"

V119_DATASET_DIR = Path(
    "/home/mrpoink/.gemini/antigravity/brain/4dfdd19d-fbe5-4503-9000-7d47ba03e10d/scratch/v1_19_ext_datasets"
)
V121_CKPT_DIR = Path(
    "/home/mrpoink/.gemini/antigravity/brain/4dfdd19d-fbe5-4503-9000-7d47ba03e10d/scratch/v1_21_snap_ckpts"
)
V121_RESULTS_DIR = Path(
    "/home/mrpoink/.gemini/antigravity/brain/4dfdd19d-fbe5-4503-9000-7d47ba03e10d/scratch/v1_21_snap_results"
)

CORE_CKPT_209_PATH = V121_CKPT_DIR / "core_seed_209_smoke.pt"
EXT_CKPT_209_PATH = V121_CKPT_DIR / "ext_seed_209_smoke.pt"
BASELINE_MANIFEST_PATH = V121_CKPT_DIR / "baseline_sha256_manifest.json"

CORE_SMOKE_PATH = V121_RESULTS_DIR / "core_seed_209_smoke.json"
CORE_BENCH_3060_PATH = V121_RESULTS_DIR / "core_bench_rtx3060.json"
EXT_TRAIN_SMOKE_PATH = V121_RESULTS_DIR / "ext_train_seed_209_smoke.json"
EXT_EVAL_SMOKE_PATH = V121_RESULTS_DIR / "ext_eval_seed_209_smoke.json"
KERNEL_TEST_SNAP_PATH = V121_RESULTS_DIR / "kernel_self_test_snap.json"
KERNEL_TEST_GDN_PATH = V121_RESULTS_DIR / "kernel_self_test_gdn.json"

if str(WORKTREE_ROOT / "python") not in sys.path:
    sys.path.insert(0, str(WORKTREE_ROOT / "python"))

from imm_kernels.gated_deltanet_autograd_cuda import (
    D_HEAD as GDN_D_HEAD,
    gated_deltanet_step_autograd,
    reference_gated_deltanet_step,
)
from imm_kernels.persistent_cabinet_snap_cuda import (
    D_KV,
    D_STATE,
    K_CAB,
    K_STAGES,
    MAX_M_KV,
    cabinet_bwd_smem_bytes,
    hybrid_kv_ring_snap_autograd,
    persistent_cabinet_snap_autograd,
    reference_cabinet_snap_rollout,
    reference_kv_ring_snap,
)
from imm_v1_11_1_stress.stats_utils import (
    active_non_emb_params,
    assert_model_parity,
    configure_determinism,
    set_device,
    verify_bayescal_dir_monotonicity,
)
from imm_v1_11_1_stress.worlds_stress import build_stress_suite, prepare_stress_inputs
from imm_v1_19_ext.datasets_1_19 import (
    BABILONG_TASKS,
    BABILONG_TEST_LENGTHS,
    BLOCK_SIZE,
    MAX_TRAIN_SEQ_LEN,
    PAD_ID,
    STATEBENCH_CONFIGS,
    _collect_hi_instances,
    collate_babilong_batch,
    collate_statebench_batch,
)
from imm_v1_20_bwd.datasets_1_20 import (
    build_babilong_distractor_epoch,
    collate_babilong_diagnostic_masks,
    load_v1_20_datasets,
)
from imm_v1_21_snap.aggregate_1_21 import _REPEAT_IGNORE_KEYS, _max_json_diff
from imm_v1_21_snap.ext_1_21_2 import (
    _jitter_statebench_epoch,
    _make_length_bucketed_batches,
    _make_statebench_batches,
)
from imm_v1_21_snap.models_1_21 import (
    ARMS_1_21_CORE,
    ARMS_1_21_EXT_NEURAL,
    ARMS_1_21_EXT_ZERO,
    IMMCoreSnapModel,
    IMMSnapExtModel,
    ZeroParamMajority,
    build_core_model_1_21,
    build_ext_model_1_21,
    compute_o1_state_bytes_v121,
    core_arm_cfg,
    enforce_strict_fp32,
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            blk = f.read(1 << 20)
            if not blk:
                break
            h.update(blk)
    return h.hexdigest()


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _check_all_finite(obj: Any, path: str, errs: list[str]) -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            _check_all_finite(v, f"{path}.{k}", errs)
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _check_all_finite(v, f"{path}[{i}]", errs)
    elif isinstance(obj, float) and not math.isfinite(obj):
        errs.append(f"Non-finite float at {path}: {obj}")


def _grad_metrics(ref: torch.Tensor, got: torch.Tensor) -> tuple[float, float, float, float]:
    """Return (max_abs_diff, rel_norm_err, cosine_sim, ref_norm)."""
    r = ref.detach().double().reshape(-1)
    g = got.detach().double().reshape(-1)
    diff = r - g
    max_abs = float(diff.abs().max().item()) if r.numel() else 0.0
    rn = float(r.norm().item())
    gn = float(g.norm().item())
    dn = float(diff.norm().item())
    rel_norm = dn / max(rn, 1e-6)
    if rn < 1e-12 and gn < 1e-12:
        cos = 1.0
    else:
        cos = float(F.cosine_similarity(r.unsqueeze(0), g.unsqueeze(0), dim=-1, eps=1e-12).item())
    return max_abs, rel_norm, cos, rn


def _extract_cuda_c_strings(py_path: Path) -> list[tuple[int, str]]:
    """Extract string constants containing CUDA/C++ device code from a Python module."""
    src = py_path.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=py_path.name)
    out: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            val = node.value
            if "__global__" in val or "__device__" in val or "cuLaunchKernel" in val:
                out.append((getattr(node, "lineno", 1), val))
    return out


def _make_snap_inputs(
    b: int,
    h_cab: int | None,
    t_len: int,
    dev: torch.device,
    gen: torch.Generator,
    use_u1: bool,
    use_bi: bool,
    use_beta: bool,
    use_init: bool,
    use_eta: bool,
) -> dict[str, Any]:
    unheaded = h_cab is None
    h = 1 if unheaded else h_cab
    shape_bt = (b, t_len) if unheaded else (b, h, t_len)
    shape_h = () if unheaded else (h,)

    def _r(*sz: int, scale: float = 1.0) -> torch.Tensor:
        return (scale * torch.randn(*sz, generator=gen)).to(dev).requires_grad_(True)

    v_seq = _r(*shape_bt, D_STATE, scale=0.3)
    v0_seq = _r(*shape_bt, D_STATE, scale=0.3)
    alpha = torch.sigmoid(torch.randn(*shape_bt, K_STAGES, generator=gen)).to(dev).requires_grad_(True)
    el = (-1.0 + 0.5 * torch.randn(*shape_bt, K_STAGES, generator=gen)).to(dev).requires_grad_(True)
    pa = _r(*shape_bt, K_STAGES, D_STATE, scale=0.2)
    route_st = torch.softmax(torch.randn(*shape_bt, K_CAB, generator=gen), dim=-1).to(dev).requires_grad_(True)

    valid_blk = (torch.rand(b, t_len, generator=gen) > 0.15).to(dev)
    valid_blk[:, 0] = False
    valid_blk[:, -1] = False
    if t_len > 2:
        valid_blk[:, 2] = True

    torus = _r(*shape_h, 4, 16, scale=0.4)
    rs = (0.2 * torch.randn(*shape_h, 4, D_STATE, D_STATE, generator=gen)).to(dev)
    g_roots = (rs - rs.transpose(-1, -2)).detach().requires_grad_(True)
    wq = _r(*shape_h, 16, D_STATE, scale=0.15)
    wk = _r(*shape_h, 16, K_STAGES, scale=0.15)
    wv = _r(*shape_h, D_STATE, K_STAGES, scale=0.15)
    gam = (
        torch.full((1,), 0.12, device=dev).squeeze(0)
        if unheaded
        else (0.12 + 0.03 * torch.randn(h, generator=gen)).to(dev)
    ).requires_grad_(True)
    tq = (-0.5 + 0.4 * torch.randn(*shape_h, K_STAGES, generator=gen)).to(dev).requires_grad_(True)
    eta = (0.3 * torch.randn(*shape_h, 4, generator=gen)).to(dev).requires_grad_(True) if use_eta else None

    ccb = (-0.5 + 0.2 * torch.randn(*shape_bt, K_STAGES, generator=gen)).to(dev).requires_grad_(True) if use_u1 else None
    pcb = _r(*shape_bt, K_STAGES, D_STATE, scale=0.2) if use_u1 else None
    phi = (
        (torch.diag_embed(alpha.detach().cpu()) + 0.08 * torch.randn(*shape_bt, K_STAGES, K_STAGES, generator=gen))
        .to(dev)
        .requires_grad_(True)
        if use_bi
        else None
    )
    psi = _r(*shape_bt, K_STAGES, K_STAGES, scale=0.08) if use_bi else None
    beta = torch.sigmoid(torch.randn(*shape_bt, 1, generator=gen)).to(dev).requires_grad_(True) if use_beta else None

    init_state = None
    if use_init:
        sh_b = (b,) if unheaded else (b, h)
        mu0 = _r(*sh_b, K_CAB, K_STAGES, scale=0.2)
        lm = 0.2 * torch.randn(*sh_b, K_CAB, K_STAGES, K_STAGES, generator=gen)
        lam0 = (lm @ lm.transpose(-1, -2) + 0.35 * torch.eye(K_STAGES)).to(dev).requires_grad_(True)
        gb0 = _r(*sh_b, K_CAB, K_STAGES, scale=0.1)
        vp0 = _r(*sh_b, D_STATE, scale=0.2)
        jp0 = _r(*sh_b, D_STATE, K_STAGES, scale=0.15)
        dp0 = torch.softmax(torch.randn(*sh_b, K_CAB, generator=gen), dim=-1).to(dev).requires_grad_(True)
        ll0 = (lam0[..., 0, :, :].detach().clone()).requires_grad_(True)
        st0 = (torch.rand(*sh_b, generator=gen) > 0.4).to(dev)
        init_state = (mu0, lam0, gb0, vp0, jp0, dp0, ll0, st0)

    return dict(
        v_seq=v_seq,
        v0_seq=v0_seq,
        alpha=alpha,
        erase_logit=el,
        p_anc=pa,
        route_st=route_st,
        valid_blk=valid_blk,
        torus_theta=torus,
        g_roots=g_roots,
        w_xattn_q=wq,
        w_xattn_k=wk,
        w_xattn_v=wv,
        gamma_attn=gam,
        theta_q=tq,
        eta_crys=eta,
        c_cb=ccb,
        p_cb=pcb,
        phi=phi,
        psi=psi,
        beta=beta,
        init_state=init_state,
    )


def _load_core_smoke_models(gates: dict[str, Any], dev: torch.device) -> tuple[dict[str, IMMCoreSnapModel], dict[str, Any]]:
    ck = torch.load(CORE_CKPT_209_PATH, map_location="cpu", weights_only=False)
    models: dict[str, IMMCoreSnapModel] = {}
    for arm in ARMS_1_21_CORE:
        m = build_core_model_1_21(arm, gates, dev)
        assert isinstance(m, IMMCoreSnapModel)
        m.load_state_dict({k: v.to(dev) for k, v in ck["arms"][arm].items()})
        for p in m.parameters():
            p.requires_grad_(False)
        m.eval()
        models[arm] = m
    return models, ck


def _load_ext_smoke_models(
    gates: dict[str, Any], dev: torch.device
) -> tuple[dict[str, nn.Module], dict[str, nn.Module], dict[str, Any]]:
    ck = torch.load(EXT_CKPT_209_PATH, map_location="cpu", weights_only=False)
    models_sb: dict[str, nn.Module] = {}
    models_bb: dict[str, nn.Module] = {}
    for arm in ARMS_1_21_EXT_NEURAL:
        msb = build_ext_model_1_21(arm, gates, dev, task="statebench")
        msb.load_state_dict({k: v.to(dev) for k, v in ck["models_sb"][arm].items()})
        for p in msb.parameters():
            p.requires_grad_(False)
        msb.eval()
        models_sb[arm] = msb

        mbb = build_ext_model_1_21(arm, gates, dev, task="babilong")
        mbb.load_state_dict({k: v.to(dev) for k, v in ck["models_bb"][arm].items()})
        for p in mbb.parameters():
            p.requires_grad_(False)
        mbb.eval()
        models_bb[arm] = mbb
    return models_sb, models_bb, ck


# ==============================================================================
# LAW 1: Determinism & Strict IEEE FP32
# ==============================================================================
def check_law1_determinism_and_fp32() -> dict[str, Any]:
    violations: list[str] = []
    enforce_strict_fp32()

    expected_env = {
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "VECLIB_MAXIMUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1",
        "PYTHONHASHSEED": "0",
        "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
        "TRITON_DEFAULT_FP_FUSION": "1",
    }
    env_actual = {k: os.environ.get(k) for k in expected_env}
    for k, want in expected_env.items():
        if env_actual[k] != want:
            violations.append(f"Law1 env {k}={env_actual[k]!r} != {want!r}")

    tf32_matmul = bool(torch.backends.cuda.matmul.allow_tf32)
    tf32_cudnn = bool(torch.backends.cudnn.allow_tf32)
    if tf32_matmul or tf32_cudnn:
        violations.append(f"Law1 allow_tf32 must be False (matmul={tf32_matmul}, cudnn={tf32_cudnn})")

    fast_math_hits: list[str] = []
    atomic_add_hits: list[str] = []
    for kpath in (SNAP_KERNEL_PATH, GDN_KERNEL_PATH):
        src = kpath.read_text(encoding="utf-8")
        for m in re.finditer(r"use_fast_math|fast_math|__fmul_|__fadd_|__fdividef|__expf", src):
            ln = src[: m.start()].count("\n") + 1
            fast_math_hits.append(f"{kpath.name}:{ln}:{m.group(0)}")
        for base_ln, c_src in _extract_cuda_c_strings(kpath):
            for m in re.finditer(r"\batomicAdd\b", c_src):
                ln = base_ln + c_src[: m.start()].count("\n")
                atomic_add_hits.append(f"{kpath.name}:{ln}:atomicAdd")

    if fast_math_hits:
        violations.append(f"Law1 fast-math flags/intrinsics found: {fast_math_hits}")
    if atomic_add_hits:
        violations.append(f"Law1 cross-block/device atomicAdd found: {atomic_add_hits}")

    return {
        "passed": len(violations) == 0,
        "violations": violations,
        "env": env_actual,
        "allow_tf32_matmul": tf32_matmul,
        "allow_tf32_cudnn": tf32_cudnn,
        "fast_math_hits": fast_math_hits,
        "atomic_add_hits": atomic_add_hits,
    }


# ==============================================================================
# LAW 2: Forward & Backward CUDA Parity on BOTH New Kernels
# ==============================================================================
def check_law2_kernel_parity(dev: torch.device) -> dict[str, Any]:
    violations: list[str] = []
    enforce_strict_fp32()
    g_cpu = torch.Generator(device="cpu").manual_seed(21200)

    # 2a. Shared memory budget verification (<= 32768 at C=16, n_iters=1)
    smem_checks = {
        "J2_J3_C16_n1": cabinet_bwd_smem_bytes(ckpt_stride=16, n_iters=1, use_congruent_decay=True, use_vec_riccati=True, control_mode=False),
        "J1_C16_n1": cabinet_bwd_smem_bytes(ckpt_stride=16, n_iters=1, use_congruent_decay=False, use_vec_riccati=True, control_mode=False),
        "J1_C16_n3": cabinet_bwd_smem_bytes(ckpt_stride=16, n_iters=3, use_congruent_decay=False, use_vec_riccati=True, control_mode=False),
        "J3_C8_n1": cabinet_bwd_smem_bytes(ckpt_stride=8, n_iters=1, use_congruent_decay=True, use_vec_riccati=True, control_mode=False),
        "J3_C32_n1": cabinet_bwd_smem_bytes(ckpt_stride=32, n_iters=1, use_congruent_decay=True, use_vec_riccati=True, control_mode=False),
    }
    for nm in ("J2_J3_C16_n1", "J1_C16_n1"):
        if smem_checks[nm] > 32768:
            violations.append(f"Law2 smem {nm}={smem_checks[nm]} > 32768")
    for nm, sb in smem_checks.items():
        if sb > 65536:
            violations.append(f"Law2 smem {nm}={sb} > 65536")

    # 2b. persistent_cabinet_snap_cuda: J1 (n_iters=1 & n_iters=3), J2, J3, H_cab in {1,2,4,8}, C in {8,16,32}, T=64 with valid_blk pad & init_state
    mode_specs = {
        "J1_n1": dict(use_u1_sinks=True, use_mid_xattn=True, use_vec_riccati=True, use_congruent_decay=False, use_cayley_schur=False, use_josephson_snap=False, use_bilinear_coupling=True, control_mode=False, use_beta=False, n_iters=1),
        "J1_n3": dict(use_u1_sinks=True, use_mid_xattn=True, use_vec_riccati=True, use_congruent_decay=False, use_cayley_schur=False, use_josephson_snap=False, use_bilinear_coupling=True, control_mode=False, use_beta=False, n_iters=3),
        "J2": dict(use_u1_sinks=True, use_mid_xattn=True, use_vec_riccati=True, use_congruent_decay=True, use_cayley_schur=True, use_josephson_snap=False, use_bilinear_coupling=True, control_mode=False, use_beta=True, n_iters=1),
        "J3": dict(use_u1_sinks=True, use_mid_xattn=True, use_vec_riccati=True, use_congruent_decay=True, use_cayley_schur=True, use_josephson_snap=True, use_bilinear_coupling=True, control_mode=False, use_beta=True, n_iters=1),
        "J0_ctrl": dict(use_u1_sinks=False, use_mid_xattn=False, use_vec_riccati=False, use_congruent_decay=False, use_cayley_schur=False, use_josephson_snap=False, use_bilinear_coupling=False, control_mode=True, use_beta=False, n_iters=1),
    }

    snap_cases: list[tuple[str, int | None, int, int]] = [
        ("J1_n1", 4, 64, 16),
        ("J1_n3", 2, 64, 16),
        ("J2", 4, 64, 16),
        ("J3", None, 64, 16),
        ("J0_ctrl", 2, 64, 16),
        ("J3", 1, 64, 16),
        ("J3", 2, 64, 16),
        ("J3", 4, 64, 16),
        ("J3", 8, 64, 16),
        ("J3", 4, 64, 8),
        ("J3", 4, 64, 32),
        ("J1_n1", 2, 64, 8),
        ("J1_n1", 2, 64, 32),
    ]

    snap_results: list[dict[str, Any]] = []
    for m_name, h_spec, t_len, c_st in snap_cases:
        mc = mode_specs[m_name]
        b = 2 if (h_spec is not None and h_spec >= 4) else 3
        inp = _make_snap_inputs(
            b,
            h_spec,
            t_len,
            dev,
            g_cpu,
            use_u1=mc["use_u1_sinks"],
            use_bi=mc["use_bilinear_coupling"],
            use_beta=mc["use_beta"],
            use_init=True,
            use_eta=mc["use_josephson_snap"],
        )
        kw = {k: v for k, v in mc.items() if k != "use_beta"}
        out_ref = reference_cabinet_snap_rollout(**inp, **kw)
        out_cu = persistent_cabinet_snap_autograd(**inp, **kw, ckpt_stride=c_st)
        fwd_diff = max(float((r.float() - g.float()).abs().max().item()) for r, g in zip(out_ref[:10], out_cu[:10]))
        nan_cnt = sum(int((~torch.isfinite(x)).sum().item()) for x in out_cu[:10])

        weights = [(0.2 * torch.randn(o.shape, generator=g_cpu)).to(dev) for o in out_ref[:10]]
        loss_ref = sum((o * w).sum() for o, w in zip(out_ref[:10], weights))
        loss_cu = sum((o * w).sum() for o, w in zip(out_cu[:10], weights))

        diff_inputs = [inp["v_seq"], inp["v0_seq"], inp["erase_logit"], inp["p_anc"], inp["route_st"], inp["torus_theta"], inp["g_roots"]]
        names = ["v_seq", "v0_seq", "el", "pa", "route_st", "torus", "g_roots"]
        if not mc["use_bilinear_coupling"]:
            diff_inputs.append(inp["alpha"]); names.append("alpha")
        if mc["use_u1_sinks"]:
            diff_inputs += [inp["c_cb"], inp["p_cb"]]; names += ["c_cb", "p_cb"]
        if mc["use_bilinear_coupling"]:
            diff_inputs += [inp["phi"], inp["psi"]]; names += ["phi", "psi"]
        if mc["use_beta"]:
            diff_inputs.append(inp["beta"]); names.append("beta")
        if mc["use_mid_xattn"]:
            diff_inputs += [inp["w_xattn_q"], inp["w_xattn_k"], inp["w_xattn_v"], inp["gamma_attn"]]
            names += ["wq", "wk", "wv", "gamma_attn"]
        if (mc["use_congruent_decay"] or mc["use_vec_riccati"]) and not mc["control_mode"]:
            diff_inputs.append(inp["theta_q"]); names.append("theta_q")
        if mc["use_josephson_snap"]:
            diff_inputs.append(inp["eta_crys"]); names.append("eta_crys")
        mu0, lam0, gb0, vp0, jp0, dp0, _ll0, _st0 = inp["init_state"]
        diff_inputs += [mu0, lam0, vp0, jp0, dp0]
        names += ["mu0", "lam0", "vp0", "jp0", "dp0"]
        if mc["control_mode"]:
            diff_inputs.append(gb0); names.append("gb0")

        gr_ref = torch.autograd.grad(loss_ref, diff_inputs, allow_unused=True)
        gr_cu = torch.autograd.grad(loss_cu, diff_inputs, allow_unused=True)
        worst_rel, min_cos, worst_nm = 0.0, 1.0, ""
        nz_max_dn = 0.0
        for nm, r_t, g_t in zip(names, gr_ref, gr_cu):
            if r_t is None or g_t is None:
                violations.append(f"Law2 Snap {m_name} H={h_spec} C={c_st}: None grad for {nm}")
                continue
            max_abs, rel_n, cos, rn = _grad_metrics(r_t, g_t)
            dn = float((r_t.detach().double() - g_t.detach().double()).norm().item())
            if rn < 1e-3:
                nz_max_dn = max(nz_max_dn, dn)
                if dn > 1e-6:
                    violations.append(f"Law2 Snap {m_name} H={h_spec} C={c_st} near-zero {nm}: dn={dn:.3e} > 1e-6")
            else:
                if rel_n > worst_rel:
                    worst_rel, worst_nm = rel_n, nm
                min_cos = min(min_cos, cos)

        h_lbl = "3D" if h_spec is None else f"H{h_spec}"
        row = {
            "mode": m_name,
            "H_cab": h_lbl,
            "T": t_len,
            "C": c_st,
            "fwd_diff": fwd_diff,
            "max_rel_grad_err": worst_rel,
            "worst_param": worst_nm,
            "min_cos": min_cos,
            "near_zero_max_dn": nz_max_dn,
            "nan_inf": nan_cnt,
        }
        snap_results.append(row)
        if fwd_diff > 1e-5 or worst_rel > 5e-5 or min_cos < 0.99999 or nan_cnt != 0:
            violations.append(f"Law2 Snap fail {row}")

    # 2c. hybrid_kv_ring_snap_autograd (H_cab in {1, 2, 4, 8} + 3D)
    kv_results: list[dict[str, Any]] = []
    for h_spec in (None, 1, 2, 4, 8):
        b_kv, t_kv, m_kv = 3, 64, MAX_M_KV
        sh_kv = (b_kv,) if h_spec is None else (b_kv, h_spec)
        qk = torch.randn(*sh_kv, t_kv, D_KV, generator=g_cpu).to(dev).requires_grad_(True)
        kk = torch.randn(*sh_kv, t_kv, D_KV, generator=g_cpu).to(dev).requires_grad_(True)
        vk = torch.randn(*sh_kv, t_kv, D_KV, generator=g_cpu).to(dev).requires_grad_(True)
        gk = torch.sigmoid(torch.randn(*sh_kv, t_kv, 1, generator=g_cpu)).to(dev).requires_grad_(True)
        val_kv = (torch.rand(b_kv, t_kv, generator=g_cpu) > 0.15).to(dev)
        val_kv[:, 0] = False
        val_kv[:, -1] = False
        kt0 = torch.randn(*sh_kv, m_kv, D_KV, generator=g_cpu).to(dev).requires_grad_(True)
        vt0 = torch.randn(*sh_kv, m_kv, D_KV, generator=g_cpu).to(dev).requires_grad_(True)
        f0 = (0.1 + 0.9 * torch.rand(*sh_kv, m_kv, generator=g_cpu)).to(dev).requires_grad_(True)
        p0 = torch.softmax(torch.randn(*sh_kv, m_kv, generator=g_cpu), dim=-1).to(dev).requires_grad_(True)

        outs_ref = reference_kv_ring_snap(qk, kk, vk, gk, val_kv, kt0, vt0, f0, p0)
        outs_cu = hybrid_kv_ring_snap_autograd(qk, kk, vk, gk, val_kv, kt0, vt0, f0, p0, ckpt_stride=16)
        fwd_diff = max(float((r - g).abs().max().item()) for r, g in zip(outs_ref, outs_cu))
        nan_cnt = sum(int((~torch.isfinite(x)).sum().item()) for x in outs_cu)
        ws = [(0.2 * torch.randn(o.shape, generator=g_cpu)).to(dev) for o in outs_ref]
        kv_inps = (qk, kk, vk, gk, kt0, vt0, f0, p0)
        gr_ref = torch.autograd.grad(sum((o * w).sum() for o, w in zip(outs_ref, ws)), kv_inps)
        gr_cu = torch.autograd.grad(sum((o * w).sum() for o, w in zip(outs_cu, ws)), kv_inps)
        worst_rel, min_cos = 0.0, 1.0
        for r_t, g_t in zip(gr_ref, gr_cu):
            _, rel_n, cos, rn = _grad_metrics(r_t, g_t)
            dn = float((r_t.detach().double() - g_t.detach().double()).norm().item())
            if rn < 1e-3:
                if dn > 1e-6:
                    violations.append(f"Law2 HybridKVRingSnap H={h_spec} near-zero dn={dn:.3e}")
            else:
                worst_rel = max(worst_rel, rel_n)
                min_cos = min(min_cos, cos)
        h_lbl = "3D" if h_spec is None else f"H{h_spec}"
        row = {"H_cab": h_lbl, "T": t_kv, "fwd_diff": fwd_diff, "max_rel_grad_err": worst_rel, "min_cos": min_cos, "nan_inf": nan_cnt}
        kv_results.append(row)
        if fwd_diff > 1e-5 or worst_rel > 5e-5 or min_cos < 0.99999 or nan_cnt != 0:
            violations.append(f"Law2 HybridKVRingSnap fail {row}")

    # 2d. gated_deltanet_autograd_cuda: N_HEAD in {4,8,16,24}, C in {8,16,32}, T=64 with valid_blk pad & init_state
    gdn_cases: list[tuple[int, int]] = [(nh, 16) for nh in (4, 8, 16, 24)] + [(16, 8), (16, 32)]
    gdn_results: list[dict[str, Any]] = []
    for n_head, c_st in gdn_cases:
        b, t_len = 3, 64
        q = (0.3 * torch.randn(b, t_len, n_head, GDN_D_HEAD, generator=g_cpu)).to(dev).requires_grad_(True)
        k = F.normalize(torch.randn(b, t_len, n_head, GDN_D_HEAD, generator=g_cpu), p=2, dim=-1, eps=1e-6).to(dev).requires_grad_(True)
        v = (0.3 * torch.randn(b, t_len, n_head, GDN_D_HEAD, generator=g_cpu)).to(dev).requires_grad_(True)
        alpha = torch.sigmoid(torch.randn(b, t_len, n_head, generator=g_cpu)).to(dev).requires_grad_(True)
        beta = (2.0 * torch.sigmoid(torch.randn(b, t_len, n_head, generator=g_cpu))).to(dev).requires_grad_(True)
        valid_blk = (torch.rand(b, t_len, generator=g_cpu) > 0.15).to(dev)
        valid_blk[:, 0] = False
        valid_blk[:, -1] = False
        valid_blk[:, 2] = True
        init_s = (0.2 * torch.randn(b, n_head, GDN_D_HEAD, GDN_D_HEAD, generator=g_cpu)).to(dev).requires_grad_(True)

        o_ref, s_ref = reference_gated_deltanet_step(q, k, v, alpha, beta, valid_blk, init_state=init_s)
        o_cu, s_cu = gated_deltanet_step_autograd(q, k, v, alpha, beta, valid_blk, init_state=init_s, ckpt_stride=c_st)
        fwd_diff = max(float((o_ref - o_cu).abs().max().item()), float((s_ref - s_cu).abs().max().item()))
        nan_cnt = int((~torch.isfinite(o_cu)).sum().item() + (~torch.isfinite(s_cu)).sum().item())

        wo = (0.2 * torch.randn(o_ref.shape, generator=g_cpu)).to(dev)
        ws = (0.2 * torch.randn(s_ref.shape, generator=g_cpu)).to(dev)
        inps = (q, k, v, alpha, beta, init_s)
        gr_ref = torch.autograd.grad((o_ref * wo).sum() + (s_ref * ws).sum(), inps)
        gr_cu = torch.autograd.grad((o_cu * wo).sum() + (s_cu * ws).sum(), inps)
        worst_rel, min_cos = 0.0, 1.0
        for r_t, g_t in zip(gr_ref, gr_cu):
            _, rel_n, cos, rn = _grad_metrics(r_t, g_t)
            dn = float((r_t.detach().double() - g_t.detach().double()).norm().item())
            if rn < 1e-3:
                if dn > 1e-6:
                    violations.append(f"Law2 GDN H={n_head} C={c_st} near-zero dn={dn:.3e}")
            else:
                worst_rel = max(worst_rel, rel_n)
                min_cos = min(min_cos, cos)
        row = {"N_HEAD": n_head, "T": t_len, "C": c_st, "fwd_diff": fwd_diff, "max_rel_grad_err": worst_rel, "min_cos": min_cos, "nan_inf": nan_cnt}
        gdn_results.append(row)
        if fwd_diff > 1e-5 or worst_rel > 5e-5 or min_cos < 0.99999 or nan_cnt != 0:
            violations.append(f"Law2 GDN fail {row}")

    # 2e. Also audit recorded kernel_self_test_snap.json and kernel_self_test_gdn.json
    for kname, kpath in (("snap", KERNEL_TEST_SNAP_PATH), ("gdn", KERNEL_TEST_GDN_PATH)):
        if not kpath.exists():
            violations.append(f"Law2 missing {kpath}")
            continue
        kdoc = json.loads(kpath.read_text(encoding="utf-8"))
        _check_all_finite(kdoc, f"kernel_self_test_{kname}", violations)
        for gpu_nm, g_rep in kdoc.items():
            for row in g_rep.get("cabinet_parity", g_rep.get("parity_tests", [])):
                if float(row["fwd_diff"]) > 1e-5 or float(row.get("max_rel_grad", row.get("worst_rel_grad", 1.0))) > 5e-5:
                    violations.append(f"Law2 {kname} {gpu_nm} saved parity fail: {row}")
            for row in g_rep.get("kv_ring_parity", []):
                if float(row["fwd_diff"]) > 1e-5 or float(row["max_rel_grad"]) > 5e-5:
                    violations.append(f"Law2 {kname} {gpu_nm} saved kv parity fail: {row}")

    return {
        "passed": len(violations) == 0,
        "violations": violations,
        "smem_budget": smem_checks,
        "snap_cabinet_parity": snap_results,
        "snap_kv_ring_parity": kv_results,
        "gdn_parity": gdn_results,
    }


# ==============================================================================
# LAW 3: Deterministic Bitwise Repeat & Zero no_grad Checkpoint Overhead
# ==============================================================================
def check_law3_repeat_and_nograd(dev: torch.device) -> dict[str, Any]:
    violations: list[str] = []
    enforce_strict_fp32()
    g_cpu = torch.Generator(device="cpu").manual_seed(21300)

    # 3a. Forward & backward bitwise repeat == 0.0 for Snap Cabinet (J3, B=4, H=4, T=128)
    inp_r = _make_snap_inputs(4, 4, 128, dev, g_cpu, use_u1=True, use_bi=True, use_beta=True, use_init=True, use_eta=True)
    mu0, lam0, _gb0, vp0, jp0, dp0, _ll0, _st0 = inp_r["init_state"]
    inps_r = (
        inp_r["v_seq"], inp_r["v0_seq"], inp_r["erase_logit"], inp_r["p_anc"], inp_r["route_st"],
        inp_r["torus_theta"], inp_r["g_roots"], inp_r["w_xattn_q"], inp_r["w_xattn_k"], inp_r["w_xattn_v"],
        inp_r["gamma_attn"], inp_r["theta_q"], inp_r["eta_crys"], inp_r["c_cb"], inp_r["p_cb"],
        inp_r["phi"], inp_r["psi"], inp_r["beta"], mu0, lam0, vp0, jp0, dp0,
    )
    kw_r = dict(
        use_u1_sinks=True, use_mid_xattn=True, use_vec_riccati=True, use_congruent_decay=True,
        use_cayley_schur=True, use_josephson_snap=True, use_bilinear_coupling=True, control_mode=False, n_iters=1,
    )
    o_a = persistent_cabinet_snap_autograd(**inp_r, **kw_r, ckpt_stride=16)
    o_b = persistent_cabinet_snap_autograd(**inp_r, **kw_r, ckpt_stride=16)
    snap_fwd_rep = max(float((a - b).abs().max().item()) for a, b in zip(o_a[:10], o_b[:10]))
    wl_s = (0.2 * torch.randn(o_a[0].shape, generator=g_cpu)).to(dev)
    g1_s = torch.autograd.grad((o_a[0] * wl_s).sum(), inps_r)
    g2_s = torch.autograd.grad((o_b[0] * wl_s).sum(), inps_r)
    snap_bwd_rep = max(float((ga - gb).abs().max().item()) for ga, gb in zip(g1_s, g2_s))
    if snap_fwd_rep != 0.0 or snap_bwd_rep != 0.0:
        violations.append(f"Law3 Snap repeat diff non-zero: fwd={snap_fwd_rep}, bwd={snap_bwd_rep}")

    # 3b. Forward & backward bitwise repeat == 0.0 for HybridKVRingSnap
    qk = torch.randn(4, 4, 64, D_KV, generator=g_cpu).to(dev).requires_grad_(True)
    kk = torch.randn(4, 4, 64, D_KV, generator=g_cpu).to(dev).requires_grad_(True)
    vk = torch.randn(4, 4, 64, D_KV, generator=g_cpu).to(dev).requires_grad_(True)
    gk = torch.sigmoid(torch.randn(4, 4, 64, 1, generator=g_cpu)).to(dev).requires_grad_(True)
    val_kv = (torch.rand(4, 64, generator=g_cpu) > 0.15).to(dev)
    kt0 = torch.randn(4, 4, MAX_M_KV, D_KV, generator=g_cpu).to(dev).requires_grad_(True)
    vt0 = torch.randn(4, 4, MAX_M_KV, D_KV, generator=g_cpu).to(dev).requires_grad_(True)
    f0 = (0.1 + 0.9 * torch.rand(4, 4, MAX_M_KV, generator=g_cpu)).to(dev).requires_grad_(True)
    p0 = torch.softmax(torch.randn(4, 4, MAX_M_KV, generator=g_cpu), dim=-1).to(dev).requires_grad_(True)
    kv_inps = (qk, kk, vk, gk, kt0, vt0, f0, p0)
    kv_a = hybrid_kv_ring_snap_autograd(qk, kk, vk, gk, val_kv, kt0, vt0, f0, p0, ckpt_stride=16)
    kv_b = hybrid_kv_ring_snap_autograd(qk, kk, vk, gk, val_kv, kt0, vt0, f0, p0, ckpt_stride=16)
    kv_fwd_rep = max(float((a - b).abs().max().item()) for a, b in zip(kv_a, kv_b))
    wkv = [(0.2 * torch.randn(x.shape, generator=g_cpu)).to(dev) for x in kv_a]
    g1_kv = torch.autograd.grad(sum((x * w).sum() for x, w in zip(kv_a, wkv)), kv_inps)
    g2_kv = torch.autograd.grad(sum((x * w).sum() for x, w in zip(kv_b, wkv)), kv_inps)
    kv_bwd_rep = max(float((ga - gb).abs().max().item()) for ga, gb in zip(g1_kv, g2_kv))
    if kv_fwd_rep != 0.0 or kv_bwd_rep != 0.0:
        violations.append(f"Law3 HybridKV repeat diff non-zero: fwd={kv_fwd_rep}, bwd={kv_bwd_rep}")

    # 3c. Forward & backward bitwise repeat == 0.0 for GatedDeltaNet
    qg = (0.3 * torch.randn(4, 128, 16, GDN_D_HEAD, generator=g_cpu)).to(dev).requires_grad_(True)
    kg = F.normalize(torch.randn(4, 128, 16, GDN_D_HEAD, generator=g_cpu), p=2, dim=-1, eps=1e-6).to(dev).requires_grad_(True)
    vg = (0.3 * torch.randn(4, 128, 16, GDN_D_HEAD, generator=g_cpu)).to(dev).requires_grad_(True)
    ag = torch.sigmoid(torch.randn(4, 128, 16, generator=g_cpu)).to(dev).requires_grad_(True)
    bg = (2.0 * torch.sigmoid(torch.randn(4, 128, 16, generator=g_cpu))).to(dev).requires_grad_(True)
    vbg = (torch.rand(4, 128, generator=g_cpu) > 0.1).to(dev)
    isg = (0.2 * torch.randn(4, 16, GDN_D_HEAD, GDN_D_HEAD, generator=g_cpu)).to(dev).requires_grad_(True)
    inps_g = (qg, kg, vg, ag, bg, isg)
    og1, sg1 = gated_deltanet_step_autograd(qg, kg, vg, ag, bg, vbg, init_state=isg, ckpt_stride=16)
    og2, sg2 = gated_deltanet_step_autograd(qg, kg, vg, ag, bg, vbg, init_state=isg, ckpt_stride=16)
    gdn_fwd_rep = max(float((og1 - og2).abs().max().item()), float((sg1 - sg2).abs().max().item()))
    wg_o = (0.2 * torch.randn(og1.shape, generator=g_cpu)).to(dev)
    wg_s = (0.2 * torch.randn(sg1.shape, generator=g_cpu)).to(dev)
    g1_g = torch.autograd.grad((og1 * wg_o).sum() + (sg1 * wg_s).sum(), inps_g)
    g2_g = torch.autograd.grad((og2 * wg_o).sum() + (sg2 * wg_s).sum(), inps_g)
    gdn_bwd_rep = max(float((ga - gb).abs().max().item()) for ga, gb in zip(g1_g, g2_g))
    if gdn_fwd_rep != 0.0 or gdn_bwd_rep != 0.0:
        violations.append(f"Law3 GDN repeat diff non-zero: fwd={gdn_fwd_rep}, bwd={gdn_bwd_rep}")

    del inp_r, o_a, o_b, g1_s, g2_s, kv_a, kv_b, g1_kv, g2_kv, og1, sg1, og2, sg2, g1_g, g2_g
    torch.cuda.empty_cache()

    # 3d. AST guard + live no_grad VRAM delta == 0 B (B=8, H=4, T=1024, C=8 vs C=32) for ALL 3 ops
    nograd_ast_bugs: list[str] = []
    for kpath, cls_names in (
        (SNAP_KERNEL_PATH, ("PersistentCabinetSnapAutograd", "HybridKVRingSnapAutograd")),
        (GDN_KERNEL_PATH, ("GatedDeltaNetStepAutograd",)),
    ):
        ktree = ast.parse(kpath.read_text(encoding="utf-8"), filename=kpath.name)
        for cls_nm in cls_names:
            cls_node = next(n for n in ast.walk(ktree) if isinstance(n, ast.ClassDef) and n.name == cls_nm)
            fwd_node = next(n for n in cls_node.body if isinstance(n, ast.FunctionDef) and n.name == "forward")
            fwd_src = ast.unparse(fwd_node)
            if not ("needs_input_grad" in fwd_src and "if save_ckpt:" in fwd_src and "ckpt_buf = torch.empty(1," in fwd_src):
                nograd_ast_bugs.append(f"{kpath.name}:{cls_nm}.forward missing save_ckpt/1-float placeholder guard")

    b_ng, h_ng, t_ng = 8, 4, 1024
    nograd_peaks: dict[str, int] = {}
    with torch.no_grad():
        inp_ng = _make_snap_inputs(b_ng, h_ng, t_ng, dev, g_cpu, use_u1=True, use_bi=True, use_beta=True, use_init=False, use_eta=True)
        _ = persistent_cabinet_snap_autograd(**inp_ng, **kw_r, ckpt_stride=8)
        torch.cuda.synchronize(dev)
        for c_st in (8, 32):
            torch.cuda.reset_peak_memory_stats(dev)
            base = int(torch.cuda.memory_allocated(dev))
            o = persistent_cabinet_snap_autograd(**inp_ng, **kw_r, ckpt_stride=c_st)
            torch.cuda.synchronize(dev)
            nograd_peaks[f"snap_C{c_st}"] = int(torch.cuda.max_memory_allocated(dev)) - base
            del o

        qk_ng = torch.randn(b_ng, h_ng, t_ng, D_KV, device=dev)
        kk_ng = torch.randn(b_ng, h_ng, t_ng, D_KV, device=dev)
        vk_ng = torch.randn(b_ng, h_ng, t_ng, D_KV, device=dev)
        gk_ng = torch.sigmoid(torch.randn(b_ng, h_ng, t_ng, 1, device=dev))
        vb_ng = torch.ones(b_ng, t_ng, dtype=torch.bool, device=dev)
        kt0_ng = torch.zeros(b_ng, h_ng, MAX_M_KV, D_KV, device=dev)
        vt0_ng = torch.zeros(b_ng, h_ng, MAX_M_KV, D_KV, device=dev)
        f0_ng = torch.zeros(b_ng, h_ng, MAX_M_KV, device=dev)
        p0_ng = torch.cat([torch.ones(b_ng, h_ng, 1, device=dev), torch.zeros(b_ng, h_ng, MAX_M_KV - 1, device=dev)], dim=-1)
        _ = hybrid_kv_ring_snap_autograd(qk_ng, kk_ng, vk_ng, gk_ng, vb_ng, kt0_ng, vt0_ng, f0_ng, p0_ng, ckpt_stride=8)
        torch.cuda.synchronize(dev)
        for c_st in (8, 32):
            torch.cuda.reset_peak_memory_stats(dev)
            base = int(torch.cuda.memory_allocated(dev))
            o = hybrid_kv_ring_snap_autograd(qk_ng, kk_ng, vk_ng, gk_ng, vb_ng, kt0_ng, vt0_ng, f0_ng, p0_ng, ckpt_stride=c_st)
            torch.cuda.synchronize(dev)
            nograd_peaks[f"kv_C{c_st}"] = int(torch.cuda.max_memory_allocated(dev)) - base
            del o

        qn_g = torch.randn(b_ng, t_ng, h_ng, GDN_D_HEAD, device=dev)
        kn_g = F.normalize(torch.randn(b_ng, t_ng, h_ng, GDN_D_HEAD, device=dev), p=2, dim=-1, eps=1e-6)
        vn_g = torch.randn(b_ng, t_ng, h_ng, GDN_D_HEAD, device=dev)
        an_g = torch.sigmoid(torch.randn(b_ng, t_ng, h_ng, device=dev))
        bn_g = 2.0 * torch.sigmoid(torch.randn(b_ng, t_ng, h_ng, device=dev))
        _ = gated_deltanet_step_autograd(qn_g, kn_g, vn_g, an_g, bn_g, vb_ng, ckpt_stride=8)
        torch.cuda.synchronize(dev)
        for c_st in (8, 32):
            torch.cuda.reset_peak_memory_stats(dev)
            base = int(torch.cuda.memory_allocated(dev))
            o = gated_deltanet_step_autograd(qn_g, kn_g, vn_g, an_g, bn_g, vb_ng, ckpt_stride=c_st)
            torch.cuda.synchronize(dev)
            nograd_peaks[f"gdn_C{c_st}"] = int(torch.cuda.max_memory_allocated(dev)) - base
            del o

    snap_delta = nograd_peaks["snap_C8"] - nograd_peaks["snap_C32"]
    kv_delta = nograd_peaks["kv_C8"] - nograd_peaks["kv_C32"]
    gdn_delta = nograd_peaks["gdn_C8"] - nograd_peaks["gdn_C32"]
    if nograd_ast_bugs or snap_delta != 0 or kv_delta != 0 or gdn_delta != 0:
        violations.append(
            f"Law3 no_grad VRAM delta non-zero or AST bug: snap={snap_delta}, kv={kv_delta}, gdn={gdn_delta}, ast={nograd_ast_bugs}"
        )

    torch.cuda.empty_cache()
    return {
        "passed": len(violations) == 0,
        "violations": violations,
        "repeat_diff": {
            "snap_fwd": snap_fwd_rep,
            "snap_bwd": snap_bwd_rep,
            "kv_fwd": kv_fwd_rep,
            "kv_bwd": kv_bwd_rep,
            "gdn_fwd": gdn_fwd_rep,
            "gdn_bwd": gdn_bwd_rep,
        },
        "nograd_vram_B8_H4_T1024": {
            "peaks": nograd_peaks,
            "snap_C8_minus_C32_bytes": snap_delta,
            "kv_C8_minus_C32_bytes": kv_delta,
            "gdn_C8_minus_C32_bytes": gdn_delta,
            "ast_bugs": nograd_ast_bugs,
        },
    }


# ==============================================================================
# LAW 4: End-to-End Checkpoint Logit Parity & Gradient Flow on Smoke Models
# ==============================================================================
def check_law4_smoke_ckpt_parity_and_grads(
    gates: dict[str, Any],
    ds: dict[str, Any],
    core_models: dict[str, IMMCoreSnapModel],
    ext_sb: dict[str, nn.Module],
    ext_bb: dict[str, nn.Module],
    core_ckpt: dict[str, Any],
    ext_ckpt: dict[str, Any],
    dev: torch.device,
) -> dict[str, Any]:
    violations: list[str] = []
    enforce_strict_fp32()

    # 4a. Core checkpoint CUDA vs CPU/Eager forward parity
    suite_209 = build_stress_suite(209)
    val_in_gpu = {sk: prepare_stress_inputs(suite_209[sk]["val"], dev) for sk in ("S1", "S2", "S3", "S4")}
    val_in_cpu = {sk: prepare_stress_inputs(suite_209[sk]["val"], torch.device("cpu")) for sk in ("S1", "S2", "S3", "S4")}

    core_parity: dict[str, Any] = {}
    with torch.no_grad():
        for arm in ARMS_1_21_CORE:
            m_gpu = core_models[arm]
            m_cpu = build_core_model_1_21(arm, gates, torch.device("cpu"))
            assert isinstance(m_cpu, IMMCoreSnapModel)
            m_cpu.load_state_dict({k: v.cpu() for k, v in core_ckpt["arms"][arm].items()})
            m_cpu.eval()

            x_g = val_in_gpu["S1"]["stream_tokens"][:16]
            r_g = val_in_gpu["S1"]["reset_mask"][:16]
            x_c = val_in_cpu["S1"]["stream_tokens"][:16]
            r_c = val_in_cpu["S1"]["reset_mask"][:16]

            lg_cuda = m_gpu.forward_stream(x_g, r_g, eager_reference=False)
            lg_eager_gpu = m_gpu.forward_stream(x_g, r_g, eager_reference=True)
            lg_eager_cpu = m_cpu.forward_stream(x_c, r_c, eager_reference=True)

            diff_gpu_eager = float((lg_cuda.cpu().double() - lg_eager_gpu.cpu().double()).abs().mean().item())
            diff_cpu_eager = float((lg_cuda.cpu().double() - lg_eager_cpu.double()).abs().mean().item())
            core_parity[arm] = {
                "mean_logit_diff_gpu_eager": diff_gpu_eager,
                "mean_logit_diff_cpu_eager": diff_cpu_eager,
            }
            if diff_gpu_eager > 1e-4 or diff_cpu_eager > 1e-4:
                violations.append(f"Law4 Core {arm} parity > 1e-4: gpu_eager={diff_gpu_eager}, cpu_eager={diff_cpu_eager}")
            del m_cpu

    # 4b. Ext checkpoint CUDA vs CPU/Eager forward parity
    pfx_16_gpu, chs_16_gpu, sb_y_gpu = collate_statebench_batch(ds["statebench"]["val"][:16], device=dev)
    bb_32_gpu, bb_y_gpu = collate_babilong_batch(ds["babilong"]["val"][:32], device=dev)
    pfx_16_cpu, chs_16_cpu, _ = collate_statebench_batch(ds["statebench"]["val"][:16], device="cpu")
    bb_32_cpu, _ = collate_babilong_batch(ds["babilong"]["val"][:32], device="cpu")

    ext_parity: dict[str, Any] = {}
    with torch.no_grad():
        for arm in ARMS_1_21_EXT_NEURAL:
            msb_g = ext_sb[arm]
            mbb_g = ext_bb[arm]
            msb_c = build_ext_model_1_21(arm, gates, torch.device("cpu"), task="statebench").eval()
            mbb_c = build_ext_model_1_21(arm, gates, torch.device("cpu"), task="babilong").eval()
            msb_c.load_state_dict({k: v.cpu() for k, v in ext_ckpt["models_sb"][arm].items()})
            mbb_c.load_state_dict({k: v.cpu() for k, v in ext_ckpt["models_bb"][arm].items()})

            if arm == "CausalTF-RoPE-Fair":
                lg_sb_cu = msb_g.forward_statebench(pfx_16_gpu, chs_16_gpu)
                lg_sb_ea = lg_sb_cu
                lg_sb_cp = msb_c.forward_statebench(pfx_16_cpu, chs_16_cpu)
                lg_bb_cu = mbb_g.forward_babilong(bb_32_gpu)
                lg_bb_ea = lg_bb_cu
                lg_bb_cp = mbb_c.forward_babilong(bb_32_cpu)
            else:
                lg_sb_cu = msb_g.forward_statebench(pfx_16_gpu, chs_16_gpu, eager_reference=False)
                lg_sb_ea = msb_g.forward_statebench(pfx_16_gpu, chs_16_gpu, eager_reference=True)
                lg_sb_cp = msb_c.forward_statebench(pfx_16_cpu, chs_16_cpu, eager_reference=True)
                lg_bb_cu = mbb_g.forward_babilong(bb_32_gpu, eager_reference=False)
                lg_bb_ea = mbb_g.forward_babilong(bb_32_gpu, eager_reference=True)
                lg_bb_cp = mbb_c.forward_babilong(bb_32_cpu, eager_reference=True)

            sb_ge = float((lg_sb_cu.cpu().double() - lg_sb_ea.cpu().double()).abs().mean().item())
            sb_ce = float((lg_sb_cu.cpu().double() - lg_sb_cp.double()).abs().mean().item())
            bb_ge = float((lg_bb_cu.cpu().double() - lg_bb_ea.cpu().double()).abs().mean().item())
            bb_ce = float((lg_bb_cu.cpu().double() - lg_bb_cp.double()).abs().mean().item())
            sb_acc_diff = float((lg_sb_cu.argmax(-1) == sb_y_gpu).float().mean().item() - (lg_sb_cp.to(dev).argmax(-1) == sb_y_gpu).float().mean().item())
            bb_acc_diff = float((lg_bb_cu.argmax(-1) == bb_y_gpu).float().mean().item() - (lg_bb_cp.to(dev).argmax(-1) == bb_y_gpu).float().mean().item())

            ext_parity[arm] = {
                "sb_mean_logit_diff_gpu_eager": sb_ge,
                "sb_mean_logit_diff_cpu_eager": sb_ce,
                "bb_mean_logit_diff_gpu_eager": bb_ge,
                "bb_mean_logit_diff_cpu_eager": bb_ce,
                "sb_acc_diff_vs_cpu": sb_acc_diff,
                "bb_acc_diff_vs_cpu": bb_acc_diff,
            }
            if max(sb_ge, sb_ce, bb_ge, bb_ce) > 1e-4:
                violations.append(f"Law4 Ext {arm} logit diff > 1e-4: {ext_parity[arm]}")
            del msb_c, mbb_c

    # 4c. Live gradients on theta_q, eta_crys, b_beta, w_beta, phi (phi_u/phi_v), psi (psi_u/psi_v)
    def _probe_snap_grads(model: Any, run_fwd_loss: Any, label: str) -> dict[str, Any]:
        probe_params: list[tuple[str, nn.Parameter]] = [
            ("theta_q", model.theta_q),
            ("eta_crys", model.eta_crys),
            ("b_beta", model.b_beta),
            ("w_beta", model.w_beta.weight),
            ("phi_u", model.phi_u),
            ("phi_v", model.phi_v),
            ("psi_u", model.psi_u),
            ("psi_v", model.psi_v),
        ]
        was_req = [p.requires_grad for _, p in probe_params]
        was_tr = model.training
        model.train()
        for _, p in probe_params:
            p.requires_grad_(True)
            p.grad = None
        loss = run_fwd_loss()
        loss.backward()

        rec: dict[str, Any] = {}
        for nm, p in probe_params:
            if p.grad is None or not bool(torch.isfinite(p.grad).all()):
                violations.append(f"Law4 grad {label}.{nm}: None or non-finite")
                rec[nm] = {"min_abs": 0.0, "mean_abs": 0.0}
                continue
            ga = p.grad.detach().abs()
            min_a = float(ga.min().item())
            mean_a = float(ga.mean().item())
            rec[nm] = {"min_abs": min_a, "mean_abs": mean_a}
            if nm in ("theta_q", "eta_crys", "b_beta"):
                if min_a <= 0.0:
                    violations.append(f"Law4 grad {label}.{nm}: min_abs={min_a} <= 0.0")
            else:
                if mean_a <= 0.0:
                    violations.append(f"Law4 grad {label}.{nm}: mean_abs={mean_a} <= 0.0")

        for (_, p), wr in zip(probe_params, was_req):
            p.grad = None
            p.requires_grad_(wr)
        if not was_tr:
            model.eval()
        return rec

    m_j3 = core_models["J3"]
    s1_tr = prepare_stress_inputs(suite_209["S1"]["train"], dev)
    xb_c = s1_tr["stream_tokens"][:16]
    rm_c = s1_tr["reset_mask"][:16]
    yb_c = torch.tensor(suite_209["S1"]["train"].targets[:16], dtype=torch.long, device=dev)
    em_c = torch.tensor(suite_209["S1"]["train"].eval_mask[:16], dtype=torch.bool, device=dev)
    vm_c = torch.tensor(suite_209["S1"]["train"].valid_mask[:16], dtype=torch.bool, device=dev)

    def _core_j3_loss() -> torch.Tensor:
        lg = m_j3.forward_stream(xb_c, rm_c, eager_reference=False, soft_routing=True)
        loss = F.cross_entropy(lg[em_c], yb_c[em_c]) + 0.3 * m_j3._last_aux_mse
        if m_j3._last_beta is not None:
            loss = loss + 0.005 * m_j3._last_beta.squeeze(-1)[vm_c].mean()
        return loss

    sn_sb = ext_sb["IMM-Snap-v121"]
    sn_bb = ext_bb["IMM-Snap-v121"]
    assert isinstance(sn_sb, IMMSnapExtModel) and isinstance(sn_bb, IMMSnapExtModel)

    def _ext_sb_loss() -> torch.Tensor:
        lg = sn_sb.forward_statebench(pfx_16_gpu, chs_16_gpu, eager_reference=False)
        return F.cross_entropy(lg, sb_y_gpu) + 0.3 * sn_sb._last_aux_mse + 0.005 * sn_sb._last_beta_mean

    def _ext_bb_loss() -> torch.Tensor:
        lg = sn_bb.forward_babilong(bb_32_gpu, eager_reference=False)
        return F.cross_entropy(lg, bb_y_gpu) + 0.3 * sn_bb._last_aux_mse + 0.005 * sn_bb._last_beta_mean

    grad_flows = {
        "core_J3": _probe_snap_grads(m_j3, _core_j3_loss, "core_J3"),
        "ext_IMM_Snap_SB": _probe_snap_grads(sn_sb, _ext_sb_loss, "ext_IMM_Snap_SB"),
        "ext_IMM_Snap_BB": _probe_snap_grads(sn_bb, _ext_bb_loss, "ext_IMM_Snap_BB"),
    }

    return {
        "passed": len(violations) == 0,
        "violations": violations,
        "core_ckpt_parity": core_parity,
        "ext_ckpt_parity": ext_parity,
        "live_grad_flows": grad_flows,
    }


# ==============================================================================
# LAW 5: 1.21:1 & 1.21:2 seed=209 Smoke Integrity + O(1) + Causality + Beta Audit
# ==============================================================================
def check_law5_smoke_integrity_and_audits(
    gates: dict[str, Any],
    ds: dict[str, Any],
    core_models: dict[str, IMMCoreSnapModel],
    ext_sb: dict[str, nn.Module],
    ext_bb: dict[str, nn.Module],
    core_smoke: dict[str, Any],
    core_bench: dict[str, Any],
    ext_train: dict[str, Any],
    ext_eval: dict[str, Any],
    dev: torch.device,
) -> dict[str, Any]:
    violations: list[str] = []

    # 5a. 0 NaN/Inf across all 4 JSONs
    for tag, doc in (
        ("core_seed_209_smoke", core_smoke),
        ("core_bench_rtx3060", core_bench),
        ("ext_train_seed_209_smoke", ext_train),
        ("ext_eval_seed_209_smoke", ext_eval),
    ):
        _check_all_finite(doc, tag, violations)

    # 5b. O(1) bytes == 12705 & byte_diff == 0 (JSONs + live T=64..32768)
    expected_o1 = compute_o1_state_bytes_v121()
    if expected_o1 != 12705:
        violations.append(f"Law5 compute_o1_state_bytes_v121()={expected_o1} != 12705")

    for arm in ARMS_1_21_CORE:
        oa = core_smoke["o1_byte_audits"].get(arm, {})
        o2 = core_smoke["o1_byte_audit_2a"].get(arm, {})
        if int(oa.get("byte_diff", -1)) != 0 or any(int(v) != 12705 for v in oa.get("sizes", {}).values()):
            violations.append(f"Law5 core_smoke {arm} o1_byte_audits mismatch: {oa}")
        if int(o2.get("byte_diff", -1)) != 0 or any(int(v) != 12705 for v in o2.get("o1_state_bytes_by_t", {}).values()):
            violations.append(f"Law5 core_smoke {arm} o1_byte_audit_2a mismatch: {o2}")

    expected_ext_keys = {"Ttok64", "Ttok512", "Ttok4096", "Ttok16384", "Ttok32768"}
    for arm in ("IMM-Analog-v120", "IMM-Snap-v121"):
        ev_o = ext_eval["audits"]["o1_byte_audit"].get(arm, {})
        tr_o = ext_train["audits"]["o1_byte_audit"].get(arm, {})
        if set(ev_o.get("sizes", {}).keys()) != expected_ext_keys or int(ev_o.get("byte_diff", -1)) != 0 or any(int(v) != 12705 for v in ev_o.get("sizes", {}).values()):
            violations.append(f"Law5 ext_eval {arm} o1_byte_audit mismatch: {ev_o}")
        if int(tr_o.get("byte_diff", -1)) != 0 or any(int(v) != 12705 for v in tr_o.get("sizes", {}).values()):
            violations.append(f"Law5 ext_train {arm} o1_byte_audit mismatch: {tr_o}")

    o1_live: dict[str, Any] = {}
    with torch.no_grad():
        for arm in ("IMM-Analog-v120", "IMM-Snap-v121"):
            m = ext_bb[arm]
            assert isinstance(m, IMMSnapExtModel)
            sizes: dict[str, int] = {}
            for t_tok in (64, 512, 4096, 16384, 32768):
                xb = torch.randint(4, 200, (1, t_tok), device=dev)
                st = m.encode_prefix(xb, eager_reference=False)
                tot_b = sum(int(t.numel() * t.element_size()) for t in st["cab_init"])
                for k_l in ("kv_x_prev", "kv_k_tape", "kv_v_tape", "kv_filled", "kv_ptr"):
                    tot_b += sum(int(t.numel() * t.element_size()) for t in st[k_l])
                sizes[f"Ttok{t_tok}"] = tot_b
                del xb, st
            bdiff = max(sizes.values()) - min(sizes.values())
            o1_live[arm] = {"sizes": sizes, "byte_diff": bdiff}
            if bdiff != 0 or any(v != 12705 for v in sizes.values()):
                violations.append(f"Law5 live {arm} O(1) mismatch: {sizes}")

    # 5c. JSON audits: future_peek_max == 0.0, y_test_scramble_gap == 0.0, min_eig >= 0.25, repeat_gap_cuda == 0.0, nan_inf == 0
    if float(core_smoke.get("future_peek_max", 1.0)) != 0.0 or float(core_smoke.get("y_test_scramble_gap", 1.0)) != 0.0:
        violations.append(f"Law5 core_smoke fp/scramble mismatch: {core_smoke.get('future_peek_max')}, {core_smoke.get('y_test_scramble_gap')}")
    for arm in ARMS_1_21_CORE:
        xr = core_smoke["stage_1_21_1"][arm]["xray"]
        if int(xr["nan_inf_count"]) != 0 or float(xr["min_eig_lam_eff"]) < 0.25:
            violations.append(f"Law5 core_smoke {arm} xray fail: nan={xr['nan_inf_count']} eig={xr['min_eig_lam_eff']}")

    for tag, doc in (("ext_train", ext_train), ("ext_eval", ext_eval)):
        if float(doc["audits"]["future_peek_max"]) != 0.0:
            violations.append(f"Law5 {tag} future_peek_max={doc['audits']['future_peek_max']} != 0.0")
    if float(ext_train["audits"]["y_test_scramble_gap"]) != 0.0:
        violations.append(f"Law5 ext_train y_test_scramble_gap={ext_train['audits']['y_test_scramble_gap']} != 0.0")
    ev_aud = ext_eval["audits"]
    if float(ev_aud["y_test_scramble"]["y_test_scramble_gap"]) != 0.0:
        violations.append(f"Law5 ext_eval y_test_scramble_gap != 0.0")
    if float(ev_aud["repeat_gap_cuda"]) != 0.0 or int(ev_aud["nan_inf_count"]) != 0:
        violations.append(f"Law5 ext_eval repeat_gap={ev_aud['repeat_gap_cuda']} nan={ev_aud['nan_inf_count']}")
    if float(ev_aud["min_eig_lam_eff"]) < 0.25 or float(ev_aud["min_eig_lam_eff_snap"]) < 0.25:
        violations.append(f"Law5 ext_eval min_eig < 0.25: {ev_aud['min_eig_lam_eff']}, {ev_aud['min_eig_lam_eff_snap']}")

    # 5d. Live future_peek, repeat_gap, min_eig(lam_eff), and scramble collapse
    bb_inp, _ = collate_babilong_batch(ds["babilong"]["val"][:16], device=dev)
    pfx, chs, _ = collate_statebench_batch(ds["statebench"]["val"][:16], device=dev)
    bb_cut = bb_inp.shape[1] - BLOCK_SIZE
    pfx_cut = pfx.shape[1] - BLOCK_SIZE
    bb_mut = bb_inp.clone()
    bb_mut[:, bb_cut:] = torch.randint(4, 200, (bb_inp.shape[0], BLOCK_SIZE), device=dev)
    pfx_mut = pfx.clone()
    pfx_mut[:, pfx_cut:] = torch.randint(4, 200, (pfx.shape[0], BLOCK_SIZE), device=dev)
    chs_mut = chs.clone()
    chs_mut[:, :, -BLOCK_SIZE:] = torch.randint(4, 200, (chs.shape[0], chs.shape[1], BLOCK_SIZE), device=dev)

    live_fp: dict[str, float] = {}
    live_eig: dict[str, float] = {}
    live_rep: dict[str, float] = {}
    with torch.no_grad():
        for arm in ARMS_1_21_EXT_NEURAL:
            m_bb = ext_bb[arm]
            m_sb = ext_sb[arm]
            s_bb1 = m_bb.encode_prefix(bb_inp[:, :bb_cut])
            s_bb2 = m_bb.encode_prefix(bb_mut[:, :bb_cut])
            s_sb1 = m_sb.encode_prefix(pfx[:, :pfx_cut])
            s_sb2 = m_sb.encode_prefix(pfx_mut[:, :pfx_cut])
            if arm == "CausalTF-RoPE-Fair":
                fp = max(
                    max(float((s_bb1["kv_caches"][i][0] - s_bb2["kv_caches"][i][0]).abs().max().item()) for i in range(4)),
                    max(float((s_sb1["kv_caches"][i][0] - s_sb2["kv_caches"][i][0]).abs().max().item()) for i in range(4)),
                )
            elif arm == "GatedDeltaNet-Fair":
                fp = max(
                    max(float((s_bb1["states"][i] - s_bb2["states"][i]).abs().max().item()) for i in range(4)),
                    max(float((s_sb1["states"][i] - s_sb2["states"][i]).abs().max().item()) for i in range(4)),
                )
            else:
                assert isinstance(m_bb, IMMSnapExtModel) and isinstance(m_sb, IMMSnapExtModel)
                r1 = m_bb._rollout(bb_inp, eager_reference=False, return_seq_logits=True)
                r2 = m_bb._rollout(bb_mut, eager_reference=False, return_seq_logits=True)
                fp_vh = float((r1[2]["seq_logits"][:, :-1] - r2[2]["seq_logits"][:, :-1]).abs().max().item())
                fp_bb = float((s_bb1["mu_slots"] - s_bb2["mu_slots"]).abs().max().item())
                s_p1 = m_sb.encode_prefix(pfx)
                _ = m_sb.score_choices(s_p1, chs_mut)
                s_p2 = m_sb.encode_prefix(pfx)
                fp_ch = float((s_p1["mu_slots"] - s_p2["mu_slots"]).abs().max().item())
                fp_sb = float((s_sb1["mu_slots"] - s_sb2["mu_slots"]).abs().max().item())
                fp = max(fp_bb, fp_sb, fp_vh, fp_ch)

                st_sb_full = m_sb.encode_prefix(pfx)
                st_bb_full = m_bb.encode_prefix(bb_inp)
                e_sb = float(torch.linalg.eigvalsh(0.5 * (st_sb_full["lam_slots"] + st_sb_full["lam_slots"].transpose(-1, -2))).amin().item())
                e_bb = float(torch.linalg.eigvalsh(0.5 * (st_bb_full["lam_slots"] + st_bb_full["lam_slots"].transpose(-1, -2))).amin().item())
                live_eig[arm] = min(e_sb, e_bb)
                if live_eig[arm] < 0.25:
                    violations.append(f"Law5 live {arm} min_eig={live_eig[arm]} < 0.25")
            live_fp[arm] = fp
            if fp != 0.0:
                violations.append(f"Law5 live {arm} future_peek_max={fp} != 0.0")

            lg_sb1 = m_sb.forward_statebench(pfx, chs)
            lg_sb2 = m_sb.forward_statebench(pfx, chs)
            lg_bb1 = m_bb.forward_babilong(bb_inp)
            lg_bb2 = m_bb.forward_babilong(bb_inp)
            rg = max(float((lg_sb1 - lg_sb2).abs().max().item()), float((lg_bb1 - lg_bb2).abs().max().item()))
            live_rep[arm] = rg
            if rg != 0.0:
                violations.append(f"Law5 live {arm} repeat_gap_cuda={rg} != 0.0")

        # Live scramble check on IMM-Snap-v121
        sn_sb = ext_sb["IMM-Snap-v121"]
        sn_bb = ext_bb["IMM-Snap-v121"]
        sb_t1 = ds["statebench"]["test_1x"]
        bb_t0 = ds["babilong"]["test"]["0k"]
        rng = np.random.default_rng(209 + 9999)
        sb_y_scram = rng.permutation(np.asarray([e.label for e in sb_t1], dtype=np.int64))
        bb_y_scram = rng.permutation(np.asarray([e.label for e in bb_t0], dtype=np.int64))
        sb_l1, sb_l2 = [], []
        for off in range(0, len(sb_t1), 64):
            p_b, c_b, _ = collate_statebench_batch(sb_t1[off : off + 64], device=dev)
            sb_l1.append(sn_sb.forward_statebench(p_b, c_b).cpu().numpy())
            sb_l2.append(sn_sb.forward_statebench(p_b, c_b).cpu().numpy())
        sb_lg1, sb_lg2 = np.concatenate(sb_l1, axis=0), np.concatenate(sb_l2, axis=0)
        bb_t0_inp, _ = collate_babilong_batch(bb_t0, device=dev)
        bb_lg1 = sn_bb.forward_babilong(bb_t0_inp).cpu().numpy()
        bb_lg2 = sn_bb.forward_babilong(bb_t0_inp).cpu().numpy()

    scram_gap = max(float(np.abs(sb_lg1 - sb_lg2).max()), float(np.abs(bb_lg1 - bb_lg2).max()))
    scram_acc_sb = float((sb_lg1.argmax(axis=-1) == sb_y_scram).mean())
    scram_acc_bb = float((bb_lg1.argmax(axis=-1) == bb_y_scram).mean())
    if scram_gap != 0.0 or abs(scram_acc_sb - 0.20) >= 0.08 or abs(scram_acc_bb - 1.0 / 6.0) >= 0.08:
        violations.append(f"Law5 live scramble fail: gap={scram_gap}, sb={scram_acc_sb}, bb={scram_acc_bb}")

    # Live core min_eig
    suite_209 = build_stress_suite(209)
    s1_v = prepare_stress_inputs(suite_209["S1"]["val"], dev)
    with torch.no_grad():
        for arm in ARMS_1_21_CORE:
            mc = core_models[arm]
            _ = mc.forward_stream(s1_v["stream_tokens"][:16], s1_v["reset_mask"][:16], eager_reference=False)
            ls = mc._last_lam_slots
            assert ls is not None
            ev_c = float(torch.linalg.eigvalsh(0.5 * (ls + ls.transpose(-1, -2))).amin().item())
            live_eig[f"core_{arm}"] = ev_c
            if ev_c < 0.25:
                violations.append(f"Law5 live core_{arm} min_eig={ev_c} < 0.25")

    # 5e. Beta_distractor diagnostic audit (FAIL ONLY if mean_beta_fact < 0.15 or mean_beta_distractor >= mean_beta_fact)
    bd_json = ext_eval.get("beta_diagnostic_val_short_haystack", {}).get("IMM-Snap-v121", {})
    m_bf = float(bd_json.get("mean_beta_fact", 0.0))
    m_bd = float(bd_json.get("mean_beta_distractor", 1.0))
    b_diff = float(m_bf - m_bd)

    # Compute live distractor max_beta & cross-verify mean_beta_fact / mean_beta_distractor
    dist_vals_live: list[torch.Tensor] = []
    fact_vals_live: list[torch.Tensor] = []
    with torch.no_grad():
        sn_bb_m = ext_bb["IMM-Snap-v121"]
        assert isinstance(sn_bb_m, IMMSnapExtModel)
        for off in range(0, len(ds["val_short_haystack"]), 64):
            chunk = ds["val_short_haystack"][off : off + 64]
            inp_v, _ = collate_babilong_batch(chunk, device=dev)
            stats = sn_bb_m.extract_beta_stats(inp_v)
            fm, dm = collate_babilong_diagnostic_masks(chunk, device=dev)
            fs = fm & stats["valid_blk"]
            ds_m = dm & stats["valid_blk"]
            if bool(fs.any()):
                fact_vals_live.append(stats["beta"][fs].cpu())
            if bool(ds_m.any()):
                dist_vals_live.append(stats["beta"][ds_m].cpu())
    live_bf = float(torch.cat(fact_vals_live).double().mean().item())
    d_cat = torch.cat(dist_vals_live)
    live_bd = float(d_cat.double().mean().item())
    live_bd_max = float(d_cat.amax().item())

    if abs(live_bf - m_bf) > 1e-6 or abs(live_bd - m_bd) > 1e-6:
        violations.append(f"Law5 beta_diagnostic mismatch vs ext_eval JSON: live=({live_bf},{live_bd}) vs json=({m_bf},{m_bd})")
    if m_bf < 0.15 or m_bd >= m_bf:
        violations.append(f"Law5 beta_diagnostic FAIL: mean_beta_fact={m_bf}, mean_beta_distractor={m_bd}")

    beta_audit = {
        "mean_beta_fact": m_bf,
        "mean_beta_distractor": m_bd,
        "diff": b_diff,
        "max_beta_distractor": live_bd_max,
        "overall_beta_max": float(bd_json.get("beta_max", 0.0)),
        "target_mean_le_0_10": bool(m_bd <= 0.10),
        "target_max_le_0_25": bool(live_bd_max <= 0.25),
    }

    return {
        "passed": len(violations) == 0,
        "violations": violations,
        "o1_live_bytes": o1_live,
        "live_future_peek_by_arm": live_fp,
        "live_min_eig_by_arm": live_eig,
        "live_repeat_gap_by_arm": live_rep,
        "live_scramble": {"gap": scram_gap, "acc_sb": scram_acc_sb, "acc_bb": scram_acc_bb},
        "beta_distractor_audit": beta_audit,
    }


# ==============================================================================
# LAW 6: Strict Zero-Scaffold AST & CUDA Source Law
# ==============================================================================
def check_law6_zero_scaffold_ast() -> dict[str, Any]:
    violations: list[str] = []
    targets = [SNAP_KERNEL_PATH, GDN_KERNEL_PATH] + sorted(PKG_DIR.glob("*.py"))
    scanned: list[str] = []
    detach_audit: list[str] = []

    forbidden_idents = {"tol", "logdet", "slogdet", "tr_exc", "occ_mask", "self_mask", "is_self", "s_maha", "alpha_q", "surprise", "round", "floor"}
    forbidden_attrs = {"clamp", "clamp_", "clamp_min", "clamp_min_", "clamp_max", "clamp_max_", "round", "floor", "logdet", "slogdet", "masked_fill", "masked_fill_"}

    for py_path in targets:
        scanned.append(py_path.name)
        src = py_path.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=py_path.name)

        parents: dict[ast.AST, ast.AST] = {}
        for parent in ast.walk(tree):
            for ch in ast.iter_child_nodes(parent):
                parents[ch] = parent

        def _enclosing(n: ast.AST) -> tuple[str | None, str | None, list[str]]:
            cls_nm, fn_nm = None, None
            fn_chain: list[str] = []
            cur = n
            while cur in parents:
                cur = parents[cur]
                if isinstance(cur, ast.FunctionDef):
                    if fn_nm is None:
                        fn_nm = cur.name
                    fn_chain.append(cur.name)
                elif cls_nm is None and isinstance(cur, ast.ClassDef):
                    cls_nm = cur.name
            return cls_nm, fn_nm, fn_chain

        for node in ast.walk(tree):
            ln = getattr(node, "lineno", 0)
            if isinstance(node, ast.Import):
                for a in node.names:
                    if a.name in ("re", "regex") or a.name.startswith(("re.", "regex.")):
                        violations.append(f"Law6 AST {py_path.name}:{ln}: forbidden `import {a.name}`")
            elif isinstance(node, ast.ImportFrom):
                if node.module in ("re", "regex") or (node.module or "").startswith(("re.", "regex.")):
                    violations.append(f"Law6 AST {py_path.name}:{ln}: forbidden `from {node.module} import ...`")
            elif isinstance(node, ast.Attribute):
                if node.attr in forbidden_attrs:
                    violations.append(f"Law6 AST {py_path.name}:{ln}: forbidden `.{node.attr}`")
                if node.attr in ("detach", "detach_"):
                    cls_nm, fn_nm, fn_chain = _enclosing(node)
                    call_src = ast.unparse(parents[node]) if node in parents else ""
                    recv = ast.unparse(node.value) if hasattr(node, "value") else ""
                    loc = f"{py_path.name}:{ln} ({cls_nm}.{'.'.join(reversed(fn_chain))}): `{call_src}`"
                    detach_audit.append(loc)
                    if py_path.name == "persistent_cabinet_snap_cuda.py":
                        allowed_fns = {"_real_schur_skew", "_grad_metrics", "_make_inputs", "_run_e2e_and_smem_tests"}
                        if fn_nm not in allowed_fns:
                            violations.append(f"Law6 AST {loc}: unexpected detach in snap kernel file")
                    elif py_path.name == "gated_deltanet_autograd_cuda.py":
                        allowed_fns = {"_grad_metrics", "_run_verification_suite"}
                        if fn_nm not in allowed_fns:
                            violations.append(f"Law6 AST {loc}: unexpected detach in gdn kernel file")
                    elif "mu" in recv.lower() or "lam" in recv.lower():
                        violations.append(f"Law6 AST {loc}: forbidden mu/lam detach")
                    elif py_path.name == "models_1_21.py":
                        ok_st = cls_nm == "_SnapCabinetMixin" and fn_nm == "_rollout_from_dual" and (
                            "route_probs.detach()" in call_src or "v_seq[:, 1:].detach()" in call_src
                        )
                        ok_zp = cls_nm == "ZeroParamLastMention"
                        if not (ok_st or ok_zp):
                            violations.append(f"Law6 AST {loc}: unexpected detach in models_1_21.py")
                    elif py_path.name in ("core_1_21_1.py", "ext_1_21_2.py"):
                        ok_fns = {
                            "_train_core_arm",
                            "_verify_live_grads_1_21",
                            "_eval_core_model",
                            "run_seed_1_21_core",
                            "_eval_neural_sb",
                            "_eval_neural_bb",
                            "_verify_train_audits",
                            "_train_dedicated_sb",
                            "_train_dedicated_bb",
                            "extract_beta_diagnostic",
                            "run_ext_train_seed",
                        }
                        ok_tel = (fn_nm in ok_fns) or (
                            fn_nm == "_hook" and "_verify_train_audits" in fn_chain and "args[0].detach()" in call_src
                        )
                        if not ok_tel:
                            violations.append(f"Law6 AST {loc}: unexpected detach in {py_path.name}")
                    else:
                        violations.append(f"Law6 AST {loc}: unexpected detach")
            elif isinstance(node, ast.Name):
                if node.id in forbidden_idents or node.id in ("re", "regex"):
                    violations.append(f"Law6 AST {py_path.name}:{ln}: forbidden identifier `{node.id}`")
                if "mask" in node.id.lower():
                    cls_nm, fn_nm, _ = _enclosing(node)
                    ok_pad = py_path.name == "models_1_21.py" and node.id == "pad_mask" and fn_nm in ("forward",) and cls_nm in ("ShiftInvTrunkSnap", "LocalBlockStem")
                    ok_pad_fn = py_path.name == "models_1_21.py" and node.id == "pad_mask" and fn_nm == "_encode_clauses_snap"
                    ok_reset = py_path.name in ("models_1_21.py", "core_1_21_1.py") and node.id == "reset_mask"
                    ok_diag = py_path.name == "ext_1_21_2.py" and node.id == "collate_babilong_diagnostic_masks" and fn_nm == "extract_beta_diagnostic"
                    if not (ok_pad or ok_pad_fn or ok_reset or ok_diag):
                        violations.append(f"Law6 AST {py_path.name}:{ln} ({cls_nm}.{fn_nm}): unexpected mask `{node.id}`")

            if isinstance(node, ast.keyword) and node.arg == "attn_mask":
                cls_nm, fn_nm, _ = _enclosing(node)
                if not (py_path.name == "models_1_21.py" and cls_nm == "CausalTFRoPEBlockExt"):
                    violations.append(f"Law6 AST {py_path.name}:{ln} ({cls_nm}.{fn_nm}): forbidden `attn_mask`")

    # Scan CUDA C++ source strings inside both kernel files
    cuda_pats = (
        r"\bclamp\b",
        r"\bfminf\b",
        r"\bfmaxf\b",
        r"\broundf?\b",
        r"\bfloorf?\b",
        r"\bmasked_fill\w*\b",
        r"\blogdet\b",
        r"\bslogdet\b",
        r"\bsurprise\b",
        r"\bs_maha\b",
        r"\btol\b",
    )
    for kpath in (SNAP_KERNEL_PATH, GDN_KERNEL_PATH):
        for base_ln, c_src in _extract_cuda_c_strings(kpath):
            for pat in cuda_pats:
                for m in re.finditer(pat, c_src):
                    ln_no = base_ln + c_src[: m.start()].count("\n")
                    violations.append(f"Law6 CUDA src {kpath.name}:{ln_no}: matched `{m.group(0)}`")

    return {
        "passed": len(violations) == 0,
        "violations": violations,
        "scanned_files": scanned,
        "detach_locations_audited": len(detach_audit),
        "detach_audit": detach_audit,
    }


# ==============================================================================
# LAW 7: Dataset & Distractor Integrity + <= 512 BPE Train Cap
# ==============================================================================
def check_law7_datasets_and_512_cap(
    gates: dict[str, Any],
    ds: dict[str, Any],
    ext_train: dict[str, Any],
    ext_eval: dict[str, Any],
    ext_ckpt: dict[str, Any],
) -> dict[str, Any]:
    violations: list[str] = []

    # 7a. 449/449 files in dataset_manifest_sha256.json
    pub_manifest = json.loads(MANIFEST_DATA_PATH.read_text(encoding="utf-8"))
    staged_manifest_path = V119_DATASET_DIR / "dataset_manifest_sha256.json"
    if not staged_manifest_path.exists() or _sha256_file(MANIFEST_DATA_PATH) != _sha256_file(staged_manifest_path):
        violations.append("Law7: staged dataset_manifest_sha256.json missing or mismatched")

    files_map = pub_manifest.get("files", {})
    expected_total = int(pub_manifest.get("total_files", -1))
    if expected_total != 449 or len(files_map) != 449:
        violations.append(f"Law7: expected 449 manifest files, got {expected_total}/{len(files_map)}")

    verified_files = 0
    for rel, meta in sorted(files_map.items()):
        fp = V119_DATASET_DIR / rel
        if not fp.exists() or fp.stat().st_size != int(meta["bytes"]) or _sha256_file(fp) != str(meta["sha256"]):
            violations.append(f"Law7: mismatch or missing on {rel}")
        else:
            verified_files += 1

    tok_sha = _sha256_file(V119_DATASET_DIR / "tokenizer_1_19.json")
    man_sha = _sha256_file(MANIFEST_DATA_PATH)
    for tag, val in (
        ("ds['tokenizer_sha256']", ds.get("tokenizer_sha256")),
        ("ext_ckpt['tokenizer_sha256']", ext_ckpt.get("tokenizer_sha256")),
        ("ext_train['tokenizer_sha256']", ext_train.get("tokenizer_sha256")),
        ("ext_eval['tokenizer_sha256']", ext_eval.get("tokenizer_sha256")),
    ):
        if val != tok_sha:
            violations.append(f"Law7 tokenizer_sha256 mismatch {tag}={val}")
    for tag, val in (
        ("ext_ckpt['manifest_sha256']", ext_ckpt.get("manifest_sha256")),
        ("ext_train['dataset_integrity']", ext_train.get("dataset_integrity", {}).get("manifest_sha256")),
        ("ext_eval['dataset_integrity']", ext_eval.get("dataset_integrity", {}).get("manifest_sha256")),
    ):
        if val != man_sha:
            violations.append(f"Law7 manifest_sha256 mismatch {tag}={val}")

    # 7b. PG19 distractors (2465/435, SHA-256 fe863fb8...) + 0 stride-1 32-char overlaps with ALL StateBench/BABILong val/test splits
    dist_man = json.loads(DISTRACTOR_MANIFEST_PATH.read_text(encoding="utf-8"))
    pg_path = Path(gates["pg19_distractors_path"])
    pg_sha = _sha256_file(pg_path)
    if not pg_sha.startswith("fe863fb8") or pg_sha != str(dist_man["pg19_train_distractors_sha256"]):
        violations.append(f"Law7 pg19_train_distractors SHA-256 mismatch: {pg_sha}")
    for tag, val in (
        ("ds['pg19_sha256']", ds.get("pg19_sha256")),
        ("ext_ckpt['pg19_sha256']", ext_ckpt.get("pg19_sha256")),
        ("ext_train['pg19_sha256']", ext_train.get("pg19_sha256")),
        ("ext_eval['pg19_sha256']", ext_eval.get("pg19_sha256")),
    ):
        if val != pg_sha:
            violations.append(f"Law7 pg19_sha256 mismatch {tag}={val}")

    pg_data = json.loads(pg_path.read_text(encoding="utf-8"))
    pg_train = [str(s) for s in pg_data["train_sentences"]]
    pg_val = [str(s) for s in pg_data["val_sentences"]]
    if len(pg_train) != 2465 or len(pg_val) != 435:
        violations.append(f"Law7 PG19 counts expected 2465/435, got {len(pg_train)}/{len(pg_val)}")
    if len(set(pg_train) & set(pg_val)) != 0:
        violations.append("Law7 PG19 train/val overlap non-zero")

    pg_all = pg_train + pg_val
    pg_hashes = {_sha256_bytes(s.encode("utf-8")) for s in pg_all}
    pg32: set[str] = set()
    pg_short32: set[str] = set()
    for s in pg_all:
        if len(s) < 32:
            pg_short32.add(s)
        else:
            for i in range(0, len(s) - 31):
                pg32.add(s[i : i + 32])

    sb = ds["statebench"]
    sb_splits = ("train", "val", "test_1x", "test_4x", "test_16x")
    sb_wanted: dict[tuple[str, str], str] = {}
    sb_inst: dict[str, set[str]] = {sp: set() for sp in sb_splits}
    sb_exid: dict[str, set[str]] = {sp: set() for sp in sb_splits}
    for sp in sb_splits:
        for ex in sb[sp]:
            sb_wanted[(ex.config, ex.source_example_id)] = sp
            sb_inst[sp].add(str(ex.source_instance_id))
            sb_exid[sp].add(str(ex.source_example_id))

    sb_inst_ov = 0
    sb_exid_ov = 0
    for i in range(len(sb_splits)):
        for j in range(i + 1, len(sb_splits)):
            a, b = sb_splits[i], sb_splits[j]
            sb_inst_ov += len(sb_inst[a] & sb_inst[b])
            sb_exid_ov += len(sb_exid[a] & sb_exid[b])
    hi_insts = _collect_hi_instances(V119_DATASET_DIR / "state-bench" / "data")
    hi_leak = sum(1 for ex in sb["train"] + sb["val"] if ex.source_instance_id in hi_insts)
    if sb_inst_ov or sb_exid_ov or hi_leak:
        violations.append(f"Law7 StateBench ID overlap: inst={sb_inst_ov}, exid={sb_exid_ov}, hi_leak={hi_leak}")

    sb_raw_hashes: dict[str, set[str]] = {sp: set() for sp in sb_splits}
    sb_pg32, sb_pg_sha = 0, 0
    sb_base = V119_DATASET_DIR / "state-bench" / "data"
    for cfg in STATEBENCH_CONFIGS:
        for fn in sorted(glob.glob(str(sb_base / cfg / "*.parquet"))):
            tab = pq.read_table(fn, columns=["source_example_id", "prefix", "choices"])
            for seid, pfx, ch in zip(
                tab["source_example_id"].to_pylist(),
                tab["prefix"].to_pylist(),
                tab["choices"].to_pylist(),
            ):
                sp_hit = sb_wanted.get((cfg, str(seid)))
                if sp_hit is None:
                    continue
                txt = str(pfx) + "\n" + "\n".join(str(c) for c in ch)
                h = _sha256_bytes(txt.encode("utf-8"))
                sb_raw_hashes[sp_hit].add(h)
                if h in pg_hashes:
                    sb_pg_sha += 1
                for ps in pg_short32:
                    if ps in txt:
                        sb_pg32 += 1
                for i in range(0, max(0, len(txt) - 31)):
                    if txt[i : i + 32] in pg32:
                        sb_pg32 += 1
                        break

    sb_hash_ov = 0
    for i in range(len(sb_splits)):
        for j in range(i + 1, len(sb_splits)):
            sb_hash_ov += len(sb_raw_hashes[sb_splits[i]] & sb_raw_hashes[sb_splits[j]])
    if sb_hash_ov or sb_pg32 or sb_pg_sha:
        violations.append(f"Law7 StateBench text/pg overlap: raw={sb_hash_ov}, pg32={sb_pg32}, pg_sha={sb_pg_sha}")

    # BABILong val & test_0k..32k stride-1 32-char overlap vs PG19 + token-id overlap
    tok = ds["tokenizer"]
    bb_pg32, bb_pg_sha = 0, 0
    need_per_task = int(gates["bb_train_per_task"]) + int(gates["bb_val_per_task"])
    for task in BABILONG_TASKS:
        p_tr = V119_DATASET_DIR / "babilong-train-5k-samples" / "data" / task / "0k.json"
        raw_tr = json.loads(p_tr.read_text(encoding="utf-8"))
        kept = 0
        for item in raw_tr:
            if kept >= need_per_task:
                break
            ids_raw = tok.encode(str(item["input"])).ids + [1] + tok.encode(str(item["question"])).ids
            pad_len = ((len(ids_raw) + BLOCK_SIZE - 1) // BLOCK_SIZE) * BLOCK_SIZE
            if pad_len > MAX_TRAIN_SEQ_LEN:
                continue
            kept += 1
            if kept > int(gates["bb_train_per_task"]):
                txt = str(item["input"]) + "\n" + str(item["question"])
                if _sha256_bytes(txt.encode("utf-8")) in pg_hashes:
                    bb_pg_sha += 1
                for ps in pg_short32:
                    if ps in txt:
                        bb_pg32 += 1
                for i in range(0, max(0, len(txt) - 31)):
                    if txt[i : i + 32] in pg32:
                        bb_pg32 += 1
                        break
        for lt in BABILONG_TEST_LENGTHS:
            p_te = V119_DATASET_DIR / "babilong" / "data" / task / f"{lt}.json"
            raw_te = json.loads(p_te.read_text(encoding="utf-8"))
            for item in raw_te:
                txt = str(item["input"]) + "\n" + str(item["question"])
                if _sha256_bytes(txt.encode("utf-8")) in pg_hashes:
                    bb_pg_sha += 1
                for ps in pg_short32:
                    if ps in txt:
                        bb_pg32 += 1
                for i in range(0, max(0, len(txt) - 31)):
                    if txt[i : i + 32] in pg32:
                        bb_pg32 += 1
                        break

    bb = ds["babilong"]
    tr_va_tok = {_sha256_bytes(bytes(str([t for t in ex.input_ids if t != PAD_ID]), "utf-8")) for ex in (bb["train"] + bb["val"])}
    bb_tok_ov = 0
    for lt in BABILONG_TEST_LENGTHS:
        te_tok = {_sha256_bytes(bytes(str([t for t in ex.input_ids if t != PAD_ID]), "utf-8")) for ex in bb["test"][lt]}
        bb_tok_ov += len(tr_va_tok & te_tok)
    if bb_pg32 or bb_pg_sha or bb_tok_ov:
        violations.append(f"Law7 BABILong overlap: pg32_stride1={bb_pg32}, pg_sha={bb_pg_sha}, tok_ov={bb_tok_ov}")

    # 7c. <= 512 BPE cap on ALL train epochs (BABILong distractor epochs + StateBench 0..7 phase jitter!)
    if int(gates.get("max_train_seq_len", 0)) != 512 or int(gates.get("statebench_phase_jitter_max", -1)) != 7:
        violations.append("Law7 gates max_train_seq_len != 512 or statebench_phase_jitter_max != 7")

    bb_train_max = 0
    for ep in (1, 2, 30, 60):
        ep_exs = build_babilong_distractor_epoch(
            ds, seed=209, epoch=ep, mix_prob=float(gates["distractor_mix_prob"]), max_seq_len=512
        )
        ep_rng = np.random.default_rng(209 * 100003 + ep * 7919 + 83)
        batches = _make_length_bucketed_batches(ep_exs, lambda ex: len(ex.input_ids), int(gates["batch_size"]), ep_rng)
        for ch in batches:
            inp, _ = collate_babilong_batch(ch, device="cpu")
            bb_train_max = max(bb_train_max, int(inp.shape[1]))

    sb_train_max = 0
    jit_seen: set[int] = set()
    for ep in range(1, int(gates.get("epochs", 60)) + 1):
        ep_rng = np.random.default_rng(209 * 100003 + ep * 7919 + 41)
        ep_exs = _jitter_statebench_epoch(sb["train"], ep_rng, max_seq_len=512, jitter_bound=7)
        if ep == 1:
            for orig, jit_ex in zip(sb["train"], ep_exs):
                lead = 0
                for tok_id in jit_ex.prefix_ids:
                    if tok_id == PAD_ID:
                        lead += 1
                    else:
                        break
                if len(jit_ex.prefix_ids) != len(orig.prefix_ids) or jit_ex.prefix_ids != orig.prefix_ids:
                    jit_seen.add(min(lead, 7))
        batches = _make_statebench_batches(ep_exs, batch_size=int(gates["batch_size"]), rng=ep_rng, max_seq_len=512)
        for _, ch in batches:
            p, c, _ = collate_statebench_batch(ch, device="cpu")
            sb_train_max = max(sb_train_max, int(p.shape[1]) + int(c.shape[2]))

    vsh_max = max(len(ex.input_ids) for ex in ds["val_short_haystack"])
    bb_val_max = max(len(ex.input_ids) for ex in bb["val"])
    if max(bb_train_max, sb_train_max, vsh_max, bb_val_max) > 512:
        violations.append(f"Law7 train/val seq_len > 512: bb_tr={bb_train_max}, sb_tr={sb_train_max}, vsh={vsh_max}, bb_val={bb_val_max}")

    # AST scan training functions in ext_1_21_2.py for forbidden long splits
    ext_tree = ast.parse((PKG_DIR / "ext_1_21_2.py").read_text(encoding="utf-8"), filename="ext_1_21_2.py")
    forbidden_splits = {"test_4x", "test_16x", "1k", "4k", "16k", "32k"}
    for node in ext_tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in ("_train_dedicated_sb", "_train_dedicated_bb"):
            for sub in ast.walk(node):
                if isinstance(sub, ast.Constant) and isinstance(sub.value, str) and sub.value in forbidden_splits:
                    violations.append(f"Law7 AST ext_1_21_2.py:{sub.lineno} ({node.name}): forbidden split `{sub.value}`")

    return {
        "passed": len(violations) == 0,
        "violations": violations,
        "verified_dataset_files": verified_files,
        "pg19_counts": {"train": len(pg_train), "val": len(pg_val), "sha256": pg_sha},
        "statebench_overlaps": {"inst": sb_inst_ov, "exid": sb_exid_ov, "hi_leak": hi_leak, "raw_hash": sb_hash_ov, "pg32": sb_pg32, "pg_sha": sb_pg_sha},
        "babilong_overlaps": {"tok": bb_tok_ov, "pg32": bb_pg32, "pg_sha": bb_pg_sha},
        "max_bpe_lens": {"bb_train_epochs": bb_train_max, "sb_train_60ep_jittered": sb_train_max, "val_short_haystack": vsh_max, "bb_val": bb_val_max},
    }


# ==============================================================================
# LAW 8: Active non_emb Parameter Parity + pos_emb == 0
# ==============================================================================
def check_law8_param_parity(
    gates: dict[str, Any],
    core_models: dict[str, IMMCoreSnapModel],
    ext_sb: dict[str, nn.Module],
    ext_bb: dict[str, nn.Module],
    core_smoke: dict[str, Any],
    core_bench: dict[str, Any],
    ext_train: dict[str, Any],
    dev: torch.device,
) -> dict[str, Any]:
    violations: list[str] = []
    core_band = tuple(int(x) for x in gates["core_param_band_non_emb"])
    ext_band = tuple(int(x) for x in gates["ext_param_band_non_emb"])
    min_ff = int(gates["min_d_ff"])
    min_kv = int(gates["min_d_ff_kv"])
    if core_band != (83600, 92400):
        violations.append(f"Law8 core_param_band_non_emb={core_band} != (83600, 92400)")
    if ext_band != (242500, 257500):
        violations.append(f"Law8 ext_param_band_non_emb={ext_band} != (242500, 257500)")

    core_report: dict[str, Any] = {}
    for arm in ARMS_1_21_CORE + ("CausalTF-RoPE-Fair", "GatedDeltaNet-Fair"):
        mod = core_models[arm] if arm in core_models else build_core_model_1_21(arm, gates, dev)
        try:
            bd = assert_model_parity(mod, f"1.21:1/{arm}", core_band, min_ff, min_kv)
        except AssertionError as exc:
            violations.append(f"Law8 1.21:1/{arm}: {exc}")
            bd = active_non_emb_params(mod)
        pos_cnt = sum(
            p.numel()
            for mn, sub in mod.named_modules()
            if "pos" in mn.lower() and isinstance(sub, nn.Embedding)
            for p in sub.parameters()
        )
        if pos_cnt != 0 or not (83600 <= bd["non_emb"] <= 92400):
            violations.append(f"Law8 1.21:1/{arm} param/pos fail: non_emb={bd['non_emb']}, pos={pos_cnt}")
        if arm in ARMS_1_21_CORE:
            sm_pc = core_smoke["stage_1_21_1"][arm]["params"]
            if int(sm_pc["non_emb"]) != int(bd["non_emb"]):
                violations.append(f"Law8 1.21:1/{arm} core_smoke mismatch: {sm_pc} vs {bd}")
        if arm != "J0":
            b_pc = core_bench["sweep"]["T512_B8"][arm]["params"]
            if int(b_pc["non_emb"]) != int(bd["non_emb"]):
                violations.append(f"Law8 1.21:1/{arm} core_bench mismatch: {b_pc} vs {bd}")
        core_report[arm] = {**bd, "pos_emb": pos_cnt}

    ext_report: dict[str, Any] = {}
    for arm in ARMS_1_21_EXT_NEURAL:
        ext_report[arm] = {}
        for task_lbl, mod in (("statebench", ext_sb[arm]), ("babilong", ext_bb[arm])):
            try:
                bd = assert_model_parity(mod, f"1.21:2/{arm}/{task_lbl}", ext_band, min_ff, min_kv)
            except AssertionError as exc:
                violations.append(f"Law8 1.21:2/{arm}/{task_lbl}: {exc}")
                bd = active_non_emb_params(mod)
            pos_cnt = sum(
                p.numel()
                for mn, sub in mod.named_modules()
                if "pos" in mn.lower() and isinstance(sub, nn.Embedding)
                for p in sub.parameters()
            )
            if pos_cnt != 0 or not (242500 <= bd["non_emb"] <= 257500) or bd["emb"] != 131072:
                violations.append(f"Law8 1.21:2/{arm}/{task_lbl} fail: {bd}, pos={pos_cnt}")
            sm_pc = ext_train["results"][arm]["param_counts"][task_lbl]
            if int(sm_pc["emb"]) != bd["emb"] or int(sm_pc["non_emb"]) != bd["non_emb"]:
                violations.append(f"Law8 1.21:2/{arm}/{task_lbl} ext_train mismatch: {sm_pc} vs {bd}")
            ext_report[arm][task_lbl] = {**bd, "pos_emb": pos_cnt}

    for zarm in ARMS_1_21_EXT_ZERO:
        zpc = ext_train["results"][zarm]["param_counts"]
        if zpc != {"statebench": {"emb": 0, "non_emb": 0, "total": 0}, "babilong": {"emb": 0, "non_emb": 0, "total": 0}}:
            violations.append(f"Law8 {zarm} non-zero params: {zpc}")

    return {
        "passed": len(violations) == 0,
        "violations": violations,
        "core_1_21_1": core_report,
        "ext_1_21_2": ext_report,
    }


# ==============================================================================
# LAW 9: baseline_sha256_manifest.json 336/336 Intact
# ==============================================================================
def check_law9_baseline_sha256() -> dict[str, Any]:
    violations: list[str] = []
    manifest = json.loads(BASELINE_MANIFEST_PATH.read_text(encoding="utf-8"))
    entries = manifest.get("files", [])
    checked = 0
    missing = 0
    mismatched = 0
    for entry in entries:
        p = Path(entry["path"])
        checked += 1
        if not p.exists():
            missing += 1
            violations.append(f"Law9 missing baseline file: {p}")
        elif p.stat().st_size != int(entry["bytes"]) or _sha256_file(p) != str(entry["sha256"]):
            mismatched += 1
            violations.append(f"Law9 baseline SHA-256/bytes mismatch: {p}")
    if checked != 336 or len(entries) != 336:
        violations.append(f"Law9 expected 336 baseline files, got checked={checked}, len={len(entries)}")

    return {
        "passed": len(violations) == 0,
        "violations": violations,
        "baseline_files_checked": checked,
        "missing": missing,
        "mismatched": mismatched,
    }


# ==============================================================================
# LAW 10: ddof=1, _REPEAT_IGNORE_KEYS, allow_nan=False, & Scoped Honesty
# ==============================================================================
def check_law10_stats_and_scoped_honesty(
    gates: dict[str, Any],
    ds: dict[str, Any],
    core_smoke: dict[str, Any],
    core_bench: dict[str, Any],
    ext_train: dict[str, Any],
    ext_eval: dict[str, Any],
) -> dict[str, Any]:
    violations: list[str] = []

    # 10a. Non-empty numeric gates.json + scoped honesty flags
    if not gates or len(gates) < 10:
        violations.append("Law10: gates.json empty or too small")
    for tag, doc in (
        ("gates", gates),
        ("core_smoke", core_smoke),
        ("core_bench", core_bench),
        ("ext_train", ext_train),
        ("ext_eval", ext_eval),
    ):
        _check_all_finite(doc, tag, violations)
        if doc.get("public_beat_claim") is not False or doc.get("is_general_model") is not False:
            violations.append(
                f"Law10 {tag} scoped honesty fail: public_beat_claim={doc.get('public_beat_claim')}, is_general_model={doc.get('is_general_model')}"
            )

    # 10b. AST check ddof=1 in all .std() calls and allow_nan=False in all json.dumps() calls across imm_v1_21_snap/*.py
    std_calls = 0
    dumps_calls = 0
    for py_path in sorted(PKG_DIR.glob("*.py")):
        tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=py_path.name)
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                if node.func.attr == "std":
                    std_calls += 1
                    kw = {k.arg: ast.unparse(k.value) for k in node.keywords if k.arg}
                    if kw.get("ddof") != "1":
                        violations.append(f"Law10 AST {py_path.name}:{node.lineno}: `.std()` without ddof=1")
                elif node.func.attr == "dumps":
                    dumps_calls += 1
                    kw = {k.arg: ast.unparse(k.value) for k in node.keywords if k.arg}
                    if kw.get("allow_nan") != "False":
                        violations.append(f"Law10 AST {py_path.name}:{node.lineno}: `dumps()` without allow_nan=False")
    if std_calls == 0 or dumps_calls == 0:
        violations.append(f"Law10 AST imm_v1_21_snap: std={std_calls}, dumps={dumps_calls}")

    # 10c. _REPEAT_IGNORE_KEYS coverage & perturbation tests on core_smoke, ext_train, ext_eval
    required_ignore = {
        "wall_clock_s", "train_wall_s", "eval_wall_s", "peak_vram_mib", "ckpt_path", "ckpt_sha256",
        "v114_ckpt_path", "repeat", "smoke", "device", "gpu_name", "compute", "ms_per_step",
        "ms_per_query", "output_path", "tokenizer_path",
    }
    missing_ik = sorted(required_ignore - set(_REPEAT_IGNORE_KEYS))
    if missing_ik:
        violations.append(f"Law10 _REPEAT_IGNORE_KEYS missing: {missing_ik}")

    cs_p = copy.deepcopy(core_smoke)
    cs_p["wall_clock_s"] = 9999.0
    cs_p["peak_vram_mib"] = 4321.0
    cs_p["ckpt_path"] = "/p/c.pt"
    cs_p["ckpt_sha256"] = "0" * 64
    cs_p["v114_ckpt_path"] = "/p/v114.pt"
    cs_p["repeat"] = True
    cs_p["smoke"] = False
    cs_p["compute"]["gpu_name"] = "Perturbed"
    for arm in cs_p["train_logs"]:
        cs_p["train_logs"][arm]["train_wall_s"] = 123.4
    for arm in cs_p["stage_1_21_1"]:
        cs_p["stage_1_21_1"][arm]["xray"]["ms_per_step"] = 9.9
    for t_s in cs_p["audit_2A_stream_length"]:
        for arm in cs_p["audit_2A_stream_length"][t_s]["diagnostics"]:
            cs_p["audit_2A_stream_length"][t_s]["diagnostics"][arm]["ms_per_step"] = 9.9

    et_p = copy.deepcopy(ext_train)
    et_p["wall_clock_s"] = 9999.0
    et_p["peak_vram_mib"] = 4321.0
    et_p["ckpt_path"] = "/p/e.pt"
    et_p["ckpt_sha256"] = "0" * 64
    et_p["tokenizer_path"] = "/p/t.json"
    et_p["repeat"] = True
    et_p["smoke"] = False
    et_p["device"]["gpu_name"] = "Perturbed"
    for arm in et_p["results"]:
        if "train_wall_s" in et_p["results"][arm]:
            et_p["results"][arm]["train_wall_s"] = 123.4
        for sub_k in ("statebench_train", "babilong_train"):
            if sub_k in et_p["results"][arm] and "train_wall_s" in et_p["results"][arm][sub_k]:
                et_p["results"][arm][sub_k]["train_wall_s"] = 123.4

    ee_p = copy.deepcopy(ext_eval)
    ee_p["wall_clock_s"] = 8888.0
    ee_p["peak_vram_mib"] = 5432.0
    ee_p["ckpt_path"] = "/p/e.pt"
    ee_p["ckpt_sha256"] = "0" * 64
    ee_p["repeat"] = True
    ee_p["smoke"] = False
    ee_p["device"]["gpu_name"] = "Perturbed"
    for arm_d in ee_p["results"].values():
        for sp_d in arm_d["statebench"].values():
            if "ms_per_query" in sp_d:
                sp_d["ms_per_query"] = 99.9
            if "peak_vram_mib" in sp_d:
                sp_d["peak_vram_mib"] = 777.7
        for lt_d in arm_d["babilong"].values():
            if "ms_per_query" in lt_d:
                lt_d["ms_per_query"] = 88.8
            if "peak_vram_mib" in lt_d:
                lt_d["peak_vram_mib"] = 666.6

    cs_diff, cs_path = _max_json_diff(core_smoke, cs_p)
    et_diff, et_path = _max_json_diff(ext_train, et_p)
    ee_diff, ee_path = _max_json_diff(ext_eval, ee_p)
    if cs_diff != 0.0 or et_diff != 0.0 or ee_diff != 0.0:
        violations.append(
            f"Law10 _max_json_diff non-zero on perturbed timing/vram/path: cs={cs_diff}({cs_path}), et={et_diff}({et_path}), ee={ee_diff}({ee_path})"
        )

    # 10d. Live BayesCal-Dir negative-logit monotonicity probe & ZeroParamMajority floor check
    bayes_probe = verify_bayescal_dir_monotonicity()
    if bayes_probe.get("monotonic") is not True:
        violations.append(f"Law10 BayesCal-Dir probe failed: {bayes_probe}")

    maj = ZeroParamMajority().fit(
        [e.label for e in ds["babilong"]["train"]],
        [e.label for e in ds["statebench"]["train"]],
    )
    sb_y = np.asarray([e.label for e in ds["statebench"]["test_1x"]], dtype=np.int64)
    maj_acc = float((maj.predict_statebench(len(sb_y)).argmax(axis=-1) == sb_y).mean())
    sm_maj_acc = float(ext_train["results"]["0p-Majority"]["test"]["statebench_1x"]["acc"])
    if abs(maj_acc - sm_maj_acc) > 1e-12:
        violations.append(f"Law10 0p-Majority live vs ext_train diff: {maj_acc} vs {sm_maj_acc}")

    return {
        "passed": len(violations) == 0,
        "violations": violations,
        "std_ddof1_calls": std_calls,
        "dumps_allow_nan_false_calls": dumps_calls,
        "repeat_ignore_keys_count": len(_REPEAT_IGNORE_KEYS),
        "perturbed_diffs": {"core": float(cs_diff), "ext_train": float(et_diff), "ext_eval": float(ee_diff)},
        "bayescal_dir_monotonicity_probe": bayes_probe,
        "zero_param_majority_sb1x_acc": maj_acc,
    }


def main() -> None:
    enforce_strict_fp32()
    configure_determinism(209)
    enforce_strict_fp32()
    dev = set_device("cuda:0")

    gates = json.loads((PKG_DIR / "gates.json").read_text(encoding="utf-8"))
    core_smoke = json.loads(CORE_SMOKE_PATH.read_text(encoding="utf-8"))
    core_bench = json.loads(CORE_BENCH_3060_PATH.read_text(encoding="utf-8"))
    ext_train = json.loads(EXT_TRAIN_SMOKE_PATH.read_text(encoding="utf-8"))
    ext_eval = json.loads(EXT_EVAL_SMOKE_PATH.read_text(encoding="utf-8"))

    ds = load_v1_20_datasets(gates)
    core_models, core_ckpt = _load_core_smoke_models(gates, dev)
    ext_sb, ext_bb, ext_ckpt = _load_ext_smoke_models(gates, dev)

    checks = [
        ("law1_determinism_and_strict_fp32", lambda: check_law1_determinism_and_fp32()),
        ("law2_kernel_fwd_bwd_parity", lambda: check_law2_kernel_parity(dev)),
        ("law3_bitwise_repeat_and_nograd_vram", lambda: check_law3_repeat_and_nograd(dev)),
        ("law4_smoke_ckpt_parity_and_grad_flow", lambda: check_law4_smoke_ckpt_parity_and_grads(gates, ds, core_models, ext_sb, ext_bb, core_ckpt, ext_ckpt, dev)),
        ("law5_smoke_integrity_o1_causality_beta", lambda: check_law5_smoke_integrity_and_audits(gates, ds, core_models, ext_sb, ext_bb, core_smoke, core_bench, ext_train, ext_eval, dev)),
        ("law6_zero_scaffold_ast_and_cuda_src", lambda: check_law6_zero_scaffold_ast()),
        ("law7_dataset_distractor_and_512_cap", lambda: check_law7_datasets_and_512_cap(gates, ds, ext_train, ext_eval, ext_ckpt)),
        ("law8_active_non_emb_param_parity", lambda: check_law8_param_parity(gates, core_models, ext_sb, ext_bb, core_smoke, core_bench, ext_train, dev)),
        ("law9_baseline_sha256_336_intact", lambda: check_law9_baseline_sha256()),
        ("law10_ddof1_repeat_keys_and_honesty", lambda: check_law10_stats_and_scoped_honesty(gates, ds, core_smoke, core_bench, ext_train, ext_eval)),
    ]

    results: dict[str, Any] = {}
    for name, fn in checks:
        print(f"[Pre-Pool 1.21.1] Running {name}...", flush=True)
        res_i = fn()
        results[name] = res_i
        print(f"[Pre-Pool 1.21.1] {name} -> {'PASS' if res_i['passed'] else 'FAIL'} (violations={len(res_i['violations'])})", flush=True)

    all_violations: list[str] = []
    for k, v in results.items():
        all_violations.extend(f"[{k}] {err}" for err in v["violations"])

    status = "PASS" if len(all_violations) == 0 else "FAIL"
    report = {
        "stage": "v1_21_snap_prepool_gatekeeper",
        "device_main": str(dev),
        "gpu_name_main": torch.cuda.get_device_name(dev),
        "overall_status": status,
        "verdict": status,
        "laws_passed": sum(1 for v in results.values() if v["passed"]),
        "laws_total": len(results),
        "violations_count": len(all_violations),
        "all_violations": all_violations,
        "laws": results,
    }
    OUT_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON_PATH.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    print(f"[Worker V Pre-Pool 1.21.1] overall_status={status} laws={report['laws_passed']}/{report['laws_total']} violations_count={report['violations_count']}")
    if all_violations:
        for err in all_violations:
            print("  VIOLATION:", err)
        sys.exit(1)
    sys.exit(0)


if __name__ == "__main__":
    main()
