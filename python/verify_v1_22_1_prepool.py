"""Worker V (Hostile Pre-Pool Gatekeeper 1.22.1) — Independent 8-Law Auditor for IMM v1.22.

Strict Separation of Powers:
- NEVER modifies ANY files under python/imm_kernels/, python/imm_v1_22_scale/,
  frozen v1.11..v1.21 files, datasets, or .pt checkpoints.
- Writes ONLY public/data/verify_v1_22_1_prepool.json (allow_nan=False) and
  prints concise per-law results.
- Enforces ALL 8 Hard Laws + Pre-Pool Scaling Gates (S1, S2, S6, S7) with
  ZERO relaxation; exits 1 on ANY violation.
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

WORKTREE_ROOT = Path("/home/mrpoink/Projects/CPA/.worktrees/v1.22-multiscale-10m-scaling")
PKG_DIR = WORKTREE_ROOT / "python" / "imm_v1_22_scale"
SNAP_KERNEL_PATH = WORKTREE_ROOT / "python" / "imm_kernels" / "persistent_cabinet_snap_cuda.py"
GDN_KERNEL_PATH = WORKTREE_ROOT / "python" / "imm_kernels" / "gated_deltanet_autograd_cuda.py"

DATA_V120_PUB_DIR = WORKTREE_ROOT / "public" / "data" / "v1_20_bwd"
MANIFEST_DATA_PATH = DATA_V120_PUB_DIR / "dataset_manifest_sha256.json"
DISTRACTOR_MANIFEST_PATH = DATA_V120_PUB_DIR / "distractor_manifest_sha256.json"
PUB_SMOKE_SUMMARY_PATH = WORKTREE_ROOT / "public" / "data" / "v1_22_scale" / "v1_22_smoke_summary.json"
OUT_JSON_PATH = WORKTREE_ROOT / "public" / "data" / "verify_v1_22_1_prepool.json"

V119_DATASET_DIR = Path(
    "/home/mrpoink/.gemini/antigravity/brain/4dfdd19d-fbe5-4503-9000-7d47ba03e10d/scratch/v1_19_ext_datasets"
)
V122_CKPT_DIR = Path(
    "/home/mrpoink/.gemini/antigravity/brain/4dfdd19d-fbe5-4503-9000-7d47ba03e10d/scratch/v1_22_scale_ckpts"
)
V122_RESULTS_DIR = Path(
    "/home/mrpoink/.gemini/antigravity/brain/4dfdd19d-fbe5-4503-9000-7d47ba03e10d/scratch/v1_22_scale_results"
)
BASELINE_MANIFEST_PATH = V122_CKPT_DIR / "baseline_sha256_manifest.json"
SMOKE_SUMMARY_PATH = V122_RESULTS_DIR / "v1_22_smoke_summary.json"

if str(WORKTREE_ROOT / "python") not in sys.path:
    sys.path.insert(0, str(WORKTREE_ROOT / "python"))

import imm_v1_22_scale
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
    enforce_strict_fp32,
    hybrid_kv_ring_snap_autograd,
    persistent_cabinet_snap_autograd,
    reference_cabinet_snap_rollout,
    reference_kv_ring_snap,
)
from imm_v1_11_1_stress.stats_utils import (
    active_non_emb_params,
    configure_determinism,
    set_device,
    verify_bayescal_dir_monotonicity,
)
from imm_v1_19_ext.datasets_1_19 import (
    BABILONG_TASKS,
    BABILONG_TEST_LENGTHS,
    BLOCK_SIZE,
    MAX_TRAIN_SEQ_LEN,
    PAD_ID,
    SEP_ID,
    STATEBENCH_CONFIGS,
    _collect_hi_instances,
    collate_babilong_batch,
    collate_statebench_batch,
    left_pad_to_block,
)
from imm_v1_20_bwd.datasets_1_20 import collate_babilong_diagnostic_masks
from imm_v1_22_scale.aggregate_1_22 import _REPEAT_IGNORE_KEYS, _max_json_diff, gate_sha256
from imm_v1_22_scale.datasets_1_22 import (
    build_babilong_distractor_epoch_1_22,
    load_v1_22_datasets,
)
from imm_v1_22_scale.models_1_22 import (
    ARMS_1_22_ALL,
    ARMS_1_22_NEURAL,
    ARMS_1_22_ZERO,
    HeadLinear,
    IMMMultiHeadScaleModel,
    ZeroParamLastMention,
    ZeroParamMajority,
    assert_model_parity_scale,
    build_scale_model,
    compute_o1_state_bytes_v122,
)
from imm_v1_22_scale.train_1_22 import (
    jitter_statebench_epoch,
    make_length_bucketed_batches,
    make_statebench_batches,
)

TIERS: tuple[str, ...] = ("S_250k", "M_1M", "L_4M", "XL_10M")
EXPECTED_BANDS: dict[str, tuple[int, int]] = {
    "S_250k": (242500, 257500),
    "M_1M": (970000, 1030000),
    "L_4M": (3880000, 4120000),
    "XL_10M": (9700000, 10300000),
}
EXPECTED_D_MODEL: dict[str, int] = {
    "S_250k": 64,
    "M_1M": 128,
    "L_4M": 256,
    "XL_10M": 384,
}
EXPECTED_O1_BYTES: dict[str, int] = {
    "S_250k": 12705,
    "M_1M": 25410,
    "L_4M": 50820,
    "XL_10M": 101640,
}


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


def _load_tier_smoke_models(
    tier_name: str,
    gates: dict[str, Any],
    dev: torch.device,
) -> tuple[dict[str, nn.Module], dict[str, nn.Module], dict[str, Any]]:
    ckpt_path = V122_CKPT_DIR / f"scale_{tier_name}_seed_209_smoke.pt"
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    models_sb: dict[str, nn.Module] = {}
    models_bb: dict[str, nn.Module] = {}
    for arm in ARMS_1_22_NEURAL:
        msb = build_scale_model(arm, tier_name, gates, dev, task="statebench")
        msb.load_state_dict({k: v.to(dev) for k, v in ck["models_sb"][arm].items()})
        for p in msb.parameters():
            p.requires_grad_(False)
        msb.eval()
        models_sb[arm] = msb

        mbb = build_scale_model(arm, tier_name, gates, dev, task="babilong")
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

    for py_path in sorted(PKG_DIR.glob("*.py")):
        src = py_path.read_text(encoding="utf-8")
        for m in re.finditer(r"allow_tf32\s*=\s*True|use_fast_math|fast_math", src):
            ln = src[: m.start()].count("\n") + 1
            fast_math_hits.append(f"{py_path.name}:{ln}:{m.group(0)}")

    if fast_math_hits:
        violations.append(f"Law1 fast-math/tf32 hits found: {fast_math_hits}")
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
# LAW 2: Multi-Head CUDA Parity Across H_cab in {1,2,4,8} & N_HEAD in {4,8,16,24}
#        + repeat_diff == 0.0 & no_grad ckpt_buf == 0 B delta
# ==============================================================================
def check_law2_multihead_cuda_parity(dev: torch.device) -> dict[str, Any]:
    violations: list[str] = []
    enforce_strict_fp32()
    g_cpu = torch.Generator(device="cpu").manual_seed(22200)

    # 2a. Shared memory budget verification (<= 32768 at C=16, n_iters=1)
    smem_checks = {
        "analog_C16_n1": cabinet_bwd_smem_bytes(
            ckpt_stride=16, n_iters=1, use_congruent_decay=False, use_vec_riccati=True, control_mode=False
        ),
        "snap_C16_n1": cabinet_bwd_smem_bytes(
            ckpt_stride=16, n_iters=1, use_congruent_decay=True, use_vec_riccati=True, control_mode=False
        ),
        "snap_C8_n1": cabinet_bwd_smem_bytes(
            ckpt_stride=8, n_iters=1, use_congruent_decay=True, use_vec_riccati=True, control_mode=False
        ),
        "snap_C32_n1": cabinet_bwd_smem_bytes(
            ckpt_stride=32, n_iters=1, use_congruent_decay=True, use_vec_riccati=True, control_mode=False
        ),
    }
    for nm in ("analog_C16_n1", "snap_C16_n1"):
        if smem_checks[nm] > 32768:
            violations.append(f"Law2 smem {nm}={smem_checks[nm]} > 32768")
    for nm, sb in smem_checks.items():
        if sb > 65536:
            violations.append(f"Law2 smem {nm}={sb} > 65536")

    # 2b. persistent_cabinet_snap_cuda: BOTH analog_mode & snap_mode across H_cab in {1, 2, 4, 8}
    mode_specs = {
        "analog_mode": dict(
            use_u1_sinks=True,
            use_mid_xattn=True,
            use_vec_riccati=True,
            use_congruent_decay=False,
            use_cayley_schur=False,
            use_josephson_snap=False,
            use_bilinear_coupling=True,
            control_mode=False,
            use_beta=True,
            n_iters=1,
        ),
        "snap_mode": dict(
            use_u1_sinks=True,
            use_mid_xattn=True,
            use_vec_riccati=True,
            use_congruent_decay=True,
            use_cayley_schur=True,
            use_josephson_snap=True,
            use_bilinear_coupling=True,
            control_mode=False,
            use_beta=True,
            n_iters=1,
        ),
    }

    snap_cases: list[tuple[str, int, int, int]] = []
    for m_name in ("analog_mode", "snap_mode"):
        for h_cab in (1, 2, 4, 8):
            snap_cases.append((m_name, h_cab, 64, 16))
    snap_cases.extend([("analog_mode", 4, 64, 8), ("snap_mode", 4, 64, 32)])

    snap_results: list[dict[str, Any]] = []
    for m_name, h_spec, t_len, c_st in snap_cases:
        mc = mode_specs[m_name]
        b = 2 if h_spec >= 4 else 3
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

        mu0, lam0, _gb0, vp0, jp0, dp0, _ll0, _st0 = inp["init_state"]
        diff_inputs = [
            inp["v_seq"], inp["v0_seq"], inp["erase_logit"], inp["p_anc"], inp["route_st"],
            inp["torus_theta"], inp["g_roots"], inp["c_cb"], inp["p_cb"], inp["phi"], inp["psi"],
            inp["beta"], inp["w_xattn_q"], inp["w_xattn_k"], inp["w_xattn_v"], inp["gamma_attn"],
            inp["theta_q"], mu0, lam0, vp0, jp0, dp0,
        ]
        names = [
            "v_seq", "v0_seq", "el", "pa", "route_st",
            "torus", "g_roots", "c_cb", "p_cb", "phi", "psi",
            "beta", "wq", "wk", "wv", "gamma_attn",
            "theta_q", "mu0", "lam0", "vp0", "jp0", "dp0",
        ]
        if mc["use_josephson_snap"]:
            diff_inputs.append(inp["eta_crys"])
            names.append("eta_crys")

        gr_ref = torch.autograd.grad(loss_ref, diff_inputs, allow_unused=True)
        gr_cu = torch.autograd.grad(loss_cu, diff_inputs, allow_unused=True)
        worst_rel, min_cos, worst_nm, nz_max_dn = 0.0, 1.0, "", 0.0
        for nm, r_t, g_t in zip(names, gr_ref, gr_cu):
            if r_t is None or g_t is None:
                violations.append(f"Law2 Snap {m_name} H={h_spec} C={c_st}: None grad for {nm}")
                continue
            _, rel_n, cos, rn = _grad_metrics(r_t, g_t)
            dn = float((r_t.detach().double() - g_t.detach().double()).norm().item())
            if rn < 1e-3:
                nz_max_dn = max(nz_max_dn, dn)
                if dn > 1e-6:
                    violations.append(f"Law2 Snap {m_name} H={h_spec} C={c_st} near-zero {nm}: dn={dn:.3e} > 1e-6")
            else:
                if rel_n > worst_rel:
                    worst_rel, worst_nm = rel_n, nm
                min_cos = min(min_cos, cos)

        row = {
            "mode": m_name,
            "H_cab": h_spec,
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

    # 2c. hybrid_kv_ring_snap_autograd across H_cab in {1, 2, 4, 8}
    kv_results: list[dict[str, Any]] = []
    for h_spec in (1, 2, 4, 8):
        b_kv, t_kv, m_kv = 3, 64, MAX_M_KV
        sh_kv = (b_kv, h_spec)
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
        worst_rel, min_cos, nz_max_dn = 0.0, 1.0, 0.0
        for r_t, g_t in zip(gr_ref, gr_cu):
            _, rel_n, cos, rn = _grad_metrics(r_t, g_t)
            dn = float((r_t.detach().double() - g_t.detach().double()).norm().item())
            if rn < 1e-3:
                nz_max_dn = max(nz_max_dn, dn)
                if dn > 1e-6:
                    violations.append(f"Law2 HybridKVRingSnap H={h_spec} near-zero dn={dn:.3e}")
            else:
                worst_rel = max(worst_rel, rel_n)
                min_cos = min(min_cos, cos)
        row = {
            "H_cab": h_spec,
            "T": t_kv,
            "C": 16,
            "fwd_diff": fwd_diff,
            "max_rel_grad_err": worst_rel,
            "min_cos": min_cos,
            "near_zero_max_dn": nz_max_dn,
            "nan_inf": nan_cnt,
        }
        kv_results.append(row)
        if fwd_diff > 1e-5 or worst_rel > 5e-5 or min_cos < 0.99999 or nan_cnt != 0:
            violations.append(f"Law2 HybridKVRingSnap fail {row}")

    # 2d. gated_deltanet_autograd_cuda across N_HEAD in {4, 8, 16, 24} (d_model in {64, 128, 256, 384})
    gdn_cases: list[tuple[int, int]] = [(nh, 16) for nh in (4, 8, 16, 24)]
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
        worst_rel, min_cos, nz_max_dn = 0.0, 1.0, 0.0
        for r_t, g_t in zip(gr_ref, gr_cu):
            _, rel_n, cos, rn = _grad_metrics(r_t, g_t)
            dn = float((r_t.detach().double() - g_t.detach().double()).norm().item())
            if rn < 1e-3:
                nz_max_dn = max(nz_max_dn, dn)
                if dn > 1e-6:
                    violations.append(f"Law2 GDN N_HEAD={n_head} C={c_st} near-zero dn={dn:.3e}")
            else:
                worst_rel = max(worst_rel, rel_n)
                min_cos = min(min_cos, cos)
        row = {
            "N_HEAD": n_head,
            "d_model": n_head * GDN_D_HEAD,
            "T": t_len,
            "C": c_st,
            "fwd_diff": fwd_diff,
            "max_rel_grad_err": worst_rel,
            "min_cos": min_cos,
            "near_zero_max_dn": nz_max_dn,
            "nan_inf": nan_cnt,
        }
        gdn_results.append(row)
        if fwd_diff > 1e-5 or worst_rel > 5e-5 or min_cos < 0.99999 or nan_cnt != 0:
            violations.append(f"Law2 GDN fail {row}")

    # 2e. Bitwise repeat_diff == 0.0 (fwd & bwd) for all 3 kernels
    inp_r = _make_snap_inputs(4, 4, 128, dev, g_cpu, use_u1=True, use_bi=True, use_beta=True, use_init=True, use_eta=True)
    mu0, lam0, _gb0, vp0, jp0, dp0, _ll0, _st0 = inp_r["init_state"]
    inps_r = (
        inp_r["v_seq"], inp_r["v0_seq"], inp_r["erase_logit"], inp_r["p_anc"], inp_r["route_st"],
        inp_r["torus_theta"], inp_r["g_roots"], inp_r["w_xattn_q"], inp_r["w_xattn_k"], inp_r["w_xattn_v"],
        inp_r["gamma_attn"], inp_r["theta_q"], inp_r["eta_crys"], inp_r["c_cb"], inp_r["p_cb"],
        inp_r["phi"], inp_r["psi"], inp_r["beta"], mu0, lam0, vp0, jp0, dp0,
    )
    kw_snap = {k: v for k, v in mode_specs["snap_mode"].items() if k != "use_beta"}
    o_a = persistent_cabinet_snap_autograd(**inp_r, **kw_snap, ckpt_stride=16)
    o_b = persistent_cabinet_snap_autograd(**inp_r, **kw_snap, ckpt_stride=16)
    snap_fwd_rep = max(float((a - b).abs().max().item()) for a, b in zip(o_a[:10], o_b[:10]))
    wl_s = (0.2 * torch.randn(o_a[0].shape, generator=g_cpu)).to(dev)
    g1_s = torch.autograd.grad((o_a[0] * wl_s).sum(), inps_r)
    g2_s = torch.autograd.grad((o_b[0] * wl_s).sum(), inps_r)
    snap_bwd_rep = max(float((ga - gb).abs().max().item()) for ga, gb in zip(g1_s, g2_s))
    if snap_fwd_rep != 0.0 or snap_bwd_rep != 0.0:
        violations.append(f"Law2 Snap repeat diff non-zero: fwd={snap_fwd_rep}, bwd={snap_bwd_rep}")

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
        violations.append(f"Law2 HybridKV repeat diff non-zero: fwd={kv_fwd_rep}, bwd={kv_bwd_rep}")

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
        violations.append(f"Law2 GDN repeat diff non-zero: fwd={gdn_fwd_rep}, bwd={gdn_bwd_rep}")

    del inp_r, o_a, o_b, g1_s, g2_s, kv_a, kv_b, g1_kv, g2_kv, og1, sg1, og2, sg2, g1_g, g2_g
    torch.cuda.empty_cache()

    # 2f. AST guard + live no_grad VRAM delta == 0 B (B=8, H=4, T=1024, C=8 vs C=32) for ALL 3 kernels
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
        _ = persistent_cabinet_snap_autograd(**inp_ng, **kw_snap, ckpt_stride=8)
        torch.cuda.synchronize(dev)
        for c_st in (8, 32):
            torch.cuda.reset_peak_memory_stats(dev)
            base = int(torch.cuda.memory_allocated(dev))
            o = persistent_cabinet_snap_autograd(**inp_ng, **kw_snap, ckpt_stride=c_st)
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
            f"Law2 no_grad VRAM delta non-zero or AST bug: snap={snap_delta}, kv={kv_delta}, gdn={gdn_delta}, ast={nograd_ast_bugs}"
        )

    torch.cuda.empty_cache()
    return {
        "passed": len(violations) == 0,
        "violations": violations,
        "smem_budget": smem_checks,
        "snap_cabinet_parity": snap_results,
        "snap_kv_ring_parity": kv_results,
        "gdn_parity": gdn_results,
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
# LAW 3: Gate S1 — Iso-non_emb Parity Across All 4 Tiers × 4 Neural Arms
#        + Smoke Ckpt Logit Parity, Input Hook Equal, & Live Grads
# ==============================================================================
def check_law3_gate_s1_and_smoke_parity(
    gates: dict[str, Any],
    ds: dict[str, Any],
    train_smokes: dict[str, dict[str, Any]],
    dev: torch.device,
) -> dict[str, Any]:
    violations: list[str] = []
    enforce_strict_fp32()

    min_ff = int(gates["min_d_ff"])
    min_kv = int(gates["min_d_ff_kv"])
    vocab_size = int(gates.get("vocab_size", 2048))

    pfx_8_gpu, chs_8_gpu, sb_y_8_gpu = collate_statebench_batch(ds["statebench"]["val"][:8], device=dev)
    bb_16_gpu, bb_y_16_gpu = collate_babilong_batch(ds["babilong"]["val"][:16], device=dev)
    pfx_8_cpu, chs_8_cpu, _ = collate_statebench_batch(ds["statebench"]["val"][:8], device="cpu")
    bb_16_cpu, _ = collate_babilong_batch(ds["babilong"]["val"][:16], device="cpu")

    param_audit: dict[str, Any] = {}
    ckpt_parity_audit: dict[str, Any] = {}
    hook_audit: dict[str, Any] = {}
    grad_flow_audit: dict[str, Any] = {}

    def _probe_snap_grads(model: IMMMultiHeadScaleModel, run_fwd_loss: Any, label: str) -> dict[str, Any]:
        probe_params: list[tuple[str, nn.Parameter]] = [
            ("theta_q", model.theta_q),
            ("eta_crys", model.eta_crys),  # type: ignore[list-item]
            ("b_beta", model.b_beta),      # type: ignore[list-item]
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
                violations.append(f"Law3 grad {label}.{nm}: None or non-finite")
                rec[nm] = {"min_abs": 0.0, "mean_abs": 0.0}
                continue
            ga = p.grad.detach().abs()
            min_a = float(ga.min().item())
            mean_a = float(ga.mean().item())
            rec[nm] = {"min_abs": min_a, "mean_abs": mean_a}
            if nm in ("theta_q", "eta_crys", "b_beta"):
                if min_a <= 0.0:
                    violations.append(f"Law3 grad {label}.{nm}: min_abs={min_a} <= 0.0")
            else:
                if mean_a <= 0.0:
                    violations.append(f"Law3 grad {label}.{nm}: mean_abs={mean_a} <= 0.0")

        for (_, p), wr in zip(probe_params, was_req):
            p.grad = None
            p.requires_grad_(wr)
        if not was_tr:
            model.eval()
        return rec

    for tier_name in TIERS:
        tcfg = gates["tiers"][tier_name]
        band = tuple(int(x) for x in tcfg["band"])
        if band != EXPECTED_BANDS[tier_name]:
            violations.append(f"Law3 {tier_name} band={band} != {EXPECTED_BANDS[tier_name]}")
        d_model = int(tcfg["d_model"])
        if d_model != EXPECTED_D_MODEL[tier_name]:
            violations.append(f"Law3 {tier_name} d_model={d_model} != {EXPECTED_D_MODEL[tier_name]}")
        expected_e_tok = vocab_size * d_model

        models_sb, models_bb, ck = _load_tier_smoke_models(tier_name, gates, dev)
        tr_doc = train_smokes[tier_name]

        # 3a. Param parity, E_tok, pos_emb == 0, d_ff >= d_model, zero-param checks
        tier_params: dict[str, Any] = {}
        for arm in ARMS_1_22_NEURAL:
            tier_params[arm] = {}
            for task_lbl, mod in (("statebench", models_sb[arm]), ("babilong", models_bb[arm])):
                try:
                    bd = assert_model_parity_scale(mod, f"{tier_name}/{arm}/{task_lbl}", band, min_ff, min_kv)
                except AssertionError as exc:
                    violations.append(f"Law3 {tier_name}/{arm}/{task_lbl}: {exc}")
                    bd = active_non_emb_params(mod)

                pos_cnt = sum(
                    p.numel()
                    for mn, sub in mod.named_modules()
                    if "pos" in mn.lower() and isinstance(sub, nn.Embedding)
                    for p in sub.parameters()
                )
                # Explicit d_ff >= d_model check for all standard Linear ff1 layers, and min_d_ff_kv for KV blocks
                for mn, sub in mod.named_modules():
                    if hasattr(sub, "ff1") and isinstance(getattr(sub, "ff1"), (nn.Linear, HeadLinear)):
                        ff1 = getattr(sub, "ff1")
                        req_min = min_kv if "kv" in mn.lower() else max(d_model, min_ff)
                        if int(ff1.out_features) < req_min or int(ff1.out_features) < int(ff1.in_features):
                            violations.append(
                                f"Law3 {tier_name}/{arm}/{task_lbl} {mn}.ff1 out={ff1.out_features} < req={req_min}"
                            )

                if pos_cnt != 0 or bd["emb"] != expected_e_tok or not (band[0] <= bd["non_emb"] <= band[1]):
                    violations.append(
                        f"Law3 {tier_name}/{arm}/{task_lbl} parity fail: bd={bd}, expected_emb={expected_e_tok}, pos={pos_cnt}"
                    )
                sm_pc = tr_doc["results"][arm]["param_counts"][task_lbl]
                if int(sm_pc["emb"]) != int(bd["emb"]) or int(sm_pc["non_emb"]) != int(bd["non_emb"]):
                    violations.append(f"Law3 {tier_name}/{arm}/{task_lbl} smoke param mismatch: {sm_pc} vs {bd}")
                tier_params[arm][task_lbl] = {**bd, "pos_emb": pos_cnt}

        for zarm in ARMS_1_22_ZERO:
            zpc = tr_doc["results"][zarm]["param_counts"]
            if zpc != {"statebench": {"emb": 0, "non_emb": 0, "total": 0}, "babilong": {"emb": 0, "non_emb": 0, "total": 0}}:
                violations.append(f"Law3 {tier_name}/{zarm} non-zero params: {zpc}")
            tier_params[zarm] = zpc
        param_audit[tier_name] = tier_params

        # 3b. register_forward_pre_hook + torch.equal on emb across all 4 neural arms
        seen_bb: dict[str, torch.Tensor] = {}
        seen_sb: dict[str, torch.Tensor] = {}
        with torch.no_grad():
            for arm in ARMS_1_22_NEURAL:
                cap: list[torch.Tensor] = []

                def _hook(_mod: nn.Module, args: tuple[Any, ...]) -> None:
                    cap.append(args[0].detach().clone())

                h_bb = models_bb[arm].emb.register_forward_pre_hook(_hook)  # type: ignore[union-attr]
                try:
                    _ = models_bb[arm].forward_babilong(bb_16_gpu)  # type: ignore[operator]
                    seen_bb[arm] = cap[-1]
                finally:
                    h_bb.remove()

                cap.clear()
                h_sb = models_sb[arm].emb.register_forward_pre_hook(_hook)  # type: ignore[union-attr]
                try:
                    _ = models_sb[arm].encode_prefix(pfx_8_gpu)  # type: ignore[operator]
                    seen_sb[arm] = cap[-1]
                finally:
                    h_sb.remove()

        ref_arm = ARMS_1_22_NEURAL[0]
        bb_eq = all(bool(torch.equal(seen_bb[ref_arm], seen_bb[a])) for a in ARMS_1_22_NEURAL[1:])
        sb_eq = all(bool(torch.equal(seen_sb[ref_arm], seen_sb[a])) for a in ARMS_1_22_NEURAL[1:])
        if not (bb_eq and sb_eq):
            violations.append(f"Law3 {tier_name} emb hook input_ids mismatch: bb_eq={bb_eq}, sb_eq={sb_eq}")
        hook_audit[tier_name] = {"bb_input_ids_equal": bb_eq, "sb_prefix_ids_equal": sb_eq}

        # 3c. End-to-end smoke checkpoint CUDA vs GPU-Eager vs CPU-Eager logit parity (<= 1e-4)
        tier_parity: dict[str, Any] = {}
        with torch.no_grad():
            for arm in ARMS_1_22_NEURAL:
                msb_g = models_sb[arm]
                mbb_g = models_bb[arm]
                msb_c = build_scale_model(arm, tier_name, gates, torch.device("cpu"), task="statebench").eval()
                mbb_c = build_scale_model(arm, tier_name, gates, torch.device("cpu"), task="babilong").eval()
                msb_c.load_state_dict({k: v.cpu() for k, v in ck["models_sb"][arm].items()})
                mbb_c.load_state_dict({k: v.cpu() for k, v in ck["models_bb"][arm].items()})

                if arm == "CausalTF-RoPE-Fair":
                    lg_sb_cu = msb_g.forward_statebench(pfx_8_gpu, chs_8_gpu)  # type: ignore[operator]
                    lg_sb_ea = lg_sb_cu
                    lg_sb_cp = msb_c.forward_statebench(pfx_8_cpu, chs_8_cpu)  # type: ignore[operator]
                    lg_bb_cu = mbb_g.forward_babilong(bb_16_gpu)  # type: ignore[operator]
                    lg_bb_ea = lg_bb_cu
                    lg_bb_cp = mbb_c.forward_babilong(bb_16_cpu)  # type: ignore[operator]
                else:
                    lg_sb_cu = msb_g.forward_statebench(pfx_8_gpu, chs_8_gpu, eager_reference=False)  # type: ignore[operator]
                    lg_sb_ea = msb_g.forward_statebench(pfx_8_gpu, chs_8_gpu, eager_reference=True)  # type: ignore[operator]
                    lg_sb_cp = msb_c.forward_statebench(pfx_8_cpu, chs_8_cpu, eager_reference=True)  # type: ignore[operator]
                    lg_bb_cu = mbb_g.forward_babilong(bb_16_gpu, eager_reference=False)  # type: ignore[operator]
                    lg_bb_ea = mbb_g.forward_babilong(bb_16_gpu, eager_reference=True)  # type: ignore[operator]
                    lg_bb_cp = mbb_c.forward_babilong(bb_16_cpu, eager_reference=True)  # type: ignore[operator]

                sb_ge = float((lg_sb_cu.cpu().double() - lg_sb_ea.cpu().double()).abs().mean().item())
                sb_ce = float((lg_sb_cu.cpu().double() - lg_sb_cp.double()).abs().mean().item())
                bb_ge = float((lg_bb_cu.cpu().double() - lg_bb_ea.cpu().double()).abs().mean().item())
                bb_ce = float((lg_bb_cu.cpu().double() - lg_bb_cp.double()).abs().mean().item())

                tier_parity[arm] = {
                    "sb_mean_logit_diff_gpu_eager": sb_ge,
                    "sb_mean_logit_diff_cpu_eager": sb_ce,
                    "bb_mean_logit_diff_gpu_eager": bb_ge,
                    "bb_mean_logit_diff_cpu_eager": bb_ce,
                }
                if max(sb_ge, sb_ce, bb_ge, bb_ce) > 1e-4:
                    violations.append(f"Law3 {tier_name}/{arm} logit diff > 1e-4: {tier_parity[arm]}")
                del msb_c, mbb_c
        ckpt_parity_audit[tier_name] = tier_parity

        # 3d. Live gradient flow on IMM-Snap (theta_q, eta_crys, b_beta, w_beta, phi_u/v, psi_u/v)
        sn_sb = models_sb["IMM-Snap"]
        sn_bb = models_bb["IMM-Snap"]
        assert isinstance(sn_sb, IMMMultiHeadScaleModel) and isinstance(sn_bb, IMMMultiHeadScaleModel)

        def _sb_loss() -> torch.Tensor:
            lg = sn_sb.forward_statebench(pfx_8_gpu, chs_8_gpu, eager_reference=False)
            return F.cross_entropy(lg, sb_y_8_gpu) + 0.3 * sn_sb._last_aux_mse + 0.005 * sn_sb._last_beta_mean

        def _bb_loss() -> torch.Tensor:
            lg = sn_bb.forward_babilong(bb_16_gpu, eager_reference=False)
            return F.cross_entropy(lg, bb_y_16_gpu) + 0.3 * sn_bb._last_aux_mse + 0.005 * sn_bb._last_beta_mean

        grad_flow_audit[tier_name] = {
            "IMM_Snap_SB": _probe_snap_grads(sn_sb, _sb_loss, f"{tier_name}_SB"),
            "IMM_Snap_BB": _probe_snap_grads(sn_bb, _bb_loss, f"{tier_name}_BB"),
        }

        del models_sb, models_bb, ck
        torch.cuda.empty_cache()

    return {
        "passed": len(violations) == 0,
        "violations": violations,
        "param_audit": param_audit,
        "emb_hook_input_ids_audit": hook_audit,
        "smoke_ckpt_logit_parity": ckpt_parity_audit,
        "live_grad_flows": grad_flow_audit,
    }


# ==============================================================================
# LAW 4: Gate S2 — Zero-Leak Expanded Train Pools & <= 512 BPE Cap
# ==============================================================================
def check_law4_datasets_and_512_cap(
    gates: dict[str, Any],
    ds: dict[str, Any],
    train_smokes: dict[str, dict[str, Any]],
    eval_smokes: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    violations: list[str] = []

    # 4a. 449/449 files in dataset_manifest_sha256.json
    pub_manifest = json.loads(MANIFEST_DATA_PATH.read_text(encoding="utf-8"))
    staged_manifest_path = V119_DATASET_DIR / "dataset_manifest_sha256.json"
    if not staged_manifest_path.exists() or _sha256_file(MANIFEST_DATA_PATH) != _sha256_file(staged_manifest_path):
        violations.append("Law4: staged dataset_manifest_sha256.json missing or mismatched")

    files_map = pub_manifest.get("files", {})
    expected_total = int(pub_manifest.get("total_files", -1))
    if expected_total != 449 or len(files_map) != 449:
        violations.append(f"Law4: expected 449 manifest files, got {expected_total}/{len(files_map)}")

    verified_files = 0
    for rel, meta in sorted(files_map.items()):
        fp = V119_DATASET_DIR / rel
        if not fp.exists() or fp.stat().st_size != int(meta["bytes"]) or _sha256_file(fp) != str(meta["sha256"]):
            violations.append(f"Law4: mismatch or missing on {rel}")
        else:
            verified_files += 1

    tok_sha = _sha256_file(V119_DATASET_DIR / "tokenizer_1_19.json")
    man_sha = _sha256_file(MANIFEST_DATA_PATH)
    if ds.get("tokenizer_sha256") != tok_sha:
        violations.append(f"Law4 ds tokenizer_sha256 mismatch: {ds.get('tokenizer_sha256')}")

    # 4b. PG-19 distractors (2465/435, SHA-256 fe863fb8...)
    dist_man = json.loads(DISTRACTOR_MANIFEST_PATH.read_text(encoding="utf-8"))
    pg_path = Path(gates["pg19_distractors_path"])
    pg_sha = _sha256_file(pg_path)
    if not pg_sha.startswith("fe863fb8") or pg_sha != str(dist_man["pg19_train_distractors_sha256"]):
        violations.append(f"Law4 pg19_train_distractors SHA-256 mismatch: {pg_sha}")
    if ds.get("pg19_sha256") != pg_sha:
        violations.append(f"Law4 ds pg19_sha256 mismatch: {ds.get('pg19_sha256')}")

    for tier_name in TIERS:
        tr = train_smokes[tier_name]
        ev = eval_smokes[tier_name]
        if tr.get("tokenizer_sha256") != tok_sha or ev.get("tokenizer_sha256") != tok_sha:
            violations.append(f"Law4 {tier_name} smoke tokenizer_sha256 mismatch")
        if tr.get("dataset_integrity", {}).get("manifest_sha256") != man_sha or ev.get("dataset_integrity", {}).get("manifest_sha256") != man_sha:
            violations.append(f"Law4 {tier_name} smoke manifest_sha256 mismatch")
        if tr.get("pg19_sha256") != pg_sha or ev.get("pg19_sha256") != pg_sha:
            violations.append(f"Law4 {tier_name} smoke pg19_sha256 mismatch")

    pg_data = json.loads(pg_path.read_text(encoding="utf-8"))
    pg_train = [str(s) for s in pg_data["train_sentences"]]
    pg_val = [str(s) for s in pg_data["val_sentences"]]
    if len(pg_train) != 2465 or len(pg_val) != 435:
        violations.append(f"Law4 PG19 counts expected 2465/435, got {len(pg_train)}/{len(pg_val)}")
    if len(set(pg_train) & set(pg_val)) != 0:
        violations.append("Law4 PG19 train/val overlap non-zero")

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

    # 4c. Expanded StateBench train pool (~4,775 traces, <= 512 BPE, 0 ID/SHA-256 overlaps vs val/test_1x/4x/16x)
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
        violations.append(f"Law4 StateBench ID overlap: inst={sb_inst_ov}, exid={sb_exid_ov}, hi_leak={hi_leak}")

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
    sb_train_max_raw = max(len(ex.prefix_ids) + max(len(c) for c in ex.choices_ids) for ex in sb["train"])
    if sb_hash_ov or sb_pg32 or sb_pg_sha or len(sb["train"]) < 4000 or sb_train_max_raw > 512:
        violations.append(
            f"Law4 StateBench check fail: n_train={len(sb['train'])}, max_len={sb_train_max_raw}, "
            f"raw_hash_ov={sb_hash_ov}, pg32={sb_pg32}, pg_sha={sb_pg_sha}"
        )

    # 4d. Expanded BABILong train pool (~13,650 traces, <= 512 BPE, 0 SHA-256 vs val_0k/val_short_haystack/test 0k..32k)
    #     + PG-19 stride-1 32-char check across ALL BABILong train/val/test
    tok = ds["tokenizer"]
    bb = ds["babilong"]
    bb_tok_to_hashes: dict[tuple[str, tuple[int, ...]], set[str]] = {}
    bb_va_hashes: set[str] = set()
    bb_te_hashes: set[str] = set()
    bb_pg32, bb_pg_sha = 0, 0

    val_offset = int(gates.get("bb_val_offset", 1500))
    val_per_task = int(gates.get("bb_val_per_task", 200))
    for task in BABILONG_TASKS:
        p_tr = V119_DATASET_DIR / "babilong-train-5k-samples" / "data" / task / "0k.json"
        raw_tr = json.loads(p_tr.read_text(encoding="utf-8"))
        enc_i = tok.encode_batch([str(item["input"]) for item in raw_tr])
        enc_q = tok.encode_batch([str(item["question"]) for item in raw_tr])
        kept_pos = 0
        for idx, item in enumerate(raw_tr):
            ids_raw = tuple(enc_i[idx].ids + [SEP_ID] + enc_q[idx].ids)
            if len(left_pad_to_block(list(ids_raw))) > MAX_TRAIN_SEQ_LEN:
                continue
            txt = str(item["input"]) + "\n" + str(item["question"])
            h = _sha256_bytes(txt.encode("utf-8"))
            bb_tok_to_hashes.setdefault((task, ids_raw), set()).add(h)
            if val_offset <= kept_pos < val_offset + val_per_task:
                bb_va_hashes.add(h)
            kept_pos += 1
            if h in pg_hashes:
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
                h_te = _sha256_bytes(txt.encode("utf-8"))
                bb_te_hashes.add(h_te)
                if h_te in pg_hashes:
                    bb_pg_sha += 1
                for ps in pg_short32:
                    if ps in txt:
                        bb_pg32 += 1
                for i in range(0, max(0, len(txt) - 31)):
                    if txt[i : i + 32] in pg32:
                        bb_pg32 += 1
                        break

    bb_tr_hashes: set[str] = set()
    bb_unmapped = 0
    for ex in bb["train"]:
        unpad = tuple(t for t in ex.input_ids if t != PAD_ID)
        hs = bb_tok_to_hashes.get((ex.task, unpad))
        if not hs:
            bb_unmapped += 1
        else:
            bb_tr_hashes.update(hs)

    bb_tr_tok = {_sha256_bytes(bytes(str([t for t in ex.input_ids if t != PAD_ID]), "utf-8")) for ex in bb["train"]}
    bb_v0_tok = {_sha256_bytes(bytes(str([t for t in ex.input_ids if t != PAD_ID]), "utf-8")) for ex in bb["val"]}
    bb_vsh_tok = {_sha256_bytes(bytes(str([t for t in ex.input_ids if t != PAD_ID]), "utf-8")) for ex in ds["val_short_haystack"]}
    bb_te_tok = {
        _sha256_bytes(bytes(str([t for t in ex.input_ids if t != PAD_ID]), "utf-8"))
        for lt in BABILONG_TEST_LENGTHS
        for ex in bb["test"][lt]
    }
    bb_sha_ov_tr_val = len(bb_tr_hashes & bb_va_hashes)
    bb_sha_ov_tr_te = len(bb_tr_hashes & bb_te_hashes)
    bb_tok_ov_tr_v0 = len(bb_tr_tok & bb_v0_tok)
    bb_tok_ov_tr_vsh = len(bb_tr_tok & bb_vsh_tok)
    bb_tok_ov_tr_te = len(bb_tr_tok & bb_te_tok)
    bb_train_max_raw = max(len(ex.input_ids) for ex in bb["train"])
    if (
        bb_unmapped
        or bb_pg32
        or bb_pg_sha
        or bb_sha_ov_tr_val
        or bb_sha_ov_tr_te
        or bb_tok_ov_tr_v0
        or bb_tok_ov_tr_vsh
        or bb_tok_ov_tr_te
        or len(bb["train"]) < 10000
        or bb_train_max_raw > 512
    ):
        violations.append(
            f"Law4 BABILong overlap/cap fail: n_train={len(bb['train'])}, unmapped={bb_unmapped}, "
            f"max_len={bb_train_max_raw}, sha_val={bb_sha_ov_tr_val}, sha_te={bb_sha_ov_tr_te}, "
            f"tok_v0={bb_tok_ov_tr_v0}, tok_vsh={bb_tok_ov_tr_vsh}, tok_te={bb_tok_ov_tr_te}, "
            f"pg32={bb_pg32}, pg_sha={bb_pg_sha}"
        )

    # 4e. <= 512 BPE cap across distractor epochs & 0..7 StateBench jittered epochs
    if int(gates.get("max_train_seq_len", 0)) != 512 or int(gates.get("statebench_phase_jitter_max", -1)) != 7:
        violations.append("Law4 gates max_train_seq_len != 512 or statebench_phase_jitter_max != 7")

    bb_train_ep_max = 0
    for ep in (1, 2, 4, int(gates.get("bb_epochs", 7))):
        ep_exs = build_babilong_distractor_epoch_1_22(
            ds, seed=209, epoch=ep, mix_prob=float(gates["distractor_mix_prob"]), max_seq_len=512
        )
        ep_rng = np.random.default_rng(209 * 100003 + ep * 7919 + 83)
        batches = make_length_bucketed_batches(ep_exs, lambda ex: len(ex.input_ids), int(gates["batch_size"]), ep_rng)
        for ch in batches:
            inp, _ = collate_babilong_batch(ch, device="cpu")
            bb_train_ep_max = max(bb_train_ep_max, int(inp.shape[1]))

    sb_train_ep_max = 0
    jit_shifts_seen: set[int] = set()
    for ep in range(1, int(gates.get("sb_epochs", 10)) + 1):
        ep_rng = np.random.default_rng(209 * 100003 + ep * 7919 + 41)
        ep_exs = jitter_statebench_epoch(sb["train"], ep_rng, max_seq_len=512, jitter_bound=7)
        if ep == 1:
            for orig, jit_ex in zip(sb["train"], ep_exs):
                lead = 0
                for tok_id in jit_ex.prefix_ids:
                    if tok_id == PAD_ID:
                        lead += 1
                    else:
                        break
                if jit_ex.prefix_ids != orig.prefix_ids:
                    jit_shifts_seen.add(min(lead, 7))
        batches = make_statebench_batches(ep_exs, batch_size=int(gates["batch_size"]), rng=ep_rng, max_seq_len=512)
        for _, ch in batches:
            p, c, _ = collate_statebench_batch(ch, device="cpu")
            sb_train_ep_max = max(sb_train_ep_max, int(p.shape[1]) + int(c.shape[2]))

    vsh_max = max(len(ex.input_ids) for ex in ds["val_short_haystack"])
    bb_val_max = max(len(ex.input_ids) for ex in bb["val"])
    if max(bb_train_ep_max, sb_train_ep_max, vsh_max, bb_val_max) > 512 or len(jit_shifts_seen) < 4:
        violations.append(
            f"Law4 epoch seq_len > 512 or jitter failed: bb_ep={bb_train_ep_max}, sb_ep={sb_train_ep_max}, "
            f"vsh={vsh_max}, bb_val={bb_val_max}, shifts={sorted(jit_shifts_seen)}"
        )

    return {
        "passed": len(violations) == 0,
        "violations": violations,
        "verified_dataset_files": verified_files,
        "pg19_counts": {"train": len(pg_train), "val": len(pg_val), "sha256": pg_sha},
        "statebench": {
            "train_count": len(sb["train"]),
            "overlaps": {"inst": sb_inst_ov, "exid": sb_exid_ov, "hi_leak": hi_leak, "raw_hash": sb_hash_ov, "pg32": sb_pg32, "pg_sha": sb_pg_sha},
        },
        "babilong": {
            "train_count": len(bb["train"]),
            "overlaps": {
                "sha_val": bb_sha_ov_tr_val,
                "sha_test": bb_sha_ov_tr_te,
                "tok_val0k": bb_tok_ov_tr_v0,
                "tok_val_sh": bb_tok_ov_tr_vsh,
                "tok_test": bb_tok_ov_tr_te,
                "pg32": bb_pg32,
                "pg_sha": bb_pg_sha,
            },
        },
        "max_bpe_lens": {
            "sb_train_raw": sb_train_max_raw,
            "sb_train_jittered": sb_train_ep_max,
            "bb_train_raw": bb_train_max_raw,
            "bb_train_distractor_epochs": bb_train_ep_max,
            "val_short_haystack": vsh_max,
            "bb_val": bb_val_max,
            "jitter_shifts_seen_ep1": sorted(jit_shifts_seen),
        },
    }


# ==============================================================================
# LAW 5: Gate S6 Pre-Pool — Strict O(1) Sequence-Length Invariance at ALL 4 Tiers
# ==============================================================================
def check_law5_o1_invariance(
    gates: dict[str, Any],
    train_smokes: dict[str, dict[str, Any]],
    eval_smokes: dict[str, dict[str, Any]],
    dev: torch.device,
) -> dict[str, Any]:
    violations: list[str] = []
    enforce_strict_fp32()

    lengths = [int(t) for t in gates.get("o1_byte_audit_lengths", [64, 512, 2048, 8192, 32768])]
    if lengths != [64, 512, 2048, 8192, 32768]:
        violations.append(f"Law5 o1_byte_audit_lengths={lengths} != [64, 512, 2048, 8192, 32768]")
    expected_keys = {f"Ttok{t}" for t in lengths}

    o1_report: dict[str, Any] = {}
    for tier_name in TIERS:
        h_cab = int(gates["tiers"][tier_name]["H_cab"])
        want_bytes = EXPECTED_O1_BYTES[tier_name]
        got_formula = compute_o1_state_bytes_v122(h_cab)
        if got_formula != want_bytes:
            violations.append(f"Law5 {tier_name} compute_o1_state_bytes_v122({h_cab})={got_formula} != {want_bytes}")

        # JSON checks on train & eval smoke
        for src_lbl, doc in (("train_smoke", train_smokes[tier_name]), ("eval_smoke", eval_smokes[tier_name])):
            o_aud = doc.get("audits", {}).get("o1_byte_audit", {})
            for arm in ("IMM-Analog-Base", "IMM-Snap"):
                rec = o_aud.get(arm, {})
                if (
                    set(rec.get("sizes", {}).keys()) != expected_keys
                    or int(rec.get("byte_diff", -1)) != 0
                    or any(int(v) != want_bytes for v in rec.get("sizes", {}).values())
                ):
                    violations.append(f"Law5 {tier_name} {src_lbl} {arm} O(1) JSON mismatch: {rec}")

        # Live encode_prefix across T = [64, 512, 2048, 8192, 32768]
        ckpt_path = V122_CKPT_DIR / f"scale_{tier_name}_seed_209_smoke.pt"
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        tier_live: dict[str, Any] = {}
        with torch.no_grad():
            for arm in ("IMM-Analog-Base", "IMM-Snap"):
                m = build_scale_model(arm, tier_name, gates, dev, task="babilong")
                m.load_state_dict({k: v.to(dev) for k, v in ck["models_bb"][arm].items()})
                m.eval()
                assert isinstance(m, IMMMultiHeadScaleModel)
                sizes: dict[str, int] = {}
                for t_tok in lengths:
                    xb = torch.randint(4, 200, (1, t_tok), device=dev)
                    st = m.encode_prefix(xb, eager_reference=False)
                    tot_b = sum(int(t.numel() * t.element_size()) for t in st["cab_init"])
                    for k_l in ("kv_x_prev", "kv_k_tape", "kv_v_tape", "kv_filled", "kv_ptr"):
                        tot_b += sum(int(t.numel() * t.element_size()) for t in st[k_l])
                    sizes[f"Ttok{t_tok}"] = tot_b
                    del xb, st
                bdiff = max(sizes.values()) - min(sizes.values())
                tier_live[arm] = {"sizes": sizes, "byte_diff": bdiff}
                if bdiff != 0 or any(v != want_bytes for v in sizes.values()):
                    violations.append(f"Law5 live {tier_name}/{arm} O(1) mismatch: {sizes}")
                del m
        del ck
        torch.cuda.empty_cache()
        o1_report[tier_name] = {"expected_bytes": want_bytes, "live": tier_live}

    return {
        "passed": len(violations) == 0,
        "violations": violations,
        "tiers": o1_report,
    }


# ==============================================================================
# LAW 6: Gate S7 Pre-Pool — Zero-Scaffold AST, Causality, min_eig >= 0.25, Smoke Audits
# ==============================================================================
def check_law6_zero_scaffold_causality_and_eig(
    gates: dict[str, Any],
    ds: dict[str, Any],
    train_smokes: dict[str, dict[str, Any]],
    eval_smokes: dict[str, dict[str, Any]],
    smoke_summary: dict[str, Any],
    dev: torch.device,
) -> dict[str, Any]:
    violations: list[str] = []

    # 6a. Zero-Scaffold AST & CUDA C++ scan
    targets = [SNAP_KERNEL_PATH, GDN_KERNEL_PATH] + sorted(PKG_DIR.glob("*.py"))
    scanned: list[str] = []
    detach_audit: list[str] = []
    forbidden_idents = {
        "tol", "logdet", "slogdet", "tr_exc", "occ_mask", "self_mask",
        "is_self", "s_maha", "alpha_q", "surprise", "round", "floor",
    }
    forbidden_attrs = {
        "clamp", "clamp_", "clamp_min", "clamp_min_", "clamp_max", "clamp_max_",
        "round", "floor", "logdet", "slogdet", "masked_fill", "masked_fill_",
    }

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
                        if fn_nm not in {"_real_schur_skew", "_grad_metrics", "_make_inputs", "_run_e2e_and_smem_tests"}:
                            violations.append(f"Law6 AST {loc}: unexpected detach in snap kernel")
                    elif py_path.name == "gated_deltanet_autograd_cuda.py":
                        if fn_nm not in {"_grad_metrics", "_run_verification_suite"}:
                            violations.append(f"Law6 AST {loc}: unexpected detach in gdn kernel")
                    elif "mu" in recv.lower() or "lam" in recv.lower():
                        violations.append(f"Law6 AST {loc}: forbidden mu/lam detach")
                    elif py_path.name == "models_1_22.py":
                        ok_st = cls_nm == "IMMMultiHeadScaleModel" and fn_nm == "_rollout_from_dual" and (
                            "route_probs.detach()" in call_src or "v_seq.transpose(1, 2)[:, 1:].detach()" in call_src
                        )
                        ok_zp = cls_nm == "ZeroParamLastMention"
                        if not (ok_st or ok_zp):
                            violations.append(f"Law6 AST {loc}: unexpected detach in models_1_22.py")
                    elif py_path.name == "train_1_22.py":
                        ok_fns = {
                            "eval_neural_sb",
                            "eval_neural_bb",
                            "_train_dedicated_sb",
                            "_train_dedicated_bb",
                            "run_train_tier_seed",
                        }
                        ok_hook = fn_nm == "_hook" and "_verify_train_audits" in fn_chain and "args[0].detach()" in call_src
                        if not ((fn_nm in ok_fns) or ok_hook):
                            violations.append(f"Law6 AST {loc}: unexpected detach in train_1_22.py")
                    elif py_path.name == "eval_1_22.py":
                        if fn_nm != "extract_beta_diagnostic":
                            violations.append(f"Law6 AST {loc}: unexpected detach in eval_1_22.py")
                    else:
                        violations.append(f"Law6 AST {loc}: unexpected detach")
            elif isinstance(node, ast.Name):
                if node.id in forbidden_idents or node.id in ("re", "regex"):
                    violations.append(f"Law6 AST {py_path.name}:{ln}: forbidden identifier `{node.id}`")
                if "mask" in node.id.lower():
                    cls_nm, fn_nm, _ = _enclosing(node)
                    ok_pad = py_path.name == "models_1_22.py" and node.id == "pad_mask" and cls_nm == "LocalBlockStem" and fn_nm == "forward"
                    ok_diag = py_path.name == "eval_1_22.py" and node.id == "collate_babilong_diagnostic_masks" and fn_nm == "extract_beta_diagnostic"
                    if not (ok_pad or ok_diag):
                        violations.append(f"Law6 AST {py_path.name}:{ln} ({cls_nm}.{fn_nm}): unexpected mask `{node.id}`")
            if isinstance(node, ast.keyword) and node.arg == "attn_mask":
                cls_nm, fn_nm, _ = _enclosing(node)
                if not (py_path.name == "models_1_22.py" and cls_nm == "CausalTFRoPEBlockScale" and fn_nm == "forward"):
                    violations.append(f"Law6 AST {py_path.name}:{ln} ({cls_nm}.{fn_nm}): forbidden `attn_mask`")

    # Training functions must never reference long eval splits
    train_tree = ast.parse((PKG_DIR / "train_1_22.py").read_text(encoding="utf-8"), filename="train_1_22.py")
    forbidden_splits = {"test_4x", "test_16x", "1k", "4k", "16k", "32k"}
    for node in train_tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in ("_train_dedicated_sb", "_train_dedicated_bb"):
            for sub in ast.walk(node):
                if isinstance(sub, ast.Constant) and isinstance(sub.value, str) and sub.value in forbidden_splits:
                    violations.append(f"Law6 AST train_1_22.py:{sub.lineno} ({node.name}): forbidden split `{sub.value}`")

    cuda_pats = (
        r"\bclamp\b", r"\bfminf\b", r"\bfmaxf\b", r"\broundf?\b", r"\bfloorf?\b",
        r"\bmasked_fill\w*\b", r"\blogdet\b", r"\bslogdet\b", r"\bsurprise\b", r"\bs_maha\b", r"\btol\b",
    )
    for kpath in (SNAP_KERNEL_PATH, GDN_KERNEL_PATH):
        for base_ln, c_src in _extract_cuda_c_strings(kpath):
            for pat in cuda_pats:
                for m in re.finditer(pat, c_src):
                    ln_no = base_ln + c_src[: m.start()].count("\n")
                    violations.append(f"Law6 CUDA src {kpath.name}:{ln_no}: matched `{m.group(0)}`")

    # 6b. Smoke JSON finiteness, schema, OOM == 0, audits across all 4 tiers + smoke_summary
    _check_all_finite(smoke_summary, "v1_22_smoke_summary", violations)
    for tier_name in TIERS:
        tr = train_smokes[tier_name]
        ev = eval_smokes[tier_name]
        _check_all_finite(tr, f"scale_train_{tier_name}_seed_209_smoke", violations)
        _check_all_finite(ev, f"scale_eval_{tier_name}_seed_209_smoke", violations)

        tr_aud = tr.get("audits", {})
        if float(tr_aud.get("future_peek_max", 1.0)) > 1e-5 or float(tr_aud.get("y_test_scramble_gap", 1.0)) != 0.0:
            violations.append(f"Law6 {tier_name} train_smoke audits fail: {tr_aud}")

        ev_aud = ev.get("audits", {})
        if (
            float(ev_aud.get("future_peek_max", 1.0)) > 1e-5
            or float(ev_aud.get("repeat_gap_cuda", 1.0)) != 0.0
            or int(ev_aud.get("nan_inf_count", 1)) != 0
            or float(ev_aud.get("min_eig_lam_eff", 0.0)) < 0.25
            or float(ev_aud.get("min_eig_lam_eff_snap", 0.0)) < 0.25
            or float(ev_aud.get("y_test_scramble", {}).get("y_test_scramble_gap", 1.0)) != 0.0
            or not bool(ev_aud.get("all_audits_pass", False))
        ):
            violations.append(f"Law6 {tier_name} eval_smoke audits fail: {ev_aud}")

        for arm in ARMS_1_22_ALL:
            for sp, rec in ev["results"][arm]["statebench"].items():
                if bool(rec.get("oom", True)):
                    violations.append(f"Law6 {tier_name} eval_smoke OOM on {arm}/sb/{sp}")
            for lt, rec in ev["results"][arm]["babilong"].items():
                if bool(rec.get("oom", True)):
                    violations.append(f"Law6 {tier_name} eval_smoke OOM on {arm}/bb/{lt}")
        for arm, rec in ev["single_query_32k_bench"].items():
            if bool(rec.get("oom", True)):
                violations.append(f"Law6 {tier_name} single_query_32k_bench OOM on {arm}")

    # 6c. Live future_peek, repeat_gap_cuda, min_eig >= 0.25, scramble & beta cross-check across ALL 4 tiers
    bb_inp, _ = collate_babilong_batch(ds["babilong"]["val"][:16], device=dev)
    pfx, chs, _ = collate_statebench_batch(ds["statebench"]["val"][:8], device=dev)
    bb_cut = bb_inp.shape[1] - BLOCK_SIZE
    pfx_cut = pfx.shape[1] - BLOCK_SIZE
    bb_mut = bb_inp.clone()
    bb_mut[:, bb_cut:] = torch.randint(4, 200, (bb_inp.shape[0], BLOCK_SIZE), device=dev)
    pfx_mut = pfx.clone()
    pfx_mut[:, pfx_cut:] = torch.randint(4, 200, (pfx.shape[0], BLOCK_SIZE), device=dev)

    sb_t1 = ds["statebench"]["test_1x"]
    bb_t0 = ds["babilong"]["test"]["0k"]
    rng_sc = np.random.default_rng(209 + 9999)
    sb_y_scram = rng_sc.permutation(np.asarray([e.label for e in sb_t1], dtype=np.int64))
    bb_y_scram = rng_sc.permutation(np.asarray([e.label for e in bb_t0], dtype=np.int64))

    live_by_tier: dict[str, Any] = {}
    for tier_name in TIERS:
        models_sb, models_bb, _ = _load_tier_smoke_models(tier_name, gates, dev)
        fp_by_arm: dict[str, float] = {}
        rep_by_arm: dict[str, float] = {}
        eig_by_arm: dict[str, float] = {}
        with torch.no_grad():
            for arm in ARMS_1_22_NEURAL:
                m_bb = models_bb[arm]
                m_sb = models_sb[arm]
                s_bb1 = m_bb.encode_prefix(bb_inp[:, :bb_cut])  # type: ignore[operator]
                s_bb2 = m_bb.encode_prefix(bb_mut[:, :bb_cut])  # type: ignore[operator]
                s_sb1 = m_sb.encode_prefix(pfx[:, :pfx_cut])  # type: ignore[operator]
                s_sb2 = m_sb.encode_prefix(pfx_mut[:, :pfx_cut])  # type: ignore[operator]
                if arm == "CausalTF-RoPE-Fair":
                    n_l = len(s_bb1["kv_caches"])
                    fp = max(
                        max(float((s_bb1["kv_caches"][i][0] - s_bb2["kv_caches"][i][0]).abs().max().item()) for i in range(n_l)),
                        max(float((s_sb1["kv_caches"][i][0] - s_sb2["kv_caches"][i][0]).abs().max().item()) for i in range(n_l)),
                    )
                elif arm == "GatedDeltaNet-Fair":
                    n_l = len(s_bb1["states"])
                    fp = max(
                        max(float((s_bb1["states"][i] - s_bb2["states"][i]).abs().max().item()) for i in range(n_l)),
                        max(float((s_sb1["states"][i] - s_sb2["states"][i]).abs().max().item()) for i in range(n_l)),
                    )
                else:
                    assert isinstance(m_bb, IMMMultiHeadScaleModel) and isinstance(m_sb, IMMMultiHeadScaleModel)
                    fp = max(
                        float((s_bb1["mu_slots"] - s_bb2["mu_slots"]).abs().max().item()),
                        float((s_sb1["mu_slots"] - s_sb2["mu_slots"]).abs().max().item()),
                    )
                    st_sb = m_sb.encode_prefix(pfx, eager_reference=False)
                    st_bb = m_bb.encode_prefix(bb_inp, eager_reference=False)
                    e_sb = float(torch.linalg.eigvalsh(0.5 * (st_sb["lam_slots"] + st_sb["lam_slots"].transpose(-1, -2))).amin().item())
                    e_bb = float(torch.linalg.eigvalsh(0.5 * (st_bb["lam_slots"] + st_bb["lam_slots"].transpose(-1, -2))).amin().item())
                    eig_by_arm[arm] = min(e_sb, e_bb)
                    if eig_by_arm[arm] < 0.25:
                        violations.append(f"Law6 live {tier_name}/{arm} min_eig={eig_by_arm[arm]} < 0.25")
                fp_by_arm[arm] = fp
                if fp > 1e-5:
                    violations.append(f"Law6 live {tier_name}/{arm} future_peek_max={fp} > 1e-5")

                lg_sb1 = m_sb.forward_statebench(pfx, chs)  # type: ignore[operator]
                lg_sb2 = m_sb.forward_statebench(pfx, chs)  # type: ignore[operator]
                lg_bb1 = m_bb.forward_babilong(bb_inp)  # type: ignore[operator]
                lg_bb2 = m_bb.forward_babilong(bb_inp)  # type: ignore[operator]
                rg = max(float((lg_sb1 - lg_sb2).abs().max().item()), float((lg_bb1 - lg_bb2).abs().max().item()))
                rep_by_arm[arm] = rg
                if rg != 0.0:
                    violations.append(f"Law6 live {tier_name}/{arm} repeat_gap_cuda={rg} != 0.0")

            # Scramble + beta diagnostic cross-check on IMM-Snap
            sn_sb = models_sb["IMM-Snap"]
            sn_bb = models_bb["IMM-Snap"]
            assert isinstance(sn_sb, IMMMultiHeadScaleModel) and isinstance(sn_bb, IMMMultiHeadScaleModel)
            bs_sc = 32 if tier_name == "XL_10M" else 64
            sb_l1, sb_l2 = [], []
            for off in range(0, len(sb_t1), bs_sc):
                p_b, c_b, _ = collate_statebench_batch(sb_t1[off : off + bs_sc], device=dev)
                sb_l1.append(sn_sb.forward_statebench(p_b, c_b).cpu().numpy())
                sb_l2.append(sn_sb.forward_statebench(p_b, c_b).cpu().numpy())
            sb_lg1, sb_lg2 = np.concatenate(sb_l1, axis=0), np.concatenate(sb_l2, axis=0)
            bb_l1, bb_l2 = [], []
            for off in range(0, len(bb_t0), bs_sc):
                x_b, _ = collate_babilong_batch(bb_t0[off : off + bs_sc], device=dev)
                bb_l1.append(sn_bb.forward_babilong(x_b).cpu().numpy())
                bb_l2.append(sn_bb.forward_babilong(x_b).cpu().numpy())
            bb_lg1, bb_lg2 = np.concatenate(bb_l1, axis=0), np.concatenate(bb_l2, axis=0)
            scram_gap = max(float(np.abs(sb_lg1 - sb_lg2).max()), float(np.abs(bb_lg1 - bb_lg2).max()))
            scram_acc_sb = float((sb_lg1.argmax(axis=-1) == sb_y_scram).mean())
            scram_acc_bb = float((bb_lg1.argmax(axis=-1) == bb_y_scram).mean())
            if scram_gap != 0.0 or abs(scram_acc_sb - 0.20) >= 0.08 or abs(scram_acc_bb - 1.0 / 6.0) >= 0.08:
                violations.append(f"Law6 live {tier_name} scramble fail: gap={scram_gap}, sb={scram_acc_sb}, bb={scram_acc_bb}")

            fact_vals, dist_vals = [], []
            for off in range(0, len(ds["val_short_haystack"]), bs_sc):
                chunk = ds["val_short_haystack"][off : off + bs_sc]
                inp_v, _ = collate_babilong_batch(chunk, device=dev)
                stats = sn_bb.extract_beta_stats(inp_v)
                fm, dm = collate_babilong_diagnostic_masks(chunk, device=dev)
                fs = fm & stats["valid_blk"]
                dsm = dm & stats["valid_blk"]
                if bool(fs.any()):
                    fact_vals.append(stats["beta"][fs].cpu())
                if bool(dsm.any()):
                    dist_vals.append(stats["beta"][dsm].cpu())
            live_bf = float(torch.cat(fact_vals).double().mean().item())
            live_bd = float(torch.cat(dist_vals).double().mean().item())
            bd_json = eval_smokes[tier_name]["beta_diagnostic_val_short_haystack"]["IMM-Snap"]
            if abs(live_bf - float(bd_json["mean_beta_fact"])) > 1e-6 or abs(live_bd - float(bd_json["mean_beta_distractor"])) > 1e-6:
                violations.append(f"Law6 {tier_name} beta_diagnostic mismatch vs JSON")

        live_by_tier[tier_name] = {
            "future_peek_by_arm": fp_by_arm,
            "repeat_gap_by_arm": rep_by_arm,
            "min_eig_by_arm": eig_by_arm,
            "scramble": {"gap": scram_gap, "acc_sb": scram_acc_sb, "acc_bb": scram_acc_bb},
            "beta_diagnostic_snap": {"mean_beta_fact": live_bf, "mean_beta_distractor": live_bd},
        }
        del models_sb, models_bb
        torch.cuda.empty_cache()

    return {
        "passed": len(violations) == 0,
        "violations": violations,
        "scanned_files": scanned,
        "detach_locations_audited": len(detach_audit),
        "detach_audit": detach_audit,
        "live_by_tier": live_by_tier,
    }


# ==============================================================================
# LAW 7: baseline_sha256_manifest.json 370/370 Intact
# ==============================================================================
def check_law7_baseline_sha256() -> dict[str, Any]:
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
            violations.append(f"Law7 missing baseline file: {p}")
        elif p.stat().st_size != int(entry["bytes"]) or _sha256_file(p) != str(entry["sha256"]):
            mismatched += 1
            violations.append(f"Law7 baseline SHA-256/bytes mismatch: {p}")
    if checked != 370 or len(entries) != 370:
        violations.append(f"Law7 expected 370 baseline files, got checked={checked}, len={len(entries)}")

    return {
        "passed": len(violations) == 0,
        "violations": violations,
        "baseline_files_checked": checked,
        "missing": missing,
        "mismatched": mismatched,
    }


# ==============================================================================
# LAW 8: ddof=1, _REPEAT_IGNORE_KEYS, allow_nan=False, & Scoped Honesty
# ==============================================================================
def check_law8_stats_and_scoped_honesty(
    gates: dict[str, Any],
    ds: dict[str, Any],
    train_smokes: dict[str, dict[str, Any]],
    eval_smokes: dict[str, dict[str, Any]],
    smoke_summary: dict[str, Any],
) -> dict[str, Any]:
    violations: list[str] = []

    # 8a. Non-empty numeric gates.json + scoped honesty flags everywhere
    if not gates or len(gates) < 20:
        violations.append("Law8: gates.json empty or too small")
    for k in ("batch_size", "sb_epochs", "bb_epochs", "max_train_seq_len", "vocab_size", "block_size"):
        if not isinstance(gates.get(k), (int, float)) or float(gates[k]) <= 0:
            violations.append(f"Law8: gates.json missing/non-positive numeric key {k}={gates.get(k)}")
    _check_all_finite(gates, "gates", violations)

    if imm_v1_22_scale.PUBLIC_BEAT_CLAIM is not False or imm_v1_22_scale.IS_GENERAL_MODEL is not False:
        violations.append("Law8 imm_v1_22_scale package honesty flags must be False")
    if smoke_summary.get("gate_sha256") != gate_sha256():
        violations.append("Law8 smoke_summary gate_sha256 mismatch vs gates.json")
    if PUB_SMOKE_SUMMARY_PATH.read_text(encoding="utf-8") != SMOKE_SUMMARY_PATH.read_text(encoding="utf-8"):
        violations.append("Law8 public/data/v1_22_scale/v1_22_smoke_summary.json != scratch v1_22_smoke_summary.json")

    docs_to_check: list[tuple[str, dict[str, Any]]] = [
        ("gates", gates),
        ("v1_22_smoke_summary", smoke_summary),
    ]
    for tier_name in TIERS:
        docs_to_check.append((f"scale_train_{tier_name}", train_smokes[tier_name]))
        docs_to_check.append((f"scale_eval_{tier_name}", eval_smokes[tier_name]))

    for tag, doc in docs_to_check:
        _check_all_finite(doc, tag, violations)
        if doc.get("public_beat_claim") is not False or doc.get("is_general_model") is not False:
            violations.append(
                f"Law8 {tag} scoped honesty fail: public_beat_claim={doc.get('public_beat_claim')}, is_general_model={doc.get('is_general_model')}"
            )

    # 8b. AST check ddof=1 in all .std() calls and allow_nan=False in all .dumps() calls across imm_v1_22_scale/*.py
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
                        violations.append(f"Law8 AST {py_path.name}:{node.lineno}: `.std()` without ddof=1")
                elif node.func.attr == "dumps":
                    dumps_calls += 1
                    kw = {k.arg: ast.unparse(k.value) for k in node.keywords if k.arg}
                    if kw.get("allow_nan") != "False":
                        violations.append(f"Law8 AST {py_path.name}:{node.lineno}: `dumps()` without allow_nan=False")
    if std_calls == 0 or dumps_calls == 0:
        violations.append(f"Law8 AST imm_v1_22_scale: std={std_calls}, dumps={dumps_calls}")

    # 8c. _REPEAT_IGNORE_KEYS completeness & perturbation tests across all 4 tiers
    required_ignore = {
        "ms_per_query", "wall_clock_s", "train_wall_s", "s_per_epoch", "eval_wall_s",
        "peak_vram_mib", "ckpt_path", "ckpt_sha256", "repeat", "smoke", "device",
        "gpu_name", "output_path", "tokenizer_path",
    }
    missing_ik = sorted(required_ignore - set(_REPEAT_IGNORE_KEYS))
    if missing_ik:
        violations.append(f"Law8 _REPEAT_IGNORE_KEYS missing: {missing_ik}")

    perturbed_diffs: dict[str, dict[str, float]] = {}
    for tier_name in TIERS:
        tr_p = copy.deepcopy(train_smokes[tier_name])
        tr_p["wall_clock_s"] = 9999.0
        tr_p["peak_vram_mib"] = 4321.0
        tr_p["ckpt_path"] = "/p/ckpt.pt"
        tr_p["ckpt_sha256"] = "0" * 64
        tr_p["tokenizer_path"] = "/p/tok.json"
        tr_p["repeat"] = True
        tr_p["smoke"] = False
        tr_p["device"]["gpu_name"] = "Perturbed"
        for arm in ARMS_1_22_NEURAL:
            tr_p["results"][arm]["train_wall_s"] = 123.4
            for sub_k in ("statebench_train", "babilong_train"):
                tr_p["results"][arm][sub_k]["train_wall_s"] = 123.4
                tr_p["results"][arm][sub_k]["s_per_epoch"] = 12.3
                tr_p["results"][arm][sub_k]["peak_vram_mib"] = 999.0

        ev_p = copy.deepcopy(eval_smokes[tier_name])
        ev_p["wall_clock_s"] = 8888.0
        ev_p["peak_vram_mib"] = 5432.0
        ev_p["ckpt_path"] = "/p/ckpt.pt"
        ev_p["ckpt_sha256"] = "0" * 64
        ev_p["repeat"] = True
        ev_p["smoke"] = False
        ev_p["device"]["gpu_name"] = "Perturbed"
        for arm_d in ev_p["single_query_32k_bench"].values():
            arm_d["ms_per_query"] = 99.9
            arm_d["peak_vram_mib"] = 777.7
        for arm_d in ev_p["results"].values():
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

        tr_d, tr_path = _max_json_diff(train_smokes[tier_name], tr_p)
        ev_d, ev_path = _max_json_diff(eval_smokes[tier_name], ev_p)
        perturbed_diffs[tier_name] = {"train": float(tr_d), "eval": float(ev_d)}
        if tr_d != 0.0 or ev_d != 0.0:
            violations.append(f"Law8 {tier_name} _max_json_diff non-zero: tr={tr_d}({tr_path}), ev={ev_d}({ev_path})")

    # 8d. Live BayesCal-Dir negative-logit monotonicity probe & ZeroParamMajority/LastMention floor check
    bayes_probe = verify_bayescal_dir_monotonicity()
    if bayes_probe.get("monotonic") is not True:
        violations.append(f"Law8 BayesCal-Dir probe failed: {bayes_probe}")

    maj = ZeroParamMajority().fit(
        [e.label for e in ds["babilong"]["train"]],
        [e.label for e in ds["statebench"]["train"]],
    )
    sb_y = np.asarray([e.label for e in ds["statebench"]["test_1x"]], dtype=np.int64)
    bb_y = np.asarray([e.label for e in ds["babilong"]["test"]["0k"]], dtype=np.int64)
    maj_sb_acc = float((maj.predict_statebench(len(sb_y)).argmax(axis=-1) == sb_y).mean())
    maj_bb_acc = float((maj.predict_babilong(len(bb_y)).argmax(axis=-1) == bb_y).mean())

    last_m = ZeroParamLastMention(ds["room_token_patterns"])
    lm_sb_preds = []
    for off in range(0, len(ds["statebench"]["test_1x"]), 64):
        p, c, _ = collate_statebench_batch(ds["statebench"]["test_1x"][off : off + 64], device="cpu")
        lm_sb_preds.append(last_m.predict_statebench(p, c))
    lm_sb_acc = float((np.concatenate(lm_sb_preds, axis=0).argmax(axis=-1) == sb_y).mean())

    for tier_name in TIERS:
        tr = train_smokes[tier_name]
        sm_maj_sb = float(tr["results"]["0p-Majority"]["test"]["statebench_1x"]["acc"])
        sm_maj_bb = float(tr["results"]["0p-Majority"]["test"]["babilong_0k"]["acc"])
        sm_lm_sb = float(tr["results"]["0p-LastMention"]["test"]["statebench_1x"]["acc"])
        if abs(maj_sb_acc - sm_maj_sb) > 1e-12 or abs(maj_bb_acc - sm_maj_bb) > 1e-12 or abs(lm_sb_acc - sm_lm_sb) > 1e-12:
            violations.append(
                f"Law8 {tier_name} zero-param floor mismatch: live=({maj_sb_acc},{maj_bb_acc},{lm_sb_acc}) vs "
                f"json=({sm_maj_sb},{sm_maj_bb},{sm_lm_sb})"
            )

    return {
        "passed": len(violations) == 0,
        "violations": violations,
        "std_ddof1_calls": std_calls,
        "dumps_allow_nan_false_calls": dumps_calls,
        "repeat_ignore_keys_count": len(_REPEAT_IGNORE_KEYS),
        "perturbed_diffs": perturbed_diffs,
        "bayescal_dir_monotonicity_probe": bayes_probe,
        "zero_param_floors": {
            "majority_sb_1x_acc": maj_sb_acc,
            "majority_bb_0k_acc": maj_bb_acc,
            "last_mention_sb_1x_acc": lm_sb_acc,
        },
    }


def main() -> None:
    enforce_strict_fp32()
    configure_determinism(209)
    enforce_strict_fp32()
    dev = set_device("cuda:0")

    gates = json.loads((PKG_DIR / "gates.json").read_text(encoding="utf-8"))
    train_smokes = {
        t: json.loads((V122_RESULTS_DIR / f"scale_train_{t}_seed_209_smoke.json").read_text(encoding="utf-8"))
        for t in TIERS
    }
    eval_smokes = {
        t: json.loads((V122_RESULTS_DIR / f"scale_eval_{t}_seed_209_smoke.json").read_text(encoding="utf-8"))
        for t in TIERS
    }
    smoke_summary = json.loads(SMOKE_SUMMARY_PATH.read_text(encoding="utf-8"))
    ds = load_v1_22_datasets(gates)

    checks = [
        ("law1_determinism_and_strict_fp32", lambda: check_law1_determinism_and_fp32()),
        ("law2_multihead_cuda_parity_and_repeat", lambda: check_law2_multihead_cuda_parity(dev)),
        ("law3_gate_s1_iso_non_emb_and_smoke_parity", lambda: check_law3_gate_s1_and_smoke_parity(gates, ds, train_smokes, dev)),
        ("law4_gate_s2_zero_leak_datasets_and_512_cap", lambda: check_law4_datasets_and_512_cap(gates, ds, train_smokes, eval_smokes)),
        ("law5_gate_s6_prepool_o1_invariance", lambda: check_law5_o1_invariance(gates, train_smokes, eval_smokes, dev)),
        ("law6_gate_s7_prepool_ast_causality_and_eig", lambda: check_law6_zero_scaffold_causality_and_eig(gates, ds, train_smokes, eval_smokes, smoke_summary, dev)),
        ("law7_baseline_sha256_370_intact", lambda: check_law7_baseline_sha256()),
        ("law8_ddof1_repeat_keys_allow_nan_honesty", lambda: check_law8_stats_and_scoped_honesty(gates, ds, train_smokes, eval_smokes, smoke_summary)),
    ]

    results: dict[str, Any] = {}
    for name, fn in checks:
        t0 = time.perf_counter()
        print(f"[Pre-Pool 1.22.1] Running {name}...", flush=True)
        res_i = fn()
        res_i["elapsed_s"] = float(time.perf_counter() - t0)
        results[name] = res_i
        print(
            f"[Pre-Pool 1.22.1] {name} -> {'PASS' if res_i['passed'] else 'FAIL'} "
            f"(violations={len(res_i['violations'])}, {res_i['elapsed_s']:.2f}s)",
            flush=True,
        )

    all_violations: list[str] = []
    for k, v in results.items():
        all_violations.extend(f"[{k}] {err}" for err in v["violations"])

    status = "PASS" if len(all_violations) == 0 else "FAIL"
    report = {
        "stage": "v1_22_scale_prepool_gatekeeper",
        "device_main": str(dev),
        "gpu_name_main": torch.cuda.get_device_name(dev),
        "public_beat_claim": False,
        "is_general_model": False,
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

    print(
        f"[Worker V Pre-Pool 1.22.1] overall_status={status} "
        f"laws={report['laws_passed']}/{report['laws_total']} "
        f"violations_count={report['violations_count']} -> {OUT_JSON_PATH}"
    )
    if all_violations:
        for err in all_violations:
            print("  VIOLATION:", err)
        sys.exit(1)
    sys.exit(0)


if __name__ == "__main__":
    main()
