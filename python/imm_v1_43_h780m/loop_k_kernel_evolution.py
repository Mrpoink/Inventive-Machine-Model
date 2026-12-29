"""IMM v1.43 Loop K Roofline Kernel Evolution (Gen-K0 .. Gen-K4) & G-LoopK Harness.

Implements:
  1. Strict Structural Governance:
     - Machine-checked `preflight_math_gen_k*.json` passing `validate_preflight_math_v143(...)`
       (exact HBM bytes/tok, FLOPs/tok, CTA count vs 48-SM RTX 5070 & 28-SM RTX 3060,
       VRAM budget <= 9,800 MiB, jacobian_spectral_norm_max <= 1.0, pd_cholesky_floor = 1e-4).
     - `verify_structural_ast_diff` gate rejecting scalar-only constant tweaks pre-GPU.
  2. Five Concrete Kernel Generations (valid Triton 3.x with tl.where, zero scalar `if` on tensors):
     - Gen-K0: Baseline Champion (v1.40 high-occupancy K2 + FusedChunkedLinearCE T_tile=512).
     - Gen-K1: High-Occupancy Sparse Top-2 Lazy-Clock K2 ((B*H_l1, N_subblocks) = 256 CTAs on
       H_780M: Stage 1 subblock affine summary -> Stage 2 O(8) prefix scan -> Stage 3 256-CTA
       parallel readout + 3-stage parallel backward, 0.0 drift on dormant booths).
     - Gen-K2: Fused RMSNorm + (L0, L1, Gate) QKV Megakernel (zero [M, D] x_norm HBM round-trip)
       & BF16 Tensor-Core K1 WY-Delta (4x16 block-triangular WY + tl.dot MMA tiles, d_head=64).
     - Gen-K3: Profiler-Guided Open Mutation Slot (`profile_h780m_hotspots()` + FusedTritonSwiGLU
       eliminating [B, T, 2*d_ff] HBM intermediate traffic with recomputation-lite backward).
     - Gen-K4: FP32-Adjoint High-Occupancy Kernel (`GenK4FP32AdjointSwiGLU` + `GenK4FP32AdjointK2`
       + `GenK4FusedRMSNormQKV` + `GenK4FP32AdjointBlock`) with BF16 TC forward, exact FP32
       backward tile recomputation & accumulators, scale-adaptive `1e-6 * tr(A)` SPD floor +
       `L L^T` resync, and `grad_ckpt_every=2` H_780M profiling (`bench-ckpt2`).
  3. G-LoopK Verification, Soak & Promotion Harness (`--mode parity-soak`, `--mode bench-h780m`,
     `--mode bench-ckpt2`, `--mode profile-hotspots`, `--smoke`) updating `kernel_evolution_ledger.json`.
"""

from __future__ import annotations

import argparse
import datetime as dt
import inspect
import json
import math
import os
from pathlib import Path
import random
import sqlite3
import sys
import textwrap
import time
from typing import Any
import uuid

_PYTHON_DIR = Path(__file__).resolve().parent.parent
if str(_PYTHON_DIR) not in sys.path:
    sys.path.insert(0, str(_PYTHON_DIR))

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
import torch.utils.checkpoint as cp

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False

from imm_v1_40_zero_crutch import EOS_ID, PAD_ID, VOCAB_SIZE_V140
from imm_v1_40_zero_crutch.models_1_40 import (
    BirthHeadV140,
    BlockwiseInt8AdamW,
    CausalConvRing6StemV140,
    _compute_birth_gates_and_pool,
    active_non_emb_params_v140,
    enforce_strict_fp32_v140,
)
from imm_v1_40_zero_crutch.triton_kernels_1_40 import (
    fused_chunk_l0_wy_delta,
    fused_sqrt_spd8_cholesky_l1,
    pack_tril8,
    unpack_tril8,
    unpack_tril8_grad,
)
from imm_v1_42_overnight.track_n2_roofline_kernels import (
    FusedChunkedLinearCE,
    _chol_8x8_torch,
    _estimate_tier_param_counts,
    _prepare_top2_inputs,
    _sparse_top2_pytorch_core,
    fused_rmsnorm,
    fused_rmsnorm_linear_split,
    sparse_top2_lazy_clock_k2_dense_ref,
)
from imm_v1_43_h780m import (
    DEFAULT_CAMPAIGN_DIR,
    H780M_MAX_TOTAL_PARAMS,
    H780M_MAX_VRAM_MIB,
    H780M_MIN_TOTAL_PARAMS,
    RTX_3060_HBM_GB_S,
    RTX_3060_SMS,
    RTX_5070_HBM_GB_S,
    RTX_5070_SMS,
    V143_VERSION,
)
from imm_v1_43_h780m.ast_zero_crutch_v143 import (
    scan_python_file_v143,
    validate_preflight_math_v143,
    verify_structural_ast_diff,
)

if _HAS_TRITON:
    from imm_v1_40_zero_crutch.triton_kernels_1_40 import (
        _k1_delta_bwd_kernel,
        _k1_dot,
        _k1_rot_bwd_kernel,
        _k2_chol_8x8,
        _k2_chol_8x8_bwd,
        _k2_llt_8x8,
        _k2_matmul_8x8,
        _tl_logsigmoid,
    )

SIGNED_BY_MODEL = "Gemini 4 Flash"
REPO_ROOT = Path(__file__).resolve().parent.parent.parent
PUBLIC_LEDGER_PATH = REPO_ROOT / "public" / "data" / "v1_43_h780m" / "kernel_evolution_ledger.json"

H780M_CONFIG: dict[str, Any] = {
    "tier": "H_780M",
    "target": 780_000_000,
    "band": [H780M_MIN_TOTAL_PARAMS, H780M_MAX_TOTAL_PARAMS],
    "d_model": 1536,
    "n_layers": 16,
    "l1_indices": [2, 5, 7, 10, 12, 15],
    "H_rot": 12,
    "H_delta": 12,
    "d_head": 64,
    "H_L1": 16,
    "n_booths": 16,
    "d_ff": 8832,
    "r_birth": 192,
    "lr_base": 0.0020,
    "grad_ckpt_every": 1,
    "batch_size": 2,
    "seq_len": 2048,
    "subblock_size": 256,
}

SMOKE_TEST_CONFIG: dict[str, Any] = {
    "tier": "H_SMOKE",
    "d_model": 128,
    "n_layers": 4,
    "l1_indices": [1, 3],
    "H_rot": 2,
    "H_delta": 2,
    "d_head": 32,
    "H_L1": 4,
    "n_booths": 8,
    "d_ff": 256,
    "r_birth": 16,
    "lr_base": 0.0025,
    "grad_ckpt_every": 1,
    "batch_size": 2,
    "seq_len": 64,
    "subblock_size": 16,
}

VALID_GENERATIONS: tuple[str, ...] = ("K0", "K1", "K2", "K3", "K4")


def _max_int(a: int, b: int) -> int:
    return a if a >= b else b


def _min_int(a: int, b: int) -> int:
    return a if a <= b else b


def _round_f(val: float, ndigits: int = 4) -> float:
    return float(f"{float(val):.{int(ndigits)}f}")


def _utc_now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        tmp.write_text(json.dumps(payload, indent=2, sort_keys=False) + "\n", encoding="utf-8")
        os.replace(tmp, path)
    except Exception:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        raise


def _configure_determinism(seed: int) -> None:
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
    enforce_strict_fp32_v140()


def _init_cuda_peak_stats(device: torch.device) -> None:
    """Initialize CUDA device context before resetting peak memory stats."""
    torch.cuda.set_device(device)
    _ = torch.empty((1,), device=device)
    torch.cuda.reset_peak_memory_stats(device)


# ==============================================================================
# 1. Gen-K1: High-Occupancy Sparse Top-2 Lazy-Clock K2 (256 CTAs on H_780M)
# ==============================================================================


if _HAS_TRITON:

    @triton.jit
    def _genk1_subblock_summary_kernel(
        V_ptr,
        TopIdx_ptr,
        GWrite_ptr,
        ZErase_ptr,
        Valid_ptr,
        A_mu_ptr,
        B_mu_ptr,
        Gam_sub_ptr,
        M0_sub_ptr,
        V1_sub_ptr,
        S2_sub_ptr,
        Touched_ptr,
        stride_vb,
        stride_vt,
        stride_vh,
        stride_vd,
        stride_kb,
        stride_kt,
        stride_kh,
        stride_kk,
        stride_valb,
        stride_valt,
        stride_sb,
        stride_ss,
        stride_sh,
        stride_sn,
        stride_v1d,
        stride_m0i,
        stride_m0j,
        T_len,
        H_L1,
        SUBBLOCK_SIZE: tl.constexpr,
        LAMBDA_MIN: tl.constexpr,
    ):
        """Stage 1 (grid=(B*H_l1, N_subblocks)): Parallel chunk-local sparse Top-2 affine summary."""
        pid_bh = tl.program_id(0)
        pid_s = tl.program_id(1)
        pid_b = pid_bh // H_L1
        pid_h = pid_bh % H_L1

        offs_d = tl.arange(0, 8)
        row_i = offs_d[:, None]
        col_j = offs_d[None, :]
        is_diag = row_i == col_j
        eye_f = tl.where(is_diag, 1.0, 0.0)

        sub_base = pid_b * stride_sb + pid_s * stride_ss + pid_h * stride_sh
        t_start = pid_s * SUBBLOCK_SIZE

        for t_rel in range(0, SUBBLOCK_SIZE):
            t = t_start + t_rel
            t_in = t < T_len
            safe_t = tl.where(t_in, t, 0)
            t_valid = t_in & (
                tl.load(Valid_ptr + pid_b * stride_valb + safe_t * stride_valt).to(tl.int32) > 0
            )
            mask_1d = (offs_d >= 0) & t_valid
            mask_2d = ((row_i >= 0) & (col_j >= 0)) & t_valid

            vt = tl.load(
                V_ptr + pid_b * stride_vb + safe_t * stride_vt + pid_h * stride_vh + offs_d * stride_vd,
                mask=mask_1d,
                other=0.0,
            ).to(tl.float32)

            k_base = pid_b * stride_kb + safe_t * stride_kt + pid_h * stride_kh
            idx0 = tl.load(TopIdx_ptr + k_base + 0 * stride_kk, mask=t_in, other=0).to(tl.int32)
            idx1 = tl.load(TopIdx_ptr + k_base + 1 * stride_kk, mask=t_in, other=0).to(tl.int32)
            gw0 = tl.load(GWrite_ptr + k_base + 0 * stride_kk, mask=t_in, other=0.0).to(tl.float32)
            gw1 = tl.load(GWrite_ptr + k_base + 1 * stride_kk, mask=t_in, other=0.0).to(tl.float32)
            ze0 = tl.load(ZErase_ptr + k_base + 0 * stride_kk, mask=t_in, other=0.0).to(tl.float32)
            ze1 = tl.load(ZErase_ptr + k_base + 1 * stride_kk, mask=t_in, other=0.0).to(tl.float32)

            # Slot 0 (only routed slot idx0 read/written; 0 writes when !t_valid)
            off0 = sub_base + idx0 * stride_sn
            a0 = tl.load(A_mu_ptr + off0, mask=t_valid, other=1.0).to(tl.float32)
            b0 = tl.load(B_mu_ptr + off0 * stride_v1d + offs_d, mask=mask_1d, other=0.0).to(tl.float32)
            gs0 = tl.load(Gam_sub_ptr + off0, mask=t_valid, other=1.0).to(tl.float32)
            m0_0 = tl.load(
                M0_sub_ptr + off0 * stride_m0i + row_i * stride_m0j + col_j, mask=mask_2d, other=0.0
            ).to(tl.float32)
            v1_0 = tl.load(V1_sub_ptr + off0 * stride_v1d + offs_d, mask=mask_1d, other=0.0).to(tl.float32)
            s2_0 = tl.load(S2_sub_ptr + off0, mask=t_valid, other=0.0).to(tl.float32)

            sp_ze0 = tl.where(ze0 > 20.0, ze0, tl.log(1.0 + tl.exp(ze0)))
            gam0 = tl.exp(-sp_ze0 * gw0)
            r0 = vt - b0
            a0_n = (1.0 - gw0) * a0
            b0_n = b0 + gw0 * r0
            gs0_n = gam0 * gs0
            m0_0_n = gam0 * m0_0 + gw0 * (r0[:, None] * r0[None, :]) + (1.0 - gam0) * LAMBDA_MIN * eye_f
            v1_0_n = gam0 * v1_0 + gw0 * a0 * r0
            s2_0_n = gam0 * s2_0 + gw0 * a0 * a0

            tl.store(A_mu_ptr + off0, a0_n, mask=t_valid)
            tl.store(B_mu_ptr + off0 * stride_v1d + offs_d, b0_n, mask=mask_1d)
            tl.store(Gam_sub_ptr + off0, gs0_n, mask=t_valid)
            tl.store(M0_sub_ptr + off0 * stride_m0i + row_i * stride_m0j + col_j, m0_0_n, mask=mask_2d)
            tl.store(V1_sub_ptr + off0 * stride_v1d + offs_d, v1_0_n, mask=mask_1d)
            tl.store(S2_sub_ptr + off0, s2_0_n, mask=t_valid)
            tl.store(Touched_ptr + off0, 1, mask=t_valid)

            # Slot 1 (only routed slot idx1 read/written; 0 writes when !t_valid)
            off1 = sub_base + idx1 * stride_sn
            a1 = tl.load(A_mu_ptr + off1, mask=t_valid, other=1.0).to(tl.float32)
            b1 = tl.load(B_mu_ptr + off1 * stride_v1d + offs_d, mask=mask_1d, other=0.0).to(tl.float32)
            gs1 = tl.load(Gam_sub_ptr + off1, mask=t_valid, other=1.0).to(tl.float32)
            m0_1 = tl.load(
                M0_sub_ptr + off1 * stride_m0i + row_i * stride_m0j + col_j, mask=mask_2d, other=0.0
            ).to(tl.float32)
            v1_1 = tl.load(V1_sub_ptr + off1 * stride_v1d + offs_d, mask=mask_1d, other=0.0).to(tl.float32)
            s2_1 = tl.load(S2_sub_ptr + off1, mask=t_valid, other=0.0).to(tl.float32)

            sp_ze1 = tl.where(ze1 > 20.0, ze1, tl.log(1.0 + tl.exp(ze1)))
            gam1 = tl.exp(-sp_ze1 * gw1)
            r1 = vt - b1
            a1_n = (1.0 - gw1) * a1
            b1_n = b1 + gw1 * r1
            gs1_n = gam1 * gs1
            m0_1_n = gam1 * m0_1 + gw1 * (r1[:, None] * r1[None, :]) + (1.0 - gam1) * LAMBDA_MIN * eye_f
            v1_1_n = gam1 * v1_1 + gw1 * a1 * r1
            s2_1_n = gam1 * s2_1 + gw1 * a1 * a1

            tl.store(A_mu_ptr + off1, a1_n, mask=t_valid)
            tl.store(B_mu_ptr + off1 * stride_v1d + offs_d, b1_n, mask=mask_1d)
            tl.store(Gam_sub_ptr + off1, gs1_n, mask=t_valid)
            tl.store(M0_sub_ptr + off1 * stride_m0i + row_i * stride_m0j + col_j, m0_1_n, mask=mask_2d)
            tl.store(V1_sub_ptr + off1 * stride_v1d + offs_d, v1_1_n, mask=mask_1d)
            tl.store(S2_sub_ptr + off1, s2_1_n, mask=t_valid)
            tl.store(Touched_ptr + off1, 1, mask=t_valid)

    @triton.jit
    def _genk1_prefix_scan_fwd_kernel(
        Mu0_ptr,
        L0_ptr,
        A_mu_ptr,
        B_mu_ptr,
        Gam_sub_ptr,
        M0_sub_ptr,
        V1_sub_ptr,
        S2_sub_ptr,
        Touched_ptr,
        Mu_ckpt_ptr,
        L_ckpt_ptr,
        L_end_ckpt_ptr,
        Mu_final_ptr,
        L_final_ptr,
        stride_m0b,
        stride_m0h,
        stride_m0n,
        stride_m0d,
        stride_l0b,
        stride_l0h,
        stride_l0n,
        stride_l0p,
        stride_sb,
        stride_ss,
        stride_sh,
        stride_sn,
        stride_v1d,
        stride_m0i,
        stride_m0j,
        H_L1,
        n_subblocks,
        APPLY_SOFTPLUS: tl.constexpr,
    ):
        """Stage 2 (grid=(B*H_l1, N_booths)): O(N_subblocks) exact prefix scan across chunk boundaries."""
        pid_bh = tl.program_id(0)
        pid_n = tl.program_id(1)
        pid_b = pid_bh // H_L1
        pid_h = pid_bh % H_L1

        offs_d = tl.arange(0, 8)
        row_i = offs_d[:, None]
        col_j = offs_d[None, :]
        is_diag = row_i == col_j
        is_strict_lower = row_i > col_j
        is_tril = row_i >= col_j
        pack_idx = tl.where(is_diag, row_i, 8 + (row_i * (row_i - 1)) // 2 + col_j)

        mu_base = pid_b * stride_m0b + pid_h * stride_m0h + pid_n * stride_m0n
        mu_cur = tl.load(Mu0_ptr + mu_base + offs_d * stride_m0d).to(tl.float32)

        l_base = pid_b * stride_l0b + pid_h * stride_l0h + pid_n * stride_l0n
        l_raw = tl.load(L0_ptr + l_base + pack_idx * stride_l0p, mask=is_tril, other=0.0).to(tl.float32)
        if APPLY_SOFTPLUS:
            l_diag = tl.where(l_raw > 20.0, l_raw, tl.log(1.0 + tl.exp(l_raw))) + 1e-5
        else:
            l_diag = tl.where(l_raw > 1e-5, l_raw, 1e-5)
        L_cur = tl.where(is_diag, l_diag, tl.where(is_strict_lower, l_raw, 0.0))
        A_cur = _k2_llt_8x8(L_cur, offs_d)

        for s in range(0, n_subblocks):
            off_s = pid_b * stride_sb + s * stride_ss + pid_h * stride_sh + pid_n * stride_sn
            tl.store(Mu_ckpt_ptr + off_s * stride_v1d + offs_d, mu_cur)
            tl.store(L_ckpt_ptr + off_s * stride_m0i + row_i * stride_m0j + col_j, L_cur)

            t_flag = tl.load(Touched_ptr + off_s).to(tl.int32) > 0
            a_s = tl.load(A_mu_ptr + off_s).to(tl.float32)
            b_s = tl.load(B_mu_ptr + off_s * stride_v1d + offs_d).to(tl.float32)
            gs_s = tl.load(Gam_sub_ptr + off_s).to(tl.float32)
            m0_s = tl.load(M0_sub_ptr + off_s * stride_m0i + row_i * stride_m0j + col_j).to(tl.float32)
            v1_s = tl.load(V1_sub_ptr + off_s * stride_v1d + offs_d).to(tl.float32)
            s2_s = tl.load(S2_sub_ptr + off_s).to(tl.float32)

            mu_next = a_s * mu_cur + b_s
            cross = v1_s[:, None] * mu_cur[None, :] + mu_cur[:, None] * v1_s[None, :]
            quad = s2_s * (mu_cur[:, None] * mu_cur[None, :])
            A_next = gs_s * A_cur + m0_s - cross + quad
            A_next = 0.5 * (A_next + tl.trans(A_next))
            # Scale-adaptive FP32 cancellation guard (only engages above FP32 rounding floor on extreme spikes)
            tr_next = tl.sum(tl.where(is_diag, tl.maximum(A_next, 0.0), 0.0))
            jitter_rel = 1e-6 * tr_next
            A_next = A_next + tl.where(is_diag, tl.maximum(jitter_rel, 1e-7), 0.0)
            L_next = _k2_chol_8x8(A_next, offs_d)
            A_next_spd = _k2_llt_8x8(L_next, offs_d)

            mu_cur = tl.where(t_flag, mu_next, mu_cur)
            A_cur = tl.where(t_flag, A_next_spd, A_cur)
            L_cur = tl.where(t_flag, L_next, L_cur)
            tl.store(L_end_ckpt_ptr + off_s * stride_m0i + row_i * stride_m0j + col_j, L_cur)

        tl.store(Mu_final_ptr + mu_base + offs_d * stride_m0d, mu_cur)
        tl.store(L_final_ptr + l_base + pack_idx * stride_l0p, L_cur, mask=is_tril)

    @triton.jit
    def _genk1_subblock_readout_fwd_kernel(
        V_ptr,
        TopIdx_ptr,
        GWrite_ptr,
        ZErase_ptr,
        PBias_ptr,
        Valid_ptr,
        Mu_sub_ptr,
        L_sub_ptr,
        Mu_in_hist_ptr,
        L_in_hist_ptr,
        L_aft_hist_ptr,
        Out_ro_ptr,
        Out_dl_ptr,
        Out_mh_ptr,
        stride_vb,
        stride_vt,
        stride_vh,
        stride_vd,
        stride_kb,
        stride_kt,
        stride_kh,
        stride_kk,
        stride_valb,
        stride_valt,
        stride_ms_b,
        stride_ms_s,
        stride_ms_h,
        stride_ms_n,
        stride_ms_d,
        stride_ls_b,
        stride_ls_s,
        stride_ls_h,
        stride_ls_n,
        stride_ls_i,
        stride_ls_j,
        stride_mh_b,
        stride_mh_t,
        stride_mh_h,
        stride_mh_k,
        stride_mh_d,
        stride_lh_b,
        stride_lh_t,
        stride_lh_h,
        stride_lh_k,
        stride_lh_i,
        stride_lh_j,
        stride_ob,
        stride_ot,
        stride_oh,
        stride_od,
        stride_sb,
        stride_st,
        stride_sh,
        T_len,
        H_L1,
        SUBBLOCK_SIZE: tl.constexpr,
        LAMBDA_MIN: tl.constexpr,
    ):
        """Stage 3 (grid=(B*H_l1, N_subblocks)): Parallel 256-CTA readout touching ONLY 2 routed booths."""
        pid_bh = tl.program_id(0)
        pid_s = tl.program_id(1)
        pid_b = pid_bh // H_L1
        pid_h = pid_bh % H_L1

        offs_d = tl.arange(0, 8)
        row_i = offs_d[:, None]
        col_j = offs_d[None, :]
        is_diag = row_i == col_j

        mw_base = pid_b * stride_ms_b + pid_s * stride_ms_s + pid_h * stride_ms_h
        lw_base = pid_b * stride_ls_b + pid_s * stride_ls_s + pid_h * stride_ls_h
        t_start = pid_s * SUBBLOCK_SIZE

        for t_rel in range(0, SUBBLOCK_SIZE):
            t = t_start + t_rel
            t_in = t < T_len
            safe_t = tl.where(t_in, t, 0)
            t_valid = t_in & (
                tl.load(Valid_ptr + pid_b * stride_valb + safe_t * stride_valt).to(tl.int32) > 0
            )
            mask_in_1d = (offs_d >= 0) & t_in
            mask_in_2d = ((row_i >= 0) & (col_j >= 0)) & t_in
            mask_v_1d = (offs_d >= 0) & t_valid
            mask_v_2d = ((row_i >= 0) & (col_j >= 0)) & t_valid

            vt = tl.load(
                V_ptr + pid_b * stride_vb + safe_t * stride_vt + pid_h * stride_vh + offs_d * stride_vd,
                mask=mask_in_1d,
                other=0.0,
            ).to(tl.float32)

            k_base = pid_b * stride_kb + safe_t * stride_kt + pid_h * stride_kh
            idx0 = tl.load(TopIdx_ptr + k_base + 0 * stride_kk, mask=t_in, other=0).to(tl.int32)
            idx1 = tl.load(TopIdx_ptr + k_base + 1 * stride_kk, mask=t_in, other=0).to(tl.int32)
            gw0 = tl.load(GWrite_ptr + k_base + 0 * stride_kk, mask=t_in, other=0.0).to(tl.float32)
            gw1 = tl.load(GWrite_ptr + k_base + 1 * stride_kk, mask=t_in, other=0.0).to(tl.float32)
            ze0 = tl.load(ZErase_ptr + k_base + 0 * stride_kk, mask=t_in, other=0.0).to(tl.float32)
            ze1 = tl.load(ZErase_ptr + k_base + 1 * stride_kk, mask=t_in, other=0.0).to(tl.float32)
            pb0 = tl.load(PBias_ptr + k_base + 0 * stride_kk, mask=t_in, other=0.0).to(tl.float32)
            pb1 = tl.load(PBias_ptr + k_base + 1 * stride_kk, mask=t_in, other=0.0).to(tl.float32)

            # Booth 0
            mu0 = tl.load(
                Mu_sub_ptr + mw_base + idx0 * stride_ms_n + offs_d * stride_ms_d, mask=mask_in_1d, other=0.0
            ).to(tl.float32)
            L0 = tl.load(
                L_sub_ptr + lw_base + idx0 * stride_ls_n + row_i * stride_ls_i + col_j * stride_ls_j,
                mask=mask_in_2d,
                other=0.0,
            ).to(tl.float32)
            mh_base0 = pid_b * stride_mh_b + safe_t * stride_mh_t + pid_h * stride_mh_h + 0 * stride_mh_k
            lh_base0 = pid_b * stride_lh_b + safe_t * stride_lh_t + pid_h * stride_lh_h + 0 * stride_lh_k
            tl.store(Mu_in_hist_ptr + mh_base0 + offs_d * stride_mh_d, mu0, mask=mask_in_1d)
            tl.store(L_in_hist_ptr + lh_base0 + row_i * stride_lh_i + col_j * stride_lh_j, L0, mask=mask_in_2d)

            diag_b0 = tl.sum(tl.where(is_diag, L0, 0.0), axis=1)
            err0 = vt - mu0
            wh0 = tl.sum(L0 * err0[:, None], axis=0)
            mahal0 = tl.sum(wh0 * wh0)
            sp_ze0 = tl.where(ze0 > 20.0, ze0, tl.log(1.0 + tl.exp(ze0)))
            gam0 = tl.exp(-sp_ze0 * gw0)
            LLT0 = _k2_llt_8x8(L0, offs_d)
            A0 = (
                gam0 * LLT0
                + gw0 * (err0[:, None] * err0[None, :])
                + tl.where(is_diag, (1.0 - gam0) * LAMBDA_MIN, 0.0)
            )
            L0_new = _k2_chol_8x8(A0, offs_d)
            mu0_new = mu0 + gw0 * err0
            L0_out = tl.where(t_valid, L0_new, L0)
            mu0_out = tl.where(t_valid, mu0_new, mu0)
            tl.store(L_aft_hist_ptr + lh_base0 + row_i * stride_lh_i + col_j * stride_lh_j, L0_out, mask=mask_in_2d)
            tl.store(Mu_sub_ptr + mw_base + idx0 * stride_ms_n + offs_d * stride_ms_d, mu0_out, mask=mask_v_1d)
            tl.store(
                L_sub_ptr + lw_base + idx0 * stride_ls_n + row_i * stride_ls_i + col_j * stride_ls_j,
                L0_out,
                mask=mask_v_2d,
            )
            diag_a0 = tl.sum(tl.where(is_diag, L0_out, 0.0), axis=1)
            dlb0 = 2.0 * tl.sum(tl.log(tl.maximum(diag_a0, 1e-24)) - tl.log(tl.maximum(diag_b0, 1e-24)))

            # Booth 1
            mu1 = tl.load(
                Mu_sub_ptr + mw_base + idx1 * stride_ms_n + offs_d * stride_ms_d, mask=mask_in_1d, other=0.0
            ).to(tl.float32)
            L1 = tl.load(
                L_sub_ptr + lw_base + idx1 * stride_ls_n + row_i * stride_ls_i + col_j * stride_ls_j,
                mask=mask_in_2d,
                other=0.0,
            ).to(tl.float32)
            mh_base1 = pid_b * stride_mh_b + safe_t * stride_mh_t + pid_h * stride_mh_h + 1 * stride_mh_k
            lh_base1 = pid_b * stride_lh_b + safe_t * stride_lh_t + pid_h * stride_lh_h + 1 * stride_lh_k
            tl.store(Mu_in_hist_ptr + mh_base1 + offs_d * stride_mh_d, mu1, mask=mask_in_1d)
            tl.store(L_in_hist_ptr + lh_base1 + row_i * stride_lh_i + col_j * stride_lh_j, L1, mask=mask_in_2d)

            diag_b1 = tl.sum(tl.where(is_diag, L1, 0.0), axis=1)
            err1 = vt - mu1
            wh1 = tl.sum(L1 * err1[:, None], axis=0)
            mahal1 = tl.sum(wh1 * wh1)
            sp_ze1 = tl.where(ze1 > 20.0, ze1, tl.log(1.0 + tl.exp(ze1)))
            gam1 = tl.exp(-sp_ze1 * gw1)
            LLT1 = _k2_llt_8x8(L1, offs_d)
            A1 = (
                gam1 * LLT1
                + gw1 * (err1[:, None] * err1[None, :])
                + tl.where(is_diag, (1.0 - gam1) * LAMBDA_MIN, 0.0)
            )
            L1_new = _k2_chol_8x8(A1, offs_d)
            mu1_new = mu1 + gw1 * err1
            L1_out = tl.where(t_valid, L1_new, L1)
            mu1_out = tl.where(t_valid, mu1_new, mu1)
            tl.store(L_aft_hist_ptr + lh_base1 + row_i * stride_lh_i + col_j * stride_lh_j, L1_out, mask=mask_in_2d)
            tl.store(Mu_sub_ptr + mw_base + idx1 * stride_ms_n + offs_d * stride_ms_d, mu1_out, mask=mask_v_1d)
            tl.store(
                L_sub_ptr + lw_base + idx1 * stride_ls_n + row_i * stride_ls_i + col_j * stride_ls_j,
                L1_out,
                mask=mask_v_2d,
            )
            diag_a1 = tl.sum(tl.where(is_diag, L1_out, 0.0), axis=1)
            dlb1 = 2.0 * tl.sum(tl.log(tl.maximum(diag_a1, 1e-24)) - tl.log(tl.maximum(diag_b1, 1e-24)))

            # Readout over the 2 routed booths
            s0 = -0.5 * mahal0 + pb0
            s1 = -0.5 * mahal1 + pb1
            s_max = tl.maximum(s0, s1)
            e0 = tl.exp(s0 - s_max)
            e1 = tl.exp(s1 - s_max)
            inv_esum = 1.0 / (e0 + e1)
            pr0 = e0 * inv_esum
            pr1 = e1 * inv_esum

            ro_mu = pr0 * mu0_out + pr1 * mu1_out
            ro_dg = pr0 * diag_a0 + pr1 * diag_a1
            mh_t = pr0 * mahal0 + pr1 * mahal1
            gw_sum = gw0 + gw1 + 1e-8
            dl_t = (gw0 * dlb0 + gw1 * dlb1) / gw_sum

            o_base = pid_b * stride_ob + safe_t * stride_ot + pid_h * stride_oh
            tl.store(Out_ro_ptr + o_base + offs_d * stride_od, tl.where(t_valid, ro_mu, 0.0), mask=mask_in_1d)
            tl.store(
                Out_ro_ptr + o_base + (8 + offs_d) * stride_od,
                tl.where(t_valid, ro_dg, 0.0),
                mask=mask_in_1d,
            )
            s_ptr = pid_b * stride_sb + safe_t * stride_st + pid_h * stride_sh
            tl.store(Out_dl_ptr + s_ptr, tl.where(t_valid, dl_t, 0.0), mask=t_in)
            tl.store(Out_mh_ptr + s_ptr, tl.where(t_valid, mh_t, 0.0), mask=t_in)

    @triton.jit
    def _genk1_subblock_bwd_kernel(
        V_ptr,
        TopIdx_ptr,
        GWrite_ptr,
        ZErase_ptr,
        PBias_ptr,
        Valid_ptr,
        Mu_in_hist_ptr,
        L_in_hist_ptr,
        L_aft_hist_ptr,
        dOut_ro_ptr,
        dOut_dl_ptr,
        dOut_mh_ptr,
        dMu_sub_ptr,
        dL_sub_ptr,
        dV_ptr,
        dGWrite_ptr,
        dZErase_ptr,
        dPBias_ptr,
        stride_vb,
        stride_vt,
        stride_vh,
        stride_vd,
        stride_kb,
        stride_kt,
        stride_kh,
        stride_kk,
        stride_valb,
        stride_valt,
        stride_ms_b,
        stride_ms_s,
        stride_ms_h,
        stride_ms_n,
        stride_ms_d,
        stride_ls_b,
        stride_ls_s,
        stride_ls_h,
        stride_ls_n,
        stride_ls_i,
        stride_ls_j,
        stride_mh_b,
        stride_mh_t,
        stride_mh_h,
        stride_mh_k,
        stride_mh_d,
        stride_lh_b,
        stride_lh_t,
        stride_lh_h,
        stride_lh_k,
        stride_lh_i,
        stride_lh_j,
        stride_ob,
        stride_ot,
        stride_oh,
        stride_od,
        stride_sb,
        stride_st,
        stride_sh,
        T_len,
        H_L1,
        SUBBLOCK_SIZE: tl.constexpr,
        LAMBDA_MIN: tl.constexpr,
        EMIT_INPUT_GRADS: tl.constexpr,
    ):
        """Stage B1 / B3 (grid=(B*H_l1, N_subblocks)): Parallel reverse subblock adjoint."""
        pid_bh = tl.program_id(0)
        pid_s = tl.program_id(1)
        pid_b = pid_bh // H_L1
        pid_h = pid_bh % H_L1

        offs_d = tl.arange(0, 8)
        row_i = offs_d[:, None]
        col_j = offs_d[None, :]
        is_diag = row_i == col_j
        is_tril = row_i >= col_j

        mw_base = pid_b * stride_ms_b + pid_s * stride_ms_s + pid_h * stride_ms_h
        lw_base = pid_b * stride_ls_b + pid_s * stride_ls_s + pid_h * stride_ls_h
        t_start = pid_s * SUBBLOCK_SIZE

        for t_rel_rev in range(0, SUBBLOCK_SIZE):
            t = t_start + (SUBBLOCK_SIZE - 1 - t_rel_rev)
            t_in = t < T_len
            safe_t = tl.where(t_in, t, 0)
            t_valid = t_in & (
                tl.load(Valid_ptr + pid_b * stride_valb + safe_t * stride_valt).to(tl.int32) > 0
            )
            mask_in_1d = (offs_d >= 0) & t_in
            mask_in_2d = ((row_i >= 0) & (col_j >= 0)) & t_in
            mask_v_1d = (offs_d >= 0) & t_valid
            mask_v_2d = ((row_i >= 0) & (col_j >= 0)) & t_valid

            vt = tl.load(
                V_ptr + pid_b * stride_vb + safe_t * stride_vt + pid_h * stride_vh + offs_d * stride_vd,
                mask=mask_in_1d,
                other=0.0,
            ).to(tl.float32)

            k_base = pid_b * stride_kb + safe_t * stride_kt + pid_h * stride_kh
            idx0 = tl.load(TopIdx_ptr + k_base + 0 * stride_kk, mask=t_in, other=0).to(tl.int32)
            idx1 = tl.load(TopIdx_ptr + k_base + 1 * stride_kk, mask=t_in, other=0).to(tl.int32)
            gw0 = tl.load(GWrite_ptr + k_base + 0 * stride_kk, mask=t_in, other=0.0).to(tl.float32)
            gw1 = tl.load(GWrite_ptr + k_base + 1 * stride_kk, mask=t_in, other=0.0).to(tl.float32)
            ze0 = tl.load(ZErase_ptr + k_base + 0 * stride_kk, mask=t_in, other=0.0).to(tl.float32)
            ze1 = tl.load(ZErase_ptr + k_base + 1 * stride_kk, mask=t_in, other=0.0).to(tl.float32)
            pb0 = tl.load(PBias_ptr + k_base + 0 * stride_kk, mask=t_in, other=0.0).to(tl.float32)
            pb1 = tl.load(PBias_ptr + k_base + 1 * stride_kk, mask=t_in, other=0.0).to(tl.float32)

            mh_base0 = pid_b * stride_mh_b + safe_t * stride_mh_t + pid_h * stride_mh_h + 0 * stride_mh_k
            lh_base0 = pid_b * stride_lh_b + safe_t * stride_lh_t + pid_h * stride_lh_h + 0 * stride_lh_k
            mu0 = tl.load(Mu_in_hist_ptr + mh_base0 + offs_d * stride_mh_d, mask=mask_in_1d, other=0.0).to(tl.float32)
            L0 = tl.load(
                L_in_hist_ptr + lh_base0 + row_i * stride_lh_i + col_j * stride_lh_j, mask=mask_in_2d, other=0.0
            ).to(tl.float32)
            L0_aft = tl.load(
                L_aft_hist_ptr + lh_base0 + row_i * stride_lh_i + col_j * stride_lh_j, mask=mask_in_2d, other=0.0
            ).to(tl.float32)

            mh_base1 = pid_b * stride_mh_b + safe_t * stride_mh_t + pid_h * stride_mh_h + 1 * stride_mh_k
            lh_base1 = pid_b * stride_lh_b + safe_t * stride_lh_t + pid_h * stride_lh_h + 1 * stride_lh_k
            mu1 = tl.load(Mu_in_hist_ptr + mh_base1 + offs_d * stride_mh_d, mask=mask_in_1d, other=0.0).to(tl.float32)
            L1 = tl.load(
                L_in_hist_ptr + lh_base1 + row_i * stride_lh_i + col_j * stride_lh_j, mask=mask_in_2d, other=0.0
            ).to(tl.float32)
            L1_aft = tl.load(
                L_aft_hist_ptr + lh_base1 + row_i * stride_lh_i + col_j * stride_lh_j, mask=mask_in_2d, other=0.0
            ).to(tl.float32)

            diag_b0 = tl.maximum(tl.sum(tl.where(is_diag, L0, 0.0), axis=1), 1e-24)
            diag_a0 = tl.maximum(tl.sum(tl.where(is_diag, L0_aft, 0.0), axis=1), 1e-24)
            err0 = vt - mu0
            wh0 = tl.sum(L0 * err0[:, None], axis=0)
            mahal0 = tl.sum(wh0 * wh0)
            mu0_aft = mu0 + gw0 * err0
            sp_ze0 = tl.where(ze0 > 20.0, ze0, tl.log(1.0 + tl.exp(ze0)))
            sig_ze0 = tl.sigmoid(ze0)
            gam0 = tl.exp(-sp_ze0 * gw0)
            dlb0 = 2.0 * tl.sum(tl.log(diag_a0) - tl.log(diag_b0))

            diag_b1 = tl.maximum(tl.sum(tl.where(is_diag, L1, 0.0), axis=1), 1e-24)
            diag_a1 = tl.maximum(tl.sum(tl.where(is_diag, L1_aft, 0.0), axis=1), 1e-24)
            err1 = vt - mu1
            wh1 = tl.sum(L1 * err1[:, None], axis=0)
            mahal1 = tl.sum(wh1 * wh1)
            mu1_aft = mu1 + gw1 * err1
            sp_ze1 = tl.where(ze1 > 20.0, ze1, tl.log(1.0 + tl.exp(ze1)))
            sig_ze1 = tl.sigmoid(ze1)
            gam1 = tl.exp(-sp_ze1 * gw1)
            dlb1 = 2.0 * tl.sum(tl.log(diag_a1) - tl.log(diag_b1))

            s0 = -0.5 * mahal0 + pb0
            s1 = -0.5 * mahal1 + pb1
            s_max = tl.maximum(s0, s1)
            e0 = tl.exp(s0 - s_max)
            e1 = tl.exp(s1 - s_max)
            inv_esum = 1.0 / (e0 + e1)
            pr0 = e0 * inv_esum
            pr1 = e1 * inv_esum

            o_base = pid_b * stride_ob + safe_t * stride_ot + pid_h * stride_oh
            s_ptr = pid_b * stride_sb + safe_t * stride_st + pid_h * stride_sh
            d_ro_mu = tl.where(
                t_valid,
                tl.load(dOut_ro_ptr + o_base + offs_d * stride_od, mask=mask_in_1d, other=0.0).to(tl.float32),
                0.0,
            )
            d_ro_dg = tl.where(
                t_valid,
                tl.load(dOut_ro_ptr + o_base + (8 + offs_d) * stride_od, mask=mask_in_1d, other=0.0).to(tl.float32),
                0.0,
            )
            d_dl_t = tl.where(t_valid, tl.load(dOut_dl_ptr + s_ptr, mask=t_in, other=0.0).to(tl.float32), 0.0)
            d_mh_t = tl.where(t_valid, tl.load(dOut_mh_ptr + s_ptr, mask=t_in, other=0.0).to(tl.float32), 0.0)

            d_pr0 = tl.sum(d_ro_mu * mu0_aft) + tl.sum(d_ro_dg * diag_a0) + d_mh_t * mahal0
            d_pr1 = tl.sum(d_ro_mu * mu1_aft) + tl.sum(d_ro_dg * diag_a1) + d_mh_t * mahal1
            mean_dpr = pr0 * d_pr0 + pr1 * d_pr1
            d_s0 = pr0 * (d_pr0 - mean_dpr)
            d_s1 = pr1 * (d_pr1 - mean_dpr)
            d_mhb0 = d_mh_t * pr0 - 0.5 * d_s0
            d_mhb1 = d_mh_t * pr1 - 0.5 * d_s1

            gw_sum = gw0 + gw1 + 1e-8
            dl_t_val = (gw0 * dlb0 + gw1 * dlb1) / gw_sum
            d_dlb0 = d_dl_t * (gw0 / gw_sum)
            d_dlb1 = d_dl_t * (gw1 / gw_sum)
            d_gw_dl0 = d_dl_t * (dlb0 - dl_t_val) / gw_sum
            d_gw_dl1 = d_dl_t * (dlb1 - dl_t_val) / gw_sum

            # Booth 0
            dmu_cur0 = tl.load(
                dMu_sub_ptr + mw_base + idx0 * stride_ms_n + offs_d * stride_ms_d, mask=mask_in_1d, other=0.0
            ).to(tl.float32)
            dL_cur0 = tl.load(
                dL_sub_ptr + lw_base + idx0 * stride_ls_n + row_i * stride_ls_i + col_j * stride_ls_j,
                mask=mask_in_2d,
                other=0.0,
            ).to(tl.float32)
            dL_cur0 = tl.where(is_tril, dL_cur0, 0.0)
            d_mu_eff0 = dmu_cur0 + pr0 * d_ro_mu
            d_dg_aft0 = pr0 * d_ro_dg + (2.0 * d_dlb0) / diag_a0
            d_L_aft0 = dL_cur0 + tl.where(is_diag, d_dg_aft0[:, None], 0.0)
            dA0 = _k2_chol_8x8_bwd(L0_aft, d_L_aft0, offs_d)
            dA0_L = _k2_matmul_8x8(dA0, L0, offs_d)
            dA0_err = tl.sum(dA0 * err0[None, :], axis=1)
            d_gam0 = tl.sum(dA0_L * L0) - LAMBDA_MIN * tl.sum(tl.where(is_diag, dA0, 0.0))
            d_gw0 = tl.sum(d_mu_eff0 * err0) + tl.sum(err0 * dA0_err) - sp_ze0 * gam0 * d_gam0 + d_gw_dl0
            d_ze0 = -sig_ze0 * gw0 * gam0 * d_gam0
            d_wh0 = 2.0 * d_mhb0 * wh0
            d_err0 = gw0 * d_mu_eff0 + 2.0 * gw0 * dA0_err + tl.sum(L0 * d_wh0[None, :], axis=1)
            dL0_prev = tl.where(
                is_tril, 2.0 * gam0 * dA0_L + err0[:, None] * d_wh0[None, :], 0.0
            ) - tl.where(is_diag, ((2.0 * d_dlb0) / diag_b0)[:, None], 0.0)
            dmu0_prev = d_mu_eff0 - d_err0
            tl.store(
                dMu_sub_ptr + mw_base + idx0 * stride_ms_n + offs_d * stride_ms_d, dmu0_prev, mask=mask_v_1d
            )
            tl.store(
                dL_sub_ptr + lw_base + idx0 * stride_ls_n + row_i * stride_ls_i + col_j * stride_ls_j,
                dL0_prev,
                mask=mask_v_2d,
            )

            # Booth 1
            dmu_cur1 = tl.load(
                dMu_sub_ptr + mw_base + idx1 * stride_ms_n + offs_d * stride_ms_d, mask=mask_in_1d, other=0.0
            ).to(tl.float32)
            dL_cur1 = tl.load(
                dL_sub_ptr + lw_base + idx1 * stride_ls_n + row_i * stride_ls_i + col_j * stride_ls_j,
                mask=mask_in_2d,
                other=0.0,
            ).to(tl.float32)
            dL_cur1 = tl.where(is_tril, dL_cur1, 0.0)
            d_mu_eff1 = dmu_cur1 + pr1 * d_ro_mu
            d_dg_aft1 = pr1 * d_ro_dg + (2.0 * d_dlb1) / diag_a1
            d_L_aft1 = dL_cur1 + tl.where(is_diag, d_dg_aft1[:, None], 0.0)
            dA1 = _k2_chol_8x8_bwd(L1_aft, d_L_aft1, offs_d)
            dA1_L = _k2_matmul_8x8(dA1, L1, offs_d)
            dA1_err = tl.sum(dA1 * err1[None, :], axis=1)
            d_gam1 = tl.sum(dA1_L * L1) - LAMBDA_MIN * tl.sum(tl.where(is_diag, dA1, 0.0))
            d_gw1 = tl.sum(d_mu_eff1 * err1) + tl.sum(err1 * dA1_err) - sp_ze1 * gam1 * d_gam1 + d_gw_dl1
            d_ze1 = -sig_ze1 * gw1 * gam1 * d_gam1
            d_wh1 = 2.0 * d_mhb1 * wh1
            d_err1 = gw1 * d_mu_eff1 + 2.0 * gw1 * dA1_err + tl.sum(L1 * d_wh1[None, :], axis=1)
            dL1_prev = tl.where(
                is_tril, 2.0 * gam1 * dA1_L + err1[:, None] * d_wh1[None, :], 0.0
            ) - tl.where(is_diag, ((2.0 * d_dlb1) / diag_b1)[:, None], 0.0)
            dmu1_prev = d_mu_eff1 - d_err1
            tl.store(
                dMu_sub_ptr + mw_base + idx1 * stride_ms_n + offs_d * stride_ms_d, dmu1_prev, mask=mask_v_1d
            )
            tl.store(
                dL_sub_ptr + lw_base + idx1 * stride_ls_n + row_i * stride_ls_i + col_j * stride_ls_j,
                dL1_prev,
                mask=mask_v_2d,
            )

            if EMIT_INPUT_GRADS:
                tl.store(
                    dV_ptr + pid_b * stride_vb + safe_t * stride_vt + pid_h * stride_vh + offs_d * stride_vd,
                    tl.where(t_valid, d_err0 + d_err1, 0.0),
                    mask=mask_in_1d,
                )
                tl.store(dGWrite_ptr + k_base + 0 * stride_kk, tl.where(t_valid, d_gw0, 0.0), mask=t_in)
                tl.store(dGWrite_ptr + k_base + 1 * stride_kk, tl.where(t_valid, d_gw1, 0.0), mask=t_in)
                tl.store(dZErase_ptr + k_base + 0 * stride_kk, tl.where(t_valid, d_ze0, 0.0), mask=t_in)
                tl.store(dZErase_ptr + k_base + 1 * stride_kk, tl.where(t_valid, d_ze1, 0.0), mask=t_in)
                tl.store(dPBias_ptr + k_base + 0 * stride_kk, tl.where(t_valid, d_s0, 0.0), mask=t_in)
                tl.store(dPBias_ptr + k_base + 1 * stride_kk, tl.where(t_valid, d_s1, 0.0), mask=t_in)

    @triton.jit
    def _genk1_prefix_scan_bwd_kernel(
        A_mu_ptr,
        Gam_sub_ptr,
        V1_sub_ptr,
        S2_sub_ptr,
        Touched_ptr,
        Mu_ckpt_ptr,
        L_ckpt_ptr,
        L_end_ckpt_ptr,
        dMu_loc_start_ptr,
        dL_loc_start_ptr,
        dMu_final_ptr,
        dL_final_mat_ptr,
        dMu_end_ckpt_ptr,
        dL_end_ckpt_ptr,
        stride_mfb,
        stride_mfh,
        stride_mfn,
        stride_mfd,
        stride_lfb,
        stride_lfh,
        stride_lfn,
        stride_lfi,
        stride_lfj,
        stride_sb,
        stride_ss,
        stride_sh,
        stride_sn,
        stride_v1d,
        stride_m0i,
        stride_m0j,
        H_L1,
        n_subblocks,
    ):
        """Stage B2 (grid=(B*H_l1, N_booths)): O(N_subblocks) exact reverse boundary adjoint scan."""
        pid_bh = tl.program_id(0)
        pid_n = tl.program_id(1)
        pid_b = pid_bh // H_L1
        pid_h = pid_bh % H_L1

        offs_d = tl.arange(0, 8)
        row_i = offs_d[:, None]
        col_j = offs_d[None, :]
        is_tril = row_i >= col_j

        mf_base = pid_b * stride_mfb + pid_h * stride_mfh + pid_n * stride_mfn
        lf_base = pid_b * stride_lfb + pid_h * stride_lfh + pid_n * stride_lfn
        dmu_cur = tl.load(dMu_final_ptr + mf_base + offs_d * stride_mfd).to(tl.float32)
        dL_fin = tl.where(
            is_tril,
            tl.load(dL_final_mat_ptr + lf_base + row_i * stride_lfi + col_j * stride_lfj).to(tl.float32),
            0.0,
        )

        last_off = pid_b * stride_sb + (n_subblocks - 1) * stride_ss + pid_h * stride_sh + pid_n * stride_sn
        L_last_end = tl.load(L_end_ckpt_ptr + last_off * stride_m0i + row_i * stride_m0j + col_j).to(tl.float32)
        dA_cur = _k2_chol_8x8_bwd(L_last_end, dL_fin, offs_d)

        for s_rev in range(0, n_subblocks):
            s = n_subblocks - 1 - s_rev
            off_s = pid_b * stride_sb + s * stride_ss + pid_h * stride_sh + pid_n * stride_sn
            tl.store(dMu_end_ckpt_ptr + off_s * stride_v1d + offs_d, dmu_cur)

            L_end_s = tl.load(L_end_ckpt_ptr + off_s * stride_m0i + row_i * stride_m0j + col_j).to(tl.float32)
            dA_sym = 0.5 * (dA_cur + tl.trans(dA_cur))
            dL_end_cand = tl.where(is_tril, 2.0 * _k2_matmul_8x8(dA_sym, L_end_s, offs_d), 0.0)
            is_last = s == (n_subblocks - 1)
            dL_end_s = tl.where(is_last, dL_fin, dL_end_cand)
            tl.store(dL_end_ckpt_ptr + off_s * stride_m0i + row_i * stride_m0j + col_j, dL_end_s)

            t_flag = tl.load(Touched_ptr + off_s).to(tl.int32) > 0
            a_s = tl.load(A_mu_ptr + off_s).to(tl.float32)
            gs_s = tl.load(Gam_sub_ptr + off_s).to(tl.float32)
            v1_s = tl.load(V1_sub_ptr + off_s * stride_v1d + offs_d).to(tl.float32)
            s2_s = tl.load(S2_sub_ptr + off_s).to(tl.float32)
            mu_ck = tl.load(Mu_ckpt_ptr + off_s * stride_v1d + offs_d).to(tl.float32)
            L_ck = tl.load(L_ckpt_ptr + off_s * stride_m0i + row_i * stride_m0j + col_j).to(tl.float32)

            dmu_loc = tl.load(dMu_loc_start_ptr + off_s * stride_v1d + offs_d).to(tl.float32)
            dL_loc = tl.where(
                is_tril,
                tl.load(dL_loc_start_ptr + off_s * stride_m0i + row_i * stride_m0j + col_j).to(tl.float32),
                0.0,
            )
            dA_loc = _k2_chol_8x8_bwd(L_ck, dL_loc, offs_d)
            dmu_from_A = -2.0 * tl.sum(dA_sym * v1_s[None, :], axis=1) + 2.0 * s2_s * tl.sum(
                dA_sym * mu_ck[None, :], axis=1
            )
            dmu_cur = dmu_loc + tl.where(t_flag, a_s * dmu_cur + dmu_from_A, dmu_cur)
            dA_cur = dA_loc + tl.where(t_flag, gs_s * dA_sym, dA_sym)


class _GenK1HighOccSparseTop2K2Fn(torch.autograd.Function):
    """Gen-K1 CUDA Triton autograd.Function: 256-CTA parallel subblocks + O(N_sub) prefix scan."""

    @staticmethod
    def forward(
        ctx: Any,
        v_obs: torch.Tensor,
        top2_idx: torch.Tensor,
        g_write_top2: torch.Tensor,
        z_erase_top2: torch.Tensor,
        pb_top2: torch.Tensor,
        valid_tok: torch.Tensor,
        mu_init: torch.Tensor,
        L_init: torch.Tensor,
        apply_softplus_init: bool,
        lambda_min: float,
        subblock_size: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        b, t_len, h_l1, _ = g_write_top2.shape
        n_booths = int(mu_init.shape[2])
        s_blk = _max_int(1, int(subblock_size))
        n_sub = _max_int(1, (int(t_len) + s_blk - 1) // s_blk)
        dev = v_obs.device

        v_c = v_obs.contiguous()
        idx_c = top2_idx.contiguous()
        gw_c = g_write_top2.contiguous()
        ze_c = z_erase_top2.contiguous()
        pb_c = pb_top2.contiguous()
        val_c = valid_tok.contiguous()
        mu0_c = mu_init.to(dtype=torch.float32).contiguous()
        L0_c = L_init.to(dtype=torch.float32).contiguous()

        a_mu = torch.ones((b, n_sub, h_l1, n_booths), device=dev, dtype=torch.float32)
        b_mu = torch.zeros((b, n_sub, h_l1, n_booths, 8), device=dev, dtype=torch.float32)
        gam_sub = torch.ones((b, n_sub, h_l1, n_booths), device=dev, dtype=torch.float32)
        M0_sub = torch.zeros((b, n_sub, h_l1, n_booths, 8, 8), device=dev, dtype=torch.float32)
        v1_sub = torch.zeros((b, n_sub, h_l1, n_booths, 8), device=dev, dtype=torch.float32)
        s2_sub = torch.zeros((b, n_sub, h_l1, n_booths), device=dev, dtype=torch.float32)
        touched = torch.zeros((b, n_sub, h_l1, n_booths), device=dev, dtype=torch.int32)

        # Stage 1: (B * H_l1, N_subblocks) parallel subblock affine summaries
        _genk1_subblock_summary_kernel[(b * h_l1, n_sub)](
            v_c,
            idx_c,
            gw_c,
            ze_c,
            val_c,
            a_mu,
            b_mu,
            gam_sub,
            M0_sub,
            v1_sub,
            s2_sub,
            touched,
            v_c.stride(0),
            v_c.stride(1),
            v_c.stride(2),
            v_c.stride(3),
            gw_c.stride(0),
            gw_c.stride(1),
            gw_c.stride(2),
            gw_c.stride(3),
            val_c.stride(0),
            val_c.stride(1),
            a_mu.stride(0),
            a_mu.stride(1),
            a_mu.stride(2),
            a_mu.stride(3),
            b_mu.stride(3),
            M0_sub.stride(3),
            M0_sub.stride(4),
            t_len,
            h_l1,
            SUBBLOCK_SIZE=s_blk,
            LAMBDA_MIN=float(lambda_min),
            num_warps=2,
        )

        # Stage 2: (B * H_l1, N_booths) O(N_subblocks) prefix scan
        mu_ckpt = torch.empty((b, n_sub, h_l1, n_booths, 8), device=dev, dtype=torch.float32)
        L_ckpt = torch.empty((b, n_sub, h_l1, n_booths, 8, 8), device=dev, dtype=torch.float32)
        L_end_ckpt = torch.empty((b, n_sub, h_l1, n_booths, 8, 8), device=dev, dtype=torch.float32)
        mu_final = torch.empty((b, h_l1, n_booths, 8), device=dev, dtype=torch.float32)
        L_final = torch.empty_like(L0_c)

        _genk1_prefix_scan_fwd_kernel[(b * h_l1, n_booths)](
            mu0_c,
            L0_c,
            a_mu,
            b_mu,
            gam_sub,
            M0_sub,
            v1_sub,
            s2_sub,
            touched,
            mu_ckpt,
            L_ckpt,
            L_end_ckpt,
            mu_final,
            L_final,
            mu0_c.stride(0),
            mu0_c.stride(1),
            mu0_c.stride(2),
            mu0_c.stride(3),
            L0_c.stride(0),
            L0_c.stride(1),
            L0_c.stride(2),
            L0_c.stride(3),
            a_mu.stride(0),
            a_mu.stride(1),
            a_mu.stride(2),
            a_mu.stride(3),
            b_mu.stride(3),
            M0_sub.stride(3),
            M0_sub.stride(4),
            h_l1,
            n_sub,
            APPLY_SOFTPLUS=bool(apply_softplus_init),
            num_warps=1,
        )

        # Stage 3: (B * H_l1, N_subblocks) parallel readout
        mu_sub = mu_ckpt.clone()
        L_sub = L_ckpt.clone()
        mu_in_hist = torch.empty((b, t_len, h_l1, 2, 8), device=dev, dtype=torch.float32)
        L_in_hist = torch.empty((b, t_len, h_l1, 2, 8, 8), device=dev, dtype=torch.float32)
        L_aft_hist = torch.empty((b, t_len, h_l1, 2, 8, 8), device=dev, dtype=torch.float32)
        out_ro = torch.empty((b, t_len, h_l1, 16), device=dev, dtype=torch.float32)
        out_dl = torch.empty((b, t_len, h_l1), device=dev, dtype=torch.float32)
        out_mh = torch.empty((b, t_len, h_l1), device=dev, dtype=torch.float32)

        _genk1_subblock_readout_fwd_kernel[(b * h_l1, n_sub)](
            v_c,
            idx_c,
            gw_c,
            ze_c,
            pb_c,
            val_c,
            mu_sub,
            L_sub,
            mu_in_hist,
            L_in_hist,
            L_aft_hist,
            out_ro,
            out_dl,
            out_mh,
            v_c.stride(0),
            v_c.stride(1),
            v_c.stride(2),
            v_c.stride(3),
            gw_c.stride(0),
            gw_c.stride(1),
            gw_c.stride(2),
            gw_c.stride(3),
            val_c.stride(0),
            val_c.stride(1),
            mu_sub.stride(0),
            mu_sub.stride(1),
            mu_sub.stride(2),
            mu_sub.stride(3),
            mu_sub.stride(4),
            L_sub.stride(0),
            L_sub.stride(1),
            L_sub.stride(2),
            L_sub.stride(3),
            L_sub.stride(4),
            L_sub.stride(5),
            mu_in_hist.stride(0),
            mu_in_hist.stride(1),
            mu_in_hist.stride(2),
            mu_in_hist.stride(3),
            mu_in_hist.stride(4),
            L_in_hist.stride(0),
            L_in_hist.stride(1),
            L_in_hist.stride(2),
            L_in_hist.stride(3),
            L_in_hist.stride(4),
            L_in_hist.stride(5),
            out_ro.stride(0),
            out_ro.stride(1),
            out_ro.stride(2),
            out_ro.stride(3),
            out_dl.stride(0),
            out_dl.stride(1),
            out_dl.stride(2),
            t_len,
            h_l1,
            SUBBLOCK_SIZE=s_blk,
            LAMBDA_MIN=float(lambda_min),
            num_warps=2,
        )

        ctx.lambda_min = float(lambda_min)
        ctx.apply_softplus_init = bool(apply_softplus_init)
        ctx.subblock_size = s_blk
        ctx.n_sub = n_sub
        ctx.save_for_backward(
            v_c,
            idx_c,
            gw_c,
            ze_c,
            pb_c,
            val_c,
            mu_in_hist,
            L_in_hist,
            L_aft_hist,
            L0_c,
            a_mu,
            gam_sub,
            v1_sub,
            s2_sub,
            touched,
            mu_ckpt,
            L_ckpt,
            L_end_ckpt,
        )
        return out_ro, out_dl, out_mh, mu_final, L_final

    @staticmethod
    def backward(
        ctx: Any,
        d_ro: torch.Tensor,
        d_dl: torch.Tensor,
        d_mh: torch.Tensor,
        d_mu_final: torch.Tensor,
        d_L_final: torch.Tensor,
    ) -> tuple[torch.Tensor | None, ...]:
        (
            v_c,
            idx_c,
            gw_c,
            ze_c,
            pb_c,
            val_c,
            mu_in_hist,
            L_in_hist,
            L_aft_hist,
            L0_c,
            a_mu,
            gam_sub,
            v1_sub,
            s2_sub,
            touched,
            mu_ckpt,
            L_ckpt,
            L_end_ckpt,
        ) = ctx.saved_tensors
        b, t_len, h_l1, _ = gw_c.shape
        n_booths = int(a_mu.shape[3])
        s_blk = int(ctx.subblock_size)
        n_sub = int(ctx.n_sub)
        dev = v_c.device

        d_ro_c = d_ro.to(dtype=torch.float32).contiguous()
        d_dl_c = d_dl.to(dtype=torch.float32).contiguous()
        d_mh_c = d_mh.to(dtype=torch.float32).contiguous()
        dmu_fin_c = d_mu_final.to(dtype=torch.float32).contiguous()
        dL_fin_mat = unpack_tril8_grad(d_L_final.to(dtype=torch.float32)).contiguous()

        dv = torch.empty_like(v_c)
        dgw = torch.empty_like(gw_c)
        dze = torch.empty_like(ze_c)
        dpb = torch.empty_like(pb_c)

        # Stage B1: local subblock backward from zero end-state adjoints
        dmu_loc = torch.zeros((b, n_sub, h_l1, n_booths, 8), device=dev, dtype=torch.float32)
        dL_loc = torch.zeros((b, n_sub, h_l1, n_booths, 8, 8), device=dev, dtype=torch.float32)
        _genk1_subblock_bwd_kernel[(b * h_l1, n_sub)](
            v_c,
            idx_c,
            gw_c,
            ze_c,
            pb_c,
            val_c,
            mu_in_hist,
            L_in_hist,
            L_aft_hist,
            d_ro_c,
            d_dl_c,
            d_mh_c,
            dmu_loc,
            dL_loc,
            dv,
            dgw,
            dze,
            dpb,
            v_c.stride(0),
            v_c.stride(1),
            v_c.stride(2),
            v_c.stride(3),
            gw_c.stride(0),
            gw_c.stride(1),
            gw_c.stride(2),
            gw_c.stride(3),
            val_c.stride(0),
            val_c.stride(1),
            dmu_loc.stride(0),
            dmu_loc.stride(1),
            dmu_loc.stride(2),
            dmu_loc.stride(3),
            dmu_loc.stride(4),
            dL_loc.stride(0),
            dL_loc.stride(1),
            dL_loc.stride(2),
            dL_loc.stride(3),
            dL_loc.stride(4),
            dL_loc.stride(5),
            mu_in_hist.stride(0),
            mu_in_hist.stride(1),
            mu_in_hist.stride(2),
            mu_in_hist.stride(3),
            mu_in_hist.stride(4),
            L_in_hist.stride(0),
            L_in_hist.stride(1),
            L_in_hist.stride(2),
            L_in_hist.stride(3),
            L_in_hist.stride(4),
            L_in_hist.stride(5),
            d_ro_c.stride(0),
            d_ro_c.stride(1),
            d_ro_c.stride(2),
            d_ro_c.stride(3),
            d_dl_c.stride(0),
            d_dl_c.stride(1),
            d_dl_c.stride(2),
            t_len,
            h_l1,
            SUBBLOCK_SIZE=s_blk,
            LAMBDA_MIN=float(ctx.lambda_min),
            EMIT_INPUT_GRADS=False,
            num_warps=2,
        )

        # Stage B2: O(N_subblocks) reverse boundary adjoint scan
        dmu_end_ckpt = torch.empty_like(dmu_loc)
        dL_end_ckpt = torch.empty_like(dL_loc)
        _genk1_prefix_scan_bwd_kernel[(b * h_l1, n_booths)](
            a_mu,
            gam_sub,
            v1_sub,
            s2_sub,
            touched,
            mu_ckpt,
            L_ckpt,
            L_end_ckpt,
            dmu_loc,
            dL_loc,
            dmu_fin_c,
            dL_fin_mat,
            dmu_end_ckpt,
            dL_end_ckpt,
            dmu_fin_c.stride(0),
            dmu_fin_c.stride(1),
            dmu_fin_c.stride(2),
            dmu_fin_c.stride(3),
            dL_fin_mat.stride(0),
            dL_fin_mat.stride(1),
            dL_fin_mat.stride(2),
            dL_fin_mat.stride(3),
            dL_fin_mat.stride(4),
            a_mu.stride(0),
            a_mu.stride(1),
            a_mu.stride(2),
            a_mu.stride(3),
            v1_sub.stride(3),
            L_ckpt.stride(3),
            L_ckpt.stride(4),
            h_l1,
            n_sub,
            num_warps=1,
        )

        # Stage B3: 256-CTA parallel subblock backward emitting exact input & init grads
        _genk1_subblock_bwd_kernel[(b * h_l1, n_sub)](
            v_c,
            idx_c,
            gw_c,
            ze_c,
            pb_c,
            val_c,
            mu_in_hist,
            L_in_hist,
            L_aft_hist,
            d_ro_c,
            d_dl_c,
            d_mh_c,
            dmu_end_ckpt,
            dL_end_ckpt,
            dv,
            dgw,
            dze,
            dpb,
            v_c.stride(0),
            v_c.stride(1),
            v_c.stride(2),
            v_c.stride(3),
            gw_c.stride(0),
            gw_c.stride(1),
            gw_c.stride(2),
            gw_c.stride(3),
            val_c.stride(0),
            val_c.stride(1),
            dmu_end_ckpt.stride(0),
            dmu_end_ckpt.stride(1),
            dmu_end_ckpt.stride(2),
            dmu_end_ckpt.stride(3),
            dmu_end_ckpt.stride(4),
            dL_end_ckpt.stride(0),
            dL_end_ckpt.stride(1),
            dL_end_ckpt.stride(2),
            dL_end_ckpt.stride(3),
            dL_end_ckpt.stride(4),
            dL_end_ckpt.stride(5),
            mu_in_hist.stride(0),
            mu_in_hist.stride(1),
            mu_in_hist.stride(2),
            mu_in_hist.stride(3),
            mu_in_hist.stride(4),
            L_in_hist.stride(0),
            L_in_hist.stride(1),
            L_in_hist.stride(2),
            L_in_hist.stride(3),
            L_in_hist.stride(4),
            L_in_hist.stride(5),
            d_ro_c.stride(0),
            d_ro_c.stride(1),
            d_ro_c.stride(2),
            d_ro_c.stride(3),
            d_dl_c.stride(0),
            d_dl_c.stride(1),
            d_dl_c.stride(2),
            t_len,
            h_l1,
            SUBBLOCK_SIZE=s_blk,
            LAMBDA_MIN=float(ctx.lambda_min),
            EMIT_INPUT_GRADS=True,
            num_warps=2,
        )

        dmu_init = dmu_end_ckpt[:, 0]
        dL_init_mat = dL_end_ckpt[:, 0]
        with torch.enable_grad():
            L_in_req = L0_c.clone().requires_grad_(True)
            L_unp = unpack_tril8(L_in_req, apply_softplus_diag=ctx.apply_softplus_init)
            d_L_init = torch.autograd.grad(outputs=L_unp, inputs=L_in_req, grad_outputs=dL_init_mat)[0]

        return dv, None, dgw, dze, dpb, None, dmu_init, d_L_init, None, None, None


class _GenK1PyTorchChunkedFn(torch.autograd.Function):
    """Exact CPU/FP32 3-stage parallel-subblock Sparse Top-2 Lazy-Clock K2 with custom backward."""

    @staticmethod
    def forward(
        ctx: Any,
        v_f: torch.Tensor,
        top2_idx: torch.Tensor,
        gw_top2: torch.Tensor,
        ze_top2: torch.Tensor,
        pb_top2: torch.Tensor,
        valid_tok: torch.Tensor,
        mu_init: torch.Tensor,
        L_init: torch.Tensor,
        apply_softplus_init: bool,
        lambda_min: float,
        subblock_size: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        b, t_len, h_l1, _ = gw_top2.shape
        n_booths = int(mu_init.shape[2])
        s_blk = _max_int(1, int(subblock_size))
        n_sub = _max_int(1, (int(t_len) + s_blk - 1) // s_blk)
        dev = v_f.device
        eye8 = torch.eye(8, device=dev, dtype=torch.float32)

        with torch.no_grad():
            a_mu = torch.ones((b, n_sub, h_l1, n_booths), device=dev, dtype=torch.float32)
            b_mu = torch.zeros((b, n_sub, h_l1, n_booths, 8), device=dev, dtype=torch.float32)
            gam_sub = torch.ones((b, n_sub, h_l1, n_booths), device=dev, dtype=torch.float32)
            m0_sub = torch.zeros((b, n_sub, h_l1, n_booths, 8, 8), device=dev, dtype=torch.float32)
            v1_sub = torch.zeros((b, n_sub, h_l1, n_booths, 8), device=dev, dtype=torch.float32)
            s2_sub = torch.zeros((b, n_sub, h_l1, n_booths), device=dev, dtype=torch.float32)
            touched = torch.zeros((b, n_sub, h_l1, n_booths), device=dev, dtype=torch.bool)

            b_ix = torch.arange(b, device=dev).view(b, 1, 1).expand(b, h_l1, 1)
            h_ix = torch.arange(h_l1, device=dev).view(1, h_l1, 1).expand(b, h_l1, 1)

            # Stage 1: Chunk-local affine summary touching ONLY the 2 routed booths
            for s in range(n_sub):
                t0 = s * s_blk
                t1 = _min_int(t0 + s_blk, int(t_len))
                for t in range(t0, t1):
                    vm = valid_tok[:, t].view(b, 1)
                    vt = v_f[:, t]
                    for k in range(2):
                        idx_k = top2_idx[:, t, :, k : k + 1]
                        gw_k = gw_top2[:, t, :, k]
                        ze_k = ze_top2[:, t, :, k]
                        gam_k = torch.exp(-F.softplus(ze_k) * gw_k)

                        a_old = a_mu[:, s][b_ix.squeeze(-1), h_ix.squeeze(-1), idx_k.squeeze(-1)]
                        b_old = b_mu[:, s][b_ix.squeeze(-1), h_ix.squeeze(-1), idx_k.squeeze(-1)]
                        gs_old = gam_sub[:, s][b_ix.squeeze(-1), h_ix.squeeze(-1), idx_k.squeeze(-1)]
                        m0_old = m0_sub[:, s][b_ix.squeeze(-1), h_ix.squeeze(-1), idx_k.squeeze(-1)]
                        v1_old = v1_sub[:, s][b_ix.squeeze(-1), h_ix.squeeze(-1), idx_k.squeeze(-1)]
                        s2_old = s2_sub[:, s][b_ix.squeeze(-1), h_ix.squeeze(-1), idx_k.squeeze(-1)]
                        tc_old = touched[:, s][b_ix.squeeze(-1), h_ix.squeeze(-1), idx_k.squeeze(-1)]

                        r_t = vt - b_old
                        a_new = torch.where(vm, (1.0 - gw_k) * a_old, a_old)
                        b_new = torch.where(vm.unsqueeze(-1), b_old + gw_k.unsqueeze(-1) * r_t, b_old)
                        gs_new = torch.where(vm, gam_k * gs_old, gs_old)
                        m0_cand = (
                            gam_k.unsqueeze(-1).unsqueeze(-1) * m0_old
                            + gw_k.unsqueeze(-1).unsqueeze(-1) * (r_t.unsqueeze(-1) * r_t.unsqueeze(-2))
                            + ((1.0 - gam_k) * float(lambda_min)).unsqueeze(-1).unsqueeze(-1) * eye8
                        )
                        m0_new = torch.where(vm.unsqueeze(-1).unsqueeze(-1), m0_cand, m0_old)
                        v1_cand = gam_k.unsqueeze(-1) * v1_old + (gw_k * a_old).unsqueeze(-1) * r_t
                        v1_new = torch.where(vm.unsqueeze(-1), v1_cand, v1_old)
                        s2_new = torch.where(vm, gam_k * s2_old + gw_k * a_old * a_old, s2_old)
                        tc_new = tc_old | vm

                        bi = b_ix.squeeze(-1)
                        hi = h_ix.squeeze(-1)
                        ki = idx_k.squeeze(-1)
                        a_mu[:, s] = a_mu[:, s].index_put((bi, hi, ki), a_new)
                        b_mu[:, s] = b_mu[:, s].index_put((bi, hi, ki), b_new)
                        gam_sub[:, s] = gam_sub[:, s].index_put((bi, hi, ki), gs_new)
                        m0_sub[:, s] = m0_sub[:, s].index_put((bi, hi, ki), m0_new)
                        v1_sub[:, s] = v1_sub[:, s].index_put((bi, hi, ki), v1_new)
                        s2_sub[:, s] = s2_sub[:, s].index_put((bi, hi, ki), s2_new)
                        touched[:, s] = touched[:, s].index_put((bi, hi, ki), tc_new)

            # Stage 2: O(N_subblocks) prefix scan across boundaries
            mu_cur = mu_init.to(dtype=torch.float32).clone()
            L_cur = unpack_tril8(L_init.to(dtype=torch.float32), apply_softplus_diag=bool(apply_softplus_init)).clone()
            A_cur = torch.matmul(L_cur, L_cur.transpose(-1, -2))

            mu_ckpt_list: list[torch.Tensor] = []
            L_ckpt_list: list[torch.Tensor] = []
            L_end_list: list[torch.Tensor] = []

            for s in range(n_sub):
                mu_ckpt_list.append(mu_cur.clone())
                L_ckpt_list.append(L_cur.clone())
                t_s = touched[:, s]
                mu_next = a_mu[:, s].unsqueeze(-1) * mu_cur + b_mu[:, s]
                cross = v1_sub[:, s].unsqueeze(-1) * mu_cur.unsqueeze(-2) + mu_cur.unsqueeze(-1) * v1_sub[:, s].unsqueeze(-2)
                quad = s2_sub[:, s].unsqueeze(-1).unsqueeze(-1) * (mu_cur.unsqueeze(-1) * mu_cur.unsqueeze(-2))
                A_next = gam_sub[:, s].unsqueeze(-1).unsqueeze(-1) * A_cur + m0_sub[:, s] - cross + quad
                A_next = 0.5 * (A_next + A_next.transpose(-1, -2))
                L_next = _chol_8x8_torch(A_next)

                mu_cur = torch.where(t_s.unsqueeze(-1), mu_next, mu_cur)
                A_cur = torch.where(t_s.unsqueeze(-1).unsqueeze(-1), A_next, A_cur)
                L_cur = torch.where(t_s.unsqueeze(-1).unsqueeze(-1), L_next, L_cur)
                L_end_list.append(L_cur.clone())

            mu_ckpt = torch.stack(mu_ckpt_list, dim=1)
            L_ckpt = torch.stack(L_ckpt_list, dim=1)
            L_end_ckpt = torch.stack(L_end_list, dim=1)
            L_final = pack_tril8(L_cur)

            # Stage 3: Subblock readout
            ro_chunks: list[torch.Tensor] = []
            dl_chunks: list[torch.Tensor] = []
            mh_chunks: list[torch.Tensor] = []
            for s in range(n_sub):
                t0 = s * s_blk
                t1 = _min_int(t0 + s_blk, int(t_len))
                ro_s, dl_s, mh_s, _, _ = _sparse_top2_pytorch_core(
                    v_f[:, t0:t1],
                    top2_idx[:, t0:t1],
                    gw_top2[:, t0:t1],
                    ze_top2[:, t0:t1],
                    pb_top2[:, t0:t1],
                    valid_tok[:, t0:t1],
                    mu_ckpt[:, s],
                    pack_tril8(L_ckpt[:, s]),
                    apply_softplus_init=False,
                    lambda_min=float(lambda_min),
                )
                ro_chunks.append(ro_s)
                dl_chunks.append(dl_s)
                mh_chunks.append(mh_s)

            out_ro = torch.cat(ro_chunks, dim=1)
            out_dl = torch.cat(dl_chunks, dim=1)
            out_mh = torch.cat(mh_chunks, dim=1)

        ctx.lambda_min = float(lambda_min)
        ctx.apply_softplus_init = bool(apply_softplus_init)
        ctx.subblock_size = s_blk
        ctx.n_sub = n_sub
        ctx.save_for_backward(
            v_f,
            top2_idx,
            gw_top2,
            ze_top2,
            pb_top2,
            valid_tok,
            L_init.to(dtype=torch.float32),
            a_mu,
            gam_sub,
            v1_sub,
            s2_sub,
            touched,
            mu_ckpt,
            L_ckpt,
            L_end_ckpt,
        )
        return out_ro, out_dl, out_mh, mu_cur, L_final

    @staticmethod
    def backward(
        ctx: Any,
        d_ro: torch.Tensor,
        d_dl: torch.Tensor,
        d_mh: torch.Tensor,
        d_mu_final: torch.Tensor,
        d_L_final: torch.Tensor,
    ) -> tuple[torch.Tensor | None, ...]:
        (
            v_f,
            top2_idx,
            gw_top2,
            ze_top2,
            pb_top2,
            valid_tok,
            L0_c,
            a_mu,
            gam_sub,
            v1_sub,
            s2_sub,
            touched,
            mu_ckpt,
            L_ckpt,
            L_end_ckpt,
        ) = ctx.saved_tensors
        s_blk = int(ctx.subblock_size)
        n_sub = int(ctx.n_sub)
        t_len = int(v_f.shape[1])

        def _chol_bwd_mat(l_mat: torch.Tensor, d_l_mat: torch.Tensor) -> torch.Tensor:
            a_mat = torch.matmul(l_mat, l_mat.transpose(-1, -2)).clone().requires_grad_(True)
            l_out = _chol_8x8_torch(a_mat)
            return torch.autograd.grad(l_out, a_mat, grad_outputs=torch.tril(d_l_mat))[0]

        with torch.enable_grad():
            # Stage B1: local start grads
            dmu_locs: list[torch.Tensor] = []
            dL_locs: list[torch.Tensor] = []
            for s in range(n_sub):
                t0 = s * s_blk
                t1 = _min_int(t0 + s_blk, t_len)
                mus = mu_ckpt[:, s].clone().requires_grad_(True)
                ls_mat = L_ckpt[:, s].clone().requires_grad_(True)
                lp = pack_tril8(ls_mat)
                ro_s, dl_s, mh_s, _, _ = _sparse_top2_pytorch_core(
                    v_f[:, t0:t1],
                    top2_idx[:, t0:t1],
                    gw_top2[:, t0:t1],
                    ze_top2[:, t0:t1],
                    pb_top2[:, t0:t1],
                    valid_tok[:, t0:t1],
                    mus,
                    lp,
                    apply_softplus_init=False,
                    lambda_min=float(ctx.lambda_min),
                )
                loss_s = (
                    (ro_s * d_ro[:, t0:t1]).sum()
                    + (dl_s * d_dl[:, t0:t1]).sum()
                    + (mh_s * d_mh[:, t0:t1]).sum()
                )
                g_mu_s, g_l_s = torch.autograd.grad(loss_s, (mus, ls_mat))
                dmu_locs.append(g_mu_s)
                dL_locs.append(torch.tril(g_l_s))

            # Stage B2: O(N_subblocks) reverse boundary adjoint scan
            l_fin_mat = L_end_ckpt[:, -1].clone().requires_grad_(True)
            dL_fin_mat = torch.tril(
                torch.autograd.grad(pack_tril8(l_fin_mat), l_fin_mat, grad_outputs=d_L_final.to(dtype=torch.float32))[0]
            )
            dmu_cur = d_mu_final.to(dtype=torch.float32).clone()
            dA_cur = _chol_bwd_mat(L_end_ckpt[:, -1], dL_fin_mat)

            dmu_ends: list[torch.Tensor] = [dmu_cur] * n_sub
            dL_ends: list[torch.Tensor] = [dL_fin_mat] * n_sub
            for s in range(n_sub - 1, -1, -1):
                dmu_ends[s] = dmu_cur.clone()
                dA_sym = 0.5 * (dA_cur + dA_cur.transpose(-1, -2))
                if s == n_sub - 1:
                    dL_ends[s] = dL_fin_mat.clone()
                else:
                    dL_ends[s] = torch.tril(2.0 * torch.matmul(dA_sym, L_end_ckpt[:, s]))
                dA_loc = _chol_bwd_mat(L_ckpt[:, s], dL_locs[s])
                dmu_from_A = (
                    -2.0 * torch.einsum("bhndc,bhnc->bhnd", dA_sym, v1_sub[:, s])
                    + 2.0 * s2_sub[:, s].unsqueeze(-1) * torch.einsum("bhndc,bhnc->bhnd", dA_sym, mu_ckpt[:, s])
                )
                t_s = touched[:, s]
                dmu_cur = dmu_locs[s] + torch.where(
                    t_s.unsqueeze(-1), a_mu[:, s].unsqueeze(-1) * dmu_cur + dmu_from_A, dmu_cur
                )
                dA_cur = dA_loc + torch.where(
                    t_s.unsqueeze(-1).unsqueeze(-1), gam_sub[:, s].unsqueeze(-1).unsqueeze(-1) * dA_sym, dA_sym
                )

            # Stage B3: subblock backward emitting exact input & init grads
            dv = torch.zeros_like(v_f)
            dgw = torch.zeros_like(gw_top2)
            dze = torch.zeros_like(ze_top2)
            dpb = torch.zeros_like(pb_top2)
            dmu_init = torch.zeros_like(mu_ckpt[:, 0])
            dL_init = torch.zeros_like(L0_c)

            for s in range(n_sub):
                t0 = s * s_blk
                t1 = _min_int(t0 + s_blk, t_len)
                vs = v_f[:, t0:t1].clone().requires_grad_(True)
                gws = gw_top2[:, t0:t1].clone().requires_grad_(True)
                zes = ze_top2[:, t0:t1].clone().requires_grad_(True)
                pbs = pb_top2[:, t0:t1].clone().requires_grad_(True)
                mus = mu_ckpt[:, s].clone().requires_grad_(True)
                ls_in = L0_c.clone().requires_grad_(True) if s == 0 else pack_tril8(L_ckpt[:, s]).clone().requires_grad_(True)
                ro_s, dl_s, mh_s, mu_e, lp_e = _sparse_top2_pytorch_core(
                    vs,
                    top2_idx[:, t0:t1],
                    gws,
                    zes,
                    pbs,
                    valid_tok[:, t0:t1],
                    mus,
                    ls_in,
                    apply_softplus_init=bool(ctx.apply_softplus_init) if s == 0 else False,
                    lambda_min=float(ctx.lambda_min),
                )
                l_e_unp = unpack_tril8(lp_e, apply_softplus_diag=False)
                loss_s = (
                    (ro_s * d_ro[:, t0:t1]).sum()
                    + (dl_s * d_dl[:, t0:t1]).sum()
                    + (mh_s * d_mh[:, t0:t1]).sum()
                    + (mu_e * dmu_ends[s]).sum()
                    + (l_e_unp * dL_ends[s]).sum()
                )
                g_s = torch.autograd.grad(loss_s, (vs, gws, zes, pbs, mus, ls_in))
                dv[:, t0:t1] = g_s[0]
                dgw[:, t0:t1] = g_s[1]
                dze[:, t0:t1] = g_s[2]
                dpb[:, t0:t1] = g_s[3]
                if s == 0:
                    dmu_init = g_s[4]
                    dL_init = g_s[5]

        return dv, None, dgw, dze, dpb, None, dmu_init, dL_init, None, None, None


def genk1_high_occupancy_sparse_top2_k2(
    v_obs: torch.Tensor,
    route_logits: torch.Tensor,
    z_erase: torch.Tensor,
    p_read_bias: torch.Tensor | None,
    valid_tok: torch.Tensor,
    mu_init: torch.Tensor,
    L_init: torch.Tensor,
    *,
    apply_softplus_init: bool = True,
    lambda_min: float = 1e-4,
    subblock_size: int = 256,
    debug_fp32: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Gen-K1 High-Occupancy Sparse Top-2 Lazy-Clock K2 ((B*H_l1, N_subblocks) CTAs)."""
    v_f, top2_idx, gw_top2, ze_top2, pb_top2 = _prepare_top2_inputs(v_obs, route_logits, z_erase, p_read_bias)

    if (v_f.device.type == "cuda") and _HAS_TRITON and (not debug_fp32) and (int(v_f.shape[-1]) == 8):
        return _GenK1HighOccSparseTop2K2Fn.apply(
            v_f,
            top2_idx,
            gw_top2,
            ze_top2,
            pb_top2,
            valid_tok,
            mu_init,
            L_init,
            bool(apply_softplus_init),
            float(lambda_min),
            int(subblock_size),
        )

    return _GenK1PyTorchChunkedFn.apply(
        v_f,
        top2_idx,
        gw_top2,
        ze_top2,
        pb_top2,
        valid_tok,
        mu_init,
        L_init,
        bool(apply_softplus_init),
        float(lambda_min),
        int(subblock_size),
    )


# ==============================================================================
# 2. Gen-K2: Fused RMSNorm + (L0, L1, Gate) QKV Megakernel & BF16 TC K1 WY-Delta
# ==============================================================================


if _HAS_TRITON:

    @triton.jit
    def _genk2_rmsnorm_rstd_kernel(
        X_ptr,
        Rstd_ptr,
        Valid_ptr,
        N_rows,
        D_dim: tl.constexpr,
        BLOCK_K: tl.constexpr,
        EPS: tl.constexpr,
        HAS_VALID: tl.constexpr,
    ):
        """Compute per-row rstd in 1 pass without writing [M, D] normalized tensor to HBM."""
        pid_m = tl.program_id(0)
        offs_k = tl.arange(0, BLOCK_K)
        acc_sq = 0.0
        for k0 in range(0, D_dim, BLOCK_K):
            k_idx = k0 + offs_k
            mask_k = k_idx < D_dim
            x_k = tl.load(X_ptr + pid_m * D_dim + k_idx, mask=mask_k, other=0.0).to(tl.float32)
            acc_sq = acc_sq + tl.sum(x_k * x_k, axis=0)
        rstd = tl.rsqrt(acc_sq / float(D_dim) + EPS)
        if HAS_VALID:
            v_ok = tl.load(Valid_ptr + pid_m).to(tl.int32) > 0
            rstd = tl.where(v_ok, rstd, 0.0)
        tl.store(Rstd_ptr + pid_m, rstd)

    @triton.jit
    def _genk2_fused_rmsnorm_gemm_fwd_kernel(
        X_ptr,
        W_rms_ptr,
        Rstd_ptr,
        W_proj_ptr,
        Bias_ptr,
        Out_ptr,
        stride_xm,
        stride_xk,
        stride_wn,
        stride_wk,
        stride_om,
        stride_on,
        M_rows,
        N_out,
        D_dim: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        HAS_BIAS: tl.constexpr,
    ):
        """Gen-K2 Fused RMSNorm -> BF16 Tensor-Core GEMM with ZERO [M, D] HBM intermediate round-trip."""
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_m = offs_m < M_rows
        mask_n = offs_n < N_out

        rstd_m = tl.load(Rstd_ptr + offs_m, mask=mask_m, other=0.0).to(tl.float32)
        acc = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)

        for k0 in range(0, D_dim, BLOCK_K):
            offs_k = k0 + tl.arange(0, BLOCK_K)
            mask_k = offs_k < D_dim
            x_tile = tl.load(
                X_ptr + offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk,
                mask=mask_m[:, None] & mask_k[None, :],
                other=0.0,
            ).to(tl.float32)
            w_rms_k = tl.load(W_rms_ptr + offs_k, mask=mask_k, other=0.0).to(tl.float32)
            x_norm_bf16 = (x_tile * rstd_m[:, None] * w_rms_k[None, :]).to(tl.bfloat16)

            w_tile = tl.load(
                W_proj_ptr + offs_n[None, :] * stride_wn + offs_k[:, None] * stride_wk,
                mask=mask_k[:, None] & mask_n[None, :],
                other=0.0,
            ).to(tl.bfloat16)
            acc = acc + tl.dot(x_norm_bf16, w_tile, out_dtype=tl.float32)

        if HAS_BIAS:
            b_n = tl.load(Bias_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
            acc = acc + b_n[None, :]

        tl.store(
            Out_ptr + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on,
            acc,
            mask=mask_m[:, None] & mask_n[None, :],
        )

    @triton.jit
    def _genk2_rmsnorm_recompute_bwd_kernel(
        X_ptr,
        W_rms_ptr,
        Rstd_ptr,
        dX_norm_ptr,
        dX_ptr,
        dW_rms_part_ptr,
        X_norm_out_ptr,
        N_rows,
        D_dim: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        """Recompute x_norm in registers from (X, Rstd, W_rms) to emit dX, dW_rms, and tiled x_norm."""
        pid_m = tl.program_id(0)
        offs_k = tl.arange(0, BLOCK_K)
        rstd = tl.load(Rstd_ptr + pid_m).to(tl.float32)

        dot_acc = 0.0
        for k0 in range(0, D_dim, BLOCK_K):
            k_idx = k0 + offs_k
            mask_k = k_idx < D_dim
            x_k = tl.load(X_ptr + pid_m * D_dim + k_idx, mask=mask_k, other=0.0).to(tl.float32)
            w_k = tl.load(W_rms_ptr + k_idx, mask=mask_k, other=0.0).to(tl.float32)
            dxn_k = tl.load(dX_norm_ptr + pid_m * D_dim + k_idx, mask=mask_k, other=0.0).to(tl.float32)
            x_hat = x_k * rstd
            dot_acc = dot_acc + tl.sum(dxn_k * w_k * x_hat, axis=0)

        c_term = dot_acc / float(D_dim)
        for k0 in range(0, D_dim, BLOCK_K):
            k_idx = k0 + offs_k
            mask_k = k_idx < D_dim
            x_k = tl.load(X_ptr + pid_m * D_dim + k_idx, mask=mask_k, other=0.0).to(tl.float32)
            w_k = tl.load(W_rms_ptr + k_idx, mask=mask_k, other=0.0).to(tl.float32)
            dxn_k = tl.load(dX_norm_ptr + pid_m * D_dim + k_idx, mask=mask_k, other=0.0).to(tl.float32)
            x_hat = x_k * rstd
            dx_k = rstd * (dxn_k * w_k - x_hat * c_term)
            dw_k = dxn_k * x_hat
            x_norm_k = (x_hat * w_k).to(tl.bfloat16)
            tl.store(dX_ptr + pid_m * D_dim + k_idx, dx_k, mask=mask_k)
            tl.store(dW_rms_part_ptr + pid_m * D_dim + k_idx, dw_k, mask=mask_k)
            tl.store(X_norm_out_ptr + pid_m * D_dim + k_idx, x_norm_k, mask=mask_k)

    @triton.jit
    def _genk2_k1_tc_rot_fwd_kernel(
        Q_ptr,
        K_ptr,
        V_ptr,
        G_ptr,
        B_ptr,
        Theta_ptr,
        Valid_ptr,
        Reset_ptr,
        S_init_ptr,
        S_ckpt_ptr,
        Out_ptr,
        S_final_ptr,
        stride_qb,
        stride_qt,
        stride_qh,
        stride_qd,
        stride_ab,
        stride_at,
        stride_ah,
        stride_th,
        stride_td,
        stride_vb,
        stride_vt,
        stride_sb,
        stride_sh,
        stride_si,
        stride_sj,
        stride_cb,
        stride_cc,
        stride_ch,
        stride_ci,
        stride_cj,
        T_len,
        n_chunks,
        has_reset: tl.constexpr,
        CHUNK_SIZE: tl.constexpr,
        D_HEAD: tl.constexpr,
        D_HALF: tl.constexpr,
        USE_BF16_DOT: tl.constexpr,
    ):
        """Gen-K2 Branch A: 4x16 block-triangular WY solve + BF16 Tensor-Core tl.dot transport."""
        pid_b = tl.program_id(0)
        pid_h = tl.program_id(1)

        offs_c = tl.arange(0, CHUNK_SIZE)
        offs_d = tl.arange(0, D_HEAD)
        offs_half = tl.arange(0, D_HALF)
        tril_mask = offs_c[:, None] >= offs_c[None, :]
        tril_strict = offs_c[:, None] > offs_c[None, :]
        blk_id = offs_c // 16
        loc_id = offs_c % 16
        same_blk = blk_id[:, None] == blk_id[None, :]
        eye_c = tl.where(offs_c[:, None] == offs_c[None, :], 1.0, 0.0)

        th = tl.load(Theta_ptr + pid_h * stride_th + offs_half * stride_td).to(tl.float32)

        s_base = pid_b * stride_sb + pid_h * stride_sh
        s_e = tl.load(
            S_init_ptr + s_base + (2 * offs_half)[:, None] * stride_si + offs_d[None, :] * stride_sj
        ).to(tl.float32)
        s_o = tl.load(
            S_init_ptr + s_base + (2 * offs_half + 1)[:, None] * stride_si + offs_d[None, :] * stride_sj
        ).to(tl.float32)

        for ci in range(0, n_chunks):
            c_base = pid_b * stride_cb + ci * stride_cc + pid_h * stride_ch
            tl.store(S_ckpt_ptr + c_base + (2 * offs_half)[:, None] * stride_ci + offs_d[None, :] * stride_cj, s_e)
            tl.store(
                S_ckpt_ptr + c_base + (2 * offs_half + 1)[:, None] * stride_ci + offs_d[None, :] * stride_cj, s_o
            )

            t_offs = ci * CHUNK_SIZE + offs_c
            t_in = t_offs < T_len

            v_tok = tl.load(Valid_ptr + pid_b * stride_vb + t_offs * stride_vt, mask=t_in, other=0).to(tl.int32) > 0
            v_f = tl.where(v_tok, 1.0, 0.0)
            c_idx = tl.cumsum(v_f, axis=0)
            c_end = tl.sum(tl.where(offs_c == (CHUNK_SIZE - 1), c_idx, 0.0), axis=0)

            if has_reset:
                r_tok = tl.load(Reset_ptr + pid_b * stride_vb + t_offs * stride_vt, mask=t_in, other=0).to(tl.int32) > 0
                r_flag = tl.where(r_tok & v_tok, 1, 0)
                seg_id = tl.cumsum(r_flag, axis=0)
            else:
                r_flag = tl.zeros([CHUNK_SIZE], dtype=tl.int32)
                seg_id = tl.zeros([CHUNK_SIZE], dtype=tl.int32)

            q_base = pid_b * stride_qb + pid_h * stride_qh
            qe = tl.load(
                Q_ptr + q_base + t_offs[:, None] * stride_qt + (2 * offs_half)[None, :] * stride_qd,
                mask=v_tok[:, None],
                other=0.0,
            ).to(tl.float32)
            qo = tl.load(
                Q_ptr + q_base + t_offs[:, None] * stride_qt + (2 * offs_half + 1)[None, :] * stride_qd,
                mask=v_tok[:, None],
                other=0.0,
            ).to(tl.float32)
            ke = tl.load(
                K_ptr + q_base + t_offs[:, None] * stride_qt + (2 * offs_half)[None, :] * stride_qd,
                mask=v_tok[:, None],
                other=0.0,
            ).to(tl.float32)
            ko = tl.load(
                K_ptr + q_base + t_offs[:, None] * stride_qt + (2 * offs_half + 1)[None, :] * stride_qd,
                mask=v_tok[:, None],
                other=0.0,
            ).to(tl.float32)
            vc = tl.load(
                V_ptr + q_base + t_offs[:, None] * stride_qt + offs_d[None, :] * stride_qd,
                mask=v_tok[:, None],
                other=0.0,
            ).to(tl.float32)

            ang = -(c_idx[:, None] * th[None, :])
            ca = tl.cos(ang)
            sa = tl.sin(ang)
            qe_r = (ca * qe - sa * qo) * v_f[:, None]
            qo_r = (sa * qe + ca * qo) * v_f[:, None]
            ke_r = (ca * ke - sa * ko) * v_f[:, None]
            ko_r = (sa * ke + ca * ko) * v_f[:, None]

            ab_base = pid_b * stride_ab + pid_h * stride_ah
            gl_c = tl.load(G_ptr + ab_base + t_offs * stride_at, mask=v_tok, other=0.0).to(tl.float32)
            bp_c = tl.load(B_ptr + ab_base + t_offs * stride_at, mask=v_tok, other=0.0).to(tl.float32)

            be_c = tl.where(v_tok, tl.sigmoid(bp_c), 0.0)
            log_g = tl.where(v_tok & (r_flag == 0), _tl_logsigmoid(gl_c), 0.0)
            cs = tl.cumsum(log_g, axis=0)
            diff = cs[:, None] - cs[None, :]
            same_seg = seg_id[:, None] == seg_id[None, :]
            g_mat = tl.where(tril_mask & same_seg, tl.exp(tl.where(tril_mask & same_seg, diff, 0.0)), 0.0)

            seg_zero = seg_id == 0
            g_pref = tl.where(seg_zero, tl.exp(tl.where(seg_zero, cs, 0.0)), 0.0)
            last_seg = tl.sum(tl.where(offs_c == (CHUNK_SIZE - 1), seg_id, 0), axis=0)
            cs_last = tl.sum(tl.where(offs_c == (CHUNK_SIZE - 1), cs, 0.0), axis=0)
            same_end = seg_id == last_seg
            g_end = tl.where(same_end, tl.exp(tl.where(same_end, cs_last - cs, 0.0)), 0.0)
            g_tot = tl.where(last_seg == 0, tl.exp(cs_last), 0.0)

            kk = _k1_dot(ke_r, tl.trans(ke_r), USE_BF16_DOT) + _k1_dot(ko_r, tl.trans(ko_r), USE_BF16_DOT)
            qk = _k1_dot(qe_r, tl.trans(ke_r), USE_BF16_DOT) + _k1_dot(qo_r, tl.trans(ko_r), USE_BF16_DOT)

            # 4x16 block-triangular WY inversion: 15 parallel intra-block steps + 2 Tensor-Core tl.dot squarings
            m_strict = be_c[:, None] * (g_mat * tl.where(tril_strict, 1.0, 0.0)) * kk
            m_diag = tl.where(same_blk, m_strict, 0.0)
            m_off = tl.where(same_blk, 0.0, m_strict)

            rhs_w = be_c[:, None] * vc
            rhs_pe = (be_c * g_pref)[:, None] * ke_r
            rhs_po = (be_c * g_pref)[:, None] * ko_r
            z_w = rhs_w
            z_pe = rhs_pe
            z_po = rhs_po
            k_off = m_off
            for ri in range(1, 16):
                rm = loc_id == ri
                m_ri = tl.where(rm[:, None], m_diag, 0.0)
                corr_w = _k1_dot(m_ri, z_w, USE_BF16_DOT)
                corr_pe = _k1_dot(m_ri, z_pe, USE_BF16_DOT)
                corr_po = _k1_dot(m_ri, z_po, USE_BF16_DOT)
                corr_k = _k1_dot(m_ri, k_off, USE_BF16_DOT)
                z_w = tl.where(rm[:, None], rhs_w - corr_w, z_w)
                z_pe = tl.where(rm[:, None], rhs_pe - corr_pe, z_pe)
                z_po = tl.where(rm[:, None], rhs_po - corr_po, z_po)
                k_off = tl.where(rm[:, None], m_off - corr_k, k_off)

            k2_sq = _k1_dot(k_off, k_off, USE_BF16_DOT)
            inv_k = _k1_dot(eye_c - k_off, eye_c + k2_sq, USE_BF16_DOT)
            u_w = _k1_dot(inv_k, z_w, USE_BF16_DOT)
            u_pe = _k1_dot(inv_k, z_pe, USE_BF16_DOT)
            u_po = _k1_dot(inv_k, z_po, USE_BF16_DOT)

            u_c = u_w - (_k1_dot(u_pe, s_e, USE_BF16_DOT) + _k1_dot(u_po, s_o, USE_BF16_DOT))
            a_qk = qk * g_mat
            q_ge = qe_r * g_pref[:, None]
            q_go = qo_r * g_pref[:, None]
            k_ende = ke_r * g_end[:, None]
            k_endo = ko_r * g_end[:, None]

            o_c = (
                _k1_dot(q_ge, s_e, USE_BF16_DOT)
                + _k1_dot(q_go, s_o, USE_BF16_DOT)
                + _k1_dot(a_qk, u_c, USE_BF16_DOT)
            )
            se_hat = g_tot * s_e + _k1_dot(tl.trans(k_ende), u_c, USE_BF16_DOT)
            so_hat = g_tot * s_o + _k1_dot(tl.trans(k_endo), u_c, USE_BF16_DOT)

            ex_ang = c_end * th[:, None]
            cex = tl.cos(ex_ang)
            sex = tl.sin(ex_ang)
            s_e = cex * se_hat - sex * so_hat
            s_o = sex * se_hat + cex * so_hat

            o_ptrs = Out_ptr + q_base + t_offs[:, None] * stride_qt + offs_d[None, :] * stride_qd
            tl.store(o_ptrs, o_c * v_f[:, None], mask=t_in[:, None])

        tl.store(S_final_ptr + s_base + (2 * offs_half)[:, None] * stride_si + offs_d[None, :] * stride_sj, s_e)
        tl.store(S_final_ptr + s_base + (2 * offs_half + 1)[:, None] * stride_si + offs_d[None, :] * stride_sj, s_o)

    @triton.jit
    def _genk2_k1_tc_delta_fwd_kernel(
        Q_ptr,
        K_ptr,
        V_ptr,
        A_ptr,
        B_ptr,
        Valid_ptr,
        Reset_ptr,
        S_init_ptr,
        S_ckpt_ptr,
        Out_ptr,
        S_final_ptr,
        stride_qb,
        stride_qt,
        stride_qh,
        stride_qd,
        stride_ab,
        stride_at,
        stride_ah,
        stride_vb,
        stride_vt,
        stride_sb,
        stride_sh,
        stride_si,
        stride_sj,
        stride_cb,
        stride_cc,
        stride_ch,
        stride_ci,
        stride_cj,
        T_len,
        n_chunks,
        has_reset: tl.constexpr,
        CHUNK_SIZE: tl.constexpr,
        D_HEAD: tl.constexpr,
        USE_BF16_DOT: tl.constexpr,
    ):
        """Gen-K2 Branch B (FastDelta): 4x16 block-triangular WY solve + BF16 Tensor-Core tl.dot."""
        pid_b = tl.program_id(0)
        pid_h = tl.program_id(1)

        offs_c = tl.arange(0, CHUNK_SIZE)
        offs_d = tl.arange(0, D_HEAD)
        tril_mask = offs_c[:, None] >= offs_c[None, :]
        tril_strict = offs_c[:, None] > offs_c[None, :]
        blk_id = offs_c // 16
        loc_id = offs_c % 16
        same_blk = blk_id[:, None] == blk_id[None, :]
        eye_c = tl.where(offs_c[:, None] == offs_c[None, :], 1.0, 0.0)

        s_base = pid_b * stride_sb + pid_h * stride_sh
        s_cur = tl.load(S_init_ptr + s_base + offs_d[:, None] * stride_si + offs_d[None, :] * stride_sj).to(tl.float32)

        for ci in range(0, n_chunks):
            c_ptrs = (
                S_ckpt_ptr
                + pid_b * stride_cb
                + ci * stride_cc
                + pid_h * stride_ch
                + offs_d[:, None] * stride_ci
                + offs_d[None, :] * stride_cj
            )
            tl.store(c_ptrs, s_cur)

            t_offs = ci * CHUNK_SIZE + offs_c
            t_in = t_offs < T_len

            v_tok = tl.load(Valid_ptr + pid_b * stride_vb + t_offs * stride_vt, mask=t_in, other=0).to(tl.int32) > 0
            v_f = tl.where(v_tok, 1.0, 0.0)

            if has_reset:
                r_tok = tl.load(Reset_ptr + pid_b * stride_vb + t_offs * stride_vt, mask=t_in, other=0).to(tl.int32) > 0
                r_flag = tl.where(r_tok & v_tok, 1, 0)
                seg_id = tl.cumsum(r_flag, axis=0)
            else:
                r_flag = tl.zeros([CHUNK_SIZE], dtype=tl.int32)
                seg_id = tl.zeros([CHUNK_SIZE], dtype=tl.int32)

            q_base = pid_b * stride_qb + pid_h * stride_qh
            qc = tl.load(
                Q_ptr + q_base + t_offs[:, None] * stride_qt + offs_d[None, :] * stride_qd, mask=v_tok[:, None], other=0.0
            ).to(tl.float32)
            kc = tl.load(
                K_ptr + q_base + t_offs[:, None] * stride_qt + offs_d[None, :] * stride_qd, mask=v_tok[:, None], other=0.0
            ).to(tl.float32)
            vc = tl.load(
                V_ptr + q_base + t_offs[:, None] * stride_qt + offs_d[None, :] * stride_qd, mask=v_tok[:, None], other=0.0
            ).to(tl.float32)

            ab_base = pid_b * stride_ab + pid_h * stride_ah
            al_c = tl.load(A_ptr + ab_base + t_offs * stride_at, mask=v_tok, other=0.0).to(tl.float32)
            bp_c = tl.load(B_ptr + ab_base + t_offs * stride_at, mask=v_tok, other=0.0).to(tl.float32)

            be_c = tl.where(v_tok, 2.0 * tl.sigmoid(bp_c), 0.0)
            log_a = tl.where(v_tok & (r_flag == 0), _tl_logsigmoid(al_c), 0.0)
            cs = tl.cumsum(log_a, axis=0)
            diff = cs[:, None] - cs[None, :]
            same_seg = seg_id[:, None] == seg_id[None, :]
            g_mat = tl.where(tril_mask & same_seg, tl.exp(tl.where(tril_mask & same_seg, diff, 0.0)), 0.0)

            seg_zero = seg_id == 0
            g_pref = tl.where(seg_zero, tl.exp(tl.where(seg_zero, cs, 0.0)), 0.0)
            last_seg = tl.sum(tl.where(offs_c == (CHUNK_SIZE - 1), seg_id, 0), axis=0)
            cs_last = tl.sum(tl.where(offs_c == (CHUNK_SIZE - 1), cs, 0.0), axis=0)
            same_end = seg_id == last_seg
            g_end = tl.where(same_end, tl.exp(tl.where(same_end, cs_last - cs, 0.0)), 0.0)
            g_tot = tl.where(last_seg == 0, tl.exp(cs_last), 0.0)

            kk = _k1_dot(kc, tl.trans(kc), USE_BF16_DOT)
            qk = _k1_dot(qc, tl.trans(kc), USE_BF16_DOT)

            m_strict = be_c[:, None] * (g_mat * tl.where(tril_strict, 1.0, 0.0)) * kk
            m_diag = tl.where(same_blk, m_strict, 0.0)
            m_off = tl.where(same_blk, 0.0, m_strict)

            rhs_w = be_c[:, None] * vc
            rhs_p = (be_c * g_pref)[:, None] * kc
            z_w = rhs_w
            z_p = rhs_p
            k_off = m_off
            for ri in range(1, 16):
                rm = loc_id == ri
                m_ri = tl.where(rm[:, None], m_diag, 0.0)
                corr_w = _k1_dot(m_ri, z_w, USE_BF16_DOT)
                corr_p = _k1_dot(m_ri, z_p, USE_BF16_DOT)
                corr_k = _k1_dot(m_ri, k_off, USE_BF16_DOT)
                z_w = tl.where(rm[:, None], rhs_w - corr_w, z_w)
                z_p = tl.where(rm[:, None], rhs_p - corr_p, z_p)
                k_off = tl.where(rm[:, None], m_off - corr_k, k_off)

            k2_sq = _k1_dot(k_off, k_off, USE_BF16_DOT)
            inv_k = _k1_dot(eye_c - k_off, eye_c + k2_sq, USE_BF16_DOT)
            u_w = _k1_dot(inv_k, z_w, USE_BF16_DOT)
            u_p = _k1_dot(inv_k, z_p, USE_BF16_DOT)

            s_t = tl.trans(s_cur)
            u_c = u_w - _k1_dot(u_p, s_t, USE_BF16_DOT)
            a_qk = qk * g_mat
            q_g = qc * g_pref[:, None]
            k_end = kc * g_end[:, None]

            o_c = _k1_dot(q_g, s_t, USE_BF16_DOT) + _k1_dot(a_qk, u_c, USE_BF16_DOT)
            s_upd = _k1_dot(tl.trans(u_c), k_end, USE_BF16_DOT)
            s_cur = g_tot * s_cur + s_upd
            o_ptrs = Out_ptr + q_base + t_offs[:, None] * stride_qt + offs_d[None, :] * stride_qd
            tl.store(o_ptrs, o_c * v_f[:, None], mask=t_in[:, None])

        f_ptrs = S_final_ptr + s_base + offs_d[:, None] * stride_si + offs_d[None, :] * stride_sj
        tl.store(f_ptrs, s_cur)


class _GenK2FusedRMSNormQKVFn(torch.autograd.Function):
    """Gen-K2 Fused RMSNorm + single concatenated BF16 Tensor-Core GEMM (zero [M, D] HBM x_norm)."""

    @staticmethod
    def forward(
        ctx: Any,
        x_flat: torch.Tensor,
        rms_weight: torch.Tensor,
        w_qkv_gate: torch.Tensor,
        bias: torch.Tensor | None,
        valid_flat: torch.Tensor | None,
        eps: float,
        use_bf16: bool,
    ) -> torch.Tensor:
        m_rows, d_dim = x_flat.shape
        n_out = int(w_qkv_gate.shape[0])
        dev = x_flat.device
        has_valid = valid_flat is not None
        has_bias = bias is not None

        if x_flat.is_cuda and _HAS_TRITON and use_bf16:
            x_c = x_flat.to(dtype=torch.float32).contiguous()
            w_rms_c = rms_weight.to(dtype=torch.float32).contiguous()
            w_proj_c = w_qkv_gate.to(dtype=torch.bfloat16).contiguous()
            b_c = (
                bias.to(dtype=torch.float32).contiguous()
                if bias is not None
                else x_c.new_empty((0,), dtype=torch.float32)
            )
            v_c = (
                valid_flat.to(dtype=torch.int32).contiguous()
                if valid_flat is not None
                else x_c.new_empty((0,), dtype=torch.int32)
            )

            rstd = torch.empty((m_rows,), device=dev, dtype=torch.float32)
            block_k_r = _min_int(256, 1 << (d_dim - 1).bit_length())
            _genk2_rmsnorm_rstd_kernel[(m_rows,)](
                x_c,
                rstd,
                v_c,
                m_rows,
                D_dim=d_dim,
                BLOCK_K=block_k_r,
                EPS=float(eps),
                HAS_VALID=has_valid,
            )

            out = torch.empty((m_rows, n_out), device=dev, dtype=torch.float32)
            block_m, block_n, block_k = 64, 64, 64
            grid = ((m_rows + block_m - 1) // block_m, (n_out + block_n - 1) // block_n)
            _genk2_fused_rmsnorm_gemm_fwd_kernel[grid](
                x_c,
                w_rms_c,
                rstd,
                w_proj_c,
                b_c,
                out,
                x_c.stride(0),
                x_c.stride(1),
                w_proj_c.stride(0),
                w_proj_c.stride(1),
                out.stride(0),
                out.stride(1),
                m_rows,
                n_out,
                D_dim=d_dim,
                BLOCK_M=block_m,
                BLOCK_N=block_n,
                BLOCK_K=block_k,
                HAS_BIAS=has_bias,
                num_warps=4,
            )
            ctx.eps = float(eps)
            ctx.use_bf16 = True
            ctx.has_bias = has_bias
            ctx.has_valid = has_valid
            ctx.save_for_backward(x_c, w_rms_c, w_proj_c, rstd, v_c)
            return out

        # CPU / FP32 exact reference path (no [M, D] x_norm saved in ctx either!)
        x_f = x_flat.to(dtype=torch.float32)
        if valid_flat is not None:
            x_f = x_f * valid_flat.unsqueeze(-1).to(dtype=torch.float32)
        w_r_f = rms_weight.to(dtype=torch.float32)
        rstd = torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + float(eps)).squeeze(-1)
        if valid_flat is not None:
            rstd = torch.where(valid_flat, rstd, rstd.new_zeros(()))
        x_norm = x_f * rstd.unsqueeze(-1) * w_r_f
        if use_bf16:
            x_g = x_norm.to(dtype=torch.bfloat16)
            w_g = w_qkv_gate.to(dtype=torch.bfloat16)
            b_g = bias.to(dtype=torch.bfloat16) if bias is not None else None
            out = F.linear(x_g, w_g, b_g).to(dtype=torch.float32)
        else:
            b_g = bias.to(dtype=torch.float32) if bias is not None else None
            out = F.linear(x_norm, w_qkv_gate.to(dtype=torch.float32), b_g)

        ctx.eps = float(eps)
        ctx.use_bf16 = bool(use_bf16)
        ctx.has_bias = has_bias
        ctx.has_valid = has_valid
        ctx.save_for_backward(
            x_f,
            w_r_f,
            w_qkv_gate,
            rstd,
            valid_flat if valid_flat is not None else x_f.new_empty((0,), dtype=torch.bool),
        )
        return out

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> tuple[torch.Tensor | None, ...]:
        x_f, w_r_f, w_proj, rstd, v_saved = ctx.saved_tensors
        m_rows, d_dim = x_f.shape
        use_bf16 = bool(ctx.use_bf16)
        has_bias = bool(ctx.has_bias)
        has_valid = bool(ctx.has_valid)

        dy_f = grad_out.to(dtype=torch.float32)
        d_bias = dy_f.sum(dim=0) if has_bias else None

        if x_f.is_cuda and _HAS_TRITON and use_bf16:
            dy_bf16 = dy_f.to(dtype=torch.bfloat16)
            w_bf16 = w_proj.to(dtype=torch.bfloat16)
            dx_norm = torch.matmul(dy_bf16, w_bf16).to(dtype=torch.float32).contiguous()
            dx = torch.empty_like(x_f)
            dw_rms_part = torch.empty_like(x_f)
            x_norm_bf16 = torch.empty((m_rows, d_dim), device=x_f.device, dtype=torch.bfloat16)
            block_k_r = _min_int(256, 1 << (d_dim - 1).bit_length())
            _genk2_rmsnorm_recompute_bwd_kernel[(m_rows,)](
                x_f,
                w_r_f,
                rstd,
                dx_norm,
                dx,
                dw_rms_part,
                x_norm_bf16,
                m_rows,
                D_dim=d_dim,
                BLOCK_K=block_k_r,
            )
            dw_rms = dw_rms_part.sum(dim=0)
            dw_proj = torch.matmul(dy_bf16.t(), x_norm_bf16).to(dtype=w_proj.dtype)
            if has_valid:
                dx = dx * (v_saved.to(dtype=torch.float32).unsqueeze(-1) > 0.0).to(dtype=torch.float32)
            return dx, dw_rms, dw_proj, d_bias, None, None, None

        # CPU / FP32 recompute backward
        x_hat = x_f * rstd.unsqueeze(-1)
        x_norm = x_hat * w_r_f
        if use_bf16:
            dy_g = dy_f.to(dtype=torch.bfloat16)
            xn_g = x_norm.to(dtype=torch.bfloat16)
            w_g = w_proj.to(dtype=torch.bfloat16)
            dx_norm = torch.matmul(dy_g, w_g).to(dtype=torch.float32)
            dw_proj = torch.matmul(dy_g.t(), xn_g).to(dtype=w_proj.dtype)
        else:
            dx_norm = torch.matmul(dy_f, w_proj.to(dtype=torch.float32))
            dw_proj = torch.matmul(dy_f.t(), x_norm).to(dtype=w_proj.dtype)

        dy_w = dx_norm * w_r_f
        c_term = (dy_w * x_hat).mean(dim=-1, keepdim=True)
        dx = rstd.unsqueeze(-1) * (dy_w - x_hat * c_term)
        if has_valid:
            dx = dx * v_saved.unsqueeze(-1).to(dtype=torch.float32)
        dw_rms = (dx_norm * x_hat).sum(dim=0)
        return dx.to(dtype=x_f.dtype), dw_rms, dw_proj, d_bias, None, None, None


class GenK2FusedRMSNormQKV(nn.Module):
    """Gen-K2 Fused RMSNorm -> single concatenated BF16 Tensor-Core GEMM split into L0/L1/Gate views."""

    def __init__(
        self,
        d_model: int,
        split_sizes: tuple[int, ...],
        *,
        bias: bool = False,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.split_sizes = tuple(int(s) for s in split_sizes)
        self.total_out = sum(self.split_sizes)
        self.eps = float(eps)

        self.rms_weight = nn.Parameter(torch.ones(self.d_model, dtype=torch.float32))
        self.w_qkv_gate = nn.Parameter(torch.empty((self.total_out, self.d_model), dtype=torch.float32))
        if bias:
            self.bias = nn.Parameter(torch.zeros(self.total_out, dtype=torch.float32))
        else:
            self.register_parameter("bias", None)
        nn.init.normal_(self.w_qkv_gate, mean=0.0, std=0.5 / math.sqrt(float(self.d_model)))

    def forward(
        self,
        x: torch.Tensor,
        *,
        valid_mask: torch.Tensor | None = None,
        use_bf16: bool = False,
    ) -> tuple[torch.Tensor, ...]:
        b, t_len, d_dim = x.shape
        v_flat = valid_mask.reshape(-1) if valid_mask is not None else None
        packed = _GenK2FusedRMSNormQKVFn.apply(
            x.reshape(-1, d_dim),
            self.rms_weight,
            self.w_qkv_gate,
            self.bias,
            v_flat,
            self.eps,
            bool(use_bf16),
        )
        return packed.view(b, t_len, self.total_out).split(list(self.split_sizes), dim=-1)


class _GenK2K1TCFn(torch.autograd.Function):
    """Gen-K2 BF16 Tensor-Core K1 WY-Delta (4x16 Block-WY fwd + exact Triton reverse-chunk bwd)."""

    @staticmethod
    def forward(
        ctx: Any,
        q_rot: torch.Tensor,
        k_rot: torch.Tensor,
        v_rot: torch.Tensor,
        g_rot: torch.Tensor,
        b_rot: torch.Tensor,
        q_delta: torch.Tensor,
        k_delta: torch.Tensor,
        v_delta: torch.Tensor,
        a_delta: torch.Tensor,
        b_delta: torch.Tensor,
        rot_theta: torch.Tensor,
        valid_tok: torch.Tensor,
        s_rot_init: torch.Tensor,
        s_delta_init: torch.Tensor,
        l0_reset_mask: torch.Tensor | None,
        chunk_size: int,
        bf16: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        b, t_len, hr, d_head = q_rot.shape
        hd = int(q_delta.shape[2])
        c_sz = int(chunk_size)
        n_chunks = (t_len + c_sz - 1) // c_sz
        dev = q_rot.device
        has_rst = l0_reset_mask is not None
        val_i = valid_tok.to(dtype=torch.int32).contiguous()
        rst_i = l0_reset_mask.to(dtype=torch.int32).contiguous() if l0_reset_mask is not None else val_i

        s_rot_ckpt = torch.empty((b, n_chunks, hr, d_head, d_head), device=dev, dtype=torch.float32)
        y_rot = torch.empty_like(v_rot, dtype=torch.float32)
        s_rot_fin = torch.empty_like(s_rot_init, dtype=torch.float32)

        q_rc = q_rot.to(dtype=torch.float32).contiguous()
        k_rc = k_rot.to(dtype=torch.float32).contiguous()
        v_rc = v_rot.to(dtype=torch.float32).contiguous()
        g_rc = g_rot.to(dtype=torch.float32).contiguous()
        b_rc = b_rot.to(dtype=torch.float32).contiguous()
        th_c = rot_theta.to(dtype=torch.float32).contiguous()
        sr0 = s_rot_init.to(dtype=torch.float32).contiguous()

        _genk2_k1_tc_rot_fwd_kernel[(b, hr)](
            q_rc, k_rc, v_rc, g_rc, b_rc, th_c, val_i, rst_i, sr0, s_rot_ckpt, y_rot, s_rot_fin,
            q_rc.stride(0), q_rc.stride(1), q_rc.stride(2), q_rc.stride(3),
            g_rc.stride(0), g_rc.stride(1), g_rc.stride(2),
            th_c.stride(0), th_c.stride(1),
            val_i.stride(0), val_i.stride(1),
            sr0.stride(0), sr0.stride(1), sr0.stride(2), sr0.stride(3),
            s_rot_ckpt.stride(0), s_rot_ckpt.stride(1), s_rot_ckpt.stride(2), s_rot_ckpt.stride(3), s_rot_ckpt.stride(4),
            t_len, n_chunks, has_reset=has_rst, CHUNK_SIZE=c_sz, D_HEAD=int(d_head), D_HALF=int(d_head) // 2,
            USE_BF16_DOT=bool(bf16), num_warps=4,
        )

        s_del_ckpt = torch.empty((b, n_chunks, hd, d_head, d_head), device=dev, dtype=torch.float32)
        y_del = torch.empty_like(v_delta, dtype=torch.float32)
        s_del_fin = torch.empty_like(s_delta_init, dtype=torch.float32)

        q_dc = q_delta.to(dtype=torch.float32).contiguous()
        k_dc = k_delta.to(dtype=torch.float32).contiguous()
        v_dc = v_delta.to(dtype=torch.float32).contiguous()
        a_dc = a_delta.to(dtype=torch.float32).contiguous()
        b_dc = b_delta.to(dtype=torch.float32).contiguous()
        sd0 = s_delta_init.to(dtype=torch.float32).contiguous()

        _genk2_k1_tc_delta_fwd_kernel[(b, hd)](
            q_dc, k_dc, v_dc, a_dc, b_dc, val_i, rst_i, sd0, s_del_ckpt, y_del, s_del_fin,
            q_dc.stride(0), q_dc.stride(1), q_dc.stride(2), q_dc.stride(3),
            a_dc.stride(0), a_dc.stride(1), a_dc.stride(2),
            val_i.stride(0), val_i.stride(1),
            sd0.stride(0), sd0.stride(1), sd0.stride(2), sd0.stride(3),
            s_del_ckpt.stride(0), s_del_ckpt.stride(1), s_del_ckpt.stride(2), s_del_ckpt.stride(3), s_del_ckpt.stride(4),
            t_len, n_chunks, has_reset=has_rst, CHUNK_SIZE=c_sz, D_HEAD=int(d_head),
            USE_BF16_DOT=bool(bf16), num_warps=4,
        )

        ctx.chunk_size = c_sz
        ctx.bf16 = bool(bf16)
        ctx.has_reset = has_rst
        ctx.save_for_backward(
            q_rc, k_rc, v_rc, g_rc, b_rc, q_dc, k_dc, v_dc, a_dc, b_dc,
            th_c, val_i, rst_i, s_rot_ckpt, s_del_ckpt,
        )
        return y_rot, y_del, s_rot_fin, s_del_fin

    @staticmethod
    def backward(
        ctx: Any,
        dy_rot: torch.Tensor,
        dy_delta: torch.Tensor,
        ds_rot_final: torch.Tensor,
        ds_delta_final: torch.Tensor,
    ) -> tuple[torch.Tensor | None, ...]:
        (
            q_rc, k_rc, v_rc, g_rc, b_rc, q_dc, k_dc, v_dc, a_dc, b_dc,
            th_c, val_i, rst_i, s_rot_ckpt, s_del_ckpt,
        ) = ctx.saved_tensors
        b, t_len, hr, d_head = q_rc.shape
        hd = int(q_dc.shape[2])
        c_sz = int(ctx.chunk_size)
        n_chunks = (t_len + c_sz - 1) // c_sz

        dyr_c = dy_rot.to(dtype=torch.float32).contiguous()
        ds_rot_c = ds_rot_final.to(dtype=torch.float32).contiguous()
        dq_r = torch.empty_like(q_rc)
        dk_r = torch.empty_like(k_rc)
        dv_r = torch.empty_like(v_rc)
        dg_r = torch.empty_like(g_rc)
        db_r = torch.empty_like(b_rc)
        ds_rot_init = torch.empty_like(ds_rot_c)

        _k1_rot_bwd_kernel[(b, hr)](
            q_rc, k_rc, v_rc, g_rc, b_rc, th_c, val_i, rst_i, s_rot_ckpt, dyr_c, ds_rot_c,
            dq_r, dk_r, dv_r, dg_r, db_r, ds_rot_init,
            q_rc.stride(0), q_rc.stride(1), q_rc.stride(2), q_rc.stride(3),
            g_rc.stride(0), g_rc.stride(1), g_rc.stride(2),
            th_c.stride(0), th_c.stride(1),
            val_i.stride(0), val_i.stride(1),
            ds_rot_c.stride(0), ds_rot_c.stride(1), ds_rot_c.stride(2), ds_rot_c.stride(3),
            s_rot_ckpt.stride(0), s_rot_ckpt.stride(1), s_rot_ckpt.stride(2), s_rot_ckpt.stride(3), s_rot_ckpt.stride(4),
            t_len, n_chunks, ctx.has_reset, c_sz, int(d_head), int(d_head) // 2, ctx.bf16,
            num_stages=(2 if ctx.bf16 else 1),
        )

        dyd_c = dy_delta.to(dtype=torch.float32).contiguous()
        ds_del_c = ds_delta_final.to(dtype=torch.float32).contiguous()
        dq_d = torch.empty_like(q_dc)
        dk_d = torch.empty_like(k_dc)
        dv_d = torch.empty_like(v_dc)
        da_d = torch.empty_like(a_dc)
        db_d = torch.empty_like(b_dc)
        ds_del_init = torch.empty_like(ds_del_c)

        _k1_delta_bwd_kernel[(b, hd)](
            q_dc, k_dc, v_dc, a_dc, b_dc, val_i, rst_i, s_del_ckpt, dyd_c, ds_del_c,
            dq_d, dk_d, dv_d, da_d, db_d, ds_del_init,
            q_dc.stride(0), q_dc.stride(1), q_dc.stride(2), q_dc.stride(3),
            a_dc.stride(0), a_dc.stride(1), a_dc.stride(2),
            val_i.stride(0), val_i.stride(1),
            ds_del_c.stride(0), ds_del_c.stride(1), ds_del_c.stride(2), ds_del_c.stride(3),
            s_del_ckpt.stride(0), s_del_ckpt.stride(1), s_del_ckpt.stride(2), s_del_ckpt.stride(3), s_del_ckpt.stride(4),
            t_len, n_chunks, ctx.has_reset, c_sz, int(d_head), ctx.bf16,
            num_stages=(2 if ctx.bf16 else 1),
        )
        return dq_r, dk_r, dv_r, dg_r, db_r, dq_d, dk_d, dv_d, da_d, db_d, None, None, ds_rot_init, ds_del_init, None, None, None


def genk2_bf16_tc_l0_wy_delta(
    q_rot: torch.Tensor,
    k_rot: torch.Tensor,
    v_rot: torch.Tensor,
    g_rot: torch.Tensor,
    b_rot: torch.Tensor,
    q_delta: torch.Tensor,
    k_delta: torch.Tensor,
    v_delta: torch.Tensor,
    a_delta: torch.Tensor,
    b_delta: torch.Tensor,
    rot_theta: torch.Tensor,
    valid_tok: torch.Tensor,
    s_rot_init: torch.Tensor,
    s_delta_init: torch.Tensor,
    *,
    l0_reset_mask: torch.Tensor | None = None,
    chunk_size: int = 64,
    bf16: bool = True,
    debug_fp32: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Gen-K2 BF16 Tensor-Core K1 WY-Delta (uses 4x16 block-WY Triton kernel on CUDA fwd+bwd)."""
    if (
        q_rot.is_cuda
        and _HAS_TRITON
        and (not debug_fp32)
        and int(chunk_size) == 64
        and int(q_rot.shape[-1]) >= 16
    ):
        return _GenK2K1TCFn.apply(
            q_rot, k_rot, v_rot, g_rot, b_rot, q_delta, k_delta, v_delta, a_delta, b_delta,
            rot_theta, valid_tok, s_rot_init, s_delta_init, l0_reset_mask, int(chunk_size), bool(bf16),
        )
    return fused_chunk_l0_wy_delta(
        q_rot,
        k_rot,
        v_rot,
        g_rot,
        b_rot,
        q_delta,
        k_delta,
        v_delta,
        a_delta,
        b_delta,
        rot_theta,
        valid_tok,
        s_rot_init,
        s_delta_init,
        l0_reset_mask=l0_reset_mask,
        chunk_size=chunk_size,
        bf16=bf16,
        debug_fp32=debug_fp32,
    )


def genk2_k1_tc_forward_only(
    q_rot: torch.Tensor,
    k_rot: torch.Tensor,
    v_rot: torch.Tensor,
    g_rot: torch.Tensor,
    b_rot: torch.Tensor,
    q_delta: torch.Tensor,
    k_delta: torch.Tensor,
    v_delta: torch.Tensor,
    a_delta: torch.Tensor,
    b_delta: torch.Tensor,
    rot_theta: torch.Tensor,
    valid_tok: torch.Tensor,
    s_rot_init: torch.Tensor,
    s_delta_init: torch.Tensor,
    *,
    l0_reset_mask: torch.Tensor | None = None,
    chunk_size: int = 64,
    bf16: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Launch Gen-K2 4x16 block-WY BF16 Tensor-Core K1 forward kernels on CUDA."""
    b, t_len, hr, d_head = q_rot.shape
    hd = int(q_delta.shape[2])
    n_chunks = (t_len + int(chunk_size) - 1) // int(chunk_size)
    dev = q_rot.device
    has_rst = l0_reset_mask is not None
    val_i = valid_tok.to(dtype=torch.int32).contiguous()
    rst_i = l0_reset_mask.to(dtype=torch.int32).contiguous() if l0_reset_mask is not None else val_i

    s_rot_ckpt = torch.empty((b, n_chunks, hr, d_head, d_head), device=dev, dtype=torch.float32)
    y_rot = torch.empty_like(v_rot, dtype=torch.float32)
    s_rot_fin = torch.empty_like(s_rot_init, dtype=torch.float32)

    q_rc = q_rot.to(dtype=torch.float32).contiguous()
    k_rc = k_rot.to(dtype=torch.float32).contiguous()
    v_rc = v_rot.to(dtype=torch.float32).contiguous()
    g_rc = g_rot.to(dtype=torch.float32).contiguous()
    b_rc = b_rot.to(dtype=torch.float32).contiguous()
    th_c = rot_theta.to(dtype=torch.float32).contiguous()
    sr0 = s_rot_init.to(dtype=torch.float32).contiguous()

    _genk2_k1_tc_rot_fwd_kernel[(b, hr)](
        q_rc,
        k_rc,
        v_rc,
        g_rc,
        b_rc,
        th_c,
        val_i,
        rst_i,
        sr0,
        s_rot_ckpt,
        y_rot,
        s_rot_fin,
        q_rc.stride(0),
        q_rc.stride(1),
        q_rc.stride(2),
        q_rc.stride(3),
        g_rc.stride(0),
        g_rc.stride(1),
        g_rc.stride(2),
        th_c.stride(0),
        th_c.stride(1),
        val_i.stride(0),
        val_i.stride(1),
        sr0.stride(0),
        sr0.stride(1),
        sr0.stride(2),
        sr0.stride(3),
        s_rot_ckpt.stride(0),
        s_rot_ckpt.stride(1),
        s_rot_ckpt.stride(2),
        s_rot_ckpt.stride(3),
        s_rot_ckpt.stride(4),
        t_len,
        n_chunks,
        has_reset=has_rst,
        CHUNK_SIZE=int(chunk_size),
        D_HEAD=int(d_head),
        D_HALF=int(d_head) // 2,
        USE_BF16_DOT=bool(bf16),
        num_warps=4,
    )

    s_del_ckpt = torch.empty((b, n_chunks, hd, d_head, d_head), device=dev, dtype=torch.float32)
    y_del = torch.empty_like(v_delta, dtype=torch.float32)
    s_del_fin = torch.empty_like(s_delta_init, dtype=torch.float32)

    q_dc = q_delta.to(dtype=torch.float32).contiguous()
    k_dc = k_delta.to(dtype=torch.float32).contiguous()
    v_dc = v_delta.to(dtype=torch.float32).contiguous()
    a_dc = a_delta.to(dtype=torch.float32).contiguous()
    b_dc = b_delta.to(dtype=torch.float32).contiguous()
    sd0 = s_delta_init.to(dtype=torch.float32).contiguous()

    _genk2_k1_tc_delta_fwd_kernel[(b, hd)](
        q_dc,
        k_dc,
        v_dc,
        a_dc,
        b_dc,
        val_i,
        rst_i,
        sd0,
        s_del_ckpt,
        y_del,
        s_del_fin,
        q_dc.stride(0),
        q_dc.stride(1),
        q_dc.stride(2),
        q_dc.stride(3),
        a_dc.stride(0),
        a_dc.stride(1),
        a_dc.stride(2),
        val_i.stride(0),
        val_i.stride(1),
        sd0.stride(0),
        sd0.stride(1),
        sd0.stride(2),
        sd0.stride(3),
        s_del_ckpt.stride(0),
        s_del_ckpt.stride(1),
        s_del_ckpt.stride(2),
        s_del_ckpt.stride(3),
        s_del_ckpt.stride(4),
        t_len,
        n_chunks,
        has_reset=has_rst,
        CHUNK_SIZE=int(chunk_size),
        D_HEAD=int(d_head),
        USE_BF16_DOT=bool(bf16),
        num_warps=4,
    )
    return y_rot, y_del, s_rot_fin, s_del_fin


# ==============================================================================
# 3. Gen-K3: Profiler-Guided FusedTritonSwiGLU + Recomputation-Lite Backward
# ==============================================================================


if _HAS_TRITON:

    @triton.jit
    def _genk3_fused_rmsnorm_swiglu_act_fwd_kernel(
        X_ptr,
        W_rms_ptr,
        Rstd_ptr,
        W_gate_ptr,
        W_up_ptr,
        Act_ptr,
        stride_xm,
        stride_xk,
        stride_wn,
        stride_wk,
        stride_am,
        stride_an,
        M_rows,
        D_ff,
        D_dim: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        """Single-pass Triton RMSNorm + Gate/Up + SiLU*Up eliminating [B, T, 2*d_ff] HBM buffer."""
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_m = offs_m < M_rows
        mask_n = offs_n < D_ff

        rstd_m = tl.load(Rstd_ptr + offs_m, mask=mask_m, other=0.0).to(tl.float32)
        gate_acc = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
        up_acc = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)

        for k0 in range(0, D_dim, BLOCK_K):
            offs_k = k0 + tl.arange(0, BLOCK_K)
            mask_k = offs_k < D_dim
            x_tile = tl.load(
                X_ptr + offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk,
                mask=mask_m[:, None] & mask_k[None, :],
                other=0.0,
            ).to(tl.float32)
            w_rms_k = tl.load(W_rms_ptr + offs_k, mask=mask_k, other=0.0).to(tl.float32)
            x_norm_bf16 = (x_tile * rstd_m[:, None] * w_rms_k[None, :]).to(tl.bfloat16)

            wg_tile = tl.load(
                W_gate_ptr + offs_n[None, :] * stride_wn + offs_k[:, None] * stride_wk,
                mask=mask_k[:, None] & mask_n[None, :],
                other=0.0,
            ).to(tl.bfloat16)
            wu_tile = tl.load(
                W_up_ptr + offs_n[None, :] * stride_wn + offs_k[:, None] * stride_wk,
                mask=mask_k[:, None] & mask_n[None, :],
                other=0.0,
            ).to(tl.bfloat16)
            gate_acc = gate_acc + tl.dot(x_norm_bf16, wg_tile, out_dtype=tl.float32)
            up_acc = up_acc + tl.dot(x_norm_bf16, wu_tile, out_dtype=tl.float32)

        sig_g = tl.sigmoid(gate_acc)
        act = (gate_acc * sig_g * up_acc).to(tl.bfloat16)
        tl.store(
            Act_ptr + offs_m[:, None] * stride_am + offs_n[None, :] * stride_an,
            act,
            mask=mask_m[:, None] & mask_n[None, :],
        )

    @triton.jit
    def _genk3_swiglu_act_bwd_kernel(
        Gate_ptr,
        Up_ptr,
        dAct_ptr,
        Act_ptr,
        dGate_ptr,
        dUp_ptr,
        N_elems,
        BLOCK_SIZE: tl.constexpr,
    ):
        """Fused Triton SwiGLU activation backward recomputing act, d_gate, d_up in 1 pass."""
        pid = tl.program_id(0)
        offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offs < N_elems
        g = tl.load(Gate_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(Up_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        da = tl.load(dAct_ptr + offs, mask=mask, other=0.0).to(tl.float32)

        s = tl.sigmoid(g)
        silu_g = g * s
        act = silu_g * u
        du = da * silu_g
        dg = da * u * s * (1.0 + g * (1.0 - s))

        tl.store(Act_ptr + offs, act.to(tl.bfloat16), mask=mask)
        tl.store(dGate_ptr + offs, dg.to(tl.bfloat16), mask=mask)
        tl.store(dUp_ptr + offs, du.to(tl.bfloat16), mask=mask)


class _GenK3FusedTritonSwiGLUFn(torch.autograd.Function):
    """Gen-K3 FusedTritonSwiGLU with Recomputation-Lite Backward (zero [B, T, 2*d_ff] saved)."""

    @staticmethod
    def forward(
        ctx: Any,
        h_flat: torch.Tensor,
        rms_weight: torch.Tensor,
        w_gate: torch.Tensor,
        w_up: torch.Tensor,
        w_down: torch.Tensor,
        eps: float,
        t_tile: int,
        use_bf16: bool,
    ) -> torch.Tensor:
        m_rows, d_dim = h_flat.shape
        d_ff = int(w_gate.shape[0])
        dev = h_flat.device

        if h_flat.is_cuda and _HAS_TRITON and use_bf16:
            h_c = h_flat.to(dtype=torch.float32).contiguous()
            w_rms_c = rms_weight.to(dtype=torch.float32).contiguous()
            wg_c = w_gate.to(dtype=torch.bfloat16).contiguous()
            wu_c = w_up.to(dtype=torch.bfloat16).contiguous()
            wd_c = w_down.to(dtype=torch.bfloat16).contiguous()

            rstd = torch.empty((m_rows,), device=dev, dtype=torch.float32)
            block_k_r = _min_int(256, 1 << (d_dim - 1).bit_length())
            _genk2_rmsnorm_rstd_kernel[(m_rows,)](
                h_c,
                rstd,
                h_c.new_empty((0,), dtype=torch.int32),
                m_rows,
                D_dim=d_dim,
                BLOCK_K=block_k_r,
                EPS=float(eps),
                HAS_VALID=False,
            )

            # Only [M, d_ff] BF16 act materialized temporarily; zero [M, 2*d_ff] buffer AND not saved in ctx!
            act_bf16 = torch.empty((m_rows, d_ff), device=dev, dtype=torch.bfloat16)
            block_m, block_n, block_k = 64, 64, 64
            grid = ((m_rows + block_m - 1) // block_m, (d_ff + block_n - 1) // block_n)
            _genk3_fused_rmsnorm_swiglu_act_fwd_kernel[grid](
                h_c,
                w_rms_c,
                rstd,
                wg_c,
                wu_c,
                act_bf16,
                h_c.stride(0),
                h_c.stride(1),
                wg_c.stride(0),
                wg_c.stride(1),
                act_bf16.stride(0),
                act_bf16.stride(1),
                m_rows,
                d_ff,
                D_dim=d_dim,
                BLOCK_M=block_m,
                BLOCK_N=block_n,
                BLOCK_K=block_k,
                num_warps=4,
            )
            mlp_out = F.linear(act_bf16, wd_c).to(dtype=torch.float32)
            out = h_c + mlp_out
            del act_bf16

            ctx.eps = float(eps)
            ctx.t_tile = _max_int(1, int(t_tile))
            ctx.use_bf16 = True
            ctx.save_for_backward(h_c, w_rms_c, w_gate, w_up, w_down, rstd)
            return out

        # CPU / FP32 tiled path: recomputation-lite without saving [M, 2*d_ff] in ctx!
        h_f = h_flat.to(dtype=torch.float32)
        w_r_f = rms_weight.to(dtype=torch.float32)
        rstd = torch.rsqrt(h_f.pow(2).mean(dim=-1, keepdim=True) + float(eps)).squeeze(-1)
        x_norm = h_f * rstd.unsqueeze(-1) * w_r_f
        if use_bf16:
            xn_g = x_norm.to(dtype=torch.bfloat16)
            g_ff = F.linear(xn_g, w_gate.to(dtype=torch.bfloat16)).to(dtype=torch.float32)
            u_ff = F.linear(xn_g, w_up.to(dtype=torch.bfloat16)).to(dtype=torch.float32)
            act = (F.silu(g_ff) * u_ff).to(dtype=torch.bfloat16)
            mlp_out = F.linear(act, w_down.to(dtype=torch.bfloat16)).to(dtype=torch.float32)
        else:
            g_ff = F.linear(x_norm, w_gate.to(dtype=torch.float32))
            u_ff = F.linear(x_norm, w_up.to(dtype=torch.float32))
            act = F.silu(g_ff) * u_ff
            mlp_out = F.linear(act, w_down.to(dtype=torch.float32))

        ctx.eps = float(eps)
        ctx.t_tile = _max_int(1, int(t_tile))
        ctx.use_bf16 = bool(use_bf16)
        ctx.save_for_backward(h_f, w_r_f, w_gate, w_up, w_down, rstd)
        return h_f + mlp_out

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> tuple[torch.Tensor | None, ...]:
        h_f, w_r_f, w_gate, w_up, w_down, rstd = ctx.saved_tensors
        m_rows, d_dim = h_f.shape
        d_ff = int(w_gate.shape[0])
        t_blk = int(ctx.t_tile)
        use_bf16 = bool(ctx.use_bf16)

        dy_all = grad_out.to(dtype=torch.float32)
        dh_out = dy_all.clone()
        dw_rms = torch.zeros_like(w_r_f, dtype=torch.float32)
        dw_gate = torch.zeros_like(w_gate, dtype=torch.float32)
        dw_up = torch.zeros_like(w_up, dtype=torch.float32)
        dw_down = torch.zeros_like(w_down, dtype=torch.float32)

        gemm_dtype = torch.bfloat16 if use_bf16 else torch.float32
        wg_g = w_gate.to(dtype=gemm_dtype)
        wu_g = w_up.to(dtype=gemm_dtype)
        wd_g = w_down.to(dtype=gemm_dtype)

        # Recomputation-Lite Backward in T_tile row chunks (fits comfortably in L2!)
        for r0 in range(0, m_rows, t_blk):
            r1 = _min_int(r0 + t_blk, m_rows)
            n_c = r1 - r0
            h_c = h_f[r0:r1]
            rstd_c = rstd[r0:r1].unsqueeze(-1)
            x_hat_c = h_c * rstd_c
            x_norm_c = x_hat_c * w_r_f
            xn_g = x_norm_c.to(dtype=gemm_dtype)
            dy_c = dy_all[r0:r1].to(dtype=gemm_dtype)

            g_c = F.linear(xn_g, wg_g).to(dtype=torch.float32)
            u_c = F.linear(xn_g, wu_g).to(dtype=torch.float32)
            d_act_c = torch.matmul(dy_c, wd_g).to(dtype=torch.float32)

            if h_f.is_cuda and _HAS_TRITON and use_bf16:
                act_c = torch.empty((n_c, d_ff), device=h_f.device, dtype=torch.bfloat16)
                dg_c = torch.empty((n_c, d_ff), device=h_f.device, dtype=torch.bfloat16)
                du_c = torch.empty((n_c, d_ff), device=h_f.device, dtype=torch.bfloat16)
                n_el = n_c * d_ff
                block_el = 256
                _genk3_swiglu_act_bwd_kernel[((n_el + block_el - 1) // block_el,)](
                    g_c.contiguous(),
                    u_c.contiguous(),
                    d_act_c.contiguous(),
                    act_c,
                    dg_c,
                    du_c,
                    n_el,
                    BLOCK_SIZE=block_el,
                )
            else:
                sig_g = torch.sigmoid(g_c)
                silu_g = g_c * sig_g
                act_c = (silu_g * u_c).to(dtype=gemm_dtype)
                du_c = (d_act_c * silu_g).to(dtype=gemm_dtype)
                dg_c = (d_act_c * u_c * sig_g * (1.0 + g_c * (1.0 - sig_g))).to(dtype=gemm_dtype)

            dw_down.add_(torch.matmul(dy_c.t(), act_c).to(dtype=torch.float32))
            dw_gate.add_(torch.matmul(dg_c.t(), xn_g).to(dtype=torch.float32))
            dw_up.add_(torch.matmul(du_c.t(), xn_g).to(dtype=torch.float32))

            dx_norm_c = (torch.matmul(dg_c, wg_g) + torch.matmul(du_c, wu_g)).to(dtype=torch.float32)
            dy_w = dx_norm_c * w_r_f
            c_term = (dy_w * x_hat_c).mean(dim=-1, keepdim=True)
            dh_out[r0:r1].add_(rstd_c * (dy_w - x_hat_c * c_term))
            dw_rms.add_((dx_norm_c * x_hat_c).sum(dim=0))

        return (
            dh_out.to(dtype=h_f.dtype),
            dw_rms.to(dtype=w_r_f.dtype),
            dw_gate.to(dtype=w_gate.dtype),
            dw_up.to(dtype=w_up.dtype),
            dw_down.to(dtype=w_down.dtype),
            None,
            None,
            None,
        )


class FusedTritonSwiGLU(nn.Module):
    """Gen-K3 Fused RMSNorm + SwiGLU eliminating [B, T, 2*d_ff] HBM intermediate traffic."""

    def __init__(self, d_model: int, d_ff: int, eps: float = 1e-6, t_tile: int = 512) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.d_ff = int(d_ff)
        self.eps = float(eps)
        self.t_tile = int(t_tile)
        self.rms_weight = nn.Parameter(torch.ones(self.d_model, dtype=torch.float32))
        self.w_gate = nn.Parameter(torch.empty((self.d_ff, self.d_model), dtype=torch.float32))
        self.w_up = nn.Parameter(torch.empty((self.d_ff, self.d_model), dtype=torch.float32))
        self.w_down = nn.Parameter(torch.empty((self.d_model, self.d_ff), dtype=torch.float32))
        nn.init.normal_(self.w_gate, mean=0.0, std=0.5 / math.sqrt(float(self.d_model)))
        nn.init.normal_(self.w_up, mean=0.0, std=0.5 / math.sqrt(float(self.d_model)))
        nn.init.normal_(self.w_down, mean=0.0, std=0.5 / math.sqrt(float(self.d_ff)))

    def forward(self, h_mid: torch.Tensor, v_f: torch.Tensor, use_bf16: bool = False) -> torch.Tensor:
        b, t_len, d_dim = h_mid.shape
        out_flat = _GenK3FusedTritonSwiGLUFn.apply(
            h_mid.reshape(-1, d_dim),
            self.rms_weight,
            self.w_gate,
            self.w_up,
            self.w_down,
            self.eps,
            self.t_tile,
            bool(use_bf16),
        )
        return out_flat.view(b, t_len, d_dim) * v_f


class StandardSwiGLUFFN(nn.Module):
    """Standard RMSNorm + SwiGLU baseline used by Gen-K0/K1/K2."""

    def __init__(self, d_model: int, d_ff: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.d_ff = int(d_ff)
        self.eps = float(eps)
        self.rms_weight = nn.Parameter(torch.ones(self.d_model, dtype=torch.float32))
        self.w_gate = nn.Parameter(torch.empty((self.d_ff, self.d_model), dtype=torch.float32))
        self.w_up = nn.Parameter(torch.empty((self.d_ff, self.d_model), dtype=torch.float32))
        self.w_down = nn.Parameter(torch.empty((self.d_model, self.d_ff), dtype=torch.float32))
        nn.init.normal_(self.w_gate, mean=0.0, std=0.5 / math.sqrt(float(self.d_model)))
        nn.init.normal_(self.w_up, mean=0.0, std=0.5 / math.sqrt(float(self.d_model)))
        nn.init.normal_(self.w_down, mean=0.0, std=0.5 / math.sqrt(float(self.d_ff)))

    def forward(self, h_mid: torch.Tensor, v_f: torch.Tensor, use_bf16: bool = False) -> torch.Tensor:
        x_norm = fused_rmsnorm(h_mid.to(dtype=torch.float32), self.rms_weight, eps=self.eps)
        w_gu = torch.cat([self.w_gate, self.w_up], dim=0)
        if use_bf16:
            g_ff, u_ff = F.linear(x_norm.to(dtype=torch.bfloat16), w_gu.to(dtype=torch.bfloat16)).chunk(2, dim=-1)
            mlp = F.linear(F.silu(g_ff) * u_ff, self.w_down.to(dtype=torch.bfloat16)).to(dtype=torch.float32)
        else:
            g_ff, u_ff = F.linear(x_norm, w_gu.to(dtype=torch.float32)).chunk(2, dim=-1)
            mlp = F.linear(F.silu(g_ff) * u_ff, self.w_down.to(dtype=torch.float32))
        return (h_mid.to(dtype=torch.float32) + mlp) * v_f


# ==============================================================================
# 3B. Gen-K4: FP32-Adjoint High-Occupancy SwiGLU, Sparse Top-2 K2 & QKV
# ==============================================================================


if _HAS_TRITON:

    @triton.jit
    def _genk4_chol_8x8(A_mat, offs_d, diag_floor):
        """FP32 8x8 Cholesky with scale-adaptive floor guard preventing rank-1 blowup."""
        row_i = offs_d[:, None]
        col_j = offs_d[None, :]
        safe_floor = tl.where(diag_floor > 1e-12, diag_floor, 1e-12)
        M = A_mat
        L = tl.zeros([8, 8], dtype=tl.float32)
        for k in tl.static_range(8):
            m_kk = tl.sum(tl.where((row_i == k) & (col_j == k), M, 0.0))
            is_pd = m_kk > safe_floor
            l_kk = tl.sqrt(tl.where(is_pd, m_kk, safe_floor))
            m_col_k = tl.sum(tl.where(col_j == k, M, 0.0), axis=1)
            l_col_k = tl.where(
                is_pd,
                tl.where(offs_d >= k, m_col_k / l_kk, 0.0),
                tl.where(offs_d == k, l_kk, 0.0),
            )
            L = tl.where(col_j == k, l_col_k[:, None], L)
            upd_mask = (row_i > k) & (col_j > k)
            M = tl.where(upd_mask, M - l_col_k[:, None] * l_col_k[None, :], M)
        return L

    @triton.jit
    def _genk4_subblock_summary_kernel(
        V_ptr,
        TopIdx_ptr,
        GWrite_ptr,
        ZErase_ptr,
        Valid_ptr,
        A_mu_ptr,
        B_mu_ptr,
        Gam_sub_ptr,
        M0_sub_ptr,
        V1_sub_ptr,
        S2_sub_ptr,
        Touched_ptr,
        stride_vb,
        stride_vt,
        stride_vh,
        stride_vd,
        stride_kb,
        stride_kt,
        stride_kh,
        stride_kk,
        stride_valb,
        stride_valt,
        stride_sb,
        stride_ss,
        stride_sh,
        stride_sn,
        stride_v1d,
        stride_m0i,
        stride_m0j,
        T_len,
        H_L1,
        SUBBLOCK_SIZE: tl.constexpr,
        LAMBDA_MIN: tl.constexpr,
    ):
        """Gen-K4 Stage 1 ((B*H_l1, N_subblocks)): Parallel FP32 subblock affine summary."""
        pid_bh = tl.program_id(0)
        pid_s = tl.program_id(1)
        pid_b = pid_bh // H_L1
        pid_h = pid_bh % H_L1

        offs_d = tl.arange(0, 8)
        row_i = offs_d[:, None]
        col_j = offs_d[None, :]
        is_diag = row_i == col_j
        eye_f = tl.where(is_diag, 1.0, 0.0)

        sub_base = pid_b * stride_sb + pid_s * stride_ss + pid_h * stride_sh
        t_start = pid_s * SUBBLOCK_SIZE

        for t_rel in range(0, SUBBLOCK_SIZE):
            t = t_start + t_rel
            t_in = t < T_len
            safe_t = tl.where(t_in, t, 0)
            t_valid = t_in & (
                tl.load(Valid_ptr + pid_b * stride_valb + safe_t * stride_valt).to(tl.int32) > 0
            )
            mask_1d = (offs_d >= 0) & t_valid
            mask_2d = ((row_i >= 0) & (col_j >= 0)) & t_valid

            vt = tl.load(
                V_ptr + pid_b * stride_vb + safe_t * stride_vt + pid_h * stride_vh + offs_d * stride_vd,
                mask=mask_1d,
                other=0.0,
            ).to(tl.float32)

            k_base = pid_b * stride_kb + safe_t * stride_kt + pid_h * stride_kh
            idx0 = tl.load(TopIdx_ptr + k_base + 0 * stride_kk, mask=t_in, other=0).to(tl.int32)
            idx1 = tl.load(TopIdx_ptr + k_base + 1 * stride_kk, mask=t_in, other=0).to(tl.int32)
            gw0 = tl.load(GWrite_ptr + k_base + 0 * stride_kk, mask=t_in, other=0.0).to(tl.float32)
            gw1 = tl.load(GWrite_ptr + k_base + 1 * stride_kk, mask=t_in, other=0.0).to(tl.float32)
            ze0 = tl.load(ZErase_ptr + k_base + 0 * stride_kk, mask=t_in, other=0.0).to(tl.float32)
            ze1 = tl.load(ZErase_ptr + k_base + 1 * stride_kk, mask=t_in, other=0.0).to(tl.float32)

            off0 = sub_base + idx0 * stride_sn
            a0 = tl.load(A_mu_ptr + off0, mask=t_valid, other=1.0).to(tl.float32)
            b0 = tl.load(B_mu_ptr + off0 * stride_v1d + offs_d, mask=mask_1d, other=0.0).to(tl.float32)
            gs0 = tl.load(Gam_sub_ptr + off0, mask=t_valid, other=1.0).to(tl.float32)
            m0_0 = tl.load(
                M0_sub_ptr + off0 * stride_m0i + row_i * stride_m0j + col_j, mask=mask_2d, other=0.0
            ).to(tl.float32)
            v1_0 = tl.load(V1_sub_ptr + off0 * stride_v1d + offs_d, mask=mask_1d, other=0.0).to(tl.float32)
            s2_0 = tl.load(S2_sub_ptr + off0, mask=t_valid, other=0.0).to(tl.float32)

            sp_ze0 = tl.where(ze0 > 20.0, ze0, tl.log(1.0 + tl.exp(ze0)))
            gam0 = tl.exp(-sp_ze0 * gw0)
            r0 = vt - b0
            a0_n = (1.0 - gw0) * a0
            b0_n = b0 + gw0 * r0
            gs0_n = gam0 * gs0
            m0_0_n = gam0 * m0_0 + gw0 * (r0[:, None] * r0[None, :]) + (1.0 - gam0) * LAMBDA_MIN * eye_f
            v1_0_n = gam0 * v1_0 + gw0 * a0 * r0
            s2_0_n = gam0 * s2_0 + gw0 * a0 * a0

            tl.store(A_mu_ptr + off0, a0_n, mask=t_valid)
            tl.store(B_mu_ptr + off0 * stride_v1d + offs_d, b0_n, mask=mask_1d)
            tl.store(Gam_sub_ptr + off0, gs0_n, mask=t_valid)
            tl.store(M0_sub_ptr + off0 * stride_m0i + row_i * stride_m0j + col_j, m0_0_n, mask=mask_2d)
            tl.store(V1_sub_ptr + off0 * stride_v1d + offs_d, v1_0_n, mask=mask_1d)
            tl.store(S2_sub_ptr + off0, s2_0_n, mask=t_valid)
            tl.store(Touched_ptr + off0, 1, mask=t_valid)

            off1 = sub_base + idx1 * stride_sn
            a1 = tl.load(A_mu_ptr + off1, mask=t_valid, other=1.0).to(tl.float32)
            b1 = tl.load(B_mu_ptr + off1 * stride_v1d + offs_d, mask=mask_1d, other=0.0).to(tl.float32)
            gs1 = tl.load(Gam_sub_ptr + off1, mask=t_valid, other=1.0).to(tl.float32)
            m0_1 = tl.load(
                M0_sub_ptr + off1 * stride_m0i + row_i * stride_m0j + col_j, mask=mask_2d, other=0.0
            ).to(tl.float32)
            v1_1 = tl.load(V1_sub_ptr + off1 * stride_v1d + offs_d, mask=mask_1d, other=0.0).to(tl.float32)
            s2_1 = tl.load(S2_sub_ptr + off1, mask=t_valid, other=0.0).to(tl.float32)

            sp_ze1 = tl.where(ze1 > 20.0, ze1, tl.log(1.0 + tl.exp(ze1)))
            gam1 = tl.exp(-sp_ze1 * gw1)
            r1 = vt - b1
            a1_n = (1.0 - gw1) * a1
            b1_n = b1 + gw1 * r1
            gs1_n = gam1 * gs1
            m0_1_n = gam1 * m0_1 + gw1 * (r1[:, None] * r1[None, :]) + (1.0 - gam1) * LAMBDA_MIN * eye_f
            v1_1_n = gam1 * v1_1 + gw1 * a1 * r1
            s2_1_n = gam1 * s2_1 + gw1 * a1 * a1

            tl.store(A_mu_ptr + off1, a1_n, mask=t_valid)
            tl.store(B_mu_ptr + off1 * stride_v1d + offs_d, b1_n, mask=mask_1d)
            tl.store(Gam_sub_ptr + off1, gs1_n, mask=t_valid)
            tl.store(M0_sub_ptr + off1 * stride_m0i + row_i * stride_m0j + col_j, m0_1_n, mask=mask_2d)
            tl.store(V1_sub_ptr + off1 * stride_v1d + offs_d, v1_1_n, mask=mask_1d)
            tl.store(S2_sub_ptr + off1, s2_1_n, mask=t_valid)
            tl.store(Touched_ptr + off1, 1, mask=t_valid)

    @triton.jit
    def _genk4_prefix_scan_fwd_kernel(
        Mu0_ptr,
        L0_ptr,
        A_mu_ptr,
        B_mu_ptr,
        Gam_sub_ptr,
        M0_sub_ptr,
        V1_sub_ptr,
        S2_sub_ptr,
        Touched_ptr,
        J_act_ptr,
        Diag_pos_ptr,
        Mu_ckpt_ptr,
        L_ckpt_ptr,
        L_end_ckpt_ptr,
        Mu_final_ptr,
        L_final_ptr,
        stride_m0b,
        stride_m0h,
        stride_m0n,
        stride_m0d,
        stride_l0b,
        stride_l0h,
        stride_l0n,
        stride_l0p,
        stride_sb,
        stride_ss,
        stride_sh,
        stride_sn,
        stride_v1d,
        stride_m0i,
        stride_m0j,
        H_L1,
        n_subblocks,
        APPLY_SOFTPLUS: tl.constexpr,
        LAMBDA_MIN: tl.constexpr,
    ):
        """Gen-K4 Stage 2: O(N_subblocks) FP32 prefix scan with 1e-6*tr(A) SPD floor + L L^T resync."""
        pid_bh = tl.program_id(0)
        pid_n = tl.program_id(1)
        pid_b = pid_bh // H_L1
        pid_h = pid_bh % H_L1

        offs_d = tl.arange(0, 8)
        row_i = offs_d[:, None]
        col_j = offs_d[None, :]
        is_diag = row_i == col_j
        is_strict_lower = row_i > col_j
        is_tril = row_i >= col_j
        pack_idx = tl.where(is_diag, row_i, 8 + (row_i * (row_i - 1)) // 2 + col_j)

        mu_base = pid_b * stride_m0b + pid_h * stride_m0h + pid_n * stride_m0n
        mu_cur = tl.load(Mu0_ptr + mu_base + offs_d * stride_m0d).to(tl.float32)

        l_base = pid_b * stride_l0b + pid_h * stride_l0h + pid_n * stride_l0n
        l_raw = tl.load(L0_ptr + l_base + pack_idx * stride_l0p, mask=is_tril, other=0.0).to(tl.float32)
        if APPLY_SOFTPLUS:
            l_diag = tl.where(l_raw > 20.0, l_raw, tl.log(1.0 + tl.exp(l_raw))) + 1e-5
        else:
            l_diag = tl.where(l_raw > 1e-5, l_raw, 1e-5)
        L_cur = tl.where(is_diag, l_diag, tl.where(is_strict_lower, l_raw, 0.0))
        A_cur = _k2_llt_8x8(L_cur, offs_d)

        for s in range(0, n_subblocks):
            off_s = pid_b * stride_sb + s * stride_ss + pid_h * stride_sh + pid_n * stride_sn
            tl.store(Mu_ckpt_ptr + off_s * stride_v1d + offs_d, mu_cur)
            tl.store(L_ckpt_ptr + off_s * stride_m0i + row_i * stride_m0j + col_j, L_cur)

            t_flag = tl.load(Touched_ptr + off_s).to(tl.int32) > 0
            a_s = tl.load(A_mu_ptr + off_s).to(tl.float32)
            b_s = tl.load(B_mu_ptr + off_s * stride_v1d + offs_d).to(tl.float32)
            gs_s = tl.load(Gam_sub_ptr + off_s).to(tl.float32)
            m0_s = tl.load(M0_sub_ptr + off_s * stride_m0i + row_i * stride_m0j + col_j).to(tl.float32)
            v1_s = tl.load(V1_sub_ptr + off_s * stride_v1d + offs_d).to(tl.float32)
            s2_s = tl.load(S2_sub_ptr + off_s).to(tl.float32)

            mu_next = a_s * mu_cur + b_s
            cross = v1_s[:, None] * mu_cur[None, :] + mu_cur[:, None] * v1_s[None, :]
            quad = s2_s * (mu_cur[:, None] * mu_cur[None, :])
            A_raw = gs_s * A_cur + m0_s - cross + quad
            A_sym = 0.5 * (A_raw + tl.trans(A_raw))
            diag_A = tl.sum(tl.where(is_diag, A_sym, 0.0), axis=1)
            diag_pos = diag_A > 0.0
            tr_next = tl.sum(tl.where(diag_pos, diag_A, 0.0))
            jitter_rel = 1e-6 * tr_next
            j_act = jitter_rel > LAMBDA_MIN
            jitter = tl.where(j_act, jitter_rel, 0.0)
            chol_floor = tl.where(j_act, jitter_rel, 1e-7)
            A_spd = A_sym + tl.where(is_diag, jitter, 0.0)
            L_next = _genk4_chol_8x8(A_spd, offs_d, chol_floor)
            A_next_spd = _k2_llt_8x8(L_next, offs_d)

            tl.store(J_act_ptr + off_s, tl.where(t_flag & j_act, 1, 0))
            tl.store(Diag_pos_ptr + off_s * stride_v1d + offs_d, tl.where(t_flag & diag_pos, 1, 0))

            mu_cur = tl.where(t_flag, mu_next, mu_cur)
            A_cur = tl.where(t_flag, A_next_spd, A_cur)
            L_cur = tl.where(t_flag, L_next, L_cur)
            tl.store(L_end_ckpt_ptr + off_s * stride_m0i + row_i * stride_m0j + col_j, L_cur)

        tl.store(Mu_final_ptr + mu_base + offs_d * stride_m0d, mu_cur)
        tl.store(L_final_ptr + l_base + pack_idx * stride_l0p, L_cur, mask=is_tril)

    @triton.jit
    def _genk4_subblock_readout_fwd_kernel(
        V_ptr,
        TopIdx_ptr,
        GWrite_ptr,
        ZErase_ptr,
        PBias_ptr,
        Valid_ptr,
        Mu_sub_ptr,
        L_sub_ptr,
        Mu_in_hist_ptr,
        L_in_hist_ptr,
        Out_ro_ptr,
        Out_dl_ptr,
        Out_mh_ptr,
        stride_vb,
        stride_vt,
        stride_vh,
        stride_vd,
        stride_kb,
        stride_kt,
        stride_kh,
        stride_kk,
        stride_valb,
        stride_valt,
        stride_ms_b,
        stride_ms_s,
        stride_ms_h,
        stride_ms_n,
        stride_ms_d,
        stride_ls_b,
        stride_ls_s,
        stride_ls_h,
        stride_ls_n,
        stride_ls_i,
        stride_ls_j,
        stride_mh_b,
        stride_mh_t,
        stride_mh_h,
        stride_mh_k,
        stride_mh_d,
        stride_lh_b,
        stride_lh_t,
        stride_lh_h,
        stride_lh_k,
        stride_lh_i,
        stride_lh_j,
        stride_ob,
        stride_ot,
        stride_oh,
        stride_od,
        stride_sb,
        stride_st,
        stride_sh,
        T_len,
        H_L1,
        SUBBLOCK_SIZE: tl.constexpr,
        LAMBDA_MIN: tl.constexpr,
    ):
        """Gen-K4 Stage 3 ((B*H_l1, N_subblocks)): FP32 parallel readout with 1e-6*tr(A) SPD floor."""
        pid_bh = tl.program_id(0)
        pid_s = tl.program_id(1)
        pid_b = pid_bh // H_L1
        pid_h = pid_bh % H_L1

        offs_d = tl.arange(0, 8)
        row_i = offs_d[:, None]
        col_j = offs_d[None, :]
        is_diag = row_i == col_j

        mw_base = pid_b * stride_ms_b + pid_s * stride_ms_s + pid_h * stride_ms_h
        lw_base = pid_b * stride_ls_b + pid_s * stride_ls_s + pid_h * stride_ls_h
        t_start = pid_s * SUBBLOCK_SIZE

        for t_rel in range(0, SUBBLOCK_SIZE):
            t = t_start + t_rel
            t_in = t < T_len
            safe_t = tl.where(t_in, t, 0)
            t_valid = t_in & (
                tl.load(Valid_ptr + pid_b * stride_valb + safe_t * stride_valt).to(tl.int32) > 0
            )
            mask_in_1d = (offs_d >= 0) & t_in
            mask_in_2d = ((row_i >= 0) & (col_j >= 0)) & t_in
            mask_v_1d = (offs_d >= 0) & t_valid
            mask_v_2d = ((row_i >= 0) & (col_j >= 0)) & t_valid

            vt = tl.load(
                V_ptr + pid_b * stride_vb + safe_t * stride_vt + pid_h * stride_vh + offs_d * stride_vd,
                mask=mask_in_1d,
                other=0.0,
            ).to(tl.float32)

            k_base = pid_b * stride_kb + safe_t * stride_kt + pid_h * stride_kh
            idx0 = tl.load(TopIdx_ptr + k_base + 0 * stride_kk, mask=t_in, other=0).to(tl.int32)
            idx1 = tl.load(TopIdx_ptr + k_base + 1 * stride_kk, mask=t_in, other=0).to(tl.int32)
            gw0 = tl.load(GWrite_ptr + k_base + 0 * stride_kk, mask=t_in, other=0.0).to(tl.float32)
            gw1 = tl.load(GWrite_ptr + k_base + 1 * stride_kk, mask=t_in, other=0.0).to(tl.float32)
            ze0 = tl.load(ZErase_ptr + k_base + 0 * stride_kk, mask=t_in, other=0.0).to(tl.float32)
            ze1 = tl.load(ZErase_ptr + k_base + 1 * stride_kk, mask=t_in, other=0.0).to(tl.float32)
            pb0 = tl.load(PBias_ptr + k_base + 0 * stride_kk, mask=t_in, other=0.0).to(tl.float32)
            pb1 = tl.load(PBias_ptr + k_base + 1 * stride_kk, mask=t_in, other=0.0).to(tl.float32)

            # Booth 0
            mu0 = tl.load(
                Mu_sub_ptr + mw_base + idx0 * stride_ms_n + offs_d * stride_ms_d, mask=mask_in_1d, other=0.0
            ).to(tl.float32)
            L0 = tl.load(
                L_sub_ptr + lw_base + idx0 * stride_ls_n + row_i * stride_ls_i + col_j * stride_ls_j,
                mask=mask_in_2d,
                other=0.0,
            ).to(tl.float32)
            mh_base0 = pid_b * stride_mh_b + safe_t * stride_mh_t + pid_h * stride_mh_h + 0 * stride_mh_k
            lh_base0 = pid_b * stride_lh_b + safe_t * stride_lh_t + pid_h * stride_lh_h + 0 * stride_lh_k
            tl.store(Mu_in_hist_ptr + mh_base0 + offs_d * stride_mh_d, mu0, mask=mask_in_1d)
            tl.store(L_in_hist_ptr + lh_base0 + row_i * stride_lh_i + col_j * stride_lh_j, L0, mask=mask_in_2d)

            diag_b0 = tl.sum(tl.where(is_diag, L0, 0.0), axis=1)
            diag_b0_safe = tl.where(diag_b0 > 1e-24, diag_b0, 1e-24)
            err0 = vt - mu0
            wh0 = tl.sum(L0 * err0[:, None], axis=0)
            mahal0 = tl.sum(wh0 * wh0)
            sp_ze0 = tl.where(ze0 > 20.0, ze0, tl.log(1.0 + tl.exp(ze0)))
            gam0 = tl.exp(-sp_ze0 * gw0)
            LLT0 = _k2_llt_8x8(L0, offs_d)
            A0_raw = (
                gam0 * LLT0
                + gw0 * (err0[:, None] * err0[None, :])
                + tl.where(is_diag, (1.0 - gam0) * LAMBDA_MIN, 0.0)
            )
            A0_sym = 0.5 * (A0_raw + tl.trans(A0_raw))
            diag_a0_s = tl.sum(tl.where(is_diag, A0_sym, 0.0), axis=1)
            tr0 = tl.sum(tl.where(diag_a0_s > 0.0, diag_a0_s, 0.0))
            j0_rel = 1e-6 * tr0
            j0_act = j0_rel > LAMBDA_MIN
            jitter0 = tl.where(j0_act, j0_rel, 0.0)
            chol_floor0 = tl.where(j0_act, j0_rel, 1e-7)
            A0_spd = A0_sym + tl.where(is_diag, jitter0, 0.0)
            L0_new = _genk4_chol_8x8(A0_spd, offs_d, chol_floor0)
            mu0_new = mu0 + gw0 * err0
            L0_out = tl.where(t_valid, L0_new, L0)
            mu0_out = tl.where(t_valid, mu0_new, mu0)
            tl.store(Mu_sub_ptr + mw_base + idx0 * stride_ms_n + offs_d * stride_ms_d, mu0_out, mask=mask_v_1d)
            tl.store(
                L_sub_ptr + lw_base + idx0 * stride_ls_n + row_i * stride_ls_i + col_j * stride_ls_j,
                L0_out,
                mask=mask_v_2d,
            )
            diag_a0 = tl.sum(tl.where(is_diag, L0_out, 0.0), axis=1)
            diag_a0_safe = tl.where(diag_a0 > 1e-24, diag_a0, 1e-24)
            dlb0 = 2.0 * tl.sum(tl.log(diag_a0_safe) - tl.log(diag_b0_safe))

            # Booth 1
            mu1 = tl.load(
                Mu_sub_ptr + mw_base + idx1 * stride_ms_n + offs_d * stride_ms_d, mask=mask_in_1d, other=0.0
            ).to(tl.float32)
            L1 = tl.load(
                L_sub_ptr + lw_base + idx1 * stride_ls_n + row_i * stride_ls_i + col_j * stride_ls_j,
                mask=mask_in_2d,
                other=0.0,
            ).to(tl.float32)
            mh_base1 = pid_b * stride_mh_b + safe_t * stride_mh_t + pid_h * stride_mh_h + 1 * stride_mh_k
            lh_base1 = pid_b * stride_lh_b + safe_t * stride_lh_t + pid_h * stride_lh_h + 1 * stride_lh_k
            tl.store(Mu_in_hist_ptr + mh_base1 + offs_d * stride_mh_d, mu1, mask=mask_in_1d)
            tl.store(L_in_hist_ptr + lh_base1 + row_i * stride_lh_i + col_j * stride_lh_j, L1, mask=mask_in_2d)

            diag_b1 = tl.sum(tl.where(is_diag, L1, 0.0), axis=1)
            diag_b1_safe = tl.where(diag_b1 > 1e-24, diag_b1, 1e-24)
            err1 = vt - mu1
            wh1 = tl.sum(L1 * err1[:, None], axis=0)
            mahal1 = tl.sum(wh1 * wh1)
            sp_ze1 = tl.where(ze1 > 20.0, ze1, tl.log(1.0 + tl.exp(ze1)))
            gam1 = tl.exp(-sp_ze1 * gw1)
            LLT1 = _k2_llt_8x8(L1, offs_d)
            A1_raw = (
                gam1 * LLT1
                + gw1 * (err1[:, None] * err1[None, :])
                + tl.where(is_diag, (1.0 - gam1) * LAMBDA_MIN, 0.0)
            )
            A1_sym = 0.5 * (A1_raw + tl.trans(A1_raw))
            diag_a1_s = tl.sum(tl.where(is_diag, A1_sym, 0.0), axis=1)
            tr1 = tl.sum(tl.where(diag_a1_s > 0.0, diag_a1_s, 0.0))
            j1_rel = 1e-6 * tr1
            j1_act = j1_rel > LAMBDA_MIN
            jitter1 = tl.where(j1_act, j1_rel, 0.0)
            chol_floor1 = tl.where(j1_act, j1_rel, 1e-7)
            A1_spd = A1_sym + tl.where(is_diag, jitter1, 0.0)
            L1_new = _genk4_chol_8x8(A1_spd, offs_d, chol_floor1)
            mu1_new = mu1 + gw1 * err1
            L1_out = tl.where(t_valid, L1_new, L1)
            mu1_out = tl.where(t_valid, mu1_new, mu1)
            tl.store(Mu_sub_ptr + mw_base + idx1 * stride_ms_n + offs_d * stride_ms_d, mu1_out, mask=mask_v_1d)
            tl.store(
                L_sub_ptr + lw_base + idx1 * stride_ls_n + row_i * stride_ls_i + col_j * stride_ls_j,
                L1_out,
                mask=mask_v_2d,
            )
            diag_a1 = tl.sum(tl.where(is_diag, L1_out, 0.0), axis=1)
            diag_a1_safe = tl.where(diag_a1 > 1e-24, diag_a1, 1e-24)
            dlb1 = 2.0 * tl.sum(tl.log(diag_a1_safe) - tl.log(diag_b1_safe))

            s0 = -0.5 * mahal0 + pb0
            s1 = -0.5 * mahal1 + pb1
            s_max = tl.where(s0 >= s1, s0, s1)
            e0 = tl.exp(s0 - s_max)
            e1 = tl.exp(s1 - s_max)
            inv_esum = 1.0 / (e0 + e1)
            pr0 = e0 * inv_esum
            pr1 = e1 * inv_esum

            ro_mu = pr0 * mu0_out + pr1 * mu1_out
            ro_dg = pr0 * diag_a0 + pr1 * diag_a1
            mh_t = pr0 * mahal0 + pr1 * mahal1
            gw_sum = gw0 + gw1 + 1e-8
            dl_t = (gw0 * dlb0 + gw1 * dlb1) / gw_sum

            o_base = pid_b * stride_ob + safe_t * stride_ot + pid_h * stride_oh
            tl.store(Out_ro_ptr + o_base + offs_d * stride_od, tl.where(t_valid, ro_mu, 0.0), mask=mask_in_1d)
            tl.store(
                Out_ro_ptr + o_base + (8 + offs_d) * stride_od,
                tl.where(t_valid, ro_dg, 0.0),
                mask=mask_in_1d,
            )
            s_ptr = pid_b * stride_sb + safe_t * stride_st + pid_h * stride_sh
            tl.store(Out_dl_ptr + s_ptr, tl.where(t_valid, dl_t, 0.0), mask=t_in)
            tl.store(Out_mh_ptr + s_ptr, tl.where(t_valid, mh_t, 0.0), mask=t_in)

    @triton.jit
    def _genk4_subblock_bwd_kernel(
        V_ptr,
        TopIdx_ptr,
        GWrite_ptr,
        ZErase_ptr,
        PBias_ptr,
        Valid_ptr,
        Mu_in_hist_ptr,
        L_in_hist_ptr,
        dOut_ro_ptr,
        dOut_dl_ptr,
        dOut_mh_ptr,
        dMu_sub_ptr,
        dL_sub_ptr,
        dV_ptr,
        dGWrite_ptr,
        dZErase_ptr,
        dPBias_ptr,
        stride_vb,
        stride_vt,
        stride_vh,
        stride_vd,
        stride_kb,
        stride_kt,
        stride_kh,
        stride_kk,
        stride_valb,
        stride_valt,
        stride_ms_b,
        stride_ms_s,
        stride_ms_h,
        stride_ms_n,
        stride_ms_d,
        stride_ls_b,
        stride_ls_s,
        stride_ls_h,
        stride_ls_n,
        stride_ls_i,
        stride_ls_j,
        stride_mh_b,
        stride_mh_t,
        stride_mh_h,
        stride_mh_k,
        stride_mh_d,
        stride_lh_b,
        stride_lh_t,
        stride_lh_h,
        stride_lh_k,
        stride_lh_i,
        stride_lh_j,
        stride_ob,
        stride_ot,
        stride_oh,
        stride_od,
        stride_sb,
        stride_st,
        stride_sh,
        T_len,
        H_L1,
        SUBBLOCK_SIZE: tl.constexpr,
        LAMBDA_MIN: tl.constexpr,
        EMIT_INPUT_GRADS: tl.constexpr,
    ):
        """Gen-K4 Stage B1/B3: Recompute exact FP32 local forward states & Cholesky VJP cross-terms."""
        pid_bh = tl.program_id(0)
        pid_s = tl.program_id(1)
        pid_b = pid_bh // H_L1
        pid_h = pid_bh % H_L1

        offs_d = tl.arange(0, 8)
        row_i = offs_d[:, None]
        col_j = offs_d[None, :]
        is_diag = row_i == col_j
        is_tril = row_i >= col_j

        mw_base = pid_b * stride_ms_b + pid_s * stride_ms_s + pid_h * stride_ms_h
        lw_base = pid_b * stride_ls_b + pid_s * stride_ls_s + pid_h * stride_ls_h
        t_start = pid_s * SUBBLOCK_SIZE

        for t_rel_rev in range(0, SUBBLOCK_SIZE):
            t = t_start + (SUBBLOCK_SIZE - 1 - t_rel_rev)
            t_in = t < T_len
            safe_t = tl.where(t_in, t, 0)
            t_valid = t_in & (
                tl.load(Valid_ptr + pid_b * stride_valb + safe_t * stride_valt).to(tl.int32) > 0
            )
            mask_in_1d = (offs_d >= 0) & t_in
            mask_in_2d = ((row_i >= 0) & (col_j >= 0)) & t_in
            mask_v_1d = (offs_d >= 0) & t_valid
            mask_v_2d = ((row_i >= 0) & (col_j >= 0)) & t_valid

            vt = tl.load(
                V_ptr + pid_b * stride_vb + safe_t * stride_vt + pid_h * stride_vh + offs_d * stride_vd,
                mask=mask_in_1d,
                other=0.0,
            ).to(tl.float32)

            k_base = pid_b * stride_kb + safe_t * stride_kt + pid_h * stride_kh
            idx0 = tl.load(TopIdx_ptr + k_base + 0 * stride_kk, mask=t_in, other=0).to(tl.int32)
            idx1 = tl.load(TopIdx_ptr + k_base + 1 * stride_kk, mask=t_in, other=0).to(tl.int32)
            gw0 = tl.load(GWrite_ptr + k_base + 0 * stride_kk, mask=t_in, other=0.0).to(tl.float32)
            gw1 = tl.load(GWrite_ptr + k_base + 1 * stride_kk, mask=t_in, other=0.0).to(tl.float32)
            ze0 = tl.load(ZErase_ptr + k_base + 0 * stride_kk, mask=t_in, other=0.0).to(tl.float32)
            ze1 = tl.load(ZErase_ptr + k_base + 1 * stride_kk, mask=t_in, other=0.0).to(tl.float32)
            pb0 = tl.load(PBias_ptr + k_base + 0 * stride_kk, mask=t_in, other=0.0).to(tl.float32)
            pb1 = tl.load(PBias_ptr + k_base + 1 * stride_kk, mask=t_in, other=0.0).to(tl.float32)

            mh_base0 = pid_b * stride_mh_b + safe_t * stride_mh_t + pid_h * stride_mh_h + 0 * stride_mh_k
            lh_base0 = pid_b * stride_lh_b + safe_t * stride_lh_t + pid_h * stride_lh_h + 0 * stride_lh_k
            mu0 = tl.load(Mu_in_hist_ptr + mh_base0 + offs_d * stride_mh_d, mask=mask_in_1d, other=0.0).to(tl.float32)
            L0 = tl.load(
                L_in_hist_ptr + lh_base0 + row_i * stride_lh_i + col_j * stride_lh_j, mask=mask_in_2d, other=0.0
            ).to(tl.float32)

            mh_base1 = pid_b * stride_mh_b + safe_t * stride_mh_t + pid_h * stride_mh_h + 1 * stride_mh_k
            lh_base1 = pid_b * stride_lh_b + safe_t * stride_lh_t + pid_h * stride_lh_h + 1 * stride_lh_k
            mu1 = tl.load(Mu_in_hist_ptr + mh_base1 + offs_d * stride_mh_d, mask=mask_in_1d, other=0.0).to(tl.float32)
            L1 = tl.load(
                L_in_hist_ptr + lh_base1 + row_i * stride_lh_i + col_j * stride_lh_j, mask=mask_in_2d, other=0.0
            ).to(tl.float32)

            # Recompute exact FP32 local forward states for Booth 0 & Booth 1
            diag_b0_raw = tl.sum(tl.where(is_diag, L0, 0.0), axis=1)
            diag_b0 = tl.where(diag_b0_raw > 1e-24, diag_b0_raw, 1e-24)
            err0 = vt - mu0
            wh0 = tl.sum(L0 * err0[:, None], axis=0)
            mahal0 = tl.sum(wh0 * wh0)
            mu0_aft = mu0 + gw0 * err0
            sp_ze0 = tl.where(ze0 > 20.0, ze0, tl.log(1.0 + tl.exp(ze0)))
            sig_ze0 = tl.sigmoid(ze0)
            gam0 = tl.exp(-sp_ze0 * gw0)
            LLT0 = _k2_llt_8x8(L0, offs_d)
            A0_raw = (
                gam0 * LLT0
                + gw0 * (err0[:, None] * err0[None, :])
                + tl.where(is_diag, (1.0 - gam0) * LAMBDA_MIN, 0.0)
            )
            A0_sym = 0.5 * (A0_raw + tl.trans(A0_raw))
            diag_A0_s = tl.sum(tl.where(is_diag, A0_sym, 0.0), axis=1)
            diag_pos0 = diag_A0_s > 0.0
            tr0 = tl.sum(tl.where(diag_pos0, diag_A0_s, 0.0))
            j0_rel = 1e-6 * tr0
            j0_act = j0_rel > LAMBDA_MIN
            jitter0 = tl.where(j0_act, j0_rel, 0.0)
            chol_floor0 = tl.where(j0_act, j0_rel, 1e-7)
            L0_aft = tl.where(t_valid, _genk4_chol_8x8(A0_sym + tl.where(is_diag, jitter0, 0.0), offs_d, chol_floor0), L0)
            diag_a0_raw = tl.sum(tl.where(is_diag, L0_aft, 0.0), axis=1)
            diag_a0 = tl.where(diag_a0_raw > 1e-24, diag_a0_raw, 1e-24)
            dlb0 = 2.0 * tl.sum(tl.log(diag_a0) - tl.log(diag_b0))

            diag_b1_raw = tl.sum(tl.where(is_diag, L1, 0.0), axis=1)
            diag_b1 = tl.where(diag_b1_raw > 1e-24, diag_b1_raw, 1e-24)
            err1 = vt - mu1
            wh1 = tl.sum(L1 * err1[:, None], axis=0)
            mahal1 = tl.sum(wh1 * wh1)
            mu1_aft = mu1 + gw1 * err1
            sp_ze1 = tl.where(ze1 > 20.0, ze1, tl.log(1.0 + tl.exp(ze1)))
            sig_ze1 = tl.sigmoid(ze1)
            gam1 = tl.exp(-sp_ze1 * gw1)
            LLT1 = _k2_llt_8x8(L1, offs_d)
            A1_raw = (
                gam1 * LLT1
                + gw1 * (err1[:, None] * err1[None, :])
                + tl.where(is_diag, (1.0 - gam1) * LAMBDA_MIN, 0.0)
            )
            A1_sym = 0.5 * (A1_raw + tl.trans(A1_raw))
            diag_A1_s = tl.sum(tl.where(is_diag, A1_sym, 0.0), axis=1)
            diag_pos1 = diag_A1_s > 0.0
            tr1 = tl.sum(tl.where(diag_pos1, diag_A1_s, 0.0))
            j1_rel = 1e-6 * tr1
            j1_act = j1_rel > LAMBDA_MIN
            jitter1 = tl.where(j1_act, j1_rel, 0.0)
            chol_floor1 = tl.where(j1_act, j1_rel, 1e-7)
            L1_aft = tl.where(t_valid, _genk4_chol_8x8(A1_sym + tl.where(is_diag, jitter1, 0.0), offs_d, chol_floor1), L1)
            diag_a1_raw = tl.sum(tl.where(is_diag, L1_aft, 0.0), axis=1)
            diag_a1 = tl.where(diag_a1_raw > 1e-24, diag_a1_raw, 1e-24)
            dlb1 = 2.0 * tl.sum(tl.log(diag_a1) - tl.log(diag_b1))

            s0 = -0.5 * mahal0 + pb0
            s1 = -0.5 * mahal1 + pb1
            s_max = tl.where(s0 >= s1, s0, s1)
            e0 = tl.exp(s0 - s_max)
            e1 = tl.exp(s1 - s_max)
            inv_esum = 1.0 / (e0 + e1)
            pr0 = e0 * inv_esum
            pr1 = e1 * inv_esum

            o_base = pid_b * stride_ob + safe_t * stride_ot + pid_h * stride_oh
            s_ptr = pid_b * stride_sb + safe_t * stride_st + pid_h * stride_sh
            d_ro_mu = tl.where(
                t_valid,
                tl.load(dOut_ro_ptr + o_base + offs_d * stride_od, mask=mask_in_1d, other=0.0).to(tl.float32),
                0.0,
            )
            d_ro_dg = tl.where(
                t_valid,
                tl.load(dOut_ro_ptr + o_base + (8 + offs_d) * stride_od, mask=mask_in_1d, other=0.0).to(tl.float32),
                0.0,
            )
            d_dl_t = tl.where(t_valid, tl.load(dOut_dl_ptr + s_ptr, mask=t_in, other=0.0).to(tl.float32), 0.0)
            d_mh_t = tl.where(t_valid, tl.load(dOut_mh_ptr + s_ptr, mask=t_in, other=0.0).to(tl.float32), 0.0)

            d_pr0 = tl.sum(d_ro_mu * mu0_aft) + tl.sum(d_ro_dg * diag_a0) + d_mh_t * mahal0
            d_pr1 = tl.sum(d_ro_mu * mu1_aft) + tl.sum(d_ro_dg * diag_a1) + d_mh_t * mahal1
            mean_dpr = pr0 * d_pr0 + pr1 * d_pr1
            d_s0 = pr0 * (d_pr0 - mean_dpr)
            d_s1 = pr1 * (d_pr1 - mean_dpr)
            d_mhb0 = d_mh_t * pr0 - 0.5 * d_s0
            d_mhb1 = d_mh_t * pr1 - 0.5 * d_s1

            gw_sum = gw0 + gw1 + 1e-8
            dl_t_val = (gw0 * dlb0 + gw1 * dlb1) / gw_sum
            d_dlb0 = d_dl_t * (gw0 / gw_sum)
            d_dlb1 = d_dl_t * (gw1 / gw_sum)
            d_gw_dl0 = d_dl_t * (dlb0 - dl_t_val) / gw_sum
            d_gw_dl1 = d_dl_t * (dlb1 - dl_t_val) / gw_sum

            # Booth 0 FP32 adjoint + scale-adaptive SPD floor VJP cross-term
            dmu_cur0 = tl.load(
                dMu_sub_ptr + mw_base + idx0 * stride_ms_n + offs_d * stride_ms_d, mask=mask_in_1d, other=0.0
            ).to(tl.float32)
            dL_cur0 = tl.load(
                dL_sub_ptr + lw_base + idx0 * stride_ls_n + row_i * stride_ls_i + col_j * stride_ls_j,
                mask=mask_in_2d,
                other=0.0,
            ).to(tl.float32)
            dL_cur0 = tl.where(is_tril, dL_cur0, 0.0)
            d_mu_eff0 = dmu_cur0 + pr0 * d_ro_mu
            d_dg_aft0 = pr0 * d_ro_dg + (2.0 * d_dlb0) / diag_a0
            d_L_aft0 = dL_cur0 + tl.where(is_diag, d_dg_aft0[:, None], 0.0)
            dA0_spd = _k2_chol_8x8_bwd(L0_aft, d_L_aft0, offs_d)
            d_tr0 = tl.sum(tl.where(is_diag, dA0_spd, 0.0))
            dA0 = dA0_spd + tl.where(is_diag & j0_act & diag_pos0[:, None], 1e-6 * d_tr0, 0.0)
            dA0_L = _k2_matmul_8x8(dA0, L0, offs_d)
            dA0_err = tl.sum(dA0 * err0[None, :], axis=1)
            d_gam0 = tl.sum(dA0_L * L0) - LAMBDA_MIN * tl.sum(tl.where(is_diag, dA0, 0.0))
            d_gw0 = tl.sum(d_mu_eff0 * err0) + tl.sum(err0 * dA0_err) - sp_ze0 * gam0 * d_gam0 + d_gw_dl0
            d_ze0 = -sig_ze0 * gw0 * gam0 * d_gam0
            d_wh0 = 2.0 * d_mhb0 * wh0
            d_err0 = gw0 * d_mu_eff0 + 2.0 * gw0 * dA0_err + tl.sum(L0 * d_wh0[None, :], axis=1)
            dL0_prev = tl.where(
                is_tril, 2.0 * gam0 * dA0_L + err0[:, None] * d_wh0[None, :], 0.0
            ) - tl.where(is_diag, ((2.0 * d_dlb0) / diag_b0)[:, None], 0.0)
            dmu0_prev = d_mu_eff0 - d_err0
            tl.store(
                dMu_sub_ptr + mw_base + idx0 * stride_ms_n + offs_d * stride_ms_d, dmu0_prev, mask=mask_v_1d
            )
            tl.store(
                dL_sub_ptr + lw_base + idx0 * stride_ls_n + row_i * stride_ls_i + col_j * stride_ls_j,
                dL0_prev,
                mask=mask_v_2d,
            )

            # Booth 1 FP32 adjoint + scale-adaptive SPD floor VJP cross-term
            dmu_cur1 = tl.load(
                dMu_sub_ptr + mw_base + idx1 * stride_ms_n + offs_d * stride_ms_d, mask=mask_in_1d, other=0.0
            ).to(tl.float32)
            dL_cur1 = tl.load(
                dL_sub_ptr + lw_base + idx1 * stride_ls_n + row_i * stride_ls_i + col_j * stride_ls_j,
                mask=mask_in_2d,
                other=0.0,
            ).to(tl.float32)
            dL_cur1 = tl.where(is_tril, dL_cur1, 0.0)
            d_mu_eff1 = dmu_cur1 + pr1 * d_ro_mu
            d_dg_aft1 = pr1 * d_ro_dg + (2.0 * d_dlb1) / diag_a1
            d_L_aft1 = dL_cur1 + tl.where(is_diag, d_dg_aft1[:, None], 0.0)
            dA1_spd = _k2_chol_8x8_bwd(L1_aft, d_L_aft1, offs_d)
            d_tr1 = tl.sum(tl.where(is_diag, dA1_spd, 0.0))
            dA1 = dA1_spd + tl.where(is_diag & j1_act & diag_pos1[:, None], 1e-6 * d_tr1, 0.0)
            dA1_L = _k2_matmul_8x8(dA1, L1, offs_d)
            dA1_err = tl.sum(dA1 * err1[None, :], axis=1)
            d_gam1 = tl.sum(dA1_L * L1) - LAMBDA_MIN * tl.sum(tl.where(is_diag, dA1, 0.0))
            d_gw1 = tl.sum(d_mu_eff1 * err1) + tl.sum(err1 * dA1_err) - sp_ze1 * gam1 * d_gam1 + d_gw_dl1
            d_ze1 = -sig_ze1 * gw1 * gam1 * d_gam1
            d_wh1 = 2.0 * d_mhb1 * wh1
            d_err1 = gw1 * d_mu_eff1 + 2.0 * gw1 * dA1_err + tl.sum(L1 * d_wh1[None, :], axis=1)
            dL1_prev = tl.where(
                is_tril, 2.0 * gam1 * dA1_L + err1[:, None] * d_wh1[None, :], 0.0
            ) - tl.where(is_diag, ((2.0 * d_dlb1) / diag_b1)[:, None], 0.0)
            dmu1_prev = d_mu_eff1 - d_err1
            tl.store(
                dMu_sub_ptr + mw_base + idx1 * stride_ms_n + offs_d * stride_ms_d, dmu1_prev, mask=mask_v_1d
            )
            tl.store(
                dL_sub_ptr + lw_base + idx1 * stride_ls_n + row_i * stride_ls_i + col_j * stride_ls_j,
                dL1_prev,
                mask=mask_v_2d,
            )

            if EMIT_INPUT_GRADS:
                tl.store(
                    dV_ptr + pid_b * stride_vb + safe_t * stride_vt + pid_h * stride_vh + offs_d * stride_vd,
                    tl.where(t_valid, d_err0 + d_err1, 0.0),
                    mask=mask_in_1d,
                )
                tl.store(dGWrite_ptr + k_base + 0 * stride_kk, tl.where(t_valid, d_gw0, 0.0), mask=t_in)
                tl.store(dGWrite_ptr + k_base + 1 * stride_kk, tl.where(t_valid, d_gw1, 0.0), mask=t_in)
                tl.store(dZErase_ptr + k_base + 0 * stride_kk, tl.where(t_valid, d_ze0, 0.0), mask=t_in)
                tl.store(dZErase_ptr + k_base + 1 * stride_kk, tl.where(t_valid, d_ze1, 0.0), mask=t_in)
                tl.store(dPBias_ptr + k_base + 0 * stride_kk, tl.where(t_valid, d_s0, 0.0), mask=t_in)
                tl.store(dPBias_ptr + k_base + 1 * stride_kk, tl.where(t_valid, d_s1, 0.0), mask=t_in)

    @triton.jit
    def _genk4_prefix_scan_bwd_kernel(
        A_mu_ptr,
        Gam_sub_ptr,
        V1_sub_ptr,
        S2_sub_ptr,
        Touched_ptr,
        J_act_ptr,
        Diag_pos_ptr,
        Mu_ckpt_ptr,
        L_ckpt_ptr,
        L_end_ckpt_ptr,
        dMu_loc_start_ptr,
        dL_loc_start_ptr,
        dMu_final_ptr,
        dL_final_mat_ptr,
        dMu_end_ckpt_ptr,
        dL_end_ckpt_ptr,
        stride_mfb,
        stride_mfh,
        stride_mfn,
        stride_mfd,
        stride_lfb,
        stride_lfh,
        stride_lfn,
        stride_lfi,
        stride_lfj,
        stride_sb,
        stride_ss,
        stride_sh,
        stride_sn,
        stride_v1d,
        stride_m0i,
        stride_m0j,
        H_L1,
        n_subblocks,
    ):
        """Gen-K4 Stage B2: Exact FP32 reverse boundary adjoint scan with SPD-floor VJP."""
        pid_bh = tl.program_id(0)
        pid_n = tl.program_id(1)
        pid_b = pid_bh // H_L1
        pid_h = pid_bh % H_L1

        offs_d = tl.arange(0, 8)
        row_i = offs_d[:, None]
        col_j = offs_d[None, :]
        is_diag = row_i == col_j
        is_tril = row_i >= col_j

        mf_base = pid_b * stride_mfb + pid_h * stride_mfh + pid_n * stride_mfn
        lf_base = pid_b * stride_lfb + pid_h * stride_lfh + pid_n * stride_lfn
        dmu_cur = tl.load(dMu_final_ptr + mf_base + offs_d * stride_mfd).to(tl.float32)
        dL_fin = tl.where(
            is_tril,
            tl.load(dL_final_mat_ptr + lf_base + row_i * stride_lfi + col_j * stride_lfj).to(tl.float32),
            0.0,
        )

        last_off = pid_b * stride_sb + (n_subblocks - 1) * stride_ss + pid_h * stride_sh + pid_n * stride_sn
        L_last_end = tl.load(L_end_ckpt_ptr + last_off * stride_m0i + row_i * stride_m0j + col_j).to(tl.float32)
        dA_cur = _k2_chol_8x8_bwd(L_last_end, dL_fin, offs_d)

        for s_rev in range(0, n_subblocks):
            s = n_subblocks - 1 - s_rev
            off_s = pid_b * stride_sb + s * stride_ss + pid_h * stride_sh + pid_n * stride_sn
            tl.store(dMu_end_ckpt_ptr + off_s * stride_v1d + offs_d, dmu_cur)

            L_end_s = tl.load(L_end_ckpt_ptr + off_s * stride_m0i + row_i * stride_m0j + col_j).to(tl.float32)
            dA_sym = 0.5 * (dA_cur + tl.trans(dA_cur))
            dL_end_cand = tl.where(is_tril, 2.0 * _k2_matmul_8x8(dA_sym, L_end_s, offs_d), 0.0)
            is_last = s == (n_subblocks - 1)
            dL_end_s = tl.where(is_last, dL_fin, dL_end_cand)
            tl.store(dL_end_ckpt_ptr + off_s * stride_m0i + row_i * stride_m0j + col_j, dL_end_s)

            t_flag = tl.load(Touched_ptr + off_s).to(tl.int32) > 0
            j_act = tl.load(J_act_ptr + off_s).to(tl.int32) > 0
            diag_pos = tl.load(Diag_pos_ptr + off_s * stride_v1d + offs_d).to(tl.int32) > 0
            a_s = tl.load(A_mu_ptr + off_s).to(tl.float32)
            gs_s = tl.load(Gam_sub_ptr + off_s).to(tl.float32)
            v1_s = tl.load(V1_sub_ptr + off_s * stride_v1d + offs_d).to(tl.float32)
            s2_s = tl.load(S2_sub_ptr + off_s).to(tl.float32)
            mu_ck = tl.load(Mu_ckpt_ptr + off_s * stride_v1d + offs_d).to(tl.float32)
            L_ck = tl.load(L_ckpt_ptr + off_s * stride_m0i + row_i * stride_m0j + col_j).to(tl.float32)

            d_tr_s = tl.sum(tl.where(is_diag, dA_sym, 0.0))
            dA_raw = dA_sym + tl.where(is_diag & j_act & diag_pos[:, None], 1e-6 * d_tr_s, 0.0)

            dmu_loc = tl.load(dMu_loc_start_ptr + off_s * stride_v1d + offs_d).to(tl.float32)
            dL_loc = tl.where(
                is_tril,
                tl.load(dL_loc_start_ptr + off_s * stride_m0i + row_i * stride_m0j + col_j).to(tl.float32),
                0.0,
            )
            dA_loc = _k2_chol_8x8_bwd(L_ck, dL_loc, offs_d)
            dmu_from_A = -2.0 * tl.sum(dA_raw * v1_s[None, :], axis=1) + 2.0 * s2_s * tl.sum(
                dA_raw * mu_ck[None, :], axis=1
            )
            dmu_cur = dmu_loc + tl.where(t_flag, a_s * dmu_cur + dmu_from_A, dmu_cur)
            dA_cur = dA_loc + tl.where(t_flag, gs_s * dA_raw, dA_sym)

    @triton.jit
    def _genk4_fused_rmsnorm_swiglu_act_fwd_kernel(
        X_ptr,
        W_rms_ptr,
        Rstd_ptr,
        W_gate_ptr,
        W_up_ptr,
        Act_ptr,
        stride_xm,
        stride_xk,
        stride_wn,
        stride_wk,
        stride_am,
        stride_an,
        M_rows,
        D_ff,
        D_dim: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        """Gen-K4 Forward: Tiled RMSNorm + SwiGLU gate/up BF16 TC GEMMs with FP32 accumulators."""
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_m = offs_m < M_rows
        mask_n = offs_n < D_ff

        rstd_m = tl.load(Rstd_ptr + offs_m, mask=mask_m, other=0.0).to(tl.float32)
        gate_acc = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
        up_acc = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)

        for k0 in range(0, D_dim, BLOCK_K):
            offs_k = k0 + tl.arange(0, BLOCK_K)
            mask_k = offs_k < D_dim
            x_tile = tl.load(
                X_ptr + offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk,
                mask=mask_m[:, None] & mask_k[None, :],
                other=0.0,
            ).to(tl.float32)
            w_rms_k = tl.load(W_rms_ptr + offs_k, mask=mask_k, other=0.0).to(tl.float32)
            x_norm_bf16 = (x_tile * rstd_m[:, None] * w_rms_k[None, :]).to(tl.bfloat16)

            wg_tile = tl.load(
                W_gate_ptr + offs_n[None, :] * stride_wn + offs_k[:, None] * stride_wk,
                mask=mask_k[:, None] & mask_n[None, :],
                other=0.0,
            ).to(tl.bfloat16)
            wu_tile = tl.load(
                W_up_ptr + offs_n[None, :] * stride_wn + offs_k[:, None] * stride_wk,
                mask=mask_k[:, None] & mask_n[None, :],
                other=0.0,
            ).to(tl.bfloat16)
            gate_acc = gate_acc + tl.dot(x_norm_bf16, wg_tile, out_dtype=tl.float32)
            up_acc = up_acc + tl.dot(x_norm_bf16, wu_tile, out_dtype=tl.float32)

        sig_g = tl.sigmoid(gate_acc)
        act = (gate_acc * sig_g * up_acc).to(tl.bfloat16)
        tl.store(
            Act_ptr + offs_m[:, None] * stride_am + offs_n[None, :] * stride_an,
            act,
            mask=mask_m[:, None] & mask_n[None, :],
        )

    @triton.jit
    def _genk4_swiglu_down_fwd_kernel(
        Act_ptr,
        W_down_ptr,
        H_ptr,
        Out_ptr,
        stride_am,
        stride_ak,
        stride_wn,
        stride_wk,
        stride_hm,
        stride_hk,
        stride_om,
        stride_ok,
        M_rows,
        D_dim,
        D_ff: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        """Gen-K4 Forward: BF16 Tensor-Core down-proj + FP32 residual add in 1 pass."""
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_m = offs_m < M_rows
        mask_n = offs_n < D_dim

        acc = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
        for k0 in range(0, D_ff, BLOCK_K):
            offs_k = k0 + tl.arange(0, BLOCK_K)
            mask_k = offs_k < D_ff
            a_tile = tl.load(
                Act_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak,
                mask=mask_m[:, None] & mask_k[None, :],
                other=0.0,
            ).to(tl.bfloat16)
            wd_tile = tl.load(
                W_down_ptr + offs_n[None, :] * stride_wn + offs_k[:, None] * stride_wk,
                mask=mask_k[:, None] & mask_n[None, :],
                other=0.0,
            ).to(tl.bfloat16)
            acc = acc + tl.dot(a_tile, wd_tile, out_dtype=tl.float32)

        h_tile = tl.load(
            H_ptr + offs_m[:, None] * stride_hm + offs_n[None, :] * stride_hk,
            mask=mask_m[:, None] & mask_n[None, :],
            other=0.0,
        ).to(tl.float32)
        tl.store(
            Out_ptr + offs_m[:, None] * stride_om + offs_n[None, :] * stride_ok,
            h_tile + acc,
            mask=mask_m[:, None] & mask_n[None, :],
        )

    @triton.jit
    def _genk4_swiglu_act_bwd_fp32_kernel(
        Gate_ptr,
        Up_ptr,
        dAct_ptr,
        Act_ptr,
        dGate_ptr,
        dUp_ptr,
        N_elems,
        BLOCK_SIZE: tl.constexpr,
    ):
        """Gen-K4 Backward: Exact FP32 SwiGLU recomputation emitting FP32 act, d_gate, d_up."""
        pid = tl.program_id(0)
        offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offs < N_elems
        g = tl.load(Gate_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(Up_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        da = tl.load(dAct_ptr + offs, mask=mask, other=0.0).to(tl.float32)

        s = tl.sigmoid(g)
        silu_g = g * s
        act = silu_g * u
        du = da * silu_g
        dg = da * u * s * (1.0 + g * (1.0 - s))

        tl.store(Act_ptr + offs, act, mask=mask)
        tl.store(dGate_ptr + offs, dg, mask=mask)
        tl.store(dUp_ptr + offs, du, mask=mask)

    @triton.jit
    def _genk4_rmsnorm_vjp_bwd_kernel(
        X_ptr,
        W_rms_ptr,
        Rstd_ptr,
        dX_norm_ptr,
        dY_ptr,
        dH_ptr,
        dW_rms_part_ptr,
        N_rows,
        D_dim: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        """Gen-K4 Backward: Exact FP32 RMSNorm VJP cross-term -(x_hat/D)*sum(d_x_hat*x_hat) + residual."""
        pid_m = tl.program_id(0)
        offs_k = tl.arange(0, BLOCK_K)
        rstd = tl.load(Rstd_ptr + pid_m).to(tl.float32)

        dot_acc = 0.0
        for k0 in range(0, D_dim, BLOCK_K):
            k_idx = k0 + offs_k
            mask_k = k_idx < D_dim
            x_k = tl.load(X_ptr + pid_m * D_dim + k_idx, mask=mask_k, other=0.0).to(tl.float32)
            w_k = tl.load(W_rms_ptr + k_idx, mask=mask_k, other=0.0).to(tl.float32)
            dxn_k = tl.load(dX_norm_ptr + pid_m * D_dim + k_idx, mask=mask_k, other=0.0).to(tl.float32)
            x_hat = x_k * rstd
            d_x_hat = dxn_k * w_k
            dot_acc = dot_acc + tl.sum(d_x_hat * x_hat, axis=0)

        c_term = dot_acc / float(D_dim)
        for k0 in range(0, D_dim, BLOCK_K):
            k_idx = k0 + offs_k
            mask_k = k_idx < D_dim
            x_k = tl.load(X_ptr + pid_m * D_dim + k_idx, mask=mask_k, other=0.0).to(tl.float32)
            w_k = tl.load(W_rms_ptr + k_idx, mask=mask_k, other=0.0).to(tl.float32)
            dxn_k = tl.load(dX_norm_ptr + pid_m * D_dim + k_idx, mask=mask_k, other=0.0).to(tl.float32)
            dy_k = tl.load(dY_ptr + pid_m * D_dim + k_idx, mask=mask_k, other=0.0).to(tl.float32)
            x_hat = x_k * rstd
            d_x_hat = dxn_k * w_k
            dh_k = dy_k + rstd * (d_x_hat - x_hat * c_term)
            dw_k = dxn_k * x_hat
            tl.store(dH_ptr + pid_m * D_dim + k_idx, dh_k, mask=mask_k)
            tl.store(dW_rms_part_ptr + pid_m * D_dim + k_idx, dw_k, mask=mask_k)


class _GenK4FP32AdjointSwiGLUFn(torch.autograd.Function):
    """Gen-K4 FP32-Adjoint RMSNorm + SwiGLU (BF16 TC fwd, exact FP32 recomputed bwd tiles)."""

    @staticmethod
    def forward(
        ctx: Any,
        h_flat: torch.Tensor,
        rms_weight: torch.Tensor,
        w_gate: torch.Tensor,
        w_up: torch.Tensor,
        w_down: torch.Tensor,
        eps: float,
        t_tile: int,
        use_bf16: bool,
    ) -> torch.Tensor:
        m_rows, d_dim = h_flat.shape
        d_ff = int(w_gate.shape[0])
        dev = h_flat.device
        orig_dtype = h_flat.dtype

        h_c = h_flat.to(dtype=torch.float32).contiguous()
        w_rms_c = rms_weight.to(dtype=torch.float32).contiguous()

        if h_flat.is_cuda and _HAS_TRITON and use_bf16:
            wg_c = w_gate.to(dtype=torch.bfloat16).contiguous()
            wu_c = w_up.to(dtype=torch.bfloat16).contiguous()
            wd_c = w_down.to(dtype=torch.bfloat16).contiguous()

            rstd = torch.empty((m_rows,), device=dev, dtype=torch.float32)
            block_k_r = _min_int(256, 1 << (d_dim - 1).bit_length())
            _genk2_rmsnorm_rstd_kernel[(m_rows,)](
                h_c,
                rstd,
                h_c.new_empty((0,), dtype=torch.int32),
                m_rows,
                D_dim=d_dim,
                BLOCK_K=block_k_r,
                EPS=float(eps),
                HAS_VALID=False,
            )

            act_bf16 = torch.empty((m_rows, d_ff), device=dev, dtype=torch.bfloat16)
            block_m, block_n, block_k = 64, 64, 64
            grid_up = ((m_rows + block_m - 1) // block_m, (d_ff + block_n - 1) // block_n)
            _genk4_fused_rmsnorm_swiglu_act_fwd_kernel[grid_up](
                h_c,
                w_rms_c,
                rstd,
                wg_c,
                wu_c,
                act_bf16,
                h_c.stride(0),
                h_c.stride(1),
                wg_c.stride(0),
                wg_c.stride(1),
                act_bf16.stride(0),
                act_bf16.stride(1),
                m_rows,
                d_ff,
                D_dim=d_dim,
                BLOCK_M=block_m,
                BLOCK_N=block_n,
                BLOCK_K=block_k,
                num_warps=4,
            )

            out_fp32 = torch.empty((m_rows, d_dim), device=dev, dtype=torch.float32)
            grid_dn = ((m_rows + block_m - 1) // block_m, (d_dim + block_n - 1) // block_n)
            _genk4_swiglu_down_fwd_kernel[grid_dn](
                act_bf16,
                wd_c,
                h_c,
                out_fp32,
                act_bf16.stride(0),
                act_bf16.stride(1),
                wd_c.stride(0),
                wd_c.stride(1),
                h_c.stride(0),
                h_c.stride(1),
                out_fp32.stride(0),
                out_fp32.stride(1),
                m_rows,
                d_dim,
                D_ff=d_ff,
                BLOCK_M=block_m,
                BLOCK_N=block_n,
                BLOCK_K=block_k,
                num_warps=4,
            )
            del act_bf16

            ctx.eps = float(eps)
            ctx.t_tile = _max_int(1, int(t_tile))
            ctx.orig_dtype = orig_dtype
            ctx.save_for_backward(h_flat, rms_weight, w_gate, w_up, w_down, rstd)
            return out_fp32.to(dtype=orig_dtype)

        rstd = torch.rsqrt(h_c.pow(2).mean(dim=-1, keepdim=True) + float(eps)).squeeze(-1)
        x_norm = h_c * rstd.unsqueeze(-1) * w_rms_c
        if use_bf16:
            xn_s = x_norm.to(dtype=torch.bfloat16).to(dtype=torch.float32)
            wg_s = w_gate.to(dtype=torch.bfloat16).to(dtype=torch.float32)
            wu_s = w_up.to(dtype=torch.bfloat16).to(dtype=torch.float32)
            wd_s = w_down.to(dtype=torch.bfloat16).to(dtype=torch.float32)
            g_ff = F.linear(xn_s, wg_s)
            u_ff = F.linear(xn_s, wu_s)
            act = (F.silu(g_ff) * u_ff).to(dtype=torch.bfloat16).to(dtype=torch.float32)
            mlp_out = F.linear(act, wd_s)
        else:
            g_ff = F.linear(x_norm, w_gate.to(dtype=torch.float32))
            u_ff = F.linear(x_norm, w_up.to(dtype=torch.float32))
            act = F.silu(g_ff) * u_ff
            mlp_out = F.linear(act, w_down.to(dtype=torch.float32))

        ctx.eps = float(eps)
        ctx.t_tile = _max_int(1, int(t_tile))
        ctx.orig_dtype = orig_dtype
        ctx.save_for_backward(h_flat, rms_weight, w_gate, w_up, w_down, rstd)
        return (h_c + mlp_out).to(dtype=orig_dtype)

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> tuple[torch.Tensor | None, ...]:
        h_saved, rms_weight, w_gate, w_up, w_down, rstd = ctx.saved_tensors
        h_f = h_saved.to(dtype=torch.float32).contiguous()
        w_r_f = rms_weight.to(dtype=torch.float32).contiguous()
        wg_f = w_gate.to(dtype=torch.float32).contiguous()
        wu_f = w_up.to(dtype=torch.float32).contiguous()
        wd_f = w_down.to(dtype=torch.float32).contiguous()

        m_rows, d_dim = h_f.shape
        d_ff = int(wg_f.shape[0])
        t_blk = int(ctx.t_tile)

        dy_all = grad_out.to(dtype=torch.float32).contiguous()
        dh_out = torch.empty_like(h_f, dtype=torch.float32)
        dw_rms = torch.zeros_like(w_r_f, dtype=torch.float32)
        dw_gate = torch.zeros_like(wg_f, dtype=torch.float32)
        dw_up = torch.zeros_like(wu_f, dtype=torch.float32)
        dw_down = torch.zeros_like(wd_f, dtype=torch.float32)

        for r0 in range(0, m_rows, t_blk):
            r1 = _min_int(r0 + t_blk, m_rows)
            n_c = r1 - r0
            h_c = h_f[r0:r1].contiguous()
            rstd_c = rstd[r0:r1].contiguous()
            x_hat_c = h_c * rstd_c.unsqueeze(-1)
            x_norm_c = x_hat_c * w_r_f
            dy_c = dy_all[r0:r1].contiguous()

            # Exact FP32 forward-activation recomputation per tile
            g_c = F.linear(x_norm_c, wg_f)
            u_c = F.linear(x_norm_c, wu_f)
            d_act_c = torch.matmul(dy_c, wd_f)

            if h_f.is_cuda and _HAS_TRITON:
                act_c = torch.empty((n_c, d_ff), device=h_f.device, dtype=torch.float32)
                dg_c = torch.empty((n_c, d_ff), device=h_f.device, dtype=torch.float32)
                du_c = torch.empty((n_c, d_ff), device=h_f.device, dtype=torch.float32)
                n_el = n_c * d_ff
                block_el = 256
                _genk4_swiglu_act_bwd_fp32_kernel[((n_el + block_el - 1) // block_el,)](
                    g_c.contiguous(),
                    u_c.contiguous(),
                    d_act_c.contiguous(),
                    act_c,
                    dg_c,
                    du_c,
                    n_el,
                    BLOCK_SIZE=block_el,
                )
            else:
                sig_g = torch.sigmoid(g_c)
                silu_g = g_c * sig_g
                act_c = silu_g * u_c
                du_c = d_act_c * silu_g
                dg_c = d_act_c * u_c * sig_g * (1.0 + g_c * (1.0 - sig_g))

            dw_down.add_(torch.matmul(dy_c.t(), act_c))
            dw_gate.add_(torch.matmul(dg_c.t(), x_norm_c))
            dw_up.add_(torch.matmul(du_c.t(), x_norm_c))

            dx_norm_c = torch.matmul(dg_c, wg_f) + torch.matmul(du_c, wu_f)
            if h_f.is_cuda and _HAS_TRITON:
                dh_tile = torch.empty_like(h_c, dtype=torch.float32)
                dw_rms_part = torch.empty_like(h_c, dtype=torch.float32)
                block_k_r = _min_int(256, 1 << (d_dim - 1).bit_length())
                _genk4_rmsnorm_vjp_bwd_kernel[(n_c,)](
                    h_c,
                    w_r_f,
                    rstd_c,
                    dx_norm_c.contiguous(),
                    dy_c,
                    dh_tile,
                    dw_rms_part,
                    n_c,
                    D_dim=d_dim,
                    BLOCK_K=block_k_r,
                )
                dh_out[r0:r1].copy_(dh_tile)
                dw_rms.add_(dw_rms_part.sum(dim=0))
            else:
                d_x_hat = dx_norm_c * w_r_f
                c_term = (d_x_hat * x_hat_c).sum(dim=-1, keepdim=True) / float(d_dim)
                dh_out[r0:r1].copy_(dy_c + rstd_c.unsqueeze(-1) * (d_x_hat - x_hat_c * c_term))
                dw_rms.add_((dx_norm_c * x_hat_c).sum(dim=0))

        return (
            dh_out.to(dtype=ctx.orig_dtype),
            dw_rms.to(dtype=rms_weight.dtype),
            dw_gate.to(dtype=w_gate.dtype),
            dw_up.to(dtype=w_up.dtype),
            dw_down.to(dtype=w_down.dtype),
            None,
            None,
            None,
        )


class GenK4FP32AdjointSwiGLU(nn.Module):
    """Gen-K4 FP32-Adjoint RMSNorm + SwiGLU (BF16 TC fwd, FP32 recomputed tiles + RMSNorm VJP bwd)."""

    def __init__(self, d_model: int, d_ff: int, eps: float = 1e-6, t_tile: int = 128) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.d_ff = int(d_ff)
        self.eps = float(eps)
        self.t_tile = int(t_tile)
        self.rms_weight = nn.Parameter(torch.ones(self.d_model, dtype=torch.float32))
        self.w_gate = nn.Parameter(torch.empty((self.d_ff, self.d_model), dtype=torch.float32))
        self.w_up = nn.Parameter(torch.empty((self.d_ff, self.d_model), dtype=torch.float32))
        self.w_down = nn.Parameter(torch.empty((self.d_model, self.d_ff), dtype=torch.float32))
        nn.init.normal_(self.w_gate, mean=0.0, std=0.5 / math.sqrt(float(self.d_model)))
        nn.init.normal_(self.w_up, mean=0.0, std=0.5 / math.sqrt(float(self.d_model)))
        nn.init.normal_(self.w_down, mean=0.0, std=0.5 / math.sqrt(float(self.d_ff)))

    def forward(self, h_mid: torch.Tensor, v_f: torch.Tensor, use_bf16: bool = False) -> torch.Tensor:
        b, t_len, d_dim = h_mid.shape
        out_flat = _GenK4FP32AdjointSwiGLUFn.apply(
            h_mid.reshape(-1, d_dim),
            self.rms_weight,
            self.w_gate,
            self.w_up,
            self.w_down,
            self.eps,
            self.t_tile,
            bool(use_bf16),
        )
        return (out_flat.view(b, t_len, d_dim) * v_f.to(dtype=out_flat.dtype)).to(dtype=h_mid.dtype)


class _GenK4FusedRMSNormQKVFn(torch.autograd.Function):
    """Gen-K4 FP32-Adjoint Fused RMSNorm + QKV_Gate Megakernel (BF16 TC fwd, exact FP32 bwd)."""

    @staticmethod
    def forward(
        ctx: Any,
        x_flat: torch.Tensor,
        rms_weight: torch.Tensor,
        w_qkv_gate: torch.Tensor,
        bias: torch.Tensor | None,
        valid_flat: torch.Tensor | None,
        eps: float,
        use_bf16: bool,
    ) -> torch.Tensor:
        m_rows, d_dim = x_flat.shape
        n_out = int(w_qkv_gate.shape[0])
        dev = x_flat.device
        orig_dtype = x_flat.dtype
        has_valid = valid_flat is not None
        has_bias = bias is not None

        if x_flat.is_cuda and _HAS_TRITON and use_bf16:
            x_c = x_flat.to(dtype=torch.float32).contiguous()
            w_rms_c = rms_weight.to(dtype=torch.float32).contiguous()
            w_proj_c = w_qkv_gate.to(dtype=torch.bfloat16).contiguous()
            b_c = (
                bias.to(dtype=torch.float32).contiguous()
                if bias is not None
                else x_c.new_empty((0,), dtype=torch.float32)
            )
            v_c = (
                valid_flat.to(dtype=torch.int32).contiguous()
                if valid_flat is not None
                else x_c.new_empty((0,), dtype=torch.int32)
            )

            rstd = torch.empty((m_rows,), device=dev, dtype=torch.float32)
            block_k_r = _min_int(256, 1 << (d_dim - 1).bit_length())
            _genk2_rmsnorm_rstd_kernel[(m_rows,)](
                x_c,
                rstd,
                v_c,
                m_rows,
                D_dim=d_dim,
                BLOCK_K=block_k_r,
                EPS=float(eps),
                HAS_VALID=has_valid,
            )

            out = torch.empty((m_rows, n_out), device=dev, dtype=torch.float32)
            block_m, block_n, block_k = 64, 64, 64
            grid = ((m_rows + block_m - 1) // block_m, (n_out + block_n - 1) // block_n)
            _genk2_fused_rmsnorm_gemm_fwd_kernel[grid](
                x_c,
                w_rms_c,
                rstd,
                w_proj_c,
                b_c,
                out,
                x_c.stride(0),
                x_c.stride(1),
                w_proj_c.stride(0),
                w_proj_c.stride(1),
                out.stride(0),
                out.stride(1),
                m_rows,
                n_out,
                D_dim=d_dim,
                BLOCK_M=block_m,
                BLOCK_N=block_n,
                BLOCK_K=block_k,
                HAS_BIAS=has_bias,
                num_warps=4,
            )
            ctx.has_bias = has_bias
            ctx.has_valid = has_valid
            ctx.orig_dtype = orig_dtype
            ctx.save_for_backward(x_flat, rms_weight, w_qkv_gate, rstd, v_c)
            return out.to(dtype=orig_dtype)

        x_f = x_flat.to(dtype=torch.float32)
        if valid_flat is not None:
            x_f = x_f * valid_flat.unsqueeze(-1).to(dtype=torch.float32)
        w_r_f = rms_weight.to(dtype=torch.float32)
        rstd = torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + float(eps)).squeeze(-1)
        if valid_flat is not None:
            rstd = torch.where(valid_flat, rstd, rstd.new_zeros(()))
        x_norm = x_f * rstd.unsqueeze(-1) * w_r_f
        if use_bf16:
            xn_s = x_norm.to(dtype=torch.bfloat16).to(dtype=torch.float32)
            wp_s = w_qkv_gate.to(dtype=torch.bfloat16).to(dtype=torch.float32)
            b_f = bias.to(dtype=torch.float32) if bias is not None else None
            out = F.linear(xn_s, wp_s, b_f)
        else:
            b_f = bias.to(dtype=torch.float32) if bias is not None else None
            out = F.linear(x_norm, w_qkv_gate.to(dtype=torch.float32), b_f)

        ctx.has_bias = has_bias
        ctx.has_valid = has_valid
        ctx.orig_dtype = orig_dtype
        ctx.save_for_backward(
            x_flat,
            rms_weight,
            w_qkv_gate,
            rstd,
            valid_flat if valid_flat is not None else x_f.new_empty((0,), dtype=torch.bool),
        )
        return out.to(dtype=orig_dtype)

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> tuple[torch.Tensor | None, ...]:
        x_saved, w_rms, w_proj, rstd, v_saved = ctx.saved_tensors
        x_f = x_saved.to(dtype=torch.float32)
        w_r_f = w_rms.to(dtype=torch.float32)
        w_p_f = w_proj.to(dtype=torch.float32)
        has_bias = bool(ctx.has_bias)
        has_valid = bool(ctx.has_valid)

        dy_f = grad_out.to(dtype=torch.float32)
        d_bias = dy_f.sum(dim=0) if has_bias else None

        if has_valid:
            v_mask = (v_saved.to(dtype=torch.float32) > 0.0).unsqueeze(-1)
            x_eff = x_f * v_mask
        else:
            x_eff = x_f

        x_hat = x_eff * rstd.unsqueeze(-1)
        x_norm = x_hat * w_r_f
        dx_norm = torch.matmul(dy_f, w_p_f)
        dw_proj = torch.matmul(dy_f.t(), x_norm)

        d_x_hat = dx_norm * w_r_f
        c_term = (d_x_hat * x_hat).sum(dim=-1, keepdim=True) / float(x_f.shape[-1])
        dx = rstd.unsqueeze(-1) * (d_x_hat - x_hat * c_term)
        if has_valid:
            dx = dx * (v_saved.to(dtype=torch.float32) > 0.0).unsqueeze(-1)
        dw_rms = (dx_norm * x_hat).sum(dim=0)
        return (
            dx.to(dtype=ctx.orig_dtype),
            dw_rms.to(dtype=w_rms.dtype),
            dw_proj.to(dtype=w_proj.dtype),
            d_bias,
            None,
            None,
            None,
        )


class GenK4FusedRMSNormQKV(nn.Module):
    """Gen-K4 FP32-Adjoint Fused RMSNorm -> QKV_Gate Megakernel."""

    def __init__(
        self,
        d_model: int,
        split_sizes: tuple[int, ...],
        *,
        bias: bool = False,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.split_sizes = tuple(int(s) for s in split_sizes)
        self.total_out = sum(self.split_sizes)
        self.eps = float(eps)

        self.rms_weight = nn.Parameter(torch.ones(self.d_model, dtype=torch.float32))
        self.w_qkv_gate = nn.Parameter(torch.empty((self.total_out, self.d_model), dtype=torch.float32))
        if bias:
            self.bias = nn.Parameter(torch.zeros(self.total_out, dtype=torch.float32))
        else:
            self.register_parameter("bias", None)
        nn.init.normal_(self.w_qkv_gate, mean=0.0, std=0.5 / math.sqrt(float(self.d_model)))

    def forward(
        self,
        x: torch.Tensor,
        *,
        valid_mask: torch.Tensor | None = None,
        use_bf16: bool = False,
    ) -> tuple[torch.Tensor, ...]:
        b, t_len, d_dim = x.shape
        v_flat = valid_mask.reshape(-1) if valid_mask is not None else None
        packed = _GenK4FusedRMSNormQKVFn.apply(
            x.reshape(-1, d_dim),
            self.rms_weight,
            self.w_qkv_gate,
            self.bias,
            v_flat,
            self.eps,
            bool(use_bf16),
        )
        return packed.view(b, t_len, self.total_out).split(list(self.split_sizes), dim=-1)


def _genk4_spd8_step_update(
    a_raw: torch.Tensor,
    idx_d: torch.Tensor,
    eye8: torch.Tensor,
    lambda_min: float = 1e-4,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Symmetrize, apply scale-adaptive 1e-6*tr(A) SPD floor (when > lambda_min), and Cholesky-factorize."""
    a_sym = 0.5 * (a_raw + a_raw.transpose(-1, -2))
    diag_d = a_sym[..., idx_d, idx_d]
    tr_a = torch.where(diag_d > 0.0, diag_d, 0.0).sum(dim=-1)
    j_rel = 1e-6 * tr_a
    jitter = torch.where(j_rel > float(lambda_min), j_rel, 0.0)
    a_spd = a_sym + jitter.unsqueeze(-1).unsqueeze(-1) * eye8
    l_mat = _chol_8x8_torch(a_spd)
    return l_mat, tr_a, diag_d > 0.0


def _genk4_sparse_top2_pytorch_core(
    v_f: torch.Tensor,
    top2_idx: torch.Tensor,
    gw_top2: torch.Tensor,
    ze_top2: torch.Tensor,
    pb_top2: torch.Tensor,
    valid_tok: torch.Tensor,
    mu_init: torch.Tensor,
    L_init: torch.Tensor,
    *,
    apply_softplus_init: bool,
    lambda_min: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact FP32 sparse Top-2 PyTorch core with scale-adaptive 1e-6*tr(A) SPD floor + L L^T resync."""
    b, t_len, h_l1, _ = gw_top2.shape
    dev = v_f.device
    idx_d = torch.arange(8, device=dev)
    eye8 = torch.eye(8, device=dev, dtype=torch.float32)

    mu_cur = mu_init.to(dtype=torch.float32).clone()
    L_cur = unpack_tril8(L_init.to(dtype=torch.float32), apply_softplus_diag=bool(apply_softplus_init)).clone()

    b_idx = torch.arange(b, device=dev).view(b, 1, 1).expand(b, h_l1, 2)
    h_idx = torch.arange(h_l1, device=dev).view(1, h_l1, 1).expand(b, h_l1, 2)

    ro_steps: list[torch.Tensor] = []
    dl_steps: list[torch.Tensor] = []
    mh_steps: list[torch.Tensor] = []

    for t in range(t_len):
        vm = valid_tok[:, t].view(b, 1, 1)
        vt = v_f[:, t].unsqueeze(2)
        idx_t = top2_idx[:, t]
        gw_t = gw_top2[:, t]
        ze_t = ze_top2[:, t]
        pb_t = pb_top2[:, t]

        mu_sel = mu_cur[b_idx, h_idx, idx_t]
        L_sel = L_cur[b_idx, h_idx, idx_t]

        diag_b = L_sel[..., idx_d, idx_d]
        err = vt - mu_sel
        whitened = torch.einsum("bhkdc,bhkd->bhkc", L_sel, err)
        mahal_2 = (whitened * whitened).sum(dim=-1)

        gam_2 = torch.exp(-F.softplus(ze_t) * gw_t)
        llt_2 = torch.matmul(L_sel, L_sel.transpose(-1, -2))
        a_raw = (
            gam_2.unsqueeze(-1).unsqueeze(-1) * llt_2
            + gw_t.unsqueeze(-1).unsqueeze(-1) * (err.unsqueeze(-1) * err.unsqueeze(-2))
            + ((1.0 - gam_2) * float(lambda_min)).unsqueeze(-1).unsqueeze(-1) * eye8
        )
        L_cand, _, _ = _genk4_spd8_step_update(a_raw, idx_d, eye8, lambda_min=float(lambda_min))
        mu_cand = mu_sel + gw_t.unsqueeze(-1) * err

        L_next_sel = torch.where(vm.unsqueeze(-1).unsqueeze(-1), L_cand, L_sel)
        mu_next_sel = torch.where(vm.unsqueeze(-1), mu_cand, mu_sel)

        mu_cur = mu_cur.index_put((b_idx, h_idx, idx_t), mu_next_sel, accumulate=False)
        L_cur = L_cur.index_put((b_idx, h_idx, idx_t), L_next_sel, accumulate=False)

        diag_a = L_next_sel[..., idx_d, idx_d]
        dlb_2 = 2.0 * (torch.log(diag_a) - torch.log(diag_b)).sum(dim=-1)
        gw_sum = gw_t.sum(dim=-1) + 1e-8
        dl_t = (gw_t * dlb_2).sum(dim=-1) / gw_sum

        p_read = torch.softmax(-0.5 * mahal_2 + pb_t, dim=-1)
        mh_t = (p_read * mahal_2).sum(dim=-1)
        ro_vec = torch.cat([mu_next_sel, diag_a], dim=-1)
        ro_t = (p_read.unsqueeze(-1) * ro_vec).sum(dim=2)

        v_row = valid_tok[:, t].view(b, 1)
        ro_steps.append(torch.where(v_row.unsqueeze(-1), ro_t, ro_t.new_zeros(())))
        dl_steps.append(torch.where(v_row, dl_t, dl_t.new_zeros(())))
        mh_steps.append(torch.where(v_row, mh_t, mh_t.new_zeros(())))

    return (
        torch.stack(ro_steps, dim=1),
        torch.stack(dl_steps, dim=1),
        torch.stack(mh_steps, dim=1),
        mu_cur,
        pack_tril8(L_cur),
    )


def genk4_sparse_top2_k2_dense_ref(
    v_obs: torch.Tensor,
    route_logits: torch.Tensor,
    z_erase: torch.Tensor,
    p_read_bias: torch.Tensor | None,
    valid_tok: torch.Tensor,
    mu_init: torch.Tensor,
    L_init: torch.Tensor,
    *,
    apply_softplus_init: bool = True,
    lambda_min: float = 1e-4,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact dense-booth FP32 PyTorch reference for Gen-K4 Sparse Top-2 K2 with 1e-6*tr(A) SPD floor."""
    b, t_len, h_l1, n_booths = route_logits.shape
    dev = v_obs.device
    idx_d = torch.arange(8, device=dev)
    eye8 = torch.eye(8, device=dev, dtype=torch.float32)

    v_f, top2_idx, gw_top2, ze_top2, _ = _prepare_top2_inputs(v_obs, route_logits, z_erase, p_read_bias)

    gw_dense = route_logits.new_zeros((b, t_len, h_l1, n_booths), dtype=torch.float32)
    gw_dense = gw_dense.scatter(-1, top2_idx, gw_top2)
    if z_erase.dim() == 3:
        ze_dense = z_erase.to(dtype=torch.float32).unsqueeze(-1).expand(b, t_len, h_l1, n_booths)
    else:
        ze_dense = z_erase.to(dtype=torch.float32)
    pb_dense = (
        p_read_bias.to(dtype=torch.float32)
        if p_read_bias is not None
        else route_logits.new_zeros((b, t_len, h_l1, n_booths), dtype=torch.float32)
    )
    active_dense = route_logits.new_zeros((b, t_len, h_l1, n_booths), dtype=torch.bool).scatter(
        -1, top2_idx, torch.ones_like(top2_idx, dtype=torch.bool)
    )

    mu_cur = mu_init.to(dtype=torch.float32).clone()
    L_cur = unpack_tril8(L_init.to(dtype=torch.float32), apply_softplus_diag=bool(apply_softplus_init)).clone()

    ro_steps: list[torch.Tensor] = []
    dl_steps: list[torch.Tensor] = []
    mh_steps: list[torch.Tensor] = []

    for t in range(t_len):
        vm_b = valid_tok[:, t].view(b, 1, 1)
        act_t = active_dense[:, t]
        upd_mask = vm_b & act_t
        vt = v_f[:, t].unsqueeze(2)
        gw_t = gw_dense[:, t]
        ze_t = ze_dense[:, t]
        pb_t = pb_dense[:, t]

        diag_b = L_cur[..., idx_d, idx_d]
        err = vt - mu_cur
        whitened = torch.einsum("bhndc,bhnd->bhnc", L_cur, err)
        mahal_all = (whitened * whitened).sum(dim=-1)

        gam_t = torch.exp(-F.softplus(ze_t) * gw_t)
        llt_all = torch.matmul(L_cur, L_cur.transpose(-1, -2))
        a_raw = (
            gam_t.unsqueeze(-1).unsqueeze(-1) * llt_all
            + gw_t.unsqueeze(-1).unsqueeze(-1) * (err.unsqueeze(-1) * err.unsqueeze(-2))
            + ((1.0 - gam_t) * float(lambda_min)).unsqueeze(-1).unsqueeze(-1) * eye8
        )
        L_cand, _, _ = _genk4_spd8_step_update(a_raw, idx_d, eye8, lambda_min=float(lambda_min))
        mu_cand = mu_cur + gw_t.unsqueeze(-1) * err

        L_cur = torch.where(upd_mask.unsqueeze(-1).unsqueeze(-1), L_cand, L_cur)
        mu_cur = torch.where(upd_mask.unsqueeze(-1), mu_cand, mu_cur)

        diag_a = L_cur[..., idx_d, idx_d]
        dlb_all = 2.0 * (torch.log(diag_a) - torch.log(diag_b)).sum(dim=-1)
        gw_sum = gw_t.sum(dim=-1) + 1e-8
        dl_t = (gw_t * dlb_all).sum(dim=-1) / gw_sum

        mahal_2 = mahal_all.gather(-1, top2_idx[:, t])
        pb_2 = pb_t.gather(-1, top2_idx[:, t])
        mu_2 = mu_cur.gather(2, top2_idx[:, t].unsqueeze(-1).expand(-1, -1, -1, 8))
        dg_2 = diag_a.gather(2, top2_idx[:, t].unsqueeze(-1).expand(-1, -1, -1, 8))

        p_read = torch.softmax(-0.5 * mahal_2 + pb_2, dim=-1)
        mh_t = (p_read * mahal_2).sum(dim=-1)
        ro_vec = torch.cat([mu_2, dg_2], dim=-1)
        ro_t = (p_read.unsqueeze(-1) * ro_vec).sum(dim=2)

        v_row = valid_tok[:, t].view(b, 1)
        ro_steps.append(torch.where(v_row.unsqueeze(-1), ro_t, ro_t.new_zeros(())))
        dl_steps.append(torch.where(v_row, dl_t, dl_t.new_zeros(())))
        mh_steps.append(torch.where(v_row, mh_t, mh_t.new_zeros(())))

    return (
        torch.stack(ro_steps, dim=1),
        torch.stack(dl_steps, dim=1),
        torch.stack(mh_steps, dim=1),
        mu_cur,
        pack_tril8(L_cur),
    )


class _GenK4FP32AdjointK2Fn(torch.autograd.Function):
    """Gen-K4 CUDA Triton autograd.Function: 256-CTA Sparse Top-2 K2 with FP32 adjoints & 1e-6*tr(A) floor."""

    @staticmethod
    def forward(
        ctx: Any,
        v_obs: torch.Tensor,
        top2_idx: torch.Tensor,
        g_write_top2: torch.Tensor,
        z_erase_top2: torch.Tensor,
        pb_top2: torch.Tensor,
        valid_tok: torch.Tensor,
        mu_init: torch.Tensor,
        L_init: torch.Tensor,
        apply_softplus_init: bool,
        lambda_min: float,
        subblock_size: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        b, t_len, h_l1, _ = g_write_top2.shape
        n_booths = int(mu_init.shape[2])
        s_blk = _max_int(1, int(subblock_size))
        n_sub = _max_int(1, (int(t_len) + s_blk - 1) // s_blk)
        dev = v_obs.device
        v_orig_dtype = v_obs.dtype

        v_c = v_obs.to(dtype=torch.float32).contiguous()
        idx_c = top2_idx.contiguous()
        gw_c = g_write_top2.to(dtype=torch.float32).contiguous()
        ze_c = z_erase_top2.to(dtype=torch.float32).contiguous()
        pb_c = pb_top2.to(dtype=torch.float32).contiguous()
        val_c = valid_tok.contiguous()
        mu0_c = mu_init.to(dtype=torch.float32).contiguous()
        L0_c = L_init.to(dtype=torch.float32).contiguous()

        a_mu = torch.ones((b, n_sub, h_l1, n_booths), device=dev, dtype=torch.float32)
        b_mu = torch.zeros((b, n_sub, h_l1, n_booths, 8), device=dev, dtype=torch.float32)
        gam_sub = torch.ones((b, n_sub, h_l1, n_booths), device=dev, dtype=torch.float32)
        M0_sub = torch.zeros((b, n_sub, h_l1, n_booths, 8, 8), device=dev, dtype=torch.float32)
        v1_sub = torch.zeros((b, n_sub, h_l1, n_booths, 8), device=dev, dtype=torch.float32)
        s2_sub = torch.zeros((b, n_sub, h_l1, n_booths), device=dev, dtype=torch.float32)
        touched = torch.zeros((b, n_sub, h_l1, n_booths), device=dev, dtype=torch.int32)
        j_act = torch.zeros((b, n_sub, h_l1, n_booths), device=dev, dtype=torch.int32)
        diag_pos = torch.zeros((b, n_sub, h_l1, n_booths, 8), device=dev, dtype=torch.int32)

        _genk4_subblock_summary_kernel[(b * h_l1, n_sub)](
            v_c,
            idx_c,
            gw_c,
            ze_c,
            val_c,
            a_mu,
            b_mu,
            gam_sub,
            M0_sub,
            v1_sub,
            s2_sub,
            touched,
            v_c.stride(0),
            v_c.stride(1),
            v_c.stride(2),
            v_c.stride(3),
            gw_c.stride(0),
            gw_c.stride(1),
            gw_c.stride(2),
            gw_c.stride(3),
            val_c.stride(0),
            val_c.stride(1),
            a_mu.stride(0),
            a_mu.stride(1),
            a_mu.stride(2),
            a_mu.stride(3),
            b_mu.stride(3),
            M0_sub.stride(3),
            M0_sub.stride(4),
            t_len,
            h_l1,
            SUBBLOCK_SIZE=s_blk,
            LAMBDA_MIN=float(lambda_min),
            num_warps=2,
        )

        mu_ckpt = torch.empty((b, n_sub, h_l1, n_booths, 8), device=dev, dtype=torch.float32)
        L_ckpt = torch.empty((b, n_sub, h_l1, n_booths, 8, 8), device=dev, dtype=torch.float32)
        L_end_ckpt = torch.empty((b, n_sub, h_l1, n_booths, 8, 8), device=dev, dtype=torch.float32)
        mu_final = torch.empty((b, h_l1, n_booths, 8), device=dev, dtype=torch.float32)
        L_final = torch.empty_like(L0_c)

        _genk4_prefix_scan_fwd_kernel[(b * h_l1, n_booths)](
            mu0_c,
            L0_c,
            a_mu,
            b_mu,
            gam_sub,
            M0_sub,
            v1_sub,
            s2_sub,
            touched,
            j_act,
            diag_pos,
            mu_ckpt,
            L_ckpt,
            L_end_ckpt,
            mu_final,
            L_final,
            mu0_c.stride(0),
            mu0_c.stride(1),
            mu0_c.stride(2),
            mu0_c.stride(3),
            L0_c.stride(0),
            L0_c.stride(1),
            L0_c.stride(2),
            L0_c.stride(3),
            a_mu.stride(0),
            a_mu.stride(1),
            a_mu.stride(2),
            a_mu.stride(3),
            b_mu.stride(3),
            M0_sub.stride(3),
            M0_sub.stride(4),
            h_l1,
            n_sub,
            APPLY_SOFTPLUS=bool(apply_softplus_init),
            LAMBDA_MIN=float(lambda_min),
            num_warps=1,
        )

        mu_sub = mu_ckpt.clone()
        L_sub = L_ckpt.clone()
        mu_in_hist = torch.empty((b, t_len, h_l1, 2, 8), device=dev, dtype=torch.float32)
        L_in_hist = torch.empty((b, t_len, h_l1, 2, 8, 8), device=dev, dtype=torch.float32)
        out_ro = torch.empty((b, t_len, h_l1, 16), device=dev, dtype=torch.float32)
        out_dl = torch.empty((b, t_len, h_l1), device=dev, dtype=torch.float32)
        out_mh = torch.empty((b, t_len, h_l1), device=dev, dtype=torch.float32)

        _genk4_subblock_readout_fwd_kernel[(b * h_l1, n_sub)](
            v_c,
            idx_c,
            gw_c,
            ze_c,
            pb_c,
            val_c,
            mu_sub,
            L_sub,
            mu_in_hist,
            L_in_hist,
            out_ro,
            out_dl,
            out_mh,
            v_c.stride(0),
            v_c.stride(1),
            v_c.stride(2),
            v_c.stride(3),
            gw_c.stride(0),
            gw_c.stride(1),
            gw_c.stride(2),
            gw_c.stride(3),
            val_c.stride(0),
            val_c.stride(1),
            mu_sub.stride(0),
            mu_sub.stride(1),
            mu_sub.stride(2),
            mu_sub.stride(3),
            mu_sub.stride(4),
            L_sub.stride(0),
            L_sub.stride(1),
            L_sub.stride(2),
            L_sub.stride(3),
            L_sub.stride(4),
            L_sub.stride(5),
            mu_in_hist.stride(0),
            mu_in_hist.stride(1),
            mu_in_hist.stride(2),
            mu_in_hist.stride(3),
            mu_in_hist.stride(4),
            L_in_hist.stride(0),
            L_in_hist.stride(1),
            L_in_hist.stride(2),
            L_in_hist.stride(3),
            L_in_hist.stride(4),
            L_in_hist.stride(5),
            out_ro.stride(0),
            out_ro.stride(1),
            out_ro.stride(2),
            out_ro.stride(3),
            out_dl.stride(0),
            out_dl.stride(1),
            out_dl.stride(2),
            t_len,
            h_l1,
            SUBBLOCK_SIZE=s_blk,
            LAMBDA_MIN=float(lambda_min),
            num_warps=2,
        )

        ctx.lambda_min = float(lambda_min)
        ctx.apply_softplus_init = bool(apply_softplus_init)
        ctx.subblock_size = s_blk
        ctx.n_sub = n_sub
        ctx.v_orig_dtype = v_orig_dtype
        ctx.save_for_backward(
            v_c,
            idx_c,
            gw_c,
            ze_c,
            pb_c,
            val_c,
            mu_in_hist,
            L_in_hist,
            L0_c,
            a_mu,
            gam_sub,
            v1_sub,
            s2_sub,
            touched,
            j_act,
            diag_pos,
            mu_ckpt,
            L_ckpt,
            L_end_ckpt,
        )
        return out_ro, out_dl, out_mh, mu_final, L_final

    @staticmethod
    def backward(
        ctx: Any,
        d_ro: torch.Tensor,
        d_dl: torch.Tensor,
        d_mh: torch.Tensor,
        d_mu_final: torch.Tensor,
        d_L_final: torch.Tensor,
    ) -> tuple[torch.Tensor | None, ...]:
        (
            v_c,
            idx_c,
            gw_c,
            ze_c,
            pb_c,
            val_c,
            mu_in_hist,
            L_in_hist,
            L0_c,
            a_mu,
            gam_sub,
            v1_sub,
            s2_sub,
            touched,
            j_act,
            diag_pos,
            mu_ckpt,
            L_ckpt,
            L_end_ckpt,
        ) = ctx.saved_tensors
        b, t_len, h_l1, _ = gw_c.shape
        n_booths = int(a_mu.shape[3])
        s_blk = int(ctx.subblock_size)
        n_sub = int(ctx.n_sub)
        dev = v_c.device

        d_ro_c = d_ro.to(dtype=torch.float32).contiguous()
        d_dl_c = d_dl.to(dtype=torch.float32).contiguous()
        d_mh_c = d_mh.to(dtype=torch.float32).contiguous()
        dmu_fin_c = d_mu_final.to(dtype=torch.float32).contiguous()
        dL_fin_mat = unpack_tril8_grad(d_L_final.to(dtype=torch.float32)).contiguous()

        dv = torch.empty_like(v_c, dtype=torch.float32)
        dgw = torch.empty_like(gw_c, dtype=torch.float32)
        dze = torch.empty_like(ze_c, dtype=torch.float32)
        dpb = torch.empty_like(pb_c, dtype=torch.float32)

        dmu_loc = torch.zeros((b, n_sub, h_l1, n_booths, 8), device=dev, dtype=torch.float32)
        dL_loc = torch.zeros((b, n_sub, h_l1, n_booths, 8, 8), device=dev, dtype=torch.float32)
        _genk4_subblock_bwd_kernel[(b * h_l1, n_sub)](
            v_c,
            idx_c,
            gw_c,
            ze_c,
            pb_c,
            val_c,
            mu_in_hist,
            L_in_hist,
            d_ro_c,
            d_dl_c,
            d_mh_c,
            dmu_loc,
            dL_loc,
            dv,
            dgw,
            dze,
            dpb,
            v_c.stride(0),
            v_c.stride(1),
            v_c.stride(2),
            v_c.stride(3),
            gw_c.stride(0),
            gw_c.stride(1),
            gw_c.stride(2),
            gw_c.stride(3),
            val_c.stride(0),
            val_c.stride(1),
            dmu_loc.stride(0),
            dmu_loc.stride(1),
            dmu_loc.stride(2),
            dmu_loc.stride(3),
            dmu_loc.stride(4),
            dL_loc.stride(0),
            dL_loc.stride(1),
            dL_loc.stride(2),
            dL_loc.stride(3),
            dL_loc.stride(4),
            dL_loc.stride(5),
            mu_in_hist.stride(0),
            mu_in_hist.stride(1),
            mu_in_hist.stride(2),
            mu_in_hist.stride(3),
            mu_in_hist.stride(4),
            L_in_hist.stride(0),
            L_in_hist.stride(1),
            L_in_hist.stride(2),
            L_in_hist.stride(3),
            L_in_hist.stride(4),
            L_in_hist.stride(5),
            d_ro_c.stride(0),
            d_ro_c.stride(1),
            d_ro_c.stride(2),
            d_ro_c.stride(3),
            d_dl_c.stride(0),
            d_dl_c.stride(1),
            d_dl_c.stride(2),
            t_len,
            h_l1,
            SUBBLOCK_SIZE=s_blk,
            LAMBDA_MIN=float(ctx.lambda_min),
            EMIT_INPUT_GRADS=False,
            num_warps=2,
        )

        dmu_end_ckpt = torch.empty_like(dmu_loc)
        dL_end_ckpt = torch.empty_like(dL_loc)
        _genk4_prefix_scan_bwd_kernel[(b * h_l1, n_booths)](
            a_mu,
            gam_sub,
            v1_sub,
            s2_sub,
            touched,
            j_act,
            diag_pos,
            mu_ckpt,
            L_ckpt,
            L_end_ckpt,
            dmu_loc,
            dL_loc,
            dmu_fin_c,
            dL_fin_mat,
            dmu_end_ckpt,
            dL_end_ckpt,
            dmu_fin_c.stride(0),
            dmu_fin_c.stride(1),
            dmu_fin_c.stride(2),
            dmu_fin_c.stride(3),
            dL_fin_mat.stride(0),
            dL_fin_mat.stride(1),
            dL_fin_mat.stride(2),
            dL_fin_mat.stride(3),
            dL_fin_mat.stride(4),
            a_mu.stride(0),
            a_mu.stride(1),
            a_mu.stride(2),
            a_mu.stride(3),
            v1_sub.stride(3),
            L_ckpt.stride(3),
            L_ckpt.stride(4),
            h_l1,
            n_sub,
            num_warps=1,
        )

        _genk4_subblock_bwd_kernel[(b * h_l1, n_sub)](
            v_c,
            idx_c,
            gw_c,
            ze_c,
            pb_c,
            val_c,
            mu_in_hist,
            L_in_hist,
            d_ro_c,
            d_dl_c,
            d_mh_c,
            dmu_end_ckpt,
            dL_end_ckpt,
            dv,
            dgw,
            dze,
            dpb,
            v_c.stride(0),
            v_c.stride(1),
            v_c.stride(2),
            v_c.stride(3),
            gw_c.stride(0),
            gw_c.stride(1),
            gw_c.stride(2),
            gw_c.stride(3),
            val_c.stride(0),
            val_c.stride(1),
            dmu_end_ckpt.stride(0),
            dmu_end_ckpt.stride(1),
            dmu_end_ckpt.stride(2),
            dmu_end_ckpt.stride(3),
            dmu_end_ckpt.stride(4),
            dL_end_ckpt.stride(0),
            dL_end_ckpt.stride(1),
            dL_end_ckpt.stride(2),
            dL_end_ckpt.stride(3),
            dL_end_ckpt.stride(4),
            dL_end_ckpt.stride(5),
            mu_in_hist.stride(0),
            mu_in_hist.stride(1),
            mu_in_hist.stride(2),
            mu_in_hist.stride(3),
            mu_in_hist.stride(4),
            L_in_hist.stride(0),
            L_in_hist.stride(1),
            L_in_hist.stride(2),
            L_in_hist.stride(3),
            L_in_hist.stride(4),
            L_in_hist.stride(5),
            d_ro_c.stride(0),
            d_ro_c.stride(1),
            d_ro_c.stride(2),
            d_ro_c.stride(3),
            d_dl_c.stride(0),
            d_dl_c.stride(1),
            d_dl_c.stride(2),
            t_len,
            h_l1,
            SUBBLOCK_SIZE=s_blk,
            LAMBDA_MIN=float(ctx.lambda_min),
            EMIT_INPUT_GRADS=True,
            num_warps=2,
        )

        dmu_init = dmu_end_ckpt[:, 0]
        dL_init_mat = dL_end_ckpt[:, 0]
        with torch.enable_grad():
            L_in_req = L0_c.clone().requires_grad_(True)
            L_unp = unpack_tril8(L_in_req, apply_softplus_diag=ctx.apply_softplus_init)
            d_L_init = torch.autograd.grad(outputs=L_unp, inputs=L_in_req, grad_outputs=dL_init_mat)[0]

        return dv.to(dtype=ctx.v_orig_dtype), None, dgw, dze, dpb, None, dmu_init, d_L_init, None, None, None


class _GenK4PyTorchChunkedFn(torch.autograd.Function):
    """Exact CPU/FP32 3-stage parallel-subblock Gen-K4 Sparse Top-2 K2 with 1e-6*tr(A) SPD floor."""

    @staticmethod
    def forward(
        ctx: Any,
        v_obs: torch.Tensor,
        top2_idx: torch.Tensor,
        gw_top2: torch.Tensor,
        ze_top2: torch.Tensor,
        pb_top2: torch.Tensor,
        valid_tok: torch.Tensor,
        mu_init: torch.Tensor,
        L_init: torch.Tensor,
        apply_softplus_init: bool,
        lambda_min: float,
        subblock_size: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        b, t_len, h_l1, _ = gw_top2.shape
        n_booths = int(mu_init.shape[2])
        s_blk = _max_int(1, int(subblock_size))
        n_sub = _max_int(1, (int(t_len) + s_blk - 1) // s_blk)
        dev = v_obs.device
        eye8 = torch.eye(8, device=dev, dtype=torch.float32)
        idx_d = torch.arange(8, device=dev)
        v_orig_dtype = v_obs.dtype
        v_f = v_obs.to(dtype=torch.float32)

        with torch.no_grad():
            a_mu = torch.ones((b, n_sub, h_l1, n_booths), device=dev, dtype=torch.float32)
            b_mu = torch.zeros((b, n_sub, h_l1, n_booths, 8), device=dev, dtype=torch.float32)
            gam_sub = torch.ones((b, n_sub, h_l1, n_booths), device=dev, dtype=torch.float32)
            m0_sub = torch.zeros((b, n_sub, h_l1, n_booths, 8, 8), device=dev, dtype=torch.float32)
            v1_sub = torch.zeros((b, n_sub, h_l1, n_booths, 8), device=dev, dtype=torch.float32)
            s2_sub = torch.zeros((b, n_sub, h_l1, n_booths), device=dev, dtype=torch.float32)
            touched = torch.zeros((b, n_sub, h_l1, n_booths), device=dev, dtype=torch.bool)
            j_act = torch.zeros((b, n_sub, h_l1, n_booths), device=dev, dtype=torch.bool)
            diag_pos = torch.zeros((b, n_sub, h_l1, n_booths, 8), device=dev, dtype=torch.bool)

            bi = torch.arange(b, device=dev).view(b, 1).expand(b, h_l1)
            hi = torch.arange(h_l1, device=dev).view(1, h_l1).expand(b, h_l1)

            for s in range(n_sub):
                t0 = s * s_blk
                t1 = _min_int(t0 + s_blk, int(t_len))
                for t in range(t0, t1):
                    vm = valid_tok[:, t].view(b, 1)
                    vt = v_f[:, t]
                    for k in range(2):
                        ki = top2_idx[:, t, :, k]
                        gw_k = gw_top2[:, t, :, k]
                        ze_k = ze_top2[:, t, :, k]
                        gam_k = torch.exp(-F.softplus(ze_k) * gw_k)

                        a_old = a_mu[:, s][bi, hi, ki]
                        b_old = b_mu[:, s][bi, hi, ki]
                        gs_old = gam_sub[:, s][bi, hi, ki]
                        m0_old = m0_sub[:, s][bi, hi, ki]
                        v1_old = v1_sub[:, s][bi, hi, ki]
                        s2_old = s2_sub[:, s][bi, hi, ki]
                        tc_old = touched[:, s][bi, hi, ki]

                        r_t = vt - b_old
                        a_new = torch.where(vm, (1.0 - gw_k) * a_old, a_old)
                        b_new = torch.where(vm.unsqueeze(-1), b_old + gw_k.unsqueeze(-1) * r_t, b_old)
                        gs_new = torch.where(vm, gam_k * gs_old, gs_old)
                        m0_cand = (
                            gam_k.unsqueeze(-1).unsqueeze(-1) * m0_old
                            + gw_k.unsqueeze(-1).unsqueeze(-1) * (r_t.unsqueeze(-1) * r_t.unsqueeze(-2))
                            + ((1.0 - gam_k) * float(lambda_min)).unsqueeze(-1).unsqueeze(-1) * eye8
                        )
                        m0_new = torch.where(vm.unsqueeze(-1).unsqueeze(-1), m0_cand, m0_old)
                        v1_cand = gam_k.unsqueeze(-1) * v1_old + (gw_k * a_old).unsqueeze(-1) * r_t
                        v1_new = torch.where(vm.unsqueeze(-1), v1_cand, v1_old)
                        s2_new = torch.where(vm, gam_k * s2_old + gw_k * a_old * a_old, s2_old)
                        tc_new = tc_old | vm

                        a_mu[:, s] = a_mu[:, s].index_put((bi, hi, ki), a_new)
                        b_mu[:, s] = b_mu[:, s].index_put((bi, hi, ki), b_new)
                        gam_sub[:, s] = gam_sub[:, s].index_put((bi, hi, ki), gs_new)
                        m0_sub[:, s] = m0_sub[:, s].index_put((bi, hi, ki), m0_new)
                        v1_sub[:, s] = v1_sub[:, s].index_put((bi, hi, ki), v1_new)
                        s2_sub[:, s] = s2_sub[:, s].index_put((bi, hi, ki), s2_new)
                        touched[:, s] = touched[:, s].index_put((bi, hi, ki), tc_new)

            mu_cur = mu_init.to(dtype=torch.float32).clone()
            L_cur = unpack_tril8(L_init.to(dtype=torch.float32), apply_softplus_diag=bool(apply_softplus_init)).clone()
            A_cur = torch.matmul(L_cur, L_cur.transpose(-1, -2))

            mu_ckpt_list: list[torch.Tensor] = []
            L_ckpt_list: list[torch.Tensor] = []
            L_end_list: list[torch.Tensor] = []

            for s in range(n_sub):
                mu_ckpt_list.append(mu_cur.clone())
                L_ckpt_list.append(L_cur.clone())
                t_s = touched[:, s]
                mu_next = a_mu[:, s].unsqueeze(-1) * mu_cur + b_mu[:, s]
                cross = v1_sub[:, s].unsqueeze(-1) * mu_cur.unsqueeze(-2) + mu_cur.unsqueeze(-1) * v1_sub[:, s].unsqueeze(-2)
                quad = s2_sub[:, s].unsqueeze(-1).unsqueeze(-1) * (mu_cur.unsqueeze(-1) * mu_cur.unsqueeze(-2))
                a_raw = gam_sub[:, s].unsqueeze(-1).unsqueeze(-1) * A_cur + m0_sub[:, s] - cross + quad
                L_next, tr_s, dpos_s = _genk4_spd8_step_update(a_raw, idx_d, eye8, lambda_min=float(lambda_min))
                a_resync = torch.matmul(L_next, L_next.transpose(-1, -2))

                j_act[:, s] = t_s & ((1e-6 * tr_s) > float(lambda_min))
                diag_pos[:, s] = t_s.unsqueeze(-1) & dpos_s

                mu_cur = torch.where(t_s.unsqueeze(-1), mu_next, mu_cur)
                A_cur = torch.where(t_s.unsqueeze(-1).unsqueeze(-1), a_resync, A_cur)
                L_cur = torch.where(t_s.unsqueeze(-1).unsqueeze(-1), L_next, L_cur)
                L_end_list.append(L_cur.clone())

            mu_ckpt = torch.stack(mu_ckpt_list, dim=1)
            L_ckpt = torch.stack(L_ckpt_list, dim=1)
            L_end_ckpt = torch.stack(L_end_list, dim=1)
            L_final = pack_tril8(L_cur)

            ro_chunks: list[torch.Tensor] = []
            dl_chunks: list[torch.Tensor] = []
            mh_chunks: list[torch.Tensor] = []
            for s in range(n_sub):
                t0 = s * s_blk
                t1 = _min_int(t0 + s_blk, int(t_len))
                ro_s, dl_s, mh_s, _, _ = _genk4_sparse_top2_pytorch_core(
                    v_f[:, t0:t1],
                    top2_idx[:, t0:t1],
                    gw_top2[:, t0:t1],
                    ze_top2[:, t0:t1],
                    pb_top2[:, t0:t1],
                    valid_tok[:, t0:t1],
                    mu_ckpt[:, s],
                    pack_tril8(L_ckpt[:, s]),
                    apply_softplus_init=False,
                    lambda_min=float(lambda_min),
                )
                ro_chunks.append(ro_s)
                dl_chunks.append(dl_s)
                mh_chunks.append(mh_s)

            out_ro = torch.cat(ro_chunks, dim=1)
            out_dl = torch.cat(dl_chunks, dim=1)
            out_mh = torch.cat(mh_chunks, dim=1)

        ctx.lambda_min = float(lambda_min)
        ctx.apply_softplus_init = bool(apply_softplus_init)
        ctx.subblock_size = s_blk
        ctx.n_sub = n_sub
        ctx.v_orig_dtype = v_orig_dtype
        ctx.save_for_backward(
            v_f,
            top2_idx,
            gw_top2,
            ze_top2,
            pb_top2,
            valid_tok,
            L_init.to(dtype=torch.float32),
            a_mu,
            gam_sub,
            v1_sub,
            s2_sub,
            touched,
            j_act,
            diag_pos,
            mu_ckpt,
            L_ckpt,
            L_end_ckpt,
        )
        return out_ro, out_dl, out_mh, mu_cur, L_final

    @staticmethod
    def backward(
        ctx: Any,
        d_ro: torch.Tensor,
        d_dl: torch.Tensor,
        d_mh: torch.Tensor,
        d_mu_final: torch.Tensor,
        d_L_final: torch.Tensor,
    ) -> tuple[torch.Tensor | None, ...]:
        (
            v_f,
            top2_idx,
            gw_top2,
            ze_top2,
            pb_top2,
            valid_tok,
            L0_c,
            a_mu,
            gam_sub,
            v1_sub,
            s2_sub,
            touched,
            j_act,
            diag_pos,
            mu_ckpt,
            L_ckpt,
            L_end_ckpt,
        ) = ctx.saved_tensors
        s_blk = int(ctx.subblock_size)
        n_sub = int(ctx.n_sub)
        t_len = int(v_f.shape[1])
        dev = v_f.device
        eye8 = torch.eye(8, device=dev, dtype=torch.float32)
        idx_d = torch.arange(8, device=dev)

        def _chol_bwd_mat(l_mat: torch.Tensor, d_l_mat: torch.Tensor) -> torch.Tensor:
            a_mat = torch.matmul(l_mat, l_mat.transpose(-1, -2)).clone().requires_grad_(True)
            l_out = _chol_8x8_torch(a_mat)
            return torch.autograd.grad(l_out, a_mat, grad_outputs=torch.tril(d_l_mat))[0]

        with torch.enable_grad():
            dmu_locs: list[torch.Tensor] = []
            dL_locs: list[torch.Tensor] = []
            for s in range(n_sub):
                t0 = s * s_blk
                t1 = _min_int(t0 + s_blk, t_len)
                mus = mu_ckpt[:, s].clone().requires_grad_(True)
                ls_mat = L_ckpt[:, s].clone().requires_grad_(True)
                lp = pack_tril8(ls_mat)
                ro_s, dl_s, mh_s, _, _ = _genk4_sparse_top2_pytorch_core(
                    v_f[:, t0:t1],
                    top2_idx[:, t0:t1],
                    gw_top2[:, t0:t1],
                    ze_top2[:, t0:t1],
                    pb_top2[:, t0:t1],
                    valid_tok[:, t0:t1],
                    mus,
                    lp,
                    apply_softplus_init=False,
                    lambda_min=float(ctx.lambda_min),
                )
                loss_s = (
                    (ro_s * d_ro[:, t0:t1]).sum()
                    + (dl_s * d_dl[:, t0:t1]).sum()
                    + (mh_s * d_mh[:, t0:t1]).sum()
                )
                g_mu_s, g_l_s = torch.autograd.grad(loss_s, (mus, ls_mat))
                dmu_locs.append(g_mu_s)
                dL_locs.append(torch.tril(g_l_s))

            l_fin_mat = L_end_ckpt[:, -1].clone().requires_grad_(True)
            dL_fin_mat = torch.tril(
                torch.autograd.grad(pack_tril8(l_fin_mat), l_fin_mat, grad_outputs=d_L_final.to(dtype=torch.float32))[0]
            )
            dmu_cur = d_mu_final.to(dtype=torch.float32).clone()
            dA_cur = _chol_bwd_mat(L_end_ckpt[:, -1], dL_fin_mat)

            dmu_ends: list[torch.Tensor] = [dmu_cur] * n_sub
            dL_ends: list[torch.Tensor] = [dL_fin_mat] * n_sub
            for s in range(n_sub - 1, -1, -1):
                dmu_ends[s] = dmu_cur.clone()
                dA_sym = 0.5 * (dA_cur + dA_cur.transpose(-1, -2))
                if s == n_sub - 1:
                    dL_ends[s] = dL_fin_mat.clone()
                else:
                    dL_ends[s] = torch.tril(2.0 * torch.matmul(dA_sym, L_end_ckpt[:, s]))

                d_tr_s = dA_sym[..., idx_d, idx_d].sum(dim=-1, keepdim=True)
                j_mask = j_act[:, s].unsqueeze(-1) & diag_pos[:, s]
                d_diag = torch.where(j_mask, 1e-6 * d_tr_s, 0.0)
                dA_raw = dA_sym + d_diag.unsqueeze(-1) * eye8

                dA_loc = _chol_bwd_mat(L_ckpt[:, s], dL_locs[s])
                dmu_from_A = (
                    -2.0 * torch.einsum("bhndc,bhnc->bhnd", dA_raw, v1_sub[:, s])
                    + 2.0 * s2_sub[:, s].unsqueeze(-1) * torch.einsum("bhndc,bhnc->bhnd", dA_raw, mu_ckpt[:, s])
                )
                t_s = touched[:, s]
                dmu_cur = dmu_locs[s] + torch.where(
                    t_s.unsqueeze(-1), a_mu[:, s].unsqueeze(-1) * dmu_cur + dmu_from_A, dmu_cur
                )
                dA_cur = dA_loc + torch.where(
                    t_s.unsqueeze(-1).unsqueeze(-1), gam_sub[:, s].unsqueeze(-1).unsqueeze(-1) * dA_raw, dA_sym
                )

            dv = torch.zeros_like(v_f)
            dgw = torch.zeros_like(gw_top2)
            dze = torch.zeros_like(ze_top2)
            dpb = torch.zeros_like(pb_top2)
            dmu_init = torch.zeros_like(mu_ckpt[:, 0])
            dL_init = torch.zeros_like(L0_c)

            for s in range(n_sub):
                t0 = s * s_blk
                t1 = _min_int(t0 + s_blk, t_len)
                vs = v_f[:, t0:t1].clone().requires_grad_(True)
                gws = gw_top2[:, t0:t1].clone().requires_grad_(True)
                zes = ze_top2[:, t0:t1].clone().requires_grad_(True)
                pbs = pb_top2[:, t0:t1].clone().requires_grad_(True)
                mus = mu_ckpt[:, s].clone().requires_grad_(True)
                ls_in = L0_c.clone().requires_grad_(True) if s == 0 else pack_tril8(L_ckpt[:, s]).clone().requires_grad_(True)
                ro_s, dl_s, mh_s, mu_e, lp_e = _genk4_sparse_top2_pytorch_core(
                    vs,
                    top2_idx[:, t0:t1],
                    gws,
                    zes,
                    pbs,
                    valid_tok[:, t0:t1],
                    mus,
                    ls_in,
                    apply_softplus_init=bool(ctx.apply_softplus_init) if s == 0 else False,
                    lambda_min=float(ctx.lambda_min),
                )
                l_e_unp = unpack_tril8(lp_e, apply_softplus_diag=False)
                loss_s = (
                    (ro_s * d_ro[:, t0:t1]).sum()
                    + (dl_s * d_dl[:, t0:t1]).sum()
                    + (mh_s * d_mh[:, t0:t1]).sum()
                    + (mu_e * dmu_ends[s]).sum()
                    + (l_e_unp * dL_ends[s]).sum()
                )
                g_s = torch.autograd.grad(loss_s, (vs, gws, zes, pbs, mus, ls_in))
                dv[:, t0:t1] = g_s[0]
                dgw[:, t0:t1] = g_s[1]
                dze[:, t0:t1] = g_s[2]
                dpb[:, t0:t1] = g_s[3]
                if s == 0:
                    dmu_init = g_s[4]
                    dL_init = g_s[5]

        return dv.to(dtype=ctx.v_orig_dtype), None, dgw, dze, dpb, None, dmu_init, dL_init, None, None, None


def genk4_fp32_adjoint_sparse_top2_k2(
    v_obs: torch.Tensor,
    route_logits: torch.Tensor,
    z_erase: torch.Tensor,
    p_read_bias: torch.Tensor | None,
    valid_tok: torch.Tensor,
    mu_init: torch.Tensor,
    L_init: torch.Tensor,
    *,
    apply_softplus_init: bool = True,
    lambda_min: float = 1e-4,
    subblock_size: int = 256,
    debug_fp32: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Gen-K4 FP32-Adjoint High-Occupancy Sparse Top-2 K2 with 1e-6*tr(A) SPD floor + L L^T resync."""
    v_f, top2_idx, gw_top2, ze_top2, pb_top2 = _prepare_top2_inputs(v_obs, route_logits, z_erase, p_read_bias)

    if (v_obs.device.type == "cuda") and _HAS_TRITON and (not debug_fp32) and (int(v_f.shape[-1]) == 8):
        v_in = v_obs if v_obs.dtype == torch.bfloat16 else v_f
        return _GenK4FP32AdjointK2Fn.apply(
            v_in,
            top2_idx,
            gw_top2,
            ze_top2,
            pb_top2,
            valid_tok,
            mu_init,
            L_init,
            bool(apply_softplus_init),
            float(lambda_min),
            int(subblock_size),
        )

    v_in = v_obs if v_obs.dtype == torch.bfloat16 else v_f
    return _GenK4PyTorchChunkedFn.apply(
        v_in,
        top2_idx,
        gw_top2,
        ze_top2,
        pb_top2,
        valid_tok,
        mu_init,
        L_init,
        bool(apply_softplus_init),
        float(lambda_min),
        int(subblock_size),
    )


class GenK4FP32AdjointK2(nn.Module):
    """Gen-K4 High-Occupancy Sparse Top-2 SPD8 K2 module wrapper."""

    def __init__(
        self,
        *,
        apply_softplus_init: bool = True,
        lambda_min: float = 1e-4,
        subblock_size: int = 256,
    ) -> None:
        super().__init__()
        self.apply_softplus_init = bool(apply_softplus_init)
        self.lambda_min = float(lambda_min)
        self.subblock_size = int(subblock_size)

    def forward(
        self,
        v_obs: torch.Tensor,
        route_logits: torch.Tensor,
        z_erase: torch.Tensor,
        p_read_bias: torch.Tensor | None,
        valid_tok: torch.Tensor,
        mu_init: torch.Tensor,
        L_init: torch.Tensor,
        *,
        debug_fp32: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return genk4_fp32_adjoint_sparse_top2_k2(
            v_obs,
            route_logits,
            z_erase,
            p_read_bias,
            valid_tok,
            mu_init,
            L_init,
            apply_softplus_init=self.apply_softplus_init,
            lambda_min=self.lambda_min,
            subblock_size=self.subblock_size,
            debug_fp32=debug_fp32,
        )


# ==============================================================================
# 4. Unified Multi-Generation H_780M Model (Gen-K0 .. Gen-K4)
# ==============================================================================


class LoopKL0BlockV143(nn.Module):
    """L0 Block switching cleanly across K0/K1 (baseline in/K1), K2/K3 (Gen-K2 QKV + K1), and K4 (FP32-Adjoint)."""

    def __init__(
        self,
        d_model: int,
        h_rot: int,
        h_delta: int,
        d_head: int,
        d_ff: int,
        n_layers_total: int,
        *,
        generation: str = "K3",
        chunk_size: int = 64,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.h_rot = int(h_rot)
        self.h_delta = int(h_delta)
        self.d_head = int(d_head)
        self.d_ff = int(d_ff)
        self.n_layers_total = int(n_layers_total)
        self.generation = str(generation).upper()
        self.chunk_size = int(chunk_size)
        self.gate_scale = 8.0 / math.sqrt(float(self.d_model))

        self.rot_dim = self.h_rot * self.d_head
        self.delta_dim = self.h_delta * self.d_head
        self.split_sizes = (
            self.rot_dim,
            self.rot_dim,
            self.rot_dim,
            self.h_rot,
            self.h_rot,
            self.delta_dim,
            self.delta_dim,
            self.delta_dim,
            self.h_delta,
            self.h_delta,
        )
        self.use_genk2_in = self.generation in ("K2", "K3", "K4")
        if self.generation == "K4":
            self.in_mega: nn.Module = GenK4FusedRMSNormQKV(self.d_model, self.split_sizes, bias=False)
        elif self.use_genk2_in:
            self.in_mega = GenK2FusedRMSNormQKV(self.d_model, self.split_sizes, bias=False)
        else:
            self.rms_weight = nn.Parameter(torch.ones(self.d_model, dtype=torch.float32))
            self.in_proj = nn.Linear(self.d_model, sum(self.split_sizes), bias=False)

        self.rot_k_bias = nn.Parameter(torch.zeros(self.rot_dim))
        self.gate_bias = nn.Parameter(torch.zeros(2 * self.h_rot + 2 * self.h_delta))
        self.ln_rot = nn.LayerNorm(self.rot_dim)
        self.ln_delta = nn.LayerNorm(self.delta_dim)
        self.o_proj = nn.Linear(self.rot_dim + self.delta_dim, self.d_model, bias=False)
        if self.generation == "K4":
            self.ffn: nn.Module = GenK4FP32AdjointSwiGLU(self.d_model, self.d_ff)
        elif self.generation == "K3":
            self.ffn = FusedTritonSwiGLU(self.d_model, self.d_ff)
        else:
            self.ffn = StandardSwiGLUFFN(self.d_model, self.d_ff)

        n_pairs = self.d_head // 2
        theta_low = [(math.pi * (2.0 * float(j) + 1.0) / float(8 * n_pairs)) for j in range(n_pairs)]
        self.register_buffer(
            "rot_theta",
            torch.tensor([list(theta_low) for _ in range(self.h_rot)], dtype=torch.float32),
            persistent=False,
        )
        self._post_init()

    def _post_init(self) -> None:
        inv_sqrt_d = 1.0 / math.sqrt(float(self.d_model))
        inv_sqrt_out = 1.0 / math.sqrt(float(self.rot_dim + self.delta_dim))
        inv_sqrt_ff = 1.0 / math.sqrt(float(self.d_ff))
        depth_scale = 1.0 / math.sqrt(float(self.n_layers_total))
        with torch.no_grad():
            if self.use_genk2_in:
                nn.init.normal_(self.in_mega.w_qkv_gate, mean=0.0, std=0.5 * inv_sqrt_d)  # type: ignore[arg-type]
            else:
                nn.init.normal_(self.in_proj.weight, mean=0.0, std=0.5 * inv_sqrt_d)
            self.rot_k_bias.zero_()
            self.gate_bias[: self.h_rot].fill_(3.6)
            self.gate_bias[self.h_rot : 2 * self.h_rot].zero_()
            for hi in range(self.h_delta):
                val = 3.1 + (6.6 - 3.1) * float(hi) / float(_max_int(1, self.h_delta - 1))
                self.gate_bias[2 * self.h_rot + hi].fill_(val)
            self.gate_bias[2 * self.h_rot + self.h_delta :].fill_(-2.2)
            nn.init.normal_(self.o_proj.weight, mean=0.0, std=0.5 * inv_sqrt_out * 0.75 * depth_scale)
            nn.init.normal_(self.ffn.w_gate, mean=0.0, std=0.5 * inv_sqrt_d)  # type: ignore[arg-type]
            nn.init.normal_(self.ffn.w_up, mean=0.0, std=0.5 * inv_sqrt_d)  # type: ignore[arg-type]
            nn.init.normal_(self.ffn.w_down, mean=0.0, std=0.5 * inv_sqrt_ff * 0.75 * depth_scale)  # type: ignore[arg-type]

    def forward(
        self,
        hidden: torch.Tensor,
        valid_tok: torch.Tensor,
        *,
        bf16_gemm: bool = True,
        debug_fp32: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b, t_len, _ = hidden.shape
        dev = hidden.device
        use_amp = bool(bf16_gemm and hidden.is_cuda and (not debug_fp32))
        v_f = valid_tok.unsqueeze(-1).to(dtype=torch.float32)

        if self.use_genk2_in:
            views = self.in_mega(hidden, valid_mask=valid_tok, use_bf16=use_amp)
        else:
            x_eff = hidden * v_f
            x_n = fused_rmsnorm(x_eff, self.rms_weight, eps=1e-6) * v_f
            if use_amp:
                packed = F.linear(x_n.to(dtype=torch.bfloat16), self.in_proj.weight.to(dtype=torch.bfloat16))
            else:
                packed = F.linear(x_n.to(dtype=torch.float32), self.in_proj.weight.to(dtype=torch.float32))
            views = packed.split(list(self.split_sizes), dim=-1)

        q_rot_raw, k_rot_raw, v_rot_raw, g_rot_raw, b_rot_raw, q_d_raw, k_d_raw, v_d_raw, a_d_raw, b_d_raw = views
        hr, hd = self.h_rot, self.h_delta
        g_rot = g_rot_raw.to(dtype=torch.float32) * self.gate_scale + self.gate_bias[:hr]
        b_rot = b_rot_raw.to(dtype=torch.float32) * self.gate_scale + self.gate_bias[hr : 2 * hr]
        a_d = a_d_raw.to(dtype=torch.float32) * self.gate_scale + self.gate_bias[2 * hr : 2 * hr + hd]
        b_d = b_d_raw.to(dtype=torch.float32) * self.gate_scale + self.gate_bias[2 * hr + hd :]

        q_rot = F.normalize(q_rot_raw.to(dtype=torch.float32).view(b, t_len, hr, self.d_head), p=2, dim=-1, eps=1e-6)
        k_rot = F.normalize(
            (k_rot_raw.to(dtype=torch.float32) + self.rot_k_bias).view(b, t_len, hr, self.d_head),
            p=2,
            dim=-1,
            eps=1e-6,
        )
        v_rot = v_rot_raw.to(dtype=torch.float32).view(b, t_len, hr, self.d_head)
        q_d = F.normalize(q_d_raw.to(dtype=torch.float32).view(b, t_len, hd, self.d_head), p=2, dim=-1, eps=1e-6)
        k_d = F.normalize(k_d_raw.to(dtype=torch.float32).view(b, t_len, hd, self.d_head), p=2, dim=-1, eps=1e-6)
        v_d = v_d_raw.to(dtype=torch.float32).view(b, t_len, hd, self.d_head)

        with torch.amp.autocast(dev.type, enabled=False):
            s_rot_0 = torch.zeros((b, hr, self.d_head, self.d_head), device=dev, dtype=torch.float32)
            s_delta_0 = torch.zeros((b, hd, self.d_head, self.d_head), device=dev, dtype=torch.float32)
            k1_fn = genk2_bf16_tc_l0_wy_delta if self.generation in ("K2", "K3", "K4") else fused_chunk_l0_wy_delta
            y_rot_4d, y_delta_4d, s_rot_next, s_delta_next = k1_fn(
                q_rot,
                k_rot,
                v_rot,
                g_rot,
                b_rot,
                q_d,
                k_d,
                v_d,
                a_d,
                b_d,
                self.rot_theta.to(dtype=torch.float32),
                valid_tok,
                s_rot_0,
                s_delta_0,
                chunk_size=self.chunk_size,
                bf16=bool(bf16_gemm),
                debug_fp32=debug_fp32,
            )

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            fused = torch.cat(
                [self.ln_rot(y_rot_4d.reshape(b, t_len, self.rot_dim)), self.ln_delta(y_delta_4d.reshape(b, t_len, self.delta_dim))],
                dim=-1,
            )
            h_mid = (hidden + self.o_proj(fused)) * v_f
        h_out = self.ffn(h_mid, v_f, use_bf16=use_amp)
        return h_out.to(dtype=torch.float32), s_rot_next, s_delta_next


class LoopKL1BlockV143(nn.Module):
    """L1 Block switching cleanly between Gen-K0 (dense v1.40 K2), Gen-K1..K3, and Gen-K4 (FP32-Adjoint)."""

    def __init__(
        self,
        d_model: int,
        h_l1: int,
        n_booths: int,
        d_ff: int,
        n_layers_total: int,
        *,
        generation: str = "K3",
        subblock_size: int = 256,
        lambda_min: float = 1e-4,
        spd_dim: int = 8,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.h_l1 = int(h_l1)
        self.n_booths = int(n_booths)
        self.d_booth = int(spd_dim)
        self.tril_dim = self.d_booth * (self.d_booth + 1) // 2
        self.ro_dim = self.h_l1 * 2 * self.d_booth
        self.d_ff = int(d_ff)
        self.n_layers_total = int(n_layers_total)
        self.generation = str(generation).upper()
        self.subblock_size = int(subblock_size)
        self.lambda_min = float(lambda_min)

        self.v_dim = self.h_l1 * self.d_booth
        self.route_dim = self.h_l1 * self.n_booths
        self.split_sizes = (self.v_dim, self.route_dim, self.route_dim, self.h_l1)
        self.use_genk2_in = self.generation in ("K2", "K3", "K4")
        if self.generation == "K4":
            self.in_mega: nn.Module = GenK4FusedRMSNormQKV(self.d_model, self.split_sizes, bias=True)
        elif self.use_genk2_in:
            self.in_mega = GenK2FusedRMSNormQKV(self.d_model, self.split_sizes, bias=True)
        else:
            self.rms_weight = nn.Parameter(torch.ones(self.d_model, dtype=torch.float32))
            self.in_proj = nn.Linear(self.d_model, sum(self.split_sizes), bias=True)

        self.mu_0 = nn.Parameter(torch.zeros(self.h_l1, self.n_booths, self.d_booth))
        l0_init = torch.zeros(self.h_l1, self.n_booths, self.tril_dim)
        l0_init[..., : self.d_booth] = 0.54132485
        self.L_raw_0 = nn.Parameter(l0_init)

        self.ln_ro = nn.LayerNorm(self.ro_dim)
        self.out_proj = nn.Linear(self.ro_dim, self.d_model, bias=False)
        if self.generation == "K4":
            self.ffn: nn.Module = GenK4FP32AdjointSwiGLU(self.d_model, self.d_ff)
        elif self.generation == "K3":
            self.ffn = FusedTritonSwiGLU(self.d_model, self.d_ff)
        else:
            self.ffn = StandardSwiGLUFFN(self.d_model, self.d_ff)
        self._post_init()

    def _post_init(self) -> None:
        inv_sqrt_d = 1.0 / math.sqrt(float(self.d_model))
        inv_sqrt_ro = 1.0 / math.sqrt(float(self.ro_dim))
        inv_sqrt_ff = 1.0 / math.sqrt(float(self.d_ff))
        depth_scale = 1.0 / math.sqrt(float(self.n_layers_total))
        with torch.no_grad():
            if self.use_genk2_in:
                w_p = self.in_mega.w_qkv_gate  # type: ignore[assignment]
                b_p = self.in_mega.bias  # type: ignore[assignment]
            else:
                w_p = self.in_proj.weight
                b_p = self.in_proj.bias
            nn.init.normal_(w_p[: self.v_dim], mean=0.0, std=0.5 * inv_sqrt_d)  # type: ignore[index]
            nn.init.normal_(w_p[self.v_dim :], mean=0.0, std=0.05)  # type: ignore[index]
            assert b_p is not None
            b_p[: self.v_dim + 2 * self.route_dim].zero_()
            b_p[self.v_dim + 2 * self.route_dim :].fill_(-3.0)
            nn.init.normal_(self.out_proj.weight, mean=0.0, std=0.5 * inv_sqrt_ro * 0.75 * depth_scale)
            nn.init.normal_(self.ffn.w_gate, mean=0.0, std=0.5 * inv_sqrt_d)  # type: ignore[arg-type]
            nn.init.normal_(self.ffn.w_up, mean=0.0, std=0.5 * inv_sqrt_d)  # type: ignore[arg-type]
            nn.init.normal_(self.ffn.w_down, mean=0.0, std=0.5 * inv_sqrt_ff * 0.75 * depth_scale)  # type: ignore[arg-type]

    def forward(
        self,
        hidden: torch.Tensor,
        valid_tok: torch.Tensor,
        *,
        bf16_gemm: bool = True,
        debug_fp32: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        b, t_len, _ = hidden.shape
        dev = hidden.device
        use_amp = bool(bf16_gemm and hidden.is_cuda and (not debug_fp32))
        v_f = valid_tok.unsqueeze(-1).to(dtype=torch.float32)

        if self.use_genk2_in:
            v_raw, w_write_raw, p_bias_raw, z_erase_raw = self.in_mega(
                hidden, valid_mask=valid_tok, use_bf16=use_amp
            )
        else:
            x_eff = hidden * v_f
            x_n = fused_rmsnorm(x_eff, self.rms_weight, eps=1e-6) * v_f
            if use_amp:
                packed = F.linear(
                    x_n.to(dtype=torch.bfloat16),
                    self.in_proj.weight.to(dtype=torch.bfloat16),
                    self.in_proj.bias.to(dtype=torch.bfloat16),
                )
            else:
                packed = F.linear(
                    x_n.to(dtype=torch.float32),
                    self.in_proj.weight.to(dtype=torch.float32),
                    self.in_proj.bias.to(dtype=torch.float32),
                )
            v_raw, w_write_raw, p_bias_raw, z_erase_raw = packed.split(list(self.split_sizes), dim=-1)

        with torch.amp.autocast(dev.type, enabled=False):
            v_obs = F.normalize(
                v_raw.to(dtype=torch.float32).view(b, t_len, self.h_l1, self.d_booth), p=2, dim=-1, eps=1e-6
            )
            route_logits = w_write_raw.to(dtype=torch.float32).view(b, t_len, self.h_l1, self.n_booths)
            p_read_bias = p_bias_raw.to(dtype=torch.float32).view(b, t_len, self.h_l1, self.n_booths)
            z_erase = z_erase_raw.to(dtype=torch.float32).view(b, t_len, self.h_l1)

            mu_0_b = self.mu_0.unsqueeze(0).expand(b, -1, -1, -1).contiguous().to(dtype=torch.float32)
            L_0_b = self.L_raw_0.unsqueeze(0).expand(b, -1, -1, -1).contiguous().to(dtype=torch.float32)

            if self.generation == "K0":
                r_write = torch.softmax(route_logits, dim=-1)
                rho_decay = 0.05 + 0.949 * torch.sigmoid(z_erase)
                booth_ro, delta_ld, mahal_innov, mu_final, L_final = fused_sqrt_spd8_cholesky_l1(
                    v_obs,
                    r_write,
                    p_read_bias,
                    rho_decay,
                    valid_tok,
                    mu_0_b,
                    L_0_b,
                    apply_softplus_init=True,
                    prior_scale=0.5,
                    ckpt_stride=8,
                    debug_fp32=debug_fp32,
                )
            elif self.generation == "K4":
                booth_ro, delta_ld, mahal_innov, mu_final, L_final = genk4_fp32_adjoint_sparse_top2_k2(
                    v_obs,
                    route_logits,
                    z_erase,
                    p_read_bias,
                    valid_tok,
                    mu_0_b,
                    L_0_b,
                    apply_softplus_init=True,
                    lambda_min=self.lambda_min,
                    subblock_size=self.subblock_size,
                    debug_fp32=debug_fp32,
                )
            else:
                booth_ro, delta_ld, mahal_innov, mu_final, L_final = genk1_high_occupancy_sparse_top2_k2(
                    v_obs,
                    route_logits,
                    z_erase,
                    p_read_bias,
                    valid_tok,
                    mu_0_b,
                    L_0_b,
                    apply_softplus_init=True,
                    lambda_min=self.lambda_min,
                    subblock_size=self.subblock_size,
                    debug_fp32=debug_fp32,
                )

        ro_flat = booth_ro.reshape(b, t_len, self.ro_dim)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            h_mid = (hidden + self.out_proj(self.ln_ro(ro_flat))) * v_f
        h_out = self.ffn(h_mid, v_f, use_bf16=use_amp)
        return h_out.to(dtype=torch.float32), mu_final, L_final, booth_ro, delta_ld, mahal_innov


class GenK4FP32AdjointBlock(LoopKL1BlockV143):
    """Gen-K4 FP32-Adjoint L1+SwiGLU Block (GenK4FusedRMSNormQKV + GenK4FP32AdjointK2 + GenK4FP32AdjointSwiGLU)."""

    def __init__(
        self,
        d_model: int,
        h_l1: int,
        n_booths: int,
        d_ff: int,
        n_layers_total: int,
        *,
        subblock_size: int = 256,
        lambda_min: float = 1e-4,
        spd_dim: int = 8,
    ) -> None:
        super().__init__(
            d_model,
            h_l1,
            n_booths,
            d_ff,
            n_layers_total,
            generation="K4",
            subblock_size=subblock_size,
            lambda_min=lambda_min,
            spd_dim=spd_dim,
        )


class IMMPureLM_v1_43(nn.Module):
    """IMM v1.43 Loop K LM supporting Gen-K0 .. Gen-K4 across H_780M and smoke configs."""

    def __init__(
        self,
        cfg: dict[str, Any] | None = None,
        *,
        generation: str = "K3",
        vocab_size: int = VOCAB_SIZE_V140,
        chunk_size: int = 64,
        t_tile_ce: int = 512,
    ) -> None:
        super().__init__()
        tcfg = dict(H780M_CONFIG if cfg is None else cfg)
        self.generation = str(generation).upper()
        if self.generation not in VALID_GENERATIONS:
            raise ValueError(f"Unsupported generation: {generation}")
        self.cfg = tcfg
        self.d_model = int(tcfg["d_model"])
        self.n_layers = int(tcfg["n_layers"])
        self.l1_indices = set(int(i) for i in tcfg["l1_indices"])
        self.h_rot = int(tcfg["H_rot"])
        self.h_delta = int(tcfg["H_delta"])
        self.d_head = int(tcfg["d_head"])
        self.h_l1 = int(tcfg["H_L1"])
        self.n_booths = int(tcfg["n_booths"])
        self.spd_dim = 8
        self.d_ff = int(tcfg["d_ff"])
        self.r_birth = int(tcfg["r_birth"])
        self.subblock_size = int(tcfg.get("subblock_size", 256))
        self.vocab_size = int(vocab_size)
        self.chunk_size = int(chunk_size)
        self.t_tile_ce = int(t_tile_ce)
        self.lm_scale = 8.0 / math.sqrt(float(self.d_model))

        self.emb = nn.Embedding(self.vocab_size, self.d_model, padding_idx=PAD_ID)
        self.stem = CausalConvRing6StemV140(self.d_model)

        layers_list: list[nn.Module] = []
        for li in range(self.n_layers):
            if li in self.l1_indices:
                layers_list.append(
                    LoopKL1BlockV143(
                        self.d_model,
                        self.h_l1,
                        self.n_booths,
                        self.d_ff,
                        self.n_layers,
                        generation=self.generation,
                        subblock_size=self.subblock_size,
                    )
                )
            else:
                layers_list.append(
                    LoopKL0BlockV143(
                        self.d_model,
                        self.h_rot,
                        self.h_delta,
                        self.d_head,
                        self.d_ff,
                        self.n_layers,
                        generation=self.generation,
                        chunk_size=self.chunk_size,
                    )
                )
        self.layers = nn.ModuleList(layers_list)
        self.ln_f = nn.LayerNorm(self.d_model)
        self.birth_gate_proj = nn.Linear(2 * self.h_l1 + self.d_model, 2, bias=True)
        self.birth_head = BirthHeadV140(self.d_model, self.h_l1, self.r_birth, spd_dim=self.spd_dim)
        self.ce_loss_fn = FusedChunkedLinearCE(lm_scale=self.lm_scale, ignore_index=-100, t_tile=self.t_tile_ce)

        with torch.no_grad():
            nn.init.normal_(self.emb.weight, mean=0.0, std=0.08)
            self.emb.weight[PAD_ID].zero_()
            self.stem.post_init_stem()
            nn.init.normal_(self.birth_gate_proj.weight, mean=0.0, std=0.05 / math.sqrt(float(self.d_model)))
            self.birth_gate_proj.bias.fill_(-2.0)
            self.birth_head.post_init_birth(target_rms=0.08)

    def o1_state_bytes(self, batch_size: int = 1) -> int:
        b = int(batch_size)
        conv_bytes = b * self.d_model * 6 * 4
        h_last_bytes = b * self.d_model * 4
        h_pool_bytes = b * self.d_model * 4
        l0_count = self.n_layers - len(self.l1_indices)
        l1_count = len(self.l1_indices)
        l0_per_layer = b * (self.h_rot + self.h_delta) * self.d_head * self.d_head * 4
        tril_dim = self.spd_dim * (self.spd_dim + 1) // 2
        l1_per_layer = b * self.h_l1 * self.n_booths * (self.spd_dim + tril_dim) * 4
        return conv_bytes + h_last_bytes + h_pool_bytes + l0_count * l0_per_layer + l1_count * l1_per_layer

    def forward_lm(
        self,
        input_ids: torch.Tensor,
        targets: torch.Tensor | None = None,
        *,
        grad_ckpt_every: int = 1,
        lambda_mdl: float = 0.001,
        bf16_gemm: bool = True,
        debug_fp32: bool = False,
    ) -> dict[str, Any]:
        enforce_strict_fp32_v140()
        dev = input_ids.device
        eff_bf16 = bool(bf16_gemm and input_ids.is_cuda and (not debug_fp32))
        eff_ckpt_every = int(grad_ckpt_every)
        valid_tok = input_ids != PAD_ID

        emb_seq = self.emb(input_ids) * valid_tok.unsqueeze(-1).to(dtype=self.emb.weight.dtype)
        with torch.amp.autocast(dev.type, enabled=False):
            h, _ = self.stem.forward_with_state(emb_seq.to(dtype=torch.float32), valid_tok)

        last_ro: torch.Tensor | None = None
        last_dl: torch.Tensor | None = None
        last_mh: torch.Tensor | None = None

        for li, mod in enumerate(self.layers):
            do_ckpt = (eff_ckpt_every > 0) and ((li % eff_ckpt_every) == 0) and self.training and h.requires_grad
            if do_ckpt:
                def _ckpt_fn(h_in: torch.Tensor, layer_mod: nn.Module = mod) -> tuple[torch.Tensor, ...]:
                    return layer_mod(h_in, valid_tok, bf16_gemm=eff_bf16, debug_fp32=debug_fp32)

                out_t = cp.checkpoint(_ckpt_fn, h, use_reentrant=False)
                h = out_t[0]
                if len(out_t) > 3:
                    last_ro, last_dl, last_mh = out_t[3], out_t[4], out_t[5]
            else:
                out_t = mod(h, valid_tok, bf16_gemm=eff_bf16, debug_fp32=debug_fp32)
                h = out_t[0]
                if len(out_t) > 3:
                    last_ro, last_dl, last_mh = out_t[3], out_t[4], out_t[5]

        with torch.amp.autocast(dev.type, enabled=False):
            h_ln = self.ln_f(h.to(dtype=torch.float32))
            assert last_ro is not None and last_dl is not None and last_mh is not None
            _, _, _, g_birth, h_pool = _compute_birth_gates_and_pool(
                self.birth_gate_proj, 2, last_dl, last_mh, h_ln, valid_tok
            )
            v_sum = valid_tok.to(dtype=torch.float32).sum() + 1e-6
            mdl_loss = float(lambda_mdl) * g_birth.sum() / v_sum

            ce_loss: torch.Tensor | None = None
            if targets is not None:
                ce_mask = targets != PAD_ID
                ce_loss = self.ce_loss_fn(
                    h_ln,
                    self.emb.weight,
                    targets,
                    ce_mask=ce_mask,
                    use_bf16=eff_bf16,
                )

        return {
            "h_ln": h_ln,
            "h_pool": h_pool,
            "ce_loss": ce_loss,
            "mdl_loss": mdl_loss,
            "total_loss": (ce_loss + mdl_loss) if ce_loss is not None else mdl_loss,
        }


# ==============================================================================
# 5. Strict Structural Governance: Preflight Math & AST-Diff Gate
# ==============================================================================


_GEN_K0_BASELINE_REF = """
def gen_k0_baseline_kernel_ref(v_obs, r_write, rho_decay, valid_tok, mu_init, L_init, x, rms_w, w_in, w_gate, w_up, w_down):
    # Gen-K0: standard v1.40 dense K2 + sequential RMSNorm -> Linear + unfused SwiGLU
    x_norm = x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * rms_w
    qkv = F.linear(x_norm, w_in)
    g_ff = F.linear(x_norm, w_gate)
    u_ff = F.linear(x_norm, w_up)
    mlp = F.linear(F.silu(g_ff) * u_ff, w_down)
    mu_cur = mu_init
    L_cur = L_init
    for t in range(v_obs.shape[1]):
        err = v_obs[:, t].unsqueeze(2) - mu_cur
        mu_cur = mu_cur + r_write[:, t].unsqueeze(-1) * err
    return qkv, mlp, mu_cur, L_cur
"""


def _extract_obj_source(obj: Any) -> str:
    target = obj.fn if hasattr(obj, "fn") else obj
    return textwrap.dedent(inspect.getsource(target))


def get_generation_kernel_source(gen: str) -> str:
    """Return canonical AST-inspectable kernel source for Gen-K0..K4."""
    g = str(gen).upper()
    if g == "K0":
        return textwrap.dedent(_GEN_K0_BASELINE_REF)
    if g == "K1":
        parts = [_genk1_subblock_summary_kernel, _genk1_prefix_scan_fwd_kernel, _genk1_subblock_readout_fwd_kernel] if _HAS_TRITON else [_GenK1PyTorchChunkedFn]
        return "\n".join(_extract_obj_source(p) for p in parts)
    if g == "K2":
        parts = [_genk2_fused_rmsnorm_gemm_fwd_kernel, _genk2_k1_tc_rot_fwd_kernel, _genk2_k1_tc_delta_fwd_kernel] if _HAS_TRITON else [_GenK2FusedRMSNormQKVFn, genk2_k1_tc_forward_only]
        return "\n".join(_extract_obj_source(p) for p in parts)
    if g == "K3":
        parts = [_genk3_fused_rmsnorm_swiglu_act_fwd_kernel, _genk3_swiglu_act_bwd_kernel, _GenK3FusedTritonSwiGLUFn] if _HAS_TRITON else [_GenK3FusedTritonSwiGLUFn, FusedTritonSwiGLU]
        return "\n".join(_extract_obj_source(p) for p in parts)
    if g == "K4":
        parts = (
            [
                _genk4_fused_rmsnorm_swiglu_act_fwd_kernel,
                _genk4_swiglu_down_fwd_kernel,
                _genk4_swiglu_act_bwd_fp32_kernel,
                _genk4_rmsnorm_vjp_bwd_kernel,
                _genk4_subblock_summary_kernel,
                _genk4_prefix_scan_fwd_kernel,
                _genk4_subblock_readout_fwd_kernel,
                _genk4_subblock_bwd_kernel,
                _genk4_prefix_scan_bwd_kernel,
                _GenK4FP32AdjointSwiGLUFn,
                _GenK4FP32AdjointK2Fn,
            ]
            if _HAS_TRITON
            else [_GenK4FP32AdjointSwiGLUFn, _GenK4PyTorchChunkedFn, GenK4FP32AdjointSwiGLU, GenK4FP32AdjointK2]
        )
        return "\n".join(_extract_obj_source(p) for p in parts)
    raise ValueError(f"Unknown generation: {gen}")


def verify_generation_ast_diff(candidate_gen: str, baseline_gen: str = "K0") -> dict[str, Any]:
    """Run AST-Diff structural gate before any GPU execution."""
    base_src = get_generation_kernel_source(baseline_gen)
    cand_src = get_generation_kernel_source(candidate_gen)
    res = verify_structural_ast_diff(base_src, cand_src)
    res["baseline_gen"] = str(baseline_gen).upper()
    res["candidate_gen"] = str(candidate_gen).upper()
    return res


def build_preflight_math_gen_k(
    gen: str,
    *,
    batch_size: int = 2,
    seq_len: int = 2048,
    vocab_size: int = VOCAB_SIZE_V140,
    subblock_size: int = 256,
    t_tile_ce: int = 512,
) -> dict[str, Any]:
    """Build machine-checked roofline, CTA wave occupancy, VRAM <= 9800 MiB & stability bounds."""
    g = str(gen).upper()
    if g not in VALID_GENERATIONS:
        raise ValueError(f"Unknown generation: {gen}")

    cfg = H780M_CONFIG
    d_model = int(cfg["d_model"])
    n_layers = int(cfg["n_layers"])
    n_l1 = len(cfg["l1_indices"])
    n_l0 = n_layers - n_l1
    h_rot = int(cfg["H_rot"])
    h_delta = int(cfg["H_delta"])
    d_head = int(cfg["d_head"])
    h_l1 = int(cfg["H_L1"])
    n_booths = int(cfg["n_booths"])
    d_ff = int(cfg["d_ff"])

    p_counts = _estimate_tier_param_counts(cfg, vocab_size=vocab_size)
    n_params_total = p_counts["total"]
    n_tokens_micro = int(batch_size) * int(seq_len)
    n_subblocks = _max_int(1, (int(seq_len) + int(subblock_size) - 1) // int(subblock_size))

    # CTA counts and wave occupancy vs 48-SM RTX 5070 and 28-SM RTX 3060
    if g == "K0":
        cta_count = int(batch_size) * h_l1 * n_booths
        k2_hbm_per_head_tok = float(n_booths * 2 * (8 + 36) * 4)
        l0_extra_hbm_per_tok = float(n_l0 * (4.0 * d_model))
        ffn_extra_hbm_per_tok = float(n_layers * (2.0 * 2.0 * d_ff * 2.0))
        mutation_summary = "Baseline v1.40 dense K2 (B*H_l1*N_booths CTAs) + FusedChunkedLinearCE (T_tile=512)."
    elif g == "K1":
        cta_count = int(batch_size) * h_l1 * n_subblocks
        k2_hbm_per_head_tok = float(2 * 2 * (8 + 36) * 4)
        l0_extra_hbm_per_tok = float(n_l0 * (4.0 * d_model))
        ffn_extra_hbm_per_tok = float(n_layers * (2.0 * 2.0 * d_ff * 2.0))
        mutation_summary = (
            f"Gen-K1 High-Occupancy Sparse Top-2 K2: ({batch_size}*{h_l1}, {n_subblocks})={cta_count} CTAs "
            f"(5.33x on 48-SM 5070, 9.14x on 28-SM 3060) with O({n_subblocks}) prefix scan and 0 dormant writes."
        )
    elif g == "K2":
        cta_count = int(batch_size) * h_l1 * n_subblocks
        k2_hbm_per_head_tok = float(2 * 2 * (8 + 36) * 4)
        l0_extra_hbm_per_tok = 0.0
        ffn_extra_hbm_per_tok = float(n_layers * (2.0 * 2.0 * d_ff * 2.0))
        mutation_summary = (
            "Gen-K2 Fused RMSNorm+QKV_Gate Megakernel (0 [M,D] HBM round-trips) + "
            "BF16 Tensor-Core K1 4x16 Block-WY transport (d_head=64)."
        )
    elif g == "K3":
        cta_count = int(batch_size) * h_l1 * n_subblocks
        k2_hbm_per_head_tok = float(2 * 2 * (8 + 36) * 4)
        l0_extra_hbm_per_tok = 0.0
        ffn_extra_hbm_per_tok = float(n_layers * (d_ff * 2.0))
        mutation_summary = (
            "Gen-K3 FusedTritonSwiGLU: single-pass RMSNorm+Gate+Up+SiLU*Up eliminating [B,T,2*d_ff] "
            "HBM intermediate write/read with T_tile=512 recomputation-lite backward."
        )
    else:  # K4
        cta_count = int(batch_size) * h_l1 * n_subblocks
        k2_hbm_per_head_tok = float(2 * 2 * (8 + 36) * 4)
        l0_extra_hbm_per_tok = 0.0
        ffn_extra_hbm_per_tok = float(n_layers * (d_ff * 2.0))
        mutation_summary = (
            "Gen-K4 FP32-Adjoint High-Occupancy Suite: BF16 TC forward + exact FP32 backward tile "
            "recomputation & RMSNorm VJP cross-terms (GenK4FP32AdjointSwiGLU), 256-CTA Sparse Top-2 K2 "
            "with scale-adaptive 1e-6*tr(A) SPD floor + L L^T resync (GenK4FP32AdjointK2), and grad_ckpt_every=2."
        )

    wave_5070 = _round_f(float(cta_count) / float(RTX_5070_SMS), 4)
    wave_3060 = _round_f(float(cta_count) / float(RTX_3060_SMS), 4)

    weight_hbm_per_tok = (n_params_total * 6.0) / float(n_tokens_micro)
    ce_hbm_per_tok = (
        2.0 * d_model
        + 4.0 * d_model
        + (2.0 * vocab_size * d_model + 4.0 * vocab_size * d_model) / float(n_tokens_micro)
        + 12.0
    )
    l0_act_per_tok = n_l0 * (
        l0_extra_hbm_per_tok + 3.0 * (h_rot + h_delta) * d_head * 2.0 + 2.0 * (h_rot + h_delta) * d_head * 4.0
    )
    l1_act_per_tok = n_l1 * (h_l1 * k2_hbm_per_head_tok * 2.0 + h_l1 * 16.0 * 8.0)
    hbm_bytes_per_token = _round_f(
        weight_hbm_per_tok + l0_act_per_tok + l1_act_per_tok + ffn_extra_hbm_per_tok + ce_hbm_per_tok,
        4,
    )

    ce_flops_per_tok = 6.0 * d_model * vocab_size
    k1_flops_per_tok = n_l0 * (h_rot + h_delta) * (6.0 * 64.0 * d_head + 8.0 * d_head * d_head)
    k2_flops_per_tok = n_l1 * h_l1 * (2 if g != "K0" else n_booths) * (8.0 * 8.0 * 8.0 * 2.0)
    flops_per_token = _round_f(6.0 * float(p_counts["non_emb"]) + ce_flops_per_tok + k1_flops_per_tok + k2_flops_per_tok, 2)
    ai_flops_per_byte = _round_f(flops_per_token / hbm_bytes_per_token, 4)

    # VRAM budget with Int8AdamW on RTX 5070 (12 GiB, target <= 9,800 MiB)
    ckpt_every = 2 if g == "K4" else 1
    weights_mib = _round_f((n_params_total * 4.0) / float(1024**2), 2)
    grads_mib = _round_f((n_params_total * 4.0) / float(1024**2), 2)
    int8_opt_mib = _round_f((n_params_total * (2.0 + 8.0 / 256.0)) / float(1024**2), 2)
    ckpt_boundaries_mib = _round_f((n_layers * batch_size * seq_len * d_model * 4.0) / float(1024**2), 2)
    single_layer_ws_mib = _round_f(
        (batch_size * seq_len * (4.0 * d_model + (d_ff * 2.0 if g in ("K3", "K4") else 3.0 * d_ff * 2.0)))
        / float(1024**2),
        2,
    )
    # With grad_ckpt_every=2, 8 odd layers retain minimal input+state checkpoints (zero [B,T,2*d_ff], zero L_aft_hist)
    odd_layer_saved_mib = (
        _round_f(
            (
                5.0 * (batch_size * seq_len * (2.0 * d_model * 4.0 + 6.0 * (h_rot + h_delta) * d_head * 2.0))
                + 3.0 * (batch_size * seq_len * (2.0 * d_model * 4.0 + h_l1 * 2.0 * 64.0 * 4.0))
            )
            / float(1024**2),
            2,
        )
        if g == "K4"
        else 0.0
    )
    fused_ce_tile_mib = _round_f((t_tile_ce * vocab_size * 4.0) / float(1024**2), 2)
    total_vram_mib = _round_f(
        weights_mib
        + grads_mib
        + int8_opt_mib
        + ckpt_boundaries_mib
        + single_layer_ws_mib
        + odd_layer_saved_mib
        + fused_ce_tile_mib,
        2,
    )

    vram_dict: dict[str, Any] = {
        "tier": "H_780M",
        "batch_size": int(batch_size),
        "seq_len": int(seq_len),
        "grad_ckpt_every": ckpt_every,
        "weights_mib": weights_mib,
        "grads_mib": grads_mib,
        "int8_opt_mib": int8_opt_mib,
        "ckpt_boundaries_mib": ckpt_boundaries_mib,
        "single_layer_ws_mib": single_layer_ws_mib,
        "fused_ce_tile_mib": fused_ce_tile_mib,
        "total_vram_mib": total_vram_mib,
        "max_budget_mib": H780M_MAX_VRAM_MIB,
        "under_9800_mib": total_vram_mib <= H780M_MAX_VRAM_MIB,
    }
    if g == "K4":
        vram_dict["odd_layer_saved_mib"] = odd_layer_saved_mib

    payload: dict[str, Any] = {
        "track_id": f"LoopK-Gen-{g}",
        "generation": g,
        "version": V143_VERSION,
        "timestamp_utc": _utc_now_iso(),
        "model_tier": "H_780M",
        "total_params": n_params_total,
        "non_emb_params": p_counts["non_emb"],
        "roofline": {
            "hbm_bytes_per_token": hbm_bytes_per_token,
            "flops_per_token": flops_per_token,
            "arithmetic_intensity_flops_per_byte": ai_flops_per_byte,
            "rtx_5070_bw_gb_s": RTX_5070_HBM_GB_S,
            "rtx_3060_bw_gb_s": RTX_3060_HBM_GB_S,
            "rtx_5070_sms": RTX_5070_SMS,
            "rtx_3060_sms": RTX_3060_SMS,
            "cta_count": cta_count,
            "cta_vs_48_sms": f"{cta_count}/{RTX_5070_SMS} ({wave_5070}x waves)",
            "cta_vs_28_sms": f"{cta_count}/{RTX_3060_SMS} ({wave_3060}x waves)",
            "wave_occupancy_5070": wave_5070,
            "wave_occupancy_3060": wave_3060,
            "subblocks": n_subblocks,
            "subblock_size": int(subblock_size),
        },
        "vram_budget_mib": vram_dict,
        "stability_bounds": {
            "tau_reset_max": 1.0,
            "jacobian_spectral_norm_max": 1.0,
            "pd_cholesky_floor": 1e-4,
            "dormant_booth_drift_max": 0.0,
        },
        "closed_form_derivations": {
            "architecture_mutation": mutation_summary,
            "sparse_top2_homomorphism": (
                "mu_t = a_mu * mu_start + b_mu; A_t = gam_sub * A_start + M0_sub "
                "- (v1_sub mu_start^T + mu_start v1_sub^T) + s2_sub * mu_start mu_start^T; "
                "exact across N_subblocks=8 with Lambda_min=1e-4 PD floor, 1e-6*tr(A) scale-adaptive "
                "floor + L L^T resync, and 0.0 dormant drift."
            ),
            "wy_block_triangular": (
                "(I + M_strict) = L_diag_16 (I + K_off) where K_off^4 == 0 => "
                "(I + K_off)^-1 = (I - K_off)(I + K_off^2) via 2 BF16 Tensor-Core tl.dot squarings."
            ),
            "rmsnorm_vjp_adjoint": (
                "x_hat = x_fp32 * rstd; d_x_hat = dx_norm * w_rms; "
                "dx = rstd * (d_x_hat - (x_hat / D) * sum(d_x_hat * x_hat)) accumulated in FP32."
            ),
        },
        "signed_by_model": SIGNED_BY_MODEL,
    }
    return payload


def build_preflight_math_gen_k4(
    *,
    batch_size: int = 2,
    seq_len: int = 2048,
    vocab_size: int = VOCAB_SIZE_V140,
    subblock_size: int = 256,
    t_tile_ce: int = 512,
) -> dict[str, Any]:
    """Build machine-checked preflight math for Gen-K4 (FP32-Adjoint + grad_ckpt_every=2)."""
    return build_preflight_math_gen_k(
        "K4",
        batch_size=batch_size,
        seq_len=seq_len,
        vocab_size=vocab_size,
        subblock_size=subblock_size,
        t_tile_ce=t_tile_ce,
    )


def write_preflight_math_gen_k(
    gen: str,
    output_dir: Path = DEFAULT_CAMPAIGN_DIR,
) -> tuple[Path, dict[str, Any]]:
    g = str(gen).upper()
    payload = build_preflight_math_gen_k(g)
    val = validate_preflight_math_v143(payload)
    if not val["valid"]:
        raise RuntimeError(f"preflight_math_gen_{g.lower()} validation failed: {val['errors']}")
    if not payload["vram_budget_mib"]["under_9800_mib"]:
        raise RuntimeError(f"preflight_math_gen_{g.lower()} exceeds 9800 MiB VRAM budget")
    out_path = Path(output_dir) / f"preflight_math_gen_{g.lower()}.json"
    _atomic_write_json(out_path, payload)
    return out_path, payload


# ==============================================================================
# 6. Profiler Hotspot Extractor + G-LoopK Parity/Soak/Bench/Promotion Harness
# ==============================================================================


def profile_h780m_hotspots(
    *,
    device: str = "cuda:0",
    generation: str = "K2",
    cfg: dict[str, Any] | None = None,
    seq_len: int = 512,
    batch_size: int = 1,
    top_k: int = 12,
    output_dir: Path = DEFAULT_CAMPAIGN_DIR,
) -> dict[str, Any]:
    """Run torch.profiler.profile(activities=[CPU, CUDA]) on H_780M and extract top CUDA kernel hotspots."""
    from torch.profiler import ProfilerActivity, profile

    dev = torch.device(device)
    if dev.type != "cuda" or (not torch.cuda.is_available()):
        raise RuntimeError("profile_h780m_hotspots requires a CUDA device")
    _init_cuda_peak_stats(dev)
    _configure_determinism(143)

    tcfg = H780M_CONFIG if cfg is None else cfg
    model = IMMPureLM_v1_43(cfg=tcfg, generation=generation).to(dev)
    opt = BlockwiseInt8AdamW([p for p in model.parameters() if p.requires_grad], lr=float(tcfg["lr_base"]))
    model.train()

    g = torch.Generator(device="cpu").manual_seed(143)
    x = torch.randint(12, VOCAB_SIZE_V140, (int(batch_size), int(seq_len)), generator=g, dtype=torch.long).to(dev)
    y = torch.roll(x, shifts=-1, dims=1)
    y[:, -1] = EOS_ID

    # Warmup
    opt.zero_grad(set_to_none=True)
    out = model.forward_lm(x, targets=y, grad_ckpt_every=1, bf16_gemm=True)
    out["total_loss"].backward()
    opt.step()
    torch.cuda.synchronize(dev)

    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=False) as prof:
        opt.zero_grad(set_to_none=True)
        out = model.forward_lm(x, targets=y, grad_ckpt_every=1, bf16_gemm=True)
        out["total_loss"].backward()
        opt.step()
        torch.cuda.synchronize(dev)

    events = prof.key_averages()
    rows: list[dict[str, Any]] = []
    total_dev_us = 0.0
    for ev in events:
        t_us = float(getattr(ev, "self_device_time_total", getattr(ev, "self_cuda_time_total", 0.0)))
        if t_us > 0.0:
            total_dev_us += t_us
            rows.append(
                {
                    "name": str(ev.key),
                    "cuda_time_ms": _round_f(t_us / 1000.0, 4),
                    "calls": int(ev.count),
                }
            )
    rows.sort(key=lambda r: r["cuda_time_ms"], reverse=True)
    denom_ms = _round_f(total_dev_us / 1000.0, 4)
    for r in rows:
        r["pct_total"] = _round_f(100.0 * r["cuda_time_ms"] / denom_ms if denom_ms > 0.0 else 0.0, 2)

    peak_mib = _round_f(float(torch.cuda.max_memory_allocated(dev)) / float(1024**2), 2)
    del model, opt, x, y
    torch.cuda.empty_cache()

    report = {
        "generation": str(generation).upper(),
        "gpu_name": torch.cuda.get_device_name(dev),
        "total_cuda_kernel_ms": denom_ms,
        "peak_vram_mib": peak_mib,
        "top_hotspots": rows[: int(top_k)],
        "timestamp_utc": _utc_now_iso(),
        "signed_by_model": SIGNED_BY_MODEL,
    }
    _atomic_write_json(Path(output_dir) / "h780m_profiler_hotspots.json", report)
    return report


def _run_gen_k1_parity_and_soak(
    dev: torch.device,
    *,
    soak_steps: int = 1000,
    t_len: int = 256,
    subblock_size: int = 64,
    use_bf16_check: bool = True,
) -> dict[str, Any]:
    """Run Gen-K1 forward/backward parity, dormant-booth 0.0 drift, and 1000-step high-norm soak."""
    b, h_l1, n_booths = 2, 4, 8
    g_cpu = torch.Generator(device="cpu").manual_seed(101)
    v_obs = F.normalize(torch.randn((b, t_len, h_l1, 8), generator=g_cpu), dim=-1).to(dev)
    route_logits = torch.randn((b, t_len, h_l1, n_booths), generator=g_cpu).to(dev)
    # Force booths 6 & 7 permanently dormant across all tokens to verify exact 0.0 drift
    route_logits[..., 6:] = -1e4
    z_erase = (torch.randn((b, t_len, h_l1), generator=g_cpu) - 1.0).to(dev)
    p_bias = (torch.randn((b, t_len, h_l1, n_booths), generator=g_cpu) * 0.1).to(dev)
    valid_tok = torch.ones((b, t_len), dtype=torch.bool, device=dev)
    valid_tok[1, -7:] = False
    mu_init = (torch.randn((b, h_l1, n_booths, 8), generator=g_cpu) * 0.1).to(dev)
    L_init = torch.zeros((b, h_l1, n_booths, 36), device=dev, dtype=torch.float32)
    L_init[..., :8] = 0.54132485

    v_cand = v_obs.clone().requires_grad_(True)
    z_cand = z_erase.clone().requires_grad_(True)
    pb_cand = p_bias.clone().requires_grad_(True)
    mu_cand = mu_init.clone().requires_grad_(True)
    L_cand = L_init.clone().requires_grad_(True)

    ro_k1, dl_k1, mh_k1, mu_k1, L_k1 = genk1_high_occupancy_sparse_top2_k2(
        v_cand,
        route_logits,
        z_cand,
        pb_cand,
        valid_tok,
        mu_cand,
        L_cand,
        apply_softplus_init=True,
        lambda_min=1e-4,
        subblock_size=subblock_size,
    )

    v_ref = v_obs.clone().requires_grad_(True)
    z_ref = z_erase.clone().requires_grad_(True)
    pb_ref = p_bias.clone().requires_grad_(True)
    mu_ref_i = mu_init.clone().requires_grad_(True)
    L_ref_i = L_init.clone().requires_grad_(True)

    ro_ref, dl_ref, mh_ref, mu_ref, L_ref = sparse_top2_lazy_clock_k2_dense_ref(
        v_ref,
        route_logits,
        z_ref,
        pb_ref,
        valid_tok,
        mu_ref_i,
        L_ref_i,
        apply_softplus_init=True,
        lambda_min=1e-4,
    )

    fwd_err = _max_int(0, 0)
    fwd_max_err = float(
        torch.stack(
            [
                (ro_k1 - ro_ref).abs().max(),
                (dl_k1 - dl_ref).abs().max(),
                (mh_k1 - mh_ref).abs().max(),
                (mu_k1 - mu_ref).abs().max(),
                (L_k1 - L_ref).abs().max(),
            ]
        )
        .max()
        .item()
    )
    del fwd_err

    w_ro = torch.randn_like(ro_ref)
    w_dl = torch.randn_like(dl_ref)
    w_mh = torch.randn_like(mh_ref)
    w_mu = torch.randn_like(mu_ref)
    w_L = torch.randn_like(L_ref)

    loss_k1 = (ro_k1 * w_ro).sum() + (dl_k1 * w_dl).sum() + (mh_k1 * w_mh).sum() + (mu_k1 * w_mu).sum() + (L_k1 * w_L).sum()
    loss_ref = (ro_ref * w_ro).sum() + (dl_ref * w_dl).sum() + (mh_ref * w_mh).sum() + (mu_ref * w_mu).sum() + (L_ref * w_L).sum()
    g_k1 = torch.autograd.grad(loss_k1, (v_cand, z_cand, pb_cand, mu_cand, L_cand))
    g_ref = torch.autograd.grad(loss_ref, (v_ref, z_ref, pb_ref, mu_ref_i, L_ref_i))
    bwd_max_err = float(torch.stack([(a - c).abs().max() for a, c in zip(g_k1, g_ref)]).max().item())

    # Dormant-booth exact 0.0 drift check
    with torch.no_grad():
        L0_packed = pack_tril8(unpack_tril8(L_init, apply_softplus_diag=True))
        dormant_mu_drift = float((mu_k1[:, :, 6:, :] - mu_init[:, :, 6:, :]).abs().max().item())
        dormant_L_drift = float((L_k1[:, :, 6:, :] - L0_packed[:, :, 6:, :]).abs().max().item())

    # 1,000-step adversarial high-norm soak
    nan_count = 0
    inf_count = 0
    chol_faults = 0
    mu_soak = torch.zeros((1, 2, 8, 8), device=dev, dtype=torch.float32)
    L_soak = torch.zeros((1, 2, 8, 36), device=dev, dtype=torch.float32)
    L_soak[..., :8] = 0.54132485
    val_soak = torch.ones((1, 16), dtype=torch.bool, device=dev)
    for step in range(int(soak_steps)):
        v_s = torch.randn((1, 16, 2, 8), device=dev, dtype=torch.float32) * 5.0
        if step % 25 == 0:
            v_s[:, 0] = v_s[:, 0] * 10.0
        rl_s = torch.randn((1, 16, 2, 8), device=dev, dtype=torch.float32) * 5.0
        ze_s = torch.randn((1, 16, 2), device=dev, dtype=torch.float32) * 5.0
        with torch.no_grad():
            ro_s, dl_s, mh_s, mu_next, L_next = genk1_high_occupancy_sparse_top2_k2(
                v_s,
                rl_s,
                ze_s,
                None,
                val_soak,
                mu_soak,
                L_soak,
                apply_softplus_init=(step == 0),
                lambda_min=1e-4,
                subblock_size=8,
            )
            if not (
                bool(torch.isfinite(ro_s).all())
                and bool(torch.isfinite(dl_s).all())
                and bool(torch.isfinite(mh_s).all())
                and bool(torch.isfinite(mu_next).all())
                and bool(torch.isfinite(L_next).all())
            ):
                nan_count += 1
                inf_count += 1
            if bool((L_next[..., :8] <= 0.0).any()):
                chol_faults += 1
            mu_soak = mu_next
            L_soak = L_next

    bf16_tol = 1.5e-3
    fp32_tol = 1e-4
    use_bf16_tol = bool(dev.type == "cuda" and use_bf16_check)
    tol = bf16_tol if use_bf16_tol else fp32_tol
    parity_ok = (fwd_max_err <= tol) and (bwd_max_err <= tol) and (dormant_mu_drift == 0.0) and (dormant_L_drift == 0.0)
    soak_ok = (nan_count == 0) and (inf_count == 0) and (chol_faults == 0)
    return {
        "generation": "K1",
        "fwd_max_abs_err": _round_f(fwd_max_err, 8),
        "bwd_max_abs_err": _round_f(bwd_max_err, 8),
        "bf16_tol": bf16_tol,
        "fp32_tol": fp32_tol,
        "use_bf16_tol": use_bf16_tol,
        "parity_tol_used": tol,
        "dormant_mu_drift": dormant_mu_drift,
        "dormant_L_drift": dormant_L_drift,
        "soak_steps": int(soak_steps),
        "nan_count": nan_count,
        "inf_count": inf_count,
        "chol_faults": chol_faults,
        "parity_ok": bool(parity_ok),
        "soak_ok": bool(soak_ok),
    }


def _run_gen_k2_parity_and_soak(
    dev: torch.device,
    *,
    soak_steps: int = 1000,
    d_model: int = 256,
    use_bf16_check: bool = True,
) -> dict[str, Any]:
    """Run Gen-K2 Fused RMSNorm+QKV + BF16 TC K1 parity & 1000-step high-norm soak."""
    b, t_len = 2, 64
    splits = (64, 64, 64, 64)
    total_out = sum(splits)
    use_bf16 = bool(dev.type == "cuda" and use_bf16_check)

    g_cpu = torch.Generator(device="cpu").manual_seed(202)
    x = torch.randn((b, t_len, d_model), generator=g_cpu, dtype=torch.float32).to(dev)
    rms_w = (torch.ones((d_model,), dtype=torch.float32) + 0.1 * torch.randn((d_model,), generator=g_cpu)).to(dev)
    w_proj = (torch.randn((total_out, d_model), generator=g_cpu, dtype=torch.float32) * 0.05).to(dev)
    bias = (torch.randn((total_out,), generator=g_cpu, dtype=torch.float32) * 0.01).to(dev)
    valid_tok = torch.ones((b, t_len), dtype=torch.bool, device=dev)
    valid_tok[1, -4:] = False

    mega = GenK2FusedRMSNormQKV(d_model, splits, bias=True).to(dev)
    with torch.no_grad():
        mega.rms_weight.copy_(rms_w)
        mega.w_qkv_gate.copy_(w_proj)
        assert mega.bias is not None
        mega.bias.copy_(bias)

    x_c = x.clone().requires_grad_(True)
    views_cand = mega(x_c, valid_mask=valid_tok, use_bf16=use_bf16)
    out_cand = torch.cat(views_cand, dim=-1)

    x_r = x.clone().requires_grad_(True)
    rms_r = rms_w.clone().requires_grad_(True)
    wp_r = w_proj.clone().requires_grad_(True)
    b_r = bias.clone().requires_grad_(True)
    _, views_ref = fused_rmsnorm_linear_split(
        x_r, rms_r, wp_r, splits, bias=b_r, valid_mask=valid_tok, eps=1e-6, use_bf16=use_bf16
    )
    out_ref = torch.cat(views_ref, dim=-1)
    fwd_err_qkv = float((out_cand - out_ref.to(dtype=torch.float32)).abs().max().item())

    w_out = torch.randn_like(out_cand)
    g_cand = torch.autograd.grad((out_cand * w_out).sum(), (x_c, mega.rms_weight, mega.w_qkv_gate, mega.bias))
    g_ref = torch.autograd.grad((out_ref.to(dtype=torch.float32) * w_out).sum(), (x_r, rms_r, wp_r, b_r))
    bwd_err_qkv = float(torch.stack([(a - c).abs().max() for a, c in zip(g_cand, g_ref)]).max().item())

    # K1 parity check (d_head=64 on CUDA / d_head=32 on CPU)
    d_head_k1 = 64 if dev.type == "cuda" else 32
    hr, hd = 2, 2
    q_r = F.normalize(torch.randn((b, 64, hr, d_head_k1), device=dev), dim=-1).requires_grad_(True)
    k_r = F.normalize(torch.randn((b, 64, hr, d_head_k1), device=dev), dim=-1).requires_grad_(True)
    v_r = (torch.randn((b, 64, hr, d_head_k1), device=dev) * 0.5).requires_grad_(True)
    g_r = torch.randn((b, 64, hr), device=dev).requires_grad_(True)
    b_ro = torch.randn((b, 64, hr), device=dev).requires_grad_(True)
    q_d = F.normalize(torch.randn((b, 64, hd, d_head_k1), device=dev), dim=-1).requires_grad_(True)
    k_d = F.normalize(torch.randn((b, 64, hd, d_head_k1), device=dev), dim=-1).requires_grad_(True)
    v_d = (torch.randn((b, 64, hd, d_head_k1), device=dev) * 0.5).requires_grad_(True)
    a_d = torch.randn((b, 64, hd), device=dev).requires_grad_(True)
    b_d = torch.randn((b, 64, hd), device=dev).requires_grad_(True)
    th = torch.linspace(0.01, 0.2, d_head_k1 // 2, device=dev).unsqueeze(0).expand(hr, -1).contiguous()
    sr0 = torch.zeros((b, hr, d_head_k1, d_head_k1), device=dev)
    sd0 = torch.zeros((b, hd, d_head_k1, d_head_k1), device=dev)

    with torch.no_grad():
        yr_ref, yd_ref, sr_ref, sd_ref = fused_chunk_l0_wy_delta(
            q_r, k_r, v_r, g_r, b_ro, q_d, k_d, v_d, a_d, b_d, th, valid_tok, sr0, sd0, bf16=use_bf16, debug_fp32=(not use_bf16)
        )
        yr_k2, yd_k2, sr_k2, sd_k2 = genk2_bf16_tc_l0_wy_delta(
            q_r, k_r, v_r, g_r, b_ro, q_d, k_d, v_d, a_d, b_d, th, valid_tok, sr0, sd0, bf16=use_bf16, debug_fp32=(not use_bf16)
        )
    k1_fwd_err = float(
        torch.stack(
            [
                (yr_k2 - yr_ref).abs().max(),
                (yd_k2 - yd_ref).abs().max(),
                (sr_k2 - sr_ref).abs().max(),
                (sd_k2 - sd_ref).abs().max(),
            ]
        )
        .max()
        .item()
    )

    # 1,000-step adversarial high-norm soak
    nan_count = 0
    inf_count = 0
    for step in range(int(soak_steps)):
        x_s = torch.randn((2, 32, d_model), device=dev, dtype=torch.float32) * 5.0
        if step % 25 == 0:
            x_s[:, 0] = x_s[:, 0] * 10.0
        with torch.no_grad():
            vs = mega(x_s, use_bf16=use_bf16)
            if not all(bool(torch.isfinite(v).all()) for v in vs):
                nan_count += 1
                inf_count += 1

    bf16_tol = 1.5e-3
    fp32_tol = 1e-4
    use_bf16_tol = bool(dev.type == "cuda" and use_bf16_check)
    tol = bf16_tol if use_bf16_tol else fp32_tol
    fwd_max_err = fwd_err_qkv if fwd_err_qkv >= k1_fwd_err else k1_fwd_err
    parity_ok = (fwd_max_err <= tol) and (bwd_err_qkv <= tol)
    soak_ok = (nan_count == 0) and (inf_count == 0)
    return {
        "generation": "K2",
        "fwd_max_abs_err": _round_f(fwd_max_err, 8),
        "bwd_max_abs_err": _round_f(bwd_err_qkv, 8),
        "bf16_tol": bf16_tol,
        "fp32_tol": fp32_tol,
        "use_bf16_tol": use_bf16_tol,
        "parity_tol_used": tol,
        "k1_fwd_max_abs_err": _round_f(k1_fwd_err, 8),
        "soak_steps": int(soak_steps),
        "nan_count": nan_count,
        "inf_count": inf_count,
        "chol_faults": 0,
        "parity_ok": bool(parity_ok),
        "soak_ok": bool(soak_ok),
    }


def _run_gen_k3_parity_and_soak(
    dev: torch.device,
    *,
    soak_steps: int = 1000,
    d_model: int = 256,
    d_ff: int = 512,
    use_bf16_check: bool = True,
) -> dict[str, Any]:
    """Run Gen-K3 FusedTritonSwiGLU forward/backward parity & 1000-step high-norm soak."""
    b, t_len = 2, 64
    use_bf16 = bool(dev.type == "cuda" and use_bf16_check)
    g_cpu = torch.Generator(device="cpu").manual_seed(303)
    h_mid = (torch.randn((b, t_len, d_model), generator=g_cpu, dtype=torch.float32) * 0.5).to(dev)
    v_f = torch.ones((b, t_len, 1), device=dev, dtype=torch.float32)
    v_f[1, -4:, :] = 0.0

    fused_mlp = FusedTritonSwiGLU(d_model, d_ff, t_tile=32).to(dev)
    ref_mlp = StandardSwiGLUFFN(d_model, d_ff).to(dev)
    with torch.no_grad():
        ref_mlp.rms_weight.copy_(fused_mlp.rms_weight)
        ref_mlp.w_gate.copy_(fused_mlp.w_gate)
        ref_mlp.w_up.copy_(fused_mlp.w_up)
        ref_mlp.w_down.copy_(fused_mlp.w_down)

    h_c = h_mid.clone().requires_grad_(True)
    h_r = h_mid.clone().requires_grad_(True)
    out_c = fused_mlp(h_c, v_f, use_bf16=use_bf16)
    out_r = ref_mlp(h_r, v_f, use_bf16=use_bf16)
    fwd_err = float((out_c - out_r).abs().max().item())

    w_out = torch.randn_like(out_c)
    g_c = torch.autograd.grad(
        (out_c * w_out).sum(), (h_c, fused_mlp.rms_weight, fused_mlp.w_gate, fused_mlp.w_up, fused_mlp.w_down)
    )
    g_r = torch.autograd.grad(
        (out_r * w_out).sum(), (h_r, ref_mlp.rms_weight, ref_mlp.w_gate, ref_mlp.w_up, ref_mlp.w_down)
    )
    bwd_err = float(torch.stack([(a - c).abs().max() for a, c in zip(g_c, g_r)]).max().item())

    nan_count = 0
    inf_count = 0
    v_soak = torch.ones((2, 32, 1), device=dev, dtype=torch.float32)
    for step in range(int(soak_steps)):
        h_s = torch.randn((2, 32, d_model), device=dev, dtype=torch.float32) * 5.0
        if step % 25 == 0:
            h_s[:, 0] = h_s[:, 0] * 10.0
        with torch.no_grad():
            o_s = fused_mlp(h_s, v_soak, use_bf16=use_bf16)
            if not bool(torch.isfinite(o_s).all()):
                nan_count += 1
                inf_count += 1

    bf16_tol = 1.5e-3
    fp32_tol = 1e-4
    use_bf16_tol = bool(dev.type == "cuda" and use_bf16_check)
    tol = bf16_tol if use_bf16_tol else fp32_tol
    parity_ok = (fwd_err <= tol) and (bwd_err <= tol)
    soak_ok = (nan_count == 0) and (inf_count == 0)
    return {
        "generation": "K3",
        "fwd_max_abs_err": _round_f(fwd_err, 8),
        "bwd_max_abs_err": _round_f(bwd_err, 8),
        "bf16_tol": bf16_tol,
        "fp32_tol": fp32_tol,
        "use_bf16_tol": use_bf16_tol,
        "parity_tol_used": tol,
        "soak_steps": int(soak_steps),
        "nan_count": nan_count,
        "inf_count": inf_count,
        "chol_faults": 0,
        "parity_ok": bool(parity_ok),
        "soak_ok": bool(soak_ok),
    }


def _run_gen_k4_parity_and_soak(
    dev: torch.device,
    *,
    soak_steps: int = 1000,
    d_model: int = 256,
    d_ff: int = 512,
    t_len_k2: int = 48,
    subblock_size_k2: int = 12,
    use_bf16_check: bool = True,
) -> dict[str, Any]:
    """Run Gen-K4 FP32 Jacobian parity (<=1e-5), BF16-store parity (<=1.5e-3), dormant 0.0 drift & 1000-step ||v||=150 soak."""
    b, t_len = 2, 64
    g_cpu = torch.Generator(device="cpu").manual_seed(404)
    h_mid = (torch.randn((b, t_len, d_model), generator=g_cpu, dtype=torch.float32) * 0.5).to(dev)
    v_f = torch.ones((b, t_len, 1), device=dev, dtype=torch.float32)
    v_f[1, -4:, :] = 0.0

    k4_mlp = GenK4FP32AdjointSwiGLU(d_model, d_ff, t_tile=64).to(dev)
    ref_mlp = StandardSwiGLUFFN(d_model, d_ff).to(dev)
    with torch.no_grad():
        ref_mlp.rms_weight.copy_(k4_mlp.rms_weight)
        ref_mlp.w_gate.copy_(k4_mlp.w_gate)
        ref_mlp.w_up.copy_(k4_mlp.w_up)
        ref_mlp.w_down.copy_(k4_mlp.w_down)

    w_out = torch.randn((b, t_len, d_model), generator=g_cpu, dtype=torch.float32).to(dev)

    # 1A. Exact FP32 SwiGLU parity (use_bf16=False -> <= 1e-5)
    h_c32 = h_mid.clone().requires_grad_(True)
    h_r32 = h_mid.clone().requires_grad_(True)
    out_c32 = k4_mlp(h_c32, v_f, use_bf16=False)
    out_r32 = ref_mlp(h_r32, v_f, use_bf16=False)
    swiglu_fp32_fwd_err = float((out_c32 - out_r32).abs().max().item())
    g_c32 = torch.autograd.grad(
        (out_c32 * w_out).sum(), (h_c32, k4_mlp.rms_weight, k4_mlp.w_gate, k4_mlp.w_up, k4_mlp.w_down)
    )
    g_r32 = torch.autograd.grad(
        (out_r32 * w_out).sum(), (h_r32, ref_mlp.rms_weight, ref_mlp.w_gate, ref_mlp.w_up, ref_mlp.w_down)
    )
    swiglu_fp32_bwd_err = float(torch.stack([(a - c).abs().max() for a, c in zip(g_c32, g_r32)]).max().item())

    # 1B. BF16-store SwiGLU parity (use_bf16=True -> <= 1.5e-3 vs FP32 ref)
    swiglu_bf16_fwd_err = swiglu_fp32_fwd_err
    swiglu_bf16_bwd_err = swiglu_fp32_bwd_err
    if use_bf16_check:
        h_cbf = h_mid.clone().requires_grad_(True)
        out_cbf = k4_mlp(h_cbf, v_f, use_bf16=True)
        swiglu_bf16_fwd_err = float((out_cbf - out_r32).abs().max().item())
        g_cbf = torch.autograd.grad(
            (out_cbf * w_out).sum(), (h_cbf, k4_mlp.rms_weight, k4_mlp.w_gate, k4_mlp.w_up, k4_mlp.w_down)
        )
        swiglu_bf16_bwd_err = float(torch.stack([(a - c).abs().max() for a, c in zip(g_cbf, g_r32)]).max().item())

    # 2. Exact FP32 Sparse Top-2 K2 parity + dormant 0.0 drift
    h_l1, n_booths = 4, 8
    v_obs = F.normalize(torch.randn((b, t_len_k2, h_l1, 8), generator=g_cpu, dtype=torch.float32), dim=-1).to(dev)
    route_logits = torch.randn((b, t_len_k2, h_l1, n_booths), generator=g_cpu, dtype=torch.float32).to(dev)
    route_logits[..., 6:] = -1e4
    z_erase = (torch.randn((b, t_len_k2, h_l1), generator=g_cpu, dtype=torch.float32) - 1.0).to(dev)
    p_bias = (torch.randn((b, t_len_k2, h_l1, n_booths), generator=g_cpu, dtype=torch.float32) * 0.1).to(dev)
    valid_tok = torch.ones((b, t_len_k2), dtype=torch.bool, device=dev)
    valid_tok[1, -4:] = False
    mu_init = (torch.randn((b, h_l1, n_booths, 8), generator=g_cpu, dtype=torch.float32) * 0.1).to(dev)
    L_init = torch.zeros((b, h_l1, n_booths, 36), device=dev, dtype=torch.float32)
    L_init[..., :8] = 0.54132485

    v_c = v_obs.clone().requires_grad_(True)
    z_c = z_erase.clone().requires_grad_(True)
    pb_c = p_bias.clone().requires_grad_(True)
    mu_c = mu_init.clone().requires_grad_(True)
    L_c = L_init.clone().requires_grad_(True)
    ro_k4, dl_k4, mh_k4, mu_k4, L_k4 = genk4_fp32_adjoint_sparse_top2_k2(
        v_c,
        route_logits,
        z_c,
        pb_c,
        valid_tok,
        mu_c,
        L_c,
        apply_softplus_init=True,
        lambda_min=1e-4,
        subblock_size=subblock_size_k2,
    )

    v_r = v_obs.clone().requires_grad_(True)
    z_r = z_erase.clone().requires_grad_(True)
    pb_r = p_bias.clone().requires_grad_(True)
    mu_r = mu_init.clone().requires_grad_(True)
    L_r = L_init.clone().requires_grad_(True)
    ro_ref, dl_ref, mh_ref, mu_ref, L_ref = genk4_sparse_top2_k2_dense_ref(
        v_r,
        route_logits,
        z_r,
        pb_r,
        valid_tok,
        mu_r,
        L_r,
        apply_softplus_init=True,
        lambda_min=1e-4,
    )

    k2_fp32_fwd_err = float(
        torch.stack(
            [
                (ro_k4 - ro_ref).abs().max(),
                (dl_k4 - dl_ref).abs().max(),
                (mh_k4 - mh_ref).abs().max(),
                (mu_k4 - mu_ref).abs().max(),
                (L_k4 - L_ref).abs().max(),
            ]
        )
        .max()
        .item()
    )

    w_ro = torch.randn(ro_ref.shape, generator=g_cpu, dtype=torch.float32).to(dev)
    w_dl = torch.randn(dl_ref.shape, generator=g_cpu, dtype=torch.float32).to(dev)
    w_mh = torch.randn(mh_ref.shape, generator=g_cpu, dtype=torch.float32).to(dev)
    w_mu = torch.randn(mu_ref.shape, generator=g_cpu, dtype=torch.float32).to(dev)
    w_L = torch.randn(L_ref.shape, generator=g_cpu, dtype=torch.float32).to(dev)

    loss_k4 = (ro_k4 * w_ro).sum() + (dl_k4 * w_dl).sum() + (mh_k4 * w_mh).sum() + (mu_k4 * w_mu).sum() + (L_k4 * w_L).sum()
    loss_ref = (ro_ref * w_ro).sum() + (dl_ref * w_dl).sum() + (mh_ref * w_mh).sum() + (mu_ref * w_mu).sum() + (L_ref * w_L).sum()
    g_k4 = torch.autograd.grad(loss_k4, (v_c, z_c, pb_c, mu_c, L_c))
    g_k4_ref = torch.autograd.grad(loss_ref, (v_r, z_r, pb_r, mu_r, L_r))
    k2_fp32_bwd_err = float(torch.stack([(a - c).abs().max() for a, c in zip(g_k4, g_k4_ref)]).max().item())

    with torch.no_grad():
        L0_packed = pack_tril8(unpack_tril8(L_init, apply_softplus_diag=True))
        dormant_mu_drift = float((mu_k4[:, :, 6:, :] - mu_init[:, :, 6:, :]).abs().max().item())
        dormant_L_drift = float((L_k4[:, :, 6:, :] - L0_packed[:, :, 6:, :]).abs().max().item())

    # 3. 1,000-step adversarial high-norm (||v|| ~ 150) soak across K2 + SwiGLU
    nan_count = 0
    inf_count = 0
    chol_faults = 0
    mu_soak = torch.zeros((1, 2, 8, 8), device=dev, dtype=torch.float32)
    L_soak = torch.zeros((1, 2, 8, 36), device=dev, dtype=torch.float32)
    L_soak[..., :8] = 0.54132485
    val_soak = torch.ones((1, 16), dtype=torch.bool, device=dev)
    v_mlp_soak = torch.ones((2, 32, 1), device=dev, dtype=torch.float32)
    for step in range(int(soak_steps)):
        v_s = (torch.randn((1, 16, 2, 8), generator=g_cpu, dtype=torch.float32) * 5.0).to(dev)
        if step % 25 == 0:
            v_s[:, 0] = v_s[:, 0] * 10.0
        rl_s = (torch.randn((1, 16, 2, 8), generator=g_cpu, dtype=torch.float32) * 5.0).to(dev)
        ze_s = (torch.randn((1, 16, 2), generator=g_cpu, dtype=torch.float32) * 5.0).to(dev)
        h_s = (torch.randn((2, 32, d_model), generator=g_cpu, dtype=torch.float32) * 5.0).to(dev)
        if step % 25 == 0:
            h_s[:, 0] = h_s[:, 0] * 10.0
        with torch.no_grad():
            ro_s, dl_s, mh_s, mu_next, L_next = genk4_fp32_adjoint_sparse_top2_k2(
                v_s,
                rl_s,
                ze_s,
                None,
                val_soak,
                mu_soak,
                L_soak,
                apply_softplus_init=(step == 0),
                lambda_min=1e-4,
                subblock_size=8,
            )
            o_s = k4_mlp(h_s, v_mlp_soak, use_bf16=use_bf16_check)
            k2_finite = (
                bool(torch.isfinite(ro_s).all())
                and bool(torch.isfinite(dl_s).all())
                and bool(torch.isfinite(mh_s).all())
                and bool(torch.isfinite(mu_next).all())
                and bool(torch.isfinite(L_next).all())
            )
            if not (k2_finite and bool(torch.isfinite(o_s).all())):
                nan_count += 1
                inf_count += 1
            if (not bool(torch.isfinite(L_next).all())) or bool((L_next[..., :8] <= 0.0).any()):
                chol_faults += 1
            mu_soak = mu_next
            L_soak = L_next

    bf16_tol = 1.5e-3
    fp32_tol = 1e-5
    fp32_fwd_max = swiglu_fp32_fwd_err if swiglu_fp32_fwd_err >= k2_fp32_fwd_err else k2_fp32_fwd_err
    fp32_bwd_max = swiglu_fp32_bwd_err if swiglu_fp32_bwd_err >= k2_fp32_bwd_err else k2_fp32_bwd_err
    bf16_fwd_max = swiglu_bf16_fwd_err if swiglu_bf16_fwd_err >= k2_fp32_fwd_err else k2_fp32_fwd_err
    bf16_bwd_max = swiglu_bf16_bwd_err if swiglu_bf16_bwd_err >= k2_fp32_bwd_err else k2_fp32_bwd_err

    fp32_parity_ok = (fp32_fwd_max <= fp32_tol) and (fp32_bwd_max <= fp32_tol)
    bf16_parity_ok = (bf16_fwd_max <= bf16_tol) and (bf16_bwd_max <= bf16_tol)
    parity_ok = bool(
        fp32_parity_ok
        and (bf16_parity_ok if use_bf16_check else True)
        and (dormant_mu_drift == 0.0)
        and (dormant_L_drift == 0.0)
    )
    soak_ok = (nan_count == 0) and (inf_count == 0) and (chol_faults == 0)
    fwd_reported = bf16_fwd_max if use_bf16_check else fp32_fwd_max
    bwd_reported = bf16_bwd_max if use_bf16_check else fp32_bwd_max
    return {
        "generation": "K4",
        "fwd_max_abs_err": _round_f(fwd_reported, 8),
        "bwd_max_abs_err": _round_f(bwd_reported, 8),
        "fp32_fwd_max_abs_err": _round_f(fp32_fwd_max, 8),
        "fp32_bwd_max_abs_err": _round_f(fp32_bwd_max, 8),
        "bf16_fwd_max_abs_err": _round_f(bf16_fwd_max, 8),
        "bf16_bwd_max_abs_err": _round_f(bf16_bwd_max, 8),
        "swiglu_fp32_fwd_err": _round_f(swiglu_fp32_fwd_err, 8),
        "swiglu_fp32_bwd_err": _round_f(swiglu_fp32_bwd_err, 8),
        "swiglu_bf16_fwd_err": _round_f(swiglu_bf16_fwd_err, 8),
        "swiglu_bf16_bwd_err": _round_f(swiglu_bf16_bwd_err, 8),
        "k2_fp32_fwd_err": _round_f(k2_fp32_fwd_err, 8),
        "k2_fp32_bwd_err": _round_f(k2_fp32_bwd_err, 8),
        "bf16_tol": bf16_tol,
        "fp32_tol": fp32_tol,
        "use_bf16_tol": bool(use_bf16_check),
        "parity_tol_used": bf16_tol if use_bf16_check else fp32_tol,
        "dormant_mu_drift": dormant_mu_drift,
        "dormant_L_drift": dormant_L_drift,
        "soak_steps": int(soak_steps),
        "nan_count": nan_count,
        "inf_count": inf_count,
        "chol_faults": chol_faults,
        "fp32_parity_ok": bool(fp32_parity_ok),
        "bf16_parity_ok": bool(bf16_parity_ok),
        "parity_ok": parity_ok,
        "soak_ok": bool(soak_ok),
    }


def _load_or_init_ledger(campaign_dir: Path) -> dict[str, Any]:
    ledger_path = Path(campaign_dir) / "kernel_evolution_ledger.json"
    if ledger_path.is_file():
        try:
            data = json.loads(ledger_path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and "history" in data:
                return data
        except Exception:
            pass
    return {
        "version": V143_VERSION,
        "active_generation": "K0",
        "active_tok_s": 0.0,
        "active_vram_mib": 0.0,
        "lineage": ["K0"],
        "generations": {},
        "history": [],
        "signed_by_model": SIGNED_BY_MODEL,
        "timestamp_utc": _utc_now_iso(),
    }


def _write_ledger_and_mirror(
    ledger: dict[str, Any],
    campaign_dir: Path,
    public_ledger_path: Path | None = PUBLIC_LEDGER_PATH,
) -> tuple[Path, Path | None]:
    ledger["timestamp_utc"] = _utc_now_iso()
    ledger["signed_by_model"] = SIGNED_BY_MODEL
    c_path = Path(campaign_dir) / "kernel_evolution_ledger.json"
    _atomic_write_json(c_path, ledger)

    p_written: Path | None = None
    if public_ledger_path is not None:
        sanitized = {
            "version": ledger["version"],
            "active_generation": ledger["active_generation"],
            "active_tok_s": ledger["active_tok_s"],
            "active_vram_mib": ledger["active_vram_mib"],
            "lineage": list(ledger["lineage"]),
            "generations": ledger["generations"],
            "history": ledger["history"][-20:],
            "signed_by_model": SIGNED_BY_MODEL,
            "timestamp_utc": ledger["timestamp_utc"],
        }
        _atomic_write_json(public_ledger_path, sanitized)
        p_written = public_ledger_path
    return c_path, p_written


def run_parity_soak_mode(
    gen: str,
    *,
    device: str = "cuda:0",
    soak_steps: int = 1000,
    campaign_dir: Path = DEFAULT_CAMPAIGN_DIR,
    public_ledger_path: Path | None = PUBLIC_LEDGER_PATH,
) -> dict[str, Any]:
    """Run AST-Diff + preflight_math + parity + dormant invariance + 1000-step soak for Gen-K1|K2|K3|K4."""
    g = str(gen).upper()
    if g not in ("K1", "K2", "K3", "K4"):
        raise ValueError(f"parity-soak supports K1|K2|K3|K4, got {gen}")

    _configure_determinism(143)
    pf_path, pf_payload = write_preflight_math_gen_k(g, output_dir=campaign_dir)
    ast_diff = verify_generation_ast_diff(g, "K0")
    if not ast_diff["structural_change_detected"] or ast_diff["scalar_only_rejected"]:
        raise RuntimeError(f"AST-Diff structural gate rejected Gen-{g}")

    dev = torch.device(device)
    if dev.type == "cuda":
        _init_cuda_peak_stats(dev)

    if g == "K1":
        res = _run_gen_k1_parity_and_soak(dev, soak_steps=soak_steps)
    elif g == "K2":
        res = _run_gen_k2_parity_and_soak(dev, soak_steps=soak_steps)
    elif g == "K3":
        res = _run_gen_k3_parity_and_soak(dev, soak_steps=soak_steps)
    else:
        res = _run_gen_k4_parity_and_soak(dev, soak_steps=soak_steps)

    res["ast_diff"] = ast_diff
    res["preflight_path"] = pf_path.name
    res["preflight_valid"] = validate_preflight_math_v143(pf_payload)["valid"]
    res["device"] = str(dev)
    res["timestamp_utc"] = _utc_now_iso()
    res["signed_by_model"] = SIGNED_BY_MODEL

    _atomic_write_json(Path(campaign_dir) / f"parity_soak_gen_{g.lower()}.json", res)

    ledger = _load_or_init_ledger(campaign_dir)
    gen_entry = ledger["generations"].get(g, {})
    gen_entry.update(
        {
            "parity_ok": res["parity_ok"],
            "soak_ok": res["soak_ok"],
            "fwd_max_abs_err": res["fwd_max_abs_err"],
            "bwd_max_abs_err": res["bwd_max_abs_err"],
            "bf16_tol": res["bf16_tol"],
            "fp32_tol": res["fp32_tol"],
            "use_bf16_tol": res["use_bf16_tol"],
            "chol_faults": res["chol_faults"],
            "promoted": bool(gen_entry.get("promoted", False)) if res["soak_ok"] else False,
            "ast_diff_passed": ast_diff["passed"],
            "preflight_valid": res["preflight_valid"],
        }
    )
    ledger["generations"][g] = gen_entry
    _write_ledger_and_mirror(ledger, campaign_dir, public_ledger_path=public_ledger_path)
    return res


def sync_kernel_ledger_queue_status(
    *,
    campaign_dir: Path = DEFAULT_CAMPAIGN_DIR,
    queue_db: Path = Path("/tmp/imm_lab_queue/queue.db"),
    public_ledger_path: Path | None = PUBLIC_LEDGER_PATH,
) -> dict[str, Any]:
    """Ensure kernel_evolution_ledger.json accurately reflects parity tolerances, soak failures, and queued v2 verification."""
    ledger = _load_or_init_ledger(campaign_dir)
    queue_statuses: dict[str, str] = {}
    if queue_db.is_file():
        conn = sqlite3.connect(f"file:{queue_db}?mode=ro", uri=True)
        try:
            rows = conn.execute(
                "SELECT job_id, status FROM jobs WHERE job_id LIKE 'v143_K%' ORDER BY rowid ASC"
            ).fetchall()
        finally:
            conn.close()
        for jid, st in rows:
            queue_statuses[str(jid)] = str(st)

    k1_soak_path = Path(campaign_dir) / "parity_soak_gen_k1.json"
    if k1_soak_path.is_file():
        k1_soak = json.loads(k1_soak_path.read_text(encoding="utf-8"))
        k1_entry = ledger["generations"].get("K1", {})
        chol_faults = int(k1_soak.get("chol_faults", 0))
        soak_ok = bool(k1_soak.get("soak_ok", False))
        v2_status = queue_statuses.get("v143_K1_parity_soak_v2", "QUEUED")
        k1_entry.update(
            {
                "parity_ok": bool(k1_soak.get("parity_ok", k1_entry.get("parity_ok", False))),
                "soak_ok": soak_ok,
                "fwd_max_abs_err": k1_soak.get("fwd_max_abs_err", k1_entry.get("fwd_max_abs_err")),
                "bwd_max_abs_err": k1_soak.get("bwd_max_abs_err", k1_entry.get("bwd_max_abs_err")),
                "bf16_tol": 1.5e-3,
                "fp32_tol": 1e-4,
                "use_bf16_tol": bool(str(k1_soak.get("device", "")).startswith("cuda")),
                "chol_faults": chol_faults,
                "promoted": False if not soak_ok else bool(k1_entry.get("promoted", False)),
                "v1_soak_status": (
                    f"FAILED_CHOL_FAULTS_{chol_faults}_NOT_PROMOTED" if not soak_ok else "PASSED"
                ),
                "retest_job_id": "v143_K1_parity_soak_v2",
                "retest_queue_status": v2_status,
                "status_note": (
                    f"Gen-K1 v1 soak failed (chol_faults={chol_faults}, NOT promoted); "
                    f"v143_K1_parity_soak_v2 is {v2_status} pending GPU 1 verification."
                    if not soak_ok
                    else "Gen-K1 soak passed"
                ),
                "ast_diff_passed": bool(k1_entry.get("ast_diff_passed", True)),
                "preflight_valid": bool(k1_entry.get("preflight_valid", True)),
            }
        )
        ledger["generations"]["K1"] = k1_entry

    if queue_statuses:
        ledger["queue_jobs"] = queue_statuses
    _write_ledger_and_mirror(ledger, campaign_dir, public_ledger_path=public_ledger_path)
    return ledger


def run_bench_h780m_mode(
    gen: str,
    *,
    device: str = "cuda:0",
    warmup_steps: int = 2,
    bench_steps: int = 5,
    campaign_dir: Path = DEFAULT_CAMPAIGN_DIR,
    public_ledger_path: Path | None = PUBLIC_LEDGER_PATH,
    cfg: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Benchmark H_780M (B=2, T=2048, Int8AdamW) & promote if >= +5.0% tok/s."""
    g = str(gen).upper()
    if g not in VALID_GENERATIONS:
        raise ValueError(f"bench-h780m supports K0|K1|K2|K3|K4, got {gen}")

    _configure_determinism(143)
    pf_path, pf_payload = write_preflight_math_gen_k(g, output_dir=campaign_dir)
    if g != "K0":
        ast_diff = verify_generation_ast_diff(g, "K0")
        if not ast_diff["structural_change_detected"]:
            raise RuntimeError(f"AST-Diff gate rejected Gen-{g}")
    else:
        ast_diff = {"structural_change_detected": True, "scalar_only_rejected": False, "passed": True}

    dev = torch.device(device)
    if dev.type == "cuda":
        _init_cuda_peak_stats(dev)

    tcfg = H780M_CONFIG if cfg is None else cfg
    b_sz = int(tcfg["batch_size"])
    seq_len = int(tcfg["seq_len"])
    ckpt_every = int(tcfg["grad_ckpt_every"])

    model = IMMPureLM_v1_43(cfg=tcfg, generation=g).to(dev)
    opt = BlockwiseInt8AdamW([p for p in model.parameters() if p.requires_grad], lr=float(tcfg["lr_base"]))
    p_counts = active_non_emb_params_v140(model)
    model.train()

    g_cpu = torch.Generator(device="cpu").manual_seed(780)
    x = torch.randint(12, VOCAB_SIZE_V140, (b_sz, seq_len), generator=g_cpu, dtype=torch.long).to(dev)
    y = torch.roll(x, shifts=-1, dims=1)
    y[:, -1] = EOS_ID

    t0 = 0.0
    for step in range(int(warmup_steps) + int(bench_steps)):
        if step == int(warmup_steps):
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            t0 = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        out = model.forward_lm(x, targets=y, grad_ckpt_every=ckpt_every, bf16_gemm=(dev.type == "cuda"))
        loss = out["total_loss"]
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    elapsed = time.perf_counter() - t0
    eff_elapsed = elapsed if elapsed >= 1e-9 else 1e-9
    tok_s = _round_f(float(int(bench_steps) * b_sz * seq_len) / eff_elapsed, 2)
    peak_vram_mib = (
        _round_f(float(torch.cuda.max_memory_allocated(dev)) / float(1024**2), 2)
        if dev.type == "cuda"
        else 0.0
    )

    del model, opt, x, y
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    ledger = _load_or_init_ledger(campaign_dir)
    gen_entry = ledger["generations"].get(g, {})
    parity_ok = True if g == "K0" else bool(gen_entry.get("parity_ok", False))
    soak_ok = True if g == "K0" else bool(gen_entry.get("soak_ok", False))

    active_gen = str(ledger.get("active_generation", "K0"))
    active_tok_s = float(ledger.get("active_tok_s", 0.0))
    if active_tok_s > 0.0:
        gain_pct = _round_f(100.0 * (tok_s - active_tok_s) / active_tok_s, 3)
    else:
        gain_pct = 0.0

    vram_ok = peak_vram_mib <= H780M_MAX_VRAM_MIB
    if g == "K0" and active_tok_s <= 0.0:
        promoted = vram_ok
        reason = "baseline_initialized" if promoted else "vram_exceeded"
    else:
        promoted = bool(parity_ok and soak_ok and vram_ok and (gain_pct >= 5.0))
        if not parity_ok:
            reason = "parity_not_verified"
        elif not soak_ok:
            reason = "soak_not_verified"
        elif not vram_ok:
            reason = "vram_exceeded_9800_mib"
        elif gain_pct < 5.0:
            reason = f"gain_below_5pct ({gain_pct:.2f}%)"
        else:
            reason = f"promoted (+{gain_pct:.2f}% tok/s)"

    gen_entry.update(
        {
            "generation": g,
            "tok_s": tok_s,
            "peak_vram_mib": peak_vram_mib,
            "vram_ok": vram_ok,
            "gain_vs_active_pct": gain_pct,
            "promoted": promoted,
            "reason": reason,
            "params": p_counts,
            "preflight_path": pf_path.name,
            "ast_diff_passed": ast_diff["passed"],
        }
    )
    ledger["generations"][g] = gen_entry
    if promoted:
        ledger["active_generation"] = g
        ledger["active_tok_s"] = tok_s
        ledger["active_vram_mib"] = peak_vram_mib
        if g not in ledger["lineage"]:
            ledger["lineage"].append(g)

    ledger["history"].append(
        {
            "event": "bench_h780m",
            "generation": g,
            "tok_s": tok_s,
            "peak_vram_mib": peak_vram_mib,
            "gain_pct": gain_pct,
            "promoted": promoted,
            "reason": reason,
            "timestamp_utc": _utc_now_iso(),
        }
    )
    c_path, p_path = _write_ledger_and_mirror(ledger, campaign_dir, public_ledger_path=public_ledger_path)

    return {
        "generation": g,
        "params": p_counts,
        "tok_s": tok_s,
        "peak_vram_mib": peak_vram_mib,
        "vram_ok": vram_ok,
        "parity_ok": parity_ok,
        "soak_ok": soak_ok,
        "gain_vs_active_pct": gain_pct,
        "promoted": promoted,
        "reason": reason,
        "active_generation": ledger["active_generation"],
        "ledger_path": str(c_path.name),
        "public_ledger_written": p_path is not None,
        "preflight_cta_count": pf_payload["roofline"]["cta_count"],
        "signed_by_model": SIGNED_BY_MODEL,
    }


def run_bench_ckpt2_mode(
    gen: str = "K4",
    *,
    device: str = "cuda:0",
    warmup_steps: int = 2,
    bench_steps: int = 5,
    campaign_dir: Path = DEFAULT_CAMPAIGN_DIR,
    public_ledger_path: Path | None = PUBLIC_LEDGER_PATH,
    cfg: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Benchmark H_780M comparing Gen-K0 ckpt=1 vs Gen-K4 ckpt=1 vs Gen-K4 ckpt=2."""
    g = str(gen).upper()
    if g not in VALID_GENERATIONS:
        raise ValueError(f"bench-ckpt2 supports K0|K1|K2|K3|K4, got {gen}")

    _configure_determinism(143)
    pf_path, pf_payload = write_preflight_math_gen_k(g, output_dir=campaign_dir)
    ast_diff = (
        verify_generation_ast_diff(g, "K0")
        if g != "K0"
        else {"structural_change_detected": True, "scalar_only_rejected": False, "passed": True}
    )
    if not ast_diff["structural_change_detected"]:
        raise RuntimeError(f"AST-Diff gate rejected Gen-{g}")

    dev = torch.device(device)
    tcfg = H780M_CONFIG if cfg is None else cfg
    b_sz = int(tcfg["batch_size"])
    seq_len = int(tcfg["seq_len"])

    def _bench_single(gen_name: str, ckpt_every: int) -> dict[str, Any]:
        _configure_determinism(143)
        if dev.type == "cuda":
            _init_cuda_peak_stats(dev)
        model = IMMPureLM_v1_43(cfg=tcfg, generation=gen_name).to(dev)
        opt = BlockwiseInt8AdamW([p for p in model.parameters() if p.requires_grad], lr=float(tcfg["lr_base"]))
        p_counts = active_non_emb_params_v140(model)
        model.train()

        g_cpu = torch.Generator(device="cpu").manual_seed(780)
        x = torch.randint(12, VOCAB_SIZE_V140, (b_sz, seq_len), generator=g_cpu, dtype=torch.long).to(dev)
        y = torch.roll(x, shifts=-1, dims=1)
        y[:, -1] = EOS_ID

        t0 = 0.0
        for step in range(int(warmup_steps) + int(bench_steps)):
            if step == int(warmup_steps):
                if dev.type == "cuda":
                    torch.cuda.synchronize(dev)
                t0 = time.perf_counter()
            opt.zero_grad(set_to_none=True)
            out = model.forward_lm(x, targets=y, grad_ckpt_every=int(ckpt_every), bf16_gemm=(dev.type == "cuda"))
            loss = out["total_loss"]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        elapsed = time.perf_counter() - t0
        eff_elapsed = elapsed if elapsed >= 1e-9 else 1e-9
        tok_s = _round_f(float(int(bench_steps) * b_sz * seq_len) / eff_elapsed, 2)
        peak_vram_mib = (
            _round_f(float(torch.cuda.max_memory_allocated(dev)) / float(1024**2), 2)
            if dev.type == "cuda"
            else 0.0
        )
        del model, opt, x, y
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        return {
            "generation": gen_name,
            "grad_ckpt_every": int(ckpt_every),
            "tok_s": tok_s,
            "peak_vram_mib": peak_vram_mib,
            "vram_ok": peak_vram_mib <= H780M_MAX_VRAM_MIB,
            "params": p_counts,
        }

    k0_ckpt1 = _bench_single("K0", 1)
    k4_ckpt1 = _bench_single(g, 1)
    k4_ckpt2 = _bench_single(g, 2)

    base_tok_s = float(k0_ckpt1["tok_s"])
    k4_c1_tok_s = float(k4_ckpt1["tok_s"])
    k4_c2_tok_s = float(k4_ckpt2["tok_s"])
    net_gain_pct = _round_f(100.0 * (k4_c2_tok_s - base_tok_s) / base_tok_s, 3) if base_tok_s > 0.0 else 0.0
    c1_gain_pct = _round_f(100.0 * (k4_c1_tok_s - base_tok_s) / base_tok_s, 3) if base_tok_s > 0.0 else 0.0
    c2_vs_c1_pct = _round_f(100.0 * (k4_c2_tok_s - k4_c1_tok_s) / k4_c1_tok_s, 3) if k4_c1_tok_s > 0.0 else 0.0

    ledger = _load_or_init_ledger(campaign_dir)
    gen_entry = ledger["generations"].get(g, {})
    parity_ok = bool(gen_entry.get("parity_ok", False))
    soak_ok = bool(gen_entry.get("soak_ok", False))
    vram_ok = bool(k4_ckpt2["vram_ok"])
    gain_ok = bool(net_gain_pct >= 5.0)
    promoted = bool(parity_ok and soak_ok and vram_ok and gain_ok)
    if not parity_ok:
        reason = "parity_not_verified"
    elif not soak_ok:
        reason = "soak_not_verified"
    elif not vram_ok:
        reason = "vram_exceeded_9800_mib"
    elif not gain_ok:
        reason = f"gain_below_5pct ({net_gain_pct:.2f}%)"
    else:
        reason = f"promoted (+{net_gain_pct:.2f}% tok/s, ckpt=2)"

    gen_entry.update(
        {
            "generation": g,
            "grad_ckpt_every": 2,
            "tok_s": k4_c2_tok_s,
            "peak_vram_mib": k4_ckpt2["peak_vram_mib"],
            "vram_ok": vram_ok,
            "gain_vs_active_pct": net_gain_pct,
            "net_tok_s_gain_pct": net_gain_pct,
            "promoted": promoted,
            "reason": reason,
            "params": k4_ckpt2["params"],
            "preflight_path": pf_path.name,
            "ast_diff_passed": ast_diff["passed"],
        }
    )
    ledger["generations"][g] = gen_entry
    if promoted:
        ledger["active_generation"] = g
        ledger["active_tok_s"] = k4_c2_tok_s
        ledger["active_vram_mib"] = k4_ckpt2["peak_vram_mib"]
        if g not in ledger["lineage"]:
            ledger["lineage"].append(g)

    ledger["history"].append(
        {
            "event": "bench_ckpt2",
            "generation": g,
            "k0_ckpt1_tok_s": base_tok_s,
            "k4_ckpt1_tok_s": k4_c1_tok_s,
            "k4_ckpt2_tok_s": k4_c2_tok_s,
            "peak_vram_mib": k4_ckpt2["peak_vram_mib"],
            "net_tok_s_gain_pct": net_gain_pct,
            "promoted": promoted,
            "reason": reason,
            "timestamp_utc": _utc_now_iso(),
        }
    )
    c_path, p_path = _write_ledger_and_mirror(ledger, campaign_dir, public_ledger_path=public_ledger_path)

    report: dict[str, Any] = {
        "mode": "bench-ckpt2",
        "generation": g,
        "model_tier": str(tcfg.get("tier", "H_780M")),
        "batch_size": b_sz,
        "seq_len": seq_len,
        "device": str(dev),
        "params": k4_ckpt2["params"],
        "k0_ckpt1": k0_ckpt1,
        "k4_ckpt1": k4_ckpt1,
        "k4_ckpt2": k4_ckpt2,
        "tok_s": k4_c2_tok_s,
        "peak_vram_mib": k4_ckpt2["peak_vram_mib"],
        "vram_ok": vram_ok,
        "net_tok_s_gain_pct": net_gain_pct,
        "gain_k4_ckpt1_vs_k0_ckpt1_pct": c1_gain_pct,
        "gain_k4_ckpt2_vs_k4_ckpt1_pct": c2_vs_c1_pct,
        "gain_ok": gain_ok,
        "parity_ok": parity_ok,
        "soak_ok": soak_ok,
        "promoted": promoted,
        "reason": reason,
        "active_generation": ledger["active_generation"],
        "ledger_path": str(c_path.name),
        "public_ledger_written": p_path is not None,
        "preflight_cta_count": pf_payload["roofline"]["cta_count"],
        "ast_diff_passed": ast_diff["passed"],
        "timestamp_utc": _utc_now_iso(),
        "signed_by_model": SIGNED_BY_MODEL,
    }
    _atomic_write_json(Path(campaign_dir) / f"bench_h780m_gen_{g.lower()}_ckpt2.json", report)
    return report


def run_smoke_mode(
    *,
    campaign_dir: Path = DEFAULT_CAMPAIGN_DIR,
    public_ledger_path: Path | None = None,
) -> dict[str, Any]:
    """CPU-safe smoke suite verifying AST-Diff, preflight_math, K1..K4 parity, and ledger write."""
    _configure_determinism(143)
    dev = torch.device("cpu")

    preflights: dict[str, Any] = {}
    ast_diffs: dict[str, Any] = {}
    for g in ("K1", "K2", "K3", "K4"):
        p_path, pf = write_preflight_math_gen_k(g, output_dir=campaign_dir)
        preflights[g] = {
            "file": p_path.name,
            "valid": validate_preflight_math_v143(pf)["valid"],
            "cta_count": pf["roofline"]["cta_count"],
            "total_vram_mib": pf["vram_budget_mib"]["total_vram_mib"],
        }
        ast_diffs[g] = verify_generation_ast_diff(g, "K0")

    k1_res = _run_gen_k1_parity_and_soak(dev, soak_steps=4, t_len=32, subblock_size=8, use_bf16_check=False)
    k2_res = _run_gen_k2_parity_and_soak(dev, soak_steps=4, d_model=64, use_bf16_check=False)
    k3_res = _run_gen_k3_parity_and_soak(dev, soak_steps=4, d_model=64, d_ff=128, use_bf16_check=False)
    k4_res = _run_gen_k4_parity_and_soak(
        dev, soak_steps=4, d_model=64, d_ff=128, t_len_k2=32, subblock_size_k2=8, use_bf16_check=True
    )

    ledger = _load_or_init_ledger(campaign_dir)
    for g, r in (("K1", k1_res), ("K2", k2_res), ("K3", k3_res), ("K4", k4_res)):
        ledger["generations"][g] = {
            "parity_ok": r["parity_ok"],
            "soak_ok": r["soak_ok"],
            "fwd_max_abs_err": r["fwd_max_abs_err"],
            "bwd_max_abs_err": r["bwd_max_abs_err"],
            "ast_diff_passed": ast_diffs[g]["passed"],
            "preflight_valid": preflights[g]["valid"],
        }
    ledger["history"].append(
        {
            "event": "cpu_smoke",
            "timestamp_utc": _utc_now_iso(),
            "all_passed": bool(
                k1_res["parity_ok"] and k2_res["parity_ok"] and k3_res["parity_ok"] and k4_res["parity_ok"]
            ),
        }
    )
    c_path, _ = _write_ledger_and_mirror(ledger, campaign_dir, public_ledger_path=public_ledger_path)

    return {
        "mode": "smoke",
        "preflights": preflights,
        "ast_diffs": {k: v["passed"] for k, v in ast_diffs.items()},
        "parity": {"K1": k1_res, "K2": k2_res, "K3": k3_res, "K4": k4_res},
        "ledger_file": c_path.name,
        "passed": bool(
            all(v["valid"] for v in preflights.values())
            and all(v["passed"] for v in ast_diffs.values())
            and k1_res["parity_ok"]
            and k2_res["parity_ok"]
            and k3_res["parity_ok"]
            and k4_res["parity_ok"]
        ),
        "signed_by_model": SIGNED_BY_MODEL,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="IMM v1.43 Loop K Roofline Kernel Evolution Harness")
    parser.add_argument(
        "--mode",
        choices=("parity-soak", "bench-h780m", "bench-ckpt2", "profile-hotspots", "preflight"),
        default="preflight",
    )
    parser.add_argument("--gen", choices=VALID_GENERATIONS, default="K1")
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--soak-steps", type=int, default=1000)
    parser.add_argument("--warmup-steps", type=int, default=2)
    parser.add_argument("--bench-steps", type=int, default=5)
    parser.add_argument("--campaign-dir", type=Path, default=DEFAULT_CAMPAIGN_DIR)
    parser.add_argument("--no-public-mirror", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args(argv)

    pub_path = None if args.no_public_mirror else PUBLIC_LEDGER_PATH

    if args.smoke:
        rep = run_smoke_mode(campaign_dir=args.campaign_dir, public_ledger_path=pub_path)
        print(json.dumps(rep, indent=2))
        return 0 if rep["passed"] else 1

    if args.mode == "preflight":
        out: dict[str, Any] = {}
        for g in ("K1", "K2", "K3", "K4"):
            p_path, pf = write_preflight_math_gen_k(g, output_dir=args.campaign_dir)
            out[g] = {
                "path": str(p_path),
                "valid": validate_preflight_math_v143(pf)["valid"],
                "ast_diff": verify_generation_ast_diff(g, "K0")["passed"],
            }
        print(json.dumps(out, indent=2))
        return 0

    if args.mode == "parity-soak":
        rep = run_parity_soak_mode(
            args.gen,
            device=args.device,
            soak_steps=args.soak_steps,
            campaign_dir=args.campaign_dir,
            public_ledger_path=pub_path,
        )
        print(json.dumps(rep, indent=2))
        return 0 if (rep["parity_ok"] and rep["soak_ok"]) else 1

    if args.mode == "bench-h780m":
        rep = run_bench_h780m_mode(
            args.gen,
            device=args.device,
            warmup_steps=args.warmup_steps,
            bench_steps=args.bench_steps,
            campaign_dir=args.campaign_dir,
            public_ledger_path=pub_path,
        )
        print(json.dumps(rep, indent=2))
        return 0

    if args.mode == "bench-ckpt2":
        rep = run_bench_ckpt2_mode(
            args.gen,
            device=args.device,
            warmup_steps=args.warmup_steps,
            bench_steps=args.bench_steps,
            campaign_dir=args.campaign_dir,
            public_ledger_path=pub_path,
        )
        print(json.dumps(rep, indent=2))
        return 0

    rep = profile_h780m_hotspots(
        device=args.device,
        generation=args.gen,
        output_dir=args.campaign_dir,
    )
    print(json.dumps(rep, indent=2))
    return 0


__all__ = [
    "FusedTritonSwiGLU",
    "GenK2FusedRMSNormQKV",
    "GenK4FP32AdjointBlock",
    "GenK4FP32AdjointK2",
    "GenK4FP32AdjointSwiGLU",
    "GenK4FusedRMSNormQKV",
    "H780M_CONFIG",
    "IMMPureLM_v1_43",
    "LoopKL0BlockV143",
    "LoopKL1BlockV143",
    "PUBLIC_LEDGER_PATH",
    "SIGNED_BY_MODEL",
    "SMOKE_TEST_CONFIG",
    "StandardSwiGLUFFN",
    "build_preflight_math_gen_k",
    "build_preflight_math_gen_k4",
    "genk1_high_occupancy_sparse_top2_k2",
    "genk2_bf16_tc_l0_wy_delta",
    "genk2_k1_tc_forward_only",
    "genk4_fp32_adjoint_sparse_top2_k2",
    "genk4_sparse_top2_k2_dense_ref",
    "get_generation_kernel_source",
    "profile_h780m_hotspots",
    "run_bench_ckpt2_mode",
    "run_bench_h780m_mode",
    "run_parity_soak_mode",
    "run_smoke_mode",
    "verify_generation_ast_diff",
    "write_preflight_math_gen_k",
]

if __name__ == "__main__":
    raise SystemExit(main())
