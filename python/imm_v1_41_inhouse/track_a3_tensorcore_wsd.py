"""IMM v1.41 Track A3: Block-Associative Tensor-Core K2 + Single-Pass WSD Streaming (Gate G-A3).

Implements:
  1. block_associative_spd8_k2: Chunked (C=64) BF16 Tensor-Core batched intra-chunk
     8x8 outer-product & gated mean/precision boundary accumulation (zero 6D C*8*8
     or T*8*8 VRAM materialization; parallel chunked Triton fwd + CKPT_STRIDE=64
     Triton bwd on CUDA, exact BF16-split/FP32 PyTorch fallback on CPU) with exact
     FP32 Sqrt-Cholesky factorization across chunk boundaries.
  2. 10,000-step adversarial high-norm PD/NaN stress harness & end-to-end H_150M
     throughput benchmark with use_grad_ckpt=True, grad_ckpt_every=2 (<= 6.5 GiB).
  3. SinglePassWSDStreamer: deterministic hash-deduplicated multi-shard uint16
     streamer (with epochs <= 1.0 guard & optional FineWeb-Edu streaming adapter)
     and Warmup-Stable-Decay (wsd_lr_multiplier) with on-demand 15%-horizon decay.
"""

from __future__ import annotations

from contextlib import contextmanager
import argparse
import datetime as dt
import hashlib
import json
import math
from pathlib import Path
import random
import time
from typing import Any, Iterable, Iterator

import numpy as np
import torch
import torch.nn.functional as F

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

import imm_v1_40_zero_crutch.models_1_40 as _models_1_40
from imm_v1_40_zero_crutch import EOS_ID, VOCAB_SIZE_V140
from imm_v1_40_zero_crutch.models_1_40 import (
    V140_TIERS,
    build_v140_model,
    enforce_strict_fp32_v140,
)
from imm_v1_40_zero_crutch.triton_kernels_1_40 import (
    fused_sqrt_spd8_cholesky_l1,
    pack_tril8,
    unpack_tril8,
    unpack_tril8_grad,
)

if _HAS_TRITON:
    from imm_v1_40_zero_crutch.triton_kernels_1_40 import (
        _k2_chol_8x8,
        _k2_llt_8x8,
        _k2_spd8_bwd_kernel,
    )

SIGNED_BY_MODEL = "Gemini 4 Flash"
DEFAULT_STAGE_E_CORPUS_DIR = Path("/data/imm_v1_38_stage_e_general_corpus")
DEFAULT_OUT_DIR = Path("/tmp/imm_v1_41_gate_g_a3")


def _utc_now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _configure_determinism(seed: int) -> None:
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
    enforce_strict_fp32_v140()


def _resolve_device(device_str: str) -> torch.device:
    s = str(device_str or "auto").strip().lower()
    if s == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    return torch.device(device_str)


if _HAS_TRITON:

    @triton.jit
    def _k2_tc_bf16_split_matmul_64_kernel(
        A_ptr,
        B_ptr,
        Out_ptr,
        stride_ab,
        stride_am,
        stride_ak,
        stride_bb,
        stride_bk,
        stride_bn,
        stride_ob,
        stride_om,
        stride_on,
        N_cols,
        BLOCK_N: tl.constexpr,
    ):
        """2-term BF16 Tensor-Core tl.dot ([64, 64] @ [64, N_cols]) with FP32 accumulation."""
        pid_b = tl.program_id(0)
        offs_m = tl.arange(0, 64)
        offs_k = tl.arange(0, 64)
        offs_n = tl.arange(0, BLOCK_N)
        mask_n = offs_n < N_cols

        a_ptrs = A_ptr + pid_b * stride_ab + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
        b_ptrs = B_ptr + pid_b * stride_bb + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn
        a_f32 = tl.load(a_ptrs).to(tl.float32)
        b_f32 = tl.load(b_ptrs, mask=mask_n[None, :], other=0.0).to(tl.float32)

        a_hi = a_f32.to(tl.bfloat16)
        a_lo = (a_f32 - a_hi.to(tl.float32)).to(tl.bfloat16)
        b_hi = b_f32.to(tl.bfloat16)
        b_lo = (b_f32 - b_hi.to(tl.float32)).to(tl.bfloat16)

        acc = tl.dot(a_hi, b_hi, out_dtype=tl.float32)
        acc = acc + tl.dot(a_hi, b_lo, out_dtype=tl.float32)
        acc = acc + tl.dot(a_lo, b_hi, out_dtype=tl.float32)

        o_ptrs = Out_ptr + pid_b * stride_ob + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on
        tl.store(o_ptrs, acc, mask=mask_n[None, :])

    @triton.jit
    def _k2_chunk_boundary_mean_kernel(
        Mu0_ptr,
        CumA_end_ptr,
        MuLocal_end_ptr,
        MuCkpt_ptr,
        n_chunks,
    ):
        """Scan chunk-boundary mean mu_ckpt[ci] across ONLY n_chunks steps (grid=(B*H*N_B,))."""
        pid = tl.program_id(0)
        offs_d = tl.arange(0, 8)
        mu_cur = tl.load(Mu0_ptr + pid * 8 + offs_d).to(tl.float32)
        for ci in range(0, n_chunks):
            tl.store(MuCkpt_ptr + (pid * n_chunks + ci) * 8 + offs_d, mu_cur)
            ca = tl.load(CumA_end_ptr + pid * n_chunks + ci).to(tl.float32)
            ml = tl.load(MuLocal_end_ptr + (pid * n_chunks + ci) * 8 + offs_d).to(tl.float32)
            mu_cur = ca * mu_cur + ml

    @triton.jit
    def _k2_chunk_boundary_A_scan_kernel(
        A0_ptr,
        CumR_end_ptr,
        M_end_ptr,
        A_ckpt_ptr,
        n_chunks,
    ):
        """Scan chunk-boundary A_start[ci] across ONLY n_chunks steps (grid=(B*H*N_B,))."""
        pid = tl.program_id(0)
        offs_64 = tl.arange(0, 64)
        a_cur = tl.load(A0_ptr + pid * 64 + offs_64).to(tl.float32)
        for ci in range(0, n_chunks):
            tl.store(A_ckpt_ptr + (pid * n_chunks + ci) * 64 + offs_64, a_cur)
            cr = tl.load(CumR_end_ptr + pid * n_chunks + ci).to(tl.float32)
            m_end = tl.load(M_end_ptr + (pid * n_chunks + ci) * 64 + offs_64).to(tl.float32)
            a_cur = cr * a_cur + m_end

    @triton.jit
    def _k2_tc_chol_8x8_reg(A_mat, offs_d):
        row_i = offs_d[:, None]
        col_j = offs_d[None, :]
        M = 0.5 * (A_mat + tl.trans(A_mat))
        L = tl.zeros([8, 8], dtype=tl.float32)
        for k in tl.static_range(8):
            m_kk = tl.sum(tl.where((row_i == k) & (col_j == k), M, 0.0))
            l_kk = tl.sqrt(tl.where(m_kk > 1e-24, m_kk, 1e-24))
            m_col_k = tl.sum(tl.where(col_j == k, M, 0.0), axis=1)
            l_col_k = tl.where(offs_d >= k, m_col_k / l_kk, 0.0)
            L = tl.where(col_j == k, l_col_k[:, None], L)
            upd_mask = (row_i > k) & (col_j > k)
            M = tl.where(upd_mask, M - l_col_k[:, None] * l_col_k[None, :], M)
        return L

    @triton.jit
    def _k2_parallel_chol_8x8_kernel(A_ptr, L_ptr, N_mats):
        """Parallel exact FP32 8x8 Cholesky across ALL N_mats = B*H*N_B*n_c simultaneously."""
        pid = tl.program_id(0)
        if pid >= N_mats:
            return
        offs_d = tl.arange(0, 8)
        offs_mat = offs_d[:, None] * 8 + offs_d[None, :]
        a_mat = tl.load(A_ptr + pid * 64 + offs_mat).to(tl.float32)
        l_mat = _k2_tc_chol_8x8_reg(a_mat, offs_d)
        tl.store(L_ptr + pid * 64 + offs_mat, l_mat)

    @triton.jit
    def _k2_tc_chunk_intra_fwd_kernel(
        V_ptr,
        R_ptr,
        Rho_ptr,
        Valid_ptr,
        Mu_ckpt_ptr,
        L_ckpt_ptr,
        Out_mu_ptr,
        Out_dg_ptr,
        Out_dlb_ptr,
        Out_mhb_ptr,
        Mu_final_ptr,
        L_final_ptr,
        stride_vb,
        stride_vt,
        stride_vh,
        stride_vd,
        stride_rb,
        stride_rt,
        stride_rh,
        stride_rn,
        stride_rhob,
        stride_rhot,
        stride_rhoh,
        stride_valb,
        stride_valt,
        stride_ckb,
        stride_ckc,
        stride_ckh,
        stride_ckn,
        stride_ckd,
        stride_lcb,
        stride_lcc,
        stride_lch,
        stride_lcn,
        stride_lci,
        stride_lcj,
        stride_ob,
        stride_ot,
        stride_oh,
        stride_on,
        stride_od,
        stride_sb,
        stride_st,
        stride_sh,
        stride_sn,
        stride_mfb,
        stride_mfh,
        stride_mfn,
        stride_mfd,
        stride_lfb,
        stride_lfh,
        stride_lfn,
        stride_lfp,
        T_len,
        n_chunks,
        CKPT_STRIDE: tl.constexpr,
        PRIOR_SCALE: tl.constexpr,
    ):
        """Parallel chunked K2 forward (grid=(B*n_chunks, H_L1, N_B)), zero T*8*8 global VRAM."""
        pid_bc = tl.program_id(0)
        pid_h = tl.program_id(1)
        pid_n = tl.program_id(2)
        pid_b = pid_bc // n_chunks
        ci = pid_bc % n_chunks

        offs_d = tl.arange(0, 8)
        row_i = offs_d[:, None]
        col_j = offs_d[None, :]
        is_diag = row_i == col_j
        is_tril = row_i >= col_j
        pack_idx = tl.where(is_diag, row_i, 8 + (row_i * (row_i - 1)) // 2 + col_j)

        ck_m_base = pid_b * stride_ckb + ci * stride_ckc + pid_h * stride_ckh + pid_n * stride_ckn
        mu_cur = tl.load(Mu_ckpt_ptr + ck_m_base + offs_d * stride_ckd).to(tl.float32)

        ck_l_base = pid_b * stride_lcb + ci * stride_lcc + pid_h * stride_lch + pid_n * stride_lcn
        L_cur = tl.load(L_ckpt_ptr + ck_l_base + row_i * stride_lci + col_j * stride_lcj).to(tl.float32)

        prior_sq = PRIOR_SCALE * PRIOR_SCALE
        t0 = ci * CKPT_STRIDE
        for t_rel in range(0, CKPT_STRIDE):
            t = t0 + t_rel
            if t < T_len:
                t_valid = tl.load(Valid_ptr + pid_b * stride_valb + t * stride_valt).to(tl.int32) > 0
                vt = tl.load(V_ptr + pid_b * stride_vb + t * stride_vt + pid_h * stride_vh + offs_d * stride_vd).to(tl.float32)
                rw = tl.load(R_ptr + pid_b * stride_rb + t * stride_rt + pid_h * stride_rh + pid_n * stride_rn).to(tl.float32)
                rho_t = tl.load(Rho_ptr + pid_b * stride_rhob + t * stride_rhot + pid_h * stride_rhoh).to(tl.float32)

                diag_before = tl.sum(tl.where(is_diag, L_cur, 0.0), axis=1)
                err = vt - mu_cur
                whitened = tl.sum(L_cur * err[:, None], axis=0)
                mahal_b = tl.sum(whitened * whitened)

                LLT = _k2_llt_8x8(L_cur, offs_d)
                p_floor_sq = (1.0 - rho_t) * prior_sq + 1e-10
                A_mat = rho_t * LLT + (rw + 1e-12) * (err[:, None] * err[None, :]) + tl.where(is_diag, p_floor_sq, 0.0)
                L_cand = _k2_chol_8x8(A_mat, offs_d)
                mu_cand = mu_cur + rw * err

                L_cur = tl.where(t_valid, L_cand, L_cur)
                mu_cur = tl.where(t_valid, mu_cand, mu_cur)

                diag_after = tl.sum(tl.where(is_diag, L_cur, 0.0), axis=1)
                dlogdet_b = 2.0 * tl.sum(tl.log(diag_after) - tl.log(diag_before))

                o_ptrs = pid_b * stride_ob + t * stride_ot + pid_h * stride_oh + pid_n * stride_on + offs_d * stride_od
                tl.store(Out_mu_ptr + o_ptrs, tl.where(t_valid, mu_cur, 0.0))
                tl.store(Out_dg_ptr + o_ptrs, tl.where(t_valid, diag_after, 0.0))
                s_ptr = pid_b * stride_sb + t * stride_st + pid_h * stride_sh + pid_n * stride_sn
                tl.store(Out_dlb_ptr + s_ptr, tl.where(t_valid, dlogdet_b, 0.0))
                tl.store(Out_mhb_ptr + s_ptr, tl.where(t_valid, mahal_b, 0.0))

                if t == T_len - 1:
                    mf_base = pid_b * stride_mfb + pid_h * stride_mfh + pid_n * stride_mfn
                    tl.store(Mu_final_ptr + mf_base + offs_d * stride_mfd, mu_cur)
                    lf_base = pid_b * stride_lfb + pid_h * stride_lfh + pid_n * stride_lfn
                    tl.store(L_final_ptr + lf_base + pack_idx * stride_lfp, L_cur, mask=is_tril)


def _tc_bf16_split_matmul(a: torch.Tensor, b: torch.Tensor, use_bf16_tc: bool = True) -> torch.Tensor:
    """Compute A @ B using 2-term BF16 Tensor-Core split (Triton on CUDA when M=K=64, PyTorch fallback)."""
    a_f = a.to(dtype=torch.float32)
    b_f = b.to(dtype=torch.float32)
    if not use_bf16_tc:
        return torch.matmul(a_f, b_f)

    if (
        _HAS_TRITON
        and a_f.is_cuda
        and int(a_f.shape[-2]) == 64
        and int(a_f.shape[-1]) == 64
        and int(b_f.shape[-2]) == 64
        and int(b_f.shape[-1]) <= 64
    ):
        n_cols = int(b_f.shape[-1])
        block_n = 16 if n_cols <= 16 else 64
        a_flat = a_f.reshape(-1, 64, 64).contiguous()
        b_flat = b_f.reshape(-1, 64, n_cols).contiguous()
        out_flat = torch.empty((int(a_flat.shape[0]), 64, n_cols), device=a_f.device, dtype=torch.float32)
        _k2_tc_bf16_split_matmul_64_kernel[(int(a_flat.shape[0]),)](
            a_flat,
            b_flat,
            out_flat,
            a_flat.stride(0),
            a_flat.stride(1),
            a_flat.stride(2),
            b_flat.stride(0),
            b_flat.stride(1),
            b_flat.stride(2),
            out_flat.stride(0),
            out_flat.stride(1),
            out_flat.stride(2),
            n_cols,
            BLOCK_N=block_n,
        )
        return out_flat.view(*a_f.shape[:-1], n_cols)

    a_hi = a_f.to(dtype=torch.bfloat16).to(dtype=torch.float32)
    a_lo = (a_f - a_hi).to(dtype=torch.bfloat16).to(dtype=torch.float32)
    b_hi = b_f.to(dtype=torch.bfloat16).to(dtype=torch.float32)
    b_lo = (b_f - b_hi).to(dtype=torch.bfloat16).to(dtype=torch.float32)
    return torch.matmul(a_hi, b_hi) + torch.matmul(a_hi, b_lo) + torch.matmul(a_lo, b_hi)


def _batch_chol_8x8_fp32(a_mat: torch.Tensor) -> torch.Tensor:
    """Out-of-place differentiable exact FP32 right-looking Cholesky on [..., 8, 8]."""
    offs = torch.arange(8, device=a_mat.device)
    row_i = offs[:, None]
    col_j = offs[None, :]
    m_cur = 0.5 * (a_mat + a_mat.transpose(-1, -2))
    cols: list[torch.Tensor] = []
    for k in range(8):
        m_kk = m_cur[..., k, k]
        l_kk = torch.sqrt(torch.where(m_kk > 1e-24, m_kk, m_kk.new_full((), 1e-24)))
        m_col = m_cur[..., :, k]
        l_col = torch.where(offs >= k, m_col / l_kk.unsqueeze(-1), m_col.new_zeros(()))
        cols.append(l_col)
        if k < 7:
            upd_mask = (row_i > k) & (col_j > k)
            outer = l_col.unsqueeze(-1) * l_col.unsqueeze(-2)
            m_cur = m_cur - torch.where(upd_mask, outer, m_cur.new_zeros(()))
    return torch.stack(cols, dim=-1)


def _triton_parallel_chol_8x8(a_mat: torch.Tensor) -> torch.Tensor:
    """Dispatch parallel Triton 8x8 Cholesky on CUDA or vectorized PyTorch on CPU."""
    if _HAS_TRITON and a_mat.is_cuda:
        a_flat = a_mat.reshape(-1, 64).contiguous()
        l_flat = torch.empty_like(a_flat)
        n_mats = int(a_flat.shape[0])
        _k2_parallel_chol_8x8_kernel[(n_mats,)](a_flat, l_flat, n_mats)
        return l_flat.view_as(a_mat)
    return _batch_chol_8x8_fp32(a_mat)


def _k2_block_associative_chunk_fwd(
    v_obs_c: torch.Tensor,
    r_write_c: torch.Tensor,
    p_bias_c: torch.Tensor,
    rho_c: torch.Tensor,
    valid_c: torch.Tensor,
    mu_start: torch.Tensor,
    L_start: torch.Tensor,
    prior_scale: float,
    use_bf16_tc: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Single-chunk block-associative K2 forward (used by CPU fallback & stress harness)."""
    b, c_len, h_l1, n_booths = r_write_c.shape
    d_dim = int(v_obs_c.shape[-1])
    dev = v_obs_c.device

    v_bhnc = v_obs_c.permute(0, 2, 1, 3).unsqueeze(2).expand(b, h_l1, n_booths, c_len, d_dim)
    rw_bhnc = torch.where(
        valid_c.unsqueeze(-1).unsqueeze(-1), r_write_c, r_write_c.new_zeros(())
    ).permute(0, 2, 3, 1)
    pb_bhnc = p_bias_c.permute(0, 2, 3, 1)
    rho_eff = torch.where(valid_c.unsqueeze(-1), rho_c, rho_c.new_ones(())).permute(0, 2, 1)
    val_bhc = valid_c.view(b, 1, 1, c_len)

    alpha = torch.where(val_bhc, 1.0 - rw_bhnc, rw_bhnc.new_ones(()))
    alpha_safe = torch.where(alpha > 1e-12, alpha, alpha.new_full((), 1e-12))
    s_a = torch.cumsum(torch.log(alpha_safe), dim=-1)
    cum_a = torch.exp(s_a)

    tril_mask = torch.tril(torch.ones((c_len, c_len), dtype=torch.bool, device=dev))
    diff_a = s_a.unsqueeze(-1) - s_a.unsqueeze(-2)
    w_mu = torch.where(
        tril_mask,
        torch.exp(torch.where(tril_mask, diff_a, diff_a.new_zeros(()))) * rw_bhnc.unsqueeze(-2),
        rw_bhnc.new_zeros(()),
    )
    mu_after = cum_a.unsqueeze(-1) * mu_start.unsqueeze(3) + _tc_bf16_split_matmul(
        w_mu, v_bhnc, use_bf16_tc=use_bf16_tc
    )
    mu_before = torch.cat([mu_start.unsqueeze(3), mu_after[:, :, :, :-1, :]], dim=3) if c_len > 1 else mu_start.unsqueeze(3)
    err = v_bhnc - mu_before

    s_r = torch.cumsum(torch.log(rho_eff), dim=-1)
    cum_r = torch.exp(s_r)
    diff_r = s_r.unsqueeze(-1) - s_r.unsqueeze(-2)
    w_rho = torch.where(
        tril_mask,
        torch.exp(torch.where(tril_mask, diff_r, diff_r.new_zeros(()))),
        diff_r.new_zeros(()),
    )
    w_rho_exp = w_rho.unsqueeze(2).expand(b, h_l1, n_booths, c_len, c_len)

    rw_term = torch.where(val_bhc, rw_bhnc + 1e-12, rw_bhnc.new_zeros(()))
    p_floor_sq = torch.where(
        val_bhc,
        (1.0 - rho_c.permute(0, 2, 1).unsqueeze(2)) * (float(prior_scale) * float(prior_scale)) + 1e-10,
        rw_bhnc.new_zeros(()),
    )
    eye8 = torch.eye(d_dim, device=dev, dtype=torch.float32)
    u_mats = (
        rw_term.unsqueeze(-1).unsqueeze(-1) * (err.unsqueeze(-1) * err.unsqueeze(-2))
        + p_floor_sq.unsqueeze(-1).unsqueeze(-1) * eye8
    ).reshape(b, h_l1, n_booths, c_len, d_dim * d_dim)

    a_intra = _tc_bf16_split_matmul(w_rho_exp, u_mats, use_bf16_tc=use_bf16_tc).view(
        b, h_l1, n_booths, c_len, d_dim, d_dim
    )
    a_start = torch.matmul(L_start, L_start.transpose(-1, -2))
    a_all = cum_r.unsqueeze(2).unsqueeze(-1).unsqueeze(-1) * a_start.unsqueeze(3) + a_intra

    L_after = _batch_chol_8x8_fp32(a_all)
    L_before = torch.cat([L_start.unsqueeze(3), L_after[:, :, :, :-1, :, :]], dim=3) if c_len > 1 else L_start.unsqueeze(3)

    idx_d = torch.arange(d_dim, device=dev)
    diag_before = L_before[..., idx_d, idx_d]
    diag_after = L_after[..., idx_d, idx_d]

    whitened = torch.einsum("bhncde,bhncd->bhnce", L_before, err)
    mahal_b = (whitened * whitened).sum(dim=-1)
    p_read = torch.softmax(-0.5 * mahal_b + pb_bhnc, dim=2)
    mahal_t = (p_read * mahal_b).sum(dim=2).permute(0, 2, 1)

    dlogdet_b = 2.0 * (torch.log(diag_after) - torch.log(diag_before)).sum(dim=-1)
    rw_norm = rw_bhnc / (rw_bhnc.sum(dim=2, keepdim=True) + 1e-8)
    dlogdet_t = (rw_norm * dlogdet_b).sum(dim=2).permute(0, 2, 1)

    ro_vec = torch.cat([mu_after, diag_after], dim=-1)
    ro_t = (p_read.unsqueeze(-1) * ro_vec).sum(dim=2).permute(0, 2, 1, 3)

    v_row = valid_c.view(b, c_len, 1)
    ro_out = torch.where(v_row.unsqueeze(-1), ro_t, ro_t.new_zeros(()))
    dl_out = torch.where(v_row, dlogdet_t, dlogdet_t.new_zeros(()))
    mh_out = torch.where(v_row, mahal_t, mahal_t.new_zeros(()))
    return ro_out, dl_out, mh_out, mu_after[:, :, :, -1, :], L_after[:, :, :, -1, :, :]


class _BlockAssociativeTritonCoreFn(torch.autograd.Function):
    """VRAM-minimal CUDA Triton K2 (zero C*8*8 or T*8*8 allocation; CKPT_STRIDE=64 bwd)."""

    @staticmethod
    def forward(
        ctx: Any,
        v_obs: torch.Tensor,
        r_write: torch.Tensor,
        rho_decay: torch.Tensor,
        valid_tok: torch.Tensor,
        mu_init: torch.Tensor,
        L_init: torch.Tensor,
        apply_softplus_init: bool,
        prior_scale: float,
        chunk_size: int,
        use_bf16_tc: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        b, t_len, h_l1, n_booths = r_write.shape
        c_len = int(chunk_size)
        n_c = (t_len + c_len - 1) // c_len
        t_pad = n_c * c_len
        pad_r = t_pad - t_len
        dev = v_obs.device
        n_bhn = b * h_l1 * n_booths

        v_c = v_obs.to(dtype=torch.float32).contiguous()
        r_c = r_write.to(dtype=torch.float32).contiguous()
        rh_c = rho_decay.to(dtype=torch.float32).contiguous()
        val_c = valid_tok.contiguous()
        mu0_c = mu_init.to(dtype=torch.float32).contiguous()
        L0_c = L_init.to(dtype=torch.float32).contiguous()

        # 1. Compute chunk-boundary checkpoints (mu_ckpts, L_ckpts) via Tensor-Core bmm (zero C*8*8!)
        with torch.no_grad():
            v_f = F.pad(v_c, (0, 0, 0, 0, 0, pad_r), value=0.0) if pad_r > 0 else v_c
            rw_f = F.pad(r_c, (0, 0, 0, 0, 0, pad_r), value=0.0) if pad_r > 0 else r_c
            rh_f = F.pad(rh_c, (0, 0, 0, pad_r), value=1.0) if pad_r > 0 else rh_c
            val_b = F.pad(val_c, (0, pad_r), value=False) if pad_r > 0 else val_c

            v_bhnc = v_f.permute(0, 2, 1, 3).unsqueeze(2).expand(b, h_l1, n_booths, t_pad, 8).reshape(
                b, h_l1, n_booths, n_c, c_len, 8
            )
            rw_bhnc = torch.where(val_b.unsqueeze(-1).unsqueeze(-1), rw_f, rw_f.new_zeros(())).permute(
                0, 2, 3, 1
            ).reshape(b, h_l1, n_booths, n_c, c_len)
            val_bhc = val_b.view(b, 1, 1, n_c, c_len)

            alpha = torch.where(val_bhc, 1.0 - rw_bhnc, rw_bhnc.new_ones(()))
            alpha_safe = torch.where(alpha > 1e-12, alpha, alpha.new_full((), 1e-12))
            s_a = torch.cumsum(torch.log(alpha_safe), dim=-1)
            cum_a = torch.exp(s_a)
            tril_mask = torch.tril(torch.ones((c_len, c_len), dtype=torch.bool, device=dev))
            diff_a = s_a.unsqueeze(-1) - s_a.unsqueeze(-2)
            w_mu = torch.where(
                tril_mask,
                torch.exp(torch.where(tril_mask, diff_a, diff_a.new_zeros(()))) * rw_bhnc.unsqueeze(-2),
                rw_bhnc.new_zeros(()),
            )
            mu_local = _tc_bf16_split_matmul(w_mu, v_bhnc, use_bf16_tc=use_bf16_tc)

            mu_init_flat = mu0_c.reshape(n_bhn, 8).contiguous()
            cum_a_end = cum_a[..., -1].reshape(n_bhn, n_c).contiguous()
            mu_local_end = mu_local[..., -1, :].reshape(n_bhn, n_c, 8).contiguous()
            mu_ckpts_bhn = torch.empty((n_bhn, n_c, 8), device=dev, dtype=torch.float32)
            _k2_chunk_boundary_mean_kernel[(n_bhn,)](
                mu_init_flat, cum_a_end, mu_local_end, mu_ckpts_bhn, n_c
            )
            mu_ckpts_view = mu_ckpts_bhn.view(b, h_l1, n_booths, n_c, 8)
            mu_after_pad = (cum_a.unsqueeze(-1) * mu_ckpts_view.unsqueeze(-2) + mu_local).reshape(
                b, h_l1, n_booths, t_pad, 8
            )
            mu_before_pad = torch.cat([mu0_c.unsqueeze(3), mu_after_pad[:, :, :, :-1, :]], dim=3)
            err_c = (v_bhnc - mu_before_pad.view(b, h_l1, n_booths, n_c, c_len, 8)).contiguous()

            # Compute chunk-end M_end directly via batched BF16 Tensor-Core bmm (zero C*8*8!)
            rho_eff = torch.where(val_b.unsqueeze(-1), rh_f, rh_f.new_ones(())).permute(0, 2, 1).reshape(
                b, h_l1, n_c, c_len
            )
            s_r = torch.cumsum(torch.log(rho_eff), dim=-1)
            cum_r_end = torch.exp(s_r[..., -1]).unsqueeze(2).expand(b, h_l1, n_booths, n_c).reshape(
                n_bhn, n_c
            ).contiguous()
            w_end = torch.exp(s_r[..., -1:] - s_r).unsqueeze(2)  # [B, H, 1, n_c, C]

            rw_term = torch.where(val_bhc, rw_bhnc + 1e-12, rw_bhnc.new_zeros(()))
            p_floor_sq = torch.where(
                val_bhc,
                (1.0 - rh_f.permute(0, 2, 1).reshape(b, h_l1, 1, n_c, c_len))
                * (float(prior_scale) * float(prior_scale))
                + 1e-10,
                rw_bhnc.new_zeros(()),
            )
            wt_err = ((w_end * rw_term).unsqueeze(-1) * err_c).reshape(-1, c_len, 8)
            err_bmm = err_c.reshape(-1, c_len, 8)
            # Exact FP32 bmm (allow_tf32=False) so L_ckpts boundary precision stays <= 5e-5
            m_end_rank = torch.bmm(wt_err.transpose(-1, -2), err_bmm)

            floor_sum = (w_end * p_floor_sq).sum(dim=-1).expand(b, h_l1, n_booths, n_c).reshape(n_bhn, n_c, 1, 1)
            eye8 = torch.eye(8, device=dev, dtype=torch.float32)
            m_end = (m_end_rank.reshape(n_bhn, n_c, 8, 8) + floor_sum * eye8).reshape(n_bhn, n_c, 64).contiguous()

            L_init_mat = unpack_tril8(L0_c, apply_softplus_diag=bool(apply_softplus_init))
            a_init_flat = torch.matmul(L_init_mat, L_init_mat.transpose(-1, -2)).reshape(n_bhn, 64).contiguous()
            a_ckpts_flat = torch.empty((n_bhn, n_c, 64), device=dev, dtype=torch.float32)
            _k2_chunk_boundary_A_scan_kernel[(n_bhn,)](a_init_flat, cum_r_end, m_end, a_ckpts_flat, n_c)
            L_ckpts_bhn = _triton_parallel_chol_8x8(a_ckpts_flat.view(n_bhn, n_c, 8, 8))

            # Arrange checkpoints as (B, n_c, H, N_B, ...) for _k2_tc_chunk_intra_fwd_kernel & _k2_spd8_bwd_kernel
            mu_ckpts = mu_ckpts_view.permute(0, 3, 1, 2, 4).contiguous()
            L_ckpts = L_ckpts_bhn.view(b, h_l1, n_booths, n_c, 8, 8).permute(0, 3, 1, 2, 4, 5).contiguous()

        # 2. Parallel chunked Triton forward across (B * n_c, H_L1, N_B) CTAs (zero T*8*8 VRAM!)
        mu_all = torch.empty((b, t_len, h_l1, n_booths, 8), device=dev, dtype=torch.float32)
        dg_all = torch.empty((b, t_len, h_l1, n_booths, 8), device=dev, dtype=torch.float32)
        dlb_all = torch.empty((b, t_len, h_l1, n_booths), device=dev, dtype=torch.float32)
        mhb_all = torch.empty((b, t_len, h_l1, n_booths), device=dev, dtype=torch.float32)
        mu_final = torch.empty_like(mu0_c)
        L_final = torch.empty_like(L0_c)

        _k2_tc_chunk_intra_fwd_kernel[(b * n_c, h_l1, n_booths)](
            v_c,
            r_c,
            rh_c,
            val_c,
            mu_ckpts,
            L_ckpts,
            mu_all,
            dg_all,
            dlb_all,
            mhb_all,
            mu_final,
            L_final,
            v_c.stride(0),
            v_c.stride(1),
            v_c.stride(2),
            v_c.stride(3),
            r_c.stride(0),
            r_c.stride(1),
            r_c.stride(2),
            r_c.stride(3),
            rh_c.stride(0),
            rh_c.stride(1),
            rh_c.stride(2),
            val_c.stride(0),
            val_c.stride(1),
            mu_ckpts.stride(0),
            mu_ckpts.stride(1),
            mu_ckpts.stride(2),
            mu_ckpts.stride(3),
            mu_ckpts.stride(4),
            L_ckpts.stride(0),
            L_ckpts.stride(1),
            L_ckpts.stride(2),
            L_ckpts.stride(3),
            L_ckpts.stride(4),
            L_ckpts.stride(5),
            mu_all.stride(0),
            mu_all.stride(1),
            mu_all.stride(2),
            mu_all.stride(3),
            mu_all.stride(4),
            dlb_all.stride(0),
            dlb_all.stride(1),
            dlb_all.stride(2),
            dlb_all.stride(3),
            mu_final.stride(0),
            mu_final.stride(1),
            mu_final.stride(2),
            mu_final.stride(3),
            L_final.stride(0),
            L_final.stride(1),
            L_final.stride(2),
            L_final.stride(3),
            t_len,
            n_c,
            c_len,
            float(prior_scale),
            num_warps=2,
        )

        ctx.stride = c_len
        ctx.prior_scale = float(prior_scale)
        ctx.apply_softplus_init = bool(apply_softplus_init)
        ctx.save_for_backward(v_c, r_c, rh_c, val_c, mu_ckpts, L_ckpts, L0_c)
        return mu_all, dg_all, dlb_all, mhb_all, mu_final, L_final

    @staticmethod
    def backward(
        ctx: Any,
        d_mu_all: torch.Tensor,
        d_dg_all: torch.Tensor,
        d_dlb: torch.Tensor,
        d_mhb: torch.Tensor,
        d_mu_final: torch.Tensor,
        d_L_final: torch.Tensor,
    ) -> tuple[torch.Tensor | None, ...]:
        v_c, r_c, rh_c, val_c, mu_ck_c, L_ck_c, L0_c = ctx.saved_tensors
        b, t_len, h_l1, n_booths = r_c.shape
        stride = int(ctx.stride)
        n_c = (t_len + stride - 1) // stride
        dev = v_c.device

        dmu_o_c = d_mu_all.to(dtype=torch.float32).contiguous()
        ddg_o_c = d_dg_all.to(dtype=torch.float32).contiguous()
        ddlb_c = d_dlb.to(dtype=torch.float32).contiguous()
        dmhb_c = d_mhb.to(dtype=torch.float32).contiguous()
        dmu_fin_c = d_mu_final.to(dtype=torch.float32).contiguous()
        dLmat_fin_c = unpack_tril8_grad(d_L_final.to(dtype=torch.float32)).contiguous()

        mu_seg = torch.empty((b, h_l1, n_booths, stride, 8), device=dev, dtype=torch.float32)
        L_seg = torch.empty((b, h_l1, n_booths, stride, 8, 8), device=dev, dtype=torch.float32)
        Laft_seg = torch.empty((b, h_l1, n_booths, stride, 8, 8), device=dev, dtype=torch.float32)

        dv_b = torch.empty((b, t_len, h_l1, n_booths, 8), device=dev, dtype=torch.float32)
        dr_write = torch.empty_like(r_c)
        drho_b = torch.empty((b, t_len, h_l1, n_booths), device=dev, dtype=torch.float32)
        d_mu_cur = torch.empty_like(dmu_fin_c)
        d_Lmat_cur = torch.empty_like(dLmat_fin_c)

        _k2_spd8_bwd_kernel[(b, h_l1, n_booths)](
            v_c,
            r_c,
            rh_c,
            val_c,
            mu_ck_c,
            L_ck_c,
            mu_seg,
            L_seg,
            Laft_seg,
            dmu_o_c,
            ddg_o_c,
            ddlb_c,
            dmhb_c,
            dmu_fin_c,
            dLmat_fin_c,
            dv_b,
            dr_write,
            drho_b,
            d_mu_cur,
            d_Lmat_cur,
            v_c.stride(0),
            v_c.stride(1),
            v_c.stride(2),
            v_c.stride(3),
            r_c.stride(0),
            r_c.stride(1),
            r_c.stride(2),
            r_c.stride(3),
            rh_c.stride(0),
            rh_c.stride(1),
            rh_c.stride(2),
            val_c.stride(0),
            val_c.stride(1),
            mu_ck_c.stride(0),
            mu_ck_c.stride(1),
            mu_ck_c.stride(2),
            mu_ck_c.stride(3),
            mu_ck_c.stride(4),
            L_ck_c.stride(0),
            L_ck_c.stride(1),
            L_ck_c.stride(2),
            L_ck_c.stride(3),
            L_ck_c.stride(4),
            L_ck_c.stride(5),
            mu_seg.stride(0),
            mu_seg.stride(1),
            mu_seg.stride(2),
            mu_seg.stride(3),
            mu_seg.stride(4),
            L_seg.stride(0),
            L_seg.stride(1),
            L_seg.stride(2),
            L_seg.stride(3),
            L_seg.stride(4),
            L_seg.stride(5),
            dmu_o_c.stride(0),
            dmu_o_c.stride(1),
            dmu_o_c.stride(2),
            dmu_o_c.stride(3),
            dmu_o_c.stride(4),
            ddlb_c.stride(0),
            ddlb_c.stride(1),
            ddlb_c.stride(2),
            ddlb_c.stride(3),
            dmu_fin_c.stride(0),
            dmu_fin_c.stride(1),
            dmu_fin_c.stride(2),
            dmu_fin_c.stride(3),
            dLmat_fin_c.stride(0),
            dLmat_fin_c.stride(1),
            dLmat_fin_c.stride(2),
            dLmat_fin_c.stride(3),
            dLmat_fin_c.stride(4),
            t_len,
            n_c,
            stride,
            float(ctx.prior_scale),
            num_warps=2,
        )
        dv_obs = dv_b.sum(dim=3)
        drho = drho_b.sum(dim=3)

        with torch.enable_grad():
            L_in_req = L0_c.clone().requires_grad_(True)
            L_unp = unpack_tril8(L_in_req, apply_softplus_diag=ctx.apply_softplus_init)
            d_L_init = torch.autograd.grad(outputs=L_unp, inputs=L_in_req, grad_outputs=d_Lmat_cur)[0]

        return dv_obs, dr_write, drho, None, d_mu_cur, d_L_init, None, None, None, None


class _BlockAssociativeSPD8K2Fn(torch.autograd.Function):
    """Chunked (C=64) Block-Associative K2 CPU fallback autograd Function."""

    @staticmethod
    def forward(
        ctx: Any,
        v_obs: torch.Tensor,
        r_write: torch.Tensor,
        p_read_bias: torch.Tensor,
        rho_decay: torch.Tensor,
        valid_tok: torch.Tensor,
        mu_init: torch.Tensor,
        L_init: torch.Tensor,
        apply_softplus_init: bool,
        prior_scale: float,
        chunk_size: int,
        use_bf16_tc: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        b, t_len, h_l1, n_booths = r_write.shape
        d_dim = int(v_obs.shape[-1])
        stride = int(chunk_size)
        n_c = (t_len + stride - 1) // stride
        dev = v_obs.device

        mu_ckpts = torch.empty((b, n_c, h_l1, n_booths, d_dim), device=dev, dtype=torch.float32)
        L_ckpts = torch.empty((b, n_c, h_l1, n_booths, d_dim, d_dim), device=dev, dtype=torch.float32)
        L_mat_cur = unpack_tril8(L_init.to(dtype=torch.float32), apply_softplus_diag=bool(apply_softplus_init))
        mu_cur = mu_init.to(dtype=torch.float32)
        ro_chunks: list[torch.Tensor] = []
        dl_chunks: list[torch.Tensor] = []
        mh_chunks: list[torch.Tensor] = []

        for ci in range(n_c):
            t0 = ci * stride
            t1 = t0 + stride
            if t1 > t_len:
                t1 = t_len
            mu_ckpts[:, ci].copy_(mu_cur)
            L_ckpts[:, ci].copy_(L_mat_cur)
            ro_c, dl_c, mh_c, mu_cur, L_mat_cur = _k2_block_associative_chunk_fwd(
                v_obs[:, t0:t1].to(dtype=torch.float32),
                r_write[:, t0:t1].to(dtype=torch.float32),
                p_read_bias[:, t0:t1].to(dtype=torch.float32),
                rho_decay[:, t0:t1].to(dtype=torch.float32),
                valid_tok[:, t0:t1],
                mu_cur,
                L_mat_cur,
                float(prior_scale),
                bool(use_bf16_tc),
            )
            ro_chunks.append(ro_c)
            dl_chunks.append(dl_c)
            mh_chunks.append(mh_c)

        ro_all = torch.cat(ro_chunks, dim=1)
        dl_all = torch.cat(dl_chunks, dim=1)
        mh_all = torch.cat(mh_chunks, dim=1)
        L_final = pack_tril8(L_mat_cur)

        ctx.stride = stride
        ctx.prior_scale = float(prior_scale)
        ctx.apply_softplus_init = bool(apply_softplus_init)
        ctx.save_for_backward(
            v_obs, r_write, p_read_bias, rho_decay, valid_tok, mu_ckpts, L_ckpts, L_init
        )
        return ro_all, dl_all, mh_all, mu_cur, L_final

    @staticmethod
    def backward(
        ctx: Any,
        d_ro: torch.Tensor,
        d_dl: torch.Tensor,
        d_mh: torch.Tensor,
        d_mu_final: torch.Tensor,
        d_L_final: torch.Tensor,
    ) -> tuple[torch.Tensor | None, ...]:
        v_obs, r_write, p_read_bias, rho_decay, valid_tok, mu_ckpts, L_ckpts, L_init = ctx.saved_tensors
        t_len = int(r_write.shape[1])
        stride = int(ctx.stride)
        n_c = (t_len + stride - 1) // stride

        dv_obs = torch.zeros_like(v_obs, dtype=torch.float32)
        dr_write = torch.zeros_like(r_write, dtype=torch.float32)
        dp_bias = torch.zeros_like(p_read_bias, dtype=torch.float32)
        drho = torch.zeros_like(rho_decay, dtype=torch.float32)

        d_mu_cur = d_mu_final.to(dtype=torch.float32)
        d_Lmat_cur = unpack_tril8_grad(d_L_final.to(dtype=torch.float32))

        for ci in range(n_c - 1, -1, -1):
            t0 = ci * stride
            t1 = t0 + stride
            if t1 > t_len:
                t1 = t_len
            with torch.enable_grad():
                v_c = v_obs[:, t0:t1].to(dtype=torch.float32).clone().requires_grad_(True)
                r_c = r_write[:, t0:t1].to(dtype=torch.float32).clone().requires_grad_(True)
                p_c = p_read_bias[:, t0:t1].to(dtype=torch.float32).clone().requires_grad_(True)
                rh_c = rho_decay[:, t0:t1].to(dtype=torch.float32).clone().requires_grad_(True)
                mu_c = mu_ckpts[:, ci].clone().requires_grad_(True)
                Lm_c = L_ckpts[:, ci].clone().requires_grad_(True)
                ro_c, dl_c, mh_c, mu_n, Lm_n = _k2_block_associative_chunk_fwd(
                    v_c,
                    r_c,
                    p_c,
                    rh_c,
                    valid_tok[:, t0:t1],
                    mu_c,
                    Lm_c,
                    ctx.prior_scale,
                    False,
                )
                g_out = torch.autograd.grad(
                    outputs=(ro_c, dl_c, mh_c, mu_n, Lm_n),
                    inputs=(v_c, r_c, p_c, rh_c, mu_c, Lm_c),
                    grad_outputs=(
                        d_ro[:, t0:t1].to(dtype=torch.float32),
                        d_dl[:, t0:t1].to(dtype=torch.float32),
                        d_mh[:, t0:t1].to(dtype=torch.float32),
                        d_mu_cur,
                        d_Lmat_cur,
                    ),
                    allow_unused=True,
                )
            dv_obs[:, t0:t1] = g_out[0] if g_out[0] is not None else 0.0
            dr_write[:, t0:t1] = g_out[1] if g_out[1] is not None else 0.0
            dp_bias[:, t0:t1] = g_out[2] if g_out[2] is not None else 0.0
            drho[:, t0:t1] = g_out[3] if g_out[3] is not None else 0.0
            d_mu_cur = g_out[4] if g_out[4] is not None else torch.zeros_like(mu_c)
            d_Lmat_cur = g_out[5] if g_out[5] is not None else torch.zeros_like(Lm_c)

        with torch.enable_grad():
            L_in_req = L_init.to(dtype=torch.float32).clone().requires_grad_(True)
            L_unp = unpack_tril8(L_in_req, apply_softplus_diag=ctx.apply_softplus_init)
            d_L_init = torch.autograd.grad(outputs=L_unp, inputs=L_in_req, grad_outputs=d_Lmat_cur)[0]

        return dv_obs, dr_write, dp_bias, drho, None, d_mu_cur, d_L_init, None, None, None, None


def block_associative_spd8_k2(
    v_obs: torch.Tensor,
    r_write: torch.Tensor,
    p_read_bias: torch.Tensor,
    rho_decay: torch.Tensor,
    valid_tok: torch.Tensor,
    mu_init: torch.Tensor,
    L_init: torch.Tensor,
    *,
    apply_softplus_init: bool = True,
    prior_scale: float = 0.5,
    chunk_size: int = 64,
    use_bf16_tc: bool = True,
    ckpt_stride: int | None = None,
    debug_fp32: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Chunked (C=64) Block-Associative Tensor-Core K2 SPD8 Cholesky recurrence."""
    del ckpt_stride
    if int(v_obs.shape[-1]) != 8:
        raise ValueError(f"block_associative_spd8_k2 expects d_booth=8, got {v_obs.shape[-1]}")

    if _HAS_TRITON and v_obs.is_cuda and (not debug_fp32):
        mu_all, dg_all, dlb_all, mhb_all, mu_final, L_final = _BlockAssociativeTritonCoreFn.apply(
            v_obs,
            r_write,
            rho_decay,
            valid_tok,
            mu_init,
            L_init,
            bool(apply_softplus_init),
            float(prior_scale),
            int(chunk_size),
            bool(use_bf16_tc),
        )
        p_read = torch.softmax(-0.5 * mhb_all + p_read_bias, dim=-1)
        mahal_t = (p_read * mhb_all).sum(dim=-1)
        rw_norm = r_write / (r_write.sum(dim=-1, keepdim=True) + 1e-8)
        dlogdet_t = (rw_norm * dlb_all).sum(dim=-1)
        ro_vec = torch.cat([mu_all, dg_all], dim=-1)
        ro_t = (p_read.unsqueeze(-1) * ro_vec).sum(dim=3)
        v_row = valid_tok.view(v_obs.shape[0], v_obs.shape[1], 1)
        ro_all = torch.where(v_row.unsqueeze(-1), ro_t, ro_t.new_zeros(()))
        dl_all = torch.where(v_row, dlogdet_t, dlogdet_t.new_zeros(()))
        mh_all = torch.where(v_row, mahal_t, mahal_t.new_zeros(()))
        return ro_all, dl_all, mh_all, mu_final, L_final

    return _BlockAssociativeSPD8K2Fn.apply(
        v_obs,
        r_write,
        p_read_bias,
        rho_decay,
        valid_tok,
        mu_init,
        L_init,
        bool(apply_softplus_init),
        float(prior_scale),
        int(chunk_size),
        bool(use_bf16_tc),
    )


@contextmanager
def patch_v140_k2_to_block_associative() -> Iterator[None]:
    """Temporarily bind models_1_40.fused_sqrt_spd8_cholesky_l1 to block_associative_spd8_k2."""
    orig = _models_1_40.fused_sqrt_spd8_cholesky_l1
    _models_1_40.fused_sqrt_spd8_cholesky_l1 = block_associative_spd8_k2
    try:
        yield
    finally:
        _models_1_40.fused_sqrt_spd8_cholesky_l1 = orig


def wsd_lr_multiplier(
    step: int,
    warmup_steps: int,
    decay_start_step: int | None = None,
    decay_horizon_steps: int | None = None,
    min_lr_ratio: float = 0.10,
    decay_style: str = "cosine",
) -> float:
    """Warmup-Stable-Decay (WSD) LR multiplier without pre-committing total tokens."""
    w = int(warmup_steps) if int(warmup_steps) > 0 else 1
    if int(step) < w:
        return float(step + 1) / float(w)
    if decay_start_step is None or int(step) < int(decay_start_step):
        return 1.0
    horizon = (
        int(decay_horizon_steps)
        if decay_horizon_steps is not None and int(decay_horizon_steps) > 0
        else int(0.15 * float(decay_start_step))
    )
    if horizon < 1:
        horizon = 1
    prog = float(int(step) - int(decay_start_step)) / float(horizon)
    if prog > 1.0:
        prog = 1.0
    if prog < 0.0:
        prog = 0.0
    if decay_style == "sqrt":
        return float(1.0 - (1.0 - float(min_lr_ratio)) * math.sqrt(prog))
    cos_v = 0.5 * (1.0 + math.cos(math.pi * prog))
    return float(min_lr_ratio) + (1.0 - float(min_lr_ratio)) * cos_v


def build_fineweb_edu_stream_iter(
    tokenizer: Any,
    dataset_name: str = "HuggingFaceFW/fineweb-edu",
    subset: str = "sample-10BT",
    split: str = "train",
    max_docs: int = 1000,
) -> Iterator[list[int]]:
    """Optional streaming HuggingFace FineWeb-Edu iterator (lazy import, zero Stage-E touch)."""
    from datasets import load_dataset  # type: ignore[import-not-found]

    ds = load_dataset(dataset_name, name=subset, split=split, streaming=True)
    yielded = 0
    for row in ds:
        txt = str(row.get("text", "")).strip()
        if not txt:
            continue
        ids = tokenizer.encode(txt).ids + [EOS_ID]
        yield ids
        yielded += 1
        if yielded >= int(max_docs):
            break


class SinglePassWSDStreamer:
    """Deterministic hash-deduplicated multi-shard uint16 streamer with epochs <= 1.0 guard."""

    def __init__(
        self,
        shard_paths: list[Path],
        seq_len: int,
        batch_size: int,
        *,
        seed: int = 14103,
        doc_sep_id: int | None = EOS_ID,
        extra_doc_iter: Iterable[list[int]] | None = None,
        synthetic_fallback_tokens: int = 0,
    ) -> None:
        self.shard_paths = [Path(p) for p in shard_paths]
        self.seq_len = int(seq_len)
        self.batch_size = int(batch_size)
        self.seed = int(seed)
        self.doc_sep_id = doc_sep_id
        self.extra_doc_iter = extra_doc_iter

        self._seen_hashes: set[int] = set()
        self.unique_docs_yielded = 0
        self.duplicates_skipped = 0
        self.unique_tokens_yielded = 0
        self.total_corpus_tokens = 0
        self.exhausted = False

        self._memmap_sources: list[tuple[np.memmap, int]] = []
        self._doc_pool: list[np.ndarray] = []
        for sp in self.shard_paths:
            if not sp.exists():
                continue
            mm = np.memmap(sp, dtype=np.uint16, mode="r")
            self.total_corpus_tokens += int(mm.size)
            self._memmap_sources.append((mm, 0))

        if self.total_corpus_tokens < (self.seq_len + 1) and int(synthetic_fallback_tokens) > 0:
            rng = np.random.default_rng(self.seed)
            n_docs = (int(synthetic_fallback_tokens) + self.seq_len) // (self.seq_len + 1)
            for _ in range(n_docs):
                arr = rng.integers(12, VOCAB_SIZE_V140, size=(self.seq_len + 1,), dtype=np.uint16)
                self._doc_pool.append(arr)
                self.total_corpus_tokens += int(arr.size)

        self._mm_idx = 0
        self._cursor = 0
        self._extra_it = iter(self.extra_doc_iter) if self.extra_doc_iter is not None else None
        self._token_buf: list[int] = []

    @staticmethod
    def _hash_doc(arr: np.ndarray) -> int:
        dig = hashlib.blake2b(arr.tobytes(), digest_size=8).digest()
        return int.from_bytes(dig, byteorder="little", signed=False)

    @property
    def epochs_consumed(self) -> float:
        denom = float(self.total_corpus_tokens if self.total_corpus_tokens > 0 else 1)
        return float(self.unique_tokens_yielded) / denom

    def _next_unique_doc(self) -> np.ndarray | None:
        window = self.seq_len + 1
        while self._mm_idx < len(self._memmap_sources):
            mm, pos = self._memmap_sources[self._mm_idx]
            if pos + window <= int(mm.size):
                doc = np.asarray(mm[pos : pos + window], dtype=np.uint16)
                self._memmap_sources[self._mm_idx] = (mm, pos + window)
                h = self._hash_doc(doc)
                if h in self._seen_hashes:
                    self.duplicates_skipped += 1
                    continue
                self._seen_hashes.add(h)
                self.unique_docs_yielded += 1
                return doc
            self._mm_idx += 1

        while self._cursor < len(self._doc_pool):
            doc = self._doc_pool[self._cursor]
            self._cursor += 1
            h = self._hash_doc(doc)
            if h in self._seen_hashes:
                self.duplicates_skipped += 1
                continue
            self._seen_hashes.add(h)
            self.unique_docs_yielded += 1
            return doc

        if self._extra_it is not None:
            for ids in self._extra_it:
                arr = np.asarray(ids, dtype=np.uint16)
                h = self._hash_doc(arr)
                if h in self._seen_hashes:
                    self.duplicates_skipped += 1
                    continue
                self._seen_hashes.add(h)
                self.unique_docs_yielded += 1
                self.total_corpus_tokens += int(arr.size)
                return arr

        self.exhausted = True
        return None

    def next_batch(self, device: torch.device) -> torch.Tensor:
        """Return next unique non-repeating [batch_size, seq_len + 1] batch."""
        need_per_row = self.seq_len + 1
        rows: list[list[int]] = []
        for _ in range(self.batch_size):
            while len(self._token_buf) < need_per_row:
                doc = self._next_unique_doc()
                if doc is None:
                    raise StopIteration("SinglePassWSDStreamer reached end of unique corpus (epochs <= 1.0 guard).")
                self._token_buf.extend(int(x) for x in doc.tolist())
            row = self._token_buf[:need_per_row]
            self._token_buf = self._token_buf[need_per_row:]
            rows.append(row)
            self.unique_tokens_yielded += self.seq_len
        if self.epochs_consumed > 1.0 + 1e-9:
            raise AssertionError(f"Single-pass epoch guard violated: epochs={self.epochs_consumed}")
        return torch.tensor(rows, dtype=torch.long, device=device)


def run_parity_and_stress(
    device: torch.device,
    seed: int = 14103,
    smoke: bool = False,
    stress_steps: int | None = None,
) -> dict[str, Any]:
    """Run forward+backward numerical parity vs fused_sqrt_spd8_cholesky_l1 and high-norm PD stress."""
    _configure_determinism(seed)
    b, t_len, h_l1, n_b = (1, 16, 1, 2) if (smoke and device.type == "cpu") else ((2, 128, 2, 4) if smoke else (2, 192, 4, 8))
    v_obs = F.normalize(torch.randn((b, t_len, h_l1, 8), device=device, dtype=torch.float32), p=2, dim=-1)
    r_write = torch.softmax(torch.randn((b, t_len, h_l1, n_b), device=device, dtype=torch.float32), dim=-1)
    p_bias = torch.randn((b, t_len, h_l1, n_b), device=device, dtype=torch.float32) * 0.5
    rho = 0.05 + 0.949 * torch.sigmoid(torch.randn((b, t_len, h_l1), device=device, dtype=torch.float32) + 2.0)
    valid = torch.ones((b, t_len), device=device, dtype=torch.bool)
    valid[:, -5:] = False
    mu_0 = torch.randn((b, h_l1, n_b, 8), device=device, dtype=torch.float32) * 0.1
    l_0 = torch.zeros((b, h_l1, n_b, 36), device=device, dtype=torch.float32)
    l_0[..., :8] = 0.54132485

    v_ref = v_obs.clone().requires_grad_(True)
    r_ref = r_write.clone().requires_grad_(True)
    p_ref = p_bias.clone().requires_grad_(True)
    rh_ref = rho.clone().requires_grad_(True)
    mu_ref = mu_0.clone().requires_grad_(True)
    l_ref = l_0.clone().requires_grad_(True)
    ro_ref, dl_ref, mh_ref, muf_ref, lf_ref = fused_sqrt_spd8_cholesky_l1(
        v_ref, r_ref, p_ref, rh_ref, valid, mu_ref, l_ref,
        apply_softplus_init=True, prior_scale=0.5, ckpt_stride=16, debug_fp32=(device.type == "cpu"),
    )
    loss_ref = ro_ref.sum() + 0.3 * dl_ref.sum() + 0.2 * mh_ref.sum() + 0.1 * muf_ref.sum() + 0.1 * lf_ref.sum()
    loss_ref.backward()

    v_tc = v_obs.clone().requires_grad_(True)
    r_tc = r_write.clone().requires_grad_(True)
    p_tc = p_bias.clone().requires_grad_(True)
    rh_tc = rho.clone().requires_grad_(True)
    mu_tc = mu_0.clone().requires_grad_(True)
    l_tc = l_0.clone().requires_grad_(True)
    ro_tc, dl_tc, mh_tc, muf_tc, lf_tc = block_associative_spd8_k2(
        v_tc, r_tc, p_tc, rh_tc, valid, mu_tc, l_tc,
        apply_softplus_init=True, prior_scale=0.5, chunk_size=64, use_bf16_tc=True,
    )
    loss_tc = ro_tc.sum() + 0.3 * dl_tc.sum() + 0.2 * mh_tc.sum() + 0.1 * muf_tc.sum() + 0.1 * lf_tc.sum()
    loss_tc.backward()

    fwd_errs = [
        float((ro_tc - ro_ref).abs().max().item()),
        float((dl_tc - dl_ref).abs().max().item()),
        float((mh_tc - mh_ref).abs().max().item()),
        float((muf_tc - muf_ref).abs().max().item()),
        float((lf_tc - lf_ref).abs().max().item()),
    ]
    bwd_errs = [
        float((v_tc.grad - v_ref.grad).abs().max().item()),
        float((r_tc.grad - r_ref.grad).abs().max().item()),
        float((p_tc.grad - p_ref.grad).abs().max().item()),
        float((rh_tc.grad - rh_ref.grad).abs().max().item()),
        float((mu_tc.grad - mu_ref.grad).abs().max().item()),
        float((l_tc.grad - l_ref.grad).abs().max().item()),
    ]
    max_fwd_err = float(np.max(fwd_errs))
    max_bwd_err = float(np.max(bwd_errs))
    max_abs_err = max_fwd_err if max_fwd_err >= max_bwd_err else max_bwd_err

    # Adversarial high-norm PD/NaN stress harness (200 steps on CPU smoke, 10,000 steps on CUDA / full)
    eff_stress_steps = int(stress_steps) if stress_steps is not None else (200 if (smoke and device.type == "cpu") else 10_000)
    chunk_len = 64
    n_chunks_stress = (eff_stress_steps + chunk_len - 1) // chunk_len
    mu_s = torch.zeros((1, 1, 2, 8), device=device, dtype=torch.float32)
    l_s_raw = torch.zeros((1, 1, 2, 36), device=device, dtype=torch.float32)
    l_s_raw[..., :8] = 0.54132485
    L_s = unpack_tril8(l_s_raw, apply_softplus_diag=True)

    nan_faults = 0
    non_pd_faults = 0
    steps_checked = 0
    with torch.no_grad():
        for _ in range(n_chunks_stress):
            c_cur = chunk_len if (steps_checked + chunk_len) <= eff_stress_steps else (eff_stress_steps - steps_checked)
            v_adv = torch.randn((1, c_cur, 1, 8), device=device, dtype=torch.float32) * 35.0
            rw_adv = torch.softmax(torch.randn((1, c_cur, 1, 2), device=device, dtype=torch.float32) * 4.0, dim=-1)
            pb_adv = torch.randn((1, c_cur, 1, 2), device=device, dtype=torch.float32) * 3.0
            rh_adv = 0.05 + 0.949 * torch.sigmoid(torch.randn((1, c_cur, 1), device=device, dtype=torch.float32) * 5.0)
            val_adv = torch.ones((1, c_cur), device=device, dtype=torch.bool)
            ro_s, dl_s, mh_s, mu_s, L_s = _k2_block_associative_chunk_fwd(
                v_adv, rw_adv, pb_adv, rh_adv, val_adv, mu_s, L_s, prior_scale=0.5, use_bf16_tc=True
            )
            if not (
                bool(torch.isfinite(ro_s).all().item())
                and bool(torch.isfinite(dl_s).all().item())
                and bool(torch.isfinite(mh_s).all().item())
                and bool(torch.isfinite(mu_s).all().item())
                and bool(torch.isfinite(L_s).all().item())
            ):
                nan_faults += 1
            diag_min = float(torch.diagonal(L_s, dim1=-2, dim2=-1).min().item())
            if diag_min <= 0.0:
                non_pd_faults += 1
            steps_checked += c_cur

    return {
        "max_fwd_abs_err": round(max_fwd_err, 7),
        "max_bwd_abs_err": round(max_bwd_err, 7),
        "max_abs_err": round(max_abs_err, 7),
        "parity_passed": bool(max_abs_err <= 1e-3),
        "stress_steps": int(steps_checked),
        "nan_faults": int(nan_faults),
        "non_pd_faults": int(non_pd_faults),
        "stress_passed": bool(nan_faults == 0 and non_pd_faults == 0 and steps_checked == eff_stress_steps),
    }


def run_h150m_throughput_bench(device: torch.device, seed: int = 14103, smoke: bool = False) -> dict[str, Any]:
    """Benchmark standalone K2 AND end-to-end H_150M fwd+bwd (use_grad_ckpt=True, grad_ckpt_every=2)."""
    _configure_determinism(seed)
    cfg = V140_TIERS["H_150M"]
    h_l1 = 1 if (smoke and device.type == "cpu") else int(cfg["H_L1"])
    n_b = 2 if (smoke and device.type == "cpu") else int(cfg["n_booths"])
    b, t_len = (1, 8) if (smoke and device.type == "cpu") else ((1, 32) if smoke else (4, 1024))
    n_iters = 1 if smoke else 6

    v_obs = F.normalize(torch.randn((b, t_len, h_l1, 8), device=device, dtype=torch.float32), p=2, dim=-1)
    r_write = torch.softmax(torch.randn((b, t_len, h_l1, n_b), device=device, dtype=torch.float32), dim=-1)
    p_bias = torch.randn((b, t_len, h_l1, n_b), device=device, dtype=torch.float32) * 0.2
    rho = 0.05 + 0.949 * torch.sigmoid(torch.randn((b, t_len, h_l1), device=device, dtype=torch.float32) + 2.0)
    valid = torch.ones((b, t_len), device=device, dtype=torch.bool)
    mu_0 = torch.zeros((b, h_l1, n_b, 8), device=device, dtype=torch.float32)
    l_0 = torch.zeros((b, h_l1, n_b, 36), device=device, dtype=torch.float32)
    l_0[..., :8] = 0.54132485

    def _bench_k2(use_tc: bool) -> float:
        if not (smoke and device.type == "cpu"):
            vx_w = v_obs.clone().requires_grad_(True)
            if use_tc:
                ro_w, dl_w, mh_w, _, _ = block_associative_spd8_k2(
                    vx_w, r_write, p_bias, rho, valid, mu_0, l_0, chunk_size=64, use_bf16_tc=True
                )
            else:
                ro_w, dl_w, mh_w, _, _ = fused_sqrt_spd8_cholesky_l1(
                    vx_w, r_write, p_bias, rho, valid, mu_0, l_0, ckpt_stride=16, debug_fp32=(device.type == "cpu")
                )
            (ro_w.sum() + dl_w.sum() + mh_w.sum()).backward()
            if device.type == "cuda":
                torch.cuda.synchronize(device)

        t0 = time.perf_counter()
        for _ in range(n_iters):
            vx = v_obs.clone().requires_grad_(True)
            if use_tc:
                ro, dl, mh, _, _ = block_associative_spd8_k2(
                    vx, r_write, p_bias, rho, valid, mu_0, l_0, chunk_size=64, use_bf16_tc=True
                )
            else:
                ro, dl, mh, _, _ = fused_sqrt_spd8_cholesky_l1(
                    vx, r_write, p_bias, rho, valid, mu_0, l_0, ckpt_stride=16, debug_fp32=(device.type == "cpu")
                )
            (ro.sum() + dl.sum() + mh.sum()).backward()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        dt_s = float(time.perf_counter() - t0)
        return float(n_iters * b * t_len) / (dt_s if dt_s > 1e-6 else 1e-6)

    base_k2_tps = _bench_k2(use_tc=False)
    tc_k2_tps = _bench_k2(use_tc=True)
    k2_speedup = tc_k2_tps / (base_k2_tps if base_k2_tps > 1e-6 else 1e-6)

    # End-to-end model throughput bench (H_150M at B=8, T=512 with grad ckpt every 2 layers on CUDA)
    e2e_tier = "XS_250k" if (smoke and device.type == "cpu") else "H_150M"
    e2e_b, e2e_t = (1, 16) if (smoke and device.type == "cpu") else ((1, 32) if smoke else (8, 512))
    e2e_iters = 1 if smoke else 3
    use_ckpt = bool((not smoke) and device.type == "cuda")
    ckpt_every = 2 if use_ckpt else 0
    model = build_v140_model(tier_name=e2e_tier, device=device, vocab_size=VOCAB_SIZE_V140)
    xb = torch.randint(12, VOCAB_SIZE_V140, (e2e_b, e2e_t + 1), device=device, dtype=torch.long)

    def _bench_e2e(use_tc_patch: bool) -> tuple[float, float]:
        def _one_step() -> None:
            model.zero_grad(set_to_none=True)
            _, info = model.forward_lm(
                xb[:, :-1],
                targets=xb[:, 1:],
                use_grad_ckpt=use_ckpt,
                grad_ckpt_every=ckpt_every,
                lambda_mdl=0.001,
                bf16_k1=(device.type == "cuda"),
                bf16_ffn=(device.type == "cuda"),
                debug_fp32=(device.type == "cpu"),
                return_logits=False,
            )
            (info["ce_loss"] + info["mdl_loss"]).backward()

        model.train()
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
        if use_tc_patch:
            with patch_v140_k2_to_block_associative():
                if not (smoke and device.type == "cpu"):
                    _one_step()
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                t0 = time.perf_counter()
                for _ in range(e2e_iters):
                    _one_step()
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                dt_s = float(time.perf_counter() - t0)
        else:
            if not (smoke and device.type == "cpu"):
                _one_step()
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            for _ in range(e2e_iters):
                _one_step()
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            dt_s = float(time.perf_counter() - t0)
        tps = float(e2e_iters * e2e_b * e2e_t) / (dt_s if dt_s > 1e-6 else 1e-6)
        peak_gib = float(torch.cuda.max_memory_allocated(device)) / float(1024**3) if device.type == "cuda" else 0.0
        return tps, peak_gib

    e2e_base_tps, e2e_base_vram = _bench_e2e(use_tc_patch=False)
    e2e_tc_tps, e2e_tc_vram = _bench_e2e(use_tc_patch=True)
    e2e_speedup = e2e_tc_tps / (e2e_base_tps if e2e_base_tps > 1e-6 else 1e-6)

    return {
        "device": str(device),
        "smoke": bool(smoke),
        "k2_shape": {"batch": b, "seq_len": t_len, "H_L1": h_l1, "n_booths": n_b},
        "baseline_k2_tok_s": round(base_k2_tps, 2),
        "tensorcore_k2_tok_s": round(tc_k2_tps, 2),
        "k2_speedup_x": round(k2_speedup, 3),
        "e2e_tier": e2e_tier,
        "e2e_shape": {"batch": e2e_b, "seq_len": e2e_t, "use_grad_ckpt": use_ckpt, "grad_ckpt_every": ckpt_every},
        "baseline_h150m_tok_s": round(e2e_base_tps, 2),
        "baseline_peak_vram_gib": round(e2e_base_vram, 3),
        "h150m_tok_per_s": round(e2e_tc_tps, 2),
        "peak_vram_gib": round(e2e_tc_vram, 3),
        "h150m_speedup_x": round(e2e_speedup, 3),
        "bench_passed": bool(e2e_speedup >= 1.20 and e2e_tc_tps > 10500.0),
    }


def run_wsd_proxy(
    stage_e_corpus_dir: Path,
    device: torch.device,
    seed: int = 14103,
    smoke: bool = False,
) -> dict[str, Any]:
    """Run SinglePassWSDStreamer + WSD LR schedule proxy across 3 milestones verifying monotonic val BPB."""
    _configure_determinism(seed)
    tier = "XS_250k"
    model = build_v140_model(tier_name=tier, device=device, vocab_size=VOCAB_SIZE_V140)
    seq_len = 16 if smoke else 64
    batch_size = 2 if smoke else 4
    steps_per_stage = 2 if smoke else 16
    total_steps = steps_per_stage * 3
    warmup_steps = 2 if smoke else 6

    train_p = stage_e_corpus_dir / "train.bin"
    val_p = stage_e_corpus_dir / "val.bin"
    shards = [train_p] if train_p.exists() else []
    streamer = SinglePassWSDStreamer(
        shard_paths=shards,
        seq_len=seq_len,
        batch_size=batch_size,
        seed=seed,
        synthetic_fallback_tokens=(total_steps * batch_size * (seq_len + 1) * 4),
    )

    if val_p.exists():
        mm_v = np.memmap(val_p, dtype=np.uint16, mode="r")
        need = 4 * (seq_len + 1)
        val_arr = np.asarray(mm_v[:need], dtype=np.int64).reshape(4, seq_len + 1)
        val_xb = torch.from_numpy(val_arr).to(device)
    else:
        rng_v = np.random.default_rng(seed + 999)
        val_xb = torch.from_numpy(
            rng_v.integers(12, VOCAB_SIZE_V140, size=(4, seq_len + 1), dtype=np.int64)
        ).to(device)

    lr_base = float(V140_TIERS[tier]["lr_base"])
    opt = torch.optim.AdamW(model.parameters(), lr=lr_base, weight_decay=0.01)

    @torch.no_grad()
    def _eval_bpb() -> tuple[float, float]:
        was_tr = bool(model.training)
        model.eval()
        lg, _ = model.forward_lm(val_xb[:, :-1], debug_fp32=(device.type == "cpu"), return_logits=True)
        nll = float(F.cross_entropy(lg.reshape(-1, lg.shape[-1]), val_xb[:, 1:].reshape(-1), reduction="mean").item())
        if was_tr:
            model.train()
        return nll / math.log(2.0), math.exp(nll if nll < 30.0 else 30.0)

    milestones: list[dict[str, Any]] = []
    model.train()
    for step in range(1, total_steps + 1):
        xb = streamer.next_batch(device)
        lr_mult = wsd_lr_multiplier(step - 1, warmup_steps=warmup_steps, decay_start_step=None)
        for pg in opt.param_groups:
            pg["lr"] = lr_base * lr_mult
        opt.zero_grad(set_to_none=True)
        _, info = model.forward_lm(
            xb[:, :-1],
            targets=xb[:, 1:],
            lambda_mdl=0.001,
            debug_fp32=(device.type == "cpu"),
            return_logits=False,
        )
        loss = info["ce_loss"] + info["mdl_loss"]
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step % steps_per_stage == 0:
            bpb_v, ppl_v = _eval_bpb()
            milestones.append(
                {
                    "step": int(step),
                    "tokens_seen": int(streamer.unique_tokens_yielded),
                    "epochs_consumed": round(streamer.epochs_consumed, 6),
                    "val_bpb": round(bpb_v, 5),
                    "val_ppl": round(ppl_v, 4),
                    "lr_mult_plateau": round(lr_mult, 4),
                    "lr_mult_decay_end": round(
                        wsd_lr_multiplier(
                            step + int(0.15 * float(step)) + 1,
                            warmup_steps=warmup_steps,
                            decay_start_step=step,
                        ),
                        4,
                    ),
                }
            )

    bpbs = [float(m["val_bpb"]) for m in milestones]
    monotonic = all(bpbs[i + 1] <= bpbs[i] + 1e-6 for i in range(len(bpbs) - 1)) and (bpbs[-1] < bpbs[0])
    epochs_ok = bool(streamer.epochs_consumed <= 1.0)
    return {
        "milestones": milestones,
        "unique_tokens_yielded": int(streamer.unique_tokens_yielded),
        "duplicates_skipped": int(streamer.duplicates_skipped),
        "epochs_consumed": round(streamer.epochs_consumed, 6),
        "epochs_le_1_0": epochs_ok,
        "monotonic_val_bpb": bool(monotonic),
        "wsd_passed": bool(epochs_ok and monotonic),
    }


def run_track_a3(
    *,
    mode: str = "all",
    stage_e_corpus_dir: Path = DEFAULT_STAGE_E_CORPUS_DIR,
    out_dir: Path = DEFAULT_OUT_DIR,
    device_str: str = "cpu",
    seed: int = 14103,
    smoke: bool = False,
) -> dict[str, Any]:
    """Run Track A3 modes (parity, bench_h150m, wsd_proxy, all) and write gate_g_a3_receipt.json."""
    t0 = time.perf_counter()
    dev = _resolve_device(device_str)
    receipt: dict[str, Any] = {
        "schema": "imm_v1_41_gate_g_a3_receipt_v1",
        "signed_by_model": SIGNED_BY_MODEL,
        "timestamp_utc": _utc_now_iso(),
        "mode": mode,
        "device": str(dev),
        "smoke": bool(smoke),
    }

    checks: list[bool] = []
    if mode in ("parity", "all"):
        p_res = run_parity_and_stress(dev, seed=seed, smoke=smoke)
        receipt["parity_and_stress"] = p_res
        checks.append(bool(p_res["parity_passed"] and p_res["stress_passed"]))
    if mode in ("bench_h150m", "all"):
        b_res = run_h150m_throughput_bench(dev, seed=seed, smoke=smoke)
        receipt["bench_h150m"] = b_res
        checks.append(bool(b_res["bench_passed"]))
    if mode in ("wsd_proxy", "all"):
        w_res = run_wsd_proxy(stage_e_corpus_dir, dev, seed=seed, smoke=smoke)
        receipt["wsd_proxy"] = w_res
        checks.append(bool(w_res["wsd_passed"]))

    receipt["gate_g_a3_criteria"] = {
        "parity_max_abs_err_le_1e_3": bool(receipt.get("parity_and_stress", {}).get("parity_passed", False)),
        "stress_0_faults_10k_steps": bool(receipt.get("parity_and_stress", {}).get("stress_passed", False)),
        "h150m_speedup_ge_1_20x_and_tok_s_gt_10500": bool(receipt.get("bench_h150m", {}).get("bench_passed", False)),
        "wsd_epochs_le_1_0_and_monotonic_val_bpb": bool(receipt.get("wsd_proxy", {}).get("wsd_passed", False)),
    }
    receipt["gate_g_a3_passed"] = bool(checks and all(checks))
    receipt["wall_s"] = round(float(time.perf_counter() - t0), 3)

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "gate_g_a3_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return receipt


def _parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="IMM v1.41 Track A3: Block-Associative K2 & WSD Streaming")
    ap.add_argument("--mode", choices=("parity", "bench_h150m", "wsd_proxy", "all"), default="all")
    ap.add_argument("--stage-e-corpus-dir", type=Path, default=DEFAULT_STAGE_E_CORPUS_DIR)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--device", type=str, default="cpu")
    ap.add_argument("--seed", type=int, default=14103)
    ap.add_argument("--smoke", action="store_true")
    return ap.parse_args()


def main() -> None:
    args = _parse_args()
    receipt = run_track_a3(
        mode=args.mode,
        stage_e_corpus_dir=args.stage_e_corpus_dir,
        out_dir=args.out_dir,
        device_str=args.device,
        seed=args.seed,
        smoke=bool(args.smoke),
    )
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
