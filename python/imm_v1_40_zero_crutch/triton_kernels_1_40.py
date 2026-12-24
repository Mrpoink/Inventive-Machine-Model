"""IMM v1.40 Triton 3.9.0 Kernels (K1, K2, K3) with Exact FP32 CPU/Rematerialized Dispatch.

Zero-Crutch IEEE FP32 architecture:
- K1: fused_chunk_l0_wy_delta (C = 64 chunked Low-Freq SO(2)+WY & FastDelta Triton fwd/bwd, boundary rematerialization)
- K2: fused_sqrt_spd8_cholesky_l1 (Direct FP32 Square-Root Cholesky L_b Triton fwd/bwd, d_booth = 8, n_booths in {8, 16})
- K3: fused_linear_marginal_ce (Tiled power-of-2 BLOCK_D online LSE CE + Marginal Surface Span Loss Triton fwd/bwd)
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

_SPD8_D = 8
_SPD8_PACKED = 36
_TRIL_I: tuple[int, ...] = tuple(i for i in range(_SPD8_D) for j in range(i))
_TRIL_J: tuple[int, ...] = tuple(j for i in range(_SPD8_D) for j in range(i))


@triton.jit
def _tl_maximum_combine(a, b):
    return tl.maximum(a, b)


@triton.jit
def _tl_logsigmoid(x):
    """Overflow-safe logsigmoid in FP32 for all finite x including x = -1000."""
    return tl.where(
        x >= 0.0,
        -tl.log(1.0 + tl.exp(-x)),
        x - tl.log(1.0 + tl.exp(x)),
    )


@triton.jit
def _k1_dot(a, b, USE_BF16_DOT: tl.constexpr):
    """Shared dot helper aligned identically across K1 forward and backward."""
    if USE_BF16_DOT:
        return tl.dot(a.to(tl.bfloat16), b.to(tl.bfloat16)).to(tl.float32)
    return tl.dot(a, b, input_precision="ieee")


# ==============================================================================
# Kernel K1: Fused Chunked C=64 L0 (Low-Freq SO(2)+WY || FastDelta)
# ==============================================================================


@triton.jit
def _k1_rot_fwd_kernel(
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
    """Triton K1 Branch A: Low-Freq SO(2) + Compact-WY forward across C=64 chunks."""
    pid_b = tl.program_id(0)
    pid_h = tl.program_id(1)

    offs_c = tl.arange(0, CHUNK_SIZE)
    offs_d = tl.arange(0, D_HEAD)
    offs_half = tl.arange(0, D_HALF)
    tril_mask = offs_c[:, None] >= offs_c[None, :]
    tril_strict = offs_c[:, None] > offs_c[None, :]

    th = tl.load(Theta_ptr + pid_h * stride_th + offs_half * stride_td).to(tl.float32)

    s_base = pid_b * stride_sb + pid_h * stride_sh
    s_e = tl.load(S_init_ptr + s_base + (2 * offs_half)[:, None] * stride_si + offs_d[None, :] * stride_sj).to(tl.float32)
    s_o = tl.load(S_init_ptr + s_base + (2 * offs_half + 1)[:, None] * stride_si + offs_d[None, :] * stride_sj).to(tl.float32)

    for ci in range(0, n_chunks):
        c_base = pid_b * stride_cb + ci * stride_cc + pid_h * stride_ch
        tl.store(S_ckpt_ptr + c_base + (2 * offs_half)[:, None] * stride_ci + offs_d[None, :] * stride_cj, s_e)
        tl.store(S_ckpt_ptr + c_base + (2 * offs_half + 1)[:, None] * stride_ci + offs_d[None, :] * stride_cj, s_o)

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
        qe = tl.load(Q_ptr + q_base + t_offs[:, None] * stride_qt + (2 * offs_half)[None, :] * stride_qd, mask=v_tok[:, None], other=0.0).to(tl.float32)
        qo = tl.load(Q_ptr + q_base + t_offs[:, None] * stride_qt + (2 * offs_half + 1)[None, :] * stride_qd, mask=v_tok[:, None], other=0.0).to(tl.float32)
        ke = tl.load(K_ptr + q_base + t_offs[:, None] * stride_qt + (2 * offs_half)[None, :] * stride_qd, mask=v_tok[:, None], other=0.0).to(tl.float32)
        ko = tl.load(K_ptr + q_base + t_offs[:, None] * stride_qt + (2 * offs_half + 1)[None, :] * stride_qd, mask=v_tok[:, None], other=0.0).to(tl.float32)
        vc = tl.load(V_ptr + q_base + t_offs[:, None] * stride_qt + offs_d[None, :] * stride_qd, mask=v_tok[:, None], other=0.0).to(tl.float32)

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

        m_strict = be_c[:, None] * (g_mat * tl.where(tril_strict, 1.0, 0.0)) * kk
        rhs_w = be_c[:, None] * vc
        rhs_pe = (be_c * g_pref)[:, None] * ke_r
        rhs_po = (be_c * g_pref)[:, None] * ko_r
        u_w = rhs_w
        u_pe = rhs_pe
        u_po = rhs_po
        for ri in range(1, CHUNK_SIZE):
            row_mask = offs_c == ri
            m_row = tl.sum(tl.where(row_mask[:, None], m_strict, 0.0), axis=0)
            corr_w = tl.sum(m_row[:, None] * u_w, axis=0)
            corr_pe = tl.sum(m_row[:, None] * u_pe, axis=0)
            corr_po = tl.sum(m_row[:, None] * u_po, axis=0)
            u_w = tl.where(row_mask[:, None], rhs_w - corr_w[None, :], u_w)
            u_pe = tl.where(row_mask[:, None], rhs_pe - corr_pe[None, :], u_pe)
            u_po = tl.where(row_mask[:, None], rhs_po - corr_po[None, :], u_po)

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
def _k1_rot_bwd_kernel(
    Q_ptr,
    K_ptr,
    V_ptr,
    G_ptr,
    B_ptr,
    Theta_ptr,
    Valid_ptr,
    Reset_ptr,
    S_ckpt_ptr,
    dOut_ptr,
    dS_final_ptr,
    dQ_ptr,
    dK_ptr,
    dV_ptr,
    dG_ptr,
    dB_ptr,
    dS_init_ptr,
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
    """Triton K1 Branch A: Low-Freq SO(2) + Compact-WY reverse-chunk rematerialized backward."""
    pid_b = tl.program_id(0)
    pid_h = tl.program_id(1)

    offs_c = tl.arange(0, CHUNK_SIZE)
    offs_d = tl.arange(0, D_HEAD)
    offs_half = tl.arange(0, D_HALF)
    tril_mask = offs_c[:, None] >= offs_c[None, :]
    tril_strict = offs_c[:, None] > offs_c[None, :]

    th = tl.load(Theta_ptr + pid_h * stride_th + offs_half * stride_td).to(tl.float32)

    s_base = pid_b * stride_sb + pid_h * stride_sh
    dse_cur = tl.load(dS_final_ptr + s_base + (2 * offs_half)[:, None] * stride_si + offs_d[None, :] * stride_sj).to(tl.float32)
    dso_cur = tl.load(dS_final_ptr + s_base + (2 * offs_half + 1)[:, None] * stride_si + offs_d[None, :] * stride_sj).to(tl.float32)

    for ci_rev in range(0, n_chunks):
        ci = n_chunks - 1 - ci_rev
        c_base = pid_b * stride_cb + ci * stride_cc + pid_h * stride_ch
        se_prev = tl.load(S_ckpt_ptr + c_base + (2 * offs_half)[:, None] * stride_ci + offs_d[None, :] * stride_cj).to(tl.float32)
        so_prev = tl.load(S_ckpt_ptr + c_base + (2 * offs_half + 1)[:, None] * stride_ci + offs_d[None, :] * stride_cj).to(tl.float32)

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
        qe = tl.load(Q_ptr + q_base + t_offs[:, None] * stride_qt + (2 * offs_half)[None, :] * stride_qd, mask=v_tok[:, None], other=0.0).to(tl.float32)
        qo = tl.load(Q_ptr + q_base + t_offs[:, None] * stride_qt + (2 * offs_half + 1)[None, :] * stride_qd, mask=v_tok[:, None], other=0.0).to(tl.float32)
        ke = tl.load(K_ptr + q_base + t_offs[:, None] * stride_qt + (2 * offs_half)[None, :] * stride_qd, mask=v_tok[:, None], other=0.0).to(tl.float32)
        ko = tl.load(K_ptr + q_base + t_offs[:, None] * stride_qt + (2 * offs_half + 1)[None, :] * stride_qd, mask=v_tok[:, None], other=0.0).to(tl.float32)
        vc = tl.load(V_ptr + q_base + t_offs[:, None] * stride_qt + offs_d[None, :] * stride_qd, mask=v_tok[:, None], other=0.0).to(tl.float32)
        do_c = tl.load(dOut_ptr + q_base + t_offs[:, None] * stride_qt + offs_d[None, :] * stride_qd, mask=v_tok[:, None], other=0.0).to(tl.float32)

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
        sig_b = tl.sigmoid(bp_c)
        be_c = tl.where(v_tok, sig_b, 0.0)
        sig_g = tl.sigmoid(gl_c)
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

        m_strict = be_c[:, None] * (g_mat * tl.where(tril_strict, 1.0, 0.0)) * kk
        rhs_w = be_c[:, None] * vc
        rhs_pe = (be_c * g_pref)[:, None] * ke_r
        rhs_po = (be_c * g_pref)[:, None] * ko_r
        u_w = rhs_w
        u_pe = rhs_pe
        u_po = rhs_po
        for ri in range(1, CHUNK_SIZE):
            row_mask = offs_c == ri
            m_row = tl.sum(tl.where(row_mask[:, None], m_strict, 0.0), axis=0)
            corr_w = tl.sum(m_row[:, None] * u_w, axis=0)
            corr_pe = tl.sum(m_row[:, None] * u_pe, axis=0)
            corr_po = tl.sum(m_row[:, None] * u_po, axis=0)
            u_w = tl.where(row_mask[:, None], rhs_w - corr_w[None, :], u_w)
            u_pe = tl.where(row_mask[:, None], rhs_pe - corr_pe[None, :], u_pe)
            u_po = tl.where(row_mask[:, None], rhs_po - corr_po[None, :], u_po)

        u_c = u_w - (_k1_dot(u_pe, se_prev, USE_BF16_DOT) + _k1_dot(u_po, so_prev, USE_BF16_DOT))
        a_qk = qk * g_mat
        q_ge = qe_r * g_pref[:, None]
        q_go = qo_r * g_pref[:, None]
        k_ende = ke_r * g_end[:, None]
        k_endo = ko_r * g_end[:, None]

        # Backprop exit rotation R(+exit_ang): dS_hat = R(-exit_ang) dS_cur
        ex_ang = c_end * th[:, None]
        cex = tl.cos(ex_ang)
        sex = tl.sin(ex_ang)
        dse_hat = cex * dse_cur + sex * dso_cur
        dso_hat = -sex * dse_cur + cex * dso_cur

        dq_ge = _k1_dot(do_c, tl.trans(se_prev), USE_BF16_DOT)
        dq_go = _k1_dot(do_c, tl.trans(so_prev), USE_BF16_DOT)
        da_qk = _k1_dot(do_c, tl.trans(u_c), USE_BF16_DOT)

        du_c = (
            _k1_dot(tl.trans(a_qk), do_c, USE_BF16_DOT)
            + _k1_dot(k_ende, dse_hat, USE_BF16_DOT)
            + _k1_dot(k_endo, dso_hat, USE_BF16_DOT)
        )
        dk_ende = _k1_dot(u_c, tl.trans(dse_hat), USE_BF16_DOT)
        dk_endo = _k1_dot(u_c, tl.trans(dso_hat), USE_BF16_DOT)

        dse_prev = g_tot * dse_hat + _k1_dot(tl.trans(q_ge), do_c, USE_BF16_DOT)
        dso_prev = g_tot * dso_hat + _k1_dot(tl.trans(q_go), do_c, USE_BF16_DOT)
        dg_tot = tl.sum(dse_hat * se_prev) + tl.sum(dso_hat * so_prev)

        d_rhs = du_c
        for ri_rev in range(0, CHUNK_SIZE - 1):
            ri = CHUNK_SIZE - 2 - ri_rev
            col_mask = offs_c == ri
            m_col = tl.sum(tl.where(col_mask[None, :], m_strict, 0.0), axis=1)
            corr_d = tl.sum(m_col[:, None] * d_rhs, axis=0)
            d_rhs = tl.where(col_mask[:, None], du_c - corr_d[None, :], d_rhs)

        dse_prev = dse_prev - _k1_dot(tl.trans(ke_r * (be_c * g_pref)[:, None]), d_rhs, USE_BF16_DOT)
        dso_prev = dso_prev - _k1_dot(tl.trans(ko_r * (be_c * g_pref)[:, None]), d_rhs, USE_BF16_DOT)

        dm_strict = -_k1_dot(d_rhs, tl.trans(u_c), USE_BF16_DOT) * tl.where(tril_strict, 1.0, 0.0)
        da_mat = da_qk * g_mat
        w_kk = dm_strict * be_c[:, None] * g_mat * tl.where(tril_strict, 1.0, 0.0)
        sym_kk = w_kk + tl.trans(w_kk)

        dqe_r = dq_ge * g_pref[:, None] + _k1_dot(da_mat, ke_r, USE_BF16_DOT)
        dqo_r = dq_go * g_pref[:, None] + _k1_dot(da_mat, ko_r, USE_BF16_DOT)

        dke_r = (
            _k1_dot(tl.trans(da_mat), qe_r, USE_BF16_DOT)
            + dk_ende * g_end[:, None]
            - _k1_dot(d_rhs * (be_c * g_pref)[:, None], tl.trans(se_prev), USE_BF16_DOT)
            + _k1_dot(sym_kk, ke_r, USE_BF16_DOT)
        )
        dko_r = (
            _k1_dot(tl.trans(da_mat), qo_r, USE_BF16_DOT)
            + dk_endo * g_end[:, None]
            - _k1_dot(d_rhs * (be_c * g_pref)[:, None], tl.trans(so_prev), USE_BF16_DOT)
            + _k1_dot(sym_kk, ko_r, USE_BF16_DOT)
        )
        dv_c = d_rhs * be_c[:, None]

        # Rotate dq_r, dk_r back by R(+ang)
        dqe = (ca * dqe_r + sa * dqo_r) * v_f[:, None]
        dqo = (-sa * dqe_r + ca * dqo_r) * v_f[:, None]
        dke = (ca * dke_r + sa * dko_r) * v_f[:, None]
        dko = (-sa * dke_r + ca * dko_r) * v_f[:, None]

        ks_prev = _k1_dot(ke_r, se_prev, USE_BF16_DOT) + _k1_dot(ko_r, so_prev, USE_BF16_DOT)
        d_be = (
            tl.sum(d_rhs * (vc - g_pref[:, None] * ks_prev), axis=1)
            + tl.sum(dm_strict * (g_mat * tl.where(tril_strict, 1.0, 0.0)) * kk, axis=1)
        )
        db_pre = tl.where(v_tok, d_be * sig_b * (1.0 - sig_b), 0.0)

        dg_mat = da_qk * qk + dm_strict * be_c[:, None] * tl.where(tril_strict, 1.0, 0.0) * kk
        dg_mat = tl.where(tril_mask & same_seg, dg_mat * g_mat, 0.0)
        dg_pref = (
            tl.sum(dq_ge * qe_r + dq_go * qo_r, axis=1)
            - tl.sum(d_rhs * be_c[:, None] * ks_prev, axis=1)
        )
        dcs = tl.sum(dg_mat, axis=1) - tl.sum(dg_mat, axis=0) + dg_pref * g_pref
        dg_end_val = tl.sum(dk_ende * ke_r + dk_endo * ko_r, axis=1) * g_end
        dcs_last = dg_tot * g_tot + tl.sum(dg_end_val, axis=0)
        dcs = dcs - dg_end_val + tl.where(offs_c == (CHUNK_SIZE - 1), dcs_last, 0.0)

        rev_mask = offs_c[None, :] >= offs_c[:, None]
        d_logg = tl.sum(tl.where(rev_mask, dcs[None, :], 0.0), axis=1)
        dg_pre = tl.where(v_tok & (r_flag == 0), d_logg * (1.0 - sig_g), 0.0)

        tl.store(dQ_ptr + q_base + t_offs[:, None] * stride_qt + (2 * offs_half)[None, :] * stride_qd, dqe, mask=t_in[:, None])
        tl.store(dQ_ptr + q_base + t_offs[:, None] * stride_qt + (2 * offs_half + 1)[None, :] * stride_qd, dqo, mask=t_in[:, None])
        tl.store(dK_ptr + q_base + t_offs[:, None] * stride_qt + (2 * offs_half)[None, :] * stride_qd, dke, mask=t_in[:, None])
        tl.store(dK_ptr + q_base + t_offs[:, None] * stride_qt + (2 * offs_half + 1)[None, :] * stride_qd, dko, mask=t_in[:, None])
        tl.store(dV_ptr + q_base + t_offs[:, None] * stride_qt + offs_d[None, :] * stride_qd, dv_c, mask=t_in[:, None])
        tl.store(dG_ptr + ab_base + t_offs * stride_at, dg_pre, mask=t_in)
        tl.store(dB_ptr + ab_base + t_offs * stride_at, db_pre, mask=t_in)
        dse_cur = dse_prev
        dso_cur = dso_prev

    tl.store(dS_init_ptr + s_base + (2 * offs_half)[:, None] * stride_si + offs_d[None, :] * stride_sj, dse_cur)
    tl.store(dS_init_ptr + s_base + (2 * offs_half + 1)[:, None] * stride_si + offs_d[None, :] * stride_sj, dso_cur)


@triton.jit
def _k1_delta_fwd_kernel(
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
    """Triton K1 FastDelta forward across C=64 chunks, saving only boundary states in S_ckpt."""
    pid_b = tl.program_id(0)
    pid_h = tl.program_id(1)

    offs_c = tl.arange(0, CHUNK_SIZE)
    offs_d = tl.arange(0, D_HEAD)
    tril_mask = offs_c[:, None] >= offs_c[None, :]
    tril_strict = offs_c[:, None] > offs_c[None, :]

    s_base = pid_b * stride_sb + pid_h * stride_sh
    s_ptrs = S_init_ptr + s_base + offs_d[:, None] * stride_si + offs_d[None, :] * stride_sj
    s_cur = tl.load(s_ptrs).to(tl.float32)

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

        v_ptrs = Valid_ptr + pid_b * stride_vb + t_offs * stride_vt
        v_tok = tl.load(v_ptrs, mask=t_in, other=0).to(tl.int32) > 0
        v_f = tl.where(v_tok, 1.0, 0.0)

        if has_reset:
            r_ptrs = Reset_ptr + pid_b * stride_vb + t_offs * stride_vt
            r_tok = tl.load(r_ptrs, mask=t_in, other=0).to(tl.int32) > 0
            r_flag = tl.where(r_tok & v_tok, 1, 0)
            seg_id = tl.cumsum(r_flag, axis=0)
        else:
            r_flag = tl.zeros([CHUNK_SIZE], dtype=tl.int32)
            seg_id = tl.zeros([CHUNK_SIZE], dtype=tl.int32)

        q_base = pid_b * stride_qb + pid_h * stride_qh
        qc = tl.load(Q_ptr + q_base + t_offs[:, None] * stride_qt + offs_d[None, :] * stride_qd, mask=v_tok[:, None], other=0.0).to(tl.float32)
        kc = tl.load(K_ptr + q_base + t_offs[:, None] * stride_qt + offs_d[None, :] * stride_qd, mask=v_tok[:, None], other=0.0).to(tl.float32)
        vc = tl.load(V_ptr + q_base + t_offs[:, None] * stride_qt + offs_d[None, :] * stride_qd, mask=v_tok[:, None], other=0.0).to(tl.float32)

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
        rhs_w = be_c[:, None] * vc
        rhs_p = (be_c * g_pref)[:, None] * kc
        u_w = rhs_w
        u_p = rhs_p
        for ri in range(1, CHUNK_SIZE):
            row_mask = offs_c == ri
            m_row = tl.sum(tl.where(row_mask[:, None], m_strict, 0.0), axis=0)
            corr_w = tl.sum(m_row[:, None] * u_w, axis=0)
            corr_p = tl.sum(m_row[:, None] * u_p, axis=0)
            u_w = tl.where(row_mask[:, None], rhs_w - corr_w[None, :], u_w)
            u_p = tl.where(row_mask[:, None], rhs_p - corr_p[None, :], u_p)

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


@triton.jit
def _k1_delta_bwd_kernel(
    Q_ptr,
    K_ptr,
    V_ptr,
    A_ptr,
    B_ptr,
    Valid_ptr,
    Reset_ptr,
    S_ckpt_ptr,
    dOut_ptr,
    dS_final_ptr,
    dQ_ptr,
    dK_ptr,
    dV_ptr,
    dA_ptr,
    dB_ptr,
    dS_init_ptr,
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
    """Triton K1 FastDelta reverse-chunk rematerialized backward kernel."""
    pid_b = tl.program_id(0)
    pid_h = tl.program_id(1)

    offs_c = tl.arange(0, CHUNK_SIZE)
    offs_d = tl.arange(0, D_HEAD)
    tril_mask = offs_c[:, None] >= offs_c[None, :]
    tril_strict = offs_c[:, None] > offs_c[None, :]

    s_base = pid_b * stride_sb + pid_h * stride_sh
    ds_cur = tl.load(
        dS_final_ptr + s_base + offs_d[:, None] * stride_si + offs_d[None, :] * stride_sj
    ).to(tl.float32)

    for ci_rev in range(0, n_chunks):
        ci = n_chunks - 1 - ci_rev
        c_ptrs = (
            S_ckpt_ptr
            + pid_b * stride_cb
            + ci * stride_cc
            + pid_h * stride_ch
            + offs_d[:, None] * stride_ci
            + offs_d[None, :] * stride_cj
        )
        s_prev = tl.load(c_ptrs).to(tl.float32)

        t_offs = ci * CHUNK_SIZE + offs_c
        t_in = t_offs < T_len
        v_tok = tl.load(Valid_ptr + pid_b * stride_vb + t_offs * stride_vt, mask=t_in, other=0).to(tl.int32) > 0

        if has_reset:
            r_tok = tl.load(Reset_ptr + pid_b * stride_vb + t_offs * stride_vt, mask=t_in, other=0).to(tl.int32) > 0
            r_flag = tl.where(r_tok & v_tok, 1, 0)
            seg_id = tl.cumsum(r_flag, axis=0)
        else:
            r_flag = tl.zeros([CHUNK_SIZE], dtype=tl.int32)
            seg_id = tl.zeros([CHUNK_SIZE], dtype=tl.int32)

        q_base = pid_b * stride_qb + pid_h * stride_qh
        qc = tl.load(Q_ptr + q_base + t_offs[:, None] * stride_qt + offs_d[None, :] * stride_qd, mask=v_tok[:, None], other=0.0).to(tl.float32)
        kc = tl.load(K_ptr + q_base + t_offs[:, None] * stride_qt + offs_d[None, :] * stride_qd, mask=v_tok[:, None], other=0.0).to(tl.float32)
        vc = tl.load(V_ptr + q_base + t_offs[:, None] * stride_qt + offs_d[None, :] * stride_qd, mask=v_tok[:, None], other=0.0).to(tl.float32)
        do_c = tl.load(dOut_ptr + q_base + t_offs[:, None] * stride_qt + offs_d[None, :] * stride_qd, mask=v_tok[:, None], other=0.0).to(tl.float32)

        ab_base = pid_b * stride_ab + pid_h * stride_ah
        al_c = tl.load(A_ptr + ab_base + t_offs * stride_at, mask=v_tok, other=0.0).to(tl.float32)
        bp_c = tl.load(B_ptr + ab_base + t_offs * stride_at, mask=v_tok, other=0.0).to(tl.float32)
        sig_b = tl.sigmoid(bp_c)
        be_c = tl.where(v_tok, 2.0 * sig_b, 0.0)
        sig_a = tl.sigmoid(al_c)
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
        rhs_w = be_c[:, None] * vc
        rhs_p = (be_c * g_pref)[:, None] * kc
        u_w = rhs_w
        u_p = rhs_p
        for ri in range(1, CHUNK_SIZE):
            row_mask = offs_c == ri
            m_row = tl.sum(tl.where(row_mask[:, None], m_strict, 0.0), axis=0)
            corr_w = tl.sum(m_row[:, None] * u_w, axis=0)
            corr_p = tl.sum(m_row[:, None] * u_p, axis=0)
            u_w = tl.where(row_mask[:, None], rhs_w - corr_w[None, :], u_w)
            u_p = tl.where(row_mask[:, None], rhs_p - corr_p[None, :], u_p)

        s_t = tl.trans(s_prev)
        u_c = u_w - _k1_dot(u_p, s_t, USE_BF16_DOT)
        a_qk = qk * g_mat
        q_g = qc * g_pref[:, None]
        k_end = kc * g_end[:, None]

        dq_g = _k1_dot(do_c, s_prev, USE_BF16_DOT)
        ds_t = _k1_dot(tl.trans(q_g), do_c, USE_BF16_DOT)
        da_qk = _k1_dot(do_c, tl.trans(u_c), USE_BF16_DOT)
        du_c = _k1_dot(tl.trans(a_qk), do_c, USE_BF16_DOT) + _k1_dot(k_end, tl.trans(ds_cur), USE_BF16_DOT)
        dk_end = _k1_dot(u_c, ds_cur, USE_BF16_DOT)
        ds_prev = g_tot * ds_cur + tl.trans(ds_t)
        dg_tot = tl.sum(ds_cur * s_prev)

        d_rhs = du_c
        for ri_rev in range(0, CHUNK_SIZE - 1):
            ri = CHUNK_SIZE - 2 - ri_rev
            col_mask = offs_c == ri
            m_col = tl.sum(tl.where(col_mask[None, :], m_strict, 0.0), axis=1)
            corr_d = tl.sum(m_col[:, None] * d_rhs, axis=0)
            d_rhs = tl.where(col_mask[:, None], du_c - corr_d[None, :], d_rhs)

        ds_prev = ds_prev - tl.trans(_k1_dot(tl.trans(kc * (be_c * g_pref)[:, None]), d_rhs, USE_BF16_DOT))
        dm_strict = -_k1_dot(d_rhs, tl.trans(u_c), USE_BF16_DOT) * tl.where(tril_strict, 1.0, 0.0)

        dq_c = dq_g * g_pref[:, None] + _k1_dot(da_qk * g_mat, kc, USE_BF16_DOT)
        w_kk = dm_strict * be_c[:, None] * g_mat * tl.where(tril_strict, 1.0, 0.0)
        dk_c = (
            _k1_dot(tl.trans(da_qk * g_mat), qc, USE_BF16_DOT)
            + dk_end * g_end[:, None]
            - _k1_dot(d_rhs * (be_c * g_pref)[:, None], s_prev, USE_BF16_DOT)
            + _k1_dot(w_kk + tl.trans(w_kk), kc, USE_BF16_DOT)
        )
        dv_c = d_rhs * be_c[:, None]

        s_dot_k = _k1_dot(kc, s_t, USE_BF16_DOT)
        d_be = (
            tl.sum(d_rhs * (vc - g_pref[:, None] * s_dot_k), axis=1)
            + tl.sum(dm_strict * (g_mat * tl.where(tril_strict, 1.0, 0.0)) * kk, axis=1)
        )
        db_pre = tl.where(v_tok, d_be * 2.0 * sig_b * (1.0 - sig_b), 0.0)

        dg_mat = da_qk * qk + dm_strict * be_c[:, None] * tl.where(tril_strict, 1.0, 0.0) * kk
        dg_mat = tl.where(tril_mask & same_seg, dg_mat * g_mat, 0.0)
        dg_pref = tl.sum(dq_g * qc, axis=1) - tl.sum(d_rhs * be_c[:, None] * s_dot_k, axis=1)
        dcs = tl.sum(dg_mat, axis=1) - tl.sum(dg_mat, axis=0) + dg_pref * g_pref
        dg_end_val = tl.sum(dk_end * kc, axis=1) * g_end
        dcs_last = dg_tot * g_tot + tl.sum(dg_end_val, axis=0)
        dcs = dcs - dg_end_val + tl.where(offs_c == (CHUNK_SIZE - 1), dcs_last, 0.0)

        rev_mask = offs_c[None, :] >= offs_c[:, None]
        d_loga = tl.sum(tl.where(rev_mask, dcs[None, :], 0.0), axis=1)
        da_pre = tl.where(v_tok & (r_flag == 0), d_loga * (1.0 - sig_a), 0.0)

        tl.store(dQ_ptr + q_base + t_offs[:, None] * stride_qt + offs_d[None, :] * stride_qd, dq_c, mask=t_in[:, None])
        tl.store(dK_ptr + q_base + t_offs[:, None] * stride_qt + offs_d[None, :] * stride_qd, dk_c, mask=t_in[:, None])
        tl.store(dV_ptr + q_base + t_offs[:, None] * stride_qt + offs_d[None, :] * stride_qd, dv_c, mask=t_in[:, None])
        tl.store(dA_ptr + ab_base + t_offs * stride_at, da_pre, mask=t_in)
        tl.store(dB_ptr + ab_base + t_offs * stride_at, db_pre, mask=t_in)
        ds_cur = ds_prev

    tl.store(dS_init_ptr + s_base + offs_d[:, None] * stride_si + offs_d[None, :] * stride_sj, ds_cur)


# ==============================================================================
# Kernel K2: Direct FP32 Square-Root Cholesky SPD8 Cabinet (L_b, d_booth=8)
# ==============================================================================


@triton.jit
def _k2_llt_8x8(L_cur, offs_d):
    """Exact FP32 [8, 8] product L @ L^T in registers without 512-float expansion."""
    col_j = offs_d[None, :]
    out = tl.zeros([8, 8], dtype=tl.float32)
    for k in tl.static_range(8):
        l_col_k = tl.sum(tl.where(col_j == k, L_cur, 0.0), axis=1)
        out = out + l_col_k[:, None] * l_col_k[None, :]
    return out


@triton.jit
def _k2_matmul_8x8(A_mat, B_mat, offs_d):
    """Exact FP32 [8, 8] product A @ B in registers."""
    row_i = offs_d[:, None]
    col_j = offs_d[None, :]
    out = tl.zeros([8, 8], dtype=tl.float32)
    for k in tl.static_range(8):
        a_col_k = tl.sum(tl.where(col_j == k, A_mat, 0.0), axis=1)
        b_row_k = tl.sum(tl.where(row_i == k, B_mat, 0.0), axis=0)
        out = out + a_col_k[:, None] * b_row_k[None, :]
    return out


@triton.jit
def _k2_chol_8x8(A_mat, offs_d):
    """Exact FP32 right-looking Cholesky factorization L = chol(A) on [8, 8] SPD matrix."""
    row_i = offs_d[:, None]
    col_j = offs_d[None, :]
    M = A_mat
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
def _k2_chol_8x8_bwd(L_mat, dL_mat, offs_d):
    """Exact analytical FP32 Cholesky adjoint returning symmetric dA for L = chol(A)."""
    row_i = offs_d[:, None]
    col_j = offs_d[None, :]
    dL_tril = tl.where(row_i >= col_j, dL_mat, 0.0)

    # M = L^T @ dL_tril
    M = tl.zeros([8, 8], dtype=tl.float32)
    for k in tl.static_range(8):
        l_row_k = tl.sum(tl.where(row_i == k, L_mat, 0.0), axis=0)
        dl_row_k = tl.sum(tl.where(row_i == k, dL_tril, 0.0), axis=0)
        M = M + l_row_k[:, None] * dl_row_k[None, :]

    # P = Phi(L^T @ dL_tril)
    P = tl.where(row_i > col_j, M, tl.where(row_i == col_j, 0.5 * M, 0.0))

    # Solve L^T @ Y = P (backward substitution from k = 7 down to 0)
    Y = tl.zeros([8, 8], dtype=tl.float32)
    for k_rev in tl.static_range(8):
        k = 7 - k_rev
        l_kk = tl.sum(tl.where((row_i == k) & (col_j == k), L_mat, 0.0))
        p_row_k = tl.sum(tl.where(row_i == k, P, 0.0), axis=0)
        l_col_k = tl.sum(tl.where(col_j == k, L_mat, 0.0), axis=1)
        l_strict = tl.where(offs_d > k, l_col_k, 0.0)
        acc = tl.sum(l_strict[:, None] * Y, axis=0)
        y_row_k = (p_row_k - acc) / l_kk
        Y = tl.where(row_i == k, y_row_k[None, :], Y)

    # Solve W @ L = Y (backward substitution from k = 7 down to 0)
    W = tl.zeros([8, 8], dtype=tl.float32)
    for k_rev in tl.static_range(8):
        k = 7 - k_rev
        l_kk = tl.sum(tl.where((row_i == k) & (col_j == k), L_mat, 0.0))
        y_col_k = tl.sum(tl.where(col_j == k, Y, 0.0), axis=1)
        l_col_k = tl.sum(tl.where(col_j == k, L_mat, 0.0), axis=1)
        l_strict = tl.where(offs_d > k, l_col_k, 0.0)
        acc = tl.sum(W * l_strict[None, :], axis=1)
        w_col_k = (y_col_k - acc) / l_kk
        W = tl.where(col_j == k, w_col_k[:, None], W)

    return 0.5 * (W + tl.trans(W))


@triton.jit
def _k2_spd8_fwd_with_matckpt_kernel(
    V_ptr,
    R_ptr,
    Rho_ptr,
    Valid_ptr,
    Mu0_ptr,
    L0_ptr,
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
    stride_m0b,
    stride_m0h,
    stride_m0n,
    stride_m0d,
    stride_l0b,
    stride_l0h,
    stride_l0n,
    stride_l0p,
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
    T_len,
    APPLY_SOFTPLUS: tl.constexpr,
    CKPT_STRIDE: tl.constexpr,
    PRIOR_SCALE: tl.constexpr,
):
    """Per-booth Triton K2 forward (grid=(B, H, N_B)) with direct 8x8 Cholesky in FP32 registers."""
    pid_b = tl.program_id(0)
    pid_h = tl.program_id(1)
    pid_n = tl.program_id(2)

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
    l_raw = tl.load(
        L0_ptr + l_base + pack_idx * stride_l0p,
        mask=is_tril,
        other=0.0,
    ).to(tl.float32)
    if APPLY_SOFTPLUS:
        l_diag = tl.where(l_raw > 20.0, l_raw, tl.log(1.0 + tl.exp(l_raw))) + 1e-5
    else:
        l_diag = tl.where(l_raw > 1e-5, l_raw, 1e-5)
    L_cur = tl.where(is_diag, l_diag, tl.where(is_strict_lower, l_raw, 0.0))

    prior_sq = PRIOR_SCALE * PRIOR_SCALE
    for t in range(0, T_len):
        if (t % CKPT_STRIDE) == 0:
            ci = t // CKPT_STRIDE
            ck_m_base = pid_b * stride_ckb + ci * stride_ckc + pid_h * stride_ckh + pid_n * stride_ckn
            tl.store(Mu_ckpt_ptr + ck_m_base + offs_d * stride_ckd, mu_cur)
            ck_l_base = pid_b * stride_lcb + ci * stride_lcc + pid_h * stride_lch + pid_n * stride_lcn
            tl.store(L_ckpt_ptr + ck_l_base + row_i * stride_lci + col_j * stride_lcj, L_cur)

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

    tl.store(Mu_final_ptr + mu_base + offs_d * stride_m0d, mu_cur)
    tl.store(
        L_final_ptr + l_base + pack_idx * stride_l0p,
        L_cur,
        mask=is_tril,
    )


@triton.jit
def _k2_spd8_bwd_kernel(
    V_ptr,
    R_ptr,
    Rho_ptr,
    Valid_ptr,
    Mu_ckpt_ptr,
    L_ckpt_ptr,
    Mu_seg_ptr,
    L_seg_ptr,
    Laft_seg_ptr,
    dMu_out_ptr,
    dDg_out_ptr,
    dDlb_ptr,
    dMhb_ptr,
    dMu_final_ptr,
    dLmat_final_ptr,
    dVb_ptr,
    dR_ptr,
    dRhob_ptr,
    dMu_init_ptr,
    dLmat_init_ptr,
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
    stride_sgb,
    stride_sgh,
    stride_sgn,
    stride_sgt,
    stride_sgd,
    stride_lsgb,
    stride_lsgh,
    stride_lsgn,
    stride_lsgt,
    stride_lsgi,
    stride_lsgj,
    stride_ob,
    stride_ot,
    stride_oh,
    stride_on,
    stride_od,
    stride_sb,
    stride_st,
    stride_sh,
    stride_sn,
    stride_m0b,
    stride_m0h,
    stride_m0n,
    stride_m0d,
    stride_lmb,
    stride_lmh,
    stride_lmn,
    stride_lmi,
    stride_lmj,
    T_len,
    n_chunks,
    CKPT_STRIDE: tl.constexpr,
    PRIOR_SCALE: tl.constexpr,
):
    """Per-booth Triton K2 O(T) reverse-chunk backward with exact analytical 8x8 Cholesky adjoint."""
    pid_b = tl.program_id(0)
    pid_h = tl.program_id(1)
    pid_n = tl.program_id(2)

    offs_d = tl.arange(0, 8)
    row_i = offs_d[:, None]
    col_j = offs_d[None, :]
    is_diag = row_i == col_j
    is_tril = row_i >= col_j

    dmu_cur = tl.load(
        dMu_final_ptr + pid_b * stride_m0b + pid_h * stride_m0h + pid_n * stride_m0n + offs_d * stride_m0d
    ).to(tl.float32)
    dL_cur = tl.load(
        dLmat_final_ptr + pid_b * stride_lmb + pid_h * stride_lmh + pid_n * stride_lmn + row_i * stride_lmi + col_j * stride_lmj
    ).to(tl.float32)
    dL_cur = tl.where(is_tril, dL_cur, 0.0)

    prior_sq = PRIOR_SCALE * PRIOR_SCALE
    mu_seg_base = pid_b * stride_sgb + pid_h * stride_sgh + pid_n * stride_sgn
    l_seg_base = pid_b * stride_lsgb + pid_h * stride_lsgh + pid_n * stride_lsgn

    for ci_rev in range(0, n_chunks):
        ci = n_chunks - 1 - ci_rev
        t0 = ci * CKPT_STRIDE
        t1 = tl.minimum(t0 + CKPT_STRIDE, T_len)
        seg_len = t1 - t0
        ck_m_base = pid_b * stride_ckb + ci * stride_ckc + pid_h * stride_ckh + pid_n * stride_ckn
        ck_l_base = pid_b * stride_lcb + ci * stride_lcc + pid_h * stride_lch + pid_n * stride_lcn

        # Single O(CKPT_STRIDE) forward pass storing segment states into per-CTA scratch
        mu_st = tl.load(Mu_ckpt_ptr + ck_m_base + offs_d * stride_ckd).to(tl.float32)
        L_st = tl.load(L_ckpt_ptr + ck_l_base + row_i * stride_lci + col_j * stride_lcj).to(tl.float32)
        for t_rel in range(0, CKPT_STRIDE):
            if t_rel < seg_len:
                ta = t0 + t_rel
                tl.store(Mu_seg_ptr + mu_seg_base + t_rel * stride_sgt + offs_d * stride_sgd, mu_st)
                tl.store(L_seg_ptr + l_seg_base + t_rel * stride_lsgt + row_i * stride_lsgi + col_j * stride_lsgj, L_st)

                tv = tl.load(Valid_ptr + pid_b * stride_valb + ta * stride_valt).to(tl.int32) > 0
                v_ta = tl.load(V_ptr + pid_b * stride_vb + ta * stride_vt + pid_h * stride_vh + offs_d * stride_vd).to(tl.float32)
                rw_ta = tl.load(R_ptr + pid_b * stride_rb + ta * stride_rt + pid_h * stride_rh + pid_n * stride_rn).to(tl.float32)
                rh_ta = tl.load(Rho_ptr + pid_b * stride_rhob + ta * stride_rhot + pid_h * stride_rhoh).to(tl.float32)

                err_ta = v_ta - mu_st
                LLT_ta = _k2_llt_8x8(L_st, offs_d)
                p_floor_sq_ta = (1.0 - rh_ta) * prior_sq + 1e-10
                A_ta = rh_ta * LLT_ta + (rw_ta + 1e-12) * (err_ta[:, None] * err_ta[None, :]) + tl.where(is_diag, p_floor_sq_ta, 0.0)
                L_cand_ta = _k2_chol_8x8(A_ta, offs_d)
                L_st = tl.where(tv, L_cand_ta, L_st)
                mu_st = tl.where(tv, mu_st + rw_ta * err_ta, mu_st)
                tl.store(Laft_seg_ptr + l_seg_base + t_rel * stride_lsgt + row_i * stride_lsgi + col_j * stride_lsgj, L_st)

        # Single O(CKPT_STRIDE) reverse pass with analytical 8x8 Cholesky adjoint
        for rel_rev in range(0, CKPT_STRIDE):
            t_rel = CKPT_STRIDE - 1 - rel_rev
            if t_rel < seg_len:
                t_abs = t0 + t_rel
                mu_in = tl.load(Mu_seg_ptr + mu_seg_base + t_rel * stride_sgt + offs_d * stride_sgd).to(tl.float32)
                L_in = tl.load(L_seg_ptr + l_seg_base + t_rel * stride_lsgt + row_i * stride_lsgi + col_j * stride_lsgj).to(tl.float32)
                L_after = tl.load(Laft_seg_ptr + l_seg_base + t_rel * stride_lsgt + row_i * stride_lsgi + col_j * stride_lsgj).to(tl.float32)

                t_valid = tl.load(Valid_ptr + pid_b * stride_valb + t_abs * stride_valt).to(tl.int32) > 0
                vt = tl.load(V_ptr + pid_b * stride_vb + t_abs * stride_vt + pid_h * stride_vh + offs_d * stride_vd).to(tl.float32)
                rw = tl.load(R_ptr + pid_b * stride_rb + t_abs * stride_rt + pid_h * stride_rh + pid_n * stride_rn).to(tl.float32)
                rho_t = tl.load(Rho_ptr + pid_b * stride_rhob + t_abs * stride_rhot + pid_h * stride_rhoh).to(tl.float32)

                o_ptrs = pid_b * stride_ob + t_abs * stride_ot + pid_h * stride_oh + pid_n * stride_on + offs_d * stride_od
                s_ptr = pid_b * stride_sb + t_abs * stride_st + pid_h * stride_sh + pid_n * stride_sn
                d_mu_out = tl.where(t_valid, tl.load(dMu_out_ptr + o_ptrs).to(tl.float32), 0.0)
                d_dg_out = tl.where(t_valid, tl.load(dDg_out_ptr + o_ptrs).to(tl.float32), 0.0)
                d_dl_b = tl.where(t_valid, tl.load(dDlb_ptr + s_ptr).to(tl.float32), 0.0)
                d_mh_b = tl.where(t_valid, tl.load(dMhb_ptr + s_ptr).to(tl.float32), 0.0)

                diag_before = tl.sum(tl.where(is_diag, L_in, 0.0), axis=1)
                diag_after = tl.sum(tl.where(is_diag, L_after, 0.0), axis=1)
                err = vt - mu_in
                whitened = tl.sum(L_in * err[:, None], axis=0)

                d_mu_eff = dmu_cur + d_mu_out
                d_diag_after = d_dg_out + (2.0 * d_dl_b) / diag_after
                d_L_after = dL_cur + tl.where(is_diag, d_diag_after[:, None], 0.0)

                dA_sym = _k2_chol_8x8_bwd(L_after, d_L_after, offs_d)
                dA_L = _k2_matmul_8x8(dA_sym, L_in, offs_d)
                dA_err = tl.sum(dA_sym * err[None, :], axis=1)

                d_rho_b = tl.sum(dA_L * L_in) - prior_sq * tl.sum(tl.where(is_diag, dA_sym, 0.0))
                d_rw = tl.sum(d_mu_eff * err) + tl.sum(err * dA_err)
                d_err = rw * d_mu_eff + 2.0 * (rw + 1e-12) * dA_err

                d_whitened = 2.0 * d_mh_b * whitened
                d_err = d_err + tl.sum(L_in * d_whitened[None, :], axis=1)
                dL_in = tl.where(
                    is_tril,
                    2.0 * rho_t * dA_L + err[:, None] * d_whitened[None, :],
                    0.0,
                ) - tl.where(is_diag, ((2.0 * d_dl_b) / diag_before)[:, None], 0.0)

                tl.store(dVb_ptr + o_ptrs, tl.where(t_valid, d_err, 0.0))
                tl.store(dR_ptr + pid_b * stride_rb + t_abs * stride_rt + pid_h * stride_rh + pid_n * stride_rn, tl.where(t_valid, d_rw, 0.0))
                tl.store(dRhob_ptr + s_ptr, tl.where(t_valid, d_rho_b, 0.0))

                dmu_cur = tl.where(t_valid, d_mu_eff - d_err, dmu_cur)
                dL_cur = tl.where(t_valid, dL_in, dL_cur)

    tl.store(dMu_init_ptr + pid_b * stride_m0b + pid_h * stride_m0h + pid_n * stride_m0n + offs_d * stride_m0d, dmu_cur)
    tl.store(
        dLmat_init_ptr + pid_b * stride_lmb + pid_h * stride_lmh + pid_n * stride_lmn + row_i * stride_lmi + col_j * stride_lmj,
        dL_cur,
    )


# ==============================================================================
# Kernel K3: Tiled Power-of-2 Online Log-Sum-Exp CE & Marginal Surface Span Loss
# ==============================================================================


@triton.jit
def _k3_online_lse_fwd_kernel(
    H_ptr,
    E_ptr,
    LogZ_ptr,
    N_rows,
    V_tot,
    D_dim: tl.constexpr,
    lm_scale,
    BLOCK_N: tl.constexpr,
    BLOCK_V: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Triton K3 forward: power-of-2 BLOCK_D tiled online LSE without [N, V] materialization."""
    pid_n = tl.program_id(0)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    n_mask = offs_n < N_rows
    offs_d_base = tl.arange(0, BLOCK_D)
    neg_inf = -float("inf")
    pos_inf = float("inf")

    m_i = tl.full([BLOCK_N], neg_inf, dtype=tl.float32)
    s_i = tl.zeros([BLOCK_N], dtype=tl.float32)

    n_v_tiles = tl.cdiv(V_tot, BLOCK_V)
    n_d_tiles = tl.cdiv(D_dim, BLOCK_D)
    for vt in range(0, n_v_tiles):
        offs_v = vt * BLOCK_V + tl.arange(0, BLOCK_V)
        v_mask = offs_v < V_tot
        acc = tl.zeros([BLOCK_N, BLOCK_V], dtype=tl.float32)
        for dt_idx in range(0, n_d_tiles):
            offs_d = dt_idx * BLOCK_D + offs_d_base
            d_mask = offs_d < D_dim
            h_tile = tl.load(
                H_ptr + offs_n[:, None] * D_dim + offs_d[None, :],
                mask=n_mask[:, None] & d_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            e_tile = tl.load(
                E_ptr + offs_v[:, None] * D_dim + offs_d[None, :],
                mask=v_mask[:, None] & d_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            acc = acc + tl.dot(h_tile, tl.trans(e_tile), input_precision="ieee")

        pos_inf = float("inf")
        logits_tile = tl.where(v_mask[None, :], acc * lm_scale, neg_inf)
        tile_m = tl.reduce(logits_tile, axis=1, combine_fn=_tl_maximum_combine)
        m_new = tl.maximum(m_i, tile_m)
        m_new_fin = (m_new > neg_inf) & (m_new < pos_inf)
        scale_mask = m_new_fin & (m_i > neg_inf)
        scale_prev = tl.where(scale_mask, tl.exp(tl.where(scale_mask, m_i - m_new, 0.0)), 0.0)
        valid_diff = v_mask[None, :] & m_new_fin[:, None] & (logits_tile > neg_inf)
        exp_tile = tl.where(
            valid_diff,
            tl.exp(tl.where(valid_diff, logits_tile - m_new[:, None], 0.0)),
            0.0,
        )
        s_i = s_i * scale_prev + tl.sum(exp_tile, axis=1)
        m_i = m_new

    m_fin = (m_i > neg_inf) & (m_i < pos_inf)
    s_safe = tl.where(s_i > 0.0, s_i, 1.0)
    log_z = tl.where(m_fin, m_i + tl.log(s_safe), neg_inf)
    tl.store(LogZ_ptr + offs_n, log_z, mask=n_mask)


@triton.jit
def _k3_bwd_dh_kernel(
    H_ptr,
    E_ptr,
    LogZ_ptr,
    RowD_ptr,
    dH_ptr,
    N_rows,
    V_tot,
    D_dim: tl.constexpr,
    lm_scale,
    BLOCK_N: tl.constexpr,
    BLOCK_V: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Triton K3 backward (dH softmax part): tiled recompute without materializing [N, V] logits."""
    pid_n = tl.program_id(0)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    n_mask = offs_n < N_rows
    offs_d_base = tl.arange(0, BLOCK_D)
    neg_inf = -float("inf")
    pos_inf = float("inf")

    log_z = tl.load(LogZ_ptr + offs_n, mask=n_mask, other=0.0).to(tl.float32)
    row_d = tl.load(RowD_ptr + offs_n, mask=n_mask, other=0.0).to(tl.float32)

    n_v_tiles = tl.cdiv(V_tot, BLOCK_V)
    n_d_tiles = tl.cdiv(D_dim, BLOCK_D)
    for dt_out in range(0, n_d_tiles):
        offs_d_out = dt_out * BLOCK_D + offs_d_base
        d_out_mask = offs_d_out < D_dim
        dh_acc = tl.zeros([BLOCK_N, BLOCK_D], dtype=tl.float32)
        for vt in range(0, n_v_tiles):
            offs_v = vt * BLOCK_V + tl.arange(0, BLOCK_V)
            v_mask = offs_v < V_tot
            logits_acc = tl.zeros([BLOCK_N, BLOCK_V], dtype=tl.float32)
            for dt_in in range(0, n_d_tiles):
                offs_d = dt_in * BLOCK_D + offs_d_base
                d_mask = offs_d < D_dim
                h_t = tl.load(
                    H_ptr + offs_n[:, None] * D_dim + offs_d[None, :],
                    mask=n_mask[:, None] & d_mask[None, :],
                    other=0.0,
                ).to(tl.float32)
                e_t = tl.load(
                    E_ptr + offs_v[:, None] * D_dim + offs_d[None, :],
                    mask=v_mask[:, None] & d_mask[None, :],
                    other=0.0,
                ).to(tl.float32)
                logits_acc = logits_acc + tl.dot(h_t, tl.trans(e_t), input_precision="ieee")
            pos_inf = float("inf")
            scaled_logits = logits_acc * lm_scale
            valid_prob = (
                v_mask[None, :]
                & n_mask[:, None]
                & (log_z[:, None] > neg_inf)
                & (log_z[:, None] < pos_inf)
                & (scaled_logits > neg_inf)
                & (scaled_logits < pos_inf)
            )
            p_tile = tl.where(
                valid_prob,
                tl.exp(tl.where(valid_prob, scaled_logits - log_z[:, None], 0.0)),
                0.0,
            )
            w_tile = row_d[:, None] * p_tile
            e_out_tile = tl.load(
                E_ptr + offs_v[:, None] * D_dim + offs_d_out[None, :],
                mask=v_mask[:, None] & d_out_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            dh_acc = dh_acc + tl.dot(w_tile, e_out_tile, input_precision="ieee") * lm_scale
        tl.store(
            dH_ptr + offs_n[:, None] * D_dim + offs_d_out[None, :],
            dh_acc,
            mask=n_mask[:, None] & d_out_mask[None, :],
        )


@triton.jit
def _k3_bwd_de_kernel(
    H_ptr,
    E_ptr,
    LogZ_ptr,
    RowD_ptr,
    dE_ptr,
    N_rows,
    V_tot,
    D_dim: tl.constexpr,
    lm_scale,
    BLOCK_N: tl.constexpr,
    BLOCK_V: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Triton K3 backward (dE softmax part): tiled recompute without materializing [N, V] logits."""
    pid_v = tl.program_id(0)
    offs_v = pid_v * BLOCK_V + tl.arange(0, BLOCK_V)
    v_mask = offs_v < V_tot
    offs_d_base = tl.arange(0, BLOCK_D)
    neg_inf = -float("inf")
    pos_inf = float("inf")

    n_n_tiles = tl.cdiv(N_rows, BLOCK_N)
    n_d_tiles = tl.cdiv(D_dim, BLOCK_D)
    for dt_out in range(0, n_d_tiles):
        offs_d_out = dt_out * BLOCK_D + offs_d_base
        d_out_mask = offs_d_out < D_dim
        de_acc = tl.zeros([BLOCK_V, BLOCK_D], dtype=tl.float32)
        for nt in range(0, n_n_tiles):
            offs_n = nt * BLOCK_N + tl.arange(0, BLOCK_N)
            n_mask = offs_n < N_rows
            log_z = tl.load(LogZ_ptr + offs_n, mask=n_mask, other=0.0).to(tl.float32)
            row_d = tl.load(RowD_ptr + offs_n, mask=n_mask, other=0.0).to(tl.float32)

            logits_acc = tl.zeros([BLOCK_N, BLOCK_V], dtype=tl.float32)
            for dt_in in range(0, n_d_tiles):
                offs_d = dt_in * BLOCK_D + offs_d_base
                d_mask = offs_d < D_dim
                h_t = tl.load(
                    H_ptr + offs_n[:, None] * D_dim + offs_d[None, :],
                    mask=n_mask[:, None] & d_mask[None, :],
                    other=0.0,
                ).to(tl.float32)
                e_t = tl.load(
                    E_ptr + offs_v[:, None] * D_dim + offs_d[None, :],
                    mask=v_mask[:, None] & d_mask[None, :],
                    other=0.0,
                ).to(tl.float32)
                logits_acc = logits_acc + tl.dot(h_t, tl.trans(e_t), input_precision="ieee")
            pos_inf = float("inf")
            scaled_logits = logits_acc * lm_scale
            valid_prob = (
                v_mask[None, :]
                & n_mask[:, None]
                & (log_z[:, None] > neg_inf)
                & (log_z[:, None] < pos_inf)
                & (scaled_logits > neg_inf)
                & (scaled_logits < pos_inf)
            )
            p_tile = tl.where(
                valid_prob,
                tl.exp(tl.where(valid_prob, scaled_logits - log_z[:, None], 0.0)),
                0.0,
            )
            w_tile = row_d[:, None] * p_tile
            h_out_tile = tl.load(
                H_ptr + offs_n[:, None] * D_dim + offs_d_out[None, :],
                mask=n_mask[:, None] & d_out_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            de_acc = de_acc + tl.dot(tl.trans(w_tile), h_out_tile, input_precision="ieee") * lm_scale
        tl.store(
            dE_ptr + offs_v[:, None] * D_dim + offs_d_out[None, :],
            de_acc,
            mask=v_mask[:, None] & d_out_mask[None, :],
        )


# ==============================================================================
# Pure FP32 CPU & Rematerialized Reference Implementations (No FP64, No Scaffolds)
# ==============================================================================


def _apply_rot_vec_fp32(x: torch.Tensor, angles: torch.Tensor) -> torch.Tensor:
    d_k = int(x.shape[-1])
    xv = x.view(*x.shape[:-1], d_k // 2, 2)
    c = torch.cos(angles)
    s = torch.sin(angles)
    xe = xv[..., 0]
    xo = xv[..., 1]
    ye = c * xe - s * xo
    yo = s * xe + c * xo
    return torch.stack([ye, yo], dim=-1).reshape(*x.shape)


def _apply_rot_state_fp32(state: torch.Tensor, angles: torch.Tensor) -> torch.Tensor:
    b, h_r, d_k, d_v = state.shape
    sv = state.view(b, h_r, d_k // 2, 2, d_v)
    c = torch.cos(angles).unsqueeze(-1)
    s = torch.sin(angles).unsqueeze(-1)
    se = sv[..., 0, :]
    so = sv[..., 1, :]
    ye = c * se - s * so
    yo = s * se + c * so
    return torch.stack([ye, yo], dim=-2).reshape(b, h_r, d_k, d_v)


def _chunked_wy_chunk_step(
    qc: torch.Tensor,
    kc: torch.Tensor,
    vc: torch.Tensor,
    a_logit_c: torch.Tensor,
    b_pre_c: torch.Tensor,
    valid_c: torch.Tensor,
    reset_c: torch.Tensor | None,
    s_prev: torch.Tensor,
    tril_bool: torch.Tensor,
    tril_strict: torch.Tensor,
    eye_c: torch.Tensor,
    is_rot: bool,
    rot_theta: torch.Tensor | None = None,
    use_bf16_dot: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single C=64 chunk forward for Branch A (SO(2)+WY) or Branch B (FastDelta)."""
    b, h, c_sz, d_k = qc.shape
    v_bool = valid_c.unsqueeze(1)
    v_f = v_bool.unsqueeze(-1).to(dtype=qc.dtype)

    if reset_c is not None:
        r_active = reset_c & valid_c
        seg_id = torch.cumsum(r_active.to(dtype=torch.int32), dim=-1).unsqueeze(1)
        r_mask = r_active.unsqueeze(1)
    else:
        seg_id = qc.new_zeros((b, 1, c_sz), dtype=torch.int32)
        r_mask = qc.new_zeros((b, 1, c_sz), dtype=torch.bool)

    if is_rot:
        assert rot_theta is not None
        c_idx = torch.cumsum(valid_c.to(dtype=qc.dtype), dim=-1)
        angles_c = -(c_idx.view(b, 1, c_sz, 1) * rot_theta.view(1, h, 1, -1))
        exit_angles = c_idx[:, -1].view(b, 1, 1) * rot_theta.view(1, h, -1)
        q_eff = _apply_rot_vec_fp32(qc, angles_c) * v_f
        k_eff = _apply_rot_vec_fp32(kc, angles_c) * v_f
        be_c = torch.where(v_bool, torch.sigmoid(b_pre_c), b_pre_c.new_zeros(()))
    else:
        q_eff = qc * v_f
        k_eff = kc * v_f
        be_c = torch.where(v_bool, 2.0 * torch.sigmoid(b_pre_c), b_pre_c.new_zeros(()))

    v_eff = vc * v_f
    active_decay = v_bool & (~r_mask)
    log_a = torch.where(active_decay, F.logsigmoid(a_logit_c), a_logit_c.new_zeros(()))
    cs = torch.cumsum(log_a, dim=-1)
    diff = cs.unsqueeze(-1) - cs.unsqueeze(-2)
    same_seg = seg_id.unsqueeze(-1) == seg_id.unsqueeze(-2)
    g_mask = tril_bool.view(1, 1, c_sz, c_sz) & same_seg
    g_mat = torch.where(g_mask, torch.exp(torch.where(g_mask, diff, diff.new_zeros(()))), diff.new_zeros(()))

    seg_zero = seg_id == 0
    g_pref = torch.where(seg_zero, torch.exp(torch.where(seg_zero, cs, cs.new_zeros(()))), cs.new_zeros(()))
    last_seg = seg_id[..., -1:]
    same_end = seg_id == last_seg
    g_end = torch.where(same_end, torch.exp(torch.where(same_end, cs[..., -1:] - cs, cs.new_zeros(()))), cs.new_zeros(()))
    g_tot = torch.where(last_seg.squeeze(-1) == 0, torch.exp(cs[..., -1]), cs.new_zeros(()))

    if use_bf16_dot and qc.is_cuda:
        kk = torch.matmul(k_eff.to(torch.bfloat16), k_eff.to(torch.bfloat16).transpose(-1, -2)).to(torch.float32)
        qk = torch.matmul(q_eff.to(torch.bfloat16), k_eff.to(torch.bfloat16).transpose(-1, -2)).to(torch.float32)
    else:
        kk = torch.matmul(k_eff, k_eff.transpose(-1, -2))
        qk = torch.matmul(q_eff, k_eff.transpose(-1, -2))

    tril_sf = tril_strict.view(1, 1, c_sz, c_sz).to(dtype=qc.dtype)
    m_strict = be_c.unsqueeze(-1) * (g_mat * tril_sf) * kk
    l_mat = eye_c.view(1, 1, c_sz, c_sz) + m_strict
    w_rhs = be_c.unsqueeze(-1) * v_eff
    p_rhs = (be_c * g_pref).unsqueeze(-1) * k_eff
    wp = torch.linalg.solve_triangular(l_mat, torch.cat([w_rhs, p_rhs], dim=-1), upper=False, unitriangular=True)
    w_all, p_all = wp[..., :d_k], wp[..., d_k:]

    a_qk = qk * g_mat
    q_g = q_eff * g_pref.unsqueeze(-1)
    k_end = k_eff * g_end.unsqueeze(-1)

    if is_rot:
        u_c = w_all - torch.matmul(p_all, s_prev)
        o_c = torch.matmul(q_g, s_prev) + torch.matmul(a_qk, u_c)
        s_hat_last = g_tot.view(b, h, 1, 1) * s_prev + torch.matmul(k_end.transpose(-1, -2), u_c)
        s_next = _apply_rot_state_fp32(s_hat_last, exit_angles)
    else:
        s_t = s_prev.transpose(-1, -2)
        u_c = w_all - torch.matmul(p_all, s_t)
        o_c = torch.matmul(q_g, s_t) + torch.matmul(a_qk, u_c)
        s_next = g_tot.view(b, h, 1, 1) * s_prev + torch.matmul(u_c.transpose(-1, -2), k_end)

    return o_c * v_f, s_next


def _pad_chunk_seq(t: torch.Tensor, pad_r: int, val: float | bool = 0.0) -> torch.Tensor:
    if pad_r <= 0:
        return t
    pad_dims = (0, 0) * (t.dim() - 2) + (0, pad_r)
    return F.pad(t, pad_dims, value=val)


class _FusedChunkL0WYDeltaFn(torch.autograd.Function):
    """Autograd Function for K1 with strict chunk-boundary (C=64) rematerialization."""

    @staticmethod
    def forward(
        ctx: Any,
        q_rot: torch.Tensor,
        k_rot: torch.Tensor,
        v_rot: torch.Tensor,
        g_rot: torch.Tensor,
        b_rot: torch.Tensor,
        q_d: torch.Tensor,
        k_d: torch.Tensor,
        v_d: torch.Tensor,
        a_d: torch.Tensor,
        b_d: torch.Tensor,
        rot_theta: torch.Tensor,
        valid_tok: torch.Tensor,
        s_rot_init: torch.Tensor,
        s_delta_init: torch.Tensor,
        l0_reset_mask: torch.Tensor | None,
        chunk_size: int,
        bf16: bool,
        debug_fp32: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        b, t_len, h_rot, d_head = q_rot.shape
        h_delta = q_d.shape[2]
        c_sz = int(chunk_size)
        pad_r = (c_sz - (t_len % c_sz)) % c_sz
        t_pad = t_len + pad_r
        n_c = t_pad // c_sz

        dev = q_rot.device
        dtype = q_rot.dtype
        s_rot_ckpts = torch.empty((b, n_c, h_rot, d_head, d_head), device=dev, dtype=dtype)
        s_delta_ckpts = torch.empty((b, n_c, h_delta, d_head, d_head), device=dev, dtype=dtype)

        use_triton_cuda = (
            (dev.type == "cuda")
            and (not debug_fp32)
            and (c_sz >= 16)
            and (c_sz <= 64)
            and ((c_sz & (c_sz - 1)) == 0)
            and (d_head >= 32)
            and (d_head <= 128)
            and ((d_head & (d_head - 1)) == 0)
        )
        if use_triton_cuda:
            # Branch A: SO(2)+WY Triton kernel (zero-copy: kernels already mask t_offs < T_len)
            y_rot = torch.empty((b, t_len, h_rot, d_head), device=dev, dtype=dtype)
            s_rot_cur = s_rot_init.contiguous()
            s_rot_final = torch.empty_like(s_rot_cur)
            qr_c = q_rot.contiguous()
            kr_c = k_rot.contiguous()
            vr_c = v_rot.contiguous()
            gr_c = g_rot.contiguous()
            br_c = b_rot.contiguous()
            th_c = rot_theta.contiguous()
            valid_c = valid_tok.contiguous()
            r_in = l0_reset_mask.contiguous() if l0_reset_mask is not None else valid_c
            _k1_rot_fwd_kernel[(b, h_rot)](
                qr_c, kr_c, vr_c, gr_c, br_c, th_c,
                valid_c, r_in, s_rot_cur, s_rot_ckpts, y_rot, s_rot_final,
                qr_c.stride(0), qr_c.stride(1), qr_c.stride(2), qr_c.stride(3),
                gr_c.stride(0), gr_c.stride(1), gr_c.stride(2),
                th_c.stride(0), th_c.stride(1),
                valid_c.stride(0), valid_c.stride(1),
                s_rot_cur.stride(0), s_rot_cur.stride(1), s_rot_cur.stride(2), s_rot_cur.stride(3),
                s_rot_ckpts.stride(0), s_rot_ckpts.stride(1), s_rot_ckpts.stride(2),
                s_rot_ckpts.stride(3), s_rot_ckpts.stride(4),
                t_len, n_c, l0_reset_mask is not None, c_sz, d_head, d_head // 2, bf16,
            )
            s_rot_cur = s_rot_final

            # Branch B: FastDelta Triton kernel
            y_delta = torch.empty((b, t_len, h_delta, d_head), device=dev, dtype=dtype)
            s_delta_cur = s_delta_init.contiguous()
            s_delta_final = torch.empty_like(s_delta_cur)
            qd_c = q_d.contiguous()
            kd_c = k_d.contiguous()
            vd_c = v_d.contiguous()
            ad_c = a_d.contiguous()
            bd_c = b_d.contiguous()
            _k1_delta_fwd_kernel[(b, h_delta)](
                qd_c, kd_c, vd_c, ad_c, bd_c,
                valid_c, r_in, s_delta_cur, s_delta_ckpts, y_delta, s_delta_final,
                qd_c.stride(0), qd_c.stride(1), qd_c.stride(2), qd_c.stride(3),
                ad_c.stride(0), ad_c.stride(1), ad_c.stride(2),
                valid_c.stride(0), valid_c.stride(1),
                s_delta_cur.stride(0), s_delta_cur.stride(1), s_delta_cur.stride(2), s_delta_cur.stride(3),
                s_delta_ckpts.stride(0), s_delta_ckpts.stride(1), s_delta_ckpts.stride(2),
                s_delta_ckpts.stride(3), s_delta_ckpts.stride(4),
                t_len, n_c, l0_reset_mask is not None, c_sz, d_head, bf16,
            )
            s_delta_cur = s_delta_final
        else:
            valid_p = (F.pad(valid_tok, (0, pad_r), value=False) if pad_r > 0 else valid_tok).contiguous()
            reset_p = (
                (F.pad(l0_reset_mask, (0, pad_r), value=False) if pad_r > 0 else l0_reset_mask).contiguous()
                if l0_reset_mask is not None
                else None
            )
            qr_p = _pad_chunk_seq(q_rot, pad_r, 0.0).view(b, n_c, c_sz, h_rot, d_head).transpose(2, 3)
            kr_p = _pad_chunk_seq(k_rot, pad_r, 0.0).view(b, n_c, c_sz, h_rot, d_head).transpose(2, 3)
            vr_p = _pad_chunk_seq(v_rot, pad_r, 0.0).view(b, n_c, c_sz, h_rot, d_head).transpose(2, 3)
            gr_p = _pad_chunk_seq(g_rot, pad_r, 0.0).view(b, n_c, c_sz, h_rot).transpose(2, 3)
            br_p = _pad_chunk_seq(b_rot, pad_r, 0.0).view(b, n_c, c_sz, h_rot).transpose(2, 3)

            qd_p = _pad_chunk_seq(q_d, pad_r, 0.0).view(b, n_c, c_sz, h_delta, d_head).transpose(2, 3)
            kd_p = _pad_chunk_seq(k_d, pad_r, 0.0).view(b, n_c, c_sz, h_delta, d_head).transpose(2, 3)
            vd_p = _pad_chunk_seq(v_d, pad_r, 0.0).view(b, n_c, c_sz, h_delta, d_head).transpose(2, 3)
            ad_p = _pad_chunk_seq(a_d, pad_r, 0.0).view(b, n_c, c_sz, h_delta).transpose(2, 3)
            bd_p = _pad_chunk_seq(b_d, pad_r, 0.0).view(b, n_c, c_sz, h_delta).transpose(2, 3)

            valid_chunks = valid_p.view(b, n_c, c_sz)
            reset_chunks = reset_p.view(b, n_c, c_sz) if reset_p is not None else None
            tril_bool = torch.tril(torch.ones((c_sz, c_sz), device=dev, dtype=torch.bool))
            tril_strict = torch.tril(torch.ones((c_sz, c_sz), device=dev, dtype=torch.bool), diagonal=-1)
            eye_c = torch.eye(c_sz, device=dev, dtype=dtype)

            s_delta_cur = s_delta_init
            yd_chunks: list[torch.Tensor] = []
            for ci in range(n_c):
                s_delta_ckpts[:, ci].copy_(s_delta_cur)
                rc = None if reset_chunks is None else reset_chunks[:, ci]
                od, s_delta_cur = _chunked_wy_chunk_step(
                    qd_p[:, ci], kd_p[:, ci], vd_p[:, ci], ad_p[:, ci], bd_p[:, ci],
                    valid_chunks[:, ci], rc, s_delta_cur,
                    tril_bool, tril_strict, eye_c, is_rot=False, rot_theta=None,
                    use_bf16_dot=False,
                )
                yd_chunks.append(od)
            y_delta = torch.cat(yd_chunks, dim=2).transpose(1, 2).reshape(b, t_pad, h_delta, d_head)[:, :t_len]

            s_rot_cur = s_rot_init
            yr_chunks: list[torch.Tensor] = []
            for ci in range(n_c):
                s_rot_ckpts[:, ci].copy_(s_rot_cur)
                rc = None if reset_chunks is None else reset_chunks[:, ci]
                or_c, s_rot_cur = _chunked_wy_chunk_step(
                    qr_p[:, ci], kr_p[:, ci], vr_p[:, ci], gr_p[:, ci], br_p[:, ci],
                    valid_chunks[:, ci], rc, s_rot_cur,
                    tril_bool, tril_strict, eye_c, is_rot=True, rot_theta=rot_theta,
                    use_bf16_dot=False,
                )
                yr_chunks.append(or_c)
            y_rot = torch.cat(yr_chunks, dim=2).transpose(1, 2).reshape(b, t_pad, h_rot, d_head)[:, :t_len]

        ctx.chunk_size = c_sz
        ctx.t_len = t_len
        ctx.bf16 = bool(bf16)
        ctx.debug_fp32 = bool(debug_fp32)
        ctx.has_reset = l0_reset_mask is not None
        if l0_reset_mask is not None:
            ctx.save_for_backward(
                q_rot, k_rot, v_rot, g_rot, b_rot,
                q_d, k_d, v_d, a_d, b_d,
                rot_theta, valid_tok, s_rot_ckpts, s_delta_ckpts, l0_reset_mask,
            )
        else:
            ctx.save_for_backward(
                q_rot, k_rot, v_rot, g_rot, b_rot,
                q_d, k_d, v_d, a_d, b_d,
                rot_theta, valid_tok, s_rot_ckpts, s_delta_ckpts,
            )
        return y_rot, y_delta, s_rot_cur, s_delta_cur

    @staticmethod
    def backward(
        ctx: Any,
        dy_rot: torch.Tensor,
        dy_delta: torch.Tensor,
        ds_rot_final: torch.Tensor,
        ds_delta_final: torch.Tensor,
    ) -> tuple[torch.Tensor | None, ...]:
        saved = ctx.saved_tensors
        (
            q_rot, k_rot, v_rot, g_rot, b_rot,
            q_d, k_d, v_d, a_d, b_d,
            rot_theta, valid_tok, s_rot_ckpts, s_delta_ckpts,
        ) = saved[:14]
        l0_reset_mask = saved[14] if ctx.has_reset else None

        b, t_len, h_rot, d_head = q_rot.shape
        h_delta = q_d.shape[2]
        c_sz = int(ctx.chunk_size)
        pad_r = (c_sz - (t_len % c_sz)) % c_sz
        t_pad = t_len + pad_r
        n_c = t_pad // c_sz
        dev = q_rot.device
        dtype = q_rot.dtype

        if (
            (dev.type == "cuda")
            and (not ctx.debug_fp32)
            and (c_sz >= 16)
            and (c_sz <= 64)
            and ((c_sz & (c_sz - 1)) == 0)
            and (d_head >= 32)
            and (d_head <= 128)
            and ((d_head & (d_head - 1)) == 0)
        ):
            valid_c = valid_tok.contiguous()
            r_in = l0_reset_mask.contiguous() if l0_reset_mask is not None else valid_c
            # Ensure contiguous BEFORE stride extraction (zero-copy: kernels mask t_offs < T_len)
            qr_c = q_rot.contiguous()
            kr_c = k_rot.contiguous()
            vr_c = v_rot.contiguous()
            gr_c = g_rot.contiguous()
            br_c = b_rot.contiguous()
            dyr_c = dy_rot.contiguous()
            ds_rot_c = ds_rot_final.contiguous()
            th_c = rot_theta.contiguous()
            sr_ck_c = s_rot_ckpts.contiguous()

            dq_rot = torch.empty_like(qr_c)
            dk_rot = torch.empty_like(kr_c)
            dv_rot = torch.empty_like(vr_c)
            dg_rot = torch.empty_like(gr_c)
            db_rot = torch.empty_like(br_c)
            ds_rot_cur = torch.empty_like(ds_rot_c)

            _k1_rot_bwd_kernel[(b, h_rot)](
                qr_c, kr_c, vr_c, gr_c, br_c, th_c,
                valid_c, r_in, sr_ck_c, dyr_c, ds_rot_c,
                dq_rot, dk_rot, dv_rot, dg_rot, db_rot, ds_rot_cur,
                qr_c.stride(0), qr_c.stride(1), qr_c.stride(2), qr_c.stride(3),
                gr_c.stride(0), gr_c.stride(1), gr_c.stride(2),
                th_c.stride(0), th_c.stride(1),
                valid_c.stride(0), valid_c.stride(1),
                ds_rot_c.stride(0), ds_rot_c.stride(1), ds_rot_c.stride(2), ds_rot_c.stride(3),
                sr_ck_c.stride(0), sr_ck_c.stride(1), sr_ck_c.stride(2), sr_ck_c.stride(3), sr_ck_c.stride(4),
                t_len, n_c, ctx.has_reset, c_sz, d_head, d_head // 2, ctx.bf16,
                num_stages=(2 if ctx.bf16 else 1),
            )

            qd_c = q_d.contiguous()
            kd_c = k_d.contiguous()
            vd_c = v_d.contiguous()
            ad_c = a_d.contiguous()
            bd_c = b_d.contiguous()
            dyd_c = dy_delta.contiguous()
            ds_delta_c = ds_delta_final.contiguous()
            sd_ck_c = s_delta_ckpts.contiguous()

            dq_d = torch.empty_like(qd_c)
            dk_d = torch.empty_like(kd_c)
            dv_d = torch.empty_like(vd_c)
            da_d = torch.empty_like(ad_c)
            db_d = torch.empty_like(bd_c)
            ds_delta_cur = torch.empty_like(ds_delta_c)

            _k1_delta_bwd_kernel[(b, h_delta)](
                qd_c, kd_c, vd_c, ad_c, bd_c,
                valid_c, r_in, sd_ck_c, dyd_c, ds_delta_c,
                dq_d, dk_d, dv_d, da_d, db_d, ds_delta_cur,
                qd_c.stride(0), qd_c.stride(1), qd_c.stride(2), qd_c.stride(3),
                ad_c.stride(0), ad_c.stride(1), ad_c.stride(2),
                valid_c.stride(0), valid_c.stride(1),
                ds_delta_c.stride(0), ds_delta_c.stride(1), ds_delta_c.stride(2), ds_delta_c.stride(3),
                sd_ck_c.stride(0), sd_ck_c.stride(1), sd_ck_c.stride(2), sd_ck_c.stride(3), sd_ck_c.stride(4),
                t_len, n_c, ctx.has_reset, c_sz, d_head, ctx.bf16,
                num_stages=(2 if ctx.bf16 else 1),
            )
        else:
            valid_p = (F.pad(valid_tok, (0, pad_r), value=False) if pad_r > 0 else valid_tok).contiguous()
            reset_p = (
                (F.pad(l0_reset_mask, (0, pad_r), value=False) if pad_r > 0 else l0_reset_mask).contiguous()
                if l0_reset_mask is not None
                else None
            )
            valid_chunks = valid_p.view(b, n_c, c_sz)
            reset_chunks = reset_p.view(b, n_c, c_sz) if reset_p is not None else None
            tril_bool = torch.tril(torch.ones((c_sz, c_sz), device=dev, dtype=torch.bool))
            tril_strict = torch.tril(torch.ones((c_sz, c_sz), device=dev, dtype=torch.bool), diagonal=-1)
            eye_c = torch.eye(c_sz, device=dev, dtype=dtype)

            qr_p = _pad_chunk_seq(q_rot, pad_r, 0.0).view(b, n_c, c_sz, h_rot, d_head).transpose(2, 3)
            kr_p = _pad_chunk_seq(k_rot, pad_r, 0.0).view(b, n_c, c_sz, h_rot, d_head).transpose(2, 3)
            vr_p = _pad_chunk_seq(v_rot, pad_r, 0.0).view(b, n_c, c_sz, h_rot, d_head).transpose(2, 3)
            gr_p = _pad_chunk_seq(g_rot, pad_r, 0.0).view(b, n_c, c_sz, h_rot).transpose(2, 3)
            br_p = _pad_chunk_seq(b_rot, pad_r, 0.0).view(b, n_c, c_sz, h_rot).transpose(2, 3)
            dyr_p = _pad_chunk_seq(dy_rot, pad_r, 0.0).view(b, n_c, c_sz, h_rot, d_head).transpose(2, 3)

            dqr_chunks: list[torch.Tensor] = [qr_p.new_zeros((b, h_rot, c_sz, d_head)) for _ in range(n_c)]
            dkr_chunks: list[torch.Tensor] = [kr_p.new_zeros((b, h_rot, c_sz, d_head)) for _ in range(n_c)]
            dvr_chunks: list[torch.Tensor] = [vr_p.new_zeros((b, h_rot, c_sz, d_head)) for _ in range(n_c)]
            dgr_chunks: list[torch.Tensor] = [gr_p.new_zeros((b, h_rot, c_sz)) for _ in range(n_c)]
            dbr_chunks: list[torch.Tensor] = [br_p.new_zeros((b, h_rot, c_sz)) for _ in range(n_c)]

            ds_rot_cur = ds_rot_final
            for ci in range(n_c - 1, -1, -1):
                rc = None if reset_chunks is None else reset_chunks[:, ci]
                with torch.enable_grad():
                    q_c = qr_p[:, ci].clone().requires_grad_(True)
                    k_c = kr_p[:, ci].clone().requires_grad_(True)
                    v_c = vr_p[:, ci].clone().requires_grad_(True)
                    g_c = gr_p[:, ci].clone().requires_grad_(True)
                    b_c = br_p[:, ci].clone().requires_grad_(True)
                    s_c = s_rot_ckpts[:, ci].clone().requires_grad_(True)
                    o_c, s_n = _chunked_wy_chunk_step(
                        q_c, k_c, v_c, g_c, b_c, valid_chunks[:, ci], rc, s_c,
                        tril_bool, tril_strict, eye_c, is_rot=True, rot_theta=rot_theta,
                        use_bf16_dot=False,
                    )
                    g_out = torch.autograd.grad(
                        outputs=(o_c, s_n),
                        inputs=(q_c, k_c, v_c, g_c, b_c, s_c),
                        grad_outputs=(dyr_p[:, ci], ds_rot_cur),
                        allow_unused=True,
                    )
                dqr_chunks[ci] = g_out[0] if g_out[0] is not None else q_c.new_zeros(q_c.shape)
                dkr_chunks[ci] = g_out[1] if g_out[1] is not None else k_c.new_zeros(k_c.shape)
                dvr_chunks[ci] = g_out[2] if g_out[2] is not None else v_c.new_zeros(v_c.shape)
                dgr_chunks[ci] = g_out[3] if g_out[3] is not None else g_c.new_zeros(g_c.shape)
                dbr_chunks[ci] = g_out[4] if g_out[4] is not None else b_c.new_zeros(b_c.shape)
                ds_rot_cur = g_out[5] if g_out[5] is not None else s_c.new_zeros(s_c.shape)

            dq_rot = torch.cat(dqr_chunks, dim=2).transpose(1, 2).reshape(b, t_pad, h_rot, d_head)[:, :t_len]
            dk_rot = torch.cat(dkr_chunks, dim=2).transpose(1, 2).reshape(b, t_pad, h_rot, d_head)[:, :t_len]
            dv_rot = torch.cat(dvr_chunks, dim=2).transpose(1, 2).reshape(b, t_pad, h_rot, d_head)[:, :t_len]
            dg_rot = torch.cat(dgr_chunks, dim=2).transpose(1, 2).reshape(b, t_pad, h_rot)[:, :t_len]
            db_rot = torch.cat(dbr_chunks, dim=2).transpose(1, 2).reshape(b, t_pad, h_rot)[:, :t_len]

            qd_p = _pad_chunk_seq(q_d, pad_r, 0.0).view(b, n_c, c_sz, h_delta, d_head).transpose(2, 3)
            kd_p = _pad_chunk_seq(k_d, pad_r, 0.0).view(b, n_c, c_sz, h_delta, d_head).transpose(2, 3)
            vd_p = _pad_chunk_seq(v_d, pad_r, 0.0).view(b, n_c, c_sz, h_delta, d_head).transpose(2, 3)
            ad_p = _pad_chunk_seq(a_d, pad_r, 0.0).view(b, n_c, c_sz, h_delta).transpose(2, 3)
            bd_p = _pad_chunk_seq(b_d, pad_r, 0.0).view(b, n_c, c_sz, h_delta).transpose(2, 3)
            dyd_p = _pad_chunk_seq(dy_delta, pad_r, 0.0).view(b, n_c, c_sz, h_delta, d_head).transpose(2, 3)

            dqd_chunks: list[torch.Tensor] = [qd_p.new_zeros((b, h_delta, c_sz, d_head)) for _ in range(n_c)]
            dkd_chunks: list[torch.Tensor] = [kd_p.new_zeros((b, h_delta, c_sz, d_head)) for _ in range(n_c)]
            dvd_chunks: list[torch.Tensor] = [vd_p.new_zeros((b, h_delta, c_sz, d_head)) for _ in range(n_c)]
            dad_chunks: list[torch.Tensor] = [ad_p.new_zeros((b, h_delta, c_sz)) for _ in range(n_c)]
            dbd_chunks: list[torch.Tensor] = [bd_p.new_zeros((b, h_delta, c_sz)) for _ in range(n_c)]

            ds_delta_cur = ds_delta_final
            for ci in range(n_c - 1, -1, -1):
                rc = None if reset_chunks is None else reset_chunks[:, ci]
                with torch.enable_grad():
                    q_c = qd_p[:, ci].clone().requires_grad_(True)
                    k_c = kd_p[:, ci].clone().requires_grad_(True)
                    v_c = vd_p[:, ci].clone().requires_grad_(True)
                    a_c = ad_p[:, ci].clone().requires_grad_(True)
                    b_c = bd_p[:, ci].clone().requires_grad_(True)
                    s_c = s_delta_ckpts[:, ci].clone().requires_grad_(True)
                    o_c, s_n = _chunked_wy_chunk_step(
                        q_c, k_c, v_c, a_c, b_c, valid_chunks[:, ci], rc, s_c,
                        tril_bool, tril_strict, eye_c, is_rot=False, rot_theta=None,
                        use_bf16_dot=False,
                    )
                    g_out = torch.autograd.grad(
                        outputs=(o_c, s_n),
                        inputs=(q_c, k_c, v_c, a_c, b_c, s_c),
                        grad_outputs=(dyd_p[:, ci], ds_delta_cur),
                        allow_unused=True,
                    )
                dqd_chunks[ci] = g_out[0] if g_out[0] is not None else q_c.new_zeros(q_c.shape)
                dkd_chunks[ci] = g_out[1] if g_out[1] is not None else k_c.new_zeros(k_c.shape)
                dvd_chunks[ci] = g_out[2] if g_out[2] is not None else v_c.new_zeros(v_c.shape)
                dad_chunks[ci] = g_out[3] if g_out[3] is not None else a_c.new_zeros(a_c.shape)
                dbd_chunks[ci] = g_out[4] if g_out[4] is not None else b_c.new_zeros(b_c.shape)
                ds_delta_cur = g_out[5] if g_out[5] is not None else s_c.new_zeros(s_c.shape)

            dq_d = torch.cat(dqd_chunks, dim=2).transpose(1, 2).reshape(b, t_pad, h_delta, d_head)[:, :t_len]
            dk_d = torch.cat(dkd_chunks, dim=2).transpose(1, 2).reshape(b, t_pad, h_delta, d_head)[:, :t_len]
            dv_d = torch.cat(dvd_chunks, dim=2).transpose(1, 2).reshape(b, t_pad, h_delta, d_head)[:, :t_len]
            da_d = torch.cat(dad_chunks, dim=2).transpose(1, 2).reshape(b, t_pad, h_delta)[:, :t_len]
            db_d = torch.cat(dbd_chunks, dim=2).transpose(1, 2).reshape(b, t_pad, h_delta)[:, :t_len]

        return (
            dq_rot, dk_rot, dv_rot, dg_rot, db_rot,
            dq_d, dk_d, dv_d, da_d, db_d,
            None, None, ds_rot_cur, ds_delta_cur,
            None, None, None, None,
        )


def fused_chunk_l0_wy_delta(
    q_rot: torch.Tensor,
    k_rot: torch.Tensor,
    v_rot: torch.Tensor,
    g_rot: torch.Tensor,
    b_rot: torch.Tensor,
    q_d: torch.Tensor,
    k_d: torch.Tensor,
    v_d: torch.Tensor,
    a_d: torch.Tensor,
    b_d: torch.Tensor,
    rot_theta: torch.Tensor,
    valid_tok: torch.Tensor,
    s_rot_init: torch.Tensor,
    s_delta_init: torch.Tensor,
    l0_reset_mask: torch.Tensor | None = None,
    chunk_size: int = 64,
    bf16: bool = True,
    debug_fp32: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """K1: Fused chunked C=64 L0 (Low-Freq SO(2)+WY || FastDelta) with boundary rematerialization."""
    return _FusedChunkL0WYDeltaFn.apply(
        q_rot, k_rot, v_rot, g_rot, b_rot,
        q_d, k_d, v_d, a_d, b_d,
        rot_theta, valid_tok, s_rot_init, s_delta_init,
        l0_reset_mask, int(chunk_size), bool(bf16), bool(debug_fp32),
    )


# ==============================================================================
# K2 Reference & Autograd Function: Direct FP32 Square-Root Cholesky SPD8
# ==============================================================================


def _tril_indices_for_dim(d_dim: int) -> tuple[tuple[int, ...], tuple[int, ...]]:
    if d_dim == _SPD8_D:
        return _TRIL_I, _TRIL_J
    tril_i = tuple(i for i in range(d_dim) for j in range(i))
    tril_j = tuple(j for i in range(d_dim) for j in range(i))
    return tril_i, tril_j


def unpack_tril_d(L_vec: torch.Tensor, d_dim: int, apply_softplus_diag: bool = False) -> torch.Tensor:
    """Unpack d*(d+1)/2 vector into [..., d, d] lower-triangular Cholesky factor L."""
    batch_shape = L_vec.shape[:-1]
    L = L_vec.new_zeros((*batch_shape, d_dim, d_dim))
    raw_diag = L_vec[..., :d_dim]
    if apply_softplus_diag:
        diag = F.softplus(raw_diag) + 1e-5
    else:
        diag = torch.where(raw_diag > 1e-5, raw_diag, raw_diag.new_full((), 1e-5))
    idx = torch.arange(d_dim, device=L_vec.device)
    L[..., idx, idx] = diag
    tril_i, tril_j = _tril_indices_for_dim(d_dim)
    L[..., tril_i, tril_j] = L_vec[..., d_dim:]
    return L


def unpack_tril_grad_d(dL_vec: torch.Tensor, d_dim: int) -> torch.Tensor:
    """Unpack gradient vector directly into [..., d, d] without flooring."""
    batch_shape = dL_vec.shape[:-1]
    dL = dL_vec.new_zeros((*batch_shape, d_dim, d_dim))
    idx = torch.arange(d_dim, device=dL_vec.device)
    dL[..., idx, idx] = dL_vec[..., :d_dim]
    tril_i, tril_j = _tril_indices_for_dim(d_dim)
    dL[..., tril_i, tril_j] = dL_vec[..., d_dim:]
    return dL


def pack_tril_d(L_mat: torch.Tensor, d_dim: int) -> torch.Tensor:
    """Pack [..., d, d] lower-triangular L into [diag(d), off_tril(d*(d-1)/2)]."""
    idx = torch.arange(d_dim, device=L_mat.device)
    diag = L_mat[..., idx, idx]
    tril_i, tril_j = _tril_indices_for_dim(d_dim)
    off = L_mat[..., tril_i, tril_j]
    return torch.cat([diag, off], dim=-1)


def unpack_tril8(L_vec: torch.Tensor, apply_softplus_diag: bool = False) -> torch.Tensor:
    """Unpack 36-vector [..., 36] into [..., 8, 8] lower-triangular Cholesky factor L."""
    return unpack_tril_d(L_vec, _SPD8_D, apply_softplus_diag=apply_softplus_diag)


def unpack_tril8_grad(dL_vec: torch.Tensor) -> torch.Tensor:
    """Unpack gradient vector [..., 36] directly into [..., 8, 8] without flooring."""
    return unpack_tril_grad_d(dL_vec, _SPD8_D)


def pack_tril8(L_mat: torch.Tensor) -> torch.Tensor:
    """Pack [..., 8, 8] lower-triangular L into 36-vector [diag(8), off_tril(28)]."""
    return pack_tril_d(L_mat, _SPD8_D)


def _cholupdate_rank1(L_mat: torch.Tensor, x_vec: torch.Tensor) -> torch.Tensor:
    """Exact rank-1 Cholesky update L_new L_new^T = L L^T + x x^T in FP32 without squaring L."""
    d_dim = int(L_mat.shape[-1])
    cols: list[torch.Tensor] = [L_mat[..., k].clone() for k in range(d_dim)]
    x_rows: list[torch.Tensor] = [x_vec[..., i] for i in range(d_dim)]
    for k in range(d_dim):
        l_kk = cols[k][..., k]
        x_k = x_rows[k]
        r = torch.sqrt(l_kk * l_kk + x_k * x_k)
        c = r / l_kk
        s = x_k / l_kk
        new_col = cols[k].clone()
        new_col[..., k] = r
        for i in range(k + 1, d_dim):
            l_ik = cols[k][..., i]
            x_i = x_rows[i]
            l_new_ik = (l_ik + s * x_i) / c
            new_col[..., i] = l_new_ik
            x_rows[i] = (x_i - s * l_ik) / c
        cols[k] = new_col
    return torch.stack(cols, dim=-1)


def _cholupdate_diag_floor(L_mat: torch.Tensor, p_scalar: torch.Tensor) -> torch.Tensor:
    """Apply L_new L_new^T = L L^T + p^2 * I_d directly in square-root space (guarantees min_eig >= p^2)."""
    d_dim = int(L_mat.shape[-1])
    cols: list[torch.Tensor] = [L_mat[..., k].clone() for k in range(d_dim)]
    for j in range(d_dim):
        x_rows: dict[int, torch.Tensor] = {j: p_scalar}
        for i in range(j + 1, d_dim):
            x_rows[i] = p_scalar.new_zeros(p_scalar.shape)
        for k in range(j, d_dim):
            l_kk = cols[k][..., k]
            x_k = x_rows[k]
            r = torch.sqrt(l_kk * l_kk + x_k * x_k)
            c = r / l_kk
            s = x_k / l_kk
            new_col = cols[k].clone()
            new_col[..., k] = r
            for i in range(k + 1, d_dim):
                l_ik = cols[k][..., i]
                x_i = x_rows[i]
                l_new_ik = (l_ik + s * x_i) / c
                new_col[..., i] = l_new_ik
                x_rows[i] = (x_i - s * l_ik) / c
            cols[k] = new_col
    return torch.stack(cols, dim=-1)


def _k2_chunk_forward(
    v_obs_c: torch.Tensor,
    r_write_c: torch.Tensor,
    p_bias_c: torch.Tensor,
    rho_c: torch.Tensor,
    valid_c: torch.Tensor,
    mu_cur: torch.Tensor,
    L_cur: torch.Tensor,
    prior_scale: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run one segment of Direct FP32 Square-Root Cholesky SPDd updates."""
    b, c_len, h_l1, _ = r_write_c.shape
    d_dim = int(v_obs_c.shape[-1])
    readout_list: list[torch.Tensor] = []
    dlogdet_list: list[torch.Tensor] = []
    mahal_list: list[torch.Tensor] = []
    idx_d = torch.arange(d_dim, device=v_obs_c.device)
    zero_ro = v_obs_c.new_zeros((b, h_l1, 2 * d_dim))
    zero_sc = v_obs_c.new_zeros((b, h_l1))

    for t in range(c_len):
        vm_b = valid_c[:, t].view(b, 1, 1, 1)
        vt = v_obs_c[:, t].unsqueeze(2)
        rw = r_write_c[:, t]
        pb = p_bias_c[:, t]
        rho_t = rho_c[:, t].unsqueeze(-1)

        diag_before = L_cur[..., idx_d, idx_d]
        err = vt - mu_cur
        whitened = torch.einsum("bhndc,bhnd->bhnc", L_cur, err)
        mahal_b = (whitened * whitened).sum(dim=-1)

        p_read = torch.softmax(-0.5 * mahal_b + pb, dim=-1)
        mahal_t = (p_read * mahal_b).sum(dim=-1)

        sqrt_rho = torch.sqrt(rho_t)
        L_scaled = sqrt_rho.unsqueeze(-1).unsqueeze(-1) * L_cur
        u_vec = torch.sqrt(rw + 1e-12).unsqueeze(-1) * err
        L_1 = _cholupdate_rank1(L_scaled, u_vec)
        p_floor = torch.sqrt((1.0 - rho_t) * (float(prior_scale) * float(prior_scale)) + 1e-10)
        L_cand = _cholupdate_diag_floor(L_1, p_floor)
        mu_cand = mu_cur + rw.unsqueeze(-1) * err

        L_next = torch.where(vm_b.unsqueeze(-1), L_cand, L_cur)
        mu_next = torch.where(vm_b, mu_cand, mu_cur)

        diag_after = L_next[..., idx_d, idx_d]
        dlogdet_b = 2.0 * (torch.log(diag_after) - torch.log(diag_before)).sum(dim=-1)
        rw_norm = rw / (rw.sum(dim=-1, keepdim=True) + 1e-8)
        dlogdet_t = (rw_norm * dlogdet_b).sum(dim=-1)

        ro_vec = torch.cat([mu_next, diag_after], dim=-1)
        ro_t = (p_read.unsqueeze(-1) * ro_vec).sum(dim=2)

        v_row = valid_c[:, t].view(b, 1)
        readout_list.append(torch.where(v_row.unsqueeze(-1), ro_t, zero_ro))
        dlogdet_list.append(torch.where(v_row, dlogdet_t, zero_sc))
        mahal_list.append(torch.where(v_row, mahal_t, zero_sc))
        L_cur = L_next
        mu_cur = mu_next

    return (
        torch.stack(readout_list, dim=1),
        torch.stack(dlogdet_list, dim=1),
        torch.stack(mahal_list, dim=1),
        mu_cur,
        L_cur,
    )


class _FusedSqrtSPD8CholeskyTritonFn(torch.autograd.Function):
    """Fast per-booth K2 Triton CUDA autograd Function (grid=(B, H_L1, N_B), O(T) backward)."""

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
        ckpt_stride: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        b, t_len, h_l1, n_booths = r_write.shape
        d_dim = int(v_obs.shape[-1])
        stride = int(ckpt_stride)
        n_c = (t_len + stride - 1) // stride
        dev = v_obs.device

        v_c = v_obs.contiguous()
        r_c = r_write.contiguous()
        rh_c = rho_decay.contiguous()
        val_c = valid_tok.contiguous()
        mu0_c = mu_init.contiguous()
        L0_c = L_init.contiguous()

        mu_ckpts = torch.empty((b, n_c, h_l1, n_booths, d_dim), device=dev, dtype=v_obs.dtype)
        L_ckpts = torch.empty((b, n_c, h_l1, n_booths, d_dim, d_dim), device=dev, dtype=v_obs.dtype)
        mu_all = torch.empty((b, t_len, h_l1, n_booths, d_dim), device=dev, dtype=v_obs.dtype)
        dg_all = torch.empty((b, t_len, h_l1, n_booths, d_dim), device=dev, dtype=v_obs.dtype)
        dlb_all = torch.empty((b, t_len, h_l1, n_booths), device=dev, dtype=v_obs.dtype)
        mhb_all = torch.empty((b, t_len, h_l1, n_booths), device=dev, dtype=v_obs.dtype)
        mu_final = torch.empty_like(mu0_c)
        L_final = torch.empty_like(L0_c)

        _k2_spd8_fwd_with_matckpt_kernel[(b, h_l1, n_booths)](
            v_c, r_c, rh_c, val_c, mu0_c, L0_c, mu_ckpts, L_ckpts,
            mu_all, dg_all, dlb_all, mhb_all, mu_final, L_final,
            v_c.stride(0), v_c.stride(1), v_c.stride(2), v_c.stride(3),
            r_c.stride(0), r_c.stride(1), r_c.stride(2), r_c.stride(3),
            rh_c.stride(0), rh_c.stride(1), rh_c.stride(2),
            val_c.stride(0), val_c.stride(1),
            mu0_c.stride(0), mu0_c.stride(1), mu0_c.stride(2), mu0_c.stride(3),
            L0_c.stride(0), L0_c.stride(1), L0_c.stride(2), L0_c.stride(3),
            mu_ckpts.stride(0), mu_ckpts.stride(1), mu_ckpts.stride(2), mu_ckpts.stride(3), mu_ckpts.stride(4),
            L_ckpts.stride(0), L_ckpts.stride(1), L_ckpts.stride(2), L_ckpts.stride(3),
            L_ckpts.stride(4), L_ckpts.stride(5),
            mu_all.stride(0), mu_all.stride(1), mu_all.stride(2), mu_all.stride(3), mu_all.stride(4),
            dlb_all.stride(0), dlb_all.stride(1), dlb_all.stride(2), dlb_all.stride(3),
            t_len, bool(apply_softplus_init), stride, float(prior_scale),
            num_warps=2,
        )

        ctx.stride = stride
        ctx.d_dim = d_dim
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
        d_dim = int(ctx.d_dim)
        stride = int(ctx.stride)
        n_c = (t_len + stride - 1) // stride
        dev = v_c.device

        dmu_o_c = d_mu_all.contiguous()
        ddg_o_c = d_dg_all.contiguous()
        ddlb_c = d_dlb.contiguous()
        dmhb_c = d_mhb.contiguous()
        dmu_fin_c = d_mu_final.contiguous()
        dLmat_fin_c = unpack_tril_grad_d(d_L_final, d_dim).contiguous()

        mu_seg = torch.empty((b, h_l1, n_booths, stride, d_dim), device=dev, dtype=v_c.dtype)
        L_seg = torch.empty((b, h_l1, n_booths, stride, d_dim, d_dim), device=dev, dtype=v_c.dtype)
        Laft_seg = torch.empty((b, h_l1, n_booths, stride, d_dim, d_dim), device=dev, dtype=v_c.dtype)

        dv_b = torch.empty((b, t_len, h_l1, n_booths, d_dim), device=dev, dtype=v_c.dtype)
        dr_write = torch.empty_like(r_c)
        drho_b = torch.empty((b, t_len, h_l1, n_booths), device=dev, dtype=rh_c.dtype)
        d_mu_cur = torch.empty_like(dmu_fin_c)
        d_Lmat_cur = torch.empty_like(dLmat_fin_c)

        _k2_spd8_bwd_kernel[(b, h_l1, n_booths)](
            v_c, r_c, rh_c, val_c, mu_ck_c, L_ck_c,
            mu_seg, L_seg, Laft_seg,
            dmu_o_c, ddg_o_c, ddlb_c, dmhb_c, dmu_fin_c, dLmat_fin_c,
            dv_b, dr_write, drho_b, d_mu_cur, d_Lmat_cur,
            v_c.stride(0), v_c.stride(1), v_c.stride(2), v_c.stride(3),
            r_c.stride(0), r_c.stride(1), r_c.stride(2), r_c.stride(3),
            rh_c.stride(0), rh_c.stride(1), rh_c.stride(2),
            val_c.stride(0), val_c.stride(1),
            mu_ck_c.stride(0), mu_ck_c.stride(1), mu_ck_c.stride(2), mu_ck_c.stride(3), mu_ck_c.stride(4),
            L_ck_c.stride(0), L_ck_c.stride(1), L_ck_c.stride(2), L_ck_c.stride(3),
            L_ck_c.stride(4), L_ck_c.stride(5),
            mu_seg.stride(0), mu_seg.stride(1), mu_seg.stride(2), mu_seg.stride(3), mu_seg.stride(4),
            L_seg.stride(0), L_seg.stride(1), L_seg.stride(2), L_seg.stride(3), L_seg.stride(4), L_seg.stride(5),
            dmu_o_c.stride(0), dmu_o_c.stride(1), dmu_o_c.stride(2), dmu_o_c.stride(3), dmu_o_c.stride(4),
            ddlb_c.stride(0), ddlb_c.stride(1), ddlb_c.stride(2), ddlb_c.stride(3),
            dmu_fin_c.stride(0), dmu_fin_c.stride(1), dmu_fin_c.stride(2), dmu_fin_c.stride(3),
            dLmat_fin_c.stride(0), dLmat_fin_c.stride(1), dLmat_fin_c.stride(2),
            dLmat_fin_c.stride(3), dLmat_fin_c.stride(4),
            t_len, n_c, stride, float(ctx.prior_scale),
            num_warps=2,
        )
        dv_obs = dv_b.sum(dim=3)
        drho = drho_b.sum(dim=3)

        with torch.enable_grad():
            L_in_req = L0_c.clone().requires_grad_(True)
            L_unp = unpack_tril_d(L_in_req, d_dim, apply_softplus_diag=ctx.apply_softplus_init)
            d_L_init = torch.autograd.grad(outputs=L_unp, inputs=L_in_req, grad_outputs=d_Lmat_cur)[0]

        return dv_obs, dr_write, drho, None, d_mu_cur, d_L_init, None, None, None


class _FusedSqrtSPD8CholeskyFn(torch.autograd.Function):
    """Reference Autograd Function for K2 (CPU / debug_fp32=True / general d_dim)."""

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
        ckpt_stride: int,
        debug_fp32: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        b, t_len, h_l1, n_booths = r_write.shape
        d_dim = int(v_obs.shape[-1])
        stride = int(ckpt_stride)
        n_c = (t_len + stride - 1) // stride
        dev = v_obs.device

        mu_ckpts = torch.empty((b, n_c, h_l1, n_booths, d_dim), device=dev, dtype=v_obs.dtype)
        L_ckpts = torch.empty((b, n_c, h_l1, n_booths, d_dim, d_dim), device=dev, dtype=v_obs.dtype)

        L_mat_cur = unpack_tril_d(L_init, d_dim, apply_softplus_diag=bool(apply_softplus_init))
        mu_cur = mu_init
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
            ro_c, dl_c, mh_c, mu_cur, L_mat_cur = _k2_chunk_forward(
                v_obs[:, t0:t1],
                r_write[:, t0:t1],
                p_read_bias[:, t0:t1],
                rho_decay[:, t0:t1],
                valid_tok[:, t0:t1],
                mu_cur,
                L_mat_cur,
                float(prior_scale),
            )
            ro_chunks.append(ro_c)
            dl_chunks.append(dl_c)
            mh_chunks.append(mh_c)

        ro_all = torch.cat(ro_chunks, dim=1)
        dl_all = torch.cat(dl_chunks, dim=1)
        mh_all = torch.cat(mh_chunks, dim=1)
        L_final = pack_tril_d(L_mat_cur, d_dim)

        ctx.stride = stride
        ctx.d_dim = d_dim
        ctx.prior_scale = float(prior_scale)
        ctx.apply_softplus_init = bool(apply_softplus_init)
        ctx.debug_fp32 = bool(debug_fp32)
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
        b, t_len, h_l1, n_booths = r_write.shape
        d_dim = int(ctx.d_dim)
        stride = int(ctx.stride)
        n_c = (t_len + stride - 1) // stride

        dv_obs = torch.zeros_like(v_obs)
        dr_write = torch.zeros_like(r_write)
        dp_bias = torch.zeros_like(p_read_bias)
        drho = torch.zeros_like(rho_decay)

        d_mu_cur = d_mu_final
        d_Lmat_cur = unpack_tril_grad_d(d_L_final, d_dim)

        for ci in range(n_c - 1, -1, -1):
            t0 = ci * stride
            t1 = t0 + stride
            if t1 > t_len:
                t1 = t_len
            with torch.enable_grad():
                v_c = v_obs[:, t0:t1].clone().requires_grad_(True)
                r_c = r_write[:, t0:t1].clone().requires_grad_(True)
                p_c = p_read_bias[:, t0:t1].clone().requires_grad_(True)
                rh_c = rho_decay[:, t0:t1].clone().requires_grad_(True)
                mu_c = mu_ckpts[:, ci].clone().requires_grad_(True)
                Lm_c = L_ckpts[:, ci].clone().requires_grad_(True)
                ro_c, dl_c, mh_c, mu_n, Lm_n = _k2_chunk_forward(
                    v_c, r_c, p_c, rh_c, valid_tok[:, t0:t1], mu_c, Lm_c, ctx.prior_scale
                )
                g_out = torch.autograd.grad(
                    outputs=(ro_c, dl_c, mh_c, mu_n, Lm_n),
                    inputs=(v_c, r_c, p_c, rh_c, mu_c, Lm_c),
                    grad_outputs=(d_ro[:, t0:t1], d_dl[:, t0:t1], d_mh[:, t0:t1], d_mu_cur, d_Lmat_cur),
                    allow_unused=True,
                )
            dv_obs[:, t0:t1] = g_out[0] if g_out[0] is not None else 0.0
            dr_write[:, t0:t1] = g_out[1] if g_out[1] is not None else 0.0
            dp_bias[:, t0:t1] = g_out[2] if g_out[2] is not None else 0.0
            drho[:, t0:t1] = g_out[3] if g_out[3] is not None else 0.0
            d_mu_cur = g_out[4] if g_out[4] is not None else torch.zeros_like(mu_c)
            d_Lmat_cur = g_out[5] if g_out[5] is not None else torch.zeros_like(Lm_c)

        with torch.enable_grad():
            L_in_req = L_init.clone().requires_grad_(True)
            L_unp = unpack_tril_d(L_in_req, d_dim, apply_softplus_diag=ctx.apply_softplus_init)
            d_L_init = torch.autograd.grad(outputs=L_unp, inputs=L_in_req, grad_outputs=d_Lmat_cur)[0]

        return dv_obs, dr_write, dp_bias, drho, None, d_mu_cur, d_L_init, None, None, None, None


def fused_sqrt_spd8_cholesky_l1(
    v_obs: torch.Tensor,
    r_write: torch.Tensor,
    p_read_bias: torch.Tensor,
    rho_decay: torch.Tensor,
    valid_tok: torch.Tensor,
    mu_init: torch.Tensor,
    L_init: torch.Tensor,
    apply_softplus_init: bool = True,
    prior_scale: float = 0.5,
    ckpt_stride: int = 8,
    debug_fp32: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """K2: Direct FP32 Square-Root Cholesky L_b SPD8 cabinet update (per-booth Triton on CUDA)."""
    if (v_obs.device.type == "cuda") and (not debug_fp32) and (int(v_obs.shape[-1]) == 8):
        mu_all, dg_all, dlb_all, mhb_all, mu_final, L_final = _FusedSqrtSPD8CholeskyTritonFn.apply(
            v_obs,
            r_write,
            rho_decay,
            valid_tok,
            mu_init,
            L_init,
            bool(apply_softplus_init),
            float(prior_scale),
            int(ckpt_stride),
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

    return _FusedSqrtSPD8CholeskyFn.apply(
        v_obs,
        r_write,
        p_read_bias,
        rho_decay,
        valid_tok,
        mu_init,
        L_init,
        bool(apply_softplus_init),
        float(prior_scale),
        int(ckpt_stride),
        bool(debug_fp32),
    )


# ==============================================================================
# K3: Fused Tiled Online Log-Sum-Exp CE & Marginal Surface Span Loss
# ==============================================================================


def _compute_tiled_log_z(
    h_flat: torch.Tensor,
    e_total: torch.Tensor,
    lm_scale: float,
    v_tile: int,
    debug_fp32: bool,
) -> torch.Tensor:
    """Compute logsumexp(lm_scale * h_flat @ e_total^T, dim=-1) without materializing [N, V_total]."""
    n_rows, d_dim = h_flat.shape
    v_tot = int(e_total.shape[0])

    if h_flat.is_cuda and (not debug_fp32):
        log_z = torch.empty((n_rows,), device=h_flat.device, dtype=torch.float32)
        block_n = 32
        block_v = 64
        block_d = 64
        grid = ((n_rows + block_n - 1) // block_n,)
        _k3_online_lse_fwd_kernel[grid](
            h_flat.contiguous(),
            e_total.contiguous(),
            log_z,
            n_rows,
            v_tot,
            d_dim,
            float(lm_scale),
            block_n,
            block_v,
            block_d,
        )
        return log_z

    m_acc = h_flat.new_full((n_rows,), float("-inf"), dtype=torch.float32)
    s_acc = h_flat.new_zeros((n_rows,), dtype=torch.float32)
    tile_sz = int(v_tile)
    for v0 in range(0, v_tot, tile_sz):
        v1 = v0 + tile_sz
        if v1 > v_tot:
            v1 = v_tot
        logits_t = (h_flat @ e_total[v0:v1].t()) * float(lm_scale)
        tile_m = torch.amax(logits_t, dim=-1)
        m_new = torch.maximum(m_acc, tile_m)
        m_new_fin = torch.isfinite(m_new)
        scale_mask = m_new_fin & torch.isfinite(m_acc)
        scale_prev = torch.where(scale_mask, torch.exp(torch.where(scale_mask, m_acc - m_new, m_acc.new_zeros(()))), m_acc.new_zeros(()))
        valid_diff = m_new_fin.unsqueeze(-1) & torch.isfinite(logits_t)
        exp_tile = torch.where(valid_diff, torch.exp(torch.where(valid_diff, logits_t - m_new.unsqueeze(-1), logits_t.new_zeros(()))), logits_t.new_zeros(()))
        s_acc = s_acc * scale_prev + exp_tile.sum(dim=-1)
        m_acc = m_new
    m_fin = torch.isfinite(m_acc)
    s_safe = torch.where(s_acc > 0.0, s_acc, s_acc.new_ones(()))
    return torch.where(m_fin, m_acc + torch.log(s_safe), m_acc.new_full(m_acc.shape, float("-inf")))


def _compute_cublas_bf16_log_z_and_logits(
    h_flat: torch.Tensor,
    emb_base: torch.Tensor,
    safe_targets: torch.Tensor,
    v_base: int,
    lm_scale: float,
    sub_valid: torch.Tensor | None = None,
    sub_pos: torch.Tensor | None = None,
    span_sub_ids: torch.Tensor | None = None,
    chunk_bt: int = 512,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Micro-sliced BF16 GEMM + FP32 LSE, gathering target & span-subword logits from the exact same logits_c tile."""
    n_rows = int(h_flat.shape[0])
    eb_bf16 = emb_base.bfloat16()
    lz_chunks: list[torch.Tensor] = []
    tgt_chunks: list[torch.Tensor] = []
    has_sub = sub_valid is not None and sub_pos is not None and span_sub_ids is not None
    sub_logits_buf = (
        h_flat.new_zeros(sub_pos.shape, dtype=torch.float32) if has_sub and sub_pos is not None else None
    )
    c_bt = int(chunk_bt)
    for r0 in range(0, n_rows, c_bt):
        r1 = r0 + c_bt
        if r1 > n_rows:
            r1 = n_rows
        logits_c = F.linear(h_flat[r0:r1].bfloat16(), eb_bf16).float() * float(lm_scale)
        lz_chunks.append(torch.logsumexp(logits_c, dim=-1))

        tgt_c = safe_targets[r0:r1]
        is_base_c = tgt_c < v_base
        r_loc = torch.arange(r1 - r0, device=h_flat.device)
        safe_col_c = torch.where(is_base_c, tgt_c, tgt_c.new_zeros(()))
        tgt_chunks.append(logits_c[r_loc, safe_col_c])

        if has_sub:
            assert sub_valid is not None and sub_pos is not None and span_sub_ids is not None
            assert sub_logits_buf is not None
            in_c = sub_valid & (sub_pos >= r0) & (sub_pos < r1) & (span_sub_ids < v_base)
            loc_r = torch.where(in_c, sub_pos - r0, sub_pos.new_zeros(()))
            loc_c = torch.where(in_c, span_sub_ids, span_sub_ids.new_zeros(()))
            gathered_c = logits_c[loc_r, loc_c]
            sub_logits_buf = torch.where(in_c, gathered_c, sub_logits_buf)

    return torch.cat(lz_chunks, dim=0), torch.cat(tgt_chunks, dim=0), sub_logits_buf


class _FusedLinearMarginalCEFn(torch.autograd.Function):
    """Autograd Function for K3 micro-sliced BF16 cuBLAS / tiled online LSE CE + Marginal Surface Span Loss."""

    @staticmethod
    def forward(
        ctx: Any,
        h_flat: torch.Tensor,
        emb_base: torch.Tensor,
        emb_ext: torch.Tensor | None,
        ext_log_offset: torch.Tensor | None,
        targets_flat: torch.Tensor,
        ce_mask_flat: torch.Tensor,
        span_start_pos: torch.Tensor | None,
        span_ext_ids: torch.Tensor | None,
        span_sub_ids: torch.Tensor | None,
        span_sub_lens: torch.Tensor | None,
        lm_scale: float,
        v_tile: int,
        debug_fp32: bool,
        use_triton_scalar: bool = False,
        force_bf16_gemm: bool = False,
    ) -> torch.Tensor:
        v_base = int(emb_base.shape[0])
        has_ext = emb_ext is not None and int(emb_ext.shape[0]) > 0
        has_ext_offset = bool(has_ext and (ext_log_offset is not None))
        e_total = torch.cat([emb_base, emb_ext], dim=0) if has_ext else emb_base
        n_rows = int(h_flat.shape[0])
        use_cublas_bf16 = bool(
            (h_flat.is_cuda or force_bf16_gemm) and (not debug_fp32) and (not use_triton_scalar)
        )

        # Enforce zero interior-subword double-counting without host-device .item() sync
        ce_mask_eff = ce_mask_flat.to(dtype=torch.bool).clone()
        has_spans = (span_start_pos is not None) and (int(span_start_pos.numel()) > 0)
        sub_valid: torch.Tensor | None = None
        sub_pos: torch.Tensor | None = None
        span_valid: torch.Tensor | None = None
        if has_spans:
            assert span_start_pos is not None
            assert span_sub_ids is not None
            assert span_sub_lens is not None
            m_max = int(span_sub_ids.shape[1])
            offs_m = torch.arange(m_max, device=h_flat.device)
            sub_pos = span_start_pos.unsqueeze(1) + offs_m.unsqueeze(0)
            span_valid = (span_start_pos >= 0) & (span_start_pos < n_rows) & (span_sub_lens >= 1)
            sub_valid = (
                (offs_m.unsqueeze(0) < span_sub_lens.unsqueeze(1))
                & (sub_pos >= 0)
                & (sub_pos < n_rows)
                & span_valid.unsqueeze(1)
            )
            ce_mask_eff[sub_pos[sub_valid]] = False

        safe_targets = torch.where(ce_mask_eff, targets_flat, targets_flat.new_zeros(()))
        sub_logits_bf16: torch.Tensor | None = None

        if use_cublas_bf16:
            log_z_base, tgt_logits_base, sub_logits_bf16 = _compute_cublas_bf16_log_z_and_logits(
                h_flat,
                emb_base,
                safe_targets,
                v_base,
                float(lm_scale),
                sub_valid=sub_valid,
                sub_pos=sub_pos,
                span_sub_ids=span_sub_ids,
                chunk_bt=512,
            )
            if has_ext:
                assert emb_ext is not None
                logits_ext_all = (h_flat @ emb_ext.t()) * float(lm_scale)
                if has_ext_offset:
                    assert ext_log_offset is not None
                    logits_ext_all = logits_ext_all + ext_log_offset.unsqueeze(0)
                log_z = torch.logaddexp(log_z_base, torch.logsumexp(logits_ext_all, dim=-1))
            else:
                log_z = log_z_base
        elif has_ext_offset:
            assert emb_ext is not None and ext_log_offset is not None
            log_z_base = _compute_tiled_log_z(h_flat, emb_base, float(lm_scale), int(v_tile), bool(debug_fp32))
            logits_ext_all = (h_flat @ emb_ext.t()) * float(lm_scale) + ext_log_offset.unsqueeze(0)
            log_z = torch.logaddexp(log_z_base, torch.logsumexp(logits_ext_all, dim=-1))
        else:
            log_z = _compute_tiled_log_z(h_flat, e_total, float(lm_scale), int(v_tile), bool(debug_fp32))

        ce_f = ce_mask_eff.to(dtype=torch.float32)
        if use_cublas_bf16:
            tgt_logits = tgt_logits_base
            is_ext_tgt = ce_mask_eff & (safe_targets >= v_base)
            if has_ext:
                safe_ext_tgt = torch.where(is_ext_tgt, safe_targets, safe_targets.new_zeros(()))
                tgt_ext_logits = (h_flat * e_total[safe_ext_tgt]).sum(dim=-1) * float(lm_scale)
                if has_ext_offset:
                    assert ext_log_offset is not None
                    safe_ext_idx = torch.where(is_ext_tgt, safe_targets - v_base, safe_targets.new_zeros(()))
                    tgt_ext_logits = tgt_ext_logits + ext_log_offset[safe_ext_idx]
                tgt_logits = torch.where(is_ext_tgt, tgt_ext_logits, tgt_logits)
        else:
            tgt_emb = e_total[safe_targets]
            tgt_logits = (h_flat * tgt_emb).sum(dim=-1) * float(lm_scale)
            if has_ext_offset:
                assert ext_log_offset is not None
                is_ext_tgt = ce_mask_eff & (safe_targets >= v_base)
                safe_ext_idx = torch.where(is_ext_tgt, safe_targets - v_base, safe_targets.new_zeros(()))
                tgt_logits = tgt_logits + torch.where(
                    is_ext_tgt, ext_log_offset[safe_ext_idx], tgt_logits.new_zeros(())
                )
        ce_loss_sum = (-(tgt_logits - log_z) * ce_f).sum()

        span_loss_sum = h_flat.new_zeros(())
        sub_logits_saved: torch.Tensor | None = None
        if has_spans:
            assert span_start_pos is not None and span_ext_ids is not None
            assert span_sub_ids is not None and span_sub_lens is not None
            assert sub_valid is not None and sub_pos is not None and span_valid is not None
            safe_start_pos = torch.where(span_valid, span_start_pos, span_start_pos.new_zeros(()))
            ext_emb = e_total[span_ext_ids]
            ext_logits = (h_flat[safe_start_pos] * ext_emb).sum(dim=-1) * float(lm_scale)
            if has_ext_offset:
                assert ext_log_offset is not None
                ext_logits = ext_logits + ext_log_offset[span_ext_ids - v_base]
            log_p_ext = ext_logits - log_z[safe_start_pos]

            safe_sub_pos = torch.where(sub_valid, sub_pos, sub_pos.new_zeros(()))
            safe_sub_ids = torch.where(sub_valid, span_sub_ids, span_sub_ids.new_zeros(()))
            if use_cublas_bf16 and sub_logits_bf16 is not None:
                sub_logits = sub_logits_bf16
                is_sub_ext = sub_valid & (safe_sub_ids >= v_base)
                sub_ext_logits = (h_flat[safe_sub_pos] * e_total[safe_sub_ids]).sum(dim=-1) * float(lm_scale)
                if has_ext_offset:
                    assert ext_log_offset is not None
                    safe_sub_ext_idx = torch.where(is_sub_ext, safe_sub_ids - v_base, safe_sub_ids.new_zeros(()))
                    sub_ext_logits = sub_ext_logits + torch.where(
                        is_sub_ext, ext_log_offset[safe_sub_ext_idx], sub_ext_logits.new_zeros(())
                    )
                sub_logits = torch.where(is_sub_ext, sub_ext_logits, sub_logits)
            else:
                sub_emb = e_total[safe_sub_ids]
                sub_logits = (h_flat[safe_sub_pos] * sub_emb).sum(dim=-1) * float(lm_scale)
            sub_logits_saved = sub_logits
            sub_log_p = torch.where(sub_valid, sub_logits - log_z[safe_sub_pos], sub_logits.new_zeros(()))
            log_p_sub = sub_log_p.sum(dim=-1)

            span_loss_each = torch.where(
                span_valid, -torch.logaddexp(log_p_ext, log_p_sub), log_p_ext.new_zeros(())
            )
            span_loss_sum = span_loss_each.sum()
            denom = ce_f.sum() + span_valid.to(dtype=torch.float32).sum()
        else:
            denom = ce_f.sum()

        denom_safe = denom + torch.where(denom > 0.0, denom.new_zeros(()), denom.new_ones(()))
        loss = (ce_loss_sum + span_loss_sum) / denom_safe

        ctx.lm_scale = float(lm_scale)
        ctx.v_tile = int(v_tile)
        ctx.v_base = v_base
        ctx.has_ext = bool(has_ext)
        ctx.has_ext_offset = bool(has_ext_offset)
        ctx.has_spans = bool(has_spans)
        ctx.debug_fp32 = bool(debug_fp32)
        ctx.use_cublas_bf16 = bool(use_cublas_bf16)
        ctx.save_for_backward(
            h_flat, e_total, log_z, safe_targets, ce_mask_eff, denom_safe,
            ext_log_offset if has_ext_offset else h_flat.new_empty((0,), dtype=torch.float32),
            span_start_pos if has_spans else h_flat.new_empty((0,), dtype=torch.long),
            span_ext_ids if has_spans else h_flat.new_empty((0,), dtype=torch.long),
            span_sub_ids if has_spans else h_flat.new_empty((0, 1), dtype=torch.long),
            span_sub_lens if has_spans else h_flat.new_empty((0,), dtype=torch.long),
            sub_logits_saved if (has_spans and sub_logits_saved is not None) else h_flat.new_empty((0, 1), dtype=torch.float32),
        )
        return loss

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> tuple[torch.Tensor | None, ...]:
        (
            h_flat, e_total, log_z, safe_targets, ce_mask_eff, denom_safe,
            ext_log_offset, span_start_pos, span_ext_ids, span_sub_ids, span_sub_lens,
            sub_logits_saved,
        ) = ctx.saved_tensors
        n_rows, d_dim = h_flat.shape
        v_base = int(ctx.v_base)
        v_tot = int(e_total.shape[0])
        lm_scale = float(ctx.lm_scale)
        inv_denom = grad_out / denom_safe

        row_d = ce_mask_eff.to(dtype=torch.float32) * inv_denom
        row_d_g = row_d.clone()

        if ctx.has_spans:
            ce_rows = torch.nonzero(ce_mask_eff, as_tuple=False).squeeze(-1)
            ce_vocab = safe_targets[ce_rows]
            ce_w = inv_denom.expand(int(ce_rows.numel()))

            m_max = int(span_sub_ids.shape[1])
            offs_m = torch.arange(m_max, device=h_flat.device)
            sub_pos = span_start_pos.unsqueeze(1) + offs_m.unsqueeze(0)
            span_valid = (span_start_pos >= 0) & (span_start_pos < n_rows) & (span_sub_lens >= 1)
            sub_valid = (
                (offs_m.unsqueeze(0) < span_sub_lens.unsqueeze(1))
                & (sub_pos >= 0)
                & (sub_pos < n_rows)
                & span_valid.unsqueeze(1)
            )
            safe_start_pos = torch.where(span_valid, span_start_pos, span_start_pos.new_zeros(()))
            ext_emb = e_total[span_ext_ids]
            ext_logits = (h_flat[safe_start_pos] * ext_emb).sum(dim=-1) * lm_scale
            if ctx.has_ext_offset:
                ext_logits = ext_logits + ext_log_offset[span_ext_ids - v_base]
            log_p_ext = ext_logits - log_z[safe_start_pos]

            safe_sub_pos = torch.where(sub_valid, sub_pos, sub_pos.new_zeros(()))
            sub_logits = sub_logits_saved
            sub_log_p = torch.where(sub_valid, sub_logits - log_z[safe_sub_pos], sub_logits.new_zeros(()))
            log_p_sub = sub_log_p.sum(dim=-1)

            lse = torch.logaddexp(log_p_ext, log_p_sub)
            span_inv_denom = torch.where(span_valid, inv_denom, inv_denom.new_zeros(()))
            p_ext_resp = torch.exp(log_p_ext - lse) * span_inv_denom
            p_sub_resp = torch.exp(log_p_sub - lse) * span_inv_denom

            sub_rows_valid = sub_pos[sub_valid]
            sub_ids_valid = span_sub_ids[sub_valid]
            sub_w_valid = p_sub_resp.unsqueeze(1).expand_as(sub_pos)[sub_valid]

            valid_starts = span_start_pos[span_valid]
            valid_exts = span_ext_ids[span_valid]
            valid_p_ext = p_ext_resp[span_valid]
            ev_rows = torch.cat([ce_rows, valid_starts, sub_rows_valid], dim=0)
            ev_vocab = torch.cat([ce_vocab, valid_exts, sub_ids_valid], dim=0)
            ev_w = torch.cat([ce_w, valid_p_ext, sub_w_valid], dim=0)

            row_d.index_add_(0, valid_starts, valid_p_ext)
            row_d.index_add_(0, sub_rows_valid, sub_w_valid)

            # For g_birth gradient: keep full Z(h_t, g) at t_1 (span_start_pos) and non-target steps,
            # while stopping g gradient through interior continuation denominators t_2..t_m.
            p_sub_resp_t0 = torch.where(sub_valid[:, 0], p_sub_resp, p_sub_resp.new_zeros(()))
            row_d_g.index_add_(0, valid_starts, valid_p_ext + p_sub_resp_t0[span_valid])
        elif not ctx.use_cublas_bf16:
            ce_rows = torch.nonzero(ce_mask_eff, as_tuple=False).squeeze(-1)
            ce_vocab = safe_targets[ce_rows]
            ce_w = inv_denom.expand(int(ce_rows.numel()))
            ev_rows, ev_vocab, ev_w = ce_rows, ce_vocab, ce_w
        else:
            ev_rows = h_flat.new_empty((0,), dtype=torch.long)
            ev_vocab = h_flat.new_empty((0,), dtype=torch.long)
            ev_w = h_flat.new_empty((0,), dtype=torch.float32)

        if ctx.use_cublas_bf16:
            emb_base = e_total[:v_base]
            dh = torch.zeros_like(h_flat)
            de_base = torch.zeros_like(emb_base)
            eb_bf16 = emb_base.bfloat16()
            chunk_bt = 512
            for r0 in range(0, n_rows, chunk_bt):
                r1 = r0 + chunk_bt
                if r1 > n_rows:
                    r1 = n_rows
                h_c = h_flat[r0:r1]
                logits_c = F.linear(h_c.bfloat16(), eb_bf16).float() * lm_scale
                lz_c = log_z[r0:r1].unsqueeze(-1)
                valid_p = torch.isfinite(lz_c) & torch.isfinite(logits_c)
                p_c = torch.where(
                    valid_p,
                    torch.exp(torch.where(valid_p, logits_c - lz_c, logits_c.new_zeros(()))),
                    logits_c.new_zeros(()),
                )
                grad_logits = row_d[r0:r1].unsqueeze(-1) * p_c
                if ctx.has_spans:
                    in_chunk = (ev_vocab < v_base) & (ev_rows >= r0) & (ev_rows < r1)
                    if bool(in_chunk.any()):
                        grad_logits.index_put_(
                            (ev_rows[in_chunk] - r0, ev_vocab[in_chunk]),
                            -ev_w[in_chunk],
                            accumulate=True,
                        )
                else:
                    tgt_c = safe_targets[r0:r1]
                    is_base_c = ce_mask_eff[r0:r1] & (tgt_c < v_base)
                    r_loc = torch.arange(r1 - r0, device=h_flat.device)
                    w_sub = torch.where(is_base_c, inv_denom, grad_logits.new_zeros(()))
                    grad_logits.index_put_(
                        (r_loc, torch.where(is_base_c, tgt_c, tgt_c.new_zeros(()))),
                        -w_sub,
                        accumulate=True,
                    )
                gl_bf16 = grad_logits.bfloat16()
                dh[r0:r1] = torch.matmul(gl_bf16, eb_bf16).float() * lm_scale
                de_base.add_(torch.matmul(gl_bf16.t(), h_c.bfloat16()).float() * lm_scale)

            de_ext: torch.Tensor | None = None
            d_ext_log_offset: torch.Tensor | None = None
            if ctx.has_ext:
                emb_ext = e_total[v_base:]
                logits_ext = (h_flat @ emb_ext.t()) * lm_scale
                if ctx.has_ext_offset:
                    logits_ext = logits_ext + ext_log_offset.unsqueeze(0)
                valid_ext = torch.isfinite(log_z).unsqueeze(-1) & torch.isfinite(logits_ext)
                p_ext_all = torch.where(
                    valid_ext,
                    torch.exp(torch.where(valid_ext, logits_ext - log_z.unsqueeze(-1), logits_ext.new_zeros(()))),
                    logits_ext.new_zeros(()),
                )
                grad_ext = row_d.unsqueeze(-1) * p_ext_all
                grad_ext_g = row_d_g.unsqueeze(-1) * p_ext_all
                if ctx.has_spans:
                    in_ext = ev_vocab >= v_base
                    if bool(in_ext.any()):
                        ext_r = ev_rows[in_ext]
                        ext_c = ev_vocab[in_ext] - v_base
                        ext_w = -ev_w[in_ext]
                        grad_ext.index_put_((ext_r, ext_c), ext_w, accumulate=True)
                        grad_ext_g.index_put_((ext_r, ext_c), ext_w, accumulate=True)
                else:
                    is_ext_ce = ce_mask_eff & (safe_targets >= v_base)
                    if bool(is_ext_ce.any()):
                        ext_r = torch.nonzero(is_ext_ce, as_tuple=False).squeeze(-1)
                        ext_c = safe_targets[ext_r] - v_base
                        ext_w = -inv_denom.expand(int(ext_r.numel()))
                        grad_ext.index_put_((ext_r, ext_c), ext_w, accumulate=True)
                        grad_ext_g.index_put_((ext_r, ext_c), ext_w, accumulate=True)
                dh = dh + (grad_ext @ emb_ext) * lm_scale
                de_ext = (grad_ext.t() @ h_flat) * lm_scale
                if ctx.has_ext_offset:
                    d_ext_log_offset = grad_ext_g.sum(dim=0)
            return dh, de_base, de_ext, d_ext_log_offset, None, None, None, None, None, None, None, None, None, None, None

        d_ext_log_offset = None
        if ctx.has_ext_offset:
            emb_base = e_total[:v_base]
            emb_ext = e_total[v_base:]
            if h_flat.is_cuda and (not ctx.debug_fp32):
                dh = torch.empty_like(h_flat)
                de_base = torch.empty_like(emb_base)
                h_c = h_flat.contiguous()
                eb_c = emb_base.contiguous()
                lz_c = log_z.contiguous()
                rd_c = row_d.contiguous()
                block_n = 32
                block_v = 64
                block_d = 64
                _k3_bwd_dh_kernel[((n_rows + block_n - 1) // block_n,)](
                    h_c, eb_c, lz_c, rd_c, dh,
                    n_rows, v_base, d_dim, lm_scale, block_n, block_v, block_d,
                )
                _k3_bwd_de_kernel[((v_base + block_v - 1) // block_v,)](
                    h_c, eb_c, lz_c, rd_c, de_base,
                    n_rows, v_base, d_dim, lm_scale, block_n, block_v, block_d,
                )
                base_mask = ev_vocab < v_base
                if bool(base_mask.any()):
                    br = ev_rows[base_mask]
                    bv = ev_vocab[base_mask]
                    bw = ev_w[base_mask]
                    dh.index_add_(0, br, -lm_scale * bw.unsqueeze(-1) * eb_c[bv])
                    de_base.index_add_(0, bv, -lm_scale * bw.unsqueeze(-1) * h_c[br])
            else:
                dh = torch.zeros_like(h_flat)
                de_base = torch.zeros_like(emb_base)
                tile_sz = int(ctx.v_tile)
                for v0 in range(0, v_base, tile_sz):
                    v1 = v0 + tile_sz
                    if v1 > v_base:
                        v1 = v_base
                    e_tile = emb_base[v0:v1]
                    logits_t = (h_flat @ e_tile.t()) * lm_scale
                    valid_prob = torch.isfinite(log_z).unsqueeze(-1) & torch.isfinite(logits_t)
                    p_tile = torch.where(
                        valid_prob,
                        torch.exp(torch.where(valid_prob, logits_t - log_z.unsqueeze(-1), logits_t.new_zeros(()))),
                        logits_t.new_zeros(()),
                    )
                    grad_logits = row_d.unsqueeze(-1) * p_tile
                    in_tile = (ev_vocab >= v0) & (ev_vocab < v1)
                    if bool(in_tile.any()):
                        r_idx = ev_rows[in_tile]
                        v_idx = ev_vocab[in_tile] - v0
                        w_val = ev_w[in_tile]
                        grad_logits.index_put_((r_idx, v_idx), -w_val, accumulate=True)
                    dh = dh + (grad_logits @ e_tile) * lm_scale
                    de_base[v0:v1] = (grad_logits.t() @ h_flat) * lm_scale

            logits_ext = (h_flat @ emb_ext.t()) * lm_scale + ext_log_offset.unsqueeze(0)
            valid_ext = torch.isfinite(log_z).unsqueeze(-1) & torch.isfinite(logits_ext)
            p_ext_all = torch.where(
                valid_ext,
                torch.exp(torch.where(valid_ext, logits_ext - log_z.unsqueeze(-1), logits_ext.new_zeros(()))),
                logits_ext.new_zeros(()),
            )
            grad_ext = row_d.unsqueeze(-1) * p_ext_all
            grad_ext_g = row_d_g.unsqueeze(-1) * p_ext_all
            in_ext = ev_vocab >= v_base
            if bool(in_ext.any()):
                ext_r = ev_rows[in_ext]
                ext_c = ev_vocab[in_ext] - v_base
                ext_w = -ev_w[in_ext]
                grad_ext.index_put_((ext_r, ext_c), ext_w, accumulate=True)
                grad_ext_g.index_put_((ext_r, ext_c), ext_w, accumulate=True)
            dh = dh + (grad_ext @ emb_ext) * lm_scale
            de_ext = (grad_ext.t() @ h_flat) * lm_scale
            d_ext_log_offset = grad_ext_g.sum(dim=0)
            return dh, de_base, de_ext, d_ext_log_offset, None, None, None, None, None, None, None, None, None, None, None

        if h_flat.is_cuda and (not ctx.debug_fp32):
            dh = torch.empty_like(h_flat)
            de_total = torch.empty_like(e_total)
            h_c = h_flat.contiguous()
            e_c = e_total.contiguous()
            lz_c = log_z.contiguous()
            rd_c = row_d.contiguous()
            block_n = 32
            block_v = 64
            block_d = 64
            _k3_bwd_dh_kernel[((n_rows + block_n - 1) // block_n,)](
                h_c, e_c, lz_c, rd_c, dh,
                n_rows, v_tot, d_dim, lm_scale, block_n, block_v, block_d,
            )
            _k3_bwd_de_kernel[((v_tot + block_v - 1) // block_v,)](
                h_c, e_c, lz_c, rd_c, de_total,
                n_rows, v_tot, d_dim, lm_scale, block_n, block_v, block_d,
            )
            if int(ev_rows.numel()) > 0:
                dh.index_add_(0, ev_rows, -lm_scale * ev_w.unsqueeze(-1) * e_c[ev_vocab])
                de_total.index_add_(0, ev_vocab, -lm_scale * ev_w.unsqueeze(-1) * h_c[ev_rows])
        else:
            dh = torch.zeros_like(h_flat)
            de_total = torch.zeros_like(e_total)
            tile_sz = int(ctx.v_tile)
            for v0 in range(0, v_tot, tile_sz):
                v1 = v0 + tile_sz
                if v1 > v_tot:
                    v1 = v_tot
                e_tile = e_total[v0:v1]
                logits_t = (h_flat @ e_tile.t()) * lm_scale
                valid_prob = torch.isfinite(log_z).unsqueeze(-1) & torch.isfinite(logits_t)
                p_tile = torch.where(
                    valid_prob,
                    torch.exp(torch.where(valid_prob, logits_t - log_z.unsqueeze(-1), logits_t.new_zeros(()))),
                    logits_t.new_zeros(()),
                )
                grad_logits = row_d.unsqueeze(-1) * p_tile

                in_tile = (ev_vocab >= v0) & (ev_vocab < v1)
                if bool(in_tile.any()):
                    r_idx = ev_rows[in_tile]
                    v_idx = ev_vocab[in_tile] - v0
                    w_val = ev_w[in_tile]
                    grad_logits.index_put_((r_idx, v_idx), -w_val, accumulate=True)

                dh = dh + (grad_logits @ e_tile) * lm_scale
                de_total[v0:v1] = (grad_logits.t() @ h_flat) * lm_scale

        de_base = de_total[:v_base]
        de_ext = de_total[v_base:] if ctx.has_ext else None
        return dh, de_base, de_ext, None, None, None, None, None, None, None, None, None, None, None, None


def fused_linear_marginal_ce(
    h: torch.Tensor,
    emb_base: torch.Tensor,
    targets: torch.Tensor,
    ce_mask: torch.Tensor,
    emb_ext: torch.Tensor | None = None,
    g_birth_ext: torch.Tensor | None = None,
    span_start_pos: torch.Tensor | None = None,
    span_ext_ids: torch.Tensor | None = None,
    span_sub_ids: torch.Tensor | None = None,
    span_sub_lens: torch.Tensor | None = None,
    lm_scale: float = 1.0,
    v_tile: int = 1024,
    debug_fp32: bool = False,
    use_triton_scalar: bool = False,
    force_bf16_gemm: bool = False,
) -> torch.Tensor:
    """K3: Micro-sliced BF16 cuBLAS / online LSE CE + exact Marginal Surface Span Loss."""
    orig_shape = h.shape
    h_flat = h.reshape(-1, int(orig_shape[-1]))
    t_flat = targets.reshape(-1)
    m_flat = ce_mask.reshape(-1)
    ext_log_offset: torch.Tensor | None = None
    if emb_ext is not None and int(emb_ext.shape[0]) > 0 and g_birth_ext is not None:
        g_f = g_birth_ext.to(dtype=torch.float32)
        g_safe = torch.minimum(
            torch.maximum(g_f, g_f.new_full((), 1e-6)),
            g_f.new_ones(()),
        )
        ext_log_offset = torch.log(g_safe)
    return _FusedLinearMarginalCEFn.apply(
        h_flat,
        emb_base,
        emb_ext,
        ext_log_offset,
        t_flat,
        m_flat,
        span_start_pos,
        span_ext_ids,
        span_sub_ids,
        span_sub_lens,
        float(lm_scale),
        int(v_tile),
        bool(debug_fp32),
        bool(use_triton_scalar),
        bool(force_bf16_gemm),
    )


__all__ = [
    "fused_chunk_l0_wy_delta",
    "fused_linear_marginal_ce",
    "fused_sqrt_spd8_cholesky_l1",
    "pack_tril8",
    "pack_tril_d",
    "unpack_tril8",
    "unpack_tril8_grad",
    "unpack_tril_d",
    "unpack_tril_grad_d",
]
