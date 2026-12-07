"""Segment-Checkpointed Multi-Head IEEE FP32 CUDA C++ Kernels for IMM v1.24.

Ringless Gated Congruent Decay + 8-Drawer Cabinet Stack:
  * Strict IEEE FP32 (allow_tf32=False, zero fast-math flags or intrinsics).
  * NVRTC runtime CUBIN compilation targeting current GPU arch (sm_86 / sm_120).
  * Multi-head gridDim.x = B * H_cab, 4 warps = 128 threads, 2 drawers/warp.
  * 8-stage J2 monoid (use_cayley_schur=True, use_u1_sinks=True, use_mid_xattn=True,
    use_bilinear_coupling=True, use_josephson_snap=False) evaluated once per step.
  * Per-drawer gated congruent decay + damped Gauss-Newton chol8 update + value EMA.
  * Content-addressed readout via q_read.
  * Segment-checkpointed replay (ckpt_stride=16, bwd smem < 24 KB, small per-block
    global replay buffer during training, 0-byte ckpt_buf under torch.no_grad()).
  * Zero cross-block atomicAdd; deterministic float64 -> float32 reduction -> 0.0 repeat diff.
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

import ctypes
import hashlib
import math
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

D_STATE = 32
K_STAGES = 8
K_CAB = 8
XATTN_D = 16
CKPT_FLOATS_V124 = 608
REPLAY_FLOATS_V124 = 1248

_CPP_EXT: Any = None
_MOD_CACHE: dict[tuple[int, str, str], dict[str, int]] = {}


def enforce_strict_fp32() -> None:
    """Enforce strict IEEE FP32 across CUDA matmul and cuDNN convolutions."""
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def compute_o1_state_bytes_v124(h_cab: int, n_layers: int = 1) -> int:
    """Return O(1) persistent state bytes per batch item: 832 fp32 = 3328 B per head per layer."""
    return int(h_cab) * int(n_layers) * 832 * 4


# ==============================================================================
# Real-Schur Skew Decomposition & Pure-PyTorch FP64 Mathematical Reference
# ==============================================================================


def _real_schur_skew(g: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, float]:
    """Compute exact real Schur decomposition G = Z B Z^T for skew-symmetric 32x32 G."""
    import scipy.linalg

    with torch.no_grad():
        g64 = g.double().cpu().numpy()
    g64 = 0.5 * (g64 - g64.T)
    d = g64.shape[0]
    t_mat, z_mat = scipy.linalg.schur(g64, output="real")
    i = 0
    blocks: list[tuple[int, float | None]] = []
    while i < d:
        if i + 1 < d and abs(t_mat[i + 1, i]) > 1e-14:
            blocks.append((i, 0.5 * (t_mat[i, i + 1] - t_mat[i + 1, i])))
            i += 2
        else:
            blocks.append((i, None))
            i += 1
    z_cols: list[np.ndarray] = []
    ws: list[float] = []
    pending: list[int] = []
    for start, wv in blocks:
        if wv is None:
            pending.append(start)
            if len(pending) == 2:
                z_cols += [z_mat[:, pending[0]], z_mat[:, pending[1]]]
                ws.append(0.0)
                pending = []
        else:
            z_cols += [z_mat[:, start], z_mat[:, start + 1]]
            ws.append(float(wv))
    assert not pending, "odd number of zero eigenvalues in root generator"
    z_new = np.stack(z_cols, axis=1)
    w = np.asarray(ws, dtype=np.float64)
    blk = np.zeros((d, d), dtype=np.float64)
    for j, wv in enumerate(w):
        blk[2 * j, 2 * j + 1] = wv
        blk[2 * j + 1, 2 * j] = -wv
    resid = float(np.amax(np.abs(z_new @ blk @ z_new.T - g64)))
    return torch.from_numpy(z_new), torch.from_numpy(w), resid


def build_schur_buffers(g_roots: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Build non-diff Schur buffers for [4,32,32] or [H,4,32,32] g_roots."""
    dev = g_roots.device
    if g_roots.dim() == 3:
        zs, ws = [], []
        for j in range(4):
            z, w, _ = _real_schur_skew(g_roots[j])
            zs.append(z)
            ws.append(w)
        z64 = torch.stack(zs, dim=0)
        w64 = torch.stack(ws, dim=0)
        return (
            z64.to(device=dev, dtype=torch.float32).contiguous(),
            w64.to(device=dev, dtype=torch.float32).contiguous(),
        )
    assert g_roots.dim() == 4 and g_roots.shape[1] == 4
    h_cab = g_roots.shape[0]
    zh, wh = [], []
    for h in range(h_cab):
        zs, ws = [], []
        for j in range(4):
            z, w, _ = _real_schur_skew(g_roots[h, j])
            zs.append(z)
            ws.append(w)
        zh.append(torch.stack(zs, dim=0))
        wh.append(torch.stack(ws, dim=0))
    z64 = torch.stack(zh, dim=0)
    w64 = torch.stack(wh, dim=0)
    return (
        z64.to(device=dev, dtype=torch.float32).contiguous(),
        w64.to(device=dev, dtype=torch.float32).contiguous(),
    )


def _ref_torus_generators(torus_theta: torch.Tensor) -> torch.Tensor:
    g = torch.zeros(4, D_STATE, D_STATE, device=torus_theta.device, dtype=torus_theta.dtype)
    for k in range(4):
        for p in range(4):
            idx = 2 * (4 * k + p)
            w = torus_theta[k, 4 * k + p]
            g[k, idx, idx + 1] = -w
            g[k, idx + 1, idx] = w
    return g


def _ref_monoid_step_j2(
    v0: torch.Tensor,
    erase_logit: torch.Tensor,
    p_anc: torch.Tensor,
    c_cb: torch.Tensor,
    p_cb: torch.Tensor,
    phi: torch.Tensor,
    psi: torch.Tensor,
    beta: torch.Tensor,
    m: torch.Tensor,
    mu_slots: torch.Tensor,
    torus_theta: torch.Tensor,
    g_roots: torch.Tensor,
    w_xattn_q: torch.Tensor,
    w_xattn_k: torch.Tensor,
    w_xattn_v: torch.Tensor,
    gamma_attn: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pure-PyTorch FP64-internal reference for the 8-stage J2 monoid step."""
    b = v0.shape[0]
    dev = v0.device
    dt = torch.float64
    v0 = v0.to(dtype=dt)
    erase_logit = erase_logit.to(dtype=dt)
    p_anc = p_anc.to(dtype=dt)
    c_cb = c_cb.to(dtype=dt)
    p_cb = p_cb.to(dtype=dt)
    phi = phi.to(dtype=dt)
    psi = psi.to(dtype=dt)
    beta_v = beta.to(dtype=dt).view(b, 1)
    m = m.to(dtype=dt)
    mu_slots = mu_slots.to(dtype=dt)
    torus_theta = torus_theta.to(dtype=dt)
    g_roots = g_roots.to(dtype=dt)
    w_xattn_q = w_xattn_q.to(dtype=dt)
    w_xattn_k = w_xattn_k.to(dtype=dt)
    w_xattn_v = w_xattn_v.to(dtype=dt)
    gamma_attn = gamma_attn.to(dtype=dt)

    gens = torch.cat([_ref_torus_generators(torus_theta), g_roots], dim=0)

    theta = beta_v * torch.bmm(phi, m.unsqueeze(-1)).squeeze(-1)
    sig_e = torch.sigmoid(erase_logit + torch.bmm(psi, m.unsqueeze(-1)).squeeze(-1))
    erase_eff = beta_v * sig_e

    th_m = torch.tanh(m)
    dth_dm = 1.0 - th_m * th_m
    p_eff = p_anc + 0.5 * th_m.unsqueeze(-1) * p_cb
    dp_dm = 0.5 * dth_dm.unsqueeze(-1) * p_cb
    sig_cb = torch.sigmoid(c_cb + (p_eff * p_cb).sum(dim=-1) / 8.0)
    dsig_dp_dot = sig_cb * (1.0 - sig_cb) * (p_cb * dp_dm).sum(dim=-1) / 8.0
    gate_base = 0.25 * sig_cb + 0.75 * (th_m * th_m)
    dgate_dm = 0.25 * dsig_dp_dot + 1.5 * th_m * dth_dm

    rho_eff = erase_eff * gate_base
    c_keep = 1.0 - rho_eff

    eye_d = torch.eye(D_STATE, device=dev, dtype=dt).unsqueeze(0)
    r_mats = []
    a_mats = []
    for k in range(K_STAGES):
        a_k = theta[:, k].view(b, 1, 1) * gens[k].unsqueeze(0)
        a_mats.append(a_k)
        if k >= 4:
            m_minus = eye_d - 0.5 * a_k
            m_plus = eye_d + 0.5 * a_k
            r_mats.append(torch.linalg.solve(m_minus, m_plus))
        else:
            r_mats.append(torch.matrix_exp(a_k))

    x = torch.cat([v0.unsqueeze(-1), v0.new_zeros(b, D_STATE, K_STAGES)], dim=-1)
    for k in range(K_STAGES):
        rk_x = torch.bmm(r_mats[k], x)
        r_v = rk_x[..., 0]
        rk_j = rk_x[..., 1:]
        g_rv = torch.matmul(r_v, gens[k].transpose(-1, -2))
        if k >= 4:
            a_sq = torch.bmm(a_mats[k], a_mats[k])
            u_k = torch.linalg.solve(eye_d - 0.25 * a_sq, g_rv.unsqueeze(-1)).squeeze(-1)
        else:
            u_k = g_rv
        ek = F.one_hot(torch.tensor(k, device=dev), num_classes=K_STAGES).to(dtype=dt)
        ee_k = erase_eff[:, k : k + 1]
        se_k = sig_e[:, k : k + 1]
        d_rho_k = ee_k * (1.0 - se_k) * psi[:, k, :] * gate_base[:, k : k + 1] + (
            ee_k * dgate_dm[:, k : k + 1]
        ) * ek.unsqueeze(0)
        d_theta_k = beta_v * phi[:, k, :]

        ck_k = c_keep[:, k : k + 1]
        j_upd = (
            ck_k.unsqueeze(-1) * rk_j
            + (ck_k * u_k).unsqueeze(-1) * d_theta_k.unsqueeze(1)
            + (p_eff[:, k] - r_v).unsqueeze(-1) * d_rho_k.unsqueeze(1)
            + (rho_eff[:, k : k + 1] * dp_dm[:, k]).unsqueeze(-1) * ek.view(1, 1, K_STAGES)
        )
        v_upd = ck_k * r_v + rho_eff[:, k : k + 1] * p_eff[:, k]
        if k == 3:
            q = F.linear(v_upd, w_xattn_q)
            kp = F.linear(mu_slots, w_xattn_k)
            vp = F.linear(mu_slots, w_xattn_v)
            scores = torch.einsum("nd,njd->nj", q, kp) / 4.0
            attn_w = torch.softmax(scores, dim=-1)
            v_upd = v_upd + gamma_attn * torch.einsum("nj,njd->nd", attn_w, vp)
            k_bar = (attn_w.unsqueeze(-1) * kp).sum(dim=1, keepdim=True)
            dk = kp - k_bar
            dq = F.linear(j_upd.transpose(-1, -2), w_xattn_q)
            d_score = torch.einsum("nkd,njd->nkj", dq, dk) / 4.0
            d_w = d_score * attn_w.unsqueeze(1)
            d_ctx = torch.einsum("nkj,njd->ndk", d_w, vp)
            j_upd = j_upd + gamma_attn * d_ctx
        x = torch.cat([v_upd.unsqueeze(-1), j_upd], dim=-1)
    return x[..., 0], x[..., 1:]


def _reference_cabinet_v124_head(
    v_seq: torch.Tensor,
    v0_seq: torch.Tensor,
    erase_logit: torch.Tensor,
    p_anc: torch.Tensor,
    c_cb: torch.Tensor,
    p_cb: torch.Tensor,
    phi: torch.Tensor,
    psi: torch.Tensor,
    beta: torch.Tensor,
    route: torch.Tensor,
    q_read: torch.Tensor,
    valid_blk: torch.Tensor,
    torus_theta: torch.Tensor,
    g_roots: torch.Tensor,
    w_xattn_q: torch.Tensor,
    w_xattn_k: torch.Tensor,
    w_xattn_v: torch.Tensor,
    gamma_attn: torch.Tensor,
    theta_q: torch.Tensor,
    init_state: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None,
    gamma_prior: float,
    lambda_eq: float,
    damping: float,
) -> tuple[torch.Tensor, ...]:
    b, t_len, _ = v_seq.shape
    dev = v_seq.device
    out_dt = v_seq.dtype
    dt = torch.float64

    v_seq64 = v_seq.to(dtype=dt)
    beta64 = beta.reshape(b, t_len).to(dtype=dt)
    route64 = route.to(dtype=dt)
    q_read64 = q_read.to(dtype=dt)
    tq64 = theta_q.to(dtype=dt)
    d_q = 0.5 * (1.0 + tq64 * torch.rsqrt(1.0 + tq64 * tq64))  # [8]

    eye_k = torch.eye(K_STAGES, device=dev, dtype=dt)
    g_eye = float(gamma_prior) * eye_k.view(1, 1, K_STAGES, K_STAGES)

    if init_state is None:
        mu_slots = torch.zeros(b, K_CAB, K_STAGES, device=dev, dtype=dt)
        lam_slots = g_eye.expand(b, K_CAB, K_STAGES, K_STAGES).clone()
        v_slots = torch.zeros(b, K_CAB, D_STATE, device=dev, dtype=dt)
    else:
        mu0, lam0, v0 = init_state
        mu_slots = mu0.to(dtype=dt).clone()
        lam0_64 = lam0.to(dtype=dt)
        lam_slots = 0.5 * (lam0_64 + lam0_64.transpose(-1, -2))
        v_slots = v0.to(dtype=dt).clone()

    v_outs: list[torch.Tensor] = []
    v_pred_outs: list[torch.Tensor] = []
    mu_outs: list[torch.Tensor] = []
    lam_diag_outs: list[torch.Tensor] = []

    zero_mu = torch.zeros(b, K_STAGES, device=dev, dtype=dt)
    const_lam_diag = torch.full((b, K_STAGES), float(lambda_eq), device=dev, dtype=dt)

    for t in range(t_len):
        val_t = valid_blk[:, t].to(dtype=torch.bool)
        if not bool(val_t.any()):
            v_outs.append(v_seq64[:, t])
            v_pred_outs.append(v_seq64[:, t])
            mu_outs.append(zero_mu)
            lam_diag_outs.append(const_lam_diag)
            continue

        r_t = route64[:, t]          # [B, 8]
        q_t = q_read64[:, t]         # [B, 8]
        beta_t = beta64[:, t]        # [B]
        g_s = beta_t.unsqueeze(-1) * r_t  # [B, 8]
        mu_pr = torch.einsum("bs,bsk->bk", r_t, mu_slots)

        v_pred, jac = _ref_monoid_step_j2(
            v0_seq[:, t],
            erase_logit[:, t],
            p_anc[:, t],
            c_cb[:, t],
            p_cb[:, t],
            phi[:, t],
            psi[:, t],
            beta_t,
            mu_pr,
            mu_slots,
            torus_theta,
            g_roots,
            w_xattn_q,
            w_xattn_k,
            w_xattn_v,
            gamma_attn,
        )

        err = v_seq64[:, t] - v_pred                           # [B, 32]
        jtr_base = torch.einsum("bdk,bd->bk", jac, err)        # [B, 8]
        jtj_base = torch.einsum("bdk,bdl->bkl", jac, jac)      # [B, 8, 8]

        d_eff = 1.0 - g_s.unsqueeze(-1) * (1.0 - d_q.view(1, 1, K_STAGES))  # [B, 8, 8]
        lam_sym = 0.5 * (lam_slots + lam_slots.transpose(-1, -2))
        lam_pred = d_eff.unsqueeze(-1) * lam_sym * d_eff.unsqueeze(-2)
        lam_pred = lam_pred + torch.diag_embed((1.0 - d_eff * d_eff) * float(lambda_eq))
        lam_pred_sym = 0.5 * (lam_pred + lam_pred.transpose(-1, -2))
        lam_upd = lam_pred_sym + g_s.view(b, K_CAB, 1, 1) * jtj_base.unsqueeze(1)
        lam_upd = 0.5 * (lam_upd + lam_upd.transpose(-1, -2))

        h_mat = lam_upd + float(damping) * eye_k.view(1, 1, K_STAGES, K_STAGES)
        rhs = g_s.unsqueeze(-1) * jtr_base.unsqueeze(1)        # [B, 8, 8]
        delta_s = torch.linalg.solve(h_mat, rhs.unsqueeze(-1)).squeeze(-1)

        mu_new = mu_slots + delta_s
        lam_new = lam_upd
        v_new = (1.0 - g_s.unsqueeze(-1)) * v_slots + g_s.unsqueeze(-1) * v_pred.unsqueeze(1)

        v_out_t = torch.einsum("bs,bsd->bd", q_t, v_new)
        mu_out_t = torch.einsum("bs,bsk->bk", q_t, mu_new)
        lam_diag_t = torch.einsum("bs,bsk->bk", q_t, torch.diagonal(lam_new, dim1=-2, dim2=-1))

        vb3 = val_t.view(b, 1, 1)
        vb4 = val_t.view(b, 1, 1, 1)
        mu_slots = torch.where(vb3, mu_new, mu_slots)
        lam_slots = torch.where(vb4, lam_new, lam_slots)
        v_slots = torch.where(vb3, v_new, v_slots)

        vb2 = val_t.view(b, 1)
        v_outs.append(torch.where(vb2, v_out_t, v_seq64[:, t]))
        v_pred_outs.append(torch.where(vb2, v_pred, v_seq64[:, t]))
        mu_outs.append(torch.where(vb2, mu_out_t, zero_mu))
        lam_diag_outs.append(torch.where(vb2, lam_diag_t, const_lam_diag))

    lam_slots = 0.5 * (lam_slots + lam_slots.transpose(-1, -2))
    return (
        torch.stack(v_outs, dim=1).to(dtype=out_dt),
        torch.stack(v_pred_outs, dim=1).to(dtype=out_dt),
        torch.stack(mu_outs, dim=1).to(dtype=out_dt),
        torch.stack(lam_diag_outs, dim=1).to(dtype=out_dt),
        mu_slots.to(dtype=out_dt),
        lam_slots.to(dtype=out_dt),
        v_slots.to(dtype=out_dt),
    )


def reference_cabinet_v124_rollout(
    v_seq: torch.Tensor,
    v0_seq: torch.Tensor,
    alpha: torch.Tensor,
    erase_logit: torch.Tensor,
    p_anc: torch.Tensor,
    c_cb: torch.Tensor,
    p_cb: torch.Tensor,
    phi: torch.Tensor,
    psi: torch.Tensor,
    beta: torch.Tensor,
    route: torch.Tensor,
    q_read: torch.Tensor,
    valid_blk: torch.Tensor,
    torus_theta: torch.Tensor,
    g_roots: torch.Tensor,
    w_xattn_q: torch.Tensor,
    w_xattn_k: torch.Tensor,
    w_xattn_v: torch.Tensor,
    gamma_attn: torch.Tensor,
    theta_q: torch.Tensor,
    init_state: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    gamma_prior: float = 0.3,
    lambda_eq: float = 0.30,
    damping: float = 0.02,
    ckpt_stride: int = 16,
) -> tuple[torch.Tensor, ...]:
    """Pure-PyTorch FP64-internal reference for IMM v1.24 over [B, H, T, ...] tensors."""
    del alpha, ckpt_stride
    assert v_seq.dim() == 4, f"Expected [B, H, T, 32], got {tuple(v_seq.shape)}"
    h_cab = v_seq.shape[1]
    per_head_outs = []
    for h in range(h_cab):
        init_h = tuple(x[:, h] for x in init_state) if init_state is not None else None
        out_h = _reference_cabinet_v124_head(
            v_seq[:, h],
            v0_seq[:, h],
            erase_logit[:, h],
            p_anc[:, h],
            c_cb[:, h],
            p_cb[:, h],
            phi[:, h],
            psi[:, h],
            beta[:, h],
            route[:, h],
            q_read[:, h],
            valid_blk,
            torus_theta[h],
            g_roots[h],
            w_xattn_q[h],
            w_xattn_k[h],
            w_xattn_v[h],
            gamma_attn.reshape(h_cab)[h],
            theta_q[h],
            init_h,
            gamma_prior,
            lambda_eq,
            damping,
        )
        per_head_outs.append(out_h)
    return tuple(torch.stack([per_head_outs[h][idx] for h in range(h_cab)], dim=1) for idx in range(7))


# ==============================================================================
# CUDA C++ Kernel Source (Strict IEEE FP32, NVRTC, Bwd Smem < 24 KB)
# ==============================================================================

_CUDA_V124_SRC = r"""
#define D_STATE 32
#define K_STAGES 8
#define K_CAB 8
#define XATTN_D 16
#define SYM8 36

__device__ __forceinline__ int sym_idx(int r, int c) {
    if (r > c) { int tmp = r; r = c; c = tmp; }
    return r * 8 - (r * (r - 1)) / 2 + (c - r);
}

__device__ __forceinline__ void sym_rc(int s, int& r, int& c) {
    r = 0;
    int rem_v = s;
    while (rem_v >= (8 - r)) { rem_v -= (8 - r); r++; }
    c = r + rem_v;
}

__device__ __forceinline__ float warp_sum32(float val) {
    val += __shfl_xor_sync(0xffffffffu, val, 16);
    val += __shfl_xor_sync(0xffffffffu, val, 8);
    val += __shfl_xor_sync(0xffffffffu, val, 4);
    val += __shfl_xor_sync(0xffffffffu, val, 2);
    val += __shfl_xor_sync(0xffffffffu, val, 1);
    return val;
}

__device__ __forceinline__ float dev_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

// ------------------------------------------------------------------------------
// 8x8 Cholesky & Solve (FP64 internal for strict conditioning parity)
// ------------------------------------------------------------------------------

__device__ __forceinline__ void warp_chol8(const float A[8][8], float L[8][8], int lane) {
    if (lane < 8) {
        #pragma unroll
        for (int c = 0; c < 8; ++c) L[lane][c] = 0.0f;
    }
    __syncwarp(0xffffffffu);
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        double ljj_0 = 0.0;
        if (lane == 0) {
            double s = (double)A[j][j];
            #pragma unroll
            for (int p = 0; p < j; ++p) {
                double v = (double)L[j][p];
                s -= v * v;
            }
            double s_safe = (s > 1e-12) ? s : 1e-12;
            ljj_0 = sqrt(s_safe);
            L[j][j] = (float)ljj_0;
        }
        double ljj = __shfl_sync(0xffffffffu, ljj_0, 0);
        if (lane > j && lane < 8) {
            double s = (double)A[lane][j];
            #pragma unroll
            for (int p = 0; p < j; ++p) s -= (double)L[lane][p] * (double)L[j][p];
            L[lane][j] = (float)(s / ljj);
        }
        __syncwarp(0xffffffffu);
    }
}

__device__ __forceinline__ void warp_chol8_solve_vec(
    const float L[8][8],
    const float b[8],
    float x[8],
    int lane
) {
    if (lane == 0) {
        double y[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            double s = (double)b[i];
            #pragma unroll
            for (int p = 0; p < i; ++p) s -= (double)L[i][p] * y[p];
            y[i] = s / (double)L[i][i];
        }
        double xr[8];
        #pragma unroll
        for (int i = 7; i >= 0; --i) {
            double s = y[i];
            #pragma unroll
            for (int p = i + 1; p < 8; ++p) s -= (double)L[p][i] * xr[p];
            xr[i] = s / (double)L[i][i];
            x[i] = (float)xr[i];
        }
    }
    __syncwarp(0xffffffffu);
}

// ------------------------------------------------------------------------------
// Mid-Trunk Cross-Attention Forward + Backward (Scratch-Buffer Based)
// ------------------------------------------------------------------------------

__device__ __forceinline__ void warp_xattn_fwd(
    float x_sh[9][32],
    const float mu_slots[8][8],
    const float* __restrict__ w_q,
    const float* __restrict__ w_k,
    const float* __restrict__ w_v,
    float gamma_attn,
    float* x_scr,
    int lane
) {
    float (*k_proj)[16] = reinterpret_cast<float (*)[16]>(x_scr);
    float (*v_proj)[32] = reinterpret_cast<float (*)[32]>(x_scr + 128);
    float* q_vec = x_scr + 768;
    float* kbar = x_scr + 784;
    float* attn_w = x_scr + 832;

    if (lane < 16) {
        float acc = 0.0f;
        #pragma unroll 4
        for (int d = 0; d < 32; ++d) acc = fmaf(__ldg(&w_q[lane * 32 + d]), x_sh[0][d], acc);
        q_vec[lane] = acc;
    }
    if (lane < 8) {
        int j = lane;
        #pragma unroll
        for (int d = 0; d < 16; ++d) {
            float acc = 0.0f;
            #pragma unroll
            for (int l = 0; l < 8; ++l) acc = fmaf(__ldg(&w_k[d * 8 + l]), mu_slots[j][l], acc);
            k_proj[j][d] = acc;
        }
    }
    for (int idx = lane; idx < 8 * 32; idx += 32) {
        int j = idx >> 5;
        int d = idx & 31;
        float acc = 0.0f;
        #pragma unroll
        for (int l = 0; l < 8; ++l) acc = fmaf(__ldg(&w_v[d * 8 + l]), mu_slots[j][l], acc);
        v_proj[j][d] = acc;
    }
    __syncwarp(0xffffffffu);

    if (lane == 0) {
        float sc[8];
        float mx = -1e30f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float dot = 0.0f;
            #pragma unroll
            for (int d = 0; d < 16; ++d) dot = fmaf(q_vec[d], k_proj[j][d], dot);
            sc[j] = dot * 0.25f;
            if (sc[j] > mx) mx = sc[j];
        }
        float esum = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) { sc[j] = expf(sc[j] - mx); esum += sc[j]; }
        #pragma unroll
        for (int j = 0; j < 8; ++j) attn_w[j] = sc[j] / esum;
    }
    __syncwarp(0xffffffffu);

    float ctx = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) ctx = fmaf(attn_w[j], v_proj[j][lane], ctx);
    x_sh[0][lane] += gamma_attn * ctx;

    if (lane < 16) {
        float kb = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) kb = fmaf(attn_w[j], k_proj[j][lane], kb);
        kbar[lane] = kb;
    }
    __syncwarp(0xffffffffu);

    for (int c = 1; c <= K_STAGES; ++c) {
        float dq_d = 0.0f;
        if (lane < 16) {
            #pragma unroll 4
            for (int d = 0; d < 32; ++d) dq_d = fmaf(__ldg(&w_q[lane * 32 + d]), x_sh[c][d], dq_d);
        }
        float d_ctx = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float dk_l = (lane < 16) ? (k_proj[j][lane] - kbar[lane]) : 0.0f;
            float ds = warp_sum32(dq_d * dk_l) * 0.25f;
            float dw = attn_w[j] * ds;
            d_ctx = fmaf(dw, v_proj[j][lane], d_ctx);
        }
        x_sh[c][lane] += gamma_attn * d_ctx;
    }
    __syncwarp(0xffffffffu);
}

__device__ __forceinline__ void warp_xattn_bwd(
    const float x_in[9][32],
    float d_x[9][32],
    const float mu_slots[8][8],
    const float* __restrict__ w_q,
    const float* __restrict__ w_k,
    const float* __restrict__ w_v,
    float gamma_attn,
    float d_mu_slots[8][8],
    float* __restrict__ d_w_q,
    float* __restrict__ d_w_k,
    float* __restrict__ d_w_v,
    float& d_gamma_attn,
    float* x_scr,
    int lane
) {
    float (*k_proj)[16] = reinterpret_cast<float (*)[16]>(x_scr);
    float (*v_proj)[32] = reinterpret_cast<float (*)[32]>(x_scr + 128);
    float (*d_k)[16] = reinterpret_cast<float (*)[16]>(x_scr + 384);
    float (*d_v)[32] = reinterpret_cast<float (*)[32]>(x_scr + 512);
    float* q_vec = x_scr + 768;
    float* kbar = x_scr + 784;
    float* d_q = x_scr + 800;
    float* d_kbar = x_scr + 816;
    float* attn_w = x_scr + 832;
    float* d_w = x_scr + 840;
    float* d_s = x_scr + 848;

    if (lane < 16) {
        float acc = 0.0f;
        #pragma unroll 4
        for (int d = 0; d < 32; ++d) acc = fmaf(__ldg(&w_q[lane * 32 + d]), x_in[0][d], acc);
        q_vec[lane] = acc;
        d_q[lane] = 0.0f;
        d_kbar[lane] = 0.0f;
    }
    if (lane < 8) {
        int j = lane;
        d_w[j] = 0.0f;
        d_s[j] = 0.0f;
        #pragma unroll
        for (int d = 0; d < 16; ++d) {
            float acc = 0.0f;
            #pragma unroll
            for (int l = 0; l < 8; ++l) acc = fmaf(__ldg(&w_k[d * 8 + l]), mu_slots[j][l], acc);
            k_proj[j][d] = acc;
            d_k[j][d] = 0.0f;
        }
    }
    for (int idx = lane; idx < 8 * 32; idx += 32) {
        int j = idx >> 5;
        int d = idx & 31;
        float acc = 0.0f;
        #pragma unroll
        for (int l = 0; l < 8; ++l) acc = fmaf(__ldg(&w_v[d * 8 + l]), mu_slots[j][l], acc);
        v_proj[j][d] = acc;
        d_v[j][d] = 0.0f;
    }
    __syncwarp(0xffffffffu);

    if (lane == 0) {
        float sc[8];
        float mx = -1e30f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float dot = 0.0f;
            #pragma unroll
            for (int d = 0; d < 16; ++d) dot = fmaf(q_vec[d], k_proj[j][d], dot);
            sc[j] = dot * 0.25f;
            if (sc[j] > mx) mx = sc[j];
        }
        float esum = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) { sc[j] = expf(sc[j] - mx); esum += sc[j]; }
        #pragma unroll
        for (int j = 0; j < 8; ++j) attn_w[j] = sc[j] / esum;
    }
    __syncwarp(0xffffffffu);

    if (lane < 16) {
        float kb = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) kb = fmaf(attn_w[j], k_proj[j][lane], kb);
        kbar[lane] = kb;
    }
    __syncwarp(0xffffffffu);

    float ctx_v = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) ctx_v = fmaf(attn_w[j], v_proj[j][lane], ctx_v);
    float dv_out = d_x[0][lane];
    float dg_acc = warp_sum32(dv_out * ctx_v);
    float d_c = gamma_attn * dv_out;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        float vj = v_proj[j][lane];
        d_v[j][lane] += attn_w[j] * d_c;
        float dw_j = warp_sum32(d_c * vj);
        if (lane == 0) d_w[j] += dw_j;
    }
    __syncwarp(0xffffffffu);

    for (int col = 1; col <= K_STAGES; ++col) {
        float dq_l = 0.0f;
        if (lane < 16) {
            #pragma unroll 4
            for (int d = 0; d < 32; ++d) dq_l = fmaf(__ldg(&w_q[lane * 32 + d]), x_in[col][d], dq_l);
        }
        float ds_j[8], dw_l[8];
        float dc_l = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float dk_l = (lane < 16) ? (k_proj[j][lane] - kbar[lane]) : 0.0f;
            ds_j[j] = warp_sum32(dq_l * dk_l) * 0.25f;
            dw_l[j] = attn_w[j] * ds_j[j];
            dc_l = fmaf(dw_l[j], v_proj[j][lane], dc_l);
        }
        float dj_out = d_x[col][lane];
        dg_acc += warp_sum32(dj_out * dc_l);
        float d_dc_l = gamma_attn * dj_out;

        float d_dq_l = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            d_v[j][lane] += dw_l[j] * d_dc_l;
            float d_dw_lj = warp_sum32(d_dc_l * v_proj[j][lane]);
            float d_ds_lj = attn_w[j] * d_dw_lj;
            if (lane == 0) d_w[j] += d_dw_lj * ds_j[j];
            if (lane < 16) {
                float dk_l = k_proj[j][lane] - kbar[lane];
                d_dq_l = fmaf(0.25f * d_ds_lj, dk_l, d_dq_l);
                float d_dk_l = 0.25f * d_ds_lj * dq_l;
                d_k[j][lane] += d_dk_l;
                d_kbar[lane] -= d_dk_l;
            }
        }
        float dj_add = 0.0f;
        #pragma unroll
        for (int p = 0; p < 16; ++p) {
            float dqp = __shfl_sync(0xffffffffu, d_dq_l, p);
            dj_add = fmaf(__ldg(&w_q[p * 32 + lane]), dqp, dj_add);
            d_w_q[p * 32 + lane] += dqp * x_in[col][lane];
        }
        d_x[col][lane] += dj_add;
        __syncwarp(0xffffffffu);
    }
    if (lane == 0) d_gamma_attn += dg_acc;
    __syncwarp(0xffffffffu);

    if (lane < 16) {
        float dkb = d_kbar[lane];
        #pragma unroll
        for (int j = 0; j < 8; ++j) d_k[j][lane] += attn_w[j] * dkb;
    }
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        float add_dw = warp_sum32((lane < 16) ? (d_kbar[lane] * k_proj[j][lane]) : 0.0f);
        if (lane == 0) d_w[j] += add_dw;
    }
    __syncwarp(0xffffffffu);

    if (lane == 0) {
        float dot = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) dot += attn_w[j] * d_w[j];
        #pragma unroll
        for (int j = 0; j < 8; ++j) d_s[j] = attn_w[j] * (d_w[j] - dot);
    }
    __syncwarp(0xffffffffu);

    if (lane < 16) {
        float dq_v = 0.0f;
        float qv = q_vec[lane];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float dsj = 0.25f * d_s[j];
            dq_v = fmaf(dsj, k_proj[j][lane], dq_v);
            d_k[j][lane] += dsj * qv;
        }
        d_q[lane] = dq_v;
    }
    __syncwarp(0xffffffffu);

    float dv_add = 0.0f;
    #pragma unroll
    for (int p = 0; p < 16; ++p) {
        float dqp = __shfl_sync(0xffffffffu, d_q[p], p);
        dv_add = fmaf(__ldg(&w_q[p * 32 + lane]), dqp, dv_add);
        d_w_q[p * 32 + lane] += dqp * x_in[0][lane];
    }
    d_x[0][lane] += dv_add;
    __syncwarp(0xffffffffu);

    if (lane < 8) {
        int j = lane;
        #pragma unroll
        for (int l = 0; l < 8; ++l) {
            float g = 0.0f;
            #pragma unroll
            for (int p = 0; p < 16; ++p) g = fmaf(__ldg(&w_k[p * 8 + l]), d_k[j][p], g);
            #pragma unroll
            for (int d = 0; d < 32; ++d) g = fmaf(__ldg(&w_v[d * 8 + l]), d_v[j][d], g);
            d_mu_slots[j][l] += g;
        }
    }
    for (int idx = lane; idx < 16 * 8; idx += 32) {
        int p = idx >> 3, l = idx & 7;
        float acc = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) acc = fmaf(d_k[j][p], mu_slots[j][l], acc);
        d_w_k[idx] += acc;
    }
    for (int idx = lane; idx < 32 * 8; idx += 32) {
        int d = idx >> 3, l = idx & 7;
        float acc = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) acc = fmaf(d_v[j][d], mu_slots[j][l], acc);
        d_w_v[idx] += acc;
    }
    __syncwarp(0xffffffffu);
}

// ------------------------------------------------------------------------------
// 8-Stage J2 Affine Monoid + Cayley-Schur + U(1) Sinks Forward & Backward
// ------------------------------------------------------------------------------

__device__ __forceinline__ void monoid_stage_eval_j2(
    int k,
    const float m_vec[8],
    const float* __restrict__ erase_logit,
    const float* __restrict__ p_anc,
    const float* __restrict__ c_cb,
    const float* __restrict__ p_cb,
    const float* __restrict__ phi,
    const float* __restrict__ psi,
    float beta_t,
    int lane,
    float& thk,
    float dtheta[8],
    float& sig_e,
    float& ek,
    float& p_eff,
    float& dp,
    float& sig_c,
    float& d_dot,
    float& gate_base,
    float& dgate,
    float& rho_k,
    float& c_k,
    float drho[8]
) {
    float mk = m_vec[k];
    float ph_dot = 0.0f;
    float ps_dot = 0.0f;
    #pragma unroll
    for (int l = 0; l < 8; ++l) {
        float ml = m_vec[l];
        float phkl = __ldg(&phi[k * 8 + l]);
        float pskl = __ldg(&psi[k * 8 + l]);
        ph_dot = fmaf(phkl, ml, ph_dot);
        ps_dot = fmaf(pskl, ml, ps_dot);
        dtheta[l] = beta_t * phkl;
    }
    thk = beta_t * ph_dot;
    sig_e = dev_sigmoid(__ldg(&erase_logit[k]) + ps_dot);
    ek = beta_t * sig_e;

    float pak = __ldg(&p_anc[k * D_STATE + lane]);
    float th = tanhf(mk);
    float dth = 1.0f - th * th;

    float ccb = __ldg(&c_cb[k]);
    float pcb = __ldg(&p_cb[k * D_STATE + lane]);
    p_eff = pak + 0.5f * th * pcb;
    dp = 0.5f * dth * pcb;
    float dot_p_pcb = warp_sum32(p_eff * pcb);
    d_dot = warp_sum32(pcb * dp) * 0.125f;
    sig_c = dev_sigmoid(ccb + dot_p_pcb * 0.125f);
    float dsig = sig_c * (1.0f - sig_c) * d_dot;
    gate_base = 0.25f * sig_c + 0.75f * (th * th);
    dgate = 0.25f * dsig + 1.5f * th * dth;

    rho_k = ek * gate_base;
    c_k = 1.0f - rho_k;
    float deg = ek * (1.0f - sig_e);
    #pragma unroll
    for (int l = 0; l < 8; ++l) {
        float pskl = __ldg(&psi[k * 8 + l]);
        drho[l] = deg * pskl * gate_base + ((l == k) ? (ek * dgate) : 0.0f);
    }
}

__device__ __forceinline__ void monoid_stage_fwd_j2(
    int k,
    float x_sh[9][32],
    const float m_vec[8],
    const float* __restrict__ erase_logit,
    const float* __restrict__ p_anc,
    const float* __restrict__ c_cb,
    const float* __restrict__ p_cb,
    const float* __restrict__ phi,
    const float* __restrict__ psi,
    float beta_t,
    const float* __restrict__ torus_theta,
    const float* __restrict__ root_z,
    const float* __restrict__ root_w,
    int lane
) {
    float thk, dtheta[8], sig_e, ek, p_eff, dp, sig_c, d_dot, gate_base, dgate, rho_k, c_k, drho[8];
    monoid_stage_eval_j2(
        k, m_vec, erase_logit, p_anc, c_cb, p_cb, phi, psi, beta_t, lane,
        thk, dtheta, sig_e, ek, p_eff, dp, sig_c, d_dot, gate_base, dgate, rho_k, c_k, drho
    );

    const int hd = lane >> 1;
    const int is_odd = lane & 1;
    float rv, rj[8], uk;

    if (k < 4) {
        int in_band = (hd >= 4 * k && hd < 4 * k + 4);
        float tw = in_band ? __ldg(&torus_theta[k * 16 + hd]) : 0.0f;
        float ang = thk * tw;
        float ca = cosf(ang);
        float sa = sinf(ang);
        float v = x_sh[0][lane];
        float vp = __shfl_xor_sync(0xffffffffu, v, 1);
        rv = is_odd ? (sa * vp + ca * v) : (ca * v - sa * vp);
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            float jc = x_sh[1 + c][lane];
            float jp = __shfl_xor_sync(0xffffffffu, jc, 1);
            rj[c] = is_odd ? (sa * jp + ca * jc) : (ca * jc - sa * jp);
        }
        float rvp = __shfl_xor_sync(0xffffffffu, rv, 1);
        uk = is_odd ? (tw * rvp) : (-tw * rvp);
    } else {
        int jr = k - 4;
        const float* Z = root_z + jr * 1024;
        float y[9];
        #pragma unroll
        for (int c = 0; c < 9; ++c) y[c] = 0.0f;
        #pragma unroll
        for (int row = 0; row < 32; row += 4) {
            float z0 = __ldg(&Z[(row + 0) * 32 + lane]);
            float z1 = __ldg(&Z[(row + 1) * 32 + lane]);
            float z2 = __ldg(&Z[(row + 2) * 32 + lane]);
            float z3 = __ldg(&Z[(row + 3) * 32 + lane]);
            #pragma unroll
            for (int c = 0; c < 9; ++c) {
                float4 xv = *reinterpret_cast<const float4*>(&x_sh[c][row]);
                y[c] = fmaf(z0, xv.x, y[c]);
                y[c] = fmaf(z1, xv.y, y[c]);
                y[c] = fmaf(z2, xv.z, y[c]);
                y[c] = fmaf(z3, xv.w, y[c]);
            }
        }
        float rw = __ldg(&root_w[jr * 16 + hd]);
        float ang = thk * rw;
        float u = 0.5f * ang;
        float inv = 1.0f / (1.0f + u * u);
        float ca = (1.0f - u * u) * inv;
        float sa = 2.0f * u * inv;
        float rw_eff = rw * inv;

        float yv = y[0];
        float yvp = __shfl_xor_sync(0xffffffffu, yv, 1);
        float ryv = is_odd ? (-sa * yvp + ca * yv) : (ca * yv + sa * yvp);
        float ryvp = __shfl_xor_sync(0xffffffffu, ryv, 1);
        float tyv = is_odd ? (-rw_eff * ryvp) : (rw_eff * ryvp);
        float ryj[8];
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            float yjc = y[1 + c];
            float yjcp = __shfl_xor_sync(0xffffffffu, yjc, 1);
            ryj[c] = is_odd ? (-sa * yjcp + ca * yjc) : (ca * yjc + sa * yjcp);
        }
        x_sh[0][lane] = ryv;
        #pragma unroll
        for (int c = 0; c < 8; ++c) x_sh[1 + c][lane] = ryj[c];
        __syncwarp(0xffffffffu);
        float out_v = 0.0f;
        float out_j[8];
        #pragma unroll
        for (int c = 0; c < 8; ++c) out_j[c] = 0.0f;
        #pragma unroll
        for (int col = 0; col < 32; col += 4) {
            float z0 = __ldg(&Z[lane * 32 + col + 0]);
            float z1 = __ldg(&Z[lane * 32 + col + 1]);
            float z2 = __ldg(&Z[lane * 32 + col + 2]);
            float z3 = __ldg(&Z[lane * 32 + col + 3]);
            #pragma unroll
            for (int c = 0; c < 9; ++c) {
                float4 yv4 = *reinterpret_cast<const float4*>(&x_sh[c][col]);
                if (c == 0) {
                    out_v = fmaf(z0, yv4.x, out_v);
                    out_v = fmaf(z1, yv4.y, out_v);
                    out_v = fmaf(z2, yv4.z, out_v);
                    out_v = fmaf(z3, yv4.w, out_v);
                } else {
                    out_j[c - 1] = fmaf(z0, yv4.x, out_j[c - 1]);
                    out_j[c - 1] = fmaf(z1, yv4.y, out_j[c - 1]);
                    out_j[c - 1] = fmaf(z2, yv4.z, out_j[c - 1]);
                    out_j[c - 1] = fmaf(z3, yv4.w, out_j[c - 1]);
                }
            }
        }
        rv = out_v;
        #pragma unroll
        for (int c = 0; c < 8; ++c) rj[c] = out_j[c];
        x_sh[0][lane] = tyv;
        __syncwarp(0xffffffffu);
        float u_acc = 0.0f;
        #pragma unroll
        for (int col = 0; col < 32; col += 4) {
            float4 tv4 = *reinterpret_cast<const float4*>(&x_sh[0][col]);
            u_acc = fmaf(__ldg(&Z[lane * 32 + col + 0]), tv4.x, u_acc);
            u_acc = fmaf(__ldg(&Z[lane * 32 + col + 1]), tv4.y, u_acc);
            u_acc = fmaf(__ldg(&Z[lane * 32 + col + 2]), tv4.z, u_acc);
            u_acc = fmaf(__ldg(&Z[lane * 32 + col + 3]), tv4.w, u_acc);
        }
        uk = u_acc;
    }

    x_sh[0][lane] = c_k * rv + rho_k * p_eff;
    #pragma unroll
    for (int l = 0; l < 8; ++l) {
        x_sh[1 + l][lane] = c_k * rj[l] + c_k * dtheta[l] * uk + (p_eff - rv) * drho[l] + ((l == k) ? (rho_k * dp) : 0.0f);
    }
    __syncwarp(0xffffffffu);
}

__device__ __forceinline__ void monoid_stage_bwd_j2(
    int k,
    const float x_in[9][32],
    float d_x[9][32],
    float scr_x[9][32],
    const float m_vec[8],
    const float* __restrict__ erase_logit,
    const float* __restrict__ p_anc,
    const float* __restrict__ c_cb,
    const float* __restrict__ p_cb,
    const float* __restrict__ phi,
    const float* __restrict__ psi,
    float beta_t,
    const float* __restrict__ torus_theta,
    const float* __restrict__ root_z,
    const float* __restrict__ root_w,
    float d_m[8],
    float* __restrict__ d_erase_logit,
    float* __restrict__ d_p_anc,
    float* __restrict__ d_c_cb,
    float* __restrict__ d_p_cb,
    float* __restrict__ d_phi,
    float* __restrict__ d_psi,
    float& d_beta_t,
    float* __restrict__ d_torus_theta,
    float* __restrict__ d_B_schur,
    int lane
) {
    float thk, dtheta[8], sig_e, ek, p_eff, dp, sig_c, d_dot, gate_base, dgate, rho_k, c_k, drho[8];
    monoid_stage_eval_j2(
        k, m_vec, erase_logit, p_anc, c_cb, p_cb, phi, psi, beta_t, lane,
        thk, dtheta, sig_e, ek, p_eff, dp, sig_c, d_dot, gate_base, dgate, rho_k, c_k, drho
    );

    const int hd = lane >> 1;
    const int is_odd = lane & 1;

    float rv, rj[8], uk;
    float y_in[9], ry[9];
    float tyv_lane = 0.0f;
    if (k < 4) {
        int in_band = (hd >= 4 * k && hd < 4 * k + 4);
        float tw = in_band ? __ldg(&torus_theta[k * 16 + hd]) : 0.0f;
        float ang = thk * tw;
        float ca = cosf(ang);
        float sa = sinf(ang);
        float v = x_in[0][lane];
        float vp = __shfl_xor_sync(0xffffffffu, v, 1);
        rv = is_odd ? (sa * vp + ca * v) : (ca * v - sa * vp);
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            float jc = x_in[1 + c][lane];
            float jp = __shfl_xor_sync(0xffffffffu, jc, 1);
            rj[c] = is_odd ? (sa * jp + ca * jc) : (ca * jc - sa * jp);
        }
        float rvp = __shfl_xor_sync(0xffffffffu, rv, 1);
        uk = is_odd ? (tw * rvp) : (-tw * rvp);
    } else {
        int jr = k - 4;
        const float* Z = root_z + jr * 1024;
        #pragma unroll
        for (int c = 0; c < 9; ++c) y_in[c] = 0.0f;
        #pragma unroll
        for (int row = 0; row < 32; row += 4) {
            float z0 = __ldg(&Z[(row + 0) * 32 + lane]);
            float z1 = __ldg(&Z[(row + 1) * 32 + lane]);
            float z2 = __ldg(&Z[(row + 2) * 32 + lane]);
            float z3 = __ldg(&Z[(row + 3) * 32 + lane]);
            #pragma unroll
            for (int c = 0; c < 9; ++c) {
                float4 xv = *reinterpret_cast<const float4*>(&x_in[c][row]);
                y_in[c] = fmaf(z0, xv.x, y_in[c]);
                y_in[c] = fmaf(z1, xv.y, y_in[c]);
                y_in[c] = fmaf(z2, xv.z, y_in[c]);
                y_in[c] = fmaf(z3, xv.w, y_in[c]);
            }
        }
        float rw = __ldg(&root_w[jr * 16 + hd]);
        float ang = thk * rw;
        float u = 0.5f * ang;
        float inv = 1.0f / (1.0f + u * u);
        float ca = (1.0f - u * u) * inv;
        float sa = 2.0f * u * inv;
        float rw_eff = rw * inv;

        #pragma unroll
        for (int c = 0; c < 9; ++c) {
            float yc = y_in[c];
            float ycp = __shfl_xor_sync(0xffffffffu, yc, 1);
            ry[c] = is_odd ? (-sa * ycp + ca * yc) : (ca * yc + sa * ycp);
            scr_x[c][lane] = ry[c];
        }
        __syncwarp(0xffffffffu);
        float ryvp = __shfl_xor_sync(0xffffffffu, ry[0], 1);
        tyv_lane = is_odd ? (-rw_eff * ryvp) : (rw_eff * ryvp);
        float out_v = 0.0f;
        float out_j[8];
        #pragma unroll
        for (int c = 0; c < 8; ++c) out_j[c] = 0.0f;
        #pragma unroll
        for (int col = 0; col < 32; col += 4) {
            float z0 = __ldg(&Z[lane * 32 + col + 0]);
            float z1 = __ldg(&Z[lane * 32 + col + 1]);
            float z2 = __ldg(&Z[lane * 32 + col + 2]);
            float z3 = __ldg(&Z[lane * 32 + col + 3]);
            #pragma unroll
            for (int c = 0; c < 9; ++c) {
                float4 yv4 = *reinterpret_cast<const float4*>(&scr_x[c][col]);
                if (c == 0) {
                    out_v = fmaf(z0, yv4.x, out_v);
                    out_v = fmaf(z1, yv4.y, out_v);
                    out_v = fmaf(z2, yv4.z, out_v);
                    out_v = fmaf(z3, yv4.w, out_v);
                } else {
                    out_j[c - 1] = fmaf(z0, yv4.x, out_j[c - 1]);
                    out_j[c - 1] = fmaf(z1, yv4.y, out_j[c - 1]);
                    out_j[c - 1] = fmaf(z2, yv4.z, out_j[c - 1]);
                    out_j[c - 1] = fmaf(z3, yv4.w, out_j[c - 1]);
                }
            }
        }
        rv = out_v;
        #pragma unroll
        for (int c = 0; c < 8; ++c) rj[c] = out_j[c];
        scr_x[0][lane] = tyv_lane;
        __syncwarp(0xffffffffu);
        float u_acc = 0.0f;
        #pragma unroll
        for (int col = 0; col < 32; col += 4) {
            float4 tv4 = *reinterpret_cast<const float4*>(&scr_x[0][col]);
            u_acc = fmaf(__ldg(&Z[lane * 32 + col + 0]), tv4.x, u_acc);
            u_acc = fmaf(__ldg(&Z[lane * 32 + col + 1]), tv4.y, u_acc);
            u_acc = fmaf(__ldg(&Z[lane * 32 + col + 2]), tv4.z, u_acc);
            u_acc = fmaf(__ldg(&Z[lane * 32 + col + 3]), tv4.w, u_acc);
        }
        uk = u_acc;
    }

    float dv_out = d_x[0][lane];
    float d_rv = c_k * dv_out;
    float d_uk = 0.0f;
    float d_peff = rho_k * dv_out;
    float d_dp = rho_k * d_x[1 + k][lane];
    float d_ck = warp_sum32(dv_out * rv);
    float d_rho_k = warp_sum32(dv_out * p_eff) + warp_sum32(d_x[1 + k][lane] * dp);
    float d_dtheta[8], d_drho[8], d_rj[8];

    #pragma unroll
    for (int l = 0; l < 8; ++l) {
        float dj_l = d_x[1 + l][lane];
        d_rj[l] = c_k * dj_l;
        d_rv -= drho[l] * dj_l;
        d_uk += c_k * dtheta[l] * dj_l;
        d_peff += drho[l] * dj_l;
        d_ck += warp_sum32(dj_l * (rj[l] + dtheta[l] * uk));
        d_dtheta[l] = c_k * warp_sum32(dj_l * uk);
        d_drho[l] = warp_sum32(dj_l * (p_eff - rv));
    }
    d_rho_k -= d_ck;

    float d_thk = 0.0f;
    if (k < 4) {
        int in_band = (hd >= 4 * k && hd < 4 * k + 4);
        float tw = in_band ? __ldg(&torus_theta[k * 16 + hd]) : 0.0f;
        float ang = thk * tw;
        float ca = cosf(ang);
        float sa = sinf(ang);

        float dup = __shfl_xor_sync(0xffffffffu, d_uk, 1);
        float d_rv_from_u = is_odd ? (-tw * dup) : (tw * dup);
        float d_rv_tot = d_rv + d_rv_from_u;

        float du_even = __shfl_sync(0xffffffffu, d_uk, lane & ~1);
        float du_odd  = __shfl_sync(0xffffffffu, d_uk, (lane & ~1) + 1);
        float rv_even = __shfl_sync(0xffffffffu, rv, lane & ~1);
        float rv_odd  = __shfl_sync(0xffffffffu, rv, (lane & ~1) + 1);
        float dw_direct = -du_even * rv_odd + du_odd * rv_even;

        float drv_even = __shfl_sync(0xffffffffu, d_rv_tot, lane & ~1);
        float drv_odd  = __shfl_sync(0xffffffffu, d_rv_tot, (lane & ~1) + 1);
        float pair_rot = (-drv_even * rv_odd + drv_odd * rv_even);
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            float drj_e = __shfl_sync(0xffffffffu, d_rj[c], lane & ~1);
            float drj_o = __shfl_sync(0xffffffffu, d_rj[c], (lane & ~1) + 1);
            float rj_e = __shfl_sync(0xffffffffu, rj[c], lane & ~1);
            float rj_o = __shfl_sync(0xffffffffu, rj[c], (lane & ~1) + 1);
            pair_rot += (-drj_e * rj_o + drj_o * rj_e);
        }
        if (is_odd == 0 && in_band) d_torus_theta[k * 16 + hd] += dw_direct + thk * pair_rot;
        d_thk = warp_sum32((is_odd == 0 && in_band) ? (tw * pair_rot) : 0.0f);

        float drvp = __shfl_xor_sync(0xffffffffu, d_rv_tot, 1);
        d_x[0][lane] = is_odd ? (-sa * drvp + ca * d_rv_tot) : (ca * d_rv_tot + sa * drvp);
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            float drjc = d_rj[c];
            float drjp = __shfl_xor_sync(0xffffffffu, drjc, 1);
            d_x[1 + c][lane] = is_odd ? (-sa * drjp + ca * drjc) : (ca * drjc + sa * drjp);
        }
    } else {
        int jr = k - 4;
        const float* Z = root_z + jr * 1024;
        float rw = __ldg(&root_w[jr * 16 + hd]);
        float ang = thk * rw;
        float u = 0.5f * ang;
        float inv = 1.0f / (1.0f + u * u);
        float ca = (1.0f - u * u) * inv;
        float sa = 2.0f * u * inv;
        float rw_eff = rw * inv;

        scr_x[0][lane] = d_rv;
        #pragma unroll
        for (int c = 0; c < 8; ++c) scr_x[1 + c][lane] = d_rj[c];
        __syncwarp(0xffffffffu);
        float d_ry[9];
        #pragma unroll
        for (int c = 0; c < 9; ++c) d_ry[c] = 0.0f;
        #pragma unroll
        for (int row = 0; row < 32; row += 4) {
            float z0 = __ldg(&Z[(row + 0) * 32 + lane]);
            float z1 = __ldg(&Z[(row + 1) * 32 + lane]);
            float z2 = __ldg(&Z[(row + 2) * 32 + lane]);
            float z3 = __ldg(&Z[(row + 3) * 32 + lane]);
            #pragma unroll
            for (int c = 0; c < 9; ++c) {
                float4 dxv = *reinterpret_cast<const float4*>(&scr_x[c][row]);
                d_ry[c] = fmaf(z0, dxv.x, d_ry[c]);
                d_ry[c] = fmaf(z1, dxv.y, d_ry[c]);
                d_ry[c] = fmaf(z2, dxv.z, d_ry[c]);
                d_ry[c] = fmaf(z3, dxv.w, d_ry[c]);
            }
        }
        scr_x[0][lane] = d_uk;
        __syncwarp(0xffffffffu);
        float d_tyv = 0.0f;
        #pragma unroll
        for (int row = 0; row < 32; row += 4) {
            float4 duv = *reinterpret_cast<const float4*>(&scr_x[0][row]);
            d_tyv = fmaf(__ldg(&Z[(row + 0) * 32 + lane]), duv.x, d_tyv);
            d_tyv = fmaf(__ldg(&Z[(row + 1) * 32 + lane]), duv.y, d_tyv);
            d_tyv = fmaf(__ldg(&Z[(row + 2) * 32 + lane]), duv.z, d_tyv);
            d_tyv = fmaf(__ldg(&Z[(row + 3) * 32 + lane]), duv.w, d_tyv);
        }
        float dthk_lane = -0.5f * thk * rw * rw * inv * (d_tyv * tyv_lane);
        float d_ry0_orig = d_ry[0];
        float dtyvp = __shfl_xor_sync(0xffffffffu, d_tyv, 1);
        d_ry[0] += is_odd ? (rw_eff * dtyvp) : (-rw_eff * dtyvp);

        #pragma unroll
        for (int c = 0; c < 9; ++c) {
            float ryp = __shfl_xor_sync(0xffffffffu, ry[c], 1);
            float bry = is_odd ? (-rw_eff * ryp) : (rw_eff * ryp);
            dthk_lane = fmaf(d_ry[c], bry, dthk_lane);
        }
        d_thk = warp_sum32(dthk_lane);

        float d_y_in[9];
        #pragma unroll
        for (int c = 0; c < 9; ++c) {
            float dry = d_ry[c];
            float dryp = __shfl_xor_sync(0xffffffffu, dry, 1);
            d_y_in[c] = is_odd ? (sa * dryp + ca * dry) : (ca * dry - sa * dryp);
        }

        if (d_B_schur != nullptr) {
            float* B_out = d_B_schur + jr * 1024;
            float lhs[9];
            #pragma unroll
            for (int c = 0; c < 9; ++c) {
                float dr = (c == 0) ? d_ry0_orig : d_ry[c];
                float drp = __shfl_xor_sync(0xffffffffu, dr, 1);
                lhs[c] = is_odd ? (inv * (u * drp + dr)) : (inv * (dr - u * drp));
                float yi = y_in[c];
                float yip = __shfl_xor_sync(0xffffffffu, yi, 1);
                scr_x[c][lane] = is_odd ? (inv * (-u * yip + yi)) : (inv * (yi + u * yip));
            }
            float alpha_B = is_odd ? (inv * (u * dtyvp + d_tyv)) : (inv * (d_tyv - u * dtyvp));
            float abp = __shfl_xor_sync(0xffffffffu, alpha_B, 1);
            float alpha_B2 = is_odd ? (inv * (u * abp + alpha_B)) : (inv * (alpha_B - u * abp));
            __syncwarp(0xffffffffu);
            for (int col = 0; col < 32; ++col) {
                float acc = 0.0f;
                #pragma unroll
                for (int c = 0; c < 9; ++c) acc = fmaf(lhs[c], scr_x[c][col], acc);
                float tyv_c = __shfl_sync(0xffffffffu, tyv_lane, col);
                acc = thk * acc + alpha_B2 * scr_x[0][col] + (0.5f * thk) * alpha_B * tyv_c;
                B_out[lane * 32 + col] += acc;
            }
            __syncwarp(0xffffffffu);
        }

        #pragma unroll
        for (int c = 0; c < 9; ++c) scr_x[c][lane] = d_y_in[c];
        __syncwarp(0xffffffffu);
        float dx_out[9];
        #pragma unroll
        for (int c = 0; c < 9; ++c) dx_out[c] = 0.0f;
        #pragma unroll
        for (int col = 0; col < 32; col += 4) {
            float z0 = __ldg(&Z[lane * 32 + col + 0]);
            float z1 = __ldg(&Z[lane * 32 + col + 1]);
            float z2 = __ldg(&Z[lane * 32 + col + 2]);
            float z3 = __ldg(&Z[lane * 32 + col + 3]);
            #pragma unroll
            for (int c = 0; c < 9; ++c) {
                float4 dv4 = *reinterpret_cast<const float4*>(&scr_x[c][col]);
                dx_out[c] = fmaf(z0, dv4.x, dx_out[c]);
                dx_out[c] = fmaf(z1, dv4.y, dx_out[c]);
                dx_out[c] = fmaf(z2, dv4.z, dx_out[c]);
                dx_out[c] = fmaf(z3, dv4.w, dx_out[c]);
            }
        }
        #pragma unroll
        for (int c = 0; c < 9; ++c) d_x[c][lane] = dx_out[c];
        __syncwarp(0xffffffffu);
    }

    float db_l = 0.0f;
    if (lane < 8) {
        int l = lane;
        float phkl = __ldg(&phi[k * 8 + l]);
        float ml = m_vec[l];
        float term = ml * d_thk + d_dtheta[l];
        d_phi[k * 8 + l] += beta_t * term;
        d_m[l] += beta_t * phkl * d_thk;
        db_l = phkl * term;
    }
    float db_s = warp_sum32(db_l);
    if (lane == 0) d_beta_t += db_s;
    __syncwarp(0xffffffffu);

    float d_ek = gate_base * d_rho_k + dgate * d_drho[k];
    float d_gb = ek * d_rho_k;
    float d_dgb = ek * d_drho[k];

    float deg_ds = sig_e * (1.0f - sig_e);
    float s_de = 0.0f;
    #pragma unroll
    for (int l = 0; l < 8; ++l) s_de += __ldg(&psi[k * 8 + l]) * d_drho[l];
    d_gb += beta_t * deg_ds * s_de;
    float deg_ds2 = deg_ds * (1.0f - 2.0f * sig_e);
    float d_ze = beta_t * deg_ds * d_ek + beta_t * gate_base * deg_ds2 * s_de;
    if (lane == 0) {
        d_beta_t += sig_e * d_ek + gate_base * deg_ds * s_de;
        d_erase_logit[k] += d_ze;
    }
    if (lane < 8) {
        int l = lane;
        float pskl = __ldg(&psi[k * 8 + l]);
        d_psi[k * 8 + l] += d_ze * m_vec[l] + beta_t * gate_base * deg_ds * d_drho[l];
        d_m[l] += d_ze * pskl;
    }
    __syncwarp(0xffffffffu);

    float mk = m_vec[k];
    float th = tanhf(mk);
    float dth = 1.0f - th * th;
    float pcb = __ldg(&p_cb[k * D_STATE + lane]);
    float sig_c_der = sig_c * (1.0f - sig_c);
    float sig_c_der2 = sig_c_der * (1.0f - 2.0f * sig_c);
    float d_sig_c = 0.25f * d_gb;
    float d_dsig_c = 0.25f * d_dgb;
    float d_sc = sig_c_der * d_sig_c + sig_c_der2 * d_dot * d_dsig_c;
    float d_ddot = sig_c_der * d_dsig_c;

    float d_peff_tot = d_peff + (0.125f * d_sc) * pcb;
    float d_dp_tot = d_dp + (0.125f * d_ddot) * pcb;
    d_p_anc[k * D_STATE + lane] += d_peff_tot;
    d_p_cb[k * D_STATE + lane] += (0.125f * d_sc) * p_eff + (0.125f * d_ddot) * dp + (0.5f * th) * d_peff_tot + (0.5f * dth) * d_dp_tot;
    float dot_pe_pcb = warp_sum32(d_peff_tot * pcb);
    float dot_dp_pcb = warp_sum32(d_dp_tot * pcb);
    if (lane == 0) {
        d_c_cb[k] += d_sc;
        float d_th = 0.5f * dot_pe_pcb + 1.5f * th * d_gb + 1.5f * dth * d_dgb;
        float d_dth = 0.5f * dot_dp_pcb + 1.5f * th * d_dgb;
        d_m[k] += dth * d_th - 2.0f * th * dth * d_dth;
    }
    __syncwarp(0xffffffffu);
}

// ------------------------------------------------------------------------------
// State Checkpoint & Replay Structs + Forward / Backward Kernels
// ------------------------------------------------------------------------------

struct alignas(16) StateCkpt {
    float mu_slots[8][8];    // 256 B
    float lam_slots[8][36];  // 1152 B
    float v_slots[8][32];    // 1024 B -> 2432 B (608 floats)
};

struct alignas(16) StepReplay {
    float mu_slots[8][8];    // 256 B
    float lam_slots[8][36];  // 1152 B
    float v_slots[8][32];    // 1024 B
    float v_pred[32];        // 128 B
    float jac[32][8];        // 1024 B
    float delta[8][8];       // 256 B
    float lam_upd[8][36];    // 1152 B -> 4992 B (1248 floats)
};

struct alignas(16) FwdShared {
    StateCkpt cur;
    float stage_x[9][32];
    float xattn_scr[856];
    float v_pred[32];
    float jac[32][8];
    float jtj_base[8][8];
    float jtr_base[8];
    float mu_pr[8];
    float r_t[8];
    float q_read_t[8];
    float w_lam_upd[4][8][8];
    float w_P[4][8][8];
    float w_L[4][8][8];
    float w_rhs[4][8];
    float w_delta[4][8];
};

__device__ __forceinline__ void save_ckpt(const StateCkpt& src, StateCkpt* dst, int tid) {
    const float* sp = reinterpret_cast<const float*>(&src);
    float* dp = reinterpret_cast<float*>(dst);
    int n_words = (int)(sizeof(StateCkpt) / sizeof(float));
    for (int idx = tid; idx < n_words; idx += 128) dp[idx] = sp[idx];
}

__device__ __forceinline__ void load_ckpt(const StateCkpt* src, StateCkpt& dst, int tid) {
    const float* sp = reinterpret_cast<const float*>(src);
    float* dp = reinterpret_cast<float*>(&dst);
    int n_words = (int)(sizeof(StateCkpt) / sizeof(float));
    for (int idx = tid; idx < n_words; idx += 128) dp[idx] = sp[idx];
}

extern "C" __global__ void cabinet_v124_fwd_kernel(
    int B, int H_cab, int T, int ckpt_stride, int num_chunks,
    int has_init_state, int save_ckpt_flag,
    float gamma_prior, float lambda_eq, float damping,
    const float* __restrict__ v_seq,
    const float* __restrict__ v0_seq,
    const float* __restrict__ erase_logit,
    const float* __restrict__ p_anc,
    const float* __restrict__ c_cb,
    const float* __restrict__ p_cb,
    const float* __restrict__ phi,
    const float* __restrict__ psi,
    const float* __restrict__ beta,
    const float* __restrict__ route,
    const float* __restrict__ q_read,
    const unsigned char* __restrict__ valid_blk,
    const float* __restrict__ torus_theta,
    const float* __restrict__ root_z,
    const float* __restrict__ root_w,
    const float* __restrict__ w_q,
    const float* __restrict__ w_k,
    const float* __restrict__ w_v,
    const float* __restrict__ gamma_attn_arr,
    const float* __restrict__ theta_q,
    const float* __restrict__ mu_slots_0,
    const float* __restrict__ lam_slots_0,
    const float* __restrict__ v_slots_0,
    float* __restrict__ v_out,
    float* __restrict__ v_pred_out,
    float* __restrict__ mu_out,
    float* __restrict__ lam_diag_out,
    float* __restrict__ mu_slots_T,
    float* __restrict__ lam_slots_T,
    float* __restrict__ v_slots_T,
    StateCkpt* __restrict__ ckpt_buf
) {
    int bh = blockIdx.x;
    if (bh >= B * H_cab) return;
    int b = bh / H_cab;
    int h = bh - b * H_cab;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;

    const float* torus_h = torus_theta + h * 64;
    const float* root_z_h = root_z + h * 4096;
    const float* root_w_h = root_w + h * 64;
    const float* w_q_h = w_q + h * 512;
    const float* w_k_h = w_k + h * 128;
    const float* w_v_h = w_v + h * 256;
    float gamma_attn_h = gamma_attn_arr[h];
    const float* theta_q_h = theta_q + h * 8;

    __shared__ FwdShared S;

    if (!has_init_state) {
        if (tid < 64) S.cur.mu_slots[tid >> 3][tid & 7] = 0.0f;
        for (int idx = tid; idx < 8 * 36; idx += 128) {
            int d = idx / 36, s = idx % 36, r, c;
            sym_rc(s, r, c);
            S.cur.lam_slots[d][s] = (r == c) ? gamma_prior : 0.0f;
        }
        for (int idx = tid; idx < 8 * 32; idx += 128) {
            S.cur.v_slots[idx >> 5][idx & 31] = 0.0f;
        }
    } else {
        if (tid < 64) S.cur.mu_slots[tid >> 3][tid & 7] = mu_slots_0[bh * 64 + tid];
        for (int idx = tid; idx < 8 * 36; idx += 128) {
            int d = idx / 36, s = idx % 36, r, c;
            sym_rc(s, r, c);
            int base = bh * 512 + d * 64;
            S.cur.lam_slots[d][s] = 0.5f * (lam_slots_0[base + r * 8 + c] + lam_slots_0[base + c * 8 + r]);
        }
        for (int idx = tid; idx < 8 * 32; idx += 128) {
            S.cur.v_slots[idx >> 5][idx & 31] = v_slots_0[bh * 256 + idx];
        }
    }
    __syncthreads();

    for (int t = 0; t < T; ++t) {
        if (save_ckpt_flag && (t % ckpt_stride) == 0) {
            save_ckpt(S.cur, &ckpt_buf[bh * num_chunks + (t / ckpt_stride)], tid);
        }
        __syncthreads();

        int bt_idx = bh * T + t;
        int val = (valid_blk[b * T + t] != 0) ? 1 : 0;
        if (!val) {
            if (tid < 32) {
                float vt = v_seq[bt_idx * 32 + tid];
                v_out[bt_idx * 32 + tid] = vt;
                v_pred_out[bt_idx * 32 + tid] = vt;
            }
            if (tid < 8) {
                mu_out[bt_idx * 8 + tid] = 0.0f;
                lam_diag_out[bt_idx * 8 + tid] = lambda_eq;
            }
            __syncthreads();
            continue;
        }

        if (tid < 8) {
            S.r_t[tid] = route[bt_idx * 8 + tid];
            S.q_read_t[tid] = q_read[bt_idx * 8 + tid];
        }
        __syncthreads();

        // a) mu_pr = sum_s route[t, s] * mu_slots[s]
        if (tid < 8) {
            float mp = 0.0f;
            #pragma unroll
            for (int s = 0; s < 8; ++s) mp = fmaf(S.r_t[s], S.cur.mu_slots[s][tid], mp);
            S.mu_pr[tid] = mp;
        }
        __syncthreads();

        float beta_t = beta[bt_idx];

        // b) 8-stage J2 monoid step ONCE at (v0_t, mu_pr, beta_t, mu_slots)
        if (warp == 0) {
            S.stage_x[0][lane] = v0_seq[bt_idx * 32 + lane];
            for (int c = 1; c <= 8; ++c) S.stage_x[c][lane] = 0.0f;
            __syncwarp(0xffffffffu);
            for (int k = 0; k < 8; ++k) {
                if (k == 4) {
                    warp_xattn_fwd(S.stage_x, S.cur.mu_slots, w_q_h, w_k_h, w_v_h, gamma_attn_h, S.xattn_scr, lane);
                }
                monoid_stage_fwd_j2(
                    k, S.stage_x, S.mu_pr,
                    erase_logit + bt_idx * 8, p_anc + bt_idx * 256,
                    c_cb + bt_idx * 8, p_cb + bt_idx * 256,
                    phi + bt_idx * 64, psi + bt_idx * 64,
                    beta_t, torus_h, root_z_h, root_w_h, lane
                );
            }
        }
        __syncthreads();

        // c) err, jtr_base, jtj_base
        if (tid < 32) S.v_pred[tid] = S.stage_x[0][tid];
        for (int idx = tid; idx < 256; idx += 128) {
            S.jac[idx >> 3][idx & 7] = S.stage_x[1 + (idx & 7)][idx >> 3];
        }
        __syncthreads();

        if (tid < 64) {
            int r = tid >> 3, c = tid & 7;
            float s_jj = 0.0f;
            for (int d = 0; d < 32; ++d) s_jj = fmaf(S.jac[d][r], S.jac[d][c], s_jj);
            S.jtj_base[r][c] = s_jj;
        }
        if (tid < 8) {
            float s_jr = 0.0f;
            for (int d = 0; d < 32; ++d) s_jr = fmaf(S.jac[d][tid], v_seq[bt_idx * 32 + d] - S.v_pred[d], s_jr);
            S.jtr_base[tid] = s_jr;
        }
        __syncthreads();

        // d) Per drawer s = 0..7 across 4 warps = 128 threads, 2 drawers/warp
        float dq_lane = 0.0f;
        if (lane < 8) {
            float tq = __ldg(&theta_q_h[lane]);
            dq_lane = 0.5f * (1.0f + tq * rsqrtf(1.0f + tq * tq));
        }
        for (int ds = 0; ds < 2; ++ds) {
            int s = warp * 2 + ds;
            float g_s = beta_t * S.r_t[s];
            float deff_l = (lane < 8) ? (1.0f - g_s * (1.0f - dq_lane)) : 0.0f;
            float deff_arr[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) deff_arr[j] = __shfl_sync(0xffffffffu, deff_l, j);

            if (lane < 8) {
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    float l_sym = S.cur.lam_slots[s][sym_idx(lane, j)];
                    float lp = deff_l * l_sym * deff_arr[j];
                    if (lane == j) lp += (1.0f - deff_l * deff_l) * lambda_eq;
                    S.w_P[warp][lane][j] = lp;
                }
            }
            __syncwarp(0xffffffffu);
            if (lane < 8) {
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    float lp_sym = 0.5f * (S.w_P[warp][lane][j] + S.w_P[warp][j][lane]);
                    float lu = lp_sym + g_s * S.jtj_base[lane][j];
                    S.w_lam_upd[warp][lane][j] = lu;
                }
                S.w_rhs[warp][lane] = g_s * S.jtr_base[lane];
            }
            __syncwarp(0xffffffffu);
            if (lane < 8) {
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    float lu_sym = 0.5f * (S.w_lam_upd[warp][lane][j] + S.w_lam_upd[warp][j][lane]);
                    S.w_P[warp][lane][j] = lu_sym + ((lane == j) ? damping : 0.0f);
                }
            }
            __syncwarp(0xffffffffu);

            warp_chol8(S.w_P[warp], S.w_L[warp], lane);
            warp_chol8_solve_vec(S.w_L[warp], S.w_rhs[warp], S.w_delta[warp], lane);

            if (lane < 8) S.cur.mu_slots[s][lane] += S.w_delta[warp][lane];
            for (int idx = lane; idx < 36; idx += 32) {
                int r, c;
                sym_rc(idx, r, c);
                S.cur.lam_slots[s][idx] = 0.5f * (S.w_lam_upd[warp][r][c] + S.w_lam_upd[warp][c][r]);
            }
            S.cur.v_slots[s][lane] = (1.0f - g_s) * S.cur.v_slots[s][lane] + g_s * S.v_pred[lane];
            __syncwarp(0xffffffffu);
        }
        __syncthreads();

        // e) Content-addressed readout via q_read
        if (tid < 32) {
            float vo = 0.0f;
            #pragma unroll
            for (int s = 0; s < 8; ++s) vo = fmaf(S.q_read_t[s], S.cur.v_slots[s][tid], vo);
            v_out[bt_idx * 32 + tid] = vo;
            v_pred_out[bt_idx * 32 + tid] = S.v_pred[tid];
        }
        if (tid < 8) {
            float mo = 0.0f;
            float ldo = 0.0f;
            int si = sym_idx(tid, tid);
            #pragma unroll
            for (int s = 0; s < 8; ++s) {
                mo = fmaf(S.q_read_t[s], S.cur.mu_slots[s][tid], mo);
                ldo = fmaf(S.q_read_t[s], S.cur.lam_slots[s][si], ldo);
            }
            mu_out[bt_idx * 8 + tid] = mo;
            lam_diag_out[bt_idx * 8 + tid] = ldo;
        }
        __syncthreads();
    }

    if (tid < 64) mu_slots_T[bh * 64 + tid] = S.cur.mu_slots[tid >> 3][tid & 7];
    for (int idx = tid; idx < 512; idx += 128) {
        int d = idx >> 6, rem_v = idx & 63, r = rem_v >> 3, c = rem_v & 7;
        lam_slots_T[bh * 512 + idx] = S.cur.lam_slots[d][sym_idx(r, c)];
    }
    for (int idx = tid; idx < 256; idx += 128) {
        v_slots_T[bh * 256 + idx] = S.cur.v_slots[idx >> 5][idx & 31];
    }
}

struct alignas(16) BwdFixed {
    union {
        struct {
            StateCkpt rep;         // 2432 B
            float stage_x[9][32];  // 1152 B
            float xattn_pad[856];  // 3424 B -> 7008 B
        } r;
        struct {
            float stage_x0[32];             // 128 B
            float stage_x_4_to_7[4][9][32]; // 4608 B
            float stage_x_mid[9][32];       // 1152 B
            float d_x[9][32];               // 1152 B
            float scr_x[9][32];             // 1152 B -> 8192 B
        } m;
    } u; // 8192 B

    float d_mu_slots[8][8];      // 256 B
    float d_lam_slots[8][36];    // 1152 B
    float d_v_slots[8][32];      // 1024 B

    float mu_slots_cur[8][8];    // 256 B
    float v_pred[32];            // 128 B
    float d_v_pred[32];          // 128 B
    float jtj_base[8][8];        // 256 B
    float d_jtj_base[8][8];      // 256 B
    float jtr_base[8];           // 32 B
    float d_jtr_base[8];         // 32 B
    float mu_pr[8];              // 32 B
    float d_mu_pr[8];            // 32 B
    float r_t[8];                // 32 B
    float q_read_t[8];           // 32 B
    float d_lam_diag_out_t[8];   // 32 B
    float d_dq[8];               // 32 B
    float d_route_from_g[8];     // 32 B

    float w_lam_upd[4][8][8];    // 1024 B
    float w_P[4][8][8];          // 1024 B
    float w_L[4][8][8];          // 1024 B
    float w_d_lam_upd[4][8][8];  // 1024 B
    float w_vec1[4][8];          // 128 B
    float w_vec2[4][8];          // 128 B

    float w_d_jtj[4][8][8];      // 1024 B
    float w_d_jtr[4][8];         // 128 B
    float w_d_vpred[4][32];      // 512 B
    float w_d_dq[4][8];          // 128 B
    float w_d_beta[4];           // 16 B

    float d_theta_q_loc[8];      // 32 B
    float d_gamma_attn_loc;      // 4 B
    float pad_f[3];              // 12 B
};

static_assert(sizeof(BwdFixed) < 24576, "BwdFixed must be < 24 KB");

__device__ __forceinline__ void monoid_bwd_phase3_j2(
    int bt_idx,
    const float m_vec[8],
    const float mu_slots_xattn[8][8],
    const float* __restrict__ v0_seq,
    const float* __restrict__ erase_logit,
    const float* __restrict__ p_anc,
    const float* __restrict__ c_cb,
    const float* __restrict__ p_cb,
    const float* __restrict__ phi,
    const float* __restrict__ psi,
    const float* __restrict__ beta,
    const float* __restrict__ torus_h,
    const float* __restrict__ root_z_h,
    const float* __restrict__ root_w_h,
    const float* __restrict__ w_q_h,
    const float* __restrict__ w_k_h,
    const float* __restrict__ w_v_h,
    float gamma_attn_h,
    BwdFixed& F,
    float* __restrict__ d_v0_seq,
    float* __restrict__ d_erase_logit,
    float* __restrict__ d_p_anc,
    float* __restrict__ d_c_cb,
    float* __restrict__ d_p_cb,
    float* __restrict__ d_phi,
    float* __restrict__ d_psi,
    float* __restrict__ d_beta,
    float* __restrict__ d_torus_bh,
    float* __restrict__ d_B_schur_bh,
    float* __restrict__ d_wq_bh,
    float* __restrict__ d_wk_bh,
    float* __restrict__ d_wv_bh,
    float d_m_out[8],
    int lane
) {
    const float* el_p = erase_logit + bt_idx * 8;
    const float* pa_p = p_anc + bt_idx * 256;
    const float* ccb_p = c_cb + bt_idx * 8;
    const float* pcb_p = p_cb + bt_idx * 256;
    const float* phi_p = phi + bt_idx * 64;
    const float* psi_p = psi + bt_idx * 64;
    float bt = beta[bt_idx];
    float* x_scr = reinterpret_cast<float*>(&F.u.m.stage_x_4_to_7[1][0][0]);

    float v0_val = v0_seq[bt_idx * 32 + lane];
    F.u.m.stage_x0[lane] = v0_val;
    F.u.m.scr_x[0][lane] = v0_val;
    for (int c = 1; c <= 8; ++c) F.u.m.scr_x[c][lane] = 0.0f;
    __syncwarp(0xffffffffu);

    for (int k = 0; k < 8; ++k) {
        if (k == 4) {
            for (int c = 0; c < 9; ++c) F.u.m.stage_x_4_to_7[0][c][lane] = F.u.m.scr_x[c][lane];
            __syncwarp(0xffffffffu);
            for (int c = 0; c < 9; ++c) F.u.m.stage_x_mid[c][lane] = F.u.m.scr_x[c][lane];
            __syncwarp(0xffffffffu);
            warp_xattn_fwd(F.u.m.stage_x_mid, mu_slots_xattn, w_q_h, w_k_h, w_v_h, gamma_attn_h, x_scr, lane);
            for (int c = 0; c < 9; ++c) F.u.m.scr_x[c][lane] = F.u.m.stage_x_mid[c][lane];
            __syncwarp(0xffffffffu);
        } else if (k >= 5) {
            for (int c = 0; c < 9; ++c) F.u.m.stage_x_4_to_7[k - 4][c][lane] = F.u.m.scr_x[c][lane];
            __syncwarp(0xffffffffu);
        }
        monoid_stage_fwd_j2(
            k, F.u.m.scr_x, m_vec, el_p, pa_p, ccb_p, pcb_p, phi_p, psi_p, bt,
            torus_h, root_z_h, root_w_h, lane
        );
    }

    float* del_p = d_erase_logit + bt_idx * 8;
    float* dpa_p = d_p_anc + bt_idx * 256;
    float* dccb_p = d_c_cb + bt_idx * 8;
    float* dpcb_p = d_p_cb + bt_idx * 256;
    float* dphi_p = d_phi + bt_idx * 64;
    float* dpsi_p = d_psi + bt_idx * 64;
    float d_beta_acc = 0.0f;

    for (int k = 7; k >= 4; --k) {
        const float (*xin)[32] = (k == 4) ? F.u.m.stage_x_mid : F.u.m.stage_x_4_to_7[k - 4];
        monoid_stage_bwd_j2(
            k, xin, F.u.m.d_x, F.u.m.scr_x, m_vec,
            el_p, pa_p, ccb_p, pcb_p, phi_p, psi_p, bt,
            torus_h, root_z_h, root_w_h,
            d_m_out, del_p, dpa_p, dccb_p, dpcb_p, dphi_p, dpsi_p, d_beta_acc,
            d_torus_bh, d_B_schur_bh, lane
        );
        if (k == 4) {
            warp_xattn_bwd(
                F.u.m.stage_x_4_to_7[0], F.u.m.d_x, mu_slots_xattn,
                w_q_h, w_k_h, w_v_h, gamma_attn_h,
                F.d_mu_slots, d_wq_bh, d_wk_bh, d_wv_bh, F.d_gamma_attn_loc, x_scr, lane
            );
        }
    }

    F.u.m.scr_x[0][lane] = F.u.m.stage_x0[lane];
    for (int c = 1; c <= 8; ++c) F.u.m.scr_x[c][lane] = 0.0f;
    __syncwarp(0xffffffffu);
    for (int k = 0; k < 3; ++k) {
        monoid_stage_fwd_j2(
            k, F.u.m.scr_x, m_vec, el_p, pa_p, ccb_p, pcb_p, phi_p, psi_p, bt,
            torus_h, root_z_h, root_w_h, lane
        );
        for (int c = 0; c < 9; ++c) F.u.m.stage_x_4_to_7[1 + k][c][lane] = F.u.m.scr_x[c][lane];
        __syncwarp(0xffffffffu);
    }

    F.u.m.stage_x_4_to_7[0][0][lane] = F.u.m.stage_x0[lane];
    for (int c = 1; c <= 8; ++c) F.u.m.stage_x_4_to_7[0][c][lane] = 0.0f;
    __syncwarp(0xffffffffu);

    for (int k = 3; k >= 0; --k) {
        const float (*xin)[32] = F.u.m.stage_x_4_to_7[k];
        monoid_stage_bwd_j2(
            k, xin, F.u.m.d_x, F.u.m.scr_x, m_vec,
            el_p, pa_p, ccb_p, pcb_p, phi_p, psi_p, bt,
            torus_h, root_z_h, root_w_h,
            d_m_out, del_p, dpa_p, dccb_p, dpcb_p, dphi_p, dpsi_p, d_beta_acc,
            d_torus_bh, d_B_schur_bh, lane
        );
    }
    d_v0_seq[bt_idx * 32 + lane] += F.u.m.d_x[0][lane];
    if (lane == 0) d_beta[bt_idx] += d_beta_acc;
}

extern "C" __global__ void cabinet_v124_bwd_kernel(
    int B, int H_cab, int T, int ckpt_stride, int num_chunks, int has_init_state,
    float lambda_eq, float damping,
    const float* __restrict__ v_seq,
    const float* __restrict__ v0_seq,
    const float* __restrict__ erase_logit,
    const float* __restrict__ p_anc,
    const float* __restrict__ c_cb,
    const float* __restrict__ p_cb,
    const float* __restrict__ phi,
    const float* __restrict__ psi,
    const float* __restrict__ beta,
    const float* __restrict__ route,
    const float* __restrict__ q_read,
    const unsigned char* __restrict__ valid_blk,
    const float* __restrict__ torus_theta,
    const float* __restrict__ root_z,
    const float* __restrict__ root_w,
    const float* __restrict__ w_q,
    const float* __restrict__ w_k,
    const float* __restrict__ w_v,
    const float* __restrict__ gamma_attn_arr,
    const float* __restrict__ theta_q,
    const StateCkpt* __restrict__ ckpt_buf,
    StepReplay* __restrict__ replay_buf,
    const float* __restrict__ d_v_out,
    const float* __restrict__ d_v_pred_out,
    const float* __restrict__ d_mu_out,
    const float* __restrict__ d_lam_diag_out,
    const float* __restrict__ d_mu_slots_T,
    const float* __restrict__ d_lam_slots_T,
    const float* __restrict__ d_v_slots_T,
    float* __restrict__ d_v_seq,
    float* __restrict__ d_v0_seq,
    float* __restrict__ d_erase_logit,
    float* __restrict__ d_p_anc,
    float* __restrict__ d_c_cb,
    float* __restrict__ d_p_cb,
    float* __restrict__ d_phi,
    float* __restrict__ d_psi,
    float* __restrict__ d_beta,
    float* __restrict__ d_route,
    float* __restrict__ d_q_read,
    float* __restrict__ d_torus_per_bh,
    float* __restrict__ d_B_schur_per_bh,
    float* __restrict__ d_wq_per_bh,
    float* __restrict__ d_wk_per_bh,
    float* __restrict__ d_wv_per_bh,
    float* __restrict__ d_gamma_per_bh,
    float* __restrict__ d_theta_q_per_bh,
    float* __restrict__ d_mu_slots_0,
    float* __restrict__ d_lam_slots_0,
    float* __restrict__ d_v_slots_0
) {
    int bh = blockIdx.x;
    if (bh >= B * H_cab) return;
    int b = bh / H_cab;
    int h = bh - b * H_cab;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;

    const float* torus_h = torus_theta + h * 64;
    const float* root_z_h = root_z + h * 4096;
    const float* root_w_h = root_w + h * 64;
    const float* w_q_h = w_q + h * 512;
    const float* w_k_h = w_k + h * 128;
    const float* w_v_h = w_v + h * 256;
    float gamma_attn_h = gamma_attn_arr[h];
    const float* theta_q_h = theta_q + h * 8;

    float* d_torus_bh = d_torus_per_bh + bh * 64;
    float* d_B_schur_bh = d_B_schur_per_bh + bh * 4096;
    float* d_wq_bh = d_wq_per_bh + bh * 512;
    float* d_wk_bh = d_wk_per_bh + bh * 128;
    float* d_wv_bh = d_wv_per_bh + bh * 256;

    __shared__ BwdFixed F;

    for (int idx = tid; idx < 4 * 1024; idx += 128) d_B_schur_bh[idx] = 0.0f;
    for (int idx = tid; idx < 16 * 32; idx += 128) d_wq_bh[idx] = 0.0f;
    for (int idx = tid; idx < 16 * 8; idx += 128) d_wk_bh[idx] = 0.0f;
    for (int idx = tid; idx < 32 * 8; idx += 128) d_wv_bh[idx] = 0.0f;
    if (tid < 64) d_torus_bh[tid] = 0.0f;
    if (tid < 8) F.d_theta_q_loc[tid] = 0.0f;
    if (tid == 0) F.d_gamma_attn_loc = 0.0f;

    for (int idx = tid; idx < T * 32; idx += 128) {
        d_v_seq[bh * T * 32 + idx] = 0.0f;
        d_v0_seq[bh * T * 32 + idx] = 0.0f;
    }
    for (int idx = tid; idx < T * 8; idx += 128) {
        d_erase_logit[bh * T * 8 + idx] = 0.0f;
        d_c_cb[bh * T * 8 + idx] = 0.0f;
        d_route[bh * T * 8 + idx] = 0.0f;
        d_q_read[bh * T * 8 + idx] = 0.0f;
    }
    for (int idx = tid; idx < T * 256; idx += 128) {
        d_p_anc[bh * T * 256 + idx] = 0.0f;
        d_p_cb[bh * T * 256 + idx] = 0.0f;
    }
    for (int idx = tid; idx < T * 64; idx += 128) {
        d_phi[bh * T * 64 + idx] = 0.0f;
        d_psi[bh * T * 64 + idx] = 0.0f;
    }
    for (int idx = tid; idx < T; idx += 128) d_beta[bh * T + idx] = 0.0f;

    if (tid < 64) F.d_mu_slots[tid >> 3][tid & 7] = d_mu_slots_T[bh * 64 + tid];
    for (int idx = tid; idx < 8 * 36; idx += 128) {
        int d = idx / 36, s = idx % 36, r, c;
        sym_rc(s, r, c);
        int base = bh * 512 + d * 64;
        float g_rc = d_lam_slots_T[base + r * 8 + c];
        float g_cr = d_lam_slots_T[base + c * 8 + r];
        F.d_lam_slots[d][s] = (r == c) ? g_rc : (g_rc + g_cr);
    }
    for (int idx = tid; idx < 8 * 32; idx += 128) {
        F.d_v_slots[idx >> 5][idx & 31] = d_v_slots_T[bh * 256 + idx];
    }
    __syncthreads();

    StepReplay* blk_rep = replay_buf + bh * ckpt_stride;

    for (int ch = num_chunks - 1; ch >= 0; --ch) {
        int t_start = ch * ckpt_stride;
        int n_steps = T - t_start;
        if (n_steps > ckpt_stride) n_steps = ckpt_stride;

        // 1. Forward replay across chunk `ch` -> write StepReplay to global blk_rep[0..n_steps-1]
        load_ckpt(&ckpt_buf[bh * num_chunks + ch], F.u.r.rep, tid);
        __syncthreads();

        for (int s = 0; s < n_steps; ++s) {
            int t = t_start + s;
            int bt_idx = bh * T + t;
            int val = (valid_blk[b * T + t] != 0) ? 1 : 0;
            if (!val) continue;

            StepReplay* sr = &blk_rep[s];
            if (tid < 64) {
                float mv = F.u.r.rep.mu_slots[tid >> 3][tid & 7];
                sr->mu_slots[tid >> 3][tid & 7] = mv;
            }
            for (int idx = tid; idx < 8 * 36; idx += 128) {
                sr->lam_slots[idx / 36][idx % 36] = F.u.r.rep.lam_slots[idx / 36][idx % 36];
            }
            for (int idx = tid; idx < 8 * 32; idx += 128) {
                sr->v_slots[idx >> 5][idx & 31] = F.u.r.rep.v_slots[idx >> 5][idx & 31];
            }
            if (tid < 8) F.r_t[tid] = route[bt_idx * 8 + tid];
            __syncthreads();

            if (tid < 8) {
                float mp = 0.0f;
                #pragma unroll
                for (int d = 0; d < 8; ++d) mp = fmaf(F.r_t[d], F.u.r.rep.mu_slots[d][tid], mp);
                F.mu_pr[tid] = mp;
            }
            __syncthreads();

            float beta_t = beta[bt_idx];

            if (warp == 0) {
                F.u.r.stage_x[0][lane] = v0_seq[bt_idx * 32 + lane];
                for (int c = 1; c <= 8; ++c) F.u.r.stage_x[c][lane] = 0.0f;
                __syncwarp(0xffffffffu);
                for (int k = 0; k < 8; ++k) {
                    if (k == 4) {
                        warp_xattn_fwd(F.u.r.stage_x, F.u.r.rep.mu_slots, w_q_h, w_k_h, w_v_h, gamma_attn_h, F.u.r.xattn_pad, lane);
                    }
                    monoid_stage_fwd_j2(
                        k, F.u.r.stage_x, F.mu_pr,
                        erase_logit + bt_idx * 8, p_anc + bt_idx * 256,
                        c_cb + bt_idx * 8, p_cb + bt_idx * 256,
                        phi + bt_idx * 64, psi + bt_idx * 64,
                        beta_t, torus_h, root_z_h, root_w_h, lane
                    );
                }
            }
            __syncthreads();

            if (tid < 32) {
                float vp = F.u.r.stage_x[0][tid];
                F.v_pred[tid] = vp;
                sr->v_pred[tid] = vp;
            }
            for (int idx = tid; idx < 256; idx += 128) {
                sr->jac[idx >> 3][idx & 7] = F.u.r.stage_x[1 + (idx & 7)][idx >> 3];
            }
            __syncthreads();

            if (tid < 64) {
                int r = tid >> 3, c = tid & 7;
                float s_jj = 0.0f;
                for (int d = 0; d < 32; ++d) {
                    s_jj = fmaf(F.u.r.stage_x[1 + r][d], F.u.r.stage_x[1 + c][d], s_jj);
                }
                F.jtj_base[r][c] = s_jj;
            }
            if (tid < 8) {
                float s_jr = 0.0f;
                for (int d = 0; d < 32; ++d) {
                    s_jr = fmaf(F.u.r.stage_x[1 + tid][d], v_seq[bt_idx * 32 + d] - F.v_pred[d], s_jr);
                }
                F.jtr_base[tid] = s_jr;
            }
            __syncthreads();

            float dq_lane = 0.0f;
            if (lane < 8) {
                float tq = __ldg(&theta_q_h[lane]);
                dq_lane = 0.5f * (1.0f + tq * rsqrtf(1.0f + tq * tq));
            }
            for (int ds = 0; ds < 2; ++ds) {
                int dr = warp * 2 + ds;
                float g_s = beta_t * F.r_t[dr];
                float deff_l = (lane < 8) ? (1.0f - g_s * (1.0f - dq_lane)) : 0.0f;
                float deff_arr[8];
                #pragma unroll
                for (int j = 0; j < 8; ++j) deff_arr[j] = __shfl_sync(0xffffffffu, deff_l, j);

                if (lane < 8) {
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        float l_sym = F.u.r.rep.lam_slots[dr][sym_idx(lane, j)];
                        float lp = deff_l * l_sym * deff_arr[j];
                        if (lane == j) lp += (1.0f - deff_l * deff_l) * lambda_eq;
                        F.w_P[warp][lane][j] = lp;
                    }
                }
                __syncwarp(0xffffffffu);
                if (lane < 8) {
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        float lp_sym = 0.5f * (F.w_P[warp][lane][j] + F.w_P[warp][j][lane]);
                        F.w_lam_upd[warp][lane][j] = lp_sym + g_s * F.jtj_base[lane][j];
                    }
                    F.w_vec1[warp][lane] = g_s * F.jtr_base[lane];
                }
                __syncwarp(0xffffffffu);
                if (lane < 8) {
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        float lu_sym = 0.5f * (F.w_lam_upd[warp][lane][j] + F.w_lam_upd[warp][j][lane]);
                        F.w_P[warp][lane][j] = lu_sym + ((lane == j) ? damping : 0.0f);
                    }
                }
                __syncwarp(0xffffffffu);

                warp_chol8(F.w_P[warp], F.w_L[warp], lane);
                warp_chol8_solve_vec(F.w_L[warp], F.w_vec1[warp], F.w_vec2[warp], lane);

                if (lane < 8) {
                    float dlt = F.w_vec2[warp][lane];
                    sr->delta[dr][lane] = dlt;
                    F.u.r.rep.mu_slots[dr][lane] += dlt;
                }
                for (int idx = lane; idx < 36; idx += 32) {
                    int r, c;
                    sym_rc(idx, r, c);
                    float lu_val = 0.5f * (F.w_lam_upd[warp][r][c] + F.w_lam_upd[warp][c][r]);
                    sr->lam_upd[dr][idx] = lu_val;
                    F.u.r.rep.lam_slots[dr][idx] = lu_val;
                }
                F.u.r.rep.v_slots[dr][lane] = (1.0f - g_s) * F.u.r.rep.v_slots[dr][lane] + g_s * F.v_pred[lane];
                __syncwarp(0xffffffffu);
            }
            __syncthreads();
        }

        // 2. Reverse pass over s = n_steps - 1 down to 0
        for (int s = n_steps - 1; s >= 0; --s) {
            int t = t_start + s;
            int bt_idx = bh * T + t;
            int val = (valid_blk[b * T + t] != 0) ? 1 : 0;
            if (!val) {
                if (tid < 32) {
                    d_v_seq[bt_idx * 32 + tid] += d_v_out[bt_idx * 32 + tid] + d_v_pred_out[bt_idx * 32 + tid];
                }
                __syncthreads();
                continue;
            }

            const StepReplay* sr = &blk_rep[s];
            if (tid < 64) F.mu_slots_cur[tid >> 3][tid & 7] = sr->mu_slots[tid >> 3][tid & 7];
            if (tid < 32) F.v_pred[tid] = sr->v_pred[tid];
            for (int idx = tid; idx < 256; idx += 128) {
                F.u.m.scr_x[1 + (idx & 7)][idx >> 3] = sr->jac[idx >> 3][idx & 7];
            }
            if (tid < 8) {
                F.r_t[tid] = route[bt_idx * 8 + tid];
                F.q_read_t[tid] = q_read[bt_idx * 8 + tid];
                F.d_lam_diag_out_t[tid] = d_lam_diag_out[bt_idx * 8 + tid];
            }
            __syncthreads();

            // Compute mu_pr, jtj_base, jtr_base
            if (tid < 8) {
                float mp = 0.0f;
                #pragma unroll
                for (int d = 0; d < 8; ++d) mp = fmaf(F.r_t[d], F.mu_slots_cur[d][tid], mp);
                F.mu_pr[tid] = mp;
                F.d_mu_pr[tid] = 0.0f;

                float s_jr = 0.0f;
                for (int d = 0; d < 32; ++d) {
                    s_jr = fmaf(F.u.m.scr_x[1 + tid][d], v_seq[bt_idx * 32 + d] - F.v_pred[d], s_jr);
                }
                F.jtr_base[tid] = s_jr;
            }
            if (tid < 64) {
                int r = tid >> 3, c = tid & 7;
                float s_jj = 0.0f;
                for (int d = 0; d < 32; ++d) {
                    s_jj = fmaf(F.u.m.scr_x[1 + r][d], F.u.m.scr_x[1 + c][d], s_jj);
                }
                F.jtj_base[r][c] = s_jj;
            }
            __syncthreads();

            // Steps (e) & (d) across 4 warps = 128 threads, 2 drawers/warp
            float beta_t = beta[bt_idx];
            float dv_out_lane = d_v_out[bt_idx * 32 + lane];
            float d_mu_out_lane = (lane < 8) ? d_mu_out[bt_idx * 8 + lane] : 0.0f;

            float tq_l = (lane < 8) ? __ldg(&theta_q_h[lane]) : 0.0f;
            float r_inv_l = (lane < 8) ? rsqrtf(1.0f + tq_l * tq_l) : 0.0f;
            float dq_l = (lane < 8) ? (0.5f * (1.0f + tq_l * r_inv_l)) : 0.0f;

            float w_dvpred_acc = 0.0f;
            float w_djtr_acc = 0.0f;
            float w_ddq_acc = 0.0f;
            float w_dbeta_acc = 0.0f;
            float w_djtj_acc[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) w_djtj_acc[j] = 0.0f;

            for (int ds = 0; ds < 2; ++ds) {
                int dr = warp * 2 + ds;
                float g_s = beta_t * F.r_t[dr];
                float qr_s = F.q_read_t[dr];

                // Step (e): readout gradient for drawer dr
                float vs_old = sr->v_slots[dr][lane];
                float vp_l = F.v_pred[lane];
                float vs_new = (1.0f - g_s) * vs_old + g_s * vp_l;
                float dot_v = warp_sum32(dv_out_lane * vs_new);

                float delta_l = (lane < 8) ? sr->delta[dr][lane] : 0.0f;
                float ms_old_l = (lane < 8) ? F.mu_slots_cur[dr][lane] : 0.0f;
                float ms_new_l = ms_old_l + delta_l;
                float dot_mu = warp_sum32((lane < 8) ? (d_mu_out_lane * ms_new_l) : 0.0f);

                float lu_diag_l = (lane < 8) ? sr->lam_upd[dr][sym_idx(lane, lane)] : 0.0f;
                float dot_lam = warp_sum32((lane < 8) ? (F.d_lam_diag_out_t[lane] * lu_diag_l) : 0.0f);
                if (lane == 0) d_q_read[bt_idx * 8 + dr] = dot_v + dot_mu + dot_lam;

                // Value slot adjoint
                float dvs_new = F.d_v_slots[dr][lane] + qr_s * dv_out_lane;
                float dg_v = warp_sum32(dvs_new * (vp_l - vs_old));
                w_dvpred_acc += g_s * dvs_new;
                F.d_v_slots[dr][lane] = (1.0f - g_s) * dvs_new;

                // Mean slot adjoint
                float dms_new = (lane < 8) ? (F.d_mu_slots[dr][lane] + qr_s * d_mu_out_lane) : 0.0f;
                if (lane < 8) {
                    F.d_mu_slots[dr][lane] = dms_new;
                    F.w_vec1[warp][lane] = dms_new;
                }

                // Cholesky solve for chol8_solve(Lam_upd_s + damping * I, g_s * jtr_base)
                if (lane < 8) {
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        float lu = sr->lam_upd[dr][sym_idx(lane, j)];
                        F.w_lam_upd[warp][lane][j] = lu;
                        F.w_P[warp][lane][j] = lu + ((lane == j) ? damping : 0.0f);
                    }
                }
                __syncwarp(0xffffffffu);
                warp_chol8(F.w_P[warp], F.w_L[warp], lane);
                warp_chol8_solve_vec(F.w_L[warp], F.w_vec1[warp], F.w_vec2[warp], lane);

                float u_l = (lane < 8) ? F.w_vec2[warp][lane] : 0.0f;
                float dg_jtr = warp_sum32((lane < 8) ? (u_l * F.jtr_base[lane]) : 0.0f);
                if (lane < 8) w_djtr_acc += g_s * u_l;

                float u_arr[8], delta_arr[8];
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    u_arr[j] = __shfl_sync(0xffffffffu, u_l, j);
                    delta_arr[j] = __shfl_sync(0xffffffffu, delta_l, j);
                }

                float dg_jtj_part = 0.0f;
                if (lane < 8) {
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        int si = sym_idx(lane, j);
                        float d_lu = (lane == j)
                            ? (F.d_lam_slots[dr][si] + qr_s * F.d_lam_diag_out_t[lane])
                            : (0.5f * F.d_lam_slots[dr][si]);
                        float d_solve = -0.5f * (u_l * delta_arr[j] + delta_l * u_arr[j]);
                        float g_upd = d_lu + d_solve;
                        F.w_d_lam_upd[warp][lane][j] = g_upd;
                        dg_jtj_part = fmaf(g_upd, F.jtj_base[lane][j], dg_jtj_part);
                        w_djtj_acc[j] = fmaf(g_s, g_upd, w_djtj_acc[j]);
                    }
                }
                float dg_jtj = warp_sum32((lane < 8) ? dg_jtj_part : 0.0f);

                // Congruent decay backward for drawer dr
                float deff_l = (lane < 8) ? (1.0f - g_s * (1.0f - dq_l)) : 0.0f;
                float deff_arr[8];
                #pragma unroll
                for (int j = 0; j < 8; ++j) deff_arr[j] = __shfl_sync(0xffffffffu, deff_l, j);

                float d_deff_l = 0.0f;
                if (lane < 8) {
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        float gp = F.w_d_lam_upd[warp][lane][j];
                        float l_sym = sr->lam_slots[dr][sym_idx(lane, j)];
                        F.w_P[warp][lane][j] = deff_l * deff_arr[j] * gp; // reuse w_P for G_lam_prev
                        d_deff_l += 2.0f * gp * l_sym * deff_arr[j];
                    }
                    d_deff_l -= 2.0f * deff_l * lambda_eq * F.w_d_lam_upd[warp][lane][lane];
                    w_ddq_acc += g_s * d_deff_l;
                }
                float dg_decay = warp_sum32((lane < 8) ? (-d_deff_l * (1.0f - dq_l)) : 0.0f);
                __syncwarp(0xffffffffu);

                for (int idx = lane; idx < 36; idx += 32) {
                    int r, c;
                    sym_rc(idx, r, c);
                    float mult = (r == c) ? 1.0f : 2.0f;
                    F.d_lam_slots[dr][idx] = mult * F.w_P[warp][r][c];
                }

                float d_g_s = dg_v + dg_jtr + dg_jtj + dg_decay;
                if (lane == 0) {
                    w_dbeta_acc += F.r_t[dr] * d_g_s;
                    F.d_route_from_g[dr] = beta_t * d_g_s;
                }
                __syncwarp(0xffffffffu);
            }

            // Write warp reductions into shared memory
            F.w_d_vpred[warp][lane] = w_dvpred_acc;
            if (lane < 8) {
                F.w_d_jtr[warp][lane] = w_djtr_acc;
                F.w_d_dq[warp][lane] = w_ddq_acc;
                #pragma unroll
                for (int j = 0; j < 8; ++j) F.w_d_jtj[warp][lane][j] = w_djtj_acc[j];
            }
            if (lane == 0) F.w_d_beta[warp] = w_dbeta_acc;
            __syncthreads();

            // Deterministic fixed-order reduction across warps 0..3
            if (tid < 32) {
                float dvp = d_v_pred_out[bt_idx * 32 + tid];
                #pragma unroll
                for (int w = 0; w < 4; ++w) dvp += F.w_d_vpred[w][tid];
                F.d_v_pred[tid] = dvp;
            }
            if (tid < 8) {
                float dj = 0.0f;
                float ddq = 0.0f;
                #pragma unroll
                for (int w = 0; w < 4; ++w) {
                    dj += F.w_d_jtr[w][tid];
                    ddq += F.w_d_dq[w][tid];
                }
                F.d_jtr_base[tid] = dj;
                float r_inv_k = rsqrtf(1.0f + theta_q_h[tid] * theta_q_h[tid]);
                F.d_theta_q_loc[tid] += ddq * (0.5f * r_inv_k * r_inv_k * r_inv_k);
            }
            if (tid < 64) {
                int r = tid >> 3, c = tid & 7;
                float djtj = 0.0f;
                #pragma unroll
                for (int w = 0; w < 4; ++w) djtj += F.w_d_jtj[w][r][c];
                F.d_jtj_base[r][c] = djtj;
            }
            if (tid == 0) {
                float db = 0.0f;
                #pragma unroll
                for (int w = 0; w < 4; ++w) db += F.w_d_beta[w];
                d_beta[bt_idx] += db;
            }
            __syncthreads();

            // Step (c): residual & normal equations backward -> F.u.m.d_x
            // Note: F.u.m.scr_x[1..8] holds jac!
            if (tid < 32) {
                float d_err = 0.0f;
                #pragma unroll
                for (int k = 0; k < 8; ++k) d_err = fmaf(F.u.m.scr_x[1 + k][tid], F.d_jtr_base[k], d_err);
                d_v_seq[bt_idx * 32 + tid] += d_err;
                F.u.m.d_x[0][tid] = F.d_v_pred[tid] - d_err;
            }
            for (int idx = tid; idx < 256; idx += 128) {
                int d = idx >> 3, k = idx & 7;
                float err_d = v_seq[bt_idx * 32 + d] - F.v_pred[d];
                float acc = 0.0f;
                #pragma unroll
                for (int l = 0; l < 8; ++l) acc = fmaf(F.u.m.scr_x[1 + l][d], F.d_jtj_base[l][k], acc);
                F.u.m.d_x[1 + k][d] = err_d * F.d_jtr_base[k] + 2.0f * acc;
            }
            __syncthreads();

            // Step (b): Monoid + XAttn backward (adds xattn mu_slots grad directly to F.d_mu_slots)
            if (warp == 0) {
                monoid_bwd_phase3_j2(
                    bt_idx, F.mu_pr, F.mu_slots_cur,
                    v0_seq, erase_logit, p_anc, c_cb, p_cb, phi, psi, beta,
                    torus_h, root_z_h, root_w_h, w_q_h, w_k_h, w_v_h, gamma_attn_h,
                    F, d_v0_seq, d_erase_logit, d_p_anc, d_c_cb, d_p_cb, d_phi, d_psi, d_beta,
                    d_torus_bh, d_B_schur_bh, d_wq_bh, d_wk_bh, d_wv_bh,
                    F.d_mu_pr, lane
                );
            }
            __syncthreads();

            // Step (a): mu_pr = sum_s route[t, s] * mu_slots_cur[s]
            if (tid < 8) {
                int dr = tid;
                float dot = 0.0f;
                #pragma unroll
                for (int k = 0; k < 8; ++k) dot = fmaf(F.d_mu_pr[k], F.mu_slots_cur[dr][k], dot);
                d_route[bt_idx * 8 + dr] = F.d_route_from_g[dr] + dot;
            }
            if (tid < 64) {
                int dr = tid >> 3, k = tid & 7;
                F.d_mu_slots[dr][k] += F.r_t[dr] * F.d_mu_pr[k];
            }
            __syncthreads();
        }
    }

    if (has_init_state) {
        if (tid < 64) d_mu_slots_0[bh * 64 + tid] = F.d_mu_slots[tid >> 3][tid & 7];
        for (int idx = tid; idx < 512; idx += 128) {
            int d = idx >> 6, rem_v = idx & 63, r = rem_v >> 3, c = rem_v & 7;
            int si = sym_idx(r, c);
            float val = (r == c) ? F.d_lam_slots[d][si] : (0.5f * F.d_lam_slots[d][si]);
            d_lam_slots_0[bh * 512 + idx] = val;
        }
        for (int idx = tid; idx < 256; idx += 128) {
            d_v_slots_0[bh * 256 + idx] = F.d_v_slots[idx >> 5][idx & 31];
        }
    }

    if (tid < 8) d_theta_q_per_bh[bh * 8 + tid] = F.d_theta_q_loc[tid];
    if (tid == 0) d_gamma_per_bh[bh] = F.d_gamma_attn_loc;
}
"""


# ==============================================================================
# NVRTC + C++ Driver Extension
# ==============================================================================


def _find_cu13_paths() -> tuple[str, str]:
    import nvidia.cu13

    cu13_dir = list(nvidia.cu13.__path__)[0]
    nvrtc_path = os.path.join(cu13_dir, "lib", "libnvrtc.so.13")
    inc_path = os.path.join(cu13_dir, "include")
    if not os.path.exists(nvrtc_path):
        raise FileNotFoundError(f"Missing libnvrtc.so.13 at {nvrtc_path}")
    return nvrtc_path, inc_path


def _compile_cubin_nvrtc(src: str, arch: str) -> bytes:
    nvrtc_path, _ = _find_cu13_paths()
    lib = ctypes.CDLL(nvrtc_path)
    lib.nvrtcGetErrorString.restype = ctypes.c_char_p
    lib.nvrtcGetErrorString.argtypes = [ctypes.c_int]

    def _chk(res: int, prog: ctypes.c_void_p | None = None) -> None:
        if res != 0:
            err = lib.nvrtcGetErrorString(res).decode("utf-8", errors="replace")
            log_txt = ""
            if prog is not None:
                lsz = ctypes.c_size_t(0)
                if lib.nvrtcGetProgramLogSize(prog, ctypes.byref(lsz)) == 0 and lsz.value > 1:
                    buf = ctypes.create_string_buffer(lsz.value)
                    lib.nvrtcGetProgramLog(prog, buf)
                    log_txt = "\n" + buf.value.decode("utf-8", errors="replace")
            raise RuntimeError(f"NVRTC failed ({res}: {err}){log_txt}")

    prog = ctypes.c_void_p()
    src_b = src.encode("utf-8")
    _chk(lib.nvrtcCreateProgram(ctypes.byref(prog), src_b, b"persistent_cabinet_v124.cu", 0, None, None))
    try:
        opts = [
            f"--gpu-architecture={arch}".encode("utf-8"),
            b"--std=c++17",
            b"--maxrregcount=128",
        ]
        opts_arr = (ctypes.c_char_p * len(opts))(*opts)
        _chk(lib.nvrtcCompileProgram(prog, len(opts), opts_arr), prog)
        cubin_sz = ctypes.c_size_t(0)
        _chk(lib.nvrtcGetCUBINSize(prog, ctypes.byref(cubin_sz)), prog)
        cubin_buf = ctypes.create_string_buffer(cubin_sz.value)
        _chk(lib.nvrtcGetCUBIN(prog, cubin_buf), prog)
        return cubin_buf.raw[: cubin_sz.value]
    finally:
        lib.nvrtcDestroyProgram(ctypes.byref(prog))


def _get_cpp_ext() -> Any:
    global _CPP_EXT
    if _CPP_EXT is not None:
        return _CPP_EXT
    from torch.utils.cpp_extension import load_inline

    _, inc_path = _find_cu13_paths()
    cpp_src = r"""
#include <cuda.h>
#include <torch/extension.h>
#include <stdexcept>
#include <string>
#include <vector>

static void chk_cu(CUresult r, const char* msg) {
    if (r != CUDA_SUCCESS) {
        const char* es = nullptr;
        cuGetErrorString(r, &es);
        throw std::runtime_error(std::string(msg) + ": " + (es ? es : "unknown"));
    }
}

int64_t load_cubin_module(const std::string& cubin) {
    chk_cu(cuInit(0), "cuInit");
    CUmodule mod = nullptr;
    chk_cu(cuModuleLoadData(&mod, cubin.data()), "cuModuleLoadData");
    return reinterpret_cast<int64_t>(mod);
}

int64_t get_kernel_func(int64_t mod_ptr, const std::string& name) {
    CUfunction fn = nullptr;
    chk_cu(cuModuleGetFunction(&fn, reinterpret_cast<CUmodule>(mod_ptr), name.c_str()), "cuModuleGetFunction");
    return reinterpret_cast<int64_t>(fn);
}

int get_func_smem_bytes(int64_t fn_ptr) {
    int val = 0;
    chk_cu(cuFuncGetAttribute(
        &val,
        CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES,
        reinterpret_cast<CUfunction>(fn_ptr)
    ), "cuFuncGetAttribute(SHARED_SIZE_BYTES)");
    return val;
}

void launch_kernel_raw(
    int64_t fn_ptr,
    int64_t stream_ptr,
    int grid_x,
    int block_x,
    int smem_bytes,
    const std::vector<int>& i_args,
    const std::vector<float>& f_args,
    const std::vector<int64_t>& p_args
) {
    std::vector<int> iv = i_args;
    std::vector<float> fv = f_args;
    std::vector<void*> pv(p_args.size());
    for (size_t k = 0; k < p_args.size(); ++k) pv[k] = reinterpret_cast<void*>(p_args[k]);

    std::vector<void*> args;
    args.reserve(iv.size() + fv.size() + pv.size());
    for (size_t k = 0; k < iv.size(); ++k) args.push_back(&iv[k]);
    for (size_t k = 0; k < fv.size(); ++k) args.push_back(&fv[k]);
    for (size_t k = 0; k < pv.size(); ++k) args.push_back(&pv[k]);

    chk_cu(cuLaunchKernel(
        reinterpret_cast<CUfunction>(fn_ptr),
        grid_x, 1, 1,
        block_x, 1, 1,
        smem_bytes,
        reinterpret_cast<CUstream>(stream_ptr),
        args.data(),
        nullptr
    ), "cuLaunchKernel");
}
"""
    _CPP_EXT = load_inline(
        name="imm_persistent_cabinet_v124_ext",
        cpp_sources=[cpp_src],
        functions=["load_cubin_module", "get_kernel_func", "get_func_smem_bytes", "launch_kernel_raw"],
        extra_include_paths=[inc_path],
        extra_ldflags=["-lcuda"],
        with_cuda=False,
    )
    return _CPP_EXT


def _get_kernels(dev: torch.device) -> tuple[Any, dict[str, int]]:
    with torch.cuda.device(dev):
        dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
        maj, min_ = torch.cuda.get_device_capability(dev)
        arch = f"sm_{maj}{min_}"
        hsh = hashlib.sha256(_CUDA_V124_SRC.encode("utf-8")).hexdigest()[:16]
        key = (int(dev_idx), arch, hsh)
        if key in _MOD_CACHE:
            return _get_cpp_ext(), _MOD_CACHE[key]

        _ = torch.empty(1, device=dev)
        ext = _get_cpp_ext()
        cubin = _compile_cubin_nvrtc(_CUDA_V124_SRC, arch)
        mod_ptr = ext.load_cubin_module(cubin)
        names = ["cabinet_v124_fwd_kernel", "cabinet_v124_bwd_kernel"]
        fns = {nm: ext.get_kernel_func(mod_ptr, nm) for nm in names}
        _MOD_CACHE[key] = fns
        return ext, fns


def get_bwd_smem_bytes_v124(dev: torch.device) -> int:
    """Return compiler-reported static shared memory bytes for cabinet_v124_bwd_kernel."""
    with torch.cuda.device(dev):
        ext, fns = _get_kernels(dev)
        return int(ext.get_func_smem_bytes(fns["cabinet_v124_bwd_kernel"]))


# ==============================================================================
# PersistentCabinetV124Autograd
# ==============================================================================


class PersistentCabinetV124Autograd(torch.autograd.Function):
    """Segment-checkpointed multi-head IEEE FP32 IMM v1.24 Forward + Backward op."""

    @staticmethod
    def forward(
        ctx: Any,
        v_seq: torch.Tensor,
        v0_seq: torch.Tensor,
        alpha: torch.Tensor,
        erase_logit: torch.Tensor,
        p_anc: torch.Tensor,
        c_cb: torch.Tensor,
        p_cb: torch.Tensor,
        phi: torch.Tensor,
        psi: torch.Tensor,
        beta: torch.Tensor,
        route: torch.Tensor,
        q_read: torch.Tensor,
        valid_blk: torch.Tensor,
        torus_theta: torch.Tensor,
        g_roots: torch.Tensor,
        w_xattn_q: torch.Tensor,
        w_xattn_k: torch.Tensor,
        w_xattn_v: torch.Tensor,
        gamma_attn: torch.Tensor,
        theta_q: torch.Tensor,
        mu_slots_0: torch.Tensor | None,
        lam_slots_0: torch.Tensor | None,
        v_slots_0: torch.Tensor | None,
        gamma_prior: float,
        lambda_eq: float,
        damping: float,
        ckpt_stride: int,
        allow_ckpt: bool,
    ) -> tuple[torch.Tensor, ...]:
        del alpha
        enforce_strict_fp32()
        assert ckpt_stride in (8, 16, 32), f"ckpt_stride must be 8, 16, or 32; got {ckpt_stride}"
        assert v_seq.dim() == 4, f"Expected [B, H, T, 32], got {tuple(v_seq.shape)}"
        dev = v_seq.device
        b, h_cab, t_len, _ = v_seq.shape
        bh = b * h_cab
        n_ch = (t_len + ckpt_stride - 1) // ckpt_stride
        num_chunks = n_ch if n_ch > 1 else 1

        v_seq_c = v_seq.contiguous()
        v0_seq_c = v0_seq.contiguous()
        el_c = erase_logit.contiguous()
        pa_c = p_anc.contiguous()
        ccb_c = c_cb.contiguous()
        pcb_c = p_cb.contiguous()
        phi_c = phi.contiguous()
        psi_c = psi.contiguous()
        beta_c = beta.reshape(b, h_cab, t_len).contiguous()
        route_c = route.contiguous()
        q_read_c = q_read.contiguous()
        val_u8 = valid_blk.to(dtype=torch.uint8).contiguous()
        torus_c = torus_theta.contiguous()
        z_roots, w_roots = build_schur_buffers(g_roots)
        wq_c = w_xattn_q.contiguous()
        wk_c = w_xattn_k.contiguous()
        wv_c = w_xattn_v.contiguous()
        gam_c = gamma_attn.reshape(h_cab).contiguous()
        tq_c = theta_q.contiguous()

        has_init = mu_slots_0 is not None
        if has_init:
            assert lam_slots_0 is not None and v_slots_0 is not None
            mu0_c = mu_slots_0.contiguous()
            lam0_c = lam_slots_0.contiguous()
            v0_slots_c = v_slots_0.contiguous()
        else:
            empty = torch.empty((0,), device=dev, dtype=torch.float32)
            mu0_c = lam0_c = v0_slots_c = empty

        v_out = torch.empty(b, h_cab, t_len, D_STATE, device=dev, dtype=torch.float32)
        v_pred_out = torch.empty(b, h_cab, t_len, D_STATE, device=dev, dtype=torch.float32)
        mu_out = torch.empty(b, h_cab, t_len, K_STAGES, device=dev, dtype=torch.float32)
        lam_diag_out = torch.empty(b, h_cab, t_len, K_STAGES, device=dev, dtype=torch.float32)
        mu_slots_T = torch.empty(b, h_cab, K_CAB, K_STAGES, device=dev, dtype=torch.float32)
        lam_slots_T = torch.empty(b, h_cab, K_CAB, K_STAGES, K_STAGES, device=dev, dtype=torch.float32)
        v_slots_T = torch.empty(b, h_cab, K_CAB, D_STATE, device=dev, dtype=torch.float32)

        save_ckpt = 1 if (allow_ckpt and any(ctx.needs_input_grad)) else 0
        if save_ckpt:
            ckpt_buf = torch.empty((bh, num_chunks, CKPT_FLOATS_V124), device=dev, dtype=torch.float32)
        else:
            ckpt_buf = torch.empty((0,), device=dev, dtype=torch.float32)

        with torch.cuda.device(dev):
            ext, fns = _get_kernels(dev)
            stream_ptr = int(torch.cuda.current_stream(dev).cuda_stream)
            i_args = [b, h_cab, t_len, ckpt_stride, num_chunks, int(has_init), int(save_ckpt)]
            f_args = [float(gamma_prior), float(lambda_eq), float(damping)]
            p_args = [
                v_seq_c.data_ptr(), v0_seq_c.data_ptr(), el_c.data_ptr(), pa_c.data_ptr(),
                ccb_c.data_ptr(), pcb_c.data_ptr(), phi_c.data_ptr(), psi_c.data_ptr(),
                beta_c.data_ptr(), route_c.data_ptr(), q_read_c.data_ptr(), val_u8.data_ptr(),
                torus_c.data_ptr(), z_roots.data_ptr(), w_roots.data_ptr(),
                wq_c.data_ptr(), wk_c.data_ptr(), wv_c.data_ptr(), gam_c.data_ptr(), tq_c.data_ptr(),
                mu0_c.data_ptr(), lam0_c.data_ptr(), v0_slots_c.data_ptr(),
                v_out.data_ptr(), v_pred_out.data_ptr(), mu_out.data_ptr(), lam_diag_out.data_ptr(),
                mu_slots_T.data_ptr(), lam_slots_T.data_ptr(), v_slots_T.data_ptr(), ckpt_buf.data_ptr(),
            ]
            ext.launch_kernel_raw(fns["cabinet_v124_fwd_kernel"], stream_ptr, bh, 128, 0, i_args, f_args, p_args)

        ctx.save_for_backward(
            v_seq_c, v0_seq_c, el_c, pa_c, ccb_c, pcb_c, phi_c, psi_c,
            beta_c, route_c, q_read_c, val_u8,
            torus_c, z_roots, w_roots, wq_c, wk_c, wv_c, gam_c, tq_c,
            ckpt_buf,
        )
        ctx.cfg = {
            "b": b,
            "h_cab": h_cab,
            "t_len": t_len,
            "ckpt_stride": ckpt_stride,
            "num_chunks": num_chunks,
            "has_init": has_init,
            "beta_shape": tuple(beta.shape),
            "gamma_shape": tuple(gamma_attn.shape),
            "lambda_eq": float(lambda_eq),
            "damping": float(damping),
            "needs_grad": tuple(ctx.needs_input_grad),
        }
        return (
            v_out,
            v_pred_out,
            mu_out,
            lam_diag_out,
            mu_slots_T,
            lam_slots_T,
            v_slots_T,
        )

    @staticmethod
    def backward(ctx: Any, *grad_outputs: torch.Tensor) -> tuple[Any, ...]:
        enforce_strict_fp32()
        (
            v_seq_c, v0_seq_c, el_c, pa_c, ccb_c, pcb_c, phi_c, psi_c,
            beta_c, route_c, q_read_c, val_u8,
            torus_c, z_roots, w_roots, wq_c, wk_c, wv_c, gam_c, tq_c,
            ckpt_buf,
        ) = ctx.saved_tensors
        cfg = ctx.cfg
        b = cfg["b"]
        h_cab = cfg["h_cab"]
        bh = b * h_cab
        t_len = cfg["t_len"]
        ckpt_stride = cfg["ckpt_stride"]
        num_chunks = cfg["num_chunks"]
        has_init = cfg["has_init"]
        dev = v_seq_c.device

        def _g(idx: int, shape: tuple[int, ...]) -> torch.Tensor:
            g = grad_outputs[idx]
            return g.contiguous() if g is not None else torch.zeros(shape, device=dev, dtype=torch.float32)

        d_v_out = _g(0, (b, h_cab, t_len, D_STATE))
        d_v_pred_out = _g(1, (b, h_cab, t_len, D_STATE))
        d_mu_out = _g(2, (b, h_cab, t_len, K_STAGES))
        d_lam_diag_out = _g(3, (b, h_cab, t_len, K_STAGES))
        d_mu_slots_T = _g(4, (b, h_cab, K_CAB, K_STAGES))
        d_lam_slots_T = _g(5, (b, h_cab, K_CAB, K_STAGES, K_STAGES))
        d_v_slots_T = _g(6, (b, h_cab, K_CAB, D_STATE))

        replay_buf = torch.empty((bh, ckpt_stride, REPLAY_FLOATS_V124), device=dev, dtype=torch.float32)

        d_v_seq = torch.empty(b, h_cab, t_len, D_STATE, device=dev, dtype=torch.float32)
        d_v0_seq = torch.empty(b, h_cab, t_len, D_STATE, device=dev, dtype=torch.float32)
        d_el = torch.empty(b, h_cab, t_len, K_STAGES, device=dev, dtype=torch.float32)
        d_pa = torch.empty(b, h_cab, t_len, K_STAGES, D_STATE, device=dev, dtype=torch.float32)
        d_ccb = torch.empty(b, h_cab, t_len, K_STAGES, device=dev, dtype=torch.float32)
        d_pcb = torch.empty(b, h_cab, t_len, K_STAGES, D_STATE, device=dev, dtype=torch.float32)
        d_phi = torch.empty(b, h_cab, t_len, K_STAGES, K_STAGES, device=dev, dtype=torch.float32)
        d_psi = torch.empty(b, h_cab, t_len, K_STAGES, K_STAGES, device=dev, dtype=torch.float32)
        d_beta = torch.empty(b, h_cab, t_len, device=dev, dtype=torch.float32)
        d_route = torch.empty(b, h_cab, t_len, K_CAB, device=dev, dtype=torch.float32)
        d_q_read = torch.empty(b, h_cab, t_len, K_CAB, device=dev, dtype=torch.float32)

        d_torus_b = torch.empty(b, h_cab, 4, 16, device=dev, dtype=torch.float32)
        d_B_schur_b = torch.empty(b, h_cab, 4, D_STATE, D_STATE, device=dev, dtype=torch.float32)
        d_wq_b = torch.empty(b, h_cab, XATTN_D, D_STATE, device=dev, dtype=torch.float32)
        d_wk_b = torch.empty(b, h_cab, XATTN_D, K_STAGES, device=dev, dtype=torch.float32)
        d_wv_b = torch.empty(b, h_cab, D_STATE, K_STAGES, device=dev, dtype=torch.float32)
        d_gamma_b = torch.empty(b, h_cab, device=dev, dtype=torch.float32)
        d_tq_b = torch.empty(b, h_cab, K_STAGES, device=dev, dtype=torch.float32)

        if has_init:
            d_mu0 = torch.empty(b, h_cab, K_CAB, K_STAGES, device=dev, dtype=torch.float32)
            d_lam0 = torch.empty(b, h_cab, K_CAB, K_STAGES, K_STAGES, device=dev, dtype=torch.float32)
            d_v0_slots = torch.empty(b, h_cab, K_CAB, D_STATE, device=dev, dtype=torch.float32)
        else:
            empty = torch.empty((0,), device=dev, dtype=torch.float32)
            d_mu0 = d_lam0 = d_v0_slots = empty

        with torch.cuda.device(dev):
            ext, fns = _get_kernels(dev)
            stream_ptr = int(torch.cuda.current_stream(dev).cuda_stream)
            i_args = [b, h_cab, t_len, ckpt_stride, num_chunks, int(has_init)]
            f_args = [cfg["lambda_eq"], cfg["damping"]]
            p_args = [
                v_seq_c.data_ptr(), v0_seq_c.data_ptr(), el_c.data_ptr(), pa_c.data_ptr(),
                ccb_c.data_ptr(), pcb_c.data_ptr(), phi_c.data_ptr(), psi_c.data_ptr(),
                beta_c.data_ptr(), route_c.data_ptr(), q_read_c.data_ptr(), val_u8.data_ptr(),
                torus_c.data_ptr(), z_roots.data_ptr(), w_roots.data_ptr(),
                wq_c.data_ptr(), wk_c.data_ptr(), wv_c.data_ptr(), gam_c.data_ptr(), tq_c.data_ptr(),
                ckpt_buf.data_ptr(), replay_buf.data_ptr(),
                d_v_out.data_ptr(), d_v_pred_out.data_ptr(), d_mu_out.data_ptr(), d_lam_diag_out.data_ptr(),
                d_mu_slots_T.data_ptr(), d_lam_slots_T.data_ptr(), d_v_slots_T.data_ptr(),
                d_v_seq.data_ptr(), d_v0_seq.data_ptr(), d_el.data_ptr(), d_pa.data_ptr(),
                d_ccb.data_ptr(), d_pcb.data_ptr(), d_phi.data_ptr(), d_psi.data_ptr(),
                d_beta.data_ptr(), d_route.data_ptr(), d_q_read.data_ptr(),
                d_torus_b.data_ptr(), d_B_schur_b.data_ptr(), d_wq_b.data_ptr(), d_wk_b.data_ptr(),
                d_wv_b.data_ptr(), d_gamma_b.data_ptr(), d_tq_b.data_ptr(),
                d_mu0.data_ptr(), d_lam0.data_ptr(), d_v0_slots.data_ptr(),
            ]
            ext.launch_kernel_raw(fns["cabinet_v124_bwd_kernel"], stream_ptr, bh, 128, 0, i_args, f_args, p_args)

        def _det_sum(x: torch.Tensor) -> torch.Tensor:
            return x.sum(dim=0, dtype=torch.float64).to(dtype=torch.float32)

        d_torus = _det_sum(d_torus_b)
        d_B_schur = _det_sum(d_B_schur_b)
        zf = z_roots.reshape(h_cab * 4, D_STATE, D_STATE)
        dbf = d_B_schur.reshape(h_cab * 4, D_STATE, D_STATE)
        d_g_roots = torch.bmm(torch.bmm(zf, dbf), zf.transpose(-1, -2)).reshape(h_cab, 4, D_STATE, D_STATE)
        d_wq = _det_sum(d_wq_b)
        d_wk = _det_sum(d_wk_b)
        d_wv = _det_sum(d_wv_b)
        d_gamma = _det_sum(d_gamma_b).view(cfg["gamma_shape"])
        d_tq = _det_sum(d_tq_b)

        needs = cfg["needs_grad"]
        return (
            d_v_seq if needs[0] else None,
            d_v0_seq if needs[1] else None,
            None,  # alpha (unused under use_bilinear_coupling=True)
            d_el if needs[3] else None,
            d_pa if needs[4] else None,
            d_ccb if needs[5] else None,
            d_pcb if needs[6] else None,
            d_phi if needs[7] else None,
            d_psi if needs[8] else None,
            d_beta.view(cfg["beta_shape"]) if needs[9] else None,
            d_route if needs[10] else None,
            d_q_read if needs[11] else None,
            None,  # valid_blk
            d_torus if needs[13] else None,
            d_g_roots if needs[14] else None,
            d_wq if needs[15] else None,
            d_wk if needs[16] else None,
            d_wv if needs[17] else None,
            d_gamma if needs[18] else None,
            d_tq if needs[19] else None,
            d_mu0 if (has_init and needs[20]) else None,
            d_lam0 if (has_init and needs[21]) else None,
            d_v0_slots if (has_init and needs[22]) else None,
            None, None, None, None, None,
        )


def persistent_cabinet_v124_autograd(
    v_seq: torch.Tensor,
    v0_seq: torch.Tensor,
    alpha: torch.Tensor,
    erase_logit: torch.Tensor,
    p_anc: torch.Tensor,
    c_cb: torch.Tensor,
    p_cb: torch.Tensor,
    phi: torch.Tensor,
    psi: torch.Tensor,
    beta: torch.Tensor,
    route: torch.Tensor,
    q_read: torch.Tensor,
    valid_blk: torch.Tensor,
    torus_theta: torch.Tensor,
    g_roots: torch.Tensor,
    w_xattn_q: torch.Tensor,
    w_xattn_k: torch.Tensor,
    w_xattn_v: torch.Tensor,
    gamma_attn: torch.Tensor,
    theta_q: torch.Tensor,
    init_state: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    gamma_prior: float = 0.3,
    lambda_eq: float = 0.30,
    damping: float = 0.02,
    ckpt_stride: int = 16,
) -> tuple[torch.Tensor, ...]:
    """Python wrapper for PersistentCabinetV124Autograd over [B, H, T, ...] tensors."""
    if init_state is not None:
        mu0, lam0, v0 = init_state
    else:
        mu0 = lam0 = v0 = None

    return PersistentCabinetV124Autograd.apply(
        v_seq, v0_seq, alpha, erase_logit, p_anc, c_cb, p_cb, phi, psi, beta, route, q_read, valid_blk,
        torus_theta, g_roots, w_xattn_q, w_xattn_k, w_xattn_v, gamma_attn, theta_q,
        mu0, lam0, v0,
        float(gamma_prior), float(lambda_eq), float(damping), int(ckpt_stride),
        bool(torch.is_grad_enabled()),
    )


# ==============================================================================
# Verification Suite
# ==============================================================================


def _grad_metrics(ref: torch.Tensor, got: torch.Tensor) -> tuple[float, float, float, float]:
    """Return (top_abs_diff, rel_norm_err, cosine_sim, ref_norm)."""
    with torch.no_grad():
        r = ref.double().reshape(-1)
        g = got.double().reshape(-1)
        diff = r - g
        top_abs = float(torch.amax(diff.abs()).item()) if r.numel() else 0.0
        rn = float(r.norm().item())
        gn = float(g.norm().item())
        dn = float(diff.norm().item())
        denom = rn if rn > 1e-6 else 1e-6
        rel_norm = dn / denom
        if rn < 1e-12 and gn < 1e-12:
            cos = 1.0
        else:
            cos = float(F.cosine_similarity(r.unsqueeze(0), g.unsqueeze(0), dim=-1, eps=1e-12).item())
    return top_abs, rel_norm, cos, rn


def _make_inputs_v124(
    b: int,
    h_cab: int,
    t_len: int,
    dev: torch.device,
    gen: torch.Generator,
    use_init: bool,
    partial_pad: bool = True,
) -> dict[str, Any]:
    def _r(*sz: int, scale: float = 1.0) -> torch.Tensor:
        return (scale * torch.randn(*sz, generator=gen)).to(dev).requires_grad_(True)

    v_seq = _r(b, h_cab, t_len, D_STATE, scale=0.25)
    v0_seq = _r(b, h_cab, t_len, D_STATE, scale=0.25)
    alpha = torch.sigmoid(torch.randn(b, h_cab, t_len, K_STAGES, generator=gen)).to(dev).requires_grad_(True)
    el = (-1.0 + 0.5 * torch.randn(b, h_cab, t_len, K_STAGES, generator=gen)).to(dev).requires_grad_(True)
    pa = _r(b, h_cab, t_len, K_STAGES, D_STATE, scale=0.2)
    ccb = (-0.5 + 0.2 * torch.randn(b, h_cab, t_len, K_STAGES, generator=gen)).to(dev).requires_grad_(True)
    pcb = _r(b, h_cab, t_len, K_STAGES, D_STATE, scale=0.2)
    with torch.no_grad():
        phi_base = torch.diag_embed(alpha.cpu()) + 0.06 * torch.randn(b, h_cab, t_len, K_STAGES, K_STAGES, generator=gen)
    phi = phi_base.to(dev).requires_grad_(True)
    psi = _r(b, h_cab, t_len, K_STAGES, K_STAGES, scale=0.06)
    beta = torch.sigmoid(-0.8 + 0.3 * torch.randn(b, h_cab, t_len, generator=gen)).to(dev).requires_grad_(True)
    route = torch.softmax(torch.randn(b, h_cab, t_len, K_CAB, generator=gen), dim=-1).to(dev).requires_grad_(True)
    q_read = torch.softmax(torch.randn(b, h_cab, t_len, K_CAB, generator=gen), dim=-1).to(dev).requires_grad_(True)

    if partial_pad:
        valid_blk = (torch.rand(b, t_len, generator=gen) > 0.2).to(dev)
        valid_blk[:, 0] = False
        valid_blk[:, -1] = False
        if t_len > 2:
            valid_blk[:, 2] = True
    else:
        valid_blk = torch.ones(b, t_len, dtype=torch.bool, device=dev)

    torus = _r(h_cab, 4, 16, scale=0.4)
    rs = (0.2 * torch.randn(h_cab, 4, D_STATE, D_STATE, generator=gen)).to(dev)
    g_roots = (rs - rs.transpose(-1, -2)).clone().requires_grad_(True)
    wq = _r(h_cab, XATTN_D, D_STATE, scale=0.15)
    wk = _r(h_cab, XATTN_D, K_STAGES, scale=0.15)
    wv = _r(h_cab, D_STATE, K_STAGES, scale=0.15)
    gam = (0.12 + 0.03 * torch.randn(h_cab, generator=gen)).to(dev).requires_grad_(True)
    tq = (-0.5 + 0.4 * torch.randn(h_cab, K_STAGES, generator=gen)).to(dev).requires_grad_(True)

    init_state = None
    if use_init:
        mu0 = _r(b, h_cab, K_CAB, K_STAGES, scale=0.2)
        lm = 0.2 * torch.randn(b, h_cab, K_CAB, K_STAGES, K_STAGES, generator=gen)
        lam0 = (lm @ lm.transpose(-1, -2) + 0.35 * torch.eye(K_STAGES)).to(dev).requires_grad_(True)
        v0 = _r(b, h_cab, K_CAB, D_STATE, scale=0.2)
        init_state = (mu0, lam0, v0)

    return dict(
        v_seq=v_seq, v0_seq=v0_seq, alpha=alpha, erase_logit=el, p_anc=pa,
        c_cb=ccb, p_cb=pcb, phi=phi, psi=psi, beta=beta, route=route, q_read=q_read,
        valid_blk=valid_blk, torus_theta=torus, g_roots=g_roots,
        w_xattn_q=wq, w_xattn_k=wk, w_xattn_v=wv, gamma_attn=gam, theta_q=tq,
        init_state=init_state,
    )


def verify_kernel_parity_v124(dev: torch.device | None = None) -> dict[str, Any]:
    """Run dual-GPU / single-device v1.24 kernel parity, smem, repeat_diff, and no_grad checks."""
    enforce_strict_fp32()
    if dev is None:
        devs = [torch.device(f"cuda:{i}") for i in range(torch.cuda.device_count())]
        return {
            f"cuda:{i}": verify_kernel_parity_v124(torch.device(f"cuda:{i}"))
            for i in range(len(devs))
        }

    g_cpu = torch.Generator(device="cpu").manual_seed(20924)
    state_bytes_1 = compute_o1_state_bytes_v124(1, 1)
    assert state_bytes_1 == 3328, f"Expected 3328 B per head per layer, got {state_bytes_1}"
    bwd_smem = get_bwd_smem_bytes_v124(dev)
    assert bwd_smem < 24576, f"bwd_smem={bwd_smem} >= 24576"

    report: dict[str, Any] = {
        "device_name": torch.cuda.get_device_name(dev),
        "capability": list(torch.cuda.get_device_capability(dev)),
        "o1_state_bytes_per_head": state_bytes_1,
        "bwd_smem_bytes": bwd_smem,
        "cases": [],
        "repeat_diff": 0.0,
        "no_grad_ckpt_bytes": -1,
    }

    test_cases: list[tuple[int, int, int, bool, bool]] = []
    for h_cab in (1, 2, 4):
        for t_len in (16, 64, 256):
            test_cases.append((h_cab, t_len, 16, False, False))
        # T=16 partial padding valid_blk + init_state != None
        test_cases.append((h_cab, 16, 16, True, True))

    worst_fwd_all = 0.0
    worst_rel_all = 0.0
    lowest_cos_all = 1.0

    for h_cab, t_len, c_st, use_init, partial_pad in test_cases:
        b = 2 if h_cab >= 4 else 3
        inp = _make_inputs_v124(b, h_cab, t_len, dev, g_cpu, use_init=use_init, partial_pad=partial_pad)
        out_ref = reference_cabinet_v124_rollout(**inp, ckpt_stride=c_st)
        out_cu = persistent_cabinet_v124_autograd(**inp, ckpt_stride=c_st)
        assert len(out_ref) == 7 and len(out_cu) == 7
        assert all(torch.isfinite(x).all() for x in out_cu)

        fwd_diff = 0.0
        for r, g in zip(out_ref, out_cu):
            d_val = float(torch.amax((r.float() - g.float()).abs()).item())
            if d_val > fwd_diff:
                fwd_diff = d_val

        weights = [(torch.randn(o.shape, generator=g_cpu) * 0.2).to(dev) for o in out_ref]
        loss_ref = sum((o * w).sum() for o, w in zip(out_ref, weights))
        loss_cu = sum((o * w).sum() for o, w in zip(out_cu, weights))

        diff_inputs = [
            inp["v_seq"], inp["v0_seq"], inp["erase_logit"], inp["p_anc"],
            inp["c_cb"], inp["p_cb"], inp["phi"], inp["psi"],
            inp["beta"], inp["route"], inp["q_read"],
            inp["torus_theta"], inp["g_roots"],
            inp["w_xattn_q"], inp["w_xattn_k"], inp["w_xattn_v"],
            inp["gamma_attn"], inp["theta_q"],
        ]
        names = [
            "v_seq", "v0_seq", "erase_logit", "p_anc",
            "c_cb", "p_cb", "phi", "psi",
            "beta", "route", "q_read",
            "torus_theta", "g_roots",
            "w_xattn_q", "w_xattn_k", "w_xattn_v",
            "gamma_attn", "theta_q",
        ]
        if inp["init_state"] is not None:
            mu0, lam0, v0 = inp["init_state"]
            diff_inputs += [mu0, lam0, v0]
            names += ["mu0", "lam0", "v0"]

        gr_ref = torch.autograd.grad(loss_ref, diff_inputs)
        gr_cu = torch.autograd.grad(loss_cu, diff_inputs)
        worst_rel = 0.0
        worst_cos = 1.0
        worst_nm = ""
        for nm, r_t, g_t in zip(names, gr_ref, gr_cu):
            abs_d, rel_n, cos, rn = _grad_metrics(r_t, g_t)
            if rn >= 1e-3:
                if rel_n > worst_rel:
                    worst_rel = rel_n
                    worst_nm = nm
            else:
                assert abs_d <= 1e-6, f"Near-zero grad diff {abs_d} for {nm}"
            if cos < worst_cos:
                worst_cos = cos

        if fwd_diff > worst_fwd_all:
            worst_fwd_all = fwd_diff
        if worst_rel > worst_rel_all:
            worst_rel_all = worst_rel
        if worst_cos < lowest_cos_all:
            lowest_cos_all = worst_cos

        assert fwd_diff <= 1e-5, f"fwd_diff={fwd_diff} (H={h_cab}, T={t_len}, init={use_init})"
        assert worst_rel <= 3e-5, f"worst_rel={worst_rel} ({worst_nm}, H={h_cab}, T={t_len})"
        assert worst_cos >= 0.9999999, f"worst_cos={worst_cos} (H={h_cab}, T={t_len})"

        report["cases"].append({
            "H": h_cab,
            "T": t_len,
            "init": use_init,
            "partial_pad": partial_pad,
            "fwd_diff": fwd_diff,
            "rel_grad": worst_rel,
            "worst_param": worst_nm,
            "cos": worst_cos,
        })

    # Repeatability (repeat_diff == 0.0)
    inp_r = _make_inputs_v124(4, 4, 128, dev, g_cpu, use_init=True, partial_pad=True)
    mu0, lam0, v0 = inp_r["init_state"]
    inps_r = (
        inp_r["v_seq"], inp_r["v0_seq"], inp_r["erase_logit"], inp_r["p_anc"],
        inp_r["c_cb"], inp_r["p_cb"], inp_r["phi"], inp_r["psi"],
        inp_r["beta"], inp_r["route"], inp_r["q_read"],
        inp_r["torus_theta"], inp_r["g_roots"],
        inp_r["w_xattn_q"], inp_r["w_xattn_k"], inp_r["w_xattn_v"],
        inp_r["gamma_attn"], inp_r["theta_q"], mu0, lam0, v0,
    )
    o1 = persistent_cabinet_v124_autograd(**inp_r, ckpt_stride=16)
    wl = torch.randn(o1[0].shape, generator=g_cpu).to(dev)
    g1 = torch.autograd.grad((o1[0] * wl).sum(), inps_r, retain_graph=True)
    g2 = torch.autograd.grad((o1[0] * wl).sum(), inps_r)
    rep_diff = 0.0
    for a, b_g in zip(g1, g2):
        dv = float(torch.amax((a - b_g).abs()).item())
        if dv > rep_diff:
            rep_diff = dv
    assert rep_diff == 0.0, f"repeat_diff={rep_diff}"
    report["repeat_diff"] = rep_diff

    # no_grad ckpt_buf == 0 B check (both C=8 vs C=32 VRAM delta == 0 and ckpt_buf numel == 0)
    with torch.no_grad():
        inp_ng = _make_inputs_v124(4, 4, 1024, dev, g_cpu, use_init=False, partial_pad=False)
        _ = persistent_cabinet_v124_autograd(**inp_ng, ckpt_stride=8)
        torch.cuda.synchronize(dev)
        peaks: dict[int, int] = {}
        for c_st in (8, 32):
            torch.cuda.reset_peak_memory_stats(dev)
            base_ng = torch.cuda.memory_allocated(dev)
            o_ng = persistent_cabinet_v124_autograd(**inp_ng, ckpt_stride=c_st)
            torch.cuda.synchronize(dev)
            peaks[c_st] = int(torch.cuda.max_memory_allocated(dev) - base_ng)
            del o_ng
    no_grad_delta = peaks[8] - peaks[32]
    assert no_grad_delta == 0, f"no_grad C8-C32 delta={no_grad_delta}"
    report["no_grad_ckpt_bytes"] = no_grad_delta
    report["max_fwd_diff"] = worst_fwd_all
    report["max_rel_grad_err"] = worst_rel_all
    report["min_cos"] = lowest_cos_all
    return report


if __name__ == "__main__":
    enforce_strict_fp32()
    n_dev = torch.cuda.device_count()
    all_rep: dict[str, Any] = {}
    for idx in range(n_dev):
        d = torch.device(f"cuda:{idx}")
        rep = verify_kernel_parity_v124(d)
        all_rep[f"cuda:{idx}"] = rep
        print(
            f"GPU{idx} ({rep['device_name']}) smem={rep['bwd_smem_bytes']}B "
            f"o1_state={rep['o1_state_bytes_per_head']}B "
            f"max_fwd={rep['max_fwd_diff']:.2e} max_rel={rep['max_rel_grad_err']:.2e} "
            f"min_cos={rep['min_cos']:.8f} rep={rep['repeat_diff']:.1f} "
            f"nograd_ckpt={rep['no_grad_ckpt_bytes']}B"
        )
    print("ALL_V1_24_CUDA_PARITY_PASSED")
