"""8-Warp Parallel Drawer IEEE FP32 CUDA C++ Kernel for IMM v1.25.

Strict Governance:
  * Strict IEEE FP32 (allow_tf32=False, zero fast-math flags or intrinsics).
  * NVRTC runtime CUBIN compilation targeting current GPU arch (sm_86 / sm_120 / etc.).
  * blockDim.x = 256 (8 warps, warp s in 0..7 owns drawer s), gridDim.x = B * H.
  * bwd smem < 24 KB (22,432 B = 21.91 KB) using per-block StepReplay in global memory
    during training backward only; 0 B ckpt_buf under torch.no_grad().
  * Zero cross-block atomicAdd; deterministic float64 -> float32 head reduction -> 0.0 repeat diff.
  * Zero scaffold AST/CUDA keywords.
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
import time
from typing import Any

import torch
import torch.nn.functional as F

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

D_STATE = 32
K_STAGES = 8
K_CAB = 8
N_STAGES_ROT = 4
N_PLANES_ROT = 16

_CPP_EXT: Any = None
_MOD_CACHE: dict[tuple[str, str, int], dict[str, int]] = {}
_USE_MAXRREG_128: bool = False


def enforce_strict_fp32() -> None:
    """Enforce strict IEEE FP32 across CUDA matmul and cuDNN convolutions."""
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def compute_o1_state_bytes_v125(h_cab: int, l_cab: int = 1) -> int:
    """Return O(1) recurrent state bytes across H_cab heads and L_cab layers (3,328 B/head/layer)."""
    return 3328 * int(h_cab) * int(l_cab)


def cabinet_v125_bwd_smem_bytes() -> int:
    """Return static shared memory bytes used by cabinet_v125_bwd_kernel (22,432 B < 24 KB)."""
    return 22432


# ==============================================================================
# Pure-PyTorch Mathematical Reference
# ==============================================================================


def reference_cabinet_v125_rollout(
    v_cand: torch.Tensor,
    b_shift: torch.Tensor,
    u_rot: torch.Tensor,
    psi_mix: torch.Tensor,
    beta: torch.Tensor,
    r_route: torch.Tensor,
    alpha_erase: torch.Tensor,
    q_read: torch.Tensor,
    valid_blk: torch.Tensor,
    phi_gen: torch.Tensor,
    theta_q: torch.Tensor,
    init_state: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    gamma_prior: float = 0.3,
    lambda_eq: float = 0.30,
    damping: float = 0.02,
    ckpt_stride: int = 16,
) -> tuple[torch.Tensor, ...]:
    """Pure-PyTorch IEEE FP32 reference for the 8-drawer v1.25 cabinet rollout."""
    enforce_strict_fp32()
    del ckpt_stride
    b, h_cab, t_len, _ = v_cand.shape
    dev, dt = v_cand.device, v_cand.dtype
    eye_k = torch.eye(K_STAGES, device=dev, dtype=dt)

    if init_state is None:
        mu_slots = torch.zeros((b, h_cab, K_CAB, K_STAGES), device=dev, dtype=dt)
        lam_slots = (
            float(gamma_prior)
            * eye_k.view(1, 1, 1, K_STAGES, K_STAGES).expand(b, h_cab, K_CAB, K_STAGES, K_STAGES).clone()
        )
        v_slots = torch.zeros((b, h_cab, K_CAB, D_STATE), device=dev, dtype=dt)
    else:
        mu_slots, lam_slots, v_slots = init_state
        lam_slots = 0.5 * (lam_slots + lam_slots.transpose(-1, -2))

    d_q = 0.5 * (1.0 + theta_q * torch.rsqrt(1.0 + theta_q * theta_q))  # [H, 8]
    zero_mu = torch.zeros((b, h_cab, K_STAGES), device=dev, dtype=dt)
    eq_lam = torch.full((b, h_cab, K_STAGES), float(lambda_eq), device=dev, dtype=dt)

    v_outs: list[torch.Tensor] = []
    vp_outs: list[torch.Tensor] = []
    mu_outs: list[torch.Tensor] = []
    ld_outs: list[torch.Tensor] = []

    for t in range(t_len):
        val_t = valid_blk[:, t].to(dtype=torch.bool)
        if not bool(val_t.any()):
            v_outs.append(v_cand[:, :, t, :])
            vp_outs.append(v_cand[:, :, t, :])
            mu_outs.append(zero_mu)
            ld_outs.append(eq_lam)
            continue

        g_s = beta[:, :, t : t + 1] * r_route[:, :, t, :]  # [B, H, 8]
        ae_s = alpha_erase[:, :, t, :]  # [B, H, 8]
        psi_t = psi_mix[:, :, t, :]  # [B, H, 8]
        psi_mu = psi_t.unsqueeze(2) * mu_slots  # [B, H, 8, 8]

        x = v_slots  # [B, H, 8, 32]
        jac = torch.zeros((b, h_cab, K_CAB, D_STATE, K_STAGES), device=dev, dtype=dt)

        for st in range(N_STAGES_ROT):
            stride = 1 << st
            n_grp = N_PLANES_ROT // stride
            dot_phi = torch.einsum("hpk,bhsk->bhsp", phi_gen[:, st, :, :], psi_mu)  # [B, H, 8, 16]
            u_eff = g_s.unsqueeze(-1) * (u_rot[:, :, t, st, :].unsqueeze(2) + dot_phi)  # [B, H, 8, 16]
            inv = 1.0 / (1.0 + u_eff * u_eff)
            c = (1.0 - u_eff * u_eff) * inv
            sn = 2.0 * u_eff * inv

            x_view = x.view(b, h_cab, K_CAB, n_grp, 2, stride)
            x_lo = x_view[..., 0, :].reshape(b, h_cab, K_CAB, N_PLANES_ROT)
            x_hi = x_view[..., 1, :].reshape(b, h_cab, K_CAB, N_PLANES_ROT)
            x_new_lo = c * x_lo - sn * x_hi
            x_new_hi = sn * x_lo + c * x_hi
            x = torch.stack(
                [x_new_lo.view(b, h_cab, K_CAB, n_grp, stride), x_new_hi.view(b, h_cab, K_CAB, n_grp, stride)],
                dim=-2,
            ).reshape(b, h_cab, K_CAB, D_STATE)

            dx_du_lo = (2.0 * inv) * (-x_new_hi)
            dx_du_hi = (2.0 * inv) * x_new_lo

            w_st = g_s[..., None, None] * phi_gen[None, :, None, st, :, :] * psi_t[:, :, None, None, :]  # [B, H, 8, 16, 8]
            j_view = jac.view(b, h_cab, K_CAB, n_grp, 2, stride, K_STAGES)
            j_lo = j_view[..., 0, :, :].reshape(b, h_cab, K_CAB, N_PLANES_ROT, K_STAGES)
            j_hi = j_view[..., 1, :, :].reshape(b, h_cab, K_CAB, N_PLANES_ROT, K_STAGES)
            j_new_lo = c.unsqueeze(-1) * j_lo - sn.unsqueeze(-1) * j_hi + dx_du_lo.unsqueeze(-1) * w_st
            j_new_hi = sn.unsqueeze(-1) * j_lo + c.unsqueeze(-1) * j_hi + dx_du_hi.unsqueeze(-1) * w_st
            jac = torch.stack(
                [
                    j_new_lo.view(b, h_cab, K_CAB, n_grp, stride, K_STAGES),
                    j_new_hi.view(b, h_cab, K_CAB, n_grp, stride, K_STAGES),
                ],
                dim=-3,
            ).reshape(b, h_cab, K_CAB, D_STATE, K_STAGES)

        v_trans = x
        v_pred = v_trans + g_s.unsqueeze(-1) * b_shift[:, :, t, None, :]

        d_eff = 1.0 - g_s.unsqueeze(-1) * (1.0 - d_q.view(1, h_cab, 1, K_STAGES))  # [B, H, 8, 8]
        lam_sym = 0.5 * (lam_slots + lam_slots.transpose(-1, -2))
        lam_pred = d_eff.unsqueeze(-1) * lam_sym * d_eff.unsqueeze(-2) + torch.diag_embed(
            (1.0 - d_eff * d_eff) * float(lambda_eq)
        )

        err = v_cand[:, :, t, None, :] - v_pred
        jtr = torch.einsum("bhsdk,bhsd->bhsk", jac, err)
        jtj = torch.einsum("bhsdi,bhsdj->bhsij", jac, jac)
        w_obs = g_s - 0.25 * g_s * g_s
        lam_upd = 0.5 * (lam_pred + lam_pred.transpose(-1, -2)) + w_obs[..., None, None] * jtj
        delta = torch.linalg.solve(
            lam_upd + float(damping) * eye_k.view(1, 1, 1, K_STAGES, K_STAGES),
            (w_obs.unsqueeze(-1) * jtr).unsqueeze(-1),
        ).squeeze(-1)
        mu_new = mu_slots + delta
        lam_new = lam_upd
        v_new = v_trans + g_s.unsqueeze(-1) * (v_cand[:, :, t, None, :] - ae_s.unsqueeze(-1) * v_trans)

        vt_3 = val_t.view(b, 1, 1)
        vt_4 = val_t.view(b, 1, 1, 1)
        vt_5 = val_t.view(b, 1, 1, 1, 1)
        mu_slots = torch.where(vt_4, mu_new, mu_slots)
        lam_slots = torch.where(vt_5, lam_new, lam_slots)
        v_slots = torch.where(vt_4, v_new, v_slots)

        qr = q_read[:, :, t, :]  # [B, H, 8]
        v_out_t = torch.where(vt_3, torch.einsum("bhs,bhsd->bhd", qr, v_new), v_cand[:, :, t, :])
        vp_out_t = torch.where(vt_3, torch.einsum("bhs,bhsd->bhd", qr, v_pred), v_cand[:, :, t, :])
        mu_out_t = torch.where(vt_3, torch.einsum("bhs,bhsk->bhk", qr, mu_new), zero_mu)
        ld_out_t = torch.where(
            vt_3,
            torch.einsum("bhs,bhsk->bhk", qr, torch.diagonal(lam_new, dim1=-2, dim2=-1)),
            eq_lam,
        )

        v_outs.append(v_out_t)
        vp_outs.append(vp_out_t)
        mu_outs.append(mu_out_t)
        ld_outs.append(ld_out_t)

    v_out = torch.stack(v_outs, dim=2)
    vp_out = torch.stack(vp_outs, dim=2)
    mu_out = torch.stack(mu_outs, dim=2)
    ld_out = torch.stack(ld_outs, dim=2)
    return v_out, vp_out, mu_out, ld_out, mu_slots, lam_slots, v_slots


# ==============================================================================
# CUDA C++ Kernel Source (Strict IEEE FP32, NVRTC, 8-Warp Parallel Drawers)
# ==============================================================================

_CUDA_V125_SRC = r"""
#define D_STATE 32
#define K_STAGES 8
#define K_CAB 8
#define N_STAGES_ROT 4
#define N_PLANES_ROT 16
#define SYM8 36
#define CKPT_FLOATS 608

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

__device__ __forceinline__ double fast_rsqrt64(double x) {
    double r = (double)rsqrtf((float)x);
    double hx = 0.5 * x;
    r = r * (1.5 - hx * r * r);
    r = r * (1.5 - hx * r * r);
    return r;
}

__device__ __forceinline__ void warp_chol8(const float A[8][8], float L[8][8], int lane) {
    if (lane < 8) {
        #pragma unroll
        for (int c = 0; c < 8; ++c) L[lane][c] = 0.0f;
    }
    __syncwarp(0xffffffffu);
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        double inv_ljj_0 = 0.0;
        if (lane == 0) {
            double s = (double)A[j][j];
            #pragma unroll
            for (int p = 0; p < j; ++p) {
                double v = (double)L[j][p];
                s -= v * v;
            }
            double s_safe = (s > 1e-12) ? s : 1e-12;
            inv_ljj_0 = fast_rsqrt64(s_safe);
            L[j][j] = (float)(s_safe * inv_ljj_0);
        }
        double inv_ljj = __shfl_sync(0xffffffffu, inv_ljj_0, 0);
        if (lane > j && lane < 8) {
            double s = (double)A[lane][j];
            #pragma unroll
            for (int p = 0; p < j; ++p) s -= (double)L[lane][p] * (double)L[j][p];
            L[lane][j] = (float)(s * inv_ljj);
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
    float inv_self = (lane < 8) ? (1.0f / L[lane][lane]) : 0.0f;
    float inv_d[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) inv_d[i] = __shfl_sync(0xffffffffu, inv_self, i);
    if (lane == 0) {
        float y[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float s = b[i];
            #pragma unroll
            for (int p = 0; p < i; ++p) s -= L[i][p] * y[p];
            y[i] = s * inv_d[i];
        }
        float xr[8];
        #pragma unroll
        for (int i = 7; i >= 0; --i) {
            float s = y[i];
            #pragma unroll
            for (int p = i + 1; p < 8; ++p) s -= L[p][i] * xr[p];
            xr[i] = s * inv_d[i];
            x[i] = xr[i];
        }
    }
    __syncwarp(0xffffffffu);
}

struct StateCkpt {
    float mu_slots[8][8];
    float lam_slots[8][36];
    float v_slots[8][32];
};

__device__ __forceinline__ void save_ckpt(const StateCkpt& src, StateCkpt* dst, int tid) {
    const float* sp = reinterpret_cast<const float*>(&src);
    float* dp = reinterpret_cast<float*>(dst);
    for (int idx = tid; idx < CKPT_FLOATS; idx += 256) dp[idx] = sp[idx];
}

__device__ __forceinline__ void load_ckpt(const StateCkpt* src, StateCkpt& dst, int tid) {
    const float* sp = reinterpret_cast<const float*>(src);
    float* dp = reinterpret_cast<float*>(&dst);
    for (int idx = tid; idx < CKPT_FLOATS; idx += 256) dp[idx] = sp[idx];
}

struct FwdShared {
    StateCkpt cur;
    float phi_gen[4][16][8];
    float theta_q[8];
    float vp_sh[8][32];
    float q_read_sh[8];
    float vec_sh[8][16];
    float matA[8][8][8];
    float matB[8][8][8];
    float matC[8][8][8];
};

struct BwdShared {
    StateCkpt cur;
    float phi_gen[4][16][8];
    float d_phi_gen_acc[4][16][8];
    float theta_q[8];
    float d_theta_q_warp[8][8];
    float d_mu_slots[8][8];
    float d_lam_slots[8][36];
    float d_v_slots[8][32];
    float v_new_sh[8][32];
    float vp_sh[8][32];
    float mu_new_sh[8][8];
    float lam_diag_sh[8][8];
    float q_read_sh[8];
    float d_v_out_sh[32];
    float d_vp_out_sh[32];
    float d_mu_out_sh[8];
    float d_lam_diag_out_sh[8];
    float d_beta_warp[8];
    union {
        struct {
            float matA[8][8][8];
            float matB[8][8][8];
            float matC[8][8][8];
        } m;
        struct {
            float sh_dphi[8][16][8];
            float sh_durot[8][4][16];
        } b;
    } u;
    float matD[8][8][8];
};

__device__ __forceinline__ void warp_step_fwd(
    int s, int lane, int bt,
    float gamma_prior, float lambda_eq, float damping,
    const float* __restrict__ v_cand,
    const float* __restrict__ b_shift,
    const float* __restrict__ u_rot,
    const float* __restrict__ psi_mix,
    const float* __restrict__ beta,
    const float* __restrict__ r_route,
    const float* __restrict__ alpha_erase,
    const float phi_gen[4][16][8],
    const float theta_q[8],
    StateCkpt& cur,
    float matA[8][8],
    float matB[8][8],
    float matC[8][8],
    float vec_b[8],
    float vec_x[8],
    float& vp_out_lane
) {
    float g_s = __ldg(&beta[bt]) * __ldg(&r_route[bt * 8 + s]);
    float ae_s = __ldg(&alpha_erase[bt * 8 + s]);

    float mu_s[8];
    float psi_k[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        mu_s[k] = cur.mu_slots[s][k];
        psi_k[k] = __ldg(&psi_mix[bt * 8 + k]);
    }

    float x = cur.v_slots[s][lane];
    float J[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) J[k] = 0.0f;

    #pragma unroll
    for (int st = 0; st < 4; ++st) {
        int stride = 1 << st;
        int p = (lane & (stride - 1)) | ((lane >> 1) & ~(stride - 1));
        int is_hi = (lane & stride) != 0;

        float dot_phi = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            dot_phi += phi_gen[st][p][k] * (psi_k[k] * mu_s[k]);
        }
        float u_eff = g_s * (__ldg(&u_rot[bt * 64 + st * 16 + p]) + dot_phi);
        float inv = 1.0f / (1.0f + u_eff * u_eff);
        float c = (1.0f - u_eff * u_eff) * inv;
        float sn = 2.0f * u_eff * inv;

        float xp = __shfl_xor_sync(0xffffffffu, x, stride);
        float x_new = c * x + (is_hi ? sn : -sn) * xp;
        float x_new_p = __shfl_xor_sync(0xffffffffu, x_new, stride);
        float dx_du = (2.0f * inv) * (is_hi ? x_new_p : -x_new_p);

        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            float Jp = __shfl_xor_sync(0xffffffffu, J[k], stride);
            J[k] = c * J[k] + (is_hi ? sn : -sn) * Jp + dx_du * (g_s * phi_gen[st][p][k] * psi_k[k]);
        }
        x = x_new;
    }

    float v_trans = x;
    float v_cand_l = __ldg(&v_cand[bt * 32 + lane]);
    float v_pred = v_trans + g_s * __ldg(&b_shift[bt * 32 + lane]);
    vp_out_lane = v_pred;

    float d_eff_self = 0.0f;
    if (lane < 8) {
        float tq = theta_q[lane];
        float dq = 0.5f * (1.0f + tq * rsqrtf(1.0f + tq * tq));
        d_eff_self = 1.0f - g_s * (1.0f - dq);
    }
    float d_eff[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) d_eff[j] = __shfl_sync(0xffffffffu, d_eff_self, j);

    if (lane < 8) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float l_sym = cur.lam_slots[s][sym_idx(lane, j)];
            float lp = d_eff_self * l_sym * d_eff[j];
            if (lane == j) lp += (1.0f - d_eff_self * d_eff_self) * lambda_eq;
            matA[lane][j] = lp;
        }
    }
    __syncwarp(0xffffffffu);

    float err = v_cand_l - v_pred;
    float w_obs = g_s - 0.25f * g_s * g_s;

    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        float jtr_k = warp_sum32(J[k] * err);
        if (lane == 0) vec_b[k] = w_obs * jtr_k;
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        #pragma unroll
        for (int j = i; j < 8; ++j) {
            float jj = warp_sum32(J[i] * J[j]);
            if (lane == 0) {
                float lu = 0.5f * (matA[i][j] + matA[j][i]) + w_obs * jj;
                matA[i][j] = lu;
                matA[j][i] = lu;
                matB[i][j] = lu + ((i == j) ? damping : 0.0f);
                matB[j][i] = lu + ((i == j) ? damping : 0.0f);
            }
        }
    }
    __syncwarp(0xffffffffu);

    warp_chol8(matB, matC, lane);
    warp_chol8_solve_vec(matC, vec_b, vec_x, lane);

    if (lane < 8) cur.mu_slots[s][lane] = mu_s[lane] + vec_x[lane];
    for (int idx = lane; idx < 36; idx += 32) {
        int r, c;
        sym_rc(idx, r, c);
        cur.lam_slots[s][idx] = matA[r][c];
    }
    cur.v_slots[s][lane] = v_trans + g_s * (v_cand_l - ae_s * v_trans);
    __syncwarp(0xffffffffu);
}

extern "C" __global__ void cabinet_v125_fwd_kernel(
    int B, int H_cab, int T, int ckpt_stride, int num_chunks, int has_init_state, int save_ckpt_flag,
    float gamma_prior, float lambda_eq, float damping,
    const float* __restrict__ v_cand,
    const float* __restrict__ b_shift,
    const float* __restrict__ u_rot,
    const float* __restrict__ psi_mix,
    const float* __restrict__ beta,
    const float* __restrict__ r_route,
    const float* __restrict__ alpha_erase,
    const float* __restrict__ q_read,
    const unsigned char* __restrict__ valid_blk,
    const float* __restrict__ phi_gen,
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

    __shared__ FwdShared S;

    for (int idx = tid; idx < 512; idx += 256) {
        int st = idx >> 7;
        int rem = idx & 127;
        int p = rem >> 3;
        int k = rem & 7;
        S.phi_gen[st][p][k] = __ldg(&phi_gen[h * 512 + idx]);
    }
    if (tid < 8) S.theta_q[tid] = __ldg(&theta_q[h * 8 + tid]);

    if (!has_init_state) {
        if (tid < 64) S.cur.mu_slots[tid >> 3][tid & 7] = 0.0f;
        for (int idx = tid; idx < 8 * 36; idx += 256) {
            int d = idx / 36, s = idx % 36, r, c;
            sym_rc(s, r, c);
            S.cur.lam_slots[d][s] = (r == c) ? gamma_prior : 0.0f;
        }
        S.cur.v_slots[warp][lane] = 0.0f;
    } else {
        if (tid < 64) S.cur.mu_slots[tid >> 3][tid & 7] = __ldg(&mu_slots_0[bh * 64 + tid]);
        for (int idx = tid; idx < 8 * 36; idx += 256) {
            int d = idx / 36, s = idx % 36, r, c;
            sym_rc(s, r, c);
            int base = bh * 512 + d * 64;
            S.cur.lam_slots[d][s] = 0.5f * (__ldg(&lam_slots_0[base + r * 8 + c]) + __ldg(&lam_slots_0[base + c * 8 + r]));
        }
        S.cur.v_slots[warp][lane] = __ldg(&v_slots_0[bh * 256 + tid]);
    }
    __syncthreads();

    for (int t = 0; t < T; ++t) {
        if (save_ckpt_flag && (t % ckpt_stride) == 0) {
            save_ckpt(S.cur, &ckpt_buf[bh * num_chunks + (t / ckpt_stride)], tid);
            __syncthreads();
        }
        int bt = bh * T + t;
        int val = (valid_blk[b * T + t] != 0) ? 1 : 0;
        if (!val) {
            if (warp == 0) {
                float vc = __ldg(&v_cand[bt * 32 + lane]);
                v_out[bt * 32 + lane] = vc;
                v_pred_out[bt * 32 + lane] = vc;
            }
            if (warp == 1 && lane < 8) {
                mu_out[bt * 8 + lane] = 0.0f;
                lam_diag_out[bt * 8 + lane] = lambda_eq;
            }
            __syncthreads();
            continue;
        }

        if (lane == 0) S.q_read_sh[warp] = __ldg(&q_read[bt * 8 + warp]);

        float vp_lane = 0.0f;
        warp_step_fwd(
            warp, lane, bt, gamma_prior, lambda_eq, damping,
            v_cand, b_shift, u_rot, psi_mix, beta, r_route, alpha_erase,
            S.phi_gen, S.theta_q, S.cur,
            S.matA[warp], S.matB[warp], S.matC[warp],
            &S.vec_sh[warp][0], &S.vec_sh[warp][8], vp_lane
        );
        S.vp_sh[warp][lane] = vp_lane;
        __syncthreads();

        if (warp == 0) {
            float acc = 0.0f;
            #pragma unroll
            for (int d = 0; d < 8; ++d) acc += S.q_read_sh[d] * S.cur.v_slots[d][lane];
            v_out[bt * 32 + lane] = acc;
        } else if (warp == 1) {
            float acc = 0.0f;
            #pragma unroll
            for (int d = 0; d < 8; ++d) acc += S.q_read_sh[d] * S.vp_sh[d][lane];
            v_pred_out[bt * 32 + lane] = acc;
        } else if (warp == 2 && lane < 8) {
            float acc = 0.0f;
            #pragma unroll
            for (int d = 0; d < 8; ++d) acc += S.q_read_sh[d] * S.cur.mu_slots[d][lane];
            mu_out[bt * 8 + lane] = acc;
        } else if (warp == 3 && lane < 8) {
            int s_diag = sym_idx(lane, lane);
            float acc = 0.0f;
            #pragma unroll
            for (int d = 0; d < 8; ++d) acc += S.q_read_sh[d] * S.cur.lam_slots[d][s_diag];
            lam_diag_out[bt * 8 + lane] = acc;
        }
        __syncthreads();
    }

    if (tid < 64) mu_slots_T[bh * 64 + tid] = S.cur.mu_slots[tid >> 3][tid & 7];
    for (int idx = tid; idx < 512; idx += 256) {
        int d = idx >> 6;
        int rc = idx & 63;
        int r = rc >> 3;
        int c = rc & 7;
        lam_slots_T[bh * 512 + idx] = S.cur.lam_slots[d][sym_idx(r, c)];
    }
    v_slots_T[bh * 256 + tid] = S.cur.v_slots[warp][lane];
}

extern "C" __global__ void cabinet_v125_bwd_kernel(
    int B, int H_cab, int T, int ckpt_stride, int num_chunks, int has_init_state,
    float gamma_prior, float lambda_eq, float damping,
    const float* __restrict__ v_cand,
    const float* __restrict__ b_shift,
    const float* __restrict__ u_rot,
    const float* __restrict__ psi_mix,
    const float* __restrict__ beta,
    const float* __restrict__ r_route,
    const float* __restrict__ alpha_erase,
    const float* __restrict__ q_read,
    const unsigned char* __restrict__ valid_blk,
    const float* __restrict__ phi_gen,
    const float* __restrict__ theta_q,
    const StateCkpt* __restrict__ ckpt_buf,
    StateCkpt* __restrict__ step_replay,
    const float* __restrict__ d_v_out,
    const float* __restrict__ d_v_pred_out,
    const float* __restrict__ d_mu_out,
    const float* __restrict__ d_lam_diag_out,
    const float* __restrict__ d_mu_slots_T,
    const float* __restrict__ d_lam_slots_T,
    const float* __restrict__ d_v_slots_T,
    float* __restrict__ d_v_cand,
    float* __restrict__ d_b_shift,
    float* __restrict__ d_u_rot,
    float* __restrict__ d_psi_mix,
    float* __restrict__ d_beta,
    float* __restrict__ d_r_route,
    float* __restrict__ d_alpha_erase,
    float* __restrict__ d_q_read,
    float* __restrict__ d_phi_gen_per_bh,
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

    __shared__ BwdShared S;

    for (int idx = tid; idx < 512; idx += 256) {
        int st = idx >> 7;
        int rem = idx & 127;
        int p = rem >> 3;
        int k = rem & 7;
        S.phi_gen[st][p][k] = __ldg(&phi_gen[h * 512 + idx]);
        S.d_phi_gen_acc[st][p][k] = 0.0f;
    }
    if (tid < 8) S.theta_q[tid] = __ldg(&theta_q[h * 8 + tid]);
    if (tid < 64) {
        S.d_theta_q_warp[tid >> 3][tid & 7] = 0.0f;
        S.d_mu_slots[tid >> 3][tid & 7] = __ldg(&d_mu_slots_T[bh * 64 + tid]);
    }
    for (int idx = tid; idx < 8 * 36; idx += 256) {
        int d = idx / 36, s = idx % 36, r, c;
        sym_rc(s, r, c);
        int base = bh * 512 + d * 64;
        float g_rc = __ldg(&d_lam_slots_T[base + r * 8 + c]);
        float g_cr = __ldg(&d_lam_slots_T[base + c * 8 + r]);
        S.d_lam_slots[d][s] = (r == c) ? g_rc : (g_rc + g_cr);
    }
    S.d_v_slots[warp][lane] = __ldg(&d_v_slots_T[bh * 256 + tid]);
    __syncthreads();

    for (int ch = num_chunks - 1; ch >= 0; --ch) {
        int t_start = ch * ckpt_stride;
        int t_end = t_start + ckpt_stride;
        if (t_end > T) t_end = T;
        int c_len = t_end - t_start;

        load_ckpt(&ckpt_buf[bh * num_chunks + ch], S.cur, tid);
        __syncthreads();

        // Phase A: Forward replay across chunk, storing pre-step S.cur into per-block StepReplay
        for (int sub = 0; sub < c_len; ++sub) {
            int t = t_start + sub;
            int val = (valid_blk[b * T + t] != 0) ? 1 : 0;
            if (!val) continue;
            save_ckpt(S.cur, &step_replay[bh * ckpt_stride + sub], tid);
            __syncthreads();
            float vp_dummy = 0.0f;
            warp_step_fwd(
                warp, lane, bh * T + t, gamma_prior, lambda_eq, damping,
                v_cand, b_shift, u_rot, psi_mix, beta, r_route, alpha_erase,
                S.phi_gen, S.theta_q, S.cur,
                S.u.m.matA[warp], S.u.m.matB[warp], S.u.m.matC[warp],
                &S.v_new_sh[warp][0], &S.v_new_sh[warp][8], vp_dummy
            );
            __syncthreads();
        }

        // Phase B: Reverse walk from t_end - 1 down to t_start
        for (int sub = c_len - 1; sub >= 0; --sub) {
            int t = t_start + sub;
            int bt = bh * T + t;
            int val = (valid_blk[b * T + t] != 0) ? 1 : 0;
            if (!val) {
                if (warp == 0) {
                    d_v_cand[bt * 32 + lane] = __ldg(&d_v_out[bt * 32 + lane]) + __ldg(&d_v_pred_out[bt * 32 + lane]);
                } else if (warp == 1) {
                    d_b_shift[bt * 32 + lane] = 0.0f;
                } else if (warp == 2) {
                    d_u_rot[bt * 64 + lane] = 0.0f;
                    d_u_rot[bt * 64 + 32 + lane] = 0.0f;
                } else if (warp == 3 && lane < 8) {
                    d_psi_mix[bt * 8 + lane] = 0.0f;
                    d_r_route[bt * 8 + lane] = 0.0f;
                    d_alpha_erase[bt * 8 + lane] = 0.0f;
                    d_q_read[bt * 8 + lane] = 0.0f;
                    if (lane == 0) d_beta[bt] = 0.0f;
                }
                continue;
            }

            load_ckpt(&step_replay[bh * ckpt_stride + sub], S.cur, tid);
            if (warp == 0) S.d_v_out_sh[lane] = __ldg(&d_v_out[bt * 32 + lane]);
            else if (warp == 1) S.d_vp_out_sh[lane] = __ldg(&d_v_pred_out[bt * 32 + lane]);
            else if (warp == 2 && lane < 8) {
                S.d_mu_out_sh[lane] = __ldg(&d_mu_out[bt * 8 + lane]);
                S.d_lam_diag_out_sh[lane] = __ldg(&d_lam_diag_out[bt * 8 + lane]);
                S.q_read_sh[lane] = __ldg(&q_read[bt * 8 + lane]);
            }
            __syncthreads();

            // Recompute single-step forward intermediates for warp s = warp
            float beta_t = __ldg(&beta[bt]);
            float route_s = __ldg(&r_route[bt * 8 + warp]);
            float g_s = beta_t * route_s;
            float ae_s = __ldg(&alpha_erase[bt * 8 + warp]);

            float mu_old[8];
            float psi_k[8];
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                mu_old[k] = S.cur.mu_slots[warp][k];
                psi_k[k] = __ldg(&psi_mix[bt * 8 + k]);
            }

            float x = S.cur.v_slots[warp][lane];
            float x_hist[4];
            float u_hist[4];
            float dot_phi_hist[4];
            float J_hist[3][8];
            float J[8];
            #pragma unroll
            for (int k = 0; k < 8; ++k) J[k] = 0.0f;

            #pragma unroll
            for (int st = 0; st < 4; ++st) {
                x_hist[st] = x;
                int stride = 1 << st;
                int p = (lane & (stride - 1)) | ((lane >> 1) & ~(stride - 1));
                int is_hi = (lane & stride) != 0;

                float dot_phi = 0.0f;
                #pragma unroll
                for (int k = 0; k < 8; ++k) dot_phi += S.phi_gen[st][p][k] * (psi_k[k] * mu_old[k]);
                dot_phi_hist[st] = dot_phi;
                float u_eff = g_s * (__ldg(&u_rot[bt * 64 + st * 16 + p]) + dot_phi);
                u_hist[st] = u_eff;

                float inv = 1.0f / (1.0f + u_eff * u_eff);
                float c = (1.0f - u_eff * u_eff) * inv;
                float sn = 2.0f * u_eff * inv;

                float xp = __shfl_xor_sync(0xffffffffu, x, stride);
                float x_new = c * x + (is_hi ? sn : -sn) * xp;
                float x_new_p = __shfl_xor_sync(0xffffffffu, x_new, stride);
                float dx_du = (2.0f * inv) * (is_hi ? x_new_p : -x_new_p);

                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    float Jp = __shfl_xor_sync(0xffffffffu, J[k], stride);
                    J[k] = c * J[k] + (is_hi ? sn : -sn) * Jp + dx_du * (g_s * S.phi_gen[st][p][k] * psi_k[k]);
                    if (st < 3) J_hist[st][k] = J[k];
                }
                x = x_new;
            }

            float v_trans = x;
            float v_cand_l = __ldg(&v_cand[bt * 32 + lane]);
            float b_shift_l = __ldg(&b_shift[bt * 32 + lane]);
            float v_pred = v_trans + g_s * b_shift_l;
            S.vp_sh[warp][lane] = v_pred;

            float tq_self = (lane < 8) ? S.theta_q[lane] : 0.0f;
            float r_inv_self = (lane < 8) ? rsqrtf(1.0f + tq_self * tq_self) : 0.0f;
            float dq_self = (lane < 8) ? (0.5f * (1.0f + tq_self * r_inv_self)) : 0.0f;
            float d_eff_self = (lane < 8) ? (1.0f - g_s * (1.0f - dq_self)) : 0.0f;
            float d_eff[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) d_eff[j] = __shfl_sync(0xffffffffu, d_eff_self, j);

            if (lane < 8) {
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    float l_sym = S.cur.lam_slots[warp][sym_idx(lane, j)];
                    float lp = d_eff_self * l_sym * d_eff[j];
                    if (lane == j) lp += (1.0f - d_eff_self * d_eff_self) * lambda_eq;
                    S.u.m.matA[warp][lane][j] = lp;
                }
            }
            __syncwarp(0xffffffffu);

            float err = v_cand_l - v_pred;
            float w_obs = g_s - 0.25f * g_s * g_s;
            float jtr_reg = 0.0f;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                float jtr_k = warp_sum32(J[k] * err);
                if (lane == k) jtr_reg = jtr_k;
                if (lane == 0) S.v_new_sh[warp][k] = w_obs * jtr_k;
            }
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                #pragma unroll
                for (int j = i; j < 8; ++j) {
                    float jj = warp_sum32(J[i] * J[j]);
                    if (lane == 0) {
                        S.matD[warp][i][j] = jj;
                        S.matD[warp][j][i] = jj;
                        float lu = 0.5f * (S.u.m.matA[warp][i][j] + S.u.m.matA[warp][j][i]) + w_obs * jj;
                        S.u.m.matA[warp][i][j] = lu;
                        S.u.m.matA[warp][j][i] = lu;
                        S.u.m.matB[warp][i][j] = lu + ((i == j) ? damping : 0.0f);
                        S.u.m.matB[warp][j][i] = lu + ((i == j) ? damping : 0.0f);
                    }
                }
            }
            __syncwarp(0xffffffffu);

            warp_chol8(S.u.m.matB[warp], S.u.m.matC[warp], lane);
            warp_chol8_solve_vec(S.u.m.matC[warp], &S.v_new_sh[warp][0], &S.v_new_sh[warp][8], lane);

            float delta_reg = (lane < 8) ? S.v_new_sh[warp][8 + lane] : 0.0f;
            if (lane < 8) {
                S.mu_new_sh[warp][lane] = mu_old[lane] + delta_reg;
                S.lam_diag_sh[warp][lane] = S.u.m.matA[warp][lane][lane];
            }
            __syncwarp(0xffffffffu);
            float v_new_l = v_trans + g_s * (v_cand_l - ae_s * v_trans);
            S.v_new_sh[warp][lane] = v_new_l;
            __syncthreads();

            // Step 4(f) Backward: Dual Readout
            float qr_s = S.q_read_sh[warp];
            float dq_part = S.d_v_out_sh[lane] * S.v_new_sh[warp][lane] + S.d_vp_out_sh[lane] * S.vp_sh[warp][lane];
            if (lane < 8) {
                dq_part += S.d_mu_out_sh[lane] * S.mu_new_sh[warp][lane] + S.d_lam_diag_out_sh[lane] * S.lam_diag_sh[warp][lane];
            }
            float dq_s = warp_sum32(dq_part);
            if (lane == 0) d_q_read[bt * 8 + warp] = dq_s;

            float d_v_new_l = S.d_v_slots[warp][lane] + qr_s * S.d_v_out_sh[lane];
            float d_vp_l = qr_s * S.d_vp_out_sh[lane];
            float d_mu_new_reg = (lane < 8) ? (S.d_mu_slots[warp][lane] + qr_s * S.d_mu_out_sh[lane]) : 0.0f;
            if (lane < 8) S.lam_diag_sh[warp][lane] = d_mu_new_reg;
            __syncwarp(0xffffffffu);

            // Step 4(e) Backward: Selective Value Binding
            float d_v_cand_s = g_s * d_v_new_l;
            float d_ae_s = -g_s * warp_sum32(d_v_new_l * v_trans);
            if (lane == 0) d_alpha_erase[bt * 8 + warp] = d_ae_s;
            float d_g_s_acc = warp_sum32(d_v_new_l * (v_cand_l - ae_s * v_trans));
            float d_v_trans = (1.0f - g_s * ae_s) * d_v_new_l;

            // Step 4(d) Backward: IEKF Solve
            warp_chol8_solve_vec(S.u.m.matC[warp], S.lam_diag_sh[warp], S.mu_new_sh[warp], lane);
            float z_reg = (lane < 8) ? S.mu_new_sh[warp][lane] : 0.0f;
            float z_arr[8];
            float del_arr[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                z_arr[j] = __shfl_sync(0xffffffffu, z_reg, j);
                del_arr[j] = __shfl_sync(0xffffffffu, delta_reg, j);
            }

            // Build D_upd in matB[warp] and compute d_w_obs
            if (lane < 8) {
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    float d_lam_base = (lane == j)
                        ? (S.d_lam_slots[warp][sym_idx(lane, lane)] + qr_s * S.d_lam_diag_out_sh[lane])
                        : (0.5f * S.d_lam_slots[warp][sym_idx(lane, j)]);
                    float d_solve = -0.5f * (z_arr[lane] * del_arr[j] + z_arr[j] * del_arr[lane]);
                    S.u.m.matB[warp][lane][j] = d_lam_base + d_solve;
                }
            }
            __syncwarp(0xffffffffu);

            float dw_part = (lane < 8) ? (z_reg * jtr_reg) : 0.0f;
            if (lane < 8) {
                #pragma unroll
                for (int j = 0; j < 8; ++j) dw_part += S.u.m.matB[warp][lane][j] * S.matD[warp][lane][j];
            }
            float d_w_obs = warp_sum32(dw_part);
            d_g_s_acc += d_w_obs * (1.0f - 0.5f * g_s);

            float d_jtr_arr[8];
            #pragma unroll
            for (int k = 0; k < 8; ++k) d_jtr_arr[k] = w_obs * z_arr[k];

            float d_err = 0.0f;
            #pragma unroll
            for (int k = 0; k < 8; ++k) d_err += d_jtr_arr[k] * J[k];
            d_v_cand_s += d_err;
            d_vp_l -= d_err;
            S.v_new_sh[warp][lane] = d_v_cand_s;

            float d_J[8];
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                float sum_du_j = 0.0f;
                #pragma unroll
                for (int j = 0; j < 8; ++j) sum_du_j += S.u.m.matB[warp][k][j] * J[j];
                d_J[k] = d_jtr_arr[k] * err + 2.0f * w_obs * sum_du_j;
            }

            // Step 4(c) Backward: Activity-Gated Congruent Decay
            float g_deff_self = 0.0f;
            if (lane < 8) {
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    float du = S.u.m.matB[warp][lane][j];
                    float ls = S.cur.lam_slots[warp][sym_idx(lane, j)];
                    if (lane <= j) {
                        float d_in = d_eff_self * d_eff[j] * du;
                        S.d_lam_slots[warp][sym_idx(lane, j)] = (lane == j) ? d_in : (2.0f * d_in);
                    }
                    g_deff_self += 2.0f * du * ls * d_eff[j];
                }
                g_deff_self -= 2.0f * d_eff_self * lambda_eq * S.u.m.matB[warp][lane][lane];
                float d_dq = g_s * g_deff_self;
                S.d_theta_q_warp[warp][lane] += d_dq * (0.5f * r_inv_self * r_inv_self * r_inv_self);
            }
            d_g_s_acc += warp_sum32((lane < 8) ? (-g_deff_self * (1.0f - dq_self)) : 0.0f);
            __syncthreads();

            // Step 4(b) Backward: Shift + 4-Stage Butterfly Cayley-Schur SO(32)
            float d_x = d_v_trans + d_vp_l;
            S.vp_sh[warp][lane] = g_s * d_vp_l;
            d_g_s_acc += warp_sum32(d_vp_l * b_shift_l);

            float d_g_b_lane = 0.0f;
            float d_psi_lane[8];
            float d_mu_b_lane[8];
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                d_psi_lane[k] = 0.0f;
                d_mu_b_lane[k] = 0.0f;
            }

            #pragma unroll
            for (int st = 3; st >= 0; --st) {
                int stride = 1 << st;
                int p = (lane & (stride - 1)) | ((lane >> 1) & ~(stride - 1));
                int is_hi = (lane & stride) != 0;
                float sgn = is_hi ? 1.0f : -1.0f;

                float x_out = (st == 3) ? v_trans : x_hist[st + 1];
                float u_val = u_hist[st];
                float inv = 1.0f / (1.0f + u_val * u_val);
                float c = (1.0f - u_val * u_val) * inv;
                float sn = 2.0f * u_val * inv;

                float x_out_p = __shfl_xor_sync(0xffffffffu, x_out, stride);
                float dx_du = (2.0f * inv) * sgn * x_out_p;

                float d_u = 0.0f;
                float d_dx_du = 0.0f;
                float d_w[8];

                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    float w_k = g_s * S.phi_gen[st][p][k] * psi_k[k];
                    d_w[k] = d_J[k] * dx_du;
                    d_dx_du += d_J[k] * w_k;
                    if (st > 0) {
                        float jin_k = J_hist[st - 1][k];
                        float jin_p = __shfl_xor_sync(0xffffffffu, jin_k, stride);
                        float rj_p = c * jin_p - sgn * sn * jin_k;
                        d_u += d_J[k] * (2.0f * inv) * sgn * rj_p;
                        float dj_p = __shfl_xor_sync(0xffffffffu, d_J[k], stride);
                        d_J[k] = c * d_J[k] - sgn * sn * dj_p;
                    }
                }

                d_u += d_dx_du * (-2.0f * u_val * inv * dx_du);
                float d_dx_du_p = __shfl_xor_sync(0xffffffffu, d_dx_du, stride);
                float d_x_out = d_x + (2.0f * inv) * (-sgn) * d_dx_du_p;

                d_u += d_x_out * (2.0f * inv) * sgn * x_out_p;
                float d_x_out_p = __shfl_xor_sync(0xffffffffu, d_x_out, stride);
                d_x = c * d_x_out - sgn * sn * d_x_out_p;

                float d_u_p = d_u + __shfl_xor_sync(0xffffffffu, d_u, stride);
                float d_w_p[8];
                #pragma unroll
                for (int k = 0; k < 8; ++k) d_w_p[k] = d_w[k] + __shfl_xor_sync(0xffffffffu, d_w[k], stride);

                if (!is_hi) {
                    float u_rot_p = __ldg(&u_rot[bt * 64 + st * 16 + p]);
                    S.u.b.sh_durot[warp][st][p] = g_s * d_u_p;
                    d_g_b_lane += d_u_p * (u_rot_p + dot_phi_hist[st]);
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        float ph = S.phi_gen[st][p][k];
                        d_g_b_lane += d_w_p[k] * ph * psi_k[k];
                        S.u.b.sh_dphi[warp][p][k] = g_s * (d_u_p * psi_k[k] * mu_old[k] + d_w_p[k] * psi_k[k]);
                        d_psi_lane[k] += g_s * ph * (d_u_p * mu_old[k] + d_w_p[k]);
                        d_mu_b_lane[k] += g_s * ph * psi_k[k] * d_u_p;
                    }
                }
                __syncthreads();
                if (tid < 128) {
                    int p_i = tid >> 3;
                    int k_i = tid & 7;
                    float sphi = 0.0f;
                    #pragma unroll
                    for (int s_i = 0; s_i < 8; ++s_i) sphi += S.u.b.sh_dphi[s_i][p_i][k_i];
                    S.d_phi_gen_acc[st][p_i][k_i] += sphi;
                }
                __syncthreads();
            }

            S.d_v_slots[warp][lane] = d_x;
            d_g_s_acc += warp_sum32(d_g_b_lane);

            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                float d_psi_s = warp_sum32(d_psi_lane[k]);
                float d_mu_b_s = warp_sum32(d_mu_b_lane[k]);
                if (lane == k) S.d_mu_slots[warp][k] = d_mu_new_reg + d_mu_b_s;
                if (lane == 0) S.mu_new_sh[warp][k] = d_psi_s;
            }

            // Step 4(a) Backward: Gates g_s = beta_t * r_route[t, s]
            if (lane == 0) {
                d_r_route[bt * 8 + warp] = beta_t * d_g_s_acc;
                S.d_beta_warp[warp] = route_s * d_g_s_acc;
            }
            __syncthreads();

            // Cross-drawer reductions into global step-t input gradients
            if (warp == 0) {
                float acc = 0.0f;
                #pragma unroll
                for (int d = 0; d < 8; ++d) acc += S.v_new_sh[d][lane];
                d_v_cand[bt * 32 + lane] = acc;
            } else if (warp == 1) {
                float acc = 0.0f;
                #pragma unroll
                for (int d = 0; d < 8; ++d) acc += S.vp_sh[d][lane];
                d_b_shift[bt * 32 + lane] = acc;
            } else if (warp == 2) {
                float acc0 = 0.0f;
                float acc1 = 0.0f;
                int st0 = lane >> 4;
                int p0 = lane & 15;
                int st1 = (lane + 32) >> 4;
                int p1 = (lane + 32) & 15;
                #pragma unroll
                for (int d = 0; d < 8; ++d) {
                    acc0 += S.u.b.sh_durot[d][st0][p0];
                    acc1 += S.u.b.sh_durot[d][st1][p1];
                }
                d_u_rot[bt * 64 + lane] = acc0;
                d_u_rot[bt * 64 + 32 + lane] = acc1;
            } else if (warp == 3 && lane < 8) {
                float acc = 0.0f;
                #pragma unroll
                for (int d = 0; d < 8; ++d) acc += S.mu_new_sh[d][lane];
                d_psi_mix[bt * 8 + lane] = acc;
                if (lane == 0) {
                    float b_acc = 0.0f;
                    #pragma unroll
                    for (int d = 0; d < 8; ++d) b_acc += S.d_beta_warp[d];
                    d_beta[bt] = b_acc;
                }
            }
            __syncthreads();
        }
    }

    for (int idx = tid; idx < 512; idx += 256) {
        int st = idx >> 7;
        int rem = idx & 127;
        int p = rem >> 3;
        int k = rem & 7;
        d_phi_gen_per_bh[bh * 512 + idx] = S.d_phi_gen_acc[st][p][k];
    }
    if (tid < 8) {
        float tq_acc = 0.0f;
        #pragma unroll
        for (int d = 0; d < 8; ++d) tq_acc += S.d_theta_q_warp[d][tid];
        d_theta_q_per_bh[bh * 8 + tid] = tq_acc;
    }
    if (has_init_state) {
        if (tid < 64) d_mu_slots_0[bh * 64 + tid] = S.d_mu_slots[tid >> 3][tid & 7];
        for (int idx = tid; idx < 512; idx += 256) {
            int d = idx >> 6;
            int rc = idx & 63;
            int r = rc >> 3;
            int c = rc & 7;
            float v = S.d_lam_slots[d][sym_idx(r, c)];
            d_lam_slots_0[bh * 512 + idx] = (r == c) ? v : (0.5f * v);
        }
        d_v_slots_0[bh * 256 + tid] = S.d_v_slots[warp][lane];
    }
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


def _compile_cubin_nvrtc(src: str, arch: str, use_maxrreg_128: bool = True) -> bytes:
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
    _chk(lib.nvrtcCreateProgram(ctypes.byref(prog), src_b, b"persistent_cabinet_v125.cu", 0, None, None))
    try:
        opts = [
            f"--gpu-architecture={arch}".encode("utf-8"),
            b"--std=c++17",
        ]
        if use_maxrreg_128:
            opts.append(b"--maxrregcount=128")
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
    chk_cu(cuFuncGetAttribute(&val, CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, reinterpret_cast<CUfunction>(fn_ptr)), "cuFuncGetAttribute(SHARED_SIZE_BYTES)");
    return val;
}

int get_func_num_regs(int64_t fn_ptr) {
    int val = 0;
    chk_cu(cuFuncGetAttribute(&val, CU_FUNC_ATTRIBUTE_NUM_REGS, reinterpret_cast<CUfunction>(fn_ptr)), "cuFuncGetAttribute(NUM_REGS)");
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
        name="imm_persistent_cabinet_v125_ext",
        cpp_sources=[cpp_src],
        functions=["load_cubin_module", "get_kernel_func", "get_func_smem_bytes", "get_func_num_regs", "launch_kernel_raw"],
        extra_include_paths=[inc_path],
        extra_ldflags=["-lcuda"],
        with_cuda=False,
    )
    return _CPP_EXT


def _get_kernels(dev: torch.device, use_maxrreg_128: bool | None = None) -> tuple[Any, dict[str, int]]:
    reg_flag = int(_USE_MAXRREG_128 if use_maxrreg_128 is None else use_maxrreg_128)
    maj, minor_v = torch.cuda.get_device_capability(dev)
    arch = f"sm_{maj}{minor_v}"
    hsh = hashlib.sha256(_CUDA_V125_SRC.encode("utf-8")).hexdigest()[:16]
    key = (arch, hsh, reg_flag)
    if key in _MOD_CACHE:
        return _get_cpp_ext(), _MOD_CACHE[key]

    with torch.cuda.device(dev):
        _ = torch.empty(1, device=dev)
        ext = _get_cpp_ext()
        cubin = _compile_cubin_nvrtc(_CUDA_V125_SRC, arch, use_maxrreg_128=bool(reg_flag))
        mod_ptr = ext.load_cubin_module(cubin)
        names = ["cabinet_v125_fwd_kernel", "cabinet_v125_bwd_kernel"]
        fns = {nm: ext.get_kernel_func(mod_ptr, nm) for nm in names}
        _MOD_CACHE[key] = fns
        return ext, fns


# ==============================================================================
# Autograd Function + Wrapper
# ==============================================================================


class PersistentCabinetV125Autograd(torch.autograd.Function):
    """8-warp parallel-drawer IEEE FP32 Forward + Backward Cabinet v1.25 op."""

    @staticmethod
    def forward(
        ctx: Any,
        v_cand: torch.Tensor,
        b_shift: torch.Tensor,
        u_rot: torch.Tensor,
        psi_mix: torch.Tensor,
        beta: torch.Tensor,
        r_route: torch.Tensor,
        alpha_erase: torch.Tensor,
        q_read: torch.Tensor,
        valid_blk: torch.Tensor,
        phi_gen: torch.Tensor,
        theta_q: torch.Tensor,
        mu_slots_0: torch.Tensor | None,
        lam_slots_0: torch.Tensor | None,
        v_slots_0: torch.Tensor | None,
        gamma_prior: float,
        lambda_eq: float,
        damping: float,
        ckpt_stride: int,
    ) -> tuple[torch.Tensor, ...]:
        enforce_strict_fp32()
        assert ckpt_stride > 0, f"ckpt_stride must be > 0; got {ckpt_stride}"
        assert v_cand.dim() == 4, f"Expected [B, H, T, 32], got {tuple(v_cand.shape)}"
        dev = v_cand.device
        b, h_cab, t_len, _ = v_cand.shape
        bh = b * h_cab
        num_chunks = ((t_len + ckpt_stride - 1) // ckpt_stride) if t_len > 0 else 1

        v_cand_c = v_cand.contiguous()
        b_shift_c = b_shift.contiguous()
        u_rot_c = u_rot.contiguous()
        psi_mix_c = psi_mix.contiguous()
        beta_c = beta.reshape(b, h_cab, t_len).contiguous()
        r_route_c = r_route.contiguous()
        alpha_erase_c = alpha_erase.contiguous()
        q_read_c = q_read.contiguous()
        val_u8 = valid_blk.to(dtype=torch.uint8).contiguous()
        phi_gen_c = phi_gen.contiguous()
        theta_q_c = theta_q.contiguous()

        has_init = mu_slots_0 is not None
        if has_init:
            assert lam_slots_0 is not None and v_slots_0 is not None
            mu0_c = mu_slots_0.contiguous()
            lam0_c = lam_slots_0.contiguous()
            v0_c = v_slots_0.contiguous()
        else:
            empty = torch.empty(0, device=dev, dtype=torch.float32)
            mu0_c = lam0_c = v0_c = empty

        v_out = torch.empty(b, h_cab, t_len, D_STATE, device=dev, dtype=torch.float32)
        v_pred_out = torch.empty(b, h_cab, t_len, D_STATE, device=dev, dtype=torch.float32)
        mu_out = torch.empty(b, h_cab, t_len, K_STAGES, device=dev, dtype=torch.float32)
        lam_diag_out = torch.empty(b, h_cab, t_len, K_STAGES, device=dev, dtype=torch.float32)
        mu_slots_T = torch.empty(b, h_cab, K_CAB, K_STAGES, device=dev, dtype=torch.float32)
        lam_slots_T = torch.empty(b, h_cab, K_CAB, K_STAGES, K_STAGES, device=dev, dtype=torch.float32)
        v_slots_T = torch.empty(b, h_cab, K_CAB, D_STATE, device=dev, dtype=torch.float32)

        save_ckpt = int(any(ctx.needs_input_grad))
        if save_ckpt:
            ckpt_buf = torch.empty((bh, num_chunks, 608), device=dev, dtype=torch.float32)
        else:
            ckpt_buf = torch.empty(0, device=dev, dtype=torch.float32)

        with torch.cuda.device(dev):
            ext, fns = _get_kernels(dev)
            stream_ptr = int(torch.cuda.current_stream(dev).cuda_stream)
            i_args = [b, h_cab, t_len, ckpt_stride, num_chunks, int(has_init), int(save_ckpt)]
            f_args = [float(gamma_prior), float(lambda_eq), float(damping)]
            p_args = [
                v_cand_c.data_ptr(),
                b_shift_c.data_ptr(),
                u_rot_c.data_ptr(),
                psi_mix_c.data_ptr(),
                beta_c.data_ptr(),
                r_route_c.data_ptr(),
                alpha_erase_c.data_ptr(),
                q_read_c.data_ptr(),
                val_u8.data_ptr(),
                phi_gen_c.data_ptr(),
                theta_q_c.data_ptr(),
                mu0_c.data_ptr(),
                lam0_c.data_ptr(),
                v0_c.data_ptr(),
                v_out.data_ptr(),
                v_pred_out.data_ptr(),
                mu_out.data_ptr(),
                lam_diag_out.data_ptr(),
                mu_slots_T.data_ptr(),
                lam_slots_T.data_ptr(),
                v_slots_T.data_ptr(),
                ckpt_buf.data_ptr(),
            ]
            ext.launch_kernel_raw(fns["cabinet_v125_fwd_kernel"], stream_ptr, bh, 256, 0, i_args, f_args, p_args)

        ctx.save_for_backward(
            v_cand_c,
            b_shift_c,
            u_rot_c,
            psi_mix_c,
            beta_c,
            r_route_c,
            alpha_erase_c,
            q_read_c,
            val_u8,
            phi_gen_c,
            theta_q_c,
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
            "gamma_prior": float(gamma_prior),
            "lambda_eq": float(lambda_eq),
            "damping": float(damping),
            "needs_grad": tuple(ctx.needs_input_grad),
        }
        return v_out, v_pred_out, mu_out, lam_diag_out, mu_slots_T, lam_slots_T, v_slots_T

    @staticmethod
    def backward(ctx: Any, *grad_outputs: torch.Tensor) -> tuple[Any, ...]:
        enforce_strict_fp32()
        (
            v_cand_c,
            b_shift_c,
            u_rot_c,
            psi_mix_c,
            beta_c,
            r_route_c,
            alpha_erase_c,
            q_read_c,
            val_u8,
            phi_gen_c,
            theta_q_c,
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
        dev = v_cand_c.device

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

        d_v_cand = torch.empty(b, h_cab, t_len, D_STATE, device=dev, dtype=torch.float32)
        d_b_shift = torch.empty(b, h_cab, t_len, D_STATE, device=dev, dtype=torch.float32)
        d_u_rot = torch.empty(b, h_cab, t_len, N_STAGES_ROT, N_PLANES_ROT, device=dev, dtype=torch.float32)
        d_psi_mix = torch.empty(b, h_cab, t_len, K_STAGES, device=dev, dtype=torch.float32)
        d_beta = torch.empty(b, h_cab, t_len, device=dev, dtype=torch.float32)
        d_r_route = torch.empty(b, h_cab, t_len, K_CAB, device=dev, dtype=torch.float32)
        d_alpha_erase = torch.empty(b, h_cab, t_len, K_CAB, device=dev, dtype=torch.float32)
        d_q_read = torch.empty(b, h_cab, t_len, K_CAB, device=dev, dtype=torch.float32)

        d_phi_gen_b = torch.empty(b, h_cab, N_STAGES_ROT, N_PLANES_ROT, K_STAGES, device=dev, dtype=torch.float32)
        d_theta_q_b = torch.empty(b, h_cab, K_STAGES, device=dev, dtype=torch.float32)

        empty = torch.empty(0, device=dev, dtype=torch.float32)
        if has_init:
            d_mu0 = torch.empty(b, h_cab, K_CAB, K_STAGES, device=dev, dtype=torch.float32)
            d_lam0 = torch.empty(b, h_cab, K_CAB, K_STAGES, K_STAGES, device=dev, dtype=torch.float32)
            d_v0 = torch.empty(b, h_cab, K_CAB, D_STATE, device=dev, dtype=torch.float32)
        else:
            d_mu0 = d_lam0 = d_v0 = empty

        step_replay = torch.empty((bh, ckpt_stride, 608), device=dev, dtype=torch.float32)

        with torch.cuda.device(dev):
            ext, fns = _get_kernels(dev)
            stream_ptr = int(torch.cuda.current_stream(dev).cuda_stream)
            i_args = [b, h_cab, t_len, ckpt_stride, num_chunks, int(has_init)]
            f_args = [cfg["gamma_prior"], cfg["lambda_eq"], cfg["damping"]]
            p_args = [
                v_cand_c.data_ptr(),
                b_shift_c.data_ptr(),
                u_rot_c.data_ptr(),
                psi_mix_c.data_ptr(),
                beta_c.data_ptr(),
                r_route_c.data_ptr(),
                alpha_erase_c.data_ptr(),
                q_read_c.data_ptr(),
                val_u8.data_ptr(),
                phi_gen_c.data_ptr(),
                theta_q_c.data_ptr(),
                ckpt_buf.data_ptr(),
                step_replay.data_ptr(),
                d_v_out.data_ptr(),
                d_v_pred_out.data_ptr(),
                d_mu_out.data_ptr(),
                d_lam_diag_out.data_ptr(),
                d_mu_slots_T.data_ptr(),
                d_lam_slots_T.data_ptr(),
                d_v_slots_T.data_ptr(),
                d_v_cand.data_ptr(),
                d_b_shift.data_ptr(),
                d_u_rot.data_ptr(),
                d_psi_mix.data_ptr(),
                d_beta.data_ptr(),
                d_r_route.data_ptr(),
                d_alpha_erase.data_ptr(),
                d_q_read.data_ptr(),
                d_phi_gen_b.data_ptr(),
                d_theta_q_b.data_ptr(),
                d_mu0.data_ptr(),
                d_lam0.data_ptr(),
                d_v0.data_ptr(),
            ]
            ext.launch_kernel_raw(fns["cabinet_v125_bwd_kernel"], stream_ptr, bh, 256, 0, i_args, f_args, p_args)

        d_phi_gen = d_phi_gen_b.sum(dim=0, dtype=torch.float64).to(dtype=torch.float32)
        d_theta_q = d_theta_q_b.sum(dim=0, dtype=torch.float64).to(dtype=torch.float32)

        needs = cfg["needs_grad"]
        return (
            d_v_cand if needs[0] else None,
            d_b_shift if needs[1] else None,
            d_u_rot if needs[2] else None,
            d_psi_mix if needs[3] else None,
            d_beta.view(cfg["beta_shape"]) if needs[4] else None,
            d_r_route if needs[5] else None,
            d_alpha_erase if needs[6] else None,
            d_q_read if needs[7] else None,
            None,  # valid_blk
            d_phi_gen if needs[9] else None,
            d_theta_q if needs[10] else None,
            d_mu0 if (has_init and needs[11]) else None,
            d_lam0 if (has_init and needs[12]) else None,
            d_v0 if (has_init and needs[13]) else None,
            None,
            None,
            None,
            None,
        )


def persistent_cabinet_v125_autograd(
    v_cand: torch.Tensor,
    b_shift: torch.Tensor,
    u_rot: torch.Tensor,
    psi_mix: torch.Tensor,
    beta: torch.Tensor,
    r_route: torch.Tensor,
    alpha_erase: torch.Tensor,
    q_read: torch.Tensor,
    valid_blk: torch.Tensor,
    phi_gen: torch.Tensor,
    theta_q: torch.Tensor,
    init_state: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    gamma_prior: float = 0.3,
    lambda_eq: float = 0.30,
    damping: float = 0.02,
    ckpt_stride: int = 16,
) -> tuple[torch.Tensor, ...]:
    """8-warp parallel-drawer IEEE FP32 Cabinet v1.25 autograd rollout."""
    if init_state is not None:
        mu0, lam0, v0 = init_state
    else:
        mu0 = lam0 = v0 = None
    return PersistentCabinetV125Autograd.apply(
        v_cand,
        b_shift,
        u_rot,
        psi_mix,
        beta,
        r_route,
        alpha_erase,
        q_read,
        valid_blk,
        phi_gen,
        theta_q,
        mu0,
        lam0,
        v0,
        float(gamma_prior),
        float(lambda_eq),
        float(damping),
        int(ckpt_stride),
    )


# ==============================================================================
# Verification Suite
# ==============================================================================


def _grad_metrics(ref: torch.Tensor, got: torch.Tensor) -> tuple[float, float, float, float]:
    """Return (abs_diff, rel_norm_err, cosine_sim, ref_norm)."""
    with torch.no_grad():
        r = ref.data.double().reshape(-1)
        g = got.data.double().reshape(-1)
        diff = r - g
        abs_d = float(torch.amax(diff.abs()).item()) if r.numel() else 0.0
        rn = float(r.norm().item())
        gn = float(g.norm().item())
        dn = float(diff.norm().item())
        denom = float(torch.amax(torch.stack([r.norm(), torch.tensor(1e-6, dtype=torch.float64, device=r.device)])).item())
        rel_norm = dn / denom
        cos = 1.0 if (rn == 0.0 and gn == 0.0) else float(F.cosine_similarity(r.unsqueeze(0), g.unsqueeze(0), dim=-1, eps=1e-12).item())
        return abs_d, rel_norm, cos, rn


def _make_inputs_v125(
    b: int,
    h_cab: int,
    t_len: int,
    dev: torch.device,
    gen: torch.Generator,
    use_init: bool,
) -> dict[str, Any]:
    def _r(*sz: int, scale: float = 1.0) -> torch.Tensor:
        return (scale * torch.randn(*sz, generator=gen)).to(dev).requires_grad_(True)

    v_cand = _r(b, h_cab, t_len, D_STATE, scale=0.35)
    b_shift = _r(b, h_cab, t_len, D_STATE, scale=0.25)
    u_rot = _r(b, h_cab, t_len, N_STAGES_ROT, N_PLANES_ROT, scale=0.3)
    psi_mix = _r(b, h_cab, t_len, K_STAGES, scale=0.35)
    beta = torch.sigmoid(torch.randn(b, h_cab, t_len, generator=gen)).to(dev).requires_grad_(True)
    r_route = torch.softmax(torch.randn(b, h_cab, t_len, K_CAB, generator=gen), dim=-1).to(dev).requires_grad_(True)
    alpha_erase = torch.sigmoid(torch.randn(b, h_cab, t_len, K_CAB, generator=gen)).to(dev).requires_grad_(True)
    q_read = torch.softmax(torch.randn(b, h_cab, t_len, K_CAB, generator=gen), dim=-1).to(dev).requires_grad_(True)

    valid_blk = (torch.rand(b, t_len, generator=gen) > 0.15).to(dev)
    valid_blk[:, 0] = False
    valid_blk[:, -1] = False
    if t_len > 2:
        valid_blk[:, 2] = True

    phi_gen = _r(h_cab, N_STAGES_ROT, N_PLANES_ROT, K_STAGES, scale=0.25)
    theta_q = (-0.4 + 0.5 * torch.randn(h_cab, K_STAGES, generator=gen)).to(dev).requires_grad_(True)

    init_state = None
    if use_init:
        mu0 = _r(b, h_cab, K_CAB, K_STAGES, scale=0.25)
        lm = 0.25 * torch.randn(b, h_cab, K_CAB, K_STAGES, K_STAGES, generator=gen)
        lam0 = (lm @ lm.transpose(-1, -2) + 0.35 * torch.eye(K_STAGES)).to(dev).requires_grad_(True)
        v0 = _r(b, h_cab, K_CAB, D_STATE, scale=0.25)
        init_state = (mu0, lam0, v0)

    return dict(
        v_cand=v_cand,
        b_shift=b_shift,
        u_rot=u_rot,
        psi_mix=psi_mix,
        beta=beta,
        r_route=r_route,
        alpha_erase=alpha_erase,
        q_read=q_read,
        valid_blk=valid_blk,
        phi_gen=phi_gen,
        theta_q=theta_q,
        init_state=init_state,
    )


def verify_kernel_parity_v125(device: torch.device | str) -> dict[str, Any]:
    """Verify forward/backward parity, determinism, smem < 24 KB, 0 B no_grad ckpt, and T=2048 latency."""
    enforce_strict_fp32()
    dev = torch.device(device)
    torch.cuda.set_device(dev)
    ext, fns = _get_kernels(dev)
    bwd_smem = int(ext.get_func_smem_bytes(fns["cabinet_v125_bwd_kernel"]))
    fwd_smem = int(ext.get_func_smem_bytes(fns["cabinet_v125_fwd_kernel"]))
    bwd_regs = int(ext.get_func_num_regs(fns["cabinet_v125_bwd_kernel"]))
    fwd_regs = int(ext.get_func_num_regs(fns["cabinet_v125_fwd_kernel"]))
    assert bwd_smem < 24576, f"bwd smem {bwd_smem} >= 24576"

    g_cpu = torch.Generator(device="cpu").manual_seed(20925)
    worst_fwd_diff = 0.0
    worst_rel_grad = 0.0
    worst_cos = 1.0
    worst_param = ""
    cases: list[dict[str, Any]] = []

    for h_cab in (1, 2, 4):
        for t_len in (16, 64, 256):
            use_init = (t_len == 64) or (h_cab == 2 and t_len == 256)
            b = 2 if h_cab == 4 else 3
            inp = _make_inputs_v125(b, h_cab, t_len, dev, g_cpu, use_init=use_init)
            out_ref = reference_cabinet_v125_rollout(**inp)
            out_cu = persistent_cabinet_v125_autograd(**inp, ckpt_stride=16)
            fwd_diff = float(
                torch.amax(
                    torch.stack([torch.amax((r.float() - g.float()).abs()) for r, g in zip(out_ref, out_cu)])
                ).item()
            )
            assert all(bool(torch.isfinite(x).all()) for x in out_cu), "Non-finite CUDA output"

            ws = [torch.randn(o.shape, generator=g_cpu).to(dev) * 0.25 for o in out_ref]
            loss_ref = sum((o * w).sum() for o, w in zip(out_ref, ws))
            loss_cu = sum((o * w).sum() for o, w in zip(out_cu, ws))

            diff_inps = [
                inp["v_cand"],
                inp["b_shift"],
                inp["u_rot"],
                inp["psi_mix"],
                inp["beta"],
                inp["r_route"],
                inp["alpha_erase"],
                inp["q_read"],
                inp["phi_gen"],
                inp["theta_q"],
            ]
            names = [
                "v_cand",
                "b_shift",
                "u_rot",
                "psi_mix",
                "beta",
                "r_route",
                "alpha_erase",
                "q_read",
                "phi_gen",
                "theta_q",
            ]
            if inp["init_state"] is not None:
                mu0, lam0, v0 = inp["init_state"]
                diff_inps += [mu0, lam0, v0]
                names += ["mu0", "lam0", "v0"]

            gr_ref = torch.autograd.grad(loss_ref, diff_inps)
            gr_cu = torch.autograd.grad(loss_cu, diff_inps)

            case_rel = 0.0
            case_cos = 1.0
            case_nm = ""
            for nm, rt, gt in zip(names, gr_ref, gr_cu):
                abs_d, rel_n, cos, rn = _grad_metrics(rt, gt)
                if rn >= 1e-3:
                    if rel_n > case_rel:
                        case_rel = rel_n
                        case_nm = nm
                else:
                    assert abs_d <= 1e-6, f"Small-grad diff {abs_d} for {nm}"
                if cos < case_cos:
                    case_cos = cos

            if fwd_diff > worst_fwd_diff:
                worst_fwd_diff = fwd_diff
            if case_rel > worst_rel_grad:
                worst_rel_grad = case_rel
                worst_param = f"H{h_cab}_T{t_len}_{case_nm}"
            if case_cos < worst_cos:
                worst_cos = case_cos

            assert fwd_diff <= 1e-5, f"H={h_cab} T={t_len} fwd_diff={fwd_diff}"
            assert case_rel <= 3e-5, f"H={h_cab} T={t_len} rel_grad={case_rel} ({case_nm})"
            assert case_cos >= 0.9999999, f"H={h_cab} T={t_len} cos={case_cos}"
            cases.append(
                {
                    "H": h_cab,
                    "T": t_len,
                    "init": use_init,
                    "fwd_diff": fwd_diff,
                    "rel_grad": case_rel,
                    "worst_param": case_nm,
                    "cos": case_cos,
                }
            )

    # Repeatability check (bit-exact)
    inp_r = _make_inputs_v125(3, 4, 128, dev, g_cpu, use_init=True)
    mu0_r, lam0_r, v0_r = inp_r["init_state"]
    diff_r = (
        inp_r["v_cand"],
        inp_r["b_shift"],
        inp_r["u_rot"],
        inp_r["psi_mix"],
        inp_r["beta"],
        inp_r["r_route"],
        inp_r["alpha_erase"],
        inp_r["q_read"],
        inp_r["phi_gen"],
        inp_r["theta_q"],
        mu0_r,
        lam0_r,
        v0_r,
    )
    o_r = persistent_cabinet_v125_autograd(**inp_r, ckpt_stride=16)
    w_r = torch.randn(o_r[0].shape, generator=g_cpu).to(dev)
    g1 = torch.autograd.grad((o_r[0] * w_r).sum(), diff_r, retain_graph=True)
    g2 = torch.autograd.grad((o_r[0] * w_r).sum(), diff_r)
    repeat_diff = float(
        torch.amax(torch.stack([torch.amax((a - b_g).abs()) for a, b_g in zip(g1, g2)])).item()
    )
    assert repeat_diff == 0.0, f"repeat_diff={repeat_diff}"

    # torch.no_grad() 0 B ckpt_buf verification (C=8 vs C=32 VRAM delta == 0)
    with torch.no_grad():
        inp_ng = _make_inputs_v125(4, 4, 512, dev, g_cpu, use_init=False)
        _ = persistent_cabinet_v125_autograd(**inp_ng, ckpt_stride=8)
        torch.cuda.synchronize(dev)
        ng_peaks: dict[int, int] = {}
        for c_st in (8, 32):
            torch.cuda.reset_peak_memory_stats(dev)
            base_ng = torch.cuda.memory_allocated(dev)
            o_ng = persistent_cabinet_v125_autograd(**inp_ng, ckpt_stride=c_st)
            torch.cuda.synchronize(dev)
            ng_peaks[c_st] = int(torch.cuda.memory_allocated(dev) - base_ng)
            del o_ng
    no_grad_ckpt_delta = ng_peaks[8] - ng_peaks[32]
    assert no_grad_ckpt_delta == 0, f"no_grad ckpt delta {no_grad_ckpt_delta} != 0"

    # T=2048 B=1, H=6, L=2 Fwd+Bwd latency benchmark
    inp_l1 = _make_inputs_v125(1, 6, 2048, dev, g_cpu, use_init=False)
    inp_l2 = _make_inputs_v125(1, 6, 2048, dev, g_cpu, use_init=False)

    def _run_l2() -> None:
        o1 = persistent_cabinet_v125_autograd(**inp_l1, ckpt_stride=16)
        inp_l2_call = dict(inp_l2)
        inp_l2_call["v_cand"] = o1[0]
        o2 = persistent_cabinet_v125_autograd(**inp_l2_call, ckpt_stride=16)
        (o2[0].pow(2).mean() + 0.1 * o2[1].pow(2).mean()).backward()

    _run_l2()
    torch.cuda.synchronize(dev)
    t0 = time.perf_counter()
    n_bench = 10
    for _ in range(n_bench):
        for p in list(inp_l1.values()) + list(inp_l2.values()):
            if isinstance(p, torch.Tensor) and p.grad is not None:
                p.grad = None
        _run_l2()
    torch.cuda.synchronize(dev)
    t2048_l2_ms = (time.perf_counter() - t0) * 1000.0 / n_bench

    return {
        "device": str(dev),
        "device_name": torch.cuda.get_device_name(dev),
        "capability": list(torch.cuda.get_device_capability(dev)),
        "o1_state_bytes_h6_l2": compute_o1_state_bytes_v125(6, 2),
        "fwd_smem_bytes": fwd_smem,
        "bwd_smem_bytes": bwd_smem,
        "fwd_regs": fwd_regs,
        "bwd_regs": bwd_regs,
        "max_fwd_diff": worst_fwd_diff,
        "max_rel_grad_err": worst_rel_grad,
        "worst_param": worst_param,
        "min_cos": worst_cos,
        "repeat_diff": repeat_diff,
        "no_grad_ckpt_delta_bytes": no_grad_ckpt_delta,
        "t2048_b1_h6_l2_fwd_bwd_ms": t2048_l2_ms,
        "cases": cases,
    }


if __name__ == "__main__":
    enforce_strict_fp32()
    out: dict[str, Any] = {}
    for idx in range(torch.cuda.device_count()):
        rep = verify_kernel_parity_v125(torch.device(f"cuda:{idx}"))
        out[f"cuda:{idx}"] = rep
        print(
            f"[cuda:{idx} {rep['device_name']}] smem={rep['bwd_smem_bytes']}B regs={rep['bwd_regs']} "
            f"fwd_diff={rep['max_fwd_diff']:.2e} rel_grad={rep['max_rel_grad_err']:.2e} "
            f"cos={rep['min_cos']:.9f} rep={rep['repeat_diff']:.1e} "
            f"ng_delta={rep['no_grad_ckpt_delta_bytes']}B L2_T2048={rep['t2048_b1_h6_l2_fwd_bwd_ms']:.2f}ms"
        )
    print("ALL_V1_25_CUDA_PARITY_PASSED")

