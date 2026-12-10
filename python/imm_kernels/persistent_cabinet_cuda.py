"""Single Persistent Warp-Group-Per-Stream CUDA C++ Kernel for IMM Cabinets (v1.17:3).

Strict IEEE FP32 (NO --use_fast_math, allow_tf32=False):
  * Stage 1: Up-front batched GEMMs (cuBLAS strict FP32) for encode_dual + step_features
             + vectorized GPU clause-local surface parser (future_peek_max === 0.0).
  * Stage 2: Single persistent CUDA C++ kernel (1 block per batch stream b, 4 warps = 128 threads):
             - Keeps cabinet state, HybridKV 16-slot tape, and filter carries in < 28 KB static
               shared memory + registers across the entire t = 0..T-1 loop (1 kernel launch).
             - Supports H1 (T4+N7 + Congruent SPD CI omega=0.5 + cosine coherence),
                        H5 (U1 local sinks + Congruent SPD CI omega=0.5 + Static Vector Riccati +
                            Mid-Trunk Cross-Attention at stage 4/8),
                        and v1.16 G0/G1/G3/G4 configurations.
  * Compilation: Runtime/cached CUBIN via NVIDIA NVRTC (libnvrtc.so.13) + CUDA Driver API
                 bound via torch.utils.cpp_extension.load_inline (with_cuda=False, -lcuda).
"""

from __future__ import annotations

import ctypes
import hashlib
import math
import os
import weakref
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

D_STATE = 32
N_STATES = 8
K_STAGES = 8
K_CAB = 8
N_OCT = 4
D_KV = 32
M_KV = 16
N_OPS = 10
TOK_IT = 2
TOK_ENT_ID = 3
TOK_OBS = 5
TOK_HANDLE_START = 62
N_HANDLES = 16

_PLAN_CACHE: "weakref.WeakKeyDictionary[Any, dict[str, Any]]" = weakref.WeakKeyDictionary()
_MOD_CACHE: dict[tuple[str, str], tuple[int, int, int, int, int]] = {}
_CPP_EXT: Any = None


# ------------------------------------------------------------------------------------------------
# CUDA C++ Persistent Kernel Source (compiled with NVRTC libnvrtc.so.13, strict IEEE FP32)
# ------------------------------------------------------------------------------------------------

_CUDA_KERNEL_SRC = r"""
#define D_STATE 32
#define N_STATES 8
#define K_STAGES 8
#define K_CAB 8
#define N_OCT 4
#define D_KV 32
#define M_KV 16
#define FF_KV 64
#define XATTN_D 16
#define H_STRIDE 16

struct Phase1Scratch {
    float e8[8];
    float j8[8][8];
    float g_hat[8];
};

struct Phase2Scratch {
    float q_ref[32];
    int ds_tmp[16];
};

struct XAttnScratch {
    float k[8][16];
    float v[8][32];
    float attn[8];
    int valid[8];
    int occ[8];
    float q[16];
    float kbar[16];
};

struct XAttnWrap {
    float pad_warp0[9][32]; // preserves monoid_x[0] during Phase 3 XAttn!
    XAttnScratch xa;
};

struct KVScratch {
    float h[32];
    float x[32];
    float xp[32];
    float q[32];
    float k[32];
    float v[32];
    float t[32];
    float ff[64];
    float scores[16];
    float reduce[4][32];
};

union __align__(16) StepWork {
    float monoid_x[4][9][32]; // 4608 B
    Phase1Scratch p1;
    Phase2Scratch p2;
    XAttnWrap xa_wrap;
    KVScratch kv;
};

struct XAttnSharedData {
    float k[8][16];       // 512 B
    float v[8][32];       // 1024 B
    int valid[8];         // 32 B
    int occ[8];           // 32 B
    float attn[4][8];     // 128 B
};

union __align__(16) MatOrXAttn {
    struct {
        float mat[4][8][8];   // 1024 B
        float mat2[4][8][8];  // 1024 B
    } m;
    XAttnSharedData xa;       // 1728 B <= 2048 B
};

struct SharedState {
    // Cabinet state (~11.0 KB)
    float mu_slots[8][4][8];        // 1024 B
    float lam_slots[8][4][8][8];    // 8192 B
    float log_w_slots[8][4];        // 128 B
    float g_bar[8][8];              // 256 B
    float k_ref[8][32];             // 1024 B
    float w_assoc[8][8];            // 256 B
    double it_loglik[8];            // 64 B
    int drawer_handle[8];           // 32 B
    int last_seen_t[8];             // 32 B
    int k_init[8];                  // 32 B

    // HybridKV state (~8.7 KB)
    float kv_x_prev[2][32];         // 256 B
    float kv_k_tape[2][16][32];     // 4096 B
    float kv_v_tape[2][16][32];     // 4096 B
    float kv_filled[2][16];         // 128 B
    float kv_ptr[2][16];            // 128 B

    // Filter carries (~6.2 KB; index 0 used when !use_uncollapsed_octants)
    float v_in_oct_prev[4][32];     // 512 B
    float v_oct_prev[4][32];        // 512 B
    float jac_oct_prev[4][8][32];   // 4096 B
    float hinv_oct_prev[4][8][8];   // 1024 B
    float alpha_prev[8];            // 32 B

    // Step buffers & warp scratch (~2.6 KB)
    float v_obs[32];                // 128 B
    float mu_cur[8];                // 32 B
    float w_norm[8];                // 32 B
    MatOrXAttn mx;                  // 2048 B
    float warp_vec[4][8];           // 128 B
    float warp_vec2[4][8];          // 128 B
    float g_hat_save[8];            // 32 B
    float oct_w_save[4];            // 16 B
    float l_raw[8];                 // 32 B
    float l_var[8];                 // 32 B

    StepWork work;                  // 4608 B

    // Scalars (~80 B)
    int active_drawer;
    int last_explicit_drawer;
    int in_it_prev;
    int was_it_prev;
    int d_prev;
    int has_assoc;
    int rst;
    int has_obs;
    int has_it;
    int prim;
    int n_cl;
    int best_h;
    int best_h_prev;
    int any_valid_xattn;
    int any_unsolved_xattn;
    float step_w;
    float leak_f;
};

static_assert(sizeof(SharedState) <= 34048, "SharedState must fit 3 blocks/SM on sm_86");

// ------------------------------------------------------------------------------------------------
// Warp primitives (strict IEEE FP32, deterministic butterfly reduction)
// ------------------------------------------------------------------------------------------------

__device__ __forceinline__ float warp_sum32(float val) {
    val += __shfl_xor_sync(0xffffffffu, val, 16);
    val += __shfl_xor_sync(0xffffffffu, val, 8);
    val += __shfl_xor_sync(0xffffffffu, val, 4);
    val += __shfl_xor_sync(0xffffffffu, val, 2);
    val += __shfl_xor_sync(0xffffffffu, val, 1);
    return val;
}

__device__ __forceinline__ double shfl_xor_f64(unsigned mask, double val, int offset) {
    int lo = __double2loint(val);
    int hi = __double2hiint(val);
    lo = __shfl_xor_sync(mask, lo, offset);
    hi = __shfl_xor_sync(mask, hi, offset);
    return __hiloint2double(hi, lo);
}

// Warp-cooperative 8x8 Cholesky: decomposes A[8][8] (symmetric positive definite) into lower-triangular L[8][8].
// Must be called by all 32 lanes of a warp; uses lanes 0..7.
__device__ __forceinline__ void warp_chol8(
    const float A[8][8],
    float L[8][8],
    int lane
) {
    if (lane < 8) {
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            L[lane][c] = 0.0f;
        }
    }
    __syncwarp(0xffffffffu);
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        float ljj_0 = 0.0f;
        if (lane == 0) {
            float s = A[j][j];
            #pragma unroll
            for (int p = 0; p < j; ++p) {
                float v = L[j][p];
                s -= v * v;
            }
            ljj_0 = sqrtf(fmaxf(s, 1e-12f));
            L[j][j] = ljj_0;
        }
        float ljj = __shfl_sync(0xffffffffu, ljj_0, 0);
        if (lane > j && lane < 8) {
            float s = A[lane][j];
            #pragma unroll
            for (int p = 0; p < j; ++p) {
                s -= L[lane][p] * L[j][p];
            }
            L[lane][j] = s / ljj;
        }
        __syncwarp(0xffffffffu);
    }
}

// Warp-cooperative 8x8 solve given Cholesky factor L: solves (L L^T) x = b for vector b[8].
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
            for (int p = 0; p < i; ++p) {
                s -= (double)L[i][p] * y[p];
            }
            y[i] = s / (double)L[i][i];
        }
        #pragma unroll
        for (int i = 7; i >= 0; --i) {
            double s = y[i];
            #pragma unroll
            for (int p = i + 1; p < 8; ++p) {
                s -= (double)L[p][i] * (double)x[p];
            }
            x[i] = (float)(s / (double)L[i][i]);
        }
    }
    __syncwarp(0xffffffffu);
}

// Warp-cooperative 8x8 matrix inverse from Cholesky factor L: X = (L L^T)^{-1}.
// Lanes 0..7 solve all 8 RHS columns in parallel!
__device__ __forceinline__ void warp_chol8_inv(
    const float L[8][8],
    float X[8][8],
    int lane
) {
    if (lane < 8) {
        int c = lane;
        float y[8];
        for (int i = 0; i < 8; ++i) {
            float s = (i == c) ? 1.0f : 0.0f;
            for (int p = 0; p < i; ++p) {
                s -= L[i][p] * y[p];
            }
            y[i] = s / L[i][i];
        }
        for (int i = 7; i >= 0; --i) {
            float s = y[i];
            for (int p = i + 1; p < 8; ++p) {
                s -= L[p][i] * X[p][c];
            }
            X[i][c] = s / L[i][i];
        }
    }
    __syncwarp(0xffffffffu);
}

// Warp-cooperative 8x8 LDL^T: A = L D L^T (unit lower L, signed diagonal D[8] stored in L_and_D[8][8]?
// Actually store unit-lower L in L[8][8] and D[8] in D_vec[8], NO sqrtf, handles indefinite H0 S3!).
__device__ __forceinline__ void warp_ldlt8(
    const float A[8][8],
    float L[8][8],
    float D[8],
    int lane
) {
    if (lane < 8) {
        for (int c = 0; c < 8; ++c) L[lane][c] = (lane == c) ? 1.0f : 0.0f;
    }
    __syncwarp(0xffffffffu);
    for (int j = 0; j < 8; ++j) {
        if (lane == 0) {
            float s = A[j][j];
            for (int p = 0; p < j; ++p) {
                float v = L[j][p];
                s -= v * v * D[p];
            }
            if (fabsf(s) < 1e-12f) s = (s >= 0.0f) ? 1e-12f : -1e-12f;
            D[j] = s;
        }
        __syncwarp(0xffffffffu);
        float dj = D[j];
        if (lane > j && lane < 8) {
            float s = A[lane][j];
            for (int p = 0; p < j; ++p) {
                s -= L[lane][p] * L[j][p] * D[p];
            }
            L[lane][j] = s / dj;
        }
        __syncwarp(0xffffffffu);
    }
}

__device__ __forceinline__ void warp_ldlt8_solve_vec(
    const float L[8][8],
    const float D[8],
    const float b[8],
    float x[8],
    int lane
) {
    if (lane == 0) {
        float y[8];
        for (int i = 0; i < 8; ++i) {
            float s = b[i];
            for (int p = 0; p < i; ++p) s -= L[i][p] * y[p];
            y[i] = s;
        }
        for (int i = 7; i >= 0; --i) {
            float s = y[i] / D[i];
            for (int p = i + 1; p < 8; ++p) s -= L[p][i] * x[p];
            x[i] = s;
        }
    }
    __syncwarp(0xffffffffu);
}

__device__ __forceinline__ void warp_ldlt8_inv(
    const float L[8][8],
    const float D[8],
    float X[8][8],
    int lane
) {
    if (lane < 8) {
        int c = lane;
        float y[8];
        for (int i = 0; i < 8; ++i) {
            float s = (i == c) ? 1.0f : 0.0f;
            for (int p = 0; p < i; ++p) s -= L[i][p] * y[p];
            y[i] = s;
        }
        for (int i = 7; i >= 0; --i) {
            float s = y[i] / D[i];
            for (int p = i + 1; p < 8; ++p) s -= L[p][i] * X[p][c];
            X[i][c] = s;
        }
    }
    __syncwarp(0xffffffffu);
}

// Warp-cooperative Riccati diffusion: Lam_pred = (0.5*(Lam+Lam^T)^{-1} + diag(Q))^{-1}, symmetrized.
__device__ __forceinline__ void warp_riccati_full8(
    const float lam_in[8][8],
    float q_diag_lane, // valid for lane < 8
    float lam_out[8][8],
    float tmp_L[8][8],
    int lane
) {
    if (lane < 8) {
        for (int j = 0; j < 8; ++j) {
            lam_out[lane][j] = 0.5f * (lam_in[lane][j] + lam_in[j][lane]);
        }
    }
    __syncwarp(0xffffffffu);
    warp_chol8(lam_out, tmp_L, lane);
    warp_chol8_inv(tmp_L, lam_out, lane);
    float p_row[8];
    if (lane < 8) {
        for (int j = 0; j < 8; ++j) {
            float sym = 0.5f * (lam_out[lane][j] + lam_out[j][lane]);
            if (lane == j) sym += q_diag_lane;
            p_row[j] = sym;
        }
    }
    __syncwarp(0xffffffffu);
    if (lane < 8) {
        for (int j = 0; j < 8; ++j) lam_out[lane][j] = p_row[j];
    }
    __syncwarp(0xffffffffu);
    warp_chol8(lam_out, tmp_L, lane);
    warp_chol8_inv(tmp_L, lam_out, lane);
    if (lane < 8) {
        for (int j = 0; j < 8; ++j) p_row[j] = 0.5f * (lam_out[lane][j] + lam_out[j][lane]);
    }
    __syncwarp(0xffffffffu);
    if (lane < 8) {
        for (int j = 0; j < 8; ++j) lam_out[lane][j] = p_row[j];
    }
    __syncwarp(0xffffffffu);
}

// ------------------------------------------------------------------------------------------------
// Shared-memory-backed K-stage Affine Monoid + Exact Analytical Jacobian
// x_sh[0..8][32]: col 0 = v, cols 1..8 = J_0..J_7. Eliminates register spill & root __shfl_sync!
// ------------------------------------------------------------------------------------------------

__device__ __forceinline__ void monoid_eval_gate(
    int k,
    const float* __restrict__ m_vec,
    const float* __restrict__ alpha,
    const float* __restrict__ erase_g,
    const float* __restrict__ p_anc,
    const float* __restrict__ c_cb,
    const float* __restrict__ p_cb,
    int use_cluster,
    int final_sphere,
    int lane,
    float& thk,
    float& alk,
    float& p_eff,
    float& dp,
    float& rho_s,
    float& drho_s,
    float& ck,
    float& dck
) {
    float mk = m_vec[k];
    alk = __ldg(&alpha[k]);
    float egk = __ldg(&erase_g[k]);
    float pak = __ldg(&p_anc[k * D_STATE + lane]);
    thk = alk * mk;
    float th = tanhf(mk);
    float dth = 1.0f - th * th;

    float gate, dgate;
    if (use_cluster) {
        float ccb = __ldg(&c_cb[k]);
        float pcb = __ldg(&p_cb[k * D_STATE + lane]);
        p_eff = pak + 0.5f * th * pcb;
        dp = 0.5f * dth * pcb;
        float dot_p_pcb = warp_sum32(p_eff * pcb);
        float dot_pcb_dp = warp_sum32(pcb * dp);
        float sig = 1.0f / (1.0f + expf(-(ccb + dot_p_pcb * 0.125f)));
        float dsig = sig * (1.0f - sig) * (dot_pcb_dp * 0.125f);
        gate = 0.25f * sig + 0.75f * (th * th);
        dgate = 0.25f * dsig + 1.5f * th * dth;
    } else {
        p_eff = pak;
        dp = 0.0f;
        gate = th * th;
        dgate = 2.0f * th * dth;
    }

    float rho = egk * gate;
    float drho = egk * dgate;
    if (final_sphere) {
        rho_s = 0.7f * rho;
        drho_s = 0.7f * drho;
        ck = sqrtf(1.0f - rho_s * rho_s + 1e-6f);
        dck = -(rho_s * drho_s) / ck;
    } else {
        rho_s = rho;
        drho_s = drho;
        ck = 1.0f - rho;
        dck = -drho;
    }
}

template<int K>
__device__ __forceinline__ void monoid_torus_stage(
    float x_sh[9][32],
    const float* __restrict__ m_vec,
    const float* __restrict__ alpha,
    const float* __restrict__ erase_g,
    const float* __restrict__ p_anc,
    const float* __restrict__ c_cb,
    const float* __restrict__ p_cb,
    const float* __restrict__ torus_w,
    int use_cluster,
    int final_sphere,
    int lane
) {
    const int hd = lane >> 1;
    const int is_odd = lane & 1;
    float thk, alk, p_eff, dp, rho_s, drho_s, ck, dck;
    monoid_eval_gate(
        K, m_vec, alpha, erase_g, p_anc, c_cb, p_cb,
        use_cluster, final_sphere, lane,
        thk, alk, p_eff, dp, rho_s, drho_s, ck, dck
    );

    float tw = __ldg(&torus_w[K * 16 + hd]);
    float ang = thk * tw;
    float ca = cosf(ang);
    float sa = sinf(ang);

    float v = x_sh[0][lane];
    float vp = __shfl_xor_sync(0xffffffffu, v, 1);
    float rk_v = is_odd ? (sa * vp + ca * v) : (ca * v - sa * vp);

    float rjc[K > 0 ? K : 1];
    #pragma unroll
    for (int c = 1; c <= K; ++c) {
        float jc = x_sh[c][lane];
        float jp = __shfl_xor_sync(0xffffffffu, jc, 1);
        rjc[c - 1] = is_odd ? (sa * jp + ca * jc) : (ca * jc - sa * jp);
    }
    float rkp = __shfl_xor_sync(0xffffffffu, rk_v, 1);
    float grk_v = (is_odd ? (tw * rkp) : (-tw * rkp)) * alk;

    float dv = (!final_sphere)
        ? ((1.0f - rho_s) * grk_v + drho_s * (p_eff - rk_v) + rho_s * dp)
        : (ck * grk_v + dck * rk_v + drho_s * p_eff + rho_s * dp);
    x_sh[0][lane] = ck * rk_v + rho_s * p_eff;
    #pragma unroll
    for (int c = 1; c <= K; ++c) x_sh[c][lane] = ck * rjc[c - 1];
    x_sh[K + 1][lane] = dv;
    __syncwarp(0xffffffffu);
}

template<int N_COLS>
__device__ __forceinline__ void schur_matvec_cols(
    const float x_sh[9][32],
    const float* __restrict__ mat,
    float out[N_COLS],
    int lane
) {
    #pragma unroll
    for (int c = 0; c < N_COLS; ++c) out[c] = 0.0f;
    #pragma unroll
    for (int row = 0; row < 32; row += 4) {
        float z0 = __ldg(&mat[(row + 0) * 32 + lane]);
        float z1 = __ldg(&mat[(row + 1) * 32 + lane]);
        float z2 = __ldg(&mat[(row + 2) * 32 + lane]);
        float z3 = __ldg(&mat[(row + 3) * 32 + lane]);
        #pragma unroll
        for (int c = 0; c < N_COLS; ++c) {
            float4 xv = *reinterpret_cast<const float4*>(&x_sh[c][row]);
            out[c] = fmaf(z0, xv.x, out[c]);
            out[c] = fmaf(z1, xv.y, out[c]);
            out[c] = fmaf(z2, xv.z, out[c]);
            out[c] = fmaf(z3, xv.w, out[c]);
        }
    }
}

template<int K, int UC, int FS>
__device__ __forceinline__ void schur_step_in_coords(
    const float y[K + 1],
    float x_sh[9][32],
    const float* __restrict__ m_vec,
    const float* __restrict__ alpha,
    const float* __restrict__ erase_g,
    const float* __restrict__ p_anc,
    const float* __restrict__ c_cb,
    const float* __restrict__ p_cb,
    const float* __restrict__ root_w,
    int lane
) {
    const int hd = lane >> 1;
    const int is_odd = lane & 1;
    float thk, alk, p_eff, dp, rho_s, drho_s, ck, dck;
    monoid_eval_gate(
        K, m_vec, alpha, erase_g, p_anc, c_cb, p_cb,
        UC, FS, lane,
        thk, alk, p_eff, dp, rho_s, drho_s, ck, dck
    );

    const int jr = K - 4;
    float rw = __ldg(&root_w[jr * 16 + hd]);
    float ang = thk * rw;
    float ca = cosf(ang);
    float sa = sinf(ang);

    float yv = y[0];
    float yvp = __shfl_xor_sync(0xffffffffu, yv, 1);
    float ryv = is_odd ? (-sa * yvp + ca * yv) : (ca * yv + sa * yvp);
    float ryvp = __shfl_xor_sync(0xffffffffu, ryv, 1);
    float tyv = is_odd ? (-rw * ryvp) : (rw * ryvp);

    float grk_s = tyv * alk;
    float dv = (!FS)
        ? ((1.0f - rho_s) * grk_s + drho_s * (p_eff - ryv) + rho_s * dp)
        : (ck * grk_s + dck * ryv + drho_s * p_eff + rho_s * dp);

    x_sh[0][lane] = ck * ryv + rho_s * p_eff;
    #pragma unroll
    for (int c = 1; c <= K; ++c) {
        float yjc = y[c];
        float yjcp = __shfl_xor_sync(0xffffffffu, yjc, 1);
        float ryjc = is_odd ? (-sa * yjcp + ca * yjc) : (ca * yjc + sa * yjcp);
        x_sh[c][lane] = ck * ryjc;
    }
    x_sh[K + 1][lane] = dv;
    __syncwarp(0xffffffffu);
}

template<int UC, int FS>
__device__ __noinline__ void warp_monoid_torus_t(
    float x_sh[9][32],
    const float* __restrict__ m_vec,
    const float* __restrict__ alpha,
    const float* __restrict__ erase_g,
    const float* __restrict__ p_anc,
    const float* __restrict__ c_cb,
    const float* __restrict__ p_cb,
    const float* __restrict__ torus_w,
    int lane
) {
    monoid_torus_stage<0>(x_sh, m_vec, alpha, erase_g, p_anc, c_cb, p_cb, torus_w, UC, FS, lane);
    monoid_torus_stage<1>(x_sh, m_vec, alpha, erase_g, p_anc, c_cb, p_cb, torus_w, UC, FS, lane);
    monoid_torus_stage<2>(x_sh, m_vec, alpha, erase_g, p_anc, c_cb, p_cb, torus_w, UC, FS, lane);
    monoid_torus_stage<3>(x_sh, m_vec, alpha, erase_g, p_anc, c_cb, p_cb, torus_w, UC, FS, lane);
}

template<int UC, int FS>
__device__ __noinline__ void warp_monoid_schur_t(
    float x_sh[9][32],
    const float* __restrict__ m_vec,
    const float* __restrict__ alpha,
    const float* __restrict__ erase_g,
    const float* __restrict__ p_anc,
    const float* __restrict__ c_cb,
    const float* __restrict__ p_cb,
    const float* __restrict__ root_chain, // [5, 32, 32]: Z_4, Z_4^T Z_5, Z_5^T Z_6, Z_6^T Z_7, Z_7^T
    const float* __restrict__ root_zt,    // unused in chain fusion
    const float* __restrict__ root_w,
    int lane
) {
    (void)root_zt;
    // Enter Schur 4 via Z_4^T (5 cols), chain M_{k+1,k} via (6, 7, 8 cols), exit via Z_7 (9 cols): 35 matvecs!
    float y4[5];
    schur_matvec_cols<5>(x_sh, root_chain + 0 * 1024, y4, lane);
    schur_step_in_coords<4, UC, FS>(y4, x_sh, m_vec, alpha, erase_g, p_anc, c_cb, p_cb, root_w, lane);

    float y5[6];
    schur_matvec_cols<6>(x_sh, root_chain + 1 * 1024, y5, lane);
    schur_step_in_coords<5, UC, FS>(y5, x_sh, m_vec, alpha, erase_g, p_anc, c_cb, p_cb, root_w, lane);

    float y6[7];
    schur_matvec_cols<7>(x_sh, root_chain + 2 * 1024, y6, lane);
    schur_step_in_coords<6, UC, FS>(y6, x_sh, m_vec, alpha, erase_g, p_anc, c_cb, p_cb, root_w, lane);

    float y7[8];
    schur_matvec_cols<8>(x_sh, root_chain + 3 * 1024, y7, lane);
    schur_step_in_coords<7, UC, FS>(y7, x_sh, m_vec, alpha, erase_g, p_anc, c_cb, p_cb, root_w, lane);

    float x_out[9];
    schur_matvec_cols<9>(x_sh, root_chain + 4 * 1024, x_out, lane);
    #pragma unroll
    for (int c = 0; c < 9; ++c) x_sh[c][lane] = x_out[c];
    __syncwarp(0xffffffffu);

    if (FS) {
        float v = x_sh[0][lane];
        float r = fmaxf(sqrtf(warp_sum32(v * v)), 1e-6f);
        float u = v / r;
        float sq = sqrtf((float)D_STATE);
        float scale = sq / r;
        x_sh[0][lane] = sq * u;
        #pragma unroll
        for (int c = 1; c <= K_STAGES; ++c) {
            float jc = x_sh[c][lane];
            float uj = warp_sum32(u * jc);
            x_sh[c][lane] = scale * (jc - u * uj);
        }
        __syncwarp(0xffffffffu);
    }
}

__device__ __forceinline__ void warp_monoid_stages(
    float x_sh[9][32],
    const float* __restrict__ m_vec,       // [8] in shmem
    const float* __restrict__ alpha,       // [8] global
    const float* __restrict__ erase_g,     // [8] global
    const float* __restrict__ p_anc,       // [8, 32] global
    const float* __restrict__ c_cb,        // [8] global or nullptr
    const float* __restrict__ p_cb,        // [8, 32] global or nullptr
    const float* __restrict__ torus_w,     // [4, 16] global
    const float* __restrict__ root_z,      // [4, 32, 32] global
    const float* __restrict__ root_zt,     // [4, 32, 32] global
    const float* __restrict__ root_w,      // [4, 16] global
    int k0,
    int k1,
    int use_cluster,
    int final_sphere,
    int lane
) {
    if (use_cluster) {
        if (final_sphere) {
            if (k0 == 0) warp_monoid_torus_t<1, 1>(x_sh, m_vec, alpha, erase_g, p_anc, c_cb, p_cb, torus_w, lane);
            if (k1 == K_STAGES) warp_monoid_schur_t<1, 1>(x_sh, m_vec, alpha, erase_g, p_anc, c_cb, p_cb, root_z, root_zt, root_w, lane);
        } else {
            if (k0 == 0) warp_monoid_torus_t<1, 0>(x_sh, m_vec, alpha, erase_g, p_anc, c_cb, p_cb, torus_w, lane);
            if (k1 == K_STAGES) warp_monoid_schur_t<1, 0>(x_sh, m_vec, alpha, erase_g, p_anc, c_cb, p_cb, root_z, root_zt, root_w, lane);
        }
    } else {
        if (final_sphere) {
            if (k0 == 0) warp_monoid_torus_t<0, 1>(x_sh, m_vec, alpha, erase_g, p_anc, c_cb, p_cb, torus_w, lane);
            if (k1 == K_STAGES) warp_monoid_schur_t<0, 1>(x_sh, m_vec, alpha, erase_g, p_anc, c_cb, p_cb, root_z, root_zt, root_w, lane);
        } else {
            if (k0 == 0) warp_monoid_torus_t<0, 0>(x_sh, m_vec, alpha, erase_g, p_anc, c_cb, p_cb, torus_w, lane);
            if (k1 == K_STAGES) warp_monoid_schur_t<0, 0>(x_sh, m_vec, alpha, erase_g, p_anc, c_cb, p_cb, root_z, root_zt, root_w, lane);
        }
    }
}

__device__ __forceinline__ void monoid_eval_gate_bilinear(
    int k,
    const float* __restrict__ m_vec,
    const float* __restrict__ phi_p,
    const float* __restrict__ psi_p,
    const float* __restrict__ erase_logit_p,
    const float* __restrict__ p_anc,
    const float* __restrict__ c_cb,
    const float* __restrict__ p_cb,
    int use_cluster,
    int final_sphere,
    int lane,
    float& thk,
    float& p_eff,
    float& dp,
    float& gate_base,
    float& dgate,
    float& egk,
    float& rho_s,
    float& ck
) {
    float mk = m_vec[k];
    float el = __ldg(&erase_logit_p[k]);
    float phi_dot = 0.0f;
    float psi_dot = 0.0f;
    #pragma unroll
    for (int l = 0; l < K_STAGES; ++l) {
        float ml = m_vec[l];
        phi_dot = fmaf(__ldg(&phi_p[k * K_STAGES + l]), ml, phi_dot);
        psi_dot = fmaf(__ldg(&psi_p[k * K_STAGES + l]), ml, psi_dot);
    }
    thk = phi_dot;
    egk = 1.0f / (1.0f + expf(-(el + psi_dot)));

    float pak = __ldg(&p_anc[k * D_STATE + lane]);
    float th = tanhf(mk);
    float dth = 1.0f - th * th;

    if (use_cluster) {
        float ccb = __ldg(&c_cb[k]);
        float pcb = __ldg(&p_cb[k * D_STATE + lane]);
        p_eff = pak + 0.5f * th * pcb;
        dp = 0.5f * dth * pcb;
        float dot_p_pcb = warp_sum32(p_eff * pcb);
        float dot_pcb_dp = warp_sum32(pcb * dp);
        float sig = 1.0f / (1.0f + expf(-(ccb + dot_p_pcb * 0.125f)));
        float dsig = sig * (1.0f - sig) * (dot_pcb_dp * 0.125f);
        gate_base = 0.25f * sig + 0.75f * (th * th);
        dgate = 0.25f * dsig + 1.5f * th * dth;
    } else {
        p_eff = pak;
        dp = 0.0f;
        gate_base = th * th;
        dgate = 2.0f * th * dth;
    }

    float rho = egk * gate_base;
    if (final_sphere) {
        rho_s = 0.7f * rho;
        ck = sqrtf(1.0f - rho_s * rho_s + 1e-6f);
    } else {
        rho_s = rho;
        ck = 1.0f - rho;
    }
}

template<int K, int UC, int FS>
__device__ __forceinline__ void monoid_torus_stage_bilinear(
    float x_sh[9][32],
    const float* __restrict__ m_vec,
    const float* __restrict__ phi_p,
    const float* __restrict__ psi_p,
    const float* __restrict__ erase_logit_p,
    const float* __restrict__ p_anc,
    const float* __restrict__ c_cb,
    const float* __restrict__ p_cb,
    const float* __restrict__ torus_w,
    int lane
) {
    const int hd = lane >> 1;
    const int is_odd = lane & 1;
    float thk, p_eff, dp, gate_base, dgate, egk, rho_s, ck;
    monoid_eval_gate_bilinear(
        K, m_vec, phi_p, psi_p, erase_logit_p, p_anc, c_cb, p_cb,
        UC, FS, lane,
        thk, p_eff, dp, gate_base, dgate, egk, rho_s, ck
    );

    float tw = __ldg(&torus_w[K * 16 + hd]);
    float ang = thk * tw;
    float ca = cosf(ang);
    float sa = sinf(ang);

    float v = x_sh[0][lane];
    float vp = __shfl_xor_sync(0xffffffffu, v, 1);
    float rk_v = is_odd ? (sa * vp + ca * v) : (ca * v - sa * vp);
    float rkp = __shfl_xor_sync(0xffffffffu, rk_v, 1);
    float uk = is_odd ? (tw * rkp) : (-tw * rkp);
    float degk = egk * (1.0f - egk);

    float j_out[8];
    #pragma unroll
    for (int l = 0; l < 8; ++l) {
        float jc = x_sh[1 + l][lane];
        float jp = __shfl_xor_sync(0xffffffffu, jc, 1);
        float rjc = is_odd ? (sa * jp + ca * jc) : (ca * jc - sa * jp);
        float phi_kl = __ldg(&phi_p[K * 8 + l]);
        float psi_kl = __ldg(&psi_p[K * 8 + l]);
        float drho_l = degk * psi_kl * gate_base + ((l == K) ? (egk * dgate) : 0.0f);
        if (!FS) {
            j_out[l] = ck * rjc + ck * uk * phi_kl + (p_eff - rk_v) * drho_l + ((l == K) ? (rho_s * dp) : 0.0f);
        } else {
            float drho_sl = 0.7f * drho_l;
            float dck_l = -(rho_s * drho_sl) / ck;
            j_out[l] = ck * rjc + ck * uk * phi_kl + dck_l * rk_v + drho_sl * p_eff + ((l == K) ? (rho_s * dp) : 0.0f);
        }
    }
    x_sh[0][lane] = ck * rk_v + rho_s * p_eff;
    #pragma unroll
    for (int l = 0; l < 8; ++l) x_sh[1 + l][lane] = j_out[l];
    __syncwarp(0xffffffffu);
}

template<int K, int UC, int FS>
__device__ __forceinline__ void schur_step_in_coords_bilinear(
    const float y[9],
    float x_sh[9][32],
    const float* __restrict__ m_vec,
    const float* __restrict__ phi_p,
    const float* __restrict__ psi_p,
    const float* __restrict__ erase_logit_p,
    const float* __restrict__ p_anc,
    const float* __restrict__ c_cb,
    const float* __restrict__ p_cb,
    const float* __restrict__ root_w,
    int lane
) {
    const int hd = lane >> 1;
    const int is_odd = lane & 1;
    float thk, p_eff, dp, gate_base, dgate, egk, rho_s, ck;
    monoid_eval_gate_bilinear(
        K, m_vec, phi_p, psi_p, erase_logit_p, p_anc, c_cb, p_cb,
        UC, FS, lane,
        thk, p_eff, dp, gate_base, dgate, egk, rho_s, ck
    );

    const int jr = K - 4;
    float rw = __ldg(&root_w[jr * 16 + hd]);
    float ang = thk * rw;
    float ca = cosf(ang);
    float sa = sinf(ang);

    float yv = y[0];
    float yvp = __shfl_xor_sync(0xffffffffu, yv, 1);
    float ryv = is_odd ? (-sa * yvp + ca * yv) : (ca * yv + sa * yvp);
    float ryvp = __shfl_xor_sync(0xffffffffu, ryv, 1);
    float uk = is_odd ? (-rw * ryvp) : (rw * ryvp);
    float degk = egk * (1.0f - egk);

    x_sh[0][lane] = ck * ryv + rho_s * p_eff;
    #pragma unroll
    for (int l = 0; l < 8; ++l) {
        float yjc = y[1 + l];
        float yjcp = __shfl_xor_sync(0xffffffffu, yjc, 1);
        float ryjc = is_odd ? (-sa * yjcp + ca * yjc) : (ca * yjc + sa * yjcp);
        float phi_kl = __ldg(&phi_p[K * 8 + l]);
        float psi_kl = __ldg(&psi_p[K * 8 + l]);
        float drho_l = degk * psi_kl * gate_base + ((l == K) ? (egk * dgate) : 0.0f);
        if (!FS) {
            x_sh[1 + l][lane] = ck * ryjc + ck * uk * phi_kl + (p_eff - ryv) * drho_l + ((l == K) ? (rho_s * dp) : 0.0f);
        } else {
            float drho_sl = 0.7f * drho_l;
            float dck_l = -(rho_s * drho_sl) / ck;
            x_sh[1 + l][lane] = ck * ryjc + ck * uk * phi_kl + dck_l * ryv + drho_sl * p_eff + ((l == K) ? (rho_s * dp) : 0.0f);
        }
    }
    __syncwarp(0xffffffffu);
}

template<int UC, int FS>
__device__ __noinline__ void warp_monoid_torus_bilinear_t(
    float x_sh[9][32],
    const float* __restrict__ m_vec,
    const float* __restrict__ phi_p,
    const float* __restrict__ psi_p,
    const float* __restrict__ erase_logit_p,
    const float* __restrict__ p_anc,
    const float* __restrict__ c_cb,
    const float* __restrict__ p_cb,
    const float* __restrict__ torus_w,
    int lane
) {
    monoid_torus_stage_bilinear<0, UC, FS>(x_sh, m_vec, phi_p, psi_p, erase_logit_p, p_anc, c_cb, p_cb, torus_w, lane);
    monoid_torus_stage_bilinear<1, UC, FS>(x_sh, m_vec, phi_p, psi_p, erase_logit_p, p_anc, c_cb, p_cb, torus_w, lane);
    monoid_torus_stage_bilinear<2, UC, FS>(x_sh, m_vec, phi_p, psi_p, erase_logit_p, p_anc, c_cb, p_cb, torus_w, lane);
    monoid_torus_stage_bilinear<3, UC, FS>(x_sh, m_vec, phi_p, psi_p, erase_logit_p, p_anc, c_cb, p_cb, torus_w, lane);
}

template<int UC, int FS>
__device__ __noinline__ void warp_monoid_schur_bilinear_t(
    float x_sh[9][32],
    const float* __restrict__ m_vec,
    const float* __restrict__ phi_p,
    const float* __restrict__ psi_p,
    const float* __restrict__ erase_logit_p,
    const float* __restrict__ p_anc,
    const float* __restrict__ c_cb,
    const float* __restrict__ p_cb,
    const float* __restrict__ root_chain,
    const float* __restrict__ root_w,
    int lane
) {
    float y[9];
    schur_matvec_cols<9>(x_sh, root_chain + 0 * 1024, y, lane);
    schur_step_in_coords_bilinear<4, UC, FS>(y, x_sh, m_vec, phi_p, psi_p, erase_logit_p, p_anc, c_cb, p_cb, root_w, lane);

    schur_matvec_cols<9>(x_sh, root_chain + 1 * 1024, y, lane);
    schur_step_in_coords_bilinear<5, UC, FS>(y, x_sh, m_vec, phi_p, psi_p, erase_logit_p, p_anc, c_cb, p_cb, root_w, lane);

    schur_matvec_cols<9>(x_sh, root_chain + 2 * 1024, y, lane);
    schur_step_in_coords_bilinear<6, UC, FS>(y, x_sh, m_vec, phi_p, psi_p, erase_logit_p, p_anc, c_cb, p_cb, root_w, lane);

    schur_matvec_cols<9>(x_sh, root_chain + 3 * 1024, y, lane);
    schur_step_in_coords_bilinear<7, UC, FS>(y, x_sh, m_vec, phi_p, psi_p, erase_logit_p, p_anc, c_cb, p_cb, root_w, lane);

    float x_out[9];
    schur_matvec_cols<9>(x_sh, root_chain + 4 * 1024, x_out, lane);
    #pragma unroll
    for (int c = 0; c < 9; ++c) x_sh[c][lane] = x_out[c];
    __syncwarp(0xffffffffu);

    if (FS) {
        float v = x_sh[0][lane];
        float r = fmaxf(sqrtf(warp_sum32(v * v)), 1e-6f);
        float u = v / r;
        float sq = sqrtf((float)D_STATE);
        float scale = sq / r;
        x_sh[0][lane] = sq * u;
        #pragma unroll
        for (int c = 1; c <= K_STAGES; ++c) {
            float jc = x_sh[c][lane];
            float uj = warp_sum32(u * jc);
            x_sh[c][lane] = scale * (jc - u * uj);
        }
        __syncwarp(0xffffffffu);
    }
}

__device__ __forceinline__ void warp_monoid_stages_v118(
    float x_sh[9][32],
    const float* __restrict__ m_vec,
    const float* __restrict__ alpha,
    const float* __restrict__ erase_g,
    const float* __restrict__ p_anc,
    const float* __restrict__ c_cb,
    const float* __restrict__ p_cb,
    const float* __restrict__ phi_p,
    const float* __restrict__ psi_p,
    const float* __restrict__ erase_logit_p,
    const float* __restrict__ torus_w,
    const float* __restrict__ root_z,
    const float* __restrict__ root_zt,
    const float* __restrict__ root_w,
    int k0,
    int k1,
    int use_cluster,
    int final_sphere,
    int use_bilinear,
    int use_rms_transport,
    float r_in,
    int lane
) {
    if (!use_bilinear) {
        warp_monoid_stages(
            x_sh, m_vec, alpha, erase_g, p_anc, c_cb, p_cb,
            torus_w, root_z, root_zt, root_w,
            k0, k1, use_cluster, final_sphere, lane
        );
    } else if (use_cluster) {
        if (final_sphere) {
            if (k0 == 0) warp_monoid_torus_bilinear_t<1, 1>(x_sh, m_vec, phi_p, psi_p, erase_logit_p, p_anc, c_cb, p_cb, torus_w, lane);
            if (k1 == K_STAGES) warp_monoid_schur_bilinear_t<1, 1>(x_sh, m_vec, phi_p, psi_p, erase_logit_p, p_anc, c_cb, p_cb, root_z, root_w, lane);
        } else {
            if (k0 == 0) warp_monoid_torus_bilinear_t<1, 0>(x_sh, m_vec, phi_p, psi_p, erase_logit_p, p_anc, c_cb, p_cb, torus_w, lane);
            if (k1 == K_STAGES) warp_monoid_schur_bilinear_t<1, 0>(x_sh, m_vec, phi_p, psi_p, erase_logit_p, p_anc, c_cb, p_cb, root_z, root_w, lane);
        }
    } else {
        if (final_sphere) {
            if (k0 == 0) warp_monoid_torus_bilinear_t<0, 1>(x_sh, m_vec, phi_p, psi_p, erase_logit_p, p_anc, c_cb, p_cb, torus_w, lane);
            if (k1 == K_STAGES) warp_monoid_schur_bilinear_t<0, 1>(x_sh, m_vec, phi_p, psi_p, erase_logit_p, p_anc, c_cb, p_cb, root_z, root_w, lane);
        } else {
            if (k0 == 0) warp_monoid_torus_bilinear_t<0, 0>(x_sh, m_vec, phi_p, psi_p, erase_logit_p, p_anc, c_cb, p_cb, torus_w, lane);
            if (k1 == K_STAGES) warp_monoid_schur_bilinear_t<0, 0>(x_sh, m_vec, phi_p, psi_p, erase_logit_p, p_anc, c_cb, p_cb, root_z, root_w, lane);
        }
    }
    if (k1 == K_STAGES && use_rms_transport) {
        float v_raw = x_sh[0][lane];
        float z_norm = sqrtf(warp_sum32(v_raw * v_raw) + 1e-6f);
        float scale = r_in / z_norm;
        float z_hat = v_raw / z_norm;
        x_sh[0][lane] = scale * v_raw;
        #pragma unroll
        for (int c = 1; c <= K_STAGES; ++c) {
            float jc = x_sh[c][lane];
            float proj_c = warp_sum32(z_hat * jc);
            x_sh[c][lane] = scale * (jc - z_hat * proj_c);
        }
        __syncwarp(0xffffffffu);
    }
}

// Helper: v0 = a0 @ v_in where a0_T is stored as [32_col, 32_row]
__device__ __forceinline__ float warp_matvec32_T(const float* __restrict__ a0_T, float v_in, int lane) {
    float acc = 0.0f;
    for (int s = 0; s < 32; ++s) {
        float vs = __shfl_sync(0xffffffffu, v_in, s);
        acc = fmaf(__ldg(&a0_T[s * 32 + lane]), vs, acc);
    }
    return acc;
}

__device__ __forceinline__ float warp_matvec32_T_sh(const float* __restrict__ a0_T, const float* __restrict__ s_vec, int lane) {
    float acc = 0.0f;
    #pragma unroll 4
    for (int s = 0; s < 32; ++s) {
        acc = fmaf(__ldg(&a0_T[s * 32 + lane]), s_vec[s], acc);
    }
    return acc;
}

__device__ __forceinline__ float warp_apply_base_op_sh(
    const float* __restrict__ a0_T,
    const float* __restrict__ s_vec,
    int use_rms_transport,
    int lane
) {
    float v0 = warp_matvec32_T_sh(a0_T, s_vec, lane);
    if (use_rms_transport) {
        float vin = s_vec[lane];
        float r_in = sqrtf(warp_sum32(vin * vin) + 1e-6f);
        float r_v0 = sqrtf(warp_sum32(v0 * v0) + 1e-6f);
        v0 *= (r_in / r_v0);
    }
    return v0;
}

// Helper: drawer reset (called by thread 0 or cooperatively across block; here fast warp0/block helper)
__device__ __forceinline__ void reset_drawer_all_threads(
    SharedState& S,
    int d,
    int h_id,
    float gamma,
    const float* init_anchors,
    int tid
) {
    if (tid == 0) {
        S.drawer_handle[d] = h_id;
        S.last_seen_t[d] = -1000;
        S.k_init[d] = 0;
    }
    if (tid < 32) {
        int oct = tid >> 3;
        int k = tid & 7;
        S.mu_slots[d][oct][k] = __ldg(&init_anchors[oct * 8 + k]);
        S.k_ref[d][tid] = 0.0f;
        if (tid < 4) S.log_w_slots[d][tid] = 0.0f;
        if (tid < 8) S.g_bar[d][tid] = 0.0f;
    }
    // 4 * 8 * 8 = 256 floats -> 2 floats per thread (128 threads)
    for (int idx = tid; idx < 256; idx += 128) {
        int oct = idx >> 6;
        int rem = idx & 63;
        int r = rem >> 3;
        int c = rem & 7;
        S.lam_slots[d][oct][r][c] = (r == c) ? gamma : 0.0f;
    }
}

// Note: single-thread drawer reset used inside serial routing in Phase 2
__device__ __forceinline__ void reset_drawer_serial(
    SharedState& S,
    int d,
    int h_id,
    float gamma,
    const float* init_anchors
) {
    S.drawer_handle[d] = h_id;
    S.last_seen_t[d] = -1000;
    S.k_init[d] = 0;
    for (int oct = 0; oct < 4; ++oct) {
        S.log_w_slots[d][oct] = 0.0f;
        for (int k = 0; k < 8; ++k) {
            S.mu_slots[d][oct][k] = __ldg(&init_anchors[oct * 8 + k]);
            for (int l = 0; l < 8; ++l) {
                S.lam_slots[d][oct][k][l] = (k == l) ? gamma : 0.0f;
            }
        }
    }
    for (int k = 0; k < 8; ++k) S.g_bar[d][k] = 0.0f;
    for (int i = 0; i < 32; ++i) S.k_ref[d][i] = 0.0f;
}

__device__ __forceinline__ int assign_drawer_serial(
    SharedState& S,
    int h_id,
    float gamma,
    const float* init_anchors
) {
    for (int d = 0; d < K_CAB; ++d) {
        if (S.drawer_handle[d] == h_id) return d;
    }
    for (int d = 0; d < K_CAB; ++d) {
        if (S.drawer_handle[d] < 0) {
            reset_drawer_serial(S, d, h_id, gamma, init_anchors);
            return d;
        }
    }
    int ev_d = 0;
    float mn = 1e30f;
    for (int d = 0; d < K_CAB; ++d) {
        float tr = 0.0f;
        for (int k = 0; k < 8; ++k) tr += S.lam_slots[d][0][k][k];
        if (d == 0 || tr < mn) {
            mn = tr;
            ev_d = d;
        }
    }
    reset_drawer_serial(S, ev_d, h_id, gamma, init_anchors);
    for (int j = 0; j < K_CAB; ++j) {
        S.w_assoc[ev_d][j] = 0.0;
        S.w_assoc[j][ev_d] = 0.0;
    }
    return ev_d;
}

// ------------------------------------------------------------------------------------------------
// Main Persistent Kernel: grid = (B,), block = (128,)
// ------------------------------------------------------------------------------------------------

extern "C" __global__ void persistent_cabinet_kernel(
    // Dimensions & flags (14 ints)
    int B,
    int T,
    int n_iters,
    int use_salience,
    int use_cluster,
    int use_riccati,
    int riccati_mode, // 0=off, 1=static_vec_sq (H5), 2=v116_alpha (G3)
    int use_mid_xattn,
    int xattn_unmasked, // 1=v1.17 scaffold-free unmasked softmax, 0=v1.16 masked
    int use_congruent_ci, // 1=v1.17 congruent SPD CI, 0=legacy block CI
    int final_sphere,
    int use_uncollapsed_octants, // 1=v1.18 I2/I4, 0=v1.17/I1/I3
    int use_bilinear_coupling,   // 1=v1.18 I3/I4, 0=v1.17/I1/I2
    int use_rms_transport,       // 1=v1.18 RMS-preserving transport, 0=off
    // Scalar floats (10 floats)
    float gamma,
    float damping,
    float sig2_8,
    float lam_rec,
    float beta_cos,
    float riccati_q_scalar,
    float gamma_attn,
    float kv_mix_b,
    float ci_omega,
    float eps_w,
    // Precomputed per-(B, T) stream inputs & features (17 ptrs)
    const signed char* __restrict__ rst_all,     // [B, T]
    const signed char* __restrict__ has_obs_all, // [B, T]
    const signed char* __restrict__ has_it_all,  // [B, T]
    const int* __restrict__ prim_all,            // [B, T]
    const int* __restrict__ n_clauses_all,       // [B, T]
    const int* __restrict__ chs_all,             // [B, T, H_STRIDE]
    const float* __restrict__ v_all,             // [B, T, 32]
    const float* __restrict__ q_ref_all,         // [B, T, 32]
    const float* __restrict__ a0_T_all,          // [B, T, 32, 32]
    const float* __restrict__ alpha_all,         // [B, T, 8]
    const float* __restrict__ erase_all,         // [B, T, 8]
    const float* __restrict__ panc_all,          // [B, T, 8, 32]
    const float* __restrict__ ccb_all,           // [B, T, 8] or nullptr
    const float* __restrict__ pcb_all,           // [B, T, 8, 32] or nullptr
    const float* __restrict__ phi_all,           // [B, T, 8, 8] or nullptr
    const float* __restrict__ psi_all,           // [B, T, 8, 8] or nullptr
    const float* __restrict__ erase_logit_all,   // [B, T, 8] or nullptr
    // Model constants (14 ptrs)
    const float* __restrict__ init_anchors,      // [4, 8]
    const float* __restrict__ torus_w,           // [4, 16]
    const float* __restrict__ root_z,            // [4, 32, 32]
    const float* __restrict__ root_zt,           // [4, 32, 32]
    const float* __restrict__ root_w,            // [4, 16]
    const float* __restrict__ p_out,             // [8, 32]
    const float* __restrict__ w_out_eff,         // [8, 32]
    const float* __restrict__ readout_w,         // [8, 32]
    const float* __restrict__ readout_b,         // [8]
    const float* __restrict__ proto_c,           // [8, 32]
    const float* __restrict__ riccati_q_vec,     // [8]
    const float* __restrict__ xattn_wq_T,        // [32, 16]
    const float* __restrict__ xattn_wk,          // [16, 8]
    const float* __restrict__ xattn_wv,          // [32, 8]
    // HybridKV weights (16 ptrs)
    const float* __restrict__ kv_in_wT,          // [32, 32]
    const float* __restrict__ kv_mix_w,          // [32]
    const float* __restrict__ kv_out_w,          // [8, 32]
    const float* __restrict__ kv_out_b,          // [8]
    const float* __restrict__ kv_ln1_w,          // [2, 32]
    const float* __restrict__ kv_ln1_b,          // [2, 32]
    const float* __restrict__ kv_wg_w,           // [2, 64]
    const float* __restrict__ kv_wg_b,           // [2]
    const float* __restrict__ kv_wk_wT,          // [2, 32, 32]
    const float* __restrict__ kv_wv_wT,          // [2, 32, 32]
    const float* __restrict__ kv_wq_wT,          // [2, 32, 32]
    const float* __restrict__ kv_wo_wT,          // [2, 32, 32]
    const float* __restrict__ kv_ln2_w,          // [2, 32]
    const float* __restrict__ kv_ln2_b,          // [2, 32]
    const float* __restrict__ kv_ff1_wT,         // [2, 32, 64]
    const float* __restrict__ kv_ff2_wT,         // [2, 64, 32]
    // Check indices & Outputs (14 ptrs)
    const int* __restrict__ check_slot,          // [T] (-1 or 0..N_CHECK-1)
    double* __restrict__ o_logits,               // [B, T, 8]
    signed char* __restrict__ o_wall,            // [B, T]
    signed char* __restrict__ o_reset,           // [B, T]
    signed char* __restrict__ o_birth,           // [B, T]
    signed char* __restrict__ o_vhat_fin,        // [B, T]
    float* __restrict__ o_vhat_norm,             // [B, T]
    int* __restrict__ o_chosen,                  // [B, T]
    int* __restrict__ o_drawer_final,            // [B, 8]
    float* __restrict__ o_lamd,                  // [N_CHECK, B, 8, 8] or nullptr
    float* __restrict__ o_leak_num,              // [T, B] or nullptr
    float* __restrict__ o_leak_den,              // [T, B] or nullptr
    signed char* __restrict__ o_has_unsolved,    // [T, B] or nullptr
    float* __restrict__ o_vhat_seq               // [B, T, 32] or nullptr
) {
    int b = blockIdx.x;
    if (b >= B) return;

    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;

    __shared__ __align__(16) SharedState S;

    // Initialize recurrent state once at t=0
    for (int d = 0; d < K_CAB; ++d) {
        reset_drawer_all_threads(S, d, -1, gamma, init_anchors, tid);
    }
    if (tid < 64) {
        int r = tid >> 3, c = tid & 7;
        S.w_assoc[r][c] = 0.0f;
        float hinv_init = (r == c) ? (1.0f / fmaxf(gamma, 1e-4f)) : 0.0f;
        for (int m = 0; m < 4; ++m) S.hinv_oct_prev[m][r][c] = hinv_init;
    }
    if (tid < 8) {
        S.it_loglik[tid] = 0.0;
        S.alpha_prev[tid] = 0.0f;
    }
    if (tid < 32) {
        for (int m = 0; m < 4; ++m) {
            S.v_in_oct_prev[m][tid] = 0.0f;
            S.v_oct_prev[m][tid] = 0.0f;
            for (int k = 0; k < 8; ++k) S.jac_oct_prev[m][k][tid] = 0.0f;
        }
        for (int li = 0; li < 2; ++li) {
            S.kv_x_prev[li][tid] = 0.0f;
            if (tid < 16) {
                S.kv_filled[li][tid] = 0.0f;
                S.kv_ptr[li][tid] = (tid == 0) ? 1.0f : 0.0f;
            }
        }
    }
    for (int idx = tid; idx < 2 * 16 * 32; idx += 128) {
        int li = idx >> 9;
        int rem = idx & 511;
        int m = rem >> 5;
        int d = rem & 31;
        S.kv_k_tape[li][m][d] = 0.0f;
        S.kv_v_tape[li][m][d] = 0.0f;
    }
    if (tid == 0) {
        S.in_it_prev = 0;
        S.last_explicit_drawer = 0;
        S.active_drawer = 0;
        S.was_it_prev = 0;
        S.best_h_prev = 0;
    }
    __syncthreads();

    const float inv_sqrt_kv = 1.0f / sqrtf((float)D_KV);

    // ============================================================================================
    // Persistent time loop t = 0 .. T - 1
    // ============================================================================================
    for (int t = 0; t < T; ++t) {
        const int bt = b * T + t;
        if (tid == 0) {
            S.rst = (int)rst_all[bt];
            S.has_obs = (int)has_obs_all[bt];
            S.has_it = (int)has_it_all[bt];
            S.prim = prim_all[bt];
            S.n_cl = n_clauses_all[bt];
            o_reset[bt] = 0;
            o_birth[bt] = 0;
        }
        if (tid < 32) {
            S.v_obs[tid] = __ldg(&v_all[bt * D_STATE + tid]);
        }
        __syncthreads();

        int rst = S.rst;
        int has_obs = S.has_obs;
        int has_it = S.has_it;

        // ========================================================================================
        // Phase 1: Observed t-1 -> t Bayesian likelihood + 3-iter IEKF (4 warps = 4 octants)
        // ========================================================================================
        if (t > 0 && !rst && has_obs) {
            const int bt_prev = bt - 1;
            const int bhp = use_uncollapsed_octants ? S.best_h_prev : 0;
            float err_c = S.v_obs[lane] - S.v_oct_prev[bhp][lane];

            // Compute e8 [8], j8 [8][8], g_hat [8] across 4 warps in parallel
            if (warp_id < 2) {
                int s = warp_id * 4 + (lane >> 3);
                int k = lane & 7;
                float acc = 0.0f;
                #pragma unroll 4
                for (int step = 0; step < 32; ++step) {
                    int d = (lane + step) & 31;
                    acc = fmaf(__ldg(&p_out[s * 32 + d]), S.jac_oct_prev[bhp][k][d], acc);
                }
                S.work.p1.j8[s][k] = acc;
            } else if (warp_id == 2) {
                for (int s = 0; s < 8; ++s) {
                    float es = warp_sum32(__ldg(&p_out[s * 32 + lane]) * err_c);
                    if (lane == 0) S.work.p1.e8[s] = es;
                }
            } else {
                for (int s = 0; s < 8; ++s) {
                    float gs = warp_sum32(S.jac_oct_prev[bhp][s][lane] * err_c);
                    if (lane == 0) S.work.p1.g_hat[s] = gs;
                }
            }
            __syncthreads();

            // Warp 0: normalize g_hat, build S_mat, solve maha, decide d_prev
            if (warp_id == 0) {
                if (lane < 8) {
                    float g_val = S.work.p1.g_hat[lane];
                    float g_sq = g_val * g_val;
                    g_sq += __shfl_xor_sync(0x000000ffu, g_sq, 4);
                    g_sq += __shfl_xor_sync(0x000000ffu, g_sq, 2);
                    g_sq += __shfl_xor_sync(0x000000ffu, g_sq, 1);
                    float gn = fmaxf(sqrtf(g_sq), 1e-6f);
                    S.g_hat_save[lane] = g_val / gn; // save normalized g_hat (safe across it_loglik!)

                    for (int l = 0; l < 8; ++l) {
                        float acc = 0.0f;
                        for (int k = 0; k < 8; ++k) {
                            acc = fmaf(S.work.p1.j8[lane][k], S.hinv_oct_prev[bhp][k][l], acc);
                        }
                        S.mx.m.mat2[0][lane][l] = acc;
                    }
                    for (int u = 0; u < 8; ++u) {
                        float acc = 0.0f;
                        for (int l = 0; l < 8; ++l) {
                            acc = fmaf(S.mx.m.mat2[0][lane][l], S.work.p1.j8[u][l], acc);
                        }
                        if (lane == u) acc += 1.0f;
                        S.mx.m.mat[0][lane][u] = sig2_8 * acc;
                    }
                }
                __syncwarp(0xffffffffu);
                if (use_congruent_ci) {
                    warp_chol8(S.mx.m.mat[0], S.mx.m.mat2[0], lane);
                    warp_chol8_solve_vec(S.mx.m.mat2[0], S.work.p1.e8, S.warp_vec[0], lane);
                } else {
                    warp_ldlt8(S.mx.m.mat[0], S.mx.m.mat2[0], S.warp_vec2[0], lane);
                    warp_ldlt8_solve_vec(S.mx.m.mat2[0], S.warp_vec2[0], S.work.p1.e8, S.warp_vec[0], lane);
                }
                if (lane == 0) {
                    float maha = 0.0f;
                    for (int s = 0; s < 8; ++s) {
                        maha += S.work.p1.e8[s] * S.warp_vec[0][s];
                    }
                    maha = fmaxf(maha, 0.0f);
                    S.step_w = (float)(12.0 / (4.0 + 8.0 * ((double)maha / 8.0)));
                    S.d_prev = S.active_drawer;
                }
            } else if (warp_id == 1) {
                S.v_oct_prev[bhp][lane] = warp_apply_base_op_sh(&a0_T_all[bt_prev * 1024], S.v_in_oct_prev[bhp], use_rms_transport, lane);
            }
            __syncthreads();

            const float* phi_p = use_bilinear_coupling ? &phi_all[bt_prev * 64] : nullptr;
            const float* psi_p = use_bilinear_coupling ? &psi_all[bt_prev * 64] : nullptr;
            const float* el_p = use_bilinear_coupling ? &erase_logit_all[bt_prev * 8] : nullptr;

            // Optional IT log-likelihood drawer re-evaluation across occupied drawers (4 warps parallel)
            if (!use_salience && S.was_it_prev) {
                int any_occ = 0;
                for (int d = 0; d < K_CAB; ++d) {
                    if (S.drawer_handle[d] >= 0) { any_occ = 1; break; }
                }
                if (any_occ) {
                    const float* al_p = &alpha_all[bt_prev * 8];
                    const float* eg_p = &erase_all[bt_prev * 8];
                    const float* pa_p = &panc_all[bt_prev * 8 * 32];
                    const float* ccb_p = use_cluster ? &ccb_all[bt_prev * 8] : nullptr;
                    const float* pcb_p = use_cluster ? &pcb_all[bt_prev * 8 * 32] : nullptr;

                    for (int base = 0; base < K_CAB; base += 4) {
                        int d = base + warp_id;
                        if (d < K_CAB && S.drawer_handle[d] >= 0) {
                            int bh = 0;
                            float bval = S.log_w_slots[d][0];
                            for (int h = 1; h < 4; ++h) {
                                if (S.log_w_slots[d][h] > bval) {
                                    bval = S.log_w_slots[d][h];
                                    bh = h;
                                }
                            }
                            if (lane < 8) S.warp_vec[warp_id][lane] = S.mu_slots[d][bh][lane];
                            float v0_it = S.v_oct_prev[bhp][lane];
                            float r_in_it = sqrtf(warp_sum32(v0_it * v0_it) + 1e-6f);
                            S.work.monoid_x[warp_id][0][lane] = v0_it;
                            for (int k = 1; k <= 8; ++k) S.work.monoid_x[warp_id][k][lane] = 0.0f;
                            __syncwarp(0xffffffffu);
                            warp_monoid_stages_v118(
                                S.work.monoid_x[warp_id], S.warp_vec[warp_id],
                                al_p, eg_p, pa_p, ccb_p, pcb_p,
                                phi_p, psi_p, el_p,
                                torus_w, root_z, root_zt, root_w,
                                0, K_STAGES, use_cluster, final_sphere, use_bilinear_coupling, use_rms_transport, r_in_it, lane
                            );
                            float ec = S.v_obs[lane] - S.work.monoid_x[warp_id][0][lane];
                            for (int s = 0; s < 8; ++s) {
                                float ps = __ldg(&p_out[s * 32 + lane]);
                                float e8v = warp_sum32(ps * ec);
                                if (lane == 0) S.warp_vec[warp_id][s] = e8v;
                                for (int k = 0; k < 8; ++k) {
                                    float jv = warp_sum32(ps * S.work.monoid_x[warp_id][1 + k][lane]);
                                    if (lane == 0) S.mx.m.mat[warp_id][s][k] = jv;
                                }
                            }
                            __syncwarp(0xffffffffu);
                            if (lane < 8) {
                                for (int l = 0; l < 8; ++l) {
                                    float v = S.lam_slots[d][bh][lane][l];
                                    if (lane == l) v += damping;
                                    S.mx.m.mat2[warp_id][lane][l] = v;
                                }
                            }
                            __syncwarp(0xffffffffu);
                            float jc8_row[8];
                            if (lane < 8) {
                                for (int k = 0; k < 8; ++k) jc8_row[k] = S.mx.m.mat[warp_id][lane][k];
                            }
                            warp_chol8(S.mx.m.mat2[warp_id], S.mx.m.mat[warp_id], lane);
                            warp_chol8_inv(S.mx.m.mat[warp_id], S.mx.m.mat2[warp_id], lane);
                            if (lane < 8) {
                                for (int l = 0; l < 8; ++l) {
                                    float acc = 0.0f;
                                    for (int k = 0; k < 8; ++k) {
                                        acc = fmaf(jc8_row[k], S.mx.m.mat2[warp_id][k][l], acc);
                                    }
                                    S.mx.m.mat[warp_id][lane][l] = acc;
                                }
                            }
                            __syncwarp(0xffffffffu);
                            float sc_row[8];
                            if (lane < 8) {
                                for (int u = 0; u < 8; ++u) {
                                    float acc = 0.0f;
                                    for (int l = 0; l < 8; ++l) {
                                        float jc_ul = __shfl_sync(0x000000ffu, jc8_row[l], u);
                                        acc = fmaf(S.mx.m.mat[warp_id][lane][l], jc_ul, acc);
                                    }
                                    if (lane == u) acc += 1.0f;
                                    sc_row[u] = sig2_8 * acc;
                                }
                                for (int u = 0; u < 8; ++u) S.mx.m.mat2[warp_id][lane][u] = sc_row[u];
                            }
                            __syncwarp(0xffffffffu);
                            warp_chol8(S.mx.m.mat2[warp_id], S.mx.m.mat[warp_id], lane);
                            warp_chol8_solve_vec(S.mx.m.mat[warp_id], S.warp_vec[warp_id], S.warp_vec2[warp_id], lane);
                            if (lane == 0) {
                                float mh = 0.0f;
                                for (int s = 0; s < 8; ++s) mh += S.warp_vec[warp_id][s] * S.warp_vec2[warp_id][s];
                                S.it_loglik[d] -= 0.5 * (double)mh;
                            }
                        }
                    }
                    __syncthreads();
                    if (tid == 0) {
                        int best_d = S.d_prev;
                        double best_ll = -1e300;
                        int found = 0;
                        for (int d = 0; d < K_CAB; ++d) {
                            if (S.drawer_handle[d] >= 0) {
                                if (!found || S.it_loglik[d] > best_ll) {
                                    best_ll = S.it_loglik[d];
                                    best_d = d;
                                    found = 1;
                                }
                            }
                        }
                        S.d_prev = best_d;
                    }
                    __syncthreads();
                }
            }

            const int dp = S.d_prev;

            // Precision prior update BEFORE IEKF (cosine coherence vs Riccati diffusion)
            if (!use_riccati) {
                if (tid == 0) {
                    float cos_g = 0.0f;
                    for (int k = 0; k < 8; ++k) cos_g += S.g_bar[dp][k] * S.g_hat_save[k];
                    double lam_coh64 = exp(-2.5 * fmax(0.0, (double)cos_g - 0.35));
                    S.leak_f = (float)lam_coh64;
                    for (int k = 0; k < 8; ++k) {
                        S.g_bar[dp][k] = 0.7f * S.g_bar[dp][k] + 0.3f * S.g_hat_save[k];
                    }
                    o_reset[bt] = (lam_coh64 < 0.5) ? 1 : 0;
                }
                __syncthreads();
                float lam_coh = S.leak_f;
                if (lane < 8) {
                    for (int l = 0; l < 8; ++l) {
                        float g_ij = (lane == l) ? gamma : 0.0f;
                        float u = g_ij + lam_coh * (S.lam_slots[dp][warp_id][lane][l] - g_ij);
                        S.mx.m.mat[warp_id][lane][l] = u;
                    }
                }
                __syncwarp(0xffffffffu);
                if (lane < 8) {
                    for (int l = 0; l < 8; ++l) {
                        S.lam_slots[dp][warp_id][lane][l] = 0.5f * (S.mx.m.mat[warp_id][lane][l] + S.mx.m.mat[warp_id][l][lane]);
                    }
                }
                __syncwarp(0xffffffffu);
            } else {
                float q_lane = 0.0f;
                if (lane < 8) {
                    if (riccati_mode == 1) {
                        q_lane = __ldg(&riccati_q_vec[lane]);
                    } else {
                        float ap = S.alpha_prev[lane];
                        q_lane = riccati_q_scalar * (ap * ap + 1e-3f);
                    }
                }
                warp_riccati_full8(
                    S.lam_slots[dp][warp_id],
                    q_lane,
                    S.mx.m.mat[warp_id],
                    S.mx.m.mat2[warp_id],
                    lane
                );
            }

            __syncthreads();

            // 3-iter IEKF across all 4 octants in parallel (warp_id = octant h = 0..3)
            const float* al_p = &alpha_all[bt_prev * 8];
            const float* eg_p = &erase_all[bt_prev * 8];
            const float* pa_p = &panc_all[bt_prev * 8 * 32];
            const float* ccb_p = use_cluster ? &ccb_all[bt_prev * 8] : nullptr;
            const float* pcb_p = use_cluster ? &pcb_all[bt_prev * 8 * 32] : nullptr;
            const float step_w = S.step_w;

            float lam_prior_row[8];
            float mu_prior_lane = 0.0f;
            if (lane < 8) {
                for (int l = 0; l < 8; ++l) {
                    lam_prior_row[l] = use_riccati ? S.mx.m.mat[warp_id][lane][l] : S.lam_slots[dp][warp_id][lane][l];
                }
                mu_prior_lane = S.mu_slots[dp][warp_id][lane];
                S.warp_vec[warp_id][lane] = mu_prior_lane; // mu_cur
            }
            __syncwarp(0xffffffffu);

            float v_tgt = S.v_obs[lane];
            float v0_val = use_uncollapsed_octants
                ? warp_apply_base_op_sh(&a0_T_all[bt_prev * 1024], S.v_in_oct_prev[warp_id], use_rms_transport, lane)
                : S.v_oct_prev[0][lane];
            float r_in_iekf = sqrtf(warp_sum32(v0_val * v0_val) + 1e-6f);

            for (int it = 0; it < n_iters; ++it) {
                S.work.monoid_x[warp_id][0][lane] = v0_val;
                for (int k = 1; k <= 8; ++k) S.work.monoid_x[warp_id][k][lane] = 0.0f;
                __syncwarp(0xffffffffu);
                warp_monoid_stages_v118(
                    S.work.monoid_x[warp_id], S.warp_vec[warp_id],
                    al_p, eg_p, pa_p, ccb_p, pcb_p,
                    phi_p, psi_p, el_p,
                    torus_w, root_z, root_zt, root_w,
                    0, K_STAGES, use_cluster, final_sphere, use_bilinear_coupling, use_rms_transport, r_in_iekf, lane
                );
                S.work.monoid_x[warp_id][0][lane] = (v_tgt - S.work.monoid_x[warp_id][0][lane]) * step_w;
                __syncwarp(0xffffffffu);

                // Parallel JTJ (32 + 4 pairs) & JTR (8 pairs) with zero bank conflicts (d = (lane + step) & 31)
                {
                    int r0 = lane >> 3;
                    int c0 = lane & 7;
                    if (r0 > c0) {
                        r0 = 7 - r0;
                        c0 = 7 - c0;
                    }
                    float acc0 = 0.0f;
                    #pragma unroll 4
                    for (int step = 0; step < 32; ++step) {
                        int d = (lane + step) & 31;
                        acc0 = fmaf(S.work.monoid_x[warp_id][1 + r0][d], S.work.monoid_x[warp_id][1 + c0][d], acc0);
                    }
                    float v0 = acc0 * step_w;
                    S.mx.m.mat[warp_id][r0][c0] = v0;
                    S.mx.m.mat[warp_id][c0][r0] = v0;

                    if (lane < 12) {
                        int r1 = (lane < 4) ? (5 + lane) : (lane - 3);
                        int c1 = (lane < 4) ? (5 + lane) : 0;
                        float acc1 = 0.0f;
                        #pragma unroll 4
                        for (int step = 0; step < 32; ++step) {
                            int d = (lane + step) & 31;
                            acc1 = fmaf(S.work.monoid_x[warp_id][r1][d], S.work.monoid_x[warp_id][c1][d], acc1);
                        }
                        if (lane < 4) {
                            S.mx.m.mat[warp_id][4 + lane][4 + lane] = acc1 * step_w;
                        } else {
                            S.warp_vec2[warp_id][lane - 4] = acc1;
                        }
                    }
                }
                __syncwarp(0xffffffffu);
                if (lane < 8) {
                    float diff_m = 0.0f;
                    for (int l = 0; l < 8; ++l) {
                        float mu_l = S.warp_vec[warp_id][l];
                        float mu_pl = __shfl_sync(0x000000ffu, mu_prior_lane, l);
                        diff_m = fmaf(lam_prior_row[l], mu_l - mu_pl, diff_m);
                        float lv = lam_prior_row[l] + S.mx.m.mat[warp_id][lane][l];
                        if (lane == l) lv += damping;
                        S.mx.m.mat[warp_id][lane][l] = lv;
                    }
                    S.warp_vec2[warp_id][lane] -= diff_m;
                }
                __syncwarp(0xffffffffu);
                warp_chol8(S.mx.m.mat[warp_id], S.mx.m.mat2[warp_id], lane);
                warp_chol8_solve_vec(S.mx.m.mat2[warp_id], S.warp_vec2[warp_id], S.work.monoid_x[warp_id][0], lane);
                if (lane < 8) {
                    float mu_next = S.warp_vec[warp_id][lane] + S.work.monoid_x[warp_id][0][lane];
                    S.warp_vec[warp_id][lane] = fminf(fmaxf(mu_next, -8.0f), 8.0f);
                }
                __syncwarp(0xffffffffu);
            }

            // Final evaluation at converged mu_cur
            S.work.monoid_x[warp_id][0][lane] = v0_val;
            for (int k = 1; k <= 8; ++k) S.work.monoid_x[warp_id][k][lane] = 0.0f;
            __syncwarp(0xffffffffu);
            warp_monoid_stages_v118(
                S.work.monoid_x[warp_id], S.warp_vec[warp_id],
                al_p, eg_p, pa_p, ccb_p, pcb_p,
                phi_p, psi_p, el_p,
                torus_w, root_z, root_zt, root_w,
                0, K_STAGES, use_cluster, final_sphere, use_bilinear_coupling, use_rms_transport, r_in_iekf, lane
            );
            S.work.monoid_x[warp_id][0][lane] = v_tgt - S.work.monoid_x[warp_id][0][lane];
            __syncwarp(0xffffffffu);
            float res_f = 0.0f;
            {
                int r0 = lane >> 3;
                int c0 = lane & 7;
                if (r0 > c0) {
                    r0 = 7 - r0;
                    c0 = 7 - c0;
                }
                float acc0 = 0.0f;
                #pragma unroll 4
                for (int step = 0; step < 32; ++step) {
                    int d = (lane + step) & 31;
                    acc0 = fmaf(S.work.monoid_x[warp_id][1 + r0][d], S.work.monoid_x[warp_id][1 + c0][d], acc0);
                }
                float v0 = acc0 * step_w;
                S.mx.m.mat[warp_id][r0][c0] = v0;
                S.mx.m.mat[warp_id][c0][r0] = v0;

                if (lane < 5) {
                    int r1 = (lane < 4) ? (5 + lane) : 0;
                    float acc1 = 0.0f;
                    #pragma unroll 4
                    for (int step = 0; step < 32; ++step) {
                        int d = (lane + step) & 31;
                        float xv = S.work.monoid_x[warp_id][r1][d];
                        acc1 = fmaf(xv, xv, acc1);
                    }
                    if (lane < 4) {
                        S.mx.m.mat[warp_id][4 + lane][4 + lane] = acc1 * step_w;
                    } else {
                        res_f = acc1;
                    }
                }
            }
            res_f = __shfl_sync(0xffffffffu, res_f, 4);
            __syncwarp(0xffffffffu);
            if (lane < 8) {
                S.mu_slots[dp][warp_id][lane] = S.warp_vec[warp_id][lane];
                for (int l = 0; l < 8; ++l) {
                    S.mx.m.mat[warp_id][lane][l] += lam_prior_row[l];
                }
            }
            __syncwarp(0xffffffffu);
            if (lane < 8) {
                for (int l = 0; l < 8; ++l) {
                    S.lam_slots[dp][warp_id][lane][l] = 0.5f * (S.mx.m.mat[warp_id][lane][l] + S.mx.m.mat[warp_id][l][lane]);
                }
            }
            if (lane == 0) {
                S.log_w_slots[dp][warp_id] -= 0.5f * res_f / fmaxf(sig2_8, 1e-3f);
            }
            __syncthreads();
            if (use_uncollapsed_octants && tid < 4) {
                float lw = S.log_w_slots[dp][tid];
                float mx_lw = lw;
                mx_lw = fmaxf(mx_lw, __shfl_xor_sync(0x0000000fu, mx_lw, 2));
                mx_lw = fmaxf(mx_lw, __shfl_xor_sync(0x0000000fu, mx_lw, 1));
                float ex = expf(lw - mx_lw);
                float sex = ex;
                sex += __shfl_xor_sync(0x0000000fu, sex, 2);
                sex += __shfl_xor_sync(0x0000000fu, sex, 1);
                float w_post = ex / sex;
                S.log_w_slots[dp][tid] = logf((w_post + 0.25f * eps_w) / (1.0f + eps_w));
            }
            __syncthreads();
        }

        // ========================================================================================
        // Phase 2: Drawer Routing & W_assoc
        // ========================================================================================
        if (tid < 32) {
            S.work.p2.q_ref[tid] = __ldg(&q_ref_all[bt * D_STATE + tid]);
        }
        __syncthreads();

        if (has_it && use_salience) {
            float qr = S.work.p2.q_ref[lane];
            for (int r = 0; r < 2; ++r) {
                int d = warp_id * 2 + r;
                float cs = warp_sum32(S.k_ref[d][lane] * qr);
                if (lane == 0) S.warp_vec[0][d] = cs;
            }
            __syncthreads();
        }

        if (tid == 0) {
            if (has_it) {
                if (!S.in_it_prev) {
                    for (int d = 0; d < K_CAB; ++d) S.it_loglik[d] = 0.0;
                }
                S.in_it_prev = 1;
                int any_occ = 0;
                for (int d = 0; d < K_CAB; ++d) {
                    if (S.drawer_handle[d] >= 0) { any_occ = 1; break; }
                }
                int d_it = S.last_explicit_drawer;
                if (use_salience) {
                    if (any_occ) {
                        double best_sc = -1e300;
                        int found = 0;
                        for (int d = 0; d < K_CAB; ++d) {
                            if (S.drawer_handle[d] >= 0) {
                                double sc = -(double)lam_rec * (double)(t - S.last_seen_t[d]) + (double)beta_cos * (double)S.warp_vec[0][d];
                                if (!found || sc > best_sc) {
                                    best_sc = sc;
                                    d_it = d;
                                    found = 1;
                                }
                            }
                        }
                    }
                } else {
                    if ((t > 0) && (!rst) && any_occ && S.was_it_prev) {
                        double best_ll = -1e300;
                        int found = 0;
                        for (int d = 0; d < K_CAB; ++d) {
                            if (S.drawer_handle[d] >= 0) {
                                if (!found || S.it_loglik[d] > best_ll) {
                                    best_ll = S.it_loglik[d];
                                    d_it = d;
                                    found = 1;
                                }
                            }
                        }
                    }
                }
                S.active_drawer = d_it;
            } else {
                S.in_it_prev = 0;
                int n_cl = S.n_cl;
                const int* chs_t = &chs_all[bt * H_STRIDE];
                for (int j = 0; j < n_cl; ++j) {
                    int hj = chs_t[j];
                    S.work.p2.ds_tmp[j] = (hj >= 0) ? assign_drawer_serial(S, hj, gamma, init_anchors) : 0;
                }
                if (n_cl >= 2) {
                    for (int i = 0; i < n_cl; ++i) {
                        if (chs_t[i] < 0) continue;
                        for (int j = i + 1; j < n_cl; ++j) {
                            if (chs_t[j] < 0) continue;
                            int di = S.work.p2.ds_tmp[i], dj = S.work.p2.ds_tmp[j];
                            S.w_assoc[di][dj] += 1.0f;
                            S.w_assoc[dj][di] += 1.0f;
                        }
                    }
                }
                int prim = S.prim;
                int d_sel = S.last_explicit_drawer;
                if (prim >= 0) {
                    int already_open = 0;
                    for (int d = 0; d < K_CAB; ++d) {
                        if (S.drawer_handle[d] == prim) { already_open = 1; break; }
                    }
                    d_sel = assign_drawer_serial(S, prim, gamma, init_anchors);
                    o_birth[bt] = already_open ? 0 : 1;
                }
                S.active_drawer = d_sel;
                S.last_explicit_drawer = d_sel;
                S.last_seen_t[d_sel] = t;
            }
            o_chosen[bt] = S.drawer_handle[S.active_drawer];
        }
        __syncthreads();

        // Update k_ref for explicit step across warp 0
        if (!has_it && warp_id == 0) {
            int d_sel = S.active_drawer;
            float qr = S.work.p2.q_ref[lane];
            if (!S.k_init[d_sel]) {
                S.k_ref[d_sel][lane] = qr;
                if (lane == 0) S.k_init[d_sel] = 1;
            } else {
                float kn = 0.7f * S.k_ref[d_sel][lane] + 0.3f * qr;
                float nrm = fmaxf(sqrtf(warp_sum32(kn * kn)), 1e-6f);
                S.k_ref[d_sel][lane] = kn / nrm;
            }
        }
        __syncthreads();

        // ========================================================================================
        // Phase 3: Reconsolidate (Congruent SPD CI omega=0.5) & Predict
        // ========================================================================================
        const int act = S.active_drawer;
        const float* al_t = &alpha_all[bt * 8];
        const float* eg_t = &erase_all[bt * 8];
        const float* pa_t = &panc_all[bt * 8 * 32];
        const float* ccb_t = use_cluster ? &ccb_all[bt * 8] : nullptr;
        const float* pcb_t = use_cluster ? &pcb_all[bt * 8 * 32] : nullptr;
        const float* phi_t = use_bilinear_coupling ? &phi_all[bt * 64] : nullptr;
        const float* psi_t = use_bilinear_coupling ? &psi_all[bt * 64] : nullptr;
        const float* el_t = use_bilinear_coupling ? &erase_logit_all[bt * 8] : nullptr;

        if (use_uncollapsed_octants) {
            // Warp 0: w_norm, has_assoc, oct_w, best_h, plus lam_x_agg/eta_x_agg into monoid_x[0]
            if (warp_id == 0) {
                if (lane < 8) {
                    float wt = (float)S.w_assoc[act][lane];
                    float wsum = wt;
                    wsum += __shfl_xor_sync(0x000000ffu, wsum, 4);
                    wsum += __shfl_xor_sync(0x000000ffu, wsum, 2);
                    wsum += __shfl_xor_sync(0x000000ffu, wsum, 1);
                    S.w_norm[lane] = wt / fmaxf(wsum, 1.0f);
                    if (lane == 0) S.has_assoc = (wsum > 0.0f) ? 1 : 0;
                }
                if (lane < 4) {
                    float lw = S.log_w_slots[act][lane];
                    float mx_lw = lw;
                    mx_lw = fmaxf(mx_lw, __shfl_xor_sync(0x0000000fu, mx_lw, 2));
                    mx_lw = fmaxf(mx_lw, __shfl_xor_sync(0x0000000fu, mx_lw, 1));
                    float ex = expf(lw - mx_lw);
                    float sex = ex;
                    sex += __shfl_xor_sync(0x0000000fu, sex, 2);
                    sex += __shfl_xor_sync(0x0000000fu, sex, 1);
                    float ow = ex / sex;
                    S.oct_w_save[lane] = ow; // oct_w
                    if (lane == 0) {
                        int bh = 0;
                        float bw = S.oct_w_save[0];
                        for (int h = 1; h < 4; ++h) {
                            if (S.oct_w_save[h] > bw) { bw = S.oct_w_save[h]; bh = h; }
                        }
                        S.best_h = bh;
                    }
                }
                __syncwarp(0xffffffffu);
                if (S.has_assoc && lane < 8) {
                    int k = lane;
                    float lam_x[8];
                    for (int l = 0; l < 8; ++l) lam_x[l] = 0.0f;
                    float eta_x = 0.0f;
                    for (int d = 0; d < 8; ++d) {
                        float wn = S.w_norm[d];
                        float eta_d = 0.0f;
                        for (int l = 0; l < 8; ++l) {
                            float lam_dkl = S.lam_slots[d][0][k][l];
                            lam_x[l] += wn * lam_dkl;
                            eta_d += lam_dkl * S.mu_slots[d][0][l];
                        }
                        eta_x += wn * eta_d;
                    }
                    for (int l = 0; l < 8; ++l) S.work.monoid_x[0][k][l] = lam_x[l];
                    S.work.monoid_x[0][8][k] = eta_x;
                }
            }
            __syncthreads();

            // Check-step SPD recording for o_lamd (lam_drawer = lam_slots[act][best_h])
            if (o_lamd != nullptr) {
                int slot = check_slot[t];
                if (slot >= 0 && tid < 64) {
                    int r = tid >> 3, c = tid & 7;
                    o_lamd[(slot * B + b) * 64 + tid] = S.lam_slots[act][S.best_h][r][c];
                }
            }

            // All 4 warps run Congruent SPD CI & hinv_oct_prev[warp_id] in parallel (m = warp_id)
            {
                int m = warp_id;
                if (lane < 8) {
                    int k = lane;
                    float mc = S.mu_slots[act][m][k];
                    S.warp_vec[m][k] = mc;
                    for (int l = 0; l < 8; ++l) {
                        S.mx.m.mat[m][k][l] = S.lam_slots[act][m][k][l];
                    }
                }
                __syncwarp(0xffffffffu);
                if (S.has_assoc) {
                    if (lane < 8) {
                        int k = lane;
                        float eta_c = 0.0f;
                        for (int l = 0; l < 8; ++l) {
                            eta_c += S.mx.m.mat[m][k][l] * S.warp_vec[m][l];
                        }
                        int pk = (k == 4 || k == 5) ? 1 : 0;
                        float d_k = (use_congruent_ci && pk) ? sqrtf(1.0f - ci_omega) : 1.0f;
                        float lam_eff_row[8];
                        for (int l = 0; l < 8; ++l) {
                            float lc = S.mx.m.mat[m][k][l];
                            int pl = (l == 4 || l == 5) ? 1 : 0;
                            float lam_xl = S.work.monoid_x[0][k][l];
                            if (use_congruent_ci) {
                                float d_l = pl ? sqrtf(1.0f - ci_omega) : 1.0f;
                                lam_eff_row[l] = d_k * lc * d_l + ((pk && pl) ? (ci_omega * lam_xl) : 0.0f);
                            } else {
                                float pm = (pk && pl) ? 0.5f : 0.0f;
                                lam_eff_row[l] = lc * (1.0f - (pk && pl ? 1.0f : 0.0f)) + pm * (lc + lam_xl);
                            }
                        }
                        for (int l = 0; l < 8; ++l) S.mx.m.mat2[m][k][l] = lam_eff_row[l];
                        float eta_xm = S.work.monoid_x[0][8][k];
                        if (use_congruent_ci) {
                            S.warp_vec2[m][k] = d_k * eta_c + (pk ? (ci_omega * eta_xm) : 0.0f);
                        } else {
                            float p_f = pk ? 1.0f : 0.0f;
                            S.warp_vec2[m][k] = eta_c * (1.0f - p_f) + 0.5f * (eta_c + eta_xm) * p_f;
                        }
                    }
                    __syncwarp(0xffffffffu);
                    if (lane < 8) {
                        int k = lane;
                        for (int l = 0; l < 8; ++l) {
                            float sym_le = use_congruent_ci
                                ? (0.5f * (S.mx.m.mat2[m][k][l] + S.mx.m.mat2[m][l][k]))
                                : S.mx.m.mat2[m][k][l];
                            S.mx.m.mat[m][k][l] = sym_le + ((k == l) ? damping : 0.0f);
                        }
                    }
                    __syncwarp(0xffffffffu);
                    if (use_congruent_ci) {
                        warp_chol8(S.mx.m.mat[m], S.mx.m.mat2[m], lane);
                        warp_chol8_solve_vec(S.mx.m.mat2[m], S.warp_vec2[m], S.warp_vec[m], lane);
                    } else {
                        warp_ldlt8(S.mx.m.mat[m], S.mx.m.mat2[m], S.warp_vec2[1], lane);
                        warp_ldlt8_solve_vec(S.mx.m.mat2[m], S.warp_vec2[1], S.warp_vec2[m], S.warp_vec[m], lane);
                    }
                    __syncwarp(0xffffffffu);
                } else {
                    if (lane < 8) {
                        for (int l = 0; l < 8; ++l) {
                            S.mx.m.mat[m][lane][l] += ((lane == l) ? damping : 0.0f);
                        }
                    }
                    __syncwarp(0xffffffffu);
                }
                if (lane < 8 && !use_salience) {
                    int first_it = has_it && (t == 0 || !S.was_it_prev);
                    if (first_it) S.warp_vec[m][lane] = 0.0f;
                }
                if (use_congruent_ci || !S.has_assoc) {
                    warp_chol8(S.mx.m.mat[m], S.mx.m.mat2[m], lane);
                    warp_chol8_inv(S.mx.m.mat2[m], S.hinv_oct_prev[m], lane);
                } else {
                    warp_ldlt8(S.mx.m.mat[m], S.mx.m.mat2[m], S.warp_vec2[1], lane);
                    warp_ldlt8_inv(S.mx.m.mat2[m], S.warp_vec2[1], S.hinv_oct_prev[m], lane);
                }
            }
            __syncthreads();

            // Select v_in_oct[m] & populate S.mx.xa if use_mid_xattn (S.mx.m is now free!)
            {
                int m = warp_id;
                float vin = (t == 0 || has_obs || rst) ? S.v_obs[lane] : S.v_oct_prev[m][lane];
                S.v_in_oct_prev[m][lane] = vin;
                __syncwarp(0xffffffffu);
                S.work.monoid_x[m][0][lane] = warp_apply_base_op_sh(&a0_T_all[bt * 1024], S.v_in_oct_prev[m], use_rms_transport, lane);
                for (int k = 1; k <= 8; ++k) S.work.monoid_x[m][k][lane] = 0.0f;
            }
            if (use_mid_xattn) {
                for (int base = 0; base < K_CAB; base += 4) {
                    int d = base + warp_id;
                    if (d < K_CAB) {
                        if (lane == 0) {
                            S.mx.xa.occ[d] = (S.drawer_handle[d] >= 0) ? 1 : 0;
                            S.mx.xa.valid[d] = 1;
                        }
                        if (lane < 16) {
                            float acc = 0.0f;
                            #pragma unroll
                            for (int k = 0; k < 8; ++k) acc = fmaf(__ldg(&xattn_wk[lane * 8 + k]), S.mu_slots[d][0][k], acc);
                            S.mx.xa.k[d][lane] = acc;
                        }
                        float accv = 0.0f;
                        #pragma unroll
                        for (int k = 0; k < 8; ++k) accv = fmaf(__ldg(&xattn_wv[lane * 8 + k]), S.mu_slots[d][0][k], accv);
                        S.mx.xa.v[d][lane] = accv;
                    }
                }
            }
            __syncthreads();

            // All 4 warps run monoid_x[warp_id] in parallel!
            {
                int m = warp_id;
                float r_in_m = sqrtf(warp_sum32(S.work.monoid_x[m][0][lane] * S.work.monoid_x[m][0][lane]) + 1e-6f);
                if (!use_mid_xattn) {
                    warp_monoid_stages_v118(
                        S.work.monoid_x[m], S.warp_vec[m],
                        al_t, eg_t, pa_t, ccb_t, pcb_t,
                        phi_t, psi_t, el_t,
                        torus_w, root_z, root_zt, root_w,
                        0, K_STAGES, use_cluster, final_sphere, use_bilinear_coupling, use_rms_transport, r_in_m, lane
                    );
                } else {
                    warp_monoid_stages_v118(
                        S.work.monoid_x[m], S.warp_vec[m],
                        al_t, eg_t, pa_t, ccb_t, pcb_t,
                        phi_t, psi_t, el_t,
                        torus_w, root_z, root_zt, root_w,
                        0, 4, use_cluster, 0, use_bilinear_coupling, 0, r_in_m, lane
                    );
                    float vh_mid = S.work.monoid_x[m][0][lane];
                    float qv = 0.0f;
                    int l16 = lane & 15;
                    for (int s = 0; s < 32; ++s) {
                        float vs = __shfl_sync(0xffffffffu, vh_mid, s);
                        qv = fmaf(__ldg(&xattn_wq_T[s * 16 + l16]), vs, qv);
                    }
                    float dot_d = 0.0f;
                    for (int j = 0; j < 16; ++j) {
                        float qj = __shfl_sync(0xffffffffu, qv, j);
                        if (lane < 8) dot_d = fmaf(qj, S.mx.xa.k[lane][j], dot_d);
                    }
                    if (lane < 8) {
                        int d = lane;
                        int val = S.mx.xa.valid[d];
                        float sc = val ? (dot_d * 0.25f) : -1e9f;
                        float mx_s = sc;
                        mx_s = fmaxf(mx_s, __shfl_xor_sync(0x000000ffu, mx_s, 4));
                        mx_s = fmaxf(mx_s, __shfl_xor_sync(0x000000ffu, mx_s, 2));
                        mx_s = fmaxf(mx_s, __shfl_xor_sync(0x000000ffu, mx_s, 1));
                        float ex = expf(sc - mx_s);
                        float sex = ex;
                        sex += __shfl_xor_sync(0x000000ffu, sex, 4);
                        sex += __shfl_xor_sync(0x000000ffu, sex, 2);
                        sex += __shfl_xor_sync(0x000000ffu, sex, 1);
                        int any_v = __any_sync(0x000000ffu, val != 0);
                        float aw = (any_v && val) ? (ex / sex) : 0.0f;
                        S.mx.xa.attn[m][d] = aw;
                        if (d == 0 && m == 0 && o_leak_num != nullptr) {
                            float l_sum = 0.0f, t_sum = 0.0f;
                            int any_u = 0;
                            for (int i = 0; i < 8; ++i) {
                                float a_i = S.mx.xa.attn[m][i];
                                t_sum += a_i;
                                if (!S.mx.xa.valid[i] && S.mx.xa.occ[i]) {
                                    any_u = 1;
                                    l_sum += a_i;
                                }
                            }
                            o_leak_num[t * B + b] = l_sum;
                            o_leak_den[t * B + b] = t_sum;
                            o_has_unsolved[t * B + b] = any_u ? 1 : 0;
                        }
                    }
                    __syncwarp(0xffffffffu);
                    float kbar_l = 0.0f;
                    if (lane < 16) {
                        for (int d = 0; d < 8; ++d) kbar_l = fmaf(S.mx.xa.attn[m][d], S.mx.xa.k[d][lane], kbar_l);
                    }
                    float ctx_v = 0.0f;
                    for (int d = 0; d < 8; ++d) ctx_v = fmaf(S.mx.xa.attn[m][d], S.mx.xa.v[d][lane], ctx_v);
                    S.work.monoid_x[m][0][lane] += gamma_attn * ctx_v;
                    int n_jcols = use_bilinear_coupling ? 8 : 4;
                    for (int k = 0; k < n_jcols; ++k) {
                        float jk = S.work.monoid_x[m][1 + k][lane];
                        float dq_k = 0.0f;
                        for (int s = 0; s < 32; ++s) {
                            float js = __shfl_sync(0xffffffffu, jk, s);
                            dq_k = fmaf(__ldg(&xattn_wq_T[s * 16 + l16]), js, dq_k);
                        }
                        if (lane >= 16) dq_k = 0.0f;
                        float d_ctx = 0.0f;
                        for (int d = 0; d < 8; ++d) {
                            float dk_lane = (lane < 16) ? (S.mx.xa.k[d][lane] - kbar_l) : 0.0f;
                            float ds_part = (lane < 16) ? (dq_k * dk_lane) : 0.0f;
                            ds_part += __shfl_xor_sync(0xffffffffu, ds_part, 8);
                            ds_part += __shfl_xor_sync(0xffffffffu, ds_part, 4);
                            ds_part += __shfl_xor_sync(0xffffffffu, ds_part, 2);
                            ds_part += __shfl_xor_sync(0xffffffffu, ds_part, 1);
                            float ds = __shfl_sync(0xffffffffu, ds_part, 0) * 0.25f;
                            float dw = ds * S.mx.xa.attn[m][d];
                            d_ctx = fmaf(dw, S.mx.xa.v[d][lane], d_ctx);
                        }
                        S.work.monoid_x[m][1 + k][lane] = jk + gamma_attn * d_ctx;
                    }
                    __syncwarp(0xffffffffu);
                    warp_monoid_stages_v118(
                        S.work.monoid_x[m], S.warp_vec[m],
                        al_t, eg_t, pa_t, ccb_t, pcb_t,
                        phi_t, psi_t, el_t,
                        torus_w, root_z, root_zt, root_w,
                        4, K_STAGES, use_cluster, final_sphere, use_bilinear_coupling, use_rms_transport, r_in_m, lane
                    );
                }

                float vh = S.work.monoid_x[m][0][lane];
                S.v_oct_prev[m][lane] = vh;
                for (int k = 0; k < 8; ++k) S.jac_oct_prev[m][k][lane] = S.work.monoid_x[m][1 + k][lane];
                int all_fin_m = __all_sync(0xffffffffu, isfinite(vh) != 0);
                if (lane == 0) S.warp_vec[0][m] = all_fin_m ? 1.0f : 0.0f;
            }
            __syncthreads();

            // Mixture v_hat_mix -> S.v_obs, w_eff -> S.oct_w_save[0..3], per-octant readout + MacKay var
            if (warp_id == 0) {
                if (lane < 4) {
                    S.oct_w_save[lane] = (S.oct_w_save[lane] + 0.25f * eps_w) / (1.0f + eps_w);
                }
                __syncwarp(0xffffffffu);
                float v_mix = 0.0f;
                for (int m = 0; m < 4; ++m) v_mix += S.oct_w_save[m] * S.v_oct_prev[m][lane];
                S.v_obs[lane] = v_mix;
                if (o_vhat_seq != nullptr) o_vhat_seq[bt * D_STATE + lane] = v_mix;
                float vhn = sqrtf(warp_sum32(v_mix * v_mix));
                int all_fin = (S.warp_vec[0][0] > 0.5f && S.warp_vec[0][1] > 0.5f && S.warp_vec[0][2] > 0.5f && S.warp_vec[0][3] > 0.5f) ? 1 : 0;
                if (lane == 0) {
                    o_vhat_norm[bt] = vhn;
                    o_vhat_fin[bt] = all_fin ? 1 : 0;
                }
                float vh_unit = v_mix / fmaxf(vhn, 1e-6f);
                float max_cos = -1e30f;
                for (int c = 0; c < 8; ++c) {
                    float cs = warp_sum32(vh_unit * __ldg(&proto_c[c * 32 + lane]));
                    if (cs > max_cos) max_cos = cs;
                }
                if (lane == 0) {
                    o_wall[bt] = (fmaxf(2.0f - 2.0f * max_cos, 0.0f) > 0.45f) ? 1 : 0;
                }
            }
            __syncthreads();

            // Parallel Readout + MacKay variance for all 4 octants (warp_id = m = 0..3)
            {
                int m = warp_id;
                float vhm = S.v_oct_prev[m][lane];
                for (int c = 0; c < 8; ++c) {
                    float lg = warp_sum32(__ldg(&readout_w[c * 32 + lane]) * vhm);
                    if (lane == 0) S.mx.m.mat[0][m][c] = lg + __ldg(&readout_b[c]);
                    float wc = __ldg(&w_out_eff[c * 32 + lane]);
                    float jl[8];
                    for (int k = 0; k < 8; ++k) jl[k] = warp_sum32(wc * S.jac_oct_prev[m][k][lane]);
                    if (lane == 0) {
                        float lv = 0.0f;
                        for (int k = 0; k < 8; ++k) {
                            float row_dot = 0.0f;
                            for (int l = 0; l < 8; ++l) row_dot = fmaf(S.hinv_oct_prev[m][k][l], jl[l], row_dot);
                            lv = fmaf(jl[k], row_dot, lv);
                        }
                        S.mx.m.mat[1][m][c] = fmaxf(lv, 0.0f);
                    }
                }
                if (m == 0) {
                    S.work.kv.h[lane] = warp_matvec32_T_sh(kv_in_wT, S.v_obs, lane);
                    float mg = warp_sum32(__ldg(&kv_mix_w[lane]) * S.v_obs[lane]) + kv_mix_b;
                    if (lane == 0) S.leak_f = 1.0f / (1.0f + expf(-mg));
                }
            }
            __syncthreads();
        } else {
            // Warp 0: softmax(log_w_slots[act]), w_norm, mu_cur, lam_eff, CI solve
            if (warp_id == 0) {
                if (lane < 8) {
                    float wt = (float)S.w_assoc[act][lane];
                    float wsum = wt;
                    wsum += __shfl_xor_sync(0x000000ffu, wsum, 4);
                    wsum += __shfl_xor_sync(0x000000ffu, wsum, 2);
                    wsum += __shfl_xor_sync(0x000000ffu, wsum, 1);
                    S.w_norm[lane] = wt / fmaxf(wsum, 1.0f);
                    if (lane == 0) S.has_assoc = (wsum > 0.0f) ? 1 : 0;
                }
                if (lane < 4) {
                    float lw = S.log_w_slots[act][lane];
                    float mx = lw;
                    mx = fmaxf(mx, __shfl_xor_sync(0x0000000fu, mx, 2));
                    mx = fmaxf(mx, __shfl_xor_sync(0x0000000fu, mx, 1));
                    float ex = expf(lw - mx);
                    float sex = ex;
                    sex += __shfl_xor_sync(0x0000000fu, sex, 2);
                    sex += __shfl_xor_sync(0x0000000fu, sex, 1);
                    float ow = ex / sex;
                    S.warp_vec[0][lane] = ow; // oct_w
                    if (lane == 0) {
                        int bh = 0;
                        float bw = S.warp_vec[0][0];
                        for (int h = 1; h < 4; ++h) {
                            if (S.warp_vec[0][h] > bw) { bw = S.warp_vec[0][h]; bh = h; }
                        }
                        S.best_h = bh;
                    }
                }
                __syncwarp(0xffffffffu);
                int bh = S.best_h;
                if (lane < 8) {
                    int k = lane;
                    float mc = 0.0f;
                    for (int h = 0; h < 4; ++h) mc += S.warp_vec[0][h] * S.mu_slots[act][h][k];
                    S.mu_cur[k] = mc;
                    for (int l = 0; l < 8; ++l) {
                        S.mx.m.mat[2][k][l] = S.lam_slots[act][bh][k][l]; // lam_cur in mat[2]
                    }
                }
                __syncwarp(0xffffffffu);
                if (S.has_assoc) {
                    if (lane < 8) {
                        int k = lane;
                        float lam_x[8];
                        for (int l = 0; l < 8; ++l) lam_x[l] = 0.0f;
                        float eta_x = 0.0f;
                        for (int d = 0; d < 8; ++d) {
                            float wn = S.w_norm[d];
                            float eta_d = 0.0f;
                            for (int l = 0; l < 8; ++l) {
                                float lam_dkl = S.lam_slots[d][0][k][l];
                                lam_x[l] += wn * lam_dkl;
                                eta_d += lam_dkl * S.mu_slots[d][0][l];
                            }
                            eta_x += wn * eta_d;
                        }
                        int pk = (k == 4 || k == 5) ? 1 : 0;
                        float d_k = (use_congruent_ci && pk) ? sqrtf(1.0f - ci_omega) : 1.0f;
                        for (int l = 0; l < 8; ++l) {
                            float lc = S.mx.m.mat[2][k][l];
                            int pl = (l == 4 || l == 5) ? 1 : 0;
                            float le;
                            if (use_congruent_ci) {
                                float d_l = pl ? sqrtf(1.0f - ci_omega) : 1.0f;
                                le = d_k * lc * d_l + ((pk && pl) ? (ci_omega * lam_x[l]) : 0.0f);
                            } else {
                                float pm = (pk && pl) ? 0.5f : 0.0f;
                                le = lc * (1.0f - (pk && pl ? 1.0f : 0.0f)) + pm * (lc + lam_x[l]);
                            }
                            S.mx.m.mat[1][k][l] = le; // lam_eff in mat[1]
                        }
                        S.warp_vec2[0][k] = eta_x;
                    }
                    __syncwarp(0xffffffffu);
                    if (lane < 8) {
                        int k = lane;
                        float eta_c = 0.0f;
                        for (int l = 0; l < 8; ++l) {
                            eta_c += S.mx.m.mat[2][k][l] * S.mu_cur[l];
                            if (use_congruent_ci) {
                                float sym_le = 0.5f * (S.mx.m.mat[1][k][l] + S.mx.m.mat[1][l][k]);
                                S.mx.m.mat[0][k][l] = sym_le + ((k == l) ? damping : 0.0f);
                            } else {
                                S.mx.m.mat[0][k][l] = S.mx.m.mat[1][k][l] + ((k == l) ? damping : 0.0f);
                            }
                        }
                        int pk = (k == 4 || k == 5) ? 1 : 0;
                        if (use_congruent_ci) {
                            float d_k = pk ? sqrtf(1.0f - ci_omega) : 1.0f;
                            S.warp_vec2[0][k] = d_k * eta_c + (pk ? (ci_omega * S.warp_vec2[0][k]) : 0.0f);
                        } else {
                            float p_f = pk ? 1.0f : 0.0f;
                            S.warp_vec2[0][k] = eta_c * (1.0f - p_f) + 0.5f * (eta_c + S.warp_vec2[0][k]) * p_f;
                        }
                    }
                    __syncwarp(0xffffffffu);
                    if (use_congruent_ci && lane < 8) {
                        for (int l = 0; l < 8; ++l) {
                            S.mx.m.mat[1][lane][l] = S.mx.m.mat[0][lane][l] - ((lane == l) ? damping : 0.0f);
                        }
                    }
                    __syncwarp(0xffffffffu);
                    if (use_congruent_ci) {
                        warp_chol8(S.mx.m.mat[0], S.mx.m.mat2[0], lane);
                        warp_chol8_solve_vec(S.mx.m.mat2[0], S.warp_vec2[0], S.mu_cur, lane);
                    } else {
                        warp_ldlt8(S.mx.m.mat[0], S.mx.m.mat2[0], S.warp_vec[1], lane);
                        warp_ldlt8_solve_vec(S.mx.m.mat2[0], S.warp_vec[1], S.warp_vec2[0], S.mu_cur, lane);
                    }
                    if (lane < 8) {
                        for (int l = 0; l < 8; ++l) S.mx.m.mat[2][lane][l] = S.mx.m.mat[1][lane][l];
                    }
                    __syncwarp(0xffffffffu);
                }
                if (lane < 8 && !use_salience) {
                    int first_it = has_it && (t == 0 || !S.was_it_prev);
                    if (first_it) S.mu_cur[lane] = 0.0f;
                }
                // Stash lam_cur into S.hinv_oct_prev[0] temporarily so Warp 1 computes hinv_cur in parallel with p3_monoid
                if (lane < 8) {
                    for (int l = 0; l < 8; ++l) S.hinv_oct_prev[0][lane][l] = S.mx.m.mat[2][lane][l];
                }
                float vin = (t == 0 || has_obs || rst) ? S.v_obs[lane] : S.v_oct_prev[0][lane];
                S.v_in_oct_prev[0][lane] = vin;
                __syncwarp(0xffffffffu);
                S.work.monoid_x[0][0][lane] = warp_apply_base_op_sh(&a0_T_all[bt * 1024], S.v_in_oct_prev[0], use_rms_transport, lane);
                for (int k = 1; k <= 8; ++k) S.work.monoid_x[0][k][lane] = 0.0f;
            }
            __syncthreads();

            if (o_lamd != nullptr) {
                int slot = check_slot[t];
                if (slot >= 0 && tid < 64) {
                    int r = tid >> 3, c = tid & 7;
                    int bh = S.best_h;
                    o_lamd[(slot * B + b) * 64 + tid] = use_congruent_ci ? S.mx.m.mat[2][r][c] : S.lam_slots[act][bh][r][c];
                }
            }

            if (use_mid_xattn) {
                if (xattn_unmasked) {
                    for (int base = 0; base < K_CAB; base += 4) {
                        int d = base + warp_id;
                        if (d < K_CAB) {
                            if (lane == 0) {
                                S.work.xa_wrap.xa.occ[d] = (S.drawer_handle[d] >= 0) ? 1 : 0;
                                S.work.xa_wrap.xa.valid[d] = 1;
                            }
                            if (lane < 16) {
                                float acc = 0.0f;
                                #pragma unroll
                                for (int k = 0; k < 8; ++k) acc = fmaf(__ldg(&xattn_wk[lane * 8 + k]), S.mu_slots[d][0][k], acc);
                                S.work.xa_wrap.xa.k[d][lane] = acc;
                            }
                            float accv = 0.0f;
                            #pragma unroll
                            for (int k = 0; k < 8; ++k) accv = fmaf(__ldg(&xattn_wv[lane * 8 + k]), S.mu_slots[d][0][k], accv);
                            S.work.xa_wrap.xa.v[d][lane] = accv;
                        }
                    }
                } else {
                    const float ld0 = 8.0f * logf(gamma);
                    for (int base = 0; base < K_CAB; base += 4) {
                        int d = base + warp_id;
                        if (d < K_CAB) {
                            int occ = (S.drawer_handle[d] >= 0) ? 1 : 0;
                            int is_self = (d == act) ? 1 : 0;
                            if (lane == 0) S.work.xa_wrap.xa.occ[d] = occ;
                            int val = 0;
                            if (occ && !is_self) {
                                if (lane < 8) {
                                    for (int l = 0; l < 8; ++l) {
                                        S.mx.m.mat[warp_id][lane][l] = 0.5f * (S.lam_slots[d][0][lane][l] + S.lam_slots[d][0][l][lane]);
                                    }
                                }
                                __syncwarp(0xffffffffu);
                                float tr_exc = 0.0f;
                                if (lane < 8) tr_exc = S.mx.m.mat[warp_id][lane][lane] - gamma;
                                float tr_sum = tr_exc;
                                tr_sum += __shfl_xor_sync(0x000000ffu, tr_sum, 4);
                                tr_sum += __shfl_xor_sync(0x000000ffu, tr_sum, 2);
                                tr_sum += __shfl_xor_sync(0x000000ffu, tr_sum, 1);
                                warp_chol8(S.mx.m.mat[warp_id], S.mx.m.mat2[warp_id], lane);
                                float ld_part = (lane < 8) ? 2.0f * logf(fmaxf(S.mx.m.mat2[warp_id][lane][lane], 1e-12f)) : 0.0f;
                                float ld_sum = ld_part;
                                ld_sum += __shfl_xor_sync(0x000000ffu, ld_sum, 4);
                                ld_sum += __shfl_xor_sync(0x000000ffu, ld_sum, 2);
                                ld_sum += __shfl_xor_sync(0x000000ffu, ld_sum, 1);
                                if (tr_sum > 1e-4f && (ld_sum - ld0) > 1e-4f) val = 1;
                            }
                            if (lane == 0) S.work.xa_wrap.xa.valid[d] = val;
                            if (lane < 16) {
                                float acc = 0.0f;
                                for (int k = 0; k < 8; ++k) acc = fmaf(__ldg(&xattn_wk[lane * 8 + k]), S.mu_slots[d][0][k], acc);
                                S.work.xa_wrap.xa.k[d][lane] = acc;
                            }
                            {
                                float acc = 0.0f;
                                for (int k = 0; k < 8; ++k) acc = fmaf(__ldg(&xattn_wv[lane * 8 + k]), S.mu_slots[d][0][k], acc);
                                S.work.xa_wrap.xa.v[d][lane] = acc;
                            }
                        }
                    }
                }
                __syncthreads();
            }

            if (warp_id == 0) {
                float r_in_c = sqrtf(warp_sum32(S.work.monoid_x[0][0][lane] * S.work.monoid_x[0][0][lane]) + 1e-6f);
                if (!use_mid_xattn) {
                    warp_monoid_stages_v118(
                        S.work.monoid_x[0], S.mu_cur,
                        al_t, eg_t, pa_t, ccb_t, pcb_t,
                        phi_t, psi_t, el_t,
                        torus_w, root_z, root_zt, root_w,
                        0, K_STAGES, use_cluster, final_sphere, use_bilinear_coupling, use_rms_transport, r_in_c, lane
                    );
                } else {
                    warp_monoid_stages_v118(
                        S.work.monoid_x[0], S.mu_cur,
                        al_t, eg_t, pa_t, ccb_t, pcb_t,
                        phi_t, psi_t, el_t,
                        torus_w, root_z, root_zt, root_w,
                        0, 4, use_cluster, 0, use_bilinear_coupling, 0, r_in_c, lane
                    );
                    {
                        float vh_mid = S.work.monoid_x[0][0][lane];
                        float qv = 0.0f;
                        int l16 = lane & 15;
                        for (int s = 0; s < 32; ++s) {
                            float vs = __shfl_sync(0xffffffffu, vh_mid, s);
                            qv = fmaf(__ldg(&xattn_wq_T[s * 16 + l16]), vs, qv);
                        }
                        if (lane < 16) S.work.xa_wrap.xa.q[lane] = qv;
                    }
                    __syncwarp(0xffffffffu);
                    if (lane < 8) {
                        int d = lane;
                        int val = S.work.xa_wrap.xa.valid[d];
                        float sc = -1e9f;
                        if (val) {
                            float dot = 0.0f;
                            for (int j = 0; j < 16; ++j) dot = fmaf(S.work.xa_wrap.xa.q[j], S.work.xa_wrap.xa.k[d][j], dot);
                            sc = dot * 0.25f;
                        }
                        float mx = sc;
                        mx = fmaxf(mx, __shfl_xor_sync(0x000000ffu, mx, 4));
                        mx = fmaxf(mx, __shfl_xor_sync(0x000000ffu, mx, 2));
                        mx = fmaxf(mx, __shfl_xor_sync(0x000000ffu, mx, 1));
                        float ex = expf(sc - mx);
                        float sex = ex;
                        sex += __shfl_xor_sync(0x000000ffu, sex, 4);
                        sex += __shfl_xor_sync(0x000000ffu, sex, 2);
                        sex += __shfl_xor_sync(0x000000ffu, sex, 1);
                        int any_v = __any_sync(0x000000ffu, val != 0);
                        float aw = (any_v && val) ? (ex / sex) : 0.0f;
                        S.work.xa_wrap.xa.attn[d] = aw;
                        if (d == 0) {
                            float l_sum = 0.0f, t_sum = 0.0f;
                            int any_u = 0;
                            for (int i = 0; i < 8; ++i) {
                                float a_i = S.work.xa_wrap.xa.attn[i];
                                t_sum += a_i;
                                if (!S.work.xa_wrap.xa.valid[i] && S.work.xa_wrap.xa.occ[i]) {
                                    any_u = 1;
                                    l_sum += a_i;
                                }
                            }
                            if (o_leak_num != nullptr) {
                                o_leak_num[t * B + b] = l_sum;
                                o_leak_den[t * B + b] = t_sum;
                                o_has_unsolved[t * B + b] = any_u ? 1 : 0;
                            }
                        }
                    }
                    __syncwarp(0xffffffffu);
                    if (lane < 16) {
                        float kb = 0.0f;
                        for (int d = 0; d < 8; ++d) kb = fmaf(S.work.xa_wrap.xa.attn[d], S.work.xa_wrap.xa.k[d][lane], kb);
                        S.work.xa_wrap.xa.kbar[lane] = kb;
                    }
                    __syncwarp(0xffffffffu);
                    float ctx_v = 0.0f;
                    for (int d = 0; d < 8; ++d) ctx_v = fmaf(S.work.xa_wrap.xa.attn[d], S.work.xa_wrap.xa.v[d][lane], ctx_v);
                    S.work.monoid_x[0][0][lane] += gamma_attn * ctx_v;
                    int n_jcols = use_bilinear_coupling ? 8 : 4;
                    for (int k = 0; k < n_jcols; ++k) {
                        float jk = S.work.monoid_x[0][1 + k][lane];
                        float dq_k = 0.0f;
                        int l16 = lane & 15;
                        for (int s = 0; s < 32; ++s) {
                            float js = __shfl_sync(0xffffffffu, jk, s);
                            dq_k = fmaf(__ldg(&xattn_wq_T[s * 16 + l16]), js, dq_k);
                        }
                        if (lane >= 16) dq_k = 0.0f;
                        float d_ctx = 0.0f;
                        for (int d = 0; d < 8; ++d) {
                            float dk_lane = (lane < 16) ? (S.work.xa_wrap.xa.k[d][lane] - S.work.xa_wrap.xa.kbar[lane]) : 0.0f;
                            float ds_part = (lane < 16) ? (dq_k * dk_lane) : 0.0f;
                            ds_part += __shfl_xor_sync(0xffffffffu, ds_part, 8);
                            ds_part += __shfl_xor_sync(0xffffffffu, ds_part, 4);
                            ds_part += __shfl_xor_sync(0xffffffffu, ds_part, 2);
                            ds_part += __shfl_xor_sync(0xffffffffu, ds_part, 1);
                            float ds = __shfl_sync(0xffffffffu, ds_part, 0) * 0.25f;
                            float dw = ds * S.work.xa_wrap.xa.attn[d];
                            d_ctx = fmaf(dw, S.work.xa_wrap.xa.v[d][lane], d_ctx);
                        }
                        S.work.monoid_x[0][1 + k][lane] = jk + gamma_attn * d_ctx;
                    }
                    __syncwarp(0xffffffffu);

                    warp_monoid_stages_v118(
                        S.work.monoid_x[0], S.mu_cur,
                        al_t, eg_t, pa_t, ccb_t, pcb_t,
                        phi_t, psi_t, el_t,
                        torus_w, root_z, root_zt, root_w,
                        4, K_STAGES, use_cluster, final_sphere, use_bilinear_coupling, use_rms_transport, r_in_c, lane
                    );
                }

                float vh = S.work.monoid_x[0][0][lane];
                S.v_oct_prev[0][lane] = vh;
                for (int k = 0; k < 8; ++k) S.jac_oct_prev[0][k][lane] = S.work.monoid_x[0][1 + k][lane];
                if (o_vhat_seq != nullptr) o_vhat_seq[bt * D_STATE + lane] = vh;

                float vhn = sqrtf(warp_sum32(vh * vh));
                int all_fin = __all_sync(0xffffffffu, isfinite(vh) != 0);
                if (lane == 0) {
                    o_vhat_norm[bt] = vhn;
                    o_vhat_fin[bt] = all_fin ? 1 : 0;
                }
                float vh_unit = vh / fmaxf(vhn, 1e-6f);
                float max_cos = -1e30f;
                for (int c = 0; c < 8; ++c) {
                    float cs = warp_sum32(vh_unit * __ldg(&proto_c[c * 32 + lane]));
                    if (cs > max_cos) max_cos = cs;
                }
                if (lane == 0) {
                    o_wall[bt] = (fmaxf(2.0f - 2.0f * max_cos, 0.0f) > 0.45f) ? 1 : 0;
                }
            } else if (warp_id == 1) {
                if (lane < 8) {
                    for (int l = 0; l < 8; ++l) {
                        S.mx.m.mat[1][lane][l] = S.hinv_oct_prev[0][lane][l] + ((lane == l) ? damping : 0.0f);
                    }
                }
                __syncwarp(0xffffffffu);
                if (use_congruent_ci) {
                    warp_chol8(S.mx.m.mat[1], S.mx.m.mat2[1], lane);
                    warp_chol8_inv(S.mx.m.mat2[1], S.hinv_oct_prev[0], lane);
                } else {
                    warp_ldlt8(S.mx.m.mat[1], S.mx.m.mat2[1], S.warp_vec[1], lane);
                    warp_ldlt8_inv(S.mx.m.mat2[1], S.warp_vec[1], S.hinv_oct_prev[0], lane);
                }
            }
            __syncthreads();

            if (warp_id == 0) {
                S.work.kv.h[lane] = warp_matvec32_T_sh(kv_in_wT, S.v_oct_prev[0], lane);
            } else if (warp_id == 1) {
                float vh = S.v_oct_prev[0][lane];
                for (int c = 0; c < 8; ++c) {
                    float lg = warp_sum32(__ldg(&readout_w[c * 32 + lane]) * vh);
                    if (lane == 0) S.l_raw[c] = lg + __ldg(&readout_b[c]);
                }
                float mg = warp_sum32(__ldg(&kv_mix_w[lane]) * vh) + kv_mix_b;
                if (lane == 0) S.leak_f = 1.0f / (1.0f + expf(-mg));
            } else {
                int w_off = (warp_id - 2) * 4;
                for (int r = 0; r < 4; ++r) {
                    int c = w_off + r;
                    float wc = __ldg(&w_out_eff[c * 32 + lane]);
                    float jl[8];
                    for (int k = 0; k < 8; ++k) jl[k] = warp_sum32(wc * S.jac_oct_prev[0][k][lane]);
                    if (lane == 0) {
                        float lv = 0.0f;
                        for (int k = 0; k < 8; ++k) {
                            float row_dot = 0.0f;
                            for (int l = 0; l < 8; ++l) row_dot = fmaf(S.hinv_oct_prev[0][k][l], jl[l], row_dot);
                            lv = fmaf(jl[k], row_dot, lv);
                        }
                        S.l_var[c] = fmaxf(lv, 0.0f);
                    }
                }
            }
            __syncthreads();
        }

        // 2-layer HybridKV pointer-tape update
        for (int li = 0; li < 2; ++li) {
            if (warp_id == 0) {
                float h_val = S.work.kv.h[lane];
                float mean = warp_sum32(h_val) * (1.0f / 32.0f);
                float diff = h_val - mean;
                float var = warp_sum32(diff * diff) * (1.0f / 32.0f);
                float inv_std = 1.0f / sqrtf(var + 1e-5f);
                float x = diff * inv_std * __ldg(&kv_ln1_w[li * 32 + lane]) + __ldg(&kv_ln1_b[li * 32 + lane]);
                float xp = (t == 0 || rst) ? 0.0f : S.kv_x_prev[li][lane];
                S.work.kv.x[lane] = x;
                S.work.kv.xp[lane] = xp;
                S.kv_x_prev[li][lane] = x;

                float g_dot = warp_sum32(__ldg(&kv_wg_w[li * 64 + lane]) * x + __ldg(&kv_wg_w[li * 64 + 32 + lane]) * xp);
                if (lane == 0) S.work.kv.t[0] = 1.0f / (1.0f + expf(-(g_dot + __ldg(&kv_wg_b[li]))));
            }
            __syncthreads();

            if (warp_id == 0) {
                S.work.kv.k[lane] = warp_matvec32_T_sh(&kv_wk_wT[li * 1024], S.work.kv.xp, lane);
            } else if (warp_id == 1) {
                S.work.kv.v[lane] = warp_matvec32_T_sh(&kv_wv_wT[li * 1024], S.work.kv.x, lane);
            } else if (warp_id == 2) {
                S.work.kv.q[lane] = warp_matvec32_T_sh(&kv_wq_wT[li * 1024], S.work.kv.x, lane);
            }
            __syncthreads();

            float q_l = S.work.kv.q[lane];
            for (int j = 0; j < 4; ++j) {
                int m = warp_id * 4 + j;
                float sc = warp_sum32(q_l * S.kv_k_tape[li][m][lane]) * inv_sqrt_kv;
                if (lane == 0) S.work.kv.scores[m] = sc + logf(fmaxf(S.kv_filled[li][m], 1e-8f));
            }
            __syncthreads();

            if (warp_id == 0 && lane < 16) {
                float sc = S.work.kv.scores[lane];
                float mx = sc;
                mx = fmaxf(mx, __shfl_xor_sync(0x0000ffffu, mx, 8));
                mx = fmaxf(mx, __shfl_xor_sync(0x0000ffffu, mx, 4));
                mx = fmaxf(mx, __shfl_xor_sync(0x0000ffffu, mx, 2));
                mx = fmaxf(mx, __shfl_xor_sync(0x0000ffffu, mx, 1));
                float ex = expf(sc - mx);
                float sex = ex;
                sex += __shfl_xor_sync(0x0000ffffu, sex, 8);
                sex += __shfl_xor_sync(0x0000ffffu, sex, 4);
                sex += __shfl_xor_sync(0x0000ffffu, sex, 2);
                sex += __shfl_xor_sync(0x0000ffffu, sex, 1);
                S.work.kv.scores[lane] = ex / sex;
            }
            __syncthreads();

            float kv_part = 0.0f;
            float g_t = S.work.kv.t[0];
            float k_l = S.work.kv.k[lane];
            float v_l = S.work.kv.v[lane];
            for (int j = 0; j < 4; ++j) {
                int m = warp_id * 4 + j;
                float a_m = S.work.kv.scores[m];
                kv_part = fmaf(a_m, S.kv_v_tape[li][m][lane], kv_part);
                float w_m = g_t * S.kv_ptr[li][m];
                float omw = 1.0f - w_m;
                S.kv_k_tape[li][m][lane] = S.kv_k_tape[li][m][lane] * omw + w_m * k_l;
                S.kv_v_tape[li][m][lane] = S.kv_v_tape[li][m][lane] * omw + w_m * v_l;
                if (lane == 0) S.kv_filled[li][m] = S.kv_filled[li][m] * omw + w_m;
            }
            S.work.kv.reduce[warp_id][lane] = kv_part;
            if (warp_id == 0 && lane < 16) {
                float p_cur = S.kv_ptr[li][lane];
                float p_prev = S.kv_ptr[li][(lane + 15) & 15];
                S.work.kv.q[lane] = (1.0f - g_t) * p_cur + g_t * p_prev;
            }
            __syncthreads();
            if (warp_id == 0) {
                if (lane < 16) S.kv_ptr[li][lane] = S.work.kv.q[lane];
                float kv_t = S.work.kv.reduce[0][lane] + S.work.kv.reduce[1][lane] + S.work.kv.reduce[2][lane] + S.work.kv.reduce[3][lane];
                S.work.kv.t[lane] = kv_t;
            }
            __syncthreads();

            if (warp_id == 0) {
                float wo = warp_matvec32_T_sh(&kv_wo_wT[li * 1024], S.work.kv.t, lane);
                float h_val = S.work.kv.h[lane] + wo;
                S.work.kv.h[lane] = h_val;

                float mean = warp_sum32(h_val) * (1.0f / 32.0f);
                float diff = h_val - mean;
                float var = warp_sum32(diff * diff) * (1.0f / 32.0f);
                float inv_std = 1.0f / sqrtf(var + 1e-5f);
                S.work.kv.x[lane] = diff * inv_std * __ldg(&kv_ln2_w[li * 32 + lane]) + __ldg(&kv_ln2_b[li * 32 + lane]);
            }
            __syncthreads();

            if (warp_id < 2) {
                int out_d = warp_id * 32 + lane;
                float acc = 0.0f;
                #pragma unroll 4
                for (int s = 0; s < 32; ++s) {
                    acc = fmaf(__ldg(&kv_ff1_wT[(li * 32 + s) * 64 + out_d]), S.work.kv.x[s], acc);
                }
                S.work.kv.ff[out_d] = 0.5f * acc * (1.0f + erff(acc * 0.70710678118654752440f));
            }
            __syncthreads();

            {
                int s_off = warp_id * 16;
                float acc = 0.0f;
                for (int s = 0; s < 16; ++s) {
                    acc = fmaf(__ldg(&kv_ff2_wT[(li * 64 + s_off + s) * 32 + lane]), S.work.kv.ff[s_off + s], acc);
                }
                S.work.kv.reduce[warp_id][lane] = acc;
            }
            __syncthreads();
            if (warp_id == 0) {
                S.work.kv.h[lane] += S.work.kv.reduce[0][lane] + S.work.kv.reduce[1][lane] + S.work.kv.reduce[2][lane] + S.work.kv.reduce[3][lane];
            }
            __syncthreads();
        }

        // kv_out + MacKay pi/8 calibration -> write double o_logits[b, t, 0..7]
        {
            float h_l = S.work.kv.h[lane];
            float mix_t = S.leak_f;
            for (int r = 0; r < 2; ++r) {
                int c = warp_id * 2 + r;
                float ko = warp_sum32(__ldg(&kv_out_w[c * 32 + lane]) * h_l);
                if (lane == 0) {
                    if (use_uncollapsed_octants) {
                        S.l_raw[c] = ko + __ldg(&kv_out_b[c]);
                    } else {
                        S.l_raw[c] += mix_t * (ko + __ldg(&kv_out_b[c]));
                    }
                }
            }
        }
        __syncthreads();
        if (use_uncollapsed_octants) {
            if (warp_id == 0) {
                int m = lane >> 3;
                int c = lane & 7;
                double zc = (double)S.mx.m.mat[0][m][c] + (double)S.leak_f * (double)S.l_raw[c];
                double z_sum = zc;
                z_sum += shfl_xor_f64(0xffffffffu, z_sum, 4);
                z_sum += shfl_xor_f64(0xffffffffu, z_sum, 2);
                z_sum += shfl_xor_f64(0xffffffffu, z_sum, 1);
                double z_bar = z_sum * 0.125;
                double var_c = fmax((double)S.mx.m.mat[1][m][c], 0.0);
                double scale = sqrt(1.0 + 0.39269908169872415481 * var_c); // pi / 8
                double l_oct = z_bar + (zc - z_bar) / scale;

                double mx_l = l_oct;
                mx_l = fmax(mx_l, shfl_xor_f64(0xffffffffu, mx_l, 4));
                mx_l = fmax(mx_l, shfl_xor_f64(0xffffffffu, mx_l, 2));
                mx_l = fmax(mx_l, shfl_xor_f64(0xffffffffu, mx_l, 1));
                double ex = exp(l_oct - mx_l);
                double sex = ex;
                sex += shfl_xor_f64(0xffffffffu, sex, 4);
                sex += shfl_xor_f64(0xffffffffu, sex, 2);
                sex += shfl_xor_f64(0xffffffffu, sex, 1);
                double lp = (l_oct - mx_l) - log(sex) + log((double)S.oct_w_save[m]);

                double* lp_sh = reinterpret_cast<double*>(S.work.monoid_x[0]);
                lp_sh[m * 8 + c] = lp;
                __syncwarp(0xffffffffu);
                if (lane < 8) {
                    double a0 = lp_sh[0 * 8 + lane];
                    double a1 = lp_sh[1 * 8 + lane];
                    double a2 = lp_sh[2 * 8 + lane];
                    double a3 = lp_sh[3 * 8 + lane];
                    double mxa = fmax(fmax(a0, a1), fmax(a2, a3));
                    o_logits[bt * 8 + lane] = mxa + log(exp(a0 - mxa) + exp(a1 - mxa) + exp(a2 - mxa) + exp(a3 - mxa));
                }
            }
            if (tid < 8) S.alpha_prev[tid] = __ldg(&al_t[tid]);
            if (tid == 0) S.best_h_prev = S.best_h;
        } else {
            if (tid < 8) {
                double z_bar = 0.0;
                for (int c = 0; c < 8; ++c) z_bar += (double)S.l_raw[c];
                z_bar *= 0.125;
                double zc = (double)S.l_raw[tid];
                double var_c = fmax((double)S.l_var[tid], 0.0);
                double scale = sqrt(1.0 + 0.39269908169872415481 * var_c); // pi / 8
                o_logits[bt * 8 + tid] = z_bar + (zc - z_bar) / scale;
                S.alpha_prev[tid] = __ldg(&al_t[tid]);
            }
        }
        if (tid == 0) S.was_it_prev = has_it;
        __syncthreads();
    }

    if (tid < 8) {
        o_drawer_final[b * 8 + tid] = S.drawer_handle[tid];
    }
}
"""


_TEST_KERNELS_SRC = r"""
extern "C" __global__ void test_chol8_batch_kernel(
    int N,
    const float* __restrict__ A_in,  // [N, 8, 8]
    const float* __restrict__ b_in,  // [N, 8]
    float* __restrict__ inv_out,     // [N, 8, 8]
    float* __restrict__ sol_out      // [N, 8]
) {
    int idx = blockIdx.x;
    if (idx >= N) return;
    int lane = threadIdx.x & 31;
    __shared__ float A[8][8];
    __shared__ float L[8][8];
    __shared__ float X[8][8];
    __shared__ float b[8];
    __shared__ float x[8];
    if (lane < 8) {
        b[lane] = b_in[idx * 8 + lane];
        for (int c = 0; c < 8; ++c) {
            A[lane][c] = A_in[idx * 64 + lane * 8 + c];
        }
    }
    __syncwarp(0xffffffffu);
    warp_chol8(A, L, lane);
    warp_chol8_inv(L, X, lane);
    warp_chol8_solve_vec(L, b, x, lane);
    if (lane < 8) {
        sol_out[idx * 8 + lane] = x[lane];
        for (int c = 0; c < 8; ++c) {
            inv_out[idx * 64 + lane * 8 + c] = X[lane][c];
        }
    }
}

extern "C" __global__ void test_monoid_batch_kernel(
    int N,
    int use_cluster,
    int final_sphere,
    const float* __restrict__ v0_in,     // [N, 32]
    const float* __restrict__ m_in,      // [N, 8]
    const float* __restrict__ alpha_in,  // [N, 8]
    const float* __restrict__ erase_in,  // [N, 8]
    const float* __restrict__ panc_in,   // [N, 8, 32]
    const float* __restrict__ ccb_in,    // [N, 8] or nullptr
    const float* __restrict__ pcb_in,    // [N, 8, 32] or nullptr
    const float* __restrict__ torus_w,   // [4, 16]
    const float* __restrict__ root_z,    // [4, 32, 32]
    const float* __restrict__ root_zt,   // [4, 32, 32]
    const float* __restrict__ root_w,    // [4, 16]
    float* __restrict__ v_out,           // [N, 32]
    float* __restrict__ j_out            // [N, 32, 8]
) {
    int idx = blockIdx.x;
    if (idx >= N) return;
    int lane = threadIdx.x & 31;
    __shared__ float m_s[8];
    __shared__ __align__(16) float x_sh[9][32];
    if (lane < 8) m_s[lane] = m_in[idx * 8 + lane];
    x_sh[0][lane] = v0_in[idx * 32 + lane];
    for (int k = 1; k <= 8; ++k) x_sh[k][lane] = 0.0f;
    __syncwarp(0xffffffffu);
    warp_monoid_stages(
        x_sh, m_s,
        &alpha_in[idx * 8],
        &erase_in[idx * 8],
        &panc_in[idx * 8 * 32],
        use_cluster ? &ccb_in[idx * 8] : nullptr,
        use_cluster ? &pcb_in[idx * 8 * 32] : nullptr,
        torus_w, root_z, root_zt, root_w,
        0, K_STAGES, use_cluster, final_sphere, lane
    );
    v_out[idx * 32 + lane] = x_sh[0][lane];
    for (int k = 0; k < 8; ++k) {
        j_out[idx * 256 + lane * 8 + k] = x_sh[1 + k][lane];
    }
}

extern "C" __global__ void test_monoid_bilinear_batch_kernel(
    int N,
    int use_cluster,
    int final_sphere,
    int use_bilinear,
    int use_rms_transport,
    const float* __restrict__ v0_in,          // [N, 32]
    const float* __restrict__ m_in,           // [N, 8]
    const float* __restrict__ alpha_in,       // [N, 8]
    const float* __restrict__ erase_in,       // [N, 8]
    const float* __restrict__ panc_in,        // [N, 8, 32]
    const float* __restrict__ ccb_in,         // [N, 8] or nullptr
    const float* __restrict__ pcb_in,         // [N, 8, 32] or nullptr
    const float* __restrict__ phi_in,         // [N, 8, 8] or nullptr
    const float* __restrict__ psi_in,         // [N, 8, 8] or nullptr
    const float* __restrict__ erase_logit_in, // [N, 8] or nullptr
    const float* __restrict__ torus_w,        // [4, 16]
    const float* __restrict__ root_z,         // [5, 32, 32]
    const float* __restrict__ root_zt,        // [4, 32, 32]
    const float* __restrict__ root_w,         // [4, 16]
    float* __restrict__ v_out,                // [N, 32]
    float* __restrict__ j_out                 // [N, 32, 8]
) {
    int idx = blockIdx.x;
    if (idx >= N) return;
    int lane = threadIdx.x & 31;
    __shared__ float m_s[8];
    __shared__ __align__(16) float x_sh[9][32];
    if (lane < 8) m_s[lane] = m_in[idx * 8 + lane];
    float v0_l = v0_in[idx * 32 + lane];
    float r_in = sqrtf(warp_sum32(v0_l * v0_l) + 1e-6f);
    x_sh[0][lane] = v0_l;
    for (int k = 1; k <= 8; ++k) x_sh[k][lane] = 0.0f;
    __syncwarp(0xffffffffu);
    warp_monoid_stages_v118(
        x_sh, m_s,
        &alpha_in[idx * 8],
        &erase_in[idx * 8],
        &panc_in[idx * 8 * 32],
        use_cluster ? &ccb_in[idx * 8] : nullptr,
        use_cluster ? &pcb_in[idx * 8 * 32] : nullptr,
        use_bilinear ? &phi_in[idx * 64] : nullptr,
        use_bilinear ? &psi_in[idx * 64] : nullptr,
        use_bilinear ? &erase_logit_in[idx * 8] : nullptr,
        torus_w, root_z, root_zt, root_w,
        0, K_STAGES, use_cluster, final_sphere, use_bilinear, use_rms_transport, r_in, lane
    );
    v_out[idx * 32 + lane] = x_sh[0][lane];
    for (int k = 0; k < 8; ++k) {
        j_out[idx * 256 + lane * 8 + k] = x_sh[1 + k][lane];
    }
}
"""


# ------------------------------------------------------------------------------------------------
# NVRTC (libnvrtc.so.13) + CUDA Driver API Binder
# ------------------------------------------------------------------------------------------------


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
    _chk(lib.nvrtcCreateProgram(ctypes.byref(prog), src_b, b"persistent_cabinet.cu", 0, None, None))
    try:
        opts = [
            f"--gpu-architecture={arch}".encode("utf-8"),
            b"--std=c++17",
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


def _get_cpp_ext():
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

void launch_persistent_cabinet(
    int64_t fn_ptr,
    int64_t stream_ptr,
    int grid_x,
    int block_x,
    const std::vector<int>& i_args,
    const std::vector<float>& f_args,
    const std::vector<int64_t>& p_args
) {
    if (i_args.size() != 14 || f_args.size() != 10 || p_args.size() != 61) {
        throw std::runtime_error("Unexpected arg count for persistent_cabinet_kernel");
    }
    int i0=i_args[0], i1=i_args[1], i2=i_args[2], i3=i_args[3], i4=i_args[4], i5=i_args[5], i6=i_args[6], i7=i_args[7], i8=i_args[8], i9=i_args[9], i10=i_args[10], i11=i_args[11], i12=i_args[12], i13=i_args[13];
    float f0=f_args[0], f1=f_args[1], f2=f_args[2], f3=f_args[3], f4=f_args[4], f5=f_args[5], f6=f_args[6], f7=f_args[7], f8=f_args[8], f9=f_args[9];
    void* ptrs[61];
    for (int k = 0; k < 61; ++k) ptrs[k] = reinterpret_cast<void*>(p_args[k]);

    void* args[85] = {
        &i0, &i1, &i2, &i3, &i4, &i5, &i6, &i7, &i8, &i9, &i10, &i11, &i12, &i13,
        &f0, &f1, &f2, &f3, &f4, &f5, &f6, &f7, &f8, &f9,
        &ptrs[0], &ptrs[1], &ptrs[2], &ptrs[3], &ptrs[4], &ptrs[5], &ptrs[6], &ptrs[7], &ptrs[8], &ptrs[9],
        &ptrs[10], &ptrs[11], &ptrs[12], &ptrs[13], &ptrs[14], &ptrs[15], &ptrs[16], &ptrs[17], &ptrs[18], &ptrs[19],
        &ptrs[20], &ptrs[21], &ptrs[22], &ptrs[23], &ptrs[24], &ptrs[25], &ptrs[26], &ptrs[27], &ptrs[28], &ptrs[29],
        &ptrs[30], &ptrs[31], &ptrs[32], &ptrs[33], &ptrs[34], &ptrs[35], &ptrs[36], &ptrs[37], &ptrs[38], &ptrs[39],
        &ptrs[40], &ptrs[41], &ptrs[42], &ptrs[43], &ptrs[44], &ptrs[45], &ptrs[46], &ptrs[47], &ptrs[48], &ptrs[49],
        &ptrs[50], &ptrs[51], &ptrs[52], &ptrs[53], &ptrs[54], &ptrs[55], &ptrs[56], &ptrs[57], &ptrs[58], &ptrs[59],
        &ptrs[60]
    };
    chk_cu(cuLaunchKernel(
        reinterpret_cast<CUfunction>(fn_ptr),
        grid_x, 1, 1,
        block_x, 1, 1,
        0,
        reinterpret_cast<CUstream>(stream_ptr),
        args,
        nullptr
    ), "cuLaunchKernel(persistent_cabinet_kernel)");
}

void launch_test_chol8(
    int64_t fn_ptr, int64_t stream_ptr, int N,
    int64_t A_ptr, int64_t b_ptr, int64_t inv_ptr, int64_t sol_ptr
) {
    void* pA = reinterpret_cast<void*>(A_ptr);
    void* pb = reinterpret_cast<void*>(b_ptr);
    void* pi = reinterpret_cast<void*>(inv_ptr);
    void* ps = reinterpret_cast<void*>(sol_ptr);
    void* args[5] = { &N, &pA, &pb, &pi, &ps };
    chk_cu(cuLaunchKernel(
        reinterpret_cast<CUfunction>(fn_ptr),
        N, 1, 1, 32, 1, 1, 0, reinterpret_cast<CUstream>(stream_ptr), args, nullptr
    ), "cuLaunchKernel(test_chol8)");
}

void launch_test_monoid(
    int64_t fn_ptr, int64_t stream_ptr, int N, int use_cluster, int final_sphere,
    const std::vector<int64_t>& ptrs_v
) {
    void* p[13];
    for (int k = 0; k < 13; ++k) p[k] = reinterpret_cast<void*>(ptrs_v[k]);
    void* args[16] = {
        &N, &use_cluster, &final_sphere,
        &p[0], &p[1], &p[2], &p[3], &p[4], &p[5], &p[6], &p[7], &p[8], &p[9], &p[10], &p[11], &p[12]
    };
    chk_cu(cuLaunchKernel(
        reinterpret_cast<CUfunction>(fn_ptr),
        N, 1, 1, 32, 1, 1, 0, reinterpret_cast<CUstream>(stream_ptr), args, nullptr
    ), "cuLaunchKernel(test_monoid)");
}

void launch_test_monoid_bilinear(
    int64_t fn_ptr, int64_t stream_ptr, int N, int use_cluster, int final_sphere,
    int use_bilinear, int use_rms_transport,
    const std::vector<int64_t>& ptrs_v
) {
    void* p[16];
    for (int k = 0; k < 16; ++k) p[k] = reinterpret_cast<void*>(ptrs_v[k]);
    void* args[21] = {
        &N, &use_cluster, &final_sphere, &use_bilinear, &use_rms_transport,
        &p[0], &p[1], &p[2], &p[3], &p[4], &p[5], &p[6], &p[7], &p[8], &p[9], &p[10], &p[11], &p[12], &p[13], &p[14], &p[15]
    };
    chk_cu(cuLaunchKernel(
        reinterpret_cast<CUfunction>(fn_ptr),
        N, 1, 1, 32, 1, 1, 0, reinterpret_cast<CUstream>(stream_ptr), args, nullptr
    ), "cuLaunchKernel(test_monoid_bilinear)");
}
"""
    _CPP_EXT = load_inline(
        name="imm_persistent_cabinet_v118b_ext",
        cpp_sources=[cpp_src],
        functions=[
            "load_cubin_module", "get_kernel_func", "launch_persistent_cabinet",
            "launch_test_chol8", "launch_test_monoid", "launch_test_monoid_bilinear",
        ],
        extra_include_paths=[inc_path],
        extra_ldflags=["-lcuda"],
        with_cuda=False,
    )
    return _CPP_EXT


def _get_kernels(dev: torch.device) -> tuple[Any, int, int, int, int]:
    maj, min_ = torch.cuda.get_device_capability(dev)
    arch = f"sm_{maj}{min_}"
    full_src = _CUDA_KERNEL_SRC + "\n" + _TEST_KERNELS_SRC
    hsh = hashlib.sha256(full_src.encode("utf-8")).hexdigest()[:16]
    key = (arch, hsh)
    if key in _MOD_CACHE:
        mod_ptr, fn_cab, fn_chol, fn_mon, fn_mon_bi = _MOD_CACHE[key]
        return _get_cpp_ext(), fn_cab, fn_chol, fn_mon, fn_mon_bi

    # Ensure primary CUDA context is initialized on `dev` before loading module
    _ = torch.empty(1, device=dev)
    ext = _get_cpp_ext()
    cubin = _compile_cubin_nvrtc(full_src, arch)
    mod_ptr = ext.load_cubin_module(cubin)
    fn_cab = ext.get_kernel_func(mod_ptr, "persistent_cabinet_kernel")
    fn_chol = ext.get_kernel_func(mod_ptr, "test_chol8_batch_kernel")
    fn_mon = ext.get_kernel_func(mod_ptr, "test_monoid_batch_kernel")
    fn_mon_bi = ext.get_kernel_func(mod_ptr, "test_monoid_bilinear_batch_kernel")
    _MOD_CACHE[key] = (mod_ptr, fn_cab, fn_chol, fn_mon, fn_mon_bi)
    return ext, fn_cab, fn_chol, fn_mon, fn_mon_bi


# ------------------------------------------------------------------------------------------------
# Model Constants & Real-Schur Precomputation
# ------------------------------------------------------------------------------------------------


def _real_schur_skew(g: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, float]:
    import scipy.linalg

    g64 = g.detach().double().cpu().numpy()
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
    resid = float(np.max(np.abs(z_new @ blk @ z_new.T - g64)))
    return torch.from_numpy(z_new), torch.from_numpy(w), resid


def get_model_plan(model: Any) -> dict[str, Any]:
    """Precompute and cache model algebra (real-Schur Q_root/w_root), HybridKV, XAttn, Riccati constants."""
    plan = _PLAN_CACHE.get(model)
    if plan is not None:
        return plan
    from imm_v1_11_1_stress.models import cayley_so
    from imm_v1_12_tournament.trunks_1_12 import _build_torus_generators

    dev = model.torus_theta.device
    dt = torch.float32
    k_st = int(model.k_stages)
    assert k_st == K_STAGES, f"Expected k_stages=8, got {k_st}"

    base_ops = cayley_so(model.base_skew.detach().float()).contiguous()
    gens = torch.cat(
        [_build_torus_generators(model.torus_theta.detach()), model.root_skew.detach() - model.root_skew.detach().transpose(-1, -2)],
        dim=0,
    ).float()

    torus_w = torch.zeros(4, 16, device=dev, dtype=dt)
    for k in range(4):
        for p in range(4):
            torus_w[k, 4 * k + p] = model.torus_theta[k, 4 * k + p].detach().float()

    zs, ws, res = [], [], 0.0
    for j in range(4, k_st):
        z, w, r = _real_schur_skew(gens[j])
        zs.append(z)
        ws.append(w)
        res = max(res, r)
    z64 = torch.stack(zs)
    w64 = torch.stack(ws)
    root_z = z64.to(device=dev, dtype=dt).contiguous()
    root_zt = z64.transpose(-1, -2).to(device=dev, dtype=dt).contiguous()
    root_w = w64.to(device=dev, dtype=dt).contiguous()
    # Algebraic Schur-chain matrices [5, 32, 32]: Z_4, Z_4^T Z_5, Z_5^T Z_6, Z_6^T Z_7, Z_7^T
    root_chain = torch.stack(
        [
            z64[0],
            z64[0].transpose(-1, -2) @ z64[1],
            z64[1].transpose(-1, -2) @ z64[2],
            z64[2].transpose(-1, -2) @ z64[3],
            z64[3].transpose(-1, -2),
        ],
        dim=0,
    ).to(device=dev, dtype=dt).contiguous()

    base_ops_T_flat = base_ops.transpose(-1, -2).reshape(N_OPS, D_STATE * D_STATE).contiguous()
    ab_orig = model.anchor_bank.detach().float()
    ab_schur = ab_orig.clone()
    ab_schur[:, 4:, :] = torch.einsum("nkd,kdl->nkl", ab_orig[:, 4:, :], root_z)
    anchor_bank_schur_flat = ab_schur.view(N_OPS, K_STAGES * D_STATE).contiguous()

    use_endomorphic = bool(getattr(model, "use_endomorphic", False))
    use_cluster = bool(
        getattr(model, "use_u1_sinks", False)
        or getattr(model, "use_cluster", False)
        or getattr(model, "use_meta_modes", False)
    )
    if use_cluster:
        pk_orig = model.P_km.detach().float()
        pk_schur = pk_orig.clone()
        pk_schur[:, 4:, :] = torch.einsum("mkd,kdl->mkl", pk_orig[:, 4:, :], root_z)
        p_km_schur_flat = pk_schur.view(4, K_STAGES * D_STATE).contiguous()
    else:
        p_km_schur_flat = None
    xattn_unmasked_default = int(hasattr(model, "use_u1_sinks") or hasattr(model, "use_vec_riccati"))

    if use_endomorphic:
        p_st = model.p_state().detach().to(device=dev, dtype=dt)
        tau = float((F.softplus(model.log_tau_read.detach()) + 0.1).item())
        readout_w = (p_st / tau).contiguous()
        readout_b = torch.zeros(N_STATES, device=dev, dtype=dt)
        w_out_eff = readout_w
        proto_c = F.normalize(p_st, p=2, dim=-1, eps=1e-6).contiguous()
    else:
        readout_w = model.readout.weight.detach().to(device=dev, dtype=dt).contiguous()
        readout_b = model.readout.bias.detach().to(device=dev, dtype=dt).contiguous()
        w_out_eff = readout_w
        proto_c = F.normalize(readout_w, p=2, dim=-1, eps=1e-6).contiguous()

    init_anchors = torch.tensor(
        [
            [0.0] * k_st,
            [0.6 if (j % 2 == 0) else -0.6 for j in range(k_st)],
            [0.6 if ((j // 2) % 2 == 0) else -0.6 for j in range(k_st)],
            [-0.6 if (j % 2 == 0) else 0.6 for j in range(k_st)],
        ],
        device=dev,
        dtype=dt,
    ).contiguous()

    # HybridKV packed weights
    kv_in_wT = model.kv_in.weight.detach().to(device=dev, dtype=dt).T.contiguous()
    kv_mix_w = model.kv_mix.weight.detach().to(device=dev, dtype=dt).view(D_STATE).contiguous()
    kv_mix_b = float(model.kv_mix.bias.detach().to(device=dev, dtype=dt).item())
    kv_out_w = model.kv_out.weight.detach().to(device=dev, dtype=dt).contiguous()
    kv_out_b = model.kv_out.bias.detach().to(device=dev, dtype=dt).contiguous()

    blks = model.kv_blocks
    kv_ln1_w = torch.stack([b.ln1.weight.detach().to(device=dev, dtype=dt) for b in blks]).contiguous()
    kv_ln1_b = torch.stack([b.ln1.bias.detach().to(device=dev, dtype=dt) for b in blks]).contiguous()
    kv_wg_w = torch.stack([b.w_g.weight.detach().to(device=dev, dtype=dt).view(64) for b in blks]).contiguous()
    kv_wg_b = torch.stack([b.w_g.bias.detach().to(device=dev, dtype=dt).view(()) for b in blks]).contiguous()
    kv_wk_wT = torch.stack([b.wk_tape.weight.detach().to(device=dev, dtype=dt).T for b in blks]).contiguous()
    kv_wv_wT = torch.stack([b.wv_tape.weight.detach().to(device=dev, dtype=dt).T for b in blks]).contiguous()
    kv_wq_wT = torch.stack([b.wq_tape.weight.detach().to(device=dev, dtype=dt).T for b in blks]).contiguous()
    kv_wo_wT = torch.stack([b.wo_kv.weight.detach().to(device=dev, dtype=dt).T for b in blks]).contiguous()
    kv_ln2_w = torch.stack([b.ln2.weight.detach().to(device=dev, dtype=dt) for b in blks]).contiguous()
    kv_ln2_b = torch.stack([b.ln2.bias.detach().to(device=dev, dtype=dt) for b in blks]).contiguous()
    kv_ff1_wT = torch.stack([b.ff1.weight.detach().to(device=dev, dtype=dt).T for b in blks]).contiguous()
    kv_ff2_wT = torch.stack([b.ff2.weight.detach().to(device=dev, dtype=dt).T for b in blks]).contiguous()

    # Optional XAttn weights
    if hasattr(model, "w_xattn_q"):
        xattn_wq_T = model.w_xattn_q.weight.detach().to(device=dev, dtype=dt).T.contiguous()
        xattn_wk = model.w_xattn_k.weight.detach().to(device=dev, dtype=dt).contiguous()
        xattn_wv = model.w_xattn_v.weight.detach().to(device=dev, dtype=dt).contiguous()
        gamma_attn = float(model.gamma_attn.detach().to(device=dev, dtype=dt).item())
    else:
        xattn_wq_T = torch.zeros(D_STATE, 16, device=dev, dtype=dt)
        xattn_wk = torch.zeros(16, K_STAGES, device=dev, dtype=dt)
        xattn_wv = torch.zeros(D_STATE, K_STAGES, device=dev, dtype=dt)
        gamma_attn = 0.0

    # Optional Riccati parameters
    if hasattr(model, "theta_q"):
        tq = model.theta_q.detach().to(device=dev, dtype=dt)
        q_sp = F.softplus(tq)
        if tq.numel() == K_STAGES or getattr(model, "use_static_riccati", False):
            riccati_mode_default = 1
            riccati_q_vec = (q_sp * q_sp).reshape(-1).expand(K_STAGES).contiguous()
            riccati_q_scalar = 0.0
        else:
            riccati_mode_default = 2
            riccati_q_vec = torch.zeros(K_STAGES, device=dev, dtype=dt)
            riccati_q_scalar = float(q_sp.item())
    else:
        riccati_mode_default = 0
        riccati_q_vec = torch.zeros(K_STAGES, device=dev, dtype=dt)
        riccati_q_scalar = 0.0

    # Optional v1.18 uncollapsed octant mixing, RMS transport, & bilinear coupling parameters
    use_uncollapsed = bool(getattr(model, "use_uncollapsed_octants", False))
    use_rms_transport = bool(getattr(model, "use_rms_transport", use_uncollapsed))
    eps_w = float(F.softplus(model.theta_w.detach().to(device=dev, dtype=dt)).item()) if hasattr(model, "theta_w") else 0.0
    use_bilinear = bool(getattr(model, "use_bilinear_coupling", False))
    if use_bilinear:
        if hasattr(model, "phi_u") and hasattr(model, "phi_v"):
            phi_mat = torch.einsum(
                "rka,ral->rkl",
                model.phi_u.detach().to(device=dev, dtype=dt),
                model.phi_v.detach().to(device=dev, dtype=dt),
            )
            psi_mat = torch.einsum(
                "rka,ral->rkl",
                model.psi_u.detach().to(device=dev, dtype=dt),
                model.psi_v.detach().to(device=dev, dtype=dt),
            )
            phi_bank_flat = phi_mat.reshape(N_OPS, K_STAGES * K_STAGES).contiguous()
            psi_bank_flat = psi_mat.reshape(N_OPS, K_STAGES * K_STAGES).contiguous()
        else:
            phi_bank_flat = model.phi_bank.detach().to(device=dev, dtype=dt).view(N_OPS, K_STAGES * K_STAGES).contiguous()
            psi_bank_flat = model.psi_bank.detach().to(device=dev, dtype=dt).view(N_OPS, K_STAGES * K_STAGES).contiguous()
    else:
        phi_bank_flat = None
        psi_bank_flat = None

    plan = {
        "dev": dev,
        "use_endomorphic": use_endomorphic,
        "use_cluster": use_cluster,
        "use_uncollapsed": use_uncollapsed,
        "use_rms_transport": use_rms_transport,
        "eps_w": eps_w,
        "use_bilinear": use_bilinear,
        "phi_bank_flat": phi_bank_flat,
        "psi_bank_flat": psi_bank_flat,
        "xattn_unmasked_default": xattn_unmasked_default,
        "base_ops_flat": base_ops.view(N_OPS, D_STATE * D_STATE).contiguous(),
        "base_ops_T_flat": base_ops_T_flat,
        "anchor_bank_schur_flat": anchor_bank_schur_flat,
        "p_km_schur_flat": p_km_schur_flat,
        "torus_w": torus_w.contiguous(),
        "root_z": root_z,
        "root_zt": root_zt,
        "root_chain": root_chain,
        "root_w": root_w,
        "schur_resid": res,
        "readout_w": readout_w,
        "readout_b": readout_b,
        "w_out_eff": w_out_eff,
        "proto_c": proto_c,
        "init_anchors": init_anchors,
        "kv_in_wT": kv_in_wT,
        "kv_mix_w": kv_mix_w,
        "kv_mix_b": kv_mix_b,
        "kv_out_w": kv_out_w,
        "kv_out_b": kv_out_b,
        "kv_ln1_w": kv_ln1_w,
        "kv_ln1_b": kv_ln1_b,
        "kv_wg_w": kv_wg_w,
        "kv_wg_b": kv_wg_b,
        "kv_wk_wT": kv_wk_wT,
        "kv_wv_wT": kv_wv_wT,
        "kv_wq_wT": kv_wq_wT,
        "kv_wo_wT": kv_wo_wT,
        "kv_ln2_w": kv_ln2_w,
        "kv_ln2_b": kv_ln2_b,
        "kv_ff1_wT": kv_ff1_wT,
        "kv_ff2_wT": kv_ff2_wT,
        "xattn_wq_T": xattn_wq_T,
        "xattn_wk": xattn_wk,
        "xattn_wv": xattn_wv,
        "gamma_attn": gamma_attn,
        "riccati_mode_default": riccati_mode_default,
        "riccati_q_vec": riccati_q_vec,
        "riccati_q_scalar": riccati_q_scalar,
    }
    _PLAN_CACHE[model] = plan
    return plan


# ------------------------------------------------------------------------------------------------
# Stage 1: Vectorized GPU Clause-Local Surface Parser & Batched GEMMs
# ------------------------------------------------------------------------------------------------


def parse_surface_gpu(tok: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pure-GPU strictly clause-local surface parser (zero host syncs, future_peek_max === 0.0).

    Returns:
      has_obs:   [B, T] int8
      has_it:    [B, T] int8
      primary_h: [B, T] int32
      n_clauses: [B, T] int32
      clause_hs: [B, T, 16] int32 (padded with -1)
    """
    b, t_len, l_len = tok.shape
    assert l_len <= 16, f"Expected clause length <= 16, got {l_len}"
    dev = tok.device
    has_obs = (tok == TOK_OBS).any(dim=-1).to(torch.int8).contiguous()
    has_it = (tok == TOK_IT).any(dim=-1).to(torch.int8).contiguous()

    is_h = (tok >= TOK_HANDLE_START) & (tok < TOK_HANDLE_START + N_HANDLES)
    hid = torch.where(is_h, tok - TOK_HANDLE_START, -1)
    eq = (hid.unsqueeze(-1) == hid.unsqueeze(-2)) & is_h.unsqueeze(-2)
    lower = torch.tril(torch.ones((l_len, l_len), dtype=torch.bool, device=dev), diagonal=-1)
    dup = (eq & lower).any(dim=-1)
    first = is_h & (~dup)
    n_clauses = first.sum(dim=-1).to(torch.int32).contiguous()

    rank = torch.cumsum(first.to(torch.int64), dim=-1) - 1
    slot_idx = torch.where(first, rank, 16)
    chs_pad = torch.full((b, t_len, 17), -1, dtype=torch.int32, device=dev)
    chs_pad.scatter_(2, slot_idx, hid.to(torch.int32))
    clause_hs = chs_pad[..., :16].contiguous()

    prev_ent = torch.zeros_like(is_h)
    prev_ent[..., 1:] = tok[..., :-1] == TOK_ENT_ID
    cand = is_h & prev_ent
    any_c = cand.any(dim=-1)
    idx_c = cand.to(torch.int8).argmax(dim=-1, keepdim=True)
    any_h = is_h.any(dim=-1)
    idx_h = is_h.to(torch.int8).argmax(dim=-1, keepdim=True)
    prim_c = hid.gather(-1, idx_c).squeeze(-1)
    prim_h = hid.gather(-1, idx_h).squeeze(-1)
    primary_h = torch.where(any_c, prim_c, torch.where(any_h, prim_h, -1)).to(torch.int32).contiguous()
    return has_obs, has_it, primary_h, n_clauses, clause_hs


def _resolve_arm_cfg(cfg_or_arm: dict[str, Any] | str, arm_or_gates: str | dict[str, Any] | None, gates: dict[str, Any] | None) -> tuple[str, dict[str, Any], bool, bool]:
    if isinstance(cfg_or_arm, str):
        arm_name = cfg_or_arm
        gates_d = arm_or_gates if isinstance(arm_or_gates, dict) else {}
    else:
        assert isinstance(arm_or_gates, str), "Expected arm_name after cfg dict"
        arm_name = arm_or_gates
        gates_d = gates if gates is not None else {}

    is_v117 = arm_name.startswith("H")
    is_v118 = arm_name.startswith("I")
    if is_v118:
        from imm_v1_18_core.cabinets_1_18 import _arm_cfg_dict as cfg_fn
    elif is_v117:
        from imm_v1_17_core.cabinets_1_17 import _arm_cfg_dict as cfg_fn
    else:
        from imm_v1_16_core.cabinets_1_16 import _arm_cfg_dict as cfg_fn
    cfg = cfg_fn(arm_name, gates_d)
    if not isinstance(cfg_or_arm, str):
        for k_over in (
            "gamma", "damping", "n_iters", "k_cab", "ci_omega",
            "use_salience", "use_riccati", "use_vec_riccati", "use_mid_xattn",
            "use_congruent_ci", "use_uncollapsed_octants", "use_bilinear_coupling",
            "use_rms_transport", "lambda_rec", "beta_cos",
        ):
            if k_over in cfg_or_arm:
                cfg[k_over] = cfg_or_arm[k_over]
    return arm_name, cfg, is_v117, is_v118


@torch.no_grad()
def run_o1_cabinet_cuda(
    model: Any,
    stream_tokens: torch.Tensor,
    reset_mask: torch.Tensor,
    qout_stats: dict[str, Any],
    cfg_or_arm: dict[str, Any] | str,
    arm_or_gates: str | dict[str, Any] | None = None,
    gates: dict[str, Any] | None = None,
    return_traces: bool = False,
    return_mode_entropy: bool = False,
    check_spd_steps: bool = True,
) -> dict[str, Any]:
    """Single Persistent Warp-Group-Per-Stream CUDA C++ Cabinet (strict IEEE FP32, zero accuracy loss)."""
    del return_mode_entropy
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    arm_name, cfg, is_v117, is_v118 = _resolve_arm_cfg(cfg_or_arm, arm_or_gates, gates)
    assert not bool(cfg.get("use_meta_modes", False)), "Persistent v1.17/v1.18 kernel targets 4-octant full-SPD arms"

    dev = stream_tokens.device
    assert dev.type == "cuda", "Persistent CUDA kernel requires CUDA tensors"
    dt = torch.float32
    b, t_len, _ = stream_tokens.shape
    k_cab = int(cfg["k_cab"])
    assert k_cab == K_CAB, f"Persistent kernel requires k_cab=8, got {k_cab}"
    gamma = float(cfg["gamma"])
    damping = float(cfg["damping"])
    n_iters = int(cfg["n_iters"])
    lam_rec = float(cfg["lambda_rec"])
    beta_cos = float(cfg["beta_cos"])
    ci_omega = float(cfg.get("ci_omega", 0.5))
    use_salience = int(bool(cfg["use_salience"]))
    use_riccati = int(bool(cfg.get("use_vec_riccati", cfg.get("use_riccati", False))))
    use_mid_xattn = int(bool(cfg["use_mid_xattn"]))
    use_congruent_ci = int(bool(cfg.get("use_congruent_ci", is_v117 or is_v118)))

    plan = get_model_plan(model)
    use_cluster = int(plan["use_cluster"])
    final_sphere = int(plan["use_endomorphic"])
    riccati_mode = int(plan["riccati_mode_default"]) if use_riccati else 0
    xattn_unmasked = int(plan["xattn_unmasked_default"]) if (is_v117 or is_v118) else 0
    use_uncollapsed = int(bool(cfg.get("use_uncollapsed_octants", plan["use_uncollapsed"])))
    use_bilinear = int(bool(cfg.get("use_bilinear_coupling", plan["use_bilinear"])))
    use_rms_transport = int(bool(cfg.get("use_rms_transport", plan["use_rms_transport"] if use_uncollapsed else False)))
    eps_w = float(plan["eps_w"]) if use_uncollapsed else 0.0

    p_out = qout_stats["p_out"].to(device=dev, dtype=dt).contiguous()
    sig2_8 = float(qout_stats.get("sigma2_8", 0.25))

    # ---------------- Stage 1: Up-front batched GEMMs + GPU Surface Parser ----------------
    has_obs_t, has_it_t, prim_t, n_cl_t, chs_t = parse_surface_gpu(stream_tokens)
    rst_t = reset_mask.to(device=dev, dtype=torch.int8).contiguous()

    # Encode clauses in chunks if B*T is huge (strictly clause-local, future_peek_max === 0.0)
    bt_tot = b * t_len
    if bt_tot <= 65536:
        v_all, u_all = model.encode_dual(stream_tokens)
    else:
        vs, us = [], []
        chunk_t = max(1, 65536 // max(b, 1))
        for t0 in range(0, t_len, chunk_t):
            vb, ub = model.encode_dual(stream_tokens[:, t0 : t0 + chunk_t])
            vs.append(vb)
            us.append(ub)
        v_all = torch.cat(vs, dim=1)
        u_all = torch.cat(us, dim=1)
    v_all = v_all.to(dtype=dt).contiguous()
    u_all = u_all.to(dtype=dt).contiguous()
    q_ref_all = F.normalize(0.5 * (v_all + u_all), p=2, dim=-1, eps=1e-6).contiguous()
    v_obs_norms = torch.linalg.vector_norm(v_all, dim=-1).mean(dim=0)

    u_flat = u_all.reshape(bt_tot, D_STATE)
    bw = torch.softmax(model.w_base(u_flat), dim=-1)
    # Direct flat cuBLAS GEMM into [B, T, 32_col, 32_row] (zero transpose copy!)
    a0_T_all = torch.matmul(bw, plan["base_ops_T_flat"]).view(b, t_len, D_STATE, D_STATE)
    alpha_all = torch.sigmoid(model.w_gate(u_flat)).view(b, t_len, K_STAGES).contiguous()
    erase_logit_raw = model.w_erase(u_flat)
    erase_all = torch.sigmoid(erase_logit_raw).view(b, t_len, K_STAGES).contiguous()
    aw = torch.softmax(model.w_anchor(u_flat), dim=-1)
    panc_all = torch.matmul(aw, plan["anchor_bank_schur_flat"]).view(b, t_len, K_STAGES, D_STATE).contiguous()

    if use_cluster:
        pi_m = torch.softmax(model.w_cluster(u_flat), dim=-1)
        ccb_all = torch.matmul(pi_m, model.C_m.detach().float()).view(b, t_len, K_STAGES).contiguous()
        pcb_all = torch.matmul(pi_m, plan["p_km_schur_flat"]).view(b, t_len, K_STAGES, D_STATE).contiguous()
        ccb_ptr = int(ccb_all.data_ptr())
        pcb_ptr = int(pcb_all.data_ptr())
    else:
        ccb_all = pcb_all = None
        ccb_ptr = 0
        pcb_ptr = 0

    if use_bilinear:
        phi_mix = torch.softmax(model.w_phi_mix(u_flat), dim=-1)
        phi_base = torch.matmul(phi_mix, plan["phi_bank_flat"]).view(b, t_len, K_STAGES, K_STAGES)
        phi_all = (torch.diag_embed(alpha_all) + phi_base).contiguous()
        psi_mix = torch.softmax(model.w_psi_mix(u_flat), dim=-1)
        psi_all = torch.matmul(psi_mix, plan["psi_bank_flat"]).view(b, t_len, K_STAGES, K_STAGES).contiguous()
        erase_logit_all = erase_logit_raw.view(b, t_len, K_STAGES).contiguous()
        phi_ptr = int(phi_all.data_ptr())
        psi_ptr = int(psi_all.data_ptr())
        erase_logit_ptr = int(erase_logit_all.data_ptr())
    else:
        phi_all = psi_all = erase_logit_all = None
        phi_ptr = psi_ptr = erase_logit_ptr = 0

    # Check-step slots
    check_idx = [t for t in range(t_len) if (t % max(1, t_len // 16) == 0 or t == t_len - 1)]
    check_slot_arr = [-1] * t_len
    for s_idx, t_idx in enumerate(check_idx):
        check_slot_arr[t_idx] = s_idx
    check_slot_t = torch.tensor(check_slot_arr, device=dev, dtype=torch.int32)
    n_check = len(check_idx)

    # Output buffers
    o_logits = torch.empty((b, t_len, N_STATES), device=dev, dtype=torch.float64)
    o_wall = torch.empty((b, t_len), device=dev, dtype=torch.int8)
    o_reset = torch.empty((b, t_len), device=dev, dtype=torch.int8)
    o_birth = torch.empty((b, t_len), device=dev, dtype=torch.int8)
    o_vhat_fin = torch.empty((b, t_len), device=dev, dtype=torch.int8)
    o_vhat_norm = torch.empty((b, t_len), device=dev, dtype=dt)
    o_chosen = torch.empty((b, t_len), device=dev, dtype=torch.int32)
    o_drawer_final = torch.empty((b, K_CAB), device=dev, dtype=torch.int32)

    if check_spd_steps and n_check > 0:
        o_lamd = torch.empty((n_check, b, K_STAGES, K_STAGES), device=dev, dtype=dt)
        o_lamd_ptr = int(o_lamd.data_ptr())
    else:
        o_lamd = None
        o_lamd_ptr = 0

    if use_mid_xattn:
        o_leak_num = torch.zeros((t_len, b), device=dev, dtype=dt)
        o_leak_den = torch.zeros((t_len, b), device=dev, dtype=dt)
        o_has_unsolved = torch.zeros((t_len, b), device=dev, dtype=torch.int8)
        leak_num_ptr = int(o_leak_num.data_ptr())
        leak_den_ptr = int(o_leak_den.data_ptr())
        has_unsolved_ptr = int(o_has_unsolved.data_ptr())
    else:
        o_leak_num = o_leak_den = o_has_unsolved = None
        leak_num_ptr = leak_den_ptr = has_unsolved_ptr = 0

    if return_traces:
        o_vhat_seq = torch.empty((b, t_len, D_STATE), device=dev, dtype=dt)
        vhat_seq_ptr = int(o_vhat_seq.data_ptr())
    else:
        o_vhat_seq = None
        vhat_seq_ptr = 0

    # ---------------- Stage 2: Launch Single Persistent CUDA C++ Kernel ----------------
    ext, fn_cab, _, _, _ = _get_kernels(dev)
    stream_ptr = int(torch.cuda.current_stream(dev).cuda_stream)

    i_args = [
        b, t_len, n_iters, use_salience, use_cluster, use_riccati, riccati_mode,
        use_mid_xattn, xattn_unmasked, use_congruent_ci, final_sphere,
        use_uncollapsed, use_bilinear, use_rms_transport,
    ]
    f_args = [
        gamma, damping, sig2_8, lam_rec, beta_cos,
        float(plan["riccati_q_scalar"]), float(plan["gamma_attn"]), float(plan["kv_mix_b"]), ci_omega,
        eps_w,
    ]
    p_args = [
        int(rst_t.data_ptr()), int(has_obs_t.data_ptr()), int(has_it_t.data_ptr()),
        int(prim_t.data_ptr()), int(n_cl_t.data_ptr()), int(chs_t.data_ptr()),
        int(v_all.data_ptr()), int(q_ref_all.data_ptr()), int(a0_T_all.data_ptr()),
        int(alpha_all.data_ptr()), int(erase_all.data_ptr()), int(panc_all.data_ptr()),
        ccb_ptr, pcb_ptr,
        phi_ptr, psi_ptr, erase_logit_ptr,
        int(plan["init_anchors"].data_ptr()), int(plan["torus_w"].data_ptr()),
        int(plan["root_chain"].data_ptr()), int(plan["root_zt"].data_ptr()), int(plan["root_w"].data_ptr()),
        int(p_out.data_ptr()), int(plan["w_out_eff"].data_ptr()),
        int(plan["readout_w"].data_ptr()), int(plan["readout_b"].data_ptr()),
        int(plan["proto_c"].data_ptr()), int(plan["riccati_q_vec"].data_ptr()),
        int(plan["xattn_wq_T"].data_ptr()), int(plan["xattn_wk"].data_ptr()), int(plan["xattn_wv"].data_ptr()),
        int(plan["kv_in_wT"].data_ptr()), int(plan["kv_mix_w"].data_ptr()),
        int(plan["kv_out_w"].data_ptr()), int(plan["kv_out_b"].data_ptr()),
        int(plan["kv_ln1_w"].data_ptr()), int(plan["kv_ln1_b"].data_ptr()),
        int(plan["kv_wg_w"].data_ptr()), int(plan["kv_wg_b"].data_ptr()),
        int(plan["kv_wk_wT"].data_ptr()), int(plan["kv_wv_wT"].data_ptr()),
        int(plan["kv_wq_wT"].data_ptr()), int(plan["kv_wo_wT"].data_ptr()),
        int(plan["kv_ln2_w"].data_ptr()), int(plan["kv_ln2_b"].data_ptr()),
        int(plan["kv_ff1_wT"].data_ptr()), int(plan["kv_ff2_wT"].data_ptr()),
        int(check_slot_t.data_ptr()),
        int(o_logits.data_ptr()), int(o_wall.data_ptr()), int(o_reset.data_ptr()),
        int(o_birth.data_ptr()), int(o_vhat_fin.data_ptr()), int(o_vhat_norm.data_ptr()),
        int(o_chosen.data_ptr()), int(o_drawer_final.data_ptr()),
        o_lamd_ptr, leak_num_ptr, leak_den_ptr, has_unsolved_ptr, vhat_seq_ptr,
    ]

    ext.launch_persistent_cabinet(fn_cab, stream_ptr, b, 128, i_args, f_args, p_args)

    # ---------------- Finalize Diagnostics ----------------
    cond_means: list[float] = []
    cond_maxs: list[float] = []
    eig_mins: list[float] = []
    nan_inf_count = 0
    if check_spd_steps and o_lamd is not None:
        evals = torch.linalg.eigvalsh(0.5 * (o_lamd + o_lamd.transpose(-1, -2)))  # [N_CHECK, B, 8]
        vfin_chk = o_vhat_fin[:, check_idx].all(dim=0)  # [N_CHECK]
        ev_fin = torch.isfinite(evals).reshape(n_check, -1).all(dim=-1)
        nan_inf_count = int((~(ev_fin & vfin_chk)).sum().item())
        eig_mins = evals.amin(dim=(1, 2)).cpu().numpy().tolist()
        conds = evals[..., -1] / evals[..., 0].clamp_min(1e-8)
        cond_means = conds.mean(dim=-1).cpu().numpy().tolist()
        cond_maxs = conds.amax(dim=-1).cpu().numpy().tolist()

    if use_mid_xattn and o_leak_num is not None:
        any_u_t = o_has_unsolved.bool().any(dim=1)
        leak_t = torch.where(any_u_t, o_leak_num.sum(dim=1) / o_leak_den.sum(dim=1).clamp_min(1.0), 0.0)
        leak_max = float(leak_t.max().item()) if t_len > 0 else 0.0
    else:
        leak_max = 0.0

    # O(1) recurrent state bytes (matching reference CabinetStateO1 + StreamingKVStateO1 accounting)
    kv_bytes = 2 * (D_KV * 4 + M_KV * D_KV * 4 * 2 + M_KV * 4 * 2)
    if is_v118 or is_v117:
        o1_state_bytes = (
            k_cab * 4 * K_STAGES * 4
            + k_cab * 4 * K_STAGES * K_STAGES * 4
            + k_cab * 4 * 4
            + k_cab * K_STAGES * 4
            + k_cab * D_STATE * 4
            + k_cab * 8 * 2
            + k_cab * 1
            + k_cab * k_cab * 8
            + k_cab * 8
            + 1
            + 8 * 2
            + kv_bytes
        )
        if is_v118:
            o1_state_bytes += 4 * D_STATE * 4 * 2 + 4 * D_STATE * K_STAGES * 4 + 4 * K_STAGES * K_STAGES * 4
    else:
        o1_state_bytes = (
            k_cab * 8 * K_STAGES * 4
            + k_cab * 4 * K_STAGES * K_STAGES * 4
            + k_cab * 8 * K_STAGES * 4
            + k_cab * 8 * 4
            + k_cab * 8 * D_STATE * 4
            + k_cab * K_STAGES * 4
            + k_cab * D_STATE * 4
            + k_cab * 8 * 2
            + k_cab * 1
            + k_cab * k_cab * 8
            + k_cab * 8
            + 1
            + 8 * 2
            + kv_bytes
        )

    out: dict[str, Any] = {
        "logits": o_logits.cpu().numpy(),
        "o1_state_bytes": int(o1_state_bytes),
        "cond_lambda_mean": float(np.mean(cond_means)) if cond_means else 1.0,
        "cond_lambda_max": float(np.max(cond_maxs)) if cond_maxs else 1.0,
        "min_eig_lambda": float(np.min(eig_mins)) if eig_mins else gamma,
        "nan_inf_count": int(nan_inf_count),
        "unsolved_cabinet_attn_leak_frac": float(leak_max),
        "mode_entropy_mean": 0.0,
        "v_obs_norm_mean": float(v_obs_norms.mean().item()) if t_len > 0 else 0.0,
        "v_hat_norm_mean": float(o_vhat_norm.mean().item()) if t_len > 0 else 0.0,
        "wall_collisions": o_wall.bool().cpu().numpy(),
        "reset_events": o_reset.bool().cpu().numpy(),
        "phantom_birth_events": o_birth.bool().cpu().numpy(),
    }
    if return_traces:
        out["chosen_handle_trace"] = o_chosen.to(torch.int64).cpu().numpy()
        out["drawer_handle_final"] = o_drawer_final.to(torch.int64).cpu().numpy()
        out["v_hat_seq"] = o_vhat_seq
        out["v_seq_obs"] = v_all.clone()
    return out


# ------------------------------------------------------------------------------------------------
# Unit Test Helpers (Cholesky 8x8 & Monoid + Jacobian)
# ------------------------------------------------------------------------------------------------


@torch.no_grad()
def unit_test_chol8(a_mat: torch.Tensor, b_vec: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    dev = a_mat.device
    a_c = a_mat.float().contiguous()
    b_c = b_vec.float().contiguous()
    n = a_c.shape[0]
    inv_out = torch.empty_like(a_c)
    sol_out = torch.empty_like(b_c)
    ext, _, fn_chol, _, _ = _get_kernels(dev)
    stream_ptr = int(torch.cuda.current_stream(dev).cuda_stream)
    ext.launch_test_chol8(fn_chol, stream_ptr, n, int(a_c.data_ptr()), int(b_c.data_ptr()), int(inv_out.data_ptr()), int(sol_out.data_ptr()))
    return inv_out, sol_out


@torch.no_grad()
def unit_test_monoid(
    model: Any,
    v0: torch.Tensor,
    m: torch.Tensor,
    alpha: torch.Tensor,
    erase_g: torch.Tensor,
    p_anc: torch.Tensor,
    c_cb: torch.Tensor | None = None,
    p_cb: torch.Tensor | None = None,
    theta_0: torch.Tensor | None = None,
    phi: torch.Tensor | None = None,
    psi: torch.Tensor | None = None,
    erase_logit: torch.Tensor | None = None,
    use_rms_transport: bool | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    del theta_0
    dev = v0.device
    plan = get_model_plan(model)
    n = v0.shape[0]
    v0_c = v0.float().contiguous()
    m_c = m.float().contiguous()
    al_c = alpha.float().contiguous()
    eg_c = erase_g.float().contiguous()
    pa_c = p_anc.float().clone()
    pa_c[:, 4:, :] = torch.einsum("nkd,kdl->nkl", pa_c[:, 4:, :], plan["root_z"])
    pa_c = pa_c.contiguous()
    use_c = int(plan["use_cluster"] and c_cb is not None and p_cb is not None)
    ccb_ptr = int(c_cb.float().contiguous().data_ptr()) if use_c else 0
    if use_c:
        pcb_c = p_cb.float().clone()
        pcb_c[:, 4:, :] = torch.einsum("nkd,kdl->nkl", pcb_c[:, 4:, :], plan["root_z"])
        pcb_c = pcb_c.contiguous()
        pcb_ptr = int(pcb_c.data_ptr())
    else:
        pcb_ptr = 0
    v_out = torch.empty_like(v0_c)
    j_out = torch.empty((n, D_STATE, K_STAGES), device=dev, dtype=torch.float32)
    ext, _, _, fn_mon, fn_mon_bi = _get_kernels(dev)
    stream_ptr = int(torch.cuda.current_stream(dev).cuda_stream)
    is_bi = int(plan["use_bilinear"] and phi is not None and psi is not None and erase_logit is not None)
    use_rms = int(plan["use_rms_transport"] if use_rms_transport is None else use_rms_transport)
    if is_bi or use_rms:
        if is_bi:
            assert phi is not None and psi is not None and erase_logit is not None
            phi_c = phi.float().contiguous()
            psi_c = psi.float().contiguous()
            el_c = erase_logit.float().contiguous()
            phi_ptr, psi_ptr, el_ptr = int(phi_c.data_ptr()), int(psi_c.data_ptr()), int(el_c.data_ptr())
        else:
            phi_ptr = psi_ptr = el_ptr = 0
        ptrs = [
            int(v0_c.data_ptr()), int(m_c.data_ptr()), int(al_c.data_ptr()), int(eg_c.data_ptr()),
            int(pa_c.data_ptr()), ccb_ptr, pcb_ptr,
            phi_ptr, psi_ptr, el_ptr,
            int(plan["torus_w"].data_ptr()), int(plan["root_chain"].data_ptr()),
            int(plan["root_zt"].data_ptr()), int(plan["root_w"].data_ptr()),
            int(v_out.data_ptr()), int(j_out.data_ptr()),
        ]
        ext.launch_test_monoid_bilinear(fn_mon_bi, stream_ptr, n, use_c, int(plan["use_endomorphic"]), is_bi, use_rms, ptrs)
    else:
        ptrs = [
            int(v0_c.data_ptr()), int(m_c.data_ptr()), int(al_c.data_ptr()), int(eg_c.data_ptr()),
            int(pa_c.data_ptr()), ccb_ptr, pcb_ptr,
            int(plan["torus_w"].data_ptr()), int(plan["root_chain"].data_ptr()),
            int(plan["root_zt"].data_ptr()), int(plan["root_w"].data_ptr()),
            int(v_out.data_ptr()), int(j_out.data_ptr()),
        ]
        ext.launch_test_monoid(fn_mon, stream_ptr, n, use_c, int(plan["use_endomorphic"]), ptrs)
    return v_out, j_out


__all__ = [
    "get_model_plan",
    "parse_surface_gpu",
    "run_o1_cabinet_cuda",
    "unit_test_chol8",
    "unit_test_monoid",
]
