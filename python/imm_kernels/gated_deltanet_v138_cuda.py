"""Multi-GPU Safe Segment-Checkpointed IEEE FP32 Forward + Backward CUDA Kernel for GatedDeltaNet (v1.38).

Strict Governance:
  * Strict IEEE FP32 (allow_tf32=False, zero fast-math flags or intrinsics).
  * NVRTC runtime CUBIN compilation targeting current GPU arch (sm_86 / sm_120 / etc.).
  * Keyed by (dev_idx, arch, hsh) with all cuModuleLoadData / cuLaunchKernel calls
    explicitly bound under `with torch.cuda.device(dev):` for multi-GPU safety.
  * Deterministic fixed-tree reductions over d_h = 16 -> 0.0 repeat bwd diff.
  * Segment checkpointing with stride C in {8, 16, 32} (default 16).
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
from typing import Any

import torch
import torch.nn.functional as F

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

D_HEAD = 16

_CPP_EXT: Any = None
_MOD_CACHE: dict[tuple[int, str, str], dict[str, int]] = {}


def enforce_strict_fp32() -> None:
    """Enforce strict IEEE FP32 across CUDA matmul and cuDNN convolutions."""
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def reference_gated_deltanet_step(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    alpha: torch.Tensor,
    beta: torch.Tensor,
    valid_blk: torch.Tensor,
    init_state: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pure-PyTorch reference matching GatedDeltaNetBlockExt recurrence."""
    b, t_len, n_head, d_h = q.shape
    assert d_h == D_HEAD, f"Expected d_h={D_HEAD}, got {d_h}"
    state = (
        torch.zeros(b, n_head, d_h, d_h, device=q.device, dtype=q.dtype)
        if init_state is None
        else init_state
    )
    all_valid = bool(valid_blk.all())
    q_l = q.unbind(1)
    k_l = k.unbind(1)
    v_l = v.unbind(1)
    a_l = alpha.reshape(b, t_len, n_head, 1).unbind(1)
    b_l = beta.reshape(b, t_len, n_head, 1).unbind(1)
    val_l = valid_blk.unbind(1) if not all_valid else None

    outs = []
    for t in range(t_len):
        k_t, v_t, q_t = k_l[t], v_l[t], q_l[t]
        a_t, b_t = a_l[t], b_l[t]
        sk = torch.matmul(state, k_t.unsqueeze(-1)).squeeze(-1)
        upd = b_t * v_t - (a_t * b_t) * sk
        state_new = a_t.unsqueeze(-1) * state + upd.unsqueeze(-1) * k_t.unsqueeze(-2)
        if val_l is not None:
            state = torch.where(val_l[t].view(b, 1, 1, 1), state_new, state)
        else:
            state = state_new
        o_t = torch.matmul(state, q_t.unsqueeze(-1)).squeeze(-1) * 0.25
        outs.append(o_t)
    return torch.stack(outs, dim=1), state


_GDN_CUDA_SRC = r"""
#define D_HEAD 16

__device__ __forceinline__ float seg16_sum(float val) {
    val += __shfl_xor_sync(0xffffffffu, val, 8);
    val += __shfl_xor_sync(0xffffffffu, val, 4);
    val += __shfl_xor_sync(0xffffffffu, val, 2);
    val += __shfl_xor_sync(0xffffffffu, val, 1);
    return val;
}

extern "C" __global__ void gdn_fwd_kernel(
    int B, int T, int H, int ckpt_stride, int num_chunks, int has_init, int save_ckpt_flag,
    const float* __restrict__ q_all,
    const float* __restrict__ k_all,
    const float* __restrict__ v_all,
    const float* __restrict__ alpha_all,
    const float* __restrict__ beta_all,
    const unsigned char* __restrict__ valid_blk,
    const float* __restrict__ init_state,
    float* __restrict__ out_seq,
    float* __restrict__ state_T,
    float* __restrict__ ckpt_buf
) {
    int bh = blockIdx.x;
    if (bh >= B * H) return;
    int b = bh / H;
    int h = bh - b * H;
    int tid = threadIdx.x;
    int row = tid >> 4;
    int col = tid & 15;

    __shared__ float sh_q[D_HEAD];
    __shared__ float sh_k[D_HEAD];
    __shared__ float sh_v[D_HEAD];
    __shared__ float sh_alpha;
    __shared__ float sh_beta;
    __shared__ int sh_valid;

    float s_ij = has_init ? init_state[bh * 256 + tid] : 0.0f;

    for (int t = 0; t < T; ++t) {
        if (save_ckpt_flag && (t % ckpt_stride) == 0) {
            int ch = t / ckpt_stride;
            ckpt_buf[(bh * num_chunks + ch) * 256 + tid] = s_ij;
        }

        int bt_h = (b * T + t) * H + h;
        int vec_base = bt_h * D_HEAD;
        if (tid < D_HEAD) {
            sh_q[tid] = q_all[vec_base + tid];
            sh_k[tid] = k_all[vec_base + tid];
            sh_v[tid] = v_all[vec_base + tid];
        }
        if (tid == 0) {
            sh_alpha = alpha_all[bt_h];
            sh_beta = beta_all[bt_h];
            sh_valid = (valid_blk[b * T + t] != 0) ? 1 : 0;
        }
        __syncthreads();

        float q_c = sh_q[col];
        float k_c = sh_k[col];
        if (sh_valid) {
            float a_t = sh_alpha;
            float b_t = sh_beta;
            float v_r = sh_v[row];
            float sk_r = seg16_sum(s_ij * k_c);
            float upd_r = b_t * v_r - (a_t * b_t) * sk_r;
            s_ij = fmaf(a_t, s_ij, upd_r * k_c);
        }

        float o_r = 0.25f * seg16_sum(s_ij * q_c);
        if (col == 0) {
            out_seq[vec_base + row] = o_r;
        }
        __syncthreads();
    }

    state_T[bh * 256 + tid] = s_ij;
}

extern "C" __global__ void gdn_bwd_kernel(
    int B, int T, int H, int ckpt_stride, int num_chunks, int has_init,
    const float* __restrict__ q_all,
    const float* __restrict__ k_all,
    const float* __restrict__ v_all,
    const float* __restrict__ alpha_all,
    const float* __restrict__ beta_all,
    const unsigned char* __restrict__ valid_blk,
    const float* __restrict__ ckpt_buf,
    const float* __restrict__ d_out_seq,
    const float* __restrict__ d_state_T,
    float* __restrict__ d_q_all,
    float* __restrict__ d_k_all,
    float* __restrict__ d_v_all,
    float* __restrict__ d_alpha_all,
    float* __restrict__ d_beta_all,
    float* __restrict__ d_init_state
) {
    int bh = blockIdx.x;
    if (bh >= B * H) return;
    int b = bh / H;
    int h = bh - b * H;
    int tid = threadIdx.x;
    int row = tid >> 4;
    int col = tid & 15;

    extern __shared__ unsigned char smem_raw[];
    float* s_sh = reinterpret_cast<float*>(smem_raw);
    float* sh_mat0 = s_sh + (size_t)ckpt_stride * 256;
    float* sh_mat1 = sh_mat0 + 256;
    float* vec_base_sh = sh_mat1 + 256;
    float* sh_q = vec_base_sh;
    float* sh_k = vec_base_sh + 16;
    float* sh_v = vec_base_sh + 32;
    float* sh_dout = vec_base_sh + 48;
    float* sh_ra = vec_base_sh + 64;
    float* sh_rb = vec_base_sh + 80;
    float* sh_dupd_row = vec_base_sh + 96;
    float* sh_alpha_ptr = vec_base_sh + 112;
    float* sh_beta_ptr = vec_base_sh + 113;
    int* sh_valid_ptr = reinterpret_cast<int*>(vec_base_sh + 114);

    float d_s_ij = d_state_T[bh * 256 + tid];

    for (int ch = num_chunks - 1; ch >= 0; --ch) {
        int t_start = ch * ckpt_stride;
        int n_steps = T - t_start;
        if (n_steps > ckpt_stride) n_steps = ckpt_stride;

        float s_rep = ckpt_buf[(bh * num_chunks + ch) * 256 + tid];
        for (int s = 0; s < n_steps; ++s) {
            s_sh[s * 256 + tid] = s_rep;
            int t = t_start + s;
            int bt_h = (b * T + t) * H + h;
            int v_off = bt_h * D_HEAD;
            if (tid < D_HEAD) {
                sh_k[tid] = k_all[v_off + tid];
                sh_v[tid] = v_all[v_off + tid];
            }
            if (tid == 0) {
                *sh_alpha_ptr = alpha_all[bt_h];
                *sh_beta_ptr = beta_all[bt_h];
                *sh_valid_ptr = (valid_blk[b * T + t] != 0) ? 1 : 0;
            }
            __syncthreads();

            if (*sh_valid_ptr) {
                float a_t = *sh_alpha_ptr;
                float b_t = *sh_beta_ptr;
                float k_c = sh_k[col];
                float v_r = sh_v[row];
                float sk_r = seg16_sum(s_rep * k_c);
                float upd_r = b_t * v_r - (a_t * b_t) * sk_r;
                s_rep = fmaf(a_t, s_rep, upd_r * k_c);
            }
            __syncthreads();
        }

        for (int s = n_steps - 1; s >= 0; --s) {
            int t = t_start + s;
            int bt_h = (b * T + t) * H + h;
            int v_off = bt_h * D_HEAD;

            if (tid < D_HEAD) {
                sh_q[tid] = q_all[v_off + tid];
                sh_k[tid] = k_all[v_off + tid];
                sh_v[tid] = v_all[v_off + tid];
                sh_dout[tid] = d_out_seq[v_off + tid];
            }
            if (tid == 0) {
                *sh_alpha_ptr = alpha_all[bt_h];
                *sh_beta_ptr = beta_all[bt_h];
                *sh_valid_ptr = (valid_blk[b * T + t] != 0) ? 1 : 0;
            }
            __syncthreads();

            float s_pre = s_sh[s * 256 + tid];
            float q_c = sh_q[col];
            float k_c = sh_k[col];
            float v_r = sh_v[row];
            float do_r = sh_dout[row];
            float a_t = *sh_alpha_ptr;
            float b_t = *sh_beta_ptr;
            int val = *sh_valid_ptr;

            float sk_r = 0.0f;
            float upd_r = 0.0f;
            float s_post = s_pre;
            if (val) {
                sk_r = seg16_sum(s_pre * k_c);
                upd_r = b_t * v_r - (a_t * b_t) * sk_r;
                s_post = fmaf(a_t, s_pre, upd_r * k_c);
            }

            float d_s_post = d_s_ij + 0.25f * do_r * q_c;
            sh_mat0[tid] = 0.25f * do_r * s_post;

            if (val) {
                float d_upd_r = seg16_sum(d_s_post * k_c);
                float d_sk_r = -(a_t * b_t) * d_upd_r;
                float d_s_pre = fmaf(a_t, d_s_post, d_sk_r * k_c);

                sh_mat1[tid] = d_s_post * upd_r + d_sk_r * s_pre;
                float ra_r = seg16_sum(d_s_post * s_pre);
                if (col == 0) {
                    sh_dupd_row[row] = d_upd_r;
                    sh_ra[row] = ra_r - b_t * d_upd_r * sk_r;
                    sh_rb[row] = d_upd_r * (v_r - a_t * sk_r);
                }
                d_s_ij = d_s_pre;
            } else {
                sh_mat1[tid] = 0.0f;
                if (col == 0) {
                    sh_dupd_row[row] = 0.0f;
                    sh_ra[row] = 0.0f;
                    sh_rb[row] = 0.0f;
                }
                d_s_ij = d_s_post;
            }
            __syncthreads();

            if (tid < D_HEAD) {
                int j = tid;
                float dq_j = 0.0f;
                float dk_j = 0.0f;
                #pragma unroll
                for (int i = 0; i < D_HEAD; ++i) {
                    dq_j += sh_mat0[i * D_HEAD + j];
                    dk_j += sh_mat1[i * D_HEAD + j];
                }
                d_q_all[v_off + j] = dq_j;
                d_k_all[v_off + j] = dk_j;
            }
            if (tid >= D_HEAD && tid < 32) {
                int i = tid - D_HEAD;
                d_v_all[v_off + i] = val ? (b_t * sh_dupd_row[i]) : 0.0f;
            }
            if (tid == 0) {
                float da = 0.0f;
                float db = 0.0f;
                #pragma unroll
                for (int i = 0; i < D_HEAD; ++i) {
                    da += sh_ra[i];
                    db += sh_rb[i];
                }
                d_alpha_all[bt_h] = da;
                d_beta_all[bt_h] = db;
            }
            __syncthreads();
        }
    }

    if (has_init) {
        d_init_state[bh * 256 + tid] = d_s_ij;
    }
}
"""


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
    _chk(lib.nvrtcCreateProgram(ctypes.byref(prog), src_b, b"gated_deltanet_v138.cu", 0, None, None))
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

void set_func_max_smem(int64_t fn_ptr, int smem_bytes) {
    chk_cu(cuFuncSetAttribute(
        reinterpret_cast<CUfunction>(fn_ptr),
        CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
        smem_bytes
    ), "cuFuncSetAttribute(MAX_DYNAMIC_SHARED_SIZE_BYTES)");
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
        name="imm_gated_deltanet_v138_ext",
        cpp_sources=[cpp_src],
        functions=["load_cubin_module", "get_kernel_func", "set_func_max_smem", "launch_kernel_raw"],
        extra_include_paths=[inc_path],
        extra_ldflags=["-lcuda"],
        with_cuda=False,
    )
    return _CPP_EXT


def _get_kernels(dev: torch.device) -> tuple[Any, dict[str, int]]:
    dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
    with torch.cuda.device(dev):
        cap_maj, cap_sub = torch.cuda.get_device_capability(dev)
        arch = f"sm_{cap_maj}{cap_sub}"
        hsh = hashlib.sha256(_GDN_CUDA_SRC.encode("utf-8")).hexdigest()[:16]
        key = (int(dev_idx), arch, hsh)
        if key in _MOD_CACHE:
            return _get_cpp_ext(), _MOD_CACHE[key]

        _ = torch.empty(1, device=dev)
        ext = _get_cpp_ext()
        cubin = _compile_cubin_nvrtc(_GDN_CUDA_SRC, arch)
        mod_ptr = ext.load_cubin_module(cubin)
        names = ["gdn_fwd_kernel", "gdn_bwd_kernel"]
        fns = {nm: ext.get_kernel_func(mod_ptr, nm) for nm in names}
        ext.set_func_max_smem(fns["gdn_bwd_kernel"], 65536)
        _MOD_CACHE[key] = fns
        return ext, fns


def _gdn_bwd_smem_bytes(ckpt_stride: int) -> int:
    return int(ckpt_stride) * 256 * 4 + 2 * 256 * 4 + 128 * 4


class GatedDeltaNetStepAutograd(torch.autograd.Function):
    """Segment-checkpointed IEEE FP32 Forward + Backward GatedDeltaNet op (multi-GPU safe)."""

    @staticmethod
    def forward(
        ctx: Any,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        alpha: torch.Tensor,
        beta: torch.Tensor,
        valid_blk: torch.Tensor,
        init_state: torch.Tensor | None,
        ckpt_stride: int,
        allow_ckpt: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        enforce_strict_fp32()
        assert ckpt_stride in (8, 16, 32), f"ckpt_stride must be 8, 16, or 32; got {ckpt_stride}"
        b, t_len, n_head, d_h = q.shape
        assert d_h == D_HEAD, f"Expected d_h={D_HEAD}, got {d_h}"
        dev = q.device
        num_chunks = 1 if t_len <= ckpt_stride else (t_len + ckpt_stride - 1) // ckpt_stride

        with torch.cuda.device(dev):
            q_c = q.contiguous()
            k_c = k.contiguous()
            v_c = v.contiguous()
            a_c = alpha.reshape(b, t_len, n_head).contiguous()
            b_c = beta.reshape(b, t_len, n_head).contiguous()
            val_u8 = valid_blk.to(dtype=torch.uint8).contiguous()

            has_init = init_state is not None
            init_c = init_state.contiguous() if init_state is not None else torch.empty(0, device=dev, dtype=torch.float32)

            out_seq = torch.empty(b, t_len, n_head, D_HEAD, device=dev, dtype=torch.float32)
            state_T = torch.empty(b, n_head, D_HEAD, D_HEAD, device=dev, dtype=torch.float32)
            save_ckpt = 1 if (allow_ckpt and any(ctx.needs_input_grad)) else 0
            if save_ckpt:
                ckpt_buf = torch.empty((b * n_head, num_chunks, 256), device=dev, dtype=torch.float32)
            else:
                ckpt_buf = torch.empty(1, device=dev, dtype=torch.float32)

            ext, fns = _get_kernels(dev)
            stream_ptr = int(torch.cuda.current_stream(dev).cuda_stream)
            i_args = [b, t_len, n_head, int(ckpt_stride), int(num_chunks), int(has_init), int(save_ckpt)]
            p_args = [
                q_c.data_ptr(),
                k_c.data_ptr(),
                v_c.data_ptr(),
                a_c.data_ptr(),
                b_c.data_ptr(),
                val_u8.data_ptr(),
                init_c.data_ptr(),
                out_seq.data_ptr(),
                state_T.data_ptr(),
                ckpt_buf.data_ptr(),
            ]
            ext.launch_kernel_raw(fns["gdn_fwd_kernel"], stream_ptr, b * n_head, 256, 0, i_args, [], p_args)

        ctx.save_for_backward(q_c, k_c, v_c, a_c, b_c, val_u8, ckpt_buf)
        ctx.cfg = {
            "b": b,
            "t_len": t_len,
            "n_head": n_head,
            "ckpt_stride": int(ckpt_stride),
            "num_chunks": int(num_chunks),
            "has_init": has_init,
            "alpha_shape": tuple(alpha.shape),
            "beta_shape": tuple(beta.shape),
            "needs": tuple(ctx.needs_input_grad),
        }
        return out_seq, state_T

    @staticmethod
    def backward(ctx: Any, *grad_outputs: torch.Tensor) -> tuple[Any, ...]:
        enforce_strict_fp32()
        q_c, k_c, v_c, a_c, b_c, val_u8, ckpt_buf = ctx.saved_tensors
        cfg = ctx.cfg
        b = cfg["b"]
        t_len = cfg["t_len"]
        n_head = cfg["n_head"]
        ckpt_stride = cfg["ckpt_stride"]
        num_chunks = cfg["num_chunks"]
        has_init = cfg["has_init"]
        dev = q_c.device

        def _g(idx: int, shape: tuple[int, ...]) -> torch.Tensor:
            g = grad_outputs[idx]
            return g.contiguous() if g is not None else torch.zeros(shape, device=dev, dtype=torch.float32)

        with torch.cuda.device(dev):
            d_out = _g(0, (b, t_len, n_head, D_HEAD))
            d_state_T = _g(1, (b, n_head, D_HEAD, D_HEAD))

            d_q = torch.empty(b, t_len, n_head, D_HEAD, device=dev, dtype=torch.float32)
            d_k = torch.empty(b, t_len, n_head, D_HEAD, device=dev, dtype=torch.float32)
            d_v = torch.empty(b, t_len, n_head, D_HEAD, device=dev, dtype=torch.float32)
            d_a = torch.empty(b, t_len, n_head, device=dev, dtype=torch.float32)
            d_b = torch.empty(b, t_len, n_head, device=dev, dtype=torch.float32)
            d_init = (
                torch.empty(b, n_head, D_HEAD, D_HEAD, device=dev, dtype=torch.float32)
                if has_init
                else torch.empty(0, device=dev, dtype=torch.float32)
            )

            ext, fns = _get_kernels(dev)
            stream_ptr = int(torch.cuda.current_stream(dev).cuda_stream)
            smem_bytes = _gdn_bwd_smem_bytes(ckpt_stride)
            i_args = [b, t_len, n_head, ckpt_stride, num_chunks, int(has_init)]
            p_args = [
                q_c.data_ptr(),
                k_c.data_ptr(),
                v_c.data_ptr(),
                a_c.data_ptr(),
                b_c.data_ptr(),
                val_u8.data_ptr(),
                ckpt_buf.data_ptr(),
                d_out.data_ptr(),
                d_state_T.data_ptr(),
                d_q.data_ptr(),
                d_k.data_ptr(),
                d_v.data_ptr(),
                d_a.data_ptr(),
                d_b.data_ptr(),
                d_init.data_ptr(),
            ]
            ext.launch_kernel_raw(fns["gdn_bwd_kernel"], stream_ptr, b * n_head, 256, smem_bytes, i_args, [], p_args)

        needs = cfg["needs"]
        return (
            d_q if needs[0] else None,
            d_k if needs[1] else None,
            d_v if needs[2] else None,
            d_a.view(cfg["alpha_shape"]) if needs[3] else None,
            d_b.view(cfg["beta_shape"]) if needs[4] else None,
            None,
            d_init if (has_init and needs[6]) else None,
            None,
            None,
        )


def gated_deltanet_step_autograd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    alpha: torch.Tensor,
    beta: torch.Tensor,
    valid_blk: torch.Tensor,
    init_state: torch.Tensor | None = None,
    ckpt_stride: int = 16,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Clean Python wrapper for multi-GPU safe GatedDeltaNetStepAutograd."""
    return GatedDeltaNetStepAutograd.apply(
        q, k, v, alpha, beta, valid_blk, init_state, int(ckpt_stride), bool(torch.is_grad_enabled())
    )


__all__ = [
    "D_HEAD",
    "GatedDeltaNetStepAutograd",
    "enforce_strict_fp32",
    "gated_deltanet_step_autograd",
    "reference_gated_deltanet_step",
]
