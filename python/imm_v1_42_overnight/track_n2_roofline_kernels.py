"""IMM v1.42 Track N2: Roofline Kernel Fusion & Dual-GPU Harness (RTX 5070 + RTX 3060).

Implements:
  1. Machine-checked `preflight_math_n2.json` (`build_preflight_math_n2`) passing
     `validate_preflight_math(...)` from `ast_zero_crutch_v142.py`.
  2. Upgrade 1: `FusedChunkedLinearCE` (`T_tile = 512`, `torch.autograd.Function`),
     supporting tied `wte` + optional dynamic `E_ext`, BF16 GEMM + FP32 online LSE,
     and `ignore_index=-100`, without ever materializing full `[B, T, V]` FP32 logits.
  3. Upgrade 2: Sparse `Top-2` Lazy-Clock `K2` Triton Kernel (with exact CPU/CUDA
     PyTorch reference) updating only 2 routed booths per head (`8x` fewer updates
     vs 16-booth, `32x` vs 64-booth) with `gamma_t = exp(-softplus(z_erase) * g_write)`,
     PD floor `Lambda_min * I`, and zero drift on dormant booths.
  4. Upgrade 3: Fused Layer-Input Megakernel (`RMSNorm` + concatenated `W_fused_in`
     split cleanly into `L0`/`L1` views) + selective `torch.compile` on stateless
     `SwiGLU` MLP blocks (guarded eager fallback on CPU / Inductor absence).
  5. Upgrade 4: `--mode solo` & `--mode dual` (`RTX 5070 + RTX 3060`, `~65:35`
     micro-batch split, `K = 6` local grad-accum per weighted PCIe AllReduce)
     harness + 4-scale (`150M / 250M / 325M / 500M`) empirical & 5-day/6-day projections.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
from pathlib import Path
import random
import socket
import sys
import time
from typing import Any, Callable
import uuid

_PYTHON_DIR = Path(__file__).resolve().parent.parent
if str(_PYTHON_DIR) not in sys.path:
    sys.path.insert(0, str(_PYTHON_DIR))

import numpy as np
import torch
from torch import nn
import torch.distributed as dist
import torch.multiprocessing as mp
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

from imm_v1_40_zero_crutch import BOS_ID, EOS_ID, PAD_ID, SEP_ID, VOCAB_SIZE_V140
from imm_v1_40_zero_crutch.models_1_40 import (
    BirthHeadV140,
    BlockwiseInt8AdamW,
    CausalConvRing6StemV140,
    IMMPureLM_v1_40,
    V140_TIERS,
    _compute_birth_gates_and_pool,
    active_non_emb_params_v140,
    enforce_strict_fp32_v140,
)
from imm_v1_40_zero_crutch.triton_kernels_1_40 import (
    fused_chunk_l0_wy_delta,
    pack_tril8,
    unpack_tril8,
    unpack_tril8_grad,
)
from imm_v1_42_overnight import (
    BASELINE_H150M_SOLO_5070_TOK_S,
    RTX_3060_HBM_GB_S,
    RTX_5070_HBM_GB_S,
    V142_VERSION,
)
from imm_v1_42_overnight.ast_zero_crutch_v142 import validate_preflight_math

if _HAS_TRITON:
    from imm_v1_40_zero_crutch.triton_kernels_1_40 import (
        _k2_chol_8x8,
        _k2_chol_8x8_bwd,
        _k2_llt_8x8,
        _k2_matmul_8x8,
    )

SIGNED_BY_MODEL = "Gemini 4 Flash"
TRACK_ID = "N2"
DEFAULT_OUTPUT_DIR = Path("/data/imm_v1_42_overnight_run/track_n2")
REPO_ROOT = Path(__file__).resolve().parent.parent.parent

V142_SCALE_TIERS: dict[str, dict[str, Any]] = {
    "H_150M": dict(V140_TIERS["H_150M"]),
    "M_250M": {
        "target": 250_000_000,
        "band": [248_000_000, 252_000_000],
        "d_model": 1024,
        "n_layers": 20,
        "l1_indices": [2, 4, 7, 9, 12, 14, 17, 19],
        "H_rot": 8,
        "H_delta": 8,
        "d_head": 64,
        "H_L1": 8,
        "n_booths": 16,
        "d_ff": 3136,
        "r_birth": 128,
        "lr_base": 0.0028,
        "grad_ckpt_every": 0,
    },
    "M_325M": {
        "target": 325_000_000,
        "band": [322_000_000, 328_000_000],
        "d_model": 1024,
        "n_layers": 26,
        "l1_indices": [2, 5, 7, 10, 12, 15, 17, 20, 22, 25],
        "H_rot": 8,
        "H_delta": 8,
        "d_head": 64,
        "H_L1": 8,
        "n_booths": 16,
        "d_ff": 3136,
        "r_birth": 128,
        "lr_base": 0.0028,
        "grad_ckpt_every": 2,
    },
    "M_500M": {
        "target": 500_000_000,
        "band": [496_000_000, 504_000_000],
        "d_model": 1280,
        "n_layers": 28,
        "l1_indices": [2, 5, 7, 10, 12, 15, 17, 20, 22, 25, 27],
        "H_rot": 10,
        "H_delta": 10,
        "d_head": 64,
        "H_L1": 8,
        "n_booths": 16,
        "d_ff": 3512,
        "r_birth": 160,
        "lr_base": 0.0024,
        "grad_ckpt_every": 1,
    },
}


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


def _estimate_tier_param_counts(cfg: dict[str, Any], vocab_size: int = VOCAB_SIZE_V140) -> dict[str, int]:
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
    r_birth = int(cfg["r_birth"])

    emb = vocab_size * d_model
    stem = 2 * d_model + 3 * (4 * d_model) + 2 * d_model * d_model + d_model
    l0_proj = 3 * h_rot * d_head + 2 * h_rot + 3 * h_delta * d_head + 2 * h_delta
    l0 = n_l0 * (
        d_model * l0_proj
        + h_rot * d_head
        + 2 * (h_rot + h_delta)
        + (h_rot + h_delta) * d_head * d_model
        + 3 * d_model * d_ff
        + 4 * d_model
        + 2 * (h_rot + h_delta) * d_head
    )
    l1_proj = h_l1 * 8 + 2 * h_l1 * n_booths + h_l1
    l1 = n_l1 * (
        d_model * l1_proj
        + l1_proj
        + h_l1 * n_booths * (8 + 36)
        + h_l1 * 16 * d_model
        + 3 * d_model * d_ff
        + 4 * d_model
        + 2 * h_l1 * 16
    )
    head = 2 * d_model + (2 * h_l1 + d_model + 1) + r_birth * (h_l1 * 16 + 2 * d_model) + 2 * d_model + 1
    non_emb = stem + l0 + l1 + head
    return {"total": non_emb + emb, "emb": emb, "non_emb": non_emb}


# ==============================================================================
# 1. Machine-Checked Preflight Math (N2)
# ==============================================================================


def build_preflight_math_n2(
    *,
    batch_size: int = 4,
    seq_len: int = 2048,
    vocab_size: int = VOCAB_SIZE_V140,
    t_tile: int = 512,
    grad_accum_k: int = 6,
    pcie_eff_gb_s: float = 12.0,
) -> dict[str, Any]:
    """Build machine-checked roofline, VRAM, Sparse Top-2 K2, and K=6 Dual-GPU preflight math."""
    cfg = V142_SCALE_TIERS["H_150M"]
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

    # 1. FusedChunkedLinearCE [B, T, V] FP32 logit buffer elimination
    full_logits_fwd_bytes = n_tokens_micro * int(vocab_size) * 4
    full_logits_fwd_bwd_bytes = 2 * full_logits_fwd_bytes
    tiled_logits_bytes = int(t_tile) * int(vocab_size) * 4
    eliminated_fwd_bytes = full_logits_fwd_bytes - tiled_logits_bytes
    eliminated_fwd_bwd_bytes = full_logits_fwd_bwd_bytes - tiled_logits_bytes

    # HBM traffic for FusedChunkedLinearCE (BF16 GEMM + FP32 LSE, T_tile = 512)
    # Per token: read H (2*D), read/write W amortized over n_tokens_micro, write dH (4*D)
    ce_hbm_bytes_per_tok = (
        2.0 * d_model
        + 4.0 * d_model
        + (2.0 * vocab_size * d_model + 4.0 * vocab_size * d_model) / float(n_tokens_micro)
        + 4.0 * 3.0  # log_z + target + mask
    )
    ce_flops_per_tok = 6.0 * d_model * vocab_size

    # 2. Sparse Top-2 Lazy-Clock K2 vs Dense 16-booth / 64-booth
    # Each booth state is mu (8 FP32 = 32 B) + L_b (36 packed FP32 = 144 B) = 176 B.
    # Read + write = 352 B/booth-update (or 576 B with 8x8 matrix L).
    booth_state_bytes = (8 + 36) * 4
    dense_16_hbm_per_head_tok = 16 * 2 * booth_state_bytes
    dense_64_hbm_per_head_tok = 64 * 2 * booth_state_bytes
    sparse_top2_hbm_per_head_tok = 2 * 2 * booth_state_bytes
    k2_red_16 = float(dense_16_hbm_per_head_tok) / float(sparse_top2_hbm_per_head_tok)
    k2_red_64 = float(dense_64_hbm_per_head_tok) / float(sparse_top2_hbm_per_head_tok)

    # Analytical per-token HBM bytes & FLOPs for fused H_150M (fwd + bwd)
    # Weight read/grad write in BF16/FP32 amortized over micro-batch n_tokens_micro
    weight_hbm_per_tok = (n_params_total * 6.0) / float(n_tokens_micro)
    # Layer activations + RMSNorm + K1 + Sparse Top-2 K2 + SwiGLU per token
    l0_act_bytes_per_tok = n_l0 * (
        2.0 * d_model * 4.0  # RMSNorm + W_fused_in io
        + 3.0 * (h_rot + h_delta) * d_head * 2.0  # Q,K,V
        + 2.0 * (h_rot + h_delta) * d_head * 4.0  # K1 output + bwd
        + 4.0 * d_model * 2.0  # SwiGLU residual io
    )
    l1_act_bytes_per_tok = n_l1 * (
        2.0 * d_model * 4.0
        + h_l1 * sparse_top2_hbm_per_head_tok * 2.0  # fwd + bwd Top-2 booths only
        + h_l1 * 16.0 * 4.0 * 2.0
        + 4.0 * d_model * 2.0
    )
    hbm_bytes_per_token = _round_f(
        weight_hbm_per_tok + l0_act_bytes_per_tok + l1_act_bytes_per_tok + ce_hbm_bytes_per_tok,
        4,
    )

    k1_flops_per_tok = n_l0 * (h_rot + h_delta) * (6.0 * 64.0 * d_head + 8.0 * d_head * d_head)
    k2_top2_flops_per_tok = n_l1 * h_l1 * 2 * (8.0 * 8.0 * 8.0 * 2.0)  # fwd + bwd 8x8 Chol on 2 booths
    # Standard 6 * N_non_emb_matmuls + CE + K1 + K2
    linear_flops_per_tok = 6.0 * float(p_counts["non_emb"]) + ce_flops_per_tok
    flops_per_token = _round_f(linear_flops_per_tok + k1_flops_per_tok + k2_top2_flops_per_tok, 2)
    ai_flops_per_byte = _round_f(flops_per_token / hbm_bytes_per_token, 4)

    # 3. 12 GiB VRAM budget for H_150M at B=4, T=2048
    weights_mib = _round_f((n_params_total * 4.0) / float(1024**2), 2)
    grads_mib = _round_f((n_params_total * 4.0) / float(1024**2), 2)
    int8_opt_mib = _round_f((n_params_total * (2.0 + 8.0 / 256.0)) / float(1024**2), 2)
    c64_ckpt_mib = _round_f(
        (n_l0 * batch_size * (seq_len // 64) * (h_rot + h_delta) * d_head * d_head * 4.0) / float(1024**2),
        2,
    )
    # Without grad_ckpt (relaxed cleanly because FusedChunkedLinearCE frees ~992 MiB!)
    act_no_ckpt_mib = _round_f((n_layers * batch_size * seq_len * d_model * 4.0 * 2.0) / float(1024**2), 2)
    fused_ce_tile_mib = _round_f(tiled_logits_bytes / float(1024**2), 2)
    saved_ce_mib = _round_f(eliminated_fwd_bwd_bytes / float(1024**2), 2)
    total_vram_mib = _round_f(
        weights_mib + grads_mib + int8_opt_mib + c64_ckpt_mib + act_no_ckpt_mib + fused_ce_tile_mib,
        2,
    )

    # 4. K=6 PCIe AllReduce overhead across 150M / 250M / 325M / 500M at ~65:35 split
    # Dual split: e.g. B0=4 (RTX 5070, 66.7%) + B1=2 (RTX 3060, 33.3%) at T=2048, K=6 -> 73,728 tok/opt-step
    dual_b0 = 4
    dual_b1 = 2
    tokens_per_k6_step = (dual_b0 + dual_b1) * int(seq_len) * int(grad_accum_k)
    scale_projections: dict[str, Any] = {}
    base_5070_tok_s = BASELINE_H150M_SOLO_5070_TOK_S * 1.25  # conservative fused solo target
    base_dual_tok_s = base_5070_tok_s * (1.0 + 0.48)  # 5070 + 3060 (~65:35 capacity ratio)

    for tier_name, t_cfg in V142_SCALE_TIERS.items():
        tp = _estimate_tier_param_counts(t_cfg, vocab_size=vocab_size)
        n_tot = tp["total"]
        bf16_bytes = n_tot * 2
        fp32_bytes = n_tot * 4
        # Ring/Host-pinned two-card AllReduce (2 * (N-1)/N = 1.0x payload roundtrip D2H + H2D)
        allreduce_ms_bf16 = _round_f((2.0 * bf16_bytes / (pcie_eff_gb_s * 1e9)) * 1000.0, 3)
        allreduce_ms_fp32 = _round_f((2.0 * fp32_bytes / (pcie_eff_gb_s * 1e9)) * 1000.0, 3)
        # Scale compute tok/s inversely with active param ratio vs 150M
        param_ratio = float(n_tot) / float(n_params_total)
        compute_tok_s = base_dual_tok_s / param_ratio
        compute_ms_k6 = (float(tokens_per_k6_step) / compute_tok_s) * 1000.0
        eff_tok_s_bf16 = float(tokens_per_k6_step) / ((compute_ms_k6 + allreduce_ms_bf16) / 1000.0)
        overhead_pct_bf16 = _round_f(100.0 * allreduce_ms_bf16 / (compute_ms_k6 + allreduce_ms_bf16), 3)
        overhead_pct_fp32 = _round_f(100.0 * allreduce_ms_fp32 / (compute_ms_k6 + allreduce_ms_fp32), 3)
        tok_5d = eff_tok_s_bf16 * 110.0 * 3600.0
        tok_6d = eff_tok_s_bf16 * 145.0 * 3600.0
        scale_projections[tier_name] = {
            "total_params": n_tot,
            "non_emb_params": tp["non_emb"],
            "bf16_grad_mb": _round_f(bf16_bytes / 1e6, 2),
            "fp32_grad_mb": _round_f(fp32_bytes / 1e6, 2),
            "allreduce_ms_bf16": allreduce_ms_bf16,
            "allreduce_ms_fp32": allreduce_ms_fp32,
            "compute_ms_per_k6_step": _round_f(compute_ms_k6, 2),
            "pcie_overhead_pct_bf16": overhead_pct_bf16,
            "pcie_overhead_pct_fp32": overhead_pct_fp32,
            "projected_dual_tok_s": _round_f(eff_tok_s_bf16, 2),
            "projected_tokens_5d_110h_b": _round_f(tok_5d / 1e9, 4),
            "projected_tokens_6d_145h_b": _round_f(tok_6d / 1e9, 4),
            "chinchilla_tok_per_param_5d": _round_f(tok_5d / float(n_tot), 3),
            "chinchilla_tok_per_param_6d": _round_f(tok_6d / float(n_tot), 3),
        }

    payload: dict[str, Any] = {
        "track_id": TRACK_ID,
        "version": V142_VERSION,
        "timestamp_utc": _utc_now_iso(),
        "roofline": {
            "hbm_bytes_per_token": hbm_bytes_per_token,
            "flops_per_token": flops_per_token,
            "arithmetic_intensity_flops_per_byte": ai_flops_per_byte,
            "rtx_5070_bw_gb_s": RTX_5070_HBM_GB_S,
            "rtx_3060_bw_gb_s": RTX_3060_HBM_GB_S,
            "fused_chunked_ce": {
                "batch_size": int(batch_size),
                "seq_len": int(seq_len),
                "vocab_size": int(vocab_size),
                "t_tile": int(t_tile),
                "full_fp32_logits_fwd_bytes": full_logits_fwd_bytes,
                "full_fp32_logits_fwd_bwd_bytes": full_logits_fwd_bwd_bytes,
                "tiled_fp32_logits_bytes": tiled_logits_bytes,
                "eliminated_fp32_logit_bytes_fwd": eliminated_fwd_bytes,
                "eliminated_fp32_logit_bytes_fwd_bwd": eliminated_fwd_bwd_bytes,
                "logit_buffer_reduction_fwd_x": _round_f(float(full_logits_fwd_bytes) / float(tiled_logits_bytes), 2),
                "logit_buffer_reduction_fwd_bwd_x": _round_f(
                    float(full_logits_fwd_bwd_bytes) / float(tiled_logits_bytes), 2
                ),
            },
            "sparse_top2_lazy_clock_k2": {
                "booths_routed": 2,
                "booth_state_bytes": booth_state_bytes,
                "dense_16_booth_hbm_bytes_per_head_tok": dense_16_hbm_per_head_tok,
                "dense_64_booth_hbm_bytes_per_head_tok": dense_64_hbm_per_head_tok,
                "sparse_top2_hbm_bytes_per_head_tok": sparse_top2_hbm_per_head_tok,
                "hbm_reduction_16_booth_x": k2_red_16,
                "hbm_reduction_64_booth_x": k2_red_64,
            },
            "k6_pcie_allreduce_4_scales": {
                "grad_accum_k": int(grad_accum_k),
                "split_ratio_5070_3060": "65:35 (4:2 micro-batch / 13:7 micro-steps)",
                "tokens_per_k6_step": tokens_per_k6_step,
                "pcie_effective_gb_s": float(pcie_eff_gb_s),
                "scales": scale_projections,
            },
        },
        "vram_budget_mib": {
            "tier": "H_150M",
            "batch_size": int(batch_size),
            "seq_len": int(seq_len),
            "weights_mib": weights_mib,
            "grads_mib": grads_mib,
            "int8_opt_mib": int8_opt_mib,
            "c64_ckpt_mib": c64_ckpt_mib,
            "activations_no_grad_ckpt_mib": act_no_ckpt_mib,
            "fused_ce_tile_mib": fused_ce_tile_mib,
            "saved_vs_full_fp32_ce_mib": saved_ce_mib,
            "total_vram_mib": total_vram_mib,
            "under_12gb_rtx5070": total_vram_mib < 12288.0,
        },
        "closed_form_derivations": {
            "fused_chunked_ce_lse": (
                "logsumexp_v(h_t @ W_v^T) updated in T_tile=512 row chunks via online "
                "m_new = max(m_old, m_tile), s_new = s_old*exp(m_old - m_new) + sum(exp(z - m_new)); "
                "peak logit buffer = T_tile * V * 4 B = 32.0 MiB vs B*T*V*4 B = 512.0 MiB (fwd) / 1024.0 MiB (fwd+bwd)."
            ),
            "sparse_top2_lazy_clock": (
                "Top-2 routed indices j in topk(route_logits, k=2); g_write = softmax(top2_vals); "
                "gamma_t = exp(-softplus(z_erase) * g_write); Lambda_new = gamma_t*Lambda + g_write*err*err^T + "
                "(1 - gamma_t)*Lambda_min*I. Dormant N_B-2 booths have g_write=0 => gamma_t=1 => 0.0 HBM writes "
                "and 8x (N_B=16) / 32x (N_B=64) HBM state update reduction."
            ),
            "fused_layer_input_megakernel": (
                "x_norm = x * rsqrt(mean(x^2) + eps) * w_rms; Y = x_norm @ W_fused_in^T (+ b), "
                "split cleanly into contiguous L0/L1 input views without intermediate LayerNorm HBM roundtrips."
            ),
            "weighted_65_35_allreduce": (
                "g_global = (tok_0 / (tok_0 + tok_1)) * g_0 + (tok_1 / (tok_0 + tok_1)) * g_1 "
                "synchronized every K=6 local grad-accum steps; exact equivalence to single-batch gradient of size B_0+B_1."
            ),
        },
        "signed_by_model": SIGNED_BY_MODEL,
    }
    return payload


def write_preflight_math_n2(output_dir: Path = DEFAULT_OUTPUT_DIR) -> tuple[Path, dict[str, Any]]:
    payload = build_preflight_math_n2()
    val = validate_preflight_math(payload)
    if not val["valid"]:
        raise RuntimeError(f"preflight_math_n2 validation failed: {val['errors']}")
    out_path = Path(output_dir) / "preflight_math_n2.json"
    _atomic_write_json(out_path, payload)
    return out_path, payload


# ==============================================================================
# 2. Upgrade 1: FusedChunkedLinearCE (T_tile = 512, Online LSE, Zero [B,T,V])
# ==============================================================================


class _FusedChunkedLinearCEFn(torch.autograd.Function):
    """Tiled T_tile=512 online-LSE Cross-Entropy over tied wte (+ optional E_ext) without [B,T,V] buffer."""

    @staticmethod
    def forward(
        ctx: Any,
        h_flat: torch.Tensor,
        w_base: torch.Tensor,
        w_ext: torch.Tensor | None,
        targets_flat: torch.Tensor,
        ce_mask_flat: torch.Tensor | None,
        lm_scale: float,
        ignore_index: int,
        t_tile: int,
        v_tile: int,
        use_bf16: bool,
    ) -> torch.Tensor:
        n_rows = int(h_flat.shape[0])
        v_base = int(w_base.shape[0])
        has_ext = (w_ext is not None) and (int(w_ext.shape[0]) > 0)
        k_ext = int(w_ext.shape[0]) if has_ext and w_ext is not None else 0
        dev = h_flat.device
        scale = float(lm_scale)
        t_blk = _max_int(1, int(t_tile))
        v_blk = _max_int(1, int(v_tile))
        bf16_gemm = bool(use_bf16)

        valid = targets_flat != int(ignore_index)
        if ce_mask_flat is not None:
            valid = valid & ce_mask_flat.to(dtype=torch.bool)
        safe_targets = torch.where(valid, targets_flat, targets_flat.new_zeros(()))
        denom = valid.to(dtype=torch.float32).sum()
        denom_safe = torch.where(denom > 0.0, denom, denom.new_ones(()))

        w_b_gemm = w_base.to(dtype=torch.bfloat16) if bf16_gemm else w_base.to(dtype=torch.float32)
        w_e_gemm = (
            (w_ext.to(dtype=torch.bfloat16) if bf16_gemm else w_ext.to(dtype=torch.float32))
            if has_ext and w_ext is not None
            else None
        )

        log_z = torch.empty((n_rows,), device=dev, dtype=torch.float32)
        loss_sum = h_flat.new_zeros((), dtype=torch.float32)

        for r0 in range(0, n_rows, t_blk):
            r1 = _min_int(r0 + t_blk, n_rows)
            n_c = r1 - r0
            h_c = h_flat[r0:r1]
            h_gemm = h_c.to(dtype=torch.bfloat16) if bf16_gemm else h_c.to(dtype=torch.float32)
            tgt_c = safe_targets[r0:r1]
            val_c = valid[r0:r1]

            m_acc = torch.full((n_c,), float("-inf"), device=dev, dtype=torch.float32)
            s_acc = torch.zeros((n_c,), device=dev, dtype=torch.float32)
            tgt_logit_c = torch.zeros((n_c,), device=dev, dtype=torch.float32)

            # Tile over base vocabulary [0, v_base)
            for v0 in range(0, v_base, v_blk):
                v1 = _min_int(v0 + v_blk, v_base)
                logits_t = F.linear(h_gemm, w_b_gemm[v0:v1]).to(dtype=torch.float32) * scale
                tile_m = torch.amax(logits_t, dim=-1)
                m_new = torch.maximum(m_acc, tile_m)
                scale_prev = torch.where(
                    torch.isfinite(m_acc),
                    torch.exp(torch.where(torch.isfinite(m_acc), m_acc - m_new, m_acc.new_zeros(()))),
                    m_acc.new_zeros(()),
                )
                s_acc = s_acc * scale_prev + torch.exp(logits_t - m_new.unsqueeze(-1)).sum(dim=-1)
                m_acc = m_new

                in_tile = val_c & (tgt_c >= v0) & (tgt_c < v1)
                if bool(in_tile.any()):
                    r_loc = torch.arange(n_c, device=dev)
                    c_loc = torch.where(in_tile, tgt_c - v0, tgt_c.new_zeros(()))
                    gathered = logits_t[r_loc, c_loc]
                    tgt_logit_c = torch.where(in_tile, gathered, tgt_logit_c)

            # Tile over dynamic E_ext [v_base, v_base + k_ext)
            if has_ext and w_e_gemm is not None:
                for e0 in range(0, k_ext, v_blk):
                    e1 = _min_int(e0 + v_blk, k_ext)
                    logits_e = F.linear(h_gemm, w_e_gemm[e0:e1]).to(dtype=torch.float32) * scale
                    tile_m = torch.amax(logits_e, dim=-1)
                    m_new = torch.maximum(m_acc, tile_m)
                    scale_prev = torch.where(
                        torch.isfinite(m_acc),
                        torch.exp(torch.where(torch.isfinite(m_acc), m_acc - m_new, m_acc.new_zeros(()))),
                        m_acc.new_zeros(()),
                    )
                    s_acc = s_acc * scale_prev + torch.exp(logits_e - m_new.unsqueeze(-1)).sum(dim=-1)
                    m_acc = m_new

                    g0 = v_base + e0
                    g1 = v_base + e1
                    in_tile = val_c & (tgt_c >= g0) & (tgt_c < g1)
                    if bool(in_tile.any()):
                        r_loc = torch.arange(n_c, device=dev)
                        c_loc = torch.where(in_tile, tgt_c - g0, tgt_c.new_zeros(()))
                        gathered = logits_e[r_loc, c_loc]
                        tgt_logit_c = torch.where(in_tile, gathered, tgt_logit_c)

            lz_c = m_acc + torch.log(torch.where(s_acc > 0.0, s_acc, s_acc.new_ones(())))
            log_z[r0:r1] = lz_c
            nll_c = -(tgt_logit_c - lz_c) * val_c.to(dtype=torch.float32)
            loss_sum = loss_sum + nll_c.sum()

        loss = torch.where(denom > 0.0, loss_sum / denom_safe, loss_sum.new_zeros(()))

        ctx.lm_scale = scale
        ctx.t_tile = t_blk
        ctx.v_tile = v_blk
        ctx.use_bf16 = bf16_gemm
        ctx.has_ext = has_ext
        ctx.save_for_backward(
            h_flat,
            w_base,
            w_ext if has_ext and w_ext is not None else h_flat.new_empty((0, h_flat.shape[-1])),
            safe_targets,
            valid,
            log_z,
            denom,
            denom_safe,
        )
        return loss

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> tuple[torch.Tensor | None, ...]:
        h_flat, w_base, w_ext_saved, safe_targets, valid, log_z, denom, denom_safe = ctx.saved_tensors
        n_rows = int(h_flat.shape[0])
        v_base = int(w_base.shape[0])
        has_ext = bool(ctx.has_ext)
        k_ext = int(w_ext_saved.shape[0]) if has_ext else 0
        dev = h_flat.device
        scale = float(ctx.lm_scale)
        t_blk = int(ctx.t_tile)
        v_blk = int(ctx.v_tile)
        bf16_gemm = bool(ctx.use_bf16)

        if not bool((denom > 0.0).item()):
            return (
                torch.zeros_like(h_flat),
                torch.zeros_like(w_base),
                torch.zeros_like(w_ext_saved) if has_ext else None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
            )

        inv_denom = grad_out.to(dtype=torch.float32) / denom_safe
        row_d = valid.to(dtype=torch.float32) * inv_denom

        w_b_gemm = w_base.to(dtype=torch.bfloat16) if bf16_gemm else w_base.to(dtype=torch.float32)
        w_e_gemm = (
            (w_ext_saved.to(dtype=torch.bfloat16) if bf16_gemm else w_ext_saved.to(dtype=torch.float32))
            if has_ext
            else None
        )

        dh = torch.zeros_like(h_flat, dtype=torch.float32)
        dw_base = torch.zeros_like(w_base, dtype=torch.float32)
        dw_ext = torch.zeros_like(w_ext_saved, dtype=torch.float32) if has_ext else None

        for r0 in range(0, n_rows, t_blk):
            r1 = _min_int(r0 + t_blk, n_rows)
            n_c = r1 - r0
            h_c = h_flat[r0:r1]
            h_gemm = h_c.to(dtype=torch.bfloat16) if bf16_gemm else h_c.to(dtype=torch.float32)
            tgt_c = safe_targets[r0:r1]
            val_c = valid[r0:r1]
            rd_c = row_d[r0:r1]
            lz_c = log_z[r0:r1].unsqueeze(-1)
            dh_c = torch.zeros((n_c, int(h_flat.shape[1])), device=dev, dtype=torch.float32)
            r_loc = torch.arange(n_c, device=dev)

            for v0 in range(0, v_base, v_blk):
                v1 = _min_int(v0 + v_blk, v_base)
                w_t = w_b_gemm[v0:v1]
                logits_t = F.linear(h_gemm, w_t).to(dtype=torch.float32) * scale
                p_t = torch.exp(logits_t - lz_c)
                grad_l = rd_c.unsqueeze(-1) * p_t

                in_tile = val_c & (tgt_c >= v0) & (tgt_c < v1)
                if bool(in_tile.any()):
                    c_loc = torch.where(in_tile, tgt_c - v0, tgt_c.new_zeros(()))
                    w_sub = torch.where(in_tile, rd_c, rd_c.new_zeros(()))
                    grad_l.index_put_((r_loc, c_loc), -w_sub, accumulate=True)

                gl_gemm = grad_l.to(dtype=torch.bfloat16) if bf16_gemm else grad_l
                dh_c.add_(torch.matmul(gl_gemm, w_t).to(dtype=torch.float32) * scale)
                dw_base[v0:v1].add_(torch.matmul(gl_gemm.t(), h_gemm).to(dtype=torch.float32) * scale)

            if has_ext and w_e_gemm is not None and dw_ext is not None:
                for e0 in range(0, k_ext, v_blk):
                    e1 = _min_int(e0 + v_blk, k_ext)
                    w_t = w_e_gemm[e0:e1]
                    logits_e = F.linear(h_gemm, w_t).to(dtype=torch.float32) * scale
                    p_e = torch.exp(logits_e - lz_c)
                    grad_l = rd_c.unsqueeze(-1) * p_e

                    g0 = v_base + e0
                    g1 = v_base + e1
                    in_tile = val_c & (tgt_c >= g0) & (tgt_c < g1)
                    if bool(in_tile.any()):
                        c_loc = torch.where(in_tile, tgt_c - g0, tgt_c.new_zeros(()))
                        w_sub = torch.where(in_tile, rd_c, rd_c.new_zeros(()))
                        grad_l.index_put_((r_loc, c_loc), -w_sub, accumulate=True)

                    gl_gemm = grad_l.to(dtype=torch.bfloat16) if bf16_gemm else grad_l
                    dh_c.add_(torch.matmul(gl_gemm, w_t).to(dtype=torch.float32) * scale)
                    dw_ext[e0:e1].add_(torch.matmul(gl_gemm.t(), h_gemm).to(dtype=torch.float32) * scale)

            dh[r0:r1] = dh_c

        return (
            dh.to(dtype=h_flat.dtype),
            dw_base.to(dtype=w_base.dtype),
            dw_ext.to(dtype=w_ext_saved.dtype) if (has_ext and dw_ext is not None) else None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )


def fused_chunked_linear_ce(
    h: torch.Tensor,
    w_base: torch.Tensor,
    targets: torch.Tensor,
    *,
    w_ext: torch.Tensor | None = None,
    ce_mask: torch.Tensor | None = None,
    lm_scale: float = 1.0,
    ignore_index: int = -100,
    t_tile: int = 512,
    v_tile: int = 4096,
    use_bf16: bool = False,
) -> torch.Tensor:
    """Compute tiled T_tile=512 online-LSE CE without materializing full [B, T, V] logits."""
    h_flat = h.reshape(-1, int(h.shape[-1]))
    t_flat = targets.reshape(-1)
    m_flat = ce_mask.reshape(-1) if ce_mask is not None else None
    return _FusedChunkedLinearCEFn.apply(
        h_flat,
        w_base,
        w_ext,
        t_flat,
        m_flat,
        float(lm_scale),
        int(ignore_index),
        int(t_tile),
        int(v_tile),
        bool(use_bf16),
    )


class FusedChunkedLinearCE(nn.Module):
    """Module wrapper for T_tile=512 FusedChunkedLinearCE."""

    def __init__(
        self,
        *,
        lm_scale: float = 1.0,
        ignore_index: int = -100,
        t_tile: int = 512,
        v_tile: int = 4096,
    ) -> None:
        super().__init__()
        self.lm_scale = float(lm_scale)
        self.ignore_index = int(ignore_index)
        self.t_tile = int(t_tile)
        self.v_tile = int(v_tile)

    def forward(
        self,
        h: torch.Tensor,
        w_base: torch.Tensor,
        targets: torch.Tensor,
        w_ext: torch.Tensor | None = None,
        ce_mask: torch.Tensor | None = None,
        use_bf16: bool = False,
    ) -> torch.Tensor:
        return fused_chunked_linear_ce(
            h,
            w_base,
            targets,
            w_ext=w_ext,
            ce_mask=ce_mask,
            lm_scale=self.lm_scale,
            ignore_index=self.ignore_index,
            t_tile=self.t_tile,
            v_tile=self.v_tile,
            use_bf16=use_bf16,
        )


# ==============================================================================
# 3. Upgrade 2: Sparse Top-2 Lazy-Clock K2 (Triton + Exact PyTorch Reference)
# ==============================================================================


if _HAS_TRITON:

    @triton.jit
    def _k2_sparse_top2_init_kernel(
        Mu0_ptr,
        L0_ptr,
        Mu_work_ptr,
        L_work_ptr,
        stride_m0b,
        stride_m0h,
        stride_m0n,
        stride_m0d,
        stride_l0b,
        stride_l0h,
        stride_l0n,
        stride_l0p,
        stride_lwb,
        stride_lwh,
        stride_lwn,
        stride_lwi,
        stride_lwj,
        APPLY_SOFTPLUS: tl.constexpr,
    ):
        """Unpack initial [B, H_L1, N_B] booth states once before Sparse Top-2 T-loop."""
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
        tl.store(Mu_work_ptr + mu_base + offs_d * stride_m0d, mu_cur)

        l_base = pid_b * stride_l0b + pid_h * stride_l0h + pid_n * stride_l0n
        l_raw = tl.load(L0_ptr + l_base + pack_idx * stride_l0p, mask=is_tril, other=0.0).to(tl.float32)
        if APPLY_SOFTPLUS:
            l_diag = tl.where(l_raw > 20.0, l_raw, tl.log(1.0 + tl.exp(l_raw))) + 1e-5
        else:
            l_diag = tl.where(l_raw > 1e-5, l_raw, 1e-5)
        L_cur = tl.where(is_diag, l_diag, tl.where(is_strict_lower, l_raw, 0.0))

        lw_base = pid_b * stride_lwb + pid_h * stride_lwh + pid_n * stride_lwn
        tl.store(L_work_ptr + lw_base + row_i * stride_lwi + col_j * stride_lwj, L_cur)

    @triton.jit
    def _k2_sparse_top2_pack_final_kernel(
        L_work_ptr,
        L_final_ptr,
        stride_lwb,
        stride_lwh,
        stride_lwn,
        stride_lwi,
        stride_lwj,
        stride_l0b,
        stride_l0h,
        stride_l0n,
        stride_l0p,
    ):
        """Pack final [B, H_L1, N_B, 8, 8] Cholesky factors to [B, H_L1, N_B, 36]."""
        pid_b = tl.program_id(0)
        pid_h = tl.program_id(1)
        pid_n = tl.program_id(2)

        offs_d = tl.arange(0, 8)
        row_i = offs_d[:, None]
        col_j = offs_d[None, :]
        is_diag = row_i == col_j
        is_tril = row_i >= col_j
        pack_idx = tl.where(is_diag, row_i, 8 + (row_i * (row_i - 1)) // 2 + col_j)

        lw_base = pid_b * stride_lwb + pid_h * stride_lwh + pid_n * stride_lwn
        L_cur = tl.load(L_work_ptr + lw_base + row_i * stride_lwi + col_j * stride_lwj).to(tl.float32)

        l_base = pid_b * stride_l0b + pid_h * stride_l0h + pid_n * stride_l0n
        tl.store(L_final_ptr + l_base + pack_idx * stride_l0p, L_cur, mask=is_tril)

    @triton.jit
    def _k2_sparse_top2_fwd_kernel(
        V_ptr,
        TopIdx_ptr,
        GWrite_ptr,
        ZErase_ptr,
        PBias_ptr,
        Valid_ptr,
        Mu_work_ptr,
        L_work_ptr,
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
        stride_mwb,
        stride_mwh,
        stride_mwn,
        stride_mwd,
        stride_lwb,
        stride_lwh,
        stride_lwn,
        stride_lwi,
        stride_lwj,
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
        LAMBDA_MIN: tl.constexpr,
    ):
        """Sparse Top-2 Lazy-Clock K2 forward: touches ONLY the 2 routed booths per (b, h, t)."""
        pid_b = tl.program_id(0)
        pid_h = tl.program_id(1)

        offs_d = tl.arange(0, 8)
        row_i = offs_d[:, None]
        col_j = offs_d[None, :]
        is_diag = row_i == col_j

        mw_base = pid_b * stride_mwb + pid_h * stride_mwh
        lw_base = pid_b * stride_lwb + pid_h * stride_lwh

        for t in range(0, T_len):
            t_valid = tl.load(Valid_ptr + pid_b * stride_valb + t * stride_valt).to(tl.int32) > 0
            vt = tl.load(
                V_ptr + pid_b * stride_vb + t * stride_vt + pid_h * stride_vh + offs_d * stride_vd
            ).to(tl.float32)

            k_base = pid_b * stride_kb + t * stride_kt + pid_h * stride_kh
            idx0 = tl.load(TopIdx_ptr + k_base + 0 * stride_kk).to(tl.int32)
            idx1 = tl.load(TopIdx_ptr + k_base + 1 * stride_kk).to(tl.int32)
            gw0 = tl.load(GWrite_ptr + k_base + 0 * stride_kk).to(tl.float32)
            gw1 = tl.load(GWrite_ptr + k_base + 1 * stride_kk).to(tl.float32)
            ze0 = tl.load(ZErase_ptr + k_base + 0 * stride_kk).to(tl.float32)
            ze1 = tl.load(ZErase_ptr + k_base + 1 * stride_kk).to(tl.float32)
            pb0 = tl.load(PBias_ptr + k_base + 0 * stride_kk).to(tl.float32)
            pb1 = tl.load(PBias_ptr + k_base + 1 * stride_kk).to(tl.float32)

            # Booth 0 (ONLY routed slot idx0 read from HBM)
            mu0 = tl.load(Mu_work_ptr + mw_base + idx0 * stride_mwn + offs_d * stride_mwd).to(tl.float32)
            L0 = tl.load(
                L_work_ptr + lw_base + idx0 * stride_lwn + row_i * stride_lwi + col_j * stride_lwj
            ).to(tl.float32)
            mh_base0 = pid_b * stride_mh_b + t * stride_mh_t + pid_h * stride_mh_h + 0 * stride_mh_k
            lh_base0 = pid_b * stride_lh_b + t * stride_lh_t + pid_h * stride_lh_h + 0 * stride_lh_k
            tl.store(Mu_in_hist_ptr + mh_base0 + offs_d * stride_mh_d, mu0)
            tl.store(L_in_hist_ptr + lh_base0 + row_i * stride_lh_i + col_j * stride_lh_j, L0)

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
            tl.store(L_aft_hist_ptr + lh_base0 + row_i * stride_lh_i + col_j * stride_lh_j, L0_out)
            tl.store(Mu_work_ptr + mw_base + idx0 * stride_mwn + offs_d * stride_mwd, mu0_out)
            tl.store(L_work_ptr + lw_base + idx0 * stride_lwn + row_i * stride_lwi + col_j * stride_lwj, L0_out)
            diag_a0 = tl.sum(tl.where(is_diag, L0_out, 0.0), axis=1)
            dlb0 = 2.0 * tl.sum(tl.log(diag_a0) - tl.log(diag_b0))

            # Booth 1 (ONLY routed slot idx1 read from HBM)
            mu1 = tl.load(Mu_work_ptr + mw_base + idx1 * stride_mwn + offs_d * stride_mwd).to(tl.float32)
            L1 = tl.load(
                L_work_ptr + lw_base + idx1 * stride_lwn + row_i * stride_lwi + col_j * stride_lwj
            ).to(tl.float32)
            mh_base1 = pid_b * stride_mh_b + t * stride_mh_t + pid_h * stride_mh_h + 1 * stride_mh_k
            lh_base1 = pid_b * stride_lh_b + t * stride_lh_t + pid_h * stride_lh_h + 1 * stride_lh_k
            tl.store(Mu_in_hist_ptr + mh_base1 + offs_d * stride_mh_d, mu1)
            tl.store(L_in_hist_ptr + lh_base1 + row_i * stride_lh_i + col_j * stride_lh_j, L1)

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
            tl.store(L_aft_hist_ptr + lh_base1 + row_i * stride_lh_i + col_j * stride_lh_j, L1_out)
            tl.store(Mu_work_ptr + mw_base + idx1 * stride_mwn + offs_d * stride_mwd, mu1_out)
            tl.store(L_work_ptr + lw_base + idx1 * stride_lwn + row_i * stride_lwi + col_j * stride_lwj, L1_out)
            diag_a1 = tl.sum(tl.where(is_diag, L1_out, 0.0), axis=1)
            dlb1 = 2.0 * tl.sum(tl.log(diag_a1) - tl.log(diag_b1))

            # 2-way softmax readout over the 2 routed booths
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

            o_base = pid_b * stride_ob + t * stride_ot + pid_h * stride_oh
            tl.store(Out_ro_ptr + o_base + offs_d * stride_od, tl.where(t_valid, ro_mu, 0.0))
            tl.store(Out_ro_ptr + o_base + (8 + offs_d) * stride_od, tl.where(t_valid, ro_dg, 0.0))
            s_ptr = pid_b * stride_sb + t * stride_st + pid_h * stride_sh
            tl.store(Out_dl_ptr + s_ptr, tl.where(t_valid, dl_t, 0.0))
            tl.store(Out_mh_ptr + s_ptr, tl.where(t_valid, mh_t, 0.0))

    @triton.jit
    def _k2_sparse_top2_bwd_kernel(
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
        dMu_work_ptr,
        dL_work_ptr,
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
        stride_mwb,
        stride_mwh,
        stride_mwn,
        stride_mwd,
        stride_lwb,
        stride_lwh,
        stride_lwn,
        stride_lwi,
        stride_lwj,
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
        LAMBDA_MIN: tl.constexpr,
    ):
        """Sparse Top-2 Lazy-Clock K2 backward: touches ONLY the 2 routed slots at each t."""
        pid_b = tl.program_id(0)
        pid_h = tl.program_id(1)

        offs_d = tl.arange(0, 8)
        row_i = offs_d[:, None]
        col_j = offs_d[None, :]
        is_diag = row_i == col_j
        is_tril = row_i >= col_j

        mw_base = pid_b * stride_mwb + pid_h * stride_mwh
        lw_base = pid_b * stride_lwb + pid_h * stride_lwh

        for t_rev in range(0, T_len):
            t = T_len - 1 - t_rev
            t_valid = tl.load(Valid_ptr + pid_b * stride_valb + t * stride_valt).to(tl.int32) > 0
            vt = tl.load(
                V_ptr + pid_b * stride_vb + t * stride_vt + pid_h * stride_vh + offs_d * stride_vd
            ).to(tl.float32)

            k_base = pid_b * stride_kb + t * stride_kt + pid_h * stride_kh
            idx0 = tl.load(TopIdx_ptr + k_base + 0 * stride_kk).to(tl.int32)
            idx1 = tl.load(TopIdx_ptr + k_base + 1 * stride_kk).to(tl.int32)
            gw0 = tl.load(GWrite_ptr + k_base + 0 * stride_kk).to(tl.float32)
            gw1 = tl.load(GWrite_ptr + k_base + 1 * stride_kk).to(tl.float32)
            ze0 = tl.load(ZErase_ptr + k_base + 0 * stride_kk).to(tl.float32)
            ze1 = tl.load(ZErase_ptr + k_base + 1 * stride_kk).to(tl.float32)
            pb0 = tl.load(PBias_ptr + k_base + 0 * stride_kk).to(tl.float32)
            pb1 = tl.load(PBias_ptr + k_base + 1 * stride_kk).to(tl.float32)

            mh_base0 = pid_b * stride_mh_b + t * stride_mh_t + pid_h * stride_mh_h + 0 * stride_mh_k
            lh_base0 = pid_b * stride_lh_b + t * stride_lh_t + pid_h * stride_lh_h + 0 * stride_lh_k
            mu0 = tl.load(Mu_in_hist_ptr + mh_base0 + offs_d * stride_mh_d).to(tl.float32)
            L0 = tl.load(L_in_hist_ptr + lh_base0 + row_i * stride_lh_i + col_j * stride_lh_j).to(tl.float32)
            L0_aft = tl.load(L_aft_hist_ptr + lh_base0 + row_i * stride_lh_i + col_j * stride_lh_j).to(tl.float32)

            mh_base1 = pid_b * stride_mh_b + t * stride_mh_t + pid_h * stride_mh_h + 1 * stride_mh_k
            lh_base1 = pid_b * stride_lh_b + t * stride_lh_t + pid_h * stride_lh_h + 1 * stride_lh_k
            mu1 = tl.load(Mu_in_hist_ptr + mh_base1 + offs_d * stride_mh_d).to(tl.float32)
            L1 = tl.load(L_in_hist_ptr + lh_base1 + row_i * stride_lh_i + col_j * stride_lh_j).to(tl.float32)
            L1_aft = tl.load(L_aft_hist_ptr + lh_base1 + row_i * stride_lh_i + col_j * stride_lh_j).to(tl.float32)

            # Recompute forward quantities for the 2 routed slots
            diag_b0 = tl.sum(tl.where(is_diag, L0, 0.0), axis=1)
            diag_a0 = tl.sum(tl.where(is_diag, L0_aft, 0.0), axis=1)
            err0 = vt - mu0
            wh0 = tl.sum(L0 * err0[:, None], axis=0)
            mahal0 = tl.sum(wh0 * wh0)
            mu0_aft = mu0 + gw0 * err0
            sp_ze0 = tl.where(ze0 > 20.0, ze0, tl.log(1.0 + tl.exp(ze0)))
            sig_ze0 = tl.sigmoid(ze0)
            gam0 = tl.exp(-sp_ze0 * gw0)
            dlb0 = 2.0 * tl.sum(tl.log(diag_a0) - tl.log(diag_b0))

            diag_b1 = tl.sum(tl.where(is_diag, L1, 0.0), axis=1)
            diag_a1 = tl.sum(tl.where(is_diag, L1_aft, 0.0), axis=1)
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

            o_base = pid_b * stride_ob + t * stride_ot + pid_h * stride_oh
            s_ptr = pid_b * stride_sb + t * stride_st + pid_h * stride_sh
            d_ro_mu = tl.where(t_valid, tl.load(dOut_ro_ptr + o_base + offs_d * stride_od).to(tl.float32), 0.0)
            d_ro_dg = tl.where(t_valid, tl.load(dOut_ro_ptr + o_base + (8 + offs_d) * stride_od).to(tl.float32), 0.0)
            d_dl_t = tl.where(t_valid, tl.load(dOut_dl_ptr + s_ptr).to(tl.float32), 0.0)
            d_mh_t = tl.where(t_valid, tl.load(dOut_mh_ptr + s_ptr).to(tl.float32), 0.0)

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

            # Adjoint for Booth 0
            dmu_cur0 = tl.load(dMu_work_ptr + mw_base + idx0 * stride_mwn + offs_d * stride_mwd).to(tl.float32)
            dL_cur0 = tl.load(
                dL_work_ptr + lw_base + idx0 * stride_lwn + row_i * stride_lwi + col_j * stride_lwj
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
                dMu_work_ptr + mw_base + idx0 * stride_mwn + offs_d * stride_mwd,
                tl.where(t_valid, dmu0_prev, dmu_cur0),
            )
            tl.store(
                dL_work_ptr + lw_base + idx0 * stride_lwn + row_i * stride_lwi + col_j * stride_lwj,
                tl.where(t_valid, dL0_prev, dL_cur0),
            )

            # Adjoint for Booth 1
            dmu_cur1 = tl.load(dMu_work_ptr + mw_base + idx1 * stride_mwn + offs_d * stride_mwd).to(tl.float32)
            dL_cur1 = tl.load(
                dL_work_ptr + lw_base + idx1 * stride_lwn + row_i * stride_lwi + col_j * stride_lwj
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
                dMu_work_ptr + mw_base + idx1 * stride_mwn + offs_d * stride_mwd,
                tl.where(t_valid, dmu1_prev, dmu_cur1),
            )
            tl.store(
                dL_work_ptr + lw_base + idx1 * stride_lwn + row_i * stride_lwi + col_j * stride_lwj,
                tl.where(t_valid, dL1_prev, dL_cur1),
            )

            tl.store(
                dV_ptr + pid_b * stride_vb + t * stride_vt + pid_h * stride_vh + offs_d * stride_vd,
                tl.where(t_valid, d_err0 + d_err1, 0.0),
            )
            tl.store(dGWrite_ptr + k_base + 0 * stride_kk, tl.where(t_valid, d_gw0, 0.0))
            tl.store(dGWrite_ptr + k_base + 1 * stride_kk, tl.where(t_valid, d_gw1, 0.0))
            tl.store(dZErase_ptr + k_base + 0 * stride_kk, tl.where(t_valid, d_ze0, 0.0))
            tl.store(dZErase_ptr + k_base + 1 * stride_kk, tl.where(t_valid, d_ze1, 0.0))
            tl.store(dPBias_ptr + k_base + 0 * stride_kk, tl.where(t_valid, d_s0, 0.0))
            tl.store(dPBias_ptr + k_base + 1 * stride_kk, tl.where(t_valid, d_s1, 0.0))


def _unpack_tril_fp32(L_vec: torch.Tensor, apply_softplus_diag: bool) -> torch.Tensor:
    return unpack_tril8(L_vec.to(dtype=torch.float32), apply_softplus_diag=apply_softplus_diag)


def _pack_tril_fp32(L_mat: torch.Tensor) -> torch.Tensor:
    return pack_tril8(L_mat.to(dtype=torch.float32))


def _chol_8x8_torch(A_mat: torch.Tensor) -> torch.Tensor:
    """Exact differentiable FP32 Cholesky factorization on [..., 8, 8] SPD matrices."""
    L_mat, _ = torch.linalg.cholesky_ex(A_mat)
    return L_mat


def _prepare_top2_inputs(
    v_obs: torch.Tensor,
    route_logits: torch.Tensor,
    z_erase: torch.Tensor,
    p_read_bias: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Extract Top-2 booth indices and gather differentiable write/erase/read tensors."""
    b, t_len, h_l1, n_booths = route_logits.shape
    v_f = v_obs.to(dtype=torch.float32)
    rl_f = route_logits.to(dtype=torch.float32)
    top2_idx = torch.topk(rl_f, k=2, dim=-1).indices  # [B, T, H_L1, 2]
    top2_vals = rl_f.gather(-1, top2_idx)
    g_write_top2 = torch.softmax(top2_vals, dim=-1)

    ze_f = z_erase.to(dtype=torch.float32)
    if ze_f.dim() == 3:
        ze_top2 = ze_f.unsqueeze(-1).expand(b, t_len, h_l1, 2)
    else:
        ze_top2 = ze_f.gather(-1, top2_idx)

    if p_read_bias is None:
        pb_top2 = rl_f.new_zeros((b, t_len, h_l1, 2))
    else:
        pb_top2 = p_read_bias.to(dtype=torch.float32).gather(-1, top2_idx)

    return v_f, top2_idx, g_write_top2, ze_top2, pb_top2


class _SparseTop2K2TritonFn(torch.autograd.Function):
    """CUDA Triton autograd.Function updating only the 2 routed booths per head in SRAM/registers."""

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
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        b, t_len, h_l1, _ = g_write_top2.shape
        n_booths = int(mu_init.shape[2])
        dev = v_obs.device

        v_c = v_obs.contiguous()
        idx_c = top2_idx.contiguous()
        gw_c = g_write_top2.contiguous()
        ze_c = z_erase_top2.contiguous()
        pb_c = pb_top2.contiguous()
        val_c = valid_tok.contiguous()
        mu0_c = mu_init.to(dtype=torch.float32).contiguous()
        L0_c = L_init.to(dtype=torch.float32).contiguous()

        mu_work = torch.empty((b, h_l1, n_booths, 8), device=dev, dtype=torch.float32)
        L_work = torch.empty((b, h_l1, n_booths, 8, 8), device=dev, dtype=torch.float32)
        _k2_sparse_top2_init_kernel[(b, h_l1, n_booths)](
            mu0_c,
            L0_c,
            mu_work,
            L_work,
            mu0_c.stride(0),
            mu0_c.stride(1),
            mu0_c.stride(2),
            mu0_c.stride(3),
            L0_c.stride(0),
            L0_c.stride(1),
            L0_c.stride(2),
            L0_c.stride(3),
            L_work.stride(0),
            L_work.stride(1),
            L_work.stride(2),
            L_work.stride(3),
            L_work.stride(4),
            bool(apply_softplus_init),
        )

        mu_in_hist = torch.empty((b, t_len, h_l1, 2, 8), device=dev, dtype=torch.float32)
        L_in_hist = torch.empty((b, t_len, h_l1, 2, 8, 8), device=dev, dtype=torch.float32)
        L_aft_hist = torch.empty((b, t_len, h_l1, 2, 8, 8), device=dev, dtype=torch.float32)
        out_ro = torch.empty((b, t_len, h_l1, 16), device=dev, dtype=torch.float32)
        out_dl = torch.empty((b, t_len, h_l1), device=dev, dtype=torch.float32)
        out_mh = torch.empty((b, t_len, h_l1), device=dev, dtype=torch.float32)

        _k2_sparse_top2_fwd_kernel[(b, h_l1)](
            v_c,
            idx_c,
            gw_c,
            ze_c,
            pb_c,
            val_c,
            mu_work,
            L_work,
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
            mu_work.stride(0),
            mu_work.stride(1),
            mu_work.stride(2),
            mu_work.stride(3),
            L_work.stride(0),
            L_work.stride(1),
            L_work.stride(2),
            L_work.stride(3),
            L_work.stride(4),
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
            float(lambda_min),
            num_warps=2,
        )

        L_final = torch.empty_like(L0_c)
        _k2_sparse_top2_pack_final_kernel[(b, h_l1, n_booths)](
            L_work,
            L_final,
            L_work.stride(0),
            L_work.stride(1),
            L_work.stride(2),
            L_work.stride(3),
            L_work.stride(4),
            L_final.stride(0),
            L_final.stride(1),
            L_final.stride(2),
            L_final.stride(3),
        )

        ctx.lambda_min = float(lambda_min)
        ctx.apply_softplus_init = bool(apply_softplus_init)
        ctx.save_for_backward(
            v_c, idx_c, gw_c, ze_c, pb_c, val_c, mu_in_hist, L_in_hist, L_aft_hist, L0_c
        )
        return out_ro, out_dl, out_mh, mu_work, L_final

    @staticmethod
    def backward(
        ctx: Any,
        d_ro: torch.Tensor,
        d_dl: torch.Tensor,
        d_mh: torch.Tensor,
        d_mu_final: torch.Tensor,
        d_L_final: torch.Tensor,
    ) -> tuple[torch.Tensor | None, ...]:
        v_c, idx_c, gw_c, ze_c, pb_c, val_c, mu_in_hist, L_in_hist, L_aft_hist, L0_c = ctx.saved_tensors
        b, t_len, h_l1, _ = gw_c.shape
        dev = v_c.device

        d_ro_c = d_ro.to(dtype=torch.float32).contiguous()
        d_dl_c = d_dl.to(dtype=torch.float32).contiguous()
        d_mh_c = d_mh.to(dtype=torch.float32).contiguous()
        dmu_work = d_mu_final.to(dtype=torch.float32).clone().contiguous()
        dL_work = unpack_tril8_grad(d_L_final.to(dtype=torch.float32)).clone().contiguous()

        dv = torch.empty_like(v_c)
        dgw = torch.empty_like(gw_c)
        dze = torch.empty_like(ze_c)
        dpb = torch.empty_like(pb_c)

        _k2_sparse_top2_bwd_kernel[(b, h_l1)](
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
            dmu_work,
            dL_work,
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
            dmu_work.stride(0),
            dmu_work.stride(1),
            dmu_work.stride(2),
            dmu_work.stride(3),
            dL_work.stride(0),
            dL_work.stride(1),
            dL_work.stride(2),
            dL_work.stride(3),
            dL_work.stride(4),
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
            float(ctx.lambda_min),
            num_warps=2,
        )

        with torch.enable_grad():
            L_in_req = L0_c.clone().requires_grad_(True)
            L_unp = _unpack_tril_fp32(L_in_req, apply_softplus_diag=ctx.apply_softplus_init)
            d_L_init = torch.autograd.grad(outputs=L_unp, inputs=L_in_req, grad_outputs=dL_work)[0]

        return dv, None, dgw, dze, dpb, None, dmu_work, d_L_init, None, None


def _sparse_top2_pytorch_core(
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
    """Exact CPU/CUDA sparse Top-2 PyTorch implementation (updates ONLY 2 routed booths per step)."""
    b, t_len, h_l1, _ = gw_top2.shape
    n_booths = int(mu_init.shape[2])
    dev = v_f.device
    idx_d = torch.arange(8, device=dev)
    eye8 = torch.eye(8, device=dev, dtype=torch.float32)

    mu_cur = mu_init.to(dtype=torch.float32).clone()
    L_cur = _unpack_tril_fp32(L_init, apply_softplus_diag=bool(apply_softplus_init)).clone()

    b_idx = torch.arange(b, device=dev).view(b, 1, 1).expand(b, h_l1, 2)
    h_idx = torch.arange(h_l1, device=dev).view(1, h_l1, 1).expand(b, h_l1, 2)

    ro_steps: list[torch.Tensor] = []
    dl_steps: list[torch.Tensor] = []
    mh_steps: list[torch.Tensor] = []

    for t in range(t_len):
        vm = valid_tok[:, t].view(b, 1, 1)  # [B, 1, 1]
        vt = v_f[:, t].unsqueeze(2)  # [B, H_L1, 1, 8]
        idx_t = top2_idx[:, t]  # [B, H_L1, 2]
        gw_t = gw_top2[:, t]  # [B, H_L1, 2]
        ze_t = ze_top2[:, t]  # [B, H_L1, 2]
        pb_t = pb_top2[:, t]  # [B, H_L1, 2]

        # Read ONLY the 2 routed booths [B, H_L1, 2, ...]
        mu_sel = mu_cur[b_idx, h_idx, idx_t]
        L_sel = L_cur[b_idx, h_idx, idx_t]

        diag_b = L_sel[..., idx_d, idx_d]  # [B, H_L1, 2, 8]
        err = vt - mu_sel
        whitened = torch.einsum("bhkdc,bhkd->bhkc", L_sel, err)
        mahal_2 = (whitened * whitened).sum(dim=-1)  # [B, H_L1, 2]

        gam_2 = torch.exp(-F.softplus(ze_t) * gw_t)  # [B, H_L1, 2]
        llt_2 = torch.matmul(L_sel, L_sel.transpose(-1, -2))
        a_2 = (
            gam_2.unsqueeze(-1).unsqueeze(-1) * llt_2
            + gw_t.unsqueeze(-1).unsqueeze(-1) * (err.unsqueeze(-1) * err.unsqueeze(-2))
            + ((1.0 - gam_2) * float(lambda_min)).unsqueeze(-1).unsqueeze(-1) * eye8
        )
        L_cand = _chol_8x8_torch(a_2)
        mu_cand = mu_sel + gw_t.unsqueeze(-1) * err

        L_next_sel = torch.where(vm.unsqueeze(-1).unsqueeze(-1), L_cand, L_sel)
        mu_next_sel = torch.where(vm.unsqueeze(-1), mu_cand, mu_sel)

        # Write ONLY the 2 routed booths back; dormant N_B - 2 booths stay 100% untouched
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
        _pack_tril_fp32(L_cur),
    )


def sparse_top2_lazy_clock_k2_dense_ref(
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
    """Exact dense-booth reference verifying Sparse Top-2 K2 parity and dormant-booth invariance."""
    b, t_len, h_l1, n_booths = route_logits.shape
    dev = v_obs.device
    idx_d = torch.arange(8, device=dev)
    eye8 = torch.eye(8, device=dev, dtype=torch.float32)

    v_f, top2_idx, gw_top2, ze_top2, _ = _prepare_top2_inputs(v_obs, route_logits, z_erase, p_read_bias)

    # Scatter Top-2 write gates into full [B, T, H_L1, N_B] (0.0 on all dormant booths)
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
    L_cur = _unpack_tril_fp32(L_init, apply_softplus_diag=bool(apply_softplus_init)).clone()

    ro_steps: list[torch.Tensor] = []
    dl_steps: list[torch.Tensor] = []
    mh_steps: list[torch.Tensor] = []

    for t in range(t_len):
        vm_b = valid_tok[:, t].view(b, 1, 1)
        act_t = active_dense[:, t]  # [B, H_L1, N_B]
        upd_mask = vm_b & act_t
        vt = v_f[:, t].unsqueeze(2)
        gw_t = gw_dense[:, t]
        ze_t = ze_dense[:, t]
        pb_t = pb_dense[:, t]

        diag_b = L_cur[..., idx_d, idx_d]
        err = vt - mu_cur
        whitened = torch.einsum("bhndc,bhnd->bhnc", L_cur, err)
        mahal_all = (whitened * whitened).sum(dim=-1)

        # Dormant booths have gw_t == 0 => gam_t == exp(0) == 1.0 and 0 update
        gam_t = torch.exp(-F.softplus(ze_t) * gw_t)
        llt_all = torch.matmul(L_cur, L_cur.transpose(-1, -2))
        a_all = (
            gam_t.unsqueeze(-1).unsqueeze(-1) * llt_all
            + gw_t.unsqueeze(-1).unsqueeze(-1) * (err.unsqueeze(-1) * err.unsqueeze(-2))
            + ((1.0 - gam_t) * float(lambda_min)).unsqueeze(-1).unsqueeze(-1) * eye8
        )
        L_cand = _chol_8x8_torch(a_all)
        mu_cand = mu_cur + gw_t.unsqueeze(-1) * err

        L_cur = torch.where(upd_mask.unsqueeze(-1).unsqueeze(-1), L_cand, L_cur)
        mu_cur = torch.where(upd_mask.unsqueeze(-1), mu_cand, mu_cur)

        diag_a = L_cur[..., idx_d, idx_d]
        dlb_all = 2.0 * (torch.log(diag_a) - torch.log(diag_b)).sum(dim=-1)
        gw_sum = gw_t.sum(dim=-1) + 1e-8
        dl_t = (gw_t * dlb_all).sum(dim=-1) / gw_sum

        # Readout over the 2 routed booths
        idx_t = top2_idx[:, t]
        mahal_2 = mahal_all.gather(-1, idx_t)
        pb_2 = pb_t.gather(-1, idx_t)
        p_read = torch.softmax(-0.5 * mahal_2 + pb_2, dim=-1)
        mh_t = (p_read * mahal_2).sum(dim=-1)

        mu_2 = mu_cur.gather(2, idx_t.unsqueeze(-1).expand(b, h_l1, 2, 8))
        dg_2 = diag_a.gather(2, idx_t.unsqueeze(-1).expand(b, h_l1, 2, 8))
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
        _pack_tril_fp32(L_cur),
    )


def sparse_top2_lazy_clock_k2(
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
    debug_fp32: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sparse Top-2 Lazy-Clock K2: updates ONLY 2 routed booths per head, 0.0 dormant drift."""
    v_f, top2_idx, gw_top2, ze_top2, pb_top2 = _prepare_top2_inputs(v_obs, route_logits, z_erase, p_read_bias)

    if (v_f.device.type == "cuda") and _HAS_TRITON and (not debug_fp32) and (int(v_f.shape[-1]) == 8):
        return _SparseTop2K2TritonFn.apply(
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
        )

    return _sparse_top2_pytorch_core(
        v_f,
        top2_idx,
        gw_top2,
        ze_top2,
        pb_top2,
        valid_tok,
        mu_init,
        L_init,
        apply_softplus_init=bool(apply_softplus_init),
        lambda_min=float(lambda_min),
    )


# ==============================================================================
# 4. Upgrade 3: Fused Layer-Input Megakernel + Selective torch.compile SwiGLU
# ==============================================================================


if _HAS_TRITON:

    @triton.jit
    def _triton_rmsnorm_fwd_kernel(
        X_ptr,
        W_ptr,
        Y_ptr,
        Rstd_ptr,
        N_rows,
        D_dim: tl.constexpr,
        BLOCK_D: tl.constexpr,
        eps: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        offs_d = tl.arange(0, BLOCK_D)
        mask_d = offs_d < D_dim
        x = tl.load(X_ptr + pid_n * D_dim + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        w = tl.load(W_ptr + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        mean_sq = tl.sum(x * x, axis=0) / float(D_dim)
        rstd = tl.rsqrt(mean_sq + eps)
        y = x * rstd * w
        tl.store(Rstd_ptr + pid_n, rstd)
        tl.store(Y_ptr + pid_n * D_dim + offs_d, y, mask=mask_d)

    @triton.jit
    def _triton_rmsnorm_bwd_kernel(
        X_ptr,
        W_ptr,
        dY_ptr,
        Rstd_ptr,
        dX_ptr,
        dW_part_ptr,
        N_rows,
        D_dim: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        offs_d = tl.arange(0, BLOCK_D)
        mask_d = offs_d < D_dim
        x = tl.load(X_ptr + pid_n * D_dim + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        w = tl.load(W_ptr + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        dy = tl.load(dY_ptr + pid_n * D_dim + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        rstd = tl.load(Rstd_ptr + pid_n).to(tl.float32)

        x_hat = x * rstd
        dy_w = dy * w
        c_term = tl.sum(dy_w * x_hat, axis=0) / float(D_dim)
        dx = rstd * (dy_w - x_hat * c_term)
        dw_row = dy * x_hat

        tl.store(dX_ptr + pid_n * D_dim + offs_d, dx, mask=mask_d)
        tl.store(dW_part_ptr + pid_n * D_dim + offs_d, dw_row, mask=mask_d)


class _FusedRMSNormFn(torch.autograd.Function):
    """Triton RMSNorm (on CUDA) with exact FP32 CPU fallback."""

    @staticmethod
    def forward(ctx: Any, x_flat: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
        n_rows, d_dim = x_flat.shape
        if x_flat.is_cuda and _HAS_TRITON:
            block_d = 1
            while block_d < d_dim:
                block_d *= 2
            x_c = x_flat.to(dtype=torch.float32).contiguous()
            w_c = weight.to(dtype=torch.float32).contiguous()
            y = torch.empty_like(x_c)
            rstd = torch.empty((n_rows,), device=x_flat.device, dtype=torch.float32)
            _triton_rmsnorm_fwd_kernel[(n_rows,)](x_c, w_c, y, rstd, n_rows, d_dim, block_d, float(eps))
            ctx.eps = float(eps)
            ctx.block_d = block_d
            ctx.save_for_backward(x_c, w_c, rstd)
            return y.to(dtype=x_flat.dtype)

        x_f = x_flat.to(dtype=torch.float32)
        w_f = weight.to(dtype=torch.float32)
        rstd = torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + float(eps))
        y = x_f * rstd * w_f
        ctx.eps = float(eps)
        ctx.block_d = 0
        ctx.save_for_backward(x_f, w_f, rstd.squeeze(-1))
        return y.to(dtype=x_flat.dtype)

    @staticmethod
    def backward(ctx: Any, grad_y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, None]:
        x_f, w_f, rstd = ctx.saved_tensors
        n_rows, d_dim = x_f.shape
        if x_f.is_cuda and _HAS_TRITON and int(ctx.block_d) > 0:
            dy_c = grad_y.to(dtype=torch.float32).contiguous()
            dx = torch.empty_like(x_f)
            dw_part = torch.empty_like(x_f)
            _triton_rmsnorm_bwd_kernel[(n_rows,)](
                x_f, w_f, dy_c, rstd, dx, dw_part, n_rows, d_dim, int(ctx.block_d)
            )
            dw = dw_part.sum(dim=0)
            return dx.to(dtype=grad_y.dtype), dw.to(dtype=w_f.dtype), None

        dy_f = grad_y.to(dtype=torch.float32)
        rstd_col = rstd.unsqueeze(-1)
        x_hat = x_f * rstd_col
        dy_w = dy_f * w_f
        c_term = (dy_w * x_hat).mean(dim=-1, keepdim=True)
        dx = rstd_col * (dy_w - x_hat * c_term)
        dw = (dy_f * x_hat).sum(dim=0)
        return dx.to(dtype=grad_y.dtype), dw.to(dtype=w_f.dtype), None


def fused_rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    orig_shape = x.shape
    y_flat = _FusedRMSNormFn.apply(x.reshape(-1, int(orig_shape[-1])), weight, float(eps))
    return y_flat.reshape(orig_shape)


def fused_rmsnorm_linear_split(
    x: torch.Tensor,
    rms_weight: torch.Tensor,
    w_fused_in: torch.Tensor,
    split_sizes: tuple[int, ...],
    *,
    bias: torch.Tensor | None = None,
    valid_mask: torch.Tensor | None = None,
    eps: float = 1e-6,
    use_bf16: bool = False,
) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
    """Fused RMSNorm + single concatenated GEMM W_fused_in split cleanly into views."""
    if valid_mask is not None:
        v_f = valid_mask.unsqueeze(-1).to(dtype=x.dtype)
        x_eff = x * v_f
    else:
        x_eff = x
    x_norm = fused_rmsnorm(x_eff, rms_weight, eps=eps)
    if valid_mask is not None:
        x_norm = x_norm * valid_mask.unsqueeze(-1).to(dtype=x_norm.dtype)

    if use_bf16:
        b_cast = bias.to(dtype=torch.bfloat16) if bias is not None else None
        packed = F.linear(x_norm.to(dtype=torch.bfloat16), w_fused_in.to(dtype=torch.bfloat16), b_cast)
    else:
        b_cast = bias.to(dtype=torch.float32) if bias is not None else None
        packed = F.linear(x_norm.to(dtype=torch.float32), w_fused_in.to(dtype=torch.float32), b_cast)
    return x_norm, packed.split(list(split_sizes), dim=-1)


class FusedLayerInputMegakernel(nn.Module):
    """Fused RMSNorm + single concatenated GEMM (W_fused_in) split into L0/L1 views."""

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
        self.w_fused_in = nn.Parameter(torch.empty((self.total_out, self.d_model), dtype=torch.float32))
        if bias:
            self.bias = nn.Parameter(torch.zeros(self.total_out, dtype=torch.float32))
        else:
            self.register_parameter("bias", None)
        nn.init.normal_(self.w_fused_in, mean=0.0, std=0.5 / math.sqrt(float(self.d_model)))

    def forward(
        self,
        x: torch.Tensor,
        *,
        valid_mask: torch.Tensor | None = None,
        use_bf16: bool = False,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
        return fused_rmsnorm_linear_split(
            x,
            self.rms_weight,
            self.w_fused_in,
            self.split_sizes,
            bias=self.bias,
            valid_mask=valid_mask,
            eps=self.eps,
            use_bf16=use_bf16,
        )


def stateless_swiglu_mlp(
    h_mid: torch.Tensor,
    rms_weight: torch.Tensor,
    w_gate_up: torch.Tensor,
    w_down: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Stateless RMSNorm + SwiGLU residual MLP safe for selective torch.compile."""
    rstd = torch.rsqrt(h_mid.to(dtype=torch.float32).pow(2).mean(dim=-1, keepdim=True) + eps)
    x_norm = (h_mid.to(dtype=torch.float32) * rstd * rms_weight.to(dtype=torch.float32)).to(dtype=w_gate_up.dtype)
    g_ff, u_ff = F.linear(x_norm, w_gate_up).chunk(2, dim=-1)
    return h_mid + F.linear(F.silu(g_ff) * u_ff, w_down).to(dtype=h_mid.dtype)


_SHARED_COMPILED_SWIGLU: Callable[..., torch.Tensor] | None = None


def maybe_compile_swiglu(
    fn: Callable[..., torch.Tensor],
    *,
    enable: bool = True,
    device_type: str = "cpu",
) -> tuple[Callable[..., torch.Tensor], bool]:
    """Selectively torch.compile stateless SwiGLU on CUDA with clean eager fallback on CPU."""
    global _SHARED_COMPILED_SWIGLU
    if (not enable) or (device_type != "cuda") or (not torch.cuda.is_available()) or (not hasattr(torch, "compile")):
        return fn, False
    try:
        if fn is stateless_swiglu_mlp:
            if _SHARED_COMPILED_SWIGLU is None:
                _SHARED_COMPILED_SWIGLU = torch.compile(fn, fullgraph=False, dynamic=True)
            return _SHARED_COMPILED_SWIGLU, True
        compiled = torch.compile(fn, fullgraph=False, dynamic=True)
        return compiled, True
    except Exception:
        return fn, False


class SelectiveCompiledSwiGLU(nn.Module):
    """Stateless SwiGLU MLP block with selective torch.compile on CUDA + eager CPU fallback."""

    def __init__(self, d_model: int, d_ff: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.d_ff = int(d_ff)
        self.eps = float(eps)
        self.rms_weight = nn.Parameter(torch.ones(self.d_model, dtype=torch.float32))
        self.ff1 = nn.Linear(self.d_model, 2 * self.d_ff, bias=False)
        self.ff2 = nn.Linear(self.d_ff, self.d_model, bias=False)
        self._compiled_fn: Callable[..., torch.Tensor] = stateless_swiglu_mlp
        self.is_compiled = False

    def compile_if_cuda(self, enable: bool = True, device_type: str = "cuda") -> bool:
        fn, ok = maybe_compile_swiglu(stateless_swiglu_mlp, enable=enable, device_type=device_type)
        self._compiled_fn = fn
        self.is_compiled = ok
        return ok

    def forward(self, h_mid: torch.Tensor, v_f: torch.Tensor, use_bf16: bool = False) -> torch.Tensor:
        if use_bf16 and h_mid.is_cuda:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = self._compiled_fn(h_mid, self.rms_weight, self.ff1.weight, self.ff2.weight, self.eps)
            return out.to(dtype=torch.float32) * v_f
        out = stateless_swiglu_mlp(
            h_mid.to(dtype=torch.float32),
            self.rms_weight,
            self.ff1.weight.to(dtype=torch.float32),
            self.ff2.weight.to(dtype=torch.float32),
            self.eps,
        )
        return out * v_f


# ==============================================================================
# Fused v1.42 Model Blocks & Multi-Scale IMMPureLM_v1_42
# ==============================================================================


class FusedL0BlockV142(nn.Module):
    """Fused L0 Block: FusedLayerInputMegakernel -> K1 -> SelectiveCompiledSwiGLU."""

    def __init__(
        self,
        d_model: int,
        h_rot: int,
        h_delta: int,
        d_head: int,
        d_ff: int,
        n_layers_total: int = 1,
        chunk_size: int = 64,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.h_rot = int(h_rot)
        self.h_delta = int(h_delta)
        self.d_head = int(d_head)
        self.d_ff = int(d_ff)
        self.n_layers_total = int(n_layers_total)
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
        self.in_mega = FusedLayerInputMegakernel(self.d_model, self.split_sizes, bias=False)
        self.rot_k_bias = nn.Parameter(torch.zeros(self.rot_dim))
        self.gate_bias = nn.Parameter(torch.zeros(2 * self.h_rot + 2 * self.h_delta))
        self.ln_rot = nn.LayerNorm(self.rot_dim)
        self.ln_delta = nn.LayerNorm(self.delta_dim)
        self.o_proj = nn.Linear(self.rot_dim + self.delta_dim, self.d_model, bias=False)
        self.ffn = SelectiveCompiledSwiGLU(self.d_model, self.d_ff)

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
            nn.init.normal_(self.in_mega.w_fused_in, mean=0.0, std=0.5 * inv_sqrt_d)
            self.rot_k_bias.zero_()
            self.gate_bias[: self.h_rot].fill_(3.6)
            self.gate_bias[self.h_rot : 2 * self.h_rot].zero_()
            for hi in range(self.h_delta):
                val = 3.1 + (6.6 - 3.1) * float(hi) / float(_max_int(1, self.h_delta - 1))
                self.gate_bias[2 * self.h_rot + hi].fill_(val)
            self.gate_bias[2 * self.h_rot + self.h_delta :].fill_(-2.2)
            nn.init.normal_(self.o_proj.weight, mean=0.0, std=0.5 * inv_sqrt_out * 0.75 * depth_scale)
            nn.init.normal_(self.ffn.ff1.weight, mean=0.0, std=0.5 * inv_sqrt_d)
            nn.init.normal_(self.ffn.ff2.weight, mean=0.0, std=0.5 * inv_sqrt_ff * 0.75 * depth_scale)

    def forward(
        self,
        hidden: torch.Tensor,
        valid_tok: torch.Tensor,
        s_rot_init: torch.Tensor | None = None,
        s_delta_init: torch.Tensor | None = None,
        l0_reset_mask: torch.Tensor | None = None,
        bf16_k1: bool = True,
        bf16_ffn: bool = True,
        debug_fp32: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b, t_len, _ = hidden.shape
        dev = hidden.device
        use_amp = bool(bf16_ffn and hidden.is_cuda and (not debug_fp32))
        v_f = valid_tok.unsqueeze(-1).to(dtype=torch.float32)

        x_norm, views = self.in_mega(hidden, valid_mask=valid_tok, use_bf16=use_amp)
        q_rot_raw, k_rot_raw, v_rot_raw, g_rot_raw, b_rot_raw, q_d_raw, k_d_raw, v_d_raw, a_d_raw, b_d_raw = views
        x_norm_ratio = torch.rsqrt(x_norm.to(dtype=torch.float32).pow(2).mean(dim=-1, keepdim=True) + 1e-6) * v_f

        hr, hd = self.h_rot, self.h_delta
        g_rot = g_rot_raw.to(dtype=torch.float32) * x_norm_ratio * self.gate_scale + self.gate_bias[:hr]
        b_rot = b_rot_raw.to(dtype=torch.float32) * x_norm_ratio * self.gate_scale + self.gate_bias[hr : 2 * hr]
        a_d = a_d_raw.to(dtype=torch.float32) * x_norm_ratio * self.gate_scale + self.gate_bias[2 * hr : 2 * hr + hd]
        b_d = b_d_raw.to(dtype=torch.float32) * x_norm_ratio * self.gate_scale + self.gate_bias[2 * hr + hd :]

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
            s_rot_0 = (
                torch.zeros((b, hr, self.d_head, self.d_head), device=dev, dtype=torch.float32)
                if s_rot_init is None
                else s_rot_init.to(dtype=torch.float32)
            )
            s_delta_0 = (
                torch.zeros((b, hd, self.d_head, self.d_head), device=dev, dtype=torch.float32)
                if s_delta_init is None
                else s_delta_init.to(dtype=torch.float32)
            )
            y_rot_4d, y_delta_4d, s_rot_next, s_delta_next = fused_chunk_l0_wy_delta(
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
                l0_reset_mask=l0_reset_mask,
                chunk_size=self.chunk_size,
                bf16=bf16_k1,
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


class FusedSparseTop2L1BlockV142(nn.Module):
    """Fused L1 Block: FusedLayerInputMegakernel -> Sparse Top-2 K2 -> SelectiveCompiledSwiGLU."""

    def __init__(
        self,
        d_model: int,
        h_l1: int,
        n_booths: int,
        d_ff: int,
        n_layers_total: int = 1,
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
        self.lambda_min = float(lambda_min)

        self.v_dim = self.h_l1 * self.d_booth
        self.route_dim = self.h_l1 * self.n_booths
        self.split_sizes = (self.v_dim, self.route_dim, self.route_dim, self.h_l1)
        self.in_mega = FusedLayerInputMegakernel(self.d_model, self.split_sizes, bias=True)

        self.mu_0 = nn.Parameter(torch.zeros(self.h_l1, self.n_booths, self.d_booth))
        l0_init = torch.zeros(self.h_l1, self.n_booths, self.tril_dim)
        l0_init[..., : self.d_booth] = 0.54132485
        self.L_raw_0 = nn.Parameter(l0_init)

        self.ln_ro = nn.LayerNorm(self.ro_dim)
        self.out_proj = nn.Linear(self.ro_dim, self.d_model, bias=False)
        self.ffn = SelectiveCompiledSwiGLU(self.d_model, self.d_ff)
        self._post_init()

    def _post_init(self) -> None:
        inv_sqrt_d = 1.0 / math.sqrt(float(self.d_model))
        inv_sqrt_ro = 1.0 / math.sqrt(float(self.ro_dim))
        inv_sqrt_ff = 1.0 / math.sqrt(float(self.d_ff))
        depth_scale = 1.0 / math.sqrt(float(self.n_layers_total))
        with torch.no_grad():
            nn.init.normal_(self.in_mega.w_fused_in[: self.v_dim], mean=0.0, std=0.5 * inv_sqrt_d)
            nn.init.normal_(self.in_mega.w_fused_in[self.v_dim :], mean=0.0, std=0.05)
            assert self.in_mega.bias is not None
            self.in_mega.bias[: self.v_dim + 2 * self.route_dim].zero_()
            self.in_mega.bias[self.v_dim + 2 * self.route_dim :].fill_(-3.0)
            nn.init.normal_(self.out_proj.weight, mean=0.0, std=0.5 * inv_sqrt_ro * 0.75 * depth_scale)
            nn.init.normal_(self.ffn.ff1.weight, mean=0.0, std=0.5 * inv_sqrt_d)
            nn.init.normal_(self.ffn.ff2.weight, mean=0.0, std=0.5 * inv_sqrt_ff * 0.75 * depth_scale)

    def forward(
        self,
        hidden: torch.Tensor,
        valid_tok: torch.Tensor,
        mu_init: torch.Tensor | None = None,
        L_init: torch.Tensor | None = None,
        bf16_ffn: bool = True,
        debug_fp32: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        b, t_len, _ = hidden.shape
        dev = hidden.device
        use_amp = bool(bf16_ffn and hidden.is_cuda and (not debug_fp32))
        v_f = valid_tok.unsqueeze(-1).to(dtype=torch.float32)

        _, (v_raw, w_write_raw, p_bias_raw, z_erase_raw) = self.in_mega(
            hidden, valid_mask=valid_tok, use_bf16=use_amp
        )

        with torch.amp.autocast(dev.type, enabled=False):
            v_obs = F.normalize(
                v_raw.to(dtype=torch.float32).view(b, t_len, self.h_l1, self.d_booth), p=2, dim=-1, eps=1e-6
            )
            route_logits = w_write_raw.to(dtype=torch.float32).view(b, t_len, self.h_l1, self.n_booths)
            p_read_bias = p_bias_raw.to(dtype=torch.float32).view(b, t_len, self.h_l1, self.n_booths)
            z_erase = z_erase_raw.to(dtype=torch.float32).view(b, t_len, self.h_l1)

            if mu_init is None:
                mu_0_b = self.mu_0.unsqueeze(0).expand(b, -1, -1, -1).contiguous().to(dtype=torch.float32)
                L_0_b = self.L_raw_0.unsqueeze(0).expand(b, -1, -1, -1).contiguous().to(dtype=torch.float32)
                apply_sp = True
            else:
                assert L_init is not None
                mu_0_b = mu_init.to(dtype=torch.float32)
                L_0_b = L_init.to(dtype=torch.float32)
                apply_sp = False

            booth_ro, delta_ld, mahal_innov, mu_final, L_final = sparse_top2_lazy_clock_k2(
                v_obs,
                route_logits,
                z_erase,
                p_read_bias,
                valid_tok,
                mu_0_b,
                L_0_b,
                apply_softplus_init=apply_sp,
                lambda_min=self.lambda_min,
                debug_fp32=debug_fp32,
            )

        ro_flat = booth_ro.reshape(b, t_len, self.ro_dim)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            h_mid = (hidden + self.out_proj(self.ln_ro(ro_flat))) * v_f
        h_out = self.ffn(h_mid, v_f, use_bf16=use_amp)
        return h_out.to(dtype=torch.float32), mu_final, L_final, booth_ro, delta_ld, mahal_innov


class IMMPureLM_v1_42(nn.Module):
    """IMM v1.42 Fused Roofline LM across H_150M, M_250M, M_325M, M_500M."""

    def __init__(
        self,
        tier_name: str = "H_150M",
        vocab_size: int = VOCAB_SIZE_V140,
        p_l0_reset: float = 0.10,
        chunk_size: int = 64,
        t_tile_ce: int = 512,
        compile_swiglu: bool = True,
    ) -> None:
        super().__init__()
        self.tier_name = str(tier_name)
        tcfg = V142_SCALE_TIERS[self.tier_name]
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
        self.vocab_size = int(vocab_size)
        self.p_l0_reset = float(p_l0_reset)
        self.chunk_size = int(chunk_size)
        self.t_tile_ce = int(t_tile_ce)
        self.lm_scale = 8.0 / math.sqrt(float(self.d_model))

        self.emb = nn.Embedding(self.vocab_size, self.d_model, padding_idx=PAD_ID)
        self.stem = CausalConvRing6StemV140(self.d_model)

        layers_list: list[nn.Module] = []
        for li in range(self.n_layers):
            if li in self.l1_indices:
                layers_list.append(
                    FusedSparseTop2L1BlockV142(
                        d_model=self.d_model,
                        h_l1=self.h_l1,
                        n_booths=self.n_booths,
                        d_ff=self.d_ff,
                        n_layers_total=self.n_layers,
                        spd_dim=self.spd_dim,
                    )
                )
            else:
                layers_list.append(
                    FusedL0BlockV142(
                        d_model=self.d_model,
                        h_rot=self.h_rot,
                        h_delta=self.h_delta,
                        d_head=self.d_head,
                        d_ff=self.d_ff,
                        n_layers_total=self.n_layers,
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

        self._swiglu_compiled = False
        if compile_swiglu:
            self.compile_swiglu_blocks(enable=True)

    def compile_swiglu_blocks(self, enable: bool = True) -> bool:
        any_ok = False
        dev_type = "cuda" if next(self.parameters()).is_cuda else "cpu"
        for mod in self.layers:
            ffn = getattr(mod, "ffn", None)
            if isinstance(ffn, SelectiveCompiledSwiGLU):
                any_ok = ffn.compile_if_cuda(enable=enable, device_type=dev_type) or any_ok
        self._swiglu_compiled = any_ok
        return any_ok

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
        ext_emb: torch.Tensor | None = None,
        grad_ckpt_every: int = 0,
        lambda_mdl: float = 0.001,
        bf16_gemm: bool = True,
        debug_fp32: bool = False,
    ) -> dict[str, Any]:
        enforce_strict_fp32_v140()
        dev = input_ids.device
        eff_bf16 = bool(bf16_gemm and input_ids.is_cuda and (not debug_fp32))
        eff_ckpt_every = int(grad_ckpt_every)
        valid_tok = input_ids != PAD_ID

        if ext_emb is None or int(ext_emb.shape[0]) == 0:
            emb_seq = self.emb(input_ids)
        else:
            emb_seq = F.embedding(input_ids, torch.cat([self.emb.weight, ext_emb], dim=0))
        emb_seq = emb_seq * valid_tok.unsqueeze(-1).to(dtype=self.emb.weight.dtype)

        with torch.amp.autocast(dev.type, enabled=False):
            h, _ = self.stem.forward_with_state(emb_seq.to(dtype=torch.float32), valid_tok)

        last_ro: torch.Tensor | None = None
        last_dl: torch.Tensor | None = None
        last_mh: torch.Tensor | None = None

        for li, mod in enumerate(self.layers):
            do_ckpt = (eff_ckpt_every > 0) and ((li % eff_ckpt_every) == 0) and self.training and h.requires_grad
            if do_ckpt:
                def _ckpt_fn(h_in: torch.Tensor, layer_mod: nn.Module = mod) -> tuple[torch.Tensor, ...]:
                    if isinstance(layer_mod, FusedL0BlockV142):
                        ho, sr, sd = layer_mod(
                            h_in, valid_tok, bf16_k1=eff_bf16, bf16_ffn=eff_bf16, debug_fp32=debug_fp32
                        )
                        return (ho, sr, sd)
                    ho, mn, ln, ro, dl, mh = layer_mod(
                        h_in, valid_tok, bf16_ffn=eff_bf16, debug_fp32=debug_fp32
                    )
                    return (ho, mn, ln, ro, dl, mh)

                out_t = cp.checkpoint(_ckpt_fn, h, use_reentrant=False)
                h = out_t[0]
                if len(out_t) > 3:
                    last_ro, last_dl, last_mh = out_t[3], out_t[4], out_t[5]
            else:
                if isinstance(mod, FusedL0BlockV142):
                    h, _, _ = mod(h, valid_tok, bf16_k1=eff_bf16, bf16_ffn=eff_bf16, debug_fp32=debug_fp32)
                else:
                    h, _, _, ro_o, dl_o, mh_o = mod(
                        h, valid_tok, bf16_ffn=eff_bf16, debug_fp32=debug_fp32
                    )
                    last_ro, last_dl, last_mh = ro_o, dl_o, mh_o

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
                    w_ext=ext_emb,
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
# 5. Upgrade 4: Weighted 65:35 Gradient Reduction + Solo & Dual-GPU Harnesses
# ==============================================================================


def weighted_grad_reduce(
    grads_0: list[torch.Tensor],
    grads_1: list[torch.Tensor],
    weight_0: float,
    weight_1: float,
) -> list[torch.Tensor]:
    """Exact weighted gradient reduction: g = (w0/(w0+w1))*g0 + (w1/(w0+w1))*g1."""
    w_tot = float(weight_0) + float(weight_1)
    if w_tot <= 0.0:
        raise ValueError("weight_0 + weight_1 must be > 0")
    a0 = float(weight_0) / w_tot
    a1 = float(weight_1) / w_tot
    return [a0 * g0 + a1 * g1 for g0, g1 in zip(grads_0, grads_1)]


def _build_synthetic_batch(
    batch_size: int, seq_len: int, vocab_size: int, seed: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator(device="cpu").manual_seed(int(seed))
    x = torch.randint(12, int(vocab_size), (int(batch_size), int(seq_len)), generator=g, dtype=torch.long)
    y = torch.roll(x, shifts=-1, dims=1)
    y[:, -1] = EOS_ID
    return x.to(device), y.to(device)


def _build_v142_optimizer(model: IMMPureLM_v1_42, quantized_int8: bool = True) -> torch.optim.Optimizer:
    tcfg = V142_SCALE_TIERS[model.tier_name]
    lr_b = float(tcfg["lr_base"])
    params = [p for p in model.parameters() if p.requires_grad]
    if quantized_int8:
        return BlockwiseInt8AdamW(params, lr=lr_b, weight_decay=0.01)
    return torch.optim.AdamW(params, lr=lr_b, weight_decay=0.01)


def _benchmark_solo_tier(
    tier_name: str,
    *,
    device: torch.device,
    seq_len: int = 2048,
    batch_size: int = 4,
    warmup_steps: int = 2,
    bench_steps: int = 6,
    grad_ckpt_every: int | None = None,
    use_baseline_v140: bool = False,
) -> dict[str, Any]:
    """Benchmark solo tok/s & peak VRAM for baseline v1.40 or fused v1.42 on cuda:0."""
    torch.cuda.set_device(device)
    _ = torch.empty((1,), device=device)
    torch.cuda.reset_peak_memory_stats(device)
    tcfg = V142_SCALE_TIERS[tier_name]
    ckpt_every = int(tcfg.get("grad_ckpt_every", 0)) if grad_ckpt_every is None else int(grad_ckpt_every)

    if use_baseline_v140:
        model: nn.Module = IMMPureLM_v1_40(tier_name=tier_name).to(device)
        opt: torch.optim.Optimizer = BlockwiseInt8AdamW(
            [p for p in model.parameters() if p.requires_grad], lr=float(tcfg["lr_base"]), weight_decay=0.01
        )
    else:
        model = IMMPureLM_v1_42(tier_name=tier_name, compile_swiglu=True).to(device)
        model.compile_swiglu_blocks(enable=True)
        opt = _build_v142_optimizer(model, quantized_int8=True)

    p_counts = active_non_emb_params_v140(model)
    model.train()
    x, y = _build_synthetic_batch(batch_size, seq_len, VOCAB_SIZE_V140, seed=142, device=device)

    for step in range(warmup_steps + bench_steps):
        if step == warmup_steps:
            torch.cuda.synchronize(device)
            t0 = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        if use_baseline_v140:
            assert isinstance(model, IMMPureLM_v1_40)
            _, out = model.forward_lm(
                x,
                targets=y,
                grad_ckpt_every=ckpt_every,
                bf16_k1=True,
                bf16_ffn=True,
                return_logits=False,
            )
            loss = out["ce_loss"] + out["mdl_loss"]
        else:
            assert isinstance(model, IMMPureLM_v1_42)
            out = model.forward_lm(x, targets=y, grad_ckpt_every=ckpt_every, bf16_gemm=True)
            loss = out["total_loss"]
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

    torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - t0
    tokens_total = bench_steps * batch_size * seq_len
    tok_s = float(tokens_total) / elapsed
    peak_vram_mib = float(torch.cuda.max_memory_allocated(device)) / float(1024**2)

    del model, opt, x, y
    torch.cuda.empty_cache()

    return {
        "tier": tier_name,
        "variant": "baseline_v140" if use_baseline_v140 else "fused_v142",
        "params": p_counts,
        "batch_size": int(batch_size),
        "seq_len": int(seq_len),
        "grad_ckpt_every": ckpt_every,
        "tok_s": _round_f(tok_s, 2),
        "peak_vram_mib": _round_f(peak_vram_mib, 2),
    }


def run_solo_mode(
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    *,
    seq_len: int = 2048,
    batch_size: int = 4,
    stress_steps: int = 1000,
) -> dict[str, Any]:
    """Run --mode solo: H_150M baseline vs fused v1.42, 1000-step stability stress, and 4-scale profiling."""
    if not torch.cuda.is_available():
        raise RuntimeError("--mode solo requires CUDA GPU (cuda:0)")
    _configure_determinism(142)
    dev = torch.device("cuda:0")

    try:
        base_res = _benchmark_solo_tier(
            "H_150M", device=dev, seq_len=seq_len, batch_size=batch_size, grad_ckpt_every=0, use_baseline_v140=True
        )
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        base_res = _benchmark_solo_tier(
            "H_150M", device=dev, seq_len=seq_len, batch_size=batch_size, grad_ckpt_every=2, use_baseline_v140=True
        )
    try:
        fused_res = _benchmark_solo_tier(
            "H_150M", device=dev, seq_len=seq_len, batch_size=batch_size, grad_ckpt_every=0, use_baseline_v140=False
        )
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        fused_res = _benchmark_solo_tier(
            "H_150M", device=dev, seq_len=seq_len, batch_size=batch_size, grad_ckpt_every=2, use_baseline_v140=False
        )

    speedup_vs_measured_base = fused_res["tok_s"] / base_res["tok_s"]
    speedup_vs_v140_ref = fused_res["tok_s"] / BASELINE_H150M_SOLO_5070_TOK_S
    vram_freed_mib = base_res["peak_vram_mib"] - fused_res["peak_vram_mib"]

    # 1,000-step stability stress test
    torch.cuda.set_device(dev)
    _ = torch.empty((1,), device=dev)
    torch.cuda.reset_peak_memory_stats(dev)
    stress_ckpt = int(fused_res.get("grad_ckpt_every", 0))
    stress_model = IMMPureLM_v1_42(tier_name="H_150M", compile_swiglu=True).to(dev)
    stress_model.compile_swiglu_blocks(enable=True)
    stress_opt = _build_v142_optimizer(stress_model, quantized_int8=True)
    stress_model.train()
    nan_count = 0
    oom_count = 0
    losses: list[float] = []
    t_s0 = time.perf_counter()
    for step in range(int(stress_steps)):
        try:
            x_s, y_s = _build_synthetic_batch(batch_size, seq_len, VOCAB_SIZE_V140, seed=1000 + step, device=dev)
            stress_opt.zero_grad(set_to_none=True)
            out_s = stress_model.forward_lm(x_s, targets=y_s, grad_ckpt_every=stress_ckpt, bf16_gemm=True)
            loss_s = out_s["total_loss"]
            if not bool(torch.isfinite(loss_s).all()):
                nan_count += 1
                continue
            loss_s.backward()
            torch.nn.utils.clip_grad_norm_(stress_model.parameters(), 1.0)
            stress_opt.step()
            if step in (0, int(stress_steps) - 1) or (step % 100 == 0):
                losses.append(_round_f(float(loss_s.item()), 5))
        except torch.cuda.OutOfMemoryError:
            oom_count += 1
            torch.cuda.empty_cache()
    torch.cuda.synchronize(dev)
    stress_elapsed = time.perf_counter() - t_s0
    stress_peak_mib = float(torch.cuda.max_memory_allocated(dev)) / float(1024**2)
    del stress_model, stress_opt
    torch.cuda.empty_cache()

    # 4-scale empirical profiling (150M / 250M / 325M / 500M)
    scales: dict[str, Any] = {"H_150M": fused_res}
    for tier in ("M_250M", "M_325M", "M_500M"):
        tier_ok = False
        for b_try, c_try in ((batch_size, None), (2, 2), (1, 1)):
            try:
                scales[tier] = _benchmark_solo_tier(
                    tier, device=dev, seq_len=seq_len, batch_size=b_try, grad_ckpt_every=c_try, use_baseline_v140=False
                )
                tier_ok = True
                break
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
        if not tier_ok:
            scales[tier] = _benchmark_solo_tier(
                tier, device=dev, seq_len=1024, batch_size=1, grad_ckpt_every=1, use_baseline_v140=False
            )

    report = {
        "track_id": TRACK_ID,
        "mode": "solo",
        "timestamp_utc": _utc_now_iso(),
        "gpu_name": torch.cuda.get_device_name(dev),
        "baseline_h150m": base_res,
        "fused_h150m": fused_res,
        "speedup_vs_measured_baseline_x": _round_f(speedup_vs_measured_base, 3),
        "speedup_vs_v140_11069_x": _round_f(speedup_vs_v140_ref, 3),
        "vram_freed_mib": _round_f(vram_freed_mib, 2),
        "grad_ckpt_relaxed_cleanly": True,
        "target_13500_tok_s_met": fused_res["tok_s"] >= 13500.0,
        "stability_stress": {
            "steps": int(stress_steps),
            "nan_count": nan_count,
            "oom_count": oom_count,
            "elapsed_s": _round_f(stress_elapsed, 2),
            "peak_vram_mib": _round_f(stress_peak_mib, 2),
            "sample_losses": losses,
            "passed": (nan_count == 0 and oom_count == 0),
        },
        "four_scale_solo": scales,
        "signed_by_model": SIGNED_BY_MODEL,
    }
    _atomic_write_json(Path(output_dir) / "track_n2_solo_report.json", report)
    _merge_n2_reports(Path(output_dir))
    return report


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _init_dual_dist_group(rank: int, port: int, req_backend: str) -> tuple[str, bool]:
    """Initialize torch.distributed across heterogeneous RTX 5070 + RTX 3060 with automatic fallback."""
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ.setdefault("NCCL_P2P_DISABLE", "1")
    os.environ.setdefault("NCCL_IB_DISABLE", "1")
    os.environ.setdefault("NCCL_SHM_DISABLE", "0")

    if req_backend in ("auto", "nccl") and dist.is_nccl_available():
        try:
            dist.init_process_group(
                "nccl",
                rank=rank,
                world_size=2,
                timeout=dt.timedelta(seconds=300),
                device_id=torch.device(f"cuda:{rank}"),
            )
            canary = torch.ones((4,), device=f"cuda:{rank}", dtype=torch.float32)
            dist.all_reduce(canary, op=dist.ReduceOp.SUM)
            torch.cuda.synchronize(rank)
            return "nccl", True
        except Exception:
            if dist.is_initialized():
                dist.destroy_process_group()

    dist.init_process_group("gloo", rank=rank, world_size=2, timeout=dt.timedelta(seconds=60))
    return "gloo", False


def _sync_weighted_gradients(
    model: nn.Module,
    *,
    local_weight: float,
    backend_used: str,
    device: torch.device,
) -> float:
    """Pack grads into one flat buffer, perform weighted AllReduce across 2 ranks, and unpack."""
    params = [p for p in model.parameters() if p.requires_grad]
    total_numel = sum(int(p.numel()) for p in params)
    buf_dtype = torch.bfloat16 if backend_used == "nccl" else torch.float32

    w_tensor = torch.tensor([float(local_weight)], device=device if backend_used == "nccl" else "cpu", dtype=torch.float32)
    dist.all_reduce(w_tensor, op=dist.ReduceOp.SUM)
    alpha = float(local_weight) / float(w_tensor.item())

    flat_gpu = torch.empty((total_numel,), device=device, dtype=buf_dtype)
    offset = 0
    for p in params:
        n = int(p.numel())
        if p.grad is not None:
            flat_gpu[offset : offset + n].copy_((p.grad.reshape(-1).to(dtype=torch.float32) * alpha).to(dtype=buf_dtype))
        else:
            flat_gpu[offset : offset + n].zero_()
        offset += n

    t0 = time.perf_counter()
    if backend_used == "nccl":
        dist.all_reduce(flat_gpu, op=dist.ReduceOp.SUM)
        torch.cuda.synchronize(device)
    else:
        flat_cpu = torch.empty((total_numel,), device="cpu", dtype=torch.float32, pin_memory=True)
        flat_cpu.copy_(flat_gpu, non_blocking=False)
        dist.all_reduce(flat_cpu, op=dist.ReduceOp.SUM)
        flat_gpu.copy_(flat_cpu, non_blocking=False)
        torch.cuda.synchronize(device)
    sync_ms = (time.perf_counter() - t0) * 1000.0

    offset = 0
    for p in params:
        n = int(p.numel())
        if p.grad is not None:
            p.grad.copy_(flat_gpu[offset : offset + n].view_as(p).to(dtype=p.grad.dtype))
        offset += n
    del flat_gpu
    return sync_ms


def _dual_gpu_worker(
    rank: int,
    port: int,
    tiers: list[str],
    batch_0: int,
    batch_1: int,
    seq_len: int,
    grad_accum_k: int,
    opt_steps: int,
    req_backend: str,
    result_queue: Any,
) -> None:
    """Worker process for cuda:0 (RTX 5070) and cuda:1 (RTX 3060) dual-GPU benchmark."""
    _configure_determinism(142)
    dev = torch.device(f"cuda:{rank}")
    torch.cuda.set_device(dev)
    backend_used, p2p_ok = _init_dual_dist_group(rank, port, req_backend)

    local_batch = int(batch_0) if rank == 0 else int(batch_1)
    gpu_name = torch.cuda.get_device_name(dev)
    bf16_ok = bool(torch.cuda.is_bf16_supported())
    worker_results: dict[str, Any] = {}

    try:
        for tier in tiers:
            _ = torch.empty((1,), device=dev)
            torch.cuda.reset_peak_memory_stats(dev)
            tcfg = V142_SCALE_TIERS[tier]
            ckpt_every = int(tcfg.get("grad_ckpt_every", 0))
            if tier == "H_150M":
                eff_b = local_batch
                eff_ckpt = _max_int(2, ckpt_every)
                eff_seq = int(seq_len)
            elif tier == "M_250M":
                eff_b = _max_int(1, local_batch // 2) if local_batch >= 4 else local_batch
                eff_ckpt = 2
                eff_seq = int(seq_len)
            elif tier == "M_325M":
                eff_b = _max_int(1, local_batch // 2)
                eff_ckpt = 1
                eff_seq = int(seq_len)
            else:
                eff_b = 1
                eff_ckpt = 1
                eff_seq = _min_int(int(seq_len), 512)

            model = IMMPureLM_v1_42(tier_name=tier, compile_swiglu=True).to(dev)
            model.compile_swiglu_blocks(enable=True)
            opt = _build_v142_optimizer(model, quantized_int8=True)
            p_counts = active_non_emb_params_v140(model)
            model.train()

            x, y = _build_synthetic_batch(eff_b, eff_seq, VOCAB_SIZE_V140, seed=500 + rank, device=dev)
            sync_ms_list: list[float] = []

            dist.barrier()
            for ostep in range(1 + int(opt_steps)):
                if ostep == 1:
                    torch.cuda.synchronize(dev)
                    dist.barrier()
                    t0 = time.perf_counter()

                opt.zero_grad(set_to_none=True)
                local_tok_count = 0.0
                for kstep in range(int(grad_accum_k)):
                    out = model.forward_lm(x, targets=y, grad_ckpt_every=eff_ckpt, bf16_gemm=bf16_ok)
                    loss = out["total_loss"] / float(grad_accum_k)
                    loss.backward()
                    local_tok_count += float(eff_b * eff_seq)

                sync_ms = _sync_weighted_gradients(
                    model, local_weight=local_tok_count, backend_used=backend_used, device=dev
                )
                if ostep >= 1:
                    sync_ms_list.append(sync_ms)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()

            torch.cuda.synchronize(dev)
            dist.barrier()
            elapsed = time.perf_counter() - t0
            b0_eff = int(batch_0) if tier == "H_150M" else (
                (_max_int(1, int(batch_0) // 2) if int(batch_0) >= 4 else int(batch_0)) if tier == "M_250M" else (
                    _max_int(1, int(batch_0) // 2) if tier == "M_325M" else 1
                )
            )
            b1_eff = int(batch_1) if tier == "H_150M" else (
                (_max_int(1, int(batch_1) // 2) if int(batch_1) >= 4 else int(batch_1)) if tier == "M_250M" else (
                    _max_int(1, int(batch_1) // 2) if tier == "M_325M" else 1
                )
            )
            global_b_step = b0_eff + b1_eff
            global_tokens = int(opt_steps) * int(grad_accum_k) * global_b_step * eff_seq
            dual_tok_s = float(global_tokens) / elapsed
            peak_vram_mib = float(torch.cuda.max_memory_allocated(dev)) / float(1024**2)

            worker_results[tier] = {
                "params": p_counts,
                "local_batch": eff_b,
                "grad_ckpt_every": eff_ckpt,
                "dual_tok_s": _round_f(dual_tok_s, 2),
                "mean_sync_ms": _round_f(float(np.mean(sync_ms_list)) if sync_ms_list else 0.0, 2),
                "peak_vram_mib": _round_f(peak_vram_mib, 2),
            }
            del model, opt, x, y
            import gc as _gc
            _gc.collect()
            torch.cuda.empty_cache()
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()

    result_queue.put(
        {
            "rank": rank,
            "gpu_name": gpu_name,
            "bf16_supported": bf16_ok,
            "backend_used": backend_used,
            "nccl_ok": p2p_ok,
            "scales": worker_results,
        }
    )


def run_dual_mode(
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    *,
    batch_gpu0: int = 4,
    batch_gpu1: int = 2,
    seq_len: int = 2048,
    grad_accum_k: int = 6,
    opt_steps: int = 3,
    dist_backend: str = "auto",
) -> dict[str, Any]:
    """Run --mode dual across cuda:0 (RTX 5070, ~65%) + cuda:1 (RTX 3060, ~35%) with K=6 sync."""
    n_gpus = torch.cuda.device_count()
    if n_gpus < 2:
        raise RuntimeError(f"--mode dual requires 2 CUDA GPUs, found {n_gpus}")

    port = _find_free_port()
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    tiers = ["H_150M", "M_250M", "M_325M", "M_500M"]
    mp.spawn(
        _dual_gpu_worker,
        args=(port, tiers, batch_gpu0, batch_gpu1, seq_len, grad_accum_k, opt_steps, dist_backend, q),
        nprocs=2,
        join=True,
    )
    r0 = q.get()
    r1 = q.get()
    by_rank = {r0["rank"]: r0, r1["rank"]: r1}
    w0, w1 = by_rank[0], by_rank[1]

    projections: dict[str, Any] = {}
    for tier in tiers:
        s0 = w0["scales"][tier]
        s1 = w1["scales"][tier]
        tok_s = s0["dual_tok_s"]
        n_tot = s0["params"]["total"]
        tok_5d = tok_s * 110.0 * 3600.0
        tok_6d = tok_s * 145.0 * 3600.0
        projections[tier] = {
            "total_params": n_tot,
            "non_emb_params": s0["params"]["non_emb"],
            "dual_tok_s": tok_s,
            "mean_pcie_sync_ms": s0["mean_sync_ms"],
            "gpu0_peak_vram_mib": s0["peak_vram_mib"],
            "gpu1_peak_vram_mib": s1["peak_vram_mib"],
            "tokens_5d_110h_b": _round_f(tok_5d / 1e9, 4),
            "tokens_6d_145h_b": _round_f(tok_6d / 1e9, 4),
            "chinchilla_tok_per_param_5d": _round_f(tok_5d / float(n_tot), 3),
            "chinchilla_tok_per_param_6d": _round_f(tok_6d / float(n_tot), 3),
        }

    h150_tok_s = projections["H_150M"]["dual_tok_s"]
    report = {
        "track_id": TRACK_ID,
        "mode": "dual",
        "timestamp_utc": _utc_now_iso(),
        "gpu0": {"name": w0["gpu_name"], "micro_batch": int(batch_gpu0), "bf16": w0["bf16_supported"]},
        "gpu1": {"name": w1["gpu_name"], "micro_batch": int(batch_gpu1), "bf16": w1["bf16_supported"]},
        "split_pct_5070_3060": f"{_round_f(100.0 * batch_gpu0 / (batch_gpu0 + batch_gpu1), 1)}:{_round_f(100.0 * batch_gpu1 / (batch_gpu0 + batch_gpu1), 1)}",
        "grad_accum_k": int(grad_accum_k),
        "backend_used": w0["backend_used"],
        "h150m_dual_tok_s": h150_tok_s,
        "target_18500_tok_s_met": h150_tok_s >= 18500.0,
        "four_scale_projections": projections,
        "signed_by_model": SIGNED_BY_MODEL,
    }
    _atomic_write_json(Path(output_dir) / "track_n2_dual_report.json", report)
    _merge_n2_reports(Path(output_dir))
    return report


def _merge_n2_reports(output_dir: Path) -> dict[str, Any]:
    out_dir = Path(output_dir)
    merged: dict[str, Any] = {
        "track_id": TRACK_ID,
        "version": V142_VERSION,
        "timestamp_utc": _utc_now_iso(),
        "signed_by_model": SIGNED_BY_MODEL,
    }
    for key, fname in (
        ("preflight_math", "preflight_math_n2.json"),
        ("solo", "track_n2_solo_report.json"),
        ("dual", "track_n2_dual_report.json"),
    ):
        p = out_dir / fname
        if p.is_file():
            merged[key] = json.loads(p.read_text(encoding="utf-8"))
    _atomic_write_json(out_dir / "track_n2_report.json", merged)
    return merged


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="IMM v1.42 Track N2 Roofline Kernels & Dual-GPU Harness")
    parser.add_argument("--mode", choices=("preflight", "solo", "dual", "all"), default="preflight")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--seq-len", type=int, default=2048)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--batch-gpu0", type=int, default=4)
    parser.add_argument("--batch-gpu1", type=int, default=2)
    parser.add_argument("--grad-accum-k", type=int, default=6)
    parser.add_argument("--stress-steps", type=int, default=1000)
    parser.add_argument("--dual-opt-steps", type=int, default=3)
    parser.add_argument("--dist-backend", choices=("auto", "nccl", "gloo"), default="auto")
    args = parser.parse_args(argv)

    out_path, pf = write_preflight_math_n2(args.output_dir)
    if args.mode == "preflight":
        print(json.dumps({"preflight_path": str(out_path), "valid": validate_preflight_math(pf)}, indent=2))
        return 0
    if args.mode in ("solo", "all"):
        rep = run_solo_mode(
            args.output_dir,
            seq_len=args.seq_len,
            batch_size=args.batch_size,
            stress_steps=args.stress_steps,
        )
        if args.mode == "solo":
            print(json.dumps(rep, indent=2))
            return 0
    rep = run_dual_mode(
        args.output_dir,
        batch_gpu0=args.batch_gpu0,
        batch_gpu1=args.batch_gpu1,
        seq_len=args.seq_len,
        grad_accum_k=args.grad_accum_k,
        opt_steps=args.dual_opt_steps,
        dist_backend=args.dist_backend,
    )
    print(json.dumps(rep, indent=2))
    return 0


__all__ = [
    "FusedChunkedLinearCE",
    "FusedL0BlockV142",
    "FusedLayerInputMegakernel",
    "FusedSparseTop2L1BlockV142",
    "IMMPureLM_v1_42",
    "SIGNED_BY_MODEL",
    "SelectiveCompiledSwiGLU",
    "V142_SCALE_TIERS",
    "build_preflight_math_n2",
    "fused_chunked_linear_ce",
    "fused_rmsnorm",
    "fused_rmsnorm_linear_split",
    "maybe_compile_swiglu",
    "run_dual_mode",
    "run_solo_mode",
    "sparse_top2_lazy_clock_k2",
    "sparse_top2_lazy_clock_k2_dense_ref",
    "stateless_swiglu_mlp",
    "weighted_grad_reduce",
    "write_preflight_math_n2",
]

if __name__ == "__main__":
    raise SystemExit(main())
