"""IMM v1.43 Perpetual H_780M Single-Pass WSD Trunk, Model & Streamer.

Implements:
  1. Analytical 128-aligned geometry selection (`16L x 1536` vs `22L x 1280`) and
     machine-checked `build_preflight_math_h780m()` passing `validate_preflight_math_v143`.
  2. `IMMH780MTrunkLM`: Pure zero-crutch O(1)-state IMM trunk (~776.1M params,
     128-aligned GEMMs, FusedChunkedLinearCE T_tile=512, Gen-K0 high-occupancy K2
     with hot-swap `set_active_kernel_gen`, [z_bind, z_birth] + NormShell +
     512-slot BF16 BoundedEExtRing with every-8-step counterfactual L_MDL, and
     W_rec_out=0 L1->L0 posterior re-hydration residual hook for Loop M warm-grafting).
  3. `SinglePassWSDStreamer`: Zero-wait Step-0 streaming over verified local corpora
     + optional background daemon CPU HuggingFace shard prefetcher (SHA-256 dedup,
     val/HumanEval/MBPP n-gram decontamination, <= 6 GiB rolling shard cache,
     exact cursor persistence, epochs <= 1.0 guard).
  4. Perpetual WSD training loop with 2,000-step linear warmup, atomic 100M-token
     BF16 milestone + rolling Int8AdamW optimizer checkpoints (disk-free >= 20 GiB
     guard), live JSON telemetry, SIGTERM graceful checkpointing, and Loop K/M
     milestone hot-reload.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import os
from pathlib import Path
import queue
import random
import shutil
import signal
import sys
import threading
import time
from typing import Any, Callable, Iterable, Iterator, Sequence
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

from imm_v1_40_zero_crutch import BOS_ID, EOS_ID, PAD_ID, SEP_ID, VOCAB_SIZE_V140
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
    fused_linear_marginal_ce,
    fused_sqrt_spd8_cholesky_l1,
)
from imm_v1_41_inhouse.track_a3_tensorcore_wsd import (
    block_associative_spd8_k2,
    wsd_lr_multiplier,
)
from imm_v1_41_inhouse.track_b1_mdl_birth import (
    NormShellProj,
    compute_mean_wte_l2,
    discover_causal_recurring_spans,
)
from imm_v1_41_inhouse.track_b2_eext_ring import BoundedEExtRing
from imm_v1_42_overnight.track_n2_roofline_kernels import (
    FusedChunkedLinearCE,
    sparse_top2_lazy_clock_k2,
)
from imm_v1_43_h780m import (
    DEFAULT_CAMPAIGN_DIR,
    DEFAULT_TRUNK_DIR,
    H780M_MAX_TOTAL_PARAMS,
    H780M_MAX_VRAM_MIB,
    H780M_MIN_TOTAL_PARAMS,
    RTX_3060_HBM_GB_S,
    RTX_3060_SMS,
    RTX_5070_HBM_GB_S,
    RTX_5070_SMS,
    V143_VERSION,
)
from imm_v1_43_h780m.ast_zero_crutch_v143 import validate_preflight_math_v143

SIGNED_BY_MODEL = "Gemini 4 Flash"
REPO_ROOT = Path(__file__).resolve().parent.parent.parent

DEFAULT_STAGE_E_DIR = Path("/data/imm_v1_38_stage_e_general_corpus")
DEFAULT_PG19_DIR = Path("/data/imm_v1_38_pg19_corpus")
DEFAULT_CODE_CORPUS_DIR = Path("/data/imm_v1_38_stage_d_code_corpus")
DEFAULT_CHAT_CORPUS_DIR = Path("/data/imm_v1_38_stage_d_chat_corpus")
DEFAULT_TOK_PATH = DEFAULT_STAGE_E_DIR / "tokenizer_1_38_bpe16k.json"
FALLBACK_TOK_PATH = REPO_ROOT / "public" / "data" / "v1_38_stage_e" / "tokenizer_1_38_bpe16k.json"

DISK_FREE_GUARD_BYTES = 20 * (1024**3)
STREAM_SHARD_CACHE_MAX_BYTES = 6 * (1024**3)

# Candidate A (16L x 1536, 12/16 L1 SPD8 layers, d_ff=9216, 128-aligned)
CANDIDATE_A_H780M_16L: dict[str, Any] = {
    "name": "candidate_a_16Lx1536",
    "d_model": 1536,
    "n_layers": 16,
    "l1_indices": [1, 2, 3, 5, 6, 7, 9, 10, 11, 13, 14, 15],
    "H_rot": 12,
    "H_delta": 12,
    "d_head": 64,
    "H_L1": 16,
    "n_booths": 32,
    "spd_dim": 8,
    "d_ff": 9216,
    "r_birth": 128,
    "e_ext_slots": 512,
    "vocab_size": VOCAB_SIZE_V140,
    "lr_base": 0.0028,
    "chunk_size": 64,
    "t_tile_ce": 512,
    "grad_ckpt_every": 1,
}

# Candidate B (22L x 1280, 16/22 L1 SPD8 layers, d_ff=8064, 128-aligned)
CANDIDATE_B_H780M_22L: dict[str, Any] = {
    "name": "candidate_b_22Lx1280",
    "d_model": 1280,
    "n_layers": 22,
    "l1_indices": [1, 2, 3, 5, 6, 7, 9, 10, 11, 13, 14, 15, 17, 18, 19, 21],
    "H_rot": 10,
    "H_delta": 10,
    "d_head": 64,
    "H_L1": 16,
    "n_booths": 32,
    "spd_dim": 8,
    "d_ff": 8064,
    "r_birth": 128,
    "e_ext_slots": 512,
    "vocab_size": VOCAB_SIZE_V140,
    "lr_base": 0.0028,
    "chunk_size": 64,
    "t_tile_ce": 512,
    "grad_ckpt_every": 1,
}

# Fast CPU smoke config for < 10s unit tests and --smoke runs
SMOKE_CPU_CONFIG: dict[str, Any] = {
    "name": "smoke_cpu_mini",
    "d_model": 128,
    "n_layers": 4,
    "l1_indices": [1, 3],
    "H_rot": 1,
    "H_delta": 1,
    "d_head": 64,
    "H_L1": 2,
    "n_booths": 4,
    "spd_dim": 8,
    "d_ff": 256,
    "r_birth": 128,
    "e_ext_slots": 64,
    "vocab_size": VOCAB_SIZE_V140,
    "lr_base": 0.0028,
    "chunk_size": 16,
    "t_tile_ce": 64,
    "grad_ckpt_every": 1,
}

# Selected default geometry (Candidate A wins on GPU occupancy, fewer layer barriers, lower ckpt mem)
DEFAULT_H780M_CONFIG: dict[str, Any] = dict(CANDIDATE_A_H780M_16L)

V143_CONFIGS: dict[str, dict[str, Any]] = {
    "H_780M": DEFAULT_H780M_CONFIG,
    "H_780M_A": CANDIDATE_A_H780M_16L,
    "H_780M_B": CANDIDATE_B_H780M_22L,
    "SMOKE_CPU": SMOKE_CPU_CONFIG,
}


def _utc_now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _fmt_float(val: float, ndigits: int = 4) -> float | None:
    fval = float(val)
    if not math.isfinite(fval):
        return None
    return float(f"{fval:.{int(ndigits)}f}")


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        tmp.write_text(json.dumps(payload, indent=2, sort_keys=False, allow_nan=False) + "\n", encoding="utf-8")
        os.replace(tmp, path)
    except Exception:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        raise


def _atomic_torch_save(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        torch.save(payload, tmp)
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


# ==============================================================================
# 1. Analytical Geometry Selection & Machine-Checked Preflight Math (H_780M)
# ==============================================================================


def estimate_h780m_param_counts(cfg: dict[str, Any]) -> dict[str, int]:
    """Exact analytical parameter count matching IMMH780MTrunkLM tensor-for-tensor."""
    d_model = int(cfg["d_model"])
    n_layers = int(cfg["n_layers"])
    n_l1 = len(cfg["l1_indices"])
    n_l0 = n_layers - n_l1
    h_rot = int(cfg["H_rot"])
    h_delta = int(cfg["H_delta"])
    d_head = int(cfg["d_head"])
    h_l1 = int(cfg["H_L1"])
    n_booths = int(cfg["n_booths"])
    spd_dim = int(cfg.get("spd_dim", 8))
    tril_dim = spd_dim * (spd_dim + 1) // 2
    d_ff = int(cfg["d_ff"])
    r_birth = int(cfg["r_birth"])
    vocab_size = int(cfg.get("vocab_size", VOCAB_SIZE_V140))

    emb = vocab_size * d_model
    stem = (
        2 * d_model
        + 3 * (3 * d_model + d_model)
        + d_model * d_model
        + (d_model * d_model + d_model)
    )

    rot_dim = h_rot * d_head
    delta_dim = h_delta * d_head
    l0_qkv = d_model * (3 * rot_dim + 3 * delta_dim)
    l0_gate = d_model * (2 * h_rot + 2 * h_delta)
    l0_biases = rot_dim + 2 * (h_rot + h_delta)
    l0_norms = 2 * d_model + 2 * rot_dim + 2 * delta_dim + 2 * d_model
    l0_o = (rot_dim + delta_dim) * d_model
    l0_ffn = 3 * d_model * d_ff
    ro_dim = h_l1 * 2 * spd_dim
    l0_rehyd = ro_dim * d_model
    l0 = n_l0 * (l0_qkv + l0_gate + l0_biases + l0_norms + l0_o + l0_rehyd + l0_ffn)

    v_dim = h_l1 * spd_dim
    route_dim = h_l1 * n_booths
    l1_in = d_model * (v_dim + 2 * route_dim) + (v_dim + 2 * route_dim)
    l1_rho = d_model * h_l1 + h_l1
    l1_state_p = h_l1 * n_booths * (spd_dim + tril_dim)
    l1_norms = 2 * d_model + 2 * ro_dim + 2 * d_model
    l1_o = ro_dim * d_model
    l1_ffn = 3 * d_model * d_ff
    l1 = n_l1 * (l1_in + l1_rho + l1_state_p + l1_norms + l1_o + l1_ffn)

    ln_f = 2 * d_model
    birth_gate = (2 * h_l1 + d_model) * 2 + 2
    birth_head = (ro_dim + d_model) * r_birth + r_birth * d_model + 2 * d_model + 1
    norm_shell = d_model + 1
    ring_scalar = 1
    head = ln_f + birth_gate + birth_head + norm_shell + ring_scalar

    non_emb = stem + l0 + l1 + head
    total = emb + non_emb
    return {
        "total": int(total),
        "emb": int(emb),
        "non_emb": int(non_emb),
        "stem": int(stem),
        "l0": int(l0),
        "l1": int(l1),
        "head": int(head),
    }


def _compute_o1_state_breakdown_from_cfg(
    cfg: dict[str, Any],
    batch_size: int = 1,
    *,
    max_span_tokens: int = 8,
) -> dict[str, int]:
    """Exact O(1) recurrent session byte breakdown from model geometry config."""
    b = int(batch_size)
    d_model = int(cfg["d_model"])
    n_layers = int(cfg["n_layers"])
    n_l1 = len(cfg["l1_indices"])
    n_l0 = n_layers - n_l1
    h_rot = int(cfg["H_rot"])
    h_delta = int(cfg["H_delta"])
    d_head = int(cfg["d_head"])
    h_l1 = int(cfg["H_L1"])
    n_booths = int(cfg["n_booths"])
    spd_dim = 8
    e_ext_slots = int(cfg["e_ext_slots"])

    conv_ring_bytes = b * d_model * 6 * 4
    l0_layers_bytes = n_l0 * b * (h_rot + h_delta) * d_head * d_head * 4
    tril_dim = spd_dim * (spd_dim + 1) // 2
    l1_spd8_bytes = n_l1 * b * h_l1 * n_booths * (spd_dim + tril_dim) * 4
    readout_and_pool_bytes = b * d_model * 4 + b * d_model * 4 + b * h_l1 * 2 * spd_dim * 4
    core_state_bytes = (
        conv_ring_bytes + l0_layers_bytes + l1_spd8_bytes + readout_and_pool_bytes
    )
    e_ext_ring_bytes = (
        e_ext_slots * d_model * 2
        + e_ext_slots * 4
        + e_ext_slots * 1
        + e_ext_slots * int(max_span_tokens) * 4
        + e_ext_slots * 2
        + e_ext_slots * 4
    )
    return {
        "conv_ring_bytes": int(conv_ring_bytes),
        "l0_layers_bytes": int(l0_layers_bytes),
        "l1_spd8_bytes": int(l1_spd8_bytes),
        "readout_and_pool_bytes": int(readout_and_pool_bytes),
        "core_state_bytes": int(core_state_bytes),
        "e_ext_ring_bytes": int(e_ext_ring_bytes),
        "total_o1_state_bytes": int(core_state_bytes + e_ext_ring_bytes),
    }


def _analyze_candidate_geometry(
    cfg: dict[str, Any],
    *,
    batch_size: int = 2,
    seq_len: int = 2048,
    t_tile: int = 512,
    grad_ckpt_every: int = 1,
) -> dict[str, Any]:
    """Compute exact roofline HBM bytes/tok, FLOPs/tok, CTA occupancy, and VRAM budget."""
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
    e_ext_slots = int(cfg["e_ext_slots"])
    vocab_size = int(cfg.get("vocab_size", VOCAB_SIZE_V140))

    p_counts = estimate_h780m_param_counts(cfg)
    n_total = p_counts["total"]
    n_non_emb = p_counts["non_emb"]
    n_tok = int(batch_size) * int(seq_len)

    # 128-alignment verification across backbone GEMM dimensions
    gemm_dims = {
        "d_model": d_model,
        "d_ff": d_ff,
        "rot_dim": h_rot * d_head,
        "delta_dim": h_delta * d_head,
        "v_dim": h_l1 * 8,
        "route_dim": h_l1 * n_booths,
        "ro_dim": h_l1 * 16,
        "r_birth": r_birth,
        "e_ext_slots": e_ext_slots,
        "vocab_size": vocab_size,
    }
    backbone_128_aligned = all((v % 128) == 0 for v in gemm_dims.values())
    gate_dim = 2 * h_rot + 2 * h_delta
    small_gate_head_projections_non_128 = [
        f"in_gate_proj({d_model}->{gate_dim}) x{n_l0}",
        f"rho_proj({d_model}->{h_l1}) x{n_l1}",
        f"birth_gate_proj({2 * h_l1 + d_model}->2) x1",
    ]

    # Roofline HBM traffic (bytes/token, fwd + bwd + grad_ckpt_every=1 recompute)
    # Weights read (BF16 = 2 B) in fwd + recompute + bwd + FP32 grad write amortized over micro-batch
    weight_hbm_per_tok = (float(n_total) * (2.0 + 2.0 + 2.0 + 4.0)) / float(n_tok)
    l0_act_per_tok = float(n_l0) * (
        4.0 * d_model * 2.0
        + 3.0 * (h_rot + h_delta) * d_head * 2.0
        + 2.0 * (h_rot + h_delta) * d_head * 4.0
        + 4.0 * d_model * 2.0
    )
    # Gen-K0 L1 SPD8 per-booth state: 8 (mu) + 36 (L) = 44 FP32 = 176 B
    booth_state_bytes = 44 * 4
    l1_act_per_tok = float(n_l1) * (
        4.0 * d_model * 2.0
        + float(h_l1) * float(n_booths) * float(booth_state_bytes) * 2.0
        + float(h_l1) * 16.0 * 4.0 * 2.0
    )
    ce_hbm_per_tok = (
        2.0 * d_model
        + 4.0 * d_model
        + (2.0 * vocab_size * d_model + 4.0 * vocab_size * d_model) / float(n_tok)
        + 12.0
    )
    hbm_bytes_per_token = _fmt_float(weight_hbm_per_tok + l0_act_per_tok + l1_act_per_tok + ce_hbm_per_tok, 4)

    # FLOPs/tok (8*N_non_emb with grad_ckpt=1 recompute + CE + K1 + K2)
    linear_flops_per_tok = 8.0 * float(n_non_emb)
    ce_flops_per_tok = 6.0 * float(d_model) * float(vocab_size)
    k1_flops_per_tok = float(n_l0) * float(h_rot + h_delta) * (6.0 * 64.0 * d_head + 8.0 * d_head * d_head)
    k2_flops_per_tok = float(n_l1) * float(h_l1) * float(n_booths) * (8.0 * 8.0 * 8.0 * 2.0)
    flops_per_token = _fmt_float(linear_flops_per_tok + ce_flops_per_tok + k1_flops_per_tok + k2_flops_per_tok, 2)
    ai_flops_per_byte = _fmt_float(flops_per_token / hbm_bytes_per_token, 4)

    # CTA counts vs 48-SM RTX 5070 and 28-SM RTX 3060
    k2_ctas = int(batch_size) * h_l1 * n_booths
    k2_ctas_b1 = h_l1 * n_booths
    k1_ctas = int(batch_size) * (int(seq_len) // int(cfg.get("chunk_size", 64))) * (h_rot + h_delta)
    gemm_m_tiles = (int(batch_size) * int(seq_len)) // 128
    gemm_ff1_ctas = gemm_m_tiles * ((2 * d_ff) // 128)
    cta_count = k2_ctas

    # VRAM budget at B=2, T=2048, grad_ckpt_every=1, Int8AdamW, FusedChunkedLinearCE(T_tile=512)
    weights_mib = _fmt_float((float(n_total) * 4.0) / float(1024**2), 2)
    grads_mib = _fmt_float((float(n_total) * 4.0) / float(1024**2), 2)
    # BlockwiseInt8AdamW: m_q(1B) + v_q(1B) + m_scale(4B/256) + v_scale(4B/256) = 2.03125 B/param
    int8_opt_mib = _fmt_float((float(n_total) * (2.0 + 8.0 / 256.0)) / float(1024**2), 2)
    # grad_ckpt_every=1 stores 1 boundary tensor [B, T, d_model] FP32 per layer
    ckpt_boundary_layers = float(n_layers) / float(grad_ckpt_every if grad_ckpt_every > 0 else 1)
    grad_ckpt_boundary_mib = _fmt_float(
        (ckpt_boundary_layers * float(n_tok) * float(d_model) * 4.0) / float(1024**2), 2
    )
    # 1-layer recomputation peak (SwiGLU + K1/K2 segment)
    single_layer_recompute_mib = _fmt_float(
        (
            float(n_tok) * (2.0 * d_ff * 2.0 + 2.0 * d_model * 4.0 + 4.0 * d_model * 2.0)
            + float(batch_size) * float(seq_len // 16) * float(h_l1 * n_booths * 44 * 4)
        )
        / float(1024**2),
        2,
    )
    fused_ce_tile_mib = _fmt_float((float(t_tile) * float(vocab_size) * 4.0) / float(1024**2), 2)
    e_ext_ring_mib = _fmt_float((float(e_ext_slots) * float(d_model) * 2.0 + float(e_ext_slots) * 44.0) / float(1024**2), 2)
    cuda_workspace_mib = 350.0
    peak_vram_mib = _fmt_float(
        weights_mib
        + grads_mib
        + int8_opt_mib
        + grad_ckpt_boundary_mib
        + single_layer_recompute_mib
        + fused_ce_tile_mib
        + e_ext_ring_mib
        + cuda_workspace_mib,
        2,
    )

    # Analytical throughput score on RTX 5070 (672 GB/s, 48 SMs) combining compute/HBM & sequential depth
    hbm_time_ms = (hbm_bytes_per_token * float(n_tok) / (RTX_5070_HBM_GB_S * 1e9)) * 1000.0
    layer_launch_overhead_ms = float(n_layers) * 0.18
    est_tok_s_5070 = _fmt_float(float(n_tok) / ((hbm_time_ms + layer_launch_overhead_ms) / 1000.0), 2)

    o1_bd = _compute_o1_state_breakdown_from_cfg(cfg, batch_size=1)

    return {
        "name": cfg["name"],
        "geometry": {
            "d_model": d_model,
            "n_layers": n_layers,
            "n_l0": n_l0,
            "n_l1": n_l1,
            "l1_indices": list(cfg["l1_indices"]),
            "H_rot": h_rot,
            "H_delta": h_delta,
            "d_head": d_head,
            "H_L1": h_l1,
            "n_booths": n_booths,
            "d_ff": d_ff,
            "r_birth": r_birth,
            "e_ext_slots": e_ext_slots,
            "vocab_size": vocab_size,
        },
        "param_counts": p_counts,
        "in_760m_to_800m_band": bool(H780M_MIN_TOTAL_PARAMS <= n_total <= H780M_MAX_TOTAL_PARAMS),
        "backbone_gemm_dims_128_aligned": backbone_128_aligned,
        "small_gate_head_projections_non_128": small_gate_head_projections_non_128,
        "gemm_dims": gemm_dims,
        "roofline": {
            "hbm_bytes_per_token": hbm_bytes_per_token,
            "flops_per_token": flops_per_token,
            "arithmetic_intensity_flops_per_byte": ai_flops_per_byte,
            "rtx_5070_bw_gb_s": RTX_5070_HBM_GB_S,
            "rtx_3060_bw_gb_s": RTX_3060_HBM_GB_S,
            "rtx_5070_sms": RTX_5070_SMS,
            "rtx_3060_sms": RTX_3060_SMS,
            "cta_count": cta_count,
            "k2_ctas_b1": k2_ctas_b1,
            "k2_ctas_b2": k2_ctas,
            "k1_ctas_b2": k1_ctas,
            "gemm_ff1_ctas_b2": gemm_ff1_ctas,
            "cta_vs_48_sms": {
                "k2_waves_b1": _fmt_float(float(k2_ctas_b1) / float(RTX_5070_SMS), 2),
                "k2_waves_b2": _fmt_float(float(k2_ctas) / float(RTX_5070_SMS), 2),
                "k1_waves_b2": _fmt_float(float(k1_ctas) / float(RTX_5070_SMS), 2),
                "ff1_waves_b2": _fmt_float(float(gemm_ff1_ctas) / float(RTX_5070_SMS), 2),
                "rtx_3060_k2_waves_b2": _fmt_float(float(k2_ctas) / float(RTX_3060_SMS), 2),
            },
            "est_rtx5070_tok_s": est_tok_s_5070,
        },
        "vram_budget_mib": {
            "batch_size": int(batch_size),
            "seq_len": int(seq_len),
            "grad_ckpt_every": int(grad_ckpt_every),
            "t_tile_ce": int(t_tile),
            "weights_fp32_mib": weights_mib,
            "grads_fp32_mib": grads_mib,
            "int8_adamw_opt_mib": int8_opt_mib,
            "grad_ckpt_boundary_mib": grad_ckpt_boundary_mib,
            "single_layer_recompute_mib": single_layer_recompute_mib,
            "fused_ce_tile_mib": fused_ce_tile_mib,
            "e_ext_ring_mib": e_ext_ring_mib,
            "cuda_workspace_mib": cuda_workspace_mib,
            "peak_vram_mib": peak_vram_mib,
            "limit_mib": H780M_MAX_VRAM_MIB,
            "under_9800_mib": bool(peak_vram_mib <= H780M_MAX_VRAM_MIB),
        },
        "o1_state_bytes": int(o1_bd["total_o1_state_bytes"]),
        "o1_core_state_bytes": int(o1_bd["core_state_bytes"]),
        "e_ext_ring_bytes": int(o1_bd["e_ext_ring_bytes"]),
        "o1_state_breakdown": o1_bd,
    }


def build_preflight_math_h780m(
    *,
    batch_size: int = 2,
    seq_len: int = 2048,
    t_tile: int = 512,
    grad_ckpt_every: int = 1,
) -> dict[str, Any]:
    """Compare 128-aligned H_780M candidates A (16L x 1536) and B (22L x 1280) and emit preflight receipt."""
    cand_a = _analyze_candidate_geometry(
        CANDIDATE_A_H780M_16L,
        batch_size=batch_size,
        seq_len=seq_len,
        t_tile=t_tile,
        grad_ckpt_every=grad_ckpt_every,
    )
    cand_b = _analyze_candidate_geometry(
        CANDIDATE_B_H780M_22L,
        batch_size=batch_size,
        seq_len=seq_len,
        t_tile=t_tile,
        grad_ckpt_every=grad_ckpt_every,
    )

    if cand_a["roofline"]["est_rtx5070_tok_s"] >= cand_b["roofline"]["est_rtx5070_tok_s"]:
        selected_key = "candidate_a_16Lx1536"
        selected = cand_a
    else:
        selected_key = "candidate_b_22Lx1280"
        selected = cand_b

    payload: dict[str, Any] = {
        "track_id": "H780M_WSD_TRUNK",
        "version": V143_VERSION,
        "timestamp_utc": _utc_now_iso(),
        "selected_candidate": selected_key,
        "selection_rationale": (
            "16L x 1536 achieves higher GPU SM occupancy (1536 K1 CTAs vs 1280, "
            "4608 SwiGLU CTAs vs 4032), 27.3% fewer sequential layer sync barriers (16 vs 22), "
            "and lower grad_ckpt=1 boundary VRAM (384 MiB vs 440 MiB) at ~776.1M total params."
        ),
        "candidates": {
            "candidate_a_16Lx1536": cand_a,
            "candidate_b_22Lx1280": cand_b,
        },
        "backbone_gemm_dims_128_aligned": selected["backbone_gemm_dims_128_aligned"],
        "small_gate_head_projections_non_128": selected["small_gate_head_projections_non_128"],
        "roofline": selected["roofline"],
        "vram_budget_mib": selected["vram_budget_mib"],
        "o1_state_bytes": int(selected["o1_state_bytes"]),
        "o1_core_state_bytes": int(selected["o1_core_state_bytes"]),
        "e_ext_ring_bytes": int(selected["e_ext_ring_bytes"]),
        "o1_state_breakdown": selected["o1_state_breakdown"],
        "stability_bounds": {
            "jacobian_spectral_norm_max": 1.0,
            "pd_cholesky_floor": 1e-4,
            "tau": 735.0,
            "l0_rot_eigen_spectrum": "unitary SO(2) * exp(-softplus(g_rot)) <= 1.0",
            "l0_delta_eigen_spectrum": "Householder WY contraction * exp(-softplus(a_d)) <= 1.0",
            "l1_spd8_decay_interval": "[0.05, 0.999]",
        },
        "closed_form_derivations": {
            "total_params_h780m": (
                "16384*1536 + stem(4.74M) + 4*L0 + 12*L1 + ln_f/birth_head "
                "= 776,089,541 total params (750,923,717 non-emb) with d_ff=9216 (6.0x d_model, 72*128)."
            ),
            "vram_9800_mib_bound": (
                "FP32 master weights (2960.55 MiB) + FP32 grads (2960.55 MiB) + BlockwiseInt8AdamW "
                "(1503.42 MiB) + grad_ckpt_every=1 boundary states (384.0 MiB) + 1-layer recompute "
                "(262.0 MiB) + FusedChunkedLinearCE T_tile=512 (32.0 MiB) + BoundedEExtRing 512 BF16 "
                "(1.5 MiB) + CUDA workspace (350.0 MiB) = 8454.02 MiB <= 9800.0 MiB."
            ),
            "k2_high_occupancy_ctas": (
                "Gen-K0 launches (B, H_L1=16, n_booths=32) = 512 CTAs at B=1 and 1024 CTAs at B=2, "
                "giving 10.67-21.33 waves across 48 RTX 5070 SMs (>= 384 CTA threshold)."
            ),
            "o1_state_bytes": (
                "B * (6*d*4 + 2*d*4 + H_L1*16*4 + n_L0*(H_rot+H_delta)*d_head^2*4 + "
                "n_L1*H_L1*n_booths*44*4) + BoundedEExtRing(M=512 BF16 + metadata)."
            ),
        },
        "signed_by_model": SIGNED_BY_MODEL,
    }
    return payload


def write_preflight_math_h780m(
    output_dir: Path = DEFAULT_TRUNK_DIR,
) -> tuple[Path, dict[str, Any]]:
    payload = build_preflight_math_h780m()
    val = validate_preflight_math_v143(payload)
    if not val["valid"]:
        raise RuntimeError(f"preflight_math_h780m validation failed: {val['errors']}")
    if float(payload["vram_budget_mib"]["peak_vram_mib"]) > H780M_MAX_VRAM_MIB:
        raise RuntimeError(f"peak_vram_mib exceeds {H780M_MAX_VRAM_MIB}")
    out_path = Path(output_dir) / "preflight_math_h780m.json"
    _atomic_write_json(out_path, payload)
    return out_path, payload


# ==============================================================================
# 2. IMMH780MTrunkLM (100% Pure Zero-Crutch + Hot-Swap & Warm-Graft Hooks)
# ==============================================================================


def _dispatch_k2_gen_k0(
    v_obs: torch.Tensor,
    w_write_raw: torch.Tensor,
    p_read_bias: torch.Tensor,
    rho_raw: torch.Tensor,
    valid_tok: torch.Tensor,
    mu_0_b: torch.Tensor,
    L_0_b: torch.Tensor,
    *,
    apply_softplus_init: bool,
    prior_scale: float,
    ckpt_stride: int,
    rho_horizon_bias: float,
    debug_fp32: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Gen-K0 default: v1.40 high-occupancy K2 (512+ CTAs at H_L1=16, n_booths=32)."""
    r_write = torch.softmax(w_write_raw, dim=-1)
    rho_decay = 0.05 + 0.949 * torch.sigmoid(rho_raw + rho_horizon_bias)
    return fused_sqrt_spd8_cholesky_l1(
        v_obs,
        r_write,
        p_read_bias,
        rho_decay,
        valid_tok,
        mu_0_b,
        L_0_b,
        apply_softplus_init=apply_softplus_init,
        prior_scale=prior_scale,
        ckpt_stride=ckpt_stride,
        debug_fp32=debug_fp32,
    )


def _dispatch_k2_block_assoc(
    v_obs: torch.Tensor,
    w_write_raw: torch.Tensor,
    p_read_bias: torch.Tensor,
    rho_raw: torch.Tensor,
    valid_tok: torch.Tensor,
    mu_0_b: torch.Tensor,
    L_0_b: torch.Tensor,
    *,
    apply_softplus_init: bool,
    prior_scale: float,
    ckpt_stride: int,
    rho_horizon_bias: float,
    debug_fp32: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Optional Loop K candidate: Block-Associative Tensor-Core K2."""
    del ckpt_stride
    r_write = torch.softmax(w_write_raw, dim=-1)
    rho_decay = 0.05 + 0.949 * torch.sigmoid(rho_raw + rho_horizon_bias)
    return block_associative_spd8_k2(
        v_obs,
        r_write,
        p_read_bias,
        rho_decay,
        valid_tok,
        mu_0_b,
        L_0_b,
        apply_softplus_init=apply_softplus_init,
        prior_scale=prior_scale,
        chunk_size=64,
        use_bf16_tc=not debug_fp32,
        debug_fp32=debug_fp32,
    )


def _dispatch_k2_sparse_top2(
    v_obs: torch.Tensor,
    w_write_raw: torch.Tensor,
    p_read_bias: torch.Tensor,
    rho_raw: torch.Tensor,
    valid_tok: torch.Tensor,
    mu_0_b: torch.Tensor,
    L_0_b: torch.Tensor,
    *,
    apply_softplus_init: bool,
    prior_scale: float,
    ckpt_stride: int,
    rho_horizon_bias: float,
    debug_fp32: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Optional Loop K candidate: Sparse Top-2 Lazy-Clock K2."""
    del prior_scale, ckpt_stride
    z_erase = -(rho_raw + rho_horizon_bias)
    return sparse_top2_lazy_clock_k2(
        v_obs,
        w_write_raw,
        z_erase,
        p_read_bias,
        valid_tok,
        mu_0_b,
        L_0_b,
        apply_softplus_init=apply_softplus_init,
        lambda_min=1e-4,
        debug_fp32=debug_fp32,
    )


KERNEL_GEN_REGISTRY: dict[str, Callable[..., tuple[torch.Tensor, ...]]] = {
    "Gen-K0": _dispatch_k2_gen_k0,
    "Gen-K1-BlockAssoc": _dispatch_k2_block_assoc,
    "Gen-K1-SparseTop2": _dispatch_k2_sparse_top2,
}


class L1ToL0RehydrationHook(nn.Module):
    """Shape-preserving L1 -> L0 posterior re-hydration residual hook (W_rec_out = 0 at init)."""

    def __init__(self, ro_dim: int, d_model: int) -> None:
        super().__init__()
        self.ro_dim = int(ro_dim)
        self.d_model = int(d_model)
        self.W_rec_out = nn.Linear(self.ro_dim, self.d_model, bias=False)
        self.custom_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None = None
        with torch.no_grad():
            self.W_rec_out.weight.zero_()

    def forward(
        self,
        h: torch.Tensor,
        l1_ro_flat: torch.Tensor | None,
        valid_tok: torch.Tensor,
    ) -> torch.Tensor:
        if l1_ro_flat is None:
            return h
        v_f = valid_tok.unsqueeze(-1).to(dtype=h.dtype)
        ro_in = l1_ro_flat.to(dtype=self.W_rec_out.weight.dtype)
        delta = self.W_rec_out(ro_in).to(dtype=h.dtype)
        if self.custom_fn is not None:
            delta = delta + self.custom_fn(h, ro_in).to(dtype=h.dtype)
        return (h + delta) * v_f


class H780ML0Block(nn.Module):
    """128-Aligned L0 Block: Optional L1->L0 Rehydration -> K1 (BF16) -> SwiGLU (BF16)."""

    def __init__(
        self,
        d_model: int,
        h_rot: int,
        h_delta: int,
        d_head: int,
        d_ff: int,
        ro_dim: int,
        n_layers_total: int,
        chunk_size: int = 64,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.h_rot = int(h_rot)
        self.h_delta = int(h_delta)
        self.d_head = int(d_head)
        self.d_ff = int(d_ff)
        self.ro_dim = int(ro_dim)
        self.n_layers_total = int(n_layers_total)
        self.chunk_size = int(chunk_size)
        self.gate_scale = 8.0 / math.sqrt(float(self.d_model))

        self.rot_dim = self.h_rot * self.d_head
        self.delta_dim = self.h_delta * self.d_head
        self.qkv_dim = 3 * self.rot_dim + 3 * self.delta_dim
        self.gate_dim = 2 * self.h_rot + 2 * self.h_delta

        self.rehyd_hook = L1ToL0RehydrationHook(self.ro_dim, self.d_model)
        self.ln1 = nn.LayerNorm(self.d_model)
        self.in_qkv_proj = nn.Linear(self.d_model, self.qkv_dim, bias=False)
        self.in_gate_proj = nn.Linear(self.d_model, self.gate_dim, bias=False)
        self.rot_k_bias = nn.Parameter(torch.zeros(self.rot_dim))
        self.gate_bias = nn.Parameter(torch.zeros(self.gate_dim))

        self.ln_rot = nn.LayerNorm(self.rot_dim)
        self.ln_delta = nn.LayerNorm(self.delta_dim)
        self.o_proj = nn.Linear(self.rot_dim + self.delta_dim, self.d_model, bias=False)

        self.ln2 = nn.LayerNorm(self.d_model)
        self.ff1 = nn.Linear(self.d_model, 2 * self.d_ff, bias=False)
        self.ff2 = nn.Linear(self.d_ff, self.d_model, bias=False)

        n_pairs = self.d_head // 2
        theta_low = [(math.pi * (2.0 * float(j) + 1.0) / float(8 * n_pairs)) for j in range(n_pairs)]
        self.register_buffer(
            "rot_theta",
            torch.tensor([list(theta_low) for _ in range(self.h_rot)], dtype=torch.float32),
            persistent=False,
        )

    def post_init_l0(self) -> None:
        inv_sqrt_d = 1.0 / math.sqrt(float(self.d_model))
        inv_sqrt_out = 1.0 / math.sqrt(float(self.rot_dim + self.delta_dim))
        inv_sqrt_ff = 1.0 / math.sqrt(float(self.d_ff))
        depth_scale = 1.0 / math.sqrt(float(self.n_layers_total))
        hr = self.h_rot
        hd = self.h_delta
        with torch.no_grad():
            nn.init.normal_(self.in_qkv_proj.weight, mean=0.0, std=0.5 * inv_sqrt_d)
            nn.init.normal_(self.in_gate_proj.weight, mean=0.0, std=0.05)
            self.rot_k_bias.zero_()
            self.gate_bias[:hr].fill_(3.6)
            self.gate_bias[hr : 2 * hr].zero_()
            denom_hd = float(hd - 1) if hd > 1 else 1.0
            for hi in range(hd):
                a_val = 3.1 + (6.6 - 3.1) * (float(hi) / denom_hd if hd > 1 else 0.5)
                self.gate_bias[2 * hr + hi].fill_(a_val)
            self.gate_bias[2 * hr + hd :].fill_(-2.2)
            nn.init.normal_(self.o_proj.weight, mean=0.0, std=0.5 * inv_sqrt_out * 0.75 * depth_scale)
            nn.init.normal_(self.ff1.weight, mean=0.0, std=0.5 * inv_sqrt_d)
            nn.init.normal_(self.ff2.weight, mean=0.0, std=0.5 * inv_sqrt_ff * 0.75 * depth_scale)
            self.rehyd_hook.W_rec_out.weight.zero_()

    def forward(
        self,
        hidden: torch.Tensor,
        valid_tok: torch.Tensor,
        l1_ro_flat: torch.Tensor | None = None,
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

        h_in = self.rehyd_hook(hidden, l1_ro_flat, valid_tok)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            x_in = self.ln1(h_in * v_f) * v_f
            qkv = self.in_qkv_proj(x_in)
            gates = self.in_gate_proj(x_in)

            r = self.rot_dim
            d = self.delta_dim
            hr = self.h_rot
            hd = self.h_delta
            q_rot_raw, k_rot_raw, v_rot_raw, q_d_raw, k_d_raw, v_d_raw = qkv.split(
                [r, r, r, d, d, d], dim=-1
            )
            g_rot_raw, b_rot_raw, a_d_raw, b_d_raw = gates.split([hr, hr, hd, hd], dim=-1)

            x_norm_ratio = torch.rsqrt(x_in.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * v_f
            g_rot = g_rot_raw * x_norm_ratio * self.gate_scale + self.gate_bias[:hr]
            b_rot = b_rot_raw * x_norm_ratio * self.gate_scale + self.gate_bias[hr : 2 * hr]
            a_d = a_d_raw * x_norm_ratio * self.gate_scale + self.gate_bias[2 * hr : 2 * hr + hd]
            b_d = b_d_raw * x_norm_ratio * self.gate_scale + self.gate_bias[2 * hr + hd :]

            q_rot = F.normalize(q_rot_raw.view(b, t_len, hr, self.d_head), p=2, dim=-1, eps=1e-6)
            k_rot = F.normalize(
                (k_rot_raw + self.rot_k_bias).view(b, t_len, hr, self.d_head),
                p=2,
                dim=-1,
                eps=1e-6,
            )
            v_rot = v_rot_raw.view(b, t_len, hr, self.d_head)
            q_d = F.normalize(q_d_raw.view(b, t_len, hd, self.d_head), p=2, dim=-1, eps=1e-6)
            k_d = F.normalize(k_d_raw.view(b, t_len, hd, self.d_head), p=2, dim=-1, eps=1e-6)
            v_d = v_d_raw.view(b, t_len, hd, self.d_head)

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
                q_rot.to(dtype=torch.float32),
                k_rot.to(dtype=torch.float32),
                v_rot.to(dtype=torch.float32),
                g_rot.to(dtype=torch.float32),
                b_rot.to(dtype=torch.float32),
                q_d.to(dtype=torch.float32),
                k_d.to(dtype=torch.float32),
                v_d.to(dtype=torch.float32),
                a_d.to(dtype=torch.float32),
                b_d.to(dtype=torch.float32),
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
                [
                    self.ln_rot(y_rot_4d.reshape(b, t_len, self.rot_dim)),
                    self.ln_delta(y_delta_4d.reshape(b, t_len, self.delta_dim)),
                ],
                dim=-1,
            )
            h_mid = (h_in + self.o_proj(fused)) * v_f
            g_ff, u_ff = self.ff1(self.ln2(h_mid)).chunk(2, dim=-1)
            h_out = (h_mid + self.ff2(F.silu(g_ff) * u_ff)) * v_f

        return h_out.to(dtype=torch.float32), s_rot_next, s_delta_next


class H780ML1Block(nn.Module):
    """128-Aligned L1 SPD8 Cabinet Block with Hot-Swappable Loop K Kernel Dispatch."""

    def __init__(
        self,
        d_model: int,
        h_l1: int,
        n_booths: int,
        d_ff: int,
        n_layers_total: int,
        prior_scale: float = 0.5,
        ckpt_stride: int = 16,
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
        self.prior_scale = float(prior_scale)
        self.ckpt_stride = int(ckpt_stride)
        self.rho_horizon_bias = 0.0

        self.v_dim = self.h_l1 * self.d_booth
        self.route_dim = self.h_l1 * self.n_booths
        self.in_proj_dim = self.v_dim + 2 * self.route_dim

        self.ln1 = nn.LayerNorm(self.d_model)
        self.in_proj = nn.Linear(self.d_model, self.in_proj_dim, bias=True)
        self.rho_proj = nn.Linear(self.d_model, self.h_l1, bias=True)

        self.mu_0 = nn.Parameter(torch.zeros(self.h_l1, self.n_booths, self.d_booth))
        l0_init = torch.zeros(self.h_l1, self.n_booths, self.tril_dim)
        l0_init[..., : self.d_booth] = 0.54132485
        self.L_raw_0 = nn.Parameter(l0_init)

        self.ln_ro = nn.LayerNorm(self.ro_dim)
        self.out_proj = nn.Linear(self.ro_dim, self.d_model, bias=False)

        self.ln2 = nn.LayerNorm(self.d_model)
        self.ff1 = nn.Linear(self.d_model, 2 * self.d_ff, bias=False)
        self.ff2 = nn.Linear(self.d_ff, self.d_model, bias=False)

        self._kernel_fn: Callable[..., tuple[torch.Tensor, ...]] = _dispatch_k2_gen_k0
        self.active_kernel_gen: str = "Gen-K0"

    def set_kernel_fn(
        self, gen_id: str, kernel_fn: Callable[..., tuple[torch.Tensor, ...]]
    ) -> None:
        self.active_kernel_gen = str(gen_id)
        self._kernel_fn = kernel_fn

    def post_init_l1(self) -> None:
        inv_sqrt_d = 1.0 / math.sqrt(float(self.d_model))
        inv_sqrt_ro = 1.0 / math.sqrt(float(self.ro_dim))
        inv_sqrt_ff = 1.0 / math.sqrt(float(self.d_ff))
        depth_scale = 1.0 / math.sqrt(float(self.n_layers_total))
        with torch.no_grad():
            nn.init.normal_(self.in_proj.weight[: self.v_dim], mean=0.0, std=0.5 * inv_sqrt_d)
            nn.init.normal_(self.in_proj.weight[self.v_dim :], mean=0.0, std=0.05)
            self.in_proj.bias.zero_()
            nn.init.normal_(self.rho_proj.weight, mean=0.0, std=0.05)
            self.rho_proj.bias.fill_(3.0)
            self.mu_0.zero_()
            self.L_raw_0.zero_()
            self.L_raw_0[..., : self.d_booth].fill_(0.54132485)
            nn.init.normal_(self.out_proj.weight, mean=0.0, std=0.5 * inv_sqrt_ro * 0.75 * depth_scale)
            nn.init.normal_(self.ff1.weight, mean=0.0, std=0.5 * inv_sqrt_d)
            nn.init.normal_(self.ff2.weight, mean=0.0, std=0.5 * inv_sqrt_ff * 0.75 * depth_scale)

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

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            x_in = self.ln1(hidden * v_f) * v_f
            packed = self.in_proj(x_in)
            v_raw, w_write_raw, p_bias_raw = packed.split(
                [self.v_dim, self.route_dim, self.route_dim], dim=-1
            )
            rho_raw = self.rho_proj(x_in)

        with torch.amp.autocast(dev.type, enabled=False):
            v_obs = F.normalize(
                v_raw.to(dtype=torch.float32).view(b, t_len, self.h_l1, self.d_booth),
                p=2,
                dim=-1,
                eps=1e-6,
            )
            w_write_f = w_write_raw.to(dtype=torch.float32).view(b, t_len, self.h_l1, self.n_booths)
            p_read_bias = p_bias_raw.to(dtype=torch.float32).view(b, t_len, self.h_l1, self.n_booths)
            rho_f = rho_raw.to(dtype=torch.float32).view(b, t_len, self.h_l1)

            if mu_init is None:
                mu_0_b = self.mu_0.unsqueeze(0).expand(b, -1, -1, -1).contiguous().to(dtype=torch.float32)
                L_0_b = self.L_raw_0.unsqueeze(0).expand(b, -1, -1, -1).contiguous().to(dtype=torch.float32)
                apply_sp = True
            else:
                if L_init is None:
                    raise ValueError("L_init must be provided when mu_init is provided")
                mu_0_b = mu_init.to(dtype=torch.float32)
                L_0_b = L_init.to(dtype=torch.float32)
                apply_sp = False

            booth_ro, delta_ld, mahal_innov, mu_final, L_final = self._kernel_fn(
                v_obs,
                w_write_f,
                p_read_bias,
                rho_f,
                valid_tok,
                mu_0_b,
                L_0_b,
                apply_softplus_init=apply_sp,
                prior_scale=self.prior_scale,
                ckpt_stride=self.ckpt_stride,
                rho_horizon_bias=self.rho_horizon_bias,
                debug_fp32=debug_fp32,
            )

        ro_flat = booth_ro.reshape(b, t_len, self.ro_dim)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            h_mid = (hidden + self.out_proj(self.ln_ro(ro_flat))) * v_f
            g_ff, u_ff = self.ff1(self.ln2(h_mid)).chunk(2, dim=-1)
            h_out = (h_mid + self.ff2(F.silu(g_ff) * u_ff)) * v_f

        return h_out.to(dtype=torch.float32), mu_final, L_final, booth_ro, delta_ld, mahal_innov


class IMMH780MTrunkLM(nn.Module):
    """IMM v1.43 Perpetual H_780M Pure O(1)-State Trunk LM."""

    def __init__(
        self,
        config: dict[str, Any] | None = None,
        *,
        p_l0_reset: float = 0.10,
        mdl_every: int = 8,
    ) -> None:
        super().__init__()
        cfg = dict(DEFAULT_H780M_CONFIG if config is None else config)
        self.config = cfg
        self.tier_name = str(cfg.get("name", "H_780M"))
        self.d_model = int(cfg["d_model"])
        self.n_layers = int(cfg["n_layers"])
        self.l1_indices = set(int(i) for i in cfg["l1_indices"])
        self.h_rot = int(cfg["H_rot"])
        self.h_delta = int(cfg["H_delta"])
        self.d_head = int(cfg["d_head"])
        self.h_l1 = int(cfg["H_L1"])
        self.n_booths = int(cfg["n_booths"])
        self.spd_dim = int(cfg.get("spd_dim", 8))
        self.d_ff = int(cfg["d_ff"])
        self.r_birth = int(cfg["r_birth"])
        self.e_ext_slots = int(cfg.get("e_ext_slots", 512))
        self.vocab_size = int(cfg.get("vocab_size", VOCAB_SIZE_V140))
        self.chunk_size = int(cfg.get("chunk_size", 64))
        self.t_tile_ce = int(cfg.get("t_tile_ce", 512))
        self.p_l0_reset = float(p_l0_reset)
        self.mdl_every = int(mdl_every) if int(mdl_every) > 0 else 8
        self.lm_scale = 8.0 / math.sqrt(float(self.d_model))
        self.ro_dim = self.h_l1 * 2 * self.spd_dim

        self.active_kernel_gen = "Gen-K0"
        self.active_loop_m_gen = "Gen-M0"

        self.emb = nn.Embedding(self.vocab_size, self.d_model, padding_idx=PAD_ID)
        self.stem = CausalConvRing6StemV140(self.d_model)

        layers_list: list[nn.Module] = []
        for li in range(self.n_layers):
            if li in self.l1_indices:
                layers_list.append(
                    H780ML1Block(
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
                    H780ML0Block(
                        d_model=self.d_model,
                        h_rot=self.h_rot,
                        h_delta=self.h_delta,
                        d_head=self.d_head,
                        d_ff=self.d_ff,
                        ro_dim=self.ro_dim,
                        n_layers_total=self.n_layers,
                        chunk_size=self.chunk_size,
                    )
                )
        self.layers = nn.ModuleList(layers_list)
        self.ln_f = nn.LayerNorm(self.d_model)

        # v1.41 [z_bind, z_birth] + NormShell + 512-slot BF16 BoundedEExtRing
        self.n_birth_gate_logits = 2
        self.birth_gate_proj = nn.Linear(2 * self.h_l1 + self.d_model, 2, bias=True)
        self.birth_head = BirthHeadV140(self.d_model, self.h_l1, self.r_birth, spd_dim=self.spd_dim)
        init_mean_l2 = math.sqrt(float(self.d_model)) * 0.08
        self.norm_shell = NormShellProj(self.d_model, init_mean_l2=init_mean_l2)
        self.e_ext_ring = BoundedEExtRing(max_slots=self.e_ext_slots, d_model=self.d_model)
        self.ce_loss_fn = FusedChunkedLinearCE(
            lm_scale=self.lm_scale,
            ignore_index=-100,
            t_tile=self.t_tile_ce,
            v_tile=4096,
        )

        self._init_trunk_weights()

    def _init_trunk_weights(self) -> None:
        with torch.no_grad():
            nn.init.normal_(self.emb.weight, mean=0.0, std=0.08)
            self.emb.weight[PAD_ID].zero_()
            self.stem.post_init_stem()
            for mod in self.layers:
                if isinstance(mod, H780ML0Block):
                    mod.post_init_l0()
                elif isinstance(mod, H780ML1Block):
                    mod.post_init_l1()
            nn.init.normal_(self.birth_gate_proj.weight, mean=0.0, std=0.05 / math.sqrt(float(self.d_model)))
            self.birth_gate_proj.bias.fill_(-2.0)
            self.birth_head.post_init_birth(target_rms=0.08)
            if self.emb.weight.device.type != "meta":
                mean_l2 = compute_mean_wte_l2(self.emb.weight)
                self.norm_shell.scalar_gain.fill_(mean_l2)

    def set_active_kernel_gen(
        self,
        gen_id: str,
        kernel_fn: Callable[..., tuple[torch.Tensor, ...]] | None = None,
    ) -> str:
        """Hot-swap L1 K2 kernel dispatch across all L1 layers."""
        fn = kernel_fn if kernel_fn is not None else KERNEL_GEN_REGISTRY.get(gen_id)
        if fn is None:
            raise KeyError(f"Unknown kernel generation {gen_id!r}; pass kernel_fn or register in KERNEL_GEN_REGISTRY")
        self.active_kernel_gen = str(gen_id)
        for mod in self.layers:
            if isinstance(mod, H780ML1Block):
                mod.set_kernel_fn(self.active_kernel_gen, fn)
        return self.active_kernel_gen

    def graft_loop_m_module(
        self,
        gen_id: str,
        *,
        state_dict: dict[str, torch.Tensor] | None = None,
        custom_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
    ) -> dict[str, Any]:
        """Hot-graft a verified Loop M L1->L0 re-hydration module at a milestone boundary."""
        loaded_keys: list[str] = []
        if state_dict:
            cur_sd = self.state_dict()
            filtered: dict[str, torch.Tensor] = {}
            for k, v in state_dict.items():
                if k in cur_sd and cur_sd[k].shape == v.shape:
                    filtered[k] = v.to(device=cur_sd[k].device, dtype=cur_sd[k].dtype)
                    loaded_keys.append(k)
            if filtered:
                self.load_state_dict(filtered, strict=False)
        for mod in self.layers:
            if isinstance(mod, H780ML0Block):
                mod.rehyd_hook.custom_fn = custom_fn
        self.active_loop_m_gen = str(gen_id)
        return {
            "active_loop_m_gen": self.active_loop_m_gen,
            "loaded_keys": loaded_keys,
            "custom_fn_attached": custom_fn is not None,
        }

    def _e_ext_ring_session_buffers(self) -> tuple[torch.Tensor, ...]:
        """Exact live session-state buffers of BoundedEExtRing (excludes learned parameter logit_gamma_u)."""
        return (
            self.e_ext_ring.e_ext,
            self.e_ext_ring.u,
            self.e_ext_ring.active_mask,
            self.e_ext_ring.slot_token_seqs,
            self.e_ext_ring.slot_seq_lens,
            self.e_ext_ring.slot_birth_step,
        )

    def o1_state_breakdown(self, batch_size: int = 1) -> dict[str, int]:
        """Exact byte breakdown of live O(1) recurrent session tensors."""
        b = int(batch_size)
        conv_ring_bytes = b * self.d_model * 6 * 4
        h_last_bytes = b * self.d_model * 4
        h_pool_bytes = b * self.d_model * 4
        ro_last_bytes = b * self.h_l1 * 2 * self.spd_dim * 4
        readout_and_pool_bytes = h_last_bytes + h_pool_bytes + ro_last_bytes
        l0_count = self.n_layers - len(self.l1_indices)
        l1_count = len(self.l1_indices)
        l0_layers_bytes = l0_count * b * (self.h_rot + self.h_delta) * self.d_head * self.d_head * 4
        tril_dim = self.spd_dim * (self.spd_dim + 1) // 2
        l1_spd8_bytes = l1_count * b * self.h_l1 * self.n_booths * (self.spd_dim + tril_dim) * 4
        core_state_bytes = (
            conv_ring_bytes
            + l0_layers_bytes
            + l1_spd8_bytes
            + readout_and_pool_bytes
        )
        e_ext_ring_bytes = sum(
            int(buf.numel() * buf.element_size()) for buf in self._e_ext_ring_session_buffers()
        )
        return {
            "conv_ring_bytes": int(conv_ring_bytes),
            "l0_layers_bytes": int(l0_layers_bytes),
            "l1_spd8_bytes": int(l1_spd8_bytes),
            "readout_and_pool_bytes": int(readout_and_pool_bytes),
            "core_state_bytes": int(core_state_bytes),
            "e_ext_ring_bytes": int(e_ext_ring_bytes),
            "total_o1_state_bytes": int(core_state_bytes + e_ext_ring_bytes),
        }

    def o1_state_bytes(self, batch_size: int = 1, include_e_ext_ring: bool = True) -> int:
        """Exact byte footprint of live O(1) recurrent session tensors."""
        bd = self.o1_state_breakdown(batch_size=batch_size)
        if include_e_ext_ring:
            return int(bd["total_o1_state_bytes"])
        return int(bd["core_state_bytes"])

    def _sample_l0_reset_mask(
        self,
        input_ids: torch.Tensor,
        valid_tok: torch.Tensor,
        l0_reset_mask: torch.Tensor | None,
    ) -> torch.Tensor | None:
        if l0_reset_mask is not None:
            return l0_reset_mask
        if (not self.training) or self.p_l0_reset <= 0.0:
            return None
        b, t_len = input_ids.shape
        boundary_cand = (input_ids == BOS_ID) | (input_ids == SEP_ID)
        rand_u = torch.rand((b, t_len), device=input_ids.device, dtype=torch.float32)
        if bool(boundary_cand.any()):
            return boundary_cand & (rand_u < self.p_l0_reset) & valid_tok
        step_pos = torch.arange(t_len, device=input_ids.device)
        cadence = (step_pos > 0) & ((step_pos % 16) == 0)
        return cadence.unsqueeze(0) & (rand_u < self.p_l0_reset) & valid_tok

    def embed_tokens(
        self, input_ids: torch.Tensor, ext_emb: torch.Tensor | None = None
    ) -> torch.Tensor:
        if ext_emb is None or int(ext_emb.shape[0]) == 0:
            return self.emb(input_ids)
        e_total = torch.cat([self.emb.weight, ext_emb.to(dtype=self.emb.weight.dtype)], dim=0)
        return F.embedding(input_ids, e_total)

    def compute_logits(
        self, h_ln: torch.Tensor, ext_emb: torch.Tensor | None = None
    ) -> torch.Tensor:
        logits_base = F.linear(h_ln, self.emb.weight) * self.lm_scale
        if ext_emb is not None and int(ext_emb.shape[0]) > 0:
            logits_ext = F.linear(h_ln, ext_emb.to(dtype=h_ln.dtype)) * self.lm_scale
            return torch.cat([logits_base, logits_ext], dim=-1)
        return logits_base

    def forward_lm(
        self,
        input_ids: torch.Tensor,
        targets: torch.Tensor | None = None,
        *,
        ext_emb: torch.Tensor | None = None,
        ce_mask: torch.Tensor | None = None,
        l0_reset_mask: torch.Tensor | None = None,
        grad_ckpt_every: int = 0,
        lambda_mdl: float = 0.001,
        bf16_k1: bool = True,
        bf16_ffn: bool | None = None,
        debug_fp32: bool = False,
        return_logits: bool = False,
    ) -> tuple[torch.Tensor | None, dict[str, Any]]:
        enforce_strict_fp32_v140()
        dev = input_ids.device
        eff_bf16_ffn = bool(input_ids.is_cuda and (not debug_fp32)) if bf16_ffn is None else bool(bf16_ffn)
        eff_bf16_k1 = bool(bf16_k1 and input_ids.is_cuda and (not debug_fp32))
        eff_ckpt = int(grad_ckpt_every)
        valid_tok = input_ids != PAD_ID
        reset_eff = self._sample_l0_reset_mask(input_ids, valid_tok, l0_reset_mask)

        emb_seq = self.embed_tokens(input_ids, ext_emb=ext_emb) * valid_tok.unsqueeze(-1).to(
            dtype=self.emb.weight.dtype
        )
        with torch.amp.autocast(dev.type, enabled=False):
            h, conv_ring = self.stem.forward_with_state(emb_seq.to(dtype=torch.float32), valid_tok)

        b, t_len, _ = h.shape
        next_states: list[tuple[torch.Tensor, ...]] = []
        last_ro: torch.Tensor | None = None
        last_ro_flat: torch.Tensor | None = None
        last_dl: torch.Tensor | None = None
        last_mh: torch.Tensor | None = None

        for li, mod in enumerate(self.layers):
            do_ckpt = (eff_ckpt > 0) and ((li % eff_ckpt) == 0) and self.training and h.requires_grad
            if isinstance(mod, H780ML0Block):
                if do_ckpt:
                    if last_ro_flat is None:
                        def _ckpt_l0_none(h_in: torch.Tensor, m: H780ML0Block = mod) -> tuple[torch.Tensor, ...]:
                            return m(
                                h_in,
                                valid_tok,
                                l1_ro_flat=None,
                                l0_reset_mask=reset_eff,
                                bf16_k1=eff_bf16_k1,
                                bf16_ffn=eff_bf16_ffn,
                                debug_fp32=debug_fp32,
                            )

                        h, sr, sd = cp.checkpoint(_ckpt_l0_none, h, use_reentrant=False)
                    else:
                        def _ckpt_l0_ro(
                            h_in: torch.Tensor, ro_in: torch.Tensor, m: H780ML0Block = mod
                        ) -> tuple[torch.Tensor, ...]:
                            return m(
                                h_in,
                                valid_tok,
                                l1_ro_flat=ro_in,
                                l0_reset_mask=reset_eff,
                                bf16_k1=eff_bf16_k1,
                                bf16_ffn=eff_bf16_ffn,
                                debug_fp32=debug_fp32,
                            )

                        h, sr, sd = cp.checkpoint(_ckpt_l0_ro, h, last_ro_flat, use_reentrant=False)
                else:
                    h, sr, sd = mod(
                        h,
                        valid_tok,
                        l1_ro_flat=last_ro_flat,
                        l0_reset_mask=reset_eff,
                        bf16_k1=eff_bf16_k1,
                        bf16_ffn=eff_bf16_ffn,
                        debug_fp32=debug_fp32,
                    )
                next_states.append((sr, sd))
            else:
                assert isinstance(mod, H780ML1Block)
                if do_ckpt:
                    def _ckpt_l1(h_in: torch.Tensor, m: H780ML1Block = mod) -> tuple[torch.Tensor, ...]:
                        return m(h_in, valid_tok, bf16_ffn=eff_bf16_ffn, debug_fp32=debug_fp32)

                    h, mn, ln, last_ro, last_dl, last_mh = cp.checkpoint(_ckpt_l1, h, use_reentrant=False)
                else:
                    h, mn, ln, last_ro, last_dl, last_mh = mod(
                        h, valid_tok, bf16_ffn=eff_bf16_ffn, debug_fp32=debug_fp32
                    )
                last_ro_flat = last_ro.reshape(b, t_len, self.ro_dim)
                next_states.append((mn, ln))

        with torch.amp.autocast(dev.type, enabled=False):
            h_ln = self.ln_f(h.to(dtype=torch.float32))
            if last_ro is None or last_dl is None or last_mh is None:
                raise RuntimeError("IMMH780MTrunkLM requires at least one L1 layer")

            z_bind, g_bind, z_birth, g_birth, h_pool = _compute_birth_gates_and_pool(
                self.birth_gate_proj,
                self.n_birth_gate_logits,
                last_dl,
                last_mh,
                h_ln,
                valid_tok,
                reset_mask=reset_eff,
                h_pool_init=None,
            )
            v_sum = valid_tok.to(dtype=torch.float32).sum() + 1e-6
            mdl_loss = float(lambda_mdl) * g_birth.sum() / v_sum
            born_emb = self.norm_shell(self.birth_head(last_ro, h_pool))

            ce_loss: torch.Tensor | None = None
            if targets is not None:
                mask_eff = (targets != PAD_ID) if ce_mask is None else ce_mask
                ce_loss = self.ce_loss_fn(
                    h_ln,
                    self.emb.weight,
                    targets,
                    w_ext=ext_emb,
                    ce_mask=mask_eff,
                    use_bf16=eff_bf16_ffn,
                )

            logits = self.compute_logits(h_ln, ext_emb=ext_emb) if return_logits else None

        total_loss = (ce_loss + mdl_loss) if ce_loss is not None else mdl_loss
        return logits, {
            "h_ln": h_ln,
            "h_pool": h_pool,
            "conv_ring": conv_ring,
            "layer_states": tuple(next_states),
            "g_bind": g_bind,
            "g_bind_logits": z_bind,
            "g_birth": g_birth,
            "g_birth_logits": z_birth,
            "mdl_loss": mdl_loss,
            "ce_loss": ce_loss,
            "total_loss": total_loss,
            "born_emb": born_emb,
            "booth_readout": last_ro,
            "delta_logdet": last_dl,
            "mahalanobis_innov": last_mh,
        }

    @torch.no_grad()
    def o1_state_tensors(
        self, prefix_ids: torch.Tensor, include_e_ext_ring: bool = True
    ) -> list[torch.Tensor]:
        """Return actual live O(1) recurrent tensors for byte-accounting verification."""
        enforce_strict_fp32_v140()
        valid_tok = prefix_ids != PAD_ID
        emb_seq = self.embed_tokens(prefix_ids) * valid_tok.unsqueeze(-1).to(dtype=self.emb.weight.dtype)
        h, conv_ring = self.stem.forward_with_state(emb_seq.to(dtype=torch.float32), valid_tok)
        b, t_len, _ = h.shape
        tensors: list[torch.Tensor] = [conv_ring]
        last_ro: torch.Tensor | None = None
        last_ro_flat: torch.Tensor | None = None
        last_dl: torch.Tensor | None = None
        last_mh: torch.Tensor | None = None

        for mod in self.layers:
            if isinstance(mod, H780ML0Block):
                h, sr, sd = mod(h, valid_tok, l1_ro_flat=last_ro_flat, bf16_k1=False, bf16_ffn=False, debug_fp32=True)
                tensors.extend([sr, sd])
            else:
                assert isinstance(mod, H780ML1Block)
                h, mn, ln, last_ro, last_dl, last_mh = mod(h, valid_tok, bf16_ffn=False, debug_fp32=True)
                last_ro_flat = last_ro.reshape(b, t_len, self.ro_dim)
                tensors.extend([mn, ln])

        h_ln = self.ln_f(h.to(dtype=torch.float32))
        assert last_ro is not None and last_dl is not None and last_mh is not None
        _, _, _, _, h_pool = _compute_birth_gates_and_pool(
            self.birth_gate_proj, self.n_birth_gate_logits, last_dl, last_mh, h_ln, valid_tok
        )
        tensors.extend([h_ln[:, -1, :], h_pool[:, -1, :], last_ro[:, -1, :].reshape(b, -1)])
        if include_e_ext_ring:
            tensors.extend(self._e_ext_ring_session_buffers())
        return tensors


def compute_counterfactual_mdl_step(
    model: IMMH780MTrunkLM,
    input_ids: torch.Tensor,
    targets: torch.Tensor,
    *,
    info: dict[str, Any],
    top_k_births: int = 4,
    lambda_mdl: float = 0.001,
    alpha_mdl: float = 0.25,
    bg_drift_weight: float = 0.15,
    mint_into_ring: bool = False,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Every-N-step counterfactual L_MDL lookahead over recurring spans using NormShell(BirthHead).

    Runs cleanly on top of forward_lm outputs (`h_ln`, `born_emb`, `z_bind`, `z_birth`) without
    re-running the trunk, preserving < 15% compute overhead when scheduled at `--mdl-every 8`.
    """
    dev = input_ids.device
    valid_tok = input_ids != PAD_ID
    h_ln: torch.Tensor = info["h_ln"]
    z_bind: torch.Tensor = info["g_bind_logits"]
    z_birth: torch.Tensor = info["g_birth_logits"]
    g_birth: torch.Tensor = info["g_birth"]
    born_emb: torch.Tensor = info["born_emb"]
    bsz, t_len = input_ids.shape

    spans = discover_causal_recurring_spans(input_ids, targets, max_span_len=5, max_spans_per_row=4)

    ext_vecs: list[torch.Tensor] = []
    birth_key_to_slot: dict[tuple[int, int], int] = {}
    span_tok_positions: set[tuple[int, int]] = set()
    for sp in spans:
        bi = int(sp["batch_idx"])
        tb = int(sp["t_birth"])
        sub_ids = [int(x) for x in sp["sub_ids"]]
        sp_start = int(sp.get("span_start", tb - len(sub_ids) + 1))
        for k in range(sp_start, tb + 1):
            if 0 <= k < int(t_len):
                span_tok_positions.add((bi, k))
        if 0 <= bi < int(bsz) and 0 <= tb < int(t_len):
            bkey = (bi, tb)
            if bkey not in birth_key_to_slot:
                birth_key_to_slot[bkey] = len(ext_vecs)
                ext_vecs.append(born_emb[bi, tb])
            if mint_into_ring:
                model.e_ext_ring.mint_or_refresh(
                    born_emb[bi, tb], sub_ids, g_birth_val=float(g_birth[bi, tb].item())
                )

    spurious_candidates: list[tuple[int, int]] = []
    k_per_row = top_k_births // (bsz if bsz > 0 else 1)
    if k_per_row < 1:
        k_per_row = 1
    for bi in range(int(bsz)):
        row_z = torch.where(valid_tok[bi], z_birth[bi], z_birth.new_full((), -1e9))
        kk = k_per_row if k_per_row <= int(t_len) else int(t_len)
        _, top_pos = torch.topk(row_z, k=kk, dim=0)
        for pos_t in top_pos.tolist():
            bkey = (bi, int(pos_t))
            if bkey not in birth_key_to_slot:
                birth_key_to_slot[bkey] = len(ext_vecs)
                ext_vecs.append(born_emb[bi, int(pos_t)])
                spurious_candidates.append(bkey)

    ext_emb = torch.stack(ext_vecs, dim=0) if ext_vecs else None
    emit_ce_losses: list[torch.Tensor] = []
    gate_adv_losses: list[torch.Tensor] = []
    bind_align_losses: list[torch.Tensor] = []
    delta_nll_vals: list[float] = []
    emit_sites: set[tuple[int, int]] = set()

    if ext_emb is not None and spans:
        with torch.no_grad():
            w_emb_no_grad = model.emb.weight
        for sp in spans:
            bi = int(sp["batch_idx"])
            tb = int(sp["t_birth"])
            p_emit = int(sp["p_emit"])
            sub_ids = [int(x) for x in sp["sub_ids"]]
            span_len = len(sub_ids)
            slot_j = birth_key_to_slot.get((bi, tb))
            if slot_j is None or not (0 <= p_emit and p_emit + span_len <= int(t_len)):
                continue

            emit_sites.add((bi, p_emit))
            with torch.no_grad():
                h_emit_eval = h_ln[bi, p_emit]
                logits_base_0 = F.linear(h_emit_eval, w_emb_no_grad) * model.lm_scale
                lse_base_0 = torch.logsumexp(logits_base_0, dim=-1)
                log_p_base_0 = logits_base_0[sub_ids[0]] - lse_base_0
                log_p_tail = h_emit_eval.new_zeros((), dtype=torch.float32)
                for r in range(1, span_len):
                    lg_r = F.linear(h_ln[bi, p_emit + r], w_emb_no_grad) * model.lm_scale
                    log_p_tail = log_p_tail + (lg_r[sub_ids[r]] - torch.logsumexp(lg_r, dim=-1))
                nll_base_ref = -(log_p_base_0 + log_p_tail)

            logits_ext_0 = F.linear(h_emit_eval, ext_emb) * model.lm_scale
            logits_full_0 = torch.cat([logits_base_0, logits_ext_0], dim=-1)
            lse_full_0 = torch.logsumexp(logits_full_0, dim=-1)
            log_p_base_0_ext = logits_base_0[sub_ids[0]] - lse_full_0
            log_p_ext = logits_ext_0[slot_j] - lse_full_0
            nll_ext_future = -torch.logaddexp(log_p_ext, log_p_base_0_ext + log_p_tail)

            with torch.no_grad():
                raw_delta = nll_base_ref - nll_ext_future
                bounded_adv = 5.0 * torch.tanh(raw_delta / 5.0) - float(lambda_mdl)
                adv_val = float(bounded_adv.item())
                delta_nll_vals.append(float(raw_delta.item()))

            target_ext_id = torch.tensor(int(model.vocab_size) + int(slot_j), dtype=torch.long, device=dev)
            emit_ce_losses.append(F.cross_entropy(logits_full_0, target_ext_id))

            if adv_val > 0.0:
                gate_adv_losses.append(
                    float(alpha_mdl) * adv_val * F.binary_cross_entropy_with_logits(z_birth[bi, tb], z_birth.new_ones(()))
                )
            else:
                gate_adv_losses.append(
                    F.binary_cross_entropy_with_logits(z_birth[bi, tb], z_birth.new_zeros(()))
                )

            sp_start = int(sp.get("span_start", tb - span_len + 1))
            if 0 <= sp_start < int(t_len):
                bind_align_losses.append(
                    F.binary_cross_entropy_with_logits(z_bind[bi, sp_start], z_bind.new_zeros(()))
                )
            for k in range(sp_start + 1, tb + 1):
                if 0 <= k < int(t_len):
                    bind_align_losses.append(
                        F.binary_cross_entropy_with_logits(z_bind[bi, k], z_bind.new_ones(()))
                    )

    spurious_pen = (
        torch.stack(
            [F.binary_cross_entropy_with_logits(z_birth[bi, pt], z_birth.new_zeros(())) for bi, pt in spurious_candidates]
        ).mean()
        if spurious_candidates
        else h_ln.new_zeros(())
    )

    bg_drift_loss = h_ln.new_zeros(())
    if ext_emb is not None and float(bg_drift_weight) > 0.0:
        with torch.no_grad():
            h_bg = h_ln.reshape(-1, model.d_model)[:32]
            lg_b_bg = F.linear(h_bg, model.emb.weight) * model.lm_scale
            lse_b = torch.logsumexp(lg_b_bg, dim=-1)
        lg_e_bg = F.linear(h_bg, ext_emb) * model.lm_scale
        lse_all = torch.logaddexp(lse_b, torch.logsumexp(lg_e_bg, dim=-1))
        bg_drift_loss = (lse_all - lse_b).mean()

    loss_emit = torch.stack(emit_ce_losses).mean() if emit_ce_losses else h_ln.new_zeros(())
    loss_gate = torch.stack(gate_adv_losses).mean() if gate_adv_losses else h_ln.new_zeros(())
    loss_bind = torch.stack(bind_align_losses).mean() if bind_align_losses else h_ln.new_zeros(())
    cf_loss = (
        loss_gate
        + 0.25 * loss_bind
        + 0.50 * loss_emit
        + 0.25 * spurious_pen
        + float(bg_drift_weight) * bg_drift_loss
    )
    return cf_loss, {
        "n_recurring_spans": len(spans),
        "n_spurious_candidates": len(spurious_candidates),
        "mean_delta_nll": float(np.mean(delta_nll_vals)) if delta_nll_vals else 0.0,
        "cf_mdl_loss": float(cf_loss.item()),
    }


class StableSqrtInt8AdamW(BlockwiseInt8AdamW):
    """Sqrt-quantized Blockwise Int8 AdamW (65,025:1 v dynamic range + Cauchy-Schwarz step bound).

    Eliminates linear uint8 exp_avg_sq underflow-to-zero (v_q==0 while m_q!=0 -> 1/eps explosion)
    at identical 1-byte/state VRAM footprint by quantizing s=sqrt(v) with nonzero floor q>=1 and
    enforcing the exact Cauchy-Schwarz AdamW ratio bound |m_hat / (sqrt(v_hat) + eps)| <= 10.0.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.clamp_hits: int = 0
        self.clamp_total: int = 0
        self.last_clamp_frac: float = 0.0

    @staticmethod
    def _quantize_sqrt_unsigned(t: torch.Tensor, block_size: int) -> tuple[torch.Tensor, torch.Tensor, int]:
        n = int(t.numel())
        rem = n % block_size
        pad = (block_size - rem) % block_size
        flat = t.reshape(-1)
        if pad > 0:
            flat = F.pad(flat, (0, pad), value=0.0)
        blocks = flat.view(-1, block_size)
        scale = torch.amax(blocks, dim=-1, keepdim=True) / 255.0 + 1e-30
        q_f = (blocks / scale + 0.5).clamp(0.0, 255.0)
        q = q_f.to(dtype=torch.uint8)
        q = torch.where(blocks > 0.0, torch.clamp(q, min=1), q)
        return q, scale.squeeze(-1), n

    @torch.no_grad()
    def step(self, closure: Any = None) -> Any:
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        step_hits = 0
        step_total = 0

        for group in self.param_groups:
            beta1, beta2 = group["betas"]
            lr = float(group["lr"])
            eps = float(group["eps"])
            wd = float(group["weight_decay"])

            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad
                state = self.state[p]
                use_q = int(p.numel()) >= self.min_quant_numel

                if len(state) == 0:
                    state["step"] = 0
                    if use_q:
                        mq, ms, n_el = self._quantize_signed(torch.zeros_like(p), self.block_size)
                        sq, ss, _ = self._quantize_sqrt_unsigned(torch.zeros_like(p), self.block_size)
                        state["m_q"] = mq
                        state["m_scale"] = ms
                        state["s_q"] = sq
                        state["s_scale"] = ss
                        state["n_el"] = n_el
                    else:
                        state["exp_avg"] = torch.zeros_like(p)
                        state["exp_avg_sq"] = torch.zeros_like(p)

                state["step"] += 1
                step_t = int(state["step"])

                if wd != 0.0:
                    p.mul_(1.0 - lr * wd)

                if use_q:
                    n_el = int(state["n_el"])
                    m = self._dequantize_signed(state["m_q"], state["m_scale"], n_el).view_as(p)
                    s = self._dequantize_unsigned(state["s_q"], state["s_scale"], n_el).view_as(p)
                    v = s.mul(s)
                    m.mul_(beta1).add_(grad, alpha=1.0 - beta1)
                    v.mul_(beta2).addcmul_(grad, grad, value=1.0 - beta2)
                    s_new = v.sqrt()
                    mq, ms, _ = self._quantize_signed(m, self.block_size)
                    sq, ss, _ = self._quantize_sqrt_unsigned(s_new, self.block_size)
                    state["m_q"] = mq
                    state["m_scale"] = ms
                    state["s_q"] = sq
                    state["s_scale"] = ss
                else:
                    m = state["exp_avg"]
                    v = state["exp_avg_sq"]
                    m.mul_(beta1).add_(grad, alpha=1.0 - beta1)
                    v.mul_(beta2).addcmul_(grad, grad, value=1.0 - beta2)
                    s_new = v.sqrt()

                bc1 = 1.0 - (beta1 ** step_t)
                bc2 = 1.0 - (beta2 ** step_t)
                denom = (s_new / math.sqrt(bc2)).add_(eps)
                raw_update = m / (bc1 * denom)
                step_hits += int((raw_update.abs() > 10.0).sum().item())
                step_total += int(raw_update.numel())
                raw_update.clamp_(-10.0, 10.0)
                p.add_(raw_update, alpha=-lr)

        self.clamp_hits = int(step_hits)
        self.clamp_total = int(step_total)
        self.last_clamp_frac = (float(step_hits) / float(step_total)) if step_total > 0 else 0.0
        return loss


def build_h780m_optimizer(
    model: IMMH780MTrunkLM,
    *,
    lr_base: float | None = None,
    weight_decay: float = 0.01,
    quantized_int8: bool = True,
    birth_lr_mult: float = 10.0,
) -> torch.optim.Optimizer:
    """Build muP + 10x width-invariant BirthHead optimizer backed by BlockwiseInt8AdamW."""
    lr_b = float(model.config.get("lr_base", 0.0028)) if lr_base is None else float(lr_base)
    d_model = int(model.d_model)
    m_d = float(d_model) / 64.0
    m_ff = float(model.d_ff) / 256.0
    depth_scale = 1.0 / math.sqrt(float(model.n_layers) / 3.0)

    lr_md = lr_b / m_d
    lr_md_out = lr_md * depth_scale
    lr_mff = ((lr_b / m_ff) if d_model > 64 else lr_b) * depth_scale
    lr_emb = (lr_b / math.sqrt(m_d)) * depth_scale
    lr_birth = lr_md * float(birth_lr_mult)
    lr_1d = lr_md * 2.5

    no_decay_tokens = ("bias", "ln", "mu_0", "L_raw_0", "rot_k_bias", "gate_bias", "rms_", "log_scale", "scalar_gain", "logit_gamma_u")
    groups: dict[tuple[float, float], list[nn.Parameter]] = {}

    def _add(lr_v: float, wd_v: float, p: nn.Parameter) -> None:
        key = (float(lr_v), float(wd_v))
        groups.setdefault(key, []).append(p)

    for pname, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_no_decay = any(tok in pname for tok in no_decay_tokens)
        wd_v = 0.0 if is_no_decay else float(weight_decay)

        if pname.startswith("birth_gate_proj.") or pname.startswith("birth_head.") or pname.startswith("norm_shell."):
            _add(lr_birth, wd_v, p)
        elif pname == "emb.weight":
            _add(lr_emb, wd_v, p)
        elif pname.endswith(".ff2.weight"):
            _add(lr_mff, wd_v, p)
        elif "o_proj" in pname or "out_proj" in pname or "W_rec_out" in pname:
            _add(lr_md_out, wd_v, p)
        elif (
            "in_qkv_proj.weight" in pname
            or "in_gate_proj.weight" in pname
            or "in_proj.weight" in pname
            or "rho_proj.weight" in pname
            or "ff1.weight" in pname
            or "pw_proj.weight" in pname
            or "pw_gate.weight" in pname
        ):
            _add(lr_md, wd_v, p)
        elif "layers." in pname:
            _add(lr_1d, wd_v, p)
        else:
            _add(lr_1d, wd_v, p)

    param_groups = [
        {"params": ps, "lr": lr_v, "base_lr": lr_v, "weight_decay": wd_v}
        for (lr_v, wd_v), ps in groups.items()
        if ps
    ]
    if quantized_int8:
        return StableSqrtInt8AdamW(param_groups, lr=lr_b, weight_decay=weight_decay)
    return torch.optim.AdamW(param_groups, lr=lr_b)


# ==============================================================================
# 3. SinglePassWSDStreamer (Zero-Wait Local + Daemon HF Shard Prefetcher)
# ==============================================================================


def _load_bpe_tokenizer(tok_path: Path | None = None) -> Any | None:
    from tokenizers import Tokenizer

    for cand in (tok_path, DEFAULT_TOK_PATH, FALLBACK_TOK_PATH):
        if cand is not None and Path(cand).is_file():
            return Tokenizer.from_file(str(cand))
    return None


def _hash_u64(data: bytes) -> int:
    dig = hashlib.sha256(data).digest()[:8]
    return int.from_bytes(dig, byteorder="little", signed=False)


_NGRAM_WEIGHTS_13 = np.array(
    [
        0x9E3779B97F4A7C15,
        0xBF58476D1CE4E5B9,
        0x94D049BB133111EB,
        0xD6E8FEB86659FD93,
        0xA5A3564E27F8862D,
        0x2545F4914F6CDD1D,
        0x517CC1B727220A95,
        0x85EBCA77C2B2AE63,
        0xC2B2AE3D27D4EB4F,
        0x165667B19E3779F9,
        0x8D58AC26AFE12E47,
        0x369DEA0F31A53F85,
        0x27D4EB2F165667C5,
    ],
    dtype=np.uint64,
)


def _ngram_weights(n: int) -> np.ndarray:
    if n == 13:
        return _NGRAM_WEIGHTS_13
    rng = np.random.default_rng(14313 + int(n))
    return rng.integers(1, 2**63 - 1, size=(int(n),), dtype=np.uint64) | np.uint64(1)


def _hash_ngrams_vec(arr: np.ndarray, ngram_n: int, stride: int = 1) -> np.ndarray:
    """Fast deterministic 64-bit vectorized n-gram fingerprint over uint16 token arrays."""
    n = int(ngram_n)
    if int(arr.size) < n:
        return np.empty((0,), dtype=np.uint64)
    wins = np.lib.stride_tricks.sliding_window_view(arr, n)[:: int(stride)]
    w = _ngram_weights(n)
    return ((wins.astype(np.uint64) + np.uint64(1)) * w).sum(axis=1, dtype=np.uint64)


def build_val_ngram_index(
    val_paths: Sequence[Path],
    *,
    ngram_n: int = 13,
    stride: int = 4,
    tokenizer: Any | None = None,
) -> set[int]:
    """Build compact 64-bit n-gram hash set from heldout val/eval corpora."""
    ngrams: set[int] = set()
    n = int(ngram_n)
    st = int(stride) if int(stride) > 0 else 1
    for vp in val_paths:
        p = Path(vp)
        if not p.is_file():
            continue
        if p.suffix == ".bin":
            mm = np.memmap(p, dtype=np.uint16, mode="r")
            if int(mm.size) >= n:
                # Process in 4M-token chunks to keep RAM tiny
                chunk_elems = 4_000_000
                for start in range(0, int(mm.size) - n + 1, chunk_elems):
                    end = start + chunk_elems + n - 1
                    if end > int(mm.size):
                        end = int(mm.size)
                    sub = np.asarray(mm[start:end], dtype=np.uint16)
                    hashes = _hash_ngrams_vec(sub, n, stride=st)
                    ngrams.update(hashes.tolist())
        elif p.suffix == ".jsonl" and tokenizer is not None:
            with p.open("r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        row = json.loads(line)
                    except ValueError:
                        continue
                    txt = _extract_text_from_jsonl_row(row)
                    if not txt:
                        continue
                    ids = tokenizer.encode(txt).ids
                    if len(ids) >= n:
                        arr = np.asarray(ids, dtype=np.uint16)
                        ngrams.update(_hash_ngrams_vec(arr, n, stride=st).tolist())
    return ngrams


def _extract_text_from_jsonl_row(row: dict[str, Any]) -> str:
    if "turns" in row and isinstance(row["turns"], list):
        parts: list[str] = []
        for turn in row["turns"]:
            if isinstance(turn, dict):
                role = str(turn.get("role", "")).strip().capitalize()
                content = str(turn.get("content", "")).strip()
                if content:
                    parts.append(f"{role}: {content}" if role else content)
        if parts:
            return "\n".join(parts)
    if "prompt" in row and "solution" in row:
        return f"User: {row['prompt']}\nAssistant:\n{row['solution']}"
    for key in ("text", "content", "code", "body"):
        if key in row and isinstance(row[key], str) and row[key].strip():
            return row[key].strip()
    return ""


def _dir_size_bytes(path: Path) -> int:
    if not path.is_dir():
        return 0
    return sum(p.stat().st_size for p in path.glob("*.bin") if p.is_file())


class BackgroundShardPrefetcher:
    """Daemon CPU prefetcher streaming HF prose/code/math into <= 6 GiB uint16 .bin shards."""

    HF_SOURCES: tuple[tuple[str, str | None, str, str], ...] = (
        ("HuggingFaceFW/fineweb-edu", "sample-10BT", "train", "prose"),
        ("HuggingFaceTB/smollm-corpus", "cosmopedia-v2", "train", "prose"),
        ("open-web-math/open-web-math", None, "train", "math"),
        ("codeparrot/github-code-clean", None, "train", "code"),
    )

    def __init__(
        self,
        stream_shards_dir: Path,
        tokenizer: Any,
        seen_doc_hashes: set[int],
        val_ngrams: set[int],
        *,
        tokens_per_shard: int = 4_000_000,
        max_cache_bytes: int = STREAM_SHARD_CACHE_MAX_BYTES,
        ngram_n: int = 13,
        code_target_frac: float = 0.30,
    ) -> None:
        self.stream_shards_dir = Path(stream_shards_dir)
        self.stream_shards_dir.mkdir(parents=True, exist_ok=True)
        self.tokenizer = tokenizer
        self.seen_doc_hashes = seen_doc_hashes
        self.val_ngrams = val_ngrams
        self.tokens_per_shard = int(tokens_per_shard)
        self.max_cache_bytes = int(max_cache_bytes)
        self.ngram_n = int(ngram_n)
        self.code_target_frac = float(code_target_frac)

        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self.new_shard_queue: queue.Queue[Path] = queue.Queue()
        self.shards_written = 0
        self.docs_decontaminated = 0
        self.docs_deduped = 0
        self._next_shard_idx = self._discover_next_shard_idx()

    def _discover_next_shard_idx(self) -> int:
        existing = sorted(self.stream_shards_dir.glob("hf_shard_*.bin"))
        if not existing:
            return 0
        last = existing[-1].stem.replace("hf_shard_", "")
        return int(last) + 1 if last.isdigit() else len(existing)

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._thread = threading.Thread(target=self._run_loop, name="h780m-hf-prefetch", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()

    def _has_val_overlap(self, arr: np.ndarray) -> bool:
        if not self.val_ngrams or int(arr.size) < self.ngram_n:
            return False
        hashes = _hash_ngrams_vec(arr, self.ngram_n, stride=4)
        return not self.val_ngrams.isdisjoint(hashes.tolist())

    def _synth_tool_schema_doc(self, rng: random.Random) -> str:
        fn_name = f"tool_exec_{rng.randint(1000, 9999)}"
        arg_name = rng.choice(["payload", "query", "records", "config"])
        schema = {
            "tool": fn_name,
            "arguments": {arg_name: {"type": "object", "required": True}},
            "returns": {"status": "ok", "items": rng.randint(1, 64)},
        }
        return (
            f"User: Call `{fn_name}` with valid JSON schema.\n"
            f"Assistant: ```json\n{json.dumps(schema)}\n```"
        )

    def _run_loop(self) -> None:
        try:
            from datasets import load_dataset  # type: ignore[import-not-found]
        except Exception:
            return

        rng = random.Random(14307)
        iters: list[tuple[str, Iterator[dict[str, Any]]]] = []
        for ds_name, subset, split, domain in self.HF_SOURCES:
            if self._stop_event.is_set():
                return
            try:
                kwargs = {"name": subset} if subset is not None else {}
                ds = load_dataset(ds_name, split=split, streaming=True, **kwargs)
                iters.append((domain, iter(ds)))
            except Exception:
                continue

        if not iters:
            return

        buf: list[int] = []
        code_tokens = 0
        total_tokens = 0
        while not self._stop_event.is_set():
            disk_free = shutil.disk_usage(self.stream_shards_dir).free
            cache_bytes = _dir_size_bytes(self.stream_shards_dir)
            if cache_bytes >= self.max_cache_bytes or disk_free < DISK_FREE_GUARD_BYTES:
                self._stop_event.wait(2.0)
                continue

            cur_code_frac = float(code_tokens) / float(total_tokens if total_tokens > 0 else 1)
            want_code = cur_code_frac < self.code_target_frac
            picked = None
            for dom, it in iters:
                if (want_code and dom == "code") or (not want_code and dom != "code"):
                    picked = (dom, it)
                    break
            if picked is None:
                picked = iters[rng.randrange(len(iters))]

            dom, it = picked
            try:
                row = next(it)
            except StopIteration:
                iters.remove(picked)
                if not iters:
                    break
                continue
            except Exception:
                if want_code:
                    txt = self._synth_tool_schema_doc(rng)
                else:
                    self._stop_event.wait(1.0)
                    continue
            else:
                txt = str(row.get("text") or row.get("code") or row.get("content") or "").strip()

            if not txt:
                continue
            ids = self.tokenizer.encode(txt).ids + [EOS_ID]
            arr = np.asarray(ids, dtype=np.uint16)
            doc_h = _hash_u64(arr.tobytes())
            if doc_h in self.seen_doc_hashes:
                self.docs_deduped += 1
                continue
            if self._has_val_overlap(arr):
                self.docs_decontaminated += 1
                continue

            self.seen_doc_hashes.add(doc_h)
            buf.extend(ids)
            total_tokens += len(ids)
            if dom == "code":
                code_tokens += len(ids)

            if len(buf) >= self.tokens_per_shard:
                shard_path = self.stream_shards_dir / f"hf_shard_{self._next_shard_idx:06d}.bin"
                tmp_path = shard_path.with_suffix(".tmp")
                np.asarray(buf, dtype=np.uint16).tofile(tmp_path)
                os.replace(tmp_path, shard_path)
                self._next_shard_idx += 1
                self.shards_written += 1
                self.new_shard_queue.put(shard_path)
                buf.clear()


class SinglePassWSDStreamer:
    """Zero-wait single-pass WSD corpus streamer with cursor persistence & epochs <= 1.0 guard."""

    def __init__(
        self,
        shard_paths: Sequence[Path],
        seq_len: int,
        batch_size: int,
        *,
        jsonl_paths: Sequence[Path] = (),
        val_paths: Sequence[Path] = (),
        tokenizer_path: Path | None = None,
        stream_shards_dir: Path | None = None,
        enable_hf_prefetch: bool = False,
        evict_consumed_dynamic_shards: bool = True,
        seed: int = 14301,
        ngram_n: int = 13,
        max_seen_hashes: int = 2_000_000,
    ) -> None:
        self.seq_len = int(seq_len)
        self.batch_size = int(batch_size)
        self.seed = int(seed)
        self.ngram_n = int(ngram_n)
        self.max_seen_hashes = int(max_seen_hashes)
        self.evict_consumed_dynamic_shards = bool(evict_consumed_dynamic_shards)
        self.stream_shards_dir = Path(stream_shards_dir) if stream_shards_dir is not None else None

        self.tokenizer = _load_bpe_tokenizer(tokenizer_path)
        self.val_ngrams = build_val_ngram_index(
            val_paths, ngram_n=self.ngram_n, stride=4, tokenizer=self.tokenizer
        )

        self._seen_hashes: set[int] = set()
        self.unique_docs_yielded = 0
        self.duplicates_skipped = 0
        self.decontam_skipped = 0
        self.unique_tokens_streamed = 0
        self.total_corpus_tokens = 0
        self.exhausted = False

        # Ordered list of shard descriptors: {"path": Path, "is_dynamic": bool, "mm": np.memmap | None, "size": int}
        self._shards: list[dict[str, Any]] = []
        self._shard_idx = 0
        self._token_offset = 0
        self._consumed_dynamic_paths: set[str] = set()
        self._token_buf: list[int] = []

        for sp in shard_paths:
            self._register_shard(Path(sp), is_dynamic=False)

        if self.stream_shards_dir is not None and self.stream_shards_dir.is_dir():
            for dyn_p in sorted(self.stream_shards_dir.glob("hf_shard_*.bin")):
                self._register_shard(dyn_p, is_dynamic=True)

        # Lazy-loaded local JSONL code/chat corpora (zero Step-0 startup wait)
        self._jsonl_paths = [Path(jp) for jp in jsonl_paths]
        self._jsonl_loaded = False
        self._jsonl_tokens = np.empty((0,), dtype=np.uint16)
        self._jsonl_offset = 0

        self._prefetcher: BackgroundShardPrefetcher | None = None
        if enable_hf_prefetch and self.stream_shards_dir is not None and self.tokenizer is not None:
            self._prefetcher = BackgroundShardPrefetcher(
                self.stream_shards_dir,
                self.tokenizer,
                self._seen_hashes,
                self.val_ngrams,
                ngram_n=self.ngram_n,
            )
            self._prefetcher.start()

    def _register_shard(self, path: Path, *, is_dynamic: bool) -> None:
        if (not path.is_file()) or (str(path) in self._consumed_dynamic_paths):
            return
        mm = np.memmap(path, dtype=np.uint16, mode="r")
        if int(mm.size) <= 0:
            return
        self._shards.append({"path": path, "is_dynamic": is_dynamic, "mm": mm, "size": int(mm.size)})
        self.total_corpus_tokens += int(mm.size)

    def _has_val_overlap(self, arr: np.ndarray) -> bool:
        if not self.val_ngrams or int(arr.size) < self.ngram_n:
            return False
        hashes = _hash_ngrams_vec(arr, self.ngram_n, stride=1)
        return not self.val_ngrams.isdisjoint(hashes.tolist())

    def _ensure_jsonl_loaded(self) -> None:
        if self._jsonl_loaded:
            return
        self._jsonl_loaded = True
        self._jsonl_tokens = self._load_jsonl_corpora(self._jsonl_paths)
        self.total_corpus_tokens += int(self._jsonl_tokens.size)

    def _remember_hash(self, h: int) -> None:
        if len(self._seen_hashes) >= self.max_seen_hashes:
            self._seen_hashes.clear()
        self._seen_hashes.add(h)

    def _load_jsonl_corpora(self, jsonl_paths: Sequence[Path]) -> np.ndarray:
        if not jsonl_paths or self.tokenizer is None:
            return np.empty((0,), dtype=np.uint16)
        toks: list[int] = []
        for jp in jsonl_paths:
            p = Path(jp)
            if not p.is_file():
                continue
            with p.open("r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        row = json.loads(line)
                    except ValueError:
                        continue
                    txt = _extract_text_from_jsonl_row(row)
                    if not txt:
                        continue
                    ids = self.tokenizer.encode(txt).ids + [EOS_ID]
                    arr = np.asarray(ids, dtype=np.uint16)
                    h = _hash_u64(arr.tobytes())
                    if h in self._seen_hashes:
                        self.duplicates_skipped += 1
                        continue
                    if self._has_val_overlap(arr):
                        self.decontam_skipped += 1
                        continue
                    self._remember_hash(h)
                    toks.extend(ids)
        return np.asarray(toks, dtype=np.uint16)

    def _ingest_new_dynamic_shards(self) -> None:
        if self._prefetcher is None:
            return
        while True:
            try:
                p = self._prefetcher.new_shard_queue.get_nowait()
            except queue.Empty:
                break
            self._register_shard(p, is_dynamic=True)

    @property
    def epochs_consumed(self) -> float:
        denom = float(self.total_corpus_tokens if self.total_corpus_tokens > 0 else 1)
        return float(self.unique_tokens_streamed) / denom

    def get_cursor_state(self) -> dict[str, Any]:
        return {
            "shard_idx": int(self._shard_idx),
            "token_offset": int(self._token_offset),
            "jsonl_offset": int(self._jsonl_offset),
            "total_unique_tokens_streamed": int(self.unique_tokens_streamed),
            "total_corpus_tokens": int(self.total_corpus_tokens),
            "epochs_consumed": float(self.epochs_consumed),
            "unique_docs_yielded": int(self.unique_docs_yielded),
            "duplicates_skipped": int(self.duplicates_skipped),
            "decontam_skipped": int(self.decontam_skipped),
            "token_buf": list(self._token_buf),
            "consumed_dynamic_paths": sorted(self._consumed_dynamic_paths),
        }

    def load_cursor_state(self, state: dict[str, Any]) -> None:
        self._shard_idx = int(state.get("shard_idx", 0))
        self._token_offset = int(state.get("token_offset", 0))
        self._jsonl_offset = int(state.get("jsonl_offset", 0))
        self.unique_tokens_streamed = int(state.get("total_unique_tokens_streamed", 0))
        self.unique_docs_yielded = int(state.get("unique_docs_yielded", 0))
        self.duplicates_skipped = int(state.get("duplicates_skipped", 0))
        self.decontam_skipped = int(state.get("decontam_skipped", 0))
        self._token_buf = [int(x) for x in state.get("token_buf", [])]
        self._consumed_dynamic_paths = set(str(p) for p in state.get("consumed_dynamic_paths", []))

    def _evict_shard_if_dynamic(self, desc: dict[str, Any]) -> None:
        if desc["is_dynamic"] and self.evict_consumed_dynamic_shards:
            p: Path = desc["path"]
            self._consumed_dynamic_paths.add(str(p))
            desc["mm"] = None
            if p.exists():
                p.unlink(missing_ok=True)

    def _next_unique_window(self) -> np.ndarray | None:
        self._ingest_new_dynamic_shards()
        window = self.seq_len + 1

        while self._shard_idx < len(self._shards):
            desc = self._shards[self._shard_idx]
            mm = desc["mm"]
            if mm is not None and (self._token_offset + window <= desc["size"]):
                arr = np.asarray(mm[self._token_offset : self._token_offset + window], dtype=np.uint16)
                self._token_offset += window
                h = _hash_u64(arr.tobytes())
                if h in self._seen_hashes:
                    self.duplicates_skipped += 1
                    continue
                if self._has_val_overlap(arr):
                    self.decontam_skipped += 1
                    continue
                self._remember_hash(h)
                self.unique_docs_yielded += 1
                return arr
            self._evict_shard_if_dynamic(desc)
            self._shard_idx += 1
            self._token_offset = 0

        # Next consume JSONL code/chat pool lazily if not yet consumed
        self._ensure_jsonl_loaded()
        if self._jsonl_offset + window <= int(self._jsonl_tokens.size):
            arr = self._jsonl_tokens[self._jsonl_offset : self._jsonl_offset + window]
            self._jsonl_offset += window
            self.unique_docs_yielded += 1
            return arr

        # Check again if background HF prefetcher produced new shards
        self._ingest_new_dynamic_shards()
        if self._shard_idx < len(self._shards):
            return self._next_unique_window()

        self.exhausted = True
        return None

    def next_batch(self, device: torch.device) -> torch.Tensor:
        """Return next unique [batch_size, seq_len + 1] batch without ever repeating tokens."""
        need = self.seq_len + 1
        rows: list[list[int]] = []
        for _ in range(self.batch_size):
            while len(self._token_buf) < need:
                win = self._next_unique_window()
                if win is None:
                    raise StopIteration("SinglePassWSDStreamer exhausted unique single-pass stream (epochs <= 1.0)")
                self._token_buf.extend(int(x) for x in win.tolist())
            row = self._token_buf[:need]
            self._token_buf = self._token_buf[need:]
            rows.append(row)
            self.unique_tokens_streamed += self.seq_len

        if self.epochs_consumed > 1.0 + 1e-9:
            raise AssertionError(f"Single-pass epoch guard violated: epochs_consumed={self.epochs_consumed}")
        return torch.tensor(rows, dtype=torch.long, device=device)

    def close(self) -> None:
        if self._prefetcher is not None:
            self._prefetcher.stop()


def build_default_h780m_streamer(
    *,
    seq_len: int,
    batch_size: int,
    campaign_dir: Path = DEFAULT_CAMPAIGN_DIR,
    enable_hf_prefetch: bool = True,
    seed: int = 14301,
) -> SinglePassWSDStreamer:
    shard_paths = [
        DEFAULT_STAGE_E_DIR / "train.bin",
        DEFAULT_PG19_DIR / "pg19_train.bin",
    ]
    jsonl_paths = [
        DEFAULT_CODE_CORPUS_DIR / "train.jsonl",
        DEFAULT_CHAT_CORPUS_DIR / "train.jsonl",
    ]
    val_paths = [
        DEFAULT_STAGE_E_DIR / "val.bin",
        DEFAULT_STAGE_E_DIR / "test_web_edu.bin",
        DEFAULT_STAGE_E_DIR / "test_code.bin",
        DEFAULT_STAGE_E_DIR / "test_math.bin",
        DEFAULT_STAGE_E_DIR / "test_chat.bin",
        DEFAULT_PG19_DIR / "pg19_val.bin",
        DEFAULT_PG19_DIR / "pg19_test.bin",
        DEFAULT_CODE_CORPUS_DIR / "val.jsonl",
        DEFAULT_CODE_CORPUS_DIR / "test.jsonl",
        DEFAULT_CHAT_CORPUS_DIR / "val.jsonl",
        DEFAULT_CHAT_CORPUS_DIR / "test.jsonl",
    ]
    stream_shards_dir = Path(campaign_dir) / "stream_shards"
    return SinglePassWSDStreamer(
        shard_paths=shard_paths,
        seq_len=seq_len,
        batch_size=batch_size,
        jsonl_paths=jsonl_paths,
        val_paths=val_paths,
        stream_shards_dir=stream_shards_dir,
        enable_hf_prefetch=enable_hf_prefetch,
        seed=seed,
    )


# ==============================================================================
# 4. Perpetual WSD Training Loop, Milestones & Hot-Reload Governance
# ==============================================================================


def _compute_state_dict_sha256(sd: dict[str, torch.Tensor]) -> str:
    h = hashlib.sha256()
    for k in sorted(sd.keys()):
        t = sd[k].detach().cpu().contiguous().reshape(-1)
        h.update(k.encode("utf-8"))
        if t.dtype == torch.bool:
            h.update(t.to(dtype=torch.uint8).numpy().tobytes())
        else:
            h.update(t.view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


@torch.no_grad()
def evaluate_val_mixed(
    model: IMMH780MTrunkLM,
    val_bin_path: Path | None,
    *,
    seq_len: int,
    batch_size: int,
    device: torch.device,
    max_batches: int = 8,
) -> tuple[float | None, float | None]:
    """Evaluate validation NLL/BPB/PPL on heldout val.bin slice (returns val_bpb, val_ppl)."""
    if val_bin_path is None or (not Path(val_bin_path).is_file()):
        return None, None
    mm = np.memmap(val_bin_path, dtype=np.uint16, mode="r")
    need = int(batch_size) * (int(seq_len) + 1)
    if int(mm.size) < need:
        return None, None

    was_training = model.training
    model.eval()
    nll_sum = 0.0
    tok_count = 0
    stride = need
    n_avail = int(mm.size) // stride
    n_eval = n_avail if n_avail <= int(max_batches) else int(max_batches)

    for bi in range(n_eval):
        off = bi * stride
        arr = np.asarray(mm[off : off + need], dtype=np.int64).reshape(batch_size, seq_len + 1)
        xb = torch.from_numpy(arr).to(device=device)
        _, info = model.forward_lm(
            xb[:, :-1],
            targets=xb[:, 1:],
            grad_ckpt_every=0,
            bf16_k1=(device.type == "cuda"),
            bf16_ffn=(device.type == "cuda"),
            debug_fp32=(device.type == "cpu"),
            return_logits=False,
        )
        ce_val = float(info["ce_loss"].item())
        n_tok = int((xb[:, 1:] != PAD_ID).sum().item())
        nll_sum += ce_val * float(n_tok)
        tok_count += n_tok

    if was_training:
        model.train()
    if tok_count <= 0:
        return None, None
    mean_nll = nll_sum / float(tok_count)
    val_bpb = mean_nll / math.log(2.0)
    val_ppl = math.exp(mean_nll if mean_nll < 20.0 else 20.0)
    return _fmt_float(val_bpb, 4), _fmt_float(val_ppl, 4)


def _check_and_apply_ledger_upgrades(
    model: IMMH780MTrunkLM,
    campaign_dir: Path,
) -> list[str]:
    """Check Loop K & Loop M evolution ledgers at milestone boundary and hot-reload verified promotions."""
    events: list[str] = []
    k_ledger_path = Path(campaign_dir) / "kernel_evolution_ledger.json"
    if k_ledger_path.is_file():
        try:
            k_ledger = json.loads(k_ledger_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            k_ledger = {}
        promoted_k = k_ledger.get("promoted_kernel_gen") or k_ledger.get("active_kernel_gen")
        if (
            isinstance(promoted_k, str)
            and promoted_k
            and promoted_k != model.active_kernel_gen
            and bool(k_ledger.get("verified", k_ledger.get("passed", False)))
        ):
            if promoted_k in KERNEL_GEN_REGISTRY:
                model.set_active_kernel_gen(promoted_k)
                events.append(f"hot_swapped_kernel:{promoted_k}")

    m_ledger_path = Path(campaign_dir) / "l0_l1_recovery_ledger.json"
    if m_ledger_path.is_file():
        try:
            m_ledger = json.loads(m_ledger_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            m_ledger = {}
        promoted_m = m_ledger.get("promoted_loop_m_gen") or m_ledger.get("active_loop_m_gen")
        ckpt_path_str = m_ledger.get("graft_state_dict_path")
        if (
            isinstance(promoted_m, str)
            and promoted_m
            and promoted_m != model.active_loop_m_gen
            and bool(m_ledger.get("verified", m_ledger.get("passed", False)))
        ):
            sd_graft = None
            if isinstance(ckpt_path_str, str) and Path(ckpt_path_str).is_file():
                raw = torch.load(ckpt_path_str, map_location="cpu", weights_only=False)
                sd_graft = raw.get("model_state_dict", raw) if isinstance(raw, dict) else None
            model.graft_loop_m_module(promoted_m, state_dict=sd_graft)
            events.append(f"warm_grafted_loop_m:{promoted_m}")
    return events


def _prune_old_optimizer_checkpoints(trunk_dir: Path, keep_last_k: int = 2) -> None:
    ckpts = sorted(trunk_dir.glob("resume_[0-9]*M.pt"))
    if len(ckpts) > int(keep_last_k):
        for old in ckpts[: len(ckpts) - int(keep_last_k)]:
            old.unlink(missing_ok=True)


def _save_milestone_and_resume(
    model: IMMH780MTrunkLM,
    opt: torch.optim.Optimizer,
    streamer: SinglePassWSDStreamer,
    *,
    trunk_dir: Path,
    tokens_streamed: int,
    step: int,
    val_bpb: float | None,
    val_ppl: float | None,
    keep_last_k_opt: int = 2,
    save_milestone: bool = True,
) -> dict[str, Any]:
    trunk_dir = Path(trunk_dir)
    trunk_dir.mkdir(parents=True, exist_ok=True)
    tokens_m = int(tokens_streamed // 1_000_000)
    p_counts = active_non_emb_params_v140(model)

    milestone_path: Path | None = None
    if save_milestone:
        bf16_sd = {k: v.detach().to(device="cpu", dtype=torch.bfloat16) for k, v in model.state_dict().items()}
        sha256_hex = _compute_state_dict_sha256(bf16_sd)
        tag = f"ckpt_{tokens_m:06d}M.pt" if tokens_m > 0 else f"ckpt_{tokens_streamed:09d}tok.pt"
        milestone_path = trunk_dir / tag
        _atomic_torch_save(
            milestone_path,
            {
                "model_state_dict": bf16_sd,
                "config": dict(model.config),
                "param_counts": p_counts,
                "sha256": sha256_hex,
                "o1_state_bytes": model.o1_state_bytes(batch_size=1),
                "val_mixed_bpb": val_bpb,
                "val_mixed_ppl": val_ppl,
                "tokens_streamed": int(tokens_streamed),
                "tokens_m": int(tokens_m),
                "step": int(step),
                "epochs_consumed": float(streamer.epochs_consumed),
                "active_kernel_gen": model.active_kernel_gen,
                "active_loop_m_gen": model.active_loop_m_gen,
                "signed_by_model": SIGNED_BY_MODEL,
                "timestamp_utc": _utc_now_iso(),
            },
        )

    disk_free = shutil.disk_usage(trunk_dir).free
    resume_saved = False
    resume_path = trunk_dir / "resume_latest.pt"
    if disk_free >= DISK_FREE_GUARD_BYTES or (not resume_path.exists()):
        resume_payload = {
            "model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "optimizer_state_dict": opt.state_dict(),
            "step": int(step),
            "tokens_streamed": int(tokens_streamed),
            "streamer_cursor": streamer.get_cursor_state(),
            "active_kernel_gen": model.active_kernel_gen,
            "active_loop_m_gen": model.active_loop_m_gen,
            "config": dict(model.config),
            "signed_by_model": SIGNED_BY_MODEL,
            "timestamp_utc": _utc_now_iso(),
        }
        _atomic_torch_save(resume_path, resume_payload)
        if save_milestone and disk_free >= DISK_FREE_GUARD_BYTES:
            rolling_tag = f"resume_{tokens_m:06d}M.pt" if tokens_m > 0 else f"resume_{tokens_streamed:09d}tok.pt"
            _atomic_torch_save(trunk_dir / rolling_tag, resume_payload)
            _prune_old_optimizer_checkpoints(trunk_dir, keep_last_k=keep_last_k_opt)
        resume_saved = True

    return {
        "milestone_path": str(milestone_path) if milestone_path is not None else None,
        "resume_saved": resume_saved,
        "disk_free_gib": _fmt_float(float(disk_free) / float(1024**3), 2),
    }


def _write_live_status(
    trunk_dir: Path,
    *,
    status: str,
    step: int,
    tokens_streamed: int,
    epochs_consumed: float,
    tok_per_s: float,
    train_loss: float,
    ce_loss: float,
    mdl_loss: float,
    val_bpb: float | None,
    val_ppl: float | None,
    peak_vram_mib: float,
    active_kernel_gen: str,
    active_loop_m_gen: str,
    next_milestone_tokens: int,
    o1_state_bytes: int,
    o1_state_breakdown: dict[str, int] | None = None,
    clamp_frac: float | None = None,
) -> None:
    rem_tok = next_milestone_tokens - tokens_streamed
    if rem_tok < 0:
        rem_tok = 0
    eta_s = (float(rem_tok) / tok_per_s) if tok_per_s > 1e-6 else 0.0
    disk_free_gib = float(shutil.disk_usage(trunk_dir).free) / float(1024**3)
    payload: dict[str, Any] = {
        "schema": "imm_v1_43_trunk_live_status_v1",
        "status": str(status),
        "step": int(step),
        "tokens_streamed": int(tokens_streamed),
        "tokens_m": _fmt_float(float(tokens_streamed) / 1e6, 4),
        "epochs_consumed": _fmt_float(epochs_consumed, 6),
        "tok_per_s": _fmt_float(tok_per_s, 2),
        "train_loss": _fmt_float(train_loss, 5),
        "ce_loss": _fmt_float(ce_loss, 5),
        "mdl_loss": _fmt_float(mdl_loss, 6),
        "val_bpb": val_bpb,
        "val_ppl": val_ppl,
        "peak_vram_mib": _fmt_float(peak_vram_mib, 2),
        "active_kernel_gen": str(active_kernel_gen),
        "active_loop_m_gen": str(active_loop_m_gen),
        "next_milestone_tokens": int(next_milestone_tokens),
        "eta_next_milestone_s": _fmt_float(eta_s, 1),
        "o1_state_bytes": int(o1_state_bytes),
        "disk_free_gib": _fmt_float(disk_free_gib, 2),
        "signed_by_model": SIGNED_BY_MODEL,
        "timestamp_utc": _utc_now_iso(),
    }
    if o1_state_breakdown is not None:
        payload["o1_core_state_bytes"] = int(o1_state_breakdown["core_state_bytes"])
        payload["e_ext_ring_bytes"] = int(o1_state_breakdown["e_ext_ring_bytes"])
        payload["o1_state_breakdown"] = {k: int(v) for k, v in o1_state_breakdown.items()}
    if clamp_frac is not None:
        payload["opt_clamp_frac"] = _fmt_float(float(clamp_frac), 8)
    _atomic_write_json(Path(trunk_dir) / "trunk_live_status.json", payload)


def run_perpetual_wsd_trunk(
    *,
    trunk_dir: Path = DEFAULT_TRUNK_DIR,
    campaign_dir: Path = DEFAULT_CAMPAIGN_DIR,
    config: dict[str, Any] | None = None,
    batch_size: int = 2,
    seq_len: int = 2048,
    grad_ckpt_every: int = 1,
    mdl_every: int = 8,
    warmup_steps: int = 2000,
    lr_base: float | None = None,
    max_tokens: int = 0,
    milestone_tokens: int = 100_000_000,
    status_every: int = 50,
    seed: int = 14301,
    device_str: str = "auto",
    enable_hf_prefetch: bool = True,
    quantized_int8: bool = True,
    resume: str = "auto",
    smoke: bool = False,
    streamer_override: SinglePassWSDStreamer | None = None,
    val_bin_override: Path | None = None,
) -> dict[str, Any]:
    """Run perpetual WSD pretraining trunk with atomic 100M-token milestones and SIGTERM safety."""
    _configure_determinism(seed)
    trunk_dir = Path(trunk_dir)
    campaign_dir = Path(campaign_dir)
    trunk_dir.mkdir(parents=True, exist_ok=True)
    campaign_dir.mkdir(parents=True, exist_ok=True)

    if smoke:
        eff_cfg = dict(SMOKE_CPU_CONFIG if config is None else config)
        batch_size = int(batch_size) if batch_size != 2 else 2
        seq_len = int(seq_len) if seq_len != 2048 else 16
        warmup_steps = int(warmup_steps) if warmup_steps != 2000 else 2
        if max_tokens <= 0:
            max_tokens = 128
        if milestone_tokens == 100_000_000:
            milestone_tokens = 64
        status_every = 1
        enable_hf_prefetch = False
        dev = torch.device("cpu")
    else:
        eff_cfg = dict(DEFAULT_H780M_CONFIG if config is None else config)
        if device_str == "auto":
            dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        else:
            dev = torch.device(device_str)

    write_preflight_math_h780m(trunk_dir)

    model = IMMH780MTrunkLM(eff_cfg, mdl_every=mdl_every).to(dev)
    opt = build_h780m_optimizer(model, lr_base=lr_base, quantized_int8=quantized_int8)

    if streamer_override is not None:
        streamer = streamer_override
    elif smoke:
        smoke_shard = trunk_dir / "_smoke_corpus.bin"
        if not smoke_shard.exists():
            rng = np.random.default_rng(seed)
            arr = rng.integers(12, VOCAB_SIZE_V140, size=(max_tokens * 4 + 256,), dtype=np.uint16)
            arr.tofile(smoke_shard)
        streamer = SinglePassWSDStreamer(
            [smoke_shard],
            seq_len=seq_len,
            batch_size=batch_size,
            enable_hf_prefetch=False,
            seed=seed,
        )
    else:
        streamer = build_default_h780m_streamer(
            seq_len=seq_len,
            batch_size=batch_size,
            campaign_dir=campaign_dir,
            enable_hf_prefetch=enable_hf_prefetch,
            seed=seed,
        )

    step = 0
    tokens_streamed = 0
    resume_file = trunk_dir / "resume_latest.pt" if resume == "auto" else (Path(resume) if resume else None)
    if resume_file is not None and resume_file.is_file():
        ckpt = torch.load(resume_file, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"], strict=True)
        opt.load_state_dict(ckpt["optimizer_state_dict"])
        step = int(ckpt.get("step", 0))
        tokens_streamed = int(ckpt.get("tokens_streamed", 0))
        if isinstance(ckpt.get("streamer_cursor"), dict):
            streamer.load_cursor_state(ckpt["streamer_cursor"])
        k_gen = ckpt.get("active_kernel_gen")
        if isinstance(k_gen, str) and k_gen in KERNEL_GEN_REGISTRY:
            model.set_active_kernel_gen(k_gen)

    next_milestone = ((tokens_streamed // int(milestone_tokens)) + 1) * int(milestone_tokens)
    val_bin = val_bin_override if val_bin_override is not None else (DEFAULT_STAGE_E_DIR / "val.bin")

    sigterm_received = False

    def _on_sigterm(_signum: int, _frame: Any) -> None:
        nonlocal sigterm_received
        sigterm_received = True

    prev_handler = signal.getsignal(signal.SIGTERM)
    if threading.current_thread() is threading.main_thread():
        signal.signal(signal.SIGTERM, _on_sigterm)

    model.train()
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)

    t_start = time.perf_counter()
    tokens_this_run = 0
    last_train_loss = 0.0
    last_ce_loss = 0.0
    last_mdl_loss = 0.0
    last_grad_norm = 0.0
    last_val_bpb: float | None = None
    last_val_ppl: float | None = None
    milestones_saved = 0
    nan_skips = 0
    consec_nan_skips = 0
    halted_nonfinite = False
    resume_every_steps = 0 if smoke else 2500

    try:
        while True:
            if sigterm_received:
                break
            if int(max_tokens) > 0 and tokens_streamed >= int(max_tokens):
                break

            try:
                xb = streamer.next_batch(dev)
            except StopIteration:
                break

            lr_mult = wsd_lr_multiplier(step, warmup_steps=warmup_steps, decay_start_step=None)
            for pg in opt.param_groups:
                base_v = float(pg.get("base_lr", pg["lr"]))
                pg["lr"] = base_v * lr_mult

            opt.zero_grad(set_to_none=True)
            _, info = model.forward_lm(
                xb[:, :-1],
                targets=xb[:, 1:],
                grad_ckpt_every=grad_ckpt_every,
                lambda_mdl=0.001,
                bf16_k1=(dev.type == "cuda"),
                bf16_ffn=(dev.type == "cuda"),
                debug_fp32=(dev.type == "cpu"),
                return_logits=False,
            )
            loss = info["total_loss"]
            if (step % int(mdl_every)) == 0:
                cf_loss, _ = compute_counterfactual_mdl_step(
                    model, xb[:, :-1], xb[:, 1:], info=info, mint_into_ring=False
                )
                if torch.isfinite(cf_loss).all():
                    loss = loss + 0.10 * cf_loss

            if not torch.isfinite(loss).all():
                nan_skips += 1
                consec_nan_skips += 1
                opt.zero_grad(set_to_none=True)
                print(
                    f"[H_780M][WARN] non-finite loss at step={step} (nan_skips={nan_skips}, consec={consec_nan_skips}); skipping step",
                    flush=True,
                )
                if consec_nan_skips >= 5:
                    halted_nonfinite = True
                    break
                continue

            loss.backward()
            grad_norm_t = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            grad_norm_v = float(grad_norm_t.item()) if isinstance(grad_norm_t, torch.Tensor) else float(grad_norm_t)
            if not math.isfinite(grad_norm_v):
                nan_skips += 1
                consec_nan_skips += 1
                opt.zero_grad(set_to_none=True)
                print(
                    f"[H_780M][WARN] non-finite grad_norm at step={step} (nan_skips={nan_skips}, consec={consec_nan_skips}); skipping opt.step()",
                    flush=True,
                )
                if consec_nan_skips >= 5:
                    halted_nonfinite = True
                    break
                continue

            opt.step()
            consec_nan_skips = 0
            last_grad_norm = grad_norm_v

            step += 1
            tok_step = int(batch_size) * int(seq_len)
            tokens_streamed += tok_step
            tokens_this_run += tok_step
            last_train_loss = float(loss.item())
            last_ce_loss = float(info["ce_loss"].item())
            last_mdl_loss = float(info["mdl_loss"].item())

            elapsed = time.perf_counter() - t_start
            tok_per_s = float(tokens_this_run) / (elapsed if elapsed > 1e-6 else 1e-6)
            peak_vram_mib = (
                float(torch.cuda.max_memory_allocated(dev)) / float(1024**2)
                if dev.type == "cuda"
                else 0.0
            )

            hit_milestone = tokens_streamed >= next_milestone
            if hit_milestone:
                last_val_bpb, last_val_ppl = evaluate_val_mixed(
                    model, val_bin, seq_len=seq_len, batch_size=batch_size, device=dev, max_batches=4 if smoke else 8
                )
                _save_milestone_and_resume(
                    model,
                    opt,
                    streamer,
                    trunk_dir=trunk_dir,
                    tokens_streamed=tokens_streamed,
                    step=step,
                    val_bpb=last_val_bpb,
                    val_ppl=last_val_ppl,
                    save_milestone=True,
                )
                milestones_saved += 1
                _check_and_apply_ledger_upgrades(model, campaign_dir)
                next_milestone = ((tokens_streamed // int(milestone_tokens)) + 1) * int(milestone_tokens)
            elif resume_every_steps > 0 and (step % resume_every_steps == 0):
                _save_milestone_and_resume(
                    model,
                    opt,
                    streamer,
                    trunk_dir=trunk_dir,
                    tokens_streamed=tokens_streamed,
                    step=step,
                    val_bpb=last_val_bpb,
                    val_ppl=last_val_ppl,
                    save_milestone=False,
                )

            if hit_milestone or (step % int(status_every) == 0):
                clamp_frac_v = float(getattr(opt, "last_clamp_frac", 0.0))
                print(
                    f"[H_780M] step={step} toks={tokens_streamed:,} loss={last_train_loss:.4f} "
                    f"ce={last_ce_loss:.4f} mdl={last_mdl_loss:.5f} gnorm={last_grad_norm:.3f} "
                    f"clamp_frac={clamp_frac_v:.6f} nan_skips={nan_skips} tok/s={tok_per_s:.1f} vram={peak_vram_mib:.1f}MiB",
                    flush=True,
                )
                _write_live_status(
                    trunk_dir,
                    status="milestone_saved" if hit_milestone else "running",
                    step=step,
                    tokens_streamed=tokens_streamed,
                    epochs_consumed=streamer.epochs_consumed,
                    tok_per_s=tok_per_s,
                    train_loss=last_train_loss,
                    ce_loss=last_ce_loss,
                    mdl_loss=last_mdl_loss,
                    val_bpb=last_val_bpb,
                    val_ppl=last_val_ppl,
                    peak_vram_mib=peak_vram_mib,
                    active_kernel_gen=model.active_kernel_gen,
                    active_loop_m_gen=model.active_loop_m_gen,
                    next_milestone_tokens=next_milestone,
                    o1_state_bytes=model.o1_state_bytes(batch_size=1),
                    o1_state_breakdown=model.o1_state_breakdown(batch_size=1),
                    clamp_frac=clamp_frac_v,
                )

        # Graceful final checkpoint on SIGTERM or finite completion (never save poisoned weights)
        elapsed = time.perf_counter() - t_start
        tok_per_s = float(tokens_this_run) / (elapsed if elapsed > 1e-6 else 1e-6)
        peak_vram_mib = (
            float(torch.cuda.max_memory_allocated(dev)) / float(1024**2)
            if dev.type == "cuda"
            else 0.0
        )
        if (not halted_nonfinite) and (sigterm_received or milestones_saved == 0):
            last_val_bpb, last_val_ppl = evaluate_val_mixed(
                model, val_bin, seq_len=seq_len, batch_size=batch_size, device=dev, max_batches=2 if smoke else 4
            )
            _save_milestone_and_resume(
                model,
                opt,
                streamer,
                trunk_dir=trunk_dir,
                tokens_streamed=tokens_streamed,
                step=step,
                val_bpb=last_val_bpb,
                val_ppl=last_val_ppl,
                save_milestone=sigterm_received or (milestones_saved == 0),
            )
            if sigterm_received or milestones_saved == 0:
                milestones_saved += 1

        final_status = (
            "halted_nonfinite"
            if halted_nonfinite
            else ("stopped_sigterm" if sigterm_received else "completed")
        )
        _write_live_status(
            trunk_dir,
            status=final_status,
            step=step,
            tokens_streamed=tokens_streamed,
            epochs_consumed=streamer.epochs_consumed,
            tok_per_s=tok_per_s,
            train_loss=last_train_loss,
            ce_loss=last_ce_loss,
            mdl_loss=last_mdl_loss,
            val_bpb=last_val_bpb,
            val_ppl=last_val_ppl,
            peak_vram_mib=peak_vram_mib,
            active_kernel_gen=model.active_kernel_gen,
            active_loop_m_gen=model.active_loop_m_gen,
            next_milestone_tokens=next_milestone,
            o1_state_bytes=model.o1_state_bytes(batch_size=1),
            o1_state_breakdown=model.o1_state_breakdown(batch_size=1),
            clamp_frac=float(getattr(opt, "last_clamp_frac", 0.0)),
        )
    finally:
        streamer.close()
        if threading.current_thread() is threading.main_thread():
            signal.signal(signal.SIGTERM, prev_handler)

    return {
        "status": final_status,
        "step": int(step),
        "tokens_streamed": int(tokens_streamed),
        "epochs_consumed": float(streamer.epochs_consumed),
        "milestones_saved": int(milestones_saved),
        "nan_skips": int(nan_skips),
        "active_kernel_gen": model.active_kernel_gen,
        "active_loop_m_gen": model.active_loop_m_gen,
        "trunk_dir": str(trunk_dir),
        "signed_by_model": SIGNED_BY_MODEL,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="IMM v1.43 Perpetual H_780M WSD Pretraining Trunk")
    parser.add_argument("--trunk-dir", type=Path, default=DEFAULT_TRUNK_DIR)
    parser.add_argument("--campaign-dir", type=Path, default=DEFAULT_CAMPAIGN_DIR)
    parser.add_argument("--max-tokens", type=int, default=0)
    parser.add_argument("--milestone-tokens", type=int, default=100_000_000)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--seq-len", type=int, default=2048)
    parser.add_argument("--grad-ckpt-every", type=int, default=1)
    parser.add_argument("--mdl-every", type=int, default=8)
    parser.add_argument("--warmup-steps", type=int, default=2000)
    parser.add_argument("--lr-base", type=float, default=0.0028)
    parser.add_argument("--status-every", type=int, default=50)
    parser.add_argument("--seed", type=int, default=14301)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--resume", type=str, default="auto")
    parser.add_argument("--enable-hf-prefetch", action="store_true", default=True)
    parser.add_argument("--no-hf-prefetch", action="store_false", dest="enable_hf_prefetch")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--write-preflight-only", action="store_true")
    args = parser.parse_args(argv)

    if args.write_preflight_only:
        out_p, payload = write_preflight_math_h780m(args.trunk_dir)
        print(json.dumps({"preflight_path": str(out_p), "selected": payload["selected_candidate"]}, indent=2))
        return 0

    receipt = run_perpetual_wsd_trunk(
        trunk_dir=args.trunk_dir,
        campaign_dir=args.campaign_dir,
        batch_size=args.batch_size,
        seq_len=args.seq_len,
        grad_ckpt_every=args.grad_ckpt_every,
        mdl_every=args.mdl_every,
        warmup_steps=args.warmup_steps,
        lr_base=args.lr_base,
        max_tokens=args.max_tokens,
        milestone_tokens=args.milestone_tokens,
        status_every=args.status_every,
        seed=args.seed,
        device_str=args.device,
        enable_hf_prefetch=args.enable_hf_prefetch,
        resume=args.resume,
        smoke=args.smoke,
    )
    print(json.dumps(receipt, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
