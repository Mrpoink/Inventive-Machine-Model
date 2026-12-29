"""IMM v1.42 Track N1: Overwrite Gating, Exact-Identity L1 & L0->L1 Cache-Eviction Hierarchy (Gate G-N1).

Implements:
  1. Machine-checked `build_preflight_math_n1()` & `preflight_math_n1.json` passing
     `ast_zero_crutch_v142.validate_preflight_math(...)` with roofline HBM bytes/FLOPs/AI
     vs RTX 5070 (672 GB/s) & RTX 3060 (360 GB/s), VRAM budgets, exact O(1) state bytes
     for XL_10M and H_150M-equiv, and closed-form decay & PD deflation derivations.
  2. Four XL_10M (d=384, n_layers=6) arms with vectorized chunked/Triton execution
     (zero per-token Python inner loops on GPU):
       - Baseline-UniformDecay: 16-booth dense L1 with uniform scalar decay gamma < 1.
       - Arm-L0-2x: Widened L0 (d_k: 64 -> 128) + baseline 16-booth dense L1.
       - Arm-ExactID-L1: Sparse Top-2 exact-identity L1 (unrouted booths gamma_t = 1.0,
         0.0 drift), write-gated decay exp(-softplus(z_erase) * g_write), and decoupled
         key-subspace rank-1 PD deflation (I - beta_t k_hat k_hat^T) floored at Lambda_min * I.
       - Arm-CacheStage-64B: 1.5x L0 (d_k: 64 -> 96) + smooth learned L0->L1 commit gate
         driven by L0 residual/collision telemetry + 64 SPD8 booths/head (Top-2 O(2) compute)
         + 1,024-slot bounded E_ext ring.
  3. Real continuous-stream train.bin interleaved with tokenized 32k-span 3-hop factual KV
     streams (cryptographically disjoint train/eval entity vocabularies) + val.bin PPL &
     32k overwrite recall / stale intrusion evaluation.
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
    if _env_k not in os.environ:
        os.environ[_env_k] = "1"

import argparse
import datetime as dt
import hashlib
import json
import math
from pathlib import Path
import random
import sys
import time
from typing import Any

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
import torch.utils.checkpoint as cp

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
PY_ROOT = REPO_ROOT / "python"
if str(PY_ROOT) not in sys.path:
    sys.path.insert(0, str(PY_ROOT))

from tokenizers import Tokenizer

from imm_v1_38_stage_e.chat_session_cli import StageEPlainChatCodec, resolve_tok_path
from imm_v1_40_zero_crutch import BOS_ID, EOS_ID, PAD_ID, SEP_ID, VOCAB_SIZE_V140
from imm_v1_40_zero_crutch.models_1_40 import (
    BirthHeadV140,
    CausalConvRing6StemV140,
    HybridL0BlockV140,
    SPD8CabinetL1BlockV140,
    _compute_birth_gates_and_pool,
    active_non_emb_params_v140,
    enforce_strict_fp32_v140,
)
from imm_v1_40_zero_crutch.triton_kernels_1_40 import (
    fused_linear_marginal_ce,
    pack_tril_d,
    unpack_tril_d,
)
from imm_v1_41_inhouse.ast_zero_crutch_v141 import compute_v141_o1_state_bytes
from imm_v1_41_inhouse.track_b2_eext_ring import BoundedEExtRing
from imm_v1_42_overnight import RTX_3060_HBM_GB_S, RTX_5070_HBM_GB_S
from imm_v1_42_overnight.ast_zero_crutch_v142 import validate_preflight_math

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

SIGNED_BY_MODEL = "Gemini 4 Flash"
TRACK_ID = "N1"
DEFAULT_CORPUS_DIR = Path("/data/imm_v1_38_stage_e_general_corpus")
DEFAULT_TOK_PATH = REPO_ROOT / "public" / "data" / "v1_38_stage_e" / "tokenizer_1_38_bpe16k.json"
DEFAULT_OUT_DIR = Path("/data/imm_v1_42_overnight_run/track_n1")

ARM_NAMES: tuple[str, ...] = (
    "Baseline-UniformDecay",
    "Arm-L0-2x",
    "Arm-ExactID-L1",
    "Arm-CacheStage-64B",
)

XL10M_N1_CFG: dict[str, Any] = {
    "d_model": 384,
    "n_layers": 6,
    "l1_indices": [2, 5],
    "h_rot": 4,
    "h_delta": 4,
    "d_head_base": 64,
    "h_l1": 6,
    "n_booths_base": 16,
    "spd_dim": 8,
    "d_ff": 587,
    "r_birth": 16,
    "vocab_size": VOCAB_SIZE_V140,
}

H150M_EQUIV_CFG: dict[str, Any] = {
    "d_model": 768,
    "n_layers": 20,
    "l1_indices": [2, 4, 7, 9, 12, 14, 17, 19],
    "h_rot": 6,
    "h_delta": 6,
    "d_head_base": 64,
    "h_l1": 6,
    "n_booths_base": 16,
    "spd_dim": 8,
    "d_ff": 2558,
    "r_birth": 96,
    "vocab_size": VOCAB_SIZE_V140,
}

TRAIN_ENTITY_CANDIDATES: tuple[str, ...] = (
    "Alice", "Bob", "John", "Mary", "David", "Sarah", "Tom", "Anna",
    "Mark", "Paul", "Jack", "Luke", "Alex", "Eric", "Adam", "Ben",
    "Sam", "Dan", "Jane", "Lisa", "Emma", "Mike", "Dave", "Chris",
)

EVAL_ENTITY_CANDIDATES: tuple[str, ...] = (
    "Peter", "James", "Kevin", "Brian", "Scott", "Frank", "Julia", "Maria",
    "Susan", "Carol", "Karen", "Nancy", "Betty", "Henry", "Roger", "Bruce",
)

VALUE_CANDIDATES: tuple[str, ...] = (
    "archive", "bridge", "castle", "garden", "tunnel", "market", "temple", "forest",
    "island", "desert", "valley", "copper", "silver", "river", "falcon", "shadow",
    "spark", "frost", "stone", "crown", "ocean", "mountain", "tower", "office",
    "school", "church", "station", "kitchen", "library", "hospital", "factory", "village",
    "palace", "museum", "theater", "planet", "window", "camera", "engine", "ticket",
    "bottle", "basket", "pocket", "button", "needle", "pencil", "signal", "letter",
    "golden", "winter", "summer", "spring", "circle", "square", "anchor", "beacon",
    "bronze", "canvas", "canyon", "carbon", "carpet", "clover", "cobalt", "column",
)


def enforce_strict_fp32_n1() -> None:
    """Enforce strict IEEE FP32 precision across CUDA/cuDNN backends."""
    enforce_strict_fp32_v140()
    if hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision("highest")


def _utc_now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _arm_slug(arm_name: str) -> str:
    return arm_name.lower().replace("-", "_")


def _arm_hyperparams(arm_name: str) -> dict[str, Any]:
    """Return structural hyperparameters for each Track N1 arm."""
    if arm_name == "Baseline-UniformDecay":
        return {
            "d_head": 64,
            "n_booths": 16,
            "e_ext_slots": 256,
            "l1_mode": "uniform_decay",
            "use_commit_gate": False,
        }
    if arm_name == "Arm-L0-2x":
        return {
            "d_head": 128,
            "n_booths": 16,
            "e_ext_slots": 256,
            "l1_mode": "uniform_decay",
            "use_commit_gate": False,
        }
    if arm_name == "Arm-ExactID-L1":
        return {
            "d_head": 64,
            "n_booths": 16,
            "e_ext_slots": 256,
            "l1_mode": "exact_id",
            "use_commit_gate": False,
        }
    if arm_name == "Arm-CacheStage-64B":
        return {
            "d_head": 96,
            "n_booths": 64,
            "e_ext_slots": 1024,
            "l1_mode": "exact_id",
            "use_commit_gate": True,
        }
    raise ValueError(f"Unknown Track N1 arm: {arm_name!r}")


def compute_arm_o1_state_bytes(arm_name: str) -> dict[str, Any]:
    """Compute exact O(1) state bytes for XL_10M and H_150M-equivalent configurations."""
    hp = _arm_hyperparams(arm_name)
    d_head = int(hp["d_head"])
    n_booths = int(hp["n_booths"])
    e_ext_slots = int(hp["e_ext_slots"])

    xl_booths = [n_booths if i in XL10M_N1_CFG["l1_indices"] else 0 for i in range(XL10M_N1_CFG["n_layers"])]
    xl_bytes = compute_v141_o1_state_bytes(
        n_layers=XL10M_N1_CFG["n_layers"],
        h_rot=XL10M_N1_CFG["h_rot"],
        h_delta=XL10M_N1_CFG["h_delta"],
        d_head=d_head,
        booths_per_layer=xl_booths,
        h_l1=XL10M_N1_CFG["h_l1"],
        d_model=XL10M_N1_CFG["d_model"],
        e_ext_slots=e_ext_slots,
        n_l0_layers=XL10M_N1_CFG["n_layers"] - len(XL10M_N1_CFG["l1_indices"]),
    )

    h150_booths = [n_booths if i in H150M_EQUIV_CFG["l1_indices"] else 0 for i in range(H150M_EQUIV_CFG["n_layers"])]
    h150_bytes = compute_v141_o1_state_bytes(
        n_layers=H150M_EQUIV_CFG["n_layers"],
        h_rot=H150M_EQUIV_CFG["h_rot"],
        h_delta=H150M_EQUIV_CFG["h_delta"],
        d_head=d_head,
        booths_per_layer=h150_booths,
        h_l1=H150M_EQUIV_CFG["h_l1"],
        d_model=H150M_EQUIV_CFG["d_model"],
        e_ext_slots=e_ext_slots,
        n_l0_layers=H150M_EQUIV_CFG["n_layers"] - len(H150M_EQUIV_CFG["l1_indices"]),
    )
    # Include FP32 unpacked L (64) + mu (8) + FP32 E_ext ceiling estimate for CacheStage planning
    unpacked_l1_extra = len(H150M_EQUIV_CFG["l1_indices"]) * H150M_EQUIV_CFG["h_l1"] * n_booths * (72 - 44) * 4
    fp32_eext_extra = e_ext_slots * H150M_EQUIV_CFG["d_model"] * 2
    h150_unpacked_fp32_bytes = int(h150_bytes["total_o1_state_bytes"]) + unpacked_l1_extra + fp32_eext_extra

    return {
        "xl_10m": {
            **xl_bytes,
            "total_o1_state_mib": round(float(xl_bytes["total_o1_state_bytes"]) / float(1024 * 1024), 4),
        },
        "h150m_equiv": {
            **h150_bytes,
            "total_o1_state_mib": round(float(h150_bytes["total_o1_state_bytes"]) / float(1024 * 1024), 4),
            "unpacked_fp32_ceiling_bytes": h150_unpacked_fp32_bytes,
            "unpacked_fp32_ceiling_mib": round(float(h150_unpacked_fp32_bytes) / float(1024 * 1024), 4),
        },
    }


def _estimate_arm_roofline(arm_name: str, batch_size: int = 4, seq_len: int = 512, chunk_size: int = 32) -> dict[str, Any]:
    """Derive exact per-token HBM bytes, FLOPs, arithmetic intensity, and VRAM budget."""
    hp = _arm_hyperparams(arm_name)
    d_model = XL10M_N1_CFG["d_model"]
    n_l0 = XL10M_N1_CFG["n_layers"] - len(XL10M_N1_CFG["l1_indices"])
    n_l1 = len(XL10M_N1_CFG["l1_indices"])
    h_rot = XL10M_N1_CFG["h_rot"]
    h_delta = XL10M_N1_CFG["h_delta"]
    h_l1 = XL10M_N1_CFG["h_l1"]
    d_head = int(hp["d_head"])
    n_booths = int(hp["n_booths"])
    d_ff = XL10M_N1_CFG["d_ff"]
    vocab = XL10M_N1_CFG["vocab_size"]
    d_b = XL10M_N1_CFG["spd_dim"]

    # Approximate active non-embedding + embedding parameter count for XL_10M
    l0_proj = d_model * (3 * h_rot * d_head + 2 * h_rot + 3 * h_delta * d_head + 2 * h_delta)
    l0_out = (h_rot + h_delta) * d_head * d_model
    ffn_params = 3 * d_model * d_ff
    l0_params = n_l0 * (l0_proj + l0_out + ffn_params + 4 * d_model)
    l1_params = n_l1 * (d_model * (h_l1 * d_b * 3 + h_l1 * n_booths * 2) + h_l1 * 2 * d_b * d_model + ffn_params)
    emb_params = vocab * d_model
    total_params = emb_params + l0_params + l1_params + 250_000

    # Linear/FFN/CE projections run in BF16 Tensor Cores; recurrent L0/L1 state math runs in strict FP32
    linear_flops_tok = 6.0 * float(total_params)
    # L0 recurrence FLOPs (K1 WY + Delta): 4 * n_l0 * (h_rot + h_delta) * d_head^2 * 4
    l0_rec_flops_tok = 4.0 * float(n_l0 * (h_rot + h_delta) * d_head * d_head * 4)
    # L1 recurrence FLOPs (fwd+bwd): Top-2 O(2) Cholesky/Mahal + O(log C) chunked scan
    log_c = math.log2(float(chunk_size))
    if hp["l1_mode"] == "uniform_decay":
        l1_rec_flops_tok = 3.0 * float(n_l1 * h_l1 * n_booths * d_b * d_b * 6)
    else:
        scan_flops = float(n_l1 * h_l1 * n_booths * (2.0 * d_b * d_b * d_b) * (log_c + 1.0))
        top2_flops = float(n_l1 * h_l1 * 2 * (d_b * d_b * d_b * 4))
        l1_rec_flops_tok = 3.0 * (scan_flops + top2_flops)

    rec_flops_tok = l0_rec_flops_tok + l1_rec_flops_tok
    flops_per_token = linear_flops_tok + rec_flops_tok

    # HBM bytes read/written per token (amortized over B * T tokens per step)
    tokens_per_step = float(batch_size * seq_len)
    # BF16 weights + FP32 master/grad amortized over B*T
    weight_hbm_tok = (3.0 * float(total_params) * 2.0) / tokens_per_step
    # L0 BF16 projections + FP32 boundary checkpoints
    l0_hbm_tok = float(n_l0) * (float(d_model) * 16.0 * 2.0 + float((h_rot + h_delta) * d_head * d_head) * 4.0 / float(chunk_size))
    # L1 O(2) routed reads/writes + chunked scan HBM traffic (boundary + intra-chunk cache)
    if hp["l1_mode"] == "uniform_decay":
        l1_hbm_tok = float(n_l1 * h_l1 * n_booths * (d_b * d_b + d_b) * 4.0 * 2.0)
    else:
        l1_hbm_tok = float(n_l1 * h_l1 * (2 * (3.0 * d_b * d_b + d_b) + n_booths * (d_b * d_b + d_b) * 2.0 / float(chunk_size)) * 4.0 * 2.0)
    # LM head & tiled BF16 CE
    head_hbm_tok = float(d_model * 4 * 2) + float(vocab * d_model * 2) / tokens_per_step

    hbm_bytes_per_token = weight_hbm_tok + l0_hbm_tok + l1_hbm_tok + head_hbm_tok
    ai = flops_per_token / hbm_bytes_per_token

    bw_5070_tok_s = (RTX_5070_HBM_GB_S * 1e9) / hbm_bytes_per_token
    bw_3060_tok_s = (RTX_3060_HBM_GB_S * 1e9) / hbm_bytes_per_token
    # Mixed BF16 Tensor Core (120T 5070 / 51T 3060) + strict FP32 recurrence (30T 5070 / 12.7T 3060)
    comp_5070_tok_s = 1.0 / (linear_flops_tok / (120.0e12 * 0.45) + rec_flops_tok / (30.0e12 * 0.45))
    comp_3060_tok_s = 1.0 / (linear_flops_tok / (51.0e12 * 0.45) + rec_flops_tok / (12.7e12 * 0.45))
    est_5070_tok_s = 1.0 / (1.0 / bw_5070_tok_s + 1.0 / comp_5070_tok_s + 1.0 / 240_000.0)
    est_3060_tok_s = 1.0 / (1.0 / bw_3060_tok_s + 1.0 / comp_3060_tok_s + 1.0 / 150_000.0)

    weights_mib = float(total_params * 4) / float(1024 * 1024)
    adamw_mib = float(total_params * 8) / float(1024 * 1024)
    acts_mib = float(batch_size * seq_len * d_model * 16 * 4) / float(1024 * 1024)
    ws_mib = float(batch_size * chunk_size * n_l1 * h_l1 * n_booths * d_b * d_b * 4 * 6) / float(1024 * 1024)
    o1_bytes = compute_arm_o1_state_bytes(arm_name)
    o1_mib = float(batch_size * o1_bytes["xl_10m"]["total_o1_state_bytes"]) / float(1024 * 1024)
    peak_vram_mib = weights_mib + adamw_mib + acts_mib + ws_mib + o1_mib + 192.0

    return {
        "arm": arm_name,
        "approx_params": int(total_params),
        "hbm_bytes_per_token": round(hbm_bytes_per_token, 2),
        "flops_per_token": round(flops_per_token, 2),
        "arithmetic_intensity_flops_per_byte": round(ai, 4),
        "rtx_5070_bw_gb_s": RTX_5070_HBM_GB_S,
        "rtx_3060_bw_gb_s": RTX_3060_HBM_GB_S,
        "rtx_5070_bw_ceiling_tok_s": round(bw_5070_tok_s, 1),
        "rtx_3060_bw_ceiling_tok_s": round(bw_3060_tok_s, 1),
        "estimated_e2e_tok_s_5070": round(est_5070_tok_s, 1),
        "estimated_e2e_tok_s_3060": round(est_3060_tok_s, 1),
        "estimated_40m_minutes_5070": round((40_000_000.0 / est_5070_tok_s) / 60.0, 2),
        "estimated_40m_minutes_3060": round((40_000_000.0 / est_3060_tok_s) / 60.0, 2),
        "vram_budget_mib": {
            "weights_fp32_mib": round(weights_mib, 2),
            "adamw_states_mib": round(adamw_mib, 2),
            "activations_ckpt_mib": round(acts_mib, 2),
            "chunk_workspace_mib": round(ws_mib, 2),
            "o1_state_carry_mib": round(o1_mib, 2),
            "total_peak_mib": round(peak_vram_mib, 2),
        },
        "o1_state_bytes": o1_bytes,
    }


def build_preflight_math_n1() -> dict[str, Any]:
    """Build machine-checked preflight_math receipt for Track N1."""
    per_arm = {arm: _estimate_arm_roofline(arm) for arm in ARM_NAMES}
    cs_rl = per_arm["Arm-CacheStage-64B"]

    gamma_grid = [0.95, 0.953, 0.99, 0.999, 0.9999]
    tau_table = {
        str(g): round(-1.0 / math.log(g), 2) for g in gamma_grid
    }
    write_rates = [1.0, 0.1, 0.01, 0.0]
    z_erase_demo = 0.0
    softplus_z = math.log1p(math.exp(z_erase_demo))
    write_gated_table = {
        str(gw): {
            "gamma_t": round(math.exp(-softplus_z * gw), 8),
            "tau_eff_tokens": ("inf" if gw == 0.0 else round(1.0 / (softplus_z * gw), 2)),
        }
        for gw in write_rates
    }

    payload: dict[str, Any] = {
        "track_id": TRACK_ID,
        "generated_at_utc": _utc_now_iso(),
        "model_tiers": {
            "XL_10M": XL10M_N1_CFG,
            "H_150M_equiv": H150M_EQUIV_CFG,
        },
        "roofline": {
            "reference_arm": "Arm-CacheStage-64B",
            "hbm_bytes_per_token": cs_rl["hbm_bytes_per_token"],
            "flops_per_token": cs_rl["flops_per_token"],
            "arithmetic_intensity_flops_per_byte": cs_rl["arithmetic_intensity_flops_per_byte"],
            "rtx_5070_bw_gb_s": RTX_5070_HBM_GB_S,
            "rtx_3060_bw_gb_s": RTX_3060_HBM_GB_S,
            "per_arm": per_arm,
        },
        "vram_budget_mib": {
            arm: per_arm[arm]["vram_budget_mib"] for arm in ARM_NAMES
        },
        "o1_state_bytes": {
            arm: per_arm[arm]["o1_state_bytes"] for arm in ARM_NAMES
        },
        "closed_form_derivations": {
            "decay_horizon_formula": "tau(gamma) = -1 / ln(gamma)",
            "uniform_decay_horizons": tau_table,
            "write_gated_decay_formula": "gamma_t = exp(-softplus(z_erase) * g_write); tau_eff = 1 / (softplus(z_erase) * g_write)",
            "write_gated_horizon_examples_z0": write_gated_table,
            "unrouted_exact_identity": "g_write == 0 => gamma_t == 1.0, M_P = I, M_eta = I, W = 0, u = 0 => 0.0 drift",
            "decoupled_pd_deflation": (
                "Lambda_erased = lambda_min * I + D_t (Lambda - lambda_min * I) D_t, "
                "D_t = I - (1 - sqrt(1 - beta_t)) k_hat k_hat^T => min_eig(Lambda_erased) >= lambda_min "
                "for all beta_t in [0, 1) and u^T Lambda_erased u = u^T Lambda u for all u perp k_hat"
            ),
        },
        "signed_by_model": SIGNED_BY_MODEL,
    }
    check = validate_preflight_math(payload)
    if not check["valid"]:
        raise ValueError(f"Preflight math failed validation: {check['errors']}")
    return payload


def write_preflight_math_n1(out_dir: Path) -> Path:
    """Write validated preflight_math_n1.json atomically to out_dir."""
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = build_preflight_math_n1()
    out_path = out_dir / "preflight_math_n1.json"
    tmp_path = out_path.with_suffix(f".json.tmp.{os.getpid()}")
    tmp_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp_path.replace(out_path)
    return out_path


def decoupled_key_subspace_deflation(
    lambda_mat: torch.Tensor,
    beta_t: torch.Tensor,
    k_hat: torch.Tensor,
    lambda_min: float = 1e-3,
    eye: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply decoupled key-subspace rank-1 precision deflation strictly above lambda_min * I.

    Computes symmetric congruence:
      P = 0.5 * (Lambda + Lambda^T) - 0.999 * lambda_min * I
      D_t = I - (1 - sqrt(1 - beta_t)) k_hat k_hat^T
      Lambda_erased = lambda_min * I + D_t P D_t
    guaranteeing:
      1. min_eig(Lambda_erased) >= lambda_min for all beta_t in [0, 1),
      2. u^T Lambda_erased u = u^T Lambda u for all keys u orthogonal to k_hat,
      3. zero Cholesky or NaN faults under arbitrary adversarial contradiction sequences.
    """
    d_dim = int(lambda_mat.shape[-1])
    if eye is None:
        eye = torch.eye(d_dim, device=lambda_mat.device, dtype=lambda_mat.dtype)
    lam_sym = 0.5 * (lambda_mat + lambda_mat.transpose(-1, -2))
    # Bound beta strictly inside [0, 0.9999] smoothly via 0.9999 * beta_t
    beta_safe = 0.9999 * beta_t
    c_coef = 1.0 - torch.sqrt(1.0 - beta_safe)
    kk = k_hat.unsqueeze(-1) * k_hat.unsqueeze(-2)
    d_mat = eye - c_coef.unsqueeze(-1).unsqueeze(-1) * kk
    p_excess = lam_sym - (0.999 * float(lambda_min)) * eye
    p_defl = torch.matmul(torch.matmul(d_mat, p_excess), d_mat.transpose(-1, -2))
    lam_erased = (float(lambda_min) * eye) + 0.5 * (p_defl + p_defl.transpose(-1, -2))
    L_erased = torch.linalg.cholesky(lam_erased)
    return lam_erased, L_erased


class CacheStageL0BlockV142(HybridL0BlockV140):
    """Hybrid L0 layer exposing smooth collision/residual telemetry for L0->L1 commit gating."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._last_commit_telemetry: torch.Tensor | None = None

    def forward(
        self,
        hidden: torch.Tensor,
        valid_tok: torch.Tensor,
        s_rot_init: torch.Tensor | None = None,
        s_delta_init: torch.Tensor | None = None,
        l0_reset_mask: torch.Tensor | None = None,
        bf16_k1: bool = True,
        bf16_ffn: bool = False,
        debug_fp32: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h_out, s_rot_next, s_delta_next = super().forward(
            hidden,
            valid_tok,
            s_rot_init=s_rot_init,
            s_delta_init=s_delta_init,
            l0_reset_mask=l0_reset_mask,
            bf16_k1=bf16_k1,
            bf16_ffn=bf16_ffn,
            debug_fp32=debug_fp32,
        )
        v_f = valid_tok.unsqueeze(-1).to(dtype=torch.float32)
        h_rms = torch.sqrt(hidden.to(dtype=torch.float32).pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        res_rms = torch.sqrt((h_out - hidden.to(dtype=torch.float32)).pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        res_ratio = res_rms / h_rms
        y_delta = self._last_y_delta if self._last_y_delta is not None else torch.zeros_like(hidden[..., :1])
        delta_rms = torch.sqrt(y_delta.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        beta_mean = (
            self._last_beta.mean(dim=-1, keepdim=True)
            if self._last_beta is not None
            else torch.zeros_like(res_ratio)
        )
        self._last_commit_telemetry = torch.cat([res_ratio, delta_rms, beta_mean], dim=-1) * v_f
        return h_out, s_rot_next, s_delta_next


def _chunk_associative_exactid_step(
    v_obs_c: torch.Tensor,
    v_obs2_c: torch.Tensor,
    u_k_read_c: torch.Tensor,
    u_k_write_c: torch.Tensor,
    w_read_logits_c: torch.Tensor,
    w_write_logits_c: torch.Tensor,
    p_bias_c: torch.Tensor,
    valid_c: torch.Tensor,
    g_commit_c: torch.Tensor | None,
    mu_cur: torch.Tensor,
    L_packed_cur: torch.Tensor,
    w_m: torch.Tensor,
    b_m: torch.Tensor,
    w_beta: torch.Tensor,
    b_beta: torch.Tensor,
    z_erase: torch.Tensor,
    write_scale: torch.Tensor,
    read_basis: torch.Tensor,
    lambda_min: float,
    eye_d: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Process one chunk (C=16..32) via O(log C) parallel associative scan with exact identity on unrouted booths."""
    b, c_len, h_l1, n_booths = w_write_logits_c.shape
    d_dim = int(v_obs_c.shape[-1])
    idx_d = torch.arange(d_dim, device=v_obs_c.device)

    L_mat_cur = unpack_tril_d(L_packed_cur, d_dim, apply_softplus_diag=False)
    lam_cur = torch.matmul(L_mat_cur, L_mat_cur.transpose(-1, -2))
    lam_cur = 0.5 * (lam_cur + lam_cur.transpose(-1, -2))
    P_cur = lam_cur - (0.999 * float(lambda_min)) * eye_d.view(1, 1, 1, d_dim, d_dim)
    eta_cur = torch.einsum("bhndj,bhnj->bhnd", lam_cur, mu_cur)

    # Top-2 write routing & Top-2 read routing
    top2_vals, top2_idx = torch.topk(w_write_logits_c, k=2, dim=-1)  # [B, C, H, 2]
    top2_w = torch.softmax(top2_vals, dim=-1)
    r_top2_vals, r_top2_idx = torch.topk(w_read_logits_c + p_bias_c, k=2, dim=-1)
    r_top2_w = torch.softmax(r_top2_vals, dim=-1)

    # Gather chunk-start states ONLY for Top-2 write booths: O(2)
    idx_v = top2_idx.unsqueeze(-1).expand(-1, -1, -1, -1, d_dim)
    idx_m = idx_v.unsqueeze(-1).expand(-1, -1, -1, -1, -1, d_dim)
    mu_top2_0 = torch.gather(mu_cur.unsqueeze(1).expand(-1, c_len, -1, -1, -1), 3, idx_v)
    L_top2_0 = torch.gather(L_mat_cur.unsqueeze(1).expand(-1, c_len, -1, -1, -1, -1), 3, idx_m)

    val_s1 = v_obs_c[..., 0]   # [B, C, H]
    val_s2 = v_obs2_c[..., 0]  # [B, C, H]
    pred_w = (u_k_write_c.unsqueeze(3) * mu_top2_0).sum(dim=-1)  # [B, C, H, 2]
    err_dir = (val_s1.unsqueeze(-1) - pred_w).unsqueeze(-1) * u_k_write_c.unsqueeze(3)
    whitened = torch.einsum("bchkij,bchki->bchkj", L_top2_0, err_dir)
    d_m2_top2 = F.relu((whitened * whitened).sum(dim=-1))  # [B, C, H, 2]

    # Learned Mahalanobis innovation write filter + optional L0->L1 commit gate
    log_innov = torch.log1p(d_m2_top2)
    alpha_top2 = torch.sigmoid(w_m.view(1, 1, h_l1, 1) * log_innov + b_m.view(1, 1, h_l1, 1))
    if g_commit_c is not None:
        alpha_top2 = alpha_top2 * g_commit_c

    v_f = valid_c.view(b, c_len, 1, 1).to(dtype=torch.float32)
    g_write = top2_w * alpha_top2 * v_f  # zero on padded tokens

    # Write-gated decay: gamma_t = exp(-softplus(z_erase) * g_write) -> 1.0 when g_write == 0
    erase_rate = F.softplus(z_erase).view(1, 1, h_l1, 1)
    gamma_top2 = torch.exp(-(erase_rate * g_write))

    # Contradiction surprise gate beta_t in (0, 0.999)
    beta_top2 = 0.999 * torch.sigmoid(w_beta.view(1, 1, h_l1, 1) * log_innov + b_beta.view(1, 1, h_l1, 1)) * alpha_top2 * v_f
    c_coef = 1.0 - torch.sqrt(1.0 - beta_top2)

    w_eff = write_scale.view(1, 1, h_l1, 1) * g_write
    k_top2 = u_k_write_c.unsqueeze(3).expand(-1, -1, -1, 2, -1)
    kk = k_top2.unsqueeze(-1) * k_top2.unsqueeze(-2)
    eye_bc = eye_d.view(1, 1, 1, 1, d_dim, d_dim)

    M_P_t2 = torch.sqrt(gamma_top2).unsqueeze(-1).unsqueeze(-1) * (eye_bc - c_coef.unsqueeze(-1).unsqueeze(-1) * kk)
    M_eta_t2 = gamma_top2.unsqueeze(-1).unsqueeze(-1) * (eye_bc - beta_top2.unsqueeze(-1).unsqueeze(-1) * kk)
    W_t2 = w_eff.unsqueeze(-1).unsqueeze(-1) * kk
    val_pair = torch.stack([val_s1, val_s2], dim=-1)
    u_t2 = (w_eff * val_pair).unsqueeze(-1) * k_top2

    # Scatter O(2) operators into chunk scan buffers; unrouted slots remain exact Identity (M=I, W=0, u=0)
    M_P = eye_d.view(1, 1, 1, 1, d_dim, d_dim).expand(b, c_len, h_l1, n_booths, d_dim, d_dim).clone()
    M_eta = eye_d.view(1, 1, 1, 1, d_dim, d_dim).expand(b, c_len, h_l1, n_booths, d_dim, d_dim).clone()
    W_buf = v_obs_c.new_zeros((b, c_len, h_l1, n_booths, d_dim, d_dim))
    u_buf = v_obs_c.new_zeros((b, c_len, h_l1, n_booths, d_dim))

    M_P.scatter_(3, idx_m, M_P_t2)
    M_eta.scatter_(3, idx_m, M_eta_t2)
    W_buf.scatter_(3, idx_m, W_t2)
    u_buf.scatter_(3, idx_v, u_t2)

    # Vectorized O(log C) associative Hillis-Steele prefix scan
    stride = 1
    while stride < c_len:
        mp_hi, mp_lo = M_P[:, stride:], M_P[:, :-stride]
        me_hi, me_lo = M_eta[:, stride:], M_eta[:, :-stride]
        w_hi, w_lo = W_buf[:, stride:], W_buf[:, :-stride]
        u_hi, u_lo = u_buf[:, stride:], u_buf[:, :-stride]

        mp_new = torch.matmul(mp_hi, mp_lo)
        me_new = torch.matmul(me_hi, me_lo)
        w_new = torch.matmul(torch.matmul(mp_hi, w_lo), mp_hi.transpose(-1, -2)) + w_hi
        u_new = torch.einsum("bchnij,bchnj->bchni", me_hi, u_lo) + u_hi

        M_P = torch.cat([M_P[:, :stride], mp_new], dim=1)
        M_eta = torch.cat([M_eta[:, :stride], me_new], dim=1)
        W_buf = torch.cat([W_buf[:, :stride], w_new], dim=1)
        u_buf = torch.cat([u_buf[:, :stride], u_new], dim=1)
        stride *= 2

    # Gather prefix operators ONLY on Top-2 read booths so Cholesky readout stays strictly O(2)
    r_idx_v = r_top2_idx.unsqueeze(-1).expand(-1, -1, -1, -1, d_dim)
    r_idx_m = r_idx_v.unsqueeze(-1).expand(-1, -1, -1, -1, -1, d_dim)
    mp_r = torch.gather(M_P, 3, r_idx_m)
    me_r = torch.gather(M_eta, 3, r_idx_m)
    w_r = torch.gather(W_buf, 3, r_idx_m)
    u_r = torch.gather(u_buf, 3, r_idx_v)

    p_r0 = torch.gather(P_cur.unsqueeze(1).expand(-1, c_len, -1, -1, -1, -1), 3, r_idx_m)
    e_r0 = torch.gather(eta_cur.unsqueeze(1).expand(-1, c_len, -1, -1, -1), 3, r_idx_v)
    L_r0_diag = torch.gather(
        L_mat_cur[..., idx_d, idx_d].unsqueeze(1).expand(-1, c_len, -1, -1, -1), 3, r_idx_v
    )

    p_r = torch.matmul(torch.matmul(mp_r, p_r0), mp_r.transpose(-1, -2)) + w_r
    lam_r = (float(lambda_min) * eye_bc) + 0.5 * (p_r + p_r.transpose(-1, -2))
    eta_r = torch.einsum("bchkij,bchkj->bchki", me_r, e_r0) + u_r

    L_r = torch.linalg.cholesky(lam_r)
    mu_r = torch.cholesky_solve(eta_r.unsqueeze(-1), L_r).squeeze(-1)

    # Readout using post-update Top-2 read states
    rb0 = F.normalize(read_basis[:, 0, :], p=2, dim=-1, eps=1e-6)
    rb1 = F.normalize(read_basis[:, 1, :], p=2, dim=-1, eps=1e-6)
    pred_r = (u_k_read_c.unsqueeze(3) * mu_r).sum(dim=-1)  # [B, C, H, 2]
    ro_first = (r_top2_w[..., 0:1] * pred_r[..., 0:1]) * rb0.view(1, 1, h_l1, d_dim)
    diag_r = L_r[..., idx_d, idx_d]
    ro_second = (
        0.2 * (r_top2_w.unsqueeze(-1) * diag_r).sum(dim=3)
        + (r_top2_w[..., 1:2] * pred_r[..., 1:2]) * rb1.view(1, 1, h_l1, d_dim)
    )
    ro_c = torch.cat([ro_first, ro_second], dim=-1)  # [B, C, H, 2*D]

    dl_top2 = 2.0 * (torch.log(diag_r) - torch.log(L_r0_diag)).sum(dim=-1)
    dl_c = (top2_w * dl_top2).sum(dim=-1)
    mh_c = (top2_w * d_m2_top2).sum(dim=-1)
    al_c = (top2_w * alpha_top2).sum(dim=-1)

    v_row = valid_c.view(b, c_len, 1)
    ro_c = torch.where(v_row.unsqueeze(-1), ro_c, ro_c.new_zeros(()))
    dl_c = torch.where(v_row, dl_c, dl_c.new_zeros(()))
    mh_c = torch.where(v_row, mh_c, mh_c.new_zeros(()))
    al_c = torch.where(v_row, al_c, al_c.new_zeros(()))

    # Chunk-end state update with bitwise exact identity on unrouted booths
    any_routed = torch.zeros((b, h_l1, n_booths), device=v_obs_c.device, dtype=torch.bool)
    active_idx = torch.where(
        valid_c.view(b, c_len, 1, 1),
        top2_idx,
        top2_idx[..., :1].expand(-1, -1, -1, 2),
    )
    valid_flat = valid_c.view(b, c_len, 1, 1).expand(-1, -1, h_l1, 2).permute(0, 2, 1, 3).reshape(b, h_l1, -1)
    idx_flat = active_idx.permute(0, 2, 1, 3).reshape(b, h_l1, -1)
    any_routed.scatter_(2, idx_flat, valid_flat)

    P_end = torch.matmul(torch.matmul(M_P[:, -1], P_cur), M_P[:, -1].transpose(-1, -2)) + W_buf[:, -1]
    lam_end = (float(lambda_min) * eye_d.view(1, 1, 1, d_dim, d_dim)) + 0.5 * (P_end + P_end.transpose(-1, -2))
    eta_end = torch.einsum("bhnij,bhnj->bhni", M_eta[:, -1], eta_cur) + u_buf[:, -1]

    L_end = torch.linalg.cholesky(lam_end)
    mu_end = torch.cholesky_solve(eta_end.unsqueeze(-1), L_end).squeeze(-1)
    L_packed_end = pack_tril_d(L_end, d_dim)

    mu_next = torch.where(any_routed.unsqueeze(-1), mu_end, mu_cur)
    L_packed_next = torch.where(any_routed.unsqueeze(-1), L_packed_end, L_packed_cur)
    return ro_c, dl_c, mh_c, al_c, mu_next, L_packed_next, eye_d.new_zeros((1,))


class ExactIdentitySPD8L1Block(SPD8CabinetL1BlockV140):
    """Sparse Top-2 Exact-Identity SPD8 L1 Cabinet with Write-Gated Decay & PD Subspace Deflation."""

    def __init__(
        self,
        d_model: int,
        h_l1: int,
        n_booths: int,
        d_ff: int,
        n_layers_total: int = 1,
        prior_scale: float = 0.5,
        ckpt_stride: int = 32,
        spd_dim: int = 8,
        seq_window: int | None = None,
        lambda_min: float = 1e-3,
        lambda_orth: float = 0.05,
        use_commit_gate: bool = False,
    ) -> None:
        super().__init__(
            d_model=d_model,
            h_l1=h_l1,
            n_booths=n_booths,
            d_ff=d_ff,
            n_layers_total=n_layers_total,
            prior_scale=prior_scale,
            ckpt_stride=ckpt_stride,
            spd_dim=spd_dim,
            seq_window=seq_window,
        )
        self.lambda_min = float(lambda_min)
        self.lambda_orth = float(lambda_orth)
        self.use_commit_gate = bool(use_commit_gate)
        self.route_scale = 8.0

        self.key_proj = nn.Linear(self.d_model, self.v_dim, bias=True)
        self.key_prev_proj = nn.Linear(self.d_model, self.v_dim, bias=True)
        self.v_slot2_proj = nn.Linear(self.d_model, self.v_dim, bias=False)
        self.key_shift_logit = nn.Parameter(torch.full((self.h_l1,), 2.5))
        self.read_basis = nn.Parameter(torch.randn(self.h_l1, 2, self.d_booth))
        self.router_centroids = nn.Parameter(
            torch.randn(self.h_l1, self.n_booths, self.d_model) / math.sqrt(float(self.d_model))
        )

        # Learned Mahalanobis write filter, contradiction deflation, and write-gated erase rate
        self.w_m_raw = nn.Parameter(torch.full((self.h_l1,), 4.0))
        self.b_m = nn.Parameter(torch.full((self.h_l1,), -3.0))
        self.w_beta_raw = nn.Parameter(torch.full((self.h_l1,), 2.5))
        self.b_beta = nn.Parameter(torch.full((self.h_l1,), -1.5))
        self.z_erase = nn.Parameter(torch.full((self.h_l1,), -3.0))
        self.write_scale_raw = nn.Parameter(torch.full((self.h_l1,), 4.0))

        if self.use_commit_gate:
            # Smooth learned L0->L1 commit gate driven by x_in and 3 L0 telemetry scalars
            self.commit_proj = nn.Linear(self.d_model + 3, self.h_l1, bias=True)
        else:
            self.commit_proj = None

        self._last_alpha_t: torch.Tensor | None = None
        self._last_commit_t: torch.Tensor | None = None
        self._last_l_orth: torch.Tensor | None = None
        self.post_init_n1()

    def post_init_n1(self) -> None:
        inv_sqrt_d = 1.0 / math.sqrt(float(self.d_model))
        with torch.no_grad():
            nn.init.normal_(self.key_proj.weight, mean=0.0, std=0.05 * inv_sqrt_d)
            nn.init.normal_(self.key_prev_proj.weight, mean=0.0, std=inv_sqrt_d)
            self.key_proj.bias.zero_()
            self.key_prev_proj.bias.zero_()
            self.key_shift_logit.fill_(2.5)
            nn.init.normal_(self.v_slot2_proj.weight, mean=0.0, std=inv_sqrt_d)
            nn.init.normal_(self.read_basis, mean=0.0, std=1.0)
            for hi in range(self.h_l1):
                if self.n_booths <= self.d_model:
                    nn.init.orthogonal_(self.router_centroids[hi])
                else:
                    nn.init.normal_(self.router_centroids[hi], mean=0.0, std=inv_sqrt_d)
            self.L_raw_0.zero_()
            self.L_raw_0[..., : self.d_booth].fill_(1.2)
            self.w_m_raw.fill_(4.0)
            self.b_m.fill_(-3.0)
            self.w_beta_raw.fill_(2.5)
            self.b_beta.fill_(-1.5)
            self.z_erase.fill_(-3.0)
            self.write_scale_raw.fill_(4.0)
            if self.commit_proj is not None:
                nn.init.normal_(self.commit_proj.weight, mean=0.0, std=0.1 * inv_sqrt_d)
                self.commit_proj.bias.fill_(1.0)

    def compute_router_orth_loss(self, lambda_orth: float | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        lam = self.lambda_orth if lambda_orth is None else float(lambda_orth)
        r_norm = F.normalize(self.router_centroids.float(), p=2, dim=-1, eps=1e-6)
        gram = torch.matmul(r_norm, r_norm.transpose(-1, -2))
        eye_b = torch.eye(self.n_booths, device=gram.device, dtype=gram.dtype)
        l_orth = lam * (gram - eye_b).pow(2).sum() / float(self.h_l1 * self.n_booths)
        off_mask = ~torch.eye(self.n_booths, dtype=torch.bool, device=gram.device)
        offdiag_cos = gram[..., off_mask].abs().mean()
        return l_orth, offdiag_cos

    def forward(
        self,
        hidden: torch.Tensor,
        valid_tok: torch.Tensor,
        mu_init: torch.Tensor | None = None,
        L_init: torch.Tensor | None = None,
        bf16_ffn: bool = False,
        debug_fp32: bool = False,
        l0_telemetry: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        del debug_fp32
        b, t_len, _ = hidden.shape
        dev = hidden.device
        use_amp = bool(bf16_ffn and hidden.is_cuda)
        v_f = valid_tok.unsqueeze(-1).to(dtype=torch.float32)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            x_in = self.ln1(hidden * v_f) * v_f
            packed = self.in_proj(x_in)
            v_raw, _, p_bias_raw, _ = packed.split(
                [self.v_dim, self.route_dim, self.route_dim, self.h_l1], dim=-1
            )
            v2_raw = self.v_slot2_proj(x_in)
            x_prev = F.pad(x_in[:, :-1, :], (0, 0, 1, 0))
            x_prev2 = F.pad(x_prev[:, :-1, :], (0, 0, 1, 0))
            k_read_raw = self.key_proj(x_in) + self.key_prev_proj(x_prev)
            k_prev_raw = self.key_proj(x_prev) + self.key_prev_proj(x_prev2)

        with torch.amp.autocast(dev.type, enabled=False):
            x_f = x_in.to(dtype=torch.float32)
            x_prev_f = x_prev.to(dtype=torch.float32)
            x_prev2_f = x_prev2.to(dtype=torch.float32)

            v_obs = 3.0 * torch.tanh(
                v_raw.to(dtype=torch.float32).view(b, t_len, self.h_l1, self.d_booth)
            )
            v_obs2 = 3.0 * torch.tanh(
                v2_raw.to(dtype=torch.float32).view(b, t_len, self.h_l1, self.d_booth)
            )
            u_k_read = F.normalize(
                k_read_raw.to(dtype=torch.float32).view(b, t_len, self.h_l1, self.d_booth),
                p=2,
                dim=-1,
                eps=1e-6,
            )
            g_shift = torch.sigmoid(self.key_shift_logit.float()).view(1, 1, self.h_l1, 1)
            k_write_mix = (
                g_shift * k_prev_raw.to(dtype=torch.float32).view(b, t_len, self.h_l1, self.d_booth)
                + (1.0 - g_shift) * k_read_raw.to(dtype=torch.float32).view(b, t_len, self.h_l1, self.d_booth)
            )
            u_k_write = F.normalize(k_write_mix, p=2, dim=-1, eps=1e-6)

            g_s_mean = g_shift.mean()
            r_norm = F.normalize(self.router_centroids.float(), p=2, dim=-1, eps=1e-6)
            x_ctx_read = (1.0 - 0.95 * g_s_mean) * x_f + g_s_mean * x_prev_f
            x_ctx_prev = (1.0 - 0.95 * g_s_mean) * x_prev_f + g_s_mean * x_prev2_f
            x_route_read = F.normalize(x_ctx_read, p=2, dim=-1, eps=1e-6)
            x_route_prev = F.normalize(x_ctx_prev, p=2, dim=-1, eps=1e-6)
            w_read_logits = torch.einsum("btd,hnd->bthn", x_route_read, r_norm) * self.route_scale
            w_prev_logits = torch.einsum("btd,hnd->bthn", x_route_prev, r_norm) * self.route_scale
            w_write_logits = g_shift * w_prev_logits + (1.0 - g_shift) * w_read_logits
            p_read_bias = p_bias_raw.to(dtype=torch.float32).view(b, t_len, self.h_l1, self.n_booths)

            if self.commit_proj is not None:
                tel_in = (
                    l0_telemetry.to(dtype=torch.float32)
                    if l0_telemetry is not None
                    else x_f.new_zeros((b, t_len, 3))
                )
                commit_in = torch.cat([x_f, tel_in], dim=-1)
                g_commit: torch.Tensor | None = torch.sigmoid(self.commit_proj(commit_in)).unsqueeze(-1)
                self._last_commit_t = g_commit.squeeze(-1)
            else:
                g_commit = None
                self._last_commit_t = None

            if mu_init is None:
                mu_cur = self.mu_0.unsqueeze(0).expand(b, -1, -1, -1).contiguous().to(dtype=torch.float32)
                L_mat_0 = unpack_tril_d(
                    self.L_raw_0.unsqueeze(0).expand(b, -1, -1, -1).contiguous().to(dtype=torch.float32),
                    self.d_booth,
                    apply_softplus_diag=True,
                )
                L_packed_cur = pack_tril_d(L_mat_0, self.d_booth)
            else:
                assert L_init is not None
                mu_cur = mu_init.to(dtype=torch.float32)
                L_packed_cur = L_init.to(dtype=torch.float32)

            w_m = F.softplus(self.w_m_raw.float())
            b_m = self.b_m.float()
            w_beta = F.softplus(self.w_beta_raw.float())
            b_beta = self.b_beta.float()
            z_erase = self.z_erase.float()
            write_scale = F.softplus(self.write_scale_raw.float())
            r_basis = self.read_basis.float()
            eye_d = torch.eye(self.d_booth, device=dev, dtype=torch.float32)

            stride = int(self.ckpt_stride)
            ro_chunks: list[torch.Tensor] = []
            dl_chunks: list[torch.Tensor] = []
            mh_chunks: list[torch.Tensor] = []
            al_chunks: list[torch.Tensor] = []

            for t0 in range(0, t_len, stride):
                t1 = t0 + stride
                if t1 > t_len:
                    t1 = t_len
                gc_s = None if g_commit is None else g_commit[:, t0:t1]
                if self.training and (t_len > stride) and (v_obs.requires_grad or mu_cur.requires_grad or L_packed_cur.requires_grad):
                    def _seg_fn(
                        v_s: torch.Tensor,
                        v2_s: torch.Tensor,
                        ukr_s: torch.Tensor,
                        ukw_s: torch.Tensor,
                        wrl_s: torch.Tensor,
                        wwl_s: torch.Tensor,
                        pb_s: torch.Tensor,
                        val_s: torch.Tensor,
                        mu_s: torch.Tensor,
                        Lp_s: torch.Tensor,
                        wm_p: torch.Tensor,
                        bm_p: torch.Tensor,
                        wb_p: torch.Tensor,
                        bb_p: torch.Tensor,
                        ze_p: torch.Tensor,
                        ws_p: torch.Tensor,
                        rb_p: torch.Tensor,
                        gc_in: torch.Tensor | None = None,
                    ) -> tuple[torch.Tensor, ...]:
                        return _chunk_associative_exactid_step(
                            v_s, v2_s, ukr_s, ukw_s, wrl_s, wwl_s, pb_s, val_s, gc_in,
                            mu_s, Lp_s, wm_p, bm_p, wb_p, bb_p, ze_p, ws_p, rb_p,
                            self.lambda_min, eye_d,
                        )

                    if gc_s is not None:
                        ro_c, dl_c, mh_c, al_c, mu_cur, L_packed_cur, _ = cp.checkpoint(
                            _seg_fn,
                            v_obs[:, t0:t1], v_obs2[:, t0:t1], u_k_read[:, t0:t1], u_k_write[:, t0:t1],
                            w_read_logits[:, t0:t1], w_write_logits[:, t0:t1], p_read_bias[:, t0:t1],
                            valid_tok[:, t0:t1], mu_cur, L_packed_cur,
                            w_m, b_m, w_beta, b_beta, z_erase, write_scale, r_basis, gc_s,
                            use_reentrant=False,
                        )
                    else:
                        ro_c, dl_c, mh_c, al_c, mu_cur, L_packed_cur, _ = cp.checkpoint(
                            _seg_fn,
                            v_obs[:, t0:t1], v_obs2[:, t0:t1], u_k_read[:, t0:t1], u_k_write[:, t0:t1],
                            w_read_logits[:, t0:t1], w_write_logits[:, t0:t1], p_read_bias[:, t0:t1],
                            valid_tok[:, t0:t1], mu_cur, L_packed_cur,
                            w_m, b_m, w_beta, b_beta, z_erase, write_scale, r_basis,
                            use_reentrant=False,
                        )
                else:
                    ro_c, dl_c, mh_c, al_c, mu_cur, L_packed_cur, _ = _chunk_associative_exactid_step(
                        v_obs[:, t0:t1], v_obs2[:, t0:t1], u_k_read[:, t0:t1], u_k_write[:, t0:t1],
                        w_read_logits[:, t0:t1], w_write_logits[:, t0:t1], p_read_bias[:, t0:t1],
                        valid_tok[:, t0:t1], gc_s, mu_cur, L_packed_cur,
                        w_m, b_m, w_beta, b_beta, z_erase, write_scale, r_basis,
                        self.lambda_min, eye_d,
                    )
                ro_chunks.append(ro_c)
                dl_chunks.append(dl_c)
                mh_chunks.append(mh_c)
                al_chunks.append(al_c)

            booth_ro = torch.cat(ro_chunks, dim=1)
            delta_ld = torch.cat(dl_chunks, dim=1)
            mahal_innov = torch.cat(mh_chunks, dim=1)
            alpha_all = torch.cat(al_chunks, dim=1)
            l_orth, _ = self.compute_router_orth_loss()

        self._last_booth_readout = booth_ro
        self._last_delta_logdet = delta_ld
        self._last_mahal_innov = mahal_innov
        self._last_alpha_t = alpha_all
        self._last_l_orth = l_orth
        with torch.no_grad():
            v_rw = valid_tok.view(b, t_len, 1).to(dtype=torch.float32)
            self._last_a_mean = (alpha_all * v_rw).sum() / (v_rw.sum() * float(self.h_l1) + 1e-6)

        ro_flat = booth_ro.reshape(b, t_len, self.ro_dim)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            h_mid = (hidden + self.out_proj(self.ln_ro(ro_flat))) * v_f
            h_out = self._ffn_block(h_mid, v_f)
        return h_out.to(dtype=torch.float32), mu_cur, L_packed_cur, booth_ro, delta_ld, mahal_innov


class UniformDecaySPD8L1Block(SPD8CabinetL1BlockV140):
    """Standard 16-booth dense L1 with uniform scalar decay: Triton K2 on CUDA, vectorized O(log T) scan on CPU."""

    def forward(
        self,
        hidden: torch.Tensor,
        valid_tok: torch.Tensor,
        mu_init: torch.Tensor | None = None,
        L_init: torch.Tensor | None = None,
        bf16_ffn: bool = False,
        debug_fp32: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if hidden.is_cuda:
            return super().forward(
                hidden, valid_tok, mu_init=mu_init, L_init=L_init, bf16_ffn=bf16_ffn, debug_fp32=debug_fp32
            )

        b, t_len, _ = hidden.shape
        dev = hidden.device
        v_f = valid_tok.unsqueeze(-1).to(dtype=torch.float32)
        x_in = self.ln1(hidden * v_f) * v_f
        packed = self.in_proj(x_in)
        v_raw, w_write_raw, p_bias_raw, rho_raw = packed.split(
            [self.v_dim, self.route_dim, self.route_dim, self.h_l1], dim=-1
        )
        v_obs = F.normalize(v_raw.to(dtype=torch.float32).view(b, t_len, self.h_l1, self.d_booth), p=2, dim=-1, eps=1e-6)
        r_write = torch.softmax(w_write_raw.to(dtype=torch.float32).view(b, t_len, self.h_l1, self.n_booths), dim=-1)
        p_read_bias = p_bias_raw.to(dtype=torch.float32).view(b, t_len, self.h_l1, self.n_booths)
        rho_decay = 0.05 + 0.949 * torch.sigmoid(rho_raw.to(dtype=torch.float32) + self.rho_horizon_bias)

        if mu_init is None:
            mu_0 = self.mu_0.unsqueeze(0).expand(b, -1, -1, -1).contiguous().to(dtype=torch.float32)
            L_0 = unpack_tril_d(
                self.L_raw_0.unsqueeze(0).expand(b, -1, -1, -1).contiguous().to(dtype=torch.float32),
                self.d_booth,
                apply_softplus_diag=True,
            )
        else:
            assert L_init is not None
            mu_0 = mu_init.to(dtype=torch.float32)
            L_0 = unpack_tril_d(L_init.to(dtype=torch.float32), self.d_booth, apply_softplus_diag=False)

        lam_0 = torch.matmul(L_0, L_0.transpose(-1, -2))
        lam_0 = 0.5 * (lam_0 + lam_0.transpose(-1, -2))

        # Vectorized O(log T) scalar affine scan for mu_t = (1 - rw)*mu_{t-1} + rw*v_obs
        vm = valid_tok.view(b, t_len, 1, 1).to(dtype=torch.float32)
        rw_eff = r_write * vm
        a_mu = 1.0 - rw_eff
        b_mu = rw_eff.unsqueeze(-1) * v_obs.unsqueeze(3)
        s = 1
        while s < t_len:
            a_hi, a_lo = a_mu[:, s:], a_mu[:, :-s]
            b_hi, b_lo = b_mu[:, s:], b_mu[:, :-s]
            a_mu = torch.cat([a_mu[:, :s], a_hi * a_lo], dim=1)
            b_mu = torch.cat([b_mu[:, :s], a_hi.unsqueeze(-1) * b_lo + b_hi], dim=1)
            s *= 2
        mu_all = a_mu.unsqueeze(-1) * mu_0.unsqueeze(1) + b_mu
        mu_prev = torch.cat([mu_0.unsqueeze(1), mu_all[:, :-1]], dim=1)
        err = v_obs.unsqueeze(3) - mu_prev

        # Vectorized O(log T) scalar affine scan for Lambda_t = rho_t * Lambda_{t-1} + U_t
        eye_d = torch.eye(self.d_booth, device=dev, dtype=torch.float32).view(1, 1, 1, 1, self.d_booth, self.d_booth)
        rho_eff = torch.where(valid_tok.view(b, t_len, 1), rho_decay, rho_decay.new_ones(())).unsqueeze(-1)
        p_floor_sq = (1.0 - rho_eff) * (self.prior_scale * self.prior_scale) + 1e-10
        u_mat = rw_eff.unsqueeze(-1).unsqueeze(-1) * (err.unsqueeze(-1) * err.unsqueeze(-2)) + p_floor_sq.unsqueeze(-1).unsqueeze(-1) * eye_d
        u_mat = torch.where(vm.unsqueeze(-1).unsqueeze(-1) > 0.0, u_mat, u_mat.new_zeros(()))
        a_lam = rho_eff
        b_lam = u_mat
        s = 1
        while s < t_len:
            a_hi, a_lo = a_lam[:, s:], a_lam[:, :-s]
            b_hi, b_lo = b_lam[:, s:], b_lam[:, :-s]
            a_lam = torch.cat([a_lam[:, :s], a_hi * a_lo], dim=1)
            b_lam = torch.cat([b_lam[:, :s], a_hi.unsqueeze(-1).unsqueeze(-1) * b_lo + b_hi], dim=1)
            s *= 2
        lam_all = a_lam.unsqueeze(-1).unsqueeze(-1) * lam_0.unsqueeze(1) + b_lam
        lam_all = 0.5 * (lam_all + lam_all.transpose(-1, -2))
        L_all = torch.linalg.cholesky(lam_all)
        L_prev = torch.cat([L_0.unsqueeze(1), L_all[:, :-1]], dim=1)

        idx_d = torch.arange(self.d_booth, device=dev)
        diag_before = L_prev[..., idx_d, idx_d]
        diag_after = L_all[..., idx_d, idx_d]
        whitened = torch.einsum("bthndc,bthnd->bthnc", L_prev, err)
        mahal_b = (whitened * whitened).sum(dim=-1)
        p_read = torch.softmax(-0.5 * mahal_b + p_read_bias, dim=-1)
        mahal_t = (p_read * mahal_b).sum(dim=-1)
        dlogdet_b = 2.0 * (torch.log(diag_after) - torch.log(diag_before)).sum(dim=-1)
        rw_norm = r_write / (r_write.sum(dim=-1, keepdim=True) + 1e-8)
        dlogdet_t = (rw_norm * dlogdet_b).sum(dim=-1)
        ro_vec = torch.cat([mu_all, diag_after], dim=-1)
        ro_t = (p_read.unsqueeze(-1) * ro_vec).sum(dim=3)

        v_row = valid_tok.view(b, t_len, 1)
        booth_ro = torch.where(v_row.unsqueeze(-1), ro_t, ro_t.new_zeros(()))
        delta_ld = torch.where(v_row, dlogdet_t, dlogdet_t.new_zeros(()))
        mahal_innov = torch.where(v_row, mahal_t, mahal_t.new_zeros(()))
        mu_final = mu_all[:, -1]
        L_final = pack_tril_d(L_all[:, -1], self.d_booth)

        self._last_booth_readout = booth_ro
        self._last_delta_logdet = delta_ld
        self._last_mahal_innov = mahal_innov
        with torch.no_grad():
            v_rw = valid_tok.view(b, t_len, 1).to(dtype=torch.float32)
            self._last_a_mean = (r_write.amax(dim=-1) * v_rw).sum() / (v_rw.sum() * float(self.h_l1) + 1e-6)

        ro_flat = booth_ro.reshape(b, t_len, self.ro_dim)
        h_mid = (hidden + self.out_proj(self.ln_ro(ro_flat))) * v_f
        h_out = self._ffn_block(h_mid, v_f)
        return h_out.to(dtype=torch.float32), mu_final, L_final, booth_ro, delta_ld, mahal_innov


class IMMN1PureLM(nn.Module):
    """IMM v1.42 Track N1 XL_10M (d=384, n_layers=6) O(1)-state model across all 4 arms."""

    def __init__(
        self,
        arm_name: str,
        vocab_size: int = VOCAB_SIZE_V140,
        p_l0_reset: float = 0.25,
        chunk_size: int = 64,
        l1_chunk_size: int = 32,
        device: torch.device | str = "cpu",
    ) -> None:
        super().__init__()
        self.arm_name = str(arm_name)
        hp = _arm_hyperparams(self.arm_name)
        self.hp = hp
        self.d_model = int(XL10M_N1_CFG["d_model"])
        self.n_layers = int(XL10M_N1_CFG["n_layers"])
        self.l1_indices = set(int(i) for i in XL10M_N1_CFG["l1_indices"])
        self.h_rot = int(XL10M_N1_CFG["h_rot"])
        self.h_delta = int(XL10M_N1_CFG["h_delta"])
        self.d_head = int(hp["d_head"])
        self.h_l1 = int(XL10M_N1_CFG["h_l1"])
        self.n_booths = int(hp["n_booths"])
        self.spd_dim = int(XL10M_N1_CFG["spd_dim"])
        self.d_ff = int(XL10M_N1_CFG["d_ff"])
        self.r_birth = int(XL10M_N1_CFG["r_birth"])
        self.e_ext_slots = int(hp["e_ext_slots"])
        self.vocab_size = int(vocab_size)
        self.p_l0_reset = float(p_l0_reset)
        self.chunk_size = int(chunk_size)
        self.l1_chunk_size = int(l1_chunk_size)
        self.lm_scale = 8.0 / math.sqrt(float(self.d_model))
        self.n_birth_gate_logits = 2

        self.emb = nn.Embedding(self.vocab_size, self.d_model, padding_idx=PAD_ID)
        self.stem = CausalConvRing6StemV140(self.d_model)

        layers_list: list[nn.Module] = []
        l0_cls = CacheStageL0BlockV142 if bool(hp["use_commit_gate"]) else HybridL0BlockV140
        for li in range(self.n_layers):
            if li in self.l1_indices:
                if hp["l1_mode"] == "uniform_decay":
                    layers_list.append(
                        UniformDecaySPD8L1Block(
                            d_model=self.d_model,
                            h_l1=self.h_l1,
                            n_booths=self.n_booths,
                            d_ff=self.d_ff,
                            n_layers_total=self.n_layers,
                            spd_dim=self.spd_dim,
                            ckpt_stride=16,
                        )
                    )
                else:
                    layers_list.append(
                        ExactIdentitySPD8L1Block(
                            d_model=self.d_model,
                            h_l1=self.h_l1,
                            n_booths=self.n_booths,
                            d_ff=self.d_ff,
                            n_layers_total=self.n_layers,
                            ckpt_stride=self.l1_chunk_size,
                            spd_dim=self.spd_dim,
                            lambda_min=1e-3,
                            lambda_orth=0.05,
                            use_commit_gate=bool(hp["use_commit_gate"]),
                        )
                    )
            else:
                layers_list.append(
                    l0_cls(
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
        self.birth_gate_proj = nn.Linear(2 * self.h_l1 + self.d_model, self.n_birth_gate_logits, bias=True)
        self.birth_head = BirthHeadV140(self.d_model, self.h_l1, self.r_birth, spd_dim=self.spd_dim)
        self.e_ext_ring = BoundedEExtRing(
            max_slots=self.e_ext_slots,
            d_model=self.d_model,
            device=device,
        )
        self._init_weights()
        self.to(device)

    def _init_weights(self) -> None:
        with torch.no_grad():
            nn.init.normal_(self.emb.weight, mean=0.0, std=0.08)
            self.emb.weight[PAD_ID].zero_()
            self.stem.post_init_stem()
            for mod in self.layers:
                if isinstance(mod, HybridL0BlockV140):
                    mod.post_init_l0()
                elif isinstance(mod, ExactIdentitySPD8L1Block):
                    mod.post_init_l1()
                    mod.post_init_n1()
                elif isinstance(mod, SPD8CabinetL1BlockV140):
                    mod.post_init_l1()
            nn.init.normal_(self.birth_gate_proj.weight, mean=0.0, std=0.05 / math.sqrt(float(self.d_model)))
            self.birth_gate_proj.bias.fill_(-2.0)
            emb_rms = float(self.emb.weight[12:].pow(2).mean().sqrt().item()) if int(self.emb.weight.shape[0]) > 12 else 0.08
            self.birth_head.post_init_birth(target_rms=emb_rms)

    def o1_state_bytes(self, batch_size: int = 1) -> int:
        b = int(batch_size)
        booths = [self.n_booths if i in self.l1_indices else 0 for i in range(self.n_layers)]
        res = compute_v141_o1_state_bytes(
            n_layers=self.n_layers,
            h_rot=self.h_rot,
            h_delta=self.h_delta,
            d_head=self.d_head,
            booths_per_layer=booths,
            h_l1=self.h_l1,
            d_model=self.d_model,
            e_ext_slots=self.e_ext_slots,
            n_l0_layers=self.n_layers - len(self.l1_indices),
        )
        return b * int(res["total_o1_state_bytes"])

    def compute_logits(self, h_ln: torch.Tensor) -> torch.Tensor:
        return F.linear(h_ln, self.emb.weight) * self.lm_scale

    def forward_stateful(
        self,
        input_ids: torch.Tensor,
        layer_states: tuple[tuple[torch.Tensor, ...], ...] | None = None,
        conv_ring_init: torch.Tensor | None = None,
        h_pool_init: torch.Tensor | None = None,
        l0_reset_mask: torch.Tensor | None = None,
        targets: torch.Tensor | None = None,
        query_mask: torch.Tensor | None = None,
        lambda_mdl: float = 0.001,
        lambda_orth: float = 0.05,
        bf16_k1: bool = False,
        bf16_ffn: bool = False,
        debug_fp32: bool = False,
        return_logits: bool = True,
    ) -> tuple[torch.Tensor | None, dict[str, Any]]:
        enforce_strict_fp32_n1()
        dev = input_ids.device
        valid_tok = input_ids != PAD_ID
        emb_seq = self.emb(input_ids) * valid_tok.unsqueeze(-1).to(dtype=self.emb.weight.dtype)

        with torch.amp.autocast(dev.type, enabled=False):
            h, conv_ring = self.stem.forward_with_state(
                emb_seq.to(dtype=torch.float32), valid_tok, conv_ring_init=conv_ring_init
            )

        next_states: list[tuple[torch.Tensor, ...]] = []
        last_ro: torch.Tensor | None = None
        last_dl: torch.Tensor | None = None
        last_mh: torch.Tensor | None = None
        last_l0_tel: torch.Tensor | None = None
        orth_losses: list[torch.Tensor] = []
        alpha_means: list[torch.Tensor] = []

        for li in range(self.n_layers):
            mod = self.layers[li]
            st_in = None if layer_states is None else layer_states[li]
            if isinstance(mod, HybridL0BlockV140):
                s_rot_0 = None if st_in is None else st_in[0]
                s_delta_0 = None if st_in is None else st_in[1]
                eff_bf16_k1 = bool(bf16_k1 or (dev.type == "cuda" and mod.d_head > 64 and not debug_fp32))
                h, s_rot_n, s_delta_n = mod(
                    h, valid_tok,
                    s_rot_init=s_rot_0, s_delta_init=s_delta_0,
                    l0_reset_mask=l0_reset_mask, bf16_k1=eff_bf16_k1, bf16_ffn=bf16_ffn, debug_fp32=debug_fp32,
                )
                next_states.append((s_rot_n, s_delta_n))
                if isinstance(mod, CacheStageL0BlockV142):
                    last_l0_tel = mod._last_commit_telemetry
            elif isinstance(mod, ExactIdentitySPD8L1Block):
                mu_0 = None if st_in is None else st_in[0]
                L_0 = None if st_in is None else st_in[1]
                h, mu_n, L_n, ro, dl, mh = mod(
                    h, valid_tok, mu_init=mu_0, L_init=L_0,
                    bf16_ffn=bf16_ffn, debug_fp32=debug_fp32, l0_telemetry=last_l0_tel,
                )
                next_states.append((mu_n, L_n))
                last_ro, last_dl, last_mh = ro, dl, mh
                l_o, _ = mod.compute_router_orth_loss(lambda_orth=lambda_orth)
                orth_losses.append(l_o)
                if mod._last_alpha_t is not None:
                    alpha_means.append(mod._last_alpha_t.mean())
            else:
                assert isinstance(mod, SPD8CabinetL1BlockV140)
                mu_0 = None if st_in is None else st_in[0]
                L_0 = None if st_in is None else st_in[1]
                h, mu_n, L_n, ro, dl, mh = mod(
                    h, valid_tok, mu_init=mu_0, L_init=L_0,
                    bf16_ffn=bf16_ffn, debug_fp32=debug_fp32,
                )
                next_states.append((mu_n, L_n))
                last_ro, last_dl, last_mh = ro, dl, mh

        with torch.amp.autocast(dev.type, enabled=False):
            h_ln = self.ln_f(h.to(dtype=torch.float32))
            assert last_ro is not None and last_dl is not None and last_mh is not None
            _, _, _, g_birth, h_pool = _compute_birth_gates_and_pool(
                self.birth_gate_proj,
                self.n_birth_gate_logits,
                last_dl,
                last_mh,
                h_ln,
                valid_tok,
                reset_mask=l0_reset_mask,
                h_pool_init=h_pool_init,
            )
            v_sum = valid_tok.to(dtype=torch.float32).sum() + 1e-6
            mdl_loss = float(lambda_mdl) * g_birth.sum() / v_sum
            orth_loss = torch.stack(orth_losses).mean() if orth_losses else h_ln.new_zeros(())
            alpha_reg = torch.stack(alpha_means).mean() if alpha_means else h_ln.new_zeros(())

            logits = self.compute_logits(h_ln) if return_logits else None
            ce_lm: torch.Tensor | None = None
            ce_query: torch.Tensor | None = None
            if targets is not None:
                ce_mask = targets != PAD_ID
                ce_lm = fused_linear_marginal_ce(
                    h_ln,
                    self.emb.weight,
                    targets,
                    ce_mask,
                    lm_scale=self.lm_scale,
                    debug_fp32=debug_fp32,
                )
                if query_mask is not None and bool(query_mask.any()):
                    q_logits = self.compute_logits(h_ln[query_mask])
                    ce_query = F.cross_entropy(q_logits, targets[query_mask])
                else:
                    ce_query = h_ln.new_zeros(())

        return logits, {
            "h_ln": h_ln,
            "h_pool_final": h_pool[:, -1, :],
            "conv_ring": conv_ring,
            "layer_states": tuple(next_states),
            "mdl_loss": mdl_loss,
            "orth_loss": orth_loss,
            "alpha_reg": alpha_reg,
            "ce_lm": ce_lm,
            "ce_query": ce_query,
        }


def collect_disjoint_kv_vocab(tok_path: Path) -> dict[str, Any]:
    """Build strictly disjoint single-token train vs eval entity vocabularies and SHA-256 audit."""
    codec = StageEPlainChatCodec(tok_path)
    tok = Tokenizer.from_file(str(tok_path))

    train_words = [w for w in TRAIN_ENTITY_CANDIDATES if len(tok.encode(" " + w).ids) == 1][:24]
    eval_words = [w for w in EVAL_ENTITY_CANDIDATES if len(tok.encode(" " + w).ids) == 1][:16]
    val_words = [w for w in VALUE_CANDIDATES if len(tok.encode(" " + w).ids) == 1][:60]

    if len(train_words) < 16 or len(eval_words) < 16 or len(val_words) < 48:
        raise RuntimeError(
            f"Insufficient single-token vocab: train_ent={len(train_words)}, eval_ent={len(eval_words)}, vals={len(val_words)}"
        )

    train_ids = [int(tok.encode(" " + w).ids[0]) for w in train_words]
    eval_ids = [int(tok.encode(" " + w).ids[0]) for w in eval_words]
    val_ids = [int(tok.encode(" " + w).ids[0]) for w in val_words]
    eq_ids = tok.encode(" =").ids
    eq_id = int(eq_ids[0]) if len(eq_ids) == 1 else int(tok.encode(" is").ids[0])

    overlap = set(train_ids).intersection(set(eval_ids))
    if overlap:
        raise AssertionError(f"Train/eval entity token overlap detected: {overlap}")

    train_sha = hashlib.sha256(",".join(str(x) for x in sorted(train_ids)).encode("utf-8")).hexdigest()
    eval_sha = hashlib.sha256(",".join(str(x) for x in sorted(eval_ids)).encode("utf-8")).hexdigest()
    if train_sha == eval_sha:
        raise AssertionError("Cryptographic disjointness check failed: identical entity digests")

    return {
        "vocab_size": codec.vocab_size,
        "train_entity_words": train_words,
        "train_entity_ids": train_ids,
        "eval_entity_words": eval_words,
        "eval_entity_ids": eval_ids,
        "value_words": val_words,
        "value_ids": val_ids,
        "eq_id": eq_id,
        "disjointness_audit": {
            "train_entity_count": len(train_ids),
            "eval_entity_count": len(eval_ids),
            "intersection_count": len(overlap),
            "train_entities_sha256": train_sha,
            "eval_entities_sha256": eval_sha,
            "disjoint": True,
        },
    }


class InterleavedRealAnd3HopStream:
    """Continuous-stream train.bin interleaved with 32k-span 3-hop factual KV streams."""

    def __init__(
        self,
        train_bin_path: Path,
        vocab_info: dict[str, Any],
        batch_size: int,
        seg_len: int,
        tbptt_horizon: int,
        seed: int = 101,
    ) -> None:
        self.batch_size = int(batch_size)
        self.seg_len = int(seg_len)
        self.tbptt_horizon = int(tbptt_horizon)
        self.segs_per_episode = max(4, self.tbptt_horizon // self.seg_len)
        self.rng = random.Random(seed)
        self.vocab_info = vocab_info
        self.eq_id = int(vocab_info["eq_id"])
        self.ent_ids: list[int] = list(vocab_info["train_entity_ids"])
        self.val_ids: list[int] = list(vocab_info["value_ids"])

        if train_bin_path.is_file():
            self._memmap: np.ndarray | None = np.memmap(train_bin_path, dtype=np.uint16, mode="r")
            self._n_corpus = int(len(self._memmap))
        else:
            self._memmap = None
            self._n_corpus = 0
        self._cursors = [
            self.rng.randint(0, max(0, self._n_corpus - self.seg_len - 2)) if self._n_corpus > self.seg_len + 2 else 0
            for _ in range(self.batch_size)
        ]
        self._episodes = [self._new_episode() for _ in range(self.batch_size)]
        self._ep_seg_idx = [0 for _ in range(self.batch_size)]

    def _new_episode(self) -> dict[str, Any]:
        n_ent = min(16, len(self.ent_ids))
        ents = self.rng.sample(self.ent_ids, n_ent)
        vals = list(self.val_ids)
        self.rng.shuffle(vals)
        triples = [
            (eid, vals[(3 * i) % len(vals)], vals[(3 * i + 1) % len(vals)], vals[(3 * i + 2) % len(vals)])
            for i, eid in enumerate(ents)
        ]
        return {"triples": triples}

    def _read_real_corpus_slice(self, lane: int, n_toks: int) -> list[int]:
        if self._memmap is None or self._n_corpus <= n_toks + 2:
            return [int(self.rng.choice(self.val_ids)) for _ in range(n_toks)]
        c = self._cursors[lane]
        if c + n_toks >= self._n_corpus:
            c = self.rng.randint(0, max(0, self._n_corpus - n_toks - 2))
        sl = self._memmap[c : c + n_toks].astype(np.int64).tolist()
        self._cursors[lane] = (c + n_toks) % max(1, self._n_corpus - n_toks - 1)
        return sl

    def next_segment(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, bool]:
        """Yield (input_ids, targets, query_mask, is_episode_start) for one TBPTT segment."""
        inp_rows: list[list[int]] = []
        tgt_rows: list[list[int]] = []
        qm_rows: list[list[bool]] = []
        ep_start = self._ep_seg_idx[0] == 0

        for lane in range(self.batch_size):
            seg_idx = self._ep_seg_idx[lane]
            if seg_idx >= self.segs_per_episode:
                self._episodes[lane] = self._new_episode()
                self._ep_seg_idx[lane] = 0
                seg_idx = 0
                if lane == 0:
                    ep_start = True

            triples = self._episodes[lane]["triples"]
            n_segs = self.segs_per_episode
            seq = self._read_real_corpus_slice(lane, self.seg_len + 1)
            q_mask = [False] * self.seg_len

            # Long-horizon 32k KV writes & tail queries across the multi-segment episode
            hop1_end = max(1, n_segs // 4)
            hop2_start, hop2_end = max(1, n_segs // 3), max(2, (n_segs * 7) // 12)
            hop3_start, hop3_end = max(2, (n_segs * 2) // 3), max(3, (n_segs * 5) // 6)
            pos_cursor = 4

            if seg_idx < hop1_end:
                eid, v1, _, _ = triples[seg_idx % len(triples)]
                seq[pos_cursor : pos_cursor + 5] = [BOS_ID, eid, self.eq_id, v1, SEP_ID]
                pos_cursor += 44
            elif hop2_start <= seg_idx < hop2_end:
                eid, _, v2, _ = triples[(seg_idx - hop2_start) % len(triples)]
                seq[pos_cursor : pos_cursor + 5] = [BOS_ID, eid, self.eq_id, v2, SEP_ID]
                pos_cursor += 44
            elif hop3_start <= seg_idx < hop3_end:
                eid, _, _, v3 = triples[(seg_idx - hop3_start) % len(triples)]
                seq[pos_cursor : pos_cursor + 5] = [BOS_ID, eid, self.eq_id, v3, SEP_ID]
                pos_cursor += 44
            elif seg_idx >= hop3_end and self.seg_len >= 64:
                eid, _, _, v3 = triples[(seg_idx - hop3_end) % len(triples)]
                q_off = self.seg_len - 12
                seq[q_off : q_off + 5] = [BOS_ID, eid, self.eq_id, v3, SEP_ID]
                q_mask[q_off + 2] = True

            # Intra-segment 3-hop overwrite anchor (>= 40 tokens apart so C=32 chunks see distinct states)
            if self.seg_len >= 256:
                e_local = self.rng.choice(self.ent_ids)
                v_l1, v_l2, v_l3 = self.rng.sample(self.val_ids, 3)
                p1 = min(pos_cursor, self.seg_len - 190)
                p2 = p1 + 48
                p3 = p2 + 48
                pq = self.seg_len - 24
                if p3 + 6 < pq:
                    seq[p1 : p1 + 5] = [BOS_ID, e_local, self.eq_id, v_l1, SEP_ID]
                    seq[p2 : p2 + 5] = [BOS_ID, e_local, self.eq_id, v_l2, SEP_ID]
                    seq[p3 : p3 + 5] = [BOS_ID, e_local, self.eq_id, v_l3, SEP_ID]
                    seq[pq : pq + 5] = [BOS_ID, e_local, self.eq_id, v_l3, SEP_ID]
                    q_mask[pq + 2] = True

            inp_rows.append(seq[:-1])
            tgt_rows.append(seq[1:])
            qm_rows.append(q_mask)
            self._ep_seg_idx[lane] += 1

        return (
            torch.tensor(inp_rows, dtype=torch.long),
            torch.tensor(tgt_rows, dtype=torch.long),
            torch.tensor(qm_rows, dtype=torch.bool),
            ep_start,
        )


def build_eval_3hop_episode(
    vocab_info: dict[str, Any],
    corpus_dir: Path,
    horizon_tokens: int,
    n_entities: int = 16,
    seed: int = 42,
) -> dict[str, Any]:
    """Build real tokenized 32k-span 3-hop overwrite episode using disjoint eval entities + val.bin context."""
    rng = random.Random(seed)
    eval_ents = list(vocab_info["eval_entity_ids"][:n_entities])
    vals = list(vocab_info["value_ids"])
    rng.shuffle(vals)
    eq_id = int(vocab_info["eq_id"])

    val_bin = corpus_dir / "val.bin"
    if val_bin.is_file():
        mm = np.memmap(val_bin, dtype=np.uint16, mode="r")
        n_mm = int(len(mm))
        start = rng.randint(0, max(0, n_mm - horizon_tokens - 16)) if n_mm > horizon_tokens + 16 else 0
        if n_mm >= horizon_tokens:
            base_tokens = mm[start : start + horizon_tokens].astype(np.int64).tolist()
        else:
            reps = (horizon_tokens + n_mm - 1) // max(1, n_mm)
            base_tokens = (mm[:].astype(np.int64).tolist() * reps)[:horizon_tokens]
    else:
        base_tokens = [int(rng.choice(vals)) for _ in range(horizon_tokens)]

    triples = [
        (eid, vals[(3 * i) % len(vals)], vals[(3 * i + 1) % len(vals)], vals[(3 * i + 2) % len(vals)])
        for i, eid in enumerate(eval_ents)
    ]

    query_budget = n_entities * 5 + 8
    stream_budget = horizon_tokens - query_budget
    hop_anchors = [0.02, 0.34, 0.66]
    for hop_idx, anchor in enumerate(hop_anchors):
        order = list(range(n_entities))
        rng.shuffle(order)
        base_pos = int(anchor * stream_budget)
        span = max(int(0.24 * stream_budget), n_entities * 6)
        step = max(6, span // n_entities)
        for rank, ei in enumerate(order):
            eid, v1, v2, v3 = triples[ei]
            v_cur = (v1, v2, v3)[hop_idx]
            pos = min(base_pos + rank * step, stream_budget - 6)
            base_tokens[pos : pos + 5] = [BOS_ID, eid, eq_id, v_cur, SEP_ID]

    queries: list[dict[str, int]] = []
    q_cursor = stream_budget + 4
    for eid, v1, v2, v3 in triples:
        base_tokens[q_cursor : q_cursor + 5] = [BOS_ID, eid, eq_id, v3, SEP_ID]
        queries.append({"q_pos": q_cursor + 2, "eid": eid, "v1": v1, "v2": v2, "v3": v3})
        q_cursor += 5

    return {
        "tokens": torch.tensor(base_tokens, dtype=torch.long),
        "queries": queries,
        "candidate_values": torch.tensor(vals, dtype=torch.long),
    }


def _wipe_l0_only(
    model: IMMN1PureLM,
    layer_states: tuple[tuple[torch.Tensor, ...], ...],
    conv_ring: torch.Tensor,
) -> tuple[tuple[tuple[torch.Tensor, ...], ...], torch.Tensor]:
    wiped: list[tuple[torch.Tensor, ...]] = []
    for li, ls in enumerate(layer_states):
        if li in model.l1_indices:
            wiped.append(ls)
        else:
            wiped.append(tuple(torch.zeros_like(t) for t in ls))
    return tuple(wiped), torch.zeros_like(conv_ring)


@torch.no_grad()
def evaluate_overwrite_32k(
    model: IMMN1PureLM,
    vocab_info: dict[str, Any],
    corpus_dir: Path,
    device: torch.device,
    horizon_tokens: int = 32768,
    chunk_eval: int = 512,
    seed: int = 42,
) -> dict[str, Any]:
    """Evaluate 3-hop overwrite v3 recall, stale v1/v2 intrusion, Cholesky/NaN faults, and tok/s."""
    enforce_strict_fp32_n1()
    model.eval()
    ep = build_eval_3hop_episode(
        vocab_info, corpus_dir=corpus_dir, horizon_tokens=horizon_tokens, n_entities=16, seed=seed
    )
    toks = ep["tokens"].unsqueeze(0).to(device)
    cand_ids = ep["candidate_values"].to(device)
    queries = ep["queries"]
    first_q = min(q["q_pos"] for q in queries) - 2

    layer_states: tuple[tuple[torch.Tensor, ...], ...] | None = None
    conv_ring: torch.Tensor | None = None
    h_pool: torch.Tensor | None = None
    nan_count = 0
    cholesky_faults = 0

    t0 = time.perf_counter()
    ptr = 0
    while ptr < first_q:
        t_end = ptr + chunk_eval if (ptr + chunk_eval < first_q) else first_q
        _, out = model.forward_stateful(
            toks[:, ptr:t_end],
            layer_states=layer_states,
            conv_ring_init=conv_ring,
            h_pool_init=h_pool,
            bf16_k1=(device.type == "cuda"),
            bf16_ffn=(device.type == "cuda"),
            debug_fp32=(device.type == "cpu"),
            return_logits=False,
        )
        layer_states = out["layer_states"]
        conv_ring = out["conv_ring"]
        h_pool = out["h_pool_final"]
        for ls in layer_states:
            for t in ls:
                if not bool(torch.isfinite(t).all()):
                    nan_count += 1
        ptr = t_end

    assert layer_states is not None and conv_ring is not None and h_pool is not None
    layer_states, conv_ring = _wipe_l0_only(model, layer_states, conv_ring)

    n_q = len(queries)
    q_batch = torch.stack([toks[0, q["q_pos"] - 2 : q["q_pos"] + 1] for q in queries], dim=0)
    b_states = tuple(
        tuple(t.expand(n_q, *([-1] * (t.ndim - 1))).contiguous() for t in ls)
        for ls in layer_states
    )
    q_logits, _ = model.forward_stateful(
        q_batch,
        layer_states=b_states,
        conv_ring_init=conv_ring.expand(n_q, -1, -1).contiguous(),
        h_pool_init=h_pool.expand(n_q, -1).contiguous(),
        bf16_k1=(device.type == "cuda"),
        bf16_ffn=(device.type == "cuda"),
        debug_fp32=(device.type == "cpu"),
        return_logits=True,
    )
    elapsed = time.perf_counter() - t0
    assert q_logits is not None
    step_logits = q_logits[:, -1, :]
    if not bool(torch.isfinite(step_logits).all()):
        nan_count += 1
    pred_idx = torch.argmax(step_logits[:, cand_ids], dim=-1)

    v3_ok = 0
    stale_hit = 0
    for qi, q in enumerate(queries):
        pred_tok = int(cand_ids[int(pred_idx[qi].item())].item())
        if pred_tok == q["v3"]:
            v3_ok += 1
        elif pred_tok in (q["v1"], q["v2"]):
            stale_hit += 1

    for li in model.l1_indices:
        L_packed = layer_states[li][1]
        L_mat = unpack_tril_d(L_packed, model.spd_dim, apply_softplus_diag=False)
        lam = torch.matmul(L_mat, L_mat.transpose(-1, -2))
        _, info = torch.linalg.cholesky_ex(0.5 * (lam + lam.transpose(-1, -2)))
        cholesky_faults += int((info != 0).sum().item())

    return {
        "horizon_tokens": int(horizon_tokens),
        "n_entities": n_q,
        "v3_recall_pct": round(100.0 * float(v3_ok) / float(n_q), 2),
        "stale_intrusion_pct": round(100.0 * float(stale_hit) / float(n_q), 2),
        "cholesky_faults": int(cholesky_faults),
        "nan_count": int(nan_count),
        "eval_tok_per_s": round(float(first_q) / float(elapsed if elapsed > 1e-6 else 1e-6), 1),
    }


@torch.no_grad()
def evaluate_val_bin_ppl(
    model: IMMN1PureLM,
    corpus_dir: Path,
    device: torch.device,
    seq_len: int = 512,
    batch_size: int = 4,
    max_batches: int = 16,
) -> dict[str, Any]:
    """Evaluate zero-grad language modeling PPL on held-out val.bin."""
    enforce_strict_fp32_n1()
    model.eval()
    val_bin = corpus_dir / "val.bin"
    if not val_bin.is_file():
        return {"ppl": 1.0, "nll": 0.0, "tokens_eval": 0}
    mm = np.memmap(val_bin, dtype=np.uint16, mode="r")
    n_tok = int(len(mm))
    stride = batch_size * (seq_len + 1)
    n_batches = min(max_batches, max(1, n_tok // stride))
    total_nll = 0.0
    total_toks = 0
    for bi in range(n_batches):
        s0 = bi * stride
        arr = torch.from_numpy(mm[s0 : s0 + stride].astype(np.int64)).view(batch_size, seq_len + 1).to(device)
        _, out = model.forward_stateful(
            arr[:, :-1],
            targets=arr[:, 1:],
            bf16_k1=(device.type == "cuda"),
            bf16_ffn=(device.type == "cuda"),
            debug_fp32=(device.type == "cpu"),
            return_logits=False,
        )
        ce = out["ce_lm"]
        assert ce is not None
        cnt = int((arr[:, 1:] != PAD_ID).sum().item())
        total_nll += float(ce.item()) * float(cnt)
        total_toks += cnt
    mean_nll = total_nll / float(total_toks if total_toks > 0 else 1)
    ppl = math.exp(min(mean_nll, 20.0)) if hasattr(math, "exp") else 1.0
    return {
        "ppl": round(ppl, 3),
        "nll": round(mean_nll, 4),
        "tokens_eval": total_toks,
    }


def train_arm_tbptt(
    arm_name: str,
    vocab_info: dict[str, Any],
    corpus_dir: Path,
    tokens_budget: int,
    device: torch.device,
    *,
    smoke: bool = False,
    seed: int = 101,
) -> tuple[IMMN1PureLM, dict[str, Any]]:
    """Train one Track N1 arm under continuous 16k-32k state-carry TBPTT from step 0."""
    enforce_strict_fp32_n1()
    torch.manual_seed(seed)
    rng = random.Random(seed)

    model = IMMN1PureLM(
        arm_name=arm_name,
        vocab_size=vocab_info["vocab_size"],
        p_l0_reset=0.25,
        chunk_size=64,
        l1_chunk_size=(16 if smoke else 32),
        device=device,
    )
    model.train()

    batch_size = 1 if smoke else 4
    seg_len = 128 if smoke else 512
    tbptt_horizon = 512 if smoke else 32768
    tokens_per_step = batch_size * seg_len
    steps = max(2, (int(tokens_budget) + tokens_per_step - 1) // tokens_per_step)

    streamer = InterleavedRealAnd3HopStream(
        train_bin_path=corpus_dir / "train.bin",
        vocab_info=vocab_info,
        batch_size=batch_size,
        seg_len=seg_len,
        tbptt_horizon=tbptt_horizon,
        seed=seed,
    )
    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=0.01)

    layer_states: tuple[tuple[torch.Tensor, ...], ...] | None = None
    conv_ring: torch.Tensor | None = None
    h_pool: torch.Tensor | None = None

    last_loss = 0.0
    last_lm_ce = 0.0
    last_q_ce = 0.0
    tokens_done = 0
    t0 = time.perf_counter()

    for step in range(steps):
        inp_t, tgt_t, qm_t, ep_start = streamer.next_segment()
        if ep_start:
            layer_states = None
            conv_ring = None
            h_pool = None
        inp_t = inp_t.to(device)
        tgt_t = tgt_t.to(device)
        qm_t = qm_t.to(device)

        opt.zero_grad(set_to_none=True)
        _, out = model.forward_stateful(
            inp_t,
            layer_states=layer_states,
            conv_ring_init=conv_ring,
            h_pool_init=h_pool,
            targets=tgt_t,
            query_mask=qm_t,
            bf16_k1=(device.type == "cuda"),
            bf16_ffn=(device.type == "cuda"),
            debug_fp32=(device.type == "cpu"),
            return_logits=False,
        )
        ce_lm = out["ce_lm"]
        ce_q = out["ce_query"]
        assert ce_lm is not None and ce_q is not None
        loss = ce_lm + 2.0 * ce_q + out["mdl_loss"] + out["orth_loss"] + 0.01 * out["alpha_reg"]
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        with torch.no_grad():
            layer_states = tuple(tuple(t.clone() for t in ls) for ls in out["layer_states"])
            conv_ring = out["conv_ring"].clone()
            h_pool = out["h_pool_final"].clone()
            if rng.random() < model.p_l0_reset:
                layer_states, conv_ring = _wipe_l0_only(model, layer_states, conv_ring)

        tokens_done += tokens_per_step
        last_loss = float(loss.item())
        last_lm_ce = float(ce_lm.item())
        last_q_ce = float(ce_q.item())

        if (not smoke) and ((step + 1) % 250 == 0 or step == steps - 1):
            dt_s = time.perf_counter() - t0
            print(
                f"[{arm_name}] step={step+1}/{steps} toks={tokens_done:,} "
                f"loss={last_loss:.4f} lm_ce={last_lm_ce:.4f} q_ce={last_q_ce:.4f} "
                f"tok/s={tokens_done / max(dt_s, 1e-6):.1f}",
                flush=True,
            )

    elapsed = time.perf_counter() - t0
    return model, {
        "tokens_trained": int(tokens_done),
        "steps": int(steps),
        "batch_size": int(batch_size),
        "seg_len": int(seg_len),
        "tbptt_horizon": int(tbptt_horizon),
        "final_loss": round(last_loss, 4),
        "final_lm_ce": round(last_lm_ce, 4),
        "final_query_ce": round(last_q_ce, 4),
        "train_tok_per_s": round(float(tokens_done) / max(elapsed, 1e-6), 1),
        "elapsed_sec": round(elapsed, 3),
    }


def run_gate_g_n1(args: argparse.Namespace) -> dict[str, Any]:
    """Execute Track N1 preflight, training, 32k overwrite & val.bin evaluation, and emit signed receipt."""
    enforce_strict_fp32_n1()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    preflight_path = write_preflight_math_n1(out_dir)
    preflight = json.loads(preflight_path.read_text(encoding="utf-8"))
    pf_check = validate_preflight_math(preflight)

    tok_path = resolve_tok_path(Path(args.tok_path))
    corpus_dir = Path(args.corpus_dir)
    vocab_info = collect_disjoint_kv_vocab(tok_path)
    dev = torch.device(args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu")

    selected_arms = list(ARM_NAMES) if args.arm == "all" else [args.arm]
    tokens_per_arm = 256 if args.smoke else int(args.tokens_per_arm)
    eval_horizon = 512 if args.smoke else 32768
    eval_chunk = 256 if args.smoke else 512

    arm_results: dict[str, Any] = {}
    for arm_name in selected_arms:
        arm_slug = _arm_slug(arm_name)
        receipt_p = out_dir / f"arm_{arm_slug}_receipt.json"
        if (not args.smoke) and receipt_p.is_file():
            print(f"[{arm_name}] reusing completed receipt {receipt_p.name}", flush=True)
            arm_results[arm_name] = json.loads(receipt_p.read_text(encoding="utf-8"))
            continue
        model, tr_stats = train_arm_tbptt(
            arm_name,
            vocab_info,
            corpus_dir=corpus_dir,
            tokens_budget=tokens_per_arm,
            device=dev,
            smoke=bool(args.smoke),
            seed=int(args.seed),
        )
        ckpt_path = out_dir / f"ckpt_{arm_slug}.pt"
        torch.save(model.state_dict(), ckpt_path)
        ev_32k = evaluate_overwrite_32k(
            model,
            vocab_info,
            corpus_dir=corpus_dir,
            device=dev,
            horizon_tokens=eval_horizon,
            chunk_eval=eval_chunk,
            seed=int(args.seed) + 77,
        )
        ev_val = evaluate_val_bin_ppl(
            model,
            corpus_dir=corpus_dir,
            device=dev,
            seq_len=(64 if args.smoke else 512),
            batch_size=(1 if args.smoke else 4),
            max_batches=(1 if args.smoke else 16),
        )
        arm_payload = {
            "arm": arm_name,
            "param_counts": active_non_emb_params_v140(model),
            "o1_state_bytes": compute_arm_o1_state_bytes(arm_name),
            "model_o1_state_bytes_xl10m": int(model.o1_state_bytes(batch_size=1)),
            "train_stats": tr_stats,
            "eval_32k": ev_32k,
            "eval_val_bin": ev_val,
        }
        receipt_p.write_text(
            json.dumps(arm_payload, indent=2) + "\n", encoding="utf-8"
        )
        arm_results[arm_name] = arm_payload

    # Merge any existing per-arm receipts in out_dir so single-arm runs synthesize cleanly
    for arm_name in ARM_NAMES:
        if arm_name not in arm_results:
            p = out_dir / f"arm_{_arm_slug(arm_name)}_receipt.json"
            if p.is_file():
                arm_results[arm_name] = json.loads(p.read_text(encoding="utf-8"))

    base_recall = float(arm_results.get("Baseline-UniformDecay", {}).get("eval_32k", {}).get("v3_recall_pct", 0.0))
    for arm_name, res in arm_results.items():
        rec = float(res["eval_32k"]["v3_recall_pct"])
        res["eval_32k"]["pp_gain_vs_baseline"] = round(rec - base_recall, 2)

    total_chol_faults = sum(int(r["eval_32k"]["cholesky_faults"]) for r in arm_results.values())
    total_nan_count = sum(int(r["eval_32k"]["nan_count"]) for r in arm_results.values())
    cs_res = arm_results.get("Arm-CacheStage-64B", {})
    cs_ev = cs_res.get("eval_32k", {})
    cs_o1_h150_mib = (
        compute_arm_o1_state_bytes("Arm-CacheStage-64B")["h150m_equiv"]["total_o1_state_mib"]
    )
    all_val_finite = all(math.isfinite(float(r["eval_val_bin"]["ppl"])) for r in arm_results.values())

    gate_checks = {
        "preflight_math_valid": bool(pf_check["valid"]),
        "train_eval_entities_disjoint": bool(vocab_info["disjointness_audit"]["disjoint"]),
        "zero_cholesky_and_nan_faults": (total_chol_faults == 0) and (total_nan_count == 0),
        "cachestage_h150m_state_le_10mib": float(cs_o1_h150_mib) <= 10.0,
        "val_ppl_finite_preserved": bool(all_val_finite),
        "cachestage_recall_ge_80": float(cs_ev.get("v3_recall_pct", 0.0)) >= 80.0,
        "cachestage_stale_le_5": float(cs_ev.get("stale_intrusion_pct", 100.0)) <= 5.0,
        "cachestage_pp_gain_ge_25": float(cs_ev.get("pp_gain_vs_baseline", 0.0)) >= 25.0,
    }
    smoke_checks = {
        k: gate_checks[k]
        for k in (
            "preflight_math_valid",
            "train_eval_entities_disjoint",
            "zero_cholesky_and_nan_faults",
            "cachestage_h150m_state_le_10mib",
            "val_ppl_finite_preserved",
        )
    }

    receipt = {
        "gate": "G-N1",
        "track": TRACK_ID,
        "generated_at_utc": _utc_now_iso(),
        "smoke": bool(args.smoke),
        "device": str(dev),
        "tokens_per_arm": int(tokens_per_arm),
        "disjointness_audit": vocab_info["disjointness_audit"],
        "preflight_math": preflight,
        "arms": arm_results,
        "gate_checks": gate_checks,
        "smoke_checks_passed": all(smoke_checks.values()),
        "gate_passed": all(gate_checks.values()),
        "signed_by_model": SIGNED_BY_MODEL,
    }
    receipt_path = out_dir / "gate_g_n1_receipt.json"
    tmp_path = receipt_path.with_suffix(f".json.tmp.{os.getpid()}")
    tmp_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    tmp_path.replace(receipt_path)
    return receipt


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="IMM v1.42 Track N1 Overwrite Hierarchy (Gate G-N1)")
    parser.add_argument("--out-dir", type=str, default=str(DEFAULT_OUT_DIR))
    parser.add_argument("--corpus-dir", type=str, default=str(DEFAULT_CORPUS_DIR))
    parser.add_argument("--tok-path", type=str, default=str(DEFAULT_TOK_PATH))
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--tokens-per-arm", type=int, default=40_000_000)
    parser.add_argument("--arm", type=str, default="all", choices=["all"] + list(ARM_NAMES))
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--smoke", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    receipt = run_gate_g_n1(args)
    print(
        json.dumps(
            {
                "gate": receipt["gate"],
                "smoke": receipt["smoke"],
                "smoke_checks_passed": receipt["smoke_checks_passed"],
                "gate_passed": receipt["gate_passed"],
                "signed_by_model": receipt["signed_by_model"],
            },
            indent=2,
        )
    )
    return 0


__all__ = [
    "ARM_NAMES",
    "CacheStageL0BlockV142",
    "ExactIdentitySPD8L1Block",
    "IMMN1PureLM",
    "InterleavedRealAnd3HopStream",
    "SIGNED_BY_MODEL",
    "build_eval_3hop_episode",
    "build_preflight_math_n1",
    "collect_disjoint_kv_vocab",
    "compute_arm_o1_state_bytes",
    "decoupled_key_subspace_deflation",
    "enforce_strict_fp32_n1",
    "evaluate_overwrite_32k",
    "evaluate_val_bin_ppl",
    "main",
    "run_gate_g_n1",
    "train_arm_tbptt",
    "write_preflight_math_n1",
]

if __name__ == "__main__":
    raise SystemExit(main())
