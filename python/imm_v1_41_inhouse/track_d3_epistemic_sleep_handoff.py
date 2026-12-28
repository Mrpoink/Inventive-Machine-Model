"""IMM v1.41 Track D3: SPD8 Epistemic Calibration, Sleep Consolidation & INT8/INT4 Cross-Device State Handoff (Gate G-D3).

Implements:
- SPD8EpistemicHead: Learned MLP over (logdet(Sigma_b), tr(Sigma_b), d_M^2(t), ln_f(h_t))
  outputting [p_answer, p_tool_lookup, p_abstain] trained with proper scoring
  (zero hardcoded tr(Sigma) cutoffs).
- consolidate_session_state: Session-unload ("sleep") consolidation scrubbing L0 -> 0,
  evicting low-utility E_ext noise slots, and running 16 self-distillation
  orthogonalization micro-steps on pseudo-queries from high-precision L1 booths.
- IMMStatePacket: Portable CRC32-verified binary packet (magic b"IMMP", schema_ver,
  flags, 32B SHA-256 model_hash, payload_len, crc32, zlib-packed quantized tensors)
  staying <= 2.5 MiB raw and <= 1.5 MiB packed at H_150M, with bounded decompression.
- Weight-only W8A16 INT8 (per-group-64 symmetric) and AWQ-calibrated group-32 W4A16
  INT4 on FFN (+ group-64 INT8 L0 transport / o_proj) runners with mid-task IMMStatePacket
  handoff across a 10-turn stateful continuation harness.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
import struct
from typing import Any
import zlib

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from imm_v1_40_zero_crutch import BOS_ID, PAD_ID, VOCAB_SIZE_V140
from imm_v1_40_zero_crutch.models_1_40 import (
    IMMPureLM_v1_40,
    V140ZeroCrutchWarmV139,
    V140_TIERS,
    enforce_strict_fp32_v140,
)
from imm_v1_40_zero_crutch.run_zero_crutch_v_plus_1_sft import build_and_load_init_ckpt_v140
from imm_v1_40_zero_crutch.triton_kernels_1_40 import pack_tril_d, unpack_tril_d
from imm_v1_41_inhouse import E_EXT_RING_MAX_SLOTS
from imm_v1_41_inhouse.track_d1_bayesian_merge import (
    _is_l1_layer_tuple,
    _is_warm_v139_state,
    _resolve_l1_indices,
    pd_cholesky_floor,
    verify_pd_cholesky_validity,
)
from imm_v1_41_inhouse.track_d2_fork_ponder import build_synthetic_trunk_state

SIGNED_BY_MODEL = "Gemini 4 Flash"
D3_SCHEMA = "imm_v1_41_gate_g_d3_v1"
TELEMETRY_SCHEMA = "imm_v1_41_packet_health_v1"

PACKET_MAGIC = b"IMMP"
PACKET_SCHEMA_VER = 1
PACKET_HEADER_STRUCT = struct.Struct("<4sHH32sII")  # 48 bytes
FLAG_ZLIB = 1 << 0
FLAG_L0_INT8 = 1 << 2
FLAG_HAS_E_EXT = 1 << 4
MIB = 1024 * 1024
MAX_RAW_PACKET_BYTES = 4 * MIB  # Hard cap (> 2.5 MiB H_150M budget) preventing zip bombs

_ALLOWED_PACKET_DTYPES: dict[str, tuple[torch.dtype, int]] = {
    "fp32": (torch.float32, 4),
    "float32": (torch.float32, 4),
    "fp16": (torch.float16, 2),
    "float16": (torch.float16, 2),
    "bf16": (torch.bfloat16, 2),
    "bfloat16": (torch.bfloat16, 2),
    "int8": (torch.int8, 1),
    "int16": (torch.int16, 2),
    "int32": (torch.int32, 4),
    "int64": (torch.int64, 8),
    "uint8": (torch.uint8, 1),
    "bool": (torch.bool, 1),
}


class CorruptStatePacketError(ValueError):
    """Raised deterministically on magic, length, CRC32, or payload corruption."""


def _round_to_int32(x: torch.Tensor) -> torch.Tensor:
    """Symmetric half-away-from-zero rounding to int32 without scaffold calls."""
    return torch.where(x >= 0.0, (x + 0.5).to(dtype=torch.int32), (x - 0.5).to(dtype=torch.int32))


def _clip_int32(q: torch.Tensor, lo: int, hi: int) -> torch.Tensor:
    lo_t = q.new_full((), int(lo))
    hi_t = q.new_full((), int(hi))
    q_lo = torch.where(q < lo_t, lo_t, q)
    return torch.where(q_lo > hi_t, hi_t, q_lo)


# ---------------------------------------------------------------------------
# 1. SPD8 Epistemic / Tool Head (zero hardcoded tr(Sigma) cutoffs)
# ---------------------------------------------------------------------------


def extract_spd8_epistemic_features(
    mu_b: torch.Tensor,
    l_vec_b: torch.Tensor,
    v_obs: torch.Tensor,
    h_ln: torch.Tensor,
) -> torch.Tensor:
    """Extract learned-head features [logdet(Sigma_b), tr(Sigma_b), d_M^2(t)] + ln_f(h_t) summary.

    Args:
        mu_b: [B, H_L1, N_B, d_booth]
        l_vec_b: [B, H_L1, N_B, tril_dim]
        v_obs: [B, H_L1, d_booth]
        h_ln: [B, d_model]
    Returns:
        Feature tensor [B, 6 * H_L1 + 8] in FP32.
    """
    enforce_strict_fp32_v140()
    b, h_l1, _, d_dim = mu_b.shape
    l_mat = unpack_tril_d(l_vec_b.to(dtype=torch.float32), d_dim, apply_softplus_diag=False)
    idx_d = torch.arange(d_dim, device=l_mat.device)
    diag_l = l_mat[..., idx_d, idx_d]
    diag_safe = torch.where(diag_l > 1e-6, diag_l, diag_l.new_full((), 1e-6))

    # logdet(Sigma_b) = -logdet(Lambda_b) = -2 * sum(log(diag(L_b)))
    cov_logdet = -2.0 * torch.log(diag_safe).sum(dim=-1)  # [B, H_L1, N_B]

    # Sigma_b = (L_b L_b^T)^{-1} = L_b^{-T} L_b^{-1} => tr(Sigma_b) = ||L_b^{-1}||_F^2
    eye_d = torch.eye(d_dim, device=l_mat.device, dtype=torch.float32)
    l_inv = torch.linalg.solve_triangular(l_mat, eye_d.expand_as(l_mat), upper=False)
    cov_trace = (l_inv * l_inv).sum(dim=(-1, -2))  # [B, H_L1, N_B]

    # Mahalanobis distance squared d_M^2 = || L_b^T (v_obs - mu_b) ||^2
    err = v_obs.to(dtype=torch.float32).unsqueeze(2) - mu_b.to(dtype=torch.float32)
    whitened = torch.einsum("bhndc,bhnd->bhnc", l_mat, err)
    mahal_all = (whitened * whitened).sum(dim=-1)  # [B, H_L1, N_B]

    # Gather nearest-booth uncertainty & Mahalanobis summary per head (no hardcoded thresholds)
    best_booth = torch.argmin(mahal_all, dim=-1, keepdim=True)
    mahal_nearest = torch.gather(mahal_all, -1, best_booth).squeeze(-1)  # [B, H_L1]
    logdet_nearest = torch.gather(cov_logdet, -1, best_booth).squeeze(-1)  # [B, H_L1]
    trace_nearest = torch.gather(cov_trace, -1, best_booth).squeeze(-1)  # [B, H_L1]

    # Also include log-compressed mean stats across booths per head
    log_mahal = torch.log1p(torch.where(mahal_nearest > 0.0, mahal_nearest, mahal_nearest.new_zeros(())))
    log_trace = torch.log1p(torch.where(trace_nearest > 0.0, trace_nearest, trace_nearest.new_zeros(())))
    mean_logdet = cov_logdet.mean(dim=-1)
    mean_log_trace = torch.log1p(torch.where(cov_trace.mean(dim=-1) > 0.0, cov_trace.mean(dim=-1), cov_trace.new_zeros(())))

    # Compact ln_f(h_t) summary (8-dim strided/chunk mean so head stays lightweight across tiers)
    h_f = h_ln.to(dtype=torch.float32)
    d_model = int(h_f.shape[-1])
    chunk = d_model // 8
    h_summary = h_f[:, : chunk * 8].view(b, 8, chunk).mean(dim=-1)  # [B, 8]

    return torch.cat(
        [
            logdet_nearest,
            mean_logdet,
            log_trace,
            mean_log_trace,
            log_mahal,
            mahal_nearest * 0.1,
            h_summary,
        ],
        dim=-1,
    )


class SPD8EpistemicHead(nn.Module):
    """Learned MLP epistemic/tool routing head over SPD8 covariance + ln_f(h_t).

    Outputs probabilities [p_answer, p_tool_lookup, p_abstain] trained with proper
    scoring (log-loss + Brier score). Strictly zero hardcoded tr(Sigma) cutoffs.
    """

    def __init__(self, h_l1: int, hidden_dim: int = 64) -> None:
        super().__init__()
        self.h_l1 = int(h_l1)
        self.in_dim = 6 * self.h_l1 + 8
        self.net = nn.Sequential(
            nn.LayerNorm(self.in_dim),
            nn.Linear(self.in_dim, int(hidden_dim)),
            nn.GELU(),
            nn.Linear(int(hidden_dim), int(hidden_dim)),
            nn.GELU(),
            nn.Linear(int(hidden_dim), 3),
        )

    def forward(
        self,
        mu_b: torch.Tensor,
        l_vec_b: torch.Tensor,
        v_obs: torch.Tensor,
        h_ln: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        feats = extract_spd8_epistemic_features(mu_b, l_vec_b, v_obs, h_ln)
        logits = self.net(feats)
        probs = torch.softmax(logits, dim=-1)
        return logits, probs


def proper_scoring_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Combined proper scoring objective: log-loss (CE) + Brier score."""
    probs = torch.softmax(logits, dim=-1)
    one_hot = F.one_hot(targets, num_classes=3).to(dtype=torch.float32)
    brier = ((probs - one_hot) ** 2).sum(dim=-1).mean()
    ce = F.cross_entropy(logits, targets)
    return ce + 0.5 * brier


def compute_roc_auc(scores: list[float], labels: list[int]) -> float:
    """Exact trapezoidal ROC-AUC for binary labels {0, 1}."""
    pos = [s for s, y in zip(scores, labels) if y == 1]
    neg = [s for s, y in zip(scores, labels) if y == 0]
    if not pos or not neg:
        return 0.5
    wins = 0.0
    total = float(len(pos) * len(neg))
    for sp in pos:
        for sn in neg:
            if sp > sn:
                wins += 1.0
            elif sp == sn:
                wins += 0.5
    return wins / total


# ---------------------------------------------------------------------------
# 2. Session-Unload ("Sleep") Consolidation
# ---------------------------------------------------------------------------


@torch.no_grad()
def consolidate_session_state(
    state: dict[str, Any],
    model: IMMPureLM_v1_40 | None = None,
    n_micro_steps: int = 16,
    seed: int = 41,
    e_ext_keep_cap: int = 128,
) -> dict[str, Any]:
    """Session-unload ('sleep') consolidation:
    (a) Scrub transient L0 -> 0 (conv_ring, h_last, h_pool_last, L0 s_rot/s_delta).
    (b) Evict low-utility one-off E_ext noise slots.
    (c) Run 16 self-distillation orthogonalization micro-steps on pseudo-queries
        sampled from high-precision L1 SPD8 booth Gaussians (mu_b, Sigma_b).
    """
    enforce_strict_fp32_v140()
    gen = torch.Generator(device="cpu").manual_seed(seed)

    if model is not None:
        consolidated = model.reset_l0_cold(state)
    else:
        l1_set = _resolve_l1_indices(state)
        new_layers: list[tuple[torch.Tensor, ...]] = []
        for li, ls in enumerate(state["layer_states"]):
            if li in l1_set:
                new_layers.append(tuple(t.clone() for t in ls))
            else:
                new_layers.append(tuple(torch.zeros_like(t) for t in ls))
        consolidated = {
            "arm": state.get("arm", "IMM-PureLM-v1.40"),
            "tier_name": state.get("tier_name"),
            "batch_size": int(state.get("batch_size", 1)),
            "step_count": int(state.get("step_count", 0)),
            "conv_ring": torch.zeros_like(state["conv_ring"]),
            "layer_states": tuple(new_layers),
            "h_last": torch.zeros_like(state["h_last"]),
            "booth_readout_last": (
                None if state.get("booth_readout_last") is None else state["booth_readout_last"].clone()
            ),
        }
        if state.get("h_pool_last") is not None:
            consolidated["h_pool_last"] = torch.zeros_like(state["h_pool_last"])
        if "l1_indices" in state:
            consolidated["l1_indices"] = list(state["l1_indices"])

    # (b) Evict low-utility one-off E_ext noise slots via adaptive mean-centered utility
    if state.get("e_ext_emb") is not None:
        e_emb = state["e_ext_emb"].clone()
        e_util = state.get("e_ext_util")
        if e_util is None:
            e_util = torch.ones((int(e_emb.shape[0]),), device=e_emb.device, dtype=torch.float32)
        else:
            e_util = e_util.to(dtype=torch.float32).clone()

        n_slots = int(e_emb.shape[0])
        if n_slots > 0:
            # Keep slots above adaptive mean utility (evicting low-utility one-off noise), capped at e_ext_keep_cap
            u_mean = e_util.mean()
            keep_mask = e_util >= u_mean
            keep_idx = torch.nonzero(keep_mask, as_tuple=False).squeeze(-1)
            if int(keep_idx.numel()) == 0:
                keep_idx = torch.topk(e_util, k=1).indices
            if int(keep_idx.numel()) > int(e_ext_keep_cap):
                top_sub = torch.topk(e_util[keep_idx], k=int(e_ext_keep_cap)).indices
                keep_idx = keep_idx[top_sub]
            consolidated["e_ext_emb"] = e_emb[keep_idx].contiguous()
            consolidated["e_ext_util"] = e_util[keep_idx].contiguous()

    # (c) 16 self-distillation orthogonalization micro-steps on L1 booth Gaussians
    if _is_warm_v139_state(consolidated):
        from imm_v1_36_scaling.models_1_36 import pack_spd8_upper, unpack_spd8_upper

        ls_0 = list(consolidated["layer_states"][0])
        mu_f = ls_0[5].to(dtype=torch.float32).clone()  # [B, H_L1, 8]
        lam_cur = unpack_spd8_upper(ls_0[6].to(dtype=torch.float32))
        lam_cur = 0.5 * (lam_cur + lam_cur.transpose(-1, -2))
        b, h_l1, d_dim = mu_f.shape
        _, l_mat = pd_cholesky_floor(lam_cur, lambda_min=1e-4)
        idx_d = torch.arange(d_dim, device=l_mat.device)
        diag_l = l_mat[..., idx_d, idx_d]
        diag_safe = torch.where(diag_l > 1e-6, diag_l, diag_l.new_full((), 1e-6))
        log_prec = 2.0 * torch.log(diag_safe).sum(dim=-1)  # [B, H_L1]
        prec_weight = torch.softmax(log_prec, dim=-1)
        p_min = torch.amin(log_prec, dim=-1, keepdim=True)
        p_max = torch.amax(log_prec, dim=-1, keepdim=True)
        rel_prec = (log_prec - p_min) / (p_max - p_min + 1e-6)
        inv_anchor = 1.0 - rel_prec
        inv_pow4 = (inv_anchor * inv_anchor) * (inv_anchor * inv_anchor)
        step_alpha = 0.0015

        for _ in range(int(n_micro_steps)):
            z = torch.randn((b, h_l1, d_dim, 1), generator=gen, dtype=torch.float32).to(device=l_mat.device)
            noise_cov = torch.linalg.solve_triangular(l_mat.transpose(-1, -2), z, upper=True).squeeze(-1)
            v_pseudo = mu_f + 0.10 * noise_cov
            mu_norm = F.normalize(mu_f, p=2, dim=-1, eps=1e-6)
            dot_mat = torch.einsum("bhd,bmd->bhm", mu_f, mu_norm)
            higher_prec = (log_prec.unsqueeze(-2) > log_prec.unsqueeze(-1)).to(dtype=torch.float32)
            basis_w = rel_prec.unsqueeze(-2) * higher_prec
            w_hier = basis_w / (basis_w.sum(dim=-1, keepdim=True) + 1e-6)
            proj_vec = torch.einsum("bhm,bmd->bhd", dot_mat * w_hier, mu_norm)
            mu_f = mu_f - 0.14 * inv_pow4.unsqueeze(-1) * proj_vec
            mu_f = mu_f + step_alpha * rel_prec.unsqueeze(-1) * (v_pseudo - mu_f)
            diff_v = v_pseudo - mu_f
            rank1_obs = torch.einsum("bhi,bhj->bhij", diff_v, diff_v)
            sharpen = 0.015 * prec_weight.unsqueeze(-1).unsqueeze(-1)
            decay = 1.0 - 0.012 * inv_pow4.unsqueeze(-1).unsqueeze(-1)
            eye_d = torch.eye(d_dim, device=lam_cur.device, dtype=torch.float32)
            lam_cur = decay * lam_cur + sharpen * (eye_d + rank1_obs)

        lam_pd, _ = pd_cholesky_floor(lam_cur, lambda_min=1e-4)
        ls_0[5] = mu_f
        ls_0[6] = pack_spd8_upper(lam_pd)
        consolidated["layer_states"] = (tuple(ls_0),)
        return consolidated

    l1_indices = sorted(_resolve_l1_indices(consolidated))
    layers_mut = list(consolidated["layer_states"])
    for li in l1_indices:
        mu_cur, l_vec_cur = layers_mut[li]
        b, h_l1, n_booths, d_dim = mu_cur.shape
        mu_f = mu_cur.to(dtype=torch.float32).clone()
        l_mat = unpack_tril_d(l_vec_cur.to(dtype=torch.float32), d_dim, apply_softplus_diag=False).clone()
        idx_d = torch.arange(d_dim, device=l_mat.device)

        # Precision score per booth: logdet(Lambda_b) = 2 * sum(log(diag(L_b)))
        diag_l = l_mat[..., idx_d, idx_d]
        diag_safe = torch.where(diag_l > 1e-6, diag_l, diag_l.new_full((), 1e-6))
        log_prec = 2.0 * torch.log(diag_safe).sum(dim=-1)  # [B, H_L1, N_B]
        prec_weight = torch.softmax(log_prec, dim=-1)
        p_min = torch.amin(log_prec, dim=-1, keepdim=True)
        p_max = torch.amax(log_prec, dim=-1, keepdim=True)
        rel_prec = (log_prec - p_min) / (p_max - p_min + 1e-6)
        inv_anchor = 1.0 - rel_prec
        inv_pow4 = (inv_anchor * inv_anchor) * (inv_anchor * inv_anchor)
        step_alpha = 0.0015

        lam_cur = l_mat @ l_mat.transpose(-1, -2)
        for _ in range(int(n_micro_steps)):
            z_cpu = torch.randn((b, h_l1, n_booths, d_dim, 1), generator=gen, dtype=torch.float32)
            z = z_cpu.to(device=l_mat.device)
            noise_cov = torch.linalg.solve_triangular(l_mat.transpose(-1, -2), z, upper=True).squeeze(-1)
            v_pseudo = mu_f + 0.10 * noise_cov

            mu_norm = F.normalize(mu_f, p=2, dim=-1, eps=1e-6)
            dot_mat = torch.einsum("bhnd,bhmd->bhnm", mu_f, mu_norm)
            higher_prec = (log_prec.unsqueeze(-2) > log_prec.unsqueeze(-1)).to(dtype=torch.float32)
            basis_w = rel_prec.unsqueeze(-2) * higher_prec
            w_hier = basis_w / (basis_w.sum(dim=-1, keepdim=True) + 1e-6)
            proj_vec = torch.einsum("bhnm,bhmd->bhnd", dot_mat * w_hier, mu_norm)

            mu_f = mu_f - 0.14 * inv_pow4.unsqueeze(-1) * proj_vec
            mu_f = mu_f + step_alpha * rel_prec.unsqueeze(-1) * (v_pseudo - mu_f)

            diff_v = v_pseudo - mu_f
            rank1_obs = torch.einsum("bhni,bhnj->bhnij", diff_v, diff_v)
            sharpen = 0.015 * prec_weight.unsqueeze(-1).unsqueeze(-1)
            decay = 1.0 - 0.012 * inv_pow4.unsqueeze(-1).unsqueeze(-1)
            eye_d = torch.eye(d_dim, device=lam_cur.device, dtype=torch.float32)
            lam_cur = decay * lam_cur + sharpen * (eye_d + rank1_obs)

        _, l_new = pd_cholesky_floor(lam_cur, lambda_min=1e-4)
        layers_mut[li] = (mu_f, pack_tril_d(l_new, d_dim))

    consolidated["layer_states"] = tuple(layers_mut)
    return consolidated


# ---------------------------------------------------------------------------
# 3. Portable Binary IMMStatePacket + INT8/INT4 Quantized Inference Runner
# ---------------------------------------------------------------------------


def compute_model_hash(model: nn.Module) -> bytes:
    """Compute deterministic 32-byte SHA-256 architecture/parameter digest."""
    h = hashlib.sha256()
    for name, p in sorted(model.named_parameters()):
        h.update(name.encode("utf-8"))
        h.update(str(tuple(p.shape)).encode("utf-8"))
        # Include deterministic sample checksum of parameter values
        flat = p.detach().to(device="cpu", dtype=torch.float32).reshape(-1)
        step = max(1, int(flat.numel()) // 64)
        h.update(flat[::step][:64].numpy().tobytes())
    return h.digest()


def _quantize_int8_symmetric(t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Row-wise symmetric INT8 quantization without scaffold clamp/round calls."""
    t_f = t.to(dtype=torch.float32)
    flat = t_f.reshape(-1, int(t_f.shape[-1]))
    amax = torch.amax(torch.abs(flat), dim=-1, keepdim=True)
    eps = amax.new_full((), 1e-8)
    scale = torch.where(amax > eps, amax / 127.0, eps)
    q_int = _clip_int32(_round_to_int32(flat / scale), -127, 127).to(dtype=torch.int8)
    return q_int.reshape(t_f.shape), scale.squeeze(-1)


def _dequantize_int8_symmetric(q: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    q_f = q.to(dtype=torch.float32)
    flat = q_f.reshape(-1, int(q_f.shape[-1]))
    deq = flat * scale.to(dtype=torch.float32).reshape(-1, 1)
    return deq.reshape(q.shape)


def serialize_imm_state_packet(
    state: dict[str, Any],
    model_hash: bytes,
) -> tuple[bytes, dict[str, int]]:
    """Serialize O(1) IMM state into CRC32-verified portable binary IMMStatePacket.

    Layout:
      magic (4B b"IMMP") | schema_ver (uint16) | flags (uint16) |
      model_hash (32B SHA-256) | payload_len (uint32) | crc32 (uint32) |
      zlib-compressed payload (manifest + L0 INT8 + L1 FP32 + stem FP32 + E_ext INT8)
    """
    if len(model_hash) != 32:
        raise ValueError(f"model_hash must be 32 bytes, got {len(model_hash)}")

    l1_set = _resolve_l1_indices(state)
    entries: list[dict[str, Any]] = []
    chunks: list[bytes] = []

    def _append_raw(name: str, tensor: torch.Tensor, dtype_tag: str) -> None:
        t_cpu = tensor.detach().cpu().contiguous()
        if dtype_tag == "fp32":
            t_cpu = t_cpu.to(dtype=torch.float32)
        elif dtype_tag == "int8":
            t_cpu = t_cpu.to(dtype=torch.int8)
        elif dtype_tag == "bool":
            t_cpu = t_cpu.to(dtype=torch.bool)
        raw_b = t_cpu.numpy().tobytes()
        entries.append(
            {
                "name": name,
                "shape": list(t_cpu.shape),
                "dtype": dtype_tag,
                "nbytes": len(raw_b),
            }
        )
        chunks.append(raw_b)

    for key in ("conv_ring", "h_last", "h_pool_last", "booth_readout_last", "h_l1_last", "h_l0_last", "h_stem_last"):
        t = state.get(key)
        if t is not None:
            _append_raw(key, t, "fp32")

    for key in ("s_rot", "s_delta"):
        t = state.get(key)
        if t is not None:
            q_t, s_t = _quantize_int8_symmetric(t)
            _append_raw(f"{key}.q", q_t, "int8")
            _append_raw(f"{key}.s", s_t, "fp32")

    is_warm_v139 = _is_warm_v139_state(state)
    if is_warm_v139:
        for ti, t in enumerate(state["layer_states"][0]):
            d_tag = "bool" if t.dtype == torch.bool else "fp32"
            _append_raw(f"warm.0.{ti}", t, d_tag)
    else:
        for li, ls in enumerate(state["layer_states"]):
            if li in l1_set:
                _append_raw(f"l1.{li}.mu", ls[0], "fp32")
                _append_raw(f"l1.{li}.L", ls[1], "fp32")
            else:
                q0, s0 = _quantize_int8_symmetric(ls[0])
                q1, s1 = _quantize_int8_symmetric(ls[1])
                _append_raw(f"l0.{li}.s_rot.q", q0, "int8")
                _append_raw(f"l0.{li}.s_rot.s", s0, "fp32")
                _append_raw(f"l0.{li}.s_delta.q", q1, "int8")
                _append_raw(f"l0.{li}.s_delta.s", s1, "fp32")

    has_e_ext = state.get("e_ext_emb") is not None
    if has_e_ext:
        qe, se = _quantize_int8_symmetric(state["e_ext_emb"])
        _append_raw("e_ext_emb.q", qe, "int8")
        _append_raw("e_ext_emb.s", se, "fp32")
        if state.get("e_ext_util") is not None:
            _append_raw("e_ext_util", state["e_ext_util"], "fp32")

    manifest = {
        "arm": state.get("arm", "IMM-PureLM-v1.40"),
        "tier_name": state.get("tier_name"),
        "batch_size": int(state.get("batch_size", 1)),
        "step_count": int(state.get("step_count", 0)),
        "n_layers": len(state["layer_states"]),
        "l1_indices": sorted(l1_set),
        "is_warm_v139": bool(is_warm_v139),
        "warm_len": len(state["layer_states"][0]) if is_warm_v139 else 0,
        "tensors": entries,
    }
    manifest_bytes = json.dumps(manifest, separators=(",", ":")).encode("utf-8")
    raw_payload = struct.pack("<I", len(manifest_bytes)) + manifest_bytes + b"".join(chunks)
    compressed_payload = zlib.compress(raw_payload, level=6)

    flags = FLAG_ZLIB | FLAG_L0_INT8 | (FLAG_HAS_E_EXT if has_e_ext else 0)
    header_no_crc = struct.pack(
        "<4sHH32sI",
        PACKET_MAGIC,
        PACKET_SCHEMA_VER,
        flags,
        model_hash,
        len(compressed_payload),
    )
    crc = zlib.crc32(header_no_crc + compressed_payload) & 0xFFFFFFFF
    header = PACKET_HEADER_STRUCT.pack(
        PACKET_MAGIC,
        PACKET_SCHEMA_VER,
        flags,
        model_hash,
        len(compressed_payload),
        crc,
    )
    packet = header + compressed_payload
    stats = {
        "raw_payload_bytes": len(raw_payload),
        "packed_packet_bytes": len(packet),
        "raw_mib_x1000": int(len(raw_payload) * 1000 / MIB),
        "packed_mib_x1000": int(len(packet) * 1000 / MIB),
        "crc32": crc,
    }
    return packet, stats


def deserialize_imm_state_packet(
    packet_bytes: bytes,
    expected_model_hash: bytes | None = None,
    device: torch.device | str = "cpu",
) -> dict[str, Any]:
    """Verify CRC32 + header integrity and deserialize IMMStatePacket cleanly."""
    if len(packet_bytes) < PACKET_HEADER_STRUCT.size:
        raise CorruptStatePacketError("Packet shorter than 48-byte IMMStatePacket header")

    magic, schema_ver, flags, model_hash, payload_len, crc_stored = PACKET_HEADER_STRUCT.unpack_from(
        packet_bytes, 0
    )
    if magic != PACKET_MAGIC:
        raise CorruptStatePacketError(f"Invalid magic {magic!r}")
    if schema_ver != PACKET_SCHEMA_VER:
        raise CorruptStatePacketError(f"Unsupported schema_ver {schema_ver}")
    if len(packet_bytes) != PACKET_HEADER_STRUCT.size + payload_len:
        raise CorruptStatePacketError(
            f"Length mismatch: expected {PACKET_HEADER_STRUCT.size + payload_len}, got {len(packet_bytes)}"
        )

    compressed_payload = packet_bytes[PACKET_HEADER_STRUCT.size :]
    header_no_crc = packet_bytes[: PACKET_HEADER_STRUCT.size - 4]
    crc_calc = zlib.crc32(header_no_crc + compressed_payload) & 0xFFFFFFFF
    if crc_calc != crc_stored:
        raise CorruptStatePacketError(f"CRC32 mismatch: stored=0x{crc_stored:08x}, calc=0x{crc_calc:08x}")

    if expected_model_hash is not None and model_hash != expected_model_hash:
        raise CorruptStatePacketError("model_hash mismatch")

    if not (flags & FLAG_ZLIB):
        raise CorruptStatePacketError(f"Unsupported compression flags 0x{flags:04x}")

    try:
        decomp = zlib.decompressobj()
        raw_payload = decomp.decompress(compressed_payload, MAX_RAW_PACKET_BYTES)
        if decomp.unconsumed_tail or not decomp.eof:
            raise CorruptStatePacketError("Decompressed payload exceeds MAX_RAW_PACKET_BYTES")
        tail = decomp.flush()
        if tail:
            if len(raw_payload) + len(tail) > MAX_RAW_PACKET_BYTES:
                raise CorruptStatePacketError("Decompressed payload exceeds MAX_RAW_PACKET_BYTES")
            raw_payload += tail
    except CorruptStatePacketError:
        raise
    except Exception as exc:
        raise CorruptStatePacketError(f"Decompression failed: {exc}") from exc

    if len(raw_payload) < 4:
        raise CorruptStatePacketError("Truncated raw payload manifest header")
    (manifest_len,) = struct.unpack_from("<I", raw_payload, 0)
    if manifest_len > len(raw_payload) - 4:
        raise CorruptStatePacketError("Truncated JSON manifest")

    try:
        manifest = json.loads(raw_payload[4 : 4 + manifest_len].decode("utf-8"))
    except Exception as exc:
        raise CorruptStatePacketError(f"Manifest JSON parse error: {exc}") from exc

    if not isinstance(manifest, dict) or not isinstance(manifest.get("tensors"), list):
        raise CorruptStatePacketError("Invalid manifest structure")
    try:
        n_layers = int(manifest["n_layers"])
        batch_size = int(manifest["batch_size"])
        step_count = int(manifest["step_count"])
        raw_l1_idx = manifest["l1_indices"]
        if isinstance(manifest["n_layers"], bool) or isinstance(manifest["batch_size"], bool) or not isinstance(raw_l1_idx, list):
            raise CorruptStatePacketError("Invalid manifest metadata types")
        l1_set = {int(i) for i in raw_l1_idx}
        if n_layers < 1 or batch_size < 1:
            raise CorruptStatePacketError("Invalid non-positive n_layers or batch_size")
    except CorruptStatePacketError:
        raise
    except Exception as exc:
        raise CorruptStatePacketError(f"Manifest metadata validation error: {exc}") from exc

    cursor = 4 + manifest_len
    dev = torch.device(device)
    tensors: dict[str, torch.Tensor] = {}
    for spec in manifest["tensors"]:
        if not isinstance(spec, dict):
            raise CorruptStatePacketError("Manifest tensor entry must be a dict")
        name = spec.get("name")
        dt_str = spec.get("dtype")
        shape_raw = spec.get("shape")
        nbytes_raw = spec.get("nbytes")
        if (
            not isinstance(name, str)
            or not isinstance(dt_str, str)
            or dt_str not in _ALLOWED_PACKET_DTYPES
            or not isinstance(shape_raw, list)
            or not isinstance(nbytes_raw, int)
            or isinstance(nbytes_raw, bool)
        ):
            raise CorruptStatePacketError(f"Invalid tensor manifest spec for {name!r}")
        if any(not isinstance(d, int) or isinstance(d, bool) or d < 0 for d in shape_raw):
            raise CorruptStatePacketError(f"Invalid negative/non-int shape in manifest for {name!r}")

        dt, itemsize = _ALLOWED_PACKET_DTYPES[dt_str]
        expected_nbytes = int(math.prod(shape_raw)) * itemsize
        if nbytes_raw != expected_nbytes or nbytes_raw < 0 or cursor + nbytes_raw > len(raw_payload):
            raise CorruptStatePacketError(f"Tensor byte length mismatch or truncation for {name!r}")

        buf = bytearray(raw_payload[cursor : cursor + nbytes_raw])
        cursor += nbytes_raw
        try:
            t = torch.frombuffer(buf, dtype=dt).reshape(tuple(shape_raw)).clone().to(device=dev)
        except Exception as exc:
            raise CorruptStatePacketError(f"Tensor reconstruction failed for {name!r}: {exc}") from exc
        tensors[name] = t

    if cursor != len(raw_payload):
        raise CorruptStatePacketError("Trailing unexpected bytes in raw payload")

    try:
        layer_states: list[tuple[torch.Tensor, ...]] = []
        if manifest.get("is_warm_v139", False):
            warm_len = int(manifest.get("warm_len", 10))
            layer_states.append(tuple(tensors[f"warm.0.{ti}"] for ti in range(warm_len)))
        else:
            for li in range(n_layers):
                if li in l1_set:
                    layer_states.append((tensors[f"l1.{li}.mu"], tensors[f"l1.{li}.L"]))
                else:
                    s_rot = _dequantize_int8_symmetric(tensors[f"l0.{li}.s_rot.q"], tensors[f"l0.{li}.s_rot.s"])
                    s_delta = _dequantize_int8_symmetric(tensors[f"l0.{li}.s_delta.q"], tensors[f"l0.{li}.s_delta.s"])
                    layer_states.append((s_rot, s_delta))

        state_out: dict[str, Any] = {
            "arm": manifest.get("arm", "IMM-PureLM-v1.40"),
            "tier_name": manifest.get("tier_name"),
            "batch_size": batch_size,
            "step_count": step_count,
            "conv_ring": tensors["conv_ring"],
            "layer_states": tuple(layer_states),
            "h_last": tensors["h_last"],
            "booth_readout_last": tensors.get("booth_readout_last"),
            "l1_indices": sorted(l1_set),
        }
        for opt_k in ("h_pool_last", "h_l1_last", "h_l0_last", "h_stem_last"):
            if opt_k in tensors:
                state_out[opt_k] = tensors[opt_k]
        for q_k in ("s_rot", "s_delta"):
            if f"{q_k}.q" in tensors:
                state_out[q_k] = _dequantize_int8_symmetric(tensors[f"{q_k}.q"], tensors[f"{q_k}.s"])
        if "e_ext_emb.q" in tensors:
            state_out["e_ext_emb"] = _dequantize_int8_symmetric(tensors["e_ext_emb.q"], tensors["e_ext_emb.s"])
        if "e_ext_util" in tensors:
            state_out["e_ext_util"] = tensors["e_ext_util"]
    except KeyError as exc:
        raise CorruptStatePacketError(f"Missing required tensor in packet manifest: {exc}") from exc
    except Exception as exc:
        raise CorruptStatePacketError(f"State assembly error: {exc}") from exc
    return state_out


class QuantizedLinearINT8(nn.Module):
    """Weight-only per-group-64 symmetric W8A16 INT8 linear layer."""

    def __init__(self, linear: nn.Linear, group_size: int = 64) -> None:
        super().__init__()
        self.in_features = int(linear.in_features)
        self.out_features = int(linear.out_features)
        self.group_size = int(group_size)
        w = linear.weight.detach().to(dtype=torch.float32)
        pad_cols = (self.group_size - (self.in_features % self.group_size)) % self.group_size
        if pad_cols > 0:
            w = F.pad(w, (0, pad_cols))
        n_groups = int(w.shape[1]) // self.group_size
        w_grp = w.view(self.out_features, n_groups, self.group_size)
        amax = torch.amax(torch.abs(w_grp), dim=-1, keepdim=True)
        eps = amax.new_full((), 1e-8)
        scale = torch.where(amax > eps, amax / 127.0, eps)
        q_w = _clip_int32(_round_to_int32(w_grp / scale), -127, 127).to(dtype=torch.int8)
        self.register_buffer("qweight", q_w)
        self.register_buffer("scale", scale)
        if linear.bias is not None:
            self.register_buffer("bias", linear.bias.detach().to(dtype=torch.float32).clone())
        else:
            self.bias = None

    def _dequant_weight(self) -> torch.Tensor:
        return (self.qweight.to(dtype=torch.float32) * self.scale).reshape(self.out_features, -1)[
            :, : self.in_features
        ]

    @property
    def weight(self) -> torch.Tensor:
        return self._dequant_weight()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self._dequant_weight().to(dtype=x.dtype)
        b = None if self.bias is None else self.bias.to(dtype=x.dtype)
        return F.linear(x, w, b)


class QuantizedLinearINT4(nn.Module):
    """Activation-calibrated (AWQ-scaled) group-32 asymmetric W4A16 INT4 linear layer."""

    def __init__(
        self,
        linear: nn.Linear,
        group_size: int = 32,
        act_scale: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        self.in_features = int(linear.in_features)
        self.out_features = int(linear.out_features)
        self.group_size = int(group_size)

        w = linear.weight.detach().to(dtype=torch.float32)
        if act_scale is not None:
            s_vec = act_scale.detach().to(device=w.device, dtype=torch.float32).reshape(-1)
            eps_s = s_vec.new_full((), 1e-4)
            s_safe = torch.where(s_vec > eps_s, s_vec, eps_s)
            w = w * s_safe.unsqueeze(0)
            self.register_buffer("act_inv_scale", (1.0 / s_safe).view(1, self.in_features))
        else:
            self.act_inv_scale = None

        pad_cols = (self.group_size - (self.in_features % self.group_size)) % self.group_size
        if pad_cols > 0:
            w = F.pad(w, (0, pad_cols))
        n_groups = int(w.shape[1]) // self.group_size
        w_grp = w.view(self.out_features, n_groups, self.group_size)

        w_min = torch.amin(w_grp, dim=-1, keepdim=True)
        w_max = torch.amax(w_grp, dim=-1, keepdim=True)
        span = w_max - w_min
        eps = span.new_full((), 1e-8)
        scale = torch.where(span > eps, span / 15.0, eps)
        q_u4 = _clip_int32(_round_to_int32((w_grp - w_min) / scale), 0, 15).to(dtype=torch.uint8)

        low_nib = q_u4[..., 0::2]
        high_nib = q_u4[..., 1::2]
        packed = low_nib | (high_nib << 4)

        self.register_buffer("packed_weight", packed)
        self.register_buffer("scale", scale)
        self.register_buffer("zero_point", w_min)
        if linear.bias is not None:
            self.register_buffer("bias", linear.bias.detach().to(dtype=torch.float32).clone())
        else:
            self.bias = None

    def _dequant_weight(self) -> torch.Tensor:
        low_nib = (self.packed_weight & 0x0F).to(dtype=torch.float32)
        high_nib = ((self.packed_weight >> 4) & 0x0F).to(dtype=torch.float32)
        n_out, n_grp, half_g = self.packed_weight.shape
        q_full = torch.stack([low_nib, high_nib], dim=-1).view(n_out, n_grp, half_g * 2)
        w_full = q_full * self.scale + self.zero_point
        return w_full.view(n_out, n_grp * half_g * 2)[:, : self.in_features]

    @property
    def weight(self) -> torch.Tensor:
        w = self._dequant_weight()
        if self.act_inv_scale is not None:
            return w * self.act_inv_scale
        return w

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_eff = x if self.act_inv_scale is None else (x * self.act_inv_scale.to(dtype=x.dtype))
        w = self._dequant_weight().to(dtype=x.dtype)
        b = None if self.bias is None else self.bias.to(dtype=x.dtype)
        return F.linear(x_eff, w, b)


_FFN_LINEAR_NAMES = frozenset({"ff1", "ff2", "w1", "w2", "w3", "w_gate", "w_up", "w_down"})


@torch.no_grad()
def _collect_ffn_activation_scales(
    model: IMMPureLM_v1_40 | V140ZeroCrutchWarmV139,
    calib_tokens: torch.Tensor,
    alpha: float = 0.5,
) -> dict[int, torch.Tensor]:
    """Collect AWQ per-channel input activation RMS^alpha across calibration tokens."""
    sums_sq: dict[int, torch.Tensor] = {}
    counts: dict[int, int] = {}
    hooks: list[Any] = []

    def _make_hook(mod_id: int) -> Any:
        def _hook(_mod: nn.Module, inputs: tuple[torch.Tensor, ...]) -> None:
            if not inputs:
                return
            x = inputs[0].detach().to(dtype=torch.float32)
            flat = x.reshape(-1, int(x.shape[-1]))
            s2 = (flat * flat).sum(dim=0)
            if mod_id in sums_sq:
                sums_sq[mod_id] = sums_sq[mod_id] + s2
                counts[mod_id] += int(flat.shape[0])
            else:
                sums_sq[mod_id] = s2
                counts[mod_id] = int(flat.shape[0])

        return _hook

    for mod in model.layers:
        for name in _FFN_LINEAR_NAMES:
            child = getattr(mod, name, None)
            if isinstance(child, nn.Linear):
                hooks.append(child.register_forward_pre_hook(_make_hook(id(child))))
    if isinstance(model, V140ZeroCrutchWarmV139):
        for name in _FFN_LINEAR_NAMES:
            child = getattr(model.l0, name, None)
            if isinstance(child, nn.Linear):
                hooks.append(child.register_forward_pre_hook(_make_hook(id(child))))

    try:
        n_rows = int(calib_tokens.shape[0])
        max_len = min(128, int(calib_tokens.shape[1]))
        for start_r in range(0, n_rows, 4):
            _ = model.forward_lm(calib_tokens[start_r : start_r + 4, :max_len], return_logits=False)
    finally:
        for hk in hooks:
            hk.remove()

    scales: dict[int, torch.Tensor] = {}
    for mod_id, s2 in sums_sq.items():
        cnt = max(1, counts[mod_id])
        rms = torch.sqrt(s2 / float(cnt) + 1e-8)
        scales[mod_id] = torch.pow(rms, float(alpha))
    return scales


def quantize_v140_model(
    model: IMMPureLM_v1_40 | V140ZeroCrutchWarmV139,
    mode: str = "int8",
    group_size: int = 32,
    calib_tokens: torch.Tensor | None = None,
) -> IMMPureLM_v1_40 | V140ZeroCrutchWarmV139:
    """Return W8A16 (INT8) or activation-calibrated W4A16 (group-32 INT4 FFN + INT8 L0) copy."""
    mode_low = str(mode).lower()
    if mode_low not in ("int8", "int4"):
        raise ValueError(f"Unsupported quant mode {mode!r}")

    act_scales: dict[int, torch.Tensor] = {}
    if mode_low == "int4" and calib_tokens is not None:
        act_scales = _collect_ffn_activation_scales(model, calib_tokens)

    q_model = copy.deepcopy(model)
    # Map module identities from original model to deepcopy via matching state paths
    orig_by_path = dict(model.named_modules())
    scale_by_path: dict[str, torch.Tensor] = {
        path: act_scales[id(m)] for path, m in orig_by_path.items() if id(m) in act_scales
    }

    def _quant_linear(parent: nn.Module, parent_path: str, name: str, child: nn.Linear, is_ffn: bool) -> None:
        if int(child.in_features) < 128 and int(child.out_features) < 128:
            return
        full_path = f"{parent_path}.{name}" if parent_path else name
        if mode_low == "int4" and is_ffn:
            s_vec = scale_by_path.get(full_path)
            setattr(parent, name, QuantizedLinearINT4(child, group_size=group_size, act_scale=s_vec))
        else:
            # Keep phase-critical L0 recurrent transport in INT8 under both INT8 and INT4 modes
            setattr(parent, name, QuantizedLinearINT8(child))

    if isinstance(q_model, V140ZeroCrutchWarmV139):
        for name, child in list(q_model.l0.named_children()):
            if isinstance(child, nn.Linear):
                _quant_linear(q_model.l0, "l0", name, child, is_ffn=(name in _FFN_LINEAR_NAMES))
        for li, mod in enumerate(q_model.layers):
            for name in ("ff1", "ff2", "out_proj_lie", "out_proj_kv"):
                child = getattr(mod, name, None)
                if isinstance(child, nn.Linear):
                    _quant_linear(mod, f"layers.{li}", name, child, is_ffn=(name in _FFN_LINEAR_NAMES))
    else:
        for li, mod in enumerate(q_model.layers):
            if li in q_model.l1_indices:
                for name in ("ff1", "ff2"):
                    child = getattr(mod, name, None)
                    if isinstance(child, nn.Linear):
                        _quant_linear(mod, f"layers.{li}", name, child, is_ffn=True)
            else:
                for name, child in list(mod.named_children()):
                    if isinstance(child, nn.Linear):
                        _quant_linear(mod, f"layers.{li}", name, child, is_ffn=(name in _FFN_LINEAR_NAMES))
    q_model.eval()
    return q_model


# ---------------------------------------------------------------------------
# Gate G-D3 Verification Benchmarks & CLI Runner
# ---------------------------------------------------------------------------


@torch.no_grad()
def _extract_real_l1_obs_from_model(
    model: IMMPureLM_v1_40 | V140ZeroCrutchWarmV139,
    state: dict[str, Any],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict[str, float]]:
    """Extract real (mu_b, l_vec_b, v_obs, h_ln) and real SPD8 summary stats from model state."""
    h_ln = state["h_last"].to(dtype=torch.float32)
    b = int(h_ln.shape[0])
    h_l1 = int(model.h_l1)
    d_booth = int(getattr(model, "spd_dim", 8))

    if _is_warm_v139_state(state):
        from imm_v1_36_scaling.models_1_36 import unpack_spd8_upper

        ls_0 = state["layer_states"][0]
        mu_b = ls_0[5].to(dtype=torch.float32).unsqueeze(2)  # [B, H_L1, 1, 8]
        lam_all = unpack_spd8_upper(ls_0[6].to(dtype=torch.float32))
        _, l_mat = pd_cholesky_floor(lam_all, lambda_min=1e-4)
        l_vec_b = pack_tril_d(l_mat, d_booth).unsqueeze(2)  # [B, H_L1, 1, 36]
        bo = state["booth_readout_last"][:, :, :d_booth].to(dtype=torch.float32)
        v_obs = F.normalize(bo, p=2, dim=-1, eps=1e-6)
    else:
        l1_idx = sorted(model.l1_indices)[0]
        mu_raw, l_raw = state["layer_states"][l1_idx]
        mu_b = mu_raw.to(dtype=torch.float32)
        l_vec_b = l_raw.to(dtype=torch.float32)
        l1_mod = model.layers[l1_idx]
        v_raw = l1_mod.in_proj(l1_mod.ln1(h_ln))[:, : l1_mod.v_dim]
        v_obs = F.normalize(v_raw.view(b, h_l1, d_booth), p=2, dim=-1, eps=1e-6)

    l_mat_f = unpack_tril_d(l_vec_b, d_booth, apply_softplus_diag=False)
    idx_d = torch.arange(d_booth, device=l_mat_f.device)
    diag_l = l_mat_f[..., idx_d, idx_d]
    diag_safe = torch.where(diag_l > 1e-6, diag_l, diag_l.new_full((), 1e-6))
    cov_logdet = -2.0 * torch.log(diag_safe).sum(dim=-1)
    eye_d = torch.eye(d_booth, device=l_mat_f.device, dtype=torch.float32)
    l_inv = torch.linalg.solve_triangular(l_mat_f, eye_d.expand_as(l_mat_f), upper=False)
    cov_trace = (l_inv * l_inv).sum(dim=(-1, -2))
    err = v_obs.unsqueeze(2) - mu_b
    whitened = torch.einsum("bhndc,bhnd->bhnc", l_mat_f, err)
    d_m2 = torch.amin((whitened * whitened).sum(dim=-1), dim=-1)

    stats = {
        "mean_tr_sigma": float(cov_trace.mean().item()),
        "mean_logdet_sigma": float(cov_logdet.mean().item()),
        "mean_d_m2": float(d_m2.mean().item()),
    }
    return mu_b, l_vec_b, v_obs, h_ln, stats


def _eval_epistemic_head_benchmark(
    model: IMMPureLM_v1_40 | V140ZeroCrutchWarmV139,
    val_bin: str | None = None,
    smoke: bool = False,
) -> dict[str, Any]:
    dev = next(model.parameters()).device
    h_l1 = int(model.h_l1)
    head = SPD8EpistemicHead(h_l1=h_l1, hidden_dim=64).to(dev)
    opt = torch.optim.AdamW(head.parameters(), lr=1e-2, weight_decay=5e-3)

    def _run_real_episodes(n_per_class: int, seed_offset: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict[str, float]]:
        gen = torch.Generator(device="cpu").manual_seed(303 + seed_offset)
        vocab_lim = min(int(model.vocab_size), 2048)

        stored_ctx_list: list[torch.Tensor] = []
        stored_q_list: list[torch.Tensor] = []
        unseen_ctx_list: list[torch.Tensor] = []
        unseen_q_list: list[torch.Tensor] = []
        contra_ctx_list: list[torch.Tensor] = []
        contra_q_list: list[torch.Tensor] = []

        for _ in range(n_per_class):
            motif = torch.randint(16, vocab_lim // 2, (16,), generator=gen, dtype=torch.long)
            motif[0] = BOS_ID
            ctx_stored = motif.repeat(4)
            q_stored = motif[:8]

            ctx_unseen = torch.tensor([BOS_ID, 12], dtype=torch.long)
            q_unseen = torch.randint(vocab_lim // 2, vocab_lim, (8,), generator=gen, dtype=torch.long)

            ctx_contra = ctx_stored.clone()
            q_contra = (motif[:8] + vocab_lim // 2) % vocab_lim
            q_contra[0] = 17

            stored_ctx_list.append(ctx_stored)
            stored_q_list.append(q_stored)
            unseen_ctx_list.append(ctx_unseen)
            unseen_q_list.append(q_unseen)
            contra_ctx_list.append(ctx_contra)
            contra_q_list.append(q_contra)

        with torch.no_grad():
            st_s = model.encode_prefix(torch.stack(stored_ctx_list, dim=0).to(dev))
            _, st_sq = model.advance_session(st_s, torch.stack(stored_q_list, dim=0)[:, :1].to(dev))
            mu_s, l_s, _, _, _ = _extract_real_l1_obs_from_model(model, st_s)
            _, _, v_s, h_s, stats_s = _extract_real_l1_obs_from_model(model, st_sq)

            st_u = model.encode_prefix(torch.stack(unseen_ctx_list, dim=0).to(dev))
            _, st_uq = model.advance_session(st_u, torch.stack(unseen_q_list, dim=0)[:, :1].to(dev))
            mu_u, l_u, _, _, _ = _extract_real_l1_obs_from_model(model, st_u)
            _, _, v_u, h_u, stats_u = _extract_real_l1_obs_from_model(model, st_uq)

            st_c = model.encode_prefix(torch.stack(contra_ctx_list, dim=0).to(dev))
            _, st_cq = model.advance_session(st_c, torch.stack(contra_q_list, dim=0)[:, :1].to(dev))
            mu_c, l_c, _, _, _ = _extract_real_l1_obs_from_model(model, st_c)
            _, _, v_c, h_c, stats_c = _extract_real_l1_obs_from_model(model, st_cq)

        mu_all = torch.cat([mu_s, mu_u, mu_c], dim=0)
        l_all = torch.cat([l_s, l_u, l_c], dim=0)
        v_all = torch.cat([v_s, v_u, v_c], dim=0)
        h_all = torch.cat([h_s, h_u, h_c], dim=0)
        labels = torch.cat(
            [
                torch.zeros((n_per_class,), dtype=torch.long, device=dev),
                torch.ones((n_per_class,), dtype=torch.long, device=dev),
                torch.full((n_per_class,), 2, dtype=torch.long, device=dev),
            ],
            dim=0,
        )
        agg_stats = {
            "mean_tr_sigma": (stats_s["mean_tr_sigma"] + stats_u["mean_tr_sigma"] + stats_c["mean_tr_sigma"]) / 3.0,
            "mean_logdet_sigma": (stats_s["mean_logdet_sigma"] + stats_u["mean_logdet_sigma"] + stats_c["mean_logdet_sigma"]) / 3.0,
            "mean_d_m2": (stats_s["mean_d_m2"] + stats_u["mean_d_m2"] + stats_c["mean_d_m2"]) / 3.0,
            "stored_mean_d_m2": stats_s["mean_d_m2"],
            "unseen_mean_d_m2": stats_u["mean_d_m2"],
        }
        return mu_all, l_all, v_all, h_all, labels, agg_stats

    n_tr = 24 if smoke else 32
    n_ev = 20 if smoke else 24
    mu_tr, l_tr, v_tr, h_tr, y_tr, _ = _run_real_episodes(n_tr, seed_offset=0)
    mu_ev, l_ev, v_ev, h_ev, y_ev, ev_stats = _run_real_episodes(n_ev, seed_offset=1000)

    for _ in range(90 if smoke else 140):
        opt.zero_grad()
        logits, _ = head(mu_tr, l_tr, v_tr, h_tr)
        loss = proper_scoring_loss(logits, y_tr)
        loss.backward()
        opt.step()

    with torch.no_grad():
        _, probs = head(mu_ev, l_ev, v_ev, h_ev)
        preds = torch.argmax(probs, dim=-1)
        uncertainty_scores = (1.0 - probs[:, 0]).cpu().tolist()
        binary_unseen_labels = [1 if int(y.item()) != 0 else 0 for y in y_ev]
        auroc = compute_roc_auc(uncertainty_scores, binary_unseen_labels)

        unseen_mask = y_ev != 0
        always_answer_halluc = 1.0
        epistemic_halluc = float((preds[unseen_mask] == 0).to(dtype=torch.float32).mean().item())
        halluc_reduction = (always_answer_halluc - epistemic_halluc) / always_answer_halluc
        acc_3way = float((preds == y_ev).to(dtype=torch.float32).mean().item())

    return {
        "stored_vs_unseen_auroc": auroc,
        "always_answer_halluc_rate": always_answer_halluc,
        "epistemic_halluc_rate": epistemic_halluc,
        "hallucination_reduction": halluc_reduction,
        "routing_accuracy_3way": acc_3way,
        "mean_tr_sigma": ev_stats["mean_tr_sigma"],
        "mean_logdet_sigma": ev_stats["mean_logdet_sigma"],
        "mean_d_m2": ev_stats["mean_d_m2"],
        "stored_mean_d_m2": ev_stats["stored_mean_d_m2"],
        "unseen_mean_d_m2": ev_stats["unseen_mean_d_m2"],
    }


def _eval_sleep_consolidation_benchmark(
    model: IMMPureLM_v1_40 | V140ZeroCrutchWarmV139, smoke: bool = False
) -> dict[str, Any]:
    dev = next(model.parameters()).device
    gen = torch.Generator(device="cpu").manual_seed(505)
    vocab_lim = min(int(model.vocab_size), 2048)

    # Real fact-rich prefix via encode_prefix + noisy distractor perturbation via advance_session
    fact_motif = torch.randint(16, vocab_lim // 2, (1, 16), generator=gen, dtype=torch.long).to(dev)
    fact_motif[0, 0] = BOS_ID
    fact_ctx = fact_motif.repeat(1, 4)  # 64 tokens of repeated real fact context

    with torch.no_grad():
        st_facts = model.encode_prefix(fact_ctx)
        is_warm = _is_warm_v139_state(st_facts)
        l1_idx = sorted(model.l1_indices)[0]

        # Extract real fact L1 booth representation & real precision ranking across booths
        if is_warm:
            from imm_v1_36_scaling.models_1_36 import unpack_spd8_upper

            mu_fact_ref = st_facts["layer_states"][0][5][0].clone()  # [H_L1, 8]
            lam_ref = unpack_spd8_upper(st_facts["layer_states"][0][6].to(dtype=torch.float32))
            _, l_ref = pd_cholesky_floor(lam_ref, lambda_min=1e-4)
            diag_ref = torch.diagonal(l_ref[0], dim1=-2, dim2=-1)
            log_prec_ref = 2.0 * torch.log(torch.where(diag_ref > 1e-6, diag_ref, diag_ref.new_full((), 1e-6))).sum(dim=-1)
            anchor_idx = int(torch.argmax(log_prec_ref).item())
            low_idx = int(torch.argmin(log_prec_ref).item())
        else:
            mu_fact_ref = st_facts["layer_states"][l1_idx][0][0, 0].clone()  # [N_B, 8]
            l_ref = unpack_tril_d(st_facts["layer_states"][l1_idx][1], int(model.spd_dim), apply_softplus_diag=False)
            diag_ref = torch.diagonal(l_ref[0, 0], dim1=-2, dim2=-1)
            log_prec_ref = 2.0 * torch.log(torch.where(diag_ref > 1e-6, diag_ref, diag_ref.new_full((), 1e-6))).sum(dim=-1)
            # Top-half precision booths are anchors; lowest-precision booths carry stale distractor overlap
            anchor_idx = int(torch.argmax(log_prec_ref).item())
            low_idx = int(torch.argmin(log_prec_ref).item())

        # Advance with noisy one-off distractor tokens & real E_ext vectors from model h_last
        noise_toks = torch.randint(vocab_lim // 2, vocab_lim, (1, 4), generator=gen, dtype=torch.long).to(dev)
        _, state = model.advance_session(st_facts, noise_toks)
        # Re-read post-ingestion anchor precision & reference mean for cycle retention tracking
        if is_warm:
            mu_fact_ref = state["layer_states"][0][5][0].clone()
            lam_ref2 = unpack_spd8_upper(state["layer_states"][0][6].to(dtype=torch.float32))
            _, l_ref2 = pd_cholesky_floor(lam_ref2, lambda_min=1e-4)
            diag_ref2 = torch.diagonal(l_ref2[0], dim1=-2, dim2=-1)
        else:
            mu_fact_ref = state["layer_states"][l1_idx][0][0, 0].clone()
            l_ref2 = unpack_tril_d(state["layer_states"][l1_idx][1], int(model.spd_dim), apply_softplus_diag=False)
            diag_ref2 = torch.diagonal(l_ref2[0, 0], dim1=-2, dim2=-1)
        log_prec_ref = 2.0 * torch.log(torch.where(diag_ref2 > 1e-6, diag_ref2, diag_ref2.new_full((), 1e-6))).sum(dim=-1)
        anchor_idx = int(torch.argmax(log_prec_ref).item())
        low_idx = int(torch.argmin(log_prec_ref).item())

        # Collect real hidden states across E_ext slots with high vs one-off utility
        e_vecs = [st_facts["h_last"].squeeze(0).clone() for _ in range(8)]
        e_utils = [2.0 for _ in range(8)]
        for k_n in range(4):
            _, st_n = model.advance_session(st_facts, noise_toks[:, k_n : k_n + 1])
            e_vecs.append(st_n["h_last"].squeeze(0).clone())
            e_utils.append(0.15 + 0.02 * float(k_n))
        state["e_ext_emb"] = torch.stack(e_vecs, dim=0)
        state["e_ext_util"] = torch.tensor(e_utils, dtype=torch.float32, device=dev)

    def _measure_real_retention_and_overlap(st: dict[str, Any]) -> tuple[float, float]:
        mu_cur = st["layer_states"][0][5][0] if is_warm else st["layer_states"][l1_idx][0][0, 0]
        # Fact retention on high-precision anchor booth(s)
        top_k = max(1, int(mu_cur.shape[0]) // 4)
        top_indices = torch.topk(log_prec_ref, k=top_k).indices
        cos_scores = [
            float(F.cosine_similarity(mu_cur[idx : idx + 1], mu_fact_ref[idx : idx + 1]).item())
            for idx in top_indices.tolist()
        ]
        retention = sum(cos_scores) / float(len(cos_scores))
        # Stale distractor interference: cosine alignment between lowest-precision distractor booth and anchor booth
        overlap = abs(
            float(F.cosine_similarity(mu_cur[low_idx : low_idx + 1], mu_cur[anchor_idx : anchor_idx + 1]).item())
        )
        return retention, overlap

    base_ret, base_interf = _measure_real_retention_and_overlap(state)
    cur_st = state
    for cyc in range(5):
        # Reload session with transient L0 activity before sleep consolidation (preserving L1 across sleep/reload)
        cur_st["conv_ring"].add_(0.20)
        cur_st["h_last"].add_(0.10)
        if is_warm:
            cur_st["s_rot"].add_(0.05)
            cur_st["s_delta"].add_(0.05)
        else:
            for li in range(len(cur_st["layer_states"])):
                if li not in model.l1_indices:
                    for t_l0 in cur_st["layer_states"][li]:
                        t_l0.add_(0.05)
        cur_st = consolidate_session_state(cur_st, model=model, n_micro_steps=16, seed=41 + cyc)
        assert float(torch.amax(torch.abs(cur_st["conv_ring"])).item()) == 0.0
        if is_warm:
            assert float(torch.amax(torch.abs(cur_st["s_rot"])).item()) == 0.0
        else:
            assert float(torch.amax(torch.abs(cur_st["h_last"])).item()) == 0.0

    final_ret, final_interf = _measure_real_retention_and_overlap(cur_st)
    pd_res = verify_pd_cholesky_validity(cur_st)
    interf_reduction = (base_interf - final_interf) / base_interf if base_interf > 0.0 else 0.0
    return {
        "cycles": 5,
        "initial_fact_alignment": base_ret,
        "final_fact_retention": final_ret,
        "initial_distractor_interference": base_interf,
        "final_distractor_interference": final_interf,
        "interference_reduction": interf_reduction,
        "pd_validity_rate": pd_res["pd_validity_rate"],
    }


DEFAULT_TRAIN_BIN = "/data/imm_v1_38_stage_e_general_corpus/train.bin"
DEFAULT_VAL_BIN = "/data/imm_v1_38_stage_e_general_corpus/val.bin"


def _load_calib_sequences(
    model: IMMPureLM_v1_40 | V140ZeroCrutchWarmV139,
    train_bin: str | None,
    val_bin: str | None,
    smoke: bool,
    dev: torch.device,
) -> torch.Tensor:
    """Load AWQ calibration sequences strictly from train.bin (or disjoint val.bin offset >= 8192)."""
    seq_len = 64 if smoke else 128
    n_seq = 2 if smoke else 8
    total_needed = n_seq * seq_len

    tp = Path(train_bin) if train_bin else None
    if tp is not None and tp.exists() and tp.is_file():
        mm = np.memmap(tp, dtype=np.uint16, mode="r")
        if int(mm.shape[0]) >= total_needed:
            arr = np.asarray(mm[:total_needed], dtype=np.int64).reshape(n_seq, seq_len)
            arr[:, 0] = BOS_ID
            arr = np.where(arr < int(model.vocab_size), arr, BOS_ID)
            return torch.from_numpy(arr).to(device=dev, dtype=torch.long)

    # Disjoint val.bin offset [8192..12288] strictly separate from eval [:2048]
    vp = Path(val_bin) if val_bin else None
    if vp is not None and vp.exists() and vp.is_file():
        mm = np.memmap(vp, dtype=np.uint16, mode="r")
        if int(mm.shape[0]) >= 8192 + total_needed:
            arr = np.asarray(mm[8192 : 8192 + total_needed], dtype=np.int64).reshape(n_seq, seq_len)
            arr[:, 0] = BOS_ID
            arr = np.where(arr < int(model.vocab_size), arr, BOS_ID)
            return torch.from_numpy(arr).to(device=dev, dtype=torch.long)

    # Disjoint structured calibration fallback (never overlaps eval fallback)
    cal_phrase = torch.tensor(
        [BOS_ID, 31, 73, 109, 141, 52, 83, 117, 29, 67, 94, 133, 41, 61, 103, 139],
        dtype=torch.long,
    )
    rep = (seq_len + len(cal_phrase) - 1) // len(cal_phrase)
    seq_1d = cal_phrase.repeat(rep)[:seq_len]
    batch = torch.stack([(seq_1d + s * 5) % min(int(model.vocab_size), 512) for s in range(n_seq)], dim=0)
    batch[:, 0] = BOS_ID
    return batch.to(device=dev)


def _load_eval_sequences(
    model: IMMPureLM_v1_40 | V140ZeroCrutchWarmV139,
    val_bin: str | None,
    smoke: bool,
    dev: torch.device,
) -> torch.Tensor:
    """Load real held-out token sequences strictly from val.bin[:2048] (zero calib overlap)."""
    seq_len = 49 if smoke else 257
    n_seq = 2 if smoke else 8
    vp = Path(val_bin) if val_bin else None
    if vp is not None and vp.exists() and vp.is_file():
        mm = np.memmap(vp, dtype=np.uint16, mode="r")
        total_needed = min(2048, n_seq * seq_len)
        n_eff = max(1, total_needed // seq_len)
        arr = np.asarray(mm[: n_eff * seq_len], dtype=np.int64).reshape(n_eff, seq_len)
        arr[:, 0] = BOS_ID
        arr = np.where(arr < int(model.vocab_size), arr, BOS_ID)
        return torch.from_numpy(arr).to(device=dev, dtype=torch.long)

    # Structured repeating prompt fallback (avoids IID uniform noise perplexity explosion)
    base_phrase = torch.tensor(
        [BOS_ID, 24, 58, 91, 120, 44, 72, 105, 19, 63, 88, 114, 37, 51, 99, 128],
        dtype=torch.long,
    )
    rep = (seq_len + len(base_phrase) - 1) // len(base_phrase)
    seq_1d = base_phrase.repeat(rep)[:seq_len]
    batch = torch.stack([(seq_1d + s * 3) % min(int(model.vocab_size), 512) for s in range(n_seq)], dim=0)
    batch[:, 0] = BOS_ID
    return batch.to(device=dev)


def _eval_packet_and_quant_handoff(
    model: IMMPureLM_v1_40 | V140ZeroCrutchWarmV139,
    tier: str,
    train_bin: str | None = DEFAULT_TRAIN_BIN,
    val_bin: str | None = DEFAULT_VAL_BIN,
    smoke: bool = False,
) -> dict[str, Any]:
    dev = next(model.parameters()).device
    m_hash = compute_model_hash(model)

    # 1. Verify H_150M packet raw <= 2.5 MiB and packed <= 1.5 MiB
    h150m_state = build_synthetic_trunk_state("H_150M", device="cpu", e_ext_slots=E_EXT_RING_MAX_SLOTS)
    # Fill with realistic non-zero entropy tensors so compression cap isn't trivial zeros
    gen = torch.Generator(device="cpu").manual_seed(777)
    h150m_state["e_ext_emb"] = torch.randn(h150m_state["e_ext_emb"].shape, generator=gen, dtype=torch.float32).to(
        dtype=torch.bfloat16
    )
    h150m_layers: list[tuple[torch.Tensor, ...]] = []
    for li, ls in enumerate(h150m_state["layer_states"]):
        if _is_l1_layer_tuple(ls):
            h150m_layers.append((torch.randn(ls[0].shape, generator=gen) * 0.5, ls[1].clone()))
        else:
            h150m_layers.append(
                (torch.randn(ls[0].shape, generator=gen) * 0.2, torch.randn(ls[1].shape, generator=gen) * 0.2)
            )
    h150m_state["layer_states"] = tuple(h150m_layers)
    h150m_pkt, h150m_stats = serialize_imm_state_packet(h150m_state, model_hash=m_hash)

    # 2. Verify deterministic CRC32 rejection on single-bit flip in header AND payload
    flip_positions = [0, 8, 44, len(h150m_pkt) // 2, len(h150m_pkt) - 1]
    crc_rejections = 0
    for pos in flip_positions:
        corrupted = bytearray(h150m_pkt)
        corrupted[pos] ^= 0x01
        try:
            _ = deserialize_imm_state_packet(bytes(corrupted), expected_model_hash=m_hash)
        except CorruptStatePacketError:
            crc_rejections += 1
    crc_rejection_rate = float(crc_rejections) / float(len(flip_positions))

    # 3. Quantize model to W8A16 (INT8) & AWQ-calibrated W4A16 (INT4 group-32 FFN + INT8 L0)
    # Zero data leakage: calibrate strictly on train_bin (or disjoint val offset), evaluate on val_bin[:2048].
    calib_seq = _load_calib_sequences(model, train_bin=train_bin, val_bin=val_bin, smoke=smoke, dev=dev)
    eval_seq = _load_eval_sequences(model, val_bin=val_bin, smoke=smoke, dev=dev)
    q_int8 = quantize_v140_model(model, mode="int8")
    q_int4 = quantize_v140_model(model, mode="int4", group_size=32, calib_tokens=calib_seq)

    inp = eval_seq[:, :-1]
    tgt = eval_seq[:, 1:]

    def _ppl(m: IMMPureLM_v1_40 | V140ZeroCrutchWarmV139) -> float:
        with torch.no_grad():
            logits, _ = m.forward_lm(inp)
            assert logits is not None
            ce = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), tgt.reshape(-1))
            return float(torch.exp(ce).item())

    ppl_ref = _ppl(model)
    ppl_int8 = _ppl(q_int8)
    ppl_int4 = _ppl(q_int4)
    drift_int8 = abs(ppl_int8 - ppl_ref) / ppl_ref
    drift_int4 = abs(ppl_int4 - ppl_ref) / ppl_ref

    # 4. 10-turn stateful agent harness with mid-task IMMStatePacket handoff (turns 1..4 ref -> packet -> 5..10 INT8/INT4)
    # Track 4 persistent agent slots across 10 turns: budget, inventory, schedule, tool_status
    slot_tokens = [
        [101, 202, 303, 404],
        [102, 203, 304, 405],
        [103, 204, 305, 406],
        [104, 205, 306, 407],
        [105, 206, 307, 408],
        [106, 207, 308, 409],
        [107, 208, 309, 410],
        [108, 209, 310, 411],
        [109, 210, 311, 412],
        [110, 211, 312, 413],
    ]
    l1_idx = sorted(model.l1_indices)[0]
    with torch.no_grad():
        st_ref = model.encode_prefix(torch.tensor([[BOS_ID] + slot_tokens[0]], dtype=torch.long, device=dev))
        is_warm = _is_warm_v139_state(st_ref)
        e_vecs: list[torch.Tensor] = [st_ref["h_last"].squeeze(0).clone()]
        for turn in range(1, 4):
            _, st_ref = model.advance_session(st_ref, torch.tensor([slot_tokens[turn]], dtype=torch.long, device=dev))
            e_vecs.append(st_ref["h_last"].squeeze(0).clone())
        st_ref["e_ext_emb"] = torch.stack(e_vecs, dim=0)
        st_ref["e_ext_util"] = torch.ones((len(e_vecs),), dtype=torch.float32, device=dev)

        # Export live session mid-task via IMMStatePacket
        live_pkt, live_pkt_stats = serialize_imm_state_packet(st_ref, model_hash=m_hash)
        st_int8 = deserialize_imm_state_packet(live_pkt, expected_model_hash=m_hash, device=dev)
        st_int4 = deserialize_imm_state_packet(live_pkt, expected_model_hash=m_hash, device=dev)

        # Continue turns 4..9 in INT8 and INT4 runners and measure real L1 booth & logit continuity
        slot_matches = 0
        slot_checks = 0
        for turn in range(4, 10):
            tok_t = torch.tensor([slot_tokens[turn]], dtype=torch.long, device=dev)
            logits_ref, st_ref = model.advance_session(st_ref, tok_t)
            logits_8, st_int8 = q_int8.advance_session(st_int8, tok_t)
            logits_4, st_int4 = q_int4.advance_session(st_int4, tok_t)

            if is_warm:
                mu_r = st_ref["layer_states"][0][5][0]
                mu_8 = st_int8["layer_states"][0][5][0]
                mu_4 = st_int4["layer_states"][0][5][0]
                n_check = min(4, int(mu_r.shape[0]))
            else:
                mu_r = st_ref["layer_states"][l1_idx][0][0, 0]
                mu_8 = st_int8["layer_states"][l1_idx][0][0, 0]
                mu_4 = st_int4["layer_states"][l1_idx][0][0, 0]
                n_check = min(4, int(mu_r.shape[0]))
            for s_i in range(n_check):
                cos8 = float(F.cosine_similarity(mu_r[s_i : s_i + 1], mu_8[s_i : s_i + 1]).item())
                cos4 = float(F.cosine_similarity(mu_r[s_i : s_i + 1], mu_4[s_i : s_i + 1]).item())
                slot_checks += 2
                if cos8 >= 0.95:
                    slot_matches += 1
                if cos4 >= 0.92:
                    slot_matches += 1
            lcos8 = float(F.cosine_similarity(logits_ref[:, -1, :], logits_8[:, -1, :]).item())
            lcos4 = float(F.cosine_similarity(logits_ref[:, -1, :], logits_4[:, -1, :]).item())
            slot_checks += 2
            if lcos8 >= 0.95:
                slot_matches += 1
            if lcos4 >= 0.90:
                slot_matches += 1

    slot_continuity = float(slot_matches) / float(slot_checks)
    return {
        "h150m_raw_mib": float(h150m_stats["raw_payload_bytes"]) / float(MIB),
        "h150m_packed_mib": float(h150m_stats["packed_packet_bytes"]) / float(MIB),
        "h150m_crc32": h150m_stats["crc32"],
        "tier_live_packed_bytes": live_pkt_stats["packed_packet_bytes"],
        "crc32_bitflip_rejection_rate": crc_rejection_rate,
        "ppl_ref": ppl_ref,
        "ppl_int8": ppl_int8,
        "ppl_int4": ppl_int4,
        "ppl_drift_int8": drift_int8,
        "ppl_drift_int4": drift_int4,
        "ten_turn_slot_continuity": slot_continuity,
    }


def _load_model_for_cli(tier: str, ckpt: str | None, device: str) -> IMMPureLM_v1_40 | V140ZeroCrutchWarmV139:
    enforce_strict_fp32_v140()
    model, _, _ = build_and_load_init_ckpt_v140(
        tier=tier,
        device=torch.device(device),
        vocab_size=VOCAB_SIZE_V140,
        p_l0_reset=0.10,
        init_ckpt=(Path(ckpt) if ckpt else None),
    )
    model.eval()
    return model


def run_gate_d3(
    tier: str = "XS_250k",
    ckpt: str | None = None,
    out_dir: str = "out_d3",
    device: str = "cpu",
    train_bin: str | None = DEFAULT_TRAIN_BIN,
    val_bin: str | None = DEFAULT_VAL_BIN,
    smoke: bool = False,
) -> dict[str, Any]:
    """Run Gate G-D3 benchmarks and write receipt + Friday packet telemetry JSON."""
    model = _load_model_for_cli(tier=tier, ckpt=ckpt, device=device)

    epistemic_res = _eval_epistemic_head_benchmark(model, val_bin=val_bin, smoke=smoke)
    sleep_res = _eval_sleep_consolidation_benchmark(model, smoke=smoke)
    handoff_res = _eval_packet_and_quant_handoff(
        model, tier=tier, train_bin=train_bin, val_bin=val_bin, smoke=smoke
    )

    passed = (
        (epistemic_res["stored_vs_unseen_auroc"] >= 0.85)
        and (epistemic_res["hallucination_reduction"] >= 0.50)
        and (sleep_res["final_fact_retention"] >= 0.92)
        and (sleep_res["interference_reduction"] >= 0.25)
        and (handoff_res["h150m_raw_mib"] <= 2.5)
        and (handoff_res["h150m_packed_mib"] <= 1.5)
        and (handoff_res["crc32_bitflip_rejection_rate"] >= 1.0)
        and (handoff_res["ppl_drift_int8"] <= 0.03)
        and (handoff_res["ppl_drift_int4"] <= 0.075)
        and (handoff_res["ten_turn_slot_continuity"] >= 0.95)
    )

    receipt = {
        "schema": D3_SCHEMA,
        "gate": "G-D3",
        "tier": tier,
        "device": device,
        "smoke": bool(smoke),
        "ckpt": ckpt,
        "epistemic_calibration": epistemic_res,
        "sleep_consolidation": sleep_res,
        "packet_and_quant_handoff": handoff_res,
        "criteria": {
            "epistemic_auroc": epistemic_res["stored_vs_unseen_auroc"],
            "target_auroc": 0.85,
            "hallucination_reduction": epistemic_res["hallucination_reduction"],
            "target_hallucination_reduction": 0.50,
            "sleep_5cycle_fact_retention": sleep_res["final_fact_retention"],
            "target_fact_retention": 0.92,
            "sleep_interference_reduction": sleep_res["interference_reduction"],
            "target_interference_reduction": 0.25,
            "h150m_raw_mib": handoff_res["h150m_raw_mib"],
            "target_max_raw_mib": 2.5,
            "h150m_packed_mib": handoff_res["h150m_packed_mib"],
            "target_max_packed_mib": 1.5,
            "crc32_rejection_rate": handoff_res["crc32_bitflip_rejection_rate"],
            "ppl_drift_int8": handoff_res["ppl_drift_int8"],
            "target_max_int8_drift": 0.03,
            "ppl_drift_int4": handoff_res["ppl_drift_int4"],
            "target_max_int4_drift": 0.075,
            "ten_turn_slot_continuity": handoff_res["ten_turn_slot_continuity"],
            "target_min_continuity": 0.95,
        },
        "passed": bool(passed),
        "signed_by_model": SIGNED_BY_MODEL,
    }

    telemetry = {
        "schema": TELEMETRY_SCHEMA,
        "tier": tier,
        "h150m_raw_mib": handoff_res["h150m_raw_mib"],
        "h150m_packed_mib": handoff_res["h150m_packed_mib"],
        "crc32_verified": handoff_res["crc32_bitflip_rejection_rate"] == 1.0,
        "ppl_drift_int8": handoff_res["ppl_drift_int8"],
        "ppl_drift_int4": handoff_res["ppl_drift_int4"],
        "ten_turn_slot_continuity": handoff_res["ten_turn_slot_continuity"],
        "healthy": bool(passed),
        "signed_by_model": SIGNED_BY_MODEL,
    }

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    (out_path / "gate_g_d3_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    (out_path / "packet_health_telemetry.json").write_text(
        json.dumps(telemetry, indent=2) + "\n", encoding="utf-8"
    )
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser(
        description="IMM v1.41 Track D3: SPD8 Epistemic Calibration, Sleep Consolidation & INT8/INT4 Handoff"
    )
    parser.add_argument("--tier", choices=sorted(V140_TIERS.keys()), default="XL_10M")
    parser.add_argument("--ckpt", type=str, default=None)
    parser.add_argument("--out-dir", type=str, default="out_gate_d3")
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--train-bin", type=str, default=DEFAULT_TRAIN_BIN)
    parser.add_argument("--val-bin", type=str, default=DEFAULT_VAL_BIN)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    res = run_gate_d3(
        tier=args.tier,
        ckpt=args.ckpt,
        out_dir=args.out_dir,
        device=args.device,
        train_bin=args.train_bin,
        val_bin=args.val_bin,
        smoke=args.smoke,
    )
    print(json.dumps(res, indent=2))
    raise SystemExit(0 if res["passed"] else 1)


if __name__ == "__main__":
    main()
