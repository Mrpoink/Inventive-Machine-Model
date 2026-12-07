"""Stage 1.21 Continuous-to-Discrete Snap & Algebraic Simplification Models (IEEE FP32, Zero Scaffolds)."""

from __future__ import annotations

import os

for _env_k in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ.setdefault(_env_k, "1")
os.environ.setdefault("PYTHONHASHSEED", "0")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")

import math
from typing import Any

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

try:
    from imm_kernels.persistent_cabinet_snap_cuda import (
        D_KV,
        D_STATE,
        K_CAB,
        K_STAGES,
        MAX_M_KV,
        enforce_strict_fp32,
        hybrid_kv_ring_snap_autograd,
        persistent_cabinet_snap_autograd,
        reference_cabinet_snap_rollout,
        reference_kv_ring_snap,
    )
except ImportError:
    from imm_kernels.persistent_cabinet_autograd_cuda import (
        D_KV,
        D_STATE,
        K_CAB,
        K_STAGES,
        MAX_M_KV,
        enforce_strict_fp32,
    )

    persistent_cabinet_snap_autograd = None  # type: ignore[assignment]
    reference_cabinet_snap_rollout = None  # type: ignore[assignment]
    hybrid_kv_ring_snap_autograd = None  # type: ignore[assignment]
    reference_kv_ring_snap = None  # type: ignore[assignment]

try:
    from imm_kernels.gated_deltanet_autograd_cuda import (
        gated_deltanet_step_autograd,
        reference_gated_deltanet_step,
    )
except ImportError:
    gated_deltanet_step_autograd = None  # type: ignore[assignment]
    reference_gated_deltanet_step = None  # type: ignore[assignment]

from imm_v1_11_1_stress.models import (
    D_HEAD,
    D_MODEL,
    N_HEAD,
    N_OPS,
    N_STATES,
    PAD as STRESS_PAD,
    _init_weights,
    cayley_so,
    grad_reverse,
)
from imm_v1_11_1_stress.worlds_stress import VOCAB_SIZE as STRESS_VOCAB_SIZE
from imm_v1_19_ext.datasets_1_19 import BLOCK_SIZE, PAD_ID, ROOMS, SEP_ID, VOCAB_SIZE as EXT_VOCAB_SIZE

enforce_strict_fp32()

ARMS_1_21_CORE: tuple[str, ...] = ("J0", "J1", "J2", "J3")
ARMS_1_21_EXT_ZERO: tuple[str, ...] = ("0p-Majority", "0p-LastMention")
ARMS_1_21_EXT_NEURAL: tuple[str, ...] = (
    "CausalTF-RoPE-Fair",
    "GatedDeltaNet-Fair",
    "IMM-Analog-v120",
    "IMM-Snap-v121",
)
ARMS_1_21_EXT_ALL: tuple[str, ...] = ARMS_1_21_EXT_ZERO + ARMS_1_21_EXT_NEURAL


def core_arm_cfg(arm_name: str) -> dict[str, Any]:
    """Return capability & algebraic flags for 1.21:1 core arms J0..J3."""
    table: dict[str, dict[str, Any]] = {
        "J0": {
            "use_u1_sinks": False,
            "use_mid_xattn": False,
            "use_vec_riccati": False,
            "use_congruent_decay": False,
            "use_cayley_schur": False,
            "use_josephson_snap": False,
            "use_bilinear_coupling": False,
            "beta_mode": "none",
            "control_mode": True,
            "n_iters": 1,
            "eval_n_iters": 1,
            "theta_q_init": -3.0,
        },
        "J1": {
            "use_u1_sinks": True,
            "use_mid_xattn": True,
            "use_vec_riccati": True,
            "use_congruent_decay": False,
            "use_cayley_schur": False,
            "use_josephson_snap": False,
            "use_bilinear_coupling": True,
            "beta_mode": "none",
            "control_mode": False,
            "n_iters": 1,
            "eval_n_iters": 3,
            "theta_q_init": -3.0,
        },
        "J2": {
            "use_u1_sinks": True,
            "use_mid_xattn": True,
            "use_vec_riccati": True,
            "use_congruent_decay": True,
            "use_cayley_schur": True,
            "use_josephson_snap": False,
            "use_bilinear_coupling": True,
            "beta_mode": "none",
            "control_mode": False,
            "n_iters": 1,
            "eval_n_iters": 1,
            "theta_q_init": 3.0,
        },
        "J3": {
            "use_u1_sinks": True,
            "use_mid_xattn": True,
            "use_vec_riccati": True,
            "use_congruent_decay": True,
            "use_cayley_schur": True,
            "use_josephson_snap": True,
            "use_bilinear_coupling": True,
            "beta_mode": "st4",
            "control_mode": False,
            "n_iters": 1,
            "eval_n_iters": 1,
            "theta_q_init": 3.0,
        },
    }
    if arm_name not in table:
        raise ValueError(f"Unknown 1.21 core arm: {arm_name}")
    return dict(table[arm_name])


def compute_kappa_ek(
    eta_crys: torch.Tensor | None,
    lam_diag: torch.Tensor | None = None,
    gamma_prior: float = 0.3,
) -> torch.Tensor | None:
    """Exact Josephson crystal stiffness kappa_ek = 0.95 * s_eta * (lam_kk / (1 + lam_kk))."""
    if eta_crys is None:
        return None
    s_eta = 0.5 * (1.0 + eta_crys * torch.rsqrt(1.0 + eta_crys * eta_crys))
    lam_kk = lam_diag[..., :4] if lam_diag is not None else eta_crys.new_full((4,), float(gamma_prior))
    return 0.95 * s_eta * (lam_kk / (1.0 + lam_kk))


class ShiftInvTrunkSnap(nn.Module):
    """Position-free shift-invariant clause encoder (AST-clean torch.where masking)."""

    def __init__(self, ff_dim: int) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(D_MODEL)
        self.conv = nn.Conv1d(D_MODEL, D_MODEL, kernel_size=3, padding=0, bias=True)
        self.ln2 = nn.LayerNorm(D_MODEL)
        self.ff1 = nn.Linear(D_MODEL, int(ff_dim), bias=False)
        self.ff2 = nn.Linear(int(ff_dim), D_MODEL, bias=False)
        self.ln_pool = nn.LayerNorm(D_MODEL)
        self.pool_attn = nn.Linear(D_MODEL, 1, bias=True)

    def forward(self, hidden: torch.Tensor, pad_mask: torch.Tensor) -> torch.Tensor:
        x = self.ln1(hidden)
        c_out = self.conv(F.pad(x.transpose(1, 2), (2, 0))).transpose(1, 2)
        hidden = hidden + c_out
        hidden = hidden + self.ff2(F.gelu(self.ff1(self.ln2(hidden))))
        hidden = torch.where(pad_mask.unsqueeze(-1), hidden.new_zeros(()), hidden)
        scores_raw = self.pool_attn(self.ln_pool(hidden)).squeeze(-1)
        scores = torch.where(pad_mask, scores_raw.new_full((), -1e9), scores_raw)
        w = torch.where(pad_mask, scores_raw.new_zeros(()), torch.softmax(scores, dim=-1))
        return (hidden * w.unsqueeze(-1)).sum(dim=1)


def _encode_clauses_snap(emb: nn.Embedding, trunk: ShiftInvTrunkSnap, stream_tokens: torch.Tensor) -> torch.Tensor:
    b, k, l = stream_tokens.shape
    hidden = emb(stream_tokens).view(b * k, l, D_MODEL)
    pad_mask = (stream_tokens == STRESS_PAD).view(b * k, l)
    return trunk(hidden, pad_mask).view(b, k, D_MODEL)


class LocalBlockStem(nn.Module):
    """Shared causal 8-token local block stem (matching v1.20 fairness baseline)."""

    def __init__(self, d_model: int = D_MODEL, ff_stem: int = 128, block_size: int = BLOCK_SIZE) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.block_size = int(block_size)
        self.ln1 = nn.LayerNorm(self.d_model)
        self.conv = nn.Conv1d(self.d_model, self.d_model, kernel_size=3, padding=0, bias=True)
        self.ln2 = nn.LayerNorm(self.d_model)
        self.ff1 = nn.Linear(self.d_model, int(ff_stem), bias=False)
        self.ff2 = nn.Linear(int(ff_stem), self.d_model, bias=False)
        self.ln_pool = nn.LayerNorm(self.d_model)
        self.pool_attn = nn.Linear(self.d_model, 1, bias=True)

    def forward(self, emb_seq: torch.Tensor, input_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        b, t_tok, d = emb_seq.shape
        l = self.block_size
        assert t_tok % l == 0, f"Expected T_tok divisible by {l}, got {t_tok}"
        t_blk = t_tok // l
        hidden = emb_seq.view(b * t_blk, l, d)
        pad_mask = (input_ids == PAD_ID).view(b * t_blk, l)
        valid_tok = ~pad_mask
        valid_blk = valid_tok.any(dim=-1).view(b, t_blk)
        v_tok_f = valid_tok.unsqueeze(-1).to(dtype=hidden.dtype)

        x = self.ln1(hidden)
        c_out = self.conv(F.pad(x.transpose(1, 2), (2, 0))).transpose(1, 2)
        hidden = hidden + c_out
        hidden = (hidden + self.ff2(F.gelu(self.ff1(self.ln2(hidden))))) * v_tok_f
        scores_raw = self.pool_attn(self.ln_pool(hidden)).squeeze(-1)
        scores = torch.where(pad_mask, scores_raw.new_full((), -1e9), scores_raw)
        w = torch.softmax(scores, dim=-1) * valid_tok.to(dtype=scores.dtype)
        h_blk = (hidden * w.unsqueeze(-1)).sum(dim=1).view(b, t_blk, d)
        h_blk = h_blk * valid_blk.unsqueeze(-1).to(dtype=h_blk.dtype)
        return h_blk, valid_blk


class ClauseRespectingLocalBlockStem(nn.Module):
    """Clause-respecting neural block stem: depthwise-separable causal Conv1d + mean/amax/last pool + MLP."""

    def __init__(self, d_model: int = D_MODEL, ff_stem: int = 128, block_size: int = BLOCK_SIZE) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.block_size = int(block_size)
        self.ln1 = nn.LayerNorm(self.d_model)
        self.dw_conv = nn.Conv1d(
            self.d_model, self.d_model, kernel_size=3, padding=0, groups=self.d_model, bias=True
        )
        self.pw_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.pool_proj = nn.Linear(3 * self.d_model, self.d_model, bias=False)
        self.ln2 = nn.LayerNorm(self.d_model)
        self.ff1 = nn.Linear(self.d_model, int(ff_stem), bias=False)
        self.ff2 = nn.Linear(int(ff_stem), self.d_model, bias=False)

    def forward(self, emb_seq: torch.Tensor, input_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        b, t_tok, d = emb_seq.shape
        l = self.block_size
        assert t_tok % l == 0, f"Expected T_tok divisible by {l}, got {t_tok}"
        t_blk = t_tok // l
        valid_tok = (input_ids != PAD_ID).view(b * t_blk, l)
        valid_blk_flat = valid_tok.any(dim=-1)
        valid_blk = valid_blk_flat.view(b, t_blk)
        v_tok_f = valid_tok.unsqueeze(-1).to(dtype=emb_seq.dtype)

        hidden = emb_seq.view(b * t_blk, l, d) * v_tok_f
        x = self.ln1(hidden) * v_tok_f
        c_out = self.dw_conv(F.pad(x.transpose(1, 2), (2, 0))).transpose(1, 2)
        hidden = (hidden + self.pw_proj(c_out)) * v_tok_f

        cnt = v_tok_f.sum(dim=1) + 1e-6
        h_mean = hidden.sum(dim=1) / cnt
        neg_val = hidden.new_full((), -1e4)
        h_pool_peak = torch.where(valid_tok.unsqueeze(-1), hidden, neg_val).amax(dim=1)
        h_pool_peak = h_pool_peak * valid_blk_flat.unsqueeze(-1).to(dtype=hidden.dtype)
        pos1 = torch.arange(1, l + 1, device=hidden.device, dtype=torch.int64).unsqueeze(0)
        last_idx = torch.where(valid_tok, pos1, pos1.new_zeros(())).argmax(dim=1)
        h_last = hidden.gather(1, last_idx.view(-1, 1, 1).expand(-1, 1, d)).squeeze(1)

        h_pool = self.pool_proj(torch.cat([h_mean, h_pool_peak, h_last], dim=-1))
        h_blk = h_pool + self.ff2(F.gelu(self.ff1(self.ln2(h_pool))))
        h_blk = h_blk.view(b, t_blk, d) * valid_blk.unsqueeze(-1).to(dtype=h_blk.dtype)
        return h_blk, valid_blk


def _apply_rope_offset(x: torch.Tensor, pos_offset: int = 0) -> torch.Tensor:
    _, _, k_len, d_h = x.shape
    half = d_h // 2
    inv_freq = torch.exp(
        -math.log(10000.0) * torch.arange(0, half, device=x.device, dtype=x.dtype) / float(half)
    )
    pos = torch.arange(pos_offset, pos_offset + k_len, device=x.device, dtype=x.dtype)
    angles = pos[:, None] * inv_freq[None, :]
    cos, sin = angles.cos()[None, None, :, :], angles.sin()[None, None, :, :]
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


class CausalTFRoPEBlockExt(nn.Module):
    """Causal RoPE Transformer block using PyTorch SDPA with optional prefix KV cache."""

    def __init__(self, ff_dim: int = 300) -> None:
        super().__init__()
        self.d_h = D_HEAD
        self.ln1 = nn.LayerNorm(D_MODEL)
        self.wq = nn.Linear(D_MODEL, D_MODEL, bias=False)
        self.wk = nn.Linear(D_MODEL, D_MODEL, bias=False)
        self.wv = nn.Linear(D_MODEL, D_MODEL, bias=False)
        self.wo = nn.Linear(D_MODEL, D_MODEL, bias=False)
        self.ln2 = nn.LayerNorm(D_MODEL)
        self.ff1 = nn.Linear(D_MODEL, int(ff_dim), bias=False)
        self.ff2 = nn.Linear(int(ff_dim), D_MODEL, bias=False)

    def forward(
        self,
        hidden: torch.Tensor,
        valid_q: torch.Tensor,
        kv_cache: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
        pos_offset: int = 0,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        b, q_len, _ = hidden.shape
        x = self.ln1(hidden)
        q = _apply_rope_offset(self.wq(x).view(b, q_len, N_HEAD, self.d_h).transpose(1, 2), pos_offset)
        k_new = _apply_rope_offset(self.wk(x).view(b, q_len, N_HEAD, self.d_h).transpose(1, 2), pos_offset)
        v_new = self.wv(x).view(b, q_len, N_HEAD, self.d_h).transpose(1, 2)

        if kv_cache is not None:
            k_pfx, v_pfx, valid_pfx = kv_cache
            k_all = torch.cat([k_pfx, k_new], dim=2)
            v_all = torch.cat([v_pfx, v_new], dim=2)
            valid_k = torch.cat([valid_pfx, valid_q], dim=1)
        else:
            k_all, v_all, valid_k = k_new, v_new, valid_q

        if kv_cache is None and bool(valid_q.all()):
            out = F.scaled_dot_product_attention(q, k_all, v_all, is_causal=True)
        else:
            t_pfx = 0 if kv_cache is None else kv_cache[0].shape[2]
            k_len = k_all.shape[2]
            q_pos = torch.arange(t_pfx, t_pfx + q_len, device=hidden.device).unsqueeze(1)
            k_pos = torch.arange(0, k_len, device=hidden.device).unsqueeze(0)
            causal = k_pos <= q_pos
            allow = causal.unsqueeze(0) & valid_k.unsqueeze(1)
            row_empty = ~allow.any(dim=-1, keepdim=True)
            if row_empty.any():
                allow = allow.clone()
                allow[:, :, 0:1] = allow[:, :, 0:1] | row_empty
            out = F.scaled_dot_product_attention(q, k_all, v_all, attn_mask=allow.unsqueeze(1))

        out = out.transpose(1, 2).contiguous().view(b, q_len, D_MODEL)
        hidden = hidden + self.wo(out)
        hidden = hidden + self.ff2(F.gelu(self.ff1(self.ln2(hidden))))
        hidden = hidden * valid_q.unsqueeze(-1).to(dtype=hidden.dtype)
        return hidden, (k_all, v_all, valid_k)


class CausalTFRoPEFairExt(nn.Module):
    """4-layer Causal RoPE Transformer baseline (~250k non_emb, shared emb + LocalBlockStem)."""

    def __init__(
        self,
        vocab_size: int = EXT_VOCAB_SIZE,
        ff_stem: int = 128,
        ff_tf: int = 300,
        n_layers: int = 4,
        task: str = "both",
    ) -> None:
        super().__init__()
        self.task = str(task)
        self.emb = nn.Embedding(int(vocab_size), D_MODEL, padding_idx=PAD_ID)
        self.stem = LocalBlockStem(D_MODEL, ff_stem=ff_stem, block_size=BLOCK_SIZE)
        self.blocks = nn.ModuleList([CausalTFRoPEBlockExt(ff_dim=ff_tf) for _ in range(int(n_layers))])
        self.ln_out = nn.LayerNorm(D_MODEL)
        if self.task in ("statebench", "both"):
            self.sb_score_head = nn.Linear(D_MODEL, 1, bias=True)
        if self.task in ("babilong", "both"):
            self.bb_head = nn.Linear(D_MODEL, len(ROOMS), bias=True)
        _init_weights(self)

    def encode_blocks(self, input_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.stem(self.emb(input_ids), input_ids)

    def forward_babilong(self, input_ids: torch.Tensor) -> torch.Tensor:
        h, valid = self.encode_blocks(input_ids)
        for blk in self.blocks:
            h, _ = blk(h, valid, kv_cache=None, pos_offset=0)
        return self.bb_head(self.ln_out(h[:, -1]))

    def encode_prefix(self, prefix_ids: torch.Tensor) -> dict[str, Any]:
        h, valid = self.encode_blocks(prefix_ids)
        kv_caches = []
        for blk in self.blocks:
            h, kv_c = blk(h, valid, kv_cache=None, pos_offset=0)
            kv_caches.append(kv_c)
        return {
            "kv_caches": kv_caches,
            "t_pfx": int(prefix_ids.shape[1] // BLOCK_SIZE),
            "batch_size": int(prefix_ids.shape[0]),
        }

    def score_choices(self, prefix_state: dict[str, Any], choices_ids: torch.Tensor) -> torch.Tensor:
        b, n_ch, t_tok = choices_ids.shape
        flat_ch = choices_ids.reshape(b * n_ch, t_tok)
        h, valid = self.encode_blocks(flat_ch)
        t_pfx = int(prefix_state["t_pfx"])
        for li, blk in enumerate(self.blocks):
            k_p, v_p, val_p = prefix_state["kv_caches"][li]
            k_rep = k_p.unsqueeze(1).expand(b, n_ch, *k_p.shape[1:]).reshape(b * n_ch, *k_p.shape[1:])
            v_rep = v_p.unsqueeze(1).expand(b, n_ch, *v_p.shape[1:]).reshape(b * n_ch, *v_p.shape[1:])
            val_rep = val_p.unsqueeze(1).expand(b, n_ch, val_p.shape[1]).reshape(b * n_ch, val_p.shape[1])
            h, _ = blk(h, valid, kv_cache=(k_rep, v_rep, val_rep), pos_offset=t_pfx)
        return self.sb_score_head(self.ln_out(h[:, -1])).view(b, n_ch)

    def forward_statebench(self, prefix_ids: torch.Tensor, choices_ids: torch.Tensor) -> torch.Tensor:
        return self.score_choices(self.encode_prefix(prefix_ids), choices_ids)


class CausalTFRoPECoreSnapModel(nn.Module):
    """~88k CausalTF-RoPE-Fair for 1.21:1 core & RTX 3060 T=2048 hardware benchmark."""

    def __init__(
        self,
        vocab_size: int = STRESS_VOCAB_SIZE,
        ff_trunk: int = 168,
        ff_tf: int = 78,
        n_layers: int = 2,
    ) -> None:
        super().__init__()
        self.emb = nn.Embedding(int(vocab_size), D_MODEL, padding_idx=STRESS_PAD)
        self.trunk = ShiftInvTrunkSnap(ff_dim=ff_trunk)
        self.reset_proj = nn.Linear(1, D_MODEL, bias=False)
        self.blocks = nn.ModuleList([CausalTFRoPEBlockExt(ff_dim=ff_tf) for _ in range(int(n_layers))])
        self.readout = nn.Linear(D_MODEL, N_STATES, bias=True)
        _init_weights(self)

    def forward_stream(self, stream_tokens: torch.Tensor, reset_mask: torch.Tensor) -> torch.Tensor:
        valid_blk = (stream_tokens != STRESS_PAD).any(dim=-1)
        h = _encode_clauses_snap(self.emb, self.trunk, stream_tokens)
        h = h + self.reset_proj(reset_mask.to(dtype=h.dtype).unsqueeze(-1))
        for blk in self.blocks:
            h, _ = blk(h, valid_blk, kv_cache=None, pos_offset=0)
        return self.readout(h)


def _pure_ref_gated_deltanet_step(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    alpha: torch.Tensor,
    beta: torch.Tensor,
    valid_blk: torch.Tensor,
    init_state: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    b, k_len, n_h, d_h = q.shape
    state = (
        torch.zeros(b, n_h, d_h, d_h, device=q.device, dtype=q.dtype)
        if init_state is None
        else init_state
    )
    all_valid = bool(valid_blk.all())
    q_l = q.unbind(1)
    k_l = k.unbind(1)
    v_l = v.unbind(1)
    a_l = alpha.unsqueeze(-1).unbind(1)
    b_l = beta.unsqueeze(-1).unbind(1)
    val_l = valid_blk.unbind(1) if not all_valid else None
    outs = []
    for t in range(k_len):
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


class GatedDeltaNetBlockExt(nn.Module):
    """Causal GatedDeltaNet block backed by gated_deltanet_step_autograd on CUDA."""

    def __init__(self, ff_dim: int = 296, ckpt_stride: int = 16) -> None:
        super().__init__()
        self.d_h = D_HEAD
        self.ckpt_stride = int(ckpt_stride)
        self.ln1 = nn.LayerNorm(D_MODEL)
        self.wq = nn.Linear(D_MODEL, D_MODEL, bias=False)
        self.wk = nn.Linear(D_MODEL, D_MODEL, bias=False)
        self.wv = nn.Linear(D_MODEL, D_MODEL, bias=False)
        self.w_alpha = nn.Linear(D_MODEL, N_HEAD, bias=True)
        self.w_beta = nn.Linear(D_MODEL, N_HEAD, bias=True)
        self.wo = nn.Linear(D_MODEL, D_MODEL, bias=False)
        self.ln2 = nn.LayerNorm(D_MODEL)
        self.ff1 = nn.Linear(D_MODEL, int(ff_dim), bias=False)
        self.ff2 = nn.Linear(int(ff_dim), D_MODEL, bias=False)

    def forward(
        self,
        hidden: torch.Tensor,
        valid_blk: torch.Tensor,
        init_state: torch.Tensor | None = None,
        eager_reference: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        b, k_len, _ = hidden.shape
        x = self.ln1(hidden)
        q = self.wq(x).view(b, k_len, N_HEAD, self.d_h)
        k = F.normalize(self.wk(x).view(b, k_len, N_HEAD, self.d_h), p=2, dim=-1, eps=1e-6)
        v = self.wv(x).view(b, k_len, N_HEAD, self.d_h)
        alpha = torch.sigmoid(self.w_alpha(x))
        beta = 2.0 * torch.sigmoid(self.w_beta(x))

        if hidden.is_cuda and not eager_reference:
            assert gated_deltanet_step_autograd is not None, "imm_kernels.gated_deltanet_autograd_cuda unavailable"
            o_seq, state = gated_deltanet_step_autograd(
                q, k, v, alpha, beta, valid_blk, init_state=init_state, ckpt_stride=self.ckpt_stride
            )
        elif reference_gated_deltanet_step is not None:
            o_seq, state = reference_gated_deltanet_step(
                q, k, v, alpha, beta, valid_blk, init_state=init_state
            )
        else:
            o_seq, state = _pure_ref_gated_deltanet_step(
                q, k, v, alpha, beta, valid_blk, init_state=init_state
            )

        all_valid = bool(valid_blk.all())
        out_seq = self.wo(o_seq.reshape(b, k_len, D_MODEL))
        if not all_valid:
            out_seq = out_seq * valid_blk.unsqueeze(-1).to(dtype=out_seq.dtype)
        hidden = hidden + out_seq
        ff_out = self.ff2(F.gelu(self.ff1(self.ln2(hidden))))
        if not all_valid:
            ff_out = ff_out * valid_blk.unsqueeze(-1).to(dtype=ff_out.dtype)
        hidden = hidden + ff_out
        return hidden, state


class GatedDeltaNetFairExt(nn.Module):
    """4-layer C++ GatedDeltaNet linear-RNN baseline (~250k non_emb, IDENTICAL params to v1.20)."""

    def __init__(
        self,
        vocab_size: int = EXT_VOCAB_SIZE,
        ff_stem: int = 128,
        ff_dn: int = 296,
        n_layers: int = 4,
        ckpt_stride: int = 16,
        task: str = "both",
    ) -> None:
        super().__init__()
        self.task = str(task)
        self.emb = nn.Embedding(int(vocab_size), D_MODEL, padding_idx=PAD_ID)
        self.stem = LocalBlockStem(D_MODEL, ff_stem=ff_stem, block_size=BLOCK_SIZE)
        self.blocks = nn.ModuleList(
            [GatedDeltaNetBlockExt(ff_dim=ff_dn, ckpt_stride=ckpt_stride) for _ in range(int(n_layers))]
        )
        self.ln_out = nn.LayerNorm(D_MODEL)
        if self.task in ("statebench", "both"):
            self.sb_score_head = nn.Linear(D_MODEL, 1, bias=True)
        if self.task in ("babilong", "both"):
            self.bb_head = nn.Linear(D_MODEL, len(ROOMS), bias=True)
        _init_weights(self)

    def encode_blocks(self, input_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.stem(self.emb(input_ids), input_ids)

    def forward_babilong(self, input_ids: torch.Tensor, eager_reference: bool = False) -> torch.Tensor:
        h, valid = self.encode_blocks(input_ids)
        for blk in self.blocks:
            h, _ = blk(h, valid, init_state=None, eager_reference=eager_reference)
        return self.bb_head(self.ln_out(h[:, -1]))

    def encode_prefix(self, prefix_ids: torch.Tensor, eager_reference: bool = False) -> dict[str, Any]:
        h, valid = self.encode_blocks(prefix_ids)
        states = []
        for blk in self.blocks:
            h, st = blk(h, valid, init_state=None, eager_reference=eager_reference)
            states.append(st)
        return {"states": states, "batch_size": int(prefix_ids.shape[0])}

    def score_choices(
        self, prefix_state: dict[str, Any], choices_ids: torch.Tensor, eager_reference: bool = False
    ) -> torch.Tensor:
        b, n_ch, t_tok = choices_ids.shape
        h, valid = self.encode_blocks(choices_ids.reshape(b * n_ch, t_tok))
        for li, blk in enumerate(self.blocks):
            st_p = prefix_state["states"][li]
            st_rep = st_p.unsqueeze(1).expand(b, n_ch, *st_p.shape[1:]).reshape(b * n_ch, *st_p.shape[1:])
            h, _ = blk(h, valid, init_state=st_rep, eager_reference=eager_reference)
        return self.sb_score_head(self.ln_out(h[:, -1])).view(b, n_ch)

    def forward_statebench(
        self, prefix_ids: torch.Tensor, choices_ids: torch.Tensor, eager_reference: bool = False
    ) -> torch.Tensor:
        return self.score_choices(
            self.encode_prefix(prefix_ids, eager_reference=eager_reference),
            choices_ids,
            eager_reference=eager_reference,
        )


class GatedDeltaNetCoreSnapModel(nn.Module):
    """~88k C++ GatedDeltaNet-Fair for 1.21:1 core & RTX 3060 T=2048 hardware benchmark."""

    def __init__(
        self,
        vocab_size: int = STRESS_VOCAB_SIZE,
        ff_trunk: int = 168,
        ff_dn: int = 74,
        n_layers: int = 2,
        ckpt_stride: int = 16,
    ) -> None:
        super().__init__()
        self.emb = nn.Embedding(int(vocab_size), D_MODEL, padding_idx=STRESS_PAD)
        self.trunk = ShiftInvTrunkSnap(ff_dim=ff_trunk)
        self.reset_proj = nn.Linear(1, D_MODEL, bias=False)
        self.blocks = nn.ModuleList(
            [GatedDeltaNetBlockExt(ff_dim=ff_dn, ckpt_stride=ckpt_stride) for _ in range(int(n_layers))]
        )
        self.readout = nn.Linear(D_MODEL, N_STATES, bias=True)
        _init_weights(self)

    def forward_stream(
        self, stream_tokens: torch.Tensor, reset_mask: torch.Tensor, eager_reference: bool = False
    ) -> torch.Tensor:
        valid_blk = (stream_tokens != STRESS_PAD).any(dim=-1)
        h = _encode_clauses_snap(self.emb, self.trunk, stream_tokens)
        h = h + self.reset_proj(reset_mask.to(dtype=h.dtype).unsqueeze(-1))
        for blk in self.blocks:
            h, _ = blk(h, valid_blk, init_state=None, eager_reference=eager_reference)
        return self.readout(h)


class TrunkMLPBlock(nn.Module):
    """Strictly block-local Pre-LN GELU residual trunk layer."""

    def __init__(self, d_model: int = D_MODEL, ff_dim: int = 360) -> None:
        super().__init__()
        self.ln = nn.LayerNorm(d_model)
        self.ff1 = nn.Linear(d_model, int(ff_dim), bias=False)
        self.ff2 = nn.Linear(int(ff_dim), d_model, bias=False)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return h + self.ff2(F.gelu(self.ff1(self.ln(h))))


class HybridKVAutogradBlock(nn.Module):
    """16-slot causal pointer-tape HybridKV block backed by hybrid_kv_ring_snap_autograd."""

    def __init__(self, d_kv: int = D_KV, m_kv: int = MAX_M_KV, ff_dim: int = 64) -> None:
        super().__init__()
        self.d_kv = int(d_kv)
        self.m_kv = int(m_kv)
        self.ln1 = nn.LayerNorm(self.d_kv)
        self.w_g = nn.Linear(2 * self.d_kv, 1, bias=True)
        self.wk_tape = nn.Linear(self.d_kv, self.d_kv, bias=False)
        self.wv_tape = nn.Linear(self.d_kv, self.d_kv, bias=False)
        self.wq_tape = nn.Linear(self.d_kv, self.d_kv, bias=False)
        self.wo_kv = nn.Linear(self.d_kv, self.d_kv, bias=False)
        self.ln2 = nn.LayerNorm(self.d_kv)
        self.ff1 = nn.Linear(self.d_kv, int(ff_dim), bias=False)
        self.ff2 = nn.Linear(int(ff_dim), self.d_kv, bias=False)


class _SnapCabinetMixin:
    """Shared algebraic cabinet + HybridKV ring methods for core (1.21:1) & ext (1.21:2) models."""

    k_stages: int
    k_cab: int
    use_u1_sinks: bool
    use_mid_xattn: bool
    use_vec_riccati: bool
    use_congruent_decay: bool
    use_cayley_schur: bool
    use_josephson_snap: bool
    use_bilinear_coupling: bool
    beta_mode: str
    control_mode: bool
    n_iters: int
    gamma_prior: float
    lambda_eq: float
    damping: float
    ckpt_stride: int

    def _init_cabinet_modules(
        self,
        ff_head: int,
        ff_kv: int,
        theta_q_init: float,
        include_aux_heads: bool = False,
    ) -> None:
        self.state_ln = nn.LayerNorm(D_MODEL)
        self.state_ff1 = nn.Linear(D_MODEL, int(ff_head), bias=False)
        self.state_ff2 = nn.Linear(int(ff_head), D_MODEL, bias=False)
        self.w_state = nn.Linear(D_MODEL, D_STATE, bias=False)
        self.ln_state = nn.LayerNorm(D_STATE)
        self.readout = nn.Linear(D_STATE, N_STATES, bias=True)

        self.act_ln = nn.LayerNorm(D_MODEL)
        self.act_ff1 = nn.Linear(D_MODEL, int(ff_head), bias=False)
        self.act_ff2 = nn.Linear(int(ff_head), D_MODEL, bias=False)
        self.w_act = nn.Linear(D_MODEL, D_STATE, bias=False)
        self.ln_act = nn.LayerNorm(D_STATE)

        if include_aux_heads:
            self.act_head = nn.Linear(D_STATE, N_OPS, bias=True)
            self.adv_state_head = nn.Linear(D_STATE, N_STATES, bias=True)
            self.adv_act_head = nn.Linear(D_STATE, N_OPS, bias=True)

        self.base_skew = nn.Parameter(torch.zeros(N_OPS, D_STATE, D_STATE))
        self.w_base = nn.Linear(D_STATE, N_OPS, bias=True)
        self.torus_theta = nn.Parameter(torch.zeros(4, 16))
        self.root_skew = nn.Parameter(torch.zeros(4, D_STATE, D_STATE))
        self.w_gate = nn.Linear(D_STATE, self.k_stages, bias=True)
        self.w_erase = nn.Linear(D_STATE, self.k_stages, bias=True)
        self.anchor_bank = nn.Parameter(torch.zeros(N_OPS, self.k_stages, D_STATE))
        self.w_anchor = nn.Linear(D_STATE, N_OPS, bias=True)
        self.w_route = nn.Linear(D_STATE, self.k_cab, bias=True)

        if self.use_u1_sinks:
            self.C_m = nn.Parameter(torch.zeros(4, self.k_stages))
            self.P_km = nn.Parameter(torch.zeros(4, self.k_stages, D_STATE))
            self.w_cluster = nn.Linear(D_STATE, 4, bias=True)

        if self.use_mid_xattn:
            self.w_xattn_q = nn.Linear(D_STATE, 16, bias=False)
            self.w_xattn_k = nn.Linear(self.k_stages, 16, bias=False)
            self.w_xattn_v = nn.Linear(self.k_stages, D_STATE, bias=False)
            self.gamma_attn = nn.Parameter(torch.tensor(0.10))
        else:
            self.register_buffer("_dummy_wq", torch.zeros(16, D_STATE), persistent=False)
            self.register_buffer("_dummy_wk", torch.zeros(16, self.k_stages), persistent=False)
            self.register_buffer("_dummy_wv", torch.zeros(D_STATE, self.k_stages), persistent=False)
            self.register_buffer("_dummy_gamma_attn", torch.tensor(0.0), persistent=False)

        if self.use_vec_riccati:
            self.theta_q = nn.Parameter(torch.full((self.k_stages,), float(theta_q_init)))
        else:
            self.register_buffer("_dummy_theta_q", torch.full((self.k_stages,), float(theta_q_init)), persistent=False)

        if self.use_josephson_snap:
            self.eta_crys: nn.Parameter | None = nn.Parameter(torch.zeros(4))
        else:
            self.eta_crys = None

        if self.use_bilinear_coupling:
            self.phi_u = nn.Parameter(torch.zeros(N_OPS, self.k_stages, 2))
            self.phi_v = nn.Parameter(torch.zeros(N_OPS, 2, self.k_stages))
            self.w_phi_mix = nn.Linear(D_STATE, N_OPS, bias=True)
            self.psi_u = nn.Parameter(torch.zeros(N_OPS, self.k_stages, 2))
            self.psi_v = nn.Parameter(torch.zeros(N_OPS, 2, self.k_stages))
            self.w_psi_mix = nn.Linear(D_STATE, N_OPS, bias=True)

        if self.beta_mode == "st4":
            self.w_beta = nn.Linear(D_STATE, 1, bias=False)
            self.b_beta = nn.Parameter(torch.tensor(-0.80))
        elif self.beta_mode == "sigmoid":
            self.w_beta = nn.Linear(D_STATE, 1, bias=True)
            self.b_beta = None
        else:
            self.b_beta = None

        self.kv_in = nn.Linear(D_STATE, D_KV, bias=False)
        self.kv_mix = nn.Linear(D_STATE, 1, bias=True)
        self.kv_blocks = nn.ModuleList(
            [HybridKVAutogradBlock(D_KV, MAX_M_KV, ff_kv), HybridKVAutogradBlock(D_KV, MAX_M_KV, ff_kv)]
        )
        self.kv_out = nn.Linear(D_KV, N_STATES, bias=True)

        self.register_buffer("_eye8", torch.eye(K_STAGES), persistent=False)
        self._last_aux_mse: torch.Tensor = torch.zeros(())
        self._last_beta: torch.Tensor | None = None
        self._last_beta_mean: torch.Tensor = torch.zeros(())
        self._last_lam_slots: torch.Tensor | None = None
        self._last_v_seq: torch.Tensor | None = None
        self._last_u_seq: torch.Tensor | None = None
        self._last_v_hat_seq: torch.Tensor | None = None
        self._theta_q_init = float(theta_q_init)

    def _post_init_cabinet(self, xavier_linear: bool = True) -> None:
        _init_weights(self)  # type: ignore[arg-type]
        with torch.no_grad():
            if xavier_linear:
                for name, param in self.named_parameters():  # type: ignore[attr-defined]
                    if (
                        name.endswith(".weight")
                        and param.dim() >= 2
                        and "emb" not in name
                        and "ln" not in name
                        and "skew" not in name
                        and "bank" not in name
                    ):
                        nn.init.xavier_uniform_(param)
            nn.init.normal_(self.torus_theta, mean=0.0, std=0.6)
            nn.init.normal_(self.root_skew, mean=0.0, std=0.25)
            nn.init.normal_(self.anchor_bank, mean=0.0, std=0.2)
            self.w_erase.bias.fill_(-1.5)
            for blk in self.kv_blocks:
                blk.w_g.bias.fill_(-1.0)
            if self.use_u1_sinks:
                nn.init.normal_(self.P_km, mean=0.0, std=0.2)
                self.C_m.fill_(-0.5)
            if self.use_mid_xattn:
                self.gamma_attn.fill_(0.10)
            if self.use_vec_riccati:
                self.theta_q.fill_(self._theta_q_init)
            if self.use_josephson_snap and self.eta_crys is not None:
                self.eta_crys.zero_()
            if self.use_bilinear_coupling:
                nn.init.normal_(self.phi_u, mean=0.0, std=0.05)
                nn.init.normal_(self.phi_v, mean=0.0, std=0.05)
                nn.init.normal_(self.psi_u, mean=0.0, std=0.05)
                nn.init.normal_(self.psi_v, mean=0.0, std=0.05)
            if self.beta_mode == "st4":
                nn.init.normal_(self.w_beta.weight, mean=0.0, std=0.25)
                assert self.b_beta is not None
                self.b_beta.fill_(-0.80)
            elif self.beta_mode == "sigmoid":
                self.w_beta.bias.fill_(1.5)

    def _compute_beta(self, u_seq: torch.Tensor) -> torch.Tensor | None:
        if self.beta_mode == "st4":
            assert self.b_beta is not None
            u_t = self.w_beta(u_seq) - self.b_beta
            s_t = 0.5 * (1.0 + u_t * torch.rsqrt(1.0 + u_t * u_t))
            return (s_t * s_t) * (s_t * s_t)
        if self.beta_mode == "sigmoid":
            return torch.sigmoid(self.w_beta(u_seq))
        return None

    def _init_kv_state(self, b: int, dev: torch.device, dt: torch.dtype) -> dict[str, Any]:
        return {
            "kv_x_prev": [torch.zeros(b, D_KV, device=dev, dtype=dt) for _ in range(2)],
            "kv_k_tape": [torch.zeros(b, MAX_M_KV, D_KV, device=dev, dtype=dt) for _ in range(2)],
            "kv_v_tape": [torch.zeros(b, MAX_M_KV, D_KV, device=dev, dtype=dt) for _ in range(2)],
            "kv_filled": [torch.zeros(b, MAX_M_KV, device=dev, dtype=dt) for _ in range(2)],
            "kv_ptr": [
                torch.cat(
                    [torch.ones(b, 1, device=dev, dtype=dt), torch.zeros(b, MAX_M_KV - 1, device=dev, dtype=dt)],
                    dim=-1,
                )
                for _ in range(2)
            ],
        }

    def _forward_kv_seq(
        self,
        kv_state: dict[str, Any],
        v_hat_seq: torch.Tensor,
        valid_blk: torch.Tensor,
        started_init: torch.Tensor,
        eager_reference: bool = False,
        ckpt_stride: int | None = None,
    ) -> torch.Tensor:
        all_valid = bool(valid_blk.all())
        kv_h = self.kv_in(v_hat_seq)
        stride = int(self.ckpt_stride if ckpt_stride is None else ckpt_stride)
        use_cuda_op = (not eager_reference) and kv_h.is_cuda

        for li, blk in enumerate(self.kv_blocks):
            x_all = blk.ln1(kv_h)
            if all_valid and bool(started_init.all()):
                xp_all = torch.cat([kv_state["kv_x_prev"][li].unsqueeze(1), x_all[:, :-1]], dim=1)
                kv_state["kv_x_prev"][li] = x_all[:, -1]
            elif all_valid and not bool(started_init.any()):
                xp_all = F.pad(x_all[:, :-1], (0, 0, 1, 0))
                kv_state["kv_x_prev"][li] = x_all[:, -1]
            else:
                x_prev = kv_state["kv_x_prev"][li] * started_init.to(dtype=x_all.dtype).unsqueeze(-1)
                xp_list = []
                st_cur = started_init
                for t, xt in enumerate(x_all.unbind(1)):
                    vt = valid_blk[:, t]
                    xp_list.append(x_prev * st_cur.to(dtype=x_all.dtype).unsqueeze(-1))
                    x_prev = torch.where(vt.unsqueeze(-1), xt, x_prev)
                    st_cur = st_cur | vt
                xp_all = torch.stack(xp_list, dim=1)
                kv_state["kv_x_prev"][li] = x_prev

            g_all = torch.sigmoid(blk.w_g(torch.cat([x_all, xp_all], dim=-1)))
            k_all = blk.wk_tape(xp_all)
            v_all = blk.wv_tape(x_all)
            q_all = blk.wq_tape(x_all)

            k_tape = kv_state["kv_k_tape"][li]
            v_tape = kv_state["kv_v_tape"][li]
            filled = kv_state["kv_filled"][li]
            ptr = kv_state["kv_ptr"][li]

            if use_cuda_op:
                assert hybrid_kv_ring_snap_autograd is not None, "imm_kernels.persistent_cabinet_snap_cuda unavailable"
                kv_seq, k_t, v_t, f_t, p_t = hybrid_kv_ring_snap_autograd(
                    q_all, k_all, v_all, g_all, valid_blk, k_tape, v_tape, filled, ptr, ckpt_stride=stride
                )
            else:
                assert reference_kv_ring_snap is not None, "imm_kernels.persistent_cabinet_snap_cuda unavailable"
                kv_seq, k_t, v_t, f_t, p_t = reference_kv_ring_snap(
                    q_all, k_all, v_all, g_all, valid_blk, k_tape, v_tape, filled, ptr
                )

            kv_state["kv_k_tape"][li] = k_t
            kv_state["kv_v_tape"][li] = v_t
            kv_state["kv_filled"][li] = f_t
            kv_state["kv_ptr"][li] = p_t

            kv_h = kv_h + blk.wo_kv(kv_seq)
            kv_h = kv_h + blk.ff2(F.gelu(blk.ff1(blk.ln2(kv_h))))

        return self.kv_out(kv_h)

    def _rollout_from_dual(
        self,
        v_seq: torch.Tensor,
        u_seq: torch.Tensor,
        valid_blk: torch.Tensor,
        prefix_state: dict[str, Any] | None = None,
        eager_reference: bool = False,
        ckpt_stride: int | None = None,
        return_seq_logits: bool = False,
        soft_routing: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
        enforce_strict_fp32()
        b, t_len, _ = v_seq.shape
        dev, dt = v_seq.device, v_seq.dtype
        stride = int(self.ckpt_stride if ckpt_stride is None else ckpt_stride)

        base_ops = cayley_so(self.base_skew)
        bw = torch.softmax(self.w_base(u_seq), dim=-1)
        a0 = torch.einsum("btr,rij->btij", bw, base_ops)
        v0_seq = torch.einsum("btij,btj->bti", a0, v_seq)
        alpha = torch.sigmoid(self.w_gate(u_seq))
        erase_logit = self.w_erase(u_seq)
        aw = torch.softmax(self.w_anchor(u_seq), dim=-1)
        p_anc = torch.einsum("btr,rkd->btkd", aw, self.anchor_bank)
        g_roots = self.root_skew - self.root_skew.transpose(-1, -2)

        route_logits = self.w_route(u_seq)
        route_probs = torch.softmax(route_logits, dim=-1)
        if soft_routing:
            route_st = route_probs
        else:
            idx_hard = route_logits.argmax(dim=-1)
            route_hard = F.one_hot(idx_hard, num_classes=self.k_cab).to(dtype=dt)
            route_st = route_hard - route_probs.detach() + route_probs

        if self.use_u1_sinks:
            pi_m = torch.softmax(self.w_cluster(u_seq), dim=-1)
            c_cb: torch.Tensor | None = torch.einsum("btm,mk->btk", pi_m, self.C_m)
            p_cb: torch.Tensor | None = torch.einsum("btm,mkd->btkd", pi_m, self.P_km)
        else:
            c_cb = None
            p_cb = None

        if self.use_bilinear_coupling:
            phi_mat = torch.einsum("rka,ral->rkl", self.phi_u, self.phi_v)
            phi_mix = torch.softmax(self.w_phi_mix(u_seq), dim=-1)
            phi: torch.Tensor | None = torch.diag_embed(alpha) + torch.einsum("btr,rkl->btkl", phi_mix, phi_mat)
            psi_mat = torch.einsum("rka,ral->rkl", self.psi_u, self.psi_v)
            psi_mix = torch.softmax(self.w_psi_mix(u_seq), dim=-1)
            psi: torch.Tensor | None = torch.einsum("btr,rkl->btkl", psi_mix, psi_mat)
        else:
            phi = None
            psi = None

        beta = self._compute_beta(u_seq)
        self._last_beta = beta
        if beta is not None and bool(valid_blk.any()):
            beta_mean = beta.squeeze(-1)[valid_blk].mean()
        else:
            beta_mean = v_seq.new_zeros(())

        if self.use_mid_xattn:
            wq, wk, wv, gam = self.w_xattn_q.weight, self.w_xattn_k.weight, self.w_xattn_v.weight, self.gamma_attn
        else:
            wq, wk, wv, gam = self._dummy_wq, self._dummy_wk, self._dummy_wv, self._dummy_gamma_attn
        tq = self.theta_q if self.use_vec_riccati else self._dummy_theta_q
        eta_c = self.eta_crys if self.use_josephson_snap else None

        if prefix_state is None:
            cab_init = None
            kv_state = self._init_kv_state(b, dev, dt)
            started_init = torch.zeros(b, dtype=torch.bool, device=dev)
        else:
            cab_init = prefix_state["cab_init"]
            kv_state = {
                "kv_x_prev": list(prefix_state["kv_x_prev"]),
                "kv_k_tape": list(prefix_state["kv_k_tape"]),
                "kv_v_tape": list(prefix_state["kv_v_tape"]),
                "kv_filled": list(prefix_state["kv_filled"]),
                "kv_ptr": list(prefix_state["kv_ptr"]),
            }
            started_init = cab_init[7]

        active_iters = int(self.n_iters if self.training else getattr(self, "eval_n_iters", self.n_iters))  # type: ignore[attr-defined]
        if (not eager_reference) and v_seq.is_cuda:
            assert persistent_cabinet_snap_autograd is not None, "imm_kernels.persistent_cabinet_snap_cuda unavailable"
            out_cab = persistent_cabinet_snap_autograd(
                v_seq,
                v0_seq,
                alpha,
                erase_logit,
                p_anc,
                route_st,
                valid_blk,
                self.torus_theta,
                g_roots,
                wq,
                wk,
                wv,
                gam,
                tq,
                eta_crys=eta_c,
                c_cb=c_cb,
                p_cb=p_cb,
                phi=phi,
                psi=psi,
                beta=beta,
                init_state=cab_init,
                use_u1_sinks=self.use_u1_sinks,
                use_mid_xattn=self.use_mid_xattn,
                use_vec_riccati=self.use_vec_riccati,
                use_congruent_decay=self.use_congruent_decay,
                use_cayley_schur=self.use_cayley_schur,
                use_josephson_snap=self.use_josephson_snap,
                use_bilinear_coupling=self.use_bilinear_coupling,
                control_mode=self.control_mode,
                n_iters=active_iters,
                gamma_prior=self.gamma_prior,
                lambda_eq=self.lambda_eq,
                damping=self.damping,
                ckpt_stride=stride,
            )
        else:
            assert reference_cabinet_snap_rollout is not None, "imm_kernels.persistent_cabinet_snap_cuda unavailable"
            out_cab = reference_cabinet_snap_rollout(
                v_seq,
                v0_seq,
                alpha,
                erase_logit,
                p_anc,
                route_st,
                valid_blk,
                self.torus_theta,
                g_roots,
                wq,
                wk,
                wv,
                gam,
                tq,
                eta_crys=eta_c,
                c_cb=c_cb,
                p_cb=p_cb,
                phi=phi,
                psi=psi,
                beta=beta,
                init_state=cab_init,
                use_u1_sinks=self.use_u1_sinks,
                use_mid_xattn=self.use_mid_xattn,
                use_vec_riccati=self.use_vec_riccati,
                use_congruent_decay=self.use_congruent_decay,
                use_cayley_schur=self.use_cayley_schur,
                use_josephson_snap=self.use_josephson_snap,
                use_bilinear_coupling=self.use_bilinear_coupling,
                control_mode=self.control_mode,
                n_iters=active_iters,
                gamma_prior=self.gamma_prior,
                lambda_eq=self.lambda_eq,
                damping=self.damping,
            )

        (
            v_hat_seq,
            _v_last,
            _jac_last,
            lam_last,
            mu_slots_T,
            lam_slots_T,
            g_bar_T,
            v_prev_T,
            jac_prev_T,
            d_prev_st_T,
            started_T,
        ) = out_cab

        self._last_lam_slots = lam_slots_T
        self._last_v_seq = v_seq
        self._last_u_seq = u_seq
        self._last_v_hat_seq = v_hat_seq

        if t_len > 1:
            valid_trans = valid_blk[:, :-1] & valid_blk[:, 1:]
            if bool(valid_trans.any()):
                aux_mse = F.mse_loss(v_hat_seq[:, :-1][valid_trans], v_seq[:, 1:].detach()[valid_trans])
            else:
                aux_mse = v_seq.new_zeros(())
        else:
            aux_mse = v_seq.new_zeros(())

        kv_lg_seq = self._forward_kv_seq(
            kv_state, v_hat_seq, valid_blk, started_init, eager_reference=eager_reference, ckpt_stride=stride
        )

        eye_k = self._eye8.to(device=dev, dtype=dt)
        lam_last_sym = 0.5 * (lam_last + lam_last.transpose(-1, -2)) + self.damping * eye_k.unsqueeze(0)
        hinv_last = torch.cholesky_inverse(torch.linalg.cholesky(lam_last_sym))

        mix_last = torch.sigmoid(self.kv_mix(v_prev_T))
        l_raw_last = self.readout(v_prev_T) + mix_last * kv_lg_seq[:, -1]
        jl = torch.einsum("sd,bdk->bsk", self.readout.weight, jac_prev_T)
        l_var = F.relu(torch.einsum("bsk,bkl,bsl->bs", jl, hinv_last, jl))
        z_bar = l_raw_last.mean(dim=-1, keepdim=True)
        scale = torch.sqrt(1.0 + (math.pi / 8.0) * l_var)
        logits_cab_last = z_bar + (l_raw_last - z_bar) / scale

        next_state = {
            "cab_init": (mu_slots_T, lam_slots_T, g_bar_T, v_prev_T, jac_prev_T, d_prev_st_T, lam_last, started_T),
            "mu_slots": mu_slots_T,
            "lam_slots": lam_slots_T,
            "last_aux_mse": aux_mse,
            "last_beta_mean": beta_mean,
            **kv_state,
        }
        if return_seq_logits:
            mix_seq = torch.sigmoid(self.kv_mix(v_hat_seq))
            next_state["seq_logits"] = self.readout(v_hat_seq) + mix_seq * kv_lg_seq
        return v_prev_T, logits_cab_last, next_state


class IMMCoreSnapModel(_SnapCabinetMixin, nn.Module):
    """Stage 1.21:1 Core Knockout Model (J0..J3, ~88k non_emb, ShiftInvTrunkSnap + Snap CUDA Kernel)."""

    def __init__(
        self,
        vocab_size: int = STRESS_VOCAB_SIZE,
        ff_trunk: int = 106,
        ff_head: int = 64,
        ff_kv: int = 64,
        k_stages: int = K_STAGES,
        k_cab: int = K_CAB,
        use_u1_sinks: bool = True,
        use_mid_xattn: bool = True,
        use_vec_riccati: bool = True,
        use_congruent_decay: bool = True,
        use_cayley_schur: bool = True,
        use_josephson_snap: bool = True,
        use_bilinear_coupling: bool = True,
        beta_mode: str = "st4",
        control_mode: bool = False,
        n_iters: int = 1,
        eval_n_iters: int | None = None,
        theta_q_init: float = 3.0,
        gamma_prior: float = 0.3,
        lambda_eq: float = 0.3,
        damping: float = 0.02,
        ckpt_stride: int = 16,
    ) -> None:
        super().__init__()
        self.k_stages = int(k_stages)
        self.k_cab = int(k_cab)
        self.use_u1_sinks = bool(use_u1_sinks)
        self.use_mid_xattn = bool(use_mid_xattn)
        self.use_vec_riccati = bool(use_vec_riccati)
        self.use_congruent_decay = bool(use_congruent_decay)
        self.use_cayley_schur = bool(use_cayley_schur)
        self.use_josephson_snap = bool(use_josephson_snap)
        self.use_bilinear_coupling = bool(use_bilinear_coupling)
        self.beta_mode = str(beta_mode)
        self.control_mode = bool(control_mode)
        self.n_iters = int(n_iters)
        self.eval_n_iters = int(n_iters if eval_n_iters is None else eval_n_iters)
        self.gamma_prior = float(gamma_prior)
        self.lambda_eq = float(lambda_eq)
        self.damping = float(damping)
        self.ckpt_stride = int(ckpt_stride)

        self.emb = nn.Embedding(int(vocab_size), D_MODEL, padding_idx=STRESS_PAD)
        self.trunk = ShiftInvTrunkSnap(ff_dim=ff_trunk)
        self._init_cabinet_modules(
            ff_head=ff_head,
            ff_kv=ff_kv,
            theta_q_init=theta_q_init,
            include_aux_heads=True,
        )
        self._post_init_cabinet(xavier_linear=False)

    def encode_dual_with_valid(self, stream_tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        valid_blk = (stream_tokens != STRESS_PAD).any(dim=-1)
        h_clause = _encode_clauses_snap(self.emb, self.trunk, stream_tokens)
        h_clause = h_clause * valid_blk.unsqueeze(-1).to(dtype=h_clause.dtype)
        hs = h_clause + self.state_ff2(F.gelu(self.state_ff1(self.state_ln(h_clause))))
        ha = h_clause + self.act_ff2(F.gelu(self.act_ff1(self.act_ln(h_clause))))
        v_seq = self.ln_state(self.w_state(hs)) * valid_blk.unsqueeze(-1).to(dtype=h_clause.dtype)
        u_seq = self.ln_act(self.w_act(ha)) * valid_blk.unsqueeze(-1).to(dtype=h_clause.dtype)
        return v_seq, u_seq, valid_blk

    @torch.no_grad()
    def extract_beta_stats(self, stream_tokens: torch.Tensor) -> dict[str, torch.Tensor]:
        _, u_seq, valid_blk = self.encode_dual_with_valid(stream_tokens)
        beta = self._compute_beta(u_seq)
        if beta is None:
            beta_out = torch.ones_like(valid_blk, dtype=u_seq.dtype)
        else:
            beta_out = beta.squeeze(-1)
        return {"beta": beta_out, "valid_blk": valid_blk}

    def forward_stream(
        self,
        stream_tokens: torch.Tensor,
        reset_mask: torch.Tensor | None = None,
        eager_reference: bool = False,
        ckpt_stride: int | None = None,
        soft_routing: bool = False,
    ) -> torch.Tensor:
        del reset_mask
        v_seq, u_seq, valid_blk = self.encode_dual_with_valid(stream_tokens)
        _, _, st = self._rollout_from_dual(
            v_seq,
            u_seq,
            valid_blk,
            prefix_state=None,
            eager_reference=eager_reference,
            ckpt_stride=ckpt_stride,
            return_seq_logits=True,
            soft_routing=soft_routing,
        )
        self._last_aux_mse = st["last_aux_mse"]
        return st["seq_logits"]


class IMMSnapExtModel(_SnapCabinetMixin, nn.Module):
    """Stage 1.21:2 External Model (~250k non_emb: IMM-Analog-v120 & IMM-Snap-v121)."""

    def __init__(
        self,
        vocab_size: int = EXT_VOCAB_SIZE,
        ff_stem: int = 128,
        n_trunk_layers: int = 3,
        ff_trunk: int = 360,
        ff_head: int = 128,
        ff_kv: int = 64,
        block_size: int = BLOCK_SIZE,
        use_clause_stem: bool = True,
        use_u1_sinks: bool = True,
        use_mid_xattn: bool = True,
        use_vec_riccati: bool = True,
        use_congruent_decay: bool = True,
        use_cayley_schur: bool = True,
        use_josephson_snap: bool = True,
        use_bilinear_coupling: bool = True,
        beta_mode: str = "st4",
        control_mode: bool = False,
        n_iters: int = 1,
        eval_n_iters: int | None = None,
        theta_q_init: float = 3.0,
        gamma_prior: float = 0.3,
        lambda_eq: float = 0.3,
        damping: float = 0.02,
        ckpt_stride: int = 16,
        task: str = "both",
    ) -> None:
        super().__init__()
        self.k_stages = K_STAGES
        self.k_cab = K_CAB
        self.block_size = int(block_size)
        self.use_clause_stem = bool(use_clause_stem)
        self.use_u1_sinks = bool(use_u1_sinks)
        self.use_mid_xattn = bool(use_mid_xattn)
        self.use_vec_riccati = bool(use_vec_riccati)
        self.use_congruent_decay = bool(use_congruent_decay)
        self.use_cayley_schur = bool(use_cayley_schur)
        self.use_josephson_snap = bool(use_josephson_snap)
        self.use_bilinear_coupling = bool(use_bilinear_coupling)
        self.beta_mode = str(beta_mode)
        self.control_mode = bool(control_mode)
        self.n_iters = int(n_iters)
        self.eval_n_iters = int(n_iters if eval_n_iters is None else eval_n_iters)
        self.gamma_prior = float(gamma_prior)
        self.lambda_eq = float(lambda_eq)
        self.damping = float(damping)
        self.ckpt_stride = int(ckpt_stride)
        self.task = str(task)

        self.emb = nn.Embedding(int(vocab_size), D_MODEL, padding_idx=PAD_ID)
        if self.use_clause_stem:
            self.stem: nn.Module = ClauseRespectingLocalBlockStem(D_MODEL, ff_stem=ff_stem, block_size=self.block_size)
        else:
            self.stem = LocalBlockStem(D_MODEL, ff_stem=ff_stem, block_size=self.block_size)
        self.trunk_blocks = nn.ModuleList(
            [TrunkMLPBlock(D_MODEL, ff_dim=ff_trunk) for _ in range(int(n_trunk_layers))]
        )
        self._init_cabinet_modules(
            ff_head=ff_head,
            ff_kv=ff_kv,
            theta_q_init=theta_q_init,
            include_aux_heads=False,
        )
        if self.task in ("statebench", "both"):
            self.sb_score_head = nn.Linear(D_STATE + N_STATES, 1, bias=True)
        if self.task in ("babilong", "both"):
            self.bb_head = nn.Linear(D_STATE + N_STATES, len(ROOMS), bias=True)
        self._post_init_cabinet(xavier_linear=True)

    def encode_dual_with_valid(self, input_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if input_ids.dim() == 3:
            b, t_blk, l = input_ids.shape
            flat_ids = input_ids.reshape(b, t_blk * l)
        else:
            flat_ids = input_ids
        emb_seq = self.emb(flat_ids)
        h_blk, valid_blk = self.stem(emb_seq, flat_ids)
        for tb in self.trunk_blocks:
            h_blk = tb(h_blk)
        h_blk = h_blk * valid_blk.unsqueeze(-1).to(dtype=h_blk.dtype)
        hs = h_blk + self.state_ff2(F.gelu(self.state_ff1(self.state_ln(h_blk))))
        ha = h_blk + self.act_ff2(F.gelu(self.act_ff1(self.act_ln(h_blk))))
        v_seq = self.ln_state(self.w_state(hs)) * valid_blk.unsqueeze(-1).to(dtype=h_blk.dtype)
        u_seq = self.ln_act(self.w_act(ha)) * valid_blk.unsqueeze(-1).to(dtype=h_blk.dtype)
        return v_seq, u_seq, valid_blk

    @torch.no_grad()
    def extract_beta_stats(self, input_ids: torch.Tensor) -> dict[str, torch.Tensor]:
        """Diagnostic-only helper returning per-block write-hazard beta_t [B, T_blk] and valid_blk."""
        _, u_seq, valid_blk = self.encode_dual_with_valid(input_ids)
        beta = self._compute_beta(u_seq)
        if beta is None:
            beta_out = torch.ones_like(valid_blk, dtype=u_seq.dtype)
        else:
            beta_out = beta.squeeze(-1)
        return {"beta": beta_out, "valid_blk": valid_blk}

    def _rollout(
        self,
        input_ids: torch.Tensor,
        prefix_state: dict[str, Any] | None = None,
        eager_reference: bool = False,
        ckpt_stride: int | None = None,
        return_seq_logits: bool = False,
        soft_routing: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
        v_seq, u_seq, valid_blk = self.encode_dual_with_valid(input_ids)
        return self._rollout_from_dual(
            v_seq,
            u_seq,
            valid_blk,
            prefix_state=prefix_state,
            eager_reference=eager_reference,
            ckpt_stride=ckpt_stride,
            return_seq_logits=return_seq_logits,
            soft_routing=soft_routing,
        )

    def forward_babilong(
        self, input_ids: torch.Tensor, eager_reference: bool = False, ckpt_stride: int | None = None
    ) -> torch.Tensor:
        v_hat_last, logits_cab_last, st = self._rollout(
            input_ids, prefix_state=None, eager_reference=eager_reference, ckpt_stride=ckpt_stride
        )
        self._last_aux_mse = st["last_aux_mse"]
        self._last_beta_mean = st["last_beta_mean"]
        return self.bb_head(torch.cat([v_hat_last, logits_cab_last], dim=-1))

    def encode_prefix(
        self, prefix_ids: torch.Tensor, eager_reference: bool = False, ckpt_stride: int | None = None
    ) -> dict[str, Any]:
        _, _, state = self._rollout(
            prefix_ids, prefix_state=None, eager_reference=eager_reference, ckpt_stride=ckpt_stride
        )
        self._last_aux_mse = state["last_aux_mse"]
        self._last_beta_mean = state["last_beta_mean"]
        return state

    def score_choices(
        self,
        prefix_state: dict[str, Any],
        choices_ids: torch.Tensor,
        eager_reference: bool = False,
        ckpt_stride: int | None = None,
    ) -> torch.Tensor:
        b, n_ch, t_tok = choices_ids.shape

        def _exp_t(t: torch.Tensor) -> torch.Tensor:
            return t.unsqueeze(1).expand(b, n_ch, *t.shape[1:]).reshape(b * n_ch, *t.shape[1:]).clone()

        rep_state: dict[str, Any] = {
            "cab_init": tuple(_exp_t(x) for x in prefix_state["cab_init"]),
            "kv_x_prev": [_exp_t(x) for x in prefix_state["kv_x_prev"]],
            "kv_k_tape": [_exp_t(x) for x in prefix_state["kv_k_tape"]],
            "kv_v_tape": [_exp_t(x) for x in prefix_state["kv_v_tape"]],
            "kv_filled": [_exp_t(x) for x in prefix_state["kv_filled"]],
            "kv_ptr": [_exp_t(x) for x in prefix_state["kv_ptr"]],
        }
        v_hat_last, logits_cab_last, st_ch = self._rollout(
            choices_ids.reshape(b * n_ch, t_tok),
            prefix_state=rep_state,
            eager_reference=eager_reference,
            ckpt_stride=ckpt_stride,
        )
        self._last_aux_mse = prefix_state.get("last_aux_mse", v_hat_last.new_zeros(())) + st_ch["last_aux_mse"]
        self._last_beta_mean = 0.5 * (
            prefix_state.get("last_beta_mean", v_hat_last.new_zeros(())) + st_ch["last_beta_mean"]
        )
        return self.sb_score_head(torch.cat([v_hat_last, logits_cab_last], dim=-1)).view(b, n_ch)

    def forward_statebench(
        self,
        prefix_ids: torch.Tensor,
        choices_ids: torch.Tensor,
        eager_reference: bool = False,
        ckpt_stride: int | None = None,
    ) -> torch.Tensor:
        st = self.encode_prefix(prefix_ids, eager_reference=eager_reference, ckpt_stride=ckpt_stride)
        return self.score_choices(st, choices_ids, eager_reference=eager_reference, ckpt_stride=ckpt_stride)


def compute_o1_state_bytes_v121() -> int:
    """Exact per-stream O(1) recurrent state bytes for PersistentCabinetSnapAutograd + HybridKVRingSnapAutograd."""
    cab_floats = (
        K_CAB * K_STAGES
        + K_CAB * K_STAGES * K_STAGES
        + K_CAB * K_STAGES
        + D_STATE
        + D_STATE * K_STAGES
        + K_CAB
        + K_STAGES * K_STAGES
    )
    kv_floats = 2 * (D_KV + 2 * MAX_M_KV * D_KV + 2 * MAX_M_KV)
    return int(4 * (cab_floats + kv_floats) + 1)


class ZeroParamMajority:
    """0-parameter empirical majority-class baseline."""

    def __init__(self) -> None:
        self.bb_counts = np.zeros(len(ROOMS), dtype=np.float64)
        self.sb_counts = np.zeros(5, dtype=np.float64)

    def fit(self, bb_labels: list[int], sb_labels: list[int]) -> "ZeroParamMajority":
        for y in bb_labels:
            self.bb_counts[int(y)] += 1.0
        for y in sb_labels:
            self.sb_counts[int(y)] += 1.0
        return self

    def predict_babilong(self, n: int) -> np.ndarray:
        p = (self.bb_counts + 1e-6) / (self.bb_counts.sum() + 6e-6)
        lg = np.log(p)
        return np.broadcast_to(lg[None, :], (n, len(ROOMS))).copy()

    def predict_statebench(self, n: int) -> np.ndarray:
        p = (self.sb_counts + 1e-6) / (self.sb_counts.sum() + 5e-6)
        lg = np.log(p)
        return np.broadcast_to(lg[None, :], (n, 5)).copy()


class ZeroParamLastMention:
    """0-parameter token-subsequence recency baseline (scans raw input_ids ONLY)."""

    def __init__(self, room_token_patterns: dict[int, list[list[int]]]) -> None:
        self.room_token_patterns = {int(k): [list(p) for p in v] for k, v in room_token_patterns.items()}

    def predict_babilong(self, input_ids: torch.Tensor | np.ndarray) -> np.ndarray:
        arr = input_ids.detach().cpu().numpy() if isinstance(input_ids, torch.Tensor) else np.asarray(input_ids)
        b, _ = arr.shape
        logits = np.zeros((b, len(ROOMS)), dtype=np.float64)
        for i in range(b):
            row = arr[i].tolist()
            try:
                sep_pos = row.index(SEP_ID)
                ctx = row[:sep_pos]
            except ValueError:
                ctx = row
            best_pos = [-1] * len(ROOMS)
            n_ctx = len(ctx)
            for r_idx, pats in self.room_token_patterns.items():
                for pat in pats:
                    m = len(pat)
                    if m == 0 or m > n_ctx:
                        continue
                    for pos in range(n_ctx - m, -1, -1):
                        if ctx[pos : pos + m] == pat:
                            if pos > best_pos[r_idx]:
                                best_pos[r_idx] = pos
                            break
            mx = sorted(best_pos)[-1]
            if mx >= 0:
                denom = float(n_ctx - 1) if n_ctx > 1 else 1.0
                for r_idx, bp in enumerate(best_pos):
                    if bp >= 0:
                        logits[i, r_idx] = 2.0 + 8.0 * (bp / denom)
                    else:
                        logits[i, r_idx] = -2.0
        return logits

    def predict_statebench(
        self,
        prefix_ids: torch.Tensor | np.ndarray,
        choices_ids: torch.Tensor | np.ndarray,
    ) -> np.ndarray:
        p_arr = prefix_ids.detach().cpu().numpy() if isinstance(prefix_ids, torch.Tensor) else np.asarray(prefix_ids)
        c_arr = choices_ids.detach().cpu().numpy() if isinstance(choices_ids, torch.Tensor) else np.asarray(choices_ids)
        b, n_ch, _ = c_arr.shape
        logits = np.zeros((b, n_ch), dtype=np.float64)
        for i in range(b):
            p_toks = [t for t in p_arr[i].tolist() if t != PAD_ID]
            n_p = float(len(p_toks)) if len(p_toks) > 0 else 1.0
            last_pos: dict[int, float] = {}
            for pos, tok_id in enumerate(p_toks):
                last_pos[tok_id] = (pos + 1) / n_p
            for c in range(n_ch):
                c_toks = [t for t in c_arr[i, c].tolist() if t not in (PAD_ID, SEP_ID)]
                if c_toks:
                    logits[i, c] = float(np.mean([last_pos.get(t, 0.0) for t in c_toks]))
        return logits


def build_core_model_1_21(
    arm_name: str,
    gates: dict[str, Any] | None = None,
    device: torch.device | str = "cpu",
) -> nn.Module:
    """Instantiate 1.21:1 core model (~88k non_emb): J0..J3 or core GDN/CausalTF rivals."""
    enforce_strict_fp32()
    g = gates or {}
    ckpt_stride = int(g.get("ckpt_stride", 16))
    if arm_name == "CausalTF-RoPE-Fair":
        mod: nn.Module = CausalTFRoPECoreSnapModel(
            vocab_size=STRESS_VOCAB_SIZE,
            ff_trunk=int(g.get("core_ff_trunk_seq", 168)),
            ff_tf=int(g.get("core_ff_tf", 78)),
            n_layers=2,
        )
        return mod.to(device)
    if arm_name == "GatedDeltaNet-Fair":
        mod = GatedDeltaNetCoreSnapModel(
            vocab_size=STRESS_VOCAB_SIZE,
            ff_trunk=int(g.get("core_ff_trunk_seq", 168)),
            ff_dn=int(g.get("core_ff_dn", 74)),
            n_layers=2,
            ckpt_stride=ckpt_stride,
        )
        return mod.to(device)

    cfg = core_arm_cfg(arm_name)
    ff_by_arm = g.get("core_ff_trunk_by_arm", {})
    ff_trunk = int(ff_by_arm.get(arm_name, 134 if arm_name == "J0" else 106))
    mod = IMMCoreSnapModel(
        vocab_size=STRESS_VOCAB_SIZE,
        ff_trunk=ff_trunk,
        ff_head=int(g.get("core_ff_head", 64)),
        ff_kv=int(g.get("core_ff_kv", 64)),
        k_stages=int(g.get("k_stages", K_STAGES)),
        k_cab=int(g.get("k_cab", K_CAB)),
        use_u1_sinks=bool(cfg["use_u1_sinks"]),
        use_mid_xattn=bool(cfg["use_mid_xattn"]),
        use_vec_riccati=bool(cfg["use_vec_riccati"]),
        use_congruent_decay=bool(cfg["use_congruent_decay"]),
        use_cayley_schur=bool(cfg["use_cayley_schur"]),
        use_josephson_snap=bool(cfg["use_josephson_snap"]),
        use_bilinear_coupling=bool(cfg["use_bilinear_coupling"]),
        beta_mode=str(cfg["beta_mode"]),
        control_mode=bool(cfg["control_mode"]),
        n_iters=int(cfg["n_iters"]),
        eval_n_iters=int(cfg.get("eval_n_iters", cfg["n_iters"])),
        theta_q_init=float(cfg["theta_q_init"]),
        gamma_prior=float(g.get("gamma_prior", 0.3)),
        lambda_eq=float(g.get("lambda_eq", 0.3)),
        damping=float(g.get("damping", 0.02)),
        ckpt_stride=ckpt_stride,
    )
    return mod.to(device)


def build_ext_model_1_21(
    arm_name: str,
    gates: dict[str, Any] | None = None,
    device: torch.device | str = "cpu",
    task: str = "both",
) -> nn.Module:
    """Instantiate Stage 1.21:2 external neural model (~250k active non_emb params)."""
    enforce_strict_fp32()
    g = gates or {}
    vocab_size = int(g.get("vocab_size", EXT_VOCAB_SIZE))
    ff_stem = int(g.get("ff_stem", 128))
    ckpt_stride = int(g.get("ckpt_stride", 16))
    n_iters = int(g.get("iekf_iters", 1))
    gamma_prior = float(g.get("gamma_prior", 0.3))
    lambda_eq = float(g.get("lambda_eq", 0.3))
    damping = float(g.get("damping", 0.02))

    if arm_name == "CausalTF-RoPE-Fair":
        mod: nn.Module = CausalTFRoPEFairExt(
            vocab_size=vocab_size,
            ff_stem=ff_stem,
            ff_tf=int(g.get("ff_tf", 300)),
            n_layers=int(g.get("n_layers_seq", 4)),
            task=task,
        )
    elif arm_name == "GatedDeltaNet-Fair":
        mod = GatedDeltaNetFairExt(
            vocab_size=vocab_size,
            ff_stem=ff_stem,
            ff_dn=int(g.get("ff_dn", 296)),
            n_layers=int(g.get("n_layers_seq", 4)),
            ckpt_stride=ckpt_stride,
            task=task,
        )
    elif arm_name == "IMM-Analog-v120":
        mod = IMMSnapExtModel(
            vocab_size=vocab_size,
            ff_stem=ff_stem,
            n_trunk_layers=int(g.get("n_trunk_layers", 3)),
            ff_trunk=int(g.get("ff_trunk_analog", 360)),
            ff_head=int(g.get("ff_head", 128)),
            ff_kv=int(g.get("ff_kv", 64)),
            block_size=int(g.get("block_size", BLOCK_SIZE)),
            use_clause_stem=True,
            use_u1_sinks=True,
            use_mid_xattn=True,
            use_vec_riccati=True,
            use_congruent_decay=False,
            use_cayley_schur=False,
            use_josephson_snap=False,
            use_bilinear_coupling=True,
            beta_mode="sigmoid",
            control_mode=False,
            n_iters=n_iters,
            theta_q_init=-3.0,
            gamma_prior=gamma_prior,
            lambda_eq=lambda_eq,
            damping=damping,
            ckpt_stride=ckpt_stride,
            task=task,
        )
    elif arm_name == "IMM-Snap-v121":
        mod = IMMSnapExtModel(
            vocab_size=vocab_size,
            ff_stem=ff_stem,
            n_trunk_layers=int(g.get("n_trunk_layers", 3)),
            ff_trunk=int(g.get("ff_trunk_snap", 360)),
            ff_head=int(g.get("ff_head", 128)),
            ff_kv=int(g.get("ff_kv", 64)),
            block_size=int(g.get("block_size", BLOCK_SIZE)),
            use_clause_stem=True,
            use_u1_sinks=True,
            use_mid_xattn=True,
            use_vec_riccati=True,
            use_congruent_decay=True,
            use_cayley_schur=True,
            use_josephson_snap=True,
            use_bilinear_coupling=True,
            beta_mode="st4",
            control_mode=False,
            n_iters=n_iters,
            theta_q_init=3.0,
            gamma_prior=gamma_prior,
            lambda_eq=lambda_eq,
            damping=damping,
            ckpt_stride=ckpt_stride,
            task=task,
        )
    else:
        raise ValueError(f"Unknown 1.21 external neural arm: {arm_name}")
    return mod.to(device)
