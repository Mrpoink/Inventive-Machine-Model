"""Stage 1.22 Multi-Tier Multi-Head Scaling Architectures (S=250k, M=1M, L=4M, XL=10M, IEEE FP32)."""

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

import math
from typing import Any

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

from imm_kernels.gated_deltanet_autograd_cuda import (
    gated_deltanet_step_autograd,
    reference_gated_deltanet_step,
)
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
from imm_v1_11_1_stress.models import N_OPS, N_STATES, _init_weights, cayley_so
from imm_v1_11_1_stress.stats_utils import active_non_emb_params
from imm_v1_19_ext.datasets_1_19 import BLOCK_SIZE, PAD_ID, ROOMS, SEP_ID, VOCAB_SIZE

enforce_strict_fp32()

ARMS_1_22_ZERO: tuple[str, ...] = ("0p-Majority", "0p-LastMention")
ARMS_1_22_NEURAL: tuple[str, ...] = (
    "CausalTF-RoPE-Fair",
    "GatedDeltaNet-Fair",
    "IMM-Analog-Base",
    "IMM-Snap",
)
ARMS_1_22_ALL: tuple[str, ...] = ARMS_1_22_ZERO + ARMS_1_22_NEURAL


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
    if lam_kk.dim() == 4 and s_eta.dim() == 2:
        s_eta = s_eta.view(1, s_eta.shape[0], 1, s_eta.shape[1])
    elif lam_kk.dim() == 3 and s_eta.dim() == 2:
        s_eta = s_eta.unsqueeze(0)
    return 0.95 * s_eta * (lam_kk / (1.0 + lam_kk))


def compute_o1_state_bytes_v122(h_cab: int) -> int:
    """Exact per-stream O(1) recurrent state bytes for H_cab-head PersistentCabinetSnap + HybridKV."""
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
    return int(int(h_cab) * (4 * (cab_floats + kv_floats) + 1))


class LocalBlockStem(nn.Module):
    """Shared causal 8-token local block stem (AST-clean torch.where pad_mask)."""

    def __init__(self, d_model: int, ff_stem: int, block_size: int = BLOCK_SIZE) -> None:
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

    def __init__(self, d_model: int, ff_stem: int, block_size: int = BLOCK_SIZE) -> None:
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


class CausalTFRoPEBlockScale(nn.Module):
    """Parameterized Causal RoPE Transformer block (d_head = d_model // n_head = 16)."""

    def __init__(self, d_model: int, n_head: int, ff_dim: int) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.n_head = int(n_head)
        assert self.d_model % self.n_head == 0
        self.d_h = self.d_model // self.n_head
        self.ln1 = nn.LayerNorm(self.d_model)
        self.wq = nn.Linear(self.d_model, self.d_model, bias=False)
        self.wk = nn.Linear(self.d_model, self.d_model, bias=False)
        self.wv = nn.Linear(self.d_model, self.d_model, bias=False)
        self.wo = nn.Linear(self.d_model, self.d_model, bias=False)
        self.ln2 = nn.LayerNorm(self.d_model)
        self.ff1 = nn.Linear(self.d_model, int(ff_dim), bias=False)
        self.ff2 = nn.Linear(int(ff_dim), self.d_model, bias=False)

    def forward(
        self,
        hidden: torch.Tensor,
        valid_q: torch.Tensor,
        kv_cache: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
        pos_offset: int = 0,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        b, q_len, _ = hidden.shape
        x = self.ln1(hidden)
        q = _apply_rope_offset(self.wq(x).view(b, q_len, self.n_head, self.d_h).transpose(1, 2), pos_offset)
        k_new = _apply_rope_offset(self.wk(x).view(b, q_len, self.n_head, self.d_h).transpose(1, 2), pos_offset)
        v_new = self.wv(x).view(b, q_len, self.n_head, self.d_h).transpose(1, 2)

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

        out = out.transpose(1, 2).contiguous().view(b, q_len, self.d_model)
        hidden = hidden + self.wo(out)
        hidden = hidden + self.ff2(F.gelu(self.ff1(self.ln2(hidden))))
        hidden = hidden * valid_q.unsqueeze(-1).to(dtype=hidden.dtype)
        return hidden, (k_all, v_all, valid_k)


class CausalTFRoPEFairScale(nn.Module):
    """Multi-tier Causal RoPE Transformer baseline (pos_emb == 0, shared emb + LocalBlockStem)."""

    def __init__(
        self,
        d_model: int,
        n_head: int,
        n_layers: int,
        ff_stem: int,
        ff_tf: int,
        vocab_size: int = VOCAB_SIZE,
        block_size: int = BLOCK_SIZE,
        task: str = "both",
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.n_head = int(n_head)
        self.task = str(task)
        self.emb = nn.Embedding(int(vocab_size), self.d_model, padding_idx=PAD_ID)
        self.stem = LocalBlockStem(self.d_model, ff_stem=ff_stem, block_size=block_size)
        self.blocks = nn.ModuleList(
            [CausalTFRoPEBlockScale(self.d_model, self.n_head, ff_dim=ff_tf) for _ in range(int(n_layers))]
        )
        self.ln_out = nn.LayerNorm(self.d_model)
        if self.task in ("statebench", "both"):
            self.sb_score_head = nn.Linear(self.d_model, 1, bias=True)
        if self.task in ("babilong", "both"):
            self.bb_head = nn.Linear(self.d_model, len(ROOMS), bias=True)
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
            "t_pfx": int(prefix_ids.shape[1] // self.stem.block_size),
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


class GatedDeltaNetBlockScale(nn.Module):
    """Parameterized Causal GatedDeltaNet block backed by gated_deltanet_step_autograd on CUDA."""

    def __init__(self, d_model: int, n_head: int, ff_dim: int, ckpt_stride: int = 16) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.n_head = int(n_head)
        assert self.d_model % self.n_head == 0
        self.d_h = self.d_model // self.n_head
        self.ckpt_stride = int(ckpt_stride)
        self.ln1 = nn.LayerNorm(self.d_model)
        self.wq = nn.Linear(self.d_model, self.d_model, bias=False)
        self.wk = nn.Linear(self.d_model, self.d_model, bias=False)
        self.wv = nn.Linear(self.d_model, self.d_model, bias=False)
        self.w_alpha = nn.Linear(self.d_model, self.n_head, bias=True)
        self.w_beta = nn.Linear(self.d_model, self.n_head, bias=True)
        self.wo = nn.Linear(self.d_model, self.d_model, bias=False)
        self.ln2 = nn.LayerNorm(self.d_model)
        self.ff1 = nn.Linear(self.d_model, int(ff_dim), bias=False)
        self.ff2 = nn.Linear(int(ff_dim), self.d_model, bias=False)

    def forward(
        self,
        hidden: torch.Tensor,
        valid_blk: torch.Tensor,
        init_state: torch.Tensor | None = None,
        eager_reference: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        b, k_len, _ = hidden.shape
        x = self.ln1(hidden)
        q = self.wq(x).view(b, k_len, self.n_head, self.d_h)
        k = F.normalize(self.wk(x).view(b, k_len, self.n_head, self.d_h), p=2, dim=-1, eps=1e-6)
        v = self.wv(x).view(b, k_len, self.n_head, self.d_h)
        alpha = torch.sigmoid(self.w_alpha(x))
        beta = 2.0 * torch.sigmoid(self.w_beta(x))

        if hidden.is_cuda and not eager_reference:
            o_seq, state = gated_deltanet_step_autograd(
                q, k, v, alpha, beta, valid_blk, init_state=init_state, ckpt_stride=self.ckpt_stride
            )
        else:
            o_seq, state = reference_gated_deltanet_step(
                q, k, v, alpha, beta, valid_blk, init_state=init_state
            )

        all_valid = bool(valid_blk.all())
        out_seq = self.wo(o_seq.reshape(b, k_len, self.d_model))
        if not all_valid:
            out_seq = out_seq * valid_blk.unsqueeze(-1).to(dtype=out_seq.dtype)
        hidden = hidden + out_seq
        ff_out = self.ff2(F.gelu(self.ff1(self.ln2(hidden))))
        if not all_valid:
            ff_out = ff_out * valid_blk.unsqueeze(-1).to(dtype=ff_out.dtype)
        hidden = hidden + ff_out
        return hidden, state


class GatedDeltaNetFairScale(nn.Module):
    """Multi-tier C++ GatedDeltaNet linear-RNN baseline (pos_emb == 0, shared emb + LocalBlockStem)."""

    def __init__(
        self,
        d_model: int,
        n_head: int,
        n_layers: int,
        ff_stem: int,
        ff_dn: int,
        vocab_size: int = VOCAB_SIZE,
        block_size: int = BLOCK_SIZE,
        ckpt_stride: int = 16,
        task: str = "both",
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.n_head = int(n_head)
        self.task = str(task)
        self.emb = nn.Embedding(int(vocab_size), self.d_model, padding_idx=PAD_ID)
        self.stem = LocalBlockStem(self.d_model, ff_stem=ff_stem, block_size=block_size)
        self.blocks = nn.ModuleList(
            [
                GatedDeltaNetBlockScale(self.d_model, self.n_head, ff_dim=ff_dn, ckpt_stride=ckpt_stride)
                for _ in range(int(n_layers))
            ]
        )
        self.ln_out = nn.LayerNorm(self.d_model)
        if self.task in ("statebench", "both"):
            self.sb_score_head = nn.Linear(self.d_model, 1, bias=True)
        if self.task in ("babilong", "both"):
            self.bb_head = nn.Linear(self.d_model, len(ROOMS), bias=True)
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


class TrunkMLPBlock(nn.Module):
    """Strictly block-local Pre-LN GELU residual trunk layer."""

    def __init__(self, d_model: int, ff_dim: int) -> None:
        super().__init__()
        self.ln = nn.LayerNorm(int(d_model))
        self.ff1 = nn.Linear(int(d_model), int(ff_dim), bias=False)
        self.ff2 = nn.Linear(int(ff_dim), int(d_model), bias=False)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return h + self.ff2(F.gelu(self.ff1(self.ln(h))))


class HeadLinear(nn.Module):
    """Batched independent per-head linear projection [H_cab, out_features, in_features] with zero loops."""

    def __init__(self, h_cab: int, in_features: int, out_features: int, bias: bool = True) -> None:
        super().__init__()
        self.h_cab = int(h_cab)
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.weight = nn.Parameter(torch.empty(self.h_cab, self.out_features, self.in_features))
        if bias:
            self.bias: nn.Parameter | None = nn.Parameter(torch.zeros(self.h_cab, self.out_features))
        else:
            self.bias = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 4:
            y = torch.einsum("bhti,hoi->bhto", x, self.weight)
            if self.bias is not None:
                y = y + self.bias.view(1, self.h_cab, 1, self.out_features)
            return y
        y = torch.einsum("bhi,hoi->bho", x, self.weight)
        if self.bias is not None:
            y = y + self.bias.view(1, self.h_cab, self.out_features)
        return y


class HeadLayerNorm(nn.Module):
    """Batched independent per-head LayerNorm [H_cab, dim] with zero Python loops over H_cab."""

    def __init__(self, h_cab: int, dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.h_cab = int(h_cab)
        self.dim = int(dim)
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(self.h_cab, self.dim))
        self.bias = nn.Parameter(torch.zeros(self.h_cab, self.dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_norm = F.layer_norm(x, (self.dim,), eps=self.eps)
        if x.dim() == 4:
            return x_norm * self.weight.view(1, self.h_cab, 1, self.dim) + self.bias.view(1, self.h_cab, 1, self.dim)
        return x_norm * self.weight.view(1, self.h_cab, self.dim) + self.bias.view(1, self.h_cab, self.dim)


class HybridKVHeadBlock(nn.Module):
    """Batched multi-head 16-slot causal pointer-tape HybridKV block."""

    def __init__(self, h_cab: int, d_kv: int = D_KV, m_kv: int = MAX_M_KV, ff_dim: int = 64) -> None:
        super().__init__()
        self.h_cab = int(h_cab)
        self.d_kv = int(d_kv)
        self.m_kv = int(m_kv)
        self.ln1 = HeadLayerNorm(self.h_cab, self.d_kv)
        self.w_g = HeadLinear(self.h_cab, 2 * self.d_kv, 1, bias=True)
        self.wk_tape = HeadLinear(self.h_cab, self.d_kv, self.d_kv, bias=False)
        self.wv_tape = HeadLinear(self.h_cab, self.d_kv, self.d_kv, bias=False)
        self.wq_tape = HeadLinear(self.h_cab, self.d_kv, self.d_kv, bias=False)
        self.wo_kv = HeadLinear(self.h_cab, self.d_kv, self.d_kv, bias=False)
        self.ln2 = HeadLayerNorm(self.h_cab, self.d_kv)
        self.ff1 = HeadLinear(self.h_cab, self.d_kv, int(ff_dim), bias=False)
        self.ff2 = HeadLinear(self.h_cab, int(ff_dim), self.d_kv, bias=False)


class IMMMultiHeadScaleModel(nn.Module):
    """Multi-tier Multi-Head IMM model (H_cab in {1, 2, 4, 8}) for IMM-Analog-Base & IMM-Snap."""

    def __init__(
        self,
        d_model: int,
        h_cab: int,
        n_trunk_layers: int,
        ff_stem: int,
        ff_trunk: int,
        ff_head: int,
        ff_kv: int,
        analog_mode: bool = False,
        vocab_size: int = VOCAB_SIZE,
        block_size: int = BLOCK_SIZE,
        k_stages: int = K_STAGES,
        k_cab: int = K_CAB,
        n_iters: int = 1,
        gamma_prior: float = 0.3,
        lambda_eq: float = 0.3,
        damping: float = 0.02,
        ckpt_stride: int = 16,
        task: str = "both",
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.h_cab = int(h_cab)
        self.k_stages = int(k_stages)
        self.k_cab = int(k_cab)
        self.block_size = int(block_size)
        self.analog_mode = bool(analog_mode)

        self.use_u1_sinks = True
        self.use_mid_xattn = True
        self.use_vec_riccati = True
        self.use_bilinear_coupling = True
        self.control_mode = False

        if self.analog_mode:
            self.use_congruent_decay = False
            self.use_cayley_schur = False
            self.use_josephson_snap = False
            self.beta_mode = "sigmoid"
            theta_q_init = -3.0
        else:
            self.use_congruent_decay = True
            self.use_cayley_schur = True
            self.use_josephson_snap = True
            self.beta_mode = "st4"
            theta_q_init = 3.0

        self.n_iters = int(n_iters)
        self.eval_n_iters = int(n_iters)
        self.gamma_prior = float(gamma_prior)
        self.lambda_eq = float(lambda_eq)
        self.damping = float(damping)
        self.ckpt_stride = int(ckpt_stride)
        self.task = str(task)
        self._theta_q_init = float(theta_q_init)

        self.emb = nn.Embedding(int(vocab_size), self.d_model, padding_idx=PAD_ID)
        self.stem = ClauseRespectingLocalBlockStem(self.d_model, ff_stem=ff_stem, block_size=self.block_size)
        self.trunk_blocks = nn.ModuleList(
            [TrunkMLPBlock(self.d_model, ff_dim=ff_trunk) for _ in range(int(n_trunk_layers))]
        )

        # Dual projection heads -> [B, H_cab, T_blk, D_STATE]
        self.state_ln = nn.LayerNorm(self.d_model)
        self.state_ff1 = nn.Linear(self.d_model, int(ff_head), bias=False)
        self.state_ff2 = nn.Linear(int(ff_head), self.d_model, bias=False)
        self.w_state = nn.Linear(self.d_model, self.h_cab * D_STATE, bias=False)
        self.ln_state = HeadLayerNorm(self.h_cab, D_STATE)

        self.act_ln = nn.LayerNorm(self.d_model)
        self.act_ff1 = nn.Linear(self.d_model, int(ff_head), bias=False)
        self.act_ff2 = nn.Linear(int(ff_head), self.d_model, bias=False)
        self.w_act = nn.Linear(self.d_model, self.h_cab * D_STATE, bias=False)
        self.ln_act = HeadLayerNorm(self.h_cab, D_STATE)

        # Batched per-head [H_cab, ...] algebraic cabinet parameters
        self.readout = HeadLinear(self.h_cab, D_STATE, N_STATES, bias=True)
        self.base_skew = nn.Parameter(torch.zeros(self.h_cab, N_OPS, D_STATE, D_STATE))
        self.w_base = HeadLinear(self.h_cab, D_STATE, N_OPS, bias=True)
        self.torus_theta = nn.Parameter(torch.zeros(self.h_cab, 4, 16))
        self.root_skew = nn.Parameter(torch.zeros(self.h_cab, 4, D_STATE, D_STATE))
        self.w_gate = HeadLinear(self.h_cab, D_STATE, self.k_stages, bias=True)
        self.w_erase = HeadLinear(self.h_cab, D_STATE, self.k_stages, bias=True)
        self.anchor_bank = nn.Parameter(torch.zeros(self.h_cab, N_OPS, self.k_stages, D_STATE))
        self.w_anchor = HeadLinear(self.h_cab, D_STATE, N_OPS, bias=True)
        self.w_route = HeadLinear(self.h_cab, D_STATE, self.k_cab, bias=True)

        self.C_m = nn.Parameter(torch.zeros(self.h_cab, 4, self.k_stages))
        self.P_km = nn.Parameter(torch.zeros(self.h_cab, 4, self.k_stages, D_STATE))
        self.w_cluster = HeadLinear(self.h_cab, D_STATE, 4, bias=True)

        self.w_xattn_q = nn.Parameter(torch.empty(self.h_cab, 16, D_STATE))
        self.w_xattn_k = nn.Parameter(torch.empty(self.h_cab, 16, self.k_stages))
        self.w_xattn_v = nn.Parameter(torch.empty(self.h_cab, D_STATE, self.k_stages))
        self.gamma_attn = nn.Parameter(torch.full((self.h_cab,), 0.10))
        self.theta_q = nn.Parameter(torch.full((self.h_cab, self.k_stages), self._theta_q_init))

        if self.use_josephson_snap:
            self.eta_crys: nn.Parameter | None = nn.Parameter(torch.zeros(self.h_cab, 4))
        else:
            self.eta_crys = None

        self.phi_u = nn.Parameter(torch.zeros(self.h_cab, N_OPS, self.k_stages, 2))
        self.phi_v = nn.Parameter(torch.zeros(self.h_cab, N_OPS, 2, self.k_stages))
        self.w_phi_mix = HeadLinear(self.h_cab, D_STATE, N_OPS, bias=True)
        self.psi_u = nn.Parameter(torch.zeros(self.h_cab, N_OPS, self.k_stages, 2))
        self.psi_v = nn.Parameter(torch.zeros(self.h_cab, N_OPS, 2, self.k_stages))
        self.w_psi_mix = HeadLinear(self.h_cab, D_STATE, N_OPS, bias=True)

        if self.beta_mode == "st4":
            self.w_beta = HeadLinear(self.h_cab, D_STATE, 1, bias=False)
            self.b_beta: nn.Parameter | None = nn.Parameter(torch.full((self.h_cab,), -0.80))
        else:
            self.w_beta = HeadLinear(self.h_cab, D_STATE, 1, bias=True)
            self.b_beta = None

        # Batched per-head HybridKV ring tape
        self.kv_in = HeadLinear(self.h_cab, D_STATE, D_KV, bias=False)
        self.kv_mix = HeadLinear(self.h_cab, D_STATE, 1, bias=True)
        self.kv_blocks = nn.ModuleList(
            [
                HybridKVHeadBlock(self.h_cab, D_KV, MAX_M_KV, ff_kv),
                HybridKVHeadBlock(self.h_cab, D_KV, MAX_M_KV, ff_kv),
            ]
        )
        self.kv_out = HeadLinear(self.h_cab, D_KV, N_STATES, bias=True)

        out_feat = self.h_cab * (D_STATE + N_STATES)
        if self.task in ("statebench", "both"):
            self.sb_score_head = nn.Linear(out_feat, 1, bias=True)
        if self.task in ("babilong", "both"):
            self.bb_head = nn.Linear(out_feat, len(ROOMS), bias=True)

        self.register_buffer("_eye8", torch.eye(K_STAGES), persistent=False)
        self._last_aux_mse: torch.Tensor = torch.zeros(())
        self._last_beta: torch.Tensor | None = None
        self._last_beta_mean: torch.Tensor = torch.zeros(())
        self._last_lam_slots: torch.Tensor | None = None

        self._post_init_weights()

    def _post_init_weights(self) -> None:
        _init_weights(self)
        with torch.no_grad():
            for name, param in self.named_parameters():
                if (
                    name.endswith(".weight")
                    and param.dim() >= 2
                    and "emb" not in name
                    and "ln" not in name
                    and "skew" not in name
                    and "bank" not in name
                ):
                    if param.dim() == 2:
                        nn.init.xavier_uniform_(param)
                    elif param.dim() == 3:
                        for h_i in range(param.shape[0]):
                            nn.init.xavier_uniform_(param[h_i])
            nn.init.xavier_uniform_(self.w_xattn_q.view(-1, D_STATE))
            nn.init.xavier_uniform_(self.w_xattn_k.view(-1, self.k_stages))
            nn.init.xavier_uniform_(self.w_xattn_v.view(-1, self.k_stages))
            nn.init.normal_(self.torus_theta, mean=0.0, std=0.6)
            nn.init.normal_(self.root_skew, mean=0.0, std=0.25)
            nn.init.normal_(self.anchor_bank, mean=0.0, std=0.2)
            assert self.w_erase.bias is not None
            self.w_erase.bias.fill_(-1.5)
            for blk in self.kv_blocks:
                assert blk.w_g.bias is not None
                blk.w_g.bias.fill_(-1.0)
            nn.init.normal_(self.P_km, mean=0.0, std=0.2)
            self.C_m.fill_(-0.5)
            self.gamma_attn.fill_(0.10)
            self.theta_q.fill_(self._theta_q_init)
            if self.eta_crys is not None:
                self.eta_crys.zero_()
            nn.init.normal_(self.phi_u, mean=0.0, std=0.05)
            nn.init.normal_(self.phi_v, mean=0.0, std=0.05)
            nn.init.normal_(self.psi_u, mean=0.0, std=0.05)
            nn.init.normal_(self.psi_v, mean=0.0, std=0.05)
            if self.beta_mode == "st4":
                nn.init.normal_(self.w_beta.weight, mean=0.0, std=0.25)
                assert self.b_beta is not None
                self.b_beta.fill_(-0.80)
            else:
                assert self.w_beta.bias is not None
                self.w_beta.bias.fill_(1.5)

    def _compute_beta(self, u_seq: torch.Tensor) -> torch.Tensor:
        if self.beta_mode == "st4":
            assert self.b_beta is not None
            u_t = self.w_beta(u_seq) - self.b_beta.view(1, self.h_cab, 1, 1)
            s_t = 0.5 * (1.0 + u_t * torch.rsqrt(1.0 + u_t * u_t))
            return (s_t * s_t) * (s_t * s_t)
        return torch.sigmoid(self.w_beta(u_seq))

    def _init_kv_state(self, b: int, dev: torch.device, dt: torch.dtype) -> dict[str, Any]:
        h = self.h_cab
        return {
            "kv_x_prev": [torch.zeros(b, h, D_KV, device=dev, dtype=dt) for _ in range(2)],
            "kv_k_tape": [torch.zeros(b, h, MAX_M_KV, D_KV, device=dev, dtype=dt) for _ in range(2)],
            "kv_v_tape": [torch.zeros(b, h, MAX_M_KV, D_KV, device=dev, dtype=dt) for _ in range(2)],
            "kv_filled": [torch.zeros(b, h, MAX_M_KV, device=dev, dtype=dt) for _ in range(2)],
            "kv_ptr": [
                torch.cat(
                    [
                        torch.ones(b, h, 1, device=dev, dtype=dt),
                        torch.zeros(b, h, MAX_M_KV - 1, device=dev, dtype=dt),
                    ],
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
        kv_h = self.kv_in(v_hat_seq)  # [B, H, T_blk, D_KV]
        stride = int(self.ckpt_stride if ckpt_stride is None else ckpt_stride)
        use_cuda_op = (not eager_reference) and kv_h.is_cuda

        for li, blk in enumerate(self.kv_blocks):
            x_all = blk.ln1(kv_h)
            if all_valid and bool(started_init.all()):
                xp_all = torch.cat([kv_state["kv_x_prev"][li].unsqueeze(2), x_all[:, :, :-1]], dim=2)
                kv_state["kv_x_prev"][li] = x_all[:, :, -1]
            elif all_valid and not bool(started_init.any()):
                xp_all = F.pad(x_all[:, :, :-1], (0, 0, 1, 0))
                kv_state["kv_x_prev"][li] = x_all[:, :, -1]
            else:
                b_sz, _, t_len, _ = x_all.shape
                x_prev_0 = kv_state["kv_x_prev"][li] * started_init.to(dtype=x_all.dtype).unsqueeze(-1)
                buf = torch.cat([x_prev_0.unsqueeze(2), x_all], dim=2)
                pos = torch.arange(1, t_len + 1, device=x_all.device, dtype=torch.int64).unsqueeze(0)
                valid_pos = torch.where(valid_blk, pos, pos.new_zeros(()))
                cum_last, _ = torch.cummax(valid_pos, dim=1)
                src_idx = F.pad(cum_last[:, :-1], (1, 0), value=0)
                xp_all = buf.gather(2, src_idx.view(b_sz, 1, t_len, 1).expand(b_sz, self.h_cab, t_len, D_KV))
                kv_state["kv_x_prev"][li] = buf.gather(
                    2, cum_last[:, -1].view(b_sz, 1, 1, 1).expand(b_sz, self.h_cab, 1, D_KV)
                ).squeeze(2)

            g_all = torch.sigmoid(blk.w_g(torch.cat([x_all, xp_all], dim=-1)))
            k_all = blk.wk_tape(xp_all)
            v_all = blk.wv_tape(x_all)
            q_all = blk.wq_tape(x_all)

            k_tape = kv_state["kv_k_tape"][li]
            v_tape = kv_state["kv_v_tape"][li]
            filled = kv_state["kv_filled"][li]
            ptr = kv_state["kv_ptr"][li]

            if use_cuda_op:
                kv_seq, k_t, v_t, f_t, p_t = hybrid_kv_ring_snap_autograd(
                    q_all, k_all, v_all, g_all, valid_blk, k_tape, v_tape, filled, ptr, ckpt_stride=stride
                )
            else:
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

    def encode_dual_with_valid(self, input_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if input_ids.dim() == 3:
            b, t_blk, l = input_ids.shape
            flat_ids = input_ids.reshape(b, t_blk * l)
        else:
            flat_ids = input_ids
            b = int(flat_ids.shape[0])
        emb_seq = self.emb(flat_ids)
        h_blk, valid_blk = self.stem(emb_seq, flat_ids)
        for tb in self.trunk_blocks:
            h_blk = tb(h_blk)
        t_blk_n = int(h_blk.shape[1])
        v_f = valid_blk.unsqueeze(-1).to(dtype=h_blk.dtype)
        h_blk = h_blk * v_f

        hs = h_blk + self.state_ff2(F.gelu(self.state_ff1(self.state_ln(h_blk))))
        ha = h_blk + self.act_ff2(F.gelu(self.act_ff1(self.act_ln(h_blk))))

        v_raw = self.w_state(hs).view(b, t_blk_n, self.h_cab, D_STATE).transpose(1, 2)
        u_raw = self.w_act(ha).view(b, t_blk_n, self.h_cab, D_STATE).transpose(1, 2)
        v_seq = self.ln_state(v_raw) * valid_blk.view(b, 1, t_blk_n, 1).to(dtype=h_blk.dtype)
        u_seq = self.ln_act(u_raw) * valid_blk.view(b, 1, t_blk_n, 1).to(dtype=h_blk.dtype)
        return v_seq, u_seq, valid_blk

    @torch.no_grad()
    def extract_beta_stats(self, input_ids: torch.Tensor) -> dict[str, torch.Tensor]:
        """Diagnostic-only helper returning per-block mean write-hazard beta_t [B, T_blk] and valid_blk."""
        _, u_seq, valid_blk = self.encode_dual_with_valid(input_ids)
        beta = self._compute_beta(u_seq)  # [B, H_cab, T_blk, 1]
        return {"beta": beta.squeeze(-1).mean(dim=1), "valid_blk": valid_blk}

    def _rollout_from_dual(
        self,
        v_seq: torch.Tensor,
        u_seq: torch.Tensor,
        valid_blk: torch.Tensor,
        prefix_state: dict[str, Any] | None = None,
        eager_reference: bool = False,
        ckpt_stride: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
        enforce_strict_fp32()
        b, _, t_len, _ = v_seq.shape
        dev, dt = v_seq.device, v_seq.dtype
        stride = int(self.ckpt_stride if ckpt_stride is None else ckpt_stride)

        base_ops = cayley_so(self.base_skew)  # [H, R, 32, 32]
        bw = torch.softmax(self.w_base(u_seq), dim=-1)  # [B, H, T, R]
        a0 = torch.einsum("bhtr,hrij->bhtij", bw, base_ops)
        v0_seq = torch.einsum("bhtij,bhtj->bhti", a0, v_seq)
        alpha = torch.sigmoid(self.w_gate(u_seq))
        erase_logit = self.w_erase(u_seq)
        aw = torch.softmax(self.w_anchor(u_seq), dim=-1)
        p_anc = torch.einsum("bhtr,hrkd->bhtkd", aw, self.anchor_bank)
        g_roots = self.root_skew - self.root_skew.transpose(-1, -2)

        route_logits = self.w_route(u_seq)
        route_probs = torch.softmax(route_logits, dim=-1)
        idx_hard = route_logits.argmax(dim=-1)
        route_hard = F.one_hot(idx_hard, num_classes=self.k_cab).to(dtype=dt)
        route_st = route_hard - route_probs.detach() + route_probs

        pi_m = torch.softmax(self.w_cluster(u_seq), dim=-1)
        c_cb = torch.einsum("bhtm,hmk->bhtk", pi_m, self.C_m)
        p_cb = torch.einsum("bhtm,hmkd->bhtkd", pi_m, self.P_km)

        phi_mat = torch.einsum("hrka,hral->hrkl", self.phi_u, self.phi_v)
        phi_mix = torch.softmax(self.w_phi_mix(u_seq), dim=-1)
        phi = torch.diag_embed(alpha) + torch.einsum("bhtr,hrkl->bhtkl", phi_mix, phi_mat)

        psi_mat = torch.einsum("hrka,hral->hrkl", self.psi_u, self.psi_v)
        psi_mix = torch.softmax(self.w_psi_mix(u_seq), dim=-1)
        psi = torch.einsum("bhtr,hrkl->bhtkl", psi_mix, psi_mat)

        beta = self._compute_beta(u_seq)  # [B, H, T, 1]
        self._last_beta = beta
        if bool(valid_blk.any()):
            beta_mean = beta.squeeze(-1).transpose(1, 2)[valid_blk].mean()
        else:
            beta_mean = v_seq.new_zeros(())

        if prefix_state is None:
            cab_init = None
            kv_state = self._init_kv_state(b, dev, dt)
            started_init = torch.zeros(b, self.h_cab, dtype=torch.bool, device=dev)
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

        active_iters = int(self.n_iters if self.training else self.eval_n_iters)
        if (not eager_reference) and v_seq.is_cuda:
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
                self.w_xattn_q,
                self.w_xattn_k,
                self.w_xattn_v,
                self.gamma_attn,
                self.theta_q,
                eta_crys=self.eta_crys,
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
                self.w_xattn_q,
                self.w_xattn_k,
                self.w_xattn_v,
                self.gamma_attn,
                self.theta_q,
                eta_crys=self.eta_crys,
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

        if t_len > 1:
            valid_trans = valid_blk[:, :-1] & valid_blk[:, 1:]
            if bool(valid_trans.any()):
                aux_mse = F.mse_loss(
                    v_hat_seq.transpose(1, 2)[:, :-1][valid_trans],
                    v_seq.transpose(1, 2)[:, 1:].detach()[valid_trans],
                )
            else:
                aux_mse = v_seq.new_zeros(())
        else:
            aux_mse = v_seq.new_zeros(())

        kv_lg_seq = self._forward_kv_seq(
            kv_state, v_hat_seq, valid_blk, started_init, eager_reference=eager_reference, ckpt_stride=stride
        )

        eye_k = self._eye8.to(device=dev, dtype=dt)
        lam_last_sym = 0.5 * (lam_last + lam_last.transpose(-1, -2)) + self.damping * eye_k.view(1, 1, K_STAGES, K_STAGES)
        hinv_last = torch.cholesky_inverse(torch.linalg.cholesky(lam_last_sym))

        mix_last = torch.sigmoid(self.kv_mix(v_prev_T))
        l_raw_last = self.readout(v_prev_T) + mix_last * kv_lg_seq[:, :, -1]
        jl = torch.einsum("hsd,bhdk->bhsk", self.readout.weight, jac_prev_T)
        l_var = F.relu(torch.einsum("bhsk,bhkl,bhsl->bhs", jl, hinv_last, jl))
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
        return v_prev_T, logits_cab_last, next_state

    def forward_babilong(
        self, input_ids: torch.Tensor, eager_reference: bool = False, ckpt_stride: int | None = None
    ) -> torch.Tensor:
        b = int(input_ids.shape[0])
        v_seq, u_seq, valid_blk = self.encode_dual_with_valid(input_ids)
        v_hat_last, logits_cab_last, st = self._rollout_from_dual(
            v_seq, u_seq, valid_blk, prefix_state=None, eager_reference=eager_reference, ckpt_stride=ckpt_stride
        )
        self._last_aux_mse = st["last_aux_mse"]
        self._last_beta_mean = st["last_beta_mean"]
        feat = torch.cat([v_hat_last, logits_cab_last], dim=-1).reshape(b, self.h_cab * (D_STATE + N_STATES))
        return self.bb_head(feat)

    def encode_prefix(
        self, prefix_ids: torch.Tensor, eager_reference: bool = False, ckpt_stride: int | None = None
    ) -> dict[str, Any]:
        v_seq, u_seq, valid_blk = self.encode_dual_with_valid(prefix_ids)
        _, _, state = self._rollout_from_dual(
            v_seq, u_seq, valid_blk, prefix_state=None, eager_reference=eager_reference, ckpt_stride=ckpt_stride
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
        v_seq, u_seq, valid_blk = self.encode_dual_with_valid(choices_ids.reshape(b * n_ch, t_tok))
        v_hat_last, logits_cab_last, st_ch = self._rollout_from_dual(
            v_seq, u_seq, valid_blk, prefix_state=rep_state, eager_reference=eager_reference, ckpt_stride=ckpt_stride
        )
        self._last_aux_mse = prefix_state.get("last_aux_mse", v_hat_last.new_zeros(())) + st_ch["last_aux_mse"]
        self._last_beta_mean = 0.5 * (
            prefix_state.get("last_beta_mean", v_hat_last.new_zeros(())) + st_ch["last_beta_mean"]
        )
        feat = torch.cat([v_hat_last, logits_cab_last], dim=-1).reshape(b * n_ch, self.h_cab * (D_STATE + N_STATES))
        return self.sb_score_head(feat).view(b, n_ch)

    def forward_statebench(
        self,
        prefix_ids: torch.Tensor,
        choices_ids: torch.Tensor,
        eager_reference: bool = False,
        ckpt_stride: int | None = None,
    ) -> torch.Tensor:
        st = self.encode_prefix(prefix_ids, eager_reference=eager_reference, ckpt_stride=ckpt_stride)
        return self.score_choices(st, choices_ids, eager_reference=eager_reference, ckpt_stride=ckpt_stride)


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


def assert_model_parity_scale(
    model: nn.Module,
    label: str,
    param_band: tuple[int, int],
    min_d_ff: int = 64,
    min_d_ff_kv: int = 32,
) -> dict[str, int]:
    """Verify pos_emb == 0, d_ff >= min_d_ff (or min_d_ff_kv), and active non_emb inside tier band."""
    for name, mod in model.named_modules():
        if "pos" in name and isinstance(mod, nn.Embedding):
            raise AssertionError(f"{label}: pos_emb forbidden ({name})")
        if hasattr(mod, "ff1") and hasattr(mod, "ff2"):
            ff1 = getattr(mod, "ff1")
            if isinstance(ff1, (nn.Linear, HeadLinear)):
                req = int(min_d_ff_kv) if "kv" in name.lower() else int(min_d_ff)
                bound = req if req > int(ff1.in_features) else int(ff1.in_features)
                if int(ff1.out_features) < bound:
                    raise AssertionError(
                        f"{label}: {name}.ff1 out={ff1.out_features} < bound={bound}"
                    )
    bd = active_non_emb_params(model)
    lo, hi = int(param_band[0]), int(param_band[1])
    if not (lo <= bd["non_emb"] <= hi):
        raise AssertionError(f"{label}: non_emb={bd['non_emb']} outside [{lo}, {hi}]")
    return bd


def build_scale_model(
    arm_name: str,
    tier_name: str,
    gates: dict[str, Any],
    device: torch.device | str = "cpu",
    task: str = "both",
) -> nn.Module:
    """Instantiate a Stage 1.22 neural model for (arm_name, tier_name) and enforce Gate S1 band parity."""
    enforce_strict_fp32()
    tcfg = gates["tiers"][tier_name]
    vocab_size = int(gates.get("vocab_size", VOCAB_SIZE))
    block_size = int(gates.get("block_size", BLOCK_SIZE))
    ckpt_stride = int(gates.get("ckpt_stride", 16))
    d_model = int(tcfg["d_model"])
    n_head = int(tcfg["n_head"])
    h_cab = int(tcfg["H_cab"])
    ff_stem = int(tcfg["ff_stem"])

    if arm_name == "CausalTF-RoPE-Fair":
        mod: nn.Module = CausalTFRoPEFairScale(
            d_model=d_model,
            n_head=n_head,
            n_layers=int(tcfg["n_seq"]),
            ff_stem=ff_stem,
            ff_tf=int(tcfg["ff_tf"]),
            vocab_size=vocab_size,
            block_size=block_size,
            task=task,
        )
    elif arm_name == "GatedDeltaNet-Fair":
        mod = GatedDeltaNetFairScale(
            d_model=d_model,
            n_head=n_head,
            n_layers=int(tcfg["n_seq"]),
            ff_stem=ff_stem,
            ff_dn=int(tcfg["ff_dn"]),
            vocab_size=vocab_size,
            block_size=block_size,
            ckpt_stride=ckpt_stride,
            task=task,
        )
    elif arm_name in ("IMM-Analog-Base", "IMM-Snap"):
        mod = IMMMultiHeadScaleModel(
            d_model=d_model,
            h_cab=h_cab,
            n_trunk_layers=int(tcfg["n_trunk"]),
            ff_stem=ff_stem,
            ff_trunk=int(tcfg["ff_trunk"]),
            ff_head=int(tcfg["ff_head"]),
            ff_kv=int(tcfg["ff_kv"]),
            analog_mode=(arm_name == "IMM-Analog-Base"),
            vocab_size=vocab_size,
            block_size=block_size,
            k_stages=int(gates.get("k_stages", K_STAGES)),
            k_cab=int(gates.get("k_cab", K_CAB)),
            n_iters=int(gates.get("iekf_iters", 1)),
            gamma_prior=float(gates.get("gamma_prior", 0.3)),
            lambda_eq=float(gates.get("lambda_eq", 0.3)),
            damping=float(gates.get("damping", 0.02)),
            ckpt_stride=ckpt_stride,
            task=task,
        )
    else:
        raise ValueError(f"Unknown 1.22 neural arm: {arm_name}")

    assert_model_parity_scale(
        mod,
        f"{tier_name}/{arm_name}/{task}",
        tuple(tcfg["band"]),
        int(gates.get("min_d_ff", 64)),
        int(gates.get("min_d_ff_kv", 32)),
    )
    return mod.to(device)
