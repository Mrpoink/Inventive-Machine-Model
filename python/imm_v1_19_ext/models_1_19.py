"""Stage 1.19 External Benchmark Models (matched ~250k non_emb, shared E_tok + LocalBlockStem, zero regexes)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from imm_v1_11_1_stress.models import (
    D_KV,
    D_MODEL,
    D_STATE,
    HybridKVBlock,
    M_KV,
    N_HEAD,
    D_HEAD,
    N_OPS,
    N_STATES,
    _init_weights,
    cayley_so,
)
from imm_v1_12_tournament.trunks_1_12 import _build_torus_generators, _chunked_matrix_exp
from imm_v1_15_diagnostics.horizon_1_15_2 import StreamingKVStateO1, measure_kv_bytes
from imm_v1_18_core.cabinets_1_18 import calibrate_qout_for_model
from imm_v1_19_ext.datasets_1_19 import BLOCK_SIZE, PAD_ID, ROOMS, SEP_ID, VOCAB_SIZE

ARMS_1_19_ZERO: tuple[str, ...] = ("0p-Majority", "0p-LastMention")
ARMS_1_19_NEURAL: tuple[str, ...] = (
    "CausalTF-RoPE-Fair",
    "GatedDeltaNet-Fair",
    "IMM-Control",
    "IMM-ZeroScaffold",
)
ARMS_1_19_ALL: tuple[str, ...] = ARMS_1_19_ZERO + ARMS_1_19_NEURAL
K_STAGES = 8
K_CAB = 8


def enforce_strict_fp32() -> None:
    """Enforce strict IEEE FP32 across CUDA matmul and cuDNN convolutions."""
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


enforce_strict_fp32()


class LocalBlockStem(nn.Module):
    """Shared causal 8-token local block stem (identical architecture & weights spec across all 4 neural models)."""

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
        valid_blk = (~pad_mask.all(dim=-1)).view(b, t_blk)

        x = self.ln1(hidden)
        c_out = self.conv(F.pad(x.transpose(1, 2), (2, 0))).transpose(1, 2)
        hidden = hidden + c_out
        hidden = hidden + self.ff2(F.gelu(self.ff1(self.ln2(hidden))))
        hidden = hidden.masked_fill(pad_mask.unsqueeze(-1), 0.0)
        scores = self.pool_attn(self.ln_pool(hidden)).squeeze(-1).masked_fill(pad_mask, -1e9)
        w = torch.softmax(scores, dim=-1).masked_fill(pad_mask, 0.0)
        h_blk = (hidden * w.unsqueeze(-1)).sum(dim=1).view(b, t_blk, d)
        h_blk = h_blk * valid_blk.unsqueeze(-1).to(dtype=h_blk.dtype)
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
            causal = k_pos <= q_pos  # [Q, K]
            allow = causal.unsqueeze(0) & valid_k.unsqueeze(1)  # [B, Q, K]
            # Prevent NaN on leading all-PAD query blocks by unmasking position 0 (their output is masked by valid_q)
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
        vocab_size: int = VOCAB_SIZE,
        ff_stem: int = 128,
        ff_tf: int = 300,
        n_layers: int = 4,
    ) -> None:
        super().__init__()
        self.emb = nn.Embedding(int(vocab_size), D_MODEL, padding_idx=PAD_ID)
        self.stem = LocalBlockStem(D_MODEL, ff_stem=ff_stem, block_size=BLOCK_SIZE)
        self.blocks = nn.ModuleList([CausalTFRoPEBlockExt(ff_dim=ff_tf) for _ in range(int(n_layers))])
        self.ln_out = nn.LayerNorm(D_MODEL)
        self.sb_score_head = nn.Linear(D_MODEL, 1, bias=True)
        self.bb_head = nn.Linear(D_MODEL, len(ROOMS), bias=True)
        _init_weights(self)

    def encode_blocks(self, input_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        emb_seq = self.emb(input_ids)
        return self.stem(emb_seq, input_ids)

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

    def forward_statebench_full(self, full_ids_5: torch.Tensor) -> torch.Tensor:
        b, n_ch, t_tok = full_ids_5.shape
        h, valid = self.encode_blocks(full_ids_5.reshape(b * n_ch, t_tok))
        for blk in self.blocks:
            h, _ = blk(h, valid, kv_cache=None, pos_offset=0)
        return self.sb_score_head(self.ln_out(h[:, -1])).view(b, n_ch)


class GatedDeltaNetBlockExt(nn.Module):
    """Causal GatedDeltaNet linear-RNN block with explicit O(1) recurrent state & PAD-block skip."""

    def __init__(self, ff_dim: int = 296) -> None:
        super().__init__()
        self.d_h = D_HEAD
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
    ) -> tuple[torch.Tensor, torch.Tensor]:
        b, k_len, _ = hidden.shape
        x = self.ln1(hidden)
        q = self.wq(x).view(b, k_len, N_HEAD, self.d_h)
        k = F.normalize(self.wk(x).view(b, k_len, N_HEAD, self.d_h), p=2, dim=-1, eps=1e-6)
        v = self.wv(x).view(b, k_len, N_HEAD, self.d_h)
        alpha = torch.sigmoid(self.w_alpha(x))
        beta = 2.0 * torch.sigmoid(self.w_beta(x))

        state = (
            torch.zeros(b, N_HEAD, self.d_h, self.d_h, device=hidden.device, dtype=hidden.dtype)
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
            outs.append(o_t.reshape(b, D_MODEL))

        out_seq = self.wo(torch.stack(outs, dim=1))
        if not all_valid:
            out_seq = out_seq * valid_blk.unsqueeze(-1).to(dtype=out_seq.dtype)
        hidden = hidden + out_seq
        ff_out = self.ff2(F.gelu(self.ff1(self.ln2(hidden))))
        if not all_valid:
            ff_out = ff_out * valid_blk.unsqueeze(-1).to(dtype=ff_out.dtype)
        hidden = hidden + ff_out
        return hidden, state


class GatedDeltaNetFairExt(nn.Module):
    """4-layer GatedDeltaNet linear-RNN baseline (~250k non_emb, shared emb + LocalBlockStem)."""

    def __init__(
        self,
        vocab_size: int = VOCAB_SIZE,
        ff_stem: int = 128,
        ff_dn: int = 296,
        n_layers: int = 4,
    ) -> None:
        super().__init__()
        self.emb = nn.Embedding(int(vocab_size), D_MODEL, padding_idx=PAD_ID)
        self.stem = LocalBlockStem(D_MODEL, ff_stem=ff_stem, block_size=BLOCK_SIZE)
        self.blocks = nn.ModuleList([GatedDeltaNetBlockExt(ff_dim=ff_dn) for _ in range(int(n_layers))])
        self.ln_out = nn.LayerNorm(D_MODEL)
        self.sb_score_head = nn.Linear(D_MODEL, 1, bias=True)
        self.bb_head = nn.Linear(D_MODEL, len(ROOMS), bias=True)
        _init_weights(self)

    def encode_blocks(self, input_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        emb_seq = self.emb(input_ids)
        return self.stem(emb_seq, input_ids)

    def forward_babilong(self, input_ids: torch.Tensor) -> torch.Tensor:
        h, valid = self.encode_blocks(input_ids)
        for blk in self.blocks:
            h, _ = blk(h, valid, init_state=None)
        return self.bb_head(self.ln_out(h[:, -1]))

    def encode_prefix(self, prefix_ids: torch.Tensor) -> dict[str, Any]:
        h, valid = self.encode_blocks(prefix_ids)
        states = []
        for blk in self.blocks:
            h, st = blk(h, valid, init_state=None)
            states.append(st)
        return {"states": states, "batch_size": int(prefix_ids.shape[0])}

    def score_choices(self, prefix_state: dict[str, Any], choices_ids: torch.Tensor) -> torch.Tensor:
        b, n_ch, t_tok = choices_ids.shape
        h, valid = self.encode_blocks(choices_ids.reshape(b * n_ch, t_tok))
        for li, blk in enumerate(self.blocks):
            st_p = prefix_state["states"][li]
            st_rep = st_p.unsqueeze(1).expand(b, n_ch, *st_p.shape[1:]).reshape(b * n_ch, *st_p.shape[1:])
            h, _ = blk(h, valid, init_state=st_rep)
        return self.sb_score_head(self.ln_out(h[:, -1])).view(b, n_ch)

    def forward_statebench(self, prefix_ids: torch.Tensor, choices_ids: torch.Tensor) -> torch.Tensor:
        return self.score_choices(self.encode_prefix(prefix_ids), choices_ids)

    def forward_statebench_full(self, full_ids_5: torch.Tensor) -> torch.Tensor:
        b, n_ch, t_tok = full_ids_5.shape
        h, valid = self.encode_blocks(full_ids_5.reshape(b * n_ch, t_tok))
        for blk in self.blocks:
            h, _ = blk(h, valid, init_state=None)
        return self.sb_score_head(self.ln_out(h[:, -1])).view(b, n_ch)


class TrunkMLPBlock(nn.Module):
    """Strictly block-local Pre-LN GELU residual trunk layer (zero cross-block leakage)."""

    def __init__(self, d_model: int = D_MODEL, ff_dim: int = 376) -> None:
        super().__init__()
        self.ln = nn.LayerNorm(d_model)
        self.ff1 = nn.Linear(d_model, int(ff_dim), bias=False)
        self.ff2 = nn.Linear(int(ff_dim), d_model, bias=False)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return h + self.ff2(F.gelu(self.ff1(self.ln(h))))


class IMMCabinetExt(nn.Module):
    """Unified CUDA-compatible IMM cabinet architecture for IMM-Control (H0) and IMM-ZeroScaffold (I1/H5)."""

    def __init__(
        self,
        vocab_size: int = VOCAB_SIZE,
        ff_stem: int = 128,
        n_trunk_layers: int = 3,
        ff_trunk: int = 376,
        ff_head: int = 128,
        ff_kv: int = 64,
        zero_scaffold: bool = True,
        gamma_prior: float = 0.3,
        damping: float = 0.02,
    ) -> None:
        super().__init__()
        self.k_stages = K_STAGES
        self.k_cab = K_CAB
        self.zero_scaffold = bool(zero_scaffold)
        self.use_u1_sinks = bool(zero_scaffold)
        self.use_mid_xattn = bool(zero_scaffold)
        self.use_vec_riccati = bool(zero_scaffold)
        self.use_congruent_ci = bool(zero_scaffold)
        self.use_multistep_rollout = bool(zero_scaffold)
        self.gamma_prior = float(gamma_prior)
        self.damping = float(damping)

        self.emb = nn.Embedding(int(vocab_size), D_MODEL, padding_idx=PAD_ID)
        self.stem = LocalBlockStem(D_MODEL, ff_stem=ff_stem, block_size=BLOCK_SIZE)
        self.trunk_blocks = nn.ModuleList(
            [TrunkMLPBlock(D_MODEL, ff_dim=ff_trunk) for _ in range(int(n_trunk_layers))]
        )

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

        if self.use_vec_riccati:
            self.theta_q = nn.Parameter(torch.full((self.k_stages,), -3.0))

        self.kv_in = nn.Linear(D_STATE, D_KV, bias=False)
        self.kv_mix = nn.Linear(D_STATE, 1, bias=True)
        self.kv_blocks = nn.ModuleList([HybridKVBlock(D_KV, M_KV, ff_kv), HybridKVBlock(D_KV, M_KV, ff_kv)])
        self.kv_out = nn.Linear(D_KV, N_STATES, bias=True)

        self.sb_score_head = nn.Linear(D_STATE + N_STATES, 1, bias=True)
        self.bb_head = nn.Linear(D_STATE + N_STATES, len(ROOMS), bias=True)

        k_idx = torch.arange(4, dtype=torch.long).unsqueeze(1).expand(4, 4)
        p_idx = torch.arange(4, dtype=torch.long).unsqueeze(0).expand(4, 4)
        self.register_buffer("_torus_col_idx", 4 * k_idx + p_idx, persistent=False)
        self.register_buffer("_torus_ev_idx", 2 * (4 * k_idx + p_idx), persistent=False)
        self.register_buffer("_torus_k_grid", k_idx, persistent=False)
        self.register_buffer("_eye32", torch.eye(D_STATE), persistent=False)
        self.register_buffer("_eye8", torch.eye(K_STAGES), persistent=False)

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
                self.theta_q.fill_(-3.0)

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

    def encode_dual(self, stream_tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """CUDA-kernel-compatible encode_dual accepting [B, T_tok] or [B, T_blk, 8]."""
        v_seq, u_seq, _ = self.encode_dual_with_valid(stream_tokens)
        return v_seq, u_seq

    def step_features(self, u_seq: torch.Tensor) -> dict[str, torch.Tensor]:
        base_ops = cayley_so(self.base_skew)
        bw = torch.softmax(self.w_base(u_seq), dim=-1)
        a0 = torch.einsum("...r,rij->...ij", bw, base_ops)
        alpha = torch.sigmoid(self.w_gate(u_seq))
        erase_g = torch.sigmoid(self.w_erase(u_seq))
        aw = torch.softmax(self.w_anchor(u_seq), dim=-1)
        p_anc = torch.einsum("...r,rkd->...kd", aw, self.anchor_bank)
        gens = torch.cat(
            [_build_torus_generators(self.torus_theta), self.root_skew - self.root_skew.transpose(-1, -2)],
            dim=0,
        )
        out: dict[str, torch.Tensor] = {
            "a0": a0,
            "alpha": alpha,
            "erase_g": erase_g,
            "p_anc": p_anc,
            "gens": gens,
        }
        if self.use_u1_sinks:
            pi_m = torch.softmax(self.w_cluster(u_seq), dim=-1)
            out["c_cb"] = torch.einsum("...m,mk->...k", pi_m, self.C_m)
            out["p_cb"] = torch.einsum("...m,mkd->...kd", pi_m, self.P_km)
        return out

    def _torus_rot_mats(self, theta_torus: torch.Tensor) -> torch.Tensor:
        n = theta_torus.shape[0]
        w = self.torus_theta.gather(1, self._torus_col_idx)
        ang = theta_torus.unsqueeze(-1) * w.unsqueeze(0)
        c, s = torch.cos(ang), torch.sin(ang)
        mats = (
            self._eye32.to(device=theta_torus.device, dtype=theta_torus.dtype)
            .view(1, 1, D_STATE, D_STATE)
            .expand(n, 4, D_STATE, D_STATE)
            .clone()
        )
        ev = self._torus_ev_idx
        od = ev + 1
        kg = self._torus_k_grid
        mats[:, kg, ev, ev] = c
        mats[:, kg, ev, od] = -s
        mats[:, kg, od, ev] = s
        mats[:, kg, od, od] = c
        return mats

    def _effective_p_rho(
        self,
        erase_f: torch.Tensor,
        pa_f: torch.Tensor,
        m_f: torch.Tensor,
        c_cb_f: torch.Tensor | None = None,
        p_cb_f: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        th_m = torch.tanh(m_f)
        dth_dm = 1.0 - th_m * th_m
        if self.use_u1_sinks and c_cb_f is not None and p_cb_f is not None:
            p_eff = pa_f + 0.5 * th_m.unsqueeze(-1) * p_cb_f
            dp_dm = 0.5 * dth_dm.unsqueeze(-1) * p_cb_f
            sig_cb = torch.sigmoid(c_cb_f + (p_eff * p_cb_f).sum(dim=-1) / 8.0)
            dsig_dp_dot = sig_cb * (1.0 - sig_cb) * (p_cb_f * dp_dm).sum(dim=-1) / 8.0
            gate_base = 0.25 * sig_cb + 0.75 * (th_m * th_m)
            dgate_dm = 0.25 * dsig_dp_dot + 1.5 * th_m * dth_dm
        else:
            p_eff = pa_f
            dp_dm = torch.zeros_like(pa_f)
            gate_base = th_m * th_m
            dgate_dm = 2.0 * th_m * dth_dm
        rho_eff = erase_f * gate_base
        drho_dm = erase_f * dgate_dm
        return p_eff, dp_dm, rho_eff, drho_dm

    def riccati_diffuse_vec(self, lam: torch.Tensor) -> torch.Tensor:
        """Exact SPD Cholesky Information Riccati diffusion with static vector Q = diag(softplus(theta_q)^2)."""
        lam_sym = 0.5 * (lam + lam.transpose(-1, -2))
        chol_lam = torch.linalg.cholesky(lam_sym)
        p_prev = torch.cholesky_inverse(chol_lam)
        q_vec = F.softplus(self.theta_q)
        p_pred = p_prev + torch.diag_embed(q_vec * q_vec)
        chol_p = torch.linalg.cholesky(0.5 * (p_pred + p_pred.transpose(-1, -2)))
        lam_pred = torch.cholesky_inverse(chol_p)
        return 0.5 * (lam_pred + lam_pred.transpose(-1, -2))

    def apply_mid_cross_attention(self, v_mid: torch.Tensor, mu_slots: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        q = self.w_xattn_q(v_mid)
        k = self.w_xattn_k(mu_slots)
        v = self.w_xattn_v(mu_slots)
        scores = torch.einsum("nd,njd->nj", q, k) / 4.0
        attn_w = torch.softmax(scores, dim=-1)
        v_mid_out = v_mid + self.gamma_attn * torch.einsum("nj,njd->nd", attn_w, v)
        return v_mid_out, attn_w

    def _xattn_with_jac(
        self,
        v_mid: torch.Tensor,
        j_mid: torch.Tensor,
        mu_slots: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        v_mid_out, attn_w = self.apply_mid_cross_attention(v_mid, mu_slots)
        k_proj = self.w_xattn_k(mu_slots)
        v_proj = self.w_xattn_v(mu_slots)
        k_bar = (attn_w.unsqueeze(-1) * k_proj).sum(dim=1, keepdim=True)
        dk = k_proj - k_bar
        dq = self.w_xattn_q(j_mid.transpose(-1, -2))
        d_score = torch.einsum("nkd,njd->nkj", dq, dk) / 4.0
        d_w = d_score * attn_w.unsqueeze(1)
        d_ctx = torch.einsum("nkj,njd->ndk", d_w, v_proj)
        j_mid_out = j_mid + self.gamma_attn * d_ctx
        return v_mid_out, j_mid_out

    def apply_base_op(self, a0: torch.Tensor, v_in: torch.Tensor) -> torch.Tensor:
        return torch.bmm(a0.reshape(-1, D_STATE, D_STATE), v_in.reshape(-1, D_STATE, 1)).squeeze(-1).reshape(v_in.shape)

    def apply_monoid_and_jacobian(
        self,
        v0: torch.Tensor,
        alpha: torch.Tensor,
        erase_g: torch.Tensor,
        p_anc: torch.Tensor,
        m: torch.Tensor,
        gens: torch.Tensor,
        c_cb: torch.Tensor | None = None,
        p_cb: torch.Tensor | None = None,
        compute_jac: bool = True,
        mu_slots: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        orig = v0.shape[:-1]
        v_f = v0.reshape(-1, D_STATE)
        al_f = alpha.reshape(-1, self.k_stages)
        eg_f = erase_g.reshape(-1, self.k_stages)
        pa_f = p_anc.reshape(-1, self.k_stages, D_STATE)
        c_cb_f = c_cb.reshape(-1, self.k_stages) if (self.use_u1_sinks and c_cb is not None) else None
        p_cb_f = p_cb.reshape(-1, self.k_stages, D_STATE) if (self.use_u1_sinks and p_cb is not None) else None
        if m.shape[:-1] == orig:
            m_f = m.reshape(-1, self.k_stages)
        else:
            m_f = m.unsqueeze(1).expand(*orig, self.k_stages).reshape(-1, self.k_stages)
        n = v_f.shape[0]

        theta = al_f * m_f
        p_eff, dp_dm, rho_eff, drho_dm = self._effective_p_rho(eg_f, pa_f, m_f, c_cb_f, p_cb_f)

        mu_flat: torch.Tensor | None = None
        if self.use_mid_xattn and mu_slots is not None:
            k_cab = mu_slots.shape[-2]
            mu_flat = mu_slots.reshape(n, k_cab, self.k_stages)

        r_torus = self._torus_rot_mats(theta[:, :4])
        skew_r = (theta[:, 4:].unsqueeze(-1).unsqueeze(-1) * gens[4:].unsqueeze(0)).reshape(n * 4, D_STATE, D_STATE)
        r_roots = _chunked_matrix_exp(skew_r).view(n, 4, D_STATE, D_STATE)
        r_list = torch.cat([r_torus, r_roots], dim=1).unbind(1)
        c_keep = 1.0 - rho_eff
        dckeep_dm = -drho_dm

        if not compute_jac:
            v = v_f
            ck_l = c_keep.unbind(1)
            rho_l = rho_eff.unbind(1)
            p_l = p_eff.unbind(1)
            for k in range(self.k_stages):
                rk_v = torch.bmm(r_list[k], v.unsqueeze(-1)).squeeze(-1)
                v = ck_l[k].unsqueeze(-1) * rk_v + rho_l[k].unsqueeze(-1) * p_l[k]
                if k == 3 and mu_flat is not None:
                    v, _ = self.apply_mid_cross_attention(v, mu_flat)
            v_out = v.reshape(*orig, D_STATE)
            j_zero = v_f.new_zeros(*orig, D_STATE, self.k_stages)
            return v_out, j_zero

        ck_l = c_keep.unbind(1)
        dck_l = dckeep_dm.unbind(1)
        rho_l = rho_eff.unbind(1)
        drho_l = drho_dm.unbind(1)
        p_l = p_eff.unbind(1)
        dp_l = dp_dm.unbind(1)
        al_l = al_f.unbind(1)
        gT_l = gens.transpose(-1, -2).unbind(0)

        v = v_f
        j_mat: torch.Tensor | None = None
        for k in range(self.k_stages):
            rk_v = torch.bmm(r_list[k], v.unsqueeze(-1)).squeeze(-1)
            ck = ck_l[k].unsqueeze(-1)
            grk_v = torch.matmul(rk_v, gT_l[k]) * al_l[k].unsqueeze(-1)
            dv_dmk = (
                ck * grk_v
                + dck_l[k].unsqueeze(-1) * rk_v
                + drho_l[k].unsqueeze(-1) * p_l[k]
                + rho_l[k].unsqueeze(-1) * dp_l[k]
            )
            v = ck * rk_v + rho_l[k].unsqueeze(-1) * p_l[k]
            if j_mat is None:
                j_mat = dv_dmk.unsqueeze(-1)
            else:
                rk_j = torch.bmm(r_list[k], j_mat)
                j_mat = torch.cat([ck.unsqueeze(-1) * rk_j, dv_dmk.unsqueeze(-1)], dim=-1)
            if k == 3 and mu_flat is not None:
                v, j_mat = self._xattn_with_jac(v, j_mat, mu_flat)

        assert j_mat is not None
        v_out = v.reshape(*orig, D_STATE)
        j_out = j_mat.reshape(*orig, D_STATE, self.k_stages)
        return v_out, j_out

    def _init_diff_state(self, b: int, dev: torch.device, dt: torch.dtype) -> dict[str, Any]:
        eye_k = self._eye8.to(device=dev, dtype=dt)
        return {
            "mu_slots": torch.zeros(b, self.k_cab, self.k_stages, device=dev, dtype=dt),
            "lam_slots": (self.gamma_prior * eye_k).view(1, 1, self.k_stages, self.k_stages).expand(b, self.k_cab, self.k_stages, self.k_stages).clone(),
            "g_bar": torch.zeros(b, self.k_cab, self.k_stages, device=dev, dtype=dt),
            "v_prev": torch.zeros(b, D_STATE, device=dev, dtype=dt),
            "jac_prev": torch.zeros(b, D_STATE, self.k_stages, device=dev, dtype=dt),
            "hinv_prev": ((1.0 / self.gamma_prior) * eye_k).view(1, self.k_stages, self.k_stages).expand(b, self.k_stages, self.k_stages).clone(),
            "d_prev_st": torch.zeros(b, self.k_cab, device=dev, dtype=dt),
            "started": torch.zeros(b, dtype=torch.bool, device=dev),
            "kv_x_prev": [torch.zeros(b, D_KV, device=dev, dtype=dt) for _ in range(2)],
            "kv_k_tape": [torch.zeros(b, M_KV, D_KV, device=dev, dtype=dt) for _ in range(2)],
            "kv_v_tape": [torch.zeros(b, M_KV, D_KV, device=dev, dtype=dt) for _ in range(2)],
            "kv_filled": [torch.zeros(b, M_KV, device=dev, dtype=dt) for _ in range(2)],
            "kv_ptr": [
                torch.cat([torch.ones(b, 1, device=dev, dtype=dt), torch.zeros(b, M_KV - 1, device=dev, dtype=dt)], dim=-1)
                for _ in range(2)
            ],
        }

    def _forward_kv_seq_diff(
        self,
        state: dict[str, Any],
        v_hat_seq: torch.Tensor,
        valid_blk: torch.Tensor,
        started_init: torch.Tensor,
    ) -> torch.Tensor:
        """Vectorized HybridKV forward preserving exact O(1) prefix state across valid blocks."""
        b, t_len, _ = v_hat_seq.shape
        all_valid = bool(valid_blk.all())
        kv_h = self.kv_in(v_hat_seq)
        inv_sqrt = 1.0 / math.sqrt(float(D_KV))
        val_l = valid_blk.unbind(1) if not all_valid else None

        for li, blk in enumerate(self.kv_blocks):
            x_all = blk.ln1(kv_h)
            if all_valid and bool(started_init.all()):
                xp_all = torch.cat([state["kv_x_prev"][li].unsqueeze(1), x_all[:, :-1]], dim=1)
                state["kv_x_prev"][li] = x_all[:, -1]
            elif all_valid and not bool(started_init.any()):
                xp_all = F.pad(x_all[:, :-1], (0, 0, 1, 0))
                state["kv_x_prev"][li] = x_all[:, -1]
            else:
                x_prev = state["kv_x_prev"][li] * started_init.to(dtype=x_all.dtype).unsqueeze(-1)
                xp_list = []
                st_cur = started_init
                for t, xt in enumerate(x_all.unbind(1)):
                    vt = valid_blk[:, t]
                    xp_list.append(x_prev * st_cur.to(dtype=x_all.dtype).unsqueeze(-1))
                    x_prev = torch.where(vt.unsqueeze(-1), xt, x_prev)
                    st_cur = st_cur | vt
                xp_all = torch.stack(xp_list, dim=1)
                state["kv_x_prev"][li] = x_prev

            g_all = torch.sigmoid(blk.w_g(torch.cat([x_all, xp_all], dim=-1))).unbind(1)
            k_all = blk.wk_tape(xp_all).unsqueeze(2).unbind(1)
            v_all = blk.wv_tape(x_all).unsqueeze(2).unbind(1)
            q_all = blk.wq_tape(x_all).unsqueeze(2).unbind(1)

            k_tape = state["kv_k_tape"][li]
            v_tape = state["kv_v_tape"][li]
            filled = state["kv_filled"][li]
            ptr = state["kv_ptr"][li]

            kv_outs = []
            for t in range(t_len):
                scores = torch.bmm(q_all[t], k_tape.transpose(-1, -2)).squeeze(1) * inv_sqrt
                scores = scores + torch.log(filled.clamp_min(1e-8))
                attn = torch.softmax(scores, dim=-1)
                kv_t = torch.bmm(attn.unsqueeze(1), v_tape).squeeze(1)
                kv_outs.append(kv_t)

                w_t_kv = g_all[t] * ptr
                w_exp = w_t_kv.unsqueeze(-1)
                k_new = k_tape * (1.0 - w_exp) + w_exp * k_all[t]
                v_new = v_tape * (1.0 - w_exp) + w_exp * v_all[t]
                f_new = filled * (1.0 - w_t_kv) + w_t_kv
                p_new = (1.0 - g_all[t]) * ptr + g_all[t] * torch.roll(ptr, shifts=1, dims=-1)

                if val_l is not None:
                    vt = val_l[t]
                    vm1 = vt.view(b, 1)
                    vm2 = vt.view(b, 1, 1)
                    k_tape = torch.where(vm2, k_new, k_tape)
                    v_tape = torch.where(vm2, v_new, v_tape)
                    filled = torch.where(vm1, f_new, filled)
                    ptr = torch.where(vm1, p_new, ptr)
                else:
                    k_tape, v_tape, filled, ptr = k_new, v_new, f_new, p_new

            state["kv_k_tape"][li] = k_tape
            state["kv_v_tape"][li] = v_tape
            state["kv_filled"][li] = filled
            state["kv_ptr"][li] = ptr

            kv_h = kv_h + blk.wo_kv(torch.stack(kv_outs, dim=1))
            kv_h = kv_h + blk.ff2(F.gelu(blk.ff1(blk.ln2(kv_h))))

        return self.kv_out(kv_h)

    def _rollout_diff(
        self,
        input_ids: torch.Tensor,
        state: dict[str, Any] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
        """Differentiable O(1) cabinet rollout for training (matches CUDA/eager routing + Riccati/CI + KV)."""
        v_seq, u_seq, valid_blk = self.encode_dual_with_valid(input_ids)
        sf = self.step_features(u_seq)
        route_logits = self.w_route(u_seq)
        route_probs = torch.softmax(route_logits, dim=-1)
        idx_hard = route_logits.argmax(dim=-1)
        route_hard = F.one_hot(idx_hard, num_classes=self.k_cab).to(dtype=v_seq.dtype)
        route_st = route_hard - route_probs.detach() + route_probs

        b, t_len, _ = v_seq.shape
        dev, dt = v_seq.device, v_seq.dtype
        if state is None:
            state = self._init_diff_state(b, dev, dt)
        started_init = state["started"].clone()
        eye_k = self._eye8.to(device=dev, dtype=dt)
        c_cb, p_cb = sf.get("c_cb"), sf.get("p_cb")
        lam_last = state["lam_slots"][:, 0]

        v_seq_l = v_seq.unbind(1)
        a0_l = sf["a0"].unbind(1)
        al_l = sf["alpha"].unbind(1)
        eg_l = sf["erase_g"].unbind(1)
        pa_l = sf["p_anc"].unbind(1)
        ccb_l = c_cb.unbind(1) if c_cb is not None else None
        pcb_l = p_cb.unbind(1) if p_cb is not None else None
        r_l = route_st.unbind(1)
        val_l = valid_blk.unbind(1)
        v_hats: list[torch.Tensor] = []

        for t in range(t_len):
            val_t = val_l[t]
            if not bool(val_t.any()):
                v_hats.append(v_seq_l[t])
                continue
            all_valid = bool(val_t.all())
            started = state["started"]
            cont = started & val_t

            # Phase 1: 1-step differentiable Gauss-Newton / IEKF on previous active drawer
            if bool(cont.any()):
                mu_slots = state["mu_slots"]
                lam_slots = state["lam_slots"]
                d_prev_st = state["d_prev_st"]
                lam_p_raw = torch.einsum("bd,bdkl->bkl", d_prev_st, lam_slots)
                g_eye = self.gamma_prior * eye_k.view(1, self.k_stages, self.k_stages)
                lam_p_safe = torch.where(cont.view(b, 1, 1), lam_p_raw, g_eye)
                if self.use_vec_riccati:
                    lam_p = self.riccati_diffuse_vec(lam_p_safe)
                else:
                    g_hat = F.normalize(
                        torch.einsum("bdk,bd->bk", state["jac_prev"], v_seq_l[t] - state["v_prev"]),
                        p=2,
                        dim=-1,
                        eps=1e-6,
                    )
                    g_bar_prev = torch.einsum("bd,bdk->bk", d_prev_st, state["g_bar"])
                    cos_g = (g_bar_prev * g_hat).sum(dim=-1)
                    lam_coh = torch.exp(-2.5 * (cos_g - 0.35).clamp_min(0.0)).view(b, 1, 1)
                    lam_p = g_eye + lam_coh * (lam_p_safe - g_eye)
                    state["g_bar"] = torch.where(
                        cont.view(b, 1, 1),
                        state["g_bar"] + d_prev_st.unsqueeze(-1) * (0.3 * (g_hat - g_bar_prev)).unsqueeze(1),
                        state["g_bar"],
                    )

                err = v_seq_l[t] - state["v_prev"]
                j_p = state["jac_prev"]
                jtr = torch.einsum("bdk,bd->bk", j_p, err)
                jtj = torch.einsum("bdk,bdl->bkl", j_p, j_p)
                lam_upd = 0.5 * ((lam_p + jtj) + (lam_p + jtj).transpose(-1, -2))
                delta = torch.linalg.solve(lam_upd + self.damping * eye_k.unsqueeze(0), jtr.unsqueeze(-1)).squeeze(-1)
                delta = delta.clamp(-4.0, 4.0)

                mu_slots_upd = (mu_slots + d_prev_st.unsqueeze(-1) * delta.unsqueeze(1)).clamp(-8.0, 8.0)
                lam_slots_upd = lam_slots + d_prev_st.view(b, self.k_cab, 1, 1) * (lam_upd - lam_p_raw).unsqueeze(1)
                if all_valid and bool(cont.all()):
                    state["mu_slots"] = mu_slots_upd
                    state["lam_slots"] = lam_slots_upd
                else:
                    state["mu_slots"] = torch.where(cont.view(b, 1, 1), mu_slots_upd, mu_slots)
                    state["lam_slots"] = torch.where(cont.view(b, 1, 1, 1), lam_slots_upd, lam_slots)

            # Phase 2 & 3: Route drawer + Monoid + Jacobian + Mid-XAttn
            r_t = r_l[t]
            mu_cur = torch.einsum("bd,bdk->bk", r_t, state["mu_slots"])
            lam_cur = torch.einsum("bd,bdkl->bkl", r_t, state["lam_slots"])

            v0_t = self.apply_base_op(a0_l[t], v_seq_l[t])
            v_hat, jac = self.apply_monoid_and_jacobian(
                v0_t,
                al_l[t],
                eg_l[t],
                pa_l[t],
                mu_cur,
                sf["gens"],
                c_cb=ccb_l[t] if ccb_l is not None else None,
                p_cb=pcb_l[t] if pcb_l is not None else None,
                compute_jac=True,
                mu_slots=state["mu_slots"] if self.use_mid_xattn else None,
            )

            if all_valid:
                state["v_prev"] = v_hat
                state["jac_prev"] = jac
                state["d_prev_st"] = r_t
                state["started"] = torch.ones_like(started)
                lam_last = lam_cur
                v_hats.append(v_hat)
            else:
                state["v_prev"] = torch.where(val_t.view(b, 1), v_hat, state["v_prev"])
                state["jac_prev"] = torch.where(val_t.view(b, 1, 1), jac, state["jac_prev"])
                state["d_prev_st"] = torch.where(val_t.view(b, 1), r_t, state["d_prev_st"])
                state["started"] = started | val_t
                lam_last = torch.where(val_t.view(b, 1, 1), lam_cur, lam_last)
                v_hats.append(torch.where(val_t.view(b, 1), v_hat, v_seq_l[t]))

        v_hat_seq = torch.stack(v_hats, dim=1)
        if t_len > 1:
            valid_trans = valid_blk[:, :-1] & valid_blk[:, 1:]
            if bool(valid_trans.any()):
                aux_mse = F.mse_loss(v_hat_seq[:, :-1][valid_trans], v_seq[:, 1:].detach()[valid_trans])
            else:
                aux_mse = v_seq.new_zeros(())
        else:
            aux_mse = v_seq.new_zeros(())
        state["last_aux_mse"] = aux_mse

        kv_lg_seq = self._forward_kv_seq_diff(state, v_hat_seq, valid_blk, started_init)
        v_hat_last = state["v_prev"]
        jac_last = state["jac_prev"]
        lam_last_sym = 0.5 * (lam_last + lam_last.transpose(-1, -2)) + self.damping * eye_k.unsqueeze(0)
        hinv_last = torch.cholesky_inverse(torch.linalg.cholesky(lam_last_sym))
        state["hinv_prev"] = hinv_last

        mix_last = torch.sigmoid(self.kv_mix(v_hat_last))
        l_raw_last = self.readout(v_hat_last) + mix_last * kv_lg_seq[:, -1]
        jl = torch.einsum("sd,bdk->bsk", self.readout.weight, jac_last)
        l_var = torch.einsum("bsk,bkl,bsl->bs", jl, hinv_last, jl).clamp_min(0.0)
        z_bar = l_raw_last.mean(dim=-1, keepdim=True)
        scale = torch.sqrt(1.0 + (math.pi / 8.0) * l_var)
        logits_cab_last = z_bar + (l_raw_last - z_bar) / scale

        return v_hat_last, logits_cab_last, state

    def forward_babilong(self, input_ids: torch.Tensor) -> torch.Tensor:
        v_hat_last, logits_cab_last, st = self._rollout_diff(input_ids, state=None)
        self._last_aux_mse = st["last_aux_mse"]
        return self.bb_head(torch.cat([v_hat_last, logits_cab_last], dim=-1))

    def encode_prefix(self, prefix_ids: torch.Tensor) -> dict[str, Any]:
        _, _, state = self._rollout_diff(prefix_ids, state=None)
        self._last_aux_mse = state["last_aux_mse"]
        return state

    def score_choices(self, prefix_state: dict[str, Any], choices_ids: torch.Tensor) -> torch.Tensor:
        b, n_ch, t_tok = choices_ids.shape
        rep_state: dict[str, Any] = {}
        for k, v in prefix_state.items():
            if k == "last_aux_mse":
                continue
            if isinstance(v, list):
                rep_state[k] = [
                    t.unsqueeze(1).expand(b, n_ch, *t.shape[1:]).reshape(b * n_ch, *t.shape[1:]).clone()
                    for t in v
                ]
            else:
                rep_state[k] = v.unsqueeze(1).expand(b, n_ch, *v.shape[1:]).reshape(b * n_ch, *v.shape[1:]).clone()
        v_hat_last, logits_cab_last, st_ch = self._rollout_diff(choices_ids.reshape(b * n_ch, t_tok), state=rep_state)
        pfx_aux = prefix_state.get("last_aux_mse", v_hat_last.new_zeros(()))
        ch_aux = st_ch["last_aux_mse"]
        self._last_aux_mse = pfx_aux + ch_aux
        return self.sb_score_head(torch.cat([v_hat_last, logits_cab_last], dim=-1)).view(b, n_ch)

    def forward_statebench(self, prefix_ids: torch.Tensor, choices_ids: torch.Tensor) -> torch.Tensor:
        return self.score_choices(self.encode_prefix(prefix_ids), choices_ids)

    def forward_statebench_full(self, full_ids_5: torch.Tensor) -> torch.Tensor:
        b, n_ch, t_tok = full_ids_5.shape
        v_hat_last, logits_cab_last, st = self._rollout_diff(full_ids_5.reshape(b * n_ch, t_tok), state=None)
        self._last_aux_mse = st["last_aux_mse"]
        return self.sb_score_head(torch.cat([v_hat_last, logits_cab_last], dim=-1)).view(b, n_ch)


class IMMControlExt(IMMCabinetExt):
    """H0-style IMM control (legacy block CI, no U1 sinks, no mid x-attn, cosine-coherence EKF)."""

    def __init__(
        self,
        vocab_size: int = VOCAB_SIZE,
        ff_stem: int = 128,
        n_trunk_layers: int = 3,
        ff_trunk: int = 376,
        ff_head: int = 128,
        ff_kv: int = 64,
        gamma_prior: float = 0.3,
        damping: float = 0.02,
    ) -> None:
        super().__init__(
            vocab_size=vocab_size,
            ff_stem=ff_stem,
            n_trunk_layers=n_trunk_layers,
            ff_trunk=ff_trunk,
            ff_head=ff_head,
            ff_kv=ff_kv,
            zero_scaffold=False,
            gamma_prior=gamma_prior,
            damping=damping,
        )


class IMMZeroScaffoldExt(IMMCabinetExt):
    """v1.18 I1/H5-style IMM-ZeroScaffold (U1 sinks, unmasked Mid-XAttn, 8D Vector Riccati, Congruent SPD CI)."""

    def __init__(
        self,
        vocab_size: int = VOCAB_SIZE,
        ff_stem: int = 128,
        n_trunk_layers: int = 3,
        ff_trunk: int = 376,
        ff_head: int = 128,
        ff_kv: int = 64,
        gamma_prior: float = 0.3,
        damping: float = 0.02,
    ) -> None:
        super().__init__(
            vocab_size=vocab_size,
            ff_stem=ff_stem,
            n_trunk_layers=n_trunk_layers,
            ff_trunk=ff_trunk,
            ff_head=ff_head,
            ff_kv=ff_kv,
            zero_scaffold=True,
            gamma_prior=gamma_prior,
            damping=damping,
        )


# ------------------------------------------------------------------------------------------------
# Exact Eager O(1) Streaming Evaluator (mirrors persistent_cabinet_cuda.py math bit-for-bit)
# ------------------------------------------------------------------------------------------------


@dataclass
class ExtCabinetStateO1:
    mu_slots: torch.Tensor
    lam_slots: torch.Tensor
    log_w_slots: torch.Tensor
    g_bar: torch.Tensor
    k_ref: torch.Tensor
    v_oct_prev: torch.Tensor
    v_in_oct_prev: torch.Tensor
    jac_oct_prev: torch.Tensor
    hinv_oct_prev: torch.Tensor
    drawer_handle: np.ndarray
    last_seen_t: np.ndarray
    k_init: np.ndarray
    w_assoc: np.ndarray
    active_drawer: np.ndarray
    last_explicit_drawer: np.ndarray
    d_prev: np.ndarray
    step_count: np.ndarray
    kv_state: StreamingKVStateO1


def _init_ext_state_o1(b: int, gamma: float, dev: torch.device) -> ExtCabinetStateO1:
    dt = torch.float32
    init_anchors = torch.tensor(
        [
            [0.0] * K_STAGES,
            [0.6 if (j % 2 == 0) else -0.6 for j in range(K_STAGES)],
            [0.6 if ((j // 2) % 2 == 0) else -0.6 for j in range(K_STAGES)],
            [-0.6 if (j % 2 == 0) else 0.6 for j in range(K_STAGES)],
        ],
        device=dev,
        dtype=dt,
    )
    mu_slots = init_anchors.view(1, 1, 4, K_STAGES).expand(b, K_CAB, 4, K_STAGES).clone()
    eye_k = torch.eye(K_STAGES, device=dev, dtype=dt)
    lam_slots = (gamma * eye_k).view(1, 1, 1, K_STAGES, K_STAGES).expand(b, K_CAB, 4, K_STAGES, K_STAGES).clone()
    hinv_init = ((1.0 / max(gamma, 1e-4)) * eye_k).view(1, 1, K_STAGES, K_STAGES).expand(b, 4, K_STAGES, K_STAGES).clone()
    ptr = torch.zeros((2, b, M_KV), device=dev, dtype=dt)
    ptr[:, :, 0] = 1.0
    kv_state = StreamingKVStateO1(
        x_prev=torch.zeros((2, b, D_KV), device=dev, dtype=dt),
        k_tape=torch.zeros((2, b, M_KV, D_KV), device=dev, dtype=dt),
        v_tape=torch.zeros((2, b, M_KV, D_KV), device=dev, dtype=dt),
        filled=torch.zeros((2, b, M_KV), device=dev, dtype=dt),
        ptr=ptr,
    )
    return ExtCabinetStateO1(
        mu_slots=mu_slots,
        lam_slots=lam_slots,
        log_w_slots=torch.zeros((b, K_CAB, 4), device=dev, dtype=dt),
        g_bar=torch.zeros((b, K_CAB, K_STAGES), device=dev, dtype=dt),
        k_ref=torch.zeros((b, K_CAB, D_STATE), device=dev, dtype=dt),
        v_oct_prev=torch.zeros((b, 4, D_STATE), device=dev, dtype=dt),
        v_in_oct_prev=torch.zeros((b, 4, D_STATE), device=dev, dtype=dt),
        jac_oct_prev=torch.zeros((b, 4, D_STATE, K_STAGES), device=dev, dtype=dt),
        hinv_oct_prev=hinv_init,
        drawer_handle=np.full((b, K_CAB), -1, dtype=np.int64),
        last_seen_t=np.full((b, K_CAB), -1000, dtype=np.int64),
        k_init=np.zeros((b, K_CAB), dtype=bool),
        w_assoc=np.zeros((b, K_CAB, K_CAB), dtype=np.float32),
        active_drawer=np.zeros((b,), dtype=np.int64),
        last_explicit_drawer=np.zeros((b,), dtype=np.int64),
        d_prev=np.zeros((b,), dtype=np.int64),
        step_count=np.zeros((b,), dtype=np.int64),
        kv_state=kv_state,
    )


def _clone_ext_state_o1(st: ExtCabinetStateO1, expand_choices: int = 1) -> ExtCabinetStateO1:
    b = st.mu_slots.shape[0]
    if expand_choices == 1:
        return ExtCabinetStateO1(
            mu_slots=st.mu_slots.clone(),
            lam_slots=st.lam_slots.clone(),
            log_w_slots=st.log_w_slots.clone(),
            g_bar=st.g_bar.clone(),
            k_ref=st.k_ref.clone(),
            v_oct_prev=st.v_oct_prev.clone(),
            v_in_oct_prev=st.v_in_oct_prev.clone(),
            jac_oct_prev=st.jac_oct_prev.clone(),
            hinv_oct_prev=st.hinv_oct_prev.clone(),
            drawer_handle=st.drawer_handle.copy(),
            last_seen_t=st.last_seen_t.copy(),
            k_init=st.k_init.copy(),
            w_assoc=st.w_assoc.copy(),
            active_drawer=st.active_drawer.copy(),
            last_explicit_drawer=st.last_explicit_drawer.copy(),
            d_prev=st.d_prev.copy(),
            step_count=st.step_count.copy(),
            kv_state=StreamingKVStateO1(
                x_prev=st.kv_state.x_prev.clone(),
                k_tape=st.kv_state.k_tape.clone(),
                v_tape=st.kv_state.v_tape.clone(),
                filled=st.kv_state.filled.clone(),
                ptr=st.kv_state.ptr.clone(),
            ),
        )
    nc = int(expand_choices)
    def _rep_t(x: torch.Tensor) -> torch.Tensor:
        return x.unsqueeze(1).expand(b, nc, *x.shape[1:]).reshape(b * nc, *x.shape[1:]).clone()
    def _rep_np(x: np.ndarray) -> np.ndarray:
        return np.repeat(x, nc, axis=0).copy()
    return ExtCabinetStateO1(
        mu_slots=_rep_t(st.mu_slots),
        lam_slots=_rep_t(st.lam_slots),
        log_w_slots=_rep_t(st.log_w_slots),
        g_bar=_rep_t(st.g_bar),
        k_ref=_rep_t(st.k_ref),
        v_oct_prev=_rep_t(st.v_oct_prev),
        v_in_oct_prev=_rep_t(st.v_in_oct_prev),
        jac_oct_prev=_rep_t(st.jac_oct_prev),
        hinv_oct_prev=_rep_t(st.hinv_oct_prev),
        drawer_handle=_rep_np(st.drawer_handle),
        last_seen_t=_rep_np(st.last_seen_t),
        k_init=_rep_np(st.k_init),
        w_assoc=_rep_np(st.w_assoc),
        active_drawer=_rep_np(st.active_drawer),
        last_explicit_drawer=_rep_np(st.last_explicit_drawer),
        d_prev=_rep_np(st.d_prev),
        step_count=_rep_np(st.step_count),
        kv_state=StreamingKVStateO1(
            x_prev=st.kv_state.x_prev.unsqueeze(2).expand(2, b, nc, D_KV).reshape(2, b * nc, D_KV).clone(),
            k_tape=st.kv_state.k_tape.unsqueeze(2).expand(2, b, nc, M_KV, D_KV).reshape(2, b * nc, M_KV, D_KV).clone(),
            v_tape=st.kv_state.v_tape.unsqueeze(2).expand(2, b, nc, M_KV, D_KV).reshape(2, b * nc, M_KV, D_KV).clone(),
            filled=st.kv_state.filled.unsqueeze(2).expand(2, b, nc, M_KV).reshape(2, b * nc, M_KV).clone(),
            ptr=st.kv_state.ptr.unsqueeze(2).expand(2, b, nc, M_KV).reshape(2, b * nc, M_KV).clone(),
        ),
    )


@torch.no_grad()
def run_ext_cabinet_ref(
    model: IMMCabinetExt,
    input_ids: torch.Tensor,
    gates: dict[str, Any] | None = None,
    prefix_state: ExtCabinetStateO1 | None = None,
    task: str = "babilong",
    return_traces: bool = False,
) -> dict[str, Any]:
    """Exact eager O(1) streaming reference matching persistent_cabinet_cuda.py math."""
    enforce_strict_fp32()
    dev = input_ids.device
    dt = torch.float32
    b, t_tok = input_ids.shape
    t_len = t_tok // BLOCK_SIZE

    gamma = float(gates.get("gamma_prior", model.gamma_prior)) if gates else float(model.gamma_prior)
    damping = float(gates.get("damping", model.damping)) if gates else float(model.damping)
    n_iters = int(gates.get("iekf_iters", 3)) if gates else 3
    ci_omega = float(gates.get("ci_omega", 0.5)) if gates else 0.5
    sig2_8 = 0.25

    bt_tot = b * t_len
    if bt_tot <= 65536:
        v_all, u_all, valid_blk = model.encode_dual_with_valid(input_ids)
    else:
        vs, us, vals = [], [], []
        chunk_blk = max(1, 65536 // max(b, 1))
        for t0 in range(0, t_len, chunk_blk):
            vb, ub, valb = model.encode_dual_with_valid(input_ids[:, t0 * BLOCK_SIZE : (t0 + chunk_blk) * BLOCK_SIZE])
            vs.append(vb)
            us.append(ub)
            vals.append(valb)
        v_all = torch.cat(vs, dim=1)
        u_all = torch.cat(us, dim=1)
        valid_blk = torch.cat(vals, dim=1)

    v_all = v_all.to(dtype=dt)
    u_all = u_all.to(dtype=dt)
    q_ref_all = F.normalize(0.5 * (v_all + u_all), p=2, dim=-1, eps=1e-6)
    prim_all = model.w_route(u_all).argmax(dim=-1).cpu().numpy()

    base_ops = cayley_so(model.base_skew.detach().float())
    gens = torch.cat(
        [_build_torus_generators(model.torus_theta.detach()), model.root_skew.detach() - model.root_skew.detach().transpose(-1, -2)],
        dim=0,
    ).float()
    p_out = calibrate_qout_for_model(model)["p_out"].to(device=dev, dtype=dt)
    readout_w = model.readout.weight.detach().to(device=dev, dtype=dt)
    readout_b = model.readout.bias.detach().to(device=dev, dtype=dt)
    inv_sqrt_kv = 1.0 / math.sqrt(float(D_KV))
    eye_k = torch.eye(K_STAGES, device=dev, dtype=dt)
    init_anchors_0 = torch.tensor(
        [
            [0.0] * K_STAGES,
            [0.6 if (j % 2 == 0) else -0.6 for j in range(K_STAGES)],
            [0.6 if ((j // 2) % 2 == 0) else -0.6 for j in range(K_STAGES)],
            [-0.6 if (j % 2 == 0) else 0.6 for j in range(K_STAGES)],
        ],
        device=dev,
        dtype=dt,
    )

    st = _init_ext_state_o1(b, gamma, dev) if prefix_state is None else _clone_ext_state_o1(prefix_state, 1)
    o_logits_cab = torch.zeros((b, t_len, N_STATES), device=dev, dtype=torch.float64) if return_traces else None
    o_vhat_seq = torch.zeros((b, t_len, D_STATE), device=dev, dtype=dt) if return_traces else None
    last_logits_cab = torch.zeros((b, N_STATES), device=dev, dtype=torch.float64)
    last_vhat = torch.zeros((b, D_STATE), device=dev, dtype=dt)
    min_eig_lam_eff = float("inf")

    val_cpu = valid_blk.cpu().numpy()

    def _step_feat(u_t: torch.Tensor) -> dict[str, torch.Tensor]:
        bw = torch.softmax(model.w_base(u_t), dim=-1)
        a0 = torch.einsum("nr,rij->nij", bw, base_ops)
        al = torch.sigmoid(model.w_gate(u_t))
        eg = torch.sigmoid(model.w_erase(u_t))
        aw = torch.softmax(model.w_anchor(u_t), dim=-1)
        pa = torch.einsum("nr,rkd->nkd", aw, model.anchor_bank.detach().float())
        d_out = {"a0": a0, "alpha": al, "erase_g": eg, "p_anc": pa}
        if model.use_u1_sinks:
            pi_m = torch.softmax(model.w_cluster(u_t), dim=-1)
            d_out["c_cb"] = torch.einsum("nm,mk->nk", pi_m, model.C_m.detach().float())
            d_out["p_cb"] = torch.einsum("nm,mkd->nkd", pi_m, model.P_km.detach().float())
        return d_out

    sf_prev: dict[str, torch.Tensor] | None = None
    for t in range(t_len):
        act_list = [bi for bi in range(b) if val_cpu[bi, t]]
        if not act_list:
            continue
        act_np = np.asarray(act_list, dtype=np.int64)
        act_idx = torch.as_tensor(act_np, device=dev, dtype=torch.long)
        n_act = len(act_list)
        v_obs = v_all[act_idx, t]
        u_t = u_all[act_idx, t]
        sf_t = _step_feat(u_t)

        # Phase 1: IEKF on streams that have already started
        cont_mask_np = st.step_count[act_np] > 0
        if np.any(cont_mask_np) and sf_prev is not None:
            ci_np = act_np[cont_mask_np]
            ci_t = torch.as_tensor(ci_np, device=dev, dtype=torch.long)
            n_c = len(ci_np)
            err_c = v_all[ci_t, t] - st.v_oct_prev[ci_t, 0]
            j_prev0 = st.jac_oct_prev[ci_t, 0]
            hinv_prev0 = st.hinv_oct_prev[ci_t, 0]
            e8 = err_c @ p_out.T
            j8 = torch.einsum("sd,ndk->nsk", p_out, j_prev0)
            g_hat = F.normalize(torch.einsum("ndk,nd->nk", j_prev0, err_c), p=2, dim=-1, eps=1e-6)
            s_mat = sig2_8 * (
                eye_k.unsqueeze(0) + torch.bmm(j8, torch.bmm(hinv_prev0, j8.transpose(-1, -2)))
            )
            s_inv_e = torch.linalg.solve(s_mat, e8.unsqueeze(-1)).squeeze(-1)
            maha = (e8 * s_inv_e).sum(dim=-1).clamp_min(0.0)
            step_w = 12.0 / (4.0 + 8.0 * (maha / 8.0))
            dp_np = st.active_drawer[ci_np]
            dp_t = torch.as_tensor(dp_np, device=dev, dtype=torch.long)
            st.d_prev[ci_np] = dp_np

            # Apply base op to v_in_oct_prev[0] (matching line 1428 & 1624 of persistent_cabinet_cuda.py)
            a0_p = sf_prev["a0"][ci_t]
            v0_iekf = model.apply_base_op(a0_p, st.v_in_oct_prev[ci_t, 0])

            if not model.use_vec_riccati:
                gb_t = st.g_bar[ci_t, dp_t]
                cos_g = (gb_t * g_hat).sum(dim=-1)
                lam_coh = torch.exp(-2.5 * (cos_g - 0.35).clamp_min(0.0)).view(n_c, 1, 1, 1)
                st.g_bar[ci_t, dp_t] = 0.7 * gb_t + 0.3 * g_hat
                lam_p4 = gamma * eye_k.view(1, 1, K_STAGES, K_STAGES) + lam_coh * (
                    st.lam_slots[ci_t, dp_t] - gamma * eye_k.view(1, 1, K_STAGES, K_STAGES)
                )
                lam_p4 = 0.5 * (lam_p4 + lam_p4.transpose(-1, -2))
            else:
                lam_p4 = model.riccati_diffuse_vec(st.lam_slots[ci_t, dp_t].reshape(n_c * 4, K_STAGES, K_STAGES)).view(
                    n_c, 4, K_STAGES, K_STAGES
                )

            lam_pr = lam_p4.reshape(n_c * 4, K_STAGES, K_STAGES)
            mu_pr = st.mu_slots[ci_t, dp_t].reshape(n_c * 4, K_STAGES)
            mu_cur = mu_pr.clone()

            def _exp4(z: torch.Tensor) -> torch.Tensor:
                return z.unsqueeze(1).expand(n_c, 4, *z.shape[1:]).reshape(n_c * 4, *z.shape[1:])

            v0_4 = _exp4(v0_iekf)
            al_4 = _exp4(sf_prev["alpha"][ci_t])
            eg_4 = _exp4(sf_prev["erase_g"][ci_t])
            pa_4 = _exp4(sf_prev["p_anc"][ci_t])
            ccb_4 = _exp4(sf_prev["c_cb"][ci_t]) if "c_cb" in sf_prev else None
            pcb_4 = _exp4(sf_prev["p_cb"][ci_t]) if "p_cb" in sf_prev else None
            vtgt_4 = _exp4(v_all[ci_t, t])
            sw_4 = _exp4(step_w).view(n_c * 4, 1)

            for _ in range(n_iters):
                vp, jp = model.apply_monoid_and_jacobian(
                    v0_4, al_4, eg_4, pa_4, mu_cur, gens, c_cb=ccb_4, p_cb=pcb_4, compute_jac=True
                )
                err_i = (vtgt_4 - vp) * sw_4
                jtj = torch.einsum("ndk,ndl->nkl", jp, jp) * sw_4.unsqueeze(-1)
                jtr = torch.einsum("ndk,nd->nk", jp, err_i) - torch.bmm(lam_pr, (mu_cur - mu_pr).unsqueeze(-1)).squeeze(-1)
                h_mat = lam_pr + jtj + damping * eye_k.unsqueeze(0)
                delta = torch.linalg.solve(0.5 * (h_mat + h_mat.transpose(-1, -2)), jtr.unsqueeze(-1)).squeeze(-1)
                mu_cur = (mu_cur + delta).clamp(-8.0, 8.0)

            vp_f, jp_f = model.apply_monoid_and_jacobian(
                v0_4, al_4, eg_4, pa_4, mu_cur, gens, c_cb=ccb_4, p_cb=pcb_4, compute_jac=True
            )
            res_f = ((vtgt_4 - vp_f) ** 2).sum(dim=-1)
            jtj_f = torch.einsum("ndk,ndl->nkl", jp_f, jp_f) * sw_4.unsqueeze(-1)
            lam_new = lam_pr + jtj_f
            lam_new = 0.5 * (lam_new + lam_new.transpose(-1, -2))
            st.mu_slots[ci_t, dp_t] = mu_cur.view(n_c, 4, K_STAGES)
            st.lam_slots[ci_t, dp_t] = lam_new.view(n_c, 4, K_STAGES, K_STAGES)
            st.log_w_slots[ci_t, dp_t] -= (0.5 * res_f / max(sig2_8, 1e-3)).view(n_c, 4)

        # Phase 2: Drawer routing (serial per stream, exact match to assign_drawer_serial)
        for bi in act_list:
            prim = int(prim_all[bi, t])
            matches = np.where(st.drawer_handle[bi] == prim)[0]
            if len(matches) > 0:
                d_sel = int(matches[0])
            else:
                empty = np.where(st.drawer_handle[bi] < 0)[0]
                if len(empty) > 0:
                    d_sel = int(empty[0])
                else:
                    tr_d = np.trace(st.lam_slots[bi, :, 0].detach().cpu().numpy(), axis1=-2, axis2=-1)
                    d_sel = int(np.argmin(tr_d))
                    st.w_assoc[bi, d_sel, :] = 0.0
                    st.w_assoc[bi, :, d_sel] = 0.0
                st.drawer_handle[bi, d_sel] = prim
                st.last_seen_t[bi, d_sel] = -1000
                st.k_init[bi, d_sel] = False
                st.log_w_slots[bi, d_sel].zero_()
                st.mu_slots[bi, d_sel].copy_(init_anchors_0)
                st.lam_slots[bi, d_sel].copy_(gamma * eye_k.view(1, K_STAGES, K_STAGES).expand(4, K_STAGES, K_STAGES))
                st.g_bar[bi, d_sel].zero_()
                st.k_ref[bi, d_sel].zero_()

            st.active_drawer[bi] = d_sel
            st.last_explicit_drawer[bi] = d_sel
            st.last_seen_t[bi, d_sel] = t
            qr = q_ref_all[bi, t]
            if not st.k_init[bi, d_sel]:
                st.k_ref[bi, d_sel] = qr
                st.k_init[bi, d_sel] = True
            else:
                kn = 0.7 * st.k_ref[bi, d_sel] + 0.3 * qr
                st.k_ref[bi, d_sel] = kn / torch.linalg.vector_norm(kn).clamp_min(1e-6)

        # Phase 3: Monoid prediction + Mid-XAttn + HybridKV + MacKay
        act_d_t = torch.as_tensor(st.active_drawer[act_np], device=dev, dtype=torch.long)
        lw_act = st.log_w_slots[act_idx, act_d_t]
        oct_w = torch.softmax(lw_act, dim=-1)
        best_h = lw_act.argmax(dim=-1)
        mu_cur = (oct_w.unsqueeze(-1) * st.mu_slots[act_idx, act_d_t]).sum(dim=1)
        lam_cur = st.lam_slots[act_idx, act_d_t, best_h]
        lam_cur_sym = 0.5 * (lam_cur + lam_cur.transpose(-1, -2))
        eigs = torch.linalg.eigvalsh(lam_cur_sym)
        min_eig_lam_eff = min(min_eig_lam_eff, float(eigs.min().item()))
        hinv_cur = torch.cholesky_inverse(torch.linalg.cholesky(lam_cur_sym + damping * eye_k.unsqueeze(0)))

        st.v_in_oct_prev[act_idx, 0] = v_obs
        v0_pred = model.apply_base_op(sf_t["a0"], v_obs)
        mu_slots_0 = st.mu_slots[act_idx, :, 0, :] if model.use_mid_xattn else None
        v_hat, jac = model.apply_monoid_and_jacobian(
            v0_pred,
            sf_t["alpha"],
            sf_t["erase_g"],
            sf_t["p_anc"],
            mu_cur,
            gens,
            c_cb=sf_t.get("c_cb"),
            p_cb=sf_t.get("p_cb"),
            compute_jac=True,
            mu_slots=mu_slots_0,
        )
        st.v_oct_prev[act_idx, 0] = v_hat
        st.jac_oct_prev[act_idx, 0] = jac
        st.hinv_oct_prev[act_idx, 0] = hinv_cur

        # HybridKV streaming step
        is_first_np = st.step_count[act_np] == 0
        not_first_t = torch.as_tensor((~is_first_np), device=dev, dtype=dt).unsqueeze(-1)
        kv_h = model.kv_in(v_hat)
        for li, blk in enumerate(model.kv_blocks):
            x_kv = blk.ln1(kv_h)
            xp_kv = st.kv_state.x_prev[li, act_idx] * not_first_t
            g_kv = torch.sigmoid(blk.w_g(torch.cat([x_kv, xp_kv], dim=-1)))
            k_kv = blk.wk_tape(xp_kv)
            v_kv = blk.wv_tape(x_kv)
            q_kv = blk.wq_tape(x_kv)

            sc_kv = torch.bmm(q_kv.unsqueeze(1), st.kv_state.k_tape[li, act_idx].transpose(-1, -2)).squeeze(1) * inv_sqrt_kv
            sc_kv = sc_kv + torch.log(st.kv_state.filled[li, act_idx].clamp_min(1e-8))
            attn_kv = torch.softmax(sc_kv, dim=-1)
            kv_out_v = torch.bmm(attn_kv.unsqueeze(1), st.kv_state.v_tape[li, act_idx]).squeeze(1)

            w_kv = g_kv * st.kv_state.ptr[li, act_idx]
            w_exp = w_kv.unsqueeze(-1)
            st.kv_state.k_tape[li, act_idx] = st.kv_state.k_tape[li, act_idx] * (1.0 - w_exp) + w_exp * k_kv.unsqueeze(1)
            st.kv_state.v_tape[li, act_idx] = st.kv_state.v_tape[li, act_idx] * (1.0 - w_exp) + w_exp * v_kv.unsqueeze(1)
            st.kv_state.filled[li, act_idx] = st.kv_state.filled[li, act_idx] * (1.0 - w_kv) + w_kv
            st.kv_state.ptr[li, act_idx] = (1.0 - g_kv) * st.kv_state.ptr[li, act_idx] + g_kv * torch.roll(
                st.kv_state.ptr[li, act_idx], shifts=1, dims=-1
            )
            st.kv_state.x_prev[li, act_idx] = x_kv
            kv_h = kv_h + blk.wo_kv(kv_out_v)
            kv_h = kv_h + blk.ff2(F.gelu(blk.ff1(blk.ln2(kv_h))))

        mix_t = torch.sigmoid(model.kv_mix(v_hat))
        l_raw = (v_hat @ readout_w.T + readout_b) + mix_t * model.kv_out(kv_h)
        jl = torch.einsum("sd,ndk->nsk", readout_w, jac)
        l_var = torch.einsum("nsk,nkl,nsl->ns", jl, hinv_cur, jl).clamp_min(0.0)
        z_bar = l_raw.double().mean(dim=-1, keepdim=True)
        scale = torch.sqrt(1.0 + (math.pi / 8.0) * l_var.double().clamp_min(0.0))
        logits_cab_t = z_bar + (l_raw.double() - z_bar) / scale

        if return_traces and o_vhat_seq is not None and o_logits_cab is not None:
            o_vhat_seq[act_idx, t] = v_hat
            o_logits_cab[act_idx, t] = logits_cab_t
        last_vhat[act_idx] = v_hat
        last_logits_cab[act_idx] = logits_cab_t

        # Stash step features indexed by full batch size for next step's IEKF
        if sf_prev is None:
            sf_prev = {
                "a0": torch.zeros((b, D_STATE, D_STATE), device=dev, dtype=dt),
                "alpha": torch.zeros((b, K_STAGES), device=dev, dtype=dt),
                "erase_g": torch.zeros((b, K_STAGES), device=dev, dtype=dt),
                "p_anc": torch.zeros((b, K_STAGES, D_STATE), device=dev, dtype=dt),
            }
            if model.use_u1_sinks:
                sf_prev["c_cb"] = torch.zeros((b, K_STAGES), device=dev, dtype=dt)
                sf_prev["p_cb"] = torch.zeros((b, K_STAGES, D_STATE), device=dev, dtype=dt)
        for k_f, v_f in sf_t.items():
            sf_prev[k_f][act_idx] = v_f
        st.step_count[act_np] += 1

    feat_final = torch.cat([last_vhat, last_logits_cab.float()], dim=-1)
    if task == "statebench":
        task_logits = model.sb_score_head(feat_final).squeeze(-1)
    else:
        task_logits = model.bb_head(feat_final)

    o1_bytes = measure_kv_bytes(st.kv_state)
    for val in st.__dict__.values():
        if isinstance(val, torch.Tensor):
            o1_bytes += int(val.numel() * val.element_size())
        elif isinstance(val, np.ndarray):
            o1_bytes += int(val.nbytes)
    o1_state_bytes = int(o1_bytes // max(b, 1))

    return {
        "logits": task_logits,
        "o_vhat_seq": o_vhat_seq if return_traces else last_vhat.unsqueeze(1),
        "o_logits_cab": o_logits_cab if return_traces else last_logits_cab.unsqueeze(1),
        "o1_state_bytes": o1_state_bytes,
        "min_eig_lam_eff": float(min_eig_lam_eff if min_eig_lam_eff < float("inf") else gamma),
        "state": st,
    }


@torch.no_grad()
def eval_imm_statebench_ref(
    model: IMMCabinetExt,
    prefix_ids: torch.Tensor,
    choices_ids: torch.Tensor,
    gates: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """O(1) streaming StateBench evaluation via prefix state caching + 5 choice tails."""
    pfx_out = run_ext_cabinet_ref(model, prefix_ids, gates=gates, task="statebench", return_traces=False)
    b, n_ch, t_ch = choices_ids.shape
    rep_state = _clone_ext_state_o1(pfx_out["state"], expand_choices=n_ch)
    ch_out = run_ext_cabinet_ref(
        model,
        choices_ids.reshape(b * n_ch, t_ch),
        gates=gates,
        prefix_state=rep_state,
        task="statebench",
        return_traces=False,
    )
    return {
        "logits": ch_out["logits"].view(b, n_ch),
        "o1_state_bytes": int(ch_out["o1_state_bytes"]),
        "min_eig_lam_eff": min(float(pfx_out["min_eig_lam_eff"]), float(ch_out["min_eig_lam_eff"])),
    }


# ------------------------------------------------------------------------------------------------
# Zero-Parameter Baselines (Law 2 compliant: scans raw input_ids ONLY, zero regexes)
# ------------------------------------------------------------------------------------------------


class ZeroParamMajority:
    """0-parameter empirical majority-class floor."""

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
        p = (self.bb_counts + 1e-6) / max(self.bb_counts.sum() + 6e-6, 1.0)
        lg = np.log(p)
        return np.broadcast_to(lg[None, :], (n, len(ROOMS))).copy()

    def predict_statebench(self, n: int) -> np.ndarray:
        p = (self.sb_counts + 1e-6) / max(self.sb_counts.sum() + 5e-6, 1.0)
        lg = np.log(p)
        return np.broadcast_to(lg[None, :], (n, 5)).copy()


class ZeroParamLastMention:
    """0-parameter token-subsequence recency floor (scans raw input_ids ONLY, zero regexes)."""

    def __init__(self, room_token_patterns: dict[int, list[list[int]]]) -> None:
        self.room_token_patterns = {int(k): [list(p) for p in v] for k, v in room_token_patterns.items()}

    def predict_babilong(self, input_ids: torch.Tensor | np.ndarray) -> np.ndarray:
        arr = input_ids.detach().cpu().numpy() if isinstance(input_ids, torch.Tensor) else np.asarray(input_ids)
        b, _ = arr.shape
        logits = np.zeros((b, len(ROOMS)), dtype=np.float64)
        for i in range(b):
            row = arr[i].tolist()
            # Scan only up to SEP_ID (context prefix before question)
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
            mx = max(best_pos)
            if mx >= 0:
                for r_idx, bp in enumerate(best_pos):
                    if bp >= 0:
                        logits[i, r_idx] = 2.0 + 8.0 * (bp / max(n_ctx - 1, 1))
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
            # Recency weights over non-PAD prefix tokens
            n_p = max(len(p_toks), 1)
            last_pos: dict[int, float] = {}
            for pos, tok_id in enumerate(p_toks):
                last_pos[tok_id] = (pos + 1) / float(n_p)
            for c in range(n_ch):
                c_toks = [t for t in c_arr[i, c].tolist() if t not in (PAD_ID, SEP_ID)]
                if c_toks:
                    logits[i, c] = float(np.mean([last_pos.get(t, 0.0) for t in c_toks]))
        return logits


def build_model_1_19(arm_name: str, gates: dict[str, Any] | None = None, device: torch.device | str = "cpu") -> nn.Module:
    """Instantiate any Stage 1.19 neural model with matched ~250k active non_emb params."""
    enforce_strict_fp32()
    g = gates or {}
    vocab_size = int(g.get("vocab_size", VOCAB_SIZE))
    ff_stem = int(g.get("ff_stem", 128))
    if arm_name == "CausalTF-RoPE-Fair":
        mod: nn.Module = CausalTFRoPEFairExt(
            vocab_size=vocab_size,
            ff_stem=ff_stem,
            ff_tf=int(g.get("ff_tf", 300)),
            n_layers=int(g.get("n_layers_seq", 4)),
        )
    elif arm_name == "GatedDeltaNet-Fair":
        mod = GatedDeltaNetFairExt(
            vocab_size=vocab_size,
            ff_stem=ff_stem,
            ff_dn=int(g.get("ff_dn", 296)),
            n_layers=int(g.get("n_layers_seq", 4)),
        )
    elif arm_name == "IMM-Control":
        mod = IMMControlExt(
            vocab_size=vocab_size,
            ff_stem=ff_stem,
            n_trunk_layers=int(g.get("n_trunk_layers", 3)),
            ff_trunk=int(g.get("ff_trunk", 376)),
            ff_head=int(g.get("ff_head", 128)),
            ff_kv=int(g.get("ff_kv", 64)),
            gamma_prior=float(g.get("gamma_prior", 0.3)),
            damping=float(g.get("damping", 0.02)),
        )
    elif arm_name == "IMM-ZeroScaffold":
        mod = IMMZeroScaffoldExt(
            vocab_size=vocab_size,
            ff_stem=ff_stem,
            n_trunk_layers=int(g.get("n_trunk_layers", 3)),
            ff_trunk=int(g.get("ff_trunk", 376)),
            ff_head=int(g.get("ff_head", 128)),
            ff_kv=int(g.get("ff_kv", 64)),
            gamma_prior=float(g.get("gamma_prior", 0.3)),
            damping=float(g.get("damping", 0.02)),
        )
    else:
        raise ValueError(f"Unknown 1.19 neural arm: {arm_name}")
    return mod.to(device)
