"""Stage 1.27 Single-Kernel Unified J2-Lie + 8-Slot Cayley KV Models (Zero-Scaffold, muP, IEEE FP32)."""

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
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import ast
import math
import pathlib
from typing import Any

import torch
from torch import nn
import torch.nn.functional as F

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

try:
    from imm_kernels.persistent_cabinet_v127_cuda import (
        D_KEY,
        D_STATE,
        D_VAL,
        K_CAB,
        K_STAGES,
        compute_o1_state_bytes_v127,
        enforce_strict_fp32,
        persistent_cabinet_v127_autograd,
        reference_cabinet_v127_rollout,
    )

    HAS_V127_KERNEL = True
except ImportError:
    D_STATE = 32
    K_STAGES = 8
    K_CAB = 8
    D_KEY = 16
    D_VAL = 32
    HAS_V127_KERNEL = False

    def enforce_strict_fp32() -> None:
        """Enforce strict IEEE FP32 across CUDA matmul and cuDNN convolutions."""
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

    def compute_o1_state_bytes_v127(h_cab: int, l_cab: int = 1) -> int:
        """Return exact O(1) persistent state bytes per token stream for IMM v1.27."""
        return 2080 * int(h_cab) * int(l_cab)

    persistent_cabinet_v127_autograd = None  # type: ignore[assignment]
    reference_cabinet_v127_rollout = None  # type: ignore[assignment]

from imm_v1_11_1_stress.models import N_OPS, N_STATES, _init_weights, cayley_so  # noqa: E402
from imm_v1_11_1_stress.stats_utils import active_non_emb_params  # noqa: E402
from imm_v1_11_1_stress.worlds_stress import PAD as STRESS_PAD, VOCAB_SIZE as STRESS_VOCAB_SIZE  # noqa: E402
from imm_v1_19_ext.datasets_1_19 import PAD_ID, ROOMS, VOCAB_SIZE  # noqa: E402

enforce_strict_fp32()

_TASK_HEAD_FLAGS: dict[str, tuple[bool, bool]] = {
    "statebench": (True, False),
    "babilong": (False, True),
    "both": (True, True),
}


def _alg_gate(u: torch.Tensor) -> torch.Tensor:
    """Smooth algebraic sigmoid s(u) = 0.5 * (1 + u * rsqrt(1 + u^2)) in (0, 1)."""
    return 0.5 * (1.0 + u * torch.rsqrt(1.0 + u * u))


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


class ClauseRespectingLocalBlockStemMS(nn.Module):
    """Multi-scale causal local block stem (k=3 d=1 + k=3 d=2) for block_size=16."""

    def __init__(self, d_model: int, ff_stem: int, block_size: int = 16) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.block_size = int(block_size)
        self.ln1 = nn.LayerNorm(self.d_model)
        self.dw_conv1 = nn.Conv1d(
            self.d_model, self.d_model, kernel_size=3, dilation=1, padding=0, groups=self.d_model, bias=True
        )
        self.dw_conv2 = nn.Conv1d(
            self.d_model, self.d_model, kernel_size=3, dilation=2, padding=0, groups=self.d_model, bias=True
        )
        self.pw_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.pool_proj = nn.Linear(3 * self.d_model, self.d_model, bias=False)
        self.ln2 = nn.LayerNorm(self.d_model)
        self.ff1 = nn.Linear(self.d_model, int(ff_stem), bias=False)
        self.ff2 = nn.Linear(int(ff_stem), self.d_model, bias=False)

    def forward(
        self, emb_seq: torch.Tensor, input_ids: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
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
        x_t = x.transpose(1, 2)
        c1 = self.dw_conv1(F.pad(x_t, (2, 0))).transpose(1, 2)
        c2 = self.dw_conv2(F.pad(x_t, (4, 0))).transpose(1, 2)
        hidden_tok = (hidden + self.pw_proj(c1 + c2)) * v_tok_f

        cnt = v_tok_f.sum(dim=1) + 1e-6
        h_mean = hidden_tok.sum(dim=1) / cnt
        neg_val = hidden_tok.new_full((), -1e4)
        h_pool_peak = torch.where(valid_tok.unsqueeze(-1), hidden_tok, neg_val).amax(dim=1)
        h_pool_peak = h_pool_peak - h_pool_peak.mean(dim=-1, keepdim=True)
        h_pool_peak = h_pool_peak * valid_blk_flat.unsqueeze(-1).to(dtype=hidden_tok.dtype)
        pos1 = torch.arange(1, l + 1, device=hidden_tok.device, dtype=torch.int64).unsqueeze(0)
        last_idx = torch.where(valid_tok, pos1, pos1.new_zeros(())).argmax(dim=1)
        h_last = hidden_tok.gather(1, last_idx.view(-1, 1, 1).expand(-1, 1, d)).squeeze(1)

        h_pool = self.pool_proj(torch.cat([h_mean, h_pool_peak, h_last], dim=-1))
        h_blk = h_pool + self.ff2(F.gelu(self.ff1(self.ln2(h_pool))))
        h_blk = h_blk.view(b, t_blk, d) * valid_blk.unsqueeze(-1).to(dtype=h_blk.dtype)
        return h_blk, valid_blk, hidden_tok.view(b, t_blk, l, d)


class ShiftInvTrunkCoreV127(nn.Module):
    """Position-free shift-invariant clause encoder for Core_88k (AST-clean)."""

    def __init__(self, d_model: int = 64, ff_dim: int = 156) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.ln1 = nn.LayerNorm(self.d_model)
        self.conv = nn.Conv1d(self.d_model, self.d_model, kernel_size=3, padding=0, bias=True)
        self.ln2 = nn.LayerNorm(self.d_model)
        self.ff1 = nn.Linear(self.d_model, int(ff_dim), bias=False)
        self.ff2 = nn.Linear(int(ff_dim), self.d_model, bias=False)
        self.ln_pool = nn.LayerNorm(self.d_model)
        self.pool_attn = nn.Linear(self.d_model, 1, bias=True)

    def forward(self, hidden: torch.Tensor, is_pad: torch.Tensor) -> torch.Tensor:
        x = self.ln1(hidden)
        c_out = self.conv(F.pad(x.transpose(1, 2), (2, 0))).transpose(1, 2)
        hidden = hidden + c_out
        hidden = hidden + self.ff2(F.gelu(self.ff1(self.ln2(hidden))))
        hidden = torch.where(is_pad.unsqueeze(-1), hidden.new_zeros(()), hidden)
        scores_raw = self.pool_attn(self.ln_pool(hidden)).squeeze(-1)
        scores = torch.where(is_pad, scores_raw.new_full((), -1e9), scores_raw)
        w = torch.where(is_pad, scores_raw.new_zeros(()), torch.softmax(scores, dim=-1))
        pooled = (hidden * w.unsqueeze(-1)).sum(dim=1)
        return F.layer_norm(pooled, (self.d_model,), None, None, 1e-5)


def _encode_clauses_core(emb: nn.Embedding, trunk: ShiftInvTrunkCoreV127, stream_tokens: torch.Tensor) -> torch.Tensor:
    b, k, l = stream_tokens.shape
    d = emb.embedding_dim
    hidden = emb(stream_tokens).view(b * k, l, d)
    is_pad = (stream_tokens == STRESS_PAD).view(b * k, l)
    return trunk(hidden, is_pad).view(b, k, d)


class IMMUnifiedSingleKernelLayerV127(nn.Module):
    """Single-kernel J2-Lie + 8-slot Cayley KV Associative Memory layer shared by Core_88k & S_250k..XL_10M."""

    def __init__(
        self,
        d_model: int,
        h_cab: int,
        ff_dim: int,
        k_stages: int = K_STAGES,
        k_cab: int = K_CAB,
        d_key: int = D_KEY,
        d_val: int = D_VAL,
        theta_q_init: float = 3.0,
        b_a_head_init: float = 0.20,
        alpha_kv_init: float = 0.10,
        gamma_prior: float = 0.3,
        lambda_eq: float = 0.30,
        damping: float = 0.02,
        temp_w: float = 4.0,
        temp_r: float = 4.0,
        ckpt_stride: int = 16,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.h_cab = int(h_cab)
        self.ff_dim = int(ff_dim)
        self.k_stages = int(k_stages)
        self.k_cab = int(k_cab)
        self.d_key = int(d_key)
        self.d_val = int(d_val)
        self.theta_q_init = float(theta_q_init)
        self.b_a_head_init = float(b_a_head_init)
        self.alpha_kv_init = float(alpha_kv_init)
        self.gamma_prior = float(gamma_prior)
        self.lambda_eq = float(lambda_eq)
        self.damping = float(damping)
        self.temp_w = float(temp_w)
        self.temp_r = float(temp_r)
        self.ckpt_stride = int(ckpt_stride)

        self.ln_in = nn.LayerNorm(self.d_model)
        self.w_state = nn.Linear(self.d_model, self.h_cab * D_STATE, bias=False)
        self.ln_state = HeadLayerNorm(self.h_cab, D_STATE)
        self.w_act = nn.Linear(self.d_model, self.h_cab * D_STATE, bias=False)
        self.ln_act = HeadLayerNorm(self.h_cab, D_STATE)

        # Part A: J2-Ref Lie monoid + IEKF parameters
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
        self.theta_q = nn.Parameter(torch.full((self.h_cab, self.k_stages), self.theta_q_init))

        self.phi_u = nn.Parameter(torch.zeros(self.h_cab, N_OPS, self.k_stages, 2))
        self.phi_v = nn.Parameter(torch.zeros(self.h_cab, N_OPS, 2, self.k_stages))
        self.w_phi_mix = HeadLinear(self.h_cab, D_STATE, N_OPS, bias=True)
        self.psi_u = nn.Parameter(torch.zeros(self.h_cab, N_OPS, self.k_stages, 2))
        self.psi_v = nn.Parameter(torch.zeros(self.h_cab, N_OPS, 2, self.k_stages))
        self.w_psi_mix = HeadLinear(self.h_cab, D_STATE, N_OPS, bias=True)

        # Open-init master write gate: u_a = z_a_shared / sqrt(m_d) + z_a_head + b_a_head + 0.75
        self.w_a_shared = nn.Parameter(torch.empty(self.d_model, 1))
        self.w_a_head = nn.Parameter(torch.zeros(self.h_cab, D_STATE))
        self.b_a_head = nn.Parameter(torch.full((self.h_cab,), self.b_a_head_init))

        # Part B: 8-slot Cayley-rotated KV associative memory (orthonormal K_anchor buffer, smooth gates)
        self.register_buffer("K_anchor", torch.zeros(self.h_cab, self.k_cab, self.d_key))
        self.register_buffer("V_mem_0", torch.zeros(self.h_cab, self.k_cab, self.d_val), persistent=False)
        self.kv_wk = HeadLinear(self.h_cab, D_STATE, self.d_key, bias=False)
        self.kv_wq = HeadLinear(self.h_cab, D_STATE, self.d_key, bias=False)
        self.kv_wv = HeadLinear(self.h_cab, D_STATE, self.d_val, bias=False)
        self.kv_wz = HeadLinear(self.h_cab, D_STATE, self.k_cab, bias=True)
        self.kv_w_wkv = HeadLinear(self.h_cab, D_STATE, 1, bias=True)
        self.kv_w_gamma = HeadLinear(self.h_cab, D_STATE, 1, bias=True)
        self.kv_w_u = HeadLinear(self.h_cab, D_STATE, self.d_key, bias=False)

        raw_alpha_init = math.log(math.expm1(self.alpha_kv_init))
        self.alpha_kv_raw = nn.Parameter(torch.full((self.h_cab,), raw_alpha_init))

        # Pre-norm + muP 1/sqrt(fan_in) output projections + FFN
        self.ln_lie_out = HeadLayerNorm(self.h_cab, D_STATE)
        self.out_proj_lie = nn.Linear(self.h_cab * D_STATE, self.d_model, bias=False)
        self.ln_kv_out = HeadLayerNorm(self.h_cab, self.d_val)
        self.out_proj_kv = nn.Linear(self.h_cab * self.d_val, self.d_model, bias=False)
        self.ln_ff = nn.LayerNorm(self.d_model)
        self.ff1 = nn.Linear(self.d_model, self.ff_dim, bias=False)
        self.ln_ff2 = nn.LayerNorm(self.ff_dim)
        self.ff2 = nn.Linear(self.ff_dim, self.d_model, bias=False)

        # Telemetry fields (raw references; diagnostics detach externally)
        self._last_a_t: torch.Tensor | None = None
        self._last_a_preact: torch.Tensor | None = None
        self._last_a_mean: torch.Tensor = torch.zeros(())
        self._last_w_kv: torch.Tensor | None = None
        self._last_gamma_t: torch.Tensor | None = None
        self._last_k_t: torch.Tensor | None = None
        self._last_route_lie: torch.Tensor | None = None
        self._last_r_write: torch.Tensor | None = None
        self._last_p_read: torch.Tensor | None = None
        self._last_K_mem_T: torch.Tensor | None = None
        self._last_lam_T: torch.Tensor | None = None
        self._last_v_seq: torch.Tensor | None = None
        self._last_v_hat_seq: torch.Tensor | None = None
        self._last_u_seq: torch.Tensor | None = None
        self._last_v_read_seq: torch.Tensor | None = None
        self._last_lie_out: torch.Tensor | None = None
        self._last_kv_out: torch.Tensor | None = None
        self._last_valid_blk: torch.Tensor | None = None
        self._cached_g_roots: torch.Tensor | None = None
        self._cached_g_roots_ver: int = -1

    def post_init_layer(self) -> None:
        with torch.no_grad():
            for name, param in self.named_parameters():
                if (
                    name.endswith(".weight")
                    and param.dim() >= 2
                    and "ln" not in name
                    and "skew" not in name
                    and "bank" not in name
                    and "w_a_" not in name
                    and "phi_" not in name
                    and "psi_" not in name
                    and "w_xattn_" not in name
                    and name not in ("out_proj_lie.weight", "out_proj_kv.weight", "ff1.weight", "ff2.weight")
                ):
                    if param.dim() == 2:
                        nn.init.xavier_uniform_(param)
                    elif param.dim() == 3:
                        for h_i in range(param.shape[0]):
                            nn.init.xavier_uniform_(param[h_i])

            nn.init.normal_(self.out_proj_lie.weight, mean=0.0, std=1.0 / math.sqrt(float(self.out_proj_lie.in_features)))
            nn.init.normal_(self.out_proj_kv.weight, mean=0.0, std=1.0 / math.sqrt(float(self.out_proj_kv.in_features)))
            nn.init.normal_(self.ff1.weight, mean=0.0, std=1.0 / math.sqrt(float(self.ff1.in_features)))
            nn.init.normal_(self.ff2.weight, mean=0.0, std=1.0 / math.sqrt(float(self.ff2.in_features)))

            nn.init.xavier_uniform_(self.w_xattn_q.view(-1, D_STATE))
            nn.init.xavier_uniform_(self.w_xattn_k.view(-1, self.k_stages))
            nn.init.xavier_uniform_(self.w_xattn_v.view(-1, self.k_stages))
            nn.init.normal_(self.torus_theta, mean=0.0, std=0.6)
            nn.init.normal_(self.root_skew, mean=0.0, std=0.25)
            nn.init.normal_(self.anchor_bank, mean=0.0, std=0.2)
            assert self.w_erase.bias is not None
            self.w_erase.bias.fill_(-1.5)
            nn.init.normal_(self.P_km, mean=0.0, std=0.2)
            self.C_m.fill_(-0.5)
            self.gamma_attn.fill_(0.10)
            self.theta_q.fill_(self.theta_q_init)
            nn.init.normal_(self.phi_u, mean=0.0, std=0.05)
            nn.init.normal_(self.phi_v, mean=0.0, std=0.05)
            nn.init.normal_(self.psi_u, mean=0.0, std=0.05)
            nn.init.normal_(self.psi_v, mean=0.0, std=0.05)

            nn.init.normal_(self.w_a_shared, mean=0.0, std=0.25)
            nn.init.normal_(self.w_a_head, mean=0.0, std=0.05)
            self.b_a_head.fill_(self.b_a_head_init)

            for h_i in range(self.h_cab):
                nn.init.orthogonal_(self.K_anchor[h_i])
            self.V_mem_0.zero_()
            self.alpha_kv_raw.fill_(math.log(math.expm1(self.alpha_kv_init)))
            nn.init.normal_(self.kv_wz.weight, mean=0.0, std=0.01)
            if self.kv_wz.bias is not None:
                self.kv_wz.bias.zero_()
            if self.kv_w_wkv.bias is not None:
                self.kv_w_wkv.bias.fill_(-0.5)
            if self.kv_w_gamma.bias is not None:
                self.kv_w_gamma.bias.fill_(-0.5)

    def encode_dual(
        self, h_blk: torch.Tensor, valid_blk: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b, t_len, _ = h_blk.shape
        v_f = valid_blk.unsqueeze(-1).to(dtype=h_blk.dtype)
        v_f_4d = valid_blk.view(b, 1, t_len, 1).to(dtype=h_blk.dtype)
        x = self.ln_in(h_blk) * v_f
        v_raw = self.w_state(x).view(b, t_len, self.h_cab, D_STATE).transpose(1, 2)
        u_raw = self.w_act(x).view(b, t_len, self.h_cab, D_STATE).transpose(1, 2)
        v_seq = self.ln_state(v_raw) * v_f_4d
        u_seq = self.ln_act(u_raw) * v_f_4d
        return v_seq, u_seq, x

    def compute_master_gate(self, u_seq: torch.Tensor, h_blk: torch.Tensor) -> torch.Tensor:
        """Open-init master write gate: u_a = z_a_shared / sqrt(m_d) + z_a_head + b_a_head + 0.75."""
        h_norm = F.layer_norm(h_blk, (self.d_model,), None, None, 1e-5)
        u_norm = F.layer_norm(u_seq.transpose(1, 2), (self.h_cab, D_STATE), None, None, 1e-5).transpose(1, 2)
        m_d = float(self.d_model) / 64.0
        z_a_shared = (h_norm @ self.w_a_shared) / math.sqrt(64.0)
        z_a_head = torch.einsum("bhtd,hd->bht", u_norm, self.w_a_head) / math.sqrt(float(D_STATE))
        u_a = (
            z_a_shared.transpose(1, 2) / math.sqrt(m_d)
            + z_a_head
            + self.b_a_head.view(1, self.h_cab, 1)
            + 0.75
        )
        self._last_a_preact = u_a
        s_a = _alg_gate(u_a)
        return s_a * s_a

    def forward(
        self,
        h_blk: torch.Tensor,
        valid_blk: torch.Tensor,
        init_state: tuple[torch.Tensor, ...] | None = None,
        eager_reference: bool = False,
        ckpt_stride: int | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
        enforce_strict_fp32()
        b, t_len, _ = h_blk.shape
        stride = int(self.ckpt_stride if ckpt_stride is None else ckpt_stride)
        v_f = valid_blk.unsqueeze(-1).to(dtype=h_blk.dtype)
        v_f_4d = valid_blk.view(b, 1, t_len, 1).to(dtype=h_blk.dtype)

        v_seq, u_seq, _ = self.encode_dual(h_blk, valid_blk)
        self._last_v_seq = v_seq
        self._last_u_seq = u_seq
        self._last_valid_blk = valid_blk

        base_ops = cayley_so(self.base_skew)
        bw = torch.softmax(self.w_base(u_seq), dim=-1)
        a0 = torch.einsum("bhtr,hrij->bhtij", bw, base_ops)
        v0_seq = torch.einsum("bhtij,bhtj->bhti", a0, v_seq)
        alpha = torch.sigmoid(self.w_gate(u_seq))
        erase_logit = self.w_erase(u_seq)
        aw = torch.softmax(self.w_anchor(u_seq), dim=-1)
        p_anc = torch.einsum("bhtr,hrkd->bhtkd", aw, self.anchor_bank)
        if not torch.is_grad_enabled() and not self.training:
            r_ver = int(self.root_skew._version)
            if self._cached_g_roots is None or self._cached_g_roots_ver != r_ver or self._cached_g_roots.device != self.root_skew.device:
                self._cached_g_roots = self.root_skew - self.root_skew.transpose(-1, -2)
                self._cached_g_roots_ver = r_ver
            g_roots = self._cached_g_roots
        else:
            g_roots = self.root_skew - self.root_skew.transpose(-1, -2)

        route_lie = torch.softmax(self.w_route(u_seq), dim=-1)

        pi_m = torch.softmax(self.w_cluster(u_seq), dim=-1)
        c_cb = torch.einsum("bhtm,hmk->bhtk", pi_m, self.C_m)
        p_cb = torch.einsum("bhtm,hmkd->bhtkd", pi_m, self.P_km)

        phi_mat = torch.einsum("hrka,hral->hrkl", self.phi_u, self.phi_v)
        phi_mix = torch.softmax(self.w_phi_mix(u_seq), dim=-1)
        phi = torch.diag_embed(alpha) + torch.einsum("bhtr,hrkl->bhtkl", phi_mix, phi_mat)

        psi_mat = torch.einsum("hrka,hral->hrkl", self.psi_u, self.psi_v)
        psi_mix = torch.softmax(self.w_psi_mix(u_seq), dim=-1)
        psi = torch.einsum("bhtr,hrkl->bhtkl", psi_mix, psi_mat)

        a_t = self.compute_master_gate(u_seq, h_blk)

        # Part B projections
        k_t = F.normalize(self.kv_wk(u_seq), p=2, dim=-1, eps=1e-6)
        q_t = F.normalize(self.kv_wq(u_seq), p=2, dim=-1, eps=1e-6)
        v_t = self.kv_wv(v_seq)
        z_slot = self.kv_wz(u_seq)
        w_kv = _alg_gate(self.kv_w_wkv(u_seq).squeeze(-1))
        gamma_t = _alg_gate(self.kv_w_gamma(u_seq).squeeze(-1))
        u_slot = self.kv_w_u(u_seq)

        self._last_a_t = a_t
        self._last_w_kv = w_kv
        self._last_gamma_t = gamma_t
        self._last_k_t = k_t
        self._last_route_lie = route_lie
        if bool(valid_blk.any()):
            a_mean = a_t.transpose(1, 2)[valid_blk].mean()
        else:
            a_mean = h_blk.new_zeros(())
        self._last_a_mean = a_mean

        if init_state is None:
            cab_init = None
            k_mem_0 = self.K_anchor
            v_mem_0 = self.V_mem_0
        else:
            el_0, mu_0, lam_0, k_mem_0, v_mem_0, vp_0, jp_0, st_0 = init_state
            cab_init = (el_0, mu_0, lam_0, vp_0, jp_0, st_0)

        if (not eager_reference) and v_seq.is_cuda:
            if persistent_cabinet_v127_autograd is None:
                raise RuntimeError("imm_kernels.persistent_cabinet_v127_cuda unavailable on CUDA")
            out_cab = persistent_cabinet_v127_autograd(
                v_seq=v_seq,
                v0_seq=v0_seq,
                erase_logit=erase_logit,
                p_anc=p_anc,
                c_cb=c_cb,
                p_cb=p_cb,
                phi=phi,
                psi=psi,
                route_lie=route_lie,
                a_t=a_t,
                k_t=k_t,
                q_t=q_t,
                v_t=v_t,
                z_slot=z_slot,
                w_kv=w_kv,
                gamma_t=gamma_t,
                u_slot=u_slot,
                K_mem_0=k_mem_0,
                V_mem_0=v_mem_0,
                valid_blk=valid_blk,
                torus_theta=self.torus_theta,
                g_roots=g_roots,
                w_xattn_q=self.w_xattn_q,
                w_xattn_k=self.w_xattn_k,
                w_xattn_v=self.w_xattn_v,
                gamma_attn=self.gamma_attn,
                theta_q=self.theta_q,
                init_state=cab_init,
                gamma_prior=self.gamma_prior,
                lambda_eq=self.lambda_eq,
                damping=self.damping,
                temp_w=self.temp_w,
                temp_r=self.temp_r,
                ckpt_stride=stride,
            )
        else:
            assert reference_cabinet_v127_rollout is not None
            out_cab = reference_cabinet_v127_rollout(
                v_seq=v_seq,
                v0_seq=v0_seq,
                erase_logit=erase_logit,
                p_anc=p_anc,
                c_cb=c_cb,
                p_cb=p_cb,
                phi=phi,
                psi=psi,
                route_lie=route_lie,
                a_t=a_t,
                k_t=k_t,
                q_t=q_t,
                v_t=v_t,
                z_slot=z_slot,
                w_kv=w_kv,
                gamma_t=gamma_t,
                u_slot=u_slot,
                K_mem_0=k_mem_0,
                V_mem_0=v_mem_0,
                valid_blk=valid_blk,
                torus_theta=self.torus_theta,
                g_roots=g_roots,
                w_xattn_q=self.w_xattn_q,
                w_xattn_k=self.w_xattn_k,
                w_xattn_v=self.w_xattn_v,
                gamma_attn=self.gamma_attn,
                theta_q=self.theta_q,
                init_state=cab_init,
                gamma_prior=self.gamma_prior,
                lambda_eq=self.lambda_eq,
                damping=self.damping,
                temp_w=self.temp_w,
                temp_r=self.temp_r,
                ckpt_stride=stride,
            )

        (
            v_hat_seq,
            v_read_seq,
            el_T,
            mu_T,
            lam_T,
            k_mem_T,
            v_mem_T,
            r_write_seq,
            p_read_seq,
            v_prev_T,
            jac_prev_T,
            started_T,
        ) = out_cab

        self._last_v_hat_seq = v_hat_seq
        self._last_v_read_seq = v_read_seq
        self._last_r_write = r_write_seq
        self._last_p_read = p_read_seq
        self._last_K_mem_T = k_mem_T
        self._last_lam_T = lam_T

        alpha_kv = F.softplus(self.alpha_kv_raw).view(1, self.h_cab, 1, 1)
        lie_norm = self.ln_lie_out(v_hat_seq) * v_f_4d
        kv_norm = self.ln_kv_out(v_read_seq) * v_f_4d
        lie_flat = lie_norm.transpose(1, 2).reshape(b, t_len, self.h_cab * D_STATE)
        kv_flat = (kv_norm * alpha_kv).transpose(1, 2).reshape(b, t_len, self.h_cab * self.d_val)

        lie_out = self.out_proj_lie(lie_flat) * v_f
        kv_out = self.out_proj_kv(kv_flat) * v_f
        self._last_lie_out = lie_out
        self._last_kv_out = kv_out

        h_mid = h_blk + lie_out + kv_out
        ff_h = F.gelu(self.ff1(self.ln_ff(h_mid)))
        h_out = h_mid + self.ff2(self.ln_ff2(ff_h)) * v_f

        state_T = (el_T, mu_T, lam_T, k_mem_T, v_mem_T, v_prev_T, jac_prev_T, started_T)
        return h_out, state_T


class IMMUnifiedV127Model(nn.Module):
    """IMM-v127: L_cab stacked unified single-kernel J2-Lie + 8-slot Cayley KV models (S_250k..XL_10M)."""

    def __init__(
        self,
        d_model: int,
        h_cab: int,
        l_cab: int,
        ff_stem: int,
        ff_cab: int,
        vocab_size: int = VOCAB_SIZE,
        block_size: int = 16,
        k_stages: int = K_STAGES,
        k_cab: int = K_CAB,
        d_key: int = D_KEY,
        d_val: int = D_VAL,
        theta_q_init: float = 3.0,
        b_a_head_init: float = 0.20,
        alpha_kv_init: float = 0.10,
        gamma_prior: float = 0.3,
        lambda_eq: float = 0.30,
        damping: float = 0.02,
        temp_w: float = 4.0,
        temp_r: float = 4.0,
        ckpt_stride: int = 16,
        task: str = "both",
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.h_cab = int(h_cab)
        self.l_cab = int(l_cab)
        self.k_stages = int(k_stages)
        self.k_cab = int(k_cab)
        self.d_key = int(d_key)
        self.d_val = int(d_val)
        self.block_size = int(block_size)
        self.task = str(task)

        self.emb = nn.Embedding(int(vocab_size), self.d_model, padding_idx=PAD_ID)
        self.stem = ClauseRespectingLocalBlockStemMS(self.d_model, ff_stem=ff_stem, block_size=self.block_size)
        self.layers = nn.ModuleList(
            [
                IMMUnifiedSingleKernelLayerV127(
                    d_model=self.d_model,
                    h_cab=self.h_cab,
                    ff_dim=int(ff_cab),
                    k_stages=self.k_stages,
                    k_cab=self.k_cab,
                    d_key=self.d_key,
                    d_val=self.d_val,
                    theta_q_init=theta_q_init,
                    b_a_head_init=b_a_head_init,
                    alpha_kv_init=alpha_kv_init,
                    gamma_prior=gamma_prior,
                    lambda_eq=lambda_eq,
                    damping=damping,
                    temp_w=temp_w,
                    temp_r=temp_r,
                    ckpt_stride=ckpt_stride,
                )
                for _ in range(self.l_cab)
            ]
        )
        self.ln_out = nn.LayerNorm(self.d_model)
        has_sb, has_bb = _TASK_HEAD_FLAGS[self.task]
        self.sb_score_head: nn.Linear | None = nn.Linear(self.d_model, 1, bias=True) if has_sb else None
        self.bb_head: nn.Linear | None = nn.Linear(self.d_model, len(ROOMS), bias=True) if has_bb else None

        self._last_a_t: torch.Tensor | None = None
        self._last_a_mean: torch.Tensor = torch.zeros(())
        self._last_lam_T: torch.Tensor | None = None

        _init_weights(self)
        with torch.no_grad():
            for head_mod in (self.bb_head, self.sb_score_head):
                if head_mod is not None:
                    nn.init.normal_(head_mod.weight, mean=0.0, std=1.0 / math.sqrt(float(self.d_model)))
        for layer in self.layers:
            assert isinstance(layer, IMMUnifiedSingleKernelLayerV127)
            layer.post_init_layer()

    def encode_blocks(self, input_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if input_ids.dim() == 3:
            b, t_blk, l = input_ids.shape
            flat_ids = input_ids.reshape(b, t_blk * l)
        else:
            flat_ids = input_ids
        return self.stem(self.emb(flat_ids), flat_ids)

    @torch.no_grad()
    def extract_gate_stats(
        self, input_ids: torch.Tensor, eager_reference: bool = False
    ) -> dict[str, torch.Tensor]:
        """Diagnostic helper returning a_t, w_kv, gamma_t, k_t, r_write, p_read, K_mem_T across layers."""
        h_blk, valid_blk, _ = self.encode_blocks(input_ids)
        a_ls, w_ls, g_ls, k_ls, rw_ls, pr_ls, km_ls, lm_ls = [], [], [], [], [], [], [], []
        h_cur = h_blk
        for layer in self.layers:
            assert isinstance(layer, IMMUnifiedSingleKernelLayerV127)
            h_cur, _ = layer(h_cur, valid_blk, init_state=None, eager_reference=eager_reference)
            assert layer._last_a_t is not None and layer._last_w_kv is not None and layer._last_gamma_t is not None
            assert layer._last_k_t is not None and layer._last_r_write is not None and layer._last_p_read is not None
            assert layer._last_K_mem_T is not None and layer._last_lam_T is not None
            a_ls.append(layer._last_a_t)
            w_ls.append(layer._last_w_kv)
            g_ls.append(layer._last_gamma_t)
            k_ls.append(layer._last_k_t)
            rw_ls.append(layer._last_r_write)
            pr_ls.append(layer._last_p_read)
            km_ls.append(layer._last_K_mem_T)
            lm_ls.append(layer._last_lam_T)
        a_layers = torch.stack(a_ls, dim=0)
        w_layers = torch.stack(w_ls, dim=0)
        g_layers = torch.stack(g_ls, dim=0)
        return {
            "a_by_layer": a_layers,
            "a_heads": a_layers.mean(dim=0),
            "a_mean": a_layers.mean(dim=(0, 2)),
            "w_kv_by_layer": w_layers,
            "gamma_by_layer": g_layers,
            "k_t_by_layer": torch.stack(k_ls, dim=0),
            "r_write_by_layer": torch.stack(rw_ls, dim=0),
            "p_read_by_layer": torch.stack(pr_ls, dim=0),
            "K_mem_T_by_layer": torch.stack(km_ls, dim=0),
            "lam_T_by_layer": torch.stack(lm_ls, dim=0),
            "valid_blk": valid_blk,
        }

    def _run_stack(
        self,
        h_blk: torch.Tensor,
        valid_blk: torch.Tensor,
        prefix_states: list[tuple[torch.Tensor, ...]] | None = None,
        eager_reference: bool = False,
        ckpt_stride: int | None = None,
    ) -> tuple[torch.Tensor, list[tuple[torch.Tensor, ...]], torch.Tensor]:
        next_states: list[tuple[torch.Tensor, ...]] = []
        a_tot = h_blk.new_zeros(())
        h_cur = h_blk
        for li, layer in enumerate(self.layers):
            assert isinstance(layer, IMMUnifiedSingleKernelLayerV127)
            init_st = None if prefix_states is None else prefix_states[li]
            h_cur, st_l = layer(
                h_cur, valid_blk, init_state=init_st, eager_reference=eager_reference, ckpt_stride=ckpt_stride
            )
            next_states.append(st_l)
            a_tot = a_tot + layer._last_a_mean

        a_mean = a_tot / float(self.l_cab)
        last_layer = self.layers[-1]
        assert isinstance(last_layer, IMMUnifiedSingleKernelLayerV127)
        self._last_a_t = last_layer._last_a_t
        self._last_a_mean = a_mean
        self._last_lam_T = last_layer._last_lam_T
        return h_cur, next_states, a_mean

    def forward_babilong(
        self,
        input_ids: torch.Tensor,
        eager_reference: bool = False,
        ckpt_stride: int | None = None,
        compute_lm_loss: bool | None = None,
    ) -> torch.Tensor:
        del compute_lm_loss
        h_blk, valid_blk, _ = self.encode_blocks(input_ids)
        h_out, _, _ = self._run_stack(
            h_blk, valid_blk, prefix_states=None, eager_reference=eager_reference, ckpt_stride=ckpt_stride
        )
        return self.bb_head(self.ln_out(h_out[:, -1]))

    def encode_prefix(
        self,
        prefix_ids: torch.Tensor,
        eager_reference: bool = False,
        ckpt_stride: int | None = None,
        compute_lm_loss: bool | None = None,
    ) -> dict[str, Any]:
        del compute_lm_loss
        h_blk, valid_blk, _ = self.encode_blocks(prefix_ids)
        h_out, next_states, a_mean = self._run_stack(
            h_blk, valid_blk, prefix_states=None, eager_reference=eager_reference, ckpt_stride=ckpt_stride
        )
        return {
            "layer_states": next_states,
            "mu_slots": torch.stack([st[1] for st in next_states], dim=0),
            "lam_slots": torch.stack([st[2] for st in next_states], dim=0),
            "k_mem": torch.stack([st[3] for st in next_states], dim=0),
            "v_mem": torch.stack([st[4] for st in next_states], dim=0),
            "h_last": h_out[:, -1],
            "last_a_mean": a_mean,
        }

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

        rep_states = [tuple(_exp_t(x) for x in st_l) for st_l in prefix_state["layer_states"]]
        h_blk, valid_blk, _ = self.encode_blocks(choices_ids.reshape(b * n_ch, t_tok))
        h_out, _, a_ch = self._run_stack(
            h_blk, valid_blk, prefix_states=rep_states, eager_reference=eager_reference, ckpt_stride=ckpt_stride
        )
        self._last_a_mean = 0.5 * (prefix_state.get("last_a_mean", h_out.new_zeros(())) + a_ch)
        return self.sb_score_head(self.ln_out(h_out[:, -1])).view(b, n_ch)

    def forward_statebench(
        self,
        prefix_ids: torch.Tensor,
        choices_ids: torch.Tensor,
        eager_reference: bool = False,
        ckpt_stride: int | None = None,
        compute_lm_loss: bool | None = None,
    ) -> torch.Tensor:
        st = self.encode_prefix(
            prefix_ids, eager_reference=eager_reference, ckpt_stride=ckpt_stride, compute_lm_loss=compute_lm_loss
        )
        return self.score_choices(st, choices_ids, eager_reference=eager_reference, ckpt_stride=ckpt_stride)


class IMMCoreV127Model(nn.Module):
    """~88.3k Core IMM-v127 Model (block_size=1, L_cab=1, H_cab=1) sharing IMMUnifiedSingleKernelLayerV127."""

    def __init__(
        self,
        vocab_size: int = STRESS_VOCAB_SIZE,
        d_model: int = 64,
        h_cab: int = 1,
        l_cab: int = 1,
        ff_trunk: int = 156,
        ff_cab: int = 200,
        k_stages: int = K_STAGES,
        k_cab: int = K_CAB,
        d_key: int = D_KEY,
        d_val: int = D_VAL,
        theta_q_init: float = 3.0,
        b_a_head_init: float = 0.20,
        alpha_kv_init: float = 0.10,
        gamma_prior: float = 0.3,
        lambda_eq: float = 0.30,
        damping: float = 0.02,
        temp_w: float = 4.0,
        temp_r: float = 4.0,
        ckpt_stride: int = 16,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.h_cab = int(h_cab)
        self.l_cab = int(l_cab)
        self.block_size = 1
        self.k_stages = int(k_stages)
        self.k_cab = int(k_cab)
        self.d_key = int(d_key)
        self.d_val = int(d_val)

        self.emb = nn.Embedding(int(vocab_size), self.d_model, padding_idx=STRESS_PAD)
        self.trunk = ShiftInvTrunkCoreV127(d_model=self.d_model, ff_dim=int(ff_trunk))
        self.reset_proj = nn.Linear(1, self.d_model, bias=False)
        self.layers = nn.ModuleList(
            [
                IMMUnifiedSingleKernelLayerV127(
                    d_model=self.d_model,
                    h_cab=self.h_cab,
                    ff_dim=int(ff_cab),
                    k_stages=self.k_stages,
                    k_cab=self.k_cab,
                    d_key=self.d_key,
                    d_val=self.d_val,
                    theta_q_init=theta_q_init,
                    b_a_head_init=b_a_head_init,
                    alpha_kv_init=alpha_kv_init,
                    gamma_prior=gamma_prior,
                    lambda_eq=lambda_eq,
                    damping=damping,
                    temp_w=temp_w,
                    temp_r=temp_r,
                    ckpt_stride=ckpt_stride,
                )
                for _ in range(self.l_cab)
            ]
        )
        self.ln_out = nn.LayerNorm(self.d_model)
        self.readout = nn.Linear(self.d_model, N_STATES, bias=True)
        self.obs_readout = nn.Linear(D_STATE, N_STATES, bias=True)
        self.act_head = nn.Linear(D_STATE, N_OPS, bias=True)
        self.adv_state_head = nn.Linear(D_STATE, N_STATES, bias=True)
        self.adv_act_head = nn.Linear(D_STATE, N_OPS, bias=True)

        self._last_a_t: torch.Tensor | None = None
        self._last_a_mean: torch.Tensor = torch.zeros(())
        self._last_lam_T: torch.Tensor | None = None
        self._last_v_seq: torch.Tensor | None = None
        self._last_u_seq: torch.Tensor | None = None

        _init_weights(self)
        with torch.no_grad():
            nn.init.xavier_uniform_(self.readout.weight)
            nn.init.xavier_uniform_(self.obs_readout.weight)
        for layer in self.layers:
            assert isinstance(layer, IMMUnifiedSingleKernelLayerV127)
            layer.post_init_layer()

    @torch.no_grad()
    def extract_gate_stats(
        self, stream_tokens: torch.Tensor, eager_reference: bool = False
    ) -> dict[str, torch.Tensor]:
        """Diagnostic helper returning a_t, w_kv, gamma_t, r_write, p_read, K_mem_T across layers."""
        valid_blk = (stream_tokens != STRESS_PAD).any(dim=-1)
        h_cur = _encode_clauses_core(self.emb, self.trunk, stream_tokens) * valid_blk.unsqueeze(-1).to(
            dtype=self.emb.weight.dtype
        )
        a_ls, w_ls, g_ls, rw_ls, pr_ls, km_ls, lm_ls = [], [], [], [], [], [], []
        for layer in self.layers:
            assert isinstance(layer, IMMUnifiedSingleKernelLayerV127)
            h_cur, _ = layer(h_cur, valid_blk, init_state=None, eager_reference=eager_reference)
            assert layer._last_a_t is not None and layer._last_w_kv is not None and layer._last_gamma_t is not None
            assert layer._last_r_write is not None and layer._last_p_read is not None
            assert layer._last_K_mem_T is not None and layer._last_lam_T is not None
            a_ls.append(layer._last_a_t)
            w_ls.append(layer._last_w_kv)
            g_ls.append(layer._last_gamma_t)
            rw_ls.append(layer._last_r_write)
            pr_ls.append(layer._last_p_read)
            km_ls.append(layer._last_K_mem_T)
            lm_ls.append(layer._last_lam_T)
        a_layers = torch.stack(a_ls, dim=0)
        return {
            "a_by_layer": a_layers,
            "a_heads": a_layers.mean(dim=0),
            "a_mean": a_layers.mean(dim=(0, 2)),
            "w_kv_by_layer": torch.stack(w_ls, dim=0),
            "gamma_by_layer": torch.stack(g_ls, dim=0),
            "r_write_by_layer": torch.stack(rw_ls, dim=0),
            "p_read_by_layer": torch.stack(pr_ls, dim=0),
            "K_mem_T_by_layer": torch.stack(km_ls, dim=0),
            "lam_T_by_layer": torch.stack(lm_ls, dim=0),
            "valid_blk": valid_blk,
        }

    def forward_stream(
        self,
        stream_tokens: torch.Tensor,
        reset_flag: torch.Tensor | None = None,
        eager_reference: bool = False,
        ckpt_stride: int | None = None,
        soft_routing: bool = False,
    ) -> torch.Tensor:
        del soft_routing
        valid_blk = (stream_tokens != STRESS_PAD).any(dim=-1)
        h_cur = _encode_clauses_core(self.emb, self.trunk, stream_tokens)
        if reset_flag is not None:
            h_cur = h_cur + self.reset_proj(reset_flag.to(dtype=h_cur.dtype).unsqueeze(-1))
        h_cur = h_cur * valid_blk.unsqueeze(-1).to(dtype=h_cur.dtype)

        a_tot = h_cur.new_zeros(())
        for layer in self.layers:
            assert isinstance(layer, IMMUnifiedSingleKernelLayerV127)
            h_cur, _ = layer(
                h_cur, valid_blk, init_state=None, eager_reference=eager_reference, ckpt_stride=ckpt_stride
            )
            a_tot = a_tot + layer._last_a_mean

        layer0 = self.layers[0]
        last_layer = self.layers[-1]
        assert isinstance(layer0, IMMUnifiedSingleKernelLayerV127)
        assert isinstance(last_layer, IMMUnifiedSingleKernelLayerV127)
        assert layer0._last_v_seq is not None and layer0._last_u_seq is not None
        assert last_layer._last_a_t is not None
        self._last_v_seq = layer0._last_v_seq[:, 0]
        self._last_u_seq = layer0._last_u_seq[:, 0]
        self._last_a_t = last_layer._last_a_t[:, 0].unsqueeze(-1)
        self._last_a_mean = a_tot / float(self.l_cab)
        self._last_lam_T = last_layer._last_lam_T
        return self.readout(self.ln_out(h_cur))


_CABINET_32D_SUBSTRINGS: tuple[str, ...] = (
    "base_skew",
    "w_base.",
    "torus_theta",
    "root_skew",
    "w_gate.",
    "w_erase.",
    "anchor_bank",
    "w_anchor.",
    "w_route.",
    "C_m",
    "P_km",
    "w_cluster.",
    "w_xattn_q",
    "w_xattn_k",
    "w_xattn_v",
    "gamma_attn",
    "theta_q",
    "phi_u",
    "phi_v",
    "w_phi_mix.",
    "psi_u",
    "psi_v",
    "w_psi_mix.",
    "kv_wk.",
    "kv_wq.",
    "kv_wv.",
    "kv_wz.",
    "kv_w_wkv.",
    "kv_w_gamma.",
    "kv_w_u.",
    "alpha_kv_raw",
    "ln_lie_out.",
    "ln_kv_out.",
    "ln_state.",
    "ln_act.",
)


def build_mup_optimizer_v127(
    model: nn.Module,
    lr_base: float,
    weight_decay: float = 0.01,
    a_shared_power: float = 0.5,
) -> torch.optim.AdamW:
    """Build muP-compliant AdamW optimizer: 1/m_d for d_model matrices, 1/m_fan for wide projections, lr_base for emb/norms/32D."""
    d_model = int(getattr(model, "d_model", 64))
    m_d = float(d_model) / 64.0
    lr_matrix = float(lr_base) / m_d
    lr_gate_shared = float(lr_base) / (m_d ** float(a_shared_power))

    groups: dict[tuple[float, float], list[nn.Parameter]] = {}

    def _add(lr_v: float, wd_v: float, p: nn.Parameter) -> None:
        key = (float(lr_v), float(wd_v))
        if key not in groups:
            groups[key] = []
        groups[key].append(p)

    no_decay_tokens = ("bias", "ln", "theta_q", "gamma_attn", "b_a_head", "alpha_kv_raw")
    gate_shared_tokens = ("w_a_shared",)
    gate_head_tokens = ("w_a_head", "b_a_head")
    for pname, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_no_decay = any(tok in pname for tok in no_decay_tokens)
        wd_v = 0.0 if is_no_decay else float(weight_decay)

        if any(tok in pname for tok in gate_shared_tokens):
            _add(lr_gate_shared, wd_v, p)
        elif any(tok in pname for tok in gate_head_tokens):
            _add(float(lr_base), wd_v, p)
        elif pname == "emb.weight" or pname.endswith(".emb.weight"):
            _add(float(lr_base), wd_v, p)
        elif any(sub in pname for sub in _CABINET_32D_SUBSTRINGS):
            _add(float(lr_base), wd_v, p)
        elif pname.startswith("readout.") and d_model == 64:
            _add(float(lr_base), wd_v, p)
        elif p.dim() >= 2 and ("out_proj_lie" in pname or "out_proj_kv" in pname):
            fan_in = float(p.shape[1])
            _add(float(lr_base) * (64.0 / fan_in), wd_v, p)
        elif p.dim() >= 2 and pname.endswith(".ff2.weight") and "layers." in pname:
            fan_in = float(p.shape[1])
            _add(float(lr_base) * (192.0 / fan_in), wd_v, p)
        elif p.dim() >= 2:
            _add(lr_matrix, wd_v, p)
        else:
            _add(float(lr_base), wd_v, p)

    param_groups = [
        {"params": ps, "lr": lr_v, "weight_decay": wd_v}
        for (lr_v, wd_v), ps in groups.items()
        if ps
    ]
    return torch.optim.AdamW(param_groups, lr=float(lr_base))


def assert_model_parity_v127(
    model: nn.Module,
    label: str,
    param_band: tuple[int, int] | None = None,
    d_ff_floor: int = 64,
    d_ff_kv_floor: int = 32,
) -> dict[str, int]:
    """Verify pos_emb == 0, d_ff >= d_ff_floor (and >= in_features), and active non_emb inside tier band."""
    for name, mod in model.named_modules():
        if "pos" in name and isinstance(mod, nn.Embedding):
            raise AssertionError(f"{label}: pos_emb forbidden ({name})")
        if hasattr(mod, "ff1") and hasattr(mod, "ff2"):
            ff1 = getattr(mod, "ff1")
            if isinstance(ff1, (nn.Linear, HeadLinear)):
                req = int(d_ff_kv_floor) if "kv" in name.lower() else int(d_ff_floor)
                bound = req if req > int(ff1.in_features) else int(ff1.in_features)
                if int(ff1.out_features) < bound:
                    raise AssertionError(f"{label}: {name}.ff1 out={ff1.out_features} < bound={bound}")
    bd = active_non_emb_params(model)
    if param_band is not None:
        lo, hi = int(param_band[0]), int(param_band[1])
        if not (lo <= bd["non_emb"] <= hi):
            raise AssertionError(f"{label}: non_emb={bd['non_emb']} outside [{lo}, {hi}]")
    return bd


def check_ast_zero_scaffold_v127_models() -> dict[str, Any]:
    """AST-scan models_1_27.py for zero-scaffold compliance (clamp/min/max/round/floor/masked_fill/logdet/slogdet/detach/if-scaffolds)."""
    src_path = pathlib.Path(__file__).resolve()
    src = src_path.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=src_path.name)

    forbidden_idents = {
        "tol", "logdet", "slogdet", "tr_exc", "occ_mask", "self_mask",
        "is_self", "s_maha", "alpha_q", "surprise", "re", "regex",
        "p_ring_drop", "Op2",
    }
    forbidden_attrs = {
        "clamp", "clamp_", "clamp_min", "clamp_min_", "clamp_max", "clamp_max_",
        "logdet", "slogdet", "masked_fill", "masked_fill_", "detach", "detach_",
        "round", "floor", "ceil", "trunc", "argmax",
    }
    # Note: argmax is allowed ONLY in ClauseRespectingLocalBlockStemMS for finding the last valid non-pad token index.
    forbidden_calls = {"min", "max", "round", "floor", "ceil", "trunc"}
    task_branch_tokens = ("core", "babilong", "statebench", "is_core", "is_bb")

    violations: list[str] = []
    # Locate line range of ClauseRespectingLocalBlockStemMS.forward (valid_tok last-token index)
    stem_lines: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == "ClauseRespectingLocalBlockStemMS":
            for ln_i in range(node.lineno, (node.end_lineno or node.lineno) + 1):
                stem_lines.add(ln_i)

    for node in ast.walk(tree):
        ln = getattr(node, "lineno", 0)
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.name in ("re", "regex") or a.name.startswith(("re.", "regex.")):
                    violations.append(f"line {ln}: forbidden import {a.name}")
        elif isinstance(node, ast.ImportFrom):
            if node.module in ("re", "regex") or (node.module or "").startswith(("re.", "regex.")):
                violations.append(f"line {ln}: forbidden from {node.module} import")
        elif isinstance(node, ast.Attribute):
            if node.attr in forbidden_attrs:
                if node.attr == "argmax" and ln in stem_lines:
                    continue
                violations.append(f"line {ln}: forbidden .{node.attr}")
            if "mask" in node.attr.lower():
                violations.append(f"line {ln}: forbidden mask attr .{node.attr}")
        elif isinstance(node, ast.Name):
            if node.id in forbidden_idents:
                violations.append(f"line {ln}: forbidden ident {node.id}")
            if "mask" in node.id.lower():
                violations.append(f"line {ln}: forbidden mask ident {node.id}")
            if node.id in forbidden_calls:
                violations.append(f"line {ln}: forbidden builtin {node.id}")
        elif isinstance(node, ast.arg) and "mask" in node.arg.lower():
            violations.append(f"line {ln}: forbidden mask arg {node.arg}")
        elif isinstance(node, ast.If):
            test_src = ast.unparse(node.test).lower()
            if any(tok in test_src for tok in task_branch_tokens):
                violations.append(f"line {ln}: forbidden task branch {test_src}")

    return {"passed": len(violations) == 0, "violations": violations, "violation_count": len(violations)}


def build_v127_model(
    arm_name: str,
    tier_name: str,
    gates: dict[str, Any],
    device: torch.device | str = "cpu",
    task: str = "both",
    block_size_override: int | None = None,
    enforce_band: bool = True,
) -> nn.Module:
    """Instantiate a Stage 1.27 neural model for (arm_name, tier_name) and enforce parity."""
    enforce_strict_fp32()
    tcfg = gates["tiers"][tier_name]
    block_size = int(gates.get("block_size", 16) if block_size_override is None else block_size_override)
    ckpt_stride = int(gates.get("ckpt_stride", 16))
    k_stages = int(gates.get("k_stages", K_STAGES))
    k_cab = int(gates.get("k_cab", K_CAB))
    d_key = int(gates.get("d_key", D_KEY))
    d_val = int(gates.get("d_val", D_VAL))
    gamma_prior = float(gates.get("gamma_prior", 0.3))
    lambda_eq = float(gates.get("lambda_eq", 0.30))
    damping = float(gates.get("damping", 0.02))
    temp_w = float(gates.get("temp_w", 4.0))
    temp_r = float(gates.get("temp_r", 4.0))
    theta_q_init = float(gates.get("theta_q_init", 3.0))
    b_a_head_init = float(gates.get("b_a_head_init", 0.20))
    alpha_kv_init = float(gates.get("alpha_kv_init", 0.10))

    is_single_tier = tier_name == "Core_88k"
    if is_single_tier:
        core_vocab = int(gates.get("core_vocab_size", STRESS_VOCAB_SIZE))
        is_v127_single = arm_name == "IMM-v127-Core"
        if is_v127_single:
            l_cab_core = int(tcfg.get("L_cab", gates.get("L_cab_core", 1)))
            mod: nn.Module = IMMCoreV127Model(
                vocab_size=core_vocab,
                d_model=int(tcfg["d_model"]),
                h_cab=int(tcfg["H_cab"]),
                l_cab=l_cab_core,
                ff_trunk=int(tcfg["ff_trunk"]),
                ff_cab=int(tcfg["ff_cab"]),
                k_stages=k_stages,
                k_cab=k_cab,
                d_key=d_key,
                d_val=d_val,
                theta_q_init=theta_q_init,
                b_a_head_init=b_a_head_init,
                alpha_kv_init=alpha_kv_init,
                gamma_prior=gamma_prior,
                lambda_eq=lambda_eq,
                damping=damping,
                temp_w=temp_w,
                temp_r=temp_r,
                ckpt_stride=ckpt_stride,
            )
        else:
            from imm_v1_27_single.baselines_1_27 import build_core_baseline_v127

            mod = build_core_baseline_v127(arm_name, gates)
    else:
        from imm_v1_27_single.baselines_1_27 import (
            CausalTFRoPEFairV127,
            GatedDeltaNetFairV127,
            IMMControlV123,
        )

        vocab_size = int(gates.get("vocab_size", VOCAB_SIZE))
        d_model = int(tcfg["d_model"])
        n_head = int(tcfg["n_head"])
        h_cab = int(tcfg["H_cab"])
        ff_stem = int(tcfg["ff_stem"])
        use_lm = bool(gates.get("use_lm_aux", False))

        if arm_name == "IMM-v127":
            mod = IMMUnifiedV127Model(
                d_model=d_model,
                h_cab=h_cab,
                l_cab=int(tcfg.get("L_cab", gates.get("L_cab", 2))),
                ff_stem=ff_stem,
                ff_cab=int(tcfg["ff_cab"]),
                vocab_size=vocab_size,
                block_size=block_size,
                k_stages=k_stages,
                k_cab=k_cab,
                d_key=d_key,
                d_val=d_val,
                theta_q_init=theta_q_init,
                b_a_head_init=b_a_head_init,
                alpha_kv_init=alpha_kv_init,
                gamma_prior=gamma_prior,
                lambda_eq=lambda_eq,
                damping=damping,
                temp_w=temp_w,
                temp_r=temp_r,
                ckpt_stride=ckpt_stride,
                task=task,
            )
        elif arm_name == "IMM-v123-Control":
            ctrl_bs = int(gates.get("control_block_size", 32) if block_size_override is None else block_size_override)
            mod = IMMControlV123(
                d_model=d_model,
                h_cab=int(tcfg.get("H_cab_ctrl", 1)),
                n_trunk_layers=int(tcfg["n_trunk_ctrl"]),
                ff_stem=ff_stem,
                ff_trunk=int(tcfg["ff_trunk_ctrl"]),
                ff_head=int(tcfg["ff_head_ctrl"]),
                ff_kv=int(tcfg["ff_kv_ctrl"]),
                vocab_size=vocab_size,
                block_size=ctrl_bs,
                k_stages=k_stages,
                k_cab=k_cab,
                gamma_prior=gamma_prior,
                lambda_eq=lambda_eq,
                damping=damping,
                ckpt_stride=ckpt_stride,
                task=task,
            )
        elif arm_name == "GatedDeltaNet-Fair":
            mod = GatedDeltaNetFairV127(
                d_model=d_model,
                n_head=n_head,
                n_layers=int(tcfg["n_seq"]),
                ff_stem=ff_stem,
                ff_dn=int(tcfg["ff_dn"]),
                vocab_size=vocab_size,
                block_size=block_size,
                ckpt_stride=ckpt_stride,
                task=task,
                use_lm_aux=use_lm,
            )
        elif arm_name == "CausalTF-RoPE-Fair":
            mod = CausalTFRoPEFairV127(
                d_model=d_model,
                n_head=n_head,
                n_layers=int(tcfg["n_seq"]),
                ff_stem=ff_stem,
                ff_tf=int(tcfg["ff_tf"]),
                vocab_size=vocab_size,
                block_size=block_size,
                task=task,
                use_lm_aux=use_lm,
            )
        else:
            raise ValueError(f"Unknown 1.27 neural arm: {arm_name}")

    band = tuple(tcfg["band"]) if enforce_band else None
    assert_model_parity_v127(
        mod,
        f"{tier_name}/{arm_name}/{task}",
        band,
        int(gates.get("min_d_ff", 64)),
        int(gates.get("min_d_ff_kv", 32)),
    )
    return mod.to(device)


__all__ = [
    "D_KEY",
    "D_STATE",
    "D_VAL",
    "HAS_V127_KERNEL",
    "K_CAB",
    "K_STAGES",
    "ClauseRespectingLocalBlockStemMS",
    "HeadLayerNorm",
    "HeadLinear",
    "IMMCoreV127Model",
    "IMMUnifiedSingleKernelLayerV127",
    "IMMUnifiedV127Model",
    "ShiftInvTrunkCoreV127",
    "assert_model_parity_v127",
    "build_mup_optimizer_v127",
    "build_v127_model",
    "check_ast_zero_scaffold_v127_models",
    "compute_o1_state_bytes_v127",
    "enforce_strict_fp32",
]
