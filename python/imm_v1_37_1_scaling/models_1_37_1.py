"""Stage 1.37.1 Fused 4-Bank 0-5D + 1-GEMM Pre-Proj + Bounded z_slot + L0 gamma_vip=3.00 + Monotonic 5-Tier Models (Zero-Scaffold, IEEE FP32)."""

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
from dataclasses import dataclass
import math
import pathlib
from typing import Any

import torch
from torch import nn
import torch.nn.functional as F

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

try:
    from imm_kernels.persistent_cabinet_v137_1_cuda import (
        D_KEY,
        D_STATE,
        D_VAL,
        K_CAB,
        K_STAGES,
        compute_o1_state_bytes_v137_1,
        enforce_strict_fp32,
        pack_spd8_upper,
        persistent_cabinet_v137_1_autograd,
        reference_cabinet_v137_1_rollout,
        unpack_spd8_upper,
    )

    HAS_V137_1_KERNEL = True
except ImportError:
    D_STATE = 32
    K_STAGES = 8
    K_CAB = 8
    D_KEY = 16
    D_VAL = 32
    HAS_V137_1_KERNEL = False

    def enforce_strict_fp32() -> None:
        """Enforce strict IEEE FP32 across CUDA matmul and cuDNN convolutions."""
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

    def compute_o1_state_bytes_v137_1(h_cab: int, l_cab: int = 1) -> int:
        """Return exact O(1) persistent state bytes per token stream for IMM v1.37.1 (2,004 B/head/layer)."""
        return 2004 * int(h_cab) * int(l_cab)

    def pack_spd8_upper(lam_64: torch.Tensor) -> torch.Tensor:
        """Fallback upper-triangular packer for symmetric [..., 8, 8] or [..., 64] tensors."""
        lam_8x8 = lam_64.reshape(*lam_64.shape[:-1], K_STAGES, K_STAGES) if lam_64.dim() >= 1 and lam_64.shape[-1] == 64 else lam_64
        idx = [i * K_STAGES + j for i in range(K_STAGES) for j in range(i, K_STAGES)]
        idx_t = torch.tensor(idx, device=lam_8x8.device, dtype=torch.long)
        return torch.index_select(lam_8x8.reshape(*lam_8x8.shape[:-2], 64), -1, idx_t)

    def unpack_spd8_upper(lam_utri_36: torch.Tensor) -> torch.Tensor:
        """Fallback upper-triangular unpacker for [..., 36] -> symmetric [..., 8, 8]."""
        pairs = [(i, j) for i in range(K_STAGES) for j in range(i, K_STAGES)]
        p2i = {p: k for k, p in enumerate(pairs)}
        idx = [p2i[(i, j) if i <= j else (j, i)] for i in range(K_STAGES) for j in range(K_STAGES)]
        idx_t = torch.tensor(idx, device=lam_utri_36.device, dtype=torch.long)
        return torch.index_select(lam_utri_36, -1, idx_t).reshape(*lam_utri_36.shape[:-1], K_STAGES, K_STAGES)

    persistent_cabinet_v137_1_autograd = None  # type: ignore[assignment]
    reference_cabinet_v137_1_rollout = None  # type: ignore[assignment]

try:
    from imm_kernels.persistent_cabinet_v136_cuda import (
        persistent_cabinet_v136_autograd,
        reference_cabinet_v136_rollout,
    )

    HAS_V136_KERNEL = True
except ImportError:
    HAS_V136_KERNEL = False
    persistent_cabinet_v136_autograd = None  # type: ignore[assignment]
    reference_cabinet_v136_rollout = None  # type: ignore[assignment]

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


@dataclass(frozen=True)
class LayerRoleConfig:
    """Per-layer timescale, Fire-Marshal, Bar-Sink, rho_persist, aux-MSE, and sparsity configuration for v1.37.1."""

    role_name: str
    b_open_init: float
    c_marshal_init: float
    c_trainable: bool
    kappa_marshal_init: float
    kappa_trainable: bool
    b_bar_init: float
    b_bar_trainable: bool
    eta_vip_init: float
    eta_vip_trainable: bool
    gamma_vip_init: float
    theta_vip_override: float | None
    gamma_vip_trainable: bool
    turn_bias_init: float
    beta_sparsity_weight: float
    aux_mse_weight: float = 0.0
    out_proj_scale: float = 1.0
    rho_persist: float = 1.0


def fast_working_role(
    out_proj_scale: float = 1.0,
    block_size: int = 16,
    tau: float = 48.0,
    preset: dict[str, Any] | None = None,
) -> LayerRoleConfig:
    """Layer 0 fast_working role: b_open=0.75, frozen gamma_vip=3.00 (theta_vip=None), Bar Sink off (b_bar=-8.0)."""
    p = preset or {}
    tau_v = float(p.get("tau", tau))
    rho_v = math.exp(-float(block_size) / tau_v) if tau_v > 0.0 else float(p.get("rho_persist", 1.0))
    return LayerRoleConfig(
        role_name=str(p.get("role_name", "fast_working")),
        b_open_init=float(p.get("b_open", 0.75)),
        c_marshal_init=float(p.get("C", 7.00)),
        c_trainable=bool(p.get("c_trainable", False)),
        kappa_marshal_init=float(p.get("kappa", 0.50)),
        kappa_trainable=bool(p.get("kappa_trainable", False)),
        b_bar_init=float(p.get("b_bar", -8.00)),
        b_bar_trainable=bool(p.get("b_bar_trainable", False)),
        eta_vip_init=float(p.get("eta_vip", 0.0)),
        eta_vip_trainable=bool(p.get("eta_vip_trainable", False)),
        gamma_vip_init=float(p.get("gamma_vip", 3.00)),
        theta_vip_override=float(p["theta_vip"]) if p.get("theta_vip", None) is not None else None,
        gamma_vip_trainable=bool(p.get("gamma_vip_trainable", False)),
        turn_bias_init=float(p.get("turn_bias", 0.25)),
        beta_sparsity_weight=float(p.get("beta_sparsity", 0.0)),
        aux_mse_weight=float(p.get("aux_mse", 0.15)),
        out_proj_scale=float(p.get("out_proj_scale", out_proj_scale)),
        rho_persist=rho_v,
    )


def slow_archival_role(
    out_proj_scale: float = 1.0,
    preset: dict[str, Any] | None = None,
) -> LayerRoleConfig:
    """Layer 1 slow_archival role: persistent (rho_persist=1.0) Fire-Marshal + active Bar Sink & VIP."""
    p = preset or {}
    return LayerRoleConfig(
        role_name=str(p.get("role_name", "slow_archival")),
        b_open_init=float(p.get("b_open", 0.35)),
        c_marshal_init=float(p.get("C", 2.25)),
        c_trainable=bool(p.get("c_trainable", False)),
        kappa_marshal_init=float(p.get("kappa", 2.00)),
        kappa_trainable=bool(p.get("kappa_trainable", False)),
        b_bar_init=float(p.get("b_bar", 0.25)),
        b_bar_trainable=bool(p.get("b_bar_trainable", True)),
        eta_vip_init=float(p.get("eta_vip", 1.60)),
        eta_vip_trainable=bool(p.get("eta_vip_trainable", True)),
        gamma_vip_init=float(p.get("gamma_vip", 2.20)),
        theta_vip_override=float(p["theta_vip"]) if p.get("theta_vip", None) is not None else None,
        gamma_vip_trainable=bool(p.get("gamma_vip_trainable", True)),
        turn_bias_init=float(p.get("turn_bias", -1.50)),
        beta_sparsity_weight=float(p.get("beta_sparsity", 0.004)),
        aux_mse_weight=float(p.get("aux_mse", 0.0)),
        out_proj_scale=float(p.get("out_proj_scale", out_proj_scale)),
        rho_persist=float(p.get("rho_persist", 1.0)),
    )


def standard_archival_role(
    out_proj_scale: float = 1.0,
    aux_mse_weight: float = 0.0,
    preset: dict[str, Any] | None = None,
) -> LayerRoleConfig:
    """Uniform standard_archival role (rho_persist=1.0) for IMM-Standard ablation baseline."""
    p = preset or {}
    return LayerRoleConfig(
        role_name=str(p.get("role_name", "standard_archival")),
        b_open_init=float(p.get("b_open", 0.25)),
        c_marshal_init=float(p.get("C", 2.50)),
        c_trainable=bool(p.get("c_trainable", False)),
        kappa_marshal_init=float(p.get("kappa", 1.80)),
        kappa_trainable=bool(p.get("kappa_trainable", False)),
        b_bar_init=float(p.get("b_bar", 0.25)),
        b_bar_trainable=bool(p.get("b_bar_trainable", True)),
        eta_vip_init=float(p.get("eta_vip", 1.50)),
        eta_vip_trainable=bool(p.get("eta_vip_trainable", True)),
        gamma_vip_init=float(p.get("gamma_vip", 1.80)),
        theta_vip_override=float(p["theta_vip"]) if p.get("theta_vip", None) is not None else None,
        gamma_vip_trainable=bool(p.get("gamma_vip_trainable", True)),
        turn_bias_init=float(p.get("turn_bias", -1.50)),
        beta_sparsity_weight=float(p.get("beta_sparsity", 0.004)),
        aux_mse_weight=float(aux_mse_weight),
        out_proj_scale=float(p.get("out_proj_scale", out_proj_scale)),
        rho_persist=float(p.get("rho_persist", 1.0)),
    )


def get_layer_roles_v137_1(
    variant: str,
    l_cab: int = 2,
    l1_out_proj_scale: float = 1.0,
    block_size: int = 16,
    gates: dict[str, Any] | None = None,
) -> list[LayerRoleConfig]:
    """Build per-layer LayerRoleConfig list for IMM-DualSpeed or IMM-Standard (out_proj_scale=1.0 everywhere)."""
    del l1_out_proj_scale
    n_layers = int(l_cab)
    presets = (gates or {}).get("role_presets", {})
    base_v = "IMM-DualSpeed" if "DualSpeed" in variant else ("IMM-Standard" if "Standard" in variant else variant)
    if base_v == "IMM-DualSpeed":
        p_l0 = presets.get("DualSpeed_L0")
        p_l1 = presets.get("DualSpeed_L1")
        if n_layers == 1:
            return [slow_archival_role(out_proj_scale=1.0, preset=p_l1)]
        roles = [fast_working_role(out_proj_scale=1.0, block_size=int(block_size), preset=p_l0)]
        for _li in range(1, n_layers):
            roles.append(slow_archival_role(out_proj_scale=1.0, preset=p_l1))
        return roles
    if base_v == "IMM-Standard":
        p_std = presets.get("Standard") or {}
        aux_l0 = float(p_std.get("aux_mse_L0", (gates or {}).get("aux_mse_weight_L0", 0.15)))
        aux_l1 = float(p_std.get("aux_mse_L1", (gates or {}).get("aux_mse_weight_L1", 0.0)))
        return [
            standard_archival_role(
                out_proj_scale=1.0,
                aux_mse_weight=(aux_l0 if li == 0 else aux_l1),
                preset=p_std,
            )
            for li in range(n_layers)
        ]
    raise ValueError(f"Unknown v1.37.1 variant={variant!r}")


def _alg_gate(u: torch.Tensor) -> torch.Tensor:
    """Smooth algebraic sigmoid s(u) = 0.5 * (1 + u * rsqrt(1 + u^2)) in (0, 1)."""
    return 0.5 * (1.0 + u * torch.rsqrt(1.0 + u * u))


def _smooth_bounded_z_slot(z_slot_raw: torch.Tensor) -> torch.Tensor:
    """Smooth (-3, +3) bounded zero-mean z_slot with exact unit slope at 0."""
    z_c = z_slot_raw - z_slot_raw.mean(dim=-1, keepdim=True)
    u_slot_z = z_c * (1.0 / 3.0)
    z_b = 3.0 * u_slot_z * torch.rsqrt(1.0 + u_slot_z * u_slot_z)
    return z_b - z_b.mean(dim=-1, keepdim=True)


class RMSNorm(nn.Module):
    """Zero-mean-free RMSNorm [dim] with learnable scale weight."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.dim = int(dim)
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(self.dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        scale = torch.rsqrt((x * x).mean(dim=-1, keepdim=True) + self.eps)
        return x * scale * self.weight


class HeadRMSNorm(nn.Module):
    """Batched independent per-head RMSNorm [H_cab, dim] with zero loops."""

    def __init__(self, h_cab: int, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.h_cab = int(h_cab)
        self.dim = int(dim)
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(self.h_cab, self.dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        scale = torch.rsqrt((x * x).mean(dim=-1, keepdim=True) + self.eps)
        if x.dim() == 4:
            return x * scale * self.weight.view(1, self.h_cab, 1, self.dim)
        return x * scale * self.weight.view(1, self.h_cab, self.dim)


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
        self.ln_out = nn.LayerNorm(self.d_model)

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
        h_blk = self.ln_out(h_blk).view(b, t_blk, d) * valid_blk.unsqueeze(-1).to(dtype=h_blk.dtype)
        return h_blk, valid_blk, hidden_tok.view(b, t_blk, l, d)


class ShiftInvTrunkSnapV137_1(nn.Module):
    """Exact J2-Ref position-free shift-invariant clause encoder (AST-clean torch.where)."""

    def __init__(self, d_model: int = 56, ff_dim: int = 80) -> None:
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
        return (hidden * w.unsqueeze(-1)).sum(dim=1)


def _encode_clauses_v137_1(emb: nn.Embedding, trunk: ShiftInvTrunkSnapV137_1, stream_tokens: torch.Tensor) -> torch.Tensor:
    b, k, l = stream_tokens.shape
    d = emb.embedding_dim
    hidden = emb(stream_tokens).view(b * k, l, d)
    is_pad = (stream_tokens == STRESS_PAD).view(b * k, l)
    return trunk(hidden, is_pad).view(b, k, d)


class IMMDualSpeedSingleKernelLayerV137_1(nn.Module):
    """Single-kernel v1.37.1 layer with fused 4-bank 0-5D kernel wiring, 1-GEMM 16-HeadLinear fusion, smooth (-3,+3) z_slot, and L0 gamma_vip=3.00."""

    op2_absent: bool = True
    shared_layer_unified: bool = True

    def __init__(
        self,
        d_model: int,
        h_cab: int,
        ff_dim: int,
        role_cfg: LayerRoleConfig | None = None,
        k_stages: int = K_STAGES,
        k_cab: int = K_CAB,
        d_key: int = D_KEY,
        d_val: int = D_VAL,
        theta_q_init: float = 3.0,
        z_patron_offset: float = 0.0,
        g_wa_init: float = 0.95,
        rho_ptr_init: float = 0.92,
        kappa_ptr_init: float = 1.25,
        gamma_rot_bias_init: float = 0.10,
        gamma_prior: float = 0.3,
        lambda_eq: float = 0.30,
        damping: float = 0.02,
        temp_r: float = 4.0,
        ckpt_stride: int = 16,
        use_fused_preproj_and_4bank: bool = True,
    ) -> None:
        super().__init__()
        rc = standard_archival_role() if role_cfg is None else role_cfg
        self.role_cfg = rc
        self.role_name = str(rc.role_name)
        self.d_model = int(d_model)
        self.h_cab = int(h_cab)
        self.ff_dim = int(ff_dim)
        self.k_stages = int(k_stages)
        self.k_cab = int(k_cab)
        self.d_key = int(d_key)
        self.d_val = int(d_val)
        self.theta_q_init = float(theta_q_init)
        self.c_marshal_init = float(rc.c_marshal_init)
        self.kappa_marshal_init = float(rc.kappa_marshal_init)
        self.gamma_vip_init = float(rc.gamma_vip_init)
        self.eta_vip_init = float(rc.eta_vip_init)
        self.b_bar_init = float(rc.b_bar_init)
        self.b_open_init = float(rc.b_open_init)
        self.turn_bias_init = float(rc.turn_bias_init)
        self.beta_sparsity_weight = float(rc.beta_sparsity_weight)
        self.aux_mse_weight = float(rc.aux_mse_weight)
        self.out_proj_scale = float(rc.out_proj_scale)
        self.rho_persist = float(rc.rho_persist)
        assert 0.0 < self.rho_persist <= 1.0, f"rho_persist must be in (0, 1], got {self.rho_persist}"
        self.z_patron_offset = float(z_patron_offset)
        assert self.z_patron_offset == 0.0, f"z_patron_offset must be 0.0 in v1.37.1; got {self.z_patron_offset}"
        self.g_wa_init = float(g_wa_init)
        self.rho_ptr_init = float(rho_ptr_init)
        self.kappa_ptr_init = float(kappa_ptr_init)
        self.gamma_rot_bias_init = float(gamma_rot_bias_init)
        self.gamma_prior = float(gamma_prior)
        self.lambda_eq = float(lambda_eq)
        self.damping = float(damping)
        self.temp_r = float(temp_r)
        self.ckpt_stride = int(ckpt_stride)
        self.use_fused_preproj_and_4bank = bool(use_fused_preproj_and_4bank)

        self.theta_C_init = math.log(self.c_marshal_init / (8.0 - self.c_marshal_init))
        self.theta_kappa_init = math.log(math.expm1(self.kappa_marshal_init))
        if rc.theta_vip_override is not None:
            self.theta_vip_init = float(rc.theta_vip_override)
        else:
            self.theta_vip_init = math.log(math.expm1(self.gamma_vip_init))
        self.theta_rho_init = math.log(self.rho_ptr_init / (1.0 - self.rho_ptr_init))

        # Pre-LN dual state/action encoders
        self.ln_in = nn.LayerNorm(self.d_model)
        self.w_state = nn.Linear(self.d_model, self.h_cab * D_STATE, bias=False)
        self.rms_state = HeadRMSNorm(self.h_cab, D_STATE)
        self.w_act = nn.Linear(self.d_model, self.h_cab * D_STATE, bias=False)
        self.rms_act = HeadRMSNorm(self.h_cab, D_STATE)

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

        # Fire-Marshal + Standing-Room Bar Sink + Exact C3 muP patron gate
        self.w_a_shared = nn.Parameter(torch.empty(self.d_model, 1))
        self.w_a_head = nn.Parameter(torch.empty(self.d_model, self.h_cab))
        self.theta_C = nn.Parameter(torch.full((self.h_cab,), self.theta_C_init), requires_grad=bool(rc.c_trainable))
        self.theta_kappa = nn.Parameter(
            torch.full((self.h_cab,), self.theta_kappa_init), requires_grad=bool(rc.kappa_trainable)
        )
        self.theta_vip = nn.Parameter(
            torch.full((self.h_cab,), self.theta_vip_init), requires_grad=bool(rc.gamma_vip_trainable)
        )
        self.eta_vip = nn.Parameter(
            torch.full((self.h_cab,), self.eta_vip_init), requires_grad=bool(rc.eta_vip_trainable)
        )
        self.b_bar = nn.Parameter(torch.full((self.h_cab,), self.b_bar_init), requires_grad=bool(rc.b_bar_trainable))
        self.b_open = nn.Parameter(torch.full((self.h_cab,), self.b_open_init))
        self.kv_w_vip = HeadLinear(self.h_cab, D_STATE, 1, bias=True)
        self.kv_w_turn = HeadLinear(self.h_cab, D_STATE, 1, bias=True)

        # Part B Phase-pointer Cayley KV + Serial W_kv2lie coupling
        self.register_buffer("K_anchor", torch.zeros(self.h_cab, self.k_cab, self.d_key))
        self.register_buffer("V_mem_0", torch.zeros(self.h_cab, self.k_cab, self.d_val), persistent=False)
        self.kv_wk = HeadLinear(self.h_cab, D_STATE, self.d_key, bias=False)
        self.kv_wq = HeadLinear(self.h_cab, D_STATE, self.d_key, bias=False)
        self.kv_wv = HeadLinear(self.h_cab, D_STATE, self.d_val, bias=False)
        self.kv_wz = HeadLinear(self.h_cab, D_STATE, self.k_cab, bias=False)
        self.kv_wz_read = HeadLinear(self.h_cab, D_STATE, self.k_cab, bias=True)
        self.theta_rho = nn.Parameter(torch.full((self.h_cab,), self.theta_rho_init))
        self.kappa_ptr = nn.Parameter(torch.full((self.h_cab,), self.kappa_ptr_init))
        self.kv_w_gamma = HeadLinear(self.h_cab, D_STATE, 1, bias=True)
        self.kv_w_u = HeadLinear(self.h_cab, D_STATE, self.d_key, bias=False)
        self.W_kv2lie = nn.Parameter(torch.empty(self.h_cab, D_STATE, self.d_val))

        # Balanced 1:1 Readout via independent HeadRMSNorm([lie_branch, kv_branch])
        self.rms_lie_out = HeadRMSNorm(self.h_cab, D_STATE)
        self.out_proj_lie = nn.Linear(self.h_cab * D_STATE, self.d_model, bias=False)
        self.rms_kv_out = HeadRMSNorm(self.h_cab, self.d_val)
        self.out_proj_kv = nn.Linear(self.h_cab * self.d_val, self.d_model, bias=False)

        # Pre-LN FFN trunk
        if self.ff_dim > 0:
            self.ln_ff: nn.LayerNorm | None = nn.LayerNorm(self.d_model)
            self.ff1: nn.Linear | None = nn.Linear(self.d_model, self.ff_dim, bias=False)
            self.ff2: nn.Linear | None = nn.Linear(self.ff_dim, self.d_model, bias=False)
        else:
            self.ln_ff = None
            self.ff1 = None
            self.ff2 = None

        self._u_proj_splits: tuple[int, ...] = (
            N_OPS,
            self.k_stages,
            self.k_stages,
            N_OPS,
            self.k_cab,
            4,
            N_OPS,
            N_OPS,
            1,
            1,
            self.d_key,
            self.d_key,
            self.k_cab,
            self.k_cab,
            1,
            self.d_key,
        )

        # Telemetry fields (raw references; diagnostics scan externally)
        self._last_a_t: torch.Tensor | None = None
        self._last_z_patron: torch.Tensor | None = None
        self._last_z_vip: torch.Tensor | None = None
        self._last_z_turn: torch.Tensor | None = None
        self._last_a_mean: torch.Tensor = torch.zeros(())
        self._last_gamma_t: torch.Tensor | None = None
        self._last_k_t: torch.Tensor | None = None
        self._last_route_lie: torch.Tensor | None = None
        self._last_r_write: torch.Tensor | None = None
        self._last_p_read: torch.Tensor | None = None
        self._last_backpressure: torch.Tensor | None = None
        self._last_r_bar: torch.Tensor | None = None
        self._last_occ_T: torch.Tensor | None = None
        self._last_K_mem_T: torch.Tensor | None = None
        self._last_lam_T: torch.Tensor | None = None
        self._last_v_seq: torch.Tensor | None = None
        self._last_v_hat_seq: torch.Tensor | None = None
        self._last_v_kv_seq: torch.Tensor | None = None
        self._last_mu_read_seq: torch.Tensor | None = None
        self._last_lam_diag_read_seq: torch.Tensor | None = None
        self._last_u_seq: torch.Tensor | None = None
        self._last_lie_out: torch.Tensor | None = None
        self._last_kv_out: torch.Tensor | None = None
        self._last_valid_blk: torch.Tensor | None = None
        self._cached_g_roots: torch.Tensor | None = None
        self._cached_g_roots_ver: int = -1
        self._cached_base_ops: torch.Tensor | None = None
        self._cached_base_ops_ver: int = -1
        self._cached_phi_mat: torch.Tensor | None = None
        self._cached_phi_vers: tuple[int, int] = (-1, -1)
        self._cached_psi_mat: torch.Tensor | None = None
        self._cached_psi_vers: tuple[int, int] = (-1, -1)
        self._cached_w_dual: torch.Tensor | None = None
        self._cached_w_dual_key: tuple[int, int, torch.device, torch.dtype] | None = None
        self._cached_u_proj_w: torch.Tensor | None = None
        self._cached_u_proj_b: torch.Tensor | None = None
        self._cached_u_proj_key: tuple[Any, torch.device, torch.dtype] | None = None

    def post_init_layer(self) -> None:
        with torch.no_grad():
            for mod in self.modules():
                if isinstance(mod, (RMSNorm, HeadRMSNorm)):
                    mod.weight.fill_(1.0)
            for name, param in self.named_parameters():
                if (
                    name.endswith(".weight")
                    and param.dim() >= 2
                    and "ln" not in name
                    and "rms" not in name
                    and "skew" not in name
                    and "bank" not in name
                    and "w_a_" not in name
                    and "W_kv2lie" not in name
                    and "phi_" not in name
                    and "psi_" not in name
                    and "w_xattn_" not in name
                    and "kv_w_vip" not in name
                    and "kv_w_turn" not in name
                    and name not in ("out_proj_lie.weight", "out_proj_kv.weight", "ff1.weight", "ff2.weight")
                ):
                    if param.dim() == 2:
                        nn.init.xavier_uniform_(param)
                    elif param.dim() == 3:
                        for h_i in range(param.shape[0]):
                            nn.init.xavier_uniform_(param[h_i])

            nn.init.normal_(self.out_proj_lie.weight, mean=0.0, std=1.0 / math.sqrt(float(self.out_proj_lie.in_features)))
            nn.init.normal_(self.out_proj_kv.weight, mean=0.0, std=1.0 / math.sqrt(float(self.out_proj_kv.in_features)))
            if self.ff1 is not None and self.ff2 is not None:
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

            # Exact C3 muP gate init: w_a_shared [d_model, 1] and w_a_head [d_model, H_cab] with std=g_wa_init (~0.95)
            nn.init.normal_(self.w_a_shared, mean=0.0, std=self.g_wa_init)
            nn.init.normal_(self.w_a_head, mean=0.0, std=self.g_wa_init)
            self.theta_C.fill_(self.theta_C_init)
            self.theta_kappa.fill_(self.theta_kappa_init)
            self.theta_vip.fill_(self.theta_vip_init)
            self.eta_vip.fill_(self.eta_vip_init)
            self.b_bar.fill_(self.b_bar_init)
            self.b_open.fill_(self.b_open_init)
            nn.init.normal_(self.kv_w_vip.weight, mean=0.0, std=0.05)
            if self.kv_w_vip.bias is not None:
                self.kv_w_vip.bias.fill_(0.0)
            nn.init.normal_(self.kv_w_turn.weight, mean=0.0, std=0.05)
            if self.kv_w_turn.bias is not None:
                self.kv_w_turn.bias.fill_(self.turn_bias_init)

            # Pointer + Cayley + W_kv2lie
            for h_i in range(self.h_cab):
                nn.init.orthogonal_(self.K_anchor[h_i])
            self.V_mem_0.zero_()
            self.theta_rho.fill_(self.theta_rho_init)
            self.kappa_ptr.fill_(self.kappa_ptr_init)
            nn.init.normal_(self.W_kv2lie, mean=0.0, std=0.5 / math.sqrt(float(self.d_val)))
            nn.init.normal_(self.kv_wz.weight, mean=0.0, std=0.05)
            if self.kv_wz.bias is not None:
                self.kv_wz.bias.zero_()
            nn.init.normal_(self.kv_wz_read.weight, mean=0.0, std=0.05)
            if self.kv_wz_read.bias is not None:
                self.kv_wz_read.bias.zero_()
            nn.init.normal_(self.kv_w_gamma.weight, mean=0.0, std=0.05)
            if self.kv_w_gamma.bias is not None:
                self.kv_w_gamma.bias.fill_(self.gamma_rot_bias_init)

    def _get_fused_dual_weight(self) -> torch.Tensor:
        w_s = self.w_state.weight
        w_a = self.w_act.weight
        if not torch.is_grad_enabled() and not self.training:
            key = (int(w_s._version), int(w_a._version), w_s.device, w_s.dtype)
            if self._cached_w_dual is None or self._cached_w_dual_key != key:
                self._cached_w_dual = torch.cat([w_s, w_a], dim=0)
                self._cached_w_dual_key = key
            return self._cached_w_dual
        return torch.cat([w_s, w_a], dim=0)

    def _get_fused_u_proj_params(self) -> tuple[torch.Tensor, torch.Tensor]:
        u_mods = (
            self.w_base,
            self.w_gate,
            self.w_erase,
            self.w_anchor,
            self.w_route,
            self.w_cluster,
            self.w_phi_mix,
            self.w_psi_mix,
            self.kv_w_vip,
            self.kv_w_turn,
            self.kv_wk,
            self.kv_wq,
            self.kv_wz,
            self.kv_wz_read,
            self.kv_w_gamma,
            self.kv_w_u,
        )
        ref_w = self.w_base.weight
        if not torch.is_grad_enabled() and not self.training:
            vers = tuple((int(m.weight._version), -1 if m.bias is None else int(m.bias._version)) for m in u_mods)
            key = (vers, ref_w.device, ref_w.dtype)
            if self._cached_u_proj_key != key or self._cached_u_proj_w is None or self._cached_u_proj_b is None:
                self._cached_u_proj_w = torch.cat([m.weight for m in u_mods], dim=1)
                self._cached_u_proj_b = torch.cat(
                    [ref_w.new_zeros(self.h_cab, m.out_features) if m.bias is None else m.bias for m in u_mods],
                    dim=1,
                )
                self._cached_u_proj_key = key
            return self._cached_u_proj_w, self._cached_u_proj_b
        w_cat = torch.cat([m.weight for m in u_mods], dim=1)
        b_cat = torch.cat(
            [ref_w.new_zeros(self.h_cab, m.out_features) if m.bias is None else m.bias for m in u_mods],
            dim=1,
        )
        return w_cat, b_cat

    def _encode_dual_unfused(
        self, h_blk: torch.Tensor, valid_blk: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b, t_len, _ = h_blk.shape
        v_f = valid_blk.unsqueeze(-1).to(dtype=h_blk.dtype)
        v_f_4d = valid_blk.view(b, 1, t_len, 1).to(dtype=h_blk.dtype)
        x = self.ln_in(h_blk) * v_f
        v_raw = self.w_state(x).view(b, t_len, self.h_cab, D_STATE).transpose(1, 2)
        u_raw = self.w_act(x).view(b, t_len, self.h_cab, D_STATE).transpose(1, 2)
        v_seq = self.rms_state(v_raw) * v_f_4d
        u_seq = self.rms_act(u_raw) * v_f_4d
        return v_seq, u_seq, x

    def encode_dual(
        self, h_blk: torch.Tensor, valid_blk: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if not self.use_fused_preproj_and_4bank:
            return self._encode_dual_unfused(h_blk, valid_blk)
        b, t_len, _ = h_blk.shape
        v_f = valid_blk.unsqueeze(-1).to(dtype=h_blk.dtype)
        v_f_4d = valid_blk.view(b, 1, t_len, 1).to(dtype=h_blk.dtype)
        x = self.ln_in(h_blk) * v_f
        dual_raw = F.linear(x, self._get_fused_dual_weight())
        v_raw_flat, u_raw_flat = dual_raw.split(self.h_cab * D_STATE, dim=-1)
        v_raw = v_raw_flat.view(b, t_len, self.h_cab, D_STATE).transpose(1, 2)
        u_raw = u_raw_flat.view(b, t_len, self.h_cab, D_STATE).transpose(1, 2)
        v_seq = self.rms_state(v_raw) * v_f_4d
        u_seq = self.rms_act(u_raw) * v_f_4d
        return v_seq, u_seq, x

    def compute_patron_logit(self, h_blk: torch.Tensor) -> torch.Tensor:
        """Exact C3 muP width- and head-invariant patron logit via unit RMS + 1/sqrt(d_model)."""
        x_gate = h_blk * torch.rsqrt(h_blk.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        inv_sqrt_d = 1.0 / math.sqrt(float(self.d_model))
        z_shared = (x_gate @ self.w_a_shared) * inv_sqrt_d
        z_head = (x_gate @ self.w_a_head) * inv_sqrt_d
        z_patron = (z_shared + z_head).transpose(1, 2)
        self._last_z_patron = z_patron
        return z_patron

    def _get_stationary_tensors(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if not torch.is_grad_enabled() and not self.training:
            b_ver = int(self.base_skew._version)
            if (
                self._cached_base_ops is None
                or self._cached_base_ops_ver != b_ver
                or self._cached_base_ops.device != self.base_skew.device
            ):
                self._cached_base_ops = cayley_so(self.base_skew)
                self._cached_base_ops_ver = b_ver
            base_ops = self._cached_base_ops

            r_ver = int(self.root_skew._version)
            if (
                self._cached_g_roots is None
                or self._cached_g_roots_ver != r_ver
                or self._cached_g_roots.device != self.root_skew.device
            ):
                self._cached_g_roots = self.root_skew - self.root_skew.transpose(-1, -2)
                self._cached_g_roots_ver = r_ver
            g_roots = self._cached_g_roots

            phi_vers = (int(self.phi_u._version), int(self.phi_v._version))
            if (
                self._cached_phi_mat is None
                or self._cached_phi_vers != phi_vers
                or self._cached_phi_mat.device != self.phi_u.device
            ):
                self._cached_phi_mat = torch.matmul(self.phi_u, self.phi_v)
                self._cached_phi_vers = phi_vers
            phi_mat = self._cached_phi_mat

            psi_vers = (int(self.psi_u._version), int(self.psi_v._version))
            if (
                self._cached_psi_mat is None
                or self._cached_psi_vers != psi_vers
                or self._cached_psi_mat.device != self.psi_u.device
            ):
                self._cached_psi_mat = torch.matmul(self.psi_u, self.psi_v)
                self._cached_psi_vers = psi_vers
            psi_mat = self._cached_psi_mat
        else:
            base_ops = cayley_so(self.base_skew)
            g_roots = self.root_skew - self.root_skew.transpose(-1, -2)
            phi_mat = torch.matmul(self.phi_u, self.phi_v)
            psi_mat = torch.matmul(self.psi_u, self.psi_v)
        return base_ops, g_roots, phi_mat, psi_mat

    def _head_linear_4d(self, x: torch.Tensor, lin: HeadLinear) -> torch.Tensor:
        y = torch.matmul(x, lin.weight.transpose(-1, -2).unsqueeze(0))
        if lin.bias is not None:
            y = y + lin.bias.view(1, lin.h_cab, 1, lin.out_features)
        return y

    def _compute_v0_seq(
        self, v_seq: torch.Tensor, bw: torch.Tensor, base_ops: torch.Tensor
    ) -> torch.Tensor:
        """Strictly 4D contraction (zero [B, H, T, 8, 32] intermediate allocation)."""
        v0_seq = bw[..., 0:1] * torch.matmul(v_seq, base_ops[:, 0].transpose(-1, -2))
        for r_idx in range(1, N_OPS):
            v0_seq = v0_seq + bw[..., r_idx : r_idx + 1] * torch.matmul(v_seq, base_ops[:, r_idx].transpose(-1, -2))
        return v0_seq

    def _unpack_init_state(
        self, init_state: tuple[torch.Tensor, ...] | None
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor, torch.Tensor, tuple[torch.Tensor, ...] | None]:
        if init_state is None:
            return None, None, self.K_anchor, self.V_mem_0, None
        phi_0, occ_0, k_mem_0, v_mem_0, el_0, mu_0, lam_in_0, vp_0, jp_0, st_0 = init_state
        lam_0 = unpack_spd8_upper(lam_in_0) if (lam_in_0.dim() >= 1 and lam_in_0.shape[-1] == 36) else lam_in_0
        return phi_0, occ_0, k_mem_0, v_mem_0, (el_0, mu_0, lam_0, vp_0, jp_0, st_0)

    def _finalize_layer_outputs(
        self,
        h_blk: torch.Tensor,
        valid_blk: torch.Tensor,
        out_cab: tuple[torch.Tensor, ...],
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
        b, t_len, _ = h_blk.shape
        v_f = valid_blk.unsqueeze(-1).to(dtype=h_blk.dtype)
        v_f_4d = valid_blk.view(b, 1, t_len, 1).to(dtype=h_blk.dtype)

        (
            v_hat_seq,
            mu_read_seq,
            lam_diag_read_seq,
            v_kv_seq,
            phi_T,
            occ_T,
            k_mem_T,
            v_mem_T,
            el_T,
            mu_T,
            lam_T,
            v_prev_T,
            jac_prev_T,
            started_T,
            a_t_seq,
            r_write_seq,
            p_read_seq,
            backpressure_seq,
            r_bar_seq,
        ) = out_cab

        v_bht = valid_blk.unsqueeze(1).to(dtype=a_t_seq.dtype)
        a_mean = (a_t_seq * v_bht).sum() / (v_bht.sum() * float(self.h_cab) + 1e-6)

        self._last_a_t = a_t_seq
        self._last_a_mean = a_mean
        self._last_v_hat_seq = v_hat_seq
        self._last_mu_read_seq = mu_read_seq
        self._last_lam_diag_read_seq = lam_diag_read_seq
        self._last_v_kv_seq = v_kv_seq
        self._last_occ_T = occ_T
        self._last_r_write = r_write_seq
        self._last_p_read = p_read_seq
        self._last_backpressure = backpressure_seq
        self._last_r_bar = r_bar_seq
        self._last_K_mem_T = k_mem_T
        self._last_lam_T = lam_T

        lie_norm = self.rms_lie_out(v_hat_seq) * v_f_4d
        kv_norm = self.rms_kv_out(v_kv_seq) * v_f_4d
        lie_flat = lie_norm.transpose(1, 2).reshape(b, t_len, self.h_cab * D_STATE)
        kv_flat = kv_norm.transpose(1, 2).reshape(b, t_len, self.h_cab * self.d_val)

        lie_out = self.out_proj_lie(lie_flat) * v_f * self.out_proj_scale
        kv_out = self.out_proj_kv(kv_flat) * v_f * self.out_proj_scale
        self._last_lie_out = lie_out
        self._last_kv_out = kv_out

        h_mid = h_blk + lie_out + kv_out
        if self.ff1 is not None and self.ff2 is not None and self.ln_ff is not None:
            h_out = h_mid + self.ff2(F.gelu(self.ff1(self.ln_ff(h_mid)))) * v_f
        else:
            h_out = h_mid

        lam_utri_T = pack_spd8_upper(lam_T)
        state_T = (phi_T, occ_T, k_mem_T, v_mem_T, el_T, mu_T, lam_utri_T, v_prev_T, jac_prev_T, started_T)
        return h_out, state_T

    def _forward_unfused_v136_equiv(
        self,
        h_blk: torch.Tensor,
        valid_blk: torch.Tensor,
        init_state: tuple[torch.Tensor, ...] | None = None,
        eager_reference: bool = False,
        ckpt_stride: int | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
        """Unfused v1.36-equivalent path (separate HeadLinear + 5D p_anc/p_cb/phi/psi + persistent_cabinet_v136_autograd) for Upgrade 3 A/B."""
        enforce_strict_fp32()
        b, t_len, _ = h_blk.shape
        if eager_reference:
            assert b <= 2 and t_len <= 32, f"eager_reference strictly limited to B<=2, T<=32; got B={b}, T={t_len}"
        stride = int(self.ckpt_stride if ckpt_stride is None else ckpt_stride)

        v_seq, u_seq, _ = self._encode_dual_unfused(h_blk, valid_blk)
        self._last_v_seq = v_seq
        self._last_u_seq = u_seq
        self._last_valid_blk = valid_blk

        base_ops, g_roots, phi_mat, psi_mat = self._get_stationary_tensors()

        bw = torch.softmax(self.w_base(u_seq), dim=-1)
        v0_seq = self._compute_v0_seq(v_seq, bw, base_ops)
        alpha = torch.sigmoid(self.w_gate(u_seq))
        erase_logit = self.w_erase(u_seq)
        aw = torch.softmax(self.w_anchor(u_seq), dim=-1)
        p_anc = torch.einsum("bhtr,hrkd->bhtkd", aw, self.anchor_bank)
        route_lie = torch.softmax(self.w_route(u_seq), dim=-1)

        pi_m = torch.softmax(self.w_cluster(u_seq), dim=-1)
        c_cb = torch.einsum("bhtm,hmk->bhtk", pi_m, self.C_m)
        p_cb = torch.einsum("bhtm,hmkd->bhtkd", pi_m, self.P_km)

        phi_mix = torch.softmax(self.w_phi_mix(u_seq), dim=-1)
        phi = torch.diag_embed(alpha) + torch.einsum("bhtr,hrkl->bhtkl", phi_mix, phi_mat)

        psi_mix = torch.softmax(self.w_psi_mix(u_seq), dim=-1)
        psi = torch.einsum("bhtr,hrkl->bhtkl", psi_mix, psi_mat)

        z_patron = self.compute_patron_logit(h_blk)
        z_vip = self.kv_w_vip(u_seq).squeeze(-1)
        z_turn = self.kv_w_turn(u_seq).squeeze(-1)
        self._last_z_vip = z_vip
        self._last_z_turn = z_turn

        k_t = F.normalize(self.kv_wk(u_seq), p=2, dim=-1, eps=1e-6)
        q_t = F.normalize(self.kv_wq(u_seq), p=2, dim=-1, eps=1e-6)
        v_t = self.kv_wv(v_seq)
        z_slot = _smooth_bounded_z_slot(self.kv_wz(u_seq))
        z_read = self.kv_wz_read(u_seq)
        gamma_t = _alg_gate(self.kv_w_gamma(u_seq).squeeze(-1))
        u_slot = self.kv_w_u(u_seq)

        self._last_gamma_t = gamma_t
        self._last_k_t = k_t
        self._last_route_lie = route_lie

        phi_0, occ_0, k_mem_0, v_mem_0, cab_init = self._unpack_init_state(init_state)

        if (not eager_reference) and v_seq.is_cuda:
            if persistent_cabinet_v136_autograd is None:
                raise RuntimeError("imm_kernels.persistent_cabinet_v136_cuda unavailable on CUDA")
            out_cab = persistent_cabinet_v136_autograd(
                v_seq=v_seq,
                v0_seq=v0_seq,
                erase_logit=erase_logit,
                p_anc=p_anc,
                c_cb=c_cb,
                p_cb=p_cb,
                phi=phi,
                psi=psi,
                route_lie=route_lie,
                z_patron=z_patron,
                z_vip=z_vip,
                z_turn=z_turn,
                theta_C=self.theta_C,
                theta_kappa=self.theta_kappa,
                theta_vip=self.theta_vip,
                eta_vip=self.eta_vip,
                b_bar=self.b_bar,
                b_open=self.b_open,
                k_t=k_t,
                q_t=q_t,
                v_t=v_t,
                z_slot=z_slot,
                z_read=z_read,
                theta_rho=self.theta_rho,
                kappa_ptr=self.kappa_ptr,
                gamma_t=gamma_t,
                u_slot=u_slot,
                W_kv2lie=self.W_kv2lie,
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
                phi_0=phi_0,
                occ_0=occ_0,
                init_state=cab_init,
                gamma_prior=self.gamma_prior,
                lambda_eq=self.lambda_eq,
                damping=self.damping,
                temp_r=self.temp_r,
                ckpt_stride=stride,
                K_anchor=self.K_anchor,
                rho_persist=self.rho_persist,
            )
        else:
            assert reference_cabinet_v136_rollout is not None
            out_cab = reference_cabinet_v136_rollout(
                v_seq=v_seq,
                v0_seq=v0_seq,
                erase_logit=erase_logit,
                p_anc=p_anc,
                c_cb=c_cb,
                p_cb=p_cb,
                phi=phi,
                psi=psi,
                route_lie=route_lie,
                z_patron=z_patron,
                z_vip=z_vip,
                z_turn=z_turn,
                theta_C=self.theta_C,
                theta_kappa=self.theta_kappa,
                theta_vip=self.theta_vip,
                eta_vip=self.eta_vip,
                b_bar=self.b_bar,
                b_open=self.b_open,
                k_t=k_t,
                q_t=q_t,
                v_t=v_t,
                z_slot=z_slot,
                z_read=z_read,
                theta_rho=self.theta_rho,
                kappa_ptr=self.kappa_ptr,
                gamma_t=gamma_t,
                u_slot=u_slot,
                W_kv2lie=self.W_kv2lie,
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
                phi_0=phi_0,
                occ_0=occ_0,
                init_state=cab_init,
                gamma_prior=self.gamma_prior,
                lambda_eq=self.lambda_eq,
                damping=self.damping,
                temp_r=self.temp_r,
                ckpt_stride=stride,
                K_anchor=self.K_anchor,
                rho_persist=self.rho_persist,
            )

        return self._finalize_layer_outputs(h_blk, valid_blk, out_cab)

    def forward(
        self,
        h_blk: torch.Tensor,
        valid_blk: torch.Tensor,
        init_state: tuple[torch.Tensor, ...] | None = None,
        eager_reference: bool = False,
        ckpt_stride: int | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
        if not self.use_fused_preproj_and_4bank:
            return self._forward_unfused_v136_equiv(
                h_blk, valid_blk, init_state=init_state, eager_reference=eager_reference, ckpt_stride=ckpt_stride
            )

        enforce_strict_fp32()
        b, t_len, _ = h_blk.shape
        if eager_reference:
            assert b <= 2 and t_len <= 32, f"eager_reference strictly limited to B<=2, T<=32; got B={b}, T={t_len}"
        stride = int(self.ckpt_stride if ckpt_stride is None else ckpt_stride)

        v_seq, u_seq, _ = self._encode_dual_unfused(h_blk, valid_blk)
        self._last_v_seq = v_seq
        self._last_u_seq = u_seq
        self._last_valid_blk = valid_blk

        base_ops, g_roots, phi_mat, psi_mat = self._get_stationary_tensors()

        bw = torch.softmax(torch.matmul(u_seq, self.w_base.weight.transpose(-1, -2).unsqueeze(0)) + self.w_base.bias.view(1, self.h_cab, 1, self.w_base.out_features), dim=-1)
        v0_seq = self._compute_v0_seq(v_seq, bw, base_ops)
        alpha = torch.sigmoid(self._head_linear_4d(u_seq, self.w_gate))
        erase_logit = self._head_linear_4d(u_seq, self.w_erase)
        aw = torch.softmax(self._head_linear_4d(u_seq, self.w_anchor), dim=-1)
        route_lie = torch.softmax(self._head_linear_4d(u_seq, self.w_route), dim=-1)
        pi_m = torch.softmax(self._head_linear_4d(u_seq, self.w_cluster), dim=-1)
        c_cb = torch.matmul(pi_m, self.C_m.unsqueeze(0))
        phi_mix = torch.softmax(self._head_linear_4d(u_seq, self.w_phi_mix), dim=-1)
        psi_mix = torch.softmax(self._head_linear_4d(u_seq, self.w_psi_mix), dim=-1)

        z_patron = self.compute_patron_logit(h_blk)
        z_vip = self._head_linear_4d(u_seq, self.kv_w_vip).squeeze(-1)
        z_turn = self._head_linear_4d(u_seq, self.kv_w_turn).squeeze(-1)
        self._last_z_vip = z_vip
        self._last_z_turn = z_turn

        k_t = F.normalize(self._head_linear_4d(u_seq, self.kv_wk), p=2, dim=-1, eps=1e-6)
        q_t = F.normalize(self._head_linear_4d(u_seq, self.kv_wq), p=2, dim=-1, eps=1e-6)
        v_t = self._head_linear_4d(v_seq, self.kv_wv)
        z_slot = _smooth_bounded_z_slot(self._head_linear_4d(u_seq, self.kv_wz))
        z_read = self._head_linear_4d(u_seq, self.kv_wz_read)
        gamma_t = _alg_gate(self._head_linear_4d(u_seq, self.kv_w_gamma).squeeze(-1))
        u_slot = self._head_linear_4d(u_seq, self.kv_w_u)

        self._last_gamma_t = gamma_t
        self._last_k_t = k_t
        self._last_route_lie = route_lie

        phi_0, occ_0, k_mem_0, v_mem_0, cab_init = self._unpack_init_state(init_state)

        if (not eager_reference) and v_seq.is_cuda:
            if persistent_cabinet_v137_1_autograd is None:
                raise RuntimeError("imm_kernels.persistent_cabinet_v137_1_cuda unavailable on CUDA")
            out_cab = persistent_cabinet_v137_1_autograd(
                v_seq=v_seq,
                v0_seq=v0_seq,
                erase_logit=erase_logit,
                aw=aw,
                c_cb=c_cb,
                pi_m=pi_m,
                alpha=alpha,
                phi_mix=phi_mix,
                psi_mix=psi_mix,
                route_lie=route_lie,
                z_patron=z_patron,
                z_vip=z_vip,
                z_turn=z_turn,
                theta_C=self.theta_C,
                theta_kappa=self.theta_kappa,
                theta_vip=self.theta_vip,
                eta_vip=self.eta_vip,
                b_bar=self.b_bar,
                b_open=self.b_open,
                k_t=k_t,
                q_t=q_t,
                v_t=v_t,
                z_slot=z_slot,
                z_read=z_read,
                theta_rho=self.theta_rho,
                kappa_ptr=self.kappa_ptr,
                gamma_t=gamma_t,
                u_slot=u_slot,
                W_kv2lie=self.W_kv2lie,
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
                anchor_bank=self.anchor_bank,
                P_km=self.P_km,
                phi_mat=phi_mat,
                psi_mat=psi_mat,
                phi_0=phi_0,
                occ_0=occ_0,
                init_state=cab_init,
                gamma_prior=self.gamma_prior,
                lambda_eq=self.lambda_eq,
                damping=self.damping,
                temp_r=self.temp_r,
                ckpt_stride=stride,
                K_anchor=self.K_anchor,
                rho_persist=self.rho_persist,
            )
        else:
            assert reference_cabinet_v137_1_rollout is not None
            out_cab = reference_cabinet_v137_1_rollout(
                v_seq=v_seq,
                v0_seq=v0_seq,
                erase_logit=erase_logit,
                aw=aw,
                c_cb=c_cb,
                pi_m=pi_m,
                alpha=alpha,
                phi_mix=phi_mix,
                psi_mix=psi_mix,
                route_lie=route_lie,
                z_patron=z_patron,
                z_vip=z_vip,
                z_turn=z_turn,
                theta_C=self.theta_C,
                theta_kappa=self.theta_kappa,
                theta_vip=self.theta_vip,
                eta_vip=self.eta_vip,
                b_bar=self.b_bar,
                b_open=self.b_open,
                k_t=k_t,
                q_t=q_t,
                v_t=v_t,
                z_slot=z_slot,
                z_read=z_read,
                theta_rho=self.theta_rho,
                kappa_ptr=self.kappa_ptr,
                gamma_t=gamma_t,
                u_slot=u_slot,
                W_kv2lie=self.W_kv2lie,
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
                anchor_bank=self.anchor_bank,
                P_km=self.P_km,
                phi_mat=phi_mat,
                psi_mat=psi_mat,
                phi_0=phi_0,
                occ_0=occ_0,
                init_state=cab_init,
                gamma_prior=self.gamma_prior,
                lambda_eq=self.lambda_eq,
                damping=self.damping,
                temp_r=self.temp_r,
                ckpt_stride=stride,
                K_anchor=self.K_anchor,
                rho_persist=self.rho_persist,
            )

        return self._finalize_layer_outputs(h_blk, valid_blk, out_cab)


class IMMDualSpeedV137_1Model(nn.Module):
    """IMM-v137_1: Clean deterministic L_cab=2 stack (S_250k..XL_10M, 2,004 B/head SPD8 upper-tri state, fused 4-bank 0-5D + 1-GEMM)."""

    def __init__(
        self,
        d_model: int,
        h_cab: int,
        l_cab: int,
        ff_stem: int,
        ff_cab: int,
        variant: str = "IMM-DualSpeed",
        vocab_size: int = VOCAB_SIZE,
        block_size: int = 16,
        k_stages: int = K_STAGES,
        k_cab: int = K_CAB,
        d_key: int = D_KEY,
        d_val: int = D_VAL,
        theta_q_init: float = 3.0,
        z_patron_offset: float = 0.0,
        g_wa_init: float = 0.95,
        rho_ptr_init: float = 0.92,
        kappa_ptr_init: float = 1.25,
        gamma_rot_bias_init: float = 0.10,
        gamma_prior: float = 0.3,
        lambda_eq: float = 0.30,
        damping: float = 0.02,
        temp_r: float = 4.0,
        ckpt_stride: int = 16,
        p_l0_bypass_drop: float = 0.0,
        task: str = "both",
        gates: dict[str, Any] | None = None,
        use_fused_preproj_and_4bank: bool = True,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.h_cab = int(h_cab)
        self.l_cab = int(l_cab)
        self.variant = str(variant)
        self.k_stages = int(k_stages)
        self.k_cab = int(k_cab)
        self.d_key = int(d_key)
        self.d_val = int(d_val)
        self.block_size = int(block_size)
        self.p_l0_bypass_drop = float(p_l0_bypass_drop)
        assert self.p_l0_bypass_drop == 0.0, f"Skip-drop deleted in v1.37.1; got {self.p_l0_bypass_drop}"
        self.task = str(task)

        roles = get_layer_roles_v137_1(
            self.variant,
            l_cab=self.l_cab,
            l1_out_proj_scale=1.0,
            block_size=self.block_size,
            gates=gates,
        )
        self.emb = nn.Embedding(int(vocab_size), self.d_model, padding_idx=PAD_ID)
        self.stem = ClauseRespectingLocalBlockStemMS(self.d_model, ff_stem=ff_stem, block_size=self.block_size)
        self.layers = nn.ModuleList(
            [
                IMMDualSpeedSingleKernelLayerV137_1(
                    d_model=self.d_model,
                    h_cab=self.h_cab,
                    ff_dim=int(ff_cab),
                    role_cfg=roles[li],
                    k_stages=self.k_stages,
                    k_cab=self.k_cab,
                    d_key=self.d_key,
                    d_val=self.d_val,
                    theta_q_init=theta_q_init,
                    z_patron_offset=z_patron_offset,
                    g_wa_init=g_wa_init,
                    rho_ptr_init=rho_ptr_init,
                    kappa_ptr_init=kappa_ptr_init,
                    gamma_rot_bias_init=gamma_rot_bias_init,
                    gamma_prior=gamma_prior,
                    lambda_eq=lambda_eq,
                    damping=damping,
                    temp_r=temp_r,
                    ckpt_stride=ckpt_stride,
                    use_fused_preproj_and_4bank=use_fused_preproj_and_4bank,
                )
                for li in range(self.l_cab)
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
            self.emb.weight.mul_(10.0)
            self.emb.weight[PAD_ID].zero_()
            for head_mod in (self.bb_head, self.sb_score_head):
                if head_mod is not None:
                    nn.init.normal_(head_mod.weight, mean=0.0, std=1.0 / math.sqrt(float(self.d_model)))
        for layer in self.layers:
            assert isinstance(layer, IMMDualSpeedSingleKernelLayerV137_1)
            layer.post_init_layer()
            with torch.no_grad():
                layer.out_proj_lie.weight.mul_(0.75)
                layer.out_proj_kv.weight.mul_(0.75)
                if layer.ff2 is not None:
                    layer.ff2.weight.mul_(0.75)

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
        """Diagnostic helper returning a_t, occ_T, vip/turn, backpressure, r_bar, r_write, p_read, K_mem_T."""
        h_blk, valid_blk, _ = self.encode_blocks(input_ids)
        a_ls, g_ls, k_ls, rw_ls, pr_ls, km_ls, lm_ls = [], [], [], [], [], [], []
        occ_ls, bp_ls, rb_ls, zv_ls, zt_ls = [], [], [], [], []
        h_cur = h_blk
        for layer in self.layers:
            assert isinstance(layer, IMMDualSpeedSingleKernelLayerV137_1)
            h_cur, _ = layer(h_cur, valid_blk, init_state=None, eager_reference=eager_reference)
            assert layer._last_a_t is not None and layer._last_gamma_t is not None
            assert layer._last_k_t is not None and layer._last_r_write is not None and layer._last_p_read is not None
            assert layer._last_K_mem_T is not None and layer._last_lam_T is not None
            assert layer._last_occ_T is not None and layer._last_backpressure is not None
            assert layer._last_r_bar is not None
            assert layer._last_z_vip is not None and layer._last_z_turn is not None
            a_ls.append(layer._last_a_t)
            g_ls.append(layer._last_gamma_t)
            k_ls.append(layer._last_k_t)
            rw_ls.append(layer._last_r_write)
            pr_ls.append(layer._last_p_read)
            km_ls.append(layer._last_K_mem_T)
            lm_ls.append(layer._last_lam_T)
            occ_ls.append(layer._last_occ_T)
            bp_ls.append(layer._last_backpressure)
            rb_ls.append(layer._last_r_bar)
            zv_ls.append(layer._last_z_vip)
            zt_ls.append(layer._last_z_turn)
        a_layers = torch.stack(a_ls, dim=0)
        return {
            "a_by_layer": a_layers,
            "a_heads": a_layers.mean(dim=0),
            "a_mean": a_layers.mean(dim=(0, 2)),
            "gamma_by_layer": torch.stack(g_ls, dim=0),
            "k_t_by_layer": torch.stack(k_ls, dim=0),
            "r_write_by_layer": torch.stack(rw_ls, dim=0),
            "p_read_by_layer": torch.stack(pr_ls, dim=0),
            "K_mem_T_by_layer": torch.stack(km_ls, dim=0),
            "lam_T_by_layer": torch.stack(lm_ls, dim=0),
            "occ_T_by_layer": torch.stack(occ_ls, dim=0),
            "backpressure_by_layer": torch.stack(bp_ls, dim=0),
            "r_bar_by_layer": torch.stack(rb_ls, dim=0),
            "z_vip_by_layer": torch.stack(zv_ls, dim=0),
            "z_turn_by_layer": torch.stack(zt_ls, dim=0),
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
            assert isinstance(layer, IMMDualSpeedSingleKernelLayerV137_1)
            init_st = None if prefix_states is None else prefix_states[li]
            h_cur, st_l = layer(
                h_cur,
                valid_blk,
                init_state=init_st,
                eager_reference=eager_reference,
                ckpt_stride=ckpt_stride,
            )
            next_states.append(st_l)
            a_tot = a_tot + layer._last_a_mean

        a_mean = a_tot / float(self.l_cab)
        last_layer = self.layers[-1]
        assert isinstance(last_layer, IMMDualSpeedSingleKernelLayerV137_1)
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
        assert self.bb_head is not None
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
            "phi_ptr": torch.stack([st[0] for st in next_states], dim=0),
            "occ_slots": torch.stack([st[1] for st in next_states], dim=0),
            "k_mem": torch.stack([st[2] for st in next_states], dim=0),
            "v_mem": torch.stack([st[3] for st in next_states], dim=0),
            "el_slots": torch.stack([st[4] for st in next_states], dim=0),
            "mu_slots": torch.stack([st[5] for st in next_states], dim=0),
            "lam_utri": torch.stack([st[6] for st in next_states], dim=0),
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
        assert self.sb_score_head is not None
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


class IMMCoreV137_1Model(nn.Module):
    """~88.0k Core_88k IMM-v137_1 Model (L_cab=2, H_cab=1, block_size=1, 4,008 B O(1) state)."""

    def __init__(
        self,
        vocab_size: int = STRESS_VOCAB_SIZE,
        d_model: int = 56,
        h_cab: int = 1,
        l_cab: int = 2,
        ff_trunk: int = 80,
        ff_cab: int = 0,
        variant: str = "IMM-DualSpeed",
        l1_out_proj_scale: float = 1.0,
        k_stages: int = K_STAGES,
        k_cab: int = K_CAB,
        d_key: int = D_KEY,
        d_val: int = D_VAL,
        theta_q_init: float = 3.0,
        z_patron_offset: float = 0.0,
        g_wa_init: float = 0.95,
        rho_ptr_init: float = 0.92,
        kappa_ptr_init: float = 1.25,
        gamma_rot_bias_init: float = 0.10,
        gamma_prior: float = 0.3,
        lambda_eq: float = 0.30,
        damping: float = 0.02,
        temp_r: float = 4.0,
        ckpt_stride: int = 16,
        p_l0_bypass_drop: float = 0.0,
        gates: dict[str, Any] | None = None,
        use_fused_preproj_and_4bank: bool = True,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.h_cab = int(h_cab)
        self.l_cab = int(l_cab)
        self.variant = str(variant)
        self.block_size = 1
        self.k_stages = int(k_stages)
        self.k_cab = int(k_cab)
        self.d_key = int(d_key)
        self.d_val = int(d_val)
        self.p_l0_bypass_drop = float(p_l0_bypass_drop)
        assert self.p_l0_bypass_drop == 0.0, f"Skip-drop deleted in v1.37.1; got {self.p_l0_bypass_drop}"

        roles = get_layer_roles_v137_1(
            self.variant,
            l_cab=self.l_cab,
            l1_out_proj_scale=l1_out_proj_scale,
            block_size=1,
            gates=gates,
        )
        self.emb = nn.Embedding(int(vocab_size), self.d_model, padding_idx=STRESS_PAD)
        self.trunk = ShiftInvTrunkSnapV137_1(d_model=self.d_model, ff_dim=int(ff_trunk))
        self.reset_proj = nn.Linear(1, self.d_model, bias=False)
        self.layers = nn.ModuleList(
            [
                IMMDualSpeedSingleKernelLayerV137_1(
                    d_model=self.d_model,
                    h_cab=self.h_cab,
                    ff_dim=int(ff_cab),
                    role_cfg=roles[li],
                    k_stages=self.k_stages,
                    k_cab=self.k_cab,
                    d_key=self.d_key,
                    d_val=self.d_val,
                    theta_q_init=theta_q_init,
                    z_patron_offset=z_patron_offset,
                    g_wa_init=g_wa_init,
                    rho_ptr_init=rho_ptr_init,
                    kappa_ptr_init=kappa_ptr_init,
                    gamma_rot_bias_init=gamma_rot_bias_init,
                    gamma_prior=gamma_prior,
                    lambda_eq=lambda_eq,
                    damping=damping,
                    temp_r=temp_r,
                    ckpt_stride=ckpt_stride,
                    use_fused_preproj_and_4bank=use_fused_preproj_and_4bank,
                )
                for li in range(self.l_cab)
            ]
        )
        self.ln_out = nn.LayerNorm(self.d_model)
        self.readout = nn.Linear(self.d_model, N_STATES, bias=True)
        self.obs_readout = nn.Linear(D_STATE, N_STATES, bias=True)
        self.act_head = nn.Linear(D_STATE, N_OPS, bias=True)
        self.adv_state_head = nn.Linear(D_STATE, N_STATES, bias=True)
        self.adv_act_head = nn.Linear(D_STATE, N_OPS, bias=True)
        self.kv_mix = nn.Linear(D_STATE, 1, bias=True)
        self.kv_ro = nn.Linear(D_STATE, N_STATES, bias=True)

        self._last_a_t: torch.Tensor | None = None
        self._last_a_mean: torch.Tensor = torch.zeros(())
        self._last_lam_T: torch.Tensor | None = None
        self._last_v_seq: torch.Tensor | None = None
        self._last_u_seq: torch.Tensor | None = None

        _init_weights(self)
        with torch.no_grad():
            nn.init.xavier_uniform_(self.readout.weight)
            nn.init.xavier_uniform_(self.obs_readout.weight)
            for mod in (self.kv_mix, self.kv_ro):
                nn.init.normal_(mod.weight, 0.0, 0.02)
                if mod.bias is not None:
                    mod.bias.zero_()
        for layer in self.layers:
            assert isinstance(layer, IMMDualSpeedSingleKernelLayerV137_1)
            layer.post_init_layer()
            with torch.no_grad():
                layer.out_proj_lie.weight.mul_(0.75)
                layer.out_proj_kv.weight.mul_(0.75)
        with torch.no_grad():
            self.obs_readout.weight.mul_(0.72)
            self.readout.weight.mul_(0.20)
            nn.init.xavier_uniform_(self.kv_ro.weight)
            self.kv_ro.weight.mul_(0.50)

    @torch.no_grad()
    def extract_gate_stats(
        self, stream_tokens: torch.Tensor, eager_reference: bool = False
    ) -> dict[str, torch.Tensor]:
        """Diagnostic helper returning a_t, occ_T, vip/turn, backpressure, r_bar, r_write, p_read, K_mem_T."""
        valid_blk = (stream_tokens != STRESS_PAD).any(dim=-1)
        h_cur = _encode_clauses_v137_1(self.emb, self.trunk, stream_tokens) * valid_blk.unsqueeze(-1).to(
            dtype=self.emb.weight.dtype
        )
        a_ls, g_ls, rw_ls, pr_ls, km_ls, lm_ls = [], [], [], [], [], []
        occ_ls, bp_ls, rb_ls, zv_ls, zt_ls = [], [], [], [], []
        for layer in self.layers:
            assert isinstance(layer, IMMDualSpeedSingleKernelLayerV137_1)
            h_cur, _ = layer(h_cur, valid_blk, init_state=None, eager_reference=eager_reference)
            assert layer._last_a_t is not None and layer._last_gamma_t is not None
            assert layer._last_r_write is not None and layer._last_p_read is not None
            assert layer._last_K_mem_T is not None and layer._last_lam_T is not None
            assert layer._last_occ_T is not None and layer._last_backpressure is not None
            assert layer._last_r_bar is not None
            assert layer._last_z_vip is not None and layer._last_z_turn is not None
            a_ls.append(layer._last_a_t)
            g_ls.append(layer._last_gamma_t)
            rw_ls.append(layer._last_r_write)
            pr_ls.append(layer._last_p_read)
            km_ls.append(layer._last_K_mem_T)
            lm_ls.append(layer._last_lam_T)
            occ_ls.append(layer._last_occ_T)
            bp_ls.append(layer._last_backpressure)
            rb_ls.append(layer._last_r_bar)
            zv_ls.append(layer._last_z_vip)
            zt_ls.append(layer._last_z_turn)
        a_layers = torch.stack(a_ls, dim=0)
        return {
            "a_by_layer": a_layers,
            "a_heads": a_layers.mean(dim=0),
            "a_mean": a_layers.mean(dim=(0, 2)),
            "gamma_by_layer": torch.stack(g_ls, dim=0),
            "r_write_by_layer": torch.stack(rw_ls, dim=0),
            "p_read_by_layer": torch.stack(pr_ls, dim=0),
            "K_mem_T_by_layer": torch.stack(km_ls, dim=0),
            "lam_T_by_layer": torch.stack(lm_ls, dim=0),
            "occ_T_by_layer": torch.stack(occ_ls, dim=0),
            "backpressure_by_layer": torch.stack(bp_ls, dim=0),
            "r_bar_by_layer": torch.stack(rb_ls, dim=0),
            "z_vip_by_layer": torch.stack(zv_ls, dim=0),
            "z_turn_by_layer": torch.stack(zt_ls, dim=0),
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
        h_cur = _encode_clauses_v137_1(self.emb, self.trunk, stream_tokens)
        if reset_flag is not None:
            h_cur = h_cur + self.reset_proj(reset_flag.to(dtype=h_cur.dtype).unsqueeze(-1))
        h_cur = h_cur * valid_blk.unsqueeze(-1).to(dtype=h_cur.dtype)

        a_tot = h_cur.new_zeros(())
        for layer in self.layers:
            assert isinstance(layer, IMMDualSpeedSingleKernelLayerV137_1)
            h_cur, _ = layer(
                h_cur,
                valid_blk,
                init_state=None,
                eager_reference=eager_reference,
                ckpt_stride=ckpt_stride,
            )
            a_tot = a_tot + layer._last_a_mean

        layer0 = self.layers[0]
        last_layer = self.layers[-1]
        assert isinstance(layer0, IMMDualSpeedSingleKernelLayerV137_1)
        assert isinstance(last_layer, IMMDualSpeedSingleKernelLayerV137_1)
        assert layer0._last_v_seq is not None and layer0._last_u_seq is not None
        assert last_layer._last_a_t is not None
        self._last_v_seq = layer0._last_v_seq[:, 0]
        self._last_u_seq = layer0._last_u_seq[:, 0]
        self._last_a_t = last_layer._last_a_t[:, 0].unsqueeze(-1)
        self._last_a_mean = a_tot / float(self.l_cab)
        self._last_lam_T = last_layer._last_lam_T
        lg_h = self.readout(self.ln_out(h_cur))
        assert last_layer._last_v_hat_seq is not None
        assert last_layer._last_v_kv_seq is not None
        assert last_layer._last_lam_diag_read_seq is not None
        vh = last_layer._last_v_hat_seq[:, 0]
        vk = last_layer.rms_kv_out(last_layer._last_v_kv_seq)[:, 0]
        lg_dir = self.obs_readout(vh) + torch.sigmoid(self.kv_mix(vh)) * self.kv_ro(vk)
        lam_d = last_layer._last_lam_diag_read_seq[:, 0]
        l_var = (1.0 / (lam_d + 0.02)).mean(dim=-1, keepdim=True)
        z_bar = lg_dir.mean(dim=-1, keepdim=True)
        lg_p = z_bar + (lg_dir - z_bar) / torch.sqrt(1.0 + (math.pi / 8.0) * l_var)
        return lg_p + 0.90 * lg_h

    def forward(
        self,
        stream_tokens: torch.Tensor,
        reset_flag: torch.Tensor | None = None,
        eager_reference: bool = False,
        ckpt_stride: int | None = None,
        soft_routing: bool = False,
    ) -> torch.Tensor:
        return self.forward_stream(
            stream_tokens,
            reset_flag=reset_flag,
            eager_reference=eager_reference,
            ckpt_stride=ckpt_stride,
            soft_routing=soft_routing,
        )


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
    "kv_wz_read.",
    "kv_w_vip.",
    "kv_w_turn.",
    "theta_rho",
    "kappa_ptr",
    "kv_w_gamma.",
    "kv_w_u.",
    "W_kv2lie",
    "theta_C",
    "theta_kappa",
    "theta_vip",
    "eta_vip",
    "b_bar",
    "b_open",
    "rms_lie_out.",
    "rms_kv_out.",
    "rms_state.",
    "rms_act.",
    "ln_lie_out.",
    "ln_kv_out.",
    "ln_state.",
    "ln_act.",
)


def build_mup_optimizer_v137_1(
    model: nn.Module,
    lr_base: float,
    weight_decay: float = 0.01,
    a_shared_power: float = 1.0,
) -> torch.optim.AdamW:
    """Build Exact C3 muP AdamW: lr_base/m_d on w_a_shared, w_a_head, and [d_model, O(H_cab)]/d_model matrices; b_open/emb/norms/32D at lr_base."""
    del a_shared_power
    d_model = int(getattr(model, "d_model", 64))
    m_d = float(d_model) / 64.0
    lr_matrix = float(lr_base) / m_d

    groups: dict[tuple[float, float], list[nn.Parameter]] = {}

    def _add(lr_v: float, wd_v: float, p: nn.Parameter) -> None:
        key = (float(lr_v), float(wd_v))
        if key not in groups:
            groups[key] = []
        groups[key].append(p)

    no_decay_tokens = (
        "bias", "ln", "rms", "theta_q", "gamma_attn",
        "b_open", "b_bar", "eta_vip", "theta_C", "theta_kappa", "theta_vip", "theta_rho", "kappa_ptr",
    )
    gate_c3_tokens = ("w_a_shared", "w_a_head")
    for pname, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_no_decay = any(tok in pname for tok in no_decay_tokens)
        wd_v = 0.0 if is_no_decay else float(weight_decay)

        if any(tok in pname for tok in gate_c3_tokens):
            _add(lr_matrix, wd_v, p)
        elif "b_open" in pname:
            _add(float(lr_base), 0.0, p)
        elif pname == "emb.weight" or pname.endswith(".emb.weight"):
            _add(float(lr_base), wd_v, p)
        elif p.dim() == 2 and (p.shape[0] == d_model or p.shape[1] == d_model) and (
            "out_proj_lie" not in pname and "out_proj_kv" not in pname and not (pname.endswith(".ff2.weight") and "layers." in pname)
        ) and not (pname.startswith("readout.") and d_model <= 64):
            _add(lr_matrix, wd_v, p)
        elif any(sub in pname for sub in _CABINET_32D_SUBSTRINGS):
            _add(float(lr_base), wd_v, p)
        elif pname.startswith("readout.") and d_model <= 64:
            _add(float(lr_base), wd_v, p)
        elif p.dim() >= 2 and ("out_proj_lie" in pname or "out_proj_kv" in pname):
            fan_in = float(p.shape[1])
            scale_lr = (64.0 / fan_in) if d_model > 64 else 1.0
            _add(float(lr_base) * scale_lr, wd_v, p)
        elif p.dim() >= 2 and pname.endswith(".ff2.weight") and "layers." in pname:
            fan_in = float(p.shape[1])
            scale_lr = (192.0 / fan_in) if d_model > 64 else 1.0
            _add(float(lr_base) * scale_lr, wd_v, p)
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


def assert_model_parity_v137_1(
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


def check_ast_zero_scaffold_v137_1_models() -> dict[str, Any]:
    """AST-scan models_1_37_1.py for zero-scaffold compliance (clamp/min/max/round/floor/masked_fill/logdet/slogdet/detach/if-scaffolds)."""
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
    forbidden_calls = {"min", "max", "round", "floor", "ceil", "trunc"}
    task_branch_tokens = ("core", "babilong", "statebench", "is_core", "is_bb")

    violations: list[str] = []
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


def build_v137_1_model(
    arm_name: str,
    tier_name: str,
    gates: dict[str, Any],
    device: torch.device | str = "cpu",
    task: str = "both",
    block_size_override: int | None = None,
    enforce_band: bool = True,
    l_cab_override: int | None = None,
    ff_trunk_override: int | None = None,
    ff_cab_override: int | None = None,
    use_fused_preproj_and_4bank: bool = True,
) -> nn.Module:
    """Instantiate a Stage 1.37.1 neural model for (arm_name, tier_name) and enforce parity."""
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
    temp_r = float(gates.get("temp_r", 4.0))
    theta_q_init = float(gates.get("theta_q_init", 3.0))
    z_patron_offset = float(gates.get("z_patron_offset", 0.0))
    g_wa_init = float(gates.get("g_wa_init", 0.95))
    rho_ptr_init = float(gates.get("rho_ptr_init", 0.92))
    kappa_ptr_init = float(gates.get("kappa_ptr_init", 1.25))
    gamma_rot_bias_init = float(gates.get("gamma_rot_bias_init", 0.10))
    p_l0_bypass_drop = float(gates.get("p_l0_bypass_drop", 0.0))

    is_single_tier = tier_name == "Core_88k"
    if is_single_tier:
        is_v137_1_single = arm_name in ("IMM-DualSpeed-Core", "IMM-Standard-Core", "IMM-DualSpeed", "IMM-Standard")
        if is_v137_1_single:
            core_vocab = int(gates.get("core_vocab_size", STRESS_VOCAB_SIZE))
            l_cab_c = int(tcfg.get("L_cab", gates.get("L_cab_core", 2)) if l_cab_override is None else l_cab_override)
            ff_trunk = int(tcfg["ff_trunk"] if ff_trunk_override is None else ff_trunk_override)
            ff_cab = int(tcfg["ff_cab"] if ff_cab_override is None else ff_cab_override)
            mod: nn.Module = IMMCoreV137_1Model(
                vocab_size=core_vocab,
                d_model=int(tcfg["d_model"]),
                h_cab=int(tcfg["H_cab"]),
                l_cab=l_cab_c,
                ff_trunk=ff_trunk,
                ff_cab=ff_cab,
                variant=arm_name,
                l1_out_proj_scale=1.0,
                k_stages=k_stages,
                k_cab=k_cab,
                d_key=d_key,
                d_val=d_val,
                theta_q_init=theta_q_init,
                z_patron_offset=z_patron_offset,
                g_wa_init=g_wa_init,
                rho_ptr_init=rho_ptr_init,
                kappa_ptr_init=kappa_ptr_init,
                gamma_rot_bias_init=gamma_rot_bias_init,
                gamma_prior=gamma_prior,
                lambda_eq=lambda_eq,
                damping=damping,
                temp_r=temp_r,
                ckpt_stride=ckpt_stride,
                p_l0_bypass_drop=p_l0_bypass_drop,
                gates=gates,
                use_fused_preproj_and_4bank=use_fused_preproj_and_4bank,
            )
        else:
            from imm_v1_37_1_scaling.baselines_1_37_1 import build_core_baseline_v137_1

            mod = build_core_baseline_v137_1(arm_name, gates)
    else:
        from imm_v1_37_1_scaling.baselines_1_37_1 import (
            CausalTFRoPEFairV137_1,
            GatedDeltaNetFairV137_1,
            IMMControlV123,
        )

        vocab_size = int(gates.get("vocab_size", VOCAB_SIZE))
        is_v137_1_multi = arm_name in ("IMM-DualSpeed", "IMM-Standard")
        if is_v137_1_multi:
            l_cab_u = int(tcfg.get("L_cab", gates.get("L_cab", 2)) if l_cab_override is None else l_cab_override)
            ff_cab_u = int(tcfg["ff_cab"] if ff_cab_override is None else ff_cab_override)
            mod = IMMDualSpeedV137_1Model(
                d_model=int(tcfg["d_model"]),
                h_cab=int(tcfg["H_cab"]),
                l_cab=l_cab_u,
                ff_stem=int(tcfg["ff_stem"]),
                ff_cab=ff_cab_u,
                variant=arm_name,
                vocab_size=vocab_size,
                block_size=block_size,
                k_stages=k_stages,
                k_cab=k_cab,
                d_key=d_key,
                d_val=d_val,
                theta_q_init=theta_q_init,
                z_patron_offset=z_patron_offset,
                g_wa_init=g_wa_init,
                rho_ptr_init=rho_ptr_init,
                kappa_ptr_init=kappa_ptr_init,
                gamma_rot_bias_init=gamma_rot_bias_init,
                gamma_prior=gamma_prior,
                lambda_eq=lambda_eq,
                damping=damping,
                temp_r=temp_r,
                ckpt_stride=ckpt_stride,
                p_l0_bypass_drop=p_l0_bypass_drop,
                task=task,
                gates=gates,
                use_fused_preproj_and_4bank=use_fused_preproj_and_4bank,
            )
        elif arm_name == "IMM-v123-Control":
            mod = IMMControlV123(
                d_model=int(tcfg["d_model"]),
                h_cab=int(tcfg.get("H_cab_ctrl", 1)),
                n_trunk_layers=int(tcfg.get("n_trunk_ctrl", 3)),
                ff_stem=int(tcfg["ff_stem"]),
                ff_trunk=int(tcfg.get("ff_trunk_ctrl", 360)),
                ff_head=int(tcfg.get("ff_head_ctrl", 128)),
                ff_kv=int(tcfg.get("ff_kv_ctrl", 64)),
                vocab_size=vocab_size,
                block_size=block_size,
                k_stages=k_stages,
                k_cab=k_cab,
                theta_q_init=theta_q_init,
                gamma_prior=gamma_prior,
                lambda_eq=lambda_eq,
                damping=damping,
                ckpt_stride=ckpt_stride,
                task=task,
            )
        elif arm_name == "GatedDeltaNet-Fair":
            mod = GatedDeltaNetFairV137_1(
                d_model=int(tcfg["d_model"]),
                n_head=int(tcfg["n_head"]),
                n_layers=int(tcfg["n_seq"]),
                ff_stem=int(tcfg["ff_stem"]),
                ff_dn=int(tcfg["ff_dn"]),
                vocab_size=vocab_size,
                block_size=block_size,
                ckpt_stride=ckpt_stride,
                task=task,
                use_lm_aux=bool(gates.get("use_lm_aux", False)),
            )
        elif arm_name == "CausalTF-RoPE-Fair":
            mod = CausalTFRoPEFairV137_1(
                d_model=int(tcfg["d_model"]),
                n_head=int(tcfg["n_head"]),
                n_layers=int(tcfg["n_seq"]),
                ff_stem=int(tcfg["ff_stem"]),
                ff_tf=int(tcfg["ff_tf"]),
                vocab_size=vocab_size,
                block_size=block_size,
                task=task,
                use_lm_aux=bool(gates.get("use_lm_aux", False)),
            )
        else:
            raise ValueError(f"Unknown v1.37.1 arm {arm_name!r} for tier {tier_name!r}")

    mod = mod.to(device)
    if enforce_band:
        band = tuple(int(x) for x in tcfg["band"])
        assert_model_parity_v137_1(
            mod,
            f"{tier_name}/{arm_name}",
            param_band=(band[0], band[1]),
            d_ff_floor=int(gates.get("min_d_ff", 64)),
            d_ff_kv_floor=int(gates.get("min_d_ff_kv", 32)),
        )
    return mod


__all__ = [
    "D_KEY",
    "D_STATE",
    "D_VAL",
    "HAS_V136_KERNEL",
    "HAS_V137_1_KERNEL",
    "ClauseRespectingLocalBlockStemMS",
    "HeadLayerNorm",
    "HeadLinear",
    "HeadRMSNorm",
    "IMMCoreV137_1Model",
    "IMMDualSpeedSingleKernelLayerV137_1",
    "IMMDualSpeedV137_1Model",
    "K_CAB",
    "K_STAGES",
    "LayerRoleConfig",
    "RMSNorm",
    "ShiftInvTrunkSnapV137_1",
    "assert_model_parity_v137_1",
    "build_mup_optimizer_v137_1",
    "build_v137_1_model",
    "check_ast_zero_scaffold_v137_1_models",
    "compute_o1_state_bytes_v137_1",
    "enforce_strict_fp32",
    "fast_working_role",
    "get_layer_roles_v137_1",
    "pack_spd8_upper",
    "slow_archival_role",
    "standard_archival_role",
    "unpack_spd8_upper",
]
