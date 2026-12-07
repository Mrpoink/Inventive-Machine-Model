"""Stage 1.25 Unified Lie-Homotopy Persistent Cabinet Models (Zero-Scaffold, muP, IEEE FP32)."""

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

import math
from typing import Any

import torch
from torch import nn
import torch.nn.functional as F

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

try:
    from imm_kernels.persistent_cabinet_v125_cuda import (
        D_STATE,
        K_CAB,
        K_STAGES,
        enforce_strict_fp32,
        persistent_cabinet_v125_autograd,
        reference_cabinet_v125_rollout,
    )

    HAS_V125_KERNEL = True
except ImportError:
    D_STATE = 32
    K_STAGES = 8
    K_CAB = 8
    HAS_V125_KERNEL = False

    def enforce_strict_fp32() -> None:
        """Enforce strict IEEE FP32 across CUDA matmul and cuDNN convolutions."""
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

    persistent_cabinet_v125_autograd = None  # type: ignore[assignment]

    def reference_cabinet_v125_rollout(
        v_cand: torch.Tensor,
        b_shift: torch.Tensor,
        u_rot: torch.Tensor,
        psi_mix: torch.Tensor,
        beta: torch.Tensor,
        r_route: torch.Tensor,
        alpha_erase: torch.Tensor,
        q_read: torch.Tensor,
        valid_blk: torch.Tensor,
        phi_gen: torch.Tensor,
        theta_q: torch.Tensor,
        init_state: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
        gamma_prior: float = 0.3,
        lambda_eq: float = 0.30,
        damping: float = 0.02,
        ckpt_stride: int = 16,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        """CPU reference matching v1.25 Lie-homotopy kernel API until persistent_cabinet_v125_cuda lands."""
        del ckpt_stride
        b, h, t_len, d = v_cand.shape
        k_cab = r_route.shape[-1]
        k_st = alpha_erase.shape[-1]
        dev, dt = v_cand.device, v_cand.dtype
        eye_k = torch.eye(k_st, device=dev, dtype=dt).view(1, 1, 1, k_st, k_st)
        if init_state is None:
            mu_slots = torch.zeros(b, h, k_cab, k_st, device=dev, dtype=dt)
            lam_slots = eye_k.expand(b, h, k_cab, k_st, k_st).clone() * float(gamma_prior)
            v_slots = torch.zeros(b, h, k_cab, d, device=dev, dtype=dt)
        else:
            mu_slots, lam_slots, v_slots = init_state[0].clone(), init_state[1].clone(), init_state[2].clone()

        tq_s = torch.sigmoid(theta_q).view(1, h, 1, k_st)
        # Contract phi_gen [H, 4, 16, 8] with u_rot [B, H, T, 4, 16] and psi_mix [B, H, T, 8]
        # Stage modulation: [B, H, T, 8]
        rot_stage = torch.einsum("bhtmp,hmps->bhts", u_rot, phi_gen) + psi_mix
        rot_angles = torch.einsum("bhts,hmps->bhtmp", rot_stage, phi_gen) * 0.05 + u_rot
        # Sum across 4 generator roots -> 16 planar rotation angles [B, H, T, 16]
        theta_pairs = rot_angles.sum(dim=3) * 0.25

        v_outs, v_preds, mu_outs, lam_outs = [], [], [], []
        for t in range(t_len):
            vt = valid_blk[:, t].view(b, 1, 1).to(dtype=dt)
            g_t = (beta[:, :, t].unsqueeze(-1) * r_route[:, :, t]) * vt  # [B, H, K_cab]
            qr = q_read[:, :, t]
            ae = alpha_erase[:, :, t] * tq_s.squeeze(2)  # [B, H, K_st]

            # Apply planar SO(2)^16 rotation to current v_slots
            ang_t = theta_pairs[:, :, t].unsqueeze(2)  # [B, H, 1, 16]
            c_t = torch.cos(ang_t)
            s_t = torch.sin(ang_t)
            v_even = v_slots[..., 0::2]
            v_odd = v_slots[..., 1::2]
            v_rot_e = v_even * c_t - v_odd * s_t
            v_rot_o = v_even * s_t + v_odd * c_t
            v_rot = torch.stack([v_rot_e, v_rot_o], dim=-1).reshape(b, h, k_cab, d)

            v_pred_t = torch.einsum("bhkd,bhk->bhd", v_rot, qr) + b_shift[:, :, t] * 0.25
            v_target = v_cand[:, :, t].unsqueeze(2) + b_shift[:, :, t].unsqueeze(2) * 0.25
            v_slots_new = v_slots + g_t.unsqueeze(-1) * (v_rot + v_target - v_slots) * 0.5

            mu_drive = torch.tanh(rot_stage[:, :, t] * 0.25) * tq_s.squeeze(2)  # [B, H, K_st]
            decay_mu = 1.0 - g_t.unsqueeze(-1) * ae.unsqueeze(2)
            mu_slots_new = decay_mu * mu_slots + g_t.unsqueeze(-1) * mu_drive.unsqueeze(2)

            # Congruent SPD precision update preserving No-Op when g_t == 0
            g_mat = g_t.unsqueeze(-1).unsqueeze(-1)
            d_vec = torch.sqrt(torch.abs(1.0 - g_t.unsqueeze(-1) * ae.unsqueeze(2)) + 1e-6)
            lam_cong = lam_slots * (d_vec.unsqueeze(-1) * d_vec.unsqueeze(-2))
            lam_target = float(lambda_eq) * eye_k + torch.diag_embed(
                float(damping) + g_t.unsqueeze(-1) * (1.0 - ae.unsqueeze(2))
            )
            lam_slots_new = (1.0 - g_mat * 0.25) * lam_cong + (g_mat * 0.25) * lam_target

            vb_4 = valid_blk[:, t].view(b, 1, 1, 1)
            vb_5 = valid_blk[:, t].view(b, 1, 1, 1, 1)
            v_slots = torch.where(vb_4, v_slots_new, v_slots)
            mu_slots = torch.where(vb_4, mu_slots_new, mu_slots)
            lam_slots = torch.where(vb_5, lam_slots_new, lam_slots)

            v_out_t = torch.einsum("bhkd,bhk->bhd", v_slots, qr)
            mu_out_t = torch.einsum("bhks,bhk->bhs", mu_slots, qr)
            lam_diag_t = torch.einsum("bhks,bhk->bhs", torch.diagonal(lam_slots, dim1=-2, dim2=-1), qr)
            v_outs.append(v_out_t)
            v_preds.append(v_pred_t)
            mu_outs.append(mu_out_t)
            lam_outs.append(lam_diag_t)
        return (
            torch.stack(v_outs, dim=2),
            torch.stack(v_preds, dim=2),
            torch.stack(mu_outs, dim=2),
            torch.stack(lam_outs, dim=2),
            mu_slots,
            lam_slots,
            v_slots,
        )


from imm_v1_11_1_stress.models import N_OPS, N_STATES, _init_weights
from imm_v1_11_1_stress.stats_utils import active_non_emb_params
from imm_v1_11_1_stress.worlds_stress import PAD as STRESS_PAD, VOCAB_SIZE as STRESS_VOCAB_SIZE
from imm_v1_19_ext.datasets_1_19 import PAD_ID, ROOMS, VOCAB_SIZE

enforce_strict_fp32()


def compute_o1_state_bytes_v125(h_cab: int, l_cab: int = 2) -> int:
    """Exact per-stream O(1) recurrent state bytes for L_cab x H_cab v1.25 Lie-homotopy cabinets."""
    per_head_floats = K_CAB * K_STAGES + K_CAB * K_STAGES * K_STAGES + K_CAB * D_STATE
    return int(int(l_cab) * int(h_cab) * 4 * per_head_floats)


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
    """Multi-scale causal local block stem (k=3 d=1 + k=3 d=2) supporting block_size in {8, 16, 32}."""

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


class ShiftInvTrunkCoreV125(nn.Module):
    """Position-free shift-invariant depthwise clause encoder for Core_88k (AST-clean)."""

    def __init__(self, d_model: int = 64, ff_dim: int = 64) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.ln1 = nn.LayerNorm(self.d_model)
        self.dw_conv = nn.Conv1d(
            self.d_model, self.d_model, kernel_size=3, padding=0, groups=self.d_model, bias=True
        )
        self.ln2 = nn.LayerNorm(self.d_model)
        self.ff1 = nn.Linear(self.d_model, int(ff_dim), bias=False)
        self.ff2 = nn.Linear(int(ff_dim), self.d_model, bias=False)
        self.ln_pool = nn.LayerNorm(self.d_model)
        self.pool_attn = nn.Linear(self.d_model, 1, bias=True)

    def forward(self, hidden: torch.Tensor, is_pad: torch.Tensor) -> torch.Tensor:
        x = self.ln1(hidden)
        c_out = self.dw_conv(F.pad(x.transpose(1, 2), (2, 0))).transpose(1, 2)
        hidden = hidden + c_out
        hidden = hidden + self.ff2(F.gelu(self.ff1(self.ln2(hidden))))
        hidden = torch.where(is_pad.unsqueeze(-1), hidden.new_zeros(()), hidden)
        scores_raw = self.pool_attn(self.ln_pool(hidden)).squeeze(-1)
        scores = torch.where(is_pad, scores_raw.new_full((), -1e9), scores_raw)
        w = torch.where(is_pad, scores_raw.new_zeros(()), torch.softmax(scores, dim=-1))
        return (hidden * w.unsqueeze(-1)).sum(dim=1)


def _encode_clauses_core(emb: nn.Embedding, trunk: ShiftInvTrunkCoreV125, stream_tokens: torch.Tensor) -> torch.Tensor:
    b, k, l = stream_tokens.shape
    d = emb.embedding_dim
    hidden = emb(stream_tokens).view(b * k, l, d)
    is_pad = (stream_tokens == STRESS_PAD).view(b * k, l)
    return trunk(hidden, is_pad).view(b, k, d)


class IMMHomotopyCabinetLayerV125(nn.Module):
    """Unified Lie-homotopy persistent cabinet layer shared identically by Core_88k and S_250k..XL_10M."""

    def __init__(
        self,
        d_model: int,
        h_cab: int,
        ff_dim: int,
        k_stages: int = K_STAGES,
        k_cab: int = K_CAB,
        theta_q_init: float = 4.0,
        b_beta_init: float = -0.70,
        b_route_init: float = -0.50,
        b_erase_init: float = -2.0,
        gamma_prior: float = 0.3,
        lambda_eq: float = 0.30,
        damping: float = 0.02,
        ckpt_stride: int = 16,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.h_cab = int(h_cab)
        self.k_stages = int(k_stages)
        self.k_cab = int(k_cab)
        self.theta_q_init = float(theta_q_init)
        self.b_beta_init = float(b_beta_init)
        self.b_route_init = float(b_route_init)
        self.b_erase_init = float(b_erase_init)
        self.gamma_prior = float(gamma_prior)
        self.lambda_eq = float(lambda_eq)
        self.damping = float(damping)
        self.ckpt_stride = int(ckpt_stride)

        self.ln_in = nn.LayerNorm(self.d_model)
        self.w_state = nn.Linear(self.d_model, self.h_cab * D_STATE, bias=False)
        self.ln_state = HeadLayerNorm(self.h_cab, D_STATE)
        self.w_act = nn.Linear(self.d_model, self.h_cab * D_STATE, bias=False)
        self.ln_act = HeadLayerNorm(self.h_cab, D_STATE)

        # Lie-homotopy generators & projections
        self.w_shift = HeadLinear(self.h_cab, D_STATE, D_STATE, bias=True)
        self.w_rot = HeadLinear(self.h_cab, D_STATE, 4 * 16, bias=True)
        self.w_psi_mix = HeadLinear(self.h_cab, D_STATE, self.k_stages, bias=True)
        self.phi_gen = nn.Parameter(torch.empty(self.h_cab, 4, 16, self.k_stages))
        self.theta_q = nn.Parameter(torch.full((self.h_cab, self.k_stages), self.theta_q_init))

        # Smooth cosine drawer read query
        self.drawer_keys = nn.Parameter(torch.empty(self.h_cab, self.k_cab, D_STATE))
        self.log_temp = nn.Parameter(torch.zeros(self.h_cab))
        self.w_read = HeadLinear(self.h_cab, D_STATE, D_STATE, bias=True)

        # Independent (0, 1) algebraic gates (muP-scaled 1/sqrt(d_model))
        self.w_beta_shared = nn.Parameter(torch.empty(self.d_model, 1))
        self.w_beta_head = nn.Parameter(torch.zeros(self.h_cab, D_STATE))
        self.b_beta = nn.Parameter(torch.full((1,), self.b_beta_init))

        self.w_route_shared = nn.Parameter(torch.empty(self.d_model, self.k_cab))
        self.w_route_head = nn.Parameter(torch.zeros(self.h_cab, self.k_cab, D_STATE))
        self.b_route = nn.Parameter(torch.full((self.k_cab,), self.b_route_init))

        self.w_erase_shared = nn.Parameter(torch.empty(self.d_model, self.k_stages))
        self.w_erase_head = nn.Parameter(torch.zeros(self.h_cab, self.k_stages, D_STATE))
        self.b_erase = nn.Parameter(torch.full((self.k_stages,), self.b_erase_init))

        # 80*H output highway: cat([v_out, v_pred_out, mu_out, log1p(F.relu(lam_diag_out))]) -> out_proj + GELU FFN
        self.out_proj = nn.Linear((2 * D_STATE + 2 * self.k_stages) * self.h_cab, self.d_model, bias=False)
        self.ln_ff = nn.LayerNorm(self.d_model)
        self.ff1 = nn.Linear(self.d_model, int(ff_dim), bias=False)
        self.ff2 = nn.Linear(int(ff_dim), self.d_model, bias=False)

        self._last_aux_mse: torch.Tensor = torch.zeros(())
        self._last_beta: torch.Tensor | None = None
        self._last_beta_preact: torch.Tensor | None = None
        self._last_beta_mean: torch.Tensor = torch.zeros(())
        self._last_r_route: torch.Tensor | None = None
        self._last_g_eff: torch.Tensor | None = None
        self._last_alpha_erase: torch.Tensor | None = None
        self._last_q_read: torch.Tensor | None = None
        self._last_lam_slots: torch.Tensor | None = None
        self._last_v_seq: torch.Tensor | None = None
        self._last_u_seq: torch.Tensor | None = None
        self._last_v_out: torch.Tensor | None = None

    def post_init_layer(self) -> None:
        with torch.no_grad():
            for name, param in self.named_parameters():
                if (
                    name.endswith(".weight")
                    and param.dim() >= 2
                    and "ln" not in name
                    and "w_beta" not in name
                    and "w_route" not in name
                    and "w_erase" not in name
                    and "w_rot" not in name
                    and "drawer_keys" not in name
                    and "phi_gen" not in name
                ):
                    if param.dim() == 2:
                        nn.init.xavier_uniform_(param)
                    elif param.dim() == 3:
                        for h_i in range(param.shape[0]):
                            nn.init.xavier_uniform_(param[h_i])
            for h_i in range(self.h_cab):
                nn.init.orthogonal_(self.drawer_keys[h_i])
            self.log_temp.zero_()
            nn.init.normal_(self.w_rot.weight, mean=0.0, std=0.02)
            nn.init.normal_(self.phi_gen, mean=0.0, std=0.05)
            self.theta_q.fill_(self.theta_q_init)
            nn.init.normal_(self.w_beta_shared, mean=0.0, std=1.0)
            self.w_beta_head.zero_()
            self.b_beta.fill_(self.b_beta_init)
            nn.init.normal_(self.w_route_shared, mean=0.0, std=1.0)
            self.w_route_head.zero_()
            self.b_route.fill_(self.b_route_init)
            nn.init.normal_(self.w_erase_shared, mean=0.0, std=1.0)
            self.w_erase_head.zero_()
            self.b_erase.fill_(self.b_erase_init)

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

    def compute_gates(
        self, u_seq: torch.Tensor, h_blk: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute independent muP-scaled algebraic gates (beta, r_route, alpha_erase, q_read)."""
        h_norm = F.layer_norm(h_blk, (self.d_model,), None, None, 1e-5)
        u_norm = F.layer_norm(u_seq.transpose(1, 2), (self.h_cab, D_STATE), None, None, 1e-5).transpose(1, 2)
        inv_sqrt_d = 1.0 / math.sqrt(float(self.d_model))
        inv_sqrt_s = 1.0 / math.sqrt(float(D_STATE))

        # 1. Write-hazard gate beta = s(u_beta)^2 with b_beta = -0.70
        z_beta_s = (h_norm @ self.w_beta_shared) * inv_sqrt_d
        z_beta_h = torch.einsum("bhtd,hd->bht", u_norm, self.w_beta_head) * inv_sqrt_s
        u_beta = z_beta_s.transpose(1, 2) + z_beta_h - self.b_beta.view(1, 1, 1)
        s_beta = _alg_gate(u_beta)
        beta = s_beta * s_beta
        self._last_beta_preact = u_beta

        # 2. Independent slot route gate r_route = s(u_route)^2 with b_route = -0.50
        z_route_s = (h_norm @ self.w_route_shared) * inv_sqrt_d  # [B, T, K_cab]
        z_route_h = torch.einsum("bhtd,hkd->bhtk", u_norm, self.w_route_head) * inv_sqrt_s
        u_route = z_route_s.unsqueeze(1) + z_route_h + self.b_route.view(1, 1, 1, self.k_cab)
        s_route = _alg_gate(u_route)
        r_route = s_route * s_route

        # 3. Independent stage erase gate alpha_erase = s(u_erase) with b_erase = -2.0
        z_erase_s = (h_norm @ self.w_erase_shared) * inv_sqrt_d  # [B, T, K_stages]
        z_erase_h = torch.einsum("bhtd,hsd->bhts", u_norm, self.w_erase_head) * inv_sqrt_s
        u_erase = z_erase_s.unsqueeze(1) + z_erase_h + self.b_erase.view(1, 1, 1, self.k_stages)
        alpha_erase = _alg_gate(u_erase)

        # 4. Smooth cosine read query q_read over drawer_keys
        k_norm = F.normalize(self.drawer_keys, p=2, dim=-1, eps=1e-6)
        q_r = F.normalize(self.w_read(u_seq), p=2, dim=-1, eps=1e-6)
        temp = (1.0 + F.softplus(self.log_temp)).view(1, self.h_cab, 1, 1)
        q_read = torch.softmax(torch.einsum("bhtd,hkd->bhtk", q_r, k_norm) * temp, dim=-1)
        return beta, r_route, alpha_erase, q_read

    def forward(
        self,
        h_blk: torch.Tensor,
        valid_blk: torch.Tensor,
        init_state: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
        eager_reference: bool = False,
        ckpt_stride: int | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        enforce_strict_fp32()
        b, t_len, _ = h_blk.shape
        stride = int(self.ckpt_stride if ckpt_stride is None else ckpt_stride)
        v_f = valid_blk.unsqueeze(-1).to(dtype=h_blk.dtype)
        v_f_4d = valid_blk.view(b, 1, t_len, 1).to(dtype=h_blk.dtype)

        v_cand, u_seq, _ = self.encode_dual(h_blk, valid_blk)
        self._last_v_seq = v_cand
        self._last_u_seq = u_seq

        b_shift = self.w_shift(u_seq) * v_f_4d
        u_rot = self.w_rot(u_seq).view(b, self.h_cab, t_len, 4, 16)
        psi_mix = self.w_psi_mix(u_seq)
        beta, r_route, alpha_erase, q_read = self.compute_gates(u_seq, h_blk)

        self._last_beta = beta
        self._last_r_route = r_route
        self._last_g_eff = beta.unsqueeze(-1) * r_route
        self._last_alpha_erase = alpha_erase
        self._last_q_read = q_read
        if bool(valid_blk.any()):
            beta_mean = beta.transpose(1, 2)[valid_blk].mean()
        else:
            beta_mean = h_blk.new_zeros(())
        self._last_beta_mean = beta_mean

        if (not eager_reference) and v_cand.is_cuda:
            if persistent_cabinet_v125_autograd is None:
                raise RuntimeError("imm_kernels.persistent_cabinet_v125_cuda unavailable on CUDA")
            out_cab = persistent_cabinet_v125_autograd(
                v_cand,
                b_shift,
                u_rot,
                psi_mix,
                beta,
                r_route,
                alpha_erase,
                q_read,
                valid_blk,
                self.phi_gen,
                self.theta_q,
                init_state=init_state,
                gamma_prior=self.gamma_prior,
                lambda_eq=self.lambda_eq,
                damping=self.damping,
                ckpt_stride=stride,
            )
        else:
            out_cab = reference_cabinet_v125_rollout(
                v_cand,
                b_shift,
                u_rot,
                psi_mix,
                beta,
                r_route,
                alpha_erase,
                q_read,
                valid_blk,
                self.phi_gen,
                self.theta_q,
                init_state=init_state,
                gamma_prior=self.gamma_prior,
                lambda_eq=self.lambda_eq,
                damping=self.damping,
                ckpt_stride=stride,
            )

        v_out, v_pred_out, mu_out, lam_diag_out, mu_slots_T, lam_slots_T, v_slots_T = out_cab
        self._last_v_out = v_out
        self._last_lam_slots = lam_slots_T

        if t_len > 1:
            valid_trans = valid_blk[:, :-1] & valid_blk[:, 1:]
            if bool(valid_trans.any()):
                self._last_aux_mse = F.mse_loss(
                    v_pred_out.transpose(1, 2)[:, :-1][valid_trans],
                    v_cand.transpose(1, 2)[:, 1:][valid_trans],
                )
            else:
                self._last_aux_mse = h_blk.new_zeros(())
        else:
            self._last_aux_mse = h_blk.new_zeros(())

        cat_feat = torch.cat([v_out, v_pred_out, mu_out, torch.log1p(F.relu(lam_diag_out))], dim=-1)
        cab_flat = cat_feat.transpose(1, 2).reshape(b, t_len, (2 * D_STATE + 2 * self.k_stages) * self.h_cab)
        h_mid = h_blk + self.out_proj(cab_flat) * v_f
        h_out = h_mid + self.ff2(F.gelu(self.ff1(self.ln_ff(h_mid)))) * v_f
        return h_out, (mu_slots_T, lam_slots_T, v_slots_T)


class IMMUnifiedV125Model(nn.Module):
    """IMM-v125: L_cab stacked Lie-homotopy persistent cabinets (S_250k..XL_10M)."""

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
        theta_q_init: float = 4.0,
        b_beta_init: float = -0.70,
        b_route_init: float = -0.50,
        b_erase_init: float = -2.0,
        gamma_prior: float = 0.3,
        lambda_eq: float = 0.30,
        damping: float = 0.02,
        ckpt_stride: int = 16,
        task: str = "both",
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.h_cab = int(h_cab)
        self.l_cab = int(l_cab)
        self.k_stages = int(k_stages)
        self.k_cab = int(k_cab)
        self.block_size = int(block_size)
        self.task = str(task)

        self.emb = nn.Embedding(int(vocab_size), self.d_model, padding_idx=PAD_ID)
        self.stem = ClauseRespectingLocalBlockStemMS(self.d_model, ff_stem=ff_stem, block_size=self.block_size)
        self.layers = nn.ModuleList(
            [
                IMMHomotopyCabinetLayerV125(
                    d_model=self.d_model,
                    h_cab=self.h_cab,
                    ff_dim=int(ff_cab),
                    k_stages=self.k_stages,
                    k_cab=self.k_cab,
                    theta_q_init=theta_q_init,
                    b_beta_init=b_beta_init,
                    b_route_init=b_route_init,
                    b_erase_init=b_erase_init,
                    gamma_prior=gamma_prior,
                    lambda_eq=lambda_eq,
                    damping=damping,
                    ckpt_stride=ckpt_stride,
                )
                for _ in range(self.l_cab)
            ]
        )
        self.ln_out = nn.LayerNorm(self.d_model)
        if self.task in ("statebench", "both"):
            self.sb_score_head = nn.Linear(self.d_model, 1, bias=True)
        if self.task in ("babilong", "both"):
            self.bb_head = nn.Linear(self.d_model, len(ROOMS), bias=True)

        self._last_aux_mse: torch.Tensor = torch.zeros(())
        self._last_beta: torch.Tensor | None = None
        self._last_beta_mean: torch.Tensor = torch.zeros(())
        self._last_g_eff: torch.Tensor | None = None
        self._last_lam_slots: torch.Tensor | None = None

        _init_weights(self)
        with torch.no_grad():
            if hasattr(self, "bb_head"):
                nn.init.xavier_uniform_(self.bb_head.weight)
            if hasattr(self, "sb_score_head"):
                nn.init.xavier_uniform_(self.sb_score_head.weight)
        for layer in self.layers:
            assert isinstance(layer, IMMHomotopyCabinetLayerV125)
            layer.post_init_layer()

    def encode_blocks(self, input_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if input_ids.dim() == 3:
            b, t_blk, l = input_ids.shape
            flat_ids = input_ids.reshape(b, t_blk * l)
        else:
            flat_ids = input_ids
        return self.stem(self.emb(flat_ids), flat_ids)

    @torch.no_grad()
    def extract_beta_stats(
        self, input_ids: torch.Tensor, eager_reference: bool = False
    ) -> dict[str, torch.Tensor]:
        """Diagnostic-only helper returning beta_t and effective g = beta * r_route across layers."""
        h_blk, valid_blk, _ = self.encode_blocks(input_ids)
        betas: list[torch.Tensor] = []
        routes: list[torch.Tensor] = []
        gs: list[torch.Tensor] = []
        h_cur = h_blk
        for layer in self.layers:
            assert isinstance(layer, IMMHomotopyCabinetLayerV125)
            h_cur, _ = layer(h_cur, valid_blk, init_state=None, eager_reference=eager_reference)
            assert layer._last_beta is not None and layer._last_r_route is not None and layer._last_g_eff is not None
            betas.append(layer._last_beta)
            routes.append(layer._last_r_route)
            gs.append(layer._last_g_eff)
        beta_layers = torch.stack(betas, dim=0)  # [L_cab, B, H_cab, T_blk]
        route_layers = torch.stack(routes, dim=0)  # [L_cab, B, H_cab, T_blk, K_cab]
        g_layers = torch.stack(gs, dim=0)  # [L_cab, B, H_cab, T_blk, K_cab]
        beta_heads = beta_layers.mean(dim=0)
        route_heads = route_layers.mean(dim=0)
        g_heads = g_layers.mean(dim=0)
        return {
            "beta": beta_heads.mean(dim=1),
            "beta_heads": beta_heads,
            "beta_by_layer": beta_layers,
            "r_route": route_heads.mean(dim=1),
            "r_route_heads": route_heads,
            "g_eff": g_heads.mean(dim=(1, 3)),
            "g_eff_sum": g_heads.sum(dim=-1).mean(dim=1),
            "g_eff_heads": g_heads,
            "g_eff_by_layer": g_layers,
            "valid_blk": valid_blk,
        }

    def _run_stack(
        self,
        h_blk: torch.Tensor,
        valid_blk: torch.Tensor,
        prefix_states: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] | None = None,
        eager_reference: bool = False,
        ckpt_stride: int | None = None,
    ) -> tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]], torch.Tensor, torch.Tensor]:
        next_states: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
        aux_tot = h_blk.new_zeros(())
        beta_tot = h_blk.new_zeros(())
        h_cur = h_blk
        for li, layer in enumerate(self.layers):
            assert isinstance(layer, IMMHomotopyCabinetLayerV125)
            init_st = None if prefix_states is None else prefix_states[li]
            h_cur, st_l = layer(
                h_cur, valid_blk, init_state=init_st, eager_reference=eager_reference, ckpt_stride=ckpt_stride
            )
            next_states.append(st_l)
            aux_tot = aux_tot + layer._last_aux_mse
            beta_tot = beta_tot + layer._last_beta_mean

        aux_mean = aux_tot / float(self.l_cab)
        beta_mean = beta_tot / float(self.l_cab)
        last_layer = self.layers[-1]
        assert isinstance(last_layer, IMMHomotopyCabinetLayerV125)
        self._last_aux_mse = aux_mean
        self._last_beta = last_layer._last_beta
        self._last_beta_mean = beta_mean
        self._last_g_eff = last_layer._last_g_eff
        self._last_lam_slots = last_layer._last_lam_slots
        return h_cur, next_states, aux_mean, beta_mean

    def forward_babilong(
        self,
        input_ids: torch.Tensor,
        eager_reference: bool = False,
        ckpt_stride: int | None = None,
        compute_lm_loss: bool | None = None,
    ) -> torch.Tensor:
        del compute_lm_loss
        h_blk, valid_blk, _ = self.encode_blocks(input_ids)
        h_out, _, _, _ = self._run_stack(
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
        h_out, next_states, aux_mean, beta_mean = self._run_stack(
            h_blk, valid_blk, prefix_states=None, eager_reference=eager_reference, ckpt_stride=ckpt_stride
        )
        return {
            "layer_states": next_states,
            "mu_slots": torch.stack([st[0] for st in next_states], dim=0),
            "lam_slots": torch.stack([st[1] for st in next_states], dim=0),
            "v_slots": torch.stack([st[2] for st in next_states], dim=0),
            "h_last": h_out[:, -1],
            "last_aux_mse": aux_mean,
            "last_beta_mean": beta_mean,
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

        rep_states = [tuple(_exp_t(x) for x in st) for st in prefix_state["layer_states"]]
        h_blk, valid_blk, _ = self.encode_blocks(choices_ids.reshape(b * n_ch, t_tok))
        h_out, _, aux_ch, beta_ch = self._run_stack(
            h_blk, valid_blk, prefix_states=rep_states, eager_reference=eager_reference, ckpt_stride=ckpt_stride
        )
        self._last_aux_mse = prefix_state.get("last_aux_mse", h_out.new_zeros(())) + aux_ch
        self._last_beta_mean = 0.5 * (prefix_state.get("last_beta_mean", h_out.new_zeros(())) + beta_ch)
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


class IMMCoreV125Model(nn.Module):
    """~88k Core IMM-v125 Model sharing the exact IMMHomotopyCabinetLayerV125."""

    def __init__(
        self,
        vocab_size: int = STRESS_VOCAB_SIZE,
        d_model: int = 64,
        h_cab: int = 1,
        l_cab: int = 2,
        ff_trunk: int = 152,
        ff_cab: int = 128,
        k_stages: int = K_STAGES,
        k_cab: int = K_CAB,
        theta_q_init: float = 4.0,
        b_beta_init: float = -0.70,
        b_route_init: float = -0.50,
        b_erase_init: float = -2.0,
        gamma_prior: float = 0.3,
        lambda_eq: float = 0.30,
        damping: float = 0.02,
        ckpt_stride: int = 16,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.h_cab = int(h_cab)
        self.l_cab = int(l_cab)
        self.k_stages = int(k_stages)
        self.k_cab = int(k_cab)

        self.emb = nn.Embedding(int(vocab_size), self.d_model, padding_idx=STRESS_PAD)
        self.trunk = ShiftInvTrunkCoreV125(d_model=self.d_model, ff_dim=int(ff_trunk))
        self.reset_proj = nn.Linear(1, self.d_model, bias=False)
        self.layers = nn.ModuleList(
            [
                IMMHomotopyCabinetLayerV125(
                    d_model=self.d_model,
                    h_cab=self.h_cab,
                    ff_dim=int(ff_cab),
                    k_stages=self.k_stages,
                    k_cab=self.k_cab,
                    theta_q_init=theta_q_init,
                    b_beta_init=b_beta_init,
                    b_route_init=b_route_init,
                    b_erase_init=b_erase_init,
                    gamma_prior=gamma_prior,
                    lambda_eq=lambda_eq,
                    damping=damping,
                    ckpt_stride=ckpt_stride,
                )
                for _ in range(self.l_cab)
            ]
        )
        self.ln_out = nn.LayerNorm(self.d_model)
        self.readout = nn.Linear(self.d_model, N_STATES, bias=True)
        self.obs_head = nn.Linear(D_STATE, N_STATES, bias=True)
        self.act_head = nn.Linear(D_STATE, N_OPS, bias=True)
        self.adv_state_head = nn.Linear(D_STATE, N_STATES, bias=True)
        self.adv_act_head = nn.Linear(D_STATE, N_OPS, bias=True)

        self._last_aux_mse: torch.Tensor = torch.zeros(())
        self._last_beta: torch.Tensor | None = None
        self._last_beta_mean: torch.Tensor = torch.zeros(())
        self._last_g_eff: torch.Tensor | None = None
        self._last_lam_slots: torch.Tensor | None = None
        self._last_v_seq: torch.Tensor | None = None
        self._last_u_seq: torch.Tensor | None = None

        _init_weights(self)
        with torch.no_grad():
            nn.init.xavier_uniform_(self.readout.weight)
        for layer in self.layers:
            assert isinstance(layer, IMMHomotopyCabinetLayerV125)
            layer.post_init_layer()

    @torch.no_grad()
    def extract_beta_stats(
        self, stream_tokens: torch.Tensor, eager_reference: bool = False
    ) -> dict[str, torch.Tensor]:
        """Diagnostic-only helper returning beta_t and effective g = beta * r_route across layers."""
        valid_blk = (stream_tokens != STRESS_PAD).any(dim=-1)
        h_cur = _encode_clauses_core(self.emb, self.trunk, stream_tokens) * valid_blk.unsqueeze(-1).to(
            dtype=self.emb.weight.dtype
        )
        betas: list[torch.Tensor] = []
        routes: list[torch.Tensor] = []
        gs: list[torch.Tensor] = []
        for layer in self.layers:
            assert isinstance(layer, IMMHomotopyCabinetLayerV125)
            h_cur, _ = layer(h_cur, valid_blk, init_state=None, eager_reference=eager_reference)
            assert layer._last_beta is not None and layer._last_r_route is not None and layer._last_g_eff is not None
            betas.append(layer._last_beta)
            routes.append(layer._last_r_route)
            gs.append(layer._last_g_eff)
        beta_layers = torch.stack(betas, dim=0)
        route_layers = torch.stack(routes, dim=0)
        g_layers = torch.stack(gs, dim=0)
        beta_heads = beta_layers.mean(dim=0)
        route_heads = route_layers.mean(dim=0)
        g_heads = g_layers.mean(dim=0)
        return {
            "beta": beta_heads.mean(dim=1),
            "beta_heads": beta_heads,
            "beta_by_layer": beta_layers,
            "r_route": route_heads.mean(dim=1),
            "r_route_heads": route_heads,
            "g_eff": g_heads.mean(dim=(1, 3)),
            "g_eff_sum": g_heads.sum(dim=-1).mean(dim=1),
            "g_eff_heads": g_heads,
            "g_eff_by_layer": g_layers,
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

        aux_tot = h_cur.new_zeros(())
        beta_tot = h_cur.new_zeros(())
        for layer in self.layers:
            assert isinstance(layer, IMMHomotopyCabinetLayerV125)
            h_cur, _ = layer(
                h_cur, valid_blk, init_state=None, eager_reference=eager_reference, ckpt_stride=ckpt_stride
            )
            aux_tot = aux_tot + layer._last_aux_mse
            beta_tot = beta_tot + layer._last_beta_mean

        layer0 = self.layers[0]
        last_layer = self.layers[-1]
        assert isinstance(layer0, IMMHomotopyCabinetLayerV125) and isinstance(last_layer, IMMHomotopyCabinetLayerV125)
        assert layer0._last_v_seq is not None and layer0._last_u_seq is not None
        assert last_layer._last_beta is not None
        self._last_v_seq = layer0._last_v_seq[:, 0]
        self._last_u_seq = layer0._last_u_seq[:, 0]
        self._last_aux_mse = aux_tot / float(self.l_cab)
        self._last_beta = last_layer._last_beta[:, 0].unsqueeze(-1)
        self._last_beta_mean = beta_tot / float(self.l_cab)
        self._last_g_eff = last_layer._last_g_eff
        self._last_lam_slots = last_layer._last_lam_slots
        return self.readout(self.ln_out(h_cur))


_CABINET_32D_SUBSTRINGS: tuple[str, ...] = (
    "w_shift.",
    "w_rot.",
    "w_psi_mix.",
    "phi_gen",
    "theta_q",
    "drawer_keys",
    "log_temp",
    "w_read.",
    "readout.",
    "eta_crys",
    "kv_",
)


def build_mup_optimizer_v125(
    model: nn.Module,
    lr_base: float,
    weight_decay: float = 0.01,
    beta_shared_power: float = 0.5,
) -> torch.optim.AdamW:
    """Build muP-compliant AdamW optimizer: 1/m_d for d_model matrices, lr_base for emb/norms/32D cabinets."""
    d_model = int(getattr(model, "d_model", 64))
    m_d = float(d_model) / 64.0
    lr_matrix = float(lr_base) / m_d
    lr_gate_shared = float(lr_base) / (m_d ** float(beta_shared_power))

    groups: dict[tuple[float, float], list[nn.Parameter]] = {}

    def _add(lr_v: float, wd_v: float, p: nn.Parameter) -> None:
        key = (float(lr_v), float(wd_v))
        if key not in groups:
            groups[key] = []
        groups[key].append(p)

    no_decay_tokens = ("bias", "ln", "theta_q", "gamma_attn", "eta_crys", "b_beta", "b_route", "b_erase", "log_temp")
    gate_shared_tokens = ("w_beta_shared", "w_route_shared", "w_erase_shared")
    gate_head_tokens = ("w_beta_head", "b_beta", "w_route_head", "b_route", "w_erase_head", "b_erase")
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
        elif any(sub in pname for sub in _CABINET_32D_SUBSTRINGS) and "readout" not in pname:
            _add(float(lr_base), wd_v, p)
        elif pname.startswith("readout.") and int(getattr(model, "d_model", 64)) == 64:
            _add(float(lr_base), wd_v, p)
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


def assert_model_parity_v125(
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


def build_v125_model(
    arm_name: str,
    tier_name: str,
    gates: dict[str, Any],
    device: torch.device | str = "cpu",
    task: str = "both",
    block_size_override: int | None = None,
    enforce_band: bool = True,
) -> nn.Module:
    """Instantiate a Stage 1.25 neural model for (arm_name, tier_name) and enforce parity."""
    enforce_strict_fp32()
    tcfg = gates["tiers"][tier_name]
    block_size = int(gates.get("block_size", 16) if block_size_override is None else block_size_override)
    ckpt_stride = int(gates.get("ckpt_stride", 16))
    k_stages = int(gates.get("k_stages", K_STAGES))
    k_cab = int(gates.get("k_cab", K_CAB))
    gamma_prior = float(gates.get("gamma_prior", 0.3))
    lambda_eq = float(gates.get("lambda_eq", 0.30))
    damping = float(gates.get("damping", 0.02))
    theta_q_init = float(gates.get("theta_q_init", 4.0))
    b_beta_init = float(gates.get("b_beta_init", -0.70))
    b_route_init = float(gates.get("b_route_init", -0.50))
    b_erase_init = float(gates.get("b_erase_init", -2.0))

    if tier_name == "Core_88k":
        core_vocab = int(gates.get("core_vocab_size", STRESS_VOCAB_SIZE))
        if arm_name == "IMM-v125-Core":
            l_cab_core = int(tcfg.get("L_cab", gates.get("L_cab_core", 2)))
            ff_trunk_key = "ff_trunk_l1" if (l_cab_core == 1 and "ff_trunk_l1" in tcfg) else "ff_trunk"
            ff_cab_key = "ff_cab_l1" if (l_cab_core == 1 and "ff_cab_l1" in tcfg) else "ff_cab"
            mod: nn.Module = IMMCoreV125Model(
                vocab_size=core_vocab,
                d_model=int(tcfg["d_model"]),
                h_cab=int(tcfg["H_cab"]),
                l_cab=l_cab_core,
                ff_trunk=int(tcfg[ff_trunk_key]),
                ff_cab=int(tcfg[ff_cab_key]),
                k_stages=k_stages,
                k_cab=k_cab,
                theta_q_init=theta_q_init,
                b_beta_init=b_beta_init,
                b_route_init=b_route_init,
                b_erase_init=b_erase_init,
                gamma_prior=gamma_prior,
                lambda_eq=lambda_eq,
                damping=damping,
                ckpt_stride=ckpt_stride,
            )
        else:
            from imm_v1_25_homotopy.baselines_1_25 import build_core_baseline_v125

            mod = build_core_baseline_v125(arm_name, gates)
    else:
        from imm_v1_25_homotopy.baselines_1_25 import (
            CausalTFRoPEFairV125,
            GatedDeltaNetFairV125,
            IMMControlV123,
        )

        vocab_size = int(gates.get("vocab_size", VOCAB_SIZE))
        d_model = int(tcfg["d_model"])
        n_head = int(tcfg["n_head"])
        h_cab = int(tcfg["H_cab"])
        ff_stem = int(tcfg["ff_stem"])
        use_lm = bool(gates.get("use_lm_aux", False))

        if arm_name == "IMM-v125":
            mod = IMMUnifiedV125Model(
                d_model=d_model,
                h_cab=h_cab,
                l_cab=int(tcfg.get("L_cab", gates.get("L_cab", 2))),
                ff_stem=ff_stem,
                ff_cab=int(tcfg["ff_cab"]),
                vocab_size=vocab_size,
                block_size=block_size,
                k_stages=k_stages,
                k_cab=k_cab,
                theta_q_init=theta_q_init,
                b_beta_init=b_beta_init,
                b_route_init=b_route_init,
                b_erase_init=b_erase_init,
                gamma_prior=gamma_prior,
                lambda_eq=lambda_eq,
                damping=damping,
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
            mod = GatedDeltaNetFairV125(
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
            mod = CausalTFRoPEFairV125(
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
            raise ValueError(f"Unknown 1.25 neural arm: {arm_name}")

    band = tuple(tcfg["band"]) if enforce_band else None
    assert_model_parity_v125(
        mod,
        f"{tier_name}/{arm_name}/{task}",
        band,
        int(gates.get("min_d_ff", 64)),
        int(gates.get("min_d_ff_kv", 32)),
    )
    return mod.to(device)


__all__ = [
    "D_STATE",
    "HAS_V125_KERNEL",
    "K_CAB",
    "K_STAGES",
    "ClauseRespectingLocalBlockStemMS",
    "HeadLayerNorm",
    "HeadLinear",
    "IMMCoreV125Model",
    "IMMHomotopyCabinetLayerV125",
    "IMMUnifiedV125Model",
    "ShiftInvTrunkCoreV125",
    "assert_model_parity_v125",
    "build_mup_optimizer_v125",
    "build_v125_model",
    "compute_o1_state_bytes_v125",
    "enforce_strict_fp32",
]
