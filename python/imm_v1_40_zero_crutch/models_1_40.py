"""IMM v1.40 Zero-Crutch Pure O(1)-State LM (M_1M, XL_10M, XXL_30M, H_150M).

Zero-Crutch IEEE FP32 Architecture:
- Stochastic boundary L0-reset dropout (p_l0_reset) + reset_l0_cold preserving L1 SPD8 booths
- Learned scalar birth gate g_birth(t) with MDL sparsity penalty
- Differentiable BirthHead (< 0.15% non-embedding parameters) from L1 booth readout and ln_f(h_t)
- Pure O(1)-state recurrence, strict IEEE FP32 hot path, zero AST scaffold ops.
"""

from __future__ import annotations

import math
from typing import Any

import torch
from torch import nn
import torch.nn.functional as F
import torch.utils.checkpoint as cp

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

from imm_v1_40_zero_crutch import BOS_ID, EOS_ID, PAD_ID, SEP_ID, VOCAB_SIZE_V140
from imm_v1_40_zero_crutch.triton_kernels_1_40 import (
    fused_chunk_l0_wy_delta,
    fused_linear_marginal_ce,
    fused_sqrt_spd8_cholesky_l1,
)

V140_TIERS: dict[str, dict[str, Any]] = {
    "XS_250k": {
        "target": 250_000,
        "band": [242_500, 257_500],
        "d_model": 64,
        "n_layers": 3,
        "l1_indices": [2],
        "H_rot": 2,
        "H_delta": 2,
        "d_head": 32,
        "H_L1": 2,
        "n_booths": 8,
        "d_ff": 287,
        "r_birth": 4,
        "lr_base": 0.0028,
    },
    "M_1M": {
        "target": 1_000_000,
        "band": [995_000, 1_005_000],
        "d_model": 128,
        "n_layers": 3,
        "l1_indices": [2],
        "H_rot": 2,
        "H_delta": 2,
        "d_head": 64,
        "H_L1": 4,
        "n_booths": 8,
        "d_ff": 585,
        "r_birth": 4,
        "lr_base": 0.0028,
    },
    "XL_10M": {
        "target": 10_000_000,
        "band": [9_950_000, 10_050_000],
        "d_model": 384,
        "n_layers": 8,
        "l1_indices": [2, 5, 7],
        "H_rot": 4,
        "H_delta": 4,
        "d_head": 64,
        "H_L1": 6,
        "n_booths": 8,
        "d_ff": 587,
        "r_birth": 16,
        "lr_base": 0.0028,
    },
    "XXL_30M": {
        "target": 30_000_000,
        "band": [29_850_000, 30_150_000],
        "d_model": 512,
        "n_layers": 12,
        "l1_indices": [2, 5, 8, 11],
        "H_rot": 4,
        "H_delta": 4,
        "d_head": 64,
        "H_L1": 6,
        "n_booths": 8,
        "d_ff": 1108,
        "r_birth": 32,
        "lr_base": 0.0028,
    },
    "L_65M": {
        "target": 65_000_000,
        "band": [64_675_000, 65_325_000],
        "d_model": 512,
        "n_layers": 16,
        "l1_indices": [2, 5, 7, 10, 12, 15],
        "H_rot": 4,
        "H_delta": 4,
        "d_head": 64,
        "H_L1": 4,
        "n_booths": 12,
        "d_ff": 2164,
        "r_birth": 48,
        "lr_base": 0.0028,
    },
    "H_150M": {
        "target": 150_000_000,
        "band": [149_625_000, 150_375_000],
        "d_model": 768,
        "n_layers": 20,
        "l1_indices": [2, 4, 7, 9, 12, 14, 17, 19],
        "H_rot": 6,
        "H_delta": 6,
        "d_head": 64,
        "H_L1": 6,
        "n_booths": 16,
        "d_ff": 2558,
        "r_birth": 96,
        "lr_base": 0.0028,
    },
}


def enforce_strict_fp32_v140() -> None:
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def active_non_emb_params_v140(model: nn.Module) -> dict[str, int]:
    """Count total, embedding, and active non-embedding parameters."""
    total = 0
    emb = 0
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        cnt = int(p.numel())
        total += cnt
        if name == "emb.weight" or name.endswith(".emb.weight"):
            emb += cnt
    return {"total": total, "emb": emb, "non_emb": total - emb}


class CausalConvRing6StemV140(nn.Module):
    """Pure FP32 O(1) 6-Token Multi-Scale Causal Conv Ring (k=3, d=1,2,3; ring=[B, D, 6])."""

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.ln1 = nn.LayerNorm(self.d_model)
        self.dw_conv1 = nn.Conv1d(
            self.d_model, self.d_model, kernel_size=3, dilation=1, padding=0, groups=self.d_model, bias=True
        )
        self.dw_conv2 = nn.Conv1d(
            self.d_model, self.d_model, kernel_size=3, dilation=2, padding=0, groups=self.d_model, bias=True
        )
        self.dw_conv3 = nn.Conv1d(
            self.d_model, self.d_model, kernel_size=3, dilation=3, padding=0, groups=self.d_model, bias=True
        )
        self.pw_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.pw_gate = nn.Linear(self.d_model, self.d_model, bias=True)

    def post_init_stem(self) -> None:
        inv_sqrt_d = 1.0 / math.sqrt(float(self.d_model))
        with torch.no_grad():
            nn.init.normal_(self.pw_proj.weight, mean=0.0, std=0.5 * inv_sqrt_d)
            nn.init.normal_(self.pw_gate.weight, mean=0.0, std=0.5 * inv_sqrt_d)
            self.pw_gate.bias.zero_()

    def forward_with_state(
        self,
        emb_seq: torch.Tensor,
        valid_tok: torch.Tensor,
        conv_ring_init: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        b = int(emb_seq.shape[0])
        v_f = valid_tok.unsqueeze(-1).to(dtype=emb_seq.dtype)
        hidden = emb_seq * v_f
        x_in = self.ln1(hidden) * v_f
        if conv_ring_init is None:
            x_pad = F.pad(x_in.transpose(1, 2), (6, 0))
        else:
            x_pad = torch.cat([conv_ring_init, x_in.transpose(1, 2)], dim=2)
        c1 = self.dw_conv1(x_pad[:, :, 4:]).transpose(1, 2)
        c2 = self.dw_conv2(x_pad[:, :, 2:]).transpose(1, 2)
        c3 = self.dw_conv3(x_pad).transpose(1, 2)
        gate = torch.sigmoid(self.pw_gate(x_in))
        h_out = (hidden + gate * self.pw_proj(F.gelu(c1 + c2 + c3))) * v_f
        next_ring = x_pad[:, :, -6:]
        return h_out, next_ring


class HybridL0BlockV140(nn.Module):
    """Hybrid L0 Layer: Contiguous packed GEMM -> K1 (SO(2)+WY || FastDelta) -> o_proj -> SwiGLU FFN."""

    def __init__(
        self,
        d_model: int,
        h_rot: int,
        h_delta: int,
        d_head: int,
        d_ff: int,
        n_layers_total: int = 1,
        b_alpha_min: float = 3.1,
        b_alpha_max: float = 6.6,
        b_beta_init: float = -2.2,
        rot_gamma_bias_init: float = 3.6,
        rot_beta_bias_init: float = 0.0,
        chunk_size: int = 64,
        horizon_window: int | None = None,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.h_rot = int(h_rot)
        self.h_delta = int(h_delta)
        self.d_head = int(d_head)
        self.d_ff = int(d_ff)
        self.n_layers_total = int(n_layers_total)
        self.horizon_window = int(horizon_window) if horizon_window is not None else None
        self.chunk_size = int(horizon_window) if horizon_window is not None else int(chunk_size)
        self.horizon_bias = (
            math.log(float(self.horizon_window) - 1.0) - math.log(63.0)
            if (self.horizon_window is not None and self.horizon_window > 1)
            else 0.0
        )
        self.b_alpha_min = float(b_alpha_min)
        self.b_alpha_max = float(b_alpha_max)
        self.b_beta_init = float(b_beta_init)
        self.rot_gamma_bias_init = float(rot_gamma_bias_init)
        self.rot_beta_bias_init = float(rot_beta_bias_init)
        self.gate_scale = 8.0 / math.sqrt(float(self.d_model))

        if self.h_delta <= 1:
            self.b_alpha_vec = [0.5 * (self.b_alpha_min + self.b_alpha_max)]
        else:
            self.b_alpha_vec = [
                self.b_alpha_min + (self.b_alpha_max - self.b_alpha_min) * float(i) / float(self.h_delta - 1)
                for i in range(self.h_delta)
            ]

        self.rot_dim = self.h_rot * self.d_head
        self.delta_dim = self.h_delta * self.d_head
        # Single contiguous packed projection: q_rot, k_rot, v_rot, g_rot, b_rot, q_d, k_d, v_d, a_d, b_d
        self.proj_dim = (
            3 * self.rot_dim
            + 2 * self.h_rot
            + 3 * self.delta_dim
            + 2 * self.h_delta
        )

        self.ln1 = nn.LayerNorm(self.d_model)
        self.in_proj = nn.Linear(self.d_model, self.proj_dim, bias=False)
        self.rot_k_bias = nn.Parameter(torch.zeros(self.rot_dim))
        self.gate_bias = nn.Parameter(torch.zeros(2 * self.h_rot + 2 * self.h_delta))

        self.ln_rot = nn.LayerNorm(self.rot_dim)
        self.ln_delta = nn.LayerNorm(self.delta_dim)
        self.o_proj = nn.Linear(self.rot_dim + self.delta_dim, self.d_model, bias=False)

        self.ln2 = nn.LayerNorm(self.d_model)
        self.ff1 = nn.Linear(self.d_model, 2 * self.d_ff, bias=False)
        self.ff2 = nn.Linear(self.d_ff, self.d_model, bias=False)

        n_pairs = self.d_head // 2
        theta_low = [(math.pi * (2.0 * float(j) + 1.0) / float(8 * n_pairs)) for j in range(n_pairs)]
        self.register_buffer("rot_theta", torch.tensor([list(theta_low) for _ in range(self.h_rot)], dtype=torch.float32), persistent=False)

        # Telemetry cache for N3 muP inspection
        self._last_beta_preact: torch.Tensor | None = None
        self._last_beta: torch.Tensor | None = None
        self._last_y_delta: torch.Tensor | None = None

    def post_init_l0(self) -> None:
        inv_sqrt_d = 1.0 / math.sqrt(float(self.d_model))
        inv_sqrt_out = 1.0 / math.sqrt(float(self.rot_dim + self.delta_dim))
        inv_sqrt_ff = 1.0 / math.sqrt(float(self.d_ff))
        depth_scale = 1.0 / math.sqrt(float(self.n_layers_total))

        r = self.rot_dim
        d = self.delta_dim
        hr = self.h_rot
        hd = self.h_delta
        o_qr = 0
        o_kr = o_qr + r
        o_vr = o_kr + r
        o_gr = o_vr + r
        o_br = o_gr + hr
        o_qd = o_br + hr
        o_kd = o_qd + d
        o_vd = o_kd + d
        o_ad = o_vd + d
        o_bd = o_ad + hd

        with torch.no_grad():
            nn.init.normal_(self.in_proj.weight[o_qr:o_gr], mean=0.0, std=0.5 * inv_sqrt_d)
            nn.init.normal_(self.in_proj.weight[o_gr:o_qd], mean=0.0, std=0.05)
            nn.init.normal_(self.in_proj.weight[o_qd:o_ad], mean=0.0, std=0.5 * inv_sqrt_d)
            nn.init.normal_(self.in_proj.weight[o_ad:o_bd + hd], mean=0.0, std=0.05)

            self.rot_k_bias.zero_()
            self.gate_bias[:hr].fill_(self.rot_gamma_bias_init)
            self.gate_bias[hr : 2 * hr].fill_(self.rot_beta_bias_init)
            for hi, a_bias in enumerate(self.b_alpha_vec):
                self.gate_bias[2 * hr + hi].fill_(a_bias)
            self.gate_bias[2 * hr + hd :].fill_(self.b_beta_init)

            nn.init.normal_(self.o_proj.weight, mean=0.0, std=0.5 * inv_sqrt_out * 0.75 * depth_scale)
            nn.init.normal_(self.ff1.weight, mean=0.0, std=0.5 * inv_sqrt_d)
            nn.init.normal_(self.ff2.weight, mean=0.0, std=0.5 * inv_sqrt_ff * 0.75 * depth_scale)

    def _ffn_block(self, h_mid: torch.Tensor, v_f: torch.Tensor) -> torch.Tensor:
        g_ff, u_ff = self.ff1(self.ln2(h_mid)).chunk(2, dim=-1)
        return (h_mid + self.ff2(F.silu(g_ff) * u_ff)) * v_f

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
        b, t_len, _ = hidden.shape
        dev = hidden.device
        use_amp = bool(bf16_ffn and hidden.is_cuda)
        v_f = valid_tok.unsqueeze(-1).to(dtype=torch.float32)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            x_in = self.ln1(hidden * v_f) * v_f
            packed = self.in_proj(x_in)
            r = self.rot_dim
            d = self.delta_dim
            hr = self.h_rot
            hd = self.h_delta
            q_rot_raw, k_rot_raw, v_rot_raw, g_rot_raw, b_rot_raw, q_d_raw, k_d_raw, v_d_raw, a_d_raw, b_d_raw = (
                packed.split([r, r, r, hr, hr, d, d, d, hd, hd], dim=-1)
            )
            x_norm_ratio = torch.rsqrt(x_in.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * v_f
            g_rot = g_rot_raw * x_norm_ratio * self.gate_scale + self.gate_bias[:hr] + self.horizon_bias
            b_rot = b_rot_raw * x_norm_ratio * self.gate_scale + self.gate_bias[hr : 2 * hr]
            a_d = a_d_raw * x_norm_ratio * self.gate_scale + self.gate_bias[2 * hr : 2 * hr + hd] + self.horizon_bias
            b_d = b_d_raw * x_norm_ratio * self.gate_scale + self.gate_bias[2 * hr + hd :]

            q_rot = F.normalize(q_rot_raw.view(b, t_len, hr, self.d_head), p=2, dim=-1, eps=1e-6)
            k_rot = F.normalize((k_rot_raw + self.rot_k_bias).view(b, t_len, hr, self.d_head), p=2, dim=-1, eps=1e-6)
            v_rot = v_rot_raw.view(b, t_len, hr, self.d_head)

            q_d = F.normalize(q_d_raw.view(b, t_len, hd, self.d_head), p=2, dim=-1, eps=1e-6)
            k_d = F.normalize(k_d_raw.view(b, t_len, hd, self.d_head), p=2, dim=-1, eps=1e-6)
            v_d = v_d_raw.view(b, t_len, hd, self.d_head)

        # Explicitly exit autocast around K1 so recurrent states & cumulative log-decays remain strictly FP32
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

        y_rot_flat = y_rot_4d.reshape(b, t_len, self.rot_dim)
        y_delta_flat = y_delta_4d.reshape(b, t_len, self.delta_dim)

        self._last_beta_preact = b_d.to(dtype=torch.float32)
        self._last_beta = torch.where(
            valid_tok.unsqueeze(-1), 2.0 * torch.sigmoid(b_d.to(dtype=torch.float32)), y_delta_flat.new_zeros(())
        )
        self._last_y_delta = y_delta_flat

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            fused = torch.cat([self.ln_rot(y_rot_flat), self.ln_delta(y_delta_flat)], dim=-1)
            h_mid = (hidden + self.o_proj(fused)) * v_f
            h_out = self._ffn_block(h_mid, v_f)
        return h_out.to(dtype=torch.float32), s_rot_next, s_delta_next


class SPD8CabinetL1BlockV140(nn.Module):
    """L1 Layer: Direct FP32 Square-Root Cholesky SPDd Cabinet (K2) + SwiGLU FFN."""

    def __init__(
        self,
        d_model: int,
        h_l1: int,
        n_booths: int,
        d_ff: int,
        n_layers_total: int = 1,
        prior_scale: float = 0.5,
        ckpt_stride: int = 16,
        spd_dim: int = 8,
        seq_window: int | None = None,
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
        self.seq_window = int(seq_window) if seq_window is not None else None
        self.ckpt_stride = (
            int(seq_window)
            if (seq_window is not None and int(seq_window) < int(ckpt_stride))
            else int(ckpt_stride)
        )
        self.rho_horizon_bias = (
            math.log(float(self.seq_window) - 1.0) - math.log(63.0)
            if (self.seq_window is not None and self.seq_window > 1)
            else 0.0
        )
        self.gate_scale = 8.0 / math.sqrt(float(self.d_model))

        self.v_dim = self.h_l1 * self.d_booth
        self.route_dim = self.h_l1 * self.n_booths
        # Packed input projection: v_obs (d_booth*H) + write_logits (N_B*H) + read_bias (N_B*H) + rho_logit (H)
        self.in_proj_dim = self.v_dim + 2 * self.route_dim + self.h_l1

        self.ln1 = nn.LayerNorm(self.d_model)
        self.in_proj = nn.Linear(self.d_model, self.in_proj_dim, bias=True)

        # Learnable initial booth parameters (raw_diag initialized so softplus(0.54) + 1e-5 ~ 1.0)
        self.mu_0 = nn.Parameter(torch.zeros(self.h_l1, self.n_booths, self.d_booth))
        l0_init = torch.zeros(self.h_l1, self.n_booths, self.tril_dim)
        l0_init[..., : self.d_booth] = 0.54132485
        self.L_raw_0 = nn.Parameter(l0_init)

        self.ln_ro = nn.LayerNorm(self.ro_dim)
        self.out_proj = nn.Linear(self.ro_dim, self.d_model, bias=False)

        self.ln2 = nn.LayerNorm(self.d_model)
        self.ff1 = nn.Linear(self.d_model, 2 * self.d_ff, bias=False)
        self.ff2 = nn.Linear(self.d_ff, self.d_model, bias=False)

        self._last_booth_readout: torch.Tensor | None = None
        self._last_delta_logdet: torch.Tensor | None = None
        self._last_mahal_innov: torch.Tensor | None = None
        self._last_a_mean: torch.Tensor | None = None

    def post_init_l1(self) -> None:
        inv_sqrt_d = 1.0 / math.sqrt(float(self.d_model))
        inv_sqrt_ro = 1.0 / math.sqrt(float(self.ro_dim))
        inv_sqrt_ff = 1.0 / math.sqrt(float(self.d_ff))
        depth_scale = 1.0 / math.sqrt(float(self.n_layers_total))
        with torch.no_grad():
            nn.init.normal_(self.in_proj.weight[: self.v_dim], mean=0.0, std=0.5 * inv_sqrt_d)
            nn.init.normal_(self.in_proj.weight[self.v_dim :], mean=0.0, std=0.05)
            self.in_proj.bias[: self.v_dim + 2 * self.route_dim].zero_()
            self.in_proj.bias[self.v_dim + 2 * self.route_dim :].fill_(3.0)  # rho ~ 0.953
            self.mu_0.zero_()
            self.L_raw_0.zero_()
            self.L_raw_0[..., : self.d_booth].fill_(0.54132485)
            nn.init.normal_(self.out_proj.weight, mean=0.0, std=0.5 * inv_sqrt_ro * 0.75 * depth_scale)
            nn.init.normal_(self.ff1.weight, mean=0.0, std=0.5 * inv_sqrt_d)
            nn.init.normal_(self.ff2.weight, mean=0.0, std=0.5 * inv_sqrt_ff * 0.75 * depth_scale)

    def _ffn_block(self, h_mid: torch.Tensor, v_f: torch.Tensor) -> torch.Tensor:
        g_ff, u_ff = self.ff1(self.ln2(h_mid)).chunk(2, dim=-1)
        return (h_mid + self.ff2(F.silu(g_ff) * u_ff)) * v_f

    def forward(
        self,
        hidden: torch.Tensor,
        valid_tok: torch.Tensor,
        mu_init: torch.Tensor | None = None,
        L_init: torch.Tensor | None = None,
        bf16_ffn: bool = False,
        debug_fp32: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        b, t_len, _ = hidden.shape
        dev = hidden.device
        use_amp = bool(bf16_ffn and hidden.is_cuda)
        v_f = valid_tok.unsqueeze(-1).to(dtype=torch.float32)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            x_in = self.ln1(hidden * v_f) * v_f
            packed = self.in_proj(x_in)
            v_raw, w_write_raw, p_bias_raw, rho_raw = packed.split(
                [self.v_dim, self.route_dim, self.route_dim, self.h_l1], dim=-1
            )

        # Explicitly exit autocast around K2 so SPDd Cholesky factors stay strictly FP32
        with torch.amp.autocast(dev.type, enabled=False):
            v_obs = F.normalize(
                v_raw.to(dtype=torch.float32).view(b, t_len, self.h_l1, self.d_booth), p=2, dim=-1, eps=1e-6
            )
            r_write = torch.softmax(
                w_write_raw.to(dtype=torch.float32).view(b, t_len, self.h_l1, self.n_booths), dim=-1
            )
            p_read_bias = p_bias_raw.to(dtype=torch.float32).view(b, t_len, self.h_l1, self.n_booths)
            rho_decay = 0.05 + 0.949 * torch.sigmoid(rho_raw.to(dtype=torch.float32) + self.rho_horizon_bias)

            if mu_init is None:
                mu_0_b = self.mu_0.unsqueeze(0).expand(b, -1, -1, -1).contiguous().to(dtype=torch.float32)
                L_0_b = self.L_raw_0.unsqueeze(0).expand(b, -1, -1, -1).contiguous().to(dtype=torch.float32)
                apply_sp = True
            else:
                assert L_init is not None
                mu_0_b = mu_init.to(dtype=torch.float32)
                L_0_b = L_init.to(dtype=torch.float32)
                apply_sp = False

            booth_ro, delta_ld, mahal_innov, mu_final, L_final = fused_sqrt_spd8_cholesky_l1(
                v_obs, r_write, p_read_bias, rho_decay, valid_tok,
                mu_0_b, L_0_b,
                apply_softplus_init=apply_sp,
                prior_scale=self.prior_scale,
                ckpt_stride=self.ckpt_stride,
                debug_fp32=debug_fp32,
            )
        self._last_booth_readout = booth_ro
        self._last_delta_logdet = delta_ld
        self._last_mahal_innov = mahal_innov
        with torch.no_grad():
            v_rw = valid_tok.view(b, t_len, 1).to(dtype=torch.float32)
            peak_write = r_write.amax(dim=-1)
            self._last_a_mean = (peak_write * v_rw).sum() / (
                v_rw.sum() * float(self.h_l1) + 1e-6
            )

        ro_flat = booth_ro.reshape(b, t_len, self.ro_dim)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            h_mid = (hidden + self.out_proj(self.ln_ro(ro_flat))) * v_f
            h_out = self._ffn_block(h_mid, v_f)
        return h_out.to(dtype=torch.float32), mu_final, L_final, booth_ro, delta_ld, mahal_innov


def _causal_span_accumulate(
    h_seq: torch.Tensor,
    g_bind: torch.Tensor,
    valid_tok: torch.Tensor,
    reset_mask: torch.Tensor | None = None,
    h_pool_init: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact FP32 recurrent causal span accumulator: h_pool(t) = g_bind(t)*h_pool(t-1) + (1-g_bind(t))*h_t."""
    b, t_len, d_dim = h_seq.shape
    h_f = h_seq.to(dtype=torch.float32)
    gb_f = g_bind.to(dtype=torch.float32)
    v_f = valid_tok.to(dtype=torch.float32)
    h0 = (
        h_f.new_zeros((b, d_dim))
        if h_pool_init is None
        else h_pool_init.to(device=h_f.device, dtype=torch.float32)
    )
    if t_len == 0:
        return h_f

    keep_prev = (1.0 - reset_mask.to(dtype=torch.float32)) if reset_mask is not None else torch.ones_like(gb_f)
    a_eff = torch.where(valid_tok, gb_f * keep_prev, gb_f.new_ones(()))
    b_eff = ((1.0 - gb_f) * v_f).unsqueeze(-1) * h_f

    if t_len == 1:
        return (a_eff.unsqueeze(-1) * h0.unsqueeze(1) + b_eff).contiguous()

    chunk_sz = 32
    if t_len <= chunk_sz:
        a = a_eff.unsqueeze(-1)
        b_cur = b_eff
        stride = 1
        while stride < t_len:
            a_s = a[:, stride:, :]
            b_cur = torch.cat(
                [b_cur[:, :stride, :], a_s * b_cur[:, :-stride, :] + b_cur[:, stride:, :]], dim=1
            )
            a = torch.cat([a[:, :stride, :], a_s * a[:, :-stride, :]], dim=1)
            stride *= 2
        return (a * h0.unsqueeze(1) + b_cur).contiguous()

    rem = t_len % chunk_sz
    pad = (chunk_sz - rem) % chunk_sz
    if pad > 0:
        a_pad = F.pad(a_eff, (0, pad), value=1.0)
        b_pad = F.pad(b_eff, (0, 0, 0, pad), value=0.0)
    else:
        a_pad = a_eff
        b_pad = b_eff
    n_c = int(a_pad.shape[1]) // chunk_sz
    a_blk = a_pad.view(b, n_c, chunk_sz, 1)
    b_blk = b_pad.view(b, n_c, chunk_sz, d_dim)
    stride = 1
    while stride < chunk_sz:
        a_s = a_blk[:, :, stride:, :]
        b_blk = torch.cat(
            [b_blk[:, :, :stride, :], a_s * b_blk[:, :, :-stride, :] + b_blk[:, :, stride:, :]], dim=2
        )
        a_blk = torch.cat([a_blk[:, :, :stride, :], a_s * a_blk[:, :, :-stride, :]], dim=2)
        stride *= 2
    hp = h0
    chunks: list[torch.Tensor] = []
    for ci in range(n_c):
        hc = a_blk[:, ci] * hp.unsqueeze(1) + b_blk[:, ci]
        chunks.append(hc)
        hp = hc[:, -1, :]
    out = torch.cat(chunks, dim=1)
    return out[:, :t_len, :].contiguous()


def _compute_birth_gates_and_pool(
    birth_gate_proj: nn.Linear,
    n_birth_gate_logits: int,
    delta_ld: torch.Tensor,
    mahal_innov: torch.Tensor,
    h_seq: torch.Tensor,
    valid_tok: torch.Tensor,
    *,
    reset_mask: torch.Tensor | None = None,
    h_pool_init: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute unclamped FP32 [z_bind, z_birth], sigmoids, and recurrent causal span accumulator h_pool."""
    v_f = valid_tok.to(dtype=torch.float32)
    h_f = h_seq.to(dtype=torch.float32)
    gate_in = torch.cat(
        [delta_ld.to(dtype=torch.float32), mahal_innov.to(dtype=torch.float32), h_f], dim=-1
    )
    z_all = birth_gate_proj(gate_in).float()
    if int(n_birth_gate_logits) == 1:
        z_birth = z_all.squeeze(-1)
        g_birth = torch.sigmoid(z_birth) * v_f
        z_bind = torch.zeros_like(z_birth)
        g_bind = torch.zeros_like(g_birth)
        h_pool = h_f
    else:
        z_bind = z_all[..., 0]
        z_birth = z_all[..., 1]
        g_bind = torch.sigmoid(z_bind) * v_f
        g_birth = torch.sigmoid(z_birth) * v_f
        h_pool = _causal_span_accumulate(
            h_f, g_bind, valid_tok, reset_mask=reset_mask, h_pool_init=h_pool_init
        )
    return z_bind, g_bind, z_birth, g_birth, h_pool


class BirthHeadV140(nn.Module):
    """Differentiable Zero-Crutch BirthHead (< 0.15% params): e_{V+j} = LN(W_up W_down [ro; h_pool]) * scale."""

    def __init__(
        self,
        d_model: int,
        h_l1: int,
        r_birth: int,
        spd_dim: int = 8,
        legacy_unscaled: bool = False,
        init_base_scale: float = 0.08,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.h_l1 = int(h_l1)
        self.r_birth = int(r_birth)
        self.spd_dim = int(spd_dim)
        self.legacy_unscaled = bool(legacy_unscaled)
        self.ro_dim = self.h_l1 * 2 * self.spd_dim
        self.in_dim = self.ro_dim + self.d_model
        self.w_down = nn.Linear(self.in_dim, self.r_birth, bias=False)
        self.w_up = nn.Linear(self.r_birth, self.d_model, bias=False)
        if not self.legacy_unscaled:
            self.out_ln = nn.LayerNorm(self.d_model, elementwise_affine=True)
            self.log_scale = nn.Parameter(torch.zeros((), dtype=torch.float32))
            self.register_buffer("base_scale", torch.tensor(float(init_base_scale), dtype=torch.float32))

    def post_init_birth(self, target_rms: float | None = None) -> None:
        with torch.no_grad():
            nn.init.normal_(self.w_down.weight, mean=0.0, std=1.0 / math.sqrt(float(self.in_dim)))
            nn.init.normal_(self.w_up.weight, mean=0.0, std=0.08 / math.sqrt(float(self.r_birth)))
            if not self.legacy_unscaled:
                self.out_ln.weight.fill_(1.0)
                self.out_ln.bias.zero_()
                self.log_scale.zero_()
                if target_rms is not None and float(target_rms) > 0.0:
                    self.base_scale.fill_(float(target_rms))

    def forward(self, booth_readout: torch.Tensor, h_pool: torch.Tensor) -> torch.Tensor:
        b_flat = booth_readout.reshape(*h_pool.shape[:-1], self.ro_dim)
        raw = self.w_up(self.w_down(torch.cat([b_flat, h_pool], dim=-1)))
        if self.legacy_unscaled:
            return raw
        normed = self.out_ln(raw)
        out_scale = torch.exp(4.0 * torch.tanh(self.log_scale * 0.25)) * self.base_scale
        return normed * out_scale


class IMMPureLM_v1_40(nn.Module):
    """IMM v1.40 Zero-Crutch Pure O(1)-State LM across XS_250k, M_1M, XL_10M, XXL_30M, H_150M."""

    def __init__(
        self,
        tier_name: str = "M_1M",
        vocab_size: int = VOCAB_SIZE_V140,
        p_l0_reset: float = 0.10,
        chunk_size: int = 64,
        d_rot_wheel: int | None = None,
        rot_delta_ratio: float | None = None,
        b_alpha_max: float | None = None,
        seq_len_enc_to_mid: int | None = None,
        seq_len_mid_to_dec: int | None = None,
        n_booths: int | None = None,
        spd_dim: int | None = None,
        n_birth_gate_logits: int = 2,
        legacy_birth_head: bool = False,
    ) -> None:
        super().__init__()
        self.tier_name = str(tier_name)
        tcfg = V140_TIERS[self.tier_name]
        self.d_model = int(tcfg["d_model"])
        self.n_layers = int(tcfg["n_layers"])
        self.l1_indices = set(int(i) for i in tcfg["l1_indices"])

        h_rot_cfg = int(tcfg["H_rot"])
        h_delta_cfg = int(tcfg["H_delta"])
        if rot_delta_ratio is not None:
            h_total = h_rot_cfg + h_delta_cfg
            h_rot_eff = int(float(h_total) * float(rot_delta_ratio) + 0.5)
            if h_rot_eff < 1:
                h_rot_eff = 1
            if h_rot_eff >= h_total:
                h_rot_eff = h_total - 1
            h_delta_eff = h_total - h_rot_eff
        else:
            h_rot_eff = h_rot_cfg
            h_delta_eff = h_delta_cfg

        self.h_rot = int(h_rot_eff)
        self.h_delta = int(h_delta_eff)
        self.d_head = int(d_rot_wheel) if d_rot_wheel is not None else int(tcfg["d_head"])
        self.h_l1 = int(tcfg["H_L1"])
        self.n_booths = int(n_booths) if n_booths is not None else int(tcfg["n_booths"])
        self.spd_dim = int(spd_dim) if spd_dim is not None else 8
        self.d_ff = int(tcfg["d_ff"])
        self.r_birth = int(tcfg["r_birth"])
        self.b_alpha_max = float(b_alpha_max) if b_alpha_max is not None else 6.6
        self.seq_len_enc_to_mid = int(seq_len_enc_to_mid) if seq_len_enc_to_mid is not None else None
        self.seq_len_mid_to_dec = int(seq_len_mid_to_dec) if seq_len_mid_to_dec is not None else None
        self.vocab_size = int(vocab_size)
        self.p_l0_reset = float(p_l0_reset)
        self.chunk_size = int(chunk_size)
        self.lm_scale = 8.0 / math.sqrt(float(self.d_model))

        # Hierarchical 3-stage division: Encoder [0..L//3), Middle [L//3..2L//3), Decoder [2L//3..L)
        self.enc_end = self.n_layers // 3
        if self.enc_end < 1:
            self.enc_end = 1
        self.mid_end = (2 * self.n_layers) // 3
        if self.mid_end <= self.enc_end:
            self.mid_end = self.enc_end + 1

        self.emb = nn.Embedding(self.vocab_size, self.d_model, padding_idx=PAD_ID)
        self.stem = CausalConvRing6StemV140(self.d_model)

        layers_list: list[nn.Module] = []
        for li in range(self.n_layers):
            if li < self.enc_end:
                l_horizon = self.seq_len_enc_to_mid
            else:
                l_horizon = self.seq_len_mid_to_dec
            if li in self.l1_indices:
                layers_list.append(
                    SPD8CabinetL1BlockV140(
                        d_model=self.d_model,
                        h_l1=self.h_l1,
                        n_booths=self.n_booths,
                        d_ff=self.d_ff,
                        n_layers_total=self.n_layers,
                        spd_dim=self.spd_dim,
                        seq_window=l_horizon,
                    )
                )
            else:
                layers_list.append(
                    HybridL0BlockV140(
                        d_model=self.d_model,
                        h_rot=self.h_rot,
                        h_delta=self.h_delta,
                        d_head=self.d_head,
                        d_ff=self.d_ff,
                        n_layers_total=self.n_layers,
                        b_alpha_max=self.b_alpha_max,
                        chunk_size=(int(l_horizon) if l_horizon is not None else self.chunk_size),
                        horizon_window=l_horizon,
                    )
                )
        self.layers = nn.ModuleList(layers_list)
        self.ln_f = nn.LayerNorm(self.d_model)

        # Learned 2-logit causal span gates [z_bind, z_birth] = W_g [delta_logdet, mahal_innov, h_t]
        self.n_birth_gate_logits = int(n_birth_gate_logits)
        if self.n_birth_gate_logits not in (1, 2):
            raise ValueError(f"n_birth_gate_logits must be 1 or 2, got {n_birth_gate_logits}")
        self.legacy_birth_head = bool(legacy_birth_head)
        self.birth_gate_proj = nn.Linear(2 * self.h_l1 + self.d_model, self.n_birth_gate_logits, bias=True)
        # Differentiable BirthHead (< 0.15% non_emb params)
        self.birth_head = BirthHeadV140(
            self.d_model,
            self.h_l1,
            self.r_birth,
            spd_dim=self.spd_dim,
            legacy_unscaled=self.legacy_birth_head,
        )

        self._last_g_bind: torch.Tensor | None = None
        self._last_g_birth: torch.Tensor | None = None
        self._last_h_pool: torch.Tensor | None = None
        self._last_born_emb: torch.Tensor | None = None
        self._last_infer_telemetry: dict[str, torch.Tensor | None] | None = None
        self._init_v140_weights()

    def _init_v140_weights(self) -> None:
        with torch.no_grad():
            nn.init.normal_(self.emb.weight, mean=0.0, std=0.08)
            self.emb.weight[PAD_ID].zero_()
            self.stem.post_init_stem()
            for mod in self.layers:
                if isinstance(mod, HybridL0BlockV140):
                    mod.post_init_l0()
                elif isinstance(mod, SPD8CabinetL1BlockV140):
                    mod.post_init_l1()
            nn.init.normal_(self.birth_gate_proj.weight, mean=0.0, std=0.05 / math.sqrt(float(self.d_model)))
            self.birth_gate_proj.bias.fill_(-2.0)
            emb_rms = float(self.emb.weight[12:].pow(2).mean().sqrt().item()) if int(self.emb.weight.shape[0]) > 12 else 0.08
            self.birth_head.post_init_birth(target_rms=emb_rms)

    def compile_ffn(self) -> None:
        """Optionally compile FFN blocks with torch.compile for Tensor Core GEMM fusion."""
        if hasattr(torch, "compile"):
            for mod in self.layers:
                if hasattr(mod, "_ffn_block"):
                    mod._ffn_block = torch.compile(mod._ffn_block)  # type: ignore[method-assign]

    def _sample_l0_reset_mask(
        self, input_ids: torch.Tensor, valid_tok: torch.Tensor, l0_reset_mask: torch.Tensor | None
    ) -> torch.Tensor | None:
        if l0_reset_mask is not None:
            return l0_reset_mask
        if (not self.training) or self.p_l0_reset <= 0.0:
            return None
        b, t_len = input_ids.shape
        # Stochastic boundary L0-reset dropout at random turn/segment boundaries (p = 0.10)
        boundary_cand = (input_ids == BOS_ID) | (input_ids == SEP_ID)
        rand_u = torch.rand((b, t_len), device=input_ids.device, dtype=torch.float32)
        if bool(boundary_cand.any()):
            return boundary_cand & (rand_u < self.p_l0_reset) & valid_tok
        # Fallback stochastic boundary at chunk-16 cadence when synthetic batch lacks BOS/SEP
        step_pos = torch.arange(t_len, device=input_ids.device)
        cadence = (step_pos > 0) & ((step_pos % 16) == 0)
        return cadence.unsqueeze(0) & (rand_u < self.p_l0_reset) & valid_tok

    def embed_tokens(
        self, input_ids: torch.Tensor, ext_emb: torch.Tensor | None = None
    ) -> torch.Tensor:
        if ext_emb is None or int(ext_emb.shape[0]) == 0:
            return self.emb(input_ids)
        e_total = torch.cat([self.emb.weight, ext_emb], dim=0)
        return F.embedding(input_ids, e_total)

    def _run_layer(
        self,
        li: int,
        h: torch.Tensor,
        valid_tok: torch.Tensor,
        layer_state: tuple[torch.Tensor, ...] | None,
        l0_reset_mask: torch.Tensor | None,
        bf16_k1: bool,
        bf16_ffn: bool,
        debug_fp32: bool,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, ...], torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        mod = self.layers[li]
        if isinstance(mod, HybridL0BlockV140):
            s_rot_0 = None if layer_state is None else layer_state[0]
            s_delta_0 = None if layer_state is None else layer_state[1]
            h_out, s_rot_n, s_delta_n = mod(
                h, valid_tok,
                s_rot_init=s_rot_0, s_delta_init=s_delta_0,
                l0_reset_mask=l0_reset_mask, bf16_k1=bf16_k1, bf16_ffn=bf16_ffn, debug_fp32=debug_fp32,
            )
            return h_out, (s_rot_n, s_delta_n), None, None, None
        assert isinstance(mod, SPD8CabinetL1BlockV140)
        mu_0 = None if layer_state is None else layer_state[0]
        L_0 = None if layer_state is None else layer_state[1]
        h_out, mu_n, L_n, ro, dl, mh = mod(
            h, valid_tok, mu_init=mu_0, L_init=L_0, bf16_ffn=bf16_ffn, debug_fp32=debug_fp32
        )
        return h_out, (mu_n, L_n), ro, dl, mh

    def compute_logits(
        self,
        h_ln: torch.Tensor,
        ext_emb: torch.Tensor | None = None,
        g_birth_ext: torch.Tensor | None = None,
    ) -> torch.Tensor:
        del g_birth_ext  # Write/birth gating occurs at birth time only; zero read-time E_ext penalty.
        logits_base = F.linear(h_ln, self.emb.weight) * self.lm_scale
        if ext_emb is not None and int(ext_emb.shape[0]) > 0:
            logits_ext = F.linear(h_ln, ext_emb) * self.lm_scale
            return torch.cat([logits_base, logits_ext], dim=-1)
        return logits_base

    def forward_lm(
        self,
        input_ids: torch.Tensor,
        ext_emb: torch.Tensor | None = None,
        g_birth_ext: torch.Tensor | None = None,
        l0_reset_mask: torch.Tensor | None = None,
        use_grad_ckpt: bool = False,
        grad_ckpt_every: int = 0,
        targets: torch.Tensor | None = None,
        ce_mask: torch.Tensor | None = None,
        span_start_pos: torch.Tensor | None = None,
        span_ext_ids: torch.Tensor | None = None,
        span_sub_ids: torch.Tensor | None = None,
        span_sub_lens: torch.Tensor | None = None,
        lambda_mdl: float = 0.001,
        bf16_k1: bool = True,
        bf16_ffn: bool | None = None,
        debug_fp32: bool = False,
        return_logits: bool = True,
    ) -> tuple[torch.Tensor | None, dict[str, Any]]:
        enforce_strict_fp32_v140()
        dev = input_ids.device
        eff_bf16_ffn = bool(input_ids.is_cuda) if bf16_ffn is None else bool(bf16_ffn)
        eff_ckpt_every = int(grad_ckpt_every)
        if eff_ckpt_every <= 0 and use_grad_ckpt:
            eff_ckpt_every = 1
        valid_tok = input_ids != PAD_ID
        reset_eff = self._sample_l0_reset_mask(input_ids, valid_tok, l0_reset_mask)

        emb_seq = self.embed_tokens(input_ids, ext_emb=ext_emb) * valid_tok.unsqueeze(-1).to(dtype=self.emb.weight.dtype)
        with torch.amp.autocast(dev.type, enabled=False):
            h, conv_ring = self.stem.forward_with_state(emb_seq.to(dtype=torch.float32), valid_tok)

        next_states: list[tuple[torch.Tensor, ...]] = []
        last_ro: torch.Tensor | None = None
        last_dl: torch.Tensor | None = None
        last_mh: torch.Tensor | None = None

        for li in range(self.n_layers):
            do_ckpt = (eff_ckpt_every > 0) and ((li % eff_ckpt_every) == 0) and self.training and h.requires_grad
            if do_ckpt:
                def _ckpt_fn(h_in: torch.Tensor, layer_idx: int = li) -> tuple[torch.Tensor, ...]:
                    h_o, st_o, ro_o, dl_o, mh_o = self._run_layer(
                        layer_idx, h_in, valid_tok, None, reset_eff, bf16_k1, eff_bf16_ffn, debug_fp32
                    )
                    if ro_o is None:
                        return (h_o, st_o[0], st_o[1])
                    return (h_o, st_o[0], st_o[1], ro_o, dl_o, mh_o)

                out_t = cp.checkpoint(_ckpt_fn, h, use_reentrant=False)
                h = out_t[0]
                next_states.append((out_t[1], out_t[2]))
                if len(out_t) > 3:
                    last_ro, last_dl, last_mh = out_t[3], out_t[4], out_t[5]
            else:
                h, st_o, ro_o, dl_o, mh_o = self._run_layer(
                    li, h, valid_tok, None, reset_eff, bf16_k1, eff_bf16_ffn, debug_fp32
                )
                next_states.append(st_o)
                if ro_o is not None:
                    last_ro, last_dl, last_mh = ro_o, dl_o, mh_o

        with torch.amp.autocast(dev.type, enabled=False):
            h_ln = self.ln_f(h.to(dtype=torch.float32))
            assert last_ro is not None and last_dl is not None and last_mh is not None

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

            born_emb = self.birth_head(last_ro, h_pool)
            self._last_g_bind = g_bind
            self._last_g_birth = g_birth
            self._last_h_pool = h_pool
            self._last_born_emb = born_emb

            ce_loss: torch.Tensor | None = None
            if targets is not None:
                mask_eff = (targets != PAD_ID) if ce_mask is None else ce_mask
                ce_loss = fused_linear_marginal_ce(
                    h_ln,
                    self.emb.weight,
                    targets,
                    mask_eff,
                    emb_ext=ext_emb,
                    g_birth_ext=g_birth_ext,
                    span_start_pos=span_start_pos,
                    span_ext_ids=span_ext_ids,
                    span_sub_ids=span_sub_ids,
                    span_sub_lens=span_sub_lens,
                    lm_scale=self.lm_scale,
                    debug_fp32=debug_fp32,
                )

            logits = self.compute_logits(h_ln, ext_emb=ext_emb, g_birth_ext=g_birth_ext) if return_logits else None

        return logits, {
            "h_ln": h_ln,
            "h_pool": h_pool,
            "h_pool_final": h_pool[:, -1, :],
            "conv_ring": conv_ring,
            "layer_states": tuple(next_states),
            "g_bind": g_bind,
            "g_bind_logits": z_bind,
            "g_birth": g_birth,
            "g_birth_logits": z_birth,
            "mdl_loss": mdl_loss,
            "ce_loss": ce_loss,
            "born_emb": born_emb,
            "booth_readout": last_ro,
            "delta_logdet": last_dl,
            "mahalanobis_innov": last_mh,
        }

    @torch.no_grad()
    def encode_prefix(
        self,
        prefix_ids: torch.Tensor,
        ext_emb: torch.Tensor | None = None,
        g_birth_ext: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        del g_birth_ext
        enforce_strict_fp32_v140()
        valid_tok = prefix_ids != PAD_ID
        emb_seq = self.embed_tokens(prefix_ids, ext_emb=ext_emb) * valid_tok.unsqueeze(-1).to(dtype=self.emb.weight.dtype)
        h, conv_ring = self.stem.forward_with_state(emb_seq, valid_tok)
        layer_states: list[tuple[torch.Tensor, ...]] = []
        last_ro: torch.Tensor | None = None
        last_dl: torch.Tensor | None = None
        last_mh: torch.Tensor | None = None
        for li in range(self.n_layers):
            h, st_o, ro_o, dl_o, mh_o = self._run_layer(li, h, valid_tok, None, None, False, False, True)
            layer_states.append(st_o)
            if ro_o is not None:
                last_ro, last_dl, last_mh = ro_o, dl_o, mh_o
        h_ln = self.ln_f(h)
        assert last_ro is not None and last_dl is not None and last_mh is not None
        _, g_bind, _, g_birth, h_pool = _compute_birth_gates_and_pool(
            self.birth_gate_proj,
            self.n_birth_gate_logits,
            last_dl,
            last_mh,
            h_ln,
            valid_tok,
        )
        self._last_infer_telemetry = {
            "g_bind": g_bind.clone(),
            "g_birth": g_birth.clone(),
            "h_pool": h_pool.clone(),
            "h_ln": h_ln.clone(),
            "booth_readout": last_ro.clone(),
        }
        st_out: dict[str, Any] = {
            "arm": "IMM-PureLM-v1.40",
            "tier_name": self.tier_name,
            "batch_size": int(prefix_ids.shape[0]),
            "step_count": int(prefix_ids.shape[1]),
            "conv_ring": conv_ring.clone(),
            "layer_states": tuple(tuple(t.clone() for t in ls) for ls in layer_states),
            "h_last": h_ln[:, -1, :].clone(),
            "booth_readout_last": last_ro[:, -1, :].clone(),
        }
        if self.n_birth_gate_logits == 2:
            st_out["h_pool_last"] = h_pool[:, -1, :].clone()
        return st_out

    @torch.no_grad()
    def advance_session(
        self,
        state: dict[str, Any],
        turn_ids: torch.Tensor,
        ext_emb: torch.Tensor | None = None,
        g_birth_ext: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        enforce_strict_fp32_v140()
        b, t_len = turn_ids.shape
        valid_tok = turn_ids != PAD_ID
        emb_seq = self.embed_tokens(turn_ids, ext_emb=ext_emb) * valid_tok.unsqueeze(-1).to(dtype=self.emb.weight.dtype)
        h, conv_ring = self.stem.forward_with_state(emb_seq, valid_tok, conv_ring_init=state["conv_ring"])
        new_states: list[tuple[torch.Tensor, ...]] = []
        last_ro: torch.Tensor | None = None
        last_dl: torch.Tensor | None = None
        last_mh: torch.Tensor | None = None
        for li in range(self.n_layers):
            h, st_o, ro_o, dl_o, mh_o = self._run_layer(
                li, h, valid_tok, state["layer_states"][li], None, False, False, True
            )
            new_states.append(st_o)
            if ro_o is not None:
                last_ro, last_dl, last_mh = ro_o, dl_o, mh_o
        h_ln = self.ln_f(h)
        assert last_ro is not None and last_dl is not None and last_mh is not None
        _, g_bind, _, g_birth, h_pool = _compute_birth_gates_and_pool(
            self.birth_gate_proj,
            self.n_birth_gate_logits,
            last_dl,
            last_mh,
            h_ln,
            valid_tok,
            h_pool_init=state.get("h_pool_last"),
        )
        self._last_infer_telemetry = {
            "g_bind": g_bind.clone(),
            "g_birth": g_birth.clone(),
            "h_pool": h_pool.clone(),
            "h_ln": h_ln.clone(),
            "booth_readout": last_ro.clone(),
        }
        logits = self.compute_logits(h_ln, ext_emb=ext_emb, g_birth_ext=g_birth_ext)
        next_state: dict[str, Any] = {
            "arm": "IMM-PureLM-v1.40",
            "tier_name": self.tier_name,
            "batch_size": int(b),
            "step_count": int(state.get("step_count", 0)) + int(t_len),
            "conv_ring": conv_ring.clone(),
            "layer_states": tuple(tuple(t.clone() for t in ls) for ls in new_states),
            "h_last": h_ln[:, -1, :].clone(),
            "booth_readout_last": last_ro[:, -1, :].clone(),
        }
        if self.n_birth_gate_logits == 2:
            next_state["h_pool_last"] = h_pool[:, -1, :].clone()
        return logits, next_state

    @torch.no_grad()
    def next_token_logits_from_session(
        self,
        state: dict[str, Any],
        ext_emb: torch.Tensor | None = None,
        g_birth_ext: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.compute_logits(state["h_last"], ext_emb=ext_emb, g_birth_ext=g_birth_ext)

    @torch.no_grad()
    def reset_l0_cold(self, state: dict[str, Any]) -> dict[str, Any]:
        """Crutch-free cold start: zero conv_ring and all L0 (h_rot, S_delta) while retaining L1 SPD8 booths."""
        new_layers: list[tuple[torch.Tensor, ...]] = []
        for li, ls in enumerate(state["layer_states"]):
            if li in self.l1_indices:
                new_layers.append(tuple(t.clone() for t in ls))
            else:
                new_layers.append(tuple(torch.zeros_like(t) for t in ls))
        out_st: dict[str, Any] = {
            "arm": state.get("arm", "IMM-PureLM-v1.40"),
            "tier_name": state.get("tier_name", self.tier_name),
            "batch_size": int(state["batch_size"]),
            "step_count": int(state.get("step_count", 0)),
            "conv_ring": torch.zeros_like(state["conv_ring"]),
            "layer_states": tuple(new_layers),
            "h_last": torch.zeros_like(state["h_last"]),
            "booth_readout_last": (
                None if state.get("booth_readout_last") is None else state["booth_readout_last"].clone()
            ),
        }
        if "h_pool_last" in state and state["h_pool_last"] is not None:
            out_st["h_pool_last"] = torch.zeros_like(state["h_pool_last"])
        elif self.n_birth_gate_logits == 2:
            out_st["h_pool_last"] = torch.zeros_like(state["h_last"])
        return out_st

    @torch.no_grad()
    def o1_state_tensors(self, prefix_ids: torch.Tensor) -> list[torch.Tensor]:
        st = self.encode_prefix(prefix_ids)
        tensors: list[torch.Tensor] = [st["conv_ring"], st["h_last"]]
        if self.n_birth_gate_logits == 2 and "h_pool_last" in st:
            tensors.append(st["h_pool_last"])
        for ls in st["layer_states"]:
            for t in ls:
                tensors.append(t)
        return tensors

    def o1_state_bytes(self, batch_size: int = 1) -> int:
        b = int(batch_size)
        conv_bytes = b * self.d_model * 6 * 4
        h_last_bytes = b * self.d_model * 4
        h_pool_bytes = (b * self.d_model * 4) if self.n_birth_gate_logits == 2 else 0
        l0_count = self.n_layers - len(self.l1_indices)
        l1_count = len(self.l1_indices)
        l0_per_layer = b * (self.h_rot + self.h_delta) * self.d_head * self.d_head * 4
        tril_dim = self.spd_dim * (self.spd_dim + 1) // 2
        l1_per_layer = b * self.h_l1 * self.n_booths * (self.spd_dim + tril_dim) * 4
        return conv_bytes + h_last_bytes + h_pool_bytes + l0_count * l0_per_layer + l1_count * l1_per_layer

    @torch.no_grad()
    def generate(
        self,
        prompt_ids: torch.Tensor,
        max_new_tokens: int,
        eos_token_id: int | None = EOS_ID,
        temperature: float = 0.0,
        top_p: float = 1.0,
        generator: torch.Generator | None = None,
        ext_emb: torch.Tensor | None = None,
        g_birth_ext: torch.Tensor | None = None,
    ) -> torch.Tensor:
        enforce_strict_fp32_v140()
        b = int(prompt_ids.shape[0])
        dev = prompt_ids.device
        st = self.encode_prefix(prompt_ids, ext_emb=ext_emb, g_birth_ext=g_birth_ext)
        generated: list[torch.Tensor] = []
        finished = torch.zeros(b, dtype=torch.bool, device=dev)

        for step_idx in range(int(max_new_tokens)):
            step_logits = self.next_token_logits_from_session(st, ext_emb=ext_emb, g_birth_ext=g_birth_ext)
            if float(temperature) <= 0.0:
                _, next_tok = torch.topk(step_logits, k=1, dim=-1)
            else:
                scaled = step_logits / float(temperature)
                if float(top_p) < 1.0:
                    sorted_logits, sorted_idx = torch.sort(scaled, descending=True, dim=-1)
                    sorted_probs = torch.softmax(sorted_logits, dim=-1)
                    cumprobs = torch.cumsum(sorted_probs, dim=-1)
                    remove = (cumprobs - sorted_probs) > float(top_p)
                    keep_first = torch.zeros_like(remove)
                    keep_first[..., 0] = True
                    remove = remove & (~keep_first)
                    filtered = torch.where(remove, sorted_logits.new_full((), -1e9), sorted_logits)
                    choice = torch.multinomial(torch.softmax(filtered, dim=-1), num_samples=1, generator=generator)
                    next_tok = sorted_idx.gather(-1, choice)
                else:
                    next_tok = torch.multinomial(torch.softmax(scaled, dim=-1), num_samples=1, generator=generator)

            if eos_token_id is not None:
                next_tok = torch.where(finished.unsqueeze(-1), next_tok.new_full((), int(eos_token_id)), next_tok)
                finished = finished | (next_tok.squeeze(-1) == int(eos_token_id))
            generated.append(next_tok)
            if eos_token_id is not None and bool(finished.all()):
                break
            if step_idx + 1 < int(max_new_tokens):
                _, st = self.advance_session(st, next_tok, ext_emb=ext_emb, g_birth_ext=g_birth_ext)

        return torch.cat([prompt_ids] + generated, dim=1) if generated else prompt_ids


class V140ZeroCrutchWarmV139(nn.Module):
    """Exact Step-0 v1.39 -> v1.40 Zero-Crutch Warm-Transfer Model (zero stationary-mean crutches)."""

    def __init__(
        self,
        tier_name: str = "XL_10M",
        vocab_size: int = VOCAB_SIZE_V140,
        p_l0_reset: float = 0.10,
        gates: dict[str, Any] | None = None,
        l1_scale: float = 0.50,
        n_birth_gate_logits: int = 2,
        legacy_birth_head: bool = False,
    ) -> None:
        super().__init__()
        from imm_v1_36_scaling.models_1_36 import D_KEY, D_VAL, K_CAB, K_STAGES
        from imm_v1_38_precursor.models_1_38 import (
            CausalMSConvRing6Stem,
            IMMDualSpeedTokenLayerV138,
            _build_wave5_l1_role,
            load_v136_gates,
        )
        from imm_v1_39_delta_mixer.models_1_39 import HybridL0DeltaRotationalLayer, V139_TIERS

        self.tier_name = str(tier_name)
        g = load_v136_gates() if gates is None else gates
        tcfg = V139_TIERS[self.tier_name]
        self.d_model = int(tcfg["d_model"])
        self.h_rot = int(tcfg["H_rot"])
        self.d_rot_head = int(tcfg["d_rot_head"])
        self.h_delta = int(tcfg["H_delta"])
        self.d_k_delta = int(tcfg["d_k_delta"])
        self.h_cab = int(tcfg["H_cab"])
        self.h_l1 = self.h_cab
        self.n_layers = 2
        self.l1_indices = {0}
        self.d_ff = int(tcfg["l0_ff_hidden"])
        self.vocab_size = int(vocab_size)
        self.p_l0_reset = float(p_l0_reset)
        self.l1_scale = float(l1_scale)
        self.lm_scale = 8.0 / math.sqrt(float(self.d_model))

        # Choose r_birth so BirthHead < 0.15% of non-embedding params
        r_birth_map = {"S_250k": 4, "XS_250k": 4, "M_1M": 4, "XL_10M": 16, "XXL_30M": 32}
        self.r_birth = int(r_birth_map.get(self.tier_name, 16))

        self.emb = nn.Embedding(self.vocab_size, self.d_model, padding_idx=PAD_ID)
        self.stem = CausalMSConvRing6Stem(self.d_model)
        self.l0 = HybridL0DeltaRotationalLayer(
            d_model=self.d_model,
            h_rot=self.h_rot,
            d_rot_head=self.d_rot_head,
            h_delta=self.h_delta,
            d_k_delta=self.d_k_delta,
            l0_ff_hidden=int(tcfg["l0_ff_hidden"]),
        )
        role_l1 = _build_wave5_l1_role(
            g, c_marshal=7.99, b_open=0.55, b_bar=-0.50, beta_sparsity=5e-4
        )
        self.layers = nn.ModuleList(
            [
                IMMDualSpeedTokenLayerV138(
                    d_model=self.d_model,
                    h_cab=self.h_cab,
                    ff_dim=int(tcfg["ff_cab"]),
                    role_cfg=role_l1,
                    k_stages=int(g.get("k_stages", K_STAGES)),
                    k_cab=int(g.get("k_cab", K_CAB)),
                    d_key=int(g.get("d_key", D_KEY)),
                    d_val=int(g.get("d_val", D_VAL)),
                    theta_q_init=float(g.get("theta_q_init", 3.0)),
                    z_patron_offset=float(g.get("z_patron_offset", 0.0)),
                    g_wa_init=float(g.get("g_wa_init", 0.95)),
                    rho_ptr_init=float(g.get("rho_ptr_init", 0.92)),
                    kappa_ptr_init=float(g.get("kappa_ptr_init", 1.25)),
                    gamma_rot_bias_init=float(g.get("gamma_rot_bias_init", 0.10)),
                    gamma_prior=float(g.get("gamma_prior", 0.3)),
                    lambda_eq=float(g.get("lambda_eq", 0.30)),
                    damping=float(g.get("damping", 0.02)),
                    temp_r=6.0,
                    ckpt_stride=int(g.get("ckpt_stride", 16)),
                )
            ]
        )
        self.ln_out = nn.LayerNorm(self.d_model)
        self.ln_l0 = nn.LayerNorm(self.d_model)
        self.ln_stem = nn.LayerNorm(self.d_model)
        self.l0_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.stem_proj = nn.Linear(self.d_model, self.d_model, bias=False)

        # Zero-Crutch 2-Logit Causal Span Gates [z_bind, z_birth] + BirthHead (< 0.15% non-emb params)
        self.n_birth_gate_logits = int(n_birth_gate_logits)
        if self.n_birth_gate_logits not in (1, 2):
            raise ValueError(f"n_birth_gate_logits must be 1 or 2, got {n_birth_gate_logits}")
        self.legacy_birth_head = bool(legacy_birth_head)
        self.birth_gate_proj = nn.Linear(2 * self.h_l1 + self.d_model, self.n_birth_gate_logits, bias=True)
        self.birth_head = BirthHeadV140(
            self.d_model,
            self.h_l1,
            self.r_birth,
            spd_dim=8,
            legacy_unscaled=self.legacy_birth_head,
        )

        self._last_g_bind: torch.Tensor | None = None
        self._last_g_birth: torch.Tensor | None = None
        self._last_h_pool: torch.Tensor | None = None
        self._last_born_emb: torch.Tensor | None = None
        self._last_delta_logdet: torch.Tensor | None = None
        self._last_mahal_innov: torch.Tensor | None = None
        self._last_L_b: torch.Tensor | None = None
        self._last_infer_telemetry: dict[str, torch.Tensor | None] | None = None

        with torch.no_grad():
            nn.init.normal_(self.birth_gate_proj.weight, mean=0.0, std=0.05 / math.sqrt(float(self.d_model)))
            self.birth_gate_proj.bias.fill_(-2.0)
            self.birth_head.post_init_birth(target_rms=0.08)

    def load_v139_state_dict(self, sd: dict[str, Any]) -> dict[str, Any]:
        """Load ALL trained v1.39 weights while stripping F13 stationary buffers."""
        filtered: dict[str, torch.Tensor] = {}
        stripped_keys: list[str] = []
        for k, v in sd.items():
            if k.startswith("stationary_mean_") or k == "_stationary_ema_steps":
                stripped_keys.append(k)
                continue
            filtered[k] = v
        incompatible = self.load_state_dict(filtered, strict=False)
        missing_backbone = [
            k for k in incompatible.missing_keys
            if not (k.startswith("birth_gate_proj.") or k.startswith("birth_head."))
        ]
        if missing_backbone:
            raise RuntimeError(f"v1.39 warm-transfer missing backbone keys: {missing_backbone}")
        if incompatible.unexpected_keys:
            raise RuntimeError(f"v1.39 warm-transfer unexpected keys: {incompatible.unexpected_keys}")
        with torch.no_grad():
            emb_rms = float(self.emb.weight[12:].pow(2).mean().sqrt().item()) if int(self.emb.weight.shape[0]) > 12 else 0.08
            self.birth_head.post_init_birth(target_rms=emb_rms)
        return {
            "transferred_keys": len(filtered),
            "stripped_crutch_keys": sorted(stripped_keys),
        }

    def _sample_l0_reset_mask(
        self, input_ids: torch.Tensor, valid_tok: torch.Tensor, l0_reset_mask: torch.Tensor | None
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
        e_total = torch.cat([self.emb.weight, ext_emb], dim=0)
        return F.embedding(input_ids, e_total)

    def _run_l0_with_reset(
        self,
        h_stem: torch.Tensor,
        valid_tok: torch.Tensor,
        s_rot_init: torch.Tensor | None,
        s_delta_init: torch.Tensor | None,
        reset_mask: torch.Tensor | None,
        eager_reference: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if reset_mask is None or (not bool(reset_mask.any())):
            return self.l0(
                h_stem, valid_tok, s_rot_init=s_rot_init, s_delta_init=s_delta_init, eager_reference=eager_reference
            )
        b, t_len, _ = h_stem.shape
        dev = h_stem.device
        any_reset_t = reset_mask.any(dim=0)
        split_pts = [int(t) for t in torch.nonzero(any_reset_t, as_tuple=False).squeeze(-1).tolist()]
        bounds = sorted(set([0] + split_pts + [t_len]))

        s_rot_cur = (
            torch.zeros((b, self.h_rot, self.d_rot_head, self.d_rot_head), device=dev, dtype=torch.float32)
            if s_rot_init is None
            else s_rot_init.to(dtype=torch.float32)
        )
        s_delta_cur = (
            torch.zeros((b, self.h_delta, self.d_k_delta, self.d_k_delta), device=dev, dtype=torch.float32)
            if s_delta_init is None
            else s_delta_init.to(dtype=torch.float32)
        )
        h_l0_segs: list[torch.Tensor] = []
        for idx in range(len(bounds) - 1):
            s0 = bounds[idx]
            s1 = bounds[idx + 1]
            if s1 <= s0:
                continue
            r_b = reset_mask[:, s0]
            if bool(r_b.any()):
                s_rot_cur = torch.where(r_b.view(b, 1, 1, 1), s_rot_cur.new_zeros(()), s_rot_cur)
                s_delta_cur = torch.where(r_b.view(b, 1, 1, 1), s_delta_cur.new_zeros(()), s_delta_cur)
            h_seg, s_rot_cur, s_delta_cur = self.l0(
                h_stem[:, s0:s1],
                valid_tok[:, s0:s1],
                s_rot_init=s_rot_cur,
                s_delta_init=s_delta_cur,
                eager_reference=eager_reference,
            )
            h_l0_segs.append(h_seg)
        return torch.cat(h_l0_segs, dim=1), s_rot_cur, s_delta_cur

    def _run_l1_and_extract_spd8(
        self,
        h_stem: torch.Tensor,
        valid_tok: torch.Tensor,
        prefix_states: list[tuple[torch.Tensor, ...]] | None = None,
        eager_reference: bool = False,
        ckpt_stride: int | None = None,
    ) -> tuple[torch.Tensor, list[tuple[torch.Tensor, ...]], torch.Tensor, torch.Tensor, torch.Tensor]:
        l1_layer = self.layers[0]
        init_st = None if prefix_states is None else prefix_states[0]
        h_l1, st_l1 = l1_layer(
            h_stem,
            valid_tok,
            init_state=init_st,
            eager_reference=eager_reference,
            ckpt_stride=ckpt_stride,
        )
        b, t_len, _ = h_stem.shape
        dev = h_stem.device
        with torch.amp.autocast(dev.type, enabled=False):
            lam_t_f32 = l1_layer._last_lam_T.to(dtype=torch.float32)
            eye8 = torch.eye(8, device=dev, dtype=torch.float32)
            p_sym = 0.5 * (lam_t_f32 + lam_t_f32.transpose(-1, -2)) + 1e-5 * eye8
            L_b, _ = torch.linalg.cholesky_ex(p_sym)
            self._last_L_b = L_b

            lam_diag_bt = l1_layer._last_lam_diag_read_seq.transpose(1, 2).to(dtype=torch.float32)
            lam_diag_pos = torch.maximum(lam_diag_bt, lam_diag_bt.new_full((), 1e-5))
            p_t = torch.diag_embed(lam_diag_pos)
            L_t, _ = torch.linalg.cholesky_ex(p_t)
            diag_L_t = torch.diagonal(L_t, dim1=-2, dim2=-1)

            mu_bt = l1_layer._last_mu_read_seq.transpose(1, 2).to(dtype=torch.float32)
            booth_readout = torch.cat([mu_bt, diag_L_t], dim=-1)

            v_f = valid_tok.unsqueeze(-1).to(dtype=torch.float32)
            logdet_t = 2.0 * torch.log(diag_L_t + 1e-12).sum(dim=-1)
            prior_ld = 8.0 * math.log(float(l1_layer.lambda_eq) + 1e-12)
            logdet_prev = torch.cat(
                [logdet_t.new_full((b, 1, self.h_l1), prior_ld), logdet_t[:, :-1, :]], dim=1
            )
            delta_logdet = (logdet_t - logdet_prev) * v_f

            mu_prev = torch.cat([mu_bt.new_zeros((b, 1, self.h_l1, 8)), mu_bt[:, :-1, :, :]], dim=1)
            d_mu = mu_bt - mu_prev
            whitened = torch.einsum("bthdc,bthd->bthc", L_t, d_mu)
            mahal_innov = (whitened * whitened).sum(dim=-1) * v_f

        l1_layer._last_booth_readout = booth_readout  # type: ignore[attr-defined]
        l1_layer._last_delta_logdet = delta_logdet  # type: ignore[attr-defined]
        l1_layer._last_mahal_innov = mahal_innov  # type: ignore[attr-defined]
        self._last_delta_logdet = delta_logdet
        self._last_mahal_innov = mahal_innov
        return h_l1, [st_l1], booth_readout, delta_logdet, mahal_innov

    def _compute_h_comb(self, h_l1: torch.Tensor, h_l0: torch.Tensor, h_stem: torch.Tensor) -> torch.Tensor:
        return (
            self.l1_scale * self.ln_out(h_l1.to(dtype=torch.float32))
            + F.linear(self.ln_l0(h_l0.to(dtype=torch.float32)), self.l0_proj.weight.to(dtype=torch.float32))
            + F.linear(self.ln_stem(h_stem.to(dtype=torch.float32)), self.stem_proj.weight.to(dtype=torch.float32))
        )

    def compute_logits(
        self,
        h_comb: torch.Tensor,
        ext_emb: torch.Tensor | None = None,
        g_birth_ext: torch.Tensor | None = None,
    ) -> torch.Tensor:
        del g_birth_ext  # Write/birth gating occurs at birth time only; zero read-time E_ext penalty.
        logits_base = F.linear(h_comb, self.emb.weight) * self.lm_scale
        if ext_emb is not None and int(ext_emb.shape[0]) > 0:
            logits_ext = F.linear(h_comb, ext_emb) * self.lm_scale
            return torch.cat([logits_base, logits_ext], dim=-1)
        return logits_base

    def forward_lm(
        self,
        input_ids: torch.Tensor,
        ext_emb: torch.Tensor | None = None,
        g_birth_ext: torch.Tensor | None = None,
        l0_reset_mask: torch.Tensor | None = None,
        use_grad_ckpt: bool = False,
        grad_ckpt_every: int = 0,
        targets: torch.Tensor | None = None,
        ce_mask: torch.Tensor | None = None,
        span_start_pos: torch.Tensor | None = None,
        span_ext_ids: torch.Tensor | None = None,
        span_sub_ids: torch.Tensor | None = None,
        span_sub_lens: torch.Tensor | None = None,
        lambda_mdl: float = 0.001,
        bf16_k1: bool = True,
        bf16_ffn: bool | None = None,
        debug_fp32: bool = False,
        return_logits: bool = True,
        eager_reference: bool = False,
    ) -> tuple[torch.Tensor | None, dict[str, Any]]:
        del use_grad_ckpt, grad_ckpt_every, bf16_k1, bf16_ffn
        enforce_strict_fp32_v140()
        dev = input_ids.device
        valid_tok = input_ids != PAD_ID
        reset_eff = self._sample_l0_reset_mask(input_ids, valid_tok, l0_reset_mask)

        emb_seq = self.embed_tokens(input_ids, ext_emb=ext_emb) * valid_tok.unsqueeze(-1).to(dtype=self.emb.weight.dtype)
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            h_stem = self.stem(emb_seq.to(dtype=torch.float32), valid_tok)
            h_l0, s_rot, s_delta = self._run_l0_with_reset(
                h_stem, valid_tok, None, None, reset_eff, eager_reference=eager_reference
            )
            h_l1, next_states, booth_ro, delta_ld, mahal_innov = self._run_l1_and_extract_spd8(
                h_stem, valid_tok, prefix_states=None, eager_reference=eager_reference
            )
            h_comb = self._compute_h_comb(h_l1, h_l0, h_stem)

        with torch.amp.autocast(dev.type, enabled=False):
            z_bind, g_bind, z_birth, g_birth, h_pool = _compute_birth_gates_and_pool(
                self.birth_gate_proj,
                self.n_birth_gate_logits,
                delta_ld,
                mahal_innov,
                h_comb,
                valid_tok,
                reset_mask=reset_eff,
                h_pool_init=None,
            )
            v_sum = valid_tok.to(dtype=torch.float32).sum() + 1e-6
            mdl_loss = float(lambda_mdl) * g_birth.sum() / v_sum

            born_emb = self.birth_head(booth_ro, h_pool)
            self._last_g_bind = g_bind
            self._last_g_birth = g_birth
            self._last_h_pool = h_pool
            self._last_born_emb = born_emb

            ce_loss: torch.Tensor | None = None
            if targets is not None:
                mask_eff = (targets != PAD_ID) if ce_mask is None else ce_mask
                ce_loss = fused_linear_marginal_ce(
                    h_comb,
                    self.emb.weight,
                    targets,
                    mask_eff,
                    emb_ext=ext_emb,
                    g_birth_ext=g_birth_ext,
                    span_start_pos=span_start_pos,
                    span_ext_ids=span_ext_ids,
                    span_sub_ids=span_sub_ids,
                    span_sub_lens=span_sub_lens,
                    lm_scale=self.lm_scale,
                    debug_fp32=debug_fp32,
                )

            logits = self.compute_logits(h_comb, ext_emb=ext_emb, g_birth_ext=g_birth_ext) if return_logits else None

        return logits, {
            "h_ln": h_comb,
            "h_pool": h_pool,
            "h_pool_final": h_pool[:, -1, :],
            "s_rot": s_rot,
            "s_delta": s_delta,
            "layer_states": tuple(next_states),
            "g_bind": g_bind,
            "g_bind_logits": z_bind,
            "g_birth": g_birth,
            "g_birth_logits": z_birth,
            "mdl_loss": mdl_loss,
            "ce_loss": ce_loss,
            "born_emb": born_emb,
            "booth_readout": booth_ro,
            "delta_logdet": delta_ld,
            "mahalanobis_innov": mahal_innov,
        }

    @torch.no_grad()
    def encode_prefix(
        self,
        prefix_ids: torch.Tensor,
        ext_emb: torch.Tensor | None = None,
        g_birth_ext: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        del g_birth_ext
        enforce_strict_fp32_v140()
        valid_tok = prefix_ids != PAD_ID
        emb_seq = self.embed_tokens(prefix_ids, ext_emb=ext_emb) * valid_tok.unsqueeze(-1).to(dtype=self.emb.weight.dtype)
        h_stem, conv_ring = self.stem.forward_with_state(emb_seq, valid_tok)
        h_l0, s_rot, s_delta = self.l0(h_stem, valid_tok, s_rot_init=None, s_delta_init=None, eager_reference=False)
        h_l1, next_states, booth_ro, delta_ld, mahal_innov = self._run_l1_and_extract_spd8(
            h_stem, valid_tok, prefix_states=None, eager_reference=False
        )
        h_comb = self._compute_h_comb(h_l1, h_l0, h_stem)
        _, g_bind, _, g_birth, h_pool = _compute_birth_gates_and_pool(
            self.birth_gate_proj,
            self.n_birth_gate_logits,
            delta_ld,
            mahal_innov,
            h_comb,
            valid_tok,
        )
        self._last_infer_telemetry = {
            "g_bind": g_bind.clone(),
            "g_birth": g_birth.clone(),
            "h_pool": h_pool.clone(),
            "h_ln": h_comb.clone(),
            "booth_readout": booth_ro.clone(),
        }
        st_out: dict[str, Any] = {
            "arm": "IMM-PureLM-v1.40-WarmV139",
            "tier_name": self.tier_name,
            "batch_size": int(prefix_ids.shape[0]),
            "step_count": int(prefix_ids.shape[1]),
            "conv_ring": conv_ring.clone(),
            "s_rot": s_rot.clone(),
            "s_delta": s_delta.clone(),
            "layer_states": tuple(tuple(t.clone() for t in ls) for ls in next_states),
            "h_l1_last": h_l1[:, -1, :].clone(),
            "h_l0_last": h_l0[:, -1, :].clone(),
            "h_stem_last": h_stem[:, -1, :].clone(),
            "h_last": h_comb[:, -1, :].clone(),
            "booth_readout_last": booth_ro[:, -1, :].clone(),
        }
        if self.n_birth_gate_logits == 2:
            st_out["h_pool_last"] = h_pool[:, -1, :].clone()
        return st_out

    @torch.no_grad()
    def advance_session(
        self,
        state: dict[str, Any],
        turn_ids: torch.Tensor,
        ext_emb: torch.Tensor | None = None,
        g_birth_ext: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        enforce_strict_fp32_v140()
        b, t_len = turn_ids.shape
        valid_tok = turn_ids != PAD_ID
        emb_seq = self.embed_tokens(turn_ids, ext_emb=ext_emb) * valid_tok.unsqueeze(-1).to(dtype=self.emb.weight.dtype)
        v_f = valid_tok.unsqueeze(-1).to(dtype=emb_seq.dtype)

        conv_ring = state["conv_ring"]
        x_in = self.stem.ln1(emb_seq * v_f) * v_f
        x_pad = torch.cat([conv_ring, x_in.transpose(1, 2)], dim=2)
        c1 = self.stem.dw_conv1(x_pad[:, :, 4:]).transpose(1, 2)
        c2 = self.stem.dw_conv2(x_pad[:, :, 2:]).transpose(1, 2)
        c3 = self.stem.dw_conv3(x_pad).transpose(1, 2)
        gate = torch.sigmoid(F.linear(x_in, self.stem.pw_gate.weight, self.stem.pw_gate.bias))
        h_stem = (emb_seq * v_f + gate * F.linear(F.gelu(c1 + c2 + c3), self.stem.pw_proj.weight)) * v_f
        new_conv_ring = x_pad[:, :, -6:]

        h_l0, new_s_rot, new_s_delta = self.l0(
            h_stem, valid_tok, s_rot_init=state["s_rot"], s_delta_init=state["s_delta"]
        )
        h_l1, new_states, booth_ro, delta_ld, mahal_innov = self._run_l1_and_extract_spd8(
            h_stem, valid_tok, prefix_states=list(state["layer_states"]), eager_reference=False
        )
        h_comb = self._compute_h_comb(h_l1, h_l0, h_stem)
        _, g_bind, _, g_birth, h_pool = _compute_birth_gates_and_pool(
            self.birth_gate_proj,
            self.n_birth_gate_logits,
            delta_ld,
            mahal_innov,
            h_comb,
            valid_tok,
            h_pool_init=state.get("h_pool_last"),
        )
        self._last_infer_telemetry = {
            "g_bind": g_bind.clone(),
            "g_birth": g_birth.clone(),
            "h_pool": h_pool.clone(),
            "h_ln": h_comb.clone(),
            "booth_readout": booth_ro.clone(),
        }
        logits = self.compute_logits(h_comb, ext_emb=ext_emb, g_birth_ext=g_birth_ext)
        next_state: dict[str, Any] = {
            "arm": "IMM-PureLM-v1.40-WarmV139",
            "tier_name": self.tier_name,
            "batch_size": int(b),
            "step_count": int(state.get("step_count", 0)) + int(t_len),
            "conv_ring": new_conv_ring.clone(),
            "s_rot": new_s_rot.clone(),
            "s_delta": new_s_delta.clone(),
            "layer_states": tuple(tuple(t.clone() for t in ls) for ls in new_states),
            "h_l1_last": h_l1[:, -1, :].clone(),
            "h_l0_last": h_l0[:, -1, :].clone(),
            "h_stem_last": h_stem[:, -1, :].clone(),
            "h_last": h_comb[:, -1, :].clone(),
            "booth_readout_last": booth_ro[:, -1, :].clone(),
        }
        if self.n_birth_gate_logits == 2:
            next_state["h_pool_last"] = h_pool[:, -1, :].clone()
        return logits, next_state

    @torch.no_grad()
    def next_token_logits_from_session(
        self,
        state: dict[str, Any],
        ext_emb: torch.Tensor | None = None,
        g_birth_ext: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.compute_logits(state["h_last"], ext_emb=ext_emb, g_birth_ext=g_birth_ext)

    @torch.no_grad()
    def reset_l0_cold(self, state: dict[str, Any]) -> dict[str, Any]:
        """Crutch-free cold start: zero conv_ring and L0 (s_rot, s_delta, h_l0, h_stem) while retaining L1 SPD8."""
        h_l1_last = state["h_l1_last"].clone()
        h_l1_only = self.l1_scale * self.ln_out(h_l1_last.to(dtype=torch.float32))
        out_st: dict[str, Any] = {
            "arm": state.get("arm", "IMM-PureLM-v1.40-WarmV139"),
            "tier_name": state.get("tier_name", self.tier_name),
            "batch_size": int(state["batch_size"]),
            "step_count": int(state.get("step_count", 0)),
            "conv_ring": torch.zeros_like(state["conv_ring"]),
            "s_rot": torch.zeros_like(state["s_rot"]),
            "s_delta": torch.zeros_like(state["s_delta"]),
            "layer_states": tuple(tuple(t.clone() for t in ls) for ls in state["layer_states"]),
            "h_l1_last": h_l1_last,
            "h_l0_last": torch.zeros_like(state["h_l0_last"]),
            "h_stem_last": torch.zeros_like(state["h_stem_last"]),
            "h_last": h_l1_only,
            "booth_readout_last": state["booth_readout_last"].clone(),
        }
        if "h_pool_last" in state and state["h_pool_last"] is not None:
            out_st["h_pool_last"] = torch.zeros_like(state["h_pool_last"])
        elif self.n_birth_gate_logits == 2:
            out_st["h_pool_last"] = torch.zeros_like(state["h_last"])
        return out_st

    @torch.no_grad()
    def o1_state_tensors(self, prefix_ids: torch.Tensor) -> list[torch.Tensor]:
        st = self.encode_prefix(prefix_ids)
        tensors: list[torch.Tensor] = [
            st["conv_ring"], st["s_rot"], st["s_delta"],
            st["h_l1_last"], st["h_l0_last"], st["h_stem_last"],
        ]
        if self.n_birth_gate_logits == 2 and "h_pool_last" in st:
            tensors.append(st["h_pool_last"])
        for ls in st["layer_states"]:
            for t in ls:
                tensors.append(t)
        return tensors

    def o1_state_bytes(self, batch_size: int = 1) -> int:
        b = int(batch_size)
        conv_bytes = b * self.d_model * 6 * 4
        s_rot_bytes = b * self.h_rot * self.d_rot_head * self.d_rot_head * 4
        s_delta_bytes = b * self.h_delta * self.d_k_delta * self.d_k_delta * 4
        h_vec_bytes = 3 * b * self.d_model * 4
        h_pool_bytes = (b * self.d_model * 4) if self.n_birth_gate_logits == 2 else 0
        l1_layer = self.layers[0]
        k_cab = int(getattr(l1_layer, "k_cab", 8))
        d_key = int(getattr(l1_layer, "d_key", 16))
        d_val = int(getattr(l1_layer, "d_val", 32))
        l1_bytes = (
            b * self.h_cab * 4  # phi_T
            + b * self.h_cab * k_cab * 4  # occ_T
            + b * self.h_cab * k_cab * d_key * 4  # k_mem_T
            + b * self.h_cab * k_cab * d_val * 4  # v_mem_T
            + b * self.h_cab * 8 * 8 * 4  # el_T
            + b * self.h_cab * 8 * 4  # mu_T
            + b * self.h_cab * 36 * 4  # lam_T_utri
            + b * self.h_cab * 32 * 4  # v_prev_T
            + b * self.h_cab * 32 * 8 * 4  # jac_prev_T
            + b * self.h_cab * 1  # started_T (bool)
        )
        return conv_bytes + s_rot_bytes + s_delta_bytes + h_vec_bytes + h_pool_bytes + l1_bytes

    @torch.no_grad()
    def generate(
        self,
        prompt_ids: torch.Tensor,
        max_new_tokens: int,
        eos_token_id: int | None = EOS_ID,
        temperature: float = 0.0,
        top_p: float = 1.0,
        generator: torch.Generator | None = None,
        ext_emb: torch.Tensor | None = None,
        g_birth_ext: torch.Tensor | None = None,
    ) -> torch.Tensor:
        enforce_strict_fp32_v140()
        b = int(prompt_ids.shape[0])
        dev = prompt_ids.device
        st = self.encode_prefix(prompt_ids, ext_emb=ext_emb, g_birth_ext=g_birth_ext)
        generated: list[torch.Tensor] = []
        finished = torch.zeros(b, dtype=torch.bool, device=dev)

        for step_idx in range(int(max_new_tokens)):
            step_logits = self.next_token_logits_from_session(st, ext_emb=ext_emb, g_birth_ext=g_birth_ext)
            if float(temperature) <= 0.0:
                _, next_tok = torch.topk(step_logits, k=1, dim=-1)
            else:
                scaled = step_logits / float(temperature)
                if float(top_p) < 1.0:
                    sorted_logits, sorted_idx = torch.sort(scaled, descending=True, dim=-1)
                    sorted_probs = torch.softmax(sorted_logits, dim=-1)
                    cumprobs = torch.cumsum(sorted_probs, dim=-1)
                    remove = (cumprobs - sorted_probs) > float(top_p)
                    keep_first = torch.zeros_like(remove)
                    keep_first[..., 0] = True
                    remove = remove & (~keep_first)
                    filtered = torch.where(remove, sorted_logits.new_full((), -1e9), sorted_logits)
                    choice = torch.multinomial(torch.softmax(filtered, dim=-1), num_samples=1, generator=generator)
                    next_tok = sorted_idx.gather(-1, choice)
                else:
                    next_tok = torch.multinomial(torch.softmax(scaled, dim=-1), num_samples=1, generator=generator)

            if eos_token_id is not None:
                next_tok = torch.where(finished.unsqueeze(-1), next_tok.new_full((), int(eos_token_id)), next_tok)
                finished = finished | (next_tok.squeeze(-1) == int(eos_token_id))
            generated.append(next_tok)
            if eos_token_id is not None and bool(finished.all()):
                break
            if step_idx + 1 < int(max_new_tokens):
                _, st = self.advance_session(st, next_tok, ext_emb=ext_emb, g_birth_ext=g_birth_ext)

        return torch.cat([prompt_ids] + generated, dim=1) if generated else prompt_ids


class BlockwiseInt8AdamW(torch.optim.Optimizer):
    """Pure-PyTorch Blockwise int8/uint8 Quantized AdamW (block_size=256) for < 9.5 GiB H_150M VRAM."""

    def __init__(
        self,
        params: Any,
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
        block_size: int = 256,
        min_quant_numel: int = 4096,
    ) -> None:
        defaults = {"lr": float(lr), "betas": betas, "eps": float(eps), "weight_decay": float(weight_decay)}
        super().__init__(params, defaults)
        self.block_size = int(block_size)
        self.min_quant_numel = int(min_quant_numel)

    @staticmethod
    def _quantize_signed(t: torch.Tensor, block_size: int) -> tuple[torch.Tensor, torch.Tensor, int]:
        n = int(t.numel())
        rem = n % block_size
        pad = (block_size - rem) % block_size
        flat = t.reshape(-1)
        if pad > 0:
            flat = F.pad(flat, (0, pad), value=0.0)
        blocks = flat.view(-1, block_size)
        scale = torch.amax(blocks.abs(), dim=-1, keepdim=True) / 127.0 + 1e-30
        scaled = blocks / scale
        q = (scaled + torch.where(scaled >= 0.0, 0.5, -0.5)).to(dtype=torch.int8)
        return q, scale.squeeze(-1), n

    @staticmethod
    def _dequantize_signed(q: torch.Tensor, scale: torch.Tensor, n: int) -> torch.Tensor:
        return (q.to(dtype=torch.float32) * scale.unsqueeze(-1)).reshape(-1)[:n]

    @staticmethod
    def _quantize_unsigned(t: torch.Tensor, block_size: int) -> tuple[torch.Tensor, torch.Tensor, int]:
        n = int(t.numel())
        rem = n % block_size
        pad = (block_size - rem) % block_size
        flat = t.reshape(-1)
        if pad > 0:
            flat = F.pad(flat, (0, pad), value=0.0)
        blocks = flat.view(-1, block_size)
        scale = torch.amax(blocks, dim=-1, keepdim=True) / 255.0 + 1e-30
        q = (blocks / scale + 0.5).to(dtype=torch.uint8)
        return q, scale.squeeze(-1), n

    @staticmethod
    def _dequantize_unsigned(q: torch.Tensor, scale: torch.Tensor, n: int) -> torch.Tensor:
        return (q.to(dtype=torch.float32) * scale.unsqueeze(-1)).reshape(-1)[:n]

    @torch.no_grad()
    def step(self, closure: Any = None) -> Any:
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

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
                        vq, vs, _ = self._quantize_unsigned(torch.zeros_like(p), self.block_size)
                        state["m_q"] = mq
                        state["m_scale"] = ms
                        state["v_q"] = vq
                        state["v_scale"] = vs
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
                    v = self._dequantize_unsigned(state["v_q"], state["v_scale"], n_el).view_as(p)
                    m.mul_(beta1).add_(grad, alpha=1.0 - beta1)
                    v.mul_(beta2).addcmul_(grad, grad, value=1.0 - beta2)
                    mq, ms, _ = self._quantize_signed(m, self.block_size)
                    vq, vs, _ = self._quantize_unsigned(v, self.block_size)
                    state["m_q"] = mq
                    state["m_scale"] = ms
                    state["v_q"] = vq
                    state["v_scale"] = vs
                else:
                    m = state["exp_avg"]
                    v = state["exp_avg_sq"]
                    m.mul_(beta1).add_(grad, alpha=1.0 - beta1)
                    v.mul_(beta2).addcmul_(grad, grad, value=1.0 - beta2)

                bc1 = 1.0 - (beta1 ** step_t)
                bc2 = 1.0 - (beta2 ** step_t)
                step_size = lr / bc1
                denom = (v.sqrt() / math.sqrt(bc2)).add_(eps)
                p.addcdiv_(m, denom, value=-step_size)
        return loss


def build_mup_optimizer_v1_40(
    model: IMMPureLM_v1_40 | V140ZeroCrutchWarmV139,
    lr_base: float | None = None,
    weight_decay: float = 0.01,
    quantized_int8: bool = False,
) -> torch.optim.Optimizer:
    """Build C3 muP optimizer: 1/m_ff on FFN down-projections, 1/m_d on gates/o_proj/BirthHead."""
    tcfg = V140_TIERS.get(model.tier_name, V140_TIERS["M_1M"])
    lr_b = float(tcfg["lr_base"]) if lr_base is None else float(lr_base)
    d_model = int(model.d_model)
    m_d = float(d_model) / 64.0
    m_ff = float(model.d_ff) / 256.0
    depth_scale = 1.0 / math.sqrt(float(model.n_layers) / 3.0)
    lr_md = lr_b / m_d
    lr_md_out = lr_md * depth_scale
    lr_mff = ((lr_b / m_ff) if d_model > 64 else lr_b) * depth_scale
    lr_emb = lr_b / math.sqrt(m_d)

    no_decay_tokens = ("bias", "ln", "mu_0", "L_raw_0", "rot_k_bias", "gate_bias", "rms_", "log_scale")
    groups: dict[tuple[float, float], list[nn.Parameter]] = {}

    def _add(lr_v: float, wd_v: float, p: nn.Parameter) -> None:
        key = (float(lr_v), float(wd_v))
        if key not in groups:
            groups[key] = []
        groups[key].append(p)

    for pname, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_no_decay = any(tok in pname for tok in no_decay_tokens)
        wd_v = 0.0 if is_no_decay else float(weight_decay)

        if pname == "emb.weight":
            _add(lr_emb, wd_v, p)
        elif pname.endswith(".ff2.weight"):
            _add(lr_mff, wd_v, p)
        elif "o_proj" in pname or "out_proj" in pname:
            _add(lr_md_out, wd_v, p)
        elif (
            "in_proj.weight" in pname
            or "ff1.weight" in pname
            or "pw_proj.weight" in pname
            or "pw_gate.weight" in pname
        ):
            _add(lr_md, wd_v, p)
        elif "layers." in pname:
            _add(lr_b * depth_scale, wd_v, p)
        else:
            _add(lr_b, wd_v, p)

    param_groups = [
        {"params": ps, "lr": lr_v, "weight_decay": wd_v}
        for (lr_v, wd_v), ps in groups.items()
        if ps
    ]
    if quantized_int8:
        return BlockwiseInt8AdamW(param_groups, lr=lr_b, weight_decay=weight_decay)
    return torch.optim.AdamW(param_groups, lr=lr_b)


def build_v140_model(
    tier_name: str = "M_1M",
    device: torch.device | str = "cpu",
    vocab_size: int = VOCAB_SIZE_V140,
    p_l0_reset: float = 0.10,
    d_rot_wheel: int | None = None,
    rot_delta_ratio: float | None = None,
    b_alpha_max: float | None = None,
    seq_len_enc_to_mid: int | None = None,
    seq_len_mid_to_dec: int | None = None,
    n_booths: int | None = None,
    spd_dim: int | None = None,
    n_birth_gate_logits: int = 2,
    legacy_birth_head: bool = False,
) -> IMMPureLM_v1_40:
    enforce_strict_fp32_v140()
    return IMMPureLM_v1_40(
        tier_name=tier_name,
        vocab_size=vocab_size,
        p_l0_reset=p_l0_reset,
        d_rot_wheel=d_rot_wheel,
        rot_delta_ratio=rot_delta_ratio,
        b_alpha_max=b_alpha_max,
        seq_len_enc_to_mid=seq_len_enc_to_mid,
        seq_len_mid_to_dec=seq_len_mid_to_dec,
        n_booths=n_booths,
        spd_dim=spd_dim,
        n_birth_gate_logits=n_birth_gate_logits,
        legacy_birth_head=legacy_birth_head,
    ).to(device)


def build_v140_warm_v139_model(
    tier_name: str = "XL_10M",
    device: torch.device | str = "cpu",
    vocab_size: int = VOCAB_SIZE_V140,
    p_l0_reset: float = 0.10,
    n_birth_gate_logits: int = 2,
    legacy_birth_head: bool = False,
) -> V140ZeroCrutchWarmV139:
    enforce_strict_fp32_v140()
    return V140ZeroCrutchWarmV139(
        tier_name=tier_name,
        vocab_size=vocab_size,
        p_l0_reset=p_l0_reset,
        n_birth_gate_logits=n_birth_gate_logits,
        legacy_birth_head=legacy_birth_head,
    ).to(device)


__all__ = [
    "BirthHeadV140",
    "BlockwiseInt8AdamW",
    "CausalConvRing6StemV140",
    "HybridL0BlockV140",
    "IMMPureLM_v1_40",
    "SPD8CabinetL1BlockV140",
    "V140ZeroCrutchWarmV139",
    "V140_TIERS",
    "active_non_emb_params_v140",
    "build_mup_optimizer_v1_40",
    "build_v140_model",
    "build_v140_warm_v139_model",
    "enforce_strict_fp32_v140",
]
