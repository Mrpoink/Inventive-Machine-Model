"""IMM v1.39 Pure O(1)-State Delta-Mixer LM (Hybrid L0 SO(2)+WY || Fast Delta + L1 SPD8 Cabinet)."""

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
import uuid

import torch
from torch import nn
import torch.nn.functional as F

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

from imm_v1_11_1_stress.models import _init_weights
from imm_v1_11_1_stress.stats_utils import active_non_emb_params
from imm_v1_19_ext.datasets_1_19 import EOS_ID, PAD_ID, VOCAB_SIZE
from imm_v1_36_scaling.models_1_36 import (
    D_KEY,
    D_VAL,
    K_CAB,
    K_STAGES,
    assert_model_parity_v136,
    build_mup_optimizer_v136,
    enforce_strict_fp32,
)
from imm_v1_38_precursor.models_1_38 import (
    CausalMSConvRing6Stem,
    IMMDualSpeedTokenLayerV138,
    V138_TIERS,
    _apply_rot_state,
    _apply_rot_vec,
    _build_wave5_l1_role,
    _fp64_linear,
    _fp64_tied_logits,
    apply_vram_fraction_from_env,
    load_v136_gates,
    sample_next_token,
)
from imm_v1_39_delta_mixer import SIGNED_BY_MODEL

enforce_strict_fp32()

V139_TIERS: dict[str, dict[str, Any]] = {
    "S_250k": {
        "target": 250000,
        "band": [242500, 257500],
        "d_model": 64,
        "H_cab": 2,
        "H_rot": 2,
        "d_rot_head": 32,
        "H_delta": 2,
        "d_k_delta": 32,
        "l0_ff_hidden": 460,
        "ff_cab": 320,
        "lr_base": 0.0028,
    },
    "M_1M": {
        "target": 1000000,
        "band": [970000, 1030000],
        "d_model": 128,
        "H_cab": 4,
        "H_rot": 3,
        "d_rot_head": 32,
        "H_delta": 3,
        "d_k_delta": 32,
        "l0_ff_hidden": 1093,
        "ff_cab": 937,
        "lr_base": 0.0028,
    },
    "XL_10M": {
        "target": 10000000,
        "band": [9700000, 10300000],
        "d_model": 384,
        "H_cab": 8,
        "H_rot": 6,
        "d_rot_head": 32,
        "H_delta": 6,
        "d_k_delta": 32,
        "l0_ff_hidden": 4530,
        "ff_cab": 3872,
        "lr_base": 0.0028,
    },
    "XXL_30M": {
        "target": 30000000,
        "band": [29100000, 30900000],
        "d_model": 512,
        "H_cab": 8,
        "H_rot": 8,
        "d_rot_head": 32,
        "H_delta": 8,
        "d_k_delta": 32,
        "l0_ff_hidden": 11351,
        "ff_cab": 9469,
        "lr_base": 0.0028,
    },
}

BASE_S250K_L0_FF = float(V139_TIERS["S_250k"]["l0_ff_hidden"])


class HybridL0DeltaRotationalLayer(nn.Module):
    """Hybrid L0: Branch A (Low-Freq SO(2)+WY) || Branch B (Fast Chunked Delta Mixer) -> o_proj -> SwiGLU FFN."""

    def __init__(
        self,
        d_model: int,
        h_rot: int,
        d_rot_head: int,
        h_delta: int,
        d_k_delta: int,
        l0_ff_hidden: int,
        b_alpha_min: float = 3.1,
        b_alpha_max: float = 6.6,
        b_beta_init: float = -2.2,
        rot_gamma_bias_init: float = 3.6,
        rot_beta_bias_init: float = 0.0,
        chunk_size: int = 32,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.h_rot = int(h_rot)
        self.d_rot_head = int(d_rot_head)
        self.h_delta = int(h_delta)
        self.d_k_delta = int(d_k_delta)
        self.l0_ff_hidden = int(l0_ff_hidden)
        self.b_alpha_min = float(b_alpha_min)
        self.b_alpha_max = float(b_alpha_max)
        if self.h_delta <= 1:
            self.b_alpha_vec = [0.5 * (self.b_alpha_min + self.b_alpha_max)]
        else:
            self.b_alpha_vec = [
                self.b_alpha_min + (self.b_alpha_max - self.b_alpha_min) * float(i) / float(self.h_delta - 1)
                for i in range(self.h_delta)
            ]
        self.b_beta_init = float(b_beta_init)
        self.rot_gamma_bias_init = float(rot_gamma_bias_init)
        self.rot_beta_bias_init = float(rot_beta_bias_init)
        self.chunk_size = int(chunk_size)

        self.ln1 = nn.LayerNorm(self.d_model)

        # Branch A: Active Low-Freq SO(2) + Compact-WY
        rot_dim = self.h_rot * self.d_rot_head
        self.rot_wq = nn.Linear(self.d_model, rot_dim, bias=False)
        self.rot_wk = nn.Linear(self.d_model, rot_dim, bias=True)
        self.rot_wv = nn.Linear(self.d_model, rot_dim, bias=False)
        self.rot_w_gamma = nn.Linear(self.d_model, self.h_rot, bias=True)
        self.rot_w_beta = nn.Linear(self.d_model, self.h_rot, bias=True)

        # Branch B: Parallel Fast Delta-Rule Associative Mixer
        delta_dim = self.h_delta * self.d_k_delta
        self.delta_wq = nn.Linear(self.d_model, delta_dim, bias=False)
        self.delta_wk = nn.Linear(self.d_model, delta_dim, bias=False)
        self.delta_wv = nn.Linear(self.d_model, delta_dim, bias=False)
        self.delta_w_alpha = nn.Linear(self.d_model, self.h_delta, bias=True)
        self.delta_w_beta = nn.Linear(self.d_model, self.h_delta, bias=True)

        # Branch fusion + SwiGLU FFN
        self.ln_rot = nn.LayerNorm(rot_dim)
        self.ln_delta = nn.LayerNorm(delta_dim)
        self.o_proj = nn.Linear(rot_dim + delta_dim, self.d_model, bias=False)
        self.ln2 = nn.LayerNorm(self.d_model)
        self.ff1 = nn.Linear(self.d_model, 2 * self.l0_ff_hidden, bias=False)
        self.ff2 = nn.Linear(self.l0_ff_hidden, self.d_model, bias=False)

        # Low-frequency active SO(2) bands (0 .. pi/4 across n_pairs)
        n_pairs = self.d_rot_head // 2
        theta_low = [
            (math.pi * (2.0 * float(j) + 1.0) / float(8 * n_pairs)) for j in range(n_pairs)
        ]
        theta_mat = [list(theta_low) for _ in range(self.h_rot)]
        self.register_buffer("rot_theta", torch.tensor(theta_mat, dtype=torch.float32), persistent=False)

        c_sz = self.chunk_size
        self.register_buffer("tril_bool", torch.tril(torch.ones(c_sz, c_sz, dtype=torch.bool)), persistent=False)
        self.register_buffer(
            "tril_strict", torch.tril(torch.ones(c_sz, c_sz, dtype=torch.bool), diagonal=-1), persistent=False
        )
        self.register_buffer("eye_c", torch.eye(c_sz, dtype=torch.float32), persistent=False)

        # Telemetry cache for N3 muP inspection
        self._last_alpha_preact: torch.Tensor | None = None
        self._last_beta_preact: torch.Tensor | None = None
        self._last_alpha: torch.Tensor | None = None
        self._last_beta: torch.Tensor | None = None
        self._last_y_delta: torch.Tensor | None = None
        self._last_y_rot: torch.Tensor | None = None

    def post_init_l0(self) -> None:
        """Apply width-invariant muP initialization and gate biases."""
        inv_sqrt_d = 1.0 / math.sqrt(float(self.d_model))
        inv_sqrt_out = 1.0 / math.sqrt(float(self.h_rot * self.d_rot_head + self.h_delta * self.d_k_delta))
        inv_sqrt_ff = 1.0 / math.sqrt(float(self.l0_ff_hidden))
        with torch.no_grad():
            for lin in (self.rot_wq, self.rot_wk, self.rot_wv, self.delta_wq, self.delta_wk, self.delta_wv):
                nn.init.normal_(lin.weight, mean=0.0, std=0.5 * inv_sqrt_d)
            self.rot_wk.bias.zero_()

            for g_lin in (self.rot_w_gamma, self.rot_w_beta, self.delta_w_alpha, self.delta_w_beta):
                nn.init.normal_(g_lin.weight, mean=0.0, std=0.05)

            self.rot_w_gamma.bias.fill_(self.rot_gamma_bias_init)
            self.rot_w_beta.bias.fill_(self.rot_beta_bias_init)
            for hi, a_bias in enumerate(self.b_alpha_vec):
                self.delta_w_alpha.bias[hi].fill_(a_bias)
            self.delta_w_beta.bias.fill_(self.b_beta_init)

            nn.init.normal_(self.o_proj.weight, mean=0.0, std=0.5 * inv_sqrt_out * 0.75)
            nn.init.normal_(self.ff1.weight, mean=0.0, std=0.5 * inv_sqrt_d)
            nn.init.normal_(self.ff2.weight, mean=0.0, std=0.5 * inv_sqrt_ff * 0.75)

    def _delta_gate_logits(self, x_gate: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        scale = 8.0 / math.sqrt(float(self.d_model))
        a_pre = F.linear(x_gate, self.delta_w_alpha.weight) * scale + self.delta_w_alpha.bias
        b_pre = F.linear(x_gate, self.delta_w_beta.weight) * scale + self.delta_w_beta.bias
        return a_pre, b_pre

    def _rot_gate_logits(self, x_gate: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        scale = 8.0 / math.sqrt(float(self.d_model))
        g_pre = F.linear(x_gate, self.rot_w_gamma.weight) * scale + self.rot_w_gamma.bias
        b_pre = F.linear(x_gate, self.rot_w_beta.weight) * scale + self.rot_w_beta.bias
        return g_pre, b_pre

    def forward_delta_recurrent(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        alpha: torch.Tensor,
        beta: torch.Tensor,
        valid_tok: torch.Tensor,
        s_init: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Exact step-by-step O(1) delta recurrence S_t = a_t S_{t-1} + b_t(v_t - a_t S_{t-1} k_t) k_t^T."""
        b, t_len, h_d, d_k = q.shape
        s_cur = s_init
        outs: list[torch.Tensor] = []
        v_mask = valid_tok.to(dtype=q.dtype)
        for ti in range(t_len):
            vm = v_mask[:, ti].view(b, 1)
            vm_v = vm.view(b, 1, 1)
            at = (alpha[:, ti] * vm + (1.0 - vm)).view(b, h_d, 1)
            bt = (beta[:, ti] * vm).view(b, h_d, 1)
            kt = k[:, ti] * vm_v
            vt = v[:, ti] * vm_v
            qt = q[:, ti] * vm_v
            sk = torch.einsum("bhij,bhj->bhi", s_cur, kt)
            ut = bt * (vt - at * sk)
            s_cur = at.unsqueeze(-1) * s_cur + ut.unsqueeze(-1) * kt.unsqueeze(-2)
            ot = torch.einsum("bhij,bhj->bhi", s_cur, qt)
            outs.append(ot)
        return torch.stack(outs, dim=1), s_cur

    def _chunked_delta_wy(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        alpha_logit: torch.Tensor,
        beta: torch.Tensor,
        valid_tok: torch.Tensor,
        s_init: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Exact chunk-32 parallel WY forward for time-varying scalar alpha_t and beta_t."""
        b, t_len, h_d, d_k = q.shape
        c_sz = self.chunk_size
        rem = t_len % c_sz
        pad_r = (c_sz - rem) % c_sz
        if pad_r > 0:
            valid_p = F.pad(valid_tok, (0, pad_r), value=False)
            q_p = F.pad(q, (0, 0, 0, 0, 0, pad_r), value=0.0)
            k_p = F.pad(k, (0, 0, 0, 0, 0, pad_r), value=0.0)
            v_p = F.pad(v, (0, 0, 0, 0, 0, pad_r), value=0.0)
            al_p = F.pad(alpha_logit, (0, 0, 0, pad_r), value=0.0)
            be_p = F.pad(beta, (0, 0, 0, pad_r), value=0.0)
        else:
            valid_p, q_p, k_p, v_p, al_p, be_p = valid_tok, q, k, v, alpha_logit, beta

        n_c = int(valid_p.shape[1]) // c_sz
        valid_c = valid_p.view(b, n_c, 1, c_sz)
        qc = q_p.view(b, n_c, c_sz, h_d, d_k).transpose(2, 3)
        kc = k_p.view(b, n_c, c_sz, h_d, d_k).transpose(2, 3)
        vc = v_p.view(b, n_c, c_sz, h_d, d_k).transpose(2, 3)
        alc = al_p.view(b, n_c, c_sz, h_d).transpose(2, 3)
        bec = be_p.view(b, n_c, c_sz, h_d).transpose(2, 3)

        log_a = torch.where(valid_c, F.logsigmoid(alc), alc.new_zeros(()))
        cs = torch.cumsum(log_a, dim=-1)
        diff = cs.unsqueeze(-1) - cs.unsqueeze(-2)
        tril_f = self.tril_bool.to(dtype=q.dtype)
        tril_sf = self.tril_strict.to(dtype=q.dtype)
        g_mat = torch.exp(torch.where(self.tril_bool, diff, diff.new_zeros(()))) * tril_f
        g_pref = torch.exp(cs)
        g_end = torch.exp(cs[..., -1:] - cs)
        g_tot = torch.exp(cs[..., -1])

        kk = torch.matmul(kc, kc.transpose(-1, -2))
        m_strict = bec.unsqueeze(-1) * (g_mat * tril_sf) * kk
        l_mat = self.eye_c.to(dtype=q.dtype) + m_strict
        w_rhs = bec.unsqueeze(-1) * vc
        p_rhs = (bec * g_pref).unsqueeze(-1) * kc
        wp = torch.linalg.solve_triangular(l_mat, torch.cat([w_rhs, p_rhs], dim=-1), upper=False, unitriangular=True)
        w_all, p_all = wp[..., :d_k], wp[..., d_k:]

        a_qk = torch.matmul(qc, kc.transpose(-1, -2)) * g_mat
        q_g = qc * g_pref.unsqueeze(-1)
        k_end = kc * g_end.unsqueeze(-1)

        s_prev = s_init
        outs_c: list[torch.Tensor] = []
        for ci in range(n_c):
            s_t = s_prev.transpose(-1, -2)
            u_c = w_all[:, ci] - torch.matmul(p_all[:, ci], s_t)
            o_c = torch.matmul(q_g[:, ci], s_t) + torch.matmul(a_qk[:, ci], u_c)
            s_prev = g_tot[:, ci].view(b, h_d, 1, 1) * s_prev + torch.matmul(u_c.transpose(-1, -2), k_end[:, ci])
            outs_c.append(o_c)

        out_full = torch.cat(outs_c, dim=2).transpose(1, 2).reshape(b, n_c * c_sz, h_d, d_k)
        return out_full[:, :t_len], s_prev

    def _forward_rot_branch(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        gamma_logit: torch.Tensor,
        beta: torch.Tensor,
        valid_tok: torch.Tensor,
        s_init: torch.Tensor,
        eager_reference: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Exact low-frequency SO(2) + Compact-WY rotary delta branch (chunk-32 vs step-1 exact)."""
        b, t_len, h_r, d_k = q.shape
        theta = self.rot_theta.to(dtype=q.dtype)
        if t_len == 1 or eager_reference:
            s_cur = s_init
            outs: list[torch.Tensor] = []
            c_step_all = valid_tok.to(dtype=q.dtype)
            gamma = torch.sigmoid(gamma_logit)
            v_m = valid_tok.to(dtype=q.dtype)
            for ti in range(t_len):
                vm = v_m[:, ti].view(b, 1)
                vm_v = vm.view(b, 1, 1)
                ang = c_step_all[:, ti].view(b, 1, 1) * theta.unsqueeze(0)
                k_hat = _apply_rot_vec(k[:, ti] * vm_v, -ang)
                q_hat = _apply_rot_vec(q[:, ti] * vm_v, -ang)
                g0 = (gamma[:, ti] * vm + (1.0 - vm)).view(b, h_r, 1)
                b0 = (beta[:, ti] * vm).view(b, h_r, 1)
                v0 = v[:, ti] * vm_v
                ks = torch.einsum("bhk,bhkv->bhv", k_hat, s_cur)
                u0 = b0 * (v0 - g0 * ks)
                s_hat = g0.unsqueeze(-1) * s_cur + k_hat.unsqueeze(-1) * u0.unsqueeze(-2)
                o_step = torch.einsum("bhk,bhkv->bhv", q_hat, s_hat)
                s_cur = _apply_rot_state(s_hat, ang)
                outs.append(o_step)
            return torch.stack(outs, dim=1), s_cur

        c_sz = self.chunk_size
        rem = t_len % c_sz
        pad_r = (c_sz - rem) % c_sz
        if pad_r > 0:
            valid_p = F.pad(valid_tok, (0, pad_r), value=False)
            q_p = F.pad(q, (0, 0, 0, 0, 0, pad_r), value=0.0)
            k_p = F.pad(k, (0, 0, 0, 0, 0, pad_r), value=0.0)
            v_p = F.pad(v, (0, 0, 0, 0, 0, pad_r), value=0.0)
            gl_p = F.pad(gamma_logit, (0, 0, 0, pad_r), value=0.0)
            be_p = F.pad(beta, (0, 0, 0, pad_r), value=0.0)
        else:
            valid_p, q_p, k_p, v_p, gl_p, be_p = valid_tok, q, k, v, gamma_logit, beta

        n_c = int(valid_p.shape[1]) // c_sz
        valid_c = valid_p.view(b, n_c, c_sz)
        c_idx = torch.cumsum(valid_c.to(dtype=q.dtype), dim=-1)
        angles_c = -(c_idx.view(b, n_c, 1, c_sz, 1) * theta.view(1, 1, h_r, 1, -1))
        exit_angles = c_idx[:, :, -1].view(b, n_c, 1, 1) * theta.view(1, 1, h_r, -1)

        qc = _apply_rot_vec(q_p.view(b, n_c, c_sz, h_r, d_k).transpose(2, 3), angles_c)
        kc = _apply_rot_vec(k_p.view(b, n_c, c_sz, h_r, d_k).transpose(2, 3), angles_c)
        vc = v_p.view(b, n_c, c_sz, h_r, d_k).transpose(2, 3)
        glc = gl_p.view(b, n_c, c_sz, h_r).transpose(2, 3)
        bec = be_p.view(b, n_c, c_sz, h_r).transpose(2, 3)

        log_g = torch.where(valid_c.unsqueeze(2), F.logsigmoid(glc), glc.new_zeros(()))
        cs = torch.cumsum(log_g, dim=-1)
        diff = cs.unsqueeze(-1) - cs.unsqueeze(-2)
        tril_f = self.tril_bool.to(dtype=q.dtype)
        tril_sf = self.tril_strict.to(dtype=q.dtype)
        g_mat = torch.exp(torch.where(self.tril_bool, diff, diff.new_zeros(()))) * tril_f
        g_pref = torch.exp(cs)
        g_end = torch.exp(cs[..., -1:] - cs)
        g_tot = torch.exp(cs[..., -1])

        kk = torch.matmul(kc, kc.transpose(-1, -2))
        m_strict = bec.unsqueeze(-1) * (g_mat * tril_sf) * kk
        l_mat = self.eye_c.to(dtype=q.dtype) + m_strict
        w_rhs = bec.unsqueeze(-1) * vc
        p_rhs = (bec * g_pref).unsqueeze(-1) * kc
        wp = torch.linalg.solve_triangular(l_mat, torch.cat([w_rhs, p_rhs], dim=-1), upper=False, unitriangular=True)
        w_all, p_all = wp[..., :d_k], wp[..., d_k:]

        a_qk = torch.matmul(qc, kc.transpose(-1, -2)) * g_mat
        q_g = qc * g_pref.unsqueeze(-1)
        k_end = kc * g_end.unsqueeze(-1)

        s_prev = s_init
        outs_c: list[torch.Tensor] = []
        for ci in range(n_c):
            u_c = w_all[:, ci] - torch.matmul(p_all[:, ci], s_prev)
            o_c = torch.matmul(q_g[:, ci], s_prev) + torch.matmul(a_qk[:, ci], u_c)
            s_hat_last = g_tot[:, ci].view(b, h_r, 1, 1) * s_prev + torch.matmul(
                k_end[:, ci].transpose(-1, -2), u_c
            )
            s_prev = _apply_rot_state(s_hat_last, exit_angles[:, ci])
            outs_c.append(o_c)

        out_full = torch.cat(outs_c, dim=2).transpose(1, 2).reshape(b, n_c * c_sz, h_r, d_k)
        return out_full[:, :t_len], s_prev

    def forward(
        self,
        hidden: torch.Tensor,
        valid_tok: torch.Tensor,
        s_rot_init: torch.Tensor | None = None,
        s_delta_init: torch.Tensor | None = None,
        eager_reference: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        enforce_strict_fp32()
        b, t_len, _ = hidden.shape
        dev = hidden.device
        dtype = hidden.dtype
        v_f = valid_tok.unsqueeze(-1).to(dtype=dtype)
        v_mask = valid_tok.unsqueeze(-1)

        x_in = self.ln1(hidden * v_f) * v_f
        x_gate = x_in * torch.rsqrt(x_in.pow(2).mean(dim=-1, keepdim=True) + 1e-6)

        # Branch A: Active Low-Freq SO(2) + Compact-WY
        q_r = F.normalize(self.rot_wq(x_in).view(b, t_len, self.h_rot, self.d_rot_head), p=2, dim=-1, eps=1e-6)
        k_r = F.normalize(self.rot_wk(x_in).view(b, t_len, self.h_rot, self.d_rot_head), p=2, dim=-1, eps=1e-6)
        v_r = self.rot_wv(x_in).view(b, t_len, self.h_rot, self.d_rot_head)
        g_r_pre, b_r_pre = self._rot_gate_logits(x_gate)
        beta_r = torch.where(v_mask, torch.sigmoid(b_r_pre), b_r_pre.new_zeros(()))
        q_r = q_r * v_mask.unsqueeze(-1).to(dtype=dtype)
        k_r = k_r * v_mask.unsqueeze(-1).to(dtype=dtype)
        v_r = v_r * v_mask.unsqueeze(-1).to(dtype=dtype)

        s_rot_0 = (
            torch.zeros((b, self.h_rot, self.d_rot_head, self.d_rot_head), device=dev, dtype=dtype)
            if s_rot_init is None
            else s_rot_init
        )
        y_rot_4d, s_rot_next = self._forward_rot_branch(
            q_r, k_r, v_r, g_r_pre, beta_r, valid_tok, s_rot_0, eager_reference=eager_reference
        )

        # Branch B: Parallel Fast Delta-Rule Associative Mixer
        q_d = F.normalize(self.delta_wq(x_in).view(b, t_len, self.h_delta, self.d_k_delta), p=2, dim=-1, eps=1e-6)
        k_d = F.normalize(self.delta_wk(x_in).view(b, t_len, self.h_delta, self.d_k_delta), p=2, dim=-1, eps=1e-6)
        v_d = self.delta_wv(x_in).view(b, t_len, self.h_delta, self.d_k_delta)
        a_d_pre, b_d_pre = self._delta_gate_logits(x_gate)
        alpha_d = torch.where(v_mask, torch.sigmoid(a_d_pre), a_d_pre.new_ones(()))
        beta_d = torch.where(v_mask, 2.0 * torch.sigmoid(b_d_pre), b_d_pre.new_zeros(()))
        q_d = q_d * v_mask.unsqueeze(-1).to(dtype=dtype)
        k_d = k_d * v_mask.unsqueeze(-1).to(dtype=dtype)
        v_d = v_d * v_mask.unsqueeze(-1).to(dtype=dtype)

        s_delta_0 = (
            torch.zeros((b, self.h_delta, self.d_k_delta, self.d_k_delta), device=dev, dtype=dtype)
            if s_delta_init is None
            else s_delta_init
        )
        if t_len == 1 or eager_reference:
            y_delta_4d, s_delta_next = self.forward_delta_recurrent(
                q_d, k_d, v_d, alpha_d, beta_d, valid_tok, s_delta_0
            )
        else:
            y_delta_4d, s_delta_next = self._chunked_delta_wy(
                q_d, k_d, v_d, a_d_pre, beta_d, valid_tok, s_delta_0
            )

        y_rot_flat = y_rot_4d.reshape(b, t_len, self.h_rot * self.d_rot_head)
        y_delta_flat = y_delta_4d.reshape(b, t_len, self.h_delta * self.d_k_delta)

        self._last_alpha_preact = a_d_pre
        self._last_beta_preact = b_d_pre
        self._last_alpha = alpha_d
        self._last_beta = beta_d
        self._last_y_delta = y_delta_flat
        self._last_y_rot = y_rot_flat

        fused = torch.cat([self.ln_rot(y_rot_flat), self.ln_delta(y_delta_flat)], dim=-1)
        h_mid = (hidden + self.o_proj(fused)) * v_f
        g_ff, u_ff = self.ff1(self.ln2(h_mid)).chunk(2, dim=-1)
        h_out = (h_mid + self.ff2(F.silu(g_ff) * u_ff)) * v_f
        return h_out, s_rot_next, s_delta_next


class IMMPureLM_v1_39(nn.Module):
    """IMM v1.39 Pure O(1)-State Token LM: ConvRing6 -> (Hybrid L0 || L1 SPD8 Cabinet) -> Tied LN Head + F13 Buffer."""

    def __init__(
        self,
        tier_name: str = "M_1M",
        vocab_size: int = VOCAB_SIZE,
        gates: dict[str, Any] | None = None,
        l1_scale: float = 0.50,
    ) -> None:
        super().__init__()
        self.tier_name = str(tier_name)
        g = load_v136_gates() if gates is None else gates
        tcfg = V139_TIERS[self.tier_name]
        self.d_model = int(tcfg["d_model"])
        self.h_rot = int(tcfg["H_rot"])
        self.d_rot_head = int(tcfg["d_rot_head"])
        self.h_delta = int(tcfg["H_delta"])
        self.d_k_delta = int(tcfg["d_k_delta"])
        self.h_cab = int(tcfg["H_cab"])
        self.l_cab = 1
        self.block_size = 1
        self.vocab_size = int(vocab_size)
        self.l1_scale = float(l1_scale)
        self.use_grad_ckpt = False
        self.lm_scale = 8.0 / math.sqrt(float(self.d_model))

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

        # F13 Stationary-Mean L0 Reload Buffers
        self.register_buffer("stationary_mean_l0", torch.zeros(self.d_model, dtype=torch.float32))
        self.register_buffer("stationary_mean_srot", torch.zeros(self.h_rot, self.d_rot_head, dtype=torch.float32))
        self.register_buffer("_stationary_ema_steps", torch.zeros((), dtype=torch.long))

        self._last_a_t: torch.Tensor | None = None
        self._last_a_mean: torch.Tensor = torch.zeros(())
        self._last_lam_T: torch.Tensor | None = None
        self._init_v139_weights()

    def _init_v139_weights(self) -> None:
        _init_weights(self)
        with torch.no_grad():
            nn.init.normal_(self.emb.weight, mean=0.0, std=0.08)
            self.emb.weight[PAD_ID].zero_()
        self.l0.post_init_l0()
        l1_layer = self.layers[0]
        assert isinstance(l1_layer, IMMDualSpeedTokenLayerV138)
        l1_layer.post_init_layer()
        with torch.no_grad():
            l1_layer.out_proj_lie.weight.mul_(0.75)
            l1_layer.out_proj_kv.weight.mul_(0.75)
            if l1_layer.ff2 is not None:
                l1_layer.ff2.weight.mul_(0.75)
            self.l0_proj.weight.copy_(torch.eye(self.d_model, dtype=self.l0_proj.weight.dtype))
            self.stem_proj.weight.zero_()

    def _run_l1(
        self,
        h_in: torch.Tensor,
        valid_tok: torch.Tensor,
        prefix_states: list[tuple[torch.Tensor, ...]] | None = None,
        eager_reference: bool = False,
        ckpt_stride: int | None = None,
    ) -> tuple[torch.Tensor, list[tuple[torch.Tensor, ...]], torch.Tensor]:
        l1_layer = self.layers[0]
        assert isinstance(l1_layer, IMMDualSpeedTokenLayerV138)
        init_st = None if prefix_states is None else prefix_states[0]
        h_l1, st_l1 = l1_layer(
            h_in,
            valid_tok,
            init_state=init_st,
            eager_reference=eager_reference,
            ckpt_stride=ckpt_stride,
        )
        self._last_a_t = l1_layer._last_a_t
        self._last_a_mean = l1_layer._last_a_mean
        self._last_lam_T = l1_layer._last_lam_T
        return h_l1, [st_l1], l1_layer._last_a_mean

    def _compute_logits(self, h_l1: torch.Tensor, h_l0: torch.Tensor, h_stem: torch.Tensor) -> torch.Tensor:
        h_comb = (
            self.l1_scale * self.ln_out(h_l1)
            + _fp64_linear(self.ln_l0(h_l0), self.l0_proj)
            + _fp64_linear(self.ln_stem(h_stem), self.stem_proj)
        )
        return _fp64_tied_logits(h_comb, self.emb.weight, self.lm_scale)

    def forward_lm(
        self,
        input_ids: torch.Tensor,
        eager_reference: bool = False,
        ckpt_stride: int | None = None,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        enforce_strict_fp32()
        valid_tok = input_ids != PAD_ID
        emb_seq = self.emb(input_ids) * valid_tok.unsqueeze(-1).to(dtype=self.emb.weight.dtype)
        h_stem = self.stem(emb_seq, valid_tok)
        h_l0, s_rot, s_delta = self.l0(
            h_stem, valid_tok, s_rot_init=None, s_delta_init=None, eager_reference=eager_reference
        )
        h_l1, next_states, a_mean = self._run_l1(
            h_stem,
            valid_tok,
            prefix_states=None,
            eager_reference=eager_reference,
            ckpt_stride=ckpt_stride,
        )
        if self.training:
            with torch.no_grad():
                vf = valid_tok.to(dtype=h_l0.dtype)
                denom = vf.sum() + 1e-6
                cur_l0_mean = (h_l0 * vf.unsqueeze(-1)).sum(dim=(0, 1)) / denom
                cur_srot_diag = torch.diagonal(s_rot, dim1=-2, dim2=-1).mean(dim=0)
                if int(self._stationary_ema_steps.item()) == 0:
                    self.stationary_mean_l0.copy_(cur_l0_mean)
                    self.stationary_mean_srot.copy_(cur_srot_diag)
                else:
                    self.stationary_mean_l0.mul_(0.99).add_(cur_l0_mean, alpha=0.01)
                    self.stationary_mean_srot.mul_(0.99).add_(cur_srot_diag, alpha=0.01)
                self._stationary_ema_steps.add_(1)

        logits = self._compute_logits(h_l1, h_l0, h_stem)
        return logits, {
            "h_out": h_l1,
            "h_l0": h_l0,
            "s_rot": s_rot,
            "s_delta": s_delta,
            "valid_blk": valid_tok,
            "next_states": next_states,
            "a_mean": a_mean,
        }

    @torch.no_grad()
    def encode_prefix(
        self,
        prefix_ids: torch.Tensor,
        compute_lm_loss: bool | None = None,
        eager_reference: bool = False,
    ) -> dict[str, Any]:
        del compute_lm_loss
        enforce_strict_fp32()
        valid_tok = prefix_ids != PAD_ID
        emb_seq = self.emb(prefix_ids) * valid_tok.unsqueeze(-1).to(dtype=self.emb.weight.dtype)
        h_stem, conv_ring = self.stem.forward_with_state(emb_seq, valid_tok)
        h_l0, s_rot, s_delta = self.l0(
            h_stem, valid_tok, s_rot_init=None, s_delta_init=None, eager_reference=eager_reference
        )
        h_l1, next_states, a_mean = self._run_l1(
            h_stem, valid_tok, prefix_states=None, eager_reference=eager_reference
        )
        return {
            "arm": "IMM-PureLM-v1.39",
            "tier_name": self.tier_name,
            "batch_size": int(prefix_ids.shape[0]),
            "step_count": int(prefix_ids.shape[1]),
            "conv_ring": conv_ring,
            "s_rot": s_rot,
            "s_delta": s_delta,
            "layer_states": next_states,
            "h_l1_last": h_l1[:, -1, :],
            "h_l0_last": h_l0[:, -1, :],
            "h_stem_last": h_stem[:, -1, :],
            "a_mean": a_mean,
        }

    @torch.no_grad()
    def o1_state_tensors(self, prefix_ids: torch.Tensor) -> list[torch.Tensor]:
        st = self.encode_prefix(prefix_ids)
        tensors: list[torch.Tensor] = [st["conv_ring"], st["s_rot"], st["s_delta"]]
        for l_state in st["layer_states"]:
            for t in l_state:
                tensors.append(t)
        return tensors

    @torch.no_grad()
    def advance_session(
        self,
        state: dict[str, Any],
        turn_ids: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        """Advance persistent O(1) session state across new token sequence turn_ids [B, T]."""
        enforce_strict_fp32()
        b, t_len = turn_ids.shape
        valid_tok = turn_ids != PAD_ID
        emb_seq = self.emb(turn_ids) * valid_tok.unsqueeze(-1).to(dtype=self.emb.weight.dtype)
        v_f = valid_tok.unsqueeze(-1).to(dtype=emb_seq.dtype)

        conv_ring = state["conv_ring"]
        x_in = self.stem.ln1(emb_seq * v_f) * v_f
        x_pad = torch.cat([conv_ring, x_in.transpose(1, 2)], dim=2)
        c1 = self.stem.dw_conv1(x_pad[:, :, 4:]).transpose(1, 2)
        c2 = self.stem.dw_conv2(x_pad[:, :, 2:]).transpose(1, 2)
        c3 = self.stem.dw_conv3(x_pad).transpose(1, 2)
        gate = torch.sigmoid(_fp64_linear(x_in, self.stem.pw_gate))
        h_stem = (emb_seq * v_f + gate * _fp64_linear(F.gelu(c1 + c2 + c3), self.stem.pw_proj)) * v_f
        new_conv_ring = x_pad[:, :, -6:]

        h_l0, new_s_rot, new_s_delta = self.l0(
            h_stem, valid_tok, s_rot_init=state["s_rot"], s_delta_init=state["s_delta"]
        )
        h_l1, new_layer_states, a_mean = self._run_l1(
            h_stem, valid_tok, prefix_states=state["layer_states"], eager_reference=False
        )
        logits = self._compute_logits(h_l1, h_l0, h_stem)
        next_state: dict[str, Any] = {
            "arm": "IMM-PureLM-v1.39",
            "tier_name": self.tier_name,
            "batch_size": int(b),
            "step_count": int(state.get("step_count", 0)) + int(t_len),
            "conv_ring": new_conv_ring.clone(),
            "s_rot": new_s_rot.clone(),
            "s_delta": new_s_delta.clone(),
            "layer_states": tuple(tuple(t.clone() for t in ls) for ls in new_layer_states),
            "h_l1_last": h_l1[:, -1, :].clone(),
            "h_l0_last": h_l0[:, -1, :].clone(),
            "h_stem_last": h_stem[:, -1, :].clone(),
            "a_mean": a_mean,
        }
        return logits, next_state

    @torch.no_grad()
    def next_token_logits_from_session(self, state: dict[str, Any]) -> torch.Tensor:
        return self._compute_logits(state["h_l1_last"], state["h_l0_last"], state["h_stem_last"])

    @torch.no_grad()
    def cold_zero_l0(self, state: dict[str, Any]) -> dict[str, Any]:
        """Wipe L0 conv/rot/delta state and outputs to zeros while keeping L1 SPD8 cabinet intact."""
        return {
            "arm": state.get("arm", "IMM-PureLM-v1.39"),
            "tier_name": state.get("tier_name", self.tier_name),
            "batch_size": int(state["batch_size"]),
            "step_count": int(state.get("step_count", 0)),
            "conv_ring": torch.zeros_like(state["conv_ring"]),
            "s_rot": torch.zeros_like(state["s_rot"]),
            "s_delta": torch.zeros_like(state["s_delta"]),
            "layer_states": [tuple(t.clone() for t in ls) for ls in state["layer_states"]],
            "h_l1_last": state["h_l1_last"].clone(),
            "h_l0_last": torch.zeros_like(state["h_l0_last"]),
            "h_stem_last": torch.zeros_like(state["h_stem_last"]),
            "a_mean": state.get("a_mean", torch.zeros(())),
        }

    @torch.no_grad()
    def reset_l0_with_stationary_mean(self, state: dict[str, Any]) -> dict[str, Any]:
        """Wipe L0 conv/rot/delta state and reload stationary_mean_l0/srot while keeping L1 SPD8 cabinet intact."""
        b = int(state["h_l0_last"].shape[0])
        dev = state["h_l0_last"].device
        s_rot_reload = (
            torch.diag_embed(self.stationary_mean_srot.to(device=dev))
            .unsqueeze(0)
            .expand(b, -1, -1, -1)
            .clone()
        )
        h_l0_reload = self.stationary_mean_l0.to(device=dev).unsqueeze(0).expand(b, -1).clone()
        return {
            "arm": state.get("arm", "IMM-PureLM-v1.39"),
            "tier_name": state.get("tier_name", self.tier_name),
            "batch_size": int(state["batch_size"]),
            "step_count": int(state.get("step_count", 0)),
            "conv_ring": torch.zeros_like(state["conv_ring"]),
            "s_rot": s_rot_reload,
            "s_delta": torch.zeros_like(state["s_delta"]),
            "layer_states": [tuple(t.clone() for t in ls) for ls in state["layer_states"]],
            "h_l1_last": state["h_l1_last"].clone(),
            "h_l0_last": h_l0_reload,
            "h_stem_last": torch.zeros_like(state["h_stem_last"]),
            "a_mean": state.get("a_mean", torch.zeros(())),
        }

    @torch.no_grad()
    def generate(
        self,
        prompt_ids: torch.Tensor,
        max_new_tokens: int,
        eos_token_id: int | None = EOS_ID,
        temperature: float = 0.0,
        top_p: float = 1.0,
        generator: torch.Generator | None = None,
        return_logits: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        enforce_strict_fp32()
        b, _ = prompt_ids.shape
        dev = prompt_ids.device
        st = self.encode_prefix(prompt_ids)
        conv_ring = st["conv_ring"]
        s_rot = st["s_rot"]
        s_delta = st["s_delta"]
        layer_states = st["layer_states"]
        cur_h_l1 = st["h_l1_last"]
        cur_h_l0 = st["h_l0_last"]
        cur_h_stem = st["h_stem_last"]

        generated: list[torch.Tensor] = []
        step_logits_list: list[torch.Tensor] = []
        finished = torch.zeros(b, dtype=torch.bool, device=dev)

        for step_idx in range(int(max_new_tokens)):
            step_logits = self._compute_logits(cur_h_l1, cur_h_l0, cur_h_stem)
            if return_logits:
                step_logits_list.append(step_logits)
            next_tok = sample_next_token(step_logits, temperature=temperature, top_p=top_p, generator=generator)
            if eos_token_id is not None:
                next_tok = torch.where(finished.unsqueeze(-1), next_tok.new_full((), int(eos_token_id)), next_tok)
                finished = finished | (next_tok.squeeze(-1) == int(eos_token_id))
            generated.append(next_tok)
            if eos_token_id is not None and (not return_logits) and bool(finished.all()):
                break
            if step_idx + 1 < int(max_new_tokens):
                v_next = next_tok != PAD_ID
                emb_next = self.emb(next_tok) * v_next.unsqueeze(-1).to(dtype=self.emb.weight.dtype)
                h_stem_n, conv_ring = self.stem.step(emb_next, v_next, conv_ring)
                h_l0_n, s_rot, s_delta = self.l0(
                    h_stem_n, v_next, s_rot_init=s_rot, s_delta_init=s_delta
                )
                h_l1_n, layer_states, _ = self._run_l1(
                    h_stem_n, v_next, prefix_states=layer_states, eager_reference=False
                )
                cur_h_l1 = h_l1_n[:, 0, :]
                cur_h_l0 = h_l0_n[:, 0, :]
                cur_h_stem = h_stem_n[:, 0, :]

        out_ids = torch.cat([prompt_ids] + generated, dim=1) if generated else prompt_ids
        if return_logits:
            lg_stack = (
                torch.stack(step_logits_list, dim=1)
                if step_logits_list
                else torch.empty(b, 0, self.vocab_size, device=dev)
            )
            return out_ids, lg_stack
        return out_ids

    @staticmethod
    def _clone_cpu_obj(obj: Any) -> Any:
        if isinstance(obj, torch.Tensor):
            return obj.clone().cpu().contiguous()
        if isinstance(obj, tuple):
            return tuple(IMMPureLM_v1_39._clone_cpu_obj(x) for x in obj)
        if isinstance(obj, list):
            return [IMMPureLM_v1_39._clone_cpu_obj(x) for x in obj]
        if isinstance(obj, dict):
            return {k: IMMPureLM_v1_39._clone_cpu_obj(v) for k, v in obj.items()}
        return obj

    @staticmethod
    def _move_to_device(obj: Any, device: torch.device | str) -> Any:
        if isinstance(obj, torch.Tensor):
            return obj.to(device=device).contiguous()
        if isinstance(obj, tuple):
            return tuple(IMMPureLM_v1_39._move_to_device(x, device) for x in obj)
        if isinstance(obj, list):
            return [IMMPureLM_v1_39._move_to_device(x, device) for x in obj]
        if isinstance(obj, dict):
            return {k: IMMPureLM_v1_39._move_to_device(v, device) for k, v in obj.items()}
        return obj

    def save_session(self, state_bundle: dict[str, Any], path: pathlib.Path | str) -> int:
        """Atomically serialize a bit-exact O(1) session state_bundle to disk; return file bytes."""
        out_p = pathlib.Path(path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        payload = self._clone_cpu_obj(state_bundle)
        payload["schema"] = "imm_v1_39_session_v1"
        payload["signed_by_model"] = SIGNED_BY_MODEL
        payload["expected_tier"] = self.tier_name
        tmp = out_p.with_name(f".{out_p.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
        try:
            with tmp.open("wb") as fh:
                torch.save(payload, fh)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp, out_p)
        except Exception:
            if tmp.exists():
                tmp.unlink(missing_ok=True)
            raise
        return int(out_p.stat().st_size)

    def load_session(self, path: pathlib.Path | str, device: torch.device | str = "cpu") -> dict[str, Any]:
        """Load a persisted session state_bundle onto target device and verify tier parity."""
        payload = torch.load(pathlib.Path(path), map_location="cpu", weights_only=True)
        if str(payload.get("expected_tier")) != self.tier_name:
            raise ValueError(
                f"Session tier mismatch: file={payload.get('expected_tier')} model={self.tier_name}"
            )
        return self._move_to_device(payload, device)


def save_session(model: IMMPureLM_v1_39, state_bundle: dict[str, Any], path: pathlib.Path | str) -> int:
    return model.save_session(state_bundle, path)


def load_session(model: IMMPureLM_v1_39, path: pathlib.Path | str, device: torch.device | str = "cpu") -> dict[str, Any]:
    return model.load_session(path, device=device)


def build_mup_optimizer_v1_39(
    model: nn.Module,
    lr_base: float,
    weight_decay: float = 0.01,
) -> torch.optim.AdamW:
    """Build Exact C3 muP AdamW for IMM v1.39 (1/m_ff on l0.ff2.weight, 1/m_d on delta gates & o_proj, L1 muP)."""
    opt = build_mup_optimizer_v136(model, lr_base=lr_base, weight_decay=weight_decay)
    if not isinstance(model, IMMPureLM_v1_39):
        return opt

    d_model = int(model.d_model)
    m_d = float(d_model) / 64.0
    lr_matrix = float(lr_base) / m_d
    ff2_w = model.l0.ff2.weight
    fan_in_ff2 = float(ff2_w.shape[1])
    lr_ff2 = float(lr_base) * ((BASE_S250K_L0_FF / fan_in_ff2) if d_model > 64 else 1.0)

    special_lrs: dict[int, tuple[nn.Parameter, float, float]] = {
        id(ff2_w): (ff2_w, lr_ff2, float(weight_decay)),
    }
    m_d_params = (
        model.l0.delta_w_alpha.weight,
        model.l0.delta_w_beta.weight,
        model.l0.rot_w_gamma.weight,
        model.l0.rot_w_beta.weight,
        model.l0.o_proj.weight,
        model.l0.ff1.weight,
        model.l0.delta_wq.weight,
        model.l0.delta_wk.weight,
        model.l0.delta_wv.weight,
        model.l0.rot_wq.weight,
        model.l0.rot_wk.weight,
        model.l0.rot_wv.weight,
    )
    for p in m_d_params:
        special_lrs[id(p)] = (p, lr_matrix, float(weight_decay))

    for grp in opt.param_groups:
        grp["params"] = [p for p in grp["params"] if id(p) not in special_lrs]
    opt.param_groups = [g for g in opt.param_groups if g["params"]]

    grouped: dict[tuple[float, float], list[nn.Parameter]] = {}
    for _, (p, lr_v, wd_v) in special_lrs.items():
        if not p.requires_grad:
            continue
        key = (float(lr_v), float(wd_v))
        if key not in grouped:
            grouped[key] = []
        grouped[key].append(p)
    for (lr_v, wd_v), ps in grouped.items():
        opt.add_param_group({"params": ps, "lr": lr_v, "weight_decay": wd_v})
    return opt


def check_ast_zero_scaffold_v139_models() -> dict[str, Any]:
    """AST-scan models_1_39.py for banned ops (clamp/min/max/round/floor/masked_fill/logdet/slogdet/detach)."""
    src_path = pathlib.Path(__file__).resolve()
    src = src_path.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=src_path.name)

    forbidden_attrs = {
        "clamp", "clamp_", "clamp_min", "clamp_min_", "clamp_max", "clamp_max_",
        "logdet", "slogdet", "masked_fill", "masked_fill_", "detach", "detach_",
        "round", "floor", "ceil", "trunc", "argmax",
    }
    forbidden_calls = {"min", "max", "round", "floor", "ceil", "trunc"}
    violations: list[str] = []
    for node in ast.walk(tree):
        ln = getattr(node, "lineno", 0)
        if isinstance(node, ast.Attribute) and node.attr in forbidden_attrs:
            violations.append(f"line {ln}: forbidden .{node.attr}")
        elif isinstance(node, ast.Name) and node.id in forbidden_calls:
            violations.append(f"line {ln}: forbidden builtin {node.id}")
    return {"passed": len(violations) == 0, "violations": violations, "violation_count": len(violations)}


def build_v139_model(
    tier_name: str = "M_1M",
    device: torch.device | str = "cpu",
    vocab_size: int = VOCAB_SIZE,
    enforce_band: bool = True,
) -> IMMPureLM_v1_39:
    """Instantiate IMMPureLM_v1_39 and verify strict iso-param band & d_ff >= 64."""
    enforce_strict_fp32()
    tcfg = V139_TIERS[tier_name]
    mod = IMMPureLM_v1_39(tier_name=tier_name, vocab_size=vocab_size).to(device)
    if enforce_band:
        band = tuple(int(x) for x in tcfg["band"])
        assert_model_parity_v136(
            mod,
            f"{tier_name}/IMM-PureLM-v1.39",
            param_band=(band[0], band[1]),
            d_ff_floor=64,
            d_ff_kv_floor=32,
        )
    return mod


__all__ = [
    "BASE_S250K_L0_FF",
    "HybridL0DeltaRotationalLayer",
    "IMMPureLM_v1_39",
    "V139_TIERS",
    "active_non_emb_params",
    "apply_vram_fraction_from_env",
    "build_mup_optimizer_v1_39",
    "build_v139_model",
    "check_ast_zero_scaffold_v139_models",
    "enforce_strict_fp32",
    "load_session",
    "save_session",
]
