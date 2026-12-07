"""Stage 1.24 Ringless Gated-Decay Stacked Cabinet Models (Zero-Scaffold, muP, IEEE FP32)."""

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
    from imm_kernels.persistent_cabinet_v124_cuda import (
        D_STATE,
        K_CAB,
        K_STAGES,
        enforce_strict_fp32,
        persistent_cabinet_v124_autograd,
        reference_cabinet_v124_rollout,
    )

    HAS_V124_KERNEL = True
except ImportError:
    D_STATE = 32
    K_STAGES = 8
    K_CAB = 8
    HAS_V124_KERNEL = False

    def enforce_strict_fp32() -> None:
        """Enforce strict IEEE FP32 across CUDA matmul and cuDNN convolutions."""
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

    persistent_cabinet_v124_autograd = None  # type: ignore[assignment]

    def reference_cabinet_v124_rollout(
        v_seq: torch.Tensor,
        v0_seq: torch.Tensor,
        alpha: torch.Tensor,
        erase_logit: torch.Tensor,
        p_anc: torch.Tensor,
        c_cb: torch.Tensor,
        p_cb: torch.Tensor,
        phi: torch.Tensor,
        psi: torch.Tensor,
        beta: torch.Tensor,
        route: torch.Tensor,
        q_read: torch.Tensor,
        valid_blk: torch.Tensor,
        torus_theta: torch.Tensor,
        g_roots: torch.Tensor,
        w_xattn_q: torch.Tensor,
        w_xattn_k: torch.Tensor,
        w_xattn_v: torch.Tensor,
        gamma_attn: torch.Tensor,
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
        """CPU placeholder reference matching v1.24 API shapes until persistent_cabinet_v124_cuda lands."""
        del erase_logit, c_cb, p_cb, phi, psi, torus_theta, g_roots, w_xattn_q, w_xattn_k, w_xattn_v, gamma_attn, lambda_eq, ckpt_stride
        b, h, t_len, d = v_seq.shape
        k_cab = route.shape[-1]
        k_st = alpha.shape[-1]
        dev, dt = v_seq.device, v_seq.dtype
        if init_state is None:
            mu_slots = torch.zeros(b, h, k_cab, k_st, device=dev, dtype=dt)
            lam_slots = torch.eye(k_st, device=dev, dtype=dt).view(1, 1, 1, k_st, k_st).expand(b, h, k_cab, k_st, k_st).clone() * float(gamma_prior)
            v_slots = torch.zeros(b, h, k_cab, d, device=dev, dtype=dt)
        else:
            mu_slots, lam_slots, v_slots = init_state[0].clone(), init_state[1].clone(), init_state[2].clone()

        tq_s = torch.sigmoid(theta_q).view(1, h, 1, k_st)
        v_outs, v_preds, mu_outs, lam_outs = [], [], [], []
        for t in range(t_len):
            vt = valid_blk[:, t].view(b, 1, 1).to(dtype=dt)
            bt = beta[:, :, t].unsqueeze(-1) * vt
            rt = route[:, :, t]
            qr = q_read[:, :, t]
            a_t = alpha[:, :, t] * tq_s.squeeze(2)
            v_pred_t = torch.einsum("bhkd,bhk->bhd", v_slots, qr) + 0.05 * v0_seq[:, :, t]
            v_cand = torch.einsum("bhk,bhkd->bhkd", rt * bt, v_seq[:, :, t].unsqueeze(2) - v_slots)
            v_slots_new = v_slots + v_cand * vt.unsqueeze(-1)
            mu_cand = torch.einsum("bhk,bhs->bhks", rt * bt, a_t) + torch.einsum("bhk,bhkd,bhd->bhks", rt * bt, p_anc[:, :, t], v_seq[:, :, t]) * 0.05
            mu_slots_new = (1.0 - rt.unsqueeze(-1) * bt.unsqueeze(-1) * 0.25) * mu_slots + mu_cand * vt.unsqueeze(-1)
            lam_diag_base = float(gamma_prior) + float(damping) + rt.unsqueeze(-1) * bt.unsqueeze(-1) * (1.0 - a_t.unsqueeze(2) * 0.1)
            eye_k = torch.eye(k_st, device=dev, dtype=dt).view(1, 1, 1, k_st, k_st)
            lam_slots_new = (1.0 - rt.unsqueeze(-1).unsqueeze(-1) * bt.unsqueeze(-1).unsqueeze(-1) * 0.1) * lam_slots + torch.diag_embed(lam_diag_base) * 0.1 + float(damping) * eye_k
            v_slots = torch.where(valid_blk[:, t].view(b, 1, 1, 1), v_slots_new, v_slots)
            mu_slots = torch.where(valid_blk[:, t].view(b, 1, 1, 1), mu_slots_new, mu_slots)
            lam_slots = torch.where(valid_blk[:, t].view(b, 1, 1, 1, 1), lam_slots_new, lam_slots)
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


from imm_v1_11_1_stress.models import N_OPS, N_STATES, _init_weights, cayley_so
from imm_v1_11_1_stress.stats_utils import active_non_emb_params
from imm_v1_11_1_stress.worlds_stress import PAD as STRESS_PAD, VOCAB_SIZE as STRESS_VOCAB_SIZE
from imm_v1_19_ext.datasets_1_19 import PAD_ID, ROOMS, VOCAB_SIZE

enforce_strict_fp32()


def compute_o1_state_bytes_v124(h_cab: int, l_cab: int = 3) -> int:
    """Exact per-stream O(1) recurrent state bytes for L_cab x H_cab ringless v1.24 cabinets."""
    per_head_floats = K_CAB * K_STAGES + K_CAB * K_STAGES * K_STAGES + K_CAB * D_STATE
    return int(int(l_cab) * int(h_cab) * 4 * per_head_floats)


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


class ShiftInvTrunkCoreV124(nn.Module):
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


def _encode_clauses_core(emb: nn.Embedding, trunk: ShiftInvTrunkCoreV124, stream_tokens: torch.Tensor) -> torch.Tensor:
    b, k, l = stream_tokens.shape
    d = emb.embedding_dim
    hidden = emb(stream_tokens).view(b * k, l, d)
    is_pad = (stream_tokens == STRESS_PAD).view(b * k, l)
    return trunk(hidden, is_pad).view(b, k, d)


class IMMStackedCabinetLayerV124(nn.Module):
    """Ringless J2 persistent cabinet layer with content-addressed smooth softmax routing & muP beta=s_t^2."""

    def __init__(
        self,
        d_model: int,
        h_cab: int,
        ff_dim: int,
        k_stages: int = K_STAGES,
        k_cab: int = K_CAB,
        theta_q_init: float = 4.0,
        b_beta_init: float = -0.70,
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
        self.gamma_prior = float(gamma_prior)
        self.lambda_eq = float(lambda_eq)
        self.damping = float(damping)
        self.ckpt_stride = int(ckpt_stride)

        self.ln_in = nn.LayerNorm(self.d_model)
        self.w_state = nn.Linear(self.d_model, self.h_cab * D_STATE, bias=False)
        self.ln_state = HeadLayerNorm(self.h_cab, D_STATE)
        self.w_act = nn.Linear(self.d_model, self.h_cab * D_STATE, bias=False)
        self.ln_act = HeadLayerNorm(self.h_cab, D_STATE)

        # J2 ringless algebraic cabinet parameters [H_cab, ...]
        self.base_skew = nn.Parameter(torch.zeros(self.h_cab, N_OPS, D_STATE, D_STATE))
        self.w_base = HeadLinear(self.h_cab, D_STATE, N_OPS, bias=True)
        self.torus_theta = nn.Parameter(torch.zeros(self.h_cab, 4, 16))
        self.root_skew = nn.Parameter(torch.zeros(self.h_cab, 4, D_STATE, D_STATE))
        self.w_gate = HeadLinear(self.h_cab, D_STATE, self.k_stages, bias=True)
        self.w_erase = HeadLinear(self.h_cab, D_STATE, self.k_stages, bias=True)
        self.anchor_bank = nn.Parameter(torch.zeros(self.h_cab, N_OPS, self.k_stages, D_STATE))
        self.w_anchor = HeadLinear(self.h_cab, D_STATE, N_OPS, bias=True)

        # Content-addressed smooth softmax write-routing & read-querying against normalized drawer_keys [H, 8, 32]
        self.drawer_keys = nn.Parameter(torch.empty(self.h_cab, self.k_cab, D_STATE))
        self.log_temp = nn.Parameter(torch.zeros(self.h_cab))
        self.w_route = HeadLinear(self.h_cab, D_STATE, D_STATE, bias=True)
        self.w_read = HeadLinear(self.h_cab, D_STATE, D_STATE, bias=True)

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

        # muP width-invariant write-hazard gate beta_t = s_t^2 with b_beta = -0.70
        self.w_beta_shared = nn.Parameter(torch.empty(self.d_model, 1))
        self.w_beta_head = nn.Parameter(torch.zeros(self.h_cab, D_STATE))
        self.b_beta = nn.Parameter(torch.full((1,), self.b_beta_init))

        # Project cat([v_out, mu_out, log1p(lam_diag_out)]) (48*H) -> d_model + channel-mixing GELU FFN
        self.out_proj = nn.Linear((D_STATE + 2 * self.k_stages) * self.h_cab, self.d_model, bias=False)
        self.ln_ff = nn.LayerNorm(self.d_model)
        self.ff1 = nn.Linear(self.d_model, int(ff_dim), bias=False)
        self.ff2 = nn.Linear(int(ff_dim), self.d_model, bias=False)

        self._last_aux_mse: torch.Tensor = torch.zeros(())
        self._last_beta: torch.Tensor | None = None
        self._last_beta_preact: torch.Tensor | None = None
        self._last_beta_mean: torch.Tensor = torch.zeros(())
        self._last_lam_slots: torch.Tensor | None = None
        self._last_v_seq: torch.Tensor | None = None
        self._last_u_seq: torch.Tensor | None = None
        self._last_v_out: torch.Tensor | None = None
        self._last_route: torch.Tensor | None = None
        self._last_q_read: torch.Tensor | None = None

    def post_init_layer(self) -> None:
        with torch.no_grad():
            for name, param in self.named_parameters():
                if (
                    name.endswith(".weight")
                    and param.dim() >= 2
                    and "ln" not in name
                    and "skew" not in name
                    and "bank" not in name
                    and "w_beta" not in name
                    and "drawer_keys" not in name
                ):
                    if param.dim() == 2:
                        nn.init.xavier_uniform_(param)
                    elif param.dim() == 3:
                        for h_i in range(param.shape[0]):
                            nn.init.xavier_uniform_(param[h_i])
            nn.init.xavier_uniform_(self.w_xattn_q.view(-1, D_STATE))
            nn.init.xavier_uniform_(self.w_xattn_k.view(-1, self.k_stages))
            nn.init.xavier_uniform_(self.w_xattn_v.view(-1, self.k_stages))
            for h_i in range(self.h_cab):
                nn.init.orthogonal_(self.drawer_keys[h_i])
            self.log_temp.zero_()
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
            nn.init.normal_(self.w_beta_shared, mean=0.0, std=1.0)
            self.w_beta_head.zero_()
            self.b_beta.fill_(self.b_beta_init)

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

    def compute_beta(self, u_seq: torch.Tensor, h_blk: torch.Tensor) -> torch.Tensor:
        h_norm = F.layer_norm(h_blk, (self.d_model,), None, None, 1e-5)
        u_norm = F.layer_norm(u_seq.transpose(1, 2), (self.h_cab, D_STATE), None, None, 1e-5).transpose(1, 2)
        z_shared = (h_norm @ self.w_beta_shared) / math.sqrt(float(self.d_model))
        z_head = torch.einsum("bhtd,hd->bht", u_norm, self.w_beta_head) / math.sqrt(float(D_STATE))
        u_t = z_shared.transpose(1, 2) + z_head - self.b_beta.view(1, 1, 1)
        s_t = 0.5 * (1.0 + u_t * torch.rsqrt(1.0 + u_t * u_t))
        self._last_beta_preact = u_t
        return s_t * s_t

    def compute_routing(self, u_seq: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        k_norm = F.normalize(self.drawer_keys, p=2, dim=-1, eps=1e-6)
        q_w = F.normalize(self.w_route(u_seq), p=2, dim=-1, eps=1e-6)
        q_r = F.normalize(self.w_read(u_seq), p=2, dim=-1, eps=1e-6)
        temp = (1.0 + F.softplus(self.log_temp)).view(1, self.h_cab, 1, 1)
        route = torch.softmax(torch.einsum("bhtd,hkd->bhtk", q_w, k_norm) * temp, dim=-1)
        q_read = torch.softmax(torch.einsum("bhtd,hkd->bhtk", q_r, k_norm) * temp, dim=-1)
        return route, q_read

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

        v_seq, u_seq, _ = self.encode_dual(h_blk, valid_blk)
        self._last_v_seq = v_seq
        self._last_u_seq = u_seq

        base_ops = cayley_so(self.base_skew)
        bw = torch.softmax(self.w_base(u_seq), dim=-1)
        a0 = torch.einsum("bhtr,hrij->bhtij", bw, base_ops)
        v0_seq = torch.einsum("bhtij,bhtj->bhti", a0, v_seq)
        alpha = torch.sigmoid(self.w_gate(u_seq))
        erase_logit = self.w_erase(u_seq)
        aw = torch.softmax(self.w_anchor(u_seq), dim=-1)
        p_anc = torch.einsum("bhtr,hrkd->bhtkd", aw, self.anchor_bank)
        g_roots = self.root_skew - self.root_skew.transpose(-1, -2)

        route, q_read = self.compute_routing(u_seq)
        self._last_route = route
        self._last_q_read = q_read

        pi_m = torch.softmax(self.w_cluster(u_seq), dim=-1)
        c_cb = torch.einsum("bhtm,hmk->bhtk", pi_m, self.C_m)
        p_cb = torch.einsum("bhtm,hmkd->bhtkd", pi_m, self.P_km)

        phi_mat = torch.einsum("hrka,hral->hrkl", self.phi_u, self.phi_v)
        phi_mix = torch.softmax(self.w_phi_mix(u_seq), dim=-1)
        phi = torch.diag_embed(alpha) + torch.einsum("bhtr,hrkl->bhtkl", phi_mix, phi_mat)

        psi_mat = torch.einsum("hrka,hral->hrkl", self.psi_u, self.psi_v)
        psi_mix = torch.softmax(self.w_psi_mix(u_seq), dim=-1)
        psi = torch.einsum("bhtr,hrkl->bhtkl", psi_mix, psi_mat)

        beta = self.compute_beta(u_seq, h_blk)
        self._last_beta = beta
        if bool(valid_blk.any()):
            beta_mean = beta.transpose(1, 2)[valid_blk].mean()
        else:
            beta_mean = h_blk.new_zeros(())
        self._last_beta_mean = beta_mean

        if (not eager_reference) and v_seq.is_cuda:
            if persistent_cabinet_v124_autograd is None:
                raise RuntimeError("imm_kernels.persistent_cabinet_v124_cuda unavailable on CUDA")
            out_cab = persistent_cabinet_v124_autograd(
                v_seq,
                v0_seq,
                alpha,
                erase_logit,
                p_anc,
                c_cb,
                p_cb,
                phi,
                psi,
                beta,
                route,
                q_read,
                valid_blk,
                self.torus_theta,
                g_roots,
                self.w_xattn_q,
                self.w_xattn_k,
                self.w_xattn_v,
                self.gamma_attn,
                self.theta_q,
                init_state=init_state,
                gamma_prior=self.gamma_prior,
                lambda_eq=self.lambda_eq,
                damping=self.damping,
                ckpt_stride=stride,
            )
        else:
            out_cab = reference_cabinet_v124_rollout(
                v_seq,
                v0_seq,
                alpha,
                erase_logit,
                p_anc,
                c_cb,
                p_cb,
                phi,
                psi,
                beta,
                route,
                q_read,
                valid_blk,
                self.torus_theta,
                g_roots,
                self.w_xattn_q,
                self.w_xattn_k,
                self.w_xattn_v,
                self.gamma_attn,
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
                    v_seq.transpose(1, 2)[:, 1:].detach()[valid_trans],
                )
            else:
                self._last_aux_mse = h_blk.new_zeros(())
        else:
            self._last_aux_mse = h_blk.new_zeros(())

        cat_feat = torch.cat([v_out, mu_out, torch.log1p(F.relu(lam_diag_out))], dim=-1)
        cab_flat = cat_feat.transpose(1, 2).reshape(b, t_len, (D_STATE + 2 * self.k_stages) * self.h_cab)
        h_mid = h_blk + self.out_proj(cab_flat) * v_f
        h_out = h_mid + self.ff2(F.gelu(self.ff1(self.ln_ff(h_mid)))) * v_f
        return h_out, (mu_slots_T, lam_slots_T, v_slots_T)


class IMMStackedV124Model(nn.Module):
    """IMM-v124: L_cab stacked ringless J2 persistent cabinets with content-addressed smooth routing."""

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
                IMMStackedCabinetLayerV124(
                    d_model=self.d_model,
                    h_cab=self.h_cab,
                    ff_dim=int(ff_cab),
                    k_stages=self.k_stages,
                    k_cab=self.k_cab,
                    theta_q_init=theta_q_init,
                    b_beta_init=b_beta_init,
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
        self._last_lam_slots: torch.Tensor | None = None

        _init_weights(self)
        with torch.no_grad():
            if hasattr(self, "bb_head"):
                nn.init.xavier_uniform_(self.bb_head.weight)
            if hasattr(self, "sb_score_head"):
                nn.init.xavier_uniform_(self.sb_score_head.weight)
        for layer in self.layers:
            assert isinstance(layer, IMMStackedCabinetLayerV124)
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
        """Diagnostic-only helper returning per-block beta_t across L_cab stacked layers."""
        h_blk, valid_blk, _ = self.encode_blocks(input_ids)
        betas: list[torch.Tensor] = []
        h_cur = h_blk
        for layer in self.layers:
            assert isinstance(layer, IMMStackedCabinetLayerV124)
            h_cur, _ = layer(h_cur, valid_blk, init_state=None, eager_reference=eager_reference)
            assert layer._last_beta is not None
            betas.append(layer._last_beta)
        beta_layers = torch.stack(betas, dim=0)  # [L_cab, B, H_cab, T_blk]
        beta_heads = beta_layers.mean(dim=0)  # [B, H_cab, T_blk]
        return {
            "beta": beta_heads.mean(dim=1),
            "beta_heads": beta_heads,
            "beta_by_layer": beta_layers,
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
            assert isinstance(layer, IMMStackedCabinetLayerV124)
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
        assert isinstance(last_layer, IMMStackedCabinetLayerV124)
        self._last_aux_mse = aux_mean
        self._last_beta = last_layer._last_beta
        self._last_beta_mean = beta_mean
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


class IMMCoreV124Model(nn.Module):
    """~88k Core IMM-v124 Model (L_cab_core=2, ShiftInvTrunkCoreV124, matching IMMCoreSnapModel interface)."""

    def __init__(
        self,
        vocab_size: int = STRESS_VOCAB_SIZE,
        d_model: int = 64,
        h_cab: int = 1,
        l_cab: int = 2,
        ff_trunk: int = 64,
        ff_cab: int = 64,
        k_stages: int = K_STAGES,
        k_cab: int = K_CAB,
        theta_q_init: float = 4.0,
        b_beta_init: float = -0.70,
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
        self.trunk = ShiftInvTrunkCoreV124(d_model=self.d_model, ff_dim=int(ff_trunk))
        self.reset_proj = nn.Linear(1, self.d_model, bias=False)
        self.layers = nn.ModuleList(
            [
                IMMStackedCabinetLayerV124(
                    d_model=self.d_model,
                    h_cab=self.h_cab,
                    ff_dim=int(ff_cab),
                    k_stages=self.k_stages,
                    k_cab=self.k_cab,
                    theta_q_init=theta_q_init,
                    b_beta_init=b_beta_init,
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
        self._last_lam_slots: torch.Tensor | None = None
        self._last_v_seq: torch.Tensor | None = None
        self._last_u_seq: torch.Tensor | None = None

        _init_weights(self)
        with torch.no_grad():
            nn.init.xavier_uniform_(self.readout.weight)
        for layer in self.layers:
            assert isinstance(layer, IMMStackedCabinetLayerV124)
            layer.post_init_layer()

    @torch.no_grad()
    def extract_beta_stats(
        self, stream_tokens: torch.Tensor, eager_reference: bool = False
    ) -> dict[str, torch.Tensor]:
        valid_blk = (stream_tokens != STRESS_PAD).any(dim=-1)
        h_cur = _encode_clauses_core(self.emb, self.trunk, stream_tokens) * valid_blk.unsqueeze(-1).to(
            dtype=self.emb.weight.dtype
        )
        betas: list[torch.Tensor] = []
        for layer in self.layers:
            assert isinstance(layer, IMMStackedCabinetLayerV124)
            h_cur, _ = layer(h_cur, valid_blk, init_state=None, eager_reference=eager_reference)
            assert layer._last_beta is not None
            betas.append(layer._last_beta.mean(dim=1))
        beta_layers = torch.stack(betas, dim=0)
        return {"beta": beta_layers.mean(dim=0), "beta_by_layer": beta_layers, "valid_blk": valid_blk}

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
            assert isinstance(layer, IMMStackedCabinetLayerV124)
            h_cur, _ = layer(
                h_cur, valid_blk, init_state=None, eager_reference=eager_reference, ckpt_stride=ckpt_stride
            )
            aux_tot = aux_tot + layer._last_aux_mse
            beta_tot = beta_tot + layer._last_beta_mean

        layer0 = self.layers[0]
        last_layer = self.layers[-1]
        assert isinstance(layer0, IMMStackedCabinetLayerV124) and isinstance(last_layer, IMMStackedCabinetLayerV124)
        assert layer0._last_v_seq is not None and layer0._last_u_seq is not None
        assert last_layer._last_beta is not None
        self._last_v_seq = layer0._last_v_seq[:, 0]
        self._last_u_seq = layer0._last_u_seq[:, 0]
        self._last_aux_mse = aux_tot / float(self.l_cab)
        self._last_beta = last_layer._last_beta[:, 0].unsqueeze(-1)
        self._last_beta_mean = beta_tot / float(self.l_cab)
        self._last_lam_slots = last_layer._last_lam_slots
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
    "drawer_keys",
    "log_temp",
    "w_route.",
    "w_read.",
    "C_m",
    "P_km",
    "w_cluster.",
    "w_xattn_",
    "gamma_attn",
    "theta_q",
    "phi_",
    "w_phi_mix.",
    "psi_",
    "w_psi_mix.",
    "readout.",
    "eta_crys",
    "kv_",
)


def build_mup_optimizer_v124(
    model: nn.Module,
    lr_base: float,
    weight_decay: float = 0.01,
    beta_shared_power: float = 0.5,
) -> torch.optim.AdamW:
    """Build muP-compliant AdamW optimizer: 1/m_d for d_model matrices, lr_base for emb/norms/32D cabinets."""
    d_model = int(getattr(model, "d_model", 64))
    m_d = float(d_model) / 64.0
    lr_matrix = float(lr_base) / m_d
    lr_beta_shared = float(lr_base) / (m_d ** float(beta_shared_power))

    groups: dict[tuple[float, float], list[nn.Parameter]] = {}

    def _add(lr_v: float, wd_v: float, p: nn.Parameter) -> None:
        key = (float(lr_v), float(wd_v))
        if key not in groups:
            groups[key] = []
        groups[key].append(p)

    no_decay_tokens = ("bias", "ln", "theta_q", "gamma_attn", "eta_crys", "b_beta", "log_temp")
    for pname, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_no_decay = any(tok in pname for tok in no_decay_tokens)
        wd_v = 0.0 if is_no_decay else float(weight_decay)

        if pname == "w_beta_shared" or pname.endswith(".w_beta_shared"):
            _add(lr_beta_shared, wd_v, p)
        elif "w_beta_head" in pname or "b_beta" in pname:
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


def assert_model_parity_v124(
    model: nn.Module,
    label: str,
    param_band: tuple[int, int] | None = None,
    min_d_ff: int = 64,
    min_d_ff_kv: int = 32,
) -> dict[str, int]:
    """Verify pos_emb == 0, d_ff >= min_d_ff (and >= in_features), and active non_emb inside tier band."""
    for name, mod in model.named_modules():
        if "pos" in name and isinstance(mod, nn.Embedding):
            raise AssertionError(f"{label}: pos_emb forbidden ({name})")
        if hasattr(mod, "ff1") and hasattr(mod, "ff2"):
            ff1 = getattr(mod, "ff1")
            if isinstance(ff1, (nn.Linear, HeadLinear)):
                req = int(min_d_ff_kv) if "kv" in name.lower() else int(min_d_ff)
                bound = req if req > int(ff1.in_features) else int(ff1.in_features)
                if int(ff1.out_features) < bound:
                    raise AssertionError(f"{label}: {name}.ff1 out={ff1.out_features} < bound={bound}")
    bd = active_non_emb_params(model)
    if param_band is not None:
        lo, hi = int(param_band[0]), int(param_band[1])
        if not (lo <= bd["non_emb"] <= hi):
            raise AssertionError(f"{label}: non_emb={bd['non_emb']} outside [{lo}, {hi}]")
    return bd


def build_v124_model(
    arm_name: str,
    tier_name: str,
    gates: dict[str, Any],
    device: torch.device | str = "cpu",
    task: str = "both",
    block_size_override: int | None = None,
    enforce_band: bool = True,
) -> nn.Module:
    """Instantiate a Stage 1.24 neural model for (arm_name, tier_name) and enforce parity."""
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

    if tier_name == "Core_88k":
        core_vocab = int(gates.get("core_vocab_size", STRESS_VOCAB_SIZE))
        if arm_name == "IMM-v124-Core":
            mod: nn.Module = IMMCoreV124Model(
                vocab_size=core_vocab,
                d_model=int(tcfg["d_model"]),
                h_cab=int(tcfg["H_cab"]),
                l_cab=int(tcfg.get("L_cab", gates.get("L_cab_core", 2))),
                ff_trunk=int(tcfg["ff_trunk"]),
                ff_cab=int(tcfg["ff_cab"]),
                k_stages=k_stages,
                k_cab=k_cab,
                theta_q_init=theta_q_init,
                b_beta_init=b_beta_init,
                gamma_prior=gamma_prior,
                lambda_eq=lambda_eq,
                damping=damping,
                ckpt_stride=ckpt_stride,
            )
        else:
            from imm_v1_24_stack.baselines_1_24 import build_core_baseline_v124

            mod = build_core_baseline_v124(arm_name, gates)
    else:
        from imm_v1_24_stack.baselines_1_24 import (
            CausalTFRoPEFairV124,
            GatedDeltaNetFairV124,
            IMMControlV123,
        )

        vocab_size = int(gates.get("vocab_size", VOCAB_SIZE))
        d_model = int(tcfg["d_model"])
        n_head = int(tcfg["n_head"])
        h_cab = int(tcfg["H_cab"])
        ff_stem = int(tcfg["ff_stem"])
        use_lm = bool(gates.get("use_lm_aux", False))

        if arm_name == "IMM-v124":
            mod = IMMStackedV124Model(
                d_model=d_model,
                h_cab=h_cab,
                l_cab=int(tcfg.get("L_cab", gates.get("L_cab", 3))),
                ff_stem=ff_stem,
                ff_cab=int(tcfg["ff_cab"]),
                vocab_size=vocab_size,
                block_size=block_size,
                k_stages=k_stages,
                k_cab=k_cab,
                theta_q_init=theta_q_init,
                b_beta_init=b_beta_init,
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
                h_cab=h_cab,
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
            mod = GatedDeltaNetFairV124(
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
            mod = CausalTFRoPEFairV124(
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
            raise ValueError(f"Unknown 1.24 neural arm: {arm_name}")

    band = tuple(tcfg["band"]) if enforce_band else None
    assert_model_parity_v124(
        mod,
        f"{tier_name}/{arm_name}/{task}",
        band,
        int(gates.get("min_d_ff", 64)),
        int(gates.get("min_d_ff_kv", 32)),
    )
    return mod.to(device)
