"""Stage 10a matched neural architectures (d_model=64, pos_emb=0, d_ff>=64, active non_emb in [81700, 90300]).

All models receive identical upstream pre-masked (stream_tokens, reset_mask) tensors.
"""

from __future__ import annotations

import math
from typing import Any

import torch
from torch import nn
import torch.nn.functional as F

D_MODEL = 64
N_HEAD = 4
D_HEAD = D_MODEL // N_HEAD  # 16
D_STATE = 32
N_STATES = 8
N_OPS = 8
PAD = 0
TOK_ENT_ID = 2

EMB_STD = 0.2
OTHER_STD = 0.02
CAYLEY_STD = 0.35


class _GradReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, x: torch.Tensor, lam: float) -> torch.Tensor:
        ctx.lam = float(lam)
        return x.view_as(x)

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> tuple[torch.Tensor, None]:
        return -ctx.lam * grad_out, None


def grad_reverse(x: torch.Tensor, lam: float = 1.0) -> torch.Tensor:
    return _GradReverse.apply(x, lam)


def cayley_so(skew_raw: torch.Tensor) -> torch.Tensor:
    """Map [..., D, D] parameters to SO(D) via Cayley transform (I - S)(I + S)^-1."""
    s = skew_raw - skew_raw.transpose(-1, -2)
    d = s.shape[-1]
    eye = torch.eye(d, device=s.device, dtype=s.dtype)
    while eye.dim() < s.dim():
        eye = eye.unsqueeze(0)
    return torch.linalg.solve(eye + s, eye - s)


def _init_stage10a_model(module: nn.Module) -> None:
    for name, param in module.named_parameters():
        if "ln" in name and name.endswith("weight"):
            nn.init.ones_(param)
        elif "ln" in name and name.endswith("bias"):
            nn.init.zeros_(param)
        elif name.startswith("emb.") or "train_entity_bank" in name:
            nn.init.normal_(param, mean=0.0, std=EMB_STD)
        elif "skew" in name or "base_skew" in name or "stage_skew" in name:
            nn.init.normal_(param, mean=0.0, std=CAYLEY_STD)
        elif name.endswith(".s") or name == "s":
            nn.init.constant_(param, 2.0)
        elif param.dim() >= 2:
            nn.init.normal_(param, mean=0.0, std=OTHER_STD)
        else:
            nn.init.zeros_(param)


class ShiftInvTrunk(nn.Module):
    """Position-free shift-invariant clause encoder: causal Conv1d(k=3) + Pre-LN FFN + attention pooling."""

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
        # hidden: [N, L, D], pad_mask: [N, L] bool (True = PAD)
        x = self.ln1(hidden)
        x_pad = F.pad(x.transpose(1, 2), (2, 0))  # strictly causal left-pad for k=3
        c_out = self.conv(x_pad).transpose(1, 2)
        hidden = hidden + c_out
        hidden = hidden + self.ff2(F.gelu(self.ff1(self.ln2(hidden))))
        hidden = hidden.masked_fill(pad_mask.unsqueeze(-1), 0.0)

        scores = self.pool_attn(self.ln_pool(hidden)).squeeze(-1)
        scores = scores.masked_fill(pad_mask, -1e9)
        w = torch.softmax(scores, dim=-1).masked_fill(pad_mask, 0.0)
        return (hidden * w.unsqueeze(-1)).sum(dim=1)


def _encode_stream_clauses(emb: nn.Embedding, trunk: ShiftInvTrunk, stream_tokens: torch.Tensor) -> torch.Tensor:
    b, k, l = stream_tokens.shape
    hidden = emb(stream_tokens).view(b * k, l, D_MODEL)
    pad_mask = (stream_tokens == PAD).view(b * k, l)
    return trunk(hidden, pad_mask).view(b, k, D_MODEL)


class GatedDeltaNetBlock(nn.Module):
    """Causal multi-head Gated DeltaNet block with Pre-LN FFN."""

    def __init__(self, ff_dim: int) -> None:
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

    def forward(self, hidden: torch.Tensor, reset_first: torch.Tensor | None = None) -> torch.Tensor:
        b, k_len, _ = hidden.shape
        x = self.ln1(hidden)
        q = self.wq(x).view(b, k_len, N_HEAD, self.d_h)
        k = F.normalize(self.wk(x).view(b, k_len, N_HEAD, self.d_h), p=2, dim=-1, eps=1e-6)
        v = self.wv(x).view(b, k_len, N_HEAD, self.d_h)
        alpha = torch.sigmoid(self.w_alpha(x))
        beta = 2.0 * torch.sigmoid(self.w_beta(x))

        state = torch.zeros(b, N_HEAD, self.d_h, self.d_h, device=hidden.device, dtype=hidden.dtype)
        outs = []
        for t in range(k_len):
            if reset_first is not None and t == 0:
                state = torch.zeros_like(state)
            k_t = k[:, t]  # [B, H, d_h]
            v_t = v[:, t]
            q_t = q[:, t]
            a_t = alpha[:, t].unsqueeze(-1)  # [B, H, 1]
            b_t = beta[:, t].unsqueeze(-1)   # [B, H, 1]

            sk = torch.matmul(state, k_t.unsqueeze(-1)).squeeze(-1)  # [B, H, d_h]
            upd = b_t * v_t - (a_t * b_t) * sk  # [B, H, d_h]
            state = a_t.unsqueeze(-1) * state + upd.unsqueeze(-1) * k_t.unsqueeze(-2)
            o_t = torch.matmul(state, q_t.unsqueeze(-1)).squeeze(-1) * 0.25
            outs.append(o_t.reshape(b, D_MODEL))

        r_seq = torch.stack(outs, dim=1)
        hidden = hidden + self.wo(r_seq)
        hidden = hidden + self.ff2(F.gelu(self.ff1(self.ln2(hidden))))
        return hidden


class GatedDeltaNetFairModel(nn.Module):
    """10a-GatedDeltaNet-Fair / 10a-GatedDeltaNet-Concat: ShiftInvTrunk + 2x GatedDeltaNetBlock."""

    def __init__(self, vocab_size: int, ff_trunk: int = 160, ff_dn: int = 72) -> None:
        super().__init__()
        self.emb = nn.Embedding(int(vocab_size), D_MODEL, padding_idx=PAD)
        self.trunk = ShiftInvTrunk(ff_dim=ff_trunk)
        self.reset_proj = nn.Linear(1, D_MODEL, bias=False)
        self.blocks = nn.ModuleList([GatedDeltaNetBlock(ff_dim=ff_dn), GatedDeltaNetBlock(ff_dim=ff_dn)])
        self.readout = nn.Linear(D_MODEL, N_STATES, bias=True)
        _init_stage10a_model(self)

    def forward_stream(self, stream_tokens: torch.Tensor, reset_mask: torch.Tensor) -> torch.Tensor:
        h = _encode_stream_clauses(self.emb, self.trunk, stream_tokens)
        h = h + self.reset_proj(reset_mask.to(dtype=h.dtype).unsqueeze(-1))
        for blk in self.blocks:
            h = blk(h, reset_first=reset_mask[:, 0])
        return self.readout(h)


def _apply_rope(x: torch.Tensor) -> torch.Tensor:
    """Apply parameter-free RoPE to [B, H, K, D_HEAD]."""
    _, _, k_len, d_h = x.shape
    half = d_h // 2
    inv_freq = torch.exp(
        -math.log(10000.0) * torch.arange(0, half, device=x.device, dtype=x.dtype) / float(half)
    )
    pos = torch.arange(k_len, device=x.device, dtype=x.dtype)
    angles = pos[:, None] * inv_freq[None, :]  # [K, half]
    cos = angles.cos()[None, None, :, :]
    sin = angles.sin()[None, None, :, :]
    x1 = x[..., :half]
    x2 = x[..., half:]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


class CausalTFRoPEBlock(nn.Module):
    """Causal multi-head self-attention with parameter-free RoPE + Pre-LN FFN."""

    def __init__(self, ff_dim: int) -> None:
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

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        b, k_len, _ = hidden.shape
        x = self.ln1(hidden)
        q = _apply_rope(self.wq(x).view(b, k_len, N_HEAD, self.d_h).transpose(1, 2))
        k = _apply_rope(self.wk(x).view(b, k_len, N_HEAD, self.d_h).transpose(1, 2))
        v = self.wv(x).view(b, k_len, N_HEAD, self.d_h).transpose(1, 2)

        scores = (q @ k.transpose(-1, -2)) / math.sqrt(float(self.d_h))
        causal_mask = torch.triu(
            torch.ones(k_len, k_len, device=hidden.device, dtype=torch.bool), diagonal=1
        )
        scores = scores.masked_fill(causal_mask[None, None, :, :], -1e9)
        w = torch.softmax(scores, dim=-1)
        out = (w @ v).transpose(1, 2).contiguous().view(b, k_len, D_MODEL)
        hidden = hidden + self.wo(out)
        hidden = hidden + self.ff2(F.gelu(self.ff1(self.ln2(hidden))))
        return hidden


class CausalTFRoPEFairModel(nn.Module):
    """10a-CausalTF-RoPE-Fair: ShiftInvTrunk (pos_emb=0) + 2x CausalTFRoPEBlock."""

    def __init__(self, vocab_size: int, ff_trunk: int = 160, ff_tf: int = 76) -> None:
        super().__init__()
        self.emb = nn.Embedding(int(vocab_size), D_MODEL, padding_idx=PAD)
        self.trunk = ShiftInvTrunk(ff_dim=ff_trunk)
        self.reset_proj = nn.Linear(1, D_MODEL, bias=False)
        self.blocks = nn.ModuleList([CausalTFRoPEBlock(ff_dim=ff_tf), CausalTFRoPEBlock(ff_dim=ff_tf)])
        self.readout = nn.Linear(D_MODEL, N_STATES, bias=True)
        _init_stage10a_model(self)

    def forward_stream(self, stream_tokens: torch.Tensor, reset_mask: torch.Tensor) -> torch.Tensor:
        h = _encode_stream_clauses(self.emb, self.trunk, stream_tokens)
        h = h + self.reset_proj(reset_mask.to(dtype=h.dtype).unsqueeze(-1))
        for blk in self.blocks:
            h = blk(h)
        return self.readout(h)


class ObsRLSAdditiveModel(nn.Module):
    """10a-ObsRLS-Additive: ShiftInvTrunk + d_m=16 additive affine RLS with StableOperatorBank."""

    def __init__(
        self,
        vocab_size: int,
        d_m: int = 16,
        ff_sig: int = 216,
        ff_obs: int = 68,
        n_train_entities: int = 24,
    ) -> None:
        super().__init__()
        self.d_m = int(d_m)
        self.emb = nn.Embedding(int(vocab_size), D_MODEL, padding_idx=PAD)
        self.sigma_trunk = ShiftInvTrunk(ff_dim=ff_sig)
        self.w_sigma = nn.Linear(D_MODEL, D_STATE, bias=False)
        self.ln_sigma = nn.LayerNorm(D_STATE)

        self.obs_trunk = ShiftInvTrunk(ff_dim=ff_obs)
        self.w_obs = nn.Linear(D_MODEL, D_STATE, bias=False)
        self.ln_obs = nn.LayerNorm(D_STATE)

        self.w_g = nn.Linear(D_STATE, D_STATE, bias=True)
        self.w_phi = nn.Linear(self.d_m, D_STATE, bias=False)
        self.op_skew = nn.Parameter(torch.zeros(N_OPS, D_STATE, D_STATE))
        self.s = nn.Parameter(torch.full((N_OPS, D_STATE), 2.0))
        self.gru = nn.GRUCell(2 * D_STATE, D_STATE)
        self.w_alpha = nn.Linear(D_STATE, N_OPS, bias=True)
        self.readout = nn.Linear(D_STATE, N_STATES, bias=True)
        self.train_entity_bank = nn.Embedding(int(n_train_entities), self.d_m)
        _init_stage10a_model(self)

    def operators(self) -> torch.Tensor:
        ortho = cayley_so(self.op_skew)
        damp = torch.sigmoid(self.s).unsqueeze(-1)
        return damp * ortho

    def affine_rollout(
        self, stream_tokens: torch.Tensor, reset_mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        b, k_len, _ = stream_tokens.shape
        sig_h = _encode_stream_clauses(self.emb, self.sigma_trunk, stream_tokens)
        sigma_seq = self.ln_sigma(self.w_sigma(sig_h))
        obs_h = _encode_stream_clauses(self.emb, self.obs_trunk, stream_tokens)
        obs_seq = self.ln_obs(self.w_obs(obs_h))

        ops = self.operators().reshape(N_OPS, D_STATE * D_STATE)
        h = torch.zeros(b, D_STATE, device=stream_tokens.device, dtype=sigma_seq.dtype)
        b_prev = torch.zeros(b, D_STATE, device=stream_tokens.device, dtype=sigma_seq.dtype)
        w_phi = self.w_phi.weight

        b_list, bigb_list = [], []
        for t in range(k_len):
            rst = reset_mask[:, t].to(dtype=h.dtype).unsqueeze(-1)
            h = h * (1.0 - rst)
            b_prev = b_prev * (1.0 - rst)
            s_t = sigma_seq[:, t, :]
            h = self.gru(torch.cat([s_t, s_t - b_prev], dim=-1), h)
            alpha_t = torch.softmax(self.w_alpha(h), dim=-1)
            a_t = torch.matmul(alpha_t, ops).view(b, D_STATE, D_STATE)
            g_t = torch.sigmoid(self.w_g(s_t))
            b_t = torch.bmm(a_t, s_t.unsqueeze(-1)).squeeze(-1)
            bigb_t = torch.bmm(a_t, g_t.unsqueeze(-1) * w_phi.unsqueeze(0))
            b_list.append(b_t)
            bigb_list.append(bigb_t)
            b_prev = b_t

        return sigma_seq, torch.stack(b_list, dim=1), torch.stack(bigb_list, dim=1), obs_seq

    def predict_from_m(self, b_seq: torch.Tensor, bigb_seq: torch.Tensor, m: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z_hat = b_seq + torch.einsum("btdm,bm->btd", bigb_seq, m)
        return z_hat, self.readout(z_hat)

    @torch.no_grad()
    def infer_stream(
        self,
        stream_tokens: torch.Tensor,
        reset_mask: torch.Tensor,
        gamma: float = 0.5,
    ) -> dict[str, torch.Tensor]:
        _, b_seq, bigb_seq, obs_seq = self.affine_rollout(stream_tokens, reset_mask)
        b, k_len, _ = obs_seq.shape
        dev = stream_tokens.device
        dtype = b_seq.dtype
        eye_m = torch.eye(self.d_m, device=dev, dtype=dtype).unsqueeze(0).expand(b, self.d_m, self.d_m)

        g_mat = torch.zeros(b, self.d_m, self.d_m, device=dev, dtype=dtype)
        u_vec = torch.zeros(b, self.d_m, device=dev, dtype=dtype)
        logits_list, m_list, dv_list = [], [], []

        for t in range(k_len):
            if t > 0:
                valid = (~reset_mask[:, t]).to(dtype=dtype)
                r_prev = obs_seq[:, t, :] - b_seq[:, t - 1, :]
                bigb_prev = bigb_seq[:, t - 1, :, :]
                btb = torch.bmm(bigb_prev.transpose(-1, -2), bigb_prev)
                btr = torch.bmm(bigb_prev.transpose(-1, -2), r_prev.unsqueeze(-1)).squeeze(-1)
                g_mat = g_mat + btb * valid.view(b, 1, 1)
                u_vec = u_vec + btr * valid.view(b, 1)

            reg = g_mat + float(gamma) * eye_m
            m_t = torch.linalg.solve(reg, u_vec.unsqueeze(-1)).squeeze(-1)
            sigma_t = torch.linalg.solve(reg, eye_m)
            bigb_t = bigb_seq[:, t, :, :]
            dv_t = (torch.bmm(bigb_t, sigma_t) * bigb_t).sum(dim=(-1, -2)).clamp_min(0.0) / float(D_STATE)

            z_t = b_seq[:, t, :] + torch.bmm(bigb_t, m_t.unsqueeze(-1)).squeeze(-1)
            logits_list.append(self.readout(z_t))
            m_list.append(m_t)
            dv_list.append(dv_t)

        return {
            "logits": torch.stack(logits_list, dim=1),
            "m_traj": torch.stack(m_list, dim=1),
            "dir_var": torch.stack(dv_list, dim=1),
        }

    def forward_stream(self, stream_tokens: torch.Tensor, reset_mask: torch.Tensor) -> torch.Tensor:
        return self.infer_stream(stream_tokens, reset_mask, gamma=0.5)["logits"]


class MultOpUnconstrainedModel(nn.Module):
    """10a-MultOp-Unconstrained: K=8 unrestricted Cayley stages with history gate w_gate([s_t, h_t]), S=1 GN."""

    def __init__(
        self,
        vocab_size: int,
        k_stages: int = 8,
        ff_trunk: int = 368,
        n_train_entities: int = 24,
    ) -> None:
        super().__init__()
        self.k_stages = int(k_stages)
        self.emb = nn.Embedding(int(vocab_size), D_MODEL, padding_idx=PAD)
        self.trunk = ShiftInvTrunk(ff_dim=ff_trunk)
        self.w_state = nn.Linear(D_MODEL, D_STATE, bias=False)
        self.ln_state = nn.LayerNorm(D_STATE)

        self.base_skew = nn.Parameter(torch.zeros(N_OPS, D_STATE, D_STATE))
        self.w_base = nn.Linear(D_MODEL, N_OPS, bias=True)
        self.stage_skew = nn.Parameter(torch.zeros(self.k_stages, D_STATE, D_STATE))
        self.gru = nn.GRUCell(D_STATE, D_STATE)
        self.w_gate = nn.Linear(2 * D_STATE, self.k_stages, bias=True)
        self.readout = nn.Linear(D_STATE, N_STATES, bias=True)
        self.train_entity_bank = nn.Embedding(int(n_train_entities), self.k_stages)
        _init_stage10a_model(self)

    def encode_stream_features(
        self, stream_tokens: torch.Tensor, reset_mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        b, k_len, _ = stream_tokens.shape
        h_clause = _encode_stream_clauses(self.emb, self.trunk, stream_tokens)
        v_seq = self.ln_state(self.w_state(h_clause))

        base_ops = cayley_so(self.base_skew)  # [8, 32, 32]
        base_w = torch.softmax(self.w_base(h_clause), dim=-1)  # [B, K, 8]
        a0 = torch.einsum("bkr,rij->bkij", base_w, base_ops)
        v0 = torch.einsum("bkij,bkj->bki", a0, v_seq)

        h = torch.zeros(b, D_STATE, device=stream_tokens.device, dtype=v_seq.dtype)
        alphas = []
        for t in range(k_len):
            rst = reset_mask[:, t].to(dtype=h.dtype).unsqueeze(-1)
            h = h * (1.0 - rst)
            s_t = v_seq[:, t, :]
            h = self.gru(s_t, h)
            alphas.append(torch.sigmoid(self.w_gate(torch.cat([s_t, h], dim=-1))))
        alpha_seq = torch.stack(alphas, dim=1)  # [B, K, k_stages]
        q_stages = cayley_so(self.stage_skew)  # [k_stages, 32, 32]
        return v_seq, v0, alpha_seq, q_stages

    @staticmethod
    def apply_stages_and_jacobian(
        v0: torch.Tensor,
        alpha: torch.Tensor,
        m: torch.Tensor,
        q_stages: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # v0: [B, ..., 32], alpha: [B, ..., K], m: [B, K], q_stages: [K, 32, 32]
        b = v0.shape[0]
        m_len = v0[..., 0].numel() // b
        k_stages = q_stages.shape[0]
        p = torch.sigmoid(m)  # [B, K]
        v_flat = v0.reshape(b, m_len, D_STATE)  # [B, M, 32]
        al_flat = alpha.reshape(b, m_len, k_stages)  # [B, M, K]
        # Stack [v, J_0, ..., J_{k-1}] -> permute to [B, D, M*(k+1)] for fast matmul
        x = v_flat.unsqueeze(-1)  # [B, M, 32, 1]

        for k in range(k_stages):
            qk = q_stages[k]
            qkt = qk.transpose(-1, -2)
            pk = p[:, k].view(b, 1, 1, 1)
            ak = al_flat[..., k : k + 1].unsqueeze(-1)  # [B, M, 1, 1]

            cols = k + 1
            x_perm = x.permute(2, 0, 1, 3).reshape(D_STATE, b * m_len * cols)
            xq = torch.matmul(qk, x_perm).reshape(D_STATE, b, m_len, cols).permute(1, 2, 0, 3)
            xqt = torch.matmul(qkt, x_perm).reshape(D_STATE, b, m_len, cols).permute(1, 2, 0, 3)

            dv_dm = ak.squeeze(-1) * pk.squeeze(-1) * (1.0 - pk.squeeze(-1)) * (xq[..., 0] - xqt[..., 0])
            xm = pk * xq + (1.0 - pk) * xqt
            x_upd = (1.0 - ak) * x + ak * xm
            x = torch.cat([x_upd, dv_dm.unsqueeze(-1)], dim=-1)

        v_out = x[..., 0].reshape(v0.shape)
        jac = x[..., 1:].reshape(*v0.shape, k_stages)
        return v_out, jac

    def gn_solve_single(
        self,
        v0_obs: torch.Tensor,
        alpha_obs: torch.Tensor,
        v_tgt: torch.Tensor,
        valid_mask: torch.Tensor,
        q_stages: torch.Tensor,
        gamma: float = 0.5,
        damping: float = 0.01,
        n_iters: int = 5,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        b, m_len, _ = v0_obs.shape
        dev = v0_obs.device
        dtype = v0_obs.dtype
        eye_k = torch.eye(self.k_stages, device=dev, dtype=dtype).unsqueeze(0).expand(b, self.k_stages, self.k_stages)
        m = torch.zeros(b, self.k_stages, device=dev, dtype=dtype)
        vm = valid_mask.to(dtype=dtype)

        h_final = float(gamma) * eye_k
        for _ in range(int(n_iters)):
            v_pred, jac = self.apply_stages_and_jacobian(v0_obs, alpha_obs, m, q_stages)
            err = (v_tgt - v_pred) * vm.unsqueeze(-1)
            jw = jac * vm.view(b, m_len, 1, 1)
            jtj = torch.einsum("bmdk,bmdl->bkl", jw, jw)
            jtr = torch.einsum("bmdk,bmd->bk", jw, err)
            h_mat = jtj + (float(gamma) + float(damping)) * eye_k
            grad = jtr - float(gamma) * m
            delta = torch.linalg.solve(h_mat, grad.unsqueeze(-1)).squeeze(-1)
            m = (m + delta).clamp(-8.0, 8.0)
            h_final = jtj + float(gamma) * eye_k

        return m, torch.linalg.solve(h_final, eye_k)

    @torch.no_grad()
    def infer_stream(
        self,
        stream_tokens: torch.Tensor,
        reset_mask: torch.Tensor,
        gamma: float = 0.5,
        damping: float = 0.01,
        n_iters: int = 5,
    ) -> dict[str, torch.Tensor]:
        v_seq, v0, alpha_seq, q_stages = self.encode_stream_features(stream_tokens, reset_mask)
        b, k_len, _ = v_seq.shape
        dev = v_seq.device
        dtype = v_seq.dtype
        eye_k = torch.eye(self.k_stages, device=dev, dtype=dtype).unsqueeze(0).expand(b, self.k_stages, self.k_stages)

        logits_list, m_list, dv_list = [], [], []
        for t in range(k_len):
            if t == 0:
                m_t = torch.zeros(b, self.k_stages, device=dev, dtype=dtype)
                h_inv = eye_k / max(float(gamma), 1e-4)
            else:
                valid = ~reset_mask[:, 1 : t + 1]
                if valid.any():
                    m_t, h_inv = self.gn_solve_single(
                        v0[:, :t], alpha_seq[:, :t], v_seq[:, 1 : t + 1], valid, q_stages,
                        gamma=gamma, damping=damping, n_iters=n_iters,
                    )
                else:
                    m_t = torch.zeros(b, self.k_stages, device=dev, dtype=dtype)
                    h_inv = eye_k / max(float(gamma), 1e-4)

            v_out, jac_t = self.apply_stages_and_jacobian(
                v0[:, t : t + 1], alpha_seq[:, t : t + 1], m_t, q_stages
            )
            jt = jac_t[:, 0]  # [B, 32, K]
            dv_t = torch.einsum("bdk,bkl,bdl->b", jt, h_inv, jt).clamp_min(0.0) / float(D_STATE)
            logits_list.append(self.readout(v_out[:, 0]))
            m_list.append(m_t)
            dv_list.append(dv_t)

        return {
            "logits": torch.stack(logits_list, dim=1),
            "m_traj": torch.stack(m_list, dim=1),
            "dir_var": torch.stack(dv_list, dim=1),
            "q_stages": q_stages,
            "v_seq": v_seq,
        }

    def forward_stream(self, stream_tokens: torch.Tensor, reset_mask: torch.Tensor) -> torch.Tensor:
        return self.infer_stream(stream_tokens, reset_mask, gamma=0.5)["logits"]


class MultOpDisentangledModel(nn.Module):
    """10a-MultOp-Disentangled: Dual-head ShiftInvTrunk + commuting K=6 Cayley stages + action-only gates."""

    def __init__(
        self,
        vocab_size: int,
        k_stages: int = 6,
        ff_trunk: int = 286,
        ff_head: int = 64,
        n_train_entities: int = 24,
    ) -> None:
        super().__init__()
        self.k_stages = int(k_stages)
        self.emb = nn.Embedding(int(vocab_size), D_MODEL, padding_idx=PAD)
        self.trunk = ShiftInvTrunk(ff_dim=ff_trunk)

        # State head (E_state)
        self.state_ln = nn.LayerNorm(D_MODEL)
        self.state_ff1 = nn.Linear(D_MODEL, int(ff_head), bias=False)
        self.state_ff2 = nn.Linear(int(ff_head), D_MODEL, bias=False)
        self.w_state = nn.Linear(D_MODEL, D_STATE, bias=False)
        self.ln_state = nn.LayerNorm(D_STATE)

        # Action head (E_act)
        self.act_ln = nn.LayerNorm(D_MODEL)
        self.act_ff1 = nn.Linear(D_MODEL, int(ff_head), bias=False)
        self.act_ff2 = nn.Linear(int(ff_head), D_MODEL, bias=False)
        self.w_act = nn.Linear(D_MODEL, D_STATE, bias=False)
        self.ln_act = nn.LayerNorm(D_STATE)

        # Disentanglement auxiliary heads (counted in active params)
        self.act_head = nn.Linear(D_STATE, N_OPS, bias=True)
        self.adv_state_head = nn.Linear(D_STATE, N_STATES, bias=True)
        self.adv_act_head = nn.Linear(D_STATE, N_OPS, bias=True)

        # Base operator A_0(u_t) & commuting K=6 Cayley stages with action-only gates
        self.base_skew = nn.Parameter(torch.zeros(N_OPS, D_STATE, D_STATE))
        self.w_base = nn.Linear(D_STATE, N_OPS, bias=True)
        self.stage_skew = nn.Parameter(torch.zeros(self.k_stages, D_STATE, D_STATE))
        self.w_gate = nn.Linear(D_STATE, self.k_stages, bias=True)
        self.readout = nn.Linear(D_STATE, N_STATES, bias=True)

        self.train_entity_bank = nn.Embedding(int(n_train_entities), self.k_stages)
        _init_stage10a_model(self)

    def encode_dual(self, stream_tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h_clause = _encode_stream_clauses(self.emb, self.trunk, stream_tokens)
        hs = h_clause + self.state_ff2(F.gelu(self.state_ff1(self.state_ln(h_clause))))
        ha = h_clause + self.act_ff2(F.gelu(self.act_ff1(self.act_ln(h_clause))))
        v_seq = self.ln_state(self.w_state(hs))
        u_seq = self.ln_act(self.w_act(ha))
        return v_seq, u_seq

    def encode_stream_features(self, stream_tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        v_seq, u_seq = self.encode_dual(stream_tokens)
        base_ops = cayley_so(self.base_skew)  # [8, 32, 32]
        base_w = torch.softmax(self.w_base(u_seq), dim=-1)  # [B, K, 8]
        a0 = torch.einsum("bkr,rij->bkij", base_w, base_ops)
        v0 = torch.einsum("bkij,bkj->bki", a0, v_seq)
        alpha_seq = torch.sigmoid(self.w_gate(u_seq))  # [B, K, 6] strictly action-only!
        q_stages = cayley_so(self.stage_skew)  # [6, 32, 32]
        return v_seq, u_seq, v0, alpha_seq, q_stages

    @staticmethod
    def apply_stages_and_jacobian(
        v0: torch.Tensor,
        alpha: torch.Tensor,
        m: torch.Tensor,
        q_stages: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return MultOpUnconstrainedModel.apply_stages_and_jacobian(v0, alpha, m, q_stages)

    def commutator_loss(self, q_stages: torch.Tensor) -> torch.Tensor:
        loss = q_stages.new_zeros(())
        count = 0
        for i in range(self.k_stages):
            for j in range(i + 1, self.k_stages):
                comm = q_stages[i] @ q_stages[j] - q_stages[j] @ q_stages[i]
                loss = loss + (comm * comm).mean()
                count += 1
        return loss / float(max(count, 1))

    @staticmethod
    def _walsh_starts(b: int, k: int, n_starts: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        base = [
            [0.0] * k,
            [1.5 if (j % 2 == 0) else -1.5 for j in range(k)],
            [1.5 if ((j // 2) % 2 == 0) else -1.5 for j in range(k)],
            [1.5 if (((j + j // 2) % 2) == 0) else -1.5 for j in range(k)],
        ]
        starts = torch.tensor(base[: int(n_starts)], device=device, dtype=dtype)  # [S, K]
        return starts.unsqueeze(0).expand(b, -1, -1).clone()  # [B, S, K]

    def gn_rls_solve(
        self,
        v0_obs: torch.Tensor,
        alpha_obs: torch.Tensor,
        v_tgt: torch.Tensor,
        valid_mask: torch.Tensor,
        q_stages: torch.Tensor,
        gamma: float = 0.5,
        damping: float = 0.01,
        n_iters: int = 5,
        n_starts: int = 4,
        m_prior: torch.Tensor | None = None,
        diff_last_only: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Multi-start damped GN-RLS in float32 picking m* with lowest causal residual."""
        b, m_len, _ = v0_obs.shape
        s = int(n_starts)
        dev = v0_obs.device
        dtype = torch.float32

        v0_f = v0_obs.to(dtype=dtype).unsqueeze(1).expand(b, s, m_len, D_STATE).reshape(b * s, m_len, D_STATE)
        al_f = alpha_obs.to(dtype=dtype).unsqueeze(1).expand(b, s, m_len, self.k_stages).reshape(b * s, m_len, self.k_stages)
        vt_f = v_tgt.to(dtype=dtype).unsqueeze(1).expand(b, s, m_len, D_STATE).reshape(b * s, m_len, D_STATE)
        vm_f = valid_mask.to(dtype=dtype).unsqueeze(1).expand(b, s, m_len).reshape(b * s, m_len)
        q_f = q_stages.to(dtype=dtype)

        if m_prior is None:
            mp_f = torch.zeros(b * s, self.k_stages, device=dev, dtype=dtype)
        else:
            mp_f = m_prior.to(dtype=dtype).unsqueeze(1).expand(b, s, self.k_stages).reshape(b * s, self.k_stages)

        m = self._walsh_starts(b, self.k_stages, s, dev, dtype).reshape(b * s, self.k_stages)
        if m_prior is not None:
            m = m + mp_f
        eye_k = torch.eye(self.k_stages, device=dev, dtype=dtype).unsqueeze(0).expand(b * s, self.k_stages, self.k_stages)

        def _gn_step(v0_in: torch.Tensor, al_in: torch.Tensor, vt_in: torch.Tensor, q_in: torch.Tensor, m_in: torch.Tensor, mp_in: torch.Tensor) -> torch.Tensor:
            v_pred, jac = self.apply_stages_and_jacobian(v0_in, al_in, m_in, q_in)
            err = (vt_in - v_pred) * vm_f.unsqueeze(-1)
            jw = jac * vm_f.view(b * s, m_len, 1, 1)
            jtj = torch.einsum("bmdk,bmdl->bkl", jw, jw)
            jtr = torch.einsum("bmdk,bmd->bk", jw, err)
            h_mat = jtj + (float(gamma) + float(damping)) * eye_k
            grad = jtr - float(gamma) * (m_in - mp_in)
            delta = torch.linalg.solve(h_mat, grad.unsqueeze(-1)).squeeze(-1)
            return (m_in + delta).clamp(-8.0, 8.0)

        for it in range(int(n_iters)):
            if diff_last_only and it < int(n_iters) - 1:
                with torch.no_grad():
                    m = _gn_step(v0_f.detach(), al_f.detach(), vt_f.detach(), q_f.detach(), m, mp_f.detach())
            else:
                m = _gn_step(v0_f, al_f, vt_f, q_f, m, mp_f)

        v_pred, jac = self.apply_stages_and_jacobian(v0_f, al_f, m, q_f)
        err = (vt_f - v_pred) * vm_f.unsqueeze(-1)
        jw = jac * vm_f.view(b * s, m_len, 1, 1)
        jtj = torch.einsum("bmdk,bmdl->bkl", jw, jw)
        h_final = jtj + float(gamma) * eye_k
        h_inv_all = torch.linalg.solve(h_final, eye_k)

        res = 0.5 * (err * err).sum(dim=(-1, -2)) + 0.5 * float(gamma) * ((m - mp_f) ** 2).sum(dim=-1)
        res = res.view(b, s)
        best_idx = res.argmin(dim=1)  # [B]

        m_best = m.view(b, s, self.k_stages)[torch.arange(b, device=dev), best_idx]
        h_inv_best = h_inv_all.view(b, s, self.k_stages, self.k_stages)[torch.arange(b, device=dev), best_idx]
        min_res = res.min(dim=1).values
        return m_best, h_inv_best, min_res

    @torch.no_grad()
    def infer_stream(
        self,
        stream_tokens: torch.Tensor,
        reset_mask: torch.Tensor,
        gamma: float = 0.5,
        damping: float = 0.01,
        n_iters: int = 5,
        n_starts: int = 4,
    ) -> dict[str, torch.Tensor]:
        v_seq, u_seq, v0, alpha_seq, q_stages = self.encode_stream_features(stream_tokens)
        b, k_len, _ = v_seq.shape
        dev = v_seq.device
        dtype = torch.float32
        eye_k = torch.eye(self.k_stages, device=dev, dtype=dtype).unsqueeze(0).expand(b, self.k_stages, self.k_stages)

        logits_list, m_list, dv_list = [], [], []
        for t in range(k_len):
            if t == 0:
                m_t = torch.zeros(b, self.k_stages, device=dev, dtype=dtype)
                h_inv = eye_k / max(float(gamma), 1e-4)
            else:
                valid = ~reset_mask[:, 1 : t + 1]
                if valid.any():
                    m_t, h_inv, _ = self.gn_rls_solve(
                        v0[:, :t], alpha_seq[:, :t], v_seq[:, 1 : t + 1], valid, q_stages,
                        gamma=gamma, damping=damping, n_iters=n_iters, n_starts=n_starts,
                    )
                else:
                    m_t = torch.zeros(b, self.k_stages, device=dev, dtype=dtype)
                    h_inv = eye_k / max(float(gamma), 1e-4)

            v_out, jac_t = self.apply_stages_and_jacobian(
                v0[:, t : t + 1], alpha_seq[:, t : t + 1], m_t, q_stages
            )
            jt = jac_t[:, 0]
            dv_t = torch.einsum("bdk,bkl,bdl->b", jt, h_inv, jt).clamp_min(0.0) / float(D_STATE)
            logits_list.append(self.readout(v_out[:, 0]))
            m_list.append(m_t)
            dv_list.append(dv_t)

        return {
            "logits": torch.stack(logits_list, dim=1),
            "m_traj": torch.stack(m_list, dim=1),
            "dir_var": torch.stack(dv_list, dim=1),
            "q_stages": q_stages,
            "v_seq": v_seq,
            "u_seq": u_seq,
            "v0": v0,
            "alpha_seq": alpha_seq,
        }

    def forward_stream(self, stream_tokens: torch.Tensor, reset_mask: torch.Tensor) -> torch.Tensor:
        return self.infer_stream(stream_tokens, reset_mask, gamma=0.5, n_starts=4)["logits"]

    @torch.no_grad()
    def infer_stream_recon(
        self,
        stream_tokens: torch.Tensor,
        reset_mask: torch.Tensor,
        handle_start: int,
        n_handles: int = 16,
        gamma: float = 0.5,
        gamma_recon: float = 0.0,
        damping: float = 0.01,
        n_iters: int = 5,
        n_starts: int = 4,
    ) -> dict[str, torch.Tensor]:
        """Causal handle-indexed inference with symmetric co-occurrence reconsolidation on P_ctx [4:6]."""
        v_seq, _, v0, alpha_seq, q_stages = self.encode_stream_features(stream_tokens)
        b, k_len, l_len = stream_tokens.shape
        dev = stream_tokens.device
        dtype = torch.float32
        h_end = int(handle_start) + int(n_handles)
        p_ctx = torch.tensor([0.0, 0.0, 0.0, 0.0, 1.0, 1.0], device=dev, dtype=dtype)
        eye_k = torch.eye(self.k_stages, device=dev, dtype=dtype).unsqueeze(0)

        # Extract per-(b, t) primary handle (after TOK_ENT_ID) and all handles in clause
        toks_cpu = stream_tokens.detach().cpu().tolist()
        primary_h = [[-1] * k_len for _ in range(b)]
        clause_hs: list[list[list[int]]] = [[[] for _ in range(k_len)] for _ in range(b)]
        for bi in range(b):
            for t in range(k_len):
                row = toks_cpu[bi][t]
                hs = []
                prim = -1
                for idx_tok, tok in enumerate(row):
                    if handle_start <= tok < h_end:
                        hid = tok - handle_start
                        if hid not in hs:
                            hs.append(hid)
                        if prim < 0 and idx_tok > 0 and row[idx_tok - 1] == TOK_ENT_ID:
                            prim = hid
                if prim < 0 and hs:
                    prim = hs[0]
                primary_h[bi][t] = prim
                clause_hs[bi][t] = hs

        w_assoc = torch.zeros(b, n_handles, n_handles, device=dev, dtype=dtype)
        # Store observed transition indices per (b, handle)
        obs_steps: list[list[list[int]]] = [[[] for _ in range(n_handles)] for _ in range(b)]
        m_slots = torch.zeros(b, n_handles, self.k_stages, device=dev, dtype=dtype)
        hinv_slots = (eye_k / max(float(gamma), 1e-4)).unsqueeze(0).expand(b, n_handles, -1, -1).clone()
        reset_cpu = reset_mask.detach().cpu().tolist()

        logits_out = torch.zeros(b, k_len, N_STATES, device=dev, dtype=dtype)
        dv_out = torch.zeros(b, k_len, device=dev, dtype=dtype)

        for t in range(k_len):
            # 1. Update observation buffer from previous step transition (t-1 -> t) if continuous
            if t > 0:
                updated_pairs: list[tuple[int, int]] = []
                for bi in range(b):
                    if not reset_cpu[bi][t]:
                        hp = primary_h[bi][t - 1]
                        if hp >= 0:
                            obs_steps[bi][hp].append(t - 1)
                            updated_pairs.append((bi, hp))
                # Batch-solve GN for updated (bi, hp) slots
                if updated_pairs:
                    n_up = len(updated_pairs)
                    max_obs = max(len(obs_steps[bi][hp]) for bi, hp in updated_pairs)
                    v0_u = torch.zeros(n_up, max_obs, D_STATE, device=dev, dtype=dtype)
                    al_u = torch.zeros(n_up, max_obs, self.k_stages, device=dev, dtype=dtype)
                    vt_u = torch.zeros(n_up, max_obs, D_STATE, device=dev, dtype=dtype)
                    vm_u = torch.zeros(n_up, max_obs, device=dev, dtype=torch.bool)
                    row_i, col_j, b_gather, s_gather = [], [], [], []
                    for ui, (bi, hp) in enumerate(updated_pairs):
                        for ci, st_val in enumerate(obs_steps[bi][hp]):
                            row_i.append(ui)
                            col_j.append(ci)
                            b_gather.append(bi)
                            s_gather.append(st_val)
                    ri_t = torch.tensor(row_i, device=dev, dtype=torch.long)
                    cj_t = torch.tensor(col_j, device=dev, dtype=torch.long)
                    bg_t = torch.tensor(b_gather, device=dev, dtype=torch.long)
                    sg_t = torch.tensor(s_gather, device=dev, dtype=torch.long)
                    v0_u[ri_t, cj_t] = v0[bg_t, sg_t]
                    al_u[ri_t, cj_t] = alpha_seq[bg_t, sg_t]
                    vt_u[ri_t, cj_t] = v_seq[bg_t, sg_t + 1]
                    vm_u[ri_t, cj_t] = True

                    m_solved, hinv_solved, _ = self.gn_rls_solve(
                        v0_u, al_u, vt_u, vm_u, q_stages,
                        gamma=gamma, damping=damping, n_iters=n_iters, n_starts=n_starts,
                    )
                    up_b = torch.tensor([bi for bi, _ in updated_pairs], device=dev, dtype=torch.long)
                    up_h = torch.tensor([hp for _, hp in updated_pairs], device=dev, dtype=torch.long)
                    m_slots[up_b, up_h] = m_solved
                    hinv_slots[up_b, up_h] = hinv_solved

            # 2. Log symmetric co-occurrence W_assoc[h1, h2] from clause t
            for bi in range(b):
                hs = clause_hs[bi][t]
                if len(hs) >= 2:
                    for i in range(len(hs)):
                        for j in range(i + 1, len(hs)):
                            h1, h2 = hs[i], hs[j]
                            w_assoc[bi, h1, h2] += 1.0
                            w_assoc[bi, h2, h1] += 1.0

            # 3. Reconsolidate m_h_eff for active handle at step t & predict
            h_cur = torch.tensor([max(primary_h[bi][t], 0) for bi in range(b)], device=dev, dtype=torch.long)
            b_idx = torch.arange(b, device=dev)
            m_cur = m_slots[b_idx, h_cur]
            hinv_cur = hinv_slots[b_idx, h_cur]

            if float(gamma_recon) > 0.0:
                w_row = w_assoc[b_idx, h_cur]  # [B, H]
                w_sum = w_row.sum(dim=-1, keepdim=True).clamp_min(1.0)
                w_norm = w_row / w_sum
                m_ctx_all = m_slots * p_ctx.view(1, 1, self.k_stages)
                m_recon_delta = torch.einsum("bh,bhk->bk", w_norm, m_ctx_all)
                m_eff = m_cur + float(gamma_recon) * m_recon_delta
                # Single GPU->CPU sync for active-handle check
                w_has = (w_row.sum(dim=-1) > 0).cpu().tolist()
                ctx_nz = (m_cur[:, 4:6].abs().amax(dim=-1) > 1e-4).cpu().tolist()
                need_prior = [
                    bi for bi in range(b)
                    if primary_h[bi][t] >= 0 and w_has[bi] and ctx_nz[bi] and len(obs_steps[bi][primary_h[bi][t]]) > 0
                ]
                if need_prior:
                    n_np = len(need_prior)
                    max_obs = max(len(obs_steps[bi][primary_h[bi][t]]) for bi in need_prior)
                    v0_p = torch.zeros(n_np, max_obs, D_STATE, device=dev, dtype=dtype)
                    al_p = torch.zeros(n_np, max_obs, self.k_stages, device=dev, dtype=dtype)
                    vt_p = torch.zeros(n_np, max_obs, D_STATE, device=dev, dtype=dtype)
                    vm_p = torch.zeros(n_np, max_obs, device=dev, dtype=torch.bool)
                    row_i, col_j, b_gather, s_gather = [], [], [], []
                    for pi, bi in enumerate(need_prior):
                        hc = primary_h[bi][t]
                        for ci, st_val in enumerate(obs_steps[bi][hc]):
                            row_i.append(pi)
                            col_j.append(ci)
                            b_gather.append(bi)
                            s_gather.append(st_val)
                    ri_t = torch.tensor(row_i, device=dev, dtype=torch.long)
                    cj_t = torch.tensor(col_j, device=dev, dtype=torch.long)
                    bg_t = torch.tensor(b_gather, device=dev, dtype=torch.long)
                    sg_t = torch.tensor(s_gather, device=dev, dtype=torch.long)
                    v0_p[ri_t, cj_t] = v0[bg_t, sg_t]
                    al_p[ri_t, cj_t] = alpha_seq[bg_t, sg_t]
                    vt_p[ri_t, cj_t] = v_seq[bg_t, sg_t + 1]
                    vm_p[ri_t, cj_t] = True
                    np_t = torch.tensor(need_prior, device=dev, dtype=torch.long)
                    mp_p = float(gamma_recon) * m_recon_delta[np_t]
                    m_p_solved, hinv_p_solved, _ = self.gn_rls_solve(
                        v0_p, al_p, vt_p, vm_p, q_stages,
                        gamma=gamma, damping=damping, n_iters=n_iters, n_starts=n_starts,
                        m_prior=mp_p,
                    )
                    m_eff[np_t] = m_p_solved
                    hinv_cur[np_t] = hinv_p_solved
            else:
                m_eff = m_cur

            v_out, jac_t = self.apply_stages_and_jacobian(
                v0[:, t : t + 1], alpha_seq[:, t : t + 1], m_eff, q_stages
            )
            jt = jac_t[:, 0]
            dv_out[:, t] = torch.einsum("bdk,bkl,bdl->b", jt, hinv_cur, jt).clamp_min(0.0) / float(D_STATE)
            logits_out[:, t] = self.readout(v_out[:, 0])

        return {
            "logits": logits_out,
            "dir_var": dv_out,
            "w_assoc": w_assoc,
            "m_slots": m_slots,
        }
