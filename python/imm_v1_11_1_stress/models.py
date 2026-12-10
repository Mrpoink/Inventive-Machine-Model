"""Stage 1.11:1 Standing Baseline & Fair Rival Architectures (non_emb in [83600, 92400], pos_emb=0)."""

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
D_KV = 32
M_KV = 16
N_STATES = 8
N_OPS = 10  # actions 0..7 + 8 filler + 9 query
PAD = 0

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
    s = skew_raw - skew_raw.transpose(-1, -2)
    d = s.shape[-1]
    eye = torch.eye(d, device=s.device, dtype=s.dtype)
    while eye.dim() < s.dim():
        eye = eye.unsqueeze(0)
    return torch.linalg.solve(eye + s, eye - s)


def _init_weights(module: nn.Module) -> None:
    for name, param in module.named_parameters():
        if "ln" in name and name.endswith("weight"):
            nn.init.ones_(param)
        elif "ln" in name and name.endswith("bias"):
            nn.init.zeros_(param)
        elif name.startswith("emb.") or "train_entity_bank" in name:
            nn.init.normal_(param, mean=0.0, std=EMB_STD)
        elif "skew" in name:
            nn.init.normal_(param, mean=0.0, std=CAYLEY_STD)
        elif "w_g.bias" in name:
            nn.init.constant_(param, -2.0)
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
        x = self.ln1(hidden)
        c_out = self.conv(F.pad(x.transpose(1, 2), (2, 0))).transpose(1, 2)
        hidden = hidden + c_out
        hidden = hidden + self.ff2(F.gelu(self.ff1(self.ln2(hidden))))
        hidden = hidden.masked_fill(pad_mask.unsqueeze(-1), 0.0)
        scores = self.pool_attn(self.ln_pool(hidden)).squeeze(-1).masked_fill(pad_mask, -1e9)
        w = torch.softmax(scores, dim=-1).masked_fill(pad_mask, 0.0)
        return (hidden * w.unsqueeze(-1)).sum(dim=1)


def _encode_clauses(emb: nn.Embedding, trunk: ShiftInvTrunk, stream_tokens: torch.Tensor) -> torch.Tensor:
    b, k, l = stream_tokens.shape
    hidden = emb(stream_tokens).view(b * k, l, D_MODEL)
    pad_mask = (stream_tokens == PAD).view(b * k, l)
    return trunk(hidden, pad_mask).view(b, k, D_MODEL)


class GatedDeltaNetBlock(nn.Module):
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

    def forward(self, hidden: torch.Tensor, reset_mask: torch.Tensor | None = None) -> torch.Tensor:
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
            k_t, v_t, q_t = k[:, t], v[:, t], q[:, t]
            a_t = alpha[:, t].unsqueeze(-1)
            b_t = beta[:, t].unsqueeze(-1)
            sk = torch.matmul(state, k_t.unsqueeze(-1)).squeeze(-1)
            upd = b_t * v_t - (a_t * b_t) * sk
            state = a_t.unsqueeze(-1) * state + upd.unsqueeze(-1) * k_t.unsqueeze(-2)
            o_t = torch.matmul(state, q_t.unsqueeze(-1)).squeeze(-1) * 0.25
            outs.append(o_t.reshape(b, D_MODEL))

        hidden = hidden + self.wo(torch.stack(outs, dim=1))
        hidden = hidden + self.ff2(F.gelu(self.ff1(self.ln2(hidden))))
        return hidden


class GatedDeltaNetFairModel(nn.Module):
    """1.11-GatedDeltaNet-Fair (pos_emb=0, ShiftInvTrunk + 2x GatedDeltaNetBlock)."""

    def __init__(self, vocab_size: int, ff_trunk: int = 168, ff_dn: int = 74) -> None:
        super().__init__()
        self.emb = nn.Embedding(int(vocab_size), D_MODEL, padding_idx=PAD)
        self.trunk = ShiftInvTrunk(ff_dim=ff_trunk)
        self.reset_proj = nn.Linear(1, D_MODEL, bias=False)
        self.blocks = nn.ModuleList([GatedDeltaNetBlock(ff_dim=ff_dn), GatedDeltaNetBlock(ff_dim=ff_dn)])
        self.readout = nn.Linear(D_MODEL, N_STATES, bias=True)
        _init_weights(self)

    def forward_stream(self, stream_tokens: torch.Tensor, reset_mask: torch.Tensor) -> torch.Tensor:
        h = _encode_clauses(self.emb, self.trunk, stream_tokens)
        h = h + self.reset_proj(reset_mask.to(dtype=h.dtype).unsqueeze(-1))
        for blk in self.blocks:
            h = blk(h, reset_mask)
        return self.readout(h)


def _apply_rope(x: torch.Tensor) -> torch.Tensor:
    _, _, k_len, d_h = x.shape
    half = d_h // 2
    inv_freq = torch.exp(
        -math.log(10000.0) * torch.arange(0, half, device=x.device, dtype=x.dtype) / float(half)
    )
    pos = torch.arange(k_len, device=x.device, dtype=x.dtype)
    angles = pos[:, None] * inv_freq[None, :]
    cos, sin = angles.cos()[None, None, :, :], angles.sin()[None, None, :, :]
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


class CausalTFRoPEBlock(nn.Module):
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
        causal = torch.triu(torch.ones(k_len, k_len, device=hidden.device, dtype=torch.bool), diagonal=1)
        w = torch.softmax(scores.masked_fill(causal[None, None, :, :], -1e9), dim=-1)
        out = (w @ v).transpose(1, 2).contiguous().view(b, k_len, D_MODEL)
        hidden = hidden + self.wo(out)
        return hidden + self.ff2(F.gelu(self.ff1(self.ln2(hidden))))


class CausalTFRoPEFairModel(nn.Module):
    """1.11-CausalTF-RoPE-Fair (pos_emb=0, ShiftInvTrunk + 2x CausalTFRoPEBlock)."""

    def __init__(self, vocab_size: int, ff_trunk: int = 168, ff_tf: int = 78) -> None:
        super().__init__()
        self.emb = nn.Embedding(int(vocab_size), D_MODEL, padding_idx=PAD)
        self.trunk = ShiftInvTrunk(ff_dim=ff_trunk)
        self.reset_proj = nn.Linear(1, D_MODEL, bias=False)
        self.blocks = nn.ModuleList([CausalTFRoPEBlock(ff_dim=ff_tf), CausalTFRoPEBlock(ff_dim=ff_tf)])
        self.readout = nn.Linear(D_MODEL, N_STATES, bias=True)
        _init_weights(self)

    def forward_stream(self, stream_tokens: torch.Tensor, reset_mask: torch.Tensor) -> torch.Tensor:
        h = _encode_clauses(self.emb, self.trunk, stream_tokens)
        h = h + self.reset_proj(reset_mask.to(dtype=h.dtype).unsqueeze(-1))
        for blk in self.blocks:
            h = blk(h)
        return self.readout(h)


class HybridKVBlock(nn.Module):
    """Standing 1.11 16-slot causal pointer-tape HybridKV block (d_kv=32, d_ff=64 >= d_kv)."""

    def __init__(self, d_kv: int = D_KV, m_kv: int = M_KV, ff_dim: int = 64) -> None:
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

    def forward(self, hidden: torch.Tensor, reset_mask: torch.Tensor | None = None) -> torch.Tensor:
        b, t_len, _ = hidden.shape
        x = self.ln1(hidden)
        x_prev = F.pad(x[:, :-1, :], (0, 0, 1, 0))
        if reset_mask is not None:
            x_prev = x_prev * (~reset_mask).to(dtype=x.dtype).unsqueeze(-1)
        g_all = torch.sigmoid(self.w_g(torch.cat([x, x_prev], dim=-1)))
        k_all = self.wk_tape(x_prev)
        v_all = self.wv_tape(x)
        q_all = self.wq_tape(x)

        k_tape = torch.zeros(b, self.m_kv, self.d_kv, device=hidden.device, dtype=hidden.dtype)
        v_tape = torch.zeros(b, self.m_kv, self.d_kv, device=hidden.device, dtype=hidden.dtype)
        filled = torch.zeros(b, self.m_kv, device=hidden.device, dtype=hidden.dtype)
        ptr = torch.zeros(b, self.m_kv, device=hidden.device, dtype=hidden.dtype)
        ptr[:, 0] = 1.0
        inv_sqrt = 1.0 / math.sqrt(float(self.d_kv))

        kv_outs = []
        for t in range(t_len):
            scores = torch.bmm(q_all[:, t : t + 1], k_tape.transpose(-1, -2)).squeeze(1) * inv_sqrt
            scores = scores + torch.log(filled.clamp_min(1e-8))
            attn = torch.softmax(scores, dim=-1)
            kv_t = torch.bmm(attn.unsqueeze(1), v_tape).squeeze(1)
            kv_outs.append(kv_t)

            g_t = g_all[:, t]  # [B, 1]
            w_t = g_t * ptr
            w_exp = w_t.unsqueeze(-1)
            k_tape = k_tape * (1.0 - w_exp) + w_exp * k_all[:, t : t + 1]
            v_tape = v_tape * (1.0 - w_exp) + w_exp * v_all[:, t : t + 1]
            filled = filled * (1.0 - w_t) + w_t
            ptr = (1.0 - g_t) * ptr + g_t * torch.roll(ptr, shifts=1, dims=-1)

        hidden = hidden + self.wo_kv(torch.stack(kv_outs, dim=1))
        return hidden + self.ff2(F.gelu(self.ff1(self.ln2(hidden))))


class IMM111BaselineModel(nn.Module):
    """1.11-IMM-Baseline: ShiftInvTrunk + Dual E_state/E_act + K=6 MultOp-Disentangled + 2-layer HybridKV."""

    def __init__(
        self,
        vocab_size: int,
        k_stages: int = 6,
        ff_trunk: int = 142,
        ff_head: int = 64,
        ff_kv: int = 64,
        n_train_entities: int = 64,
    ) -> None:
        super().__init__()
        self.k_stages = int(k_stages)
        self.emb = nn.Embedding(int(vocab_size), D_MODEL, padding_idx=PAD)
        self.trunk = ShiftInvTrunk(ff_dim=ff_trunk)

        self.state_ln = nn.LayerNorm(D_MODEL)
        self.state_ff1 = nn.Linear(D_MODEL, int(ff_head), bias=False)
        self.state_ff2 = nn.Linear(int(ff_head), D_MODEL, bias=False)
        self.w_state = nn.Linear(D_MODEL, D_STATE, bias=False)
        self.ln_state = nn.LayerNorm(D_STATE)

        self.act_ln = nn.LayerNorm(D_MODEL)
        self.act_ff1 = nn.Linear(D_MODEL, int(ff_head), bias=False)
        self.act_ff2 = nn.Linear(int(ff_head), D_MODEL, bias=False)
        self.w_act = nn.Linear(D_MODEL, D_STATE, bias=False)
        self.ln_act = nn.LayerNorm(D_STATE)

        self.act_head = nn.Linear(D_STATE, N_OPS, bias=True)
        self.adv_state_head = nn.Linear(D_STATE, N_STATES, bias=True)
        self.adv_act_head = nn.Linear(D_STATE, N_OPS, bias=True)

        self.base_skew = nn.Parameter(torch.zeros(N_OPS, D_STATE, D_STATE))
        self.w_base = nn.Linear(D_STATE, N_OPS, bias=True)
        self.stage_skew = nn.Parameter(torch.zeros(self.k_stages, D_STATE, D_STATE))
        self.w_gate = nn.Linear(D_STATE, self.k_stages, bias=True)
        self.readout = nn.Linear(D_STATE, N_STATES, bias=True)

        # 2-layer HybridKV pointer tape (16 slots, d_kv=32, ff=64 >= d_kv)
        self.kv_in = nn.Linear(D_STATE, D_KV, bias=False)
        self.kv_mix = nn.Linear(D_STATE, 1, bias=True)
        self.kv_blocks = nn.ModuleList([
            HybridKVBlock(D_KV, M_KV, ff_kv),
            HybridKVBlock(D_KV, M_KV, ff_kv),
        ])
        self.kv_out = nn.Linear(D_KV, N_STATES, bias=True)

        self.train_entity_bank = nn.Embedding(int(n_train_entities), self.k_stages)
        _init_weights(self)

    def encode_dual(self, stream_tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h_clause = _encode_clauses(self.emb, self.trunk, stream_tokens)
        hs = h_clause + self.state_ff2(F.gelu(self.state_ff1(self.state_ln(h_clause))))
        ha = h_clause + self.act_ff2(F.gelu(self.act_ff1(self.act_ln(h_clause))))
        return self.ln_state(self.w_state(hs)), self.ln_act(self.w_act(ha))

    def base_and_stages(self, u_seq: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        base_ops = cayley_so(self.base_skew)  # [10, 32, 32]
        base_w = torch.softmax(self.w_base(u_seq), dim=-1)  # [B, T, 10]
        a0 = torch.einsum("btr,rij->btij", base_w, base_ops)
        alpha_seq = torch.sigmoid(self.w_gate(u_seq))  # [B, T, 6]
        q_stages = cayley_so(self.stage_skew)  # [6, 32, 32]
        return a0, alpha_seq, q_stages

    def encode_stream_features(self, stream_tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        v_seq, u_seq = self.encode_dual(stream_tokens)
        a0, alpha_seq, q_stages = self.base_and_stages(u_seq)
        v0 = torch.einsum("btij,btj->bti", a0, v_seq)
        return v_seq, u_seq, v0, alpha_seq, q_stages

    @staticmethod
    def apply_stages_and_jacobian(
        v0: torch.Tensor,
        alpha: torch.Tensor,
        m: torch.Tensor,
        q_stages: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        b = v0.shape[0]
        m_len = v0[..., 0].numel() // b
        k_stages = q_stages.shape[0]
        p = torch.sigmoid(m)  # [B, K]
        v_flat = v0.reshape(b, m_len, D_STATE)
        al_flat = alpha.reshape(b, m_len, k_stages)
        x = v_flat.unsqueeze(-1)

        for k in range(k_stages):
            qk = q_stages[k]
            qkt = qk.transpose(-1, -2)
            pk = p[:, k].view(b, 1, 1, 1)
            ak = al_flat[..., k : k + 1].unsqueeze(-1)
            cols = k + 1
            x_perm = x.permute(2, 0, 1, 3).reshape(D_STATE, b * m_len * cols)
            xq = torch.matmul(qk, x_perm).reshape(D_STATE, b, m_len, cols).permute(1, 2, 0, 3)
            xqt = torch.matmul(qkt, x_perm).reshape(D_STATE, b, m_len, cols).permute(1, 2, 0, 3)
            dv_dm = ak.squeeze(-1) * pk.squeeze(-1) * (1.0 - pk.squeeze(-1)) * (xq[..., 0] - xqt[..., 0])
            xm = pk * xq + (1.0 - pk) * xqt
            x_upd = (1.0 - ak) * x + ak * xm
            x = torch.cat([x_upd, dv_dm.unsqueeze(-1)], dim=-1)

        return x[..., 0].reshape(v0.shape), x[..., 1:].reshape(*v0.shape, k_stages)

    def forward_kv_head(
        self,
        v_hat: torch.Tensor,
        reset_mask: torch.Tensor,
        logits_multop: torch.Tensor,
    ) -> torch.Tensor:
        kv_h = self.kv_in(v_hat)
        for blk in self.kv_blocks:
            kv_h = blk(kv_h, reset_mask)
        kv_lg = self.kv_out(kv_h)
        mix = torch.sigmoid(self.kv_mix(v_hat))  # [B, T, 1]
        return logits_multop + mix * kv_lg

    def commutator_loss(self, q_stages: torch.Tensor) -> torch.Tensor:
        loss = q_stages.new_zeros(())
        cnt = 0
        for i in range(self.k_stages):
            for j in range(i + 1, self.k_stages):
                c = q_stages[i] @ q_stages[j] - q_stages[j] @ q_stages[i]
                loss = loss + (c * c).mean()
                cnt += 1
        return loss / float(max(cnt, 1))

    @staticmethod
    def _walsh_starts(b: int, k: int, n_starts: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        base = [
            [0.0] * k,
            [1.5 if (j % 2 == 0) else -1.5 for j in range(k)],
            [1.5 if ((j // 2) % 2 == 0) else -1.5 for j in range(k)],
            [1.5 if (((j + j // 2) % 2) == 0) else -1.5 for j in range(k)],
        ]
        return torch.tensor(base[: int(n_starts)], device=device, dtype=dtype).unsqueeze(0).expand(b, -1, -1).clone()

    def gn_rls_solve(
        self,
        v0_obs: torch.Tensor,
        alpha_obs: torch.Tensor,
        v_tgt: torch.Tensor,
        valid_mask: torch.Tensor,
        q_stages: torch.Tensor,
        gamma: float = 0.3,
        damping: float = 0.02,
        n_iters: int = 4,
        n_starts: int = 4,
        m_prior: torch.Tensor | None = None,
        diff_last_only: bool = False,
        weights: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Damped GN-RLS solver returning (m_best, H_inv_best, min_res)."""
        b, m_len, _ = v0_obs.shape
        s = int(n_starts)
        dev = v0_obs.device
        dtype = torch.float32

        v0_f = v0_obs.to(dtype=dtype).unsqueeze(1).expand(b, s, m_len, D_STATE).reshape(b * s, m_len, D_STATE)
        al_f = alpha_obs.to(dtype=dtype).unsqueeze(1).expand(b, s, m_len, self.k_stages).reshape(b * s, m_len, self.k_stages)
        vt_f = v_tgt.to(dtype=dtype).unsqueeze(1).expand(b, s, m_len, D_STATE).reshape(b * s, m_len, D_STATE)
        vm_f = valid_mask.to(dtype=dtype).unsqueeze(1).expand(b, s, m_len).reshape(b * s, m_len)
        if weights is not None:
            vm_f = vm_f * weights.to(dtype=dtype).unsqueeze(1).expand(b, s, m_len).reshape(b * s, m_len)
        q_f = q_stages.to(dtype=dtype)

        if m_prior is None:
            mp_f = torch.zeros(b * s, self.k_stages, device=dev, dtype=dtype)
        else:
            mp_f = m_prior.to(dtype=dtype).unsqueeze(1).expand(b, s, self.k_stages).reshape(b * s, self.k_stages)

        m = self._walsh_starts(b, self.k_stages, s, dev, dtype).reshape(b * s, self.k_stages)
        if m_prior is not None:
            m = m + mp_f
        eye_k = torch.eye(self.k_stages, device=dev, dtype=dtype).unsqueeze(0).expand(b * s, self.k_stages, self.k_stages)

        def _step(v0_i: torch.Tensor, al_i: torch.Tensor, vt_i: torch.Tensor, q_i: torch.Tensor, m_i: torch.Tensor, mp_i: torch.Tensor) -> torch.Tensor:
            v_pred, jac = self.apply_stages_and_jacobian(v0_i, al_i, m_i, q_i)
            err = (vt_i - v_pred) * vm_f.unsqueeze(-1)
            jw = jac * vm_f.sqrt().view(b * s, m_len, 1, 1)
            jtj = torch.einsum("bmdk,bmdl->bkl", jw, jw)
            jtr = torch.einsum("bmdk,bmd->bk", jac * vm_f.view(b * s, m_len, 1, 1), err)
            h_mat = jtj + (float(gamma) + float(damping)) * eye_k
            grad = jtr - float(gamma) * (m_i - mp_i)
            delta = torch.linalg.solve(h_mat, grad.unsqueeze(-1)).squeeze(-1)
            return (m_i + delta).clamp(-8.0, 8.0)

        for it in range(int(n_iters)):
            if diff_last_only and it < int(n_iters) - 1:
                with torch.no_grad():
                    m = _step(v0_f.detach(), al_f.detach(), vt_f.detach(), q_f.detach(), m, mp_f.detach())
            else:
                m = _step(v0_f, al_f, vt_f, q_f, m, mp_f)

        v_pred, jac = self.apply_stages_and_jacobian(v0_f, al_f, m, q_f)
        err = (vt_f - v_pred) * vm_f.sqrt().unsqueeze(-1)
        jw = jac * vm_f.sqrt().view(b * s, m_len, 1, 1)
        jtj = torch.einsum("bmdk,bmdl->bkl", jw, jw)
        h_inv_all = torch.linalg.solve(jtj + float(gamma) * eye_k, eye_k)
        res = 0.5 * (err * err).sum(dim=(-1, -2)) + 0.5 * float(gamma) * ((m - mp_f) ** 2).sum(dim=-1)
        res = res.view(b, s)
        best = res.argmin(dim=1)
        ar = torch.arange(b, device=dev)
        return m.view(b, s, self.k_stages)[ar, best], h_inv_all.view(b, s, self.k_stages, self.k_stages)[ar, best], res.min(dim=1).values
