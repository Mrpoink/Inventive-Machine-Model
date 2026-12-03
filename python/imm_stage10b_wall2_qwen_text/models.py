"""Stage 10b matched neural models for Task B1 (ProPara) and Task B2 (LongMemEval)."""

from __future__ import annotations

import math
from typing import Any

import torch
from torch import nn
import torch.nn.functional as F


def _apply_rope(x: torch.Tensor) -> torch.Tensor:
    """Apply 1D RoPE across sequence dim T for tensor [B, H, T, D_h]."""
    _, _, t_len, d_h = x.shape
    half = d_h // 2
    pos = torch.arange(t_len, device=x.device, dtype=x.dtype)
    freq = torch.exp(
        -math.log(10000.0) * torch.arange(half, device=x.device, dtype=x.dtype) / float(half)
    )
    ang = pos[:, None] * freq[None, :]
    cos = torch.cos(ang)[None, None, :, :]
    sin = torch.sin(ang)[None, None, :, :]
    return torch.cat([x[..., :half] * cos - x[..., half:] * sin, x[..., :half] * sin + x[..., half:] * cos], dim=-1)


class CausalRoPEBlock(nn.Module):
    """Pre-LN causal attention block with 1D RoPE and GELU FFN (d_ff >= d_model)."""

    def __init__(self, d_model: int, d_ff: int, n_heads: int = 4) -> None:
        super().__init__()
        assert d_ff >= d_model
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.d_h = self.d_model // self.n_heads
        self.ln1 = nn.LayerNorm(self.d_model)
        self.wq = nn.Linear(self.d_model, self.d_model, bias=False)
        self.wk = nn.Linear(self.d_model, self.d_model, bias=False)
        self.wv = nn.Linear(self.d_model, self.d_model, bias=False)
        self.wo = nn.Linear(self.d_model, self.d_model, bias=False)
        self.ln2 = nn.LayerNorm(self.d_model)
        self.ff1 = nn.Linear(self.d_model, int(d_ff), bias=False)
        self.ff2 = nn.Linear(int(d_ff), self.d_model, bias=False)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        b, t_len, d = h.shape
        x = self.ln1(h)
        q = _apply_rope(self.wq(x).view(b, t_len, self.n_heads, self.d_h).transpose(1, 2))
        k = _apply_rope(self.wk(x).view(b, t_len, self.n_heads, self.d_h).transpose(1, 2))
        v = self.wv(x).view(b, t_len, self.n_heads, self.d_h).transpose(1, 2)
        logits = (q @ k.transpose(-1, -2)) / math.sqrt(float(self.d_h))
        cm = torch.triu(torch.ones(t_len, t_len, dtype=torch.bool, device=h.device), diagonal=1)
        logits = logits.masked_fill(cm[None, None], -1e9)
        attn = torch.softmax(logits, dim=-1)
        out = self.wo((attn @ v).transpose(1, 2).contiguous().view(b, t_len, d))
        h = h + out
        return h + self.ff2(F.gelu(self.ff1(self.ln2(h))))


class GatedDeltaNetBlock(nn.Module):
    """Causal multi-head Gated DeltaNet block with L2-normalized keys and Householder-delta update."""

    def __init__(self, d_model: int, d_ff: int, n_heads: int = 4) -> None:
        super().__init__()
        assert d_ff >= d_model
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.d_h = self.d_model // self.n_heads
        self.ln1 = nn.LayerNorm(self.d_model)
        self.wq = nn.Linear(self.d_model, self.d_model, bias=False)
        self.wk = nn.Linear(self.d_model, self.d_model, bias=False)
        self.wv = nn.Linear(self.d_model, self.d_model, bias=False)
        self.w_alpha = nn.Linear(self.d_model, self.n_heads, bias=True)
        self.w_beta = nn.Linear(self.d_model, self.n_heads, bias=True)
        self.wo = nn.Linear(self.d_model, self.d_model, bias=False)
        self.ln2 = nn.LayerNorm(self.d_model)
        self.ff1 = nn.Linear(self.d_model, int(d_ff), bias=False)
        self.ff2 = nn.Linear(int(d_ff), self.d_model, bias=False)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        b, t_len, _ = hidden.shape
        x = self.ln1(hidden)
        q = self.wq(x).view(b, t_len, self.n_heads, self.d_h)
        k = F.normalize(self.wk(x).view(b, t_len, self.n_heads, self.d_h), p=2, dim=-1, eps=1e-6)
        v = self.wv(x).view(b, t_len, self.n_heads, self.d_h)
        alpha = torch.sigmoid(self.w_alpha(x)).clamp_min(1e-6)
        beta = 2.0 * torch.sigmoid(self.w_beta(x))

        chunk = 16 if t_len >= 16 else max(t_len, 1)
        pad = (chunk - (t_len % chunk)) % chunk
        if pad > 0:
            q = F.pad(q, (0, 0, 0, 0, 0, pad))
            k = F.pad(k, (0, 0, 0, 0, 0, pad))
            v = F.pad(v, (0, 0, 0, 0, 0, pad))
            alpha = F.pad(alpha, (0, 0, 0, pad), value=1.0)
            beta = F.pad(beta, (0, 0, 0, pad), value=0.0)

        nc = q.shape[1] // chunk
        bh = b * self.n_heads
        K = k.transpose(1, 2).reshape(bh, nc, chunk, self.d_h)
        V = v.transpose(1, 2).reshape(bh, nc, chunk, self.d_h)
        Q = q.transpose(1, 2).reshape(bh, nc, chunk, self.d_h)
        A_m = alpha.transpose(1, 2).reshape(bh, nc, chunk)
        B_m = beta.transpose(1, 2).reshape(bh, nc, chunk)

        cs_g = torch.cumsum(torch.log(A_m), dim=-1)
        g_m = torch.exp(cs_g)
        g_end = g_m[:, :, -1]

        tril_strict = torch.tril(torch.ones(chunk, chunk, device=hidden.device, dtype=torch.bool), diagonal=-1)
        tril_incl = torch.tril(torch.ones(chunk, chunk, device=hidden.device, dtype=torch.bool), diagonal=0)
        ratio = torch.exp((cs_g.unsqueeze(-1) - cs_g.unsqueeze(-2)).masked_fill(~tril_incl, -1e9)) * tril_incl.to(hidden.dtype)

        A_mat = B_m.unsqueeze(-1) * (ratio * tril_strict.to(hidden.dtype)) * torch.matmul(K, K.transpose(-1, -2))
        eye = torch.eye(chunk, device=hidden.device, dtype=hidden.dtype).view(1, 1, chunk, chunk).expand(bh, nc, chunk, chunk)
        T_inv = torch.linalg.solve_triangular(eye + A_mat, eye, upper=False)
        U_base = torch.matmul(T_inv, B_m.unsqueeze(-1) * V)
        W_k = torch.matmul(T_inv, (B_m * g_m).unsqueeze(-1) * K)
        QK = torch.matmul(Q, K.transpose(-1, -2)) * ratio
        y_intra = torch.matmul(QK, U_base)
        K_end = K * (g_end.unsqueeze(-1) / g_m).unsqueeze(-1)

        state = torch.zeros(bh, self.d_h, self.d_h, device=hidden.device, dtype=hidden.dtype)
        outs: list[torch.Tensor] = []
        for c_idx in range(nc):
            SW = torch.bmm(state, W_k[:, c_idx].transpose(-1, -2)).transpose(-1, -2)
            U_c = U_base[:, c_idx] - SW
            SQ = torch.bmm(state, Q[:, c_idx].transpose(-1, -2)).transpose(-1, -2)
            outs.append(g_m[:, c_idx].unsqueeze(-1) * SQ + y_intra[:, c_idx] - torch.bmm(QK[:, c_idx], SW))
            state = g_end[:, c_idx].unsqueeze(-1).unsqueeze(-1) * state + torch.bmm(U_c.transpose(-1, -2), K_end[:, c_idx])

        inv_sqrt = 1.0 / math.sqrt(float(self.d_h))
        r_seq = (torch.cat(outs, dim=1)[:, :t_len] * inv_sqrt).view(b, self.n_heads, t_len, self.d_h).transpose(1, 2).reshape(b, t_len, self.d_model)
        hidden = hidden + self.wo(r_seq)
        return hidden + self.ff2(F.gelu(self.ff1(self.ln2(hidden))))


# =====================================================================
# Task B1 Models (ProPara, all strictly within [85,500, 94,500] params)
# =====================================================================


class CausalHeadB1(nn.Module):
    """10b-Qwen3-CausalHead: 1024 -> 64 bottleneck + 2 Pre-LN RoPE layers (d_ff=76)."""

    def __init__(self, d_in: int = 1024, d_model: int = 64, n_classes: int = 3) -> None:
        super().__init__()
        self.proj_down = nn.Linear(d_in, 32, bias=False)
        self.proj_up = nn.Linear(32, d_model, bias=False)
        self.ln_in = nn.LayerNorm(d_model)
        self.blocks = nn.ModuleList([CausalRoPEBlock(d_model, d_ff=76, n_heads=4) for _ in range(2)])
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, n_classes)

    def forward(self, h_mid: torch.Tensor) -> torch.Tensor:
        h = self.ln_in(self.proj_up(self.proj_down(h_mid.float())))
        for blk in self.blocks:
            h = blk(h)
        return self.head(self.ln_f(h))


class GatedDeltaNetB1(nn.Module):
    """10b-Qwen3-GatedDeltaNet: 1024 -> 64 bottleneck + 2 GatedDeltaNet layers (d_ff=74)."""

    def __init__(self, d_in: int = 1024, d_model: int = 64, n_classes: int = 3) -> None:
        super().__init__()
        self.proj_down = nn.Linear(d_in, 32, bias=False)
        self.proj_up = nn.Linear(32, d_model, bias=False)
        self.ln_in = nn.LayerNorm(d_model)
        self.blocks = nn.ModuleList([GatedDeltaNetBlock(d_model, d_ff=74, n_heads=4) for _ in range(2)])
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, n_classes)

    def forward(self, h_mid: torch.Tensor) -> torch.Tensor:
        h = self.ln_in(self.proj_up(self.proj_down(h_mid.float())))
        for blk in self.blocks:
            h = blk(h)
        return self.head(self.ln_f(h))


class IMMv2ProParaModel(nn.Module):
    """10b-Qwen3-IMMv2 (Episodic / Persistent): Stop-Sign E_obs_whitened + MultOp (d_m=6) + GN-RLS."""

    def __init__(
        self,
        d_in: int = 1024,
        d_model: int = 64,
        d_m: int = 6,
        n_classes: int = 3,
        rank: int = 6,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.d_m = int(d_m)
        self.n_classes = int(n_classes)

        # Stop-Sign E_obs_whitened branch (1024 -> 16 -> 64 -> 80 -> 64)
        self.obs_down = nn.Linear(d_in, 16, bias=False)
        self.obs_up = nn.Linear(16, d_model, bias=False)
        self.obs_ln1 = nn.LayerNorm(d_model)
        self.obs_ff1 = nn.Linear(d_model, 80)
        self.obs_ff2 = nn.Linear(80, d_model)
        self.obs_ln_raw = nn.LayerNorm(d_model, elementwise_affine=False)
        # Downstream projection applied strictly to DETACHED e_obs
        self.obs_to_sigma = nn.Linear(d_model, d_model, bias=False)

        # Base causal transition path (1024 -> 16 -> 64)
        self.sig_down = nn.Linear(d_in, 16, bias=False)
        self.sig_up = nn.Linear(16, d_model, bias=False)
        self.sig_ln = nn.LayerNorm(d_model)
        self.pair_proj = nn.Linear(2 * d_model, d_model, bias=False)
        self.gru = nn.GRUCell(d_model, d_model)

        # MultOp: d_m=6 Cayley orthogonal stages in SO(64)
        self.U = nn.Parameter(torch.randn(self.d_m, d_model, rank) * 0.15)
        self.V = nn.Parameter(torch.randn(self.d_m, d_model, rank) * 0.15)
        self.w_gate = nn.Linear(2 * d_model, self.d_m, bias=True)
        self.readout = nn.Linear(d_model, n_classes, bias=True)

    def encode_e_obs_raw(self, h_mid: torch.Tensor) -> torch.Tensor:
        """Whitened E_obs representation (prior to stop-sign detach)."""
        z = self.obs_ln1(self.obs_up(self.obs_down(h_mid.float())))
        z = z + self.obs_ff2(F.gelu(self.obs_ff1(z)))
        return self.obs_ln_raw(z)

    def encode_e_obs_whitened(self, h_mid: torch.Tensor) -> torch.Tensor:
        """Stop-sign detached E_obs_whitened."""
        return self.encode_e_obs_raw(h_mid).detach()

    def cayley_stages(self) -> torch.Tensor:
        skew = self.U @ self.V.transpose(-1, -2) - self.V @ self.U.transpose(-1, -2)
        eye = torch.eye(self.d_model, device=skew.device, dtype=skew.dtype).unsqueeze(0)
        return torch.linalg.solve(eye + skew, eye - skew)

    def extract_base_trajectory(self, h_mid: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Causal base trajectory: returns v0 [B, T, D], gates g [B, T, d_m], y_obs [B, T, D]."""
        s_seq = self.sig_ln(self.sig_up(self.sig_down(h_mid.float())))
        e_obs = self.encode_e_obs_whitened(h_mid)  # STOP-SIGN DETACH!
        y_obs = self.obs_to_sigma(e_obs)

        b, t_len, d = s_seq.shape
        h = torch.zeros(b, d, device=s_seq.device, dtype=s_seq.dtype)
        v_prev = torch.zeros(b, d, device=s_seq.device, dtype=s_seq.dtype)
        v0_list, g_list = [], []
        for t in range(t_len):
            s_t = s_seq[:, t]
            inp = self.pair_proj(torch.cat([s_t, s_t - v_prev], dim=-1))
            h = self.gru(inp, h)
            g_t = torch.sigmoid(self.w_gate(torch.cat([s_t, h], dim=-1)))
            v0 = s_t + 0.25 * h
            v_prev = v0
            v0_list.append(v0)
            g_list.append(g_t)
        return torch.stack(v0_list, dim=1), torch.stack(g_list, dim=1), y_obs

    def compose_and_jacobian(
        self,
        v0: torch.Tensor,
        g: torch.Tensor,
        m: torch.Tensor,
        Q: torch.Tensor,
        need_jac: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Bidirectional contractive MultOp chain (1-g)I + g*(p Q + (1-p) Q^T)."""
        p = torch.sigmoid(m)
        dp = p * (1.0 - p)
        cur = v0
        deltas = []
        eye = torch.eye(self.d_model, device=v0.device, dtype=v0.dtype)
        qt = Q.transpose(-1, -2)
        q_diff = Q - qt
        qt_m_i = qt - eye.unsqueeze(0)

        for k in range(self.d_m):
            gk = g[..., k : k + 1]
            pk = p[..., k : k + 1]
            if need_jac:
                deltas.append(gk * dp[..., k : k + 1] * torch.einsum("ij,...j->...i", q_diff[k], cur))
            step_vec = torch.einsum("ij,...j->...i", qt_m_i[k], cur) + pk * torch.einsum(
                "ij,...j->...i", q_diff[k], cur
            )
            cur = cur + gk * step_vec

        if not need_jac:
            return cur, None

        batch_shape = v0.shape[:-1]
        jac_cols: list[torch.Tensor] = [None] * self.d_m  # type: ignore[list-item]
        suf = eye.view(*([1] * len(batch_shape)), self.d_model, self.d_model).expand(
            *batch_shape, self.d_model, self.d_model
        )
        for k in range(self.d_m - 1, -1, -1):
            jac_cols[k] = torch.einsum("...ij,...j->...i", suf, deltas[k])
            if k > 0:
                gk = g[..., k].unsqueeze(-1).unsqueeze(-1)
                pk = p[..., k].unsqueeze(-1).unsqueeze(-1)
                st = eye + gk * (qt_m_i[k] + pk * q_diff[k])
                suf = torch.matmul(suf, st)
        return cur, torch.stack(jac_cols, dim=-1)


def solve_gn_rls_b1(
    model: IMMv2ProParaModel,
    v0_obs: torch.Tensor,
    g_obs: torch.Tensor,
    y_obs: torch.Tensor,
    Q: torch.Tensor,
    gamma: float,
    n_steps: int = 3,
    init_m: torch.Tensor | None = None,
    init_jtj: torch.Tensor | None = None,
    init_u: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Damped Gauss-Newton RLS solver supporting warm/persistent prior sufficient stats."""
    b, m_cnt, _ = v0_obs.shape
    k = model.d_m
    dev = v0_obs.device
    dtype = v0_obs.dtype
    m = init_m.clone() if init_m is not None else torch.zeros(b, k, device=dev, dtype=dtype)
    eye_k = torch.eye(k, device=dev, dtype=dtype).unsqueeze(0)
    base_jtj = init_jtj if init_jtj is not None else torch.zeros(b, k, k, device=dev, dtype=dtype)
    base_u = init_u if init_u is not None else torch.zeros(b, k, device=dev, dtype=dtype)

    if m_cnt == 0:
        return m, base_jtj.clone(), base_u.clone()

    for _ in range(int(n_steps)):
        m_exp = m.unsqueeze(1).expand(b, m_cnt, k)
        pred, jac = model.compose_and_jacobian(v0_obs, g_obs, m_exp, Q, need_jac=True)
        assert jac is not None
        res = y_obs - pred
        jtj = base_jtj + torch.einsum("bmdi,bmdj->bij", jac, jac)
        rhs = base_u + torch.einsum("bmdi,bmd->bi", jac, res) - float(gamma) * m
        dm = torch.linalg.solve(jtj + float(gamma) * eye_k, rhs.unsqueeze(-1)).squeeze(-1)
        m = (m + dm).clamp(-5.0, 5.0)

    m_exp = m.unsqueeze(1).expand(b, m_cnt, k)
    _, jac_f = model.compose_and_jacobian(v0_obs, g_obs, m_exp, Q, need_jac=True)
    assert jac_f is not None
    jtj_f = base_jtj + torch.einsum("bmdi,bmdj->bij", jac_f, jac_f)
    res_f = y_obs - model.compose_and_jacobian(v0_obs, g_obs, m_exp, Q, need_jac=False)[0]
    u_f = base_u + torch.einsum("bmdi,bmd->bi", jac_f, res_f)
    return m, jtj_f, u_f


# =====================================================================
# Task B2 Models (LongMemEval, both strictly within [1,140,000, 1,260,000])
# =====================================================================


class CrossAttnPrefixLayer(nn.Module):
    """Pre-LN multi-head cross-attention + FFN refining P=8 soft prefix queries."""

    def __init__(self, d_model: int = 128, d_ff: int = 384, n_heads: int = 8) -> None:
        super().__init__()
        assert d_ff >= d_model
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.d_h = self.d_model // self.n_heads
        self.ln_q = nn.LayerNorm(self.d_model)
        self.ln_kv = nn.LayerNorm(self.d_model)
        self.wq = nn.Linear(self.d_model, self.d_model, bias=False)
        self.wk = nn.Linear(self.d_model, self.d_model, bias=False)
        self.wv = nn.Linear(self.d_model, self.d_model, bias=False)
        self.wo = nn.Linear(self.d_model, self.d_model, bias=False)
        self.ln2 = nn.LayerNorm(self.d_model)
        self.ff1 = nn.Linear(self.d_model, int(d_ff), bias=False)
        self.ff2 = nn.Linear(int(d_ff), self.d_model, bias=False)

    def forward(self, q_lat: torch.Tensor, mem: torch.Tensor, mem_mask: torch.Tensor | None = None) -> torch.Tensor:
        b, p, d = q_lat.shape
        m = mem.shape[1]
        qn = self.ln_q(q_lat)
        kvn = self.ln_kv(mem)
        q = self.wq(qn).view(b, p, self.n_heads, self.d_h).transpose(1, 2)
        k = self.wk(kvn).view(b, m, self.n_heads, self.d_h).transpose(1, 2)
        v = self.wv(kvn).view(b, m, self.n_heads, self.d_h).transpose(1, 2)
        logits = (q @ k.transpose(-1, -2)) / math.sqrt(float(self.d_h))
        if mem_mask is not None:
            logits = logits.masked_fill(~mem_mask[:, None, None, :], -1e9)
        attn = torch.softmax(logits, dim=-1)
        out = self.wo((attn @ v).transpose(1, 2).contiguous().view(b, p, d))
        q_lat = q_lat + out
        return q_lat + self.ff2(F.gelu(self.ff1(self.ln2(q_lat))))


class GatedDeltaNetAdapterB2(nn.Module):
    """10b-Qwen3-GatedDeltaNet-Adapter (~1.20M params): 1024->128 + 2 GatedDeltaNet layers + P=8 prefix."""

    def __init__(
        self,
        d_qwen: int = 1024,
        d_model: int = 128,
        p_prefix: int = 8,
        d_ff_dn: int = 904,
        d_ff_ca: int = 384,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.p_prefix = int(p_prefix)
        self.turn_proj = nn.Linear(d_qwen, d_model)
        self.turn_ln = nn.LayerNorm(d_model)
        self.q_proj = nn.Linear(d_qwen, d_model)
        self.q_ln = nn.LayerNorm(d_model)
        self.sess_emb = nn.Embedding(32, d_model)

        self.blocks = nn.ModuleList(
            [GatedDeltaNetBlock(d_model=d_model, d_ff=d_ff_dn, n_heads=8) for _ in range(2)]
        )
        self.prefix_queries = nn.Parameter(torch.randn(1, p_prefix, d_model) * 0.02)
        self.cross_attn = CrossAttnPrefixLayer(d_model=d_model, d_ff=d_ff_ca, n_heads=8)
        self.out_proj = nn.Linear(d_model, d_qwen)
        self.out_ln = nn.LayerNorm(d_qwen)

        self.rel_gate = nn.Sequential(nn.Linear(2 * d_model + 2, 64), nn.GELU(), nn.Linear(64, 1))
        self.abs_head = nn.Sequential(nn.Linear(2 * d_model + 2, 64), nn.GELU(), nn.Linear(64, 1))

    def forward(
        self,
        session_turn_hmid: torch.Tensor,  # [B, T, 1024]
        turn_session_ids: torch.Tensor,   # [B, T]
        h_q_mid: torch.Tensor,            # [B, L_q, 1024] or [B, 1024]
        turn_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        h_turns_in = session_turn_hmid.float()
        q_pool_in = h_q_mid.float().mean(dim=1) if h_q_mid.dim() == 3 else h_q_mid.float()

        h = self.turn_ln(self.turn_proj(h_turns_in)) + self.sess_emb(turn_session_ids.clamp(0, 31))
        for blk in self.blocks:
            h = blk(h)

        q_vec = self.q_ln(self.q_proj(q_pool_in))
        q_lat = self.prefix_queries.expand(h.shape[0], -1, -1) + q_vec.unsqueeze(1)
        pref_lat = self.cross_attn(q_lat, h, mem_mask=turn_mask)

        # Relevance & abstention features (strictly from inputs, zero oracle!)
        h_norm = F.normalize(h, p=2, dim=-1)
        q_norm = F.normalize(q_vec, p=2, dim=-1).unsqueeze(-1)
        sims = torch.bmm(h_norm, q_norm).squeeze(-1)
        if turn_mask is not None:
            sims = sims.masked_fill(~turn_mask, -1.0)
        max_sim = sims.max(dim=-1, keepdim=True).values
        mean_sim = sims.clamp_min(-1.0).mean(dim=-1, keepdim=True)
        mem_summary = h.mean(dim=1)
        gate_feats = torch.cat([q_vec, mem_summary, max_sim, mean_sim], dim=-1)
        rel_g = torch.sigmoid(self.rel_gate(gate_feats))
        abs_logit = self.abs_head(gate_feats).squeeze(-1)

        s_pref = rel_g.unsqueeze(-1) * self.out_ln(self.out_proj(pref_lat))
        return {
            "s_pref": s_pref.to(torch.bfloat16),
            "rel_gate": rel_g.squeeze(-1),
            "abs_logit": abs_logit,
        }


class HybridKVLayer(nn.Module):
    """Pre-LN self-attention + FFN layer operating over the 16-slot HybridKV pointer tape."""

    def __init__(self, d_model: int = 128, d_ff: int = 448, n_heads: int = 8) -> None:
        super().__init__()
        assert d_ff >= d_model
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.d_h = self.d_model // self.n_heads
        self.ln1 = nn.LayerNorm(self.d_model)
        self.wq = nn.Linear(self.d_model, self.d_model, bias=False)
        self.wk = nn.Linear(self.d_model, self.d_model, bias=False)
        self.wv = nn.Linear(self.d_model, self.d_model, bias=False)
        self.wo = nn.Linear(self.d_model, self.d_model, bias=False)
        self.ln2 = nn.LayerNorm(self.d_model)
        self.ff1 = nn.Linear(self.d_model, int(d_ff), bias=False)
        self.ff2 = nn.Linear(int(d_ff), self.d_model, bias=False)

    def forward(self, slots: torch.Tensor, slot_mask: torch.Tensor | None = None) -> torch.Tensor:
        b, m, d = slots.shape
        x = self.ln1(slots)
        q = self.wq(x).view(b, m, self.n_heads, self.d_h).transpose(1, 2)
        k = self.wk(x).view(b, m, self.n_heads, self.d_h).transpose(1, 2)
        v = self.wv(x).view(b, m, self.n_heads, self.d_h).transpose(1, 2)
        logits = (q @ k.transpose(-1, -2)) / math.sqrt(float(self.d_h))
        if slot_mask is not None:
            logits = logits.masked_fill(~slot_mask[:, None, None, :], -1e9)
        attn = torch.softmax(logits, dim=-1)
        out = self.wo((attn @ v).transpose(1, 2).contiguous().view(b, m, d))
        slots = slots + out
        return slots + self.ff2(F.gelu(self.ff1(self.ln2(slots))))


class IMMv2HybridAdapterB2(nn.Module):
    """10b-Qwen3-IMMv2-Hybrid (~1.20M params):
    Stop-Sign E_obs_whitened + MultOp + Q_out CUSUM drift reset + HardChi2 haystack gate
    + Zero-Oracle Online-EM K_cab=8 router + 2-layer HybridKV 16-slot tape + P=8 soft prefix.
    """

    def __init__(
        self,
        d_qwen: int = 1024,
        d_model: int = 128,
        d_obs: int = 64,
        d_m: int = 6,
        k_cab: int = 8,
        m_kv: int = 16,
        p_prefix: int = 8,
        d_ff_kv: int = 496,
        d_ff_ca: int = 384,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.d_obs = int(d_obs)
        self.d_m = int(d_m)
        self.k_cab = int(k_cab)
        self.m_kv = int(m_kv)
        self.p_prefix = int(p_prefix)

        # 1. Stop-Sign E_obs_whitened (1024 -> 128 -> 64 -> 192 -> 64)
        self.obs_proj = nn.Linear(d_qwen, d_model)
        self.obs_ln1 = nn.LayerNorm(d_model)
        self.obs_down = nn.Linear(d_model, d_obs)
        self.obs_ff1 = nn.Linear(d_obs, 192)
        self.obs_ff2 = nn.Linear(192, d_obs)
        self.obs_ln_raw = nn.LayerNorm(d_obs, elementwise_affine=False)

        # 2. Turn H_mid value encoder & Query encoder (1024 -> 128)
        self.turn_proj = nn.Linear(d_qwen, d_model)
        self.turn_ln = nn.LayerNorm(d_model)
        self.sess_emb = nn.Embedding(32, d_model)
        self.q_proj = nn.Linear(d_qwen, d_model)
        self.q_ln = nn.LayerNorm(d_model)

        # 3. MultOp + Q_out subspace projection (float32 no_grad scan during stream rollout)
        self.U = nn.Parameter(torch.randn(self.d_m, d_obs, 8) * 0.15)
        self.V = nn.Parameter(torch.randn(self.d_m, d_obs, 8) * 0.15)
        self.q_out_basis = nn.Linear(d_obs, 16, bias=False)
        self.drawer_to_mem = nn.Linear(d_obs, d_model)

        # 4. HybridKV write-gate + 2-layer 16-slot pointer tape (d_ff_kv >= 128)
        self.write_gate_net = nn.Sequential(
            nn.Linear(d_model * 2 + 3, 128),
            nn.GELU(),
            nn.Linear(128, 1),
        )
        self.kv_layers = nn.ModuleList([HybridKVLayer(d_model=d_model, d_ff=d_ff_kv, n_heads=8) for _ in range(2)])

        # 5. Query-gated cross-attention synthesizing P=8 soft prefix -> 1024
        self.prefix_queries = nn.Parameter(torch.randn(1, p_prefix, d_model) * 0.02)
        self.cross_attn = CrossAttnPrefixLayer(d_model=d_model, d_ff=d_ff_ca, n_heads=8)
        self.out_proj = nn.Linear(d_model, d_qwen)
        self.out_ln = nn.LayerNorm(d_qwen)

        # 6. Relevance gate (zero-drift on unrelated General-Chat) & Abstention head
        self.rel_gate = nn.Sequential(nn.Linear(2 * d_model + 4, 64), nn.GELU(), nn.Linear(64, 1))
        self.abs_head = nn.Sequential(nn.Linear(2 * d_model + 4, 64), nn.GELU(), nn.Linear(64, 1))

    def encode_e_obs_raw(self, h_turn: torch.Tensor) -> torch.Tensor:
        z = self.obs_down(F.gelu(self.obs_ln1(self.obs_proj(h_turn.float()))))
        z = z + self.obs_ff2(F.gelu(self.obs_ff1(z)))
        return self.obs_ln_raw(z)

    def encode_e_obs_whitened(self, h_turn: torch.Tensor) -> torch.Tensor:
        """Stop-sign detached E_obs_whitened."""
        return self.encode_e_obs_raw(h_turn).detach()

    def cayley_stages(self) -> torch.Tensor:
        skew = self.U @ self.V.transpose(-1, -2) - self.V @ self.U.transpose(-1, -2)
        eye = torch.eye(self.d_obs, device=skew.device, dtype=skew.dtype).unsqueeze(0)
        return torch.linalg.solve(eye + skew, eye - skew)

    @torch.no_grad()
    def stream_scan_mechanisms(
        self,
        e_obs: torch.Tensor,          # [B, T, d_obs] float32 detached
        q_obs: torch.Tensor,          # [B, d_obs] float32 detached
        turn_mask: torch.Tensor | None,
        *,
        cusum_nu: float = 2.5,
        cusum_h: float = 6.0,
        chi2_thresh: float = 6.0,
        rho_em: float = 0.08,
        sigma_em: float = 1.0,
        lam_reset: float = 0.2,
    ) -> dict[str, torch.Tensor]:
        """Float32 no_grad stream scan: HardChi2 gate, Zero-Oracle Online-EM (K_cab=8), Q_out CUSUM drift reset."""
        b, t_len, d = e_obs.shape
        dev = e_obs.device
        # Orthonormal Q_out projection matrix [16, d_obs]
        q_mat, _ = torch.linalg.qr(self.q_out_basis.weight.detach().T)  # [d_obs, 16]
        p_out = q_mat.T  # [16, d_obs]

        # Per-item drawers: [B, K_cab, d_obs] centroids, weights, cusum accumulators
        centroids = torch.zeros(b, self.k_cab, d, device=dev, dtype=torch.float32)
        drawer_counts = torch.zeros(b, self.k_cab, device=dev, dtype=torch.float32)
        active_cabs = torch.zeros(b, dtype=torch.long, device=dev)
        pi = torch.full((b, self.k_cab), 1.0 / float(self.k_cab), device=dev, dtype=torch.float32)
        cusum_state = torch.zeros(b, self.k_cab, device=dev, dtype=torch.float32)

        # Running background statistics for HardChi2 haystack novelty/salience
        bg_mean = torch.zeros(b, d, device=dev, dtype=torch.float32)
        bg_var = torch.ones(b, d, device=dev, dtype=torch.float32)

        resp_seq = torch.zeros(b, t_len, self.k_cab, device=dev, dtype=torch.float32)
        chi2_scores = torch.zeros(b, t_len, device=dev, dtype=torch.float32)
        chi2_pass = torch.zeros(b, t_len, device=dev, dtype=torch.float32)
        cusum_spikes = torch.zeros(b, t_len, device=dev, dtype=torch.float32)
        cusum_triggers = torch.zeros(b, t_len, device=dev, dtype=torch.bool)
        q_sim_seq = torch.zeros(b, t_len, device=dev, dtype=torch.float32)

        e_unit = F.normalize(e_obs, p=2, dim=-1)
        q_unit = F.normalize(q_obs, p=2, dim=-1)
        q_sim_seq = torch.bmm(e_unit, q_unit.unsqueeze(-1)).squeeze(-1)  # [B, T]
        eq_all = torch.matmul(e_obs, q_mat)  # [B, T, 16]
        q_proj_sim_all = ((torch.matmul(e_unit, q_mat)) * (torch.matmul(q_unit, q_mat)).unsqueeze(1)).sum(dim=-1).clamp_min(0.0)
        q_mat_sq = q_mat ** 2  # [d_obs, 16]
        cab_idx = torch.arange(self.k_cab, device=dev).unsqueeze(0)  # [1, K_cab]
        b_idx = torch.arange(b, device=dev)

        for t in range(t_len):
            valid_t = turn_mask[:, t] if turn_mask is not None else torch.ones(b, dtype=torch.bool, device=dev)
            x_t = e_obs[:, t]  # [B, d_obs]

            # HardChi2 haystack gate: innovation vs background + query relevance in Q_out subspace
            diff_q = eq_all[:, t] - bg_mean @ q_mat
            chi2_bg = (diff_q ** 2 / (bg_var @ q_mat_sq + 0.25)).sum(dim=-1)
            salience = chi2_bg * (0.5 + q_proj_sim_all[:, t])
            chi2_scores[:, t] = salience
            is_salient = valid_t & ((salience > float(chi2_thresh)) | (t < 2))
            chi2_pass[:, t] = is_salient.float()

            # Update background stats smoothly on valid turns
            alpha_bg = 0.05
            bg_mean = torch.where(valid_t.unsqueeze(-1), (1.0 - alpha_bg) * bg_mean + alpha_bg * x_t, bg_mean)
            bg_var = torch.where(
                valid_t.unsqueeze(-1),
                (1.0 - alpha_bg) * bg_var + alpha_bg * (x_t - bg_mean) ** 2,
                bg_var,
            )

            # Vectorized Zero-Oracle Online-EM routing into K_cab=8 drawers
            act_mask = cab_idx < active_cabs.unsqueeze(1)  # [B, K_cab]
            dists_sq = ((x_t.unsqueeze(1) - centroids) ** 2).sum(dim=-1)
            dists_masked = dists_sq.masked_fill(~act_mask, 1e9)
            min_dist = dists_masked.min(dim=-1).values

            is_init = valid_t & (active_cabs == 0)
            is_birth = valid_t & (~is_init) & (active_cabs < self.k_cab) & (min_dist > float(chi2_thresh) * 1.5) & is_salient
            do_birth = is_init | is_birth
            do_route = valid_t & (~do_birth)

            if bool(do_birth.any()):
                slot_new = active_cabs.clamp(max=self.k_cab - 1)
                centroids[b_idx[do_birth], slot_new[do_birth]] = x_t[do_birth]
                drawer_counts[b_idx[do_birth], slot_new[do_birth]] = 1.0
                resp_seq[b_idx[do_birth], t, slot_new[do_birth]] = 1.0
                active_cabs = torch.where(do_birth, (active_cabs + 1).clamp(max=self.k_cab), active_cabs)

            if bool(do_route.any()):
                n_act_f = active_cabs.clamp(min=1).float().unsqueeze(1)
                prior = ((1.0 - float(rho_em)) * pi + float(rho_em) / n_act_f).masked_fill(~act_mask, 1e-8)
                log_p = torch.log(prior.clamp_min(1e-8)) - 0.5 * dists_sq / (float(sigma_em) ** 2 + 1e-4)
                log_p = log_p.masked_fill(~act_mask, -1e9)
                post = torch.softmax(log_p, dim=-1) * act_mask.float()
                post = torch.where(do_route.unsqueeze(1), post, torch.zeros_like(post))
                resp_seq[:, t] = resp_seq[:, t] + post
                pi = torch.where(do_route.unsqueeze(1), post, pi)

                top_k = post.argmax(dim=-1)  # [B]
                c_top = centroids[b_idx, top_k]
                err_q = (x_t - c_top) @ q_mat
                stat_t = (err_q ** 2).mean(dim=-1) * 4.0
                cusum_spikes[:, t] = torch.where(do_route, stat_t, cusum_spikes[:, t])

                top_cnt = drawer_counts[b_idx, top_k]
                can_cusum = do_route & (top_cnt >= 1.5)
                c_val = cusum_state[b_idx, top_k]
                c_new = torch.clamp(c_val + stat_t - float(cusum_nu), min=0.0)
                trig = can_cusum & (c_new > float(cusum_h))
                cusum_triggers[:, t] = trig

                cusum_state[b_idx[can_cusum], top_k[can_cusum]] = torch.where(
                    trig[can_cusum], torch.zeros_like(c_new[can_cusum]), c_new[can_cusum]
                )
                if bool(trig.any()):
                    drawer_counts[b_idx[trig], top_k[trig]] *= float(lam_reset)

                # Vectorized soft EM centroid + sufficient count update
                post_eff = post * (post > 0.02).float()
                cnt_old = drawer_counts
                cnt_new = cnt_old + post_eff
                upd_mask = do_route.unsqueeze(1) & (post_eff > 0.0)
                centroids_upd = (cnt_old.unsqueeze(-1) * centroids + post_eff.unsqueeze(-1) * x_t.unsqueeze(1)) / cnt_new.unsqueeze(-1).clamp_min(1e-6)
                centroids = torch.where(upd_mask.unsqueeze(-1), centroids_upd, centroids)
                drawer_counts = torch.where(upd_mask, cnt_new, drawer_counts)

        return {
            "centroids": centroids,
            "drawer_counts": drawer_counts,
            "active_cabs": active_cabs,
            "resp_seq": resp_seq,
            "chi2_scores": chi2_scores,
            "chi2_pass": chi2_pass,
            "cusum_spikes": cusum_spikes,
            "cusum_triggers": cusum_triggers,
            "q_sim_seq": q_sim_seq,
        }

    def forward(
        self,
        session_turn_hmid: torch.Tensor,  # [B, T, 1024]
        turn_session_ids: torch.Tensor,   # [B, T]
        h_q_mid: torch.Tensor,            # [B, L_q, 1024] or [B, 1024]
        turn_mask: torch.Tensor | None = None,
        *,
        cusum_nu: float = 2.5,
        cusum_h: float = 6.0,
        chi2_thresh: float = 6.0,
        return_diagnostics: bool = False,
    ) -> dict[str, torch.Tensor]:
        h_turns_in = session_turn_hmid.float()
        q_pool_in = h_q_mid.float().mean(dim=1) if h_q_mid.dim() == 3 else h_q_mid.float()
        b, t_len, _ = h_turns_in.shape
        dev = h_turns_in.device

        # 1. Stop-Sign E_obs_whitened (detached before downstream!)
        e_obs = self.encode_e_obs_whitened(h_turns_in)  # [B, T, d_obs]
        q_obs = self.encode_e_obs_whitened(q_pool_in)   # [B, d_obs]

        # 2. Float32 no_grad stream scan (HardChi2 + Online-EM + Q_out CUSUM)
        scan = self.stream_scan_mechanisms(
            e_obs,
            q_obs,
            turn_mask,
            cusum_nu=cusum_nu,
            cusum_h=cusum_h,
            chi2_thresh=chi2_thresh,
        )

        # 3. Encode turn values & query into d_model=128
        v_turns = self.turn_ln(self.turn_proj(h_turns_in)) + self.sess_emb(turn_session_ids.clamp(0, 31))
        q_vec = self.q_ln(self.q_proj(q_pool_in))

        # 4. Learned write gate into HybridKV 16-slot span pointer tape + CUSUM slot attenuation
        q_exp = q_vec.unsqueeze(1).expand(-1, t_len, -1)
        gate_inp = torch.cat(
            [
                v_turns,
                q_exp,
                scan["q_sim_seq"].unsqueeze(-1),
                scan["chi2_pass"].unsqueeze(-1),
                scan["cusum_triggers"].float().unsqueeze(-1),
            ],
            dim=-1,
        )
        write_logits = self.write_gate_net(gate_inp).squeeze(-1)  # [B, T]
        if turn_mask is not None:
            write_logits = write_logits.masked_fill(~turn_mask, -1e9)
        write_gates = torch.sigmoid(write_logits)

        # Soft-gated causal write into M_kv=16 slots with CUSUM attenuation of superseded same-drawer slots
        slots = torch.zeros(b, self.m_kv, self.d_model, device=dev, dtype=torch.float32)
        slot_drawer = torch.zeros(b, self.m_kv, self.k_cab, device=dev, dtype=torch.float32)
        # Slot assignment weights over M_kv=16 based on turn index + drawer affinity (soft differentiable pointer)
        pos_frac = torch.linspace(0.0, float(self.m_kv - 1), t_len, device=dev).view(1, t_len, 1)
        slot_centers = torch.arange(self.m_kv, device=dev, dtype=torch.float32).view(1, 1, self.m_kv)
        pos_aff = torch.softmax(-0.5 * ((pos_frac - slot_centers) ** 2), dim=-1)  # [1, T, M_kv]

        # Apply CUSUM reset attenuation strictly BEFORE later updates so stale slots in the triggered drawer decay
        resp_seq = scan["resp_seq"]  # [B, T, K_cab]
        trig_seq = scan["cusum_triggers"].float()  # [B, T]
        # Compute cumulative future suppression factor per turn-drawer caused by later CUSUM triggers in same drawer
        # For turn t in drawer k, each later trigger s > t in drawer k attenuates turn t's weight by 0.15
        trig_drawer = resp_seq * trig_seq.unsqueeze(-1)  # [B, T, K_cab]
        cum_trig = torch.cumsum(trig_drawer, dim=1)
        future_trig = cum_trig[:, -1:, :] - cum_trig  # [B, T, K_cab]
        turn_future_trig = (resp_seq * future_trig).sum(dim=-1)  # [B, T]
        cusum_keep = torch.pow(0.15, turn_future_trig.clamp(0.0, 4.0))  # [B, T]

        eff_w = write_gates * (0.25 + 0.75 * scan["chi2_pass"]) * cusum_keep  # [B, T]
        if turn_mask is not None:
            eff_w = eff_w * turn_mask.float()

        # Weighted scatter into 16 HybridKV slots
        slot_weights = eff_w.unsqueeze(-1) * pos_aff  # [B, T, M_kv]
        norm_denom = slot_weights.sum(dim=1, keepdim=False).unsqueeze(-1).clamp_min(1e-4)  # [B, M_kv, 1]
        slots = torch.bmm(slot_weights.transpose(1, 2), v_turns) / norm_denom
        slot_mask = slot_weights.sum(dim=1) > 1e-4

        # Apply MultOp Cayley transform to drawer centroids -> K_cab=8 drawer summary tokens
        Q_ops = self.cayley_stages()
        c_lat = scan["centroids"]  # [B, K_cab, d_obs]
        # Compose drawer state through MultOp stages conditioned on query similarity
        cur_c = c_lat
        eye_o = torch.eye(self.d_obs, device=dev, dtype=torch.float32)
        for k_s in range(self.d_m):
            cur_c = 0.5 * cur_c + 0.5 * torch.einsum("ij,bkj->bki", Q_ops[k_s], cur_c)
        drawer_tokens = self.drawer_to_mem(cur_c)  # [B, K_cab, d_model]

        # 5. Refine 16-slot HybridKV tape with 2 Pre-LN HybridKV layers
        for kv_blk in self.kv_layers:
            slots = kv_blk(slots, slot_mask=slot_mask)

        # Concatenate 16 HybridKV slots + 8 MultOp drawer tokens -> [B, 24, d_model]
        mem_all = torch.cat([slots, drawer_tokens], dim=1)
        mem_mask = torch.cat(
            [slot_mask, scan["drawer_counts"] > 0.0],
            dim=1,
        )
        # Fallback if a batch item has all False mask
        empty_row = ~mem_mask.any(dim=1)
        if empty_row.any():
            mem_mask = mem_mask.clone()
            mem_mask[empty_row, 0] = True

        # 6. Query-gated cross-attention -> P=8 soft prefix vectors [B, 8, 1024]
        q_lat = self.prefix_queries.expand(b, -1, -1) + q_vec.unsqueeze(1)
        pref_lat = self.cross_attn(q_lat, mem_all, mem_mask=mem_mask)

        slot_norm = F.normalize(slots, p=2, dim=-1)
        q_norm = F.normalize(q_vec, p=2, dim=-1).unsqueeze(-1)
        slot_q_sims = torch.bmm(slot_norm, q_norm).squeeze(-1).masked_fill(~slot_mask, -1.0)
        max_slot_sim = slot_q_sims.max(dim=-1, keepdim=True).values
        max_turn_sim = scan["q_sim_seq"].max(dim=-1, keepdim=True).values
        mean_pass = scan["chi2_pass"].mean(dim=-1, keepdim=True)
        cusum_cnt = scan["cusum_triggers"].float().sum(dim=-1, keepdim=True) / 4.0
        mem_summary = slots.mean(dim=1)
        gate_feats = torch.cat([q_vec, mem_summary, max_slot_sim, max_turn_sim, mean_pass, cusum_cnt], dim=-1)

        rel_g = torch.sigmoid(self.rel_gate(gate_feats))
        abs_logit = self.abs_head(gate_feats).squeeze(-1)
        s_pref = rel_g.unsqueeze(-1) * self.out_ln(self.out_proj(pref_lat))

        out: dict[str, torch.Tensor] = {
            "s_pref": s_pref.to(torch.bfloat16),
            "rel_gate": rel_g.squeeze(-1),
            "abs_logit": abs_logit,
        }
        if return_diagnostics:
            out["e_obs"] = e_obs
            out["write_gates"] = write_gates
            out["eff_write_weights"] = eff_w
            out["chi2_scores"] = scan["chi2_scores"]
            out["chi2_pass"] = scan["chi2_pass"]
            out["cusum_spikes"] = scan["cusum_spikes"]
            out["cusum_triggers"] = scan["cusum_triggers"]
            out["active_cabs"] = scan["active_cabs"]
            out["resp_seq"] = scan["resp_seq"]
        return out
