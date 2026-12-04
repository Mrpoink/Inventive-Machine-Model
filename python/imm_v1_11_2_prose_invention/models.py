"""Stage 1.11:2 models: Zero-init confidence-gated Layer-14 CrossAttn, IMMv2-Hybrid (with W_assoc), GatedDeltaNet, and P3 ProPara."""

from __future__ import annotations

import math
from typing import Any

import torch
from torch import nn
import torch.nn.functional as F


class GatedDeltaNetBlock(nn.Module):
    """Chunked causal multi-head Gated DeltaNet block with L2-normalized keys (d_ff >= d_model)."""

    def __init__(self, d_model: int, d_ff: int, n_heads: int = 8) -> None:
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


class HybridKVLayer(nn.Module):
    """Pre-LN self-attention + FFN layer operating over the 16-slot HybridKV pointer tape."""

    def __init__(self, d_model: int = 128, d_ff: int = 128, n_heads: int = 8) -> None:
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


class ResidualLayer14Readout(nn.Module):
    """Zero-initialized confidence-gated cross-attention residual directly on Qwen3 H_mid:

    H_mid' = H_mid + gate_active * conf * out_proj(CrossAttn(H_mid, mem_slots))
    Unshifted position_ids (0..L-1), zero prepended tokens, and identically H_mid when gate_active==0.
    """

    def __init__(self, d_qwen: int = 1024, d_model: int = 128, r_io: int = 32, n_heads: int = 8) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.d_h = self.d_model // self.n_heads
        self.q_down = nn.Linear(d_qwen, r_io, bias=False)
        self.q_up = nn.Linear(r_io, d_model, bias=False)
        self.ln_q = nn.LayerNorm(d_model)
        self.ln_m = nn.LayerNorm(d_model)
        self.wq = nn.Linear(d_model, d_model, bias=False)
        self.wk = nn.Linear(d_model, d_model, bias=False)
        self.wv = nn.Linear(d_model, d_model, bias=False)
        self.wo = nn.Linear(d_model, d_model, bias=False)
        self.out_down = nn.Linear(d_model, r_io, bias=False)
        self.out_up = nn.Linear(r_io, d_qwen, bias=True)
        # Strict zero-init on out_proj so H_mid' == H_mid at init
        nn.init.zeros_(self.out_up.weight)
        nn.init.zeros_(self.out_up.bias)

    def forward(
        self,
        h_q_seq: torch.Tensor,     # [B, L_q, 1024]
        mem_slots: torch.Tensor,   # [B, M, 128]
        mem_mask: torch.Tensor | None,
        conf: torch.Tensor,        # [B] in (0, 1)
        tau_val: float,
        q_target_mask: torch.Tensor | None = None,  # [B, L_q] bool: inject residual at final query token
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not self.training:
            gate_active = (conf > float(tau_val)).to(dtype=torch.float32)
            if not bool((gate_active > 0.0).any().item()):
                return h_q_seq, gate_active
        else:
            gate_active = torch.ones_like(conf)

        b, l_q, _ = h_q_seq.shape
        m = mem_slots.shape[1]
        q_lat = self.ln_q(self.q_up(self.q_down(h_q_seq.float())))
        m_lat = self.ln_m(mem_slots)

        q = self.wq(q_lat).view(b, l_q, self.n_heads, self.d_h).transpose(1, 2)
        k = self.wk(m_lat).view(b, m, self.n_heads, self.d_h).transpose(1, 2)
        v = self.wv(m_lat).view(b, m, self.n_heads, self.d_h).transpose(1, 2)
        logits = (q @ k.transpose(-1, -2)) / math.sqrt(float(self.d_h))
        if mem_mask is not None:
            logits = logits.masked_fill(~mem_mask[:, None, None, :], -1e9)
        attn = torch.softmax(logits, dim=-1)
        ctx = self.wo((attn @ v).transpose(1, 2).contiguous().view(b, l_q, self.d_model))
        res = 6.0 * self.out_up(self.out_down(ctx))  # Scaled to Qwen3 Layer-14; zero at init!

        scale = (gate_active * conf).view(b, 1, 1)
        if q_target_mask is not None:
            scale = scale * q_target_mask.unsqueeze(-1).to(dtype=torch.float32)
        h_out = h_q_seq.float() + scale * res
        if not self.training:
            keep_raw = (gate_active == 0.0).view(b, 1, 1)
            h_out_bf16 = torch.where(keep_raw, h_q_seq.to(torch.bfloat16), h_out.to(torch.bfloat16))
        else:
            h_out_bf16 = h_out.to(torch.bfloat16)
        return h_out_bf16, gate_active


class GatedDeltaNetAdapterV111(nn.Module):
    """1.11-Qwen3-GatedDeltaNet-Adapter (~450K params): 2 GatedDeltaNet blocks + zero-init conf-gated Layer-14 readout."""

    def __init__(
        self,
        d_qwen: int = 1024,
        d_model: int = 128,
        r_io: int = 32,
        d_ff_dn: int = 168,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.turn_down = nn.Linear(d_qwen, r_io, bias=False)
        self.turn_up = nn.Linear(r_io, d_model, bias=False)
        self.turn_ln = nn.LayerNorm(d_model)
        self.q_down = nn.Linear(d_qwen, r_io, bias=False)
        self.q_up = nn.Linear(r_io, d_model, bias=False)
        self.q_ln = nn.LayerNorm(d_model)
        self.sess_emb = nn.Embedding(8, d_model)

        self.blocks = nn.ModuleList(
            [GatedDeltaNetBlock(d_model=d_model, d_ff=d_ff_dn, n_heads=8) for _ in range(2)]
        )
        self.readout_res = ResidualLayer14Readout(d_qwen=d_qwen, d_model=d_model, r_io=r_io, n_heads=8)
        self.conf_head = nn.Sequential(nn.Linear(2 * d_model + 2, 48), nn.GELU(), nn.Linear(48, 1))

    def forward(
        self,
        session_turn_hmid: torch.Tensor,
        turn_session_ids: torch.Tensor,
        h_q_seq: torch.Tensor,
        h_q_pool: torch.Tensor,
        turn_mask: torch.Tensor | None = None,
        *,
        tau_val: float = 0.5,
        q_target_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        h_turns = self.turn_ln(self.turn_up(self.turn_down(session_turn_hmid.float())))
        h_turns = h_turns + self.sess_emb(turn_session_ids.clamp(0, 7))
        for blk in self.blocks:
            h_turns = blk(h_turns)

        q_vec = self.q_ln(self.q_up(self.q_down(h_q_pool.float())))
        q_norm = F.normalize(q_vec, p=2, dim=-1).unsqueeze(-1)
        h_norm = F.normalize(h_turns, p=2, dim=-1)
        sims = torch.bmm(h_norm, q_norm).squeeze(-1)
        if turn_mask is not None:
            sims = sims.masked_fill(~turn_mask, -1.0)
        max_sim = sims.max(dim=-1, keepdim=True).values
        mean_sim = sims.clamp_min(-1.0).mean(dim=-1, keepdim=True)
        mem_summary = h_turns.mean(dim=1)
        conf_logit = self.conf_head(torch.cat([q_vec, mem_summary, max_sim, mean_sim], dim=-1)).squeeze(-1)
        conf = torch.sigmoid(conf_logit)

        h_mid_prime, gate_active = self.readout_res(h_q_seq, h_turns, turn_mask, conf, tau_val, q_target_mask=q_target_mask)
        return {
            "h_mid_prime": h_mid_prime,
            "conf": conf,
            "conf_logit": conf_logit,
            "gate_active": gate_active,
        }


class IMMv2ProseAdapterV111(nn.Module):
    """1.11-Qwen3-IMMv2-Hybrid (~450K params):
    Standing v2 mechanics ONLY:
    - InfoNCE + VICReg Stop-Sign E_obs (1024 -> 64)
    - MultOp-Disentangled (d_m=6, Cayley SO(64))
    - Q_out CUSUM drift reset
    - Background-calibrated HardChi2 (df-normalized reduced chi2 + cos novelty)
    - Zero-Oracle Online-EM (K_cab=8) + W_assoc
    - 2-layer HybridKV 16-slot tape
    - Zero-init confidence-gated Layer-14 CrossAttn readout
    """

    def __init__(
        self,
        d_qwen: int = 1024,
        d_model: int = 128,
        d_obs: int = 64,
        d_m: int = 6,
        k_cab: int = 8,
        m_kv: int = 16,
        r_io: int = 20,
        d_ff_kv: int = 128,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.d_obs = int(d_obs)
        self.d_m = int(d_m)
        self.k_cab = int(k_cab)
        self.m_kv = int(m_kv)

        # 1. Stop-Sign E_obs (1024 -> 18 -> 64 -> 128 -> 64)
        self.obs_down = nn.Linear(d_qwen, 18, bias=False)
        self.obs_up = nn.Linear(18, d_obs, bias=False)
        self.obs_ln1 = nn.LayerNorm(d_obs)
        self.obs_ff1 = nn.Linear(d_obs, 128)
        self.obs_ff2 = nn.Linear(128, d_obs)
        self.obs_ln_raw = nn.LayerNorm(d_obs, elementwise_affine=False)

        # 2. Turn & Query encoders (1024 -> 32 -> 128)
        self.turn_down = nn.Linear(d_qwen, r_io, bias=False)
        self.turn_up = nn.Linear(r_io, d_model, bias=False)
        self.turn_ln = nn.LayerNorm(d_model)
        self.sess_emb = nn.Embedding(8, d_model)
        self.q_down = nn.Linear(d_qwen, r_io, bias=False)
        self.q_up = nn.Linear(r_io, d_model, bias=False)
        self.q_ln = nn.LayerNorm(d_model)

        # 3. MultOp-Disentangled (d_m=6) + Q_out basis + W_assoc readout map
        self.U = nn.Parameter(torch.randn(self.d_m, d_obs, 6) * 0.15)
        self.V = nn.Parameter(torch.randn(self.d_m, d_obs, 6) * 0.15)
        self.q_out_basis = nn.Linear(d_obs, 16, bias=False)
        self.w_assoc_proj = nn.Linear(d_obs, d_model)
        self.drawer_to_mem = nn.Linear(d_obs, d_model)

        # 4. HybridKV write-gate + 2-layer 16-slot tape
        self.write_gate_net = nn.Sequential(
            nn.Linear(2 * d_model + 3, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )
        self.kv_layers = nn.ModuleList([HybridKVLayer(d_model=d_model, d_ff=d_ff_kv, n_heads=8) for _ in range(2)])

        # 5. Zero-init confidence-gated Layer-14 CrossAttn readout
        self.readout_res = ResidualLayer14Readout(d_qwen=d_qwen, d_model=d_model, r_io=r_io, n_heads=8)
        self.conf_head = nn.Sequential(nn.Linear(2 * d_model + 4, 48), nn.GELU(), nn.Linear(48, 1))

    def encode_e_obs_raw(self, h_turn: torch.Tensor) -> torch.Tensor:
        z = self.obs_ln1(self.obs_up(self.obs_down(h_turn.float())))
        z = z + self.obs_ff2(F.gelu(self.obs_ff1(z)))
        return self.obs_ln_raw(z)

    def encode_e_obs_whitened(self, h_turn: torch.Tensor) -> torch.Tensor:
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
        cusum_nu: float = 2.0,
        cusum_h: float = 4.5,
        chi2_thresh: float = 2.2,     # Reduced chi2 threshold (df=16 normalized -> null E=1.0)
        rho_em: float = 0.08,
        sigma_em: float = 1.2,
        lam_reset: float = 0.2,
    ) -> dict[str, torch.Tensor]:
        """Float32 no_grad scan: background-calibrated HardChi2, Online-EM (K_cab=8), W_assoc, Q_out CUSUM."""
        b, t_len, d = e_obs.shape
        dev = e_obs.device
        q_mat, _ = torch.linalg.qr(self.q_out_basis.weight.detach().T)  # [d_obs, 16]
        q_mat_sq = q_mat ** 2

        centroids = torch.zeros(b, self.k_cab, d, device=dev, dtype=torch.float32)
        w_assoc = torch.zeros(b, self.k_cab, d, d, device=dev, dtype=torch.float32)
        drawer_counts = torch.zeros(b, self.k_cab, device=dev, dtype=torch.float32)
        active_cabs = torch.zeros(b, dtype=torch.long, device=dev)
        pi = torch.full((b, self.k_cab), 1.0 / float(self.k_cab), device=dev, dtype=torch.float32)
        cusum_state = torch.zeros(b, self.k_cab, device=dev, dtype=torch.float32)

        bg_mean = torch.zeros(b, d, device=dev, dtype=torch.float32)
        bg_var = torch.ones(b, d, device=dev, dtype=torch.float32)

        resp_seq = torch.zeros(b, t_len, self.k_cab, device=dev, dtype=torch.float32)
        chi2_scores = torch.zeros(b, t_len, device=dev, dtype=torch.float32)
        chi2_pass = torch.zeros(b, t_len, device=dev, dtype=torch.float32)
        cusum_spikes = torch.zeros(b, t_len, device=dev, dtype=torch.float32)
        cusum_triggers = torch.zeros(b, t_len, device=dev, dtype=torch.bool)

        e_unit = F.normalize(e_obs, p=2, dim=-1)
        q_unit = F.normalize(q_obs, p=2, dim=-1)
        q_sim_seq = torch.bmm(e_unit, q_unit.unsqueeze(-1)).squeeze(-1)
        eq_all = torch.matmul(e_obs, q_mat)
        q_proj_sim_all = ((torch.matmul(e_unit, q_mat)) * (torch.matmul(q_unit, q_mat)).unsqueeze(1)).sum(dim=-1).clamp_min(0.0)
        cab_idx = torch.arange(self.k_cab, device=dev).unsqueeze(0)
        b_idx = torch.arange(b, device=dev)
        inv_df = 1.0 / 16.0

        for t in range(t_len):
            valid_t = turn_mask[:, t] if turn_mask is not None else torch.ones(b, dtype=torch.bool, device=dev)
            x_t = e_obs[:, t]
            x_prev = e_obs[:, t - 1] if t > 0 else x_t

            # Background-calibrated reduced HardChi2 (null E = 1.0)
            diff_q = eq_all[:, t] - bg_mean @ q_mat
            red_chi2 = (diff_q ** 2 / (bg_var @ q_mat_sq + 0.25)).sum(dim=-1) * inv_df
            salience = red_chi2 * (0.75 + 0.5 * q_proj_sim_all[:, t])
            chi2_scores[:, t] = salience
            is_salient = valid_t & ((salience > float(chi2_thresh)) | (t == 0))
            chi2_pass[:, t] = is_salient.float()

            alpha_bg = 0.08
            bg_mean = torch.where(valid_t.unsqueeze(-1), (1.0 - alpha_bg) * bg_mean + alpha_bg * x_t, bg_mean)
            bg_var = torch.where(
                valid_t.unsqueeze(-1),
                (1.0 - alpha_bg) * bg_var + alpha_bg * (x_t - bg_mean) ** 2,
                bg_var,
            )

            act_mask = cab_idx < active_cabs.unsqueeze(1)
            dists_sq = ((x_t.unsqueeze(1) - centroids) ** 2).sum(dim=-1)
            c_unit = F.normalize(centroids, p=2, dim=-1)
            max_cab_cos = (e_unit[:, t].unsqueeze(1) * c_unit).sum(dim=-1).masked_fill(~act_mask, -1.0).max(dim=-1).values

            is_init = valid_t & (active_cabs == 0)
            # Background-calibrated HardChi2 cabinet birth (sub-8 saturation)
            is_birth = valid_t & (~is_init) & (active_cabs < self.k_cab) & is_salient
            do_birth = is_init | is_birth
            do_route = valid_t & (~do_birth)

            if bool(do_birth.any()):
                sn = active_cabs.clamp(max=self.k_cab - 1)
                centroids[b_idx[do_birth], sn[do_birth]] = x_t[do_birth]
                drawer_counts[b_idx[do_birth], sn[do_birth]] = 1.0
                w_assoc[b_idx[do_birth], sn[do_birth]] = torch.bmm(
                    x_t[do_birth].unsqueeze(-1), x_prev[do_birth].unsqueeze(1)
                ) * 0.1
                resp_seq[b_idx[do_birth], t, sn[do_birth]] = 1.0
                active_cabs = torch.where(do_birth, (active_cabs + 1).clamp(max=self.k_cab), active_cabs)

            if bool(do_route.any()):
                n_act_f = active_cabs.clamp(min=1).float().unsqueeze(1)
                prior = ((1.0 - float(rho_em)) * pi + float(rho_em) / n_act_f).masked_fill(~act_mask, 1e-8)
                log_p = torch.log(prior.clamp_min(1e-8)) - 0.5 * dists_sq / (float(sigma_em) ** 2 * float(d) + 1e-4)
                log_p = log_p.masked_fill(~act_mask, -1e9)
                post = torch.softmax(log_p, dim=-1) * act_mask.float()
                post = torch.where(do_route.unsqueeze(1), post, torch.zeros_like(post))
                resp_seq[:, t] = resp_seq[:, t] + post
                pi = torch.where(do_route.unsqueeze(1), post, pi)

                top_k = post.argmax(dim=-1)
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
                    w_assoc[b_idx[trig], top_k[trig]] *= float(lam_reset)

                post_eff = post * (post > 0.05).float()
                cnt_old = drawer_counts
                cnt_new = cnt_old + post_eff
                upd_mask = do_route.unsqueeze(1) & (post_eff > 0.0)
                centroids_upd = (
                    cnt_old.unsqueeze(-1) * centroids + post_eff.unsqueeze(-1) * x_t.unsqueeze(1)
                ) / cnt_new.unsqueeze(-1).clamp_min(1e-6)
                centroids = torch.where(upd_mask.unsqueeze(-1), centroids_upd, centroids)
                drawer_counts = torch.where(upd_mask, cnt_new, drawer_counts)

                # Causal W_assoc update per cabinet: W_k <- W_k + 0.1 * post_k * (x_t - W_k x_prev) x_prev^T
                w_pred = torch.einsum("bkij,bj->bki", w_assoc, x_prev)
                delta_w = torch.einsum("bk,bki,bj->bkij", post_eff, x_t.unsqueeze(1) - w_pred, x_prev) * 0.05
                w_assoc = torch.where(upd_mask.unsqueeze(-1).unsqueeze(-1), w_assoc + delta_w, w_assoc)

        # Associative query retrieval from W_assoc across drawers
        w_q_resp = torch.einsum("bkij,bj->bki", w_assoc, q_obs)  # [B, K_cab, d_obs]
        return {
            "centroids": centroids,
            "w_q_resp": w_q_resp,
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
        session_turn_hmid: torch.Tensor,
        turn_session_ids: torch.Tensor,
        h_q_seq: torch.Tensor,
        h_q_pool: torch.Tensor,
        turn_mask: torch.Tensor | None = None,
        *,
        tau_val: float = 0.5,
        cusum_nu: float = 2.0,
        cusum_h: float = 4.5,
        chi2_thresh: float = 2.2,
        return_diagnostics: bool = False,
        q_target_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        h_turns_in = session_turn_hmid.float()
        b, t_len, _ = h_turns_in.shape
        dev = h_turns_in.device

        # 1. Stop-Sign E_obs (detached before downstream!)
        e_obs = self.encode_e_obs_whitened(h_turns_in)
        q_obs = self.encode_e_obs_whitened(h_q_pool)

        # 2. Float32 no_grad stream scan (HardChi2 + Online-EM + W_assoc + Q_out CUSUM)
        scan = self.stream_scan_mechanisms(
            e_obs, q_obs, turn_mask, cusum_nu=cusum_nu, cusum_h=cusum_h, chi2_thresh=chi2_thresh
        )

        # 3. Turn value & query embeddings
        v_turns = self.turn_ln(self.turn_up(self.turn_down(h_turns_in))) + self.sess_emb(turn_session_ids.clamp(0, 7))
        q_vec = self.q_ln(self.q_up(self.q_down(h_q_pool.float())))

        # 4. Write gate + HybridKV 16-slot pointer tape with CUSUM reset attenuation
        q_exp = q_vec.unsqueeze(1).expand(-1, t_len, -1)
        gate_inp = torch.cat(
            [v_turns, q_exp, scan["q_sim_seq"].unsqueeze(-1), scan["chi2_pass"].unsqueeze(-1), scan["cusum_triggers"].float().unsqueeze(-1)],
            dim=-1,
        )
        write_logits = self.write_gate_net(gate_inp).squeeze(-1)
        if turn_mask is not None:
            write_logits = write_logits.masked_fill(~turn_mask, -1e9)
        write_gates = torch.sigmoid(write_logits)

        pos_frac = torch.linspace(0.0, float(self.m_kv - 1), t_len, device=dev).view(1, t_len, 1)
        slot_centers = torch.arange(self.m_kv, device=dev, dtype=torch.float32).view(1, 1, self.m_kv)
        pos_aff = torch.softmax(-0.5 * ((pos_frac - slot_centers) ** 2), dim=-1)

        resp_seq = scan["resp_seq"]
        trig_drawer = resp_seq * scan["cusum_triggers"].float().unsqueeze(-1)
        cum_trig = torch.cumsum(trig_drawer, dim=1)
        future_trig = cum_trig[:, -1:, :] - cum_trig
        cusum_keep = torch.pow(0.15, (resp_seq * future_trig).sum(dim=-1).clamp(0.0, 4.0))

        eff_w = write_gates * (0.35 + 0.65 * scan["chi2_pass"]) * cusum_keep
        if turn_mask is not None:
            eff_w = eff_w * turn_mask.float()

        slot_weights = eff_w.unsqueeze(-1) * pos_aff
        norm_denom = slot_weights.sum(dim=1).unsqueeze(-1).clamp_min(1e-4)
        slots = torch.bmm(slot_weights.transpose(1, 2), v_turns) / norm_denom
        slot_mask = slot_weights.sum(dim=1) > 1e-4

        # MultOp-Disentangled Cayley stages + W_assoc query response -> K_cab=8 drawer tokens
        Q_ops = self.cayley_stages()
        cur_c = scan["centroids"]
        for k_s in range(self.d_m):
            cur_c = 0.5 * cur_c + 0.5 * torch.einsum("ij,bkj->bki", Q_ops[k_s], cur_c)
        drawer_tokens = self.drawer_to_mem(cur_c) + self.w_assoc_proj(scan["w_q_resp"])

        for kv_blk in self.kv_layers:
            slots = kv_blk(slots, slot_mask=slot_mask)

        mem_all = torch.cat([slots, drawer_tokens], dim=1)
        mem_mask = torch.cat([slot_mask, scan["drawer_counts"] > 0.0], dim=1)
        empty_row = ~mem_mask.any(dim=1)
        if bool(empty_row.any()):
            mem_mask = mem_mask.clone()
            mem_mask[empty_row, 0] = True

        # Confidence gate for zero-drift Layer-14 cross-attention residual
        slot_norm = F.normalize(slots, p=2, dim=-1)
        q_norm = F.normalize(q_vec, p=2, dim=-1).unsqueeze(-1)
        slot_q_sims = torch.bmm(slot_norm, q_norm).squeeze(-1).masked_fill(~slot_mask, -1.0)
        max_slot_sim = slot_q_sims.max(dim=-1, keepdim=True).values
        max_turn_sim = scan["q_sim_seq"].max(dim=-1, keepdim=True).values
        mean_pass = scan["chi2_pass"].mean(dim=-1, keepdim=True)
        cusum_cnt = scan["cusum_triggers"].float().sum(dim=-1, keepdim=True) / 4.0
        mem_summary = slots.mean(dim=1)
        conf_logit = self.conf_head(
            torch.cat([q_vec, mem_summary, max_slot_sim, max_turn_sim, mean_pass, cusum_cnt], dim=-1)
        ).squeeze(-1)
        conf = torch.sigmoid(conf_logit)

        h_mid_prime, gate_active = self.readout_res(h_q_seq, mem_all, mem_mask, conf, tau_val, q_target_mask=q_target_mask)
        out: dict[str, torch.Tensor] = {
            "h_mid_prime": h_mid_prime,
            "conf": conf,
            "conf_logit": conf_logit,
            "gate_active": gate_active,
        }
        if return_diagnostics:
            out["e_obs"] = e_obs
            out["active_cabs"] = scan["active_cabs"]
            out["chi2_pass"] = scan["chi2_pass"]
            out["cusum_triggers"] = scan["cusum_triggers"]
            out["write_gates"] = write_gates
        return out


class IMMv2ProParaP3(nn.Module):
    """Task P3 Unsegmented ProPara model (~88.5K params): supervised/InfoNCE+VICReg Stop-Sign E_obs + MultOp (d_m=6)."""

    def __init__(self, d_in: int = 1024, d_model: int = 64, d_m: int = 6, n_classes: int = 3, rank: int = 6) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.d_m = int(d_m)
        self.n_classes = int(n_classes)

        # Stop-Sign E_obs (1024 -> 18 -> 64 -> 80 -> 64) + train-only linear state probe for SNR
        self.obs_down = nn.Linear(d_in, 18, bias=False)
        self.obs_up = nn.Linear(18, d_model, bias=False)
        self.obs_ln1 = nn.LayerNorm(d_model)
        self.obs_ff1 = nn.Linear(d_model, 80)
        self.obs_ff2 = nn.Linear(80, d_model)
        self.obs_ln_raw = nn.LayerNorm(d_model, elementwise_affine=False)
        self.obs_probe = nn.Linear(d_model, n_classes)
        self.obs_to_sigma = nn.Linear(d_model, d_model, bias=False)

        # Causal transition path
        self.sig_down = nn.Linear(d_in, 16, bias=False)
        self.sig_up = nn.Linear(16, d_model, bias=False)
        self.sig_ln = nn.LayerNorm(d_model)
        self.pair_proj = nn.Linear(2 * d_model, d_model, bias=False)
        self.gru = nn.GRUCell(d_model, d_model)

        self.U = nn.Parameter(torch.randn(self.d_m, d_model, rank) * 0.15)
        self.V = nn.Parameter(torch.randn(self.d_m, d_model, rank) * 0.15)
        self.w_gate = nn.Linear(2 * d_model, self.d_m, bias=True)
        self.readout = nn.Linear(d_model, n_classes, bias=True)

    def encode_e_obs_raw(self, h_mid: torch.Tensor) -> torch.Tensor:
        z = self.obs_ln1(self.obs_up(self.obs_down(h_mid.float())))
        z = z + self.obs_ff2(F.gelu(self.obs_ff1(z)))
        return self.obs_ln_raw(z)

    def encode_e_obs_whitened(self, h_mid: torch.Tensor) -> torch.Tensor:
        return self.encode_e_obs_raw(h_mid).detach()

    def cayley_stages(self) -> torch.Tensor:
        skew = self.U @ self.V.transpose(-1, -2) - self.V @ self.U.transpose(-1, -2)
        eye = torch.eye(self.d_model, device=skew.device, dtype=skew.dtype).unsqueeze(0)
        return torch.linalg.solve(eye + skew, eye - skew)

    def extract_base_trajectory(self, h_mid: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        s_seq = self.sig_ln(self.sig_up(self.sig_down(h_mid.float())))
        e_obs = self.encode_e_obs_whitened(h_mid)
        y_obs = self.obs_to_sigma(e_obs)
        b, t_len, d = s_seq.shape
        h = torch.zeros(b, d, device=s_seq.device, dtype=s_seq.dtype)
        v_prev = torch.zeros(b, d, device=s_seq.device, dtype=s_seq.dtype)
        v0_list, g_list = [], []
        for t in range(t_len):
            s_t = s_seq[:, t]
            h = self.gru(self.pair_proj(torch.cat([s_t, s_t - v_prev], dim=-1)), h)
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
            step_vec = torch.einsum("ij,...j->...i", qt_m_i[k], cur) + pk * torch.einsum("ij,...j->...i", q_diff[k], cur)
            cur = cur + gk * step_vec

        if not need_jac:
            return cur, None

        batch_shape = v0.shape[:-1]
        jac_cols: list[torch.Tensor] = [None] * self.d_m  # type: ignore[list-item]
        suf = eye.view(*([1] * len(batch_shape)), self.d_model, self.d_model).expand(*batch_shape, self.d_model, self.d_model)
        for k in range(self.d_m - 1, -1, -1):
            jac_cols[k] = torch.einsum("...ij,...j->...i", suf, deltas[k])
            if k > 0:
                gk = g[..., k].unsqueeze(-1).unsqueeze(-1)
                pk = p[..., k].unsqueeze(-1).unsqueeze(-1)
                suf = torch.matmul(suf, eye + gk * (qt_m_i[k] + pk * q_diff[k]))
        return cur, torch.stack(jac_cols, dim=-1)


def solve_gn_rls_p3(
    model: IMMv2ProParaP3,
    v0_obs: torch.Tensor,
    g_obs: torch.Tensor,
    y_obs: torch.Tensor,
    Q: torch.Tensor,
    gamma: float,
    n_steps: int = 2,
    init_m: torch.Tensor | None = None,
    init_jtj: torch.Tensor | None = None,
    init_u: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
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
