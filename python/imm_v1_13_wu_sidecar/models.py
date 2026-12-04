"""Stage 1.13:3 & 1.13:4 Models: O(d) Householder-Branching Affine-Monoid, O(1) N8 Filter, W_U Sidecars, & P3."""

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
    """Pre-LN self-attention + FFN layer over the 16-slot HybridKV tape (d_ff >= d_model)."""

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


class HouseholderBranchingMonoid(nn.Module):
    """Exact O(d) Householder-Branching Affine-Monoid S_k(u_t, m_k)(v) = (1 - rho_k) R_k v + rho_k p_k(u_t).

    - Zero O(d^3) matrix_exp calls! Uses orthonormal Householder 2-planes (a_k, b_k) + Householder reflection branch.
    - Single-pass O(d) analytical Jacobian wrt m.
    """

    def __init__(self, d_state: int = 32, k_stages: int = 8, n_ops: int = 8) -> None:
        super().__init__()
        self.d_state = int(d_state)
        self.k_stages = int(k_stages)
        self.plane_a = nn.Parameter(torch.randn(k_stages, d_state) * 0.3)
        self.plane_b = nn.Parameter(torch.randn(k_stages, d_state) * 0.3)
        self.house_w = nn.Parameter(torch.randn(k_stages, d_state) * 0.3)
        self.w_gate = nn.Linear(d_state, k_stages, bias=True)
        self.w_erase = nn.Linear(d_state, k_stages, bias=True)
        self.anchor_bank = nn.Parameter(torch.randn(n_ops, k_stages, d_state) * 0.2)
        self.w_anchor = nn.Linear(d_state, n_ops, bias=True)
        nn.init.constant_(self.w_erase.bias, -1.5)

    def _orthonormal_planes(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return orthonormal 2-plane bases (a_k, b_k) and unit Householder normals w_k in O(d)."""
        a = F.normalize(self.plane_a, p=2, dim=-1, eps=1e-6)
        proj = (self.plane_b * a).sum(dim=-1, keepdim=True) * a
        b = F.normalize(self.plane_b - proj, p=2, dim=-1, eps=1e-6)
        w = F.normalize(self.house_w, p=2, dim=-1, eps=1e-6)
        return a, b, w

    def step_features(self, u_ctrl: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        alpha = torch.sigmoid(self.w_gate(u_ctrl))
        erase_g = torch.sigmoid(self.w_erase(u_ctrl))
        aw = torch.softmax(self.w_anchor(u_ctrl), dim=-1)
        p_anc = torch.einsum("...r,rkd->...kd", aw, self.anchor_bank)
        a, b, w = self._orthonormal_planes()
        return alpha, erase_g, p_anc, a, b, w

    def forward_and_jacobian(
        self,
        v0: torch.Tensor,
        u_ctrl: torch.Tensor,
        m: torch.Tensor,
        compute_jac: bool = True,
        precomp: tuple[torch.Tensor, ...] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        orig = v0.shape[:-1]
        v = v0.reshape(-1, self.d_state)
        m_f = m.reshape(-1, self.k_stages)
        n = v.shape[0]

        if precomp is None:
            al_r, eg_r, pa_r, a_mat, b_mat, w_mat = self.step_features(u_ctrl)
        else:
            al_r, eg_r, pa_r, a_mat, b_mat, w_mat = precomp
        alpha = al_r.reshape(-1, self.k_stages)
        erase_g = eg_r.reshape(-1, self.k_stages)
        p_anc = pa_r.reshape(-1, self.k_stages, self.d_state)

        theta = alpha * m_f  # [N, K]
        cos_t = torch.cos(theta)
        sin_t = torch.sin(theta)
        th_m = torch.tanh(m_f)
        rho_all = erase_g * (th_m * th_m)
        drho_dm = erase_g * (2.0 * th_m * (1.0 - th_m * th_m))

        if not compute_jac:
            for k in range(self.k_stages):
                ak = a_mat[k]  # [D]
                bk = b_mat[k]  # [D]
                wk = w_mat[k]  # [D]
                # Householder reflection branch modulated smoothly by erase_g, then exact O(d) planar rotation
                va = (v @ ak).unsqueeze(-1)
                vb = (v @ bk).unsqueeze(-1)
                ct = cos_t[:, k : k + 1]
                st = sin_t[:, k : k + 1]
                rot_v = v + st * (ak * vb - bk * va) + (ct - 1.0) * (ak * va + bk * vb)
                # Branching Householder reflection on residual contraction
                rh = rho_all[:, k : k + 1]
                ref_p = p_anc[:, k] - 2.0 * ((p_anc[:, k] @ wk).unsqueeze(-1) * wk)
                v = (1.0 - rh) * rot_v + rh * ref_p
            return v.reshape(*orig, self.d_state), v.new_zeros(*orig, self.d_state, self.k_stages)

        # Single-pass O(d) analytical stacked Jacobian [v, J_0, ..., J_{k-1}]
        x = v.unsqueeze(-1)  # [N, D, 1]
        for k in range(self.k_stages):
            ak = a_mat[k].view(1, self.d_state, 1)
            bk = b_mat[k].view(1, self.d_state, 1)
            wk = w_mat[k]
            ct = cos_t[:, k].view(n, 1, 1)
            st = sin_t[:, k].view(n, 1, 1)
            rh = rho_all[:, k].view(n, 1, 1)

            xa = (x * ak).sum(dim=1, keepdim=True)  # [N, 1, k+1]
            xb = (x * bk).sum(dim=1, keepdim=True)
            rot_x = x + st * (ak * xb - bk * xa) + (ct - 1.0) * (ak * xa + bk * xb)
            rot_v = rot_x[..., 0]

            # d(rot_v)/d(theta_k) = ak (bk^T rot_v) - bk (ak^T rot_v)
            rva = (rot_v @ a_mat[k]).unsqueeze(-1)
            rvb = (rot_v @ b_mat[k]).unsqueeze(-1)
            drot_dm = alpha[:, k : k + 1] * (a_mat[k] * rvb - b_mat[k] * rva)
            ref_p = p_anc[:, k] - 2.0 * ((p_anc[:, k] @ wk).unsqueeze(-1) * wk)
            dv_dmk = (1.0 - rho_all[:, k : k + 1]) * drot_dm + drho_dm[:, k : k + 1] * (ref_p - rot_v)

            x_upd = (1.0 - rh) * rot_x
            x_upd[..., 0] = x_upd[..., 0] + rho_all[:, k : k + 1] * ref_p
            x = torch.cat([x_upd, dv_dmk.unsqueeze(-1)], dim=-1)

        return x[..., 0].reshape(*orig, self.d_state), x[..., 1:].reshape(*orig, self.d_state, self.k_stages)


class IMMSidecar113(nn.Module):
    """1.13-IMM-Sidecar:

    - De-sinked 3-span encoder (h_pre, h_act, h_post - h_pre)
    - O(d) Householder-Branching Affine-Monoid
    - Strict O(1) N8 4-Octant Information Filter (byte_diff==0 across T=12 vs T=48, incl. k_e & g_bar_e)
    - 2-layer 16-slot HybridKV tape + Delta_h in R^{1024} W_U-subspace prototype head + non-oracle conf gate
    """

    def __init__(
        self,
        d_qwen: int = 1024,
        d_model: int = 128,
        d_obs: int = 64,
        d_state: int = 32,
        k_stages: int = 8,
        k_cab: int = 8,
        m_kv: int = 16,
        r_span: int = 20,
        r_out: int = 24,
        d_ff_kv: int = 128,
        n_classes: int = 8,
    ) -> None:
        super().__init__()
        self.d_qwen = int(d_qwen)
        self.d_model = int(d_model)
        self.d_obs = int(d_obs)
        self.d_state = int(d_state)
        self.k_stages = int(k_stages)
        self.k_cab = int(k_cab)
        self.m_kv = int(m_kv)

        # 1. Stop-Sign E_obs over concatenated span-delta features (shared bottleneck 1024 -> 14)
        self.obs_down = nn.Linear(d_qwen, 14, bias=False)
        self.obs_up = nn.Linear(42, d_obs, bias=False)
        self.obs_ln1 = nn.LayerNorm(d_obs)
        self.obs_ff1 = nn.Linear(d_obs, 128)
        self.obs_ff2 = nn.Linear(128, d_obs)
        self.obs_ln_raw = nn.LayerNorm(d_obs, elementwise_affine=False)

        # 2. Span-delta & query encoders
        self.span_down = nn.Linear(d_qwen, r_span, bias=False)
        self.span_fuse = nn.Linear(3 * r_span, d_model, bias=False)
        self.turn_ln = nn.LayerNorm(d_model)
        self.sess_emb = nn.Embedding(8, d_model)

        self.q_down = nn.Linear(d_qwen, r_span, bias=False)
        self.q_up = nn.Linear(r_span, d_model, bias=False)
        self.q_ln = nn.LayerNorm(d_model)

        # 3. O(d) Householder-Branching Affine-Monoid
        self.v_pre_proj = nn.Linear(r_span, d_state, bias=False)
        self.u_act_proj = nn.Linear(r_span, d_state, bias=False)
        self.v_post_proj = nn.Linear(r_span, d_state, bias=False)
        self.q_v_proj = nn.Linear(d_model, d_state, bias=False)
        self.q_u_proj = nn.Linear(d_model, d_state, bias=False)
        self.q_out_basis = nn.Linear(d_obs, 16, bias=False)
        self.monoid = HouseholderBranchingMonoid(d_state=d_state, k_stages=k_stages, n_ops=n_classes)

        self.drawer_to_mem = nn.Linear(d_obs + k_stages, d_model)
        self.state_to_mem = nn.Linear(d_state, d_model)

        # 4. 2-layer 16-slot HybridKV pointer tape
        self.write_gate_net = nn.Sequential(nn.Linear(2 * d_model + 3, 64), nn.GELU(), nn.Linear(64, 1))
        self.kv_layers = nn.ModuleList([HybridKVLayer(d_model=d_model, d_ff=d_ff_kv, n_heads=8) for _ in range(2)])
        self.read_attn = nn.MultiheadAttention(d_model, num_heads=8, batch_first=True, bias=False)
        self.ln_read = nn.LayerNorm(d_model)

        # 5. W_U subspace projector Delta_h in R^{1024} + non-oracle conf gate (zero class-0 wu_bias collapse)
        self.delta_down = nn.Linear(2 * d_model + d_state, r_out, bias=False)
        self.state_head = nn.Linear(r_out, n_classes, bias=False)
        self.wu_scale = nn.Parameter(torch.tensor(4.0))
        self.conf_head = nn.Sequential(nn.Linear(2 * d_model + 5, 48), nn.GELU(), nn.Linear(48, 1))

    def encode_span_triplets(self, span_hfinal: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode [B, T, 3, 1024] -> (h_pre, h_act, h_delta) latent bots & turn embeddings."""
        hf = span_hfinal.float()
        h_pre = hf[:, :, 0]
        h_act = hf[:, :, 1]
        h_del = hf[:, :, 2] - h_pre
        z_pre = self.span_down(h_pre)
        z_act = self.span_down(h_act)
        z_del = self.span_down(h_del)
        v_turns = self.turn_ln(self.span_fuse(torch.cat([z_pre, z_act, z_del], dim=-1)))
        v_pre = self.v_pre_proj(z_pre)
        u_act = self.u_act_proj(z_act)
        v_post = self.v_post_proj(self.span_down(hf[:, :, 2]))
        return v_turns, v_pre, u_act, v_post

    def encode_e_obs_raw(self, span_hfinal: torch.Tensor) -> torch.Tensor:
        hf = span_hfinal.float()
        h_pre = hf[:, :, 0]
        h_act = hf[:, :, 1]
        h_del = hf[:, :, 2] - h_pre
        c = torch.cat([self.obs_down(h_pre), self.obs_down(h_act), self.obs_down(h_del)], dim=-1)
        z = self.obs_ln1(self.obs_up(c))
        z = z + self.obs_ff2(F.gelu(self.obs_ff1(z)))
        return self.obs_ln_raw(z)

    def encode_e_obs_query(self, q_hclean: torch.Tensor) -> torch.Tensor:
        zq = self.obs_down(q_hclean.float())
        z = self.obs_ln1(self.obs_up(torch.cat([zq, zq, torch.zeros_like(zq)], dim=-1)))
        z = z + self.obs_ff2(F.gelu(self.obs_ff1(z)))
        return self.obs_ln_raw(z)

    @torch.no_grad()
    def stream_scan_n8(
        self,
        e_obs: torch.Tensor,      # [B, T, d_obs] detached
        q_obs: torch.Tensor,      # [B, d_obs] detached
        v_pre: torch.Tensor,      # [B, T, d_state] detached
        u_act: torch.Tensor,      # [B, T, d_state] detached
        v_post: torch.Tensor,     # [B, T, d_state] detached
        turn_mask: torch.Tensor | None,
        *,
        chi2_birth: float = 1.2,
        gamma_prior: float = 0.35,
        damping: float = 0.04,
        track_state_bytes: bool = False,
    ) -> dict[str, Any]:
        """Strict O(1) N8 4-Octant Information Filter (ZERO history buffers; includes k_e & g_bar_e)."""
        b, t_len, d = e_obs.shape
        dev = e_obs.device
        dtype = torch.float32
        n_hyp, k_s, k_c = 4, self.k_stages, self.k_cab

        q_mat, _ = torch.linalg.qr(self.q_out_basis.weight.detach().T)
        q_mat_sq = q_mat ** 2
        eye_k = torch.eye(k_s, device=dev, dtype=dtype)

        oct_init = torch.tensor(
            [
                [0.0] * k_s,
                [0.6 if (j % 2 == 0) else -0.6 for j in range(k_s)],
                [0.6 if ((j // 2) % 2 == 0) else -0.6 for j in range(k_s)],
                [-0.6 if (j % 2 == 0) else 0.6 for j in range(k_s)],
            ],
            device=dev,
            dtype=dtype,
        )

        # Strict O(1) fixed-size per-stream memory state (ZERO T-dependent arrays!)
        centroids = torch.zeros(b, k_c, d, device=dev, dtype=dtype)
        mu_slots = oct_init.view(1, 1, n_hyp, k_s).expand(b, k_c, n_hyp, k_s).clone()
        lam_slots = (gamma_prior * eye_k).view(1, 1, 1, k_s, k_s).expand(b, k_c, n_hyp, k_s, k_s).clone()
        oct_loglik = torch.zeros(b, k_c, n_hyp, device=dev, dtype=dtype)
        k_e = torch.ones(b, k_c, device=dev, dtype=dtype)
        g_bar_e = torch.zeros(b, k_c, k_s, device=dev, dtype=dtype)
        drawer_counts = torch.zeros(b, k_c, device=dev, dtype=dtype)
        active_cabs = torch.zeros(b, dtype=torch.long, device=dev)
        pi = torch.full((b, k_c), 1.0 / float(k_c), device=dev, dtype=dtype)
        bg_mean = torch.zeros(b, d, device=dev, dtype=dtype)
        bg_var = torch.ones(b, d, device=dev, dtype=dtype)

        if track_state_bytes:
            state_tensors = [centroids, mu_slots, lam_slots, oct_loglik, k_e, g_bar_e, drawer_counts, active_cabs, pi, bg_mean, bg_var]
            state_bytes_per_entity = int(sum(x.numel() * x.element_size() for x in state_tensors) // max(b, 1))
        else:
            state_bytes_per_entity = 0

        irls_weights = torch.zeros(b, t_len, device=dev, dtype=dtype)
        coh_forgets = torch.zeros(b, t_len, device=dev, dtype=dtype)

        e_unit = F.normalize(e_obs, p=2, dim=-1)
        q_unit = F.normalize(q_obs, p=2, dim=-1)
        q_sim_seq = torch.bmm(e_unit, q_unit.unsqueeze(-1)).squeeze(-1)
        eq_all = torch.matmul(e_obs, q_mat)
        cab_idx = torch.arange(k_c, device=dev).unsqueeze(0)
        b_idx = torch.arange(b, device=dev)

        al_all, eg_all, pa_all, a_mat, b_mat, w_mat = self.monoid.step_features(u_act)

        for t in range(t_len):
            valid_t = turn_mask[:, t] if turn_mask is not None else torch.ones(b, dtype=torch.bool, device=dev)
            x_t = e_obs[:, t]
            diff_q = eq_all[:, t] - bg_mean @ q_mat
            s_maha = (diff_q ** 2 / (bg_var @ q_mat_sq + 0.25)).sum(dim=-1)
            red_chi2 = s_maha / 16.0

            nu = 4.0
            w_t = (nu + 16.0) / (nu + s_maha.clamp_min(0.0))
            irls_weights[:, t] = torch.where(valid_t, w_t, irls_weights[:, t])

            alpha_bg = 0.08
            bg_mean = torch.where(valid_t.unsqueeze(-1), (1.0 - alpha_bg) * bg_mean + alpha_bg * x_t, bg_mean)
            bg_var = torch.where(valid_t.unsqueeze(-1), (1.0 - alpha_bg) * bg_var + alpha_bg * (x_t - bg_mean) ** 2, bg_var)

            act_mask = cab_idx < active_cabs.unsqueeze(1)
            dists_sq = ((x_t.unsqueeze(1) - centroids) ** 2).sum(dim=-1)
            c_unit = F.normalize(centroids, p=2, dim=-1)
            max_cos = (e_unit[:, t].unsqueeze(1) * c_unit).sum(dim=-1).masked_fill(~act_mask, -1.0).max(dim=-1).values

            is_init = valid_t & (active_cabs == 0)
            is_birth = valid_t & (~is_init) & (active_cabs < k_c) & ((red_chi2 > float(chi2_birth)) & (max_cos < 0.88))
            do_birth = is_init | is_birth
            do_route = valid_t & (~do_birth)

            if bool(do_birth.any()):
                sn = active_cabs.clamp(max=k_c - 1)
                centroids[b_idx[do_birth], sn[do_birth]] = x_t[do_birth]
                drawer_counts[b_idx[do_birth], sn[do_birth]] = 1.0
                k_e[b_idx[do_birth], sn[do_birth]] = 1.0
                active_cabs = torch.where(do_birth, (active_cabs + 1).clamp(max=k_c), active_cabs)

            if bool(do_route.any()):
                n_act_f = active_cabs.clamp(min=1).float().unsqueeze(1)
                prior = (0.92 * pi + 0.08 / n_act_f).masked_fill(~act_mask, 1e-8)
                log_p = torch.log(prior.clamp_min(1e-8)) - 0.5 * dists_sq / (1.2 ** 2 * float(d) + 1e-4)
                log_p = log_p.masked_fill(~act_mask, -1e9)
                post = torch.softmax(log_p, dim=-1) * act_mask.float()
                post = torch.where(do_route.unsqueeze(1), post, torch.zeros_like(post))
                pi = torch.where(do_route.unsqueeze(1), post, pi)
                top_k = post.argmax(dim=-1)

                r_idx = b_idx[do_route]
                d_idx = top_k[do_route]
                n_r = r_idx.shape[0]
                r_exp = r_idx.unsqueeze(1).expand(n_r, n_hyp).reshape(n_r * n_hyp)
                vp_in = v_pre[r_exp, t]
                vt_in = v_post[r_exp, t]
                pre_r = (
                    al_all[r_exp, t],
                    eg_all[r_exp, t],
                    pa_all[r_exp, t],
                    a_mat,
                    b_mat,
                    w_mat,
                )
                w_r = (w_t[do_route] * k_e[r_idx, d_idx].clamp(0.2, 2.0)).unsqueeze(1).expand(n_r, n_hyp).reshape(n_r * n_hyp)

                mu_c = mu_slots[r_idx, d_idx].reshape(n_r * n_hyp, k_s).clone()
                lam_p = lam_slots[r_idx, d_idx].reshape(n_r * n_hyp, k_s, k_s).clone()

                vp_0, jac_0 = self.monoid.forward_and_jacobian(vp_in, u_act[r_exp, t], mu_c, compute_jac=True, precomp=pre_r)
                err_0 = vt_in - vp_0

                best_h = oct_loglik[r_idx, d_idx].argmax(dim=-1)
                bh_idx = torch.arange(n_r, device=dev) * n_hyp + best_h
                g_step = torch.einsum("ndk,nd->nk", jac_0[bh_idx], err_0[bh_idx])
                g_hat = F.normalize(g_step, p=2, dim=-1, eps=1e-6)
                cos_g = (g_bar_e[r_idx, d_idx] * g_hat).sum(dim=-1)
                lam_coh = torch.exp(-2.5 * torch.clamp(cos_g - 0.35, min=0.0))
                coh_forgets[r_idx, t] = lam_coh
                g_bar_e[r_idx, d_idx] = 0.7 * g_bar_e[r_idx, d_idx] + 0.3 * g_hat
                k_e[r_idx, d_idx] = 0.8 * k_e[r_idx, d_idx] + 0.2 * w_t[do_route]

                lam_p_4d = lam_p.view(n_r, n_hyp, k_s, k_s)
                lam_p_4d = gamma_prior * eye_k.view(1, 1, k_s, k_s) + lam_coh.view(n_r, 1, 1, 1) * (lam_p_4d - gamma_prior * eye_k.view(1, 1, k_s, k_s))
                lam_p = lam_p_4d.reshape(n_r * n_hyp, k_s, k_s)

                jw = jac_0 * w_r.sqrt().view(-1, 1, 1)
                lam_n = lam_p + torch.einsum("ndk,ndl->nkl", jw, jw)
                rhs = torch.einsum("ndk,nd->nk", jac_0 * w_r.view(-1, 1, 1), err_0)
                delta = torch.linalg.solve(lam_n + damping * eye_k.unsqueeze(0), rhs.unsqueeze(-1)).squeeze(-1)
                mu_c = (mu_c + delta).clamp(-6.0, 6.0)

                err_f = err_0 - torch.bmm(jac_0, delta.unsqueeze(-1)).squeeze(-1)
                mu_slots[r_idx, d_idx] = mu_c.view(n_r, n_hyp, k_s)
                lam_slots[r_idx, d_idx] = lam_n.view(n_r, n_hyp, k_s, k_s)
                res_f = (err_f ** 2).sum(dim=-1).view(n_r, n_hyp)
                oct_loglik[r_idx, d_idx] -= 0.5 * res_f / 0.5

                post_w = post * w_t.unsqueeze(1) * (post > 0.05).float()
                cnt_old = drawer_counts
                cnt_new = cnt_old + post_w
                upd_m = do_route.unsqueeze(1) & (post_w > 0.0)
                cent_upd = (cnt_old.unsqueeze(-1) * centroids + post_w.unsqueeze(-1) * x_t.unsqueeze(1)) / cnt_new.unsqueeze(-1).clamp_min(1e-6)
                centroids = torch.where(upd_m.unsqueeze(-1), cent_upd, centroids)
                drawer_counts = torch.where(upd_m, cnt_new, drawer_counts)

        # Query-time Convex Covariance-Intersection over matching occupied drawers
        occ_mask = drawer_counts > 0.0
        c_unit = F.normalize(centroids, p=2, dim=-1)
        q_drawer_sim = torch.bmm(c_unit, q_unit.unsqueeze(-1)).squeeze(-1).masked_fill(~occ_mask, -1e9)
        w_ci = torch.softmax(4.0 * q_drawer_sim, dim=-1) * occ_mask.float()
        w_ci = w_ci / w_ci.sum(dim=-1, keepdim=True).clamp_min(1e-6)

        oct_w = torch.softmax(oct_loglik, dim=-1)
        mu_drawer = torch.einsum("bkh,bkhs->bks", oct_w, mu_slots)
        best_h_all = oct_w.argmax(dim=-1)
        lam_drawer = torch.gather(
            lam_slots, 2, best_h_all.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1).expand(-1, -1, 1, k_s, k_s)
        ).squeeze(2)

        lam_ci = torch.einsum("bk,bkij->bij", w_ci, lam_drawer)
        eta_ci = torch.einsum("bk,bki->bi", w_ci, torch.einsum("bkij,bkj->bki", lam_drawer, mu_drawer))
        mu_composed = torch.linalg.solve(lam_ci + damping * eye_k.unsqueeze(0), eta_ci.unsqueeze(-1)).squeeze(-1)
        cov_ci = torch.linalg.solve(lam_ci + damping * eye_k.unsqueeze(0), eye_k.unsqueeze(0).expand(b, -1, -1))

        return {
            "centroids": centroids,
            "mu_drawer": mu_drawer,
            "lam_drawer": lam_drawer,
            "mu_composed": mu_composed,
            "cov_ci": cov_ci,
            "drawer_counts": drawer_counts,
            "active_cabs": active_cabs,
            "irls_weights": irls_weights,
            "coh_forgets": coh_forgets,
            "q_sim_seq": q_sim_seq,
            "e_unit": e_unit,
            "state_bytes_per_entity": state_bytes_per_entity,
        }

    def query_ci_from_scan(self, scan: dict[str, Any], q_obs: torch.Tensor, damping: float = 0.04) -> dict[str, Any]:
        """Recompute query-time CI fusion and q_sim_seq without re-running the causal O(1) scan loop."""
        b = q_obs.shape[0]
        dev = q_obs.device
        k_s = self.k_stages
        eye_k = torch.eye(k_s, device=dev, dtype=torch.float32)
        q_unit = F.normalize(q_obs, p=2, dim=-1)
        q_sim_seq = torch.bmm(scan["e_unit"], q_unit.unsqueeze(-1)).squeeze(-1)

        occ_mask = scan["drawer_counts"] > 0.0
        c_unit = F.normalize(scan["centroids"], p=2, dim=-1)
        q_drawer_sim = torch.bmm(c_unit, q_unit.unsqueeze(-1)).squeeze(-1).masked_fill(~occ_mask, -1e9)
        w_ci = torch.softmax(4.0 * q_drawer_sim, dim=-1) * occ_mask.float()
        w_ci = w_ci / w_ci.sum(dim=-1, keepdim=True).clamp_min(1e-6)

        lam_drawer = scan["lam_drawer"]
        mu_drawer = scan["mu_drawer"]
        lam_ci = torch.einsum("bk,bkij->bij", w_ci, lam_drawer)
        eta_ci = torch.einsum("bk,bki->bi", w_ci, torch.einsum("bkij,bkj->bki", lam_drawer, mu_drawer))
        mu_composed = torch.linalg.solve(lam_ci + damping * eye_k.unsqueeze(0), eta_ci.unsqueeze(-1)).squeeze(-1)
        cov_ci = torch.linalg.solve(lam_ci + damping * eye_k.unsqueeze(0), eye_k.unsqueeze(0).expand(b, -1, -1))
        return {**scan, "mu_composed": mu_composed, "cov_ci": cov_ci, "q_sim_seq": q_sim_seq}

    def forward(
        self,
        span_hfinal: torch.Tensor,   # [B, T, 3, 1024] de-sinked
        turn_session_ids: torch.Tensor,
        q_hclean: torch.Tensor,      # [B, 1024] de-sinked
        wu_protos_clean: torch.Tensor,  # [8, 1024]
        turn_mask: torch.Tensor | None = None,
        *,
        chi2_birth: float = 1.2,
        return_rollout: bool = False,
        cached_scan: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        b, t_len, _, _ = span_hfinal.shape
        dev = span_hfinal.device

        q_obs = self.encode_e_obs_query(q_hclean).detach()
        v_turns, v_pre, u_act, v_post = self.encode_span_triplets(span_hfinal)
        v_turns = v_turns + self.sess_emb(turn_session_ids.clamp(0, 7))
        q_vec = self.q_ln(self.q_up(self.q_down(q_hclean.float())))

        if cached_scan is not None:
            scan = self.query_ci_from_scan(cached_scan, q_obs)
        else:
            e_obs = self.encode_e_obs_raw(span_hfinal).detach()
            scan = self.stream_scan_n8(
                e_obs, q_obs, v_pre.detach(), u_act.detach(), v_post.detach(), turn_mask, chi2_birth=chi2_birth
            )

        # Query T-monoid step + HybridKV readout
        v_q0 = self.q_v_proj(q_vec)
        u_q = self.q_u_proj(q_vec)
        v_q_hat, jac_q = self.monoid.forward_and_jacobian(v_q0, u_q, scan["mu_composed"], compute_jac=True)
        dir_var = torch.einsum("bdk,bkl,bdl->b", jac_q, scan["cov_ci"], jac_q).clamp_min(0.0) / float(self.d_state)

        q_exp = q_vec.unsqueeze(1).expand(-1, t_len, -1)
        gate_inp = torch.cat(
            [v_turns, q_exp, scan["q_sim_seq"].unsqueeze(-1), scan["irls_weights"].unsqueeze(-1), scan["coh_forgets"].unsqueeze(-1)],
            dim=-1,
        )
        write_logits = self.write_gate_net(gate_inp).squeeze(-1)
        if turn_mask is not None:
            write_logits = write_logits.masked_fill(~turn_mask, -1e9)
        write_gates = torch.sigmoid(write_logits)

        pos_frac = torch.linspace(0.0, float(self.m_kv - 1), t_len, device=dev).view(1, t_len, 1)
        slot_centers = torch.arange(self.m_kv, device=dev, dtype=torch.float32).view(1, 1, self.m_kv)
        pos_aff = torch.softmax(-0.5 * ((pos_frac - slot_centers) ** 2), dim=-1)
        eff_w = write_gates * (0.35 + 0.65 * scan["irls_weights"].clamp(0.0, 2.0) * 0.5)
        if turn_mask is not None:
            eff_w = eff_w * turn_mask.float()
        slot_weights = eff_w.unsqueeze(-1) * pos_aff
        slots = torch.bmm(slot_weights.transpose(1, 2), v_turns) / slot_weights.sum(dim=1).unsqueeze(-1).clamp_min(1e-4)
        slot_mask = slot_weights.sum(dim=1) > 1e-4
        for kv_blk in self.kv_layers:
            slots = kv_blk(slots, slot_mask=slot_mask)

        drawer_tokens = self.drawer_to_mem(torch.cat([scan["centroids"], scan["mu_drawer"]], dim=-1))
        monoid_tok = self.state_to_mem(v_q_hat).unsqueeze(1)
        mem_all = torch.cat([slots, drawer_tokens, monoid_tok], dim=1)
        mem_mask = torch.cat([slot_mask, scan["drawer_counts"] > 0.0, torch.ones(b, 1, dtype=torch.bool, device=dev)], dim=1)
        attn_ctx, _ = self.read_attn(
            q_vec.unsqueeze(1), mem_all, mem_all, key_padding_mask=~mem_mask, need_weights=False
        )
        z_read = self.ln_read(q_vec + attn_ctx.squeeze(1))

        # Project Delta_h in R^{1024} directly into de-sinked W_U state-prototype subspace (zero wu_bias)
        z_full = torch.cat([q_vec, z_read, v_q_hat], dim=-1)
        w8 = self.state_head(F.gelu(self.delta_down(z_full)))
        w8_c = w8 - w8.mean(dim=-1, keepdim=True)
        wp_n = F.normalize(wu_protos_clean.float(), p=2, dim=-1, eps=1e-6)
        delta_h = w8_c @ wp_n  # [B, 1024]
        raw_logits = self.wu_scale * (delta_h @ wp_n.T)

        # Non-oracle relevance / confidence gate
        slot_norm = F.normalize(slots, p=2, dim=-1)
        q_norm = F.normalize(q_vec, p=2, dim=-1).unsqueeze(-1)
        max_slot_sim = torch.bmm(slot_norm, q_norm).squeeze(-1).masked_fill(~slot_mask, -1.0).max(dim=-1, keepdim=True).values
        max_turn_sim = scan["q_sim_seq"].max(dim=-1, keepdim=True).values
        mean_turn_sim = scan["q_sim_seq"].mean(dim=-1, keepdim=True)
        mean_irls = scan["irls_weights"].mean(dim=-1, keepdim=True)
        conf_logit = self.conf_head(
            torch.cat([q_vec, z_read, max_slot_sim, max_turn_sim, mean_turn_sim, mean_irls, dir_var.unsqueeze(-1)], dim=-1)
        ).squeeze(-1)
        conf = torch.sigmoid(conf_logit)

        out: dict[str, Any] = {
            "delta_h": delta_h,
            "logits_raw": raw_logits,
            "dir_var": dir_var,
            "conf": conf,
            "conf_logit": conf_logit,
            "active_cabs": scan["active_cabs"],
            "scan_cache": scan,
        }
        if return_rollout:
            # 1-step & 3-step blind monoid rollout on turn transitions
            m_exp = scan["mu_composed"].unsqueeze(1).expand(b, t_len, self.k_stages)
            pred_1, _ = self.monoid.forward_and_jacobian(v_pre, u_act, m_exp, compute_jac=False)
            roll3 = []
            if t_len >= 3:
                v_r = v_pre[:, :-2]
                for step_k in range(3):
                    v_r, _ = self.monoid.forward_and_jacobian(v_r, u_act[:, step_k : t_len - 2 + step_k], m_exp[:, : t_len - 2], compute_jac=False)
                roll3.append((v_r, v_post[:, 2:]))
            out["roll_1"] = (pred_1, v_post)
            out["roll_3"] = roll3[0] if roll3 else None
        return out


class GatedDeltaNetSidecar113(nn.Module):
    """1.13-GatedDeltaNet-Sidecar: matched +-5% params to IMMSidecar113, bit-identical [B, T, 3, 1024] inputs."""

    def __init__(
        self,
        d_qwen: int = 1024,
        d_model: int = 128,
        d_state: int = 32,
        d_ff_dn: int = 224,
        r_span: int = 20,
        r_out: int = 24,
        n_classes: int = 8,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.d_state = int(d_state)

        self.span_down = nn.Linear(d_qwen, r_span, bias=False)
        self.span_fuse = nn.Linear(3 * r_span, d_model, bias=False)
        self.turn_ln = nn.LayerNorm(d_model)
        self.sess_emb = nn.Embedding(8, d_model)
        self.q_down = nn.Linear(d_qwen, r_span, bias=False)
        self.q_up = nn.Linear(r_span, d_model, bias=False)
        self.q_ln = nn.LayerNorm(d_model)

        self.blocks = nn.ModuleList([GatedDeltaNetBlock(d_model=d_model, d_ff=d_ff_dn, n_heads=8) for _ in range(2)])
        self.read_attn = nn.MultiheadAttention(d_model, num_heads=8, batch_first=True, bias=False)
        self.ln_read = nn.LayerNorm(d_model)

        self.v_pre_proj = nn.Linear(r_span, d_state, bias=False)
        self.v_post_proj = nn.Linear(r_span, d_state, bias=False)
        self.roll_step = nn.Sequential(nn.Linear(d_model + d_state, d_model), nn.GELU(), nn.Linear(d_model, d_state))

        self.delta_down = nn.Linear(2 * d_model, r_out, bias=False)
        self.state_head = nn.Linear(r_out, n_classes, bias=False)
        self.wu_scale = nn.Parameter(torch.tensor(4.0))
        self.conf_head = nn.Sequential(nn.Linear(2 * d_model + 3, 48), nn.GELU(), nn.Linear(48, 1))

    def forward(
        self,
        span_hfinal: torch.Tensor,
        turn_session_ids: torch.Tensor,
        q_hclean: torch.Tensor,
        wu_protos_clean: torch.Tensor,
        turn_mask: torch.Tensor | None = None,
        *,
        return_rollout: bool = False,
    ) -> dict[str, Any]:
        hf = span_hfinal.float()
        b, t_len, _, _ = hf.shape
        z_pre = self.span_down(hf[:, :, 0])
        z_act = self.span_down(hf[:, :, 1])
        z_del = self.span_down(hf[:, :, 2] - hf[:, :, 0])
        h_turns = self.turn_ln(self.span_fuse(torch.cat([z_pre, z_act, z_del], dim=-1))) + self.sess_emb(turn_session_ids.clamp(0, 7))
        for blk in self.blocks:
            h_turns = blk(h_turns)

        q_vec = self.q_ln(self.q_up(self.q_down(q_hclean.float())))
        attn_ctx, _ = self.read_attn(
            q_vec.unsqueeze(1), h_turns, h_turns, key_padding_mask=(~turn_mask) if turn_mask is not None else None, need_weights=False
        )
        z_read = self.ln_read(q_vec + attn_ctx.squeeze(1))

        w8 = self.state_head(F.gelu(self.delta_down(torch.cat([q_vec, z_read], dim=-1))))
        w8_c = w8 - w8.mean(dim=-1, keepdim=True)
        wp_n = F.normalize(wu_protos_clean.float(), p=2, dim=-1, eps=1e-6)
        delta_h = w8_c @ wp_n
        raw_logits = self.wu_scale * (delta_h @ wp_n.T)

        h_norm = F.normalize(h_turns, p=2, dim=-1)
        q_norm = F.normalize(q_vec, p=2, dim=-1).unsqueeze(-1)
        sims = torch.bmm(h_norm, q_norm).squeeze(-1)
        if turn_mask is not None:
            sims = sims.masked_fill(~turn_mask, -1.0)
        max_sim = sims.max(dim=-1, keepdim=True).values
        mean_sim = sims.mean(dim=-1, keepdim=True)
        norm_ratio = delta_h.norm(dim=-1, keepdim=True) / 20.0
        conf_logit = self.conf_head(torch.cat([q_vec, z_read, max_sim, mean_sim, norm_ratio], dim=-1)).squeeze(-1)
        conf = torch.sigmoid(conf_logit)

        out: dict[str, Any] = {
            "delta_h": delta_h,
            "logits_raw": raw_logits,
            "dir_var": torch.zeros(b, device=hf.device, dtype=torch.float32),
            "conf": conf,
            "conf_logit": conf_logit,
        }
        if return_rollout:
            v_pre = self.v_pre_proj(z_pre)
            v_post = self.v_post_proj(self.span_down(hf[:, :, 2]))
            pred_1 = self.roll_step(torch.cat([h_turns, v_pre], dim=-1))
            roll_3 = None
            if t_len >= 3:
                v_r = v_pre[:, :-2]
                for sk in range(3):
                    v_r = self.roll_step(torch.cat([h_turns[:, sk : t_len - 2 + sk], v_r], dim=-1))
                roll_3 = (v_r, v_post[:, 2:])
            out["roll_1"] = (pred_1, v_post)
            out["roll_3"] = roll_3
        return out


class IMMSidecarProParaP3(nn.Module):
    """Task P3 Unsegmented ProPara Sidecar (~90.6K +-5% params):

    - De-sinked H_final 3-span encoder + supervised InfoNCE/VICReg Stop-Sign E_obs
    - O(d) Householder-Branching Affine-Monoid (d_state=32, k_stages=6) + O(1) N8 + centered MacKay pi/8
    """

    def __init__(self, d_in: int = 1024, d_model: int = 64, d_state: int = 32, k_stages: int = 6, n_classes: int = 3) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.d_state = int(d_state)
        self.k_stages = int(k_stages)
        self.n_classes = int(n_classes)

        # Stop-Sign E_obs over 3-span delta features
        self.obs_down = nn.Linear(d_in, 16, bias=False)
        self.obs_up = nn.Linear(48, d_model, bias=False)
        self.obs_ln1 = nn.LayerNorm(d_model)
        self.obs_ff1 = nn.Linear(d_model, 96)
        self.obs_ff2 = nn.Linear(96, d_model)
        self.obs_ln_raw = nn.LayerNorm(d_model, elementwise_affine=False)
        self.obs_probe = nn.Linear(d_model, n_classes)
        self.obs_to_sigma = nn.Linear(d_model, d_state, bias=False)

        # Causal step sequence encoder
        self.sig_down = nn.Linear(d_in, 14, bias=False)
        self.sig_up = nn.Linear(42, d_model, bias=False)
        self.sig_ln = nn.LayerNorm(d_model)
        self.pair_proj = nn.Linear(2 * d_model, d_model, bias=False)
        self.gru = nn.GRUCell(d_model, d_model)
        self.v_to_state = nn.Linear(d_model, d_state, bias=False)
        self.u_to_state = nn.Linear(d_model, d_state, bias=False)

        self.monoid = HouseholderBranchingMonoid(d_state=d_state, k_stages=k_stages, n_ops=n_classes)
        self.readout = nn.Linear(d_state, n_classes, bias=True)

    def encode_e_obs_raw(self, h_spans: torch.Tensor) -> torch.Tensor:
        hf = h_spans.float()
        h_pre, h_act, h_del = hf[..., 0, :], hf[..., 1, :], hf[..., 2, :] - hf[..., 0, :]
        c = torch.cat([self.obs_down(h_pre), self.obs_down(h_act), self.obs_down(h_del)], dim=-1)
        z = self.obs_ln1(self.obs_up(c))
        z = z + self.obs_ff2(F.gelu(self.obs_ff1(z)))
        return self.obs_ln_raw(z)

    def encode_e_obs_whitened(self, h_spans: torch.Tensor) -> torch.Tensor:
        return self.encode_e_obs_raw(h_spans).detach()

    def extract_base_trajectory(self, h_spans: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        hf = h_spans.float()
        h_pre, h_act, h_del = hf[..., 0, :], hf[..., 1, :], hf[..., 2, :] - hf[..., 0, :]
        c = torch.cat([self.sig_down(h_pre), self.sig_down(h_act), self.sig_down(h_del)], dim=-1)
        s_seq = self.sig_ln(self.sig_up(c))
        y_obs = self.obs_to_sigma(self.encode_e_obs_whitened(h_spans))
        b, t_len, d = s_seq.shape
        h = torch.zeros(b, d, device=s_seq.device, dtype=s_seq.dtype)
        v_prev = torch.zeros(b, d, device=s_seq.device, dtype=s_seq.dtype)
        v0_list, u_list = [], []
        for t in range(t_len):
            s_t = s_seq[:, t]
            h = self.gru(self.pair_proj(torch.cat([s_t, s_t - v_prev], dim=-1)), h)
            v0 = s_t + 0.25 * h
            v_prev = v0
            v0_list.append(self.v_to_state(v0))
            u_list.append(self.u_to_state(h))
        return torch.stack(v0_list, dim=1), torch.stack(u_list, dim=1), y_obs
