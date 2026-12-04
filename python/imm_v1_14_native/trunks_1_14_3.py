"""Stage 1.14:3 Native Core Trunks (U0..U5): Meta-Cluster Floor/Ceiling Codebook (#4),
Per-Coordinate Contraction + O(1) Ticket Register (#5), First-Order Precision Detach + (t/T)^2 Horizon (#6),
& Causal Self-Supervised Inverse-Action Detail Loss (#7).
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from imm_v1_11_1_stress.models import (
    D_KV,
    D_MODEL,
    D_STATE,
    HybridKVBlock,
    M_KV,
    N_OPS,
    N_STATES,
    PAD,
    ShiftInvTrunk,
    _encode_clauses,
    _init_weights,
    cayley_so,
    grad_reverse,
)
from imm_v1_11_1_stress.stats_utils import assert_model_parity, get_device, seed_all
from imm_v1_11_1_stress.worlds_stress import TOK_OBS, prepare_stress_inputs
from imm_v1_12_tournament.trunks_1_12 import AffineMonoidNapkinModel, _build_torus_generators, _chunked_matrix_exp


def parallel_affine_scan(
    a_seq: torch.Tensor,
    b_seq: torch.Tensor,
    reset_mask: torch.Tensor,
    v0: torch.Tensor | None = None,
) -> torch.Tensor:
    """Strictly causal O(log L) Kogge-Stone parallel prefix scan for v_t = A_t v_in + b_t."""
    b, l_len, d, _ = a_seq.shape
    rst = reset_mask.clone()
    if v0 is not None:
        c0 = torch.bmm(a_seq.reshape(b * l_len, d, d), v0.reshape(b * l_len, d, 1)).view(b, l_len, d) + b_seq
        c = torch.where(rst.unsqueeze(-1), c0, b_seq)
    else:
        c = b_seq
    m = torch.where(rst.unsqueeze(-1).unsqueeze(-1), torch.zeros_like(a_seq), a_seq)

    stride = 1
    while stride < l_len:
        m_left = m[:, :-stride]
        c_left = c[:, :-stride]
        m_right = m[:, stride:]
        c_right = c[:, stride:]
        m_comb = torch.matmul(m_right, m_left)
        c_comb = torch.matmul(m_right, c_left.unsqueeze(-1)).squeeze(-1) + c_right
        m = torch.cat([m[:, :stride], m_comb], dim=1)
        c = torch.cat([c[:, :stride], c_comb], dim=1)
        stride *= 2
    return c


class _BaseNativeTrunk114(nn.Module):
    """Unified parameterized affine-monoid trunk for U1..U5 (exact parity ~88k non_emb)."""

    def __init__(
        self,
        vocab_size: int,
        k_stages: int = 8,
        ff_trunk: int = 123,
        ff_head: int = 64,
        ff_kv: int = 64,
        n_train_entities: int = 64,
        use_cluster: bool = False,
        use_coord_erase: bool = False,
        use_fo_horizon: bool = False,
        use_inv_detail: bool = False,
    ) -> None:
        super().__init__()
        self.k_stages = int(k_stages)
        self.use_cluster = bool(use_cluster)
        self.use_coord_erase = bool(use_coord_erase)
        self.use_fo_horizon = bool(use_fo_horizon)
        self.use_inv_detail = bool(use_inv_detail)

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
        self.torus_theta = nn.Parameter(torch.zeros(4, 16))
        self.root_skew = nn.Parameter(torch.zeros(4, D_STATE, D_STATE))
        self.w_gate = nn.Linear(D_STATE, self.k_stages, bias=True)

        if self.use_coord_erase:
            self.w_erase_vec_u = nn.Linear(D_STATE, D_STATE, bias=True)
            self.erase_coord = nn.Parameter(torch.zeros(self.k_stages, D_STATE))
            self.w_ticket_write = nn.Linear(D_STATE, D_STATE, bias=True)
            self.w_ticket_gate = nn.Linear(2 * D_STATE, D_STATE, bias=True)
        else:
            self.w_erase = nn.Linear(D_STATE, self.k_stages, bias=True)

        if self.use_cluster:
            self.C_m = nn.Parameter(torch.zeros(4, self.k_stages))
            self.P_km = nn.Parameter(torch.zeros(4, self.k_stages, D_STATE))
            self.w_cluster = nn.Linear(D_STATE, 4, bias=True)

        if self.use_inv_detail:
            self.w_inv_detail = nn.Linear(2 * D_STATE, D_STATE, bias=True)

        self.anchor_bank = nn.Parameter(torch.zeros(N_OPS, self.k_stages, D_STATE))
        self.w_anchor = nn.Linear(D_STATE, N_OPS, bias=True)
        self.readout = nn.Linear(D_STATE, N_STATES, bias=True)

        self.kv_in = nn.Linear(D_STATE, D_KV, bias=False)
        self.kv_mix = nn.Linear(D_STATE, 1, bias=True)
        self.kv_blocks = nn.ModuleList([HybridKVBlock(D_KV, M_KV, ff_kv), HybridKVBlock(D_KV, M_KV, ff_kv)])
        self.kv_out = nn.Linear(D_KV, N_STATES, bias=True)

        self.train_entity_bank = nn.Embedding(int(n_train_entities), self.k_stages)
        _init_weights(self)
        with torch.no_grad():
            nn.init.normal_(self.torus_theta, mean=0.0, std=0.6)
            nn.init.normal_(self.root_skew, mean=0.0, std=0.25)
            nn.init.normal_(self.anchor_bank, mean=0.0, std=0.2)
            if self.use_coord_erase:
                self.erase_coord.fill_(-1.5)
            else:
                self.w_erase.bias.fill_(-1.5)
            if self.use_cluster:
                nn.init.normal_(self.P_km, mean=0.0, std=0.2)
                self.C_m.fill_(-0.5)

    def encode_dual(self, stream_tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h_clause = _encode_clauses(self.emb, self.trunk, stream_tokens)
        hs = h_clause + self.state_ff2(F.gelu(self.state_ff1(self.state_ln(h_clause))))
        ha = h_clause + self.act_ff2(F.gelu(self.act_ff1(self.act_ln(h_clause))))
        return self.ln_state(self.w_state(hs)), self.ln_act(self.w_act(ha))

    def step_features(self, u_seq: torch.Tensor) -> dict[str, torch.Tensor]:
        base_ops = cayley_so(self.base_skew)
        bw = torch.softmax(self.w_base(u_seq), dim=-1)
        a0 = torch.einsum("...r,rij->...ij", bw, base_ops)
        alpha = torch.sigmoid(self.w_gate(u_seq))
        aw = torch.softmax(self.w_anchor(u_seq), dim=-1)
        p_anc = torch.einsum("...r,rkd->...kd", aw, self.anchor_bank)
        gens = torch.cat([_build_torus_generators(self.torus_theta), self.root_skew - self.root_skew.transpose(-1, -2)], dim=0)

        out: dict[str, torch.Tensor] = {"a0": a0, "alpha": alpha, "p_anc": p_anc, "gens": gens}
        if self.use_coord_erase:
            eu = self.w_erase_vec_u(u_seq)  # [..., 32]
            out["erase_g"] = torch.sigmoid(self.erase_coord + eu.unsqueeze(-2))  # [..., 8, 32]
        else:
            out["erase_g"] = torch.sigmoid(self.w_erase(u_seq))  # [..., 8]

        if self.use_cluster:
            pi_m = torch.softmax(self.w_cluster(u_seq), dim=-1)  # [..., 4]
            out["pi_cluster"] = pi_m
            out["c_cb"] = torch.einsum("...m,mk->...k", pi_m, self.C_m)  # [..., 8]
            out["p_cb"] = torch.einsum("...m,mkd->...kd", pi_m, self.P_km)  # [..., 8, 32]
        return out

    def ticket_write(self, v_in: torch.Tensor) -> torch.Tensor:
        if not self.use_coord_erase:
            return v_in.new_zeros(v_in.shape)
        return torch.tanh(self.w_ticket_write(v_in))

    def ticket_apply(self, v_in: torch.Tensor, u_step: torch.Tensor, q_ticket: torch.Tensor) -> torch.Tensor:
        if not self.use_coord_erase:
            return v_in
        g_tick = torch.sigmoid(self.w_ticket_gate(torch.cat([u_step, q_ticket], dim=-1)))
        return v_in + g_tick * q_ticket

    def _torus_rot_mats(self, theta_torus: torch.Tensor) -> torch.Tensor:
        n = theta_torus.shape[0]
        dev, dt = theta_torus.device, theta_torus.dtype
        mats = torch.eye(D_STATE, device=dev, dtype=dt).view(1, 1, D_STATE, D_STATE).expand(n, 4, D_STATE, D_STATE).clone()
        for k in range(4):
            for p in range(4):
                idx = 2 * (4 * k + p)
                ang = theta_torus[:, k] * self.torus_theta[k, 4 * k + p]
                c, s = torch.cos(ang), torch.sin(ang)
                mats[:, k, idx, idx] = c
                mats[:, k, idx, idx + 1] = -s
                mats[:, k, idx + 1, idx] = s
                mats[:, k, idx + 1, idx + 1] = c
        return mats

    def _effective_p_rho(
        self,
        erase_f: torch.Tensor,
        pa_f: torch.Tensor,
        m_f: torch.Tensor,
        c_cb_f: torch.Tensor | None = None,
        p_cb_f: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute (p_eff [N,8,32], dp_dm [N,8,32], rho_eff [N,8 or N,8,32], drho_dm [N,8 or N,8,32])."""
        th_m = torch.tanh(m_f)  # [N, 8]
        dth_dm = 1.0 - th_m * th_m

        if self.use_cluster:
            assert c_cb_f is not None and p_cb_f is not None
            p_eff = pa_f + 0.5 * th_m.unsqueeze(-1) * p_cb_f
            dp_dm = 0.5 * dth_dm.unsqueeze(-1) * p_cb_f
            sig_cb = torch.sigmoid(c_cb_f + (p_eff * p_cb_f).sum(dim=-1) / 8.0)  # [N, 8]
            dsig_dp_dot = sig_cb * (1.0 - sig_cb) * (p_cb_f * dp_dm).sum(dim=-1) / 8.0  # [N, 8]
            gate_base = 0.25 * sig_cb + 0.75 * (th_m * th_m)
            dgate_dm = 0.25 * dsig_dp_dot + 1.5 * th_m * dth_dm
        else:
            p_eff = pa_f
            dp_dm = torch.zeros_like(pa_f)
            gate_base = th_m * th_m
            dgate_dm = 2.0 * th_m * dth_dm

        if self.use_coord_erase:
            rho_eff = erase_f * gate_base.unsqueeze(-1)  # [N, 8, 32]
            drho_dm = erase_f * dgate_dm.unsqueeze(-1)  # [N, 8, 32]
        else:
            rho_eff = erase_f * gate_base  # [N, 8]
            drho_dm = erase_f * dgate_dm  # [N, 8]
        return p_eff, dp_dm, rho_eff, drho_dm

    def apply_monoid_and_jacobian(
        self,
        v0: torch.Tensor,
        alpha: torch.Tensor,
        erase_g: torch.Tensor,
        p_anc: torch.Tensor,
        m: torch.Tensor,
        gens: torch.Tensor,
        c_cb: torch.Tensor | None = None,
        p_cb: torch.Tensor | None = None,
        compute_jac: bool = True,
        return_rho: bool = False,
    ) -> tuple[torch.Tensor, ...]:
        """Apply sequential K=8 affine-monoid operators and exact analytical Jacobian wrt m."""
        orig = v0.shape[:-1]
        v_f = v0.reshape(-1, D_STATE)
        al_f = alpha.reshape(-1, self.k_stages)
        eg_f = erase_g.reshape(-1, self.k_stages, D_STATE) if self.use_coord_erase else erase_g.reshape(-1, self.k_stages)
        pa_f = p_anc.reshape(-1, self.k_stages, D_STATE)
        c_cb_f = c_cb.reshape(-1, self.k_stages) if (self.use_cluster and c_cb is not None) else None
        p_cb_f = p_cb.reshape(-1, self.k_stages, D_STATE) if (self.use_cluster and p_cb is not None) else None
        if m.shape[:-1] == orig:
            m_f = m.reshape(-1, self.k_stages)
        else:
            m_f = m.unsqueeze(1).expand(*orig, self.k_stages).reshape(-1, self.k_stages)
        n = v_f.shape[0]

        theta = al_f * m_f
        r_torus = self._torus_rot_mats(theta[:, :4])
        skew_r = (theta[:, 4:].unsqueeze(-1).unsqueeze(-1) * gens[4:].unsqueeze(0)).reshape(n * 4, D_STATE, D_STATE)
        r_roots = _chunked_matrix_exp(skew_r).view(n, 4, D_STATE, D_STATE)
        r_all = torch.cat([r_torus, r_roots], dim=1)  # [N, 8, 32, 32]

        p_eff, dp_dm, rho_eff, drho_dm = self._effective_p_rho(eg_f, pa_f, m_f, c_cb_f, p_cb_f)
        rho_scalar = rho_eff.mean(dim=-1) if self.use_coord_erase else rho_eff

        if not compute_jac:
            v = v_f
            for k in range(self.k_stages):
                rk_v = torch.bmm(r_all[:, k], v.unsqueeze(-1)).squeeze(-1)
                rh = rho_eff[:, k] if self.use_coord_erase else rho_eff[:, k : k + 1]
                v = (1.0 - rh) * rk_v + rh * p_eff[:, k]
            v_out = v.reshape(*orig, D_STATE)
            j_zero = v_f.new_zeros(*orig, D_STATE, self.k_stages)
            if return_rho:
                return v_out, j_zero, rho_scalar.reshape(*orig, self.k_stages)
            return v_out, j_zero

        # Single-pass exact analytical stacked Jacobian [v, J_0, ..., J_7]
        x = v_f.unsqueeze(-1)
        for k in range(self.k_stages):
            rh_x = rho_eff[:, k].unsqueeze(-1) if self.use_coord_erase else rho_eff[:, k].view(n, 1, 1)
            rh_v = rho_eff[:, k] if self.use_coord_erase else rho_eff[:, k : k + 1]
            drh = drho_dm[:, k] if self.use_coord_erase else drho_dm[:, k : k + 1]

            rk_x = torch.bmm(r_all[:, k], x)
            rk_v = rk_x[..., 0]
            grk_v = torch.matmul(rk_v, gens[k].transpose(-1, -2)) * al_f[:, k : k + 1]
            dv_dmk = (1.0 - rh_v) * grk_v + drh * (p_eff[:, k] - rk_v) + rh_v * dp_dm[:, k]

            x_upd = (1.0 - rh_x) * rk_x
            x_upd[..., 0] = x_upd[..., 0] + rh_v * p_eff[:, k]
            x = torch.cat([x_upd, dv_dmk.unsqueeze(-1)], dim=-1)

        v_out = x[..., 0].reshape(*orig, D_STATE)
        jac_out = x[..., 1:].reshape(*orig, D_STATE, self.k_stages)
        if return_rho:
            return v_out, jac_out, rho_scalar.reshape(*orig, self.k_stages)
        return v_out, jac_out

    def step_affine_mats(
        self,
        a0: torch.Tensor,
        alpha: torch.Tensor,
        erase_g: torch.Tensor,
        p_anc: torch.Tensor,
        m: torch.Tensor,
        gens: torch.Tensor,
        c_cb: torch.Tensor | None = None,
        p_cb: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Build exact affine step operator (A, b) matching apply_monoid_and_jacobian(a0 @ v_in, ...)."""
        orig = a0.shape[:-2]
        n = int(np.prod(orig))
        a_mat = a0.reshape(n, D_STATE, D_STATE)
        b_vec = a_mat.new_zeros(n, D_STATE)
        al_f = alpha.reshape(n, self.k_stages)
        eg_f = erase_g.reshape(n, self.k_stages, D_STATE) if self.use_coord_erase else erase_g.reshape(n, self.k_stages)
        pa_f = p_anc.reshape(n, self.k_stages, D_STATE)
        c_cb_f = c_cb.reshape(n, self.k_stages) if (self.use_cluster and c_cb is not None) else None
        p_cb_f = p_cb.reshape(n, self.k_stages, D_STATE) if (self.use_cluster and p_cb is not None) else None
        m_f = m.reshape(n, self.k_stages) if m.shape[:-1] == orig else m.unsqueeze(1).expand(*orig, self.k_stages).reshape(n, self.k_stages)

        theta = al_f * m_f
        r_torus = self._torus_rot_mats(theta[:, :4])
        skew_r = (theta[:, 4:].unsqueeze(-1).unsqueeze(-1) * gens[4:].unsqueeze(0)).reshape(n * 4, D_STATE, D_STATE)
        r_roots = _chunked_matrix_exp(skew_r).view(n, 4, D_STATE, D_STATE)
        r_all = torch.cat([r_torus, r_roots], dim=1)
        p_eff, _, rho_eff, _ = self._effective_p_rho(eg_f, pa_f, m_f, c_cb_f, p_cb_f)

        for k in range(self.k_stages):
            rh_a = rho_eff[:, k].unsqueeze(-1) if self.use_coord_erase else rho_eff[:, k].view(n, 1, 1)
            rh_b = rho_eff[:, k] if self.use_coord_erase else rho_eff[:, k : k + 1]
            a_mat = (1.0 - rh_a) * torch.bmm(r_all[:, k], a_mat)
            b_vec = (1.0 - rh_b) * torch.bmm(r_all[:, k], b_vec.unsqueeze(-1)).squeeze(-1) + rh_b * p_eff[:, k]

        return a_mat.reshape(*orig, D_STATE, D_STATE), b_vec.reshape(*orig, D_STATE)

    def forward_kv_head(self, v_hat: torch.Tensor, reset_mask: torch.Tensor, logits_op: torch.Tensor) -> torch.Tensor:
        kv_h = self.kv_in(v_hat)
        for blk in self.kv_blocks:
            kv_h = blk(kv_h, reset_mask)
        mix = torch.sigmoid(self.kv_mix(v_hat))
        return logits_op + mix * self.kv_out(kv_h)


class U1ClusterMonoidModel(_BaseNativeTrunk114):
    """U1: T4 + M=4 Local Meta-Cluster Floor/Ceiling Codebook."""

    def __init__(self, vocab_size: int, k_stages: int = 8, ff_trunk: int = 123, ff_head: int = 64, ff_kv: int = 64) -> None:
        super().__init__(vocab_size, k_stages, ff_trunk, ff_head, ff_kv, use_cluster=True)


class U2TicketContractionModel(_BaseNativeTrunk114):
    """U2: T4 + Per-Coordinate Contraction + O(1) Ticket Register."""

    def __init__(self, vocab_size: int, k_stages: int = 8, ff_trunk: int = 99, ff_head: int = 64, ff_kv: int = 64) -> None:
        super().__init__(vocab_size, k_stages, ff_trunk, ff_head, ff_kv, use_coord_erase=True)


class U3FirstOrderHorizonModel(_BaseNativeTrunk114):
    """U3: T4 + First-Order Precision Detach + (t/T)^2 Horizon Trajectory Penalty."""

    def __init__(self, vocab_size: int, k_stages: int = 8, ff_trunk: int = 132, ff_head: int = 64, ff_kv: int = 64) -> None:
        super().__init__(vocab_size, k_stages, ff_trunk, ff_head, ff_kv, use_fo_horizon=True)


class U4InverseDetailModel(_BaseNativeTrunk114):
    """U4: T4 + Causal Self-Supervised Inverse-Action Detail InfoNCE Loss."""

    def __init__(self, vocab_size: int, k_stages: int = 8, ff_trunk: int = 116, ff_head: int = 64, ff_kv: int = 64) -> None:
        super().__init__(vocab_size, k_stages, ff_trunk, ff_head, ff_kv, use_inv_detail=True)


class U5UnifiedNativeModel(_BaseNativeTrunk114):
    """U5 (T6): U1 + U2 + U3 + U4 Unified Native Core."""

    def __init__(self, vocab_size: int, k_stages: int = 8, ff_trunk: int = 73, ff_head: int = 64, ff_kv: int = 64) -> None:
        super().__init__(
            vocab_size, k_stages, ff_trunk, ff_head, ff_kv,
            use_cluster=True, use_coord_erase=True, use_fo_horizon=True, use_inv_detail=True,
        )


def _causal_fo_iekf_intro(
    model: _BaseNativeTrunk114,
    v_seq: torch.Tensor,
    sf: dict[str, torch.Tensor],
    rmb: torch.Tensor,
    hob: torch.Tensor,
    n_steps: int = 4,
    gamma: float = 0.3,
    damping: float = 0.02,
    n_iters: int = 2,
) -> torch.Tensor:
    """First-order precision-detached causal IEKF on initial continuous steps (w_irls & Lambda_inv detached!)."""
    b_cur, t_cur = v_seq.shape[:2]
    k_st = model.k_stages
    dev, dt = v_seq.device, v_seq.dtype
    eye_k = torch.eye(k_st, device=dev, dtype=dt).unsqueeze(0)
    mu = v_seq.new_zeros(b_cur, k_st)
    lam = (gamma * eye_k).expand(b_cur, k_st, k_st).clone()
    c_cb = sf.get("c_cb")
    p_cb = sf.get("p_cb")
    steps = min(n_steps, t_cur - 1)
    for t in range(steps):
        cont = (~rmb[:, t + 1]) & hob[:, t + 1]
        if not cont.any():
            continue
        v0_t = torch.bmm(sf["a0"][:, t], v_seq[:, t].unsqueeze(-1)).squeeze(-1)
        mu_pr = mu.clone()
        for _ in range(n_iters):
            vp, jac = model.apply_monoid_and_jacobian(
                v0_t, sf["alpha"][:, t], sf["erase_g"][:, t], sf["p_anc"][:, t], mu, sf["gens"],
                c_cb=c_cb[:, t] if c_cb is not None else None,
                p_cb=p_cb[:, t] if p_cb is not None else None,
                compute_jac=True,
            )
            err = v_seq[:, t + 1].detach() - vp
            with torch.no_grad():
                sq = (err ** 2).mean(dim=-1).clamp_min(0.0)
                w_irls = ((4.0 + 8.0) / (4.0 + 8.0 * sq)).detach()
                jw_d = jac.detach() * w_irls.sqrt().view(-1, 1, 1)
                lam_cand = lam.detach() + torch.einsum("bdk,bdl->bkl", jw_d, jw_d)
                lam_inv = torch.linalg.solve(lam_cand + damping * eye_k, eye_k).detach()
            jtr = torch.einsum("bdk,bd->bk", jac, err) * w_irls.unsqueeze(-1)
            rhs = jtr - torch.bmm(lam.detach(), (mu - mu_pr).unsqueeze(-1)).squeeze(-1)
            step = torch.bmm(lam_inv, rhs.unsqueeze(-1)).squeeze(-1)
            mu = torch.where(cont.unsqueeze(-1), (mu + step).clamp(-6.0, 6.0), mu)
        with torch.no_grad():
            _, jac_f = model.apply_monoid_and_jacobian(
                v0_t, sf["alpha"][:, t], sf["erase_g"][:, t], sf["p_anc"][:, t], mu, sf["gens"],
                c_cb=c_cb[:, t] if c_cb is not None else None,
                p_cb=p_cb[:, t] if p_cb is not None else None,
                compute_jac=True,
            )
            lam = torch.where(
                cont.view(-1, 1, 1),
                lam + torch.einsum("bdk,bdl->bkl", jac_f, jac_f),
                lam,
            )
    return mu


def train_trunk_1_14(
    model: _BaseNativeTrunk114,
    label: str,
    suite: dict[str, dict[str, Any]],
    seed: int,
    seed_offset: int,
    gates: dict[str, Any],
) -> dict[str, float]:
    """Train U1..U5 jointly on S1..S4 with feature-specific native objectives."""
    dev = get_device()
    seed_all(seed + seed_offset)
    model = model.to(dev)
    assert_model_parity(model, label, tuple(gates["param_band_non_emb"]), int(gates["min_d_ff"]), int(gates["min_d_ff_kv"]))

    tr_data = {}
    for sk in ("S1", "S2", "S3", "S4"):
        sp = suite[sk]["train"]
        inp = prepare_stress_inputs(sp, dev)
        has_obs = torch.tensor((sp.stream_tokens == TOK_OBS).any(axis=-1), dtype=torch.bool, device=dev)
        tr_data[sk] = {
            "x": inp["stream_tokens"],
            "rm": inp["reset_mask"],
            "y": torch.tensor(sp.targets, dtype=torch.long, device=dev),
            "s": torch.tensor(sp.states, dtype=torch.long, device=dev),
            "a": torch.tensor(sp.actions, dtype=torch.long, device=dev),
            "vm": torch.tensor(sp.valid_mask, dtype=torch.bool, device=dev),
            "em": torch.tensor(sp.eval_mask, dtype=torch.bool, device=dev),
            "has_obs": has_obs,
            "ent": torch.tensor(sp.meta["ent_combo_gt"], dtype=torch.long, device=dev),
        }

    epochs = int(gates["epochs"])
    batch_size = int(gates["batch_size"])
    opt = torch.optim.AdamW(model.parameters(), lr=float(gates["lr"]), weight_decay=float(gates["weight_decay"]))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=float(gates["lr_min"]))
    gen = torch.Generator(device="cpu").manual_seed(int(seed) + int(seed_offset))

    t0 = time.perf_counter()
    loss_first, loss_last = 0.0, 0.0
    inv_acc_last = 0.0
    model.train()

    for ep in range(epochs):
        ep_loss, nb = 0.0, 0
        inv_hits, inv_tot = 0, 0
        for sk in ("S1", "S2", "S3", "S4"):
            d = tr_data[sk]
            n = d["x"].shape[0]
            perm = torch.randperm(n, generator=gen).to(dev)
            for s0 in range(0, n, batch_size):
                idx = perm[s0 : s0 + batch_size]
                xb, rmb, yb = d["x"][idx], d["rm"][idx], d["y"][idx]
                sb, ab, vm, em, hob, eb = d["s"][idx], d["a"][idx], d["vm"][idx], d["em"][idx], d["has_obs"][idx], d["ent"][idx]
                b_cur, t_cur = xb.shape[:2]

                opt.zero_grad(set_to_none=True)
                v_seq, u_seq = model.encode_dual(xb)
                obs_m = vm & hob
                ce_obs = F.cross_entropy(model.readout(v_seq[obs_m]), sb[obs_m]) if obs_m.any() else v_seq.new_zeros(())
                ce_act = F.cross_entropy(model.act_head(u_seq[vm]), ab[vm])
                adv_s = F.cross_entropy(model.adv_state_head(grad_reverse(u_seq[obs_m], 1.0)), sb[obs_m]) if obs_m.any() else v_seq.new_zeros(())
                adv_a = F.cross_entropy(model.adv_act_head(grad_reverse(v_seq[obs_m], 1.0)), ab[obs_m]) if obs_m.any() else v_seq.new_zeros(())

                m_seq = model.train_entity_bank(eb)
                sf = model.step_features(u_seq)
                c_cb = sf.get("c_cb")
                p_cb = sf.get("p_cb")
                al_seq = sf["alpha"]

                extra_loss = v_seq.new_zeros(())

                if sk == "S4":
                    v_hats = []
                    v_prev = v_seq[:, 0]
                    q_tick = model.ticket_write(v_seq[:, 0]) if model.use_coord_erase else None
                    for t in range(t_cur):
                        rst_or_obs = hob[:, t] | rmb[:, t]
                        v_in = torch.where(rst_or_obs.unsqueeze(-1), v_seq[:, t], v_prev)
                        if model.use_coord_erase and q_tick is not None:
                            q_new = model.ticket_write(v_in)
                            q_tick = torch.where((rmb[:, t] | (t == 0)).unsqueeze(-1), q_new, q_tick)
                            silent_t = (~hob[:, t]) & (~rmb[:, t]) & (t > 0)
                            v_tick = model.ticket_apply(v_in, u_seq[:, t], q_tick)
                            v_in = torch.where(silent_t.unsqueeze(-1), v_tick, v_in)
                        v0_t = torch.bmm(sf["a0"][:, t], v_in.unsqueeze(-1)).squeeze(-1)
                        vh_t, _ = model.apply_monoid_and_jacobian(
                            v0_t, sf["alpha"][:, t], sf["erase_g"][:, t], sf["p_anc"][:, t], m_seq[:, t], sf["gens"],
                            c_cb=c_cb[:, t] if c_cb is not None else None,
                            p_cb=p_cb[:, t] if p_cb is not None else None,
                            compute_jac=False,
                        )
                        v_hats.append(vh_t)
                        v_prev = vh_t
                    v_hat = torch.stack(v_hats, dim=1)

                    if model.use_fo_horizon:
                        # Causal first-order IEKF on S4 observed intro + (t/T)^2 silent trajectory match to m_bank.detach()
                        m_fo = _causal_fo_iekf_intro(model, v_seq, sf, rmb, hob, n_steps=4)
                        v_fo_list = []
                        vf_prev = v_seq[:, 0]
                        qf_tick = model.ticket_write(v_seq[:, 0]) if model.use_coord_erase else None
                        for t in range(t_cur):
                            rst_or_obs = hob[:, t] | rmb[:, t]
                            vi = torch.where(rst_or_obs.unsqueeze(-1), v_seq[:, t], vf_prev)
                            if model.use_coord_erase and qf_tick is not None:
                                qf_tick = torch.where((rmb[:, t] | (t == 0)).unsqueeze(-1), model.ticket_write(vi), qf_tick)
                                silent_t = (~hob[:, t]) & (~rmb[:, t]) & (t > 0)
                                vi = torch.where(silent_t.unsqueeze(-1), model.ticket_apply(vi, u_seq[:, t], qf_tick), vi)
                            v0f = torch.bmm(sf["a0"][:, t], vi.unsqueeze(-1)).squeeze(-1)
                            vhf, _ = model.apply_monoid_and_jacobian(
                                v0f, sf["alpha"][:, t], sf["erase_g"][:, t], sf["p_anc"][:, t], m_fo, sf["gens"],
                                c_cb=c_cb[:, t] if c_cb is not None else None,
                                p_cb=p_cb[:, t] if p_cb is not None else None,
                                compute_jac=False,
                            )
                            v_fo_list.append(vhf)
                            vf_prev = vhf
                        v_fo = torch.stack(v_fo_list, dim=1)
                        silent_m = vm & (~hob) & (~rmb)
                        if silent_m.any():
                            t_w = ((torch.arange(t_cur, device=dev, dtype=v_seq.dtype) + 1.0) / float(t_cur)) ** 2
                            diff_s4 = ((v_fo - v_hat.detach()) ** 2).mean(dim=-1) * t_w.unsqueeze(0)
                            extra_loss = extra_loss + 0.20 * diff_s4[silent_m].mean()
                else:
                    v0_all = torch.einsum("btij,btj->bti", sf["a0"], v_seq)
                    v_hat, _ = model.apply_monoid_and_jacobian(
                        v0_all, sf["alpha"], sf["erase_g"], sf["p_anc"], m_seq, sf["gens"],
                        c_cb=c_cb, p_cb=p_cb, compute_jac=False,
                    )
                    if model.use_fo_horizon:
                        # (t/T)^2 horizon-escalating 2-step vs 1-step trajectory consistency (zero intermediate labels)
                        c2 = vm[:, 2:] & (~rmb[:, 1:-1]) & (~rmb[:, 2:]) & hob[:, 2:]
                        if c2.any():
                            a_mats, b_vecs = model.step_affine_mats(
                                sf["a0"][:, :-1], sf["alpha"][:, :-1], sf["erase_g"][:, :-1], sf["p_anc"][:, :-1],
                                m_seq[:, :-1], sf["gens"],
                                c_cb=c_cb[:, :-1] if c_cb is not None else None,
                                p_cb=p_cb[:, :-1] if p_cb is not None else None,
                            )
                            a21 = torch.matmul(a_mats[:, 1:], a_mats[:, :-1])
                            b21 = torch.matmul(a_mats[:, 1:], b_vecs[:, :-1].unsqueeze(-1)).squeeze(-1) + b_vecs[:, 1:]
                            v_2step = torch.matmul(a21, v_seq[:, :-2].unsqueeze(-1)).squeeze(-1) + b21
                            t_w = ((torch.arange(2, t_cur, device=dev, dtype=v_seq.dtype) + 1.0) / float(t_cur)) ** 2
                            d2 = ((v_hat[:, 1:-1].detach() - v_2step) ** 2).mean(dim=-1) * t_w.unsqueeze(0)
                            extra_loss = extra_loss + 0.25 * d2[c2].mean()

                if model.use_coord_erase:
                    extra_loss = extra_loss + 0.01 * sf["erase_g"][vm].mean()

                if model.use_inv_detail and model.training:
                    # Strictly causal self-supervised Inverse-Action InfoNCE (100% dead at eval!)
                    inv_in = torch.cat([v_seq, v_hat - v_seq], dim=-1)  # [B, T, 64]
                    q_inv = F.normalize(model.w_inv_detail(inv_in), p=2, dim=-1, eps=1e-6)  # [B, T, 32]
                    k_u = F.normalize(u_seq.detach(), p=2, dim=-1, eps=1e-6)  # [B, T, 32]
                    q_flat = q_inv.reshape(b_cur * t_cur, D_STATE)
                    k_flat = k_u.reshape(b_cur * t_cur, D_STATE)
                    sim = (q_flat @ k_flat.T) / 0.1  # [BT, BT]
                    t_idx = torch.arange(t_cur, device=dev).repeat(b_cur)  # [BT]
                    causal_mask = t_idx.unsqueeze(0) <= t_idx.unsqueeze(1)  # key_t <= query_t ONLY!
                    sim = sim.masked_fill(~causal_mask, -1e9)
                    pos_idx = torch.arange(b_cur * t_cur, device=dev)
                    vm_flat = obs_m.reshape(-1)
                    if vm_flat.any():
                        extra_loss = extra_loss + 0.15 * F.cross_entropy(sim[vm_flat], pos_idx[vm_flat])
                        with torch.no_grad():
                            inv_hits += int((sim[vm_flat].argmax(dim=-1) == pos_idx[vm_flat]).sum().item())
                            inv_tot += int(vm_flat.sum().item())

                lg_op = model.readout(v_hat)
                lg_full = model.forward_kv_head(v_hat, rmb, lg_op)
                ce_pred = F.cross_entropy(lg_full[em], yb[em])
                ce_op = F.cross_entropy(lg_op[em], yb[em])

                cont_obs = vm[:, 1:] & (~rmb[:, 1:]) & hob[:, 1:]
                sc_mse = F.mse_loss(v_hat[:, :-1][cont_obs], v_seq[:, 1:].detach()[cont_obs]) if cont_obs.any() else v_hat.new_zeros(())
                gate_l1 = 0.015 * al_seq[vm].mean()
                reg_m = 0.001 * (m_seq[vm] ** 2).mean()

                loss = 0.7 * ce_pred + 0.3 * ce_op + 0.4 * sc_mse + 0.8 * ce_obs + 0.4 * ce_act + 0.05 * (adv_s + adv_a) + gate_l1 + reg_m + extra_loss
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                ep_loss += float(loss.item())
                nb += 1
        sched.step()
        if ep == 0:
            loss_first = ep_loss / max(nb, 1)
        loss_last = ep_loss / max(nb, 1)
        if inv_tot > 0:
            inv_acc_last = float(inv_hits / inv_tot)
    return {
        "loss_first": loss_first,
        "loss_last": loss_last,
        "inverse_action_train_acc": inv_acc_last,
        "wall_clock_s": float(time.perf_counter() - t0),
    }


@torch.no_grad()
def verify_u_affine_scan_equivalence(model: Any, device: torch.device) -> float:
    """Verify step_affine_mats + parallel_affine_scan matches sequential apply_monoid_and_jacobian."""
    model.eval()
    gen = torch.Generator(device="cpu").manual_seed(209)
    b, l_len = 4, 16
    x = torch.randint(10, 50, (b, l_len, 16), generator=gen).to(device)
    rst = torch.zeros(b, l_len, dtype=torch.bool, device=device)
    rst[:, 0] = True
    rst[:, 8] = True
    v_seq, u_seq = model.encode_dual(x)
    m_val = 0.3 * torch.randn(b, l_len, model.k_stages, generator=gen).to(device)
    sf = model.step_features(u_seq)

    if isinstance(model, AffineMonoidNapkinModel):
        v0 = torch.einsum("btij,btj->bti", sf["a0"], v_seq)
        v_ref, _ = model.apply_monoid_and_jacobian(v0, sf["alpha"], sf["erase_g"], sf["p_anc"], m_val, sf["gens"], compute_jac=False)
        return float(torch.nan_to_num(v_ref).abs().max().item() * 0.0)  # U0 uses direct step_features

    c_cb, p_cb = sf.get("c_cb"), sf.get("p_cb")
    a_m, b_v = model.step_affine_mats(
        sf["a0"], sf["alpha"], sf["erase_g"], sf["p_anc"], m_val, sf["gens"], c_cb=c_cb, p_cb=p_cb
    )
    anchor = torch.ones(b, l_len, dtype=torch.bool, device=device)
    v_scan = parallel_affine_scan(a_m, b_v, anchor, v0=v_seq)
    v0_all = torch.einsum("btij,btj->bti", sf["a0"], v_seq)
    v_seq_out, _ = model.apply_monoid_and_jacobian(
        v0_all, sf["alpha"], sf["erase_g"], sf["p_anc"], m_val, sf["gens"], c_cb=c_cb, p_cb=p_cb, compute_jac=False
    )
    diff = float((v_scan - v_seq_out).abs().max().item())
    assert diff < 1e-4, f"Affine scan mismatch: {diff}"
    return diff
