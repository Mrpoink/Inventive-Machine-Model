"""Stage 1.13:2 Core Monoid Trunks (T5a, T5b, T5c): O(d) Householder Reflection-Projection,
State-Branching z_cond, 2-Step Associative Composition Loss, & O(log L) Parallel Prefix Scan.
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
from imm_v1_12_tournament.trunks_1_12 import _build_torus_generators, _chunked_matrix_exp


def parallel_affine_scan(
    a_seq: torch.Tensor,
    b_seq: torch.Tensor,
    reset_mask: torch.Tensor,
    v0: torch.Tensor | None = None,
) -> torch.Tensor:
    """Strictly causal O(log L) Kogge-Stone parallel prefix scan for v_t = A_t v_in + b_t.

    When reset_mask[b, t] is True (or t == 0 with v0 given), step t restarts from v0[b, t] (or 0),
    making its monoid element (M_t = 0, c_t = A_t v0_t + b_t). Otherwise (M_t = A_t, c_t = b_t).
    """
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


def sequential_affine_loop(
    a_seq: torch.Tensor,
    b_seq: torch.Tensor,
    reset_mask: torch.Tensor,
    v0: torch.Tensor | None = None,
) -> torch.Tensor:
    """Reference sequential O(L) affine loop matching parallel_affine_scan."""
    b, l_len, d, _ = a_seq.shape
    out = a_seq.new_zeros(b, l_len, d)
    v_prev = a_seq.new_zeros(b, d)
    for t in range(l_len):
        if v0 is not None:
            v_in = torch.where(reset_mask[:, t : t + 1], v0[:, t], v_prev)
        else:
            v_in = torch.where(reset_mask[:, t : t + 1], torch.zeros_like(v_prev), v_prev)
        v_t = torch.bmm(a_seq[:, t], v_in.unsqueeze(-1)).squeeze(-1) + b_seq[:, t]
        out[:, t] = v_t
        v_prev = v_t
    return out


@torch.no_grad()
def benchmark_parallel_scan(
    device: torch.device,
    batch_size: int = 128,
    seq_len: int = 32,
    repeats: int = 40,
) -> dict[str, float]:
    """Benchmark O(log L) parallel_affine_scan vs sequential loop at chunk L=32."""
    gen = torch.Generator(device="cpu").manual_seed(209)
    a = 0.08 * torch.randn(batch_size, seq_len, D_STATE, D_STATE, generator=gen).to(device)
    b = torch.randn(batch_size, seq_len, D_STATE, generator=gen).to(device)
    v0 = torch.randn(batch_size, seq_len, D_STATE, generator=gen).to(device)
    rst = torch.zeros(batch_size, seq_len, dtype=torch.bool, device=device)
    rst[:, 0] = True
    rst[:, 16] = True

    ref = sequential_affine_loop(a, b, rst, v0=v0)
    par = parallel_affine_scan(a, b, rst, v0=v0)
    max_diff = float((ref - par).abs().max().item())

    # Future-peek check on parallel_affine_scan (perturbing t=16 cannot affect t < 16)
    a_pert = a.clone()
    a_pert[:, 16:] = -a_pert[:, 16:]
    par_pert = parallel_affine_scan(a_pert, b, rst, v0=v0)
    scan_future_peek = float((par[:, :16] - par_pert[:, :16]).abs().max().item())

    for _ in range(5):
        sequential_affine_loop(a, b, rst, v0=v0)
        parallel_affine_scan(a, b, rst, v0=v0)
    if device.type == "cuda":
        torch.cuda.synchronize(device)

    t0 = time.perf_counter()
    for _ in range(repeats):
        sequential_affine_loop(a, b, rst, v0=v0)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    seq_ms = (time.perf_counter() - t0) * 1000.0 / float(repeats)

    t1 = time.perf_counter()
    for _ in range(repeats):
        parallel_affine_scan(a, b, rst, v0=v0)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    scan_ms = (time.perf_counter() - t1) * 1000.0 / float(repeats)

    return {
        "seq_ms": float(seq_ms),
        "scan_ms": float(scan_ms),
        "scan_speedup_x": float(seq_ms / max(scan_ms, 1e-6)),
        "scan_max_diff": max_diff,
        "scan_future_peek": scan_future_peek,
    }


class _BaseMonoidTrunk113(nn.Module):
    """Shared base for T5a (Householder), T5b (z_cond + Scan Cartan), T5c (z_cond + Scan Householder)."""

    def __init__(
        self,
        vocab_size: int,
        k_stages: int = 8,
        ff_trunk: int = 160,
        ff_head: int = 64,
        ff_kv: int = 64,
        n_train_entities: int = 64,
        use_householder: bool = True,
        use_z_cond: bool = True,
    ) -> None:
        super().__init__()
        self.k_stages = int(k_stages)
        self.use_householder = bool(use_householder)
        self.use_z_cond = bool(use_z_cond)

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

        gate_in_dim = D_STATE + 4 if self.use_z_cond else D_STATE
        if self.use_z_cond:
            self.w_cond = nn.Linear(D_STATE, 4, bias=True)

        if self.use_householder:
            self.householder_u = nn.Parameter(torch.zeros(4, D_STATE))
            self.w_tau_u = nn.Linear(gate_in_dim, 4, bias=True)
        else:
            self.root_skew = nn.Parameter(torch.zeros(4, D_STATE, D_STATE))

        self.w_gate = nn.Linear(gate_in_dim, self.k_stages, bias=True)
        self.w_erase = nn.Linear(gate_in_dim, self.k_stages, bias=True)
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
            nn.init.normal_(self.anchor_bank, mean=0.0, std=0.2)
            self.w_erase.bias.fill_(-1.5)
            if self.use_householder:
                nn.init.normal_(self.householder_u, mean=0.0, std=0.5)
                self.w_tau_u.bias.fill_(-0.5)
            else:
                nn.init.normal_(self.root_skew, mean=0.0, std=0.25)

    def encode_dual(self, stream_tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h_clause = _encode_clauses(self.emb, self.trunk, stream_tokens)
        hs = h_clause + self.state_ff2(F.gelu(self.state_ff1(self.state_ln(h_clause))))
        ha = h_clause + self.act_ff2(F.gelu(self.act_ff1(self.act_ln(h_clause))))
        return self.ln_state(self.w_state(hs)), self.ln_act(self.w_act(ha))

    def _gate_input(self, u_step: torch.Tensor, v_step: torch.Tensor | None) -> torch.Tensor:
        if not self.use_z_cond:
            return u_step
        assert v_step is not None, "z_cond trunk requires current state v_step"
        z_cond = torch.tanh(self.w_cond(v_step))
        return torch.cat([u_step, z_cond], dim=-1)

    def static_features(self, u_seq: torch.Tensor) -> dict[str, torch.Tensor]:
        """Precompute action-only features (a0, p_anc, u_hh/gens) across full stream."""
        base_ops = cayley_so(self.base_skew)
        bw = torch.softmax(self.w_base(u_seq), dim=-1)
        a0 = torch.einsum("...r,rij->...ij", bw, base_ops)
        aw = torch.softmax(self.w_anchor(u_seq), dim=-1)
        p_anc = torch.einsum("...r,rkd->...kd", aw, self.anchor_bank)
        g_torus = _build_torus_generators(self.torus_theta)
        out: dict[str, torch.Tensor] = {"a0": a0, "p_anc": p_anc, "g_torus": g_torus}
        if self.use_householder:
            out["u_hh"] = F.normalize(self.householder_u, p=2, dim=-1, eps=1e-6)
        else:
            g_roots = self.root_skew - self.root_skew.transpose(-1, -2)
            out["gens"] = torch.cat([g_torus, g_roots], dim=0)
        return out

    def dynamic_gates(self, u_step: torch.Tensor, v_step: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        g_in = self._gate_input(u_step, v_step)
        out = {
            "alpha": torch.sigmoid(self.w_gate(g_in)),
            "erase_g": torch.sigmoid(self.w_erase(g_in)),
        }
        if self.use_householder:
            out["tau_bias"] = self.w_tau_u(g_in)
        return out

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

    def apply_monoid_and_jacobian(
        self,
        v0: torch.Tensor,
        alpha: torch.Tensor,
        erase_g: torch.Tensor,
        p_anc: torch.Tensor,
        m: torch.Tensor,
        static: dict[str, torch.Tensor],
        tau_bias: torch.Tensor | None = None,
        compute_jac: bool = True,
        return_gates: bool = False,
    ) -> tuple[torch.Tensor, ...]:
        """Apply K=8 affine-monoid operators and compute exact analytical Jacobian wrt m."""
        orig = v0.shape[:-1]
        v_f = v0.reshape(-1, D_STATE)
        al_f = alpha.reshape(-1, self.k_stages)
        eg_f = erase_g.reshape(-1, self.k_stages)
        pa_f = p_anc.reshape(-1, self.k_stages, D_STATE)
        if m.shape[:-1] == orig:
            m_f = m.reshape(-1, self.k_stages)
        else:
            m_f = m.unsqueeze(1).expand(*orig, self.k_stages).reshape(-1, self.k_stages)
        n = v_f.shape[0]

        g_torus = static["g_torus"]
        theta_t = al_f[:, :4] * m_f[:, :4]
        r_torus = self._torus_rot_mats(theta_t)  # [N, 4, 32, 32]

        th_m = torch.tanh(m_f)
        rho_all = eg_f * (th_m * th_m)
        drho_dm = eg_f * (2.0 * th_m * (1.0 - th_m * th_m))

        if self.use_householder:
            assert tau_bias is not None
            tb_f = tau_bias.reshape(-1, 4)
            tau_hh = torch.sigmoid(tb_f + al_f[:, 4:] * m_f[:, 4:])  # [N, 4] in (0, 1)
            u_hh = static["u_hh"]  # [4, 32]
            r_roots = None
        else:
            gens = static["gens"]
            theta_r = al_f[:, 4:] * m_f[:, 4:]
            skew_r = (theta_r.unsqueeze(-1).unsqueeze(-1) * gens[4:].unsqueeze(0)).reshape(n * 4, D_STATE, D_STATE)
            r_roots = _chunked_matrix_exp(skew_r).view(n, 4, D_STATE, D_STATE)
            tau_hh = None
            u_hh = None

        if not compute_jac:
            v = v_f
            for k in range(4):
                rk_v = torch.bmm(r_torus[:, k], v.unsqueeze(-1)).squeeze(-1)
                rh = rho_all[:, k : k + 1]
                v = (1.0 - rh) * rk_v + rh * pa_f[:, k]
            for j in range(4):
                k = 4 + j
                rh = rho_all[:, k : k + 1]
                if self.use_householder:
                    uk = u_hh[j]
                    proj = torch.matmul(v, uk).unsqueeze(-1)
                    rk_v = v - 2.0 * tau_hh[:, j : j + 1] * proj * uk.unsqueeze(0)
                else:
                    rk_v = torch.bmm(r_roots[:, j], v.unsqueeze(-1)).squeeze(-1)
                v = (1.0 - rh) * rk_v + rh * pa_f[:, k]
            v_out = v.reshape(*orig, D_STATE)
            jac_zero = v_f.new_zeros(*orig, D_STATE, self.k_stages)
            if return_gates:
                return v_out, jac_zero, rho_all.reshape(*orig, self.k_stages), (
                    tau_hh.reshape(*orig, 4) if tau_hh is not None else None
                )
            return v_out, jac_zero

        # Single-pass exact analytical stacked Jacobian [v, J_0, ..., J_7]
        x = v_f.unsqueeze(-1)  # [N, 32, 1]
        for k in range(4):
            rh = rho_all[:, k].view(n, 1, 1)
            drh = drho_dm[:, k].view(n, 1)
            rk_x = torch.bmm(r_torus[:, k], x)
            rk_v = rk_x[..., 0]
            grk_v = torch.matmul(rk_v, g_torus[k].transpose(-1, -2)) * al_f[:, k : k + 1]
            dv_dmk = (1.0 - rho_all[:, k : k + 1]) * grk_v + drh * (pa_f[:, k] - rk_v)
            x_upd = (1.0 - rh) * rk_x
            x_upd[..., 0] = x_upd[..., 0] + rho_all[:, k : k + 1] * pa_f[:, k]
            x = torch.cat([x_upd, dv_dmk.unsqueeze(-1)], dim=-1)

        for j in range(4):
            k = 4 + j
            rh = rho_all[:, k].view(n, 1, 1)
            drh = drho_dm[:, k].view(n, 1)
            if self.use_householder:
                uk = u_hh[j]
                tk = tau_hh[:, j]
                proj_x = torch.einsum("ndi,d->ni", x, uk)
                rk_x = x - 2.0 * tk.view(n, 1, 1) * torch.einsum("ni,d->ndi", proj_x, uk)
                rk_v = rk_x[..., 0]
                dtau_dm = tk.unsqueeze(-1) * (1.0 - tk.unsqueeze(-1)) * al_f[:, k : k + 1]
                dhv_dm = -2.0 * dtau_dm * proj_x[:, 0:1] * uk.unsqueeze(0)
                dv_dmk = (1.0 - rho_all[:, k : k + 1]) * dhv_dm + drh * (pa_f[:, k] - rk_v)
            else:
                rk_x = torch.bmm(r_roots[:, j], x)
                rk_v = rk_x[..., 0]
                grk_v = torch.matmul(rk_v, gens[k].transpose(-1, -2)) * al_f[:, k : k + 1]
                dv_dmk = (1.0 - rho_all[:, k : k + 1]) * grk_v + drh * (pa_f[:, k] - rk_v)
            x_upd = (1.0 - rh) * rk_x
            x_upd[..., 0] = x_upd[..., 0] + rho_all[:, k : k + 1] * pa_f[:, k]
            x = torch.cat([x_upd, dv_dmk.unsqueeze(-1)], dim=-1)

        v_out = x[..., 0].reshape(*orig, D_STATE)
        jac_out = x[..., 1:].reshape(*orig, D_STATE, self.k_stages)
        if return_gates:
            return v_out, jac_out, rho_all.reshape(*orig, self.k_stages), (
                tau_hh.reshape(*orig, 4) if tau_hh is not None else None
            )
        return v_out, jac_out

    def step_affine_mats(
        self,
        a0: torch.Tensor,
        alpha: torch.Tensor,
        erase_g: torch.Tensor,
        p_anc: torch.Tensor,
        m: torch.Tensor,
        static: dict[str, torch.Tensor],
        tau_bias: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Build exact affine transition pair (A, b) such that A @ v_in + b == full step output."""
        orig = a0.shape[:-2]
        n = int(np.prod(orig))
        a_mat = a0.reshape(n, D_STATE, D_STATE)
        b_vec = a_mat.new_zeros(n, D_STATE)
        al_f = alpha.reshape(n, self.k_stages)
        eg_f = erase_g.reshape(n, self.k_stages)
        pa_f = p_anc.reshape(n, self.k_stages, D_STATE)
        m_f = m.reshape(n, self.k_stages)

        th_m = torch.tanh(m_f)
        rho_all = eg_f * (th_m * th_m)
        r_torus = self._torus_rot_mats(al_f[:, :4] * m_f[:, :4])

        for k in range(4):
            rh = rho_all[:, k].view(n, 1, 1)
            a_mat = (1.0 - rh) * torch.bmm(r_torus[:, k], a_mat)
            b_vec = (1.0 - rh.squeeze(-1)) * torch.bmm(r_torus[:, k], b_vec.unsqueeze(-1)).squeeze(-1) + rho_all[:, k : k + 1] * pa_f[:, k]

        if self.use_householder:
            assert tau_bias is not None
            tau_hh = torch.sigmoid(tau_bias.reshape(n, 4) + al_f[:, 4:] * m_f[:, 4:])
            u_hh = static["u_hh"]
            for j in range(4):
                k = 4 + j
                uk = u_hh[j]
                tk = tau_hh[:, j]
                rh = rho_all[:, k].view(n, 1, 1)
                u_a = torch.einsum("d,ndm->nm", uk, a_mat)
                ha = a_mat - 2.0 * tk.view(n, 1, 1) * torch.einsum("d,nm->ndm", uk, u_a)
                u_b = torch.matmul(b_vec, uk)
                hb = b_vec - 2.0 * tk.unsqueeze(-1) * u_b.unsqueeze(-1) * uk.unsqueeze(0)
                a_mat = (1.0 - rh) * ha
                b_vec = (1.0 - rh.squeeze(-1)) * hb + rho_all[:, k : k + 1] * pa_f[:, k]
        else:
            gens = static["gens"]
            skew_r = ((al_f[:, 4:] * m_f[:, 4:]).unsqueeze(-1).unsqueeze(-1) * gens[4:].unsqueeze(0)).reshape(n * 4, D_STATE, D_STATE)
            r_roots = _chunked_matrix_exp(skew_r).view(n, 4, D_STATE, D_STATE)
            for j in range(4):
                k = 4 + j
                rh = rho_all[:, k].view(n, 1, 1)
                a_mat = (1.0 - rh) * torch.bmm(r_roots[:, j], a_mat)
                b_vec = (1.0 - rh.squeeze(-1)) * torch.bmm(r_roots[:, j], b_vec.unsqueeze(-1)).squeeze(-1) + rho_all[:, k : k + 1] * pa_f[:, k]

        return a_mat.reshape(*orig, D_STATE, D_STATE), b_vec.reshape(*orig, D_STATE)

    def forward_kv_head(self, v_hat: torch.Tensor, reset_mask: torch.Tensor, logits_op: torch.Tensor) -> torch.Tensor:
        kv_h = self.kv_in(v_hat)
        for blk in self.kv_blocks:
            kv_h = blk(kv_h, reset_mask)
        mix = torch.sigmoid(self.kv_mix(v_hat))
        return logits_op + mix * self.kv_out(kv_h)


class HouseholderAffineMonoidModel(_BaseMonoidTrunk113):
    """T5a: O(d) Generalized Householder Reflection-Projection Monoid (ZERO matrix_exp)."""

    def __init__(self, vocab_size: int, k_stages: int = 8, ff_trunk: int = 162, ff_head: int = 64, ff_kv: int = 64, n_train_entities: int = 64) -> None:
        super().__init__(vocab_size, k_stages, ff_trunk, ff_head, ff_kv, n_train_entities, use_householder=True, use_z_cond=False)


class BranchingScanCartanMonoidModel(_BaseMonoidTrunk113):
    """T5b: State-branching z_cond + 2-step associative monoid loss + O(log L) scan over T4 Cartan roots."""

    def __init__(self, vocab_size: int, k_stages: int = 8, ff_trunk: int = 131, ff_head: int = 64, ff_kv: int = 64, n_train_entities: int = 64) -> None:
        super().__init__(vocab_size, k_stages, ff_trunk, ff_head, ff_kv, n_train_entities, use_householder=False, use_z_cond=True)


class BranchingScanHouseholderModel(_BaseMonoidTrunk113):
    """T5c: Full O(d) Branching Householder Affine-Monoid + z_cond + 2-step assoc + O(log L) scan (ZERO matrix_exp)."""

    def __init__(self, vocab_size: int, k_stages: int = 8, ff_trunk: int = 160, ff_head: int = 64, ff_kv: int = 64, n_train_entities: int = 64) -> None:
        super().__init__(vocab_size, k_stages, ff_trunk, ff_head, ff_kv, n_train_entities, use_householder=True, use_z_cond=True)


def train_trunk_1_13(
    model: _BaseMonoidTrunk113,
    label: str,
    suite: dict[str, dict[str, Any]],
    seed: int,
    seed_offset: int,
    gates: dict[str, Any],
) -> dict[str, float]:
    """Train T5a/T5b/T5c jointly on S1..S4 with 2-step associative composition & O(log L) scan for T5b/T5c."""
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
    model.train()
    for ep in range(epochs):
        ep_loss, nb = 0.0, 0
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
                static = model.static_features(u_seq)

                if sk == "S4":
                    v_hats = []
                    al_list = []
                    v_prev = v_seq[:, 0]
                    for t in range(t_cur):
                        v_in = torch.where((hob[:, t] | rmb[:, t]).unsqueeze(-1), v_seq[:, t], v_prev)
                        dg = model.dynamic_gates(u_seq[:, t], v_in)
                        al_list.append(dg["alpha"])
                        v0_t = torch.bmm(static["a0"][:, t], v_in.unsqueeze(-1)).squeeze(-1)
                        vh_t, _ = model.apply_monoid_and_jacobian(
                            v0_t, dg["alpha"], dg["erase_g"], static["p_anc"][:, t], m_seq[:, t], static,
                            tau_bias=dg.get("tau_bias"), compute_jac=False,
                        )
                        v_hats.append(vh_t)
                        v_prev = vh_t
                    v_hat = torch.stack(v_hats, dim=1)
                    al_seq = torch.stack(al_list, dim=1)
                    assoc_loss = v_hat.new_zeros(())
                else:
                    dg = model.dynamic_gates(u_seq, v_seq)
                    al_seq = dg["alpha"]
                    if model.use_z_cond:
                        # Compute step affine pairs (A_t, b_t), run O(log L) scan, AND enforce 2-step associative composition!
                        a_mats, b_vecs = model.step_affine_mats(
                            static["a0"], dg["alpha"], dg["erase_g"], static["p_anc"], m_seq, static, tau_bias=dg.get("tau_bias")
                        )
                        anchor_mask = hob | rmb
                        anchor_mask[:, 0] = True
                        v_hat = parallel_affine_scan(a_mats, b_vecs, anchor_mask, v0=v_seq)

                        # 2-step associative composition (A_{t+1}, b_{t+1}) o (A_t, b_t) on valid 2-step transitions
                        c2 = vm[:, 2:] & (~rmb[:, 1:-1]) & (~rmb[:, 2:]) & hob[:, 2:]
                        if c2.any():
                            a1, b1 = a_mats[:, :-2], b_vecs[:, :-2]
                            a2, b2 = a_mats[:, 1:-1], b_vecs[:, 1:-1]
                            a_21 = torch.matmul(a2, a1)
                            b_21 = torch.matmul(a2, b1.unsqueeze(-1)).squeeze(-1) + b2
                            v_2step = torch.matmul(a_21, v_seq[:, :-2].unsqueeze(-1)).squeeze(-1) + b_21
                            assoc_loss = 0.25 * F.mse_loss(v_2step[c2], v_seq[:, 2:].detach()[c2])
                        else:
                            assoc_loss = v_hat.new_zeros(())
                    else:
                        v0_all = torch.einsum("btij,btj->bti", static["a0"], v_seq)
                        v_hat, _ = model.apply_monoid_and_jacobian(
                            v0_all, dg["alpha"], dg["erase_g"], static["p_anc"], m_seq, static,
                            tau_bias=dg.get("tau_bias"), compute_jac=False,
                        )
                        assoc_loss = v_hat.new_zeros(())

                lg_op = model.readout(v_hat)
                lg_full = model.forward_kv_head(v_hat, rmb, lg_op)
                ce_pred = F.cross_entropy(lg_full[em], yb[em])
                ce_op = F.cross_entropy(lg_op[em], yb[em])

                cont_obs = vm[:, 1:] & (~rmb[:, 1:]) & hob[:, 1:]
                sc_mse = F.mse_loss(v_hat[:, :-1][cont_obs], v_seq[:, 1:].detach()[cont_obs]) if cont_obs.any() else v_hat.new_zeros(())
                gate_l1 = 0.015 * al_seq[vm].mean()
                reg_m = 0.001 * (m_seq[vm] ** 2).mean()

                loss = 0.7 * ce_pred + 0.3 * ce_op + 0.4 * sc_mse + 0.8 * ce_obs + 0.4 * ce_act + 0.05 * (adv_s + adv_a) + gate_l1 + reg_m + assoc_loss
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                ep_loss += float(loss.item())
                nb += 1
        sched.step()
        if ep == 0:
            loss_first = ep_loss / max(nb, 1)
        loss_last = ep_loss / max(nb, 1)
    return {"loss_first": loss_first, "loss_last": loss_last, "wall_clock_s": float(time.perf_counter() - t0)}
