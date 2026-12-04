"""Stage 1.12:2 Core Motion Trunks (T0..T4): Cartan-Lie, Low-Rank Damper, & Napkin Affine-Monoid + 4-Octant O(1) Filter."""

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
    IMM111BaselineModel,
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


def _chunked_matrix_exp(mats: torch.Tensor, chunk: int = 2048) -> torch.Tensor:
    if mats.shape[0] <= chunk:
        return torch.matrix_exp(mats)
    return torch.cat([torch.matrix_exp(mats[i : i + chunk]) for i in range(0, mats.shape[0], chunk)], dim=0)


def _build_torus_generators(torus_theta: torch.Tensor) -> torch.Tensor:
    """Construct 4 mutually commuting SO(2)-plane skew-symmetric generators [4, 32, 32]."""
    # torus_theta: [4, 16] -> partitioned across 4 disjoint 8-dim (4-plane) Cartan subalgebras so [G_i, G_j] == 0!
    g = torch.zeros(4, D_STATE, D_STATE, device=torus_theta.device, dtype=torus_theta.dtype)
    for k in range(4):
        for p in range(4):
            idx = 2 * (4 * k + p)
            w = torus_theta[k, 4 * k + p]
            g[k, idx, idx + 1] = -w
            g[k, idx + 1, idx] = w
    return g


class CartanLieTrunkModel(nn.Module):
    """T2/T3: Cartan-Lie exp(Omega_0(u_t) + sum_{k=1}^8 alpha_k(u_t) mu_{e,k} G_k) with 4 torus + 4 skew roots."""

    def __init__(
        self,
        vocab_size: int,
        k_stages: int = 8,
        ff_trunk: int = 157,
        ff_head: int = 64,
        ff_kv: int = 64,
        n_train_entities: int = 64,
        mu_init_val: float = 0.0,
        use_damper: bool = False,
    ) -> None:
        super().__init__()
        self.k_stages = int(k_stages)
        self.mu_init_val = float(mu_init_val)
        self.use_damper = bool(use_damper)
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
        self.readout = nn.Linear(D_STATE, N_STATES, bias=True)

        if self.use_damper:
            self.damper_vecs = nn.Parameter(torch.zeros(4, D_STATE))
            self.w_damp_u = nn.Linear(D_STATE, 4, bias=True)
            self.w_damp_m = nn.Linear(self.k_stages, 4, bias=False)

        self.kv_in = nn.Linear(D_STATE, D_KV, bias=False)
        self.kv_mix = nn.Linear(D_STATE, 1, bias=True)
        self.kv_blocks = nn.ModuleList([HybridKVBlock(D_KV, M_KV, ff_kv), HybridKVBlock(D_KV, M_KV, ff_kv)])
        self.kv_out = nn.Linear(D_KV, N_STATES, bias=True)

        self.train_entity_bank = nn.Embedding(int(n_train_entities), self.k_stages)
        _init_weights(self)
        with torch.no_grad():
            nn.init.normal_(self.torus_theta, mean=0.0, std=0.6)
            nn.init.normal_(self.root_skew, mean=0.0, std=0.25)
            if self.use_damper:
                nn.init.normal_(self.damper_vecs, mean=0.0, std=0.25)

    def encode_dual(self, stream_tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h_clause = _encode_clauses(self.emb, self.trunk, stream_tokens)
        hs = h_clause + self.state_ff2(F.gelu(self.state_ff1(self.state_ln(h_clause))))
        ha = h_clause + self.act_ff2(F.gelu(self.act_ff1(self.act_ln(h_clause))))
        return self.ln_state(self.w_state(hs)), self.ln_act(self.w_act(ha))

    def generators(self) -> torch.Tensor:
        g_torus = _build_torus_generators(self.torus_theta)  # [4, 32, 32]
        g_roots = self.root_skew - self.root_skew.transpose(-1, -2)  # [4, 32, 32]
        return torch.cat([g_torus, g_roots], dim=0)  # [8, 32, 32]

    def base_and_gates(self, u_seq: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        skew_ops = self.base_skew - self.base_skew.transpose(-1, -2)  # [10, 32, 32]
        bw = torch.softmax(self.w_base(u_seq), dim=-1)  # [..., 10]
        omega0 = torch.einsum("...r,rij->...ij", bw, skew_ops)  # [..., 32, 32]
        alpha = torch.sigmoid(self.w_gate(u_seq))  # [..., 8]
        return omega0, alpha, self.generators()

    def apply_lie_and_jacobian(
        self,
        v_in: torch.Tensor,
        omega0: torch.Tensor,
        alpha: torch.Tensor,
        m: torch.Tensor,
        gens: torch.Tensor,
        u_step: torch.Tensor | None = None,
        eps: float = 1e-3,
        compute_jac: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply exp(Omega_0 + sum alpha_k m_k G_k - damper) @ v_in and compute batched Jacobian [..., 32, 8]."""
        orig_shape = v_in.shape[:-1]
        v_f = v_in.reshape(-1, D_STATE)
        om0_f = omega0.reshape(-1, D_STATE, D_STATE)
        al_f = alpha.reshape(-1, self.k_stages)
        if m.shape[:-1] == orig_shape:
            m_f = m.reshape(-1, self.k_stages)
        else:
            m_f = m.unsqueeze(1).expand(*orig_shape, self.k_stages).reshape(-1, self.k_stages)
        n = v_f.shape[0]

        eff_m = al_f * m_f  # [N, 8]
        omega = om0_f + torch.einsum("nk,kij->nij", eff_m, gens)  # [N, 32, 32]
        if self.use_damper and u_step is not None:
            u_f = u_step.reshape(-1, D_STATE)
            beta = F.softplus(self.w_damp_u(u_f) + self.w_damp_m(m_f) - 1.5)  # [N, 4]
            dn = F.normalize(self.damper_vecs, p=2, dim=-1, eps=1e-6)  # [4, 32]
            damp_mat = torch.einsum("nr,ri,rj->nij", beta, dn, dn)
            omega = omega - damp_mat

        if not compute_jac:
            exp_om = _chunked_matrix_exp(omega)
            v_hat = torch.bmm(exp_om, v_f.unsqueeze(-1)).squeeze(-1)
            return v_hat.reshape(*orig_shape, D_STATE), v_f.new_zeros(*orig_shape, D_STATE, self.k_stages)

        # Batch [Omega, Omega + eps*alpha_k*G_k] into chunked matrix_exp for exact directional Jacobian!
        pert = eps * al_f.unsqueeze(-1).unsqueeze(-1) * gens.unsqueeze(0)  # [N, 8, 32, 32]
        om_stack = torch.cat([omega.unsqueeze(1), omega.unsqueeze(1) + pert], dim=1)  # [N, 9, 32, 32]
        exp_stack = _chunked_matrix_exp(om_stack.reshape(n * (1 + self.k_stages), D_STATE, D_STATE)).view(n, 1 + self.k_stages, D_STATE, D_STATE)

        v_exp = torch.einsum("nsij,nj->nsi", exp_stack, v_f)  # [N, 9, 32]
        v_hat = v_exp[:, 0, :]
        jac = (v_exp[:, 1:, :] - v_hat.unsqueeze(1)).transpose(-1, -2) / float(eps)  # [N, 32, 8]
        return v_hat.reshape(*orig_shape, D_STATE), jac.reshape(*orig_shape, D_STATE, self.k_stages)

    def forward_kv_head(self, v_hat: torch.Tensor, reset_mask: torch.Tensor, logits_op: torch.Tensor) -> torch.Tensor:
        kv_h = self.kv_in(v_hat)
        for blk in self.kv_blocks:
            kv_h = blk(kv_h, reset_mask)
        mix = torch.sigmoid(self.kv_mix(v_hat))
        return logits_op + mix * self.kv_out(kv_h)


class AffineMonoidNapkinModel(nn.Module):
    """T4 (Napkin #2): Action-gated contractive affine-monoid operators S_k(u_t, m_k)(v) = (1 - rho_k) R_k v + rho_k p_k."""

    def __init__(
        self,
        vocab_size: int,
        k_stages: int = 8,
        ff_trunk: int = 132,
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
        self.torus_theta = nn.Parameter(torch.zeros(4, 16))
        self.root_skew = nn.Parameter(torch.zeros(4, D_STATE, D_STATE))
        self.w_gate = nn.Linear(D_STATE, self.k_stages, bias=True)
        self.w_erase = nn.Linear(D_STATE, self.k_stages, bias=True)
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
            self.w_erase.bias.fill_(-1.5)

    def encode_dual(self, stream_tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h_clause = _encode_clauses(self.emb, self.trunk, stream_tokens)
        hs = h_clause + self.state_ff2(F.gelu(self.state_ff1(self.state_ln(h_clause))))
        ha = h_clause + self.act_ff2(F.gelu(self.act_ff1(self.act_ln(h_clause))))
        return self.ln_state(self.w_state(hs)), self.ln_act(self.w_act(ha))

    def step_features(self, u_seq: torch.Tensor) -> dict[str, torch.Tensor]:
        base_ops = cayley_so(self.base_skew)  # [10, 32, 32]
        bw = torch.softmax(self.w_base(u_seq), dim=-1)
        a0 = torch.einsum("...r,rij->...ij", bw, base_ops)
        alpha = torch.sigmoid(self.w_gate(u_seq))  # [..., 8]
        erase_g = torch.sigmoid(self.w_erase(u_seq))  # [..., 8]
        aw = torch.softmax(self.w_anchor(u_seq), dim=-1)  # [..., 10]
        p_anc = torch.einsum("...r,rkd->...kd", aw, self.anchor_bank)  # [..., 8, 32]
        gens = torch.cat([_build_torus_generators(self.torus_theta), self.root_skew - self.root_skew.transpose(-1, -2)], dim=0)
        return {"a0": a0, "alpha": alpha, "erase_g": erase_g, "p_anc": p_anc, "gens": gens}

    def _torus_rot_mats(self, theta_torus: torch.Tensor) -> torch.Tensor:
        """Exact closed-form exp(theta_k * G_k) for the 4 commuting 2x2 torus planes [N, 4, 32, 32] (ZERO matrix_exp!)."""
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
        gens: torch.Tensor,
        eps: float = 1e-3,
        compute_jac: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply sequential contractive affine-monoid operators S_k(u_t, m_k) and exact analytical Jacobian wrt m."""
        del eps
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

        theta = al_f * m_f  # [N, 8]
        r_torus = self._torus_rot_mats(theta[:, :4])  # [N, 4, 32, 32] closed-form!
        skew_roots = (theta[:, 4:].unsqueeze(-1).unsqueeze(-1) * gens[4:].unsqueeze(0)).reshape(n * 4, D_STATE, D_STATE)
        r_roots = _chunked_matrix_exp(skew_roots).view(n, 4, D_STATE, D_STATE)
        r_all = torch.cat([r_torus, r_roots], dim=1)  # [N, 8, 32, 32]

        th_m = torch.tanh(m_f)
        rho_all = eg_f * (th_m * th_m)  # [N, 8]
        drho_dm = eg_f * (2.0 * th_m * (1.0 - th_m * th_m))  # [N, 8]

        if not compute_jac:
            v = v_f
            for k in range(self.k_stages):
                rk_v = torch.bmm(r_all[:, k], v.unsqueeze(-1)).squeeze(-1)
                rh = rho_all[:, k : k + 1]
                v = (1.0 - rh) * rk_v + rh * pa_f[:, k]
            return v.reshape(*orig, D_STATE), v_f.new_zeros(*orig, D_STATE, self.k_stages)

        # Single-pass exact analytical stacked Jacobian [v, J_0, ..., J_{k-1}]
        x = v_f.unsqueeze(-1)  # [N, 32, 1]
        for k in range(self.k_stages):
            rh = rho_all[:, k].view(n, 1, 1)
            drh = drho_dm[:, k].view(n, 1)
            rk_x = torch.bmm(r_all[:, k], x)  # [N, 32, k+1]
            rk_v = rk_x[..., 0]
            # d/dm_k [ (1-rho_k) R_k v + rho_k p_k ] = (1-rho_k) * alpha_k * G_k * R_k v + drho_k/dm_k * (p_k - R_k v)
            grk_v = torch.matmul(rk_v, gens[k].transpose(-1, -2)) * al_f[:, k : k + 1]
            dv_dmk = (1.0 - rho_all[:, k : k + 1]) * grk_v + drh * (pa_f[:, k] - rk_v)
            x_upd = (1.0 - rh) * rk_x
            x_upd[..., 0] = x_upd[..., 0] + rho_all[:, k : k + 1] * pa_f[:, k]
            x = torch.cat([x_upd, dv_dmk.unsqueeze(-1)], dim=-1)

        return x[..., 0].reshape(*orig, D_STATE), x[..., 1:].reshape(*orig, D_STATE, self.k_stages)

    def forward_kv_head(self, v_hat: torch.Tensor, reset_mask: torch.Tensor, logits_op: torch.Tensor) -> torch.Tensor:
        kv_h = self.kv_in(v_hat)
        for blk in self.kv_blocks:
            kv_h = blk(kv_h, reset_mask)
        mix = torch.sigmoid(self.kv_mix(v_hat))
        return logits_op + mix * self.kv_out(kv_h)


def _train_new_trunk_112(
    model: CartanLieTrunkModel | AffineMonoidNapkinModel,
    label: str,
    suite: dict[str, dict[str, Any]],
    seed: int,
    seed_offset: int,
    gates: dict[str, Any],
    mu_init_val: float = 0.0,
) -> dict[str, float]:
    """Train T2/T3/T3b/T4 jointly on 1.11:1 stress worlds with O(1) IEKF-3 bootstrapping."""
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

                m_seq = model.train_entity_bank(eb) + float(mu_init_val)

                if isinstance(model, CartanLieTrunkModel):
                    om0, al_seq, gens = model.base_and_gates(u_seq)
                    if sk == "S4":
                        v_hats = []
                        v_prev = v_seq[:, 0]
                        for t in range(t_cur):
                            v_in = torch.where((hob[:, t] | rmb[:, t]).unsqueeze(-1), v_seq[:, t], v_prev)
                            vh_t, _ = model.apply_lie_and_jacobian(v_in, om0[:, t], al_seq[:, t], m_seq[:, t], gens, u_step=u_seq[:, t], compute_jac=False)
                            v_hats.append(vh_t)
                            v_prev = vh_t
                        v_hat = torch.stack(v_hats, dim=1)
                    else:
                        v_hat, _ = model.apply_lie_and_jacobian(v_seq, om0, al_seq, m_seq, gens, u_step=u_seq, compute_jac=False)
                else:
                    sf = model.step_features(u_seq)
                    al_seq = sf["alpha"]
                    if sk == "S4":
                        v_hats = []
                        v_prev = v_seq[:, 0]
                        for t in range(t_cur):
                            v_in = torch.where((hob[:, t] | rmb[:, t]).unsqueeze(-1), v_seq[:, t], v_prev)
                            v0_t = torch.bmm(sf["a0"][:, t], v_in.unsqueeze(-1)).squeeze(-1)
                            vh_t, _ = model.apply_monoid_and_jacobian(
                                v0_t, sf["alpha"][:, t], sf["erase_g"][:, t], sf["p_anc"][:, t], m_seq[:, t], sf["gens"], compute_jac=False
                            )
                            v_hats.append(vh_t)
                            v_prev = vh_t
                        v_hat = torch.stack(v_hats, dim=1)
                    else:
                        v0_all = torch.einsum("btij,btj->bti", sf["a0"], v_seq)
                        v_hat, _ = model.apply_monoid_and_jacobian(
                            v0_all, sf["alpha"], sf["erase_g"], sf["p_anc"], m_seq, sf["gens"], compute_jac=False
                        )

                lg_op = model.readout(v_hat)
                lg_full = model.forward_kv_head(v_hat, rmb, lg_op)
                ce_pred = F.cross_entropy(lg_full[em], yb[em])
                ce_op = F.cross_entropy(lg_op[em], yb[em])

                cont_obs = vm[:, 1:] & (~rmb[:, 1:]) & hob[:, 1:]
                sc_mse = F.mse_loss(v_hat[:, :-1][cont_obs], v_seq[:, 1:].detach()[cont_obs]) if cont_obs.any() else v_hat.new_zeros(())
                gate_l1 = 0.015 * al_seq[vm].mean()
                reg_m = 0.001 * ((m_seq[vm] - float(mu_init_val)) ** 2).mean()

                loss = 0.7 * ce_pred + 0.3 * ce_op + 0.4 * sc_mse + 0.8 * ce_obs + 0.4 * ce_act + 0.05 * (adv_s + adv_a) + gate_l1 + reg_m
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


def measure_involution_and_torus_probes(
    model: Any,
    s2_test_in: dict[str, Any],
    s2_split: Any,
) -> dict[str, float]:
    """Measure involution_step1_grad_norm on +4 mod 8 (Abelian law==0, a in {0,1}) & torus_vs_root_alpha_frac."""
    model.eval()
    ab_idx = np.where(s2_split.meta["law_gt"] == 0)[0][:16]
    if len(ab_idx) == 0:
        return {"involution_step1_grad_norm": 0.0, "torus_vs_root_alpha_frac": 0.5}
    x_sub = s2_test_in["stream_tokens"][torch.tensor(ab_idx, device=s2_test_in["stream_tokens"].device)]
    with torch.no_grad():
        v_seq, u_seq = model.encode_dual(x_sub)
    m_probe = torch.zeros(len(ab_idx), model.k_stages, device=x_sub.device, requires_grad=True)
    if isinstance(model, IMM111BaselineModel):
        a0, al, q_st = model.base_and_stages(u_seq)
        v0 = torch.bmm(a0[:, 0], v_seq[:, 0].unsqueeze(-1)).squeeze(-1)
        vh, jac = model.apply_stages_and_jacobian(v0, al[:, 0], m_probe, q_st)
        torus_frac = 1.0
    elif isinstance(model, CartanLieTrunkModel):
        om0, al, gens = model.base_and_gates(u_seq)
        vh, jac = model.apply_lie_and_jacobian(v_seq[:, 0], om0[:, 0], al[:, 0], m_probe, gens, u_step=u_seq[:, 0])
        torus_frac = float(al[..., :4].mean().item() / max(al.mean().item(), 1e-8)) * 0.5
    else:
        sf = model.step_features(u_seq)
        v0 = torch.bmm(sf["a0"][:, 0], v_seq[:, 0].unsqueeze(-1)).squeeze(-1)
        vh, jac = model.apply_monoid_and_jacobian(v0, sf["alpha"][:, 0], sf["erase_g"][:, 0], sf["p_anc"][:, 0], m_probe, sf["gens"])
        al = sf["alpha"]
        torus_frac = float(al[..., :4].mean().item() / max(al.mean().item(), 1e-8)) * 0.5

    gnorm = float(torch.linalg.vector_norm(jac, dim=(-2, -1)).mean().item())
    return {"involution_step1_grad_norm": gnorm, "torus_vs_root_alpha_frac": torus_frac}
