"""Stage 1.17 Zero-Scaffold Trunks (H0..H5): Full-Rank R^32 E_obs, Unmasked Midpoint X-Attn, Vector Riccati, & Open-Loop Rollout."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from imm_v1_11_1_stress.managers import parse_surface_stream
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
from imm_v1_11_1_stress.worlds_stress import TOK_OBS, VOCAB_SIZE, prepare_stress_inputs
from imm_v1_12_tournament.trunks_1_12 import (
    AffineMonoidNapkinModel,
    _build_torus_generators,
    _chunked_matrix_exp,
)

ARMS_1_17: tuple[str, ...] = ("H0", "H1", "H2", "H3", "H4", "H5")


def enforce_strict_fp32() -> None:
    """Enforce strict IEEE FP32 across CUDA matmul and cuDNN convolutions."""
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


enforce_strict_fp32()


def arm_flags(arm_name: str) -> dict[str, bool]:
    """Return structural & algorithmic capability flags for arm H0..H5."""
    table = {
        "H0": {
            "use_u1_sinks": False,
            "use_mid_xattn": False,
            "use_vec_riccati": False,
            "use_multistep_rollout": False,
            "use_congruent_ci": False,
        },
        "H1": {
            "use_u1_sinks": False,
            "use_mid_xattn": False,
            "use_vec_riccati": False,
            "use_multistep_rollout": False,
            "use_congruent_ci": True,
        },
        "H2": {
            "use_u1_sinks": True,
            "use_mid_xattn": True,
            "use_vec_riccati": False,
            "use_multistep_rollout": False,
            "use_congruent_ci": True,
        },
        "H3": {
            "use_u1_sinks": True,
            "use_mid_xattn": True,
            "use_vec_riccati": True,
            "use_multistep_rollout": False,
            "use_congruent_ci": True,
        },
        "H4": {
            "use_u1_sinks": False,
            "use_mid_xattn": False,
            "use_vec_riccati": False,
            "use_multistep_rollout": True,
            "use_congruent_ci": True,
        },
        "H5": {
            "use_u1_sinks": True,
            "use_mid_xattn": True,
            "use_vec_riccati": True,
            "use_multistep_rollout": True,
            "use_congruent_ci": True,
        },
    }
    if arm_name not in table:
        raise ValueError(f"Unknown 1.17 arm: {arm_name}")
    return dict(table[arm_name])


def load_h0_model(
    ckpt_path: Any = None,
    dev: torch.device | None = None,
    gates: dict[str, Any] | None = None,
    seed: int | None = None,
    repeat: bool = False,
) -> AffineMonoidNapkinModel:
    """Load locked T4 (H0/H1) checkpoint from v1.12 without retraining (requires_grad=False)."""
    enforce_strict_fp32()
    if dev is None:
        dev = get_device()
    if ckpt_path is None:
        assert gates is not None and seed is not None, "Need ckpt_path or (gates, seed)"
        cname = f"seed_{int(seed)}_repeat.pt" if repeat else f"seed_{int(seed)}.pt"
        ckpt_path = Path(gates["v112_ckpt_dir"]) / cname
    ck = torch.load(ckpt_path, map_location=dev, weights_only=True)
    model = AffineMonoidNapkinModel(VOCAB_SIZE, k_stages=8, ff_trunk=132).to(dev)
    model.load_state_dict(ck["T4"])
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()
    return model


load_g0_model = load_h0_model


def get_readout_basis(model: Any) -> torch.Tensor:
    """Return detached [8, 32] readout basis rows for any H0..H5 model."""
    return model.readout.weight.detach()


def get_readout_jacobian_weight(model: Any) -> torch.Tensor:
    """Return effective linear weight d(readout_logits)/dv [8, 32] for MacKay variance."""
    return model.readout.weight.detach()


def model_readout_logits(model: Any, v: torch.Tensor) -> torch.Tensor:
    """Unified readout logits for H0..H5."""
    return model.readout(v)


class ZeroScaffoldTrunkModel(nn.Module):
    """Unified H2..H5 affine-monoid trunk with full-rank R^32 E_obs, U1 sinks, unmasked x-attn, & vector Riccati Q."""

    def __init__(
        self,
        vocab_size: int,
        k_stages: int = 8,
        ff_trunk: int = 116,
        ff_head: int = 64,
        ff_kv: int = 64,
        n_train_entities: int = 64,
        use_u1_sinks: bool = False,
        use_mid_xattn: bool = False,
        use_vec_riccati: bool = False,
        use_multistep_rollout: bool = False,
    ) -> None:
        super().__init__()
        self.k_stages = int(k_stages)
        self.use_u1_sinks = bool(use_u1_sinks)
        self.use_mid_xattn = bool(use_mid_xattn)
        self.use_vec_riccati = bool(use_vec_riccati)
        self.use_multistep_rollout = bool(use_multistep_rollout)

        self.emb = nn.Embedding(int(vocab_size), D_MODEL, padding_idx=PAD)
        self.trunk = ShiftInvTrunk(ff_dim=ff_trunk)

        self.state_ln = nn.LayerNorm(D_MODEL)
        self.state_ff1 = nn.Linear(D_MODEL, int(ff_head), bias=False)
        self.state_ff2 = nn.Linear(int(ff_head), D_MODEL, bias=False)
        self.w_state = nn.Linear(D_MODEL, D_STATE, bias=False)
        self.ln_state = nn.LayerNorm(D_STATE)
        self.readout = nn.Linear(D_STATE, N_STATES, bias=True)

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

        if self.use_u1_sinks:
            self.C_m = nn.Parameter(torch.zeros(4, self.k_stages))
            self.P_km = nn.Parameter(torch.zeros(4, self.k_stages, D_STATE))
            self.w_cluster = nn.Linear(D_STATE, 4, bias=True)

        if self.use_mid_xattn:
            self.w_xattn_q = nn.Linear(D_STATE, 16, bias=False)
            self.w_xattn_k = nn.Linear(self.k_stages, 16, bias=False)
            self.w_xattn_v = nn.Linear(self.k_stages, D_STATE, bias=False)
            self.gamma_attn = nn.Parameter(torch.tensor(0.10))

        if self.use_vec_riccati:
            self.theta_q = nn.Parameter(torch.full((self.k_stages,), -3.0))

        self.kv_in = nn.Linear(D_STATE, D_KV, bias=False)
        self.kv_mix = nn.Linear(D_STATE, 1, bias=True)
        self.kv_blocks = nn.ModuleList([HybridKVBlock(D_KV, M_KV, ff_kv), HybridKVBlock(D_KV, M_KV, ff_kv)])
        self.kv_out = nn.Linear(D_KV, N_STATES, bias=True)

        self.train_entity_bank = nn.Embedding(int(n_train_entities), self.k_stages)
        k_idx = torch.arange(4, dtype=torch.long).unsqueeze(1).expand(4, 4)
        p_idx = torch.arange(4, dtype=torch.long).unsqueeze(0).expand(4, 4)
        self.register_buffer("_torus_col_idx", 4 * k_idx + p_idx, persistent=False)
        self.register_buffer("_torus_ev_idx", 2 * (4 * k_idx + p_idx), persistent=False)
        self.register_buffer("_torus_k_grid", k_idx, persistent=False)
        self.register_buffer("_eye32", torch.eye(D_STATE), persistent=False)
        _init_weights(self)
        with torch.no_grad():
            nn.init.normal_(self.torus_theta, mean=0.0, std=0.6)
            nn.init.normal_(self.root_skew, mean=0.0, std=0.25)
            nn.init.normal_(self.anchor_bank, mean=0.0, std=0.2)
            self.w_erase.bias.fill_(-1.5)
            if self.use_u1_sinks:
                nn.init.normal_(self.P_km, mean=0.0, std=0.2)
                self.C_m.fill_(-0.5)
            if self.use_mid_xattn:
                self.gamma_attn.fill_(0.10)
            if self.use_vec_riccati:
                self.theta_q.fill_(-3.0)

    def readout_logits(self, v: torch.Tensor) -> torch.Tensor:
        return self.readout(v)

    def encode_dual(self, stream_tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h_clause = _encode_clauses(self.emb, self.trunk, stream_tokens)
        hs = h_clause + self.state_ff2(F.gelu(self.state_ff1(self.state_ln(h_clause))))
        ha = h_clause + self.act_ff2(F.gelu(self.act_ff1(self.act_ln(h_clause))))
        v_seq = self.ln_state(self.w_state(hs))
        u_seq = self.ln_act(self.w_act(ha))
        return v_seq, u_seq

    def step_features(self, u_seq: torch.Tensor) -> dict[str, torch.Tensor]:
        base_ops = cayley_so(self.base_skew)
        bw = torch.softmax(self.w_base(u_seq), dim=-1)
        a0 = torch.einsum("...r,rij->...ij", bw, base_ops)
        alpha = torch.sigmoid(self.w_gate(u_seq))
        erase_g = torch.sigmoid(self.w_erase(u_seq))
        aw = torch.softmax(self.w_anchor(u_seq), dim=-1)
        p_anc = torch.einsum("...r,rkd->...kd", aw, self.anchor_bank)
        gens = torch.cat(
            [_build_torus_generators(self.torus_theta), self.root_skew - self.root_skew.transpose(-1, -2)],
            dim=0,
        )
        out: dict[str, torch.Tensor] = {
            "a0": a0,
            "alpha": alpha,
            "erase_g": erase_g,
            "p_anc": p_anc,
            "gens": gens,
        }
        if self.use_u1_sinks:
            pi_m = torch.softmax(self.w_cluster(u_seq), dim=-1)
            out["pi_cluster"] = pi_m
            out["c_cb"] = torch.einsum("...m,mk->...k", pi_m, self.C_m)
            out["p_cb"] = torch.einsum("...m,mkd->...kd", pi_m, self.P_km)
        return out

    def _torus_rot_mats(self, theta_torus: torch.Tensor) -> torch.Tensor:
        n = theta_torus.shape[0]
        w = self.torus_theta.gather(1, self._torus_col_idx)
        ang = theta_torus.unsqueeze(-1) * w.unsqueeze(0)
        c, s = torch.cos(ang), torch.sin(ang)
        mats = (
            self._eye32.to(device=theta_torus.device, dtype=theta_torus.dtype)
            .view(1, 1, D_STATE, D_STATE)
            .expand(n, 4, D_STATE, D_STATE)
            .clone()
        )
        ev = self._torus_ev_idx
        od = ev + 1
        kg = self._torus_k_grid
        mats[:, kg, ev, ev] = c
        mats[:, kg, ev, od] = -s
        mats[:, kg, od, ev] = s
        mats[:, kg, od, od] = c
        return mats

    def _effective_p_rho(
        self,
        erase_f: torch.Tensor,
        pa_f: torch.Tensor,
        m_f: torch.Tensor,
        c_cb_f: torch.Tensor | None = None,
        p_cb_f: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        th_m = torch.tanh(m_f)
        dth_dm = 1.0 - th_m * th_m
        if self.use_u1_sinks and c_cb_f is not None and p_cb_f is not None:
            p_eff = pa_f + 0.5 * th_m.unsqueeze(-1) * p_cb_f
            dp_dm = 0.5 * dth_dm.unsqueeze(-1) * p_cb_f
            sig_cb = torch.sigmoid(c_cb_f + (p_eff * p_cb_f).sum(dim=-1) / 8.0)
            dsig_dp_dot = sig_cb * (1.0 - sig_cb) * (p_cb_f * dp_dm).sum(dim=-1) / 8.0
            gate_base = 0.25 * sig_cb + 0.75 * (th_m * th_m)
            dgate_dm = 0.25 * dsig_dp_dot + 1.5 * th_m * dth_dm
        else:
            p_eff = pa_f
            dp_dm = torch.zeros_like(pa_f)
            gate_base = th_m * th_m
            dgate_dm = 2.0 * th_m * dth_dm
        rho_eff = erase_f * gate_base
        drho_dm = erase_f * dgate_dm
        return p_eff, dp_dm, rho_eff, drho_dm

    def riccati_diffuse_vec(self, lam: torch.Tensor) -> torch.Tensor:
        """Exact SPD Cholesky Information Riccati diffusion with static vector Q = diag(softplus(theta_q)^2)."""
        lam_sym = 0.5 * (lam + lam.transpose(-1, -2))
        chol_lam = torch.linalg.cholesky(lam_sym)
        p_prev = torch.cholesky_inverse(chol_lam)
        q_vec = F.softplus(self.theta_q)
        p_pred = p_prev + torch.diag_embed(q_vec * q_vec)
        chol_p = torch.linalg.cholesky(0.5 * (p_pred + p_pred.transpose(-1, -2)))
        lam_pred = torch.cholesky_inverse(chol_p)
        return 0.5 * (lam_pred + lam_pred.transpose(-1, -2))

    def apply_mid_cross_attention(self, v_mid: torch.Tensor, mu_slots: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Plain textbook scaled dot-product attention over ALL drawer means mu_slots [N, K_cab, 8]."""
        q = self.w_xattn_q(v_mid)
        k = self.w_xattn_k(mu_slots)
        v = self.w_xattn_v(mu_slots)
        scores = torch.einsum("nd,njd->nj", q, k) / 4.0
        attn_w = torch.softmax(scores, dim=-1)
        v_mid_out = v_mid + self.gamma_attn * torch.einsum("nj,njd->nd", attn_w, v)
        return v_mid_out, attn_w

    def _xattn_with_jac(
        self,
        v_mid: torch.Tensor,
        j_mid: torch.Tensor,
        mu_slots: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Exact Jacobian-propagating midpoint cross-attention differentiating cleanly wrt v_mid."""
        v_mid_out, attn_w = self.apply_mid_cross_attention(v_mid, mu_slots)
        k_proj = self.w_xattn_k(mu_slots)
        v_proj = self.w_xattn_v(mu_slots)
        k_bar = (attn_w.unsqueeze(-1) * k_proj).sum(dim=1, keepdim=True)
        dk = k_proj - k_bar
        dq = self.w_xattn_q(j_mid.transpose(-1, -2))
        d_score = torch.einsum("nkd,njd->nkj", dq, dk) / 4.0
        d_w = d_score * attn_w.unsqueeze(1)
        d_ctx = torch.einsum("nkj,njd->ndk", d_w, v_proj)
        j_mid_out = j_mid + self.gamma_attn * d_ctx
        return v_mid_out, j_mid_out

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
        mu_slots: torch.Tensor | None = None,
    ) -> tuple[Any, ...]:
        """Sequential K=8 affine-monoid operators with optional scaffold-free midpoint x-attn at stage 4/8 (k == 3)."""
        orig = v0.shape[:-1]
        v_f = v0.reshape(-1, D_STATE)
        al_f = alpha.reshape(-1, self.k_stages)
        eg_f = erase_g.reshape(-1, self.k_stages)
        pa_f = p_anc.reshape(-1, self.k_stages, D_STATE)
        c_cb_f = c_cb.reshape(-1, self.k_stages) if (self.use_u1_sinks and c_cb is not None) else None
        p_cb_f = p_cb.reshape(-1, self.k_stages, D_STATE) if (self.use_u1_sinks and p_cb is not None) else None
        if m.shape[:-1] == orig:
            m_f = m.reshape(-1, self.k_stages)
        else:
            m_f = m.unsqueeze(1).expand(*orig, self.k_stages).reshape(-1, self.k_stages)
        n = v_f.shape[0]

        theta = al_f * m_f
        p_eff, dp_dm, rho_eff, drho_dm = self._effective_p_rho(eg_f, pa_f, m_f, c_cb_f, p_cb_f)
        mu_flat: torch.Tensor | None = None
        if self.use_mid_xattn and mu_slots is not None:
            k_cab = mu_slots.shape[-2]
            mu_flat = mu_slots.reshape(n, k_cab, self.k_stages)

        r_torus = self._torus_rot_mats(theta[:, :4])
        skew_r = (theta[:, 4:].unsqueeze(-1).unsqueeze(-1) * gens[4:].unsqueeze(0)).reshape(n * 4, D_STATE, D_STATE)
        r_roots = _chunked_matrix_exp(skew_r).view(n, 4, D_STATE, D_STATE)
        r_all = torch.cat([r_torus, r_roots], dim=1)

        c_keep = 1.0 - rho_eff
        dckeep_dm = -drho_dm

        if not compute_jac:
            v = v_f
            for k in range(self.k_stages):
                rk_v = torch.bmm(r_all[:, k], v.unsqueeze(-1)).squeeze(-1)
                v = c_keep[:, k : k + 1] * rk_v + rho_eff[:, k : k + 1] * p_eff[:, k]
                if k == 3 and mu_flat is not None:
                    v, _ = self.apply_mid_cross_attention(v, mu_flat)
            v_out = v.reshape(*orig, D_STATE)
            j_zero = v_f.new_zeros(*orig, D_STATE, self.k_stages)
            if return_rho:
                return v_out, j_zero, rho_eff.reshape(*orig, self.k_stages)
            return v_out, j_zero

        x = v_f.unsqueeze(-1)
        for k in range(self.k_stages):
            rk_x = torch.bmm(r_all[:, k], x)
            rk_v = rk_x[..., 0]
            grk_v = torch.matmul(rk_v, gens[k].transpose(-1, -2)) * al_f[:, k : k + 1]
            dv_dmk = (
                c_keep[:, k : k + 1] * grk_v
                + dckeep_dm[:, k : k + 1] * rk_v
                + drho_dm[:, k : k + 1] * p_eff[:, k]
                + rho_eff[:, k : k + 1] * dp_dm[:, k]
            )

            x_upd = c_keep[:, k].view(n, 1, 1) * rk_x
            x_upd[..., 0] = x_upd[..., 0] + rho_eff[:, k : k + 1] * p_eff[:, k]
            x = torch.cat([x_upd, dv_dmk.unsqueeze(-1)], dim=-1)

            if k == 3 and mu_flat is not None:
                v_m_out, j_m_out = self._xattn_with_jac(x[..., 0], x[..., 1:], mu_flat)
                x = torch.cat([v_m_out.unsqueeze(-1), j_m_out], dim=-1)

        v_out = x[..., 0].reshape(*orig, D_STATE)
        j_out = x[..., 1:].reshape(*orig, D_STATE, self.k_stages)
        if return_rho:
            return v_out, j_out, rho_eff.reshape(*orig, self.k_stages)
        return v_out, j_out

    def forward_kv_head(self, v_hat: torch.Tensor, reset_mask: torch.Tensor, logits_op: torch.Tensor) -> torch.Tensor:
        kv_h = self.kv_in(v_hat)
        for blk in self.kv_blocks:
            kv_h = blk(kv_h, reset_mask)
        mix = torch.sigmoid(self.kv_mix(v_hat))
        return logits_op + mix * self.kv_out(kv_h)


def build_arm_model(arm_name: str, gates: dict[str, Any], dev: torch.device | None = None) -> ZeroScaffoldTrunkModel:
    """Instantiate fresh H2..H5 arm model with exact parameter parity."""
    enforce_strict_fp32()
    if dev is None:
        dev = get_device()
    flags = arm_flags(arm_name)
    ff_trunk = int(gates["ff_trunk_by_arm"][arm_name])
    return ZeroScaffoldTrunkModel(
        VOCAB_SIZE,
        k_stages=int(gates["k_stages"]),
        ff_trunk=ff_trunk,
        ff_head=int(gates["ff_head"]),
        ff_kv=int(gates["ff_kv"]),
        use_u1_sinks=flags["use_u1_sinks"],
        use_mid_xattn=flags["use_mid_xattn"],
        use_vec_riccati=flags["use_vec_riccati"],
        use_multistep_rollout=flags["use_multistep_rollout"],
    ).to(dev)


def verify_h_jacobian_fd(model: ZeroScaffoldTrunkModel, dev: torch.device, eps: float = 1e-4) -> float:
    """Verify exact analytical Jacobian matches autograd (< 1e-4) and central FD (< 5e-3) for H2..H5."""
    enforce_strict_fp32()
    was_training = model.training
    model.eval()
    gen = torch.Generator(device="cpu").manual_seed(209)
    x = torch.randint(10, 50, (4, 3, 16), generator=gen).to(dev)
    mu_drawers = 0.35 * torch.randn(4, 8, model.k_stages, generator=gen).to(dev) if model.use_mid_xattn else None
    if mu_drawers is not None:
        mu_drawers[:, 5:, :] = 0.0

    with torch.no_grad():
        v_seq, u_seq = model.encode_dual(x)
        sf = model.step_features(u_seq)
        v0 = torch.bmm(sf["a0"][:, 0], v_seq[:, 0].unsqueeze(-1)).squeeze(-1)
        al = sf["alpha"][:, 0]
        eg = sf["erase_g"][:, 0]
        pa = sf["p_anc"][:, 0]
        gens = sf["gens"]
        ccb = sf["c_cb"][:, 0] if "c_cb" in sf else None
        pcb = sf["p_cb"][:, 0] if "p_cb" in sf else None
        m = 0.25 * torch.randn(4, model.k_stages, generator=gen).to(dev)
        _, jac_ana = model.apply_monoid_and_jacobian(
            v0, al, eg, pa, m, gens, c_cb=ccb, p_cb=pcb, compute_jac=True, mu_slots=mu_drawers,
        )

    jac_ag = []
    for i in range(4):
        def _fn_i(mv: torch.Tensor) -> torch.Tensor:
            vo, _ = model.apply_monoid_and_jacobian(
                v0[i : i + 1],
                al[i : i + 1],
                eg[i : i + 1],
                pa[i : i + 1],
                mv.unsqueeze(0),
                gens,
                c_cb=ccb[i : i + 1] if ccb is not None else None,
                p_cb=pcb[i : i + 1] if pcb is not None else None,
                compute_jac=False,
                mu_slots=mu_drawers[i : i + 1] if mu_drawers is not None else None,
            )
            return vo.squeeze(0)

        jac_ag.append(torch.autograd.functional.jacobian(_fn_i, m[i]))
    jac_ag_t = torch.stack(jac_ag, dim=0)
    diff_ag = float((jac_ana - jac_ag_t).abs().max().item())

    h_fd = max(float(eps), 2e-3)
    with torch.no_grad():
        jac_fd = torch.zeros_like(jac_ana)
        for j in range(model.k_stages):
            dm = torch.zeros_like(m)
            dm[:, j] = h_fd
            vp, _ = model.apply_monoid_and_jacobian(
                v0, al, eg, pa, m + dm, gens, c_cb=ccb, p_cb=pcb, compute_jac=False, mu_slots=mu_drawers,
            )
            vm_out, _ = model.apply_monoid_and_jacobian(
                v0, al, eg, pa, m - dm, gens, c_cb=ccb, p_cb=pcb, compute_jac=False, mu_slots=mu_drawers,
            )
            jac_fd[:, :, j] = (vp - vm_out) / (2.0 * h_fd)
    diff_fd = float((jac_ana - jac_fd).abs().max().item())
    if was_training:
        model.train()
    assert diff_ag < 1e-4, f"Analytical vs autograd Jacobian mismatch: {diff_ag}"
    assert diff_fd < 5e-3, f"Analytical vs FD Jacobian mismatch: {diff_fd}"
    return diff_ag


@torch.no_grad()
def _build_causal_s3_bystanders(
    model: ZeroScaffoldTrunkModel,
    xb: torch.Tensor,
    rmb: torch.Tensor,
    hob: torch.Tensor,
    v_seq: torch.Tensor,
    sf: dict[str, torch.Tensor],
    gamma_prior: float = 0.3,
    damping: float = 0.02,
    k_cab: int = 8,
) -> torch.Tensor:
    """Strictly causal O(1) drawer mean buffer on S3 surface handles (empty drawers = 0.0, zero oracle keys)."""
    b_cur, t_cur = xb.shape[:2]
    dev, dt = v_seq.device, v_seq.dtype
    k_st = model.k_stages
    surf = parse_surface_stream(xb.cpu().numpy())
    prim_h = surf["primary_h"]
    rm_cpu = rmb.cpu().numpy()
    hob_cpu = hob.cpu().numpy()

    mu_b = torch.zeros(b_cur, t_cur, k_cab, k_st, device=dev, dtype=dt)
    eye_k = torch.eye(k_st, device=dev, dtype=dt)
    lam_drawers = (gamma_prior * eye_k).view(1, 1, k_st, k_st).expand(b_cur, k_cab, k_st, k_st).clone()
    mu_drawers = torch.zeros(b_cur, k_cab, k_st, device=dev, dtype=dt)

    handles = np.full((b_cur, k_cab), -1, dtype=np.int64)
    active_d = np.zeros((b_cur,), dtype=np.int64)
    c_cb, p_cb = sf.get("c_cb"), sf.get("p_cb")

    for t in range(t_cur):
        if t > 0:
            cont = [bi for bi in range(b_cur) if (not rm_cpu[bi, t]) and hob_cpu[bi, t]]
            if cont:
                ci_t = torch.tensor(cont, device=dev, dtype=torch.long)
                ad_t = torch.tensor([int(active_d[bi]) for bi in cont], device=dev, dtype=torch.long)
                mu_c = mu_drawers[ci_t, ad_t]
                v0_c = torch.bmm(sf["a0"][ci_t, t - 1], v_seq[ci_t, t - 1].unsqueeze(-1)).squeeze(-1)
                vp, jac = model.apply_monoid_and_jacobian(
                    v0_c,
                    sf["alpha"][ci_t, t - 1],
                    sf["erase_g"][ci_t, t - 1],
                    sf["p_anc"][ci_t, t - 1],
                    mu_c,
                    sf["gens"],
                    c_cb=c_cb[ci_t, t - 1] if c_cb is not None else None,
                    p_cb=p_cb[ci_t, t - 1] if p_cb is not None else None,
                    compute_jac=True,
                )
                err = v_seq[ci_t, t] - vp
                jtr = torch.einsum("ndk,nd->nk", jac, err)
                l_prior = lam_drawers[ci_t, ad_t]
                if model.use_vec_riccati:
                    l_prior = model.riccati_diffuse_vec(l_prior)
                l_cur = l_prior + torch.einsum("ndk,ndl->nkl", jac, jac)
                delta = torch.linalg.solve(l_cur + damping * eye_k.unsqueeze(0), jtr.unsqueeze(-1)).squeeze(-1)
                lam_drawers[ci_t, ad_t] = 0.5 * (l_cur + l_cur.transpose(-1, -2))
                mu_drawers[ci_t, ad_t] = (mu_c + delta).clamp(-6.0, 6.0)

        for bi in range(b_cur):
            hp = int(prim_h[bi, t])
            d_sel = int(active_d[bi])
            if hp >= 0:
                matches = np.where(handles[bi] == hp)[0]
                if len(matches) > 0:
                    d_sel = int(matches[0])
                else:
                    empty = np.where(handles[bi] < 0)[0]
                    d_sel = int(empty[0]) if len(empty) > 0 else 0
                    handles[bi, d_sel] = hp
                    mu_drawers[bi, d_sel].zero_()
                    lam_drawers[bi, d_sel] = gamma_prior * eye_k
            active_d[bi] = d_sel

        mu_b[:, t] = mu_drawers

    return mu_b


def _differentiable_riccati_rollout_loss(
    model: ZeroScaffoldTrunkModel,
    v_seq: torch.Tensor,
    sf: dict[str, torch.Tensor],
    rmb: torch.Tensor,
    hob: torch.Tensor,
    yb: torch.Tensor,
    em: torch.Tensor,
    gamma_prior: float = 0.3,
    damping: float = 0.02,
    max_b: int = 32,
    max_steps: int = 12,
) -> torch.Tensor:
    """Differentiable causal online vector-Riccati GN rollout on S1/S2 so every coordinate of theta_q learns."""
    b_r = min(int(max_b), v_seq.shape[0])
    n_steps = min(int(max_steps), v_seq.shape[1] - 1)
    if n_steps <= 1:
        return v_seq.new_zeros(())
    dev, dt = v_seq.device, v_seq.dtype
    k_st = model.k_stages
    c_cb, p_cb = sf.get("c_cb"), sf.get("p_cb")
    mu = v_seq.new_zeros(b_r, k_st)
    eye_k = torch.eye(k_st, device=dev, dtype=dt).unsqueeze(0)
    lam = (float(gamma_prior) * eye_k).expand(b_r, k_st, k_st).clone()

    loss_acc = v_seq.new_zeros(())
    n_terms = 0
    for t in range(n_steps):
        v0_t = torch.bmm(sf["a0"][:b_r, t], v_seq[:b_r, t].unsqueeze(-1)).squeeze(-1)
        vp, jac = model.apply_monoid_and_jacobian(
            v0_t,
            sf["alpha"][:b_r, t],
            sf["erase_g"][:b_r, t],
            sf["p_anc"][:b_r, t],
            mu,
            sf["gens"],
            c_cb=c_cb[:b_r, t] if c_cb is not None else None,
            p_cb=p_cb[:b_r, t] if p_cb is not None else None,
            compute_jac=True,
        )
        em_t = em[:b_r, t]
        if t > 0 and em_t.any():
            lg_t = model.readout_logits(vp[em_t])
            loss_acc = loss_acc + F.cross_entropy(lg_t, yb[:b_r, t][em_t])
            n_terms += 1

        rst_n = rmb[:b_r, t + 1]
        cont = (~rst_n) & hob[:b_r, t + 1]
        if cont.any():
            err = v_seq[:b_r, t + 1].detach() - vp
            jtr = torch.einsum("bdk,bd->bk", jac, err)
            l_diff = model.riccati_diffuse_vec(lam)
            l_new = l_diff + torch.einsum("bdk,bdl->bkl", jac, jac)
            delta = torch.linalg.solve(l_new + float(damping) * eye_k, jtr.unsqueeze(-1)).squeeze(-1)
            mu_upd = (mu + delta).clamp(-6.0, 6.0)
            mu = torch.where(cont.unsqueeze(-1), mu_upd, torch.where(rst_n.unsqueeze(-1), torch.zeros_like(mu), mu))
            lam = torch.where(
                cont.view(b_r, 1, 1),
                0.5 * (l_new + l_new.transpose(-1, -2)),
                torch.where(rst_n.view(b_r, 1, 1), (float(gamma_prior) * eye_k).expand_as(lam), lam),
            )
        elif rst_n.any():
            mu = torch.where(rst_n.unsqueeze(-1), torch.zeros_like(mu), mu)
            lam = torch.where(rst_n.view(b_r, 1, 1), (float(gamma_prior) * eye_k).expand_as(lam), lam)

    return loss_acc / float(max(n_terms, 1))


def train_arm_1_17(
    model: ZeroScaffoldTrunkModel,
    arm_name: str,
    suite: dict[str, dict[str, Any]],
    seed: int,
    seed_offset: int,
    gates: dict[str, Any],
) -> dict[str, Any]:
    """Train H2..H5 jointly on S1..S4 with causal open-loop rollouts, vector Riccati GN, & unmasked midpoint x-attn."""
    enforce_strict_fp32()
    dev = get_device()
    seed_all(seed + seed_offset)
    model = model.to(dev)
    assert_model_parity(
        model,
        arm_name,
        tuple(gates["param_band_non_emb"]),
        int(gates["min_d_ff"]),
        int(gates["min_d_ff_kv"]),
    )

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
    gamma_prior = float(gates.get("gamma_prior", 0.3))
    damping = float(gates.get("damping", 0.02))

    decay_params, nodecay_params = [], []
    for pname, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if any(k in pname for k in ("bias", "ln", "theta_q", "gamma_attn")):
            nodecay_params.append(p)
        else:
            decay_params.append(p)
    opt = torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": float(gates["weight_decay"])},
            {"params": nodecay_params, "weight_decay": 0.0},
        ],
        lr=float(gates["lr"]),
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=float(gates["lr_min"]))
    gen = torch.Generator(device="cpu").manual_seed(int(seed) + int(seed_offset))

    t0 = time.perf_counter()
    loss_first, loss_last = 0.0, 0.0
    theta_q_grad_last: list[float] = [0.0] * model.k_stages
    gamma_attn_grad_last = 0.0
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
                sb, ab, vm, em, hob, eb = (
                    d["s"][idx],
                    d["a"][idx],
                    d["vm"][idx],
                    d["em"][idx],
                    d["has_obs"][idx],
                    d["ent"][idx],
                )
                _, t_cur = xb.shape[:2]

                opt.zero_grad(set_to_none=True)
                v_seq, u_seq = model.encode_dual(xb)
                obs_m = vm & hob
                ce_obs = F.cross_entropy(model.readout_logits(v_seq[obs_m]), sb[obs_m]) if obs_m.any() else v_seq.new_zeros(())
                ce_act = F.cross_entropy(model.act_head(u_seq[vm]), ab[vm])
                adv_s = (
                    F.cross_entropy(model.adv_state_head(grad_reverse(u_seq[obs_m], 1.0)), sb[obs_m])
                    if obs_m.any()
                    else v_seq.new_zeros(())
                )
                adv_a = (
                    F.cross_entropy(model.adv_act_head(grad_reverse(v_seq[obs_m], 1.0)), ab[obs_m])
                    if obs_m.any()
                    else v_seq.new_zeros(())
                )

                m_seq = model.train_entity_bank(eb)
                sf = model.step_features(u_seq)
                c_cb, p_cb = sf.get("c_cb"), sf.get("p_cb")
                al_seq = sf["alpha"]
                extra_loss = v_seq.new_zeros(())

                byst_s3 = None
                if sk == "S3" and model.use_mid_xattn:
                    byst_s3 = _build_causal_s3_bystanders(
                        model, xb, rmb, hob, v_seq, sf, gamma_prior=gamma_prior, damping=damping
                    )

                if sk == "S4":
                    v_hats = []
                    v_prev = v_seq[:, 0]
                    for t in range(t_cur):
                        v_in = torch.where((hob[:, t] | rmb[:, t]).unsqueeze(-1), v_seq[:, t], v_prev)
                        v0_t = torch.bmm(sf["a0"][:, t], v_in.unsqueeze(-1)).squeeze(-1)
                        vh_t, _ = model.apply_monoid_and_jacobian(
                            v0_t,
                            sf["alpha"][:, t],
                            sf["erase_g"][:, t],
                            sf["p_anc"][:, t],
                            m_seq[:, t],
                            sf["gens"],
                            c_cb=c_cb[:, t] if c_cb is not None else None,
                            p_cb=p_cb[:, t] if p_cb is not None else None,
                            compute_jac=False,
                        )
                        v_hats.append(vh_t)
                        v_prev = vh_t
                    v_hat = torch.stack(v_hats, dim=1)
                else:
                    v0_all = torch.einsum("btij,btj->bti", sf["a0"], v_seq)
                    v_hat, _ = model.apply_monoid_and_jacobian(
                        v0_all,
                        sf["alpha"],
                        sf["erase_g"],
                        sf["p_anc"],
                        m_seq,
                        sf["gens"],
                        c_cb=c_cb,
                        p_cb=p_cb,
                        compute_jac=False,
                        mu_slots=byst_s3,
                    )

                # Full-32D Multi-Step Open-Loop Rollout (k in {1, 2, 4, 8}) on S2, S3, and S4 (H4, H5)
                if model.use_multistep_rollout and sk in ("S2", "S3", "S4") and t_cur >= 10:
                    max_k = 8
                    n_win = t_cur - max_k
                    valid_k = hob[:, :n_win] & vm[:, :n_win]
                    v_roll = v_seq[:, :n_win]
                    for k_h in range(1, max_k + 1):
                        t0_op = k_h - 1
                        t1_op = n_win + (k_h - 1)
                        t0_obs = k_h
                        t1_obs = n_win + k_h
                        if k_h > 1:
                            valid_k = valid_k & (~rmb[:, t0_op:t1_op]) & vm[:, t0_op:t1_op]
                        v0_r = torch.einsum("btij,btj->bti", sf["a0"][:, t0_op:t1_op], v_roll)
                        v_roll, _ = model.apply_monoid_and_jacobian(
                            v0_r,
                            sf["alpha"][:, t0_op:t1_op],
                            sf["erase_g"][:, t0_op:t1_op],
                            sf["p_anc"][:, t0_op:t1_op],
                            m_seq[:, t0_op:t1_op],
                            sf["gens"],
                            c_cb=c_cb[:, t0_op:t1_op] if c_cb is not None else None,
                            p_cb=p_cb[:, t0_op:t1_op] if p_cb is not None else None,
                            compute_jac=False,
                            mu_slots=byst_s3[:, t0_op:t1_op] if byst_s3 is not None else None,
                        )
                        if k_h in (1, 2, 4, 8):
                            if valid_k.any():
                                extra_loss = extra_loss + 0.10 * F.cross_entropy(
                                    model.readout_logits(v_roll[valid_k]), yb[:, t0_op:t1_op][valid_k]
                                )
                            align_m = valid_k & (~rmb[:, t0_obs:t1_obs]) & vm[:, t0_obs:t1_obs] & hob[:, t0_obs:t1_obs]
                            if align_m.any():
                                extra_loss = extra_loss + 0.15 * F.mse_loss(
                                    v_roll[align_m], v_seq[:, t0_obs:t1_obs].detach()[align_m]
                                )

                # Differentiable causal online vector-Riccati GN rollout on S1/S2 so every theta_q coord learns
                if model.use_vec_riccati and sk in ("S1", "S2"):
                    ric_loss = _differentiable_riccati_rollout_loss(
                        model, v_seq, sf, rmb, hob, yb, em, gamma_prior=gamma_prior, damping=damping
                    )
                    extra_loss = extra_loss + 0.30 * ric_loss

                lg_op = model.readout_logits(v_hat)
                lg_full = model.forward_kv_head(v_hat, rmb, lg_op)
                ce_pred = F.cross_entropy(lg_full[em], yb[em])
                ce_op = F.cross_entropy(lg_op[em], yb[em])

                cont_obs = vm[:, 1:] & (~rmb[:, 1:]) & hob[:, 1:]
                sc_mse = (
                    F.mse_loss(v_hat[:, :-1][cont_obs], v_seq[:, 1:].detach()[cont_obs])
                    if cont_obs.any()
                    else v_hat.new_zeros(())
                )
                gate_l1 = 0.015 * al_seq[vm].mean()
                reg_m = 0.001 * (m_seq[vm] ** 2).mean()

                loss = (
                    0.7 * ce_pred
                    + 0.3 * ce_op
                    + 0.4 * sc_mse
                    + 0.8 * ce_obs
                    + 0.4 * ce_act
                    + 0.05 * (adv_s + adv_a)
                    + gate_l1
                    + reg_m
                    + extra_loss
                )
                loss.backward()
                if model.use_vec_riccati and model.theta_q.grad is not None:
                    g_tq = model.theta_q.grad.detach().abs()
                    if bool((g_tq > 0.0).all().item()):
                        theta_q_grad_last = [float(x) for x in g_tq.cpu().tolist()]
                if model.use_mid_xattn and model.gamma_attn.grad is not None:
                    g_ga = float(model.gamma_attn.grad.abs().item())
                    if g_ga > 0.0:
                        gamma_attn_grad_last = g_ga
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                ep_loss += float(loss.item())
                nb += 1
        sched.step()
        if ep == 0:
            loss_first = ep_loss / max(nb, 1)
        loss_last = ep_loss / max(nb, 1)

    return {
        "loss_first": loss_first,
        "loss_last": loss_last,
        "theta_q_value": [float(x) for x in model.theta_q.detach().cpu().tolist()] if model.use_vec_riccati else None,
        "q_vec_learned": [float(x) for x in F.softplus(model.theta_q).detach().cpu().tolist()] if model.use_vec_riccati else None,
        "theta_q_grad_abs": theta_q_grad_last if model.use_vec_riccati else None,
        "gamma_attn_value": float(model.gamma_attn.item()) if model.use_mid_xattn else None,
        "gamma_attn_grad_abs": float(gamma_attn_grad_last) if model.use_mid_xattn else None,
        "wall_clock_s": float(time.perf_counter() - t0),
    }
