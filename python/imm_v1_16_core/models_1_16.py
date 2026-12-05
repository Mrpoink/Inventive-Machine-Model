"""Stage 1.16 Endomorphic-Riccati-Modes Trunks (G0..G6) with ~88k Active Non-Emb Parity."""

from __future__ import annotations

import math
import time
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

ARMS_1_16: tuple[str, ...] = ("G0", "G1", "G2", "G3", "G4", "G5", "G6")


def arm_flags(arm_name: str) -> dict[str, bool]:
    """Return structural & algorithmic capability flags for arm G0..G6."""
    table = {
        "G0": {"use_endomorphic": False, "use_meta_modes": False, "use_riccati": False, "use_mid_xattn": False},
        "G1": {"use_endomorphic": True, "use_meta_modes": False, "use_riccati": False, "use_mid_xattn": False},
        "G2": {"use_endomorphic": False, "use_meta_modes": True, "use_riccati": False, "use_mid_xattn": False},
        "G3": {"use_endomorphic": False, "use_meta_modes": False, "use_riccati": True, "use_mid_xattn": False},
        "G4": {"use_endomorphic": False, "use_meta_modes": False, "use_riccati": False, "use_mid_xattn": True},
        "G5": {"use_endomorphic": True, "use_meta_modes": True, "use_riccati": True, "use_mid_xattn": False},
        "G6": {"use_endomorphic": True, "use_meta_modes": True, "use_riccati": True, "use_mid_xattn": True},
    }
    if arm_name not in table:
        raise ValueError(f"Unknown 1.16 arm: {arm_name}")
    return dict(table[arm_name])


def _walsh_hadamard_anchors(m_modes: int = 8, k_stages: int = 8, scale: float = 0.6) -> torch.Tensor:
    """Row 0 = zeros, rows 1..M-1 = balanced Walsh-Hadamard +/-scale signs."""
    out = torch.zeros(m_modes, k_stages, dtype=torch.float32)
    for r in range(1, m_modes):
        for c in range(k_stages):
            parity = bin(r & c).count("1") % 2
            out[r, c] = scale if parity == 0 else -scale
    return out


def load_g0_model(
    ckpt_path: Any = None,
    dev: torch.device | None = None,
    gates: dict[str, Any] | None = None,
    seed: int | None = None,
    repeat: bool = False,
) -> AffineMonoidNapkinModel:
    """Load locked T4 (G0) checkpoint from v1.12 without retraining (requires_grad=False)."""
    from pathlib import Path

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


def get_readout_basis(model: Any) -> torch.Tensor:
    """Return detached [8, 32] readout basis rows for any G0..G6 model."""
    if hasattr(model, "readout_basis"):
        return model.readout_basis()
    return model.readout.weight.detach()


def get_readout_jacobian_weight(model: Any) -> torch.Tensor:
    """Return effective linear weight d(readout_logits)/dv [8, 32] for MacKay variance."""
    if getattr(model, "use_endomorphic", False):
        tau = F.softplus(model.log_tau_read).detach() + 0.1
        return model.p_state().detach() / tau
    return model.readout.weight.detach()


def model_readout_logits(model: Any, v: torch.Tensor) -> torch.Tensor:
    """Unified readout logits for G0 (AffineMonoidNapkinModel) and G1..G6."""
    if hasattr(model, "readout_logits"):
        return model.readout_logits(v)
    return model.readout(v)


class EndomorphicRiccatiTrunkModel(nn.Module):
    """Unified G1..G6 affine-monoid trunk with endomorphic sphere, M=8 meta-modes, Riccati Q, & midpoint x-attn."""

    def __init__(
        self,
        vocab_size: int,
        k_stages: int = 8,
        ff_trunk: int = 132,
        ff_head: int = 64,
        ff_kv: int = 64,
        n_train_entities: int = 64,
        use_endomorphic: bool = False,
        use_meta_modes: bool = False,
        use_riccati: bool = False,
        use_mid_xattn: bool = False,
    ) -> None:
        super().__init__()
        self.k_stages = int(k_stages)
        self.use_endomorphic = bool(use_endomorphic)
        self.use_meta_modes = bool(use_meta_modes)
        self.use_riccati = bool(use_riccati)
        self.use_mid_xattn = bool(use_mid_xattn)

        self.emb = nn.Embedding(int(vocab_size), D_MODEL, padding_idx=PAD)
        self.trunk = ShiftInvTrunk(ff_dim=ff_trunk)

        self.state_ln = nn.LayerNorm(D_MODEL)
        self.state_ff1 = nn.Linear(D_MODEL, int(ff_head), bias=False)
        self.state_ff2 = nn.Linear(int(ff_head), D_MODEL, bias=False)
        if self.use_endomorphic:
            self.p_state_raw = nn.Parameter(torch.zeros(N_STATES, D_STATE))
            self.log_tau_read = nn.Parameter(torch.tensor(8.0))
            self.w_obs_coef = nn.Linear(D_MODEL, N_STATES, bias=True)
        else:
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

        if self.use_meta_modes:
            self.C_m = nn.Parameter(torch.zeros(4, self.k_stages))
            self.P_km = nn.Parameter(torch.zeros(4, self.k_stages, D_STATE))
            self.w_cluster = nn.Linear(D_STATE, 4, bias=True)
            self.mode_anchors = nn.Parameter(torch.zeros(8, self.k_stages))

        if self.use_riccati:
            self.theta_q = nn.Parameter(torch.tensor(-1.5))

        if self.use_mid_xattn:
            self.w_xattn_q = nn.Linear(D_STATE, 16, bias=False)
            self.w_xattn_k = nn.Linear(self.k_stages, 16, bias=False)
            self.w_xattn_v = nn.Linear(self.k_stages, D_STATE, bias=False)
            self.gamma_attn = nn.Parameter(torch.tensor(0.10))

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
            if self.use_endomorphic:
                blocks = [torch.linalg.qr(torch.randn(8, 8))[0] for _ in range(4)]
                self.p_state_raw.copy_(torch.cat(blocks, dim=-1) * math.sqrt(8.0))
                self.log_tau_read.fill_(8.0)
                nn.init.normal_(self.anchor_bank, mean=0.0, std=0.4)
            if self.use_meta_modes:
                nn.init.normal_(self.P_km, mean=0.0, std=0.2)
                self.C_m.fill_(-0.5)
                self.mode_anchors.copy_(_walsh_hadamard_anchors(8, self.k_stages, scale=0.6))
            if self.use_riccati:
                self.theta_q.fill_(-1.5)
            if self.use_mid_xattn:
                self.gamma_attn.fill_(0.10)

    def p_state(self) -> torch.Tensor:
        """Unit-row-normalized endomorphic basis scaled to norm sqrt(D_STATE)."""
        return math.sqrt(float(D_STATE)) * F.normalize(self.p_state_raw, p=2, dim=-1, eps=1e-6)

    def q_basis(self) -> torch.Tensor:
        """Deterministic differentiable orthonormal basis [32, 8] for span(P_state)."""
        p_st = self.p_state()
        eye_n = torch.eye(N_STATES, device=p_st.device, dtype=p_st.dtype)
        gram = torch.matmul(p_st, p_st.transpose(-1, -2)) + 1e-4 * eye_n
        chol = torch.linalg.cholesky(gram)
        return torch.linalg.solve_triangular(chol, p_st, upper=False).transpose(-1, -2)

    def readout_basis(self) -> torch.Tensor:
        """Return detached [N_STATES, D_STATE] readout basis."""
        if self.use_endomorphic:
            return self.p_state().detach()
        return self.readout.weight.detach()

    def readout_logits(self, v: torch.Tensor) -> torch.Tensor:
        """Compute state logits using shared P_state (endomorphic) or untied readout head."""
        if self.use_endomorphic:
            p_st = self.p_state()
            tau = F.softplus(self.log_tau_read) + 0.1
            return (v @ p_st.T) / tau
        return self.readout(v)

    def encode_dual(self, stream_tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h_clause = _encode_clauses(self.emb, self.trunk, stream_tokens)
        hs = h_clause + self.state_ff2(F.gelu(self.state_ff1(self.state_ln(h_clause))))
        ha = h_clause + self.act_ff2(F.gelu(self.act_ff1(self.act_ln(h_clause))))
        if self.use_endomorphic:
            p_st = self.p_state()
            v_raw = self.w_obs_coef(hs) @ p_st
            v_seq = math.sqrt(float(D_STATE)) * F.normalize(v_raw, p=2, dim=-1, eps=1e-6)
        else:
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
        gens = torch.cat([_build_torus_generators(self.torus_theta), self.root_skew - self.root_skew.transpose(-1, -2)], dim=0)
        out: dict[str, torch.Tensor] = {
            "a0": a0,
            "alpha": alpha,
            "erase_g": erase_g,
            "p_anc": p_anc,
            "gens": gens,
        }
        if self.use_meta_modes:
            pi_m = torch.softmax(self.w_cluster(u_seq), dim=-1)
            out["pi_cluster"] = pi_m
            out["c_cb"] = torch.einsum("...m,mk->...k", pi_m, self.C_m)
            out["p_cb"] = torch.einsum("...m,mkd->...kd", pi_m, self.P_km)
        return out

    def _torus_rot_mats(self, theta_torus: torch.Tensor) -> torch.Tensor:
        n = theta_torus.shape[0]
        w = self.torus_theta.gather(1, self._torus_col_idx)  # [4, 4]
        ang = theta_torus.unsqueeze(-1) * w.unsqueeze(0)    # [N, 4, 4]
        c, s = torch.cos(ang), torch.sin(ang)               # [N, 4, 4]
        mats = self._eye32.to(device=theta_torus.device, dtype=theta_torus.dtype).view(1, 1, D_STATE, D_STATE).expand(n, 4, D_STATE, D_STATE).clone()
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
        if self.use_meta_modes and c_cb_f is not None and p_cb_f is not None:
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

    def riccati_diffuse_full(self, lam: torch.Tensor, alpha_prev: torch.Tensor) -> torch.Tensor:
        """Exact full-matrix Kalman-Information Riccati diffusion (unbounded analytical equilibrium)."""
        eye_k = torch.eye(self.k_stages, device=lam.device, dtype=lam.dtype)
        lam_sym = 0.5 * (lam + lam.transpose(-1, -2))
        p_prev = torch.linalg.solve(lam_sym, eye_k.expand_as(lam_sym))
        q_scale = F.softplus(self.theta_q)
        q_diag = q_scale * (alpha_prev * alpha_prev + 1e-3)
        p_pred = p_prev + torch.diag_embed(q_diag)
        p_sym = 0.5 * (p_pred + p_pred.transpose(-1, -2))
        lam_pred = torch.linalg.solve(p_sym, eye_k.expand_as(lam_sym))
        return 0.5 * (lam_pred + lam_pred.transpose(-1, -2))

    def riccati_diffuse_diag(
        self,
        diag_lam: torch.Tensor,
        alpha_prev: torch.Tensor,
        log_w: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Exact diagonal Information Riccati diffusion (unbounded analytical equilibrium)."""
        q_scale = F.softplus(self.theta_q)
        q_diag = q_scale * (alpha_prev * alpha_prev + 1e-3)
        if log_w is not None:
            w_m = torch.softmax(log_w, dim=-1)
            q_diag = q_diag * (1.0 + 0.5 * (1.0 - w_m).unsqueeze(-1))
        return diag_lam / (1.0 + diag_lam * q_diag)

    def apply_mid_cross_attention(
        self,
        v_mid: torch.Tensor,
        mu_byst: torch.Tensor,
        lam_byst: torch.Tensor,
        occ_mask: torch.Tensor,
        self_mask: torch.Tensor,
        gamma_prior: float = 0.3,
    ) -> tuple[torch.Tensor, torch.Tensor, float]:
        """Detached solved-only bystander midpoint cross-attention (zero unsolved/self leakage)."""
        mu_b = mu_byst.detach()
        lam_b = lam_byst.detach()
        if lam_b.dim() == 4:
            diag_l = torch.diagonal(lam_b, dim1=-2, dim2=-1)
            tr_exc = (diag_l - float(gamma_prior)).sum(dim=-1)
            sym_l = 0.5 * (lam_b + lam_b.transpose(-1, -2))
            _, ld = torch.linalg.slogdet(sym_l)
            ld0 = float(self.k_stages) * math.log(float(gamma_prior))
            logdet_exc = ld - ld0
        else:
            tr_exc = (lam_b - float(gamma_prior)).sum(dim=-1)
            ld0 = float(self.k_stages) * math.log(float(gamma_prior))
            logdet_exc = torch.log(lam_b.clamp_min(1e-8)).sum(dim=-1) - ld0

        valid = occ_mask & (~self_mask) & (tr_exc > 1e-4) & (logdet_exc > 1e-4)
        has_any = valid.any(dim=-1)

        q = self.w_xattn_q(v_mid)  # [N, 16]
        k = self.w_xattn_k(mu_b)  # [N, K_cab, 16]
        v = self.w_xattn_v(mu_b)  # [N, K_cab, 32]
        scores = torch.einsum("nd,njd->nj", q, k) / 4.0
        scores = scores.masked_fill(~valid, -1e9)
        w_soft = torch.softmax(scores, dim=-1) * valid.to(v_mid.dtype)
        attn_w = torch.where(has_any.unsqueeze(-1), w_soft, torch.zeros_like(w_soft))
        ctx = torch.einsum("nj,njd->nd", attn_w, v)
        v_mid_out = v_mid + self.gamma_attn * ctx

        unsolved_or_invalid = (~valid) & occ_mask
        if unsolved_or_invalid.any():
            leak_sum = float(attn_w[unsolved_or_invalid].sum().item())
            tot_sum = max(float(attn_w.sum().item()), 1.0)
            leak_frac = leak_sum / tot_sum
        else:
            leak_frac = 0.0
        return v_mid_out, attn_w, leak_frac

    def _xattn_with_jac(
        self,
        v_mid: torch.Tensor,
        j_mid: torch.Tensor,
        bystander_ctx: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        gamma_prior: float = 0.3,
    ) -> tuple[torch.Tensor, torch.Tensor, float]:
        mu_byst, lam_byst, occ_mask, self_mask = bystander_ctx
        v_mid_out, attn_w, leak_frac = self.apply_mid_cross_attention(
            v_mid, mu_byst, lam_byst, occ_mask, self_mask, gamma_prior=gamma_prior
        )
        mu_b = mu_byst.detach()
        k_proj = self.w_xattn_k(mu_b)  # [N, K_cab, 16]
        v_proj = self.w_xattn_v(mu_b)  # [N, K_cab, 32]
        k_bar = (attn_w.unsqueeze(-1) * k_proj).sum(dim=1, keepdim=True)
        dk = k_proj - k_bar  # [N, K_cab, 16]
        dq = self.w_xattn_q(j_mid.transpose(-1, -2))  # [N, k_cols, 16]
        d_score = torch.einsum("nkd,njd->nkj", dq, dk) / 4.0
        d_w = d_score * attn_w.unsqueeze(1)
        d_ctx = torch.einsum("nkj,njd->ndk", d_w, v_proj)
        j_mid_out = j_mid + self.gamma_attn * d_ctx
        return v_mid_out, j_mid_out, leak_frac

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
        bystander_ctx: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
        gamma_prior: float = 0.3,
        return_xattn_info: bool = False,
        q_p_override: torch.Tensor | None = None,
    ) -> tuple[Any, ...]:
        """Sequential K=8 affine-monoid operators, endomorphic closure in span(Q_P), & midpoint x-attn."""
        orig = v0.shape[:-1]
        v_f = v0.reshape(-1, D_STATE)
        al_f = alpha.reshape(-1, self.k_stages)
        eg_f = erase_g.reshape(-1, self.k_stages)
        pa_f = p_anc.reshape(-1, self.k_stages, D_STATE)
        c_cb_f = c_cb.reshape(-1, self.k_stages) if (self.use_meta_modes and c_cb is not None) else None
        p_cb_f = p_cb.reshape(-1, self.k_stages, D_STATE) if (self.use_meta_modes and p_cb is not None) else None
        if m.shape[:-1] == orig:
            m_f = m.reshape(-1, self.k_stages)
        else:
            m_f = m.unsqueeze(1).expand(*orig, self.k_stages).reshape(-1, self.k_stages)
        n = v_f.shape[0]

        theta = al_f * m_f
        p_eff, dp_dm, rho_eff, drho_dm = self._effective_p_rho(eg_f, pa_f, m_f, c_cb_f, p_cb_f)
        leak_frac = 0.0
        bctx_flat: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None
        if self.use_mid_xattn and bystander_ctx is not None:
            mu_b, lam_b, occ_m, self_m = bystander_ctx
            k_cab = occ_m.shape[-1]
            lam_tail = lam_b.shape[len(orig) + 1 :]
            bctx_flat = (
                mu_b.reshape(n, k_cab, self.k_stages),
                lam_b.reshape(n, k_cab, *lam_tail),
                occ_m.reshape(n, k_cab),
                self_m.reshape(n, k_cab),
            )

        del q_p_override
        r_torus = self._torus_rot_mats(theta[:, :4])
        skew_r = (theta[:, 4:].unsqueeze(-1).unsqueeze(-1) * gens[4:].unsqueeze(0)).reshape(n * 4, D_STATE, D_STATE)
        r_roots = _chunked_matrix_exp(skew_r).view(n, 4, D_STATE, D_STATE)
        r_all = torch.cat([r_torus, r_roots], dim=1)

        if self.use_endomorphic:
            rho_s = 0.7 * rho_eff
            drho_s = 0.7 * drho_dm
            c_keep = torch.sqrt(1.0 - rho_s * rho_s + 1e-6)
            dckeep_dm = -(rho_s * drho_s) / c_keep
        else:
            rho_s = rho_eff
            drho_s = drho_dm
            c_keep = 1.0 - rho_eff
            dckeep_dm = -drho_dm

        if not compute_jac:
            v = v_f
            for k in range(self.k_stages):
                rk_v = torch.bmm(r_all[:, k], v.unsqueeze(-1)).squeeze(-1)
                v = c_keep[:, k : k + 1] * rk_v + rho_s[:, k : k + 1] * p_eff[:, k]
                if k == 3 and bctx_flat is not None:
                    v, _, leak_frac = self.apply_mid_cross_attention(
                        v, *bctx_flat, gamma_prior=gamma_prior,
                    )
            if self.use_endomorphic:
                r = v.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                v = math.sqrt(float(D_STATE)) * (v / r)
            v_out = v.reshape(*orig, D_STATE)
            j_zero = v_f.new_zeros(*orig, D_STATE, self.k_stages)
            res: list[Any] = [v_out, j_zero]
            if return_rho:
                res.append(rho_eff.reshape(*orig, self.k_stages))
            if return_xattn_info:
                res.append(leak_frac)
            return tuple(res)

        x = v_f.unsqueeze(-1)
        for k in range(self.k_stages):
            rk_x = torch.bmm(r_all[:, k], x)
            rk_v = rk_x[..., 0]
            grk_v = torch.matmul(rk_v, gens[k].transpose(-1, -2)) * al_f[:, k : k + 1]
            dv_dmk = (
                c_keep[:, k : k + 1] * grk_v
                + dckeep_dm[:, k : k + 1] * rk_v
                + drho_s[:, k : k + 1] * p_eff[:, k]
                + rho_s[:, k : k + 1] * dp_dm[:, k]
            )

            x_upd = c_keep[:, k].view(n, 1, 1) * rk_x
            x_upd[..., 0] = x_upd[..., 0] + rho_s[:, k : k + 1] * p_eff[:, k]
            x = torch.cat([x_upd, dv_dmk.unsqueeze(-1)], dim=-1)

            if k == 3 and bctx_flat is not None:
                v_m_out, j_m_out, leak_frac = self._xattn_with_jac(
                    x[..., 0], x[..., 1:], bctx_flat, gamma_prior=gamma_prior
                )
                x = torch.cat([v_m_out.unsqueeze(-1), j_m_out], dim=-1)

        v_s = x[..., 0]
        j_s = x[..., 1:]
        if self.use_endomorphic:
            r = v_s.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            u = v_s / r
            v_s = math.sqrt(float(D_STATE)) * u
            u_col = u.unsqueeze(-1)
            j_s = (math.sqrt(float(D_STATE)) / r.unsqueeze(-1)) * (
                j_s - u_col * (u_col * j_s).sum(dim=-2, keepdim=True)
            )
        v_out = v_s.reshape(*orig, D_STATE)
        j_out = j_s.reshape(*orig, D_STATE, self.k_stages)
        res_j: list[Any] = [v_out, j_out]
        if return_rho:
            res_j.append(rho_eff.reshape(*orig, self.k_stages))
        if return_xattn_info:
            res_j.append(leak_frac)
        return tuple(res_j)

    def forward_kv_head(self, v_hat: torch.Tensor, reset_mask: torch.Tensor, logits_op: torch.Tensor) -> torch.Tensor:
        kv_h = self.kv_in(v_hat)
        for blk in self.kv_blocks:
            kv_h = blk(kv_h, reset_mask)
        mix = torch.sigmoid(self.kv_mix(v_hat))
        return logits_op + mix * self.kv_out(kv_h)


def build_arm_model(arm_name: str, gates: dict[str, Any], dev: torch.device | None = None) -> EndomorphicRiccatiTrunkModel:
    """Instantiate fresh G1..G6 arm model with exact parameter parity."""
    if dev is None:
        dev = get_device()
    flags = arm_flags(arm_name)
    ff_trunk = int(gates["ff_trunk_by_arm"][arm_name])
    return EndomorphicRiccatiTrunkModel(
        VOCAB_SIZE,
        k_stages=int(gates["k_stages"]),
        ff_trunk=ff_trunk,
        ff_head=int(gates["ff_head"]),
        ff_kv=int(gates["ff_kv"]),
        use_endomorphic=flags["use_endomorphic"],
        use_meta_modes=flags["use_meta_modes"],
        use_riccati=flags["use_riccati"],
        use_mid_xattn=flags["use_mid_xattn"],
    ).to(dev)


def verify_g1_jacobian_fd(model: EndomorphicRiccatiTrunkModel, dev: torch.device, eps: float = 1e-4) -> float:
    """Verify exact analytical Jacobian matches autograd and central finite-difference Jacobian."""
    was_training = model.training
    model.eval()
    gen = torch.Generator(device="cpu").manual_seed(209)
    x = torch.randint(10, 50, (4, 3, 16), generator=gen).to(dev)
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
            v0, al, eg, pa, m, gens, c_cb=ccb, p_cb=pcb, compute_jac=True,
        )

    jac_ag = []
    for i in range(4):
        def _fn_i(mv: torch.Tensor) -> torch.Tensor:
            vo, _ = model.apply_monoid_and_jacobian(
                v0[i : i + 1], al[i : i + 1], eg[i : i + 1], pa[i : i + 1], mv.unsqueeze(0), gens,
                c_cb=ccb[i : i + 1] if ccb is not None else None,
                p_cb=pcb[i : i + 1] if pcb is not None else None,
                compute_jac=False,
            )
            return vo.squeeze(0)
        jac_ag.append(torch.autograd.functional.jacobian(_fn_i, m[i]))
    jac_ag_t = torch.stack(jac_ag, dim=0)
    diff_ag = float((jac_ana - jac_ag_t).abs().max().item())

    # Central FD check in float32 at eps=2e-3 (above fp32 cancellation floor)
    h_fd = max(float(eps), 2e-3)
    with torch.no_grad():
        jac_fd = torch.zeros_like(jac_ana)
        for j in range(model.k_stages):
            dm = torch.zeros_like(m)
            dm[:, j] = h_fd
            vp, _ = model.apply_monoid_and_jacobian(
                v0, al, eg, pa, m + dm, gens, c_cb=ccb, p_cb=pcb, compute_jac=False,
            )
            vm_out, _ = model.apply_monoid_and_jacobian(
                v0, al, eg, pa, m - dm, gens, c_cb=ccb, p_cb=pcb, compute_jac=False,
            )
            jac_fd[:, :, j] = (vp - vm_out) / (2.0 * h_fd)
    diff_fd = float((jac_ana - jac_fd).abs().max().item())
    if was_training:
        model.train()
    assert diff_ag < 1e-4, f"G1 analytical vs autograd Jacobian mismatch: {diff_ag}"
    assert diff_fd < 5e-3, f"G1 analytical vs FD Jacobian mismatch: {diff_fd}"
    return diff_ag


@torch.no_grad()
def _build_causal_s3_bystanders(
    model: EndomorphicRiccatiTrunkModel,
    xb: torch.Tensor,
    rmb: torch.Tensor,
    hob: torch.Tensor,
    v_seq: torch.Tensor,
    sf: dict[str, torch.Tensor],
    gamma_prior: float = 0.3,
    damping: float = 0.02,
    k_cab: int = 8,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Strictly causal detached O(1) bystander cache on S3 surface handles (zero oracle keys)."""
    b_cur, t_cur = xb.shape[:2]
    dev, dt = v_seq.device, v_seq.dtype
    k_st = model.k_stages
    surf = parse_surface_stream(xb.cpu().numpy())
    prim_h = surf["primary_h"]
    rm_cpu = rmb.cpu().numpy()
    hob_cpu = hob.cpu().numpy()

    mu_b = torch.zeros(b_cur, t_cur, k_cab, k_st, device=dev, dtype=dt)
    if model.use_riccati and model.use_meta_modes:
        lam_b = torch.full((b_cur, t_cur, k_cab, k_st), gamma_prior, device=dev, dtype=dt)
        lam_slots = torch.full((b_cur, k_cab, k_st), gamma_prior, device=dev, dtype=dt)
        is_diag = True
    else:
        eye_k = torch.eye(k_st, device=dev, dtype=dt)
        lam_b = torch.zeros(b_cur, t_cur, k_cab, k_st, k_st, device=dev, dtype=dt)
        lam_slots = (gamma_prior * eye_k).view(1, 1, k_st, k_st).expand(b_cur, k_cab, k_st, k_st).clone()
        is_diag = False

    mu_slots = torch.zeros(b_cur, k_cab, k_st, device=dev, dtype=dt)
    occ_b = torch.zeros(b_cur, t_cur, k_cab, device=dev, dtype=torch.bool)
    self_b = torch.zeros(b_cur, t_cur, k_cab, device=dev, dtype=torch.bool)

    handles = np.full((b_cur, k_cab), -1, dtype=np.int64)
    active_d = np.zeros((b_cur,), dtype=np.int64)
    c_cb, p_cb = sf.get("c_cb"), sf.get("p_cb")

    for t in range(t_cur):
        if t > 0:
            cont = [bi for bi in range(b_cur) if (not rm_cpu[bi, t]) and hob_cpu[bi, t]]
            if cont:
                ci_t = torch.tensor(cont, device=dev, dtype=torch.long)
                ad_t = torch.tensor([int(active_d[bi]) for bi in cont], device=dev, dtype=torch.long)
                mu_c = mu_slots[ci_t, ad_t]
                v0_c = torch.bmm(sf["a0"][ci_t, t - 1], v_seq[ci_t, t - 1].detach().unsqueeze(-1)).squeeze(-1)
                vp, jac = model.apply_monoid_and_jacobian(
                    v0_c, sf["alpha"][ci_t, t - 1], sf["erase_g"][ci_t, t - 1], sf["p_anc"][ci_t, t - 1],
                    mu_c, sf["gens"],
                    c_cb=c_cb[ci_t, t - 1] if c_cb is not None else None,
                    p_cb=p_cb[ci_t, t - 1] if p_cb is not None else None,
                    compute_jac=True,
                )
                err = v_seq[ci_t, t].detach() - vp
                jtr = torch.einsum("ndk,nd->nk", jac, err)
                if is_diag:
                    l_cur = lam_slots[ci_t, ad_t] + (jac * jac).sum(dim=-2)
                    delta = jtr / (l_cur + damping)
                    lam_slots[ci_t, ad_t] = l_cur
                else:
                    l_cur = lam_slots[ci_t, ad_t] + torch.einsum("ndk,ndl->nkl", jac, jac)
                    eye_c = torch.eye(k_st, device=dev, dtype=dt).unsqueeze(0)
                    delta = torch.linalg.solve(l_cur + damping * eye_c, jtr.unsqueeze(-1)).squeeze(-1)
                    lam_slots[ci_t, ad_t] = 0.5 * (l_cur + l_cur.transpose(-1, -2))
                mu_slots[ci_t, ad_t] = (mu_c + delta).clamp(-6.0, 6.0)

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
                    mu_slots[bi, d_sel].zero_()
                    if is_diag:
                        lam_slots[bi, d_sel].fill_(gamma_prior)
                    else:
                        lam_slots[bi, d_sel] = gamma_prior * torch.eye(k_st, device=dev, dtype=dt)
            active_d[bi] = d_sel
            self_b[bi, t, d_sel] = True
            for d in range(k_cab):
                if handles[bi, d] >= 0:
                    occ_b[bi, t, d] = True

        mu_b[:, t] = mu_slots
        lam_b[:, t] = lam_slots

    return mu_b, lam_b, occ_b, self_b


def _differentiable_riccati_rollout_loss(
    model: EndomorphicRiccatiTrunkModel,
    v_seq: torch.Tensor,
    sf: dict[str, torch.Tensor],
    rmb: torch.Tensor,
    hob: torch.Tensor,
    yb: torch.Tensor,
    em: torch.Tensor,
    gamma_prior: float = 0.3,
    damping: float = 0.02,
    max_b: int = 32,
    max_steps: int = 8,
) -> torch.Tensor:
    """Differentiable causal online Riccati-GN rollout on S1/S2 so theta_q learns end-to-end."""
    b_r = min(int(max_b), v_seq.shape[0])
    n_steps = min(int(max_steps), v_seq.shape[1] - 1)
    if n_steps <= 1:
        return v_seq.new_zeros(())
    dev, dt = v_seq.device, v_seq.dtype
    k_st = model.k_stages
    c_cb, p_cb = sf.get("c_cb"), sf.get("p_cb")
    mu = v_seq.new_zeros(b_r, k_st)
    if model.use_meta_modes:
        diag_lam = torch.full((b_r, k_st), float(gamma_prior), device=dev, dtype=dt)
    else:
        eye_k = torch.eye(k_st, device=dev, dtype=dt).unsqueeze(0)
        lam = (float(gamma_prior) * eye_k).expand(b_r, k_st, k_st).clone()

    loss_acc = v_seq.new_zeros(())
    n_terms = 0
    for t in range(n_steps):
        v0_t = torch.bmm(sf["a0"][:b_r, t], v_seq[:b_r, t].unsqueeze(-1)).squeeze(-1)
        vp, jac = model.apply_monoid_and_jacobian(
            v0_t, sf["alpha"][:b_r, t], sf["erase_g"][:b_r, t], sf["p_anc"][:b_r, t], mu, sf["gens"],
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
            if model.use_meta_modes:
                dl_diff = model.riccati_diffuse_diag(diag_lam, sf["alpha"][:b_r, t])
                dl_new = dl_diff + (jac * jac).sum(dim=-2)
                delta = jtr / (dl_new + float(damping))
                mu_upd = (mu + delta).clamp(-6.0, 6.0)
                mu = torch.where(cont.unsqueeze(-1), mu_upd, torch.where(rst_n.unsqueeze(-1), torch.zeros_like(mu), mu))
                diag_lam = torch.where(
                    cont.unsqueeze(-1),
                    dl_new,
                    torch.where(rst_n.unsqueeze(-1), torch.full_like(diag_lam, float(gamma_prior)), diag_lam),
                )
            else:
                l_diff = model.riccati_diffuse_full(lam, sf["alpha"][:b_r, t])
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
            if model.use_meta_modes:
                diag_lam = torch.where(rst_n.unsqueeze(-1), torch.full_like(diag_lam, float(gamma_prior)), diag_lam)
            else:
                lam = torch.where(rst_n.view(b_r, 1, 1), (float(gamma_prior) * eye_k).expand_as(lam), lam)

    return loss_acc / float(max(n_terms, 1))


def train_arm_1_16(
    model: EndomorphicRiccatiTrunkModel,
    arm_name: str,
    suite: dict[str, dict[str, Any]],
    seed: int,
    seed_offset: int,
    gates: dict[str, Any],
) -> dict[str, Any]:
    """Train G1..G6 jointly on S1..S4 with causal open-loop rollouts, Riccati GN, & bystander x-attn."""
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

    # Avoid shrinking mode_anchors or theta_q under weight decay
    decay_params, nodecay_params = [], []
    for pname, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if any(k in pname for k in ("bias", "ln", "p_state_raw", "log_tau_read", "theta_q", "gamma_attn", "mode_anchors")):
            nodecay_params.append(p)
        else:
            decay_params.append(p)
    opt = torch.optim.AdamW(
        [{"params": decay_params, "weight_decay": float(gates["weight_decay"])},
         {"params": nodecay_params, "weight_decay": 0.0}],
        lr=float(gates["lr"]),
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=float(gates["lr_min"]))
    gen = torch.Generator(device="cpu").manual_seed(int(seed) + int(seed_offset))

    t0 = time.perf_counter()
    loss_first, loss_last = 0.0, 0.0
    theta_q_grad_last = 0.0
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
                sb, ab, vm, em, hob, eb = d["s"][idx], d["a"][idx], d["vm"][idx], d["em"][idx], d["has_obs"][idx], d["ent"][idx]
                b_cur, t_cur = xb.shape[:2]

                opt.zero_grad(set_to_none=True)
                v_seq, u_seq = model.encode_dual(xb)
                obs_m = vm & hob
                ce_obs = F.cross_entropy(model.readout_logits(v_seq[obs_m]), sb[obs_m]) if obs_m.any() else v_seq.new_zeros(())
                ce_act = F.cross_entropy(model.act_head(u_seq[vm]), ab[vm])
                adv_s = F.cross_entropy(model.adv_state_head(grad_reverse(u_seq[obs_m], 1.0)), sb[obs_m]) if obs_m.any() else v_seq.new_zeros(())
                adv_a = F.cross_entropy(model.adv_act_head(grad_reverse(v_seq[obs_m], 1.0)), ab[obs_m]) if obs_m.any() else v_seq.new_zeros(())

                m_seq = model.train_entity_bank(eb)
                sf = model.step_features(u_seq)
                c_cb, p_cb = sf.get("c_cb"), sf.get("p_cb")
                al_seq = sf["alpha"]
                extra_loss = v_seq.new_zeros(())

                byst_s3 = None
                if sk == "S3" and model.use_mid_xattn:
                    byst_s3 = _build_causal_s3_bystanders(model, xb, rmb, hob, v_seq, sf, gamma_prior=gamma_prior, damping=damping)

                if sk == "S4":
                    v_hats = []
                    v_prev = v_seq[:, 0]
                    for t in range(t_cur):
                        v_in = torch.where((hob[:, t] | rmb[:, t]).unsqueeze(-1), v_seq[:, t], v_prev)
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
                else:
                    v0_all = torch.einsum("btij,btj->bti", sf["a0"], v_seq)
                    v_hat, _ = model.apply_monoid_and_jacobian(
                        v0_all, sf["alpha"], sf["erase_g"], sf["p_anc"], m_seq, sf["gens"],
                        c_cb=c_cb, p_cb=p_cb, compute_jac=False, bystander_ctx=byst_s3, gamma_prior=gamma_prior,
                    )

                # Causal k in (1, 2, 3, 4) open-loop silent rollout consistency on S2/S3 without intermediate E_obs resets
                if model.use_endomorphic and sk in ("S2", "S3") and t_cur >= 6:
                    valid_k = hob[:, : t_cur - 4] & vm[:, : t_cur - 4]
                    v_roll = v_seq[:, : t_cur - 4]
                    for k_h in (1, 2, 3, 4):
                        t0_k = k_h - 1
                        t1_k = t_cur - 4 + (k_h - 1)
                        if k_h > 1:
                            valid_k = valid_k & (~rmb[:, t0_k:t1_k]) & vm[:, t0_k:t1_k]
                        v_src = v_seq[:, t0_k:t1_k] if k_h == 1 else v_roll
                        v0_r = torch.einsum("btij,btj->bti", sf["a0"][:, t0_k:t1_k], v_src)
                        v_roll, _ = model.apply_monoid_and_jacobian(
                            v0_r,
                            sf["alpha"][:, t0_k:t1_k],
                            sf["erase_g"][:, t0_k:t1_k],
                            sf["p_anc"][:, t0_k:t1_k],
                            m_seq[:, t0_k:t1_k],
                            sf["gens"],
                            c_cb=c_cb[:, t0_k:t1_k] if c_cb is not None else None,
                            p_cb=p_cb[:, t0_k:t1_k] if p_cb is not None else None,
                            compute_jac=False,
                        )
                        if k_h in (2, 4) and valid_k.any():
                            extra_loss = extra_loss + 0.15 * F.cross_entropy(
                                model.readout_logits(v_roll[valid_k]), yb[:, t0_k:t1_k][valid_k]
                            )

                # Differentiable causal online Riccati-GN rollout on S1/S2 so theta_q learns cleanly end-to-end
                if model.use_riccati and sk in ("S1", "S2"):
                    ric_loss = _differentiable_riccati_rollout_loss(
                        model, v_seq, sf, rmb, hob, yb, em, gamma_prior=gamma_prior, damping=damping
                    )
                    extra_loss = extra_loss + 0.30 * ric_loss

                # Soft mode_anchors auxiliary grounding on S2 so mode_anchors adapt cleanly to dynamics
                if model.use_meta_modes and sk == "S2":
                    m_ank = model.mode_anchors[:8]  # [8, 8]
                    v0_sub = torch.bmm(sf["a0"][:32, 0], v_seq[:32, 0].unsqueeze(-1)).squeeze(-1)
                    b_sub = v0_sub.shape[0]
                    v0_m = v0_sub.unsqueeze(1).expand(b_sub, 8, D_STATE).reshape(b_sub * 8, D_STATE)
                    vh_m, _ = model.apply_monoid_and_jacobian(
                        v0_m,
                        sf["alpha"][:b_sub, 0].unsqueeze(1).expand(b_sub, 8, model.k_stages).reshape(b_sub * 8, model.k_stages),
                        sf["erase_g"][:b_sub, 0].unsqueeze(1).expand(b_sub, 8, model.k_stages).reshape(b_sub * 8, model.k_stages),
                        sf["p_anc"][:b_sub, 0].unsqueeze(1).expand(b_sub, 8, model.k_stages, D_STATE).reshape(b_sub * 8, model.k_stages, D_STATE),
                        m_ank.unsqueeze(0).expand(b_sub, 8, model.k_stages).reshape(b_sub * 8, model.k_stages),
                        sf["gens"],
                        c_cb=c_cb[:b_sub, 0].unsqueeze(1).expand(b_sub, 8, model.k_stages).reshape(b_sub * 8, model.k_stages) if c_cb is not None else None,
                        p_cb=p_cb[:b_sub, 0].unsqueeze(1).expand(b_sub, 8, model.k_stages, D_STATE).reshape(b_sub * 8, model.k_stages, D_STATE) if p_cb is not None else None,
                        compute_jac=False,
                    )
                    vh_m = vh_m.view(b_sub, 8, D_STATE)
                    lg_m = model.readout_logits(vh_m)  # [b_sub, 8, 8]
                    ce_m = F.cross_entropy(
                        lg_m.reshape(b_sub * 8, N_STATES),
                        yb[:b_sub, 0].unsqueeze(1).expand(b_sub, 8).reshape(b_sub * 8),
                        reduction="none",
                    ).view(b_sub, 8)
                    min_ce = (-4.0 * ce_m).softmax(dim=-1).detach()
                    extra_loss = extra_loss + 0.05 * (min_ce * ce_m).sum(dim=-1).mean()

                lg_op = model.readout_logits(v_hat)
                lg_full = model.forward_kv_head(v_hat, rmb, lg_op)
                ce_pred = F.cross_entropy(lg_full[em], yb[em])
                ce_op = F.cross_entropy(lg_op[em], yb[em])

                cont_obs = vm[:, 1:] & (~rmb[:, 1:]) & hob[:, 1:]
                if cont_obs.any():
                    if model.use_endomorphic:
                        q_p = model.q_basis()
                        vh_proj = (v_hat[:, :-1][cont_obs] @ q_p) @ q_p.T
                        sc_mse = F.mse_loss(vh_proj, v_seq[:, 1:].detach()[cont_obs])
                    else:
                        sc_mse = F.mse_loss(v_hat[:, :-1][cont_obs], v_seq[:, 1:].detach()[cont_obs])
                else:
                    sc_mse = v_hat.new_zeros(())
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
                if model.use_riccati and model.theta_q.grad is not None:
                    g_tq = float(model.theta_q.grad.abs().item())
                    if g_tq > 0.0:
                        theta_q_grad_last = g_tq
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
        "theta_q_value": float(model.theta_q.item()) if model.use_riccati else None,
        "riccati_q_learned": float(F.softplus(model.theta_q).item()) if model.use_riccati else None,
        "theta_q_grad_abs": float(theta_q_grad_last),
        "gamma_attn_value": float(model.gamma_attn.item()) if model.use_mid_xattn else None,
        "gamma_attn_grad_abs": float(gamma_attn_grad_last),
        "wall_clock_s": float(time.perf_counter() - t0),
    }
