"""Stage 1.16 Strict O(1) Streaming Cabinets (G0..G6), Discrete M=8 Modes, Riccati Diffusion, & Midpoint X-Attn."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from imm_v1_11_1_stress.managers import parse_surface_stream
from imm_v1_11_1_stress.models import D_KV, D_STATE, M_KV, N_STATES, cayley_so
from imm_v1_11_1_stress.stats_utils import assert_model_parity
from imm_v1_11_1_stress.worlds_stress import build_stress_suite, prepare_stress_inputs
from imm_v1_12_tournament.managers_1_12 import mackay_pi8_logits
from imm_v1_12_tournament.trunks_1_12 import AffineMonoidNapkinModel, _build_torus_generators
from imm_v1_15_diagnostics.horizon_1_15_2 import StreamingKVStateO1, measure_kv_bytes
from imm_v1_16_core.models_1_16 import (
    ARMS_1_16,
    EndomorphicRiccatiTrunkModel,
    arm_flags,
    build_arm_model,
    get_readout_basis,
    get_readout_jacobian_weight,
    load_g0_model,
    model_readout_logits,
    train_arm_1_16,
    verify_g1_jacobian_fd,
)


@dataclass
class CabinetStateO1_116:
    """Fixed-size O(1) streaming cabinet allocated ONCE at t=0 (invariant wrt T)."""

    mu_slots: torch.Tensor          # [B, K_cab, 8, K]
    lam_slots: torch.Tensor         # [B, K_cab, 4, K, K]
    diag_lam_modes: torch.Tensor    # [B, K_cab, 8, K]
    log_w_slots: torch.Tensor       # [B, K_cab, 8]
    v_prev_modes: torch.Tensor      # [B, K_cab, 8, D_STATE]
    g_bar: torch.Tensor             # [B, K_cab, K]
    k_ref: torch.Tensor             # [B, K_cab, D_STATE]
    drawer_handle: np.ndarray       # [B, K_cab] int64
    last_seen_t: np.ndarray         # [B, K_cab] int64
    k_init: np.ndarray              # [B, K_cab] bool
    w_assoc: np.ndarray             # [B, K_cab, K_cab] float64
    it_loglik: np.ndarray           # [B, K_cab] float64
    in_it_prev: np.ndarray          # [B] bool
    last_explicit_drawer: np.ndarray  # [B] int64
    active_drawer: np.ndarray       # [B] int64


def measure_o1_bytes_1_16(state: CabinetStateO1_116, kv_state: StreamingKVStateO1, batch_size: int) -> int:
    """Return exact per-stream allocated O(1) state bytes (cabinet + HybridKV tape)."""
    total = 0
    for val in state.__dict__.values():
        if isinstance(val, torch.Tensor):
            total += int(val.numel() * val.element_size())
        elif isinstance(val, np.ndarray):
            total += int(val.nbytes)
    total += measure_kv_bytes(kv_state)
    return int(total // max(int(batch_size), 1))


def calibrate_qout_for_model(model: Any) -> dict[str, Any]:
    """Compute orthonormal readout subspace projection P_out [8, 32]."""
    w_basis = get_readout_basis(model).to(dtype=torch.float32)
    q_o, _ = torch.linalg.qr(w_basis.T)
    return {"p_out": q_o.T, "sigma2_8": 0.25}


def calibrate_qout_v116(
    model: Any,
    arm_name: str | None = None,
    val_s1_in: dict[str, Any] | None = None,
    gates: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compatibility wrapper expected by Worker B eval_s5_and_2048."""
    del arm_name, val_s1_in, gates
    return calibrate_qout_for_model(model)


def _arm_cfg_dict(arm_name: str, gates: dict[str, Any]) -> dict[str, Any]:
    flags = arm_flags(arm_name)
    return {
        "arm_name": arm_name,
        "gamma": float(gates.get("gamma_prior", 0.3)),
        "damping": float(gates.get("damping", 0.02)),
        "n_iters": int(gates.get("iekf_iters", 3)),
        "k_cab": int(gates.get("k_cab", 8)),
        "m_modes": int(gates.get("m_modes", 8)),
        "lambda_rec": float(gates.get("lambda_rec", 0.50)),
        "beta_cos": float(gates.get("beta_cos", 0.30)),
        "use_salience": bool(flags["use_riccati"]),  # G3, G5, G6 use F5 salience coref
        **flags,
    }


def _step_features_t(
    model: Any,
    u_t: torch.Tensor,
    base_ops: torch.Tensor,
    gens: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Strictly single-step causal operator features from u_t [N, 32]."""
    bw = torch.softmax(model.w_base(u_t), dim=-1)
    a0 = torch.einsum("nr,rij->nij", bw, base_ops)
    alpha = torch.sigmoid(model.w_gate(u_t))
    erase_g = torch.sigmoid(model.w_erase(u_t))
    aw = torch.softmax(model.w_anchor(u_t), dim=-1)
    p_anc = torch.einsum("nr,rkd->nkd", aw, model.anchor_bank)
    out: dict[str, torch.Tensor] = {
        "a0": a0,
        "alpha": alpha,
        "erase_g": erase_g,
        "p_anc": p_anc,
        "gens": gens,
    }
    if getattr(model, "use_meta_modes", False):
        pi_m = torch.softmax(model.w_cluster(u_t), dim=-1)
        out["c_cb"] = torch.einsum("nm,mk->nk", pi_m, model.C_m)
        out["p_cb"] = torch.einsum("nm,mkd->nkd", pi_m, model.P_km)
    return out


def _apply_step(
    model: Any,
    v_in: torch.Tensor,
    sf_t: dict[str, torch.Tensor],
    m: torch.Tensor,
    bystander_ctx: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    gamma_prior: float = 0.3,
    return_xattn_info: bool = False,
    q_p_override: torch.Tensor | None = None,
) -> tuple[Any, ...]:
    v0 = torch.bmm(sf_t["a0"], v_in.unsqueeze(-1)).squeeze(-1)
    if isinstance(model, AffineMonoidNapkinModel):
        vh, jac = model.apply_monoid_and_jacobian(
            v0, sf_t["alpha"], sf_t["erase_g"], sf_t["p_anc"], m, sf_t["gens"], compute_jac=True
        )
        if return_xattn_info:
            return vh, jac, 0.0
        return vh, jac
    return model.apply_monoid_and_jacobian(
        v0,
        sf_t["alpha"],
        sf_t["erase_g"],
        sf_t["p_anc"],
        m,
        sf_t["gens"],
        c_cb=sf_t.get("c_cb"),
        p_cb=sf_t.get("p_cb"),
        compute_jac=True,
        bystander_ctx=bystander_ctx,
        gamma_prior=gamma_prior,
        return_xattn_info=return_xattn_info,
        q_p_override=q_p_override,
    )


def _step_kv_o1(
    model: Any,
    kv_state: StreamingKVStateO1,
    v_hat_mix: torch.Tensor,
    rst_t_dev: torch.Tensor,
    t: int,
    inv_sqrt_kv: float,
) -> torch.Tensor:
    """Strictly causal clause-by-clause O(1) 2-layer HybridKV pointer-tape update."""
    kv_h = model.kv_in(v_hat_mix)
    for li, blk in enumerate(model.kv_blocks):
        x = blk.ln1(kv_h)
        xp = torch.zeros_like(x) if t == 0 else kv_state.x_prev[li] * (~rst_t_dev).to(dtype=x.dtype).unsqueeze(-1)
        g_t = torch.sigmoid(blk.w_g(torch.cat([x, xp], dim=-1)))
        k_t = blk.wk_tape(xp)
        v_t = blk.wv_tape(x)
        q_t = blk.wq_tape(x)

        scores = torch.bmm(q_t.unsqueeze(1), kv_state.k_tape[li].transpose(-1, -2)).squeeze(1) * inv_sqrt_kv
        scores = scores + torch.log(kv_state.filled[li].clamp_min(1e-8))
        attn = torch.softmax(scores, dim=-1)
        kv_t = torch.bmm(attn.unsqueeze(1), kv_state.v_tape[li]).squeeze(1)

        w_t_kv = g_t * kv_state.ptr[li]
        w_exp = w_t_kv.unsqueeze(-1)
        kv_state.k_tape[li] = kv_state.k_tape[li] * (1.0 - w_exp) + w_exp * k_t.unsqueeze(1)
        kv_state.v_tape[li] = kv_state.v_tape[li] * (1.0 - w_exp) + w_exp * v_t.unsqueeze(1)
        kv_state.filled[li] = kv_state.filled[li] * (1.0 - w_t_kv) + w_t_kv
        kv_state.ptr[li] = (1.0 - g_t) * kv_state.ptr[li] + g_t * torch.roll(kv_state.ptr[li], shifts=1, dims=-1)
        kv_state.x_prev[li] = x

        kv_h = kv_h + blk.wo_kv(kv_t)
        kv_h = kv_h + blk.ff2(F.gelu(blk.ff1(blk.ln2(kv_h))))
    return model.kv_out(kv_h)


@torch.no_grad()
def run_o1_cabinet_1_16(
    model: Any,
    stream_tokens: torch.Tensor,
    reset_mask: torch.Tensor,
    qout_stats: dict[str, Any],
    cfg_or_arm: dict[str, Any] | str,
    arm_or_gates: str | dict[str, Any] | None = None,
    gates: dict[str, Any] | None = None,
    return_traces: bool = False,
    return_mode_entropy: bool = False,
    check_spd_steps: bool = True,
) -> dict[str, Any]:
    """Strict O(1) clause-by-clause streaming inference for G0..G6 (future_peek_max === 0.0)."""
    del return_mode_entropy
    if isinstance(cfg_or_arm, str):
        arm_name = cfg_or_arm
        gates_d = arm_or_gates if isinstance(arm_or_gates, dict) else {}
        cfg = _arm_cfg_dict(arm_name, gates_d)
    else:
        assert isinstance(arm_or_gates, str), "Expected arm_name after cfg dict"
        arm_name = arm_or_gates
        gates_d = gates if gates is not None else {}
        cfg = _arm_cfg_dict(arm_name, gates_d)
        for k_over in ("gamma", "damping", "n_iters", "k_cab"):
            if k_over in cfg_or_arm:
                cfg[k_over] = cfg_or_arm[k_over]

    dev = stream_tokens.device
    dtype = torch.float32
    b, t_len, _ = stream_tokens.shape
    k_stages = int(model.k_stages)
    k_cab = int(cfg["k_cab"])
    gamma = float(cfg["gamma"])
    damping = float(cfg["damping"])
    n_iters = int(cfg["n_iters"])
    lam_rec = float(cfg["lambda_rec"])
    beta_cos = float(cfg["beta_cos"])
    use_salience = bool(cfg["use_salience"])
    use_meta_modes = bool(cfg["use_meta_modes"])
    use_riccati = bool(cfg["use_riccati"])
    use_mid_xattn = bool(cfg["use_mid_xattn"])

    m_active = 8 if use_meta_modes else 4
    p_out = qout_stats["p_out"].to(device=dev, dtype=dtype)
    w_out_eff = get_readout_jacobian_weight(model).to(device=dev, dtype=dtype)
    w_basis = get_readout_basis(model).to(device=dev, dtype=dtype)
    proto_c = F.normalize(w_basis, p=2, dim=-1, eps=1e-6)
    sig2_8 = float(qout_stats.get("sigma2_8", 0.25))
    eye_k = torch.eye(k_stages, device=dev, dtype=dtype)
    eye_8 = torch.eye(N_STATES, device=dev, dtype=dtype)
    p_ctx = torch.zeros(k_stages, device=dev, dtype=dtype)
    p_ctx[4:6] = 1.0
    q_p_cache = None

    if use_meta_modes:
        init_anchors = model.mode_anchors.detach().to(device=dev, dtype=dtype)  # [8, 8]
    else:
        oct4 = torch.tensor(
            [
                [0.0] * k_stages,
                [0.6 if (j % 2 == 0) else -0.6 for j in range(k_stages)],
                [0.6 if ((j // 2) % 2 == 0) else -0.6 for j in range(k_stages)],
                [-0.6 if (j % 2 == 0) else 0.6 for j in range(k_stages)],
            ],
            device=dev,
            dtype=dtype,
        )
        init_anchors = torch.cat([oct4, torch.zeros_like(oct4)], dim=0)  # [8, 8]

    state = CabinetStateO1_116(
        mu_slots=init_anchors.view(1, 1, 8, k_stages).expand(b, k_cab, 8, k_stages).clone(),
        lam_slots=(gamma * eye_k).view(1, 1, 1, k_stages, k_stages).expand(b, k_cab, 4, k_stages, k_stages).clone(),
        diag_lam_modes=torch.full((b, k_cab, 8, k_stages), gamma, device=dev, dtype=dtype),
        log_w_slots=torch.zeros(b, k_cab, 8, device=dev, dtype=dtype),
        v_prev_modes=torch.zeros(b, k_cab, 8, D_STATE, device=dev, dtype=dtype),
        g_bar=torch.zeros(b, k_cab, k_stages, device=dev, dtype=dtype),
        k_ref=torch.zeros(b, k_cab, D_STATE, device=dev, dtype=dtype),
        drawer_handle=np.full((b, k_cab), -1, dtype=np.int64),
        last_seen_t=np.full((b, k_cab), -1000, dtype=np.int64),
        k_init=np.zeros((b, k_cab), dtype=bool),
        w_assoc=np.zeros((b, k_cab, k_cab), dtype=np.float64),
        it_loglik=np.zeros((b, k_cab), dtype=np.float64),
        in_it_prev=np.zeros((b,), dtype=bool),
        last_explicit_drawer=np.zeros((b,), dtype=np.int64),
        active_drawer=np.zeros((b,), dtype=np.int64),
    )

    kv_state = StreamingKVStateO1(
        x_prev=torch.zeros(2, b, D_KV, device=dev, dtype=dtype),
        k_tape=torch.zeros(2, b, M_KV, D_KV, device=dev, dtype=dtype),
        v_tape=torch.zeros(2, b, M_KV, D_KV, device=dev, dtype=dtype),
        filled=torch.zeros(2, b, M_KV, device=dev, dtype=dtype),
        ptr=torch.zeros(2, b, M_KV, device=dev, dtype=dtype),
    )
    kv_state.ptr[:, :, 0] = 1.0
    inv_sqrt_kv = 1.0 / math.sqrt(float(D_KV))
    o1_state_bytes = measure_o1_bytes_1_16(state, kv_state, b)

    base_ops = cayley_so(model.base_skew)
    gens = torch.cat([_build_torus_generators(model.torus_theta), model.root_skew - model.root_skew.transpose(-1, -2)], dim=0)

    def _reset_drawer(bi: int, d: int, hid: int) -> None:
        state.drawer_handle[bi, d] = hid
        state.mu_slots[bi, d] = init_anchors
        state.lam_slots[bi, d] = (gamma * eye_k).unsqueeze(0).expand(4, k_stages, k_stages)
        state.diag_lam_modes[bi, d].fill_(gamma)
        state.log_w_slots[bi, d].zero_()
        state.v_prev_modes[bi, d].zero_()
        state.g_bar[bi, d].zero_()
        state.k_ref[bi, d].zero_()
        state.k_init[bi, d] = False
        state.last_seen_t[bi, d] = -1000

    def _assign_drawer(bi: int, hid: int) -> int:
        for d in range(k_cab):
            if state.drawer_handle[bi, d] == hid:
                return d
        for d in range(k_cab):
            if state.drawer_handle[bi, d] < 0:
                _reset_drawer(bi, d, hid)
                return d
        if use_meta_modes:
            w_d = torch.softmax(state.log_w_slots[bi, :, :8], dim=-1)
            tr_l = (w_d.unsqueeze(-1) * state.diag_lam_modes[bi, :, :8]).sum(dim=(1, 2)).cpu().numpy()
        else:
            tr_l = torch.diagonal(state.lam_slots[bi, :, 0], dim1=-2, dim2=-1).sum(dim=-1).cpu().numpy()
        ev_d = int(np.argmin(tr_l))
        _reset_drawer(bi, ev_d, hid)
        state.w_assoc[bi, ev_d, :] = 0.0
        state.w_assoc[bi, :, ev_d] = 0.0
        return ev_d

    logits_out = np.zeros((b, t_len, N_STATES), dtype=np.float64)
    chosen_handle_trace = np.full((b, t_len), -1, dtype=np.int64) if return_traces else None
    v_hat_trace = torch.zeros(b, t_len, D_STATE, device=dev, dtype=dtype) if return_traces else None
    v_seq_trace = torch.zeros(b, t_len, D_STATE, device=dev, dtype=dtype) if return_traces else None
    wall_collisions = np.zeros((b, t_len), dtype=bool)
    reset_events = np.zeros((b, t_len), dtype=bool)
    phantom_birth_events = np.zeros((b, t_len), dtype=bool)

    v_in_prev = torch.zeros(b, D_STATE, device=dev, dtype=dtype)
    v_in_prev_modes = torch.zeros(b, m_active, D_STATE, device=dev, dtype=dtype)
    v_pred_prev = torch.zeros(b, D_STATE, device=dev, dtype=dtype)
    v_pred_prev_modes = torch.zeros(b, m_active, D_STATE, device=dev, dtype=dtype)
    u_prev_step = torch.zeros(b, D_STATE, device=dev, dtype=dtype)
    alpha_prev_step = torch.zeros(b, k_stages, device=dev, dtype=dtype)
    jac_prev = torch.zeros(b, D_STATE, k_stages, device=dev, dtype=dtype)
    jac_prev_modes = torch.zeros(b, m_active, D_STATE, k_stages, device=dev, dtype=dtype)
    hinv_prev = (eye_k / max(gamma, 1e-4)).unsqueeze(0).expand(b, k_stages, k_stages).clone()
    hinv_prev_diag = torch.full((b, m_active, k_stages), 1.0 / (gamma + damping), device=dev, dtype=dtype)
    was_it_prev = np.zeros((b,), dtype=bool)

    cond_means: list[float] = []
    cond_maxs: list[float] = []
    eig_mins: list[float] = []
    leak_fracs: list[float] = []
    mode_ents: list[float] = []
    v_obs_norms: list[float] = []
    v_hat_norms: list[float] = []
    nan_inf_count = 0
    last_mode_weights: np.ndarray | None = None
    last_mode_probs: np.ndarray | None = None
    last_mode_logits: np.ndarray | None = None

    t_start = time.perf_counter()
    for t in range(t_len):
        tok_t = stream_tokens[:, t : t + 1]
        rst_t_dev = reset_mask[:, t]
        rst_dt = rst_t_dev.detach().cpu().numpy()

        # Strictly single-clause encode_dual (future_peek_max === 0.0!)
        v_blk, u_blk = model.encode_dual(tok_t)
        v_cur_obs = v_blk[:, 0]
        u_cur_t = u_blk[:, 0]
        if v_seq_trace is not None:
            v_seq_trace[:, t] = v_cur_obs
        v_obs_norms.append(float(torch.linalg.vector_norm(v_cur_obs, dim=-1).mean().item()))

        surf_t = parse_surface_stream(tok_t.detach().cpu().numpy())
        has_obs_dt = surf_t["has_obs"][:, 0]
        has_it_dt = surf_t["has_it"][:, 0]
        prim_dt = surf_t["primary_h"][:, 0]
        chs_dt = [surf_t["clause_hs"][bi][0] for bi in range(b)]

        q_ref_t = F.normalize(0.5 * (v_cur_obs + u_cur_t), p=2, dim=-1, eps=1e-6)
        sf_t = _step_features_t(model, u_cur_t, base_ops, gens)

        # 1. Observed step t-1 -> t Bayesian likelihood + IEKF-3 update
        if t > 0:
            cont_idx = [bi for bi in range(b) if (not rst_dt[bi]) and has_obs_dt[bi]]
            if cont_idx:
                ci_t = torch.tensor(cont_idx, device=dev, dtype=torch.long)
                sf_prev = _step_features_t(model, u_prev_step[ci_t], base_ops, gens)

                if use_meta_modes:
                    # Exact M=8 discrete mode likelihood + HMM mode transition + diagonal IEKF
                    n_c = len(cont_idx)
                    d_prev_arr = [int(state.active_drawer[bi]) for bi in cont_idx]
                    dp_t = torch.tensor(d_prev_arr, device=dev, dtype=torch.long)

                    vp_m = v_pred_prev_modes[ci_t]  # [n_c, 8, 32]
                    jp_m = jac_prev_modes[ci_t]     # [n_c, 8, 32, 8]
                    err_m = v_cur_obs[ci_t].unsqueeze(1) - vp_m
                    e8_m = err_m @ p_out.T  # [n_c, 8, 8]
                    j8_m = torch.einsum("sd,bmdk->bmsk", p_out, jp_m)
                    var8_m = sig2_8 * (1.0 + torch.einsum("bmsk,bmk->bms", j8_m * j8_m, hinv_prev_diag[ci_t]))
                    maha_m = ((e8_m * e8_m) / var8_m.clamp_min(1e-6)).sum(dim=-1)  # [n_c, 8]

                    w_prev_m = torch.softmax(state.log_w_slots[ci_t, dp_t, :8], dim=-1)  # [n_c, 8]
                    maha_mix = (w_prev_m * maha_m).sum(dim=-1)  # [n_c]
                    w_irls_c = (4.0 + 8.0) / (4.0 + 8.0 * (maha_mix / 8.0))  # [n_c]

                    p_obs_c = torch.softmax(model_readout_logits(model, v_cur_obs[ci_t]), dim=-1)  # [n_c, 8]
                    p_pred_m = torch.softmax(model_readout_logits(model, vp_m), dim=-1)  # [n_c, 8, 8]
                    dot_m = (p_obs_c.unsqueeze(1) * p_pred_m).sum(dim=-1).clamp_min(1e-6)  # [n_c, 8]

                    # Tempered Bayesian log-likelihood BEFORE IEKF update
                    ell_m = w_irls_c.unsqueeze(-1) * (0.5 * torch.log(dot_m) - 0.125 * maha_m)
                    p_trans = 0.03
                    w_trans = (1.0 - p_trans) * w_prev_m + (p_trans / 8.0)
                    log_w_upd = torch.log(w_trans.clamp_min(1e-12)) + ell_m
                    log_w_upd = log_w_upd - torch.logsumexp(log_w_upd, dim=-1, keepdim=True)
                    state.log_w_slots[ci_t, dp_t, :8] = log_w_upd

                    # Precision update (Riccati diag vs cosine coherence)
                    diag_lam_cur = state.diag_lam_modes[ci_t, dp_t, :8]  # [n_c, 8, 8]
                    if use_riccati:
                        diag_lam_prior = model.riccati_diffuse_diag(
                            diag_lam_cur,
                            alpha_prev_step[ci_t].unsqueeze(1),
                            log_w=log_w_upd,
                        )
                    else:
                        g_mix = torch.einsum("bm,bmdk,bmd->bk", w_prev_m, jp_m, err_m)
                        g_hat = F.normalize(g_mix, p=2, dim=-1, eps=1e-6)
                        cos_g = (state.g_bar[ci_t, dp_t] * g_hat).sum(dim=-1)
                        lam_coh = torch.exp(-2.5 * torch.clamp(cos_g - 0.35, min=0.0))
                        diag_lam_prior = gamma + lam_coh.view(n_c, 1, 1) * (diag_lam_cur - gamma)
                        state.g_bar[ci_t, dp_t] = 0.7 * state.g_bar[ci_t, dp_t] + 0.3 * g_hat
                        reset_events[np.asarray(cont_idx), t] = (lam_coh < 0.5).cpu().numpy()

                    # Batched 3-iter diagonal IEKF across all n_c * 8 modes
                    sf_exp = {
                        k: (v.unsqueeze(1).expand(n_c, 8, *v.shape[1:]).reshape(n_c * 8, *v.shape[1:]) if k != "gens" else v)
                        for k, v in sf_prev.items()
                    }
                    vin_m = v_in_prev_modes[ci_t].reshape(n_c * 8, D_STATE)
                    vtgt_m = v_cur_obs[ci_t].unsqueeze(1).expand(n_c, 8, D_STATE).reshape(n_c * 8, D_STATE)
                    uw_m = w_irls_c.unsqueeze(1).expand(n_c, 8).reshape(n_c * 8, 1)

                    mu_cur_m = state.mu_slots[ci_t, dp_t, :8].reshape(n_c * 8, k_stages).clone()
                    mu_prior_m = mu_cur_m.clone()
                    dl_prior_f = diag_lam_prior.reshape(n_c * 8, k_stages)

                    for _ in range(n_iters):
                        vp_it, jc_it = _apply_step(model, vin_m, sf_exp, mu_cur_m, q_p_override=q_p_cache)
                        err_it = vtgt_m - vp_it
                        jtr_m = torch.einsum("ndk,nd->nk", jc_it, err_it) * uw_m
                        jtj_diag = (jc_it * jc_it).sum(dim=-2) * uw_m
                        dl_new = dl_prior_f + jtj_diag
                        rhs_m = jtr_m - dl_prior_f * (mu_cur_m - mu_prior_m)
                        delta_m = rhs_m / (dl_new + damping)
                        mu_cur_m = (mu_cur_m + delta_m).clamp(-8.0, 8.0)

                    _, jc_f = _apply_step(model, vin_m, sf_exp, mu_cur_m, q_p_override=q_p_cache)
                    dl_final = dl_prior_f + (jc_f * jc_f).sum(dim=-2) * uw_m
                    state.mu_slots[ci_t, dp_t, :8] = mu_cur_m.view(n_c, 8, k_stages)
                    state.diag_lam_modes[ci_t, dp_t, :8] = dl_final.view(n_c, 8, k_stages)

                else:
                    # 4-octant full-precision arms (G0, G1, G3, G4)
                    err_c = v_cur_obs[ci_t] - v_pred_prev[ci_t]
                    e8 = err_c @ p_out.T
                    j8 = torch.einsum("sd,bdk->bsk", p_out, jac_prev[ci_t])
                    s_mat = sig2_8 * (eye_8.unsqueeze(0) + torch.einsum("bsk,bkl,btl->bst", j8, hinv_prev[ci_t], j8))
                    sol8 = torch.linalg.solve(s_mat, e8.unsqueeze(-1)).squeeze(-1)
                    maha_vals = (e8 * sol8).sum(dim=-1).clamp_min(0.0).cpu().numpy()
                    g_hat = F.normalize(torch.einsum("bdk,bd->bk", jac_prev[ci_t], err_c), p=2, dim=-1, eps=1e-6)

                    upd_b, upd_d, upd_w = [], [], []
                    for idx_pos, bi in enumerate(cont_idx):
                        s_maha = float(maha_vals[idx_pos])
                        d_prev = int(state.active_drawer[bi])
                        if (not use_salience) and was_it_prev[bi]:
                            occ = [d for d in range(k_cab) if state.drawer_handle[bi, d] >= 0]
                            if occ:
                                occ_t = torch.tensor(occ, device=dev, dtype=torch.long)
                                best_h = state.log_w_slots[bi, occ_t, :4].argmax(dim=-1)
                                m_occ = state.mu_slots[bi, occ_t, best_h]
                                sf_occ = _step_features_t(
                                    model, u_prev_step[bi : bi + 1].expand(len(occ), -1), base_ops, gens
                                )
                                vc, jc = _apply_step(
                                    model, v_in_prev[bi : bi + 1].expand(len(occ), -1), sf_occ, m_occ, q_p_override=q_p_cache
                                )
                                ec8 = (v_cur_obs[bi : bi + 1] - vc) @ p_out.T
                                jc8 = torch.einsum("sd,odk->osk", p_out, jc)
                                l_inv = torch.linalg.solve(state.lam_slots[bi, occ_t, best_h] + damping * eye_k, eye_k.unsqueeze(0))
                                sc = sig2_8 * (eye_8.unsqueeze(0) + torch.einsum("osk,okl,otl->ost", jc8, l_inv, jc8))
                                mh = (ec8 * torch.linalg.solve(sc, ec8.unsqueeze(-1)).squeeze(-1)).sum(dim=-1).cpu().numpy()
                                for oi, d_occ in enumerate(occ):
                                    state.it_loglik[bi, d_occ] -= 0.5 * float(mh[oi])
                                d_prev = occ[int(np.argmax([state.it_loglik[bi, d_occ] for d_occ in occ]))]

                        step_w = float((4.0 + 8.0) / (4.0 + 8.0 * (s_maha / 8.0)))
                        if not use_riccati:
                            cos_g = float((state.g_bar[bi, d_prev] * g_hat[idx_pos]).sum().item())
                            lam_coh = math.exp(-2.5 * max(0.0, cos_g - 0.35))
                            lam_upd = gamma * eye_k.unsqueeze(0) + float(lam_coh) * (
                                state.lam_slots[bi, d_prev] - gamma * eye_k.unsqueeze(0)
                            )
                            state.lam_slots[bi, d_prev] = 0.5 * (lam_upd + lam_upd.transpose(-1, -2))
                            state.g_bar[bi, d_prev] = 0.7 * state.g_bar[bi, d_prev] + 0.3 * g_hat[idx_pos]
                            if lam_coh < 0.5:
                                reset_events[bi, t] = True
                        upd_b.append(bi)
                        upd_d.append(d_prev)
                        upd_w.append(step_w)

                    if upd_b:
                        ub_t = torch.tensor(upd_b, device=dev, dtype=torch.long)
                        ud_t = torch.tensor(upd_d, device=dev, dtype=torch.long)
                        uw_t = torch.tensor(upd_w, device=dev, dtype=dtype)
                        n_u = len(upd_b)

                        lam_slots_u = state.lam_slots[ub_t, ud_t]  # [n_u, 4, K, K]
                        if use_riccati:
                            # G3: Full 8x8 Riccati diffusion BEFORE active update (ZERO clamps!)
                            lam_slots_u = model.riccati_diffuse_full(
                                lam_slots_u,
                                alpha_prev_step[ub_t].unsqueeze(1).expand(n_u, 4, k_stages),
                            )

                        ub_exp = ub_t.unsqueeze(1).expand(n_u, 4).reshape(n_u * 4)
                        uw_exp = uw_t.unsqueeze(1).expand(n_u, 4).reshape(n_u * 4)
                        vin_u = v_in_prev[ub_exp]
                        vtgt_u = v_cur_obs[ub_exp]
                        sf_u = _step_features_t(model, u_prev_step[ub_exp], base_ops, gens)

                        mu_cur = state.mu_slots[ub_t, ud_t, :4].reshape(n_u * 4, k_stages).clone()
                        lam_prior = lam_slots_u.reshape(n_u * 4, k_stages, k_stages).clone()
                        mu_prior = mu_cur.clone()
                        eye_uh = eye_k.unsqueeze(0)

                        for _ in range(n_iters):
                            vp, jac = _apply_step(model, vin_u, sf_u, mu_cur, q_p_override=q_p_cache)
                            err = vtgt_u - vp
                            jw = jac * uw_exp.sqrt().view(-1, 1, 1)
                            lam_new = lam_prior + torch.einsum("ndk,ndl->nkl", jw, jw)
                            rhs = torch.einsum("ndk,nd->nk", jac * uw_exp.view(-1, 1, 1), err) - torch.bmm(
                                lam_prior, (mu_cur - mu_prior).unsqueeze(-1)
                            ).squeeze(-1)
                            delta = torch.linalg.solve(lam_new + damping * eye_uh, rhs.unsqueeze(-1)).squeeze(-1)
                            mu_cur = (mu_cur + delta).clamp(-8.0, 8.0)

                        vpf, jf = _apply_step(model, vin_u, sf_u, mu_cur, q_p_override=q_p_cache)
                        jwf = jf * uw_exp.sqrt().view(-1, 1, 1)
                        lam_f = lam_prior + torch.einsum("ndk,ndl->nkl", jwf, jwf)
                        lam_f = 0.5 * (lam_f + lam_f.transpose(-1, -2))
                        state.mu_slots[ub_t, ud_t, :4] = mu_cur.view(n_u, 4, k_stages)
                        state.lam_slots[ub_t, ud_t] = lam_f.view(n_u, 4, k_stages, k_stages)
                        res_f = ((vtgt_u - vpf) ** 2).sum(dim=-1).view(n_u, 4)
                        state.log_w_slots[ub_t, ud_t, :4] -= 0.5 * res_f / max(sig2_8, 1e-3)

        # 2. Route step t & W_assoc
        for bi in range(b):
            if has_it_dt[bi]:
                if not state.in_it_prev[bi]:
                    state.it_loglik[bi].fill(0.0)
                state.in_it_prev[bi] = True
                occ = [d for d in range(k_cab) if state.drawer_handle[bi, d] >= 0]
                if use_salience and occ:
                    occ_t = torch.tensor(occ, device=dev, dtype=torch.long)
                    cos_sims = torch.matmul(state.k_ref[bi, occ_t], q_ref_t[bi]).cpu().numpy()
                    scores = [
                        -lam_rec * float(t - state.last_seen_t[bi, d_occ]) + beta_cos * float(cos_sims[oi])
                        for oi, d_occ in enumerate(occ)
                    ]
                    d_sel = occ[int(np.argmax(scores))]
                elif (not use_salience) and (t > 0) and (not rst_dt[bi]) and occ and was_it_prev[bi]:
                    d_sel = occ[int(np.argmax([state.it_loglik[bi, d_occ] for d_occ in occ]))]
                else:
                    d_sel = int(state.last_explicit_drawer[bi])
                state.active_drawer[bi] = d_sel
                if chosen_handle_trace is not None:
                    chosen_handle_trace[bi, t] = state.drawer_handle[bi, d_sel]
            else:
                state.in_it_prev[bi] = False
                hs = chs_dt[bi]
                ds = [_assign_drawer(bi, h) for h in hs]
                if len(ds) >= 2:
                    for i in range(len(ds)):
                        for j in range(i + 1, len(ds)):
                            state.w_assoc[bi, ds[i], ds[j]] += 1.0
                            state.w_assoc[bi, ds[j], ds[i]] += 1.0
                prim_h = int(prim_dt[bi])
                if prim_h >= 0:
                    already_open = any(state.drawer_handle[bi, d] == prim_h for d in range(k_cab))
                    d_sel = _assign_drawer(bi, prim_h)
                    if not already_open:
                        phantom_birth_events[bi, t] = True
                else:
                    d_sel = int(state.last_explicit_drawer[bi])
                state.active_drawer[bi] = d_sel
                state.last_explicit_drawer[bi] = d_sel
                if chosen_handle_trace is not None:
                    chosen_handle_trace[bi, t] = state.drawer_handle[bi, d_sel]
                state.last_seen_t[bi, d_sel] = t
                if not state.k_init[bi, d_sel]:
                    state.k_ref[bi, d_sel] = q_ref_t[bi]
                    state.k_init[bi, d_sel] = True
                else:
                    state.k_ref[bi, d_sel] = F.normalize(0.7 * state.k_ref[bi, d_sel] + 0.3 * q_ref_t[bi], p=2, dim=-1, eps=1e-6)

        # 3. Reconsolidate & Predict (prediction-only midpoint bystander cross-attention on G4/G6)
        act_t = torch.tensor(state.active_drawer, device=dev, dtype=torch.long)
        b_idx = torch.arange(b, device=dev)
        obs_t = torch.tensor(has_obs_dt, device=dev, dtype=torch.bool)
        occ_mask = torch.tensor(state.drawer_handle >= 0, device=dev, dtype=torch.bool)
        self_mask = F.one_hot(act_t, num_classes=k_cab).to(dtype=torch.bool)

        w_t = torch.tensor(state.w_assoc, device=dev, dtype=dtype)[b_idx, act_t]
        w_norm = w_t / w_t.sum(dim=-1, keepdim=True).clamp_min(1.0)
        has_assoc = (w_t.sum(dim=-1) > 0).to(dtype).view(b, 1)

        if use_meta_modes:
            w_m = torch.softmax(state.log_w_slots[b_idx, act_t, :8], dim=-1)  # [B, 8]
            mu_m = state.mu_slots[b_idx, act_t, :8]                           # [B, 8, K]
            dl_m = state.diag_lam_modes[b_idx, act_t, :8]                     # [B, 8, K]
            mu_mix = torch.einsum("bm,bmk->bk", w_m, mu_m)
            dl_mix = torch.einsum("bm,bmk->bk", w_m, dl_m)

            ent_m = -(w_m * torch.log(w_m.clamp_min(1e-12))).sum(dim=-1)
            mode_ents.append(float(ent_m.mean().item()))

            # All-drawer mixtures for CI and detached G6 bystanders
            w_all = torch.softmax(state.log_w_slots[:, :, :8], dim=-1)        # [B, K_cab, 8]
            mu_all_mix = torch.einsum("bdm,bdmk->bdk", w_all, state.mu_slots[:, :, :8])
            dl_all_mix = torch.einsum("bdm,bdmk->bdk", w_all, state.diag_lam_modes[:, :, :8])

            lam_x_agg = torch.einsum("bd,bdk->bk", w_norm, dl_all_mix)
            eta_x_agg = torch.einsum("bd,bdk->bk", w_norm, dl_all_mix * mu_all_mix)
            eta_a = dl_mix * mu_mix
            lam_eff = dl_mix * (1.0 - p_ctx.view(1, k_stages)) + 0.5 * (dl_mix + lam_x_agg) * p_ctx.view(1, k_stages)
            eta_eff = eta_a * (1.0 - p_ctx.view(1, k_stages)) + 0.5 * (eta_a + eta_x_agg) * p_ctx.view(1, k_stages)
            mu_ci = eta_eff / (lam_eff + damping)
            mu_m_pred = mu_m + (mu_ci - mu_mix).unsqueeze(1) * p_ctx.view(1, 1, k_stages)
            dl_m_pred = dl_m + (lam_eff - dl_mix).unsqueeze(1) * p_ctx.view(1, 1, k_stages)

            if not use_salience:
                first_it = torch.tensor(
                    [bool(has_it_dt[bi] and (t == 0 or not was_it_prev[bi])) for bi in range(b)],
                    device=dev,
                    dtype=torch.bool,
                )
                mu_m_pred = torch.where(first_it.view(b, 1, 1), torch.zeros_like(mu_m_pred), mu_m_pred)

            if t == 0:
                v_in_m = v_cur_obs.unsqueeze(1).expand(b, 8, D_STATE)
            else:
                rst_obs_m = (obs_t | rst_t_dev).view(b, 1, 1)
                v_in_m = torch.where(rst_obs_m, v_cur_obs.unsqueeze(1).expand(b, 8, D_STATE), v_pred_prev_modes)

            bctx_m = None
            if use_mid_xattn:
                bctx_m = (
                    mu_all_mix.detach().unsqueeze(1).expand(b, 8, k_cab, k_stages).reshape(b * 8, k_cab, k_stages),
                    dl_all_mix.detach().unsqueeze(1).expand(b, 8, k_cab, k_stages).reshape(b * 8, k_cab, k_stages),
                    occ_mask.unsqueeze(1).expand(b, 8, k_cab).reshape(b * 8, k_cab),
                    self_mask.unsqueeze(1).expand(b, 8, k_cab).reshape(b * 8, k_cab),
                )
            sf_m = {
                k: (v.unsqueeze(1).expand(b, 8, *v.shape[1:]).reshape(b * 8, *v.shape[1:]) if k != "gens" else v)
                for k, v in sf_t.items()
            }
            vh_m_f, jc_m_f, leak_f = _apply_step(
                model,
                v_in_m.reshape(b * 8, D_STATE),
                sf_m,
                mu_m_pred.reshape(b * 8, k_stages),
                bystander_ctx=bctx_m,
                gamma_prior=gamma,
                return_xattn_info=True,
                q_p_override=q_p_cache,
            )
            leak_fracs.append(float(leak_f))
            vh_m = vh_m_f.view(b, 8, D_STATE)
            jc_m = jc_m_f.view(b, 8, D_STATE, k_stages)
            state.v_prev_modes[b_idx, act_t] = vh_m

            v_hat_mix = torch.einsum("bm,bmd->bd", w_m, vh_m)
            v_hat_norms.append(float(torch.linalg.vector_norm(v_hat_mix, dim=-1).mean().item()))
            if v_hat_trace is not None:
                v_hat_trace[:, t] = v_hat_mix

            hinv_m_diag = 1.0 / (dl_m_pred + damping)
            if check_spd_steps and (t % max(1, t_len // 16) == 0 or t == t_len - 1):
                if (not torch.isfinite(dl_mix).all()) or (not torch.isfinite(v_hat_mix).all()):
                    nan_inf_count += 1
                eig_min = float(dl_mix.min().item())
                conds = (dl_mix.max(dim=-1).values / dl_mix.min(dim=-1).values.clamp_min(1e-8)).cpu().numpy()
                cond_means.append(float(np.mean(conds)))
                cond_maxs.append(float(np.max(conds)))
                eig_mins.append(eig_min)

            # Single HybridKV step on mixture v_hat_mix + outcome probability space marginalization
            kv_out_t = _step_kv_o1(model, kv_state, v_hat_mix, rst_t_dev, t, inv_sqrt_kv)
            lg_op_m = model_readout_logits(model, vh_m)  # [B, 8, 8]
            mix_g_m = torch.sigmoid(model.kv_mix(vh_m))  # [B, 8, 1]
            l_raw_m = lg_op_m + mix_g_m * kv_out_t.unsqueeze(1)
            j_lg_m = torch.einsum("cd,bmdk->bmck", w_out_eff, jc_m)
            l_var_m = torch.einsum("bmck,bmk->bmc", j_lg_m * j_lg_m, hinv_m_diag).clamp_min(0.0)
            l_cal_m = mackay_pi8_logits(l_raw_m.cpu().numpy(), l_var_m.cpu().numpy())
            mx_m = l_cal_m.max(axis=-1, keepdims=True)
            ex_m = np.exp(l_cal_m - mx_m)
            probs_m = ex_m / ex_m.sum(axis=-1, keepdims=True)
            w_m_np = w_m.cpu().numpy()
            mix_probs = (w_m_np[..., None] * probs_m).sum(axis=1)
            logits_out[:, t] = np.log(np.clip(mix_probs, 1e-12, 1.0))
            if t == t_len - 1:
                last_mode_weights = w_m_np
                last_mode_probs = probs_m
                last_mode_logits = l_cal_m

            v_norm_s = F.normalize(v_hat_mix, p=2, dim=-1, eps=1e-6)
            cos_s = torch.matmul(v_norm_s, proto_c.T).max(dim=-1).values
            wall_collisions[:, t] = ((2.0 - 2.0 * cos_s).clamp_min(0.0) > 0.45).cpu().numpy()

            v_in_prev_modes = v_in_m
            v_pred_prev_modes = vh_m
            jac_prev_modes = jc_m
            hinv_prev_diag = hinv_m_diag
        else:
            oct_w = torch.softmax(state.log_w_slots[b_idx, act_t, :4], dim=-1)
            best_h = oct_w.argmax(dim=-1)
            mu_cur = torch.einsum("bh,bhk->bk", oct_w, state.mu_slots[b_idx, act_t, :4])
            lam_drawer = state.lam_slots[b_idx, act_t, best_h]
            lam_cur = lam_drawer

            lam_x_agg = torch.einsum("bd,bdkl->bkl", w_norm, state.lam_slots[:, :, 0])
            eta_x_agg = torch.einsum(
                "bd,bdk->bk",
                w_norm,
                torch.einsum("bdkl,bdl->bdk", state.lam_slots[:, :, 0], state.mu_slots[:, :, 0, :k_stages]),
            )
            p_mat = p_ctx.view(1, 1, k_stages) * p_ctx.view(1, k_stages, 1)
            lam_eff = lam_cur * (1.0 - p_mat) + 0.5 * (lam_cur + lam_x_agg) * p_mat
            eta_cur = torch.bmm(lam_cur, mu_cur.unsqueeze(-1)).squeeze(-1)
            eta_eff = eta_cur * (1.0 - p_ctx.view(1, k_stages)) + 0.5 * (eta_cur + eta_x_agg) * p_ctx.view(1, k_stages)
            mu_cur = torch.where(
                has_assoc > 0,
                torch.linalg.solve(lam_eff + damping * eye_k.unsqueeze(0), eta_eff.unsqueeze(-1)).squeeze(-1),
                mu_cur,
            )
            lam_cur = torch.where(has_assoc.unsqueeze(-1) > 0, lam_eff, lam_cur)

            if not use_salience:
                first_it = torch.tensor(
                    [bool(has_it_dt[bi] and (t == 0 or not was_it_prev[bi])) for bi in range(b)],
                    device=dev,
                    dtype=torch.bool,
                )
                mu_cur = torch.where(first_it.unsqueeze(-1), torch.zeros_like(mu_cur), mu_cur)

            if t == 0:
                v_in_t = v_cur_obs
            else:
                v_in_t = torch.where((obs_t | rst_t_dev).unsqueeze(-1), v_cur_obs, v_pred_prev)

            bctx = None
            if use_mid_xattn:
                bctx = (
                    state.mu_slots[:, :, 0, :k_stages].detach(),
                    state.lam_slots[:, :, 0].detach(),
                    occ_mask,
                    self_mask,
                )
            v_hat_t, jac_t, leak_f = _apply_step(
                model, v_in_t, sf_t, mu_cur, bystander_ctx=bctx, gamma_prior=gamma, return_xattn_info=True, q_p_override=q_p_cache
            )
            leak_fracs.append(float(leak_f))
            v_hat_norms.append(float(torch.linalg.vector_norm(v_hat_t, dim=-1).mean().item()))
            if v_hat_trace is not None:
                v_hat_trace[:, t] = v_hat_t
            hinv_t = torch.linalg.solve(lam_cur + damping * eye_k.unsqueeze(0), eye_k.unsqueeze(0))

            if check_spd_steps and (t % max(1, t_len // 16) == 0 or t == t_len - 1):
                evals = torch.linalg.eigvalsh(0.5 * (lam_drawer + lam_drawer.transpose(-1, -2)))
                if (not torch.isfinite(evals).all()) or (not torch.isfinite(v_hat_t).all()):
                    nan_inf_count += 1
                eig_min = float(evals.min().item())
                conds = (evals[:, -1] / evals[:, 0].clamp_min(1e-8)).cpu().numpy()
                cond_means.append(float(np.mean(conds)))
                cond_maxs.append(float(np.max(conds)))
                eig_mins.append(eig_min)

            lg_op_t = model_readout_logits(model, v_hat_t)
            kv_out_t = _step_kv_o1(model, kv_state, v_hat_t, rst_t_dev, t, inv_sqrt_kv)
            mix_t = torch.sigmoid(model.kv_mix(v_hat_t))
            l_raw_t = lg_op_t + mix_t * kv_out_t
            j_lg = torch.einsum("cd,bdk->bck", w_out_eff, jac_t)
            l_var_t = torch.einsum("bck,bkl,bcl->bc", j_lg, hinv_t, j_lg).clamp_min(0.0)
            logits_out[:, t] = mackay_pi8_logits(l_raw_t.cpu().numpy(), l_var_t.cpu().numpy())

            v_norm_s = F.normalize(v_hat_t, p=2, dim=-1, eps=1e-6)
            cos_s = torch.matmul(v_norm_s, proto_c.T).max(dim=-1).values
            wall_collisions[:, t] = ((2.0 - 2.0 * cos_s).clamp_min(0.0) > 0.45).cpu().numpy()

            v_in_prev = v_in_t
            v_pred_prev = v_hat_t
            jac_prev = jac_t
            hinv_prev = hinv_t

        u_prev_step = u_cur_t
        alpha_prev_step = sf_t["alpha"]
        was_it_prev = has_it_dt.copy()

    ms_per_step = (time.perf_counter() - t_start) * 1000.0 / max(t_len, 1)
    out: dict[str, Any] = {
        "logits": logits_out,
        "o1_state_bytes": o1_state_bytes,
        "cond_lambda_mean": float(np.mean(cond_means)) if cond_means else 1.0,
        "cond_lambda_max": float(np.max(cond_maxs)) if cond_maxs else 1.0,
        "min_eig_lambda": float(np.min(eig_mins)) if eig_mins else gamma,
        "nan_inf_count": int(nan_inf_count),
        "unsolved_cabinet_attn_leak_frac": float(np.max(leak_fracs)) if leak_fracs else 0.0,
        "mode_entropy_mean": float(np.mean(mode_ents)) if mode_ents else 0.0,
        "v_obs_norm_mean": float(np.mean(v_obs_norms)) if v_obs_norms else 0.0,
        "v_hat_norm_mean": float(np.mean(v_hat_norms)) if v_hat_norms else 0.0,
        "wall_collisions": wall_collisions,
        "reset_events": reset_events,
        "phantom_birth_events": phantom_birth_events,
        "ms_per_step": float(ms_per_step),
    }
    if last_mode_weights is not None:
        out["mode_weights"] = last_mode_weights
        out["mode_probs"] = last_mode_probs
        out["mode_logits"] = last_mode_logits
    if return_traces:
        out["chosen_handle_trace"] = chosen_handle_trace
        out["drawer_handle_final"] = state.drawer_handle.copy()
        out["v_hat_seq"] = v_hat_trace
        out["v_seq_obs"] = v_seq_trace
    return out


def eval_split_arm(
    model: Any,
    split_inputs: dict[str, Any],
    qout_stats: dict[str, Any],
    arm_name: str,
    gates: dict[str, Any],
    return_traces: bool = False,
) -> dict[str, Any]:
    """Unified evaluation wrapper for G0..G6 across core & extended (S5 / T=2048) suites."""
    return run_o1_cabinet_1_16(
        model,
        split_inputs["stream_tokens"],
        split_inputs["reset_mask"],
        qout_stats,
        arm_name,
        gates,
        return_traces=return_traces,
    )


def load_or_build_v116_models(
    seed: int,
    repeat: bool,
    gates: dict[str, Any],
    dev: torch.device,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]], dict[str, Any]]:
    """Load locked G0 (T4) and load-or-train G1..G6 outside git under v116_ckpt_dir."""
    ckpt_name = f"seed_{seed}_repeat.pt" if repeat else f"seed_{seed}.pt"
    v112_ckpt_path = Path(gates["v112_ckpt_dir"]) / ckpt_name
    if not v112_ckpt_path.exists():
        raise FileNotFoundError(f"Missing locked 1.12 T4 checkpoint for G0: {v112_ckpt_path}")

    g0_model = load_g0_model(v112_ckpt_path, dev)
    models_by_arm: dict[str, Any] = {"G0": g0_model}

    v116_dir = Path(gates["v116_ckpt_dir"])
    v116_dir.mkdir(parents=True, exist_ok=True)
    v116_ckpt_path = v116_dir / ckpt_name

    train_logs: dict[str, Any] = {}
    if v116_ckpt_path.exists():
        ck = torch.load(v116_ckpt_path, map_location=dev, weights_only=True)
        for arm in ARMS_1_16[1:]:
            m = build_arm_model(arm, gates, dev)
            m.load_state_dict(ck[arm])
            for p in m.parameters():
                p.requires_grad_(False)
            m.eval()
            models_by_arm[arm] = m
    else:
        suite = build_stress_suite(seed)
        save_blob: dict[str, Any] = {}
        for idx, arm in enumerate(ARMS_1_16[1:], start=1):
            m = build_arm_model(arm, gates, dev)
            tr_log = train_arm_1_16(m, arm, suite, seed, 800 + idx, gates)
            for p in m.parameters():
                p.requires_grad_(False)
            m.eval()
            models_by_arm[arm] = m
            train_logs[arm] = tr_log
            save_blob[arm] = {k: v.detach().cpu() for k, v in m.state_dict().items()}
            torch.cuda.empty_cache()
        torch.save(save_blob, v116_ckpt_path)

    params_by_arm: dict[str, Any] = {}
    qout_by_arm: dict[str, dict[str, Any]] = {}
    g1_jac_diffs: dict[str, float] = {}
    for arm in ARMS_1_16:
        m = models_by_arm[arm]
        params_by_arm[arm] = assert_model_parity(
            m,
            arm,
            tuple(gates["param_band_non_emb"]),
            int(gates["min_d_ff"]),
            int(gates["min_d_ff_kv"]),
        )
        qout_by_arm[arm] = calibrate_qout_for_model(m)
        if getattr(m, "use_endomorphic", False):
            g1_jac_diffs[arm] = verify_g1_jacobian_fd(m, dev)

    info = {
        "v112_ckpt_path": str(v112_ckpt_path),
        "v116_ckpt_path": str(v116_ckpt_path),
        "params_by_arm": params_by_arm,
        "train_logs": train_logs,
        "g1_jac_diffs": g1_jac_diffs,
    }
    return models_by_arm, qout_by_arm, info
