"""Stage 1.14:2 Strict O(1) Streaming Cabinet (CabinetStateO1) & Filters F0..F6:
- F0: Standing N7 champion control
- F1: N7 + Salience coreference (k_ref, last_seen_t)
- F2: N7 + Sherman-Morrison Cognitive-Dissonance Subspace Reorientation (#1)
- F3: N7 + Manifold-Gated Octant Outcome Voting (#2)
- F4: N7 + 2-Step Non-Commutative Lag Linearization (#3)
- F5: F1 + F2 synergy
- F6 (N9): F1 + F2 + F3 + F4 unified filter
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from imm_v1_11_1_stress.managers import parse_surface_stream
from imm_v1_11_1_stress.models import D_STATE, N_STATES
from imm_v1_12_tournament.managers_1_12 import config_flags, mackay_pi8_logits
from imm_v1_12_tournament.trunks_1_12 import AffineMonoidNapkinModel
from imm_v1_14_native.trunks_1_14_3 import _BaseNativeTrunk114

FILTERS_1_14_2: tuple[str, ...] = ("F0", "F1", "F2", "F3", "F4", "F5", "F6")


@dataclass
class CabinetStateO1:
    """Fixed-size O(1) streaming cabinet allocated ONCE at t=0 (zero growing lists)."""

    mu_slots: torch.Tensor          # [B, K_cab, 4, K]
    lam_slots: torch.Tensor         # [B, K_cab, 4, K, K]
    oct_loglik: torch.Tensor        # [B, K_cab, 4]
    g_bar: torch.Tensor             # [B, K_cab, K]
    k_ref: torch.Tensor             # [B, K_cab, 32]
    drawer_handle: np.ndarray       # [B, K_cab] int64
    last_seen_t: np.ndarray         # [B, K_cab] int64
    k_init: np.ndarray              # [B, K_cab] bool
    w_assoc: np.ndarray             # [B, K_cab, K_cab] float64
    v_prev_lag: torch.Tensor        # [B, K_cab, 32]
    u_prev_lag: torch.Tensor        # [B, K_cab, 32]
    has_prev_lag: np.ndarray        # [B, K_cab] bool
    w_irls_prev1: np.ndarray        # [B, K_cab] float32
    w_irls_prev2: np.ndarray        # [B, K_cab] float32
    w_haz_prev1: np.ndarray         # [B, K_cab] float32
    w_haz_prev2: np.ndarray         # [B, K_cab] float32
    haz_updated_step: np.ndarray    # [B] bool
    prod_surv: np.ndarray           # [B] float32
    q_ticket: torch.Tensor          # [B, 32]
    it_loglik: np.ndarray           # [B, K_cab] float64
    in_it_prev: np.ndarray          # [B] bool
    last_explicit_drawer: np.ndarray  # [B] int64
    active_drawer: np.ndarray       # [B] int64


def measure_cabinet_bytes(state: CabinetStateO1) -> int:
    """Measure exact allocated O(1) memory footprint in bytes (invariant wrt T)."""
    total = 0
    for val in state.__dict__.values():
        if isinstance(val, torch.Tensor):
            total += int(val.numel() * val.element_size())
        elif isinstance(val, np.ndarray):
            total += int(val.nbytes)
    return total


def filter_flags_1_14(flt_name: str, gates: dict[str, Any]) -> dict[str, Any]:
    """Build filter configuration dictionary for F0..F6 on top of N7 control."""
    base_cfg = {
        "gamma": float(gates.get("gamma_prior", 0.3)),
        "damping": float(gates.get("damping", 0.02)),
        "n_iters": int(gates.get("iekf_iters", 3)),
        "n_starts": 4,
        "k_cab": int(gates.get("k_cab", 8)),
        "t_val": 1.0,
        "kappa": 0.5,
        "gamma_recon": 1.0,
    }
    cfg = config_flags("N7", base_cfg)
    cfg.update({
        "cfg_name": flt_name,
        "use_salience_coref": False,
        "use_sherman_morrison": False,
        "use_manifold_vote": False,
        "use_lag_2step": False,
        "lambda_rec": float(gates.get("lambda_rec", 0.50)),
        "beta_cos": float(gates.get("beta_cos", 0.30)),
        "beta_cd": float(gates.get("beta_cd", 0.50)),
        "tau_cd": float(gates.get("tau_cd", 3.0)),
        "gamma_max_cd": float(gates.get("gamma_max_cd", 0.85)),
        "lam0_cd": float(gates.get("lam0_cd", 0.05)),
        "beta_man": float(gates.get("beta_man", 2.0)),
        "lambda_lag": float(gates.get("lambda_lag", 0.35)),
    })
    if flt_name == "F0":
        return cfg
    if flt_name == "F1":
        cfg["use_salience_coref"] = True
    elif flt_name == "F2":
        cfg["use_sherman_morrison"] = True
    elif flt_name == "F3":
        cfg["use_manifold_vote"] = True
    elif flt_name == "F4":
        cfg["use_lag_2step"] = True
    elif flt_name == "F5":
        cfg["use_salience_coref"] = True
        cfg["use_sherman_morrison"] = True
    elif flt_name == "F6":
        cfg["use_salience_coref"] = True
        cfg["use_sherman_morrison"] = True
        cfg["use_manifold_vote"] = True
        cfg["use_lag_2step"] = True
    else:
        raise ValueError(f"Unknown 1.14 filter: {flt_name}")
    return cfg


@torch.no_grad()
def precompute_trunk_cache_114(model: Any, inputs: dict[str, Any]) -> dict[str, Any]:
    """Precompute strictly causal per-clause features and surface cues."""
    stream_tokens = inputs["stream_tokens"]
    v_seq, u_seq = model.encode_dual(stream_tokens)
    surf = parse_surface_stream(stream_tokens.cpu().numpy())
    q_ref = F.normalize(0.5 * (v_seq + u_seq), p=2, dim=-1, eps=1e-6)
    out: dict[str, Any] = {
        "v_seq": v_seq,
        "u_seq": u_seq,
        "q_ref": q_ref,
        "surf": surf,
        "reset_cpu": inputs["reset_mask"].detach().cpu().numpy(),
    }
    if isinstance(model, (AffineMonoidNapkinModel, _BaseNativeTrunk114)):
        out.update(model.step_features(u_seq))
    else:
        raise TypeError(type(model))
    return out


def _apply_trunk_step_114(
    model: Any,
    v_in: torch.Tensor,
    m: torch.Tensor,
    cached: dict[str, Any],
    t: int,
    b_idx: torch.Tensor | None = None,
    return_rho: bool = False,
) -> tuple[torch.Tensor, ...]:
    sl = slice(None) if b_idx is None else b_idx
    v0 = torch.bmm(cached["a0"][sl, t], v_in.unsqueeze(-1)).squeeze(-1)
    if isinstance(model, AffineMonoidNapkinModel):
        vh, jac = model.apply_monoid_and_jacobian(
            v0, cached["alpha"][sl, t], cached["erase_g"][sl, t], cached["p_anc"][sl, t], m, cached["gens"]
        )
        if return_rho:
            th_m = torch.tanh(m)
            rho = cached["erase_g"][sl, t] * (th_m * th_m)
            return v0, vh, jac, rho
        return v0, vh, jac
    if isinstance(model, _BaseNativeTrunk114):
        c_cb = cached.get("c_cb")
        p_cb = cached.get("p_cb")
        res = model.apply_monoid_and_jacobian(
            v0, cached["alpha"][sl, t], cached["erase_g"][sl, t], cached["p_anc"][sl, t], m, cached["gens"],
            c_cb=c_cb[sl, t] if c_cb is not None else None,
            p_cb=p_cb[sl, t] if p_cb is not None else None,
            compute_jac=True,
            return_rho=return_rho,
        )
        return (v0, *res)
    raise TypeError(type(model))


def _apply_step_from_u(
    model: Any,
    v_in: torch.Tensor,
    u_step: torch.Tensor,
    m: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    sf = model.step_features(u_step)
    v0 = torch.bmm(sf["a0"], v_in.unsqueeze(-1)).squeeze(-1)
    if isinstance(model, AffineMonoidNapkinModel):
        return model.apply_monoid_and_jacobian(v0, sf["alpha"], sf["erase_g"], sf["p_anc"], m, sf["gens"])
    return model.apply_monoid_and_jacobian(
        v0, sf["alpha"], sf["erase_g"], sf["p_anc"], m, sf["gens"],
        c_cb=sf.get("c_cb"), p_cb=sf.get("p_cb"), compute_jac=True,
    )


def _step_affine_from_cached(
    model: Any,
    m: torch.Tensor,
    cached: dict[str, Any],
    t: int,
    b_idx: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    if isinstance(model, _BaseNativeTrunk114):
        c_cb, p_cb = cached.get("c_cb"), cached.get("p_cb")
        return model.step_affine_mats(
            cached["a0"][b_idx, t], cached["alpha"][b_idx, t], cached["erase_g"][b_idx, t],
            cached["p_anc"][b_idx, t], m, cached["gens"],
            c_cb=c_cb[b_idx, t] if c_cb is not None else None,
            p_cb=p_cb[b_idx, t] if p_cb is not None else None,
        )
    # T4 AffineMonoidNapkinModel exact affine matrix
    a_mat = cached["a0"][b_idx, t].clone()
    n = a_mat.shape[0]
    b_vec = a_mat.new_zeros(n, D_STATE)
    al_f = cached["alpha"][b_idx, t]
    eg_f = cached["erase_g"][b_idx, t]
    pa_f = cached["p_anc"][b_idx, t]
    gens = cached["gens"]
    theta = al_f * m
    r_torus = model._torus_rot_mats(theta[:, :4])
    skew_r = (theta[:, 4:].unsqueeze(-1).unsqueeze(-1) * gens[4:].unsqueeze(0)).reshape(n * 4, D_STATE, D_STATE)
    r_roots = torch.matrix_exp(skew_r).view(n, 4, D_STATE, D_STATE)
    r_all = torch.cat([r_torus, r_roots], dim=1)
    th_m = torch.tanh(m)
    rho_all = eg_f * (th_m * th_m)
    for k in range(model.k_stages):
        rh = rho_all[:, k].view(n, 1, 1)
        a_mat = (1.0 - rh) * torch.bmm(r_all[:, k], a_mat)
        b_vec = (1.0 - rh.squeeze(-1)) * torch.bmm(r_all[:, k], b_vec.unsqueeze(-1)).squeeze(-1) + rho_all[:, k : k + 1] * pa_f[:, k]
    return a_mat, b_vec


@torch.no_grad()
def run_o1_streaming_114(
    model: Any,
    inputs: dict[str, Any],
    qout_stats: dict[str, Any],
    cfg: dict[str, Any],
    cache: dict[str, Any] | None = None,
    track_state_bytes: bool = False,
    return_hazard_traces: bool = False,
    return_maha: bool = False,
) -> dict[str, Any]:
    """Run strict O(1) CabinetStateO1 streaming IEKF-3 over F0..F6 across U0..U5."""
    stream_tokens = inputs["stream_tokens"]
    reset_mask = inputs["reset_mask"]
    dev = stream_tokens.device
    dtype = torch.float32
    b, t_len, _ = stream_tokens.shape
    k_stages = int(model.k_stages)
    k_cab = int(cfg.get("k_cab", 8))

    if cache is None:
        cache = precompute_trunk_cache_114(model, inputs)

    v_seq = cache["v_seq"]
    u_seq = cache["u_seq"]
    q_ref = cache["q_ref"]
    surf = cache["surf"]
    has_obs = surf["has_obs"]
    has_it = surf["has_it"]
    primary_h = surf["primary_h"]
    clause_hs = surf["clause_hs"]
    reset_cpu = cache["reset_cpu"]

    gamma = float(cfg.get("gamma", 0.3))
    damping = float(cfg.get("damping", 0.02))
    n_iekf_iters = int(cfg.get("n_iters", 3))
    use_dir_route = bool(cfg.get("use_dirichlet_route", True))
    use_mackay = bool(cfg.get("use_mackay", True))
    use_student_ci = bool(cfg.get("use_student_ci", True))
    use_kv_head = bool(cfg.get("use_kv_head", True))

    use_salience = bool(cfg.get("use_salience_coref", False))
    use_sm = bool(cfg.get("use_sherman_morrison", False))
    use_man = bool(cfg.get("use_manifold_vote", False))
    use_lag = bool(cfg.get("use_lag_2step", False))

    lam_rec = float(cfg.get("lambda_rec", 0.50))
    beta_cos = float(cfg.get("beta_cos", 0.30))
    beta_cd = float(cfg.get("beta_cd", 0.50))
    tau_cd = float(cfg.get("tau_cd", 3.0))
    gamma_max_cd = float(cfg.get("gamma_max_cd", 0.85))
    lam0_cd = float(cfg.get("lam0_cd", 0.05))
    beta_man = float(cfg.get("beta_man", 2.0))
    lambda_lag = float(cfg.get("lambda_lag", 0.35))

    p_out = qout_stats["p_out"].to(device=dev, dtype=dtype)
    w_out = model.readout.weight.detach().to(dtype=dtype)
    proto_c = F.normalize(w_out, p=2, dim=-1, eps=1e-6)  # [8, 32]
    sig2_8 = float(qout_stats["sigma2_8"])
    val_maha_scale = max(1.0, float(qout_stats.get("val_maha_scale", 1.0)))
    maha_trace: list[float] = []
    eye_k = torch.eye(k_stages, device=dev, dtype=dtype)
    eye_8 = torch.eye(N_STATES, device=dev, dtype=dtype)
    p_ctx = torch.zeros(k_stages, device=dev, dtype=dtype)
    p_ctx[4:6] = 1.0
    tr_lam0 = max(gamma * float(k_stages), 1e-6)

    n_hyp = 4
    oct_init = torch.tensor(
        [
            [0.0] * k_stages,
            [0.6 if (j % 2 == 0) else -0.6 for j in range(k_stages)],
            [0.6 if ((j // 2) % 2 == 0) else -0.6 for j in range(k_stages)],
            [-0.6 if (j % 2 == 0) else 0.6 for j in range(k_stages)],
        ],
        device=dev, dtype=dtype,
    )

    state = CabinetStateO1(
        mu_slots=oct_init.view(1, 1, n_hyp, k_stages).expand(b, k_cab, n_hyp, k_stages).clone(),
        lam_slots=(gamma * eye_k).view(1, 1, 1, k_stages, k_stages).expand(b, k_cab, n_hyp, k_stages, k_stages).clone(),
        oct_loglik=torch.zeros(b, k_cab, n_hyp, device=dev, dtype=dtype),
        g_bar=torch.zeros(b, k_cab, k_stages, device=dev, dtype=dtype),
        k_ref=torch.zeros(b, k_cab, D_STATE, device=dev, dtype=dtype),
        drawer_handle=np.full((b, k_cab), -1, dtype=np.int64),
        last_seen_t=np.full((b, k_cab), -1000, dtype=np.int64),
        k_init=np.zeros((b, k_cab), dtype=bool),
        w_assoc=np.zeros((b, k_cab, k_cab), dtype=np.float64),
        v_prev_lag=torch.zeros(b, k_cab, D_STATE, device=dev, dtype=dtype),
        u_prev_lag=torch.zeros(b, k_cab, D_STATE, device=dev, dtype=dtype),
        has_prev_lag=np.zeros((b, k_cab), dtype=bool),
        w_irls_prev1=np.ones((b, k_cab), dtype=np.float32),
        w_irls_prev2=np.ones((b, k_cab), dtype=np.float32),
        w_haz_prev1=np.ones((b, k_cab), dtype=np.float32),
        w_haz_prev2=np.ones((b, k_cab), dtype=np.float32),
        haz_updated_step=np.zeros((b,), dtype=bool),
        prod_surv=np.ones((b,), dtype=np.float32),
        q_ticket=torch.zeros(b, D_STATE, device=dev, dtype=dtype),
        it_loglik=np.zeros((b, k_cab), dtype=np.float64),
        in_it_prev=np.zeros((b,), dtype=bool),
        last_explicit_drawer=np.zeros((b,), dtype=np.int64),
        active_drawer=np.zeros((b,), dtype=np.int64),
    )

    reset_events = np.zeros((b, t_len), dtype=bool)
    phantom_birth_events = np.zeros((b, t_len), dtype=bool)
    chosen_handle_trace = np.full((b, t_len), -1, dtype=np.int64)
    wall_collisions = np.zeros((b, t_len), dtype=bool)

    v_hat_seq = torch.zeros(b, t_len, D_STATE, device=dev, dtype=dtype)
    logits_op = torch.zeros(b, t_len, N_STATES, device=dev, dtype=dtype)
    dir_var = torch.zeros(b, t_len, device=dev, dtype=dtype)
    logit_var = torch.zeros(b, t_len, N_STATES, device=dev, dtype=dtype)

    if use_man:
        v_hat_oct_seq = torch.zeros(b, n_hyp, t_len, D_STATE, device=dev, dtype=dtype)
        logits_op_oct = torch.zeros(b, n_hyp, t_len, N_STATES, device=dev, dtype=dtype)
        logit_var_oct = torch.zeros(b, n_hyp, t_len, N_STATES, device=dev, dtype=dtype)
        w_tilde_seq = torch.zeros(b, t_len, n_hyp, device=dev, dtype=dtype)
    else:
        v_hat_oct_seq = None
        logits_op_oct = None
        logit_var_oct = None
        w_tilde_seq = None

    if return_hazard_traces:
        h_fliplock_tr = np.zeros((b, t_len), dtype=np.float32)
        h_amnesia_tr = np.zeros((b, t_len), dtype=np.float32)
        h_octant_split_tr = np.zeros((b, t_len), dtype=np.float32)
    else:
        h_fliplock_tr = h_amnesia_tr = h_octant_split_tr = None

    v_in_prev = torch.zeros(b, D_STATE, device=dev, dtype=dtype)
    v_pred_prev = torch.zeros(b, D_STATE, device=dev, dtype=dtype)
    jac_prev = torch.zeros(b, D_STATE, k_stages, device=dev, dtype=dtype)
    hinv_prev = (eye_k / max(gamma, 1e-4)).unsqueeze(0).expand(b, k_stages, k_stages).clone()
    has_ticket = isinstance(model, _BaseNativeTrunk114) and model.use_coord_erase
    ticket_norms = []

    def _reset_drawer(bi: int, d: int, hid: int) -> None:
        state.drawer_handle[bi, d] = hid
        state.mu_slots[bi, d] = oct_init
        state.lam_slots[bi, d] = (gamma * eye_k).unsqueeze(0).expand(n_hyp, k_stages, k_stages)
        state.oct_loglik[bi, d].zero_()
        state.g_bar[bi, d].zero_()
        state.k_ref[bi, d].zero_()
        state.k_init[bi, d] = False
        state.last_seen_t[bi, d] = -1000
        state.has_prev_lag[bi, d] = False
        state.w_irls_prev1[bi, d] = 1.0
        state.w_irls_prev2[bi, d] = 1.0
        state.w_haz_prev1[bi, d] = 1.0
        state.w_haz_prev2[bi, d] = 1.0

    def _assign_drawer(bi: int, hid: int) -> int:
        for d in range(k_cab):
            if state.drawer_handle[bi, d] == hid:
                return d
        for d in range(k_cab):
            if state.drawer_handle[bi, d] < 0:
                _reset_drawer(bi, d, hid)
                return d
        tr_l = torch.diagonal(state.lam_slots[bi, :, 0], dim1=-2, dim2=-1).sum(dim=-1).cpu().numpy()
        ev_d = int(np.argmin(tr_l))
        _reset_drawer(bi, ev_d, hid)
        state.w_assoc[bi, ev_d, :] = 0.0
        state.w_assoc[bi, :, ev_d] = 0.0
        return ev_d

    for t in range(t_len):
        state.haz_updated_step.fill(False)
        # Reset lag chain on episode boundaries
        for bi in range(b):
            if reset_cpu[bi, t]:
                state.has_prev_lag[bi, :] = False

        # 1. O(1) IEKF-3 absorption of transition t-1 -> t
        if t > 0:
            cont_idx = [bi for bi in range(b) if (not reset_cpu[bi, t]) and has_obs[bi, t]]
            if cont_idx:
                ci_t = torch.tensor(cont_idx, device=dev, dtype=torch.long)
                err_c = v_seq[ci_t, t] - v_pred_prev[ci_t]
                e8 = err_c @ p_out.T
                j8 = torch.einsum("sd,bdk->bsk", p_out, jac_prev[ci_t])
                s_mat = sig2_8 * (eye_8.unsqueeze(0) + torch.einsum("bsk,bkl,btl->bst", j8, hinv_prev[ci_t], j8))
                sol8 = torch.linalg.solve(s_mat, e8.unsqueeze(-1)).squeeze(-1)
                maha_vals = (e8 * sol8).sum(dim=-1).clamp_min(0.0).cpu().numpy()
                g_step = torch.einsum("bdk,bd->bk", jac_prev[ci_t], err_c)
                g_hat = F.normalize(g_step, p=2, dim=-1, eps=1e-6)
            else:
                maha_vals = np.zeros((0,))
                g_hat = torch.zeros((0, k_stages), device=dev)

            upd_b, upd_d, upd_w = [], [], []
            for idx_pos, bi in enumerate(cont_idx):
                s_maha = float(maha_vals[idx_pos])
                if return_maha:
                    maha_trace.append(s_maha)
                d_prev = int(state.active_drawer[bi])

                if (not use_salience) and has_it[bi, t - 1] and use_dir_route:
                    occ = [d for d in range(k_cab) if state.drawer_handle[bi, d] >= 0]
                    if occ:
                        occ_t = torch.tensor(occ, device=dev, dtype=torch.long)
                        best_h = state.oct_loglik[bi, occ_t].argmax(dim=-1)
                        m_occ = state.mu_slots[bi, occ_t, best_h]
                        _, vc, jc = _apply_trunk_step_114(
                            model, v_in_prev[bi : bi + 1].expand(len(occ), -1), m_occ, cache, t - 1,
                            b_idx=torch.full((len(occ),), bi, device=dev, dtype=torch.long),
                        )
                        ec8 = (v_seq[bi : bi + 1, t] - vc) @ p_out.T
                        jc8 = torch.einsum("sd,odk->osk", p_out, jc)
                        l_inv = torch.linalg.solve(state.lam_slots[bi, occ_t, best_h] + damping * eye_k, eye_k.unsqueeze(0))
                        sc = sig2_8 * (eye_8.unsqueeze(0) + torch.einsum("osk,okl,otl->ost", jc8, l_inv, jc8))
                        solc = torch.linalg.solve(sc, ec8.unsqueeze(-1)).squeeze(-1)
                        mh = (ec8 * solc).sum(dim=-1).cpu().numpy()
                        for oi, d_occ in enumerate(occ):
                            state.it_loglik[bi, d_occ] -= 0.5 * float(mh[oi])
                        d_prev = occ[int(np.argmax([state.it_loglik[bi, d_occ] for d_occ in occ]))]

                nu = 4.0
                w_irls = float((nu + 8.0) / (nu + 8.0 * (s_maha / 8.0)))
                w_haz = min(1.0, float((nu + 8.0) / (nu + 8.0 * ((s_maha / val_maha_scale) / 8.0))))

                if use_sm:
                    # #1 Sherman-Morrison Cognitive-Dissonance Subspace Reorientation (calibrated w_haz)
                    tr_cur = float(torch.diagonal(state.lam_slots[bi, d_prev, 0], dim1=-2, dim2=-1).sum().item())
                    h_flip = (tr_cur / tr_lam0) * (1.0 - w_haz) * (1.0 - float(state.w_haz_prev1[bi, d_prev]))
                    gamma_cd = gamma_max_cd * (1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, beta_cd * (h_flip - tau_cd))))))
                    if gamma_cd > 1e-4:
                        u_h = g_hat[idx_pos]  # [K]
                        lam_oct = state.lam_slots[bi, d_prev]  # [4, K, K]
                        lu = torch.matmul(lam_oct, u_h)  # [4, K]
                        denom = torch.matmul(lu, u_h) + lam0_cd  # [4]
                        rank1 = torch.einsum("ok,ol->okl", lu, lu) / denom.view(n_hyp, 1, 1)
                        lam_new_sm = lam_oct - gamma_cd * rank1
                        state.lam_slots[bi, d_prev] = 0.5 * (lam_new_sm + lam_new_sm.transpose(-1, -2))
                        state.oct_loglik[bi, d_prev] = state.oct_loglik[bi, d_prev] * (1.0 - 0.5 * gamma_cd)
                    if gamma_cd > 0.5:
                        reset_events[bi, t] = True
                    step_w = max(w_irls, gamma_cd)
                else:
                    step_w = w_irls
                    if use_student_ci:
                        cos_g = float((state.g_bar[bi, d_prev] * g_hat[idx_pos]).sum().item())
                        lam_coh = math.exp(-2.5 * max(0.0, cos_g - 0.35))
                        state.lam_slots[bi, d_prev] = gamma * eye_k.unsqueeze(0) + float(lam_coh) * (
                            state.lam_slots[bi, d_prev] - gamma * eye_k.unsqueeze(0)
                        )
                        state.g_bar[bi, d_prev] = 0.7 * state.g_bar[bi, d_prev] + 0.3 * g_hat[idx_pos]
                        if lam_coh < 0.5:
                            reset_events[bi, t] = True

                state.w_irls_prev2[bi, d_prev] = state.w_irls_prev1[bi, d_prev]
                state.w_irls_prev1[bi, d_prev] = w_irls
                state.w_haz_prev2[bi, d_prev] = state.w_haz_prev1[bi, d_prev]
                state.w_haz_prev1[bi, d_prev] = w_haz
                state.haz_updated_step[bi] = True

                upd_b.append(bi)
                upd_d.append(d_prev)
                upd_w.append(step_w)

            if upd_b:
                ub_t = torch.tensor(upd_b, device=dev, dtype=torch.long)
                ud_t = torch.tensor(upd_d, device=dev, dtype=torch.long)
                uw_t = torch.tensor(upd_w, device=dev, dtype=dtype)
                n_u = len(upd_b)

                ub_exp = ub_t.unsqueeze(1).expand(n_u, n_hyp).reshape(n_u * n_hyp)
                uw_exp = uw_t.unsqueeze(1).expand(n_u, n_hyp).reshape(n_u * n_hyp)
                vin_u = v_in_prev[ub_exp]
                vtgt_u = v_seq[ub_exp, t]

                if use_lag:
                    has_lag_np = state.has_prev_lag[np.asarray(upd_b), np.asarray(upd_d)]
                    lag_mask = torch.tensor(has_lag_np, device=dev, dtype=torch.bool).unsqueeze(1).expand(n_u, n_hyp).reshape(n_u * n_hyp)
                    v_lag_u = state.v_prev_lag[ub_t, ud_t].unsqueeze(1).expand(n_u, n_hyp, D_STATE).reshape(n_u * n_hyp, D_STATE)
                    u_lag_u = state.u_prev_lag[ub_t, ud_t].unsqueeze(1).expand(n_u, n_hyp, D_STATE).reshape(n_u * n_hyp, D_STATE)
                else:
                    lag_mask = v_lag_u = u_lag_u = None

                mu_cur = state.mu_slots[ub_t, ud_t].reshape(n_u * n_hyp, k_stages).clone()
                lam_prior = state.lam_slots[ub_t, ud_t].reshape(n_u * n_hyp, k_stages, k_stages).clone()
                mu_prior = mu_cur.clone()
                eye_uh = eye_k.unsqueeze(0)

                for _ in range(n_iekf_iters):
                    _, vp, jac = _apply_trunk_step_114(model, vin_u, mu_cur, cache, t - 1, b_idx=ub_exp)
                    err = vtgt_u - vp
                    jw = jac * uw_exp.sqrt().view(-1, 1, 1)
                    jtj = torch.einsum("ndk,ndl->nkl", jw, jw)
                    jtr = torch.einsum("ndk,nd->nk", jac * uw_exp.view(-1, 1, 1), err)

                    if use_lag and lag_mask is not None and lag_mask.any():
                        idx_l = torch.where(lag_mask)[0]
                        mu_l = mu_cur[idx_l]
                        v1_l, jac1_l = _apply_step_from_u(model, v_lag_u[idx_l], u_lag_u[idx_l], mu_l)
                        a2_l, _ = _step_affine_from_cached(model, mu_l, cache, t - 1, ub_exp[idx_l])
                        _, v2_l, jac2_l = _apply_trunk_step_114(model, v1_l, mu_l, cache, t - 1, b_idx=ub_exp[idx_l])
                        j_2step = jac2_l + torch.bmm(a2_l, jac1_l)
                        e_2step = vtgt_u[idx_l] - v2_l
                        jtj[idx_l] = jtj[idx_l] + lambda_lag * torch.einsum("ndk,ndl->nkl", j_2step, j_2step)
                        jtr[idx_l] = jtr[idx_l] + lambda_lag * torch.einsum("ndk,nd->nk", j_2step, e_2step)

                    lam_new = lam_prior + jtj
                    rhs = jtr - torch.bmm(lam_prior, (mu_cur - mu_prior).unsqueeze(-1)).squeeze(-1)
                    delta = torch.linalg.solve(lam_new + damping * eye_uh, rhs.unsqueeze(-1)).squeeze(-1)
                    mu_cur = (mu_cur + delta).clamp(-8.0, 8.0)

                _, vp_f, jac_f = _apply_trunk_step_114(model, vin_u, mu_cur, cache, t - 1, b_idx=ub_exp)
                jw_f = jac_f * uw_exp.sqrt().view(-1, 1, 1)
                lam_final = lam_prior + torch.einsum("ndk,ndl->nkl", jw_f, jw_f)
                state.mu_slots[ub_t, ud_t] = mu_cur.view(n_u, n_hyp, k_stages)
                state.lam_slots[ub_t, ud_t] = lam_final.view(n_u, n_hyp, k_stages, k_stages)
                res_f = ((vtgt_u - vp_f) ** 2).sum(dim=-1).view(n_u, n_hyp)
                state.oct_loglik[ub_t, ud_t] -= 0.5 * res_f / max(sig2_8, 1e-3)

                # Update 2-step lag memory on continuous observed drawer
                for ip_l, (bi_l, dl) in enumerate(zip(upd_b, upd_d)):
                    state.v_prev_lag[bi_l, dl] = v_in_prev[bi_l]
                    state.u_prev_lag[bi_l, dl] = u_seq[bi_l, t - 1]
                    state.has_prev_lag[bi_l, dl] = True

        # 2. Route step t & W_assoc
        for bi in range(b):
            if has_it[bi, t]:
                if not state.in_it_prev[bi]:
                    state.it_loglik[bi].fill(0.0)
                state.in_it_prev[bi] = True
                occ = [d for d in range(k_cab) if state.drawer_handle[bi, d] >= 0]
                if use_salience and occ:
                    occ_t = torch.tensor(occ, device=dev, dtype=torch.long)
                    cos_sims = torch.matmul(state.k_ref[bi, occ_t], q_ref[bi, t]).cpu().numpy()
                    scores = [
                        -lam_rec * float(t - state.last_seen_t[bi, d_occ]) + beta_cos * float(cos_sims[oi])
                        for oi, d_occ in enumerate(occ)
                    ]
                    d_sel = occ[int(np.argmax(scores))]
                elif (not use_salience) and use_dir_route and (t > 0) and (not reset_cpu[bi, t]) and occ and has_it[bi, t - 1]:
                    d_sel = occ[int(np.argmax([state.it_loglik[bi, d_occ] for d_occ in occ]))]
                else:
                    d_sel = int(state.last_explicit_drawer[bi])
                state.active_drawer[bi] = d_sel
                chosen_handle_trace[bi, t] = state.drawer_handle[bi, d_sel]
            else:
                state.in_it_prev[bi] = False
                hs = clause_hs[bi][t]
                ds = [_assign_drawer(bi, h) for h in hs]
                if len(ds) >= 2:
                    for i in range(len(ds)):
                        for j in range(i + 1, len(ds)):
                            state.w_assoc[bi, ds[i], ds[j]] += 1.0
                            state.w_assoc[bi, ds[j], ds[i]] += 1.0
                prim_h = int(primary_h[bi, t])
                d_sel = _assign_drawer(bi, prim_h) if prim_h >= 0 else int(state.last_explicit_drawer[bi])
                state.active_drawer[bi] = d_sel
                state.last_explicit_drawer[bi] = d_sel
                chosen_handle_trace[bi, t] = state.drawer_handle[bi, d_sel]
                state.last_seen_t[bi, d_sel] = t
                if not state.k_init[bi, d_sel]:
                    state.k_ref[bi, d_sel] = q_ref[bi, t]
                    state.k_init[bi, d_sel] = True
                else:
                    state.k_ref[bi, d_sel] = F.normalize(0.7 * state.k_ref[bi, d_sel] + 0.3 * q_ref[bi, t], p=2, dim=-1, eps=1e-6)

        # 3. Reconsolidate (Bounded CI) & predict
        act_t = torch.tensor(state.active_drawer, device=dev, dtype=torch.long)
        b_idx = torch.arange(b, device=dev)

        oct_w = torch.softmax(state.oct_loglik[b_idx, act_t], dim=-1)  # [B, 4]
        best_h = oct_w.argmax(dim=-1)
        mu_cur = torch.einsum("bh,bhk->bk", oct_w, state.mu_slots[b_idx, act_t])
        lam_cur = state.lam_slots[b_idx, act_t, best_h]

        if use_student_ci:
            w_t = torch.tensor(state.w_assoc, device=dev, dtype=dtype)[b_idx, act_t]
            w_sum = w_t.sum(dim=-1, keepdim=True).clamp_min(1.0)
            w_norm = w_t / w_sum
            has_assoc = (w_t.sum(dim=-1) > 0).to(dtype).view(b, 1)

            omega_ci = 0.5
            mu_x = state.mu_slots[:, :, 0, :]
            lam_x = state.lam_slots[:, :, 0, :, :]
            lam_x_agg = torch.einsum("bd,bdkl->bkl", w_norm, lam_x)
            eta_x_agg = torch.einsum("bd,bdk->bk", w_norm, torch.einsum("bdkl,bdl->bdk", lam_x, mu_x))
            lam_a_ctx = lam_cur * p_ctx.view(1, 1, k_stages) * p_ctx.view(1, k_stages, 1)
            lam_x_ctx = lam_x_agg * p_ctx.view(1, 1, k_stages) * p_ctx.view(1, k_stages, 1)
            eta_a_ctx = torch.bmm(lam_cur, mu_cur.unsqueeze(-1)).squeeze(-1) * p_ctx.view(1, k_stages)
            eta_x_ctx = eta_x_agg * p_ctx.view(1, k_stages)

            lam_ctx_eff = (1.0 - omega_ci) * lam_a_ctx + omega_ci * lam_x_ctx
            eta_ctx_eff = (1.0 - omega_ci) * eta_a_ctx + omega_ci * eta_x_ctx
            lam_eff = lam_cur * (1.0 - p_ctx.view(1, 1, k_stages) * p_ctx.view(1, k_stages, 1)) + lam_ctx_eff
            eta_eff = torch.bmm(lam_cur, mu_cur.unsqueeze(-1)).squeeze(-1) * (1.0 - p_ctx.view(1, k_stages)) + eta_ctx_eff
            mu_sol = torch.linalg.solve(lam_eff + damping * eye_k.unsqueeze(0), eta_eff.unsqueeze(-1)).squeeze(-1)
            mu_cur = torch.where(has_assoc > 0, mu_sol, mu_cur)
            lam_cur = torch.where(has_assoc.unsqueeze(-1) > 0, lam_eff, lam_cur)

        if (not use_salience) and use_dir_route:
            first_it = torch.tensor(
                [bool(has_it[bi, t] and (t == 0 or not has_it[bi, t - 1])) for bi in range(b)],
                device=dev, dtype=torch.bool,
            )
            mu_cur = torch.where(first_it.unsqueeze(-1), torch.zeros_like(mu_cur), mu_cur)

        obs_t = torch.tensor(has_obs[:, t], device=dev, dtype=torch.bool)
        if t == 0:
            v_in_t = v_seq[:, 0]
        else:
            v_in_t = torch.where((obs_t | reset_mask[:, t]).unsqueeze(-1), v_seq[:, t], v_hat_seq[:, t - 1])

        if has_ticket:
            q_new = model.ticket_write(v_in_t)
            rst_t = reset_mask[:, t] | (t == 0)
            state.q_ticket = torch.where(rst_t.unsqueeze(-1), q_new, state.q_ticket)
            silent_t = (~obs_t) & (~reset_mask[:, t]) & (t > 0)
            if silent_t.any():
                v_tick = model.ticket_apply(v_in_t, u_seq[:, t], state.q_ticket)
                v_in_t = torch.where(silent_t.unsqueeze(-1), v_tick, v_in_t)
                ticket_norms.append(float(torch.linalg.vector_norm(state.q_ticket[silent_t], dim=-1).mean().item()))

        hinv_t = torch.linalg.solve(lam_cur + damping * eye_k.unsqueeze(0), eye_k.unsqueeze(0))

        # Step single mixture or all 4 octants
        _, v_hat_single, jac_single, rho_t = _apply_trunk_step_114(model, v_in_t, mu_cur, cache, t, return_rho=True)

        if use_man or return_hazard_traces:
            mu_oct_t = state.mu_slots[b_idx, act_t]  # [B, 4, K]
            if use_student_ci:
                # Apply CI-adjusted mu_cur to octant 0, preserving relative octant offsets on 1..3
                mu_oct_t = mu_oct_t + (mu_cur - state.mu_slots[b_idx, act_t, best_h]).unsqueeze(1) * p_ctx.view(1, 1, k_stages)
            b_exp = b_idx.unsqueeze(1).expand(b, n_hyp).reshape(b * n_hyp)
            _, vh_oct_f, jc_oct_f = _apply_trunk_step_114(
                model, v_in_t.unsqueeze(1).expand(b, n_hyp, D_STATE).reshape(b * n_hyp, D_STATE),
                mu_oct_t.reshape(b * n_hyp, k_stages), cache, t, b_idx=b_exp,
            )
            vh_oct = vh_oct_f.view(b, n_hyp, D_STATE)
            jc_oct = jc_oct_f.view(b, n_hyp, D_STATE, k_stages)
        else:
            vh_oct = jc_oct = None

        if use_man and vh_oct is not None and jc_oct is not None:
            v_norm_o = F.normalize(vh_oct, p=2, dim=-1, eps=1e-6)
            cos_max_o = torch.einsum("bod,cd->boc", v_norm_o, proto_c).max(dim=-1).values
            d2_o = (2.0 - 2.0 * cos_max_o).clamp_min(0.0)  # [B, 4]
            w_tilde = torch.softmax(state.oct_loglik[b_idx, act_t] - beta_man * d2_o, dim=-1)  # [B, 4]
            v_hat_oct_seq[:, :, t] = vh_oct
            logits_op_oct[:, :, t] = model.readout(vh_oct)
            w_tilde_seq[:, t] = w_tilde

            hinv_oct = torch.linalg.solve(state.lam_slots[b_idx, act_t] + damping * eye_k.view(1, 1, k_stages, k_stages), eye_k.view(1, 1, k_stages, k_stages))
            j_lg_o = torch.einsum("cd,bodk->bock", w_out, jc_oct)
            logit_var_oct[:, :, t] = torch.einsum("bock,bokl,bocl->boc", j_lg_o, hinv_oct, j_lg_o).clamp_min(0.0)

            v_hat_t = torch.einsum("bo,bod->bd", w_tilde, vh_oct)
            jac_t = torch.einsum("bo,bodk->bdk", w_tilde, jc_oct)
        else:
            v_hat_t = v_hat_single
            jac_t = jac_single

        # Wall-collision diagnostic (d2 > 0.45)
        v_norm_s = F.normalize(v_hat_t, p=2, dim=-1, eps=1e-6)
        cos_s = torch.matmul(v_norm_s, proto_c.T).max(dim=-1).values
        d2_s = (2.0 - 2.0 * cos_s).clamp_min(0.0)
        wall_collisions[:, t] = (d2_s > 0.45).cpu().numpy()

        v_hat_seq[:, t] = v_hat_t
        logits_op[:, t] = model.readout(v_hat_t)
        dir_var[:, t] = torch.einsum("bdk,bkl,bdl->b", jac_t, hinv_t, jac_t).clamp_min(0.0) / float(D_STATE)
        if use_mackay:
            j_lg = torch.einsum("cd,bdk->bck", w_out, jac_t)
            logit_var[:, t] = torch.einsum("bck,bkl,bcl->bc", j_lg, hinv_t, j_lg).clamp_min(0.0)

        if return_hazard_traces and vh_oct is not None:
            if t > 0:
                h_fl_vals = np.zeros((b,), dtype=np.float32)
                for bi in range(b):
                    if state.haz_updated_step[bi]:
                        act_d = int(state.active_drawer[bi])
                        tr_a = float(torch.diagonal(lam_cur[bi], dim1=-2, dim2=-1).sum().item())
                        h_fl_vals[bi] = (tr_a / tr_lam0) * (1.0 - float(state.w_haz_prev1[bi, act_d])) * (1.0 - float(state.w_haz_prev2[bi, act_d]))
                h_fliplock_tr[:, t] = h_fl_vals

            rho_mean = rho_t.mean(dim=-1).cpu().numpy()
            for bi in range(b):
                if reset_cpu[bi, t]:
                    state.prod_surv[bi] = 1.0
                state.prod_surv[bi] *= max(0.0, 1.0 - float(rho_mean[bi]))
                h_amnesia_tr[bi, t] = 1.0 - float(state.prod_surv[bi])

            v_bar_o = torch.einsum("bo,bod->bd", oct_w, vh_oct).unsqueeze(1)
            split_var = (oct_w * ((vh_oct - v_bar_o) ** 2).sum(dim=-1)).sum(dim=-1)
            h_octant_split_tr[:, t] = split_var.cpu().numpy()

        v_in_prev = v_in_t
        v_pred_prev = v_hat_t
        jac_prev = jac_t
        hinv_prev = hinv_t

    if use_man and v_hat_oct_seq is not None and logits_op_oct is not None and logit_var_oct is not None and w_tilde_seq is not None:
        vh_flat = v_hat_oct_seq.reshape(b * n_hyp, t_len, D_STATE)
        rm_flat = reset_mask.unsqueeze(1).expand(b, n_hyp, t_len).reshape(b * n_hyp, t_len)
        lop_flat = logits_op_oct.reshape(b * n_hyp, t_len, N_STATES)
        lraw_oct = model.forward_kv_head(vh_flat, rm_flat, lop_flat) if use_kv_head else lop_flat
        lraw_oct = lraw_oct.view(b, n_hyp, t_len, N_STATES).permute(0, 2, 1, 3)  # [B, T, 4, 8]
        lcal_oct = mackay_pi8_logits(lraw_oct.cpu().numpy(), logit_var_oct.permute(0, 2, 1, 3).cpu().numpy())
        # Marginalize calibrated outcome probabilities
        mx_o = lcal_oct.max(axis=-1, keepdims=True)
        ex_o = np.exp(lcal_oct - mx_o)
        probs_o = ex_o / ex_o.sum(axis=-1, keepdims=True)
        w_np = w_tilde_seq.cpu().numpy()[..., None]
        probs_mix = (w_np * probs_o).sum(axis=2)
        logits_cal = np.log(np.clip(probs_mix, 1e-12, 1.0))
        logits_raw = (w_np * lraw_oct.cpu().numpy()).sum(axis=2)
    else:
        logits_raw_t = model.forward_kv_head(v_hat_seq, reset_mask, logits_op) if use_kv_head else logits_op
        logits_raw = logits_raw_t.cpu().numpy()
        if use_mackay:
            logits_cal = mackay_pi8_logits(logits_raw, logit_var.cpu().numpy())
        else:
            from imm_v1_11_1_stress.stats_utils import bayescal_dir_logits
            logits_cal = bayescal_dir_logits(logits_raw, t_val=1.0, kappa=0.5, dir_var=dir_var.cpu().numpy())

    out: dict[str, Any] = {
        "logits": logits_cal,
        "logits_raw": logits_raw,
        "dir_var": dir_var.cpu().numpy(),
        "logit_var": logit_var.cpu().numpy(),
        "cusum_reset_events": reset_events,
        "phantom_birth_events": phantom_birth_events,
        "chosen_handle_trace": chosen_handle_trace,
        "drawer_handle_final": state.drawer_handle,
        "wall_collisions": wall_collisions,
        "ticket_retention_norm": float(np.mean(ticket_norms)) if ticket_norms else 0.0,
    }
    if return_hazard_traces:
        out["hazard_traces"] = {
            "h_fliplock": h_fliplock_tr,
            "h_amnesia": h_amnesia_tr,
            "h_octant_split": h_octant_split_tr,
        }
    if track_state_bytes:
        out["state_bytes_per_stream"] = measure_cabinet_bytes(state)
        out["state_bytes_per_entity"] = int(measure_cabinet_bytes(state) // max(b * k_cab, 1))
    if return_maha:
        out["maha_trace"] = np.asarray(maha_trace, dtype=np.float64)
    return out


@torch.no_grad()
def calibrate_val_maha_scale_114(
    model: Any,
    val_s1_in: dict[str, Any],
    qout_stats: dict[str, Any],
    cfg_f0: dict[str, Any],
    cache: dict[str, Any] | None = None,
) -> float:
    """Calibrate Val-only Mahalanobis scale so stationary Val median aligns to chi^2_8 median (7.344)."""
    out = run_o1_streaming_114(model, val_s1_in, qout_stats, cfg_f0, cache=cache, return_maha=True)
    tr = out.get("maha_trace")
    if tr is None or len(tr) == 0:
        return 1.0
    return float(max(1.0, float(np.median(tr)) / 7.344))
