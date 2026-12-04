"""Stage 1.13:1 & 1.13:2 Strict O(1) Streaming Filters (M0..M3):
- M0: N7 Control (reproducing Stage 1.12 T4+N7)
- M1: N7 + Decoupled Discourse-Identity Coreference (k_e, last_seen_t)
- M2: N7 + 2-Step Martingale Gradient-Alignment Flip Adaptation (c_align)
- M3 (N8): M1 + M2 Unified Filter
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from imm_v1_11_1_stress.managers import parse_surface_stream
from imm_v1_11_1_stress.models import D_STATE, N_STATES
from imm_v1_11_1_stress.stats_utils import bayescal_dir_logits
from imm_v1_12_tournament.managers_1_12 import config_flags, mackay_pi8_logits
from imm_v1_12_tournament.trunks_1_12 import AffineMonoidNapkinModel
from imm_v1_13_core.trunks_1_13 import _BaseMonoidTrunk113

FILTERS_1_13_1: tuple[str, ...] = ("M0", "M1", "M2", "M3")


def filter_flags_1_13(flt_name: str, gates: dict[str, Any]) -> dict[str, Any]:
    """Build manager hyperparameter dictionary for M0..M3 on top of N7 control."""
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
        "use_decoupled_coref": False,
        "use_martingale_flip": False,
        "lambda_rec": float(gates.get("lambda_rec", 0.50)),
        "beta_cos": float(gates.get("beta_cos", 0.30)),
        "martingale_beta": float(gates.get("martingale_beta", 0.55)),
        "martingale_c_null": float(gates.get("martingale_c_null", 0.38)),
        "martingale_d_out": float(gates.get("martingale_d_out", 15.51)),
    })
    if flt_name == "M0":
        return cfg
    if flt_name == "M1":
        cfg["use_decoupled_coref"] = True
    elif flt_name == "M2":
        cfg["use_martingale_flip"] = True
    elif flt_name == "M3":
        cfg["use_decoupled_coref"] = True
        cfg["use_martingale_flip"] = True
    else:
        raise ValueError(f"Unknown 1.13 filter: {flt_name}")
    return cfg


@torch.no_grad()
def precompute_trunk_cache_113(model: Any, inputs: dict[str, Any]) -> dict[str, Any]:
    """Precompute strictly causal per-clause features & surface cues (zero future peek)."""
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
    if isinstance(model, AffineMonoidNapkinModel):
        out.update(model.step_features(u_seq))
    elif isinstance(model, _BaseMonoidTrunk113):
        out.update(model.static_features(u_seq))
        if not model.use_z_cond:
            out.update(model.dynamic_gates(u_seq, v_step=None))
    else:
        raise TypeError(type(model))
    return out


def _apply_trunk_step_113(
    model: Any,
    v_in: torch.Tensor,
    u_step: torch.Tensor,
    m: torch.Tensor,
    cached: dict[str, Any],
    t: int,
    b_idx: torch.Tensor | None = None,
    return_gates: bool = False,
) -> tuple[torch.Tensor, ...]:
    """Apply single-step monoid transition + analytical Jacobian for T4 or T5a/T5b/T5c."""
    sl = slice(None) if b_idx is None else b_idx
    v0 = torch.bmm(cached["a0"][sl, t], v_in.unsqueeze(-1)).squeeze(-1)
    if isinstance(model, AffineMonoidNapkinModel):
        vh, jac = model.apply_monoid_and_jacobian(
            v0, cached["alpha"][sl, t], cached["erase_g"][sl, t], cached["p_anc"][sl, t], m, cached["gens"]
        )
        if return_gates:
            th_m = torch.tanh(m)
            rho = cached["erase_g"][sl, t] * (th_m * th_m)
            return v0, vh, jac, rho, None
        return v0, vh, jac

    if isinstance(model, _BaseMonoidTrunk113):
        if model.use_z_cond:
            dg = model.dynamic_gates(u_step, v_in)
            alpha, erase_g = dg["alpha"], dg["erase_g"]
            tau_bias = dg.get("tau_bias")
        else:
            alpha = cached["alpha"][sl, t]
            erase_g = cached["erase_g"][sl, t]
            tau_bias = cached.get("tau_bias")
            if tau_bias is not None:
                tau_bias = tau_bias[sl, t]
        res = model.apply_monoid_and_jacobian(
            v0, alpha, erase_g, cached["p_anc"][sl, t], m, cached,
            tau_bias=tau_bias, compute_jac=True, return_gates=return_gates,
        )
        if return_gates:
            vh, jac, rho, tau_hh = res
            return v0, vh, jac, rho, tau_hh
        vh, jac = res
        return v0, vh, jac

    raise TypeError(type(model))


@torch.no_grad()
def run_o1_streaming_113(
    model: Any,
    inputs: dict[str, Any],
    qout_stats: dict[str, Any],
    cfg: dict[str, Any],
    cache: dict[str, Any] | None = None,
    track_state_bytes: bool = False,
    return_maha: bool = False,
) -> dict[str, Any]:
    """Strict O(1) Streaming IEKF-3 + 4-Octant Filter supporting M0..M3 across T4, T5a, T5b, T5c."""
    stream_tokens = inputs["stream_tokens"]
    reset_mask = inputs["reset_mask"]
    dev = stream_tokens.device
    dtype = torch.float32
    b, t_len, _ = stream_tokens.shape
    k_stages = int(model.k_stages)
    k_cab = int(cfg.get("k_cab", 8))

    if cache is None:
        cache = precompute_trunk_cache_113(model, inputs)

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
    use_coref = bool(cfg.get("use_decoupled_coref", False))
    use_martingale = bool(cfg.get("use_martingale_flip", False))
    use_kv_head = bool(cfg.get("use_kv_head", True))
    t_val = float(cfg.get("t_val", 1.0))
    kappa = float(cfg.get("kappa", 0.5))

    lam_rec = float(cfg.get("lambda_rec", 0.50))
    beta_cos = float(cfg.get("beta_cos", 0.30))
    m_beta = float(cfg.get("martingale_beta", 0.55))
    m_c_null = float(cfg.get("martingale_c_null", 0.38))
    m_d_out = float(cfg.get("martingale_d_out", 15.51))

    p_out = qout_stats["p_out"].to(device=dev, dtype=dtype)
    w_out = model.readout.weight.detach().to(dtype=dtype)
    sig2_8 = float(qout_stats["sigma2_8"])
    val_maha_scale = max(1.0, float(qout_stats.get("val_maha_scale", 1.0)))
    maha_trace: list[float] = []
    eye_k = torch.eye(k_stages, device=dev, dtype=dtype)
    eye_8 = torch.eye(N_STATES, device=dev, dtype=dtype)
    p_ctx = torch.zeros(k_stages, device=dev, dtype=dtype)
    p_ctx[4:6] = 1.0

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

    # STRICT O(1) FIXED-SIZE STATE PER DRAWER (ZERO history replay!)
    drawer_handle = np.full((b, k_cab), -1, dtype=np.int64)
    mu_slots = oct_init.view(1, 1, n_hyp, k_stages).expand(b, k_cab, n_hyp, k_stages).clone()
    lam_slots = (gamma * eye_k).view(1, 1, 1, k_stages, k_stages).expand(b, k_cab, n_hyp, k_stages, k_stages).clone()
    oct_loglik = torch.zeros(b, k_cab, n_hyp, device=dev, dtype=dtype)
    g_bar = torch.zeros(b, k_cab, k_stages, device=dev, dtype=dtype)
    k_ref = torch.zeros(b, k_cab, D_STATE, device=dev, dtype=dtype)
    k_init = np.zeros((b, k_cab), dtype=bool)
    last_seen_t = np.full((b, k_cab), -1000, dtype=np.int64)
    w_assoc = np.zeros((b, k_cab, k_cab), dtype=np.float64)

    it_loglik = np.zeros((b, k_cab), dtype=np.float64)
    in_it_prev = np.zeros((b,), dtype=bool)
    last_explicit_drawer = np.zeros((b,), dtype=np.int64)
    active_drawer = np.zeros((b,), dtype=np.int64)

    reset_events = np.zeros((b, t_len), dtype=bool)
    phantom_birth_events = np.zeros((b, t_len), dtype=bool)
    chosen_handle_trace = np.full((b, t_len), -1, dtype=np.int64)

    v_hat_seq = torch.zeros(b, t_len, D_STATE, device=dev, dtype=dtype)
    logits_op = torch.zeros(b, t_len, N_STATES, device=dev, dtype=dtype)
    dir_var = torch.zeros(b, t_len, device=dev, dtype=dtype)
    logit_var = torch.zeros(b, t_len, N_STATES, device=dev, dtype=dtype)
    rho_seq = torch.zeros(b, t_len, k_stages, device=dev, dtype=dtype)
    has_tau = isinstance(model, _BaseMonoidTrunk113) and model.use_householder
    tau_seq = torch.zeros(b, t_len, 4, device=dev, dtype=dtype) if has_tau else None

    v_in_prev = torch.zeros(b, D_STATE, device=dev, dtype=dtype)
    v_pred_prev = torch.zeros(b, D_STATE, device=dev, dtype=dtype)
    jac_prev = torch.zeros(b, D_STATE, k_stages, device=dev, dtype=dtype)
    hinv_prev = (eye_k / max(gamma, 1e-4)).unsqueeze(0).expand(b, k_stages, k_stages).clone()

    def _reset_drawer(bi: int, d: int, hid: int) -> None:
        drawer_handle[bi, d] = hid
        mu_slots[bi, d] = oct_init
        lam_slots[bi, d] = (gamma * eye_k).unsqueeze(0).expand(n_hyp, k_stages, k_stages)
        oct_loglik[bi, d].zero_()
        g_bar[bi, d].zero_()
        k_ref[bi, d].zero_()
        k_init[bi, d] = False
        last_seen_t[bi, d] = -1000

    def _assign_drawer(bi: int, hid: int) -> int:
        for d in range(k_cab):
            if drawer_handle[bi, d] == hid:
                return d
        for d in range(k_cab):
            if drawer_handle[bi, d] < 0:
                _reset_drawer(bi, d, hid)
                return d
        tr_l = torch.diagonal(lam_slots[bi, :, 0], dim1=-2, dim2=-1).sum(dim=-1).cpu().numpy()
        ev_d = int(np.argmin(tr_l))
        _reset_drawer(bi, ev_d, hid)
        w_assoc[bi, ev_d, :] = 0.0
        w_assoc[bi, :, ev_d] = 0.0
        return ev_d

    for t in range(t_len):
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
                d_prev = int(active_drawer[bi])

                # N7 transition-error pronoun scoring ONLY when decoupled coref is OFF
                if (not use_coref) and has_it[bi, t - 1] and use_dir_route:
                    occ = [d for d in range(k_cab) if drawer_handle[bi, d] >= 0]
                    if occ:
                        occ_t = torch.tensor(occ, device=dev, dtype=torch.long)
                        best_h = oct_loglik[bi, occ_t].argmax(dim=-1)
                        m_occ = mu_slots[bi, occ_t, best_h]
                        _, vc, jc = _apply_trunk_step_113(
                            model, v_in_prev[bi : bi + 1].expand(len(occ), -1),
                            u_seq[bi : bi + 1, t - 1].expand(len(occ), -1), m_occ, cache, t - 1,
                            b_idx=torch.full((len(occ),), bi, device=dev, dtype=torch.long),
                        )
                        ec8 = (v_seq[bi : bi + 1, t] - vc) @ p_out.T
                        jc8 = torch.einsum("sd,odk->osk", p_out, jc)
                        l_inv = torch.linalg.solve(lam_slots[bi, occ_t, best_h] + damping * eye_k, eye_k.unsqueeze(0))
                        sc = sig2_8 * (eye_8.unsqueeze(0) + torch.einsum("osk,okl,otl->ost", jc8, l_inv, jc8))
                        solc = torch.linalg.solve(sc, ec8.unsqueeze(-1)).squeeze(-1)
                        mh = (ec8 * solc).sum(dim=-1).cpu().numpy()
                        for oi, d_occ in enumerate(occ):
                            it_loglik[bi, d_occ] -= 0.5 * float(mh[oi])
                        d_prev = occ[int(np.argmax([it_loglik[bi, d_occ] for d_occ in occ]))]

                nu = 4.0
                w_irls = float((nu + 8.0) / (nu + 8.0 * (s_maha / 8.0)))

                if use_martingale:
                    # M2/M3: 2-Step Martingale Gradient-Alignment Flip Adaptation (Val-calibrated gate only)
                    s_maha_gate = s_maha / val_maha_scale
                    if s_maha_gate > m_d_out:
                        g_bar[bi, d_prev] = (1.0 - m_beta) * g_bar[bi, d_prev] + m_beta * g_hat[idx_pos]
                    else:
                        g_bar[bi, d_prev] = (1.0 - m_beta) * g_bar[bi, d_prev]
                    g_sq = float((g_bar[bi, d_prev] * g_bar[bi, d_prev]).sum().item())
                    raw_c = max(0.0, min(1.0, (g_sq - m_c_null) / max(1.0 - m_c_null, 1e-6)))
                    c_align = raw_c * raw_c
                    if c_align > 0.0:
                        lam_slots[bi, d_prev] = (1.0 - c_align) * lam_slots[bi, d_prev] + c_align * (gamma * eye_k.unsqueeze(0))
                        oct_loglik[bi, d_prev] = oct_loglik[bi, d_prev] * (1.0 - c_align)
                    if c_align > 0.05:
                        reset_events[bi, t] = True
                    step_w = max(w_irls, c_align)
                else:
                    # M0/M1 (N7 standing Directional-Coherence Forgetting)
                    step_w = w_irls
                    if use_student_ci:
                        cos_g = float((g_bar[bi, d_prev] * g_hat[idx_pos]).sum().item())
                        lam_coh = math.exp(-2.5 * max(0.0, cos_g - 0.35))
                        lam_slots[bi, d_prev] = gamma * eye_k.unsqueeze(0) + float(lam_coh) * (lam_slots[bi, d_prev] - gamma * eye_k.unsqueeze(0))
                        g_bar[bi, d_prev] = 0.7 * g_bar[bi, d_prev] + 0.3 * g_hat[idx_pos]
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

                ub_exp = ub_t.unsqueeze(1).expand(n_u, n_hyp).reshape(n_u * n_hyp)
                uw_exp = uw_t.unsqueeze(1).expand(n_u, n_hyp).reshape(n_u * n_hyp)
                vin_u = v_in_prev[ub_exp]
                u_u = u_seq[ub_exp, t - 1]
                vtgt_u = v_seq[ub_exp, t]

                mu_cur = mu_slots[ub_t, ud_t].reshape(n_u * n_hyp, k_stages).clone()
                lam_prior = lam_slots[ub_t, ud_t].reshape(n_u * n_hyp, k_stages, k_stages).clone()
                mu_prior = mu_cur.clone()
                eye_uh = eye_k.unsqueeze(0)

                for _ in range(n_iekf_iters):
                    _, vp, jac = _apply_trunk_step_113(model, vin_u, u_u, mu_cur, cache, t - 1, b_idx=ub_exp)
                    err = vtgt_u - vp
                    jw = jac * uw_exp.sqrt().view(-1, 1, 1)
                    jtj = torch.einsum("ndk,ndl->nkl", jw, jw)
                    jtr = torch.einsum("ndk,nd->nk", jac * uw_exp.view(-1, 1, 1), err)
                    lam_new = lam_prior + jtj
                    rhs = jtr - torch.bmm(lam_prior, (mu_cur - mu_prior).unsqueeze(-1)).squeeze(-1)
                    delta = torch.linalg.solve(lam_new + damping * eye_uh, rhs.unsqueeze(-1)).squeeze(-1)
                    mu_cur = (mu_cur + delta).clamp(-8.0, 8.0)

                _, vp_f, jac_f = _apply_trunk_step_113(model, vin_u, u_u, mu_cur, cache, t - 1, b_idx=ub_exp)
                jw_f = jac_f * uw_exp.sqrt().view(-1, 1, 1)
                lam_final = lam_prior + torch.einsum("ndk,ndl->nkl", jw_f, jw_f)
                mu_slots[ub_t, ud_t] = mu_cur.view(n_u, n_hyp, k_stages)
                lam_slots[ub_t, ud_t] = lam_final.view(n_u, n_hyp, k_stages, k_stages)
                res_f = ((vtgt_u - vp_f) ** 2).sum(dim=-1).view(n_u, n_hyp)
                oct_loglik[ub_t, ud_t] -= 0.5 * res_f / max(sig2_8, 1e-3)

        # 2. Route step t (Decoupled Coreference vs N7 transition-likelihood routing) & W_assoc
        for bi in range(b):
            if has_it[bi, t]:
                if not in_it_prev[bi]:
                    it_loglik[bi].fill(0.0)
                in_it_prev[bi] = True
                occ = [d for d in range(k_cab) if drawer_handle[bi, d] >= 0]
                if use_coref and occ:
                    # M1/M3: 100% decoupled from transition error!
                    occ_t = torch.tensor(occ, device=dev, dtype=torch.long)
                    cos_sims = torch.matmul(k_ref[bi, occ_t], q_ref[bi, t]).cpu().numpy()
                    scores = [
                        -lam_rec * float(t - last_seen_t[bi, d_occ]) + beta_cos * float(cos_sims[oi])
                        for oi, d_occ in enumerate(occ)
                    ]
                    d_sel = occ[int(np.argmax(scores))]
                elif (not use_coref) and use_dir_route and (t > 0) and (not reset_cpu[bi, t]) and occ and has_it[bi, t - 1]:
                    d_sel = occ[int(np.argmax([it_loglik[bi, d_occ] for d_occ in occ]))]
                else:
                    d_sel = int(last_explicit_drawer[bi])
                active_drawer[bi] = d_sel
                chosen_handle_trace[bi, t] = drawer_handle[bi, d_sel]
            else:
                in_it_prev[bi] = False
                hs = clause_hs[bi][t]
                ds = [_assign_drawer(bi, h) for h in hs]
                if len(ds) >= 2:
                    for i in range(len(ds)):
                        for j in range(i + 1, len(ds)):
                            w_assoc[bi, ds[i], ds[j]] += 1.0
                            w_assoc[bi, ds[j], ds[i]] += 1.0
                prim_h = int(primary_h[bi, t])
                d_sel = _assign_drawer(bi, prim_h) if prim_h >= 0 else int(last_explicit_drawer[bi])
                active_drawer[bi] = d_sel
                last_explicit_drawer[bi] = d_sel
                chosen_handle_trace[bi, t] = drawer_handle[bi, d_sel]
                # Update (k_e, last_seen_t) ONLY on bound explicit mentions (never <IT>)
                last_seen_t[bi, d_sel] = t
                if not k_init[bi, d_sel]:
                    k_ref[bi, d_sel] = q_ref[bi, t]
                    k_init[bi, d_sel] = True
                else:
                    k_ref[bi, d_sel] = F.normalize(0.7 * k_ref[bi, d_sel] + 0.3 * q_ref[bi, t], p=2, dim=-1, eps=1e-6)

        # 3. Reconsolidate (Bounded CI) & predict
        act_t = torch.tensor(active_drawer, device=dev, dtype=torch.long)
        b_idx = torch.arange(b, device=dev)

        oct_w = torch.softmax(oct_loglik[b_idx, act_t], dim=-1)
        best_h = oct_w.argmax(dim=-1)
        mu_cur = torch.einsum("bh,bhk->bk", oct_w, mu_slots[b_idx, act_t])
        lam_cur = lam_slots[b_idx, act_t, best_h]

        if use_student_ci:
            w_t = torch.tensor(w_assoc, device=dev, dtype=dtype)[b_idx, act_t]
            w_sum = w_t.sum(dim=-1, keepdim=True).clamp_min(1.0)
            w_norm = w_t / w_sum
            has_assoc = (w_t.sum(dim=-1) > 0).to(dtype).view(b, 1)

            omega_ci = 0.5
            mu_x = mu_slots[:, :, 0, :]
            lam_x = lam_slots[:, :, 0, :, :]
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

        # In M0 (N7 control), first <IT> step zeroed mu_cur; M1/M3 retain bound drawer's mu_cur!
        if (not use_coref) and use_dir_route:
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

        _, v_hat_t, jac_t, rho_t, tau_t = _apply_trunk_step_113(
            model, v_in_t, u_seq[:, t], mu_cur, cache, t, return_gates=True
        )
        hinv_t = torch.linalg.solve(lam_cur + damping * eye_k.unsqueeze(0), eye_k.unsqueeze(0))

        v_hat_seq[:, t] = v_hat_t
        logits_op[:, t] = model.readout(v_hat_t)
        rho_seq[:, t] = rho_t
        if tau_seq is not None and tau_t is not None:
            tau_seq[:, t] = tau_t
        dir_var[:, t] = torch.einsum("bdk,bkl,bdl->b", jac_t, hinv_t, jac_t).clamp_min(0.0) / float(D_STATE)
        if use_mackay:
            j_lg = torch.einsum("cd,bdk->bck", w_out, jac_t)
            logit_var[:, t] = torch.einsum("bck,bkl,bcl->bc", j_lg, hinv_t, j_lg).clamp_min(0.0)

        v_in_prev = v_in_t
        v_pred_prev = v_hat_t
        jac_prev = jac_t
        hinv_prev = hinv_t

    logits_raw = model.forward_kv_head(v_hat_seq, reset_mask, logits_op) if use_kv_head else logits_op
    if use_mackay:
        logits_cal = mackay_pi8_logits(logits_raw.cpu().numpy(), logit_var.cpu().numpy())
    else:
        logits_cal = bayescal_dir_logits(logits_raw.cpu().numpy(), t_val=t_val, kappa=kappa, dir_var=dir_var.cpu().numpy())

    out: dict[str, Any] = {
        "logits": logits_cal,
        "logits_raw": logits_raw.cpu().numpy(),
        "dir_var": dir_var.cpu().numpy(),
        "logit_var": logit_var.cpu().numpy(),
        "cusum_reset_events": reset_events,
        "phantom_birth_events": phantom_birth_events,
        "chosen_handle_trace": chosen_handle_trace,
        "drawer_handle_final": drawer_handle,
        "rho_seq": rho_seq.cpu().numpy(),
        "tau_seq": tau_seq.cpu().numpy() if tau_seq is not None else None,
    }
    if track_state_bytes:
        per_drawer_bytes = (
            (mu_slots.element_size() * mu_slots[0, 0].numel())
            + (lam_slots.element_size() * lam_slots[0, 0].numel())
            + (oct_loglik.element_size() * oct_loglik[0, 0].numel())
            + (g_bar.element_size() * g_bar[0, 0].numel())
            + (k_ref.element_size() * k_ref[0, 0].numel())
            + 8 * 2 + 1  # last_seen_t (8), drawer_handle (8), k_init (1)
        )
        out["state_bytes_per_entity"] = int(per_drawer_bytes)
    if return_maha:
        out["maha_trace"] = np.asarray(maha_trace, dtype=np.float64)
    return out


@torch.no_grad()
def calibrate_val_maha_scale(
    model: Any,
    val_in: dict[str, Any],
    qout_stats: dict[str, Any],
    cfg: dict[str, Any],
    cache: dict[str, Any] | None = None,
) -> float:
    """Calibrate Val-only Mahalanobis scale so stationary Val median aligns to chi^2_8 median (7.344)."""
    out = run_o1_streaming_113(model, val_in, qout_stats, cfg, cache=cache, return_maha=True)
    tr = out.get("maha_trace")
    if tr is None or len(tr) == 0:
        return 1.0
    return float(max(1.0, float(np.median(tr)) / 7.344))
