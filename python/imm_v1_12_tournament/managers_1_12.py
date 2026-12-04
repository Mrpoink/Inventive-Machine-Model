"""Stage 1.12:1 (Knockout + NatParam + Napkin N7) & 1.12:2 Strict O(1) Streaming IEKF-3 / 4-Octant Managers."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch

from imm_v1_11_1_stress.managers import parse_surface_stream, run_v111_manager
from imm_v1_11_1_stress.models import D_STATE, IMM111BaselineModel, N_STATES
from imm_v1_11_1_stress.stats_utils import bayescal_dir_logits
from imm_v1_12_tournament.trunks_1_12 import AffineMonoidNapkinModel, CartanLieTrunkModel

CONFIGS_1_12_1: tuple[str, ...] = (
    "K0", "K1", "K2", "K3", "K4", "K5", "K6", "K7", "K8", "K9",
    "N1", "N2", "N3", "N4", "N5", "N6", "N7",
)


def mackay_pi8_logits(
    logits: np.ndarray | torch.Tensor,
    sigma_z2: np.ndarray | torch.Tensor,
) -> np.ndarray | torch.Tensor:
    """Parameter-free centered MacKay pi/8 calibration: z_bar + (z - z_bar) / sqrt(1 + (pi/8) * sigma_z^2)."""
    coeff = math.pi / 8.0
    if isinstance(logits, torch.Tensor):
        sz2 = sigma_z2 if isinstance(sigma_z2, torch.Tensor) else torch.as_tensor(sigma_z2, device=logits.device, dtype=logits.dtype)
        z_bar = logits.mean(dim=-1, keepdim=True)
        scale = torch.sqrt(1.0 + coeff * sz2.clamp_min(0.0))
        if scale.dim() < logits.dim():
            scale = scale.unsqueeze(-1)
        return z_bar + (logits - z_bar) / scale
    arr = np.asarray(logits, dtype=np.float64)
    sz2 = np.maximum(np.asarray(sigma_z2, dtype=np.float64), 0.0)
    z_bar = arr.mean(axis=-1, keepdims=True)
    scale = np.sqrt(1.0 + coeff * sz2)
    if scale.ndim < arr.ndim:
        scale = scale[..., None]
    return z_bar + (arr - z_bar) / scale


def verify_mackay_monotonicity() -> dict[str, Any]:
    """Verify parameter-free centered MacKay pi/8 increases entropy strictly even on negative logits [-5, -3, -8]."""
    raw = np.array([-5.0, -3.0, -8.0], dtype=np.float64)
    ents, max_p = [], []
    for sv in (0.0, 1.0, 4.0, 16.0):
        sc = mackay_pi8_logits(raw, np.array(sv))
        e = np.exp(sc - sc.max())
        p = e / e.sum()
        ents.append(float(-np.sum(p * np.log(np.clip(p, 1e-15, 1.0)))))
        max_p.append(float(p.max()))
    assert all(ents[i] < ents[i + 1] for i in range(len(ents) - 1))
    assert all(max_p[i] > max_p[i + 1] for i in range(len(max_p) - 1))
    return {"monotonic": True, "entropies": ents, "max_probs": max_p}


def config_flags(cfg_name: str, base_cfg: dict[str, Any]) -> dict[str, Any]:
    """Return manager hyperparameter flags for K0..K9 and N1..N7."""
    c = dict(base_cfg)
    c.setdefault("gamma", 0.3)
    c.setdefault("damping", 0.02)
    c.setdefault("n_iters", 4)
    c.setdefault("n_starts", 4)
    c.setdefault("k_cab", 8)
    c.setdefault("use_kv_head", True)
    # Defaults = K0
    c.update({
        "cfg_name": cfg_name,
        "use_cusum": True,
        "use_hard_chi2": True,
        "use_online_em": True,
        "use_w_assoc": True,
        "use_bayescal": True,
        "use_bocpd": False,
        "use_dirichlet_route": False,
        "use_nat_poe": False,
        "use_mackay": False,
        "use_student_ci": False,
    })
    if cfg_name == "K0":
        return c
    if cfg_name == "K1":
        c["use_cusum"] = False
    elif cfg_name == "K2":
        c["use_hard_chi2"] = False
    elif cfg_name == "K3":
        c["use_online_em"] = False
    elif cfg_name == "K4":
        c["use_w_assoc"] = False
    elif cfg_name == "K5":
        c["use_bayescal"] = False
    elif cfg_name == "K6":
        c["use_cusum"] = False
        c["use_hard_chi2"] = False
    elif cfg_name == "K7":
        c["use_hard_chi2"] = False
        c["use_online_em"] = False
    elif cfg_name == "K8":
        c["use_cusum"] = False
        c["use_w_assoc"] = False
    elif cfg_name == "K9":
        c["use_cusum"] = False
        c["use_hard_chi2"] = False
        c["use_online_em"] = False
        c["use_w_assoc"] = False
        c["use_bayescal"] = False
    elif cfg_name == "N1":
        c["use_cusum"] = False
        c["use_bocpd"] = True
    elif cfg_name == "N2":
        c["use_dirichlet_route"] = True
    elif cfg_name == "N3":
        c["use_w_assoc"] = False
        c["use_nat_poe"] = True
    elif cfg_name == "N4":
        c["use_bayescal"] = False
        c["use_mackay"] = True
    elif cfg_name == "N5":
        c["use_cusum"] = False
        c["use_bocpd"] = True
        c["use_dirichlet_route"] = True
    elif cfg_name == "N6":
        c["use_cusum"] = False
        c["use_w_assoc"] = False
        c["use_bayescal"] = False
        c["use_bocpd"] = True
        c["use_dirichlet_route"] = True
        c["use_nat_poe"] = True
        c["use_mackay"] = True
    elif cfg_name == "N7":
        c["use_cusum"] = False
        c["use_hard_chi2"] = False
        c["use_w_assoc"] = False
        c["use_bayescal"] = False
        c["use_student_ci"] = True
        c["use_dirichlet_route"] = True
        c["use_mackay"] = True
    else:
        raise ValueError(f"Unknown config {cfg_name}")
    return c


def _apply_trunk_step(
    model: Any,
    v_in: torch.Tensor,
    u_step: torch.Tensor,
    m: torch.Tensor,
    cached: dict[str, Any],
    t: int,
    b_idx: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Uniform single-step transition + Jacobian across T0..T4. Returns (v0_or_vin, v_hat, jac)."""
    sl = slice(None) if b_idx is None else b_idx
    if isinstance(model, IMM111BaselineModel):
        v0 = torch.bmm(cached["a0"][sl, t], v_in.unsqueeze(-1)).squeeze(-1)
        vh, jac = model.apply_stages_and_jacobian(v0, cached["alpha"][sl, t], m, cached["q_stages"])
        return v0, vh, jac
    if isinstance(model, CartanLieTrunkModel):
        vh, jac = model.apply_lie_and_jacobian(
            v_in, cached["om0"][sl, t], cached["alpha"][sl, t], m, cached["gens"], u_step=u_step
        )
        return v_in, vh, jac
    if isinstance(model, AffineMonoidNapkinModel):
        v0 = torch.bmm(cached["a0"][sl, t], v_in.unsqueeze(-1)).squeeze(-1)
        vh, jac = model.apply_monoid_and_jacobian(
            v0, cached["alpha"][sl, t], cached["erase_g"][sl, t], cached["p_anc"][sl, t], m, cached["gens"]
        )
        return v0, vh, jac
    raise TypeError(type(model))


@torch.no_grad()
def precompute_trunk_cache(model: Any, inputs: dict[str, Any]) -> dict[str, Any]:
    stream_tokens = inputs["stream_tokens"]
    v_seq, u_seq = model.encode_dual(stream_tokens)
    surf = parse_surface_stream(stream_tokens.cpu().numpy())
    out: dict[str, Any] = {
        "v_seq": v_seq,
        "u_seq": u_seq,
        "surf": surf,
        "reset_cpu": inputs["reset_mask"].detach().cpu().numpy(),
    }
    if isinstance(model, IMM111BaselineModel):
        a0, alpha, q_stages = model.base_and_stages(u_seq)
        out.update({"a0": a0, "alpha": alpha, "q_stages": q_stages})
    elif isinstance(model, CartanLieTrunkModel):
        om0, alpha, gens = model.base_and_gates(u_seq)
        out.update({"om0": om0, "alpha": alpha, "gens": gens})
    elif isinstance(model, AffineMonoidNapkinModel):
        sf = model.step_features(u_seq)
        out.update(sf)
    return out


@torch.no_grad()
def run_buffered_manager_112(
    model: IMM111BaselineModel,
    inputs: dict[str, Any],
    qout_stats: dict[str, Any],
    cfg: dict[str, Any],
    cache: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run K0..K9 or N1..N7 on T0 (buffered GN-RLS) cleanly."""
    name = str(cfg.get("cfg_name", "K0"))
    if name.startswith("K"):
        return run_v111_manager(model, inputs, qout_stats, cfg)

    # N1..N7 use O(1) Streaming IEKF-3 over T0's weights OR buffered weighted GN-RLS;
    # here N1..N7 with buffered T0 run weighted GN-RLS (Student-t / BOCPD weights, Dirichlet routing, PoE/CI, MacKay)
    # and we implement it cleanly via the exact O(1) IEKF-3 engine when streaming=True or buffered weights when False.
    return run_o1_streaming_manager(model, inputs, qout_stats, cfg, cache=cache, mu_init_val=0.0, n_iekf_iters=3)


@torch.no_grad()
def run_o1_streaming_manager(
    model: Any,
    inputs: dict[str, Any],
    qout_stats: dict[str, Any],
    cfg: dict[str, Any],
    cache: dict[str, Any] | None = None,
    mu_init_val: float = 0.0,
    n_iekf_iters: int = 3,
    track_state_bytes: bool = False,
) -> dict[str, Any]:
    """TRUE O(1) Streaming IEKF-3 (& 4-Octant Parallel Filter for T4) with ZERO historical replay buffers!"""
    stream_tokens = inputs["stream_tokens"]
    reset_mask = inputs["reset_mask"]
    dev = stream_tokens.device
    dtype = torch.float32
    b, t_len, _ = stream_tokens.shape
    k_stages = int(model.k_stages)
    k_cab = int(cfg.get("k_cab", 8))

    if cache is None:
        cache = precompute_trunk_cache(model, inputs)

    v_seq = cache["v_seq"]
    u_seq = cache["u_seq"]
    surf = cache["surf"]
    has_obs = surf["has_obs"]
    has_it = surf["has_it"]
    primary_h = surf["primary_h"]
    clause_hs = surf["clause_hs"]
    reset_cpu = cache["reset_cpu"]

    gamma = float(cfg.get("gamma", 0.3))
    damping = float(cfg.get("damping", 0.02))
    use_cusum = bool(cfg.get("use_cusum", True))
    cusum_k = float(cfg.get("cusum_k", 4.0))
    cusum_h = float(cfg.get("cusum_h", 10.0))
    use_hard_chi2 = bool(cfg.get("use_hard_chi2", True))
    chi2_hi = float(cfg.get("chi2_hi", 24.0))
    use_online_em = bool(cfg.get("use_online_em", True))
    use_w_assoc = bool(cfg.get("use_w_assoc", True))
    gamma_recon = float(cfg.get("gamma_recon", 1.0)) if use_w_assoc else 0.0
    use_bocpd = bool(cfg.get("use_bocpd", False))
    use_dir_route = bool(cfg.get("use_dirichlet_route", False))
    use_nat_poe = bool(cfg.get("use_nat_poe", False))
    use_mackay = bool(cfg.get("use_mackay", False))
    use_student_ci = bool(cfg.get("use_student_ci", False))
    use_bayescal = bool(cfg.get("use_bayescal", True))
    t_val = float(cfg.get("t_val", 1.0))
    kappa = float(cfg.get("kappa", 0.5)) if use_bayescal else 0.0
    use_kv_head = bool(cfg.get("use_kv_head", True))

    p_out = qout_stats["p_out"].to(device=dev, dtype=dtype)  # [8, 32]
    w_out = model.readout.weight.detach().to(dtype=dtype)    # [8, 32]
    sig2_8 = float(qout_stats["sigma2_8"])
    eye_k = torch.eye(k_stages, device=dev, dtype=dtype)
    eye_8 = torch.eye(N_STATES, device=dev, dtype=dtype)
    p_ctx = torch.zeros(k_stages, device=dev, dtype=dtype)
    p_ctx[4:6] = 1.0

    is_t4_octant = isinstance(model, AffineMonoidNapkinModel)
    n_hyp = 4 if is_t4_octant else 1
    if is_t4_octant:
        oct_init = torch.tensor(
            [
                [0.0] * k_stages,
                [0.6 if (j % 2 == 0) else -0.6 for j in range(k_stages)],
                [0.6 if ((j // 2) % 2 == 0) else -0.6 for j in range(k_stages)],
                [-0.6 if (j % 2 == 0) else 0.6 for j in range(k_stages)],
            ],
            device=dev, dtype=dtype,
        )  # [4, K]
    else:
        oct_init = torch.full((1, k_stages), float(mu_init_val), device=dev, dtype=dtype)

    # STRICT O(1) FIXED-SIZE STATE PER DRAWER (ZERO obs_buf / history replay!)
    drawer_handle = np.full((b, k_cab), -1, dtype=np.int64)
    mu_slots = oct_init.view(1, 1, n_hyp, k_stages).expand(b, k_cab, n_hyp, k_stages).clone()
    lam_slots = (gamma * eye_k).view(1, 1, 1, k_stages, k_stages).expand(b, k_cab, n_hyp, k_stages, k_stages).clone()
    oct_loglik = torch.zeros(b, k_cab, n_hyp, device=dev, dtype=dtype)

    bocpd_c = np.full((b, k_cab), -4.0, dtype=np.float64)
    g_bar = torch.zeros(b, k_cab, k_stages, device=dev, dtype=dtype)
    cusum_stat = np.zeros((b, k_cab), dtype=np.float64)
    w_assoc = np.zeros((b, k_cab, k_cab), dtype=np.float64)

    it_loglik = np.zeros((b, k_cab), dtype=np.float64)
    it_null_ll = np.zeros((b,), dtype=np.float64)
    in_it_prev = np.zeros((b,), dtype=bool)
    last_explicit_drawer = np.zeros((b,), dtype=np.int64)
    active_drawer = np.zeros((b,), dtype=np.int64)

    # Audit telemetry
    cusum_reset_events = np.zeros((b, t_len), dtype=bool)
    phantom_birth_events = np.zeros((b, t_len), dtype=bool)
    chosen_handle_trace = np.full((b, t_len), -1, dtype=np.int64)

    v_hat_seq = torch.zeros(b, t_len, D_STATE, device=dev, dtype=dtype)
    logits_op = torch.zeros(b, t_len, N_STATES, device=dev, dtype=dtype)
    dir_var = torch.zeros(b, t_len, device=dev, dtype=dtype)
    logit_var = torch.zeros(b, t_len, N_STATES, device=dev, dtype=dtype)

    v_in_prev = torch.zeros(b, D_STATE, device=dev, dtype=dtype)
    v_pred_prev = torch.zeros(b, D_STATE, device=dev, dtype=dtype)
    jac_prev = torch.zeros(b, D_STATE, k_stages, device=dev, dtype=dtype)
    hinv_prev = (eye_k / max(gamma, 1e-4)).unsqueeze(0).expand(b, k_stages, k_stages).clone()

    def _reset_drawer(bi: int, d: int, hid: int) -> None:
        drawer_handle[bi, d] = hid
        mu_slots[bi, d] = oct_init
        lam_slots[bi, d] = (gamma * eye_k).unsqueeze(0).expand(n_hyp, k_stages, k_stages)
        oct_loglik[bi, d].zero_()
        bocpd_c[bi, d] = -4.0
        g_bar[bi, d].zero_()
        cusum_stat[bi, d] = 0.0

    def _assign_drawer(bi: int, hid: int) -> int:
        for d in range(k_cab):
            if drawer_handle[bi, d] == hid:
                return d
        for d in range(k_cab):
            if drawer_handle[bi, d] < 0:
                _reset_drawer(bi, d, hid)
                return d
        # Precision-trace eviction argmin Tr(Lambda_d)
        tr_l = torch.diagonal(lam_slots[bi, :, 0], dim1=-2, dim2=-1).sum(dim=-1).cpu().numpy()
        ev_d = int(np.argmin(tr_l))
        _reset_drawer(bi, ev_d, hid)
        w_assoc[bi, ev_d, :] = 0.0
        w_assoc[bi, :, ev_d] = 0.0
        return ev_d

    for t in range(t_len):
        # 1. O(1) IEKF-3 absorption of transition t-1 -> t (ZERO history replay!)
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
                _, logdet_s = torch.linalg.slogdet(s_mat)
                ll_cur_vals = (-0.5 * (maha_vals + logdet_s.cpu().numpy()))

                # Null baseline log-likelihood for BOCPD / Dirichlet
                _, vp0, j0 = _apply_trunk_step(model, v_in_prev[ci_t], u_seq[ci_t, t - 1], torch.zeros(len(cont_idx), k_stages, device=dev), cache, t - 1, b_idx=ci_t)
                e0_8 = (v_seq[ci_t, t] - vp0) @ p_out.T
                j0_8 = torch.einsum("sd,bdk->bsk", p_out, j0)
                s0_mat = sig2_8 * (eye_8.unsqueeze(0) + torch.einsum("bsk,kl,btl->bst", j0_8, eye_k / max(gamma, 1e-4), j0_8))
                sol0 = torch.linalg.solve(s0_mat, e0_8.unsqueeze(-1)).squeeze(-1)
                _, logdet0 = torch.linalg.slogdet(s0_mat)
                ll_null_vals = (-0.5 * ((e0_8 * sol0).sum(dim=-1).cpu().numpy() + logdet0.cpu().numpy()))

                # Directional gradient for N7 coherence forgetting
                g_step = torch.einsum("bdk,bd->bk", jac_prev[ci_t], err_c)
                g_hat = torch.nn.functional.normalize(g_step, p=2, dim=-1, eps=1e-6)
            else:
                maha_vals = np.zeros((0,))
                ll_cur_vals = np.zeros((0,))
                ll_null_vals = np.zeros((0,))
                g_hat = torch.zeros((0, k_stages), device=dev)

            upd_b, upd_d, upd_w = [], [], []
            for idx_pos, bi in enumerate(cont_idx):
                s_maha = float(maha_vals[idx_pos])
                d_prev = int(active_drawer[bi])

                # Online-EM or Dirichlet pronoun scoring
                if has_it[bi, t - 1] and (use_online_em or use_dir_route):
                    if use_dir_route:
                        it_null_ll[bi] += float(ll_null_vals[idx_pos])
                    occ = [d for d in range(k_cab) if drawer_handle[bi, d] >= 0]
                    if occ:
                        occ_t = torch.tensor(occ, device=dev, dtype=torch.long)
                        # Best octant per occupied drawer
                        best_h = oct_loglik[bi, occ_t].argmax(dim=-1)
                        m_occ = mu_slots[bi, occ_t, best_h]
                        _, vc, jc = _apply_trunk_step(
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

                # Forgetting / Reset rules
                did_reset = False
                step_w = 1.0
                if use_cusum:
                    cusum_stat[bi, d_prev] = max(0.0, cusum_stat[bi, d_prev] + s_maha - cusum_k)
                    if cusum_stat[bi, d_prev] > cusum_h:
                        _reset_drawer(bi, d_prev, int(drawer_handle[bi, d_prev]))
                        cusum_reset_events[bi, t] = True
                        did_reset = True

                if use_bocpd:
                    llr = float(np.clip(ll_null_vals[idx_pos] - ll_cur_vals[idx_pos], -6.0, 6.0))
                    # 1-scalar BOCPD log-odds with hazard=0.05
                    haz_odds = math.log(0.05 / 0.95)
                    bocpd_c[bi, d_prev] = float(np.clip(np.logaddexp(haz_odds, bocpd_c[bi, d_prev]) + llr, -10.0, 10.0))
                    gamma_surv = 1.0 / (1.0 + math.exp(-bocpd_c[bi, d_prev]))
                    lam_slots[bi, d_prev] = gamma * eye_k.unsqueeze(0) + float(gamma_surv) * (lam_slots[bi, d_prev] - gamma * eye_k.unsqueeze(0))
                    if gamma_surv < 0.25:
                        cusum_reset_events[bi, t] = True
                        bocpd_c[bi, d_prev] = -4.0

                if use_student_ci:
                    # Student-t_{nu=4} IRLS precision weight + Directional-Coherence Forgetting
                    nu = 4.0
                    s_scaled = s_maha / 8.0
                    step_w = float((nu + 8.0) / (nu + 8.0 * s_scaled))
                    cos_g = float((g_bar[bi, d_prev] * g_hat[idx_pos]).sum().item())
                    lam_coh = math.exp(-2.5 * max(0.0, cos_g - 0.35))
                    lam_slots[bi, d_prev] = gamma * eye_k.unsqueeze(0) + float(lam_coh) * (lam_slots[bi, d_prev] - gamma * eye_k.unsqueeze(0))
                    g_bar[bi, d_prev] = 0.7 * g_bar[bi, d_prev] + 0.3 * g_hat[idx_pos]
                    if lam_coh < 0.5:
                        cusum_reset_events[bi, t] = True

                accept = True
                if use_hard_chi2 and (not did_reset) and (s_maha > chi2_hi):
                    accept = False
                if accept:
                    upd_b.append(bi)
                    upd_d.append(d_prev)
                    upd_w.append(step_w)

            # Batched O(1) IEKF-3 update over (upd_b, upd_d) and all n_hyp octants simultaneously!
            if upd_b:
                ub_t = torch.tensor(upd_b, device=dev, dtype=torch.long)
                ud_t = torch.tensor(upd_d, device=dev, dtype=torch.long)
                uw_t = torch.tensor(upd_w, device=dev, dtype=dtype)  # [Nu]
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

                for _ in range(int(n_iekf_iters)):
                    _, vp, jac = _apply_trunk_step(model, vin_u, u_u, mu_cur, cache, t - 1, b_idx=ub_exp)
                    err = vtgt_u - vp
                    jw = jac * uw_exp.sqrt().view(-1, 1, 1)
                    jtj = torch.einsum("ndk,ndl->nkl", jw, jw)
                    jtr = torch.einsum("ndk,nd->nk", jac * uw_exp.view(-1, 1, 1), err)
                    lam_new = lam_prior + jtj
                    rhs = jtr - torch.bmm(lam_prior, (mu_cur - mu_prior).unsqueeze(-1)).squeeze(-1)
                    delta = torch.linalg.solve(lam_new + damping * eye_uh, rhs.unsqueeze(-1)).squeeze(-1)
                    mu_cur = (mu_cur + delta).clamp(-8.0, 8.0)

                _, vp_f, jac_f = _apply_trunk_step(model, vin_u, u_u, mu_cur, cache, t - 1, b_idx=ub_exp)
                jw_f = jac_f * uw_exp.sqrt().view(-1, 1, 1)
                lam_final = lam_prior + torch.einsum("ndk,ndl->nkl", jw_f, jw_f)
                mu_slots[ub_t, ud_t] = mu_cur.view(n_u, n_hyp, k_stages)
                lam_slots[ub_t, ud_t] = lam_final.view(n_u, n_hyp, k_stages, k_stages)
                if n_hyp > 1:
                    res_f = ((vtgt_u - vp_f) ** 2).sum(dim=-1).view(n_u, n_hyp)
                    oct_loglik[ub_t, ud_t] -= 0.5 * res_f / max(sig2_8, 1e-3)

        # 2. Route step t & log W_assoc
        for bi in range(b):
            if has_it[bi, t]:
                if not in_it_prev[bi]:
                    it_loglik[bi].fill(0.0)
                    it_null_ll[bi] = 0.0
                in_it_prev[bi] = True
                if use_online_em or use_dir_route:
                    occ = [d for d in range(k_cab) if drawer_handle[bi, d] >= 0]
                    if (t > 0) and (not reset_cpu[bi, t]) and occ and has_it[bi, t - 1]:
                        d_sel = occ[int(np.argmax([it_loglik[bi, d_occ] for d_occ in occ]))]
                    else:
                        d_sel = int(last_explicit_drawer[bi])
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

        # 3. Reconsolidate (W_assoc / NatParam PoE / Bounded CI) & predict
        act_t = torch.tensor(active_drawer, device=dev, dtype=torch.long)
        b_idx = torch.arange(b, device=dev)

        if n_hyp > 1:
            oct_w = torch.softmax(oct_loglik[b_idx, act_t], dim=-1)  # [B, 4]
            best_h = oct_w.argmax(dim=-1)
            mu_cur = torch.einsum("bh,bhk->bk", oct_w, mu_slots[b_idx, act_t])
            lam_cur = lam_slots[b_idx, act_t, best_h]
        else:
            mu_cur = mu_slots[b_idx, act_t, 0].clone()
            lam_cur = lam_slots[b_idx, act_t, 0].clone()

        if use_w_assoc or use_nat_poe or use_student_ci:
            w_t = torch.tensor(w_assoc, device=dev, dtype=dtype)[b_idx, act_t]  # [B, k_cab]
            w_sum = w_t.sum(dim=-1, keepdim=True).clamp_min(1.0)
            w_norm = w_t / w_sum
            has_assoc = (w_t.sum(dim=-1) > 0).to(dtype).view(b, 1)

            if use_student_ci:
                # Bounded Convex Covariance Intersection on P_ctx [4:6]: Lambda_eff = (1-w)*Lambda_A + w*Lambda_X
                omega_ci = 0.5
                mu_x = mu_slots[:, :, 0, :] if n_hyp == 1 else mu_slots[:, :, 0, :]
                lam_x = lam_slots[:, :, 0, :, :] if n_hyp == 1 else lam_slots[:, :, 0, :, :]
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
            elif use_nat_poe:
                # Natural-Parameter PoE on P_ctx [4:6]
                lam_x = lam_slots[:, :, 0, :, :]
                mu_x = mu_slots[:, :, 0, :]
                d_lam_x = (lam_x - gamma * eye_k.view(1, 1, k_stages, k_stages)) * p_ctx.view(1, 1, 1, k_stages) * p_ctx.view(1, 1, k_stages, 1)
                d_eta_x = torch.einsum("bdkl,bdl->bdk", lam_x, mu_x) * p_ctx.view(1, 1, k_stages)
                lam_eff = lam_cur + torch.einsum("bd,bdkl->bkl", w_norm, d_lam_x)
                eta_eff = torch.bmm(lam_cur, mu_cur.unsqueeze(-1)).squeeze(-1) + torch.einsum("bd,bdk->bk", w_norm, d_eta_x)
                mu_cur = torch.where(has_assoc > 0, torch.linalg.solve(lam_eff + damping * eye_k.unsqueeze(0), eta_eff.unsqueeze(-1)).squeeze(-1), mu_cur)
                lam_cur = torch.where(has_assoc.unsqueeze(-1) > 0, lam_eff, lam_cur)
            elif use_w_assoc and gamma_recon > 0.0:
                mu_x = mu_slots[:, :, 0, :]
                mu_cur = mu_cur + float(gamma_recon) * torch.einsum("bd,bdk->bk", w_norm, mu_x * p_ctx.view(1, 1, k_stages))

        # Neutral first step of <IT>
        if use_online_em or use_dir_route:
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

        _, v_hat_t, jac_t = _apply_trunk_step(model, v_in_t, u_seq[:, t], mu_cur, cache, t)
        hinv_t = torch.linalg.solve(lam_cur + damping * eye_k.unsqueeze(0), eye_k.unsqueeze(0))

        v_hat_seq[:, t] = v_hat_t
        logits_op[:, t] = model.readout(v_hat_t)
        dir_var[:, t] = torch.einsum("bdk,bkl,bdl->b", jac_t, hinv_t, jac_t).clamp_min(0.0) / float(D_STATE)
        if use_mackay:
            j_lg = torch.einsum("cd,bdk->bck", w_out, jac_t)  # [B, 8, K]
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
        "cusum_reset_events": cusum_reset_events,
        "phantom_birth_events": phantom_birth_events,
        "chosen_handle_trace": chosen_handle_trace,
        "drawer_handle_final": drawer_handle,
    }
    if track_state_bytes:
        # Exact O(1) state bytes per entity drawer (invariant wrt stream length T!)
        per_drawer_bytes = (
            (mu_slots.element_size() * mu_slots[0, 0].numel())
            + (lam_slots.element_size() * lam_slots[0, 0].numel())
            + (oct_loglik.element_size() * oct_loglik[0, 0].numel())
            + (g_bar.element_size() * g_bar[0, 0].numel())
            + 8 * 3  # bocpd_c, cusum_stat, drawer_handle scalars
        )
        out["state_bytes_per_entity"] = int(per_drawer_bytes)
    return out
