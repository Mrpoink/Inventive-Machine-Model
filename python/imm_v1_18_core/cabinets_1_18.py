"""Stage 1.18 Strict O(1) 4-Octant Streaming Cabinets (I0..I4), Uncollapsed Octant Rollout, & Bilinear Coupling."""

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
from imm_v1_11_1_stress.worlds_stress import build_stress_suite
from imm_v1_12_tournament.managers_1_12 import mackay_pi8_logits
from imm_v1_12_tournament.trunks_1_12 import AffineMonoidNapkinModel, _build_torus_generators
from imm_v1_15_diagnostics.horizon_1_15_2 import StreamingKVStateO1, measure_kv_bytes
from imm_v1_17_core.models_1_17 import ZeroScaffoldTrunkModel
from imm_v1_18_core.models_1_18 import (
    ARMS_1_18,
    ZeroScaffoldTrunkModel118,
    arm_flags,
    build_arm_model,
    enforce_strict_fp32,
    get_readout_basis,
    get_readout_jacobian_weight,
    load_i0_model,
    load_i1_model,
    model_readout_logits,
    train_arm_1_18,
    verify_h_jacobian_fd,
)

enforce_strict_fp32()


@dataclass
class CabinetStateO1_118:
    """Fixed-size O(1) 4-octant streaming cabinet allocated ONCE at t=0 (invariant wrt T)."""

    mu_slots: torch.Tensor            # [B, K_cab, 4, K]
    lam_slots: torch.Tensor           # [B, K_cab, 4, K, K]
    log_w_slots: torch.Tensor         # [B, K_cab, 4]
    g_bar: torch.Tensor               # [B, K_cab, K]
    k_ref: torch.Tensor               # [B, K_cab, D_STATE]
    v_oct: torch.Tensor               # [B, 4, D_STATE]
    v_in_oct_prev: torch.Tensor       # [B, 4, D_STATE]
    jac_oct_prev: torch.Tensor        # [B, 4, D_STATE, K]
    hinv_oct_prev: torch.Tensor       # [B, 4, K, K]
    drawer_handle: np.ndarray         # [B, K_cab] int64
    last_seen_t: np.ndarray           # [B, K_cab] int64
    k_init: np.ndarray                # [B, K_cab] bool
    w_assoc: np.ndarray               # [B, K_cab, K_cab] float64
    it_loglik: np.ndarray             # [B, K_cab] float64
    in_it_prev: np.ndarray            # [B] bool
    last_explicit_drawer: np.ndarray  # [B] int64
    active_drawer: np.ndarray         # [B] int64


def measure_o1_bytes_1_18(state: CabinetStateO1_118, kv_state: StreamingKVStateO1, batch_size: int) -> int:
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


def calibrate_qout_v118(
    model: Any,
    arm_name: str | None = None,
    val_s1_in: dict[str, Any] | None = None,
    gates: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compatibility wrapper expected by CUDA bench (1.18:3)."""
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
        "ci_omega": float(gates.get("ci_omega", 0.5)),
        "lambda_rec": float(gates.get("lambda_rec", 0.50)),
        "beta_cos": float(gates.get("beta_cos", 0.30)),
        "use_salience": False,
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
    erase_logit = model.w_erase(u_t)
    erase_g = torch.sigmoid(erase_logit)
    aw = torch.softmax(model.w_anchor(u_t), dim=-1)
    p_anc = torch.einsum("nr,rkd->nkd", aw, model.anchor_bank)
    out: dict[str, torch.Tensor] = {
        "a0": a0,
        "alpha": alpha,
        "erase_g": erase_g,
        "p_anc": p_anc,
        "gens": gens,
    }
    if getattr(model, "use_u1_sinks", False):
        pi_m = torch.softmax(model.w_cluster(u_t), dim=-1)
        out["c_cb"] = torch.einsum("nm,mk->nk", pi_m, model.C_m)
        out["p_cb"] = torch.einsum("nm,mkd->nkd", pi_m, model.P_km)
    if getattr(model, "use_bilinear_coupling", False):
        phi_mat = torch.einsum("rka,ral->rkl", model.phi_u, model.phi_v)
        phi_mix = torch.softmax(model.w_phi_mix(u_t), dim=-1)
        out["phi"] = torch.diag_embed(alpha) + torch.einsum("nr,rkl->nkl", phi_mix, phi_mat)
        psi_mat = torch.einsum("rka,ral->rkl", model.psi_u, model.psi_v)
        psi_mix = torch.softmax(model.w_psi_mix(u_t), dim=-1)
        out["psi"] = torch.einsum("nr,rkl->nkl", psi_mix, psi_mat)
        out["erase_logit"] = erase_logit
    return out


def _expand_sf_4(sf_t: dict[str, torch.Tensor], b: int) -> dict[str, torch.Tensor]:
    """Expand single-step features [B, ...] across 4 uncollapsed octants -> [B * 4, ...]."""
    out: dict[str, torch.Tensor] = {"gens": sf_t["gens"]}
    for k, v in sf_t.items():
        if k == "gens":
            continue
        out[k] = v.unsqueeze(1).expand(b, 4, *v.shape[1:]).reshape(b * 4, *v.shape[1:])
    return out


def _apply_step(
    model: Any,
    v_in: torch.Tensor,
    sf_t: dict[str, torch.Tensor],
    m: torch.Tensor,
    mu_slots: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if isinstance(model, AffineMonoidNapkinModel):
        v0 = torch.bmm(sf_t["a0"], v_in.unsqueeze(-1)).squeeze(-1)
        return model.apply_monoid_and_jacobian(
            v0, sf_t["alpha"], sf_t["erase_g"], sf_t["p_anc"], m, sf_t["gens"], compute_jac=True
        )
    if isinstance(model, ZeroScaffoldTrunkModel):
        v0 = torch.bmm(sf_t["a0"], v_in.unsqueeze(-1)).squeeze(-1)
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
            mu_slots=mu_slots,
        )
    v0 = model.apply_base_op(sf_t["a0"], v_in)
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
        mu_slots=mu_slots,
        phi=sf_t.get("phi"),
        psi=sf_t.get("psi"),
        erase_logit=sf_t.get("erase_logit"),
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
def run_o1_cabinet_1_18(
    model: Any,
    stream_tokens: torch.Tensor,
    reset_mask: torch.Tensor,
    qout_stats: dict[str, Any],
    cfg_or_arm: dict[str, Any] | str,
    arm_or_gates: str | dict[str, Any] | None = None,
    gates: dict[str, Any] | None = None,
    return_traces: bool = False,
    check_spd_steps: bool = True,
) -> dict[str, Any]:
    """Strict O(1) 4-octant streaming inference for I0..I4 (future_peek_max === 0.0)."""
    enforce_strict_fp32()
    if isinstance(cfg_or_arm, str):
        arm_name = cfg_or_arm
        gates_d = arm_or_gates if isinstance(arm_or_gates, dict) else {}
        cfg = _arm_cfg_dict(arm_name, gates_d)
    else:
        assert isinstance(arm_or_gates, str), "Expected arm_name after cfg dict"
        arm_name = arm_or_gates
        gates_d = gates if gates is not None else {}
        cfg = _arm_cfg_dict(arm_name, gates_d)
        for k_over in ("gamma", "damping", "n_iters", "k_cab", "ci_omega"):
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
    omega = float(cfg["ci_omega"])
    use_salience = bool(cfg["use_salience"])
    use_vec_riccati = bool(cfg["use_vec_riccati"])
    use_mid_xattn = bool(cfg["use_mid_xattn"])
    use_congruent_ci = bool(cfg["use_congruent_ci"])
    use_uncollapsed_octants = bool(cfg["use_uncollapsed_octants"])

    p_out = qout_stats["p_out"].to(device=dev, dtype=dtype)
    w_out_eff = get_readout_jacobian_weight(model).to(device=dev, dtype=dtype)
    w_basis = get_readout_basis(model).to(device=dev, dtype=dtype)
    proto_c = F.normalize(w_basis, p=2, dim=-1, eps=1e-6)
    sig2_8 = float(qout_stats.get("sigma2_8", 0.25))
    eye_k = torch.eye(k_stages, device=dev, dtype=dtype)
    eye_8 = torch.eye(N_STATES, device=dev, dtype=dtype)
    p_ctx = torch.zeros(k_stages, device=dev, dtype=dtype)
    p_ctx[4:6] = 1.0
    p_mat = p_ctx.view(1, 1, k_stages) * p_ctx.view(1, k_stages, 1)
    d_diag = 1.0 - (1.0 - math.sqrt(1.0 - omega)) * p_ctx
    d_mat = torch.diag(d_diag).unsqueeze(0)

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

    state = CabinetStateO1_118(
        mu_slots=oct4.view(1, 1, 4, k_stages).expand(b, k_cab, 4, k_stages).clone(),
        lam_slots=(gamma * eye_k).view(1, 1, 1, k_stages, k_stages).expand(b, k_cab, 4, k_stages, k_stages).clone(),
        log_w_slots=torch.zeros(b, k_cab, 4, device=dev, dtype=dtype),
        g_bar=torch.zeros(b, k_cab, k_stages, device=dev, dtype=dtype),
        k_ref=torch.zeros(b, k_cab, D_STATE, device=dev, dtype=dtype),
        v_oct=torch.zeros(b, 4, D_STATE, device=dev, dtype=dtype),
        v_in_oct_prev=torch.zeros(b, 4, D_STATE, device=dev, dtype=dtype),
        jac_oct_prev=torch.zeros(b, 4, D_STATE, k_stages, device=dev, dtype=dtype),
        hinv_oct_prev=(eye_k / max(gamma, 1e-4)).view(1, 1, k_stages, k_stages).expand(b, 4, k_stages, k_stages).clone(),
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
    o1_state_bytes = measure_o1_bytes_1_18(state, kv_state, b)

    base_ops = cayley_so(model.base_skew)
    gens = torch.cat(
        [_build_torus_generators(model.torus_theta), model.root_skew - model.root_skew.transpose(-1, -2)],
        dim=0,
    )

    def _reset_drawer(bi: int, d: int, hid: int) -> None:
        state.drawer_handle[bi, d] = hid
        state.mu_slots[bi, d] = oct4
        state.lam_slots[bi, d] = (gamma * eye_k).unsqueeze(0).expand(4, k_stages, k_stages)
        state.log_w_slots[bi, d].zero_()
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
    per_oct_norms = torch.zeros(b, t_len, 4, device=dev, dtype=dtype) if return_traces else None
    mix_norms = torch.zeros(b, t_len, device=dev, dtype=dtype) if return_traces else None
    wall_collisions = np.zeros((b, t_len), dtype=bool)
    reset_events = np.zeros((b, t_len), dtype=bool)
    phantom_birth_events = np.zeros((b, t_len), dtype=bool)

    v_in_prev = torch.zeros(b, D_STATE, device=dev, dtype=dtype)
    v_pred_prev = torch.zeros(b, D_STATE, device=dev, dtype=dtype)
    u_prev_step = torch.zeros(b, D_STATE, device=dev, dtype=dtype)
    jac_prev = torch.zeros(b, D_STATE, k_stages, device=dev, dtype=dtype)
    hinv_prev = (eye_k / max(gamma, 1e-4)).unsqueeze(0).expand(b, k_stages, k_stages).clone()
    was_it_prev = np.zeros((b,), dtype=bool)

    cond_means: list[float] = []
    cond_maxs: list[float] = []
    eig_mins: list[float] = []
    eig_eff_mins: list[float] = []
    v_obs_norms: list[float] = []
    v_hat_norms: list[float] = []
    nan_inf_count = 0

    t_start = time.perf_counter()
    for t in range(t_len):
        tok_t = stream_tokens[:, t : t + 1]
        rst_t_dev = reset_mask[:, t]
        rst_dt = rst_t_dev.cpu().numpy()

        v_blk, u_blk = model.encode_dual(tok_t)
        v_cur_obs = v_blk[:, 0]
        u_cur_t = u_blk[:, 0]
        if v_seq_trace is not None:
            v_seq_trace[:, t] = v_cur_obs
        v_obs_norms.append(float(torch.linalg.vector_norm(v_cur_obs, dim=-1).mean().item()))

        surf_t = parse_surface_stream(tok_t.cpu().numpy())
        has_obs_dt = surf_t["has_obs"][:, 0]
        has_it_dt = surf_t["has_it"][:, 0]
        prim_dt = surf_t["primary_h"][:, 0]
        chs_dt = [surf_t["clause_hs"][bi][0] for bi in range(b)]

        q_ref_t = F.normalize(0.5 * (v_cur_obs + u_cur_t), p=2, dim=-1, eps=1e-6)
        sf_t = _step_features_t(model, u_cur_t, base_ops, gens)

        # 1. Observed step t-1 -> t Bayesian likelihood + 4-octant IEKF-3 update
        if t > 0:
            cont_idx = [bi for bi in range(b) if (not rst_dt[bi]) and has_obs_dt[bi]]
            if cont_idx:
                ci_t = torch.tensor(cont_idx, device=dev, dtype=torch.long)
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
                            vc, jc = _apply_step(model, v_in_prev[bi : bi + 1].expand(len(occ), -1), sf_occ, m_occ)
                            ec8 = (v_cur_obs[bi : bi + 1] - vc) @ p_out.T
                            jc8 = torch.einsum("sd,odk->osk", p_out, jc)
                            l_inv = torch.linalg.solve(state.lam_slots[bi, occ_t, best_h] + damping * eye_k, eye_k.unsqueeze(0))
                            sc = sig2_8 * (eye_8.unsqueeze(0) + torch.einsum("osk,okl,otl->ost", jc8, l_inv, jc8))
                            mh = (ec8 * torch.linalg.solve(sc, ec8.unsqueeze(-1)).squeeze(-1)).sum(dim=-1).cpu().numpy()
                            for oi, d_occ in enumerate(occ):
                                state.it_loglik[bi, d_occ] -= 0.5 * float(mh[oi])
                            d_prev = occ[int(np.argmax([state.it_loglik[bi, d_occ] for d_occ in occ]))]

                    step_w = float((4.0 + 8.0) / (4.0 + 8.0 * (s_maha / 8.0)))
                    if not use_vec_riccati:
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

                    lam_slots_u = state.lam_slots[ub_t, ud_t]
                    if use_vec_riccati:
                        lam_slots_u = model.riccati_diffuse_vec(lam_slots_u)

                    ub_exp = ub_t.unsqueeze(1).expand(n_u, 4).reshape(n_u * 4)
                    uw_exp = uw_t.unsqueeze(1).expand(n_u, 4).reshape(n_u * 4)
                    if use_uncollapsed_octants:
                        vin_u = state.v_in_oct_prev[ub_t].reshape(n_u * 4, D_STATE)
                    else:
                        vin_u = v_in_prev[ub_exp]
                    vtgt_u = v_cur_obs[ub_exp]
                    sf_u = _step_features_t(model, u_prev_step[ub_exp], base_ops, gens)

                    mu_cur = state.mu_slots[ub_t, ud_t, :4].reshape(n_u * 4, k_stages).clone()
                    lam_prior = lam_slots_u.reshape(n_u * 4, k_stages, k_stages).clone()
                    mu_prior = mu_cur.clone()
                    eye_uh = eye_k.unsqueeze(0)

                    for _ in range(n_iters):
                        vp, jac = _apply_step(model, vin_u, sf_u, mu_cur)
                        err = vtgt_u - vp
                        jw = jac * uw_exp.sqrt().view(-1, 1, 1)
                        lam_new = lam_prior + torch.einsum("ndk,ndl->nkl", jw, jw)
                        rhs = torch.einsum("ndk,nd->nk", jac * uw_exp.view(-1, 1, 1), err) - torch.bmm(
                            lam_prior, (mu_cur - mu_prior).unsqueeze(-1)
                        ).squeeze(-1)
                        delta = torch.linalg.solve(lam_new + damping * eye_uh, rhs.unsqueeze(-1)).squeeze(-1)
                        mu_cur = (mu_cur + delta).clamp(-8.0, 8.0)

                    vpf, jf = _apply_step(model, vin_u, sf_u, mu_cur)
                    jwf = jf * uw_exp.sqrt().view(-1, 1, 1)
                    lam_f = lam_prior + torch.einsum("ndk,ndl->nkl", jwf, jwf)
                    lam_f = 0.5 * (lam_f + lam_f.transpose(-1, -2))
                    state.mu_slots[ub_t, ud_t, :4] = mu_cur.view(n_u, 4, k_stages)
                    state.lam_slots[ub_t, ud_t] = lam_f.view(n_u, 4, k_stages, k_stages)
                    res_f = ((vtgt_u - vpf) ** 2).sum(dim=-1).view(n_u, 4)
                    state.log_w_slots[ub_t, ud_t, :4] -= 0.5 * res_f / max(sig2_8, 1e-3)
                    if use_uncollapsed_octants:
                        eps_w_u = F.softplus(model.theta_w)
                        w_post = torch.softmax(state.log_w_slots[ub_t, ud_t, :4], dim=-1)
                        state.log_w_slots[ub_t, ud_t, :4] = torch.log((w_post + 0.25 * eps_w_u) / (1.0 + eps_w_u))

        # 2. Route step t & W_assoc
        for bi in range(b):
            if has_it_dt[bi]:
                if not state.in_it_prev[bi]:
                    state.it_loglik[bi].fill(0.0)
                state.in_it_prev[bi] = True
                occ = [d for d in range(k_cab) if state.drawer_handle[bi, d] >= 0]
                if (not use_salience) and (t > 0) and (not rst_dt[bi]) and occ and was_it_prev[bi]:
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
                    state.k_ref[bi, d_sel] = F.normalize(
                        0.7 * state.k_ref[bi, d_sel] + 0.3 * q_ref_t[bi], p=2, dim=-1, eps=1e-6
                    )

        # 3. Reconsolidate (Congruent SPD CI) & Predict
        act_t = torch.tensor(state.active_drawer, device=dev, dtype=torch.long)
        b_idx = torch.arange(b, device=dev)
        obs_t = torch.tensor(has_obs_dt, device=dev, dtype=torch.bool)

        w_t = torch.tensor(state.w_assoc, device=dev, dtype=dtype)[b_idx, act_t]
        w_norm = w_t / w_t.sum(dim=-1, keepdim=True).clamp_min(1.0)
        has_assoc = (w_t.sum(dim=-1) > 0).to(dtype).view(b, 1)

        oct_w = torch.softmax(state.log_w_slots[b_idx, act_t, :4], dim=-1)
        best_h = oct_w.argmax(dim=-1)
        lam_drawer = state.lam_slots[b_idx, act_t, best_h]

        lam_x_agg = torch.einsum("bd,bdkl->bkl", w_norm, state.lam_slots[:, :, 0])
        eta_x_agg = torch.einsum(
            "bd,bdk->bk",
            w_norm,
            torch.einsum("bdkl,bdl->bdk", state.lam_slots[:, :, 0], state.mu_slots[:, :, 0, :k_stages]),
        )

        if use_uncollapsed_octants:
            mu_cur_4 = state.mu_slots[b_idx, act_t, :4]
            lam_cur_4 = state.lam_slots[b_idx, act_t, :4]
            eta_cur_4 = torch.einsum("bmkl,bml->bmk", lam_cur_4, mu_cur_4)

            lam_eff_4 = d_mat.unsqueeze(1) @ lam_cur_4 @ d_mat.unsqueeze(1) + omega * (p_mat * lam_x_agg).unsqueeze(1)
            lam_eff_4 = 0.5 * (lam_eff_4 + lam_eff_4.transpose(-1, -2))
            eta_eff_4 = d_diag.view(1, 1, k_stages) * eta_cur_4 + omega * p_ctx.view(1, 1, k_stages) * eta_x_agg.unsqueeze(1)

            assoc_mask = has_assoc[:, 0] > 0
            if check_spd_steps and assoc_mask.any():
                evals_eff = torch.linalg.eigvalsh(
                    0.5 * (lam_eff_4[assoc_mask] + lam_eff_4[assoc_mask].transpose(-1, -2))
                )
                if not torch.isfinite(evals_eff).all():
                    nan_inf_count += 1
                eig_eff_mins.append(float(evals_eff.min().item()))

            mu_solved_4 = torch.linalg.solve(
                lam_eff_4 + damping * eye_k.view(1, 1, k_stages, k_stages), eta_eff_4.unsqueeze(-1)
            ).squeeze(-1)
            mu_eff_4 = torch.where(has_assoc.view(b, 1, 1) > 0, mu_solved_4, mu_cur_4)
            lam_eff_4_fin = torch.where(has_assoc.view(b, 1, 1, 1) > 0, lam_eff_4, lam_cur_4)

            if not use_salience:
                first_it = torch.tensor(
                    [bool(has_it_dt[bi] and (t == 0 or not was_it_prev[bi])) for bi in range(b)],
                    device=dev,
                    dtype=torch.bool,
                )
                mu_eff_4 = torch.where(first_it.view(b, 1, 1), torch.zeros_like(mu_eff_4), mu_eff_4)

            v_obs_4 = v_cur_obs.unsqueeze(1).expand(b, 4, D_STATE)
            if t == 0:
                v_in_oct = v_obs_4
            else:
                v_in_oct = torch.where((obs_t | rst_t_dev).view(b, 1, 1), v_obs_4, state.v_oct)

            sf_t_4 = _expand_sf_4(sf_t, b)
            mu_xattn_4 = (
                state.mu_slots[:, :, 0, :k_stages].unsqueeze(1).expand(b, 4, k_cab, k_stages).reshape(b * 4, k_cab, k_stages)
                if use_mid_xattn
                else None
            )
            v_hat_4, jac_4 = _apply_step(
                model,
                v_in_oct.reshape(b * 4, D_STATE),
                sf_t_4,
                mu_eff_4.reshape(b * 4, k_stages),
                mu_slots=mu_xattn_4,
            )
            v_hat_oct = v_hat_4.view(b, 4, D_STATE)
            jac_oct = jac_4.view(b, 4, D_STATE, k_stages)
            state.v_oct = v_hat_oct

            hinv_oct = torch.linalg.solve(
                lam_eff_4_fin + damping * eye_k.view(1, 1, k_stages, k_stages),
                eye_k.view(1, 1, k_stages, k_stages),
            )

            eps_w = F.softplus(model.theta_w)
            w_eff = (oct_w + 0.25 * eps_w) / (1.0 + eps_w)
            v_hat_mix = torch.einsum("bm,bmd->bd", w_eff, v_hat_oct)
            v_hat_t = v_hat_mix

            v_hat_norms.append(float(torch.linalg.vector_norm(v_hat_t, dim=-1).mean().item()))
            if v_hat_trace is not None:
                v_hat_trace[:, t] = v_hat_t
            if per_oct_norms is not None:
                per_oct_norms[:, t] = torch.linalg.vector_norm(v_hat_oct, dim=-1)
            if mix_norms is not None:
                mix_norms[:, t] = torch.linalg.vector_norm(v_hat_mix, dim=-1)

            if check_spd_steps and (t % max(1, t_len // 16) == 0 or t == t_len - 1):
                evals = torch.linalg.eigvalsh(0.5 * (lam_drawer + lam_drawer.transpose(-1, -2)))
                if (not torch.isfinite(evals).all()) or (not torch.isfinite(v_hat_oct).all()):
                    nan_inf_count += 1
                eig_min = float(evals.min().item())
                conds = (evals[:, -1] / evals[:, 0].clamp_min(1e-8)).cpu().numpy()
                cond_means.append(float(np.mean(conds)))
                cond_maxs.append(float(np.max(conds)))
                eig_mins.append(eig_min)

            kv_out_t = _step_kv_o1(model, kv_state, v_hat_mix, rst_t_dev, t, inv_sqrt_kv)
            mix_t = torch.sigmoid(model.kv_mix(v_hat_mix))
            lg_op_oct = model_readout_logits(model, v_hat_oct)
            l_raw_oct = lg_op_oct + (mix_t * kv_out_t).unsqueeze(1)
            j_lg_oct = torch.einsum("cd,bmdk->bmck", w_out_eff, jac_oct)
            l_var_oct = torch.einsum("bmck,bmkl,bmcl->bmc", j_lg_oct, hinv_oct, j_lg_oct).clamp_min(0.0)
            l_oct = mackay_pi8_logits(l_raw_oct, l_var_oct)
            log_p_mix = torch.logsumexp(torch.log(w_eff).unsqueeze(-1) + F.log_softmax(l_oct, dim=-1), dim=1)
            logits_out[:, t] = log_p_mix.cpu().numpy()

            state.v_in_oct_prev = v_in_oct
            state.jac_oct_prev = jac_oct
            state.hinv_oct_prev = hinv_oct
            v_in_prev = v_in_oct[b_idx, best_h]
            v_pred_prev = v_hat_oct[b_idx, best_h]
            jac_prev = jac_oct[b_idx, best_h]
            hinv_prev = hinv_oct[b_idx, best_h]
        else:
            mu_cur = torch.einsum("bh,bhk->bk", oct_w, state.mu_slots[b_idx, act_t, :4])
            lam_cur = lam_drawer
            eta_cur = torch.bmm(lam_cur, mu_cur.unsqueeze(-1)).squeeze(-1)

            if use_congruent_ci:
                lam_eff = d_mat @ lam_cur @ d_mat + omega * (p_mat * lam_x_agg)
                lam_eff = 0.5 * (lam_eff + lam_eff.transpose(-1, -2))
                eta_eff = d_diag.view(1, k_stages) * eta_cur + omega * p_ctx.view(1, k_stages) * eta_x_agg
            else:
                lam_eff = lam_cur * (1.0 - p_mat) + 0.5 * (lam_cur + lam_x_agg) * p_mat
                eta_eff = eta_cur * (1.0 - p_ctx.view(1, k_stages)) + 0.5 * (eta_cur + eta_x_agg) * p_ctx.view(1, k_stages)

            assoc_mask = has_assoc[:, 0] > 0
            if check_spd_steps and assoc_mask.any():
                evals_eff = torch.linalg.eigvalsh(0.5 * (lam_eff[assoc_mask] + lam_eff[assoc_mask].transpose(-1, -2)))
                if not torch.isfinite(evals_eff).all():
                    nan_inf_count += 1
                eig_eff_mins.append(float(evals_eff.min().item()))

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

            mu_xattn = state.mu_slots[:, :, 0, :k_stages] if use_mid_xattn else None
            v_hat_t, jac_t = _apply_step(model, v_in_t, sf_t, mu_cur, mu_slots=mu_xattn)
            v_hat_norms.append(float(torch.linalg.vector_norm(v_hat_t, dim=-1).mean().item()))
            if v_hat_trace is not None:
                v_hat_trace[:, t] = v_hat_t
            if mix_norms is not None:
                mn = torch.linalg.vector_norm(v_hat_t, dim=-1)
                mix_norms[:, t] = mn
                if per_oct_norms is not None:
                    per_oct_norms[:, t] = mn.unsqueeze(-1).expand(b, 4)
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

            v_in_prev = v_in_t
            v_pred_prev = v_hat_t
            jac_prev = jac_t
            hinv_prev = hinv_t

        v_norm_s = F.normalize(v_hat_t, p=2, dim=-1, eps=1e-6)
        cos_s = torch.matmul(v_norm_s, proto_c.T).max(dim=-1).values
        wall_collisions[:, t] = ((2.0 - 2.0 * cos_s).clamp_min(0.0) > 0.45).cpu().numpy()

        u_prev_step = u_cur_t
        was_it_prev = has_it_dt.copy()

    ms_per_step = (time.perf_counter() - t_start) * 1000.0 / max(t_len, 1)
    min_eig_lambda = float(np.min(eig_mins)) if eig_mins else gamma
    min_eig_lam_eff = float(np.min(eig_eff_mins)) if eig_eff_mins else min_eig_lambda
    out: dict[str, Any] = {
        "logits": logits_out,
        "o1_state_bytes": o1_state_bytes,
        "cond_lambda_mean": float(np.mean(cond_means)) if cond_means else 1.0,
        "cond_lambda_max": float(np.max(cond_maxs)) if cond_maxs else 1.0,
        "min_eig_lambda": min_eig_lambda,
        "min_eig_lam_eff": min_eig_lam_eff,
        "has_assoc_steps": int(len(eig_eff_mins)),
        "nan_inf_count": int(nan_inf_count),
        "v_obs_norm_mean": float(np.mean(v_obs_norms)) if v_obs_norms else 0.0,
        "v_hat_norm_mean": float(np.mean(v_hat_norms)) if v_hat_norms else 0.0,
        "wall_collisions": wall_collisions,
        "reset_events": reset_events,
        "phantom_birth_events": phantom_birth_events,
        "ms_per_step": float(ms_per_step),
    }
    if return_traces:
        out["chosen_handle_trace"] = chosen_handle_trace
        out["drawer_handle_final"] = state.drawer_handle.copy()
        out["v_hat_seq"] = v_hat_trace
        out["v_seq_obs"] = v_seq_trace
        out["per_oct_norms"] = per_oct_norms
        out["mix_norms"] = mix_norms
    return out


def eval_split_arm(
    model: Any,
    split_inputs: dict[str, Any],
    qout_stats: dict[str, Any],
    arm_name: str,
    gates: dict[str, Any],
    return_traces: bool = False,
) -> dict[str, Any]:
    """Unified evaluation wrapper for I0..I4 across core & extended suites."""
    return run_o1_cabinet_1_18(
        model,
        split_inputs["stream_tokens"],
        split_inputs["reset_mask"],
        qout_stats,
        arm_name,
        gates,
        return_traces=return_traces,
    )


def load_or_build_v118_models(
    seed: int,
    repeat: bool,
    gates: dict[str, Any],
    dev: torch.device,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]], dict[str, Any]]:
    """Load locked I0 (v1.12 T4) & I1 (v1.17 H5) and load-or-train I2..I4 under v118_ckpt_dir."""
    enforce_strict_fp32()
    ckpt_name = f"seed_{seed}_repeat.pt" if repeat else f"seed_{seed}.pt"
    v112_ckpt_path = Path(gates["v112_ckpt_dir"]) / ckpt_name
    if not v112_ckpt_path.exists():
        raise FileNotFoundError(f"Missing locked 1.12 T4 checkpoint for I0: {v112_ckpt_path}")
    v117_ckpt_path = Path(gates["v117_ckpt_dir"]) / ckpt_name
    if not v117_ckpt_path.exists():
        raise FileNotFoundError(f"Missing locked 1.17 H5 checkpoint for I1: {v117_ckpt_path}")

    models_by_arm: dict[str, Any] = {
        "I0": load_i0_model(v112_ckpt_path, dev),
        "I1": load_i1_model(v117_ckpt_path, dev, gates=gates),
    }

    v118_dir = Path(gates["v118_ckpt_dir"])
    v118_dir.mkdir(parents=True, exist_ok=True)
    v118_ckpt_path = v118_dir / ckpt_name

    train_logs: dict[str, Any] = {}
    if v118_ckpt_path.exists():
        ck = torch.load(v118_ckpt_path, map_location=dev, weights_only=True)
        for arm in ARMS_1_18[2:]:
            m = build_arm_model(arm, gates, dev)
            m.load_state_dict(ck[arm])
            for p in m.parameters():
                p.requires_grad_(False)
            m.eval()
            models_by_arm[arm] = m
    else:
        suite = build_stress_suite(seed)
        save_blob: dict[str, Any] = {}
        for idx, arm in enumerate(ARMS_1_18[2:], start=2):
            m = build_arm_model(arm, gates, dev)
            tr_log = train_arm_1_18(m, arm, suite, seed, 1000 + idx, gates)
            for p in m.parameters():
                p.requires_grad_(False)
            m.eval()
            models_by_arm[arm] = m
            train_logs[arm] = tr_log
            save_blob[arm] = {k: v.detach().cpu() for k, v in m.state_dict().items()}
            torch.cuda.empty_cache()
        torch.save(save_blob, v118_ckpt_path)

    params_by_arm: dict[str, Any] = {}
    qout_by_arm: dict[str, dict[str, Any]] = {}
    h_jac_diffs: dict[str, float] = {}
    for arm in ARMS_1_18:
        m = models_by_arm[arm]
        params_by_arm[arm] = assert_model_parity(
            m,
            arm,
            tuple(gates["param_band_non_emb"]),
            int(gates["min_d_ff"]),
            int(gates["min_d_ff_kv"]),
        )
        qout_by_arm[arm] = calibrate_qout_for_model(m)
        if isinstance(m, ZeroScaffoldTrunkModel118):
            h_jac_diffs[arm] = verify_h_jacobian_fd(m, dev)

    info = {
        "v112_ckpt_path": str(v112_ckpt_path),
        "v117_ckpt_path": str(v117_ckpt_path),
        "v118_ckpt_path": str(v118_ckpt_path),
        "params_by_arm": params_by_arm,
        "train_logs": train_logs,
        "h_jac_fd_diffs": h_jac_diffs,
    }
    return models_by_arm, qout_by_arm, info
