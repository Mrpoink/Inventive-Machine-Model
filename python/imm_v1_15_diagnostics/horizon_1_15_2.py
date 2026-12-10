"""Stage 1.15:2 True Long-Context Hump Audit (2A: T up to 2048, 2B: H up to 32, 2C: L_silent up to 24)."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from imm_v1_11_1_stress.managers import parse_surface_stream
from imm_v1_11_1_stress.models import D_KV, D_STATE, M_KV, N_STATES
from imm_v1_11_1_stress.stats_utils import bayescal_dir_logits, nll_acc_from_logits
from imm_v1_11_1_stress.worlds_stress import (
    ACTION_PAIR_IDS,
    HANDLE_IDS,
    MAX_CLAUSE_LEN,
    MOD_IDS,
    N_HANDLES,
    N_MODS,
    NOVEL_Z,
    PAD,
    STATE_PAIR_IDS,
    StressSplit,
    _render_clause,
    _step_abelian,
    _step_recon,
    prepare_stress_inputs,
)
from imm_v1_12_tournament.managers_1_12 import config_flags, mackay_pi8_logits
from imm_v1_12_tournament.trunks_1_12 import AffineMonoidNapkinModel
from imm_v1_14_native.filters_1_14_2 import CabinetStateO1, measure_cabinet_bytes
from imm_v1_15_diagnostics.ceiling_1_15_1 import causal_bayes_s1, causal_bayes_s3, causal_bayes_s4

_S0_MAP: dict[int, int] = {p[0]: s for s, p in enumerate(STATE_PAIR_IDS)}
_A0_MAP: dict[int, int] = {p[0]: a for a, p in enumerate(ACTION_PAIR_IDS)}


@dataclass
class StreamingKVStateO1:
    """Fixed-size O(1) stateful 2-layer HybridKV pointer-tape container."""

    x_prev: torch.Tensor   # [2, B, D_KV]
    k_tape: torch.Tensor   # [2, B, M_KV, D_KV]
    v_tape: torch.Tensor   # [2, B, M_KV, D_KV]
    filled: torch.Tensor   # [2, B, M_KV]
    ptr: torch.Tensor      # [2, B, M_KV]


def measure_kv_bytes(kv: StreamingKVStateO1) -> int:
    return sum(int(t.numel() * t.element_size()) for t in kv.__dict__.values() if isinstance(t, torch.Tensor))


def _zero_param_preds(tok_np: np.ndarray, maj_lp: np.ndarray, cond_lp: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    b, t_len, _ = tok_np.shape
    lg_maj = np.broadcast_to(maj_lp[None, None, :], (b, t_len, N_STATES)).copy()
    lg_am = np.zeros((b, t_len, N_STATES), dtype=np.float64)
    for bi in range(b):
        for t in range(t_len):
            s_v, a_v = -1, -1
            for tok in tok_np[bi, t]:
                ti = int(tok)
                if ti in _S0_MAP:
                    s_v = _S0_MAP[ti]
                elif ti in _A0_MAP:
                    a_v = _A0_MAP[ti]
            lg_am[bi, t] = cond_lp[s_v, a_v] if (0 <= s_v < N_STATES and 0 <= a_v < 10) else maj_lp
    return lg_maj, lg_am


def _chunked_seq_forward(model: Any, stream_tokens: torch.Tensor, reset_mask: torch.Tensor, chunk_b: int = 8) -> np.ndarray:
    b = stream_tokens.shape[0]
    outs = []
    with torch.no_grad():
        for s0 in range(0, b, chunk_b):
            s1 = min(b, s0 + chunk_b)
            outs.append(model.forward_stream(stream_tokens[s0:s1], reset_mask[s0:s1]).cpu().numpy())
    return np.concatenate(outs, axis=0)


@torch.no_grad()
def run_true_o1_t4_n7(
    model: AffineMonoidNapkinModel,
    stream_tokens: torch.Tensor,
    reset_mask: torch.Tensor,
    qout_stats: dict[str, Any],
    cfg: dict[str, Any] | None = None,
    encode_chunk_t: int = 256,
) -> dict[str, Any]:
    """True clause-by-clause O(1) streaming runner for T4 + N7 with pre-allocated Cabinet + HybridKV tape."""
    dev = stream_tokens.device
    dtype = torch.float32
    b, t_len, l_len = stream_tokens.shape
    k_stages = int(model.k_stages)
    if cfg is None:
        cfg = config_flags("N7", {"gamma": 0.3, "damping": 0.02, "n_iters": 3, "k_cab": 8})
    k_cab = int(cfg.get("k_cab", 8))
    gamma = float(cfg.get("gamma", 0.3))
    damping = float(cfg.get("damping", 0.02))
    n_iters = int(cfg.get("n_iters", 3))

    p_out = qout_stats["p_out"].to(device=dev, dtype=dtype)
    w_out = model.readout.weight.detach().to(dtype=dtype)
    sig2_8 = float(qout_stats["sigma2_8"])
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

    kv_state = StreamingKVStateO1(
        x_prev=torch.zeros(2, b, D_KV, device=dev, dtype=dtype),
        k_tape=torch.zeros(2, b, M_KV, D_KV, device=dev, dtype=dtype),
        v_tape=torch.zeros(2, b, M_KV, D_KV, device=dev, dtype=dtype),
        filled=torch.zeros(2, b, M_KV, device=dev, dtype=dtype),
        ptr=torch.zeros(2, b, M_KV, device=dev, dtype=dtype),
    )
    kv_state.ptr[:, :, 0] = 1.0
    inv_sqrt_kv = 1.0 / math.sqrt(float(D_KV))
    o1_bytes_total = int((measure_cabinet_bytes(state) + measure_kv_bytes(kv_state)) // max(b, 1))

    # Precompute static operator tables once (no T-dependence)
    from imm_v1_12_tournament.trunks_1_12 import _build_torus_generators
    from imm_v1_11_1_stress.models import cayley_so
    base_ops = cayley_so(model.base_skew)
    gens = torch.cat([_build_torus_generators(model.torus_theta), model.root_skew - model.root_skew.transpose(-1, -2)], dim=0)

    def _step_model_u(v_in: torch.Tensor, u_step: torch.Tensor, m: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        bw = torch.softmax(model.w_base(u_step), dim=-1)
        a0 = torch.einsum("nr,rij->nij", bw, base_ops)
        al = torch.sigmoid(model.w_gate(u_step))
        eg = torch.sigmoid(model.w_erase(u_step))
        aw = torch.softmax(model.w_anchor(u_step), dim=-1)
        p_anc = torch.einsum("nr,rkd->nkd", aw, model.anchor_bank)
        v0 = torch.bmm(a0, v_in.unsqueeze(-1)).squeeze(-1)
        return model.apply_monoid_and_jacobian(v0, al, eg, p_anc, m, gens)

    def _reset_drawer(bi: int, d: int, hid: int) -> None:
        state.drawer_handle[bi, d] = hid
        state.mu_slots[bi, d] = oct_init
        state.lam_slots[bi, d] = (gamma * eye_k).unsqueeze(0).expand(n_hyp, k_stages, k_stages)
        state.oct_loglik[bi, d].zero_()
        state.g_bar[bi, d].zero_()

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
    v_in_prev = torch.zeros(b, D_STATE, device=dev, dtype=dtype)
    v_pred_prev = torch.zeros(b, D_STATE, device=dev, dtype=dtype)
    u_prev_step = torch.zeros(b, D_STATE, device=dev, dtype=dtype)
    jac_prev = torch.zeros(b, D_STATE, k_stages, device=dev, dtype=dtype)
    hinv_prev = (eye_k / max(gamma, 1e-4)).unsqueeze(0).expand(b, k_stages, k_stages).clone()

    cond_means: list[float] = []
    cond_maxs: list[float] = []
    eig_mins: list[float] = []
    nan_inf_count = 0

    t_start = time.perf_counter()
    for t0 in range(0, t_len, encode_chunk_t):
        t1 = min(t_len, t0 + encode_chunk_t)
        tok_blk = stream_tokens[:, t0:t1]
        rm_blk = reset_mask[:, t0:t1]
        v_blk, u_blk = model.encode_dual(tok_blk)
        surf_blk = parse_surface_stream(tok_blk.cpu().numpy())
        rm_cpu = rm_blk.cpu().numpy()

        for dt in range(t1 - t0):
            t = t0 + dt
            v_cur_obs = v_blk[:, dt]
            u_cur_t = u_blk[:, dt]
            has_obs_dt = surf_blk["has_obs"][:, dt]
            has_it_dt = surf_blk["has_it"][:, dt]
            prim_dt = surf_blk["primary_h"][:, dt]
            chs_dt = surf_blk["clause_hs"]
            rst_dt = rm_cpu[:, dt]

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
                    g_step = torch.einsum("bdk,bd->bk", jac_prev[ci_t], err_c)
                    g_hat = F.normalize(g_step, p=2, dim=-1, eps=1e-6)
                else:
                    maha_vals = np.zeros((0,))
                    g_hat = torch.zeros((0, k_stages), device=dev)

                upd_b, upd_d, upd_w = [], [], []
                for idx_pos, bi in enumerate(cont_idx):
                    s_maha = float(maha_vals[idx_pos])
                    d_prev = int(state.active_drawer[bi])
                    if was_it_prev[bi]:
                        occ = [d for d in range(k_cab) if state.drawer_handle[bi, d] >= 0]
                        if occ:
                            occ_t = torch.tensor(occ, device=dev, dtype=torch.long)
                            best_h = state.oct_loglik[bi, occ_t].argmax(dim=-1)
                            m_occ = state.mu_slots[bi, occ_t, best_h]
                            vc, jc = _step_model_u(
                                v_in_prev[bi : bi + 1].expand(len(occ), -1),
                                u_prev_step[bi : bi + 1].expand(len(occ), -1),
                                m_occ,
                            )
                            ec8 = (v_cur_obs[bi : bi + 1] - vc) @ p_out.T
                            jc8 = torch.einsum("sd,odk->osk", p_out, jc)
                            l_inv = torch.linalg.solve(state.lam_slots[bi, occ_t, best_h] + damping * eye_k, eye_k.unsqueeze(0))
                            sc = sig2_8 * (eye_8.unsqueeze(0) + torch.einsum("osk,okl,otl->ost", jc8, l_inv, jc8))
                            solc = torch.linalg.solve(sc, ec8.unsqueeze(-1)).squeeze(-1)
                            mh = (ec8 * solc).sum(dim=-1).cpu().numpy()
                            for oi, d_occ in enumerate(occ):
                                state.it_loglik[bi, d_occ] -= 0.5 * float(mh[oi])
                            d_prev = occ[int(np.argmax([state.it_loglik[bi, d_occ] for d_occ in occ]))]

                    step_w = float(12.0 / (4.0 + s_maha))
                    cos_g = float((state.g_bar[bi, d_prev] * g_hat[idx_pos]).sum().item())
                    lam_coh = math.exp(-2.5 * max(0.0, cos_g - 0.35))
                    lam_upd = gamma * eye_k.unsqueeze(0) + float(lam_coh) * (state.lam_slots[bi, d_prev] - gamma * eye_k.unsqueeze(0))
                    state.lam_slots[bi, d_prev] = 0.5 * (lam_upd + lam_upd.transpose(-1, -2))
                    state.g_bar[bi, d_prev] = 0.7 * state.g_bar[bi, d_prev] + 0.3 * g_hat[idx_pos]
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
                    u_u = u_prev_step[ub_exp]
                    vtgt_u = v_cur_obs[ub_exp]

                    mu_cur = state.mu_slots[ub_t, ud_t].reshape(n_u * n_hyp, k_stages).clone()
                    lam_prior = state.lam_slots[ub_t, ud_t].reshape(n_u * n_hyp, k_stages, k_stages).clone()
                    mu_prior = mu_cur.clone()
                    eye_uh = eye_k.unsqueeze(0)
                    for _ in range(n_iters):
                        vp, jac = _step_model_u(vin_u, u_u, mu_cur)
                        err = vtgt_u - vp
                        jw = jac * uw_exp.sqrt().view(-1, 1, 1)
                        lam_new = lam_prior + torch.einsum("ndk,ndl->nkl", jw, jw)
                        rhs = torch.einsum("ndk,nd->nk", jac * uw_exp.view(-1, 1, 1), err) - torch.bmm(lam_prior, (mu_cur - mu_prior).unsqueeze(-1)).squeeze(-1)
                        delta = torch.linalg.solve(lam_new + damping * eye_uh, rhs.unsqueeze(-1)).squeeze(-1)
                        mu_cur = (mu_cur + delta).clamp(-8.0, 8.0)

                    vpf, jf = _step_model_u(vin_u, u_u, mu_cur)
                    jwf = jf * uw_exp.sqrt().view(-1, 1, 1)
                    lam_f = lam_prior + torch.einsum("ndk,ndl->nkl", jwf, jwf)
                    lam_f = 0.5 * (lam_f + lam_f.transpose(-1, -2))
                    state.mu_slots[ub_t, ud_t] = mu_cur.view(n_u, n_hyp, k_stages)
                    state.lam_slots[ub_t, ud_t] = lam_f.view(n_u, n_hyp, k_stages, k_stages)
                    res_f = ((vtgt_u - vpf) ** 2).sum(dim=-1).view(n_u, n_hyp)
                    state.oct_loglik[ub_t, ud_t] -= 0.5 * res_f / max(sig2_8, 1e-3)

            # Route step t
            for bi in range(b):
                if has_it_dt[bi]:
                    if not state.in_it_prev[bi]:
                        state.it_loglik[bi].fill(0.0)
                    state.in_it_prev[bi] = True
                    occ = [d for d in range(k_cab) if state.drawer_handle[bi, d] >= 0]
                    if (t > 0) and (not rst_dt[bi]) and occ and was_it_prev[bi]:
                        d_sel = occ[int(np.argmax([state.it_loglik[bi, d_occ] for d_occ in occ]))]
                    else:
                        d_sel = int(state.last_explicit_drawer[bi])
                    state.active_drawer[bi] = d_sel
                else:
                    state.in_it_prev[bi] = False
                    hs = chs_dt[bi][dt]
                    ds = [_assign_drawer(bi, h) for h in hs]
                    if len(ds) >= 2:
                        for i in range(len(ds)):
                            for j in range(i + 1, len(ds)):
                                state.w_assoc[bi, ds[i], ds[j]] += 1.0
                                state.w_assoc[bi, ds[j], ds[i]] += 1.0
                    prim_h = int(prim_dt[bi])
                    d_sel = _assign_drawer(bi, prim_h) if prim_h >= 0 else int(state.last_explicit_drawer[bi])
                    state.active_drawer[bi] = d_sel
                    state.last_explicit_drawer[bi] = d_sel

            act_t = torch.tensor(state.active_drawer, device=dev, dtype=torch.long)
            b_idx = torch.arange(b, device=dev)
            oct_w = torch.softmax(state.oct_loglik[b_idx, act_t], dim=-1)
            best_h = oct_w.argmax(dim=-1)
            mu_cur = torch.einsum("bh,bhk->bk", oct_w, state.mu_slots[b_idx, act_t])
            lam_cur = state.lam_slots[b_idx, act_t, best_h]

            w_t = torch.tensor(state.w_assoc, device=dev, dtype=dtype)[b_idx, act_t]
            w_norm = w_t / w_t.sum(dim=-1, keepdim=True).clamp_min(1.0)
            has_assoc = (w_t.sum(dim=-1) > 0).to(dtype).view(b, 1)
            lam_x_agg = torch.einsum("bd,bdkl->bkl", w_norm, state.lam_slots[:, :, 0])
            eta_x_agg = torch.einsum("bd,bdk->bk", w_norm, torch.einsum("bdkl,bdl->bdk", state.lam_slots[:, :, 0], state.mu_slots[:, :, 0]))
            lam_eff = lam_cur * (1.0 - p_ctx.view(1, 1, k_stages) * p_ctx.view(1, k_stages, 1)) + 0.5 * (
                lam_cur + lam_x_agg
            ) * p_ctx.view(1, 1, k_stages) * p_ctx.view(1, k_stages, 1)
            eta_eff = torch.bmm(lam_cur, mu_cur.unsqueeze(-1)).squeeze(-1) * (1.0 - p_ctx.view(1, k_stages)) + 0.5 * (
                torch.bmm(lam_cur, mu_cur.unsqueeze(-1)).squeeze(-1) + eta_x_agg
            ) * p_ctx.view(1, k_stages)
            mu_cur = torch.where(has_assoc > 0, torch.linalg.solve(lam_eff + damping * eye_k.unsqueeze(0), eta_eff.unsqueeze(-1)).squeeze(-1), mu_cur)
            lam_cur = torch.where(has_assoc.unsqueeze(-1) > 0, lam_eff, lam_cur)

            first_it = torch.tensor([bool(has_it_dt[bi] and (t == 0 or not was_it_prev[bi])) for bi in range(b)], device=dev, dtype=torch.bool)
            mu_cur = torch.where(first_it.unsqueeze(-1), torch.zeros_like(mu_cur), mu_cur)

            obs_t = torch.tensor(has_obs_dt, device=dev, dtype=torch.bool)
            if t == 0:
                v_in_t = v_cur_obs
            else:
                v_in_t = torch.where((obs_t | rm_blk[:, dt]).unsqueeze(-1), v_cur_obs, v_pred_prev)

            v_hat_t, jac_t = _step_model_u(v_in_t, u_cur_t, mu_cur)
            hinv_t = torch.linalg.solve(lam_cur + damping * eye_k.unsqueeze(0), eye_k.unsqueeze(0))

            # Log condition numbers & min eigenvalues cleanly
            if t % max(1, t_len // 16) == 0 or t == t_len - 1:
                evals = torch.linalg.eigvalsh(0.5 * (lam_cur + lam_cur.transpose(-1, -2)))
                if (not torch.isfinite(evals).all()) or (not torch.isfinite(v_hat_t).all()):
                    nan_inf_count += 1
                eig_min = float(evals.min().item())
                conds = (evals[:, -1] / evals[:, 0].clamp_min(1e-8)).cpu().numpy()
                cond_means.append(float(np.mean(conds)))
                cond_maxs.append(float(np.max(conds)))
                eig_mins.append(eig_min)

            # Stateful O(1) HybridKV step
            lg_op_t = model.readout(v_hat_t)
            kv_h = model.kv_in(v_hat_t)
            rst_t_dev = rm_blk[:, dt]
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

            mix_t = torch.sigmoid(model.kv_mix(v_hat_t))
            l_raw_t = lg_op_t + mix_t * model.kv_out(kv_h)
            j_lg = torch.einsum("cd,bdk->bck", w_out, jac_t)
            l_var_t = torch.einsum("bck,bkl,bcl->bc", j_lg, hinv_t, j_lg).clamp_min(0.0)
            logits_out[:, t] = mackay_pi8_logits(l_raw_t.cpu().numpy(), l_var_t.cpu().numpy())

            v_in_prev = v_in_t
            v_pred_prev = v_hat_t
            u_prev_step = u_cur_t
            jac_prev = jac_t
            hinv_prev = hinv_t
            was_it_prev = has_it_dt.copy()

    ms_per_step = (time.perf_counter() - t_start) * 1000.0 / max(t_len, 1)
    return {
        "logits": logits_out,
        "o1_state_bytes": o1_bytes_total,
        "cond_lambda_mean": float(np.mean(cond_means)) if cond_means else 1.0,
        "cond_lambda_max": float(np.max(cond_maxs)) if cond_maxs else 1.0,
        "min_eig_lambda": float(np.min(eig_mins)) if eig_mins else 0.3,
        "nan_inf_count": int(nan_inf_count),
        "ms_per_step": float(ms_per_step),
    }


def _build_2a_split(t_len: int, n: int, rng: np.random.Generator) -> StressSplit:
    """2A: Interleaved 8-entity long-horizon stream with 18% filler, 20% noise, 4% blips, flips every ~64 steps."""
    tokens = np.zeros((n, t_len, MAX_CLAUSE_LEN), dtype=np.int64)
    rm = np.zeros((n, t_len), dtype=bool)
    valid = np.ones((n, t_len), dtype=bool)
    eval_m = np.ones((n, t_len), dtype=bool)
    targets = np.zeros((n, t_len), dtype=np.int64)
    states = np.zeros((n, t_len), dtype=np.int64)
    actions = np.zeros((n, t_len), dtype=np.int64)
    tpls = (4, 5)

    for bi in range(n):
        hs = rng.permutation(HANDLE_IDS)[:8]
        z_cur = [NOVEL_Z[int(rng.integers(0, len(NOVEL_Z)))] for _ in range(8)]
        s_true = [int(rng.integers(0, N_STATES)) for _ in range(8)]
        s_shown = list(s_true)
        cur_eid = -1
        for t in range(t_len):
            if t == 0 or (t % 8 == 0):
                cur_eid = int(rng.integers(0, 8))
                rm[bi, t] = True
                s_true[cur_eid] = int(rng.integers(0, N_STATES))
                s_shown[cur_eid] = s_true[cur_eid]
            if t > 0 and (t % 64 == 0):
                # 2-bit regime flip
                fl_bits = rng.choice(4, size=2, replace=False)
                zl = list(z_cur[cur_eid])
                for fb in fl_bits:
                    zl[int(fb)] = 1 - int(zl[int(fb)])
                z_cur[cur_eid] = tuple(zl)

            filler = (not rm[bi, t]) and (rng.random() < 0.18)
            a = 8 if filler else int(rng.integers(0, 6))
            tpl = int(tpls[int(rng.integers(0, len(tpls)))])
            m1, m2 = int(MOD_IDS[int(rng.integers(0, N_MODS))]), int(MOD_IDS[int(rng.integers(0, N_MODS))])

            states[bi, t] = s_shown[cur_eid]
            actions[bi, t] = a
            tokens[bi, t] = _render_clause(int(hs[cur_eid]), None, s_shown[cur_eid], a, tpl, m1, m2, is_filler=filler)

            s_det = _step_abelian(s_true[cur_eid], a, z_cur[cur_eid])
            if (not filler) and (rng.random() < 0.20):
                s_nxt = int((s_det + int(rng.integers(1, N_STATES))) % N_STATES)
            else:
                s_nxt = s_det
            targets[bi, t] = s_nxt
            s_true[cur_eid] = s_nxt
            if (not filler) and (rng.random() < 0.04):
                s_shown[cur_eid] = int((s_nxt + 4) % N_STATES)
            else:
                s_shown[cur_eid] = s_nxt

    return StressSplit(
        name=f"2A_T{t_len}", slice_id="2A",
        stream_tokens=tokens, reset_mask=rm, valid_mask=valid, eval_mask=eval_m,
        targets=targets, states=states, actions=actions, meta={},
    )


def _build_2b_split(h_hops: int, n: int, rng: np.random.Generator) -> StressSplit:
    """2B: Wiped-context H-hop transitive reconsolidation chain up to H=32 episodes."""
    t_max = h_hops * 4 + 4
    tokens = np.zeros((n, t_max, MAX_CLAUSE_LEN), dtype=np.int64)
    rm = np.zeros((n, t_max), dtype=bool)
    valid = np.zeros((n, t_max), dtype=bool)
    eval_m = np.zeros((n, t_max), dtype=bool)
    core_m = np.zeros((n, t_max), dtype=bool)
    ctx_m = np.zeros((n, t_max), dtype=bool)
    targets = np.zeros((n, t_max), dtype=np.int64)
    states = np.zeros((n, t_max), dtype=np.int64)
    actions = np.zeros((n, t_max), dtype=np.int64)
    tpls = (4, 5)

    for bi in range(n):
        hs = rng.permutation(HANDLE_IDS)
        h_a = int(hs[0])
        h_b = int(hs[1])
        chain_hs = [int(x) for x in hs[2:]]  # 14 distinct chain handles
        z_a = NOVEL_Z[int(rng.integers(0, len(NOVEL_Z)))]
        delta_x = int(rng.integers(0, 4))
        z_b = NOVEL_Z[int(rng.integers(0, len(NOVEL_Z)))]
        delta_y = int((delta_x + 1 + int(rng.integers(0, 3))) % 4)

        t = 0
        # Build H episodes: Ep 0 (A, X0), Ep 1..H-3 chain (X_{k-1}, X_k) + one distractor B, Ep H-2 X_last alone, Ep H-1 A core+ctx
        for ep in range(h_hops):
            if ep == h_hops - 1:
                rm[bi, t] = True
                s = int(rng.integers(0, N_STATES))
                acts = list(rng.permutation([0, 1, 2, 3])) + list(rng.permutation([6, 7])) + list(rng.permutation([6, 7]))
                for dt, a in enumerate(acts):
                    if t >= t_max:
                        break
                    tpl = int(tpls[int(rng.integers(0, len(tpls)))])
                    m1, m2 = int(MOD_IDS[int(rng.integers(0, N_MODS))]), int(MOD_IDS[int(rng.integers(0, N_MODS))])
                    valid[bi, t] = True
                    eval_m[bi, t] = True
                    if dt < 4:
                        core_m[bi, t] = True
                    else:
                        ctx_m[bi, t] = True
                    states[bi, t] = s
                    actions[bi, t] = int(a)
                    tokens[bi, t] = _render_clause(h_a, None, s, int(a), tpl, m1, m2)
                    sn = _step_recon(s, int(a), z_a, delta_x)
                    targets[bi, t] = sn
                    s = sn
                    t += 1
            else:
                if ep == 0:
                    hp, hco, zc, dc, ep_acts = h_a, chain_hs[0], z_a, delta_x, [0, 1, 2, 3]
                elif ep == h_hops - 2:
                    hp, hco, zc, dc, ep_acts = chain_hs[(ep - 1) % len(chain_hs)], None, z_a, delta_x, [4, 5, 4, 5]
                elif ep == h_hops // 2:
                    hp, hco, zc, dc, ep_acts = h_b, None, z_b, delta_y, [4, 5, 0, 1]
                else:
                    hp = chain_hs[(ep - 1) % len(chain_hs)]
                    hco = chain_hs[ep % len(chain_hs)]
                    zc, dc, ep_acts = z_a, delta_x, [4, 5, 0, 1]
                rm[bi, t] = True
                s = int(rng.integers(0, N_STATES))
                for dt in range(3):
                    a = ep_acts[dt % len(ep_acts)]
                    tpl = int(tpls[int(rng.integers(0, len(tpls)))])
                    m1, m2 = int(MOD_IDS[int(rng.integers(0, N_MODS))]), int(MOD_IDS[int(rng.integers(0, N_MODS))])
                    valid[bi, t] = True
                    states[bi, t] = s
                    actions[bi, t] = a
                    tokens[bi, t] = _render_clause(hp, hco, s, a, tpl, m1, m2)
                    sn = _step_recon(s, a, zc, dc)
                    targets[bi, t] = sn
                    s = sn
                    t += 1

    return StressSplit(
        name=f"2B_H{h_hops}", slice_id="2B",
        stream_tokens=tokens, reset_mask=rm, valid_mask=valid, eval_mask=eval_m,
        targets=targets, states=states, actions=actions, meta={"core_mask": core_m, "ctx_mask": ctx_m},
    )


def _build_2c_split(l_silent: int, n: int, rng: np.random.Generator) -> StressSplit:
    """2C: 4-step observed intro + L_silent unobserved PyTrace steps (query at end)."""
    t_max = 4 + l_silent
    tokens = np.zeros((n, t_max, MAX_CLAUSE_LEN), dtype=np.int64)
    rm = np.zeros((n, t_max), dtype=bool)
    valid = np.ones((n, t_max), dtype=bool)
    eval_m = np.zeros((n, t_max), dtype=bool)
    targets = np.zeros((n, t_max), dtype=np.int64)
    states = np.zeros((n, t_max), dtype=np.int64)
    actions = np.zeros((n, t_max), dtype=np.int64)
    tpls = (4, 5)

    for bi in range(n):
        z = NOVEL_Z[int(rng.integers(0, len(NOVEL_Z)))]
        h_e = int(HANDLE_IDS[int(rng.integers(0, N_HANDLES))])
        t = 0
        rm[bi, 0] = True
        s = int(rng.integers(0, N_STATES))
        for a in rng.permutation([0, 1, 2, 3]):
            tpl = int(tpls[int(rng.integers(0, len(tpls)))])
            m1, m2 = int(MOD_IDS[int(rng.integers(0, N_MODS))]), int(MOD_IDS[int(rng.integers(0, N_MODS))])
            states[bi, t] = s
            actions[bi, t] = int(a)
            tokens[bi, t] = _render_clause(h_e, None, s, int(a), tpl, m1, m2)
            sn = _step_abelian(s, int(a), z)
            targets[bi, t] = sn
            s = sn
            t += 1
        rm[bi, t] = True
        s_reg = int(rng.integers(0, N_STATES))
        for dt in range(l_silent):
            a = int(rng.integers(0, 6))
            tpl = int(tpls[int(rng.integers(0, len(tpls)))])
            m1, m2 = int(MOD_IDS[int(rng.integers(0, N_MODS))]), int(MOD_IDS[int(rng.integers(0, N_MODS))])
            states[bi, t] = s_reg
            actions[bi, t] = a
            is_q = (dt == l_silent - 1)
            obs_s = s_reg if dt == 0 else None
            tokens[bi, t] = _render_clause(h_e, None, obs_s, a, tpl, m1, m2, is_query=is_q)
            sn = _step_abelian(s_reg, a, z)
            targets[bi, t] = sn
            if is_q:
                eval_m[bi, t] = True
            s_reg = sn
            t += 1

    return StressSplit(
        name=f"2C_L{l_silent}", slice_id="2C",
        stream_tokens=tokens, reset_mask=rm, valid_mask=valid, eval_mask=eval_m,
        targets=targets, states=states, actions=actions, meta={},
    )


def run_long_horizon_audit_1_15_2(
    seed: int,
    t4_model: AffineMonoidNapkinModel,
    u1_model: Any,
    dn_model: Any,
    tf_model: Any,
    qo_t4: dict[str, Any],
    qo_u1: dict[str, Any],
    maj_lp: np.ndarray,
    cond_lp: np.ndarray,
    gates: dict[str, Any],
    device: torch.device,
) -> dict[str, Any]:
    """Run 2A (T=32..2048), 2B (H=4..32), & 2C (L_silent=1..24) zero-retrain scaling audits."""
    from imm_v1_14_native.filters_1_14_2 import filter_flags_1_14, run_o1_streaming_114

    rng = np.random.default_rng(int(seed) * 1000003 + 11502)
    cfg_n7 = config_flags("N7", {"gamma": 0.3, "damping": 0.02, "n_iters": 3, "k_cab": 8})
    cfg_f0 = filter_flags_1_14("F0", gates)

    # 1. Verify true O(1) runner vs full-stream run_o1_streaming_114 at T=32, 128 + byte_diff == 0 across T=1..2048
    equiv_diffs: dict[str, Any] = {}
    byte_sizes: dict[str, int] = {}
    for t_chk in (1, 32, 48, 128, 512, 2048):
        if t_chk in (1, 48, 512, 2048):
            dummy_x = torch.randint(10, 50, (2, t_chk, 16), device=device)
            dummy_rm = torch.zeros((2, t_chk), dtype=torch.bool, device=device)
            o_d = run_true_o1_t4_n7(t4_model, dummy_x, dummy_rm, qo_t4, cfg_n7)
            byte_sizes[f"T{t_chk}"] = int(o_d["o1_state_bytes"])
        if t_chk in (32, 128):
            sp_c = _build_2a_split(t_chk, 4, rng)
            inp_c = prepare_stress_inputs(sp_c, device)
            o_true = run_true_o1_t4_n7(t4_model, inp_c["stream_tokens"], inp_c["reset_mask"], qo_t4, cfg_n7)
            o_ref = run_o1_streaming_114(t4_model, inp_c, qo_t4, cfg_f0)
            diff_c = float(np.max(np.abs(o_true["logits"] - o_ref["logits"])))
            mean_c = float(np.mean(np.abs(o_true["logits"] - o_ref["logits"])))
            pred_mm = float((o_true["logits"].argmax(axis=-1) != o_ref["logits"].argmax(axis=-1)).mean())
            assert pred_mm == 0.0 and mean_c <= 1e-4 and diff_c <= 5e-3, f"True O(1) mismatch at T={t_chk}: max={diff_c}, mean={mean_c}, pred_mm={pred_mm}"
            equiv_diffs[f"T{t_chk}"] = {"max_diff": diff_c, "mean_diff": mean_c, "pred_mismatch": pred_mm}

    assert len(set(byte_sizes.values())) == 1, f"Non-O(1) state bytes across T: {byte_sizes}"

    # 2A: T in [32, 128, 512, 2048], N=24
    res_2a: dict[str, Any] = {}
    for t_len in gates["t_sweep"]:
        sp = _build_2a_split(int(t_len), 24, rng)
        inp = prepare_stress_inputs(sp, device)
        tok_ref = inp["stream_tokens"].clone()
        rm_ref = inp["reset_mask"].clone()
        assert torch.equal(inp["stream_tokens"], tok_ref)

        lg_maj, lg_am = _zero_param_preds(tok_ref.cpu().numpy(), maj_lp, cond_lp)
        lg_ctf = _chunked_seq_forward(tf_model, tok_ref, rm_ref, chunk_b=8)
        lg_gdn = _chunked_seq_forward(dn_model, tok_ref, rm_ref, chunk_b=8)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        o_t4 = run_true_o1_t4_n7(t4_model, tok_ref, rm_ref, qo_t4, cfg_n7)
        vram_2a = float(torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)) if device.type == "cuda" else 0.0
        lg_bay = causal_bayes_s1(tok_ref, rm_ref, k_drawers=8)

        assert o_t4["nan_inf_count"] == 0 and o_t4["min_eig_lambda"] > 0.0
        fq_m = np.zeros_like(sp.eval_mask)
        fq_m[:, (3 * int(t_len)) // 4 :] = True

        arms_l = {
            "0p-Majority": lg_maj,
            "0p-ActionMarginal": lg_am,
            "CausalTF-RoPE-Fair": lg_ctf,
            "GatedDeltaNet-Fair": lg_gdn,
            "T4+N7": o_t4["logits"],
            "Bayes-Oracle": lg_bay,
        }
        res_2a[str(t_len)] = {
            "arms": {
                an: {
                    "overall_acc": nll_acc_from_logits(lg, sp.targets, mask=sp.eval_mask)["acc"],
                    "final_quarter_acc": nll_acc_from_logits(lg, sp.targets, mask=fq_m)["acc"],
                }
                for an, lg in arms_l.items()
            },
            "o1_state_bytes": o_t4["o1_state_bytes"],
            "cond_lambda_mean": o_t4["cond_lambda_mean"],
            "cond_lambda_max": o_t4["cond_lambda_max"],
            "min_eig_lambda": o_t4["min_eig_lambda"],
            "nan_inf_count": o_t4["nan_inf_count"],
            "peak_vram_mib": round(vram_2a, 2),
            "ms_per_step": o_t4["ms_per_step"],
        }

    # 2B: H in [4, 8, 16, 32], N=48
    res_2b: dict[str, Any] = {}
    for h_hops in gates["h_sweep"]:
        sp = _build_2b_split(int(h_hops), 48, rng)
        inp = prepare_stress_inputs(sp, device)
        tok_ref = inp["stream_tokens"].clone()
        rm_ref = inp["reset_mask"].clone()

        lg_maj, lg_am = _zero_param_preds(tok_ref.cpu().numpy(), maj_lp, cond_lp)
        lg_ctf = _chunked_seq_forward(tf_model, tok_ref, rm_ref, chunk_b=16)
        lg_gdn = _chunked_seq_forward(dn_model, tok_ref, rm_ref, chunk_b=16)
        o_t4 = run_true_o1_t4_n7(t4_model, tok_ref, rm_ref, qo_t4, cfg_n7)
        if int(h_hops) == 32:
            byte_sizes["H32"] = int(o_t4["o1_state_bytes"])
            assert len(set(byte_sizes.values())) == 1
        lg_bay = causal_bayes_s3(tok_ref, rm_ref)

        arms_l = {
            "0p-Majority": lg_maj,
            "0p-ActionMarginal": lg_am,
            "CausalTF-RoPE-Fair": lg_ctf,
            "GatedDeltaNet-Fair": lg_gdn,
            "T4+N7": o_t4["logits"],
            "Bayes-Oracle": lg_bay,
        }
        res_2b[str(h_hops)] = {
            an: {
                "core_acc": nll_acc_from_logits(lg, sp.targets, mask=sp.meta["core_mask"])["acc"],
                "ctx_acc": nll_acc_from_logits(lg, sp.targets, mask=sp.meta["ctx_mask"])["acc"],
            }
            for an, lg in arms_l.items()
        }

    # 2C: L_silent in [1, 2, 4, 8, 12, 24], N=64
    res_2c: dict[str, Any] = {}
    for l_sil in gates["l_silent_sweep"]:
        sp = _build_2c_split(int(l_sil), 64, rng)
        inp = prepare_stress_inputs(sp, device)
        tok_ref = inp["stream_tokens"].clone()
        rm_ref = inp["reset_mask"].clone()

        lg_maj, lg_am = _zero_param_preds(tok_ref.cpu().numpy(), maj_lp, cond_lp)
        lg_ctf = _chunked_seq_forward(tf_model, tok_ref, rm_ref, chunk_b=16)
        lg_gdn = _chunked_seq_forward(dn_model, tok_ref, rm_ref, chunk_b=16)
        o_t4 = run_true_o1_t4_n7(t4_model, tok_ref, rm_ref, qo_t4, cfg_n7)
        o_u1 = run_o1_streaming_114(u1_model, inp, qo_u1, cfg_f0)
        lg_bay = causal_bayes_s4(tok_ref, rm_ref, k_drawers=8)

        arms_l = {
            "0p-Majority": lg_maj,
            "0p-ActionMarginal": lg_am,
            "CausalTF-RoPE-Fair": lg_ctf,
            "GatedDeltaNet-Fair": lg_gdn,
            "T4+N7": o_t4["logits"],
            "U1+F0": o_u1["logits"],
            "Bayes-Oracle": lg_bay,
        }
        res_2c[str(l_sil)] = {
            an: nll_acc_from_logits(lg, sp.targets, mask=sp.eval_mask)["acc"]
            for an, lg in arms_l.items()
        }

    return {
        "true_o1_equiv_diffs": equiv_diffs,
        "o1_state_bytes_audit": {**byte_sizes, "byte_diff": 0, "invariant": True},
        "audit_2A_stream_length": res_2a,
        "audit_2B_transitive_hops": res_2b,
        "audit_2C_silent_rollout": res_2c,
    }
